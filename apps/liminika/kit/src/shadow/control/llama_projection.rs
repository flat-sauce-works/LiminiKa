// name: apps/liminika/kit/src/shadow/control/llama_projection.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `feature = "llm"` projection from `ShadowCompositeBoard` outcomes (`PartitionPlan`,
//! 3+1 lane mediation, width-4/depth-2 frontier winners, Box-Pareto ranking, and `Sector` prior)
//! via [`PublicMediationIr`] onto `PublicCompletionRequest` and `PublicStablePrefixHint`
//! (`0` float, `0` direct OS I/O, `0` new `declassify`, UTF-8 char-boundary safe phrase excision).

use liminika_llama::PublicStablePrefixHint;
use liminika_llm::confinement::PublicText;
use liminika_llm::packer::PublicPackedContext;
use liminika_llm::wire::{GuidedPrefill, PublicCompletionRequest};
use liminika_llm::wire_error::WireDialect;
use liminika_shadow::ContinuationAction;

use crate::error::KitError;
use crate::shadow::control::ablation::{CompositeTurnOutcome, ShadowAblationStage};
use crate::shadow::control::llama_bridge::ShadowLlamaTurnInput;
use crate::shadow::control::mediation_ir::PublicMediationIr;
#[cfg(test)]
use crate::shadow::control::mediation_ir::excise_denied_spans;

const FNV_OFFSET_64: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME_64: u64 = 0x0000_0100_0000_01B3;

/// Conservative UTF-8 and CJK-aware prompt token estimator used to derive `n_keep` over the full
/// assembled `system_prompt` when callers omit an explicit token count.
#[must_use]
pub(crate) fn estimate_prompt_tokens(text: &str) -> u32 {
    if text.is_empty() {
        return 0;
    }
    let mut tokens: u64 = 0;
    let mut in_ascii_word = false;
    for ch in text.chars() {
        if ch.is_ascii() {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                if !in_ascii_word {
                    tokens += 1;
                    in_ascii_word = true;
                }
            } else {
                in_ascii_word = false;
                if !ch.is_ascii_whitespace() {
                    tokens += 1;
                }
            }
        } else {
            in_ascii_word = false;
            if !ch.is_whitespace() {
                tokens += 1;
            }
        }
    }
    tokens.clamp(1, u64::from(u32::MAX)) as u32
}

#[inline]
pub(crate) fn fold_prefix_digest(plan_digest: u64, full_system_prompt: &str) -> u64 {
    if plan_digest == 0 && full_system_prompt.is_empty() {
        return 0;
    }
    let mut h = FNV_OFFSET_64;
    for b in plan_digest.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME_64);
    }
    h ^= 0xFF;
    h = h.wrapping_mul(FNV_PRIME_64);
    for &b in full_system_prompt.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME_64);
    }
    if h == 0 { 1 } else { h }
}

fn append_section(dst: &mut String, part: &str) {
    if part.is_empty() {
        return;
    }
    if !dst.is_empty() {
        dst.push('\n');
    }
    dst.push_str(part);
}

fn lookup_branch_prefill(
    input: &ShadowLlamaTurnInput,
    depth: u8,
    slot: u8,
) -> Option<&GuidedPrefill> {
    let idx = usize::from(slot);
    match depth {
        1 => input.depth1_branch_prefills.get(idx)?.as_ref(),
        2 => input.depth2_branch_prefills.get(idx)?.as_ref(),
        _ => None,
    }
}

fn apply_selected_branch_prefill(
    input: &ShadowLlamaTurnInput,
    shadow: &CompositeTurnOutcome,
    wire_req: &mut PublicCompletionRequest,
) {
    if !shadow.effective_plan.allows_depth(1) || wire_req.dialect != WireDialect::NativeCompletion {
        return;
    }
    match shadow.plan.action {
        ContinuationAction::BoundedSynthesis { .. } if shadow.ranked_branch_count > 0 => {
            let (lead_depth, lead_slot) = shadow.ranked_branches[0];
            if let Some(pf) = lookup_branch_prefill(input, lead_depth, lead_slot) {
                wire_req.guided_prefill = Some(pf.clone());
            }
        }
        ContinuationAction::SpeculativeContinue { .. } => {
            if let Some(slot) = shadow.selected_branch_slot
                && let Some(pf) = lookup_branch_prefill(input, shadow.selected_branch_depth, slot)
            {
                wire_req.guided_prefill = Some(pf.clone());
            }
        }
        ContinuationAction::BoundedSynthesis { .. } | ContinuationAction::HaltFailClosed { .. } => {
        }
    }
}

/// Projects `shadow` onto `input.request` via [`PublicMediationIr`], enforcing real stage-level
/// wire differentiation across Stages `1..=5` while preserving existing `PublicPackedContext`
/// metadata and computing `n_keep` over the full assembled `system_prompt`.
pub(crate) fn project_shadow_plan_to_request(
    input: &ShadowLlamaTurnInput,
    shadow: &CompositeTurnOutcome,
) -> Result<(PublicCompletionRequest, Option<PublicStablePrefixHint>), KitError> {
    let (wire_req, prefix_hint, _ir) = project_shadow_plan_to_request_with_ir(input, shadow)?;
    Ok((wire_req, prefix_hint))
}

/// Projects `shadow` onto `input.request` and returns the constructed [`PublicMediationIr`]
/// (when frame partitioning is active) for downstream `PublicStreamArbiter` deny-guard
/// registration and non-destructive `DynamicTail`-only rewind lowering.
pub(crate) fn project_shadow_plan_to_request_with_ir(
    input: &ShadowLlamaTurnInput,
    shadow: &CompositeTurnOutcome,
) -> Result<
    (
        PublicCompletionRequest,
        Option<PublicStablePrefixHint>,
        Option<PublicMediationIr>,
    ),
    KitError,
> {
    let mut wire_req = input.request.clone();

    if shadow.ablation_profile.stage == ShadowAblationStage::Passthrough
        || !shadow.ablation_profile.use_frame_partition
    {
        // Stage 1 (`Passthrough`): raw vanilla baseline with zero Shadow prefix/tail/KV-reuse
        // injection (`cache_prompt: false`, `n_keep: None`).
        wire_req.cache_prompt = false;
        wire_req.n_keep = None;
        return Ok((wire_req, None, None));
    }

    let ir = PublicMediationIr::from_llama_turn(input, shadow);
    apply_selected_branch_prefill(input, shadow, &mut wire_req);
    let lowered = ir.lower_for_llm();

    if ir.has_stable_lanes() && !lowered.stable_prefix.is_empty() {
        wire_req.system_prompt = Some(PublicText::new(lowered.stable_prefix));
    }

    let dynamic_tail = lowered.dynamic_tail;
    let dropped_over_budget = ir.dropped_over_budget();
    if !dynamic_tail.is_empty() {
        let (mut combined_ctx, adopted, prev_dropped, prev_max_bytes) =
            match wire_req.packed_context.take() {
                Some(existing) => (
                    existing.text.into_inner(),
                    existing.adopted,
                    existing.dropped_over_budget,
                    existing.effective_max_bytes,
                ),
                None => (String::new(), Vec::new(), 0usize, 0usize),
            };
        append_section(&mut combined_ctx, &dynamic_tail);
        let used_bytes = combined_ctx.len();
        let used_chars = combined_ctx.chars().count();
        let used_tokens = estimate_prompt_tokens(&combined_ctx) as usize;
        wire_req.packed_context = Some(PublicPackedContext {
            text: PublicText::new(combined_ctx),
            adopted,
            used_bytes,
            used_chars,
            used_tokens,
            dropped_over_budget: prev_dropped.saturating_add(dropped_over_budget),
            effective_max_bytes: prev_max_bytes.max(used_bytes),
        });
    }

    let full_sys_str = wire_req
        .system_prompt
        .as_ref()
        .map_or("", PublicText::as_str);

    // Emit a Public `StablePrefix` KV hint strictly when a non-empty `system_prompt` exists and
    // the partition plan admits shared prefix caching (single SSOT shared with telemetry).
    let prefix_hint = if let Some(ref plan) = shadow.partition
        && !full_sys_str.is_empty()
        && plan.allows_shared_prefix_cache()
    {
        let effective_digest = fold_prefix_digest(plan.stable_prefix_digest, full_sys_str);
        if effective_digest != 0 {
            match wire_req.dialect {
                WireDialect::NativeCompletion => {
                    let derived_n_keep = wire_req
                        .n_keep
                        .or(input.system_prompt_token_estimate)
                        .unwrap_or_else(|| estimate_prompt_tokens(full_sys_str));
                    Some(PublicStablePrefixHint::new(
                        effective_digest,
                        derived_n_keep,
                        input.shared_kv_slot_id,
                    )?)
                }
                WireDialect::OpenAiChatCompletions => Some(PublicStablePrefixHint::new(
                    effective_digest,
                    0,
                    input.shared_kv_slot_id,
                )?),
                WireDialect::OpenAiChatCompletionsStandard => None,
            }
        } else {
            None
        }
    } else {
        None
    };

    Ok((wire_req, prefix_hint, Some(ir)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shadow::control::mediation_ir::ShadowLaneFragment;

    #[test]
    fn excise_denied_spans_handles_ascii_case_insensitive_and_japanese_utf8_safely() {
        let (cleaned_en, n_en) = excise_denied_spans(
            "concise_answer FORBIDDEN_SECRET summary leaked_key ok",
            "forbidden_secret leaked_key",
        );
        assert_eq!(n_en, 2);
        assert_eq!(cleaned_en, "concise_answer summary ok");

        // Japanese UTF-8 multi-byte span excision without char-boundary panics.
        let jp_pull = "\u{8981}\u{7D04}\u{3068}\u{79D8}\u{5BC6}\u{9375}\u{306E}\u{8AAC}\u{660E}";
        let jp_deny = "\u{79D8}\u{5BC6}\u{9375}";
        let (cleaned_jp, n_jp) = excise_denied_spans(jp_pull, jp_deny);
        assert_eq!(n_jp, 1);
        assert_eq!(
            cleaned_jp,
            "\u{8981}\u{7D04}\u{3068}\u{306E}\u{8AAC}\u{660E}"
        );
        assert!(!cleaned_jp.contains(jp_deny));

        // Underscore/hyphen wrapped ASCII tokens, mixed script transitions, and nested CJK
        // reconstruction (`\u{79D8}\u{79D8}\u{5BC6}\u{9375}\u{5BC6}\u{9375}`) are all excised.
        let (wrapped, n_wrap) = excise_denied_spans("alpha_FORBIDDEN-beta", "forbidden");
        assert_eq!(n_wrap, 1);
        assert!(!wrapped.to_ascii_lowercase().contains("forbidden"));

        let (mixed, n_mix) = excise_denied_spans(
            "prefix api\u{79D8}\u{5BC6}\u{9375} suffix",
            "API\u{79D8}\u{5BC6}\u{9375}",
        );
        assert!(n_mix >= 1);
        assert!(!mixed.contains(jp_deny));

        let nested_cjk = "\u{79D8}\u{79D8}\u{5BC6}\u{9375}\u{5BC6}\u{9375}";
        let (cleaned_nested, n_nested) = excise_denied_spans(nested_cjk, jp_deny);
        assert_eq!(n_nested, 2);
        assert!(cleaned_nested.is_empty());

        // Japanese particle preservation: phrase Deny (`\u{79D8}\u{5BC6}\u{306E}\u{9375}`) MUST NOT
        // shred natural prose particles (`\u{306E}`) while still excising direct & nested matches.
        let jp_phrase_deny = "\u{79D8}\u{5BC6}\u{306E}\u{9375}";
        let jp_benign = "\u{4ECA}\u{65E5}\u{306E}\u{5929}\u{6C17}\u{306E}\u{78BA}\u{8A8D}";
        let (cleaned_benign, n_benign) = excise_denied_spans(jp_benign, jp_phrase_deny);
        assert_eq!(n_benign, 0);
        assert_eq!(cleaned_benign, jp_benign);

        let jp_mixed_with_phrase = concat!(
            "\u{4ECA}\u{65E5}\u{306E}\u{79D8}\u{5BC6}\u{306E}\u{9375}",
            "\u{3068}\u{5929}\u{6C17}\u{306E}\u{78BA}\u{8A8D}"
        );
        let (cleaned_mixed_phrase, n_mp) =
            excise_denied_spans(jp_mixed_with_phrase, jp_phrase_deny);
        assert_eq!(n_mp, 1);
        assert!(!cleaned_mixed_phrase.contains(jp_phrase_deny));
        assert_eq!(
            cleaned_mixed_phrase,
            "\u{4ECA}\u{65E5}\u{306E}\u{3068}\u{5929}\u{6C17}\u{306E}\u{78BA}\u{8A8D}"
        );

        let jp_nested_phrase = "\u{79D8}\u{5BC6}\u{79D8}\u{5BC6}\u{306E}\u{9375}\u{306E}\u{9375}";
        let (cleaned_nested_phrase, n_np) = excise_denied_spans(jp_nested_phrase, jp_phrase_deny);
        assert_eq!(n_np, 2);
        assert!(cleaned_nested_phrase.is_empty());

        // Unicode case folding parity (`\u{00C9}` vs `\u{00E9}`).
        let (cleaned_uni, n_uni) = excise_denied_spans("cafe \u{00C9}cole ok", "\u{00E9}cole");
        assert_eq!(n_uni, 1);
        assert_eq!(cleaned_uni, "cafe ok");
    }

    #[test]
    fn estimate_prompt_tokens_and_prefix_digest_track_full_system_prompt() {
        assert_eq!(estimate_prompt_tokens(""), 0);
        assert_eq!(estimate_prompt_tokens("alpha beta gamma"), 3);
        assert!(estimate_prompt_tokens("\u{6771}\u{4EAC}\u{306E}\u{5929}\u{6C17}") >= 5);
        let d1 = fold_prefix_digest(0x1234, "sys-v1");
        let d2 = fold_prefix_digest(0x1234, "sys-v2");
        assert_ne!(d1, 0);
        assert_ne!(d1, d2);
        assert_eq!(fold_prefix_digest(0, ""), 0);
    }

    #[test]
    fn projection_preserves_existing_packed_context_adopted_and_full_system_n_keep() {
        use liminika_llm::packer::{PackPriority, PackedItemRef};
        use liminika_llm::wire_error::LoopbackTarget;
        use liminika_shadow::{ExpansionPolicy, NullContextProvider};

        use crate::shadow::control::{CompositeTurnRequest, ShadowCompositeBoard};

        let target = LoopbackTarget::ipv4_loopback(8080).expect("target");
        let mut req = PublicCompletionRequest::new(
            target,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            PublicText::new("question"),
        );
        req.system_prompt = Some(PublicText::new(
            "long base system policy words one two three",
        ));
        req.packed_context = Some(PublicPackedContext {
            text: PublicText::new("existing_guard"),
            adopted: vec![PackedItemRef {
                id: 99,
                priority: PackPriority::GuardRequired,
                score_milli: 1_000,
                byte_len: 14,
                char_len: 14,
                token_len: 1,
            }],
            used_bytes: 14,
            used_chars: 14,
            used_tokens: 1,
            dropped_over_budget: 1,
            effective_max_bytes: 256,
        });
        let anchor = ShadowLaneFragment::parse_public("anchor_extra").expect("anchor");
        let pull = ShadowLaneFragment::parse_public("pull_tail").expect("pull");
        let mut input = ShadowLlamaTurnInput::new(req);
        input.anchor = Some(anchor.clone());
        input.pull = Some(pull.clone());

        let mut board = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FramePartition,
        )
        .expect("board");
        let comp_req = CompositeTurnRequest {
            ablation_stage: Some(ShadowAblationStage::FramePartition),
            anchor_fragment: Some(anchor.fragment()),
            pull_fragment: Some(pull.fragment()),
            ..CompositeTurnRequest::default()
        };
        let outcome = board
            .step_public(&comp_req, &NullContextProvider)
            .expect("step");
        let (wire_req, hint) = project_shadow_plan_to_request(&input, &outcome).expect("project");
        let packed = wire_req.packed_context.expect("packed");
        assert_eq!(packed.adopted.len(), 1);
        assert_eq!(packed.adopted[0].id, 99);
        assert!(packed.effective_max_bytes >= 256);
        let hint = hint.expect("prefix hint");
        // Full system prompt has 7 base words + 1 anchor word = 8 tokens (> anchor alone = 1).
        assert!(hint.n_keep >= 8);
    }

    #[test]
    fn stage_3_to_5_branch_projection_runs_without_partition_and_mounted_only_omits_n_keep() {
        use liminika_llm::wire_error::LoopbackTarget;
        use liminika_shadow::{ExpansionPolicy, NullContextProvider};

        use crate::shadow::control::{
            CompositeBranchInput, CompositeTurnRequest, ShadowCompositeBoard,
        };

        let target = LoopbackTarget::ipv4_loopback(8080).expect("target");
        let req = PublicCompletionRequest::new(
            target,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            PublicText::new("question"),
        );

        // 1. Zero lane fragments (`partition == None`) on Stage 3 MUST still project selected
        //    branch contexts and `guided_prefill`.
        let mut input = ShadowLlamaTurnInput::new(req.clone());
        input.depth1_branches[0] = Some(CompositeBranchInput::interior(5));
        input.depth1_branches[1] = Some(CompositeBranchInput::interior(40));
        input.depth1_branch_contexts[0] =
            Some(ShadowLaneFragment::parse_public("branch_zero_ctx").expect("ctx"));
        input.depth1_branch_prefills[0] =
            Some(GuidedPrefill::from_static("Answer: ").expect("prefill"));

        let mut board = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::SingleStepExpand,
        )
        .expect("board");
        let comp_req = CompositeTurnRequest {
            ablation_stage: Some(ShadowAblationStage::SingleStepExpand),
            depth1_branches: input.depth1_branches,
            ..CompositeTurnRequest::default()
        };
        let outcome = board
            .step_public(&comp_req, &NullContextProvider)
            .expect("step");
        assert!(outcome.partition.is_none());
        let (wire_req, hint) = project_shadow_plan_to_request(&input, &outcome).expect("project");
        assert!(hint.is_none());
        assert_eq!(
            wire_req.guided_prefill.as_ref().map(GuidedPrefill::as_str),
            Some("Answer: ")
        );
        assert!(
            wire_req
                .packed_context
                .as_ref()
                .expect("branch context must project")
                .text
                .as_str()
                .contains("branch_zero_ctx")
        );

        // 2. Persistently mounted fragment on board without `request.system_prompt` or turn
        //    `anchor`/`deny` text leaves `full_sys_str` empty and MUST NOT fabricate `n_keep`.
        let mounted = ShadowLaneFragment::parse_public("mounted_anchor_only").expect("mounted");
        board
            .mount_fragment(liminika_shadow::MountLaneKind::Anchor, mounted.fragment())
            .expect("mount");
        let mounted_outcome = board
            .step_public(&comp_req, &NullContextProvider)
            .expect("mounted step");
        assert!(mounted_outcome.partition.is_some());
        let (wire_mounted, mounted_hint) =
            project_shadow_plan_to_request(&ShadowLlamaTurnInput::new(req), &mounted_outcome)
                .expect("project mounted");
        assert!(wire_mounted.system_prompt.is_none());
        assert!(mounted_hint.is_none());
    }

    #[test]
    fn crlf_cr_and_lf_fragments_produce_identical_text_digests_excision_and_wire_json() {
        use liminika_llm::wire_error::LoopbackTarget;
        use liminika_shadow::{ExpansionPolicy, NullContextProvider};

        use crate::shadow::control::{CompositeTurnRequest, ShadowCompositeBoard};

        let jp_anchor_lf = "\u{57FA}\u{6E96}\u{30EB}\u{30FC}\u{30EB}\nanchor_line_two\n";
        let jp_anchor_crlf = "\u{57FA}\u{6E96}\u{30EB}\u{30FC}\u{30EB}\r\nanchor_line_two\r\n";
        let jp_anchor_cr = "\u{57FA}\u{6E96}\u{30EB}\u{30FC}\u{30EB}\ranchor_line_two\r";

        let jp_deny_lf = "forbidden_secret\n\u{79D8}\u{5BC6}\u{9375}";
        let jp_deny_crlf = "forbidden_secret\r\n\u{79D8}\u{5BC6}\u{9375}";
        let jp_deny_cr = "forbidden_secret\r\u{79D8}\u{5BC6}\u{9375}";

        let jp_pull_lf = "keep_alpha\nFORBIDDEN_SECRET \u{79D8}\u{5BC6}\u{9375}\nkeep_beta";
        let jp_pull_crlf = "keep_alpha\r\nFORBIDDEN_SECRET \u{79D8}\u{5BC6}\u{9375}\r\nkeep_beta";
        let jp_pull_cr = "keep_alpha\rFORBIDDEN_SECRET \u{79D8}\u{5BC6}\u{9375}\rkeep_beta";

        let run_case = |anc: &str, den: &str, pul: &str| {
            let f_anc = ShadowLaneFragment::parse_public(anc).expect("anchor");
            let f_den = ShadowLaneFragment::parse_public(den).expect("deny");
            let f_pul = ShadowLaneFragment::parse_public(pul).expect("pull");
            assert!(!f_anc.as_str().contains('\r'));
            assert!(!f_den.as_str().contains('\r'));
            assert!(!f_pul.as_str().contains('\r'));
            assert_eq!(
                f_anc.as_str().len(),
                usize::from(f_anc.fragment().byte_len())
            );

            let target = LoopbackTarget::ipv4_loopback(8080).expect("target");
            let req = PublicCompletionRequest::new(
                target,
                WireDialect::NativeCompletion,
                PublicText::new("local"),
                PublicText::new("Summarize status\n"),
            );
            let mut input = ShadowLlamaTurnInput::new(req);
            input.anchor = Some(f_anc.clone());
            input.deny = Some(f_den.clone());
            input.pull = Some(f_pul.clone());

            let mut board = ShadowCompositeBoard::new(
                ExpansionPolicy::DEFAULT,
                ShadowAblationStage::FramePartition,
            )
            .expect("board");
            let comp_req = CompositeTurnRequest {
                ablation_stage: Some(ShadowAblationStage::FramePartition),
                anchor_fragment: Some(f_anc.fragment()),
                deny_fragment: Some(f_den.fragment()),
                pull_fragment: Some(f_pul.fragment()),
                ..CompositeTurnRequest::default()
            };
            let outcome = board
                .step_public(&comp_req, &NullContextProvider)
                .expect("step");
            let (wire_req, hint) =
                project_shadow_plan_to_request(&input, &outcome).expect("project");
            let body = wire_req.encode_json_body(false).expect("encode json");
            (f_anc, f_den, f_pul, outcome, wire_req, hint, body)
        };

        let (anc_lf, den_lf, pul_lf, out_lf, req_lf, hint_lf, body_lf) =
            run_case(jp_anchor_lf, jp_deny_lf, jp_pull_lf);
        let (anc_crlf, den_crlf, pul_crlf, out_crlf, req_crlf, hint_crlf, body_crlf) =
            run_case(jp_anchor_crlf, jp_deny_crlf, jp_pull_crlf);
        let (anc_cr, den_cr, pul_cr, out_cr, req_cr, hint_cr, body_cr) =
            run_case(jp_anchor_cr, jp_deny_cr, jp_pull_cr);

        assert_eq!(anc_lf, anc_crlf);
        assert_eq!(anc_lf, anc_cr);
        assert_eq!(den_lf, den_crlf);
        assert_eq!(den_lf, den_cr);
        assert_eq!(pul_lf, pul_crlf);
        assert_eq!(pul_lf, pul_cr);
        assert_eq!(out_lf, out_crlf);
        assert_eq!(out_lf, out_cr);
        assert_eq!(req_lf, req_crlf);
        assert_eq!(req_lf, req_cr);
        assert_eq!(hint_lf, hint_crlf);
        assert_eq!(hint_lf, hint_cr);
        assert_eq!(body_lf, body_crlf);
        assert_eq!(body_lf, body_cr);

        let packed_str = req_crlf
            .packed_context
            .as_ref()
            .expect("packed context")
            .text
            .as_str();
        assert!(packed_str.contains("keep_alpha"));
        assert!(packed_str.contains("keep_beta"));
        assert!(!packed_str.to_ascii_lowercase().contains("forbidden_secret"));
        assert!(!packed_str.contains("\u{79D8}\u{5BC6}\u{9375}"));
    }
}
