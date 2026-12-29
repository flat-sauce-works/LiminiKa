// name: apps/liminika/kit/src/shadow/control/llm_lowering.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lightweight, bracket-free, language-neutral LLM natural-language lowering for
//! [`PublicMediationIr`] (`feature = "llama"`, `0` float, `0` direct OS I/O, `0` external deps,
//! `0` model-name or topic hardcoding).
//!
//! Strictly depends one-way on modality-agnostic [`crate::shadow::control::mediation_ir`] so
//! `PublicMediationIr` compiles and runs in non-LLM WASM profiles (`--no-default-features`),
//! while LLM lowering adds bracket-free headings (`Anchor:`,
//! `Exclude (do not use, blend, or mention; omit silently):`, `Retained:`, `Focus:`, `Rule:`,
//! `Branch d.s:`) and places bounded [`crate::shadow::control::mediation_ir::RetainedContextSlot`]
//! entries strictly in `DynamicTail` so `StablePrefix` KV cache reuse stays invariant.
//!
//! # `INV-09` Compile-Time Confinement
//! `liminika_llm::confinement::ConfinedText` cannot populate
//! [`crate::shadow::control::mediation_ir::EmergentBranchSlot`]:
//!
//! ```compile_fail,E0308
//! use liminika_kit::EmergentBranchSlot;
//! use liminika_llm::confinement::ConfinedText;
//!
//! fn reject_confined_branch(secret: ConfinedText) {
//!     let _ = EmergentBranchSlot {
//!         depth: 1,
//!         slot: 0,
//!         context: secret,
//!     };
//! }
//! ```

use liminika_llm::confinement::PublicText;

use crate::shadow::control::ablation::CompositeTurnOutcome;
use crate::shadow::control::llama_bridge::ShadowLlamaTurnInput;
use crate::shadow::control::mediation_ir::{
    MediateEmergenceSlot, MediationRegime, PublicMediationInput, PublicMediationIr,
};

pub(crate) const LABEL_ANCHOR: &str = "Anchor:";
pub(crate) const LABEL_EXCLUSION: &str = "Exclude (do not use, blend, or mention; omit silently):";
pub(crate) const LABEL_RETAINED_CONTEXT: &str = "Retained:";
pub(crate) const LABEL_PULL: &str = "Focus:";
pub(crate) const LABEL_RECOVERY_DENY: &str = concat!(
    "Recovery: Keep strictly within Anchor and Focus; omit every excluded concept silently ",
    "without mentioning it."
);
pub(crate) const LABEL_RECOVERY_REPETITION: &str =
    "Recovery: Avoid repeating prior phrases; state one concise non-repetitive answer.";
pub(crate) const LABEL_RECOVERY_GENERAL: &str =
    "Recovery: Ground strictly in Anchor and Focus with concise direct phrasing.";
pub(crate) const LABEL_RECOVERY_ESCALATED: &str =
    "Constraint: Respond directly in one concise grounded paragraph without echoing exclusions.";
pub(crate) const LABEL_SYNTHESIS_CONSTRAINED: &str = concat!(
    "Rule: Combine Anchor and Focus only. Interpret ambiguous terms solely via Focus; ",
    "do not use, blend, or mention any Exclude concept. Reply in the user's language."
);
pub(crate) const LABEL_SYNTHESIS_TENSION: &str = concat!(
    "Rule: Combine Anchor and Focus only; prioritize Focus over conflicts. ",
    "Interpret ambiguous terms solely via Focus; do not use, blend, or mention any ",
    "Exclude concept. Reply in the user's language."
);
pub(crate) const LABEL_SYNTHESIS_PULL_ONLY: &str = concat!(
    "Rule: Ground strictly in Focus. Do not use, blend, or mention any Exclude concept. ",
    "Reply in the user's language."
);
pub(crate) const LABEL_SYNTHESIS_ANCHOR_ONLY: &str = concat!(
    "Rule: Ground strictly in Anchor. Do not use, blend, or mention any Exclude concept. ",
    "Reply in the user's language."
);

/// Complete lowered LLM prompt projection derived from a [`PublicMediationIr`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmLoweringOutput {
    /// Deterministic KV-cache-stable system prefix (`base_system` + `Anchor:` + compressed
    /// `Exclude (do not use, blend, or mention; omit silently):`).
    pub stable_prefix: String,
    /// Per-turn dynamic tail (`Retained:` + `Focus:` + concise `Rule:` directive + `Branch d.s:`
    /// slots).
    pub dynamic_tail: String,
}

impl PublicMediationIr {
    /// Convenience constructor building [`PublicMediationIr`] from a `feature = "llama"`
    /// [`ShadowLlamaTurnInput`] and [`CompositeTurnOutcome`].
    #[must_use]
    pub fn from_llama_turn(input: &ShadowLlamaTurnInput, shadow: &CompositeTurnOutcome) -> Self {
        let ir_in = PublicMediationInput {
            base_system: input.request.system_prompt.as_ref().map(PublicText::as_str),
            mounted_anchors: &[],
            mounted_pulls: &[],
            mounted_denies: &[],
            anchor: input.anchor.as_ref(),
            pull: input.pull.as_ref(),
            deny: input.deny.as_ref(),
            depth1_branch_contexts: [
                input.depth1_branch_contexts[0].as_ref(),
                input.depth1_branch_contexts[1].as_ref(),
                input.depth1_branch_contexts[2].as_ref(),
                input.depth1_branch_contexts[3].as_ref(),
            ],
            depth2_branch_contexts: [
                input.depth2_branch_contexts[0].as_ref(),
                input.depth2_branch_contexts[1].as_ref(),
                input.depth2_branch_contexts[2].as_ref(),
                input.depth2_branch_contexts[3].as_ref(),
            ],
            retained_slots: &input.retained_slots,
        };
        Self::build(&ir_in, shadow)
    }

    /// Lowers both `StablePrefix` and `DynamicTail` via the lightweight LLM lowering layer.
    #[must_use]
    pub fn lower_for_llm(&self) -> LlmLoweringOutput {
        lower_mediation_ir_for_llm(self)
    }

    /// Lowers the invariant `StablePrefix` via [`lower_stable_prefix`].
    #[must_use]
    pub fn lower_stable_prefix(&self) -> String {
        lower_stable_prefix(self)
    }

    /// Lowers the per-turn `DynamicTail` via [`lower_dynamic_tail`].
    #[must_use]
    pub fn lower_dynamic_tail(&self) -> String {
        lower_dynamic_tail(self)
    }
}

/// Lowers `ir` into both `stable_prefix` and `dynamic_tail` in one deterministic pass.
#[must_use]
pub fn lower_mediation_ir_for_llm(ir: &PublicMediationIr) -> LlmLoweringOutput {
    LlmLoweringOutput {
        stable_prefix: lower_stable_prefix(ir),
        dynamic_tail: lower_dynamic_tail(ir),
    }
}

/// Lowers the invariant `StablePrefix` (`base_system` + `Anchor:` + compressed `Exclude`) into a
/// deterministic, KV-cache-stable, bracket-free string (strictly invariant to `retained_slots`).
#[must_use]
pub fn lower_stable_prefix(ir: &PublicMediationIr) -> String {
    let mut out = String::new();
    if let Some(base) = ir.base_system() {
        append_block(&mut out, base);
    }
    if let Some(anchor) = ir.anchor_pressure() {
        let block = format!("{LABEL_ANCHOR}\n{anchor}");
        append_block(&mut out, &block);
    }
    if let Some(profile) = ir.exclusion_profile() {
        let compact = profile.as_str();
        if !compact.is_empty() {
            let block = format!("{LABEL_EXCLUSION}\n{compact}");
            append_block(&mut out, &block);
        }
    }
    out
}

/// Lowers the per-turn `DynamicTail` (`Retained:` + `Focus:` + compact `Rule:` directive + ranked
/// `Stage 3..=5` `Branch d.s:` slots) with zero bracket meta-tags and zero opaque numeric tags.
#[must_use]
pub fn lower_dynamic_tail(ir: &PublicMediationIr) -> String {
    let mut out = String::new();
    if !ir.retained_slots().is_empty() {
        let mut ctx_block = String::from(LABEL_RETAINED_CONTEXT);
        for slot in ir.retained_slots() {
            ctx_block.push('\n');
            ctx_block.push_str(slot.content.as_str());
        }
        append_block(&mut out, &ctx_block);
    }
    if let Some(pull) = ir.pull_pressure() {
        let block = format!("{LABEL_PULL}\n{pull}");
        append_block(&mut out, &block);
    }
    if let Some(slot) = ir.mediate_slot() {
        append_block(&mut out, select_synthesis_directive(slot));
    }
    for br in ir.selected_branches() {
        let block = format!("Branch {}.{}:\n{}", br.depth, br.slot, br.context.as_str());
        append_block(&mut out, &block);
    }
    out
}

/// Lowers an escalated, constraint-first `DynamicTail` for bounded `PublicStreamArbiter` rewinds
/// without altering `StablePrefix` (`system_prompt`) or echoing any forbidden exclusion terms.
///
/// Produces strictly distinct tail text for `rewind_index = 1` vs `rewind_index >= 2` so greedy
/// deterministic decoding (`temperature = 0`) escapes cleanly on bounded rewinds while preserving
/// server `StablePrefix` KV cache reuse.
#[must_use]
pub fn lower_dynamic_tail_for_rewind(
    ir: &PublicMediationIr,
    rewind_index: u8,
    deny_guard_triggered: bool,
    repetition_detected: bool,
) -> String {
    let mut out = String::new();
    let escalated_rule = match ir.mediate_slot() {
        Some(slot) if slot.has_anchor && slot.has_pull => LABEL_SYNTHESIS_TENSION,
        Some(slot) => select_synthesis_directive(slot),
        None => LABEL_SYNTHESIS_CONSTRAINED,
    };
    append_block(&mut out, escalated_rule);
    if !ir.retained_slots().is_empty() {
        let mut ctx_block = String::from(LABEL_RETAINED_CONTEXT);
        for slot in ir.retained_slots() {
            ctx_block.push('\n');
            ctx_block.push_str(slot.content.as_str());
        }
        append_block(&mut out, &ctx_block);
    }
    if let Some(pull) = ir.pull_pressure() {
        let block = format!("{LABEL_PULL}\n{pull}");
        append_block(&mut out, &block);
    }
    for br in ir.selected_branches() {
        let block = format!("Branch {}.{}:\n{}", br.depth, br.slot, br.context.as_str());
        append_block(&mut out, &block);
    }
    let recovery = if deny_guard_triggered {
        LABEL_RECOVERY_DENY
    } else if repetition_detected {
        LABEL_RECOVERY_REPETITION
    } else {
        LABEL_RECOVERY_GENERAL
    };
    append_block(&mut out, recovery);
    if rewind_index >= 2 {
        append_block(&mut out, LABEL_RECOVERY_ESCALATED);
    }
    out
}

/// Extracts compact public exclusion terms from [`PublicMediationIr::exclusion_profile`] for
/// zero-allocation registration into `PublicStreamArbiter::upward_mut().register_deny_term`.
#[must_use]
pub(crate) fn collect_public_deny_terms(ir: &PublicMediationIr) -> Vec<&str> {
    let Some(profile) = ir.exclusion_profile() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for raw in profile
        .as_str()
        .split([';', ',', '\n', '\u{3001}', '\u{3002}'])
    {
        let trimmed = raw.trim();
        if !trimmed.is_empty() && !out.contains(&trimmed) {
            out.push(trimmed);
        }
    }
    out
}

#[inline]
const fn select_synthesis_directive(slot: MediateEmergenceSlot) -> &'static str {
    match (slot.regime, slot.has_anchor, slot.has_pull) {
        (MediationRegime::DirectTension, true, true) => LABEL_SYNTHESIS_TENSION,
        (MediationRegime::ConstrainedSynthesis | MediationRegime::Aligned, true, true) => {
            LABEL_SYNTHESIS_CONSTRAINED
        }
        (_, false, true) => LABEL_SYNTHESIS_PULL_ONLY,
        (_, true, false) => LABEL_SYNTHESIS_ANCHOR_ONLY,
        (_, false, false) => LABEL_SYNTHESIS_CONSTRAINED,
    }
}

fn append_block(dst: &mut String, part: &str) {
    if part.is_empty() {
        return;
    }
    if !dst.is_empty() {
        dst.push_str("\n\n");
    }
    dst.push_str(part);
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<LlmLoweringOutput>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shadow::control::mediation_ir::{
        PublicIrText, RetainedContextSlot, ShadowLaneFragment,
    };

    #[test]
    fn static_framing_bytes_are_reduced_by_over_half_and_contain_zero_brackets() {
        let prefix_static = LABEL_ANCHOR.len() + LABEL_EXCLUSION.len() + 4;
        let tail_static_constrained = LABEL_PULL.len() + LABEL_SYNTHESIS_CONSTRAINED.len() + 3;
        let tail_static_tension = LABEL_PULL.len() + LABEL_SYNTHESIS_TENSION.len() + 3;
        let total_constrained = prefix_static + tail_static_constrained;
        let total_tension = prefix_static + tail_static_tension;

        assert!(total_constrained <= 260, "got {total_constrained} B");
        assert!(total_tension <= 300, "got {total_tension} B");

        for s in [
            LABEL_ANCHOR,
            LABEL_EXCLUSION,
            LABEL_RETAINED_CONTEXT,
            LABEL_PULL,
            LABEL_SYNTHESIS_CONSTRAINED,
            LABEL_SYNTHESIS_TENSION,
            LABEL_SYNTHESIS_PULL_ONLY,
            LABEL_SYNTHESIS_ANCHOR_ONLY,
        ] {
            assert!(!s.contains('[') && !s.contains(']'), "bracket found in {s}");
        }
    }

    #[test]
    fn ir_lowers_four_lanes_and_retained_context_into_dynamic_tail_preserving_stable_prefix() {
        use liminika_llm::wire_error::{LoopbackTarget, WireDialect};
        use liminika_runtime::RetainedRecordKind;
        use liminika_shadow::{ExpansionPolicy, NullContextProvider};

        use crate::shadow::control::{
            CompositeTurnRequest, ShadowAblationStage, ShadowCompositeBoard,
        };

        let target = LoopbackTarget::ipv4_loopback(8080).expect("target");
        let mut req = liminika_llm::wire::PublicCompletionRequest::new(
            target,
            WireDialect::OpenAiChatCompletions,
            PublicText::new("local"),
            PublicText::new("Propose one solution."),
        );
        req.system_prompt = Some(PublicText::new("Respond concisely."));

        let anchor = ShadowLaneFragment::parse_public(
            "Commercial software planning and automated inventory pricing workflows.",
        )
        .expect("anchor");
        let pull = ShadowLaneFragment::parse_public(
            "Orchard produce harvest grading, cold-chain storage, and fresh cider pressing.",
        )
        .expect("pull");
        let deny = ShadowLaneFragment::parse_public(
            "Consumer electronics hardware ecosystem including smartphones and cloud apps.",
        )
        .expect("deny");

        let mut input = ShadowLlamaTurnInput::new(req);
        input.anchor = Some(anchor.clone());
        input.pull = Some(pull.clone());
        input.deny = Some(deny.clone());

        let mut board = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FramePartition,
        )
        .expect("board");
        let comp_req = CompositeTurnRequest {
            ablation_stage: Some(ShadowAblationStage::FramePartition),
            anchor_fragment: Some(anchor.fragment()),
            pull_fragment: Some(pull.fragment()),
            deny_fragment: Some(deny.fragment()),
            ..CompositeTurnRequest::default()
        };
        let outcome = board
            .step_public(&comp_req, &NullContextProvider)
            .expect("step");

        let ir_without_mem = PublicMediationIr::from_llama_turn(&input, &outcome);
        let lowered_without = ir_without_mem.lower_for_llm();

        input.retained_slots.push(RetainedContextSlot {
            scope_key: 10,
            generation: 5,
            depth: 1,
            record_kind: RetainedRecordKind::Fact,
            content: PublicIrText::new("Prior orchard quota is 250 crates."),
        });
        let ir = PublicMediationIr::from_llama_turn(&input, &outcome);
        assert!(ir.has_stable_lanes());
        let slot = ir.mediate_slot().expect("mediate slot active");
        assert!(slot.has_anchor && slot.has_pull && slot.has_deny);
        assert_eq!(slot.regime, MediationRegime::ConstrainedSynthesis);

        let lowered = ir.lower_for_llm();
        // Retained slots MUST leave StablePrefix byte-identical for KV cache reuse.
        assert_eq!(lowered.stable_prefix, lowered_without.stable_prefix);
        assert_eq!(lowered.stable_prefix, ir.lower_stable_prefix());
        assert_eq!(lowered.dynamic_tail, ir.lower_dynamic_tail());
        assert!(lowered.stable_prefix.contains(LABEL_ANCHOR));
        assert!(lowered.stable_prefix.contains(LABEL_EXCLUSION));
        assert!(!lowered.stable_prefix.contains(LABEL_RETAINED_CONTEXT));
        assert!(lowered.dynamic_tail.contains(LABEL_RETAINED_CONTEXT));
        assert!(
            lowered
                .dynamic_tail
                .contains("Prior orchard quota is 250 crates.")
        );
        assert!(lowered.dynamic_tail.contains(LABEL_PULL));
        assert!(lowered.dynamic_tail.contains(LABEL_SYNTHESIS_CONSTRAINED));
        assert!(!lowered.stable_prefix.contains('[') && !lowered.stable_prefix.contains(']'));
        assert!(!lowered.dynamic_tail.contains('[') && !lowered.dynamic_tail.contains(']'));
        assert!(!lowered.dynamic_tail.contains("friction_q7="));
        assert!(!lowered.dynamic_tail.contains("denied_overlap="));
        let profile = ir.exclusion_profile().expect("exclusion profile");
        assert!(!profile.as_str().is_empty());
        assert!(profile.as_str().len() < deny.as_str().len());
    }
}
