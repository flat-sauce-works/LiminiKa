// name: apps/liminika/kit/src/shadow/verify/llama_matrix.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Explicit static Stage `0..=5` edge matrix ([`verify_llama_bridge_static_matrix`]) for the
//! upward `feature = "llama"` `Shadow` x `LlamaSidecarClient` bridge (`0` float, `0` OS I/O,
//! `0` TCP sockets), decoupled from [`crate::shadow::verify::ShadowLlamaBridgeTarget`] so
//! schedule shrinking via `ddmin` stays strictly 1-minimal and zero-overhead.

use liminika_llama::{
    GbnfGrammar, GuidedPrefill, LlamaClientError, LlamaSidecarClient, LoopbackConfinedRequest,
    LoopbackTarget, PublicCompletionRequest, SidecarClientConfig, TokenEvent, WireDialect,
};
use liminika_llm::confinement::{ConfinedText, PublicText};
use liminika_llm::diagnostics::CoalescingEventRing;
use liminika_runtime::AxisId;
use liminika_shadow::{
    ContinuationAction, ExpansionPolicy, NullContextProvider, ProbeOp, ProbeOpKind,
    SYNTHETIC_CONFINED_CANARY_ASCII, SlotStrategy, TELEMETRY_FLAG_DENY_PRUNED,
    TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE, TELEMETRY_FLAG_PARETO_ACTIVE,
    TELEMETRY_FLAG_PREFIX_REUSED,
};

use crate::error::KitError;
use crate::shadow::control::{
    CompositeBranchInput, CompositeTurnRequest, ShadowAblationStage, ShadowCompositeBoard,
    ShadowLaneFragment, ShadowLlamaConfinedInput, ShadowLlamaTurnInput,
    reset_shadow_llama_public_session,
};
use crate::shadow::verify::llama_target::{
    BridgeClearanceDriver, CONFINED_SPACE, DeterministicLlamaTransport, JP_DENY_RESIDUAL,
    JP_DENY_WORD, PUBLIC_SPACE, QueuedResponse, build_rich_template, compile_bridge_blueprint,
    conf_err, confined_slot_sse, det_err, golden_settled_sse, new_bridge_runtime, ni_err,
    null_timings_chunked_sse, openai_settled_sse, unresolved_slot_sse,
};
use crate::shadow::verify::runtime_target::synthetic_confined_root_spec;
use crate::shadow::verify::{VerifyHitCounts, VerifyViolation};

fn check_token_event_scrub(hits: &mut VerifyHitCounts) -> Result<(), VerifyViolation> {
    let mut text = String::with_capacity(96);
    text.push_str(SYNTHETIC_CONFINED_CANARY_ASCII);
    let mut ev = TokenEvent::default();
    ev.text = text;
    ev.scrub();
    if !ev.text.is_empty() || ev.text.capacity() != 0 || ev.logprob.is_some() {
        return Err(ni_err(0, 2, 141));
    }
    hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);
    Ok(())
}

/// Runs the explicit static Stage `0..=5` edge matrix for the `Shadow` x `LlamaSidecarClient`
/// bridge (decoupled from `ShadowLlamaBridgeTarget::evaluate_schedule_with_hits` so schedule
/// shrinking via `ddmin` stays strictly 1-minimal and zero-overhead):
/// - `TokenEvent::scrub()` full-capacity clearing;
/// - Stage `0` (`Autonomous`) zero-post fail-closed rejection;
/// - Stage `1..=5` wire JSON differentiation (`stop`, `grammar`, `seed`, `packed_context`,
///   ASCII + Japanese `Deny` excision with residual verification, `partition == None` projection,
///   Stage `4` `sector_prior_hit`, and chunked `timings: null` resilience);
/// - Post-invalidation unresolved `id_slot: -1` public prefix rejection (asserting
///   `prefix_hint.is_some()` and wire `"cache_prompt":false` from the fail-closed dirty-slot latch
///   before confirming `active_public_prefix_digest().is_none()`);
/// - Confined `/slots/1?action=erase` HTTP `404` and `405` fail-closed KV taint latching.
///
/// # Errors
/// Returns [`VerifyViolation`] if any static matrix contract fails.
pub fn verify_llama_bridge_static_matrix(
    seed: u64,
    hits: &mut VerifyHitCounts,
) -> Result<(), VerifyViolation> {
    check_token_event_scrub(hits)?;
    let bp = compile_bridge_blueprint().ok_or(det_err(0, 1, 270))?;
    let target = LoopbackTarget::ipv4_loopback(18_080).map_err(|_| conf_err(0, 1, 366))?;
    let mut drv = BridgeClearanceDriver::new(&bp).ok_or(det_err(0, 1, 270))?;
    let rt = new_bridge_runtime(&bp).ok_or(det_err(0, 1, 271))?;
    let mut board =
        ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::Autonomous)
            .map_err(|_| det_err(0, 1, 272))?
            .with_runtime(rt, PUBLIC_SPACE);

    let axis = AxisId::new(0).ok_or(det_err(0, 1, 273))?;
    let mut transport = DeterministicLlamaTransport::new();
    for resp in [
        QueuedResponse::public(golden_settled_sse("s1-", "ok", "ok", false), 64),
        QueuedResponse::public(golden_settled_sse("s2-", "prime", "prime", false), 64),
        QueuedResponse::public(null_timings_chunked_sse("reuse"), 7),
        QueuedResponse::public(golden_settled_sse("s3-", "d1", "d1", true), 9),
        QueuedResponse::public(golden_settled_sse("s3n-", "nopart", "nopart", false), 64),
        QueuedResponse::public(golden_settled_sse("s4-", "pareto", "pareto", true), 9),
        QueuedResponse::public(golden_settled_sse("s4r-", "prior", "prior", false), 64),
        QueuedResponse::public(golden_settled_sse("s5-", "fusion", "fusion", true), 7),
        QueuedResponse::public(unresolved_slot_sse("unres"), 7),
        QueuedResponse::confined_high_latency(confined_slot_sse(
            1,
            SYNTHETIC_CONFINED_CANARY_ASCII,
        )),
        QueuedResponse::confined_high_latency(confined_slot_sse(
            1,
            SYNTHETIC_CONFINED_CANARY_ASCII,
        )),
    ] {
        transport.push_response(resp);
    }
    transport.push_erase_status(404);
    transport.push_erase_status(405);

    let mut client = LlamaSidecarClient::new(transport, SidecarClientConfig::new(axis));
    let mut sink = CoalescingEventRing::<32>::new();
    let template = build_rich_template(target, seed, 1_700_000_120).ok_or(det_err(0, 1, 274))?;

    // 1. Stage 0 (`Autonomous`) rejects fail-closed with 0 transport calls and 0 telemetry.
    let err0 = drv
        .run_public(&mut board, &mut client, &template, &mut sink)
        .map_err(|()| conf_err(0, 1, 360))?;
    if err0 != Err(KitError::Llama(LlamaClientError::InvalidRequest))
        || client.transport().total_posts != 0
        || board.state_snapshot().telemetry_total_recorded != 0
    {
        return Err(conf_err(0, 1, 361));
    }
    hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);

    // 2. Stage 1 (`Passthrough`): cache_prompt:false, no n_keep, no Shadow text.
    let mut req_stage = template.clone();
    req_stage.ablation_stage = Some(ShadowAblationStage::Passthrough);
    let out1 = drv
        .run_public(&mut board, &mut client, &req_stage, &mut sink)
        .map_err(|()| det_err(1, 1, 275))?
        .map_err(|_| det_err(1, 1, 276))?;
    let t1 = out1.inference.server_timings.ok_or(det_err(1, 1, 277))?;
    if out1.inference.text != "s1-ok"
        || t1.prompt_ms.is_some()
        || t1.predicted_ms.is_none()
        || t1.tokens_cached != Some(16)
        || out1.inference.top_candidates_observed == 0
        || out1.inference.kv_prefix_reused
    {
        return Err(det_err(1, 1, 278));
    }

    // 3. Stage 2 (`FramePartition`): ASCII + Japanese Deny excision + StablePrefix n_keep.
    req_stage.ablation_stage = Some(ShadowAblationStage::FramePartition);
    let out2 = drv
        .run_public(&mut board, &mut client, &req_stage, &mut sink)
        .map_err(|()| det_err(2, 1, 275))?
        .map_err(|_| det_err(2, 1, 279))?;
    if out2.inference.text != "s2-prime"
        || !out2.shadow.event.has_flag(TELEMETRY_FLAG_DENY_PRUNED)
        || out2.prefix_hint.is_none()
    {
        return Err(conf_err(2, 1, 362));
    }

    // 4. Stage 2 repeat with chunked `"timings":null` and finite logprob (`-125` milli-nats).
    let out2b = drv
        .run_public(&mut board, &mut client, &req_stage, &mut sink)
        .map_err(|()| det_err(3, 1, 275))?
        .map_err(|_| det_err(3, 1, 280))?;
    if out2b.inference.text != "reuse"
        || !out2b.inference.kv_prefix_reused
        || !out2b.shadow.event.has_flag(TELEMETRY_FLAG_PREFIX_REUSED)
        || out2b.inference.server_timings.is_some()
        || out2b.inference.last_token_logprob_milli != Some(-125)
    {
        return Err(det_err(3, 1, 281));
    }

    // 5. Stage 3 (`SingleStepExpand`) + `partition == None` branch projection.
    req_stage.ablation_stage = Some(ShadowAblationStage::SingleStepExpand);
    let out3 = drv
        .run_public(&mut board, &mut client, &req_stage, &mut sink)
        .map_err(|()| det_err(4, 1, 275))?
        .map_err(|_| det_err(4, 1, 282))?;
    if out3.inference.text != "s3-d1" {
        return Err(det_err(4, 1, 282));
    }

    let mut in3_nopart = ShadowLlamaTurnInput::new(PublicCompletionRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        PublicText::new("No partition query\n"),
    ));
    in3_nopart.ablation_stage = Some(ShadowAblationStage::SingleStepExpand);
    in3_nopart.depth1_branches[0] = Some(CompositeBranchInput::interior(8));
    in3_nopart.depth1_branches[1] = Some(CompositeBranchInput::interior(48));
    in3_nopart.depth1_branch_contexts[0] =
        ShadowLaneFragment::parse_public("branch_nopart_ctx").ok();
    in3_nopart.depth1_branch_prefills[0] = GuidedPrefill::from_static("NOPART: ").ok();
    let out3n = drv
        .run_public(&mut board, &mut client, &in3_nopart, &mut sink)
        .map_err(|()| det_err(5, 1, 275))?
        .map_err(|_| det_err(5, 1, 283))?;
    if out3n.inference.text != "s3n-nopart" || out3n.shadow.partition.is_some() {
        return Err(det_err(5, 1, 284));
    }

    // 6. Stage 4 (`FullTreeSearch`) x2 verifying Box-Pareto and `sector_prior_hit`.
    req_stage.ablation_stage = Some(ShadowAblationStage::FullTreeSearch);
    let out4 = drv
        .run_public(&mut board, &mut client, &req_stage, &mut sink)
        .map_err(|()| det_err(6, 1, 275))?
        .map_err(|_| det_err(6, 1, 285))?;
    if out4.inference.text != "s4-pareto"
        || !out4.shadow.event.has_flag(TELEMETRY_FLAG_PARETO_ACTIVE)
        || out4
            .shadow
            .event
            .has_flag(TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE)
    {
        return Err(det_err(6, 1, 286));
    }
    let out4b = drv
        .run_public(&mut board, &mut client, &req_stage, &mut sink)
        .map_err(|()| det_err(6, 1, 275))?
        .map_err(|_| det_err(6, 1, 285))?;
    if out4b.inference.text != "s4r-prior" || !out4b.shadow.sector_prior_hit {
        return Err(det_err(6, 1, 286));
    }

    // 7. Stage 5 (`ExternalScoreFusion`).
    req_stage.ablation_stage = Some(ShadowAblationStage::ExternalScoreFusion);
    let out5 = drv
        .run_public(&mut board, &mut client, &req_stage, &mut sink)
        .map_err(|()| det_err(7, 1, 275))?
        .map_err(|_| det_err(7, 1, 287))?;
    if out5.inference.text != "s5-fusion"
        || !out5
            .shadow
            .event
            .has_flag(TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE)
    {
        return Err(det_err(7, 1, 288));
    }

    // 8. Post-invalidation unresolved `id_slot: -1` fails closed on both wire caching and commit:
    // invalidating prior slot state latches dirty so the next turn forces `cache_prompt:false`,
    // and unresolved `id_slot: -1` refuses to commit any active prefix digest.
    client.invalidate_public_prefix_cache();
    let mut in_unres = template;
    in_unres.ablation_stage = Some(ShadowAblationStage::FramePartition);
    in_unres.shared_kv_slot_id = 0;
    let out_unres = drv
        .run_public(&mut board, &mut client, &in_unres, &mut sink)
        .map_err(|()| conf_err(8, 1, 363))?
        .map_err(|_| det_err(8, 1, 289))?;
    let last_unres_body = client
        .transport()
        .public_bodies
        .last()
        .map(String::as_str)
        .unwrap_or("");
    if out_unres.inference.text != "unres"
        || out_unres.prefix_hint.is_none()
        || !last_unres_body.contains("\"cache_prompt\":false")
        || client.active_public_prefix_digest().is_some()
    {
        return Err(conf_err(8, 1, 364));
    }
    hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);

    verify_stage_wire_bodies(&client.transport().public_bodies)?;

    // 9. Confined erase refusal (HTTP 404 and 405) must latch KV taint fail-closed.
    let dummy_op = ProbeOp {
        step_index: 9,
        kind: ProbeOpKind::SyntheticConfinedIntervention,
        ablation_code: 5,
        scope_bits: 0b0011,
        hop_budget: 4,
        cost_a: 12,
        cost_b: 24,
        conflict_q7: 16,
        external_delta: 0,
        seed_mix: seed,
    };
    let conf_root = synthetic_confined_root_spec(&dummy_op);
    for (idx, status_tag) in [404u16, 405u16].into_iter().enumerate() {
        let mut conf_req = LoopbackConfinedRequest::new(
            target,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            ConfinedText::new(format!(
                "secret {SYNTHETIC_CONFINED_CANARY_ASCII} {status_tag}"
            )),
        );
        conf_req.dedicated_slot_id = Some(1);
        let (plan, conf_res) = drv
            .run_confined(
                &mut board,
                &mut client,
                ShadowLlamaConfinedInput {
                    root_spec: &conf_root,
                    children: &[],
                    request: &conf_req,
                    commit_target: Some(CONFINED_SPACE),
                    now_unix_sec: 1_700_000_200 + idx as u64 * 10,
                },
                &mut sink,
            )
            .map_err(|()| conf_err(9 + idx as u64, 2, 374))?
            .map_err(|_| conf_err(9 + idx as u64, 2, 375))?;
        if matches!(plan.action(), ContinuationAction::HaltFailClosed { .. })
            || !conf_res.kv_tainted_by_confined
            || !conf_res.cache_prompt_forced_off
        {
            return Err(conf_err(9 + idx as u64, 2, 376));
        }
        hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);
    }

    if !client.transport().path_ok || !client.transport().confined_wire_ok {
        return Err(conf_err(11, 1, 377));
    }

    verify_openai_chat_mild_latency_and_pareto_winner(&bp, target, hits)?;
    Ok(())
}

fn verify_openai_chat_mild_latency_and_pareto_winner(
    bp: &liminika_runtime::GraphBlueprint,
    target: LoopbackTarget,
    hits: &mut VerifyHitCounts,
) -> Result<(), VerifyViolation> {
    let mut drv = BridgeClearanceDriver::new(bp).ok_or(det_err(12, 1, 294))?;
    let rt = new_bridge_runtime(bp).ok_or(det_err(12, 1, 295))?;
    let mut board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .map_err(|_| det_err(12, 1, 296))?
    .with_runtime(rt, PUBLIC_SPACE);

    let axis = AxisId::new(0).ok_or(det_err(12, 1, 297))?;
    let mut transport = DeterministicLlamaTransport::new();
    // Turn 1 returns mild healthy latency (ttft=500ms, itl=40ms -> pressure_q15 > 0,
    // headroom_q7 >= 96, pressured=false), testing both Stage 2 clamp_dimensions(1, 1) and
    // Stage 3 MultiSlotParallel KV prefix continuity.
    transport.push_response(QueuedResponse::public_with_latency(
        openai_settled_sse("chat-", "prime", Some(0)),
        17,
        500,
        40,
    ));
    transport.push_response(QueuedResponse::public_with_latency(
        openai_settled_sse("chat-", "reuse-s2", Some(0)),
        17,
        500,
        40,
    ));
    transport.push_response(QueuedResponse::public_with_latency(
        openai_settled_sse("chat-", "reuse-s3", Some(0)),
        17,
        500,
        40,
    ));
    transport.push_response(QueuedResponse::public(
        openai_settled_sse("chat-", "noslot-prime", None),
        17,
    ));
    transport.push_response(QueuedResponse::public(
        openai_settled_sse("chat-", "noslot-hit", None),
        17,
    ));
    transport.push_response(QueuedResponse::public(
        openai_settled_sse("chat-", "noslot-switch", None),
        17,
    ));
    transport.push_response(QueuedResponse::public(
        openai_settled_sse("chat-", "unres-neg1", Some(-1)),
        17,
    ));

    let mut client = LlamaSidecarClient::new(transport, SidecarClientConfig::new(axis));
    let mut sink = CoalescingEventRing::<32>::new();

    let jp_phrase_deny = "\u{79D8}\u{5BC6}\u{306E}\u{9375}";
    let jp_pull_with_particles = concat!(
        "\u{4ECA}\u{65E5}\u{306E}\u{79D8}\u{5BC6}\u{306E}\u{9375}",
        "\u{3068}\u{5929}\u{6C17}\u{306E}\u{78BA}\u{8A8D}"
    );
    let mut chat_in = ShadowLlamaTurnInput::new_chat(
        target,
        PublicText::new("local"),
        PublicText::new("Summarize weather"),
    )
    .with_temperature_milli(250)
    .map_err(|_| det_err(12, 1, 298))?;
    chat_in.request.system_prompt = Some(PublicText::new("base_chat_policy"));
    chat_in.request.grammar =
        Some(GbnfGrammar::try_new("root ::= [a-zA-Z0-9 -]+").map_err(|_| det_err(12, 1, 298))?);
    chat_in.anchor = Some(
        ShadowLaneFragment::parse_public("stable_anchor_rule").map_err(|_| det_err(12, 1, 298))?,
    );
    chat_in.deny =
        Some(ShadowLaneFragment::parse_public(jp_phrase_deny).map_err(|_| det_err(12, 1, 298))?);
    chat_in.pull = Some(
        ShadowLaneFragment::parse_public(jp_pull_with_particles)
            .map_err(|_| det_err(12, 1, 298))?,
    );
    chat_in.ablation_stage = Some(ShadowAblationStage::FramePartition);

    // 1. OpenAI Turn 1 (cold prime): single system message, DynamicTail prepended to user,
    //    Japanese particle preserved, phrase Deny excised, grammar/temp/cache_prompt/id_slot set.
    let o1 = drv
        .run_public(&mut board, &mut client, &chat_in, &mut sink)
        .map_err(|()| det_err(12, 1, 299))?
        .map_err(|_| det_err(12, 1, 300))?;
    if o1.inference.text != "chat-prime"
        || o1.prefix_hint.is_none()
        || o1.inference.kv_prefix_reused
    {
        return Err(det_err(12, 1, 301));
    }
    let w1 = client
        .transport()
        .public_bodies
        .first()
        .map(String::as_str)
        .unwrap_or("");
    if w1.matches("\"role\":\"system\"").count() != 1
        || w1.matches("\"role\":\"user\"").count() != 1
        || w1.contains("\"n_keep\"")
        || !w1.contains("\"cache_prompt\":true")
        || !w1.contains("\"id_slot\":0")
        || !w1.contains("\"temperature\":0.25")
        || !w1.contains("\"grammar\":")
        || w1.matches(jp_phrase_deny).count() != 1
        || !w1.contains("\u{4ECA}\u{65E5}\u{306E}")
        || !w1.contains("\u{5929}\u{6C17}\u{306E}\u{78BA}\u{8A8D}")
    {
        return Err(conf_err(12, 1, 385));
    }

    // 2. OpenAI Turn 2 (Stage 2) under mild healthy latency from Turn 1: `clamp_dimensions(1, 1)`
    //    keeps `SharedSingleSlot` valid (never `InvalidBudget`) and reuses the KV prefix.
    let o2 = drv
        .run_public(&mut board, &mut client, &chat_in, &mut sink)
        .map_err(|()| det_err(13, 1, 302))?
        .map_err(|_| det_err(13, 1, 303))?;
    let part2 = o2.shadow.partition.ok_or(det_err(13, 1, 304))?;
    if !matches!(part2.slot_strategy, SlotStrategy::SharedSingleSlot)
        || o2.inference.text != "chat-reuse-s2"
        || o2.prefix_hint.is_none()
        || !o2.inference.kv_prefix_reused
        || !o2.shadow.event.has_flag(TELEMETRY_FLAG_PREFIX_REUSED)
    {
        return Err(det_err(13, 1, 305));
    }

    // 2b. OpenAI Turn 3 (Stage 3 `SingleStepExpand`) under mild healthy latency: SlotStrategy
    //     transitions to `MultiSlotParallel { max_slots: 4 }`, yet KV prefix reuse stays active
    //     and matches `TELEMETRY_FLAG_PREFIX_REUSED` 1:1.
    let mut chat_s3 = chat_in.clone();
    chat_s3.ablation_stage = Some(ShadowAblationStage::SingleStepExpand);
    let o2b = drv
        .run_public(&mut board, &mut client, &chat_s3, &mut sink)
        .map_err(|()| det_err(13, 1, 302))?
        .map_err(|_| det_err(13, 1, 303))?;
    let part2b = o2b.shadow.partition.ok_or(det_err(13, 1, 304))?;
    if !matches!(part2b.slot_strategy, SlotStrategy::MultiSlotParallel { .. })
        || o2b.inference.text != "chat-reuse-s3"
        || o2b.prefix_hint.is_none()
        || !o2b.inference.kv_prefix_reused
        || !o2b.shadow.event.has_flag(TELEMETRY_FLAG_PREFIX_REUSED)
    {
        return Err(det_err(13, 1, 305));
    }

    // 3. Symmetric public session reset + OpenAI SSE omitting `id_slot`: cold prime tracks
    //    prefix digest, warm repeat with `cache_n > 0` confirms `kv_prefix_reused == true`,
    //    different prefix fires `cache_prompt: false`, and unresolved `id_slot: -1` fails closed.
    let fresh_rt = new_bridge_runtime(bp).ok_or(det_err(14, 1, 306))?;
    reset_shadow_llama_public_session(&mut board, &mut client, Some((fresh_rt, PUBLIC_SPACE)));
    if board.state_snapshot().telemetry_total_recorded != 0
        || board.state_snapshot().latest_prefix_digest != 0
        || client.active_public_prefix_digest().is_some()
    {
        return Err(det_err(14, 1, 307));
    }
    let o3 = drv
        .run_public(&mut board, &mut client, &chat_in, &mut sink)
        .map_err(|()| det_err(14, 1, 308))?
        .map_err(|_| det_err(14, 1, 309))?;
    if o3.inference.text != "chat-noslot-prime"
        || o3.inference.kv_prefix_reused
        || client.active_public_prefix_digest().is_none()
    {
        return Err(conf_err(14, 1, 386));
    }
    let o3_hit = drv
        .run_public(&mut board, &mut client, &chat_in, &mut sink)
        .map_err(|()| det_err(14, 1, 308))?
        .map_err(|_| det_err(14, 1, 309))?;
    if o3_hit.inference.text != "chat-noslot-hit"
        || !o3_hit.inference.kv_prefix_reused
        || client.active_public_prefix_digest().is_none()
    {
        return Err(conf_err(14, 1, 386));
    }
    let mut chat_prefix_b = chat_in.clone();
    chat_prefix_b.anchor = Some(
        ShadowLaneFragment::parse_public("different_anchor_rule_b")
            .map_err(|_| det_err(14, 1, 308))?,
    );
    let o3_sw = drv
        .run_public(&mut board, &mut client, &chat_prefix_b, &mut sink)
        .map_err(|()| det_err(14, 1, 308))?
        .map_err(|_| det_err(14, 1, 309))?;
    if o3_sw.inference.text != "chat-noslot-switch"
        || !o3_sw.inference.cache_prompt_forced_off
        || o3_sw.inference.kv_prefix_reused
        || !client.transport().last_public_cache_false
        || client.active_public_prefix_digest().is_none()
    {
        return Err(conf_err(14, 1, 386));
    }
    let o3_neg1 = drv
        .run_public(&mut board, &mut client, &chat_in, &mut sink)
        .map_err(|()| det_err(14, 1, 308))?
        .map_err(|_| det_err(14, 1, 309))?;
    if o3_neg1.inference.text != "chat-unres-neg1"
        || !o3_neg1.inference.cache_prompt_forced_off
        || o3_neg1.inference.kv_prefix_reused
        || client.active_public_prefix_digest().is_some()
    {
        return Err(conf_err(14, 1, 386));
    }

    // 4. OpenAI + explicit `n_keep` rejected fail-closed even on Stage 1 Passthrough with 0 posts.
    let posts_before = client.transport().total_posts;
    let mut bad_oai = chat_in;
    bad_oai.ablation_stage = Some(ShadowAblationStage::Passthrough);
    bad_oai.request.n_keep = Some(16);
    let err_nk = drv
        .run_public(&mut board, &mut client, &bad_oai, &mut sink)
        .map_err(|()| conf_err(15, 1, 387))?;
    if err_nk != Err(KitError::Llama(LlamaClientError::InvalidRequest))
        || client.transport().total_posts != posts_before
    {
        return Err(conf_err(15, 1, 388));
    }
    hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);

    // 5. Stage 4 Box-Pareto winner matches `PublicShadowTelemetryEvent.winner_branch_tag` even
    //    when multi-axis Box-Pareto overrides a close-cost scalar slot-0 lead.
    let mut noisy_b0 = CompositeBranchInput::interior(20);
    noisy_b0.conflict_q7 = 96;
    noisy_b0.confidence_q7 = 48;
    let mut clean_b1 = CompositeBranchInput::interior(22);
    clean_b1.conflict_q7 = 0;
    clean_b1.confidence_q7 = 128;
    let mut pareto_req = CompositeTurnRequest {
        ablation_stage: Some(ShadowAblationStage::FullTreeSearch),
        ..CompositeTurnRequest::default()
    };
    pareto_req.depth1_branches[0] = Some(noisy_b0);
    pareto_req.depth1_branches[1] = Some(clean_b1);
    let pareto_out = board
        .step_public(&pareto_req, &NullContextProvider)
        .map_err(|_| det_err(16, 1, 310))?;
    let unpacked = pareto_out
        .event
        .route_lineage()
        .ok_or(det_err(16, 1, 311))?;
    if pareto_out.selected_branch_depth != 1
        || pareto_out.selected_branch_slot != Some(1)
        || unpacked.depth() != 1
        || unpacked.slots()[0] != 1
        || pareto_out.event.winner_effective_cost != 22
    {
        return Err(det_err(16, 1, 312));
    }

    if !client.transport().path_ok {
        return Err(conf_err(16, 1, 389));
    }
    Ok(())
}

fn verify_stage_wire_bodies(bodies: &[String]) -> Result<(), VerifyViolation> {
    if bodies.len() != 9 {
        return Err(det_err(0, 1, 290));
    }
    let (w1, w2, w2_reuse, w3, w3n, w4, w5) = (
        &bodies[0], &bodies[1], &bodies[2], &bodies[3], &bodies[4], &bodies[5], &bodies[7],
    );
    if !w1.contains("\"cache_prompt\":false")
        || w1.contains("\"n_keep\"")
        || w1.contains("anchor_grounding")
        || !w1.contains("\"stop\":[\"\\nEND\"]")
        || !w1.contains("\"grammar\":")
        || !w1.contains("\"seed\":")
        || !w1.contains("base_packed_ctx")
    {
        return Err(det_err(1, 1, 291));
    }
    if !w2.contains("\"cache_prompt\":false")
        || w2.contains("\"n_keep\":")
        || !w2_reuse.contains("\"cache_prompt\":true")
        || !w2_reuse.contains("\"n_keep\":")
        || w2.matches("forbidden_secret").count() != 1
        || w2.matches(JP_DENY_WORD).count() != 1
        || !w2.contains(JP_DENY_RESIDUAL)
    {
        return Err(conf_err(2, 1, 365));
    }
    if !w3.contains("branch_d1_ctx_alpha")
        || !w3.contains("D1: ")
        || !w3n.contains("branch_nopart_ctx")
        || !w3n.contains("NOPART: ")
        || !w4.contains("branch_d2_ctx_pareto")
        || !w4.contains("PARETO: ")
        || w4.contains("branch_d2_ctx_fusion")
        || !w5.contains("branch_d2_ctx_fusion")
        || !w5.contains("FUSION: ")
    {
        return Err(det_err(6, 1, 292));
    }
    let stages = [w1, w2, w3, w4, w5];
    for i in 0..stages.len() {
        for j in (i + 1)..stages.len() {
            if stages[i] == stages[j] {
                return Err(det_err(i as u64, 1, 293));
            }
        }
    }
    Ok(())
}
