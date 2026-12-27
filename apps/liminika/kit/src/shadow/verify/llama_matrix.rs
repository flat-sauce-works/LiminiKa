// name: apps/liminika/kit/src/shadow/verify/llama_matrix.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Explicit static Stage `0..=5` edge matrix ([`verify_llama_bridge_static_matrix`]) for the
//! upward `feature = "llama"` `Shadow` x `LlamaSidecarClient` bridge (`0` float, `0` OS I/O,
//! `0` TCP sockets), decoupled from [`crate::shadow::verify::ShadowLlamaBridgeTarget`] so
//! schedule shrinking via `ddmin` stays strictly 1-minimal and zero-overhead.

use liminika_llama::{
    GuidedPrefill, LlamaClientError, LlamaSidecarClient, LoopbackConfinedRequest, LoopbackTarget,
    PublicCompletionRequest, SidecarClientConfig, TokenEvent, WireDialect,
};
use liminika_llm::confinement::{ConfinedText, PublicText};
use liminika_llm::diagnostics::CoalescingEventRing;
use liminika_runtime::AxisId;
use liminika_shadow::{
    ContinuationAction, ExpansionPolicy, ProbeOp, ProbeOpKind, SYNTHETIC_CONFINED_CANARY_ASCII,
    TELEMETRY_FLAG_DENY_PRUNED, TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE, TELEMETRY_FLAG_PARETO_ACTIVE,
    TELEMETRY_FLAG_PREFIX_REUSED,
};

use crate::error::KitError;
use crate::shadow::control::{
    CompositeBranchInput, ShadowAblationStage, ShadowCompositeBoard, ShadowLaneFragment,
    ShadowLlamaConfinedInput, ShadowLlamaTurnInput,
};
use crate::shadow::verify::llama_target::{
    BridgeClearanceDriver, CONFINED_SPACE, DeterministicLlamaTransport, JP_DENY_RESIDUAL,
    JP_DENY_WORD, PUBLIC_SPACE, QueuedResponse, build_rich_template, compile_bridge_blueprint,
    conf_err, confined_slot_sse, det_err, golden_settled_sse, new_bridge_runtime, ni_err,
    null_timings_chunked_sse, unresolved_slot_sse,
};
use crate::shadow::verify::targets::synthetic_confined_root_spec;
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
/// - Cold-cache unresolved `id_slot: -1` public prefix rejection (asserting `prefix_hint.is_some()`
///   and wire `"cache_prompt":true` before confirming `active_public_prefix_digest().is_none()`);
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

    // 8. Cold-cache public unresolved `id_slot: -1` fails closed on prefix commit:
    // explicitly clear prior slot state first so `commit_on_success` is armed on send.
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
        || !last_unres_body.contains("\"cache_prompt\":true")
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
    Ok(())
}

fn verify_stage_wire_bodies(bodies: &[String]) -> Result<(), VerifyViolation> {
    if bodies.len() != 9 {
        return Err(det_err(0, 1, 290));
    }
    let (w1, w2, w3, w3n, w4, w5) = (
        &bodies[0], &bodies[1], &bodies[3], &bodies[4], &bodies[5], &bodies[7],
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
    if !w2.contains("\"cache_prompt\":true")
        || !w2.contains("\"n_keep\":")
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
