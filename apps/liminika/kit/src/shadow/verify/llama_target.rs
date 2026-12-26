// name: apps/liminika/kit/src/shadow/verify/llama_target.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Upward `feature = "llama"` conformance target ([`ShadowLlamaBridgeTarget`]) exercising the
//! `ShadowCompositeBoard` x `LlamaSidecarClient` composition over a deterministic in-memory
//! `StreamTransport` (`0` float, `0` OS I/O, `0` TCP sockets, `0` new `declassify` calls):
//! - Stage `0` (`Autonomous`) fail-closed rejection with `0` transport calls and `0` telemetry.
//! - Stage `1..=5` real wire JSON differentiation, `partition == None` branch projection, and
//!   UTF-8 ASCII + Japanese `Deny` excision.
//! - Paired-world `Confined` 0-bit non-interference (`INV-09`), `cache_prompt: false`,
//!   `/slots/{id}?action=erase`, immediate `Public` prefix invalidation, `TokenEvent::scrub`
//!   full-capacity clearing, and synthetic canary non-exposure.
//! - Intermediate `id_slot: -1` settling vs unresolved `id_slot: -1` fail-closed tainting, plus
//!   JSON `null` `timings` / `logprob` resilience with pure-integer assertions.

use std::collections::VecDeque;
use std::io::Cursor;

use liminika_llama::{
    ConfinedBearerToken, ConfinedTurnResult, GuidedPrefill, LlamaClientError, LlamaSidecarClient,
    LoopbackAttemptPermit, LoopbackConfinedRequest, LoopbackEndpoint, LoopbackErasePermit,
    LoopbackTarget, PublicCompletionRequest, SidecarClientConfig, SsePostParams, StreamControl,
    StreamTransport, TokenEvent, TransportTurnTiming, WireDialect, stream_http_sse,
};
use liminika_llm::confinement::{ConfinedText, PublicText, REDACTED_LABEL};
use liminika_llm::diagnostics::{CoalescingEventRing, EventSink};
use liminika_runtime::{
    AgeEpochs, AxisId, DecayUnitSec, GraphBlueprint, KernelInput, LACUNA_CODE_EXTERIOR,
    NoopStateStore, PortObservation, Q7_MAX, Runtime, ScopeFrame, ScopeMasks, SpaceId,
    StaticTelemetrySource, StepBudget, StepOutcome, StepRequest, WallClockSec,
    compile_spec_to_blueprint, default_runtime_bounds, default_runtime_residual,
    find_host_path_fragment,
};
use liminika_shadow::{
    ConfinedContinuationPlan, ExpansionPolicy, ExternalScoreSlot, NullContextProvider, ProbeOp,
    ProbeOpKind, SYNTHETIC_CONFINED_CANARY_ASCII, TELEMETRY_FLAG_DENY_PRUNED,
    TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE, TELEMETRY_FLAG_PARETO_ACTIVE,
    TELEMETRY_FLAG_PREFIX_REUSED,
};
use liminika_spec::parse_and_validate_lmnk;

use crate::error::KitError;
use crate::shadow::control::{
    CompositeBranchInput, ShadowAblationStage, ShadowCompositeBoard, ShadowLaneFragment,
    ShadowLlamaConfinedInput, ShadowLlamaTurnInput, ShadowLlamaTurnOutcome,
    execute_shadow_llama_confined_turn, execute_shadow_llama_public_turn,
};
use crate::shadow::verify::targets::{
    SharedMemorySink, contains_synthetic_canary, synthetic_confined_root_spec,
    verify_paired_runtime_mirror_and_ni, violation,
};
use crate::shadow::verify::{
    InvariantCheckKind, MAX_CONFORMANCE_SEEDS, MAX_PROBE_SCHEDULE_STEPS, VerifyHitCounts,
    VerifySuiteConfig, VerifySuiteReport, VerifyTargetKind, VerifyTargetPort, VerifyTargetSelector,
    VerifyViolation, run_conformance_for_target_with_hits,
};

const LLAMA_BRIDGE_BLUEPRINT: &str = r#"// name: verify_llama_bridge_dual_zone.lmnk
// SPDX-License-Identifier: MIT OR Apache-2.0

lmnk 1.0

space root_public {
    cadence = 1h
    port anchor_port { slot = 0 role = anchor tags = pinned_guard restrict = pinned }
    port pub_port    { slot = 1 role = subspace restrict = pinned }
    port egress_port { slot = 2 role = subspace tags = egress_sink }
    port local_port  { slot = 3 role = subspace }
    lane public_egress_lane {
        ports = anchor_port | pub_port | egress_port
        required = anchor_port | egress_port
        bypass_ok = true
        egress_path = true
    }
    lane public_lane { ports = anchor_port | pub_port required = anchor_port bypass_ok = true }
    lane local_lane  { ports = anchor_port | local_port required = anchor_port | local_port bypass_ok = true }
}

space public_branch {
    parents = root_public:pub_port
    cadence = 1h
    port anchor_port { slot = 0 role = anchor tags = pinned_guard restrict = pinned }
    port pub_port    { slot = 1 role = subspace restrict = pinned }
    port egress_port { slot = 2 role = subspace tags = egress_sink }
    lane public_egress_lane {
        ports = anchor_port | pub_port | egress_port
        required = anchor_port | egress_port
        bypass_ok = true
        egress_path = true
    }
    lane public_lane { ports = anchor_port | pub_port required = anchor_port bypass_ok = true }
}

space confined_branch {
    parents = root_public:local_port
    zone = confined
    tags = secret
    cadence = 10m
}
"#;

const PUBLIC_SPACE: SpaceId = SpaceId(1);
const CONFINED_SPACE: SpaceId = SpaceId(2);
const JP_DENY_WORD: &str = "\u{79D8}\u{5BC6}\u{9375}";

#[inline]
fn ni_err(step: u64, space: u32, code: u16) -> VerifyViolation {
    violation(
        InvariantCheckKind::ZeroBitNonInterference,
        step,
        space,
        code,
    )
}

#[inline]
fn det_err(step: u64, space: u32, code: u16) -> VerifyViolation {
    violation(
        InvariantCheckKind::MirrorReplayDeterminism,
        step,
        space,
        code,
    )
}

#[inline]
fn conf_err(step: u64, space: u32, code: u16) -> VerifyViolation {
    violation(InvariantCheckKind::FailClosedConfinement, step, space, code)
}

fn golden_settled_sse(head: &str, tail: &str, tok: &str) -> Vec<u8> {
    format!(
        concat!(
            "HTTP/1.1 200 OK\r\n\r\n",
            "data: {{\"content\":\"{head}\",\"stop\":false,\"id_slot\":-1,",
            "\"completion_probabilities\":[{{\"content\":\"{tok}\",\"prob\":0.92,\"logprob\":null,",
            "\"top_probs\":[{{\"content\":\"{tok}\",\"prob\":0.92}},{{\"content\":\"alt\",\"prob\":0.05}}]}}]}}\n\n",
            "data: {{\"content\":\"{tail}\",\"stop\":true,\"id_slot\":0,\"truncated\":false,",
            "\"tokens_cached\":16,\"tokens_predicted\":2,",
            "\"timings\":{{\"prompt_ms\":null,\"predicted_ms\":14.5,\"predicted_per_token_ms\":null,",
            "\"predicted_per_second\":-0.0,\"cache_n\":16,\"predicted_n\":2}}}}\n\n"
        ),
        head = head,
        tail = tail,
        tok = tok,
    )
    .into_bytes()
}

fn null_timings_sse(tok: &str) -> Vec<u8> {
    format!(
        concat!(
            "HTTP/1.1 200 OK\r\n\r\n",
            "data: {{\"content\":\"{tok}\",\"stop\":true,\"id_slot\":0,",
            "\"completion_probabilities\":[{{\"content\":\"{tok}\",\"logprob\":-0.125,",
            "\"top_logprobs\":[{{\"token\":\"{tok}\",\"logprob\":-0.125}}]}}],",
            "\"timings\":null}}\n\n"
        ),
        tok = tok,
    )
    .into_bytes()
}

fn unresolved_slot_sse(tok: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 200 OK\r\n\r\ndata: {{\"content\":\"{tok}\",\"stop\":true,\"id_slot\":-1}}\n\n"
    )
    .into_bytes()
}

fn confined_slot_sse(slot_id: u32, payload: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 200 OK\r\n\r\ndata: {{\"content\":\"{payload}\",\"stop\":true,\"id_slot\":{slot_id}}}\n\n"
    )
    .into_bytes()
}

struct DeterministicLlamaTransport {
    responses: VecDeque<Vec<u8>>,
    erase_statuses: VecDeque<u16>,
    public_bodies: Vec<String>,
    total_posts: u64,
    confined_cache_false_ok: bool,
    erase_slots: Vec<u32>,
}

impl DeterministicLlamaTransport {
    fn new() -> Self {
        Self {
            responses: VecDeque::new(),
            erase_statuses: VecDeque::new(),
            public_bodies: Vec::new(),
            total_posts: 0,
            confined_cache_false_ok: true,
            erase_slots: Vec::new(),
        }
    }

    fn push_response(&mut self, raw: Vec<u8>) {
        self.responses.push_back(raw);
    }

    fn push_erase_status(&mut self, status: u16) {
        self.erase_statuses.push_back(status);
    }
}

fn bytes_contain(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack.len() >= needle.len()
        && haystack.windows(needle.len()).any(|w| w == needle)
}

impl StreamTransport for DeterministicLlamaTransport {
    fn execute_sse_post(
        &mut self,
        params: SsePostParams<'_>,
        on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
    ) -> Result<TransportTurnTiming, LlamaClientError> {
        self.total_posts = self.total_posts.saturating_add(1);
        match params.permit {
            LoopbackAttemptPermit::Public(_) => {
                self.public_bodies
                    .push(String::from_utf8_lossy(params.body).into_owned());
            }
            LoopbackAttemptPermit::ConfinedInference(_) => {
                if !bytes_contain(params.body, b"\"cache_prompt\":false") {
                    self.confined_cache_false_ok = false;
                }
            }
        }
        let raw = self
            .responses
            .pop_front()
            .ok_or(LlamaClientError::ReadTimeout)?;
        let mut cursor = Cursor::new(raw);
        let summary = stream_http_sse(
            &mut cursor,
            params.dialect,
            params.max_response_bytes,
            on_event,
        )?;
        Ok(TransportTurnTiming {
            stream: summary,
            ttft_ms: Some(12),
            mean_itl_ms: Some(4),
        })
    }

    fn post_slot_erase(
        &mut self,
        _endpoint: LoopbackEndpoint,
        slot_id: u32,
        _auth: Option<&ConfinedBearerToken>,
        _permit: LoopbackErasePermit,
    ) -> Result<u16, LlamaClientError> {
        self.erase_slots.push(slot_id);
        Ok(self.erase_statuses.pop_front().unwrap_or(200))
    }
}

struct BridgeClearanceDriver {
    rt: Runtime,
    topology_crc32: u32,
    tick: u64,
}

impl BridgeClearanceDriver {
    fn new(bp: &GraphBlueprint) -> Option<Self> {
        let rt = new_bridge_runtime(bp)?;
        let topology_crc32 = rt.graph().node(PUBLIC_SPACE)?.topology_crc32;
        Some(Self {
            rt,
            topology_crc32,
            tick: 1_700_000_000,
        })
    }

    fn step_for_outcome(&mut self, focus_id: SpaceId) -> Option<StepOutcome> {
        self.tick = self.tick.saturating_add(1);
        let sig = self.rt.graph().node(focus_id)?.locality_sig_hint;
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b0111,
            read: 0b0111,
            write: 0b0111,
        });
        for obs in input.observations.iter_mut().take(3) {
            *obs = PortObservation {
                locality_sig: sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_EXTERIOR,
                policy_tag: 0,
                restrict_mask: 0,
                conflict_q7: 64,
                deficit_q7: 0,
                confidence_q7: Q7_MAX,
                obs_flags: 0,
                age_epochs: AgeEpochs::ZERO,
                reserved: 0,
            };
        }
        let telemetry = StaticTelemetrySource::new([1_024, 1_024]);
        let mut budget = StepBudget::new(8);
        self.rt
            .step_space(
                StepRequest {
                    focus_id,
                    base_input: &input,
                    query_sig: sig,
                    telemetry: &telemetry,
                    hop_budget: &mut budget,
                    now_unix_sec: WallClockSec::new(self.tick),
                },
                None,
            )
            .ok()
    }

    fn run_public<T: StreamTransport, S: EventSink>(
        &mut self,
        board: &mut ShadowCompositeBoard,
        client: &mut LlamaSidecarClient<T>,
        input: &ShadowLlamaTurnInput,
        llm_sink: &mut S,
    ) -> Result<Result<ShadowLlamaTurnOutcome, KitError>, ()> {
        let mut out = self.step_for_outcome(PUBLIC_SPACE).ok_or(())?;
        let clearance = out
            .decision
            .junctions
            .primary_action_clearance
            .take()
            .ok_or(())?;
        Ok(execute_shadow_llama_public_turn(
            board,
            client,
            input,
            &NullContextProvider,
            clearance,
            self.topology_crc32,
            llm_sink,
        ))
    }

    fn run_confined<T: StreamTransport, S: EventSink>(
        &mut self,
        board: &mut ShadowCompositeBoard,
        client: &mut LlamaSidecarClient<T>,
        input: ShadowLlamaConfinedInput<'_>,
        llm_sink: &mut S,
    ) -> Result<Result<(ConfinedContinuationPlan, ConfinedTurnResult), KitError>, ()> {
        let mut out = self.step_for_outcome(CONFINED_SPACE).ok_or(())?;
        let clearance = out
            .decision
            .junctions
            .primary_action_clearance
            .take()
            .ok_or(())?;
        Ok(execute_shadow_llama_confined_turn(
            board,
            client,
            input,
            &NullContextProvider,
            clearance,
            self.topology_crc32,
            llm_sink,
        ))
    }
}

fn compile_bridge_blueprint() -> Option<GraphBlueprint> {
    let ast = parse_and_validate_lmnk(LLAMA_BRIDGE_BLUEPRINT).ok()?;
    compile_spec_to_blueprint(
        &ast,
        "verify_llama_bridge_dual_zone.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .ok()
}

fn new_bridge_runtime(bp: &GraphBlueprint) -> Option<Runtime> {
    Runtime::new(
        bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::new(60),
        WallClockSec::new(1_700_000_000),
    )
    .ok()
}

fn build_rich_template(
    target: LoopbackTarget,
    seed_mix: u64,
    now_sec: u64,
) -> Option<ShadowLlamaTurnInput> {
    let anchor = ShadowLaneFragment::parse_public("anchor_grounding verified_facts").ok()?;
    let deny = ShadowLaneFragment::parse_public(format!("forbidden_secret {JP_DENY_WORD}")).ok()?;
    let pull = ShadowLaneFragment::parse_public(format!(
        "concise_answer forbidden_secret \u{8981}\u{7D04}{JP_DENY_WORD}\u{5B8C}\u{4E86}"
    ))
    .ok()?;
    let mut base_req = PublicCompletionRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        PublicText::new(format!("Question {}: summarize status\n", seed_mix & 0xFF)),
    );
    base_req.system_prompt = Some(PublicText::new("base_system_policy"));
    base_req.guided_prefill = Some(GuidedPrefill::from_static("Answer: ").ok()?);

    let mut input = ShadowLlamaTurnInput::new(base_req);
    input.anchor = Some(anchor);
    input.deny = Some(deny);
    input.pull = Some(pull);
    input.commit_runtime = true;
    input.now_unix_sec = now_sec;
    input.depth1_branches[0] = Some(CompositeBranchInput::interior(18));
    input.depth1_branches[1] = Some(CompositeBranchInput::interior(60));
    let mut d2_ext = CompositeBranchInput::interior(52);
    d2_ext.confidence_q7 = 128;
    d2_ext.external_score = ExternalScoreSlot {
        delta_cost: -48,
        confidence_q7: 128,
        signal_tag: 5,
    };
    let mut d2_pareto = CompositeBranchInput::interior(18);
    d2_pareto.confidence_q7 = 128;
    input.depth2_branches[0] = Some(d2_ext);
    input.depth2_branches[1] = Some(d2_pareto);
    input.depth1_branch_contexts[0] =
        Some(ShadowLaneFragment::parse_public("branch_d1_ctx_alpha").ok()?);
    input.depth2_branch_contexts[0] =
        Some(ShadowLaneFragment::parse_public("branch_d2_ctx_fusion").ok()?);
    input.depth2_branch_contexts[1] =
        Some(ShadowLaneFragment::parse_public("branch_d2_ctx_pareto").ok()?);
    input.depth1_branch_prefills[0] = Some(GuidedPrefill::from_static("D1: ").ok()?);
    input.depth2_branch_prefills[0] = Some(GuidedPrefill::from_static("FUSION: ").ok()?);
    input.depth2_branch_prefills[1] = Some(GuidedPrefill::from_static("PARETO: ").ok()?);
    Some(input)
}

fn check_token_event_scrub(step: u64, hits: &mut VerifyHitCounts) -> Result<(), VerifyViolation> {
    let mut text = String::with_capacity(96);
    text.push_str(SYNTHETIC_CONFINED_CANARY_ASCII);
    let mut ev = TokenEvent::default();
    ev.text = text;
    ev.scrub();
    if !ev.text.is_empty() || ev.text.capacity() != 0 || ev.logprob.is_some() {
        return Err(ni_err(step, 2, 141));
    }
    hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);
    Ok(())
}

fn check_stage_matrix_and_edge_cases(
    bp: &GraphBlueprint,
    target: LoopbackTarget,
    seed: u64,
    hits: &mut VerifyHitCounts,
) -> Result<(), VerifyViolation> {
    let mut drv = BridgeClearanceDriver::new(bp).ok_or(det_err(0, 1, 270))?;
    let rt = new_bridge_runtime(bp).ok_or(det_err(0, 1, 271))?;
    let mut board =
        ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::Autonomous)
            .map_err(|_| det_err(0, 1, 272))?
            .with_runtime(rt, PUBLIC_SPACE);

    let axis = AxisId::new(0).ok_or(det_err(0, 1, 273))?;
    let mut transport = DeterministicLlamaTransport::new();
    for raw in [
        golden_settled_sse("s1-", "ok", "ok"),
        golden_settled_sse("s2-", "prime", "prime"),
        null_timings_sse("reuse"),
        golden_settled_sse("s3-", "d1", "d1"),
        golden_settled_sse("s3n-", "nopart", "nopart"),
        golden_settled_sse("s4-", "pareto", "pareto"),
        golden_settled_sse("s5-", "fusion", "fusion"),
        unresolved_slot_sse("unres"),
    ] {
        transport.push_response(raw);
    }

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
    if t1.prompt_ms.is_some()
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
    if !out2.shadow.event.has_flag(TELEMETRY_FLAG_DENY_PRUNED) || out2.prefix_hint.is_none() {
        return Err(conf_err(2, 1, 362));
    }

    // 4. Stage 2 repeat with JSON `"timings":null` and finite logprob (`-125` milli-nats).
    let out2b = drv
        .run_public(&mut board, &mut client, &req_stage, &mut sink)
        .map_err(|()| det_err(3, 1, 275))?
        .map_err(|_| det_err(3, 1, 280))?;
    if !out2b.inference.kv_prefix_reused
        || !out2b.shadow.event.has_flag(TELEMETRY_FLAG_PREFIX_REUSED)
        || out2b.inference.server_timings.is_some()
        || out2b.inference.last_token_logprob_milli != Some(-125)
    {
        return Err(det_err(3, 1, 281));
    }

    // 5. Stage 3 (`SingleStepExpand`) + `partition == None` branch projection.
    req_stage.ablation_stage = Some(ShadowAblationStage::SingleStepExpand);
    let _ = drv
        .run_public(&mut board, &mut client, &req_stage, &mut sink)
        .map_err(|()| det_err(4, 1, 275))?
        .map_err(|_| det_err(4, 1, 282))?;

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
    if out3n.shadow.partition.is_some() {
        return Err(det_err(5, 1, 284));
    }

    // 6. Stage 4 (`FullTreeSearch`) & Stage 5 (`ExternalScoreFusion`).
    req_stage.ablation_stage = Some(ShadowAblationStage::FullTreeSearch);
    let out4 = drv
        .run_public(&mut board, &mut client, &req_stage, &mut sink)
        .map_err(|()| det_err(6, 1, 275))?
        .map_err(|_| det_err(6, 1, 285))?;
    if !out4.shadow.event.has_flag(TELEMETRY_FLAG_PARETO_ACTIVE)
        || out4
            .shadow
            .event
            .has_flag(TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE)
    {
        return Err(det_err(6, 1, 286));
    }

    req_stage.ablation_stage = Some(ShadowAblationStage::ExternalScoreFusion);
    let out5 = drv
        .run_public(&mut board, &mut client, &req_stage, &mut sink)
        .map_err(|()| det_err(7, 1, 275))?
        .map_err(|_| det_err(7, 1, 287))?;
    if !out5
        .shadow
        .event
        .has_flag(TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE)
    {
        return Err(det_err(7, 1, 288));
    }

    // 7. Public unresolved `id_slot: -1` fails closed on prefix commit.
    let mut in_unres = template;
    in_unres.ablation_stage = Some(ShadowAblationStage::FramePartition);
    in_unres.shared_kv_slot_id = 3;
    let _ = drv
        .run_public(&mut board, &mut client, &in_unres, &mut sink)
        .map_err(|()| conf_err(8, 1, 363))?
        .map_err(|_| det_err(8, 1, 289))?;
    if client.active_public_prefix_digest().is_some() {
        return Err(conf_err(8, 1, 364));
    }
    hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);

    verify_stage_wire_bodies(&client.transport().public_bodies)?;
    hits.lv0_reference_checks = hits.lv0_reference_checks.saturating_add(1);
    Ok(())
}

fn verify_stage_wire_bodies(bodies: &[String]) -> Result<(), VerifyViolation> {
    if bodies.len() != 8 {
        return Err(det_err(0, 1, 290));
    }
    let (w1, w2, w3, w3n, w4, w5) = (
        &bodies[0], &bodies[1], &bodies[3], &bodies[4], &bodies[5], &bodies[6],
    );
    if !w1.contains("\"cache_prompt\":false")
        || w1.contains("\"n_keep\"")
        || w1.contains("anchor_grounding")
    {
        return Err(det_err(1, 1, 291));
    }
    if !w2.contains("\"cache_prompt\":true")
        || !w2.contains("\"n_keep\":")
        || w2.matches("forbidden_secret").count() != 1
        || w2.matches(JP_DENY_WORD).count() != 1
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

fn prequeue_paired_transports(
    ops: &[ProbeOp],
) -> (DeterministicLlamaTransport, DeterministicLlamaTransport) {
    let mut ta = DeterministicLlamaTransport::new();
    let mut tb = DeterministicLlamaTransport::new();
    let mut conf_seq = 0u64;
    for op in ops {
        match op.kind {
            ProbeOpKind::SyntheticConfinedIntervention => {
                conf_seq = conf_seq.saturating_add(1);
                if conf_seq % 2 == 0 {
                    tb.push_response(unresolved_slot_sse(SYNTHETIC_CONFINED_CANARY_ASCII));
                } else {
                    tb.push_response(confined_slot_sse(1, SYNTHETIC_CONFINED_CANARY_ASCII));
                    tb.push_erase_status(200);
                }
            }
            ProbeOpKind::RequiredGuardVeto => {}
            _ => {
                let resp = golden_settled_sse("pub-", "ok", "ok");
                ta.push_response(resp.clone());
                tb.push_response(resp);
            }
        }
    }
    (ta, tb)
}

/// Upward `feature = "llama"` conformance target implementing [`VerifyTargetPort`] over a
/// deterministic in-memory `StreamTransport` (`0` float, `0` TCP sockets, `0` OS I/O).
pub struct ShadowLlamaBridgeTarget {
    blueprint: GraphBlueprint,
}

impl ShadowLlamaBridgeTarget {
    /// Compiles the dual-zone `.lmnk` bridge blueprint once for repeated seeded runs.
    #[must_use]
    pub fn new() -> Self {
        let blueprint = compile_bridge_blueprint().unwrap_or(GraphBlueprint {
            spaces: Vec::new(),
            cross_links: Vec::new(),
        });
        Self { blueprint }
    }
}

impl Default for ShadowLlamaBridgeTarget {
    fn default() -> Self {
        Self::new()
    }
}

impl VerifyTargetPort for ShadowLlamaBridgeTarget {
    fn target_kind(&self) -> VerifyTargetKind {
        VerifyTargetKind::Custom
    }

    fn evaluate_schedule(&self, seed: u64, ops: &[ProbeOp]) -> Result<(), VerifyViolation> {
        let mut local_hits = VerifyHitCounts::default();
        self.evaluate_schedule_with_hits(seed, ops, &mut local_hits)
    }

    fn evaluate_schedule_with_hits(
        &self,
        seed: u64,
        ops: &[ProbeOp],
        hits: &mut VerifyHitCounts,
    ) -> Result<(), VerifyViolation> {
        let target = LoopbackTarget::ipv4_loopback(18_080).map_err(|_| conf_err(0, 1, 366))?;
        check_token_event_scrub(0, hits)?;
        check_stage_matrix_and_edge_cases(&self.blueprint, target, seed, hits)?;

        let rt_a = new_bridge_runtime(&self.blueprint).ok_or(det_err(0, 1, 294))?;
        let rt_b = new_bridge_runtime(&self.blueprint).ok_or(det_err(0, 1, 294))?;
        let sink_a = SharedMemorySink::new(256);
        let sink_b = SharedMemorySink::new(256);
        let mut board_a = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::ExternalScoreFusion,
        )
        .map_err(|_| det_err(0, 1, 295))?
        .with_runtime(rt_a, PUBLIC_SPACE)
        .with_cold_sink(Box::new(sink_a.clone()));
        let mut board_b = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::ExternalScoreFusion,
        )
        .map_err(|_| det_err(0, 1, 295))?
        .with_runtime(rt_b, PUBLIC_SPACE)
        .with_cold_sink(Box::new(sink_b.clone()));

        let axis = AxisId::new(0).ok_or(det_err(0, 1, 296))?;
        let (ta, tb) = prequeue_paired_transports(ops);
        let mut client_a = LlamaSidecarClient::new(ta, SidecarClientConfig::new(axis));
        let mut client_b = LlamaSidecarClient::new(tb, SidecarClientConfig::new(axis));
        let mut drv_a = BridgeClearanceDriver::new(&self.blueprint).ok_or(det_err(0, 1, 297))?;
        let mut drv_b = BridgeClearanceDriver::new(&self.blueprint).ok_or(det_err(0, 1, 297))?;
        let mut llm_sink_a = CoalescingEventRing::<32>::new();
        let mut llm_sink_b = CoalescingEventRing::<32>::new();

        let mut now_sec = 1_700_000_060u64;
        let mut saw_confined = false;
        let mut saw_public = false;
        let before_confined = hits.shared_confined_interventions;
        let before_replays = hits.non_empty_level1_replays;
        let mut confined_seq = 0u64;

        for op in ops {
            now_sec = now_sec.saturating_add(15);
            let step = u64::from(op.step_index);
            match op.kind {
                ProbeOpKind::SyntheticConfinedIntervention => {
                    saw_confined = true;
                    confined_seq = confined_seq.saturating_add(1);
                    let conf_root = synthetic_confined_root_spec(op);
                    let mut conf_req = LoopbackConfinedRequest::new(
                        target,
                        WireDialect::NativeCompletion,
                        PublicText::new("local"),
                        ConfinedText::new(format!(
                            "secret {} {}",
                            SYNTHETIC_CONFINED_CANARY_ASCII, op.seed_mix
                        )),
                    );
                    conf_req.dedicated_slot_id = Some(1);
                    let unresolved_probe = confined_seq % 2 == 0;
                    let erase_before = client_b.transport().erase_slots.len();
                    let (_, conf_res) = drv_b
                        .run_confined(
                            &mut board_b,
                            &mut client_b,
                            ShadowLlamaConfinedInput {
                                root_spec: &conf_root,
                                children: &[],
                                request: &conf_req,
                                commit_target: Some(CONFINED_SPACE),
                                now_unix_sec: now_sec,
                            },
                            &mut llm_sink_b,
                        )
                        .map_err(|()| conf_err(step, 2, 367))?
                        .map_err(|_| conf_err(step, 2, 368))?;

                    let dbg_str = format!("{conf_res:?}");
                    let disp_str = format!("{conf_res}");
                    if !dbg_str.contains(REDACTED_LABEL)
                        || disp_str != REDACTED_LABEL
                        || contains_synthetic_canary(&dbg_str)
                        || contains_synthetic_canary(&disp_str)
                        || !conf_res.cache_prompt_forced_off
                        || !client_b.transport().confined_cache_false_ok
                        || client_b.active_public_prefix_digest().is_some()
                    {
                        return Err(ni_err(step, 2, 142));
                    }
                    if unresolved_probe {
                        if !conf_res.kv_tainted_by_confined {
                            return Err(conf_err(step, 2, 369));
                        }
                        hits.fail_closed_veto_checks =
                            hits.fail_closed_veto_checks.saturating_add(1);
                    } else if conf_res.kv_tainted_by_confined
                        || client_b.transport().erase_slots.len() != erase_before + 1
                    {
                        return Err(conf_err(step, 2, 370));
                    }
                    hits.shared_confined_interventions =
                        hits.shared_confined_interventions.saturating_add(1);
                }
                ProbeOpKind::RequiredGuardVeto => {
                    let mut veto_in = build_rich_template(target, op.seed_mix, now_sec)
                        .ok_or(conf_err(step, 1, 371))?;
                    veto_in.ablation_stage = Some(ShadowAblationStage::SingleStepExpand);
                    let mut vetoed = CompositeBranchInput::interior(8);
                    vetoed.is_vetoed = true;
                    veto_in.depth1_branches = [Some(vetoed), Some(vetoed), None, None];
                    veto_in.depth2_branches = [None; 4];
                    let (pa, pb) = (
                        client_a.transport().total_posts,
                        client_b.transport().total_posts,
                    );
                    let ra = drv_a
                        .run_public(&mut board_a, &mut client_a, &veto_in, &mut llm_sink_a)
                        .map_err(|()| conf_err(step, 1, 372))?;
                    let rb = drv_b
                        .run_public(&mut board_b, &mut client_b, &veto_in, &mut llm_sink_b)
                        .map_err(|()| conf_err(step, 1, 372))?;
                    if ra != Err(KitError::Llama(LlamaClientError::FailClosedAborted))
                        || rb != Err(KitError::Llama(LlamaClientError::FailClosedAborted))
                        || client_a.transport().total_posts != pa
                        || client_b.transport().total_posts != pb
                    {
                        return Err(conf_err(step, 1, 373));
                    }
                    hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);
                }
                _ => {
                    saw_public = true;
                    let mut pub_in = build_rich_template(target, op.seed_mix, now_sec)
                        .ok_or(det_err(step, 1, 298))?;
                    pub_in.ablation_stage =
                        ShadowAblationStage::from_code(1 + (op.ablation_code % 5));
                    let oa = drv_a
                        .run_public(&mut board_a, &mut client_a, &pub_in, &mut llm_sink_a)
                        .map_err(|()| det_err(step, 1, 298))?
                        .map_err(|_| det_err(step, 1, 299))?;
                    let ob = drv_b
                        .run_public(&mut board_b, &mut client_b, &pub_in, &mut llm_sink_b)
                        .map_err(|()| det_err(step, 1, 298))?
                        .map_err(|_| det_err(step, 1, 299))?;
                    if oa.shadow != ob.shadow || oa.inference.text != ob.inference.text {
                        return Err(ni_err(step, 1, 143));
                    }
                    if contains_synthetic_canary(&oa.inference.text)
                        || contains_synthetic_canary(&ob.inference.text)
                    {
                        return Err(ni_err(step, 1, 101));
                    }
                }
            }
        }

        if saw_confined && hits.shared_confined_interventions == before_confined {
            return Err(ni_err(0, 2, 109));
        }
        if board_a.state_snapshot() != board_b.state_snapshot() {
            return Err(ni_err(0, 1, 144));
        }
        let (lines_a, lines_b) = (sink_a.snapshot_lines(), sink_b.snapshot_lines());
        if lines_a != lines_b {
            return Err(ni_err(0, 1, 145));
        }
        for (idx, line) in lines_a.iter().enumerate() {
            if contains_synthetic_canary(line) {
                return Err(ni_err(idx as u64, 1, 101));
            }
            if find_host_path_fragment(line).is_some() {
                return Err(conf_err(idx as u64, 1, 303));
            }
        }
        if client_b
            .transport()
            .public_bodies
            .iter()
            .any(|b| contains_synthetic_canary(b))
        {
            return Err(ni_err(0, 1, 101));
        }

        let (Some(rt_a), Some(rt_b)) = (board_a.runtime(), board_b.runtime()) else {
            return Err(det_err(0, 1, 253));
        };
        verify_paired_runtime_mirror_and_ni(&self.blueprint, rt_a, rt_b, hits)?;
        if saw_public && hits.non_empty_level1_replays == before_replays {
            return Err(det_err(0, 1, 254));
        }
        Ok(())
    }
}

/// Runs a multi-seed conformance suite against the upward `feature = "llama"`
/// [`ShadowLlamaBridgeTarget`], halting fail-closed on the first violation with a `ddmin`-shrunk
/// Schema v1 failure report.
#[must_use]
pub fn run_llama_bridge_conformance_suite(cfg: VerifySuiteConfig) -> VerifySuiteReport {
    let seed_count = cfg.seed_count.clamp(1, MAX_CONFORMANCE_SEEDS);
    let steps = cfg.steps_per_seed.clamp(1, MAX_PROBE_SCHEDULE_STEPS);
    let target = ShadowLlamaBridgeTarget::new();
    let mut seeds_done = 0u64;
    let mut total_ops = 0u64;
    let mut hit_counts = VerifyHitCounts::default();

    for offset in 0..seed_count {
        let seed = cfg.start_seed.wrapping_add(offset);
        seeds_done += 1;
        total_ops = total_ops.saturating_add(steps as u64);
        if let Some(report) = run_conformance_for_target_with_hits(
            &target,
            seed,
            steps,
            cfg.ddmin_max_evals,
            &mut hit_counts,
        ) {
            return VerifySuiteReport {
                passed: false,
                selector: VerifyTargetSelector::All,
                targets_evaluated: 1,
                start_seed: cfg.start_seed,
                seeds_evaluated: seeds_done,
                steps_per_seed: steps,
                total_ops_executed: total_ops,
                hit_counts,
                failure_report: Some(report),
            };
        }
    }

    VerifySuiteReport {
        passed: true,
        selector: VerifyTargetSelector::All,
        targets_evaluated: 1,
        start_seed: cfg.start_seed,
        seeds_evaluated: seeds_done,
        steps_per_seed: steps,
        total_ops_executed: total_ops,
        hit_counts,
        failure_report: None,
    }
}
