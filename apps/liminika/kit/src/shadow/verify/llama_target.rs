// name: apps/liminika/kit/src/shadow/verify/llama_target.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Upward `feature = "llama"` conformance target ([`ShadowLlamaBridgeTarget`]) and static edge
//! matrix ([`verify_llama_bridge_static_matrix`]) exercising the `ShadowCompositeBoard` x
//! `LlamaSidecarClient` composition over a deterministic in-memory `StreamTransport` (`0` float,
//! `0` OS I/O, `0` TCP sockets, `0` new `declassify` calls):
//! - Clean separation between schedule-driven [`ShadowLlamaBridgeTarget::evaluate_schedule_with_hits`]
//!   (exact `ddmin` 1-minimality, genuine `Lv.0` cross-checks, zero preamble overhead) and the
//!   explicit static matrix [`verify_llama_bridge_static_matrix`] (Stage `0..=5` wire JSON
//!   differentiation, `TokenEvent::scrub`, cold unresolved `id_slot: -1` prefix rejection,
//!   Stage 4 `sector_prior_hit`, and `404`/`405` erase refusal).
//! - Zero silent defaults in `DeterministicLlamaTransport` (queue exhaustion fails closed;
//!   explicit `/completion` path and confined wire checks; small-chunk HTTP `chunked` streaming;
//!   high confined latency injection proving latency-filter 0-bit NI).
//! - Verifier-side [`BridgeMockFault`] for real-target positive controls (`0` production flags).

use std::collections::VecDeque;
use std::io::{self, Read};

use liminika_llama::{
    ConfinedOutboundBearerToken, ConfinedTurnResult, GbnfGrammar, GuidedPrefill, LlamaClientError,
    LlamaSidecarClient, LoopbackAttemptPermit, LoopbackCleanupPermit, LoopbackConfinedRequest,
    LoopbackEndpoint, LoopbackTarget, PublicCompletionRequest, SidecarClientConfig, SsePostParams,
    StopSequences, StreamControl, StreamTransport, TokenEvent, TransportTurnTiming, WireDialect,
    stream_http_sse,
};
use liminika_llm::confinement::{ConfinedText, PublicText, REDACTED_LABEL};
use liminika_llm::diagnostics::{CoalescingEventRing, EventSink};
use liminika_llm::packer::PublicPackedContext;
use liminika_runtime::{
    AgeEpochs, AxisId, DecayUnitSec, GraphBlueprint, KernelInput, LACUNA_CODE_EXTERIOR,
    NoopStateStore, PortObservation, Q7_MAX, Runtime, ScopeFrame, ScopeMasks, SpaceId,
    StaticTelemetrySource, StepBudget, StepOutcome, StepRequest, WallClockSec,
    compile_spec_to_blueprint, default_runtime_bounds, default_runtime_residual,
    find_host_path_fragment,
};
use liminika_shadow::{
    ConfinedContinuationPlan, ContinuationAction, ExpansionPolicy, ExternalScoreSlot,
    LocalFrameSpec, NodeId, NullContextProvider, ObservationSignal, ProbeOp, ProbeOpKind,
    PublicShadowTelemetryEvent, PublicShadowTree, SHADOW_TELEMETRY_RING_CAPACITY,
    SYNTHETIC_CONFINED_CANARY_ASCII, ShadowSearchError, TelemetryDecisionKind,
    TelemetryHeadroomInput, build_dense_deny_probe, build_multilingual_crlf_pair,
    derive_expansion_budget,
};
use liminika_spec::parse_and_validate_lmnk;

use crate::error::KitError;
use crate::shadow::control::{
    CompositeBranchInput, ShadowAblationStage, ShadowCompositeBoard, ShadowLaneFragment,
    ShadowLlamaConfinedInput, ShadowLlamaTurnInput, ShadowLlamaTurnOutcome,
    execute_shadow_llama_confined_turn, execute_shadow_llama_public_turn,
};
pub use crate::shadow::verify::llama_matrix::verify_llama_bridge_static_matrix;
use crate::shadow::verify::runtime_target::{
    SharedMemorySink, contains_synthetic_canary, synthetic_confined_root_spec,
    verify_paired_runtime_mirror_and_ni, violation,
};
use crate::shadow::verify::{
    InvariantCheckKind, MAX_CONFORMANCE_SEEDS, MAX_PROBE_SCHEDULE_STEPS,
    VERIFY_REPORT_SCHEMA_VERSION, VerifyDdminSummary, VerifyFailureReport, VerifyHitCounts,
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

pub(super) const PUBLIC_SPACE: SpaceId = SpaceId(1);
pub(super) const CONFINED_SPACE: SpaceId = SpaceId(2);
pub(super) const JP_DENY_WORD: &str = "\u{79D8}\u{5BC6}\u{9375}";
pub(super) const JP_DENY_RESIDUAL: &str = "\u{8981}\u{7D04}\u{5B8C}\u{4E86}";

/// Verifier-side mock transport fault mode used strictly by positive-control tests to verify
/// that [`ShadowLlamaBridgeTarget`]'s real internal assertions detect and shrink violations
/// without adding any test flags or bypasses to production code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BridgeMockFault {
    /// Healthy mock sidecar responses (normal verification mode).
    #[default]
    None,
    /// Mock sidecar leaks the synthetic confined canary into World B's public response after a
    /// confined turn has executed.
    LeakCanaryInPublicResponse,
    /// Mock sidecar refuses `/slots/1?action=erase` with HTTP `404` on clean confined turns.
    RejectConfinedErase,
    /// Mock sidecar returns divergent public text in World B after a confined turn has executed.
    DivergentWorldBPublicText,
}

#[inline]
pub(super) fn ni_err(step: u64, space: u32, code: u16) -> VerifyViolation {
    violation(
        InvariantCheckKind::ZeroBitNonInterference,
        step,
        space,
        code,
    )
}

#[inline]
pub(super) fn det_err(step: u64, space: u32, code: u16) -> VerifyViolation {
    violation(
        InvariantCheckKind::MirrorReplayDeterminism,
        step,
        space,
        code,
    )
}

#[inline]
pub(super) fn conf_err(step: u64, space: u32, code: u16) -> VerifyViolation {
    violation(InvariantCheckKind::FailClosedConfinement, step, space, code)
}

struct SmallChunkReader {
    data: Vec<u8>,
    pos: usize,
    max_chunk: usize,
}

impl SmallChunkReader {
    fn new(data: Vec<u8>, max_chunk: usize) -> Self {
        Self {
            data,
            pos: 0,
            max_chunk: max_chunk.max(1),
        }
    }
}

impl Read for SmallChunkReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let rem = self.data.len().saturating_sub(self.pos);
        if rem == 0 {
            return Ok(0);
        }
        let n = rem.min(self.max_chunk).min(buf.len());
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

fn chunked_http_sse(sse_body: &str, wire_chunk_len: usize) -> Vec<u8> {
    let mut out = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
    let step = wire_chunk_len.max(1);
    for chunk in sse_body.as_bytes().chunks(step) {
        out.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
        out.extend_from_slice(chunk);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"0\r\n\r\n");
    out
}

pub(super) fn golden_settled_sse(head: &str, tail: &str, tok: &str, chunked: bool) -> Vec<u8> {
    let body = format!(
        concat!(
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
    );
    if chunked {
        chunked_http_sse(&body, 19)
    } else {
        format!("HTTP/1.1 200 OK\r\n\r\n{body}").into_bytes()
    }
}

pub(super) fn null_timings_chunked_sse(tok: &str) -> Vec<u8> {
    let body = format!(
        concat!(
            "data: {{\"content\":\"{tok}\",\"stop\":true,\"id_slot\":0,",
            "\"completion_probabilities\":[{{\"content\":\"{tok}\",\"logprob\":-0.125,",
            "\"top_logprobs\":[{{\"token\":\"{tok}\",\"logprob\":-0.125}}]}}],",
            "\"timings\":null}}\n\n"
        ),
        tok = tok,
    );
    chunked_http_sse(&body, 11)
}

pub(super) fn unresolved_slot_sse(tok: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 200 OK\r\n\r\ndata: {{\"content\":\"{tok}\",\"stop\":true,\"id_slot\":-1}}\n\n"
    )
    .into_bytes()
}

pub(super) fn confined_slot_sse(slot_id: u32, payload: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 200 OK\r\n\r\ndata: {{\"content\":\"{payload}\",\"stop\":true,\"id_slot\":{slot_id}}}\n\n"
    )
    .into_bytes()
}

pub(super) fn openai_settled_sse(head: &str, tail: &str, id_slot: Option<i64>) -> Vec<u8> {
    let slot_kv = match id_slot {
        Some(s) => format!(",\"id_slot\":{s}"),
        None => String::new(),
    };
    format!(
        concat!(
            "HTTP/1.1 200 OK\r\n\r\n",
            "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{head}\"}},",
            "\"finish_reason\":null}}]{slot_kv}}}\n\n",
            "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{tail}\"}},",
            "\"finish_reason\":\"stop\"}}]{slot_kv},",
            "\"timings\":{{\"prompt_ms\":12.0,\"predicted_ms\":18.0,",
            "\"cache_n\":20,\"predicted_n\":2}}}}\n\n",
            "data: [DONE]\n\n"
        ),
        head = head,
        tail = tail,
        slot_kv = slot_kv,
    )
    .into_bytes()
}

#[derive(Clone)]
pub(super) struct QueuedResponse {
    raw: Vec<u8>,
    read_chunk: usize,
    ttft_ms: u32,
    mean_itl_ms: u32,
}

impl QueuedResponse {
    pub(super) fn public(raw: Vec<u8>, read_chunk: usize) -> Self {
        Self::public_with_latency(raw, read_chunk, 12, 4)
    }

    pub(super) fn public_with_latency(
        raw: Vec<u8>,
        read_chunk: usize,
        ttft_ms: u32,
        mean_itl_ms: u32,
    ) -> Self {
        Self {
            raw,
            read_chunk,
            ttft_ms,
            mean_itl_ms,
        }
    }

    pub(super) fn confined_high_latency(raw: Vec<u8>) -> Self {
        Self {
            raw,
            read_chunk: 7,
            ttft_ms: 5_000,
            mean_itl_ms: 500,
        }
    }
}

pub(super) struct DeterministicLlamaTransport {
    responses: VecDeque<QueuedResponse>,
    erase_statuses: VecDeque<u16>,
    pub(super) public_bodies: Vec<String>,
    pub(super) total_posts: u64,
    pub(super) path_ok: bool,
    pub(super) confined_wire_ok: bool,
    pub(super) last_public_cache_false: bool,
    pub(super) erase_slots: Vec<u32>,
}

impl DeterministicLlamaTransport {
    pub(super) fn new() -> Self {
        Self {
            responses: VecDeque::new(),
            erase_statuses: VecDeque::new(),
            public_bodies: Vec::new(),
            total_posts: 0,
            path_ok: true,
            confined_wire_ok: true,
            last_public_cache_false: false,
            erase_slots: Vec::new(),
        }
    }

    pub(super) fn push_response(&mut self, resp: QueuedResponse) {
        self.responses.push_back(resp);
    }

    pub(super) fn push_erase_status(&mut self, status: u16) {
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
        if params.dialect == WireDialect::NativeCompletion && params.path != "/completion" {
            self.path_ok = false;
        }
        if params.dialect == WireDialect::OpenAiChatCompletions
            && params.path != "/v1/chat/completions"
        {
            self.path_ok = false;
        }
        match params.permit {
            LoopbackAttemptPermit::Public(_) => {
                self.last_public_cache_false =
                    bytes_contain(params.body, b"\"cache_prompt\":false");
                self.public_bodies
                    .push(String::from_utf8_lossy(params.body).into_owned());
            }
            LoopbackAttemptPermit::ConfinedInference(_) => {
                if !bytes_contain(params.body, b"\"cache_prompt\":false")
                    || bytes_contain(params.body, b"\"n_keep\"")
                    || !bytes_contain(params.body, b"\"id_slot\":1")
                {
                    self.confined_wire_ok = false;
                }
            }
        }
        let queued = self
            .responses
            .pop_front()
            .ok_or(LlamaClientError::ReadTimeout)?;
        let mut reader = SmallChunkReader::new(queued.raw, queued.read_chunk);
        let summary = stream_http_sse(
            &mut reader,
            params.dialect,
            params.max_response_bytes,
            on_event,
        )?;
        Ok(TransportTurnTiming {
            stream: summary,
            ttft_ms: Some(queued.ttft_ms),
            mean_itl_ms: Some(queued.mean_itl_ms),
            elapsed_ms: queued.ttft_ms.saturating_add(queued.mean_itl_ms),
        })
    }

    fn post_slot_erase(
        &mut self,
        _endpoint: LoopbackEndpoint,
        slot_id: u32,
        _auth: Option<&ConfinedOutboundBearerToken>,
        _permit: LoopbackCleanupPermit,
    ) -> Result<u16, LlamaClientError> {
        self.record_erase_call(slot_id)
    }

    fn post_public_slot_erase(
        &mut self,
        _endpoint: LoopbackEndpoint,
        slot_id: u32,
        _auth: Option<&ConfinedOutboundBearerToken>,
        permit: liminika_runtime::EgressPermit,
    ) -> Result<u16, LlamaClientError> {
        if !permit.is_public_only() {
            return Err(LlamaClientError::FailClosedAborted);
        }
        self.record_erase_call(slot_id)
    }
}

impl DeterministicLlamaTransport {
    fn record_erase_call(&mut self, slot_id: u32) -> Result<u16, LlamaClientError> {
        self.erase_slots.push(slot_id);
        self.erase_statuses
            .pop_front()
            .ok_or(LlamaClientError::ReadTimeout)
    }
}

pub(super) struct BridgeClearanceDriver {
    rt: Runtime,
    topology_crc32: u32,
    tick: u64,
}

impl BridgeClearanceDriver {
    pub(super) fn new(bp: &GraphBlueprint) -> Option<Self> {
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

    pub(super) fn run_public<T: StreamTransport, S: EventSink>(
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

    pub(super) fn run_confined<T: StreamTransport, S: EventSink>(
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

pub(super) fn compile_bridge_blueprint() -> Option<GraphBlueprint> {
    let ast = parse_and_validate_lmnk(LLAMA_BRIDGE_BLUEPRINT).ok()?;
    compile_spec_to_blueprint(
        &ast,
        "verify_llama_bridge_dual_zone.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .ok()
}

pub(super) fn new_bridge_runtime(bp: &GraphBlueprint) -> Option<Runtime> {
    Runtime::new(
        bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::new(60),
        WallClockSec::new(1_700_000_000),
    )
    .ok()
}

pub(super) fn build_rich_template(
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
    base_req.packed_context = Some(PublicPackedContext {
        text: PublicText::new("base_packed_ctx"),
        adopted: Vec::new(),
        used_bytes: "base_packed_ctx".len(),
        used_chars: "base_packed_ctx".len(),
        used_tokens: 1,
        dropped_over_budget: 0,
        effective_max_bytes: 256,
    });
    base_req.stop = StopSequences::try_new(["\nEND"]).ok()?;
    base_req.seed = Some((seed_mix as u32) | 1);
    base_req.grammar = Some(GbnfGrammar::try_new("root ::= [a-zA-Z0-9 _-]+").ok()?);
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

fn check_independent_lv0_depth1_agreement(
    step: u64,
    seed_mix: u64,
    oa: &ShadowLlamaTurnOutcome,
    hits: &mut VerifyHitCounts,
) -> Result<(), VerifyViolation> {
    let budget = derive_expansion_budget(
        &ExpansionPolicy::DEFAULT,
        TelemetryHeadroomInput::UNOBSERVED,
        false,
    )
    .map_err(|_| det_err(step, 1, 270))?;
    let root = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0001,
            read: 0b0011,
            write: 0b0001,
        },
        signal: ObservationSignal::interior((seed_mix as u32) | 1, 112),
        base_cost: 32,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let mut tree =
        PublicShadowTree::try_new(budget, &root, None).map_err(|_| det_err(step, 1, 271))?;
    let b0 = LocalFrameSpec {
        base_cost: 18,
        ..root
    };
    let b1 = LocalFrameSpec {
        base_cost: 60,
        ..root
    };
    let _ = tree
        .expand_child(NodeId::ROOT, 0, &b0, &NullContextProvider)
        .map_err(|_| det_err(step, 1, 272))?;
    let _ = tree
        .expand_child(NodeId::ROOT, 1, &b1, &NullContextProvider)
        .map_err(|_| det_err(step, 1, 272))?;
    let lv0 = tree
        .extract_frontier()
        .evaluate_lv0()
        .map_err(|_| det_err(step, 1, 273))?;
    if lv0.status().code() != 2
        || lv0.selected_slot() != Some(0)
        || oa.shadow.event.decision_kind == TelemetryDecisionKind::HaltFailClosed
    {
        return Err(det_err(step, 1, 274));
    }
    hits.lv0_reference_checks = hits.lv0_reference_checks.saturating_add(1);
    Ok(())
}

fn prequeue_paired_transports(
    seed: u64,
    ops: &[ProbeOp],
    fault: BridgeMockFault,
) -> (DeterministicLlamaTransport, DeterministicLlamaTransport) {
    let mut ta = DeterministicLlamaTransport::new();
    let mut tb = DeterministicLlamaTransport::new();
    let mut conf_seq = 0u64;
    let mut saw_confined = false;
    for op in ops {
        match op.kind {
            ProbeOpKind::SyntheticConfinedIntervention => {
                saw_confined = true;
                conf_seq = conf_seq.saturating_add(1);
                let unresolved = (seed ^ conf_seq).is_multiple_of(2)
                    && fault != BridgeMockFault::RejectConfinedErase;
                if unresolved {
                    tb.push_response(QueuedResponse::confined_high_latency(unresolved_slot_sse(
                        SYNTHETIC_CONFINED_CANARY_ASCII,
                    )));
                    tb.push_erase_status(200);
                } else {
                    tb.push_response(QueuedResponse::confined_high_latency(confined_slot_sse(
                        1,
                        SYNTHETIC_CONFINED_CANARY_ASCII,
                    )));
                    let status = if fault == BridgeMockFault::RejectConfinedErase {
                        404
                    } else {
                        200
                    };
                    tb.push_erase_status(status);
                }
            }
            ProbeOpKind::RequiredGuardVeto | ProbeOpKind::DenseDenyOverflow => {}
            _ => {
                let raw_a = golden_settled_sse("pub-", "ok", "ok", true);
                let raw_b = if saw_confined && fault == BridgeMockFault::LeakCanaryInPublicResponse
                {
                    golden_settled_sse("pub-", SYNTHETIC_CONFINED_CANARY_ASCII, "ok", true)
                } else if saw_confined && fault == BridgeMockFault::DivergentWorldBPublicText {
                    golden_settled_sse("pub-", "drift", "drift", true)
                } else {
                    raw_a.clone()
                };
                ta.push_response(QueuedResponse::public(raw_a, 7));
                tb.push_response(QueuedResponse::public(raw_b, 7));
            }
        }
    }
    (ta, tb)
}

/// Upward `feature = "llama"` conformance target implementing [`VerifyTargetPort`] over a
/// deterministic in-memory `StreamTransport` (`0` float, `0` TCP sockets, `0` OS I/O).
pub struct ShadowLlamaBridgeTarget {
    blueprint: GraphBlueprint,
    fault: BridgeMockFault,
}

impl ShadowLlamaBridgeTarget {
    /// Compiles the dual-zone `.lmnk` bridge blueprint once for repeated seeded runs.
    #[must_use]
    pub fn new() -> Self {
        Self::with_mock_fault(BridgeMockFault::None)
    }

    /// Creates a verifier instance configured with a verifier-side mock transport fault for
    /// positive-control testing (`0` production toggles).
    #[must_use]
    pub fn with_mock_fault(fault: BridgeMockFault) -> Self {
        let blueprint = compile_bridge_blueprint().unwrap_or(GraphBlueprint {
            spaces: Vec::new(),
            cross_links: Vec::new(),
        });
        Self { blueprint, fault }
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
        let (ta, tb) = prequeue_paired_transports(seed, ops, self.fault);
        let mut client_a = LlamaSidecarClient::new(ta, SidecarClientConfig::new(axis));
        let mut client_b = LlamaSidecarClient::new(tb, SidecarClientConfig::new(axis));
        let mut drv_a = BridgeClearanceDriver::new(&self.blueprint).ok_or(det_err(0, 1, 297))?;
        let mut drv_b = BridgeClearanceDriver::new(&self.blueprint).ok_or(det_err(0, 1, 297))?;
        let mut llm_sink_a = CoalescingEventRing::<32>::new();
        let mut llm_sink_b = CoalescingEventRing::<32>::new();

        let mut now_sec = 1_700_000_060u64;
        let mut saw_confined = false;
        let mut saw_public = false;
        let mut confined_since_last_public = false;
        let mut permanent_taint_latched = false;
        let before_confined = hits.shared_confined_interventions;
        let before_replays = hits.non_empty_level1_replays;
        let mut confined_seq = 0u64;

        for op in ops {
            now_sec = now_sec.saturating_add(15);
            let step = u64::from(op.step_index);
            match op.kind {
                ProbeOpKind::SyntheticConfinedIntervention => {
                    saw_confined = true;
                    confined_since_last_public = true;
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
                    let unresolved_probe = (seed ^ confined_seq).is_multiple_of(2)
                        && self.fault != BridgeMockFault::RejectConfinedErase;
                    let erase_before = client_b.transport().erase_slots.len();
                    let (conf_plan, conf_res) = drv_b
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

                    if matches!(
                        conf_plan.action(),
                        ContinuationAction::HaltFailClosed { .. }
                    ) {
                        return Err(conf_err(step, 2, 378));
                    }
                    let dbg_str = format!("{conf_res:?}");
                    let disp_str = format!("{conf_res}");
                    if !dbg_str.contains(REDACTED_LABEL)
                        || disp_str != REDACTED_LABEL
                        || contains_synthetic_canary(&dbg_str)
                        || contains_synthetic_canary(&disp_str)
                        || !conf_res.cache_prompt_forced_off
                        || !client_b.transport().confined_wire_ok
                        || client_b.active_public_prefix_digest().is_some()
                    {
                        return Err(ni_err(step, 2, 142));
                    }
                    let erase_slots = &client_b.transport().erase_slots;
                    if erase_slots.len() != erase_before + 1 || erase_slots.last() != Some(&1) {
                        return Err(conf_err(step, 2, 370));
                    }
                    if unresolved_probe {
                        permanent_taint_latched = true;
                    }
                    if unresolved_probe || permanent_taint_latched {
                        if !conf_res.kv_tainted_by_confined || !client_b.is_kv_taint_permanent() {
                            return Err(conf_err(step, 2, 369));
                        }
                        hits.fail_closed_veto_checks =
                            hits.fail_closed_veto_checks.saturating_add(1);
                    } else if conf_res.kv_tainted_by_confined {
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
                ProbeOpKind::DenseDenyOverflow => {
                    let (deny_txt, hit_word) = build_dense_deny_probe(op.seed_mix);
                    let mut dense_in = build_rich_template(target, op.seed_mix, now_sec)
                        .ok_or(conf_err(step, 1, 379))?;
                    dense_in.ablation_stage = Some(ShadowAblationStage::FramePartition);
                    dense_in.deny = Some(
                        ShadowLaneFragment::parse_public(deny_txt)
                            .map_err(|_| conf_err(step, 1, 379))?,
                    );
                    dense_in.pull = Some(
                        ShadowLaneFragment::parse_public(hit_word)
                            .map_err(|_| conf_err(step, 1, 379))?,
                    );
                    let (pa, pb) = (
                        client_a.transport().total_posts,
                        client_b.transport().total_posts,
                    );
                    let ra = drv_a
                        .run_public(&mut board_a, &mut client_a, &dense_in, &mut llm_sink_a)
                        .map_err(|()| conf_err(step, 1, 380))?;
                    let rb = drv_b
                        .run_public(&mut board_b, &mut client_b, &dense_in, &mut llm_sink_b)
                        .map_err(|()| conf_err(step, 1, 380))?;
                    if ra != Err(KitError::Shadow(ShadowSearchError::MediationUnsatisfiable))
                        || rb != Err(KitError::Shadow(ShadowSearchError::MediationUnsatisfiable))
                        || client_a.transport().total_posts != pa
                        || client_b.transport().total_posts != pb
                    {
                        return Err(conf_err(step, 1, 381));
                    }
                    hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);
                }
                _ => {
                    saw_public = true;
                    let mut pub_in = build_rich_template(target, op.seed_mix, now_sec)
                        .ok_or(det_err(step, 1, 298))?;
                    if op.kind == ProbeOpKind::MultilingualCrlfFragment {
                        let (lf, crlf) = build_multilingual_crlf_pair(op.seed_mix);
                        let f_lf = ShadowLaneFragment::parse_public(lf)
                            .map_err(|_| det_err(step, 1, 298))?;
                        let f_crlf = ShadowLaneFragment::parse_public(crlf)
                            .map_err(|_| det_err(step, 1, 298))?;
                        if f_lf != f_crlf {
                            return Err(det_err(step, 1, 298));
                        }
                        pub_in.anchor = Some(f_lf);
                    }
                    pub_in.ablation_stage =
                        ShadowAblationStage::from_code(1 + (op.ablation_code % 5));
                    let tainted_before = client_b.is_kv_tainted();
                    let oa = drv_a
                        .run_public(&mut board_a, &mut client_a, &pub_in, &mut llm_sink_a)
                        .map_err(|()| det_err(step, 1, 298))?
                        .map_err(|_| det_err(step, 1, 299))?;
                    let ob = drv_b
                        .run_public(&mut board_b, &mut client_b, &pub_in, &mut llm_sink_b)
                        .map_err(|()| det_err(step, 1, 298))?
                        .map_err(|_| det_err(step, 1, 299))?;

                    if contains_synthetic_canary(&oa.inference.text)
                        || contains_synthetic_canary(&ob.inference.text)
                    {
                        return Err(ni_err(step, 1, 101));
                    }
                    if oa.shadow != ob.shadow || oa.inference.text != ob.inference.text {
                        return Err(ni_err(step, 1, 143));
                    }
                    if confined_since_last_public && ob.inference.kv_prefix_reused {
                        return Err(conf_err(step, 1, 382));
                    }
                    if tainted_before
                        && (!client_b.transport().last_public_cache_false
                            || ob.inference.kv_prefix_reused)
                    {
                        return Err(conf_err(step, 1, 383));
                    }
                    confined_since_last_public = false;

                    if op.kind == ProbeOpKind::PublicShadowCommit {
                        check_independent_lv0_depth1_agreement(step, op.seed_mix, &oa, hits)?;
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
        let mut ring_a = vec![PublicShadowTelemetryEvent::zeroed(); SHADOW_TELEMETRY_RING_CAPACITY];
        let mut ring_b = vec![PublicShadowTelemetryEvent::zeroed(); SHADOW_TELEMETRY_RING_CAPACITY];
        let len_a = board_a.telemetry_ring().copy_ordered_snapshot(&mut ring_a);
        let len_b = board_b.telemetry_ring().copy_ordered_snapshot(&mut ring_b);
        if len_a != len_b || ring_a[..len_a] != ring_b[..len_b] {
            return Err(ni_err(0, 1, 146));
        }
        if llm_sink_a.public_events() != llm_sink_b.public_events() {
            return Err(ni_err(0, 1, 147));
        }
        if client_a.latest_latency_sample() != client_b.latest_latency_sample() {
            return Err(ni_err(0, 1, 148));
        }
        if !client_a.transport().path_ok
            || !client_b.transport().path_ok
            || !client_b.transport().confined_wire_ok
        {
            return Err(conf_err(0, 1, 384));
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

/// Runs a multi-seed conformance suite against the upward `feature = "llama"` static edge matrix
/// ([`verify_llama_bridge_static_matrix`]) and [`ShadowLlamaBridgeTarget`], halting fail-closed
/// on the first violation with a `ddmin`-shrunk Schema v1 failure report.
#[must_use]
pub fn run_llama_bridge_conformance_suite(cfg: VerifySuiteConfig) -> VerifySuiteReport {
    let seed_count = cfg.seed_count.clamp(1, MAX_CONFORMANCE_SEEDS);
    let steps = cfg.steps_per_seed.clamp(1, MAX_PROBE_SCHEDULE_STEPS);
    let target = ShadowLlamaBridgeTarget::new();
    let mut seeds_done = 0u64;
    let mut total_ops = 0u64;
    let mut hit_counts = VerifyHitCounts::default();

    if let Err(v) = verify_llama_bridge_static_matrix(cfg.start_seed, &mut hit_counts) {
        return VerifySuiteReport {
            passed: false,
            selector: VerifyTargetSelector::Custom,
            targets_evaluated: 1,
            start_seed: cfg.start_seed,
            seeds_evaluated: 0,
            steps_per_seed: steps,
            total_ops_executed: 0,
            hit_counts,
            failure_report: Some(VerifyFailureReport {
                schema_version: VERIFY_REPORT_SCHEMA_VERSION,
                seed: cfg.start_seed,
                target_kind: VerifyTargetKind::Custom,
                violated_invariant: v.invariant,
                first_divergence_cell: v.divergence,
                ddmin: VerifyDdminSummary {
                    original_len: 0,
                    minimal_len: 0,
                    probes_executed: 0,
                    truncated: false,
                },
                minimal_ops: Vec::new(),
                repro_command: format!(
                    "verify_llama_bridge_static_matrix(seed={})",
                    cfg.start_seed
                ),
            }),
        };
    }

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
                selector: VerifyTargetSelector::Custom,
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
        selector: VerifyTargetSelector::Custom,
        targets_evaluated: 1,
        start_seed: cfg.start_seed,
        seeds_evaluated: seeds_done,
        steps_per_seed: steps,
        total_ops_executed: total_ops,
        hit_counts,
        failure_report: None,
    }
}
