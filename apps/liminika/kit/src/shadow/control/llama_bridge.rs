// name: apps/liminika/kit/src/shadow/control/llama_bridge.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thin `feature = "llm"` composition wiring the domain-agnostic [`ShadowCompositeBoard`]
//! (6-stage ablation, 3+1 directionless lane mounting, `StablePrefix` / `DynamicTail`
//! partitioning, tree search, `Sector` folding, Box-Pareto, and generic NDJSON telemetry) onto
//! [`LlamaSidecarClient`] (`0` float, `0` direct OS I/O, `0` new `declassify`, `0` duplicated
//! partitioner or LLM-specific telemetry schema, WASM-compatible).

use liminika_llama::{
    ConfinedTurnResult, LlamaClientError, LlamaSidecarClient, LoopbackTarget,
    PublicStablePrefixHint, PublicStreamArbiter, PublicTurnResult, StreamTransport, WireDialect,
};
use liminika_llm::confinement::PublicText;
use liminika_llm::diagnostics::EventSink;
use liminika_llm::packer::PublicPackedContext;
use liminika_llm::wire::{GuidedPrefill, LoopbackConfinedRequest, PublicCompletionRequest};
use liminika_runtime::{Action, Clearance, JunctionMatchInfo, Runtime, SpaceId};
use liminika_shadow::{
    ConfinedContinuationPlan, ContextProvider, ContinuationAction, ExternalScoreSlot,
    LocalFrameSpec, SHADOW_TREE_MAX_WIDTH, TelemetryDecisionKind,
};

use crate::error::KitError;
use crate::local_llama::{mint_verified_confined_loopback_permit, mint_verified_egress_permit};
use crate::shadow::control::ablation::{
    CompositeBranchInput, CompositeTurnOutcome, CompositeTurnRequest, PublicHostAxisSnapshot,
    ShadowAblationStage,
};
use crate::shadow::control::board::ShadowCompositeBoard;
use crate::shadow::control::llama_projection::{
    estimate_prompt_tokens, project_shadow_plan_to_request, project_shadow_plan_to_request_with_ir,
};
use crate::shadow::control::llm_lowering::{
    collect_public_deny_terms, lower_dynamic_tail_for_rewind,
};
use crate::shadow::control::mediation_ir::{RetainedContextSlot, ShadowLaneFragment};
use crate::shadow::control::retained_session::ShadowRetainedSession;

/// Public turn input composing [`ShadowCompositeBoard`] with [`LlamaSidecarClient`].
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowLlamaTurnInput {
    /// Base public completion request template (`target`, `dialect`, `model`, `user_prompt`,
    /// `max_tokens`, `stop`, `seed`, `grammar`, `guided_prefill`, etc.).
    pub request: PublicCompletionRequest,
    /// Optional per-turn 6-stage ablation stage override (`None` uses the board's active stage).
    pub ablation_stage: Option<ShadowAblationStage>,
    /// Optional directionless fragment mounted onto `Anchor` (`StablePrefix`-eligible).
    pub anchor: Option<ShadowLaneFragment>,
    /// Optional directionless fragment mounted onto `Pull` (`DynamicTail`-placed).
    pub pull: Option<ShadowLaneFragment>,
    /// Optional directionless fragment mounted onto `Deny` (`StablePrefix`-eligible hard guard).
    pub deny: Option<ShadowLaneFragment>,
    /// Optional depth-1 candidate branches (`0..=4`) for autonomous `Shadow` exploration.
    pub depth1_branches: [Option<CompositeBranchInput>; SHADOW_TREE_MAX_WIDTH as usize],
    /// Optional depth-2 candidate branches (`0..=4`) expanded beneath the winning depth-1 child.
    pub depth2_branches: [Option<CompositeBranchInput>; SHADOW_TREE_MAX_WIDTH as usize],
    /// Optional validated public branch contexts projected onto `DynamicTail` when a depth-1
    /// branch wins (`Stage 3..5`).
    pub depth1_branch_contexts: [Option<ShadowLaneFragment>; SHADOW_TREE_MAX_WIDTH as usize],
    /// Optional validated public branch contexts projected onto `DynamicTail` when a depth-2
    /// branch wins (`Stage 4..5`).
    pub depth2_branch_contexts: [Option<ShadowLaneFragment>; SHADOW_TREE_MAX_WIDTH as usize],
    /// Optional sealed internal-origin prefills projected on `/completion` when a depth-1 branch
    /// wins (`Stage 3..5`).
    pub depth1_branch_prefills: [Option<GuidedPrefill>; SHADOW_TREE_MAX_WIDTH as usize],
    /// Optional sealed internal-origin prefills projected on `/completion` when a depth-2 branch
    /// wins (`Stage 4..5`).
    pub depth2_branch_prefills: [Option<GuidedPrefill>; SHADOW_TREE_MAX_WIDTH as usize],
    /// Optional bounded public retained context slots lowered strictly into `DynamicTail`
    /// (leaving `StablePrefix` KV reuse invariant).
    pub retained_slots: Vec<RetainedContextSlot>,
    /// Optional explicit public deny-guard terms registered directly into `PublicStreamArbiter`
    /// ahead of auto-extracted `ExclusionBoundaryProfile` terms (never alters `StablePrefix`).
    pub deny_guard_terms: Vec<String>,
    /// Optional explicit token count estimate for the assembled `system_prompt` (`n_keep`); when
    /// `None` and `request.n_keep` is `None`, derived via UTF-8/CJK-aware estimation over the full
    /// assembled `system_prompt`.
    pub system_prompt_token_estimate: Option<u32>,
    /// Colorless external integer score slot active under `ExternalScoreFusion`.
    pub root_external_score: ExternalScoreSlot,
    /// Shared public server KV slot identifier used when `StablePrefix` caching is active.
    pub shared_kv_slot_id: u32,
    /// Logical wall-clock seconds forwarded when `commit_runtime` is enabled.
    pub now_unix_sec: u64,
    /// Optional anonymous public host-axis snapshot folded into `ShadowCompositeBoard` budget
    /// derivation (`0` device names, `0` PII).
    pub host_axis: Option<PublicHostAxisSnapshot>,
    /// Stamps `POLICY_TAG_UNTRUSTED_IN` onto `Shadow` signals when `true`.
    pub untrusted_ingress: bool,
    /// When `true` and a `Runtime` is attached to `board`, commits the surviving frontier once.
    pub commit_runtime: bool,
}

impl ShadowLlamaTurnInput {
    /// Constructs a default public Shadow x Llama turn input around `request`.
    #[must_use]
    pub fn new(request: PublicCompletionRequest) -> Self {
        Self {
            request,
            ablation_stage: None,
            anchor: None,
            pull: None,
            deny: None,
            depth1_branches: [None; SHADOW_TREE_MAX_WIDTH as usize],
            depth2_branches: [None; SHADOW_TREE_MAX_WIDTH as usize],
            depth1_branch_contexts: [None, None, None, None],
            depth2_branch_contexts: [None, None, None, None],
            depth1_branch_prefills: [None, None, None, None],
            depth2_branch_prefills: [None, None, None, None],
            retained_slots: Vec::new(),
            deny_guard_terms: Vec::new(),
            system_prompt_token_estimate: None,
            root_external_score: ExternalScoreSlot::NEUTRAL,
            shared_kv_slot_id: 0,
            now_unix_sec: 1_000,
            host_axis: None,
            untrusted_ingress: false,
            commit_runtime: false,
        }
    }

    /// Constructs a public Shadow x Llama turn input configured for the model-agnostic
    /// OpenAI-compatible `/v1/chat/completions` dialect (`WireDialect::OpenAiChatCompletions`).
    #[must_use]
    pub fn new_chat(target: LoopbackTarget, model: PublicText, user_prompt: PublicText) -> Self {
        Self::new(PublicCompletionRequest::new(
            target,
            WireDialect::OpenAiChatCompletions,
            model,
            user_prompt,
        ))
    }

    /// Constructs a public Shadow x Llama turn input configured for the native `/completion`
    /// dialect (`WireDialect::NativeCompletion`).
    #[must_use]
    pub fn new_native(target: LoopbackTarget, model: PublicText, user_prompt: PublicText) -> Self {
        Self::new(PublicCompletionRequest::new(
            target,
            WireDialect::NativeCompletion,
            model,
            user_prompt,
        ))
    }

    /// Overrides the target wire dialect (`OpenAiChatCompletions` or `NativeCompletion`).
    #[must_use]
    pub const fn with_dialect(mut self, dialect: WireDialect) -> Self {
        self.request.dialect = dialect;
        self
    }

    /// Configures sampling temperature from a bounded integer in thousandths
    /// (`0..=MAX_TEMPERATURE_MILLI`) for `zero_float` callers.
    ///
    /// # Errors
    /// Returns [`KitError::Llama`] (`InvalidRequest`) when `milli > MAX_TEMPERATURE_MILLI`.
    pub fn with_temperature_milli(mut self, milli: u32) -> Result<Self, KitError> {
        self.request
            .set_temperature_milli(milli)
            .map_err(LlamaClientError::from)?;
        Ok(self)
    }
}

/// Combined outcome of one public Shadow x Llama composite turn.
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowLlamaTurnOutcome {
    /// Autonomous `Shadow` composite board outcome (profile, `56 B` telemetry event, mediation
    /// verdict, Box-Pareto report, and `StablePrefix` / `DynamicTail` partition plan).
    pub shadow: CompositeTurnOutcome,
    /// Loopback inference turn outcome (response text, attempts, latency sample, KV reuse flag,
    /// server timings, and last selected-token logprob).
    pub inference: PublicTurnResult,
    /// Derived Public-only 1-slot `StablePrefix` KV sharing hint applied on `/completion` or
    /// `/v1/chat/completions`.
    pub prefix_hint: Option<PublicStablePrefixHint>,
}

/// Resets public session state symmetrically and atomically across `board` and `client` between
/// independent problems (`Sector`, `FoldLog`, telemetry ring, sequence counter, `StablePrefix`
/// digest, public latency pressure filter, and client prefix tracking) without ever clearing
/// `Confined` KV taint latches (`INV-09`).
///
/// When `fresh_runtime` is `Some`, replaces the `Runtime` attached to `board` so subsequent
/// `commit_runtime: true` turns record a clean `0x0403` trace for the new session.
pub fn reset_shadow_llama_public_session<T: StreamTransport>(
    board: &mut ShadowCompositeBoard,
    client: &mut LlamaSidecarClient<T>,
    fresh_runtime: Option<(Runtime, SpaceId)>,
) {
    board.reset_session();
    if let Some(rt_binding) = fresh_runtime {
        let _ = board.replace_runtime(Some(rt_binding));
    }
    client.reset_public_session();
}

/// Erases a strictly public server KV cache slot (`POST /slots/{slot_id}?action=erase`) gated by
/// an authentic caller-provided public `Lv.1` [`Clearance<Action, JunctionMatchInfo>`],
/// invalidating client and board public prefix digests immediately.
///
/// Fails closed on denied clearance, non-`2xx` server status (including `404`/`405` when server
/// `--slots` is disabled), or transport failure, and **never** clears confined KV taint latches.
///
/// # Errors
/// Returns [`KitError`] on denied clearance, invalid endpoint, non-`2xx` HTTP status, or
/// transport failure.
pub fn erase_shadow_llama_public_kv_slot<T, S>(
    board: &mut ShadowCompositeBoard,
    client: &mut LlamaSidecarClient<T>,
    target: LoopbackTarget,
    slot_id: u32,
    clearance: Clearance<Action, JunctionMatchInfo>,
    topology_crc32: u32,
    llm_sink: &mut S,
) -> Result<u16, KitError>
where
    T: StreamTransport,
    S: EventSink,
{
    let permit = mint_verified_egress_permit(clearance, topology_crc32, true)?;
    board.invalidate_prefix_digest();
    Ok(client.erase_public_kv_slot(target, slot_id, permit, llm_sink)?)
}

/// Borrowed input bundle for [`execute_shadow_llama_confined_turn`].
pub struct ShadowLlamaConfinedInput<'a> {
    /// Root confined frame specification for `ShadowCompositeBoard::step_confined_isolated`.
    pub root_spec: &'a LocalFrameSpec,
    /// Optional confined child frame specifications (`0..=4`).
    pub children: &'a [LocalFrameSpec],
    /// Strictly loopback-bound confined completion request (`cache_prompt: false` locked).
    pub request: &'a LoopbackConfinedRequest,
    /// Optional confined `SpaceId` target when committing into an attached `Runtime`.
    pub commit_target: Option<SpaceId>,
    /// Logical wall-clock seconds forwarded to `commit_confined_frontier` when committing.
    pub now_unix_sec: u64,
}

/// Executes one strictly public Shadow x Llama composite turn:
/// 1. Validates the authentic caller-supplied `Lv.1` [`Clearance<Action, JunctionMatchInfo>`]
///    fail-closed before mutating board or network state,
/// 2. Ingests the client's public-partition latency pressure into `ShadowCompositeBoard` (0-bit
///    non-interferent with confined turns) so LLM pressure surfaces inside the generic
///    `PublicShadowTelemetryEvent` / `ColdTelemetrySink` NDJSON stream,
/// 3. Runs `ShadowCompositeBoard::step_public` under the selected 6-stage ablation profile,
/// 4. Projects `Shadow`'s `PartitionPlan` (`StablePrefix` -> `system_prompt` + `n_keep`;
///    `DynamicTail` -> `packed_context`) onto `PublicCompletionRequest` without duplicating
///    partition logic, and
/// 5. Executes `LlamaSidecarClient::run_public_turn_with_prefix` over validated numeric loopback.
///
/// # Errors
/// Returns [`KitError`] fail-closed on denied clearance, invalid request parameters, `Shadow`
/// `HaltFailClosed` / `Unsatisfiable` mediation, or transport/wire failure.
pub fn execute_shadow_llama_public_turn<T, S>(
    board: &mut ShadowCompositeBoard,
    client: &mut LlamaSidecarClient<T>,
    input: &ShadowLlamaTurnInput,
    provider: &dyn ContextProvider,
    clearance: Clearance<Action, JunctionMatchInfo>,
    topology_crc32: u32,
    llm_sink: &mut S,
) -> Result<ShadowLlamaTurnOutcome, KitError>
where
    T: StreamTransport,
    S: EventSink,
{
    // Stage 0 (`Autonomous`) is strictly non-LLM; reject fail-closed before mutating board
    // telemetry or initiating any loopback network I/O.
    let effective_stage = input
        .ablation_stage
        .unwrap_or_else(|| board.ablation_stage());
    if effective_stage == ShadowAblationStage::Autonomous {
        return Err(KitError::Llama(LlamaClientError::InvalidRequest));
    }

    let permit = mint_verified_egress_permit(clearance, topology_crc32, true)?;
    // Pre-validate base request wire parameters and any candidate branch prefills fail-closed
    // before touching public board state (`INV-11` atomicity).
    let mut base_probe = input.request.clone();
    if effective_stage == ShadowAblationStage::Passthrough {
        base_probe.cache_prompt = false;
        if base_probe.dialect == WireDialect::NativeCompletion {
            base_probe.n_keep = None;
        }
    }
    let _ = base_probe
        .encode_json_body(false)
        .map_err(LlamaClientError::from)?;
    if effective_stage != ShadowAblationStage::Passthrough
        && input.request.dialect == WireDialect::NativeCompletion
    {
        for pf in input
            .depth1_branch_prefills
            .iter()
            .chain(input.depth2_branch_prefills.iter())
            .flatten()
        {
            base_probe.guided_prefill = Some(pf.clone());
            let _ = base_probe
                .encode_json_body(false)
                .map_err(LlamaClientError::from)?;
        }
    }

    let prev_sample = client.latest_latency_sample();
    let comp_req = CompositeTurnRequest {
        ablation_stage: Some(effective_stage),
        locality_sig: derive_public_locality_sig(input),
        root_pressure_q15: prev_sample.pressure_q15,
        root_observed_pressure: prev_sample.pressured,
        root_ceiling_or_fault: prev_sample.ceiling_or_fault,
        root_deficit_q7: 128u8.saturating_sub(prev_sample.headroom_q7),
        root_external_score: input.root_external_score,
        anchor_fragment: input.anchor.as_ref().map(ShadowLaneFragment::fragment),
        pull_fragment: input.pull.as_ref().map(ShadowLaneFragment::fragment),
        deny_fragment: input.deny.as_ref().map(ShadowLaneFragment::fragment),
        depth1_branches: input.depth1_branches,
        depth2_branches: input.depth2_branches,
        host_axis: input.host_axis,
        untrusted_ingress: input.untrusted_ingress,
        commit_runtime: input.commit_runtime,
        now_unix_sec: input.now_unix_sec,
        ..CompositeTurnRequest::default()
    };

    let shadow = board.step_public(&comp_req, provider)?;
    if shadow.event.decision_kind == TelemetryDecisionKind::HaltFailClosed {
        return Err(KitError::Llama(LlamaClientError::FailClosedAborted));
    }

    let (wire_req, prefix_hint) = project_shadow_plan_to_request(input, &shadow)?;
    let inference =
        match client.run_public_turn_with_prefix(&wire_req, prefix_hint, permit, llm_sink) {
            Ok(res) => res,
            Err(err) => {
                // Invalidate public board prefix tracking on public HTTP failure so the next
                // turn never claims false prefix reuse.
                board.invalidate_prefix_digest();
                return Err(KitError::Llama(err));
            }
        };

    Ok(ShadowLlamaTurnOutcome {
        shadow,
        inference,
        prefix_hint,
    })
}

/// Borrowed clearance, topology digest, and context-provider bundle for arbitrated and
/// retained-session Shadow x Llama public turns (keeps call signatures compact with `0` `#[allow]`).
pub struct ShadowLlamaCallContext<'a> {
    /// Domain-agnostic context provider supplying `Shadow` search expansions.
    pub provider: &'a dyn ContextProvider,
    /// Authentic caller-supplied `Lv.1` public `Clearance` witness.
    pub clearance: Clearance<Action, JunctionMatchInfo>,
    /// CRC32 digest of the validated runtime topology binding `clearance`.
    pub topology_crc32: u32,
}

/// Executes one strictly public Shadow x Llama composite turn under closed-loop
/// [`PublicStreamArbiter`] arbitration with `DynamicTail`-only rewind recovery:
/// - Pre-validates stage, clearance, and request wire constraints before mutating `board`
///   (`INV-11` atomicity),
/// - Registers `PublicMediationIr` exclusion boundary terms into `arbiter`'s zero-alloc
///   trailing deny window (`hold = 1`),
/// - On bounded rewind, keeps `StablePrefix` (`system_prompt`, `slot_id`, `cache_prompt`,
///   `n_keep`, `commit_plan`) 100% invariant and re-lowers strictly `DynamicTail` via
///   [`lower_dynamic_tail_for_rewind`] without echoing forbidden terms so `temperature = 0`
///   deterministic decoding escapes cleanly.
///
/// # Errors
/// Returns [`KitError`] fail-closed on denied clearance, invalid request parameters, `Shadow`
/// `HaltFailClosed` / `Unsatisfiable` mediation, arbiter fail-closed abort, or transport failure.
pub fn execute_shadow_llama_public_arbitrated_turn<T, S>(
    board: &mut ShadowCompositeBoard,
    client: &mut LlamaSidecarClient<T>,
    arbiter: &mut PublicStreamArbiter,
    input: &ShadowLlamaTurnInput,
    call: ShadowLlamaCallContext<'_>,
    llm_sink: &mut S,
) -> Result<ShadowLlamaTurnOutcome, KitError>
where
    T: StreamTransport,
    S: EventSink,
{
    let effective_stage = input
        .ablation_stage
        .unwrap_or_else(|| board.ablation_stage());
    if effective_stage == ShadowAblationStage::Autonomous {
        return Err(KitError::Llama(LlamaClientError::InvalidRequest));
    }

    let permit = mint_verified_egress_permit(call.clearance, call.topology_crc32, true)?;
    let mut base_probe = input.request.clone();
    if effective_stage == ShadowAblationStage::Passthrough {
        base_probe.cache_prompt = false;
        if base_probe.dialect == WireDialect::NativeCompletion {
            base_probe.n_keep = None;
        }
    }
    let _ = base_probe
        .encode_json_body(false)
        .map_err(LlamaClientError::from)?;
    if effective_stage != ShadowAblationStage::Passthrough
        && input.request.dialect == WireDialect::NativeCompletion
    {
        for pf in input
            .depth1_branch_prefills
            .iter()
            .chain(input.depth2_branch_prefills.iter())
            .flatten()
        {
            base_probe.guided_prefill = Some(pf.clone());
            let _ = base_probe
                .encode_json_body(false)
                .map_err(LlamaClientError::from)?;
        }
    }

    let prev_sample = client.latest_latency_sample();
    let comp_req = CompositeTurnRequest {
        ablation_stage: Some(effective_stage),
        locality_sig: derive_public_locality_sig(input),
        root_pressure_q15: prev_sample.pressure_q15,
        root_observed_pressure: prev_sample.pressured,
        root_ceiling_or_fault: prev_sample.ceiling_or_fault,
        root_deficit_q7: 128u8.saturating_sub(prev_sample.headroom_q7),
        root_external_score: input.root_external_score,
        anchor_fragment: input.anchor.as_ref().map(ShadowLaneFragment::fragment),
        pull_fragment: input.pull.as_ref().map(ShadowLaneFragment::fragment),
        deny_fragment: input.deny.as_ref().map(ShadowLaneFragment::fragment),
        depth1_branches: input.depth1_branches,
        depth2_branches: input.depth2_branches,
        host_axis: input.host_axis,
        untrusted_ingress: input.untrusted_ingress,
        commit_runtime: input.commit_runtime,
        now_unix_sec: input.now_unix_sec,
        ..CompositeTurnRequest::default()
    };

    let shadow = board.step_public(&comp_req, call.provider)?;
    if shadow.event.decision_kind == TelemetryDecisionKind::HaltFailClosed {
        return Err(KitError::Llama(LlamaClientError::FailClosedAborted));
    }

    let (wire_req, prefix_hint, ir_opt) = project_shadow_plan_to_request_with_ir(input, &shadow)?;
    arbiter.upward_mut().clear_deny_terms();
    for explicit in &input.deny_guard_terms {
        let _ = arbiter.upward_mut().register_deny_term(explicit);
    }
    if let Some(ref ir) = ir_opt {
        for term in collect_public_deny_terms(ir) {
            let _ = arbiter.upward_mut().register_deny_term(&term);
        }
    }

    let base_existing_tail = input
        .request
        .packed_context
        .as_ref()
        .map(|p| p.text.as_str().to_owned());
    let inference = match client.run_public_arbitrated_turn_with_rewind(
        &wire_req,
        prefix_hint,
        arbiter,
        permit,
        |ctx, _arb, _sink| {
            let new_tail_str = if let Some(ref ir) = ir_opt {
                let escalated = lower_dynamic_tail_for_rewind(
                    ir,
                    ctx.rewind_index,
                    ctx.deny_guard_triggered,
                    ctx.repetition_detected,
                );
                match base_existing_tail.as_deref() {
                    Some(prefix) if !prefix.is_empty() => format!("{prefix}\n{escalated}"),
                    _ => escalated,
                }
            } else {
                let recovery = if ctx.rewind_index >= 2 {
                    "Constraint: Answer directly in one concise grounded paragraph."
                } else {
                    "Recovery: Answer concisely without repetition."
                };
                match ctx.previous_dynamic_tail {
                    Some(prev) if !prev.text.is_empty() => {
                        format!("{}\n\n{recovery}", prev.text.as_str())
                    }
                    _ => recovery.to_string(),
                }
            };
            let used_bytes = new_tail_str.len();
            let used_chars = new_tail_str.chars().count();
            let used_tokens = estimate_prompt_tokens(&new_tail_str) as usize;
            Some(PublicPackedContext {
                text: PublicText::new(new_tail_str),
                adopted: Vec::new(),
                used_bytes,
                used_chars,
                used_tokens,
                dropped_over_budget: 0,
                effective_max_bytes: used_bytes.max(ctx.budget_hint.max_bytes),
            })
        },
        llm_sink,
    ) {
        Ok(res) => res,
        Err(err) => {
            board.invalidate_prefix_digest();
            return Err(KitError::Llama(err));
        }
    };

    Ok(ShadowLlamaTurnOutcome {
        shadow,
        inference,
        prefix_hint,
    })
}

/// Resets public session state symmetrically across [`ShadowRetainedSession`] and
/// [`LlamaSidecarClient`] while monotonically preserving irreversible broadcast lockouts and
/// confined KV taint latches (`INV-09`).
pub fn reset_shadow_llama_public_retained_session<T: StreamTransport>(
    session: &mut ShadowRetainedSession,
    client: &mut LlamaSidecarClient<T>,
    fresh_runtime: Option<(Runtime, SpaceId)>,
) {
    session.reset_public_session();
    if let Some(rt_binding) = fresh_runtime {
        session.replace_runtime(Some(rt_binding));
    }
    client.reset_public_session();
}

/// Erases a strictly public server KV slot through [`ShadowRetainedSession`] without exposing
/// `&mut ShadowCompositeBoard` publicly.
///
/// # Errors
/// Returns [`KitError`] on denied clearance, invalid endpoint, non-`2xx` HTTP status, or
/// transport failure.
pub fn erase_shadow_llama_public_retained_kv_slot<T, S>(
    session: &mut ShadowRetainedSession,
    client: &mut LlamaSidecarClient<T>,
    target: LoopbackTarget,
    slot_id: u32,
    clearance: Clearance<Action, JunctionMatchInfo>,
    topology_crc32: u32,
    llm_sink: &mut S,
) -> Result<u16, KitError>
where
    T: StreamTransport,
    S: EventSink,
{
    erase_shadow_llama_public_kv_slot(
        session.board_mut_for_public_bridge(),
        client,
        target,
        slot_id,
        clearance,
        topology_crc32,
        llm_sink,
    )
}

/// Executes one strictly public Shadow x Llama turn through [`ShadowRetainedSession`] with
/// optional closed-loop [`PublicStreamArbiter`] arbitration.
///
/// # Errors
/// Returns [`KitError`] fail-closed on denied clearance, invalid request parameters, `Shadow`
/// rejection, arbiter abort, or loopback transport failure.
pub fn execute_shadow_llama_public_retained_turn<T, S>(
    session: &mut ShadowRetainedSession,
    client: &mut LlamaSidecarClient<T>,
    arbiter: Option<&mut PublicStreamArbiter>,
    input: &ShadowLlamaTurnInput,
    call: ShadowLlamaCallContext<'_>,
    llm_sink: &mut S,
) -> Result<ShadowLlamaTurnOutcome, KitError>
where
    T: StreamTransport,
    S: EventSink,
{
    let board = session.board_mut_for_public_bridge();
    match arbiter {
        Some(arb) => {
            execute_shadow_llama_public_arbitrated_turn(board, client, arb, input, call, llm_sink)
        }
        None => execute_shadow_llama_public_turn(
            board,
            client,
            input,
            call.provider,
            call.clearance,
            call.topology_crc32,
            llm_sink,
        ),
    }
}

fn prevalidate_confined_request<T: StreamTransport>(
    client: &LlamaSidecarClient<T>,
    request: &LoopbackConfinedRequest,
) -> Result<(), KitError> {
    if client.config_wire_capabilities().cache_suppression == liminika_runtime::Lacuna::Unobserved
        || !request
            .dialect
            .allows_confined_turn(request.allow_unverified_openai_dialect)
    {
        return Err(KitError::Llama(
            LlamaClientError::ConfinedDialectUnsupported,
        ));
    }
    let probe_body = request
        .encode_confined_body()
        .map_err(LlamaClientError::from)?;
    drop(probe_body);
    Ok(())
}

/// Executes one isolated `Confined` Shadow x Llama turn:
/// - Validates the authentic `Clearance` into a [`liminika_runtime::LoopbackConfinedPermit`] and
///   pre-validates `input.request` fail-closed before mutating board or runtime state (`INV-11`),
/// - Runs `ShadowCompositeBoard::step_confined_isolated` (strict 0-bit non-interference with
///   public telemetry rings, cold NDJSON sinks, and public sector/fold state) and halts
///   fail-closed without touching `client` whenever `ContinuationAction::HaltFailClosed` fires,
/// - Runs `LlamaSidecarClient::run_confined_turn` (forcing `cache_prompt: false`, invalidating
///   any tracked Public `StablePrefix` KV reuse state immediately, latching KV taint, and issuing
///   `/slots/{id}?action=erase`).
///
/// # Errors
/// Returns [`KitError`] fail-closed on denied clearance, unsupported confined dialect, invalid
/// request parameters, `Shadow` rejection or `HaltFailClosed`, or loopback transport/wire error.
pub fn execute_shadow_llama_confined_turn<T, S>(
    board: &mut ShadowCompositeBoard,
    client: &mut LlamaSidecarClient<T>,
    input: ShadowLlamaConfinedInput<'_>,
    provider: &dyn ContextProvider,
    clearance: Clearance<Action, JunctionMatchInfo>,
    topology_crc32: u32,
    llm_sink: &mut S,
) -> Result<(ConfinedContinuationPlan, ConfinedTurnResult), KitError>
where
    T: StreamTransport,
    S: EventSink,
{
    let permit = mint_verified_confined_loopback_permit(clearance, topology_crc32)?;
    prevalidate_confined_request(client, input.request)?;
    let shadow_plan = board.step_confined_isolated(
        input.root_spec,
        input.children,
        provider,
        input.commit_target,
        input.now_unix_sec,
    )?;
    if matches!(
        shadow_plan.action(),
        ContinuationAction::HaltFailClosed { .. }
    ) {
        return Err(KitError::Llama(LlamaClientError::FailClosedAborted));
    }
    let turn_res = client.run_confined_turn(input.request, permit, llm_sink)?;
    Ok((shadow_plan, turn_res))
}

/// Executes one isolated `Confined` Shadow x Llama turn through [`ShadowRetainedSession`] via
/// [`ShadowRetainedSession::step_confined_isolated`] (reusing the session's owned
/// `ConfinedRetainedZone` scratch state rather than bypassing through a public bridge), failing
/// closed and immediately scrubbing any confined zone whenever irreversible broadcast lockout is
/// active (`INV-09`), pre-validating `input.request` (`INV-11`), and halting before network I/O
/// on `ContinuationAction::HaltFailClosed`.
///
/// # Errors
/// Returns [`KitError::Retained`] (`BroadcastLockoutActive`) when broadcast-locked or detached
/// from a confined zone, or any clearance, `Shadow`, `HaltFailClosed`, dialect, or loopback
/// transport error.
pub fn execute_shadow_llama_confined_retained_turn<T, S>(
    session: &mut ShadowRetainedSession,
    client: &mut LlamaSidecarClient<T>,
    input: ShadowLlamaConfinedInput<'_>,
    call: ShadowLlamaCallContext<'_>,
    llm_sink: &mut S,
) -> Result<(ConfinedContinuationPlan, ConfinedTurnResult), KitError>
where
    T: StreamTransport,
    S: EventSink,
{
    session.enforce_not_broadcast_locked()?;
    let permit = mint_verified_confined_loopback_permit(call.clearance, call.topology_crc32)?;
    prevalidate_confined_request(client, input.request)?;
    let shadow_plan = session.step_confined_isolated(
        input.root_spec,
        input.children,
        call.provider,
        input.commit_target,
        input.now_unix_sec,
    )?;
    if matches!(
        shadow_plan.action(),
        ContinuationAction::HaltFailClosed { .. }
    ) {
        return Err(KitError::Llama(LlamaClientError::FailClosedAborted));
    }
    let turn_res = client.run_confined_turn(input.request, permit, llm_sink)?;
    Ok((shadow_plan, turn_res))
}

fn derive_public_locality_sig(input: &ShadowLlamaTurnInput) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for &b in input.request.user_prompt.as_str().as_bytes() {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    if h == 0 { 1 } else { h }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ShadowLlamaTurnInput>();
    assert_send_sync::<ShadowLlamaTurnOutcome>();
};
