// name: apps/liminika/kit/src/shadow_board/llama_bridge.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thin `feature = "llama"` composition wiring the domain-agnostic [`ShadowCompositeBoard`]
//! (6-stage ablation, 3+1 directionless lane mounting, `StablePrefix` / `DynamicTail`
//! partitioning, tree search, `Sector` folding, Box-Pareto, and generic NDJSON telemetry) onto
//! [`LlamaSidecarClient`] (`0` float, `0` direct OS I/O, `0` new `declassify`, `0` duplicated
//! partitioner or LLM-specific telemetry schema).

use liminika_llama::{
    ConfinedTurnResult, LlamaClientError, LlamaSidecarClient, PublicStablePrefixHint,
    PublicTurnResult, StreamTransport,
};
use liminika_llm::confinement::PublicText;
use liminika_llm::diagnostics::EventSink;
use liminika_llm::packer::PublicPackedContext;
use liminika_llm::wire::{LoopbackConfinedRequest, PublicCompletionRequest};
use liminika_llm::wire_error::WireDialect;
use liminika_runtime::{Action, Clearance, JunctionMatchInfo, SpaceId};
use liminika_shadow::{
    ConfinedContinuationPlan, ContextProvider, EffectiveLaneKind, ExternalScoreSlot,
    LocalFrameSpec, MediationVerdict, PartitionPlan, SHADOW_TREE_MAX_WIDTH, SlotStrategy,
    TelemetryDecisionKind, UndirectedFragment,
};

use crate::error::KitError;
use crate::local_llama::{mint_verified_confined_loopback_permit, mint_verified_egress_permit};
use crate::shadow_board::{
    CompositeBranchInput, CompositeTurnOutcome, CompositeTurnRequest, ShadowAblationStage,
    ShadowCompositeBoard,
};

/// Validated directionless UTF-8 public text fragment paired with its raw-byte-free
/// [`UndirectedFragment`] projection (`0` inherent lane bias until mounted onto `Anchor`, `Pull`,
/// or `Deny`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShadowLaneFragment {
    text: PublicText,
    projected: UndirectedFragment,
}

impl ShadowLaneFragment {
    /// Validates raw public UTF-8 text fail-closed through [`UndirectedFragment::parse_bytes`]
    /// (rejecting empty/whitespace-only inputs, `> 4,096 B`, NUL, disallowed control bytes,
    /// BiDi overrides, and BOM).
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`] (`InvalidFragmentInput`) on any validation failure.
    pub fn parse_public(raw: impl Into<String>) -> Result<Self, KitError> {
        let s = raw.into();
        let projected = UndirectedFragment::parse_bytes(s.as_bytes())?;
        Ok(Self {
            text: PublicText::new(s),
            projected,
        })
    }

    /// Borrows the validated public UTF-8 text.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.text.as_str()
    }

    /// Returns the raw-byte-free [`UndirectedFragment`] projection for lane mounting.
    #[inline]
    #[must_use]
    pub const fn fragment(&self) -> UndirectedFragment {
        self.projected
    }
}

/// Public turn input composing [`ShadowCompositeBoard`] with [`LlamaSidecarClient`].
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowLlamaTurnInput {
    /// Base public completion request template (`target`, `dialect`, `model`, `user_prompt`,
    /// `max_tokens`, `stop`, `seed`, `grammar`, `guided_prefill`, etc.).
    pub request: PublicCompletionRequest,
    /// Optional per-turn 6-stage ablation override (`None` uses the board's active stage).
    pub ablation: Option<ShadowAblationStage>,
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
    /// Colorless external integer score slot active under `PureShadow` / `ExternalScoreFusion`.
    pub root_external_score: ExternalScoreSlot,
    /// Shared public server KV slot identifier used when `StablePrefix` caching is active.
    pub shared_kv_slot_id: u32,
    /// Logical wall-clock seconds forwarded when `commit_runtime` is enabled.
    pub now_unix_sec: u64,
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
            ablation: None,
            anchor: None,
            pull: None,
            deny: None,
            depth1_branches: [None; SHADOW_TREE_MAX_WIDTH as usize],
            depth2_branches: [None; SHADOW_TREE_MAX_WIDTH as usize],
            root_external_score: ExternalScoreSlot::NEUTRAL,
            shared_kv_slot_id: 0,
            now_unix_sec: 1_000,
            untrusted_ingress: false,
            commit_runtime: false,
        }
    }
}

/// Combined outcome of one public Shadow x Llama composite turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShadowLlamaTurnOutcome {
    /// Autonomous `Shadow` composite board outcome (profile, `56 B` telemetry event, mediation
    /// verdict, Box-Pareto report, and `StablePrefix` / `DynamicTail` partition plan).
    pub shadow: CompositeTurnOutcome,
    /// Loopback inference turn outcome (response text, attempts, latency sample, KV reuse flag).
    pub inference: PublicTurnResult,
    /// Derived Public-only 1-slot `StablePrefix` KV sharing hint applied on `/completion`.
    pub prefix_hint: Option<PublicStablePrefixHint>,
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
    let permit = mint_verified_egress_permit(clearance, topology_crc32, true)?;
    // Pre-validate base request wire parameters fail-closed before touching public board state.
    let _ = input
        .request
        .encode_json_body(false)
        .map_err(LlamaClientError::from)?;

    let prev_sample = client.latest_latency_sample();
    let comp_req = CompositeTurnRequest {
        ablation: input.ablation,
        locality_sig: derive_public_locality_sig(input),
        root_pressure_q15: prev_sample.pressure_q15,
        root_deficit_q7: 128u8.saturating_sub(prev_sample.headroom_q7),
        root_external_score: input.root_external_score,
        anchor_fragment: input.anchor.as_ref().map(ShadowLaneFragment::fragment),
        pull_fragment: input.pull.as_ref().map(ShadowLaneFragment::fragment),
        deny_fragment: input.deny.as_ref().map(ShadowLaneFragment::fragment),
        depth1_branches: input.depth1_branches,
        depth2_branches: input.depth2_branches,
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
    let inference = client.run_public_turn_with_prefix(&wire_req, prefix_hint, permit, llm_sink)?;

    Ok(ShadowLlamaTurnOutcome {
        shadow,
        inference,
        prefix_hint,
    })
}

/// Executes one isolated `Confined` Shadow x Llama turn:
/// - Validates the authentic `Clearance` into a [`liminika_runtime::LoopbackConfinedPermit`],
/// - Runs `ShadowCompositeBoard::step_confined_isolated` (strict 0-bit non-interference with
///   public telemetry rings, cold NDJSON sinks, and public sector/fold state),
/// - Runs `LlamaSidecarClient::run_confined_turn` (forcing `cache_prompt: false`, invalidating
///   any tracked Public `StablePrefix` KV reuse state immediately, latching KV taint, and issuing
///   `/slots/{id}?action=erase`).
///
/// # Errors
/// Returns [`KitError`] fail-closed on denied clearance, unsupported confined dialect, `Shadow`
/// rejection, or loopback transport/wire error.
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
    let shadow_plan = board.step_confined_isolated(
        input.root_spec,
        input.children,
        provider,
        input.commit_target,
        input.now_unix_sec,
    )?;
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

fn append_section(dst: &mut String, part: &str) {
    if part.is_empty() {
        return;
    }
    if !dst.is_empty() {
        dst.push('\n');
    }
    dst.push_str(part);
}

fn assemble_partition_buffers(
    input: &ShadowLlamaTurnInput,
    plan: &PartitionPlan,
    mediation: Option<MediationVerdict>,
) -> (String, String) {
    let mut prefix = String::new();
    for placed in plan.stable_prefix() {
        match placed.lane {
            EffectiveLaneKind::Deny => {
                if let Some(ref frag) = input.deny {
                    append_section(&mut prefix, frag.as_str());
                }
            }
            EffectiveLaneKind::Anchor => {
                if let Some(ref frag) = input.anchor {
                    append_section(&mut prefix, frag.as_str());
                }
            }
            EffectiveLaneKind::Pull | EffectiveLaneKind::Mediate => {}
        }
    }

    let mut tail = String::new();
    for placed in plan.dynamic_tail() {
        match placed.lane {
            EffectiveLaneKind::Pull => {
                if let Some(ref frag) = input.pull {
                    append_section(&mut tail, frag.as_str());
                }
            }
            EffectiveLaneKind::Mediate => {
                if let Some(med) = mediation
                    && (med.active_mask & 0b1000) != 0
                {
                    let marker = format!(
                        "[MEDIATE friction_q7={} denied_overlap={}]",
                        med.friction_q7, med.denied_overlap_units
                    );
                    append_section(&mut tail, &marker);
                }
            }
            EffectiveLaneKind::Deny | EffectiveLaneKind::Anchor => {}
        }
    }
    (prefix, tail)
}

fn project_shadow_plan_to_request(
    input: &ShadowLlamaTurnInput,
    shadow: &CompositeTurnOutcome,
) -> Result<(PublicCompletionRequest, Option<PublicStablePrefixHint>), KitError> {
    let mut wire_req = input.request.clone();
    if !shadow.ablation.use_frame_partition {
        // Stage 1 (`Passthrough`): preserve raw request without Shadow prefix injection.
        wire_req.n_keep = None;
        return Ok((wire_req, None));
    }

    let Some(ref plan) = shadow.partition else {
        return Ok((wire_req, None));
    };

    let (stable_prefix, dynamic_tail) = assemble_partition_buffers(input, plan, shadow.mediation);

    if !stable_prefix.is_empty() {
        let mut combined_sys = String::new();
        if let Some(ref existing) = wire_req.system_prompt {
            append_section(&mut combined_sys, existing.as_str());
        }
        append_section(&mut combined_sys, &stable_prefix);
        wire_req.system_prompt = Some(PublicText::new(combined_sys));
    }

    if !dynamic_tail.is_empty() {
        let mut combined_ctx = String::new();
        if let Some(ref existing) = wire_req.packed_context {
            append_section(&mut combined_ctx, existing.text.as_str());
        }
        append_section(&mut combined_ctx, &dynamic_tail);
        let used_bytes = combined_ctx.len();
        let used_chars = combined_ctx.chars().count();
        let used_tokens = combined_ctx
            .split_whitespace()
            .count()
            .max(usize::from(!combined_ctx.is_empty()));
        wire_req.packed_context = Some(PublicPackedContext {
            text: PublicText::new(combined_ctx),
            adopted: Vec::new(),
            used_bytes,
            used_chars,
            used_tokens,
            dropped_over_budget: usize::from(plan.dropped_count),
            effective_max_bytes: used_bytes,
        });
    }

    let prefix_hint = if wire_req.dialect == WireDialect::NativeCompletion
        && plan.stable_prefix_digest != 0
        && matches!(plan.slot_strategy, SlotStrategy::SharedSingleSlot)
    {
        let n_keep = wire_req.n_keep.unwrap_or(plan.stable_prefix_cost.max(1));
        Some(PublicStablePrefixHint::new(
            plan.stable_prefix_digest,
            n_keep,
            input.shared_kv_slot_id,
        )?)
    } else {
        None
    };

    Ok((wire_req, prefix_hint))
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ShadowLaneFragment>();
    assert_send_sync::<ShadowLlamaTurnInput>();
    assert_send_sync::<ShadowLlamaTurnOutcome>();
};
