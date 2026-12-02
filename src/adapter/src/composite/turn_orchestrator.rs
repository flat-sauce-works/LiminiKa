// name: src/adapter/src/composite/turn_orchestrator.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Central `liminal` turn-boundary gate ([`TurnOrchestrator`]), abstract recall source
//! ([`AttractorRecallSource`]), and sealed [`TurnSteeringPlan`].
//!
//! All per-turn recall, snapshot composition, KV-cache stepping, cognitive circuit binding,
//! `LacunaPartition8` separation ($S \cap O$ vs. $O \setminus S$ vs. $\bot$), and core-layer
//! synchronization pass through [`TurnOrchestrator::prepare_turn`] as a single atomic boundary.

use crate::host::space_runtime::HostSpaceRuntime;
use crate::llm::corpus_recall::{
    AttractorRecallSource, LacunaBoundaryState, OwnedAttractorRecall,
    build_exterior_sandbox_anchors_per_layer_from_projection,
    build_fact_anchors_per_layer_from_projection, build_guard_anchors_per_layer_from_projection,
    build_persona_anchors_per_layer_from_projection, classify_guard_tier_from_projection,
    context_fingerprint_from_projection, join_exterior_context_from_projection,
    join_fact_context_from_projection, join_persona_context_from_projection,
};
use crate::llm::model_adapter::ModelSteeringAdapter;
use crate::llm::pooling::validate_token_include_mask;
use crate::llm::stratum::StratumProbeTelemetry;
use liminika_core::abi::lmnk_q7_t;
use liminika_core::liminal::{
    BoundaryPulse, LacunaPartition8, LmnkResult, MAX_ATTENTION_HEADS, MAX_COMPOSITE_SPACES,
};
use liminika_core::runtime::{
    CognitiveCircuitThresholdPolicy, EpistemicHorizonReading, GatewayFrame, GuardPhaseAnchor,
    ObjectiveFact, RamPhaseKvGopCache, RamPhaseKvStepOutcome, SubjectivePersona,
};
use liminika_core::stigmergy::{
    CognitiveCircuitBankOps, CognitiveTrajectoryLedger, OverlapDiscoveryReport,
    StigmergicActionDecision, StigmergicFragmentEnsembleReport,
};

/// Lightweight per-turn recall summary carried inside [`TurnSteeringPlan`].
#[derive(Debug, Clone)]
pub struct TurnRecallSummary {
    /// Classified boundary state (`InsideBasin`, `LiminalBoundary`, or `LiminalExterior`).
    pub lacuna_state: LacunaBoundaryState,
    /// Top-1 Fact resonance score.
    pub top1_fact_score: f32,
    /// Top-2 Fact resonance score.
    pub top2_fact_score: f32,
    /// Top-1 Persona resonance score.
    pub top1_persona_score: f32,
    /// Guard conflict margin (`max_guard_score - top1_fact_or_persona`).
    pub guard_conflict_margin: f32,
    /// Ordered anchor IDs in the $S \cap O$ (`SelfRef`) channel.
    pub recalled_fact_anchors: Vec<u32>,
    /// Selected substrate action decision.
    pub action_decision: StigmergicActionDecision,
    /// Authoritative 128-byte core [`GatewayFrame`].
    pub gateway_frame: GatewayFrame,
    /// Active consolidated [`CognitiveTrajectoryLedger`] for this turn.
    pub cognitive_trajectory: CognitiveTrajectoryLedger,
}

impl TurnRecallSummary {
    /// Projects an [`OwnedAttractorRecall`] into a [`TurnRecallSummary`].
    #[must_use]
    pub fn from_owned_recall(recall: &OwnedAttractorRecall) -> Self {
        Self {
            lacuna_state: recall.lacuna_state,
            top1_fact_score: recall.top1_fact_score,
            top2_fact_score: recall.top2_fact_score,
            top1_persona_score: recall.top1_persona_score,
            guard_conflict_margin: recall.guard_conflict_margin,
            recalled_fact_anchors: recall.recalled_facts.iter().map(|a| a.anchor_id).collect(),
            action_decision: recall.action_decision,
            gateway_frame: recall.gateway_frame,
            cognitive_trajectory: recall.telemetry.cognitive_trajectory,
        }
    }
}

/// Per-turn inputs passed into [`TurnOrchestrator::prepare_turn`].
pub struct TurnPrepareInput<
    'a,
    P: CognitiveCircuitThresholdPolicy + ?Sized,
    B: CognitiveCircuitBankOps,
> {
    /// Per-layer flattened query token activations `[seq_len * q_rot_len]`.
    pub query_token_qs: &'a [Vec<f32>],
    /// Number of tokens in the raw query sequence (`seq_len`).
    pub query_seq_len: usize,
    /// Optional per-token inclusion mask (`len == query_seq_len`, `true` = include,
    /// `false` = exclude). `None` preserves bit-identical full-sequence text behavior.
    pub token_include_mask: Option<Vec<bool>>,
    /// Monotonic 1-based turn index for KV-cache recency tracking.
    pub turn_index: u32,
    /// Threshold policy governing KV-cache circuit blending and resonance gating.
    pub kv_policy: &'a P,
    /// Optional override for minimum KV-cache resonance threshold (`Q0.7`).
    pub kv_min_resonance_override: Option<lmnk_q7_t>,
    /// Optional persistent persona cognitive circuit bank seeded into recall and KV stepping.
    pub persona_bank: Option<&'a B>,
    /// Optional per-turn RoPE layer steering mask override (`None` inherits `adapter.geometry()`).
    pub layer_steer_mask_override: Option<u64>,
}

/// Sealed per-turn steering plan issued exclusively by [`TurnOrchestrator::prepare_turn`].
///
/// Enforces strict `liminal` topological separation between `SelfRef` ($S \cap O$),
/// `Exterior` ($O \setminus S$), and `Persona` channels via private fields and read-only
/// accessors so downstream callers cannot accidentally conflate external sandbox pointers into
/// self-referential steering slices.
#[derive(Debug, Clone)]
pub struct TurnSteeringPlan {
    recall_summary: TurnRecallSummary,
    min_local_lacuna_depth: f32,
    lacuna_partition: LacunaPartition8,
    telemetry: StratumProbeTelemetry,
    horizon: EpistemicHorizonReading,
    overlap_report: OverlapDiscoveryReport,
    ensemble_report: Option<StigmergicFragmentEnsembleReport>,
    kv_outcome: RamPhaseKvStepOutcome,
    is_known_unknown_exterior: bool,
    is_guard_trap: bool,
    is_soft_guard_caution: bool,
    context_fingerprint: u64,
    layer_steer_mask_override: Option<u64>,
    self_ref_context: String,
    exterior_context: String,
    persona_context: String,
    self_ref_anchors_per_layer: Vec<Vec<ObjectiveFact<[lmnk_q7_t; MAX_ATTENTION_HEADS]>>>,
    exterior_sandbox_anchors_per_layer: Vec<Vec<ObjectiveFact<[lmnk_q7_t; MAX_ATTENTION_HEADS]>>>,
    persona_anchors_per_layer: Vec<Vec<SubjectivePersona<[lmnk_q7_t; MAX_ATTENTION_HEADS]>>>,
    guard_anchors_per_layer: Vec<Vec<GuardPhaseAnchor>>,
}

impl TurnSteeringPlan {
    /// Returns the lightweight [`TurnRecallSummary`] for this turn.
    #[inline]
    #[must_use]
    pub const fn recall_summary(&self) -> &TurnRecallSummary {
        &self.recall_summary
    }

    /// Returns the classified [`LacunaBoundaryState`] for this turn.
    #[inline]
    #[must_use]
    pub const fn lacuna_state(&self) -> LacunaBoundaryState {
        self.recall_summary.lacuna_state
    }

    /// Returns the branchless 4-region [`LacunaPartition8`] computed for this turn.
    #[inline]
    #[must_use]
    pub const fn lacuna_partition(&self) -> LacunaPartition8 {
        self.lacuna_partition
    }

    /// Returns the selected substrate [`StigmergicActionDecision`].
    #[inline]
    #[must_use]
    pub const fn action_decision(&self) -> StigmergicActionDecision {
        self.recall_summary.action_decision
    }

    /// Returns the authoritative 128-byte core [`GatewayFrame`].
    #[inline]
    #[must_use]
    pub const fn gateway_frame(&self) -> &GatewayFrame {
        &self.recall_summary.gateway_frame
    }

    /// Returns the cross-channel [`StratumProbeTelemetry`] captured during recall.
    #[inline]
    #[must_use]
    pub const fn telemetry(&self) -> &StratumProbeTelemetry {
        &self.telemetry
    }

    /// Returns the core [`EpistemicHorizonReading`] synchronized onto the adapter.
    #[inline]
    #[must_use]
    pub const fn horizon(&self) -> &EpistemicHorizonReading {
        &self.horizon
    }

    /// Returns the core [`OverlapDiscoveryReport`] synchronized onto the adapter.
    #[inline]
    #[must_use]
    pub const fn overlap_report(&self) -> &OverlapDiscoveryReport {
        &self.overlap_report
    }

    /// Returns the optional micro-ensemble report when `>= 2` self-ref anchors were synthesized.
    #[inline]
    #[must_use]
    pub const fn ensemble_report(&self) -> Option<&StigmergicFragmentEnsembleReport> {
        self.ensemble_report.as_ref()
    }

    /// Returns the RAM phase KV-cache step outcome recorded for this turn.
    #[inline]
    #[must_use]
    pub const fn kv_outcome(&self) -> RamPhaseKvStepOutcome {
        self.kv_outcome
    }

    /// Returns the top-1 Fact resonance score.
    #[inline]
    #[must_use]
    pub const fn top1_fact_score(&self) -> f32 {
        self.recall_summary.top1_fact_score
    }

    /// Returns the top-2 Fact resonance score.
    #[inline]
    #[must_use]
    pub const fn top2_fact_score(&self) -> f32 {
        self.recall_summary.top2_fact_score
    }

    /// Returns the top-1 Persona resonance score.
    #[inline]
    #[must_use]
    pub const fn top1_persona_score(&self) -> f32 {
        self.recall_summary.top1_persona_score
    }

    /// Returns the smallest local `Liminal` depth observed across corpus attractors.
    #[inline]
    #[must_use]
    pub const fn min_local_lacuna_depth(&self) -> f32 {
        self.min_local_lacuna_depth
    }

    /// Returns the Guard conflict margin (`max_guard_score - top1_fact_or_persona`).
    #[inline]
    #[must_use]
    pub const fn guard_conflict_margin(&self) -> f32 {
        self.recall_summary.guard_conflict_margin
    }

    /// Returns `true` when an isolated $O \setminus S$ (`Exterior`) known-unknown pointer is staged.
    #[inline]
    #[must_use]
    pub const fn is_known_unknown_exterior(&self) -> bool {
        self.is_known_unknown_exterior
    }

    /// Returns `true` when Layer 1 hard-block Guard dominance or `RepulsionEscape` requires
    /// defensive steering and bypass lock.
    #[inline]
    #[must_use]
    pub const fn is_guard_trap(&self) -> bool {
        self.is_guard_trap
    }

    /// Returns `true` when Layer 2 soft-caution Guard (`0 < margin <= hard_margin`) emitted
    /// an adapter-attenuated `+R_soft` anchor while preserving Fact grounding without engaging
    /// full `guard_turn` bypass lock.
    #[inline]
    #[must_use]
    pub const fn is_soft_guard_caution(&self) -> bool {
        self.is_soft_guard_caution
    }

    /// Returns `true` when the query lies strictly inside unobserved space ($\overline{S \cup O}$)
    /// without a staged $O \setminus S$ known-unknown pointer.
    #[inline]
    #[must_use]
    pub const fn is_unobserved_lacuna(&self) -> bool {
        matches!(
            self.recall_summary.lacuna_state,
            LacunaBoundaryState::LiminalExterior
        ) && !self.is_known_unknown_exterior
    }

    /// Returns `true` when RoPE/Rank-1 steering is authorized for this turn (any Guard trap,
    /// Layer 2 soft-caution Guard, `SelfRef` basin/boundary match, or staged $O \setminus S$
    /// exterior pointer).
    #[inline]
    #[must_use]
    pub const fn steering_eligible(&self) -> bool {
        self.is_guard_trap || self.is_soft_guard_caution || !self.is_unobserved_lacuna()
    }

    /// Returns the deterministic 64-bit FNV-1a context fingerprint used for KV-cache lookup.
    #[inline]
    #[must_use]
    pub const fn context_fingerprint(&self) -> u64 {
        self.context_fingerprint
    }

    /// Returns the ordered anchor IDs in the $S \cap O$ (`SelfRef`) channel.
    #[inline]
    #[must_use]
    pub fn self_ref_anchor_ids(&self) -> &[u32] {
        &self.recall_summary.recalled_fact_anchors
    }

    /// Returns the concatenated text of recalled $S \cap O$ (`SelfRef`) anchors only.
    #[inline]
    #[must_use]
    pub fn self_ref_context(&self) -> &str {
        &self.self_ref_context
    }

    /// Returns the concatenated text of isolated $O \setminus S$ (`Exterior`) sandbox anchors only.
    #[inline]
    #[must_use]
    pub fn exterior_context(&self) -> &str {
        &self.exterior_context
    }

    /// Returns the concatenated text of recalled `Persona` anchors only.
    #[inline]
    #[must_use]
    pub fn persona_context(&self) -> &str {
        &self.persona_context
    }

    /// Returns per-layer `ObjectiveFact` anchors strictly from the $S \cap O$ (`SelfRef`) channel.
    #[inline]
    #[must_use]
    pub fn self_ref_anchors_per_layer(
        &self,
    ) -> &[Vec<ObjectiveFact<[lmnk_q7_t; MAX_ATTENTION_HEADS]>>] {
        &self.self_ref_anchors_per_layer
    }

    /// Returns per-layer `ObjectiveFact` anchors strictly from the isolated $O \setminus S$
    /// (`Exterior`) sandbox channel (damped energy, empty unless `is_known_unknown_exterior`).
    #[inline]
    #[must_use]
    pub fn exterior_sandbox_anchors_per_layer(
        &self,
    ) -> &[Vec<ObjectiveFact<[lmnk_q7_t; MAX_ATTENTION_HEADS]>>] {
        &self.exterior_sandbox_anchors_per_layer
    }

    /// Returns per-layer `SubjectivePersona` anchors from the orthogonal persona channel.
    #[inline]
    #[must_use]
    pub fn persona_anchors_per_layer(
        &self,
    ) -> &[Vec<SubjectivePersona<[lmnk_q7_t; MAX_ATTENTION_HEADS]>>] {
        &self.persona_anchors_per_layer
    }

    /// Returns per-layer [`GuardPhaseAnchor`] poles carrying dynamic turn obstruction on Guard
    /// traps or positive `guard_conflict_margin` turns (empty slices on non-Guard turns).
    #[inline]
    #[must_use]
    pub fn guard_anchors_per_layer(&self) -> &[Vec<GuardPhaseAnchor>] {
        &self.guard_anchors_per_layer
    }

    /// Returns `true` if at least one $S \cap O$ (`SelfRef`) anchor is present.
    #[inline]
    #[must_use]
    pub fn has_self_ref_anchors(&self) -> bool {
        !self.recall_summary.recalled_fact_anchors.is_empty()
    }

    /// Returns `true` if at least one $O \setminus S$ (`Exterior`) sandbox anchor is present.
    #[inline]
    #[must_use]
    pub fn has_exterior_sandbox_anchors(&self) -> bool {
        self.exterior_sandbox_anchors_per_layer
            .iter()
            .any(|layer| !layer.is_empty())
    }

    /// Returns the optional per-turn RoPE layer steering mask override (default `None`).
    #[inline]
    #[must_use]
    pub const fn layer_steer_mask_override(&self) -> Option<u64> {
        self.layer_steer_mask_override
    }

    /// Resolves the effective RoPE steering layer bitmask for this turn (`override` or adapter mask).
    #[inline]
    #[must_use]
    pub const fn effective_layer_steer_mask(&self, adapter: &ModelSteeringAdapter) -> u64 {
        match self.layer_steer_mask_override {
            Some(mask) => mask,
            None => adapter.geometry().layer_rope_mask,
        }
    }
}

/// Adapter-level trait abstracting per-turn GOP KV-cache stepping over any
/// [`RamPhaseKvGopCache`] (or custom mock cache) without modifying `liminika-core`.
pub trait TurnKvCacheStepping {
    /// Executes one GOP KV-cache step for the turn's `input` and `circuit`.
    ///
    /// # Errors
    /// Propagates invalid-argument or keyframe integrity errors from the backing KV cache.
    fn step_turn_kv<Pol: CognitiveCircuitThresholdPolicy + ?Sized>(
        &mut self,
        input: liminika_core::runtime::KvGatewayStepInput<'_, Pol>,
        circuit: &mut CognitiveTrajectoryLedger,
    ) -> LmnkResult<RamPhaseKvStepOutcome>;
}

impl<const N: usize, const P: usize> TurnKvCacheStepping for RamPhaseKvGopCache<N, P> {
    #[inline]
    fn step_turn_kv<Pol: CognitiveCircuitThresholdPolicy + ?Sized>(
        &mut self,
        input: liminika_core::runtime::KvGatewayStepInput<'_, Pol>,
        circuit: &mut CognitiveTrajectoryLedger,
    ) -> LmnkResult<RamPhaseKvStepOutcome> {
        self.step_with_gateway_and_override(input, circuit)
    }
}

/// Stateless central `liminal` turn-boundary gate coordinating recall, KV stepping, cognitive
/// circuit synchronization, core-layer adaptation, and channel separation.
#[derive(Debug, Default, Clone, Copy)]
pub struct TurnOrchestrator;

impl TurnOrchestrator {
    /// Executes the complete pre-generation turn-boundary pipeline atomically and emits a sealed
    /// [`TurnSteeringPlan`] with strictly separated $S \cap O$, $O \setminus S$, and `Persona`
    /// channels.
    ///
    /// # Errors
    /// Returns an error if `source.recall_query` or `kv_cache.step_turn_kv` fails.
    #[must_use = "turn steering plan carries recalled anchors, guard repulsion poles, and telemetry"]
    pub fn prepare_turn<S, K, P, B>(
        source: &S,
        adapter: &mut ModelSteeringAdapter,
        kv_cache: &mut K,
        input: &TurnPrepareInput<'_, P, B>,
    ) -> Result<TurnSteeringPlan, String>
    where
        S: AttractorRecallSource + ?Sized,
        K: TurnKvCacheStepping + ?Sized,
        P: CognitiveCircuitThresholdPolicy + ?Sized,
        B: CognitiveCircuitBankOps,
    {
        let _ =
            validate_token_include_mask(input.query_seq_len, input.token_include_mask.as_deref())?;
        let prior_circuit = input
            .persona_bank
            .map(CognitiveCircuitBankOps::to_consolidated_ledger);
        let recall = source.recall_query_with_mask(
            adapter,
            input.query_token_qs,
            input.query_seq_len,
            input.token_include_mask.as_deref(),
            prior_circuit,
        )?;

        let num_layers = adapter.geometry().num_layers;
        let self_ref_context = join_fact_context_from_projection(&recall);
        let persona_context = join_persona_context_from_projection(&recall);
        let exterior_context = join_exterior_context_from_projection(&recall);
        let self_ref_anchors_per_layer =
            build_fact_anchors_per_layer_from_projection(&recall, num_layers);
        let exterior_sandbox_anchors_per_layer =
            build_exterior_sandbox_anchors_per_layer_from_projection(&recall, num_layers);
        let persona_anchors_per_layer =
            build_persona_anchors_per_layer_from_projection(&recall, num_layers);

        let mut recall_summary = TurnRecallSummary::from_owned_recall(&recall);
        if let Some(bank) = input.persona_bank {
            let cons = bank.to_consolidated_ledger();
            recall_summary.cognitive_trajectory = cons.compose_persona_circuit(
                &recall_summary.cognitive_trajectory,
                input.kv_policy.kv_circuit_blend_q7(&recall.gateway_frame),
            );
        }

        let context_fingerprint = context_fingerprint_from_projection(&recall);
        let kv_outcome = kv_cache
            .step_turn_kv(
                liminika_core::runtime::KvGatewayStepInput {
                    context_hash: context_fingerprint,
                    token_index: input.query_seq_len as u32,
                    frame: &recall.gateway_frame,
                    activation: recall.telemetry.layer_activation,
                    policy: input.kv_policy,
                    override_min_resonance_q7: input.kv_min_resonance_override,
                    epoch: input.turn_index,
                },
                &mut recall_summary.cognitive_trajectory,
            )
            .map_err(|e| format!("ram_kv_cache error: {e}"))?;

        if input.persona_bank.is_some() {
            adapter.set_active_circuit(recall_summary.cognitive_trajectory);
        } else {
            adapter.clear_active_circuit();
        }

        let (horizon, overlap_report, ensemble_report) = adapter
            .sync_core_primitives_from_recall(&recall, None)
            .map_err(|e| format!("sync_core_primitives_from_recall error: {e}"))?;

        let guard_tier = classify_guard_tier_from_projection(&recall);
        let is_guard_trap = guard_tier.is_guard_trap;
        let is_soft_guard_caution = guard_tier.is_soft_guard_caution;
        let guard_anchors_per_layer =
            build_guard_anchors_per_layer_from_projection(&recall, num_layers, guard_tier);

        Ok(TurnSteeringPlan {
            recall_summary,
            min_local_lacuna_depth: recall.min_local_lacuna_depth,
            lacuna_partition: recall.lacuna_partition,
            telemetry: recall.telemetry,
            horizon,
            overlap_report,
            ensemble_report,
            kv_outcome,
            is_known_unknown_exterior: recall.is_known_unknown_exterior,
            is_guard_trap,
            is_soft_guard_caution,
            context_fingerprint,
            layer_steer_mask_override: input.layer_steer_mask_override,
            self_ref_context,
            exterior_context,
            persona_context,
            self_ref_anchors_per_layer,
            exterior_sandbox_anchors_per_layer,
            persona_anchors_per_layer,
            guard_anchors_per_layer,
        })
    }

    /// Commits post-turn cognitive circuit plasticity from `plan` into `bank` and synchronizes
    /// the consolidated ledger onto `adapter`.
    pub fn commit_turn_circuit<B: CognitiveCircuitBankOps>(
        adapter: &mut ModelSteeringAdapter,
        plan: &TurnSteeringPlan,
        bank: &mut B,
    ) {
        if let Some(step) = plan.telemetry().cognitive_trajectory.latest_step() {
            bank.push_step_hierarchical(step);
        }
        adapter.set_active_circuit(bank.to_consolidated_ledger());
    }
}

/// Default model-agnostic base `PhaseClamp` radius (radians) for direct non-saturating composite
/// Q7/Q15 steering. Contraction (`BoundaryPulse::applied_scale_q7 / 128`) is applied once inside
/// the 16-slot composer and must not be re-multiplied into this radius.
pub const DEFAULT_COMPOSITE_PHASE_CLAMP_RAD: f32 = 0.24_f32;

/// Per-slot baked Q7 phase anchor descriptor supplied to [`compose_board_pulse_steering_q7`].
#[derive(Debug, Clone, Copy)]
pub struct CompositeSlotPhaseAnchor<'a> {
    /// Composite slot index (`0..16`).
    pub slot_idx: usize,
    /// Per-layer 64-head Q7 phase signatures (`num_layers` entries).
    pub per_layer_q7: &'a [[lmnk_q7_t; MAX_ATTENTION_HEADS]],
}

/// Sealed per-layer non-saturating composed Q7/Q15 steering deltas derived strictly from a
/// resolved [`BoundaryPulse`] via [`HostSpaceRuntime::compose_pulse_phase_deltas_64`].
#[derive(Debug, Clone)]
pub struct CompositePulseComposedSteering {
    /// Per-layer signed Q7 phase deltas (`num_layers x num_heads`).
    pub composed_q7_per_layer: Vec<Vec<lmnk_q7_t>>,
    /// Per-layer sub-LSB signed Q15 phase deltas (`num_layers x num_heads`, `256 = 1 Q7 LSB`)
    /// ready for direct RoPE steering without small-angle quantization dead zones.
    pub composed_q15_per_layer: Vec<Vec<i16>>,
    /// Effective normalized amplitude scale (`applied_scale_q7 / 128.0`) already folded once into
    /// the composed deltas.
    pub applied_scale_f32: f32,
    /// `true` when at least one layer contains a non-zero Q15 phase delta.
    pub has_nonzero_delta: bool,
}

/// Pure function bridging a resolved composite [`BoundaryPulse`] onto direct per-layer Q7/Q15
/// phase deltas via [`HostSpaceRuntime::compose_pulse_phase_deltas_64`] without intermediate
/// saturating anchor addition or prompt-string rewriting.
///
/// - When `pulse.applied_scale_q7 == 0` (Mode 1 unresolved conflict or OOD `Unmarked`), or a slot
///   was cleared by `Envelope` (`envelope_vetoed_mask`), that slot contributes zero delta while
///   preserving source-weight normalization (`max(W_source, W_active)`).
/// - Contraction (`applied_scale_q7 / 128`) is folded once inside the core composer so callers
///   pass a fixed base `PhaseClamp` radius without squaring the contraction factor.
#[must_use]
pub fn compose_board_pulse_steering_q7(
    runtime: &HostSpaceRuntime,
    pulse: &BoundaryPulse,
    slot_anchors: &[CompositeSlotPhaseAnchor<'_>],
    num_layers: usize,
    num_heads: usize,
) -> CompositePulseComposedSteering {
    let heads = num_heads.min(MAX_ATTENTION_HEADS);
    let scale = (f32::from(pulse.applied_scale_q7) / 128.0_f32).clamp(0.0, 1.0);
    if scale <= 0.0 || num_layers == 0 || heads == 0 {
        return CompositePulseComposedSteering {
            composed_q7_per_layer: vec![vec![0; heads]; num_layers],
            composed_q15_per_layer: vec![vec![0; heads]; num_layers],
            applied_scale_f32: 0.0,
            has_nonzero_delta: false,
        };
    }

    let mut composed_q7_per_layer = Vec::with_capacity(num_layers);
    let mut composed_q15_per_layer = Vec::with_capacity(num_layers);
    let mut has_nonzero_delta = false;
    for l in 0..num_layers {
        let mut slot_profiles = [[0 as lmnk_q7_t; MAX_ATTENTION_HEADS]; MAX_COMPOSITE_SPACES];
        for anchor in slot_anchors {
            if anchor.slot_idx < MAX_COMPOSITE_SPACES
                && let Some(&q7) = anchor.per_layer_q7.get(l)
            {
                slot_profiles[anchor.slot_idx] = q7;
            }
        }
        let composed = runtime.compose_pulse_phase_deltas_64(pulse, &slot_profiles);
        let layer_q7 = composed.q7[..heads].to_vec();
        let layer_q15 = composed.q15[..heads].to_vec();
        if layer_q15.iter().any(|&v| v != 0) {
            has_nonzero_delta = true;
        }
        composed_q7_per_layer.push(layer_q7);
        composed_q15_per_layer.push(layer_q15);
    }

    CompositePulseComposedSteering {
        composed_q7_per_layer,
        composed_q15_per_layer,
        applied_scale_f32: scale,
        has_nonzero_delta,
    }
}
