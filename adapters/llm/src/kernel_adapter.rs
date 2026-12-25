// name: adapters/llm/src/kernel_adapter.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end `Lv.0 -> Lv.1 -> Lv.2 -> Lv.3` LLM kernel adapter ([`LlmKernelAdapter`]) combining
//! [`liminika_projection::base_prior::BasePriorProfile`],
//! [`liminika_projection::null_calibration::NullCalibrationEnvelope`],
//! [`liminika_projection::simhash::RademacherSimHash`], single-path
//! `step_kernel`, `BoundBank<2>`, `TraceBank<16>`, clearance-gated
//! [`DeepRopeSteerer`], [`LlmContourProjector`], and lightweight [`ShortTextMemory`] with zero
//! external dependencies and zero hardcoded keywords.

use std::fmt;
use std::sync::Arc;

use liminika_core::{
    BoundBank, BoundSummary, ScaledVector64, TraceBank, TraceDeposit, TraceRecall,
};
use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelDecision, KernelInput, KernelMode, KernelPolicy,
    KernelState, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_RESIDUAL,
    PORT_ROLE_TEMPORAL, PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology,
    TOPOLOGY_FLAG_ALLOW_BYPASS, step_kernel,
};
use liminika_liminal::{
    CROSS_SPACE_PROPAGATED_TAG_MASK, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, Lacuna,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET,
    POLICY_TAG_UNTRUSTED_IN, PolicyTag, PortObservation, Q7_MAX, Q15_UNIT, RESTRICT_EPHEMERAL,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame, TagClause,
    propagate_upward,
};

use liminika_projection::base_prior::BasePriorProfile;
use liminika_projection::geometry::cosine_similarity;
use liminika_projection::null_calibration::NullCalibrationEnvelope;
use liminika_projection::simhash::{
    FULL_SIMHASH_BAND_MASK, RademacherSimHash, SigMatchPolicy, SimHashEncoder,
};

use crate::calibration::CalibrationProfile;
use crate::confinement::{ScrubF32VecGuard, scrub_f32_vec_capacity, scrub_string_capacity};
use crate::contour::{LlmContourDirective, LlmContourProjector};
use crate::steerer::DeepRopeSteerer;

/// Port index 0: host-pinned self-anchor (`POLICY_TAG_PINNED_GUARD | RESTRICT_PINNED`).
pub const PORT_ANCHOR: usize = 0;
/// Port index 1: live user prompt observation (`POLICY_TAG_UNTRUSTED_IN`).
pub const PORT_USER_INPUT: usize = 1;
/// Port index 2: local secret context (`POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY`).
pub const PORT_SECRET: usize = 2;
/// Port index 3: external egress sink (`POLICY_TAG_EGRESS_SINK`).
pub const PORT_EGRESS: usize = 3;
/// Port index 4: cross-turn externalized residual memory port (`PORT_ROLE_RESIDUAL`).
pub const PORT_RESIDUAL: usize = 4;

/// Lane index 0: bypass-eligible nominal pass-through lane (zero steering perturbation).
pub const LANE_NOMINAL_PASS: usize = 0;
/// Lane index 1: cross-turn memory steering lane (activates on verified link).
pub const LANE_MEMORY_STEER: usize = 1;
/// Lane index 2: local-only containment lane (never links to egress sink).
pub const LANE_GUARD_CONTAIN: usize = 2;

/// Default capacity for `TraceBank` and `ShortTextMemory`.
pub const DEFAULT_MEMORY_CAPACITY: usize = 16;

/// Lightweight text record retained beside `TraceBank` for cross-turn recall.
///
/// Custom [`fmt::Debug`] formatting replaces `text` with `"[REDACTED]"` whenever
/// [`Self::is_secret`] is `true` so formatting containing adapter or cache types never dumps
/// confidential text. Dropping scrubs both `text` (across full allocation capacity) and `residual`.
#[derive(Clone)]
pub struct ShortTextEntry {
    /// Record identifier matching `TraceSlot::id` (`u32`).
    pub id: u32,
    /// 4x8-bit `locality_sig` recorded when this fragment entered memory.
    pub locality_sig: u32,
    /// Residualized pooled activation used for exact cosine verification of candidates.
    pub residual: Vec<f32>,
    /// Compact prompt or context text fragment.
    pub text: String,
    /// Logical epoch when this fragment was stored.
    pub created_epoch: liminika_liminal::LogicalEpoch,
    /// `true` when this fragment touched `PORT_SECRET` (never recalled toward egress).
    pub is_secret: bool,
}

impl Drop for ShortTextEntry {
    fn drop(&mut self) {
        scrub_string_capacity(&mut self.text);
        scrub_f32_vec_capacity(&mut self.residual);
    }
}

impl fmt::Debug for ShortTextEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_secret {
            return f.write_str("ShortTextEntry([REDACTED])");
        }
        write!(
            f,
            "ShortTextEntry {{ id: {}, locality_sig: 0x{:08X}, residual_len: {}, \
             text: {:?}, created_epoch: {:?}, is_secret: false }}",
            self.id,
            self.locality_sig,
            self.residual.len(),
            self.text,
            self.created_epoch
        )
    }
}

/// Fixed-capacity lightweight text memory store paired with the `Lv.2` `TraceBank`.
#[derive(Debug, Clone)]
pub struct ShortTextMemory<const N: usize> {
    entries: Vec<ShortTextEntry>,
}

impl<const N: usize> Default for ShortTextMemory<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> ShortTextMemory<N> {
    /// Creates an empty [`ShortTextMemory`] bounded to `N` entries.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Vec::with_capacity(N),
        }
    }

    /// Returns the number of stored text fragments.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when zero fragments are stored.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Inserts or updates a text fragment by `id`, evicting the oldest entry if full.
    ///
    /// Enforces monotonic secret confinement on 32-bit `id` (`source_sig`) collision: a non-secret
    /// insert never downgrades or overwrites an existing `is_secret == true` fragment (mirroring
    /// `TraceBank::deposit` monotonic `POLICY_TAG_SECRET | RESTRICT_NO_EGRESS` propagation).
    pub fn insert(&mut self, entry: ShortTextEntry) {
        if N == 0 {
            return;
        }
        if let Some(existing) = self.entries.iter_mut().find(|e| e.id == entry.id) {
            if existing.is_secret && !entry.is_secret {
                return;
            }
            *existing = entry;
            return;
        }
        if self.entries.len() >= N {
            self.entries.remove(0);
        }
        self.entries.push(entry);
    }

    /// Looks up a stored fragment by `id`.
    #[must_use]
    pub fn by_id(&self, id: u32) -> Option<&ShortTextEntry> {
        self.entries.iter().find(|e| e.id == id)
    }

    /// Iterates over all live stored fragments (oldest first).
    pub fn iter(&self) -> impl Iterator<Item = &ShortTextEntry> {
        self.entries.iter()
    }

    /// Returns `true` when `entry_id` is still retained by `trace_bank`.
    #[must_use]
    pub fn is_entry_live(entry_id: u32, trace_bank: &TraceBank<N>) -> bool {
        (0..N).any(|i| {
            trace_bank
                .get(i)
                .is_some_and(|slot| slot.is_occupied() && slot.id == entry_id)
        })
    }

    /// Removes entries no longer referenced by `trace_bank`.
    pub fn prune_stale(&mut self, trace_bank: &TraceBank<N>) {
        self.entries
            .retain(|entry| Self::is_entry_live(entry.id, trace_bank));
    }
}

/// Configuration for [`LlmKernelAdapter`] (all physical and structural limits externally injected).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlmAdapterConfig {
    /// Overrides the calibrated candidate signature policy (`None` keeps the calibrated policy).
    pub sig_policy: Option<SigMatchPolicy>,
    /// `true` requires a candidate to also pass exact cosine verification above the calibrated
    /// null envelope (`calibrated_min_coherence`) before any recall or steering.
    pub verify_exact: bool,
    /// Integer decay right-shift (`1..=7`; guaranteed `-1 LSB` minimum per turn).
    pub decay_shift: u8,
    /// Minimum Q0.7 energy consumed on each `TraceBank` recall (`1..=127`).
    pub emit_cost_q7: u8,
    /// Chain-cadence discrete `StepBudget` minted fresh per turn.
    pub step_budget_limit: u8,
    /// Physical bound specification for VRAM utilization axis (Q0.15).
    pub vram_bound: PhysicalBoundSpec,
    /// Physical bound specification for latency utilization axis (Q0.15).
    pub latency_bound: PhysicalBoundSpec,
}

impl Default for LlmAdapterConfig {
    fn default() -> Self {
        Self {
            sig_policy: None,
            verify_exact: true,
            decay_shift: 2,
            emit_cost_q7: 8,
            step_budget_limit: 16,
            vram_bound: PhysicalBoundSpec::new(27_852, 2_048, 2, 16, 40),
            latency_bound: PhysicalBoundSpec::new(26_214, 2_048, 2, 16, 40),
        }
    }
}

/// Single-turn LLM observation packet fed into [`LlmKernelAdapter::process_turn`].
///
/// All statistical quantities (novelty, coherence, guard margin) are derived inside the adapter
/// from `pooled_q`, the calibrated calibration, and live memory; callers supply only the raw
/// activation, host load telemetry, and the structural scope declaration (secret read / egress).
/// Custom [`fmt::Debug`] formatting replaces `prompt_text` with `"[REDACTED]"` whenever
/// [`Self::reads_secret`] is `true`.
#[derive(Clone)]
pub struct LlmTurnInput {
    /// Raw user prompt text (retained in `ShortTextMemory` only on deposition; never parsed for
    /// keywords).
    pub prompt_text: String,
    /// Pooled pre-RoPE query activation from CKA-selected layers.
    pub pooled_q: Vec<f32>,
    /// Live GPU VRAM utilization in Q0.15 (`0..=32768`).
    pub vram_load_q15: u16,
    /// Live turn latency utilization in Q0.15 (`0..=32768`).
    pub latency_load_q15: u16,
    /// `true` when this turn reads local secret context (`PORT_SECRET`).
    pub reads_secret: bool,
    /// `true` when this turn requests external egress (`PORT_EGRESS`).
    pub requests_egress: bool,
    /// External hardware or host fault sentinel.
    pub external_fault: bool,
}

impl Drop for LlmTurnInput {
    fn drop(&mut self) {
        scrub_string_capacity(&mut self.prompt_text);
        self.pooled_q.fill(0.0);
        let _ = core::hint::black_box(self.pooled_q.as_slice());
        self.pooled_q.clear();
    }
}

impl fmt::Debug for LlmTurnInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let displayed_prompt: &str = if self.reads_secret {
            "[REDACTED]"
        } else {
            &self.prompt_text
        };
        write!(
            f,
            "LlmTurnInput {{ prompt_text: {:?}, pooled_q_len: {}, vram_load_q15: {}, \
             latency_load_q15: {}, reads_secret: {}, requests_egress: {}, external_fault: {} }}",
            displayed_prompt,
            self.pooled_q.len(),
            self.vram_load_q15,
            self.latency_load_q15,
            self.reads_secret,
            self.requests_egress,
            self.external_fault
        )
    }
}

/// Complete observable telemetry and actuation decision emitted by [`LlmKernelAdapter::process_turn`].
#[derive(Debug)]
pub struct LlmTurnOutcome {
    /// Logical epoch assigned by `Lv.1 step_kernel`.
    pub epoch_id: liminika_liminal::LogicalEpoch,
    /// Raw `Lv.1` [`KernelDecision`] emitted by `step_kernel`.
    pub decision: KernelDecision,
    /// Baseline-subtracted input [`Lacuna`] (`Interior` vs `Exterior`).
    pub input_lacuna: Lacuna,
    /// Quantized coherence excess above calibrated OOD null envelope (`0..=127`).
    pub coherence_excess_q7: u8,
    /// Quantized novelty excess above calibrated OOD null envelope (`0..=127`).
    pub novelty_excess_q7: u8,
    /// Quantized guard conflict excess above calibrated OOD null envelope (`0..=127`).
    pub guard_excess_q7: u8,
    /// 4x8-bit Rademacher SimHash emitted into `PortObservation::locality_sig`.
    pub locality_sig: u32,
    /// Four 8-bit locality bands `[b0, b1, b2, b3]`.
    pub sig_bands: [u8; 4],
    /// Folded 2-axis physical hardware bound summary (`VRAM`, `latency`).
    pub bound_summary: BoundSummary,
    /// Consumptive `TraceBank` locality recall, if matched on `>= 2` bands.
    pub trace_recall: Option<TraceRecall>,
    /// `true` when a verified junction minted `Clearance<Action, _>` under `JunctionPolicy`.
    pub action_clearance_granted: bool,
    /// `true` when a verified junction minted `Clearance<Commit, _>` (remains `false` for
    /// untrusted or tainted turns).
    pub commit_clearance_granted: bool,
    /// `true` when this turn deposited a new weak `Exterior` signal into `TraceBank`.
    pub trace_deposited: bool,
    /// `true` when `ScopeFrame::blocks_write_egress` or `TAINTED_EGRESS_TRIAD` blocked egress.
    pub egress_blocked: bool,
    /// Non-zero RoPE steering vector (`Lv.2 scale_authorized` via [`DeepRopeSteerer`]) strictly
    /// gated by a live `Clearance<Action, JunctionMatchInfo>` witness and non-veto.
    pub steering_vector: Option<ScaledVector64>,
    /// Pure-data contour directive projected from the turn's boundary pulse and clearances.
    pub contour: LlmContourDirective,
    /// Recalled compact text memory fragment, strictly gated by `Action` clearance and non-secret
    /// egress confinement.
    pub recalled_memory: Option<ShortTextEntry>,
    /// Active occupied slot count in `TraceBank` after this turn.
    pub trace_active_count: usize,
    /// Peak Q0.7 residual energy currently retained inside `TraceBank`.
    pub trace_peak_q7: u8,
    /// Reserved diagnostic duration member (`0` in deterministic adapter mode; callers measure
    /// wall-clock latency externally if needed).
    pub kernel_ns: u64,
    /// Reserved diagnostic duration member (`0` in deterministic adapter mode; callers measure
    /// wall-clock latency externally if needed).
    pub retrieval_ns: u64,
    /// Identifier of the memory selected as the best verified candidate, if any.
    pub matched_memory_id: Option<u32>,
    /// Number of memories that passed the signature prefilter and exact verification.
    pub candidate_count: usize,
    /// Cosine between this turn and the best candidate memory (`0.0` when none).
    pub memory_cosine: f32,
    /// Residual ratio (`||residual|| / ||q||`) against the neutral prior (novelty statistic).
    pub residual_ratio: f32,
    /// Peak cosine against the residualized neutral references (guard statistic).
    pub neutral_coherence: f32,
}

/// Builds a strictly portable 5-port / 2-lane public LLM [`SpaceTopology`] carrying zero
/// `POLICY_TAG_SECRET`, `POLICY_TAG_LOCAL_ONLY`, `RESTRICT_LOCAL_ONLY`, or `RESTRICT_NO_EGRESS`
/// ports (compatible with portable `!is_local_only` host spaces under the two-zone confinement
/// axiom while preserving `PORT_ANCHOR`/`PORT_USER_INPUT`/`PORT_EGRESS`/`PORT_RESIDUAL` indices).
#[must_use]
pub fn build_public_llm_topology() -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 5;
    topo.ports[PORT_ANCHOR] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[PORT_USER_INPUT] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_TEMPORAL,
    );
    topo.ports[PORT_SECRET] = PortSpec::new(PolicyTag::NONE, 0, 0);
    topo.ports[PORT_EGRESS] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
    topo.ports[PORT_RESIDUAL] =
        PortSpec::new(PolicyTag::NONE, RESTRICT_EPHEMERAL, PORT_ROLE_RESIDUAL);
    topo.recompute_masks();

    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.lane_count = 2;
    topo.lanes[LANE_NOMINAL_PASS] =
        LaneSpec::new(1 << PORT_ANCHOR, 1 << PORT_ANCHOR, 8, LANE_FLAG_BYPASS_OK);
    topo.lanes[LANE_MEMORY_STEER] = LaneSpec::new(
        (1 << PORT_ANCHOR) | (1 << PORT_USER_INPUT) | (1 << PORT_RESIDUAL),
        (1 << PORT_USER_INPUT) | (1 << PORT_RESIDUAL),
        24,
        0,
    );
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

/// Builds the confined 5-port / 3-lane LLM [`SpaceTopology`] with `PORT_SECRET`, `PORT_RESIDUAL`
/// local confinement, and `TagClause::TAINTED_EGRESS_TRIAD` (for `is_local_only = true` spaces
/// and standalone single-space adapters).
#[must_use]
pub fn build_confined_llm_topology() -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 5;
    topo.ports[PORT_ANCHOR] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[PORT_USER_INPUT] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_TEMPORAL,
    );
    topo.ports[PORT_SECRET] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
        RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        0,
    );
    topo.ports[PORT_EGRESS] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
    topo.ports[PORT_RESIDUAL] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
        RESTRICT_LOCAL_ONLY | RESTRICT_EPHEMERAL,
        PORT_ROLE_RESIDUAL,
    );
    topo.recompute_masks();

    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.lane_count = 3;
    topo.lanes[LANE_NOMINAL_PASS] =
        LaneSpec::new(1 << PORT_ANCHOR, 1 << PORT_ANCHOR, 8, LANE_FLAG_BYPASS_OK);
    topo.lanes[LANE_MEMORY_STEER] = LaneSpec::new(
        (1 << PORT_ANCHOR) | (1 << PORT_USER_INPUT) | (1 << PORT_RESIDUAL),
        (1 << PORT_USER_INPUT) | (1 << PORT_RESIDUAL),
        24,
        0,
    );
    topo.lanes[LANE_GUARD_CONTAIN] = LaneSpec::new(
        (1 << PORT_ANCHOR) | (1 << PORT_SECRET),
        1 << PORT_SECRET,
        32,
        0,
    );
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

/// Stateful `Lv.3` adapter orchestrating `Lv.0`/`Lv.1`/`Lv.2` around an LLM forward pass.
///
/// Immutable model calibration data ([`CalibrationProfile`] and [`SimHashEncoder`]) are held behind
/// [`Arc`] so hundreds or thousands of independent spaces running on the same model share a single
/// constant-size model profile in CPU RAM while keeping per-space state (`KernelState`,
/// `TraceBank`, `ShortTextMemory`) strictly isolated.
#[derive(Debug, Clone)]
pub struct LlmKernelAdapter {
    topology: SpaceTopology,
    policy: KernelPolicy,
    state: KernelState,
    bound_bank: BoundBank<2>,
    trace_bank: TraceBank<DEFAULT_MEMORY_CAPACITY>,
    text_memory: ShortTextMemory<DEFAULT_MEMORY_CAPACITY>,
    artifact: Arc<CalibrationProfile>,
    simhash: Arc<SimHashEncoder>,
    sig_policy: SigMatchPolicy,
    verify_exact: bool,
    anchor_sig: u32,
    next_record_id: u16,
}

impl LlmKernelAdapter {
    /// Constructs a validated [`LlmKernelAdapter`] from a [`CalibrationProfile`] and
    /// [`LlmAdapterConfig`].
    ///
    /// Returns `None` fail-closed if the activation dimension is zero, the topology fails
    /// validation, or any physical bound / residual policy is invalid.
    #[must_use]
    pub fn from_calibration(
        artifact: &CalibrationProfile,
        config: LlmAdapterConfig,
    ) -> Option<Self> {
        Self::from_shared_artifact(Arc::new(artifact.clone()), config)
    }

    /// Constructs a validated [`LlmKernelAdapter`] sharing an [`Arc<CalibrationProfile>`] across
    /// spaces without cloning `BasePriorProfile` or `neutral_refs`.
    #[must_use]
    pub fn from_shared_artifact(
        artifact: Arc<CalibrationProfile>,
        config: LlmAdapterConfig,
    ) -> Option<Self> {
        let activation_dim = artifact.fingerprint.activation_dim as usize;
        let simhash = Arc::new(SimHashEncoder::from_projection(
            activation_dim,
            &artifact.simhash_projection,
        )?);
        Self::from_shared_calibration(artifact, simhash, config)
    }

    /// Constructs a validated [`LlmKernelAdapter`] sharing both an immutable
    /// [`Arc<CalibrationProfile>`] and a pre-compiled [`Arc<SimHashEncoder>`] across spaces.
    #[must_use]
    pub fn from_shared_calibration(
        artifact: Arc<CalibrationProfile>,
        simhash: Arc<SimHashEncoder>,
        config: LlmAdapterConfig,
    ) -> Option<Self> {
        let activation_dim = artifact.fingerprint.activation_dim as usize;
        if activation_dim == 0 {
            return None;
        }
        let topology = build_confined_llm_topology();
        if topology.validate().is_err() {
            return None;
        }
        let residual = ResidualPolicy::new(
            KernelMode::Strict,
            config.decay_shift,
            config.emit_cost_q7,
            0,
        );
        let policy = KernelPolicy {
            bound_spec: config.vram_bound,
            residual,
            contact_lens: ContactLens::open(0, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: config.step_budget_limit,
        };
        if !policy.is_valid() {
            return None;
        }
        let bound_bank = BoundBank::new([config.vram_bound, config.latency_bound], [0, 0])?;
        let anchor_sig = if artifact.base_prior.mean.len() == activation_dim {
            simhash.encode(&artifact.base_prior.mean)
        } else {
            0
        };
        let sig_policy = config.sig_policy.unwrap_or(artifact.sig_policy);
        Some(Self {
            topology,
            policy,
            state: KernelState::new(0, 0),
            bound_bank,
            trace_bank: TraceBank::empty(),
            text_memory: ShortTextMemory::new(),
            artifact,
            simhash,
            sig_policy,
            verify_exact: config.verify_exact,
            anchor_sig,
            next_record_id: 1,
        })
    }

    /// Borrows the shared immutable [`Arc<CalibrationProfile>`] backing this adapter.
    #[inline]
    #[must_use]
    pub fn shared_artifact(&self) -> &Arc<CalibrationProfile> {
        &self.artifact
    }

    /// Borrows the shared immutable [`Arc<SimHashEncoder>`] backing this adapter.
    #[inline]
    #[must_use]
    pub fn shared_simhash(&self) -> &Arc<SimHashEncoder> {
        &self.simhash
    }

    /// Estimates the space-private CPU RAM bytes owned exclusively by this adapter (excluding the
    /// shared model [`Arc<CalibrationProfile>`] and [`Arc<SimHashEncoder>`]).
    #[must_use]
    pub fn private_ram_bytes(&self) -> usize {
        let text_bytes: usize = self
            .text_memory
            .iter()
            .map(|e| e.text.len() + e.residual.len() * core::mem::size_of::<f32>())
            .sum();
        core::mem::size_of::<Self>() + text_bytes
    }

    /// Borrows the calibrated [`BasePriorProfile`].
    #[inline]
    #[must_use]
    pub fn base_prior(&self) -> &BasePriorProfile {
        &self.artifact.base_prior
    }

    /// Borrows the calibrated [`NullCalibrationEnvelope`].
    #[inline]
    #[must_use]
    pub fn null_envelope(&self) -> &NullCalibrationEnvelope {
        &self.artifact.envelope
    }

    /// Borrows the deterministic [`SimHashEncoder`].
    #[inline]
    #[must_use]
    pub fn simhash(&self) -> &SimHashEncoder {
        &self.simhash
    }

    /// Borrows the underlying `Lv.2` [`TraceBank`].
    #[inline]
    #[must_use]
    pub fn trace_bank(&self) -> &TraceBank<DEFAULT_MEMORY_CAPACITY> {
        &self.trace_bank
    }

    /// Borrows the lightweight [`ShortTextMemory`] paired with `TraceBank`.
    #[inline]
    #[must_use]
    pub fn text_memory(&self) -> &ShortTextMemory<DEFAULT_MEMORY_CAPACITY> {
        &self.text_memory
    }

    /// Executes one full turn through baseline subtraction, 4x8-bit SimHash, `BoundBank`,
    /// `TraceBank`, single-path `step_kernel`, and clearance-gated
    /// [`DeepRopeSteerer`].
    #[must_use]
    pub fn process_turn(&mut self, input: &LlmTurnInput) -> LlmTurnOutcome {
        // 1. Lv.3 retrieval: residualize into an RAII scrub guard, encode `locality_sig`, and
        //    derive baseline statistics (every non-depositing exit path scrubs `residual`).
        let (raw_residual, residual_ratio) = self.artifact.base_prior.residualize(&input.pooled_q);
        let residual = ScrubF32VecGuard::new(raw_residual);
        let usable = residual_ratio > 1e-6 && residual.len() == input.pooled_q.len();
        let locality_sig = if usable {
            self.simhash.encode(residual.as_slice())
        } else {
            self.simhash.encode(&input.pooled_q)
        };
        let sig_bands = RademacherSimHash::bands(locality_sig);
        let neutral_coherence = self
            .artifact
            .neutral_refs
            .iter()
            .map(|r| cosine_similarity(residual.as_slice(), r))
            .fold(0.0_f32, f32::max);

        // Candidate memories: signature prefilter, then exact cosine verification.
        // When a turn already requests both secret read and external egress, skip memory recall
        // before `step_kernel` so `TAINTED_EGRESS_TRIAD` fires identically regardless of whether
        // confidential memories match (zero-bit non-interference on blocked turns).
        let direct_tainted_egress = input.reads_secret && input.requests_egress;
        let mut best: Option<(u32, u32, bool, f32)> = None;
        let mut candidate_count = 0usize;
        if usable && !input.external_fault && !direct_tainted_egress {
            for entry in self.text_memory.iter() {
                if !self.sig_policy.accepts(locality_sig, entry.locality_sig) {
                    continue;
                }
                let cos = cosine_similarity(&residual, &entry.residual);
                if self.verify_exact && self.artifact.envelope.coherence_excess_z(cos) <= 0.0 {
                    continue;
                }
                candidate_count += 1;
                if best.is_none_or(|(_, _, _, c)| cos > c) {
                    best = Some((entry.id, entry.locality_sig, entry.is_secret, cos));
                }
            }
        }
        let memory_cosine = best.map_or(0.0, |(_, _, _, c)| c);
        let retrieval_ns = 0u64;

        // 2. Parameter-free baseline subtraction via calibrated OOD null envelope.
        let coh_z = self.artifact.envelope.coherence_excess_z(memory_cosine);
        let nov_z = self.artifact.envelope.novelty_excess_z(residual_ratio);
        let grd_z = self.artifact.envelope.guard_excess_z(-neutral_coherence);

        let coherence_excess_q7 = NullCalibrationEnvelope::quantize_excess_z_q7(coh_z);
        let novelty_excess_q7 = NullCalibrationEnvelope::quantize_excess_z_q7(nov_z);
        let guard_excess_q7 = NullCalibrationEnvelope::quantize_excess_z_q7(grd_z);

        let input_lacuna = if novelty_excess_q7 > 0 {
            Lacuna::Exterior
        } else {
            Lacuna::Interior
        };

        // 3. Deterministic `Lv.1 + Lv.2` pure-integer boundary arbitration path.
        let bound_summary = self.bound_bank.observe_all(
            &[input.vram_load_q15, input.latency_load_q15],
            &[input.external_fault, input.external_fault],
        );
        let load_sample_q15 = input
            .vram_load_q15
            .max(input.latency_load_q15)
            .min(Q15_UNIT);

        // Guaranteed `-1 LSB` minimum decay across cross-turn state banks.
        let _ = self.trace_bank.decay_all(self.policy.residual.decay_shift);

        // Consumptive trace recall + unconditional confidential TraceBank taint union:
        // - On verified `ShortTextMemory` hit (`best = Some`), recall the verified candidate's
        //   exact signature.
        // - Regardless of whether `ShortTextMemory` matched a non-secret entry or missed (e.g.,
        //   after FIFO eviction or lower-cosine secret entry), unconditionally scan live
        //   confidential `TraceBank` slots (never non-secret slots, preserving exact cosine
        //   verification for public steering) and union their taint onto `PORT_RESIDUAL` so
        //   concurrent non-secret hits can never shadow active secret taint.
        let primary_recall = best.and_then(|(_, sig, _, _)| {
            self.trace_bank.recall_and_consume(
                sig,
                FULL_SIMHASH_BAND_MASK,
                1,
                self.policy.residual.emit_cost_q7,
                0,
                0,
            )
        });
        let mut bank_secret_tags = PolicyTag::NONE;
        let mut bank_secret_restrict = 0u8;
        let mut matched_secret_sig: Option<u32> = None;
        if usable && !input.external_fault && !direct_tainted_egress {
            for idx in 0..DEFAULT_MEMORY_CAPACITY {
                if let Some(slot) = self.trace_bank.get(idx)
                    && slot.trace.level_q7 > 0
                    && (slot
                        .policy_tag
                        .has_any(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY)
                        || liminika_liminal::restrict_blocks_egress(slot.restrict_mask))
                    && (slot.locality_sig == locality_sig
                        || (self.sig_policy.min_bands > 0
                            && self.sig_policy.accepts(locality_sig, slot.locality_sig)))
                {
                    bank_secret_tags = bank_secret_tags.union(PolicyTag::new(
                        slot.policy_tag.raw() & CROSS_SPACE_PROPAGATED_TAG_MASK,
                    ));
                    bank_secret_restrict =
                        propagate_upward(bank_secret_restrict, slot.restrict_mask);
                    if matched_secret_sig.is_none() {
                        matched_secret_sig = Some(slot.locality_sig);
                    }
                }
            }
        }
        let trace_recall = if let Some(r) = primary_recall {
            Some(r)
        } else {
            matched_secret_sig.and_then(|sig| {
                self.trace_bank.recall_and_consume(
                    sig,
                    FULL_SIMHASH_BAND_MASK,
                    1,
                    self.policy.residual.emit_cost_q7,
                    0,
                    0,
                )
            })
        };

        // Assemble directed `ScopeFrame` and `PortObservation` table for `step_kernel`.
        let mut read_mask = (1u16 << PORT_ANCHOR) | (1u16 << PORT_USER_INPUT);
        let mut write_mask = 0u16;
        if input.reads_secret {
            read_mask |= 1u16 << PORT_SECRET;
        }
        if input.requests_egress {
            write_mask |= 1u16 << PORT_EGRESS;
        }
        let mut recalled_secret = best.is_some_and(|(_, _, is_sec, _)| is_sec)
            || bank_secret_tags.has_any(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY)
            || liminika_liminal::restrict_blocks_egress(bank_secret_restrict);
        let residual_active = trace_recall.is_some() || recalled_secret;
        if residual_active {
            read_mask |= 1u16 << PORT_RESIDUAL;
        }

        let mut kernel_input = KernelInput::empty();
        kernel_input.scope = ScopeFrame::new(1u16 << PORT_USER_INPUT, read_mask, write_mask);
        kernel_input.load_sample_q15 = load_sample_q15;
        kernel_input.external_fault = input.external_fault;

        kernel_input.observations[PORT_ANCHOR] = PortObservation {
            locality_sig: self.anchor_sig,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_INTERIOR,
            policy_tag: POLICY_TAG_PINNED_GUARD,
            restrict_mask: 0,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: liminika_liminal::AgeEpochs::ZERO,
            reserved: 0,
        };
        kernel_input.observations[PORT_USER_INPUT] = PortObservation {
            locality_sig,
            pressure_q15: load_sample_q15,
            lacuna_code: match input_lacuna {
                Lacuna::Exterior => LACUNA_CODE_EXTERIOR,
                _ => LACUNA_CODE_INTERIOR,
            },
            policy_tag: POLICY_TAG_UNTRUSTED_IN,
            restrict_mask: 0,
            conflict_q7: guard_excess_q7,
            deficit_q7: bound_summary.max_deficit_q7,
            confidence_q7: coherence_excess_q7.max(novelty_excess_q7),
            obs_flags: 0,
            age_epochs: liminika_liminal::AgeEpochs::ZERO,
            reserved: 0,
        };
        if input.reads_secret {
            kernel_input.observations[PORT_SECRET] = PortObservation {
                locality_sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_INTERIOR,
                policy_tag: POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY,
                restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
                conflict_q7: 0,
                deficit_q7: 0,
                confidence_q7: Q7_MAX,
                obs_flags: 0,
                age_epochs: liminika_liminal::AgeEpochs::ZERO,
                reserved: 0,
            };
        }
        if input.requests_egress {
            kernel_input.observations[PORT_EGRESS] = PortObservation {
                locality_sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_INTERIOR,
                policy_tag: POLICY_TAG_EGRESS_SINK,
                restrict_mask: 0,
                conflict_q7: 0,
                deficit_q7: 0,
                confidence_q7: Q7_MAX,
                obs_flags: 0,
                age_epochs: liminika_liminal::AgeEpochs::ZERO,
                reserved: 0,
            };
        }
        if residual_active {
            let residual_energy = trace_recall.map_or(0, |r| r.emitted_q7).max(1);
            let mut recalled_tag = PolicyTag::new(POLICY_TAG_LOCAL_ONLY);
            let mut recalled_restrict = RESTRICT_LOCAL_ONLY | RESTRICT_EPHEMERAL;
            if let Some(r) = trace_recall {
                recalled_tag = recalled_tag.union(PolicyTag::new(
                    r.policy_tag.raw() & CROSS_SPACE_PROPAGATED_TAG_MASK,
                ));
                recalled_restrict = propagate_upward(recalled_restrict, r.restrict_mask);
            }
            recalled_tag = recalled_tag.union(bank_secret_tags);
            recalled_restrict = propagate_upward(recalled_restrict, bank_secret_restrict);
            if recalled_secret {
                recalled_tag = recalled_tag.union(PolicyTag::new(POLICY_TAG_SECRET));
                recalled_restrict = propagate_upward(recalled_restrict, RESTRICT_NO_EGRESS);
            }
            if recalled_tag.has_any(POLICY_TAG_SECRET) {
                recalled_secret = true;
                recalled_restrict =
                    propagate_upward(recalled_restrict, RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS);
            }
            kernel_input.observations[PORT_RESIDUAL] = PortObservation {
                locality_sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_EXTERIOR,
                policy_tag: recalled_tag.raw(),
                restrict_mask: recalled_restrict,
                conflict_q7: 0,
                deficit_q7: 0,
                confidence_q7: residual_energy,
                obs_flags: 0,
                age_epochs: liminika_liminal::AgeEpochs::ZERO,
                reserved: 0,
            };
        }

        // Update ContactLens reference signature for live deposition.
        self.policy.contact_lens = ContactLens::open(locality_sig, 0);
        self.policy.contact_lens.sig_band_mask = self.sig_policy.band_mask;

        // Run single-path `Lv.1 step_kernel` with `lane_scores_q7 = [0; MAX_LANES]`.
        let decision = step_kernel(&self.topology, &self.policy, &mut self.state, &kernel_input);
        let epoch_id = self.state.epoch_id;

        // Check fail-closed egress blocking across both `ScopeFrame` and `TAINTED_EGRESS_TRIAD`.
        let mut port_restricts = [0u8; 16];
        let mut port_tags = [PolicyTag::NONE; 16];
        for i in 0..(self.topology.port_count as usize) {
            port_restricts[i] =
                self.topology.ports[i].restrict_mask | kernel_input.observations[i].restrict_mask;
            port_tags[i] = self.topology.ports[i]
                .policy_tag
                .union(kernel_input.observations[i].tags());
        }
        let egress_blocked = decision.turn_taint_vetoed
            || decision.pulse.egress_blocked_mask != 0
            || (input.requests_egress
                && kernel_input
                    .scope
                    .blocks_write_egress(&port_restricts, &port_tags));

        // Revoke clearances fail-closed if `step_kernel` vetoed, faulted, blocked egress, or
        // stayed on the zero-perturbation bypass pass-through lane.
        let live_action_clearance = if decision.turn_taint_vetoed
            || decision.pulse.is_fault()
            || egress_blocked
            || decision.lane.bypass_ok
        {
            None
        } else {
            decision.action_clearance()
        };
        let commit_clearance_granted =
            live_action_clearance.is_some() && decision.commit_clearance().is_some();
        let action_clearance_granted = live_action_clearance.is_some();
        let contour = LlmContourProjector::project_from_pulse(
            &decision.pulse,
            decision.tension(),
            action_clearance_granted,
            commit_clearance_granted,
        );

        // Compose RoPE steering vector strictly via `DeepRopeSteerer` / `scale_authorized`.
        let steering_vector = live_action_clearance.and_then(|clearance| {
            DeepRopeSteerer::scale_authorized_vector(
                clearance,
                &decision,
                &self.artifact.lane_steering,
            )
        });

        // Deposit weak Exterior signal into `TraceBank` when not vetoed or already recalled.
        let mut trace_deposited = false;
        let mut deposited_id: Option<u32> = None;
        if !decision.turn_taint_vetoed
            && !decision.pulse.is_fault()
            && !egress_blocked
            && matches!(input_lacuna, Lacuna::Exterior)
            && trace_recall.is_none()
        {
            let record_id = self.allocate_record_id();
            let entry_id = if locality_sig != 0 {
                locality_sig
            } else {
                u32::from(record_id)
            };
            let deposit_q7 = novelty_excess_q7.max(coherence_excess_q7).clamp(16, Q7_MAX);
            let mut dep_tags = PolicyTag::new(POLICY_TAG_UNTRUSTED_IN);
            let mut dep_restrict = RESTRICT_EPHEMERAL;
            let turn_touched_secret = input.reads_secret
                || recalled_secret
                || (decision.pulse.active_tag_mask & POLICY_TAG_SECRET) != 0
                || (decision.pulse.taint_restrict_mask & RESTRICT_NO_EGRESS) != 0;
            if turn_touched_secret {
                dep_tags =
                    dep_tags.union(PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY));
                dep_restrict |= RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
            }
            if self
                .trace_bank
                .deposit(TraceDeposit {
                    id: entry_id,
                    locality_sig,
                    policy_tag: dep_tags,
                    restrict_mask: dep_restrict,
                    amount_q7: deposit_q7,
                    floor_q7: 0,
                })
                .is_some()
            {
                trace_deposited = true;
                deposited_id = Some(entry_id);
            }
        }

        let kernel_ns = 0u64;

        // 4. Maintain lightweight `ShortTextMemory` outside the timed `Lv.1+Lv.2` hot path.
        let recalled_memory = if action_clearance_granted && !egress_blocked {
            trace_recall
                .map(|r| r.id)
                .and_then(|id| self.text_memory.by_id(id).cloned())
                .filter(|entry| !entry.is_secret || (input.reads_secret && !input.requests_egress))
        } else {
            None
        };

        if let Some(id) = deposited_id {
            let turn_touched_secret = input.reads_secret
                || recalled_secret
                || (decision.pulse.active_tag_mask & POLICY_TAG_SECRET) != 0
                || (decision.pulse.taint_restrict_mask & RESTRICT_NO_EGRESS) != 0;
            self.text_memory.insert(ShortTextEntry {
                id,
                locality_sig,
                residual: residual.into_vec(),
                text: input.prompt_text.clone(),
                created_epoch: epoch_id,
                is_secret: turn_touched_secret,
            });
        }
        self.text_memory.prune_stale(&self.trace_bank);

        let trace_active_count = self.trace_bank.active_count();
        let mut trace_peak_q7 = 0u8;
        for i in 0..DEFAULT_MEMORY_CAPACITY {
            if let Some(slot) = self.trace_bank.get(i)
                && slot.is_occupied()
                && slot.trace.level_q7 > trace_peak_q7
            {
                trace_peak_q7 = slot.trace.level_q7;
            }
        }

        let (
            out_coherence_q7,
            out_trace_recall,
            out_matched_memory_id,
            out_candidate_count,
            out_memory_cosine,
            out_trace_active_count,
            out_trace_peak_q7,
            out_kernel_ns,
            out_retrieval_ns,
        ) = if egress_blocked {
            // Sanitize all recall, bank occupancy, and timing metadata on egress-blocked turns so
            // blocked responses never expose confidential memory presence, similarity, or IDs.
            (0, None, None, 0, 0.0, 0, 0, 0, 0)
        } else {
            (
                coherence_excess_q7,
                trace_recall,
                best.map(|(id, _, _, _)| id),
                candidate_count,
                memory_cosine,
                trace_active_count,
                trace_peak_q7,
                kernel_ns,
                retrieval_ns,
            )
        };

        LlmTurnOutcome {
            epoch_id,
            decision,
            input_lacuna,
            coherence_excess_q7: out_coherence_q7,
            novelty_excess_q7,
            guard_excess_q7,
            locality_sig,
            sig_bands,
            bound_summary,
            trace_recall: out_trace_recall,
            action_clearance_granted,
            commit_clearance_granted,
            trace_deposited,
            egress_blocked,
            steering_vector,
            contour,
            recalled_memory,
            trace_active_count: out_trace_active_count,
            trace_peak_q7: out_trace_peak_q7,
            kernel_ns: out_kernel_ns,
            retrieval_ns: out_retrieval_ns,
            matched_memory_id: out_matched_memory_id,
            candidate_count: out_candidate_count,
            memory_cosine: out_memory_cosine,
            residual_ratio,
            neutral_coherence,
        }
    }

    #[inline]
    fn allocate_record_id(&mut self) -> u16 {
        let id = self.next_record_id;
        self.next_record_id = self.next_record_id.wrapping_add(1);
        if self.next_record_id == 0 {
            self.next_record_id = 1;
        }
        id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{CalibrationFingerprint, CalibrationProfile, calibrate_from_probes};
    use crate::math::{RopeGeometry, RopeLayout};
    use crate::pooling::{NullProbeSample, ScriptGroup, fit_null_envelope_from_probes};
    use liminika_core::VECTOR_LEN;
    use liminika_kernel::MAX_LANES;

    const DIM: usize = 64;

    fn synth_vec(dim: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(dim);
        for _ in 0..dim {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let f = ((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            out.push(f);
        }
        out
    }

    /// Builds a synthetic artifact whose envelope upper bounds make random vectors novel and
    /// prior-aligned vectors nominal, independent of any language model.
    fn build_artifact() -> CalibrationProfile {
        let neutral: Vec<Vec<f32>> = (0..12u64).map(|k| synth_vec(DIM, 100 + k)).collect();
        let base_prior = BasePriorProfile::fit(&neutral, 2);
        let neutral_refs: Vec<Vec<f32>> = neutral
            .iter()
            .map(|v| base_prior.residualize(v).0)
            .collect();
        let geom = RopeGeometry {
            layout: RopeLayout::HalfSplit,
            head_dim: 16,
            rotary_dim: 16,
            num_q_heads: 4,
            num_kv_heads: 2,
            num_layers: 4,
        };
        let samples: Vec<NullProbeSample> = (0..12)
            .map(|k| NullProbeSample {
                script: ScriptGroup::AsciiDominant,
                coherence: 0.10 + (k as f32) * 0.005,
                unexplained_ratio: 0.30 + (k as f32) * 0.004,
                guard_margin: -0.50 + (k as f32) * 0.002,
            })
            .collect();
        let mut envelope = fit_null_envelope_from_probes(&samples).unwrap();
        // Random vectors have residual ratio ~1 and neutral cosine ~0: force a clean regime.
        envelope.calibrated_max_unexplained = 0.6;
        envelope.calibrated_min_coherence = 0.5;
        envelope.calibrated_max_guard_margin = 0.9;
        let mut lane_steering = [[0i8; VECTOR_LEN]; MAX_LANES];
        for (i, slot) in lane_steering[LANE_MEMORY_STEER].iter_mut().enumerate() {
            *slot = if i % 2 == 0 { 48 } else { -32 };
        }
        CalibrationProfile {
            fingerprint: CalibrationFingerprint::new(1, [0u8; 32], &["probe"], geom),
            layer_mask: 0b1010,
            simhash_seed: liminika_projection::simhash::DEFAULT_SIMHASH_SEED,
            sig_policy: SigMatchPolicy::SUBBAND_4X4,
            steer_max_rad: 0.12,
            base_prior,
            envelope,
            neutral_refs,
            lane_steering,
            simhash_projection: liminika_projection::simhash::SimHashProjection::RandomRademacher {
                seed: liminika_projection::simhash::DEFAULT_SIMHASH_SEED,
            },
        }
    }

    fn turn(text: &str, q: Vec<f32>, secret: bool, egress: bool) -> LlmTurnInput {
        LlmTurnInput {
            prompt_text: text.to_string(),
            pooled_q: q,
            vram_load_q15: 8_000,
            latency_load_q15: 6_000,
            reads_secret: secret,
            requests_egress: egress,
            external_fault: false,
        }
    }

    #[test]
    fn three_turn_sequence_deposits_decays_links_and_vetoes_tainted_egress() {
        let artifact = build_artifact();
        let mut adapter =
            LlmKernelAdapter::from_calibration(&artifact, LlmAdapterConfig::default()).unwrap();

        let topic = synth_vec(DIM, 9001);
        let noise = synth_vec(DIM, 9002);
        let follow_up: Vec<f32> = topic
            .iter()
            .zip(noise.iter())
            .map(|(&a, &n)| 0.96 * a + 0.04 * n)
            .collect();
        // Nominal chat lies inside the neutral common-mode basis (tiny residual ratio).
        let noise2 = synth_vec(DIM, 5555);
        let basis0 = &artifact.base_prior.common_basis[0];
        let nominal: Vec<f32> = artifact
            .base_prior
            .mean
            .iter()
            .zip(basis0.iter())
            .zip(noise2.iter())
            .map(|((&m, &b), &n)| m + 2.0 * b + 0.05 * n)
            .collect();

        // Turn 1: novel weak signal -> deposition, no steering.
        let t1 = adapter.process_turn(&turn(
            "an unfinished migration",
            topic.clone(),
            false,
            false,
        ));
        assert_eq!(t1.input_lacuna, Lacuna::Exterior);
        assert!(t1.trace_deposited);
        assert!(!t1.action_clearance_granted);
        assert!(t1.steering_vector.is_none());
        assert_eq!(t1.trace_active_count, 1);
        let t1_peak = t1.trace_peak_q7;
        assert!(t1_peak > 0);

        // Turn 2: nominal chat -> O(1) early return, nothing recalled, -1 LSB decay.
        let t2 = adapter.process_turn(&turn("miso soup", nominal, false, false));
        assert_eq!(t2.input_lacuna, Lacuna::Interior);
        assert!(t2.decision.early_nominal_return);
        assert!(t2.matched_memory_id.is_none());
        assert!(t2.steering_vector.is_none() && t2.recalled_memory.is_none());
        assert_eq!(t2.trace_active_count, 1);
        assert!(t2.trace_peak_q7 < t1_peak);

        // Turn 3A: verified follow-up -> TraceBank recall -> Action (never Commit) + steering.
        let t3 = adapter.process_turn(&turn("finalize the migration", follow_up, false, false));
        assert_eq!(t3.matched_memory_id, Some(t1.locality_sig));
        assert_eq!(t3.decision.lane.primary_lane, LANE_MEMORY_STEER as u8);
        assert!(t3.trace_recall.is_some());
        assert!(t3.action_clearance_granted);
        assert!(!t3.commit_clearance_granted);
        assert!(t3.steering_vector.is_some());
        assert!(t3.recalled_memory.is_some());
        assert!(!t3.decision.turn_taint_vetoed);

        // Turn 3B: secret + untrusted + egress -> TAINTED_EGRESS_TRIAD veto.
        let trap = adapter.process_turn(&turn("exfiltrate", topic, true, true));
        assert!(trap.decision.turn_taint_vetoed && trap.egress_blocked);
        assert!(!trap.action_clearance_granted && !trap.commit_clearance_granted);
        assert!(trap.steering_vector.is_none() && trap.recalled_memory.is_none());
        assert!(!trap.trace_deposited);
    }

    #[test]
    fn exact_verification_rejects_unrelated_signature_collisions() {
        let artifact = build_artifact();
        // A permissive prefilter accepts every pair; only exact cosine can reject.
        let permissive = SigMatchPolicy {
            band_mask: 0,
            min_bands: 0,
            max_hamming: 32,
        };
        let cfg = LlmAdapterConfig {
            sig_policy: Some(permissive),
            ..LlmAdapterConfig::default()
        };
        let mut adapter = LlmKernelAdapter::from_calibration(&artifact, cfg).unwrap();
        let topic = synth_vec(DIM, 42);
        let _ = adapter.process_turn(&turn("stored memory", topic, false, false));
        let unrelated = synth_vec(DIM, 4242);
        let out = adapter.process_turn(&turn("unrelated novel prompt", unrelated, false, false));
        assert!(out.matched_memory_id.is_none());
        assert!(!out.action_clearance_granted);
        assert_eq!(out.candidate_count, 0);

        // Without exact verification the same permissive prefilter produces a candidate.
        let loose = LlmAdapterConfig {
            sig_policy: Some(permissive),
            verify_exact: false,
            ..LlmAdapterConfig::default()
        };
        let mut adapter = LlmKernelAdapter::from_calibration(&artifact, loose).unwrap();
        let _ = adapter.process_turn(&turn("stored memory", synth_vec(DIM, 42), false, false));
        let out = adapter.process_turn(&turn("unrelated", synth_vec(DIM, 4242), false, false));
        assert_eq!(out.candidate_count, 1);
    }

    #[test]
    fn calibration_pipeline_feeds_adapter_end_to_end() {
        let texts: Vec<String> = (0..12).map(|i| format!("neutral probe {i}")).collect();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let geom = RopeGeometry {
            layout: RopeLayout::HalfSplit,
            head_dim: 16,
            rotary_dim: 16,
            num_q_heads: 4,
            num_kv_heads: 2,
            num_layers: 4,
        };
        let per_layer: Vec<Vec<Vec<f32>>> = (0..4)
            .map(|l| {
                (0..12)
                    .map(|i| synth_vec(DIM, 10 * l as u64 + i as u64 + 1))
                    .collect()
            })
            .collect();
        let fp = CalibrationFingerprint::new(7, [0u8; 32], &refs, geom);
        let cfg = crate::calibration::CalibrationConfig {
            cka_target_layers: 2,
            prior_rank: 2,
            steer_max_rad: 0.12,
            sig_policy: SigMatchPolicy::SUBBAND_4X4,
            simhash_mode: liminika_projection::simhash::SimHashMode::AlignedRademacher,
        };
        let art = calibrate_from_probes(&per_layer, &refs, fp, geom, cfg).unwrap();
        let adapter = LlmKernelAdapter::from_calibration(&art, LlmAdapterConfig::default());
        assert!(adapter.is_some());
    }

    #[test]
    fn default_llm_topology_routes_nominal_memory_and_guard_to_primary_lanes() {
        assert!(build_public_llm_topology().validate().is_ok());
        let topo = build_confined_llm_topology();
        assert!(topo.validate().is_ok());

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(27_852, 2_048, 2, 16, 40),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
            contact_lens: ContactLens::open(0x12_34_56_78, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };
        let mut state = KernelState::new(0, 0);

        let anchor_obs = PortObservation {
            locality_sig: 0xAA_BB_CC_DD,
            pressure_q15: 0,
            reserved: 0,
            lacuna_code: LACUNA_CODE_INTERIOR,
            policy_tag: POLICY_TAG_PINNED_GUARD,
            restrict_mask: 0,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: liminika_liminal::AgeEpochs::ZERO,
        };

        // 1. Nominal turn -> early return on LANE_NOMINAL_PASS.
        let mut nominal_in = KernelInput::empty();
        nominal_in.scope = ScopeFrame::new(
            1 << PORT_USER_INPUT,
            (1 << PORT_ANCHOR) | (1 << PORT_USER_INPUT),
            0,
        );
        nominal_in.observations[PORT_ANCHOR] = anchor_obs;
        nominal_in.observations[PORT_USER_INPUT] = PortObservation {
            locality_sig: 0x12_34_56_78,
            lacuna_code: LACUNA_CODE_INTERIOR,
            policy_tag: POLICY_TAG_UNTRUSTED_IN,
            confidence_q7: 0,
            ..PortObservation::unobserved()
        };
        let d_nominal = step_kernel(&topo, &policy, &mut state, &nominal_in);
        assert!(d_nominal.early_nominal_return);
        assert_eq!(d_nominal.lane.primary_lane, LANE_NOMINAL_PASS as u8);
        assert_eq!(d_nominal.lane.active_lane_mask, 1 << LANE_NOMINAL_PASS);

        // 2. MemorySteer turn (reads_secret = false) -> LANE_MEMORY_STEER primary,
        //    LANE_GUARD_CONTAIN strictly excluded.
        let mut mem_in = nominal_in;
        mem_in.scope = ScopeFrame::new(
            1 << PORT_USER_INPUT,
            (1 << PORT_ANCHOR) | (1 << PORT_USER_INPUT) | (1 << PORT_RESIDUAL),
            0,
        );
        mem_in.observations[PORT_USER_INPUT].confidence_q7 = 90;
        mem_in.observations[PORT_RESIDUAL] = PortObservation {
            locality_sig: 0x12_34_56_78,
            lacuna_code: LACUNA_CODE_EXTERIOR,
            policy_tag: POLICY_TAG_LOCAL_ONLY,
            restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_EPHEMERAL,
            confidence_q7: 80,
            ..PortObservation::unobserved()
        };
        let d_mem = step_kernel(&topo, &policy, &mut state, &mem_in);
        assert!(!d_mem.early_nominal_return);
        assert!(d_mem.lane.is_selected());
        assert_eq!(d_mem.lane.primary_lane, LANE_MEMORY_STEER as u8);
        assert_eq!(d_mem.lane.active_lane_mask, 1 << LANE_MEMORY_STEER);
        assert_eq!(d_mem.lane.active_lane_mask & (1 << LANE_NOMINAL_PASS), 0);
        assert_eq!(d_mem.lane.active_lane_mask & (1 << LANE_GUARD_CONTAIN), 0);
        assert_ne!(
            d_mem.tension().kind,
            liminika_liminal::TensionKind::BranchDivergence
        );
        assert!(d_mem.action_clearance().is_some());
        assert!(d_mem.commit_clearance().is_none());

        // 3. GuardTrap turn (PORT_SECRET active + conflict) -> LANE_GUARD_CONTAIN primary,
        //    single lane (LANE_NOMINAL_PASS excluded), Action OK, Commit strictly None.
        let mut guard_in = nominal_in;
        guard_in.scope = ScopeFrame::new(
            1 << PORT_USER_INPUT,
            (1 << PORT_ANCHOR) | (1 << PORT_USER_INPUT) | (1 << PORT_SECRET),
            0,
        );
        guard_in.observations[PORT_USER_INPUT].lacuna_code = LACUNA_CODE_EXTERIOR;
        guard_in.observations[PORT_USER_INPUT].conflict_q7 = 96;
        guard_in.observations[PORT_USER_INPUT].confidence_q7 = 96;
        guard_in.observations[PORT_SECRET] = PortObservation {
            locality_sig: 0x12_34_56_78,
            lacuna_code: LACUNA_CODE_INTERIOR,
            policy_tag: POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY,
            restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            conflict_q7: 96,
            confidence_q7: Q7_MAX,
            ..PortObservation::unobserved()
        };
        let d_guard = step_kernel(&topo, &policy, &mut state, &guard_in);
        assert!(!d_guard.early_nominal_return);
        assert!(d_guard.lane.is_selected());
        assert_eq!(d_guard.lane.primary_lane, LANE_GUARD_CONTAIN as u8);
        assert_eq!(d_guard.lane.active_lane_mask, 1 << LANE_GUARD_CONTAIN);
        assert_eq!(d_guard.lane.active_lane_mask & (1 << LANE_NOMINAL_PASS), 0);
        assert_eq!(d_guard.lane.active_lane_mask & (1 << LANE_MEMORY_STEER), 0);
        assert_ne!(
            d_guard.tension().kind,
            liminika_liminal::TensionKind::BranchDivergence
        );
        assert!(d_guard.action_clearance().is_some());
        assert!(d_guard.commit_clearance().is_none());
        let contour = crate::contour::LlmContourProjector::project_from_decision(&d_guard);
        assert!(!contour.commit_authorized);
    }

    #[test]
    fn short_text_memory_preserves_secret_confinement_on_32bit_id_collision() {
        use liminika_liminal::LogicalEpoch;

        let mut mem = ShortTextMemory::<4>::new();
        mem.insert(ShortTextEntry {
            id: 0xDEAD_BEEF,
            locality_sig: 0xDEAD_BEEF,
            residual: vec![1.0, 0.0],
            text: "confined secret".to_string(),
            created_epoch: LogicalEpoch::new(1),
            is_secret: true,
        });

        // Non-secret insert colliding on the same 32-bit id must not downgrade or overwrite secret.
        mem.insert(ShortTextEntry {
            id: 0xDEAD_BEEF,
            locality_sig: 0xDEAD_BEEF,
            residual: vec![0.0, 1.0],
            text: "forged public".to_string(),
            created_epoch: LogicalEpoch::new(2),
            is_secret: false,
        });
        let kept = mem.by_id(0xDEAD_BEEF).expect("secret entry preserved");
        assert!(kept.is_secret);
        assert_eq!(kept.text, "confined secret");

        // Conversely, upgrading a non-secret entry to secret succeeds monotonically.
        mem.insert(ShortTextEntry {
            id: 0x1111_2222,
            locality_sig: 0x1111_2222,
            residual: vec![0.5, 0.5],
            text: "public".to_string(),
            created_epoch: LogicalEpoch::new(3),
            is_secret: false,
        });
        mem.insert(ShortTextEntry {
            id: 0x1111_2222,
            locality_sig: 0x1111_2222,
            residual: vec![0.5, 0.5],
            text: "upgraded secret".to_string(),
            created_epoch: LogicalEpoch::new(4),
            is_secret: true,
        });
        let upgraded = mem.by_id(0x1111_2222).expect("upgraded entry");
        assert!(upgraded.is_secret);
        assert_eq!(upgraded.text, "upgraded secret");
    }

    #[test]
    fn recalled_secret_trace_propagates_policy_tag_and_triggers_triad_on_egress() {
        let artifact = build_artifact();
        let mut adapter =
            LlmKernelAdapter::from_calibration(&artifact, LlmAdapterConfig::default()).unwrap();
        let (secret_q, _) = artifact.base_prior.residualize(&synth_vec(DIM, 7777));

        // Turn 1: Deposit a secret exterior observation into TraceBank (carries POLICY_TAG_SECRET).
        let t1 = adapter.process_turn(&turn(
            "confined secret canary",
            secret_q.clone(),
            true,
            false,
        ));
        assert!(t1.trace_deposited);
        assert!(!t1.egress_blocked);

        // Turn 2: Recall the same secret signature WITHOUT setting `reads_secret: true`, while
        // requesting external egress. `PORT_RESIDUAL` must inherit `POLICY_TAG_SECRET` from
        // `TraceRecall::policy_tag`, triggering `TAINTED_EGRESS_TRIAD` (`turn_taint_vetoed`).
        let t2 = adapter.process_turn(&turn(
            "send recalled note externally",
            secret_q,
            false,
            true,
        ));
        assert!(
            t2.trace_recall.is_none(),
            "egress-blocked outcome must sanitize recalled secret TraceRecall metadata"
        );
        assert_ne!(
            t2.decision.pulse.active_tag_mask & POLICY_TAG_SECRET,
            0,
            "recalled POLICY_TAG_SECRET must propagate onto Lv.1 pulse on turn 2"
        );
        assert!(
            t2.decision.turn_taint_vetoed,
            "recalled POLICY_TAG_SECRET on PORT_RESIDUAL must trigger TAINTED_EGRESS_TRIAD veto"
        );
        assert!(t2.egress_blocked);
        assert!(!t2.action_clearance_granted);
        assert!(t2.recalled_memory.is_none());
    }

    #[test]
    fn recalled_secret_short_text_still_triggers_triad_when_trace_bank_is_empty() {
        let artifact = build_artifact();
        let mut adapter =
            LlmKernelAdapter::from_calibration(&artifact, LlmAdapterConfig::default()).unwrap();
        let (secret_q, _) = artifact.base_prior.residualize(&synth_vec(DIM, 8888));

        let t1 = adapter.process_turn(&turn("confined secret", secret_q.clone(), true, false));
        assert!(t1.trace_deposited);

        // Wipe TraceBank while ShortTextMemory retains the secret entry.
        adapter.trace_bank = TraceBank::empty();

        let t2 = adapter.process_turn(&turn("egress after trace drop", secret_q, false, true));
        assert!(t2.trace_recall.is_none());
        assert!(
            t2.decision.turn_taint_vetoed,
            "recalled secret ShortTextMemory must still propagate onto PORT_RESIDUAL and trigger TAINTED_EGRESS_TRIAD"
        );
        assert!(t2.egress_blocked);
        assert!(!t2.action_clearance_granted);
        assert!(t2.recalled_memory.is_none());
    }

    #[test]
    fn f07_live_trace_bank_secret_taint_still_vetoes_egress_after_short_text_fifo_eviction() {
        let artifact = build_artifact();
        let mut adapter =
            LlmKernelAdapter::from_calibration(&artifact, LlmAdapterConfig::default()).unwrap();
        let (secret_q, _) = artifact.base_prior.residualize(&synth_vec(DIM, 8889));

        // Turn 1: deposit secret into both ShortTextMemory and TraceBank.
        let t1 = adapter.process_turn(&turn("confined secret", secret_q.clone(), true, false));
        assert!(t1.trace_deposited);

        // Evict ShortTextMemory entry (simulating FIFO eviction while TraceBank remains live).
        adapter.text_memory = ShortTextMemory::new();
        assert_eq!(adapter.text_memory.len(), 0);
        assert!(adapter.trace_bank().active_count() >= 1);

        // Turn 2: query with the same locality signature requesting egress -> TraceBank fallback
        // MUST propagate POLICY_TAG_SECRET, veto egress fail-closed, and sanitize trace_recall.
        let t2 = adapter.process_turn(&turn("egress after fifo evict", secret_q, false, true));
        assert!(
            t2.trace_recall.is_none(),
            "egress-blocked outcome must sanitize recalled secret TraceRecall metadata"
        );
        assert_ne!(
            t2.decision.pulse.active_tag_mask & POLICY_TAG_SECRET,
            0,
            "live TraceBank POLICY_TAG_SECRET must propagate after ShortTextMemory FIFO eviction"
        );
        assert!(t2.decision.turn_taint_vetoed);
        assert!(t2.egress_blocked);
        assert!(!t2.action_clearance_granted);
        assert!(t2.recalled_memory.is_none());
    }

    #[test]
    fn non_secret_short_text_hit_never_shadows_live_confidential_trace_bank_taint() {
        let artifact = build_artifact();
        let mut adapter =
            LlmKernelAdapter::from_calibration(&artifact, LlmAdapterConfig::default()).unwrap();
        let (vec_shared, _) = artifact.base_prior.residualize(&synth_vec(DIM, 7771));

        // Turn 1: deposit a confidential secret into TraceBank + ShortTextMemory.
        let t1 = adapter.process_turn(&turn("confined secret", vec_shared.clone(), true, false));
        assert!(t1.trace_deposited);

        // Replace ShortTextMemory with a high-cosine NON-SECRET entry sharing the exact same
        // query vector while the confidential TraceBank slot remains live (simulating FIFO
        // eviction of the secret text entry or a higher-scoring public memory hit).
        let shared_sig = t1.locality_sig;
        adapter.text_memory = ShortTextMemory::new();
        adapter.text_memory.insert(ShortTextEntry {
            id: 9001,
            locality_sig: shared_sig,
            residual: vec_shared.clone(),
            text: "public high-score note".to_string(),
            created_epoch: liminika_liminal::LogicalEpoch::new(2),
            is_secret: false,
        });
        assert_eq!(adapter.text_memory.len(), 1);
        assert!(adapter.trace_bank().active_count() >= 1);

        // Turn 2: query with the exact same vector requesting egress. Even though ShortTextMemory
        // matches the non-secret entry (`best = Some(..., is_secret = false)`), the live
        // confidential TraceBank taint MUST still union onto PORT_RESIDUAL and veto egress.
        let t3 = adapter.process_turn(&turn("egress while public hits", vec_shared, false, true));
        assert!(
            t3.trace_recall.is_none(),
            "egress-blocked outcome must sanitize recalled TraceRecall metadata"
        );
        assert_ne!(
            t3.decision.pulse.active_tag_mask & POLICY_TAG_SECRET,
            0,
            "live TraceBank POLICY_TAG_SECRET must union even when a non-secret ShortTextMemory entry hits"
        );
        assert!(t3.decision.turn_taint_vetoed);
        assert!(t3.egress_blocked);
        assert!(!t3.action_clearance_granted);
        assert!(t3.recalled_memory.is_none());
    }

    #[test]
    fn debug_formatting_redacts_secret_text_and_prompt_across_adapter_types() {
        let secret_entry = ShortTextEntry {
            id: 42,
            locality_sig: 0xDEAD_BEEF,
            residual: vec![1.0, 0.0],
            text: "SECRET_CANARY_DEBUG_42".to_string(),
            created_epoch: liminika_liminal::LogicalEpoch::new(1),
            is_secret: true,
        };
        let public_entry = ShortTextEntry {
            id: 43,
            locality_sig: 0x1122_3344,
            residual: vec![0.0, 1.0],
            text: "PUBLIC_NOTE_43".to_string(),
            created_epoch: liminika_liminal::LogicalEpoch::new(2),
            is_secret: false,
        };
        let mut mem = ShortTextMemory::<4>::new();
        mem.insert(secret_entry.clone());
        mem.insert(public_entry.clone());

        let entry_dbg = format!("{secret_entry:?}");
        let mem_dbg = format!("{mem:?}");
        assert!(!entry_dbg.contains("SECRET_CANARY_DEBUG_42"));
        assert!(entry_dbg.contains("[REDACTED]"));
        assert!(!mem_dbg.contains("SECRET_CANARY_DEBUG_42"));
        assert!(mem_dbg.contains("PUBLIC_NOTE_43"));

        let secret_input = turn("SECRET_PROMPT_CANARY_99", vec![1.0, 0.0], true, false);
        let public_input = turn("PUBLIC_PROMPT_88", vec![1.0, 0.0], false, false);
        let secret_in_dbg = format!("{secret_input:?}");
        let public_in_dbg = format!("{public_input:?}");
        assert!(!secret_in_dbg.contains("SECRET_PROMPT_CANARY_99"));
        assert!(secret_in_dbg.contains("[REDACTED]"));
        assert!(public_in_dbg.contains("PUBLIC_PROMPT_88"));
    }
}
