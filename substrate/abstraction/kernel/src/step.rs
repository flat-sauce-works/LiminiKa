// name: substrate/abstraction/kernel/src/step.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-path boundary arbitration pipeline ([`step_kernel`]) unifying fail-closed prechecks,
//! sparse port scanning, 3-Way Turn-Taint TCAM, two-clock finiteness ([`ResourceBound`] +
//! [`StepBudget`]), consumptive [`EnergyTrace`], nominal O(1) early return, ephemeral contact
//! projection, pairwise `VerifiedLink` junction resolution, and single-lane safe routing.
//!
//! There is strictly **one** execution path (zero duplicated Fast/Full engines).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::mem::size_of;

use liminika_liminal::{
    Action, BoundaryPulse, CLEARANCE_CODE_ACTION, CLEARANCE_CODE_COMMIT, CLEARANCE_CODE_NONE,
    CLEARANCE_CODE_OBSERVED, Clearance, Commit, LACUNA_CODE_INTERIOR, LACUNA_CODE_UNDEFINED,
    LACUNA_CODE_UNOBSERVED, Lacuna, LogicalEpoch, MAX_PORTS, MAX_TAG_CLAUSES,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_UNTRUSTED_IN, PORT_OBS_FLAG_VETOED, PULSE_FLAG_BOUND_CEILING,
    PULSE_FLAG_CLOCK_DRIFT, PULSE_FLAG_CROSS_KIND_TENSION, PULSE_FLAG_EXTERIOR_ALERT,
    PULSE_FLAG_FAULT, PULSE_FLAG_JUNCTION_ACTIVE, PULSE_FLAG_NOMINAL_RETURN, PULSE_FLAG_OBSERVED,
    PULSE_FLAG_POLICY_VETO, PULSE_FLAG_RESIDUAL_EMITTED, PULSE_FLAG_TIMELESS,
    PULSE_FLAG_TOPOLOGY_VIEW, PULSE_TRIGGER_BOUND_CONTRACTED, PULSE_TRIGGER_FAULT,
    PULSE_TRIGGER_JUNCTION_RESOLVED, PULSE_TRIGGER_NONE, PULSE_TRIGGER_POLICY_VETO,
    PULSE_TRIGGER_RESIDUAL_EMITTED, PolicyTag, PortObservation, Q7_MAX, Q7_UNIT, Q15_UNIT,
    RESTRICT_EPHEMERAL, RESTRICT_LOCAL_ONLY, RESTRICT_UPWARD_TAINT_MASK, ScopeFrame, TensionKind,
    pack_pulse_state, restrict_blocks_egress,
};

use crate::bound::{PhysicalBoundSpec, ResourceBound, StepBudget};
use crate::contact::{ContactLens, project_contacts_scoped};
use crate::invariants::{
    FOCAL_TIE_KEY_SHIFT, KERNEL_STATE_RESERVED_LEN, LOCALITY_SIG_BITS, MAX_LANES, NO_LANE_SELECTED,
    PAIR_OBSERVATION_COUNT, POD_SIZE_KERNEL_STATE, TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use crate::junction::{
    CrossKindTension, JunctionMatchInfo, JunctionPolicy, JunctionResolution, JunctionStepContext,
    resolve_junctions_in_step,
};
use crate::lane_select::{
    ActiveClauseMasks, LaneSelectContext, LaneSelection, scope_write_egress_violation,
    select_best_lane,
};
use crate::topology::{KernelMode, ResidualPolicy, SpaceTopology, ValidatedTopologyRef};
use crate::trace::EnergyTrace;

/// Persistent cross-turn kernel state (`20 B`, `#[repr(C)]`, `0 alloc`).
///
/// Notice that [`StepBudget`] is intentionally absent here: chain budgets are scoped strictly
/// inside each call to [`step_kernel`] and cannot leak across turns.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KernelState {
    /// Monotonic logical epoch counter incremented once per turn (offset `0`).
    pub epoch_id: LogicalEpoch,
    /// Turn-cadence continuous physical bound (load EMA + headroom + deficit, offset `4`).
    pub resource_bound: ResourceBound,
    /// Turn-cadence consumptive residual energy trace (offset `12`).
    pub residual_trace: EnergyTrace,
    /// Explicit zero-initialized reserved bytes (must be zero, offset `16..20`).
    pub reserved: [u8; KERNEL_STATE_RESERVED_LEN],
}

impl KernelState {
    /// Initializes a clean full-headroom [`KernelState`] seeded at `initial_load_q15`.
    #[inline(always)]
    #[must_use]
    pub const fn new(initial_load_q15: u16, residual_floor_q7: u8) -> Self {
        Self {
            epoch_id: LogicalEpoch::ZERO,
            resource_bound: ResourceBound::new(initial_load_q15),
            residual_trace: EnergyTrace::new(0, residual_floor_q7),
            reserved: [0; KERNEL_STATE_RESERVED_LEN],
        }
    }

    /// Returns `true` when `resource_bound`, `residual_trace`, and `reserved` all satisfy kernel
    /// invariants.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        let [r0, r1, r2, r3] = self.reserved;
        self.resource_bound.is_valid() && self.residual_trace.is_valid() && (r0 | r1 | r2 | r3) == 0
    }

    /// Reconstructs a persisted [`KernelState`] fail-closed using single-source `Lv.1` invariant
    /// validation.
    #[inline(always)]
    #[must_use]
    pub const fn from_verified_parts(
        epoch_id: LogicalEpoch,
        resource_bound: ResourceBound,
        residual_trace: EnergyTrace,
    ) -> Option<Self> {
        let state = Self {
            epoch_id,
            resource_bound,
            residual_trace,
            reserved: [0; KERNEL_STATE_RESERVED_LEN],
        };
        if state.is_valid() { Some(state) } else { None }
    }
}

/// Complete externally injected policy for one [`step_kernel`] call (no hidden parameters).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelPolicy {
    /// Turn-cadence continuous physical bound specification (externally injected).
    pub bound_spec: PhysicalBoundSpec,
    /// Residual energy trace mode (`Strict` vs `Residual`) and decay parameters.
    pub residual: ResidualPolicy,
    /// Visitor contact lens for ephemeral channel projection.
    pub contact_lens: ContactLens,
    /// Pairwise junction TCAM policy.
    pub junction_policy: JunctionPolicy,
    /// Chain-cadence discrete [`StepBudget`] limit minted fresh per turn.
    pub step_budget_limit: u8,
}

impl KernelPolicy {
    /// Validates all sub-policies fail-closed, including every [`JunctionPolicy`] tag clause.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        if !(self.bound_spec.is_valid() && self.residual.is_valid() && self.contact_lens.is_valid())
        {
            return false;
        }
        let mut i = 0usize;
        while i < MAX_TAG_CLAUSES {
            if !self.junction_policy.tag_clauses[i].is_valid() {
                return false;
            }
            i += 1;
        }
        true
    }
}

/// Single-turn external input packet delivered to [`step_kernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelInput {
    /// Directed focal / read / write port scope for this turn.
    pub scope: ScopeFrame,
    /// Per-port 16-byte observations (`locality_sig` + externally baseline-subtracted excesses).
    pub observations: [PortObservation; MAX_PORTS],
    /// Live hardware or domain load sample in Q0.15 (`0..=32768`).
    pub load_sample_q15: u16,
    /// External fault sentinel (latches fail-closed immediately when `true`).
    pub external_fault: bool,
    /// Optional dynamic per-lane scores in Q0.7 (`0..=127`).
    pub lane_scores_q7: [u8; MAX_LANES],
}

impl KernelInput {
    /// Returns an inert unobserved [`KernelInput`].
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            scope: ScopeFrame::empty(),
            observations: [PortObservation::unobserved(); MAX_PORTS],
            load_sample_q15: 0,
            external_fault: false,
            lane_scores_q7: [0; MAX_LANES],
        }
    }
}

/// Complete single-turn decision emitted by [`step_kernel`].
///
/// Intentionally non-`Copy` and non-`Clone` because it owns live affine [`Clearance`] witnesses
/// inside [`Self::junctions`].
#[derive(Debug, PartialEq, Eq)]
pub struct KernelDecision {
    /// Unified 64-byte [`BoundaryPulse`] for outer folding or telemetry.
    pub pulse: BoundaryPulse,
    /// Single-lane safe routing selection.
    pub lane: LaneSelection,
    /// Pairwise `VerifiedLink` junction resolution summary (`empty` on nominal early return or fault).
    pub junctions: JunctionResolution,
    /// `true` when 3-Way Turn-Taint TCAM vetoed the turn's observed tag union.
    pub turn_taint_vetoed: bool,
    /// `true` when the single pipeline exited via the O(1) nominal stationary early-return gate.
    pub early_nominal_return: bool,
    /// Consumptive residual energy emitted this turn (`0` in `Strict` mode).
    pub emitted_residual_q7: u8,
    /// Remaining chain [`StepBudget`] units at turn end.
    pub budget_remaining: u8,
}

impl KernelDecision {
    /// Borrows the live `Action` clearance witness for reusable in-turn actuation checks.
    #[inline(always)]
    #[must_use]
    pub fn action_clearance(&self) -> Option<&Clearance<Action, JunctionMatchInfo>> {
        self.junctions.primary_action_clearance.as_ref()
    }

    /// Borrows the live `Commit` clearance witness without consuming it.
    #[inline(always)]
    #[must_use]
    pub fn commit_clearance(&self) -> Option<&Clearance<Commit, JunctionMatchInfo>> {
        self.junctions.primary_commit_clearance.as_ref()
    }

    /// Consumes and returns the one-shot `Action` clearance witness via move semantics.
    #[inline(always)]
    #[must_use]
    pub fn take_action_clearance(&mut self) -> Option<Clearance<Action, JunctionMatchInfo>> {
        self.junctions.primary_action_clearance.take()
    }

    /// Consumes and returns the one-shot `Commit` clearance witness via move semantics.
    #[inline(always)]
    #[must_use]
    pub fn take_commit_clearance(&mut self) -> Option<Clearance<Commit, JunctionMatchInfo>> {
        self.junctions.primary_commit_clearance.take()
    }

    /// Returns the resolved non-veto boundary tension for this turn.
    #[inline(always)]
    #[must_use]
    pub const fn tension(&self) -> CrossKindTension {
        self.junctions.cross_kind_tension
    }
}

#[inline(always)]
pub(crate) const fn observation_sig_weight(obs: &PortObservation) -> u16 {
    let raw_w = if obs.confidence_q7 > obs.conflict_q7 {
        obs.confidence_q7
    } else {
        obs.conflict_q7
    };
    if raw_w == 0 { 1 } else { raw_w as u16 }
}

#[derive(Clone, Copy)]
pub(crate) struct SigBucket {
    count: u8,
    port_mask: u16,
    all_same: bool,
    first_sig: u32,
    first_w: u16,
    second_sig: u32,
    second_w: u16,
    tie_key: u32,
    pub(crate) tie_sig: u32,
}

impl SigBucket {
    #[inline(always)]
    pub(crate) const fn empty() -> Self {
        Self {
            count: 0,
            port_mask: 0,
            all_same: true,
            first_sig: 0,
            first_w: 0,
            second_sig: 0,
            second_w: 0,
            tie_key: 0,
            tie_sig: 0,
        }
    }

    #[inline(always)]
    pub(crate) const fn push(&mut self, port_bit: u16, sig: u32, sig_w: u16, tie_key: u32) {
        if self.count == 0 {
            self.first_sig = sig;
            self.first_w = sig_w;
            self.tie_key = tie_key;
            self.tie_sig = sig;
        } else {
            if self.count == 1 {
                self.second_sig = sig;
                self.second_w = sig_w;
            }
            if sig != self.first_sig {
                self.all_same = false;
            }
            if tie_key > self.tie_key {
                self.tie_key = tie_key;
                self.tie_sig = sig;
            }
        }
        self.port_mask |= port_bit;
        self.count += 1;
    }

    #[inline(always)]
    pub(crate) const fn fold(self, observations: &[PortObservation; MAX_PORTS]) -> u32 {
        if self.count == 0 {
            return 0;
        }
        if self.count == 1 || self.all_same {
            return self.first_sig;
        }
        if self.count == PAIR_OBSERVATION_COUNT {
            // For two observations, weighted bit majority is identically the higher-weight
            // signature, or bitwise tie resolution `(s0 & s1) | ((s0 ^ s1) & tie_sig)` on ties.
            return if self.first_w > self.second_w {
                self.first_sig
            } else if self.second_w > self.first_w {
                self.second_sig
            } else {
                (self.first_sig & self.second_sig)
                    | ((self.first_sig ^ self.second_sig) & self.tie_sig)
            };
        }
        fold_locality_signatures_many(self.port_mask, observations, self.tie_sig)
    }
}

/// Folds `>= 3` observed 4x8-bit locality signatures over set ports in `port_mask` via
/// locality-preserving weighted bit majority with deterministic tie-breaking on equal bit votes.
#[cold]
#[inline(never)]
pub(crate) const fn fold_locality_signatures_many(
    port_mask: u16,
    observations: &[PortObservation; MAX_PORTS],
    tie_sig: u32,
) -> u32 {
    let mut ones = [0u16; LOCALITY_SIG_BITS];
    let mut total_w = 0u16;
    let mut mask = port_mask;
    while mask != 0 {
        let p = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let obs = &observations[p];
        let sig = obs.locality_sig;
        let w = observation_sig_weight(obs);
        total_w = total_w.saturating_add(w);
        let mut b = 0usize;
        while b < LOCALITY_SIG_BITS {
            if ((sig >> b) & 1) != 0 {
                ones[b] = ones[b].saturating_add(w);
            }
            b += 1;
        }
    }
    let mut out = 0u32;
    let mut b = 0usize;
    while b < LOCALITY_SIG_BITS {
        let w1 = ones[b];
        let w0 = total_w.saturating_sub(w1);
        let bit_set = if w1 > w0 {
            true
        } else if w1 < w0 {
            false
        } else {
            ((tie_sig >> b) & 1) != 0
        };
        if bit_set {
            out |= 1u32 << b;
        }
        b += 1;
    }
    out
}

/// Computes Stage-4 verified junction support per candidate lane (`0..=127`) from per-port verified
/// junction energies so Stage 5 lane selection is directly driven by verified junction evidence.
///
/// Precedence rule: every lane covering a verified junction port receives symmetric boost from its
/// `port_mask`, while `select_best_lane` breaks exact score ties strictly in favor of non-bypass
/// (`!LANE_FLAG_BYPASS_OK`) lanes over `LANE_FLAG_BYPASS_OK` lanes.
#[inline]
const fn compute_junction_lane_boost(
    topology: &SpaceTopology,
    port_verified_energy_q7: &[u8; MAX_PORTS],
) -> [u8; MAX_LANES] {
    let mut boost = [0u8; MAX_LANES];
    let lane_cnt = if (topology.lane_count as usize) > MAX_LANES {
        MAX_LANES
    } else {
        topology.lane_count as usize
    };
    let mut l = 0usize;
    while l < lane_cnt {
        let mut mask = topology.lanes[l].port_mask;
        let mut max_e = 0u8;
        while mask != 0 {
            let p = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if p < MAX_PORTS && port_verified_energy_q7[p] > max_e {
                max_e = port_verified_energy_q7[p];
            }
        }
        boost[l] = max_e;
        l += 1;
    }
    boost
}

#[inline]
fn build_fault_decision(
    state: &mut KernelState,
    policy: &KernelPolicy,
    scope_mask: u16,
    is_timeless_space: bool,
    extra_flags: u16,
    active_tag_mask: u8,
    taint_restrict_mask: u8,
) -> KernelDecision {
    if !is_timeless_space {
        state
            .resource_bound
            .observe_load(policy.bound_spec, Q15_UNIT, true);
    }
    let mut pulse = BoundaryPulse::zeroed();
    pulse.epoch_id = state.epoch_id;
    pulse.source_port_mask = scope_mask;
    pulse.primary_lane = NO_LANE_SELECTED;
    pulse.active_tag_mask = active_tag_mask;
    pulse.taint_restrict_mask = taint_restrict_mask;
    pulse.state_code = pack_pulse_state(LACUNA_CODE_UNDEFINED, CLEARANCE_CODE_NONE);
    pulse.trigger_code = PULSE_TRIGGER_FAULT;
    pulse.pulse_flags = PULSE_FLAG_FAULT | PULSE_FLAG_BOUND_CEILING | extra_flags;
    KernelDecision {
        pulse,
        lane: LaneSelection::empty(),
        junctions: JunctionResolution::empty(),
        turn_taint_vetoed: false,
        early_nominal_return: false,
        emitted_residual_q7: 0,
        budget_remaining: 0,
    }
}

/// Single-path boundary arbitration step (`0 alloc`, `0 float`, `0 unsafe`).
///
/// Validates `topology` fail-closed via [`ValidatedTopologyRef::try_from_ref`] and delegates to
/// [`step_kernel_validated`]. Callers executing repeated turns against an immutable topology
/// (`TopologyGraph`, `lmnk_kernel_step`) should validate once and invoke [`step_kernel_validated`]
/// directly to avoid repeating per-step topology validation.
#[inline]
#[must_use]
pub fn step_kernel(
    topology: &SpaceTopology,
    policy: &KernelPolicy,
    state: &mut KernelState,
    input: &KernelInput,
) -> KernelDecision {
    match ValidatedTopologyRef::try_from_ref(topology) {
        Ok(valid) => step_kernel_validated(valid, policy, state, input),
        Err(_) => {
            state.epoch_id = state.epoch_id.next();
            build_fault_decision(state, policy, input.scope.active_mask(), false, 0, 0, 0)
        }
    }
}

/// Single-path boundary arbitration step accepting a pre-validated [`ValidatedTopologyRef`]
/// (`0 alloc`, `0 float`, `0 unsafe`, zero redundant `SpaceTopology::validate()`).
///
/// Pipeline stages inside one unified function:
/// 1. **Fail-Closed Precheck**: validate policy, state, scope, and external fault flag.
/// 2. **Sparse Scan + 3-Way Turn-Taint + Two-Clock Bound & Trace**: scan active bits, accumulate
///    turn-level taint tags/restricts, update `ResourceBound`, deposit & decay `EnergyTrace`.
/// 3. **Nominal Early-Return Gate**: if nominal, untainted, non-exterior, zero residual emission, and
///    bypass-permitted, resolve one bypass-eligible safe lane in O(1) and return immediately.
/// 4. **Contact Projection + Pairwise Junction Resolution**: mint fresh chain `StepBudget`,
///    project `UnclassifiedInput` windows via `ContactLens`, and resolve pairwise `VerifiedLink`
///    junctions with full policy and egress enforcement.
/// 5. **Single-Lane Safe Selection & `BoundaryPulse` Assembly**: select at most one (`k <= 1`)
///    highest-scoring legal lane enforcing 3-Way Turn-Taint TCAM and egress confinement.
#[inline]
#[must_use]
pub fn step_kernel_validated(
    validated_topology: ValidatedTopologyRef<'_>,
    policy: &KernelPolicy,
    state: &mut KernelState,
    input: &KernelInput,
) -> KernelDecision {
    let topology = validated_topology.inner();
    let active_mask = input.scope.active_mask();
    let is_timeless_space = topology.is_timeless_space();
    let domain_flag = if is_timeless_space {
        PULSE_FLAG_TIMELESS
    } else {
        0
    };

    // Stage 1: Fail-Closed Precheck (always highest priority, including on Timeless domains).
    if input.external_fault
        || !policy.is_valid()
        || !state.is_valid()
        || !input.scope.is_valid(topology.valid_port_mask)
    {
        if !is_timeless_space {
            state.epoch_id = state.epoch_id.next();
        }
        return build_fault_decision(
            state,
            policy,
            active_mask,
            is_timeless_space,
            domain_flag,
            0,
            0,
        );
    }

    if !is_timeless_space {
        state.epoch_id = state.epoch_id.next();
    }

    // Stage 2: Single Sparse Port Scan + 3-Way Turn-Taint Aggregation.
    let mut eff_tags = [PolicyTag::NONE; MAX_PORTS];
    let mut eff_restricts = [0u8; MAX_PORTS];
    let mut temporal_port_mask = 0u16;
    let mut topology_view_mask = 0u16;
    let limit = (topology.port_count as usize).min(MAX_PORTS);
    let mut idx = 0usize;
    while idx < limit {
        let pspec = topology.ports[idx];
        eff_tags[idx] = pspec.policy_tag;
        let local_res = if pspec.policy_tag.has_any(POLICY_TAG_LOCAL_ONLY) {
            RESTRICT_LOCAL_ONLY
        } else {
            0
        };
        eff_restricts[idx] = (pspec.restrict_mask | local_res) & RESTRICT_UPWARD_TAINT_MASK;
        let bit = 1u16 << idx;
        if pspec.is_topology_view() {
            topology_view_mask |= bit;
        }
        if !pspec.is_timeless() && !pspec.is_topology_view() {
            temporal_port_mask |= bit;
        }
        idx += 1;
    }

    let mut turn_taint_tags = PolicyTag::NONE;
    let mut turn_restrict_bits = 0u8;
    let mut folded_lacuna = Lacuna::Unobserved;
    let mut any_fault = false;
    let mut any_obs_vetoed = false;
    let mut peak_conflict_q7 = 0u8;
    let mut peak_confidence_q7 = 0u8;
    let mut peak_pressure_q15 = input.load_sample_q15;
    let mut deposit_energy_q7 = 0u8;

    let mut observed_port_mask = 0u16;
    let mut observed_temporal_mask = 0u16;
    let mut observed_temporal_interior_mask = 0u16;
    let mut clock_drift_mask = 0u16;
    let mut clock_drift_mag_q7 = 0u8;
    let mut has_topology_view = false;

    let mut dyn_bucket = SigBucket::empty();
    let mut anc_bucket = SigBucket::empty();
    let mut view_first_sig = 0u32;

    let mut scan = active_mask;
    while scan != 0 {
        let p = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        let bit = 1u16 << p;
        let spec = topology.ports[p];
        let obs = input.observations[p];
        let lac = obs.lacuna();

        let merged_tag = spec.policy_tag.union(obs.tags());
        let local_res = if merged_tag.has_any(POLICY_TAG_LOCAL_ONLY) {
            RESTRICT_LOCAL_ONLY
        } else {
            0
        };
        let merged_res =
            (spec.restrict_mask | obs.restrict_mask | local_res) & RESTRICT_UPWARD_TAINT_MASK;
        eff_tags[p] = merged_tag;
        eff_restricts[p] = merged_res;

        if ((input.scope.read_mask >> p) & 1) != 0 || lac.observed() {
            turn_taint_tags = turn_taint_tags.union(merged_tag);
            turn_restrict_bits |= merged_res;
        }
        if (obs.obs_flags & PORT_OBS_FLAG_VETOED) != 0 {
            any_obs_vetoed = true;
        }
        if obs.is_fault() {
            any_fault = true;
            folded_lacuna = folded_lacuna.fold_lossless(Lacuna::Undefined);
            continue;
        }
        folded_lacuna = folded_lacuna.fold_lossless(lac);
        if lac.observed() {
            observed_port_mask |= bit;
            if spec.is_topology_view() {
                has_topology_view = true;
            }
            let is_timeless_obs = spec.is_timeless() || obs.is_timeless_source();
            if is_timeless_obs {
                temporal_port_mask &= !bit;
            } else if !spec.is_topology_view() {
                observed_temporal_mask |= bit;
                if matches!(lac, Lacuna::Interior) {
                    observed_temporal_interior_mask |= bit;
                }
            }
            if spec.is_temporal() && !obs.age_epochs.is_fresh() {
                clock_drift_mask |= bit;
                let age_q7 = if obs.age_epochs.raw() > Q7_MAX {
                    Q7_MAX
                } else {
                    obs.age_epochs.raw()
                };
                if age_q7 > clock_drift_mag_q7 {
                    clock_drift_mag_q7 = age_q7;
                }
            }

            let raw_w = if obs.confidence_q7 > obs.conflict_q7 {
                obs.confidence_q7
            } else {
                obs.conflict_q7
            };
            let sig_w = if raw_w == 0 { 1u16 } else { raw_w as u16 };
            let is_focal = ((input.scope.focal_mask >> p) & 1) != 0;
            let tie_key = (u32::from(is_focal) << FOCAL_TIE_KEY_SHIFT) | u32::from(sig_w);
            if spec.is_topology_view() {
                if view_first_sig == 0 {
                    view_first_sig = obs.locality_sig;
                }
            } else if spec.is_anchor() || is_timeless_obs {
                anc_bucket.push(bit, obs.locality_sig, sig_w, tie_key);
            } else if raw_w > 0 || obs.locality_sig != 0 {
                dyn_bucket.push(bit, obs.locality_sig, sig_w, tie_key);
            }

            if obs.conflict_q7 > peak_conflict_q7 {
                peak_conflict_q7 = obs.conflict_q7;
            }
            if obs.confidence_q7 > peak_confidence_q7 {
                peak_confidence_q7 = obs.confidence_q7;
            }
            if obs.pressure_q15 > peak_pressure_q15 {
                peak_pressure_q15 = obs.pressure_q15;
            }
            // Externalized residual ports NEVER self-deposit back into EnergyTrace.
            if !spec.is_residual() {
                let candidate_dep = if obs.conflict_q7 > 0 {
                    obs.conflict_q7
                } else if matches!(lac, Lacuna::Exterior) {
                    obs.confidence_q7
                } else {
                    0
                };
                if candidate_dep > deposit_energy_q7 {
                    deposit_energy_q7 = candidate_dep;
                }
            }
        }
    }

    let view_flag = if has_topology_view {
        PULSE_FLAG_TOPOLOGY_VIEW
    } else {
        0
    };

    if any_fault || matches!(folded_lacuna, Lacuna::Undefined) {
        return build_fault_decision(
            state,
            policy,
            active_mask,
            is_timeless_space,
            domain_flag | view_flag,
            turn_taint_tags.raw(),
            turn_restrict_bits,
        );
    }

    let folded_sig = if dyn_bucket.count > 0 {
        dyn_bucket.fold(&input.observations)
    } else if anc_bucket.count > 0 {
        anc_bucket.fold(&input.observations)
    } else {
        view_first_sig
    };
    let any_observed = folded_lacuna.observed();
    let any_exterior = matches!(folded_lacuna, Lacuna::Exterior);
    let any_temporal_observed = observed_temporal_mask != 0;

    // Update turn-cadence ResourceBound & EnergyTrace (completely frozen on `TOPOLOGY_FLAG_TIMELESS`).
    let prev_baseline = state.resource_bound.baseline_q15;
    if !is_timeless_space {
        state
            .resource_bound
            .observe_load(policy.bound_spec, peak_pressure_q15, false);
    }
    let raw_delta = if is_timeless_space {
        0i32
    } else {
        (peak_pressure_q15.min(Q15_UNIT) as i32) - (prev_baseline as i32)
    };
    let pressure_delta_q15 = if raw_delta > i16::MAX as i32 {
        i16::MAX
    } else if raw_delta < i16::MIN as i32 {
        i16::MIN
    } else {
        raw_delta as i16
    };

    let emitted_residual_q7 = if is_timeless_space {
        0
    } else {
        if deposit_energy_q7 > 0 {
            state.residual_trace.deposit(deposit_energy_q7);
        }
        state
            .residual_trace
            .decay(policy.residual.decay_shift, policy.residual.floor_q7);
        if active_mask == 0 {
            0
        } else {
            match policy.residual.mode {
                KernelMode::Strict => 0,
                KernelMode::Residual => {
                    if state.resource_bound.headroom_q7 > 0 {
                        state
                            .residual_trace
                            .emit_excess_and_consume(1, policy.residual.emit_cost_q7)
                    } else {
                        0
                    }
                }
            }
        }
    };

    let clauses = ActiveClauseMasks::scan(topology);
    let turn_rep = clauses.eval_tag_clauses_for_turn_taint(topology, turn_taint_tags);
    let turn_taint_vetoed = turn_rep.is_vetoed();
    let turn_blocks_egress = restrict_blocks_egress(turn_restrict_bits);
    let (scope_blocks_egress, scope_egress_mask) =
        scope_write_egress_violation(input.scope, &eff_restricts, &eff_tags);

    // Stage 3A: Completely Idle Scope (`active_mask == 0`) -> immediate unobserved return,
    // zero Timeless projection, zero StepBudget consumed.
    if active_mask == 0 {
        let mut pulse = BoundaryPulse::zeroed();
        pulse.epoch_id = state.epoch_id;
        pulse.pressure_q15 = peak_pressure_q15.min(Q15_UNIT);
        pulse.pressure_delta_q15 = pressure_delta_q15;
        pulse.primary_lane = NO_LANE_SELECTED;
        pulse.state_code = pack_pulse_state(LACUNA_CODE_UNOBSERVED, CLEARANCE_CODE_NONE);
        pulse.trigger_code = PULSE_TRIGGER_NONE;
        pulse.headroom_q7 = state.resource_bound.headroom_q7;
        pulse.deficit_q7 = state.resource_bound.deficit_q7;
        pulse.budget_remaining = policy.step_budget_limit;
        pulse.pulse_flags = domain_flag
            | if state.resource_bound.is_ceiling_or_fault() {
                PULSE_FLAG_BOUND_CEILING
            } else {
                0
            };
        return KernelDecision {
            pulse,
            lane: LaneSelection::empty(),
            junctions: JunctionResolution::empty(),
            turn_taint_vetoed: false,
            early_nominal_return: false,
            emitted_residual_q7: 0,
            budget_remaining: policy.step_budget_limit,
        };
    }

    // Detect unobserved concrete gaps on active focal/temporal ports (excluding read-only
    // `TOPOLOGY_VIEW` ports so cold Turn-1 topology views never trigger false `UnobservedGap`).
    let active_temporal_mask = active_mask & temporal_port_mask;
    let focal_temporal_mask = input.scope.focal_mask & temporal_port_mask;
    let active_non_view_mask = active_mask & !topology_view_mask;
    let mut unobserved_gap_mask = (focal_temporal_mask & !observed_temporal_mask)
        | if !any_temporal_observed {
            if active_temporal_mask != 0 {
                active_temporal_mask
            } else {
                active_non_view_mask & !observed_port_mask
            }
        } else {
            0
        };
    let has_clock_drift = clock_drift_mask != 0;

    // Stage 3B: O(1) Nominal Stationary Early-Return Gate (requires observed concrete interior,
    // zero exterior/conflict/residual/veto/drift/unobserved-gap; skips Timeless projection).
    let zero_boost = [0u8; MAX_LANES];
    let nominal_candidate = any_temporal_observed
        && unobserved_gap_mask == 0
        && !any_exterior
        && peak_conflict_q7 == 0
        && emitted_residual_q7 == 0
        && !turn_taint_vetoed
        && !scope_blocks_egress
        && !any_obs_vetoed
        && (turn_taint_tags.raw() == 0 || !policy.junction_policy.is_vetoed(turn_taint_tags))
        && !has_clock_drift
        && (topology.flags & TOPOLOGY_FLAG_ALLOW_BYPASS) != 0
        && state.resource_bound.permit_irreversible(policy.bound_spec);

    if nominal_candidate {
        let nominal_ctx = LaneSelectContext {
            observed_port_mask,
            eff_tags: &eff_tags,
            eff_restricts: &eff_restricts,
            lane_scores_q7: &input.lane_scores_q7,
            junction_lane_boost_q7: &zero_boost,
            turn_taint_tags,
            turn_read_taint_blocks_egress: turn_blocks_egress,
            scope_blocks_egress,
            scope_egress_mask,
            any_obs_vetoed,
        };
        let lane = select_best_lane(topology, &nominal_ctx, clauses);
        let nominal_veto_free = lane.drop_res.dropped_mask == 0
            && lane.drop_res.egress_blocked_mask == 0
            && !lane.any_lane_egress_vetoed
            && !lane.policy_report.is_vetoed()
            && lane.dropped_clause_mask == 0
            && lane.dropped_tag_violation_mask == 0;
        if lane.bypass_ok && nominal_veto_free {
            let req_temporal =
                topology.lanes[lane.primary_lane as usize].required_mask & temporal_port_mask;
            let missing_req = req_temporal & !observed_temporal_interior_mask;
            if missing_req == 0 {
                let mut pulse = BoundaryPulse::zeroed();
                pulse.epoch_id = state.epoch_id;
                pulse.locality_sig = folded_sig;
                pulse.source_port_mask = active_mask;
                pulse.selected_port_mask = lane.drop_res.resolved_mask;
                pulse.dropped_port_mask = lane.drop_res.dropped_mask;
                pulse.egress_blocked_mask = lane.drop_res.egress_blocked_mask;
                pulse.pressure_q15 = peak_pressure_q15.min(Q15_UNIT);
                pulse.pressure_delta_q15 = pressure_delta_q15;
                pulse.active_lane_mask = lane.active_lane_mask;
                pulse.primary_lane = lane.primary_lane;
                pulse.active_tag_mask = lane.policy_report.active_tag_mask();
                pulse.taint_restrict_mask = turn_restrict_bits;
                pulse.state_code = pack_pulse_state(LACUNA_CODE_INTERIOR, CLEARANCE_CODE_OBSERVED);
                pulse.trigger_code = PULSE_TRIGGER_NONE;
                pulse.headroom_q7 = state.resource_bound.headroom_q7;
                pulse.deficit_q7 = state.resource_bound.deficit_q7;
                pulse.confidence_q7 = peak_confidence_q7.min(Q7_UNIT);
                pulse.budget_remaining = policy.step_budget_limit;
                pulse.pulse_flags =
                    PULSE_FLAG_NOMINAL_RETURN | PULSE_FLAG_OBSERVED | domain_flag | view_flag;
                return KernelDecision {
                    pulse,
                    lane,
                    junctions: JunctionResolution::empty(),
                    turn_taint_vetoed: false,
                    early_nominal_return: true,
                    emitted_residual_q7: 0,
                    budget_remaining: policy.step_budget_limit,
                };
            }
            unobserved_gap_mask |= missing_req;
        }
    }

    // Stage 4: Fresh Chain StepBudget -> On-Demand Contact Projection (incl. Timeless) ->
    // Verified Junction Resolution with full policy, turn-taint, egress, and epoch binding.
    let turn_blocks_commit = turn_taint_tags.has_any(POLICY_TAG_UNTRUSTED_IN)
        || (turn_restrict_bits & RESTRICT_EPHEMERAL) != 0;
    let mut budget = StepBudget::new(policy.step_budget_limit);
    let pool = project_contacts_scoped(
        &policy.contact_lens,
        topology,
        &input.observations,
        active_mask,
        &mut budget,
    );
    let junction_ctx = JunctionStepContext {
        topology,
        clauses,
        eff_tags: &eff_tags,
        turn_taint_tags,
        turn_blocks_egress,
        scope_blocks_egress,
        turn_blocks_commit,
        step_epoch: state.epoch_id,
    };
    let mut junctions = resolve_junctions_in_step(&pool, &policy.junction_policy, &junction_ctx);

    // Stage 5: Verified Junction -> Single-Lane Safe Selection & BoundaryPulse Assembly.
    let junction_lane_boost_q7 =
        compute_junction_lane_boost(topology, &junctions.port_verified_energy_q7);
    let full_ctx = LaneSelectContext {
        observed_port_mask,
        eff_tags: &eff_tags,
        eff_restricts: &eff_restricts,
        lane_scores_q7: &input.lane_scores_q7,
        junction_lane_boost_q7: &junction_lane_boost_q7,
        turn_taint_tags,
        turn_read_taint_blocks_egress: turn_blocks_egress,
        scope_blocks_egress,
        scope_egress_mask,
        any_obs_vetoed,
    };
    let lane = select_best_lane(topology, &full_ctx, clauses);

    // Check whether required temporal ports of the selected primary lane were unobserved.
    if lane.is_selected() && (lane.primary_lane as usize) < MAX_LANES {
        let req_temp =
            topology.lanes[lane.primary_lane as usize].required_mask & temporal_port_mask;
        unobserved_gap_mask |= req_temp & !observed_temporal_mask;
    } else if !turn_taint_vetoed && !any_obs_vetoed && lane.drop_res.dropped_mask == 0 {
        let lane_cnt = (topology.lane_count as usize).min(MAX_LANES);
        let mut l = 0usize;
        while l < lane_cnt {
            let lane_spec = topology.lanes[l];
            if lane_spec.port_mask != 0 {
                let req_temp = lane_spec.required_mask & temporal_port_mask;
                unobserved_gap_mask |= req_temp & !observed_temporal_mask;
            }
            l += 1;
        }
    }

    let any_veto = turn_taint_vetoed
        || scope_blocks_egress
        || any_obs_vetoed
        || lane.policy_report.is_vetoed()
        || lane.dropped_clause_mask != 0
        || lane.dropped_tag_violation_mask != 0
        || lane.drop_res.egress_blocked_mask != 0
        || lane.any_lane_egress_vetoed
        || junctions.vetoed_pairs > 0;
    let bound_ceiling = state.resource_bound.is_ceiling_or_fault();

    // Fail-closed: revoke clearances when the turn itself is taint-vetoed, the selected lane is
    // infeasible/vetoed, a clearance port endpoint was blocked by egress confinement, or a
    // physical pair is completely disjoint from the adopted safe lane wiring. Commit clearance is
    // additionally revoked unconditionally on untrusted or ephemeral turn provenance.
    let turn_revoked = turn_taint_vetoed
        || scope_blocks_egress
        || any_obs_vetoed
        || lane.policy_report.is_vetoed()
        || !lane.drop_res.feasible;
    let blocked_ports = lane.drop_res.egress_blocked_mask;
    let dropped_ports = lane.drop_res.dropped_mask;
    let resolved_ports = lane.drop_res.resolved_mask;
    if turn_revoked {
        junctions.primary_action_clearance = None;
        junctions.primary_commit_clearance = None;
        junctions.action_clearances = 0;
        junctions.commit_clearances = 0;
    } else {
        if turn_blocks_commit {
            junctions.primary_commit_clearance = None;
            junctions.commit_clearances = 0;
        }
        let clearance_pair_vetoed = |info: &JunctionMatchInfo| -> bool {
            let mut pair_mask = 0u16;
            if (info.left_channel as usize) < MAX_PORTS {
                pair_mask |= 1u16 << info.left_channel;
            }
            if (info.right_channel as usize) < MAX_PORTS {
                pair_mask |= 1u16 << info.right_channel;
            }
            if (pair_mask & (blocked_ports | dropped_ports)) != 0 {
                return true;
            }
            if pair_mask != 0 && resolved_ports != 0 && (pair_mask & resolved_ports) == 0 {
                return true;
            }
            false
        };
        if let Some(ref act) = junctions.primary_action_clearance
            && clearance_pair_vetoed(act.as_ref())
        {
            junctions.primary_action_clearance = None;
            junctions.action_clearances = 0;
        }
        if let Some(ref com) = junctions.primary_commit_clearance
            && clearance_pair_vetoed(com.as_ref())
        {
            junctions.primary_commit_clearance = None;
            junctions.commit_clearances = 0;
        }
    }

    // Deterministic non-veto `TensionKind` priority:
    // `InterTimeless > TemporalTimeless > ClockDrift > UnobservedGap > None`.
    let final_tension = if any_veto {
        CrossKindTension::none()
    } else if matches!(
        junctions.cross_kind_tension.kind,
        TensionKind::InterTimeless | TensionKind::TemporalTimeless
    ) {
        junctions.cross_kind_tension
    } else if has_clock_drift {
        CrossKindTension {
            kind: TensionKind::ClockDrift,
            magnitude_q7: if clock_drift_mag_q7 == 0 {
                1
            } else {
                clock_drift_mag_q7
            },
            port_mask: clock_drift_mask,
        }
    } else if unobserved_gap_mask != 0 {
        let gap_mag = if peak_confidence_q7 > 0 {
            peak_confidence_q7.min(Q7_MAX)
        } else {
            1
        };
        CrossKindTension {
            kind: TensionKind::UnobservedGap,
            magnitude_q7: gap_mag,
            port_mask: unobserved_gap_mask,
        }
    } else {
        CrossKindTension::none()
    };
    junctions.cross_kind_tension = final_tension;

    let mut pulse_flags = domain_flag | view_flag;
    if any_observed {
        pulse_flags |= PULSE_FLAG_OBSERVED;
    }
    if any_exterior || peak_conflict_q7 > 0 {
        pulse_flags |= PULSE_FLAG_EXTERIOR_ALERT;
    }
    if any_veto {
        pulse_flags |= PULSE_FLAG_POLICY_VETO;
    }
    if bound_ceiling {
        pulse_flags |= PULSE_FLAG_BOUND_CEILING;
    }
    let has_active_junction = junctions.link_count > 0 && !turn_revoked;
    if has_active_junction {
        pulse_flags |= PULSE_FLAG_JUNCTION_ACTIVE;
    }
    if emitted_residual_q7 > 0 {
        pulse_flags |= PULSE_FLAG_RESIDUAL_EMITTED;
    }
    if final_tension.is_active() {
        pulse_flags |= PULSE_FLAG_CROSS_KIND_TENSION;
    }
    if has_clock_drift && !any_veto {
        pulse_flags |= PULSE_FLAG_CLOCK_DRIFT;
    }

    let trigger_code = if any_veto {
        PULSE_TRIGGER_POLICY_VETO
    } else if bound_ceiling {
        PULSE_TRIGGER_BOUND_CONTRACTED
    } else if emitted_residual_q7 > 0 {
        PULSE_TRIGGER_RESIDUAL_EMITTED
    } else if has_active_junction {
        PULSE_TRIGGER_JUNCTION_RESOLVED
    } else {
        PULSE_TRIGGER_NONE
    };

    let lacuna_code = folded_lacuna.code();
    let clearance_code = if junctions.primary_commit_clearance.is_some() {
        CLEARANCE_CODE_COMMIT
    } else if junctions.primary_action_clearance.is_some() {
        CLEARANCE_CODE_ACTION
    } else if any_observed {
        CLEARANCE_CODE_OBSERVED
    } else {
        CLEARANCE_CODE_NONE
    };

    let mut pulse = BoundaryPulse::zeroed();
    pulse.epoch_id = state.epoch_id;
    pulse.locality_sig = folded_sig;
    pulse.source_port_mask = active_mask;
    pulse.selected_port_mask = lane.drop_res.resolved_mask;
    pulse.dropped_port_mask = lane.drop_res.dropped_mask;
    pulse.vetoed_clause_mask =
        lane.policy_report.clause_violation_mask() | lane.dropped_clause_mask;
    pulse.egress_blocked_mask = lane.drop_res.egress_blocked_mask;
    pulse.pressure_q15 = peak_pressure_q15.min(Q15_UNIT);
    pulse.pressure_delta_q15 = pressure_delta_q15;
    pulse.pulse_flags = pulse_flags;
    pulse.tension_port_mask = final_tension.port_mask;
    pulse.active_lane_mask = lane.active_lane_mask;
    pulse.primary_lane = lane.primary_lane;
    pulse.tag_violation_mask = lane.policy_report.tag_violation_mask()
        | lane.dropped_tag_violation_mask
        | turn_rep.tag_violation_mask();
    pulse.active_tag_mask = lane.policy_report.active_tag_mask() | turn_rep.active_tag_mask();
    pulse.taint_restrict_mask = turn_restrict_bits;
    pulse.state_code = pack_pulse_state(lacuna_code, clearance_code);
    pulse.trigger_code = trigger_code;
    pulse.headroom_q7 = state.resource_bound.headroom_q7;
    pulse.deficit_q7 = state.resource_bound.deficit_q7;
    pulse.conflict_q7 = peak_conflict_q7.min(Q7_MAX);
    pulse.residual_q7 = emitted_residual_q7.min(Q7_MAX);
    pulse.verified_link_count = junctions.verified_count;
    pulse.budget_remaining = budget.remaining();
    pulse.confidence_q7 = peak_confidence_q7.min(Q7_UNIT);
    pulse.tension_q7 = final_tension.magnitude_q7.min(Q7_MAX);
    pulse.tension_kind = final_tension.kind.code();

    KernelDecision {
        pulse,
        lane,
        junctions,
        turn_taint_vetoed,
        early_nominal_return: false,
        emitted_residual_q7,
        budget_remaining: budget.remaining(),
    }
}

const _: () = {
    assert!(size_of::<KernelState>() == POD_SIZE_KERNEL_STATE);
};
