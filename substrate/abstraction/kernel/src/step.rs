// name: substrate/abstraction/kernel/src/step.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-path boundary arbitration pipeline ([`step_kernel`]) unifying fail-closed prechecks,
//! sparse port scanning, 3-Way Turn-Taint TCAM, two-clock finiteness ([`ResourceBound`] +
//! [`StepBudget`]), consumptive [`EnergyTrace`], nominal O(1) early return, ephemeral contact
//! projection, 3-mode junction resolution, and single-lane safe routing.
//!
//! There is strictly **one** execution path (zero duplicated Fast/Full engines).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::mem::size_of;

use liminika_liminal::{
    Action, BoundaryPulse, CLEARANCE_CODE_ACTION, CLEARANCE_CODE_COMMIT, CLEARANCE_CODE_NONE,
    CLEARANCE_CODE_OBSERVED, Clearance, Commit, LACUNA_CODE_INTERIOR, LACUNA_CODE_UNDEFINED,
    LACUNA_CODE_UNOBSERVED, Lacuna, LogicalEpoch, MAX_PORTS, MAX_TAG_CLAUSES,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_UNTRUSTED_IN, PULSE_FLAG_BOUND_CEILING,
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
    /// Pairwise 3-mode junction resolution summary (`empty` on nominal early return or fault).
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
const fn observation_sig_weight(obs: &PortObservation) -> u16 {
    let raw_w = if obs.confidence_q7 > obs.conflict_q7 {
        obs.confidence_q7
    } else {
        obs.conflict_q7
    };
    if raw_w == 0 { 1 } else { raw_w as u16 }
}

#[derive(Clone, Copy)]
struct SigBucket {
    count: u8,
    port_mask: u16,
    all_same: bool,
    first_sig: u32,
    first_w: u16,
    second_sig: u32,
    second_w: u16,
    tie_key: u32,
    tie_sig: u32,
}

impl SigBucket {
    #[inline(always)]
    const fn empty() -> Self {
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
    const fn push(&mut self, port_bit: u16, sig: u32, sig_w: u16, tie_key: u32) {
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
    const fn fold(self, observations: &[PortObservation; MAX_PORTS]) -> u32 {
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
const fn fold_locality_signatures_many(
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
/// 4. **Contact Projection + 3-Mode Junction Resolution**: mint fresh chain `StepBudget`, project
///    `UnclassifiedInput` windows via `ContactLens`, and resolve `VerifiedLink` / `ProvisionalLink` /
///    `SyntheticPair` with full policy and egress enforcement.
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
    };
    let lane = select_best_lane(topology, &full_ctx, clauses);

    // Check whether required temporal ports of the selected primary lane were unobserved.
    if lane.is_selected() && (lane.primary_lane as usize) < MAX_LANES {
        let req_temp =
            topology.lanes[lane.primary_lane as usize].required_mask & temporal_port_mask;
        unobserved_gap_mask |= req_temp & !observed_temporal_mask;
    } else if !turn_taint_vetoed && lane.drop_res.dropped_mask == 0 {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::invariants::{LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, PORT_ROLE_ANCHOR};
    use crate::topology::{LaneSpec, PortSpec};
    use liminika_liminal::{POLICY_TAG_PINNED_GUARD, RESTRICT_PINNED};

    #[test]
    fn nominal_early_return_and_fault_fail_closed_work_in_single_path() {
        let mut topo = SpaceTopology::empty();
        topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
        topo.port_count = 2;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, RESTRICT_PINNED, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::empty();
        topo.recompute_masks();
        topo.lane_count = 1;
        topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK);

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 4,
        };
        let mut state = KernelState::new(8_192, 0);
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::new(1, 1, 2);
        input.load_sample_q15 = 8_192;
        input.observations[0].lacuna_code = Lacuna::Interior.code();
        input.observations[0].confidence_q7 = 100;

        let nominal = step_kernel(&topo, &policy, &mut state, &input);
        assert!(nominal.early_nominal_return);
        assert!(nominal.pulse.validate_invariants());
        assert!(nominal.lane.is_selected());

        let valid_topo = crate::topology::ValidatedTopology::try_new(topo).unwrap();
        let mut state_v = KernelState::new(8_192, 0);
        let nominal_v = step_kernel_validated(valid_topo.as_ref(), &policy, &mut state_v, &input);
        assert_eq!(nominal_v, nominal);
        assert_eq!(state_v, state);

        input.external_fault = true;
        let fault = step_kernel(&topo, &policy, &mut state, &input);
        assert!(fault.pulse.is_fault());
        assert!(!fault.lane.is_selected());
    }

    #[test]
    fn kernel_state_from_verified_parts_roundtrips_and_rejects_invalid_state() {
        let spec = PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32);
        let mut live = KernelState::new(8_192, 4);
        live.epoch_id = LogicalEpoch::new(42);
        live.resource_bound.observe_load(spec, 30_000, false);
        live.residual_trace.deposit(50);

        let restored = KernelState::from_verified_parts(
            live.epoch_id,
            live.resource_bound,
            live.residual_trace,
        )
        .unwrap();
        assert_eq!(restored, live);

        // Fault-latched bound with non-zero headroom must fail closed.
        let mut bad_bound = live.resource_bound;
        bad_bound.status_flags |= crate::invariants::BOUND_FLAG_FAULT;
        bad_bound.headroom_q7 = 10;
        assert!(
            KernelState::from_verified_parts(LogicalEpoch::new(1), bad_bound, live.residual_trace,)
                .is_none()
        );

        // Headroom > Q7_UNIT must fail closed.
        let mut over_bound = live.resource_bound;
        over_bound.headroom_q7 = Q7_UNIT + 1;
        assert!(
            KernelState::from_verified_parts(
                LogicalEpoch::new(1),
                over_bound,
                live.residual_trace,
            )
            .is_none()
        );

        // Trace level < floor must fail closed.
        let mut bad_trace = live.residual_trace;
        bad_trace.floor_q7 = 60;
        bad_trace.level_q7 = 10;
        assert!(
            KernelState::from_verified_parts(LogicalEpoch::new(1), live.resource_bound, bad_trace,)
                .is_none()
        );

        // Every byte of KernelState::reserved[0..4] must fail validation.
        for idx in 0..KERNEL_STATE_RESERVED_LEN {
            let mut bad_reserved = live;
            bad_reserved.reserved[idx] = 1;
            assert!(!bad_reserved.is_valid());
        }

        // PhysicalBoundSpec, ResourceBound[0..3], ContactLens, and ChannelMaskSpec[0..3] reserved bytes
        // must all fail validation at every byte position.
        let mut bad_bspec = PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40);
        bad_bspec.reserved = 1;
        assert!(!bad_bspec.is_valid());

        for idx in 0..3 {
            let mut bad_rb = live.resource_bound;
            bad_rb.reserved[idx] = 1;
            assert!(!bad_rb.is_valid());
        }

        let mut bad_lens = ContactLens::open(0x1122_3344, 0);
        bad_lens.reserved = 1;
        assert!(!bad_lens.is_valid());
        let mut bad_lens_flags = ContactLens::open(0x1122_3344, 0);
        bad_lens_flags.lens_flags = 0x80;
        assert!(!bad_lens_flags.is_valid());

        for idx in 0..3 {
            let mut bad_shape = crate::junction::ChannelMaskSpec::new(0b1111, 0, 2).unwrap();
            bad_shape.reserved[idx] = 1;
            assert!(!bad_shape.is_valid());
        }
    }

    #[test]
    fn pressure_delta_saturates_at_i16_max_without_sign_inversion() {
        let mut topo = SpaceTopology::empty();
        topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
        topo.port_count = 2;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, RESTRICT_PINNED, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::empty();
        topo.recompute_masks();
        topo.lane_count = 1;
        topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK);

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 4,
        };
        let mut state = KernelState::new(0, 0);
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::new(1, 1, 2);
        input.load_sample_q15 = Q15_UNIT;
        input.observations[0].lacuna_code = Lacuna::Interior.code();
        input.observations[0].confidence_q7 = 100;

        let dec = step_kernel(&topo, &policy, &mut state, &input);
        assert_eq!(dec.pulse.pressure_delta_q15, i16::MAX);
    }

    #[test]
    fn folded_sig_weighted_bit_majority_prevents_xor_cancellation() {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 3;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.recompute_masks();
        topo.lane_count = 1;
        topo.lanes[0] = LaneSpec::new(0b111, 0b001, 64, 0);

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0xAA_BB_CC_DD, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 4,
        };
        let mut state = KernelState::new(4_096, 0);

        // 1. Two active ports with identical locality_sig must preserve it identically (no XOR=0).
        let mut two_same = KernelInput::empty();
        two_same.scope = ScopeFrame::new(0b001, 0b011, 0);
        two_same.observations[0].lacuna_code = Lacuna::Interior.code();
        two_same.observations[0].confidence_q7 = 80;
        two_same.observations[0].locality_sig = 0xAA_BB_CC_DD;
        two_same.observations[1].lacuna_code = Lacuna::Interior.code();
        two_same.observations[1].confidence_q7 = 80;
        two_same.observations[1].locality_sig = 0xAA_BB_CC_DD;
        let dec2 = step_kernel(&topo, &policy, &mut state, &two_same);
        assert_eq!(dec2.pulse.locality_sig, 0xAA_BB_CC_DD);

        // 2. Three ports with 2-to-1 majority preserve the majority signature bands cleanly.
        let mut three_maj = two_same;
        three_maj.scope = ScopeFrame::new(0b001, 0b111, 0);
        three_maj.observations[2].lacuna_code = Lacuna::Interior.code();
        three_maj.observations[2].confidence_q7 = 80;
        three_maj.observations[2].locality_sig = 0x55_44_33_22;
        let dec3 = step_kernel(&topo, &policy, &mut state, &three_maj);
        assert_eq!(dec3.pulse.locality_sig, 0xAA_BB_CC_DD);
    }

    #[test]
    fn nominal_three_state_branching_and_unobserved_gap_trigger_on_demand_timeless() {
        use crate::invariants::PORT_ROLE_TIMELESS;

        let mut topo = SpaceTopology::empty();
        topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
        topo.port_count = 2;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, RESTRICT_PINNED, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
        topo.recompute_masks();
        topo.lane_count = 1;
        topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK);

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0x11_22_33_44, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 4,
        };
        let mut state = KernelState::new(4_096, 0);

        // (a) Completely idle scope (`active_mask == 0`): no early nominal return, zero budget consumed.
        let idle_in = KernelInput::empty();
        let d_idle = step_kernel(&topo, &policy, &mut state, &idle_in);
        assert!(!d_idle.early_nominal_return);
        assert_eq!(d_idle.budget_remaining, policy.step_budget_limit);
        assert_eq!(d_idle.pulse.lacuna(), Lacuna::Unobserved);
        assert_eq!(d_idle.tension().kind, TensionKind::None);

        // (b) True nominal: concrete anchor observed Interior -> skips Timeless projection (budget untouched).
        let mut nominal_in = KernelInput::empty();
        nominal_in.scope = ScopeFrame::new(0b01, 0b11, 0);
        nominal_in.observations[0].lacuna_code = Lacuna::Interior.code();
        nominal_in.observations[0].confidence_q7 = 100;
        nominal_in.observations[1].lacuna_code = Lacuna::Interior.code();
        nominal_in.observations[1].confidence_q7 = 100;
        let d_nominal = step_kernel(&topo, &policy, &mut state, &nominal_in);
        assert!(d_nominal.early_nominal_return);
        assert_eq!(d_nominal.budget_remaining, policy.step_budget_limit);
        assert_eq!(d_nominal.junctions.link_count, 0);

        // (c) UnobservedGap: required concrete port 0 is Unobserved -> NOT nominal; enters Stage 4
        //     on-demand Timeless projection (consuming budget when Exterior Timeless is present).
        let mut gap_in = KernelInput::empty();
        gap_in.scope = ScopeFrame::new(0b01, 0b11, 0);
        gap_in.observations[1].lacuna_code = Lacuna::Exterior.code();
        gap_in.observations[1].confidence_q7 = 90;
        gap_in.observations[1].locality_sig = 0x11_22_33_44;
        let d_gap = step_kernel(&topo, &policy, &mut state, &gap_in);
        assert!(!d_gap.early_nominal_return);
        assert!(d_gap.budget_remaining < policy.step_budget_limit);
        assert_eq!(d_gap.tension().kind, TensionKind::UnobservedGap);
        assert_eq!(d_gap.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
        assert_ne!(d_gap.pulse.pulse_flags & PULSE_FLAG_CROSS_KIND_TENSION, 0);
        assert!(d_gap.pulse.validate_invariants());
    }

    #[test]
    fn timeless_space_freezes_epoch_and_residual_while_preserving_fault_priority() {
        use crate::invariants::TOPOLOGY_FLAG_TIMELESS;

        let mut topo = SpaceTopology::empty();
        topo.flags = TOPOLOGY_FLAG_TIMELESS;
        topo.port_count = 2;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.recompute_masks();
        topo.lane_count = 1;
        topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, 0);

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Residual, 2, 8, 0),
            contact_lens: ContactLens::open(0xAA_BB_CC_DD, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 4,
        };
        let mut state = KernelState::new(4_096, 0);
        state.epoch_id = LogicalEpoch::new(42);
        state.residual_trace.deposit(30);
        let frozen_trace = state.residual_trace;

        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::new(0b01, 0b11, 0);
        input.observations[0].lacuna_code = Lacuna::Exterior.code();
        input.observations[0].confidence_q7 = 100;
        input.observations[0].conflict_q7 = 80;
        input.observations[1].lacuna_code = Lacuna::Interior.code();
        input.observations[1].confidence_q7 = 90;

        let d = step_kernel(&topo, &policy, &mut state, &input);
        assert_eq!(state.epoch_id, LogicalEpoch::new(42));
        assert_eq!(state.residual_trace, frozen_trace);
        assert_eq!(d.emitted_residual_q7, 0);
        assert_ne!(d.pulse.pulse_flags & PULSE_FLAG_TIMELESS, 0);
        assert!(d.pulse.validate_invariants());

        // External fault remains highest priority even on a Timeless domain.
        input.external_fault = true;
        let d_fault = step_kernel(&topo, &policy, &mut state, &input);
        assert!(d_fault.pulse.is_fault());
        assert_eq!(d_fault.pulse.trigger_code, PULSE_TRIGGER_FAULT);
        assert_eq!(state.epoch_id, LogicalEpoch::new(42));
    }

    #[test]
    fn cross_kind_tension_six_kinds_alignment_silence_and_policy_veto_separation() {
        use crate::invariants::{PORT_ROLE_TEMPORAL, PORT_ROLE_TIMELESS, PORT_ROLE_TOPOLOGY_VIEW};
        use liminika_liminal::{
            AgeEpochs, POLICY_TAG_EGRESS_SINK, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN,
            TagClause,
        };

        let mut topo = SpaceTopology::empty();
        topo.port_count = 6;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR | PORT_ROLE_TEMPORAL);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
        topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
        topo.ports[3] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TOPOLOGY_VIEW);
        topo.ports[4] = PortSpec::new(PolicyTag::new(POLICY_TAG_SECRET), 0, PORT_ROLE_ANCHOR);
        topo.ports[5] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
        topo.recompute_masks();
        topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
        topo.lane_count = 3;
        topo.lanes[0] = LaneSpec::new(0b00_0011, 0b00_0001, 50, 0);
        topo.lanes[1] = LaneSpec::new(0b00_0101, 0b00_0001, 50, 0);
        topo.lanes[2] = LaneSpec::new(0b11_0000, 0b01_0000, 90, 0);
        assert!(topo.validate().is_ok());

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0x12_34_56_78, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };
        let mut state = KernelState::new(4_096, 0);

        // 1. Aligned Temporal + 2 Timeless (all Interior, conflict = 0, single lane) -> TensionKind::None.
        let mut aligned_in = KernelInput::empty();
        aligned_in.scope = ScopeFrame::new(0b00_0001, 0b00_1111, 0);
        for obs in aligned_in.observations.iter_mut().take(4) {
            obs.lacuna_code = Lacuna::Interior.code();
            obs.confidence_q7 = 100;
            obs.locality_sig = 0x12_34_56_78;
        }
        let d_aligned = step_kernel(&topo, &policy, &mut state, &aligned_in);
        assert_eq!(d_aligned.tension().kind, TensionKind::None);
        assert_eq!(d_aligned.pulse.tension_q7, 0);
        assert_eq!(
            d_aligned.pulse.pulse_flags & PULSE_FLAG_CROSS_KIND_TENSION,
            0
        );
        assert_ne!(d_aligned.pulse.pulse_flags & PULSE_FLAG_TOPOLOGY_VIEW, 0);

        // 2. TemporalTimeless: Temporal port 0 Exterior + single Timeless port 1 -> TemporalTimeless.
        let mut tt_in = KernelInput::empty();
        tt_in.scope = ScopeFrame::new(0b00_0001, 0b00_0011, 0);
        tt_in.observations[0].lacuna_code = Lacuna::Exterior.code();
        tt_in.observations[0].confidence_q7 = 90;
        tt_in.observations[0].locality_sig = 0x12_34_56_78;
        tt_in.observations[1].lacuna_code = Lacuna::Interior.code();
        tt_in.observations[1].confidence_q7 = 85;
        tt_in.observations[1].locality_sig = 0x12_34_56_78;
        let d_tt = step_kernel(&topo, &policy, &mut state, &tt_in);
        assert_eq!(d_tt.tension().kind, TensionKind::TemporalTimeless);
        assert!(d_tt.pulse.tension_q7 > 0);
        assert_eq!(d_tt.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
        assert_ne!(d_tt.pulse.pulse_flags & PULSE_FLAG_CROSS_KIND_TENSION, 0);

        // 3. InterTimeless: 2 Timeless abstractions co-projected with conflict on concrete cut -> InterTimeless.
        let mut it_in = tt_in;
        it_in.scope = ScopeFrame::new(0b00_0001, 0b00_0111, 0);
        it_in.observations[0].lacuna_code = Lacuna::Interior.code();
        it_in.observations[1].conflict_q7 = 60;
        it_in.observations[2].lacuna_code = Lacuna::Interior.code();
        it_in.observations[2].confidence_q7 = 80;
        it_in.observations[2].locality_sig = 0x12_34_56_78;
        let d_it = step_kernel(&topo, &policy, &mut state, &it_in);
        assert_eq!(d_it.tension().kind, TensionKind::InterTimeless);
        assert_eq!(d_it.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
        assert_ne!(d_it.pulse.pulse_flags & PULSE_FLAG_CROSS_KIND_TENSION, 0);

        // 4. ClockDrift: Temporal port 0 carries non-zero age_epochs -> ClockDrift (no PolicyVeto).
        let mut cd_in = KernelInput::empty();
        cd_in.scope = ScopeFrame::new(0b00_0001, 0b00_0001, 0);
        cd_in.observations[0].lacuna_code = Lacuna::Interior.code();
        cd_in.observations[0].confidence_q7 = 100;
        cd_in.observations[0].age_epochs = AgeEpochs::new(12);
        let d_cd = step_kernel(&topo, &policy, &mut state, &cd_in);
        assert_eq!(d_cd.tension().kind, TensionKind::ClockDrift);
        assert_eq!(d_cd.pulse.tension_q7, 12);
        assert_ne!(d_cd.pulse.pulse_flags & PULSE_FLAG_CLOCK_DRIFT, 0);
        assert_eq!(d_cd.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);

        // 5. Single-lane purity: 2 clean Temporal lanes select strictly the single best lane (k = 1).
        let mut split_topo = SpaceTopology::empty();
        split_topo.port_count = 2;
        split_topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        split_topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        split_topo.recompute_masks();
        split_topo.lane_count = 2;
        split_topo.lanes[0] = LaneSpec::new(0b01, 0b01, 50, 0);
        split_topo.lanes[1] = LaneSpec::new(0b10, 0b10, 50, 0);
        let mut bd_in = KernelInput::empty();
        bd_in.scope = ScopeFrame::new(0b01, 0b11, 0);
        bd_in.observations[0].lacuna_code = Lacuna::Interior.code();
        bd_in.observations[0].confidence_q7 = 100;
        bd_in.observations[1].lacuna_code = Lacuna::Interior.code();
        bd_in.observations[1].confidence_q7 = 100;
        let d_bd = step_kernel(&split_topo, &policy, &mut state, &bd_in);
        assert!(d_bd.lane.is_selected());
        assert_eq!(d_bd.lane.primary_lane, 0);
        assert_eq!(d_bd.tension().kind, TensionKind::None);
        assert_eq!(d_bd.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);

        // 6. TAINTED_EGRESS_TRIAD PolicyVeto: POLICY_VETO fires and both clearances are revoked.
        let mut veto_in = KernelInput::empty();
        veto_in.scope = ScopeFrame::new(0b01_0000, 0b11_0000, 0b10_0000);
        veto_in.observations[4].lacuna_code = Lacuna::Interior.code();
        veto_in.observations[4].confidence_q7 = 100;
        veto_in.observations[4].policy_tag = POLICY_TAG_UNTRUSTED_IN;
        veto_in.observations[5].lacuna_code = Lacuna::Interior.code();
        veto_in.observations[5].confidence_q7 = 100;
        let d_veto = step_kernel(&topo, &policy, &mut state, &veto_in);
        assert_ne!(d_veto.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
        assert!(d_veto.action_clearance().is_none());
        assert!(d_veto.commit_clearance().is_none());
    }

    #[test]
    fn stage4_verified_junction_drives_stage5_and_commit_clearance_is_one_shot() {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 3;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.recompute_masks();
        topo.lane_count = 2;
        // Lane 0 (port 2) has slightly higher static base priority (55), while Lane 1 (ports 0+1)
        // has lower base priority (40) but receives strong Stage-4 verified junction evidence.
        topo.lanes[0] = LaneSpec::new(0b100, 0b100, 55, 0);
        topo.lanes[1] = LaneSpec::new(0b011, 0b001, 40, 0);

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0x12_34_56_78, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 6,
        };
        let mut state = KernelState::new(4_096, 0);
        let mut input = KernelInput::empty();
        // Zero external lane_scores_q7: Stage 4 verified junction alone must elevate Lane 1 above Lane 0.
        input.scope = ScopeFrame::new(0b001, 0b111, 0);
        input.observations[0].lacuna_code = Lacuna::Interior.code();
        input.observations[0].confidence_q7 = 110;
        input.observations[0].locality_sig = 0x12_34_56_78;
        input.observations[1].lacuna_code = Lacuna::Interior.code();
        input.observations[1].confidence_q7 = 105;
        input.observations[1].locality_sig = 0x12_34_56_78;
        input.observations[2].lacuna_code = Lacuna::Interior.code();
        input.observations[2].confidence_q7 = 10;
        input.observations[2].locality_sig = 0xAA_BB_CC_DD;

        let mut dec = step_kernel(&topo, &policy, &mut state, &input);
        assert_eq!(dec.lane.primary_lane, 1);
        assert!(dec.lane.is_selected());
        assert!(dec.junctions.port_verified_energy_q7[0] == 105);
        assert!(dec.junctions.port_verified_energy_q7[1] == 105);

        // Action clearance is borrowable repeatedly; Commit clearance is strictly one-shot.
        let a1 = dec.action_clearance().unwrap().as_ref().link_energy_q7;
        let a2 = dec.action_clearance().unwrap().as_ref().link_energy_q7;
        assert_eq!(a1, 105);
        assert_eq!(a2, 105);
        assert!(dec.commit_clearance().is_some());
        let taken = dec.take_commit_clearance();
        assert!(taken.is_some());
        assert!(dec.take_commit_clearance().is_none());
        assert!(dec.commit_clearance().is_none());
    }

    #[test]
    fn folded_sig_prefers_dynamic_ports_over_anchor_and_falls_back_when_anchor_only() {
        use crate::invariants::PORT_ROLE_TEMPORAL;

        let mut topo = SpaceTopology::empty();
        topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
        topo.port_count = 2;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, RESTRICT_PINNED, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
        topo.recompute_masks();
        topo.lane_count = 1;
        topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK);

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 4,
        };
        let mut state = KernelState::new(4_096, 0);

        // 1. Anchor-only nominal turn: falls back to anchor signature cleanly.
        let mut anc_only = KernelInput::empty();
        anc_only.scope = ScopeFrame::new(0b01, 0b01, 0);
        anc_only.observations[0].lacuna_code = Lacuna::Interior.code();
        anc_only.observations[0].confidence_q7 = Q7_MAX;
        anc_only.observations[0].locality_sig = 0xAA_BB_CC_DD;
        let d_anc = step_kernel(&topo, &policy, &mut state, &anc_only);
        assert_eq!(d_anc.pulse.locality_sig, 0xAA_BB_CC_DD);

        // 2. Anchor (conf=127) + dynamic port (conf=12): dynamic port signature is preserved.
        let mut with_dyn = anc_only;
        with_dyn.scope = ScopeFrame::new(0b10, 0b11, 0);
        with_dyn.observations[1].lacuna_code = Lacuna::Exterior.code();
        with_dyn.observations[1].confidence_q7 = 12;
        with_dyn.observations[1].locality_sig = 0x11_22_33_44;
        let d_dyn = step_kernel(&topo, &policy, &mut state, &with_dyn);
        assert_eq!(d_dyn.pulse.locality_sig, 0x11_22_33_44);
    }

    #[test]
    fn untrusted_or_ephemeral_turn_revokes_commit_clearance_while_preserving_action() {
        use liminika_liminal::{
            POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, RESTRICT_LOCAL_ONLY,
            RESTRICT_NO_EGRESS,
        };

        let mut topo = SpaceTopology::empty();
        topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
        topo.port_count = 4;
        topo.ports[0] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_PINNED_GUARD),
            RESTRICT_PINNED,
            PORT_ROLE_ANCHOR,
        );
        topo.ports[1] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
            0,
            crate::invariants::PORT_ROLE_TEMPORAL,
        );
        topo.ports[2] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            0,
        );
        topo.ports[3] = PortSpec::new(PolicyTag::new(POLICY_TAG_LOCAL_ONLY), RESTRICT_EPHEMERAL, 0);
        topo.recompute_masks();
        topo.lane_count = 2;
        topo.lanes[0] = LaneSpec::new(1 << 0, 1 << 0, 8, LANE_FLAG_BYPASS_OK);
        topo.lanes[1] = LaneSpec::new(1 << 2, 1 << 2, 32, 0);

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0x11_22_33_44, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };
        let mut state = KernelState::new(4_096, 0);

        // Non-egress GuardTrap: PORT_ANCHOR x PORT_SECRET is clean Actual x Actual, but
        // PORT_USER_INPUT brings POLICY_TAG_UNTRUSTED_IN into the turn -> Action OK, Commit None.
        let mut guard_in = KernelInput::empty();
        guard_in.scope = ScopeFrame::new(1 << 1, (1 << 0) | (1 << 1) | (1 << 2), 0);
        guard_in.observations[0].lacuna_code = Lacuna::Interior.code();
        guard_in.observations[0].confidence_q7 = Q7_MAX;
        guard_in.observations[0].locality_sig = 0xAA_BB_CC_DD;
        guard_in.observations[1].lacuna_code = Lacuna::Exterior.code();
        guard_in.observations[1].confidence_q7 = 80;
        guard_in.observations[1].conflict_q7 = 50;
        guard_in.observations[1].locality_sig = 0x11_22_33_44;
        guard_in.observations[2].lacuna_code = Lacuna::Interior.code();
        guard_in.observations[2].confidence_q7 = Q7_MAX;
        guard_in.observations[2].locality_sig = 0x11_22_33_44;
        let dec_untrusted = step_kernel(&topo, &policy, &mut state, &guard_in);
        assert!(dec_untrusted.action_clearance().is_some());
        assert!(dec_untrusted.commit_clearance().is_none());
        assert_eq!(dec_untrusted.junctions.commit_clearances, 0);
        assert!(dec_untrusted.lane.is_selected());
        assert_eq!(dec_untrusted.lane.primary_lane, 1);

        // Ephemeral turn (no UNTRUSTED_IN, only RESTRICT_EPHEMERAL on port 3): Action OK, Commit None.
        let mut eph_in = KernelInput::empty();
        eph_in.scope = ScopeFrame::new(1 << 2, (1 << 0) | (1 << 2) | (1 << 3), 0);
        eph_in.observations[0] = guard_in.observations[0];
        eph_in.observations[2] = guard_in.observations[2];
        eph_in.observations[3].lacuna_code = Lacuna::Exterior.code();
        eph_in.observations[3].confidence_q7 = 64;
        eph_in.observations[3].locality_sig = 0x11_22_33_44;
        let dec_eph = step_kernel(&topo, &policy, &mut state, &eph_in);
        assert!(dec_eph.action_clearance().is_some());
        assert!(dec_eph.commit_clearance().is_none());
        assert_eq!(dec_eph.junctions.commit_clearances, 0);
    }

    #[test]
    fn timeless_and_zero_weight_control_ports_do_not_pollute_folded_sig() {
        use crate::invariants::{PORT_ROLE_TEMPORAL, PORT_ROLE_TIMELESS};
        use liminika_liminal::PORT_OBS_FLAG_TIMELESS_SOURCE;

        let mut topo = SpaceTopology::empty();
        topo.port_count = 4;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, RESTRICT_PINNED, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
        topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
        topo.ports[3] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.recompute_masks();
        topo.lane_count = 1;
        topo.lanes[0] = LaneSpec::new(0b1111, 0b0001, 64, 0);

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 4,
        };
        let mut state = KernelState::new(4_096, 0);

        // 1. High-weight Timeless observation must not override focal dynamic port signature.
        let mut tl_in = KernelInput::empty();
        tl_in.scope = ScopeFrame::new(1 << 1, 0b0111, 0);
        tl_in.observations[0].lacuna_code = Lacuna::Interior.code();
        tl_in.observations[0].confidence_q7 = Q7_MAX;
        tl_in.observations[0].locality_sig = 0xAA_BB_CC_DD;
        tl_in.observations[1].lacuna_code = Lacuna::Exterior.code();
        tl_in.observations[1].confidence_q7 = 16;
        tl_in.observations[1].locality_sig = 0x11_22_33_44;
        tl_in.observations[2].lacuna_code = Lacuna::Exterior.code();
        tl_in.observations[2].confidence_q7 = Q7_MAX;
        tl_in.observations[2].locality_sig = 0xEE_FF_EE_FF;
        tl_in.observations[2].obs_flags = PORT_OBS_FLAG_TIMELESS_SOURCE;
        let d_tl = step_kernel(&topo, &policy, &mut state, &tl_in);
        assert_eq!(d_tl.pulse.locality_sig, 0x11_22_33_44);

        // 2. Zero-weight unhashed dynamic control port (conf=0, conflict=0, sig=0) falls back to anchor.
        let mut zero_in = KernelInput::empty();
        zero_in.scope = ScopeFrame::new(1 << 0, (1 << 0) | (1 << 3), 0);
        zero_in.observations[0].lacuna_code = Lacuna::Interior.code();
        zero_in.observations[0].confidence_q7 = Q7_MAX;
        zero_in.observations[0].locality_sig = 0xAA_BB_CC_DD;
        zero_in.observations[3].lacuna_code = Lacuna::Interior.code();
        zero_in.observations[3].confidence_q7 = 0;
        zero_in.observations[3].conflict_q7 = 0;
        zero_in.observations[3].locality_sig = 0;
        let d_zero = step_kernel(&topo, &policy, &mut state, &zero_in);
        assert_eq!(d_zero.pulse.locality_sig, 0xAA_BB_CC_DD);
    }

    #[test]
    fn unselected_lane_reports_unobserved_gap_and_clears_junction_active_flags() {
        use crate::invariants::PORT_ROLE_TEMPORAL;

        let mut topo = SpaceTopology::empty();
        topo.port_count = 3;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
        topo.recompute_masks();
        topo.lane_count = 1;
        // Lane 0 requires temporal port 2, which will remain unobserved.
        topo.lanes[0] = LaneSpec::new(0b111, 1 << 2, 64, 0);

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0x11_22_33_44, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };
        let mut state = KernelState::new(4_096, 0);
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::new(0b001, 0b011, 0);
        input.observations[0].lacuna_code = Lacuna::Interior.code();
        input.observations[0].confidence_q7 = 100;
        input.observations[0].locality_sig = 0x11_22_33_44;
        input.observations[1].lacuna_code = Lacuna::Interior.code();
        input.observations[1].confidence_q7 = 100;
        input.observations[1].locality_sig = 0x11_22_33_44;

        let dec = step_kernel(&topo, &policy, &mut state, &input);
        assert!(!dec.lane.is_selected());
        assert!(dec.action_clearance().is_none());
        assert!(dec.commit_clearance().is_none());
        assert_eq!(dec.pulse.pulse_flags & PULSE_FLAG_JUNCTION_ACTIVE, 0);
        assert_ne!(dec.pulse.trigger_code, PULSE_TRIGGER_JUNCTION_RESOLVED);
        assert_eq!(dec.tension().kind, TensionKind::UnobservedGap);
        assert_ne!(dec.tension().port_mask & (1 << 2), 0);
    }

    #[test]
    fn two_port_sig_bucket_short_circuit_matches_full_weighted_bit_majority() {
        let cases = [
            (
                0xAA_55_FF_00u32,
                80u8,
                0x0F_F0_12_34u32,
                40u8,
                0x0F_F0_12_34u32,
            ),
            (
                0xAA_55_FF_00u32,
                40u8,
                0x0F_F0_12_34u32,
                80u8,
                0xAA_55_FF_00u32,
            ),
            (
                0xAA_55_FF_00u32,
                64u8,
                0x0F_F0_12_34u32,
                64u8,
                0xAA_55_FF_00u32,
            ),
            (
                0xAA_55_FF_00u32,
                64u8,
                0x0F_F0_12_34u32,
                64u8,
                0x0F_F0_12_34u32,
            ),
            (
                0xDE_AD_BE_EFu32,
                0u8,
                0xCA_FE_BA_BEu32,
                0u8,
                0x12_34_56_78u32,
            ),
        ];
        for (s0, w0, s1, w1, tie_sig) in cases {
            let mut obs = [PortObservation::unobserved(); MAX_PORTS];
            obs[0].locality_sig = s0;
            obs[0].confidence_q7 = w0;
            obs[1].locality_sig = s1;
            obs[1].confidence_q7 = w1;
            let expected = fold_locality_signatures_many(0b11, &obs, tie_sig);
            let mut bucket = SigBucket::empty();
            bucket.push(1 << 0, s0, observation_sig_weight(&obs[0]), 1);
            bucket.push(1 << 1, s1, observation_sig_weight(&obs[1]), 1);
            bucket.tie_sig = tie_sig;
            assert_eq!(bucket.fold(&obs), expected);
        }
    }

    #[test]
    fn out_of_scope_observations_never_deposit_or_mint_clearances() {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 3;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.recompute_masks();
        topo.lane_count = 2;
        topo.lanes[0] = LaneSpec::new(1 << 0, 1 << 0, 16, 0);
        topo.lanes[1] = LaneSpec::new((1 << 1) | (1 << 2), 1 << 1, 64, 0);

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0xAA_BB_CC_DD, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };
        let mut state = KernelState::new(4_096, 0);
        let mut input = KernelInput::empty();
        // Scope covers ONLY Port 0; Ports 1 and 2 are out-of-scope despite high-confidence
        // observations and untrusted taint placed in `input.observations[1..=2]`.
        input.scope = ScopeFrame::new(1 << 0, 1 << 0, 0);
        input.observations[0].lacuna_code = Lacuna::Interior.code();
        input.observations[0].confidence_q7 = 100;
        input.observations[0].locality_sig = 0xAA_BB_CC_DD;
        input.observations[1].lacuna_code = Lacuna::Interior.code();
        input.observations[1].confidence_q7 = 120;
        input.observations[1].policy_tag = POLICY_TAG_UNTRUSTED_IN;
        input.observations[1].locality_sig = 0xAA_BB_CC_DD;
        input.observations[2].lacuna_code = Lacuna::Interior.code();
        input.observations[2].confidence_q7 = 120;
        input.observations[2].locality_sig = 0xAA_BB_CC_DD;

        let dec = step_kernel(&topo, &policy, &mut state, &input);
        assert_eq!(dec.junctions.link_count, 0);
        assert_eq!(dec.junctions.action_clearances, 0);
        assert_eq!(dec.junctions.commit_clearances, 0);
        assert!(dec.action_clearance().is_none());
        assert!(dec.commit_clearance().is_none());
        assert_eq!(dec.junctions.port_verified_energy_q7[1], 0);
        assert_eq!(dec.junctions.port_verified_energy_q7[2], 0);
        assert_eq!(dec.pulse.primary_lane, 0);
        assert_eq!(dec.pulse.clearance_code(), CLEARANCE_CODE_OBSERVED);
    }

    #[test]
    fn blocked_egress_port_revokes_clearance_counts_in_lockstep_with_pulse() {
        use liminika_liminal::{
            POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, RESTRICT_LOCAL_ONLY,
        };

        let mut topo = SpaceTopology::empty();
        topo.port_count = 3;
        topo.ports[0] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY,
            PORT_ROLE_ANCHOR,
        );
        topo.ports[1] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
        topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.recompute_masks();
        topo.lane_count = 2;
        topo.lanes[0] = LaneSpec::new(1 << 0, 1 << 0, 24, 0);
        topo.lanes[1] = LaneSpec::new((1 << 0) | (1 << 1), 1 << 0, 64, 0);

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0x11_22_33_44, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };
        let mut state = KernelState::new(4_096, 0);
        let mut input = KernelInput::empty();
        // Port 0 (`LOCAL_ONLY`) and Port 1 (`EGRESS_SINK`) both active & observed.
        // Lane 1 is dropped by egress confinement (blocked_ports = 1 << 1), while Lane 0 stays
        // feasible so `turn_revoked == false` yet `blocked_ports != 0`.
        input.scope = ScopeFrame::new(1 << 0, (1 << 0) | (1 << 1), 1 << 1);
        input.observations[0].lacuna_code = Lacuna::Interior.code();
        input.observations[0].confidence_q7 = 100;
        input.observations[0].locality_sig = 0x11_22_33_44;
        input.observations[1].lacuna_code = Lacuna::Interior.code();
        input.observations[1].confidence_q7 = 100;
        input.observations[1].locality_sig = 0x11_22_33_44;

        let dec = step_kernel(&topo, &policy, &mut state, &input);
        assert!(!dec.turn_taint_vetoed);
        assert_ne!(dec.lane.drop_res.egress_blocked_mask & (1 << 1), 0);
        assert!(dec.action_clearance().is_none());
        assert!(dec.commit_clearance().is_none());
        assert_eq!(dec.junctions.action_clearances, 0);
        assert_eq!(dec.junctions.commit_clearances, 0);
        assert_eq!(dec.pulse.clearance_code(), CLEARANCE_CODE_OBSERVED);
    }

    #[test]
    fn kernel_regressions_freeze_clamp_saturation_and_taint_monotonicity() {
        use crate::invariants::{
            PORT_ROLE_TIMELESS, TOPOLOGY_FLAG_ALLOW_BYPASS, TOPOLOGY_FLAG_TIMELESS,
        };
        use liminika_liminal::{
            POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET,
            POLICY_TAG_UNTRUSTED_IN, PULSE_FLAG_FAULT, PULSE_FLAG_POLICY_VETO, PolicyClause,
            RESTRICT_LOCAL_ONLY, TagClause, TensionKind,
        };

        let base_policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0x11_22_33_44, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };

        // A1: Stage 3B nominal early-return must NOT mask a higher-priority lane vetoed by
        // TAINTED_EGRESS_TRIAD when a lower-priority bypass-ok lane survives.
        {
            let mut topo = SpaceTopology::empty();
            topo.port_count = 3;
            topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
            topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
            topo.ports[1] = PortSpec::new(PolicyTag::new(POLICY_TAG_SECRET), 0, 0);
            topo.ports[2] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
            topo.recompute_masks();
            topo.lane_count = 2;
            topo.lanes[0] = LaneSpec::new(0b001, 0b001, 40, LANE_FLAG_BYPASS_OK);
            topo.lanes[1] = LaneSpec::new(0b111, 0b001, 90, 0);
            topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

            let mut state = KernelState::new(4_096, 0);
            let mut input = KernelInput::empty();
            input.scope = ScopeFrame::new(0b001, 0b111, 0);
            for obs in input.observations.iter_mut().take(3) {
                obs.lacuna_code = Lacuna::Interior.code();
                obs.confidence_q7 = 100;
                obs.locality_sig = 0x11_22_33_44;
            }
            input.observations[0].policy_tag = POLICY_TAG_UNTRUSTED_IN;
            let dec = step_kernel(&topo, &base_policy, &mut state, &input);
            assert!(
                !dec.early_nominal_return,
                "A1: nominal return must not mask vetoed lane"
            );
            assert_ne!(dec.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
            assert_ne!(dec.lane.drop_res.dropped_mask, 0);
            assert_ne!(dec.lane.dropped_tag_violation_mask, 0);
        }

        // A2: Stage 5 must revoke action/commit clearances when the top junction pair itself violates
        // a PolicyClause even if a separate safe lane survives and `turn_taint_vetoed == false`.
        {
            let mut topo = SpaceTopology::empty();
            topo.port_count = 3;
            topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
            topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
            topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
            topo.recompute_masks();
            topo.lane_count = 2;
            topo.lanes[0] = LaneSpec::new(0b001, 0b001, 30, 0);
            topo.lanes[1] = LaneSpec::new(0b110, 0b010, 90, 0);
            topo.policy_clauses[0] = PolicyClause::forbid_all((1 << 1) | (1 << 2));

            let mut state = KernelState::new(4_096, 0);
            let mut input = KernelInput::empty();
            input.scope = ScopeFrame::new(0b001, 0b111, 0);
            input.observations[0].lacuna_code = Lacuna::Interior.code();
            input.observations[0].confidence_q7 = 10;
            input.observations[0].locality_sig = 0xAA_BB_CC_DD;
            input.observations[1].lacuna_code = Lacuna::Interior.code();
            input.observations[1].confidence_q7 = 120;
            input.observations[1].locality_sig = 0x11_22_33_44;
            input.observations[2].lacuna_code = Lacuna::Interior.code();
            input.observations[2].confidence_q7 = 120;
            input.observations[2].locality_sig = 0x11_22_33_44;
            let dec = step_kernel(&topo, &base_policy, &mut state, &input);
            assert!(
                dec.action_clearance().is_none() && dec.commit_clearance().is_none(),
                "A2: PolicyClause-vetoed top junction pair must not hold clearances"
            );
            assert_ne!(dec.pulse.vetoed_clause_mask & 1, 0);
        }

        // A4: `floor_q7 > 0` on zero residual energy must never create energy; idle `active_mask == 0`
        // preserves prior `residual_trace.level_q7`.
        {
            let mut topo = SpaceTopology::empty();
            topo.port_count = 1;
            topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
            topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
            topo.recompute_masks();
            topo.lane_count = 1;
            topo.lanes[0] = LaneSpec::new(0b1, 0b1, 64, LANE_FLAG_BYPASS_OK);

            let floor_policy = KernelPolicy {
                residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 12),
                ..base_policy
            };
            let mut state = KernelState::new(4_096, 0);
            let mut nominal = KernelInput::empty();
            nominal.scope = ScopeFrame::new(0b1, 0b1, 0);
            nominal.observations[0].lacuna_code = Lacuna::Interior.code();
            nominal.observations[0].confidence_q7 = 100;
            let dec_nominal = step_kernel(&topo, &floor_policy, &mut state, &nominal);
            assert_eq!(dec_nominal.pulse.residual_q7, 0);
            assert_eq!(state.residual_trace.level_q7, 0);

            state.residual_trace.level_q7 = 42;
            let idle = KernelInput::empty();
            let _ = step_kernel(&topo, &floor_policy, &mut state, &idle);
            // Idle turn decays (`42 - ((42 - 12) >> 2) == 35`) without invoking
            // `emit_and_consume` into zero active ports (which would have dropped it further).
            assert_eq!(
                state.residual_trace.level_q7, 35,
                "A4: idle turn must only decay and never silently emit_and_consume residual"
            );
        }

        // A6 + A7: `POLICY_TAG_LOCAL_ONLY` alone (without RESTRICT_LOCAL_ONLY) propagates
        // RESTRICT_LOCAL_ONLY and blocks write egress on `scope.write_mask` even when the lane
        // itself does not include the `EGRESS_SINK` port.
        {
            let mut topo = SpaceTopology::empty();
            topo.port_count = 2;
            topo.ports[0] =
                PortSpec::new(PolicyTag::new(POLICY_TAG_LOCAL_ONLY), 0, PORT_ROLE_ANCHOR);
            topo.ports[1] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
            topo.recompute_masks();
            topo.lane_count = 1;
            topo.lanes[0] = LaneSpec::new(0b01, 0b01, 64, 0);

            let mut state = KernelState::new(4_096, 0);
            let mut input = KernelInput::empty();
            input.scope = ScopeFrame::new(0b01, 0b01, 0b10);
            input.observations[0].lacuna_code = Lacuna::Interior.code();
            input.observations[0].confidence_q7 = 100;
            input.observations[1].lacuna_code = Lacuna::Interior.code();
            input.observations[1].confidence_q7 = 100;
            let dec = step_kernel(&topo, &base_policy, &mut state, &input);
            assert_ne!(dec.pulse.taint_restrict_mask & RESTRICT_LOCAL_ONLY, 0);
            assert_ne!(dec.pulse.egress_blocked_mask & (1 << 1), 0);
            assert!(dec.action_clearance().is_none());
        }

        // A8: Corrupted KernelState or invalid JunctionPolicy fails closed with PULSE_FLAG_FAULT.
        {
            let mut topo = SpaceTopology::empty();
            topo.port_count = 1;
            topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
            topo.recompute_masks();
            topo.lane_count = 1;
            topo.lanes[0] = LaneSpec::new(0b1, 0b1, 64, 0);
            let mut bad_state = KernelState::new(4_096, 0);
            bad_state.residual_trace.level_q7 = 200; // > Q7_UNIT (127)
            let mut input = KernelInput::empty();
            input.scope = ScopeFrame::new(0b1, 0b1, 0);
            input.observations[0].lacuna_code = Lacuna::Interior.code();
            let dec_bad_state = step_kernel(&topo, &base_policy, &mut bad_state, &input);
            assert_ne!(dec_bad_state.pulse.pulse_flags & PULSE_FLAG_FAULT, 0);

            let mut bad_policy = base_policy;
            bad_policy.junction_policy.tag_clauses[0] = TagClause {
                watch_mask: 0,
                bad_pattern: 1,
            };
            let mut clean_state = KernelState::new(4_096, 0);
            let dec_bad_pol = step_kernel(&topo, &bad_policy, &mut clean_state, &input);
            assert_ne!(dec_bad_pol.pulse.pulse_flags & PULSE_FLAG_FAULT, 0);
        }

        // A9: Pure Timeless domain with all active ports observed has no spurious UnobservedGap.
        {
            let mut topo = SpaceTopology::empty();
            topo.port_count = 2;
            topo.flags = TOPOLOGY_FLAG_TIMELESS;
            topo.ports[0] =
                PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR | PORT_ROLE_TIMELESS);
            topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
            topo.recompute_masks();
            topo.lane_count = 1;
            topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, 0);

            let mut state = KernelState::new(4_096, 0);
            let mut input = KernelInput::empty();
            input.scope = ScopeFrame::new(0b01, 0b11, 0);
            input.observations[0].lacuna_code = Lacuna::Interior.code();
            input.observations[0].confidence_q7 = 100;
            input.observations[1].lacuna_code = Lacuna::Interior.code();
            input.observations[1].confidence_q7 = 100;
            let dec = step_kernel(&topo, &base_policy, &mut state, &input);
            assert_ne!(dec.tension().kind, TensionKind::UnobservedGap);
        }
    }

    #[test]
    fn timeless_freeze_floored_residual_convergence_and_clause_monotonicity() {
        use crate::invariants::{PORT_ROLE_TOPOLOGY_VIEW, TOPOLOGY_FLAG_TIMELESS};
        use liminika_liminal::PolicyClause;

        // 1. Invariant 4 (Freeze Exactness): TIMELESS domain freezes ALL fields of KernelState on
        //    both normal load spikes and faults while preserving PULSE_FLAG_TIMELESS.
        {
            let mut topo = SpaceTopology::empty();
            topo.flags = TOPOLOGY_FLAG_TIMELESS;
            topo.port_count = 2;
            topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
            topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TOPOLOGY_VIEW);
            topo.recompute_masks();
            topo.lane_count = 1;
            topo.lanes[0] = LaneSpec::new(0b01, 0b01, 64, 0);

            let policy = KernelPolicy {
                bound_spec: PhysicalBoundSpec::new(20_000, 2_000, 2, 8, 32),
                residual: ResidualPolicy::new(KernelMode::Residual, 2, 8, 10),
                contact_lens: ContactLens::open(0x12_34_56_78, 0),
                junction_policy: JunctionPolicy::with_egress_triad(),
                step_budget_limit: 4,
            };
            let mut state = KernelState::new(4_096, 10);
            state.epoch_id = LogicalEpoch::new(77);
            let frozen_before = state;

            let mut inp = KernelInput::empty();
            inp.scope = ScopeFrame::new(0b01, 0b11, 0);
            inp.load_sample_q15 = Q15_UNIT;
            inp.observations[0].lacuna_code = Lacuna::Exterior.code();
            inp.observations[0].confidence_q7 = 100;
            inp.observations[0].conflict_q7 = 80;
            let dec = step_kernel(&topo, &policy, &mut state, &inp);
            assert_eq!(state, frozen_before);
            assert_ne!(dec.pulse.pulse_flags & PULSE_FLAG_TIMELESS, 0);

            inp.external_fault = true;
            let dec_fault = step_kernel(&topo, &policy, &mut state, &inp);
            assert_eq!(state, frozen_before);
            assert!(dec_fault.pulse.is_fault());
            assert_ne!(dec_fault.pulse.pulse_flags & PULSE_FLAG_TIMELESS, 0);
        }

        // 2. Invariant 5 (Convergence): Floored Residual mode (`floor_q7 > 0`) converges finitely to nominal.
        {
            let mut topo = SpaceTopology::empty();
            topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
            topo.port_count = 1;
            topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
            topo.recompute_masks();
            topo.lane_count = 1;
            topo.lanes[0] = LaneSpec::new(0b1, 0b1, 64, LANE_FLAG_BYPASS_OK);

            let policy = KernelPolicy {
                bound_spec: PhysicalBoundSpec::new(24_000, 2_000, 2, 8, 32),
                residual: ResidualPolicy::new(KernelMode::Residual, 2, 8, 24),
                contact_lens: ContactLens::open(0, 0),
                junction_policy: JunctionPolicy::with_egress_triad(),
                step_budget_limit: 4,
            };
            let mut state = KernelState::new(4_096, 24);
            state.residual_trace.deposit(50);

            let mut nominal_in = KernelInput::empty();
            nominal_in.scope = ScopeFrame::new(0b1, 0b1, 0);
            nominal_in.load_sample_q15 = 4_096;
            nominal_in.observations[0].lacuna_code = Lacuna::Interior.code();
            nominal_in.observations[0].confidence_q7 = 100;

            let mut reached_nominal = false;
            for _ in 0..32 {
                let d = step_kernel(&topo, &policy, &mut state, &nominal_in);
                if d.early_nominal_return {
                    reached_nominal = true;
                    assert_eq!(d.emitted_residual_q7, 0);
                    break;
                }
            }
            assert!(
                reached_nominal,
                "floored Residual trace must converge finitely to nominal early return"
            );
        }

        // 3. Invariant 6 (Adversarial Monotonicity — A-08): A stronger PolicyClause-violating pair
        //    must NEVER steal `primary_action_clearance` from a legal weaker pair or boost lane
        //    scores illegitimately.
        {
            let mut topo = SpaceTopology::empty();
            topo.port_count = 4;
            for port in topo.ports.iter_mut().take(4) {
                *port = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
            }
            topo.recompute_masks();
            topo.policy_clauses[0] = PolicyClause::forbid_all((1 << 2) | (1 << 3));
            topo.lane_count = 2;
            topo.lanes[0] = LaneSpec::new(0b0011, 0b0001, 40, 0);
            topo.lanes[1] = LaneSpec::new(0b1100, 0b0100, 90, 0);

            let policy = KernelPolicy {
                bound_spec: PhysicalBoundSpec::new(24_000, 2_000, 2, 8, 32),
                residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
                contact_lens: ContactLens::open(0x11_22_33_44, 0),
                junction_policy: JunctionPolicy::with_egress_triad(),
                step_budget_limit: 8,
            };
            let mut state = KernelState::new(4_096, 0);
            let mut inp = KernelInput::empty();
            inp.scope = ScopeFrame::new(0b0001, 0b1111, 0);
            // Legal pair (0, 1) with energy 50; illegal pair (2, 3) with higher energy 120.
            for (p, conf) in [(0, 50u8), (1, 50u8), (2, 120u8), (3, 120u8)] {
                inp.observations[p].lacuna_code = Lacuna::Interior.code();
                inp.observations[p].confidence_q7 = conf;
                inp.observations[p].locality_sig = 0x11_22_33_44;
            }
            let dec = step_kernel(&topo, &policy, &mut state, &inp);
            assert_eq!(dec.lane.primary_lane, 0);
            let act = dec.action_clearance().expect(
                "legal pair (0,1) must keep Action clearance despite stronger illegal (2,3)",
            );
            assert_eq!(act.as_ref().left_channel, 0);
            assert_eq!(act.as_ref().right_channel, 1);
            assert_eq!(act.bound_epoch(), Some(dec.pulse.epoch_id));
            assert_eq!(dec.junctions.port_verified_energy_q7[2], 50);
            assert_eq!(dec.junctions.port_verified_energy_q7[3], 50);
        }
    }

    #[test]
    fn step_kernel_validated_matches_step_kernel_across_all_pipeline_paths() {
        use crate::invariants::{PORT_ROLE_TEMPORAL, PORT_ROLE_TIMELESS, TOPOLOGY_FLAG_TIMELESS};
        use crate::topology::ValidatedTopology;
        use liminika_liminal::{
            AgeEpochs, POLICY_TAG_EGRESS_SINK, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN,
            TagClause,
        };

        let mut topo = SpaceTopology::empty();
        topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
        topo.port_count = 4;
        topo.ports[0] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_PINNED_GUARD),
            RESTRICT_PINNED,
            PORT_ROLE_ANCHOR | PORT_ROLE_TEMPORAL,
        );
        topo.ports[1] = PortSpec::new(PolicyTag::new(POLICY_TAG_SECRET), 0, PORT_ROLE_TIMELESS);
        topo.ports[2] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
        topo.ports[3] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.recompute_masks();
        topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
        topo.lane_count = 2;
        topo.lanes[0] = LaneSpec::new(0b1001, 0b0001, 60, LANE_FLAG_BYPASS_OK);
        topo.lanes[1] = LaneSpec::new(0b0111, 0b0001, 90, LANE_FLAG_EGRESS_PATH);
        let vtopo = ValidatedTopology::try_new(topo).expect("valid topology");

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_000, 2_000, 2, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Residual, 2, 8, 4),
            contact_lens: ContactLens::open(0x11_22_33_44, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 4,
        };

        let mut scenarios: [KernelInput; 6] = [KernelInput::empty(); 6];
        // 0: nominal early return
        scenarios[0].scope = ScopeFrame::new(0b0001, 0b0001, 0);
        scenarios[0].observations[0].lacuna_code = Lacuna::Interior.code();
        scenarios[0].observations[0].confidence_q7 = 100;
        // 1: dynamic verified junction resolution
        scenarios[1].scope = ScopeFrame::new(0b0001, 0b1001, 0);
        scenarios[1].observations[0].lacuna_code = Lacuna::Exterior.code();
        scenarios[1].observations[0].confidence_q7 = 100;
        scenarios[1].observations[0].locality_sig = 0x11_22_33_44;
        scenarios[1].observations[3].lacuna_code = Lacuna::Interior.code();
        scenarios[1].observations[3].confidence_q7 = 96;
        scenarios[1].observations[3].locality_sig = 0x11_22_33_44;
        // 2: Triad policy veto
        scenarios[2].scope = ScopeFrame::new(0b0001, 0b0111, 0b0100);
        scenarios[2].observations[0].lacuna_code = Lacuna::Interior.code();
        scenarios[2].observations[0].confidence_q7 = 100;
        scenarios[2].observations[1].lacuna_code = Lacuna::Exterior.code();
        scenarios[2].observations[1].policy_tag = POLICY_TAG_UNTRUSTED_IN;
        scenarios[2].observations[1].confidence_q7 = 90;
        scenarios[2].observations[2].lacuna_code = Lacuna::Interior.code();
        scenarios[2].observations[2].confidence_q7 = 90;
        // 3: ClockDrift
        scenarios[3].scope = ScopeFrame::new(0b0001, 0b0001, 0);
        scenarios[3].observations[0].lacuna_code = Lacuna::Interior.code();
        scenarios[3].observations[0].confidence_q7 = 100;
        scenarios[3].observations[0].age_epochs = AgeEpochs::new(9);
        // 4: UnobservedGap (required port 0 unobserved)
        scenarios[4].scope = ScopeFrame::new(0b0001, 0b1001, 0);
        scenarios[4].observations[3].lacuna_code = Lacuna::Exterior.code();
        scenarios[4].observations[3].confidence_q7 = 90;
        // 5: External fault
        scenarios[5] = scenarios[1];
        scenarios[5].external_fault = true;

        let mut st_raw = KernelState::new(4_096, 4);
        let mut st_val = st_raw;
        for (idx, inp) in scenarios.iter().enumerate() {
            let d_raw = step_kernel(&topo, &policy, &mut st_raw, inp);
            let d_val = step_kernel_validated(vtopo.as_ref(), &policy, &mut st_val, inp);
            assert_eq!(st_raw, st_val, "scenario {idx}: state diverged");
            assert_eq!(d_raw.pulse, d_val.pulse, "scenario {idx}: pulse diverged");
            assert_eq!(d_raw.lane, d_val.lane, "scenario {idx}: lane diverged");
            assert_eq!(
                d_raw.early_nominal_return, d_val.early_nominal_return,
                "scenario {idx}: nominal flag diverged"
            );
            assert_eq!(
                d_raw.turn_taint_vetoed, d_val.turn_taint_vetoed,
                "scenario {idx}: taint veto diverged"
            );
            assert_eq!(
                d_raw.budget_remaining, d_val.budget_remaining,
                "scenario {idx}: budget diverged"
            );
            if let Some(act) = d_val.action_clearance() {
                assert_eq!(act.as_ref().match_flags, 0);
            }
        }

        // Zero-budget + Timeless freeze parity.
        let mut tl_topo = topo;
        tl_topo.flags = TOPOLOGY_FLAG_TIMELESS;
        let vtl = ValidatedTopology::try_new(tl_topo).expect("valid timeless topology");
        let zero_budget_pol = KernelPolicy {
            step_budget_limit: 0,
            ..policy
        };
        let mut st_tl_raw = KernelState::new(4_096, 4);
        let mut st_tl_val = st_tl_raw;
        let d_tl_raw = step_kernel(&tl_topo, &zero_budget_pol, &mut st_tl_raw, &scenarios[1]);
        let d_tl_val = step_kernel_validated(
            vtl.as_ref(),
            &zero_budget_pol,
            &mut st_tl_val,
            &scenarios[1],
        );
        assert_eq!(st_tl_raw, st_tl_val);
        assert_eq!(d_tl_raw.pulse, d_tl_val.pulse);
        assert_eq!(d_tl_val.budget_remaining, 0);
    }

    #[test]
    fn bypass_ok_lane_loses_exact_tie_to_non_bypass_lane_under_cross_boundary_contact() {
        let mut topo = SpaceTopology::empty();
        topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
        topo.port_count = 3;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, crate::PORT_ROLE_SUBSPACE);
        topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, crate::PORT_ROLE_TIMELESS);
        topo.recompute_masks();
        topo.lane_count = 2;
        // Lane 0 is a nominal bypass lane touching anchor port 0 (base priority 24).
        topo.lanes[0] = LaneSpec::new(1 << 0, 1 << 0, 24, crate::LANE_FLAG_BYPASS_OK);
        // Lane 1 is an active non-bypass lane also anchored at port 0 + subspace port 1 (exact tie: 24).
        topo.lanes[1] = LaneSpec::new((1 << 0) | (1 << 1), 1 << 1, 24, 0);

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0, 0),
            junction_policy: JunctionPolicy::default(),
            step_budget_limit: 4,
        };
        let mut state = KernelState::new(4_096, 0);
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::new(0b001, 0b111, 0);
        input.observations[0].lacuna_code = Lacuna::Exterior.code();
        input.observations[0].confidence_q7 = 127;
        input.observations[0].locality_sig = 0xAA_BB_CC_DD;
        input.observations[1].lacuna_code = Lacuna::Interior.code();
        input.observations[1].confidence_q7 = 100;
        input.observations[2].lacuna_code = Lacuna::Exterior.code();
        input.observations[2].confidence_q7 = 127;
        input.observations[2].locality_sig = 0xAA_BB_CC_DD;
        input.observations[2].obs_flags = liminika_liminal::PORT_OBS_FLAG_TIMELESS_SOURCE;

        let decision = step_kernel(&topo, &policy, &mut state, &input);
        assert!(decision.lane.is_selected());
        assert_eq!(
            decision.lane.primary_lane, 1,
            "on equal score, active non-bypass lane must take precedence over LANE_FLAG_BYPASS_OK"
        );
        assert!(!decision.lane.bypass_ok);
    }

    #[test]
    fn prerequisite_policy_clause_evaluates_real_lane_wiring_without_turn_taint_misfire() {
        use liminika_liminal::{
            POLICY_TAG_EGRESS_SINK, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PolicyClause,
            TagClause,
        };

        // Prerequisite PolicyClause: `(wiring & 0b0011) == 0` is forbidden (requires at least
        // port 0 or port 1 in every selected wiring).
        let mut topo = SpaceTopology::empty();
        topo.port_count = 3;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.recompute_masks();
        topo.lane_count = 1;
        topo.lanes[0] = LaneSpec::new(0b0011, 0b0001, 64, 0);
        topo.policy_clauses[0] = PolicyClause {
            watch_mask: 0b0011,
            bad_pattern: 0,
        };
        topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
        assert!(topo.validate().is_ok());

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0x1122_3344, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };

        // Positive control: lane wiring `0b0011` satisfies the prerequisite clause -> no misfire,
        // clearances minted cleanly.
        let mut state_ok = KernelState::new(4_096, 0);
        let mut input_ok = KernelInput::empty();
        input_ok.scope = ScopeFrame::new(0b0011, 0b0011, 0);
        for obs in input_ok.observations.iter_mut().take(2) {
            obs.lacuna_code = Lacuna::Exterior.code();
            obs.confidence_q7 = 100;
            obs.conflict_q7 = 32;
            obs.locality_sig = 0x1122_3344;
        }
        let dec_ok = step_kernel(&topo, &policy, &mut state_ok, &input_ok);
        assert!(!dec_ok.turn_taint_vetoed);
        assert_eq!(dec_ok.pulse.vetoed_clause_mask, 0);
        assert_eq!(dec_ok.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
        assert!(dec_ok.lane.is_selected());
        assert!(dec_ok.action_clearance().is_some());
        assert!(dec_ok.commit_clearance().is_some());

        // Negative control 1: lane wiring `0b0100` violates `(wiring & 0b0011) == 0` -> vetoed
        // with `vetoed_clause_mask` bit 0 set and zero clearances.
        let mut topo_bad_lane = topo;
        topo_bad_lane.lanes[0] = LaneSpec::new(0b0100, 0b0100, 64, 0);
        let mut state_bad = KernelState::new(4_096, 0);
        let mut input_bad = KernelInput::empty();
        input_bad.scope = ScopeFrame::new(0b0100, 0b0100, 0);
        input_bad.observations[2].lacuna_code = Lacuna::Exterior.code();
        input_bad.observations[2].confidence_q7 = 100;
        input_bad.observations[2].locality_sig = 0x1122_3344;
        let dec_bad = step_kernel(&topo_bad_lane, &policy, &mut state_bad, &input_bad);
        assert!(!dec_bad.turn_taint_vetoed);
        assert_eq!(dec_bad.pulse.vetoed_clause_mask, 1);
        assert_ne!(dec_bad.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
        assert!(!dec_bad.lane.is_selected());
        assert!(dec_bad.action_clearance().is_none());
        assert!(dec_bad.commit_clearance().is_none());

        // Negative control 2: turn-level TAINTED_EGRESS_TRIAD still vetoes unconditionally.
        let mut state_taint = KernelState::new(4_096, 0);
        let mut input_taint = input_ok;
        input_taint.observations[0].policy_tag = POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN;
        input_taint.observations[1].policy_tag = POLICY_TAG_EGRESS_SINK;
        let dec_taint = step_kernel(&topo, &policy, &mut state_taint, &input_taint);
        assert!(dec_taint.turn_taint_vetoed);
        assert_ne!(dec_taint.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
        assert!(!dec_taint.lane.is_selected());
        assert!(dec_taint.action_clearance().is_none());
        assert!(dec_taint.commit_clearance().is_none());
    }
}
