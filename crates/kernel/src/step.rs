// name: crates/kernel/src/step.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-path boundary arbitration pipeline ([`step_kernel`]) unifying fail-closed prechecks,
//! sparse port scanning, 3-Way Turn-Taint TCAM, two-clock finiteness ([`ResourceBound`] +
//! [`StepBudget`]), consumptive [`EnergyTrace`], calm O(1) early return, ephemeral contact
//! imprinting, 3-mode seam resolution, and union-safe Top-K lane selection.
//!
//! There is strictly **one** execution path (zero duplicated Fast/Full engines).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::mem::size_of;

use liminika_liminal::{
    BoundaryPulse, CLEARANCE_CODE_ACTION, CLEARANCE_CODE_COMMIT, CLEARANCE_CODE_NONE,
    CLEARANCE_CODE_OBSERVED, LACUNA_CODE_INTERIOR, LACUNA_CODE_UNDEFINED, LACUNA_CODE_UNOBSERVED,
    Lacuna, LogicalEpoch, MAX_PORTS, PULSE_FLAG_BOUND_WALL, PULSE_FLAG_CALM_RETURN,
    PULSE_FLAG_EXTERIOR_ALERT, PULSE_FLAG_FAULT, PULSE_FLAG_OBSERVED, PULSE_FLAG_POLICY_VETO,
    PULSE_FLAG_RESIDUAL_EMITTED, PULSE_FLAG_SEAM_ACTIVE, PULSE_TRIGGER_BOUND_CONTRACTED,
    PULSE_TRIGGER_FAULT, PULSE_TRIGGER_NONE, PULSE_TRIGGER_POLICY_VETO,
    PULSE_TRIGGER_RESIDUAL_ECHO, PULSE_TRIGGER_SEAM_RESOLVED, PolicyTag, PortObservation, Q7_MAX,
    Q7_UNIT, Q15_UNIT, RESTRICT_UPWARD_TAINT_MASK, ScopeFrame, pack_pulse_state,
    restrict_blocks_egress,
};

use crate::bound::{PhysicalBoundSpec, ResourceBound, StepBudget};
use crate::ensemble::{
    ActiveClauseMasks, EnsembleContext, EnsembleSelection, select_safe_ensemble,
};
use crate::imprint::{ContactLens, imprint_contacts};
use crate::invariants::{
    MAX_LANES, NO_LANE_SELECTED, POD_SIZE_KERNEL_STATE, TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use crate::seam::{SeamPolicy, SeamResolution, resolve_seams};
use crate::topology::{KernelMode, ResonancePolicy, SpaceTopology};
use crate::trace::EnergyTrace;

/// Persistent cross-turn kernel state (`20 B`, `#[repr(C)]`, `0 alloc`).
///
/// Notice that [`StepBudget`] is intentionally absent here: chain budgets are scoped strictly
/// inside each call to [`step_kernel`] and cannot leak across turns.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KernelState {
    /// Monotonic logical epoch counter incremented once per turn.
    pub epoch_id: LogicalEpoch,
    /// Turn-cadence continuous physical bound (load EMA + headroom + deficit).
    pub resource_bound: ResourceBound,
    /// Turn-cadence consumptive residual energy trace.
    pub residual_trace: EnergyTrace,
    /// Previously active port bitmask from the prior step.
    pub prev_active_mask: u16,
    /// Explicit zero-initialized reserved bytes.
    pub reserved: u16,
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
            prev_active_mask: 0,
            reserved: 0,
        }
    }

    /// Returns `true` when `resource_bound`, `residual_trace`, and `reserved` all satisfy kernel
    /// invariants.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.resource_bound.is_valid() && self.residual_trace.is_valid() && self.reserved == 0
    }

    /// Reconstructs a persisted [`KernelState`] fail-closed using single-source `Lv.1` invariant
    /// validation.
    #[inline(always)]
    #[must_use]
    pub const fn from_verified_parts(
        epoch_id: LogicalEpoch,
        resource_bound: ResourceBound,
        residual_trace: EnergyTrace,
        prev_active_mask: u16,
    ) -> Option<Self> {
        let state = Self {
            epoch_id,
            resource_bound,
            residual_trace,
            prev_active_mask,
            reserved: 0,
        };
        if state.is_valid() { Some(state) } else { None }
    }
}

/// Complete externally injected policy for one [`step_kernel`] call (no hidden parameters).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelPolicy {
    /// Turn-cadence continuous physical bound specification (externally injected).
    pub bound_spec: PhysicalBoundSpec,
    /// Residual energy trace mode (`Strict` vs `Echo`) and decay parameters.
    pub resonance: ResonancePolicy,
    /// Visitor contact lens for ephemeral imprinting.
    pub contact_lens: ContactLens,
    /// Pairwise seam TCAM policy.
    pub seam_policy: SeamPolicy,
    /// Chain-cadence discrete [`StepBudget`] limit minted fresh per turn.
    pub step_budget_limit: u8,
    /// Upper cap on simultaneous ensemble width (`1..=4`).
    pub max_k: u8,
}

impl KernelPolicy {
    /// Validates all sub-policies fail-closed.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.bound_spec.is_valid() && self.resonance.is_valid() && self.contact_lens.is_valid()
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelDecision {
    /// Unified 64-byte [`BoundaryPulse`] for outer folding or telemetry.
    pub pulse: BoundaryPulse,
    /// Union-safe Top-K ensemble selection and Q0.7 lane weights.
    pub ensemble: EnsembleSelection,
    /// Pairwise 3-mode seam resolution summary (`empty` on calm early return or fault).
    pub seams: SeamResolution,
    /// `true` when 3-Way Turn-Taint TCAM vetoed the turn's observed tag union.
    pub turn_taint_vetoed: bool,
    /// `true` when the single pipeline exited via the O(1) calm stationary early-return gate.
    pub early_calm_return: bool,
    /// Consumptive residual energy emitted this turn (`0` in `Strict` mode).
    pub emitted_residual_q7: u8,
    /// Remaining chain [`StepBudget`] units at turn end.
    pub budget_remaining: u8,
}

#[inline]
fn build_fault_decision(
    state: &mut KernelState,
    policy: &KernelPolicy,
    scope_mask: u16,
) -> KernelDecision {
    state
        .resource_bound
        .observe_load(policy.bound_spec, Q15_UNIT, true);
    let mut pulse = BoundaryPulse::zeroed();
    pulse.epoch_id = state.epoch_id;
    pulse.source_port_mask = scope_mask;
    pulse.primary_lane = NO_LANE_SELECTED;
    pulse.state_code = pack_pulse_state(LACUNA_CODE_UNDEFINED, CLEARANCE_CODE_NONE);
    pulse.trigger_code = PULSE_TRIGGER_FAULT;
    pulse.pulse_flags = PULSE_FLAG_FAULT | PULSE_FLAG_BOUND_WALL;
    KernelDecision {
        pulse,
        ensemble: EnsembleSelection::empty(1),
        seams: SeamResolution::empty(),
        turn_taint_vetoed: false,
        early_calm_return: false,
        emitted_residual_q7: 0,
        budget_remaining: 0,
    }
}

/// Single-path boundary arbitration step (`0 alloc`, `0 float`, `0 unsafe`).
///
/// Pipeline stages inside one unified function:
/// 1. **Fail-Closed Precheck**: validate topology, policy, scope, and external fault flag.
/// 2. **Sparse Scan + 3-Way Turn-Taint + Two-Clock Bound & Trace**: scan active bits, accumulate
///    turn-level taint tags/restricts, update `ResourceBound`, deposit & evaporate `EnergyTrace`.
/// 3. **Calm Early-Return Gate**: if calm, untainted, non-exterior, zero residual emission, and
///    bypass-permitted, resolve one bypass-eligible safe lane in O(1) and return immediately.
/// 4. **Contact Imprinting + 3-Mode Seam Resolution**: mint fresh chain `StepBudget`, imprint
///    `UnmarkedResident` windows via `ContactLens`, and resolve `VerifiedLink` / `BridgedLink` /
///    `LatentEcho`.
/// 5. **Union-Safe Top-K Ensemble & `BoundaryPulse` Assembly**: pack up to `scale_width(max_k)`
///    legal lanes enforcing 3-Way Turn-Taint TCAM and cross-lane egress confinement.
#[inline]
#[must_use]
pub fn step_kernel(
    topology: &SpaceTopology,
    policy: &KernelPolicy,
    state: &mut KernelState,
    input: &KernelInput,
) -> KernelDecision {
    state.epoch_id = state.epoch_id.next();
    let active_mask = input.scope.active_mask();

    // Stage 1: Fail-Closed Precheck.
    if input.external_fault
        || topology.validate().is_err()
        || !policy.is_valid()
        || !input.scope.is_valid(topology.valid_port_mask)
    {
        return build_fault_decision(state, policy, active_mask);
    }

    // Stage 2: Single Sparse Port Scan + 3-Way Turn-Taint Aggregation.
    let mut eff_tags = [PolicyTag::NONE; MAX_PORTS];
    let mut eff_restricts = [0u8; MAX_PORTS];
    let limit = (topology.port_count as usize).min(MAX_PORTS);
    let mut idx = 0usize;
    while idx < limit {
        eff_tags[idx] = topology.ports[idx].policy_tag;
        eff_restricts[idx] = topology.ports[idx].restrict_mask & RESTRICT_UPWARD_TAINT_MASK;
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
    let mut folded_sig = 0u32;

    let mut scan = active_mask;
    while scan != 0 {
        let p = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        let spec = topology.ports[p];
        let obs = input.observations[p];
        let lac = obs.lacuna();

        let merged_tag = spec.policy_tag.union(obs.tags());
        let merged_res = (spec.restrict_mask | obs.restrict_mask) & RESTRICT_UPWARD_TAINT_MASK;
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
            folded_sig ^= obs.locality_sig;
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

    if any_fault || matches!(folded_lacuna, Lacuna::Undefined) {
        return build_fault_decision(state, policy, active_mask);
    }
    let any_observed = folded_lacuna.observed();
    let any_exterior = matches!(folded_lacuna, Lacuna::Exterior);

    // Update turn-cadence ResourceBound & EnergyTrace.
    let prev_baseline = state.resource_bound.baseline_q15;
    state
        .resource_bound
        .observe_load(policy.bound_spec, peak_pressure_q15, false);
    let raw_delta = (peak_pressure_q15.min(Q15_UNIT) as i32) - (prev_baseline as i32);
    let pressure_delta_q15 = if raw_delta > i16::MAX as i32 {
        i16::MAX
    } else if raw_delta < i16::MIN as i32 {
        i16::MIN
    } else {
        raw_delta as i16
    };

    if deposit_energy_q7 > 0 {
        state.residual_trace.deposit(deposit_energy_q7);
    }
    state
        .residual_trace
        .evaporate(policy.resonance.decay_shift, policy.resonance.floor_q7);

    let emitted_residual_q7 = match policy.resonance.mode {
        KernelMode::Strict => 0,
        KernelMode::Echo => {
            if state.resource_bound.headroom_q7 > 0 {
                state
                    .residual_trace
                    .emit_and_consume(1, policy.resonance.emit_cost_q7)
            } else {
                0
            }
        }
    };

    let clauses = ActiveClauseMasks::scan(topology);
    let turn_rep = clauses.eval_with_turn_taint(topology, 0, &eff_tags, turn_taint_tags);
    let turn_taint_vetoed = turn_rep.is_vetoed();
    let turn_blocks_egress = restrict_blocks_egress(turn_restrict_bits);

    state.prev_active_mask = active_mask;

    // Stage 3: O(1) Calm Stationary Early-Return Gate (inside the same single pipeline).
    let is_calm = !any_exterior
        && peak_conflict_q7 == 0
        && emitted_residual_q7 == 0
        && !turn_taint_vetoed
        && (topology.flags & TOPOLOGY_FLAG_ALLOW_BYPASS) != 0
        && state.resource_bound.permit_irreversible(policy.bound_spec);

    if is_calm {
        let calm_ctx = EnsembleContext {
            scope: input.scope,
            eff_tags: &eff_tags,
            eff_restricts: &eff_restricts,
            lane_scores_q7: &input.lane_scores_q7,
            target_k: 1,
            turn_taint_tags,
            turn_read_taint_blocks_egress: turn_blocks_egress,
        };
        let ensemble = select_safe_ensemble(topology, &calm_ctx, clauses);
        if ensemble.bypass_ok {
            let mut pulse = BoundaryPulse::zeroed();
            pulse.epoch_id = state.epoch_id;
            pulse.locality_sig = folded_sig;
            pulse.source_port_mask = active_mask;
            pulse.selected_port_mask = ensemble.drop_res.resolved_mask;
            pulse.dropped_port_mask = ensemble.drop_res.dropped_mask;
            pulse.egress_blocked_mask = ensemble.drop_res.egress_blocked_mask;
            pulse.pressure_q15 = peak_pressure_q15.min(Q15_UNIT);
            pulse.pressure_delta_q15 = pressure_delta_q15;
            pulse.active_lane_mask = ensemble.active_lane_mask;
            pulse.primary_lane = ensemble.primary_lane;
            pulse.ensemble_k = ensemble.ensemble_k;
            pulse.active_tag_mask = ensemble.policy_report.active_tag_mask();
            pulse.taint_restrict_mask = turn_restrict_bits;
            pulse.state_code = if any_observed {
                pack_pulse_state(LACUNA_CODE_INTERIOR, CLEARANCE_CODE_OBSERVED)
            } else {
                pack_pulse_state(LACUNA_CODE_UNOBSERVED, CLEARANCE_CODE_NONE)
            };
            pulse.trigger_code = PULSE_TRIGGER_NONE;
            pulse.headroom_q7 = state.resource_bound.headroom_q7;
            pulse.deficit_q7 = state.resource_bound.deficit_q7;
            pulse.confidence_q7 = peak_confidence_q7.min(Q7_UNIT);
            pulse.budget_remaining = policy.step_budget_limit;
            pulse.pulse_flags =
                PULSE_FLAG_CALM_RETURN | if any_observed { PULSE_FLAG_OBSERVED } else { 0 };
            return KernelDecision {
                pulse,
                ensemble,
                seams: SeamResolution::empty(),
                turn_taint_vetoed: false,
                early_calm_return: true,
                emitted_residual_q7: 0,
                budget_remaining: policy.step_budget_limit,
            };
        }
    }

    // Stage 4: Fresh Chain StepBudget -> Ephemeral Contact Imprinting -> 3-Mode Seam Resolution.
    let mut budget = StepBudget::new(policy.step_budget_limit);
    let emitted_trace_view = EnergyTrace::new(emitted_residual_q7, 0);
    let pool = imprint_contacts(
        &policy.contact_lens,
        topology,
        &input.observations,
        emitted_trace_view,
        &mut budget,
    );
    let seams = resolve_seams(
        &pool,
        &policy.seam_policy,
        &mut budget,
        policy.resonance.decay_shift,
    );

    // Stage 5: Union-Safe Top-K Ensemble Selection & BoundaryPulse Assembly.
    let target_k = state.resource_bound.scale_width(policy.max_k);
    let full_ctx = EnsembleContext {
        scope: input.scope,
        eff_tags: &eff_tags,
        eff_restricts: &eff_restricts,
        lane_scores_q7: &input.lane_scores_q7,
        target_k,
        turn_taint_tags,
        turn_read_taint_blocks_egress: turn_blocks_egress,
    };
    let ensemble = select_safe_ensemble(topology, &full_ctx, clauses);

    let any_veto = turn_taint_vetoed
        || ensemble.policy_report.is_vetoed()
        || ensemble.union_vetoed
        || ensemble.drop_res.egress_blocked_mask != 0
        || seams.vetoed_pairs > 0;
    let bound_wall = state.resource_bound.is_wall_or_fault();

    let mut pulse_flags = 0u16;
    if any_observed {
        pulse_flags |= PULSE_FLAG_OBSERVED;
    }
    if any_exterior || peak_conflict_q7 > 0 {
        pulse_flags |= PULSE_FLAG_EXTERIOR_ALERT;
    }
    if any_veto {
        pulse_flags |= PULSE_FLAG_POLICY_VETO;
    }
    if bound_wall {
        pulse_flags |= PULSE_FLAG_BOUND_WALL;
    }
    if seams.link_count > 0 {
        pulse_flags |= PULSE_FLAG_SEAM_ACTIVE;
    }
    if emitted_residual_q7 > 0 {
        pulse_flags |= PULSE_FLAG_RESIDUAL_EMITTED;
    }

    let trigger_code = if any_veto {
        PULSE_TRIGGER_POLICY_VETO
    } else if bound_wall {
        PULSE_TRIGGER_BOUND_CONTRACTED
    } else if emitted_residual_q7 > 0 {
        PULSE_TRIGGER_RESIDUAL_ECHO
    } else if seams.link_count > 0 {
        PULSE_TRIGGER_SEAM_RESOLVED
    } else {
        PULSE_TRIGGER_NONE
    };

    let lacuna_code = folded_lacuna.code();
    let clearance_code = if seams.commit_clearances > 0 {
        CLEARANCE_CODE_COMMIT
    } else if seams.action_clearances > 0 {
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
    pulse.selected_port_mask = ensemble.drop_res.resolved_mask;
    pulse.dropped_port_mask = ensemble.drop_res.dropped_mask;
    pulse.vetoed_clause_mask = ensemble.policy_report.clause_violation_mask();
    pulse.pressure_q15 = peak_pressure_q15.min(Q15_UNIT);
    pulse.pressure_delta_q15 = pressure_delta_q15;
    pulse.active_lane_mask = ensemble.active_lane_mask;
    pulse.primary_lane = ensemble.primary_lane;
    pulse.ensemble_k = ensemble.ensemble_k;
    pulse.tag_violation_mask = ensemble.policy_report.tag_violation_mask();
    pulse.active_tag_mask = ensemble.policy_report.active_tag_mask();
    pulse.taint_restrict_mask = turn_restrict_bits;
    pulse.state_code = pack_pulse_state(lacuna_code, clearance_code);
    pulse.trigger_code = trigger_code;
    pulse.headroom_q7 = state.resource_bound.headroom_q7;
    pulse.deficit_q7 = state.resource_bound.deficit_q7;
    pulse.conflict_q7 = peak_conflict_q7.min(Q7_MAX);
    pulse.residual_q7 = emitted_residual_q7.min(Q7_MAX);
    pulse.egress_blocked_mask = ensemble.drop_res.egress_blocked_mask;
    pulse.pulse_flags = pulse_flags;
    pulse.verified_link_count = seams.verified_count;
    pulse.bridged_link_count = seams.bridged_count;
    pulse.latent_echo_count = seams.echo_count;
    pulse.budget_remaining = budget.remaining();
    pulse.confidence_q7 = peak_confidence_q7.min(Q7_UNIT);
    pulse.action_clearance_count = seams.action_clearances;
    pulse.commit_clearance_count = seams.commit_clearances;

    KernelDecision {
        pulse,
        ensemble,
        seams,
        turn_taint_vetoed,
        early_calm_return: false,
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
    use crate::invariants::{LANE_FLAG_BYPASS_OK, PORT_ROLE_ANCHOR};
    use crate::topology::{LaneSpec, PortSpec};
    use liminika_liminal::RESTRICT_PINNED;

    #[test]
    fn calm_early_return_and_fault_fail_closed_work_in_single_path() {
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
            resonance: ResonancePolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0, 0),
            seam_policy: SeamPolicy::with_egress_triad(),
            step_budget_limit: 4,
            max_k: 4,
        };
        let mut state = KernelState::new(8_192, 0);
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::new(1, 1, 2, 0);
        input.load_sample_q15 = 8_192;
        input.observations[0].lacuna_code = Lacuna::Interior.code();
        input.observations[0].confidence_q7 = 100;

        let calm = step_kernel(&topo, &policy, &mut state, &input);
        assert!(calm.early_calm_return);
        assert!(calm.pulse.validate_invariants());
        assert_eq!(calm.ensemble.ensemble_k, 1);

        input.external_fault = true;
        let fault = step_kernel(&topo, &policy, &mut state, &input);
        assert!(fault.pulse.is_fault());
        assert_eq!(fault.ensemble.ensemble_k, 0);
    }

    #[test]
    fn kernel_state_from_verified_parts_roundtrips_and_rejects_invalid_state() {
        let spec = PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32);
        let mut live = KernelState::new(8_192, 4);
        live.epoch_id = LogicalEpoch::new(42);
        live.prev_active_mask = 0b0101;
        live.resource_bound.observe_load(spec, 30_000, false);
        live.residual_trace.deposit(50);

        let restored = KernelState::from_verified_parts(
            live.epoch_id,
            live.resource_bound,
            live.residual_trace,
            live.prev_active_mask,
        )
        .unwrap();
        assert_eq!(restored, live);

        // Fault-latched bound with non-zero headroom must fail closed.
        let mut bad_bound = live.resource_bound;
        bad_bound.status_flags |= crate::invariants::BOUND_FLAG_FAULT;
        bad_bound.headroom_q7 = 10;
        assert!(
            KernelState::from_verified_parts(
                LogicalEpoch::new(1),
                bad_bound,
                live.residual_trace,
                0
            )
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
                0
            )
            .is_none()
        );

        // Trace level < floor must fail closed.
        let mut bad_trace = live.residual_trace;
        bad_trace.floor_q7 = 60;
        bad_trace.level_q7 = 10;
        assert!(
            KernelState::from_verified_parts(
                LogicalEpoch::new(1),
                live.resource_bound,
                bad_trace,
                0
            )
            .is_none()
        );

        // Non-zero reserved member fails validation.
        let mut bad_reserved = live;
        bad_reserved.reserved = 1;
        assert!(!bad_reserved.is_valid());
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
            resonance: ResonancePolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0, 0),
            seam_policy: SeamPolicy::with_egress_triad(),
            step_budget_limit: 4,
            max_k: 4,
        };
        let mut state = KernelState::new(0, 0);
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::new(1, 1, 2, 0);
        input.load_sample_q15 = Q15_UNIT;
        input.observations[0].lacuna_code = Lacuna::Interior.code();
        input.observations[0].confidence_q7 = 100;

        let dec = step_kernel(&topo, &policy, &mut state, &input);
        assert_eq!(dec.pulse.pressure_delta_q15, i16::MAX);
    }
}
