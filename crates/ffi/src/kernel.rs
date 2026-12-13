// name: crates/ffi/src/kernel.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Category 2: Single-path spatial kernel C-ABI exports (`lmnk_topology_validate`,
//! `lmnk_kernel_state_init`, `lmnk_kernel_step`).

use core::mem::size_of;

use liminika_kernel::{
    KERNEL_MODE_RESIDUAL, KERNEL_MODE_STRICT, KernelInput, KernelMode, KernelPolicy, KernelState,
    MAX_LANES, ResidualPolicy, SpaceTopology, ValidatedTopologyRef, step_kernel_validated,
};
use liminika_liminal::{BoundaryPulse, MAX_PORTS, Q7_MAX, Q15_UNIT};

use crate::types::{
    LMNK_DECISION_FLAG_BYPASS_OK, LMNK_DECISION_FLAG_EARLY_NOMINAL_RETURN,
    LMNK_DECISION_FLAG_TURN_TAINT_VETOED, LMNK_ERR_INVALID_ARGUMENT, LMNK_ERR_INVALID_STATE,
    LMNK_ERR_TOPOLOGY_INVALID, LMNK_OK, LmnkKernelPolicy, LmnkKernelStepDecision,
    LmnkKernelStepParams, LmnkStatus,
};
use crate::{ffi_guard, ptr_util, validate_struct_size};

fn decode_kernel_policy(raw: &LmnkKernelPolicy) -> Result<KernelPolicy, LmnkStatus> {
    validate_struct_size::<LmnkKernelPolicy>(raw.struct_size)?;
    if raw.reserved != [0; 3] {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    let mode = match raw.residual.mode {
        KERNEL_MODE_STRICT => KernelMode::Strict,
        KERNEL_MODE_RESIDUAL => KernelMode::Residual,
        _ => return Err(LMNK_ERR_INVALID_ARGUMENT),
    };
    let residual = ResidualPolicy::new(
        mode,
        raw.residual.decay_shift,
        raw.residual.emit_cost_q7,
        raw.residual.floor_q7,
    );
    let mut c = 0usize;
    while c < raw.junction_policy.tag_clauses.len() {
        if !raw.junction_policy.tag_clauses[c].is_valid() {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }
        c += 1;
    }
    let policy = KernelPolicy {
        bound_spec: raw.bound_spec,
        residual,
        contact_lens: raw.contact_lens,
        junction_policy: raw.junction_policy,
        step_budget_limit: raw.step_budget_limit,
    };
    if !policy.is_valid() {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    Ok(policy)
}

/// Validates a 216-byte [`SpaceTopology`] fail-closed across port counts, masks, flags, lanes,
/// and TCAM clauses.
///
/// # Safety
/// `topology` must either be `NULL` (rejected fail-closed) or point to valid, aligned
/// [`SpaceTopology`] storage.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_topology_validate(topology: *const SpaceTopology) -> LmnkStatus {
    ffi_guard(|| {
        // SAFETY: `read_ref` validates non-null and alignment; caller guarantees valid storage.
        let topo = match unsafe { ptr_util::read_ref(topology) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        match topo.validate() {
            Ok(()) => LMNK_OK,
            Err(_) => LMNK_ERR_TOPOLOGY_INVALID,
        }
    })
}

/// Initializes a clean full-headroom 20-byte [`KernelState`] seeded at `initial_load_q15`
/// (`0..=32768`) and `residual_floor_q7` (`0..=127`).
///
/// # Safety
/// `state_out` must either be `NULL` (rejected fail-closed) or point to valid, aligned writable
/// [`KernelState`] storage.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_kernel_state_init(
    initial_load_q15: u16,
    residual_floor_q7: u8,
    state_out: *mut KernelState,
) -> LmnkStatus {
    ffi_guard(|| {
        if let Err(code) = ptr_util::check_ptr_align(state_out) {
            return code;
        }
        if initial_load_q15 > Q15_UNIT || residual_floor_q7 > Q7_MAX {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        // SAFETY: Non-null and alignment checked above; caller guarantees exclusive writable
        // storage for `KernelState` (prior initialization is not required).
        match unsafe {
            ptr_util::write_out(
                state_out,
                KernelState::new(initial_load_q15, residual_floor_q7),
            )
        } {
            Ok(()) => LMNK_OK,
            Err(code) => code,
        }
    })
}

/// Executes one single-path `Lv.1` arbitration step (`step_kernel`), mutating `state_inout` in
/// place and emitting a 64-byte (`align(64)`) [`BoundaryPulse`] into `pulse_out`.
///
/// `decision_out` is optional (`NULL` permitted); when non-`NULL`, caller must initialize
/// `decision_out->struct_size = sizeof(lmnk_kernel_step_decision_t)` (`24`).
///
/// # Safety
/// Every non-null pointer must satisfy its type's alignment and point to valid initialized
/// storage for the duration of the call without mutable aliasing.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_kernel_step(
    topology: *const SpaceTopology,
    policy: *const LmnkKernelPolicy,
    state_inout: *mut KernelState,
    params: *const LmnkKernelStepParams,
    pulse_out: *mut BoundaryPulse,
    decision_out: *mut LmnkKernelStepDecision,
) -> LmnkStatus {
    ffi_guard(|| {
        if let Err(code) = ptr_util::check_ptr_align(topology) {
            return code;
        }
        if let Err(code) = ptr_util::check_ptr_align(policy) {
            return code;
        }
        if let Err(code) = ptr_util::check_ptr_align(state_inout) {
            return code;
        }
        if let Err(code) = ptr_util::check_ptr_align(params) {
            return code;
        }
        if let Err(code) = ptr_util::check_ptr_align(pulse_out) {
            return code;
        }
        if !decision_out.is_null()
            && let Err(code) = ptr_util::check_ptr_align(decision_out)
        {
            return code;
        }

        let topo_r = (topology.addr(), size_of::<SpaceTopology>());
        let policy_r = (policy.addr(), size_of::<LmnkKernelPolicy>());
        let state_r = (state_inout.addr(), size_of::<KernelState>());
        let params_r = (params.addr(), size_of::<LmnkKernelStepParams>());
        let pulse_r = (pulse_out.addr(), size_of::<BoundaryPulse>());
        let dec_r = if decision_out.is_null() {
            (0usize, 0usize)
        } else {
            (decision_out.addr(), size_of::<LmnkKernelStepDecision>())
        };
        if ptr_util::ranges_overlap(state_r.0, state_r.1, topo_r.0, topo_r.1)
            || ptr_util::ranges_overlap(state_r.0, state_r.1, policy_r.0, policy_r.1)
            || ptr_util::ranges_overlap(state_r.0, state_r.1, params_r.0, params_r.1)
            || ptr_util::ranges_overlap(state_r.0, state_r.1, pulse_r.0, pulse_r.1)
            || ptr_util::ranges_overlap(state_r.0, state_r.1, dec_r.0, dec_r.1)
            || ptr_util::ranges_overlap(pulse_r.0, pulse_r.1, topo_r.0, topo_r.1)
            || ptr_util::ranges_overlap(pulse_r.0, pulse_r.1, policy_r.0, policy_r.1)
            || ptr_util::ranges_overlap(pulse_r.0, pulse_r.1, params_r.0, params_r.1)
            || ptr_util::ranges_overlap(pulse_r.0, pulse_r.1, dec_r.0, dec_r.1)
            || ptr_util::ranges_overlap(dec_r.0, dec_r.1, topo_r.0, topo_r.1)
            || ptr_util::ranges_overlap(dec_r.0, dec_r.1, policy_r.0, policy_r.1)
            || ptr_util::ranges_overlap(dec_r.0, dec_r.1, params_r.0, params_r.1)
        {
            return LMNK_ERR_INVALID_ARGUMENT;
        }

        if !decision_out.is_null() {
            // SAFETY: Non-null, alignment, and disjointness verified above; reads only the leading
            // `struct_size` member initialized by caller.
            let dec_size = match unsafe { ptr_util::read_leading_struct_size(decision_out) } {
                Ok(v) => v,
                Err(code) => return code,
            };
            if let Err(code) = validate_struct_size::<LmnkKernelStepDecision>(dec_size) {
                return code;
            }
        }
        // SAFETY: Non-null, alignment, and disjointness verified above; reads only leading
        // `struct_size` before forming `&LmnkKernelPolicy` so undersized caller structs fail
        // closed without out-of-bounds dereference.
        let policy_size = match unsafe { ptr_util::read_leading_struct_size(policy) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if let Err(code) = validate_struct_size::<LmnkKernelPolicy>(policy_size) {
            return code;
        }
        // SAFETY: Non-null, alignment, and disjointness verified above; reads only leading
        // `struct_size` before forming `&LmnkKernelStepParams` so undersized caller structs fail
        // closed without out-of-bounds dereference.
        let params_size = match unsafe { ptr_util::read_leading_struct_size(params) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if let Err(code) = validate_struct_size::<LmnkKernelStepParams>(params_size) {
            return code;
        }

        // SAFETY: Non-null, alignment, and disjointness from mutable outputs verified above.
        let topo = match unsafe { ptr_util::read_ref(topology) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        // SAFETY: Non-null, alignment, exact `struct_size`, and disjointness verified above.
        let raw_policy = match unsafe { ptr_util::read_ref(policy) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        // SAFETY: Non-null, alignment, and disjointness from all other pointers verified above.
        let state = match unsafe { ptr_util::read_mut(state_inout) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        // SAFETY: Non-null, alignment, exact `struct_size`, and disjointness verified above.
        let step_params = match unsafe { ptr_util::read_ref(params) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if step_params.reserved != 0
            || step_params.external_fault > 1
            || step_params.load_sample_q15 > Q15_UNIT
        {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        let mut l = 0usize;
        while l < MAX_LANES {
            if step_params.lane_scores_q7[l] > Q7_MAX {
                return LMNK_ERR_INVALID_ARGUMENT;
            }
            l += 1;
        }
        let mut p = 0usize;
        while p < MAX_PORTS {
            if step_params.observations[p].reserved != 0 {
                return LMNK_ERR_INVALID_ARGUMENT;
            }
            p += 1;
        }
        let Ok(validated_topo) = ValidatedTopologyRef::try_from_ref(topo) else {
            return LMNK_ERR_TOPOLOGY_INVALID;
        };
        let decoded_policy = match decode_kernel_policy(raw_policy) {
            Ok(p) => p,
            Err(code) => return code,
        };
        if !state.is_valid() {
            return LMNK_ERR_INVALID_STATE;
        }
        if !step_params
            .scope
            .is_valid(validated_topo.inner().valid_port_mask)
        {
            return LMNK_ERR_INVALID_ARGUMENT;
        }

        let input = KernelInput {
            scope: step_params.scope,
            observations: step_params.observations,
            load_sample_q15: step_params.load_sample_q15,
            external_fault: step_params.external_fault != 0,
            lane_scores_q7: step_params.lane_scores_q7,
        };
        let decision = step_kernel_validated(validated_topo, &decoded_policy, state, &input);
        // SAFETY: Non-null, alignment, and disjointness verified above; `write_out` writes without
        // requiring prior initialization of `pulse_out`.
        if let Err(code) = unsafe { ptr_util::write_out(pulse_out, decision.pulse) } {
            return code;
        }
        if !decision_out.is_null() {
            let mut decision_flags = 0u8;
            if decision.early_nominal_return {
                decision_flags |= LMNK_DECISION_FLAG_EARLY_NOMINAL_RETURN;
            }
            if decision.turn_taint_vetoed {
                decision_flags |= LMNK_DECISION_FLAG_TURN_TAINT_VETOED;
            }
            if decision.lane.bypass_ok {
                decision_flags |= LMNK_DECISION_FLAG_BYPASS_OK;
            }
            let dec_val = LmnkKernelStepDecision {
                struct_size: size_of::<LmnkKernelStepDecision>() as u32,
                resolved_port_mask: decision.lane.drop_res.resolved_mask,
                dropped_port_mask: decision.lane.drop_res.dropped_mask,
                egress_blocked_mask: decision.lane.drop_res.egress_blocked_mask,
                candidate_mask: decision.lane.candidate_mask,
                primary_lane: decision.lane.primary_lane,
                active_lane_mask: decision.lane.active_lane_mask,
                decision_flags,
                emitted_residual_q7: decision.emitted_residual_q7,
                budget_remaining: decision.budget_remaining,
                junction_link_count: decision.junctions.link_count,
                junction_vetoed_pairs: decision.junctions.vetoed_pairs,
                action_clearance_count: decision.junctions.action_clearances,
                commit_clearance_count: decision.junctions.commit_clearances,
                reserved: [0; 3],
            };
            // SAFETY: Non-null, alignment, and disjointness verified above; `write_out` writes
            // without requiring prior initialization of tail members.
            if let Err(code) = unsafe { ptr_util::write_out(decision_out, dec_val) } {
                return code;
            }
        }
        LMNK_OK
    })
}
