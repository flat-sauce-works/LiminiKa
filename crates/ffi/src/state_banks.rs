// name: crates/ffi/src/state_banks.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Category 4: Zero-copy in-place fixed-capacity state-bank C-ABI exports
//! (`lmnk_trace_bank_step`, `lmnk_bound_bank_observe`, `lmnk_pending_map_step`).

use core::mem::size_of;

use liminika_core::{
    BoundSummary, NO_SLOT_INDEX, TraceDeposit, TraceSlot, bound_slice_observe_in_place,
    bound_slice_summary, pending_slots_len, pending_slots_probe_actual,
    pending_slots_retain_predicted, pending_slots_tick_decay, pending_slots_validate,
    trace_slots_counts, trace_slots_decay_all, trace_slots_deposit, trace_slots_recall_and_consume,
    trace_slots_validate,
};
use liminika_kernel::{
    ChannelFace, DECAY_SHIFT_MAX, JUNCTION_POLARITY_ACTUAL, JUNCTION_POLARITY_PREDICTED,
    JunctionMatchInfo, PhysicalBoundSpec, ResourceBound,
};
use liminika_liminal::{
    Actual, LogicalEpoch, POLICY_TAG_EGRESS_SINK, POLICY_TAG_KNOWN_MASK, PolicyTag, Predicted,
    Q7_MAX, Q15_UNIT, RESTRICT_KNOWN_MASK, RESTRICT_UPWARD_TAINT_MASK, TemporalKind,
};

use crate::types::{
    LMNK_BOUND_BANK_MAX_AXES, LMNK_BOUND_OP_INIT, LMNK_BOUND_OP_OBSERVE,
    LMNK_ERR_CAPACITY_EXHAUSTED, LMNK_ERR_INVALID_ARGUMENT, LMNK_ERR_INVALID_STATE, LMNK_OK,
    LMNK_PENDING_MAP_CAPACITY, LMNK_PENDING_OP_DECAY, LMNK_PENDING_OP_INIT, LMNK_PENDING_OP_PROBE,
    LMNK_PENDING_OP_RETAIN, LMNK_TRACE_BANK_CAPACITY, LMNK_TRACE_OP_DECAY, LMNK_TRACE_OP_DEPOSIT,
    LMNK_TRACE_OP_INIT, LMNK_TRACE_OP_RECALL, LmnkBoundBank, LmnkBoundBankObserveParams,
    LmnkPendingMap, LmnkPendingMapStepParams, LmnkPendingMapStepResult, LmnkPendingSlot,
    LmnkStatus, LmnkTraceBank, LmnkTraceBankStepParams, LmnkTraceBankStepResult,
};
use crate::{ffi_guard, ptr_util, validate_struct_size};

// ===================================================================
// 1. TraceBank<16> (`lmnk_trace_bank_step`)
// ===================================================================

/// Executes one `INIT`, `DEPOSIT`, `RECALL`, or `DECAY` step directly in place on a
/// caller-owned 256-byte [`LmnkTraceBank`] (`0 alloc`, `0 float`, `0` full-bank copy).
///
/// # Safety
/// Every pointer must either be `NULL` (rejected fail-closed) or point to valid, aligned
/// initialized storage for the duration of the call without mutable aliasing.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_trace_bank_step(
    bank_inout: *mut LmnkTraceBank,
    params: *const LmnkTraceBankStepParams,
    result_out: *mut LmnkTraceBankStepResult,
) -> LmnkStatus {
    ffi_guard(|| {
        if let Err(code) = ptr_util::check_ptr_align(bank_inout) {
            return code;
        }
        if let Err(code) = ptr_util::check_ptr_align(params) {
            return code;
        }
        if let Err(code) = ptr_util::check_ptr_align(result_out) {
            return code;
        }
        if ptr_util::ranges_overlap(
            bank_inout.addr(),
            size_of::<LmnkTraceBank>(),
            params.addr(),
            size_of::<LmnkTraceBankStepParams>(),
        ) || ptr_util::ranges_overlap(
            bank_inout.addr(),
            size_of::<LmnkTraceBank>(),
            result_out.addr(),
            size_of::<LmnkTraceBankStepResult>(),
        ) || ptr_util::ranges_overlap(
            result_out.addr(),
            size_of::<LmnkTraceBankStepResult>(),
            params.addr(),
            size_of::<LmnkTraceBankStepParams>(),
        ) {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        // SAFETY: Non-null, alignment, and disjointness verified above; reads only leading
        // `struct_size` before forming `&LmnkTraceBankStepParams` so undersized caller structs
        // fail closed without out-of-bounds dereference.
        let params_size = match unsafe { ptr_util::read_leading_struct_size(params) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if let Err(code) = validate_struct_size::<LmnkTraceBankStepParams>(params_size) {
            return code;
        }
        // SAFETY: Non-null, alignment, and disjointness verified above; reads only leading
        // `struct_size` initialized by caller.
        let res_size = match unsafe { ptr_util::read_leading_struct_size(result_out) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if let Err(code) = validate_struct_size::<LmnkTraceBankStepResult>(res_size) {
            return code;
        }
        // SAFETY: Non-null, alignment, exact `struct_size`, and disjointness verified above.
        let p = match unsafe { ptr_util::read_ref(params) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if p.reserved != [0; 3] {
            return LMNK_ERR_INVALID_ARGUMENT;
        }

        let mut out = LmnkTraceBankStepResult {
            struct_size: size_of::<LmnkTraceBankStepResult>() as u32,
            id: 0,
            slot_index: NO_SLOT_INDEX,
            active_count: 0,
            pinned_count: 0,
            reclaimed_count: 0,
            found: 0,
            emitted_q7: 0,
            matched_bands: 0,
            policy_tag: 0,
            restrict_mask: 0,
            reserved: [0; 3],
        };

        if p.op == LMNK_TRACE_OP_INIT {
            let init_bank = LmnkTraceBank {
                slots: [TraceSlot::empty(); LMNK_TRACE_BANK_CAPACITY],
            };
            // SAFETY: Non-null, alignment, and disjointness verified above; `write_out` avoids
            // forming `&mut` over uninitialized `bank_inout` during `INIT`.
            if let Err(code) = unsafe { ptr_util::write_out(bank_inout, init_bank) } {
                return code;
            }
            // SAFETY: Non-null, alignment, and disjointness verified above; `write_out` avoids
            // forming `&mut` over uninitialized tail members of `result_out`.
            return match unsafe { ptr_util::write_out(result_out, out) } {
                Ok(()) => LMNK_OK,
                Err(code) => code,
            };
        }

        match p.op {
            LMNK_TRACE_OP_DEPOSIT => {
                if (p.policy_tag & !POLICY_TAG_KNOWN_MASK) != 0
                    || (p.restrict_mask & !RESTRICT_KNOWN_MASK) != 0
                    || p.amount_q7 > Q7_MAX
                    || p.floor_q7 > Q7_MAX
                {
                    return LMNK_ERR_INVALID_ARGUMENT;
                }
                // SAFETY: Non-null, alignment, disjointness, and valid DEPOSIT arguments verified
                // above; DEPOSIT requires an initialized `LmnkTraceBank`.
                let bank_pod = match unsafe { ptr_util::read_mut(bank_inout) } {
                    Ok(v) => v,
                    Err(code) => return code,
                };
                if !trace_slots_validate(&bank_pod.slots) {
                    return LMNK_ERR_INVALID_STATE;
                }
                let deposit = TraceDeposit {
                    id: p.id,
                    locality_sig: p.locality_sig,
                    policy_tag: PolicyTag::new(p.policy_tag),
                    restrict_mask: p.restrict_mask,
                    amount_q7: p.amount_q7,
                    floor_q7: p.floor_q7,
                };
                let Some(idx) = trace_slots_deposit(&mut bank_pod.slots, deposit) else {
                    return LMNK_ERR_CAPACITY_EXHAUSTED;
                };
                let (active, pinned) = trace_slots_counts(&bank_pod.slots);
                out.id = p.id;
                out.slot_index = idx as u16;
                out.active_count = active as u16;
                out.pinned_count = pinned as u16;
                out.found = 1;
            }
            LMNK_TRACE_OP_RECALL => {
                if p.threshold_q7 > Q7_MAX
                    || p.emit_cost_q7 > Q7_MAX
                    || (p.forbid_tags & !POLICY_TAG_KNOWN_MASK) != 0
                    || (p.forbid_restrict & !RESTRICT_KNOWN_MASK) != 0
                {
                    return LMNK_ERR_INVALID_ARGUMENT;
                }
                // SAFETY: Non-null, alignment, disjointness, and valid RECALL arguments verified
                // above; RECALL requires an initialized `LmnkTraceBank`.
                let bank_pod = match unsafe { ptr_util::read_mut(bank_inout) } {
                    Ok(v) => v,
                    Err(code) => return code,
                };
                if !trace_slots_validate(&bank_pod.slots) {
                    return LMNK_ERR_INVALID_STATE;
                }
                if let Some(hit) = trace_slots_recall_and_consume(
                    &mut bank_pod.slots,
                    p.locality_sig,
                    p.sig_band_mask,
                    p.threshold_q7,
                    p.emit_cost_q7,
                    p.forbid_tags,
                    p.forbid_restrict,
                ) {
                    out.id = hit.id;
                    out.slot_index = hit.slot_index as u16;
                    out.found = 1;
                    out.emitted_q7 = hit.emitted_q7;
                    out.matched_bands = hit.matched_bands;
                    out.policy_tag = hit.policy_tag.raw();
                    out.restrict_mask = hit.restrict_mask;
                }
                let (active, pinned) = trace_slots_counts(&bank_pod.slots);
                out.active_count = active as u16;
                out.pinned_count = pinned as u16;
            }
            LMNK_TRACE_OP_DECAY => {
                if p.decay_shift == 0 || p.decay_shift > DECAY_SHIFT_MAX {
                    return LMNK_ERR_INVALID_ARGUMENT;
                }
                // SAFETY: Non-null, alignment, disjointness, and valid DECAY arguments
                // verified above; DECAY requires an initialized `LmnkTraceBank`.
                let bank_pod = match unsafe { ptr_util::read_mut(bank_inout) } {
                    Ok(v) => v,
                    Err(code) => return code,
                };
                if !trace_slots_validate(&bank_pod.slots) {
                    return LMNK_ERR_INVALID_STATE;
                }
                let reclaimed = trace_slots_decay_all(&mut bank_pod.slots, p.decay_shift);
                let (active, pinned) = trace_slots_counts(&bank_pod.slots);
                out.active_count = active as u16;
                out.pinned_count = pinned as u16;
                out.reclaimed_count = reclaimed as u16;
            }
            _ => return LMNK_ERR_INVALID_ARGUMENT,
        }
        // SAFETY: Non-null, alignment, and disjointness verified above; `write_out` writes the
        // complete result struct without requiring prior tail initialization.
        match unsafe { ptr_util::write_out(result_out, out) } {
            Ok(()) => LMNK_OK,
            Err(code) => code,
        }
    })
}

// ===================================================================
// 2. BoundBank<1..=8> (`lmnk_bound_bank_observe`)
// ===================================================================

const ZERO_BOUND_SPEC: PhysicalBoundSpec = PhysicalBoundSpec {
    ceiling_q15: 0,
    floor_q15: 0,
    ema_shift: 0,
    recovery_q7: 0,
    min_headroom_q7: 0,
    reserved: 0,
};

const ZERO_RESOURCE_BOUND: ResourceBound = ResourceBound {
    baseline_q15: 0,
    headroom_q7: 0,
    deficit_q7: 0,
    status_flags: 0,
    reserved: [0; 3],
};

/// Executes `INIT` or `OBSERVE` directly in place on a caller-owned 132-byte multi-axis
/// [`LmnkBoundBank`] (`1..=8` axes) and emits the folded 8-byte [`BoundSummary`] (`0 alloc`,
/// `0 float`, `0` full-bank copy).
///
/// # Safety
/// Every pointer must either be `NULL` (rejected fail-closed) or point to valid, aligned
/// initialized storage for the duration of the call without mutable aliasing.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_bound_bank_observe(
    bank_inout: *mut LmnkBoundBank,
    params: *const LmnkBoundBankObserveParams,
    summary_out: *mut BoundSummary,
) -> LmnkStatus {
    ffi_guard(|| {
        if let Err(code) = ptr_util::check_ptr_align(bank_inout) {
            return code;
        }
        if let Err(code) = ptr_util::check_ptr_align(params) {
            return code;
        }
        if let Err(code) = ptr_util::check_ptr_align(summary_out) {
            return code;
        }
        if ptr_util::ranges_overlap(
            bank_inout.addr(),
            size_of::<LmnkBoundBank>(),
            params.addr(),
            size_of::<LmnkBoundBankObserveParams>(),
        ) || ptr_util::ranges_overlap(
            bank_inout.addr(),
            size_of::<LmnkBoundBank>(),
            summary_out.addr(),
            size_of::<BoundSummary>(),
        ) || ptr_util::ranges_overlap(
            summary_out.addr(),
            size_of::<BoundSummary>(),
            params.addr(),
            size_of::<LmnkBoundBankObserveParams>(),
        ) {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        // SAFETY: Non-null, alignment, and disjointness verified above; reads only leading
        // `struct_size` before forming `&LmnkBoundBankObserveParams` so undersized caller structs
        // fail closed without out-of-bounds dereference.
        let params_size = match unsafe { ptr_util::read_leading_struct_size(params) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if let Err(code) = validate_struct_size::<LmnkBoundBankObserveParams>(params_size) {
            return code;
        }
        // SAFETY: Non-null, alignment, exact `struct_size`, and disjointness verified above.
        let p = match unsafe { ptr_util::read_ref(params) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if p.reserved != [0; 3] || p.reserved_tail != [0; 3] {
            return LMNK_ERR_INVALID_ARGUMENT;
        }

        let summary_res = match p.op {
            LMNK_BOUND_OP_INIT => {
                let n = p.axis_count as usize;
                if n == 0 || n > LMNK_BOUND_BANK_MAX_AXES || p.fault_mask != 0 {
                    return LMNK_ERR_INVALID_ARGUMENT;
                }
                let mut init_pod = LmnkBoundBank {
                    axis_count: p.axis_count,
                    reserved: [0; 3],
                    specs: [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES],
                    bounds: [ZERO_RESOURCE_BOUND; LMNK_BOUND_BANK_MAX_AXES],
                };
                let mut i = 0usize;
                while i < n {
                    if !p.specs[i].is_valid() || p.samples_q15[i] > Q15_UNIT {
                        return LMNK_ERR_INVALID_ARGUMENT;
                    }
                    init_pod.specs[i] = p.specs[i];
                    init_pod.bounds[i] = ResourceBound::new(p.samples_q15[i]);
                    i += 1;
                }
                while i < LMNK_BOUND_BANK_MAX_AXES {
                    if p.specs[i] != ZERO_BOUND_SPEC || p.samples_q15[i] != 0 {
                        return LMNK_ERR_INVALID_ARGUMENT;
                    }
                    i += 1;
                }
                let summary = bound_slice_summary(&init_pod.specs[..n], &init_pod.bounds[..n]);
                // SAFETY: Non-null, alignment, and disjointness verified above; `write_out`
                // avoids forming `&mut` over uninitialized `bank_inout` during `INIT`.
                if let Err(code) = unsafe { ptr_util::write_out(bank_inout, init_pod) } {
                    return code;
                }
                Ok(summary)
            }
            LMNK_BOUND_OP_OBSERVE => {
                // SAFETY: Non-null, alignment, and disjointness verified above; `OBSERVE` requires
                // an initialized `LmnkBoundBank`.
                let bank_pod = match unsafe { ptr_util::read_mut(bank_inout) } {
                    Ok(v) => v,
                    Err(code) => return code,
                };
                let n = bank_pod.axis_count as usize;
                if bank_pod.reserved != [0; 3] || n == 0 || n > LMNK_BOUND_BANK_MAX_AXES {
                    return LMNK_ERR_INVALID_STATE;
                }
                if p.axis_count != bank_pod.axis_count {
                    return LMNK_ERR_INVALID_ARGUMENT;
                }
                let valid_fault_mask = if n == LMNK_BOUND_BANK_MAX_AXES {
                    u8::MAX
                } else {
                    (1u8 << n) - 1
                };
                if (p.fault_mask & !valid_fault_mask) != 0 {
                    return LMNK_ERR_INVALID_ARGUMENT;
                }
                let mut i = 0usize;
                while i < n {
                    if p.samples_q15[i] > Q15_UNIT {
                        return LMNK_ERR_INVALID_ARGUMENT;
                    }
                    if !bank_pod.specs[i].is_valid() || !bank_pod.bounds[i].is_valid() {
                        return LMNK_ERR_INVALID_STATE;
                    }
                    i += 1;
                }
                while i < LMNK_BOUND_BANK_MAX_AXES {
                    if p.samples_q15[i] != 0 {
                        return LMNK_ERR_INVALID_ARGUMENT;
                    }
                    if bank_pod.specs[i] != ZERO_BOUND_SPEC
                        || bank_pod.bounds[i] != ZERO_RESOURCE_BOUND
                    {
                        return LMNK_ERR_INVALID_STATE;
                    }
                    i += 1;
                }
                match bound_slice_observe_in_place(
                    &bank_pod.specs[..n],
                    &mut bank_pod.bounds[..n],
                    &p.samples_q15[..n],
                    p.fault_mask,
                ) {
                    Some(summary) => Ok(summary),
                    None => Err(LMNK_ERR_INVALID_ARGUMENT),
                }
            }
            _ => Err(LMNK_ERR_INVALID_ARGUMENT),
        };

        match summary_res {
            Ok(summary) => {
                // SAFETY: Non-null, alignment, and disjointness verified above; `write_out` avoids
                // forming `&mut` over uninitialized `summary_out`.
                match unsafe { ptr_util::write_out(summary_out, summary) } {
                    Ok(()) => LMNK_OK,
                    Err(code) => code,
                }
            }
            Err(code) => code,
        }
    })
}

// ===================================================================
// 3. PendingMap<16> (`lmnk_pending_map_step`)
// ===================================================================

/// Executes one `INIT`, `RETAIN`, `PROBE`, or `DECAY` step directly in place on a caller-owned
/// 512-byte [`LmnkPendingMap`] (`0 alloc`, `0 float`, `0` full-map copy).
///
/// # Safety
/// Every pointer must either be `NULL` (rejected fail-closed) or point to valid, aligned
/// initialized storage for the duration of the call without mutable aliasing.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_pending_map_step(
    map_inout: *mut LmnkPendingMap,
    params: *const LmnkPendingMapStepParams,
    result_out: *mut LmnkPendingMapStepResult,
) -> LmnkStatus {
    ffi_guard(|| {
        if let Err(code) = ptr_util::check_ptr_align(map_inout) {
            return code;
        }
        if let Err(code) = ptr_util::check_ptr_align(params) {
            return code;
        }
        if let Err(code) = ptr_util::check_ptr_align(result_out) {
            return code;
        }
        if ptr_util::ranges_overlap(
            map_inout.addr(),
            size_of::<LmnkPendingMap>(),
            params.addr(),
            size_of::<LmnkPendingMapStepParams>(),
        ) || ptr_util::ranges_overlap(
            map_inout.addr(),
            size_of::<LmnkPendingMap>(),
            result_out.addr(),
            size_of::<LmnkPendingMapStepResult>(),
        ) || ptr_util::ranges_overlap(
            result_out.addr(),
            size_of::<LmnkPendingMapStepResult>(),
            params.addr(),
            size_of::<LmnkPendingMapStepParams>(),
        ) {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        // SAFETY: Non-null, alignment, and disjointness verified above; reads only leading
        // `struct_size` before forming `&LmnkPendingMapStepParams` so undersized caller structs
        // fail closed without out-of-bounds dereference.
        let params_size = match unsafe { ptr_util::read_leading_struct_size(params) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if let Err(code) = validate_struct_size::<LmnkPendingMapStepParams>(params_size) {
            return code;
        }
        // SAFETY: Non-null, alignment, and disjointness verified above; reads only leading
        // `struct_size` initialized by caller.
        let res_size = match unsafe { ptr_util::read_leading_struct_size(result_out) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if let Err(code) = validate_struct_size::<LmnkPendingMapStepResult>(res_size) {
            return code;
        }
        // SAFETY: Non-null, alignment, exact `struct_size`, and disjointness verified above.
        let p = match unsafe { ptr_util::read_ref(params) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if p.reserved != [0; 3] {
            return LMNK_ERR_INVALID_ARGUMENT;
        }

        let mut out = LmnkPendingMapStepResult {
            struct_size: size_of::<LmnkPendingMapStepResult>() as u32,
            match_info: JunctionMatchInfo::empty(),
            created_epoch: 0,
            active_count: 0,
            reclaimed_count: 0,
            found: 0,
            retained: 0,
            remaining_energy_q7: 0,
            reserved: 0,
        };

        if p.op == LMNK_PENDING_OP_INIT {
            let init_map = LmnkPendingMap {
                slots: [LmnkPendingSlot::empty(); LMNK_PENDING_MAP_CAPACITY],
            };
            // SAFETY: Non-null, alignment, and disjointness verified above; `write_out` avoids
            // forming `&mut` over uninitialized `map_inout` during `INIT`.
            if let Err(code) = unsafe { ptr_util::write_out(map_inout, init_map) } {
                return code;
            }
            // SAFETY: Non-null, alignment, and disjointness verified above; `write_out` avoids
            // forming `&mut` over uninitialized tail members of `result_out`.
            return match unsafe { ptr_util::write_out(result_out, out) } {
                Ok(()) => LMNK_OK,
                Err(code) => code,
            };
        }

        match p.op {
            LMNK_PENDING_OP_RETAIN => {
                if p.face.polarity != JUNCTION_POLARITY_PREDICTED
                    || p.face.policy_tag.has_any(POLICY_TAG_EGRESS_SINK)
                {
                    return LMNK_ERR_INVALID_ARGUMENT;
                }
                let Some(pred) = ChannelFace::<Predicted>::from_raw_verified(p.face) else {
                    return LMNK_ERR_INVALID_ARGUMENT;
                };
                // SAFETY: Non-null, alignment, disjointness, and valid RETAIN arguments verified
                // above; RETAIN requires an initialized `LmnkPendingMap`.
                let map_pod = match unsafe { ptr_util::read_mut(map_inout) } {
                    Ok(v) => v,
                    Err(code) => return code,
                };
                if !pending_slots_validate(&map_pod.slots) {
                    return LMNK_ERR_INVALID_STATE;
                }
                let retained = pending_slots_retain_predicted(
                    &mut map_pod.slots,
                    pred,
                    LogicalEpoch::new(p.epoch_id),
                );
                out.active_count = pending_slots_len(&map_pod.slots) as u16;
                out.retained = u8::from(retained);
            }
            LMNK_PENDING_OP_PROBE => {
                let Some(temporal_kind) = TemporalKind::from_code(p.face.temporal_kind) else {
                    return LMNK_ERR_INVALID_ARGUMENT;
                };
                if p.face.polarity != JUNCTION_POLARITY_ACTUAL
                    || p.face.depth != 0
                    || !p.face.shape.is_valid()
                    || (p.face.restrict_mask & !RESTRICT_UPWARD_TAINT_MASK) != 0
                    || p.face.energy_q7 == 0
                    || p.face.energy_q7 > Q7_MAX
                {
                    return LMNK_ERR_INVALID_ARGUMENT;
                }
                let mut c = 0usize;
                while c < p.junction_policy.tag_clauses.len() {
                    if !p.junction_policy.tag_clauses[c].is_valid() {
                        return LMNK_ERR_INVALID_ARGUMENT;
                    }
                    c += 1;
                }
                let Some(actual) = ChannelFace::<Actual>::actual_with_kind(
                    p.face.channel_id,
                    p.face.shape,
                    p.face.policy_tag,
                    p.face.restrict_mask,
                    p.face.energy_q7,
                    temporal_kind,
                    p.face.source_sig,
                ) else {
                    return LMNK_ERR_INVALID_ARGUMENT;
                };
                // SAFETY: Non-null, alignment, disjointness, and valid PROBE arguments verified
                // above; PROBE requires an initialized `LmnkPendingMap`.
                let map_pod = match unsafe { ptr_util::read_mut(map_inout) } {
                    Ok(v) => v,
                    Err(code) => return code,
                };
                if !pending_slots_validate(&map_pod.slots) {
                    return LMNK_ERR_INVALID_STATE;
                }
                if let Some(hit) =
                    pending_slots_probe_actual(&mut map_pod.slots, &actual, &p.junction_policy)
                {
                    out.match_info = *hit.link.info();
                    out.created_epoch = hit.created_epoch.raw();
                    out.found = 1;
                    out.remaining_energy_q7 = hit.remaining_energy_q7;
                }
                out.active_count = pending_slots_len(&map_pod.slots) as u16;
            }
            LMNK_PENDING_OP_DECAY => {
                if p.decay_shift == 0 || p.decay_shift > DECAY_SHIFT_MAX {
                    return LMNK_ERR_INVALID_ARGUMENT;
                }
                // SAFETY: Non-null, alignment, disjointness, and valid DECAY arguments verified
                // above; DECAY requires an initialized `LmnkPendingMap`.
                let map_pod = match unsafe { ptr_util::read_mut(map_inout) } {
                    Ok(v) => v,
                    Err(code) => return code,
                };
                if !pending_slots_validate(&map_pod.slots) {
                    return LMNK_ERR_INVALID_STATE;
                }
                let reaped = pending_slots_tick_decay(&mut map_pod.slots, p.decay_shift);
                out.active_count = pending_slots_len(&map_pod.slots) as u16;
                out.reclaimed_count = reaped as u16;
            }
            _ => return LMNK_ERR_INVALID_ARGUMENT,
        }
        // SAFETY: Non-null, alignment, and disjointness verified above; `write_out` writes the
        // complete result struct without requiring prior tail initialization.
        match unsafe { ptr_util::write_out(result_out, out) } {
            Ok(()) => LMNK_OK,
            Err(code) => code,
        }
    })
}
