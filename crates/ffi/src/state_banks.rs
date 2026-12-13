// name: crates/ffi/src/state_banks.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Category 4: In-place fixed-capacity state-bank C-ABI exports (`lmnk_trace_bank_step`,
//! `lmnk_bound_bank_observe`, `lmnk_horizon_map_step`).

use core::mem::size_of;

use liminika_core::{
    BoundBank, BoundSummary, HorizonEntry, HorizonMap, TraceBank, TraceDeposit, TraceSlot,
};
use liminika_kernel::{
    CutFace, DECAY_SHIFT_MAX, PhysicalBoundSpec, ResourceBound, SEAM_POLARITY_ACTUAL,
    SEAM_POLARITY_PREDICTED, SeamMatchInfo,
};
use liminika_liminal::{
    Actual, LogicalEpoch, POLICY_TAG_EGRESS_SINK, PolicyTag, Predicted, Q7_MAX, Q15_UNIT,
    RESTRICT_KNOWN_MASK, RESTRICT_UPWARD_TAINT_MASK, TemporalKind,
};

use crate::types::{
    LMNK_BOUND_BANK_MAX_AXES, LMNK_BOUND_OP_INIT, LMNK_BOUND_OP_OBSERVE,
    LMNK_ERR_CAPACITY_EXHAUSTED, LMNK_ERR_INVALID_ARGUMENT, LMNK_ERR_INVALID_STATE,
    LMNK_HORIZON_MAP_CAPACITY, LMNK_HORIZON_OP_DECAY, LMNK_HORIZON_OP_INIT, LMNK_HORIZON_OP_PROBE,
    LMNK_HORIZON_OP_RETAIN, LMNK_OK, LMNK_TRACE_BANK_CAPACITY, LMNK_TRACE_OP_DEPOSIT,
    LMNK_TRACE_OP_EVAPORATE, LMNK_TRACE_OP_INIT, LMNK_TRACE_OP_RECALL, LmnkBoundBank,
    LmnkBoundBankObserveParams, LmnkHorizonMap, LmnkHorizonMapStepParams, LmnkHorizonMapStepResult,
    LmnkHorizonSlot, LmnkStatus, LmnkTraceBank, LmnkTraceBankStepParams, LmnkTraceBankStepResult,
};
use crate::{ffi_guard, ptr_util, validate_struct_size};

const NO_SLOT_INDEX: u16 = u16::MAX;

// ===================================================================
// 1. TraceBank<16> (`lmnk_trace_bank_step`)
// ===================================================================

fn load_trace_bank(raw: &LmnkTraceBank) -> Result<TraceBank<LMNK_TRACE_BANK_CAPACITY>, LmnkStatus> {
    let mut bank = TraceBank::<LMNK_TRACE_BANK_CAPACITY>::empty();
    let mut i = 0usize;
    while i < LMNK_TRACE_BANK_CAPACITY {
        if !bank.restore_slot(i, raw.slots[i]) {
            return Err(LMNK_ERR_INVALID_STATE);
        }
        i += 1;
    }
    Ok(bank)
}

fn store_trace_bank(bank: &TraceBank<LMNK_TRACE_BANK_CAPACITY>, dst: &mut LmnkTraceBank) {
    let mut i = 0usize;
    while i < LMNK_TRACE_BANK_CAPACITY {
        if let Some(slot) = bank.get(i) {
            dst.slots[i] = *slot;
        }
        i += 1;
    }
}

/// Executes one `INIT`, `DEPOSIT`, `RECALL`, or `EVAPORATE` step on a caller-owned 256-byte
/// [`LmnkTraceBank`] (`0 alloc`, `0 float`).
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
        if p.reserved != [0; 5] {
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
                if (p.restrict_mask & !RESTRICT_KNOWN_MASK) != 0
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
                let mut bank = match load_trace_bank(bank_pod) {
                    Ok(b) => b,
                    Err(code) => return code,
                };
                let deposit = TraceDeposit {
                    id: p.id,
                    locality_sig: p.locality_sig,
                    policy_tag: PolicyTag::new(p.policy_tag),
                    restrict_mask: p.restrict_mask,
                    amount_q7: p.amount_q7,
                    floor_q7: p.floor_q7,
                };
                let Some(idx) = bank.deposit(deposit) else {
                    return LMNK_ERR_CAPACITY_EXHAUSTED;
                };
                store_trace_bank(&bank, bank_pod);
                out.id = p.id;
                out.slot_index = idx as u16;
                out.active_count = bank.active_count() as u16;
                out.pinned_count = bank.pinned_count() as u16;
                out.found = 1;
            }
            LMNK_TRACE_OP_RECALL => {
                if p.threshold_q7 > Q7_MAX || p.emit_cost_q7 > Q7_MAX {
                    return LMNK_ERR_INVALID_ARGUMENT;
                }
                // SAFETY: Non-null, alignment, disjointness, and valid RECALL arguments verified
                // above; RECALL requires an initialized `LmnkTraceBank`.
                let bank_pod = match unsafe { ptr_util::read_mut(bank_inout) } {
                    Ok(v) => v,
                    Err(code) => return code,
                };
                let mut bank = match load_trace_bank(bank_pod) {
                    Ok(b) => b,
                    Err(code) => return code,
                };
                if let Some(hit) = bank.recall_and_consume(
                    p.locality_sig,
                    p.sig_band_mask,
                    p.threshold_q7,
                    p.emit_cost_q7,
                    0,
                    0,
                ) {
                    out.id = hit.id;
                    out.slot_index = hit.slot_index as u16;
                    out.found = 1;
                    out.emitted_q7 = hit.emitted_q7;
                    out.matched_bands = hit.matched_bands;
                    out.policy_tag = hit.policy_tag.raw();
                    out.restrict_mask = hit.restrict_mask;
                }
                store_trace_bank(&bank, bank_pod);
                out.active_count = bank.active_count() as u16;
                out.pinned_count = bank.pinned_count() as u16;
            }
            LMNK_TRACE_OP_EVAPORATE => {
                if p.decay_shift == 0 || p.decay_shift > DECAY_SHIFT_MAX {
                    return LMNK_ERR_INVALID_ARGUMENT;
                }
                // SAFETY: Non-null, alignment, disjointness, and valid EVAPORATE arguments
                // verified above; EVAPORATE requires an initialized `LmnkTraceBank`.
                let bank_pod = match unsafe { ptr_util::read_mut(bank_inout) } {
                    Ok(v) => v,
                    Err(code) => return code,
                };
                let mut bank = match load_trace_bank(bank_pod) {
                    Ok(b) => b,
                    Err(code) => return code,
                };
                let reclaimed = bank.evaporate_all(p.decay_shift);
                store_trace_bank(&bank, bank_pod);
                out.active_count = bank.active_count() as u16;
                out.pinned_count = bank.pinned_count() as u16;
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
    breach_streak: 0,
    status_flags: 0,
    reserved: [0; 2],
};

fn init_bound_bank_n<const N: usize>(
    bank_pod: &mut LmnkBoundBank,
    params: &LmnkBoundBankObserveParams,
) -> Result<BoundSummary, LmnkStatus> {
    let mut specs = [ZERO_BOUND_SPEC; N];
    let mut init_base = [0u16; N];
    let mut i = 0usize;
    while i < N {
        if params.samples_q15[i] > Q15_UNIT {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }
        specs[i] = params.specs[i];
        init_base[i] = params.samples_q15[i];
        i += 1;
    }
    let Some(bank) = BoundBank::<N>::new(specs, init_base) else {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    };
    bank_pod.axis_count = N as u8;
    bank_pod.reserved = [0; 3];
    bank_pod.specs = [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES];
    bank_pod.bounds = [ZERO_RESOURCE_BOUND; LMNK_BOUND_BANK_MAX_AXES];
    let mut j = 0usize;
    while j < N {
        bank_pod.specs[j] = bank.specs()[j];
        bank_pod.bounds[j] = bank.as_slice()[j];
        j += 1;
    }
    Ok(bank.summary())
}

fn observe_bound_bank_n<const N: usize>(
    bank_pod: &mut LmnkBoundBank,
    params: &LmnkBoundBankObserveParams,
) -> Result<BoundSummary, LmnkStatus> {
    let mut specs = [ZERO_BOUND_SPEC; N];
    let mut bounds = [ZERO_RESOURCE_BOUND; N];
    let mut samples = [0u16; N];
    let mut faults = [false; N];
    let mut i = 0usize;
    while i < N {
        specs[i] = bank_pod.specs[i];
        bounds[i] = bank_pod.bounds[i];
        samples[i] = params.samples_q15[i];
        faults[i] = ((params.fault_mask >> i) & 1) != 0;
        i += 1;
    }
    let mut tail = N;
    while tail < LMNK_BOUND_BANK_MAX_AXES {
        if bank_pod.specs[tail] != ZERO_BOUND_SPEC || bank_pod.bounds[tail] != ZERO_RESOURCE_BOUND {
            return Err(LMNK_ERR_INVALID_STATE);
        }
        tail += 1;
    }
    let Some(mut bank) = BoundBank::<N>::from_parts(specs, bounds) else {
        return Err(LMNK_ERR_INVALID_STATE);
    };
    let summary = bank.observe_all(&samples, &faults);
    let mut j = 0usize;
    while j < N {
        bank_pod.bounds[j] = bank.as_slice()[j];
        j += 1;
    }
    Ok(summary)
}

/// Executes `INIT` or `OBSERVE` on a caller-owned 132-byte multi-axis [`LmnkBoundBank`] (`1..=8`
/// axes) and emits the folded 8-byte [`BoundSummary`] (`0 alloc`, `0 float`).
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
                let mut init_pod = LmnkBoundBank {
                    axis_count: 0,
                    reserved: [0; 3],
                    specs: [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES],
                    bounds: [ZERO_RESOURCE_BOUND; LMNK_BOUND_BANK_MAX_AXES],
                };
                let res = match p.axis_count {
                    1 => init_bound_bank_n::<1>(&mut init_pod, p),
                    2 => init_bound_bank_n::<2>(&mut init_pod, p),
                    3 => init_bound_bank_n::<3>(&mut init_pod, p),
                    4 => init_bound_bank_n::<4>(&mut init_pod, p),
                    5 => init_bound_bank_n::<5>(&mut init_pod, p),
                    6 => init_bound_bank_n::<6>(&mut init_pod, p),
                    7 => init_bound_bank_n::<7>(&mut init_pod, p),
                    8 => init_bound_bank_n::<8>(&mut init_pod, p),
                    _ => Err(LMNK_ERR_INVALID_ARGUMENT),
                };
                match res {
                    Ok(summary) => {
                        // SAFETY: Non-null, alignment, and disjointness verified above; `write_out`
                        // avoids forming `&mut` over uninitialized `bank_inout` during `INIT`.
                        if let Err(code) = unsafe { ptr_util::write_out(bank_inout, init_pod) } {
                            return code;
                        }
                        Ok(summary)
                    }
                    Err(code) => Err(code),
                }
            }
            LMNK_BOUND_OP_OBSERVE => {
                // SAFETY: Non-null, alignment, and disjointness verified above; `OBSERVE` requires
                // an initialized `LmnkBoundBank`.
                let bank_pod = match unsafe { ptr_util::read_mut(bank_inout) } {
                    Ok(v) => v,
                    Err(code) => return code,
                };
                if bank_pod.reserved != [0; 3]
                    || bank_pod.axis_count == 0
                    || (bank_pod.axis_count as usize) > LMNK_BOUND_BANK_MAX_AXES
                {
                    return LMNK_ERR_INVALID_STATE;
                }
                if p.axis_count != 0 && p.axis_count != bank_pod.axis_count {
                    return LMNK_ERR_INVALID_ARGUMENT;
                }
                let valid_fault_mask = if bank_pod.axis_count == 8 {
                    u8::MAX
                } else {
                    (1u8 << bank_pod.axis_count) - 1
                };
                if (p.fault_mask & !valid_fault_mask) != 0 {
                    return LMNK_ERR_INVALID_ARGUMENT;
                }
                match bank_pod.axis_count {
                    1 => observe_bound_bank_n::<1>(bank_pod, p),
                    2 => observe_bound_bank_n::<2>(bank_pod, p),
                    3 => observe_bound_bank_n::<3>(bank_pod, p),
                    4 => observe_bound_bank_n::<4>(bank_pod, p),
                    5 => observe_bound_bank_n::<5>(bank_pod, p),
                    6 => observe_bound_bank_n::<6>(bank_pod, p),
                    7 => observe_bound_bank_n::<7>(bank_pod, p),
                    8 => observe_bound_bank_n::<8>(bank_pod, p),
                    _ => Err(LMNK_ERR_INVALID_STATE),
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
// 3. HorizonMap<16> (`lmnk_horizon_map_step`)
// ===================================================================

fn load_horizon_map(
    raw: &LmnkHorizonMap,
) -> Result<HorizonMap<LMNK_HORIZON_MAP_CAPACITY>, LmnkStatus> {
    let mut map = HorizonMap::<LMNK_HORIZON_MAP_CAPACITY>::empty();
    let empty_slot = LmnkHorizonSlot::default();
    let mut i = 0usize;
    while i < LMNK_HORIZON_MAP_CAPACITY {
        let slot = raw.slots[i];
        if slot.reserved != [0; 3] {
            return Err(LMNK_ERR_INVALID_STATE);
        }
        match slot.occupied {
            0 => {
                if slot != empty_slot {
                    return Err(LMNK_ERR_INVALID_STATE);
                }
            }
            1 => {
                let Some(face) = CutFace::<Predicted>::from_raw_verified(slot.face) else {
                    return Err(LMNK_ERR_INVALID_STATE);
                };
                let Some(entry) = HorizonEntry::from_verified_parts(
                    face,
                    slot.trace,
                    LogicalEpoch::new(slot.born_epoch),
                ) else {
                    return Err(LMNK_ERR_INVALID_STATE);
                };
                if !map.restore_entry(i, entry) {
                    return Err(LMNK_ERR_INVALID_STATE);
                }
            }
            _ => return Err(LMNK_ERR_INVALID_STATE),
        }
        i += 1;
    }
    Ok(map)
}

fn store_horizon_map(map: &HorizonMap<LMNK_HORIZON_MAP_CAPACITY>, dst: &mut LmnkHorizonMap) {
    let mut i = 0usize;
    while i < LMNK_HORIZON_MAP_CAPACITY {
        if let Some(entry) = map.get(i) {
            dst.slots[i] = LmnkHorizonSlot {
                face: entry.face.into_raw(),
                trace: entry.vessel.trace,
                born_epoch: entry.vessel.born_epoch.raw(),
                occupied: 1,
                reserved: [0; 3],
            };
        } else {
            dst.slots[i] = LmnkHorizonSlot::default();
        }
        i += 1;
    }
}

/// Executes one `INIT`, `RETAIN`, `PROBE`, or `DECAY` step on a caller-owned 512-byte
/// [`LmnkHorizonMap`] (`0 alloc`, `0 float`).
///
/// # Safety
/// Every pointer must either be `NULL` (rejected fail-closed) or point to valid, aligned
/// initialized storage for the duration of the call without mutable aliasing.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_horizon_map_step(
    map_inout: *mut LmnkHorizonMap,
    params: *const LmnkHorizonMapStepParams,
    result_out: *mut LmnkHorizonMapStepResult,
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
            size_of::<LmnkHorizonMap>(),
            params.addr(),
            size_of::<LmnkHorizonMapStepParams>(),
        ) || ptr_util::ranges_overlap(
            map_inout.addr(),
            size_of::<LmnkHorizonMap>(),
            result_out.addr(),
            size_of::<LmnkHorizonMapStepResult>(),
        ) || ptr_util::ranges_overlap(
            result_out.addr(),
            size_of::<LmnkHorizonMapStepResult>(),
            params.addr(),
            size_of::<LmnkHorizonMapStepParams>(),
        ) {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        // SAFETY: Non-null, alignment, and disjointness verified above; reads only leading
        // `struct_size` before forming `&LmnkHorizonMapStepParams` so undersized caller structs
        // fail closed without out-of-bounds dereference.
        let params_size = match unsafe { ptr_util::read_leading_struct_size(params) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if let Err(code) = validate_struct_size::<LmnkHorizonMapStepParams>(params_size) {
            return code;
        }
        // SAFETY: Non-null, alignment, and disjointness verified above; reads only leading
        // `struct_size` initialized by caller.
        let res_size = match unsafe { ptr_util::read_leading_struct_size(result_out) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if let Err(code) = validate_struct_size::<LmnkHorizonMapStepResult>(res_size) {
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

        let mut out = LmnkHorizonMapStepResult {
            struct_size: size_of::<LmnkHorizonMapStepResult>() as u32,
            match_info: SeamMatchInfo::empty(),
            born_epoch: 0,
            active_count: 0,
            reaped_count: 0,
            found: 0,
            retained: 0,
            remaining_energy_q7: 0,
            reserved: 0,
        };

        if p.op == LMNK_HORIZON_OP_INIT {
            let init_map = LmnkHorizonMap {
                slots: [LmnkHorizonSlot::default(); LMNK_HORIZON_MAP_CAPACITY],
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
            LMNK_HORIZON_OP_RETAIN => {
                if p.face.polarity != SEAM_POLARITY_PREDICTED
                    || p.face.policy_tag.has_any(POLICY_TAG_EGRESS_SINK)
                {
                    return LMNK_ERR_INVALID_ARGUMENT;
                }
                let Some(pred) = CutFace::<Predicted>::from_raw_verified(p.face) else {
                    return LMNK_ERR_INVALID_ARGUMENT;
                };
                // SAFETY: Non-null, alignment, disjointness, and valid RETAIN arguments verified
                // above; RETAIN requires an initialized `LmnkHorizonMap`.
                let map_pod = match unsafe { ptr_util::read_mut(map_inout) } {
                    Ok(v) => v,
                    Err(code) => return code,
                };
                let mut map = match load_horizon_map(map_pod) {
                    Ok(m) => m,
                    Err(code) => return code,
                };
                let retained = map.retain_predicted(pred, LogicalEpoch::new(p.epoch_id));
                store_horizon_map(&map, map_pod);
                out.active_count = map.len() as u16;
                out.retained = u8::from(retained);
            }
            LMNK_HORIZON_OP_PROBE => {
                let Some(temporal_kind) = TemporalKind::from_code(p.face.temporal_kind) else {
                    return LMNK_ERR_INVALID_ARGUMENT;
                };
                if p.face.polarity != SEAM_POLARITY_ACTUAL
                    || p.face.depth != 0
                    || !p.face.shape.is_valid()
                    || (p.face.restrict_mask & !RESTRICT_UPWARD_TAINT_MASK) != 0
                    || p.face.energy_q7 == 0
                    || p.face.energy_q7 > Q7_MAX
                {
                    return LMNK_ERR_INVALID_ARGUMENT;
                }
                let mut c = 0usize;
                while c < p.seam_policy.tag_clauses.len() {
                    if !p.seam_policy.tag_clauses[c].is_valid() {
                        return LMNK_ERR_INVALID_ARGUMENT;
                    }
                    c += 1;
                }
                let Some(actual) = CutFace::<Actual>::actual_with_kind(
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
                // above; PROBE requires an initialized `LmnkHorizonMap`.
                let map_pod = match unsafe { ptr_util::read_mut(map_inout) } {
                    Ok(v) => v,
                    Err(code) => return code,
                };
                let mut map = match load_horizon_map(map_pod) {
                    Ok(m) => m,
                    Err(code) => return code,
                };
                if let Some(hit) = map.probe_actual(&actual, &p.seam_policy) {
                    out.match_info = *hit.link.info();
                    out.born_epoch = hit.born_epoch.raw();
                    out.found = 1;
                    out.remaining_energy_q7 = hit.remaining_energy_q7;
                }
                store_horizon_map(&map, map_pod);
                out.active_count = map.len() as u16;
            }
            LMNK_HORIZON_OP_DECAY => {
                if p.decay_shift == 0 || p.decay_shift > DECAY_SHIFT_MAX {
                    return LMNK_ERR_INVALID_ARGUMENT;
                }
                // SAFETY: Non-null, alignment, disjointness, and valid DECAY arguments verified
                // above; DECAY requires an initialized `LmnkHorizonMap`.
                let map_pod = match unsafe { ptr_util::read_mut(map_inout) } {
                    Ok(v) => v,
                    Err(code) => return code,
                };
                let mut map = match load_horizon_map(map_pod) {
                    Ok(m) => m,
                    Err(code) => return code,
                };
                let reaped = map.tick_decay(p.decay_shift);
                store_horizon_map(&map, map_pod);
                out.active_count = map.len() as u16;
                out.reaped_count = reaped as u16;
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
