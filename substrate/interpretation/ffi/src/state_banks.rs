// name: substrate/interpretation/ffi/src/state_banks.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Category 4: Zero-copy in-place fixed-capacity state-bank C-ABI exports
//! (`lmnk_trace_bank_step`, `lmnk_bound_bank_observe`).

use core::mem::size_of;

use liminika_core::{
    BoundSummary, NO_SLOT_INDEX, TraceDeposit, TraceSlot, bound_slice_observe_in_place,
    bound_slice_summary, trace_slots_counts, trace_slots_decay_all, trace_slots_deposit,
    trace_slots_recall_and_consume, trace_slots_validate,
};
use liminika_kernel::{DECAY_SHIFT_MAX, PhysicalBoundSpec, ResourceBound};
use liminika_liminal::{POLICY_TAG_KNOWN_MASK, PolicyTag, Q7_MAX, Q15_UNIT, RESTRICT_KNOWN_MASK};

use crate::ffi_ptr::BankTarget;
use crate::types::{
    LMNK_BOUND_BANK_MAX_AXES, LMNK_BOUND_OP_INIT, LMNK_BOUND_OP_OBSERVE,
    LMNK_ERR_CAPACITY_EXHAUSTED, LMNK_ERR_INVALID_ARGUMENT, LMNK_ERR_INVALID_STATE, LMNK_OK,
    LMNK_TRACE_BANK_CAPACITY, LMNK_TRACE_OP_DECAY, LMNK_TRACE_OP_DEPOSIT, LMNK_TRACE_OP_INIT,
    LMNK_TRACE_OP_RECALL, LmnkBoundBank, LmnkBoundBankObserveParams, LmnkStatus, LmnkTraceBank,
    LmnkTraceBankStepParams, LmnkTraceBankStepResult,
};
use crate::{ffi_guard, ffi_ptr};

// ===================================================================
// 1. TraceBank<16> (`lmnk_trace_bank_step`)
// ===================================================================

fn validate_trace_params(p: &LmnkTraceBankStepParams) -> Result<(), LmnkStatus> {
    if p.reserved != [0; 3] || p.reserved_tail != 0 {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    match p.op {
        LMNK_TRACE_OP_INIT => Ok(()),
        LMNK_TRACE_OP_DEPOSIT => {
            if (p.policy_tag & !POLICY_TAG_KNOWN_MASK) != 0
                || (p.restrict_mask & !RESTRICT_KNOWN_MASK) != 0
                || p.amount_q7 > Q7_MAX
                || p.floor_q7 > Q7_MAX
            {
                return Err(LMNK_ERR_INVALID_ARGUMENT);
            }
            Ok(())
        }
        LMNK_TRACE_OP_RECALL => {
            if p.threshold_q7 > Q7_MAX
                || p.emit_cost_q7 > Q7_MAX
                || (p.forbid_tags & !POLICY_TAG_KNOWN_MASK) != 0
                || (p.forbid_restrict & !RESTRICT_KNOWN_MASK) != 0
            {
                return Err(LMNK_ERR_INVALID_ARGUMENT);
            }
            Ok(())
        }
        LMNK_TRACE_OP_DECAY => {
            if p.decay_shift == 0 || p.decay_shift > DECAY_SHIFT_MAX {
                return Err(LMNK_ERR_INVALID_ARGUMENT);
            }
            Ok(())
        }
        _ => Err(LMNK_ERR_INVALID_ARGUMENT),
    }
}

/// Executes one `INIT`, `DEPOSIT`, `RECALL`, or `DECAY` step directly in place on a
/// caller-owned 256-byte [`LmnkTraceBank`] (`0 alloc`, `0 float`, `0` full-bank copy).
/// `params` and `result_out` support bidirectional Prefix-Compat. On any error, `*bank_inout` and
/// `*result_out` are left completely unchanged.
///
/// # Safety
/// Every pointer must either be `NULL` (rejected fail-closed) or point to valid, aligned
/// non-overlapping storage (`bank_inout` must be initialized for non-`INIT` operations).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_trace_bank_step(
    bank_inout: *mut LmnkTraceBank,
    params: *const LmnkTraceBankStepParams,
    result_out: *mut LmnkTraceBankStepResult,
) -> LmnkStatus {
    ffi_guard(|| {
        if let Err(code) = ffi_ptr::check_ptr_align(bank_inout) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_ptr_align(params) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_ptr_align(result_out) {
            return code;
        }
        let bank_r = (bank_inout.addr(), size_of::<LmnkTraceBank>());

        // SAFETY: Alignment verified above; delegates strictly to audited `ffi_ptr::*`
        // constructors enforcing caller_size-width disjointness and checking `op` BEFORE
        // borrowing `bank_inout` as initialized `MutRef` (or write-only `OutPrefixSlot` on `INIT`).
        let (p, target, out_slot) = match unsafe {
            (|| -> Result<_, LmnkStatus> {
                let out_head_ptr = ffi_ptr::prefix_head_ptr(result_out, &[bank_r])?;
                let out_head = ffi_ptr::read_slice_bounded(
                    out_head_ptr,
                    1,
                    ffi_ptr::PREFIX_HEAD_BYTES,
                    crate::types::LMNK_ERR_STRUCT_SIZE,
                    &[bank_r],
                )?;
                let out_sz = ffi_ptr::validate_prefix_size::<LmnkTraceBankStepResult>(
                    ffi_ptr::mut_ptr_addr(result_out),
                    out_head,
                    &[bank_r],
                )?;
                let out_raw = ffi_ptr::raw_mut_uninit_bytes(
                    ffi_ptr::out_bytes_ptr(result_out),
                    out_sz,
                    ffi_ptr::max_prefix_size::<LmnkTraceBankStepResult>(),
                    &[bank_r],
                )?;
                let out_slot: ffi_ptr::OutPrefixSlot<'_, LmnkTraceBankStepResult> =
                    ffi_ptr::out_slot_versioned(out_raw);
                let out_r = ffi_ptr::out_slot_range(&out_slot);
                let in_hp = ffi_ptr::prefix_const_head_ptr(params, &[bank_r, out_r])?;
                let in_head = ffi_ptr::read_slice_bounded(
                    in_hp,
                    1,
                    ffi_ptr::PREFIX_HEAD_BYTES,
                    crate::types::LMNK_ERR_STRUCT_SIZE,
                    &[bank_r, out_r],
                )?;
                let in_sz = ffi_ptr::validate_prefix_size::<LmnkTraceBankStepParams>(
                    ffi_ptr::const_ptr_addr(params),
                    in_head,
                    &[bank_r, out_r],
                )?;
                let in_raw = ffi_ptr::read_slice_bounded(
                    ffi_ptr::prefix_const_bytes_ptr(params),
                    in_sz,
                    ffi_ptr::max_prefix_size::<LmnkTraceBankStepParams>(),
                    crate::types::LMNK_ERR_STRUCT_SIZE,
                    &[bank_r, out_r],
                )?;
                let p = ffi_ptr::decode_prefix_input::<LmnkTraceBankStepParams>(in_raw)?;
                let target = match p.op {
                    LMNK_TRACE_OP_INIT => {
                        let (bp, blen) = ffi_ptr::check_out_unversioned_ptr(bank_inout, &[])?;
                        let braw = ffi_ptr::raw_mut_uninit_bytes(bp, blen, blen, &[])?;
                        let init_slot: ffi_ptr::OutPrefixSlot<'_, LmnkTraceBank> =
                            ffi_ptr::out_slot_unversioned(braw);
                        ffi_ptr::BankTarget::Init(init_slot)
                    }
                    LMNK_TRACE_OP_DEPOSIT | LMNK_TRACE_OP_RECALL | LMNK_TRACE_OP_DECAY => {
                        ffi_ptr::BankTarget::Live(ffi_ptr::MutRef::from_raw_disjoint(
                            bank_inout,
                            &[],
                        )?)
                    }
                    _ => return Err(LMNK_ERR_INVALID_ARGUMENT),
                };
                Ok((p, target, out_slot))
            })()
        } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if let Err(code) = validate_trace_params(&p) {
            return code;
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
            reserved_tail: 0,
        };

        let mut bank_ref = match target {
            BankTarget::Init(init_slot) => {
                init_slot.write(LmnkTraceBank {
                    slots: [TraceSlot::empty(); LMNK_TRACE_BANK_CAPACITY],
                });
                out_slot.write(out);
                return LMNK_OK;
            }
            BankTarget::Live(live) => live,
        };
        let bank_pod = bank_ref.get_mut();
        if !trace_slots_validate(&bank_pod.slots) {
            return LMNK_ERR_INVALID_STATE;
        }

        match p.op {
            LMNK_TRACE_OP_DEPOSIT => {
                let deposit = TraceDeposit {
                    id: p.id,
                    locality_sig: p.locality_sig,
                    policy_tag: PolicyTag::new(p.policy_tag),
                    restrict_mask: p.restrict_mask,
                    amount_q7: p.amount_q7,
                    floor_q7: p.floor_q7,
                };
                let Some(idx) = trace_slots_deposit(&mut bank_pod.slots, deposit) else {
                    if p.amount_q7 == 0 && p.floor_q7 == 0 {
                        return LMNK_ERR_INVALID_ARGUMENT;
                    }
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
                let reclaimed = trace_slots_decay_all(&mut bank_pod.slots, p.decay_shift);
                let (active, pinned) = trace_slots_counts(&bank_pod.slots);
                out.active_count = active as u16;
                out.pinned_count = pinned as u16;
                out.reclaimed_count = reclaimed as u16;
            }
            _ => return LMNK_ERR_INVALID_ARGUMENT,
        }
        out_slot.write(out);
        LMNK_OK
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

fn validate_bound_params(p: &LmnkBoundBankObserveParams) -> Result<(), LmnkStatus> {
    if p.reserved != [0; 3] || p.reserved_pad != [0; 3] || p.reserved_tail != 0 {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    let mut s = 0usize;
    while s < LMNK_BOUND_BANK_MAX_AXES {
        if p.specs[s].reserved != 0 {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }
        s += 1;
    }
    match p.op {
        LMNK_BOUND_OP_INIT => {
            let n = p.axis_count as usize;
            if n == 0 || n > LMNK_BOUND_BANK_MAX_AXES || p.fault_mask != 0 {
                return Err(LMNK_ERR_INVALID_ARGUMENT);
            }
            let mut i = 0usize;
            while i < n {
                if !p.specs[i].is_valid() || p.samples_q15[i] > Q15_UNIT {
                    return Err(LMNK_ERR_INVALID_ARGUMENT);
                }
                i += 1;
            }
            while i < LMNK_BOUND_BANK_MAX_AXES {
                if p.specs[i] != ZERO_BOUND_SPEC || p.samples_q15[i] != 0 {
                    return Err(LMNK_ERR_INVALID_ARGUMENT);
                }
                i += 1;
            }
            Ok(())
        }
        LMNK_BOUND_OP_OBSERVE => Ok(()),
        _ => Err(LMNK_ERR_INVALID_ARGUMENT),
    }
}

/// Executes `INIT` or `OBSERVE` directly in place on a caller-owned 132-byte multi-axis
/// [`LmnkBoundBank`] (`1..=8` axes, natural `align(2)`) and emits the folded 8-byte
/// [`BoundSummary`] (`0 alloc`, `0 float`, `0` full-bank copy). `params` supports bidirectional
/// Prefix-Compat. On any error, `*bank_inout` and `*summary_out` are unchanged.
///
/// # Safety
/// Every pointer must either be `NULL` (rejected fail-closed) or point to valid, naturally aligned
/// non-overlapping storage (`bank_inout` must be initialized for `OBSERVE`).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_bound_bank_observe(
    bank_inout: *mut LmnkBoundBank,
    params: *const LmnkBoundBankObserveParams,
    summary_out: *mut BoundSummary,
) -> LmnkStatus {
    ffi_guard(|| {
        if let Err(code) = ffi_ptr::check_ptr_align(bank_inout) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_ptr_align(params) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_ptr_align(summary_out) {
            return code;
        }
        let bank_r = (bank_inout.addr(), size_of::<LmnkBoundBank>());

        // SAFETY: Alignment verified above; delegates strictly to audited `ffi_ptr::*`
        // constructors enforcing caller_size-width disjointness and checking `op` BEFORE
        // borrowing `bank_inout`.
        let (p, target, out_slot) = match unsafe {
            (|| -> Result<_, LmnkStatus> {
                let (sp, slen) = ffi_ptr::check_out_unversioned_ptr(summary_out, &[bank_r])?;
                let sraw = ffi_ptr::raw_mut_uninit_bytes(sp, slen, slen, &[bank_r])?;
                let out_slot: ffi_ptr::OutPrefixSlot<'_, BoundSummary> =
                    ffi_ptr::out_slot_unversioned(sraw);
                let out_r = ffi_ptr::out_slot_range(&out_slot);
                let in_hp = ffi_ptr::prefix_const_head_ptr(params, &[bank_r, out_r])?;
                let in_head = ffi_ptr::read_slice_bounded(
                    in_hp,
                    1,
                    ffi_ptr::PREFIX_HEAD_BYTES,
                    crate::types::LMNK_ERR_STRUCT_SIZE,
                    &[bank_r, out_r],
                )?;
                let in_sz = ffi_ptr::validate_prefix_size::<LmnkBoundBankObserveParams>(
                    ffi_ptr::const_ptr_addr(params),
                    in_head,
                    &[bank_r, out_r],
                )?;
                let in_raw = ffi_ptr::read_slice_bounded(
                    ffi_ptr::prefix_const_bytes_ptr(params),
                    in_sz,
                    ffi_ptr::max_prefix_size::<LmnkBoundBankObserveParams>(),
                    crate::types::LMNK_ERR_STRUCT_SIZE,
                    &[bank_r, out_r],
                )?;
                let p = ffi_ptr::decode_prefix_input::<LmnkBoundBankObserveParams>(in_raw)?;
                let target = match p.op {
                    LMNK_BOUND_OP_INIT => {
                        let (bp, blen) = ffi_ptr::check_out_unversioned_ptr(bank_inout, &[])?;
                        let braw = ffi_ptr::raw_mut_uninit_bytes(bp, blen, blen, &[])?;
                        let init_slot: ffi_ptr::OutPrefixSlot<'_, LmnkBoundBank> =
                            ffi_ptr::out_slot_unversioned(braw);
                        ffi_ptr::BankTarget::Init(init_slot)
                    }
                    LMNK_BOUND_OP_OBSERVE => ffi_ptr::BankTarget::Live(
                        ffi_ptr::MutRef::from_raw_disjoint(bank_inout, &[])?,
                    ),
                    _ => return Err(LMNK_ERR_INVALID_ARGUMENT),
                };
                Ok((p, target, out_slot))
            })()
        } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if let Err(code) = validate_bound_params(&p) {
            return code;
        }

        match target {
            BankTarget::Init(init_slot) => {
                let n = p.axis_count as usize;
                let mut init_pod = LmnkBoundBank {
                    axis_count: p.axis_count,
                    reserved: [0; 3],
                    specs: [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES],
                    bounds: [ZERO_RESOURCE_BOUND; LMNK_BOUND_BANK_MAX_AXES],
                };
                let mut i = 0usize;
                while i < n {
                    init_pod.specs[i] = p.specs[i];
                    init_pod.bounds[i] = ResourceBound::new(p.samples_q15[i]);
                    i += 1;
                }
                let summary = bound_slice_summary(&init_pod.specs[..n], &init_pod.bounds[..n]);
                init_slot.write(init_pod);
                out_slot.write(summary);
                LMNK_OK
            }
            BankTarget::Live(mut bank_ref) => {
                let bank_pod = bank_ref.get_mut();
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
                let Some(summary) = bound_slice_observe_in_place(
                    &bank_pod.specs[..n],
                    &mut bank_pod.bounds[..n],
                    &p.samples_q15[..n],
                    p.fault_mask,
                ) else {
                    return LMNK_ERR_INVALID_ARGUMENT;
                };
                out_slot.write(summary);
                LMNK_OK
            }
        }
    })
}
