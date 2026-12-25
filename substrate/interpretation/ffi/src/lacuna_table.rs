// name: substrate/interpretation/ffi/src/lacuna_table.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Category 3: Universal 64-byte flat 256-state `LacunaRuleTable` & `RejectFilter` C-ABI exports
//! (`lmnk_lacuna_table_validate`, `lmnk_lacuna_table_eval`, `lmnk_lacuna_table_apply_reject`).
//!
//! All three exports operate strictly with `0 alloc`, `0 float`, natural `align(1)` 64-byte
//! endian-independent PODs, and point-wise or exhaustive 4-partition constitutional enforcement.

use core::mem::size_of;

use liminika_liminal::{LacunaRuleTable, LacunaTableError, RejectFilter};

use crate::types::{
    LMNK_ERR_INVALID_ARGUMENT, LMNK_ERR_INVALID_STATE, LMNK_OK, LmnkLacunaRuleTable,
    LmnkRejectFilter, LmnkStatus,
};
use crate::{ffi_guard, ffi_ptr};

/// Exhaustively validates all 256 entries of a 64-byte (`align(1)`) [`LmnkLacunaRuleTable`]
/// against the 4-partition constitution (`1` Arity-0, `15` pure `Interior`, `65` `Exterior`
/// contact, `175` `Undefined`) (`0 alloc`, `0 float`).
///
/// # Safety
/// `table` must either be `NULL` (rejected with [`crate::types::LMNK_ERR_NULL_POINTER`]) or point
/// to 64 readable initialized bytes.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_lacuna_table_validate(
    table: *const LmnkLacunaRuleTable,
) -> LmnkStatus {
    ffi_guard(|| {
        let table_bytes = size_of::<LmnkLacunaRuleTable>();
        // SAFETY: Delegates strictly to audited `ffi_ptr::read_slice_bounded` for one 64 B table.
        let slice = match unsafe {
            ffi_ptr::read_slice_bounded(table, 1, table_bytes, LMNK_ERR_INVALID_ARGUMENT, &[])
        } {
            Ok(s) => s,
            Err(code) => return code,
        };
        match LacunaRuleTable::validate_raw_bytes(&slice[0].packed) {
            Ok(()) => LMNK_OK,
            Err(_) => LMNK_ERR_INVALID_STATE,
        }
    })
}

/// Evaluates a single position-preserving 4-lane input (`raw_lanes4`, validated against
/// `active_mask`) against a 64-byte (`align(1)`) [`LmnkLacunaRuleTable`] in `O(1)` time
/// (`0 alloc`, `0 float`), enforcing BOTH `active_mask` validity (`0x00..=0x0F`, inactive lanes
/// zero) and the `O(1)` point-wise `ALLOWED[max_in]` constitutional check even if the caller
/// skipped `lmnk_lacuna_table_validate`.
///
/// On any error, `*lacuna_out` is left completely unchanged.
///
/// # Safety
/// `table` and `lacuna_out` must either be `NULL` (rejected fail-closed) or point to valid
/// non-overlapping storage (`64 B` readable for `table`, `1 B` writable for `lacuna_out`).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_lacuna_table_eval(
    table: *const LmnkLacunaRuleTable,
    raw_lanes4: u8,
    active_mask: u8,
    lacuna_out: *mut u8,
) -> LmnkStatus {
    ffi_guard(|| {
        // Stage 1: all required top-level pointers non-null (-2).
        if let Err(code) = ffi_ptr::check_non_null(table) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_non_null(lacuna_out) {
            return code;
        }
        // Stage 2: alignment (-3).
        if let Err(code) = ffi_ptr::check_aligned(table) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_aligned(lacuna_out) {
            return code;
        }
        // Stage 4: pairwise overlap (-7) strictly before `&mut`.
        let table_bytes = size_of::<LmnkLacunaRuleTable>();
        let out_r = (lacuna_out.addr(), size_of::<u8>());
        let table_r = (table.addr(), table_bytes);
        if let Err(code) = ffi_ptr::check_disjoint(out_r, &[table_r]) {
            return code;
        }
        // SAFETY: Stages 1-4 verified above; delegates strictly to audited `ffi_ptr::*`.
        let (table_slice, out_slot) = match unsafe {
            (|| -> Result<_, LmnkStatus> {
                let table_slice = ffi_ptr::read_slice_bounded(
                    table,
                    1,
                    table_bytes,
                    LMNK_ERR_INVALID_ARGUMENT,
                    &[],
                )?;
                let (op, olen) = ffi_ptr::check_out_unversioned_ptr(lacuna_out, &[])?;
                let out_raw = ffi_ptr::raw_mut_uninit_bytes(op, olen, olen, &[])?;
                let out_slot: ffi_ptr::OutPrefixSlot<'_, u8> =
                    ffi_ptr::out_slot_unversioned(out_raw);
                Ok((table_slice, out_slot))
            })()
        } {
            Ok(v) => v,
            Err(code) => return code,
        };
        match LacunaRuleTable::eval_raw_checked(&table_slice[0].packed, raw_lanes4, active_mask) {
            Ok(lacuna) => {
                out_slot.write(lacuna.code());
                LMNK_OK
            }
            Err(LacunaTableError::InvalidLaneInput { .. }) => LMNK_ERR_INVALID_ARGUMENT,
            Err(
                LacunaTableError::ConstitutionViolation { .. }
                | LacunaTableError::InvalidFilterCode { .. },
            ) => LMNK_ERR_INVALID_STATE,
            Err(_) => LMNK_ERR_INVALID_STATE,
        }
    })
}

/// Composes a 64-byte [`LmnkLacunaRuleTable`] with a 64-byte [`LmnkRejectFilter`] (`base o filter`)
/// and writes the resulting constitutionally valid table into `table_out` (`0 alloc`, `0 float`).
///
/// At entry, exhaustively validates all 256 states of `base`, validates all 256 2-bit filter codes
/// of `filter` (rejecting code `3`), and verifies strict pointer non-overlap across
/// `(base, filter, table_out)`. On any error, `*table_out` is left completely unchanged.
///
/// # Safety
/// Every pointer must either be `NULL` (rejected fail-closed) or point to valid 64-byte storage
/// with `table_out` strictly disjoint from `base` and `filter`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_lacuna_table_apply_reject(
    base: *const LmnkLacunaRuleTable,
    filter: *const LmnkRejectFilter,
    table_out: *mut LmnkLacunaRuleTable,
) -> LmnkStatus {
    ffi_guard(|| {
        // Stage 1: all required top-level pointers non-null (-2).
        if let Err(code) = ffi_ptr::check_non_null(base) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_non_null(filter) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_non_null(table_out) {
            return code;
        }
        // Stage 2: alignment (-3).
        if let Err(code) = ffi_ptr::check_aligned(base) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_aligned(filter) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_aligned(table_out) {
            return code;
        }
        // Stage 4: pairwise overlap (-7) strictly before `&mut`.
        let table_bytes = size_of::<LmnkLacunaRuleTable>();
        let filter_bytes = size_of::<LmnkRejectFilter>();
        let out_r = (table_out.addr(), table_bytes);
        let base_r = (base.addr(), table_bytes);
        let filter_r = (filter.addr(), filter_bytes);
        if let Err(code) = ffi_ptr::check_disjoint(out_r, &[base_r, filter_r]) {
            return code;
        }
        // SAFETY: Stages 1-4 verified above; delegates strictly to audited `ffi_ptr::*`.
        let (base_slice, filter_slice, out_slot) = match unsafe {
            (|| -> Result<_, LmnkStatus> {
                let base_slice = ffi_ptr::read_slice_bounded(
                    base,
                    1,
                    table_bytes,
                    LMNK_ERR_INVALID_ARGUMENT,
                    &[],
                )?;
                let filter_slice = ffi_ptr::read_slice_bounded(
                    filter,
                    1,
                    filter_bytes,
                    LMNK_ERR_INVALID_ARGUMENT,
                    &[],
                )?;
                let (op, olen) = ffi_ptr::check_out_unversioned_ptr(table_out, &[])?;
                let out_raw = ffi_ptr::raw_mut_uninit_bytes(op, olen, olen, &[])?;
                let out_slot: ffi_ptr::OutPrefixSlot<'_, LmnkLacunaRuleTable> =
                    ffi_ptr::out_slot_unversioned(out_raw);
                Ok((base_slice, filter_slice, out_slot))
            })()
        } {
            Ok(v) => v,
            Err(code) => return code,
        };
        // Stage 5 (-1) precedes Stage 6 (-10): validate filter codes before base table state.
        let Ok(rej) = RejectFilter::try_from_bytes(filter_slice[0].packed) else {
            return LMNK_ERR_INVALID_ARGUMENT;
        };
        let Ok(base_tbl) = LacunaRuleTable::try_from_bytes(base_slice[0].packed) else {
            return LMNK_ERR_INVALID_STATE;
        };
        match rej.apply_to(&base_tbl) {
            Ok(composed) => {
                out_slot.write(LmnkLacunaRuleTable {
                    packed: *composed.as_bytes(),
                });
                LMNK_OK
            }
            Err(_) => LMNK_ERR_INVALID_ARGUMENT,
        }
    })
}
