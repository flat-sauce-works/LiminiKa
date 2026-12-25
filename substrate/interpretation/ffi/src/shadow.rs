// name: substrate/interpretation/ffi/src/shadow.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Category 3b: Strict width-4 zone-typed `Shadow` convergence C-ABI export
//! (`lmnk_shadow_select_best`).
//!
//! Routes `SHADOW_ZONE_PUBLIC_ONLY (0)` strictly through [`liminika_liminal::PublicShadowFrame`]
//! and `SHADOW_ZONE_CONFINED (1)` strictly through [`liminika_liminal::ConfinedShadowFrame`],
//! guaranteeing 1:1 single-implementation parity between Rust and C-ABI callers (`0 alloc`,
//! `0 float`, natural `alignof(u64)` PODs, bidirectional Prefix-Compat with `min_size = 80/24 B`).
//!
//! Logical Stack-Buffer Scrubbing Boundary (Safe Rust, `0` extra `unsafe`):
//! - Input bytes (`80 B`) and encoded output bytes (`24 B`) live exclusively in pure byte arrays
//!   owned by a stack RAII guard whose [`Drop`] unconditionally invokes
//!   [`liminika_liminal::scrub_bytes_in_place`] on every exit path (`Confined`, `PublicOnly`
//!   `ZoneViolation`, unknown `zone_mode`, or validation errors), avoiding by-value struct copies
//!   of `LmnkShadowSelectParams`, `[ShadowBranch; 4]`, `ConfinedShadowFrame`, or
//!   `LmnkShadowVerdict`.
//! - Safe Rust guarantees zeroization of these logical stack buffers before return; register
//!   spills emitted by the optimizing backend remain an inherent compiler-level boundary.

use core::sync::atomic::{Ordering, compiler_fence};

use liminika_liminal::{
    ConfinedShadowFrame, PublicShadowFrame, SHADOW_MAX_BRANCHES, SHADOW_NO_SELECTION,
    SHADOW_ZONE_CONFINED, SHADOW_ZONE_PUBLIC_ONLY, ShadowBranch, ShadowError, scrub_bytes_in_place,
};

use crate::types::{
    LMNK_ERR_INVALID_ARGUMENT, LMNK_ERR_LOCAL_CONTAMINATION, LMNK_ERR_POLICY_INVALID,
    LMNK_ERR_STRUCT_SIZE, LMNK_OK, LmnkShadowSelectParams, LmnkShadowVerdict, LmnkStatus,
};
use crate::{ffi_guard, ffi_ptr};

const SHADOW_VERDICT_BYTES: usize = core::mem::size_of::<LmnkShadowVerdict>();

/// RAII stack scratch container owning the pure-byte input/output staging buffers and in-place
/// branch array for [`lmnk_shadow_select_best`] (`0 unsafe`).
///
/// Unconditionally scrubs `params_bytes` (`80 B`) and `verdict_bytes` (`24 B`) via
/// [`scrub_bytes_in_place`] and zeroes `branches` with a compiler fence on EVERY exit path
/// (including `ZoneViolation`, unknown `zone_mode`, and validation failures).
struct ShadowEvalScratch {
    params_bytes: [u8; ffi_ptr::SHADOW_SELECT_PARAMS_BYTES],
    verdict_bytes: [u8; SHADOW_VERDICT_BYTES],
    branches: [ShadowBranch; SHADOW_MAX_BRANCHES],
}

impl ShadowEvalScratch {
    #[inline]
    const fn new() -> Self {
        Self {
            params_bytes: [0u8; ffi_ptr::SHADOW_SELECT_PARAMS_BYTES],
            verdict_bytes: [0u8; SHADOW_VERDICT_BYTES],
            branches: [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES],
        }
    }
}

impl Drop for ShadowEvalScratch {
    fn drop(&mut self) {
        scrub_bytes_in_place(&mut self.params_bytes);
        scrub_bytes_in_place(&mut self.verdict_bytes);
        self.branches = [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES];
        let _ = core::hint::black_box(&mut self.branches);
        compiler_fence(Ordering::SeqCst);
    }
}

#[inline(always)]
fn read_le_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline(always)]
fn read_le_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline(always)]
fn read_le_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

#[inline(always)]
fn encode_verdict_bytes(
    dst: &mut [u8; SHADOW_VERDICT_BYTES],
    status: u8,
    outcome_lacuna: u8,
    selected_slot: u8,
    why_rejected_mask: u8,
    selected_cost: u32,
    selected_branch_tag: u32,
) {
    dst[0..4].copy_from_slice(&(SHADOW_VERDICT_BYTES as u32).to_le_bytes());
    dst[4] = status;
    dst[5] = outcome_lacuna;
    dst[6] = selected_slot;
    dst[7] = why_rejected_mask;
    dst[8..12].copy_from_slice(&selected_cost.to_le_bytes());
    dst[12..16].copy_from_slice(&selected_branch_tag.to_le_bytes());
    dst[16..24].fill(0);
}

#[inline(always)]
fn map_shadow_err(err: ShadowError) -> LmnkStatus {
    match err {
        ShadowError::ZoneViolation => LMNK_ERR_LOCAL_CONTAMINATION,
        ShadowError::InvalidRequiredMask | ShadowError::ConflictingBranchFlags => {
            LMNK_ERR_POLICY_INVALID
        }
        _ => LMNK_ERR_INVALID_ARGUMENT,
    }
}

/// Executes one strict width-4 zone-typed `Shadow` branch convergence step (`0 alloc`, `0 float`,
/// `0 liminika-runtime` dependency), delegating directly to [`liminika_liminal::PublicShadowFrame`]
/// (`zone_mode == 0`) or [`liminika_liminal::ConfinedShadowFrame`] (`zone_mode == 1`).
///
/// Enforces `min_size = 80 B` on `params` and `min_size = 24 B` on `verdict_out` (preventing
/// mid-array truncation while supporting `v1.x` forward-extension tails), rejects non-zero reserved
/// words across all 4 branch slots, unknown flags, invalid masks, inactive non-zero slots, and
/// invalid `lacuna` discriminants with [`LMNK_ERR_INVALID_ARGUMENT`], rejects invalid
/// `required_mask` or simultaneous `VETOED | MASKED` policy combinations with
/// [`LMNK_ERR_POLICY_INVALID`], and rejects `CONFINED` branches in `PublicOnly` mode with
/// [`LMNK_ERR_LOCAL_CONTAMINATION`]. On any error, `*verdict_out` is left completely unchanged.
///
/// # Safety
/// `params` and `verdict_out` must either be `NULL` (rejected fail-closed) or point to valid
/// non-overlapping `alignof(uint64_t)` storage with initialized leading `struct_size` members.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_shadow_select_best(
    params: *const LmnkShadowSelectParams,
    verdict_out: *mut LmnkShadowVerdict,
) -> LmnkStatus {
    ffi_guard(|| {
        // Stage 1: all required top-level pointers non-null (-2).
        if let Err(code) = ffi_ptr::check_non_null(params) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_non_null(verdict_out) {
            return code;
        }
        // Stage 2: all non-null top-level pointers naturally aligned (-3).
        if let Err(code) = ffi_ptr::check_aligned(params) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_aligned(verdict_out) {
            return code;
        }

        let mut scratch = ShadowEvalScratch::new();

        // SAFETY: Stages 1-2 verified above; delegates strictly to audited `ffi_ptr::*` helpers
        // reading immutable `struct_size` heads (Stage 3, -4), verifying full caller_size-width
        // disjointness BEFORE forming any `&mut` slice (Stage 4, -7), and copying the input prefix
        // directly into `scratch.params_bytes` (`80 B`) without by-value struct copies.
        let verdict_slot = match unsafe {
            (|| -> Result<_, LmnkStatus> {
                let in_head = ffi_ptr::read_slice_bounded(
                    ffi_ptr::prefix_head_u32_ptr(params),
                    1,
                    ffi_ptr::PREFIX_HEAD_BYTES,
                    LMNK_ERR_STRUCT_SIZE,
                    &[],
                )?;
                let in_sz = ffi_ptr::validate_prefix_head::<LmnkShadowSelectParams>(
                    ffi_ptr::const_ptr_addr(params),
                    in_head,
                )?;
                let out_head = ffi_ptr::read_slice_bounded(
                    ffi_ptr::prefix_mut_head_u32_ptr(verdict_out),
                    1,
                    ffi_ptr::PREFIX_HEAD_BYTES,
                    LMNK_ERR_STRUCT_SIZE,
                    &[],
                )?;
                let out_sz = ffi_ptr::validate_prefix_head::<LmnkShadowVerdict>(
                    ffi_ptr::mut_ptr_addr(verdict_out),
                    out_head,
                )?;
                let in_r = (ffi_ptr::const_ptr_addr(params), in_sz);
                let out_r = (ffi_ptr::mut_ptr_addr(verdict_out), out_sz);
                ffi_ptr::check_disjoint(out_r, &[in_r])?;

                let in_raw = ffi_ptr::read_slice_bounded(
                    ffi_ptr::prefix_const_bytes_ptr(params),
                    in_sz,
                    ffi_ptr::max_prefix_size::<LmnkShadowSelectParams>(),
                    LMNK_ERR_STRUCT_SIZE,
                    &[],
                )?;
                ffi_ptr::copy_shadow_select_bytes_into(in_raw, &mut scratch.params_bytes)?;
                let out_raw = ffi_ptr::raw_mut_uninit_bytes(
                    ffi_ptr::out_bytes_ptr(verdict_out),
                    out_sz,
                    ffi_ptr::max_prefix_size::<LmnkShadowVerdict>(),
                    &[],
                )?;
                let verdict_slot: ffi_ptr::OutPrefixSlot<'_, LmnkShadowVerdict> =
                    ffi_ptr::out_slot_versioned(out_raw);
                Ok(verdict_slot)
            })()
        } {
            Ok(v) => v,
            Err(code) => return code,
        };

        let zone_mode = scratch.params_bytes[4];
        let active_mask = scratch.params_bytes[5];
        let required_mask = scratch.params_bytes[6];
        let flags = scratch.params_bytes[7];
        let reserved_tail = read_le_u64(&scratch.params_bytes, 72);
        if flags != 0
            || reserved_tail != 0
            || (zone_mode != SHADOW_ZONE_PUBLIC_ONLY && zone_mode != SHADOW_ZONE_CONFINED)
        {
            return LMNK_ERR_INVALID_ARGUMENT;
        }

        let mut i = 0usize;
        while i < SHADOW_MAX_BRANCHES {
            let off = 8 + i * 16;
            let lacuna = scratch.params_bytes[off];
            let b_flags = scratch.params_bytes[off + 1];
            let b_reserved = read_le_u16(&scratch.params_bytes, off + 2);
            let cost = read_le_u32(&scratch.params_bytes, off + 4);
            let branch_tag = read_le_u32(&scratch.params_bytes, off + 8);
            let b_reserved_tail = read_le_u32(&scratch.params_bytes, off + 12);
            if b_reserved != 0 || b_reserved_tail != 0 {
                return LMNK_ERR_INVALID_ARGUMENT;
            }
            match ShadowBranch::try_from_raw(lacuna, b_flags, cost, branch_tag) {
                Ok(decoded) => scratch.branches[i] = decoded,
                Err(err) => return map_shadow_err(err),
            }
            i += 1;
        }

        let eval_res = match zone_mode {
            SHADOW_ZONE_PUBLIC_ONLY => PublicShadowFrame::eval_branches_into(
                &scratch.branches,
                active_mask,
                required_mask,
                |status, lacuna, slot, why_rejected, cost, tag| {
                    encode_verdict_bytes(
                        &mut scratch.verdict_bytes,
                        status.code(),
                        lacuna.code(),
                        slot.unwrap_or(SHADOW_NO_SELECTION),
                        why_rejected,
                        cost,
                        tag,
                    );
                },
            ),
            SHADOW_ZONE_CONFINED => ConfinedShadowFrame::eval_branches_into(
                &scratch.branches,
                active_mask,
                required_mask,
                |status, lacuna, slot, why_rejected, cost, tag| {
                    encode_verdict_bytes(
                        &mut scratch.verdict_bytes,
                        status.code(),
                        lacuna.code(),
                        slot.unwrap_or(SHADOW_NO_SELECTION),
                        why_rejected,
                        cost,
                        tag,
                    );
                },
            ),
            _ => return LMNK_ERR_INVALID_ARGUMENT,
        };
        if let Err(err) = eval_res {
            return map_shadow_err(err);
        }

        verdict_slot.write_versioned_le_bytes(&mut scratch.verdict_bytes);
        LMNK_OK
    })
}
