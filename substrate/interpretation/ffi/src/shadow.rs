// name: substrate/interpretation/ffi/src/shadow.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Category 3b: Strict width-4 zone-typed `Shadow` convergence C-ABI export
//! (`lmnk_shadow_select_best`).
//!
//! Routes `SHADOW_ZONE_PUBLIC_ONLY (0)` strictly through [`liminika_liminal::PublicShadowFrame`]
//! and `SHADOW_ZONE_CONFINED (1)` strictly through [`liminika_liminal::ConfinedShadowFrame`],
//! guaranteeing 1:1 single-implementation parity between Rust and C-ABI callers (`0 alloc`,
//! `0 float`, natural `alignof(u64)` PODs, bidirectional Prefix-Compat with `min_size = 80/24 B`).
//! Temporary stack scratch buffers holding `SHADOW_ZONE_CONFINED` branch inputs are explicitly
//! scrubbed via [`liminika_liminal::scrub_bytes_in_place`] before returning on every path.

use core::mem::size_of;
use core::sync::atomic::{Ordering, compiler_fence};

use liminika_liminal::{
    ConfinedShadowFrame, PublicShadowFrame, SHADOW_BRANCH_FLAG_CONFINED, SHADOW_MAX_BRANCHES,
    SHADOW_NO_SELECTION, SHADOW_ZONE_CONFINED, SHADOW_ZONE_PUBLIC_ONLY, ShadowBranch, ShadowError,
};

use crate::types::{
    LMNK_ERR_INVALID_ARGUMENT, LMNK_ERR_LOCAL_CONTAMINATION, LMNK_ERR_STRUCT_SIZE, LMNK_OK,
    LmnkShadowSelectParams, LmnkShadowVerdict, LmnkStatus,
};
use crate::{ffi_guard, ffi_ptr};

/// RAII stack scratch container owning the real local evaluation state for
/// [`lmnk_shadow_select_best`] (`0 unsafe`).
///
/// Unconditionally zeroes and compiler-barriers `params`, `branches`, `confined_frame`, and
/// `verdict` on every exit path (including `ZoneViolation`, unknown `zone_mode`, and validation
/// errors) whenever `zone_mode != SHADOW_ZONE_PUBLIC_ONLY` or any branch carries
/// `SHADOW_BRANCH_FLAG_CONFINED`.
struct ShadowEvalScratch {
    params: LmnkShadowSelectParams,
    branches: [ShadowBranch; SHADOW_MAX_BRANCHES],
    confined_frame: ConfinedShadowFrame,
    verdict: LmnkShadowVerdict,
    scrub_on_drop: bool,
}

impl ShadowEvalScratch {
    #[inline]
    fn new(params: LmnkShadowSelectParams) -> Self {
        let mut has_confined_branch = false;
        let mut i = 0usize;
        while i < SHADOW_MAX_BRANCHES {
            if (params.branches[i].flags & SHADOW_BRANCH_FLAG_CONFINED) != 0 {
                has_confined_branch = true;
            }
            i += 1;
        }
        let scrub_on_drop = params.zone_mode != SHADOW_ZONE_PUBLIC_ONLY || has_confined_branch;
        let confined_frame = match ConfinedShadowFrame::try_new(
            [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES],
            0,
            0,
        ) {
            Ok(f) => f,
            Err(_) => unreachable!(),
        };
        Self {
            params,
            branches: [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES],
            confined_frame,
            verdict: LmnkShadowVerdict::default(),
            scrub_on_drop,
        }
    }
}

impl Drop for ShadowEvalScratch {
    fn drop(&mut self) {
        if self.scrub_on_drop {
            self.params = LmnkShadowSelectParams::default();
            self.branches = [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES];
            if let Ok(empty_frame) =
                ConfinedShadowFrame::try_new([ShadowBranch::inactive(); SHADOW_MAX_BRANCHES], 0, 0)
            {
                self.confined_frame = empty_frame;
            }
            self.verdict = LmnkShadowVerdict::default();
            let _ = core::hint::black_box((
                &mut self.params,
                &mut self.branches,
                &mut self.confined_frame,
                &mut self.verdict,
            ));
            compiler_fence(Ordering::SeqCst);
        }
    }
}

/// Executes one strict width-4 zone-typed `Shadow` branch convergence step (`0 alloc`, `0 float`,
/// `0 liminika-runtime` dependency), delegating directly to [`liminika_liminal::PublicShadowFrame`]
/// (`zone_mode == 0`) or [`liminika_liminal::ConfinedShadowFrame`] (`zone_mode == 1`).
///
/// Enforces `min_size = 80 B` on `params` and `min_size = 24 B` on `out_verdict` (preventing
/// mid-array truncation while supporting `v1.x` forward-extension tails), rejects non-zero reserved
/// words across all 4 branch slots, unknown flags, simultaneous `VETOED | MASKED`, invalid masks,
/// inactive non-zero slots, and invalid `lacuna` discriminants with [`LMNK_ERR_INVALID_ARGUMENT`].
/// Rejects `CONFINED` branches in `PublicOnly` mode with [`LMNK_ERR_LOCAL_CONTAMINATION`].
/// On any error, `*out_verdict` is left completely unchanged.
///
/// # Safety
/// `params` and `out_verdict` must either be `NULL` (rejected fail-closed) or point to valid
/// non-overlapping `alignof(uint64_t)` storage with initialized leading `struct_size` members.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_shadow_select_best(
    params: *const LmnkShadowSelectParams,
    out_verdict: *mut LmnkShadowVerdict,
) -> LmnkStatus {
    ffi_guard(|| {
        // SAFETY: Delegates strictly to audited `ffi_ptr::*` helpers enforcing non-null,
        // alignment, `struct_size` Prefix-Compat bounds, and full caller_size-width disjointness.
        let (p, verdict_slot) = match unsafe {
            (|| -> Result<_, LmnkStatus> {
                let head_ptr = ffi_ptr::prefix_head_ptr(out_verdict, &[])?;
                let head = ffi_ptr::read_slice_bounded(
                    head_ptr,
                    1,
                    ffi_ptr::PREFIX_HEAD_BYTES,
                    LMNK_ERR_STRUCT_SIZE,
                    &[],
                )?;
                let out_sz = ffi_ptr::validate_prefix_size::<LmnkShadowVerdict>(
                    ffi_ptr::mut_ptr_addr(out_verdict),
                    head,
                    &[],
                )?;
                let out_raw = ffi_ptr::raw_mut_uninit_bytes(
                    ffi_ptr::out_bytes_ptr(out_verdict),
                    out_sz,
                    ffi_ptr::max_prefix_size::<LmnkShadowVerdict>(),
                    &[],
                )?;
                let verdict_slot: ffi_ptr::OutPrefixSlot<'_, LmnkShadowVerdict> =
                    ffi_ptr::out_slot_versioned(out_raw);
                let out_r = ffi_ptr::out_slot_range(&verdict_slot);
                let in_hp = ffi_ptr::prefix_const_head_ptr(params, &[out_r])?;
                let in_head = ffi_ptr::read_slice_bounded(
                    in_hp,
                    1,
                    ffi_ptr::PREFIX_HEAD_BYTES,
                    LMNK_ERR_STRUCT_SIZE,
                    &[out_r],
                )?;
                let in_sz = ffi_ptr::validate_prefix_size::<LmnkShadowSelectParams>(
                    ffi_ptr::const_ptr_addr(params),
                    in_head,
                    &[out_r],
                )?;
                let in_raw = ffi_ptr::read_slice_bounded(
                    ffi_ptr::prefix_const_bytes_ptr(params),
                    in_sz,
                    ffi_ptr::max_prefix_size::<LmnkShadowSelectParams>(),
                    LMNK_ERR_STRUCT_SIZE,
                    &[out_r],
                )?;
                let p = ffi_ptr::decode_shadow_select_params_scrubbed(in_raw)?;
                Ok((p, verdict_slot))
            })()
        } {
            Ok(v) => v,
            Err(code) => return code,
        };

        let mut scratch = ShadowEvalScratch::new(p);

        if scratch.params.flags != 0 || scratch.params.reserved_tail != 0 {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        let mut i = 0usize;
        while i < SHADOW_MAX_BRANCHES {
            let raw = scratch.params.branches[i];
            if raw.reserved != 0 || raw.reserved_tail != 0 {
                return LMNK_ERR_INVALID_ARGUMENT;
            }
            let Ok(decoded) =
                ShadowBranch::try_from_raw(raw.lacuna, raw.flags, raw.cost, raw.branch_tag)
            else {
                return LMNK_ERR_INVALID_ARGUMENT;
            };
            scratch.branches[i] = decoded;
            i += 1;
        }

        scratch.verdict = match scratch.params.zone_mode {
            SHADOW_ZONE_PUBLIC_ONLY => {
                let frame = match PublicShadowFrame::try_new(
                    scratch.branches,
                    scratch.params.active_mask,
                    scratch.params.required_mask,
                ) {
                    Ok(f) => f,
                    Err(ShadowError::ZoneViolation) => {
                        return LMNK_ERR_LOCAL_CONTAMINATION;
                    }
                    Err(_) => return LMNK_ERR_INVALID_ARGUMENT,
                };
                let v = frame.select_best();
                LmnkShadowVerdict {
                    struct_size: size_of::<LmnkShadowVerdict>() as u32,
                    status: v.status().code(),
                    outcome_lacuna: v.outcome_lacuna().code(),
                    selected_slot: v.selected_slot().unwrap_or(SHADOW_NO_SELECTION),
                    why_rejected_mask: v.why_rejected_mask(),
                    selected_cost: v.selected_cost(),
                    selected_branch_tag: v.selected_branch_tag(),
                    reserved_tail: 0,
                }
            }
            SHADOW_ZONE_CONFINED => {
                let Ok(frame) = ConfinedShadowFrame::try_new(
                    scratch.branches,
                    scratch.params.active_mask,
                    scratch.params.required_mask,
                ) else {
                    return LMNK_ERR_INVALID_ARGUMENT;
                };
                scratch.confined_frame = frame;
                let v = scratch.confined_frame.select_best();
                LmnkShadowVerdict {
                    struct_size: size_of::<LmnkShadowVerdict>() as u32,
                    status: v.status().code(),
                    outcome_lacuna: v.outcome_lacuna().code(),
                    selected_slot: v.selected_slot().unwrap_or(SHADOW_NO_SELECTION),
                    why_rejected_mask: v.why_rejected_mask(),
                    selected_cost: v.selected_cost(),
                    selected_branch_tag: v.selected_branch_tag(),
                    reserved_tail: 0,
                }
            }
            _ => return LMNK_ERR_INVALID_ARGUMENT,
        };

        verdict_slot.write(scratch.verdict);
        LMNK_OK
    })
}
