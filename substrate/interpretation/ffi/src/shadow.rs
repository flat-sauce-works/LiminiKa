// name: substrate/interpretation/ffi/src/shadow.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Category 3b: Strict width-4 zone-typed `Shadow` convergence C-ABI export
//! (`lmnk_shadow_select_best`).
//!
//! Routes `SHADOW_ZONE_PUBLIC_ONLY (0)` strictly through [`liminika_liminal::PublicShadowFrame`]
//! and `SHADOW_ZONE_CONFINED (1)` strictly through [`liminika_liminal::ConfinedShadowFrame`],
//! guaranteeing 1:1 single-implementation parity between Rust and C-ABI callers (`0 alloc`,
//! `0 float`, natural `align(4)` PODs, bidirectional Prefix-Compat with `min_size = 80/24 B`).

use core::mem::size_of;

use liminika_liminal::{
    ConfinedShadowFrame, PublicShadowFrame, SHADOW_MAX_BRANCHES, SHADOW_NO_SELECTION,
    SHADOW_ZONE_CONFINED, SHADOW_ZONE_PUBLIC_ONLY, ShadowBranch,
};

use crate::types::{
    LMNK_ERR_INVALID_ARGUMENT, LMNK_ERR_STRUCT_SIZE, LMNK_OK, LmnkShadowSelectParams,
    LmnkShadowVerdict, LmnkStatus,
};
use crate::{ffi_guard, ffi_ptr};

/// Executes one strict width-4 zone-typed `Shadow` branch convergence step (`0 alloc`, `0 float`,
/// `0 liminika-runtime` dependency), delegating directly to [`liminika_liminal::PublicShadowFrame`]
/// (`zone_mode == 0`) or [`liminika_liminal::ConfinedShadowFrame`] (`zone_mode == 1`).
///
/// Enforces `min_size = 80 B` on `params` and `min_size = 24 B` on `out_verdict` (preventing
/// mid-array truncation while supporting `v1.x` forward-extension tails), rejects non-zero reserved
/// words across all 4 branch slots, unknown flags, simultaneous `VETOED | MASKED`, invalid masks,
/// inactive non-zero slots, invalid `lacuna` discriminants, and `CONFINED` branches in
/// `PublicOnly` mode with [`LMNK_ERR_INVALID_ARGUMENT`]. On any error, `*out_verdict` is left
/// completely unchanged.
///
/// # Safety
/// `params` and `out_verdict` must either be `NULL` (rejected fail-closed) or point to valid
/// non-overlapping 4-byte aligned storage with initialized leading `struct_size` members.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_shadow_select_best(
    params: *const LmnkShadowSelectParams,
    out_verdict: *mut LmnkShadowVerdict,
) -> LmnkStatus {
    ffi_guard(|| {
        // SAFETY: Delegates strictly to audited `ffi_ptr::*` helpers enforcing non-null,
        // alignment, `struct_size` Prefix-Compat bounds, and full caller_size-width disjointness.
        let (params_copy, verdict_slot) = match unsafe {
            (|| -> Result<_, LmnkStatus> {
                let head_ptr = ffi_ptr::prefix_head_ptr(out_verdict, &[])?;
                let head = ffi_ptr::read_slice_bounded(
                    head_ptr,
                    1,
                    ffi_ptr::PREFIX_HEAD_BYTES,
                    LMNK_ERR_STRUCT_SIZE,
                    &[],
                )?;
                let verdict_slot =
                    ffi_ptr::OutPrefixSlot::from_raw_versioned_head(out_verdict, head, &[])?;
                let out_r = ffi_ptr::out_slot_range(&verdict_slot);
                let params_copy = ffi_ptr::InPrefixCopy::from_raw_disjoint(params, &[out_r])?;
                Ok((params_copy, verdict_slot))
            })()
        } {
            Ok(v) => v,
            Err(code) => return code,
        };

        let p = params_copy.get();
        if p.flags != 0 || p.reserved != [0; 8] {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        let mut branches = [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES];
        let mut i = 0usize;
        while i < SHADOW_MAX_BRANCHES {
            let raw = p.branches[i];
            if raw.reserved != 0 || raw.reserved_tail != 0 {
                return LMNK_ERR_INVALID_ARGUMENT;
            }
            let Ok(decoded) =
                ShadowBranch::try_from_raw(raw.lacuna, raw.flags, raw.cost, raw.branch_tag)
            else {
                return LMNK_ERR_INVALID_ARGUMENT;
            };
            branches[i] = decoded;
            i += 1;
        }

        let verdict = match p.zone_mode {
            SHADOW_ZONE_PUBLIC_ONLY => {
                let Ok(frame) =
                    PublicShadowFrame::try_new(branches, p.active_mask, p.required_mask)
                else {
                    return LMNK_ERR_INVALID_ARGUMENT;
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
                    reserved: [0; 8],
                }
            }
            SHADOW_ZONE_CONFINED => {
                let Ok(frame) =
                    ConfinedShadowFrame::try_new(branches, p.active_mask, p.required_mask)
                else {
                    return LMNK_ERR_INVALID_ARGUMENT;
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
                    reserved: [0; 8],
                }
            }
            _ => return LMNK_ERR_INVALID_ARGUMENT,
        };

        verdict_slot.write(verdict);
        LMNK_OK
    })
}
