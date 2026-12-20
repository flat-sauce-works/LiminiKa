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

use liminika_liminal::{
    ConfinedShadowFrame, PublicShadowFrame, SHADOW_MAX_BRANCHES, SHADOW_NO_SELECTION,
    SHADOW_ZONE_CONFINED, SHADOW_ZONE_PUBLIC_ONLY, ShadowBranch, ShadowError, scrub_bytes_in_place,
};

use crate::types::{
    LMNK_ERR_INVALID_ARGUMENT, LMNK_ERR_LOCAL_CONTAMINATION, LMNK_ERR_STRUCT_SIZE, LMNK_OK,
    LmnkShadowSelectParams, LmnkShadowVerdict, LmnkStatus,
};
use crate::{ffi_guard, ffi_ptr};

/// RAII stack scratch buffer scrubbed via `scrub_bytes_in_place` on every exit path when
/// evaluating `SHADOW_ZONE_CONFINED` inputs.
struct ShadowStackScrubber {
    raw_params: [u8; size_of::<LmnkShadowSelectParams>()],
    active: bool,
}

impl ShadowStackScrubber {
    #[inline]
    fn new(zone_mode: u8, p: &LmnkShadowSelectParams) -> Self {
        let mut raw_params = [0u8; size_of::<LmnkShadowSelectParams>()];
        let active = zone_mode == SHADOW_ZONE_CONFINED;
        if active {
            raw_params[0..4].copy_from_slice(&p.struct_size.to_le_bytes());
            raw_params[4] = p.zone_mode;
            raw_params[5] = p.active_mask;
            raw_params[6] = p.required_mask;
            raw_params[7] = p.flags;
            let mut i = 0usize;
            while i < SHADOW_MAX_BRANCHES {
                let off = 8 + i * 16;
                let b = p.branches[i];
                raw_params[off] = b.lacuna;
                raw_params[off + 1] = b.flags;
                raw_params[off + 2..off + 4].copy_from_slice(&b.reserved.to_le_bytes());
                raw_params[off + 4..off + 8].copy_from_slice(&b.cost.to_le_bytes());
                raw_params[off + 8..off + 12].copy_from_slice(&b.branch_tag.to_le_bytes());
                raw_params[off + 12..off + 16].copy_from_slice(&b.reserved_tail.to_le_bytes());
                i += 1;
            }
            raw_params[72..80].copy_from_slice(&p.reserved_tail.to_le_bytes());
        }
        Self { raw_params, active }
    }
}

impl Drop for ShadowStackScrubber {
    fn drop(&mut self) {
        if self.active {
            scrub_bytes_in_place(&mut self.raw_params);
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
        let (mut p, verdict_slot) = match unsafe {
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
                let p = ffi_ptr::decode_prefix_input::<LmnkShadowSelectParams>(in_raw)?;
                Ok((p, verdict_slot))
            })()
        } {
            Ok(v) => v,
            Err(code) => return code,
        };

        let is_confined = p.zone_mode == SHADOW_ZONE_CONFINED;
        let _scrubber = ShadowStackScrubber::new(p.zone_mode, &p);

        if p.flags != 0 || p.reserved_tail != 0 {
            if is_confined {
                p = LmnkShadowSelectParams::default();
                let _ = core::hint::black_box(&p);
            }
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        let mut branches = [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES];
        let mut i = 0usize;
        while i < SHADOW_MAX_BRANCHES {
            let raw = p.branches[i];
            if raw.reserved != 0 || raw.reserved_tail != 0 {
                if is_confined {
                    p = LmnkShadowSelectParams::default();
                    branches = [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES];
                    let _ = core::hint::black_box((&p, &branches));
                }
                return LMNK_ERR_INVALID_ARGUMENT;
            }
            let Ok(decoded) =
                ShadowBranch::try_from_raw(raw.lacuna, raw.flags, raw.cost, raw.branch_tag)
            else {
                if is_confined {
                    p = LmnkShadowSelectParams::default();
                    branches = [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES];
                    let _ = core::hint::black_box((&p, &branches));
                }
                return LMNK_ERR_INVALID_ARGUMENT;
            };
            branches[i] = decoded;
            i += 1;
        }

        let mut verdict = match p.zone_mode {
            SHADOW_ZONE_PUBLIC_ONLY => {
                let frame =
                    match PublicShadowFrame::try_new(branches, p.active_mask, p.required_mask) {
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
                let Ok(frame) =
                    ConfinedShadowFrame::try_new(branches, p.active_mask, p.required_mask)
                else {
                    p = LmnkShadowSelectParams::default();
                    branches = [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES];
                    let _ = core::hint::black_box((&p, &branches));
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
                    reserved_tail: 0,
                }
            }
            _ => return LMNK_ERR_INVALID_ARGUMENT,
        };

        verdict_slot.write(verdict);
        if is_confined {
            p = LmnkShadowSelectParams::default();
            branches = [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES];
            verdict = LmnkShadowVerdict::default();
            let _ = core::hint::black_box((&p, &branches, &verdict));
        }
        LMNK_OK
    })
}
