// name: src/core/src/compose/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic non-saturating 16-slot x 64-element signed Q0.7/Q0.15 vector composer
//! ([`ComposedVector64`], [`compose_signed_slots_16x64`], [`compose_from_decision`]).
//!
//! Normalizes by `max(W_source, W_active)` via loop-hoisted integer restoring division (`0 fdiv`,
//! `0 idiv`, `0 float`, `0 alloc`), dispatching to the isolated compile-time AVX2 leaf when
//! `target_arch = "x86_64"`, `target_feature = "avx2"`, and `not(miri)` all hold.

#![deny(missing_docs)]

use core::mem::{align_of, size_of};

use liminika_kernel::{KernelDecision, MAX_LANES};
use liminika_liminal::branchless_select_u32;

use crate::invariants::{
    ALL_SLOTS_MASK, POD_SIZE_ALIGNED64, POD_SIZE_COMPOSED_VECTOR64, SLOT_COUNT, VECTOR_LEN,
};

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(miri)))]
mod avx2;
mod scalar;

/// Dual-precision 192-byte (`#[repr(C, align(64))]`, zero implicit padding) output of
/// [`compose_signed_slots_16x64`].
///
/// Both arrays are derived in one branchless pass from the wide `i32` Q22 accumulator:
/// - `q7`: symmetric signed Q0.7 elements in `[-127, 127]`.
/// - `q15`: sub-LSB signed Q0.15 elements in `[-32512, 32512]` (`256 = 1 Q0.7 LSB`), preventing
///   quantization-to-zero dead zones under fractional slot weights or bound contractions.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComposedVector64 {
    /// Symmetric signed Q0.7 elements (`[-127, 127]`).
    pub q7: [i8; VECTOR_LEN],
    /// Sub-LSB symmetric signed Q0.15 elements (`[-32512, 32512]`).
    pub q15: [i16; VECTOR_LEN],
}

impl ComposedVector64 {
    /// Returns an all-zero fail-closed [`ComposedVector64`].
    #[inline(always)]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            q7: [0i8; VECTOR_LEN],
            q15: [0i16; VECTOR_LEN],
        }
    }

    /// Returns `true` when every `q7` and `q15` element is identically `0`.
    #[inline]
    #[must_use]
    pub const fn is_zero(&self) -> bool {
        let mut i = 0usize;
        while i < VECTOR_LEN {
            if self.q7[i] != 0 || self.q15[i] != 0 {
                return false;
            }
            i += 1;
        }
        true
    }
}

impl Default for ComposedVector64 {
    #[inline(always)]
    fn default() -> Self {
        Self::zeroed()
    }
}

/// Request descriptor for [`compose_signed_slots_16x64`] and [`compose_signed_slots_16x64_scalar`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComposeRequest {
    /// Per-slot unsigned weight magnitudes (`0..=255`).
    pub weights_q7: [u8; SLOT_COUNT],
    /// Number of valid populated slots (`0..=16`).
    pub slot_count: u8,
    /// Bitmask of source slots contributing to the baseline denominator `W_source`.
    pub source_mask: u16,
    /// Bitmask of positively weighted slots (`+w`).
    pub pull_mask: u16,
    /// Bitmask of negatively weighted slots (`-w`; overlaps with `pull_mask` cancel to `0`).
    pub reject_mask: u16,
    /// Global Q0.7 contraction scale (`0..=128`; `0` yields zero output).
    pub global_scale_q7: u8,
}

#[inline(always)]
const fn select_i32(cond: bool, a: i32, b: i32) -> i32 {
    let mask = 0u32.wrapping_sub(cond as u32);
    (((a as u32) & mask) | ((b as u32) & !mask)) as i32
}

#[inline]
const fn prepare_weights_and_mult(req: &ComposeRequest) -> Option<([i32; SLOT_COUNT], i32)> {
    let max_slots = SLOT_COUNT as u8;
    let valid_mask: u16 = if req.slot_count >= max_slots {
        ALL_SLOTS_MASK
    } else if req.slot_count == 0 {
        0
    } else {
        (1u16 << req.slot_count) - 1
    };

    let eff_pull = (req.pull_mask & !req.reject_mask) & valid_mask;
    let eff_reject = (req.reject_mask & !req.pull_mask) & valid_mask;
    let active_mask = eff_pull | eff_reject;
    if active_mask == 0 || req.global_scale_q7 == 0 {
        return None;
    }

    let eff_source = req.source_mask & valid_mask;
    let mut w_source: u32 = 0;
    let mut w_active: u32 = 0;
    let mut signed_weights = [0i32; SLOT_COUNT];
    let mut k = 0usize;
    while k < SLOT_COUNT {
        let bit = 1u16 << k;
        let w = req.weights_q7[k] as u32;
        let in_source = (eff_source & bit) != 0;
        let is_pull = (eff_pull & bit) != 0;
        let is_reject = (eff_reject & bit) != 0;
        w_source += branchless_select_u32(in_source, w, 0);
        w_active += branchless_select_u32(is_pull | is_reject, w, 0);
        let w_i32 = w as i32;
        signed_weights[k] = select_i32(is_pull, w_i32, select_i32(is_reject, -w_i32, 0));
        k += 1;
    }

    let denom = branchless_select_u32(w_source >= w_active, w_source, w_active);
    if denom == 0 {
        return None;
    }
    let mult_q22 = scalar::restoring_div_round_q22(req.global_scale_q7, denom) as i32;
    Some((signed_weights, mult_q22))
}

/// Portable scalar entry point always compiled on all targets (including AVX2 builds) for
/// deterministic cross-architecture verification and bit-exact AVX2 parity testing.
#[inline]
#[must_use]
pub const fn compose_signed_slots_16x64_scalar(
    slots: &[[i8; VECTOR_LEN]; SLOT_COUNT],
    req: &ComposeRequest,
) -> ComposedVector64 {
    let Some((signed_weights, mult_q22)) = prepare_weights_and_mult(req) else {
        return ComposedVector64::zeroed();
    };
    scalar::compose_signed_slots_16x64_scalar_core(slots, &signed_weights, mult_q22)
}

/// Composes up to `16` signed Q0.7 vectors (`16 x 64`) without intermediate `i8` saturation
/// (`0 alloc`, `0 float`, `0 fdiv`, `0 idiv`), automatically using the isolated AVX2 SIMD leaf
/// when compiled with `x86_64 + avx2` (non-Miri).
#[inline]
#[must_use]
pub fn compose_signed_slots_16x64(
    slots: &[[i8; VECTOR_LEN]; SLOT_COUNT],
    req: &ComposeRequest,
) -> ComposedVector64 {
    let Some((signed_weights, mult_q22)) = prepare_weights_and_mult(req) else {
        return ComposedVector64::zeroed();
    };
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(miri)))]
    {
        avx2::compose_signed_slots_16x64_avx2_core(slots, &signed_weights, mult_q22)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", not(miri))))]
    {
        scalar::compose_signed_slots_16x64_scalar_core(slots, &signed_weights, mult_q22)
    }
}

/// Direct `Lv.1 kernel -> Lv.2 core` bridge composing per-lane vectors directly from a
/// [`KernelDecision`]:
/// - **Calm early return** (`decision.early_calm_return == true`): returns `None` immediately
///   (zero composition compute).
/// - **Fail-closed safety**: faulted or `ensemble_k == 0` decisions return `None`.
/// - **Zero union-veto leakage**: only lanes present in `decision.ensemble.active_lane_mask`
///   receive their normalized `lane_weights_q7` (vetoed/dropped lanes receive weight `0` and bit
///   `0` in `pull_mask`).
/// - **Monotonic contraction**: output scales smoothly by `decision.pulse.headroom_q7`.
#[inline]
#[must_use]
pub fn compose_from_decision(
    decision: &KernelDecision,
    lane_vectors: &[[i8; VECTOR_LEN]; MAX_LANES],
) -> Option<ComposedVector64> {
    if decision.early_calm_return
        || decision.pulse.is_fault()
        || decision.ensemble.ensemble_k == 0
        || decision.ensemble.active_lane_mask == 0
    {
        return None;
    }

    let mut slots = [[0i8; VECTOR_LEN]; SLOT_COUNT];
    let mut weights = [0u8; SLOT_COUNT];
    let active = decision.ensemble.active_lane_mask;
    let mut l = 0usize;
    while l < MAX_LANES {
        if ((active >> l) & 1) != 0 {
            slots[l] = lane_vectors[l];
            weights[l] = decision.ensemble.lane_weights_q7[l];
        }
        l += 1;
    }

    let mask_u16 = active as u16;
    let req = ComposeRequest {
        weights_q7: weights,
        slot_count: MAX_LANES as u8,
        source_mask: mask_u16,
        pull_mask: mask_u16,
        reject_mask: 0,
        global_scale_q7: decision.pulse.headroom_q7,
    };
    Some(compose_signed_slots_16x64(&slots, &req))
}

const _: () = {
    assert!(size_of::<ComposedVector64>() == POD_SIZE_COMPOSED_VECTOR64);
    assert!(align_of::<ComposedVector64>() == POD_SIZE_ALIGNED64);
};

#[cfg(test)]
mod tests {
    use core::mem::offset_of;

    use super::*;

    #[test]
    fn composer_layout_and_avx2_scalar_bit_parity() {
        assert_eq!(offset_of!(ComposedVector64, q7), 0);
        assert_eq!(offset_of!(ComposedVector64, q15), 64);

        let mut slots = [[0i8; VECTOR_LEN]; SLOT_COUNT];
        for (s, row) in slots.iter_mut().enumerate() {
            for (e, cell) in row.iter_mut().enumerate() {
                let raw = ((s as i32) * 17 - (e as i32) * 5 + 31) % 256 - 128;
                *cell = raw as i8;
            }
        }
        // Include extreme i8::MIN (-128) to verify identical sanitization to -127.
        slots[0][0] = i8::MIN;
        slots[1][1] = 127;

        let req = ComposeRequest {
            weights_q7: [40, 35, 25, 28, 12, 0, 18, 9, 50, 11, 0, 7, 19, 23, 5, 3],
            slot_count: 16,
            source_mask: 0xFFFF,
            pull_mask: 0b0011_0101_1010_1111,
            reject_mask: 0b1100_1010_0101_0000,
            global_scale_q7: 96,
        };

        let dispatch_out = compose_signed_slots_16x64(&slots, &req);
        let scalar_out = compose_signed_slots_16x64_scalar(&slots, &req);
        assert_eq!(dispatch_out, scalar_out);
        assert!(!dispatch_out.is_zero());

        // Overlapping pull & reject bits cancel identically to zero.
        let cancel_req = ComposeRequest {
            pull_mask: 0b0011,
            reject_mask: 0b0011,
            ..req
        };
        assert!(compose_signed_slots_16x64(&slots, &cancel_req).is_zero());
    }
}
