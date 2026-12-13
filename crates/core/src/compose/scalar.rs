// name: crates/core/src/compose/scalar.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Portable zero-`unsafe` branchless scalar kernel for non-saturating 16x64 signed Q0.7/Q0.15
//! vector composition (`0 alloc`, `0 float`, `0 fdiv`, `0 idiv`).

#![deny(missing_docs)]

use liminika_liminal::{Q7_SHIFT, Q7_UNIT};

use super::ComposedVector64;
use crate::invariants::{
    I32_SIGN_SHIFT, Q7_SIGNED_MAX_I32, Q7_SIGNED_MIN_I8, Q7_SIGNED_MIN_I32, Q14_ROUND_HALF,
    Q14_SHIFT, Q15_SIGNED_MAX_I32, Q15_SIGNED_MIN_I32, Q22_ROUND_HALF, Q22_SHIFT,
    RESTORING_DIV_BITS, RESTORING_DIV_NUM_SHIFT, SLOT_COUNT, VECTOR_LEN,
};

#[inline(always)]
const fn select_i8(cond: bool, a: i8, b: i8) -> i8 {
    let mask = 0u8.wrapping_sub(cond as u8);
    (((a as u8) & mask) | ((b as u8) & !mask)) as i8
}

#[inline(always)]
pub(crate) const fn select_u32(cond: bool, a: u32, b: u32) -> u32 {
    let mask = 0u32.wrapping_sub(cond as u32);
    (a & mask) | (b & !mask)
}

#[inline(always)]
pub(crate) const fn select_i32(cond: bool, a: i32, b: i32) -> i32 {
    select_u32(cond, a as u32, b as u32) as i32
}

/// Branchless single-vector Q0.7/Q0.15 headroom scaler (`0 alloc`, `0 float`, `0 div`, `0 unsafe`).
///
/// Produces bit-identical `q7` and `q15` outputs to single-slot `compose_signed_slots_16x64`
/// without `1,024 B` stack staging or restoring division.
#[inline]
#[must_use]
pub(crate) const fn scale_single_vector_64_q7(
    vec: &[i8; VECTOR_LEN],
    scale_q7: u8,
) -> ComposedVector64 {
    let mut out = ComposedVector64::zeroed();
    if scale_q7 == 0 {
        return out;
    }
    let scale = if scale_q7 > Q7_UNIT {
        Q7_UNIT as i32
    } else {
        scale_q7 as i32
    };
    let round_half = 1i32 << (Q7_SHIFT - 1);
    let mut elem = 0usize;
    while elem < VECTOR_LEN {
        let raw = vec[elem];
        let q = select_i8(raw == i8::MIN, Q7_SIGNED_MIN_I8, raw) as i32;
        let prod = q * scale;
        let sign = prod >> I32_SIGN_SHIFT;
        let abs_p = (prod ^ sign).wrapping_sub(sign);
        let mag_q7 = (abs_p + round_half) >> Q7_SHIFT;
        let rounded_q7 = (mag_q7 ^ sign).wrapping_sub(sign);
        out.q7[elem] = rounded_q7 as i8;
        out.q15[elem] = (prod << 1) as i16;
        elem += 1;
    }
    out
}

/// Computes `round((min(scale_q7, 128) * 2^15) / denom)` via branchless restoring binary division
/// (`0 fdiv`, `0 idiv`, bit-identical across all targets).
#[inline]
#[must_use]
pub(crate) const fn restoring_div_round_q22(scale_q7: u8, denom: u32) -> u32 {
    let unit = Q7_UNIT as u32;
    let s = if (scale_q7 as u32) > unit {
        unit
    } else {
        scale_q7 as u32
    };
    if denom == 0 || s == 0 {
        return 0;
    }
    let num = (s << RESTORING_DIV_NUM_SHIFT) + (denom >> 1);
    let mut rem: u32 = 0;
    let mut quot: u32 = 0;
    let mut shift: u32 = RESTORING_DIV_BITS;
    while shift > 0 {
        shift -= 1;
        rem = (rem << 1) | ((num >> shift) & 1);
        let ge = rem >= denom;
        let mask = (ge as u32).wrapping_neg();
        rem -= denom & mask;
        quot = (quot << 1) | (ge as u32);
    }
    quot
}

/// Portable branchless inner kernel for non-saturating 16x64 signed vector composition.
///
/// Auto-vectorizes cleanly under `-C target-feature=+avx2,+fma` with zero `unsafe` code.
#[inline]
#[must_use]
pub(crate) const fn compose_signed_slots_16x64_scalar_core(
    slots: &[[i8; VECTOR_LEN]; SLOT_COUNT],
    signed_weights: &[i32; SLOT_COUNT],
    mult_q22: i32,
) -> ComposedVector64 {
    let mut out = ComposedVector64::zeroed();
    let mut elem = 0usize;
    while elem < VECTOR_LEN {
        let mut acc: i32 = 0;
        let mut k = 0usize;
        while k < SLOT_COUNT {
            let raw = slots[k][elem];
            let q = select_i8(raw == i8::MIN, Q7_SIGNED_MIN_I8, raw) as i32;
            acc = acc.wrapping_add(signed_weights[k].wrapping_mul(q));
            k += 1;
        }
        let prod = acc.wrapping_mul(mult_q22);
        let sign = prod >> I32_SIGN_SHIFT;
        let abs_p = (prod ^ sign).wrapping_sub(sign);

        let mag_q7 = (abs_p + Q22_ROUND_HALF) >> Q22_SHIFT;
        let rounded_q7 = (mag_q7 ^ sign).wrapping_sub(sign);
        let clamped_q7_lo = select_i32(
            rounded_q7 < Q7_SIGNED_MIN_I32,
            Q7_SIGNED_MIN_I32,
            rounded_q7,
        );
        let clamped_q7 = select_i32(
            clamped_q7_lo > Q7_SIGNED_MAX_I32,
            Q7_SIGNED_MAX_I32,
            clamped_q7_lo,
        );
        out.q7[elem] = clamped_q7 as i8;

        let mag_q15 = (abs_p + Q14_ROUND_HALF) >> Q14_SHIFT;
        let rounded_q15 = (mag_q15 ^ sign).wrapping_sub(sign);
        let clamped_q15_lo = select_i32(
            rounded_q15 < Q15_SIGNED_MIN_I32,
            Q15_SIGNED_MIN_I32,
            rounded_q15,
        );
        let clamped_q15 = select_i32(
            clamped_q15_lo > Q15_SIGNED_MAX_I32,
            Q15_SIGNED_MAX_I32,
            clamped_q15_lo,
        );
        out.q15[elem] = clamped_q15 as i16;
        elem += 1;
    }
    out
}
