// name: src/core/src/compose/avx2.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sole isolated SIMD `unsafe` leaf inside `liminika-core`: compile-time AVX2 8-lane-at-a-time
//! inner kernel bit-identical to [`super::scalar::compose_signed_slots_16x64_scalar_core`].
//!
//! Strictly compiled ONLY under `#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(miri)))]`.

#![allow(unsafe_code)]
#![deny(missing_docs)]

use core::arch::x86_64::{
    __m256i, _mm_cvtsi64_si128, _mm256_add_epi32, _mm256_cvtepi8_epi32, _mm256_max_epi32,
    _mm256_min_epi32, _mm256_mullo_epi32, _mm256_set1_epi32, _mm256_setzero_si256,
    _mm256_srai_epi32, _mm256_storeu_si256, _mm256_sub_epi32, _mm256_xor_epi32,
};

use super::ComposedVector64;
use crate::invariants::{
    AVX2_CHUNK_COUNT, AVX2_I32_LANES, I32_SIGN_SHIFT, LANE_OFFSETS_8, Q7_SIGNED_MAX_I32,
    Q7_SIGNED_MIN_I32, Q14_ROUND_HALF, Q14_SHIFT, Q15_SIGNED_MAX_I32, Q15_SIGNED_MIN_I32,
    Q22_ROUND_HALF, Q22_SHIFT, SLOT_COUNT, VECTOR_LEN,
};

/// AVX2 8-element-at-a-time inner kernel bit-identical to
/// [`super::scalar::compose_signed_slots_16x64_scalar_core`].
#[inline]
#[must_use]
pub(crate) fn compose_signed_slots_16x64_avx2_core(
    slots: &[[i8; VECTOR_LEN]; SLOT_COUNT],
    signed_weights: &[i32; SLOT_COUNT],
    mult_q22: i32,
) -> ComposedVector64 {
    let mut out = ComposedVector64::zeroed();

    // SAFETY: This module is compiled exclusively when `target_arch = "x86_64"`,
    // `target_feature = "avx2"`, and `not(miri)`. Every `base + offset` index stays strictly
    // inside `0..VECTOR_LEN` (`AVX2_CHUNK_COUNT * AVX2_I32_LANES == VECTOR_LEN`), and each
    // `_mm256_storeu_si256` writes into a local 32-byte `[i32; AVX2_I32_LANES]` stack buffer.
    unsafe {
        let min_q7 = _mm256_set1_epi32(Q7_SIGNED_MIN_I32);
        let max_q7 = _mm256_set1_epi32(Q7_SIGNED_MAX_I32);
        let min_q15 = _mm256_set1_epi32(Q15_SIGNED_MIN_I32);
        let max_q15 = _mm256_set1_epi32(Q15_SIGNED_MAX_I32);
        let m_vec = _mm256_set1_epi32(mult_q22);
        let half_q7 = _mm256_set1_epi32(Q22_ROUND_HALF);
        let half_q15 = _mm256_set1_epi32(Q14_ROUND_HALF);

        let mut chunk = 0usize;
        while chunk < AVX2_CHUNK_COUNT {
            let base = chunk * AVX2_I32_LANES;
            let mut acc = _mm256_setzero_si256();
            let mut k = 0usize;
            while k < SLOT_COUNT {
                let row = &slots[k];
                let mut packed_bytes = [0u8; AVX2_I32_LANES];
                let mut b = 0usize;
                while b < AVX2_I32_LANES {
                    packed_bytes[b] = row[base + LANE_OFFSETS_8[b]] as u8;
                    b += 1;
                }
                let packed = i64::from_le_bytes(packed_bytes);
                let q_raw = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(packed));
                let q_san = _mm256_max_epi32(q_raw, min_q7);
                let w_vec = _mm256_set1_epi32(signed_weights[k]);
                acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(q_san, w_vec));
                k += 1;
            }

            let prod = _mm256_mullo_epi32(acc, m_vec);
            let sign = _mm256_srai_epi32::<I32_SIGN_SHIFT>(prod);
            let abs_p = _mm256_sub_epi32(_mm256_xor_epi32(prod, sign), sign);

            let mag_q7 = _mm256_srai_epi32::<Q22_SHIFT>(_mm256_add_epi32(abs_p, half_q7));
            let rounded_q7 = _mm256_sub_epi32(_mm256_xor_epi32(mag_q7, sign), sign);
            let clamped_q7 = _mm256_min_epi32(_mm256_max_epi32(rounded_q7, min_q7), max_q7);

            let mag_q15 = _mm256_srai_epi32::<Q14_SHIFT>(_mm256_add_epi32(abs_p, half_q15));
            let rounded_q15 = _mm256_sub_epi32(_mm256_xor_epi32(mag_q15, sign), sign);
            let clamped_q15 = _mm256_min_epi32(_mm256_max_epi32(rounded_q15, min_q15), max_q15);

            let mut lanes_q7 = [0i32; AVX2_I32_LANES];
            let mut lanes_q15 = [0i32; AVX2_I32_LANES];
            _mm256_storeu_si256(lanes_q7.as_mut_ptr().cast::<__m256i>(), clamped_q7);
            _mm256_storeu_si256(lanes_q15.as_mut_ptr().cast::<__m256i>(), clamped_q15);

            let mut j = 0usize;
            while j < AVX2_I32_LANES {
                out.q7[base + j] = lanes_q7[j] as i8;
                out.q15[base + j] = lanes_q15[j] as i16;
                j += 1;
            }
            chunk += 1;
        }
    }

    out
}
