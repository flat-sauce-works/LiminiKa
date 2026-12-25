// name: adapters/projection/src/simhash.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic 4x8-bit Rademacher and orthogonal SimHash (`u32`) encoding dense vectors into
//! compact 32-bit locality signatures (`0` internal deps, `0` external deps, `0` `unsafe`).
//!
//! Packed Rademacher projection uses strictly additions and subtractions (`+x_i` or `-x_i`)
//! against 32 deterministic hyperplanes derived from SplitMix64. Residualizing input vectors
//! through [`BasePriorProfile`] prior to hashing removes common-mode cone anisotropy so unrelated
//! samples distribute uniformly across all four 8-bit bands while nearby samples preserve locality.

use core::f32::consts::PI;

use crate::base_prior::BasePriorProfile;
use crate::geometry::{build_orthonormal_basis, dot_f64, extract_principal_components};

/// Hard upper bound on SimHash vector dimension (`1,048,576`, 4 MiB packed sign table).
pub const MAX_SIMHASH_DIM: usize = 1_048_576;

/// Number of signature bits emitted by [`RademacherSimHash`] (`4` bands x `8` bits).
pub const SIMHASH_BITS: usize = 32;

/// Number of 8-bit locality bands packed inside one `u32` locality signature.
pub const SIMHASH_BAND_COUNT: usize = 4;

/// Default deterministic SplitMix64 seed for 4x8-bit Rademacher hyperplanes.
pub const DEFAULT_SIMHASH_SEED: u64 = 0x4C49_4D49_4E49_4B41;

/// Full 4x8-bit signature band comparison mask (`0xFFFF_FFFF`).
pub const FULL_SIMHASH_BAND_MASK: u32 = 0xFFFF_FFFF;

/// Pure candidate signature matching policy layered over a fixed 32-bit locality signature.
///
/// A candidate pair is accepted iff at least `min_bands` of the four 8-bit bands agree under
/// `band_mask` AND the full 32-bit Hamming distance `(a ^ b).count_ones()` does not exceed
/// `max_hamming`. Setting `max_hamming = 32` disables the Hamming gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SigMatchPolicy {
    /// Bits compared inside each 8-bit band (`0` disables a band).
    pub band_mask: u32,
    /// Minimum number of agreeing bands (`0..=4`; `0` disables band prefiltering).
    pub min_bands: u8,
    /// Maximum full 32-bit Hamming distance (`0..=32`; `32` disables the gate).
    pub max_hamming: u8,
}

impl SigMatchPolicy {
    /// Baseline 4x4-bit sub-band policy: four 4-bit sub-bands, at least two agreeing, no Hamming
    /// gate.
    pub const SUBBAND_4X4: Self = Self {
        band_mask: 0x0F0F_0F0F,
        min_bands: 2,
        max_hamming: 32,
    };

    /// Hybrid band+Hamming policy: 4x4-bit sub-band prefilter (`>= 2` bands) gated by full
    /// 32-bit Hamming distance (`<= 12` bits).
    pub const BAND_AND_HAMMING: Self = Self {
        band_mask: 0x0F0F_0F0F,
        min_bands: 2,
        max_hamming: 12,
    };

    /// Default 32-bit Hamming prefilter (`H <= 13`, all 32 bits of the locality signature, paired
    /// with exact residual cosine verification against the calibrated null envelope).
    pub const HAMMING_32: Self = Self {
        band_mask: FULL_SIMHASH_BAND_MASK,
        min_bands: 0,
        max_hamming: 13,
    };

    /// Returns `true` iff `a` and `b` satisfy this candidate policy.
    #[inline]
    #[must_use]
    pub const fn accepts(&self, a: u32, b: u32) -> bool {
        let bands = RademacherSimHash::count_matching_bands(a, b, self.band_mask);
        if bands < self.min_bands {
            return false;
        }
        (a ^ b).count_ones() <= self.max_hamming as u32
    }
}

#[inline]
const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// SimHash hyperplane projection strategy (all emit a 32-bit locality signature).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimHashMode {
    /// Deterministic SplitMix64 `{-1, +1}` Rademacher hyperplanes (`4 * dim` B, zero multiplies).
    RandomRademacher = 0,
    /// Data-aligned `sign(orthogonal_axis) in {-1, +1}` hyperplanes (`4 * dim` B, zero multiplies).
    AlignedRademacher = 1,
    /// Data-aligned continuous `f32` orthonormal axes (`32 * 4 * dim` B, dot products).
    ContinuousOrthogonal = 2,
}

/// Serializable hyperplane payload stored inside compiled calibration caches.
#[derive(Debug, Clone, PartialEq)]
pub enum SimHashProjection {
    /// Deterministic random Rademacher hyperplanes regenerated from `seed`.
    RandomRademacher {
        /// SplitMix64 seed.
        seed: u64,
    },
    /// Compiled `sign(axis)` packed into one `u32` word per coordinate (`dim` words total).
    AlignedRademacher {
        /// Packed 32-bit sign table (`bit b == 1` means `+1`, `0` means `-1`).
        packed_signs: Vec<u32>,
    },
    /// Compiled 32 continuous unit-norm orthogonal axes (`32 x dim`).
    ContinuousOrthogonal {
        /// 32 pairwise-orthogonal `f32` unit vectors.
        axes: Vec<Vec<f32>>,
    },
}

impl SimHashProjection {
    /// Returns the discriminant [`SimHashMode`].
    #[inline]
    #[must_use]
    pub const fn mode(&self) -> SimHashMode {
        match self {
            Self::RandomRademacher { .. } => SimHashMode::RandomRademacher,
            Self::AlignedRademacher { .. } => SimHashMode::AlignedRademacher,
            Self::ContinuousOrthogonal { .. } => SimHashMode::ContinuousOrthogonal,
        }
    }
}

/// Builds 32 deterministic pairwise-orthonormal `f32` axes aligned with the dominant directions of
/// `residuals`, padding any remaining axes (if `residuals` spans `< 32` dimensions) with
/// orthogonalized SplitMix64 vectors so all 32 axes are unit-norm and mutually orthogonal.
#[must_use]
pub fn build_orthogonal_simhash_axes(
    residuals: &[Vec<f32>],
    dim: usize,
    seed: u64,
) -> Option<Vec<Vec<f32>>> {
    if dim < SIMHASH_BITS {
        return None;
    }
    // Extract top principal components of the residualized reference set first, then complete to
    // 32 mutually orthogonal axes with deterministic SplitMix64 directions if needed.
    let mut candidates = extract_principal_components(residuals, SIMHASH_BITS);
    if candidates.len() < SIMHASH_BITS {
        let mut rng = seed ^ 0xA5A5_5A5A_1357_9BDF;
        let extra_needed = (SIMHASH_BITS - candidates.len()).saturating_add(16);
        for _ in 0..extra_needed {
            let mut v = Vec::with_capacity(dim);
            for _ in 0..dim {
                let x = splitmix64(&mut rng);
                let f = (((x >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                v.push(f);
            }
            candidates.push(v);
        }
    }

    let axes = build_orthonormal_basis(&candidates, SIMHASH_BITS);
    if axes.len() == SIMHASH_BITS {
        Some(axes)
    } else {
        None
    }
}

/// Binarizes 32 continuous `f32` axes into a compact L1-resident packed `{-1, +1}` table
/// (`dim` `u32` words = `4 * dim` bytes; `9.2 KiB` for `dim = 2304`).
#[must_use]
pub fn pack_axes_to_rademacher_signs(axes: &[Vec<f32>], dim: usize) -> Option<Vec<u32>> {
    if dim == 0 || axes.len() != SIMHASH_BITS || axes.iter().any(|a| a.len() != dim) {
        return None;
    }
    let mut packed = vec![0u32; dim];
    for (b, axis) in axes.iter().enumerate() {
        let bit = 1u32 << b;
        for (dst, &val) in packed.iter_mut().zip(axis.iter()) {
            if !val.is_finite() {
                return None;
            }
            if val >= 0.0 {
                *dst |= bit;
            }
        }
    }
    Some(packed)
}

/// Runtime 32-bit SimHash encoder supporting all three [`SimHashMode`] projections under one
/// uniform API (`0` internal deps, `0` external deps, `0` `unsafe`).
#[derive(Debug, Clone, PartialEq)]
pub enum SimHashEncoder {
    /// Packed `{-1, +1}` Rademacher encoder (used for both random and aligned sign tables).
    PackedRademacher {
        /// Underlying L1-resident packed sign encoder.
        inner: RademacherSimHash,
        /// Provenance mode (`RandomRademacher` vs `AlignedRademacher`).
        mode: SimHashMode,
    },
    /// Continuous `f32` orthonormal axis encoder (`32 x dim`).
    ContinuousOrthogonal {
        /// Input dimension.
        dim: usize,
        /// 32 pairwise-orthogonal unit vectors.
        axes: Vec<Vec<f32>>,
    },
}

impl SimHashEncoder {
    /// Compiles a [`SimHashProjection`] into a runtime [`SimHashEncoder`], returning `None`
    /// fail-closed on dimension or non-finite faults.
    #[must_use]
    pub fn from_projection(dim: usize, proj: &SimHashProjection) -> Option<Self> {
        if !(1..=MAX_SIMHASH_DIM).contains(&dim) {
            return None;
        }
        match proj {
            SimHashProjection::RandomRademacher { seed } => Some(Self::PackedRademacher {
                inner: RademacherSimHash::new(dim, *seed)?,
                mode: SimHashMode::RandomRademacher,
            }),
            SimHashProjection::AlignedRademacher { packed_signs } => {
                if packed_signs.len() != dim {
                    return None;
                }
                Some(Self::PackedRademacher {
                    inner: RademacherSimHash::from_packed_signs(dim, 0, packed_signs.clone())?,
                    mode: SimHashMode::AlignedRademacher,
                })
            }
            SimHashProjection::ContinuousOrthogonal { axes } => {
                if axes.len() != SIMHASH_BITS
                    || axes.iter().any(|a| {
                        a.len() != dim
                            || a.iter().any(|x| !x.is_finite())
                            || crate::geometry::l2_norm_f64(a) <= 1e-12
                    })
                {
                    return None;
                }
                Some(Self::ContinuousOrthogonal {
                    dim,
                    axes: axes.clone(),
                })
            }
        }
    }

    /// Returns the active [`SimHashMode`].
    #[inline]
    #[must_use]
    pub const fn mode(&self) -> SimHashMode {
        match self {
            Self::PackedRademacher { mode, .. } => *mode,
            Self::ContinuousOrthogonal { .. } => SimHashMode::ContinuousOrthogonal,
        }
    }

    /// Returns the runtime projection table footprint in bytes.
    #[inline]
    #[must_use]
    pub fn table_bytes(&self) -> usize {
        match self {
            Self::PackedRademacher { inner, .. } => inner.packed_signs().len() * 4,
            Self::ContinuousOrthogonal { dim, .. } => SIMHASH_BITS * dim * 4,
        }
    }

    /// Encodes `vec` into a 32-bit locality signature (`0` fail-closed on mismatch or non-finite).
    #[must_use]
    pub fn encode(&self, vec: &[f32]) -> u32 {
        match self {
            Self::PackedRademacher { inner, .. } => inner.encode(vec),
            Self::ContinuousOrthogonal { dim, axes } => {
                if vec.len() != *dim || vec.iter().any(|x| !x.is_finite()) {
                    return 0;
                }
                let mut sig = 0u32;
                for (b, axis) in axes.iter().enumerate() {
                    if dot_f64(vec, axis) >= 0.0 {
                        sig |= 1u32 << b;
                    }
                }
                sig
            }
        }
    }

    /// Residualizes `vec` through `prior` and encodes into a 32-bit locality signature.
    #[must_use]
    pub fn encode_residualized(&self, vec: &[f32], prior: &BasePriorProfile) -> u32 {
        if prior.sample_count == 0 || prior.mean.len() != vec.len() {
            return self.encode(vec);
        }
        let (residual, rho) = prior.residualize(vec);
        if rho > 1e-6 && residual.len() == vec.len() {
            self.encode(&residual)
        } else {
            self.encode(vec)
        }
    }
}

/// Deterministic 32-hyperplane Rademacher SimHash encoder (`0` internal deps, `0` external deps,
/// `0` `unsafe`).
///
/// Stores one packed `u32` sign word per input coordinate (`4 * dim` bytes total; `12 KiB` for
/// `dim = 3072`), keeping the entire projection table inside L1 cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RademacherSimHash {
    dim: usize,
    seed: u64,
    packed_signs: Vec<u32>,
}

impl RademacherSimHash {
    /// Builds a deterministic 32-hyperplane Rademacher projection table for `dim`-dimensional
    /// vectors.
    ///
    /// Returns `None` fail-closed when `dim == 0`.
    #[must_use]
    pub fn new(dim: usize, seed: u64) -> Option<Self> {
        if !(1..=MAX_SIMHASH_DIM).contains(&dim) {
            return None;
        }
        let mut rng = seed;
        let mut packed_signs = Vec::with_capacity(dim);
        for _ in 0..dim {
            let word = (splitmix64(&mut rng) >> 32) as u32;
            packed_signs.push(word);
        }
        Some(Self {
            dim,
            seed,
            packed_signs,
        })
    }

    /// Wraps an externally supplied packed sign table (`packed_signs.len() == dim`).
    #[must_use]
    pub fn from_packed_signs(dim: usize, seed: u64, packed_signs: Vec<u32>) -> Option<Self> {
        if !(1..=MAX_SIMHASH_DIM).contains(&dim) || packed_signs.len() != dim {
            return None;
        }
        Some(Self {
            dim,
            seed,
            packed_signs,
        })
    }

    /// Borrows the packed 32-bit sign table (`dim` words).
    #[inline]
    #[must_use]
    pub fn packed_signs(&self) -> &[u32] {
        &self.packed_signs
    }

    /// Returns the expected input vector dimension.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Returns the deterministic seed used to construct the hyperplane table.
    #[inline]
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Encodes `vec` into a 4x8-bit `u32` locality signature using strictly additions and
    /// subtractions.
    ///
    /// Returns `0` fail-closed if `vec.len() != self.dim` or if any element is non-finite.
    #[must_use]
    pub fn encode(&self, vec: &[f32]) -> u32 {
        if vec.len() != self.dim {
            return 0;
        }
        let mut acc = [0.0_f64; SIMHASH_BITS];
        for (&v, &mask) in vec.iter().zip(self.packed_signs.iter()) {
            if !v.is_finite() {
                return 0;
            }
            let vf = f64::from(v);
            for (b, slot) in acc.iter_mut().enumerate() {
                if ((mask >> b) & 1) != 0 {
                    *slot += vf;
                } else {
                    *slot -= vf;
                }
            }
        }
        let mut sig = 0u32;
        for (b, &sum) in acc.iter().enumerate() {
            if sum >= 0.0 {
                sig |= 1u32 << b;
            }
        }
        sig
    }

    /// Removes common-mode cone anisotropy via [`BasePriorProfile::residualize`] before encoding
    /// into a 4x8-bit locality signature.
    ///
    /// Falls back cleanly to [`Self::encode`] if `prior` has zero samples, a dimension mismatch,
    /// or yields a degenerate zero residual.
    #[must_use]
    pub fn encode_residualized(&self, vec: &[f32], prior: &BasePriorProfile) -> u32 {
        if vec.len() != self.dim {
            return 0;
        }
        if prior.sample_count == 0 || prior.mean.len() != self.dim {
            return self.encode(vec);
        }
        let (residual, rho) = prior.residualize(vec);
        if rho > 1e-6 && residual.len() == self.dim {
            self.encode(&residual)
        } else {
            self.encode(vec)
        }
    }

    /// Splits a 32-bit locality signature into its four 8-bit bands `[b0, b1, b2, b3]`.
    #[inline]
    #[must_use]
    pub const fn bands(sig: u32) -> [u8; SIMHASH_BAND_COUNT] {
        [
            (sig & 0xFF) as u8,
            ((sig >> 8) & 0xFF) as u8,
            ((sig >> 16) & 0xFF) as u8,
            ((sig >> 24) & 0xFF) as u8,
        ]
    }

    /// Counts how many of the four 8-bit bands match under `band_mask` (`0..=4`).
    #[inline]
    #[must_use]
    pub const fn count_matching_bands(a: u32, b: u32, band_mask: u32) -> u8 {
        let mut matched = 0u8;
        let mut band = 0usize;
        while band < SIMHASH_BAND_COUNT {
            let shift = (band as u32) * 8;
            let bm = ((band_mask >> shift) & 0xFF) << shift;
            if bm != 0 && (a & bm) == (b & bm) {
                matched += 1;
            }
            band += 1;
        }
        matched
    }

    /// Returns the 32-bit Hamming distance (`0..=32`) between two locality signatures.
    #[inline]
    #[must_use]
    pub const fn hamming_distance(a: u32, b: u32) -> u32 {
        (a ^ b).count_ones()
    }

    /// Maps a 32-bit Hamming distance to Charikar's unbiased cosine estimate
    /// `cos(pi * hamming / 32)`.
    #[inline]
    #[must_use]
    pub fn estimated_cosine_from_hamming(hamming: u32) -> f32 {
        let frac = (hamming.min(SIMHASH_BITS as u32) as f32) / (SIMHASH_BITS as f32);
        (PI * frac).cos()
    }

    /// Projects a 4x8-bit locality signature into a deterministic 16-bit channel bitmask with
    /// exactly 4 set bits (one 2-bit bucket per 4-bit nibble) for cross-step channel matching.
    #[inline]
    #[must_use]
    pub const fn sig_to_cut_channel_mask(sig: u32) -> u16 {
        let mut mask = 0u16;
        let mut band = 0usize;
        while band < SIMHASH_BAND_COUNT {
            let byte = ((sig >> ((band as u32) * 8)) & 0xFF) as u16;
            // Use the low 2 bits of each band (aligned with sub-band masks like `0x0F0F_0F0F`).
            let bucket = byte & 0b11;
            mask |= 1u16 << ((band as u16) * 4 + bucket);
            band += 1;
        }
        mask
    }

    /// Folds a 32-bit locality signature into a 16-bit exact-equality channel mask (16,384
    /// buckets, guaranteed `>= 2` active bits) for strict overlap matching.
    #[inline]
    #[must_use]
    pub const fn sig_to_exact_cut_mask(sig: u32) -> u16 {
        ((sig as u16) ^ ((sig >> 16) as u16)) | 0b11
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::cosine_similarity;

    fn pseudo_vec(dim: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(dim);
        for _ in 0..dim {
            let x = splitmix64(&mut s);
            let f = ((x >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            out.push(f);
        }
        out
    }

    #[test]
    fn simhash_preserves_locality_and_separates_orthogonal_vectors() {
        let dim = 256;
        let hasher = RademacherSimHash::new(dim, DEFAULT_SIMHASH_SEED).unwrap();
        let base = pseudo_vec(dim, 101);
        let noise = pseudo_vec(dim, 202);
        let other = pseudo_vec(dim, 303);

        // Close neighbor: 95% base + 5% perturbation.
        let near: Vec<f32> = base
            .iter()
            .zip(noise.iter())
            .map(|(&a, &n)| 0.95 * a + 0.05 * n)
            .collect();
        assert!(cosine_similarity(&base, &near) > 0.99);

        let sig_base = hasher.encode(&base);
        let sig_near = hasher.encode(&near);
        let sig_other = hasher.encode(&other);

        let h_near = RademacherSimHash::hamming_distance(sig_base, sig_near);
        let h_other = RademacherSimHash::hamming_distance(sig_base, sig_other);
        assert!(
            h_near < 4,
            "near vector Hamming distance too large: {h_near}"
        );
        assert!(
            h_other > 8,
            "independent vector Hamming distance unexpectedly tiny: {h_other}"
        );
        assert!(
            RademacherSimHash::count_matching_bands(sig_base, sig_near, FULL_SIMHASH_BAND_MASK)
                >= 2
        );

        let cut = RademacherSimHash::sig_to_cut_channel_mask(sig_base);
        assert_eq!(cut.count_ones(), 4);
    }

    #[test]
    fn residualized_simhash_breaks_common_mode_cone_anisotropy() {
        let dim = 128;
        let hasher = RademacherSimHash::new(dim, DEFAULT_SIMHASH_SEED).unwrap();
        let common = pseudo_vec(dim, 777);

        // Build 12 samples sitting in the same anisotropic cone (`0.92 * common + 0.08 * var`).
        let mut samples = Vec::new();
        for k in 0..12u64 {
            let var = pseudo_vec(dim, 1000 + k);
            let v: Vec<f32> = common
                .iter()
                .zip(var.iter())
                .map(|(&c, &x)| 0.92 * c + 0.08 * x)
                .collect();
            samples.push(v);
        }
        let prior = BasePriorProfile::fit(&samples, 2);

        let a_var = pseudo_vec(dim, 5001);
        let b_var = pseudo_vec(dim, 5002);
        let a: Vec<f32> = common
            .iter()
            .zip(a_var.iter())
            .map(|(&c, &x)| 0.92 * c + 0.08 * x)
            .collect();
        let b: Vec<f32> = common
            .iter()
            .zip(b_var.iter())
            .map(|(&c, &x)| 0.92 * c + 0.08 * x)
            .collect();

        let raw_h = RademacherSimHash::hamming_distance(hasher.encode(&a), hasher.encode(&b));
        let res_h = RademacherSimHash::hamming_distance(
            hasher.encode_residualized(&a, &prior),
            hasher.encode_residualized(&b, &prior),
        );
        assert!(
            res_h > raw_h,
            "residualized SimHash must widen separation in anisotropic cone (raw={raw_h}, res={res_h})"
        );
    }

    #[test]
    fn simhash_fails_closed_on_dim_mismatch_or_nan() {
        let hasher = RademacherSimHash::new(8, DEFAULT_SIMHASH_SEED).unwrap();
        assert_eq!(hasher.encode(&[1.0; 7]), 0);
        let mut bad = [1.0f32; 8];
        bad[3] = f32::NAN;
        assert_eq!(hasher.encode(&bad), 0);
    }

    #[test]
    fn projection_simhash_table_fits_l1_cache_budget() {
        const DIM_3B_CLASS: usize = 3_072;
        const L1_TABLE_CEILING_BYTES: usize = 16 * 1024;

        let hasher = RademacherSimHash::new(DIM_3B_CLASS, DEFAULT_SIMHASH_SEED).expect("3072-dim");
        let packed_bytes = core::mem::size_of_val(hasher.packed_signs());
        assert_eq!(packed_bytes, DIM_3B_CLASS * 4);
        assert!(
            packed_bytes <= L1_TABLE_CEILING_BYTES,
            "packed Rademacher table exceeded 16 KiB L1 budget (got {packed_bytes} B)"
        );

        let enc = SimHashEncoder::from_projection(
            DIM_3B_CLASS,
            &SimHashProjection::RandomRademacher {
                seed: DEFAULT_SIMHASH_SEED,
            },
        )
        .expect("simhash encoder");
        assert_eq!(enc.table_bytes(), 12_288);
        assert!(enc.table_bytes() <= L1_TABLE_CEILING_BYTES);
    }
}
