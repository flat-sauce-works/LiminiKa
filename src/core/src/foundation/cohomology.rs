// name: src/core/src/foundation/cohomology.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure matrix-free sheaf cohomology obstruction and pseudo-ultrametric depth quantization
//! primitives.

use crate::foundation::aligned::AlignedSlice32;
use crate::foundation::scalar_math::{
    branchless_clamp_f32, branchless_flush_subnormal_f32, branchless_is_finite_f32,
    fast_inv_len_f32,
};
use crate::foundation::simd_stats::diff_norm_sq_f32_unrolled4;
use crate::foundation::swar_simd::branchless_hysteresis_quantize_depth;
use crate::liminal::{LMNK_ERR_ENTROPY_SINGULARITY, LMNK_ERR_INVALID_ARGUMENT, LmnkResult};

/// Evaluates the cohomological obstruction residual $\mathbf{r}_{\mathrm{obs}} = \mathbf{r} - \delta_0
/// \boldsymbol{\phi} \in \mathrm{im}(\delta_0)^\perp$ (Section 1.1).
///
/// # Errors
/// Returns [`LMNK_ERR_INVALID_ARGUMENT`] if `cochain_residual_r` is empty or slice lengths differ.
/// Returns [`LMNK_ERR_ENTROPY_SINGULARITY`] if the squared residual norm overflows or is non-finite.
#[inline]
pub fn evaluate_cohomological_obstruction(
    cochain_residual_r: &AlignedSlice32<'_, f32>,
    exact_projection_delta0_phi: &AlignedSlice32<'_, f32>,
    obstruction_threshold: f32,
) -> LmnkResult<(f32, bool)> {
    let n = cochain_residual_r.len();
    if n == 0 || n != exact_projection_delta0_phi.len() {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    let norm_sq = diff_norm_sq_f32_unrolled4(
        cochain_residual_r.as_slice(),
        exact_projection_delta0_phi.as_slice(),
    );
    if !branchless_is_finite_f32(norm_sq) {
        return Err(LMNK_ERR_ENTROPY_SINGULARITY);
    }
    let mean_obs = branchless_flush_subnormal_f32(norm_sq * fast_inv_len_f32(n));
    Ok((mean_obs, mean_obs > obstruction_threshold))
}

/// Quantizes continuous pseudo-ultrametric depth $d_{\mathcal{V}} \in [0, 1)$ into discrete QDPT level
/// $\bar{D}_{\mathcal{V},\mathrm{quantized}}$ with hysteresis band $\delta_{\mathrm{hyst}}$ (Section 1.3).
#[inline(always)]
#[must_use]
pub fn quantize_depth_hysteresis(
    d_v_distance: f32,
    current_level: u32,
    max_level: u32,
    hysteresis_band: f32,
) -> u32 {
    let scaled = branchless_clamp_f32(d_v_distance, 0.0, 1.0) * (max_level as f32);
    branchless_hysteresis_quantize_depth(scaled, current_level, hysteresis_band, max_level)
}
