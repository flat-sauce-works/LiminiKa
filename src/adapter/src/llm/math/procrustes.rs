// name: src/adapter/src/llm/math/procrustes.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Closed-form 2D orthogonal Procrustes phase estimation over pre-RoPE attention head slices
//! (`0` external deps, `0` `unsafe`).

use super::rope::{RopeGeometry, RopeLayout};

/// Computes per-head optimal 2D rotational phase deltas in radians (`[-PI, PI]`) aligning
/// `source_q_rot` toward `target_q_rot` across `geom.num_q_heads`.
#[must_use]
pub fn compute_procrustes_phase_deltas_rad(
    geom: RopeGeometry,
    source_q_rot: &[f32],
    target_q_rot: &[f32],
) -> Vec<f32> {
    let heads = geom.num_q_heads;
    let rdim = geom.rotary_dim;
    let half = rdim / 2;
    if heads == 0 || half == 0 {
        return Vec::new();
    }
    let expected = heads.saturating_mul(rdim);
    if source_q_rot.len() < expected || target_q_rot.len() < expected {
        return vec![0.0_f32; heads];
    }

    let mut deltas = vec![0.0_f32; heads];
    for (h, delta_slot) in deltas.iter_mut().enumerate() {
        let base = h * rdim;
        let mut cos_sum = 0.0_f64;
        let mut sin_sum = 0.0_f64;
        match geom.layout {
            RopeLayout::HalfSplit => {
                for p in 0..half {
                    let sx = f64::from(source_q_rot[base + p]);
                    let sy = f64::from(source_q_rot[base + half + p]);
                    let tx = f64::from(target_q_rot[base + p]);
                    let ty = f64::from(target_q_rot[base + half + p]);
                    cos_sum += sx * tx + sy * ty;
                    sin_sum += sx * ty - sy * tx;
                }
            }
            RopeLayout::Interleaved => {
                for p in 0..half {
                    let idx = base + 2 * p;
                    let sx = f64::from(source_q_rot[idx]);
                    let sy = f64::from(source_q_rot[idx + 1]);
                    let tx = f64::from(target_q_rot[idx]);
                    let ty = f64::from(target_q_rot[idx + 1]);
                    cos_sum += sx * tx + sy * ty;
                    sin_sum += sx * ty - sy * tx;
                }
            }
        }
        if cos_sum.hypot(sin_sum) > 1e-12 {
            *delta_slot = sin_sum.atan2(cos_sum) as f32;
        }
    }
    deltas
}

/// Quantizes per-head radian deltas into symmetric Q0.7 `i8` (`[-127, 127]`) scaled by `max_rad`,
/// padded to the fixed 64-slot `Lv.2` vector width.
#[must_use]
pub fn quantize_phase_deltas_q7(deltas_rad: &[f32], max_rad: f32) -> [i8; 64] {
    let mut out = [0i8; 64];
    if !max_rad.is_finite() || max_rad <= 1e-6 {
        return out;
    }
    let scale = 127.0_f32 / max_rad;
    for (dst, &rad) in out.iter_mut().zip(deltas_rad.iter()) {
        if rad.is_finite() {
            let clamped = (rad * scale).round().clamp(-127.0, 127.0);
            *dst = clamped as i8;
        }
    }
    out
}
