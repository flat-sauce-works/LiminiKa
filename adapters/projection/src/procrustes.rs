// name: adapters/projection/src/procrustes.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Closed-form 2D orthogonal Procrustes phase estimation over paired complex slices and symmetric
//! Q0.7 quantization (`0` internal deps, `0` external deps, `0` `unsafe`).

/// 2D complex-pair memory layout within each contiguous coordinate slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PairLayout {
    /// Pair `(i, i + slice_dim / 2)` split into real/imaginary halves.
    HalfSplit,
    /// Pair `(2 * i, 2 * i + 1)` interleaved consecutively.
    Interleaved,
}

/// Computes per-slice optimal 2D rotational phase deltas in radians (`[-PI, PI]`) aligning
/// `source` toward `target` across `slice_count` contiguous slices of width `slice_dim`.
#[must_use]
pub fn compute_2d_procrustes_phase_deltas_rad(
    layout: PairLayout,
    slice_count: usize,
    slice_dim: usize,
    source: &[f32],
    target: &[f32],
) -> Vec<f32> {
    let half = slice_dim / 2;
    if slice_count == 0 || half == 0 {
        return Vec::new();
    }
    let Some(expected) = slice_count.checked_mul(slice_dim) else {
        return Vec::new();
    };
    if source.len() < expected || target.len() < expected {
        return Vec::new();
    }

    let mut deltas = vec![0.0_f32; slice_count];
    for (s, delta_slot) in deltas.iter_mut().enumerate() {
        let base = s * slice_dim;
        let mut cos_sum = 0.0_f64;
        let mut sin_sum = 0.0_f64;
        match layout {
            PairLayout::HalfSplit => {
                for p in 0..half {
                    let sx = f64::from(source[base + p]);
                    let sy = f64::from(source[base + half + p]);
                    let tx = f64::from(target[base + p]);
                    let ty = f64::from(target[base + half + p]);
                    if sx.is_finite() && sy.is_finite() && tx.is_finite() && ty.is_finite() {
                        let c = sx * tx + sy * ty;
                        let sn = sx * ty - sy * tx;
                        if c.is_finite() && sn.is_finite() {
                            cos_sum += c;
                            sin_sum += sn;
                        }
                    }
                }
            }
            PairLayout::Interleaved => {
                for p in 0..half {
                    let idx = base + 2 * p;
                    let sx = f64::from(source[idx]);
                    let sy = f64::from(source[idx + 1]);
                    let tx = f64::from(target[idx]);
                    let ty = f64::from(target[idx + 1]);
                    if sx.is_finite() && sy.is_finite() && tx.is_finite() && ty.is_finite() {
                        let c = sx * tx + sy * ty;
                        let sn = sx * ty - sy * tx;
                        if c.is_finite() && sn.is_finite() {
                            cos_sum += c;
                            sin_sum += sn;
                        }
                    }
                }
            }
        }
        if cos_sum.is_finite() && sin_sum.is_finite() && cos_sum.hypot(sin_sum) > 1e-12 {
            let angle = sin_sum.atan2(cos_sum);
            if angle.is_finite() {
                *delta_slot = angle as f32;
            }
        }
    }
    deltas
}

/// Quantizes per-slice radian deltas into symmetric Q0.7 `i8` (`[-127, 127]`) scaled by `max_rad`,
/// padded to the fixed 64-slot signed vector width.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procrustes_recovers_exact_2d_rotation_for_both_pair_layouts() {
        let theta = 0.25_f32;
        let (s, c) = theta.sin_cos();

        let src_half = [1.0, 0.5, 0.0, -0.5];
        let tgt_half = [
            src_half[0] * c - src_half[2] * s,
            src_half[1] * c - src_half[3] * s,
            src_half[0] * s + src_half[2] * c,
            src_half[1] * s + src_half[3] * c,
        ];
        let d_half = compute_2d_procrustes_phase_deltas_rad(
            PairLayout::HalfSplit,
            1,
            4,
            &src_half,
            &tgt_half,
        );
        assert!((d_half[0] - theta).abs() < 1e-5);

        let src_inter = [1.0, 0.0, 0.5, -0.5];
        let tgt_inter = [
            src_inter[0] * c - src_inter[1] * s,
            src_inter[0] * s + src_inter[1] * c,
            src_inter[2] * c - src_inter[3] * s,
            src_inter[2] * s + src_inter[3] * c,
        ];
        let d_inter = compute_2d_procrustes_phase_deltas_rad(
            PairLayout::Interleaved,
            1,
            4,
            &src_inter,
            &tgt_inter,
        );
        assert!((d_inter[0] - theta).abs() < 1e-5);

        let q = quantize_phase_deltas_q7(&d_half, 0.5);
        assert!((q[0] - 64).abs() <= 1);
    }
}
