// name: adapters/projection/src/alignment.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Normalized linear Gram/HSIC matrix alignment and deterministic stage selection generalized
//! across stage depths `L in 1..=64` (`0` internal deps, `0` external deps, `0` `unsafe`).

use crate::geometry::dot_f64;

/// Hard upper bound on samples admitted to quadratic `n x n` Gram alignment (`2,048` -> `32 MiB`).
pub const MAX_GRAM_SAMPLES: usize = 2_048;

/// Lower fractional depth of the default candidate stage band (`floor(0.35 * L)`).
pub const DEFAULT_CANDIDATE_BAND_START_RATIO: f32 = 0.35;

/// Computes normalized linear Gram alignment (double-centered Hilbert-Schmidt Independence
/// Criterion) between two sample matrices `x` and `y` (`n` samples x `d` coordinates) in `f64`.
#[must_use]
pub fn linear_gram_alignment(x: &[Vec<f32>], y: &[Vec<f32>]) -> f32 {
    let n = x.len().min(y.len());
    if !(2..=MAX_GRAM_SAMPLES).contains(&n) {
        return 0.0;
    }
    let gram = |rows: &[Vec<f32>]| -> Vec<f64> {
        let mut k = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in i..n {
                let d = dot_f64(&rows[i], &rows[j]);
                k[i * n + j] = d;
                k[j * n + i] = d;
            }
        }
        let max_abs = k
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .map(f64::abs)
            .fold(0.0_f64, f64::max);
        if max_abs <= 1e-30 || !max_abs.is_finite() {
            k.fill(0.0);
            return k;
        }
        let inv_max = 1.0 / max_abs;
        for v in &mut k {
            *v = if v.is_finite() { *v * inv_max } else { 0.0 };
        }
        // Double-center K -> H K H.
        let mut row_mean = vec![0.0_f64; n];
        let mut grand = 0.0_f64;
        for i in 0..n {
            let mut s = 0.0_f64;
            for j in 0..n {
                s += k[i * n + j];
            }
            row_mean[i] = s / (n as f64);
            grand += row_mean[i];
        }
        grand /= n as f64;
        for i in 0..n {
            for j in 0..n {
                let centered = k[i * n + j] - row_mean[i] - row_mean[j] + grand;
                k[i * n + j] = if centered.is_finite() { centered } else { 0.0 };
            }
        }
        k
    };
    let kx = gram(x);
    let ky = gram(y);
    let mut num = 0.0_f64;
    let mut den_x = 0.0_f64;
    let mut den_y = 0.0_f64;
    for i in 0..(n * n) {
        num += kx[i] * ky[i];
        den_x += kx[i] * kx[i];
        den_y += ky[i] * ky[i];
    }
    let denom = (den_x * den_y).sqrt();
    if !denom.is_finite() || !num.is_finite() || denom <= 1e-18 {
        0.0
    } else {
        (num / denom).clamp(0.0, 1.0) as f32
    }
}

/// Returns a bitmask covering stages `0..num_stages` (`num_stages` clamped to `64`).
#[inline]
#[must_use]
pub const fn active_stages_mask(num_stages: usize) -> u64 {
    if num_stages == 0 {
        0
    } else if num_stages >= 64 {
        u64::MAX
    } else {
        (1u64 << num_stages) - 1
    }
}

/// Clips `mask` strictly to valid stages `0..num_stages`.
#[inline]
#[must_use]
pub const fn clip_stage_mask(mask: u64, num_stages: usize) -> u64 {
    mask & active_stages_mask(num_stages)
}

/// Returns the upper-half stage bitmask `[num_stages / 2 .. num_stages)`.
///
/// ```
/// use liminika_projection::top_half_stage_mask;
/// assert_eq!(top_half_stage_mask(8), 0b1111_0000);
/// assert_eq!(top_half_stage_mask(0), 0);
/// ```
#[inline]
#[must_use]
pub const fn top_half_stage_mask(num_stages: usize) -> u64 {
    let clamped = if num_stages > 64 { 64 } else { num_stages };
    let start = clamped / 2;
    let full = active_stages_mask(clamped);
    let below = active_stages_mask(start);
    full & !below
}

/// Result of deterministic Gram-alignment-guided stage selection.
#[derive(Debug, Clone, PartialEq)]
pub struct StageSelectionResult {
    /// Selected 64-bit stage bitmask.
    pub stage_mask: u64,
    /// Best representative probe stage index (highest adjacent differentiation score).
    pub primary_probe_stage: usize,
    /// Per-stage differentiation score (`1.0 - linear_gram_alignment(stage_l, stage_{l-1})`).
    pub stage_scores: Vec<(usize, f32)>,
}

/// Selects up to `target_count` stages inside `[floor(0.35 * L), L)` whose representations evolve
/// most strongly across consecutive stages (`1.0 - linear_gram_alignment(s_{l-1}, s_l)`),
/// returning both the stage bitmask and the single best `primary_probe_stage`.
#[must_use]
pub fn select_stages_by_alignment(
    per_stage_samples: &[Vec<Vec<f32>>],
    target_count: usize,
) -> StageSelectionResult {
    let num_stages = per_stage_samples.len().min(64);
    if num_stages == 0 || target_count == 0 {
        return StageSelectionResult {
            stage_mask: 0,
            primary_probe_stage: 0,
            stage_scores: Vec::new(),
        };
    }
    if num_stages == 1 {
        return StageSelectionResult {
            stage_mask: 1u64,
            primary_probe_stage: 0,
            stage_scores: vec![(0, 1.0)],
        };
    }
    let start = ((num_stages as f32) * DEFAULT_CANDIDATE_BAND_START_RATIO).floor() as usize;
    let band_start = start.max(1).min(num_stages - 1);
    let mut scores: Vec<(usize, f32)> = Vec::with_capacity(num_stages - band_start);
    for l in band_start..num_stages {
        let align = linear_gram_alignment(&per_stage_samples[l - 1], &per_stage_samples[l]);
        let novelty = (1.0 - align).clamp(0.0, 1.0);
        scores.push((l, novelty));
    }
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut mask = 0u64;
    let take_n = target_count.min(scores.len());
    for &(stage_idx, _) in scores.iter().take(take_n) {
        mask |= 1u64 << stage_idx;
    }
    let primary_probe_stage = scores.first().map_or(num_stages / 2, |&(l, _)| l);
    StageSelectionResult {
        stage_mask: clip_stage_mask(mask, num_stages),
        primary_probe_stage,
        stage_scores: scores,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_stages_by_alignment_handles_empty_single_and_multi_stage_sequences() {
        let empty = select_stages_by_alignment(&[], 2);
        assert_eq!(empty.stage_mask, 0);
        assert_eq!(empty.primary_probe_stage, 0);
        assert!(empty.stage_scores.is_empty());

        let single_probe = vec![vec![vec![1.0f32, 0.0], vec![0.0, 1.0]]];
        let zero_target = select_stages_by_alignment(&single_probe, 0);
        assert_eq!(zero_target.stage_mask, 0);
        assert!(zero_target.stage_scores.is_empty());

        let single = select_stages_by_alignment(&single_probe, 1);
        assert_eq!(single.stage_mask, 1u64);
        assert_eq!(single.primary_probe_stage, 0);
        assert_eq!(single.stage_scores, vec![(0, 1.0)]);

        // Identical matrices yield linear_gram_alignment == 1.0.
        let a = vec![vec![1.0, 0.0], vec![0.0, 2.0], vec![1.0, 1.0]];
        assert!((linear_gram_alignment(&a, &a) - 1.0).abs() < 1e-6);
    }
}
