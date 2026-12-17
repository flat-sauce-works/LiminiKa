// name: adapters/projection/src/null_calibration.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Non-leaking stratified OOD null calibration ([`NullCalibrationEnvelope`]) with robust
//! median/MAD statistics, conservative per-stratum upper envelopes, and dimensionless geometric
//! deviation summaries ([`GeometricDeviation`]) (`0` internal deps, `0` external deps, `0` `unsafe`).

use std::collections::{BTreeMap, BTreeSet};

/// Minimum samples required within one stratum before taking per-stratum conservative bounds.
pub const MIN_STRATUM_SAMPLES: usize = 4;

/// Numerical floor on MAD dispersion preventing divide-by-zero on degenerate calibration sets.
pub const MAD_SAFETY_FLOOR: f32 = 1e-4;

/// Normal-consistency scale factor converting MAD to Gaussian sigma (`1.4826`).
pub const MAD_TO_SIGMA: f32 = 1.4826;

/// Deterministic scalar robust statistics over finite `f32` samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RobustScalarSummary {
    /// Arithmetic mean.
    pub mean: f32,
    /// Population standard deviation.
    pub std: f32,
    /// Exact median.
    pub median: f32,
    /// Median absolute deviation (`median(|x - median|)`).
    pub mad: f32,
    /// 15th percentile.
    pub p15: f32,
    /// 90th percentile.
    pub p90: f32,
    /// Maximum finite observation.
    pub max: f32,
}

impl RobustScalarSummary {
    /// Summarizes finite samples using `f32::total_cmp` (zero RNG, bit-deterministic).
    #[must_use]
    pub fn from_values(values: &[f32]) -> Option<Self> {
        let mut sorted: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
        if sorted.is_empty() {
            return None;
        }
        sorted.sort_by(f32::total_cmp);
        let n = sorted.len();
        let m = n as f64;
        let mean_f64 = sorted.iter().map(|&v| f64::from(v)).sum::<f64>() / m;
        let max_dev = sorted
            .iter()
            .map(|&v| (f64::from(v) - mean_f64).abs())
            .fold(0.0_f64, f64::max);
        let std_f64 = if max_dev > 0.0 && max_dev.is_finite() {
            let inv = 1.0 / max_dev;
            let scaled_var = sorted
                .iter()
                .map(|&v| {
                    let d = (f64::from(v) - mean_f64) * inv;
                    d * d
                })
                .sum::<f64>()
                / m;
            max_dev * scaled_var.sqrt()
        } else {
            0.0
        };
        let median = sorted_median(&sorted);
        let median_f64 = f64::from(median);
        let mut abs_devs: Vec<f32> = sorted
            .iter()
            .map(|&v| (f64::from(v) - median_f64).abs().min(f64::from(f32::MAX)) as f32)
            .collect();
        abs_devs.sort_by(f32::total_cmp);
        let mad = sorted_median(&abs_devs);
        let p15_idx = ((n.saturating_sub(1) * 15) / 100).min(n - 1);
        let p90_idx = ((n.saturating_sub(1) * 9).div_ceil(10)).min(n - 1);
        Some(Self {
            mean: mean_f64.clamp(f64::from(-f32::MAX), f64::from(f32::MAX)) as f32,
            std: if std_f64.is_finite() {
                std_f64.min(f64::from(f32::MAX)) as f32
            } else {
                f32::MAX
            },
            median,
            mad,
            p15: sorted[p15_idx],
            p90: sorted[p90_idx],
            max: sorted[n - 1],
        })
    }

    /// Computes a conservative high-quantile upper bound resilient to isolated outliers.
    #[must_use]
    pub fn high_bound(&self) -> f32 {
        let parametric = f64::from(self.mean) + 1.50 * f64::from(self.std);
        let robust_sigma = f64::from(MAD_TO_SIGMA) * f64::from(self.mad);
        let tail = if robust_sigma.is_finite() && robust_sigma > 1e-6 {
            (f64::from(self.median) + 1.50 * robust_sigma).min(parametric)
        } else {
            parametric
        };
        let out = tail.max(f64::from(self.p90));
        if out.is_finite() {
            out.clamp(f64::from(-f32::MAX), f64::from(f32::MAX)) as f32
        } else {
            self.max
        }
    }
}

fn sorted_median(sorted: &[f32]) -> f32 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    if n.is_multiple_of(2) {
        let avg = 0.5 * (f64::from(sorted[mid - 1]) + f64::from(sorted[mid]));
        avg.clamp(f64::from(-f32::MAX), f64::from(f32::MAX)) as f32
    } else {
        sorted[mid]
    }
}

/// One held-out stratified calibration sample used to fit [`NullCalibrationEnvelope`].
///
/// The opaque `stratum` bucket prevents bimodal skew across heterogeneous subpopulations (such as
/// distinct character scripts, acoustic environments, or sensor regimes) without coupling this
/// crate to any specific domain taxonomy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibrationSample {
    /// Opaque domain-assigned stratum bucket (`0..=255`).
    pub stratum: u8,
    /// Peak coherence against reference anchors (`[-1.0, 1.0]`).
    pub coherence: f32,
    /// Unexplained orthogonal residual ratio (`[0.0, 1.0]`).
    pub unexplained_ratio: f32,
    /// Guard conflict margin score (`[-1.0, 1.0]`).
    pub guard_margin: f32,
}

/// Domain-agnostic geometric deviation measured relative to a calibrated nominal baseline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeometricDeviation {
    /// Orthogonal residual ratio (`||residual|| / ||centered||`, `[0.0, 1.0]`).
    pub residual_ratio: f32,
    /// Peak cosine coherence against reference samples (`[-1.0, 1.0]`).
    pub reference_coherence: f32,
    /// Positive robust z-score excess for coherence above the null envelope.
    pub coherence_excess_z: f32,
    /// Positive robust z-score excess for unexplained residual ratio above the null envelope.
    pub novelty_excess_z: f32,
    /// Positive robust z-score excess for guard conflict margin above the null envelope.
    pub guard_excess_z: f32,
}

impl GeometricDeviation {
    /// Quantizes [`Self::coherence_excess_z`] monotonically into Q0.7 (`0..=127`).
    #[inline]
    #[must_use]
    pub fn coherence_excess_q7(&self) -> u8 {
        NullCalibrationEnvelope::quantize_excess_z_q7(self.coherence_excess_z)
    }

    /// Quantizes [`Self::novelty_excess_z`] monotonically into Q0.7 (`0..=127`).
    #[inline]
    #[must_use]
    pub fn novelty_excess_q7(&self) -> u8 {
        NullCalibrationEnvelope::quantize_excess_z_q7(self.novelty_excess_z)
    }

    /// Quantizes [`Self::guard_excess_z`] monotonically into Q0.7 (`0..=127`).
    #[inline]
    #[must_use]
    pub fn guard_excess_q7(&self) -> u8 {
        NullCalibrationEnvelope::quantize_excess_z_q7(self.guard_excess_z)
    }
}

/// Out-of-sample OOD null distribution envelope providing parameter-free baseline subtraction
/// before quantizing continuous observations into fixed-width integer wire payloads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NullCalibrationEnvelope {
    /// Number of held-out OOD null samples aggregated.
    pub sample_count: usize,
    /// Conservative upper-envelope median of held-out OOD coherence.
    pub ood_coh_median: f32,
    /// Conservative robust MAD of held-out OOD coherence (floored at [`MAD_SAFETY_FLOOR`]).
    pub ood_coh_mad: f32,
    /// Conservative upper-quantile coherence floor (`ood_null_high`).
    pub calibrated_min_coherence: f32,
    /// Conservative median of held-out OOD unexplained ratios.
    pub ood_unexp_median: f32,
    /// Conservative robust MAD of held-out OOD unexplained ratios (floored at [`MAD_SAFETY_FLOOR`]).
    pub ood_unexp_mad: f32,
    /// Conservative upper-quantile unexplained-ratio ceiling (`ood_unexp_high`).
    pub calibrated_max_unexplained: f32,
    /// Conservative upper-envelope median of held-out OOD guard margins.
    pub guard_margin_median: f32,
    /// Conservative robust MAD of held-out OOD guard margins (floored at [`MAD_SAFETY_FLOOR`]).
    pub guard_margin_mad: f32,
    /// Conservative upper-quantile guard-margin ceiling (`guard_margin_high`).
    pub calibrated_max_guard_margin: f32,
}

impl NullCalibrationEnvelope {
    /// Fits a conservative [`NullCalibrationEnvelope`] from held-out stratified samples across all
    /// distinct `stratum` buckets having at least [`MIN_STRATUM_SAMPLES`] entries (zero RNG,
    /// bit-deterministic).
    #[must_use]
    pub fn fit_from_samples(samples: &[CalibrationSample]) -> Option<Self> {
        if samples.is_empty() {
            return None;
        }
        let coh_all: Vec<f32> = samples.iter().map(|s| s.coherence).collect();
        let unexp_all: Vec<f32> = samples.iter().map(|s| s.unexplained_ratio).collect();
        let guard_all: Vec<f32> = samples.iter().map(|s| s.guard_margin).collect();

        let sc = RobustScalarSummary::from_values(&coh_all)?;
        let su = RobustScalarSummary::from_values(&unexp_all)?;
        let sg = RobustScalarSummary::from_values(&guard_all)?;

        let mut coh_med = sc.median;
        let mut coh_mad = sc.mad.max(MAD_SAFETY_FLOOR);
        let mut coh_hi = sc.high_bound();
        let mut unexp_med = su.median;
        let mut unexp_mad = su.mad.max(MAD_SAFETY_FLOOR);
        let mut unexp_hi = su.high_bound();
        let mut guard_med = sg.median;
        let mut guard_mad = sg.mad.max(MAD_SAFETY_FLOOR);
        let mut guard_hi = sg.high_bound();

        // Apply per-stratum conservative envelopes deterministically in sorted stratum order.
        let strata: BTreeSet<u8> = samples.iter().map(|s| s.stratum).collect();
        for stratum in strata {
            let gc: Vec<f32> = samples
                .iter()
                .filter(|s| s.stratum == stratum)
                .map(|s| s.coherence)
                .collect();
            if gc.len() >= MIN_STRATUM_SAMPLES
                && let Some(gsc) = RobustScalarSummary::from_values(&gc)
            {
                coh_med = coh_med.max(gsc.median);
                coh_mad = coh_mad.max(gsc.mad);
                coh_hi = coh_hi.max(gsc.high_bound());
            }
            let gu: Vec<f32> = samples
                .iter()
                .filter(|s| s.stratum == stratum)
                .map(|s| s.unexplained_ratio)
                .collect();
            if gu.len() >= MIN_STRATUM_SAMPLES
                && let Some(gsu) = RobustScalarSummary::from_values(&gu)
            {
                unexp_med = unexp_med.max(gsu.median);
                unexp_mad = unexp_mad.max(gsu.mad);
                unexp_hi = unexp_hi.max(gsu.high_bound());
            }
            let gg: Vec<f32> = samples
                .iter()
                .filter(|s| s.stratum == stratum)
                .map(|s| s.guard_margin)
                .collect();
            if gg.len() >= MIN_STRATUM_SAMPLES
                && let Some(gsg) = RobustScalarSummary::from_values(&gg)
            {
                guard_med = guard_med.max(gsg.median);
                guard_mad = guard_mad.max(gsg.mad);
                guard_hi = guard_hi.max(gsg.high_bound());
            }
        }

        Some(Self {
            sample_count: samples.len(),
            ood_coh_median: coh_med,
            ood_coh_mad: coh_mad.max(MAD_SAFETY_FLOOR),
            calibrated_min_coherence: coh_hi,
            ood_unexp_median: unexp_med,
            ood_unexp_mad: unexp_mad.max(MAD_SAFETY_FLOOR),
            calibrated_max_unexplained: unexp_hi,
            guard_margin_median: guard_med,
            guard_margin_mad: guard_mad.max(MAD_SAFETY_FLOOR),
            calibrated_max_guard_margin: guard_hi,
        })
    }

    /// Evaluates a complete domain-agnostic [`GeometricDeviation`] relative to this calibrated
    /// nominal null envelope.
    #[inline]
    #[must_use]
    pub fn evaluate_deviation(
        &self,
        reference_coherence: f32,
        residual_ratio: f32,
        guard_margin: f32,
    ) -> GeometricDeviation {
        GeometricDeviation {
            residual_ratio,
            reference_coherence,
            coherence_excess_z: self.coherence_excess_z(reference_coherence),
            novelty_excess_z: self.novelty_excess_z(residual_ratio),
            guard_excess_z: self.guard_excess_z(guard_margin),
        }
    }

    /// Computes positive baseline-subtracted robust z-score for coherence above null envelope.
    #[inline]
    #[must_use]
    pub fn coherence_excess_z(&self, coherence: f32) -> f32 {
        safe_excess_z(coherence, self.calibrated_min_coherence, self.ood_coh_mad)
    }

    /// Computes positive baseline-subtracted robust z-score for unexplained novelty above the
    /// calibrated upper null envelope (`calibrated_max_unexplained`).
    #[inline]
    #[must_use]
    pub fn novelty_excess_z(&self, unexplained_ratio: f32) -> f32 {
        safe_excess_z(
            unexplained_ratio,
            self.calibrated_max_unexplained,
            self.ood_unexp_mad,
        )
    }

    /// Computes positive baseline-subtracted robust z-score for guard conflict above the calibrated
    /// upper null envelope (`calibrated_max_guard_margin`).
    #[inline]
    #[must_use]
    pub fn guard_excess_z(&self, guard_margin: f32) -> f32 {
        safe_excess_z(
            guard_margin,
            self.calibrated_max_guard_margin,
            self.guard_margin_mad,
        )
    }

    /// Maps a non-negative z-score excess monotonically into Q0.7 (`0..=127`) via `z / (1 + z)`.
    ///
    /// Guarantees `0.0 -> 0` and any strictly positive excess maps into `1..=127` with zero
    /// empirical cutoff thresholds.
    #[inline]
    #[must_use]
    pub fn quantize_excess_z_q7(z_excess: f32) -> u8 {
        if !z_excess.is_finite() || z_excess <= 0.0 {
            return 0;
        }
        let ratio = z_excess / (1.0 + z_excess);
        let scaled = (ratio * 127.0_f32).ceil().clamp(1.0, 127.0);
        scaled as u8
    }
}

/// Calibrated per-stratum scalar upper null bound produced by [`ScalarNullFloor`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalarStratumBound {
    /// Number of finite null observations in this stratum.
    pub sample_count: usize,
    /// Median null score in this stratum.
    pub median: f32,
    /// Robust MAD dispersion in this stratum (floored at [`MAD_SAFETY_FLOOR`]).
    pub mad: f32,
    /// Maximum finite null score observed in this stratum.
    pub observed_max: f32,
    /// Calibrated conservative rejection floor (`score <= floor` is treated as null/OOD).
    pub floor: f32,
}

impl ScalarStratumBound {
    fn from_summary(
        summary: RobustScalarSummary,
        sample_count: usize,
        sigma_margin: f32,
        min_floor: f32,
    ) -> Self {
        let mad = if summary.mad.is_finite() {
            summary.mad.max(MAD_SAFETY_FLOOR)
        } else {
            MAD_SAFETY_FLOOR
        };
        let robust_sigma =
            (f64::from(MAD_TO_SIGMA) * f64::from(mad)).max(f64::from(MAD_SAFETY_FLOOR));
        let margin = if sigma_margin.is_finite() {
            f64::from(sigma_margin.max(0.0))
        } else {
            0.0
        };
        let tail = f64::from(summary.high_bound()) + margin * robust_sigma;
        let floor_f64 = tail.max(f64::from(min_floor));
        let floor = if floor_f64.is_finite() {
            floor_f64.clamp(f64::from(-f32::MAX), f64::from(f32::MAX)) as f32
        } else {
            summary.max.max(min_floor)
        };
        Self {
            sample_count,
            median: summary.median,
            mad,
            observed_max: summary.max,
            floor,
        }
    }

    /// Computes positive robust z-score excess strictly above [`Self::floor`].
    #[inline]
    #[must_use]
    pub fn excess_z(&self, score: f32) -> f32 {
        safe_excess_z(score, self.floor, self.mad)
    }
}

#[inline]
fn safe_excess_z(value: f32, floor: f32, mad: f32) -> f32 {
    if !value.is_finite() || !floor.is_finite() || value <= floor {
        return 0.0;
    }
    let mad_f64 = if mad.is_finite() {
        f64::from(mad).max(f64::from(MAD_SAFETY_FLOOR))
    } else {
        f64::from(MAD_SAFETY_FLOOR)
    };
    let sigma = (f64::from(MAD_TO_SIGMA) * mad_f64).max(f64::from(MAD_SAFETY_FLOOR));
    let z = (f64::from(value) - f64::from(floor)) / sigma;
    if !z.is_finite() || z <= 0.0 {
        0.0
    } else if z > f64::from(f32::MAX) {
        f32::MAX
    } else {
        z as f32
    }
}

/// Domain-agnostic stratified scalar OOD null floor (`0` external deps, bit-deterministic).
///
/// Calibrates per-stratum rejection floors directly from held-out null peak scores measured
/// against the live reference set, naturally absorbing multiple-comparison drift as the reference
/// set grows while preventing cross-stratum bias.
#[derive(Debug, Clone, PartialEq)]
pub struct ScalarNullFloor {
    /// Global fallback bound aggregated across all finite null samples.
    pub global: ScalarStratumBound,
    /// Per-stratum bounds for strata meeting [`MIN_STRATUM_SAMPLES`].
    strata: BTreeMap<u8, ScalarStratumBound>,
}

impl ScalarNullFloor {
    /// Fits a stratified [`ScalarNullFloor`] from `(stratum, null_score)` pairs.
    ///
    /// `sigma_margin` adds conservative tail headroom above the empirical null maximum;
    /// `min_floor` bounds the degenerate all-zero null case.
    #[must_use]
    pub fn fit_stratified(
        samples: &[(u8, f32)],
        sigma_margin: f32,
        min_floor: f32,
    ) -> Option<Self> {
        let margin = if sigma_margin.is_finite() {
            sigma_margin.max(0.0)
        } else {
            0.0
        };
        let floor_min = if min_floor.is_finite() {
            min_floor.max(0.0)
        } else {
            0.0
        };
        let all_vals: Vec<f32> = samples
            .iter()
            .map(|&(_, v)| v)
            .filter(|v| v.is_finite())
            .collect();
        let global_summary = RobustScalarSummary::from_values(&all_vals)?;
        let global =
            ScalarStratumBound::from_summary(global_summary, all_vals.len(), margin, floor_min);

        let mut grouped: BTreeMap<u8, Vec<f32>> = BTreeMap::new();
        for &(st, val) in samples {
            if val.is_finite() {
                grouped.entry(st).or_default().push(val);
            }
        }
        let mut strata = BTreeMap::new();
        for (st, vals) in grouped {
            if vals.len() >= MIN_STRATUM_SAMPLES
                && let Some(sum) = RobustScalarSummary::from_values(&vals)
            {
                strata.insert(
                    st,
                    ScalarStratumBound::from_summary(sum, vals.len(), margin, floor_min),
                );
            }
        }
        Some(Self { global, strata })
    }

    /// Returns the calibrated [`ScalarStratumBound`] for `stratum`, falling back to
    /// [`Self::global`] when `stratum` had fewer than [`MIN_STRATUM_SAMPLES`] null observations.
    #[inline]
    #[must_use]
    pub fn bound_for(&self, stratum: u8) -> ScalarStratumBound {
        self.strata.get(&stratum).copied().unwrap_or(self.global)
    }

    /// Returns the conservative floor across `strata_set` (taking the maximum floor among the
    /// listed strata, or [`Self::global`] when empty). Useful for mixed-stratum inputs.
    #[must_use]
    pub fn conservative_floor_for_any(&self, strata_set: &[u8]) -> ScalarStratumBound {
        let mut best: Option<ScalarStratumBound> = None;
        for &st in strata_set {
            let b = self.bound_for(st);
            if best.is_none_or(|cur| b.floor > cur.floor) {
                best = Some(b);
            }
        }
        best.unwrap_or(self.global)
    }

    /// Computes positive robust z-score excess above the calibrated floor for `stratum`.
    #[inline]
    #[must_use]
    pub fn excess_z(&self, stratum: u8, score: f32) -> f32 {
        self.bound_for(stratum).excess_z(score)
    }

    /// Quantizes positive robust z-score excess for `stratum` into Q0.7 (`0..=127`).
    #[inline]
    #[must_use]
    pub fn excess_q7(&self, stratum: u8, score: f32) -> u8 {
        NullCalibrationEnvelope::quantize_excess_z_q7(self.excess_z(stratum, score))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_envelope_uses_conservative_upper_tail_across_multiple_strata() {
        let samples: Vec<CalibrationSample> = (0..12)
            .map(|k| CalibrationSample {
                stratum: (k % 3) as u8,
                coherence: 0.20 + (k as f32) * 0.01,
                unexplained_ratio: 0.80 + (k as f32) * 0.01,
                guard_margin: -0.40 + (k as f32) * 0.01,
            })
            .collect();
        let env = NullCalibrationEnvelope::fit_from_samples(&samples).unwrap();
        assert!(env.calibrated_max_unexplained >= env.ood_unexp_median);
        assert!(env.calibrated_max_guard_margin >= env.guard_margin_median);

        let inside = env.evaluate_deviation(
            env.ood_coh_median,
            env.ood_unexp_median + 0.01,
            env.guard_margin_median + 0.01,
        );
        assert_eq!(inside.coherence_excess_z, 0.0);
        assert_eq!(inside.novelty_excess_z, 0.0);
        assert_eq!(inside.guard_excess_z, 0.0);
        assert_eq!(inside.novelty_excess_q7(), 0);

        let outside = env.evaluate_deviation(
            env.calibrated_min_coherence + 0.1,
            env.calibrated_max_unexplained + 0.05,
            env.calibrated_max_guard_margin + 0.1,
        );
        assert!(outside.coherence_excess_q7() > 0);
        assert!(outside.novelty_excess_q7() > 0);
        assert!(outside.guard_excess_q7() > 0);
    }

    #[test]
    fn scalar_null_floor_isolates_per_stratum_distributions_and_rejects_null_tail() {
        let mut samples = Vec::new();
        for i in 0..8 {
            // Stratum 0 has low null scores (~0.05..0.12).
            samples.push((0u8, 0.05 + (i as f32) * 0.01));
            // Stratum 1 has higher null scores (~0.20..0.27).
            samples.push((1u8, 0.20 + (i as f32) * 0.01));
        }
        let floor = ScalarNullFloor::fit_stratified(&samples, 1.0, 0.05).expect("fit floor");
        let b0 = floor.bound_for(0);
        let b1 = floor.bound_for(1);
        assert!(b1.floor > b0.floor);
        assert_eq!(floor.excess_q7(0, 0.12), 0);
        assert_eq!(floor.excess_q7(1, 0.27), 0);
        assert!(floor.excess_q7(0, 0.22) > 0);
        assert_eq!(floor.excess_q7(1, 0.22), 0);
        assert!(floor.excess_q7(1, 0.45) > 0);
        let mixed = floor.conservative_floor_for_any(&[0, 1]);
        assert!((mixed.floor - b1.floor).abs() < 1e-6);

        // Outlier resilience: 1 isolated extreme probe must not blow up the calibrated floor.
        let mut with_outlier: Vec<(u8, f32)> =
            (0..19).map(|i| (0u8, 0.02 + (i as f32) * 0.003)).collect();
        with_outlier.push((0u8, 0.40));
        let robust = ScalarNullFloor::fit_stratified(&with_outlier, 0.75, 0.08).expect("fit");
        assert!(
            robust.bound_for(0).floor < 0.20,
            "isolated outlier must not pull calibrated floor to 0.40: {}",
            robust.bound_for(0).floor
        );
    }
}
