// name: adapters/llm/src/pooling/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Multilingual LLM startup prior probes (`startup_prior_probes.txt`) and script-family
//! stratification (`ScriptGroup`, `NullProbeSample`) over `liminika-projection` (`0` external
//! deps, `0` `unsafe`, WASM-compatible).

use liminika_projection::null_calibration::{CalibrationSample, NullCalibrationEnvelope};

/// Embedded 24-prompt multilingual neutral startup prior probe corpus.
pub const DEFAULT_STARTUP_PRIOR_PROBES_RAW: &str = include_str!("startup_prior_probes.txt");

/// Parses non-empty, non-comment neutral startup prior probes deterministically.
#[must_use]
pub fn default_startup_prior_probes() -> Vec<&'static str> {
    DEFAULT_STARTUP_PRIOR_PROBES_RAW
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect()
}

/// Coarse script-family bucket preventing cross-script bimodal calibration skew.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScriptGroup {
    /// Predominantly ASCII text (`< 25%` non-ASCII non-whitespace characters).
    AsciiDominant,
    /// Non-ASCII script text (CJK, Japanese, Cyrillic, etc.; `>= 25%` non-ASCII chars).
    NonAsciiDominant,
}

impl ScriptGroup {
    /// Converts this script-family bucket to a stable `u8` stratum key for `liminika-projection`.
    #[inline]
    #[must_use]
    pub const fn as_stratum(self) -> u8 {
        match self {
            Self::AsciiDominant => 0,
            Self::NonAsciiDominant => 1,
        }
    }
}

/// Classifies `text` deterministically into [`ScriptGroup`] without external language detectors.
#[must_use]
pub fn classify_script_group(text: &str) -> ScriptGroup {
    let mut total = 0usize;
    let mut non_ascii = 0usize;
    for ch in text.chars() {
        if ch.is_whitespace() {
            continue;
        }
        total += 1;
        if !ch.is_ascii() {
            non_ascii += 1;
        }
    }
    if total > 0 && non_ascii.saturating_mul(4) >= total {
        ScriptGroup::NonAsciiDominant
    } else {
        ScriptGroup::AsciiDominant
    }
}

/// One held-out null-calibration probe observation used to fit [`NullCalibrationEnvelope`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NullProbeSample {
    /// Script group of the held-out prompt.
    pub script: ScriptGroup,
    /// Peak coherence against reference anchors (`[-1.0, 1.0]`).
    pub coherence: f32,
    /// Unexplained residual ratio (`[0.0, 1.0]`).
    pub unexplained_ratio: f32,
    /// Guard margin score (`[-1.0, 1.0]`).
    pub guard_margin: f32,
}

impl From<NullProbeSample> for CalibrationSample {
    #[inline]
    fn from(sample: NullProbeSample) -> Self {
        Self {
            stratum: sample.script.as_stratum(),
            coherence: sample.coherence,
            unexplained_ratio: sample.unexplained_ratio,
            guard_margin: sample.guard_margin,
        }
    }
}

/// Fits a conservative [`NullCalibrationEnvelope`] from script-stratified held-out probe samples
/// (zero RNG, bit-deterministic), delegating directly to `liminika-projection`.
#[must_use]
pub fn fit_null_envelope_from_probes(
    samples: &[NullProbeSample],
) -> Option<NullCalibrationEnvelope> {
    let generic: Vec<CalibrationSample> = samples.iter().copied().map(Into::into).collect();
    NullCalibrationEnvelope::fit_from_samples(&generic)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_envelope_uses_conservative_upper_tail_for_all_excess_scores() {
        let samples: Vec<NullProbeSample> = (0..12)
            .map(|k| NullProbeSample {
                script: if k % 2 == 0 {
                    ScriptGroup::AsciiDominant
                } else {
                    ScriptGroup::NonAsciiDominant
                },
                coherence: 0.20 + (k as f32) * 0.01,
                unexplained_ratio: 0.80 + (k as f32) * 0.01,
                guard_margin: -0.40 + (k as f32) * 0.01,
            })
            .collect();
        let env = fit_null_envelope_from_probes(&samples).unwrap();
        assert!(env.calibrated_max_unexplained >= env.ood_unexp_median);
        assert!(env.calibrated_max_guard_margin >= env.guard_margin_median);

        // Values inside the calibrated upper envelope produce strictly zero excess.
        assert_eq!(env.coherence_excess_z(env.ood_coh_median), 0.0);
        assert_eq!(env.novelty_excess_z(env.ood_unexp_median + 0.01), 0.0);
        assert_eq!(env.guard_excess_z(env.guard_margin_median + 0.01), 0.0);

        // True excursions above the conservative upper bound produce strictly positive Q0.7 excess.
        assert!(
            NullCalibrationEnvelope::quantize_excess_z_q7(
                env.novelty_excess_z(env.calibrated_max_unexplained + 0.05)
            ) > 0
        );
    }
}
