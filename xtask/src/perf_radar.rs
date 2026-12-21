// name: xtask/src/perf_radar.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Local / Release Performance Anomaly Radar (`cargo xtask --perf-radar [--avx2]
//! [--allow-approved-delta]`), strictly decoupled from `--ci-local`.
//!
//! Runs the `liminika-kernel` `release_single_path_latency_probe` in Release mode with a
//! discarded warmup run followed by five measured samples, computes median, best, and IQR
//! latencies over `validated_nominal` (`step_kernel_validated` nominal early-return), and
//! evaluates the SSOT `OR` anomaly rule:
//! - Hard ceiling: `median_ns >= 100.0 ns` (fails closed unconditionally, even with
//!   `--allow-approved-delta`),
//! - Relative tolerance: `delta_pct > +15.0%` vs baseline,
//! - Absolute tolerance: `delta_ns > +15.0 ns` vs baseline.

use std::env;
use std::path::Path;
use std::process::Command;

/// Default Release baseline for `validated_nominal` (`step_kernel_validated` nominal early-return).
pub const PERF_RADAR_DEFAULT_BASELINE_NS: f64 = 65.23;

/// `--avx2` (`RUSTFLAGS="-C target-feature=+avx2,+fma"`) Release baseline for `validated_nominal`.
pub const PERF_RADAR_AVX2_BASELINE_NS: f64 = 64.68;

/// Constitutional hard ceiling (`ns/step`); any median `>= 100.0 ns` fails closed unconditionally.
pub const PERF_RADAR_HARD_CEILING_NS: f64 = 100.0;

/// Relative positive regression tolerance (`+15.0%`) above the active baseline.
pub const PERF_RADAR_REL_TOLERANCE_PCT: f64 = 15.0;

/// Absolute positive regression tolerance (`+15.0 ns`) above the active baseline.
pub const PERF_RADAR_ABS_TOLERANCE_NS: f64 = 15.0;

/// Number of discarded warmup probe executions before measured sampling to stabilize boost clocks.
pub const PERF_RADAR_WARMUP_RUNS: usize = 1;

/// Number of consecutive measured Release probe executions aggregated for median, best, and IQR.
pub const PERF_RADAR_RUNS: usize = 5;

/// Isolated Cargo target directory used strictly when `--avx2` is requested so default `target/`
/// artifacts remain untouched.
pub const PERF_RADAR_AVX2_TARGET_DIR: &str = "target/perf-radar-avx2";

/// CLI options controlling `cargo xtask --perf-radar`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PerfRadarOptions {
    /// Enable `RUSTFLAGS="-C target-feature=+avx2,+fma"` in isolated `target/perf-radar-avx2`.
    pub avx2: bool,
    /// Permit soft delta regressions (`> +15.0%` or `> +15.0 ns`) strictly while `median_ns < 100.0`.
    pub allow_approved_delta: bool,
}

impl PerfRadarOptions {
    /// Returns the SSOT baseline (`ns/step`) corresponding to `self.avx2`.
    #[must_use]
    pub const fn baseline_ns(self) -> f64 {
        if self.avx2 {
            PERF_RADAR_AVX2_BASELINE_NS
        } else {
            PERF_RADAR_DEFAULT_BASELINE_NS
        }
    }

    /// Returns the human-readable profile label.
    #[must_use]
    pub const fn profile_label(self) -> &'static str {
        if self.avx2 {
            "release+avx2+fma"
        } else {
            "release-default"
        }
    }
}

/// Parsed single-run metrics emitted by `release_single_path_latency_probe`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatencyProbeSample {
    /// `step_kernel` nominal early-return latency (`ns/step`).
    pub nominal_early_return_ns: f64,
    /// `step_kernel` dynamic full-path latency (`ns/step`).
    pub dynamic_step_ns: f64,
    /// `step_kernel_validated` nominal early-return latency (`ns/step`; primary radar metric).
    pub validated_nominal_ns: f64,
    /// `step_kernel_validated` dynamic full-path latency (`ns/step`).
    pub validated_dynamic_ns: f64,
    /// Number of inner loop iterations executed (`> 0`).
    pub iters: usize,
}

/// Deterministic five-path verdict produced by [`evaluate_perf_radar`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerfRadarVerdict {
    /// Median is below `100.0 ns` and within both `+15.0%` and `+15.0 ns` of baseline.
    Pass,
    /// Median is below `100.0 ns` and exceeds `+15.0%` or `+15.0 ns`, explicitly accepted via
    /// `--allow-approved-delta`.
    ApprovedDeltaPass,
    /// Median is below `100.0 ns` but exceeds `+15.0%` or `+15.0 ns` without
    /// `--allow-approved-delta`.
    DeltaAnomaly,
    /// Median reached or exceeded the hard `100.0 ns` constitutional ceiling (never bypassable).
    HardCeilingAnomaly,
    /// Empty sample list, non-finite measurement, or negative latency (fail-closed).
    InvalidMeasurement,
}

impl PerfRadarVerdict {
    /// Returns `true` iff this verdict exits with status `0`.
    #[must_use]
    pub const fn is_success(self) -> bool {
        matches!(self, Self::Pass | Self::ApprovedDeltaPass)
    }

    /// Stable machine-readable verdict label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::ApprovedDeltaPass => "APPROVED-DELTA-PASS",
            Self::DeltaAnomaly => "ANOMALY-DELTA",
            Self::HardCeilingAnomaly => "ANOMALY-HARD-CEILING",
            Self::InvalidMeasurement => "INVALID-MEASUREMENT",
        }
    }
}

/// Aggregated multi-run radar report evaluated against SSOT tolerances.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerfRadarReport {
    /// Active baseline (`ns/step`).
    pub baseline_ns: f64,
    /// Number of measured samples aggregated (excluding warmup runs).
    pub sample_count: usize,
    /// Median `validated_nominal` latency across runs (`ns/step`).
    pub median_validated_nominal_ns: f64,
    /// Best (minimum) `validated_nominal` latency across runs (`ns/step`).
    pub best_validated_nominal_ns: f64,
    /// Interquartile range (`Q3 - Q1`) of `validated_nominal` latency (`ns/step`).
    pub iqr_validated_nominal_ns: f64,
    /// Median `validated_dynamic` latency across runs (`ns/step`).
    pub median_validated_dynamic_ns: f64,
    /// Best (minimum) `validated_dynamic` latency across runs (`ns/step`).
    pub best_validated_dynamic_ns: f64,
    /// Interquartile range (`Q3 - Q1`) of `validated_dynamic` latency (`ns/step`).
    pub iqr_validated_dynamic_ns: f64,
    /// Signed absolute delta (`median_validated_nominal_ns - baseline_ns`).
    pub delta_ns: f64,
    /// Signed relative delta (`(delta_ns / baseline_ns) * 100.0`).
    pub delta_pct: f64,
    /// Whether `median_validated_nominal_ns >= 100.0 ns`.
    pub exceeded_hard_ceiling: bool,
    /// Whether `delta_pct > +15.0%`.
    pub exceeded_rel_tolerance: bool,
    /// Whether `delta_ns > +15.0 ns`.
    pub exceeded_abs_tolerance: bool,
    /// Final five-path verdict.
    pub verdict: PerfRadarVerdict,
}

/// Parses the `RELEASE_LATENCY_PROBE:` output line fail-closed.
///
/// Expected format:
/// `RELEASE_LATENCY_PROBE: nominal_early_return=80.10 ns/step, dynamic_step=270.20 ns/step,`
/// `validated_nominal=65.23 ns/step, validated_dynamic=249.24 ns/step (iters=1000000)`
pub fn parse_release_latency_probe_output(stdout: &str) -> Result<LatencyProbeSample, String> {
    let Some(line) = stdout
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with("RELEASE_LATENCY_PROBE:"))
    else {
        return Err("missing `RELEASE_LATENCY_PROBE:` line in probe stdout".to_string());
    };

    let nominal_early_return_ns = extract_metric_ns(line, "nominal_early_return=")?;
    let dynamic_step_ns = extract_metric_ns(line, "dynamic_step=")?;
    let validated_nominal_ns = extract_metric_ns(line, "validated_nominal=")?;
    let validated_dynamic_ns = extract_metric_ns(line, "validated_dynamic=")?;
    let iters = extract_iters(line)?;
    if iters == 0 {
        return Err("invalid probe iteration count `iters=0`".to_string());
    }

    Ok(LatencyProbeSample {
        nominal_early_return_ns,
        dynamic_step_ns,
        validated_nominal_ns,
        validated_dynamic_ns,
        iters,
    })
}

fn extract_metric_ns(line: &str, key: &str) -> Result<f64, String> {
    let Some(after_key) = line.split(key).nth(1) else {
        return Err(format!("missing `{key}` in `{line}`"));
    };
    let Some(raw_num) = after_key.split(" ns/step").next() else {
        return Err(format!(
            "missing ` ns/step` suffix after `{key}` in `{line}`"
        ));
    };
    let val = raw_num
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("invalid float `{raw_num}` for `{key}`"))?;
    if !val.is_finite() || val < 0.0 {
        return Err(format!(
            "non-finite or negative latency `{val}` for `{key}`"
        ));
    }
    Ok(val)
}

fn extract_iters(line: &str) -> Result<usize, String> {
    let Some(after_iters) = line.split("(iters=").nth(1) else {
        return Err(format!("missing `(iters=...)` in `{line}`"));
    };
    let Some(raw_num) = after_iters.split(')').next() else {
        return Err(format!("unterminated `(iters=...)` in `{line}`"));
    };
    raw_num
        .trim()
        .parse::<usize>()
        .map_err(|_| format!("invalid integer `{raw_num}` for `iters`"))
}

fn slice_median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) * 0.5
    }
}

/// Computes `(median, best, iqr)` from non-empty, finite, non-negative samples using exclusive
/// Tukey quartiles (`Q1 = median(lower_half)`, `Q3 = median(upper_half)`, `IQR = Q3 - Q1`).
fn sorted_median_best_iqr(values: &[f64]) -> Option<(f64, f64, f64)> {
    if values.is_empty() || values.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let best = sorted[0];
    let median = slice_median(&sorted);
    let n = sorted.len();
    let iqr = if n < 2 {
        0.0
    } else {
        let q1 = slice_median(&sorted[..n / 2]);
        let q3 = slice_median(&sorted[n.div_ceil(2)..]);
        (q3 - q1).max(0.0)
    };
    Some((median, best, iqr))
}

/// Evaluates `samples` against the SSOT `OR` anomaly rule (`median >= 100.0 ns || > +15.0% || >
/// +15.0 ns`) and returns a deterministic [`PerfRadarReport`].
#[must_use]
pub fn evaluate_perf_radar(
    samples: &[LatencyProbeSample],
    opts: PerfRadarOptions,
) -> PerfRadarReport {
    let baseline_ns = opts.baseline_ns();
    let invalid = PerfRadarReport {
        baseline_ns,
        sample_count: samples.len(),
        median_validated_nominal_ns: f64::NAN,
        best_validated_nominal_ns: f64::NAN,
        iqr_validated_nominal_ns: f64::NAN,
        median_validated_dynamic_ns: f64::NAN,
        best_validated_dynamic_ns: f64::NAN,
        iqr_validated_dynamic_ns: f64::NAN,
        delta_ns: f64::NAN,
        delta_pct: f64::NAN,
        exceeded_hard_ceiling: false,
        exceeded_rel_tolerance: false,
        exceeded_abs_tolerance: false,
        verdict: PerfRadarVerdict::InvalidMeasurement,
    };

    if samples.is_empty() || !baseline_ns.is_finite() || baseline_ns <= 0.0 {
        return invalid;
    }

    let nominal_vals: Vec<f64> = samples.iter().map(|s| s.validated_nominal_ns).collect();
    let dynamic_vals: Vec<f64> = samples.iter().map(|s| s.validated_dynamic_ns).collect();
    let Some((med_nom, best_nom, iqr_nom)) = sorted_median_best_iqr(&nominal_vals) else {
        return invalid;
    };
    let Some((med_dyn, best_dyn, iqr_dyn)) = sorted_median_best_iqr(&dynamic_vals) else {
        return invalid;
    };

    let delta_ns = med_nom - baseline_ns;
    let delta_pct = (delta_ns / baseline_ns) * 100.0;
    let exceeded_hard_ceiling = med_nom >= PERF_RADAR_HARD_CEILING_NS;
    let exceeded_rel_tolerance = delta_pct > PERF_RADAR_REL_TOLERANCE_PCT;
    let exceeded_abs_tolerance = delta_ns > PERF_RADAR_ABS_TOLERANCE_NS;

    let verdict = if exceeded_hard_ceiling {
        PerfRadarVerdict::HardCeilingAnomaly
    } else if exceeded_rel_tolerance || exceeded_abs_tolerance {
        if opts.allow_approved_delta {
            PerfRadarVerdict::ApprovedDeltaPass
        } else {
            PerfRadarVerdict::DeltaAnomaly
        }
    } else {
        PerfRadarVerdict::Pass
    };

    PerfRadarReport {
        baseline_ns,
        sample_count: samples.len(),
        median_validated_nominal_ns: med_nom,
        best_validated_nominal_ns: best_nom,
        iqr_validated_nominal_ns: iqr_nom,
        median_validated_dynamic_ns: med_dyn,
        best_validated_dynamic_ns: best_dyn,
        iqr_validated_dynamic_ns: iqr_dyn,
        delta_ns,
        delta_pct,
        exceeded_hard_ceiling,
        exceeded_rel_tolerance,
        exceeded_abs_tolerance,
        verdict,
    }
}

fn invoke_release_latency_probe(
    cargo: &std::ffi::OsStr,
    root: &Path,
    opts: PerfRadarOptions,
    phase_label: &str,
) -> Result<LatencyProbeSample, String> {
    let mut cmd = Command::new(cargo);
    cmd.current_dir(root);
    if opts.avx2 {
        cmd.env("RUSTFLAGS", "-C target-feature=+avx2,+fma");
        cmd.args([
            "test",
            "--locked",
            "--release",
            "--target-dir",
            PERF_RADAR_AVX2_TARGET_DIR,
        ]);
    } else {
        cmd.env_remove("RUSTFLAGS");
        cmd.args(["test", "--locked", "--release"]);
    }
    cmd.args([
        "-p",
        "liminika-kernel",
        "--test",
        "zero_alloc",
        "release_single_path_latency_probe",
        "--",
        "--ignored",
        "--nocapture",
    ]);

    let out = cmd
        .output()
        .map_err(|e| format!("failed to run release latency probe ({phase_label}): {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "release latency probe failed on {phase_label} (exit {:?}):\n{stderr}",
            out.status.code()
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    parse_release_latency_probe_output(&stdout)
}

/// Runs warmup + five measured Release latency probes and prints median, best, and IQR summary.
pub fn run_perf_radar(root: &Path, opts: PerfRadarOptions) -> Result<PerfRadarReport, String> {
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut samples = Vec::with_capacity(PERF_RADAR_RUNS);

    println!(
        "=== LiminiKa Performance Anomaly Radar ({}, warmup={}, runs={}, baseline={:.2} ns) ===",
        opts.profile_label(),
        PERF_RADAR_WARMUP_RUNS,
        PERF_RADAR_RUNS,
        opts.baseline_ns(),
    );

    for warmup_idx in 1..=PERF_RADAR_WARMUP_RUNS {
        let sample = invoke_release_latency_probe(
            &cargo,
            root,
            opts,
            &format!("warmup {warmup_idx}/{PERF_RADAR_WARMUP_RUNS}"),
        )?;
        println!(
            "  warmup {warmup_idx}/{PERF_RADAR_WARMUP_RUNS} [discarded]: \
             validated_nominal={:.2} ns/step, validated_dynamic={:.2} ns/step (iters={})",
            sample.validated_nominal_ns, sample.validated_dynamic_ns, sample.iters
        );
    }

    for run_idx in 1..=PERF_RADAR_RUNS {
        let sample = invoke_release_latency_probe(
            &cargo,
            root,
            opts,
            &format!("run {run_idx}/{PERF_RADAR_RUNS}"),
        )?;
        println!(
            "  run {run_idx}/{PERF_RADAR_RUNS}: validated_nominal={:.2} ns/step, \
             validated_dynamic={:.2} ns/step (iters={})",
            sample.validated_nominal_ns, sample.validated_dynamic_ns, sample.iters
        );
        samples.push(sample);
    }

    let report = evaluate_perf_radar(&samples, opts);
    println!(
        "  summary: verdict={} n={} median={:.2} ns/step best={:.2} ns/step iqr={:.2} ns \
         baseline={:.2} ns/step delta={:+.2} ns ({:+.2}%) \
         validated_dynamic_median={:.2} ns/step (best={:.2}, iqr={:.2})",
        report.verdict.label(),
        report.sample_count,
        report.median_validated_nominal_ns,
        report.best_validated_nominal_ns,
        report.iqr_validated_nominal_ns,
        report.baseline_ns,
        report.delta_ns,
        report.delta_pct,
        report.median_validated_dynamic_ns,
        report.best_validated_dynamic_ns,
        report.iqr_validated_dynamic_ns,
    );
    println!(
        "  rule (OR): hard_ceiling>={:.1}ns={} | rel>+{:.1}%={} | abs>+{:.1}ns={}",
        PERF_RADAR_HARD_CEILING_NS,
        report.exceeded_hard_ceiling,
        PERF_RADAR_REL_TOLERANCE_PCT,
        report.exceeded_rel_tolerance,
        PERF_RADAR_ABS_TOLERANCE_NS,
        report.exceeded_abs_tolerance,
    );

    if report.verdict.is_success() {
        Ok(report)
    } else {
        Err(format!(
            "performance radar triggered {} (median={:.2} ns, best={:.2} ns, iqr={:.2} ns vs \
             baseline={:.2} ns, delta={:+.2} ns / {:+.2}%; hard ceiling={:.1} ns)",
            report.verdict.label(),
            report.median_validated_nominal_ns,
            report.best_validated_nominal_ns,
            report.iqr_validated_nominal_ns,
            report.baseline_ns,
            report.delta_ns,
            report.delta_pct,
            PERF_RADAR_HARD_CEILING_NS,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(validated_nominal_ns: f64, validated_dynamic_ns: f64) -> LatencyProbeSample {
        LatencyProbeSample {
            nominal_early_return_ns: validated_nominal_ns + 15.0,
            dynamic_step_ns: validated_dynamic_ns + 25.0,
            validated_nominal_ns,
            validated_dynamic_ns,
            iters: 1_000_000,
        }
    }

    #[test]
    fn parser_extracts_valid_probe_line_and_rejects_malformed_or_zero_iters() {
        let valid = "\
running 1 test\n\
RELEASE_LATENCY_PROBE: nominal_early_return=83.40 ns/step, dynamic_step=279.10 ns/step, \
validated_nominal=65.23 ns/step, validated_dynamic=249.24 ns/step (iters=1000000)\n\
test release_single_path_latency_probe ... ok\n";
        let parsed = parse_release_latency_probe_output(valid).expect("valid probe line");
        assert!((parsed.nominal_early_return_ns - 83.40).abs() < 1e-9);
        assert!((parsed.dynamic_step_ns - 279.10).abs() < 1e-9);
        assert!((parsed.validated_nominal_ns - 65.23).abs() < 1e-9);
        assert!((parsed.validated_dynamic_ns - 249.24).abs() < 1e-9);
        assert_eq!(parsed.iters, 1_000_000);

        for bad in [
            "no probe line here",
            "RELEASE_LATENCY_PROBE: nominal_early_return=NaN ns/step, dynamic_step=1.0 ns/step, \
             validated_nominal=65.0 ns/step, validated_dynamic=250.0 ns/step (iters=10)",
            "RELEASE_LATENCY_PROBE: nominal_early_return=80.0 ns/step, dynamic_step=1.0 ns/step, \
             validated_nominal=-1.0 ns/step, validated_dynamic=250.0 ns/step (iters=10)",
            "RELEASE_LATENCY_PROBE: nominal_early_return=80.0 ns/step, dynamic_step=1.0 ns/step, \
             validated_nominal=65.0 ns/step, validated_dynamic=250.0 ns/step (iters=0)",
            "RELEASE_LATENCY_PROBE: nominal_early_return=80.0 ns/step (iters=10)",
        ] {
            assert!(
                parse_release_latency_probe_output(bad).is_err(),
                "expected parser rejection for `{bad}`"
            );
        }
    }

    #[test]
    fn evaluate_covers_all_five_verdict_paths_and_or_tolerance_rule() {
        let default_opts = PerfRadarOptions {
            avx2: false,
            allow_approved_delta: false,
        };
        let avx2_opts = PerfRadarOptions {
            avx2: true,
            allow_approved_delta: false,
        };

        // 1. Pass (default baseline 65.23 ns, 5 samples: sorted [64, 66, 68, 70, 72] ->
        //    median=68.0, best=64.0, Q1=65.0, Q3=71.0, IQR=6.0).
        let pass = evaluate_perf_radar(
            &[
                sample(72.0, 260.0),
                sample(64.0, 248.0),
                sample(68.0, 252.0),
                sample(70.0, 256.0),
                sample(66.0, 250.0),
            ],
            default_opts,
        );
        assert_eq!(pass.verdict, PerfRadarVerdict::Pass);
        assert!(pass.verdict.is_success());
        assert_eq!(pass.sample_count, 5);
        assert!((pass.median_validated_nominal_ns - 68.0).abs() < 1e-9);
        assert!((pass.best_validated_nominal_ns - 64.0).abs() < 1e-9);
        assert!((pass.iqr_validated_nominal_ns - 6.0).abs() < 1e-9);
        assert!((pass.iqr_validated_dynamic_ns - 9.0).abs() < 1e-9);
        assert!(!pass.exceeded_hard_ceiling);
        assert!(!pass.exceeded_rel_tolerance);
        assert!(!pass.exceeded_abs_tolerance);
        assert_eq!(avx2_opts.profile_label(), "release+avx2+fma");

        // 2. DeltaAnomaly via relative > +15.0% OR rule even when abs <= +15.0 ns
        //    (65.23 * 1.16 = 75.67 ns -> +10.44 ns <= +15.0 ns, +16.0% > +15.0%).
        let rel_fail = evaluate_perf_radar(
            &[
                sample(75.7, 260.0),
                sample(75.7, 260.0),
                sample(75.7, 260.0),
            ],
            default_opts,
        );
        assert_eq!(rel_fail.verdict, PerfRadarVerdict::DeltaAnomaly);
        assert!(!rel_fail.verdict.is_success());
        assert!(rel_fail.exceeded_rel_tolerance);
        assert!(!rel_fail.exceeded_abs_tolerance);

        // 2b. DeltaAnomaly on --avx2 baseline (64.68 ns -> 75.0 ns = +15.96% > +15.0%).
        let avx2_fail = evaluate_perf_radar(
            &[
                sample(75.0, 250.0),
                sample(75.0, 250.0),
                sample(75.0, 250.0),
            ],
            avx2_opts,
        );
        assert_eq!(avx2_fail.verdict, PerfRadarVerdict::DeltaAnomaly);
        assert!((avx2_fail.baseline_ns - PERF_RADAR_AVX2_BASELINE_NS).abs() < 1e-9);

        // 3. ApprovedDeltaPass when < 100.0 ns and --allow-approved-delta is set.
        let approved = evaluate_perf_radar(
            &[
                sample(85.0, 290.0),
                sample(84.0, 285.0),
                sample(86.0, 295.0),
            ],
            PerfRadarOptions {
                avx2: false,
                allow_approved_delta: true,
            },
        );
        assert_eq!(approved.verdict, PerfRadarVerdict::ApprovedDeltaPass);
        assert!(approved.verdict.is_success());
        assert!(approved.exceeded_rel_tolerance);
        assert!(approved.exceeded_abs_tolerance);
        assert!(!approved.exceeded_hard_ceiling);

        // 4. HardCeilingAnomaly: median >= 100.0 ns MUST FAIL even with --allow-approved-delta.
        for ceiling_val in [100.0, 125.0] {
            let hard = evaluate_perf_radar(
                &[
                    sample(ceiling_val, 320.0),
                    sample(ceiling_val, 320.0),
                    sample(ceiling_val, 320.0),
                ],
                PerfRadarOptions {
                    avx2: false,
                    allow_approved_delta: true,
                },
            );
            assert_eq!(hard.verdict, PerfRadarVerdict::HardCeilingAnomaly);
            assert!(!hard.verdict.is_success());
            assert!(hard.exceeded_hard_ceiling);
        }

        // 5. InvalidMeasurement on empty or NaN/negative inputs.
        assert_eq!(
            evaluate_perf_radar(&[], default_opts).verdict,
            PerfRadarVerdict::InvalidMeasurement
        );
        assert_eq!(
            evaluate_perf_radar(&[sample(f64::NAN, 250.0)], default_opts).verdict,
            PerfRadarVerdict::InvalidMeasurement
        );
        assert_eq!(
            evaluate_perf_radar(&[sample(-5.0, 250.0)], default_opts).verdict,
            PerfRadarVerdict::InvalidMeasurement
        );
    }
}
