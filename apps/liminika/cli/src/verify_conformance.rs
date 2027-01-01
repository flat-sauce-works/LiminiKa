// name: apps/liminika/cli/src/verify_conformance.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic `liminika verify --conformance` CLI argument parser and thin dispatcher
//! delegating seeded adversarial conformance checks, bounded `ddmin` shrinking, and Schema v1
//! failure report rendering strictly through [`liminika_kit`] (`0 std::fs`, `0 std::env`,
//! `0 unsafe`).

use std::io::Write;

use liminika_kit::{
    DEFAULT_CONFORMANCE_DDMIN_EVALS, DEFAULT_PROBE_SCHEDULE_STEPS, MAX_CONFORMANCE_SEEDS,
    MAX_PROBE_SCHEDULE_STEPS, VerifySuiteConfig, VerifyTargetSelector,
    format_conformance_suite_json, format_conformance_suite_text, run_builtin_conformance_suite,
};

use crate::commands::{CliCommand, CliError};

/// Parsed options for `liminika verify --conformance`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifyConformanceOptions {
    /// Selected built-in conformance target (`runtime | shadow | gateway | integrity | all`).
    pub target: VerifyTargetSelector,
    /// Initial deterministic `u64` seed (default `0`).
    pub seed: u64,
    /// Consecutive seed count to evaluate (`1..=MAX_CONFORMANCE_SEEDS`, default `1`).
    pub seeds: u64,
    /// Operations per seed (`1..=MAX_PROBE_SCHEDULE_STEPS`, default `16`).
    pub steps: usize,
    /// Emit canonical Schema v1 JSON report (`0` host paths, `0` secrets).
    pub json: bool,
}

/// Parses `liminika verify --conformance` arguments fail-closed (`0 std::fs`, `0 std::env`).
///
/// Rejects mixing file paths or `--pubkey`/`--simulate`/`--map` with `--conformance`, duplicate
/// options, unknown flags, or out-of-range numeric bounds with exit code `2`.
///
/// # Errors
/// Returns [`CliError::Usage`] on invalid flags, duplicates, or out-of-range parameters.
pub fn parse_verify_conformance_args(raw_args: &[String]) -> Result<CliCommand, CliError> {
    let mut saw_conformance = false;
    let mut target: Option<VerifyTargetSelector> = None;
    let mut seed: Option<u64> = None;
    let mut seeds: Option<u64> = None;
    let mut steps: Option<usize> = None;
    let mut json = false;

    let mut idx = 0usize;
    while idx < raw_args.len() {
        let arg = raw_args[idx].as_str();
        idx += 1;
        match arg {
            "--conformance" => {
                if saw_conformance {
                    return Err(CliError::Usage(
                        "duplicate `--conformance` flag on `verify`".to_string(),
                    ));
                }
                saw_conformance = true;
            }
            "--target" => {
                if target.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--target` flag on `verify --conformance`".to_string(),
                    ));
                }
                let val = raw_args.get(idx).ok_or_else(|| {
                    CliError::Usage(
                        "missing value for `--target runtime|shadow|gateway|integrity|all`"
                            .to_string(),
                    )
                })?;
                idx += 1;
                let parsed = VerifyTargetSelector::from_ascii_label(val).ok_or_else(|| {
                    CliError::Usage(format!(
                        "invalid `--target` value '{val}' \
                         (expected runtime|shadow|gateway|integrity|all)"
                    ))
                })?;
                target = Some(parsed);
            }
            "--seed" => {
                if seed.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--seed` flag on `verify --conformance`".to_string(),
                    ));
                }
                let val = raw_args.get(idx).ok_or_else(|| {
                    CliError::Usage("missing value for `--seed <u64>`".to_string())
                })?;
                idx += 1;
                let parsed = val.parse::<u64>().map_err(|_| {
                    CliError::Usage(format!(
                        "invalid `--seed` value '{val}' (expected unsigned 64-bit integer)"
                    ))
                })?;
                seed = Some(parsed);
            }
            "--seeds" => {
                if seeds.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--seeds` flag on `verify --conformance`".to_string(),
                    ));
                }
                let val = raw_args.get(idx).ok_or_else(|| {
                    CliError::Usage(format!(
                        "missing value for `--seeds <1..={MAX_CONFORMANCE_SEEDS}>`"
                    ))
                })?;
                idx += 1;
                let parsed = val.parse::<u64>().map_err(|_| {
                    CliError::Usage(format!(
                        "invalid `--seeds` value '{val}' \
                         (expected integer 1..={MAX_CONFORMANCE_SEEDS})"
                    ))
                })?;
                if parsed == 0 || parsed > MAX_CONFORMANCE_SEEDS {
                    return Err(CliError::Usage(format!(
                        "`--seeds` value {parsed} out of range \
                         (expected 1..={MAX_CONFORMANCE_SEEDS})"
                    )));
                }
                seeds = Some(parsed);
            }
            "--steps" => {
                if steps.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--steps` flag on `verify --conformance`".to_string(),
                    ));
                }
                let val = raw_args.get(idx).ok_or_else(|| {
                    CliError::Usage(format!(
                        "missing value for `--steps <1..={MAX_PROBE_SCHEDULE_STEPS}>`"
                    ))
                })?;
                idx += 1;
                let parsed = val.parse::<usize>().map_err(|_| {
                    CliError::Usage(format!(
                        "invalid `--steps` value '{val}' \
                         (expected integer 1..={MAX_PROBE_SCHEDULE_STEPS})"
                    ))
                })?;
                if parsed == 0 || parsed > MAX_PROBE_SCHEDULE_STEPS {
                    return Err(CliError::Usage(format!(
                        "`--steps` value {parsed} out of range \
                         (expected 1..={MAX_PROBE_SCHEDULE_STEPS})"
                    )));
                }
                steps = Some(parsed);
            }
            "--json" => {
                if json {
                    return Err(CliError::Usage(
                        "duplicate `--json` flag on `verify --conformance`".to_string(),
                    ));
                }
                json = true;
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            "--pubkey" | "--simulate" | "--map" => {
                return Err(CliError::Usage(format!(
                    "`{arg}` cannot be combined with `verify --conformance`"
                )));
            }
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!(
                    "unknown flag '{s}' for `verify --conformance`"
                )));
            }
            unexpected => {
                return Err(CliError::Usage(format!(
                    "unexpected positional argument '{unexpected}' for `verify --conformance`"
                )));
            }
        }
    }

    Ok(CliCommand::VerifyConformance(VerifyConformanceOptions {
        target: target.unwrap_or(VerifyTargetSelector::All),
        seed: seed.unwrap_or(0),
        seeds: seeds.unwrap_or(1),
        steps: steps.unwrap_or(DEFAULT_PROBE_SCHEDULE_STEPS),
        json,
    }))
}

/// Executes `liminika verify --conformance` and writes deterministic JSON or text output to `out`.
///
/// # Errors
/// Returns [`CliError::ConformanceViolationDetected`] (exit code `1`) if any invariant fails, or
/// [`CliError::Io`] if writing output fails.
pub fn cmd_verify_conformance<W: Write>(
    opts: &VerifyConformanceOptions,
    out: &mut W,
) -> Result<(), CliError> {
    let report = run_builtin_conformance_suite(
        opts.target,
        VerifySuiteConfig {
            start_seed: opts.seed,
            seed_count: opts.seeds,
            steps_per_seed: opts.steps,
            ddmin_max_evals: DEFAULT_CONFORMANCE_DDMIN_EVALS,
        },
    );
    emit_conformance_report(&report, opts.json, out)
}

fn emit_conformance_report<W: Write>(
    report: &liminika_kit::VerifySuiteReport,
    json: bool,
    out: &mut W,
) -> Result<(), CliError> {
    let rendered = if json {
        format_conformance_suite_json(report)
    } else {
        format_conformance_suite_text(report)
    };
    writeln!(out, "{rendered}").map_err(|e| CliError::Io(e.to_string()))?;
    if !report.passed {
        return Err(CliError::ConformanceViolationDetected);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::{execute_command, format_cli_error_json, parse_cli_args};

    #[test]
    fn parse_verify_conformance_args_validates_bounds_and_rejects_conflicts() {
        let parsed = parse_cli_args([
            "verify",
            "--conformance",
            "--target",
            "shadow",
            "--seed",
            "77",
            "--seeds",
            "4",
            "--steps",
            "12",
            "--json",
        ])
        .expect("valid verify --conformance args");
        assert_eq!(
            parsed,
            CliCommand::VerifyConformance(VerifyConformanceOptions {
                target: VerifyTargetSelector::ShadowBoard,
                seed: 77,
                seeds: 4,
                steps: 12,
                json: true,
            })
        );

        let default_parsed =
            parse_cli_args(["verify", "--conformance"]).expect("default conformance args");
        assert_eq!(
            default_parsed,
            CliCommand::VerifyConformance(VerifyConformanceOptions {
                target: VerifyTargetSelector::All,
                seed: 0,
                seeds: 1,
                steps: DEFAULT_PROBE_SCHEDULE_STEPS,
                json: false,
            })
        );

        let integrity_parsed = parse_cli_args([
            "verify",
            "--conformance",
            "--target",
            "integrity",
            "--seed",
            "3",
            "--steps",
            "8",
            "--json",
        ])
        .expect("integrity target args");
        assert_eq!(
            integrity_parsed,
            CliCommand::VerifyConformance(VerifyConformanceOptions {
                target: VerifyTargetSelector::Integrity,
                seed: 3,
                seeds: 1,
                steps: 8,
                json: true,
            })
        );
        let mut int_out = Vec::new();
        execute_command(&integrity_parsed, &mut int_out).expect("integrity target run");
        let int_json = String::from_utf8(int_out).expect("utf8 integrity json");
        assert!(int_json.contains("\"ok\": true"));
        assert!(int_json.contains("\"target\": \"integrity\""));
        assert!(int_json.contains("\"targets_evaluated\": 1"));

        for bad in [
            &["verify", "--conformance", "file.lmnkp"][..],
            &["verify", "--conformance", "--simulate"][..],
            &["verify", "--conformance", "--map"][..],
            &["verify", "--conformance", "--pubkey", "k.pub"][..],
            &["verify", "--conformance", "--conformance"][..],
            &["verify", "--conformance", "--target", "bogus"][..],
            &["verify", "--conformance", "--seeds", "0"][..],
            &["verify", "--conformance", "--seeds", "1025"][..],
            &["verify", "--conformance", "--steps", "0"][..],
            &["verify", "--conformance", "--steps", "257"][..],
            &["verify", "--conformance", "--seed", "not_a_num"][..],
            &["verify", "--conformance", "--seed", "1", "--seed", "2"][..],
            &["verify", "--conformance", "--unknown"][..],
        ] {
            let err = parse_cli_args(bad.iter().copied())
                .expect_err("must reject invalid conformance args");
            assert_eq!(err.exit_code(), 2, "expected exit 2 for {bad:?}");
        }

        // Verify execution of `verify --conformance` and exit code 1 on failure.
        let mut out = Vec::new();
        execute_command(
            &CliCommand::VerifyConformance(VerifyConformanceOptions {
                target: VerifyTargetSelector::All,
                seed: 0,
                seeds: 1,
                steps: 12,
                json: true,
            }),
            &mut out,
        )
        .expect("clean verify --conformance run");
        let text = String::from_utf8(out).expect("utf8 json");
        assert!(text.contains("\"ok\": true"));
        assert!(text.contains("\"command\": \"verify_conformance\""));

        // Genuine production `CliError::ConformanceViolationDetected` witness via a broken target.
        struct FailingCliControl;
        impl liminika_kit::VerifyTargetPort for FailingCliControl {
            fn target_kind(&self) -> liminika_kit::VerifyTargetKind {
                liminika_kit::VerifyTargetKind::Custom
            }

            fn evaluate_schedule(
                &self,
                _seed: u64,
                ops: &[liminika_kit::ProbeOp],
            ) -> Result<(), liminika_kit::VerifyViolation> {
                if let Some(op) = ops.first() {
                    return Err(liminika_kit::VerifyViolation {
                        invariant: liminika_kit::InvariantCheckKind::FailClosedConfinement,
                        divergence: liminika_kit::VerifyDivergenceCell::synthetic(
                            u64::from(op.step_index),
                            0,
                            301,
                        ),
                    });
                }
                Ok(())
            }
        }
        let failure = liminika_kit::run_conformance_for_target(
            &FailingCliControl,
            11,
            12,
            DEFAULT_CONFORMANCE_DDMIN_EVALS,
        )
        .expect("broken CLI control emits failure report");
        let fail_report = liminika_kit::VerifySuiteReport {
            passed: false,
            selector: VerifyTargetSelector::All,
            targets_evaluated: 1,
            start_seed: 11,
            seeds_evaluated: 1,
            steps_per_seed: 12,
            total_ops_executed: 12,
            hit_counts: liminika_kit::VerifyHitCounts::default(),
            failure_report: Some(failure),
        };
        let mut fail_out = Vec::new();
        let err = emit_conformance_report(&fail_report, true, &mut fail_out)
            .expect_err("failed conformance report must return ConformanceViolationDetected");
        assert!(matches!(err, CliError::ConformanceViolationDetected));
        assert_eq!(err.exit_code(), 1);
        assert_eq!(err.error_code(), "conformance_violation_detected");
        assert!(format_cli_error_json(&err).contains("\"conformance_violation_detected\""));
        let fail_json = String::from_utf8(fail_out).expect("utf8 failure report");
        assert!(fail_json.contains("\"violated_invariant\": \"fail_closed_confinement\""));
    }
}
