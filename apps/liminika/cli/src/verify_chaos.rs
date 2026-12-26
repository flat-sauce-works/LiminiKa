// name: apps/liminika/cli/src/verify_chaos.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic `liminika verify --chaos` CLI argument parser and thin dispatcher delegating
//! seeded adversarial conformance checks, bounded `ddmin` shrinking, and Schema v1 failure
//! dossier rendering strictly through [`liminika_kit`] (`0 std::fs`, `0 std::env`, `0 unsafe`).

use std::io::Write;

use liminika_kit::{
    ChaosSuiteConfig, ChaosTargetSelector, DEFAULT_CHAOS_DDMIN_EVALS, DEFAULT_CHAOS_SCHEDULE_STEPS,
    MAX_CHAOS_SCHEDULE_STEPS, MAX_CHAOS_SEEDS, format_chaos_suite_json, format_chaos_suite_text,
    run_builtin_chaos_suite,
};

use crate::commands::{CliCommand, CliError};

/// Parsed options for `liminika verify --chaos`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifyChaosOptions {
    /// Selected built-in conformance target (`runtime | shadow | gateway | all`).
    pub target: ChaosTargetSelector,
    /// Initial deterministic `u64` seed (default `0`).
    pub seed: u64,
    /// Consecutive seed count to evaluate (`1..=MAX_CHAOS_SEEDS`, default `1`).
    pub seeds: u64,
    /// Operations per seed (`1..=MAX_CHAOS_SCHEDULE_STEPS`, default `16`).
    pub steps: usize,
    /// Emit canonical Schema v1 JSON report/dossier (`0` host paths, `0` secrets).
    pub json: bool,
}

/// Parses `liminika verify --chaos` arguments fail-closed (`0 std::fs`, `0 std::env`).
///
/// Rejects mixing file paths or `--pubkey`/`--simulate`/`--map` with `--chaos`, duplicate
/// options, unknown flags, or out-of-range numeric bounds with exit code `2`.
///
/// # Errors
/// Returns [`CliError::Usage`] on invalid flags, duplicates, or out-of-range parameters.
pub fn parse_verify_chaos_args(raw_args: &[String]) -> Result<CliCommand, CliError> {
    let mut saw_chaos = false;
    let mut target: Option<ChaosTargetSelector> = None;
    let mut seed: Option<u64> = None;
    let mut seeds: Option<u64> = None;
    let mut steps: Option<usize> = None;
    let mut json = false;

    let mut idx = 0usize;
    while idx < raw_args.len() {
        let arg = raw_args[idx].as_str();
        idx += 1;
        match arg {
            "--chaos" => {
                if saw_chaos {
                    return Err(CliError::Usage(
                        "duplicate `--chaos` flag on `verify`".to_string(),
                    ));
                }
                saw_chaos = true;
            }
            "--target" => {
                if target.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--target` flag on `verify --chaos`".to_string(),
                    ));
                }
                let val = raw_args.get(idx).ok_or_else(|| {
                    CliError::Usage(
                        "missing value for `--target runtime|shadow|gateway|all`".to_string(),
                    )
                })?;
                idx += 1;
                let parsed = ChaosTargetSelector::from_ascii_label(val).ok_or_else(|| {
                    CliError::Usage(format!(
                        "invalid `--target` value '{val}' \
                         (expected runtime|shadow|gateway|all)"
                    ))
                })?;
                target = Some(parsed);
            }
            "--seed" => {
                if seed.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--seed` flag on `verify --chaos`".to_string(),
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
                        "duplicate `--seeds` flag on `verify --chaos`".to_string(),
                    ));
                }
                let val = raw_args.get(idx).ok_or_else(|| {
                    CliError::Usage(format!(
                        "missing value for `--seeds <1..={MAX_CHAOS_SEEDS}>`"
                    ))
                })?;
                idx += 1;
                let parsed = val.parse::<u64>().map_err(|_| {
                    CliError::Usage(format!(
                        "invalid `--seeds` value '{val}' (expected integer 1..={MAX_CHAOS_SEEDS})"
                    ))
                })?;
                if parsed == 0 || parsed > MAX_CHAOS_SEEDS {
                    return Err(CliError::Usage(format!(
                        "`--seeds` value {parsed} out of range (expected 1..={MAX_CHAOS_SEEDS})"
                    )));
                }
                seeds = Some(parsed);
            }
            "--steps" => {
                if steps.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--steps` flag on `verify --chaos`".to_string(),
                    ));
                }
                let val = raw_args.get(idx).ok_or_else(|| {
                    CliError::Usage(format!(
                        "missing value for `--steps <1..={MAX_CHAOS_SCHEDULE_STEPS}>`"
                    ))
                })?;
                idx += 1;
                let parsed = val.parse::<usize>().map_err(|_| {
                    CliError::Usage(format!(
                        "invalid `--steps` value '{val}' \
                         (expected integer 1..={MAX_CHAOS_SCHEDULE_STEPS})"
                    ))
                })?;
                if parsed == 0 || parsed > MAX_CHAOS_SCHEDULE_STEPS {
                    return Err(CliError::Usage(format!(
                        "`--steps` value {parsed} out of range \
                         (expected 1..={MAX_CHAOS_SCHEDULE_STEPS})"
                    )));
                }
                steps = Some(parsed);
            }
            "--json" => json = true,
            "-h" | "--help" => return Ok(CliCommand::Help),
            "--pubkey" | "--simulate" | "--map" => {
                return Err(CliError::Usage(format!(
                    "`{arg}` cannot be combined with `verify --chaos`"
                )));
            }
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!(
                    "unknown flag '{s}' for `verify --chaos`"
                )));
            }
            unexpected => {
                return Err(CliError::Usage(format!(
                    "unexpected positional argument '{unexpected}' for `verify --chaos`"
                )));
            }
        }
    }

    Ok(CliCommand::VerifyChaos(VerifyChaosOptions {
        target: target.unwrap_or(ChaosTargetSelector::All),
        seed: seed.unwrap_or(0),
        seeds: seeds.unwrap_or(1),
        steps: steps.unwrap_or(DEFAULT_CHAOS_SCHEDULE_STEPS),
        json,
    }))
}

/// Executes `liminika verify --chaos` and writes deterministic JSON or text output to `out`.
///
/// # Errors
/// Returns [`CliError::ChaosDossierDetected`] (exit code `1`) if any invariant fails, or
/// [`CliError::Io`] if writing output fails.
pub fn cmd_verify_chaos<W: Write>(opts: &VerifyChaosOptions, out: &mut W) -> Result<(), CliError> {
    let report = run_builtin_chaos_suite(
        opts.target,
        ChaosSuiteConfig {
            start_seed: opts.seed,
            seed_count: opts.seeds,
            steps_per_seed: opts.steps,
            ddmin_max_evals: DEFAULT_CHAOS_DDMIN_EVALS,
        },
    );
    emit_chaos_report(&report, opts.json, out)
}

fn emit_chaos_report<W: Write>(
    report: &liminika_kit::ChaosSuiteReport,
    json: bool,
    out: &mut W,
) -> Result<(), CliError> {
    let rendered = if json {
        format_chaos_suite_json(report)
    } else {
        format_chaos_suite_text(report)
    };
    writeln!(out, "{rendered}").map_err(|e| CliError::Io(e.to_string()))?;
    if !report.passed {
        return Err(CliError::ChaosDossierDetected);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::{execute_command, format_cli_error_json, parse_cli_args};

    #[test]
    fn parse_verify_chaos_args_validates_bounds_and_rejects_conflicts() {
        let parsed = parse_cli_args([
            "verify", "--chaos", "--target", "shadow", "--seed", "77", "--seeds", "4", "--steps",
            "12", "--json",
        ])
        .expect("valid verify --chaos args");
        assert_eq!(
            parsed,
            CliCommand::VerifyChaos(VerifyChaosOptions {
                target: ChaosTargetSelector::ShadowBoard,
                seed: 77,
                seeds: 4,
                steps: 12,
                json: true,
            })
        );

        let default_parsed = parse_cli_args(["verify", "--chaos"]).expect("default chaos args");
        assert_eq!(
            default_parsed,
            CliCommand::VerifyChaos(VerifyChaosOptions {
                target: ChaosTargetSelector::All,
                seed: 0,
                seeds: 1,
                steps: DEFAULT_CHAOS_SCHEDULE_STEPS,
                json: false,
            })
        );

        for bad in [
            &["verify", "--chaos", "file.lmnkp"][..],
            &["verify", "--chaos", "--simulate"][..],
            &["verify", "--chaos", "--map"][..],
            &["verify", "--chaos", "--pubkey", "k.pub"][..],
            &["verify", "--chaos", "--chaos"][..],
            &["verify", "--chaos", "--target", "bogus"][..],
            &["verify", "--chaos", "--seeds", "0"][..],
            &["verify", "--chaos", "--seeds", "1025"][..],
            &["verify", "--chaos", "--steps", "0"][..],
            &["verify", "--chaos", "--steps", "257"][..],
            &["verify", "--chaos", "--seed", "not_a_num"][..],
            &["verify", "--chaos", "--seed", "1", "--seed", "2"][..],
            &["verify", "--chaos", "--unknown"][..],
        ] {
            let err =
                parse_cli_args(bad.iter().copied()).expect_err("must reject invalid chaos args");
            assert_eq!(err.exit_code(), 2, "expected exit 2 for {bad:?}");
        }

        // Verify execution of `verify --chaos` and `CliError::ChaosDossierDetected` exit code 1.
        let mut out = Vec::new();
        execute_command(
            &CliCommand::VerifyChaos(VerifyChaosOptions {
                target: ChaosTargetSelector::All,
                seed: 0,
                seeds: 1,
                steps: 12,
                json: true,
            }),
            &mut out,
        )
        .expect("clean verify --chaos run");
        let text = String::from_utf8(out).expect("utf8 json");
        assert!(text.contains("\"ok\": true"));
        assert!(text.contains("\"command\": \"verify_chaos\""));

        // Genuine production `CliError::ChaosDossierDetected` witness via a broken target report.
        struct FailingCliControl;
        impl liminika_kit::VerifyTargetPort for FailingCliControl {
            fn target_kind(&self) -> liminika_kit::ChaosTargetKind {
                liminika_kit::ChaosTargetKind::Custom
            }

            fn evaluate_schedule(
                &self,
                _seed: u64,
                ops: &[liminika_kit::ChaosOp],
            ) -> Result<(), liminika_kit::ChaosViolation> {
                if let Some(op) = ops.first() {
                    return Err(liminika_kit::ChaosViolation {
                        invariant: liminika_kit::InvariantCheckKind::FailClosedConfinement,
                        divergence: liminika_kit::ChaosDivergenceCell::synthetic(
                            u64::from(op.step_index),
                            0,
                            301,
                        ),
                    });
                }
                Ok(())
            }
        }
        let dossier = liminika_kit::run_chaos_for_target(
            &FailingCliControl,
            11,
            12,
            DEFAULT_CHAOS_DDMIN_EVALS,
        )
        .expect("broken CLI control emits dossier");
        let fail_report = liminika_kit::ChaosSuiteReport {
            passed: false,
            selector: ChaosTargetSelector::All,
            targets_evaluated: 1,
            start_seed: 11,
            seeds_evaluated: 1,
            steps_per_seed: 12,
            total_ops_executed: 12,
            hit_counts: liminika_kit::ChaosHitCounts::default(),
            failure_dossier: Some(dossier),
        };
        let mut fail_out = Vec::new();
        let err = emit_chaos_report(&fail_report, true, &mut fail_out)
            .expect_err("failed chaos report must return CliError::ChaosDossierDetected");
        assert!(matches!(err, CliError::ChaosDossierDetected));
        assert_eq!(err.exit_code(), 1);
        assert_eq!(err.error_code(), "chaos_dossier_detected");
        assert!(format_cli_error_json(&err).contains("\"chaos_dossier_detected\""));
        let fail_json = String::from_utf8(fail_out).expect("utf8 dossier");
        assert!(fail_json.contains("\"violated_invariant\": \"fail_closed_confinement\""));
    }
}
