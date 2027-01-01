// name: xtask/src/verify_shadow.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Standing `--release` Shadow real-machine and seeded dynamic conformance runner
//! (`cargo xtask --verify-shadow`, embedded unconditionally in default `cargo xtask --ci-local`).
//!
//! Runs zero-link subprocess `cargo` invocations so `xtask` remains strictly decoupled from all
//! System runtime crates (`0` workspace dependencies in `xtask/Cargo.toml`).

use std::path::Path;
use std::time::Instant;

use crate::ci_local::{
    StepResult, cargo_bin, print_summary, run_cargo_line, run_cmd_capture_stdout, run_step,
};
use crate::scanner::{JsonValue, parse_json};

/// Default seed count executed by standing `--release` `verify --conformance`.
pub const STANDING_CONFORMANCE_SEEDS: u64 = 32;

/// Default operation count per seed executed by standing `--release` `verify --conformance`.
pub const STANDING_CONFORMANCE_STEPS: u64 = 16;

/// Parsed hit counts extracted from a verified `liminika verify --conformance --json` payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedHitCounts {
    /// Real paired-world `Confined` interventions executed on shared boards or runtimes.
    pub shared_confined_interventions: u64,
    /// Non-empty `0x0403` `replay_level1_skeleton` verifications executed.
    pub non_empty_level1_replays: u64,
    /// Pre-body `0 B` rejections verified across auth/Host/Origin/Sec-Fetch/body caps.
    pub pre_body_zero_byte_rejects: u64,
    /// Independent `Lv.0` evaluation cross-checks executed.
    pub lv0_reference_checks: u64,
    /// Fail-closed veto, empty-scope, and unsatisfiable-mediation rejections verified.
    pub fail_closed_veto_checks: u64,
}

fn req_u64(obj: &JsonValue, key: &str) -> Result<u64, String> {
    obj.get(key)
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| format!("conformance JSON missing non-negative integer field `{key}`"))
}

/// Strictly validates RFC 8259 JSON emitted by `liminika verify --conformance --target all --json`
/// using `xtask`'s zero-dependency parser (rejecting truncated JSON, trailing content, duplicate
/// keys, wrong schema/target/counts, or any vacuous `0` hit count).
pub fn verify_conformance_json_output(
    stdout: &str,
    expected_seeds: u64,
    expected_steps: u64,
) -> Result<VerifiedHitCounts, String> {
    let root =
        parse_json(stdout.trim()).map_err(|e| format!("invalid conformance JSON output: {e}"))?;
    if root.as_object().is_none() {
        return Err("conformance JSON root must be a JSON object".to_string());
    }

    let schema_ver = req_u64(&root, "schema_version")?;
    if schema_ver != 1 {
        return Err(format!(
            "conformance JSON unexpected `schema_version`: {schema_ver} (expected 1)"
        ));
    }
    if root.get("ok").and_then(JsonValue::as_bool) != Some(true) {
        return Err("conformance JSON did not report top-level `\"ok\": true`".to_string());
    }
    if root.get("command").and_then(JsonValue::as_str) != Some("verify_conformance") {
        return Err(
            "conformance JSON did not report `\"command\": \"verify_conformance\"`".to_string(),
        );
    }
    if root.get("target").and_then(JsonValue::as_str) != Some("all") {
        return Err("conformance JSON did not report `\"target\": \"all\"`".to_string());
    }

    let targets = req_u64(&root, "targets_evaluated")?;
    if targets != 4 {
        return Err(format!(
            "conformance JSON unexpected `targets_evaluated`: {targets} (expected 4)"
        ));
    }
    let seeds = req_u64(&root, "seeds_evaluated")?;
    if seeds != expected_seeds {
        return Err(format!(
            "conformance JSON unexpected `seeds_evaluated`: {seeds} (expected {expected_seeds})"
        ));
    }
    let steps = req_u64(&root, "steps_per_seed")?;
    if steps != expected_steps {
        return Err(format!(
            "conformance JSON unexpected `steps_per_seed`: {steps} (expected {expected_steps})"
        ));
    }
    let expected_ops = targets
        .saturating_mul(expected_seeds)
        .saturating_mul(expected_steps);
    let total_ops = req_u64(&root, "total_ops_executed")?;
    if total_ops != expected_ops {
        return Err(format!(
            "conformance JSON unexpected `total_ops_executed`: {total_ops} (expected {expected_ops})"
        ));
    }

    let hits_obj = root
        .get("hit_counts")
        .filter(|v| v.as_object().is_some())
        .ok_or_else(|| "conformance JSON missing `hit_counts` object".to_string())?;
    let hits = VerifiedHitCounts {
        shared_confined_interventions: req_u64(hits_obj, "shared_confined_interventions")?,
        non_empty_level1_replays: req_u64(hits_obj, "non_empty_level1_replays")?,
        pre_body_zero_byte_rejects: req_u64(hits_obj, "pre_body_zero_byte_rejects")?,
        lv0_reference_checks: req_u64(hits_obj, "lv0_reference_checks")?,
        fail_closed_veto_checks: req_u64(hits_obj, "fail_closed_veto_checks")?,
    };
    for (name, count) in [
        (
            "shared_confined_interventions",
            hits.shared_confined_interventions,
        ),
        ("non_empty_level1_replays", hits.non_empty_level1_replays),
        (
            "pre_body_zero_byte_rejects",
            hits.pre_body_zero_byte_rejects,
        ),
        ("lv0_reference_checks", hits.lv0_reference_checks),
        ("fail_closed_veto_checks", hits.fail_closed_veto_checks),
    ] {
        if count == 0 {
            return Err(format!(
                "conformance JSON vacuous hit count: `hit_counts.{name}` == 0"
            ));
        }
    }
    Ok(hits)
}

/// Appends and executes all 6 standing `--release` Shadow real-machine and conformance steps.
pub(crate) fn run_verify_shadow_steps(root: &Path, results: &mut Vec<StepResult>) {
    run_step(
        results,
        "shadow --release [1/6]: liminika-shadow --tests",
        || {
            run_cargo_line(
                root,
                "test --locked --release -p liminika-shadow --tests",
                &[],
            )
        },
    );

    run_step(
        results,
        "shadow --release [2/6]: platform-fs & platform-net --lib",
        || {
            run_cargo_line(
                root,
                "test --locked --release -p liminika-platform-fs --lib",
                &[],
            )?;
            run_cargo_line(
                root,
                "test --locked --release -p liminika-platform-net --lib",
                &[],
            )
        },
    );

    run_step(
        results,
        "shadow --release [3/6]: llm json_event & llama TCP/wire/fault",
        || {
            run_cargo_line(
                root,
                "test --locked --release -p liminika-llm --lib json_event",
                &[],
            )?;
            run_cargo_line(
                root,
                "test --locked --release -p liminika-llama \
                 --test fault_injection_and_confinement \
                 --test loopback_socket \
                 --test wire_replay \
                 --test stream_arbiter_stress",
                &[],
            )
        },
    );

    run_step(
        results,
        "shadow --release [4/6]: kit conformance + gateway + llama + retained + env E2E",
        || {
            run_cargo_line(
                root,
                "test --locked --release -p liminika-kit --all-features \
                 --test verify_conformance_controls \
                 --test gateway_contract_and_tcp_e2e \
                 --test shadow_composite_gateway_e2e \
                 --test shadow_llama_composite_e2e \
                 --test shadow_llama_retained_e2e \
                 --test app_sandbox_runtime_e2e \
                 --test retained_long_horizon_stress \
                 --test integrity_verify_conformance \
                 --test environment_e2e",
                &[],
            )
        },
    );

    run_step(
        results,
        "shadow --release [5/6]: cli serve_e2e, env_resilience_e2e & env_cmd_e2e",
        || {
            run_cargo_line(
                root,
                "test --locked --release -p liminika-cli \
                 --test serve_e2e --test env_resilience_e2e --test env_cmd_e2e",
                &[],
            )
        },
    );

    run_step(
        results,
        "shadow --release [6/6]: verify --conformance (32 seeds x 16)",
        || {
            let cargo = cargo_bin();
            let seeds_str = STANDING_CONFORMANCE_SEEDS.to_string();
            let steps_str = STANDING_CONFORMANCE_STEPS.to_string();
            let stdout = run_cmd_capture_stdout(
                &cargo,
                &[
                    "run",
                    "--locked",
                    "--release",
                    "-p",
                    "liminika-cli",
                    "--",
                    "verify",
                    "--conformance",
                    "--target",
                    "all",
                    "--seeds",
                    seeds_str.as_str(),
                    "--steps",
                    steps_str.as_str(),
                    "--json",
                ],
                root,
                &[],
                false,
            )?;
            let hits = verify_conformance_json_output(
                &stdout,
                STANDING_CONFORMANCE_SEEDS,
                STANDING_CONFORMANCE_STEPS,
            )?;
            println!(
                "[verify-shadow] verified hits: confined={}, replays={}, prebody={}, lv0={}, veto={}",
                hits.shared_confined_interventions,
                hits.non_empty_level1_replays,
                hits.pre_body_zero_byte_rejects,
                hits.lv0_reference_checks,
                hits.fail_closed_veto_checks,
            );
            Ok(())
        },
    );
}

/// Standalone entry point for `cargo xtask --verify-shadow`.
pub fn run_verify_shadow(root: &Path) -> Result<(), String> {
    let t_start = Instant::now();
    let mut results = Vec::new();
    run_verify_shadow_steps(root, &mut results);
    print_summary(&results, t_start.elapsed().as_secs_f64())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_valid_json() -> &'static str {
        concat!(
            "{\n",
            "  \"schema_version\": 1,\n",
            "  \"ok\": true,\n",
            "  \"command\": \"verify_conformance\",\n",
            "  \"target\": \"all\",\n",
            "  \"targets_evaluated\": 4,\n",
            "  \"start_seed\": 0,\n",
            "  \"seeds_evaluated\": 32,\n",
            "  \"steps_per_seed\": 16,\n",
            "  \"total_ops_executed\": 2048,\n",
            "  \"hit_counts\": {\n",
            "    \"shared_confined_interventions\": 96,\n",
            "    \"non_empty_level1_replays\": 96,\n",
            "    \"pre_body_zero_byte_rejects\": 192,\n",
            "    \"lv0_reference_checks\": 32,\n",
            "    \"fail_closed_veto_checks\": 128\n",
            "  }\n",
            "}\n",
        )
    }

    #[test]
    fn strict_conformance_json_validator_accepts_valid_and_rejects_all_tampered_forms() {
        let hits = verify_conformance_json_output(sample_valid_json(), 32, 16)
            .expect("valid conformance JSON must pass");
        assert_eq!(hits.shared_confined_interventions, 96);
        assert_eq!(hits.lv0_reference_checks, 32);

        let truncated = &sample_valid_json()[..sample_valid_json().len() - 4];
        assert!(verify_conformance_json_output(truncated, 32, 16).is_err());

        let trailing = format!("{} garbage", sample_valid_json());
        assert!(verify_conformance_json_output(&trailing, 32, 16).is_err());

        let dup_ok =
            sample_valid_json().replacen("\"ok\": true,", "\"ok\": false,\n  \"ok\": true,", 1);
        assert!(verify_conformance_json_output(&dup_ok, 32, 16).is_err());

        let nested_ok_spoof = sample_valid_json().replacen(
            "\"ok\": true,",
            "\"ok\": false,\n  \"nested\": { \"ok\": true },",
            1,
        );
        assert!(verify_conformance_json_output(&nested_ok_spoof, 32, 16).is_err());

        let wrong_schema =
            sample_valid_json().replace("\"schema_version\": 1", "\"schema_version\": 2");
        assert!(verify_conformance_json_output(&wrong_schema, 32, 16).is_err());

        let wrong_ops = sample_valid_json()
            .replace("\"total_ops_executed\": 2048", "\"total_ops_executed\": 0");
        assert!(verify_conformance_json_output(&wrong_ops, 32, 16).is_err());

        let zero_lv0 = sample_valid_json().replace(
            "\"lv0_reference_checks\": 32",
            "\"lv0_reference_checks\": 0",
        );
        assert!(verify_conformance_json_output(&zero_lv0, 32, 16).is_err());

        let zero_prebody = sample_valid_json().replace(
            "\"pre_body_zero_byte_rejects\": 192",
            "\"pre_body_zero_byte_rejects\": 0",
        );
        assert!(verify_conformance_json_output(&zero_prebody, 32, 16).is_err());
    }
}
