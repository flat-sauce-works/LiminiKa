// name: xtask/src/gates/workflow_ci_parity.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-macOS-job 3-way step isolation, `bench-harness-unit-matrix` parity, `changes`
//! path-filter hygiene, and `miri` / `spec-validation` CI scope gates.

use std::collections::BTreeMap;

use crate::scanner::workflow_yaml::{ParsedWorkflow, gh_expr_eval};
use crate::scanner::{gh_expr_guarantees, strip_hash_comments};

use super::workflow_audit::{
    expr_excludes_windows, expr_requires_windows_only, job_declares_macos_runner,
};

fn eval_atom(expr: &str, true_atoms: &[&str]) -> Option<bool> {
    gh_expr_eval(expr, &|a| true_atoms.contains(&a))
}

fn is_macos_rust_cpp_step_trigger(norm: &str) -> bool {
    matches!(
        norm,
        "needs.changes.outputs.cpp=='true'"
            | "needs.changes.outputs.rust=='true'"
            | "github.ref=='refs/heads/main'"
            | "github.event_name=='workflow_dispatch'"
    )
}

fn is_macos_rust_only_trigger(norm: &str) -> bool {
    matches!(
        norm,
        "needs.changes.outputs.rust=='true'"
            | "github.ref=='refs/heads/main'"
            | "github.event_name=='workflow_dispatch'"
    )
}

fn is_macos_cpp_only_trigger(norm: &str) -> bool {
    matches!(
        norm,
        "needs.changes.outputs.cpp=='true'"
            | "github.ref=='refs/heads/main'"
            | "github.event_name=='workflow_dispatch'"
    )
}

fn is_bench_or_schedule_trigger(norm: &str) -> bool {
    matches!(
        norm,
        "needs.changes.outputs.bench=='true'"
            | "github.ref=='refs/heads/main'"
            | "github.event_name=='workflow_dispatch'"
            | "github.event_name=='schedule'"
    )
}

/// Verifies single-macOS-job consolidation, 3-way step isolation (`bench` / native Rust / C++
/// FFI), zero OS-independent `wasm32` in `macos-unified-check`, and Linux+Windows parity in
/// `bench-harness-unit-matrix`.
pub(super) fn audit_macos_and_bench_ci_parity(
    wf: &ParsedWorkflow,
    jobs: &BTreeMap<String, String>,
    violations: &mut Vec<String>,
) {
    const PY_UNIX_NEEDLE: &str =
        "python3 -B -m unittest discover -s tools/bench -p \"test_*.py\" -v";
    const PY_WIN_NEEDLE: &str = "python -B -m unittest discover -s tools/bench -p \"test_*.py\" -v";
    const CHG_OK: &str = "needs.changes.result=='success'";
    const CHG_SKIP: &str = "needs.changes.result=='skipped'";
    const OUT_BENCH: &str = "needs.changes.outputs.bench=='true'";
    const OUT_RUST: &str = "needs.changes.outputs.rust=='true'";
    const OUT_CPP: &str = "needs.changes.outputs.cpp=='true'";
    const EV_SCHED: &str = "github.event_name=='schedule'";

    let macos_jobs: Vec<&str> = wf
        .jobs
        .iter()
        .filter(|j| job_declares_macos_runner(j))
        .map(|j| j.id.as_str())
        .collect();
    if !macos_jobs.contains(&"macos-unified-check") {
        violations.push(
            "CI parity gate: `macos-unified-check` must remain the sole macOS runner job in \
             ci.yml (missing macOS runner declaration on `macos-unified-check`)"
                .to_string(),
        );
    }
    for &job_id in &macos_jobs {
        if job_id != "macos-unified-check" {
            violations.push(format!(
                "CI parity gate: single-macOS-job invariant violated — job `{job_id}` must not \
                 declare a macOS runner (consolidate macOS steps into `macos-unified-check`)"
            ));
        }
    }

    if let Some(py_job) = wf.jobs.iter().find(|j| j.id == "bench-harness-unit-matrix") {
        let active = strip_hash_comments(
            jobs.get("bench-harness-unit-matrix")
                .map_or("", String::as_str),
        );
        for req_os in ["ubuntu-latest", "windows-latest"] {
            if !active.contains(req_os) {
                violations.push(format!(
                    "CI parity gate: `bench-harness-unit-matrix` missing required OS `{req_os}`"
                ));
            }
        }
        let job_if = py_job.if_expr.as_deref().unwrap_or("");
        let ok = eval_atom(job_if, &[CHG_OK, OUT_BENCH]) == Some(true)
            && eval_atom(job_if, &[CHG_SKIP, EV_SCHED]) == Some(true)
            && eval_atom(job_if, &["cancelled()", CHG_OK, OUT_BENCH]) == Some(false)
            && eval_atom(job_if, &[OUT_BENCH]) == Some(false);
        if !ok {
            violations.push(
                "CI parity gate: `bench-harness-unit-matrix` job `if:` must run on bench + \
                 schedule, check `needs.changes.result`, and respect `!cancelled()`"
                    .to_string(),
            );
        }
        let has_unix = py_job.steps.iter().any(|s| {
            s.has_run
                && s.if_expr.as_deref().is_some_and(expr_excludes_windows)
                && s.run_body.contains(PY_UNIX_NEEDLE)
        });
        let has_win = py_job.steps.iter().any(|s| {
            s.has_run
                && s.if_expr.as_deref().is_some_and(expr_requires_windows_only)
                && s.shell.as_deref() == Some("pwsh")
                && s.run_body.contains(PY_WIN_NEEDLE)
                && s.run_body.contains("$ErrorActionPreference = 'Stop'")
                && s.run_body.contains("$LASTEXITCODE")
        });
        if !has_unix {
            violations.push(format!(
                "CI parity gate: `bench-harness-unit-matrix` missing Linux Python tools/bench \
                 unittest `{PY_UNIX_NEEDLE}`"
            ));
        }
        if !has_win {
            violations.push(format!(
                "CI parity gate: `bench-harness-unit-matrix` missing Windows `shell: pwsh` Python \
                 tools/bench unittest `{PY_WIN_NEEDLE}` with `$ErrorActionPreference = 'Stop'` \
                 and `$LASTEXITCODE` guard"
            ));
        }
    } else {
        violations.push(
            "CI parity gate: missing 2-OS `bench-harness-unit-matrix` job in ci.yml".to_string(),
        );
    }

    if let Some(macos_job) = wf.jobs.iter().find(|j| j.id == "macos-unified-check") {
        let job_if = macos_job.if_expr.as_deref().unwrap_or("");
        let job_ok = eval_atom(job_if, &[CHG_OK, OUT_BENCH]) == Some(true)
            && eval_atom(job_if, &[CHG_OK, OUT_RUST]) == Some(true)
            && eval_atom(job_if, &[CHG_OK, OUT_CPP]) == Some(true)
            && eval_atom(job_if, &[CHG_SKIP, EV_SCHED]) == Some(true)
            && eval_atom(job_if, &["cancelled()", CHG_OK, OUT_BENCH]) == Some(false)
            && eval_atom(job_if, &[OUT_BENCH]) == Some(false);
        if !job_ok {
            violations.push(
                "CI parity gate: `macos-unified-check` job `if:` must gate on `!cancelled()`, \
                 `needs.changes.result` (`success`/`skipped`), and `cpp || rust || bench || main \
                 || workflow_dispatch || schedule`"
                    .to_string(),
            );
        }

        let active_macos =
            strip_hash_comments(jobs.get("macos-unified-check").map_or("", String::as_str));
        if active_macos.contains("wasm32-unknown-unknown") {
            violations.push(
                "CI parity gate: `macos-unified-check` must not run OS-independent \
                 `wasm32-unknown-unknown` builds (covered by Linux `rust-check-matrix` and \
                 `weekly-stable-rust-check` to prevent macOS runner timeouts)"
                    .to_string(),
            );
        }
        for req_cmd in [
            "cargo clippy --locked --workspace --all-targets --all-features -- -D warnings",
            "cargo test --locked --workspace --doc --all-features",
            "cargo nextest run --locked --workspace --all-targets --all-features",
        ] {
            if !active_macos.contains(req_cmd) {
                violations.push(format!(
                    "CI parity gate: `macos-unified-check` missing native Rust command `{req_cmd}`"
                ));
            }
        }

        let checkout_idx = macos_job.steps.iter().position(|s| {
            s.uses
                .as_deref()
                .is_some_and(|u| u.starts_with("actions/checkout@"))
        });
        let py_idx = macos_job
            .steps
            .iter()
            .position(|s| s.has_run && s.run_body.contains(PY_UNIX_NEEDLE));
        let rust_setup_idx = macos_job.steps.iter().position(|s| {
            s.uses
                .as_deref()
                .is_some_and(|u| u.starts_with("dtolnay/rust-toolchain@"))
        });

        if let Some(pi) = py_idx {
            if checkout_idx.is_some_and(|ci| pi <= ci) {
                violations.push(
                    "CI parity gate: `macos-unified-check` Python tools/bench step must run after \
                     `Checkout repository`"
                        .to_string(),
                );
            }
            if rust_setup_idx.is_some_and(|ri| pi >= ri) {
                violations.push(
                    "CI parity gate: `macos-unified-check` Python tools/bench step must run \
                     before `Install Rust toolchain`"
                        .to_string(),
                );
            }
            let py_if = macos_job.steps[pi].if_expr.as_deref().unwrap_or("");
            let py_ok = eval_atom(py_if, &[OUT_BENCH]) == Some(true)
                && eval_atom(py_if, &[EV_SCHED]) == Some(true)
                && eval_atom(py_if, &[OUT_RUST]) == Some(false)
                && eval_atom(py_if, &[OUT_CPP]) == Some(false)
                && gh_expr_guarantees(py_if, is_bench_or_schedule_trigger);
            if !py_ok {
                violations.push(
                    "CI parity gate: `macos-unified-check` Python tools/bench step `if:` must run \
                     on bench + schedule and skip unrelated cpp/rust-only changes"
                        .to_string(),
                );
            }
        } else {
            violations.push(format!(
                "CI parity gate: `macos-unified-check` missing macOS Python tools/bench unittest \
                 `{PY_UNIX_NEEDLE}`"
            ));
        }

        if rust_setup_idx.is_none() {
            violations.push(
                "CI parity gate: `macos-unified-check` missing `dtolnay/rust-toolchain` setup step"
                    .to_string(),
            );
        }

        for (idx, step) in macos_job.steps.iter().enumerate() {
            if Some(idx) == checkout_idx || Some(idx) == py_idx {
                continue;
            }
            let step_label = step
                .name
                .as_deref()
                .map(|n| format!("`{n}`"))
                .unwrap_or_else(|| format!("#{}", idx + 1));
            let Some(step_if) = step.if_expr.as_deref() else {
                violations.push(format!(
                    "CI parity gate: `macos-unified-check` step {step_label} is missing a \
                     step-level `if:` guard excluding bench-only and schedule runs"
                ));
                continue;
            };
            let skips_bench_sched = eval_atom(step_if, &[OUT_BENCH]) == Some(false)
                && eval_atom(step_if, &[EV_SCHED]) == Some(false);
            let on_rust = eval_atom(step_if, &[OUT_RUST]) == Some(true);
            let on_cpp = eval_atom(step_if, &[OUT_CPP]) == Some(true);
            let is_shared_setup = step.uses.as_deref().is_some_and(|u| {
                u.starts_with("dtolnay/rust-toolchain@") || u.starts_with("Swatinem/rust-cache@")
            });
            let is_cpp_step = step.has_run
                && (step.run_body.contains("cmake") || step.run_body.contains("ctest"));
            let is_rust_only_step = step
                .uses
                .as_deref()
                .is_some_and(|u| u.starts_with("taiki-e/install-action@"))
                || (step.has_run
                    && (step.run_body.contains("cargo clippy")
                        || step.run_body.contains("cargo nextest")
                        || step.run_body.contains("verify --conformance")));

            if is_shared_setup {
                if !(skips_bench_sched
                    && on_rust
                    && on_cpp
                    && gh_expr_guarantees(step_if, is_macos_rust_cpp_step_trigger))
                {
                    violations.push(format!(
                        "CI parity gate: `macos-unified-check` shared setup step {step_label} \
                         `if:` must run on cpp/rust and exclude bench-only and schedule runs"
                    ));
                }
            } else if is_cpp_step {
                if !(skips_bench_sched
                    && on_cpp
                    && !on_rust
                    && gh_expr_guarantees(step_if, is_macos_cpp_only_trigger))
                {
                    violations.push(format!(
                        "CI parity gate: `macos-unified-check` C/C++ step {step_label} `if:` must \
                         isolate cpp changes (excluding rust-only, bench-only, and schedule runs)"
                    ));
                }
            } else if is_rust_only_step {
                if !(skips_bench_sched
                    && on_rust
                    && !on_cpp
                    && gh_expr_guarantees(step_if, is_macos_rust_only_trigger))
                {
                    violations.push(format!(
                        "CI parity gate: `macos-unified-check` Rust-only step {step_label} `if:` \
                         must isolate rust changes (excluding cpp-only, bench-only, and schedule)"
                    ));
                }
            } else if !(skips_bench_sched
                && (on_rust || on_cpp)
                && gh_expr_guarantees(step_if, is_macos_rust_cpp_step_trigger))
            {
                violations.push(format!(
                    "CI parity gate: `macos-unified-check` step {step_label} `if:` must exclude \
                     bench-only and schedule runs while enabling cpp/rust changes"
                ));
            }
        }
    }
}

/// Verifies `changes` path filters (`tools/bench/**`, `tools/**`, positive-only `archive/eval/`),
/// `miri` scoping, and non-duplicative `spec-validation` checks.
pub(super) fn audit_changes_miri_spec_ci_parity(
    wf: &ParsedWorkflow,
    jobs: &BTreeMap<String, String>,
    violations: &mut Vec<String>,
) {
    if let Some(changes_block) = jobs.get("changes") {
        let active = strip_hash_comments(changes_block);
        for req in [
            "'tools/bench/**'",
            "'tools/**'",
            "'archive/eval/candle_eval/**'",
        ] {
            if !active.contains(req) {
                violations.push(format!(
                    "CI parity gate: `changes` path filters missing required `{req}`"
                ));
            }
        }
        for ghost in ["'scripts/**'", "'cmake/**'"] {
            if active.contains(ghost) {
                violations.push(format!(
                    "CI parity gate: `changes` path filters contain retired/ghost filter `{ghost}`"
                ));
            }
        }
        for raw_line in active.lines() {
            let trimmed = raw_line.trim();
            if let Some(after_dash) = trimmed.strip_prefix("- ") {
                let pat = after_dash.trim();
                if pat.starts_with("'archive/eval/") && pat != "'archive/eval/candle_eval/**'" {
                    violations.push(format!(
                        "CI parity gate: `changes` path filters contain unauthorized \
                         `archive/eval/` filter `{pat}` (only `'archive/eval/candle_eval/**'` is \
                         permitted)"
                    ));
                }
            }
        }
    }

    if let Some(miri_job) = wf.jobs.iter().find(|j| j.id == "miri") {
        let m_if = miri_job.if_expr.as_deref().unwrap_or("");
        if eval_atom(m_if, &["needs.changes.outputs.miri=='true'"]) != Some(true)
            || eval_atom(m_if, &["needs.changes.outputs.rust=='true'"]) != Some(false)
        {
            violations.push(
                "CI parity gate: `miri` job `if:` must gate on `needs.changes.outputs.miri` \
                 (not unrelated `rust` changes)"
                    .to_string(),
            );
        }
    }

    if let Some(spec_job) = wf.jobs.iter().find(|j| j.id == "spec-validation") {
        let s_if = spec_job.if_expr.as_deref().unwrap_or("");
        if eval_atom(s_if, &["needs.changes.outputs.spec=='true'"]) != Some(true)
            || eval_atom(s_if, &["needs.changes.outputs.rust=='true'"]) != Some(false)
        {
            violations.push(
                "CI parity gate: `spec-validation` job `if:` must gate on \
                 `needs.changes.outputs.spec` (not unrelated `rust` changes)"
                    .to_string(),
            );
        }
        let active_spec =
            strip_hash_comments(jobs.get("spec-validation").map_or("", String::as_str));
        if !active_spec.contains("cargo build --locked -p liminika-cli --bin liminika") {
            violations.push(
                "CI parity gate: `spec-validation` missing `cargo build --locked -p liminika-cli \
                 --bin liminika`"
                    .to_string(),
            );
        }
        if active_spec.contains("cargo test --locked -p liminika-spec") {
            violations.push(
                "CI parity gate: `spec-validation` must not duplicate `cargo test --locked -p \
                 liminika-spec` (already run in `rust-check-matrix` and `macos-unified-check`)"
                    .to_string(),
            );
        }
    }
}
