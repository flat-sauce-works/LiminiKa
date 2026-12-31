// name: xtask/src/gates/workflow_ci_parity.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-macOS-job 2-way step isolation, unified 3-OS Rust `liminika-bench` trigger parity,
//! `changes` path-filter hygiene, and `miri` / `spec-validation` CI scope gates.

use std::collections::BTreeMap;

use crate::scanner::workflow_yaml::{ParsedWorkflow, gh_expr_eval};
use crate::scanner::{gh_expr_guarantees, strip_hash_comments};

use super::workflow_audit::job_declares_macos_runner;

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

/// Extracts path patterns under a specific `dorny/paths-filter` section (e.g., `rust:`) inside
/// the `changes` job block.
fn extract_changes_filter_patterns(changes_active: &str, filter_name: &str) -> Vec<String> {
    let header = format!("{filter_name}:");
    let mut in_section = false;
    let mut section_indent = 0usize;
    let mut patterns = Vec::new();
    for raw_line in changes_active.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let indent = raw_line.bytes().take_while(|&b| b == b' ').count();
        if !in_section {
            if trimmed == header {
                in_section = true;
                section_indent = indent;
            }
            continue;
        }
        if indent <= section_indent {
            break;
        }
        if let Some(after_dash) = trimmed.strip_prefix("- ") {
            patterns.push(after_dash.trim().to_string());
        }
    }
    patterns
}

/// Verifies single-macOS-job consolidation, 2-way step isolation (native Rust + `liminika-bench`
/// vs C/C++ FFI), zero OS-independent `wasm32` in `macos-unified-check`, and complete retirement
/// of legacy Python `tools/bench` CI jobs/steps.
pub(super) fn audit_macos_and_rust_bench_ci_parity(
    wf: &ParsedWorkflow,
    jobs: &BTreeMap<String, String>,
    violations: &mut Vec<String>,
) {
    const OUT_RUST: &str = "needs.changes.outputs.rust=='true'";
    const OUT_CPP: &str = "needs.changes.outputs.cpp=='true'";
    const EV_SCHED: &str = "github.event_name=='schedule'";
    const EV_PUSH: &str = "github.event_name=='push'";
    const REF_MAIN: &str = "github.ref=='refs/heads/main'";
    const EV_DISPATCH: &str = "github.event_name=='workflow_dispatch'";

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

    for job in &wf.jobs {
        for step in &job.steps {
            if step.has_run
                && step.run_body.contains("unittest discover")
                && step.run_body.contains("tools/bench")
            {
                violations.push(format!(
                    "CI parity gate: job `{}` still invokes retired Python `tools/bench` unittest",
                    job.id
                ));
            }
        }
    }

    if let Some(macos_job) = wf.jobs.iter().find(|j| j.id == "macos-unified-check") {
        let job_if = macos_job.if_expr.as_deref().unwrap_or("");
        let job_ok = eval_atom(job_if, &[OUT_RUST]) == Some(true)
            && eval_atom(job_if, &[OUT_CPP]) == Some(true)
            && eval_atom(job_if, &[EV_PUSH, REF_MAIN]) == Some(true)
            && eval_atom(job_if, &[EV_DISPATCH]) == Some(true)
            && eval_atom(job_if, &[EV_SCHED]) == Some(false)
            && eval_atom(job_if, &[EV_SCHED, REF_MAIN]) == Some(false)
            && gh_expr_guarantees(job_if, is_macos_rust_cpp_step_trigger);
        if !job_ok {
            violations.push(
                "CI parity gate: `macos-unified-check` job `if:` must gate strictly on \
                 `cpp || rust || main || workflow_dispatch` (excluding `schedule`)"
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
            "cargo test --locked --release -p liminika-bench",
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
        let rust_setup_idx = macos_job.steps.iter().position(|s| {
            s.uses
                .as_deref()
                .is_some_and(|u| u.starts_with("dtolnay/rust-toolchain@"))
        });
        if rust_setup_idx.is_none() {
            violations.push(
                "CI parity gate: `macos-unified-check` missing `dtolnay/rust-toolchain` setup step"
                    .to_string(),
            );
        }

        for (idx, step) in macos_job.steps.iter().enumerate() {
            if Some(idx) == checkout_idx {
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
                     step-level `if:` guard for 2-way rust/cpp isolation"
                ));
                continue;
            };
            let skips_sched = eval_atom(step_if, &[EV_SCHED]) == Some(false)
                && eval_atom(step_if, &[EV_SCHED, REF_MAIN]) == Some(false);
            let on_main_and_dispatch = eval_atom(step_if, &[EV_PUSH, REF_MAIN]) == Some(true)
                && eval_atom(step_if, &[EV_DISPATCH]) == Some(true);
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
                if !(skips_sched
                    && on_main_and_dispatch
                    && on_rust
                    && on_cpp
                    && gh_expr_guarantees(step_if, is_macos_rust_cpp_step_trigger))
                {
                    violations.push(format!(
                        "CI parity gate: `macos-unified-check` shared setup step {step_label} \
                         `if:` must run on cpp/rust/main/dispatch and exclude schedule runs"
                    ));
                }
            } else if is_cpp_step {
                if !(skips_sched
                    && on_main_and_dispatch
                    && on_cpp
                    && !on_rust
                    && gh_expr_guarantees(step_if, is_macos_cpp_only_trigger))
                {
                    violations.push(format!(
                        "CI parity gate: `macos-unified-check` C/C++ step {step_label} `if:` must \
                         isolate cpp changes (excluding rust-only and schedule runs)"
                    ));
                }
            } else if is_rust_only_step {
                if !(skips_sched
                    && on_main_and_dispatch
                    && on_rust
                    && !on_cpp
                    && gh_expr_guarantees(step_if, is_macos_rust_only_trigger))
                {
                    violations.push(format!(
                        "CI parity gate: `macos-unified-check` Rust-only step {step_label} `if:` \
                         must isolate rust changes (excluding cpp-only and schedule)"
                    ));
                }
            } else if !(skips_sched
                && on_main_and_dispatch
                && (on_rust || on_cpp)
                && gh_expr_guarantees(step_if, is_macos_rust_cpp_step_trigger))
            {
                violations.push(format!(
                    "CI parity gate: `macos-unified-check` step {step_label} `if:` must exclude \
                     schedule runs while enabling cpp/rust changes"
                ));
            }
        }
    }
}

/// Verifies `changes` path filters (`tools/bench/**` wired directly into `rust:`, `tools/**` in
/// `hygiene:`, positive-only `archive/eval/`, zero retired `bench:`/`scripts/**`/`cmake/**`
/// ghost filters), 3-OS Rust trigger parity (`rust-check-matrix`, `macos-unified-check`,
/// `msrv-check`), `miri` scoping, and non-duplicative `spec-validation` checks.
pub(super) fn audit_changes_miri_spec_ci_parity(
    wf: &ParsedWorkflow,
    jobs: &BTreeMap<String, String>,
    violations: &mut Vec<String>,
) {
    let Some(changes_block) = jobs.get("changes") else {
        violations.push("CI parity gate: missing required `changes` path-filter job".to_string());
        return;
    };
    {
        let active = strip_hash_comments(changes_block);
        let rust_patterns = extract_changes_filter_patterns(&active, "rust");
        if !rust_patterns.iter().any(|p| p == "'tools/bench/**'") {
            violations.push(
                "CI parity gate: `changes` `rust:` path filter missing `'tools/bench/**'` \
                 (required so standalone `liminika-bench` changes fire 3-OS Rust CI)"
                    .to_string(),
            );
        }
        let cpp_patterns = extract_changes_filter_patterns(&active, "cpp");
        if !cpp_patterns.iter().any(|p| p == "'.cargo/**'") {
            violations.push(
                "CI parity gate: `changes` `cpp:` path filter missing `'.cargo/**'`".to_string(),
            );
        }
        let hygiene_patterns = extract_changes_filter_patterns(&active, "hygiene");
        if !hygiene_patterns.iter().any(|p| p == "'tools/**'") {
            violations.push(
                "CI parity gate: `changes` `hygiene:` path filter missing `'tools/**'`".to_string(),
            );
        }
        let eval_patterns = extract_changes_filter_patterns(&active, "eval");
        if !eval_patterns
            .iter()
            .any(|p| p == "'archive/eval/candle_eval/**'")
        {
            violations.push(
                "CI parity gate: `changes` `eval:` path filter missing \
                 `'archive/eval/candle_eval/**'`"
                    .to_string(),
            );
        }
        if !extract_changes_filter_patterns(&active, "bench").is_empty()
            || active.contains("steps.filter.outputs.bench")
        {
            violations.push(
                "CI parity gate: `changes` contains retired standalone `bench:` filter/output \
                 (fold `'tools/bench/**'` directly into `rust:`)"
                    .to_string(),
            );
        }
        for raw_line in active.lines() {
            let trimmed = raw_line.trim();
            if let Some(after_dash) = trimmed.strip_prefix("- ") {
                let pat = after_dash.trim();
                let unquoted = pat.trim_matches(['\'', '"']);
                if matches!(unquoted, "scripts/**" | "cmake/**") {
                    violations.push(format!(
                        "CI parity gate: `changes` path filters contain retired/ghost filter \
                         `{pat}`"
                    ));
                }
                if unquoted.starts_with("archive/eval/")
                    && unquoted != "archive/eval/candle_eval/**"
                {
                    violations.push(format!(
                        "CI parity gate: `changes` path filters contain unauthorized \
                         `archive/eval/` filter `{pat}` (only `'archive/eval/candle_eval/**'` is \
                         permitted)"
                    ));
                }
            }
        }
    }

    // Verify 3-OS Rust + MSRV jobs exist and all fire when `rust == 'true'` (`tools/bench/**`).
    for job_id in ["rust-check-matrix", "macos-unified-check", "msrv-check"] {
        let Some(job) = wf.jobs.iter().find(|j| j.id == job_id) else {
            violations.push(format!("CI parity gate: missing required job `{job_id}`"));
            continue;
        };
        let expr = job.if_expr.as_deref().unwrap_or("");
        if eval_atom(expr, &["needs.changes.outputs.rust=='true'"]) != Some(true) {
            violations.push(format!(
                "CI parity gate: `{job_id}` job `if:` must fire when \
                 `needs.changes.outputs.rust == 'true'`"
            ));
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

    let Some(spec_job) = wf.jobs.iter().find(|j| j.id == "spec-validation") else {
        violations.push("CI parity gate: missing required job `spec-validation`".to_string());
        return;
    };
    {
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
