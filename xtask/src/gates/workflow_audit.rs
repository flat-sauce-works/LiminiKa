// name: xtask/src/gates/workflow_audit.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! GitHub Actions workflow security, YAML syntax trap, step hygiene (Windows `shell: pwsh`/`cmd`
//! enforcement & schedule-only label guards), and CI matrix / 4-way `--release` Shadow parity
//! gates driven strictly by [`crate::envelope`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::envelope::{
    CI_WORKFLOW_REL_PATH, SUB_MANIFESTS, SubManifestKind, SubManifestSpec, WORKSPACE_CRATES,
};
use crate::scanner::workflow_yaml::{ParsedWorkflow, ParsedWorkflowJob, gh_expr_eval};
use crate::scanner::{
    RepoTree, gh_expr_guarantees, is_yaml_block_scalar_header, parse_ci_job_blocks,
    parse_workflow_yaml, split_yaml_mapping_entry, strip_hash_comments, strip_yaml_inline_comment,
};

fn push_fmt_diff(
    actual: &BTreeSet<String>,
    expected: &BTreeSet<String>,
    violations: &mut Vec<String>,
    extra_prefix: &str,
    extra_suffix: &str,
    missing_prefix: &str,
    missing_suffix: &str,
) {
    for extra in actual.difference(expected) {
        violations.push(format!("{extra_prefix}`{extra}`{extra_suffix}"));
    }
    for missing in expected.difference(actual) {
        violations.push(format!("{missing_prefix}`{missing}`{missing_suffix}"));
    }
}

/// Verifies `.github/workflows/ci.yml` executes `cargo test`, `cargo clippy`, and `cargo deny`
/// for every registered `SubManifestKind::IsolatedWorkspace` (ignoring commented-out YAML lines).
pub fn audit_ci_yaml_isolated_workspaces(
    ci_yaml: &str,
    sub_manifests: &[SubManifestSpec],
) -> Vec<String> {
    let active = strip_hash_comments(ci_yaml);
    let mut violations = Vec::new();
    for spec in sub_manifests {
        if spec.kind != SubManifestKind::IsolatedWorkspace {
            continue;
        }
        for (label, token) in [
            ("cargo test", spec.ci_test_token),
            ("cargo clippy", spec.ci_clippy_token),
            ("cargo deny", spec.ci_deny_token),
        ] {
            let Some(tok) = token else {
                violations.push(format!(
                    "Sub-manifest CI gate ({}): missing required `{label}` contract token in \
                     SUB_MANIFESTS",
                    spec.dir
                ));
                continue;
            };
            if !active.contains(tok) {
                violations.push(format!(
                    "Sub-manifest CI gate ({}): {CI_WORKFLOW_REL_PATH} is missing `{label}` \
                     invocation `{tok}`",
                    spec.dir
                ));
            }
        }
    }
    violations
}

fn extract_ci_flag_pkgs(active_block: &str, prefix: &str) -> BTreeSet<String> {
    let mut pkgs = BTreeSet::new();
    let mut rest = active_block;
    while let Some(pos) = rest.find(prefix) {
        let after = &rest[pos + prefix.len()..];
        let trimmed = after.trim_start();
        let pkg: String = trimmed
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        if !pkg.is_empty() {
            pkgs.insert(pkg);
        }
        rest = after;
    }
    pkgs
}

fn check_quoted_yaml_scalar_closed(val_part: &str, quote: u8) -> bool {
    let bytes = val_part.as_bytes();
    let mut i = 1usize;
    let mut closed_at = None;
    while i < bytes.len() {
        let b = bytes[i];
        if quote == b'"' {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                closed_at = Some(i);
                break;
            }
        } else if b == b'\'' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                i += 2;
                continue;
            }
            closed_at = Some(i);
            break;
        }
        i += 1;
    }
    let Some(end_idx) = closed_at else {
        return false;
    };
    let tail = val_part[end_idx + 1..].trim_start();
    tail.is_empty() || tail.starts_with('#')
}

struct GhExprScanState {
    open_line: Option<usize>,
    in_single: bool,
    paren_depth: i32,
}

impl GhExprScanState {
    fn new() -> Self {
        Self {
            open_line: None,
            in_single: false,
            paren_depth: 0,
        }
    }

    fn scan_line(
        &mut self,
        rel_path: &str,
        lineno: usize,
        line: &str,
        allow_multiline: bool,
        violations: &mut Vec<String>,
    ) {
        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if self.open_line.is_none() {
                if i + 2 < bytes.len() && &bytes[i..i + 3] == b"${{" {
                    self.open_line = Some(lineno);
                    self.in_single = false;
                    self.paren_depth = 0;
                    i += 3;
                    continue;
                }
                i += 1;
                continue;
            }

            let b = bytes[i];
            if self.in_single {
                if b == b'\'' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                        i += 2;
                        continue;
                    }
                    self.in_single = false;
                }
                i += 1;
                continue;
            }
            if i + 2 < bytes.len() && &bytes[i..i + 3] == b"${{" {
                violations.push(format!(
                    "YAML syntax gate: {rel_path}:{lineno}: nested or unclosed `${{{{` \
                     expression delimiter"
                ));
                self.open_line = Some(lineno);
                self.paren_depth = 0;
                i += 3;
                continue;
            }
            if i + 1 < bytes.len() && &bytes[i..i + 2] == b"}}" {
                if self.paren_depth != 0 {
                    violations.push(format!(
                        "YAML syntax gate: {rel_path}:{lineno}: unbalanced parentheses inside \
                         `${{{{ ... }}}}` expression"
                    ));
                }
                self.open_line = None;
                self.paren_depth = 0;
                i += 2;
                continue;
            }
            match b {
                b'\'' => self.in_single = true,
                b'(' => self.paren_depth += 1,
                b')' => {
                    self.paren_depth -= 1;
                    if self.paren_depth < 0 {
                        violations.push(format!(
                            "YAML syntax gate: {rel_path}:{lineno}: unexpected `)` inside \
                             `${{{{ ... }}}}` expression"
                        ));
                        self.paren_depth = 0;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        if !allow_multiline {
            self.flush_unclosed(rel_path, violations);
        }
    }

    fn flush_unclosed(&mut self, rel_path: &str, violations: &mut Vec<String>) {
        if let Some(open_line) = self.open_line.take() {
            violations.push(format!(
                "YAML syntax gate: {rel_path}:{open_line}: unclosed `${{{{` expression (missing \
                 `}}}}`)"
            ));
            self.in_single = false;
            self.paren_depth = 0;
        }
    }
}

/// Zero-dependency structural YAML syntax trap guard for `.github/workflows/*.{yml,yaml}` and
/// `.github/dependabot.yml`. Catches lethal YAML syntax errors before pushing to GitHub Actions:
/// - tab characters in indentation,
/// - unclosed single/double quotes on quoted scalars,
/// - unquoted leading `!` (parsed as a YAML tag, e.g., `if: !cancelled()`),
/// - unquoted `: ` or trailing `:` inside a plain scalar mapping value (`mapping values are not
///   allowed here`), and
/// - unclosed `${{` or unbalanced parentheses inside single-line and multiline `${{ ... }}`
///   expressions.
pub fn audit_yaml_syntax_traps(rel_path: &str, yaml: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let mut block_scalar_indent: Option<usize> = None;
    let mut block_expr = GhExprScanState::new();

    for (idx, raw_line) in yaml.lines().enumerate() {
        let lineno = idx + 1;
        if let Some(parent_indent) = block_scalar_indent {
            if raw_line.trim().is_empty() {
                continue;
            }
            let indent = raw_line.bytes().take_while(|&b| b == b' ').count();
            if indent > parent_indent {
                block_expr.scan_line(rel_path, lineno, raw_line, true, &mut violations);
                continue;
            }
            block_expr.flush_unclosed(rel_path, &mut violations);
            block_scalar_indent = None;
        }

        let leading_ws = raw_line
            .bytes()
            .take_while(|&b| b == b' ' || b == b'\t')
            .count();
        if raw_line.as_bytes()[..leading_ws].contains(&b'\t') {
            violations.push(format!(
                "YAML syntax gate: {rel_path}:{lineno}: tab character in indentation is invalid \
                 in YAML"
            ));
        }

        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let active_line = strip_yaml_inline_comment(trimmed);
        if active_line.contains("${{") {
            let mut single_expr = GhExprScanState::new();
            single_expr.scan_line(rel_path, lineno, active_line, false, &mut violations);
        }

        let (key_col, content) = if let Some(after_dash) = trimmed.strip_prefix("- ") {
            let extra_ws = after_dash.bytes().take_while(|&b| b == b' ').count();
            (leading_ws + 2 + extra_ws, &after_dash[extra_ws..])
        } else {
            (leading_ws, trimmed)
        };

        if let Some((_key, val_part)) = split_yaml_mapping_entry(content) {
            if val_part.is_empty() || val_part.starts_with('#') {
                continue;
            }
            if is_yaml_block_scalar_header(val_part) {
                block_scalar_indent = Some(key_col);
                continue;
            }
            let first = val_part.as_bytes()[0];
            if first == b'"' || first == b'\'' {
                if !check_quoted_yaml_scalar_closed(val_part, first) {
                    violations.push(format!(
                        "YAML syntax gate: {rel_path}:{lineno}: unclosed quoted scalar value"
                    ));
                }
                continue;
            }
            if first == b'[' || first == b'{' {
                continue;
            }
            let plain = strip_yaml_inline_comment(val_part);
            if plain.starts_with('!') {
                violations.push(format!(
                    "YAML syntax gate: {rel_path}:{lineno}: unquoted leading `!` is parsed as a \
                     YAML tag (wrap in `${{{{ ... }}}}` or quotes)"
                ));
            }
            if plain.contains(": ") || plain.contains(":\t") || plain.ends_with(':') {
                violations.push(format!(
                    "YAML syntax gate: {rel_path}:{lineno}: unquoted `: ` or trailing `:` inside \
                     plain scalar value is invalid YAML"
                ));
            }
        } else if let Some(&first) = content.as_bytes().first()
            && (first == b'"' || first == b'\'')
            && !check_quoted_yaml_scalar_closed(content, first)
        {
            violations.push(format!(
                "YAML syntax gate: {rel_path}:{lineno}: unclosed quoted sequence item"
            ));
        }
    }

    block_expr.flush_unclosed(rel_path, &mut violations);
    violations
}

fn expr_excludes_windows(if_expr: &str) -> bool {
    gh_expr_guarantees(if_expr, |norm| {
        matches!(
            norm,
            "runner.os=='linux'"
                | "runner.os=='macos'"
                | "runner.os!='windows'"
                | "matrix.os=='ubuntu-latest'"
                | "matrix.os=='macos-latest'"
                | "matrix.os!='windows-latest'"
        )
    })
}

fn expr_requires_linux_only(if_expr: &str) -> bool {
    gh_expr_guarantees(if_expr, |norm| {
        matches!(norm, "runner.os=='linux'" | "matrix.os=='ubuntu-latest'")
    })
}

fn expr_requires_windows_only(if_expr: &str) -> bool {
    gh_expr_guarantees(if_expr, |norm| {
        matches!(norm, "runner.os=='windows'" | "matrix.os=='windows-latest'")
    })
}

fn expr_requires_schedule_only(if_expr: &str) -> bool {
    gh_expr_guarantees(if_expr, |norm| norm == "github.event_name=='schedule'")
}

fn job_declares_macos_runner(job: &ParsedWorkflowJob) -> bool {
    job.runs_on_has_macos || job.matrix_has_macos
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

fn is_eval_or_schedule_trigger(norm: &str) -> bool {
    matches!(
        norm,
        "needs.changes.outputs.eval=='true'"
            | "github.ref=='refs/heads/main'"
            | "github.event_name=='workflow_dispatch'"
            | "github.event_name=='schedule'"
    )
}

fn audit_macos_and_llm_bench_ci_parity(
    wf: &ParsedWorkflow,
    jobs: &BTreeMap<String, String>,
    violations: &mut Vec<String>,
) {
    const PY_UNIX_NEEDLE: &str =
        "python3 -B -m unittest discover -s archive/eval/llm_bench -p \"test_*.py\" -v";
    const PY_WIN_NEEDLE: &str =
        "python -B -m unittest discover -s archive/eval/llm_bench -p \"test_*.py\" -v";

    // Single macOS job invariant: `macos-unified-check` must be the exact and sole macOS job.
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

    // 2-OS `llm-bench-unit-matrix` (Linux & Windows; macOS runs inside `macos-unified-check`).
    if let Some(py_job) = wf.jobs.iter().find(|j| j.id == "llm-bench-unit-matrix") {
        let block = jobs.get("llm-bench-unit-matrix").map_or("", String::as_str);
        let active = strip_hash_comments(block);
        for req_os in ["ubuntu-latest", "windows-latest"] {
            if !active.contains(req_os) {
                violations.push(format!(
                    "CI parity gate: `llm-bench-unit-matrix` missing required OS `{req_os}`"
                ));
            }
        }
        let job_if = py_job.if_expr.as_deref().unwrap_or("");
        let eval_ok = gh_expr_eval(job_if, &|a| {
            matches!(
                a,
                "needs.changes.result=='success'" | "needs.changes.outputs.eval=='true'"
            )
        }) == Some(true);
        let sched_ok = gh_expr_eval(job_if, &|a| {
            matches!(
                a,
                "needs.changes.result=='skipped'" | "github.event_name=='schedule'"
            )
        }) == Some(true);
        let cancel_ok = gh_expr_eval(job_if, &|a| {
            matches!(
                a,
                "cancelled()"
                    | "needs.changes.result=='success'"
                    | "needs.changes.outputs.eval=='true'"
            )
        }) == Some(false);
        if !(eval_ok && sched_ok && cancel_ok) {
            violations.push(
                "CI parity gate: `llm-bench-unit-matrix` job `if:` must run on eval + schedule \
                 and respect `!cancelled()`"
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
                "CI parity gate: `llm-bench-unit-matrix` missing Linux Python llm_bench unittest \
                 `{PY_UNIX_NEEDLE}`"
            ));
        }
        if !has_win {
            violations.push(format!(
                "CI parity gate: `llm-bench-unit-matrix` missing Windows `shell: pwsh` Python \
                 llm_bench unittest `{PY_WIN_NEEDLE}` with `$ErrorActionPreference = 'Stop'` and \
                 `$LASTEXITCODE` guard"
            ));
        }
    } else {
        violations
            .push("CI parity gate: missing 2-OS `llm-bench-unit-matrix` job in ci.yml".to_string());
    }

    // `macos-unified-check`: early Python `llm_bench` step + isolated Rust/C++ step conditions.
    if let Some(macos_job) = wf.jobs.iter().find(|j| j.id == "macos-unified-check") {
        let job_if = macos_job.if_expr.as_deref().unwrap_or("");
        let eval_ok = gh_expr_eval(job_if, &|a| {
            matches!(
                a,
                "needs.changes.result=='success'" | "needs.changes.outputs.eval=='true'"
            )
        }) == Some(true);
        let rust_ok = gh_expr_eval(job_if, &|a| {
            matches!(
                a,
                "needs.changes.result=='success'" | "needs.changes.outputs.rust=='true'"
            )
        }) == Some(true);
        let cpp_ok = gh_expr_eval(job_if, &|a| {
            matches!(
                a,
                "needs.changes.result=='success'" | "needs.changes.outputs.cpp=='true'"
            )
        }) == Some(true);
        let sched_ok = gh_expr_eval(job_if, &|a| {
            matches!(
                a,
                "needs.changes.result=='skipped'" | "github.event_name=='schedule'"
            )
        }) == Some(true);
        let cancel_ok = gh_expr_eval(job_if, &|a| {
            matches!(
                a,
                "cancelled()"
                    | "needs.changes.result=='success'"
                    | "needs.changes.outputs.eval=='true'"
            )
        }) == Some(false);
        let failed_changes_ok =
            gh_expr_eval(job_if, &|a| a == "needs.changes.outputs.eval=='true'") == Some(false);
        if !(eval_ok && rust_ok && cpp_ok && sched_ok && cancel_ok && failed_changes_ok) {
            violations.push(
                "CI parity gate: `macos-unified-check` job `if:` must gate on `!cancelled()`, \
                 `needs.changes.result` (`success`/`skipped`), and `cpp || rust || eval || main \
                 || workflow_dispatch || schedule`"
                    .to_string(),
            );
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
                    "CI parity gate: `macos-unified-check` Python llm_bench step must run after \
                     `Checkout repository`"
                        .to_string(),
                );
            }
            if rust_setup_idx.is_some_and(|ri| pi >= ri) {
                violations.push(
                    "CI parity gate: `macos-unified-check` Python llm_bench step must run before \
                     `Install Rust toolchain`"
                        .to_string(),
                );
            }
            let py_if = macos_job.steps[pi].if_expr.as_deref().unwrap_or("");
            let py_eval =
                gh_expr_eval(py_if, &|a| a == "needs.changes.outputs.eval=='true'") == Some(true);
            let py_sched =
                gh_expr_eval(py_if, &|a| a == "github.event_name=='schedule'") == Some(true);
            let py_no_rust =
                gh_expr_eval(py_if, &|a| a == "needs.changes.outputs.rust=='true'") == Some(false);
            let py_no_cpp =
                gh_expr_eval(py_if, &|a| a == "needs.changes.outputs.cpp=='true'") == Some(false);
            let py_strict = gh_expr_guarantees(py_if, is_eval_or_schedule_trigger);
            if !(py_eval && py_sched && py_no_rust && py_no_cpp && py_strict) {
                violations.push(
                    "CI parity gate: `macos-unified-check` Python llm_bench step `if:` must run \
                     on eval + schedule and skip unrelated cpp/rust-only changes"
                        .to_string(),
                );
            }
        } else {
            violations.push(format!(
                "CI parity gate: `macos-unified-check` missing macOS Python llm_bench unittest \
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
            if step
                .uses
                .as_deref()
                .is_some_and(|u| u.starts_with("actions/checkout@"))
                || Some(idx) == py_idx
            {
                continue;
            }
            let step_label = step
                .name
                .as_deref()
                .map(|n| format!("`{n}`"))
                .unwrap_or_else(|| format!("#{}", idx + 1));
            let Some(step_if) = step.if_expr.as_deref() else {
                violations.push(format!(
                    "CI parity gate: `macos-unified-check` Rust/C++ step {step_label} is missing \
                     a step-level `if:` guard excluding eval-only and schedule runs"
                ));
                continue;
            };
            let guarded = gh_expr_guarantees(step_if, is_macos_rust_cpp_step_trigger);
            let skips_eval = gh_expr_eval(step_if, &|a| a == "needs.changes.outputs.eval=='true'")
                == Some(false);
            let skips_sched =
                gh_expr_eval(step_if, &|a| a == "github.event_name=='schedule'") == Some(false);
            let runs_rust_or_cpp =
                gh_expr_eval(step_if, &|a| a == "needs.changes.outputs.rust=='true'") == Some(true)
                    || gh_expr_eval(step_if, &|a| a == "needs.changes.outputs.cpp=='true'")
                        == Some(true);
            if !(guarded && skips_eval && skips_sched && runs_rust_or_cpp) {
                violations.push(format!(
                    "CI parity gate: `macos-unified-check` Rust/C++ step {step_label} `if:` must \
                     exclude eval-only and schedule runs while enabling cpp/rust changes"
                ));
            }
        }
    }
}

fn is_unix_shell_spec(shell: &str) -> bool {
    let first = shell.split_ascii_whitespace().next().unwrap_or("");
    let bin = first.rsplit('/').next().unwrap_or(first);
    matches!(bin, "bash" | "sh")
}

/// Audits GitHub Actions workflow jobs and steps for structural misconfigurations:
/// - duplicate step `name:` values within the same job,
/// - Windows-reachable `run:` steps running under Unix `bash`/`sh` (either inherited from
///   `defaults.run.shell` OR explicitly set via step-level `shell: bash`/`sh`/`bash -e {0}`)
///   without a Windows-excluding `if:` guard (preventing Git Bash `/usr/bin/link.exe` from
///   shadowing MSVC `link.exe`), and
/// - schedule-only step labels (e.g., `(weekly stable)` / `(schedule)`) inside non-schedule jobs
///   lacking a `github.event_name == 'schedule'` guard.
pub fn audit_workflow_step_hygiene(workflow_rel: &str, yaml: &str) -> Vec<String> {
    let wf = parse_workflow_yaml(yaml);
    let mut violations = Vec::new();
    for job in &wf.jobs {
        let inherited_shell = job
            .job_default_shell
            .as_deref()
            .or(wf.default_shell.as_deref());
        let windows_reachable =
            job.runs_on_has_windows || (job.runs_on_uses_matrix && job.matrix_has_windows);
        let job_is_schedule = job
            .if_expr
            .as_deref()
            .is_some_and(expr_requires_schedule_only);
        let mut seen_names: BTreeMap<&str, usize> = BTreeMap::new();

        for (idx, step) in job.steps.iter().enumerate() {
            let label = step
                .name
                .as_deref()
                .map(|n| format!("`{n}`"))
                .unwrap_or_else(|| format!("#{}", idx + 1));

            if let Some(name) = step.name.as_deref() {
                if let Some(&first_line) = seen_names.get(name) {
                    violations.push(format!(
                        "CI workflow gate ({workflow_rel}:{}): job `{}` has duplicate step name \
                         `{name}` (first defined at line {first_line})",
                        step.line, job.id
                    ));
                } else {
                    seen_names.insert(name, step.line);
                }
                let lower = name.to_ascii_lowercase();
                if (lower.contains("(weekly") || lower.contains("(schedule)"))
                    && !job_is_schedule
                    && !step
                        .if_expr
                        .as_deref()
                        .is_some_and(expr_requires_schedule_only)
                {
                    violations.push(format!(
                        "CI workflow gate ({workflow_rel}:{}): job `{}` step `{name}` carries a \
                         schedule-only label without a `github.event_name == 'schedule'` guard",
                        step.line, job.id
                    ));
                }
            }

            if windows_reachable && step.has_run {
                let effective = step.shell.as_deref().or(inherited_shell);
                if effective.is_some_and(is_unix_shell_spec) {
                    let excludes_win = step.if_expr.as_deref().is_some_and(expr_excludes_windows);
                    if !excludes_win {
                        violations.push(format!(
                            "CI workflow gate ({workflow_rel}:{}): job `{}` step {label} is \
                             Windows-reachable under Unix shell `{}` and must set `shell: pwsh` \
                             (or `cmd`) or exclude Windows in `if:`",
                            step.line,
                            job.id,
                            effective.unwrap_or("bash"),
                        ));
                    }
                }
            }
        }
    }
    violations
}

/// Audits a single GitHub Actions workflow YAML file for:
/// - YAML syntax traps ([`audit_yaml_syntax_traps`]),
/// - job/step hygiene and Windows `shell: pwsh`/`cmd` safety ([`audit_workflow_step_hygiene`]),
/// - 40-char lowercase hex SHA pinning on every non-local `uses:` (ignoring `run: |` block
///   scalars so shell scripts printing `uses:` cannot false-positive),
/// - `persist-credentials: false` on every `actions/checkout@` step, and
/// - explicit top-level `permissions:` OR explicit per-job `permissions:` on every job.
pub fn audit_workflow_security_yaml(workflow_rel: &str, yaml: &str) -> Vec<String> {
    let mut violations = audit_yaml_syntax_traps(workflow_rel, yaml);
    violations.extend(audit_workflow_step_hygiene(workflow_rel, yaml));
    let wf = parse_workflow_yaml(yaml);
    if !wf.has_top_level_permissions {
        if wf.jobs.is_empty() {
            violations.push(format!(
                "CI security gate: {workflow_rel}: missing explicit `permissions:` block"
            ));
        } else {
            for job in &wf.jobs {
                if !job.has_permissions {
                    violations.push(format!(
                        "CI security gate: {workflow_rel}: job `{}` is missing explicit \
                         `permissions:` (and workflow has no top-level `permissions:`)",
                        job.id
                    ));
                }
            }
        }
    }

    let lines: Vec<&str> = yaml.lines().collect();
    let mut block_scalar_indent: Option<usize> = None;

    for (idx, raw_line) in lines.iter().enumerate() {
        let trimmed_raw = raw_line.trim();
        let leading_ws = raw_line.bytes().take_while(|&b| b == b' ').count();
        if let Some(parent_indent) = block_scalar_indent {
            if trimmed_raw.is_empty() {
                continue;
            }
            if leading_ws > parent_indent {
                continue;
            }
            block_scalar_indent = None;
        }
        if trimmed_raw.is_empty() || trimmed_raw.starts_with('#') {
            continue;
        }

        let (key_col, content) = if let Some(after_dash) = trimmed_raw.strip_prefix("- ") {
            let extra_ws = after_dash.bytes().take_while(|&b| b == b' ').count();
            (leading_ws + 2 + extra_ws, &after_dash[extra_ws..])
        } else {
            (leading_ws, trimmed_raw)
        };
        if let Some((_k, val_part)) = split_yaml_mapping_entry(content)
            && is_yaml_block_scalar_header(val_part)
        {
            block_scalar_indent = Some(key_col);
            continue;
        }

        let stripped = strip_yaml_inline_comment(trimmed_raw);
        let trimmed = stripped.trim();
        let Some(after_uses) = trimmed
            .strip_prefix("uses:")
            .or_else(|| trimmed.strip_prefix("- uses:"))
        else {
            continue;
        };
        let target = after_uses.trim();
        if target.starts_with("./") {
            continue;
        }
        let lineno = idx + 1;
        let Some((_, sha)) = target.split_once('@') else {
            violations.push(format!(
                "CI pinning gate: {workflow_rel}:{lineno}: unpinned action `{target}`"
            ));
            continue;
        };
        let valid_sha = sha.len() == 40
            && sha
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        if !valid_sha {
            violations.push(format!(
                "CI pinning gate: {workflow_rel}:{lineno}: action `{target}` is not pinned \
                 to a 40-char lowercase hex SHA"
            ));
        }

        if target.starts_with("actions/checkout@") {
            let uses_indent = raw_line.len() - raw_line.trim_start().len();
            let mut has_persist_false = false;
            for next_line in lines.iter().skip(idx + 1) {
                let nt = strip_hash_comments(next_line);
                let ntrim = nt.trim();
                if ntrim.is_empty() {
                    continue;
                }
                let next_indent = next_line.len() - next_line.trim_start().len();
                if ntrim.starts_with("- ") && next_indent <= uses_indent {
                    break;
                }
                if next_indent < uses_indent {
                    break;
                }
                if ntrim == "persist-credentials: false" {
                    has_persist_false = true;
                    break;
                }
            }
            if !has_persist_false {
                violations.push(format!(
                    "CI security gate: {workflow_rel}:{lineno}: `actions/checkout` must \
                     set `persist-credentials: false`"
                ));
            }
        }
    }

    violations
}

const STANDING_SHADOW_RELEASE_TOKENS: &[&str] = &[
    "cargo test --locked --release -p liminika-shadow --tests",
    "cargo test --locked --release -p liminika-platform-fs --lib",
    "cargo test --locked --release -p liminika-platform-net --lib",
    "cargo test --locked --release -p liminika-llm --lib json_event",
    concat!(
        "cargo test --locked --release -p liminika-llama ",
        "--test fault_injection_and_confinement --test loopback_socket ",
        "--test wire_replay --test stream_arbiter_stress"
    ),
    concat!(
        "cargo test --locked --release -p liminika-kit ",
        "--test verify_conformance_controls --test gateway_contract_and_tcp_e2e ",
        "--test shadow_composite_gateway_e2e --test shadow_llama_composite_e2e ",
        "--test shadow_llama_retained_e2e --test app_sandbox_runtime_e2e ",
        "--test retained_long_horizon_stress --test integrity_verify_conformance ",
        "--test environment_e2e"
    ),
    "cargo test --locked --release -p liminika-cli --test serve_e2e --test env_resilience_e2e --test env_cmd_e2e",
    concat!(
        "cargo run --locked --release -p liminika-cli -- verify --conformance ",
        "--target all --seeds 32 --steps 16 --json"
    ),
];

fn verify_standing_release_tokens(label: &str, run_body: &str, violations: &mut Vec<String>) {
    for &tok in STANDING_SHADOW_RELEASE_TOKENS {
        if !run_body.contains(tok) {
            violations.push(format!(
                "CI parity gate: {label} missing standing `--release` Shadow command `{tok}`"
            ));
        }
    }
}

/// Audits `.github/workflows/ci.yml` for SHA pinning, `persist-credentials: false`,
/// `permissions:`, step hygiene, per-OS 4-way symmetric `--release` Shadow verification, and
/// **bidirectional** `no_std` / `wasm32` crate list parity with [`WORKSPACE_CRATES`].
pub fn audit_ci_yaml_pins_and_matrix(ci_yaml: &str) -> Vec<String> {
    let mut violations = audit_workflow_security_yaml(CI_WORKFLOW_REL_PATH, ci_yaml);

    let expected_no_std: BTreeSet<String> = WORKSPACE_CRATES
        .iter()
        .filter(|c| c.no_std)
        .map(|c| c.pkg_name.to_string())
        .collect();
    let expected_wasm: BTreeSet<String> = WORKSPACE_CRATES
        .iter()
        .filter(|c| c.wasm_compatible)
        .map(|c| c.pkg_name.to_string())
        .collect();

    let jobs = parse_ci_job_blocks(ci_yaml);
    for job_name in ["rust-check-matrix", "macos-unified-check"] {
        if let Some(rust_block) = jobs.get(job_name) {
            let active = strip_hash_comments(rust_block);
            for pkg in &expected_no_std {
                let needle = format!("cargo rustc --locked -p {pkg} --no-default-features");
                if !active.contains(&needle) {
                    violations.push(format!(
                        "CI parity gate: `{job_name}` missing `#![no_std]` check `{needle}`"
                    ));
                }
            }
            let actual_no_std = extract_ci_flag_pkgs(&active, "cargo rustc --locked -p ");
            for ghost in actual_no_std.difference(&expected_no_std) {
                violations.push(format!(
                    "CI parity gate: `{job_name}` has ghost `#![no_std]` crate `{ghost}` not \
                     marked `no_std` in WORKSPACE_CRATES"
                ));
            }
            let actual_wasm = extract_ci_flag_pkgs(&active, "--target wasm32-unknown-unknown -p ");
            push_fmt_diff(
                &actual_wasm,
                &expected_wasm,
                &mut violations,
                &format!("CI parity gate: `{job_name}` has ghost `wasm32` crate "),
                " not marked `wasm_compatible` in WORKSPACE_CRATES",
                &format!("CI parity gate: `{job_name}` missing `wasm32` check for "),
                "",
            );
            for spec in WORKSPACE_CRATES
                .iter()
                .filter(|c| c.wasm_compatible && c.wasm_no_default_features)
            {
                let needle = format!(
                    "--target wasm32-unknown-unknown -p {} --no-default-features",
                    spec.pkg_name
                );
                if !active.contains(&needle) {
                    violations.push(format!(
                        "CI parity gate: `{job_name}` missing minimal `wasm32` check `{needle}`"
                    ));
                }
            }
        }
    }

    if let Some(weekly_block) = jobs.get("weekly-stable-rust-check") {
        let active = strip_hash_comments(weekly_block);
        let actual_wasm = extract_ci_flag_pkgs(&active, "--target wasm32-unknown-unknown -p ");
        push_fmt_diff(
            &actual_wasm,
            &expected_wasm,
            &mut violations,
            "CI parity gate: `weekly-stable-rust-check` has ghost `wasm32` crate ",
            " not marked `wasm_compatible` in WORKSPACE_CRATES",
            "CI parity gate: `weekly-stable-rust-check` missing `wasm32` check for ",
            "",
        );
    }

    if let Some(msrv_block) = jobs.get("msrv-check") {
        let actual_msrv =
            extract_ci_flag_pkgs(&strip_hash_comments(msrv_block), "cargo rustc --locked -p ");
        push_fmt_diff(
            &actual_msrv,
            &expected_no_std,
            &mut violations,
            "CI parity gate: `msrv-check` has ghost `#![no_std]` crate ",
            "",
            "CI parity gate: `msrv-check` missing `#![no_std]` check for ",
            "",
        );
    }

    if let Some(lic_block) = jobs.get("license-ip-gate") {
        let active = strip_hash_comments(lic_block);
        if active.contains("github.event_name != 'schedule'") {
            violations.push(
                "CI parity gate: `license-ip-gate` must NOT skip `schedule` events (weekly \
                 cargo-deny advisory audit must run)"
                    .to_string(),
            );
        }
    }

    // Per-OS structural verification of the 4 symmetric `--release` Shadow blocks so dropping
    // Windows `--release` cannot be masked by Linux tokens in the same matrix job.
    let wf = parse_workflow_yaml(ci_yaml);
    if let Some(rm) = wf.jobs.iter().find(|j| j.id == "rust-check-matrix") {
        let linux_rel = rm.steps.iter().find(|s| {
            s.has_run
                && s.if_expr.as_deref().is_some_and(expr_requires_linux_only)
                && s.run_body.contains("verify --conformance")
        });
        let win_rel = rm.steps.iter().find(|s| {
            s.has_run
                && s.if_expr.as_deref().is_some_and(expr_requires_windows_only)
                && s.shell.as_deref() == Some("pwsh")
                && s.run_body.contains("verify --conformance")
        });
        match linux_rel {
            Some(s) => {
                verify_standing_release_tokens("`rust-check-matrix` (Linux)", &s.run_body, &mut violations);
            }
            None => violations.push(
                "CI parity gate: `rust-check-matrix` missing Linux `--release` Shadow conformance step"
                    .to_string(),
            ),
        }
        match win_rel {
            Some(s) => {
                verify_standing_release_tokens(
                    "`rust-check-matrix` (Windows pwsh)",
                    &s.run_body,
                    &mut violations,
                );
            }
            None => violations.push(
                "CI parity gate: `rust-check-matrix` missing Windows `shell: pwsh` `--release` \
                 Shadow conformance step"
                    .to_string(),
            ),
        }
    }
    for job_id in ["macos-unified-check", "weekly-stable-rust-check"] {
        if let Some(job) = wf.jobs.iter().find(|j| j.id == job_id) {
            let rel_step = job
                .steps
                .iter()
                .find(|s| s.has_run && s.run_body.contains("verify --conformance"));
            match rel_step {
                Some(s) => {
                    verify_standing_release_tokens(
                        &format!("`{job_id}`"),
                        &s.run_body,
                        &mut violations,
                    );
                }
                None => violations.push(format!(
                    "CI parity gate: `{job_id}` missing `--release` Shadow conformance step"
                )),
            }
        }
    }

    audit_macos_and_llm_bench_ci_parity(&wf, &jobs, &mut violations);
    if let Some(changes_block) = jobs.get("changes") {
        let active = strip_hash_comments(changes_block);
        if !active.contains("'archive/eval/llm_bench/**'") {
            violations.push(
                "CI parity gate: `changes` eval path filter missing `'archive/eval/llm_bench/**'`"
                    .to_string(),
            );
        }
    }

    violations.extend(audit_ci_yaml_isolated_workspaces(ci_yaml, SUB_MANIFESTS));
    violations
}

/// Audits `.github/dependabot.yml` and ALL `.github/workflows/*.{yml,yaml}` files for YAML syntax
/// traps, step hygiene, SHA pinning, `persist-credentials: false`, `permissions:`, and CI parity.
pub fn check_workflow_and_ci_parity(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    let mut saw_ci = false;
    let mut saw_dependabot = false;
    for file in &tree.files {
        let rel = file.rel.as_str();
        if rel == ".github/dependabot.yml" {
            saw_dependabot = true;
            match fs::read_to_string(repo_root.join(rel)) {
                Ok(yaml) => violations.extend(audit_yaml_syntax_traps(rel, &yaml)),
                Err(_) => violations.push(format!("CI parity gate: failed to read `{rel}`")),
            }
            continue;
        }
        if !rel.starts_with(".github/workflows/")
            || !(rel.ends_with(".yml") || rel.ends_with(".yaml"))
        {
            continue;
        }
        let Ok(yaml) = fs::read_to_string(repo_root.join(rel)) else {
            violations.push(format!("CI parity gate: failed to read `{rel}`"));
            continue;
        };
        if rel == CI_WORKFLOW_REL_PATH {
            saw_ci = true;
            violations.extend(audit_ci_yaml_pins_and_matrix(&yaml));
        } else {
            violations.extend(audit_workflow_security_yaml(rel, &yaml));
            for job in parse_workflow_yaml(&yaml).jobs {
                if job_declares_macos_runner(&job) {
                    violations.push(format!(
                        "CI parity gate: `{rel}` job `{}` must not declare a macOS runner \
                         (single macOS job is confined to `macos-unified-check` in \
                         `{CI_WORKFLOW_REL_PATH}`)",
                        job.id
                    ));
                }
            }
        }
    }
    if !saw_ci {
        violations.push(format!("CI parity gate: missing `{CI_WORKFLOW_REL_PATH}`"));
    }
    if !saw_dependabot {
        violations.push("CI parity gate: missing `.github/dependabot.yml`".to_string());
    }
    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root")
    }

    fn assert_hits_contain(hits: &[String], needles: &[&str]) {
        for &needle in needles {
            assert!(
                hits.iter().any(|v| v.contains(needle)),
                "expected hit containing `{needle}`, got: {hits:?}"
            );
        }
    }

    #[test]
    fn positive_and_negative_controls_for_yaml_syntax_traps() {
        let root = test_root();
        for rel in [
            ".github/workflows/ci.yml",
            ".github/workflows/autofix.yml",
            ".github/workflows/main-source-guard.yml",
            ".github/dependabot.yml",
        ] {
            let text = fs::read_to_string(root.join(rel)).expect("read live yaml");
            assert!(
                audit_yaml_syntax_traps(rel, &text).is_empty(),
                "live `{rel}` failed YAML syntax guard"
            );
        }

        // Valid YAML including `- run: |` followed by sibling keys and multiline `${{ ... }}`.
        let valid_yaml = concat!(
            "name: Don't break valid YAML\npermissions:\n  contents: read\njobs:\n  demo:\n",
            "    if: ${{ !cancelled() && (github.event_name == 'push' || github.event_name == 'schedule') }}\n",
            "    steps:\n",
            "      - run: |\n",
            "          echo \"${{\n",
            "            github.event_name == 'push'\n",
            "          }}\"\n",
            "        name: \"Quoted: colon space is legal\"\n",
            "      - name: Folded scalar ok\n        if: >-\n",
            "          github.event_name == 'pull_request' &&\n",
            "          github.event.label.name == 'autofix'\n        run: echo ok\n",
        );
        let ok_hits = audit_yaml_syntax_traps(".github/workflows/valid.yml", valid_yaml);
        assert!(
            ok_hits.is_empty(),
            "unexpected valid yaml hits: {ok_hits:?}"
        );

        // Sibling key right after `- run: |` MUST still be syntax-checked (block_scalar_indent == key_col).
        let sibling_trap = concat!(
            "jobs:\n  demo:\n    steps:\n",
            "      - run: |\n",
            "          echo ok\n",
            "        if: !cancelled()\n",
        );
        assert_hits_contain(
            &audit_yaml_syntax_traps(".github/workflows/sib.yml", sibling_trap),
            &["unquoted leading `!`"],
        );

        let broken_yaml = concat!(
            "jobs:\n\tbad_indent:\n    if: !cancelled()\n    steps:\n",
            "      - name: Run cargo-deny check (Root Workspace: Advisories)\n",
            "      - name: Trailing colon:\n      - name: \"Unclosed double quote\n",
            "      - name: 'Unclosed single quote\n",
            "      - if: ${{ github.ref == 'refs/heads/main'\n        run: echo hi\n",
            "      - if: ${{ (github.ref == 'refs/heads/main' }}\n        run: echo hi\n",
        );
        let bad_hits = audit_yaml_syntax_traps(".github/workflows/broken.yml", broken_yaml);
        assert_hits_contain(
            &bad_hits,
            &[
                "tab character",
                "unquoted leading `!`",
                "unclosed `${{`",
                "unbalanced parentheses",
            ],
        );
        for (needle, expected) in [
            ("unquoted `: ` or trailing `:`", 2),
            ("unclosed quoted scalar", 2),
        ] {
            assert_eq!(
                bad_hits.iter().filter(|v| v.contains(needle)).count(),
                expected
            );
        }
    }

    #[test]
    fn positive_and_negative_controls_for_workflow_step_hygiene_and_windows_shell() {
        let root = test_root();
        for rel in [
            ".github/workflows/ci.yml",
            ".github/workflows/autofix.yml",
            ".github/workflows/main-source-guard.yml",
        ] {
            let text = fs::read_to_string(root.join(rel)).expect("read live workflow");
            let hits = audit_workflow_step_hygiene(rel, &text);
            assert!(
                hits.is_empty(),
                "live `{rel}` failed step hygiene: {hits:?}"
            );
        }

        let valid_wf = concat!(
            "permissions:\n  contents: read\ndefaults:\n  run:\n    shell: bash\njobs:\n",
            "  matrix-ok:\n    strategy:\n      matrix:\n",
            "        os: [ubuntu-latest, windows-latest]\n",
            "    runs-on: ${{ matrix.os }}\n    steps:\n",
            "      - name: Build (Linux)\n        if: runner.os == 'Linux'\n        run: |\n",
            "          echo \"- name: Build (Linux)\"\n",
            "      - name: Build (Windows pwsh)\n        if: runner.os == 'Windows'\n",
            "        shell: pwsh\n        run: echo ok\n",
            "      - name: Build (Windows cmd)\n        if: runner.os == 'Windows'\n",
            "        shell: cmd\n        run: echo ok\n",
            "  win-pwsh-default:\n    runs-on: windows-latest\n",
            "    defaults:\n      run:\n        shell: pwsh\n    steps:\n",
            "      - name: Build (Linux)\n        run: echo ok\n",
            "  weekly-ok:\n    if: ${{ github.event_name == 'schedule' }}\n",
            "    runs-on: ubuntu-latest\n    steps:\n",
            "      - name: Run focused checks (weekly stable)\n        run: echo ok\n",
        );
        assert!(audit_workflow_step_hygiene(".github/workflows/ok.yml", valid_wf).is_empty());

        let broken_wf = concat!(
            "permissions:\n  contents: read\ndefaults:\n  run:\n    shell: bash\njobs:\n",
            "  rust-matrix:\n    strategy:\n      matrix:\n",
            "        os: [ubuntu-latest, windows-latest]\n",
            "    runs-on: ${{ matrix.os }}\n    steps:\n",
            "      - name: Unscoped leak (weekly stable)\n",
            "        run: cargo test --release\n",
            "      - name: OR reaches Windows\n",
            "        if: runner.os == 'Linux' || github.event_name == 'workflow_dispatch'\n",
            "        run: cargo test\n",
            "      - name: Partial expr bypass\n",
            "        if: ${{ always() }} && runner.os == 'Linux'\n",
            "        run: cargo test\n",
            "      - name: Duplicate step\n        if: runner.os == 'Linux'\n",
            "        run: echo 1\n",
            "      - name: Duplicate step\n        if: runner.os == 'Linux'\n",
            "        run: echo 2\n",
            "  win-explicit-bash:\n    runs-on: windows-latest\n",
            "    defaults:\n      run:\n        shell: pwsh\n    steps:\n",
            "      - name: Explicit step bash\n        shell: bash -e {0}\n",
            "        run: cargo test\n",
            "  macos-leak:\n    runs-on: macos-latest\n    steps:\n",
            "      - name: Run focused checks (weekly stable)\n",
            "        run: cargo test --release\n",
        );
        let hits = audit_workflow_step_hygiene(".github/workflows/bad.yml", broken_wf);
        assert_hits_contain(
            &hits,
            &[
                "Unscoped leak (weekly stable)",
                "OR reaches Windows",
                "Partial expr bypass",
                "Explicit step bash",
                "duplicate step name `Duplicate step`",
                "job `macos-leak` step `Run focused checks (weekly stable)`",
            ],
        );
        assert_eq!(
            hits.iter()
                .filter(|v| v.contains("Windows-reachable"))
                .count(),
            4
        );
        assert_eq!(
            hits.iter()
                .filter(|v| v.contains("schedule-only label"))
                .count(),
            2
        );
    }

    #[test]
    fn positive_and_negative_controls_for_workflow_security_permissions_and_block_uses() {
        let long_with_ok = concat!(
            "permissions:\n  contents: read\njobs:\n  j:\n    steps:\n",
            "      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683\n",
            "        with:\n",
            "          fetch-depth: 0\n          persist-credentials: false\n",
            "      - run: |\n",
            "          echo 'uses: fake/unpinned@v1'\n",
        );
        assert!(
            audit_workflow_security_yaml(".github/workflows/demo.yml", long_with_ok).is_empty(),
            "uses: inside run block scalar and top-level permissions must pass"
        );

        let partial_perms = concat!(
            "jobs:\n",
            "  has_perm:\n",
            "    permissions:\n      contents: read\n",
            "    steps:\n      - run: echo ok\n",
            "  no_perm:\n",
            "    steps:\n",
            "      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683\n",
            "      - run: echo hi\n",
        );
        assert_hits_contain(
            &audit_workflow_security_yaml(".github/workflows/partial.yml", partial_perms),
            &[
                "persist-credentials",
                "job `no_perm` is missing explicit `permissions:`",
            ],
        );
    }

    #[test]
    fn positive_and_negative_controls_for_ci_matrix_and_per_os_release_parity() {
        let bad_ci = concat!(
            "jobs:\n",
            "  license-ip-gate:\n",
            "    if: ${{ github.event_name != 'schedule' }}\n",
            "  rust-check-matrix:\n",
            "    steps:\n",
            "      - uses: actions/checkout@v4\n",
            "      - run: cargo rustc --locked -p ghost-crate --no-default-features --lib\n",
            "      - run: cargo rustc --locked --target wasm32-unknown-unknown -p ghost-wasm\n",
            "  msrv-check:\n",
            "    steps:\n",
            "      - run: cargo rustc --locked -p ghost-msrv --no-default-features --lib\n",
        );
        let ci_hits = audit_ci_yaml_pins_and_matrix(bad_ci);
        assert!(
            ci_hits
                .iter()
                .any(|v| v.contains("license-ip-gate") && v.contains("schedule"))
        );
        assert_hits_contain(
            &ci_hits,
            &[
                "40-char lowercase hex SHA",
                "persist-credentials: false",
                "missing `wasm32`",
                "ghost `wasm32`",
                "ghost `#![no_std]`",
                "missing Windows `shell: pwsh` `--release`",
            ],
        );

        let root = test_root();
        let live_ci =
            fs::read_to_string(root.join(CI_WORKFLOW_REL_PATH)).expect("read live ci.yml");
        assert!(
            audit_ci_yaml_pins_and_matrix(&live_ci).is_empty(),
            "live ci.yml must pass workflow and matrix parity: {:?}",
            audit_ci_yaml_pins_and_matrix(&live_ci)
        );

        let llm_wasm_line = "          cargo rustc --locked --target wasm32-unknown-unknown \
            -p liminika-llm --lib --crate-type rlib -- -D warnings\n";
        let (ci_prefix, weekly_rest) = live_ci
            .split_once("  weekly-stable-rust-check:")
            .expect("weekly-stable-rust-check job must exist");
        let missing_weekly_rest = weekly_rest.replacen(llm_wasm_line, "", 1);
        assert_ne!(missing_weekly_rest, weekly_rest);
        let missing_weekly_wasm =
            format!("{ci_prefix}  weekly-stable-rust-check:{missing_weekly_rest}");
        assert!(
            audit_ci_yaml_pins_and_matrix(&missing_weekly_wasm)
                .iter()
                .any(|v| v.contains("weekly-stable-rust-check")
                    && v.contains("missing `wasm32`")
                    && v.contains("liminika-llm"))
        );

        let ghost_line = "          cargo rustc --locked --target wasm32-unknown-unknown \
            -p ghost-weekly-wasm --lib --crate-type rlib -- -D warnings\n";
        let ghost_weekly_rest =
            weekly_rest.replacen(llm_wasm_line, &format!("{llm_wasm_line}{ghost_line}"), 1);
        let ghost_weekly_wasm =
            format!("{ci_prefix}  weekly-stable-rust-check:{ghost_weekly_rest}");
        assert!(
            audit_ci_yaml_pins_and_matrix(&ghost_weekly_wasm)
                .iter()
                .any(|v| v.contains("weekly-stable-rust-check")
                    && v.contains("ghost `wasm32`")
                    && v.contains("ghost-weekly-wasm"))
        );

        let missing_sandbox = live_ci.replacen(" --test app_sandbox_runtime_e2e", "", 1);
        assert_ne!(missing_sandbox, live_ci);
        assert!(
            audit_ci_yaml_pins_and_matrix(&missing_sandbox)
                .iter()
                .any(|v| v.contains("app_sandbox_runtime_e2e"))
        );

        let missing_py_unix = live_ci.replacen(
            "python3 -B -m unittest discover -s archive/eval/llm_bench -p \"test_*.py\" -v",
            "true",
            1,
        );
        assert_ne!(missing_py_unix, live_ci);
        assert!(
            audit_ci_yaml_pins_and_matrix(&missing_py_unix)
                .iter()
                .any(|v| v.contains("llm-bench-unit-matrix") && v.contains("Linux Python"))
        );

        let missing_py_win = live_ci.replacen(
            "python -B -m unittest discover -s archive/eval/llm_bench -p \"test_*.py\" -v",
            "Write-Output ok",
            1,
        );
        assert_ne!(missing_py_win, live_ci);
        assert!(
            audit_ci_yaml_pins_and_matrix(&missing_py_win)
                .iter()
                .any(|v| v.contains("llm-bench-unit-matrix") && v.contains("Windows `shell: pwsh`"))
        );

        let missing_win_os = live_ci.replacen(
            "os: [ubuntu-latest, windows-latest]",
            "os: [ubuntu-latest]",
            1,
        );
        assert_ne!(missing_win_os, live_ci);
        assert!(
            audit_ci_yaml_pins_and_matrix(&missing_win_os)
                .iter()
                .any(|v| v.contains("llm-bench-unit-matrix") && v.contains("windows-latest"))
        );

        let missing_linux_os = live_ci.replacen(
            "os: [ubuntu-latest, windows-latest]",
            "os: [windows-latest]",
            1,
        );
        assert_ne!(missing_linux_os, live_ci);
        assert!(
            audit_ci_yaml_pins_and_matrix(&missing_linux_os)
                .iter()
                .any(|v| v.contains("llm-bench-unit-matrix") && v.contains("ubuntu-latest"))
        );
    }

    #[test]
    fn positive_and_negative_controls_for_single_macos_job_and_step_separation() {
        let root = test_root();
        let live_ci =
            fs::read_to_string(root.join(CI_WORKFLOW_REL_PATH)).expect("read live ci.yml");

        // Positive control: macos mentioned only in a YAML comment inside another job must pass.
        let comment_only = live_ci.replacen(
            "        os: [ubuntu-latest, windows-latest]\n",
            "        # macos-latest runs inside macos-unified-check\n        \
             os: [ubuntu-latest, windows-latest] # not macos-15\n",
            1,
        );
        assert_ne!(comment_only, live_ci);
        assert!(
            audit_ci_yaml_pins_and_matrix(&comment_only).is_empty(),
            "comment-only macos mention must not trigger single-macOS-job gate"
        );

        // Negative 1: re-adding `macos-latest` to `llm-bench-unit-matrix` matrix.os.
        let matrix_macos = live_ci.replacen(
            "        os: [ubuntu-latest, windows-latest]",
            "        os: [ubuntu-latest, windows-latest, macos-latest]",
            1,
        );
        assert!(
            audit_ci_yaml_pins_and_matrix(&matrix_macos)
                .iter()
                .any(|v| v.contains("single-macOS-job invariant")
                    && v.contains("llm-bench-unit-matrix"))
        );

        // Negative 2: adding a separate job with scalar `runs-on: macOS-15`.
        let extra_scalar_macos = format!(
            "{live_ci}\n  extra-macos-job:\n    runs-on: macOS-15\n    permissions:\n      \
             contents: read\n    steps:\n      - run: echo hi\n"
        );
        assert!(
            audit_ci_yaml_pins_and_matrix(&extra_scalar_macos)
                .iter()
                .any(|v| v.contains("single-macOS-job invariant") && v.contains("extra-macos-job"))
        );

        // Negative 3: adding a separate job with array `runs-on: [self-hosted, macOS, ARM64]`.
        let extra_array_macos = format!(
            "{live_ci}\n  extra-array-macos:\n    runs-on: [self-hosted, macOS, ARM64]\n    \
             permissions:\n      contents: read\n    steps:\n      - run: echo hi\n"
        );
        assert!(
            audit_ci_yaml_pins_and_matrix(&extra_array_macos)
                .iter()
                .any(
                    |v| v.contains("single-macOS-job invariant") && v.contains("extra-array-macos")
                )
        );

        // Negative 4: adding macOS via `matrix.include` under another key.
        let extra_include_macos = format!(
            "{live_ci}\n  extra-include-macos:\n    strategy:\n      matrix:\n        \
             runner: [ubuntu-latest]\n        include:\n          - runner: macos-14\n    \
             runs-on: ${{{{ matrix.runner }}}}\n    permissions:\n      contents: read\n    \
             steps:\n      - run: echo hi\n"
        );
        assert!(
            audit_ci_yaml_pins_and_matrix(&extra_include_macos)
                .iter()
                .any(|v| v.contains("single-macOS-job invariant")
                    && v.contains("extra-include-macos"))
        );

        // Negative 5: renaming `macos-unified-check` breaks exact single-job identity.
        let renamed_macos = live_ci.replacen("  macos-unified-check:", "  macos-renamed:", 1);
        assert!(
            audit_ci_yaml_pins_and_matrix(&renamed_macos)
                .iter()
                .any(|v| v.contains("must remain the sole macOS runner job"))
        );

        // Negative 6: removing `macos-unified-check` Python llm_bench step.
        let (prefix, macos_rest) = live_ci
            .split_once("  macos-unified-check:")
            .expect("macos-unified-check must exist");
        let missing_macos_py_rest = macos_rest.replacen(
            "python3 -B -m unittest discover -s archive/eval/llm_bench -p \"test_*.py\" -v",
            "true",
            1,
        );
        assert_ne!(missing_macos_py_rest, macos_rest);
        let missing_macos_py = format!("{prefix}  macos-unified-check:{missing_macos_py_rest}");
        assert!(
            audit_ci_yaml_pins_and_matrix(&missing_macos_py)
                .iter()
                .any(|v| v.contains("macos-unified-check") && v.contains("missing macOS Python"))
        );

        // Negative 7: dropping `if:` from a Rust/C++ setup step inside `macos-unified-check`.
        let rust_step_guard = "      - name: Install Rust toolchain\n        \
            if: ${{ needs.changes.outputs.cpp == 'true' || needs.changes.outputs.rust == 'true' \
            || (github.event_name == 'push' && github.ref == 'refs/heads/main') \
            || github.event_name == 'workflow_dispatch' }}\n";
        let missing_rust_if_rest =
            macos_rest.replacen(rust_step_guard, "      - name: Install Rust toolchain\n", 1);
        assert_ne!(missing_rust_if_rest, macos_rest);
        let missing_rust_if = format!("{prefix}  macos-unified-check:{missing_rust_if_rest}");
        assert!(
            audit_ci_yaml_pins_and_matrix(&missing_rust_if)
                .iter()
                .any(|v| v.contains("Install Rust toolchain") && v.contains("missing a step-level"))
        );

        // Negative 8: leaking `schedule` into a Rust/C++ step `if:` inside `macos-unified-check`.
        let leaked_sched_guard = "      - name: Enable Rust caching (macOS unified)\n        \
            if: ${{ needs.changes.outputs.cpp == 'true' || needs.changes.outputs.rust == 'true' \
            || (github.event_name == 'push' && github.ref == 'refs/heads/main') \
            || github.event_name == 'workflow_dispatch' }}\n";
        let leaked_sched_rest = macos_rest.replacen(
            leaked_sched_guard,
            "      - name: Enable Rust caching (macOS unified)\n        \
             if: ${{ needs.changes.outputs.rust == 'true' || github.event_name == 'schedule' }}\n",
            1,
        );
        assert_ne!(leaked_sched_rest, macos_rest);
        let leaked_sched = format!("{prefix}  macos-unified-check:{leaked_sched_rest}");
        assert!(
            audit_ci_yaml_pins_and_matrix(&leaked_sched)
                .iter()
                .any(|v| v.contains("Enable Rust caching (macOS unified)")
                    && v.contains("exclude eval-only and schedule"))
        );

        // Negative 9: placing macOS Python `llm_bench` step after `Install Rust toolchain`.
        let py_step_block = concat!(
            "      - name: Run zero-pip Python llm_bench offline unit tests (macOS)\n",
            "        if: ${{ needs.changes.outputs.eval == 'true' || ",
            "(github.event_name == 'push' && github.ref == 'refs/heads/main') || ",
            "github.event_name == 'workflow_dispatch' || github.event_name == 'schedule' }}\n",
            "        run: |\n",
            "          python3 -B -m unittest discover -s archive/eval/llm_bench ",
            "-p \"test_*.py\" -v\n\n",
        );
        let rust_install_block = concat!(
            "      - name: Install Rust toolchain\n",
            "        if: ${{ needs.changes.outputs.cpp == 'true' || ",
            "needs.changes.outputs.rust == 'true' || ",
            "(github.event_name == 'push' && github.ref == 'refs/heads/main') || ",
            "github.event_name == 'workflow_dispatch' }}\n",
            "        uses: dtolnay/rust-toolchain@d915a31d3cb64096b97269d1c7dd6373c82e7d31 ",
            "# master\n",
            "        with:\n",
            "          toolchain: stable\n",
            "          components: rustfmt, clippy\n\n",
        );
        let swapped_pair = format!("{rust_install_block}{py_step_block}");
        let orig_pair = format!("{py_step_block}{rust_install_block}");
        let swapped_rest = macos_rest.replacen(&orig_pair, &swapped_pair, 1);
        assert_ne!(swapped_rest, macos_rest);
        let swapped_ci = format!("{prefix}  macos-unified-check:{swapped_rest}");
        assert!(
            audit_ci_yaml_pins_and_matrix(&swapped_ci)
                .iter()
                .any(|v| v.contains("must run before `Install Rust toolchain`"))
        );

        // Negative 10: dropping `schedule` from `macos-unified-check` job-level `if:`.
        let dropped_job_sched_rest =
            macos_rest.replacen(" || github.event_name == 'schedule')", ")", 1);
        assert_ne!(dropped_job_sched_rest, macos_rest);
        let dropped_job_sched = format!("{prefix}  macos-unified-check:{dropped_job_sched_rest}");
        assert!(
            audit_ci_yaml_pins_and_matrix(&dropped_job_sched)
                .iter()
                .any(|v| v.contains("macos-unified-check") && v.contains("job `if:`"))
        );

        // Negative 11: dropping `$LASTEXITCODE` guard on Windows `llm-bench-unit-matrix` step.
        let (py_prefix, py_rest) = live_ci
            .split_once("  llm-bench-unit-matrix:")
            .expect("llm-bench-unit-matrix must exist");
        let missing_win_ec_rest = py_rest.replacen(
            "          if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n",
            "",
            1,
        );
        assert_ne!(missing_win_ec_rest, py_rest);
        let missing_win_ec = format!("{py_prefix}  llm-bench-unit-matrix:{missing_win_ec_rest}");
        assert!(
            audit_ci_yaml_pins_and_matrix(&missing_win_ec)
                .iter()
                .any(|v| v.contains("llm-bench-unit-matrix") && v.contains("$LASTEXITCODE"))
        );
    }
}
