// name: xtask/src/ci_local.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Windows-native local CI orchestrator (`--ci-local`, `--ci-local --full`) and Git diff-driven
//! selective verifier (`--verify-diff [base_ref] [--dry-run]`).
//!
//! Avoids Windows `xtask.exe` self-lock collisions (`os error 5`) by running all `xtask` gates
//! in-process, passing `--exclude xtask` to workspace-wide child `cargo` invocations, and testing
//! `xtask` itself in a dedicated gitignored `target/xtask-self` directory.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use crate::cpp_check::{self, CppCheckMode};
use crate::envelope::{MIRI_NIGHTLY_TOOLCHAIN, SUB_MANIFESTS, SubManifestKind, WORKSPACE_CRATES};
use crate::fix::{self, FixMode};
use crate::gates;
use crate::render;
use crate::scanner::RepoTree;
use crate::verify_shadow;

/// Options controlling `cargo xtask --ci-local`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CiLocalOptions {
    /// Include 5x `zero_alloc`, 4-crate Strict Provenance Miri, and CMake/CTest FFI build.
    pub full: bool,
    /// Skip `cargo deny` checks (useful in offline environments without advisory-db access).
    pub skip_deny: bool,
    /// Include decoupled `archive/eval/candle_eval` deny, clippy, and test checks (also runs
    /// Release `liminika-bench` checks).
    pub eval: bool,
    /// Include Release `liminika-bench` (`tools/bench`) tests and `validate-packs` without
    /// running `candle_eval`.
    pub bench: bool,
    /// Also run CUDA Clippy on `archive/eval/candle_eval` (implies `--eval`).
    pub cuda: bool,
}

/// High-level change layers classified from `git diff --name-only`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiffImpact {
    /// Touched low-level `Lv.0..Lv.2`, `substrate/interpretation/ffi`, or `ffi/` C/C++ surface.
    pub core_low: bool,
    /// Touched `substrate/interpretation/{spec,codec,runtime}`, `platform/`, `apps/`, or `examples/`.
    pub runtime_platform_apps: bool,
    /// Touched `adapters/{projection,llm,shadow}`.
    pub adapters: bool,
    /// Touched `archive/eval/candle_eval`.
    pub eval: bool,
    /// Touched `tools/bench/`.
    pub bench: bool,
    /// Touched `fuzz/`.
    pub fuzz: bool,
    /// Touched `xtask/`, `.github/`, root `Cargo.toml`, `Cargo.lock`, or `deny.toml`.
    pub envelope_or_meta: bool,
    /// Touched Markdown documentation (`*.md`, `docs/`).
    pub docs: bool,
}

impl DiffImpact {
    /// Classifies a list of repository-relative POSIX file paths into affected verification layers.
    pub fn from_paths<S: AsRef<str>>(paths: &[S]) -> Self {
        let mut impact = Self::default();
        for raw in paths {
            let p = raw.as_ref().replace('\\', "/");
            if p.starts_with("substrate/abstraction/")
                || p.starts_with("substrate/interpretation/ffi/")
                || p.starts_with("ffi/")
            {
                impact.core_low = true;
            } else if p.starts_with("substrate/interpretation/")
                || p.starts_with("platform/")
                || p.starts_with("apps/")
                || p.starts_with("examples/")
            {
                impact.runtime_platform_apps = true;
            } else if p.starts_with("adapters/") {
                impact.adapters = true;
            } else if p.starts_with("archive/eval/candle_eval/") {
                impact.eval = true;
            } else if p.starts_with("tools/bench/") {
                impact.bench = true;
            } else if p.starts_with("fuzz/") {
                impact.fuzz = true;
            } else if p.starts_with("xtask/")
                || p.starts_with(".github/")
                || matches!(
                    p.as_str(),
                    "Cargo.toml" | "Cargo.lock" | "deny.toml" | ".gitignore"
                )
            {
                impact.envelope_or_meta = true;
            } else if p.ends_with(".md") || p.starts_with("docs/") || p.starts_with("archive/") {
                impact.docs = true;
            } else {
                impact.envelope_or_meta = true;
            }
        }
        impact
    }

    /// Returns deterministic labels of all affected layers.
    pub fn layer_labels(self) -> Vec<&'static str> {
        [
            (self.core_low, "core-low (liminal/kernel/core/ffi)"),
            (self.runtime_platform_apps, "runtime-platform-apps"),
            (self.adapters, "adapters (projection/llm/shadow)"),
            (self.eval, "eval (archive/eval/candle_eval)"),
            (self.bench, "bench (tools/bench)"),
            (self.fuzz, "fuzz"),
            (
                self.envelope_or_meta,
                "envelope-ci-meta (xtask/ci/manifests)",
            ),
            (self.docs, "docs"),
        ]
        .into_iter()
        .filter_map(|(flag, label)| flag.then_some(label))
        .collect()
    }

    /// Returns `true` when only Markdown docs changed (no Rust/C/manifest/CI changes).
    pub fn is_docs_only(self) -> bool {
        self.docs
            && !self.core_low
            && !self.runtime_platform_apps
            && !self.adapters
            && !self.eval
            && !self.bench
            && !self.fuzz
            && !self.envelope_or_meta
    }
}

pub(crate) struct StepResult {
    label: String,
    passed: bool,
    elapsed_secs: f64,
    detail: Option<String>,
}

pub(crate) fn cargo_bin() -> std::ffi::OsString {
    env::var_os("CARGO").unwrap_or_else(|| "cargo".into())
}

pub(crate) fn run_step<F>(results: &mut Vec<StepResult>, label: &str, f: F) -> bool
where
    F: FnOnce() -> Result<(), String>,
{
    let t0 = Instant::now();
    println!("[ci-local] ==> {label}");
    match f() {
        Ok(()) => {
            let secs = t0.elapsed().as_secs_f64();
            println!("[ci-local] [PASS] {label} ({secs:.2}s)");
            results.push(StepResult {
                label: label.to_string(),
                passed: true,
                elapsed_secs: secs,
                detail: None,
            });
            true
        }
        Err(err) => {
            let secs = t0.elapsed().as_secs_f64();
            eprintln!("[ci-local] [FAIL] {label} ({secs:.2}s): {err}");
            results.push(StepResult {
                label: label.to_string(),
                passed: false,
                elapsed_secs: secs,
                detail: Some(err),
            });
            false
        }
    }
}

pub(crate) fn run_cmd_capture_stdout(
    bin: &std::ffi::OsStr,
    args: &[&str],
    cwd: &Path,
    envs: &[(&str, &str)],
    remove_rustflags: bool,
) -> Result<String, String> {
    let mut cmd = Command::new(bin);
    cmd.args(args).current_dir(cwd);
    if remove_rustflags {
        cmd.env_remove("RUSTFLAGS");
    }
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    let output = cmd
        .output()
        .map_err(|e| format!("failed to launch `{}`: {e}", bin.to_string_lossy()))?;
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail: String = format!("{stdout}{stderr}")
            .lines()
            .rev()
            .take(25)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join("\n");
        return Err(format!("exit {:?}\n{tail}", output.status.code()));
    }
    Ok(stdout)
}

fn run_cmd_checked(
    bin: &std::ffi::OsStr,
    args: &[&str],
    cwd: &Path,
    envs: &[(&str, &str)],
    remove_rustflags: bool,
) -> Result<(), String> {
    run_cmd_capture_stdout(bin, args, cwd, envs, remove_rustflags).map(|_| ())
}

fn run_rust_bench_release_checks(root: &Path) -> Result<(), String> {
    run_cargo_line(
        root,
        "test --locked --release -p liminika-bench --all-targets",
        &[],
    )?;
    run_cargo_line(root, "test --locked --release -p liminika-bench --doc", &[])?;
    run_cargo_line(
        root,
        "run --locked --release -p liminika-bench -- validate-packs",
        &[],
    )
}

fn run_inprocess_envelope(root: &Path, results: &mut Vec<StepResult>) {
    run_step(results, "xtask --fix --check (in-process)", || {
        let summary = fix::run_fix(root, FixMode::Check)?;
        if summary.violations.is_empty() {
            Ok(())
        } else {
            Err(format!("{} LF/SPDX violation(s)", summary.violations.len()))
        }
    });
    run_step(results, "xtask --check-copyleft (in-process)", || {
        let v = gates::check_copyleft_keywords(root);
        if v.is_empty() {
            Ok(())
        } else {
            Err(format!("{} copyleft violation(s): {}", v.len(), v[0]))
        }
    });
    run_step(
        results,
        "xtask --check + map freshness (in-process)",
        || {
            let tree = RepoTree::scan(root)?;
            let mut v = gates::run_checks_with_tree(root, &tree);
            v.extend(render::check_all_generated_artifacts_freshness(root, &tree));
            if v.is_empty() {
                Ok(())
            } else {
                Err(format!("{} violation(s):\n  {}", v.len(), v.join("\n  ")))
            }
        },
    );
}

fn run_fmt_checks(root: &Path, include_isolated: bool, include_fuzz: bool) -> Result<(), String> {
    let cargo = cargo_bin();
    run_cmd_checked(&cargo, &["fmt", "--all", "--", "--check"], root, &[], false)?;
    if include_isolated {
        for sub in SUB_MANIFESTS {
            if sub.kind == SubManifestKind::IsolatedWorkspace
                && root.join(sub.manifest_rel).is_file()
            {
                run_cmd_checked(
                    &cargo,
                    &["fmt", "--manifest-path", sub.manifest_rel, "--", "--check"],
                    root,
                    &[],
                    false,
                )?;
            }
        }
    }
    if include_fuzz {
        let fuzz_dir = root.join("fuzz/fuzz_targets");
        if fuzz_dir.is_dir() {
            let mut files: Vec<String> = fs::read_dir(&fuzz_dir)
                .map_err(|e| format!("read fuzz/fuzz_targets: {e}"))?
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "rs"))
                .filter_map(|p| {
                    p.strip_prefix(root)
                        .ok()
                        .map(|rel| rel.to_string_lossy().replace('\\', "/"))
                })
                .collect();
            files.sort();
            if !files.is_empty() {
                let mut args: Vec<&str> = vec!["--edition", "2024", "--check"];
                let refs: Vec<&str> = files.iter().map(String::as_str).collect();
                args.extend(refs);
                run_cmd_checked(std::ffi::OsStr::new("rustfmt"), &args, root, &[], false)?;
            }
        }
    }
    Ok(())
}

fn run_deny_checks(root: &Path, include_eval: bool) -> Result<(), String> {
    run_cargo_line(
        root,
        "deny --locked check advisories bans licenses sources",
        &[],
    )?;
    for sub in SUB_MANIFESTS {
        if sub.kind == SubManifestKind::IsolatedWorkspace
            && (!sub.decoupled_eval || include_eval)
            && let Some(deny_rel) = sub.deny_toml_rel
            && root.join(deny_rel).is_file()
        {
            let line = format!(
                "deny --locked --manifest-path {} --config {deny_rel} check advisories bans licenses sources",
                sub.manifest_rel
            );
            run_cargo_line(root, &line, &[])?;
        }
    }
    Ok(())
}

fn run_no_std_and_wasm_checks(root: &Path) -> Result<(), String> {
    let cargo = cargo_bin();
    for spec in WORKSPACE_CRATES.iter().filter(|c| c.no_std) {
        let line = format!(
            "rustc --locked -p {} --no-default-features --lib --crate-type rlib -- -D warnings",
            spec.pkg_name
        );
        let args: Vec<&str> = line.split_ascii_whitespace().collect();
        run_cmd_checked(&cargo, &args, root, &[], true)?;
    }
    for spec in WORKSPACE_CRATES.iter().filter(|c| c.wasm_compatible) {
        let feat = if spec.no_std || spec.wasm_no_default_features {
            " --no-default-features"
        } else {
            ""
        };
        let line = format!(
            "rustc --locked --target wasm32-unknown-unknown -p {}{feat} --lib --crate-type rlib -- -D warnings",
            spec.pkg_name
        );
        let args: Vec<&str> = line.split_ascii_whitespace().collect();
        run_cmd_checked(&cargo, &args, root, &[], true)?;
        if spec.pkg_name == "liminika-shadow" {
            let min_line = "rustc --locked --target wasm32-unknown-unknown -p liminika-shadow \
                            --no-default-features --lib --crate-type rlib -- -D warnings";
            let min_args: Vec<&str> = min_line.split_ascii_whitespace().collect();
            run_cmd_checked(&cargo, &min_args, root, &[], true)?;
        }
        if spec.pkg_name == "liminika-kit" {
            let llm_line = "rustc --locked --target wasm32-unknown-unknown -p liminika-kit \
                            --no-default-features --features llm --lib --crate-type rlib -- -D warnings";
            let llm_args: Vec<&str> = llm_line.split_ascii_whitespace().collect();
            run_cmd_checked(&cargo, &llm_args, root, &[], true)?;
        }
    }
    Ok(())
}

fn run_full_deep_checks(root: &Path, results: &mut Vec<StepResult>) {
    let cargo = cargo_bin();
    run_step(
        results,
        "5x consecutive zero_alloc (kernel/core/ffi/runtime)",
        || {
            for run_idx in 1..=5 {
                for (pkg, test_name) in [
                    ("liminika-kernel", "zero_alloc"),
                    ("liminika-core", "zero_alloc_and_bench"),
                    ("liminika-ffi", "zero_alloc"),
                    ("liminika-runtime", "zero_alloc"),
                ] {
                    run_cmd_checked(
                        &cargo,
                        &["test", "--locked", "-p", pkg, "--test", test_name],
                        root,
                        &[],
                        false,
                    )
                    .map_err(|e| format!("run {run_idx}/5 {pkg}::{test_name}: {e}"))?;
                }
            }
            Ok(())
        },
    );

    run_step(
        results,
        "4-crate Strict Provenance Miri (liminal/kernel/core/ffi)",
        || {
            let miri_sysroot = root
                .join("target/miri-sysroot")
                .to_string_lossy()
                .into_owned();
            let tc_flag = format!("+{MIRI_NIGHTLY_TOOLCHAIN}");
            let mut args: Vec<&str> = vec![tc_flag.as_str()];
            args.extend(
                "miri test --locked -p liminika-liminal -p liminika-kernel -p liminika-core \
                 -p liminika-ffi --lib --tests"
                    .split_ascii_whitespace(),
            );
            run_cmd_checked(
                &cargo,
                &args,
                root,
                &[
                    (
                        "MIRIFLAGS",
                        "-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance",
                    ),
                    ("MIRI_SYSROOT", miri_sysroot.as_str()),
                ],
                true,
            )
        },
    );

    run_step(results, "C11/C++20 header checks + CMake/CTest FFI", || {
        cpp_check::run_cpp_checks(root, CppCheckMode::Native)?;
        run_cargo_line(root, "build --locked --release -p liminika-ffi", &[])?;
        let build_str = root
            .join("target/ci-local-ffi-build")
            .to_string_lossy()
            .into_owned();
        let mut cmake_args = vec!["-B", build_str.as_str(), "-S", "ffi"];
        if cfg!(windows) {
            cmake_args.extend([
                "-G",
                "NMake Makefiles",
                "-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded",
                "-DCMAKE_POLICY_DEFAULT_CMP0141=NEW",
            ]);
        }
        cmake_args.extend(["-DCMAKE_BUILD_TYPE=Release", "-DLMNK_TEST_SHARED=ON"]);
        run_cmd_checked(std::ffi::OsStr::new("cmake"), &cmake_args, root, &[], false)?;
        run_cmd_checked(
            std::ffi::OsStr::new("cmake"),
            &["--build", &build_str, "--config", "Release"],
            root,
            &[],
            false,
        )?;
        run_cmd_checked(
            std::ffi::OsStr::new("ctest"),
            &[
                "--test-dir",
                &build_str,
                "-C",
                "Release",
                "--output-on-failure",
                "--no-tests=error",
            ],
            root,
            &[],
            false,
        )
    });
}

pub(crate) fn print_summary(results: &[StepResult], wall_secs: f64) -> Result<(), String> {
    println!("\n=== Local CI Summary ({wall_secs:.2}s total) ===");
    let mut failed = 0usize;
    for r in results {
        let status = if r.passed { "PASS" } else { "FAIL" };
        println!("  [{status}] {:58} {:6.2}s", r.label, r.elapsed_secs);
        if !r.passed {
            failed += 1;
        }
    }
    if failed > 0 {
        let details: Vec<String> = results
            .iter()
            .filter(|r| !r.passed)
            .map(|r| format!("{}: {}", r.label, r.detail.as_deref().unwrap_or("failed")))
            .collect();
        Err(format!(
            "{failed} local CI step(s) failed:\n  {}",
            details.join("\n  ")
        ))
    } else {
        println!(
            "All {} local CI step(s) passed ({wall_secs:.2}s).",
            results.len()
        );
        Ok(())
    }
}

/// Executes the `< 10 s` Fast Inner Loop (`--fast`): in-process LF/SPDX/copyleft/envelope/map
/// checks, workspace `cargo fmt --check`, and `cargo check` across root workspace crates.
pub fn run_fast_inner_loop(root: &Path) -> Result<(), String> {
    let t_start = Instant::now();
    let mut results = Vec::new();

    run_inprocess_envelope(root, &mut results);
    run_step(&mut results, "cargo fmt --all --check", || {
        run_fmt_checks(root, false, false)
    });
    run_step(&mut results, "cargo check workspace (excl. xtask)", || {
        run_cargo_line(
            root,
            "check --locked --workspace --exclude xtask --all-targets --all-features",
            &[],
        )
    });

    print_summary(&results, t_start.elapsed().as_secs_f64())
}

fn run_cargo_cmd(root: &Path, args: &[&str], envs: &[(&str, &str)]) -> Result<(), String> {
    let cargo = cargo_bin();
    run_cmd_checked(&cargo, args, root, envs, false)
}

pub(crate) fn run_cargo_line(root: &Path, line: &str, envs: &[(&str, &str)]) -> Result<(), String> {
    let args: Vec<&str> = line.split_ascii_whitespace().collect();
    run_cargo_cmd(root, &args, envs)
}

fn run_workspace_clippy_core(root: &Path, include_xtask: bool) -> Result<(), String> {
    let mut lines = vec![
        "clippy --locked --workspace --exclude xtask --all-targets --all-features -- -D warnings",
        "clippy --locked -p liminika-shadow --no-default-features --all-targets -- -D warnings",
        "clippy --locked -p liminika-llm --no-default-features --all-targets -- -D warnings",
        "clippy --locked -p liminika-llama --no-default-features --all-targets -- -D warnings",
        "clippy --locked -p liminika-kit --no-default-features --all-targets -- -D warnings",
        "clippy --locked -p liminika-kit --no-default-features --features crypto --all-targets -- -D warnings",
        "clippy --locked -p liminika-kit --no-default-features --features fs --all-targets -- -D warnings",
        "clippy --locked -p liminika-kit --no-default-features --features process --all-targets -- -D warnings",
        "clippy --locked -p liminika-kit --no-default-features --features serve --all-targets -- -D warnings",
        "clippy --locked -p liminika-kit --no-default-features --features native --all-targets -- -D warnings",
        "clippy --locked -p liminika-kit --no-default-features --features llm --all-targets -- -D warnings",
    ];
    if include_xtask {
        lines.push(
            "clippy --locked -p xtask --all-targets --target-dir target/xtask-self -- -D warnings",
        );
    }
    for line in lines {
        run_cargo_line(root, line, &[])?;
    }
    Ok(())
}

fn run_workspace_tests_core(root: &Path, include_doc_and_xtask: bool) -> Result<(), String> {
    let mut lines = vec!["test --locked --workspace --exclude xtask --all-targets --all-features"];
    if include_doc_and_xtask {
        lines.push("test --locked --workspace --exclude xtask --doc --all-features");
    }
    lines.extend([
        "test --locked -p liminika-shadow --no-default-features",
        "test --locked -p liminika-llm --no-default-features",
        "test --locked -p liminika-llama --no-default-features",
        "test --locked -p liminika-kit --no-default-features",
        "test --locked -p liminika-kit --no-default-features --features crypto",
        "test --locked -p liminika-kit --no-default-features --features fs",
        "test --locked -p liminika-kit --no-default-features --features process",
        "test --locked -p liminika-kit --no-default-features --features serve",
        "test --locked -p liminika-kit --no-default-features --features native",
        "test --locked -p liminika-kit --no-default-features --features llm",
    ]);
    if include_doc_and_xtask {
        lines.push("test --locked -p xtask --target-dir target/xtask-self");
    }
    for line in lines {
        run_cargo_line(root, line, &[])?;
    }
    Ok(())
}

fn collect_git_lines(root: &Path, args: &[&str], set: &mut BTreeSet<String>) -> Result<(), String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .map_err(|e| format!("failed to run git {}: {e}", args.join(" ")))?;
    if !out.status.success() {
        return Err(format!(
            "git {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            set.insert(trimmed.replace('\\', "/"));
        }
    }
    Ok(())
}

/// Executes the Windows-native local CI suite (`--ci-local` / `--ci-local --full`).
pub fn run_ci_local(root: &Path, opts: CiLocalOptions) -> Result<(), String> {
    let t_start = Instant::now();
    let include_eval = opts.eval || opts.cuda;
    let mut results = Vec::new();

    run_inprocess_envelope(root, &mut results);

    run_step(
        &mut results,
        "cargo fmt + isolated workspaces + fuzz rustfmt",
        || run_fmt_checks(root, include_eval, true),
    );

    if !opts.skip_deny {
        run_step(
            &mut results,
            if include_eval {
                "cargo deny (root + decoupled eval)"
            } else {
                "cargo deny (root workspace)"
            },
            || run_deny_checks(root, include_eval),
        );
    } else {
        println!("[ci-local] [SKIP] cargo deny (--skip-deny)");
    }

    run_step(&mut results, "#![no_std] (3) + wasm32 (11) builds", || {
        run_no_std_and_wasm_checks(root)
    });

    run_step(
        &mut results,
        "clippy workspace (excl. xtask), shadow/llm/kit minimal, xtask-self",
        || {
            run_workspace_clippy_core(root, true)?;
            for sub in SUB_MANIFESTS {
                if sub.kind != SubManifestKind::IsolatedWorkspace
                    || (sub.decoupled_eval && !include_eval)
                {
                    continue;
                }
                let clippy = format!(
                    "clippy --locked --manifest-path {} --all-targets -- -D warnings",
                    sub.manifest_rel
                );
                run_cargo_line(root, &clippy, &[])?;
                if opts.cuda && sub.dir == "archive/eval/candle_eval" {
                    let cuda = format!(
                        "clippy --locked --manifest-path {} --features cuda --all-targets -- -D warnings",
                        sub.manifest_rel
                    );
                    run_cargo_line(root, &cuda, &[])?;
                }
            }
            Ok(())
        },
    );

    run_step(
        &mut results,
        "rustdoc -D warnings (workspace + shadow/llm/kit minimal + xtask)",
        || {
            let doc_env = &[("RUSTDOCFLAGS", "-D warnings")];
            for line in [
                "doc --locked --no-deps --workspace --exclude xtask --all-features -j 1",
                "doc --locked --no-deps -p liminika-shadow --no-default-features -j 1",
                "doc --locked --no-deps -p liminika-llm --no-default-features -j 1",
                "doc --locked --no-deps -p liminika-llama --no-default-features -j 1",
                "doc --locked --no-deps -p liminika-kit --no-default-features -j 1",
                "doc --locked --no-deps -p liminika-kit --no-default-features --features serve -j 1",
                "doc --locked --no-deps -p liminika-kit --no-default-features --features native -j 1",
                "doc --locked --no-deps -p liminika-kit --no-default-features --features llm -j 1",
                "doc --locked --no-deps -p xtask --target-dir target/xtask-self -j 1",
            ] {
                run_cargo_line(root, line, doc_env)?;
            }
            for sub in SUB_MANIFESTS {
                if sub.kind == SubManifestKind::IsolatedWorkspace
                    && sub.run_rustdoc
                    && (!sub.decoupled_eval || include_eval)
                {
                    let line = format!(
                        "doc --locked --no-deps --manifest-path {} -j 1",
                        sub.manifest_rel
                    );
                    run_cargo_line(root, &line, doc_env)?;
                }
            }
            Ok(())
        },
    );

    run_step(
        &mut results,
        "cargo test workspace (excl. xtask), doc, shadow/llm/kit minimal, xtask-self",
        || {
            run_workspace_tests_core(root, true)?;
            for sub in SUB_MANIFESTS {
                if sub.kind != SubManifestKind::IsolatedWorkspace
                    || (sub.decoupled_eval && !include_eval)
                {
                    continue;
                }
                let mut args = vec!["test", "--locked", "--manifest-path", sub.manifest_rel];
                args.extend_from_slice(sub.test_args);
                run_cargo_cmd(root, &args, &[])?;
                if sub.run_doctests {
                    let line = format!("test --locked --manifest-path {} --doc", sub.manifest_rel);
                    run_cargo_line(root, &line, &[])?;
                }
            }
            Ok(())
        },
    );

    if opts.bench || include_eval {
        run_step(
            &mut results,
            "liminika-bench --release tests + validate-packs",
            || run_rust_bench_release_checks(root),
        );
    }

    verify_shadow::run_verify_shadow_steps(root, &mut results);

    if opts.full {
        run_full_deep_checks(root, &mut results);
    }

    print_summary(&results, t_start.elapsed().as_secs_f64())
}

fn collect_git_changed_paths(
    root: &Path,
    base_ref: Option<&str>,
) -> Result<(String, Vec<String>), String> {
    let mut set = BTreeSet::new();
    let label = if let Some(base) = base_ref {
        let range = format!("{base}...HEAD");
        collect_git_lines(root, &["diff", "--name-only", &range], &mut set)?;
        let _ = collect_git_lines(root, &["diff", "--name-only", "HEAD"], &mut set);
        format!("{range} + working tree")
    } else {
        let _ = collect_git_lines(root, &["diff", "--name-only", "HEAD"], &mut set);
        let _ = collect_git_lines(
            root,
            &["ls-files", "--others", "--exclude-standard"],
            &mut set,
        );
        if !set.is_empty() {
            "working tree vs HEAD".to_string()
        } else {
            collect_git_lines(root, &["diff", "--name-only", "HEAD~1..HEAD"], &mut set)?;
            "HEAD~1..HEAD (working tree clean)".to_string()
        }
    };
    Ok((label, set.into_iter().collect()))
}

/// Selects deterministic verification step labels for a given [`DiffImpact`].
pub fn plan_steps_for_impact(impact: DiffImpact) -> Vec<&'static str> {
    let mut plan = vec!["xtask --fix --check", "xtask --check + map freshness"];
    if impact.is_docs_only() {
        return plan;
    }
    if impact.envelope_or_meta {
        plan.push("full fast --ci-local");
        return plan;
    }
    plan.push("cargo fmt --check");
    if impact.core_low {
        plan.push("no_std (3) + wasm32 (11)");
        plan.push("clippy workspace (excl. xtask) + shadow/llm/llama/kit minimal");
        plan.push("test workspace (excl. xtask) + shadow/llm/llama/kit minimal");
        plan.push("deep: zero_alloc + Miri + C-ABI CTest (run `--ci-local --full`)");
    } else if impact.runtime_platform_apps || impact.adapters {
        plan.push("no_std (3) + wasm32 (11)");
        plan.push("clippy workspace (excl. xtask) + shadow/llm/llama/kit minimal");
        plan.push("test workspace (excl. xtask) + shadow/llm/llama/kit minimal");
    }
    if impact.eval {
        plan.push("archive/eval/candle_eval clippy + offline tests");
    }
    if impact.bench {
        plan.push("tools/bench liminika-bench clippy + debug/release tests + validate-packs");
    }
    if impact.fuzz {
        plan.push("fuzz rustfmt --edition 2024 --check");
    }
    plan
}

/// Runs Git diff-driven selective verification (`cargo xtask --verify-diff [base_ref] [--dry-run]`).
pub fn run_verify_diff(
    root: &Path,
    base_ref: Option<&str>,
    dry_run: bool,
    opts: CiLocalOptions,
) -> Result<(), String> {
    let (range_label, changed) = collect_git_changed_paths(root, base_ref)?;
    let impact = DiffImpact::from_paths(&changed);
    let plan = plan_steps_for_impact(impact);

    println!("=== Diff Verification Plan ({range_label}) ===");
    println!("Changed files ({}):", changed.len());
    for f in changed.iter().take(30) {
        println!("  {f}");
    }
    if changed.len() > 30 {
        println!("  ... (+{} more)", changed.len() - 30);
    }
    println!("Detected layers: {}", impact.layer_labels().join(", "));
    println!("Selected verification steps:");
    for step in &plan {
        println!("  - {step}");
    }

    if dry_run {
        println!("[verify-diff] --dry-run enabled; no commands executed.");
        return Ok(());
    }

    if impact.envelope_or_meta {
        let mut merged = opts;
        merged.bench |= impact.bench;
        merged.eval |= impact.eval;
        return run_ci_local(root, merged);
    }

    let t_start = Instant::now();
    let mut results = Vec::new();
    run_inprocess_envelope(root, &mut results);

    if impact.is_docs_only() {
        return print_summary(&results, t_start.elapsed().as_secs_f64());
    }

    run_step(&mut results, "cargo fmt --check", || {
        run_fmt_checks(root, impact.eval, impact.fuzz)
    });

    if impact.core_low || impact.runtime_platform_apps || impact.adapters {
        run_step(&mut results, "#![no_std] (3) + wasm32 (11) builds", || {
            run_no_std_and_wasm_checks(root)
        });
        run_step(
            &mut results,
            "clippy workspace (excl. xtask) + shadow/llm/kit minimal",
            || run_workspace_clippy_core(root, false),
        );
        run_step(
            &mut results,
            "test workspace (excl. xtask) + shadow/llm/kit minimal",
            || run_workspace_tests_core(root, false),
        );
    }

    if impact.eval {
        run_step(
            &mut results,
            "archive/eval/candle_eval clippy + offline tests",
            || {
                run_cargo_line(
                    root,
                    "clippy --locked --manifest-path archive/eval/candle_eval/Cargo.toml --all-targets -- -D warnings",
                    &[],
                )?;
                run_cargo_line(
                    root,
                    "test --locked --manifest-path archive/eval/candle_eval/Cargo.toml --lib --bins",
                    &[],
                )
            },
        );
    }

    if impact.bench {
        run_step(
            &mut results,
            "tools/bench liminika-bench clippy + debug/release tests + validate-packs",
            || {
                run_cargo_line(
                    root,
                    "clippy --locked -p liminika-bench --all-targets -- -D warnings",
                    &[],
                )?;
                run_cargo_line(root, "test --locked -p liminika-bench --all-targets", &[])?;
                run_rust_bench_release_checks(root)
            },
        );
    }

    if impact.core_low && opts.full {
        run_full_deep_checks(root, &mut results);
    }

    print_summary(&results, t_start.elapsed().as_secs_f64())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_impact_classifies_docs_eval_core_and_envelope_changes() {
        let docs = DiffImpact::from_paths(&["README.md", "docs/guides/testing.md"]);
        assert!(docs.is_docs_only());
        assert_eq!(
            plan_steps_for_impact(docs),
            vec!["xtask --fix --check", "xtask --check + map freshness"]
        );

        let eval_only = DiffImpact::from_paths(&["archive/eval/candle_eval/src/report.rs"]);
        assert!(
            eval_only.eval && !eval_only.bench && !eval_only.core_low && !eval_only.is_docs_only()
        );
        assert!(
            plan_steps_for_impact(eval_only)
                .iter()
                .any(|s| s.contains("archive/eval/candle_eval"))
        );

        let bench_only = DiffImpact::from_paths(&["tools/bench/src/runner.rs"]);
        assert!(
            bench_only.bench
                && !bench_only.eval
                && !bench_only.core_low
                && !bench_only.is_docs_only()
        );
        assert!(
            plan_steps_for_impact(bench_only)
                .iter()
                .any(|s| s.contains("tools/bench"))
        );

        let core_change =
            DiffImpact::from_paths(&["substrate/abstraction/liminal/src/invariants.rs"]);
        assert!(core_change.core_low);
        let core_plan = plan_steps_for_impact(core_change);
        assert!(core_plan.iter().any(|s| s.contains("Miri")));
        assert!(
            core_plan
                .iter()
                .any(|s| s.contains("llm/llama/kit minimal"))
        );

        let kit_change = DiffImpact::from_paths(&["apps/liminika/kit/src/lib.rs"]);
        assert!(kit_change.runtime_platform_apps);
        assert!(
            plan_steps_for_impact(kit_change)
                .iter()
                .any(|s| s.contains("llm/llama/kit minimal"))
        );

        let combined = DiffImpact::from_paths(&[
            "substrate/abstraction/liminal/src/invariants.rs",
            "tools/bench/src/runner.rs",
            "archive/eval/candle_eval/src/report.rs",
            "fuzz/fuzz_targets/lmnk_spec.rs",
        ]);
        let combined_plan = plan_steps_for_impact(combined);
        assert!(combined_plan.iter().any(|s| s.contains("Miri")));
        assert!(combined_plan.iter().any(|s| s.contains("tools/bench")));
        assert!(
            combined_plan
                .iter()
                .any(|s| s.contains("archive/eval/candle_eval"))
        );
        assert!(combined_plan.iter().any(|s| s.contains("fuzz rustfmt")));

        let meta_change = DiffImpact::from_paths(&["xtask/src/main.rs"]);
        assert!(meta_change.envelope_or_meta);
        assert!(
            plan_steps_for_impact(meta_change)
                .iter()
                .any(|s| s.contains("--ci-local"))
        );
    }
}
