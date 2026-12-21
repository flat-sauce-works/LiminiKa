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
use crate::envelope::{SUB_MANIFESTS, SubManifestKind, WORKSPACE_CRATES};
use crate::fix::{self, FixMode};
use crate::gates;
use crate::render;
use crate::scanner::RepoTree;

/// Options controlling `cargo xtask --ci-local`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CiLocalOptions {
    /// Include 5x `zero_alloc`, 4-crate Strict Provenance Miri, and CMake/CTest FFI build.
    pub full: bool,
    /// Skip `cargo deny` checks (useful in offline environments without advisory-db access).
    pub skip_deny: bool,
    /// Include decoupled `archive/eval/candle_eval` deny, clippy, and test checks.
    pub eval: bool,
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
    /// Touched `adapters/{projection,llm}`.
    pub adapters: bool,
    /// Touched `archive/eval/candle_eval`.
    pub eval: bool,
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
        let mut out = Vec::new();
        if self.core_low {
            out.push("core-low (liminal/kernel/core/ffi)");
        }
        if self.runtime_platform_apps {
            out.push("runtime-platform-apps");
        }
        if self.adapters {
            out.push("adapters (projection/llm)");
        }
        if self.eval {
            out.push("eval (archive/eval/candle_eval)");
        }
        if self.fuzz {
            out.push("fuzz");
        }
        if self.envelope_or_meta {
            out.push("envelope-ci-meta (xtask/ci/manifests)");
        }
        if self.docs {
            out.push("docs");
        }
        out
    }

    /// Returns `true` when only Markdown docs changed (no Rust/C/manifest/CI changes).
    pub fn is_docs_only(self) -> bool {
        self.docs
            && !self.core_low
            && !self.runtime_platform_apps
            && !self.adapters
            && !self.eval
            && !self.fuzz
            && !self.envelope_or_meta
    }
}

struct StepResult {
    label: String,
    passed: bool,
    elapsed_secs: f64,
    detail: Option<String>,
}

fn cargo_bin() -> std::ffi::OsString {
    env::var_os("CARGO").unwrap_or_else(|| "cargo".into())
}

fn run_step<F>(results: &mut Vec<StepResult>, label: &str, f: F) -> bool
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

fn run_cmd_checked(
    bin: &std::ffi::OsStr,
    args: &[&str],
    cwd: &Path,
    envs: &[(&str, &str)],
    remove_rustflags: bool,
) -> Result<(), String> {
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
    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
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
    Ok(())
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
            v.extend(render::check_architecture_map_freshness_with_tree(
                root, &tree,
            ));
            v.extend(render::check_verification_map_freshness(root));
            v.extend(render::check_excision_map_freshness(root));
            v.extend(render::check_boundary_cell_map_freshness(root));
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
    let cargo = cargo_bin();
    run_cmd_checked(
        &cargo,
        &[
            "deny",
            "--locked",
            "check",
            "advisories",
            "bans",
            "licenses",
            "sources",
        ],
        root,
        &[],
        false,
    )?;
    for sub in SUB_MANIFESTS {
        if sub.kind != SubManifestKind::IsolatedWorkspace || (sub.decoupled_eval && !include_eval) {
            continue;
        }
        if let Some(deny_rel) = sub.deny_toml_rel
            && root.join(deny_rel).is_file()
        {
            run_cmd_checked(
                &cargo,
                &[
                    "deny",
                    "--locked",
                    "--manifest-path",
                    sub.manifest_rel,
                    "--config",
                    deny_rel,
                    "check",
                    "advisories",
                    "bans",
                    "licenses",
                    "sources",
                ],
                root,
                &[],
                false,
            )?;
        }
    }
    Ok(())
}

fn run_no_std_and_wasm_checks(root: &Path) -> Result<(), String> {
    let cargo = cargo_bin();
    for spec in WORKSPACE_CRATES.iter().filter(|c| c.no_std) {
        run_cmd_checked(
            &cargo,
            &[
                "rustc",
                "--locked",
                "-p",
                spec.pkg_name,
                "--no-default-features",
                "--lib",
                "--crate-type",
                "rlib",
                "--",
                "-D",
                "warnings",
            ],
            root,
            &[],
            true,
        )?;
    }
    for spec in WORKSPACE_CRATES.iter().filter(|c| c.wasm_compatible) {
        let mut args = vec![
            "rustc",
            "--locked",
            "--target",
            "wasm32-unknown-unknown",
            "-p",
            spec.pkg_name,
        ];
        if spec.no_std {
            args.push("--no-default-features");
        }
        args.extend(["--lib", "--crate-type", "rlib", "--", "-D", "warnings"]);
        run_cmd_checked(&cargo, &args, root, &[], true)?;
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
            let miri_sysroot = root.join("target/miri-sysroot");
            let miri_sysroot_str = miri_sysroot.to_string_lossy().into_owned();
            run_cmd_checked(
                &cargo,
                &[
                    "+nightly-2026-11-20",
                    "miri",
                    "test",
                    "--locked",
                    "-p",
                    "liminika-liminal",
                    "-p",
                    "liminika-kernel",
                    "-p",
                    "liminika-core",
                    "-p",
                    "liminika-ffi",
                    "--lib",
                    "--tests",
                ],
                root,
                &[
                    (
                        "MIRIFLAGS",
                        "-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance",
                    ),
                    ("MIRI_SYSROOT", miri_sysroot_str.as_str()),
                ],
                true,
            )
        },
    );

    run_step(results, "C11/C++20 header checks + CMake/CTest FFI", || {
        cpp_check::run_cpp_checks(root, CppCheckMode::Native)?;
        run_cmd_checked(
            &cargo,
            &["build", "--locked", "--release", "-p", "liminika-ffi"],
            root,
            &[],
            false,
        )?;
        let build_dir = root.join("target/ci-local-ffi-build");
        let build_str = build_dir.to_string_lossy().into_owned();
        let mut cmake_args = vec!["-B", build_str.as_str(), "-S", "ffi"];
        if cfg!(windows) {
            cmake_args.push("-G");
            cmake_args.push("NMake Makefiles");
            cmake_args.push("-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded");
            cmake_args.push("-DCMAKE_POLICY_DEFAULT_CMP0141=NEW");
        }
        cmake_args.push("-DCMAKE_BUILD_TYPE=Release");
        cmake_args.push("-DLMNK_TEST_SHARED=ON");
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
        )?;
        Ok(())
    });
}

fn print_summary(results: &[StepResult], wall_secs: f64) -> Result<(), String> {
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
    let cargo = cargo_bin();
    let mut results = Vec::new();

    run_inprocess_envelope(root, &mut results);
    run_step(&mut results, "cargo fmt --all --check", || {
        run_fmt_checks(root, false, false)
    });
    run_step(&mut results, "cargo check workspace (excl. xtask)", || {
        run_cmd_checked(
            &cargo,
            &[
                "check",
                "--locked",
                "--workspace",
                "--exclude",
                "xtask",
                "--all-targets",
                "--all-features",
            ],
            root,
            &[],
            false,
        )
    });

    print_summary(&results, t_start.elapsed().as_secs_f64())
}

/// Executes the Windows-native local CI suite (`--ci-local` / `--ci-local --full`).
pub fn run_ci_local(root: &Path, opts: CiLocalOptions) -> Result<(), String> {
    let t_start = Instant::now();
    let cargo = cargo_bin();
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

    run_step(&mut results, "#![no_std] (3) + wasm32 (8) builds", || {
        run_no_std_and_wasm_checks(root)
    });

    run_step(
        &mut results,
        "clippy workspace (excl. xtask), llm minimal, xtask-self",
        || {
            run_cmd_checked(
                &cargo,
                &[
                    "clippy",
                    "--locked",
                    "--workspace",
                    "--exclude",
                    "xtask",
                    "--all-targets",
                    "--all-features",
                    "--",
                    "-D",
                    "warnings",
                ],
                root,
                &[],
                false,
            )?;
            run_cmd_checked(
                &cargo,
                &[
                    "clippy",
                    "--locked",
                    "-p",
                    "liminika-llm",
                    "--no-default-features",
                    "--all-targets",
                    "--",
                    "-D",
                    "warnings",
                ],
                root,
                &[],
                false,
            )?;
            run_cmd_checked(
                &cargo,
                &[
                    "clippy",
                    "--locked",
                    "-p",
                    "liminika-kit",
                    "--no-default-features",
                    "--all-targets",
                    "--",
                    "-D",
                    "warnings",
                ],
                root,
                &[],
                false,
            )?;
            run_cmd_checked(
                &cargo,
                &[
                    "clippy",
                    "--locked",
                    "-p",
                    "xtask",
                    "--all-targets",
                    "--target-dir",
                    "target/xtask-self",
                    "--",
                    "-D",
                    "warnings",
                ],
                root,
                &[],
                false,
            )?;
            for sub in SUB_MANIFESTS {
                if sub.kind != SubManifestKind::IsolatedWorkspace
                    || (sub.decoupled_eval && !include_eval)
                {
                    continue;
                }
                run_cmd_checked(
                    &cargo,
                    &[
                        "clippy",
                        "--locked",
                        "--manifest-path",
                        sub.manifest_rel,
                        "--all-targets",
                        "--",
                        "-D",
                        "warnings",
                    ],
                    root,
                    &[],
                    false,
                )?;
                if opts.cuda && sub.dir == "archive/eval/candle_eval" {
                    run_cmd_checked(
                        &cargo,
                        &[
                            "clippy",
                            "--locked",
                            "--manifest-path",
                            sub.manifest_rel,
                            "--features",
                            "cuda",
                            "--all-targets",
                            "--",
                            "-D",
                            "warnings",
                        ],
                        root,
                        &[],
                        false,
                    )?;
                }
            }
            Ok(())
        },
    );

    run_step(
        &mut results,
        "rustdoc -D warnings (workspace + llm minimal)",
        || {
            run_cmd_checked(
                &cargo,
                &[
                    "doc",
                    "--locked",
                    "--no-deps",
                    "--workspace",
                    "--exclude",
                    "xtask",
                    "--all-features",
                    "-j",
                    "1",
                ],
                root,
                &[("RUSTDOCFLAGS", "-D warnings")],
                false,
            )?;
            run_cmd_checked(
                &cargo,
                &[
                    "doc",
                    "--locked",
                    "--no-deps",
                    "-p",
                    "liminika-llm",
                    "--no-default-features",
                    "-j",
                    "1",
                ],
                root,
                &[("RUSTDOCFLAGS", "-D warnings")],
                false,
            )?;
            run_cmd_checked(
                &cargo,
                &[
                    "doc",
                    "--locked",
                    "--no-deps",
                    "-p",
                    "liminika-kit",
                    "--no-default-features",
                    "-j",
                    "1",
                ],
                root,
                &[("RUSTDOCFLAGS", "-D warnings")],
                false,
            )?;
            for sub in SUB_MANIFESTS {
                if sub.kind == SubManifestKind::IsolatedWorkspace
                    && sub.run_rustdoc
                    && (!sub.decoupled_eval || include_eval)
                {
                    run_cmd_checked(
                        &cargo,
                        &[
                            "doc",
                            "--locked",
                            "--no-deps",
                            "--manifest-path",
                            sub.manifest_rel,
                            "-j",
                            "1",
                        ],
                        root,
                        &[("RUSTDOCFLAGS", "-D warnings")],
                        false,
                    )?;
                }
            }
            Ok(())
        },
    );

    run_step(
        &mut results,
        "cargo test workspace (excl. xtask), doc, llm minimal, xtask-self",
        || {
            run_cmd_checked(
                &cargo,
                &[
                    "test",
                    "--locked",
                    "--workspace",
                    "--exclude",
                    "xtask",
                    "--all-targets",
                    "--all-features",
                ],
                root,
                &[],
                false,
            )?;
            run_cmd_checked(
                &cargo,
                &[
                    "test",
                    "--locked",
                    "--workspace",
                    "--exclude",
                    "xtask",
                    "--doc",
                    "--all-features",
                ],
                root,
                &[],
                false,
            )?;
            run_cmd_checked(
                &cargo,
                &[
                    "test",
                    "--locked",
                    "-p",
                    "liminika-llm",
                    "--no-default-features",
                ],
                root,
                &[],
                false,
            )?;
            run_cmd_checked(
                &cargo,
                &[
                    "test",
                    "--locked",
                    "-p",
                    "liminika-kit",
                    "--no-default-features",
                ],
                root,
                &[],
                false,
            )?;
            run_cmd_checked(
                &cargo,
                &[
                    "test",
                    "--locked",
                    "-p",
                    "xtask",
                    "--target-dir",
                    "target/xtask-self",
                ],
                root,
                &[],
                false,
            )?;
            for sub in SUB_MANIFESTS {
                if sub.kind != SubManifestKind::IsolatedWorkspace
                    || (sub.decoupled_eval && !include_eval)
                {
                    continue;
                }
                let mut args = vec!["test", "--locked", "--manifest-path", sub.manifest_rel];
                args.extend_from_slice(sub.test_args);
                run_cmd_checked(&cargo, &args, root, &[], false)?;
                if sub.run_doctests {
                    run_cmd_checked(
                        &cargo,
                        &[
                            "test",
                            "--locked",
                            "--manifest-path",
                            sub.manifest_rel,
                            "--doc",
                        ],
                        root,
                        &[],
                        false,
                    )?;
                }
            }
            Ok(())
        },
    );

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
        let out = Command::new("git")
            .args(["diff", "--name-only", &range])
            .current_dir(root)
            .output()
            .map_err(|e| format!("failed to run git diff {range}: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "git diff {range} failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            if !line.trim().is_empty() {
                set.insert(line.trim().replace('\\', "/"));
            }
        }
        // Also include uncommitted working-tree changes relative to HEAD.
        if let Ok(wt) = Command::new("git")
            .args(["diff", "--name-only", "HEAD"])
            .current_dir(root)
            .output()
            && wt.status.success()
        {
            for line in String::from_utf8_lossy(&wt.stdout).lines() {
                if !line.trim().is_empty() {
                    set.insert(line.trim().replace('\\', "/"));
                }
            }
        }
        format!("{range} + working tree")
    } else {
        // Default: working-tree diff + untracked non-ignored files; if clean, fall back to HEAD~1..HEAD.
        if let Ok(wt) = Command::new("git")
            .args(["diff", "--name-only", "HEAD"])
            .current_dir(root)
            .output()
            && wt.status.success()
        {
            for line in String::from_utf8_lossy(&wt.stdout).lines() {
                if !line.trim().is_empty() {
                    set.insert(line.trim().replace('\\', "/"));
                }
            }
        }
        if let Ok(untracked) = Command::new("git")
            .args(["ls-files", "--others", "--exclude-standard"])
            .current_dir(root)
            .output()
            && untracked.status.success()
        {
            for line in String::from_utf8_lossy(&untracked.stdout).lines() {
                if !line.trim().is_empty() {
                    set.insert(line.trim().replace('\\', "/"));
                }
            }
        }
        if !set.is_empty() {
            "working tree vs HEAD".to_string()
        } else {
            let out = Command::new("git")
                .args(["diff", "--name-only", "HEAD~1..HEAD"])
                .current_dir(root)
                .output()
                .map_err(|e| format!("failed to run git diff HEAD~1..HEAD: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "git diff HEAD~1..HEAD failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                if !line.trim().is_empty() {
                    set.insert(line.trim().replace('\\', "/"));
                }
            }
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
        plan.push("no_std (3) + wasm32 (7)");
        plan.push("clippy workspace (excl. xtask)");
        plan.push("test workspace (excl. xtask)");
        plan.push("deep: zero_alloc + Miri + C-ABI CTest (run `--ci-local --full`)");
    } else {
        if impact.runtime_platform_apps || impact.adapters {
            plan.push("wasm32 (7)");
            plan.push("clippy workspace (excl. xtask) + llm minimal");
            plan.push("test workspace (excl. xtask) + llm minimal");
        }
        if impact.eval {
            plan.push("archive/eval/candle_eval clippy + offline tests (--lib --bins)");
        }
        if impact.fuzz {
            plan.push("fuzz rustfmt --edition 2024 --check");
        }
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
        return run_ci_local(root, opts);
    }

    let t_start = Instant::now();
    let cargo = cargo_bin();
    let mut results = Vec::new();
    run_inprocess_envelope(root, &mut results);

    if impact.is_docs_only() {
        return print_summary(&results, t_start.elapsed().as_secs_f64());
    }

    run_step(&mut results, "cargo fmt --check", || {
        run_fmt_checks(root, impact.eval, impact.fuzz)
    });

    if impact.core_low || impact.runtime_platform_apps || impact.adapters {
        run_step(&mut results, "#![no_std] (3) + wasm32 (8) builds", || {
            run_no_std_and_wasm_checks(root)
        });
        run_step(
            &mut results,
            "clippy workspace (excl. xtask) + llm minimal",
            || {
                run_cmd_checked(
                    &cargo,
                    &[
                        "clippy",
                        "--locked",
                        "--workspace",
                        "--exclude",
                        "xtask",
                        "--all-targets",
                        "--all-features",
                        "--",
                        "-D",
                        "warnings",
                    ],
                    root,
                    &[],
                    false,
                )?;
                run_cmd_checked(
                    &cargo,
                    &[
                        "clippy",
                        "--locked",
                        "-p",
                        "liminika-llm",
                        "--no-default-features",
                        "--all-targets",
                        "--",
                        "-D",
                        "warnings",
                    ],
                    root,
                    &[],
                    false,
                )
            },
        );
        run_step(
            &mut results,
            "test workspace (excl. xtask) + llm minimal",
            || {
                run_cmd_checked(
                    &cargo,
                    &[
                        "test",
                        "--locked",
                        "--workspace",
                        "--exclude",
                        "xtask",
                        "--all-targets",
                        "--all-features",
                    ],
                    root,
                    &[],
                    false,
                )?;
                run_cmd_checked(
                    &cargo,
                    &[
                        "test",
                        "--locked",
                        "-p",
                        "liminika-llm",
                        "--no-default-features",
                    ],
                    root,
                    &[],
                    false,
                )
            },
        );
    }

    if impact.eval {
        run_step(
            &mut results,
            "archive/eval/candle_eval clippy + offline tests",
            || {
                run_cmd_checked(
                    &cargo,
                    &[
                        "clippy",
                        "--locked",
                        "--manifest-path",
                        "archive/eval/candle_eval/Cargo.toml",
                        "--all-targets",
                        "--",
                        "-D",
                        "warnings",
                    ],
                    root,
                    &[],
                    false,
                )?;
                run_cmd_checked(
                    &cargo,
                    &[
                        "test",
                        "--locked",
                        "--manifest-path",
                        "archive/eval/candle_eval/Cargo.toml",
                        "--lib",
                        "--bins",
                    ],
                    root,
                    &[],
                    false,
                )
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
        assert!(eval_only.eval && !eval_only.core_low && !eval_only.is_docs_only());
        assert!(
            plan_steps_for_impact(eval_only)
                .iter()
                .any(|s| s.contains("archive/eval/candle_eval"))
        );

        let core_change =
            DiffImpact::from_paths(&["substrate/abstraction/liminal/src/invariants.rs"]);
        assert!(core_change.core_low);
        assert!(
            plan_steps_for_impact(core_change)
                .iter()
                .any(|s| s.contains("Miri"))
        );

        let meta_change = DiffImpact::from_paths(&["xtask/src/main.rs"]);
        assert!(meta_change.envelope_or_meta);
        assert!(
            plan_steps_for_impact(meta_change)
                .iter()
                .any(|s| s.contains("--ci-local"))
        );
    }
}
