// name: xtask/src/cpp_check.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Optional cross-compiler C11/C++20 syntax and formatting check (`--check-cpp`, `--check-cpp=wsl`).
//!
//! Runs strictly read-only `-fsyntax-only` diagnostics (`-Wall -Wextra -Werror -Wpedantic
//! -Wconversion`, plus `-Wstrict-prototypes` for C11) and `clang-format --dry-run --Werror`
//! without affecting default `cargo xtask --check` or writing build artifacts.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Execution backend for `cargo xtask --check-cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CppCheckMode {
    /// Use native host `clang`/`clang++` (or `gcc`/`g++`) and `clang-format` if installed.
    Native,
    /// Opt-in Windows WSL2 Linux `gcc`/`g++` (or `clang`/`clang++`) verification.
    Wsl,
}

fn find_in_path(candidates: &[&str]) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        for cand in candidates {
            let full = dir.join(cand);
            if full.is_file() {
                return Some(full);
            }
        }
    }
    None
}

#[cfg(windows)]
fn find_windows_llvm_fallback(bin_name: &str) -> Option<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(pf) = env::var_os("ProgramFiles") {
        dirs.push(PathBuf::from(pf).join("LLVM").join("bin"));
    }
    dirs.push(PathBuf::from(r"C:\Program Files\LLVM\bin"));
    for dir in dirs {
        let full = dir.join(bin_name);
        if full.is_file() {
            return Some(full);
        }
    }
    None
}

#[cfg(any(not(windows), test))]
fn parse_llvm_dir_version(path: &Path) -> Option<(u64, u64)> {
    for comp in path.components() {
        if let Some(name) = comp.as_os_str().to_str()
            && let Some(rest) = name.strip_prefix("llvm-")
        {
            if let Some((maj, min)) = rest.split_once('.') {
                if let (Ok(major), Ok(minor)) = (maj.parse::<u64>(), min.parse::<u64>()) {
                    return Some((major, minor));
                }
            } else if let Ok(major) = rest.parse::<u64>() {
                return Some((major, 0));
            }
        }
    }
    None
}

#[cfg(any(not(windows), test))]
fn select_latest_llvm_path(paths: Vec<PathBuf>) -> Option<PathBuf> {
    paths.into_iter().max_by(|a, b| {
        parse_llvm_dir_version(a)
            .cmp(&parse_llvm_dir_version(b))
            .then_with(|| a.cmp(b))
    })
}

#[cfg(not(windows))]
fn find_unix_llvm_clang_format() -> Option<PathBuf> {
    let matches: Vec<PathBuf> = fs::read_dir("/usr/lib")
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("llvm-"))
        })
        .map(|p| p.join("bin").join("clang-format"))
        .filter(|p| p.is_file())
        .collect();
    select_latest_llvm_path(matches)
}

/// Discovers a usable native `clang-format` binary (`PATH`, Windows LLVM fallback, or Unix `/usr/lib/llvm-*`).
pub(crate) fn find_clang_format() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        find_in_path(&["clang-format.exe"])
            .or_else(|| find_windows_llvm_fallback("clang-format.exe"))
    }
    #[cfg(not(windows))]
    {
        find_in_path(&[
            "clang-format",
            "clang-format-21",
            "clang-format-20",
            "clang-format-19",
            "clang-format-18",
        ])
        .or_else(find_unix_llvm_clang_format)
    }
}

fn discover_native_tools() -> (Option<PathBuf>, Option<PathBuf>, Option<PathBuf>) {
    #[cfg(windows)]
    {
        let c_cc = find_in_path(&["clang.exe", "gcc.exe"])
            .or_else(|| find_windows_llvm_fallback("clang.exe"));
        let cxx_cc = find_in_path(&["clang++.exe", "g++.exe"])
            .or_else(|| find_windows_llvm_fallback("clang++.exe"));
        (c_cc, cxx_cc, find_clang_format())
    }
    #[cfg(not(windows))]
    {
        let c_cc = find_in_path(&[
            "clang", "clang-21", "clang-20", "clang-19", "clang-18", "gcc",
        ]);
        let cxx_cc = find_in_path(&[
            "clang++",
            "clang++-21",
            "clang++-20",
            "clang++-19",
            "clang++-18",
            "g++",
        ]);
        (c_cc, cxx_cc, find_clang_format())
    }
}

fn collect_public_headers(root: &Path) -> Result<Vec<PathBuf>, String> {
    let dir = root.join("ffi/include/liminika");
    let mut headers: Vec<PathBuf> = fs::read_dir(&dir)
        .map_err(|e| format!("failed to read {}: {e}", dir.display()))?
        .flatten()
        .map(|entry| entry.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "h" || e == "hpp"))
        .collect();
    headers.sort();
    if headers.is_empty() {
        return Err(format!("no C/C++ headers found under {}", dir.display()));
    }
    Ok(headers)
}

fn collect_ffi_test_sources(root: &Path) -> Result<Vec<PathBuf>, String> {
    let dir = root.join("ffi/tests");
    let mut tests: Vec<PathBuf> = fs::read_dir(&dir)
        .map_err(|e| format!("failed to read {}: {e}", dir.display()))?
        .flatten()
        .map(|entry| entry.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "c" || e == "cpp"))
        .collect();
    tests.sort();
    Ok(tests)
}

fn run_cmd(bin: &Path, args: &[String], cwd: &Path, label: &str) -> Result<(), String> {
    let output = Command::new(bin)
        .args(args)
        .current_dir(cwd)
        .output()
        .map_err(|e| format!("{label}: failed to execute {}: {e}", bin.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(format!(
            "{label} failed (exit {:?}):\n{stdout}{stderr}",
            output.status.code()
        ));
    }
    Ok(())
}

fn run_native_cpp_checks(root: &Path) -> Result<(), String> {
    let (c_cc_opt, cxx_cc_opt, cfmt_opt) = discover_native_tools();
    if c_cc_opt.is_none() && cxx_cc_opt.is_none() && cfmt_opt.is_none() {
        println!(
            "[xtask --check-cpp] Skipping: no native clang/clang++/gcc/g++ or clang-format found \
             (checked PATH and default LLVM locations)."
        );
        return Ok(());
    }

    let headers = collect_public_headers(root)?;
    let test_sources = collect_ffi_test_sources(root)?;
    let c_example = root.join("ffi/examples/minimal_kernel_example.c");
    let c_example_std = "-std=c11";

    if let Some(c_cc) = c_cc_opt.as_deref() {
        for hdr in &headers {
            if hdr.extension().is_some_and(|e| e == "h") {
                let rel = hdr
                    .strip_prefix(root)
                    .unwrap_or(hdr)
                    .to_string_lossy()
                    .replace('\\', "/");
                let args = vec![
                    "-std=c11".into(),
                    "-Wall".into(),
                    "-Wextra".into(),
                    "-Werror".into(),
                    "-Wpedantic".into(),
                    "-Wconversion".into(),
                    "-Wstrict-prototypes".into(),
                    "-Iffi/include".into(),
                    "-fsyntax-only".into(),
                    "-x".into(),
                    "c".into(),
                    rel.clone(),
                ];
                run_cmd(c_cc, &args, root, &format!("C11 header {rel}"))?;
            }
        }
        if c_example.is_file() {
            let args = vec![
                c_example_std.into(),
                "-Wall".into(),
                "-Wextra".into(),
                "-Werror".into(),
                "-Wpedantic".into(),
                "-Wconversion".into(),
                "-Wno-unused-parameter".into(),
                "-Wstrict-prototypes".into(),
                "-Iffi/include".into(),
                "-fsyntax-only".into(),
                "ffi/examples/minimal_kernel_example.c".into(),
            ];
            run_cmd(c_cc, &args, root, "C11 example minimal_kernel_example.c")?;
        }
        for src in &test_sources {
            if src.extension().is_some_and(|e| e == "c") {
                let rel = src
                    .strip_prefix(root)
                    .unwrap_or(src)
                    .to_string_lossy()
                    .replace('\\', "/");
                let args = vec![
                    "-std=c11".into(),
                    "-Wall".into(),
                    "-Wextra".into(),
                    "-Werror".into(),
                    "-Wpedantic".into(),
                    "-Wconversion".into(),
                    "-Wno-unused-parameter".into(),
                    "-Wstrict-prototypes".into(),
                    "-Iffi/include".into(),
                    "-fsyntax-only".into(),
                    rel.clone(),
                ];
                run_cmd(c_cc, &args, root, &format!("C11 test {rel}"))?;
            }
        }
    } else {
        println!(
            "[xtask --check-cpp] Note: native C compiler not found; skipping C11 syntax checks."
        );
    }

    if let Some(cxx_cc) = cxx_cc_opt.as_deref() {
        for hdr in &headers {
            let rel = hdr
                .strip_prefix(root)
                .unwrap_or(hdr)
                .to_string_lossy()
                .replace('\\', "/");
            let args = vec![
                "-std=c++20".into(),
                "-Wall".into(),
                "-Wextra".into(),
                "-Werror".into(),
                "-Wpedantic".into(),
                "-Wconversion".into(),
                "-Iffi/include".into(),
                "-fsyntax-only".into(),
                "-x".into(),
                "c++".into(),
                rel.clone(),
            ];
            run_cmd(cxx_cc, &args, root, &format!("C++20 header {rel}"))?;
        }
        for src in &test_sources {
            if src.extension().is_some_and(|e| e == "cpp") {
                let rel = src
                    .strip_prefix(root)
                    .unwrap_or(src)
                    .to_string_lossy()
                    .replace('\\', "/");
                let args = vec![
                    "-std=c++20".into(),
                    "-Wall".into(),
                    "-Wextra".into(),
                    "-Werror".into(),
                    "-Wpedantic".into(),
                    "-Wconversion".into(),
                    "-Wno-unused-parameter".into(),
                    "-Iffi/include".into(),
                    "-fsyntax-only".into(),
                    rel.clone(),
                ];
                run_cmd(cxx_cc, &args, root, &format!("C++20 test {rel}"))?;
            }
        }
    } else {
        println!(
            "[xtask --check-cpp] Note: native C++ compiler not found; skipping C++20 syntax checks."
        );
    }

    if let Some(cfmt) = cfmt_opt.as_deref() {
        let mut args = vec!["--dry-run".into(), "--Werror".into(), "-style=file".into()];
        for hdr in &headers {
            args.push(
                hdr.strip_prefix(root)
                    .unwrap_or(hdr)
                    .to_string_lossy()
                    .replace('\\', "/"),
            );
        }
        if c_example.is_file() {
            args.push("ffi/examples/minimal_kernel_example.c".into());
        }
        for src in &test_sources {
            args.push(
                src.strip_prefix(root)
                    .unwrap_or(src)
                    .to_string_lossy()
                    .replace('\\', "/"),
            );
        }
        run_cmd(cfmt, &args, root, "clang-format --dry-run --Werror")?;
    } else {
        println!("[xtask --check-cpp] Note: clang-format not found; skipping C/C++ format check.");
    }

    println!(
        "Native C/C++ cross-compiler checks passed (C={}, C++={}, clang-format={}).",
        c_cc_opt
            .as_deref()
            .map_or_else(|| "skipped".to_string(), |p| p.display().to_string()),
        cxx_cc_opt
            .as_deref()
            .map_or_else(|| "skipped".to_string(), |p| p.display().to_string()),
        cfmt_opt
            .as_deref()
            .map_or_else(|| "skipped".to_string(), |p| p.display().to_string()),
    );
    Ok(())
}

#[cfg(windows)]
fn run_wsl_cpp_checks(root: &Path) -> Result<(), String> {
    use std::io::Write;
    use std::process::Stdio;

    let wsl = find_in_path(&["wsl.exe"])
        .or_else(|| {
            let sys = PathBuf::from(r"C:\Windows\System32\wsl.exe");
            sys.is_file().then_some(sys)
        })
        .ok_or_else(|| "wsl.exe not found on this host".to_string())?;

    let script = concat!(
        "set -euo pipefail\n",
        "C_CC=$(command -v gcc || command -v clang || true)\n",
        "CXX_CC=$(command -v g++ || command -v clang++ || true)\n",
        "if [ -z \"$C_CC\" ] || [ -z \"$CXX_CC\" ]; then\n",
        "  echo 'missing gcc/g++ or clang/clang++ inside WSL' >&2\n",
        "  exit 1\n",
        "fi\n",
        "for h in ffi/include/liminika/*.h; do\n",
        "  \"$C_CC\" -std=c11 -Wall -Wextra -Werror -Wpedantic -Wconversion ",
        "-Wstrict-prototypes -Iffi/include -fsyntax-only -x c \"$h\"\n",
        "  \"$CXX_CC\" -std=c++20 -Wall -Wextra -Werror -Wpedantic -Wconversion ",
        "-Iffi/include -fsyntax-only -x c++ \"$h\"\n",
        "done\n",
        "\"$C_CC\" -std=c11 -Wall -Wextra -Werror -Wpedantic -Wconversion ",
        "-Wno-unused-parameter -Wstrict-prototypes -Iffi/include -fsyntax-only ",
        "ffi/examples/minimal_kernel_example.c\n",
        "for t in ffi/tests/*.cpp; do\n",
        "  \"$CXX_CC\" -std=c++20 -Wall -Wextra -Werror -Wpedantic -Wconversion ",
        "-Wno-unused-parameter -Iffi/include -fsyntax-only \"$t\"\n",
        "done\n",
        "if command -v clang-format >/dev/null 2>&1; then\n",
        "  clang-format --dry-run --Werror -style=file ffi/include/liminika/*.h ",
        "ffi/examples/minimal_kernel_example.c ffi/tests/*.cpp\n",
        "fi\n",
        "echo \"WSL Linux C/C++ checks passed (C=$(\"$C_CC\" --version | head -n 1), ",
        "C++=$(\"$CXX_CC\" --version | head -n 1)).\"\n",
    );

    let mut child = Command::new(&wsl)
        .args(["--", "bash", "-s"])
        .current_dir(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to launch {}: {e}", wsl.display()))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(script.as_bytes())
            .map_err(|e| format!("failed to write script to WSL bash stdin: {e}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting on {}: {e}", wsl.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(format!(
            "WSL C/C++ check failed (exit {:?}):\n{stdout}{stderr}",
            output.status.code()
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    if !stdout.trim().is_empty() {
        print!("{stdout}");
    }
    Ok(())
}

#[cfg(not(windows))]
fn run_wsl_cpp_checks(_root: &Path) -> Result<(), String> {
    Err("`--check-cpp=wsl` is only supported on Windows; use `--check-cpp` on Unix.".to_string())
}

/// Runs optional C/C++ cross-compiler syntax, formatting, and Rust <-> C header constant parity
/// verification.
pub fn run_cpp_checks(root: &Path, mode: CppCheckMode) -> Result<(), String> {
    let parity_hits = crate::gates::check_c_header_constant_parity(root);
    if !parity_hits.is_empty() {
        return Err(format!(
            "Rust <-> C header constant parity failed ({} issue(s)):\n  {}",
            parity_hits.len(),
            parity_hits.join("\n  ")
        ));
    }
    match mode {
        CppCheckMode::Native => run_native_cpp_checks(root),
        CppCheckMode::Wsl => run_wsl_cpp_checks(root),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_latest_llvm_path_sorts_versions_numerically() {
        let candidates = vec![
            PathBuf::from("/usr/lib/llvm-9/bin/clang-format"),
            PathBuf::from("/usr/lib/llvm-21/bin/clang-format"),
            PathBuf::from("/usr/lib/llvm-18/bin/clang-format"),
        ];
        assert_eq!(
            select_latest_llvm_path(candidates),
            Some(PathBuf::from("/usr/lib/llvm-21/bin/clang-format"))
        );

        let two_digit = vec![
            PathBuf::from("/usr/lib/llvm-9/bin/clang-format"),
            PathBuf::from("/usr/lib/llvm-18/bin/clang-format"),
        ];
        assert_eq!(
            select_latest_llvm_path(two_digit),
            Some(PathBuf::from("/usr/lib/llvm-18/bin/clang-format"))
        );

        let minor_versions = vec![
            PathBuf::from("/usr/lib/llvm-18/bin/clang-format"),
            PathBuf::from("/usr/lib/llvm-18.1/bin/clang-format"),
        ];
        assert_eq!(
            select_latest_llvm_path(minor_versions),
            Some(PathBuf::from("/usr/lib/llvm-18.1/bin/clang-format"))
        );
    }

    #[test]
    fn select_latest_llvm_path_handles_versionless_and_empty_inputs() {
        let mixed = vec![
            PathBuf::from("/usr/lib/llvm-default/bin/clang-format"),
            PathBuf::from("/usr/lib/llvm/bin/clang-format"),
            PathBuf::from("/usr/lib/llvm-18/bin/clang-format"),
        ];
        assert_eq!(
            select_latest_llvm_path(mixed),
            Some(PathBuf::from("/usr/lib/llvm-18/bin/clang-format"))
        );

        let versionless_only = vec![
            PathBuf::from("/usr/lib/llvm-a/bin/clang-format"),
            PathBuf::from("/usr/lib/llvm-z/bin/clang-format"),
        ];
        assert_eq!(
            select_latest_llvm_path(versionless_only),
            Some(PathBuf::from("/usr/lib/llvm-z/bin/clang-format"))
        );

        assert_eq!(select_latest_llvm_path(Vec::new()), None);
    }
}
