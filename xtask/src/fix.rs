// name: xtask/src/fix.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic, idempotent repository hygiene fixer (`cargo xtask --fix`) and its matching
//! read-only SSOT verification mode (`cargo xtask --fix --check`).
//!
//! Enforces pure LF (`\n`) line endings and mandatory two-line file + SPDX headers across
//! tracked and newly created repository files while protecting mtimes (zero writes when
//! unchanged), preserving shebangs, never overwriting non-standard SPDX identifiers, and
//! invoking `cargo fmt`, `rustfmt`, and `clang-format` in apply mode.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::process::Command;

use crate::cpp_check;

/// Execution mode for repository hygiene fixing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixMode {
    /// Normalize LF, insert/repair headers, and run Rust and C/C++ formatters when needed.
    Apply,
    /// Read-only SSOT verification of LF line endings and two-line file + SPDX headers.
    Check,
}

/// Summary produced by [`run_hygiene_pass`] or [`run_fix`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct FixSummary {
    /// Number of candidate files scanned.
    pub scanned: usize,
    /// Number of files modified on disk (apply mode) or needing updates (check mode).
    pub modified: usize,
    /// Number of files skipped due to a non-standard existing `SPDX-License-Identifier:`.
    pub skipped_spdx: usize,
    /// Check-mode violations (empty in apply mode unless a non-recoverable conflict occurs).
    pub violations: Vec<String>,
    /// Non-fatal warnings (e.g., foreign SPDX skipped, `clang-format` unavailable).
    pub warnings: Vec<String>,
}

/// Outcome of pure in-memory hygiene normalization for a single file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileHygieneOutcome {
    /// File already conforms to LF and header rules (must not be rewritten on disk).
    Unchanged,
    /// File content changed; contains the normalized bytes and a concise reason string.
    Updated(Vec<u8>, String),
    /// Existing non-standard `SPDX-License-Identifier:` detected; must not be overwritten.
    ForeignSpdxConflict(String),
    /// File contains NUL bytes or is not valid UTF-8.
    SkippedBinaryOrNonUtf8,
}

const CANONICAL_SPDX_TOKEN: &str = "SPDX-License-Identifier: MIT OR Apache-2.0";

const EXCLUDED_DIRS: &[&str] = &[
    ".git",
    "target",
    "build",
    "_build",
    ".cargo",
    ".venv",
    ".scratch",
    "node_modules",
    "vendor",
    "third_party",
    "3rdparty",
    "__pycache__",
    ".cache",
    "models",
    "containers",
    ".agent",
    ".agents",
    ".antigravity",
    ".gemini",
    ".idx",
    ".vscode",
    ".idea",
];

const BINARY_OR_NON_LF_EXTS: &[&str] = &[
    "lmnkc",
    "lmnkl",
    "lmnkp",
    "safetensors",
    "gguf",
    "bin",
    "spv",
    "png",
    "jpg",
    "jpeg",
    "gif",
    "ico",
    "pdf",
    "zip",
    "tar",
    "gz",
    "wasm",
    "a",
    "lib",
    "so",
    "dll",
    "dylib",
    "exe",
    "o",
    "obj",
    "pdb",
    "bat",
    "cmd",
];

const SLASH_HEADER_EXTS: &[&str] = &[
    "rs", "c", "cpp", "cc", "cxx", "h", "hpp", "inl", "cu", "cuh", "metal", "mm", "comp", "vert",
    "frag", "glsl", "hlsl", "wgsl", "slang", "hip", "cl", "lmnk",
];

const HASH_HEADER_EXTS: &[&str] = &["py", "sh", "cmake", "yml", "yaml"];

const HASH_HEADER_NAMES: &[&str] = &[
    "Cargo.toml",
    "CMakeLists.txt",
    "deny.toml",
    ".clang-format",
    ".editorconfig",
    ".gitignore",
    ".gitattributes",
];

const CPP_FORMAT_EXTS: &[&str] = &["h", "hpp", "inl", "c", "cpp", "cc", "cxx"];

fn is_excluded_dir_name(name: &str) -> bool {
    EXCLUDED_DIRS.contains(&name) || name.starts_with("build-") || name.starts_with("cmake-build")
}

/// Returns `true` when `rel_posix` must never be modified by hygiene normalization.
pub fn should_skip_rel_path(rel_posix: &str) -> bool {
    let trimmed = rel_posix.trim_start_matches("./");
    if trimmed.is_empty() {
        return true;
    }
    if trimmed == "deny.toml"
        || trimmed.starts_with("docs/paper/")
        || trimmed.starts_with("tests/fixtures/")
        || trimmed.starts_with("include/liminika/")
        || trimmed == "CITATION.cff"
    {
        return true;
    }
    let parts: Vec<&str> = trimmed.split('/').collect();
    if parts
        .iter()
        .take(parts.len().saturating_sub(1))
        .any(|part| is_excluded_dir_name(part))
    {
        return true;
    }
    let Some(file_name) = parts.last().copied() else {
        return true;
    };
    if file_name == ".gitkeep" || file_name.starts_with("LICENSE") {
        return true;
    }
    if let Some((_, ext)) = file_name.rsplit_once('.')
        && BINARY_OR_NON_LF_EXTS
            .iter()
            .any(|b| b.eq_ignore_ascii_case(ext))
    {
        return true;
    }
    false
}

/// Returns the mandatory two-line header comment prefix (`"//"` or `"#"`) for `rel_posix`,
/// or `None` for files that do not carry code/config headers (such as Markdown or `.txt`).
pub fn header_prefix_for_rel_path(rel_posix: &str) -> Option<&'static str> {
    let file_name = rel_posix.rsplit('/').next().unwrap_or(rel_posix);
    if HASH_HEADER_NAMES.contains(&file_name) {
        return Some("#");
    }
    let ext = file_name.rsplit_once('.')?.1;
    if SLASH_HEADER_EXTS.contains(&ext) {
        Some("//")
    } else if HASH_HEADER_EXTS.contains(&ext) {
        Some("#")
    } else {
        None
    }
}

fn is_cpp_format_path(rel_posix: &str) -> bool {
    let file_name = rel_posix.rsplit('/').next().unwrap_or(rel_posix);
    let Some((_, ext)) = file_name.rsplit_once('.') else {
        return false;
    };
    CPP_FORMAT_EXTS.contains(&ext)
}

fn normalize_to_lf(text: &str) -> String {
    if !text.contains('\r') {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                let _ = chars.next();
            }
            out.push('\n');
        } else {
            out.push(ch);
        }
    }
    out
}

/// Pure in-memory normalization of LF line endings and mandatory two-line file + SPDX headers.
pub fn normalize_file_hygiene(rel_posix: &str, raw: &[u8]) -> FileHygieneOutcome {
    if raw.is_empty() || raw.contains(&0) {
        return FileHygieneOutcome::SkippedBinaryOrNonUtf8;
    }
    let Ok(text) = std::str::from_utf8(raw) else {
        return FileHygieneOutcome::SkippedBinaryOrNonUtf8;
    };

    let lf_text = normalize_to_lf(text);
    let lf_changed = lf_text.as_bytes() != raw;

    let Some(prefix) = header_prefix_for_rel_path(rel_posix) else {
        return if lf_changed {
            FileHygieneOutcome::Updated(
                lf_text.into_bytes(),
                "normalized line endings to LF".into(),
            )
        } else {
            FileHygieneOutcome::Unchanged
        };
    };

    let ends_with_newline = lf_text.ends_with('\n');
    let mut lines: Vec<String> = lf_text.split('\n').map(str::to_string).collect();
    if ends_with_newline {
        let _ = lines.pop();
    }

    let offset = usize::from(lines.first().is_some_and(|l| l.starts_with("#!")));
    let spdx_scan_end = (offset + 5).min(lines.len());
    for line in &lines[offset..spdx_scan_end] {
        if line.contains("SPDX-License-Identifier:") && !line.contains(CANONICAL_SPDX_TOKEN) {
            return FileHygieneOutcome::ForeignSpdxConflict(format!(
                "{rel_posix}: non-standard SPDX header `{}` left untouched",
                line.trim()
            ));
        }
    }

    let expected_l1 = format!("{prefix} name: {rel_posix}");
    let expected_l2 = format!("{prefix} {CANONICAL_SPDX_TOKEN}");
    let name_prefix = format!("{prefix} name:");

    let has_valid_l1 = lines
        .get(offset)
        .is_some_and(|l| l.trim_end() == expected_l1.as_str());
    let has_valid_l2 = lines
        .get(offset + 1)
        .is_some_and(|l| l.contains(CANONICAL_SPDX_TOKEN));

    let mut header_reason: Option<&'static str> = None;
    if !(has_valid_l1 && has_valid_l2) {
        if lines
            .get(offset)
            .is_some_and(|l| l.trim_start().starts_with(name_prefix.as_str()))
        {
            if lines[offset].trim_end() != expected_l1.as_str() {
                lines[offset] = expected_l1;
                header_reason = Some("repaired file header path");
            }
            if !lines
                .get(offset + 1)
                .is_some_and(|l| l.contains(CANONICAL_SPDX_TOKEN))
            {
                lines.insert(offset + 1, expected_l2);
                if lines.get(offset + 2).is_some_and(|l| !l.trim().is_empty()) {
                    lines.insert(offset + 2, String::new());
                }
                header_reason = Some("inserted missing SPDX header line");
            }
        } else if lines
            .get(offset)
            .is_some_and(|l| l.contains(CANONICAL_SPDX_TOKEN))
        {
            lines.insert(offset, expected_l1);
            header_reason = Some("inserted missing line-1 file header");
        } else {
            let needs_blank = lines.get(offset).is_some_and(|l| !l.trim().is_empty());
            lines.insert(offset, expected_l1);
            lines.insert(offset + 1, expected_l2);
            if needs_blank {
                lines.insert(offset + 2, String::new());
            }
            header_reason = Some("inserted two-line file + SPDX header");
        }
    }

    let mut rebuilt = lines.join("\n");
    rebuilt.push('\n');
    let out_bytes = rebuilt.into_bytes();
    if out_bytes == raw {
        FileHygieneOutcome::Unchanged
    } else {
        let reason = match (lf_changed, header_reason) {
            (true, Some(h)) => format!("normalized LF and {h}"),
            (true, None) => "normalized line endings to LF".to_string(),
            (false, Some(h)) => h.to_string(),
            (false, None) => "normalized trailing newline".to_string(),
        };
        FileHygieneOutcome::Updated(out_bytes, reason)
    }
}

fn enumerate_repo_files(root: &Path) -> Vec<String> {
    if let Ok(output) = Command::new("git")
        .args([
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ])
        .current_dir(root)
        .output()
        && output.status.success()
    {
        let mut set = BTreeSet::new();
        for raw in output.stdout.split(|&b| b == 0) {
            if raw.is_empty() {
                continue;
            }
            if let Ok(rel) = std::str::from_utf8(raw) {
                let norm = rel.replace('\\', "/");
                if !should_skip_rel_path(&norm) && root.join(&norm).is_file() {
                    set.insert(norm);
                }
            }
        }
        return set.into_iter().collect();
    }

    let mut out = BTreeSet::new();
    walk_fallback(root, root, &mut out);
    out.into_iter().collect()
}

fn walk_fallback(root: &Path, dir: &Path, out: &mut BTreeSet<String>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let name = entry.file_name();
            if name.to_str().is_some_and(is_excluded_dir_name) {
                continue;
            }
            walk_fallback(root, &path, out);
        } else if path.is_file()
            && let Ok(rel) = path.strip_prefix(root)
        {
            let norm = rel.to_string_lossy().replace('\\', "/");
            if !should_skip_rel_path(&norm) {
                out.insert(norm);
            }
        }
    }
}

/// Runs the pure-Rust LF + two-line file/SPDX hygiene pass in either apply or read-only check mode.
pub fn run_hygiene_pass(root: &Path, mode: FixMode) -> Result<FixSummary, String> {
    let mut summary = FixSummary::default();
    let files = enumerate_repo_files(root);

    for rel in files {
        let full = root.join(&rel);
        let raw = fs::read(&full).map_err(|e| format!("failed to read {rel}: {e}"))?;
        summary.scanned += 1;

        match normalize_file_hygiene(&rel, &raw) {
            FileHygieneOutcome::Unchanged | FileHygieneOutcome::SkippedBinaryOrNonUtf8 => {}
            FileHygieneOutcome::ForeignSpdxConflict(msg) => {
                summary.skipped_spdx += 1;
                summary
                    .warnings
                    .push(format!("[xtask --fix] Warning: {msg}"));
                if mode == FixMode::Check {
                    summary.violations.push(format!("SPDX conflict: {msg}"));
                }
            }
            FileHygieneOutcome::Updated(new_bytes, reason) => {
                summary.modified += 1;
                match mode {
                    FixMode::Apply => {
                        fs::write(&full, &new_bytes)
                            .map_err(|e| format!("failed to write {rel}: {e}"))?;
                        println!("[xtask --fix] Updated {rel} ({reason})");
                    }
                    FixMode::Check => {
                        summary
                            .violations
                            .push(format!("{rel}: needs fix ({reason})"));
                    }
                }
            }
        }
    }

    Ok(summary)
}

fn run_formatter_cmd(bin: &str, args: &[String], cwd: &Path, label: &str) -> Result<(), String> {
    let output = Command::new(bin)
        .args(args)
        .current_dir(cwd)
        .output()
        .map_err(|e| format!("{label}: failed to launch `{bin}`: {e}"))?;
    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "{label} failed (exit {:?}):\n{stdout}{stderr}",
            output.status.code()
        ));
    }
    Ok(())
}

fn run_rust_formatters(root: &Path) -> Result<usize, String> {
    let mut ran = 0usize;

    // Only invoke mutating `cargo fmt` when `--check` detects drift to protect file mtimes.
    let root_check = Command::new("cargo")
        .args(["fmt", "--all", "--", "--check"])
        .current_dir(root)
        .output()
        .map_err(|e| format!("cargo fmt check failed to launch: {e}"))?;
    if !root_check.status.success() {
        run_formatter_cmd(
            "cargo",
            &["fmt".into(), "--all".into()],
            root,
            "cargo fmt --all",
        )?;
        ran += 1;
    }

    if root.join("examples/candle_eval/Cargo.toml").is_file() {
        let candle_check = Command::new("cargo")
            .args([
                "fmt",
                "--manifest-path",
                "examples/candle_eval/Cargo.toml",
                "--",
                "--check",
            ])
            .current_dir(root)
            .output()
            .map_err(|e| format!("cargo fmt (candle_eval) check failed to launch: {e}"))?;
        if !candle_check.status.success() {
            run_formatter_cmd(
                "cargo",
                &[
                    "fmt".into(),
                    "--manifest-path".into(),
                    "examples/candle_eval/Cargo.toml".into(),
                ],
                root,
                "cargo fmt (candle_eval)",
            )?;
            ran += 1;
        }
    }

    let fuzz_dir = root.join("fuzz/fuzz_targets");
    if fuzz_dir.is_dir() {
        let mut fuzz_files: Vec<String> = fs::read_dir(&fuzz_dir)
            .map_err(|e| format!("failed to read fuzz/fuzz_targets: {e}"))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "rs"))
            .filter_map(|p| {
                p.strip_prefix(root)
                    .ok()
                    .map(|rel| rel.to_string_lossy().replace('\\', "/"))
            })
            .collect();
        fuzz_files.sort();
        if !fuzz_files.is_empty() {
            let mut check_args = vec!["--edition".into(), "2024".into(), "--check".into()];
            check_args.extend(fuzz_files.iter().cloned());
            let fuzz_check = Command::new("rustfmt")
                .args(&check_args)
                .current_dir(root)
                .output()
                .map_err(|e| format!("rustfmt (fuzz) check failed to launch: {e}"))?;
            if !fuzz_check.status.success() {
                let mut fmt_args = vec!["--edition".into(), "2024".into()];
                fmt_args.extend(fuzz_files);
                run_formatter_cmd("rustfmt", &fmt_args, root, "rustfmt (fuzz)")?;
                ran += 1;
            }
        }
    }

    Ok(ran)
}

fn run_clang_format_mtime_safe(root: &Path, warnings: &mut Vec<String>) -> Result<usize, String> {
    let Some(cfmt) = cpp_check::find_clang_format() else {
        warnings.push(
            "[xtask --fix] Note: clang-format not found; skipping C/C++ formatting.".to_string(),
        );
        return Ok(0);
    };

    let cpp_files: Vec<String> = enumerate_repo_files(root)
        .into_iter()
        .filter(|rel| is_cpp_format_path(rel))
        .collect();

    let mut updated = 0usize;
    for rel in cpp_files {
        let full = root.join(&rel);
        let original = fs::read(&full).map_err(|e| format!("failed to read {rel}: {e}"))?;
        let output = Command::new(&cfmt)
            .args(["-style=file", &rel])
            .current_dir(root)
            .output()
            .map_err(|e| format!("failed to run {}: {e}", cfmt.display()))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("clang-format failed on {rel}:\n{stderr}"));
        }
        // Normalize clang-format output to LF on Windows so we never introduce CRLF.
        let formatted_lf = normalize_to_lf(&String::from_utf8_lossy(&output.stdout)).into_bytes();
        if formatted_lf != original {
            fs::write(&full, &formatted_lf)
                .map_err(|e| format!("failed to write formatted {rel}: {e}"))?;
            println!("[xtask --fix] Formatted {rel} via clang-format");
            updated += 1;
        }
    }

    Ok(updated)
}

/// Entry point for `cargo xtask --fix` (apply) and `cargo xtask --fix --check` (read-only SSOT check).
pub fn run_fix(root: &Path, mode: FixMode) -> Result<FixSummary, String> {
    let mut summary = run_hygiene_pass(root, mode)?;

    for w in &summary.warnings {
        eprintln!("{w}");
    }

    match mode {
        FixMode::Check => {
            if summary.violations.is_empty() {
                println!(
                    "Repository LF and two-line SPDX header checks passed ({} file(s) scanned, 0 violations).",
                    summary.scanned
                );
            } else {
                eprintln!(
                    "Error: repository LF or two-line SPDX header violations detected ({} issue(s)):",
                    summary.violations.len()
                );
                for v in &summary.violations {
                    eprintln!("  {v}");
                }
                eprintln!("Hint: run `cargo xtask --fix` locally to apply safe hygiene fixes.");
            }
        }
        FixMode::Apply => {
            let rust_runs = run_rust_formatters(root)?;
            let cpp_updates = run_clang_format_mtime_safe(root, &mut summary.warnings)?;
            for w in summary.warnings.iter().skip(summary.skipped_spdx) {
                eprintln!("{w}");
            }
            println!(
                "xtask --fix completed: scanned={} hygiene_updated={} spdx_skipped={} \
                 rustfmt_passes={} clang_format_updated={}.",
                summary.scanned, summary.modified, summary.skipped_spdx, rust_runs, cpp_updates
            );
        }
    }

    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn inserts_two_line_headers_for_slash_hash_and_shebang_files() {
        let rs_out = normalize_file_hygiene("src/foo/bar.rs", b"pub fn hi() {}\n");
        let FileHygieneOutcome::Updated(rs_bytes, _) = rs_out else {
            panic!("expected header insertion for .rs");
        };
        assert_eq!(
            String::from_utf8(rs_bytes).unwrap(),
            "// name: src/foo/bar.rs\n// SPDX-License-Identifier: MIT OR Apache-2.0\n\npub fn hi() {}\n"
        );

        let yml_out = normalize_file_hygiene(".github/workflows/demo.yml", b"name: Demo\n");
        let FileHygieneOutcome::Updated(yml_bytes, _) = yml_out else {
            panic!("expected header insertion for .yml");
        };
        assert_eq!(
            String::from_utf8(yml_bytes).unwrap(),
            "# name: .github/workflows/demo.yml\n# SPDX-License-Identifier: MIT OR Apache-2.0\n\nname: Demo\n"
        );

        let sh_out = normalize_file_hygiene("scripts/tool.sh", b"#!/usr/bin/env bash\necho ok\n");
        let FileHygieneOutcome::Updated(sh_bytes, _) = sh_out else {
            panic!("expected header insertion after shebang");
        };
        assert_eq!(
            String::from_utf8(sh_bytes).unwrap(),
            "#!/usr/bin/env bash\n# name: scripts/tool.sh\n# SPDX-License-Identifier: MIT OR Apache-2.0\n\necho ok\n"
        );
    }

    #[test]
    fn repairs_stale_relpath_without_duplicating_spdx() {
        let stale = b"// name: src/old/path.rs\n// SPDX-License-Identifier: MIT OR Apache-2.0\n\nfn a() {}\n";
        let out = normalize_file_hygiene("src/new/path.rs", stale);
        let FileHygieneOutcome::Updated(bytes, _) = out else {
            panic!("expected stale path repair");
        };
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            "// name: src/new/path.rs\n// SPDX-License-Identifier: MIT OR Apache-2.0\n\nfn a() {}\n"
        );
    }

    #[test]
    fn refuses_to_overwrite_foreign_spdx_identifier() {
        let foreign = b"// SPDX-License-Identifier: BSD-3-Clause\n\nfn third_party() {}\n";
        let out = normalize_file_hygiene("src/foo/bar.rs", foreign);
        assert!(matches!(out, FileHygieneOutcome::ForeignSpdxConflict(_)));
    }

    #[test]
    fn normalizes_crlf_to_lf_for_text_and_markdown_without_inserting_headers_in_markdown() {
        let md = b"# Title\r\n\r\nBody line.\r\n";
        let md_out = normalize_file_hygiene("CONTRIBUTING.md", md);
        let FileHygieneOutcome::Updated(md_bytes, _) = md_out else {
            panic!("expected CRLF->LF on markdown");
        };
        assert_eq!(
            String::from_utf8(md_bytes).unwrap(),
            "# Title\n\nBody line.\n"
        );
        assert_eq!(
            normalize_file_hygiene("CONTRIBUTING.md", b"# Title\n\nBody line.\n"),
            FileHygieneOutcome::Unchanged
        );

        let rs_crlf = b"// name: src/a.rs\r\n// SPDX-License-Identifier: MIT OR Apache-2.0\r\n\r\nfn a() {}\r\n";
        let FileHygieneOutcome::Updated(rs_bytes, _) = normalize_file_hygiene("src/a.rs", rs_crlf)
        else {
            panic!("expected CRLF->LF on rs");
        };
        assert!(!rs_bytes.contains(&b'\r'));
    }

    #[test]
    fn skips_protected_paths_and_binaries() {
        assert!(should_skip_rel_path("deny.toml"));
        assert!(should_skip_rel_path("docs/paper/en/paper.tex"));
        assert!(should_skip_rel_path("tests/fixtures/gcso_eval_samples.txt"));
        assert!(should_skip_rel_path("include/liminika/lmnk_abi.h"));
        assert!(should_skip_rel_path("CITATION.cff"));
        assert!(should_skip_rel_path("LICENSE-MIT"));
        assert!(should_skip_rel_path("LICENSE.md"));
        assert!(should_skip_rel_path("containers/foo.lmnkc"));
        assert!(should_skip_rel_path("local/ov.lmnkl"));
        assert!(should_skip_rel_path("pkg/out.lmnkp"));
        assert!(!should_skip_rel_path("examples/dsl/demo.lmnk"));
        assert!(should_skip_rel_path("scripts/run.bat"));
        assert!(should_skip_rel_path(".agent/skills/liminika-dev/SKILL.md"));
        assert!(!should_skip_rel_path("xtask/src/fix.rs"));
        assert!(!should_skip_rel_path(".github/workflows/autofix.yml"));
        assert!(!should_skip_rel_path("CONTRIBUTING.md"));
    }

    #[test]
    fn repairs_missing_trailing_newline_on_header_valid_toml() {
        let no_eof =
            b"# name: Cargo.toml\n# SPDX-License-Identifier: MIT OR Apache-2.0\n\n[workspace]";
        let out = normalize_file_hygiene("Cargo.toml", no_eof);
        let FileHygieneOutcome::Updated(bytes, reason) = out else {
            panic!("expected trailing newline fix");
        };
        assert_eq!(reason, "normalized trailing newline");
        assert!(bytes.ends_with(b"\n"));
        assert_eq!(
            normalize_file_hygiene("Cargo.toml", &bytes),
            FileHygieneOutcome::Unchanged
        );
    }

    #[test]
    fn hygiene_pass_is_idempotent_and_preserves_mtime_when_unchanged() {
        let uniq = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp = std::env::temp_dir().join(format!("lmnk_xtask_fix_test_{uniq}"));
        fs::create_dir_all(tmp.join("src")).unwrap();
        fs::create_dir_all(tmp.join("docs/paper")).unwrap();

        let rs_path = tmp.join("src/demo.rs");
        let md_path = tmp.join("README.md");
        let paper_path = tmp.join("docs/paper/keep.rs");
        fs::write(&rs_path, b"pub fn x() {}\r\n").unwrap();
        fs::write(&md_path, b"# Hello\n").unwrap();
        fs::write(&paper_path, b"untouched\r\n").unwrap();

        let md_mtime_before = fs::metadata(&md_path).unwrap().modified().unwrap();
        let first = run_hygiene_pass(&tmp, FixMode::Apply).unwrap();
        assert_eq!(first.modified, 1);
        assert_eq!(
            fs::read_to_string(&rs_path).unwrap(),
            "// name: src/demo.rs\n// SPDX-License-Identifier: MIT OR Apache-2.0\n\npub fn x() {}\n"
        );
        // Protected path and already-clean markdown must remain untouched.
        assert_eq!(fs::read(&paper_path).unwrap(), b"untouched\r\n");
        assert_eq!(
            fs::metadata(&md_path).unwrap().modified().unwrap(),
            md_mtime_before
        );

        // Second pass must be a complete no-op with zero writes and zero check violations.
        let rs_mtime_after_first = fs::metadata(&rs_path).unwrap().modified().unwrap();
        let second = run_hygiene_pass(&tmp, FixMode::Apply).unwrap();
        assert_eq!(second.modified, 0);
        assert_eq!(
            fs::metadata(&rs_path).unwrap().modified().unwrap(),
            rs_mtime_after_first
        );
        let check = run_hygiene_pass(&tmp, FixMode::Check).unwrap();
        assert!(check.violations.is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }
}
