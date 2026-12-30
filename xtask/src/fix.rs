// name: xtask/src/fix.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic, idempotent repository hygiene fixer (`cargo xtask --fix`) and its matching
//! read-only SSOT verification mode (`cargo xtask --fix --check`).
//!
//! Enforces pure LF (`\n`) line endings, UTF-8 without BOM, and mandatory two-line file + SPDX
//! headers across tracked and newly created repository files while protecting mtimes (zero writes
//! when unchanged), preserving shebangs, never overwriting non-standard SPDX identifiers or
//! write-protected supply-chain policy files (`deny.toml`), and invoking `cargo fmt`, `rustfmt`,
//! and `clang-format` in apply mode.

use std::fs;
use std::path::Path;
use std::process::Command;

use crate::cpp_check;
use crate::envelope::{
    BINARY_OR_NON_LF_EXTS, CANONICAL_SPDX_TOKEN, CPP_FORMAT_EXTS, EXCLUDED_DIR_PREFIXES,
    FIX_EXCLUDED_DIRS, FROZEN_ARCHIVE_PATHS, HASH_HEADER_EXTRA_REL_PATHS, HASH_HEADER_EXTS,
    HASH_HEADER_NAMES, SLASH_HEADER_EXTS, SUB_MANIFESTS, SubManifestKind,
};
use crate::scanner::{RepoTree, is_excluded_dir_name};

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
    /// Number of write-protected policy files needing manual hygiene fixes (left untouched on
    /// disk in apply mode; reported as violations in check mode).
    pub skipped_protected: usize,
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

fn is_fix_excluded_dir(name: &str) -> bool {
    is_excluded_dir_name(name, FIX_EXCLUDED_DIRS, EXCLUDED_DIR_PREFIXES)
}

/// Returns `true` when `rel_posix` is excluded from both hygiene verification and normalization.
pub fn should_skip_rel_path(rel_posix: &str) -> bool {
    let trimmed = rel_posix.trim_start_matches("./");
    if trimmed.is_empty() {
        return true;
    }
    if FROZEN_ARCHIVE_PATHS.iter().any(|&p| {
        if p.ends_with('/') {
            trimmed.starts_with(p)
        } else {
            trimmed == p
        }
    }) {
        return true;
    }
    let parts: Vec<&str> = trimmed.split('/').collect();
    if parts
        .iter()
        .take(parts.len().saturating_sub(1))
        .any(|part| is_fix_excluded_dir(part))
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

/// Returns `true` when `rel_posix` is a supply-chain policy file that `--fix --check` validates
/// read-only (pure LF, no UTF-8 BOM, two-line file + SPDX header), while `--fix` must never
/// automatically rewrite on disk.
pub fn is_write_protected_policy_path(rel_posix: &str) -> bool {
    let trimmed = rel_posix.trim_start_matches("./");
    trimmed.rsplit('/').next() == Some("deny.toml")
}

/// Returns the mandatory two-line header comment prefix (`"//"` or `"#"`) for `rel_posix`,
/// or `None` for files that do not carry code/config headers (such as Markdown or `.txt`).
pub fn header_prefix_for_rel_path(rel_posix: &str) -> Option<&'static str> {
    if HASH_HEADER_EXTRA_REL_PATHS.contains(&rel_posix) {
        return Some("#");
    }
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

/// Pure in-memory normalization of UTF-8 BOM, LF line endings, and mandatory two-line file +
/// SPDX headers.
pub fn normalize_file_hygiene(rel_posix: &str, raw: &[u8]) -> FileHygieneOutcome {
    if raw.is_empty() || raw.contains(&0) {
        return FileHygieneOutcome::SkippedBinaryOrNonUtf8;
    }
    let Ok(text) = std::str::from_utf8(raw) else {
        return FileHygieneOutcome::SkippedBinaryOrNonUtf8;
    };

    let (body_text, bom_stripped) = match text.strip_prefix('\u{feff}') {
        Some(stripped) => (stripped, true),
        None => (text, false),
    };

    let lf_text = normalize_to_lf(body_text);
    let lf_changed = lf_text != body_text;

    let Some(prefix) = header_prefix_for_rel_path(rel_posix) else {
        return match (bom_stripped, lf_changed) {
            (true, true) => FileHygieneOutcome::Updated(
                lf_text.into_bytes(),
                "stripped UTF-8 BOM and normalized line endings to LF".into(),
            ),
            (true, false) => {
                FileHygieneOutcome::Updated(lf_text.into_bytes(), "stripped UTF-8 BOM".into())
            }
            (false, true) => FileHygieneOutcome::Updated(
                lf_text.into_bytes(),
                "normalized line endings to LF".into(),
            ),
            (false, false) => FileHygieneOutcome::Unchanged,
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
        let reason = match (bom_stripped, lf_changed, header_reason) {
            (true, true, Some(h)) => format!("stripped UTF-8 BOM, normalized LF, and {h}"),
            (true, true, None) => {
                "stripped UTF-8 BOM and normalized line endings to LF".to_string()
            }
            (true, false, Some(h)) => format!("stripped UTF-8 BOM and {h}"),
            (true, false, None) => "stripped UTF-8 BOM".to_string(),
            (false, true, Some(h)) => format!("normalized LF and {h}"),
            (false, true, None) => "normalized line endings to LF".to_string(),
            (false, false, Some(h)) => h.to_string(),
            (false, false, None) => "normalized trailing newline".to_string(),
        };
        FileHygieneOutcome::Updated(out_bytes, reason)
    }
}

fn enumerate_repo_files(root: &Path) -> Vec<String> {
    let tree = RepoTree::scan(root).unwrap_or_else(|_| RepoTree::scan_fallback(root));
    tree.files
        .into_iter()
        .map(|f| f.rel)
        .filter(|norm| !should_skip_rel_path(norm))
        .collect()
}

fn audit_git_index_lf_eol(root: &Path) -> Vec<String> {
    if !root.join(".git").exists() {
        return Vec::new();
    }
    let Ok(output) = Command::new("git")
        .args(["ls-files", "--eol"])
        .current_dir(root)
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let mut violations = Vec::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        let Some((meta, path)) = line.split_once('\t') else {
            continue;
        };
        if should_skip_rel_path(path) {
            continue;
        }
        let index_eol = meta.split_whitespace().next().unwrap_or("");
        if matches!(index_eol, "i/crlf" | "i/mixed") {
            violations.push(format!(
                "{path}: git index carries non-LF line endings (`{index_eol}`)"
            ));
        }
    }
    violations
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
                if is_write_protected_policy_path(&rel) {
                    summary.skipped_protected += 1;
                    match mode {
                        FixMode::Apply => {
                            summary.warnings.push(format!(
                                "[xtask --fix] Warning: {rel}: write-protected policy file \
                                 needs manual fix ({reason}); left untouched"
                            ));
                        }
                        FixMode::Check => {
                            summary.modified += 1;
                            summary.violations.push(format!(
                                "{rel}: write-protected policy file needs manual fix ({reason})"
                            ));
                        }
                    }
                } else {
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
    }

    if mode == FixMode::Check {
        summary.violations.extend(audit_git_index_lf_eol(root));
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

fn fmt_if_drifted(
    root: &Path,
    bin: &str,
    check_args: &[String],
    apply_args: &[String],
    label: &str,
) -> Result<usize, String> {
    let check = Command::new(bin)
        .args(check_args)
        .current_dir(root)
        .output()
        .map_err(|e| format!("{label} check failed to launch: {e}"))?;
    if !check.status.success() {
        run_formatter_cmd(bin, apply_args, root, label)?;
        return Ok(1);
    }
    Ok(0)
}

fn run_rust_formatters(root: &Path) -> Result<usize, String> {
    let mut ran = fmt_if_drifted(
        root,
        "cargo",
        &["fmt".into(), "--all".into(), "--".into(), "--check".into()],
        &["fmt".into(), "--all".into()],
        "cargo fmt --all",
    )?;

    for sub in SUB_MANIFESTS {
        if sub.kind == SubManifestKind::IsolatedWorkspace && root.join(sub.manifest_rel).is_file() {
            ran += fmt_if_drifted(
                root,
                "cargo",
                &[
                    "fmt".into(),
                    "--manifest-path".into(),
                    sub.manifest_rel.into(),
                    "--".into(),
                    "--check".into(),
                ],
                &[
                    "fmt".into(),
                    "--manifest-path".into(),
                    sub.manifest_rel.into(),
                ],
                &format!("cargo fmt ({})", sub.dir),
            )?;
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
            let mut apply_args = vec!["--edition".into(), "2024".into()];
            apply_args.extend(fuzz_files);
            ran += fmt_if_drifted(root, "rustfmt", &check_args, &apply_args, "rustfmt (fuzz)")?;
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
    let pre_fmt_warnings = summary.warnings.len();

    for w in &summary.warnings {
        eprintln!("{w}");
    }

    match mode {
        FixMode::Check => {
            if summary.violations.is_empty() {
                println!(
                    "Repository LF, no-BOM, and two-line SPDX header checks passed \
                     ({} file(s) scanned, 0 violations).",
                    summary.scanned
                );
            } else {
                eprintln!(
                    "Error: repository LF, BOM, or two-line SPDX header violations detected \
                     ({} issue(s)):",
                    summary.violations.len()
                );
                for v in &summary.violations {
                    eprintln!("  {v}");
                }
                if summary.skipped_protected > 0 {
                    eprintln!(
                        "Note: write-protected supply-chain policy files (`deny.toml`) are never \
                         rewritten by `cargo xtask --fix` and must be fixed manually."
                    );
                }
                if summary.violations.len() > summary.skipped_protected {
                    eprintln!("Hint: run `cargo xtask --fix` locally to apply safe hygiene fixes.");
                }
            }
        }
        FixMode::Apply => {
            let rust_runs = run_rust_formatters(root)?;
            let cpp_updates = run_clang_format_mtime_safe(root, &mut summary.warnings)?;
            for w in summary.warnings.iter().skip(pre_fmt_warnings) {
                eprintln!("{w}");
            }
            println!(
                "xtask --fix completed: scanned={} hygiene_updated={} spdx_skipped={} \
                 protected_skipped={} rustfmt_passes={} clang_format_updated={}.",
                summary.scanned,
                summary.modified,
                summary.skipped_spdx,
                summary.skipped_protected,
                rust_runs,
                cpp_updates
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
        assert!(!should_skip_rel_path("deny.toml"));
        assert!(!should_skip_rel_path("archive/eval/candle_eval/deny.toml"));
        assert!(is_write_protected_policy_path("deny.toml"));
        assert!(is_write_protected_policy_path(
            "archive/eval/candle_eval/deny.toml"
        ));
        assert!(!is_write_protected_policy_path("Cargo.toml"));
        assert_eq!(header_prefix_for_rel_path("deny.toml"), Some("#"));
        assert_eq!(
            header_prefix_for_rel_path("archive/eval/candle_eval/deny.toml"),
            Some("#")
        );
        assert!(should_skip_rel_path("docs/paper/en/paper.tex"));
        assert!(should_skip_rel_path(
            "archive/fixtures/gcso_eval_samples.txt"
        ));
        assert!(should_skip_rel_path("archive/eval/benchmarks.md"));
        assert!(should_skip_rel_path(
            "adapters/llm/src/pooling/startup_prior_probes.txt"
        ));
        assert!(!should_skip_rel_path("ffi/include/liminika/lmnk_abi.h"));
        assert!(should_skip_rel_path("CITATION.cff"));
        assert!(should_skip_rel_path("LICENSE-MIT"));
        assert!(should_skip_rel_path("LICENSE.md"));
        assert!(should_skip_rel_path("cache/foo.lmnkc"));
        assert!(should_skip_rel_path("local/ov.lmnkl"));
        assert!(should_skip_rel_path("pkg/out.lmnkp"));
        assert!(!should_skip_rel_path("examples/spec/demo.lmnk"));
        assert!(should_skip_rel_path("scripts/run.bat"));
        assert!(should_skip_rel_path(".agent/local_notes.md"));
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

    #[test]
    fn strips_utf8_bom_for_header_and_markdown_files() {
        let md_bom = b"\xEF\xBB\xBF# Title\n";
        let FileHygieneOutcome::Updated(md_out, md_reason) =
            normalize_file_hygiene("README.md", md_bom)
        else {
            panic!("expected UTF-8 BOM strip on markdown");
        };
        assert_eq!(md_out, b"# Title\n");
        assert_eq!(md_reason, "stripped UTF-8 BOM");

        let md_bom_crlf = b"\xEF\xBB\xBF# Title\r\n";
        let FileHygieneOutcome::Updated(md_out2, md_reason2) =
            normalize_file_hygiene("README.md", md_bom_crlf)
        else {
            panic!("expected BOM + CRLF normalization on markdown");
        };
        assert_eq!(md_out2, b"# Title\n");
        assert!(md_reason2.contains("UTF-8 BOM") && md_reason2.contains("LF"));

        let deny_bom =
            b"\xEF\xBB\xBF# name: deny.toml\n# SPDX-License-Identifier: MIT OR Apache-2.0\n\n[licenses]\n";
        let FileHygieneOutcome::Updated(deny_out, deny_reason) =
            normalize_file_hygiene("deny.toml", deny_bom)
        else {
            panic!("expected UTF-8 BOM detection on deny.toml");
        };
        assert_eq!(
            deny_out,
            b"# name: deny.toml\n# SPDX-License-Identifier: MIT OR Apache-2.0\n\n[licenses]\n"
        );
        assert_eq!(deny_reason, "stripped UTF-8 BOM");
    }

    #[test]
    fn deny_toml_files_checked_read_only_and_never_rewritten_by_apply() {
        let uniq = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp = std::env::temp_dir().join(format!("lmnk_xtask_fix_deny_test_{uniq}"));
        fs::create_dir_all(tmp.join("archive/eval/candle_eval")).unwrap();
        fs::create_dir_all(tmp.join("src")).unwrap();

        let root_deny = tmp.join("deny.toml");
        let eval_deny = tmp.join("archive/eval/candle_eval/deny.toml");
        let src_file = tmp.join("src/ok.rs");

        // 1. Clean deny.toml files pass `--fix --check` and stay untouched in `--fix`.
        let valid_root = concat!(
            "# name: deny.toml\n",
            "# SPDX-License-Identifier: MIT OR Apache-2.0\n\n",
            "[licenses]\n",
        )
        .as_bytes();
        let valid_eval = concat!(
            "# name: archive/eval/candle_eval/deny.toml\n",
            "# SPDX-License-Identifier: MIT OR Apache-2.0\n\n",
            "[licenses]\n",
        )
        .as_bytes();
        let valid_src = concat!(
            "// name: src/ok.rs\n",
            "// SPDX-License-Identifier: MIT OR Apache-2.0\n\n",
            "pub fn ok() {}\n",
        )
        .as_bytes();
        fs::write(&root_deny, valid_root).unwrap();
        fs::write(&eval_deny, valid_eval).unwrap();
        fs::write(&src_file, valid_src).unwrap();

        let clean_check = run_hygiene_pass(&tmp, FixMode::Check).unwrap();
        assert_eq!(clean_check.scanned, 3);
        assert_eq!(clean_check.modified, 0);
        assert_eq!(clean_check.skipped_protected, 0);
        assert!(clean_check.violations.is_empty());

        // 2. CRLF on root deny.toml + stale header path on candle_eval deny.toml + CRLF on
        //    src/ok.rs: Check must fail closed on all three; Apply must fix ONLY src/ok.rs and
        //    leave both deny.toml files byte-for-byte identical.
        let crlf_root = concat!(
            "# name: deny.toml\r\n",
            "# SPDX-License-Identifier: MIT OR Apache-2.0\r\n\r\n",
            "[licenses]\r\n",
        )
        .as_bytes();
        let stale_eval = concat!(
            "# name: eval/candle_eval/deny.toml\n",
            "# SPDX-License-Identifier: MIT OR Apache-2.0\n\n",
            "[licenses]\n",
        )
        .as_bytes();
        let crlf_src = concat!(
            "// name: src/ok.rs\r\n",
            "// SPDX-License-Identifier: MIT OR Apache-2.0\r\n\r\n",
            "pub fn ok() {}\r\n",
        )
        .as_bytes();
        fs::write(&root_deny, crlf_root).unwrap();
        fs::write(&eval_deny, stale_eval).unwrap();
        fs::write(&src_file, crlf_src).unwrap();

        let bad_check = run_hygiene_pass(&tmp, FixMode::Check).unwrap();
        assert_eq!(bad_check.scanned, 3);
        assert_eq!(bad_check.modified, 3);
        assert_eq!(bad_check.skipped_protected, 2);
        assert_eq!(bad_check.violations.len(), 3);
        assert!(
            bad_check
                .violations
                .iter()
                .any(|v| v.starts_with("deny.toml:"))
        );
        assert!(
            bad_check
                .violations
                .iter()
                .any(|v| v.starts_with("archive/eval/candle_eval/deny.toml:"))
        );
        assert_eq!(fs::read(&root_deny).unwrap(), crlf_root);
        assert_eq!(fs::read(&eval_deny).unwrap(), stale_eval);

        let apply = run_hygiene_pass(&tmp, FixMode::Apply).unwrap();
        assert_eq!(apply.scanned, 3);
        assert_eq!(apply.modified, 1);
        assert_eq!(apply.skipped_protected, 2);
        assert_eq!(apply.warnings.len(), 2);
        assert_eq!(fs::read(&src_file).unwrap(), valid_src);
        assert_eq!(fs::read(&root_deny).unwrap(), crlf_root);
        assert_eq!(fs::read(&eval_deny).unwrap(), stale_eval);

        let post_apply_check = run_hygiene_pass(&tmp, FixMode::Check).unwrap();
        assert_eq!(post_apply_check.violations.len(), 2);
        assert_eq!(post_apply_check.skipped_protected, 2);

        // 3. UTF-8 BOM on both deny.toml files must be caught by Check and left untouched by Apply.
        let bom_root = concat!(
            "\u{feff}# name: deny.toml\n",
            "# SPDX-License-Identifier: MIT OR Apache-2.0\n\n",
            "[licenses]\n",
        )
        .as_bytes();
        let bom_eval = concat!(
            "\u{feff}# name: archive/eval/candle_eval/deny.toml\n",
            "# SPDX-License-Identifier: MIT OR Apache-2.0\n\n",
            "[licenses]\n",
        )
        .as_bytes();
        fs::write(&root_deny, bom_root).unwrap();
        fs::write(&eval_deny, bom_eval).unwrap();

        let bom_check = run_hygiene_pass(&tmp, FixMode::Check).unwrap();
        assert_eq!(bom_check.violations.len(), 2);
        assert_eq!(bom_check.skipped_protected, 2);
        assert!(bom_check.violations.iter().all(|v| v.contains("UTF-8 BOM")));

        let bom_apply = run_hygiene_pass(&tmp, FixMode::Apply).unwrap();
        assert_eq!(bom_apply.modified, 0);
        assert_eq!(bom_apply.skipped_protected, 2);
        assert_eq!(fs::read(&root_deny).unwrap(), bom_root);
        assert_eq!(fs::read(&eval_deny).unwrap(), bom_eval);

        let _ = fs::remove_dir_all(&tmp);
    }
}
