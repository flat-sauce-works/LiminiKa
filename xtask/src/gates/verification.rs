// name: xtask/src/gates/verification.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Verification Envelope gates enforcing:
//! 1. All 20 top-level [`INVARIANT_OBLIGATIONS`] anchors (Rust `#[test]` symbols, non-ignored
//!    status, `xtask` gates, CI jobs, `fuzz_target!` harnesses, `CMakeLists.txt` CTests, and
//!    local hardware E2E harnesses).
//! 2. Workspace-wide unauthorized `#[ignore]` / `#[cfg_attr(..., ignore)]` prohibition against
//!    [`GLOBAL_IGNORE_ALLOWLIST`] (preserving `#[cfg(test)]` modules while stripping comments and
//!    string literals).
//! 3. Complementary external-tool contracts inside `.github/workflows/ci.yml`.
//! 4. Repository-wide copyleft and non-permissive license keyword prohibition (`--check-copyleft`).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::envelope::{
    BINARY_OR_NON_LF_EXTS, COPYLEFT_FORBIDDEN_TOKENS, COPYLEFT_SCAN_EXCLUDED_PATHS, CoverageState,
    EXTERNAL_TOOL_CONTRACTS, ExternalToolContract, FIX_EXCLUDED_DIRS, GLOBAL_IGNORE_ALLOWLIST,
    IGNORE_SCAN_ROOTS, INVARIANT_OBLIGATIONS, IgnoredTestAllowEntry, InvariantObligation,
    VerificationAnchor,
};
use crate::scanner::{
    line_number_at, parse_ci_job_blocks, read_ident, rel_posix, skip_ws,
    strip_comments_and_literals_preserve_tests, walk_rs_files,
};

/// Registered static gate identifiers referenceable by [`VerificationAnchor::XtaskGate`].
pub const REGISTERED_XTASK_GATE_IDS: &[&str] = &[
    "dag",
    "copyleft",
    "purity",
    "unsafe_boundary",
    "clearance_confinement",
    "adapter_feature_isolation",
    "verification_envelope",
];

fn is_excluded_dir_name(name: &str) -> bool {
    FIX_EXCLUDED_DIRS.contains(&name)
        || name.starts_with("build-")
        || name.starts_with("cmake-build")
}

/// Pure scanner detecting copyleft or non-permissive license keywords in text.
pub fn scan_copyleft_keywords_in_text(text: &str, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        for &token in COPYLEFT_FORBIDDEN_TOKENS {
            if line.contains(token) {
                violations.push(format!(
                    "Copyleft gate: {rel_path}:{}: disallowed non-permissive license keyword \
                     `{token}`",
                    idx + 1
                ));
            }
        }
    }
    violations
}

fn walk_copyleft_candidates(repo_root: &Path, dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !is_excluded_dir_name(name) {
                walk_copyleft_candidates(repo_root, &path, out);
            }
            continue;
        }
        let rel = rel_posix(repo_root, &path);
        if COPYLEFT_SCAN_EXCLUDED_PATHS.contains(&rel.as_str()) {
            continue;
        }
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            let lower = ext.to_ascii_lowercase();
            if lower == "md" || BINARY_OR_NON_LF_EXTS.contains(&lower.as_str()) {
                continue;
            }
        }
        out.push(path);
    }
}

/// Scans all non-Markdown repository text files (excluding declared policy SSOTs) for copyleft or
/// non-permissive license keywords defined in [`COPYLEFT_FORBIDDEN_TOKENS`].
pub fn check_copyleft_keywords(repo_root: &Path) -> Vec<String> {
    let mut files = Vec::new();
    walk_copyleft_candidates(repo_root, repo_root, &mut files);
    files.sort_by_key(|p| rel_posix(repo_root, p));

    let mut violations = Vec::new();
    for path in files {
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        if bytes.contains(&0) {
            continue;
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };
        let rel = rel_posix(repo_root, &path);
        violations.extend(scan_copyleft_keywords_in_text(text, &rel));
    }
    violations
}

/// Extracts all outer attribute blocks `(start_byte, end_byte, compact_text)` from
/// comment/literal-stripped Rust source while preserving `#[cfg(test)]` modules.
fn iter_outer_attributes(code: &str) -> Vec<(usize, usize, String)> {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 1 < n {
        if bytes[i] == b'#' && bytes[i + 1] == b'[' {
            let start = i;
            let mut depth = 0usize;
            let mut j = i + 1;
            while j < n {
                if bytes[j] == b'[' {
                    depth += 1;
                } else if bytes[j] == b']' {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        j += 1;
                        break;
                    }
                }
                j += 1;
            }
            let compact: String = code[start..j]
                .chars()
                .filter(|c| !c.is_ascii_whitespace())
                .collect();
            out.push((start, j, compact));
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

fn attr_is_test_marker(compact: &str) -> bool {
    let Some(inner) = compact.strip_prefix("#[").and_then(|s| s.strip_suffix(']')) else {
        return false;
    };
    inner == "test" || inner.ends_with("::test")
}

fn attr_is_ignore_marker(compact: &str) -> bool {
    let Some(inner) = compact.strip_prefix("#[").and_then(|s| s.strip_suffix(']')) else {
        return false;
    };
    if inner == "ignore"
        || inner.starts_with("ignore=")
        || inner.ends_with("::ignore")
        || inner.contains("::ignore=")
    {
        return true;
    }
    if let Some(rest) = inner
        .strip_prefix("cfg_attr(")
        .and_then(|s| s.strip_suffix(')'))
        && let Some((_, attr_part)) = rest.split_once(',')
    {
        for item in attr_part.split(',') {
            let t = item.trim();
            if t == "ignore"
                || t.starts_with("ignore=")
                || t.ends_with("::ignore")
                || t.contains("::ignore=")
            {
                return true;
            }
        }
    }
    false
}

/// Finds the immediately following `fn <name>(` after an attribute ending at `attr_end`
/// (skipping stacked outer attributes and item qualifiers, never crossing `;` or `{` or `}`).
fn find_attached_fn_name(code: &str, attr_end: usize) -> Option<String> {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut pos = attr_end;
    while pos < n {
        pos = skip_ws(bytes, pos);
        if pos >= n {
            break;
        }
        if bytes[pos] == b';' || bytes[pos] == b'{' || bytes[pos] == b'}' {
            break;
        }
        if bytes[pos] == b'#' && pos + 1 < n && bytes[pos + 1] == b'[' {
            let mut depth = 0usize;
            pos += 1;
            while pos < n {
                if bytes[pos] == b'[' {
                    depth += 1;
                } else if bytes[pos] == b']' {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        pos += 1;
                        break;
                    }
                }
                pos += 1;
            }
            continue;
        }
        let Some((ident, next_pos)) = read_ident(code, pos) else {
            pos += 1;
            continue;
        };
        if ident == "fn" {
            let fn_pos = skip_ws(bytes, next_pos);
            if let Some((name, after_name)) = read_ident(code, fn_pos) {
                let p = skip_ws(bytes, after_name);
                if p < n && (bytes[p] == b'(' || bytes[p] == b'<') {
                    return Some(name.to_string());
                }
            }
            break;
        }
        if matches!(ident, "pub" | "async" | "const" | "unsafe" | "extern") {
            pos = next_pos;
            if ident == "pub" {
                let p = skip_ws(bytes, pos);
                if p < n && bytes[p] == b'(' {
                    let mut depth = 0usize;
                    let mut j = p;
                    while j < n {
                        if bytes[j] == b'(' {
                            depth += 1;
                        } else if bytes[j] == b')' {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                j += 1;
                                break;
                            }
                        }
                        j += 1;
                    }
                    pos = j;
                }
            }
            continue;
        }
        break;
    }
    None
}

/// Scans `raw_source` (preserving `#[cfg(test)]` modules while stripping comments and string
/// literals) for every `#[ignore]` or `#[cfg_attr(..., ignore)]` attribute and returns
/// `(1-based line, fn_name)` pairs.
pub fn scan_ignored_tests_in_source(raw_source: &str) -> Vec<(usize, String)> {
    let code = strip_comments_and_literals_preserve_tests(raw_source);
    let mut found = Vec::new();
    for (start, end, compact) in iter_outer_attributes(&code) {
        if attr_is_ignore_marker(&compact) {
            let lineno = line_number_at(&code, start);
            let fn_name =
                find_attached_fn_name(&code, end).unwrap_or_else(|| "<unattached>".to_string());
            found.push((lineno, fn_name));
        }
    }
    found
}

/// Verifies `raw_source` for a [`VerificationAnchor::RustTest`] symbol: locates `fn <fn_name>(`
/// (including inside `#[cfg(test)]`), checks its immediately preceding attribute block for `#[test]`,
/// and fails closed on `#[ignore]` unless `allow_ignored` is `true`.
pub fn verify_rust_test_anchor_in_source(
    raw_source: &str,
    rel_path: &str,
    fn_name: &str,
    allow_ignored: bool,
    obligation_id: &str,
) -> Vec<String> {
    let code = strip_comments_and_literals_preserve_tests(raw_source);
    let bytes = code.as_bytes();
    let n = bytes.len();
    let attrs = iter_outer_attributes(&code);

    let mut pos = 0usize;
    let mut matched_fn_offset: Option<usize> = None;
    while pos < n {
        if let Some((ident, next_pos)) = read_ident(&code, pos) {
            if ident == "fn" {
                let name_pos = skip_ws(bytes, next_pos);
                if let Some((cand, after_name)) = read_ident(&code, name_pos) {
                    let after_ws = skip_ws(bytes, after_name);
                    if cand == fn_name
                        && after_ws < n
                        && (bytes[after_ws] == b'(' || bytes[after_ws] == b'<')
                    {
                        matched_fn_offset = Some(pos);
                        break;
                    }
                }
            }
            pos = next_pos;
        } else {
            pos += 1;
        }
    }

    let Some(fn_offset) = matched_fn_offset else {
        return vec![format!(
            "Verification envelope ({obligation_id}): missing RustTest anchor `fn {fn_name}` in \
             `{rel_path}`"
        )];
    };

    // Walk backwards from `fn_offset` to the previous item boundary (`}` or `;`) to isolate the
    // attribute block strictly attached to `fn <fn_name>`.
    let mut boundary = 0usize;
    let mut b = fn_offset;
    while b > 0 {
        b -= 1;
        if bytes[b] == b'}' || bytes[b] == b';' {
            boundary = b + 1;
            break;
        }
    }

    let mut has_test_attr = false;
    let mut has_ignore_attr = false;
    for &(start, end, ref compact) in &attrs {
        if start >= boundary && end <= fn_offset {
            if attr_is_test_marker(compact) {
                has_test_attr = true;
            }
            if attr_is_ignore_marker(compact) {
                has_ignore_attr = true;
            }
        }
    }

    let mut violations = Vec::new();
    let lineno = line_number_at(&code, fn_offset);
    if !has_test_attr {
        violations.push(format!(
            "Verification envelope ({obligation_id}): `{rel_path}:{lineno}` `fn {fn_name}` is \
             missing a preceding `#[test]` attribute"
        ));
    }
    if has_ignore_attr && !allow_ignored {
        violations.push(format!(
            "Verification envelope ({obligation_id}): `{rel_path}:{lineno}` `fn {fn_name}` carries \
             unauthorized `#[ignore]` (allow_ignored = false)"
        ));
    }
    violations
}

/// Checks all `.rs` files under [`IGNORE_SCAN_ROOTS`] against `allowlist`, failing closed on both
/// unauthorized `#[ignore]` attributes and stale allowlist entries.
pub fn check_global_ignore_allowlist(
    repo_root: &Path,
    allowlist: &[IgnoredTestAllowEntry],
) -> Vec<String> {
    let mut allowed: Vec<(&str, &str, bool)> = allowlist
        .iter()
        .map(|entry| (entry.file, entry.fn_name, false))
        .collect();

    let mut violations = Vec::new();
    for &root_rel in IGNORE_SCAN_ROOTS {
        let dir = repo_root.join(root_rel);
        if !dir.is_dir() {
            continue;
        }
        for rs_file in walk_rs_files(&dir) {
            let rel = rel_posix(repo_root, &rs_file);
            let Ok(raw) = fs::read_to_string(&rs_file) else {
                continue;
            };
            for (lineno, fn_name) in scan_ignored_tests_in_source(&raw) {
                if let Some((_, _, seen)) = allowed
                    .iter_mut()
                    .find(|(file, name, _)| *file == rel.as_str() && *name == fn_name.as_str())
                {
                    *seen = true;
                } else {
                    violations.push(format!(
                        "Global #[ignore] gate: {rel}:{lineno}: unauthorized ignored test \
                         `{fn_name}` (not registered in GLOBAL_IGNORE_ALLOWLIST)"
                    ));
                }
            }
        }
    }

    for (file, fn_name, seen) in allowed {
        if !seen {
            violations.push(format!(
                "Global #[ignore] gate: stale GLOBAL_IGNORE_ALLOWLIST entry `{file}::{fn_name}` \
                 no longer matches an ignored test"
            ));
        }
    }

    violations
}

/// Verifies external-tool CI contracts against `.github/workflows/ci.yml` text.
pub fn check_external_tool_contracts_in_yaml(
    ci_yaml: &str,
    contracts: &[ExternalToolContract],
) -> Vec<String> {
    let jobs = parse_ci_job_blocks(ci_yaml);
    let mut violations = Vec::new();
    for contract in contracts {
        let Some(block) = jobs.get(contract.ci_job) else {
            violations.push(format!(
                "External-tool contract gate: CI job `{}` required by `{}` is missing from \
                 .github/workflows/ci.yml",
                contract.ci_job, contract.name
            ));
            continue;
        };
        for &tok in contract.required_tokens {
            if !block.contains(tok) {
                violations.push(format!(
                    "External-tool contract gate: CI job `{}` is missing required `{}` token \
                     `{tok}`",
                    contract.ci_job, contract.name
                ));
            }
        }
    }
    violations
}

/// Verifies all [`ExternalToolContract`] entries in [`EXTERNAL_TOOL_CONTRACTS`] against
/// `.github/workflows/ci.yml`.
pub fn check_external_tool_contracts(repo_root: &Path) -> Vec<String> {
    let ci_path = repo_root.join(".github/workflows/ci.yml");
    let Ok(ci_yaml) = fs::read_to_string(&ci_path) else {
        return vec!["External-tool contract gate: missing `.github/workflows/ci.yml`".to_string()];
    };
    check_external_tool_contracts_in_yaml(&ci_yaml, EXTERNAL_TOOL_CONTRACTS)
}

/// Verifies every obligation and typed anchor in [`INVARIANT_OBLIGATIONS`].
pub fn check_invariant_obligations(
    repo_root: &Path,
    obligations: &[InvariantObligation],
) -> Vec<String> {
    let mut violations = Vec::new();
    let ci_yaml =
        fs::read_to_string(repo_root.join(".github/workflows/ci.yml")).unwrap_or_default();
    let ci_jobs = parse_ci_job_blocks(&ci_yaml);
    let mut seen_ids = BTreeSet::new();

    for ob in obligations {
        if !seen_ids.insert(ob.id) {
            violations.push(format!(
                "Verification envelope: duplicate invariant ID `{}`",
                ob.id
            ));
        }
        if ob.failure_symptom.trim().is_empty() {
            violations.push(format!(
                "Verification envelope ({}): empty `failure_symptom`",
                ob.id
            ));
        }
        if ob.anchors.is_empty() {
            violations.push(format!(
                "Verification envelope ({}): invariant declares zero verification anchors",
                ob.id
            ));
        }

        let mut has_fuzz_anchor = false;
        let mut has_ctest_or_ffi_anchor = false;
        for anchor in ob.anchors {
            match *anchor {
                VerificationAnchor::RustTest {
                    file,
                    fn_name,
                    allow_ignored,
                } => {
                    if file.contains("crates/ffi/") {
                        has_ctest_or_ffi_anchor = true;
                    }
                    let path = repo_root.join(file);
                    let Ok(raw) = fs::read_to_string(&path) else {
                        violations.push(format!(
                            "Verification envelope ({}): missing RustTest file `{file}`",
                            ob.id
                        ));
                        continue;
                    };
                    violations.extend(verify_rust_test_anchor_in_source(
                        &raw,
                        file,
                        fn_name,
                        allow_ignored,
                        ob.id,
                    ));
                }
                VerificationAnchor::XtaskGate { gate_id, file } => {
                    if !REGISTERED_XTASK_GATE_IDS.contains(&gate_id) {
                        violations.push(format!(
                            "Verification envelope ({}): unknown XtaskGate `{gate_id}`",
                            ob.id
                        ));
                    }
                    if !repo_root.join(file).is_file() {
                        violations.push(format!(
                            "Verification envelope ({}): missing XtaskGate file `{file}`",
                            ob.id
                        ));
                    }
                }
                VerificationAnchor::CiJob { job_id } => {
                    if !ci_jobs.contains_key(job_id) {
                        violations.push(format!(
                            "Verification envelope ({}): missing CI job `{job_id}` in \
                             .github/workflows/ci.yml",
                            ob.id
                        ));
                    }
                }
                VerificationAnchor::FuzzTarget { file } => {
                    has_fuzz_anchor = true;
                    let path = repo_root.join(file);
                    let Ok(raw) = fs::read_to_string(&path) else {
                        violations.push(format!(
                            "Verification envelope ({}): missing FuzzTarget file `{file}`",
                            ob.id
                        ));
                        continue;
                    };
                    if !raw.contains("fuzz_target!") {
                        violations.push(format!(
                            "Verification envelope ({}): `{file}` does not invoke `fuzz_target!`",
                            ob.id
                        ));
                    }
                }
                VerificationAnchor::CTest {
                    cmake_file,
                    test_name,
                } => {
                    has_ctest_or_ffi_anchor = true;
                    let path = repo_root.join(cmake_file);
                    let Ok(raw) = fs::read_to_string(&path) else {
                        violations.push(format!(
                            "Verification envelope ({}): missing CMake file `{cmake_file}`",
                            ob.id
                        ));
                        continue;
                    };
                    let needle = format!("NAME {test_name}");
                    if !raw.contains("add_test(") || !raw.contains(&needle) {
                        violations.push(format!(
                            "Verification envelope ({}): missing CTest `{test_name}` in \
                             `{cmake_file}`",
                            ob.id
                        ));
                    }
                }
                VerificationAnchor::LocalHardwareE2E { file, .. } => {
                    if !repo_root.join(file).is_file() {
                        violations.push(format!(
                            "Verification envelope ({}): missing LocalHardwareE2E file `{file}`",
                            ob.id
                        ));
                    }
                }
            }
        }

        if ob.coverage.fuzz == CoverageState::Covered && !has_fuzz_anchor {
            violations.push(format!(
                "Verification envelope ({}): coverage.fuzz is Covered but no FuzzTarget anchor \
                 is registered",
                ob.id
            ));
        }
        if ob.coverage.c_abi == CoverageState::Covered && !has_ctest_or_ffi_anchor {
            violations.push(format!(
                "Verification envelope ({}): coverage.c_abi is Covered but no CTest/FFI anchor \
                 is registered",
                ob.id
            ));
        }
    }

    violations
}

/// Runs all verification-envelope gates across the repository.
pub fn run_verification_envelope_checks(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    violations.extend(check_copyleft_keywords(repo_root));
    violations.extend(check_global_ignore_allowlist(
        repo_root,
        GLOBAL_IGNORE_ALLOWLIST,
    ));
    violations.extend(check_external_tool_contracts(repo_root));
    violations.extend(check_invariant_obligations(
        repo_root,
        INVARIANT_OBLIGATIONS,
    ));
    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_control_unauthorized_ignore_caught_in_unit_and_integration_tests() {
        let unit_src = r##"
pub fn prod() {}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore]
    fn hidden_unit_skip() {}

    #[test]
    #[cfg_attr(not(miri), ignore = "sneaky")]
    fn sneaky_cfg_attr_skip() {}

    #[test]
    fn literal_and_comment_must_not_false_positive() {
        // #[ignore]
        let _s = "#[ignore]\nfn fake() {}";
    }
}
"##;
        let found = scan_ignored_tests_in_source(unit_src);
        let names: Vec<&str> = found.iter().map(|(_, n)| n.as_str()).collect();
        assert_eq!(names, vec!["hidden_unit_skip", "sneaky_cfg_attr_skip"]);
    }

    #[test]
    fn positive_control_rust_test_anchor_rejects_missing_unmarked_or_ignored_fn() {
        let src = r#"
#[test]
fn real_test() {}

fn helper_not_a_test() {}

#[test]
#[ignore = "disabled"]
fn ignored_anchor() {}
"#;
        assert!(
            verify_rust_test_anchor_in_source(src, "t.rs", "real_test", false, "INV-X").is_empty()
        );
        assert!(
            !verify_rust_test_anchor_in_source(src, "t.rs", "nonexistent_fn", false, "INV-X")
                .is_empty()
        );
        assert!(
            !verify_rust_test_anchor_in_source(src, "t.rs", "helper_not_a_test", false, "INV-X")
                .is_empty()
        );
        assert!(
            !verify_rust_test_anchor_in_source(src, "t.rs", "ignored_anchor", false, "INV-X")
                .is_empty()
        );
        assert!(
            verify_rust_test_anchor_in_source(src, "t.rs", "ignored_anchor", true, "INV-X")
                .is_empty()
        );
    }

    #[test]
    fn positive_control_copyleft_scanner_rejects_injected_non_permissive_keywords() {
        let gpl = ["// SPDX-License-Identifier: ", "GP", "L-3.0\n"].concat();
        let agpl = ["// license = ", "AGP", "L-3.0\n"].concat();
        let cc_nc = ["// ", "CC-B", "Y-NC-4.0\n"].concat();
        let clean = "// SPDX-License-Identifier: MIT OR Apache-2.0\n";

        assert!(!scan_copyleft_keywords_in_text(&gpl, "bad.rs").is_empty());
        assert!(!scan_copyleft_keywords_in_text(&agpl, "bad2.rs").is_empty());
        assert!(!scan_copyleft_keywords_in_text(&cc_nc, "bad3.rs").is_empty());
        assert!(scan_copyleft_keywords_in_text(clean, "ok.rs").is_empty());
    }

    #[test]
    fn positive_control_external_tool_contract_rejects_missing_ci_job_or_token() {
        let truncated_ci = r#"
jobs:
  license-ip-gate:
    steps:
      - run: echo "oops removed deny"
"#;
        let v = check_external_tool_contracts_in_yaml(truncated_ci, EXTERNAL_TOOL_CONTRACTS);
        assert!(
            v.iter().any(|msg| msg.contains("cargo-deny")),
            "expected missing cargo-deny contract violation, got: {v:?}"
        );
        assert!(
            v.iter().any(|msg| msg.contains("lychee")),
            "expected missing lychee contract violation, got: {v:?}"
        );
    }
}
