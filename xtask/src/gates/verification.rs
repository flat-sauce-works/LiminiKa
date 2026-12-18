// name: xtask/src/gates/verification.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Verification Envelope gates enforcing:
//! 1. All 23 top-level [`INVARIANT_OBLIGATIONS`] anchors (Rust `#[test]` symbols, non-ignored
//!    status, `xtask` gates, CI jobs, `fuzz_target!` harnesses, `CMakeLists.txt` CTests, and
//!    local hardware E2E harnesses).
//! 2. Workspace-wide unauthorized `#[ignore]` / `#[cfg_attr(..., ignore)]` prohibition against
//!    [`GLOBAL_IGNORE_ALLOWLIST`] (preserving `#[cfg(test)]` modules while stripping comments and
//!    string literals).
//! 3. Complementary external-tool contracts inside `.github/workflows/ci.yml`.
//! 4. Repository-wide copyleft and non-permissive license keyword prohibition (`--check-copyleft`).

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::envelope::{
    BINARY_OR_NON_LF_EXTS, BOUNDARY_CELLS, BoundaryCellSpec, CI_WORKFLOW_REL_PATH,
    COPYLEFT_FORBIDDEN_TOKENS, COPYLEFT_SCAN_EXCLUDED_PATHS, CircularSegment, CoverageState,
    EXTERNAL_TOOL_CONTRACTS, EnvelopeBranch, ExternalToolContract, GLOBAL_IGNORE_ALLOWLIST,
    IGNORE_SCAN_ROOTS, INVARIANT_OBLIGATIONS, IgnoredTestAllowEntry, InvariantObligation,
    MAX_BOUNDARY_CELLS, MIN_BOUNDARY_CELLS, REGISTERED_XTASK_GATE_IDS, VerificationAnchor,
};
#[cfg(test)]
use crate::scanner::ParsedRustFile;
use crate::scanner::{
    RepoTree, line_number_at, parse_ci_job_blocks, read_ident, skip_ws, strip_hash_comments,
};

/// Pure scanner detecting copyleft or non-permissive license keywords in text (case-insensitive).
pub fn scan_copyleft_keywords_in_text(text: &str, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let lower_line = line.to_ascii_lowercase();
        for &token in COPYLEFT_FORBIDDEN_TOKENS {
            let lower_tok = token.to_ascii_lowercase();
            if lower_line.contains(&lower_tok) {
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

/// Scans all non-Markdown repository text files in `tree` (excluding declared policy SSOTs) for
/// copyleft or non-permissive license keywords defined in [`COPYLEFT_FORBIDDEN_TOKENS`].
pub fn check_copyleft_keywords_in_tree(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    for file in &tree.files {
        let rel = file.rel.as_str();
        if COPYLEFT_SCAN_EXCLUDED_PATHS.contains(&rel) {
            continue;
        }
        if let Some((_, ext)) = rel.rsplit_once('.') {
            let lower = ext.to_ascii_lowercase();
            if lower == "md" || BINARY_OR_NON_LF_EXTS.contains(&lower.as_str()) {
                continue;
            }
        }
        let full = repo_root.join(rel);
        let bytes = match fs::read(&full) {
            Ok(b) => b,
            Err(e) => {
                violations.push(format!("Copyleft gate: failed to read `{rel}`: {e}"));
                continue;
            }
        };
        if bytes.contains(&0) {
            continue;
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };
        violations.extend(scan_copyleft_keywords_in_text(text, rel));
    }
    violations
}

/// Scans all non-Markdown repository text files (driven by `.gitignore` [`RepoTree`]) for copyleft
/// or non-permissive license keywords defined in [`COPYLEFT_FORBIDDEN_TOKENS`].
pub fn check_copyleft_keywords(repo_root: &Path) -> Vec<String> {
    match RepoTree::scan(repo_root) {
        Ok(tree) => check_copyleft_keywords_in_tree(repo_root, &tree),
        Err(e) => vec![format!(
            "Copyleft gate: failed to scan repository tree: {e}"
        )],
    }
}

/// Extracts all outer attribute blocks `(start_byte, end_byte, compact_text)` from
/// comment/literal-stripped Rust source while preserving `#[cfg(test)]` modules.
/// Handles optional ASCII whitespace between `#` and `[` (e.g. `# [ignore]`).
fn iter_outer_attributes(code: &str) -> Vec<(usize, usize, String)> {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        if bytes[i] == b'#' {
            let start = i;
            let bracket_pos = skip_ws(bytes, i + 1);
            if bracket_pos < n && bytes[bracket_pos] == b'[' {
                let mut depth = 0usize;
                let mut j = bracket_pos;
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
                continue;
            }
        }
        i += 1;
    }
    out
}

fn attr_is_test_marker(compact: &str) -> bool {
    let Some(inner) = compact.strip_prefix("#[").and_then(|s| s.strip_suffix(']')) else {
        return false;
    };
    inner == "test" || inner.ends_with("::test")
}

/// Splits a compact (whitespace-free) comma-separated meta-item argument list at top-level commas,
/// respecting nested `(...)`, `[...]`, and `{...}` delimiters.
fn split_top_level_commas(input: &str) -> Vec<&str> {
    let bytes = input.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        match b {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                parts.push(&input[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    if start <= input.len() {
        parts.push(&input[start..]);
    }
    parts
}

/// Recursively inspects a compact (whitespace-free) Rust attribute meta-item for `ignore`,
/// `path::ignore`, `ignore = ...`, or arbitrarily nested / path-qualified `cfg_attr(..., ...)`.
fn meta_contains_ignore(meta: &str) -> bool {
    if meta == "ignore"
        || meta.starts_with("ignore=")
        || meta.ends_with("::ignore")
        || meta.contains("::ignore=")
    {
        return true;
    }
    if let Some(open_idx) = meta.find('(')
        && meta.ends_with(')')
    {
        let head = &meta[..open_idx];
        if head == "cfg_attr" || head.ends_with("::cfg_attr") {
            let inner = &meta[open_idx + 1..meta.len() - 1];
            let args = split_top_level_commas(inner);
            // Argument 0 is the cfg predicate; arguments 1.. are the conditionally applied attrs.
            for &attr_arg in args.iter().skip(1) {
                if !attr_arg.is_empty() && meta_contains_ignore(attr_arg) {
                    return true;
                }
            }
        }
    }
    false
}

fn attr_is_ignore_marker(compact: &str) -> bool {
    let Some(inner) = compact.strip_prefix("#[").and_then(|s| s.strip_suffix(']')) else {
        return false;
    };
    meta_contains_ignore(inner)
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
        if bytes[pos] == b'#' {
            let bracket_pos = skip_ws(bytes, pos + 1);
            if bracket_pos < n && bytes[bracket_pos] == b'[' {
                let mut depth = 0usize;
                pos = bracket_pos;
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
#[cfg(test)]
pub fn scan_ignored_tests_in_source(raw_source: &str) -> Vec<(usize, String)> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    let code = parsed.full_code();
    let mut found = Vec::new();
    for (start, end, compact) in iter_outer_attributes(code) {
        if attr_is_ignore_marker(&compact) {
            let lineno = line_number_at(code, start);
            let fn_name =
                find_attached_fn_name(code, end).unwrap_or_else(|| "<unattached>".to_string());
            found.push((lineno, fn_name));
        }
    }
    found
}

/// Test convenience wrapper around [`verify_rust_test_anchor_in_code`].
#[cfg(test)]
pub fn verify_rust_test_anchor_in_source(
    raw_source: &str,
    rel_path: &str,
    fn_name: &str,
    allow_ignored: bool,
    obligation_id: &str,
) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    verify_rust_test_anchor_in_code(
        parsed.full_code(),
        rel_path,
        fn_name,
        allow_ignored,
        obligation_id,
    )
}

/// Verifies pre-stripped `code` (`ParsedRustFile::full_code()`) for a [`VerificationAnchor::RustTest`]
/// symbol without re-lexing the file.
pub fn verify_rust_test_anchor_in_code(
    code: &str,
    rel_path: &str,
    fn_name: &str,
    allow_ignored: bool,
    obligation_id: &str,
) -> Vec<String> {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let attrs = iter_outer_attributes(code);

    let mut pos = 0usize;
    let mut matched_offsets: Vec<usize> = Vec::new();
    while pos < n {
        if let Some((ident, next_pos)) = read_ident(code, pos) {
            if ident == "fn" {
                let name_pos = skip_ws(bytes, next_pos);
                if let Some((cand, after_name)) = read_ident(code, name_pos) {
                    let after_ws = skip_ws(bytes, after_name);
                    if cand == fn_name
                        && after_ws < n
                        && (bytes[after_ws] == b'(' || bytes[after_ws] == b'<')
                    {
                        matched_offsets.push(pos);
                    }
                }
            }
            pos = next_pos;
        } else {
            pos += 1;
        }
    }

    if matched_offsets.is_empty() {
        return vec![format!(
            "Verification envelope ({obligation_id}): missing RustTest anchor `fn {fn_name}` in \
             `{rel_path}`"
        )];
    }

    let mut violations = Vec::new();
    let mut any_has_test_attr = false;
    for fn_offset in matched_offsets {
        let mut boundary = 0usize;
        let mut b = fn_offset;
        while b > 0 {
            b -= 1;
            if bytes[b] == b'{' || bytes[b] == b'}' || bytes[b] == b';' {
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
        if has_test_attr {
            any_has_test_attr = true;
        }
        if has_ignore_attr && !allow_ignored {
            let lineno = line_number_at(code, fn_offset);
            violations.push(format!(
                "Verification envelope ({obligation_id}): `{rel_path}:{lineno}` `fn {fn_name}` \
                 carries unauthorized `#[ignore]` (allow_ignored = false)"
            ));
        }
    }

    if !any_has_test_attr {
        violations.push(format!(
            "Verification envelope ({obligation_id}): `{rel_path}` `fn {fn_name}` is missing a \
             preceding `#[test]` attribute"
        ));
    }
    violations
}

/// Checks all `.rs` files under [`IGNORE_SCAN_ROOTS`] against `allowlist`, failing closed on both
/// unauthorized `#[ignore]` attributes and stale allowlist entries, using the shared [`RepoTree`].
pub fn check_global_ignore_allowlist(
    repo_root: &Path,
    tree: &RepoTree,
    allowlist: &[IgnoredTestAllowEntry],
) -> Vec<String> {
    let mut allowed: Vec<(&str, &str, bool)> = allowlist
        .iter()
        .map(|entry| (entry.file, entry.fn_name, false))
        .collect();

    let mut violations = Vec::new();
    for &root_rel in IGNORE_SCAN_ROOTS {
        for rel in tree.rs_files_under(root_rel) {
            let parsed = match tree.parsed_rust(repo_root, rel) {
                Ok(p) => p,
                Err(e) => {
                    violations.push(format!(
                        "Global #[ignore] gate: failed to read `{rel}`: {e}"
                    ));
                    continue;
                }
            };
            let code = parsed.full_code();
            for (start, end, compact) in iter_outer_attributes(code) {
                if attr_is_ignore_marker(&compact) {
                    let lineno = line_number_at(code, start);
                    let fn_name = find_attached_fn_name(code, end)
                        .unwrap_or_else(|| "<unattached>".to_string());
                    if let Some((_, _, seen)) = allowed
                        .iter_mut()
                        .find(|(file, name, _)| *file == rel && *name == fn_name.as_str())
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

/// Verifies external-tool CI contracts against `.github/workflows/ci.yml` text (ignoring YAML `#`
/// comments so commented-out invocations cannot satisfy contracts).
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
                 {CI_WORKFLOW_REL_PATH}",
                contract.ci_job, contract.name
            ));
            continue;
        };
        let active_block = strip_hash_comments(block);
        for &tok in contract.required_tokens {
            if !active_block.contains(tok) {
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
    let ci_path = repo_root.join(CI_WORKFLOW_REL_PATH);
    let Ok(ci_yaml) = fs::read_to_string(&ci_path) else {
        return vec![format!(
            "External-tool contract gate: missing `{CI_WORKFLOW_REL_PATH}`"
        )];
    };
    check_external_tool_contracts_in_yaml(&ci_yaml, EXTERNAL_TOOL_CONTRACTS)
}

fn is_valid_slug(slug: &str) -> bool {
    !slug.is_empty()
        && !slug.starts_with('-')
        && !slug.ends_with('-')
        && slug
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// Verifies every obligation and typed anchor in [`INVARIANT_OBLIGATIONS`] using [`RepoTree`].
pub fn check_invariant_obligations(
    repo_root: &Path,
    tree: &RepoTree,
    obligations: &[InvariantObligation],
) -> Vec<String> {
    let mut violations = Vec::new();
    let ci_yaml = fs::read_to_string(repo_root.join(CI_WORKFLOW_REL_PATH)).unwrap_or_default();
    let ci_jobs = parse_ci_job_blocks(&ci_yaml);
    let mut seen_ids = BTreeSet::new();
    let mut seen_slugs = BTreeSet::new();

    for ob in obligations {
        let tag = format!("{} [{}]", ob.id, ob.slug);
        if !seen_ids.insert(ob.id) {
            violations.push(format!(
                "Verification envelope: duplicate invariant ID `{tag}`"
            ));
        }
        if !is_valid_slug(ob.slug) {
            violations.push(format!(
                "Verification envelope ({tag}): invalid kebab-case slug `{}`",
                ob.slug
            ));
        } else if !seen_slugs.insert(ob.slug) {
            violations.push(format!(
                "Verification envelope ({tag}): duplicate invariant slug `{}`",
                ob.slug
            ));
        }
        if ob.failure_symptom.trim().is_empty() {
            violations.push(format!(
                "Verification envelope ({tag}): empty `failure_symptom`"
            ));
        }
        if ob.anchors.is_empty() {
            violations.push(format!(
                "Verification envelope ({tag}): invariant declares zero verification anchors"
            ));
        }

        let mut has_rust_test_anchor = false;
        let mut has_fuzz_anchor = false;
        let mut has_ctest_or_ffi_anchor = false;
        for anchor in ob.anchors {
            match *anchor {
                VerificationAnchor::RustTest {
                    file,
                    fn_name,
                    allow_ignored,
                } => {
                    has_rust_test_anchor = true;
                    if file.contains("substrate/interpretation/ffi/") {
                        has_ctest_or_ffi_anchor = true;
                    }
                    let Ok(parsed) = tree.parsed_rust(repo_root, file) else {
                        violations.push(format!(
                            "Verification envelope ({tag}): missing RustTest file `{file}`"
                        ));
                        continue;
                    };
                    violations.extend(verify_rust_test_anchor_in_code(
                        parsed.full_code(),
                        file,
                        fn_name,
                        allow_ignored,
                        &tag,
                    ));
                }
                VerificationAnchor::XtaskGate { gate_id, file } => {
                    if !REGISTERED_XTASK_GATE_IDS.contains(&gate_id) {
                        violations.push(format!(
                            "Verification envelope ({tag}): unknown XtaskGate `{gate_id}`"
                        ));
                    }
                    if !repo_root.join(file).is_file() {
                        violations.push(format!(
                            "Verification envelope ({tag}): missing XtaskGate file `{file}`"
                        ));
                    }
                }
                VerificationAnchor::CiJob { job_id } => {
                    if !ci_jobs.contains_key(job_id) {
                        violations.push(format!(
                            "Verification envelope ({tag}): missing CI job `{job_id}` in \
                             {CI_WORKFLOW_REL_PATH}"
                        ));
                    }
                }
                VerificationAnchor::FuzzTarget { file } => {
                    has_fuzz_anchor = true;
                    let Ok(parsed) = tree.parsed_rust(repo_root, file) else {
                        violations.push(format!(
                            "Verification envelope ({tag}): missing FuzzTarget file `{file}`"
                        ));
                        continue;
                    };
                    if !parsed.full_code().contains("fuzz_target!") {
                        violations.push(format!(
                            "Verification envelope ({tag}): `{file}` does not invoke \
                             `fuzz_target!`"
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
                            "Verification envelope ({tag}): missing CMake file `{cmake_file}`"
                        ));
                        continue;
                    };
                    let clean = strip_hash_comments(&raw);
                    let needle = format!("NAME {test_name}");
                    if !clean.contains("add_test(") || !clean.contains(&needle) {
                        violations.push(format!(
                            "Verification envelope ({tag}): missing CTest `{test_name}` in \
                             `{cmake_file}`"
                        ));
                    }
                }
                VerificationAnchor::LocalHardwareE2E { file, .. } => {
                    if !repo_root.join(file).is_file() {
                        violations.push(format!(
                            "Verification envelope ({tag}): missing LocalHardwareE2E file `{file}`"
                        ));
                    }
                }
            }
        }

        if ob.coverage.unit_integ == CoverageState::Covered && !has_rust_test_anchor {
            violations.push(format!(
                "Verification envelope ({tag}): coverage.unit_integ is Covered but no RustTest \
                 anchor is registered"
            ));
        }
        if ob.coverage.fuzz == CoverageState::Covered && !has_fuzz_anchor {
            violations.push(format!(
                "Verification envelope ({tag}): coverage.fuzz is Covered but no FuzzTarget anchor \
                 is registered"
            ));
        }
        if ob.coverage.c_abi == CoverageState::Covered && !has_ctest_or_ffi_anchor {
            violations.push(format!(
                "Verification envelope ({tag}): coverage.c_abi is Covered but no CTest/FFI anchor \
                 is registered"
            ));
        }
    }

    for seg in CircularSegment::ALL {
        if !obligations.iter().any(|ob| ob.segment == seg) {
            violations.push(format!(
                "Verification envelope: circular ring segment `{}. {}` has zero invariant coverage",
                seg.ordinal(),
                seg.label()
            ));
        }
    }
    for br in EnvelopeBranch::ALL {
        if !obligations.iter().any(|ob| ob.branch == br) {
            violations.push(format!(
                "Verification envelope: Envelope branch `{}` has zero invariant coverage",
                br.label()
            ));
        }
    }

    violations
}

/// Verifies all curated [`BoundaryCellSpec`] entries in [`BOUNDARY_CELLS`]:
/// 1. Cell count lies within `MIN_BOUNDARY_CELLS..=MAX_BOUNDARY_CELLS` (`15..=40`).
/// 2. Unique IDs, unique `cell-...` kebab-case anchor IDs, non-empty `rule_mask`/`duality`.
/// 3. Distinct paired positive + veto anchors, both live non-ignored `#[test]` functions (FK JOIN).
/// 4. Complete coverage across all 5 [`CircularSegment`] intervals and all 4 [`EnvelopeBranch`]es.
pub fn check_boundary_cells(
    repo_root: &Path,
    tree: &RepoTree,
    cells: &[BoundaryCellSpec],
) -> Vec<String> {
    let mut violations = Vec::new();
    if cells.len() < MIN_BOUNDARY_CELLS || cells.len() > MAX_BOUNDARY_CELLS {
        violations.push(format!(
            "Boundary cell gate: expected {MIN_BOUNDARY_CELLS}..={MAX_BOUNDARY_CELLS} curated \
             cells, found {}",
            cells.len()
        ));
    }
    let mut seen_ids = BTreeSet::new();
    let mut seen_anchors = BTreeSet::new();
    for cell in cells {
        let tag = format!("{} [#{}]", cell.id, cell.anchor_id);
        if !seen_ids.insert(cell.id) {
            violations.push(format!("Boundary cell gate ({tag}): duplicate cell ID"));
        }
        if !cell.anchor_id.starts_with("cell-") || !is_valid_slug(cell.anchor_id) {
            violations.push(format!(
                "Boundary cell gate ({tag}): anchor_id must be kebab-case starting with `cell-`"
            ));
        } else if !seen_anchors.insert(cell.anchor_id) {
            violations.push(format!("Boundary cell gate ({tag}): duplicate anchor_id"));
        }
        if cell.rule_mask.trim().is_empty() || cell.duality.trim().is_empty() {
            violations.push(format!(
                "Boundary cell gate ({tag}): rule_mask and duality must be non-empty"
            ));
        }
        if cell.positive_anchor == cell.veto_anchor {
            violations.push(format!(
                "Boundary cell gate ({tag}): positive_anchor and veto_anchor must be distinct tests"
            ));
        }
        for (role, (file, fn_name)) in [
            ("positive", cell.positive_anchor),
            ("veto", cell.veto_anchor),
        ] {
            let Ok(parsed) = tree.parsed_rust(repo_root, file) else {
                violations.push(format!(
                    "Boundary cell gate ({tag}): missing {role} RustTest file `{file}`"
                ));
                continue;
            };
            let role_tag = format!("{tag} {role}");
            violations.extend(verify_rust_test_anchor_in_code(
                parsed.full_code(),
                file,
                fn_name,
                false,
                &role_tag,
            ));
        }
    }
    for seg in CircularSegment::ALL {
        if !cells.iter().any(|c| c.segment == seg) {
            violations.push(format!(
                "Boundary cell gate: circular ring segment `{}. {}` has zero boundary cells",
                seg.ordinal(),
                seg.label()
            ));
        }
    }
    for br in EnvelopeBranch::ALL {
        if !cells.iter().any(|c| c.branch == br) {
            violations.push(format!(
                "Boundary cell gate: Envelope branch `{}` has zero boundary cells",
                br.label()
            ));
        }
    }
    violations
}

/// Runs all verification-envelope gates across the repository using a shared [`RepoTree`].
pub fn run_verification_envelope_checks(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    violations.extend(check_copyleft_keywords_in_tree(repo_root, tree));
    violations.extend(check_global_ignore_allowlist(
        repo_root,
        tree,
        GLOBAL_IGNORE_ALLOWLIST,
    ));
    violations.extend(check_external_tool_contracts(repo_root));
    violations.extend(check_invariant_obligations(
        repo_root,
        tree,
        INVARIANT_OBLIGATIONS,
    ));
    violations.extend(check_boundary_cells(repo_root, tree, BOUNDARY_CELLS));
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
    # [ignore]
    fn spaced_attr_skip() {}

    #[test]
    #[cfg_attr(not(miri), cfg_attr(all(), ignore))]
    fn nested_cfg_attr_skip() {}

    #[test]
    #[core::prelude::v1::cfg_attr(all(), ignore = "qualified")]
    fn qualified_cfg_attr_skip() {}

    #[test]
    fn literal_and_comment_must_not_false_positive() {
        // #[ignore]
        let _s = "#[ignore]\nfn fake() {}";
    }
}
"##;
        let found = scan_ignored_tests_in_source(unit_src);
        let names: Vec<&str> = found.iter().map(|(_, n)| n.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "hidden_unit_skip",
                "sneaky_cfg_attr_skip",
                "spaced_attr_skip",
                "nested_cfg_attr_skip",
                "qualified_cfg_attr_skip",
            ]
        );
    }

    #[test]
    fn positive_control_rust_test_anchor_rejects_missing_unmarked_or_ignored_fn() {
        let src = r#"
#[test]
fn real_test() {
    fn inner_helper_not_a_test() {}
}

fn helper_not_a_test() {}

#[test]
#[ignore = "disabled"]
fn ignored_anchor() {}

#[test]
#[cfg_attr(not(miri), cfg_attr(all(), ignore))]
fn nested_ignored_anchor() {}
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
            !verify_rust_test_anchor_in_source(
                src,
                "t.rs",
                "inner_helper_not_a_test",
                false,
                "INV-X"
            )
            .is_empty()
        );
        assert!(
            !verify_rust_test_anchor_in_source(src, "t.rs", "ignored_anchor", false, "INV-X")
                .is_empty()
        );
        assert!(
            !verify_rust_test_anchor_in_source(
                src,
                "t.rs",
                "nested_ignored_anchor",
                false,
                "INV-X"
            )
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
        let gpl_lower = ["// license = ", "gp", "l-3.0\n"].concat();
        let v3_sample = ["// ", "gp", "lv3\n"].concat();
        let agpl = ["// license = ", "AGP", "L-3.0\n"].concat();
        let cc_nc = ["// ", "CC-B", "Y-NC-4.0\n"].concat();
        let clean = "// SPDX-License-Identifier: MIT OR Apache-2.0\n";

        assert!(!scan_copyleft_keywords_in_text(&gpl, "bad.rs").is_empty());
        assert!(!scan_copyleft_keywords_in_text(&gpl_lower, "bad_lower.rs").is_empty());
        assert!(!scan_copyleft_keywords_in_text(&v3_sample, "bad_v3.rs").is_empty());
        assert!(!scan_copyleft_keywords_in_text(&agpl, "bad2.rs").is_empty());
        assert!(!scan_copyleft_keywords_in_text(&cc_nc, "bad3.rs").is_empty());
        assert!(scan_copyleft_keywords_in_text(clean, "ok.rs").is_empty());
    }

    #[test]
    fn positive_control_external_tool_contract_rejects_missing_or_commented_ci_token() {
        let truncated_ci = r#"
jobs:
  license-ip-gate:
    steps:
      # - run: cargo deny --locked check advisories bans licenses sources
      # eval/candle_eval/deny.toml
      - run: echo "oops commented out deny"
"#;
        let v = check_external_tool_contracts_in_yaml(truncated_ci, EXTERNAL_TOOL_CONTRACTS);
        assert!(
            v.iter().any(|msg| msg.contains("cargo-deny")),
            "expected commented-out cargo-deny contract violation, got: {v:?}"
        );
        assert!(
            v.iter().any(|msg| msg.contains("lychee")),
            "expected missing lychee contract violation, got: {v:?}"
        );
    }

    #[test]
    fn positive_control_slug_validator_and_hash_comment_stripper() {
        assert!(is_valid_slug("core-zero-alloc"));
        assert!(is_valid_slug("ffi-c-abi-parity"));
        assert!(!is_valid_slug(""));
        assert!(!is_valid_slug("-leading"));
        assert!(!is_valid_slug("trailing-"));
        assert!(!is_valid_slug("UpperCase"));
        assert!(!is_valid_slug("has_underscore"));

        let cmake = "# add_test(NAME commented_out)\nadd_test(NAME real_test)\n";
        let stripped = strip_hash_comments(cmake);
        assert!(!stripped.contains("commented_out"));
        assert!(stripped.contains("add_test(NAME real_test)"));
    }

    #[test]
    fn positive_and_negative_controls_for_boundary_cells_and_circular_coverage() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let tree = RepoTree::scan(root).expect("scan repo tree");
        let live_hits = check_boundary_cells(root, &tree, BOUNDARY_CELLS);
        assert!(
            live_hits.is_empty(),
            "live BOUNDARY_CELLS must pass FK JOIN and 5-segment/4-branch coverage: {live_hits:?}"
        );

        let mut bad = BOUNDARY_CELLS[0];
        bad.anchor_id = "bad_anchor";
        bad.veto_anchor = bad.positive_anchor;
        let bad_hits = check_boundary_cells(root, &tree, &[bad]);
        assert!(
            bad_hits.iter().any(|m| m.contains("15..=40")),
            "expected cell-count floor violation: {bad_hits:?}"
        );
        assert!(
            bad_hits.iter().any(|m| m.contains("starting with `cell-`")),
            "expected anchor_id format violation: {bad_hits:?}"
        );
        assert!(
            bad_hits.iter().any(|m| m.contains("distinct tests")),
            "expected aliased pos/veto violation: {bad_hits:?}"
        );
        assert!(
            bad_hits.iter().any(|m| m.contains("circular ring segment")),
            "expected uncovered ring segment violation: {bad_hits:?}"
        );
        assert!(
            bad_hits.iter().any(|m| m.contains("Envelope branch")),
            "expected uncovered Envelope branch violation: {bad_hits:?}"
        );
    }
}
