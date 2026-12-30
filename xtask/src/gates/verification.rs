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

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::envelope::{
    BINARY_OR_NON_LF_EXTS, BOUNDARY_CELL_MIN_LEAVES, BOUNDARY_CELLS, BoundaryCellSpec,
    CI_WORKFLOW_REL_PATH, COPYLEFT_FORBIDDEN_TOKENS, COPYLEFT_SCAN_EXCLUDED_PATHS, CellFoldPath,
    CircularLayer, CircularSegment, CoverageState, EXTERNAL_TOOL_CONTRACTS, EnvelopeBranch,
    ExternalToolContract, GLOBAL_IGNORE_ALLOWLIST, IGNORE_SCAN_ROOTS, INVARIANT_OBLIGATIONS,
    IgnoredTestAllowEntry, InvariantObligation, MACRO_CELL_MAX_DEPTH, MACRO_CELL_MAX_FANOUT,
    MACRO_CELL_MAX_LEAVES, MACRO_CELLS, MacroCellSpec, REGISTERED_XTASK_GATE_IDS,
    VerificationAnchor, circular_layer_for_crate,
};
use crate::scanner::{
    ParsedRustFile, RepoTree, line_number_at, parse_ci_job_blocks, read_ident, skip_balanced_delim,
    skip_ws, strip_hash_comments,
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

/// Extracts outer attribute spans `(start_byte, end_byte, line, compact_bracket_text)` via
/// `RustIr` (preserving `#[cfg(test)]` modules without re-lexing).
fn iter_outer_attributes(parsed: &ParsedRustFile) -> Vec<(usize, usize, usize, String)> {
    parsed
        .ir
        .iter_attributes(&parsed.source, true)
        .into_iter()
        .filter_map(|a| (!a.is_inner).then_some((a.start_byte, a.end_byte, a.line, a.compact)))
        .collect()
}

fn attr_is_test_marker(compact: &str) -> bool {
    let Some(inner) = compact.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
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
    let Some(inner) = compact.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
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
        if pos >= n || matches!(bytes[pos], b';' | b'{' | b'}') {
            break;
        }
        if bytes[pos] == b'#' {
            let bracket_pos = skip_ws(bytes, pos + 1);
            if bracket_pos < n && bytes[bracket_pos] == b'[' {
                pos = skip_balanced_delim(bytes, bracket_pos, b'[', b']');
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
                    pos = skip_balanced_delim(bytes, p, b'(', b')');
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
    for (_, end, lineno, compact) in iter_outer_attributes(&parsed) {
        if attr_is_ignore_marker(&compact) {
            let fn_name =
                find_attached_fn_name(code, end).unwrap_or_else(|| "<unattached>".to_string());
            found.push((lineno, fn_name));
        }
    }
    found
}

/// Test convenience wrapper around [`verify_rust_test_anchor_in_parsed`].
#[cfg(test)]
pub fn verify_rust_test_anchor_in_source(
    raw_source: &str,
    rel_path: &str,
    fn_name: &str,
    allow_ignored: bool,
    obligation_id: &str,
) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    verify_rust_test_anchor_in_parsed(&parsed, rel_path, fn_name, allow_ignored, obligation_id)
}

/// Verifies pre-parsed `parsed` for a [`VerificationAnchor::RustTest`] symbol without re-lexing.
pub fn verify_rust_test_anchor_in_parsed(
    parsed: &ParsedRustFile,
    rel_path: &str,
    fn_name: &str,
    allow_ignored: bool,
    obligation_id: &str,
) -> Vec<String> {
    let code = parsed.full_code();
    let bytes = code.as_bytes();
    let n = bytes.len();
    let attrs = iter_outer_attributes(parsed);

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
        for &(start, end, _, ref compact) in &attrs {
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
            for (_, end, lineno, compact) in iter_outer_attributes(&parsed) {
                if attr_is_ignore_marker(&compact) {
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

fn check_ring_and_branch_coverage<T>(
    items: &[T],
    gate_label: &str,
    noun: &str,
    segment_of: impl Fn(&T) -> CircularSegment,
    branch_of: impl Fn(&T) -> EnvelopeBranch,
    violations: &mut Vec<String>,
) {
    for seg in CircularSegment::ALL {
        if !items.iter().any(|it| segment_of(it) == seg) {
            violations.push(format!(
                "{gate_label}: circular ring segment `{}. {}` has zero {noun}",
                seg.ordinal(),
                seg.label()
            ));
        }
    }
    for br in EnvelopeBranch::ALL {
        if !items.iter().any(|it| branch_of(it) == br) {
            violations.push(format!(
                "{gate_label}: Envelope branch `{}` has zero {noun}",
                br.label()
            ));
        }
    }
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
                    violations.extend(verify_rust_test_anchor_in_parsed(
                        &parsed,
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

    check_ring_and_branch_coverage(
        obligations,
        "Verification envelope",
        "invariant coverage",
        |ob| ob.segment,
        |ob| ob.branch,
        &mut violations,
    );

    violations
}

fn parse_canonical_cell_id(id: &str) -> Option<usize> {
    let digits = id.strip_prefix("CELL-")?;
    if digits.len() < 2 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let num = digits.parse::<usize>().ok()?;
    (num >= 1 && format!("CELL-{num:02}") == id).then_some(num)
}

/// Pure Prefix-Free width-4 x depth-4 `MacroCell` 4-Tree structural validator rooted 1:1 on the
/// four [`CircularLayer`] rings (independent of filesystem I/O for direct adversarial testing).
pub fn audit_macro_cell_tree(
    macro_cells: &[MacroCellSpec],
    cells: &[BoundaryCellSpec],
) -> Vec<String> {
    let mut violations = Vec::new();
    let max_coord = MACRO_CELL_MAX_FANOUT as u8;
    let max_depth = MACRO_CELL_MAX_DEPTH as u8;

    let mut seen_macro_ids = BTreeSet::new();
    let mut macro_map: BTreeMap<(CircularLayer, u8), &MacroCellSpec> = BTreeMap::new();
    let mut macro_counts_per_layer: BTreeMap<CircularLayer, usize> = BTreeMap::new();
    for mc in macro_cells {
        if !seen_macro_ids.insert(mc.id) {
            violations.push(format!(
                "Boundary cell gate (MacroCell `{}`): duplicate MacroCell ID",
                mc.id
            ));
        }
        if mc.title.trim().is_empty() {
            violations.push(format!(
                "Boundary cell gate (MacroCell `{}`): title must be non-empty",
                mc.id
            ));
        }
        if mc.slot >= max_coord {
            violations.push(format!(
                "Boundary cell gate (MacroCell `{}`): slot {} exceeds max fan-out 0..={}",
                mc.id,
                mc.slot,
                max_coord - 1
            ));
        }
        if macro_map.insert((mc.layer, mc.slot), mc).is_some() {
            violations.push(format!(
                "Boundary cell gate (MacroCell `{}`): duplicate ({}, slot {}) coordinate",
                mc.id,
                mc.layer.label(),
                mc.slot
            ));
        }
        let layer_count = macro_counts_per_layer.entry(mc.layer).or_insert(0);
        *layer_count += 1;
        if *layer_count > MACRO_CELL_MAX_FANOUT {
            violations.push(format!(
                "Boundary cell gate (MacroCell `{}`): layer `{}` exceeds max fan-out \
                 {MACRO_CELL_MAX_FANOUT}",
                mc.id,
                mc.layer.label()
            ));
        }
    }

    let mut used_macros: BTreeSet<(CircularLayer, u8)> = BTreeSet::new();
    let mut valid_paths: Vec<(Vec<u8>, CellFoldPath, &str)> = Vec::new();
    let mut children_per_parent: BTreeMap<Vec<u8>, BTreeSet<u8>> = BTreeMap::new();

    for cell in cells {
        let tag = format!("{} [#{}]", cell.id, cell.anchor_id);
        let fp = cell.fold_path;
        let mut path_valid = true;

        if fp.depth < 2 || fp.depth > max_depth {
            violations.push(format!(
                "Boundary cell gate ({tag}): fold_path depth {} outside 2..={max_depth}",
                fp.depth
            ));
            path_valid = false;
        }
        let active_len = (fp.depth as usize).min(MACRO_CELL_MAX_DEPTH);
        for (idx, &coord) in fp.coords[..active_len].iter().enumerate() {
            if coord >= max_coord {
                violations.push(format!(
                    "Boundary cell gate ({tag}): fold_path coord[{idx}] = {coord} exceeds \
                     max fan-out 0..={}",
                    max_coord - 1
                ));
                path_valid = false;
            }
        }
        for (idx, &trail) in fp.coords[active_len..].iter().enumerate() {
            if trail != 0 {
                violations.push(format!(
                    "Boundary cell gate ({tag}): unused trailing fold_path coord[{}] must be 0, \
                     got {trail}",
                    active_len + idx
                ));
                path_valid = false;
            }
        }
        let Some(expected_layer) = circular_layer_for_crate(cell.owning_crate) else {
            violations.push(format!(
                "Boundary cell gate ({tag}): owning_crate `{}` is not registered in \
                 WORKSPACE_CRATES",
                cell.owning_crate
            ));
            continue;
        };
        if fp.coords[0] != expected_layer.ordinal() {
            violations.push(format!(
                "Boundary cell gate ({tag}): fold_path coords[0] ({}) mismatches CircularLayer \
                 `{}` ({}) derived from `{}`",
                fp.coords[0],
                expected_layer.label(),
                expected_layer.ordinal(),
                cell.owning_crate
            ));
            path_valid = false;
        }
        if path_valid {
            let macro_key = (expected_layer, fp.coords[1]);
            if macro_map.contains_key(&macro_key) {
                used_macros.insert(macro_key);
            } else {
                violations.push(format!(
                    "Boundary cell gate ({tag}): fold_path `{}` references unregistered MacroCell \
                     ({}, slot {})",
                    fp.display_dotted(),
                    expected_layer.label(),
                    fp.coords[1]
                ));
            }
            let active = fp.active_coords().to_vec();
            for prefix_len in 1..active.len() {
                children_per_parent
                    .entry(active[..prefix_len].to_vec())
                    .or_default()
                    .insert(active[prefix_len]);
            }
            valid_paths.push((active, fp, cell.id));
        }
    }

    for (parent, children) in &children_per_parent {
        if children.len() > MACRO_CELL_MAX_FANOUT {
            violations.push(format!(
                "Boundary cell gate: internal node `{parent:?}` has {} children, exceeding max \
                 fan-out {MACRO_CELL_MAX_FANOUT}",
                children.len()
            ));
        }
    }

    valid_paths.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.cmp(b.2)));
    for pair in valid_paths.windows(2) {
        let (_, fp_a, id_a) = &pair[0];
        let (_, fp_b, id_b) = &pair[1];
        if fp_a == fp_b {
            violations.push(format!(
                "Boundary cell gate: duplicate fold_path `{}` shared by `{id_a}` and `{id_b}`",
                fp_a.display_dotted()
            ));
        } else if fp_a.is_strict_prefix_of(fp_b) {
            violations.push(format!(
                "Boundary cell gate: prefix collision — `{id_a}` (`{}`) is a strict prefix of \
                 `{id_b}` (`{}`)",
                fp_a.display_dotted(),
                fp_b.display_dotted()
            ));
        }
    }

    for mc in macro_cells {
        if !used_macros.contains(&(mc.layer, mc.slot)) {
            violations.push(format!(
                "Boundary cell gate (MacroCell `{}`): unused ghost MacroCell has 0 assigned \
                 boundary cells",
                mc.id
            ));
        }
    }

    violations
}

/// Verifies all curated [`BoundaryCellSpec`] entries in `cells` against `macro_cells` along two
/// orthogonal axes:
/// 1. Cell count lies within `BOUNDARY_CELL_MIN_LEAVES..=MACRO_CELL_MAX_LEAVES` (`15..=256`).
/// 2. Coordinate axis: Prefix-Free width-4 x depth-4 `MacroCell` 4-Tree rooted 1:1 on the four
///    [`CircularLayer`] rings (`coords[0]` FK-joined to `WORKSPACE_CRATES`, no ghost/unregistered
///    macros, no duplicate or prefix-colliding paths, fan-out `<= 4`).
/// 3. ID axis (orthogonal to coordinate order): canonical `CELL-01..CELL-N` forms an exact
///    gap-free, duplicate-free `1..=N` set so future cells fold into any branch without
///    renumbering existing IDs; unique `cell-...` kebab-case anchor IDs; non-empty `rule_mask`
///    and `duality`.
/// 4. Distinct paired positive + veto anchors, both live non-ignored `#[test]` functions (FK JOIN).
/// 5. Complete coverage across all 5 [`CircularSegment`] intervals and all 4 [`EnvelopeBranch`]es.
pub fn check_boundary_cells_with_macros(
    repo_root: &Path,
    tree: &RepoTree,
    macro_cells: &[MacroCellSpec],
    cells: &[BoundaryCellSpec],
) -> Vec<String> {
    let mut violations = Vec::new();
    if cells.len() < BOUNDARY_CELL_MIN_LEAVES || cells.len() > MACRO_CELL_MAX_LEAVES {
        violations.push(format!(
            "Boundary cell gate: expected {BOUNDARY_CELL_MIN_LEAVES}..={MACRO_CELL_MAX_LEAVES} \
             curated cells (width-4 x depth-4 MacroCell 4-Tree), found {}",
            cells.len()
        ));
    }
    violations.extend(audit_macro_cell_tree(macro_cells, cells));

    let mut seen_ids = BTreeSet::new();
    let mut seen_id_nums = BTreeSet::new();
    let mut seen_anchors = BTreeSet::new();
    for cell in cells {
        let tag = format!("{} [#{}]", cell.id, cell.anchor_id);
        if !seen_ids.insert(cell.id) {
            violations.push(format!("Boundary cell gate ({tag}): duplicate cell ID"));
        } else if let Some(num) = parse_canonical_cell_id(cell.id) {
            if num > cells.len() {
                violations.push(format!(
                    "Boundary cell gate ({tag}): cell ID ordinal {num} exceeds cell count {}",
                    cells.len()
                ));
            }
            seen_id_nums.insert(num);
        } else {
            violations.push(format!(
                "Boundary cell gate ({tag}): cell ID must follow canonical `CELL-NN` format"
            ));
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
            violations.extend(verify_rust_test_anchor_in_parsed(
                &parsed, file, fn_name, false, &role_tag,
            ));
        }
    }
    for expected_num in 1..=cells.len() {
        if !seen_id_nums.contains(&expected_num) {
            violations.push(format!(
                "Boundary cell gate: missing contiguous cell ID `CELL-{expected_num:02}` in \
                 1..={}",
                cells.len()
            ));
        }
    }
    check_ring_and_branch_coverage(
        cells,
        "Boundary cell gate",
        "boundary cells",
        |c| c.segment,
        |c| c.branch,
        &mut violations,
    );
    violations
}

/// Verifies all curated [`BoundaryCellSpec`] entries in [`BOUNDARY_CELLS`] against [`MACRO_CELLS`].
pub fn check_boundary_cells(
    repo_root: &Path,
    tree: &RepoTree,
    cells: &[BoundaryCellSpec],
) -> Vec<String> {
    check_boundary_cells_with_macros(repo_root, tree, MACRO_CELLS, cells)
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
      # archive/eval/candle_eval/deny.toml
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
            bad_hits.iter().any(|m| m.contains("15..=256")),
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

    #[test]
    fn positive_and_negative_controls_for_prefix_free_4x4_macro_cell_tree() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let tree = RepoTree::scan(root).expect("scan repo tree");

        // 1. Live MACRO_CELLS + BOUNDARY_CELLS passes cleanly, carries immutable contiguous
        //    leaf IDs (`CELL-01..CELL-N`) orthogonal to prefix-free `FoldPath` coordinates, and
        //    every WORKSPACE_CRATES entry agrees 1:1 with `classify_circular_path`.
        assert!(audit_macro_cell_tree(MACRO_CELLS, BOUNDARY_CELLS).is_empty());
        for (idx, cell) in BOUNDARY_CELLS.iter().enumerate() {
            assert_eq!(cell.id, format!("CELL-{:02}", idx + 1));
        }
        let mut sorted_paths: Vec<&[u8]> = BOUNDARY_CELLS
            .iter()
            .map(|c| c.fold_path.active_coords())
            .collect();
        sorted_paths.sort_unstable();
        for pair in sorted_paths.windows(2) {
            assert!(
                pair[0] < pair[1],
                "BOUNDARY_CELLS FoldPath coordinates must be strictly unique: {:?} vs {:?}",
                pair[0],
                pair[1]
            );
        }
        for spec in crate::envelope::WORKSPACE_CRATES {
            let probe = format!("{}/Cargo.toml", spec.dir);
            let (classified, _) =
                crate::envelope::classify_circular_path(&probe).expect("workspace crate path");
            assert_eq!(classified, spec.circular_layer());
        }

        let next_num = BOUNDARY_CELLS.len() + 1;
        let next_id: &'static str = Box::leak(format!("CELL-{next_num:02}").into_boxed_str());
        let gap_id: &'static str = Box::leak(format!("CELL-{:02}", next_num + 1).into_boxed_str());

        // 2. Valid depth-4 folding expansion (split 0.0.3 into 0.0.3.0 and 0.0.3.1) PASSES.
        let mut folded: Vec<BoundaryCellSpec> = BOUNDARY_CELLS.to_vec();
        folded[3].fold_path = CellFoldPath::d4(CircularLayer::Envelope, 0, 3, 0);
        let mut extra = folded[3];
        extra.id = next_id;
        extra.anchor_id = "cell-depth4-fold-extra";
        extra.fold_path = CellFoldPath::d4(CircularLayer::Envelope, 0, 3, 1);
        folded.push(extra);
        let fold_hits = audit_macro_cell_tree(MACRO_CELLS, &folded);
        assert!(
            fold_hits.is_empty(),
            "valid depth-4 fold expansion must pass: {fold_hits:?}"
        );

        // 3. Future non-renumbering insertion: inserting the next contiguous CELL into an
        //    intermediate branch (2.3.2 under SystemR1 MC-R1-3) without renumbering existing
        //    cells PASSES both when appended and when spliced into the middle of the slice.
        let mut future_cell = *BOUNDARY_CELLS
            .iter()
            .find(|c| c.owning_crate == "liminika-shadow")
            .expect("shadow cell");
        future_cell.id = next_id;
        future_cell.anchor_id = "cell-future-intermediate-branch-insertion";
        future_cell.fold_path = CellFoldPath::d3(CircularLayer::SystemR1, 3, 2);

        let mut appended = BOUNDARY_CELLS.to_vec();
        appended.push(future_cell);
        assert!(
            check_boundary_cells_with_macros(root, &tree, MACRO_CELLS, &appended).is_empty(),
            "appending {next_id} at intermediate branch 2.3.2 must pass without renumbering"
        );
        let mut spliced = BOUNDARY_CELLS.to_vec();
        spliced.insert(31, future_cell);
        assert!(
            check_boundary_cells_with_macros(root, &tree, MACRO_CELLS, &spliced).is_empty(),
            "splicing {next_id} at intermediate branch 2.3.2 must pass without renumbering"
        );

        // 4. Orthogonal ID gap (skipping next_id) FAILS CLOSED.
        let mut id_gap = BOUNDARY_CELLS.to_vec();
        let mut gapped = future_cell;
        gapped.id = gap_id;
        id_gap.push(gapped);
        let gap_hits = check_boundary_cells_with_macros(root, &tree, MACRO_CELLS, &id_gap);
        assert!(
            gap_hits.iter().any(|m| m.contains(next_id)),
            "expected missing contiguous ID violation ({next_id}): {gap_hits:?}"
        );

        // 5. Prefix collision across depth-3 and depth-4 (2.1.0 coexisting with 2.1.0.0, and
        //    0.0.3 coexisting with 0.0.3.1) FAILS CLOSED.
        let mut prefix_bad: Vec<BoundaryCellSpec> = BOUNDARY_CELLS.to_vec();
        prefix_bad.push(extra);
        let prefix_hits = audit_macro_cell_tree(MACRO_CELLS, &prefix_bad);
        assert!(
            prefix_hits.iter().any(|m| m.contains("prefix collision")),
            "expected 0.0.3 vs 0.0.3.1 prefix collision rejection: {prefix_hits:?}"
        );
        let mut d4_prefix_bad: Vec<BoundaryCellSpec> = BOUNDARY_CELLS.to_vec();
        let mut rt_shallow = *BOUNDARY_CELLS
            .iter()
            .find(|c| c.owning_crate == "liminika-runtime")
            .expect("runtime cell");
        rt_shallow.id = next_id;
        rt_shallow.anchor_id = "cell-runtime-prefix-collision";
        rt_shallow.fold_path = CellFoldPath::d3(CircularLayer::SystemR1, 1, 0);
        d4_prefix_bad.push(rt_shallow);
        let d4_prefix_hits = audit_macro_cell_tree(MACRO_CELLS, &d4_prefix_bad);
        assert!(
            d4_prefix_hits
                .iter()
                .any(|m| m.contains("prefix collision")),
            "expected 2.1.0 vs 2.1.0.0 prefix collision rejection: {d4_prefix_hits:?}"
        );

        // 6. CircularLayer FK-JOIN mismatch (SystemR2 crate placed under SystemR0 coords[0] == 1)
        //    and unknown owning_crate FAIL CLOSED.
        let mut layer_bad = BOUNDARY_CELLS.to_vec();
        let r2_idx = layer_bad
            .iter()
            .position(|c| c.owning_crate == "liminika-platform-fs")
            .expect("platform-fs cell");
        layer_bad[r2_idx].fold_path = CellFoldPath::d3(CircularLayer::SystemR0, 2, 1);
        let layer_hits = audit_macro_cell_tree(MACRO_CELLS, &layer_bad);
        assert!(
            layer_hits
                .iter()
                .any(|m| m.contains("mismatches CircularLayer")),
            "expected CircularLayer FK-JOIN rejection: {layer_hits:?}"
        );

        let mut unknown_crate = BOUNDARY_CELLS.to_vec();
        unknown_crate[0].owning_crate = "nonexistent-ghost-crate";
        assert!(
            audit_macro_cell_tree(MACRO_CELLS, &unknown_crate)
                .iter()
                .any(|m| m.contains("WORKSPACE_CRATES"))
        );

        // 7. Fan-out > 4 (coord == 4), depth > 4 (depth == 5), trailing nonzero, duplicate leaf,
        //    unregistered MacroCell, and unused ghost MacroCell all FAIL CLOSED.
        let mut fanout_bad = BOUNDARY_CELLS.to_vec();
        fanout_bad[0].fold_path = CellFoldPath {
            coords: [0, 0, 4, 0],
            depth: 3,
        };
        assert!(
            audit_macro_cell_tree(MACRO_CELLS, &fanout_bad)
                .iter()
                .any(|m| m.contains("max fan-out"))
        );

        let mut dup_leaf = BOUNDARY_CELLS.to_vec();
        let mut fifth = dup_leaf[0];
        fifth.id = next_id;
        dup_leaf.push(fifth);
        assert!(
            audit_macro_cell_tree(MACRO_CELLS, &dup_leaf)
                .iter()
                .any(|m| m.contains("duplicate fold_path"))
        );

        let mut depth_bad = BOUNDARY_CELLS.to_vec();
        depth_bad[0].fold_path = CellFoldPath {
            coords: [0, 0, 0, 0],
            depth: 5,
        };
        assert!(
            audit_macro_cell_tree(MACRO_CELLS, &depth_bad)
                .iter()
                .any(|m| m.contains("depth 5 outside"))
        );

        let mut trail_bad = BOUNDARY_CELLS.to_vec();
        trail_bad[0].fold_path = CellFoldPath {
            coords: [0, 0, 0, 1],
            depth: 3,
        };
        assert!(
            audit_macro_cell_tree(MACRO_CELLS, &trail_bad)
                .iter()
                .any(|m| m.contains("unused trailing"))
        );

        let mut unreg_bad = BOUNDARY_CELLS.to_vec();
        unreg_bad[0].fold_path = CellFoldPath::d3(CircularLayer::Envelope, 1, 0);
        assert!(
            audit_macro_cell_tree(MACRO_CELLS, &unreg_bad)
                .iter()
                .any(|m| m.contains("unregistered MacroCell"))
        );

        let mut with_ghost = MACRO_CELLS.to_vec();
        with_ghost.push(MacroCellSpec {
            id: "MC-ENV-1",
            layer: CircularLayer::Envelope,
            slot: 1,
            title: "Unused Ghost Cluster",
        });
        assert!(
            audit_macro_cell_tree(&with_ghost, BOUNDARY_CELLS)
                .iter()
                .any(|m| m.contains("unused ghost MacroCell"))
        );
    }
}
