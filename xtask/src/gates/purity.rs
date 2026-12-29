// name: xtask/src/gates/purity.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Crate attribute, `invariants.rs` single-ledger magic-number prohibition, zero-float, pure LUT,
//! `unsafe` boundary, clearance confinement, multi-domain vocabulary, raw-CJK, and active-source
//! hygiene gates driven by [`crate::envelope`].

use std::path::Path;

use crate::envelope::{
    ALLOWED_CLEARANCE_GRANT_FILES, ALLOWED_PURE_LUT_FILES, BoundaryRole, CANONICAL_SPDX_TOKEN,
    CONSTITUTIONAL_BANNED_VOCAB, CORE_DOMAIN_CATEGORIES, CrateSpec, DOMAIN_BANNED_COMPOUNDS,
    GLOBAL_BANNED_COMPOUNDS, MAX_FILE_TOTAL_LINES, MAX_INTEGRATION_TEST_LINES_PCT, MAX_LINE_COLS,
    MAX_PROD_LOC_PER_FILE, MAX_XTASK_PROD_LOC_PCT, MIN_INTEGRATION_TEST_LINES_FLOOR,
    MIN_XTASK_PROD_LOC_FLOOR, NORMALIZED_FORBIDDEN_COMPOUNDS, NORMALIZED_FORBIDDEN_DOT_EXTS,
    NORMALIZED_FORBIDDEN_WORDS, UnsafePolicy, VocabPolicy, WORKSPACE_CRATES, WorkspaceTier,
    effective_integration_test_lines_cap, effective_xtask_prod_loc_cap, ratio_basis_points,
};
use crate::scanner::{
    ParsedRustFile, RepoTree, is_ident_cont, iter_idents, line_number_at, read_ident,
    scan_two_stage_forbidden_line, skip_ws, split_ident_tokens,
};

const PRIMITIVE_NUMERIC_TYPES: &[&str] = &[
    "u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32", "i64", "i128", "isize", "f32",
    "f64",
];

const INTEGER_SUFFIXES: &[&str] = &[
    "u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32", "i64", "i128", "isize",
];

/// Returns `true` when `raw` contains `needle` in non-test, comment/literal-stripped code
/// after removing all ASCII whitespace (preventing comment spoofing of `#![no_std]` etc.).
#[cfg(test)]
pub fn has_non_test_code_compact(raw: &str, needle: &str) -> bool {
    let parsed = ParsedRustFile::from_source(raw.to_string());
    let compact_code: String = parsed
        .prod_code()
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    let compact_needle: String = needle
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    compact_code.contains(&compact_needle)
}

/// Returns `true` when `parsed` declares `compact_bracket_attr` (e.g. `"[no_std]"`) as a
/// crate-top inner attribute `#![...]` strictly before the first non-attribute item in the file.
pub fn has_crate_top_inner_attr(parsed: &ParsedRustFile, compact_bracket_attr: &str) -> bool {
    parsed
        .top_level_inner_attrs()
        .iter()
        .any(|(_, compact)| compact == compact_bracket_attr)
}

/// Checks mandatory crate-root attributes and single `invariants.rs` ledger presence for a
/// single workspace crate using the shared [`RepoTree`] cache.
pub fn check_single_crate_attributes_and_ledgers(
    repo_root: &Path,
    tree: &RepoTree,
    spec: &CrateSpec,
) -> Vec<String> {
    let mut violations = Vec::new();
    let mut entry_files = Vec::new();
    if spec.has_lib {
        entry_files.push("src/lib.rs");
    }
    if spec.has_bin {
        entry_files.push("src/main.rs");
    }

    for entry_rel in entry_files {
        let rel = format!("{}/{entry_rel}", spec.dir);
        let Ok(parsed) = tree.parsed_rust(repo_root, &rel) else {
            violations.push(format!("Purity gate: missing {rel}"));
            continue;
        };

        if spec.no_std
            && entry_rel == "src/lib.rs"
            && !has_crate_top_inner_attr(&parsed, "[no_std]")
        {
            violations.push(format!(
                "Purity gate: {rel}: missing mandatory crate-top attribute `#![no_std]`"
            ));
        }
        if !has_crate_top_inner_attr(&parsed, "[deny(missing_docs)]") {
            violations.push(format!(
                "Purity gate: {rel}: missing mandatory crate-top attribute `#![deny(missing_docs)]`"
            ));
        }
        match spec.unsafe_policy {
            UnsafePolicy::Forbid => {
                if !has_crate_top_inner_attr(&parsed, "[forbid(unsafe_code)]") {
                    violations.push(format!(
                        "Purity gate: {rel}: missing mandatory crate-top attribute \
                         `#![forbid(unsafe_code)]`"
                    ));
                }
            }
            UnsafePolicy::AuditedFfi => {
                for (attr, label) in [
                    ("[deny(unsafe_code)]", "#![deny(unsafe_code)]"),
                    (
                        "[deny(unsafe_op_in_unsafe_fn)]",
                        "#![deny(unsafe_op_in_unsafe_fn)]",
                    ),
                ] {
                    if !has_crate_top_inner_attr(&parsed, attr) {
                        violations.push(format!(
                            "FFI boundary gate: {rel}: missing mandatory crate-top guard `{label}`"
                        ));
                    }
                }
                let compact: String = parsed
                    .prod_code()
                    .chars()
                    .filter(|c| !c.is_ascii_whitespace())
                    .collect();
                if !compact.contains("catch_unwind") {
                    violations.push(format!(
                        "FFI boundary gate: {rel}: missing mandatory guard `catch_unwind`"
                    ));
                }
            }
        }
    }

    if spec.single_invariants_ledger {
        let inv_rs = repo_root.join(spec.dir).join("src/invariants.rs");
        if !inv_rs.is_file() {
            violations.push(format!(
                "Invariants ledger gate: missing single ledger `{}/src/invariants.rs`",
                spec.dir
            ));
        }
        let legacy_consts = repo_root.join(spec.dir).join("src/constants.rs");
        if legacy_consts.exists() {
            violations.push(format!(
                "Invariants ledger gate: retired `{}/src/constants.rs` must be merged \
                 into `invariants.rs`",
                spec.dir
            ));
        }
    }
    violations
}

/// Checks mandatory crate-root attributes (`#![no_std]`, `#![forbid(unsafe_code)]`,
/// `#![deny(missing_docs)]`, FFI boundary guards) and single `invariants.rs` ledger presence
/// directly from [`WORKSPACE_CRATES`].
pub fn check_pure_crate_attributes_and_ledgers(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    for spec in WORKSPACE_CRATES {
        violations.extend(check_single_crate_attributes_and_ledgers(
            repo_root, tree, spec,
        ));
    }
    violations
}

/// Scans non-test source inside any `forbid(unsafe_code)` crate and rejects any `unsafe` keyword
/// or any `allow`/`expect` attribute mentioning `unsafe_code`.
#[cfg(test)]
pub fn scan_disallowed_unsafe_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_disallowed_unsafe_parsed(&parsed, rel_path)
}

fn scan_disallowed_unsafe_parsed(parsed: &ParsedRustFile, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let code_only = parsed.full_code();
    for (offset, ident) in iter_idents(code_only) {
        if ident == "unsafe" {
            let lineno = line_number_at(code_only, offset);
            violations.push(format!(
                "Unsafe prohibition gate: {rel_path}:{lineno}: `unsafe` is forbidden across all \
                 non-FFI workspace crates"
            ));
        }
    }
    for attr in parsed.ir.iter_attributes(&parsed.source, true) {
        if attr_allows_unsafe_code(&attr.compact) {
            violations.push(format!(
                "Unsafe prohibition gate: {rel_path}:{}: `allow(unsafe_code)` / \
                 `expect(unsafe_code)` is forbidden across all non-FFI workspace crates",
                attr.line
            ));
        }
    }
    violations
}

fn attr_has_lint_in_directives(
    compact_attr: &str,
    directives: &[&str],
    predicate: impl Fn(&str) -> bool,
) -> bool {
    let bytes = compact_attr.as_bytes();
    for &kw in directives {
        let mut pos = 0usize;
        while let Some(rel) = compact_attr[pos..].find(kw) {
            let start = pos + rel;
            let preceded_by_ident = start > 0 && is_ident_cont(bytes[start - 1]);
            if !preceded_by_ident {
                let mut depth = 0isize;
                let mut k = start + kw.len() - 1;
                let group_start = k;
                while k < bytes.len() {
                    if bytes[k] == b'(' {
                        depth += 1;
                    } else if bytes[k] == b')' {
                        depth -= 1;
                        if depth == 0 {
                            let inner = &compact_attr[group_start + 1..k];
                            if predicate(inner) {
                                return true;
                            }
                            break;
                        }
                    }
                    k += 1;
                }
            }
            pos = start + kw.len();
        }
    }
    false
}

fn attr_allows_clippy(compact_attr: &str) -> bool {
    attr_has_lint_in_directives(compact_attr, &["allow(", "expect("], |inner| {
        inner.contains("clippy::")
    })
}

fn attr_allows_unsafe_code(compact_attr: &str) -> bool {
    attr_has_lint_in_directives(compact_attr, &["allow(", "expect("], |inner| {
        inner
            .split(',')
            .any(|item| item == "unsafe_code" || item.ends_with("::unsafe_code"))
    })
}

/// Rejects any `#[allow(clippy::...)]`, `#[expect(clippy::...)]`, `#![allow(clippy::...)]`, or
/// `cfg_attr(..., allow/expect(clippy::...))` in non-test source across all workspace crates
/// (including `substrate/interpretation/ffi`) and `eval/candle_eval/`.
#[cfg(test)]
pub fn scan_disallowed_clippy_allow_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_disallowed_clippy_allow_parsed(&parsed, rel_path)
}

fn scan_disallowed_clippy_allow_parsed(parsed: &ParsedRustFile, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for attr in parsed.ir.iter_attributes(&parsed.source, false) {
        if attr_allows_clippy(&attr.compact) {
            violations.push(format!(
                "Clippy allow gate: {rel_path}:{}: `allow(clippy::...)` / \
                 `expect(clippy::...)` is forbidden",
                attr.line
            ));
        }
    }
    violations
}

/// Test-facing composite FFI boundary check delegating directly to the single-SSOT float,
/// `constitution`, and inner-attribute scanners (zero duplicated production logic).
#[cfg(test)]
pub fn scan_ffi_boundary_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    let mut violations = scan_float_usage_in_source(parsed.prod_code_no_attrs(), rel_path);
    let (unsafe_v, _) =
        crate::gates::constitution::scan_ffi_unsafe_constitution_parsed(&parsed, rel_path);
    violations.extend(unsafe_v);
    for attr in parsed.ir.iter_attributes(&parsed.source, false) {
        if attr.is_inner && attr_allows_unsafe_code(&attr.compact) {
            violations.push(format!(
                "FFI boundary gate: {rel_path}:{}: crate-wide `#![allow(unsafe_code)]` / \
                 `#![expect(unsafe_code)]` is forbidden",
                attr.line
            ));
        }
    }
    violations
}

/// Confines production calls to clearance-minting primitives (`mint_verified`, `match_verified`,
/// `mint_*_clearance*`) and unauthorized `Clearance<Action|Commit>` return paths strictly to
/// `ALLOWED_CLEARANCE_GRANT_FILES` (plus `step.rs` for `KernelDecision` accessors).
#[cfg(test)]
pub fn scan_disallowed_clearance_grant_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_disallowed_clearance_grant_code(parsed.prod_code(), rel_path)
}

const CONFINED_CLEARANCE_GRANT_IDENTS: &[&str] = &[
    "mint_verified",
    "mint_verified_at",
    "match_verified",
    "mint_action_clearance",
    "mint_action_clearance_at",
    "mint_commit_clearance",
    "mint_commit_clearance_at",
];

const ALLOWED_CLEARANCE_RETURN_FILES: &[&str] = &[
    "substrate/abstraction/liminal/src/axiom.rs",
    "substrate/abstraction/kernel/src/junction.rs",
    "substrate/abstraction/kernel/src/step.rs",
];

fn scan_disallowed_clearance_grant_code(code_only: &str, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let allowed_list = ALLOWED_CLEARANCE_GRANT_FILES.join("` and `");
    for (offset, ident) in iter_idents(code_only) {
        if CONFINED_CLEARANCE_GRANT_IDENTS.contains(&ident) {
            let lineno = line_number_at(code_only, offset);
            violations.push(format!(
                "Clearance confinement gate: {rel_path}:{lineno}: `{ident}` is confined to \
                 `{allowed_list}`"
            ));
        }
    }

    if !ALLOWED_CLEARANCE_RETURN_FILES.contains(&rel_path) {
        let bytes = code_only.as_bytes();
        let mut idx = 0usize;
        while idx + 2 < bytes.len() {
            if bytes[idx] == b'-' && bytes[idx + 1] == b'>' {
                let tail = &code_only[idx + 2..];
                let end = tail.find(['{', ';']).unwrap_or(tail.len());
                let ret_ty = &tail[..end];
                if let Some(c_pos) = ret_ty.find("Clearance") {
                    let after_c = &ret_ty[c_pos + "Clearance".len()..];
                    if after_c.contains('<')
                        && (after_c.contains("Action") || after_c.contains("Commit"))
                    {
                        let lineno = line_number_at(code_only, idx);
                        violations.push(format!(
                            "Clearance confinement gate: {rel_path}:{lineno}: returning \
                             `Clearance<Action|Commit>` is confined to `liminal/axiom.rs`, \
                             `kernel/junction.rs`, and `kernel/step.rs`"
                        ));
                    }
                }
                idx += 2 + end;
                continue;
            }
            idx += 1;
        }
    }

    violations
}

/// Verifies a pure mathematical LUT file (`crc32_lut.rs`):
/// - Forbids any `fn` declarations in non-test code (zero executable logic leakage)
/// - Enforces zero float types/literals and zero `unsafe`
/// - Requires `///` rationale doc comments on every `const` table item.
#[cfg(test)]
pub fn scan_pure_lut_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_pure_lut_parsed(&parsed, rel_path)
}

fn scan_pure_lut_parsed(parsed: &ParsedRustFile, rel_path: &str) -> Vec<String> {
    let mut violations = scan_invariants_ledger_parsed(parsed, rel_path);
    violations.extend(scan_disallowed_unsafe_parsed(parsed, rel_path));

    let code_no_attrs = parsed.prod_code_no_attrs();
    for (offset, ident) in iter_idents(code_no_attrs) {
        if ident == "fn" {
            let lineno = line_number_at(code_no_attrs, offset);
            violations.push(format!(
                "Pure LUT gate: {rel_path}:{lineno}: `fn` definitions are forbidden inside pure \
                 LUT files (move logic into an implementation module)"
            ));
        }
    }
    violations
}

#[inline]
fn is_tuple_field_index(bytes: &[u8], i: usize) -> bool {
    i > 0 && bytes[i - 1] == b'.' && !(i >= 2 && bytes[i - 2] == b'.')
}

/// Yields `(byte_offset, is_float, raw_token)` for every numeric literal token in `code_no_attrs`
/// (excluding tuple field indices `.0` and identifier suffixes).
fn iter_numeric_tokens(code_no_attrs: &str) -> Vec<(usize, bool, &str)> {
    let bytes = code_no_attrs.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if bytes[i].is_ascii_digit()
            && (i == 0 || !is_ident_cont(bytes[i - 1]))
            && !is_tuple_field_index(bytes, i)
        {
            let (end, is_float, tok) = parse_numeric_token(code_no_attrs, i);
            out.push((i, is_float, tok));
            i = end;
            continue;
        }
        i += 1;
    }
    out
}

/// Scans stripped Rust code for float types (`f32`/`f64`) or float literals (`1.0`, `1.`, `1e3`).
pub fn scan_float_usage_in_source(code_no_attrs: &str, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for (offset, ident) in iter_idents(code_no_attrs) {
        if matches!(ident, "f32" | "f64") {
            let lineno = line_number_at(code_no_attrs, offset);
            violations.push(format!(
                "Zero-float gate: {rel_path}:{lineno}: disallowed float type `{ident}`"
            ));
        }
    }
    for (offset, is_float, tok) in iter_numeric_tokens(code_no_attrs) {
        if is_float {
            let lineno = line_number_at(code_no_attrs, offset);
            violations.push(format!(
                "Zero-float gate: {rel_path}:{lineno}: disallowed float literal `{tok}`"
            ));
        }
    }
    violations
}

fn parse_numeric_token(text: &str, start: usize) -> (usize, bool, &str) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = start;
    let mut is_float = false;

    if i + 1 < n
        && bytes[i] == b'0'
        && matches!(bytes[i + 1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
    {
        i += 2;
        while i < n && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
            i += 1;
        }
        while i < n && is_ident_cont(bytes[i]) {
            i += 1;
        }
        return (i, false, &text[start..i]);
    }

    while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
        i += 1;
    }

    if i < n && bytes[i] == b'.' {
        if i + 1 < n && bytes[i + 1].is_ascii_digit() {
            is_float = true;
            i += 1;
            while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
        } else if i + 1 == n
            || (bytes[i + 1] != b'.' && !bytes[i + 1].is_ascii_alphabetic() && bytes[i + 1] != b'_')
        {
            // Trailing-dot float literal (e.g., `1.`, `0.`), distinct from range (`0..1`) and
            // method calls (`0.to_le_bytes()`).
            is_float = true;
            i += 1;
            return (i, is_float, &text[start..i]);
        }
    }

    if i < n && matches!(bytes[i], b'e' | b'E') {
        let mut exp_i = i + 1;
        if exp_i < n && matches!(bytes[exp_i], b'+' | b'-') {
            exp_i += 1;
        }
        if exp_i < n && bytes[exp_i].is_ascii_digit() {
            is_float = true;
            i = exp_i;
            while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
        }
    }

    let suffix_start = i;
    while i < n && is_ident_cont(bytes[i]) {
        i += 1;
    }
    let suffix = &text[suffix_start..i];
    if matches!(suffix, "f32" | "f64") {
        is_float = true;
    }

    (i, is_float, &text[start..i])
}

fn eval_integer_literal(raw_tok: &str) -> Option<u128> {
    let mut body = raw_tok;
    for suf in INTEGER_SUFFIXES {
        if let Some(stripped) = body.strip_suffix(suf)
            && !stripped.is_empty()
        {
            body = stripped;
            break;
        }
    }
    let (radix, digits) =
        if let Some(rest) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
            (16, rest)
        } else if let Some(rest) = body.strip_prefix("0b").or_else(|| body.strip_prefix("0B")) {
            (2, rest)
        } else if let Some(rest) = body.strip_prefix("0o").or_else(|| body.strip_prefix("0O")) {
            (8, rest)
        } else {
            (10, body)
        };
    let cleaned: String = digits.chars().filter(|&c| c != '_').collect();
    if cleaned.is_empty() {
        return None;
    }
    u128::from_str_radix(&cleaned, radix).ok()
}

/// Yields `(const_offset, name, colon_pos)` for every `const <name>:` item declaration in
/// `code_no_attrs` (excluding const generic parameters `<const N: usize>` and `const fn`/`_`).
fn iter_const_decls(code_no_attrs: &str) -> Vec<(usize, &str, usize)> {
    let bytes = code_no_attrs.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    for (offset, ident) in iter_idents(code_no_attrs) {
        if ident != "const" {
            continue;
        }
        let before_trimmed = code_no_attrs[..offset].trim_end();
        if before_trimmed.ends_with('<') || before_trimmed.ends_with(',') {
            continue;
        }
        let ws1 = skip_ws(bytes, offset + ident.len());
        let Some((name, after_name)) = read_ident(code_no_attrs, ws1) else {
            continue;
        };
        if matches!(name, "fn" | "unsafe" | "_") {
            continue;
        }
        let ws2 = skip_ws(bytes, after_name);
        if ws2 < n && bytes[ws2] == b':' {
            out.push((offset, name, ws2));
        }
    }
    out
}

/// Scans stripped attribute-free production code outside `invariants.rs` for:
/// 1. Numeric `const` definitions (except const generic parameters `<const N: usize>`), and
/// 2. Raw numeric literals `>= 2` (allowing mathematical identity elements `0` and `1`).
#[cfg(test)]
pub fn scan_magic_numbers_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_magic_numbers_code(parsed.prod_code_no_attrs(), rel_path)
}

fn scan_magic_numbers_code(code_no_attrs: &str, rel_path: &str) -> Vec<String> {
    let mut violations = scan_float_usage_in_source(code_no_attrs, rel_path);

    let bytes = code_no_attrs.as_bytes();
    let n = bytes.len();

    for (offset, next_word, ws2) in iter_const_decls(code_no_attrs) {
        let type_start = skip_ws(bytes, ws2 + 1);
        let mut type_end = type_start;
        while type_end < n && !matches!(bytes[type_end], b'=' | b';' | b'>' | b',') {
            type_end += 1;
        }
        if type_end >= n || !matches!(bytes[type_end], b'=' | b';') {
            continue;
        }
        let type_slice = &code_no_attrs[type_start..type_end];
        let is_numeric_const = iter_idents(type_slice)
            .iter()
            .any(|&(_, ty_tok)| PRIMITIVE_NUMERIC_TYPES.contains(&ty_tok));
        if is_numeric_const {
            let lineno = line_number_at(code_no_attrs, offset);
            violations.push(format!(
                "Invariants ledger gate (numeric const outside invariants.rs): \
                 {rel_path}:{lineno}: `const {next_word}: {}`",
                type_slice.trim()
            ));
        }
    }

    for (offset, is_float, tok) in iter_numeric_tokens(code_no_attrs) {
        if !is_float && !matches!(eval_integer_literal(tok), Some(0 | 1)) {
            let lineno = line_number_at(code_no_attrs, offset);
            violations.push(format!(
                "Magic-number gate: {rel_path}:{lineno}: raw numeric literal `{tok}` \
                 outside invariants.rs (define a documented invariant instead)"
            ));
        }
    }

    violations
}

/// Verifies every `const` item in `invariants.rs` (or a pure LUT file) carries an immediately
/// preceding `///` rationale doc comment and zero float tokens (immune to `/* */` comment spoofing).
#[cfg(test)]
pub fn scan_invariants_ledger_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_invariants_ledger_parsed(&parsed, rel_path)
}

fn scan_invariants_ledger_parsed(parsed: &ParsedRustFile, rel_path: &str) -> Vec<String> {
    let code_no_attrs = parsed.prod_code_no_attrs();
    let mut violations = scan_float_usage_in_source(code_no_attrs, rel_path);
    let all_lines: Vec<&str> = parsed.source.lines().collect();

    for (offset, name, _) in iter_const_decls(code_no_attrs) {
        let lineno = line_number_at(code_no_attrs, offset);
        let mut has_doc = false;
        let mut back = lineno - 1;
        let mut in_multiline_attr = false;
        while back > 0 {
            back -= 1;
            let prev = all_lines.get(back).copied().unwrap_or("").trim();
            if in_multiline_attr {
                if prev.starts_with("#[") {
                    in_multiline_attr = false;
                }
                continue;
            }
            if prev.starts_with("#[") {
                continue;
            }
            if prev.ends_with(']') && !prev.starts_with("///") && !prev.starts_with("//") {
                in_multiline_attr = true;
                continue;
            }
            if prev.starts_with("///") {
                if prev.trim_start_matches('/').trim().len() >= 4 {
                    has_doc = true;
                    break;
                }
                continue;
            }
            break;
        }
        if !has_doc {
            violations.push(format!(
                "Invariants ledger gate: {rel_path}:{lineno}: `const {name}` lacks a `///` \
                 rationale doc comment"
            ));
        }
    }

    violations
}

/// Rejects any `crate::host` or `crate::<adapter_subdir>` import/reference inside non-runtime
/// adapter core modules so `--no-default-features` pure cores stay strictly isolated.
#[cfg(test)]
pub fn scan_llm_runtime_isolation_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_adapter_runtime_isolation_code(parsed.prod_code(), rel_path, "runtime_adapter")
}

fn scan_adapter_runtime_isolation_code(
    code_only: &str,
    rel_path: &str,
    adapter_subdir: &str,
) -> Vec<String> {
    let subdir_pat = format!("crate::{adapter_subdir}");
    let mut violations = Vec::new();
    for (idx, line) in code_only.lines().enumerate() {
        if line.contains("crate::host") || line.contains(&subdir_pat) {
            violations.push(format!(
                "Adapter isolation gate: {rel_path}:{}: runtime module reference is forbidden \
                 outside {adapter_subdir} modules",
                idx + 1
            ));
        }
    }
    violations
}

fn is_phase_field_phrase(line: &str, word_start: usize, lower_word: &str) -> bool {
    if lower_word != "field" {
        return false;
    }
    let before = line[..word_start].trim_end();
    let lower_before = before.to_ascii_lowercase();
    let Some(prefix) = lower_before.strip_suffix("phase") else {
        return false;
    };
    prefix
        .as_bytes()
        .last()
        .is_none_or(|&b| !b.is_ascii_alphanumeric() && b != b'_')
}

/// Unified vocabulary scanner over `ParsedRustFile::prod_text()` for both `AdapterGlobalOnly`
/// (`core_domain_agnostic = false`) and `CoreDomainAgnostic` (`core_domain_agnostic = true`).
fn scan_vocabulary_in_prod_text(
    prod_text: &str,
    rel_path: &str,
    core_domain_agnostic: bool,
) -> Vec<String> {
    let mut violations = Vec::new();

    for (idx, line) in prod_text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let lineno = idx + 1;
        for hit in scan_two_stage_forbidden_line(
            line,
            NORMALIZED_FORBIDDEN_COMPOUNDS,
            NORMALIZED_FORBIDDEN_WORDS,
            NORMALIZED_FORBIDDEN_DOT_EXTS,
        ) {
            violations.push(format!(
                "Vocabulary gate (normalized): {rel_path}:{lineno}: disallowed {hit}"
            ));
        }
        let lower = line.to_ascii_lowercase();
        for &compound in GLOBAL_BANNED_COMPOUNDS {
            if lower.contains(compound) {
                violations.push(format!(
                    "Vocabulary gate: {rel_path}:{lineno}: disallowed term `{compound}`"
                ));
            }
        }
        if core_domain_agnostic {
            for &compound in DOMAIN_BANNED_COMPOUNDS {
                if lower.contains(compound) {
                    violations.push(format!(
                        "Vocabulary gate: {rel_path}:{lineno}: disallowed term `{compound}`"
                    ));
                }
            }
        }

        let bytes = line.as_bytes();
        let n = bytes.len();
        let mut i = 0;
        while i < n {
            if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
                let start = i;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let word = &line[start..i];
                let lower_word = word.to_ascii_lowercase();
                let sub_words = split_ident_tokens(word);
                for sub in &sub_words {
                    if CONSTITUTIONAL_BANNED_VOCAB.contains(&sub.as_str()) {
                        violations.push(format!(
                            "Vocabulary gate: {rel_path}:{lineno}: disallowed word `{sub}` in \
                             `{word}`"
                        ));
                    } else if core_domain_agnostic
                        && let Some(category) = CORE_DOMAIN_CATEGORIES
                            .iter()
                            .find_map(|&(cat, words)| words.contains(&sub.as_str()).then_some(cat))
                    {
                        violations.push(format!(
                            "Domain-agnostic gate ({category}): {rel_path}:{lineno}: disallowed \
                             domain word `{sub}` in `{word}`"
                        ));
                    } else if matches!(sub.as_str(), "field" | "fields")
                        && !lower_word.contains("bitfield")
                        && !is_phase_field_phrase(line, start, &lower_word)
                    {
                        violations.push(format!(
                            "Vocabulary gate: {rel_path}:{lineno}: disallowed spatial term \
                             `{sub}` in `{word}` (use `space` or `member`)"
                        ));
                    }
                }
            } else {
                i += 1;
            }
        }
    }

    violations
}

/// Scans non-Rust core-domain metadata text (C public headers under `ffi/include/liminika/` and
/// `substrate/*/*/Cargo.toml` `description` lines) for constitutional and external-domain terms
/// without enforcing the Rust spatial `field`/`fields` rule on C struct comments.
pub fn scan_core_domain_metadata_text(text: &str, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let lineno = idx + 1;
        let lower = line.to_ascii_lowercase();
        for &compound in GLOBAL_BANNED_COMPOUNDS
            .iter()
            .chain(DOMAIN_BANNED_COMPOUNDS.iter())
        {
            if lower.contains(compound) {
                violations.push(format!(
                    "Domain-agnostic metadata gate: {rel_path}:{lineno}: disallowed term \
                     `{compound}`"
                ));
            }
        }
        let bytes = line.as_bytes();
        let n = bytes.len();
        let mut i = 0;
        while i < n {
            if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
                let start = i;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let word = &line[start..i];
                for sub in split_ident_tokens(word) {
                    if CONSTITUTIONAL_BANNED_VOCAB.contains(&sub.as_str()) {
                        violations.push(format!(
                            "Domain-agnostic metadata gate: {rel_path}:{lineno}: disallowed word \
                             `{sub}` in `{word}`"
                        ));
                    } else if let Some(category) = CORE_DOMAIN_CATEGORIES
                        .iter()
                        .find_map(|&(cat, words)| words.contains(&sub.as_str()).then_some(cat))
                    {
                        violations.push(format!(
                            "Domain-agnostic metadata gate ({category}): {rel_path}:{lineno}: \
                             disallowed domain word `{sub}` in `{word}`"
                        ));
                    }
                }
            } else {
                i += 1;
            }
        }
    }
    violations
}

/// Scans non-test source in `VocabPolicy::AdapterGlobalOnly` crates for global banned terms.
#[cfg(test)]
pub fn scan_adapter_vocabulary_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_vocabulary_in_prod_text(parsed.prod_text(), rel_path, false)
}

/// Scans non-test source in `VocabPolicy::CoreDomainAgnostic` crates for forbidden global and
/// external-domain vocabulary.
#[cfg(test)]
pub fn scan_pure_vocabulary_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_vocabulary_in_prod_text(parsed.prod_text(), rel_path, true)
}

/// Returns `true` when `ch` falls in the disallowed raw CJK / Kana / Hangul / fullwidth ranges.
#[inline]
pub fn is_disallowed_raw_cjk_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{3000}'..='\u{30FF}'
            | '\u{31F0}'..='\u{31FF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{AC00}'..='\u{D7AF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{FF00}'..='\u{FFEF}'
    )
}

/// Scans `text` for raw CJK / Kana / Hangul / fullwidth characters.
pub fn scan_raw_cjk_in_source(text: &str, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if let Some((col_idx, ch)) = line
            .chars()
            .enumerate()
            .find(|&(_, c)| is_disallowed_raw_cjk_char(c))
        {
            violations.push(format!(
                "Raw CJK/fullwidth char (U+{:04X}): {rel_path}:{}:{}",
                ch as u32,
                idx + 1,
                col_idx + 1,
            ));
        }
    }
    violations
}

/// Shared single-file basic hygiene checker (LF, 2-line path + SPDX header, raw CJK ban,
/// `<= MAX_LINE_COLS`, and optional `< MAX_PROD_LOC_PER_FILE`), reused by both active workspace
/// and isolated crate gates.
pub fn check_file_basic_hygiene(
    parsed: &ParsedRustFile,
    rel: &str,
    gate_label: &str,
    check_loc: bool,
) -> Vec<String> {
    let mut violations = Vec::new();
    let raw = &parsed.source;
    if raw.contains('\r') {
        violations.push(format!("{gate_label} (LF): {rel}: contains CR (`\\r`)"));
    }
    let lines: Vec<&str> = raw.lines().collect();
    let expected_l1 = format!("// name: {rel}");
    let expected_l2 = format!("// {CANONICAL_SPDX_TOKEN}");
    if lines.first().copied() != Some(expected_l1.as_str()) {
        violations.push(format!(
            "{gate_label} (header): {rel}:1: expected `{expected_l1}`"
        ));
    }
    if lines.get(1).copied() != Some(expected_l2.as_str()) {
        violations.push(format!(
            "{gate_label} (SPDX): {rel}:2: expected `{expected_l2}`"
        ));
    }
    violations.extend(scan_raw_cjk_in_source(raw, rel));
    for (idx, line) in lines.iter().enumerate() {
        let col_len = line.chars().count();
        if col_len > MAX_LINE_COLS {
            violations.push(format!(
                "{gate_label} (width > {MAX_LINE_COLS}): {rel}:{}: {col_len} chars",
                idx + 1
            ));
        }
    }
    if lines.len() > MAX_FILE_TOTAL_LINES {
        violations.push(format!(
            "{gate_label} (total lines > {MAX_FILE_TOTAL_LINES}): {rel}: {} lines",
            lines.len()
        ));
    }
    if check_loc {
        let prod_loc = parsed.prod_loc();
        if prod_loc >= MAX_PROD_LOC_PER_FILE {
            violations.push(format!(
                "{gate_label} (LOC >= {MAX_PROD_LOC_PER_FILE}): {rel}: {prod_loc} prod LOC"
            ));
        }
    }
    violations
}

fn format_pct_bp(actual: usize, system_prod_loc: usize) -> String {
    match ratio_basis_points(actual, system_prod_loc) {
        Some(bp) => format!("{}.{:02}%", bp / 100, bp % 100),
        None => "N/A".to_string(),
    }
}

/// Computes the root workspace System production LOC denominator (`boundary_role !=
/// Envelope`, strictly excluding `xtask`, `archive/eval/candle_eval`, and `fuzz`).
pub fn compute_system_prod_loc(repo_root: &Path, tree: &RepoTree) -> usize {
    let mut total = 0usize;
    for spec in WORKSPACE_CRATES {
        if spec.boundary_role == BoundaryRole::Envelope {
            continue;
        }
        let src_prefix = format!("{}/src", spec.dir);
        for rel in tree.rs_files_under(&src_prefix) {
            if rel.contains("/tests/") {
                continue;
            }
            if let Ok(parsed) = tree.parsed_rust(repo_root, rel) {
                total += parsed.prod_loc();
            }
        }
    }
    total
}

/// Pure validator enforcing the floored integer relative-ratio ceiling on `xtask/src/` total
/// production LOC (`max(MIN_XTASK_PROD_LOC_FLOOR, (system_prod_loc * 36) / 100)`).
pub fn check_xtask_prod_loc_budget(
    xtask_prod_loc: usize,
    system_prod_loc: usize,
) -> Option<String> {
    let Some(effective_cap) = effective_xtask_prod_loc_cap(system_prod_loc) else {
        return Some(format!(
            "Envelope LOC budget gate: root System prod LOC denominator is 0 \
             (fail-closed; xtask prod LOC is {xtask_prod_loc})"
        ));
    };
    if xtask_prod_loc > effective_cap {
        let pct = format_pct_bp(xtask_prod_loc, system_prod_loc);
        Some(format!(
            "Envelope LOC budget gate: `xtask/src/` total prod LOC is {xtask_prod_loc} \
             ({pct} of System {system_prod_loc} prod LOC), exceeding effective cap \
             {effective_cap} (max(floor {MIN_XTASK_PROD_LOC_FLOOR}, \
             {MAX_XTASK_PROD_LOC_PCT}% of System))"
        ))
    } else {
        None
    }
}

/// Formats an advisory-only notice when workspace `*/tests/*.rs` total lines exceed the
/// SQLite-style reference ratio (`max(MIN_INTEGRATION_TEST_LINES_FLOOR, 50% of System)`).
///
/// Advisory only — never fails `cargo xtask --check` (per-file `MAX_FILE_TOTAL_LINES = 2,000`
/// and `xtask/src/` `36%` ceilings remain strict hard errors).
pub fn format_integration_test_line_advisory(
    total_lines: usize,
    system_prod_loc: usize,
) -> Option<String> {
    let effective_cap = effective_integration_test_lines_cap(system_prod_loc)?;
    if total_lines > effective_cap {
        let pct = format_pct_bp(total_lines, system_prod_loc);
        Some(format!(
            "Integration test LOC advisory (informational only; never fails --check): workspace \
             `*/tests/*.rs` total is {total_lines} lines ({pct} of System {system_prod_loc} prod \
             LOC), above reference {effective_cap} (max(floor {MIN_INTEGRATION_TEST_LINES_FLOOR}, \
             {MAX_INTEGRATION_TEST_LINES_PCT}% of System))"
        ))
    } else {
        None
    }
}

/// Enforces LF, two-line SPDX header, `<= 120` columns, zero raw CJK, `< 2,000` prod LOC,
/// `xtask` total prod LOC ceiling, workspace-wide zero `allow`/`expect(clippy::...)`,
/// single-ledger `invariants.rs` magic-number prohibition, pure LUT isolation, `unsafe` boundary
/// isolation, and multi-domain vocabulary isolation across one crate.
pub fn check_single_crate_active_sources(
    repo_root: &Path,
    tree: &RepoTree,
    spec: &CrateSpec,
) -> Vec<String> {
    let mut violations = Vec::new();
    let crate_root = repo_root.join(spec.dir);
    if !crate_root.is_dir() {
        violations.push(format!("Active crate gate: missing directory {}", spec.dir));
        return violations;
    }
    let canonical_invariants = format!("{}/src/invariants.rs", spec.dir);
    let adapter_prefix = spec
        .runtime_feature_isolation
        .map(|iso| format!("{}/src/{}/", spec.dir, iso.adapter_subdir));
    let lib_rel = format!("{}/src/lib.rs", spec.dir);
    let mut xtask_prod_loc = 0usize;

    for rel in tree.rs_files_under(spec.dir) {
        let parsed = match tree.parsed_rust(repo_root, rel) {
            Ok(p) => p,
            Err(e) => {
                violations.push(format!("Active crate gate: {e}"));
                continue;
            }
        };
        let is_test_dir = rel.contains("/tests/");
        violations.extend(check_file_basic_hygiene(
            &parsed,
            rel,
            "Hygiene gate",
            !is_test_dir,
        ));
        if is_test_dir {
            continue;
        }
        if spec.tier == WorkspaceTier::Tooling {
            xtask_prod_loc += parsed.prod_loc();
        }

        let code_only = parsed.prod_code();
        violations.extend(scan_disallowed_clippy_allow_parsed(&parsed, rel));

        if spec.single_invariants_ledger {
            if rel == canonical_invariants {
                violations.extend(scan_invariants_ledger_parsed(&parsed, rel));
            } else if ALLOWED_PURE_LUT_FILES.contains(&rel) {
                violations.extend(scan_pure_lut_parsed(&parsed, rel));
            } else {
                violations.extend(scan_magic_numbers_code(parsed.prod_code_no_attrs(), rel));
            }
        } else if spec.zero_float {
            violations.extend(scan_float_usage_in_source(parsed.prod_code_no_attrs(), rel));
        }

        if spec.unsafe_policy == UnsafePolicy::Forbid {
            violations.extend(scan_disallowed_unsafe_parsed(&parsed, rel));
        }

        if spec.vocab_policy != VocabPolicy::ToolingExempt
            && !ALLOWED_CLEARANCE_GRANT_FILES.contains(&rel)
        {
            violations.extend(scan_disallowed_clearance_grant_code(code_only, rel));
        }

        match spec.vocab_policy {
            VocabPolicy::CoreDomainAgnostic => {
                violations.extend(scan_vocabulary_in_prod_text(parsed.prod_text(), rel, true));
            }
            VocabPolicy::AdapterGlobalOnly => {
                violations.extend(scan_vocabulary_in_prod_text(parsed.prod_text(), rel, false));
            }
            VocabPolicy::ToolingExempt => {}
        }

        if let Some(iso) = spec.runtime_feature_isolation {
            let in_adapter = rel == lib_rel
                || adapter_prefix
                    .as_deref()
                    .is_some_and(|prefix| rel.starts_with(prefix));
            if !in_adapter {
                violations.extend(scan_adapter_runtime_isolation_code(
                    code_only,
                    rel,
                    iso.adapter_subdir,
                ));
            }
        }
    }

    if spec.tier == WorkspaceTier::Tooling {
        let system_prod_loc = compute_system_prod_loc(repo_root, tree);
        if let Some(err) = check_xtask_prod_loc_budget(xtask_prod_loc, system_prod_loc) {
            violations.push(err);
        }
    }
    violations
}

/// Enforces LF, two-line SPDX header, `<= 120` columns, zero raw CJK, `< 2,000` prod LOC,
/// workspace-wide zero `allow`/`expect(clippy::...)`, single-ledger `invariants.rs` magic-number
/// prohibition, pure LUT isolation, `unsafe` boundary isolation, and multi-domain vocabulary
/// isolation across all crates in [`WORKSPACE_CRATES`] (plus clippy-allow enforcement on
/// `archive/eval/candle_eval/src/`).
pub fn check_active_sources(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();

    for spec in WORKSPACE_CRATES {
        violations.extend(check_single_crate_active_sources(repo_root, tree, spec));
    }

    // Note: Workspace `*/tests/*.rs` aggregate ratio is advisory-only (reported in `--hotspots`
    // and `ARCHITECTURE_MAP.md`), while per-file `MAX_FILE_TOTAL_LINES = 2,000` and `xtask/src/`
    // `36%` ceilings remain strictly hard-enforced.

    for rel in tree.rs_files_under("archive/eval/candle_eval/src") {
        if rel.contains("/tests/") {
            continue;
        }
        if let Ok(parsed) = tree.parsed_rust(repo_root, rel) {
            violations.extend(scan_disallowed_clippy_allow_parsed(&parsed, rel));
        }
    }

    // Read-only CoreDomainAgnostic scans across C-ABI public headers and `substrate/` crate
    // manifest `description` metadata.
    for file in &tree.files {
        let rel = file.rel.as_str();
        if rel.starts_with("ffi/include/liminika/") && rel.ends_with(".h") {
            match std::fs::read_to_string(repo_root.join(rel)) {
                Ok(text) => violations.extend(scan_core_domain_metadata_text(&text, rel)),
                Err(e) => violations.push(format!(
                    "Domain-agnostic metadata gate: failed reading `{rel}`: {e}"
                )),
            }
        } else if rel.starts_with("substrate/") && rel.ends_with("/Cargo.toml") {
            match std::fs::read_to_string(repo_root.join(rel)) {
                Ok(text) => {
                    for (idx, line) in text.lines().enumerate() {
                        if line.trim_start().starts_with("description") {
                            for err in scan_core_domain_metadata_text(line, rel) {
                                violations.push(err.replace(":1:", &format!(":{}:", idx + 1)));
                            }
                        }
                    }
                }
                Err(e) => violations.push(format!(
                    "Domain-agnostic metadata gate: failed reading `{rel}`: {e}"
                )),
            }
        }
    }

    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_file(rel: &str, total_lines: usize) -> ParsedRustFile {
        let mut s = format!("// name: {rel}\n// {CANONICAL_SPDX_TOKEN}\n");
        for _ in 2..total_lines {
            s.push_str("// pad\n");
        }
        ParsedRustFile::from_source(s)
    }

    #[test]
    fn file_total_line_cap_accepts_exact_ceiling_and_rejects_overflow() {
        let rel = "substrate/interpretation/runtime/tests/synthetic.rs";
        let at_cap = synthetic_file(rel, MAX_FILE_TOTAL_LINES);
        assert!(check_file_basic_hygiene(&at_cap, rel, "Test gate", false).is_empty());

        let over_cap = synthetic_file(rel, MAX_FILE_TOTAL_LINES + 1);
        let errs = check_file_basic_hygiene(&over_cap, rel, "Test gate", false);
        assert_eq!(errs.len(), 1);
        assert!(errs[0].contains("total lines >"));
    }

    #[test]
    fn core_domain_metadata_catches_new_unambiguous_domain_terms_and_ignores_memcpy() {
        let clean = "/* Safe memcpy transfer over fixed C POD fields */\n\
                     description = \"Domain-agnostic pure integer substrate\"\n";
        assert!(
            scan_core_domain_metadata_text(clean, "ffi/include/liminika/lmnk_abi.h").is_empty()
        );

        for term in [
            "chatbot",
            "copilot",
            "ollama",
            "vllm",
            "llamacpp",
            "openai",
            "anthropic",
            "vectordb",
            "qdrant",
            "milvus",
            "pinecone",
            "chromadb",
            "mcp",
        ] {
            let dirty = format!("description = \"Bridge for {term} integration\"\n");
            let hits =
                scan_core_domain_metadata_text(&dirty, "substrate/abstraction/liminal/Cargo.toml");
            assert!(
                hits.iter().any(|h| h.contains(term)),
                "expected `{term}` hit in {hits:?}"
            );
        }
    }

    #[test]
    fn floored_ratio_loc_budgets_cover_ratio_region_floor_protection_and_zero_fail_closed() {
        // 1. Ratio-dominant region (System = 80,000 -> xtask cap 28,800 [36%], integ cap 40,000 [50%]).
        assert_eq!(effective_xtask_prod_loc_cap(80_000), Some(28_800));
        assert!(check_xtask_prod_loc_budget(28_800, 80_000).is_none());
        let xtask_ratio_err =
            check_xtask_prod_loc_budget(28_801, 80_000).expect("ratio +1 overflow must fail");
        assert!(xtask_ratio_err.contains("28801") && xtask_ratio_err.contains("28800"));
        assert!(xtask_ratio_err.contains("36.00%"));

        assert_eq!(effective_integration_test_lines_cap(80_000), Some(40_000));
        assert!(format_integration_test_line_advisory(40_000, 80_000).is_none());
        let integ_ratio_adv =
            format_integration_test_line_advisory(40_001, 80_000).expect("ratio +1 emits advisory");
        assert!(integ_ratio_adv.contains("40001") && integ_ratio_adv.contains("40000"));
        assert!(integ_ratio_adv.contains("50.00%") && integ_ratio_adv.contains("advisory"));

        // 2. Floor-protected region: shrinking System (e.g. 50,000) must NOT penalize simplification.
        assert_eq!(
            effective_xtask_prod_loc_cap(50_000),
            Some(MIN_XTASK_PROD_LOC_FLOOR)
        );
        assert!(check_xtask_prod_loc_budget(MIN_XTASK_PROD_LOC_FLOOR, 50_000).is_none());
        let xtask_floor_err = check_xtask_prod_loc_budget(MIN_XTASK_PROD_LOC_FLOOR + 1, 50_000)
            .expect("floor +1 overflow must fail");
        assert!(xtask_floor_err.contains("floor 25500"));

        assert_eq!(
            effective_integration_test_lines_cap(50_000),
            Some(MIN_INTEGRATION_TEST_LINES_FLOOR)
        );
        assert!(
            format_integration_test_line_advisory(MIN_INTEGRATION_TEST_LINES_FLOOR, 50_000)
                .is_none()
        );
        let integ_floor_adv =
            format_integration_test_line_advisory(MIN_INTEGRATION_TEST_LINES_FLOOR + 1, 50_000)
                .expect("floor +1 emits advisory");
        assert!(integ_floor_adv.contains("floor 35500"));

        // 3. Fail-closed on zero System prod LOC denominator (xtask hard error; advisory None).
        assert_eq!(effective_xtask_prod_loc_cap(0), None);
        assert_eq!(effective_integration_test_lines_cap(0), None);
        assert!(
            check_xtask_prod_loc_budget(1, 0)
                .expect("zero denom must fail closed")
                .contains("fail-closed")
        );
        assert!(format_integration_test_line_advisory(1, 0).is_none());
    }

    #[test]
    fn file_level_cfg_test_ssot_matches_inline_cfg_test_and_preserves_security_non_exemptions() {
        use crate::envelope::EXCISIONS;
        use crate::gates::axioms::audit_axiom_ea01_source;
        use crate::gates::constitution::scan_disallowed_allow_or_expect_parsed;
        use crate::gates::excisions::scan_ident_tombstones_in_code;
        use crate::gates::verification::scan_ignored_tests_in_source;

        let rt_spec = WORKSPACE_CRATES
            .iter()
            .find(|s| s.dir == "substrate/interpretation/runtime")
            .expect("runtime spec");
        let rel = "substrate/interpretation/runtime/src/helper_tests.rs";

        // (a) Leading `#![cfg(test)]` after header + `//!` doc comment: prod_loc == 0,
        //     prod_code_lines == 0, and exempt from production-only EA-01 / purity checks.
        let valid_test_file = concat!(
            "// name: substrate/interpretation/runtime/src/helper_tests.rs\n",
            "// SPDX-License-Identifier: MIT OR Apache-2.0\n",
            "//! Sibling test helper module.\n",
            "#![cfg(test)]\n",
            "use std::net::TcpStream;\n",
            "#[test]\n",
            "fn demo_test() { let _ = (42u32, 1.5f32, std::any::type_name::<TcpStream>()); }\n",
        );
        let parsed_ok = ParsedRustFile::from_source(valid_test_file.to_string());
        assert!(parsed_ok.ir.is_file_cfg_test);
        assert_eq!(parsed_ok.prod_loc(), 0);
        assert_eq!(parsed_ok.prod_code_lines(), 0);
        assert!(audit_axiom_ea01_source(&parsed_ok.source, &parsed_ok.ir, rel, rt_spec).is_empty());
        assert!(scan_float_usage_in_source(parsed_ok.prod_code_no_attrs(), rel).is_empty());
        assert!(scan_magic_numbers_in_source(valid_test_file, rel).is_empty());

        // (b) Spoofed comment `// #![cfg(test)]`, mid-file `#![cfg(test)]`, and nested module
        //     inner attribute are treated as production code and fail EA-01.
        for spoof in [
            "// #![cfg(test)]\npub fn leak() { let _ = std::net::TcpStream::connect(\"x\"); }\n",
            "/* #![cfg(test)] */\npub fn leak() { let _ = std::fs::read(\"x\"); }\n",
            "pub fn leak() { let _ = std::fs::read(\"x\"); }\n#![cfg(test)]\n",
            "mod inner { #![cfg(test)] }\npub fn leak() { let _ = std::fs::read(\"x\"); }\n",
        ] {
            let p = ParsedRustFile::from_source(spoof.to_string());
            assert!(!p.ir.is_file_cfg_test, "spoof must not match: `{spoof}`");
            assert!(p.prod_loc() > 0 && p.prod_code_lines() > 0);
            assert!(
                !audit_axiom_ea01_source(&p.source, &p.ir, rel, rt_spec).is_empty(),
                "EA-01 must catch spoofed file: `{spoof}`"
            );
        }

        // (c) Security non-exemption proof: `#![cfg(test)]` files STILL fail closed on
        //     `unsafe`, `#[allow(...)]`, unauthorized `#[ignore]`, `P-04` banned tokens, and
        //     `MAX_FILE_TOTAL_LINES` overflow.
        let hostile_test_file = concat!(
            "// name: substrate/interpretation/runtime/src/helper_tests.rs\n",
            "// SPDX-License-Identifier: MIT OR Apache-2.0\n",
            "#![cfg(test)]\n",
            "#[allow(dead_code)]\n",
            "fn forbidden_allow() {}\n",
            "#[test]\n",
            "#[ignore]\n",
            "fn forbidden_ignore() {\n",
            "    let _ = unsafe { core::mem::zeroed::<u8>() };\n",
            "    let _ = ",
            "air",
            "lock;\n",
            "}\n",
        );
        let hostile = ParsedRustFile::from_source(hostile_test_file.to_string());
        assert!(hostile.ir.is_file_cfg_test);
        assert!(
            !scan_disallowed_unsafe_in_source(hostile_test_file, rel).is_empty(),
            "unsafe inside #![cfg(test)] file must fail closed"
        );
        assert!(
            !scan_disallowed_allow_or_expect_parsed(&hostile, rel, false).is_empty(),
            "#[allow(...)] inside #![cfg(test)] file must fail closed"
        );
        assert!(
            !scan_ignored_tests_in_source(hostile_test_file).is_empty(),
            "#[ignore] inside #![cfg(test)] file must fail closed"
        );
        assert!(
            !scan_ident_tombstones_in_code(EXCISIONS, hostile.full_code(), rel).is_empty(),
            "P-04 banned token inside #![cfg(test)] file must fail closed"
        );

        let mut huge = format!("// name: {rel}\n// {CANONICAL_SPDX_TOKEN}\n#![cfg(test)]\n");
        for _ in 3..=MAX_FILE_TOTAL_LINES {
            huge.push_str("// pad\n");
        }
        let huge_parsed = ParsedRustFile::from_source(huge);
        assert!(huge_parsed.ir.is_file_cfg_test);
        assert_eq!(huge_parsed.prod_loc(), 0);
        let size_errs = check_file_basic_hygiene(&huge_parsed, rel, "Test gate", true);
        assert!(
            size_errs.iter().any(|e| e.contains("total lines >")),
            "MAX_FILE_TOTAL_LINES must still reject oversized #![cfg(test)] file: {size_errs:?}"
        );
    }

    #[test]
    fn live_system_prod_loc_denominator_excludes_envelope_and_passes_ratio_budgets() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let tree = RepoTree::scan(root).expect("scan repo");
        let system_loc = compute_system_prod_loc(root, &tree);
        assert!(system_loc > 0, "System crate prod LOC must be non-zero");

        let xtask_loc: usize = tree
            .rs_files_under("xtask/src")
            .into_iter()
            .filter_map(|rel| tree.parsed_rust(root, rel).ok())
            .map(|p| p.prod_loc())
            .sum();
        assert!(
            check_xtask_prod_loc_budget(xtask_loc, system_loc).is_none(),
            "live xtask prod LOC ({xtask_loc}) exceeded cap for System {system_loc}"
        );

        let mut integ_lines = 0usize;
        for spec in WORKSPACE_CRATES {
            for rel in tree.rs_files_under(spec.dir) {
                if rel.contains("/tests/")
                    && let Ok(p) = tree.parsed_rust(root, rel)
                {
                    integ_lines += p.source.lines().count();
                }
            }
        }
        // Integration test ratio is advisory-only (never fails `--check`), while reporting cleanly.
        let _ = format_integration_test_line_advisory(integ_lines, system_loc);
    }
}
