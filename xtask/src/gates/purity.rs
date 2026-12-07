// name: xtask/src/gates/purity.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Crate attribute, `invariants.rs` single-ledger magic-number prohibition, zero-float, pure LUT,
//! `unsafe` boundary, clearance confinement, vocabulary, raw-CJK, and active-source hygiene gates.

use std::fs;
use std::path::Path;

use crate::scanner::{
    blank_cfg_test_modules, extract_non_test_code, is_ident_cont, is_test_path, iter_idents,
    line_number_at, read_ident, rel_posix, skip_ws, split_ident_tokens,
    strip_attributes_preserve_lines, strip_cfg_test_tail, walk_rs_files,
};

use super::{
    ACTIVE_CRATES, ADAPTER_CRATES, ALLOWED_CLEARANCE_GRANT_FILES, ALLOWED_PURE_LUT_FILES,
    CLI_CRATES, FFI_BOUNDARY_CRATES, FORBID_UNSAFE_CRATES, HOST_CRATES, PURE_NO_STD_CRATES,
    SPEC_CRATES, STORE_CRATES,
};

const MAX_PROD_LOC_PER_FILE: usize = 2000;
const MAX_LINE_COLS: usize = 120;

const PRIMITIVE_NUMERIC_TYPES: &[&str] = &[
    "u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32", "i64", "i128", "isize", "f32",
    "f64",
];

const INTEGER_SUFFIXES: &[&str] = &[
    "u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32", "i64", "i128", "isize",
];

const GLOBAL_BANNED_WORDS: &[&str] = &[
    "gold",
    "moe",
    "hallucination",
    "hallucinations",
    "paranoia",
    "pheromone",
    "pheromones",
];

const LLM_BANNED_WORDS: &[&str] = &[
    "token",
    "tokens",
    "tokenizer",
    "tokenizers",
    "prompt",
    "prompts",
    "logit",
    "logits",
    "rope",
    "rotary",
    "persona",
    "personas",
    "vocab",
    "gguf",
    "safetensors",
    "candle",
    "llm",
    "llms",
    "attention",
    "transformer",
    "embedding",
    "embeddings",
    "cka",
    "rank1",
];

const BANNED_COMPOUND_SUBSTRINGS: &[&str] =
    &["kv_cache", "head_dim", "meta-os", "meta_os", "self_ref"];

/// Returns `true` when `raw` contains `needle` in non-test, comment/literal-stripped code
/// after removing all ASCII whitespace (preventing comment spoofing of `#![no_std]` etc.).
pub fn has_non_test_code_compact(raw: &str, needle: &str) -> bool {
    let code_only = extract_non_test_code(raw);
    let compact_code: String = code_only
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    let compact_needle: String = needle
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    compact_code.contains(&compact_needle)
}

/// Checks `#![no_std]`, `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`, and single
/// `invariants.rs` ledger presence across `crates/liminal`, `crates/kernel`, and `crates/core`
/// (plus `#![forbid(unsafe_code)]` on `xtask/src/main.rs`).
pub fn check_pure_crate_attributes_and_ledgers(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    for &crate_dir in PURE_NO_STD_CRATES {
        let lib_rs = repo_root.join(crate_dir).join("src/lib.rs");
        let rel_lib = rel_posix(repo_root, &lib_rs);
        let unsafe_attr = if FORBID_UNSAFE_CRATES.contains(&crate_dir) {
            "#![forbid(unsafe_code)]"
        } else {
            "#![deny(unsafe_code)]"
        };
        match fs::read_to_string(&lib_rs) {
            Ok(raw) => {
                for req in ["#![no_std]", unsafe_attr, "#![deny(missing_docs)]"] {
                    if !has_non_test_code_compact(&raw, req) {
                        violations.push(format!(
                            "Purity gate: {rel_lib}: missing mandatory crate attribute `{req}`"
                        ));
                    }
                }
            }
            Err(_) => {
                violations.push(format!("Purity gate: missing {rel_lib}"));
            }
        }

        let inv_rs = repo_root.join(crate_dir).join("src/invariants.rs");
        if !inv_rs.is_file() {
            violations.push(format!(
                "Invariants ledger gate: missing single ledger `{crate_dir}/src/invariants.rs`"
            ));
        }
        let legacy_consts = repo_root.join(crate_dir).join("src/constants.rs");
        if legacy_consts.exists() {
            violations.push(format!(
                "Invariants ledger gate: retired `{crate_dir}/src/constants.rs` must be merged \
                 into `invariants.rs`"
            ));
        }
    }
    for &crate_dir in SPEC_CRATES
        .iter()
        .chain(HOST_CRATES.iter())
        .chain(STORE_CRATES.iter())
        .chain(ADAPTER_CRATES.iter())
        .chain(CLI_CRATES.iter())
    {
        let lib_rs = repo_root.join(crate_dir).join("src/lib.rs");
        let rel_lib = rel_posix(repo_root, &lib_rs);
        match fs::read_to_string(&lib_rs) {
            Ok(raw) => {
                for req in ["#![forbid(unsafe_code)]", "#![deny(missing_docs)]"] {
                    if !has_non_test_code_compact(&raw, req) {
                        violations.push(format!(
                            "Lv.3 purity gate: {rel_lib}: missing mandatory attribute `{req}`"
                        ));
                    }
                }
            }
            Err(_) => {
                violations.push(format!("Lv.3 purity gate: missing {rel_lib}"));
            }
        }
    }
    for &crate_dir in CLI_CRATES {
        let main_rs = repo_root.join(crate_dir).join("src/main.rs");
        let rel_main = rel_posix(repo_root, &main_rs);
        match fs::read_to_string(&main_rs) {
            Ok(raw) => {
                for req in ["#![forbid(unsafe_code)]", "#![deny(missing_docs)]"] {
                    if !has_non_test_code_compact(&raw, req) {
                        violations.push(format!(
                            "Lv.3 CLI purity gate: {rel_main}: missing mandatory attribute `{req}`"
                        ));
                    }
                }
            }
            Err(_) => {
                violations.push(format!("Lv.3 CLI purity gate: missing {rel_main}"));
            }
        }
    }
    for &crate_dir in FFI_BOUNDARY_CRATES {
        let lib_rs = repo_root.join(crate_dir).join("src/lib.rs");
        let rel_lib = rel_posix(repo_root, &lib_rs);
        match fs::read_to_string(&lib_rs) {
            Ok(raw) => {
                for req in [
                    "#![deny(unsafe_code)]",
                    "#![deny(unsafe_op_in_unsafe_fn)]",
                    "#![deny(missing_docs)]",
                    "catch_unwind",
                ] {
                    if !has_non_test_code_compact(&raw, req) {
                        violations.push(format!(
                            "FFI boundary gate: {rel_lib}: missing mandatory guard `{req}`"
                        ));
                    }
                }
            }
            Err(_) => {
                violations.push(format!("FFI boundary gate: missing {rel_lib}"));
            }
        }
    }
    let xtask_main = repo_root.join("xtask/src/main.rs");
    match fs::read_to_string(&xtask_main) {
        Ok(raw) if !has_non_test_code_compact(&raw, "#![forbid(unsafe_code)]") => {
            violations.push(
                "Purity gate: xtask/src/main.rs: missing mandatory `#![forbid(unsafe_code)]`"
                    .to_string(),
            );
        }
        Err(_) => {
            violations.push("Purity gate: missing xtask/src/main.rs".to_string());
        }
        _ => {}
    }
    violations
}

/// Scans non-test source inside any `forbid(unsafe_code)` crate and rejects any `unsafe` keyword
/// or `allow(unsafe_code)` override.
pub fn scan_disallowed_unsafe_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code_only = extract_non_test_code(raw_source);
    let mut violations = Vec::new();
    for (offset, ident) in iter_idents(&code_only) {
        if ident == "unsafe" {
            let lineno = line_number_at(&code_only, offset);
            violations.push(format!(
                "Unsafe prohibition gate: {rel_path}:{lineno}: `unsafe` is forbidden across all \
                 non-FFI workspace crates"
            ));
        }
        if ident == "unsafe_code" {
            let before = code_only[..offset].trim_end();
            let before_paren = before.strip_suffix('(').unwrap_or(before).trim_end();
            if before_paren.ends_with("allow") {
                let lineno = line_number_at(&code_only, offset);
                violations.push(format!(
                    "Unsafe prohibition gate: {rel_path}:{lineno}: `allow(unsafe_code)` is \
                     forbidden across all non-FFI workspace crates"
                ));
            }
        }
    }
    violations
}

fn iter_attributes(code_only: &str) -> Vec<(usize, bool, String)> {
    let bytes = code_only.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if bytes[i] == b'#' {
            let mut j = i + 1;
            let mut is_inner = false;
            if j < n && bytes[j] == b'!' {
                is_inner = true;
                j += 1;
            }
            while j < n && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < n && bytes[j] == b'[' {
                let mut depth = 0usize;
                let mut k = j;
                while k < n {
                    if bytes[k] == b'[' {
                        depth += 1;
                    } else if bytes[k] == b']' {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            k += 1;
                            break;
                        }
                    }
                    k += 1;
                }
                let compact: String = code_only[j..k]
                    .chars()
                    .filter(|c| !c.is_ascii_whitespace())
                    .collect();
                out.push((i, is_inner, compact));
                i = k;
                continue;
            }
        }
        i += 1;
    }
    out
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
/// `cfg_attr(..., allow/expect(clippy::...))` in non-test source across all workspace crates and
/// `eval/candle_eval/`.
pub fn scan_disallowed_clippy_allow_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code_only = extract_non_test_code(raw_source);
    let mut violations = Vec::new();
    for (offset, _, compact) in iter_attributes(&code_only) {
        if attr_allows_clippy(&compact) {
            let lineno = line_number_at(&code_only, offset);
            violations.push(format!(
                "Clippy allow gate: {rel_path}:{lineno}: `allow(clippy::...)` / \
                 `expect(clippy::...)` is forbidden"
            ));
        }
    }
    violations
}

/// Audits production source inside `FFI_BOUNDARY_CRATES` (`crates/ffi`):
/// - Enforces zero floats (`f32`/`f64`), zero `c_void`, zero `#![allow(unsafe_code)]`, and zero
///   `#[allow(clippy::...)]`.
/// - Enforces an immediately preceding `// SAFETY:` comment before every `unsafe { ... }` block
///   (including whitespace and multiline `unsafe\n{` forms).
pub fn scan_ffi_boundary_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let code_only = extract_non_test_code(raw_source);
    let code_no_attrs = strip_attributes_preserve_lines(&code_only);
    violations.extend(scan_float_usage_in_source(&code_no_attrs, rel_path));
    violations.extend(scan_disallowed_clippy_allow_in_source(raw_source, rel_path));

    for (offset, ident) in iter_idents(&code_only) {
        if ident == "c_void" {
            let lineno = line_number_at(&code_only, offset);
            violations.push(format!(
                "FFI boundary gate: {rel_path}:{lineno}: `c_void` is forbidden (use strongly \
                 typed pointers)"
            ));
        }
    }

    for (offset, is_inner, compact) in iter_attributes(&code_only) {
        if is_inner && attr_allows_unsafe_code(&compact) {
            let lineno = line_number_at(&code_only, offset);
            violations.push(format!(
                "FFI boundary gate: {rel_path}:{lineno}: crate-wide `#![allow(unsafe_code)]` / \
                 `#![expect(unsafe_code)]` is forbidden (scope `#[allow(unsafe_code)]` to audited \
                 boundary items)"
            ));
        }
    }

    let prod_text = blank_cfg_test_modules(raw_source);
    let lines: Vec<&str> = prod_text.lines().collect();
    let code_bytes = code_only.as_bytes();
    for (offset, ident) in iter_idents(&code_only) {
        if ident != "unsafe" {
            continue;
        }
        let after_ws = skip_ws(code_bytes, offset + ident.len());
        if code_bytes.get(after_ws) != Some(&b'{') {
            continue;
        }
        let lineno = line_number_at(&code_only, offset);
        let idx = lineno - 1;
        let mut has_safety = false;
        let mut back = idx;
        let mut checked = 0usize;
        while back > 0 && checked < 6 {
            back -= 1;
            let prev = lines.get(back).copied().unwrap_or("").trim();
            if prev.starts_with("//") && prev.contains("SAFETY:") {
                has_safety = true;
                break;
            }
            if prev.is_empty()
                || prev.starts_with("//")
                || prev.starts_with("#[")
                || prev.ends_with("match")
                || prev.ends_with('=')
            {
                checked += 1;
                continue;
            }
            break;
        }
        if !has_safety {
            violations.push(format!(
                "FFI boundary gate: {rel_path}:{lineno}: `unsafe {{ ... }}` block requires \
                 an immediately preceding `// SAFETY:` justification comment"
            ));
        }
    }
    violations
}

/// Confines production calls to `Clearance::mint_verified` strictly to
/// `ALLOWED_CLEARANCE_GRANT_FILES` so downstream modules cannot bypass seam verification.
pub fn scan_disallowed_clearance_grant_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code_only = extract_non_test_code(raw_source);
    let mut violations = Vec::new();
    for (offset, ident) in iter_idents(&code_only) {
        if ident == "mint_verified" {
            let lineno = line_number_at(&code_only, offset);
            violations.push(format!(
                "Clearance confinement gate: {rel_path}:{lineno}: `mint_verified` is confined to \
                 `crates/liminal/src/axiom.rs` and `crates/kernel/src/seam.rs`"
            ));
        }
    }
    violations
}

/// Verifies a pure mathematical LUT file (`crc32_lut.rs`):
/// - Forbids any `fn` declarations in non-test code (zero executable logic leakage)
/// - Enforces zero float types/literals and zero `unsafe`
/// - Requires `///` rationale doc comments on every `const` table item.
pub fn scan_pure_lut_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let mut violations = scan_invariants_ledger_source(raw_source, rel_path);
    violations.extend(scan_disallowed_unsafe_in_source(raw_source, rel_path));

    let code_only = extract_non_test_code(raw_source);
    let code_no_attrs = strip_attributes_preserve_lines(&code_only);
    for (offset, ident) in iter_idents(&code_no_attrs) {
        if ident == "fn" {
            let lineno = line_number_at(&code_no_attrs, offset);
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
    let bytes = code_no_attrs.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        if bytes[i].is_ascii_digit()
            && (i == 0 || !is_ident_cont(bytes[i - 1]))
            && !is_tuple_field_index(bytes, i)
        {
            let (end, is_float, tok) = parse_numeric_token(code_no_attrs, i);
            if is_float {
                let lineno = line_number_at(code_no_attrs, i);
                violations.push(format!(
                    "Zero-float gate: {rel_path}:{lineno}: disallowed float literal `{tok}`"
                ));
            }
            i = end;
            continue;
        }
        i += 1;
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

/// Scans stripped attribute-free production code outside `invariants.rs` for:
/// 1. Numeric `const` definitions (except const generic parameters `<const N: usize>`), and
/// 2. Raw numeric literals `>= 2` (allowing mathematical identity elements `0` and `1`).
pub fn scan_magic_numbers_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code_only = extract_non_test_code(raw_source);
    let code_no_attrs = strip_attributes_preserve_lines(&code_only);
    let mut violations = scan_float_usage_in_source(&code_no_attrs, rel_path);

    let bytes = code_no_attrs.as_bytes();
    let n = bytes.len();

    // 1. Reject numeric `const` item definitions outside `invariants.rs` (skip `<const N: usize>`).
    for (offset, ident) in iter_idents(&code_no_attrs) {
        if ident != "const" {
            continue;
        }
        let before_trimmed = code_no_attrs[..offset].trim_end();
        if before_trimmed.ends_with('<') || before_trimmed.ends_with(',') {
            continue;
        }
        let ws1 = skip_ws(bytes, offset + ident.len());
        let Some((next_word, after_name)) = read_ident(&code_no_attrs, ws1) else {
            continue;
        };
        if matches!(next_word, "fn" | "unsafe" | "_") {
            continue;
        }
        let ws2 = skip_ws(bytes, after_name);
        if ws2 >= n || bytes[ws2] != b':' {
            continue;
        }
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
            let lineno = line_number_at(&code_no_attrs, offset);
            violations.push(format!(
                "Invariants ledger gate (numeric const outside invariants.rs): \
                 {rel_path}:{lineno}: `const {next_word}: {}`",
                type_slice.trim()
            ));
        }
    }

    // 2. Reject any raw integer literal >= 2 outside `invariants.rs` (0 and 1 are allowed).
    let mut i = 0;
    while i < n {
        if bytes[i].is_ascii_digit()
            && (i == 0 || !is_ident_cont(bytes[i - 1]))
            && !is_tuple_field_index(bytes, i)
        {
            let (end, is_float, tok) = parse_numeric_token(&code_no_attrs, i);
            if !is_float {
                let allowed_identity = matches!(eval_integer_literal(tok), Some(0 | 1));
                if !allowed_identity {
                    let lineno = line_number_at(&code_no_attrs, i);
                    violations.push(format!(
                        "Magic-number gate: {rel_path}:{lineno}: raw numeric literal `{tok}` \
                         outside invariants.rs (define a documented invariant instead)"
                    ));
                }
            }
            i = end;
            continue;
        }
        i += 1;
    }

    violations
}

/// Verifies every `const` item in `invariants.rs` (or a pure LUT file) carries an immediately
/// preceding `///` rationale doc comment and zero float tokens (immune to `/* */` comment spoofing).
pub fn scan_invariants_ledger_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code_only = extract_non_test_code(raw_source);
    let code_no_attrs = strip_attributes_preserve_lines(&code_only);
    let mut violations = scan_float_usage_in_source(&code_no_attrs, rel_path);

    let all_lines: Vec<&str> = raw_source.lines().collect();
    let bytes = code_no_attrs.as_bytes();
    let n = bytes.len();

    for (offset, ident) in iter_idents(&code_no_attrs) {
        if ident != "const" {
            continue;
        }
        let before_trimmed = code_no_attrs[..offset].trim_end();
        if before_trimmed.ends_with('<') || before_trimmed.ends_with(',') {
            continue;
        }
        let ws1 = skip_ws(bytes, offset + ident.len());
        let Some((name, after_name)) = read_ident(&code_no_attrs, ws1) else {
            continue;
        };
        if matches!(name, "fn" | "unsafe" | "_") {
            continue;
        }
        let ws2 = skip_ws(bytes, after_name);
        if ws2 >= n || bytes[ws2] != b':' {
            continue;
        }

        let lineno = line_number_at(&code_no_attrs, offset);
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

/// Rejects any `crate::host` import or reference inside `adapters/llm/src/` core modules so
/// `--no-default-features` math/prebake stays strictly isolated from host/store substrate.
pub fn scan_llm_host_isolation_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code_only = extract_non_test_code(raw_source);
    let mut violations = Vec::new();
    for (idx, line) in code_only.lines().enumerate() {
        if line.contains("crate::host") {
            violations.push(format!(
                "Adapter isolation gate: {rel_path}:{}: `crate::host` is forbidden inside `llm/`",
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

/// Scans non-test source in `ADAPTER_CRATES` for global banned terms (while allowing legitimate
/// LLM domain terminology inside `adapters/llm/src/`).
pub fn scan_adapter_vocabulary_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let prod_text = blank_cfg_test_modules(raw_source);
    let mut violations = Vec::new();

    for (idx, line) in prod_text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let lineno = idx + 1;
        let lower = line.to_ascii_lowercase();
        for &compound in &["meta-os", "meta_os", "self_ref"] {
            if lower.contains(compound) {
                violations.push(format!(
                    "Vocabulary gate: {rel_path}:{lineno}: disallowed term `{compound}`"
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
                let lower_word = word.to_ascii_lowercase();
                let sub_words = split_ident_tokens(word);
                for sub in &sub_words {
                    if GLOBAL_BANNED_WORDS.contains(&sub.as_str()) {
                        violations.push(format!(
                            "Vocabulary gate: {rel_path}:{lineno}: disallowed word `{sub}` in \
                             `{word}`"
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

/// Scans non-test source (including doc and line comments) in pure core crates for forbidden
/// global vocabulary and domain-leaking LLM terminology.
pub fn scan_pure_vocabulary_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let prod_text = blank_cfg_test_modules(raw_source);
    let mut violations = Vec::new();

    for (idx, line) in prod_text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let lineno = idx + 1;
        let lower = line.to_ascii_lowercase();
        for &compound in BANNED_COMPOUND_SUBSTRINGS {
            if lower.contains(compound) {
                violations.push(format!(
                    "Vocabulary gate: {rel_path}:{lineno}: disallowed term `{compound}`"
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
                let lower_word = word.to_ascii_lowercase();
                let sub_words = split_ident_tokens(word);
                for sub in &sub_words {
                    if GLOBAL_BANNED_WORDS.contains(&sub.as_str()) {
                        violations.push(format!(
                            "Vocabulary gate: {rel_path}:{lineno}: disallowed word `{sub}` in `{word}`"
                        ));
                    } else if LLM_BANNED_WORDS.contains(&sub.as_str()) {
                        violations.push(format!(
                            "Domain-agnostic gate: {rel_path}:{lineno}: disallowed LLM word `{sub}` \
                             in `{word}`"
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

/// Enforces LF, two-line SPDX header, `<= 120` columns, zero raw CJK, `< 2,000` prod LOC,
/// single-ledger `invariants.rs` magic-number prohibition, pure LUT isolation, `unsafe` leaf
/// isolation, and domain-agnostic vocabulary across active workspace crates.
pub fn check_active_sources(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();

    for &crate_dir in ACTIVE_CRATES {
        let is_pure = PURE_NO_STD_CRATES.contains(&crate_dir);
        let is_spec = SPEC_CRATES.contains(&crate_dir);
        let is_host = HOST_CRATES.contains(&crate_dir);
        let is_store = STORE_CRATES.contains(&crate_dir);
        let is_adapter = ADAPTER_CRATES.contains(&crate_dir);
        let is_cli = CLI_CRATES.contains(&crate_dir);
        let is_ffi = FFI_BOUNDARY_CRATES.contains(&crate_dir);
        let crate_root = repo_root.join(crate_dir);
        if !crate_root.is_dir() {
            violations.push(format!("Active crate gate: missing directory {crate_dir}"));
            continue;
        }

        for rs_file in walk_rs_files(&crate_root) {
            let rel = rel_posix(repo_root, &rs_file);
            let raw = fs::read_to_string(&rs_file).expect("read active workspace rs file");

            if raw.contains('\r') {
                violations.push(format!("Hygiene gate (LF): {rel}: contains CR (`\\r`)"));
            }

            let lines: Vec<&str> = raw.lines().collect();
            let expected_l1 = format!("// name: {rel}");
            let expected_l2 = "// SPDX-License-Identifier: MIT OR Apache-2.0";
            if lines.first().copied() != Some(expected_l1.as_str()) {
                violations.push(format!(
                    "Hygiene gate (header): {rel}:1: expected `{expected_l1}`"
                ));
            }
            if lines.get(1).copied() != Some(expected_l2) {
                violations.push(format!(
                    "Hygiene gate (SPDX): {rel}:2: expected `{expected_l2}`"
                ));
            }

            violations.extend(scan_raw_cjk_in_source(&raw, &rel));

            for (idx, line) in lines.iter().enumerate() {
                let col_len = line.chars().count();
                if col_len > MAX_LINE_COLS {
                    violations.push(format!(
                        "Hygiene gate (width > {MAX_LINE_COLS}): {rel}:{}: {col_len} chars",
                        idx + 1
                    ));
                }
            }

            if is_test_path(repo_root, &rs_file) {
                continue;
            }

            let prod_loc = strip_cfg_test_tail(&lines).len();
            if prod_loc >= MAX_PROD_LOC_PER_FILE {
                violations.push(format!(
                    "Prod LOC ceiling (>= {MAX_PROD_LOC_PER_FILE}): {rel}: {prod_loc} prod LOC"
                ));
            }

            if !is_ffi {
                violations.extend(scan_disallowed_clippy_allow_in_source(&raw, &rel));
            }

            if is_pure {
                let canonical_invariants = format!("{crate_dir}/src/invariants.rs");
                if rel == canonical_invariants {
                    violations.extend(scan_invariants_ledger_source(&raw, &rel));
                } else if ALLOWED_PURE_LUT_FILES.contains(&rel.as_str()) {
                    violations.extend(scan_pure_lut_source(&raw, &rel));
                } else {
                    violations.extend(scan_magic_numbers_in_source(&raw, &rel));
                }
                violations.extend(scan_disallowed_unsafe_in_source(&raw, &rel));
                if !ALLOWED_CLEARANCE_GRANT_FILES.contains(&rel.as_str()) {
                    violations.extend(scan_disallowed_clearance_grant_in_source(&raw, &rel));
                }
                violations.extend(scan_pure_vocabulary_in_source(&raw, &rel));
            } else if is_spec {
                let code_only = extract_non_test_code(&raw);
                let code_no_attrs = strip_attributes_preserve_lines(&code_only);
                violations.extend(scan_float_usage_in_source(&code_no_attrs, &rel));
                violations.extend(scan_disallowed_unsafe_in_source(&raw, &rel));
                violations.extend(scan_disallowed_clearance_grant_in_source(&raw, &rel));
                violations.extend(scan_pure_vocabulary_in_source(&raw, &rel));
            } else if is_host || is_store || is_cli {
                violations.extend(scan_disallowed_unsafe_in_source(&raw, &rel));
                violations.extend(scan_disallowed_clearance_grant_in_source(&raw, &rel));
                violations.extend(scan_pure_vocabulary_in_source(&raw, &rel));
            } else if is_ffi {
                violations.extend(scan_ffi_boundary_source(&raw, &rel));
                violations.extend(scan_disallowed_clearance_grant_in_source(&raw, &rel));
                violations.extend(scan_pure_vocabulary_in_source(&raw, &rel));
            } else if is_adapter {
                violations.extend(scan_disallowed_unsafe_in_source(&raw, &rel));
                violations.extend(scan_disallowed_clearance_grant_in_source(&raw, &rel));
                violations.extend(scan_adapter_vocabulary_in_source(&raw, &rel));
                let is_runtime_bridge = rel == "adapters/llm/src/lib.rs"
                    || rel.starts_with("adapters/llm/src/runtime_bridge/");
                if !is_runtime_bridge {
                    violations.extend(scan_llm_host_isolation_in_source(&raw, &rel));
                }
            }
        }
    }

    // Enforce zero `#[allow(clippy::...)]` in isolated `eval/candle_eval/src/` without applying
    // core-only zero-float, vocabulary, or DAG gates.
    let eval_src_dir = repo_root.join("eval/candle_eval/src");
    if eval_src_dir.is_dir() {
        for rs_file in walk_rs_files(&eval_src_dir) {
            if is_test_path(repo_root, &rs_file) {
                continue;
            }
            let rel = rel_posix(repo_root, &rs_file);
            let raw = fs::read_to_string(&rs_file).expect("read eval/candle_eval rs file");
            violations.extend(scan_disallowed_clippy_allow_in_source(&raw, &rel));
        }
    }

    violations
}
