// name: xtask/src/v07_gates.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Level-0/Level-1 clean-slate `v0.7` architecture, dependency, purity, vocabulary, single-ledger
//! `invariants.rs` magic-number prohibition, and file-hygiene gates scoped strictly to active
//! `v0.7` workspace crates.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::scanner::{
    blank_cfg_test_modules, extract_non_test_code, is_ident_cont, is_test_path, iter_idents,
    line_number_at, read_ident, rel_posix, skip_ws, split_ident_tokens,
    strip_attributes_preserve_lines, strip_cfg_test_tail, walk_rs_files,
};

/// Active `v0.7` workspace crate directories subject to `xtask --check`.
pub const ACTIVE_V07_CRATES: &[&str] = &["src/liminal", "src/kernel", "xtask"];

/// Pure `#![no_std]` / `#![forbid(unsafe_code)]` / zero-float / single-ledger crates.
pub const PURE_NO_STD_CRATES: &[&str] = &["src/liminal", "src/kernel"];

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

const BANNED_COMPOUND_SUBSTRINGS: &[&str] = &["kv_cache", "meta-os", "meta_os"];

/// Parses `[dependencies]` keys from a `Cargo.toml` file.
fn parse_manifest_deps(manifest_text: &str) -> Vec<(usize, String, String)> {
    let mut deps = Vec::new();
    let mut section = String::new();
    for (idx, raw_line) in manifest_text.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        let in_deps = matches!(
            section.as_str(),
            "dependencies" | "dev-dependencies" | "build-dependencies"
        ) || section.ends_with(".dependencies")
            || section.ends_with(".dev-dependencies")
            || section.ends_with(".build-dependencies");
        if in_deps && let Some((key, val)) = line.split_once('=') {
            deps.push((idx + 1, key.trim().to_string(), val.trim().to_string()));
        }
    }
    deps
}

/// Verifies `Cargo.lock` contains only active `v0.7` workspace crates and zero external packages.
pub fn check_lockfile_zero_external_deps(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    let lock_path = repo_root.join("Cargo.lock");
    let Ok(text) = fs::read_to_string(&lock_path) else {
        violations.push("Lockfile gate: missing Cargo.lock".to_string());
        return violations;
    };
    let allowed: BTreeSet<&str> = ["liminika-liminal", "liminika-kernel", "xtask"]
        .into_iter()
        .collect();
    let mut current_pkg = String::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("name = \"")
            && let Some(name) = rest.strip_suffix('"')
        {
            current_pkg = name.to_string();
            if !allowed.contains(name) {
                violations.push(format!(
                    "Lockfile zero-external-dep gate: Cargo.lock:{}: unexpected package `{name}`",
                    idx + 1
                ));
            }
        }
        if line.starts_with("source = ") {
            violations.push(format!(
                "Lockfile zero-external-dep gate: Cargo.lock:{}: external registry/git source for `{current_pkg}`",
                idx + 1
            ));
        }
    }
    violations
}

/// Enforces unidirectional dependency edges across active `v0.7` manifests:
/// - `src/liminal`: 0 dependencies
/// - `src/kernel`: `liminika-liminal` only
/// - `xtask`: 0 dependencies
pub fn check_v07_dependency_dag(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    let rules: &[(&str, &[&str])] = &[
        ("src/liminal/Cargo.toml", &[]),
        ("src/kernel/Cargo.toml", &["liminika-liminal"]),
        ("xtask/Cargo.toml", &[]),
    ];

    for &(rel_manifest, allowed_deps) in rules {
        let full = repo_root.join(rel_manifest);
        let Ok(text) = fs::read_to_string(&full) else {
            violations.push(format!("DAG gate: missing manifest {rel_manifest}"));
            continue;
        };
        let deps = parse_manifest_deps(&text);
        let mut seen = BTreeSet::new();
        for (lineno, dep_name, _) in deps {
            if !allowed_deps.contains(&dep_name.as_str()) {
                violations.push(format!(
                    "DAG gate ({rel_manifest}:{lineno}): disallowed dependency `{dep_name}`"
                ));
            }
            seen.insert(dep_name);
        }
        for &req in allowed_deps {
            if !seen.contains(req) {
                violations.push(format!(
                    "DAG gate ({rel_manifest}): missing required dependency `{req}`"
                ));
            }
        }
    }

    // Source-level crate-reference isolation on pure crates.
    let liminal_forbidden: &[&str] = &[
        "liminika_kernel",
        "liminika_core",
        "liminika_adapter",
        "liminika_dsl",
        "liminika_cli",
        "std",
        "alloc",
    ];
    let kernel_forbidden: &[&str] = &[
        "liminika_core",
        "liminika_adapter",
        "liminika_dsl",
        "liminika_cli",
        "std",
        "alloc",
    ];

    for (crate_dir, forbidden) in [
        ("src/liminal", liminal_forbidden),
        ("src/kernel", kernel_forbidden),
    ] {
        let src_dir = repo_root.join(crate_dir).join("src");
        if !src_dir.is_dir() {
            continue;
        }
        for rs_file in walk_rs_files(&src_dir) {
            if is_test_path(&rs_file) {
                continue;
            }
            let rel = rel_posix(repo_root, &rs_file);
            let raw = fs::read_to_string(&rs_file).expect("read pure crate file");
            let code = extract_non_test_code(&raw);
            let bytes = code.as_bytes();
            for (offset, ident) in iter_idents(&code) {
                if !forbidden.contains(&ident) {
                    continue;
                }
                // Ignore `std`/`alloc` unless used as a path root (`std::`, `use std`, `extern crate std`).
                if matches!(ident, "std" | "alloc") {
                    let after = offset + ident.len();
                    let is_path_root = code[after..].starts_with("::");
                    let before = code[..offset].trim_end();
                    let is_extern_or_use = before.ends_with("use") || before.ends_with("crate");
                    let prev_colon = offset >= 2 && &bytes[offset - 2..offset] == b"::";
                    if prev_colon || !(is_path_root || is_extern_or_use) {
                        continue;
                    }
                }
                let lineno = line_number_at(&code, offset);
                violations.push(format!(
                    "Purity/DAG gate: {rel}:{lineno}: disallowed reference `{ident}`"
                ));
            }
        }
    }

    violations
}

/// Checks `#![no_std]`, `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`, zero `unsafe`,
/// zero floats, and single `invariants.rs` ledger presence on `src/liminal` and `src/kernel`.
pub fn check_pure_crate_attributes_and_ledgers(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    for &crate_dir in PURE_NO_STD_CRATES {
        let lib_rs = repo_root.join(crate_dir).join("src/lib.rs");
        let rel_lib = rel_posix(repo_root, &lib_rs);
        match fs::read_to_string(&lib_rs) {
            Ok(raw) => {
                for req in [
                    "#![no_std]",
                    "#![forbid(unsafe_code)]",
                    "#![deny(missing_docs)]",
                ] {
                    if !raw.contains(req) {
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
                "Invariants ledger gate: retired `{crate_dir}/src/constants.rs` must be merged into `invariants.rs`"
            ));
        }
    }
    violations
}

/// Scans stripped Rust code for float types (`f32`/`f64`) or float literals (`1.0`, `1e3`, etc.).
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
        if bytes[i].is_ascii_digit() && (i == 0 || !is_ident_cont(bytes[i - 1])) {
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

/// Parses a Rust numeric literal starting at `start`, returning `(end_offset, is_float, raw_slice)`.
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
        // Optional integer suffix (e.g., u32, usize).
        while i < n && is_ident_cont(bytes[i]) {
            i += 1;
        }
        return (i, false, &text[start..i]);
    }

    while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
        i += 1;
    }

    // Float fraction: `.` followed by an ASCII digit (never `..` range or `.method()`).
    if i + 1 < n && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
        is_float = true;
        i += 1;
        while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
    }

    // Decimal exponent: `e`/`E` followed by optional `+/-` and digit.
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

    // Optional type suffix (`u8`, `usize`, `f32`, `f64`, ...).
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

/// Evaluates an integer literal slice (with optional radix prefix, `_` separators, and integer type
/// suffix) into its unsigned magnitude, returning `None` if malformed or overflowing `u128`.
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
/// 1. Numeric `const` definitions (`const FOO: u8 = ...`, `const TAB: [u16; ...] = ...`), and
/// 2. Raw numeric literals `>= 2` (allowing mathematical identity elements `0` and `1` with any
///    integer suffix or radix).
pub fn scan_magic_numbers_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code_only = extract_non_test_code(raw_source);
    let code_no_attrs = strip_attributes_preserve_lines(&code_only);
    let mut violations = scan_float_usage_in_source(&code_no_attrs, rel_path);

    let bytes = code_no_attrs.as_bytes();
    let n = bytes.len();

    // 1. Reject numeric `const` declarations outside `invariants.rs`.
    for (offset, ident) in iter_idents(&code_no_attrs) {
        if ident != "const" {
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
        // Inspect the type expression between `:` and `=` or `;`.
        let type_start = skip_ws(bytes, ws2 + 1);
        let mut type_end = type_start;
        while type_end < n && !matches!(bytes[type_end], b'=' | b';') {
            type_end += 1;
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
        if bytes[i].is_ascii_digit() && (i == 0 || !is_ident_cont(bytes[i - 1])) {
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

/// Verifies every `const` item in `invariants.rs` (excluding `const _:` and `const fn`) carries an
/// immediately preceding `///` rationale doc comment and zero float tokens.
pub fn scan_invariants_ledger_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code_only = extract_non_test_code(raw_source);
    let code_no_attrs = strip_attributes_preserve_lines(&code_only);
    let mut violations = scan_float_usage_in_source(&code_no_attrs, rel_path);

    let all_lines: Vec<&str> = raw_source.lines().collect();
    let prod_lines = strip_cfg_test_tail(&all_lines);

    for (pos, &(lineno, raw_line)) in prod_lines.iter().enumerate() {
        let trimmed = raw_line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        let rest = if let Some(after_pub) = trimmed.strip_prefix("pub") {
            let after_ws = after_pub.trim_start();
            if let Some(after_lp) = after_ws.strip_prefix('(') {
                if let Some(rp) = after_lp.find(')') {
                    after_lp[rp + 1..].trim_start()
                } else {
                    trimmed
                }
            } else if after_pub.len() != after_ws.len() {
                after_ws
            } else {
                trimmed
            }
        } else {
            trimmed
        };

        let Some(after_const) = rest.strip_prefix("const") else {
            continue;
        };
        if after_const
            .as_bytes()
            .first()
            .is_none_or(|b| !b.is_ascii_whitespace())
        {
            continue;
        }
        let after_ws = after_const.trim_start();
        let Some((name, _)) = read_ident(after_ws, 0) else {
            continue;
        };
        if matches!(name, "fn" | "unsafe" | "_") {
            continue;
        }

        // Walk backwards across optional attributes (`#[...]`) to find a `///` rationale doc line.
        let mut has_doc = false;
        let mut back = pos;
        while back > 0 {
            back -= 1;
            let prev = prod_lines[back].1.trim();
            if prev.starts_with("#[") {
                continue;
            }
            if prev.starts_with("///") && prev.trim_start_matches('/').trim().len() >= 4 {
                has_doc = true;
            }
            break;
        }
        if !has_doc {
            violations.push(format!(
                "Invariants ledger gate: {rel_path}:{lineno}: `const {name}` lacks a `///` rationale doc comment"
            ));
        }
    }

    violations
}

/// Scans non-test source (including doc and line comments) in `src/liminal` and `src/kernel` for
/// forbidden global vocabulary and domain-leaking LLM terminology.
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

        // Tokenize all ASCII identifier/word segments in code AND comments.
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
                            "Domain-agnostic gate: {rel_path}:{lineno}: disallowed LLM word `{sub}` in `{word}`"
                        ));
                    } else if matches!(sub.as_str(), "field" | "fields")
                        && !lower_word.contains("bitfield")
                        && !lower.contains("phase field")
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
/// single-ledger `invariants.rs` magic-number prohibition, and domain-agnostic vocabulary across
/// active `v0.7` crates.
pub fn check_active_v07_sources(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();

    for &crate_dir in ACTIVE_V07_CRATES {
        let is_pure = PURE_NO_STD_CRATES.contains(&crate_dir);
        let crate_root = repo_root.join(crate_dir);
        if !crate_root.is_dir() {
            violations.push(format!("Active crate gate: missing directory {crate_dir}"));
            continue;
        }

        for rs_file in walk_rs_files(&crate_root) {
            let rel = rel_posix(repo_root, &rs_file);
            let raw = fs::read_to_string(&rs_file).expect("read active v0.7 rs file");

            // 1. Pure LF check.
            if raw.contains('\r') {
                violations.push(format!("Hygiene gate (LF): {rel}: contains CR (`\\r`)"));
            }

            // 2. Mandatory two-line file + SPDX header check.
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

            // 3. Raw CJK check across all lines (including tests).
            violations.extend(scan_raw_cjk_in_source(&raw, &rel));

            // 4. Max line length (`<= 120` chars) across all lines.
            for (idx, line) in lines.iter().enumerate() {
                let col_len = line.chars().count();
                if col_len > MAX_LINE_COLS {
                    violations.push(format!(
                        "Hygiene gate (width > {MAX_LINE_COLS}): {rel}:{}: {col_len} chars",
                        idx + 1
                    ));
                }
            }

            if is_test_path(&rs_file) {
                continue;
            }

            // 5. Production LOC cap.
            let prod_loc = strip_cfg_test_tail(&lines).len();
            if prod_loc >= MAX_PROD_LOC_PER_FILE {
                violations.push(format!(
                    "Prod LOC ceiling (>= {MAX_PROD_LOC_PER_FILE}): {rel}: {prod_loc} prod LOC"
                ));
            }

            // 6. Pure `#![no_std]` crate gates (invariants ledger, magic-number ban, vocabulary).
            if is_pure {
                let file_name = rs_file.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if file_name == "invariants.rs" {
                    violations.extend(scan_invariants_ledger_source(&raw, &rel));
                } else {
                    violations.extend(scan_magic_numbers_in_source(&raw, &rel));
                }
                violations.extend(scan_pure_vocabulary_in_source(&raw, &rel));
            }
        }
    }

    violations
}

/// Runs the full `v0.7` verification suite across active crates (`src/liminal`, `src/kernel`,
/// `xtask`).
pub fn run_v07_checks(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    violations.extend(check_lockfile_zero_external_deps(repo_root));
    violations.extend(check_v07_dependency_dag(repo_root));
    violations.extend(check_pure_crate_attributes_and_ledgers(repo_root));
    violations.extend(check_active_v07_sources(repo_root));
    violations
}

/// Formats production LOC hotspot table across active `v0.7` crates.
pub fn format_v07_hotspots(repo_root: &Path) -> String {
    let mut rows: Vec<(usize, String)> = Vec::new();
    for &crate_dir in ACTIVE_V07_CRATES {
        let src_dir = repo_root.join(crate_dir).join("src");
        if !src_dir.is_dir() {
            continue;
        }
        for rs_file in walk_rs_files(&src_dir) {
            if is_test_path(&rs_file) {
                continue;
            }
            let rel = rel_posix(repo_root, &rs_file);
            let raw = fs::read_to_string(&rs_file).expect("read rs file for hotspots");
            let lines: Vec<&str> = raw.lines().collect();
            let prod_loc = strip_cfg_test_tail(&lines).len();
            rows.push((prod_loc, rel));
        }
    }
    rows.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut out = String::from("Active v0.7 production LOC report:\n");
    let mut total = 0usize;
    for (loc, rel) in &rows {
        total += *loc;
        out.push_str(&format!("  {loc:5}  {rel}\n"));
    }
    out.push_str(&format!("  {total:5}  TOTAL\n"));
    out
}

/// Renders a Mermaid flowchart TD of active `v0.7` workspace crates.
pub fn render_v07_mermaid_workspace() -> String {
    String::from(
        "flowchart TD\n\
         \x20\x20Lv0[\"Lv.0 liminika-liminal<br/>(#![no_std], 0 deps, 0 float)\"]\n\
         \x20\x20Lv1[\"Lv.1 liminika-kernel<br/>(#![no_std], single-path, 0 float)\"]\n\
         \x20\x20Xtask[\"xtask<br/>(0 deps, v0.7 gates)\"]\n\
         \x20\x20Lv1 --> Lv0\n",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magic_number_gate_rejects_raw_literals_numeric_consts_and_floats() {
        let bad_cases = [
            ("let x = 2u8;", "2u8"),
            ("let y = val >> 2;", "2"),
            ("struct S { buf: [u8; 16] }", "16"),
            ("let mask = 0xFFu8;", "0xFFu8"),
            ("let bits = 0b10;", "0b10"),
            ("const HIDDEN_KNOB: u8 = 1;", "HIDDEN_KNOB"),
            ("pub const FLOOR: usize = 0;", "FLOOR"),
            ("const LUT: [u16; 4] = [0, 1, 1, 1];", "LUT"),
            ("fn bad(x: f32) -> f64 { 0.5 }", "f32"),
            ("let ratio = 1.5;", "1.5"),
        ];
        for (src, needle) in bad_cases {
            let hits = scan_magic_numbers_in_source(src, "src/kernel/src/demo.rs");
            assert!(
                !hits.is_empty() && hits.iter().any(|h| h.contains(needle)),
                "expected violation containing `{needle}` for `{src}`, got: {hits:?}"
            );
        }
    }

    #[test]
    fn magic_number_gate_allows_whitelisted_identities_attrs_tests_and_comments() {
        let clean = r#"
// Comment with numbers: 16 bytes, 128 Q0.7, 0xFF, 3.14159
/* Nested /* block comment 42 and 999 */ */
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct CleanPod {
    pub raw_u8: u8,
    pub raw_u16: u16,
    pub raw_u32: u32,
    pub q7_val: u8,
}

impl CleanPod {
    pub const ZERO: Self = Self {
        raw_u8: 0u8,
        raw_u16: 0x0,
        raw_u32: 0b0,
        q7_val: 0_u8,
    };

    pub const fn step(self, x: usize) -> usize {
        let _msg = "literal 42 and 0xFF inside string";
        let _b = self.raw_u8 & 1u8;
        let _c = (x >> 0) + 1usize + 0x1 + 0b1;
        _c
    }
}

const _: () = {
    assert!(core::mem::size_of::<CleanPod>() == CLEAN_POD_BYTES);
};

#[cfg(test)]
mod tests {
    const TEST_MAGIC: u8 = 42;
    #[test]
    fn ok() {
        let arr = [0u8; 16];
        let f: f32 = 1.25;
        assert_eq!(arr.len(), 16);
        assert!(f > 0.0 && TEST_MAGIC == 42);
    }
}
"#;
        let hits = scan_magic_numbers_in_source(clean, "src/kernel/src/clean.rs");
        assert!(hits.is_empty(), "unexpected false positives: {hits:?}");
    }

    #[test]
    fn invariants_ledger_requires_doc_comments_and_forbids_floats() {
        let missing_doc = "pub const MAX_PORTS: usize = 16;\n";
        let hits = scan_invariants_ledger_source(missing_doc, "src/liminal/src/invariants.rs");
        assert_eq!(hits.len(), 1);
        assert!(hits[0].contains("MAX_PORTS"));

        let float_in_ledger = "/// Bad float.\npub const EPS: f32 = 0.05;\n";
        let fhits = scan_invariants_ledger_source(float_in_ledger, "src/liminal/src/invariants.rs");
        assert!(fhits.iter().any(|h| h.contains("f32")));
        assert!(fhits.iter().any(|h| h.contains("0.05")));

        let valid_ledger = concat!(
            "/// Maximum port slots matching `u16` bitmask width.\n",
            "pub const MAX_PORTS: usize = 16;\n",
            "/// Internal bit shift.\n",
            "#[allow(dead_code)]\n",
            "pub(crate) const SHIFT_BITS: u8 = 4;\n",
            "const _: () = { assert!(MAX_PORTS == 16); };\n",
        );
        let ok = scan_invariants_ledger_source(valid_ledger, "src/liminal/src/invariants.rs");
        assert!(ok.is_empty(), "unexpected ledger violations: {ok:?}");
    }

    #[test]
    fn vocabulary_gate_blocks_llm_and_forbidden_terms_in_code_and_comments() {
        let bad = concat!(
            "// Computes next token probability for persona prompt.\n",
            "pub struct ActionToken;\n",
            "pub fn apply_rope(logits: &[u8]) {}\n",
            "// Avoid gold pheromone hallucination in Meta-OS kv_cache.\n",
        );
        let hits = scan_pure_vocabulary_in_source(bad, "src/kernel/src/bad.rs");
        for expected in [
            "token",
            "persona",
            "prompt",
            "rope",
            "logits",
            "gold",
            "pheromone",
            "hallucination",
            "meta-os",
            "kv_cache",
        ] {
            assert!(
                hits.iter().any(|h| h.contains(expected)),
                "expected `{expected}` violation, got: {hits:?}"
            );
        }

        let clean = concat!(
            "// Pure domain-agnostic boundary witness and contact signature.\n",
            "pub struct ActionPermit;\n",
            "pub fn resolve_contacts(sig: u32) -> u32 { sig }\n",
        );
        assert!(scan_pure_vocabulary_in_source(clean, "src/kernel/src/ok.rs").is_empty());
    }

    #[test]
    fn raw_cjk_gate_rejects_cjk_and_allows_ascii_and_math() {
        assert_eq!(scan_raw_cjk_in_source("// \u{3042}\n", "a.rs").len(), 1);
        assert_eq!(
            scan_raw_cjk_in_source("let s = \"\u{6771}\";\n", "b.rs").len(),
            1
        );
        assert!(
            scan_raw_cjk_in_source("// math: \u{2014} \u{00D7} \u{2264}\n", "ok.rs").is_empty()
        );
    }
}
