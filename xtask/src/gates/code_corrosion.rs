// name: xtask/src/gates/code_corrosion.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Long-term code corrosion prevention and offline `INV-03` frozen archive SHA-256 integrity gates
//! driven strictly by [`crate::envelope`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::envelope::{
    ADAPTER_FORBIDDEN_MODEL_TOKENS, ALLOWED_FFI_UNSAFE_FILES, CANONICAL_SPDX_TOKEN, CrateSpec,
    FROZEN_ARCHIVE_PATHS, FROZEN_ARCHIVE_SHA256_MANIFEST, ISOLATED_HYGIENE_DIRS, LIB_STDOUT_MACROS,
    MAX_LINE_COLS, MAX_PROD_LOC_PER_FILE, NONDETERMINISTIC_API_IDENTS, PROD_PANIC_MACROS,
    PROD_PANIC_METHODS, WORKSPACE_CRATES, WorkspaceTier,
};
use crate::gates::purity::scan_raw_cjk_in_source;
use crate::gates::unsafe_constitution::scan_disallowed_allow_or_expect;
#[cfg(test)]
use crate::scanner::extract_non_test_code;
use crate::scanner::{
    RepoTree, RustIr, collect_all_files, contains_ascii_word_or_token, is_test_path,
    iter_all_attributes, iter_idents, line_number_at, read_ident, rel_posix, sha256_hex, skip_ws,
    strip_cfg_test_tail, walk_rs_files,
};

/// Offline `INV-03` check verifying every file under [`FROZEN_ARCHIVE_PATHS`] matches
/// [`FROZEN_ARCHIVE_SHA256_MANIFEST`] exactly (catches modifications, deletions, or rogue files).
pub fn check_frozen_archive_integrity(repo_root: &Path) -> Vec<String> {
    let mut expected: BTreeMap<&str, &str> = BTreeMap::new();
    for &(rel, digest) in FROZEN_ARCHIVE_SHA256_MANIFEST {
        expected.insert(rel, digest);
    }

    let mut actual_files = Vec::new();
    for &frozen in FROZEN_ARCHIVE_PATHS {
        let target = repo_root.join(frozen.trim_end_matches('/'));
        if target.is_dir() {
            collect_all_files(&target, &mut actual_files);
        } else if target.is_file() {
            actual_files.push(target);
        }
    }
    actual_files.sort_by_key(|p| rel_posix(repo_root, p));

    let mut violations = Vec::new();
    let mut seen = BTreeSet::new();
    for path in actual_files {
        let rel = rel_posix(repo_root, &path);
        seen.insert(rel.clone());
        let Some(&want_hex) = expected.get(rel.as_str()) else {
            violations.push(format!(
                "Frozen archive gate (INV-03): unexpected file `{rel}` inside frozen archive path"
            ));
            continue;
        };
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                violations.push(format!(
                    "Frozen archive gate (INV-03): failed to read `{rel}`: {e}"
                ));
                continue;
            }
        };
        let got_hex = sha256_hex(&bytes);
        if got_hex != want_hex {
            violations.push(format!(
                "Frozen archive gate (INV-03): SHA-256 mismatch for `{rel}` \
                 (expected {want_hex}, got {got_hex})"
            ));
        }
    }

    for &rel in expected.keys() {
        if !seen.contains(rel) {
            violations.push(format!(
                "Frozen archive gate (INV-03): missing frozen archive file `{rel}`"
            ));
        }
    }
    violations
}

fn scan_nondeterministic_hash_collections_code(code: &str, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for (offset, ident) in iter_idents(code) {
        if matches!(ident, "HashMap" | "HashSet") {
            let lineno = line_number_at(code, offset);
            violations.push(format!(
                "Determinism gate: {rel_path}:{lineno}: non-deterministic `{ident}` is forbidden \
                 in Rank 0/1 System production code (use `BTreeMap`/`BTreeSet`)"
            ));
        }
    }
    violations
}

/// Scans production source for non-deterministic stdlib APIs (`HashMap`, `HashSet`, `SystemTime`,
/// `Instant`, `std::env`).
#[cfg(test)]
pub fn scan_nondeterministic_apis(raw_source: &str, rel_path: &str) -> Vec<String> {
    let ir = RustIr::parse(raw_source);
    let code = ir.render_code_preserve_lines(raw_source, false, false, true);
    scan_nondeterministic_apis_code(raw_source, &ir, &code, rel_path)
}

fn scan_nondeterministic_apis_code(
    raw_source: &str,
    ir: &RustIr,
    code: &str,
    rel_path: &str,
) -> Vec<String> {
    let mut violations = Vec::new();
    let bytes = code.as_bytes();
    for (offset, ident) in iter_idents(code) {
        if NONDETERMINISTIC_API_IDENTS.contains(&ident) {
            let lineno = line_number_at(code, offset);
            violations.push(format!(
                "Determinism gate: {rel_path}:{lineno}: non-deterministic API `{ident}` is \
                 forbidden in pure core/projection production code"
            ));
        } else if ident == "std" {
            let mut pos = skip_ws(bytes, offset + ident.len());
            if pos + 1 < bytes.len() && bytes[pos] == b':' && bytes[pos + 1] == b':' {
                pos = skip_ws(bytes, pos + 2);
                if let Some((next, _)) = read_ident(code, pos)
                    && next == "env"
                {
                    let lineno = line_number_at(code, offset);
                    violations.push(format!(
                        "Determinism gate: {rel_path}:{lineno}: `std::env` is forbidden in pure \
                         core/projection production code"
                    ));
                }
            }
        }
    }
    for entry in ir.extract_prod_use_paths(raw_source) {
        if entry.segments.first().map(String::as_str) == Some("std")
            && entry.segments.get(1).map(String::as_str) == Some("env")
        {
            let msg = format!(
                "Determinism gate: {rel_path}:{}: `std::env` is forbidden in pure \
                 core/projection production code",
                entry.line
            );
            if !violations.contains(&msg) {
                violations.push(msg);
            }
        }
    }
    violations
}

/// Scans non-test production source for panic sources (`.unwrap(`, `.unwrap_unchecked(`,
/// `.expect(`, `panic!(`, `todo!(`, `unimplemented!(`).
#[cfg(test)]
pub fn scan_prod_panic_sources(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code = extract_non_test_code(raw_source);
    scan_prod_panic_sources_code(&code, rel_path)
}

fn scan_prod_panic_sources_code(code: &str, rel_path: &str) -> Vec<String> {
    let bytes = code.as_bytes();
    let mut violations = Vec::new();
    for (offset, ident) in iter_idents(code) {
        let after = skip_ws(bytes, offset + ident.len());
        if PROD_PANIC_MACROS.contains(&ident) && bytes.get(after) == Some(&b'!') {
            let lineno = line_number_at(code, offset);
            violations.push(format!(
                "Panic-free gate: {rel_path}:{lineno}: `{ident}!` is forbidden in production code"
            ));
        } else if PROD_PANIC_METHODS.contains(&ident) && bytes.get(after) == Some(&b'(') {
            let mut before = offset;
            while before > 0 && bytes[before - 1].is_ascii_whitespace() {
                before -= 1;
            }
            if before > 0 && bytes[before - 1] == b'.' {
                let lineno = line_number_at(code, offset);
                violations.push(format!(
                    "Panic-free gate: {rel_path}:{lineno}: `.{ident}()` is forbidden in \
                     production code"
                ));
            }
        }
    }
    violations
}

/// Scans non-test library production source for stdout/stderr debug macros (`println!`, `eprintln!`,
/// `print!`, `eprint!`, `dbg!`).
#[cfg(test)]
pub fn scan_lib_stdout_macros(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code = extract_non_test_code(raw_source);
    scan_lib_stdout_macros_code(&code, rel_path)
}

fn scan_lib_stdout_macros_code(code: &str, rel_path: &str) -> Vec<String> {
    let bytes = code.as_bytes();
    let mut violations = Vec::new();
    for (offset, ident) in iter_idents(code) {
        if LIB_STDOUT_MACROS.contains(&ident) {
            let after = skip_ws(bytes, offset + ident.len());
            if bytes.get(after) == Some(&b'!') {
                let lineno = line_number_at(code, offset);
                violations.push(format!(
                    "Library stdout gate: {rel_path}:{lineno}: `{ident}!` is forbidden in library \
                     production code"
                ));
            }
        }
    }
    violations
}

/// Rejects `#[derive(...Debug...)]` (including `cfg_attr(..., derive(...Debug...))`) on any
/// `struct`/`enum` whose body holds a `Zeroizing` member.
#[cfg(test)]
pub fn scan_secret_debug_derives(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code = extract_non_test_code(raw_source);
    scan_secret_debug_derives_code(&code, rel_path)
}

fn scan_secret_debug_derives_code(code: &str, rel_path: &str) -> Vec<String> {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut violations = Vec::new();

    for (offset, is_inner, compact) in iter_all_attributes(code) {
        if is_inner || !compact.contains("derive(") || !compact.contains("Debug") {
            continue;
        }
        let mut pos = offset;
        while pos < n && bytes[pos] != b']' {
            pos += 1;
        }
        if pos < n {
            pos += 1;
        }
        let mut found_type = false;
        while pos < n {
            pos = skip_ws(bytes, pos);
            if pos >= n || bytes[pos] == b';' {
                break;
            }
            if bytes[pos] == b'#' {
                while pos < n && bytes[pos] != b']' {
                    pos += 1;
                }
                if pos < n {
                    pos += 1;
                }
                continue;
            }
            if let Some((ident, next)) = read_ident(code, pos) {
                if matches!(ident, "struct" | "enum") {
                    found_type = true;
                    pos = next;
                    break;
                }
                if matches!(ident, "pub" | "crate" | "super") {
                    pos = next;
                    if pos < n && bytes[pos] == b'(' {
                        while pos < n && bytes[pos] != b')' {
                            pos += 1;
                        }
                        if pos < n {
                            pos += 1;
                        }
                    }
                    continue;
                }
                break;
            }
            pos += 1;
        }
        if !found_type {
            continue;
        }
        while pos < n && !matches!(bytes[pos], b'{' | b'(' | b';') {
            pos += 1;
        }
        if pos >= n || bytes[pos] == b';' {
            continue;
        }
        let open = bytes[pos];
        let close = if open == b'{' { b'}' } else { b')' };
        let body_start = pos;
        let mut depth = 0usize;
        while pos < n {
            if bytes[pos] == open {
                depth += 1;
            } else if bytes[pos] == close {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    pos += 1;
                    break;
                }
            }
            pos += 1;
        }
        let body = &code[body_start..pos];
        if iter_idents(body).iter().any(|&(_, id)| id == "Zeroizing") {
            let lineno = line_number_at(code, offset);
            violations.push(format!(
                "Secret Debug gate: {rel_path}:{lineno}: `#[derive(...Debug...)]` is forbidden on \
                 types holding `Zeroizing` secret material (implement redacted `fmt::Debug`)"
            ));
        }
    }
    violations
}

/// Scans non-test executable code AND string literals (excluding comments) inside
/// `adapters/{llm,projection}/src/` for hardcoded model names or evaluation probe tokens.
#[cfg(test)]
pub fn scan_adapter_model_hardcoding(raw_source: &str, rel_path: &str) -> Vec<String> {
    let ir = RustIr::parse(raw_source);
    scan_adapter_model_hardcoding_ir(raw_source, &ir, rel_path)
}

fn scan_adapter_model_hardcoding_ir(raw_source: &str, ir: &RustIr, rel_path: &str) -> Vec<String> {
    let no_comments = ir.render_code_preserve_lines(raw_source, false, true, true);
    let mut violations = Vec::new();
    for (idx, line) in no_comments.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        for &tok in ADAPTER_FORBIDDEN_MODEL_TOKENS {
            if contains_ascii_word_or_token(&lower, tok) {
                violations.push(format!(
                    "Anti-overfitting gate: {rel_path}:{}: disallowed model/probe literal `{tok}` \
                     in adapter production code",
                    idx + 1
                ));
            }
        }
    }
    violations
}

/// Enforces LF, two-line SPDX header, `<= 120` cols, `< 2,000` prod LOC, zero raw CJK, and zero
/// `#[allow(...)]`/`#[expect(...)]` across isolated `eval/candle_eval/{src,tests}/` and
/// `fuzz/fuzz_targets/`.
pub fn check_isolated_crate_hygiene(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    for &iso_dir in ISOLATED_HYGIENE_DIRS {
        let dir = repo_root.join(iso_dir);
        if !dir.is_dir() {
            continue;
        }
        for rs_file in walk_rs_files(&dir) {
            let rel = rel_posix(repo_root, &rs_file);
            let Ok(parsed) = tree.get_or_parse_rs(repo_root, &rel) else {
                violations.push(format!("Isolated hygiene gate: failed to read `{rel}`"));
                continue;
            };
            let raw = &parsed.source;
            if raw.contains('\r') {
                violations.push(format!("Isolated hygiene gate (LF): {rel}: contains CR"));
            }
            let lines: Vec<&str> = raw.lines().collect();
            let expected_l1 = format!("// name: {rel}");
            let expected_l2 = format!("// {CANONICAL_SPDX_TOKEN}");
            if lines.first().copied() != Some(expected_l1.as_str()) {
                violations.push(format!(
                    "Isolated hygiene gate (header): {rel}:1: expected `{expected_l1}`"
                ));
            }
            if lines.get(1).copied() != Some(expected_l2.as_str()) {
                violations.push(format!(
                    "Isolated hygiene gate (SPDX): {rel}:2: expected `{expected_l2}`"
                ));
            }
            violations.extend(scan_raw_cjk_in_source(raw, &rel));
            for (idx, line) in lines.iter().enumerate() {
                let col_len = line.chars().count();
                if col_len > MAX_LINE_COLS {
                    violations.push(format!(
                        "Isolated hygiene gate (width > {MAX_LINE_COLS}): {rel}:{}: {col_len} chars",
                        idx + 1
                    ));
                }
            }
            let prod_loc = strip_cfg_test_tail(&lines).len();
            if prod_loc >= MAX_PROD_LOC_PER_FILE {
                violations.push(format!(
                    "Isolated hygiene gate (LOC >= {MAX_PROD_LOC_PER_FILE}): {rel}: {prod_loc} LOC"
                ));
            }
            violations.extend(scan_disallowed_allow_or_expect(raw, &rel, false));
        }
    }
    violations
}

/// Runs long-term corrosion gates for a single workspace crate using the shared [`RepoTree`] cache.
pub fn check_single_crate_corrosion(
    repo_root: &Path,
    tree: &RepoTree,
    spec: &CrateSpec,
) -> Vec<String> {
    let mut violations = Vec::new();
    let crate_root = repo_root.join(spec.dir);
    if !crate_root.is_dir() {
        return violations;
    }
    for rs_file in walk_rs_files(&crate_root) {
        let rel = rel_posix(repo_root, &rs_file);
        let Ok(parsed) = tree.get_or_parse_rs(repo_root, &rel) else {
            continue;
        };
        let raw = &parsed.source;
        let ir = &parsed.ir;
        let is_test = is_test_path(repo_root, &rs_file);
        let allow_ffi_unsafe_attr = ALLOWED_FFI_UNSAFE_FILES.contains(&rel.as_str());
        if spec.tier != WorkspaceTier::Tooling || !is_test {
            violations.extend(scan_disallowed_allow_or_expect(
                raw,
                &rel,
                allow_ffi_unsafe_attr && !is_test,
            ));
        }
        if is_test || spec.tier == WorkspaceTier::Tooling {
            continue;
        }
        let code = ir.render_code_preserve_lines(raw, false, false, true);
        let is_example = rel.contains("/examples/");
        let is_rank0_or_1 = !is_example && spec.module_rank(&rel).is_some_and(|r| r <= 1);
        if spec.zero_external_deps_transitive && is_rank0_or_1 {
            violations.extend(scan_nondeterministic_apis_code(raw, ir, &code, &rel));
        } else if is_rank0_or_1 {
            violations.extend(scan_nondeterministic_hash_collections_code(&code, &rel));
        }
        violations.extend(scan_prod_panic_sources_code(&code, &rel));
        if !spec.has_bin && !is_example {
            violations.extend(scan_lib_stdout_macros_code(&code, &rel));
        }
        violations.extend(scan_secret_debug_derives_code(&code, &rel));
        if spec.tier == WorkspaceTier::Adapter {
            violations.extend(scan_adapter_model_hardcoding_ir(raw, ir, &rel));
        }
    }
    violations
}

/// Runs long-term corrosion gates across workspace crates (shared [`RepoTree`] `RustIr` cache):
/// non-determinism, production panics, library stdout/stderr leaks, secret `#[derive(Debug)]`,
/// global `#[allow/expect]`, and adapter model hardcoding.
pub fn check_long_term_corrosion(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    for spec in WORKSPACE_CRATES {
        violations.extend(check_single_crate_corrosion(repo_root, tree, spec));
    }
    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_and_negative_controls_for_nondeterminism_panics_stdout_and_secret_debug() {
        let bad_det = "use std::collections::HashMap;\nuse std::env;\n\
            pub fn f() { let _ = SystemTime::now(); let _ = std::env::var(\"X\"); }\n";
        assert!(scan_nondeterministic_apis(bad_det, "crates/host/src/bad.rs").len() >= 3);
        let ok_det = "use std::collections::BTreeMap;\n\
            pub fn f() -> BTreeMap<u32, u32> { BTreeMap::new() }\n\
            #[cfg(test)]\nmod tests { use std::collections::HashMap; }\n";
        assert!(scan_nondeterministic_apis(ok_det, "crates/host/src/ok.rs").is_empty());

        let bad_panic = "pub fn f(x: Option<u8>) -> u8 {\n\
            let _ = x.unwrap(); let _ = x.expect(\"e\"); panic!(\"boom\");\n}\n";
        assert_eq!(
            scan_prod_panic_sources(bad_panic, "crates/core/src/bad.rs").len(),
            3
        );
        let ok_panic = "pub fn f(x: Option<u8>) -> u8 { x.unwrap_or(0) }\n\
            #[cfg(test)]\nmod tests { fn t() { Some(1).unwrap(); panic!(); } }\n";
        assert!(scan_prod_panic_sources(ok_panic, "crates/core/src/ok.rs").is_empty());

        let bad_print = "pub fn f() { println!(\"hi\"); dbg!(1); }\n";
        assert_eq!(
            scan_lib_stdout_macros(bad_print, "crates/host/src/bad.rs").len(),
            2
        );
        let ok_print = "pub fn f() -> &'static str { \"println!(no)\" }\n";
        assert!(scan_lib_stdout_macros(ok_print, "crates/host/src/ok.rs").is_empty());

        let bad_secret =
            "#[derive(Debug, Clone)]\npub struct LeakKey { seed: Zeroizing<[u8; 32]> }\n";
        assert_eq!(
            scan_secret_debug_derives(bad_secret, "crates/store/src/bad.rs").len(),
            1
        );
        let bad_cfg_secret = concat!(
            "#[cfg_attr(all(), derive(Debug))]\n",
            "pub struct CfgLeakKey { seed: Zeroizing<[u8; 32]> }\n",
        );
        assert_eq!(
            scan_secret_debug_derives(bad_cfg_secret, "crates/store/src/bad2.rs").len(),
            1
        );
        let ok_secret = "#[derive(Clone)]\npub struct SafeKey { seed: Zeroizing<[u8; 32]> }\n";
        assert!(scan_secret_debug_derives(ok_secret, "crates/store/src/ok.rs").is_empty());

        let bad_model = "pub fn route() -> &'static str { \"phi-4\" }\n";
        assert_eq!(
            scan_adapter_model_hardcoding(bad_model, "adapters/llm/src/bad.rs").len(),
            1
        );
        let ok_model =
            "// Standard half-split layout (Llama / Phi-4 style).\npub fn route() -> u32 { 1 }\n";
        assert!(scan_adapter_model_hardcoding(ok_model, "adapters/llm/src/ok.rs").is_empty());
    }

    #[test]
    fn positive_and_negative_controls_for_frozen_sha256_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
