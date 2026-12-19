// name: xtask/src/gates/integrity_audit.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Long-term code integrity hygiene and offline `INV-03` frozen archive SHA-256 integrity gates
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
use crate::gates::unsafe_constitution::scan_disallowed_allow_or_expect_code;
use crate::scanner::{
    ParsedRustFile, RepoTree, collect_all_files, contains_ascii_word_or_token, iter_idents,
    line_number_at, read_ident, rel_posix, sha256_hex, skip_ws,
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
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_nondeterministic_apis_parsed(&parsed, rel_path)
}

fn scan_nondeterministic_apis_parsed(parsed: &ParsedRustFile, rel_path: &str) -> Vec<String> {
    let code = parsed.prod_code();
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
    for entry in parsed.ir.extract_prod_use_paths(&parsed.source) {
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
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_prod_panic_sources_code(parsed.prod_code(), rel_path)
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
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_lib_stdout_macros_code(parsed.prod_code(), rel_path)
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
/// `struct`/`enum` whose body holds a `Zeroizing` member using cached [`ParsedRustFile`] type defs.
#[cfg(test)]
pub fn scan_secret_debug_derives(raw_source: &str, rel_path: &str) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_secret_debug_derives_parsed(&parsed, rel_path)
}

fn scan_secret_debug_derives_parsed(parsed: &ParsedRustFile, rel_path: &str) -> Vec<String> {
    parsed
        .prod_type_defs()
        .iter()
        .filter(|def| {
            def.derives.iter().any(|t| t == "Debug")
                && def.body_type_idents.iter().any(|(_, id)| id == "Zeroizing")
        })
        .map(|def| {
            format!(
                "Secret Debug gate: {rel_path}:{}: `#[derive(...Debug...)]` is forbidden on \
                 types holding `Zeroizing` secret material (implement redacted `fmt::Debug`)",
                def.line
            )
        })
        .collect()
}

/// Scans non-test executable code AND string literals (excluding comments) inside
/// `adapters/{llm,projection}/src/` for hardcoded model names or evaluation probe tokens.
#[cfg(test)]
pub fn scan_adapter_model_hardcoding(raw_source: &str, rel_path: &str) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_adapter_model_hardcoding_parsed(&parsed, rel_path)
}

fn scan_adapter_model_hardcoding_parsed(parsed: &ParsedRustFile, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for (idx, line) in parsed.prod_no_comments().lines().enumerate() {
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
/// `#[allow(...)]`/`#[expect(...)]` across isolated `archive/eval/candle_eval/{src,tests}/` and
/// `fuzz/fuzz_targets/`.
pub fn check_isolated_crate_hygiene(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    for &iso_dir in ISOLATED_HYGIENE_DIRS {
        for rel in tree.rs_files_under(iso_dir) {
            let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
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
            violations.extend(scan_raw_cjk_in_source(raw, rel));
            for (idx, line) in lines.iter().enumerate() {
                let col_len = line.chars().count();
                if col_len > MAX_LINE_COLS {
                    violations.push(format!(
                        "Isolated hygiene gate (width > {MAX_LINE_COLS}): {rel}:{}: {col_len} chars",
                        idx + 1
                    ));
                }
            }
            let prod_loc = parsed.prod_loc();
            if prod_loc >= MAX_PROD_LOC_PER_FILE {
                violations.push(format!(
                    "Isolated hygiene gate (LOC >= {MAX_PROD_LOC_PER_FILE}): {rel}: {prod_loc} LOC"
                ));
            }
            violations.extend(scan_disallowed_allow_or_expect_code(
                parsed.full_code(),
                rel,
                false,
            ));
        }
    }
    violations
}

/// Runs long-term corrosion gates for a single workspace crate using the shared [`RepoTree`] cache.
pub fn check_single_crate_integrity(
    repo_root: &Path,
    tree: &RepoTree,
    spec: &CrateSpec,
) -> Vec<String> {
    let mut violations = Vec::new();
    for rel in tree.rs_files_under(spec.dir) {
        let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
            continue;
        };
        let is_test = rel.contains("/tests/");
        let allow_ffi_unsafe_attr = ALLOWED_FFI_UNSAFE_FILES.contains(&rel);
        if spec.tier != WorkspaceTier::Tooling || !is_test {
            violations.extend(scan_disallowed_allow_or_expect_code(
                parsed.full_code(),
                rel,
                allow_ffi_unsafe_attr && !is_test,
            ));
        }
        if is_test || spec.tier == WorkspaceTier::Tooling {
            continue;
        }
        let code = parsed.prod_code();
        let is_example = rel.contains("/examples/");
        let is_rank0_or_1 = !is_example && spec.module_rank(rel).is_some_and(|r| r <= 1);
        if spec.zero_external_deps_transitive && is_rank0_or_1 {
            violations.extend(scan_nondeterministic_apis_parsed(&parsed, rel));
        } else if is_rank0_or_1 {
            violations.extend(scan_nondeterministic_hash_collections_code(code, rel));
        }
        violations.extend(scan_prod_panic_sources_code(code, rel));
        if !spec.has_bin && !is_example {
            violations.extend(scan_lib_stdout_macros_code(code, rel));
        }
        violations.extend(scan_secret_debug_derives_parsed(&parsed, rel));
        if spec.tier == WorkspaceTier::Adapter {
            violations.extend(scan_adapter_model_hardcoding_parsed(&parsed, rel));
        }
    }
    violations
}

/// Runs long-term corrosion gates across workspace crates (shared [`RepoTree`] `RustIr` cache):
/// non-determinism, production panics, library stdout/stderr leaks, secret `#[derive(Debug)]`,
/// global `#[allow/expect]`, and adapter model hardcoding.
pub fn check_code_integrity_hygiene(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    for spec in WORKSPACE_CRATES {
        violations.extend(check_single_crate_integrity(repo_root, tree, spec));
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
        assert!(
            scan_nondeterministic_apis(bad_det, "substrate/interpretation/runtime/src/bad.rs")
                .len()
                >= 3
        );
        let ok_det = "use std::collections::BTreeMap;\n\
            pub fn f() -> BTreeMap<u32, u32> { BTreeMap::new() }\n\
            #[cfg(test)]\nmod tests { use std::collections::HashMap; }\n";
        assert!(
            scan_nondeterministic_apis(ok_det, "substrate/interpretation/runtime/src/ok.rs")
                .is_empty()
        );

        let bad_panic = "pub fn f(x: Option<u8>) -> u8 {\n\
            let _ = x.unwrap(); let _ = x.expect(\"e\"); panic!(\"boom\");\n}\n";
        assert_eq!(
            scan_prod_panic_sources(bad_panic, "substrate/abstraction/core/src/bad.rs").len(),
            3
        );
        let ok_panic = "pub fn f(x: Option<u8>) -> u8 { x.unwrap_or(0) }\n\
            #[cfg(test)]\nmod tests { fn t() { Some(1).unwrap(); panic!(); } }\n";
        assert!(
            scan_prod_panic_sources(ok_panic, "substrate/abstraction/core/src/ok.rs").is_empty()
        );

        let bad_print = "pub fn f() { println!(\"hi\"); dbg!(1); }\n";
        assert_eq!(
            scan_lib_stdout_macros(bad_print, "substrate/interpretation/runtime/src/bad.rs").len(),
            2
        );
        let ok_print = "pub fn f() -> &'static str { \"println!(no)\" }\n";
        assert!(
            scan_lib_stdout_macros(ok_print, "substrate/interpretation/runtime/src/ok.rs")
                .is_empty()
        );

        let bad_secret =
            "#[derive(Debug, Clone)]\npub struct LeakKey { seed: Zeroizing<[u8; 32]> }\n";
        assert_eq!(
            scan_secret_debug_derives(bad_secret, "platform/fs/src/bad.rs").len(),
            1
        );
        let bad_cfg_secret = concat!(
            "#[cfg_attr(all(), derive(Debug))]\n",
            "pub struct CfgLeakKey { seed: Zeroizing<[u8; 32]> }\n",
        );
        assert_eq!(
            scan_secret_debug_derives(bad_cfg_secret, "platform/fs/src/bad2.rs").len(),
            1
        );
        let ok_secret = "#[derive(Clone)]\npub struct SafeKey { seed: Zeroizing<[u8; 32]> }\n";
        assert!(scan_secret_debug_derives(ok_secret, "platform/fs/src/ok.rs").is_empty());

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
        assert_eq!(FROZEN_ARCHIVE_PATHS.len(), 5);
        assert_eq!(FROZEN_ARCHIVE_SHA256_MANIFEST.len(), 11);
        assert!(
            FROZEN_ARCHIVE_SHA256_MANIFEST
                .iter()
                .any(|&(rel, _)| rel == "adapters/llm/src/pooling/startup_prior_probes.txt")
        );
    }
}
