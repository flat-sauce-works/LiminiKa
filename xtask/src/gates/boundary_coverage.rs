// name: xtask/src/gates/boundary_coverage.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Tree-driven external boundary inventory coverage gate (`boundary_coverage`):
//! 1. Orphaned / unregistered integration test file detection across `RepoTree`.
//! 2. 100% dual Rust (`substrate/interpretation/ffi/tests/`) + C/C++ (`ffi/tests/`) call coverage of every
//!    dynamically extracted `extern "C" fn lmnk_*` export.
//! 3. Test-code-only firing verification for every dynamically extracted variant of monitored
//!    public error enums (`MONITORED_ERROR_ENUMS`) and every `LMNK_ERR_*` C-ABI status macro.
//! 4. Dual deterministic corruption-test + `fuzz/fuzz_targets/` linkage for all 5 external input
//!    formats (`.lmnk`, `.lmnkp`, `.lmnkc`, `.lmnkl`, and `http+sse+json`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::envelope::{
    EXTERNAL_FORMAT_COVERAGE, ExternalFormatCoverage, MONITORED_C_ERR_EXCLUSIONS,
    MONITORED_ERROR_ENUMS, MONITORED_ERROR_EXCLUSIONS, MonitoredCErrExclusion, MonitoredErrorEnum,
    MonitoredErrorExclusion, WORKSPACE_CRATES,
};
use crate::gates::c_header_parity::{C_TYPES_HEADER_REL_PATH, parse_c_header_defines};
use crate::gates::verification::verify_rust_test_anchor_in_code;
#[cfg(test)]
use crate::scanner::ParsedRustFile;
use crate::scanner::{
    RepoTree, is_ident_cont, parse_rust_enum_variants_from_code, read_ident, skip_ws,
    strip_comments_preserve_lines, strip_literals_preserve_lines,
};

fn has_call_site(code: &str, fn_name: &str) -> bool {
    let bytes = code.as_bytes();
    let needle = fn_name.as_bytes();
    let n = bytes.len();
    let m = needle.len();
    if m == 0 || m > n {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = code[start..].find(fn_name) {
        let idx = start + rel;
        let prev_ok = idx == 0 || !is_ident_cont(bytes[idx - 1]);
        let after = idx + m;
        let next_ok = after == n || !is_ident_cont(bytes[after]);
        if prev_ok && next_ok {
            let p = skip_ws(bytes, after);
            if p < n && bytes[p] == b'(' {
                return true;
            }
        }
        start = after;
    }
    false
}

fn has_mod_decl(code: &str, mod_name: &str) -> bool {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut pos = 0usize;
    while pos < n {
        let Some((ident, next)) = read_ident(code, pos) else {
            pos += 1;
            continue;
        };
        if ident == "mod" {
            let name_pos = skip_ws(bytes, next);
            if let Some((found, after_name)) = read_ident(code, name_pos)
                && found == mod_name
            {
                let p = skip_ws(bytes, after_name);
                if p < n && (bytes[p] == b';' || bytes[p] == b'{') {
                    return true;
                }
            }
        }
        pos = next;
    }
    false
}

fn has_test_or_main_entry(code: &str) -> bool {
    let compact: String = code.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    compact.contains("#[test]")
        || compact.contains("::test]")
        || compact.contains("fnmain(")
        || compact.contains("fnmain<")
}

/// Extracts a bound local variable name when `stmt_prefix` (trimmed text from the last `;`/`{`/`}`
/// up to `Enum::Variant`) is a bare manual construction `let [mut] <var> =`.
fn manual_let_binding_var(stmt_prefix: &str) -> Option<&str> {
    let trimmed = stmt_prefix.trim();
    let after_let = trimmed.strip_prefix("let")?.trim_start();
    let after_mut = after_let.strip_prefix("mut").map_or(after_let, |rest| {
        if rest.starts_with(|c: char| c.is_ascii_whitespace()) {
            rest.trim_start()
        } else {
            after_let
        }
    });
    let (lhs, rhs) = after_mut.split_once('=')?;
    if !rhs.trim().is_empty() {
        return None;
    }
    let var = lhs.trim();
    if var == "_"
        || (!var.is_empty() && var.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'))
    {
        Some(var)
    } else {
        None
    }
}

/// Checks whether a test-only Rust code corpus genuinely asserts or pattern-matches
/// `enum_name::variant_name` (rejecting vacuous manual self-constructions such as
/// `let e = Enum::Variant(...); assert!(matches!(e, Enum::Variant(_)))` or `let _ = Enum::Variant`).
pub fn has_qualified_variant_in_test_code(
    test_code: &str,
    enum_name: &str,
    variant_name: &str,
) -> bool {
    let bytes = test_code.as_bytes();
    let n = bytes.len();
    let mut manual_vars: BTreeSet<&str> = BTreeSet::new();
    let mut occurrences: Vec<usize> = Vec::new();

    let mut start = 0usize;
    while let Some(rel) = test_code[start..].find(enum_name) {
        let idx = start + rel;
        let prev_ok = idx == 0 || !is_ident_cont(bytes[idx - 1]);
        let after_enum = idx + enum_name.len();
        let next_ok = after_enum == n || !is_ident_cont(bytes[after_enum]);
        if prev_ok && next_ok {
            let p = skip_ws(bytes, after_enum);
            if p + 1 < n && bytes[p] == b':' && bytes[p + 1] == b':' {
                let v_pos = skip_ws(bytes, p + 2);
                if let Some((found, _)) = read_ident(test_code, v_pos)
                    && found == variant_name
                {
                    let stmt_start = test_code[..idx].rfind([';', '{', '}']).map_or(0, |k| k + 1);
                    let prefix = &test_code[stmt_start..idx];
                    if let Some(var) = manual_let_binding_var(prefix) {
                        if var != "_" {
                            manual_vars.insert(var);
                        }
                    } else {
                        occurrences.push(idx);
                    }
                }
            }
        }
        start = after_enum;
    }

    for idx in occurrences {
        let stmt_start = test_code[..idx].rfind([';', '{', '}']).map_or(0, |k| k + 1);
        let prefix = &test_code[stmt_start..idx];
        // Reject `matches!(manual_var, Enum::Variant...)` where `manual_var` was manually built.
        if let Some(mpos) = prefix.rfind("matches!(") {
            let arg_text = prefix[mpos + "matches!(".len()..].trim_start();
            let first_arg = arg_text
                .split(',')
                .next()
                .unwrap_or("")
                .trim()
                .trim_start_matches('&');
            if manual_vars.contains(first_arg) {
                continue;
            }
        }
        return true;
    }
    false
}

/// Returns `true` when `macro_name` appears in `ffi_test_code` outside `lmnk_status_to_string`
/// calls and status-string lookup tables (`(LMNK_ERR_..., )`).
pub fn has_c_err_assertion_in_test_code(ffi_test_code: &str, macro_name: &str) -> bool {
    for raw_line in ffi_test_code.lines() {
        let trimmed = raw_line.trim();
        if trimmed.contains("lmnk_status_to_string") {
            continue;
        }
        // Skip string-table entries such as `(LMNK_ERR_NOT_FOUND,  ),` (literal stripped).
        if trimmed.starts_with('(')
            && trimmed.ends_with("),")
            && let Some(inner) = trimmed.strip_prefix('(').and_then(|s| s.strip_suffix("),"))
            && let Some((lhs, rhs)) = inner.split_once(',')
            && lhs.trim() == macro_name
            && rhs.trim().is_empty()
        {
            continue;
        }
        let bytes = raw_line.as_bytes();
        let mut start = 0usize;
        while let Some(rel) = raw_line[start..].find(macro_name) {
            let idx = start + rel;
            let prev_ok = idx == 0 || !is_ident_cont(bytes[idx - 1]);
            let after = idx + macro_name.len();
            let next_ok = after == bytes.len() || !is_ident_cont(bytes[after]);
            if prev_ok && next_ok {
                return true;
            }
            start = after;
        }
    }
    false
}

/// Pure checker verifying that no integration test `.rs` file under `<crate>/tests/` is orphaned.
#[cfg(test)]
pub fn audit_orphaned_test_files_map(
    crate_dirs: &[&str],
    test_sources: &BTreeMap<String, String>,
) -> Vec<String> {
    let stripped: BTreeMap<String, String> = test_sources
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                ParsedRustFile::from_source(v.clone())
                    .full_code()
                    .to_string(),
            )
        })
        .collect();
    audit_orphaned_test_files_stripped(crate_dirs, &stripped)
}

fn audit_orphaned_test_files_stripped(
    crate_dirs: &[&str],
    test_codes: &BTreeMap<String, String>,
) -> Vec<String> {
    let mut violations = Vec::new();

    for &crate_dir in crate_dirs {
        let prefix = format!("{crate_dir}/tests/");
        let mut top_level_codes: Vec<(&str, &str)> = Vec::new();
        let mut subdir_files: Vec<(&str, &str)> = Vec::new();

        for (rel, code) in test_codes {
            let Some(rest) = rel.strip_prefix(&prefix) else {
                continue;
            };
            if !rest.ends_with(".rs") {
                continue;
            }
            if !rest.contains('/') {
                if !has_test_or_main_entry(code) {
                    violations.push(format!(
                        "Boundary coverage (orphan test): `{rel}` is a top-level integration test \
                         target with zero `#[test]` or `fn main` entries"
                    ));
                }
                top_level_codes.push((rel.as_str(), code.as_str()));
            } else {
                subdir_files.push((rel.as_str(), rest));
            }
        }

        for (rel, rest) in subdir_files {
            let parts: Vec<&str> = rest.split('/').collect();
            if parts.len() == 2 {
                let dir_name = parts[0];
                let file_name = parts[1];
                if file_name == "main.rs" {
                    let code = &test_codes[rel];
                    if !has_test_or_main_entry(code) {
                        violations.push(format!(
                            "Boundary coverage (orphan test): `{rel}` declares zero `#[test]` or \
                             `fn main` entries"
                        ));
                    }
                } else if file_name == "mod.rs" {
                    let referenced = top_level_codes
                        .iter()
                        .any(|(_, code)| has_mod_decl(code, dir_name));
                    if !referenced {
                        violations.push(format!(
                            "Boundary coverage (orphan test module): `{rel}` is never imported \
                             via `mod {dir_name};` from any `{prefix}*.rs` test target"
                        ));
                    }
                } else {
                    let stem = file_name.trim_end_matches(".rs");
                    let parent_mod = format!("{prefix}{dir_name}/mod.rs");
                    let parent_main = format!("{prefix}{dir_name}/main.rs");
                    let referenced = [parent_mod, parent_main].iter().any(|parent| {
                        test_codes
                            .get(parent)
                            .is_some_and(|c| has_mod_decl(c, stem))
                    });
                    if !referenced {
                        violations.push(format!(
                            "Boundary coverage (orphan test file): `{rel}` is not declared via \
                             `mod {stem};` in `{prefix}{dir_name}/mod.rs` or `main.rs`"
                        ));
                    }
                }
            } else if parts.len() > 2 {
                let parent_dir = parts[..parts.len() - 1].join("/");
                let last = parts[parts.len() - 1];
                let child_mod = if last == "mod.rs" {
                    parts[parts.len() - 2]
                } else {
                    last.trim_end_matches(".rs")
                };
                let container_dir = if last == "mod.rs" {
                    parts[..parts.len() - 2].join("/")
                } else {
                    parent_dir
                };
                let parent_mod = format!("{prefix}{container_dir}/mod.rs");
                let parent_main = format!("{prefix}{container_dir}/main.rs");
                let referenced = [parent_mod, parent_main].iter().any(|parent| {
                    test_codes
                        .get(parent)
                        .is_some_and(|c| has_mod_decl(c, child_mod))
                });
                if !referenced {
                    violations.push(format!(
                        "Boundary coverage (orphan nested test): `{rel}` is not declared via \
                         `mod {child_mod};` in its parent module"
                    ));
                }
            }
        }
    }

    violations
}

/// Pure checker verifying 100% dual Rust + C/C++ call coverage of every `extern "C" fn` export.
#[cfg(test)]
pub fn audit_ffi_c_abi_dual_coverage_sources(
    ffi_src_files: &[&str],
    rust_ffi_test_code: &str,
    cpp_ffi_test_code: &str,
) -> Vec<String> {
    let mut exports = BTreeSet::new();
    for &src in ffi_src_files {
        let parsed = ParsedRustFile::from_source(src.to_string());
        for f in parsed.extern_c_fns() {
            exports.insert(f.name.clone());
        }
    }
    audit_ffi_c_abi_dual_coverage_exports(&exports, rust_ffi_test_code, cpp_ffi_test_code)
}

fn audit_ffi_c_abi_dual_coverage_exports(
    exports: &BTreeSet<String>,
    rust_ffi_test_code: &str,
    cpp_ffi_test_code: &str,
) -> Vec<String> {
    if exports.is_empty() {
        return vec![
            "Boundary coverage (C-ABI exports): zero `extern \"C\" fn` symbols extracted"
                .to_string(),
        ];
    }
    let mut violations = Vec::new();
    for export in exports {
        if !has_call_site(rust_ffi_test_code, export) {
            violations.push(format!(
                "Boundary coverage (C-ABI Rust): exported `{export}` is never called in \
                 `substrate/interpretation/ffi/tests/`"
            ));
        }
        if !has_call_site(cpp_ffi_test_code, export) {
            violations.push(format!(
                "Boundary coverage (C-ABI C/C++): exported `{export}` is never called in \
                 `ffi/tests/`"
            ));
        }
    }
    violations
}

/// Pure checker verifying test-only coverage of dynamically extracted Rust error enum variants and
/// `LMNK_ERR_*` C-ABI status macros.
#[cfg(test)]
pub fn audit_error_and_c_err_coverage_sources(
    enum_sources: &[(&MonitoredErrorEnum, &str)],
    exclusions: &[MonitoredErrorExclusion],
    test_only_code: &str,
    c_header_text: &str,
    c_err_exclusions: &[MonitoredCErrExclusion],
    ffi_test_only_code: &str,
) -> Vec<String> {
    let parsed_owned: Vec<(&MonitoredErrorEnum, ParsedRustFile)> = enum_sources
        .iter()
        .map(|&(spec, raw)| (spec, ParsedRustFile::from_source(raw.to_string())))
        .collect();
    let code_refs: Vec<(&MonitoredErrorEnum, &str)> = parsed_owned
        .iter()
        .map(|(spec, p)| (*spec, p.prod_code_no_attrs()))
        .collect();
    audit_error_and_c_err_coverage_codes(
        &code_refs,
        exclusions,
        test_only_code,
        c_header_text,
        c_err_exclusions,
        ffi_test_only_code,
    )
}

fn audit_error_and_c_err_coverage_codes(
    enum_codes: &[(&MonitoredErrorEnum, &str)],
    exclusions: &[MonitoredErrorExclusion],
    test_only_code: &str,
    c_header_text: &str,
    c_err_exclusions: &[MonitoredCErrExclusion],
    ffi_test_only_code: &str,
) -> Vec<String> {
    let mut violations = Vec::new();
    let mut live_enum_variants: BTreeSet<(String, String)> = BTreeSet::new();

    for &(spec, code_no_attrs) in enum_codes {
        let variants = match parse_rust_enum_variants_from_code(code_no_attrs, spec.enum_name) {
            Ok(v) => v,
            Err(e) => {
                violations.push(format!(
                    "Boundary coverage (error enum): `{}` ({}): {e}",
                    spec.file, spec.enum_name
                ));
                continue;
            }
        };
        for variant in variants {
            live_enum_variants.insert((spec.enum_name.to_string(), variant.clone()));
            let is_excluded = exclusions
                .iter()
                .any(|ex| ex.enum_name == spec.enum_name && ex.variant_name == variant);
            if is_excluded {
                continue;
            }
            if !has_qualified_variant_in_test_code(test_only_code, spec.enum_name, &variant) {
                violations.push(format!(
                    "Boundary coverage (error variant): `{}::{variant}` (from `{}`) is never \
                     asserted in test-only code",
                    spec.enum_name, spec.file
                ));
            }
        }
    }

    for ex in exclusions {
        if !live_enum_variants.contains(&(ex.enum_name.to_string(), ex.variant_name.to_string())) {
            violations.push(format!(
                "Boundary coverage (stale exclusion): MONITORED_ERROR_EXCLUSIONS entry \
                 `{}::{}` does not match any live enum variant",
                ex.enum_name, ex.variant_name
            ));
        }
    }

    match parse_c_header_defines(c_header_text) {
        Ok(defines) => {
            let err_macros: Vec<&String> = defines
                .keys()
                .filter(|k| k.starts_with("LMNK_ERR_"))
                .collect();
            if err_macros.is_empty() {
                violations.push(format!(
                    "Boundary coverage (C error macros): zero `LMNK_ERR_*` macros parsed from \
                     {C_TYPES_HEADER_REL_PATH}"
                ));
            }
            let err_set: BTreeSet<&str> = err_macros.iter().map(|s| s.as_str()).collect();
            for &macro_name in &err_set {
                if c_err_exclusions
                    .iter()
                    .any(|ex| ex.macro_name == macro_name)
                {
                    continue;
                }
                if !has_c_err_assertion_in_test_code(ffi_test_only_code, macro_name) {
                    violations.push(format!(
                        "Boundary coverage (C error macro): `{macro_name}` is never asserted as \
                         an error return in `substrate/interpretation/ffi` test code"
                    ));
                }
            }
            for ex in c_err_exclusions {
                if !err_set.contains(ex.macro_name) {
                    violations.push(format!(
                        "Boundary coverage (stale C exclusion): MONITORED_C_ERR_EXCLUSIONS entry \
                         `{}` does not exist in {C_TYPES_HEADER_REL_PATH}",
                        ex.macro_name
                    ));
                }
            }
        }
        Err(errs) => violations.extend(errs),
    }

    violations
}

/// Verifies all 5 external input formats are linked to both deterministic corruption tests and
/// live `fuzz/fuzz_targets/` harnesses.
pub fn audit_external_format_coverage(
    repo_root: &Path,
    tree: &RepoTree,
    formats: &[ExternalFormatCoverage],
) -> Vec<String> {
    let rel_set = tree.rel_set();
    let mut violations = Vec::new();
    for fmt in formats {
        if !rel_set.contains(fmt.fuzz_target_rel) {
            violations.push(format!(
                "Boundary coverage (format {}): fuzz target `{}` is missing from RepoTree",
                fmt.format_name, fmt.fuzz_target_rel
            ));
        } else if let Ok(parsed) = tree.parsed_rust(repo_root, fmt.fuzz_target_rel) {
            if !parsed.full_code().contains("fuzz_target!") {
                violations.push(format!(
                    "Boundary coverage (format {}): `{}` does not invoke `fuzz_target!`",
                    fmt.format_name, fmt.fuzz_target_rel
                ));
            }
        } else {
            violations.push(format!(
                "Boundary coverage (format {}): failed to read fuzz target `{}`",
                fmt.format_name, fmt.fuzz_target_rel
            ));
        }

        if fmt.corruption_tests.is_empty() {
            violations.push(format!(
                "Boundary coverage (format {}): declares zero deterministic corruption tests",
                fmt.format_name
            ));
        }
        for &(file, fn_name) in fmt.corruption_tests {
            if !rel_set.contains(file) {
                violations.push(format!(
                    "Boundary coverage (format {}): corruption test file `{file}` missing from \
                     RepoTree",
                    fmt.format_name
                ));
                continue;
            }
            match tree.parsed_rust(repo_root, file) {
                Ok(parsed) => {
                    let tag = format!("format {}", fmt.format_name);
                    violations.extend(verify_rust_test_anchor_in_code(
                        parsed.full_code(),
                        file,
                        fn_name,
                        false,
                        &tag,
                    ));
                }
                Err(e) => violations.push(format!(
                    "Boundary coverage (format {}): failed to read `{file}`: {e}",
                    fmt.format_name
                )),
            }
        }
    }
    violations
}

/// Runs all 4 tree-driven external boundary inventory coverage checks across `repo_root`.
pub fn check_external_boundary_coverage(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();

    // 1. Orphaned / unregistered integration test files across workspace + eval.
    let mut crate_dirs: Vec<&str> = WORKSPACE_CRATES.iter().map(|c| c.dir).collect();
    crate_dirs.push("archive/eval/candle_eval");
    let mut test_codes: BTreeMap<String, String> = BTreeMap::new();
    for file in &tree.files {
        if file.rel.ends_with(".rs") && file.rel.contains("/tests/") {
            match tree.parsed_rust(repo_root, &file.rel) {
                Ok(parsed) => {
                    test_codes.insert(file.rel.clone(), parsed.full_code().to_string());
                }
                Err(e) => violations.push(format!(
                    "Boundary coverage: failed to read `{}`: {e}",
                    file.rel
                )),
            }
        }
    }
    violations.extend(audit_orphaned_test_files_stripped(&crate_dirs, &test_codes));

    // 2. Dual Rust + C/C++ call coverage of all exported `extern "C" fn lmnk_*` symbols.
    let mut ffi_exports = BTreeSet::new();
    let mut rust_ffi_test_code = String::new();
    let mut cpp_ffi_test_code = String::new();
    let mut all_test_only_code = String::new();
    let mut ffi_test_only_code = String::new();

    for file in &tree.files {
        let rel = file.rel.as_str();
        if rel.starts_with("substrate/interpretation/ffi/src/") && rel.ends_with(".rs") {
            if let Ok(parsed) = tree.parsed_rust(repo_root, rel) {
                let unit_tests = parsed.test_only_code();
                ffi_test_only_code.push_str(unit_tests);
                ffi_test_only_code.push('\n');
                all_test_only_code.push_str(unit_tests);
                all_test_only_code.push('\n');
                for f in parsed.extern_c_fns() {
                    ffi_exports.insert(f.name.clone());
                }
            }
        } else if rel.starts_with("substrate/interpretation/ffi/tests/") && rel.ends_with(".rs") {
            if let Ok(parsed) = tree.parsed_rust(repo_root, rel) {
                let code = parsed.full_code();
                rust_ffi_test_code.push_str(code);
                rust_ffi_test_code.push('\n');
                ffi_test_only_code.push_str(code);
                ffi_test_only_code.push('\n');
                all_test_only_code.push_str(code);
                all_test_only_code.push('\n');
            }
        } else if rel.starts_with("ffi/tests/")
            && (rel.ends_with(".c")
                || rel.ends_with(".cpp")
                || rel.ends_with(".cc")
                || rel.ends_with(".cxx"))
        {
            if let Ok(raw) = fs::read_to_string(repo_root.join(rel)) {
                let code = strip_literals_preserve_lines(&strip_comments_preserve_lines(&raw));
                cpp_ffi_test_code.push_str(&code);
                cpp_ffi_test_code.push('\n');
            }
        } else if (rel.starts_with("substrate/")
            || rel.starts_with("adapters/")
            || rel.starts_with("platform/")
            || rel.starts_with("apps/"))
            && rel.ends_with(".rs")
            && let Ok(parsed) = tree.parsed_rust(repo_root, rel)
        {
            if rel.contains("/tests/") {
                all_test_only_code.push_str(parsed.full_code());
                all_test_only_code.push('\n');
            } else {
                let unit_tests = parsed.test_only_code();
                if !unit_tests.is_empty() {
                    all_test_only_code.push_str(unit_tests);
                    all_test_only_code.push('\n');
                }
            }
        }
    }

    if ffi_exports.len() < 12 {
        violations.push(format!(
            "Boundary coverage (C-ABI exports): expected >= 12 exports in \
             substrate/interpretation/ffi/src/, extracted {}",
            ffi_exports.len()
        ));
    }
    violations.extend(audit_ffi_c_abi_dual_coverage_exports(
        &ffi_exports,
        &rust_ffi_test_code,
        &cpp_ffi_test_code,
    ));

    // 3. Test-only coverage of monitored Rust error enums + C-ABI `LMNK_ERR_*` macros.
    let mut enum_parsed = Vec::new();
    for spec in MONITORED_ERROR_ENUMS {
        match tree.parsed_rust(repo_root, spec.file) {
            Ok(parsed) => enum_parsed.push((spec, parsed)),
            Err(e) => violations.push(format!(
                "Boundary coverage (error enum): failed to read `{}`: {e}",
                spec.file
            )),
        }
    }
    let enum_refs: Vec<(&MonitoredErrorEnum, &str)> = enum_parsed
        .iter()
        .map(|(spec, p)| (*spec, p.prod_code_no_attrs()))
        .collect();
    match fs::read_to_string(repo_root.join(C_TYPES_HEADER_REL_PATH)) {
        Ok(header_text) => {
            violations.extend(audit_error_and_c_err_coverage_codes(
                &enum_refs,
                MONITORED_ERROR_EXCLUSIONS,
                &all_test_only_code,
                &header_text,
                MONITORED_C_ERR_EXCLUSIONS,
                &ffi_test_only_code,
            ));
        }
        Err(e) => violations.push(format!(
            "Boundary coverage (C error macros): failed to read `{C_TYPES_HEADER_REL_PATH}`: {e}"
        )),
    }

    // 4. External input 5-format corruption test + fuzz target linkage.
    violations.extend(audit_external_format_coverage(
        repo_root,
        tree,
        EXTERNAL_FORMAT_COVERAGE,
    ));

    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_and_negative_controls_for_orphaned_test_detection() {
        let mut clean = BTreeMap::new();
        clean.insert(
            "substrate/abstraction/demo/tests/suite.rs".to_string(),
            "mod common;\n#[test]\nfn ok() { common::helper(); }\n".to_string(),
        );
        clean.insert(
            "substrate/abstraction/demo/tests/common/mod.rs".to_string(),
            "mod sub;\npub fn helper() { sub::x(); }\n".to_string(),
        );
        clean.insert(
            "substrate/abstraction/demo/tests/common/sub.rs".to_string(),
            "pub fn x() {}\n".to_string(),
        );
        clean.insert(
            "substrate/abstraction/demo/tests/nested_bin/main.rs".to_string(),
            "#[test]\nfn works() {}\n".to_string(),
        );
        assert!(
            audit_orphaned_test_files_map(&["substrate/abstraction/demo"], &clean).is_empty(),
            "legitimate mod.rs / main.rs layout must produce zero false positives"
        );

        let mut bad = clean;
        bad.insert(
            "substrate/abstraction/demo/tests/empty_target.rs".to_string(),
            "// Forgotten test file\npub fn helper_only() {}\n".to_string(),
        );
        bad.insert(
            "substrate/abstraction/demo/tests/dead_mod/mod.rs".to_string(),
            "pub fn unused() {}\n".to_string(),
        );
        bad.insert(
            "substrate/abstraction/demo/tests/common/unwired.rs".to_string(),
            "pub fn orphan() {}\n".to_string(),
        );
        let hits = audit_orphaned_test_files_map(&["substrate/abstraction/demo"], &bad);
        assert!(hits.iter().any(|v| v.contains("empty_target.rs")));
        assert!(hits.iter().any(|v| v.contains("dead_mod/mod.rs")));
        assert!(hits.iter().any(|v| v.contains("common/unwired.rs")));
    }

    #[test]
    fn positive_and_negative_controls_for_ffi_c_abi_dual_coverage() {
        let ffi_src = r#"
pub extern "C" fn lmnk_alpha() -> u32 { 0 }
pub unsafe extern "C" fn lmnk_beta(x: *const u8) -> i32 { 0 }
"#;
        let good_rust = "fn t() { let _ = lmnk_alpha(); let _ = lmnk_beta(p); }";
        let good_cpp = "void f() { lmnk_alpha(); lmnk_beta(nullptr); }";
        assert!(audit_ffi_c_abi_dual_coverage_sources(&[ffi_src], good_rust, good_cpp).is_empty());

        let missing_cpp = "void f() { lmnk_alpha(); }";
        let missing_rust = "fn t() { let _ = lmnk_beta(p); }";
        let hits = audit_ffi_c_abi_dual_coverage_sources(&[ffi_src], missing_rust, missing_cpp);
        assert!(
            hits.iter()
                .any(|v| v.contains("C-ABI Rust") && v.contains("lmnk_alpha"))
        );
        assert!(
            hits.iter()
                .any(|v| v.contains("C-ABI C/C++") && v.contains("lmnk_beta"))
        );
    }

    #[test]
    fn positive_and_negative_controls_for_error_variants_and_c_err_macros() {
        let enum_src = r#"
/// Sample error enum.
#[derive(Debug)]
pub enum SampleError {
    Alpha,
    Beta { detail: String },
    Gamma(u32),
}
pub fn prod_uses_all() {
    let _ = SampleError::Alpha;
    let _ = SampleError::Beta { detail: String::new() };
    let _ = SampleError::Gamma(1);
}
#[cfg(test)]
mod tests {
    #[test]
    fn covers_alpha_only() {
        // SampleError::Beta in a comment must NOT count.
        let _s = "SampleError::Gamma";
        // Vacuous manual construction of Beta must NOT count.
        let fake_beta = SampleError::Beta { detail: String::new() };
        assert!(matches!(fake_beta, SampleError::Beta { .. }));
        assert!(matches!(run_real(), Err(SampleError::Alpha)));
    }
}
"#;
        let spec = MonitoredErrorEnum {
            file: "substrate/abstraction/demo/src/err.rs",
            enum_name: "SampleError",
            forbid_raw_string: false,
        };
        let parsed_enum = ParsedRustFile::from_source(enum_src.to_string());
        let test_only = parsed_enum.test_only_code();
        let c_header = concat!(
            "#define LMNK_OK ((lmnk_status_t)0)\n",
            "#define LMNK_ERR_REAL ((lmnk_status_t)-1)\n",
            "#define LMNK_ERR_UNHIT ((lmnk_status_t)-2)\n",
            "#define LMNK_ERR_RESERVED ((lmnk_status_t)-3)\n",
        );
        let ffi_tests = concat!(
            "let table = [\n",
            "    (LMNK_ERR_UNHIT,  ),\n",
            "];\n",
            "let _ = lmnk_status_to_string(LMNK_ERR_UNHIT);\n",
            "assert_eq!(call(), LMNK_ERR_REAL);\n",
        );
        let c_ex = [MonitoredCErrExclusion {
            macro_name: "LMNK_ERR_RESERVED",
            reason: "Reserved for future use.",
        }];
        let rust_ex = [MonitoredErrorExclusion {
            enum_name: "SampleError",
            variant_name: "Gamma",
            reason: "Explicitly excluded.",
        }];

        let hits = audit_error_and_c_err_coverage_sources(
            &[(&spec, enum_src)],
            &rust_ex,
            test_only,
            c_header,
            &c_ex,
            ffi_tests,
        );
        assert!(
            hits.iter().any(|v| v.contains("SampleError::Beta")),
            "expected uncovered SampleError::Beta violation, got: {hits:?}"
        );
        assert!(
            !hits.iter().any(|v| v.contains("SampleError::Alpha")),
            "covered SampleError::Alpha must pass"
        );
        assert!(
            !hits.iter().any(|v| v.contains("SampleError::Gamma")),
            "excluded SampleError::Gamma must pass"
        );
        assert!(
            hits.iter().any(|v| v.contains("LMNK_ERR_UNHIT")),
            "status-string-only LMNK_ERR_UNHIT must fail closed, got: {hits:?}"
        );
        assert!(
            !hits.iter().any(|v| v.contains("LMNK_ERR_REAL")),
            "asserted LMNK_ERR_REAL must pass"
        );
        assert!(
            !hits.iter().any(|v| v.contains("LMNK_ERR_RESERVED")),
            "excluded LMNK_ERR_RESERVED must pass"
        );

        // Positive control for full coverage passing cleanly.
        let full_tests = "assert!(matches!(a(), Err(SampleError::Alpha))); \
                          assert!(matches!(b(), Err(SampleError::Beta { .. })));";
        let full_ffi = "assert_eq!(a(), LMNK_ERR_REAL); assert_eq!(b(), LMNK_ERR_UNHIT);";
        let clean_hits = audit_error_and_c_err_coverage_sources(
            &[(&spec, enum_src)],
            &rust_ex,
            full_tests,
            c_header,
            &c_ex,
            full_ffi,
        );
        assert!(
            clean_hits.is_empty(),
            "expected clean pass, got: {clean_hits:?}"
        );
    }

    #[test]
    fn positive_and_negative_controls_for_external_format_linkage() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let tree = RepoTree::scan(root).expect("scan repo");
        let bad_fmt = [ExternalFormatCoverage {
            format_name: ".fake",
            fuzz_target_rel: "fuzz/fuzz_targets/missing_target.rs",
            corruption_tests: &[(
                "substrate/abstraction/core/tests/non_llm_core.rs",
                "nonexistent_corruption_test_fn",
            )],
        }];
        let hits = audit_external_format_coverage(root, &tree, &bad_fmt);
        assert!(hits.iter().any(|v| v.contains("missing_target.rs")));
        assert!(
            hits.iter()
                .any(|v| v.contains("nonexistent_corruption_test_fn"))
        );
    }
}
