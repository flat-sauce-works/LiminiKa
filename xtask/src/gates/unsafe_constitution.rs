// name: xtask/src/gates/unsafe_constitution.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Workspace, test, isolated-crate, and FFI `unsafe` constitution plus global `#[allow/expect]`
//! prohibition driven strictly by [`crate::envelope`].

use std::path::Path;

use crate::envelope::{
    ALLOWED_FFI_UNSAFE_FILES, ALLOWED_FUZZ_UNSAFE_FILES, ALLOWED_TEST_UNSAFE_FILES, CrateSpec,
    FFI_FORBIDDEN_PRIMITIVES, ISOLATED_FORBID_UNSAFE_ENTRIES, ISOLATED_HYGIENE_DIRS,
    MAX_FFI_UNSAFE_BLOCKS, MIN_SAFETY_COMMENT_BODY_CHARS, UnsafePolicy, WORKSPACE_CRATES,
};
use crate::gates::axioms::extern_c_body_has_root_guard;
use crate::scanner::{
    ParsedRustFile, RepoTree, iter_all_attributes, iter_idents, line_number_at, skip_ws,
};

/// Shared rationale comment checker used by `// SAFETY:` and `// CONFINEMENT:` constitution gates.
/// Returns `Ok(())` when an immediately preceding `// <marker>` block has `>= min_chars`
/// non-whitespace body characters, `Err(0)` when missing, or `Err(found_chars)` when too terse.
pub fn check_preceding_rationale_comment(
    lines: &[&str],
    target_line_1based: usize,
    marker: &str,
    min_chars: usize,
    allow_call_chain_lines: bool,
) -> Result<(), usize> {
    let idx = target_line_1based.saturating_sub(1);
    let mut body_chars = 0usize;
    let mut found = false;
    let mut back = idx;
    let mut checked = 0usize;
    while back > 0 && checked < 8 {
        back -= 1;
        let prev = lines.get(back).copied().unwrap_or("").trim();
        if prev.starts_with("//")
            && let Some((_, tail)) = prev.split_once(marker)
        {
            found = true;
            body_chars += tail.chars().filter(|c| !c.is_whitespace()).count();
            let mut fwd = back + 1;
            while fwd < idx {
                let next_l = lines.get(fwd).copied().unwrap_or("").trim();
                if let Some(rest) = next_l.strip_prefix("//") {
                    body_chars += rest.chars().filter(|c| !c.is_whitespace()).count();
                    fwd += 1;
                } else {
                    break;
                }
            }
            break;
        }
        let skippable = prev.is_empty()
            || prev.starts_with("//")
            || prev.starts_with("#[")
            || prev.ends_with('=')
            || prev.ends_with("match")
            || (allow_call_chain_lines
                && (prev.ends_with('{')
                    || prev.ends_with('(')
                    || prev.starts_with('.')
                    || prev.starts_with("let ")));
        if skippable {
            checked += 1;
            continue;
        }
        break;
    }
    if !found {
        Err(0)
    } else if body_chars < min_chars {
        Err(body_chars)
    } else {
        Ok(())
    }
}

/// Verifies that `parsed` declares an unconditional crate-top `#![forbid(unsafe_code)]` before the
/// first non-attribute item (rejecting `cfg_attr`, comments, and nested modules).
pub fn has_unconditional_forbid_unsafe_parsed(parsed: &ParsedRustFile) -> bool {
    parsed
        .top_level_inner_attrs()
        .iter()
        .any(|(_, compact)| compact == "[forbid(unsafe_code)]")
}

/// Verifies that `raw_source` declares an unconditional crate-top `#![forbid(unsafe_code)]`
/// before the first non-attribute item (rejecting `cfg_attr`, comments, and nested modules).
#[cfg(test)]
pub fn has_unconditional_forbid_unsafe(raw_source: &str) -> bool {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    has_unconditional_forbid_unsafe_parsed(&parsed)
}

/// Scans comment/literal-stripped code (`ParsedRustFile::full_code`) for ANY `allow(...)` or
/// `expect(...)` attribute (outer, inner, or nested in `cfg_attr`). Only outer
/// `#[allow(unsafe_code)]` is permitted when `allow_item_unsafe_code` is `true`.
pub fn scan_disallowed_allow_or_expect_code(
    code: &str,
    rel_path: &str,
    allow_item_unsafe_code: bool,
) -> Vec<String> {
    let mut violations = Vec::new();
    for (offset, is_inner, compact) in iter_all_attributes(code) {
        let Some(inner) = compact.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
            continue;
        };
        if !inner.contains("allow(") && !inner.contains("expect(") {
            continue;
        }
        let is_allowed_ffi_item =
            allow_item_unsafe_code && !is_inner && inner == "allow(unsafe_code)";
        if !is_allowed_ffi_item {
            let lineno = line_number_at(code, offset);
            let prefix = if is_inner { "#!" } else { "#" };
            violations.push(format!(
                "Allow/expect gate: {rel_path}:{lineno}: disallowed attribute `{prefix}{compact}`"
            ));
        }
    }
    violations
}

/// Test convenience wrapper around [`scan_disallowed_allow_or_expect_code`].
#[cfg(test)]
pub fn scan_disallowed_allow_or_expect(
    raw_source: &str,
    rel_path: &str,
    allow_item_unsafe_code: bool,
) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_disallowed_allow_or_expect_code(parsed.full_code(), rel_path, allow_item_unsafe_code)
}

/// Audits `substrate/interpretation/ffi/src/` against the strict FFI `unsafe` constitution.
#[cfg(test)]
pub fn scan_ffi_unsafe_constitution(raw_source: &str, rel_path: &str) -> (Vec<String>, usize) {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_ffi_unsafe_constitution_parsed(&parsed, rel_path)
}

/// Cached [`ParsedRustFile`] implementation of the FFI `unsafe` constitution gate.
pub fn scan_ffi_unsafe_constitution_parsed(
    parsed: &ParsedRustFile,
    rel_path: &str,
) -> (Vec<String>, usize) {
    let mut violations = Vec::new();
    let code_only = parsed.prod_code();
    let lines: Vec<&str> = parsed.prod_text().lines().collect();

    for (offset, ident) in iter_idents(code_only) {
        if FFI_FORBIDDEN_PRIMITIVES.contains(&ident) {
            let lineno = line_number_at(code_only, offset);
            violations.push(format!(
                "FFI unsafe constitution: {rel_path}:{lineno}: forbidden primitive `{ident}`"
            ));
        }
    }

    for lineno in parsed.ir.find_const_to_mut_casts(&parsed.source) {
        violations.push(format!(
            "FFI unsafe constitution: {rel_path}:{lineno}: disallowed `*const` to `*mut` cast"
        ));
    }

    let code_bytes = code_only.as_bytes();
    let mut unsafe_blocks = 0usize;
    for (offset, ident) in iter_idents(code_only) {
        if ident != "unsafe" {
            continue;
        }
        let after_ws = skip_ws(code_bytes, offset + ident.len());
        if code_bytes.get(after_ws) == Some(&b'{') {
            unsafe_blocks += 1;
            let lineno = line_number_at(code_only, offset);
            match check_preceding_rationale_comment(
                &lines,
                lineno,
                "SAFETY:",
                MIN_SAFETY_COMMENT_BODY_CHARS,
                false,
            ) {
                Ok(()) => {}
                Err(0) => violations.push(format!(
                    "FFI unsafe constitution: {rel_path}:{lineno}: `unsafe {{ ... }}` missing \
                     immediately preceding `// SAFETY:` comment"
                )),
                Err(chars) => violations.push(format!(
                    "FFI unsafe constitution: {rel_path}:{lineno}: `// SAFETY:` rationale too \
                     terse ({chars} < {MIN_SAFETY_COMMENT_BODY_CHARS} chars)"
                )),
            }
        }
    }

    for ext_fn in parsed.extern_c_fns() {
        if !extern_c_body_has_root_guard(
            &parsed.ir,
            &parsed.source,
            ext_fn.body_open_tok,
            ext_fn.body_close_tok,
        ) {
            violations.push(format!(
                "FFI unsafe constitution: {rel_path}:{}: `{}extern \"C\" fn {}` must wrap entire \
                 body at root in `ffi_guard` / `ffi_guard_val` / `catch_unwind`",
                ext_fn.line,
                if ext_fn.is_unsafe { "unsafe " } else { "" },
                ext_fn.name
            ));
        }
    }

    (violations, unsafe_blocks)
}

fn scan_forbidden_unsafe_idents(code: &str, rel: &str, context: &str) -> Vec<String> {
    iter_idents(code)
        .into_iter()
        .filter(|&(_, ident)| ident == "unsafe")
        .map(|(offset, _)| {
            let lineno = line_number_at(code, offset);
            format!("Unsafe constitution: {rel}:{lineno}: `unsafe` is forbidden in {context}")
        })
        .collect()
}

/// Exact-Cap Ratchet helper for numeric security exception ceilings (`actual == cap`).
/// Fails closed both when `actual > cap` (cap exceeded) and when `actual < cap` (stale surplus
/// slack must be tightened immediately).
pub fn audit_numeric_security_exact_cap(
    gate_label: &str,
    metric_label: &str,
    actual: usize,
    cap: usize,
) -> Option<String> {
    if actual > cap {
        Some(format!(
            "{gate_label}: {metric_label} is {actual}, exceeding strict cap ({cap})"
        ))
    } else if actual < cap {
        Some(format!(
            "{gate_label} (Exact-Cap Ratchet): {metric_label} dropped to {actual} below cap \
             ({cap}); tighten cap to {actual} with zero surplus slack"
        ))
    } else {
        None
    }
}

/// Checks `unsafe` constitution for a single workspace crate using the shared [`RepoTree`] cache.
pub fn check_single_crate_unsafe_constitution(
    repo_root: &Path,
    tree: &RepoTree,
    spec: &CrateSpec,
) -> Vec<String> {
    let mut violations = Vec::new();
    if spec.unsafe_policy == UnsafePolicy::AuditedFfi {
        let src_prefix = format!("{}/src", spec.dir);
        let mut total_blocks = 0usize;
        for rel in tree.rs_files_under(&src_prefix) {
            let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
                continue;
            };
            let (file_v, count) = scan_ffi_unsafe_constitution_parsed(&parsed, rel);
            violations.extend(file_v);
            total_blocks += count;
            if spec.dir == "substrate/interpretation/ffi"
                && count > 0
                && !ALLOWED_FFI_UNSAFE_FILES.contains(&rel)
            {
                violations.push(format!(
                    "FFI unsafe constitution: `{rel}` contains {count} `unsafe` block(s) \
                     but is not listed in ALLOWED_FFI_UNSAFE_FILES"
                ));
            }
        }
        if spec.dir == "substrate/interpretation/ffi"
            && let Some(cap_err) = audit_numeric_security_exact_cap(
                "FFI unsafe constitution",
                "total `unsafe` blocks in substrate/interpretation/ffi/src/",
                total_blocks,
                MAX_FFI_UNSAFE_BLOCKS,
            )
        {
            violations.push(cap_err);
        }
    }
    for sub in ["tests", "benches", "examples"] {
        let prefix = format!("{}/{sub}", spec.dir);
        for rel in tree.rs_files_under(&prefix) {
            if ALLOWED_TEST_UNSAFE_FILES.contains(&rel) {
                continue;
            }
            if let Ok(parsed) = tree.parsed_rust(repo_root, rel) {
                violations.extend(scan_forbidden_unsafe_idents(
                    parsed.full_code(),
                    rel,
                    "non-allowlisted test/bench/example files",
                ));
            }
        }
    }
    violations
}

/// Checks `unsafe` constitution across all workspace crates, tests, benches, examples,
/// `archive/eval/candle_eval`, and `fuzz/fuzz_targets` using the shared [`RepoTree`] parse cache.
pub fn check_unsafe_constitution(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();

    for spec in WORKSPACE_CRATES {
        violations.extend(check_single_crate_unsafe_constitution(
            repo_root, tree, spec,
        ));
    }

    for &rel in ISOLATED_FORBID_UNSAFE_ENTRIES {
        let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
            violations.push(format!(
                "Unsafe constitution: missing isolated entry `{rel}`"
            ));
            continue;
        };
        if !has_unconditional_forbid_unsafe_parsed(&parsed) {
            violations.push(format!(
                "Unsafe constitution: `{rel}` must declare unconditional \
                 `#![forbid(unsafe_code)]`"
            ));
        }
    }

    for rel in tree.rs_files_under("examples") {
        if let Ok(parsed) = tree.parsed_rust(repo_root, rel) {
            violations.extend(scan_forbidden_unsafe_idents(
                parsed.full_code(),
                rel,
                "`examples/`",
            ));
        }
    }

    for &iso_dir in ISOLATED_HYGIENE_DIRS {
        for rel in tree.rs_files_under(iso_dir) {
            if let Ok(parsed) = tree.parsed_rust(repo_root, rel) {
                if ALLOWED_FUZZ_UNSAFE_FILES.contains(&rel) {
                    let (fuzz_v, _) = scan_ffi_unsafe_constitution_parsed(&parsed, rel);
                    violations.extend(fuzz_v);
                    continue;
                }
                violations.extend(scan_forbidden_unsafe_idents(
                    parsed.full_code(),
                    rel,
                    &format!("isolated `{iso_dir}`"),
                ));
            }
        }
    }

    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_and_negative_controls_for_unsafe_constitution_and_allow_gate() {
        assert!(!has_unconditional_forbid_unsafe(
            "#[cfg_attr(not(test), forbid(unsafe_code))]\npub fn f() {}\n"
        ));
        assert!(has_unconditional_forbid_unsafe(
            "#![forbid(unsafe_code)]\npub fn f() {}\n"
        ));

        let bad_ffi = concat!(
            "#[allow(unsafe_code)]\n",
            "pub unsafe extern \"C\" fn leaky(p: *const u32) -> u32 {\n",
            "    // SAFETY: ok\n",
            "    let _ = unsafe { core::mem::transmute::<u32, i32>(*p) };\n",
            "    let _ = p as *const u8 as *mut u8;\n",
            "    0\n",
            "}\n",
        );
        let (ffi_hits, count) =
            scan_ffi_unsafe_constitution(bad_ffi, "substrate/interpretation/ffi/src/bad.rs");
        assert_eq!(count, 1);
        assert!(ffi_hits.iter().any(|v| v.contains("transmute")));
        assert!(ffi_hits.iter().any(|v| v.contains("too terse")));
        assert!(ffi_hits.iter().any(|v| v.contains("*const` to `*mut`")));
        assert!(ffi_hits.iter().any(|v| v.contains("catch_unwind")));

        let good_ffi = concat!(
            "#[allow(unsafe_code)]\n",
            "pub unsafe extern \"C\" fn safe_api(p: *const u32) -> u32 {\n",
            "    ffi_guard(|| {\n",
            "        // SAFETY: Non-null, aligned pointer verified above before read.\n",
            "        unsafe { *p }\n",
            "    })\n",
            "}\n",
        );
        let (ok_hits, ok_count) =
            scan_ffi_unsafe_constitution(good_ffi, "substrate/interpretation/ffi/src/ok.rs");
        assert_eq!(ok_count, 1);
        assert!(ok_hits.is_empty(), "unexpected FFI hits: {ok_hits:?}");

        let bad_allow = "#[allow(dead_code)]\n#[expect(unused)]\npub fn f() {}\n";
        assert_eq!(
            scan_disallowed_allow_or_expect(
                bad_allow,
                "substrate/abstraction/core/src/a.rs",
                false
            )
            .len(),
            2
        );
        let ffi_item_allow = "#[allow(unsafe_code)]\npub unsafe fn f() {}\n";
        assert!(
            scan_disallowed_allow_or_expect(
                ffi_item_allow,
                "substrate/interpretation/ffi/src/lib.rs",
                true
            )
            .is_empty()
        );
        assert_eq!(
            scan_disallowed_allow_or_expect(
                ffi_item_allow,
                "substrate/abstraction/core/src/lib.rs",
                false
            )
            .len(),
            1
        );
    }
}
