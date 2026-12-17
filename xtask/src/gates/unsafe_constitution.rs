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
    RepoTree, RustIr, iter_all_attributes, iter_idents, line_number_at, rel_posix, skip_ws,
    strip_comments_and_literals_preserve_tests, walk_rs_files,
};

/// Verifies that `ir` declares an unconditional crate-top `#![forbid(unsafe_code)]` before the
/// first non-attribute item (rejecting `cfg_attr`, comments, and nested modules).
pub fn has_unconditional_forbid_unsafe_ir(ir: &RustIr, raw_source: &str) -> bool {
    ir.top_level_inner_attrs(raw_source)
        .iter()
        .any(|(_, compact)| compact == "[forbid(unsafe_code)]")
}

/// Verifies that `raw_source` declares an unconditional crate-top `#![forbid(unsafe_code)]`
/// before the first non-attribute item (rejecting `cfg_attr`, comments, and nested modules).
#[cfg(test)]
pub fn has_unconditional_forbid_unsafe(raw_source: &str) -> bool {
    let ir = RustIr::parse(raw_source);
    has_unconditional_forbid_unsafe_ir(&ir, raw_source)
}

/// Scans `raw_source` for ANY `allow(...)` or `expect(...)` attribute (outer, inner, or nested in
/// `cfg_attr`). Only outer `#[allow(unsafe_code)]` is permitted when `allow_item_unsafe_code` is
/// `true` (`ALLOWED_FFI_UNSAFE_FILES`).
pub fn scan_disallowed_allow_or_expect(
    raw_source: &str,
    rel_path: &str,
    allow_item_unsafe_code: bool,
) -> Vec<String> {
    let code = strip_comments_and_literals_preserve_tests(raw_source);
    let mut violations = Vec::new();
    for (offset, is_inner, compact) in iter_all_attributes(&code) {
        let Some(inner) = compact.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
            continue;
        };
        if !inner.contains("allow(") && !inner.contains("expect(") {
            continue;
        }
        let is_allowed_ffi_item =
            allow_item_unsafe_code && !is_inner && inner == "allow(unsafe_code)";
        if !is_allowed_ffi_item {
            let lineno = line_number_at(&code, offset);
            let prefix = if is_inner { "#!" } else { "#" };
            violations.push(format!(
                "Allow/expect gate: {rel_path}:{lineno}: disallowed attribute `{prefix}{compact}`"
            ));
        }
    }
    violations
}

/// Audits `crates/ffi/src/` against the strict FFI `unsafe` constitution:
/// - Forbids dangerous primitives (`c_void`, `transmute`, `transmute_copy`, `assume_init`,
///   `cast_mut`) and `*const ... as *mut` casts.
/// - Requires substantive `// SAFETY:` comments (`>= MIN_SAFETY_COMMENT_BODY_CHARS` chars) before
///   every `unsafe { ... }` block.
/// - Requires `ffi_guard` or `catch_unwind` inside every `pub unsafe extern "C" fn` body.
/// - Returns `(violations, unsafe_block_count)`.
#[cfg(test)]
pub fn scan_ffi_unsafe_constitution(raw_source: &str, rel_path: &str) -> (Vec<String>, usize) {
    let ir = RustIr::parse(raw_source);
    scan_ffi_unsafe_constitution_ir(raw_source, &ir, rel_path)
}

pub fn scan_ffi_unsafe_constitution_ir(
    raw_source: &str,
    ir: &RustIr,
    rel_path: &str,
) -> (Vec<String>, usize) {
    let mut violations = Vec::new();
    let code_only = ir.render_code_preserve_lines(raw_source, false, false, true);
    let prod_text = ir.blank_cfg_test_exact(raw_source);
    let lines: Vec<&str> = prod_text.lines().collect();

    for (offset, ident) in iter_idents(&code_only) {
        if FFI_FORBIDDEN_PRIMITIVES.contains(&ident) {
            let lineno = line_number_at(&code_only, offset);
            violations.push(format!(
                "FFI unsafe constitution: {rel_path}:{lineno}: forbidden primitive `{ident}`"
            ));
        }
    }

    for lineno in ir.find_const_to_mut_casts(raw_source) {
        violations.push(format!(
            "FFI unsafe constitution: {rel_path}:{lineno}: disallowed `*const` to `*mut` cast"
        ));
    }

    let code_bytes = code_only.as_bytes();
    let mut unsafe_blocks = 0usize;
    for (offset, ident) in iter_idents(&code_only) {
        if ident != "unsafe" {
            continue;
        }
        let after_ws = skip_ws(code_bytes, offset + ident.len());
        if code_bytes.get(after_ws) == Some(&b'{') {
            unsafe_blocks += 1;
            let lineno = line_number_at(&code_only, offset);
            let idx = lineno - 1;
            let mut safety_body_chars = 0usize;
            let mut found_safety = false;
            let mut back = idx;
            let mut checked = 0usize;
            while back > 0 && checked < 8 {
                back -= 1;
                let prev = lines.get(back).copied().unwrap_or("").trim();
                if prev.starts_with("//")
                    && let Some((_, tail)) = prev.split_once("SAFETY:")
                {
                    found_safety = true;
                    safety_body_chars += tail.chars().filter(|c| !c.is_whitespace()).count();
                    let mut fwd = back + 1;
                    while fwd < idx {
                        let next_l = lines.get(fwd).copied().unwrap_or("").trim();
                        if let Some(rest) = next_l.strip_prefix("//") {
                            safety_body_chars +=
                                rest.chars().filter(|c| !c.is_whitespace()).count();
                            fwd += 1;
                        } else {
                            break;
                        }
                    }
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
            if !found_safety {
                violations.push(format!(
                    "FFI unsafe constitution: {rel_path}:{lineno}: `unsafe {{ ... }}` missing \
                     immediately preceding `// SAFETY:` comment"
                ));
            } else if safety_body_chars < MIN_SAFETY_COMMENT_BODY_CHARS {
                violations.push(format!(
                    "FFI unsafe constitution: {rel_path}:{lineno}: `// SAFETY:` rationale too \
                     terse ({safety_body_chars} < {MIN_SAFETY_COMMENT_BODY_CHARS} chars)"
                ));
            }
        }
    }

    for ext_fn in ir.extract_pub_extern_c_fns(raw_source) {
        if !extern_c_body_has_root_guard(
            ir,
            raw_source,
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

/// Checks `unsafe` constitution for a single workspace crate using the shared [`RepoTree`] cache.
pub fn check_single_crate_unsafe_constitution(
    repo_root: &Path,
    tree: &RepoTree,
    spec: &CrateSpec,
) -> Vec<String> {
    let mut violations = Vec::new();
    if spec.unsafe_policy == UnsafePolicy::Forbid {
        let mut entries = Vec::new();
        if spec.has_lib {
            entries.push(format!("{}/src/lib.rs", spec.dir));
        }
        if spec.has_bin {
            entries.push(format!("{}/src/main.rs", spec.dir));
        }
        for rel in entries {
            let Ok(parsed) = tree.get_or_parse_rs(repo_root, &rel) else {
                continue;
            };
            if !has_unconditional_forbid_unsafe_ir(&parsed.ir, &parsed.source) {
                violations.push(format!(
                    "Unsafe constitution: `{rel}` must declare unconditional \
                     `#![forbid(unsafe_code)]`"
                ));
            }
        }
    } else {
        let src_dir = repo_root.join(spec.dir).join("src");
        if src_dir.is_dir() {
            let mut total_blocks = 0usize;
            for rs_file in walk_rs_files(&src_dir) {
                let rel = rel_posix(repo_root, &rs_file);
                let Ok(parsed) = tree.get_or_parse_rs(repo_root, &rel) else {
                    continue;
                };
                let (file_v, count) =
                    scan_ffi_unsafe_constitution_ir(&parsed.source, &parsed.ir, &rel);
                violations.extend(file_v);
                total_blocks += count;
                if spec.dir == "substrate/interpretation/ffi"
                    && count > 0
                    && !ALLOWED_FFI_UNSAFE_FILES.contains(&rel.as_str())
                {
                    violations.push(format!(
                        "FFI unsafe constitution: `{rel}` contains {count} `unsafe` block(s) \
                         but is not listed in ALLOWED_FFI_UNSAFE_FILES"
                    ));
                }
            }
            if spec.dir == "substrate/interpretation/ffi" && total_blocks > MAX_FFI_UNSAFE_BLOCKS {
                violations.push(format!(
                    "FFI unsafe constitution: total `unsafe` blocks in \
                     substrate/interpretation/ffi/src/ is {total_blocks}, exceeding \
                     MAX_FFI_UNSAFE_BLOCKS ({MAX_FFI_UNSAFE_BLOCKS})"
                ));
            }
        }
    }
    for sub in ["tests", "benches", "examples"] {
        let dir = repo_root.join(spec.dir).join(sub);
        if !dir.is_dir() {
            continue;
        }
        for rs_file in walk_rs_files(&dir) {
            let rel = rel_posix(repo_root, &rs_file);
            if ALLOWED_TEST_UNSAFE_FILES.contains(&rel.as_str()) {
                continue;
            }
            if let Ok(parsed) = tree.get_or_parse_rs(repo_root, &rel) {
                let code = parsed
                    .ir
                    .render_code_preserve_lines(&parsed.source, true, false, true);
                for (offset, ident) in iter_idents(&code) {
                    if ident == "unsafe" {
                        let lineno = line_number_at(&code, offset);
                        violations.push(format!(
                            "Unsafe constitution: {rel}:{lineno}: `unsafe` is forbidden in \
                             non-allowlisted test/bench/example files"
                        ));
                    }
                }
            }
        }
    }
    violations
}

/// Checks `unsafe` constitution across all workspace crates, tests, benches, examples,
/// `eval/candle_eval`, and `fuzz/fuzz_targets` using the shared [`RepoTree`] parse cache.
pub fn check_unsafe_constitution(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();

    for spec in WORKSPACE_CRATES {
        violations.extend(check_single_crate_unsafe_constitution(
            repo_root, tree, spec,
        ));
    }

    for &rel in ISOLATED_FORBID_UNSAFE_ENTRIES {
        let Ok(parsed) = tree.get_or_parse_rs(repo_root, rel) else {
            violations.push(format!(
                "Unsafe constitution: missing isolated entry `{rel}`"
            ));
            continue;
        };
        if !has_unconditional_forbid_unsafe_ir(&parsed.ir, &parsed.source) {
            violations.push(format!(
                "Unsafe constitution: `{rel}` must declare unconditional \
                 `#![forbid(unsafe_code)]`"
            ));
        }
    }

    // Scan root `examples/` for any unauthorized `unsafe` keyword.
    for file in &tree.files {
        let rel = file.rel.as_str();
        if !rel.starts_with("examples/") || !rel.ends_with(".rs") {
            continue;
        }
        if let Ok(parsed) = tree.get_or_parse_rs(repo_root, rel) {
            let code = parsed
                .ir
                .render_code_preserve_lines(&parsed.source, true, false, true);
            for (offset, ident) in iter_idents(&code) {
                if ident == "unsafe" {
                    let lineno = line_number_at(&code, offset);
                    violations.push(format!(
                        "Unsafe constitution: {rel}:{lineno}: `unsafe` is forbidden in `examples/`"
                    ));
                }
            }
        }
    }

    for &iso_dir in ISOLATED_HYGIENE_DIRS {
        let dir = repo_root.join(iso_dir);
        if !dir.is_dir() {
            continue;
        }
        for rs_file in walk_rs_files(&dir) {
            let rel = rel_posix(repo_root, &rs_file);
            if let Ok(parsed) = tree.get_or_parse_rs(repo_root, &rel) {
                if ALLOWED_FUZZ_UNSAFE_FILES.contains(&rel.as_str()) {
                    let (fuzz_v, _) =
                        scan_ffi_unsafe_constitution_ir(&parsed.source, &parsed.ir, &rel);
                    violations.extend(fuzz_v);
                    continue;
                }
                let code = parsed
                    .ir
                    .render_code_preserve_lines(&parsed.source, true, false, true);
                for (offset, ident) in iter_idents(&code) {
                    if ident == "unsafe" {
                        let lineno = line_number_at(&code, offset);
                        violations.push(format!(
                            "Unsafe constitution: {rel}:{lineno}: `unsafe` is forbidden in \
                             isolated `{iso_dir}`"
                        ));
                    }
                }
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
        let (ffi_hits, count) = scan_ffi_unsafe_constitution(bad_ffi, "crates/ffi/src/bad.rs");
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
        let (ok_hits, ok_count) = scan_ffi_unsafe_constitution(good_ffi, "crates/ffi/src/ok.rs");
        assert_eq!(ok_count, 1);
        assert!(ok_hits.is_empty(), "unexpected FFI hits: {ok_hits:?}");

        let bad_allow = "#[allow(dead_code)]\n#[expect(unused)]\npub fn f() {}\n";
        assert_eq!(
            scan_disallowed_allow_or_expect(bad_allow, "crates/core/src/a.rs", false).len(),
            2
        );
        let ffi_item_allow = "#[allow(unsafe_code)]\npub unsafe fn f() {}\n";
        assert!(
            scan_disallowed_allow_or_expect(ffi_item_allow, "crates/ffi/src/lib.rs", true)
                .is_empty()
        );
        assert_eq!(
            scan_disallowed_allow_or_expect(ffi_item_allow, "crates/core/src/lib.rs", false).len(),
            1
        );
    }
}
