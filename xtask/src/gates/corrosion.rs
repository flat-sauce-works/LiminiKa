// name: xtask/src/gates/corrosion.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Long-term corrosion prevention, `unsafe` constitution, offline `INV-03` frozen archive SHA-256
//! integrity, isolated crate hygiene, public doc terminology/tone, and multi-workspace metadata &
//! CI parity gates driven strictly by [`crate::envelope`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::envelope::{
    ADAPTER_FORBIDDEN_MODEL_TOKENS, ALLOWED_FFI_UNSAFE_FILES, ALLOWED_TEST_UNSAFE_FILES,
    CANONICAL_SPDX_TOKEN, CI_WORKFLOW_REL_PATH, COMPANION_FORBIDDEN_EXACT_WORDS,
    FFI_FORBIDDEN_PRIMITIVES, FROZEN_ARCHIVE_PATHS, FROZEN_ARCHIVE_SHA256_MANIFEST,
    ISOLATED_FORBID_UNSAFE_ENTRIES, ISOLATED_HYGIENE_DIRS, ISOLATED_MANIFEST_PATHS,
    LIB_STDOUT_MACROS, MAX_FFI_UNSAFE_BLOCKS, MAX_LINE_COLS, MAX_PROD_LOC_PER_FILE,
    MIN_SAFETY_COMMENT_BODY_CHARS, NONDETERMINISTIC_API_IDENTS, PROD_PANIC_MACROS,
    PROD_PANIC_METHODS, PUBLIC_DOC_EXCLAMATION_ALLOWLIST, PUBLIC_DOC_FORBIDDEN_TOKENS,
    PUBLIC_DOC_HYPE_WORDS, PUBLIC_DOC_ROOT_FILES, REQUIRED_WORKSPACE_EDITION,
    REQUIRED_WORKSPACE_LICENSE, REQUIRED_WORKSPACE_MSRV, REQUIRED_WORKSPACE_RESOLVER, UnsafePolicy,
    WORKSPACE_CRATES, WorkspaceTier,
};
use crate::gates::purity::scan_raw_cjk_in_source;
use crate::scanner::{
    blank_cfg_test_modules, extract_non_test_code, is_test_path, iter_idents, line_number_at,
    parse_ci_job_blocks, read_ident, read_workspace_version, rel_posix, sha256_hex, skip_ws,
    strip_cfg_test_tail, strip_comments_and_literals_preserve_tests, strip_comments_preserve_lines,
    strip_hash_comments, walk_rs_files,
};

fn collect_all_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_all_files(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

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

/// Verifies that `raw_source` declares an unconditional top-level `#![forbid(unsafe_code)]`
/// (not wrapped in `cfg_attr` and not commented out).
pub fn has_unconditional_forbid_unsafe(raw_source: &str) -> bool {
    let code_only = extract_non_test_code(raw_source);
    for (_, is_inner, compact) in iter_all_attributes(&code_only) {
        if is_inner && compact == "[forbid(unsafe_code)]" {
            return true;
        }
    }
    false
}

fn iter_all_attributes(code: &str) -> Vec<(usize, bool, String)> {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        if bytes[i] == b'#' {
            let mut j = i + 1;
            let mut is_inner = false;
            if j < n && bytes[j] == b'!' {
                is_inner = true;
                j += 1;
            }
            j = skip_ws(bytes, j);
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
                let compact: String = code[j..k]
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
pub fn scan_ffi_unsafe_constitution(raw_source: &str, rel_path: &str) -> (Vec<String>, usize) {
    let mut violations = Vec::new();
    let code_only = extract_non_test_code(raw_source);
    let prod_text = blank_cfg_test_modules(raw_source);
    let lines: Vec<&str> = prod_text.lines().collect();

    for (offset, ident) in iter_idents(&code_only) {
        if FFI_FORBIDDEN_PRIMITIVES.contains(&ident) {
            let lineno = line_number_at(&code_only, offset);
            violations.push(format!(
                "FFI unsafe constitution: {rel_path}:{lineno}: forbidden primitive `{ident}`"
            ));
        }
    }

    for (idx, line) in code_only.lines().enumerate() {
        if line.contains("as *mut") && line.contains("*const") {
            violations.push(format!(
                "FFI unsafe constitution: {rel_path}:{}: disallowed `*const` to `*mut` cast",
                idx + 1
            ));
        }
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
            continue;
        }

        // Check every `pub unsafe extern "C" fn` body contains `ffi_guard` or `catch_unwind`.
        if let Some((next_kw, after_ext)) = read_ident(&code_only, after_ws)
            && next_kw == "extern"
        {
            let before = code_only[..offset].trim_end();
            if before.ends_with("pub") {
                let mut pos = after_ext;
                while pos < code_bytes.len() && code_bytes[pos] != b'{' {
                    pos += 1;
                }
                if pos < code_bytes.len() {
                    let body_start = pos;
                    let mut depth = 0usize;
                    while pos < code_bytes.len() {
                        if code_bytes[pos] == b'{' {
                            depth += 1;
                        } else if code_bytes[pos] == b'}' {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                pos += 1;
                                break;
                            }
                        }
                        pos += 1;
                    }
                    let body = &code_only[body_start..pos];
                    if !body.contains("ffi_guard") && !body.contains("catch_unwind") {
                        let lineno = line_number_at(&code_only, offset);
                        violations.push(format!(
                            "FFI unsafe constitution: {rel_path}:{lineno}: `pub unsafe extern` \
                             export must wrap body in `ffi_guard` / `catch_unwind`"
                        ));
                    }
                }
            }
        }
    }

    (violations, unsafe_blocks)
}

/// Checks `unsafe` constitution across all workspace crates, tests, benches, `eval/candle_eval`,
/// and `fuzz/fuzz_targets`.
pub fn check_unsafe_constitution(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();

    // 1. Unconditional `#![forbid(unsafe_code)]` on all non-FFI workspace + isolated entries.
    for spec in WORKSPACE_CRATES {
        if spec.unsafe_policy != UnsafePolicy::Forbid {
            continue;
        }
        let mut entries = Vec::new();
        if spec.has_lib {
            entries.push(format!("{}/src/lib.rs", spec.dir));
        }
        if spec.has_bin {
            entries.push(format!("{}/src/main.rs", spec.dir));
        }
        for rel in entries {
            let Ok(raw) = fs::read_to_string(repo_root.join(&rel)) else {
                continue;
            };
            if !has_unconditional_forbid_unsafe(&raw) {
                violations.push(format!(
                    "Unsafe constitution: `{rel}` must declare unconditional \
                     `#![forbid(unsafe_code)]`"
                ));
            }
        }
    }
    for &rel in ISOLATED_FORBID_UNSAFE_ENTRIES {
        let path = repo_root.join(rel);
        let Ok(raw) = fs::read_to_string(&path) else {
            violations.push(format!(
                "Unsafe constitution: missing isolated entry `{rel}`"
            ));
            continue;
        };
        if !has_unconditional_forbid_unsafe(&raw) {
            violations.push(format!(
                "Unsafe constitution: `{rel}` must declare unconditional \
                 `#![forbid(unsafe_code)]`"
            ));
        }
    }

    // 2. Forbid `unsafe` in all non-allowlisted tests/, benches/, eval/, and fuzz/.
    for spec in WORKSPACE_CRATES {
        for sub in ["tests", "benches"] {
            let dir = repo_root.join(spec.dir).join(sub);
            if !dir.is_dir() {
                continue;
            }
            for rs_file in walk_rs_files(&dir) {
                let rel = rel_posix(repo_root, &rs_file);
                if ALLOWED_TEST_UNSAFE_FILES.contains(&rel.as_str()) {
                    continue;
                }
                if let Ok(raw) = fs::read_to_string(&rs_file) {
                    let code = strip_comments_and_literals_preserve_tests(&raw);
                    for (offset, ident) in iter_idents(&code) {
                        if ident == "unsafe" {
                            let lineno = line_number_at(&code, offset);
                            violations.push(format!(
                                "Unsafe constitution: {rel}:{lineno}: `unsafe` is forbidden in \
                                 non-allowlisted test/bench files"
                            ));
                        }
                    }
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
            if let Ok(raw) = fs::read_to_string(&rs_file) {
                let code = strip_comments_and_literals_preserve_tests(&raw);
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

    // 3. Strict FFI constitution (allowlisted files, block ceiling, SAFETY body, primitives,
    //    catch_unwind on every `pub unsafe extern "C" fn`).
    let ffi_src = repo_root.join("crates/ffi/src");
    if ffi_src.is_dir() {
        let mut total_ffi_unsafe_blocks = 0usize;
        for rs_file in walk_rs_files(&ffi_src) {
            let rel = rel_posix(repo_root, &rs_file);
            let Ok(raw) = fs::read_to_string(&rs_file) else {
                continue;
            };
            let (file_v, count) = scan_ffi_unsafe_constitution(&raw, &rel);
            violations.extend(file_v);
            total_ffi_unsafe_blocks += count;
            if count > 0 && !ALLOWED_FFI_UNSAFE_FILES.contains(&rel.as_str()) {
                violations.push(format!(
                    "FFI unsafe constitution: `{rel}` contains {count} `unsafe` block(s) but is \
                     not listed in ALLOWED_FFI_UNSAFE_FILES"
                ));
            }
        }
        if total_ffi_unsafe_blocks > MAX_FFI_UNSAFE_BLOCKS {
            violations.push(format!(
                "FFI unsafe constitution: total `unsafe` blocks in crates/ffi/src/ is \
                 {total_ffi_unsafe_blocks}, exceeding MAX_FFI_UNSAFE_BLOCKS ({MAX_FFI_UNSAFE_BLOCKS})"
            ));
        }
    }

    violations
}

/// Scans production source for non-deterministic stdlib APIs (`HashMap`, `HashSet`, `SystemTime`,
/// `Instant`, `std::env`).
pub fn scan_nondeterministic_apis(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code = extract_non_test_code(raw_source);
    let mut violations = Vec::new();
    for (offset, ident) in iter_idents(&code) {
        if NONDETERMINISTIC_API_IDENTS.contains(&ident) {
            let lineno = line_number_at(&code, offset);
            violations.push(format!(
                "Determinism gate: {rel_path}:{lineno}: non-deterministic API `{ident}` is \
                 forbidden in pure core/projection production code"
            ));
        }
    }
    let bytes = code.as_bytes();
    for (offset, ident) in iter_idents(&code) {
        if ident == "std" {
            let mut pos = skip_ws(bytes, offset + ident.len());
            if pos + 1 < bytes.len() && bytes[pos] == b':' && bytes[pos + 1] == b':' {
                pos = skip_ws(bytes, pos + 2);
                if let Some((next, _)) = read_ident(&code, pos)
                    && next == "env"
                {
                    let lineno = line_number_at(&code, offset);
                    violations.push(format!(
                        "Determinism gate: {rel_path}:{lineno}: `std::env` is forbidden in pure \
                         core/projection production code"
                    ));
                }
            }
        }
    }
    violations
}

/// Scans non-test production source for panic sources (`.unwrap(`, `.unwrap_unchecked(`,
/// `.expect(`, `panic!(`, `todo!(`, `unimplemented!(`).
pub fn scan_prod_panic_sources(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code = extract_non_test_code(raw_source);
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut violations = Vec::new();
    for (offset, ident) in iter_idents(&code) {
        let after = skip_ws(bytes, offset + ident.len());
        if PROD_PANIC_MACROS.contains(&ident) && bytes.get(after) == Some(&b'!') {
            let lineno = line_number_at(&code, offset);
            violations.push(format!(
                "Panic-free gate: {rel_path}:{lineno}: `{ident}!` is forbidden in production code"
            ));
        } else if PROD_PANIC_METHODS.contains(&ident) && bytes.get(after) == Some(&b'(') {
            let mut before = offset;
            while before > 0 && bytes[before - 1].is_ascii_whitespace() {
                before -= 1;
            }
            if before > 0 && bytes[before - 1] == b'.' {
                let lineno = line_number_at(&code, offset);
                violations.push(format!(
                    "Panic-free gate: {rel_path}:{lineno}: `.{ident}()` is forbidden in \
                     production code"
                ));
            }
        }
    }
    let _ = n;
    violations
}

/// Scans non-test library production source for stdout/stderr debug macros (`println!`, `eprintln!`,
/// `print!`, `eprint!`, `dbg!`).
pub fn scan_lib_stdout_macros(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code = extract_non_test_code(raw_source);
    let bytes = code.as_bytes();
    let mut violations = Vec::new();
    for (offset, ident) in iter_idents(&code) {
        if LIB_STDOUT_MACROS.contains(&ident) {
            let after = skip_ws(bytes, offset + ident.len());
            if bytes.get(after) == Some(&b'!') {
                let lineno = line_number_at(&code, offset);
                violations.push(format!(
                    "Library stdout gate: {rel_path}:{lineno}: `{ident}!` is forbidden in library \
                     production code"
                ));
            }
        }
    }
    violations
}

/// Rejects `#[derive(...Debug...)]` on any `struct`/`enum` whose body holds a `Zeroizing` member.
pub fn scan_secret_debug_derives(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code = extract_non_test_code(raw_source);
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut violations = Vec::new();

    for (offset, is_inner, compact) in iter_all_attributes(&code) {
        if is_inner || !compact.starts_with("[derive(") || !compact.contains("Debug") {
            continue;
        }
        // Walk forward from the end of this attribute to the attached `struct`/`enum` body.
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
            if let Some((ident, next)) = read_ident(&code, pos) {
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
            let lineno = line_number_at(&code, offset);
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
pub fn scan_adapter_model_hardcoding(raw_source: &str, rel_path: &str) -> Vec<String> {
    let prod = blank_cfg_test_modules(raw_source);
    let no_comments = strip_comments_preserve_lines(&prod);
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

fn contains_ascii_word_or_token(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(needle) {
        let pos = start + rel;
        let end = pos + needle.len();
        let left_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

/// Enforces LF, two-line SPDX header, `<= 120` cols, `< 2,000` prod LOC, zero raw CJK, and zero
/// `#[allow(...)]`/`#[expect(...)]` across isolated `eval/candle_eval/src/` and
/// `fuzz/fuzz_targets/`.
pub fn check_isolated_crate_hygiene(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    for &iso_dir in ISOLATED_HYGIENE_DIRS {
        let dir = repo_root.join(iso_dir);
        if !dir.is_dir() {
            continue;
        }
        for rs_file in walk_rs_files(&dir) {
            let rel = rel_posix(repo_root, &rs_file);
            let Ok(raw) = fs::read_to_string(&rs_file) else {
                violations.push(format!("Isolated hygiene gate: failed to read `{rel}`"));
                continue;
            };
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
            violations.extend(scan_raw_cjk_in_source(&raw, &rel));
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
            violations.extend(scan_disallowed_allow_or_expect(&raw, &rel, false));
        }
    }
    violations
}

/// Runs long-term corrosion gates across workspace crates: non-determinism, production panics,
/// library stdout/stderr leaks, secret `#[derive(Debug)]`, global `#[allow/expect]`, and adapter
/// model hardcoding.
pub fn check_long_term_corrosion(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    for spec in WORKSPACE_CRATES {
        let crate_root = repo_root.join(spec.dir);
        if !crate_root.is_dir() {
            continue;
        }
        for rs_file in walk_rs_files(&crate_root) {
            let rel = rel_posix(repo_root, &rs_file);
            let Ok(raw) = fs::read_to_string(&rs_file) else {
                continue;
            };
            let is_test = is_test_path(repo_root, &rs_file);
            let allow_ffi_unsafe_attr = ALLOWED_FFI_UNSAFE_FILES.contains(&rel.as_str());
            if spec.tier != WorkspaceTier::Tooling || !is_test {
                // `xtask/src/gates/mod.rs` and `corrosion.rs` hold `#[allow(...)]` inside string
                // literals only (stripped before scanning), so global check runs uniformly!
                violations.extend(scan_disallowed_allow_or_expect(
                    &raw,
                    &rel,
                    allow_ffi_unsafe_attr && !is_test,
                ));
            }
            if is_test || spec.tier == WorkspaceTier::Tooling {
                continue;
            }
            if spec.zero_external_deps_transitive {
                violations.extend(scan_nondeterministic_apis(&raw, &rel));
            }
            violations.extend(scan_prod_panic_sources(&raw, &rel));
            if !spec.has_bin {
                violations.extend(scan_lib_stdout_macros(&raw, &rel));
            }
            violations.extend(scan_secret_debug_derives(&raw, &rel));
            if spec.tier == WorkspaceTier::Adapter {
                violations.extend(scan_adapter_model_hardcoding(&raw, &rel));
            }
        }
    }
    violations
}

fn strip_inline_backticks(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_tick = false;
    for ch in line.chars() {
        if ch == '`' {
            in_tick = !in_tick;
            out.push(' ');
        } else if !in_tick {
            out.push(ch);
        }
    }
    out
}

fn strip_markdown_link_urls(line: &str) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b']' && i + 1 < bytes.len() && bytes[i + 1] == b'(' {
            out.push(']');
            i += 2;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                match bytes[i] {
                    b'(' => depth += 1,
                    b')' => depth -= 1,
                    _ => {}
                }
                i += 1;
            }
        } else {
            let ch = line[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn contains_internal_step_label(line: &str) -> bool {
    let bytes = line.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = line[pos..].find("Step ") {
        let start = pos + rel;
        let left_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let after = start + 5;
        if left_ok && after < bytes.len() && bytes[after].is_ascii_digit() {
            let next = after + 1;
            if next < bytes.len() && matches!(bytes[next], b'A'..=b'D') {
                let end = next + 1;
                if end == bytes.len() || !bytes[end].is_ascii_alphanumeric() {
                    return true;
                }
            }
        }
        pos = start + 5;
    }
    false
}

/// Scans public Markdown prose (skipping fenced code blocks and inline backticks) for forbidden
/// terminology, companion-app vocabulary, internal step labels, promotional hype, and unescaped `!`.
pub fn scan_public_doc_prose(raw_md: &str, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let mut in_fence = false;

    for (idx, raw_line) in raw_md.lines().enumerate() {
        let trimmed = raw_line.trim_start();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let lineno = idx + 1;
        let prose = strip_inline_backticks(raw_line);
        let lower = prose.to_ascii_lowercase();

        for &tok in PUBLIC_DOC_FORBIDDEN_TOKENS {
            if contains_ascii_word_or_token(&lower, tok) {
                violations.push(format!(
                    "Public doc terminology gate: {rel_path}:{lineno}: forbidden term `{tok}`"
                ));
            }
        }
        for &exact in COMPANION_FORBIDDEN_EXACT_WORDS {
            if contains_ascii_word_or_token(&prose, exact) {
                violations.push(format!(
                    "Public doc terminology gate: {rel_path}:{lineno}: companion-only term `{exact}`"
                ));
            }
        }
        if contains_internal_step_label(&prose) {
            violations.push(format!(
                "Public doc terminology gate: {rel_path}:{lineno}: internal step label (`Step 0A..1C`) \
                 is forbidden in public docs"
            ));
        }
        for &hype in PUBLIC_DOC_HYPE_WORDS {
            if contains_ascii_word_or_token(&lower, hype) {
                violations.push(format!(
                    "Public doc tone gate: {rel_path}:{lineno}: promotional hype word `{hype}`"
                ));
            }
        }

        // Calm tone check: disallow prose exclamation marks outside allowlisted proper nouns,
        // GitHub callouts (`> [!NOTE]`), Rust inner attributes (`#![...]`), image links `![`,
        // and URLs inside Markdown link targets `](...)`.
        let mut cleaned = strip_markdown_link_urls(&prose);
        for &allowed in PUBLIC_DOC_EXCLAMATION_ALLOWLIST {
            cleaned = cleaned.replace(allowed, "");
        }
        cleaned = cleaned.replace("#![", "");
        cleaned = cleaned.replace("![", "");
        cleaned = cleaned.replace("[!NOTE]", "");
        cleaned = cleaned.replace("[!TIP]", "");
        cleaned = cleaned.replace("[!IMPORTANT]", "");
        cleaned = cleaned.replace("[!WARNING]", "");
        cleaned = cleaned.replace("[!CAUTION]", "");
        if cleaned.contains('!') {
            violations.push(format!(
                "Public doc tone gate: {rel_path}:{lineno}: exclamation mark `!` is forbidden in \
                 calm technical prose"
            ));
        }
    }

    violations
}

/// Checks all public Markdown docs (excluding frozen `docs/paper/`) for terminology and calm tone.
pub fn check_public_docs_terminology_and_tone(repo_root: &Path) -> Vec<String> {
    let mut md_files = Vec::new();
    for &rel in PUBLIC_DOC_ROOT_FILES {
        let p = repo_root.join(rel);
        if p.is_file() {
            md_files.push(p);
        }
    }
    let docs_dir = repo_root.join("docs");
    if docs_dir.is_dir() {
        let mut all_docs = Vec::new();
        collect_all_files(&docs_dir, &mut all_docs);
        for p in all_docs {
            let rel = rel_posix(repo_root, &p);
            if rel.starts_with("docs/paper/") {
                continue;
            }
            if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("md")) {
                md_files.push(p);
            }
        }
    }
    md_files.sort_by_key(|p| rel_posix(repo_root, p));

    let mut violations = Vec::new();
    for p in md_files {
        let rel = rel_posix(repo_root, &p);
        let Ok(raw) = fs::read_to_string(&p) else {
            violations.push(format!("Public doc gate: failed to read `{rel}`"));
            continue;
        };
        violations.extend(scan_public_doc_prose(&raw, &rel));
    }
    violations
}

fn parse_toml_section_value(text: &str, target_section: &str, key: &str) -> Option<String> {
    let mut section = String::new();
    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        if section == target_section
            && let Some((lhs, rhs)) = line.split_once('=')
            && lhs.trim() == key
            && let Some(inner) = rhs
                .trim()
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
        {
            return Some(inner.to_string());
        }
    }
    None
}

/// Audits CI YAML for 40-char lowercase hex SHA pinning on every `uses:`, `persist-credentials:
/// false` on every `actions/checkout`, and full `no_std` / `wasm32` crate list parity with
/// [`WORKSPACE_CRATES`].
pub fn audit_ci_yaml_pins_and_matrix(ci_yaml: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let lines: Vec<&str> = ci_yaml.lines().collect();

    for (idx, raw_line) in lines.iter().enumerate() {
        let stripped = strip_hash_comments(raw_line);
        let trimmed = stripped.trim();
        let Some(after_uses) = trimmed
            .strip_prefix("uses:")
            .or_else(|| trimmed.strip_prefix("- uses:"))
        else {
            continue;
        };
        let target = after_uses.trim();
        if target.starts_with("./") {
            continue;
        }
        let lineno = idx + 1;
        let Some((_, sha)) = target.split_once('@') else {
            violations.push(format!(
                "CI pinning gate: {CI_WORKFLOW_REL_PATH}:{lineno}: unpinned action `{target}`"
            ));
            continue;
        };
        let valid_sha = sha.len() == 40
            && sha
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        if !valid_sha {
            violations.push(format!(
                "CI pinning gate: {CI_WORKFLOW_REL_PATH}:{lineno}: action `{target}` is not pinned \
                 to a 40-char lowercase hex SHA"
            ));
        }

        if target.starts_with("actions/checkout@") {
            let mut has_persist_false = false;
            for next_line in lines.iter().skip(idx + 1).take(6) {
                let nt = strip_hash_comments(next_line);
                let ntrim = nt.trim();
                if ntrim.starts_with("- ") {
                    break;
                }
                if ntrim == "persist-credentials: false" {
                    has_persist_false = true;
                    break;
                }
            }
            if !has_persist_false {
                violations.push(format!(
                    "CI security gate: {CI_WORKFLOW_REL_PATH}:{lineno}: `actions/checkout` must \
                     set `persist-credentials: false`"
                ));
            }
        }
    }

    let jobs = parse_ci_job_blocks(ci_yaml);
    if let Some(rust_block) = jobs.get("rust-check-matrix") {
        let active = strip_hash_comments(rust_block);
        for spec in WORKSPACE_CRATES {
            if spec.no_std {
                let needle = format!("-p {} --no-default-features", spec.pkg_name);
                if !active.contains(&needle) {
                    violations.push(format!(
                        "CI parity gate: `rust-check-matrix` missing `#![no_std]` check `{needle}`"
                    ));
                }
            }
            if spec.wasm_compatible {
                let needle = format!("--target wasm32-unknown-unknown -p {}", spec.pkg_name);
                if !active.contains(&needle) {
                    violations.push(format!(
                        "CI parity gate: `rust-check-matrix` missing `wasm32` check `{needle}`"
                    ));
                }
            }
        }
    }
    if let Some(msrv_block) = jobs.get("msrv-check") {
        let active = strip_hash_comments(msrv_block);
        for spec in WORKSPACE_CRATES.iter().filter(|c| c.no_std) {
            let needle = format!("-p {} --no-default-features", spec.pkg_name);
            if !active.contains(&needle) {
                violations.push(format!(
                    "CI parity gate: `msrv-check` missing `#![no_std]` check `{needle}`"
                ));
            }
        }
    }

    violations
}

/// Checks multi-workspace `Cargo.toml` metadata parity (version, edition, MSRV, license, resolver)
/// and `.github/workflows/ci.yml` SHA pinning + `no_std`/`wasm32` crate list parity.
pub fn check_workspace_metadata_and_ci_parity(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    let root_ver = read_workspace_version(repo_root);
    let root_toml_path = repo_root.join("Cargo.toml");
    if let Ok(root_toml) = fs::read_to_string(&root_toml_path) {
        let checks = [
            ("workspace", "resolver", REQUIRED_WORKSPACE_RESOLVER),
            ("workspace.package", "edition", REQUIRED_WORKSPACE_EDITION),
            ("workspace.package", "rust-version", REQUIRED_WORKSPACE_MSRV),
            ("workspace.package", "license", REQUIRED_WORKSPACE_LICENSE),
        ];
        for (sec, key, want) in checks {
            let got = parse_toml_section_value(&root_toml, sec, key);
            if got.as_deref() != Some(want) {
                violations.push(format!(
                    "Metadata parity gate: Cargo.toml [{sec}].{key} expected `{want}`, got `{got:?}`"
                ));
            }
        }
    } else {
        violations.push("Metadata parity gate: missing root Cargo.toml".to_string());
    }

    for &manifest_rel in ISOLATED_MANIFEST_PATHS {
        let path = repo_root.join(manifest_rel);
        let Ok(text) = fs::read_to_string(&path) else {
            violations.push(format!("Metadata parity gate: missing `{manifest_rel}`"));
            continue;
        };
        let checks = [
            ("package", "version", root_ver.as_str()),
            ("package", "edition", REQUIRED_WORKSPACE_EDITION),
            ("package", "rust-version", REQUIRED_WORKSPACE_MSRV),
            ("package", "license", REQUIRED_WORKSPACE_LICENSE),
            ("workspace", "resolver", REQUIRED_WORKSPACE_RESOLVER),
        ];
        for (sec, key, want) in checks {
            let got = parse_toml_section_value(&text, sec, key);
            if got.as_deref() != Some(want) {
                violations.push(format!(
                    "Metadata parity gate: {manifest_rel} [{sec}].{key} expected `{want}`, got `{got:?}`"
                ));
            }
        }
    }

    let ci_path = repo_root.join(CI_WORKFLOW_REL_PATH);
    if let Ok(ci_yaml) = fs::read_to_string(&ci_path) {
        violations.extend(audit_ci_yaml_pins_and_matrix(&ci_yaml));
    } else {
        violations.push(format!("CI parity gate: missing `{CI_WORKFLOW_REL_PATH}`"));
    }

    violations
}

/// Runs all long-term corrosion, `unsafe` constitution, offline `INV-03`, isolated hygiene,
/// public doc, and CI/metadata parity gates.
pub fn run_corrosion_and_constitution_checks(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    violations.extend(check_frozen_archive_integrity(repo_root));
    violations.extend(check_unsafe_constitution(repo_root));
    violations.extend(check_isolated_crate_hygiene(repo_root));
    violations.extend(check_long_term_corrosion(repo_root));
    violations.extend(check_public_docs_terminology_and_tone(repo_root));
    violations.extend(check_workspace_metadata_and_ci_parity(repo_root));
    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_and_negative_controls_for_unsafe_constitution_and_allow_gate() {
        // Positive controls: conditional forbid, terse SAFETY, transmute, missing catch_unwind.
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

        // Global allow/expect gate: rejects dead_code/warnings everywhere, permits item unsafe_code
        // ONLY when `allow_item_unsafe_code == true`.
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
    fn positive_and_negative_controls_for_public_doc_terminology_and_tone() {
        let bad_md = concat!(
            "Our Oracle uses Spine and Ego with a zero-knob revolutionary design!\n",
            "See SKILL.md from Step 1B for MonitorKernelAccess.\n",
        );
        let hits = scan_public_doc_prose(bad_md, "docs/bad.md");
        assert!(hits.iter().any(|v| v.contains("oracle")));
        assert!(hits.iter().any(|v| v.contains("Spine")));
        assert!(hits.iter().any(|v| v.contains("Ego")));
        assert!(hits.iter().any(|v| v.contains("zero-knob")));
        assert!(hits.iter().any(|v| v.contains("revolutionary")));
        assert!(hits.iter().any(|v| v.contains("skill.md")));
        assert!(hits.iter().any(|v| v.contains("Step 0A..1C")));
        assert!(hits.iter().any(|v| v.contains("exclamation mark")));

        let clean_md = concat!(
            "> [!NOTE]\n",
            "> Verified `#![no_std]` and `#![forbid(unsafe_code)]` with LMNK magic bytes.\n",
            "[![Core: no_std](https://img.shields.io/badge/Core-%23!%5Bno__std%5D-blue.svg)](#arch)\n",
            "Inspired by *Doki Doki Literature Club!*.\n",
            "```rust\n// Inside code fence: Oracle! Spine! Step 1B!\n```\n",
        );
        let ok_hits = scan_public_doc_prose(clean_md, "docs/ok.md");
        assert!(ok_hits.is_empty(), "unexpected doc hits: {ok_hits:?}");
    }

    #[test]
    fn positive_and_negative_controls_for_frozen_sha256_and_metadata_gates() {
        // FIPS 180-4 SHA-256 test vectors.
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        // Positive control for CI pin + persist-credentials + wasm/no_std parity.
        let bad_ci = concat!(
            "jobs:\n",
            "  rust-check-matrix:\n",
            "    steps:\n",
            "      - uses: actions/checkout@v4\n",
            "      - run: echo missing checks\n",
            "  msrv-check:\n",
            "    steps:\n",
            "      - run: echo missing\n",
        );
        let ci_hits = audit_ci_yaml_pins_and_matrix(bad_ci);
        assert!(
            ci_hits
                .iter()
                .any(|v| v.contains("40-char lowercase hex SHA"))
        );
        assert!(
            ci_hits
                .iter()
                .any(|v| v.contains("persist-credentials: false"))
        );
        assert!(ci_hits.iter().any(|v| v.contains("wasm32")));
        assert!(ci_hits.iter().any(|v| v.contains("#![no_std]")));
    }
}
