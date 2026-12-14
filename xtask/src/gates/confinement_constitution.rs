// name: xtask/src/gates/confinement_constitution.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Static Secret-Confinement Constitution gates (`declassify_constitution` and
//! `NoRawStringInSecurityError`) driven strictly by [`crate::envelope`].
//!
//! 1. **`declassify_constitution`**:
//!    - Locks every production declassification method definition (`expose_confined*`,
//!      `expose_for_local*`, `declassify_*`, `as_wire_bytes`) to `ALLOWED_DECLASSIFY_DEFINITIONS`.
//!    - Locks every production call/reference site of those declassification methods to
//!      `ALLOWED_DECLASSIFY_CALL_FILES`, capped by `MAX_DECLASSIFY_CALLS`, and requires an
//!      immediately preceding substantive `// CONFINEMENT:` rationale comment.
//!    - Forbids `#[derive(Debug/PartialEq/Eq/Hash)]` on any `Confined*`-prefixed struct/enum and
//!      every secret-bearing type registered in `CONFINED_SECRET_TYPE_NAMES`.
//! 2. **`NoRawStringInSecurityError`**:
//!    - Verifies that every `MONITORED_ERROR_ENUMS` entry with `forbid_raw_string == true`
//!      declares strictly zero `String`, `PathBuf`, `OsString`, or `Vec` payload fields.

use std::fs;
use std::path::Path;

use crate::envelope::{
    ALLOWED_DECLASSIFY_CALL_FILES, ALLOWED_DECLASSIFY_DEFINITIONS, CONFINED_FORBIDDEN_DERIVES,
    CONFINED_SECRET_TYPE_NAMES, MAX_DECLASSIFY_CALLS, MIN_CONFINEMENT_COMMENT_BODY_CHARS,
    MONITORED_ERROR_ENUMS, SECURITY_ERROR_FORBIDDEN_FIELD_TYPES, WORKSPACE_CRATES, WorkspaceTier,
};
use crate::scanner::{
    blank_cfg_test_modules, extract_non_test_code, iter_all_attributes, iter_idents,
    line_number_at, read_ident, rel_posix, skip_ws, strip_attributes_preserve_lines, walk_rs_files,
};

fn is_declassify_method_name(ident: &str) -> bool {
    ALLOWED_DECLASSIFY_DEFINITIONS
        .iter()
        .any(|&(_, name)| name == ident)
        || ident.starts_with("expose_confined")
        || ident.starts_with("expose_for_local")
        || ident.starts_with("declassify_")
}

fn is_confined_secret_type(name: &str) -> bool {
    name.starts_with("Confined") || CONFINED_SECRET_TYPE_NAMES.contains(&name)
}

fn has_substantive_confinement_comment(
    lines: &[&str],
    call_line_1based: usize,
) -> Result<(), usize> {
    let idx = call_line_1based.saturating_sub(1);
    let mut body_chars = 0usize;
    let mut found = false;
    let mut back = idx;
    let mut checked = 0usize;
    while back > 0 && checked < 8 {
        back -= 1;
        let prev = lines.get(back).copied().unwrap_or("").trim();
        if prev.starts_with("//")
            && let Some((_, tail)) = prev.split_once("CONFINEMENT:")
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
        if prev.is_empty()
            || prev.starts_with("//")
            || prev.starts_with("#[")
            || prev.ends_with('{')
            || prev.ends_with('(')
            || prev.ends_with('=')
            || prev.starts_with('.')
            || prev.starts_with("let ")
        {
            checked += 1;
            continue;
        }
        break;
    }
    if !found {
        Err(0)
    } else if body_chars < MIN_CONFINEMENT_COMMENT_BODY_CHARS {
        Err(body_chars)
    } else {
        Ok(())
    }
}

/// Scans one production Rust source file against the `declassify_constitution`:
/// - Definition lock (no unauthorized declassification method definitions).
/// - Call/reference lock (allowlisted files only + mandatory `// CONFINEMENT:` rationale).
/// - Forbidden `#[derive(Debug/PartialEq/Eq/Hash)]` on `Confined*` and registered secret types.
///
/// Returns `(violations, declassify_call_count)`.
pub fn scan_declassify_constitution_source(
    raw_source: &str,
    rel_path: &str,
) -> (Vec<String>, usize) {
    let mut violations = Vec::new();
    let code_only = extract_non_test_code(raw_source);
    let prod_text = blank_cfg_test_modules(raw_source);
    let prod_lines: Vec<&str> = prod_text.lines().collect();
    let code_bytes = code_only.as_bytes();
    let idents = iter_idents(&code_only);

    let mut declassify_calls = 0usize;

    // 1. Scan declassification method definitions and call/reference sites.
    for (idx_i, &(offset, ident)) in idents.iter().enumerate() {
        if !is_declassify_method_name(ident) {
            continue;
        }
        let lineno = line_number_at(&code_only, offset);
        let prev_ident = idx_i
            .checked_sub(1)
            .and_then(|p| idents.get(p).map(|t| t.1));
        if prev_ident == Some("fn") {
            let allowed = ALLOWED_DECLASSIFY_DEFINITIONS
                .iter()
                .any(|&(f, m)| f == rel_path && m == ident);
            if !allowed {
                violations.push(format!(
                    "Declassify constitution: {rel_path}:{lineno}: unauthorized declassification \
                     method definition `fn {ident}`"
                ));
            }
            continue;
        }

        // Ignore bare `use` import statements unless actually invoked or referenced as a fn item.
        let line_trim = prod_lines
            .get(lineno.saturating_sub(1))
            .copied()
            .unwrap_or("")
            .trim();
        if line_trim.starts_with("use ") || line_trim.starts_with("pub use ") {
            continue;
        }

        declassify_calls += 1;
        if !ALLOWED_DECLASSIFY_CALL_FILES.contains(&rel_path) {
            violations.push(format!(
                "Declassify constitution: {rel_path}:{lineno}: `{ident}` called outside \
                 ALLOWED_DECLASSIFY_CALL_FILES"
            ));
        }
        match has_substantive_confinement_comment(&prod_lines, lineno) {
            Ok(()) => {}
            Err(0) => {
                violations.push(format!(
                    "Declassify constitution: {rel_path}:{lineno}: `{ident}` call missing \
                     immediately preceding `// CONFINEMENT:` rationale comment"
                ));
            }
            Err(chars) => {
                violations.push(format!(
                    "Declassify constitution: {rel_path}:{lineno}: `// CONFINEMENT:` rationale \
                     too terse ({chars} < {MIN_CONFINEMENT_COMMENT_BODY_CHARS} chars)"
                ));
            }
        }
    }

    // 2. Scan `#[derive(...)]` attributes immediately preceding `Confined*` and registered secret
    //    struct/enum declarations.
    let attrs = iter_all_attributes(&code_only);
    for (idx_i, &(offset, ident)) in idents.iter().enumerate() {
        if ident != "struct" && ident != "enum" {
            continue;
        }
        let Some(&(name_off, type_name)) = idents.get(idx_i + 1) else {
            continue;
        };
        if !is_confined_secret_type(type_name) {
            continue;
        }
        // Locate start of the item header (walking back past visibility modifiers like `pub`).
        let before = &code_only[..offset];
        let trimmed_before = before.trim_end();
        let item_start = if let Some(last_semi_or_brace) = trimmed_before.rfind([';', '}']) {
            last_semi_or_brace + 1
        } else {
            0
        };
        let type_line = line_number_at(&code_only, name_off);
        for &(attr_off, is_inner, ref compact) in &attrs {
            if is_inner || attr_off < item_start || attr_off >= offset {
                continue;
            }
            let Some(inner) = compact
                .strip_prefix("[derive(")
                .and_then(|s| s.strip_suffix(")]"))
            else {
                continue;
            };
            for trait_tok in inner.split(',') {
                let short = trait_tok.rsplit("::").next().unwrap_or(trait_tok);
                if CONFINED_FORBIDDEN_DERIVES.contains(&short) {
                    let attr_line = line_number_at(&code_only, attr_off);
                    violations.push(format!(
                        "Declassify constitution: {rel_path}:{attr_line}: forbidden \
                         `#[derive({short})]` on secret-bearing type `{type_name}` (line \
                         {type_line})"
                    ));
                }
            }
        }
    }

    // Suppress unused variable warning on `code_bytes` if unused by future helpers.
    let _ = code_bytes;
    (violations, declassify_calls)
}

/// Scans `enum <enum_name> { ... }` in `raw_source` for forbidden raw heap string/path/byte-buffer
/// field types (`String`, `PathBuf`, `OsString`, `Vec`).
pub fn scan_no_raw_string_in_security_error(
    raw_source: &str,
    rel_path: &str,
    enum_name: &str,
) -> Vec<String> {
    let mut violations = Vec::new();
    let code = strip_attributes_preserve_lines(&extract_non_test_code(raw_source));
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut pos = 0usize;

    while pos < n {
        let Some((ident, next)) = read_ident(&code, pos) else {
            pos += 1;
            continue;
        };
        if ident == "enum" {
            let name_pos = skip_ws(bytes, next);
            if let Some((found, after_name)) = read_ident(&code, name_pos)
                && found == enum_name
            {
                let mut brace_pos = after_name;
                while brace_pos < n && bytes[brace_pos] != b'{' && bytes[brace_pos] != b';' {
                    brace_pos += 1;
                }
                if brace_pos >= n || bytes[brace_pos] != b'{' {
                    violations.push(format!(
                        "NoRawStringInSecurityError: `{rel_path}` (`{enum_name}`): missing enum \
                         body `{{ ... }}`"
                    ));
                    return violations;
                }
                let body_start = brace_pos + 1;
                let mut i = body_start;
                let mut depth = 1usize;
                while i < n && depth > 0 {
                    if bytes[i] == b'{' {
                        depth += 1;
                    } else if bytes[i] == b'}' {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            break;
                        }
                    }
                    i += 1;
                }
                let body = &code[body_start..i];
                for (rel_off, tok) in iter_idents(body) {
                    if SECURITY_ERROR_FORBIDDEN_FIELD_TYPES.contains(&tok) {
                        let lineno = line_number_at(&code, body_start + rel_off);
                        violations.push(format!(
                            "NoRawStringInSecurityError: {rel_path}:{lineno}: security boundary \
                             error enum `{enum_name}` must not carry raw `{tok}` payload"
                        ));
                    }
                }
                return violations;
            }
        }
        pos = next;
    }

    violations.push(format!(
        "NoRawStringInSecurityError: `{rel_path}`: missing `pub enum {enum_name}` definition"
    ));
    violations
}

/// Runs both `declassify_constitution` and `NoRawStringInSecurityError` across the workspace.
pub fn check_confinement_constitution(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    let mut total_calls = 0usize;

    for spec in WORKSPACE_CRATES {
        if spec.tier == WorkspaceTier::Tooling {
            continue;
        }
        let src_dir = repo_root.join(spec.dir).join("src");
        if !src_dir.is_dir() {
            continue;
        }
        for rs_file in walk_rs_files(&src_dir) {
            let rel = rel_posix(repo_root, &rs_file);
            let Ok(raw) = fs::read_to_string(&rs_file) else {
                continue;
            };
            let (file_v, calls) = scan_declassify_constitution_source(&raw, &rel);
            violations.extend(file_v);
            total_calls += calls;
        }
    }

    if total_calls > MAX_DECLASSIFY_CALLS {
        violations.push(format!(
            "Declassify constitution: total production declassification calls is {total_calls}, \
             exceeding MAX_DECLASSIFY_CALLS ({MAX_DECLASSIFY_CALLS})"
        ));
    }

    for spec in MONITORED_ERROR_ENUMS {
        if !spec.forbid_raw_string {
            continue;
        }
        match fs::read_to_string(repo_root.join(spec.file)) {
            Ok(raw) => {
                violations.extend(scan_no_raw_string_in_security_error(
                    &raw,
                    spec.file,
                    spec.enum_name,
                ));
            }
            Err(e) => violations.push(format!(
                "NoRawStringInSecurityError: failed to read `{}`: {e}",
                spec.file
            )),
        }
    }

    violations
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envelope::LEGACY_R2_THIN_SHELL_RANK0_EXCEPTIONS;

    #[test]
    fn positive_and_negative_controls_for_declassify_constitution_and_security_errors() {
        // 1. Unauthorized file calling `expose_confined_str()` MUST FAIL.
        let unauth_call = concat!(
            "pub fn leak(s: &ConfinedText) -> &str {\n",
            "    // CONFINEMENT: Pretend rationale comment long enough.\n",
            "    s.expose_confined_str()\n",
            "}\n",
        );
        let (hits, count) =
            scan_declassify_constitution_source(unauth_call, "adapters/llm/src/sketcher.rs");
        assert_eq!(count, 1);
        assert!(
            hits.iter()
                .any(|v| v.contains("ALLOWED_DECLASSIFY_CALL_FILES")),
            "expected unauthorized file violation, got: {hits:?}"
        );

        // 2. Authorized file missing `// CONFINEMENT:` MUST FAIL; with rationale PASSES.
        let missing_comment = "pub fn f(c: &ConfinedText) -> &str { c.expose_confined_str() }\n";
        let (mc_hits, mc_count) =
            scan_declassify_constitution_source(missing_comment, "bridges/llama/src/wire.rs");
        assert_eq!(mc_count, 1);
        assert!(
            mc_hits.iter().any(|v| v.contains("// CONFINEMENT:")),
            "expected missing CONFINEMENT comment violation, got: {mc_hits:?}"
        );

        let good_call = concat!(
            "pub fn ok(c: &ConfinedText) -> &str {\n",
            "    // CONFINEMENT: Encoded strictly into loopback ConfinedWireBody.\n",
            "    c.expose_confined_str()\n",
            "}\n",
        );
        let (ok_hits, ok_count) =
            scan_declassify_constitution_source(good_call, "bridges/llama/src/wire.rs");
        assert_eq!(ok_count, 1);
        assert!(ok_hits.is_empty(), "unexpected hits: {ok_hits:?}");

        // 3. Unauthorized declassification method definition MUST FAIL.
        let bad_def = "pub fn expose_confined_backdoor(&self) -> &str { \"\" }\n";
        let (def_hits, _) =
            scan_declassify_constitution_source(bad_def, "adapters/llm/src/packer.rs");
        assert!(
            def_hits
                .iter()
                .any(|v| v.contains("unauthorized declassification method definition")),
            "expected unauthorized definition violation, got: {def_hits:?}"
        );

        // 4. Forbidden #[derive(Debug/PartialEq/Eq/Hash)] on Confined* types MUST FAIL; Clone PASSES.
        let bad_derives = concat!(
            "#[derive(Debug)]\n",
            "pub struct ConfinedLeak(String);\n",
            "#[derive(Clone, PartialEq, Eq, Hash)]\n",
            "pub struct ConfinedCmp(String);\n",
        );
        let (drv_hits, _) =
            scan_declassify_constitution_source(bad_derives, "adapters/llm/src/confinement.rs");
        for forbidden in ["Debug", "PartialEq", "Eq", "Hash"] {
            assert!(
                drv_hits
                    .iter()
                    .any(|v| v.contains(&format!("derive({forbidden})"))),
                "expected forbidden derive `{forbidden}` violation, got: {drv_hits:?}"
            );
        }
        let ok_derive = "#[derive(Clone)]\npub struct ConfinedSafe(String);\n";
        let (ok_drv_hits, _) =
            scan_declassify_constitution_source(ok_derive, "adapters/llm/src/confinement.rs");
        assert!(
            ok_drv_hits.is_empty(),
            "unexpected derive hits: {ok_drv_hits:?}"
        );

        // 5. NoRawStringInSecurityError catches String, PathBuf, Vec<u8> and accepts numeric errors.
        let bad_err = concat!(
            "pub enum FakeSecError {\n",
            "    BadStr(String),\n",
            "    BadPath { p: PathBuf },\n",
            "    BadBytes(Vec<u8>),\n",
            "}\n",
        );
        let err_hits = scan_no_raw_string_in_security_error(
            bad_err,
            "bridges/llama/src/error.rs",
            "FakeSecError",
        );
        assert!(err_hits.iter().any(|v| v.contains("`String`")));
        assert!(err_hits.iter().any(|v| v.contains("`PathBuf`")));
        assert!(err_hits.iter().any(|v| v.contains("`Vec`")));

        let clean_err = concat!(
            "pub enum CleanSecError {\n",
            "    Code(u16),\n",
            "    Io { kind: std::io::ErrorKind },\n",
            "}\n",
        );
        assert!(
            scan_no_raw_string_in_security_error(
                clean_err,
                "bridges/llama/src/error.rs",
                "CleanSecError",
            )
            .is_empty()
        );

        // 6. Confirm Law R2 thin-shell legacy ratchet is retired at 0 exceptions.
        assert!(
            LEGACY_R2_THIN_SHELL_RANK0_EXCEPTIONS.is_empty(),
            "Law R2 thin-shell legacy ratchet must stay retired at 0 exceptions"
        );
    }
}
