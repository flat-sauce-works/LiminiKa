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

use std::collections::BTreeSet;
use std::path::Path;

use crate::envelope::{
    ALLOWED_DECLASSIFY_CALL_FILES, ALLOWED_DECLASSIFY_DEFINITIONS, MAX_DECLASSIFY_CALLS,
    MIN_CONFINEMENT_COMMENT_BODY_CHARS, WORKSPACE_CRATES, WorkspaceTier,
};
#[cfg(test)]
use crate::envelope::{
    CONFINED_FORBIDDEN_DERIVES, CONFINED_SECRET_TYPE_SPECS, EA04_FORBIDDEN_ERROR_PAYLOAD_TYPES,
};
use crate::gates::unsafe_constitution::{
    audit_numeric_security_exact_cap, check_preceding_rationale_comment,
};
use crate::scanner::{ParsedRustFile, RepoTree, iter_idents, line_number_at};

fn is_declassify_method_name(ident: &str) -> bool {
    ALLOWED_DECLASSIFY_DEFINITIONS
        .iter()
        .any(|&(_, name)| name == ident)
        || ident.starts_with("expose_confined")
        || ident.starts_with("expose_for_local")
        || ident.starts_with("declassify_")
}

/// Scans one production Rust source file against `declassify_constitution` (definition lock,
/// call/reference lock + mandatory `// CONFINEMENT:` rationale). Note: secret-type derive bans
/// (`EA-04-2`) and transitive `NoRawStringInSecurityError` (`EA-04-1`) are enforced by
/// `gates/axioms.rs` without duplication.
#[cfg(test)]
pub fn scan_declassify_constitution_source(
    raw_source: &str,
    rel_path: &str,
) -> (Vec<String>, usize) {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    let (mut violations, calls, _) = scan_declassify_constitution_parsed(&parsed, rel_path);
    for def in parsed.prod_type_defs() {
        let is_secret = def.name.starts_with("Confined")
            || CONFINED_SECRET_TYPE_SPECS
                .iter()
                .any(|s| s.forbid_derives && s.type_name == def.name);
        if is_secret {
            for trait_name in &def.derives {
                if CONFINED_FORBIDDEN_DERIVES.contains(&trait_name.as_str()) {
                    violations.push(format!(
                        "Declassify constitution: {rel_path}:{}: forbidden `#[derive({trait_name})]` \
                         on secret-bearing type `{}`",
                        def.line, def.name
                    ));
                }
            }
        }
    }
    (violations, calls)
}

fn scan_declassify_constitution_parsed(
    parsed: &ParsedRustFile,
    rel_path: &str,
) -> (Vec<String>, usize, Vec<String>) {
    let mut violations = Vec::new();
    let mut observed_defs = Vec::new();
    let code_only = parsed.prod_code();
    let prod_lines: Vec<&str> = parsed.prod_text().lines().collect();
    let idents = iter_idents(code_only);
    let mut declassify_calls = 0usize;

    for (idx_i, &(offset, ident)) in idents.iter().enumerate() {
        if !is_declassify_method_name(ident) {
            continue;
        }
        let lineno = line_number_at(code_only, offset);
        let prev_ident = idx_i
            .checked_sub(1)
            .and_then(|p| idents.get(p).map(|t| t.1));
        if prev_ident == Some("fn") {
            let allowed = ALLOWED_DECLASSIFY_DEFINITIONS
                .iter()
                .any(|&(f, m)| f == rel_path && m == ident);
            if allowed {
                observed_defs.push(ident.to_string());
            } else {
                violations.push(format!(
                    "Declassify constitution: {rel_path}:{lineno}: unauthorized declassification \
                     method definition `fn {ident}`"
                ));
            }
            continue;
        }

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
        match check_preceding_rationale_comment(
            &prod_lines,
            lineno,
            "CONFINEMENT:",
            MIN_CONFINEMENT_COMMENT_BODY_CHARS,
            true,
        ) {
            Ok(()) => {}
            Err(0) => violations.push(format!(
                "Declassify constitution: {rel_path}:{lineno}: `{ident}` call missing \
                 immediately preceding `// CONFINEMENT:` rationale comment"
            )),
            Err(chars) => violations.push(format!(
                "Declassify constitution: {rel_path}:{lineno}: `// CONFINEMENT:` rationale \
                 too terse ({chars} < {MIN_CONFINEMENT_COMMENT_BODY_CHARS} chars)"
            )),
        }
    }

    (violations, declassify_calls, observed_defs)
}

/// Scans `enum <enum_name> { ... }` in `raw_source` for forbidden raw heap payload types
/// (`String`, `PathBuf`, `OsString`, `Vec`). Production enforcement runs transitively via `EA-04-1`.
#[cfg(test)]
pub fn scan_no_raw_string_in_security_error(
    raw_source: &str,
    rel_path: &str,
    enum_name: &str,
) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    let mut violations = Vec::new();
    let Some(def) = parsed
        .prod_type_defs()
        .iter()
        .find(|d| d.is_enum && d.name == enum_name)
    else {
        violations.push(format!(
            "NoRawStringInSecurityError: `{rel_path}`: missing `pub enum {enum_name}` definition"
        ));
        return violations;
    };
    if def.body_open_tok.is_none() {
        violations.push(format!(
            "NoRawStringInSecurityError: `{rel_path}` (`{enum_name}`): missing enum body `{{ ... }}`"
        ));
        return violations;
    }
    for (lineno, tok) in &def.body_type_idents {
        if EA04_FORBIDDEN_ERROR_PAYLOAD_TYPES.contains(&tok.as_str()) {
            violations.push(format!(
                "NoRawStringInSecurityError: {rel_path}:{lineno}: security boundary error enum \
                 `{enum_name}` must not carry raw `{tok}` payload"
            ));
        }
    }
    violations
}

/// Runs `declassify_constitution` across the workspace using the shared [`RepoTree`] parse cache
/// (derive bans and transitive security-error payload closure run once in `gates/axioms.rs` `EA-04`).
pub fn check_confinement_constitution(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    let mut total_calls = 0usize;
    let mut observed_defs: BTreeSet<(String, String)> = BTreeSet::new();

    for spec in WORKSPACE_CRATES {
        if spec.tier == WorkspaceTier::Tooling {
            continue;
        }
        let src_prefix = format!("{}/src", spec.dir);
        for rel in tree.rs_files_under(&src_prefix) {
            let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
                continue;
            };
            let (file_v, calls, defs) = scan_declassify_constitution_parsed(&parsed, rel);
            violations.extend(file_v);
            total_calls += calls;
            for def_name in defs {
                observed_defs.insert((rel.to_string(), def_name));
            }
        }
    }

    if let Some(cap_err) = audit_numeric_security_exact_cap(
        "Declassify constitution",
        "total production declassification calls",
        total_calls,
        MAX_DECLASSIFY_CALLS,
    ) {
        violations.push(cap_err);
    }

    for &(allowed_file, allowed_fn) in ALLOWED_DECLASSIFY_DEFINITIONS {
        if !observed_defs.contains(&(allowed_file.to_string(), allowed_fn.to_string())) {
            violations.push(format!(
                "Declassify constitution (Exact-Cap Ratchet): ALLOWED_DECLASSIFY_DEFINITIONS \
                 entry `({allowed_file}, {allowed_fn})` has 0 production definitions; remove stale \
                 allowlist entry"
            ));
        }
    }
    if let Some(def_cap_err) = audit_numeric_security_exact_cap(
        "Declassify constitution",
        "production declassification definitions",
        observed_defs.len(),
        ALLOWED_DECLASSIFY_DEFINITIONS.len(),
    ) {
        violations.push(def_cap_err);
    }

    violations
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envelope::LEGACY_R3_RANK_INVERSION_EXCEPTIONS;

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
            scan_declassify_constitution_source(missing_comment, "adapters/llm/src/wire.rs");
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
            scan_declassify_constitution_source(good_call, "adapters/llm/src/wire.rs");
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
            "apps/liminika/llama/src/error.rs",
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
                "apps/liminika/llama/src/error.rs",
                "CleanSecError",
            )
            .is_empty()
        );

        // 6. Confirm Law R3 rank-inversion legacy ratchet is retired at 0 exceptions.
        assert!(
            LEGACY_R3_RANK_INVERSION_EXCEPTIONS.is_empty(),
            "Law R3 rank-inversion legacy ratchet must stay retired at 0 exceptions"
        );

        // 7. Exact-Cap Ratchet catches both overflow (`actual > cap`) and slack (`actual < cap`).
        assert!(
            audit_numeric_security_exact_cap("Gate", "blocks", 18, 18).is_none(),
            "exact match must pass"
        );
        let slack_err = audit_numeric_security_exact_cap("Gate", "blocks", 18, 19)
            .expect("cap = actual + 1 must fail closed");
        assert!(slack_err.contains("Exact-Cap Ratchet") && slack_err.contains("tighten cap to 18"));
        let over_err = audit_numeric_security_exact_cap("Gate", "blocks", 19, 18)
            .expect("actual > cap must fail closed");
        assert!(over_err.contains("exceeding strict cap (18)"));
    }
}
