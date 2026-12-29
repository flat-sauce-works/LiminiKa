// name: xtask/src/gates/constitution.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unified Static Security Constitution gates driven strictly by [`crate::envelope`]:
//! 1. **Unsafe Constitution (`EA-03` & Global `#[allow/expect]` Ban)**: `#![forbid(unsafe_code)]`,
//!    FFI `unsafe` thin-shell cap (`== 18`), mandatory `// SAFETY:` rationales, and zero
//!    `#[allow/expect]` outside item-scoped FFI `#[allow(unsafe_code)]`.
//! 2. **Declassify Constitution**: locks declassification method definitions (`== 3`) and call
//!    sites (`== 5`) with mandatory `// CONFINEMENT:` rationales.
//! 3. **Platform/App Mechanical Axiom Guards**: Positive-Only `Component::Prefix` (`Disk` /
//!    `VerbatimDisk` only) and Affine Permit/Witness borrow ban (`&EgressPermit`, etc.).
//! 4. **Default Public Error Enum Enforcement**: automatically discovers every `pub enum` ending in
//!    `Error`, `Reject`, or `Failure` across `substrate/`, `adapters/`, `platform/`, and `apps/`,
//!    enforcing registration in `MONITORED_ERROR_ENUMS` and mandatory `#[non_exhaustive]` by
//!    default (with Static Zero-Use Enforcement on any explicit exemptions).

use std::collections::BTreeSet;
use std::path::Path;

use crate::envelope::{
    ALLOWED_DECLASSIFY_CALL_FILES, ALLOWED_DECLASSIFY_DEFINITIONS, ALLOWED_FFI_UNSAFE_FILES,
    ALLOWED_FUZZ_UNSAFE_FILES, ALLOWED_TEST_UNSAFE_FILES, CrateSpec, FFI_FORBIDDEN_PRIMITIVES,
    ISOLATED_FORBID_UNSAFE_ENTRIES, ISOLATED_HYGIENE_DIRS, MAX_DECLASSIFY_CALLS,
    MAX_FFI_UNSAFE_BLOCKS, MIN_CONFINEMENT_COMMENT_BODY_CHARS, MIN_SAFETY_COMMENT_BODY_CHARS,
    MONITORED_ERROR_ENUMS, NON_EXHAUSTIVE_ERROR_ENUM_EXEMPTIONS, UNMONITORED_ERROR_ENUM_EXEMPTIONS,
    UnsafePolicy, WORKSPACE_CRATES, WorkspaceTier,
};
#[cfg(test)]
use crate::envelope::{
    CONFINED_FORBIDDEN_DERIVES, CONFINED_SECRET_TYPE_SPECS, EA04_FORBIDDEN_ERROR_PAYLOAD_TYPES,
};
use crate::gates::axioms::extern_c_body_has_root_guard;
use crate::scanner::rust_ir::Token;
use crate::scanner::{
    ParsedRustFile, RepoTree, RustIr, TokKind, iter_idents, line_number_at, skip_ws,
};

const BANNED_NON_DISK_PREFIX_VARIANTS: &[&str] =
    &["UNC", "VerbatimUNC", "DeviceNS", "Verbatim", "VerbatimNS"];

const AFFINE_PERMIT_AND_WITNESS_TYPES: &[&str] = &[
    "EgressPermit",
    "LoopbackConfinedPermit",
    "LoopbackPrimaryPermit",
    "LoopbackCleanupPermit",
    "VerifiedLaunchPermit",
    "HumanExportWitness",
    "HumanPersistentReleaseWitness",
];

// ---------------------------------------------------------------------------
// Shared Rationale Comment & Exact-Cap Enforcement Primitives
// ---------------------------------------------------------------------------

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

/// Exact-Cap Enforcement helper for numeric security exception ceilings (`actual == cap`).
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
            "{gate_label} (Exact-Cap Enforcement): {metric_label} dropped to {actual} below cap \
             ({cap}); tighten cap to {actual} with zero surplus slack"
        ))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// 1. Unsafe Constitution & Global `#[allow/expect]` Prohibition
// ---------------------------------------------------------------------------

/// Verifies that `parsed` declares an unconditional crate-top `#![forbid(unsafe_code)]` before the
/// first non-attribute item (rejecting `cfg_attr`, comments, and nested modules).
pub fn has_unconditional_forbid_unsafe_parsed(parsed: &ParsedRustFile) -> bool {
    parsed
        .top_level_inner_attrs()
        .iter()
        .any(|(_, compact)| compact == "[forbid(unsafe_code)]")
}

/// Scans `parsed` via `RustIr` (including `#[cfg(test)]`) for ANY `allow(...)` or `expect(...)`
/// attribute (outer, inner, or nested in `cfg_attr`). Only outer `#[allow(unsafe_code)]` is
/// permitted when `allow_item_unsafe_code` is `true`.
pub fn scan_disallowed_allow_or_expect_parsed(
    parsed: &ParsedRustFile,
    rel_path: &str,
    allow_item_unsafe_code: bool,
) -> Vec<String> {
    let mut violations = Vec::new();
    for attr in parsed.ir.iter_attributes(&parsed.source, true) {
        let Some(inner) = attr
            .compact
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
        else {
            continue;
        };
        if !inner.contains("allow(") && !inner.contains("expect(") {
            continue;
        }
        let is_allowed_ffi_item =
            allow_item_unsafe_code && !attr.is_inner && inner == "allow(unsafe_code)";
        if !is_allowed_ffi_item {
            let prefix = if attr.is_inner { "#!" } else { "#" };
            violations.push(format!(
                "Allow/expect gate: {rel_path}:{}: disallowed attribute `{prefix}{}`",
                attr.line, attr.compact
            ));
        }
    }
    violations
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
                && !ALLOWED_FFI_UNSAFE_FILES.contains(&rel)
            {
                if count > 0 {
                    violations.push(format!(
                        "FFI unsafe constitution: `{rel}` contains {count} `unsafe` block(s) \
                         but is not listed in ALLOWED_FFI_UNSAFE_FILES"
                    ));
                } else {
                    violations.extend(scan_forbidden_unsafe_idents(
                        parsed.full_code(),
                        rel,
                        "non-allowlisted FFI files",
                    ));
                }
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
                    violations.extend(scan_ffi_unsafe_constitution_parsed(&parsed, rel).0);
                } else {
                    if iso_dir == "fuzz/fuzz_targets"
                        && !has_unconditional_forbid_unsafe_parsed(&parsed)
                    {
                        violations.push(format!(
                            "Unsafe constitution: non-FFI fuzz target `{rel}` must declare \
                             unconditional `#![forbid(unsafe_code)]`"
                        ));
                    }
                    violations.extend(scan_forbidden_unsafe_idents(
                        parsed.full_code(),
                        rel,
                        &format!("isolated `{iso_dir}`"),
                    ));
                }
            }
        }
    }
    violations
}

// ---------------------------------------------------------------------------
// 2. Declassify Constitution
// ---------------------------------------------------------------------------

fn is_declassify_method_name(ident: &str) -> bool {
    ALLOWED_DECLASSIFY_DEFINITIONS
        .iter()
        .any(|&(_, name)| name == ident)
        || ident.starts_with("expose_confined")
        || ident.starts_with("expose_for_local")
        || ident.starts_with("declassify_")
}

/// Shared production declassification call detector used by both `declassify_constitution` and the
/// Static Zero-Use Enforcement in `gates/allowlist.rs`.
pub fn prod_source_has_declassify_call(parsed: &ParsedRustFile) -> bool {
    let code_only = parsed.prod_code();
    let prod_lines: Vec<&str> = parsed.prod_text().lines().collect();
    let idents = iter_idents(code_only);
    for (idx_i, &(offset, ident)) in idents.iter().enumerate() {
        if !ALLOWED_DECLASSIFY_DEFINITIONS
            .iter()
            .any(|&(_, name)| name == ident)
        {
            continue;
        }
        let prev = idx_i
            .checked_sub(1)
            .and_then(|p| idents.get(p).map(|t| t.1));
        if prev == Some("fn") {
            continue;
        }
        let lineno = line_number_at(code_only, offset);
        let line_trim = prod_lines
            .get(lineno.saturating_sub(1))
            .copied()
            .unwrap_or("")
            .trim();
        if line_trim.starts_with("use ") || line_trim.starts_with("pub use ") {
            continue;
        }
        return true;
    }
    false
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
                "Declassify constitution (Exact-Cap Enforcement): ALLOWED_DECLASSIFY_DEFINITIONS \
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

// ---------------------------------------------------------------------------
// 3. Platform/App Mechanical Axiom Guards (Positive-Only Prefix & Affine Borrow)
// ---------------------------------------------------------------------------

fn collect_prod_tokens_no_attrs(ir: &RustIr) -> Vec<Token> {
    let mut out = Vec::with_capacity(ir.tokens.len());
    let n = ir.tokens.len();
    let mut i = 0usize;
    while i < n {
        let tok = ir.tokens[i];
        if ir.is_in_cfg_test(tok.start) {
            i += 1;
            continue;
        }
        if tok.kind == TokKind::Punct(b'#') {
            let br_idx = if ir.tokens.get(i + 1).map(|t| t.kind) == Some(TokKind::Punct(b'!')) {
                i + 2
            } else {
                i + 1
            };
            if ir.tokens.get(br_idx).map(|t| t.kind) == Some(TokKind::OpenBracket)
                && let Some(close) = ir.tokens[br_idx].pair
            {
                i = close + 1;
                continue;
            }
        }
        out.push(tok);
        i += 1;
    }
    out
}

/// Scans production (non-`#[cfg(test)]`, attribute-free) tokens for Positive-Only
/// `Component::Prefix` violations (`Component::Prefix(_)` / `..` or non-disk `Prefix::*`).
pub fn scan_positive_only_component_prefix(
    source: &str,
    ir: &RustIr,
    rel_path: &str,
) -> Vec<String> {
    let toks = collect_prod_tokens_no_attrs(ir);
    let mut violations = Vec::new();
    let n = toks.len();

    for i in 0..n {
        if toks[i].kind != TokKind::Ident {
            continue;
        }
        let ident = ir.ident_text(toks[i], source);
        if ident == "Component"
            && i + 3 < n
            && toks[i + 1].kind == TokKind::DoubleColon
            && toks[i + 2].kind == TokKind::Ident
            && ir.ident_text(toks[i + 2], source) == "Prefix"
            && toks[i + 3].kind == TokKind::OpenParen
        {
            let is_single_wild = i + 5 < n
                && toks[i + 4].kind == TokKind::Ident
                && ir.ident_text(toks[i + 4], source) == "_"
                && toks[i + 5].kind == TokKind::CloseParen;
            let is_dotdot_wild = i + 6 < n
                && toks[i + 4].kind == TokKind::Punct(b'.')
                && toks[i + 5].kind == TokKind::Punct(b'.')
                && toks[i + 6].kind == TokKind::CloseParen;
            if is_single_wild || is_dotdot_wild {
                violations.push(format!(
                    "Positive-Only Prefix gate: {rel_path}:{}: wildcard `Component::Prefix(_)` \
                     or `Component::Prefix(..)` is forbidden; match strictly `Prefix::Disk` / \
                     `Prefix::VerbatimDisk` and fail closed on all other prefixes",
                    toks[i].line
                ));
            }
        }
        if ident == "Prefix"
            && i + 2 < n
            && toks[i + 1].kind == TokKind::DoubleColon
            && toks[i + 2].kind == TokKind::Ident
        {
            let variant = ir.ident_text(toks[i + 2], source);
            if BANNED_NON_DISK_PREFIX_VARIANTS.contains(&variant) {
                violations.push(format!(
                    "Positive-Only Prefix gate: {rel_path}:{}: disallowed non-disk variant \
                     `Prefix::{variant}`; admit strictly `Prefix::Disk` / `Prefix::VerbatimDisk` \
                     and reject everything else via `_ => Err(...)`",
                    toks[i].line
                ));
            }
        }
    }
    violations
}

/// Scans production (non-`#[cfg(test)]`, attribute-free) tokens for borrowed (`&`, `&mut`, `&'a`)
/// references to move-only permits and human release/export witnesses.
pub fn scan_affine_permit_or_witness_borrow(
    source: &str,
    ir: &RustIr,
    rel_path: &str,
) -> Vec<String> {
    let toks = collect_prod_tokens_no_attrs(ir);
    let mut violations = Vec::new();
    let n = toks.len();

    for i in 0..n {
        if toks[i].kind != TokKind::Punct(b'&')
            || (i > 0 && toks[i - 1].kind == TokKind::Punct(b'&'))
            || (i + 1 < n
                && matches!(
                    toks[i + 1].kind,
                    TokKind::Punct(b'&') | TokKind::Punct(b'=')
                ))
        {
            continue;
        }
        let mut j = i + 1;
        if j < n && toks[j].kind == TokKind::Lifetime {
            j += 1;
        }
        if j < n && toks[j].kind == TokKind::Ident && ir.ident_text(toks[j], source) == "mut" {
            j += 1;
        }
        if j < n && toks[j].kind == TokKind::DoubleColon {
            j += 1;
        }
        let mut last_ident: Option<(usize, &str)> = None;
        while j < n && toks[j].kind == TokKind::Ident {
            let name = ir.ident_text(toks[j], source);
            last_ident = Some((toks[j].line, name));
            if j + 1 < n && toks[j + 1].kind == TokKind::DoubleColon {
                j += 2;
            } else {
                break;
            }
        }
        if let Some((line, ty_name)) = last_ident
            && AFFINE_PERMIT_AND_WITNESS_TYPES.contains(&ty_name)
        {
            violations.push(format!(
                "Affine Permit/Witness gate: {rel_path}:{line}: borrowing `&{ty_name}` is \
                 forbidden in platform/apps production code; consume move-only permits and \
                 witnesses strictly by value"
            ));
        }
    }
    violations
}

/// Scans production (non-`#[cfg(test)]`, attribute-free) tokens across all System crates for
/// positional `ScopeFrame::new(` calls; production code must use `ScopeFrame::from_masks(ScopeMasks
/// { focal, read, write })` so `(focal, read, write)` bitmasks cannot be transposed.
pub fn scan_positional_scope_frame_new(source: &str, ir: &RustIr, rel_path: &str) -> Vec<String> {
    let toks = collect_prod_tokens_no_attrs(ir);
    let mut violations = Vec::new();
    let n = toks.len();

    for i in 0..n {
        if toks[i].kind != TokKind::Ident || ir.ident_text(toks[i], source) != "ScopeFrame" {
            continue;
        }
        if i + 3 < n
            && toks[i + 1].kind == TokKind::DoubleColon
            && toks[i + 2].kind == TokKind::Ident
            && ir.ident_text(toks[i + 2], source) == "new"
            && toks[i + 3].kind == TokKind::OpenParen
        {
            violations.push(format!(
                "Positional ScopeFrame gate: {rel_path}:{}: positional `ScopeFrame::new(...)` is \
                 forbidden in production code; use `ScopeFrame::from_masks(ScopeMasks {{ focal, \
                 read, write }})`",
                toks[i].line
            ));
        }
    }
    violations
}

/// Runs Positive-Only `Component::Prefix`, Affine Permit/Witness Borrow, and Positional
/// `ScopeFrame::new` static axiom gates across production `src/` files.
pub fn check_platform_and_app_axiom_guards(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    for spec in WORKSPACE_CRATES {
        if spec.tier == WorkspaceTier::Tooling {
            continue;
        }
        let is_platform_or_app = matches!(spec.tier, WorkspaceTier::Platform | WorkspaceTier::App);
        let src_prefix = format!("{}/src", spec.dir);
        for rel in tree.rs_files_under(&src_prefix) {
            let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
                continue;
            };
            violations.extend(scan_positional_scope_frame_new(
                &parsed.source,
                &parsed.ir,
                rel,
            ));
            if is_platform_or_app {
                violations.extend(scan_positive_only_component_prefix(
                    &parsed.source,
                    &parsed.ir,
                    rel,
                ));
                violations.extend(scan_affine_permit_or_witness_borrow(
                    &parsed.source,
                    &parsed.ir,
                    rel,
                ));
            }
        }
    }
    violations
}

// ---------------------------------------------------------------------------
// 4. Default Public Error Enum Auto-Discovery & `#[non_exhaustive]` Enforcement
// ---------------------------------------------------------------------------

fn is_error_enum_name(name: &str) -> bool {
    name.ends_with("Error") || name.ends_with("Reject") || name.ends_with("Failure")
}

/// Pure checker auditing a slice of `(rel_path, &ParsedRustFile)` against default error-enum
/// registration (`MONITORED_ERROR_ENUMS`) and mandatory `#[non_exhaustive]` enforcement (with
/// Static Zero-Use Enforcement on exemptions).
pub fn audit_public_error_enums_default_enforcement(
    files: &[(&str, &ParsedRustFile)],
    monitored: &BTreeSet<(&str, &str)>,
    unmonitored_exempt: &[(&str, &str, &str)],
    exhaustive_exempt: &[(&str, &str, &str)],
) -> Vec<String> {
    let mut violations = Vec::new();
    let mut used_unmonitored: BTreeSet<(&str, &str)> = BTreeSet::new();
    let mut used_exhaustive: BTreeSet<(&str, &str)> = BTreeSet::new();

    for &(rel, parsed) in files {
        for def in parsed.prod_type_defs() {
            if !def.is_enum || !def.is_unrestricted_pub {
                continue;
            }
            let key = (rel, def.name.as_str());
            let is_monitored = monitored.contains(&key);
            if !is_error_enum_name(&def.name) && !is_monitored {
                continue;
            }
            if !is_monitored {
                if unmonitored_exempt
                    .iter()
                    .any(|&(f, n, _)| f == rel && n == def.name)
                {
                    used_unmonitored.insert(key);
                } else {
                    violations.push(format!(
                        "Default error-enum gate: {rel}:{}: unregistered `pub enum {}` — \
                         register in MONITORED_ERROR_ENUMS or add a justified exemption to \
                         UNMONITORED_ERROR_ENUM_EXEMPTIONS",
                        def.line, def.name
                    ));
                }
            }
            if !def.has_non_exhaustive {
                if exhaustive_exempt
                    .iter()
                    .any(|&(f, n, _)| f == rel && n == def.name)
                {
                    used_exhaustive.insert(key);
                } else {
                    violations.push(format!(
                        "Default error-enum gate: {rel}:{}: `pub enum {}` is missing \
                         `#[non_exhaustive]` — add `#[non_exhaustive]` or a justified exemption \
                         to NON_EXHAUSTIVE_ERROR_ENUM_EXEMPTIONS",
                        def.line, def.name
                    ));
                }
            }
        }
    }

    for &(f, n, _) in unmonitored_exempt {
        if !used_unmonitored.contains(&(f, n)) {
            violations.push(format!(
                "Default error-enum gate (Zero-Use Enforcement): stale \
                 UNMONITORED_ERROR_ENUM_EXEMPTIONS entry `({f}, {n})`"
            ));
        }
    }
    for &(f, n, _) in exhaustive_exempt {
        if !used_exhaustive.contains(&(f, n)) {
            violations.push(format!(
                "Default error-enum gate (Zero-Use Enforcement): stale \
                 NON_EXHAUSTIVE_ERROR_ENUM_EXEMPTIONS entry `({f}, {n})`"
            ));
        }
    }
    violations
}

/// Enforces default auto-discovery and `#[non_exhaustive]` across all public `*{Error,Reject,Failure}`
/// enums in `substrate/`, `adapters/`, `platform/`, and `apps/`.
pub fn check_public_error_enums_default_enforcement(
    repo_root: &Path,
    tree: &RepoTree,
) -> Vec<String> {
    let monitored: BTreeSet<(&str, &str)> = MONITORED_ERROR_ENUMS
        .iter()
        .map(|e| (e.file, e.enum_name))
        .collect();
    let mut parsed_files: Vec<(&str, std::sync::Arc<ParsedRustFile>)> = Vec::new();
    for spec in WORKSPACE_CRATES {
        if spec.tier == WorkspaceTier::Tooling {
            continue;
        }
        let src_prefix = format!("{}/src", spec.dir);
        for rel in tree.rs_files_under(&src_prefix) {
            if let Ok(parsed) = tree.parsed_rust(repo_root, rel) {
                parsed_files.push((rel, parsed));
            }
        }
    }
    let refs: Vec<(&str, &ParsedRustFile)> = parsed_files
        .iter()
        .map(|(rel, p)| (*rel, p.as_ref()))
        .collect();
    audit_public_error_enums_default_enforcement(
        &refs,
        &monitored,
        UNMONITORED_ERROR_ENUM_EXEMPTIONS,
        NON_EXHAUSTIVE_ERROR_ENUM_EXEMPTIONS,
    )
}

/// Returns `true` when `raw_source` has an unconditional crate-level `#![forbid(unsafe_code)]`.
#[cfg(test)]
pub fn has_unconditional_forbid_unsafe(raw_source: &str) -> bool {
    has_unconditional_forbid_unsafe_parsed(&ParsedRustFile::from_source(raw_source.to_string()))
}

/// Scans a raw Rust FFI source string against the audited FFI unsafe constitution.
#[cfg(test)]
pub fn scan_ffi_unsafe_constitution(raw_source: &str, rel_path: &str) -> (Vec<String>, usize) {
    scan_ffi_unsafe_constitution_parsed(
        &ParsedRustFile::from_source(raw_source.to_string()),
        rel_path,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan_disallowed_allow_or_expect(
        raw_source: &str,
        rel_path: &str,
        allow_item_unsafe_code: bool,
    ) -> Vec<String> {
        let parsed = ParsedRustFile::from_source(raw_source.to_string());
        scan_disallowed_allow_or_expect_parsed(&parsed, rel_path, allow_item_unsafe_code)
    }

    fn scan_declassify_constitution_source(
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
                            "Declassify constitution: {rel_path}:{}: forbidden \
                             `#[derive({trait_name})]` on secret-bearing type `{}`",
                            def.line, def.name
                        ));
                    }
                }
            }
        }
        (violations, calls)
    }

    fn scan_no_raw_string_in_security_error(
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
                "NoRawStringInSecurityError: `{rel_path}`: missing `pub enum {enum_name}`"
            ));
            return violations;
        };
        if def.body_open_tok.is_none() {
            violations.push(format!(
                "NoRawStringInSecurityError: `{rel_path}` (`{enum_name}`): missing enum body"
            ));
            return violations;
        }
        for (lineno, tok) in &def.body_type_idents {
            if EA04_FORBIDDEN_ERROR_PAYLOAD_TYPES.contains(&tok.as_str()) {
                violations.push(format!(
                    "NoRawStringInSecurityError: {rel_path}:{lineno}: security boundary error \
                     enum `{enum_name}` must not carry raw `{tok}` payload"
                ));
            }
        }
        violations
    }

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

    #[test]
    fn positive_and_negative_controls_for_declassify_constitution_and_security_errors() {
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
                .any(|v| v.contains("ALLOWED_DECLASSIFY_CALL_FILES"))
        );

        let missing_comment = "pub fn f(c: &ConfinedText) -> &str { c.expose_confined_str() }\n";
        let (mc_hits, mc_count) =
            scan_declassify_constitution_source(missing_comment, "adapters/llm/src/wire.rs");
        assert_eq!(mc_count, 1);
        assert!(mc_hits.iter().any(|v| v.contains("// CONFINEMENT:")));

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

        let bad_def = "pub fn expose_confined_backdoor(&self) -> &str { \"\" }\n";
        let (def_hits, _) =
            scan_declassify_constitution_source(bad_def, "adapters/llm/src/packer.rs");
        assert!(
            def_hits
                .iter()
                .any(|v| v.contains("unauthorized declassification method definition"))
        );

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
                    .any(|v| v.contains(&format!("derive({forbidden})")))
            );
        }
        let ok_derive = "#[derive(Clone)]\npub struct ConfinedSafe(String);\n";
        assert!(
            scan_declassify_constitution_source(ok_derive, "adapters/llm/src/confinement.rs")
                .0
                .is_empty()
        );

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

        assert!(audit_numeric_security_exact_cap("Gate", "blocks", 18, 18).is_none());
        let slack_err = audit_numeric_security_exact_cap("Gate", "blocks", 18, 19)
            .expect("cap = actual + 1 must fail closed");
        assert!(
            slack_err.contains("Exact-Cap Enforcement") && slack_err.contains("tighten cap to 18")
        );
        let over_err = audit_numeric_security_exact_cap("Gate", "blocks", 19, 18)
            .expect("actual > cap must fail closed");
        assert!(over_err.contains("exceeding strict cap (18)"));
    }

    #[test]
    fn positive_only_component_prefix_gate_catches_wildcards_and_non_disk_variants() {
        let bad_cases = [
            (
                "fn f(c: Component) -> bool { matches!(c, Component::Prefix(_)) }",
                "Component::Prefix(_)",
            ),
            (
                "fn f(c: Component) -> bool { match c { Component::Prefix(..) => true, _ => false } }",
                "Component::Prefix(..)",
            ),
            (
                "fn f(p: Prefix) -> bool { matches!(p, Prefix::UNC(_, _)) }",
                "Prefix::UNC",
            ),
            (
                "fn f(p: Prefix) -> bool { matches!(p, Prefix::VerbatimUNC(_, _)) }",
                "Prefix::VerbatimUNC",
            ),
            (
                "fn f(p: Prefix) -> bool { matches!(p, Prefix::DeviceNS(_)) }",
                "Prefix::DeviceNS",
            ),
            (
                "fn f(p: Prefix) -> bool { matches!(p, Prefix::Verbatim(_)) }",
                "Prefix::Verbatim",
            ),
            (
                "fn f(p: Prefix) -> bool { matches!(p, Prefix::VerbatimNS(_)) }",
                "Prefix::VerbatimNS",
            ),
        ];
        for (src, needle) in bad_cases {
            let parsed = ParsedRustFile::from_source(src.to_string());
            let hits = scan_positive_only_component_prefix(
                &parsed.source,
                &parsed.ir,
                "platform/fs/src/demo.rs",
            );
            assert!(
                !hits.is_empty() && hits.iter().any(|h| h.contains(needle)),
                "expected Positive-Only Prefix failure containing `{needle}` for `{src}`, got: {hits:?}"
            );
        }

        let clean = concat!(
            "fn ok(c: Component) -> Result<(), ()> {\n",
            "    match c {\n",
            "        Component::Prefix(p) => match p.kind() {\n",
            "            Prefix::Disk(_) | Prefix::VerbatimDisk(_) => Ok(()),\n",
            "            _ => Err(()),\n",
            "        },\n",
            "        _ => Ok(()),\n",
            "    }\n",
            "}\n",
            "#[cfg(test)]\n",
            "mod tests {\n",
            "    fn test_only(c: Component) -> bool { matches!(c, Component::Prefix(_)) }\n",
            "}\n",
        );
        let parsed = ParsedRustFile::from_source(clean.to_string());
        assert!(
            scan_positive_only_component_prefix(
                &parsed.source,
                &parsed.ir,
                "platform/fs/src/demo.rs"
            )
            .is_empty()
        );
    }

    #[test]
    fn affine_permit_and_witness_borrow_gate_catches_direct_and_generic_borrows() {
        let bad_cases = [
            ("pub fn connect(p: &EgressPermit) {}", "EgressPermit"),
            (
                "pub fn connect(p: &mut LoopbackConfinedPermit) {}",
                "LoopbackConfinedPermit",
            ),
            (
                "pub fn primary<'a>(p: &'a liminika_codec::LoopbackPrimaryPermit) {}",
                "LoopbackPrimaryPermit",
            ),
            (
                "pub fn cleanup(p: Option<&LoopbackCleanupPermit>) {}",
                "LoopbackCleanupPermit",
            ),
            (
                "pub fn spawn(p: Result<&'static VerifiedLaunchPermit, ()>) {}",
                "VerifiedLaunchPermit",
            ),
            (
                "pub fn export(w: &HumanExportWitness) {}",
                "HumanExportWitness",
            ),
            (
                "pub fn release(w: Option<&mut liminika_runtime::HumanPersistentReleaseWitness>) {}",
                "HumanPersistentReleaseWitness",
            ),
        ];
        for (src, needle) in bad_cases {
            let parsed = ParsedRustFile::from_source(src.to_string());
            let hits = scan_affine_permit_or_witness_borrow(
                &parsed.source,
                &parsed.ir,
                "platform/net/src/demo.rs",
            );
            assert!(
                !hits.is_empty() && hits.iter().any(|h| h.contains(needle)),
                "expected Affine Permit/Witness failure containing `{needle}` for `{src}`, got: {hits:?}"
            );
        }

        let clean = concat!(
            "pub fn connect(p: EgressPermit, w: Option<HumanPersistentReleaseWitness>) {\n",
            "    let _ = (p, w);\n",
            "}\n",
            "pub fn check(a: bool, b: bool) -> bool { a && b }\n",
            "#[cfg(test)]\n",
            "mod tests {\n",
            "    fn test_only(_p: &EgressPermit) {}\n",
            "}\n",
        );
        let parsed = ParsedRustFile::from_source(clean.to_string());
        assert!(
            scan_affine_permit_or_witness_borrow(
                &parsed.source,
                &parsed.ir,
                "platform/net/src/demo.rs"
            )
            .is_empty()
        );
    }

    #[test]
    fn positive_and_negative_controls_for_default_error_enum_non_exhaustive_gate() {
        let src = concat!(
            "#[non_exhaustive]\n",
            "#[derive(Debug, Clone, Copy)]\n",
            "pub enum GoodError { A }\n",
            "#[non_exhaustive]\n",
            "pub enum UnregisteredReject { B }\n",
            "#[derive(Debug)]\n",
            "pub enum MissingAttrFailure { C }\n",
            "pub(crate) enum CrateInternalError { D }\n",
            "pub enum RegularState { On, Off }\n",
        );
        let parsed = ParsedRustFile::from_source(src.to_string());
        let monitored: BTreeSet<(&str, &str)> = [
            ("substrate/demo/src/lib.rs", "GoodError"),
            ("substrate/demo/src/lib.rs", "MissingAttrFailure"),
        ]
        .into_iter()
        .collect();

        let hits = audit_public_error_enums_default_enforcement(
            &[("substrate/demo/src/lib.rs", &parsed)],
            &monitored,
            &[],
            &[],
        );
        assert!(
            hits.iter()
                .any(|h| h.contains("unregistered `pub enum UnregisteredReject`")),
            "expected unregistered error enum failure, got: {hits:?}"
        );
        assert!(
            hits.iter()
                .any(|h| h.contains("`pub enum MissingAttrFailure` is missing `#[non_exhaustive]`")),
            "expected missing #[non_exhaustive] failure, got: {hits:?}"
        );
        assert!(
            !hits.iter().any(|h| h.contains("GoodError")
                || h.contains("CrateInternalError")
                || h.contains("RegularState")),
            "unexpected false positive in: {hits:?}"
        );

        // Stale exemption fails closed under Zero-Use Enforcement.
        let zero_use_hits = audit_public_error_enums_default_enforcement(
            &[("substrate/demo/src/lib.rs", &parsed)],
            &monitored,
            &[("substrate/demo/src/lib.rs", "GhostError", "stale")],
            &[(
                "substrate/demo/src/lib.rs",
                "GoodError",
                "already non_exhaustive",
            )],
        );
        assert!(zero_use_hits.iter().any(|h| h.contains("GhostError")));
        assert!(
            zero_use_hits
                .iter()
                .any(|h| h.contains("stale NON_EXHAUSTIVE"))
        );
    }

    #[test]
    fn positive_and_negative_controls_for_positional_scope_frame_gate() {
        let bad = concat!(
            "pub fn bad() -> ScopeFrame {\n",
            "    ScopeFrame::new(0b01, 0b10, 0b100)\n",
            "}\n",
        );
        let parsed_bad = ParsedRustFile::from_source(bad.to_string());
        let hits = scan_positional_scope_frame_new(
            &parsed_bad.source,
            &parsed_bad.ir,
            "substrate/interpretation/codec/src/demo.rs",
        );
        assert_eq!(hits.len(), 1);
        assert!(hits[0].contains("ScopeFrame::from_masks"));

        let clean = concat!(
            "/// Mention `ScopeFrame::new(1, 2, 3)` in docs is fine.\n",
            "pub fn good() -> ScopeFrame {\n",
            "    ScopeFrame::from_masks(ScopeMasks { focal: 1, read: 2, write: 4 })\n",
            "}\n",
            "#[cfg(test)]\n",
            "mod tests {\n",
            "    fn legacy_test() -> ScopeFrame { ScopeFrame::new(1, 2, 4) }\n",
            "}\n",
        );
        let parsed_clean = ParsedRustFile::from_source(clean.to_string());
        assert!(
            scan_positional_scope_frame_new(
                &parsed_clean.source,
                &parsed_clean.ir,
                "substrate/interpretation/codec/src/demo.rs"
            )
            .is_empty()
        );
    }

    #[test]
    fn non_ffi_fuzz_forbid_unsafe_detector_catches_missing_and_accepts_present() {
        let missing =
            "#![no_main]\nuse libfuzzer_sys::fuzz_target;\nfuzz_target!(|_: &[u8]| {});\n";
        let present = "#![no_main]\n#![forbid(unsafe_code)]\nuse libfuzzer_sys::fuzz_target;\n";
        assert!(!has_unconditional_forbid_unsafe_parsed(
            &ParsedRustFile::from_source(missing.to_string())
        ));
        assert!(has_unconditional_forbid_unsafe_parsed(
            &ParsedRustFile::from_source(present.to_string())
        ));
    }
}
