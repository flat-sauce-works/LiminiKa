// name: xtask/src/gates/axioms.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Envelope Axioms` static enforcer (`M1`, `M3a`, `M4`) operating over the shared [`RepoTree`]
//! [`RustIr`] parse cache.
//!
//! - **Fail-closed `RustIr` syntax gate**: rejects any unclosed comment, literal, delimiter, or
//!   `#[cfg(test)]` item across all active `.rs` files.
//! - **Axiom M1 (Capability Monotonicity)**: bans `use std as ...`, `use std::*`,
//!   `use core as ...`, `use core::*` in `System` `src/` and checks brace-expanded `use std::{...}`
//!   paths against each crate's Default-Deny capability set (`fs`, `net`, `time`, `process`, `env`).
//! - **Axiom M3a (FFI Pointer Flow)**: isolates raw pointer dereferencing, offset arithmetic,
//!   and `slice::from_raw_parts*` strictly to `crates/ffi/src/ffi_ptr.rs`; requires every
//!   `unsafe { ... }` block outside `ffi_ptr.rs` inside `crates/ffi/src/` to delegate exclusively
//!   to `ffi_ptr::*`; enforces token-based `*const -> *mut` prohibition and `ffi_guard` wrapping
//!   on all `pub [unsafe] extern "C" fn` exports.
//! - **Axiom M4 (Non-Vacuous Proof Witness)**: bans bare ```` ```compile_fail ```` doctests
//!   lacking an explicit rustc error code (e.g., `,E0277`).

use std::path::Path;

use crate::envelope::{
    ALLOWED_FFI_UNSAFE_FILES, BANNED_STD_ALIAS_OR_WILDCARD_ROOTS, BoundaryRole, CrateSpec,
    ENVELOPE_AXIOMS, EnvelopeAxiomId, FFI_ALLOWED_UNSAFE_OUTSIDE_SHELL_FREE_CALLS,
    FFI_ALLOWED_UNSAFE_OUTSIDE_SHELL_METHODS, FFI_PTR_THIN_SHELL_FILE,
    FFI_RAW_PTR_OPS_FORBIDDEN_OUTSIDE_SHELL, FFI_REQUIRED_GUARD_CALLEES,
    M1_ALLOWED_STD_ENV_SRC_FILES, M1_ALLOWED_STD_OS_SRC_FILES, M4_ALLOWED_IGNORED_DOCTEST_FILES,
    M4_COMPILE_FAIL_SCAN_PREFIXES, WORKSPACE_CRATES,
};
use crate::scanner::{RepoTree, RustIr, TokKind};

const RUST_UNARY_DEREF_PRECEDING_KEYWORDS: &[&str] = &[
    "return", "match", "if", "else", "while", "for", "loop", "break", "continue", "in", "as",
    "ref", "mut", "const", "let", "yield", "unsafe", "move", "where",
];

fn check_m1_std_sub_capability(
    sub: &str,
    leaf: Option<&str>,
    is_wildcard: bool,
    line: usize,
    rel_path: &str,
    spec: &CrateSpec,
    violations: &mut Vec<String>,
) {
    let allow_fs = spec.allowed_std_fs_src_files.contains(&rel_path);
    let allow_net = spec.allowed_std_net_src_files.contains(&rel_path);
    let allow_time = spec.allowed_std_time_src_files.contains(&rel_path);
    let allow_process = spec.allowed_std_process_src_files.contains(&rel_path);
    let allow_os = M1_ALLOWED_STD_OS_SRC_FILES.contains(&rel_path);
    let allow_env = M1_ALLOWED_STD_ENV_SRC_FILES.contains(&rel_path);

    let msg = match sub {
        "fs" if !allow_fs => Some(format!(
            "Envelope Axiom M1 (capability monotonicity): {rel_path}:{line}: disallowed \
             `std::fs` reference in `{}`",
            spec.dir
        )),
        "net" if !allow_net => Some(format!(
            "Envelope Axiom M1 (capability monotonicity): {rel_path}:{line}: disallowed \
             `std::net` reference in `{}`",
            spec.dir
        )),
        "process" if !allow_process => Some(format!(
            "Envelope Axiom M1 (capability monotonicity): {rel_path}:{line}: disallowed \
             `std::process` reference in `{}`",
            spec.dir
        )),
        "os" if !allow_os => Some(format!(
            "Envelope Axiom M1 (capability monotonicity): {rel_path}:{line}: disallowed \
             `std::os` reference in `{}` (confined to M1_ALLOWED_STD_OS_SRC_FILES)",
            spec.dir
        )),
        "env" if !allow_env => Some(format!(
            "Envelope Axiom M1 (capability monotonicity): {rel_path}:{line}: disallowed \
             `std::env` reference in `{}` (confined to M1_ALLOWED_STD_ENV_SRC_FILES)",
            spec.dir
        )),
        "time" if !allow_time => {
            let allowed_duration = !is_wildcard && leaf == Some("Duration");
            (!allowed_duration).then(|| {
                format!(
                    "Envelope Axiom M1 (capability monotonicity): {rel_path}:{line}: disallowed \
                     `std::time` reference in `{}` (only `std::time::Duration` is permitted)",
                    spec.dir
                )
            })
        }
        _ => None,
    };
    if let Some(m) = msg
        && !violations.contains(&m)
    {
        violations.push(m);
    }
}

/// Checks Axiom M1 on one production source file using its pre-parsed [`RustIr`].
///
/// Rejects:
/// - Any fail-closed `RustIr` parse error (unbalanced braces, unclosed `#[cfg(test)]`, etc.)
/// - `extern crate std` / `extern crate core` (with or without `as ...`)
/// - `use std as ...`, `use std::*`, `use core as ...`, `use core::*`
/// - `#[path = "..."]` module redirection and `include!(...)` source splicing
/// - Brace-expanded `use std::{...}` and inline `std::{fs, net, time, process, os, env}` paths
///   violating the crate's Default-Deny capability set (normalized across `r#` raw idents).
pub fn audit_axiom_m1_source(
    source: &str,
    ir: &RustIr,
    rel_path: &str,
    spec: &CrateSpec,
) -> Vec<String> {
    let mut violations = Vec::new();
    for err in &ir.parse_errors {
        violations.push(format!(
            "Envelope Axiom M1 (RustIr fail-closed): {rel_path}:{}: {}",
            err.line, err.message
        ));
    }

    // 1. Ban `extern crate std` / `extern crate core` in System production `src/`.
    for ext in ir.extract_prod_extern_crate_aliases(source) {
        if BANNED_STD_ALIAS_OR_WILDCARD_ROOTS.contains(&ext.crate_name.as_str()) {
            violations.push(format!(
                "Envelope Axiom M1 (capability monotonicity): {rel_path}:{}: `extern crate {}` is \
                 forbidden in System production code",
                ext.line, ext.crate_name
            ));
        }
    }

    // 2. Ban `#[path = "..."]` module inclusion and `include!(...)` macro splicing in `src/`.
    for attr in ir.iter_attributes(source, false) {
        if !attr.is_inner
            && (attr.compact.starts_with("[path=") || attr.compact.contains("::path="))
        {
            violations.push(format!(
                "Envelope Axiom M1 (source confinement): {rel_path}:{}: `#[path = ...]` is \
                 forbidden in System production code",
                attr.line
            ));
        }
    }
    for (line, macro_name) in ir.extract_prod_macro_calls(source) {
        if macro_name == "include" {
            violations.push(format!(
                "Envelope Axiom M1 (source confinement): {rel_path}:{line}: `include!()` is \
                 forbidden in System production code"
            ));
        }
    }

    // 3. Brace-expanded `use` paths.
    for entry in ir.extract_prod_use_paths(source) {
        let Some(root) = entry.segments.first().map(String::as_str) else {
            continue;
        };
        if BANNED_STD_ALIAS_OR_WILDCARD_ROOTS.contains(&root) {
            if entry.segments.len() == 1 && entry.alias.is_some() {
                violations.push(format!(
                    "Envelope Axiom M1 (capability monotonicity): {rel_path}:{}: aliasing \
                     `use {root} as ...` is forbidden in System production code",
                    entry.line
                ));
                continue;
            }
            if entry.segments.len() == 1 && entry.is_wildcard {
                violations.push(format!(
                    "Envelope Axiom M1 (capability monotonicity): {rel_path}:{}: wildcard \
                     `use {root}::*` is forbidden in System production code",
                    entry.line
                ));
                continue;
            }
        }
        if root != "std" {
            continue;
        }
        let Some(sub) = entry.segments.get(1).map(String::as_str) else {
            continue;
        };
        let leaf = entry.segments.get(2).map(String::as_str);
        check_m1_std_sub_capability(
            sub,
            leaf,
            entry.is_wildcard,
            entry.line,
            rel_path,
            spec,
            &mut violations,
        );
    }

    // 4. Inline `std::<cap>::...` token paths (e.g. `std::os::...`, `std::env::var`, `r#std::r#net`).
    let n = ir.tokens.len();
    for i in 0..n.saturating_sub(2) {
        let tok = ir.tokens[i];
        if ir.is_in_cfg_test(tok.start) || tok.kind != TokKind::Ident {
            continue;
        }
        if ir.ident_text(tok, source) != "std" {
            continue;
        }
        if i > 0 && ir.tokens[i - 1].kind == TokKind::DoubleColon {
            let prev_is_leading = i == 1
                || !matches!(
                    ir.tokens[i - 2].kind,
                    TokKind::Ident | TokKind::CloseParen | TokKind::CloseBracket
                );
            if !prev_is_leading {
                continue;
            }
        }
        if ir.tokens[i + 1].kind != TokKind::DoubleColon || ir.tokens[i + 2].kind != TokKind::Ident
        {
            continue;
        }
        let sub = ir.ident_text(ir.tokens[i + 2], source);
        let leaf = if i + 4 < n
            && ir.tokens[i + 3].kind == TokKind::DoubleColon
            && ir.tokens[i + 4].kind == TokKind::Ident
        {
            Some(ir.ident_text(ir.tokens[i + 4], source))
        } else {
            None
        };
        let is_wildcard = i + 4 < n
            && ir.tokens[i + 3].kind == TokKind::DoubleColon
            && ir.tokens[i + 4].kind == TokKind::Punct(b'*');
        check_m1_std_sub_capability(
            sub,
            leaf,
            is_wildcard,
            tok.line,
            rel_path,
            spec,
            &mut violations,
        );
    }

    violations
}

/// Checks whether token index `ident_idx` (a function/constructor call target followed by `(` or
/// `::<`) is rooted at `ffi_ptr::...` inside the `unsafe { ... }` block `[open_idx + 1, close_idx)`.
fn call_path_root_ident<'a>(
    ir: &RustIr,
    source: &'a str,
    ident_idx: usize,
    min_idx: usize,
) -> &'a str {
    let mut cur = ident_idx;
    while cur >= min_idx + 2
        && ir.tokens[cur - 1].kind == TokKind::DoubleColon
        && ir.tokens[cur - 2].kind == TokKind::Ident
    {
        cur -= 2;
    }
    ir.ident_text(ir.tokens[cur], source)
}

/// Checks whether `ext_fn` body `{ ... }` is strictly a single root call to an approved panic
/// guard (`ffi_guard(...)` / `ffi_guard_val(...)` / `catch_unwind(...)`, optionally path-qualified).
pub fn extern_c_body_has_root_guard(
    ir: &RustIr,
    source: &str,
    body_open_tok: usize,
    body_close_tok: usize,
) -> bool {
    let mut cur = body_open_tok + 1;
    if cur >= body_close_tok {
        return false;
    }
    // Allow optional path prefix like `crate::ffi_guard(` or `std::panic::catch_unwind(`.
    if ir.tokens[cur].kind == TokKind::DoubleColon {
        cur += 1;
    }
    let mut last_ident_idx = None;
    while cur < body_close_tok && ir.tokens[cur].kind == TokKind::Ident {
        last_ident_idx = Some(cur);
        if cur + 1 < body_close_tok && ir.tokens[cur + 1].kind == TokKind::DoubleColon {
            cur += 2;
            continue;
        }
        break;
    }
    let Some(callee_idx) = last_ident_idx else {
        return false;
    };
    let callee = ir.ident_text(ir.tokens[callee_idx], source);
    if !FFI_REQUIRED_GUARD_CALLEES.contains(&callee) {
        return false;
    }
    let open_p = callee_idx + 1;
    if open_p >= body_close_tok || ir.tokens[open_p].kind != TokKind::OpenParen {
        return false;
    }
    let Some(close_p) = ir.tokens[open_p].pair else {
        return false;
    };
    close_p + 1 == body_close_tok
        || (close_p + 2 == body_close_tok && ir.tokens[close_p + 1].kind == TokKind::Punct(b';'))
}

/// Checks Axiom M3a (FFI pointer flow isolation & token-based `extern "C"` panic-guard) on one
/// `crates/ffi/src/*.rs` file using its pre-parsed [`RustIr`].
pub fn audit_axiom_m3a_ffi_source(source: &str, ir: &RustIr, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let is_ptr_shell = rel_path == FFI_PTR_THIN_SHELL_FILE;

    // 1. Token-based multi-line `*const ... as *mut` and bare `as *mut` prohibition.
    for lineno in ir.find_const_to_mut_casts(source) {
        violations.push(format!(
            "Envelope Axiom M3a (FFI pointer flow): {rel_path}:{lineno}: disallowed `*const` to \
             `*mut` cast"
        ));
    }
    for lineno in ir.find_bare_as_mut_ptr_casts(source) {
        if !is_ptr_shell {
            violations.push(format!(
                "Envelope Axiom M3a (FFI pointer flow): {rel_path}:{lineno}: raw `as *mut` cast \
                 is forbidden outside `{FFI_PTR_THIN_SHELL_FILE}`"
            ));
        }
    }

    // 2. Outside `ffi_ptr.rs`, every `unsafe { ... }` block may ONLY invoke `ffi_ptr::*`
    //    constructors (plus safe `Ok`/`Err`/`Some` and `.get()`/`.is_null()`).
    if !is_ptr_shell {
        for (kw_idx, open_idx, close_idx) in ir.iter_prod_unsafe_blocks(source) {
            let block_line = ir.tokens[kw_idx].line;
            if !ALLOWED_FFI_UNSAFE_FILES.contains(&rel_path) {
                violations.push(format!(
                    "Envelope Axiom M3a (FFI pointer flow): {rel_path}:{block_line}: `unsafe` \
                     block is forbidden in non-allowlisted FFI module"
                ));
                continue;
            }
            let mut saw_ffi_ptr_call = false;
            let mut i = open_idx + 1;
            while i < close_idx {
                let tok = ir.tokens[i];
                let text = ir.ident_text(tok, source);
                if tok.kind == TokKind::Ident
                    && text == "ffi_ptr"
                    && ir.tokens.get(i + 1).map(|t| t.kind) == Some(TokKind::DoubleColon)
                {
                    saw_ffi_ptr_call = true;
                }
                if tok.kind == TokKind::Ident
                    && FFI_RAW_PTR_OPS_FORBIDDEN_OUTSIDE_SHELL.contains(&text)
                {
                    violations.push(format!(
                        "Envelope Axiom M3a (FFI pointer flow): {rel_path}:{}: raw pointer \
                         operation `{text}` inside `unsafe` is confined to \
                         `{FFI_PTR_THIN_SHELL_FILE}`",
                        tok.line
                    ));
                }
                if tok.kind == TokKind::Punct(b'*') {
                    // Reject unary pointer dereference `*ptr` inside `unsafe` outside `ffi_ptr.rs`,
                    // including keyword-preceded forms such as `return *p`, `if *p`, `match *p`.
                    let looks_binary = if i > open_idx + 1 {
                        let prev = ir.tokens[i - 1];
                        match prev.kind {
                            TokKind::Number | TokKind::CloseParen | TokKind::CloseBracket => true,
                            TokKind::Ident => !RUST_UNARY_DEREF_PRECEDING_KEYWORDS
                                .contains(&ir.ident_text(prev, source)),
                            _ => false,
                        }
                    } else {
                        false
                    };
                    if !looks_binary {
                        violations.push(format!(
                            "Envelope Axiom M3a (FFI pointer flow): {rel_path}:{}: raw pointer \
                             dereference inside `unsafe` is confined to \
                             `{FFI_PTR_THIN_SHELL_FILE}`",
                            tok.line
                        ));
                    }
                }
                // Whitelist all function and method calls inside `unsafe` outside `ffi_ptr.rs`.
                if tok.kind == TokKind::Ident
                    && !RUST_UNARY_DEREF_PRECEDING_KEYWORDS.contains(&text)
                {
                    let is_call_like = ir
                        .tokens
                        .get(i + 1)
                        .is_some_and(|t| t.kind == TokKind::OpenParen)
                        || (ir.tokens.get(i + 1).map(|t| t.kind) == Some(TokKind::DoubleColon)
                            && ir.tokens.get(i + 2).map(|t| t.kind) == Some(TokKind::Punct(b'<')));
                    if is_call_like {
                        let is_method =
                            i > open_idx + 1 && ir.tokens[i - 1].kind == TokKind::Punct(b'.');
                        if is_method {
                            if !FFI_ALLOWED_UNSAFE_OUTSIDE_SHELL_METHODS.contains(&text) {
                                violations.push(format!(
                                    "Envelope Axiom M3a (FFI pointer flow): {rel_path}:{}: \
                                     non-whitelisted method `.{text}()` inside `unsafe` is \
                                     confined to `{FFI_PTR_THIN_SHELL_FILE}`",
                                    tok.line
                                ));
                            }
                        } else {
                            let root = call_path_root_ident(ir, source, i, open_idx + 1);
                            let allowed_free = root == "ffi_ptr"
                                || (root == text
                                    && FFI_ALLOWED_UNSAFE_OUTSIDE_SHELL_FREE_CALLS.contains(&text));
                            if !allowed_free {
                                violations.push(format!(
                                    "Envelope Axiom M3a (FFI pointer flow): {rel_path}:{}: \
                                     non-whitelisted call `{text}(...)` inside `unsafe` outside \
                                     `{FFI_PTR_THIN_SHELL_FILE}` (only `ffi_ptr::*` is permitted)",
                                    tok.line
                                ));
                            }
                        }
                    }
                }
                i += 1;
            }
            if !saw_ffi_ptr_call {
                violations.push(format!(
                    "Envelope Axiom M3a (FFI pointer flow): {rel_path}:{block_line}: raw `unsafe` \
                     block outside `{FFI_PTR_THIN_SHELL_FILE}` must delegate strictly through \
                     `ffi_ptr::*`"
                ));
            }
        }
    }

    // 3. Token-based verification that EVERY `pub` / `#[no_mangle]` `extern "C"` / `"C-unwind"`
    //    export wraps its ENTIRE body at the root in `ffi_guard(...)` / `ffi_guard_val(...)` /
    //    `catch_unwind(...)`.
    for ext_fn in ir.extract_pub_extern_c_fns(source) {
        if !extern_c_body_has_root_guard(ir, source, ext_fn.body_open_tok, ext_fn.body_close_tok) {
            violations.push(format!(
                "Envelope Axiom M3a (extern \"C\" panic guard): {rel_path}:{}: `{}extern \
                 \"C\" fn {}` must wrap its entire body at the root in `ffi_guard(...)` / \
                 `ffi_guard_val(...)` / `catch_unwind(...)`",
                ext_fn.line,
                if ext_fn.is_unsafe { "unsafe " } else { "" },
                ext_fn.name
            ));
        }
    }

    violations
}

/// Checks Axiom M4 (bare `compile_fail` and disallowed `ignore`/`no_run` doctests) on one file.
pub fn audit_axiom_m4_doctests(source: &str, rel_path: &str) -> Vec<String> {
    let allow_ignored = M4_ALLOWED_IGNORED_DOCTEST_FILES.contains(&rel_path);
    RustIr::find_disallowed_doctests(source)
        .into_iter()
        .filter_map(|(lineno, reason)| match reason {
            "bare_compile_fail" => Some(format!(
                "Envelope Axiom M4 (non-vacuous proof witness): {rel_path}:{lineno}: bare \
                 ```` ```compile_fail ```` doctest must pin a rustc error code (e.g. \
                 ```` ```compile_fail,E0277 ````)"
            )),
            "ignore" | "no_run" if !allow_ignored => Some(format!(
                "Envelope Axiom M4 (non-vacuous proof witness): {rel_path}:{lineno}: disallowed \
                 ```` ```{reason} ```` doctest fence (not allowlisted)"
            )),
            _ => None,
        })
        .collect()
}

/// Runs active `Envelope Axioms` (`M1`, `M3a`, `M4`) for a single crate (`--check-crate`).
pub fn check_single_crate_envelope_axioms(
    repo_root: &Path,
    tree: &RepoTree,
    spec: &CrateSpec,
) -> Vec<String> {
    let mut violations = Vec::new();
    let crate_prefix = format!("{}/", spec.dir);
    let src_prefix = format!("{}/src/", spec.dir);
    for file in &tree.files {
        let rel = file.rel.as_str();
        if !rel.starts_with(&crate_prefix) || !rel.ends_with(".rs") {
            continue;
        }
        let parsed = match tree.get_or_parse_rs(repo_root, rel) {
            Ok(p) => p,
            Err(e) => {
                violations.push(format!("Envelope Axiom M1: {e}"));
                continue;
            }
        };
        for err in &parsed.ir.parse_errors {
            violations.push(format!(
                "Envelope Axiom M1 (RustIr fail-closed): {rel}:{}: {}",
                err.line, err.message
            ));
        }
        violations.extend(audit_axiom_m4_doctests(&parsed.source, rel));
        if spec.boundary_role != BoundaryRole::Envelope && rel.starts_with(&src_prefix) {
            violations.extend(audit_axiom_m1_source(&parsed.source, &parsed.ir, rel, spec));
        }
        if spec.dir == "crates/ffi" && rel.starts_with(&src_prefix) {
            violations.extend(audit_axiom_m3a_ffi_source(&parsed.source, &parsed.ir, rel));
        }
    }
    violations
}

/// Runs all active `Envelope Axioms` gates (`M1`, `M3a`, `M4`) across `repo_root` using the
/// single shared [`RepoTree`] `RustIr` cache.
pub fn check_envelope_axioms(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    let is_active = |target: EnvelopeAxiomId| {
        ENVELOPE_AXIOMS
            .iter()
            .any(|ax| ax.id == target && ax.active)
    };
    let run_m1 = is_active(EnvelopeAxiomId::M1CapabilityMonotonicity);
    let _run_m2 = is_active(EnvelopeAxiomId::M2RelativeTopology);
    let run_m3a = is_active(EnvelopeAxiomId::M3aFfiPointerFlow);
    let _run_m3b = is_active(EnvelopeAxiomId::M3bTransitiveTypeClosure);
    let run_m4 = is_active(EnvelopeAxiomId::M4NonVacuousProofWitness);

    // 1. Parse every active `.rs` file once into the shared `RepoTree` cache and fail closed on
    //    any syntax/delimiter error + Axiom M4 bare `compile_fail` doctests.
    for file in &tree.files {
        let rel = file.rel.as_str();
        if !rel.ends_with(".rs") {
            continue;
        }
        let in_scope = M4_COMPILE_FAIL_SCAN_PREFIXES
            .iter()
            .any(|p| rel.starts_with(p));
        if !in_scope {
            continue;
        }
        let parsed = match tree.get_or_parse_rs(repo_root, rel) {
            Ok(p) => p,
            Err(e) => {
                violations.push(format!("Envelope Axiom M1: {e}"));
                continue;
            }
        };
        if run_m1 {
            for err in &parsed.ir.parse_errors {
                violations.push(format!(
                    "Envelope Axiom M1 (RustIr fail-closed): {rel}:{}: {}",
                    err.line, err.message
                ));
            }
        }
        if run_m4 {
            violations.extend(audit_axiom_m4_doctests(&parsed.source, rel));
        }
    }

    // 2. Axiom M1 across all System crate production `src/**/*.rs` files (cached hits).
    if run_m1 {
        for spec in WORKSPACE_CRATES {
            if spec.boundary_role == BoundaryRole::Envelope {
                continue;
            }
            let src_prefix = format!("{}/src/", spec.dir);
            for file in &tree.files {
                let rel = file.rel.as_str();
                if !rel.starts_with(&src_prefix) || !rel.ends_with(".rs") {
                    continue;
                }
                if let Ok(parsed) = tree.get_or_parse_rs(repo_root, rel) {
                    violations.extend(audit_axiom_m1_source(&parsed.source, &parsed.ir, rel, spec));
                }
            }
        }
    }

    // 3. Axiom M3a across all `crates/ffi/src/**/*.rs` files (cached hits).
    if run_m3a {
        for file in &tree.files {
            let rel = file.rel.as_str();
            if !rel.starts_with("crates/ffi/src/") || !rel.ends_with(".rs") {
                continue;
            }
            if let Ok(parsed) = tree.get_or_parse_rs(repo_root, rel) {
                violations.extend(audit_axiom_m3a_ffi_source(&parsed.source, &parsed.ir, rel));
            }
        }
    }

    violations
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envelope::{ENVELOPE_AXIOMS, EnvelopeAxiomId};
    use crate::gates::unsafe_constitution::has_unconditional_forbid_unsafe;
    use crate::scanner::extract_non_test_code;

    fn spec_for(dir: &str) -> &'static CrateSpec {
        WORKSPACE_CRATES
            .iter()
            .find(|s| s.dir == dir)
            .expect("crate spec")
    }

    #[test]
    fn envelope_axioms_ledger_has_all_four_axioms_and_unique_codes() {
        let codes: std::collections::BTreeSet<&str> =
            ENVELOPE_AXIOMS.iter().map(|a| a.code).collect();
        assert_eq!(codes.len(), ENVELOPE_AXIOMS.len());
        assert!(
            ENVELOPE_AXIOMS
                .iter()
                .any(|a| { a.id == EnvelopeAxiomId::M1CapabilityMonotonicity && a.active })
        );
        assert!(
            ENVELOPE_AXIOMS
                .iter()
                .any(|a| { a.id == EnvelopeAxiomId::M3aFfiPointerFlow && a.active })
        );
        assert!(
            ENVELOPE_AXIOMS
                .iter()
                .any(|a| { a.id == EnvelopeAxiomId::M4NonVacuousProofWitness && a.active })
        );
    }

    #[test]
    fn adversarial_positive_and_negative_controls_for_rust_ir_and_axioms_m1_m3a_m4() {
        // 1. Same-line smuggling after `#[cfg(test)] mod t {}` MUST NOT be blanked.
        let smuggled =
            "#[cfg(test)] mod t {} pub fn evil() { let _ = std::net::TcpStream::connect(\"\"); }\n";
        let prod = extract_non_test_code(smuggled);
        assert!(
            prod.contains("pub fn evil") && prod.contains("TcpStream"),
            "same-line production code after #[cfg(test)] was wrongly blanked: `{prod}`"
        );

        // 2. Unbalanced `{` MUST fail closed with IrError.
        let unbalanced = "#[cfg(test)] mod t { fn a() { let x = 1; }\npub fn hidden() {}\n";
        let ir_bad = RustIr::parse(unbalanced);
        assert!(
            !ir_bad.parse_errors.is_empty(),
            "expected fail-closed IrError on unbalanced brace"
        );
        let host_spec = spec_for("crates/host");
        let unbal_hits =
            audit_axiom_m1_source(unbalanced, &ir_bad, "crates/host/src/x.rs", host_spec);
        assert!(
            unbal_hits.iter().any(|h| h.contains("RustIr fail-closed")),
            "expected M1 fail-closed error, got: {unbal_hits:?}"
        );

        // 3. `use std as s;`, `use std::*;`, `use core as c;`, and `use std::{env};` MUST FAIL.
        for bad_use in [
            "use std as s;\npub fn f() { let _ = s::net::TcpStream::connect(\"x\"); }\n",
            "use std::*;\npub fn f() {}\n",
            "use core as c;\npub fn f() {}\n",
            "use std::{env};\npub fn f() {}\n",
            "use std::{io, fs::{File}};\npub fn f() {}\n",
            "use std::{time::{Duration, Instant}};\npub fn f() {}\n",
        ] {
            let ir = RustIr::parse(bad_use);
            assert!(
                ir.parse_errors.is_empty(),
                "valid syntax should parse cleanly"
            );
            let hits = audit_axiom_m1_source(bad_use, &ir, "crates/host/src/bad.rs", host_spec);
            assert!(
                !hits.is_empty(),
                "expected Axiom M1 violation for `{bad_use}`, got none"
            );
        }
        // Negative control: `use std::time::Duration;` and `use std::collections::BTreeMap;` PASS.
        let ok_use = concat!(
            "use std::collections::BTreeMap;\n",
            "use std::time::Duration;\n",
            "pub fn ok() -> Duration { Duration::ZERO }\n",
        );
        let ir_ok = RustIr::parse(ok_use);
        assert!(
            audit_axiom_m1_source(ok_use, &ir_ok, "crates/host/src/ok.rs", host_spec).is_empty()
        );

        // 4. Multi-line `p\n as *mut u8`, `*const u8\n as *mut u8`, and nested
        //    `mod dummy { #![forbid(unsafe_code)] }` MUST FAIL.
        let multiline_cast = concat!(
            "#[allow(unsafe_code)]\n",
            "pub unsafe extern \"C\" fn bad(p: *const u8) -> i32 {\n",
            "    ffi_guard(|| {\n",
            "        let _q = p\n",
            "            as *mut u8;\n",
            "        0\n",
            "    })\n",
            "}\n",
        );
        let ir_cast = RustIr::parse(multiline_cast);
        let m3a_cast =
            audit_axiom_m3a_ffi_source(multiline_cast, &ir_cast, "crates/ffi/src/kernel.rs");
        assert!(
            m3a_cast.iter().any(|h| h.contains("as *mut")),
            "expected multi-line `as *mut` violation, got: {m3a_cast:?}"
        );

        let nested_forbid = "mod dummy { #![forbid(unsafe_code)] }\npub fn real() {}\n";
        assert!(
            !has_unconditional_forbid_unsafe(nested_forbid),
            "nested `mod dummy {{ #![forbid(unsafe_code)] }}` must NOT satisfy crate-top forbid"
        );
        assert!(has_unconditional_forbid_unsafe(
            "// header\n//! doc\n#![no_std]\n#![forbid(unsafe_code)]\npub fn real() {}\n"
        ));

        // Safe `pub extern "C" fn` without `ffi_guard` MUST FAIL M3a; spoofed `let ffi_guard = 1;` MUST FAIL.
        let unguarded_safe_c =
            "pub extern \"C\" fn raw_c() -> u32 { let ffi_guard = 1; ffi_guard }\n";
        let ir_safe_c = RustIr::parse(unguarded_safe_c);
        let m3a_safe_c =
            audit_axiom_m3a_ffi_source(unguarded_safe_c, &ir_safe_c, "crates/ffi/src/lib.rs");
        assert!(
            m3a_safe_c
                .iter()
                .any(|h| h.contains("extern \"C\" panic guard")),
            "expected unguarded safe extern \"C\" fn violation, got: {m3a_safe_c:?}"
        );

        // 5. Bare `compile_fail`, `ignore`, and `no_run` doctests MUST FAIL M4; pinned PASSES.
        let bare_cf = "/// ```compile_fail\n/// let x: u8 = \"bad\";\n/// ```\npub fn f() {}\n";
        assert_eq!(
            audit_axiom_m4_doctests(bare_cf, "crates/liminal/src/bad.rs").len(),
            1
        );
        let pinned_cf =
            "/// ```compile_fail,E0277\n/// let x: u8 = \"bad\";\n/// ```\npub fn f() {}\n";
        assert!(audit_axiom_m4_doctests(pinned_cf, "crates/liminal/src/ok.rs").is_empty());
        for bad_doc in [
            "/// ```ignore\n/// fn skipped() {}\n/// ```\npub fn a() {}\n",
            "/// ```rust,no_run\n/// fn unrun() {}\n/// ```\npub fn b() {}\n",
            "/// ````compile_fail\n/// let x = 1;\n/// ````\npub fn c() {}\n",
            "/**\n * ```ignore\n * fn block_skip() {}\n * ```\n */\npub fn d() {}\n",
        ] {
            assert!(
                !audit_axiom_m4_doctests(bad_doc, "crates/liminal/src/bad.rs").is_empty(),
                "expected M4 doctest violation for `{bad_doc}`"
            );
        }

        // 6. Raw `unsafe { *p }` outside `crates/ffi/src/ffi_ptr.rs` MUST FAIL M3a; delegating
        //    strictly to `ffi_ptr::InRef::from_raw(p)` MUST PASS.
        let raw_outside = concat!(
            "#[allow(unsafe_code)]\n",
            "pub unsafe extern \"C\" fn leak(p: *const u32) -> i32 {\n",
            "    ffi_guard(|| {\n",
            "        // SAFETY: raw deref outside ffi_ptr.rs must be rejected.\n",
            "        let _v = unsafe { *p };\n",
            "        0\n",
            "    })\n",
            "}\n",
        );
        let ir_raw = RustIr::parse(raw_outside);
        let m3a_raw = audit_axiom_m3a_ffi_source(raw_outside, &ir_raw, "crates/ffi/src/kernel.rs");
        assert!(
            m3a_raw.iter().any(|h| h.contains("ffi_ptr.rs")),
            "expected raw unsafe block outside ffi_ptr.rs violation, got: {m3a_raw:?}"
        );

        let clean_delegated = concat!(
            "#[allow(unsafe_code)]\n",
            "pub unsafe extern \"C\" fn ok(p: *const u32) -> i32 {\n",
            "    ffi_guard(|| {\n",
            "        // SAFETY: delegates strictly to audited ffi_ptr primitive.\n",
            "        let _v = unsafe { ffi_ptr::InRef::from_raw(p) };\n",
            "        0\n",
            "    })\n",
            "}\n",
        );
        let ir_del = RustIr::parse(clean_delegated);
        let m3a_del =
            audit_axiom_m3a_ffi_source(clean_delegated, &ir_del, "crates/ffi/src/kernel.rs");
        assert!(
            m3a_del.is_empty(),
            "clean ffi_ptr::* delegation should pass M3a, got: {m3a_del:?}"
        );

        // 7. RepoTree RustIr cache parses each `.rs` file once and reuses the cached Arc.
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let tree = RepoTree::scan(root).expect("scan repo");
        assert_eq!(tree.cached_rs_count(), 0);
        let p1 = tree
            .get_or_parse_rs(root, "crates/liminal/src/lib.rs")
            .expect("parse lib.rs");
        let p2 = tree
            .get_or_parse_rs(root, "crates/liminal/src/lib.rs")
            .expect("cache hit lib.rs");
        assert_eq!(tree.cached_rs_count(), 1);
        assert!(std::sync::Arc::ptr_eq(&p1, &p2));
    }

    #[test]
    fn adversarial_controls_for_track_e_rust_ir_and_m1_m3a_bypasses() {
        let host_spec = spec_for("crates/host");

        // E1-1: Escaped backslash `'\\'` and quote `'\''` MUST NOT blind subsequent code.
        let char_blind = concat!(
            "pub fn f() -> [char; 2] {\n",
            "    let a = ['\\\\', '\"'];\n",
            "    let _ = std::net::TcpStream::connect(\"127.0.0.1:80\");\n",
            "    let b = ['\\'', '\"'];\n",
            "    let _ = unsafe { a[0] };\n",
            "    b\n",
            "}\n",
        );
        let prod = extract_non_test_code(char_blind);
        assert!(
            prod.contains("TcpStream") && prod.contains("unsafe"),
            "escaped char literals blinded trailing code: `{prod}`"
        );
        let ir_cb = RustIr::parse(char_blind);
        assert!(ir_cb.parse_errors.is_empty());
        assert!(
            !audit_axiom_m1_source(char_blind, &ir_cb, "crates/host/src/x.rs", host_spec)
                .is_empty()
        );

        // E1-2: `#[cfg(test)] const fn` MUST NOT swallow following production items.
        let const_fn_cfg = concat!(
            "#[cfg(test)] const fn helper() -> u32 { 7 }\n",
            "pub fn sneaky() { let _ = std::net::TcpStream::connect(\"x\"); }\n",
        );
        let prod_cf = extract_non_test_code(const_fn_cfg);
        assert!(
            prod_cf.contains("sneaky") && prod_cf.contains("TcpStream"),
            "#[cfg(test)] const fn swallowed production code: `{prod_cf}`"
        );

        // E1-3: Block/struct/enum/match `#[cfg(test)]` MUST NOT cross enclosing delimiter.
        let struct_cfg = concat!(
            "pub struct S {\n",
            "    #[cfg(test)]\n",
            "    pub test_only: BTreeMap<u8, u8>,\n",
            "    pub prod_field: u8,\n",
            "}\n",
            "pub fn after_struct() { let _ = std::fs::read(\"x\"); }\n",
        );
        let ir_sc = RustIr::parse(struct_cfg);
        assert!(ir_sc.parse_errors.is_empty(), "{:?}", ir_sc.parse_errors);
        let prod_sc = ir_sc.render_code_preserve_lines(struct_cfg, false, false, true);
        assert!(prod_sc.contains("prod_field") && prod_sc.contains("after_struct"));
        assert!(!prod_sc.contains("test_only"));

        let last_field_cfg = "pub struct T { #[cfg(test)] x: u8 }\npub fn live() {}\n";
        let ir_lf = RustIr::parse(last_field_cfg);
        assert!(ir_lf.parse_errors.is_empty(), "{:?}", ir_lf.parse_errors);
        let prod_lf = ir_lf.render_code_preserve_lines(last_field_cfg, false, false, true);
        assert!(prod_lf.contains("live") && prod_lf.contains('}'));

        // E1-4: Raw identifiers `r#std::r#net` MUST be normalized and caught by M1.
        let raw_ident_bypass = "use r#std::r#net::TcpStream;\npub fn f() {}\n";
        let ir_ri = RustIr::parse(raw_ident_bypass);
        assert!(
            !audit_axiom_m1_source(raw_ident_bypass, &ir_ri, "crates/host/src/x.rs", host_spec)
                .is_empty()
        );

        // E1-5: Rust 2024 `impl Trait + use<'a>` MUST NOT misparse as `use` item.
        let capture_src = concat!(
            "pub fn iter<'a>(s: &'a [u8]) -> impl Iterator<Item = u8> + use<'a> {\n",
            "    s.iter().copied()\n",
            "}\n",
        );
        let ir_cap = RustIr::parse(capture_src);
        assert!(ir_cap.parse_errors.is_empty());
        assert!(ir_cap.extract_prod_use_paths(capture_src).is_empty());

        // E2-1..E2-4: `extern crate std`, `std::os`, `std::env`, `#[path = ...]`, `include!`.
        for bad_m1 in [
            "extern crate std as s;\npub fn f() {}\n",
            "extern crate core;\npub fn f() {}\n",
            "use std::os::unix::fs::MetadataExt;\npub fn f() {}\n",
            "pub fn f() { let _ = std::os::unix::fs::symlink(\"a\", \"b\"); }\n",
            "pub fn f() { let _ = std::env::var(\"SECRET\"); }\n",
            "#[path = \"../evil.rs\"]\nmod evil;\n",
            "include!(\"evil.rs\");\n",
        ] {
            let ir = RustIr::parse(bad_m1);
            let hits = audit_axiom_m1_source(bad_m1, &ir, "crates/host/src/bad.rs", host_spec);
            assert!(
                !hits.is_empty(),
                "expected Axiom M1 violation for `{bad_m1}`, got none"
            );
        }

        // E3-1..E3-3: `return *p`, non-whitelisted calls (`ptr::read`, `.as_ref()`,
        // `.wrapping_add()`), and non-root `ffi_guard` MUST FAIL M3a.
        for bad_m3a in [
            concat!(
                "#[allow(unsafe_code)]\n",
                "pub unsafe extern \"C\" fn a(p: *const u32) -> u32 {\n",
                "    ffi_guard_val(0, || {\n",
                "        unsafe { let _ = ffi_ptr::InRef::from_raw(p); return *p; }\n",
                "    })\n",
                "}\n",
            ),
            concat!(
                "#[allow(unsafe_code)]\n",
                "pub unsafe extern \"C\" fn b(p: *const u32) -> i32 {\n",
                "    ffi_guard(|| {\n",
                "        unsafe { let _ = ffi_ptr::InRef::from_raw(p); let _ = core::ptr::read(p); }\n",
                "        0\n",
                "    })\n",
                "}\n",
            ),
            concat!(
                "#[allow(unsafe_code)]\n",
                "pub unsafe extern \"C\" fn c(p: *const u32) -> i32 {\n",
                "    ffi_guard(|| {\n",
                "        unsafe { let _ = ffi_ptr::InRef::from_raw(p); let _ = p.as_ref(); }\n",
                "        0\n",
                "    })\n",
                "}\n",
            ),
            concat!(
                "#[allow(unsafe_code)]\n",
                "pub unsafe extern \"C\" fn d(p: *const u32) -> i32 {\n",
                "    let _panic_before_guard = p.is_null();\n",
                "    ffi_guard(|| 0)\n",
                "}\n",
            ),
            concat!(
                "#[unsafe(no_mangle)]\n",
                "extern \"C-unwind\" fn unguarded_c_unwind() -> i32 { 0 }\n",
            ),
        ] {
            let ir = RustIr::parse(bad_m3a);
            let hits = audit_axiom_m3a_ffi_source(bad_m3a, &ir, "crates/ffi/src/kernel.rs");
            assert!(
                !hits.is_empty(),
                "expected Axiom M3a violation for `{bad_m3a}`, got none"
            );
        }

        // E4-4: `extract_prod_type_defs` extracts structs, enums, derives, and field type idents.
        let type_src = concat!(
            "#[derive(Clone, Debug)]\n",
            "#[cfg_attr(all(), derive(PartialEq))]\n",
            "pub struct Sample { pub a: String, b: u32 }\n",
            "pub enum ErrKind { Code(u16), Msg(PathBuf) }\n",
        );
        let ir_td = RustIr::parse(type_src);
        let defs = ir_td.extract_prod_type_defs(type_src);
        assert_eq!(defs.len(), 2);
        assert_eq!(defs[0].name, "Sample");
        assert!(defs[0].derives.contains(&"Debug".to_string()));
        assert!(defs[0].derives.contains(&"PartialEq".to_string()));
        assert!(defs[0].body_type_idents.iter().any(|(_, t)| t == "String"));
        assert_eq!(defs[1].name, "ErrKind");
        assert!(defs[1].is_enum);
        assert!(defs[1].body_type_idents.iter().any(|(_, t)| t == "PathBuf"));
    }
}
