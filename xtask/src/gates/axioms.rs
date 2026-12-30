// name: xtask/src/gates/axioms.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Envelope Axioms` static enforcer (`EA-01`, `EA-03`, `EA-04`, `EA-05`) operating over the
//! shared [`RepoTree`] [`RustIr`] parse cache (`EA-02` runs in `gates/dag.rs`).
//!
//! - **Fail-closed `RustIr` syntax gate**: rejects any unclosed comment, literal, delimiter, or
//!   `#[cfg(test)]` item across all active `.rs` files.
//! - **Axiom EA-01 (Capability Monotonicity)**: bans `use std as ...`, `use std::*`,
//!   `use core as ...`, `use core::*` in `System` `src/` and checks brace-expanded `use std::{...}`
//!   paths against each crate's Default-Deny capability set (`fs`, `net`, `time`, `process`, `env`).
//! - **Axiom EA-03 (FFI Pointer Flow)**: isolates raw pointer dereferencing, offset arithmetic,
//!   and `slice::from_raw_parts*` strictly to `substrate/interpretation/ffi/src/ffi_ptr.rs`; requires every
//!   `unsafe { ... }` block outside `ffi_ptr.rs` inside `substrate/interpretation/ffi/src/` to delegate exclusively
//!   to `ffi_ptr::*`; enforces token-based `*const -> *mut` prohibition and `ffi_guard` wrapping
//!   on all `pub [unsafe] extern "C" fn` exports.
//! - **Axiom EA-04 (Transitive Security Type Closure)**: enforces transitive `struct`+`enum` payload
//!   purity on `forbid_raw_string` security errors + `SlotHookError`, secret-type derive/Move-only
//!   and `impl Confined*` raw-return bans, non-vacuous `impl Drop` scrub duty, and `PublicOnly`
//!   match-arm / `public_*` function isolation.
//! - **Axiom EA-05 (Non-Vacuous Proof Witness)**: bans bare ```` ```compile_fail ```` doctests
//!   lacking an explicit rustc error code (e.g., `,E0277`).

use std::path::Path;

use crate::envelope::{
    ALLOWED_FFI_UNSAFE_FILES, BANNED_STD_ALIAS_OR_WILDCARD_ROOTS, BoundaryRole, CrateSpec,
    EA01_ALLOWED_STD_ENV_SRC_FILES, EA01_ALLOWED_STD_OS_SRC_FILES,
    EA05_ALLOWED_IGNORED_DOCTEST_FILES, EA05_COMPILE_FAIL_SCAN_PREFIXES, ENVELOPE_AXIOMS,
    EnvelopeAxiomId, FFI_ALLOWED_UNSAFE_OUTSIDE_SHELL_FREE_CALLS,
    FFI_ALLOWED_UNSAFE_OUTSIDE_SHELL_METHODS, FFI_PTR_THIN_SHELL_FILE,
    FFI_RAW_PTR_OPS_FORBIDDEN_OUTSIDE_SHELL, FFI_REQUIRED_GUARD_CALLEES, WORKSPACE_CRATES,
};
use crate::gates::axioms_ea04::run_ea04_for_scope;
use crate::scanner::{RepoTree, RustIr, TokKind};

const RUST_UNARY_DEREF_PRECEDING_KEYWORDS: &[&str] = &[
    "return", "match", "if", "else", "while", "for", "loop", "break", "continue", "in", "as",
    "ref", "mut", "const", "let", "yield", "unsafe", "move", "where",
];

fn split_attr_top_level_items(inner: &str) -> Vec<&str> {
    let bytes = inner.as_bytes();
    let mut items = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
            }
            b'r' if i + 1 < bytes.len() && matches!(bytes[i + 1], b'#' | b'"') => {
                let mut hashes = 0usize;
                let mut j = i + 1;
                while j < bytes.len() && bytes[j] == b'#' {
                    hashes += 1;
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'"' {
                    j += 1;
                    while j < bytes.len() {
                        if bytes[j] == b'"'
                            && bytes[j + 1..].len() >= hashes
                            && bytes[j + 1..j + 1 + hashes].iter().all(|&b| b == b'#')
                        {
                            j += 1 + hashes;
                            break;
                        }
                        j += 1;
                    }
                    i = j;
                } else {
                    i += 1;
                }
            }
            b'(' | b'[' | b'{' => {
                depth += 1;
                i += 1;
            }
            b')' | b']' | b'}' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b',' if depth == 0 => {
                let seg = inner[start..i].trim();
                if !seg.is_empty() {
                    items.push(seg);
                }
                start = i + 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    let tail = inner[start..].trim();
    if !tail.is_empty() {
        items.push(tail);
    }
    items
}

fn attr_item_has_path_redirection(item: &str) -> bool {
    let trimmed = item.trim();
    if let Some(eq_idx) = trimmed.find('=') {
        let before_eq = &trimmed[..eq_idx];
        if !before_eq.contains('(') && !before_eq.contains('"') {
            return before_eq == "path" || before_eq.ends_with("::path");
        }
    }
    if let Some(open_p) = trimmed.find('(')
        && trimmed.ends_with(')')
    {
        let head = &trimmed[..open_p];
        if head == "cfg_attr" || head.ends_with("::cfg_attr") {
            let inside = &trimmed[open_p + 1..trimmed.len() - 1];
            return split_attr_top_level_items(inside)
                .into_iter()
                .skip(1)
                .any(attr_item_has_path_redirection);
        }
    }
    false
}

fn compact_attr_has_path_redirection(compact: &str) -> bool {
    compact
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .is_some_and(attr_item_has_path_redirection)
}

fn check_ea01_std_sub_capability(
    sub: &str,
    leaf: Option<&str>,
    is_wildcard: bool,
    line: usize,
    rel_path: &str,
    spec: &CrateSpec,
    violations: &mut Vec<String>,
) {
    let disallowed_note = match sub {
        "fs" if !spec.allowed_std_fs_src_files.contains(&rel_path) => Some(""),
        "net" if !spec.allowed_std_net_src_files.contains(&rel_path) => Some(""),
        "process" if !spec.allowed_std_process_src_files.contains(&rel_path) => Some(""),
        "os" if !EA01_ALLOWED_STD_OS_SRC_FILES.contains(&rel_path) => {
            Some(" (confined to EA01_ALLOWED_STD_OS_SRC_FILES)")
        }
        "env" if !EA01_ALLOWED_STD_ENV_SRC_FILES.contains(&rel_path) => {
            Some(" (confined to EA01_ALLOWED_STD_ENV_SRC_FILES)")
        }
        "time"
            if !spec.allowed_std_time_src_files.contains(&rel_path)
                && (is_wildcard || leaf != Some("Duration")) =>
        {
            Some(" (only `std::time::Duration` is permitted)")
        }
        _ => None,
    };
    if let Some(note) = disallowed_note {
        let m = format!(
            "Envelope Axiom EA-01 (capability monotonicity): {rel_path}:{line}: disallowed \
             `std::{sub}` reference in `{}`{note}",
            spec.dir
        );
        if !violations.contains(&m) {
            violations.push(m);
        }
    }
}

/// Checks Axiom EA-01 on one production source file using its pre-parsed [`RustIr`].
///
/// Rejects:
/// - Any fail-closed `RustIr` parse error (unbalanced braces, unclosed `#[cfg(test)]`, etc.)
/// - `extern crate std` / `extern crate core` (with or without `as ...`)
/// - `use std as ...`, `use std::*`, `use core as ...`, `use core::*`
/// - `#[path = "..."]` module redirection and `include!(...)` source splicing
/// - Brace-expanded `use std::{...}` and inline `std::{fs, net, time, process, os, env}` paths
///   violating the crate's Default-Deny capability set (normalized across `r#` raw idents).
pub fn audit_axiom_ea01_source(
    source: &str,
    ir: &RustIr,
    rel_path: &str,
    spec: &CrateSpec,
) -> Vec<String> {
    let mut violations = Vec::new();
    for err in &ir.parse_errors {
        violations.push(format!(
            "Envelope Axiom EA-01 (RustIr fail-closed): {rel_path}:{}: {}",
            err.line, err.message
        ));
    }

    // 1. Ban `extern crate std` / `extern crate core` in System production `src/`.
    for ext in ir.extract_prod_extern_crate_aliases(source) {
        if BANNED_STD_ALIAS_OR_WILDCARD_ROOTS.contains(&ext.crate_name.as_str()) {
            violations.push(format!(
                "Envelope Axiom EA-01 (capability monotonicity): {rel_path}:{}: `extern crate \
                 {}` is forbidden in System production code",
                ext.line, ext.crate_name
            ));
        }
    }

    // 2. Ban `#[path = "..."]` module inclusion (including nested/multi-item `cfg_attr`) and
    //    `include!(...)` macro splicing in `src/`.
    for attr in ir.iter_attributes(source, false) {
        if !attr.is_inner && compact_attr_has_path_redirection(&attr.compact) {
            violations.push(format!(
                "Envelope Axiom EA-01 (source confinement): {rel_path}:{}: `#[path = ...]` is \
                 forbidden in System production code",
                attr.line
            ));
        }
    }
    for (line, macro_name) in ir.extract_prod_macro_calls(source) {
        if macro_name == "include" {
            violations.push(format!(
                "Envelope Axiom EA-01 (source confinement): {rel_path}:{line}: `include!()` is \
                 forbidden in System production code"
            ));
        }
    }

    // 3. Brace-expanded `use` aliases/wildcards on `std`/`core` + unified `std::<cap>` checks.
    for entry in ir.extract_prod_use_paths(source) {
        let Some(root) = entry.segments.first().map(String::as_str) else {
            continue;
        };
        if BANNED_STD_ALIAS_OR_WILDCARD_ROOTS.contains(&root) {
            if entry.segments.len() == 1 && entry.alias.is_some() {
                violations.push(format!(
                    "Envelope Axiom EA-01 (capability monotonicity): {rel_path}:{}: aliasing \
                     `use {root} as ...` is forbidden in System production code",
                    entry.line
                ));
            } else if entry.segments.len() == 1 && entry.is_wildcard {
                violations.push(format!(
                    "Envelope Axiom EA-01 (capability monotonicity): {rel_path}:{}: wildcard \
                     `use {root}::*` is forbidden in System production code",
                    entry.line
                ));
            }
        }
    }
    for (line, sub, leaf, is_wildcard) in ir.iter_prod_std_cap_refs(source) {
        check_ea01_std_sub_capability(
            &sub,
            leaf.as_deref(),
            is_wildcard,
            line,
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

/// Checks Axiom EA-03 (FFI pointer flow isolation & token-based `extern "C"` panic-guard) on one
/// `substrate/interpretation/ffi/src/*.rs` file using its pre-parsed [`RustIr`].
pub fn audit_axiom_ea03_ffi_source(source: &str, ir: &RustIr, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let is_ptr_shell = rel_path == FFI_PTR_THIN_SHELL_FILE;

    // 1. Token-based multi-line `*const ... as *mut` and bare `as *mut` prohibition.
    for lineno in ir.find_const_to_mut_casts(source) {
        violations.push(format!(
            "Envelope Axiom EA-03 (FFI pointer flow): {rel_path}:{lineno}: disallowed `*const` to \
             `*mut` cast"
        ));
    }
    for lineno in ir.find_bare_as_mut_ptr_casts(source) {
        if !is_ptr_shell {
            violations.push(format!(
                "Envelope Axiom EA-03 (FFI pointer flow): {rel_path}:{lineno}: raw `as *mut` cast \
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
                    "Envelope Axiom EA-03 (FFI pointer flow): {rel_path}:{block_line}: `unsafe` \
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
                        "Envelope Axiom EA-03 (FFI pointer flow): {rel_path}:{}: raw pointer \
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
                            "Envelope Axiom EA-03 (FFI pointer flow): {rel_path}:{}: raw pointer \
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
                                    "Envelope Axiom EA-03 (FFI pointer flow): {rel_path}:{}: \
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
                                    "Envelope Axiom EA-03 (FFI pointer flow): {rel_path}:{}: \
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
                    "Envelope Axiom EA-03 (FFI pointer flow): {rel_path}:{block_line}: raw \
                     `unsafe` block outside `{FFI_PTR_THIN_SHELL_FILE}` must delegate strictly \
                     through `ffi_ptr::*`"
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
                "Envelope Axiom EA-03 (extern \"C\" panic guard): {rel_path}:{}: `{}extern \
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

/// Checks Axiom EA-05 (bare `compile_fail` and disallowed `ignore`/`no_run` doctests) on one file.
pub fn audit_axiom_ea05_doctests(source: &str, rel_path: &str) -> Vec<String> {
    let allow_ignored = EA05_ALLOWED_IGNORED_DOCTEST_FILES.contains(&rel_path);
    RustIr::find_disallowed_doctests(source)
        .into_iter()
        .filter_map(|(lineno, reason)| match reason {
            "bare_compile_fail" => Some(format!(
                "Envelope Axiom EA-05 (non-vacuous proof witness): {rel_path}:{lineno}: bare \
                 ```` ```compile_fail ```` doctest must pin a rustc error code (e.g. \
                 ```` ```compile_fail,E0277 ````)"
            )),
            "ignore" | "no_run" if !allow_ignored => Some(format!(
                "Envelope Axiom EA-05 (non-vacuous proof witness): {rel_path}:{lineno}: \
                 disallowed ```` ```{reason} ```` doctest fence (not allowlisted)"
            )),
            _ => None,
        })
        .collect()
}

fn run_ea01_and_ea03_for_crate(
    repo_root: &Path,
    tree: &RepoTree,
    spec: &CrateSpec,
    run_ea01: bool,
    run_ea03: bool,
    violations: &mut Vec<String>,
) {
    let src_prefix = format!("{}/src/", spec.dir);
    for rel in tree.rs_files_under(&src_prefix) {
        let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
            continue;
        };
        if run_ea01 && spec.boundary_role != BoundaryRole::Envelope {
            violations.extend(audit_axiom_ea01_source(
                &parsed.source,
                &parsed.ir,
                rel,
                spec,
            ));
        }
        if run_ea03 && spec.dir == "substrate/interpretation/ffi" {
            violations.extend(audit_axiom_ea03_ffi_source(&parsed.source, &parsed.ir, rel));
        }
    }
}

fn check_parse_and_doctests(
    repo_root: &Path,
    tree: &RepoTree,
    rel: &str,
    run_ea01: bool,
    run_ea05: bool,
    violations: &mut Vec<String>,
) {
    let parsed = match tree.parsed_rust(repo_root, rel) {
        Ok(p) => p,
        Err(e) => {
            violations.push(format!("Envelope Axiom EA-01: {e}"));
            return;
        }
    };
    if run_ea01 {
        for err in &parsed.ir.parse_errors {
            violations.push(format!(
                "Envelope Axiom EA-01 (RustIr fail-closed): {rel}:{}: {}",
                err.line, err.message
            ));
        }
    }
    if run_ea05 {
        violations.extend(audit_axiom_ea05_doctests(&parsed.source, rel));
    }
}

/// Runs active `Envelope Axioms` (`EA-01`, `EA-03`, `EA-04`, `EA-05`) for a single crate
/// (`--check-crate`).
pub fn check_single_crate_envelope_axioms(
    repo_root: &Path,
    tree: &RepoTree,
    spec: &CrateSpec,
) -> Vec<String> {
    let mut violations = Vec::new();
    for rel in tree.rs_files_under(spec.dir) {
        check_parse_and_doctests(repo_root, tree, rel, true, true, &mut violations);
    }
    run_ea01_and_ea03_for_crate(repo_root, tree, spec, true, true, &mut violations);
    if spec.boundary_role != BoundaryRole::Envelope
        && ENVELOPE_AXIOMS
            .iter()
            .any(|ax| ax.id == EnvelopeAxiomId::Ea04TransitiveTypeClosure && ax.active)
    {
        let src_prefix = format!("{}/src/", spec.dir);
        run_ea04_for_scope(repo_root, tree, Some(&src_prefix), &mut violations);
    }
    violations
}

/// Runs all active `Envelope Axioms` gates (`EA-01`, `EA-03`, `EA-04`, `EA-05`) across `repo_root`
/// using the single shared [`RepoTree`] `RustIr` cache (`EA-02` runs in `gates/dag.rs`).
pub fn check_envelope_axioms(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    let is_active = |target: EnvelopeAxiomId| {
        ENVELOPE_AXIOMS
            .iter()
            .any(|ax| ax.id == target && ax.active)
    };
    let run_ea01 = is_active(EnvelopeAxiomId::Ea01CapabilityMonotonicity);
    let _run_ea02 = is_active(EnvelopeAxiomId::Ea02RelativeTopology);
    let run_ea03 = is_active(EnvelopeAxiomId::Ea03FfiPointerFlow);
    let run_ea04 = is_active(EnvelopeAxiomId::Ea04TransitiveTypeClosure);
    let run_ea05 = is_active(EnvelopeAxiomId::Ea05NonVacuousProofWitness);

    if run_ea05 {
        let ws_ver = crate::scanner::read_workspace_version(repo_root);
        violations.extend(crate::gates::excisions::audit_excision_lifecycle(
            crate::envelope::EXCISIONS,
            &ws_ver,
        ));
    }
    for file in &tree.files {
        let rel = file.rel.as_str();
        if rel.ends_with(".rs")
            && EA05_COMPILE_FAIL_SCAN_PREFIXES
                .iter()
                .any(|p| rel.starts_with(p))
        {
            check_parse_and_doctests(repo_root, tree, rel, run_ea01, run_ea05, &mut violations);
        }
    }
    for spec in WORKSPACE_CRATES {
        run_ea01_and_ea03_for_crate(repo_root, tree, spec, run_ea01, run_ea03, &mut violations);
    }
    if run_ea04 {
        run_ea04_for_scope(repo_root, tree, None, &mut violations);
    }
    violations
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envelope::ENVELOPE_AXIOMS;
    use crate::gates::constitution::has_unconditional_forbid_unsafe;
    use crate::scanner::ParsedRustFile;

    fn spec_for(dir: &str) -> &'static CrateSpec {
        WORKSPACE_CRATES
            .iter()
            .find(|s| s.dir == dir)
            .expect("crate spec")
    }

    #[test]
    fn envelope_axioms_ledger_has_all_five_axioms_and_unique_codes() {
        let codes: std::collections::BTreeSet<&str> =
            ENVELOPE_AXIOMS.iter().map(|a| a.code).collect();
        assert_eq!(codes.len(), ENVELOPE_AXIOMS.len());
        assert_eq!(ENVELOPE_AXIOMS.len(), 5);
        assert!(
            ENVELOPE_AXIOMS.iter().all(|a| a.active),
            "all 5 Envelope Axioms (EA-01..EA-05) must be ACTIVE"
        );
        for expected in ["EA-01", "EA-02", "EA-03", "EA-04", "EA-05"] {
            assert!(
                codes.contains(expected),
                "missing canonical Envelope Axiom code `{expected}`"
            );
        }
    }

    #[test]
    fn adversarial_positive_and_negative_controls_for_rust_ir_and_axioms_ea01_ea03_ea05() {
        let host_spec = spec_for("substrate/interpretation/runtime");
        let rt_bad = "substrate/interpretation/runtime/src/bad.rs";
        let ffi_krn = "substrate/interpretation/ffi/src/kernel.rs";
        let lim_bad = "substrate/abstraction/liminal/src/bad.rs";
        let ea01 = |src: &str| audit_axiom_ea01_source(src, &RustIr::parse(src), rt_bad, host_spec);
        let ea03 = |src: &str, p: &str| audit_axiom_ea03_ffi_source(src, &RustIr::parse(src), p);

        // 1. Same-line smuggling after `#[cfg(test)] mod t {}` MUST NOT be blanked.
        let smuggled =
            "#[cfg(test)] mod t {} pub fn evil() { let _ = std::net::TcpStream::connect(\"\"); }\n";
        let prod = ParsedRustFile::from_source(smuggled.to_string())
            .prod_code()
            .to_string();
        assert!(prod.contains("pub fn evil") && prod.contains("TcpStream"));

        // 2. Unbalanced `{` MUST fail closed with IrError.
        let unbalanced = "#[cfg(test)] mod t { fn a() { let x = 1; }\npub fn hidden() {}\n";
        assert!(!RustIr::parse(unbalanced).parse_errors.is_empty());
        assert!(
            ea01(unbalanced)
                .iter()
                .any(|h| h.contains("RustIr fail-closed"))
        );

        // 3. Disallowed `use` aliases/globs/OS imports fail EA-01; pure `Duration`/`BTreeMap` pass.
        for bad_use in [
            "use std as s;\npub fn f() { let _ = s::net::TcpStream::connect(\"x\"); }\n",
            "use std::*;\npub fn f() {}\n",
            "use core as c;\npub fn f() {}\n",
            "use std::{env};\npub fn f() {}\n",
            "use std::{io, fs::{File}};\npub fn f() {}\n",
            "use std::{time::{Duration, Instant}};\npub fn f() {}\n",
        ] {
            assert!(RustIr::parse(bad_use).parse_errors.is_empty());
            assert!(
                !ea01(bad_use).is_empty(),
                "expected EA-01 hit for `{bad_use}`"
            );
        }
        assert!(ea01(
            "use std::collections::BTreeMap;\nuse std::time::Duration;\npub fn ok() -> Duration { Duration::ZERO }\n"
        )
        .is_empty());

        // 4. Multi-line `as *mut`, nested `#![forbid(unsafe_code)]`, and unguarded `extern "C"` fail.
        let ml_cast = "#[allow(unsafe_code)]\npub unsafe extern \"C\" fn bad(p: *const u8) -> i32 {\n\
             ffi_guard(|| { let _q = p\n    as *mut u8; 0 })\n}\n";
        assert!(ea03(ml_cast, ffi_krn).iter().any(|h| h.contains("as *mut")));
        assert!(!has_unconditional_forbid_unsafe(
            "mod dummy { #![forbid(unsafe_code)] }\npub fn real() {}\n"
        ));
        assert!(has_unconditional_forbid_unsafe(
            "// header\n//! doc\n#![no_std]\n#![forbid(unsafe_code)]\npub fn real() {}\n"
        ));
        let unguarded = "pub extern \"C\" fn raw_c() -> u32 { let ffi_guard = 1; ffi_guard }\n";
        assert!(
            ea03(unguarded, "substrate/interpretation/ffi/src/lib.rs")
                .iter()
                .any(|h| h.contains("extern \"C\" panic guard"))
        );

        // 5. Bare `compile_fail`, `ignore`, and `no_run` doctests fail EA-05; pinned code passes.
        assert_eq!(
            audit_axiom_ea05_doctests(
                "/// ```compile_fail\n/// let x: u8 = \"bad\";\n/// ```\npub fn f() {}\n",
                lim_bad
            )
            .len(),
            1
        );
        assert!(
            audit_axiom_ea05_doctests(
                "/// ```compile_fail,E0277\n/// let x: u8 = \"bad\";\n/// ```\npub fn f() {}\n",
                lim_bad
            )
            .is_empty()
        );
        for bad_doc in [
            "/// ```ignore\n/// fn skipped() {}\n/// ```\npub fn a() {}\n",
            "/// ```rust,no_run\n/// fn unrun() {}\n/// ```\npub fn b() {}\n",
            "/// ````compile_fail\n/// let x = 1;\n/// ````\npub fn c() {}\n",
            "/**\n * ```ignore\n * fn block_skip() {}\n * ```\n */\npub fn d() {}\n",
        ] {
            assert!(!audit_axiom_ea05_doctests(bad_doc, lim_bad).is_empty());
        }

        // 6. Raw `unsafe { *p }` outside `ffi_ptr.rs` fails EA-03; `ffi_ptr::*` delegation passes.
        let raw_out = "#[allow(unsafe_code)]\npub unsafe extern \"C\" fn leak(p: *const u32) -> i32 {\n\
             ffi_guard(|| { // SAFETY: test\n    let _v = unsafe { *p }; 0 })\n}\n";
        assert!(
            ea03(raw_out, ffi_krn)
                .iter()
                .any(|h| h.contains("ffi_ptr.rs"))
        );
        let clean_del = "#[allow(unsafe_code)]\npub unsafe extern \"C\" fn ok(p: *const u32) -> i32 {\n\
             ffi_guard(|| { // SAFETY: test\n    let _v = unsafe { ffi_ptr::InRef::from_raw(p) }; 0 })\n}\n";
        assert!(ea03(clean_del, ffi_krn).is_empty());

        // 7. RepoTree RustIr cache parses each `.rs` file once and reuses the cached Arc.
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let tree = RepoTree::scan(root).expect("scan repo");
        assert_eq!(tree.cached_rs_count(), 0);
        let p1 = tree
            .parsed_rust(root, "substrate/abstraction/liminal/src/lib.rs")
            .unwrap();
        let p2 = tree
            .parsed_rust(root, "substrate/abstraction/liminal/src/lib.rs")
            .unwrap();
        assert_eq!(tree.cached_rs_count(), 1);
        assert!(std::sync::Arc::ptr_eq(&p1, &p2));
    }

    #[test]
    fn adversarial_controls_for_rust_ir_and_ea01_ea03_bypasses() {
        let host_spec = spec_for("substrate/interpretation/runtime");
        let rt_bad = "substrate/interpretation/runtime/src/bad.rs";
        let ffi_krn = "substrate/interpretation/ffi/src/kernel.rs";
        let ea01 = |src: &str| audit_axiom_ea01_source(src, &RustIr::parse(src), rt_bad, host_spec);

        // Escaped char literals (`'\\'`, `'\''`) MUST NOT blind trailing code.
        let char_blind = "pub fn f() -> [char; 2] {\n    let a = ['\\\\', '\"'];\n\
             let _ = std::net::TcpStream::connect(\"127.0.0.1:80\");\n\
             let b = ['\\'', '\"'];\n    let _ = unsafe { a[0] };\n    b\n}\n";
        let prod = ParsedRustFile::from_source(char_blind.to_string())
            .prod_code()
            .to_string();
        assert!(prod.contains("TcpStream") && prod.contains("unsafe"));
        assert!(RustIr::parse(char_blind).parse_errors.is_empty() && !ea01(char_blind).is_empty());

        // `#[cfg(test)] const fn` and struct-field `#[cfg(test)]` MUST NOT swallow production items.
        let const_fn_cfg = "#[cfg(test)] const fn helper() -> u32 { 7 }\n\
             pub fn sneaky() { let _ = std::net::TcpStream::connect(\"x\"); }\n";
        let prod_cf = ParsedRustFile::from_source(const_fn_cfg.to_string())
            .prod_code()
            .to_string();
        assert!(prod_cf.contains("sneaky") && prod_cf.contains("TcpStream"));
        for (src, must_keep, must_drop) in [
            (
                "pub struct S {\n    #[cfg(test)]\n    pub test_only: BTreeMap<u8, u8>,\n\
                 pub prod_field: u8,\n}\npub fn after_struct() { let _ = std::fs::read(\"x\"); }\n",
                &["prod_field", "after_struct"][..],
                Some("test_only"),
            ),
            (
                "pub struct T { #[cfg(test)] x: u8 }\npub fn live() {}\n",
                &["live", "}"][..],
                None,
            ),
        ] {
            let ir = RustIr::parse(src);
            assert!(ir.parse_errors.is_empty(), "{:?}", ir.parse_errors);
            let rendered = ir.render_code_preserve_lines(src, false, false, true);
            assert!(must_keep.iter().all(|k| rendered.contains(k)));
            if let Some(d) = must_drop {
                assert!(!rendered.contains(d));
            }
        }

        // Raw identifiers normalize cleanly; Rust 2024 `impl Trait + use<'a>` is not a `use` item.
        assert!(!ea01("use r#std::r#net::TcpStream;\npub fn f() {}\n").is_empty());
        let cap_src = "pub fn iter<'a>(s: &'a [u8]) -> impl Iterator<Item = u8> + use<'a> { s.iter().copied() }\n";
        let ir_cap = RustIr::parse(cap_src);
        assert!(
            ir_cap.parse_errors.is_empty() && ir_cap.extract_prod_use_paths(cap_src).is_empty()
        );

        // `extern crate`, `std::{os,env}`, `#[path = ...]` (direct and `cfg_attr`), and `include!`
        // fail EA-01; doc attributes mentioning `path =` in string literals must not false-positive.
        for bad in [
            "extern crate std as s;\npub fn f() {}\n",
            "extern crate core;\npub fn f() {}\n",
            "use std::os::unix::fs::MetadataExt;\npub fn f() {}\n",
            "pub fn f() { let _ = std::os::unix::fs::symlink(\"a\", \"b\"); }\n",
            "pub fn f() { let _ = std::env::var(\"SECRET\"); }\n",
            "#[path = \"../evil.rs\"]\nmod evil;\n",
            "#[cfg_attr(all(), path = \"../evil.rs\")]\nmod evil;\n",
            "#[cfg_attr(unix, inline, path = \"../evil.rs\")]\nmod evil;\n",
            "#[cfg_attr(all(), cfg_attr(unix, path = \"../evil.rs\"))]\nmod evil;\n",
            "#[cfg_attr(all(), core::path = \"../evil.rs\")]\nmod evil;\n",
            "#[cfg_attr(all(), doc = \"a,b\", path = \"../evil.rs\")]\nmod evil;\n",
            "include!(\"evil.rs\");\n",
        ] {
            assert!(!ea01(bad).is_empty(), "expected EA-01 hit for `{bad}`");
        }
        for good in [
            "#[doc = \"path = \\\"ok\\\"\"]\npub fn doc_ok() {}\n",
            "#[cfg_attr(all(), doc = \"x, path = \\\"ok\\\"\")]\npub fn cfg_doc_ok() {}\n",
            "#[cfg_attr(all(), doc = r#\"x, path = \"ok\"\"#)]\npub fn cfg_raw_doc_ok() {}\n",
        ] {
            assert!(
                ea01(good).is_empty(),
                "unexpected EA-01 false positive for `{good}`: {:?}",
                ea01(good)
            );
        }

        // `return *p`, non-allowlisted unsafe calls, non-root `ffi_guard`, and `C-unwind` fail EA-03.
        for bad in [
            "#[allow(unsafe_code)]\npub unsafe extern \"C\" fn a(p: *const u32) -> u32 {\n\
             ffi_guard_val(0, || { unsafe { let _ = ffi_ptr::InRef::from_raw(p); return *p; } })\n}\n",
            "#[allow(unsafe_code)]\npub unsafe extern \"C\" fn b(p: *const u32) -> i32 {\n\
             ffi_guard(|| { unsafe { let _ = ffi_ptr::InRef::from_raw(p);\n\
             let _ = core::ptr::read(p); } 0 })\n}\n",
            "#[allow(unsafe_code)]\npub unsafe extern \"C\" fn c(p: *const u32) -> i32 {\n\
             ffi_guard(|| { unsafe { let _ = ffi_ptr::InRef::from_raw(p);\n\
             let _ = p.as_ref(); } 0 })\n}\n",
            "#[allow(unsafe_code)]\npub unsafe extern \"C\" fn d(p: *const u32) -> i32 {\n\
             let _panic_before_guard = p.is_null(); ffi_guard(|| 0)\n}\n",
            "#[unsafe(no_mangle)]\nextern \"C-unwind\" fn unguarded_c_unwind() -> i32 { 0 }\n",
        ] {
            assert!(!audit_axiom_ea03_ffi_source(bad, &RustIr::parse(bad), ffi_krn).is_empty());
        }

        // Type-definition extraction covers structs, enums, derives, and field type idents.
        let type_src = "#[derive(Clone, Debug)]\n#[cfg_attr(all(), derive(PartialEq))]\n\
             pub struct Sample { pub a: String, b: u32 }\n\
             pub enum ErrKind { Code(u16), Msg(PathBuf) }\n";
        let defs = RustIr::parse(type_src).extract_prod_type_defs(type_src);
        assert_eq!(
            (
                defs.len(),
                defs[0].name.as_str(),
                defs[1].name.as_str(),
                defs[1].is_enum
            ),
            (2, "Sample", "ErrKind", true)
        );
        assert!(
            defs[0].derives.iter().any(|d| d == "Debug")
                && defs[0].derives.iter().any(|d| d == "PartialEq")
        );
        assert!(defs[0].body_type_idents.iter().any(|(_, t)| t == "String"));
        assert!(defs[1].body_type_idents.iter().any(|(_, t)| t == "PathBuf"));
    }
}
