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

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;

use crate::envelope::{
    ALLOWED_DECLASSIFY_DEFINITIONS, ALLOWED_FFI_UNSAFE_FILES, BANNED_STD_ALIAS_OR_WILDCARD_ROOTS,
    BoundaryRole, CONFINED_FORBIDDEN_DERIVES, CONFINED_SECRET_TYPE_SPECS, CrateSpec,
    EA01_ALLOWED_STD_ENV_SRC_FILES, EA01_ALLOWED_STD_OS_SRC_FILES, EA04_ALLOWED_SCALAR_LEAF_TYPES,
    EA04_FORBIDDEN_ERROR_PAYLOAD_TYPES, EA04_MONITORED_ERROR_STRUCTS, EA04_PUBLIC_FN_PREFIXES,
    EA04_PUBLIC_ISOLATION_SRC_PREFIXES, EA04_PUBLIC_ONLY_FORBIDDEN_IDENTS, EA04_SCRUB_CALLEE_NAMES,
    EA05_ALLOWED_IGNORED_DOCTEST_FILES, EA05_COMPILE_FAIL_SCAN_PREFIXES, ENVELOPE_AXIOMS,
    EnvelopeAxiomId, FFI_ALLOWED_UNSAFE_OUTSIDE_SHELL_FREE_CALLS,
    FFI_ALLOWED_UNSAFE_OUTSIDE_SHELL_METHODS, FFI_PTR_THIN_SHELL_FILE,
    FFI_RAW_PTR_OPS_FORBIDDEN_OUTSIDE_SHELL, FFI_REQUIRED_GUARD_CALLEES, MONITORED_ERROR_ENUMS,
    SecretScrubDuty, WORKSPACE_CRATES,
};
use crate::scanner::rust_ir::TypeDefSpan;
use crate::scanner::{RepoTree, RustIr, TokKind};

const RUST_UNARY_DEREF_PRECEDING_KEYWORDS: &[&str] = &[
    "return", "match", "if", "else", "while", "for", "loop", "break", "continue", "in", "as",
    "ref", "mut", "const", "let", "yield", "unsafe", "move", "where",
];

fn check_ea01_std_sub_capability(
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
    let allow_os = EA01_ALLOWED_STD_OS_SRC_FILES.contains(&rel_path);
    let allow_env = EA01_ALLOWED_STD_ENV_SRC_FILES.contains(&rel_path);

    let msg = match sub {
        "fs" if !allow_fs => Some(format!(
            "Envelope Axiom EA-01 (capability monotonicity): {rel_path}:{line}: disallowed \
             `std::fs` reference in `{}`",
            spec.dir
        )),
        "net" if !allow_net => Some(format!(
            "Envelope Axiom EA-01 (capability monotonicity): {rel_path}:{line}: disallowed \
             `std::net` reference in `{}`",
            spec.dir
        )),
        "process" if !allow_process => Some(format!(
            "Envelope Axiom EA-01 (capability monotonicity): {rel_path}:{line}: disallowed \
             `std::process` reference in `{}`",
            spec.dir
        )),
        "os" if !allow_os => Some(format!(
            "Envelope Axiom EA-01 (capability monotonicity): {rel_path}:{line}: disallowed \
             `std::os` reference in `{}` (confined to EA01_ALLOWED_STD_OS_SRC_FILES)",
            spec.dir
        )),
        "env" if !allow_env => Some(format!(
            "Envelope Axiom EA-01 (capability monotonicity): {rel_path}:{line}: disallowed \
             `std::env` reference in `{}` (confined to EA01_ALLOWED_STD_ENV_SRC_FILES)",
            spec.dir
        )),
        "time" if !allow_time => {
            let allowed_duration = !is_wildcard && leaf == Some("Duration");
            (!allowed_duration).then(|| {
                format!(
                    "Envelope Axiom EA-01 (capability monotonicity): {rel_path}:{line}: \
                     disallowed `std::time` reference in `{}` (only `std::time::Duration` is \
                     permitted)",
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

    // 2. Ban `#[path = "..."]` module inclusion and `include!(...)` macro splicing in `src/`.
    for attr in ir.iter_attributes(source, false) {
        if !attr.is_inner
            && (attr.compact.starts_with("[path=") || attr.compact.contains("::path="))
        {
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

    // 3. Brace-expanded `use` paths.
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
                continue;
            }
            if entry.segments.len() == 1 && entry.is_wildcard {
                violations.push(format!(
                    "Envelope Axiom EA-01 (capability monotonicity): {rel_path}:{}: wildcard \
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
        check_ea01_std_sub_capability(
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
        // Braced `use std::<sub::>{...}` groups are already brace-expanded in Step 3 above.
        if i + 4 < n
            && ir.tokens[i + 3].kind == TokKind::DoubleColon
            && ir.tokens[i + 4].kind == TokKind::OpenBrace
        {
            continue;
        }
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
        check_ea01_std_sub_capability(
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

// ---------------------------------------------------------------------------
// Axiom EA-04: Transitive Security Error & Confined Type Closure
// ---------------------------------------------------------------------------

const TYPE_POSITION_SKIP_KEYWORDS: &[&str] = &[
    "pub", "crate", "super", "self", "mut", "const", "dyn", "impl", "fn", "for", "where", "unsafe",
];

fn collect_type_idents_in_range(
    ir: &RustIr,
    source: &str,
    mut pos: usize,
    end: usize,
    out: &mut Vec<(usize, String)>,
) {
    while pos < end {
        let tok = ir.tokens[pos];
        if tok.kind == TokKind::Punct(b'#')
            && ir.tokens.get(pos + 1).map(|t| t.kind) == Some(TokKind::OpenBracket)
            && let Some(close) = ir.tokens[pos + 1].pair
        {
            pos = close + 1;
            continue;
        }
        // Skip lifetime `'a` tokens (`'` followed by ident).
        if tok.kind == TokKind::Punct(b'\'')
            && pos + 1 < end
            && ir.tokens[pos + 1].kind == TokKind::Ident
        {
            pos += 2;
            continue;
        }
        if tok.kind == TokKind::Ident {
            let text = ir.ident_text(tok, source);
            // Skip visibility qualifier `pub(...)`.
            if text == "pub"
                && pos + 1 < end
                && ir.tokens[pos + 1].kind == TokKind::OpenParen
                && let Some(close) = ir.tokens[pos + 1].pair
            {
                pos = close + 1;
                continue;
            }
            // If followed by `::Ident`, this token is a module/path prefix — take final segment.
            let is_path_prefix = pos + 2 < end
                && ir.tokens[pos + 1].kind == TokKind::DoubleColon
                && ir.tokens[pos + 2].kind == TokKind::Ident;
            if !is_path_prefix && !TYPE_POSITION_SKIP_KEYWORDS.contains(&text) {
                out.push((tok.line, text.to_string()));
            }
        }
        pos += 1;
    }
}

fn collect_named_fields_type_idents(
    ir: &RustIr,
    source: &str,
    open_brace: usize,
    close_brace: usize,
    out: &mut Vec<(usize, String)>,
) {
    let mut i = open_brace + 1;
    let mut in_type = false;
    while i < close_brace {
        let tok = ir.tokens[i];
        if tok.kind == TokKind::Punct(b'#')
            && ir.tokens.get(i + 1).map(|t| t.kind) == Some(TokKind::OpenBracket)
            && let Some(close) = ir.tokens[i + 1].pair
        {
            i = close + 1;
            continue;
        }
        if !in_type {
            if tok.kind == TokKind::Punct(b':') {
                in_type = true;
            }
            i += 1;
            continue;
        }
        let type_start = i;
        let mut angle = 0usize;
        while i < close_brace {
            match ir.tokens[i].kind {
                TokKind::Punct(b'<') => {
                    angle += 1;
                    i += 1;
                }
                TokKind::Punct(b'>') => {
                    angle = angle.saturating_sub(1);
                    i += 1;
                }
                TokKind::OpenParen | TokKind::OpenBracket | TokKind::OpenBrace => {
                    i = ir.tokens[i].pair.map_or(i + 1, |p| p + 1);
                }
                TokKind::Punct(b',') if angle == 0 => break,
                _ => i += 1,
            }
        }
        collect_type_idents_in_range(ir, source, type_start, i, out);
        in_type = false;
        i += 1;
    }
}

/// Extracts strictly type-position identifiers referenced by fields/variants of `def`.
fn extract_field_type_refs(ir: &RustIr, source: &str, def: &TypeDefSpan) -> Vec<(usize, String)> {
    let (Some(bo), Some(bc)) = (def.body_open_tok, def.body_close_tok) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if !def.is_enum {
        if ir.tokens[bo].kind == TokKind::OpenParen {
            collect_type_idents_in_range(ir, source, bo + 1, bc, &mut out);
        } else {
            collect_named_fields_type_idents(ir, source, bo, bc, &mut out);
        }
        return out;
    }
    // Enum: walk top-level variants inside `{ ... }`.
    let mut i = bo + 1;
    while i < bc {
        let tok = ir.tokens[i];
        if tok.kind == TokKind::Punct(b'#')
            && ir.tokens.get(i + 1).map(|t| t.kind) == Some(TokKind::OpenBracket)
            && let Some(close) = ir.tokens[i + 1].pair
        {
            i = close + 1;
            continue;
        }
        if tok.kind == TokKind::Ident {
            i += 1;
            if i < bc
                && ir.tokens[i].kind == TokKind::OpenParen
                && let Some(close) = ir.tokens[i].pair
            {
                collect_type_idents_in_range(ir, source, i + 1, close, &mut out);
                i = close + 1;
            } else if i < bc
                && ir.tokens[i].kind == TokKind::OpenBrace
                && let Some(close) = ir.tokens[i].pair
            {
                collect_named_fields_type_idents(ir, source, i, close, &mut out);
                i = close + 1;
            }
            while i < bc && ir.tokens[i].kind != TokKind::Punct(b',') {
                if matches!(
                    ir.tokens[i].kind,
                    TokKind::OpenParen | TokKind::OpenBracket | TokKind::OpenBrace
                ) {
                    i = ir.tokens[i].pair.map_or(i + 1, |p| p + 1);
                } else {
                    i += 1;
                }
            }
        }
        i += 1;
    }
    out
}

struct ProdImplBlock {
    line: usize,
    trait_name: Option<String>,
    target_type: String,
    body_open: usize,
    body_close: usize,
}

fn extract_prod_impl_blocks(ir: &RustIr, source: &str) -> Vec<ProdImplBlock> {
    let mut out = Vec::new();
    let n = ir.tokens.len();
    let mut i = 0usize;
    while i < n {
        let tok = ir.tokens[i];
        if ir.is_in_cfg_test(tok.start) {
            i += 1;
            continue;
        }
        if tok.kind == TokKind::Ident && &source[tok.start..tok.end] == "impl" {
            // Skip `impl Trait` in function parameter/return positions (preceded by `:`, `->`, `(`).
            let in_type_expr = i > 0
                && matches!(
                    ir.tokens[i - 1].kind,
                    TokKind::Punct(b':')
                        | TokKind::Punct(b'>')
                        | TokKind::OpenParen
                        | TokKind::Punct(b',')
                        | TokKind::Punct(b'&')
                        | TokKind::Punct(b'<')
                );
            if in_type_expr {
                i += 1;
                continue;
            }
            let line = tok.line;
            let mut k = i + 1;
            // Optional `impl<...>` generics.
            if k < n && ir.tokens[k].kind == TokKind::Punct(b'<') {
                let mut angle = 0usize;
                while k < n {
                    match ir.tokens[k].kind {
                        TokKind::Punct(b'<') => angle += 1,
                        TokKind::Punct(b'>') => {
                            angle = angle.saturating_sub(1);
                            if angle == 0 {
                                k += 1;
                                break;
                            }
                        }
                        _ => {}
                    }
                    k += 1;
                }
            }
            // Scan header tokens up to top-level `{` or `;`.
            let header_start = k;
            let mut for_idx = None;
            let mut where_idx = None;
            let mut body_open = None;
            let mut angle = 0usize;
            while k < n {
                match ir.tokens[k].kind {
                    TokKind::Punct(b'<') => angle += 1,
                    TokKind::Punct(b'>') => angle = angle.saturating_sub(1),
                    TokKind::OpenParen | TokKind::OpenBracket => {
                        k = ir.tokens[k].pair.map_or(k + 1, |p| p + 1);
                        continue;
                    }
                    TokKind::OpenBrace if angle == 0 => {
                        body_open = Some(k);
                        break;
                    }
                    TokKind::Punct(b';') if angle == 0 => break,
                    TokKind::Ident if angle == 0 => {
                        let txt = &source[ir.tokens[k].start..ir.tokens[k].end];
                        if txt == "for" && for_idx.is_none() && where_idx.is_none() {
                            for_idx = Some(k);
                        } else if txt == "where" && where_idx.is_none() {
                            where_idx = Some(k);
                        }
                    }
                    _ => {}
                }
                k += 1;
            }
            let Some(bo) = body_open else {
                i = k + 1;
                continue;
            };
            let Some(bc) = ir.tokens[bo].pair else {
                i = bo + 1;
                continue;
            };
            let header_end = where_idx.unwrap_or(bo);
            let last_head_ident = |start: usize, end: usize| -> Option<String> {
                let mut best = None;
                let mut p = start;
                let mut ang = 0usize;
                while p < end {
                    match ir.tokens[p].kind {
                        TokKind::Punct(b'<') => ang += 1,
                        TokKind::Punct(b'>') => ang = ang.saturating_sub(1),
                        TokKind::Ident if ang == 0 => {
                            best = Some(ir.ident_text(ir.tokens[p], source).to_string());
                        }
                        _ => {}
                    }
                    p += 1;
                }
                best
            };
            let (trait_name, target_type) = if let Some(fi) = for_idx {
                (
                    last_head_ident(header_start, fi),
                    last_head_ident(fi + 1, header_end),
                )
            } else {
                (None, last_head_ident(header_start, header_end))
            };
            if let Some(target_type) = target_type {
                out.push(ProdImplBlock {
                    line,
                    trait_name,
                    target_type,
                    body_open: bo,
                    body_close: bc,
                });
            }
            i = bc + 1;
            continue;
        }
        i += 1;
    }
    out
}

/// Field type reference `(line_number, bare_type_ident)` extracted from a struct/enum definition.
pub type TypeFieldRef = (usize, String);

/// Indexed production type definition `(rel_path, def_line, field_type_refs)`.
pub type IndexedTypeDef = (String, usize, Vec<TypeFieldRef>);

/// Workspace-wide production type index keyed by bare type name.
pub type WorkspaceTypeIndex = BTreeMap<String, Vec<IndexedTypeDef>>;

/// Checks Axiom EA-04-1 (transitive security error payload closure) over pre-extracted type defs.
pub fn audit_axiom_ea04_1_error_closure(
    type_index: &WorkspaceTypeIndex,
    roots: &[(&str, &str)],
) -> Vec<String> {
    let mut violations = Vec::new();
    for &(root_file, root_name) in roots {
        let Some(entries) = type_index.get(root_name) else {
            violations.push(format!(
                "Envelope Axiom EA-04-1 (transitive error closure): `{root_file}`: missing type \
                 definition `{root_name}`"
            ));
            continue;
        };
        let matching: Vec<_> = entries.iter().filter(|(f, _, _)| f == root_file).collect();
        if matching.is_empty() {
            violations.push(format!(
                "Envelope Axiom EA-04-1 (transitive error closure): `{root_file}`: missing type \
                 definition `{root_name}`"
            ));
            continue;
        }
        let mut queue: VecDeque<(String, String, String, Vec<TypeFieldRef>)> = VecDeque::new();
        let mut visited: BTreeSet<String> = BTreeSet::new();
        visited.insert(root_name.to_string());
        for (f, _, refs) in matching {
            queue.push_back((
                root_name.to_string(),
                f.clone(),
                root_name.to_string(),
                refs.clone(),
            ));
        }
        while let Some((_cur_name, cur_file, chain, refs)) = queue.pop_front() {
            for (lineno, ty_ref) in refs {
                if EA04_FORBIDDEN_ERROR_PAYLOAD_TYPES.contains(&ty_ref.as_str()) {
                    violations.push(format!(
                        "Envelope Axiom EA-04-1 (transitive error closure): {cur_file}:{lineno}: \
                         security error `{root_name}` reaches forbidden payload `{ty_ref}` via \
                         `{chain} -> {ty_ref}`"
                    ));
                    continue;
                }
                if EA04_ALLOWED_SCALAR_LEAF_TYPES.contains(&ty_ref.as_str()) {
                    continue;
                }
                if visited.insert(ty_ref.clone())
                    && let Some(next_entries) = type_index.get(&ty_ref)
                {
                    let next_chain = format!("{chain} -> {ty_ref}");
                    for (nf, _, nrefs) in next_entries {
                        queue.push_back((
                            ty_ref.clone(),
                            nf.clone(),
                            next_chain.clone(),
                            nrefs.clone(),
                        ));
                    }
                }
            }
        }
    }
    violations
}

/// Checks Axiom EA-04-2 (forbidden derives, Move-only `Clone` ban, `Confined*` coercion/raw-return
/// declassification ban) on one production source file.
pub fn audit_axiom_ea04_2_secret_types(source: &str, ir: &RustIr, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for def in ir.extract_prod_type_defs(source) {
        let is_secret = def.name.starts_with("Confined")
            || CONFINED_SECRET_TYPE_SPECS
                .iter()
                .any(|s| s.forbid_derives && s.type_name == def.name);
        if is_secret {
            for tr in &def.derives {
                if CONFINED_FORBIDDEN_DERIVES.contains(&tr.as_str()) {
                    violations.push(format!(
                        "Envelope Axiom EA-04-2 (secret type derive ban): {rel_path}:{}: \
                         forbidden `#[derive({tr})]` on secret-bearing type `{}`",
                        def.line, def.name
                    ));
                }
            }
        }
        if CONFINED_SECRET_TYPE_SPECS
            .iter()
            .any(|s| s.move_only && s.type_name == def.name)
            && def.derives.iter().any(|t| t == "Clone")
        {
            violations.push(format!(
                "Envelope Axiom EA-04-2 (Move-only secret type): {rel_path}:{}: \
                 `#[derive(Clone)]` is forbidden on Move-only secret type `{}`",
                def.line, def.name
            ));
        }
    }

    for imp in extract_prod_impl_blocks(ir, source) {
        if imp.trait_name.as_deref() == Some("Clone")
            && CONFINED_SECRET_TYPE_SPECS
                .iter()
                .any(|s| s.move_only && s.type_name == imp.target_type)
        {
            violations.push(format!(
                "Envelope Axiom EA-04-2 (Move-only secret type): {rel_path}:{}: manual `impl \
                 Clone for {}` is forbidden",
                imp.line, imp.target_type
            ));
        }
        if imp.target_type.starts_with("Confined")
            && matches!(
                imp.trait_name.as_deref(),
                Some("Deref" | "DerefMut" | "AsRef" | "AsMut" | "Into")
            )
        {
            violations.push(format!(
                "Envelope Axiom EA-04-2 (Confined coercion ban): {rel_path}:{}: `impl {} for {}` \
                 is forbidden",
                imp.line,
                imp.trait_name.as_deref().unwrap_or(""),
                imp.target_type
            ));
        }
        if imp.trait_name.is_none() && imp.target_type.starts_with("Confined") {
            let mut k = imp.body_open + 1;
            while k < imp.body_close {
                let tok = ir.tokens[k];
                if tok.kind == TokKind::OpenBrace {
                    k = tok.pair.map_or(k + 1, |p| p + 1);
                    continue;
                }
                if tok.kind == TokKind::Ident
                    && &source[tok.start..tok.end] == "fn"
                    && k + 1 < imp.body_close
                    && ir.tokens[k + 1].kind == TokKind::Ident
                {
                    let fn_name = ir.ident_text(ir.tokens[k + 1], source);
                    let fn_line = tok.line;
                    let mut p = k + 2;
                    while p < imp.body_close && ir.tokens[p].kind != TokKind::OpenParen {
                        p += 1;
                    }
                    if p < imp.body_close
                        && let Some(close_p) = ir.tokens[p].pair
                    {
                        let mut ret_start = close_p + 1;
                        let mut fn_body_open = ret_start;
                        while fn_body_open < imp.body_close
                            && ir.tokens[fn_body_open].kind != TokKind::OpenBrace
                            && ir.tokens[fn_body_open].kind != TokKind::Punct(b';')
                        {
                            fn_body_open += 1;
                        }
                        // Check if signature has `-> RetType`.
                        let mut has_arrow = false;
                        while ret_start + 1 < fn_body_open {
                            if ir.tokens[ret_start].kind == TokKind::Punct(b'-')
                                && ir.tokens[ret_start + 1].kind == TokKind::Punct(b'>')
                            {
                                has_arrow = true;
                                ret_start += 2;
                                break;
                            }
                            ret_start += 1;
                        }
                        if has_arrow {
                            let allowed = ALLOWED_DECLASSIFY_DEFINITIONS
                                .iter()
                                .any(|&(f, m)| f == rel_path && m == fn_name);
                            if !allowed {
                                let mut ret_idents = Vec::new();
                                collect_type_idents_in_range(
                                    ir,
                                    source,
                                    ret_start,
                                    fn_body_open,
                                    &mut ret_idents,
                                );
                                let has_byte_slice = (ret_start..fn_body_open.saturating_sub(2))
                                    .any(|idx| {
                                        ir.tokens[idx].kind == TokKind::OpenBracket
                                            && ir.tokens[idx + 1].kind == TokKind::Ident
                                            && ir.ident_text(ir.tokens[idx + 1], source) == "u8"
                                            && ir.tokens[idx + 2].kind == TokKind::CloseBracket
                                    });
                                let bad_ret = ret_idents.iter().find(|(_, t)| {
                                    matches!(
                                        t.as_str(),
                                        "str"
                                            | "String"
                                            | "Vec"
                                            | "OsStr"
                                            | "OsString"
                                            | "Path"
                                            | "PathBuf"
                                    )
                                });
                                if bad_ret.is_some() || has_byte_slice {
                                    let what = bad_ret.map(|(_, t)| t.as_str()).unwrap_or("[u8]");
                                    violations.push(format!(
                                        "Envelope Axiom EA-04-2 (Confined raw-return ban): \
                                         {rel_path}:{fn_line}: `{}::{fn_name}` returns raw \
                                         `{what}` outside ALLOWED_DECLASSIFY_DEFINITIONS",
                                        imp.target_type
                                    ));
                                }
                            }
                        }
                        if fn_body_open < imp.body_close
                            && ir.tokens[fn_body_open].kind == TokKind::OpenBrace
                        {
                            k = ir.tokens[fn_body_open]
                                .pair
                                .map_or(fn_body_open + 1, |c| c + 1);
                            continue;
                        }
                    }
                }
                k += 1;
            }
        }
    }
    violations
}

/// Checks Axiom EA-04-3 (non-vacuous `impl Drop` scrub duty on raw secret buffers and
/// verified-wrapper bare-buffer prohibition on composite secret types) on one source file.
pub fn audit_axiom_ea04_3_drop_scrub(
    source: &str,
    ir: &RustIr,
    rel_path: &str,
    drop_types: &[&str],
    wrapper_types: &[&str],
) -> Vec<String> {
    let mut violations = Vec::new();
    let impls = extract_prod_impl_blocks(ir, source);
    for &ty in drop_types {
        let Some(drop_imp) = impls
            .iter()
            .find(|imp| imp.trait_name.as_deref() == Some("Drop") && imp.target_type == ty)
        else {
            violations.push(format!(
                "Envelope Axiom EA-04-3 (Drop scrub duty): `{rel_path}`: secret-bearing type \
                 `{ty}` is missing production `impl Drop for {ty}`"
            ));
            continue;
        };
        let mut saw_scrub_call = false;
        let mut k = drop_imp.body_open + 1;
        while k < drop_imp.body_close {
            let tok = ir.tokens[k];
            if tok.kind == TokKind::Ident {
                let text = ir.ident_text(tok, source);
                let followed_by_call = k + 1 < drop_imp.body_close
                    && (ir.tokens[k + 1].kind == TokKind::OpenParen
                        || (ir.tokens[k + 1].kind == TokKind::DoubleColon
                            && k + 2 < drop_imp.body_close
                            && ir.tokens[k + 2].kind == TokKind::Punct(b'<')));
                if followed_by_call && EA04_SCRUB_CALLEE_NAMES.contains(&text) {
                    saw_scrub_call = true;
                    break;
                }
            }
            k += 1;
        }
        if !saw_scrub_call {
            violations.push(format!(
                "Envelope Axiom EA-04-3 (non-vacuous Drop scrub): {rel_path}:{}: `impl Drop for \
                 {ty}` must invoke a recognized scrub primitive ({})",
                drop_imp.line,
                EA04_SCRUB_CALLEE_NAMES.join(", ")
            ));
        }
    }

    if !wrapper_types.is_empty() {
        let defs = ir.extract_prod_type_defs(source);
        for &wty in wrapper_types {
            let Some(def) = defs.iter().find(|d| d.name == wty) else {
                violations.push(format!(
                    "Envelope Axiom EA-04-3 (verified scrub wrapper): `{rel_path}`: missing \
                     composite secret type `{wty}`"
                ));
                continue;
            };
            for (lineno, field_ty) in extract_field_type_refs(ir, source, def) {
                if matches!(
                    field_ty.as_str(),
                    "String" | "Vec" | "PathBuf" | "OsString" | "Box"
                ) {
                    violations.push(format!(
                        "Envelope Axiom EA-04-3 (verified scrub wrapper): {rel_path}:{lineno}: \
                         composite secret wrapper `{wty}` carries bare unguarded `{field_ty}` \
                         instead of a scrub-enforced secret wrapper"
                    ));
                }
            }
        }
    }
    violations
}

/// Checks Axiom EA-04-4 (`PublicOnly` match-arm RHS and `public_*` / `pack_public_*` /
/// `run_public_*` function body isolation) on one production source file.
pub fn audit_axiom_ea04_4_public_isolation(
    source: &str,
    ir: &RustIr,
    rel_path: &str,
) -> Vec<String> {
    let mut violations = Vec::new();
    let n = ir.tokens.len();

    // 4a. Match arms mentioning `PublicOnly` (`TelemetryScope::PublicOnly` / `PackScope::PublicOnly`).
    let mut i = 0usize;
    while i + 2 < n {
        let tok = ir.tokens[i];
        if ir.is_in_cfg_test(tok.start) {
            i += 1;
            continue;
        }
        if tok.kind == TokKind::Ident
            && matches!(ir.ident_text(tok, source), "TelemetryScope" | "PackScope")
            && ir.tokens[i + 1].kind == TokKind::DoubleColon
            && ir.tokens[i + 2].kind == TokKind::Ident
            && ir.ident_text(ir.tokens[i + 2], source) == "PublicOnly"
        {
            // Look ahead on the same pattern for `=>` (without crossing `{`, `}`, `;`, or `,`).
            let mut k = i + 3;
            let mut arrow_rhs = None;
            while k + 1 < n {
                match ir.tokens[k].kind {
                    TokKind::Punct(b'=') if ir.tokens[k + 1].kind == TokKind::Punct(b'>') => {
                        arrow_rhs = Some(k + 2);
                        break;
                    }
                    TokKind::OpenBrace | TokKind::CloseBrace | TokKind::Punct(b';' | b',') => break,
                    TokKind::OpenParen | TokKind::OpenBracket => {
                        k = ir.tokens[k].pair.map_or(k + 1, |p| p + 1);
                        continue;
                    }
                    _ => k += 1,
                }
            }
            if let Some(rhs_start) = arrow_rhs
                && rhs_start < n
            {
                let rhs_end = if ir.tokens[rhs_start].kind == TokKind::OpenBrace {
                    ir.tokens[rhs_start].pair.map_or(rhs_start + 1, |c| c + 1)
                } else {
                    let mut r = rhs_start;
                    while r < n {
                        match ir.tokens[r].kind {
                            TokKind::OpenParen | TokKind::OpenBracket | TokKind::OpenBrace => {
                                r = ir.tokens[r].pair.map_or(r + 1, |c| c + 1);
                            }
                            TokKind::Punct(b',') | TokKind::CloseBrace => break,
                            _ => r += 1,
                        }
                    }
                    r
                };
                for t in &ir.tokens[rhs_start..rhs_end.min(n)] {
                    if t.kind == TokKind::Ident {
                        let ident = ir.ident_text(*t, source);
                        if EA04_PUBLIC_ONLY_FORBIDDEN_IDENTS.contains(&ident) {
                            violations.push(format!(
                                "Envelope Axiom EA-04-4 (PublicOnly arm isolation): \
                                 {rel_path}:{}: `PublicOnly` match arm must not reference \
                                 confined/local identifier `{ident}`",
                                t.line
                            ));
                        }
                    }
                }
            }
        }
        i += 1;
    }

    // 4b. Production `fn public_*` / `pack_public_*` / `run_public_*` function bodies.
    let mut j = 0usize;
    while j + 1 < n {
        let tok = ir.tokens[j];
        if ir.is_in_cfg_test(tok.start) {
            j += 1;
            continue;
        }
        if tok.kind == TokKind::Ident
            && &source[tok.start..tok.end] == "fn"
            && ir.tokens[j + 1].kind == TokKind::Ident
        {
            let fn_name = ir.ident_text(ir.tokens[j + 1], source);
            if EA04_PUBLIC_FN_PREFIXES
                .iter()
                .any(|p| fn_name.starts_with(p))
            {
                let mut k = j + 2;
                while k < n
                    && ir.tokens[k].kind != TokKind::OpenBrace
                    && ir.tokens[k].kind != TokKind::Punct(b';')
                {
                    if matches!(ir.tokens[k].kind, TokKind::OpenParen | TokKind::OpenBracket) {
                        k = ir.tokens[k].pair.map_or(k + 1, |c| c + 1);
                    } else {
                        k += 1;
                    }
                }
                if k < n
                    && ir.tokens[k].kind == TokKind::OpenBrace
                    && let Some(close) = ir.tokens[k].pair
                {
                    for t in &ir.tokens[k + 1..close] {
                        if t.kind == TokKind::Ident {
                            let ident = ir.ident_text(*t, source);
                            if EA04_PUBLIC_ONLY_FORBIDDEN_IDENTS.contains(&ident) {
                                violations.push(format!(
                                    "Envelope Axiom EA-04-4 (public fn isolation): {rel_path}:{}: \
                                     `fn {fn_name}` must not reference confined/local identifier \
                                     `{ident}`",
                                    t.line
                                ));
                            }
                        }
                    }
                }
            }
        }
        j += 1;
    }
    violations
}

fn build_workspace_type_index(repo_root: &Path, tree: &RepoTree) -> WorkspaceTypeIndex {
    let mut index: WorkspaceTypeIndex = BTreeMap::new();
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
            if let Ok(parsed) = tree.parsed_rust(repo_root, rel) {
                for def in parsed.prod_type_defs() {
                    let refs = extract_field_type_refs(&parsed.ir, &parsed.source, def);
                    index.entry(def.name.clone()).or_default().push((
                        rel.to_string(),
                        def.line,
                        refs,
                    ));
                }
            }
        }
    }
    index
}

fn collect_ea04_error_roots(filter_prefix: Option<&str>) -> Vec<(&'static str, &'static str)> {
    let mut roots = Vec::new();
    for entry in MONITORED_ERROR_ENUMS {
        if entry.forbid_raw_string && filter_prefix.is_none_or(|p| entry.file.starts_with(p)) {
            roots.push((entry.file, entry.enum_name));
        }
    }
    for &(file, name) in EA04_MONITORED_ERROR_STRUCTS {
        if filter_prefix.is_none_or(|p| file.starts_with(p)) {
            roots.push((file, name));
        }
    }
    roots
}

fn run_ea04_for_scope(
    repo_root: &Path,
    tree: &RepoTree,
    filter_src_prefix: Option<&str>,
    violations: &mut Vec<String>,
) {
    // EA-04-1: Transitive security error payload closure across System workspace types.
    let roots = collect_ea04_error_roots(filter_src_prefix);
    if !roots.is_empty() {
        let type_index = build_workspace_type_index(repo_root, tree);
        violations.extend(audit_axiom_ea04_1_error_closure(&type_index, &roots));
    }

    // EA-04-2 & EA-04-4 across production `src/` files in scope.
    for spec in WORKSPACE_CRATES {
        if spec.boundary_role == BoundaryRole::Envelope {
            continue;
        }
        let src_prefix = format!("{}/src/", spec.dir);
        if let Some(fp) = filter_src_prefix
            && fp != src_prefix
        {
            continue;
        }
        let check_pub_iso = EA04_PUBLIC_ISOLATION_SRC_PREFIXES.contains(&src_prefix.as_str());
        for file in &tree.files {
            let rel = file.rel.as_str();
            if !rel.starts_with(&src_prefix) || !rel.ends_with(".rs") {
                continue;
            }
            if let Ok(parsed) = tree.parsed_rust(repo_root, rel) {
                violations.extend(audit_axiom_ea04_2_secret_types(
                    &parsed.source,
                    &parsed.ir,
                    rel,
                ));
                if check_pub_iso {
                    violations.extend(audit_axiom_ea04_4_public_isolation(
                        &parsed.source,
                        &parsed.ir,
                        rel,
                    ));
                }
            }
        }
    }

    // EA-04-3: Non-vacuous `impl Drop` scrub duty & verified scrub wrappers.
    let mut by_file: BTreeMap<&'static str, (Vec<&'static str>, Vec<&'static str>)> =
        BTreeMap::new();
    for spec in CONFINED_SECRET_TYPE_SPECS {
        match spec.scrub {
            SecretScrubDuty::None => {}
            SecretScrubDuty::DropScrub(f) => {
                if filter_src_prefix.is_none_or(|p| f.starts_with(p)) {
                    by_file.entry(f).or_default().0.push(spec.type_name);
                }
            }
            SecretScrubDuty::VerifiedWrapper(f) => {
                if filter_src_prefix.is_none_or(|p| f.starts_with(p)) {
                    by_file.entry(f).or_default().1.push(spec.type_name);
                }
            }
        }
    }
    for (rel, (drops, wrappers)) in by_file {
        match tree.parsed_rust(repo_root, rel) {
            Ok(parsed) => {
                violations.extend(audit_axiom_ea04_3_drop_scrub(
                    &parsed.source,
                    &parsed.ir,
                    rel,
                    &drops,
                    &wrappers,
                ));
            }
            Err(e) => violations.push(format!("Envelope Axiom EA-04-3: {e}")),
        }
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
    let crate_prefix = format!("{}/", spec.dir);
    let src_prefix = format!("{}/src/", spec.dir);
    for file in &tree.files {
        let rel = file.rel.as_str();
        if !rel.starts_with(&crate_prefix) || !rel.ends_with(".rs") {
            continue;
        }
        let parsed = match tree.parsed_rust(repo_root, rel) {
            Ok(p) => p,
            Err(e) => {
                violations.push(format!("Envelope Axiom EA-01: {e}"));
                continue;
            }
        };
        for err in &parsed.ir.parse_errors {
            violations.push(format!(
                "Envelope Axiom EA-01 (RustIr fail-closed): {rel}:{}: {}",
                err.line, err.message
            ));
        }
        violations.extend(audit_axiom_ea05_doctests(&parsed.source, rel));
        if spec.boundary_role != BoundaryRole::Envelope && rel.starts_with(&src_prefix) {
            violations.extend(audit_axiom_ea01_source(
                &parsed.source,
                &parsed.ir,
                rel,
                spec,
            ));
        }
        if spec.dir == "substrate/interpretation/ffi" && rel.starts_with(&src_prefix) {
            violations.extend(audit_axiom_ea03_ffi_source(&parsed.source, &parsed.ir, rel));
        }
    }
    if spec.boundary_role != BoundaryRole::Envelope
        && ENVELOPE_AXIOMS
            .iter()
            .any(|ax| ax.id == EnvelopeAxiomId::Ea04TransitiveTypeClosure && ax.active)
    {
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

    // 1. Parse every active `.rs` file once into the shared `RepoTree` cache and fail closed on
    //    any syntax/delimiter error + Axiom EA-05 bare `compile_fail` doctests + overdue migrations.
    if run_ea05 {
        let ws_ver = crate::scanner::read_workspace_version(repo_root);
        violations.extend(crate::gates::excisions::audit_excision_lifecycle(
            crate::envelope::EXCISIONS,
            &ws_ver,
        ));
    }
    for file in &tree.files {
        let rel = file.rel.as_str();
        if !rel.ends_with(".rs") {
            continue;
        }
        let in_scope = EA05_COMPILE_FAIL_SCAN_PREFIXES
            .iter()
            .any(|p| rel.starts_with(p));
        if !in_scope {
            continue;
        }
        let parsed = match tree.parsed_rust(repo_root, rel) {
            Ok(p) => p,
            Err(e) => {
                violations.push(format!("Envelope Axiom EA-01: {e}"));
                continue;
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

    // 2. Axiom EA-01 across all System crate production `src/**/*.rs` files (cached hits).
    if run_ea01 {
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
                if let Ok(parsed) = tree.parsed_rust(repo_root, rel) {
                    violations.extend(audit_axiom_ea01_source(
                        &parsed.source,
                        &parsed.ir,
                        rel,
                        spec,
                    ));
                }
            }
        }
    }

    // 3. Axiom EA-03 across all `substrate/interpretation/ffi/src/**/*.rs` files (cached hits).
    if run_ea03 {
        for file in &tree.files {
            let rel = file.rel.as_str();
            if !rel.starts_with("substrate/interpretation/ffi/src/") || !rel.ends_with(".rs") {
                continue;
            }
            if let Ok(parsed) = tree.parsed_rust(repo_root, rel) {
                violations.extend(audit_axiom_ea03_ffi_source(&parsed.source, &parsed.ir, rel));
            }
        }
    }

    // 4. Axiom EA-04 across all System crate production `src/**/*.rs` files (cached hits).
    if run_ea04 {
        run_ea04_for_scope(repo_root, tree, None, &mut violations);
    }

    violations
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envelope::ENVELOPE_AXIOMS;
    use crate::gates::unsafe_constitution::has_unconditional_forbid_unsafe;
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
        // 1. Same-line smuggling after `#[cfg(test)] mod t {}` MUST NOT be blanked.
        let smuggled =
            "#[cfg(test)] mod t {} pub fn evil() { let _ = std::net::TcpStream::connect(\"\"); }\n";
        let prod = ParsedRustFile::from_source(smuggled.to_string())
            .prod_code()
            .to_string();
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
        let host_spec = spec_for("substrate/interpretation/runtime");
        let unbal_hits = audit_axiom_ea01_source(
            unbalanced,
            &ir_bad,
            "substrate/interpretation/runtime/src/x.rs",
            host_spec,
        );
        assert!(
            unbal_hits.iter().any(|h| h.contains("RustIr fail-closed")),
            "expected EA-01 fail-closed error, got: {unbal_hits:?}"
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
            let hits = audit_axiom_ea01_source(
                bad_use,
                &ir,
                "substrate/interpretation/runtime/src/bad.rs",
                host_spec,
            );
            assert!(
                !hits.is_empty(),
                "expected Axiom EA-01 violation for `{bad_use}`, got none"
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
            audit_axiom_ea01_source(
                ok_use,
                &ir_ok,
                "substrate/interpretation/runtime/src/ok.rs",
                host_spec
            )
            .is_empty()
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
        let ea03_cast = audit_axiom_ea03_ffi_source(
            multiline_cast,
            &ir_cast,
            "substrate/interpretation/ffi/src/kernel.rs",
        );
        assert!(
            ea03_cast.iter().any(|h| h.contains("as *mut")),
            "expected multi-line `as *mut` violation, got: {ea03_cast:?}"
        );

        let nested_forbid = "mod dummy { #![forbid(unsafe_code)] }\npub fn real() {}\n";
        assert!(
            !has_unconditional_forbid_unsafe(nested_forbid),
            "nested `mod dummy {{ #![forbid(unsafe_code)] }}` must NOT satisfy crate-top forbid"
        );
        assert!(has_unconditional_forbid_unsafe(
            "// header\n//! doc\n#![no_std]\n#![forbid(unsafe_code)]\npub fn real() {}\n"
        ));

        // Safe `pub extern "C" fn` without `ffi_guard` MUST FAIL EA-03; spoofed `let ffi_guard = 1;` MUST FAIL.
        let unguarded_safe_c =
            "pub extern \"C\" fn raw_c() -> u32 { let ffi_guard = 1; ffi_guard }\n";
        let ir_safe_c = RustIr::parse(unguarded_safe_c);
        let ea03_safe_c = audit_axiom_ea03_ffi_source(
            unguarded_safe_c,
            &ir_safe_c,
            "substrate/interpretation/ffi/src/lib.rs",
        );
        assert!(
            ea03_safe_c
                .iter()
                .any(|h| h.contains("extern \"C\" panic guard")),
            "expected unguarded safe extern \"C\" fn violation, got: {ea03_safe_c:?}"
        );

        // 5. Bare `compile_fail`, `ignore`, and `no_run` doctests MUST FAIL EA-05; pinned PASSES.
        let bare_cf = "/// ```compile_fail\n/// let x: u8 = \"bad\";\n/// ```\npub fn f() {}\n";
        assert_eq!(
            audit_axiom_ea05_doctests(bare_cf, "substrate/abstraction/liminal/src/bad.rs").len(),
            1
        );
        let pinned_cf =
            "/// ```compile_fail,E0277\n/// let x: u8 = \"bad\";\n/// ```\npub fn f() {}\n";
        assert!(
            audit_axiom_ea05_doctests(pinned_cf, "substrate/abstraction/liminal/src/ok.rs")
                .is_empty()
        );
        for bad_doc in [
            "/// ```ignore\n/// fn skipped() {}\n/// ```\npub fn a() {}\n",
            "/// ```rust,no_run\n/// fn unrun() {}\n/// ```\npub fn b() {}\n",
            "/// ````compile_fail\n/// let x = 1;\n/// ````\npub fn c() {}\n",
            "/**\n * ```ignore\n * fn block_skip() {}\n * ```\n */\npub fn d() {}\n",
        ] {
            assert!(
                !audit_axiom_ea05_doctests(bad_doc, "substrate/abstraction/liminal/src/bad.rs")
                    .is_empty(),
                "expected EA-05 doctest violation for `{bad_doc}`"
            );
        }

        // 6. Raw `unsafe { *p }` outside `substrate/interpretation/ffi/src/ffi_ptr.rs` MUST FAIL EA-03; delegating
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
        let ea03_raw = audit_axiom_ea03_ffi_source(
            raw_outside,
            &ir_raw,
            "substrate/interpretation/ffi/src/kernel.rs",
        );
        assert!(
            ea03_raw.iter().any(|h| h.contains("ffi_ptr.rs")),
            "expected raw unsafe block outside ffi_ptr.rs violation, got: {ea03_raw:?}"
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
        let ea03_del = audit_axiom_ea03_ffi_source(
            clean_delegated,
            &ir_del,
            "substrate/interpretation/ffi/src/kernel.rs",
        );
        assert!(
            ea03_del.is_empty(),
            "clean ffi_ptr::* delegation should pass EA-03, got: {ea03_del:?}"
        );

        // 7. RepoTree RustIr cache parses each `.rs` file once and reuses the cached Arc.
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let tree = RepoTree::scan(root).expect("scan repo");
        assert_eq!(tree.cached_rs_count(), 0);
        let p1 = tree
            .parsed_rust(root, "substrate/abstraction/liminal/src/lib.rs")
            .expect("parse lib.rs");
        let p2 = tree
            .parsed_rust(root, "substrate/abstraction/liminal/src/lib.rs")
            .expect("cache hit lib.rs");
        assert_eq!(tree.cached_rs_count(), 1);
        assert!(std::sync::Arc::ptr_eq(&p1, &p2));
    }

    #[test]
    fn adversarial_controls_for_track_e_rust_ir_and_ea01_ea03_bypasses() {
        let host_spec = spec_for("substrate/interpretation/runtime");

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
        let prod = ParsedRustFile::from_source(char_blind.to_string())
            .prod_code()
            .to_string();
        assert!(
            prod.contains("TcpStream") && prod.contains("unsafe"),
            "escaped char literals blinded trailing code: `{prod}`"
        );
        let ir_cb = RustIr::parse(char_blind);
        assert!(ir_cb.parse_errors.is_empty());
        assert!(
            !audit_axiom_ea01_source(
                char_blind,
                &ir_cb,
                "substrate/interpretation/runtime/src/x.rs",
                host_spec
            )
            .is_empty()
        );

        // E1-2: `#[cfg(test)] const fn` MUST NOT swallow following production items.
        let const_fn_cfg = concat!(
            "#[cfg(test)] const fn helper() -> u32 { 7 }\n",
            "pub fn sneaky() { let _ = std::net::TcpStream::connect(\"x\"); }\n",
        );
        let prod_cf = ParsedRustFile::from_source(const_fn_cfg.to_string())
            .prod_code()
            .to_string();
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

        // E1-4: Raw identifiers `r#std::r#net` MUST be normalized and caught by EA-01.
        let raw_ident_bypass = "use r#std::r#net::TcpStream;\npub fn f() {}\n";
        let ir_ri = RustIr::parse(raw_ident_bypass);
        assert!(
            !audit_axiom_ea01_source(
                raw_ident_bypass,
                &ir_ri,
                "substrate/interpretation/runtime/src/x.rs",
                host_spec
            )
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
        for bad_ea01 in [
            "extern crate std as s;\npub fn f() {}\n",
            "extern crate core;\npub fn f() {}\n",
            "use std::os::unix::fs::MetadataExt;\npub fn f() {}\n",
            "pub fn f() { let _ = std::os::unix::fs::symlink(\"a\", \"b\"); }\n",
            "pub fn f() { let _ = std::env::var(\"SECRET\"); }\n",
            "#[path = \"../evil.rs\"]\nmod evil;\n",
            "include!(\"evil.rs\");\n",
        ] {
            let ir = RustIr::parse(bad_ea01);
            let hits = audit_axiom_ea01_source(
                bad_ea01,
                &ir,
                "substrate/interpretation/runtime/src/bad.rs",
                host_spec,
            );
            assert!(
                !hits.is_empty(),
                "expected Axiom EA-01 violation for `{bad_ea01}`, got none"
            );
        }

        // E3-1..E3-3: `return *p`, non-whitelisted calls (`ptr::read`, `.as_ref()`,
        // `.wrapping_add()`), and non-root `ffi_guard` MUST FAIL EA-03.
        for bad_ea03 in [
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
            let ir = RustIr::parse(bad_ea03);
            let hits = audit_axiom_ea03_ffi_source(
                bad_ea03,
                &ir,
                "substrate/interpretation/ffi/src/kernel.rs",
            );
            assert!(
                !hits.is_empty(),
                "expected Axiom EA-03 violation for `{bad_ea03}`, got none"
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

    #[test]
    fn adversarial_positive_and_negative_controls_for_axiom_ea04() {
        // EA-04-1: Transitive 3-hop error closure catches indirect `String` & `char` payloads,
        // while pure scalar/enum closure passes cleanly.
        let good_src = concat!(
            "pub struct LeafCode { pub code: u16, pub kind: Option<std::io::ErrorKind> }\n",
            "pub enum GoodErr { Leaf(LeafCode), Empty }\n",
        );
        let bad_src = concat!(
            "pub struct HiddenLeak { pub raw: String }\n",
            "pub struct MidWrap { pub inner: HiddenLeak }\n",
            "pub enum BadErr { Wrapped(MidWrap) }\n",
            "pub enum CharLeakErr { BadChar(char) }\n",
        );
        let build_idx = |rel: &str, src: &str| {
            let ir = RustIr::parse(src);
            let mut idx: WorkspaceTypeIndex = BTreeMap::new();
            for def in ir.extract_prod_type_defs(src) {
                let refs = extract_field_type_refs(&ir, src, &def);
                idx.entry(def.name)
                    .or_default()
                    .push((rel.to_string(), def.line, refs));
            }
            idx
        };
        let good_idx = build_idx("substrate/interpretation/runtime/src/good.rs", good_src);
        assert!(
            audit_axiom_ea04_1_error_closure(
                &good_idx,
                &[("substrate/interpretation/runtime/src/good.rs", "GoodErr")]
            )
            .is_empty()
        );
        let bad_idx = build_idx("substrate/interpretation/runtime/src/bad.rs", bad_src);
        let bad_hits = audit_axiom_ea04_1_error_closure(
            &bad_idx,
            &[
                ("substrate/interpretation/runtime/src/bad.rs", "BadErr"),
                ("substrate/interpretation/runtime/src/bad.rs", "CharLeakErr"),
            ],
        );
        assert!(
            bad_hits.iter().any(|h| h.contains("HiddenLeak -> String")),
            "expected 3-hop transitive String leak catch, got {bad_hits:?}"
        );
        assert!(
            bad_hits.iter().any(|h| h.contains("CharLeakErr -> char")),
            "expected char payload catch, got {bad_hits:?}"
        );

        // EA-04-2: Rejects `#[derive(Clone)]` / manual `impl Clone` on Move-only secret types,
        // `impl Deref for Confined*`, and unauthorized raw `&str` / `&[u8]` return from
        // `impl Confined*`; accepts redacted Move-only struct.
        let clean_secret = concat!(
            "pub struct ConfinedBox { inner: String }\n",
            "impl ConfinedBox { pub fn is_empty(&self) -> bool { self.inner.is_empty() } }\n",
        );
        let ir_clean = RustIr::parse(clean_secret);
        assert!(
            audit_axiom_ea04_2_secret_types(clean_secret, &ir_clean, "adapters/llm/src/x.rs")
                .is_empty()
        );
        let bad_secret = concat!(
            "#[derive(Clone, Debug)]\n",
            "pub struct ConfinedText { raw: String }\n",
            "impl Clone for OverlayPool { fn clone(&self) -> Self { unimplemented!() } }\n",
            "impl std::ops::Deref for ConfinedText { type Target = str; fn deref(&self) -> &str { &self.raw } }\n",
            "impl ConfinedText {\n",
            "    pub fn leak_str(&self) -> &str { &self.raw }\n",
            "    pub fn leak_bytes(&self) -> &[u8] { self.raw.as_bytes() }\n",
            "}\n",
        );
        let ir_bad_sec = RustIr::parse(bad_secret);
        let sec_hits =
            audit_axiom_ea04_2_secret_types(bad_secret, &ir_bad_sec, "adapters/llm/src/bad.rs");
        assert!(sec_hits.iter().any(|h| h.contains("derive(Debug)")));
        assert!(sec_hits.iter().any(|h| h.contains("derive(Clone)")));
        assert!(
            sec_hits
                .iter()
                .any(|h| h.contains("impl Clone for OverlayPool"))
        );
        assert!(
            sec_hits
                .iter()
                .any(|h| h.contains("impl Deref for ConfinedText"))
        );
        assert!(sec_hits.iter().any(|h| h.contains("leak_str")));
        assert!(sec_hits.iter().any(|h| h.contains("leak_bytes")));

        // EA-04-3: Rejects missing Drop, empty Drop, `.clear()`-only Drop, and bare `String` inside
        // verified wrapper; accepts Drop calling `scrub_string_capacity` and clean wrapper.
        let good_drop = concat!(
            "pub struct ConfinedText { raw: String }\n",
            "impl Drop for ConfinedText { fn drop(&mut self) { scrub_string_capacity(&mut self.raw); } }\n",
            "pub struct ConfinedTurnResult { text: ConfinedText, attempts: u8 }\n",
        );
        let ir_gd = RustIr::parse(good_drop);
        assert!(
            audit_axiom_ea04_3_drop_scrub(
                good_drop,
                &ir_gd,
                "apps/liminika/llama/src/ok.rs",
                &["ConfinedText"],
                &["ConfinedTurnResult"],
            )
            .is_empty()
        );
        let bad_drop = concat!(
            "pub struct ConfinedText { raw: String }\n",
            "impl Drop for ConfinedText { fn drop(&mut self) { self.raw.clear(); } }\n",
            "pub struct MissingDrop { raw: Vec<u8> }\n",
            "pub struct BadWrapper { leaked: String }\n",
        );
        let ir_bd = RustIr::parse(bad_drop);
        let drop_hits = audit_axiom_ea04_3_drop_scrub(
            bad_drop,
            &ir_bd,
            "apps/liminika/llama/src/bad.rs",
            &["ConfinedText", "MissingDrop"],
            &["BadWrapper"],
        );
        assert!(
            drop_hits
                .iter()
                .any(|h| h.contains("non-vacuous Drop scrub"))
        );
        assert!(
            drop_hits
                .iter()
                .any(|h| h.contains("missing production `impl Drop for MissingDrop`"))
        );
        assert!(
            drop_hits
                .iter()
                .any(|h| h.contains("bare unguarded `String`"))
        );

        // EA-04-4: Rejects confined identifiers in `PublicOnly` match arm and `public_*` fn body;
        // accepts `LocalInclusive` arm and clean `public_*` fn.
        let good_pub = concat!(
            "fn read(s: TelemetryScope) -> usize {\n",
            "    match s {\n",
            "        TelemetryScope::PublicOnly => self.public_plane.len(),\n",
            "        TelemetryScope::LocalInclusive => self.local_plane.len(),\n",
            "    }\n",
            "}\n",
            "pub fn public_summary(&self) -> usize { self.public_resident.len() }\n",
        );
        let ir_gp = RustIr::parse(good_pub);
        assert!(
            audit_axiom_ea04_4_public_isolation(
                good_pub,
                &ir_gp,
                "substrate/interpretation/runtime/src/ok.rs"
            )
            .is_empty()
        );
        let bad_pub = concat!(
            "fn read_bad(s: TelemetryScope) -> usize {\n",
            "    match s {\n",
            "        TelemetryScope::PublicOnly => self.local_plane.len(),\n",
            "        TelemetryScope::LocalInclusive => self.local_plane.len(),\n",
            "    }\n",
            "}\n",
            "pub fn public_leak(&self) -> usize { self.confined_resident.len() }\n",
        );
        let ir_bp = RustIr::parse(bad_pub);
        let pub_hits = audit_axiom_ea04_4_public_isolation(
            bad_pub,
            &ir_bp,
            "substrate/interpretation/runtime/src/bad.rs",
        );
        assert!(pub_hits.iter().any(|h| h.contains("local_plane")));
        assert!(pub_hits.iter().any(|h| h.contains("confined_resident")));
    }
}
