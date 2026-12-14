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
    ENVELOPE_AXIOMS, EnvelopeAxiomId, FFI_PTR_THIN_SHELL_FILE,
    FFI_RAW_PTR_OPS_FORBIDDEN_OUTSIDE_SHELL, FFI_REQUIRED_GUARD_CALLEES,
    M4_COMPILE_FAIL_SCAN_PREFIXES, WORKSPACE_CRATES,
};
use crate::scanner::{RepoTree, RustIr, TokKind};

/// Checks Axiom M1 on one production source file using its pre-parsed [`RustIr`].
///
/// Rejects:
/// - Any fail-closed `RustIr` parse error (unbalanced braces, unclosed `#[cfg(test)]`, etc.)
/// - `use std as ...`, `use std::*`, `use core as ...`, `use core::*`
/// - Brace-expanded `std::{fs, net, time, process, env}` imports violating the crate's allowed
///   capability list (`env` is denied on `zero_external_deps_transitive` non-transport files).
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

    let allow_fs = spec.allowed_std_fs_src_files.contains(&rel_path);
    let allow_net = spec.allowed_std_net_src_files.contains(&rel_path);
    let allow_time = spec.allowed_std_time_src_files.contains(&rel_path);
    let allow_process = spec.allowed_std_process_src_files.contains(&rel_path);
    let is_realization_transport = spec.boundary_role == BoundaryRole::Realization && allow_net;
    let forbid_env = spec.zero_external_deps_transitive && !is_realization_transport;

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
        match sub {
            "fs" if !allow_fs => {
                violations.push(format!(
                    "Envelope Axiom M1 (capability monotonicity): {rel_path}:{}: disallowed \
                     `std::fs` import in `{}`",
                    entry.line, spec.dir
                ));
            }
            "net" if !allow_net => {
                violations.push(format!(
                    "Envelope Axiom M1 (capability monotonicity): {rel_path}:{}: disallowed \
                     `std::net` import in `{}`",
                    entry.line, spec.dir
                ));
            }
            "process" if !allow_process => {
                violations.push(format!(
                    "Envelope Axiom M1 (capability monotonicity): {rel_path}:{}: disallowed \
                     `std::process` import in `{}`",
                    entry.line, spec.dir
                ));
            }
            "env" if forbid_env => {
                violations.push(format!(
                    "Envelope Axiom M1 (capability monotonicity): {rel_path}:{}: disallowed \
                     `std::env` import in pure crate `{}`",
                    entry.line, spec.dir
                ));
            }
            "time" if !allow_time => {
                let leaf = entry.segments.get(2).map(String::as_str);
                let allowed_duration = !entry.is_wildcard && leaf == Some("Duration");
                if !allowed_duration {
                    violations.push(format!(
                        "Envelope Axiom M1 (capability monotonicity): {rel_path}:{}: disallowed \
                         `std::time` import in `{}` (only `std::time::Duration` is permitted)",
                        entry.line, spec.dir
                    ));
                }
            }
            _ => {}
        }
    }
    violations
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
    //    constructors (zero raw deref, `.add`, `.offset`, `from_raw_parts*`, `.read`, `.write`).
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
                let text = &source[tok.start..tok.end];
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
                    // Reject unary pointer dereference `*ptr` inside `unsafe` outside `ffi_ptr.rs`
                    // (allow binary multiplication only when preceded by an ident/number/`)`/`]`).
                    let prev_kind = (i > open_idx + 1).then(|| ir.tokens[i - 1].kind);
                    let looks_binary = matches!(
                        prev_kind,
                        Some(
                            TokKind::Ident
                                | TokKind::Number
                                | TokKind::CloseParen
                                | TokKind::CloseBracket
                        )
                    );
                    if !looks_binary {
                        violations.push(format!(
                            "Envelope Axiom M3a (FFI pointer flow): {rel_path}:{}: raw pointer \
                             dereference inside `unsafe` is confined to \
                             `{FFI_PTR_THIN_SHELL_FILE}`",
                            tok.line
                        ));
                    }
                }
                if tok.kind == TokKind::Punct(b'.')
                    && let Some(next_tok) = ir.tokens.get(i + 1)
                    && next_tok.kind == TokKind::Ident
                {
                    let method = &source[next_tok.start..next_tok.end];
                    if matches!(method, "read" | "write" | "cast_mut") {
                        violations.push(format!(
                            "Envelope Axiom M3a (FFI pointer flow): {rel_path}:{}: raw pointer \
                             method `.{method}()` inside `unsafe` is confined to \
                             `{FFI_PTR_THIN_SHELL_FILE}`",
                            next_tok.line
                        ));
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

    // 3. Token-based verification that EVERY `pub [unsafe] extern "C" fn` (safe and unsafe alike)
    //    invokes an approved panic-boundary guard (`ffi_guard` / `ffi_guard_val` / `catch_unwind`)
    //    as a genuine function call inside its body.
    for ext_fn in ir.extract_pub_extern_c_fns(source) {
        let mut has_guard_call = false;
        let mut i = ext_fn.body_open_tok + 1;
        while i < ext_fn.body_close_tok {
            let tok = ir.tokens[i];
            if tok.kind == TokKind::Ident {
                let ident = &source[tok.start..tok.end];
                if FFI_REQUIRED_GUARD_CALLEES.contains(&ident)
                    && ir.tokens.get(i + 1).map(|t| t.kind) == Some(TokKind::OpenParen)
                {
                    has_guard_call = true;
                    break;
                }
            }
            i += 1;
        }
        if !has_guard_call {
            violations.push(format!(
                "Envelope Axiom M3a (extern \"C\" panic guard): {rel_path}:{}: `pub {}extern \
                 \"C\" fn {}` must wrap its body in `ffi_guard(...)` / `ffi_guard_val(...)` / \
                 `catch_unwind(...)`",
                ext_fn.line,
                if ext_fn.is_unsafe { "unsafe " } else { "" },
                ext_fn.name
            ));
        }
    }

    violations
}

/// Checks Axiom M4 (bare `compile_fail` doctest ban) on one Rust source file.
pub fn audit_axiom_m4_bare_compile_fail(source: &str, rel_path: &str) -> Vec<String> {
    RustIr::find_bare_compile_fail_doctests(source)
        .into_iter()
        .map(|lineno| {
            format!(
                "Envelope Axiom M4 (non-vacuous proof witness): {rel_path}:{lineno}: bare \
                 ```` ```compile_fail ```` doctest must pin a rustc error code (e.g. \
                 ```` ```compile_fail,E0277 ````)"
            )
        })
        .collect()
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
            violations.extend(audit_axiom_m4_bare_compile_fail(&parsed.source, rel));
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

        // 5. Bare `compile_fail` doctest MUST FAIL M4; pinned `compile_fail,E0277` MUST PASS.
        let bare_cf = "/// ```compile_fail\n/// let x: u8 = \"bad\";\n/// ```\npub fn f() {}\n";
        assert_eq!(
            audit_axiom_m4_bare_compile_fail(bare_cf, "crates/liminal/src/bad.rs").len(),
            1
        );
        let pinned_cf =
            "/// ```compile_fail,E0277\n/// let x: u8 = \"bad\";\n/// ```\npub fn f() {}\n";
        assert!(audit_axiom_m4_bare_compile_fail(pinned_cf, "crates/liminal/src/ok.rs").is_empty());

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
}
