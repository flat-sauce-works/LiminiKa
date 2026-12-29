// name: xtask/src/gates/axioms_ea04_scrub.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Axiom EA-04-3 (scrub primitives, by-value `black_box` DSE ban, `impl Drop` duty) and EA-04-4
//! (`PublicOnly` match-arm and `public_*` function isolation) flat sibling module.

use crate::envelope::{
    EA04_PUBLIC_FN_PREFIXES, EA04_PUBLIC_ONLY_FORBIDDEN_IDENTS, EA04_SCRUB_CALLEE_NAMES,
};
use crate::gates::axioms_ea04::{extract_field_type_refs, extract_prod_impl_blocks};
use crate::scanner::{RustIr, TokKind};

/// Verifies Stage (a) of Axiom EA-04-3: canonical shared scrub primitive definitions themselves
/// take `&mut`, invoke `black_box(...)`, and emit a `compiler_fence(...SeqCst)`.
pub fn audit_axiom_ea04_3_scrub_primitives(
    source: &str,
    ir: &RustIr,
    rel_path: &str,
    primitive_names: &[&str],
) -> Vec<String> {
    let mut violations = Vec::new();
    let n = ir.tokens.len();
    for &prim in primitive_names {
        let mut found = false;
        let mut i = 0usize;
        while i + 2 < n {
            let tok = ir.tokens[i];
            if ir.is_in_cfg_test(tok.start) {
                i += 1;
                continue;
            }
            if tok.kind == TokKind::Ident
                && &source[tok.start..tok.end] == "fn"
                && ir.tokens[i + 1].kind == TokKind::Ident
                && ir.ident_text(ir.tokens[i + 1], source) == prim
            {
                let mut p = i + 2;
                while p < n && ir.tokens[p].kind != TokKind::OpenParen {
                    p += 1;
                }
                let Some(close_p) = (p < n).then(|| ir.tokens[p].pair).flatten() else {
                    i += 1;
                    continue;
                };
                let mut bo = close_p + 1;
                while bo < n && ir.tokens[bo].kind != TokKind::OpenBrace {
                    bo += 1;
                }
                let Some(bc) = (bo < n).then(|| ir.tokens[bo].pair).flatten() else {
                    i += 1;
                    continue;
                };
                found = true;
                let has_mut_param = ((p + 1)..close_p).any(|idx| {
                    ir.tokens[idx].kind == TokKind::Punct(b'&')
                        && idx + 1 < close_p
                        && ir.tokens[idx + 1].kind == TokKind::Ident
                        && &source[ir.tokens[idx + 1].start..ir.tokens[idx + 1].end] == "mut"
                });
                let mut saw_black_box = false;
                let mut saw_fence = false;
                let mut saw_seq_cst = false;
                for idx in (bo + 1)..bc {
                    if ir.tokens[idx].kind == TokKind::Ident {
                        match ir.ident_text(ir.tokens[idx], source) {
                            "black_box" => saw_black_box = true,
                            "compiler_fence" => saw_fence = true,
                            "SeqCst" => saw_seq_cst = true,
                            _ => {}
                        }
                    }
                }
                if !has_mut_param || !saw_black_box || !saw_fence || !saw_seq_cst {
                    violations.push(format!(
                        "Envelope Axiom EA-04-3 (canonical scrub primitive): {rel_path}:{}: \
                         `fn {prim}` must accept `&mut` and contain both `black_box` and \
                         `compiler_fence(Ordering::SeqCst)`",
                        tok.line
                    ));
                }
                break;
            }
            i += 1;
        }
        if !found {
            violations.push(format!(
                "Envelope Axiom EA-04-3 (canonical scrub primitive): `{rel_path}`: missing \
                 canonical scrub primitive `fn {prim}`"
            ));
        }
    }
    violations
}

/// Scans a token range inside a `Drop` / `zero_scrub` / `scrub` body and rejects `let _ = ...
/// black_box(<arg>)` calls that pass by value or immutable reference instead of `&mut` or a
/// mutable slice/parameter (prevents DSE regressions like `black_box(self.len)`).
fn scan_scrub_range_for_by_value_black_box(
    ir: &RustIr,
    source: &str,
    range: std::ops::Range<usize>,
    rel_path: &str,
    scope: &str,
    violations: &mut Vec<String>,
) {
    let end = range.end.min(ir.tokens.len());
    let mut k = range.start;
    while k + 3 < end {
        if ir.tokens[k].kind == TokKind::Ident
            && &source[ir.tokens[k].start..ir.tokens[k].end] == "let"
            && ir.tokens[k + 1].kind == TokKind::Ident
            && &source[ir.tokens[k + 1].start..ir.tokens[k + 1].end] == "_"
            && ir.tokens[k + 2].kind == TokKind::Punct(b'=')
        {
            let mut p = k + 3;
            while p + 1 < end
                && ir.tokens[p].kind != TokKind::Punct(b';')
                && ir.tokens[p].kind != TokKind::OpenParen
            {
                if ir.tokens[p].kind == TokKind::Ident
                    && ir.ident_text(ir.tokens[p], source) == "black_box"
                    && ir.tokens[p + 1].kind == TokKind::OpenParen
                    && let Some(close_p) = ir.tokens[p + 1].pair
                {
                    let arg_start = p + 2;
                    let arg_end = close_p.min(end);
                    let is_mut_ref = arg_start + 1 < arg_end
                        && ir.tokens[arg_start].kind == TokKind::Punct(b'&')
                        && ir.tokens[arg_start + 1].kind == TokKind::Ident
                        && &source[ir.tokens[arg_start + 1].start..ir.tokens[arg_start + 1].end]
                            == "mut";
                    let is_known_mut_ident = arg_start + 1 == arg_end
                        && ir.tokens[arg_start].kind == TokKind::Ident
                        && matches!(
                            ir.ident_text(ir.tokens[arg_start], source),
                            "buf" | "slot" | "slice" | "dst"
                        );
                    let calls_mut_accessor = (arg_start..arg_end).any(|idx| {
                        ir.tokens[idx].kind == TokKind::Ident
                            && matches!(
                                ir.ident_text(ir.tokens[idx], source),
                                "as_mut_slice" | "as_mut_array" | "as_mut" | "as_bytes_mut"
                            )
                    });
                    if !is_mut_ref && !is_known_mut_ident && !calls_mut_accessor {
                        violations.push(format!(
                            "Envelope Axiom EA-04-3 (by-value black_box DSE): {rel_path}:{}: \
                             `{scope}` passes non-`&mut` argument to `black_box(...)`; use \
                             `scrub_slot_in_place` / `scrub_slice_in_place` / `black_box(&mut ...)`",
                            ir.tokens[p].line
                        ));
                    }
                    k = close_p + 1;
                    break;
                }
                p += 1;
            }
        }
        k += 1;
    }
}

/// Checks Stage (b) of Axiom EA-04-3 across all production `impl Drop` and `fn zero_scrub`/`scrub`
/// bodies in `rel_path` to reject by-value or immutable `black_box(...)` DSE patterns.
pub fn audit_axiom_ea04_3_black_box_dse(source: &str, ir: &RustIr, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for imp in extract_prod_impl_blocks(ir, source) {
        if imp.trait_name.as_deref() == Some("Drop") {
            scan_scrub_range_for_by_value_black_box(
                ir,
                source,
                (imp.body_open + 1)..imp.body_close,
                rel_path,
                &format!("impl Drop for {}", imp.target_type),
                &mut violations,
            );
        }
    }
    let n = ir.tokens.len();
    let mut i = 0usize;
    while i + 2 < n {
        let tok = ir.tokens[i];
        if ir.is_in_cfg_test(tok.start) {
            i += 1;
            continue;
        }
        if tok.kind == TokKind::Ident
            && &source[tok.start..tok.end] == "fn"
            && ir.tokens[i + 1].kind == TokKind::Ident
        {
            let fn_name = ir.ident_text(ir.tokens[i + 1], source);
            if matches!(fn_name, "zero_scrub" | "scrub") || fn_name.starts_with("scrub_") {
                let mut k = i + 2;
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
                    scan_scrub_range_for_by_value_black_box(
                        ir,
                        source,
                        (k + 1)..close,
                        rel_path,
                        &format!("fn {fn_name}"),
                        &mut violations,
                    );
                }
            }
        }
        i += 1;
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

fn scan_public_only_forbidden_idents(
    ir: &RustIr,
    source: &str,
    range: std::ops::Range<usize>,
    rel_path: &str,
    scope_label: &str,
    subject: &str,
    violations: &mut Vec<String>,
) {
    for t in &ir.tokens[range.start..range.end.min(ir.tokens.len())] {
        if t.kind == TokKind::Ident {
            let ident = ir.ident_text(*t, source);
            if EA04_PUBLIC_ONLY_FORBIDDEN_IDENTS.contains(&ident) {
                violations.push(format!(
                    "Envelope Axiom EA-04-4 ({scope_label}): {rel_path}:{}: {subject} must not \
                     reference confined/local identifier `{ident}`",
                    t.line
                ));
            }
        }
    }
}

/// Checks Axiom EA-04-4 (`PublicOnly` match-arm RHS and `public_*` / `append_public_*` function
/// body isolation) on one production source file.
pub fn audit_axiom_ea04_4_public_isolation(
    source: &str,
    ir: &RustIr,
    rel_path: &str,
) -> Vec<String> {
    let mut violations = Vec::new();
    let n = ir.tokens.len();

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
                scan_public_only_forbidden_idents(
                    ir,
                    source,
                    rhs_start..rhs_end,
                    rel_path,
                    "PublicOnly arm isolation",
                    "`PublicOnly` match arm",
                    &mut violations,
                );
            }
        }
        i += 1;
    }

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
                    scan_public_only_forbidden_idents(
                        ir,
                        source,
                        (k + 1)..close,
                        rel_path,
                        "public fn isolation",
                        &format!("`fn {fn_name}`"),
                        &mut violations,
                    );
                }
            }
        }
        j += 1;
    }
    violations
}
