// name: xtask/src/gates/axioms_ea04_scrub.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Axiom EA-04-3 (scrub primitives, by-value `black_box` DSE ban, `impl Drop` duty) and EA-04-4
//! (`PublicOnly` match-arm and `public_*` function isolation) flat sibling module.

use crate::envelope::{
    CONFINED_SECRET_TYPE_SPECS, EA04_ALLOWED_SCALAR_LEAF_TYPES, EA04_CANONICAL_SCRUB_PRIMITIVES,
    EA04_PUBLIC_FN_PREFIXES, EA04_PUBLIC_ONLY_FORBIDDEN_IDENTS, EA04_SCRUB_CALLEE_NAMES,
    EA04_TRUSTED_SCRUB_GUARDS, SecretScrubDuty,
};
use crate::gates::axioms_ea04::{
    TypeFieldRef, WorkspaceTypeIndex, collect_type_idents_in_range, extract_field_type_refs,
    extract_prod_impl_blocks,
};
use crate::scanner::rust_ir::TypeDefSpan;
use crate::scanner::{RustIr, TokKind};

/// Extracts top-level / module-level production `type Name = Rhs;` aliases (skipping associated
/// types inside `impl`/`trait` blocks and bodies of `fn`/`struct`/`enum`) so EA-04-1 resolves
/// workspace type aliases transitively while failing closed on unindexed/external types.
pub(crate) fn extract_prod_type_aliases(
    ir: &RustIr,
    source: &str,
) -> Vec<(String, usize, Vec<TypeFieldRef>)> {
    let mut out = Vec::new();
    let n = ir.tokens.len();
    let mut i = 0usize;
    while i + 1 < n {
        let tok = ir.tokens[i];
        if ir.is_in_cfg_test(tok.start) {
            i += 1;
            continue;
        }
        if tok.kind == TokKind::Ident {
            let kw = &source[tok.start..tok.end];
            if matches!(kw, "impl" | "trait" | "fn" | "struct" | "enum") {
                let mut k = i + 1;
                while k < n {
                    match ir.tokens[k].kind {
                        TokKind::OpenParen | TokKind::OpenBracket => {
                            k = ir.tokens[k].pair.map_or(k + 1, |c| c + 1);
                        }
                        TokKind::OpenBrace => {
                            i = ir.tokens[k].pair.map_or(k + 1, |c| c + 1);
                            break;
                        }
                        TokKind::Punct(b';') => {
                            i = k + 1;
                            break;
                        }
                        _ => k += 1,
                    }
                }
                if k >= n {
                    break;
                }
                continue;
            }
            if kw == "type" && ir.tokens[i + 1].kind == TokKind::Ident {
                let name = ir.ident_text(ir.tokens[i + 1], source).to_string();
                let line = tok.line;
                let mut k = i + 2;
                let mut eq_idx = None;
                let mut semi_idx = None;
                while k < n {
                    match ir.tokens[k].kind {
                        TokKind::OpenParen | TokKind::OpenBracket | TokKind::OpenBrace => {
                            k = ir.tokens[k].pair.map_or(k + 1, |c| c + 1);
                        }
                        TokKind::Punct(b'=') if eq_idx.is_none() => {
                            eq_idx = Some(k);
                            k += 1;
                        }
                        TokKind::Punct(b';') => {
                            semi_idx = Some(k);
                            break;
                        }
                        _ => k += 1,
                    }
                }
                if let (Some(eq), Some(semi)) = (eq_idx, semi_idx) {
                    let mut refs = Vec::new();
                    collect_type_idents_in_range(ir, source, eq + 1, semi, &mut refs);
                    out.push((name, line, refs));
                    i = semi + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    out
}

/// Rejects unrestricted `pub` raw-buffer fields (`[u8...]`, `String`, `Vec`, `str`, `Cow`,
/// `PathBuf`, `OsString`, `CStr`, `CString`, `Box`) on sealed secret-bearing structs.
pub(crate) fn audit_sealed_pub_raw_fields(
    ir: &RustIr,
    source: &str,
    rel_path: &str,
    def: &TypeDefSpan,
    violations: &mut Vec<String>,
) {
    let (Some(bo), Some(bc)) = (def.body_open_tok, def.body_close_tok) else {
        return;
    };
    let check_type_range = |start: usize, end: usize, field_line: usize, out: &mut Vec<String>| {
        let mut idents = Vec::new();
        collect_type_idents_in_range(ir, source, start, end, &mut idents);
        let has_byte_arr_or_slice = (start..end.saturating_sub(2)).any(|idx| {
            ir.tokens[idx].kind == TokKind::OpenBracket
                && ir.tokens[idx + 1].kind == TokKind::Ident
                && ir.ident_text(ir.tokens[idx + 1], source) == "u8"
                && matches!(
                    ir.tokens[idx + 2].kind,
                    TokKind::CloseBracket | TokKind::Punct(b';')
                )
        });
        let bad_ident = idents.iter().find(|(_, t)| {
            matches!(
                t.as_str(),
                "str"
                    | "String"
                    | "Vec"
                    | "Cow"
                    | "Box"
                    | "PathBuf"
                    | "OsString"
                    | "CStr"
                    | "CString"
            )
        });
        if has_byte_arr_or_slice || bad_ident.is_some() {
            let what = bad_ident.map(|(_, t)| t.as_str()).unwrap_or("[u8]");
            out.push(format!(
                "Envelope Axiom EA-04-2 (public raw secret field ban): {rel_path}:{field_line}: \
                 sealed secret type `{}` exposes unrestricted `pub` raw `{what}` field",
                def.name
            ));
        }
    };

    let mut i = bo + 1;
    let is_tuple = ir.tokens[bo].kind == TokKind::OpenParen;
    while i < bc {
        if ir.tokens[i].kind == TokKind::Punct(b'#')
            && ir.tokens.get(i + 1).map(|t| t.kind) == Some(TokKind::OpenBracket)
        {
            i = ir.tokens[i + 1].pair.map_or(i + 2, |c| c + 1);
            continue;
        }
        let field_start = i;
        let is_unrestricted_pub = ir.tokens[i].kind == TokKind::Ident
            && &source[ir.tokens[i].start..ir.tokens[i].end] == "pub"
            && ir.tokens.get(i + 1).map(|t| t.kind) != Some(TokKind::OpenParen);
        let field_line = ir.tokens[field_start].line;
        let mut type_start = if is_tuple {
            if is_unrestricted_pub { i + 1 } else { i }
        } else {
            bc
        };
        let mut angle = 0usize;
        while i < bc {
            match ir.tokens[i].kind {
                TokKind::Punct(b'<') => {
                    angle += 1;
                    i += 1;
                }
                TokKind::Punct(b'>') => {
                    if !(i > 0 && ir.tokens[i - 1].kind == TokKind::Punct(b'-')) {
                        angle = angle.saturating_sub(1);
                    }
                    i += 1;
                }
                TokKind::OpenParen | TokKind::OpenBracket | TokKind::OpenBrace => {
                    i = ir.tokens[i].pair.map_or(i + 1, |p| p + 1);
                }
                TokKind::Punct(b':') if !is_tuple && angle == 0 && type_start == bc => {
                    type_start = i + 1;
                    i += 1;
                }
                TokKind::Punct(b',') if angle == 0 => break,
                _ => i += 1,
            }
        }
        if is_unrestricted_pub && type_start < i {
            check_type_range(type_start, i, field_line, violations);
        }
        i += 1;
    }
}

/// Extracts parameter names typed as `&mut ...` or `&'lt mut ...` from a function parameter list
/// `(open_paren + 1)..close_paren`.
fn extract_mut_ref_param_names<'a>(
    ir: &RustIr,
    source: &'a str,
    open_paren: usize,
    close_paren: usize,
) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut p = open_paren + 1;
    while p < close_paren {
        let param_start = p;
        let mut angle = 0usize;
        let mut colon_idx = None;
        while p < close_paren {
            match ir.tokens[p].kind {
                TokKind::Punct(b'<') => {
                    angle += 1;
                    p += 1;
                }
                TokKind::Punct(b'>') => {
                    if !(p > 0 && ir.tokens[p - 1].kind == TokKind::Punct(b'-')) {
                        angle = angle.saturating_sub(1);
                    }
                    p += 1;
                }
                TokKind::OpenParen | TokKind::OpenBracket | TokKind::OpenBrace => {
                    p = ir.tokens[p].pair.map_or(p + 1, |c| c + 1);
                }
                TokKind::Punct(b':') if angle == 0 && colon_idx.is_none() => {
                    colon_idx = Some(p);
                    p += 1;
                }
                TokKind::Punct(b',') if angle == 0 => break,
                _ => p += 1,
            }
        }
        let param_end = p;
        if let Some(colon) = colon_idx
            && colon > param_start
            && ir.tokens[colon - 1].kind == TokKind::Ident
            && colon + 2 < param_end
            && ir.tokens[colon + 1].kind == TokKind::Punct(b'&')
        {
            let mut ty_idx = colon + 2;
            if ty_idx < param_end && ir.tokens[ty_idx].kind == TokKind::Lifetime {
                ty_idx += 1;
            }
            if ty_idx < param_end
                && ir.tokens[ty_idx].kind == TokKind::Ident
                && &source[ir.tokens[ty_idx].start..ir.tokens[ty_idx].end] == "mut"
            {
                out.push(ir.ident_text(ir.tokens[colon - 1], source));
            }
        }
        p += 1;
    }
    out
}

/// Returns parameter names from `mut_params` that are NOT shadowed by a `let [mut] <name>` local
/// binding inside `body_range`.
fn filter_unshadowed_mut_params<'a>(
    ir: &RustIr,
    source: &'a str,
    body_range: std::ops::Range<usize>,
    mut_params: Vec<&'a str>,
) -> Vec<&'a str> {
    if mut_params.is_empty() {
        return mut_params;
    }
    let end = body_range.end.min(ir.tokens.len());
    let mut shadowed = Vec::new();
    let mut i = body_range.start;
    while i + 1 < end {
        if ir.tokens[i].kind == TokKind::Ident
            && &source[ir.tokens[i].start..ir.tokens[i].end] == "let"
        {
            let mut j = i + 1;
            if j < end
                && ir.tokens[j].kind == TokKind::Ident
                && &source[ir.tokens[j].start..ir.tokens[j].end] == "mut"
            {
                j += 1;
            }
            if j < end && ir.tokens[j].kind == TokKind::Ident {
                shadowed.push(ir.ident_text(ir.tokens[j], source));
            }
        }
        i += 1;
    }
    mut_params
        .into_iter()
        .filter(|name| !shadowed.contains(name))
        .collect()
}

/// Verifies Stage (a) of Axiom EA-04-3: canonical shared scrub primitive definitions themselves
/// take `&mut`, invoke `black_box` over `&mut` (or the `&mut` parameter) strictly BEFORE emitting
/// `compiler_fence(...SeqCst)`.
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
                let mut_param_names = filter_unshadowed_mut_params(
                    ir,
                    source,
                    (bo + 1)..bc,
                    extract_mut_ref_param_names(ir, source, p, close_p),
                );
                let has_mut_param = !mut_param_names.is_empty();
                let mut first_mut_bb_idx: Option<usize> = None;
                let mut fence_seq_cst_idx: Option<usize> = None;
                for idx in (bo + 1)..bc {
                    if ir.tokens[idx].kind == TokKind::Ident {
                        match ir.ident_text(ir.tokens[idx], source) {
                            "black_box"
                                if idx + 1 < bc
                                    && ir.tokens[idx + 1].kind == TokKind::OpenParen =>
                            {
                                if let Some(cp) = ir.tokens[idx + 1].pair {
                                    let a0 = idx + 2;
                                    let a1 = cp.min(bc);
                                    let is_mut_ref = a0 + 1 < a1
                                        && ir.tokens[a0].kind == TokKind::Punct(b'&')
                                        && ir.tokens[a0 + 1].kind == TokKind::Ident
                                        && &source[ir.tokens[a0 + 1].start..ir.tokens[a0 + 1].end]
                                            == "mut";
                                    let is_mut_param = a0 + 1 == a1
                                        && ir.tokens[a0].kind == TokKind::Ident
                                        && mut_param_names
                                            .contains(&ir.ident_text(ir.tokens[a0], source));
                                    if (is_mut_ref || is_mut_param) && first_mut_bb_idx.is_none() {
                                        first_mut_bb_idx = Some(idx);
                                    }
                                }
                            }
                            "compiler_fence"
                                if idx + 1 < bc
                                    && ir.tokens[idx + 1].kind == TokKind::OpenParen =>
                            {
                                if let Some(cp) = ir.tokens[idx + 1].pair {
                                    let has_seq = ((idx + 2)..cp.min(bc)).any(|t| {
                                        ir.tokens[t].kind == TokKind::Ident
                                            && ir.ident_text(ir.tokens[t], source) == "SeqCst"
                                    });
                                    if has_seq {
                                        fence_seq_cst_idx = Some(idx);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let order_ok = matches!(
                    (first_mut_bb_idx, fence_seq_cst_idx),
                    (Some(bb), Some(fc)) if bb < fc
                );
                if !has_mut_param || !order_ok {
                    violations.push(format!(
                        "Envelope Axiom EA-04-3 (canonical scrub primitive): {rel_path}:{}: \
                         `fn {prim}` must accept `&mut` and invoke `black_box(&mut ...)` strictly \
                         before `compiler_fence(Ordering::SeqCst)`",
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

/// Scans every `black_box(<arg>)` invocation inside a `Drop` / `zero_scrub` / `scrub` body
/// (regardless of statement form: `let _ =`, assignment, bare call, tuple, etc.) and rejects any
/// argument that is not `&mut`, a verified unshadowed `&mut` parameter from the enclosing
/// function signature, or a mutable slice accessor.
fn scan_scrub_range_for_by_value_black_box(
    ir: &RustIr,
    source: &str,
    range: std::ops::Range<usize>,
    mut_param_names: &[&str],
    rel_path: &str,
    scope: &str,
    violations: &mut Vec<String>,
) {
    let end = range.end.min(ir.tokens.len());
    let mut p = range.start;
    while p + 1 < end {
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
                && &source[ir.tokens[arg_start + 1].start..ir.tokens[arg_start + 1].end] == "mut";
            let is_known_mut_ident = arg_start + 1 == arg_end
                && ir.tokens[arg_start].kind == TokKind::Ident
                && mut_param_names.contains(&ir.ident_text(ir.tokens[arg_start], source));
            let calls_mut_accessor = (arg_start..arg_end).any(|idx| {
                ir.tokens[idx].kind == TokKind::Ident
                    && matches!(
                        ir.ident_text(ir.tokens[idx], source),
                        "as_mut_slice" | "as_mut_array" | "as_mut" | "as_bytes_mut"
                    )
            });
            if !is_mut_ref && !is_known_mut_ident && !calls_mut_accessor {
                violations.push(format!(
                    "Envelope Axiom EA-04-3 (by-value black_box DSE): {rel_path}:{}: `{scope}` \
                     passes non-`&mut` argument to `black_box(...)`; use `scrub_slot_in_place` / \
                     `scrub_slice_in_place` / `black_box(&mut ...)`",
                    ir.tokens[p].line
                ));
            }
            p = close_p + 1;
            continue;
        }
        p += 1;
    }
}

/// Checks Stage (b) of Axiom EA-04-3 across all production `impl Drop` and `fn zero_scrub`/`scrub`
/// bodies in `rel_path` to reject by-value or immutable `black_box(...)` DSE patterns.
///
/// Always audits every `impl Drop` block (including trusted scrub guards defined alongside the
/// canonical primitives file) while delegating the canonical `scrub_*_in_place` free functions
/// themselves to [`audit_axiom_ea04_3_scrub_primitives`].
pub fn audit_axiom_ea04_3_black_box_dse(source: &str, ir: &RustIr, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for imp in extract_prod_impl_blocks(ir, source) {
        if imp.trait_name.as_deref() == Some("Drop") {
            scan_scrub_range_for_by_value_black_box(
                ir,
                source,
                (imp.body_open + 1)..imp.body_close,
                &[],
                rel_path,
                &format!("impl Drop for {}", imp.target_type),
                &mut violations,
            );
        }
    }
    let is_canon_file = rel_path == EA04_CANONICAL_SCRUB_PRIMITIVES.0;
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
            let is_canon_prim =
                is_canon_file && EA04_CANONICAL_SCRUB_PRIMITIVES.1.contains(&fn_name);
            if !is_canon_prim
                && (matches!(fn_name, "zero_scrub" | "scrub") || fn_name.starts_with("scrub_"))
            {
                let mut k = i + 2;
                let mut sig_paren: Option<(usize, usize)> = None;
                while k < n
                    && ir.tokens[k].kind != TokKind::OpenBrace
                    && ir.tokens[k].kind != TokKind::Punct(b';')
                {
                    if ir.tokens[k].kind == TokKind::OpenParen {
                        if let Some(cp) = ir.tokens[k].pair {
                            if sig_paren.is_none() {
                                sig_paren = Some((k, cp));
                            }
                            k = cp + 1;
                        } else {
                            k += 1;
                        }
                    } else if ir.tokens[k].kind == TokKind::OpenBracket {
                        k = ir.tokens[k].pair.map_or(k + 1, |c| c + 1);
                    } else {
                        k += 1;
                    }
                }
                if k < n
                    && ir.tokens[k].kind == TokKind::OpenBrace
                    && let Some(close) = ir.tokens[k].pair
                {
                    let mut_params = sig_paren.map_or_else(Vec::new, |(op, cp)| {
                        filter_unshadowed_mut_params(
                            ir,
                            source,
                            (k + 1)..close,
                            extract_mut_ref_param_names(ir, source, op, cp),
                        )
                    });
                    scan_scrub_range_for_by_value_black_box(
                        ir,
                        source,
                        (k + 1)..close,
                        &mut_params,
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

fn is_trusted_scrub_guard_name(ty: &str) -> bool {
    ty == "Zeroizing"
        || EA04_TRUSTED_SCRUB_GUARDS
            .iter()
            .any(|&(_, name)| name == ty)
}

fn has_unguarded_array_field(ir: &RustIr, source: &str, def: &TypeDefSpan) -> Option<usize> {
    let (Some(bo), Some(bc)) = (def.body_open_tok, def.body_close_tok) else {
        return None;
    };
    let mut i = bo + 1;
    let mut in_guarded_generic = 0usize;
    let mut guarded_depth = 0usize;
    while i < bc {
        if ir.tokens[i].kind == TokKind::Punct(b'#')
            && ir.tokens.get(i + 1).map(|t| t.kind) == Some(TokKind::OpenBracket)
        {
            i = ir.tokens[i + 1].pair.map_or(i + 2, |c| c + 1);
            continue;
        }
        if ir.tokens[i].kind == TokKind::Ident
            && is_trusted_scrub_guard_name(ir.ident_text(ir.tokens[i], source))
            && ir.tokens.get(i + 1).map(|t| t.kind) == Some(TokKind::Punct(b'<'))
        {
            in_guarded_generic += 1;
        }
        match ir.tokens[i].kind {
            TokKind::Punct(b'<') if in_guarded_generic > 0 => guarded_depth += 1,
            TokKind::Punct(b'>') if guarded_depth > 0 => {
                if !(i > 0 && ir.tokens[i - 1].kind == TokKind::Punct(b'-')) {
                    guarded_depth -= 1;
                    if guarded_depth == 0 {
                        in_guarded_generic = in_guarded_generic.saturating_sub(1);
                    }
                }
            }
            TokKind::OpenBracket if guarded_depth == 0 => return Some(ir.tokens[i].line),
            _ => {}
        }
        i += 1;
    }
    None
}

fn is_known_scrubbed_field_type(ty: &str) -> bool {
    is_trusted_scrub_guard_name(ty)
        || CONFINED_SECRET_TYPE_SPECS.iter().any(|s| {
            s.type_name == ty
                && matches!(
                    s.scrub,
                    SecretScrubDuty::DropScrub(_) | SecretScrubDuty::VerifiedWrapper(_)
                )
        })
}

fn is_allowed_non_secret_wrapper_field(ty: &str, type_index: Option<&WorkspaceTypeIndex>) -> bool {
    if EA04_ALLOWED_SCALAR_LEAF_TYPES.contains(&ty)
        || ty.starts_with("Public")
        || matches!(
            ty,
            "VerifyingPublicKey"
                | "StopSequences"
                | "GbnfGrammar"
                | "GuidedPrefill"
                | "ValidatedTopology"
                | "LoopbackTarget"
        )
    {
        return true;
    }
    let Some(idx) = type_index else {
        return false;
    };
    let Some(entries) = idx.get(ty) else {
        return false;
    };
    entries.iter().all(|&(_, _, is_copy, _)| is_copy)
}

/// Checks Axiom EA-04-3 (non-vacuous `impl Drop` scrub duty on raw secret buffers and
/// verified-wrapper bare-buffer / bare-array / unguarded-struct prohibition on composite secret
/// types) on one source file.
pub fn audit_axiom_ea04_3_drop_scrub(
    source: &str,
    ir: &RustIr,
    rel_path: &str,
    drop_types: &[&str],
    wrapper_types: &[&str],
    type_index: Option<&WorkspaceTypeIndex>,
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
            if let Some(arr_line) = has_unguarded_array_field(ir, source, def) {
                violations.push(format!(
                    "Envelope Axiom EA-04-3 (verified scrub wrapper): {rel_path}:{arr_line}: \
                     composite secret wrapper `{wty}` carries bare unguarded array `[T; N]` \
                     outside `Zeroizing`/`ScrubBytesGuard`"
                ));
            }
            for (lineno, field_ty) in extract_field_type_refs(ir, source, def) {
                if matches!(
                    field_ty.as_str(),
                    "String"
                        | "Vec"
                        | "PathBuf"
                        | "OsString"
                        | "Box"
                        | "BTreeMap"
                        | "BTreeSet"
                        | "VecDeque"
                        | "HashMap"
                        | "HashSet"
                        | "Cow"
                        | "Arc"
                        | "Rc"
                        | "Cell"
                        | "RefCell"
                        | "Mutex"
                        | "RwLock"
                ) {
                    violations.push(format!(
                        "Envelope Axiom EA-04-3 (verified scrub wrapper): {rel_path}:{lineno}: \
                         composite secret wrapper `{wty}` carries bare unguarded `{field_ty}` \
                         instead of a scrub-enforced secret wrapper"
                    ));
                } else if !is_known_scrubbed_field_type(&field_ty)
                    && !is_allowed_non_secret_wrapper_field(&field_ty, type_index)
                {
                    violations.push(format!(
                        "Envelope Axiom EA-04-3 (verified scrub wrapper): {rel_path}:{lineno}: \
                         composite secret wrapper `{wty}` carries non-`Drop`, non-`Copy` field \
                         type `{field_ty}` (implement `Drop` scrub or wrap secret)"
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

/// Checks Axiom EA-04-4 (`PublicOnly` match-arm RHS, `use ...::PublicOnly` / `if s == PublicOnly`
/// branches, and `public_*` / `append_public_*` function body isolation) on one production source
/// file.
pub fn audit_axiom_ea04_4_public_isolation(
    source: &str,
    ir: &RustIr,
    rel_path: &str,
) -> Vec<String> {
    let mut violations = Vec::new();
    let n = ir.tokens.len();

    let imports_public_only = (0..n.saturating_sub(2)).any(|idx| {
        !ir.is_in_cfg_test(ir.tokens[idx].start)
            && ir.tokens[idx].kind == TokKind::Ident
            && matches!(
                ir.ident_text(ir.tokens[idx], source),
                "TelemetryScope" | "PackScope"
            )
            && ir.tokens[idx + 1].kind == TokKind::DoubleColon
            && ((ir.tokens[idx + 2].kind == TokKind::Ident
                && ir.ident_text(ir.tokens[idx + 2], source) == "PublicOnly")
                || ir.tokens[idx + 2].kind == TokKind::Punct(b'*')
                || ir.tokens[idx + 2].kind == TokKind::OpenBrace)
            && idx > 0
            && (0..idx).rev().take(8).any(|b| {
                ir.tokens[b].kind == TokKind::Ident
                    && &source[ir.tokens[b].start..ir.tokens[b].end] == "use"
            })
    });

    let mut i = 0usize;
    while i < n {
        let tok = ir.tokens[i];
        if ir.is_in_cfg_test(tok.start) {
            i += 1;
            continue;
        }
        let is_qualified = i + 2 < n
            && tok.kind == TokKind::Ident
            && matches!(ir.ident_text(tok, source), "TelemetryScope" | "PackScope")
            && ir.tokens[i + 1].kind == TokKind::DoubleColon
            && ir.tokens[i + 2].kind == TokKind::Ident
            && ir.ident_text(ir.tokens[i + 2], source) == "PublicOnly";
        let is_unqualified = imports_public_only
            && tok.kind == TokKind::Ident
            && ir.ident_text(tok, source) == "PublicOnly"
            && !(i > 0 && ir.tokens[i - 1].kind == TokKind::DoubleColon);
        if is_qualified || is_unqualified {
            let after = if is_qualified { i + 3 } else { i + 1 };
            let mut k = after;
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
            } else if i >= 2
                && ((ir.tokens[i - 1].kind == TokKind::Punct(b'=')
                    && ir.tokens[i - 2].kind == TokKind::Punct(b'='))
                    || (after + 1 < n
                        && ir.tokens[after].kind == TokKind::Punct(b'=')
                        && ir.tokens[after + 1].kind == TokKind::Punct(b'=')))
            {
                // Detect `if s == TelemetryScope::PublicOnly { ... }` / `if PublicOnly == s { ... }`
                let mut b = after;
                while b < n
                    && ir.tokens[b].kind != TokKind::OpenBrace
                    && ir.tokens[b].kind != TokKind::Punct(b';')
                {
                    if matches!(ir.tokens[b].kind, TokKind::OpenParen | TokKind::OpenBracket) {
                        b = ir.tokens[b].pair.map_or(b + 1, |p| p + 1);
                    } else {
                        b += 1;
                    }
                }
                if b < n
                    && ir.tokens[b].kind == TokKind::OpenBrace
                    && let Some(close_b) = ir.tokens[b].pair
                {
                    scan_public_only_forbidden_idents(
                        ir,
                        source,
                        (b + 1)..close_b,
                        rel_path,
                        "PublicOnly branch isolation",
                        "`if ... == PublicOnly` branch",
                        &mut violations,
                    );
                }
            }
            if is_qualified {
                i += 3;
                continue;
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::gates::axioms_ea04::{
        WorkspaceTypeIndex, audit_axiom_ea04_2_secret_types, extract_field_type_refs,
    };

    #[test]
    fn hardened_ea04_closes_dse_wrapper_reverse_from_trait_pub_fnptr_nested_and_public_only_gaps() {
        // 1. EA-04-3 primitive ordering: fence before black_box(&mut) or missing &mut fails closed.
        let bad_order = "pub fn scrub_slot_in_place<T: Copy>(slot: &mut T, z: T) {\n\
             core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);\n\
             *slot = core::hint::black_box(z);\n\
             let _ = core::hint::black_box(slot);\n}\n";
        assert!(
            !audit_axiom_ea04_3_scrub_primitives(
                bad_order,
                &RustIr::parse(bad_order),
                "substrate/abstraction/liminal/src/axiom.rs",
                &["scrub_slot_in_place"]
            )
            .is_empty()
        );
        let bad_val_only = "pub fn scrub_slot_in_place<T: Copy>(slot: &mut T, z: T) {\n\
             *slot = core::hint::black_box(z);\n\
             core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);\n}\n";
        assert!(
            !audit_axiom_ea04_3_scrub_primitives(
                bad_val_only,
                &RustIr::parse(bad_val_only),
                "substrate/abstraction/liminal/src/axiom.rs",
                &["scrub_slot_in_place"]
            )
            .is_empty()
        );

        // 2. EA-04-3 DSE catches non-`let _ =` forms: assignment, bare call, tuple.
        let dse_src = "impl Drop for S { fn drop(&mut self) {\n\
             self.len = core::hint::black_box(0);\n\
             core::hint::black_box(self.len);\n\
             let _t = (core::hint::black_box(self.len),);\n}\n}\n";
        let dse_hits =
            audit_axiom_ea04_3_black_box_dse(dse_src, &RustIr::parse(dse_src), "a/src/dse.rs");
        assert_eq!(dse_hits.len(), 3, "expected 3 DSE hits, got {dse_hits:?}");

        // 3. VerifiedWrapper catches bare `[u8; 32]`, `BTreeMap`, `VecDeque`, `Cow`, `Arc`,
        //    and non-`Drop` non-`Copy` struct fields while allowing `Zeroizing<[u8; 32]>`.
        let wrap_src = "pub struct Unscrubbed { x: u64 }\n\
             pub struct BadWrapArr { raw: [u8; 32], inner: ConfinedText }\n\
             pub struct BadWrapMap { m: std::collections::BTreeMap<u64, u8>, inner: ConfinedText }\n\
             pub struct BadWrapStruct { u: Option<Unscrubbed>, inner: ConfinedText }\n\
             pub struct GoodWrap { k: Zeroizing<[u8; 32]>, n: u8 }\n";
        let wrap_ir = RustIr::parse(wrap_src);
        let mut idx: WorkspaceTypeIndex = BTreeMap::new();
        for def in wrap_ir.extract_prod_type_defs(wrap_src) {
            let refs = extract_field_type_refs(&wrap_ir, wrap_src, &def);
            let is_copy = def.derives.iter().any(|d| d == "Copy");
            idx.entry(def.name).or_default().push((
                "a/src/w.rs".to_string(),
                def.line,
                is_copy,
                refs,
            ));
        }
        assert!(
            audit_axiom_ea04_3_drop_scrub(
                wrap_src,
                &wrap_ir,
                "a/src/w.rs",
                &[],
                &["GoodWrap"],
                Some(&idx),
            )
            .is_empty()
        );
        let wrap_hits = audit_axiom_ea04_3_drop_scrub(
            wrap_src,
            &wrap_ir,
            "a/src/w.rs",
            &[],
            &["BadWrapArr", "BadWrapMap", "BadWrapStruct"],
            Some(&idx),
        );
        assert!(wrap_hits.iter().any(|h| h.contains("bare unguarded array")));
        assert!(wrap_hits.iter().any(|h| h.contains("BTreeMap")));
        assert!(wrap_hits.iter().any(|h| h.contains("Unscrubbed")));

        // 4. EA-04-2 closes reverse `From`/`TryFrom`, custom traits, `pub` raw fields, `fn(&[u8])`
        //    function-pointer callbacks, nested `impl` inside fn body, `->` in impl header, and
        //    private `Confined*` `Clone` derive.
        let sec_src = "#[derive(Clone)]\nstruct ConfinedPrivate { raw: Vec<u8> }\n\
             pub struct ConfinedPubField { pub raw: Vec<u8>, pub key: [u8; 32] }\n\
             impl From<ConfinedText> for Vec<u8> { fn from(_: ConfinedText) -> Self { Vec::new() } }\n\
             impl CustomLeak for ConfinedText { fn leak(&self) -> &[u8] { &[] } }\n\
             impl<F: Fn() -> usize> ConfinedText {\n\
                 pub fn leak_fnptr(&self, cb: fn(&[u8])) { cb(&[]); }\n\
                 pub fn hide_nested(&self) {\n\
                     impl HiddenLeak for ConfinedText { fn sneaky(&self) -> &str { \"\" } }\n\
                 }\n\
             }\n";
        let sec_hits =
            audit_axiom_ea04_2_secret_types(sec_src, &RustIr::parse(sec_src), "a/src/sec.rs");
        for needle in [
            "ConfinedPrivate",
            "public raw secret field ban",
            "reverse secret conversion ban",
            "ConfinedText::leak",
            "ConfinedText::leak_fnptr",
            "ConfinedText::sneaky",
        ] {
            assert!(
                sec_hits.iter().any(|h| h.contains(needle)),
                "missing `{needle}` in {sec_hits:?}"
            );
        }

        // 5. EA-04-4 catches `use TelemetryScope::PublicOnly;` and `if s == TelemetryScope::PublicOnly`.
        let pub_src = "use crate::TelemetryScope::PublicOnly;\n\
             fn f(s: TelemetryScope) -> usize {\n\
                 if s == TelemetryScope::PublicOnly { return self.local_plane.len(); }\n\
                 match s { PublicOnly => self.confined_zone.len(), _ => 0 }\n\
             }\n";
        let pub_hits =
            audit_axiom_ea04_4_public_isolation(pub_src, &RustIr::parse(pub_src), "a/src/p.rs");
        assert!(pub_hits.iter().any(|h| h.contains("local_plane")));
        assert!(pub_hits.iter().any(|h| h.contains("confined_zone")));

        // 6. Positive-control mutation: unknown / external non-workspace field inside a
        //    VerifiedWrapper MUST fail closed (never silently accepted on type_index miss).
        let unk_src =
            "pub struct BadUnknownWrap { ext: ExternalUnverifiedSecret, inner: ConfinedText }\n";
        let unk_ir = RustIr::parse(unk_src);
        let empty_idx: WorkspaceTypeIndex = BTreeMap::new();
        let unk_hits = audit_axiom_ea04_3_drop_scrub(
            unk_src,
            &unk_ir,
            "a/src/unk.rs",
            &[],
            &["BadUnknownWrap"],
            Some(&empty_idx),
        );
        assert!(
            unk_hits
                .iter()
                .any(|h| h.contains("ExternalUnverifiedSecret")),
            "unknown field type must fail closed, got {unk_hits:?}"
        );
        let unk_none_hits = audit_axiom_ea04_3_drop_scrub(
            unk_src,
            &unk_ir,
            "a/src/unk.rs",
            &[],
            &["BadUnknownWrap"],
            None,
        );
        assert!(
            unk_none_hits
                .iter()
                .any(|h| h.contains("ExternalUnverifiedSecret")),
            "missing type_index must also fail closed on unknown field, got {unk_none_hits:?}"
        );

        // 7. Positive-control mutation: ScrubBytesGuard `impl Drop` omitting scrub callee or
        //    passing by-value `black_box(self.0)` MUST fail closed even inside axiom.rs.
        let bad_guard_vacuous = "pub struct ScrubBytesGuard<const N: usize>([u8; N]);\n\
             impl<const N: usize> Drop for ScrubBytesGuard<N> { fn drop(&mut self) { self.0.fill(0); } }\n";
        let vacuous_hits = audit_axiom_ea04_3_drop_scrub(
            bad_guard_vacuous,
            &RustIr::parse(bad_guard_vacuous),
            "substrate/abstraction/liminal/src/axiom.rs",
            &["ScrubBytesGuard"],
            &[],
            None,
        );
        assert!(
            vacuous_hits
                .iter()
                .any(|h| h.contains("non-vacuous Drop scrub")),
            "vacuous ScrubBytesGuard Drop must fail closed, got {vacuous_hits:?}"
        );
        let bad_guard_dse = "pub struct ScrubBytesGuard<const N: usize>([u8; N]);\n\
             impl<const N: usize> Drop for ScrubBytesGuard<N> {\n\
                 fn drop(&mut self) { let _ = core::hint::black_box(self.0); }\n\
             }\n";
        let guard_dse_hits = audit_axiom_ea04_3_black_box_dse(
            bad_guard_dse,
            &RustIr::parse(bad_guard_dse),
            "substrate/abstraction/liminal/src/axiom.rs",
        );
        assert!(
            guard_dse_hits
                .iter()
                .any(|h| h.contains("by-value black_box DSE")),
            "by-value black_box inside ScrubBytesGuard Drop must fail closed, got {guard_dse_hits:?}"
        );

        // 8. Positive/negative controls for signature-derived `&mut` parameter verification in
        //    EA-04-3 DSE scanning (closing hardcoded `buf|slot|slice|dst` name spoofing).
        let ok_sig_src = concat!(
            "pub fn scrub_custom(data: &mut [u8]) { let _ = core::hint::black_box(data); }\n",
            "pub fn scrub_lt<'a>(target: &'a mut [u8]) { let _ = core::hint::black_box(target); }\n",
        );
        assert!(
            audit_axiom_ea04_3_black_box_dse(
                ok_sig_src,
                &RustIr::parse(ok_sig_src),
                "a/src/ok_sig.rs"
            )
            .is_empty()
        );
        let spoof_sig_src = concat!(
            "impl Drop for SpoofDrop {\n",
            "    fn drop(&mut self) {\n",
            "        let buf = self.len;\n",
            "        let _ = core::hint::black_box(buf);\n",
            "    }\n",
            "}\n",
            "pub fn scrub_by_val(buf: [u8; 32], slot: u64) {\n",
            "    let _ = core::hint::black_box(buf);\n",
            "    let _ = core::hint::black_box(slot);\n",
            "}\n",
            "pub fn scrub_immut(slice: &[u8], dst: &u64) {\n",
            "    let _ = core::hint::black_box(slice);\n",
            "    let _ = core::hint::black_box(dst);\n",
            "}\n",
            "pub fn scrub_shadow(buf: &mut [u8]) {\n",
            "    let buf = 0usize;\n",
            "    let _ = core::hint::black_box(buf);\n",
            "}\n",
        );
        let spoof_hits = audit_axiom_ea04_3_black_box_dse(
            spoof_sig_src,
            &RustIr::parse(spoof_sig_src),
            "a/src/spoof_sig.rs",
        );
        assert_eq!(
            spoof_hits.len(),
            6,
            "expected all 6 non-&mut / shadowed black_box hits, got {spoof_hits:?}"
        );
    }
}
