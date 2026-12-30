// name: xtask/src/gates/axioms_ea04.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Axiom EA-04 (Transitive Security Type Closure & `Confined*` Enforcement) flat sibling gate.
//!
//! Enforces five mechanical invariants across all System `src/` files using the shared `RustIr`:
//! - **EA-04-1**: Transitive `struct`+`enum` payload closure for security error enums/structs.
//! - **EA-04-2**: Forbidden derives, unconditional `Copy` prohibition on `Confined*` and secret
//!   types, Move-only `Clone` ban, coercion ban, and raw-return / closure-escape bans extended to
//!   both `Confined*` types (zero exceptions outside `ALLOWED_DECLASSIFY_DEFINITIONS`) and
//!   registered move-only secret types (minimal audited non-`Confined*` accessor ledger).
//! - **EA-04-3**: Canonical scrub primitive self-verification (`&mut` + `black_box` + `SeqCst`
//!   fence), non-vacuous `impl Drop` scrub duty, verified wrapper bare-buffer ban, and by-value /
//!   immutable `black_box(...)` DSE rejection inside `Drop` / `zero_scrub` / `scrub` bodies.
//! - **EA-04-4**: `PublicOnly` match-arm and `public_*` / `append_public_*` function isolation.
//! - **Registry & Uniqueness**: Auto-discovery of every `pub struct/enum Confined*` requiring
//!   `CONFINED_SECRET_TYPE_SPECS` registration and rejecting duplicate `Confined*` public type
//!   names across crates.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;

use crate::envelope::{
    ALLOWED_DECLASSIFY_DEFINITIONS, BoundaryRole, CONFINED_FORBIDDEN_DERIVES,
    CONFINED_SECRET_TYPE_SPECS, EA04_ALLOW_STR_ERROR_STRUCTS, EA04_ALLOWED_SCALAR_LEAF_TYPES,
    EA04_AUDITED_NON_CONFINED_ACCESSORS, EA04_CANONICAL_SCRUB_PRIMITIVES,
    EA04_FORBIDDEN_ERROR_PAYLOAD_TYPES, EA04_MONITORED_ERROR_STRUCTS,
    EA04_PUBLIC_ISOLATION_SRC_PREFIXES, EA04_TRUSTED_SCRUB_GUARDS, MONITORED_ERROR_ENUMS,
    SecretScrubDuty, WORKSPACE_CRATES,
};
use crate::gates::axioms_ea04_scrub::{
    audit_axiom_ea04_3_black_box_dse, audit_axiom_ea04_3_drop_scrub,
    audit_axiom_ea04_3_scrub_primitives, audit_axiom_ea04_4_public_isolation,
    extract_prod_type_aliases,
};
use crate::scanner::rust_ir::TypeDefSpan;
use crate::scanner::{RepoTree, RustIr, TokKind};

const TYPE_POSITION_SKIP_KEYWORDS: &[&str] = &[
    "pub", "crate", "super", "self", "mut", "const", "dyn", "impl", "fn", "for", "where", "unsafe",
];

/// Field type reference `(line_number, bare_type_ident)` extracted from a struct/enum definition.
pub type TypeFieldRef = (usize, String);

/// Indexed production type definition `(rel_path, def_line, is_copy, field_type_refs)`.
pub type IndexedTypeDef = (String, usize, bool, Vec<TypeFieldRef>);

/// Workspace-wide production type index keyed by bare type name.
pub type WorkspaceTypeIndex = BTreeMap<String, Vec<IndexedTypeDef>>;

fn skip_ir_outer_attr(ir: &RustIr, pos: usize) -> Option<usize> {
    (ir.tokens[pos].kind == TokKind::Punct(b'#')
        && ir.tokens.get(pos + 1).map(|t| t.kind) == Some(TokKind::OpenBracket))
    .then(|| ir.tokens[pos + 1].pair.map(|c| c + 1))
    .flatten()
}

fn is_arrow_gt(ir: &RustIr, pos: usize) -> bool {
    pos > 0
        && ir.tokens[pos].kind == TokKind::Punct(b'>')
        && ir.tokens[pos - 1].kind == TokKind::Punct(b'-')
}

pub(crate) fn collect_type_idents_in_range(
    ir: &RustIr,
    source: &str,
    mut pos: usize,
    end: usize,
    out: &mut Vec<(usize, String)>,
) {
    while pos < end {
        if let Some(next) = skip_ir_outer_attr(ir, pos) {
            pos = next;
            continue;
        }
        let tok = ir.tokens[pos];
        if tok.kind == TokKind::OpenBracket
            && let Some(close_br) = tok.pair
        {
            let inner_end = close_br.min(end);
            let mut scan = pos + 1;
            let mut elem_end = inner_end;
            while scan < inner_end {
                match ir.tokens[scan].kind {
                    TokKind::OpenParen | TokKind::OpenBracket | TokKind::OpenBrace => {
                        scan = ir.tokens[scan].pair.map_or(scan + 1, |p| p + 1);
                    }
                    TokKind::Punct(b';') => {
                        elem_end = scan;
                        break;
                    }
                    _ => scan += 1,
                }
            }
            collect_type_idents_in_range(ir, source, pos + 1, elem_end, out);
            pos = inner_end + 1;
            continue;
        }
        if tok.kind == TokKind::Punct(b'\'')
            && pos + 1 < end
            && ir.tokens[pos + 1].kind == TokKind::Ident
        {
            pos += 2;
            continue;
        }
        if tok.kind == TokKind::Ident {
            let text = ir.ident_text(tok, source);
            if text == "pub"
                && pos + 1 < end
                && ir.tokens[pos + 1].kind == TokKind::OpenParen
                && let Some(close) = ir.tokens[pos + 1].pair
            {
                pos = close + 1;
                continue;
            }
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
        if let Some(next) = skip_ir_outer_attr(ir, i) {
            i = next;
            continue;
        }
        if !in_type {
            if ir.tokens[i].kind == TokKind::Punct(b':') {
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
                    if !is_arrow_gt(ir, i) {
                        angle = angle.saturating_sub(1);
                    }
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
pub(crate) fn extract_field_type_refs(
    ir: &RustIr,
    source: &str,
    def: &TypeDefSpan,
) -> Vec<(usize, String)> {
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
    let mut i = bo + 1;
    while i < bc {
        if let Some(next) = skip_ir_outer_attr(ir, i) {
            i = next;
            continue;
        }
        if ir.tokens[i].kind == TokKind::Ident {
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

pub(crate) struct ProdImplBlock {
    pub(crate) line: usize,
    pub(crate) trait_name: Option<String>,
    pub(crate) trait_type_idents: Vec<String>,
    pub(crate) target_type: String,
    pub(crate) body_open: usize,
    pub(crate) body_close: usize,
}

pub(crate) fn extract_prod_impl_blocks(ir: &RustIr, source: &str) -> Vec<ProdImplBlock> {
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
            if k < n && ir.tokens[k].kind == TokKind::Punct(b'<') {
                let mut angle = 0usize;
                while k < n {
                    match ir.tokens[k].kind {
                        TokKind::Punct(b'<') => angle += 1,
                        TokKind::Punct(b'>') if !is_arrow_gt(ir, k) => {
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
            let header_start = k;
            let mut for_idx = None;
            let mut where_idx = None;
            let mut body_open = None;
            let mut angle = 0usize;
            while k < n {
                match ir.tokens[k].kind {
                    TokKind::Punct(b'<') => angle += 1,
                    TokKind::Punct(b'>') if !is_arrow_gt(ir, k) => {
                        angle = angle.saturating_sub(1);
                    }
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
                        TokKind::Punct(b'>') if !is_arrow_gt(ir, p) => {
                            ang = ang.saturating_sub(1);
                        }
                        TokKind::Ident if ang == 0 => {
                            best = Some(ir.ident_text(ir.tokens[p], source).to_string());
                        }
                        _ => {}
                    }
                    p += 1;
                }
                best
            };
            let (trait_name, trait_type_idents, target_type) = if let Some(fi) = for_idx {
                let mut t_refs = Vec::new();
                collect_type_idents_in_range(ir, source, header_start, fi, &mut t_refs);
                (
                    last_head_ident(header_start, fi),
                    t_refs.into_iter().map(|(_, t)| t).collect(),
                    last_head_ident(fi + 1, header_end),
                )
            } else {
                (None, Vec::new(), last_head_ident(header_start, header_end))
            };
            if let Some(target_type) = target_type {
                out.push(ProdImplBlock {
                    line,
                    trait_name,
                    trait_type_idents,
                    target_type,
                    body_open: bo,
                    body_close: bc,
                });
            }
            // Advance inside `bo + 1` (never `bc + 1`) so nested `impl` blocks inside method
            // bodies are also discovered and audited.
            i = bo + 1;
            continue;
        }
        i += 1;
    }
    out
}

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
        let matching: Vec<_> = entries
            .iter()
            .filter(|(f, _, _, _)| f == root_file)
            .collect();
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
        for (f, _, _, refs) in matching {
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
                if visited.insert(ty_ref.clone()) {
                    if let Some(next_entries) = type_index.get(&ty_ref) {
                        let next_chain = format!("{chain} -> {ty_ref}");
                        for (nf, _, _, nrefs) in next_entries {
                            queue.push_back((
                                ty_ref.clone(),
                                nf.clone(),
                                next_chain.clone(),
                                nrefs.clone(),
                            ));
                        }
                    } else {
                        violations.push(format!(
                            "Envelope Axiom EA-04-1 (transitive error closure): \
                             {cur_file}:{lineno}: security error `{root_name}` references \
                             unindexed type or alias `{ty_ref}` via `{chain} -> {ty_ref}`"
                        ));
                    }
                }
            }
        }
    }
    violations
}

/// Checks Axiom EA-04 `Confined*` public type auto-discovery registration and cross-crate
/// duplicate public `Confined*` name prohibition.
pub fn audit_axiom_ea04_confined_registry(
    confined_pub_defs: &[(String, usize, String)],
) -> Vec<String> {
    let mut violations = Vec::new();
    let mut seen_by_name: BTreeMap<&str, Vec<(&str, usize)>> = BTreeMap::new();
    for (rel, line, name) in confined_pub_defs {
        seen_by_name
            .entry(name.as_str())
            .or_default()
            .push((rel.as_str(), *line));
        let registered = CONFINED_SECRET_TYPE_SPECS.iter().any(|s| {
            s.type_name == name
                && match s.scrub {
                    SecretScrubDuty::DropScrub(f) | SecretScrubDuty::VerifiedWrapper(f) => {
                        f == rel.as_str()
                    }
                    SecretScrubDuty::None => true,
                }
        });
        if !registered {
            violations.push(format!(
                "Envelope Axiom EA-04 (Confined* auto-discovery): {rel}:{line}: public type \
                 `{name}` must be registered in CONFINED_SECRET_TYPE_SPECS"
            ));
        }
    }
    for (name, locs) in seen_by_name {
        if locs.len() > 1 {
            let formatted: Vec<String> = locs.iter().map(|(f, l)| format!("{f}:{l}")).collect();
            violations.push(format!(
                "Envelope Axiom EA-04 (duplicate Confined* public type): `{name}` is defined \
                 multiple times ({}); use distinct direction/role-qualified names",
                formatted.join(", ")
            ));
        }
    }
    violations
}

fn is_move_only_secret(name: &str) -> bool {
    name.starts_with("Confined")
        || CONFINED_SECRET_TYPE_SPECS
            .iter()
            .any(|s| s.move_only && s.type_name == name)
}

fn is_copy_banned_secret(name: &str) -> bool {
    name.starts_with("Confined")
        || CONFINED_SECRET_TYPE_SPECS
            .iter()
            .any(|s| (s.forbid_derives || s.move_only) && s.type_name == name)
}

fn is_sealed_secret_target(name: &str) -> bool {
    name.starts_with("Confined")
        || CONFINED_SECRET_TYPE_SPECS
            .iter()
            .any(|s| s.forbid_derives && s.move_only && s.type_name == name)
}

/// Checks Axiom EA-04-2 (forbidden derives, unconditional `Copy` ban, Move-only `Clone` ban on
/// all `Confined*` and registered move-only secret types, public raw-buffer field ban, forward &
/// reverse `From`/`TryFrom` coercion ban, and raw-return / callback-escape bans across inherent
/// AND trait `impl` blocks) on one production source file.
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
        if is_copy_banned_secret(&def.name) && def.derives.iter().any(|t| t == "Copy") {
            violations.push(format!(
                "Envelope Axiom EA-04-2 (secret type Copy ban): {rel_path}:{}: \
                 `#[derive(Copy)]` is forbidden on secret/confined type `{}`",
                def.line, def.name
            ));
        }
        if is_move_only_secret(&def.name) && def.derives.iter().any(|t| t == "Clone") {
            violations.push(format!(
                "Envelope Axiom EA-04-2 (Move-only secret type): {rel_path}:{}: \
                 `#[derive(Clone)]` is forbidden on Move-only secret type `{}`",
                def.line, def.name
            ));
        }
        if !def.is_enum && is_sealed_secret_target(&def.name) {
            crate::gates::axioms_ea04_scrub::audit_sealed_pub_raw_fields(
                ir,
                source,
                rel_path,
                &def,
                &mut violations,
            );
        }
    }

    for imp in extract_prod_impl_blocks(ir, source) {
        if imp.trait_name.as_deref() == Some("Copy") && is_copy_banned_secret(&imp.target_type) {
            violations.push(format!(
                "Envelope Axiom EA-04-2 (secret type Copy ban): {rel_path}:{}: manual `impl \
                 Copy for {}` is forbidden",
                imp.line, imp.target_type
            ));
        }
        if imp.trait_name.as_deref() == Some("Clone") && is_move_only_secret(&imp.target_type) {
            violations.push(format!(
                "Envelope Axiom EA-04-2 (Move-only secret type): {rel_path}:{}: manual `impl \
                 Clone for {}` is forbidden",
                imp.line, imp.target_type
            ));
        }
        if matches!(imp.trait_name.as_deref(), Some("From" | "TryFrom"))
            && !is_sealed_secret_target(&imp.target_type)
            && let Some(src_secret) = imp
                .trait_type_idents
                .iter()
                .find(|t| is_sealed_secret_target(t))
        {
            violations.push(format!(
                "Envelope Axiom EA-04-2 (reverse secret conversion ban): {rel_path}:{}: \
                 `impl {}<{src_secret}> for {}` escapes sealed secret boundary",
                imp.line,
                imp.trait_name.as_deref().unwrap_or(""),
                imp.target_type
            ));
        }
        if is_sealed_secret_target(&imp.target_type)
            && matches!(
                imp.trait_name.as_deref(),
                Some(
                    "Deref"
                        | "DerefMut"
                        | "AsRef"
                        | "AsMut"
                        | "Into"
                        | "Borrow"
                        | "BorrowMut"
                        | "TryInto"
                        | "ToOwned"
                )
            )
        {
            violations.push(format!(
                "Envelope Axiom EA-04-2 (secret coercion ban): {rel_path}:{}: `impl {} for {}` \
                 is forbidden",
                imp.line,
                imp.trait_name.as_deref().unwrap_or(""),
                imp.target_type
            ));
        }
        if is_sealed_secret_target(&imp.target_type) {
            audit_sealed_impl_methods(source, ir, rel_path, &imp, &mut violations);
        }
    }
    violations
}

fn audit_sealed_impl_methods(
    source: &str,
    ir: &RustIr,
    rel_path: &str,
    imp: &ProdImplBlock,
    violations: &mut Vec<String>,
) {
    let is_confined_name = imp.target_type.starts_with("Confined");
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
            let is_unrestricted_pub_fn = {
                let mut q = k;
                while q > imp.body_open + 1
                    && ir.tokens[q - 1].kind == TokKind::Ident
                    && matches!(
                        &source[ir.tokens[q - 1].start..ir.tokens[q - 1].end],
                        "const" | "async" | "unsafe"
                    )
                {
                    q -= 1;
                }
                q > imp.body_open + 1
                    && ir.tokens[q - 1].kind == TokKind::Ident
                    && &source[ir.tokens[q - 1].start..ir.tokens[q - 1].end] == "pub"
            };
            let mut p = k + 2;
            while p < imp.body_close && ir.tokens[p].kind != TokKind::OpenParen {
                p += 1;
            }
            if p < imp.body_close
                && let Some(close_p) = ir.tokens[p].pair
            {
                let allowed = ALLOWED_DECLASSIFY_DEFINITIONS
                    .iter()
                    .any(|&(f, m)| f == rel_path && m == fn_name)
                    || (!is_confined_name
                        && EA04_AUDITED_NON_CONFINED_ACCESSORS
                            .iter()
                            .any(|&(f, t, m)| {
                                f == rel_path && t == imp.target_type && m == fn_name
                            }));
                let has_byte_slice_or_array_in = |start: usize, end: usize| {
                    (start..end.saturating_sub(2)).any(|idx| {
                        ir.tokens[idx].kind == TokKind::OpenBracket
                            && ir.tokens[idx + 1].kind == TokKind::Ident
                            && ir.ident_text(ir.tokens[idx + 1], source) == "u8"
                            && matches!(
                                ir.tokens[idx + 2].kind,
                                TokKind::CloseBracket | TokKind::Punct(b';')
                            )
                    })
                };
                let mut fn_body_open = close_p + 1;
                let mut where_pos = None;
                while fn_body_open < imp.body_close
                    && ir.tokens[fn_body_open].kind != TokKind::OpenBrace
                    && ir.tokens[fn_body_open].kind != TokKind::Punct(b';')
                {
                    if where_pos.is_none()
                        && ir.tokens[fn_body_open].kind == TokKind::Ident
                        && &source[ir.tokens[fn_body_open].start..ir.tokens[fn_body_open].end]
                            == "where"
                    {
                        where_pos = Some(fn_body_open);
                    }
                    if matches!(
                        ir.tokens[fn_body_open].kind,
                        TokKind::OpenParen | TokKind::OpenBracket
                    ) {
                        fn_body_open = ir.tokens[fn_body_open]
                            .pair
                            .map_or(fn_body_open + 1, |c| c + 1);
                    } else {
                        fn_body_open += 1;
                    }
                }
                let ret_end = where_pos.unwrap_or(fn_body_open);
                let is_externally_callable = is_unrestricted_pub_fn || imp.trait_name.is_some();
                if is_externally_callable && !allowed {
                    let mut sig_idents = Vec::new();
                    collect_type_idents_in_range(ir, source, k + 2, close_p, &mut sig_idents);
                    if let Some(wp) = where_pos {
                        collect_type_idents_in_range(
                            ir,
                            source,
                            wp + 1,
                            fn_body_open,
                            &mut sig_idents,
                        );
                    }
                    let has_fn_ptr_param = (k + 2..close_p.saturating_sub(1)).any(|idx| {
                        ir.tokens[idx].kind == TokKind::Ident
                            && &source[ir.tokens[idx].start..ir.tokens[idx].end] == "fn"
                            && ir.tokens[idx + 1].kind == TokKind::OpenParen
                    });
                    let has_fn_trait = has_fn_ptr_param
                        || sig_idents
                            .iter()
                            .any(|(_, t)| matches!(t.as_str(), "Fn" | "FnOnce" | "FnMut"));
                    let has_raw_param_slice = has_byte_slice_or_array_in(k + 2, close_p)
                        || where_pos
                            .is_some_and(|wp| has_byte_slice_or_array_in(wp + 1, fn_body_open));
                    let has_raw_param_ident = sig_idents.iter().any(|(_, t)| {
                        matches!(
                            t.as_str(),
                            "str"
                                | "String"
                                | "Vec"
                                | "OsStr"
                                | "OsString"
                                | "Path"
                                | "PathBuf"
                                | "CStr"
                                | "CString"
                        )
                    });
                    if has_fn_trait && (has_raw_param_slice || has_raw_param_ident) {
                        violations.push(format!(
                            "Envelope Axiom EA-04-2 (secret closure-escape ban): \
                             {rel_path}:{fn_line}: `pub fn {}::{fn_name}` exposes raw \
                             secret bytes via callback outside allowlisted boundary",
                            imp.target_type
                        ));
                    }
                }
                let mut ret_start = close_p + 1;
                let mut has_arrow = false;
                while ret_start + 1 < ret_end {
                    if ir.tokens[ret_start].kind == TokKind::Punct(b'-')
                        && ir.tokens[ret_start + 1].kind == TokKind::Punct(b'>')
                    {
                        has_arrow = true;
                        ret_start += 2;
                        break;
                    }
                    ret_start += 1;
                }
                if has_arrow && !allowed {
                    let mut ret_idents = Vec::new();
                    collect_type_idents_in_range(ir, source, ret_start, ret_end, &mut ret_idents);
                    let has_byte_slice_or_array = has_byte_slice_or_array_in(ret_start, ret_end);
                    let bad_ret = ret_idents.iter().find(|(_, t)| {
                        matches!(
                            t.as_str(),
                            "str"
                                | "String"
                                | "Vec"
                                | "Cow"
                                | "OsStr"
                                | "OsString"
                                | "Path"
                                | "PathBuf"
                                | "CStr"
                                | "CString"
                        )
                    });
                    if bad_ret.is_some() || has_byte_slice_or_array {
                        let what = bad_ret.map(|(_, t)| t.as_str()).unwrap_or("[u8]");
                        violations.push(format!(
                            "Envelope Axiom EA-04-2 (secret raw-return ban): \
                             {rel_path}:{fn_line}: `{}::{fn_name}` returns raw `{what}` \
                             outside allowlisted boundary",
                            imp.target_type
                        ));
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

type WorkspaceIndexBundle = (
    WorkspaceTypeIndex,
    Vec<(String, String)>,
    Vec<(String, usize, String)>,
);

fn build_workspace_type_index(repo_root: &Path, tree: &RepoTree) -> WorkspaceIndexBundle {
    let mut index: WorkspaceTypeIndex = BTreeMap::new();
    let mut auto_error_structs: Vec<(String, String)> = Vec::new();
    let mut confined_pub_defs: Vec<(String, usize, String)> = Vec::new();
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
                    if !def.is_enum
                        && def.is_unrestricted_pub
                        && (def.name.ends_with("Error")
                            || def.name.ends_with("Reject")
                            || def.name.ends_with("Failure"))
                        && !EA04_ALLOW_STR_ERROR_STRUCTS
                            .iter()
                            .any(|&(f, n)| f == rel && n == def.name)
                    {
                        auto_error_structs.push((rel.to_string(), def.name.clone()));
                    }
                    if def.name.starts_with("Confined") {
                        confined_pub_defs.push((rel.to_string(), def.line, def.name.clone()));
                    }
                    let is_copy = def.derives.iter().any(|d| d == "Copy");
                    index.entry(def.name.clone()).or_default().push((
                        rel.to_string(),
                        def.line,
                        is_copy,
                        refs,
                    ));
                }
                for (alias_name, alias_line, alias_refs) in
                    extract_prod_type_aliases(&parsed.ir, &parsed.source)
                {
                    index.entry(alias_name).or_default().push((
                        rel.to_string(),
                        alias_line,
                        false,
                        alias_refs,
                    ));
                }
            }
        }
    }
    (index, auto_error_structs, confined_pub_defs)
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

pub(crate) fn prod_impl_has_direct_fn(
    ir: &RustIr,
    source: &str,
    imp: &ProdImplBlock,
    fn_name: &str,
) -> bool {
    let mut k = imp.body_open + 1;
    let limit = imp.body_close.saturating_sub(1);
    while k < limit {
        match ir.tokens[k].kind {
            TokKind::OpenBrace => {
                k = ir.tokens[k].pair.map_or(k + 1, |p| p + 1);
                continue;
            }
            TokKind::Ident
                if ir.ident_text(ir.tokens[k], source) == "fn"
                    && ir.tokens[k + 1].kind == TokKind::Ident
                    && ir.ident_text(ir.tokens[k + 1], source) == fn_name =>
            {
                return true;
            }
            _ => {}
        }
        k += 1;
    }
    false
}

/// Runs all Axiom EA-04 sub-gates across the workspace (or one crate when `filter_src_prefix` is
/// `Some`).
pub(crate) fn run_ea04_for_scope(
    repo_root: &Path,
    tree: &RepoTree,
    filter_src_prefix: Option<&str>,
    violations: &mut Vec<String>,
) {
    let (type_index, auto_structs, confined_pub_defs) = build_workspace_type_index(repo_root, tree);
    let mut owned_roots: Vec<(String, String)> = collect_ea04_error_roots(filter_src_prefix)
        .into_iter()
        .map(|(f, n)| (f.to_string(), n.to_string()))
        .collect();
    for (f, n) in auto_structs {
        if filter_src_prefix.is_none_or(|p| f.starts_with(p))
            && !owned_roots.iter().any(|(ef, en)| ef == &f && en == &n)
        {
            owned_roots.push((f, n));
        }
    }
    if !owned_roots.is_empty() {
        let root_refs: Vec<(&str, &str)> = owned_roots
            .iter()
            .map(|(f, n)| (f.as_str(), n.as_str()))
            .collect();
        violations.extend(audit_axiom_ea04_1_error_closure(&type_index, &root_refs));
    }

    let scoped_confined: Vec<(String, usize, String)> = confined_pub_defs
        .into_iter()
        .filter(|(f, _, _)| filter_src_prefix.is_none_or(|p| f.starts_with(p)))
        .collect();
    violations.extend(audit_axiom_ea04_confined_registry(&scoped_confined));

    let (prim_rel, prim_names) = EA04_CANONICAL_SCRUB_PRIMITIVES;
    if filter_src_prefix.is_none_or(|p| prim_rel.starts_with(p)) {
        match tree.parsed_rust(repo_root, prim_rel) {
            Ok(parsed) => {
                violations.extend(audit_axiom_ea04_3_scrub_primitives(
                    &parsed.source,
                    &parsed.ir,
                    prim_rel,
                    prim_names,
                ));
            }
            Err(e) => violations.push(format!("Envelope Axiom EA-04-3: {e}")),
        }
    }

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
                violations.extend(audit_axiom_ea04_3_black_box_dse(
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

    if filter_src_prefix.is_none() {
        for &(acc_rel, acc_ty, acc_fn) in EA04_AUDITED_NON_CONFINED_ACCESSORS {
            let found = tree.parsed_rust(repo_root, acc_rel).ok().is_some_and(|p| {
                extract_prod_impl_blocks(&p.ir, &p.source)
                    .iter()
                    .any(|imp| {
                        imp.target_type == acc_ty
                            && prod_impl_has_direct_fn(&p.ir, &p.source, imp, acc_fn)
                    })
            });
            if !found {
                violations.push(format!(
                    "Envelope Axiom EA-04-2 (ghost non-confined accessor): \
                     EA04_AUDITED_NON_CONFINED_ACCESSORS entry ({acc_rel}, {acc_ty}::{acc_fn}) \
                     no longer exists in production code; remove stale exemption"
                ));
            }
        }
    }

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
    for &(guard_file, guard_ty) in EA04_TRUSTED_SCRUB_GUARDS {
        if filter_src_prefix.is_none_or(|p| guard_file.starts_with(p)) {
            by_file.entry(guard_file).or_default().0.push(guard_ty);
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
                    Some(&type_index),
                ));
            }
            Err(e) => violations.push(format!("Envelope Axiom EA-04-3: {e}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adversarial_positive_and_negative_controls_for_axiom_ea04() {
        // EA-04-1: Transitive 3-hop error closure catches indirect `String` & `char` payloads,
        // resolves workspace `type` aliases transitively, and fails closed on unindexed types.
        let build_idx = |rel: &str, src: &str| {
            let ir = RustIr::parse(src);
            let mut idx: WorkspaceTypeIndex = BTreeMap::new();
            for def in ir.extract_prod_type_defs(src) {
                let refs = extract_field_type_refs(&ir, src, &def);
                let is_copy = def.derives.iter().any(|d| d == "Copy");
                idx.entry(def.name)
                    .or_default()
                    .push((rel.to_string(), def.line, is_copy, refs));
            }
            for (alias_name, alias_line, alias_refs) in extract_prod_type_aliases(&ir, src) {
                idx.entry(alias_name).or_default().push((
                    rel.to_string(),
                    alias_line,
                    false,
                    alias_refs,
                ));
            }
            idx
        };
        let good_src = "const MAX_TAG: usize = 16;\n\
             pub struct LeafCode { pub code: u16, pub tag: [u8; MAX_TAG], pub kind: Option<std::io::ErrorKind> }\n\
             pub type LeafAlias = LeafCode;\n\
             pub enum GoodErr { Leaf(LeafAlias), Empty }\n";
        let bad_src = "pub struct HiddenLeak { pub raw: String }\n\
             pub struct MidWrap { pub inner: HiddenLeak }\n\
             pub enum BadErr { Wrapped(MidWrap) }\n\
             pub enum CharLeakErr { BadChar(char) }\n\
             type Sneaky = String;\n\
             pub enum AliasLeakErr { SneakyPayload(Sneaky) }\n\
             pub enum UnknownExtErr { Ext(UnregisteredExternalPayload) }\n";
        let rt_g = "substrate/interpretation/runtime/src/good.rs";
        let rt_b = "substrate/interpretation/runtime/src/bad.rs";
        assert!(
            audit_axiom_ea04_1_error_closure(&build_idx(rt_g, good_src), &[(rt_g, "GoodErr")])
                .is_empty()
        );
        let bad_hits = audit_axiom_ea04_1_error_closure(
            &build_idx(rt_b, bad_src),
            &[
                (rt_b, "BadErr"),
                (rt_b, "CharLeakErr"),
                (rt_b, "AliasLeakErr"),
                (rt_b, "UnknownExtErr"),
            ],
        );
        assert!(
            bad_hits.iter().any(|h| h.contains("HiddenLeak -> String"))
                && bad_hits.iter().any(|h| h.contains("CharLeakErr -> char"))
                && bad_hits
                    .iter()
                    .any(|h| h.contains("AliasLeakErr -> Sneaky -> String"))
                && bad_hits.iter().any(|h| h
                    .contains("UnknownExtErr -> UnregisteredExternalPayload")
                    && h.contains("unindexed")),
            "expected all 4 EA-04-1 fail-closed hits, got: {bad_hits:?}"
        );

        // EA-04-2: Rejects Copy/Clone/Debug/Deref/Borrow/raw-return/closure leaks on both
        // `Confined*` AND registered non-`Confined*` secret types (`SlotKek`, `SigningKeyPair`).
        let clean_sec = "pub struct ConfinedBox { inner: Vec<u8> }\n\
             impl ConfinedBox {\n\
                 pub fn is_empty(&self) -> bool { self.inner.is_empty() }\n\
                 pub(crate) fn with_bytes<R>(&self, f: impl FnOnce(&[u8]) -> R) -> R { f(&self.inner) }\n\
             }\n";
        assert!(
            audit_axiom_ea04_2_secret_types(
                clean_sec,
                &RustIr::parse(clean_sec),
                "adapters/llm/src/x.rs"
            )
            .is_empty()
        );
        let bad_sec = "#[derive(Copy, Clone, Debug)]\npub struct ConfinedText { raw: String }\n\
             impl Copy for ConfinedShadowFrame {}\n\
             impl Clone for OverlayPool { fn clone(&self) -> Self { unimplemented!() } }\n\
             impl std::ops::Deref for ConfinedText {\n\
                 type Target = str; fn deref(&self) -> &str { &self.raw }\n}\n\
             impl std::borrow::Borrow<[u8]> for SlotKek {\n\
                 fn borrow(&self) -> &[u8] { &[] }\n}\n\
             impl SlotKek {\n\
                 pub fn leak_unapproved(&self) -> &[u8] { &[] }\n}\n\
             impl SigningKeyPair {\n\
                 pub fn leak_cb<F>(&self, f: F) where F: FnOnce(&[u8]) { f(&[]) }\n}\n\
             impl ConfinedText {\n\
                 pub fn leak_str(&self) -> &str { &self.raw }\n\
                 pub fn leak_bytes(&self) -> &[u8] { self.raw.as_bytes() }\n\
                 pub fn leak_arr(&self) -> [u8; 32] { [0; 32] }\n\
                 pub fn leak_box(&self) -> Box<[u8]> { Box::new([]) }\n\
                 pub fn leak_cow(&self) -> std::borrow::Cow<'_, str> { std::borrow::Cow::Borrowed(&self.raw) }\n\
                 pub fn leak_cb<R>(&self, f: impl FnOnce(&[u8]) -> R) -> R { f(self.raw.as_bytes()) }\n\
                 pub fn leak_where<F, R>(&self, f: F) -> R where F: FnOnce(&str) -> R { f(&self.raw) }\n}\n";
        let sec_hits = audit_axiom_ea04_2_secret_types(
            bad_sec,
            &RustIr::parse(bad_sec),
            "adapters/llm/src/bad.rs",
        );
        for needle in [
            "derive(Copy)",
            "derive(Debug)",
            "derive(Clone)",
            "impl Copy for ConfinedShadowFrame",
            "impl Clone for OverlayPool",
            "impl Deref for ConfinedText",
            "impl Borrow for SlotKek",
            "SlotKek::leak_unapproved",
            "SigningKeyPair::leak_cb",
            "leak_str",
            "leak_bytes",
            "leak_arr",
            "leak_box",
            "leak_cow",
            "leak_cb",
            "leak_where",
        ] {
            assert!(
                sec_hits.iter().any(|h| h.contains(needle)),
                "missing {needle} in {sec_hits:?}"
            );
        }

        // EA-04 Registry & Uniqueness: catches unregistered `pub struct Confined*` & duplicates.
        let reg_hits = audit_axiom_ea04_confined_registry(&[
            (
                "adapters/llm/src/wire.rs".to_string(),
                10,
                "ConfinedUnregistered".to_string(),
            ),
            (
                "adapters/llm/src/wire.rs".to_string(),
                20,
                "ConfinedOutboundBearerToken".to_string(),
            ),
            (
                "apps/liminika/kit/src/gateway/security.rs".to_string(),
                30,
                "ConfinedOutboundBearerToken".to_string(),
            ),
        ]);
        assert!(
            reg_hits.iter().any(|h| h.contains("ConfinedUnregistered"))
                && reg_hits
                    .iter()
                    .any(|h| h.contains("duplicate Confined* public type")),
            "expected unregistered & duplicate hits, got {reg_hits:?}"
        );

        // EA-04-3: canonical scrub primitive check + by-value black_box DSE ban + Drop duty.
        let good_prim = "pub fn scrub_slot_in_place<T: Copy>(slot: &mut T, z: T) {\n\
             *slot = core::hint::black_box(z);\n\
             let _ = core::hint::black_box(slot);\n\
             core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);\n}\n";
        assert!(
            audit_axiom_ea04_3_scrub_primitives(
                good_prim,
                &RustIr::parse(good_prim),
                "substrate/abstraction/liminal/src/axiom.rs",
                &["scrub_slot_in_place"]
            )
            .is_empty()
        );
        let bad_prim = "pub fn scrub_slot_in_place<T: Copy>(slot: &mut T, z: T) { *slot = z; }\n";
        assert!(
            !audit_axiom_ea04_3_scrub_primitives(
                bad_prim,
                &RustIr::parse(bad_prim),
                "substrate/abstraction/liminal/src/axiom.rs",
                &["scrub_slot_in_place"]
            )
            .is_empty()
        );

        let good_bb = "impl Drop for Foo { fn drop(&mut self) {\n\
             let _ = core::hint::black_box(&mut self.len);\n}\n}\n";
        assert!(
            audit_axiom_ea04_3_black_box_dse(good_bb, &RustIr::parse(good_bb), "a/src/ok.rs")
                .is_empty()
        );
        let bad_bb = "impl Drop for Foo { fn drop(&mut self) {\n\
             let _ = core::hint::black_box(self.len);\n\
             let _ = core::hint::black_box(&self.arr);\n\
             let _ = core::hint::black_box(self.v.as_slice());\n}\n}\n";
        let bb_hits =
            audit_axiom_ea04_3_black_box_dse(bad_bb, &RustIr::parse(bad_bb), "a/src/bad.rs");
        assert_eq!(bb_hits.len(), 3, "expected 3 DSE hits, got {bb_hits:?}");

        let good_drop = "pub struct ConfinedText { raw: String }\n\
             impl Drop for ConfinedText { fn drop(&mut self) { scrub_string_capacity(&mut self.raw); } }\n\
             pub struct ConfinedTurnResult { text: ConfinedText, attempts: u8 }\n";
        assert!(
            audit_axiom_ea04_3_drop_scrub(
                good_drop,
                &RustIr::parse(good_drop),
                "apps/liminika/llama/src/ok.rs",
                &["ConfinedText"],
                &["ConfinedTurnResult"],
                None,
            )
            .is_empty()
        );
        let bad_drop = "pub struct ConfinedText { raw: String }\n\
             impl Drop for ConfinedText { fn drop(&mut self) { self.raw.clear(); } }\n\
             pub struct MissingDrop { raw: Vec<u8> }\n\
             pub struct BadWrapper { leaked: String }\n";
        let drop_hits = audit_axiom_ea04_3_drop_scrub(
            bad_drop,
            &RustIr::parse(bad_drop),
            "apps/liminika/llama/src/bad.rs",
            &["ConfinedText", "MissingDrop"],
            &["BadWrapper"],
            None,
        );
        for needle in [
            "non-vacuous Drop scrub",
            "missing production `impl Drop for MissingDrop`",
            "bare unguarded `String`",
        ] {
            assert!(
                drop_hits.iter().any(|h| h.contains(needle)),
                "missing {needle} in {drop_hits:?}"
            );
        }

        // EA-04-4: Rejects confined identifiers in `PublicOnly` arm and public/append_public fns.
        let good_pub = "fn read(s: TelemetryScope) -> usize {\n\
             match s { TelemetryScope::PublicOnly => self.public_plane.len(),\n\
             TelemetryScope::LocalInclusive => self.local_plane.len() }\n}\n\
             pub fn public_summary(&self) -> usize { self.public_resident.len() }\n\
             pub fn step_public(&mut self) -> usize { self.public_sector_tree.len() }\n";
        assert!(
            audit_axiom_ea04_4_public_isolation(
                good_pub,
                &RustIr::parse(good_pub),
                "substrate/interpretation/runtime/src/ok.rs"
            )
            .is_empty()
        );
        let bad_pub = "fn read_bad(s: TelemetryScope) -> usize {\n\
             match s { TelemetryScope::PublicOnly => self.local_plane.len(),\n\
             TelemetryScope::LocalInclusive => self.local_plane.len() }\n}\n\
             pub fn public_leak(&self) -> usize { self.confined_resident.len() }\n\
             pub fn append_public_leak(&mut self) { let _ = self.confined_zone; }\n\
             pub fn commit_public_leak(&mut self) { let _ = ConfinedShadowTree::new(); }\n";
        let pub_hits = audit_axiom_ea04_4_public_isolation(
            bad_pub,
            &RustIr::parse(bad_pub),
            "substrate/interpretation/runtime/src/bad.rs",
        );
        assert!(
            pub_hits.iter().any(|h| h.contains("local_plane"))
                && pub_hits.iter().any(|h| h.contains("confined_resident"))
                && pub_hits.iter().any(|h| h.contains("confined_zone"))
                && pub_hits.iter().any(|h| h.contains("ConfinedShadowTree"))
        );

        // EA-04-2 ghost accessor check must skip nested `{ ... }` method bodies so inner helper
        // `fn` declarations cannot spoof a top-level `impl` method.
        let nested_src = concat!(
            "pub struct Demo;\n",
            "impl Demo {\n",
            "    pub fn real_method(&self) {\n",
            "        fn spoofed_inner_fn() {}\n",
            "        { fn deeply_nested_fn() {} }\n",
            "        spoofed_inner_fn();\n",
            "    }\n",
            "    pub fn second_method(&self) -> usize { 1 }\n",
            "}\n",
        );
        let nested_ir = RustIr::parse(nested_src);
        let impls = extract_prod_impl_blocks(&nested_ir, nested_src);
        assert_eq!(impls.len(), 1);
        assert!(prod_impl_has_direct_fn(
            &nested_ir,
            nested_src,
            &impls[0],
            "real_method"
        ));
        assert!(prod_impl_has_direct_fn(
            &nested_ir,
            nested_src,
            &impls[0],
            "second_method"
        ));
        assert!(
            !prod_impl_has_direct_fn(&nested_ir, nested_src, &impls[0], "spoofed_inner_fn"),
            "nested helper fn inside method body must not satisfy ghost-accessor check"
        );
        assert!(
            !prod_impl_has_direct_fn(&nested_ir, nested_src, &impls[0], "deeply_nested_fn"),
            "deeply nested fn inside block must not satisfy ghost-accessor check"
        );
    }
}
