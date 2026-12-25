// name: xtask/src/gates/axiom_guards.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Mechanical static axiom guards over [`crate::scanner::RustIr`] tokens for `platform/` and
//! `apps/` production source code:
//! 1. **Positive-Only `Component::Prefix` Guard**: forbids wildcard prefix discard
//!    (`Component::Prefix(_)` / `Component::Prefix(..)`) and explicit naming of non-disk prefix
//!    variants (`Prefix::UNC`, `Prefix::VerbatimUNC`, `Prefix::DeviceNS`, `Prefix::Verbatim`,
//!    `Prefix::VerbatimNS`); callers must admit strictly `Prefix::Disk` / `Prefix::VerbatimDisk`
//!    and fail closed on `_ => Err(...)`.
//! 2. **Affine Permit / Witness Borrow Ban**: forbids borrowing (`&`, `&mut`, `&'a`, including
//!    inside generics such as `Option<&EgressPermit>`) of move-only capability permits and human
//!    witnesses in `platform/` and `apps/` production source code.

use std::path::Path;

use crate::envelope::{WORKSPACE_CRATES, WorkspaceTier};
use crate::scanner::rust_ir::Token;
use crate::scanner::{RepoTree, RustIr, TokKind};

const BANNED_NON_DISK_PREFIX_VARIANTS: &[&str] =
    &["UNC", "VerbatimUNC", "DeviceNS", "Verbatim", "VerbatimNS"];

const AFFINE_PERMIT_AND_WITNESS_TYPES: &[&str] = &[
    "EgressPermit",
    "LoopbackConfinedPermit",
    "LoopbackInferencePermit",
    "LoopbackErasePermit",
    "VerifiedLaunchPermit",
    "HumanExportWitness",
    "HumanPersistentReleaseWitness",
];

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
/// `Component::Prefix` violations:
/// - `Component::Prefix(_)` or `Component::Prefix(..)` wildcard acceptance,
/// - Any explicit `Prefix::UNC` / `VerbatimUNC` / `DeviceNS` / `Verbatim` / `VerbatimNS`.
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

        // 1. Detect `Component::Prefix(_)` or `Component::Prefix(..)` wildcard patterns.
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

        // 2. Detect explicit naming of non-disk `Prefix::<Variant>` variants.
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
        if toks[i].kind != TokKind::Punct(b'&') {
            continue;
        }
        // Skip logical `&&` and compound `&=`.
        if i > 0 && toks[i - 1].kind == TokKind::Punct(b'&') {
            continue;
        }
        if i + 1 < n
            && matches!(
                toks[i + 1].kind,
                TokKind::Punct(b'&') | TokKind::Punct(b'=')
            )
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

/// Runs Positive-Only `Component::Prefix` and Affine Permit/Witness Borrow static axiom gates
/// across all `platform/` and `apps/` production `src/` files.
pub fn check_platform_and_app_axiom_guards(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    for spec in WORKSPACE_CRATES {
        if !matches!(spec.tier, WorkspaceTier::Platform | WorkspaceTier::App) {
            continue;
        }
        let src_prefix = format!("{}/src", spec.dir);
        for rel in tree.rs_files_under(&src_prefix) {
            let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
                continue;
            };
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
    violations
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scanner::ParsedRustFile;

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
        let ok_hits = scan_positive_only_component_prefix(
            &parsed.source,
            &parsed.ir,
            "platform/fs/src/demo.rs",
        );
        assert!(
            ok_hits.is_empty(),
            "unexpected false positives: {ok_hits:?}"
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
                "pub fn infer<'a>(p: &'a liminika_codec::LoopbackInferencePermit) {}",
                "LoopbackInferencePermit",
            ),
            (
                "pub fn erase(p: Option<&LoopbackErasePermit>) {}",
                "LoopbackErasePermit",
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
            "pub fn split(p: LoopbackConfinedPermit) -> (LoopbackInferencePermit, LoopbackErasePermit) {\n",
            "    p.split_for_turn()\n",
            "}\n",
            "pub fn check(a: bool, b: bool) -> bool { a && b }\n",
            "#[cfg(test)]\n",
            "mod tests {\n",
            "    fn test_only(_p: &EgressPermit) {}\n",
            "}\n",
        );
        let parsed = ParsedRustFile::from_source(clean.to_string());
        let ok_hits = scan_affine_permit_or_witness_borrow(
            &parsed.source,
            &parsed.ir,
            "platform/net/src/demo.rs",
        );
        assert!(
            ok_hits.is_empty(),
            "unexpected false positives: {ok_hits:?}"
        );
    }
}
