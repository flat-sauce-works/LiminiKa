// name: xtask/src/scanner/const_extract.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure [`RustIr`] token-based structural constant extractors (`0` workspace dependencies,
//! `0` regex, `0` fragile line-slicing).
//!
//! Used jointly by `crate::gates` and `crate::render` to bind generated maps, `abi_manifest.json`,
//! and Layer 2 exception prose directly to live Rust source definitions (including `#[cfg(windows)]`
//! items, which `RustIr` preserves while stripping only `#[cfg(test)]`).

use std::collections::BTreeMap;

use super::rust_ir::{RustIr, TokKind, Token};

fn prod_tokens_no_attrs(ir: &RustIr) -> Vec<Token> {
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

fn find_matching_delim_in_slice(toks: &[Token], open_idx: usize) -> Option<usize> {
    let open_kind = toks.get(open_idx)?.kind;
    let close_kind = match open_kind {
        TokKind::OpenBrace => TokKind::CloseBrace,
        TokKind::OpenParen => TokKind::CloseParen,
        TokKind::OpenBracket => TokKind::CloseBracket,
        _ => return None,
    };
    let mut depth = 0usize;
    for (idx, t) in toks.iter().enumerate().skip(open_idx) {
        if t.kind == open_kind {
            depth += 1;
        } else if t.kind == close_kind {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

fn parse_rust_u64_lit(raw: &str) -> Result<u64, String> {
    let stripped = raw.replace('_', "");
    let digits = stripped
        .trim_end_matches("usize")
        .trim_end_matches("u128")
        .trim_end_matches("u64")
        .trim_end_matches("u32")
        .trim_end_matches("u16")
        .trim_end_matches("u8");
    if digits.is_empty() {
        return Err(format!("empty integer literal `{raw}`"));
    }
    if let Some(hex) = digits
        .strip_prefix("0x")
        .or_else(|| digits.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).map_err(|_| format!("invalid hex literal `{raw}`"))
    } else if let Some(bin) = digits
        .strip_prefix("0b")
        .or_else(|| digits.strip_prefix("0B"))
    {
        u64::from_str_radix(bin, 2).map_err(|_| format!("invalid binary literal `{raw}`"))
    } else {
        digits
            .parse::<u64>()
            .map_err(|_| format!("invalid decimal literal `{raw}`"))
    }
}

/// Extracts ordered variant names of production `enum <enum_name> { ... }` via [`RustIr`]
/// token traversal (works for both private and `pub` enums, ignores comments/strings/attrs).
pub fn extract_rust_enum_variants(
    source: &str,
    ir: &RustIr,
    enum_name: &str,
) -> Result<Vec<String>, String> {
    let toks = prod_tokens_no_attrs(ir);
    let n = toks.len();
    let mut i = 0usize;
    while i + 2 < n {
        if toks[i].kind == TokKind::Ident
            && ir.ident_text(toks[i], source) == "enum"
            && toks[i + 1].kind == TokKind::Ident
            && ir.ident_text(toks[i + 1], source) == enum_name
        {
            let mut j = i + 2;
            while j < n && !matches!(toks[j].kind, TokKind::OpenBrace | TokKind::Punct(b';')) {
                j += 1;
            }
            if j >= n || toks[j].kind != TokKind::OpenBrace {
                return Err(format!("`enum {enum_name}` missing `{{ ... }}` body"));
            }
            let close = find_matching_delim_in_slice(&toks, j)
                .ok_or_else(|| format!("`enum {enum_name}` has unbalanced braces"))?;
            let mut variants = Vec::new();
            let mut k = j + 1;
            let mut expect_variant = true;
            while k < close {
                match toks[k].kind {
                    TokKind::OpenBrace | TokKind::OpenParen | TokKind::OpenBracket => {
                        k = find_matching_delim_in_slice(&toks, k).unwrap_or(close) + 1;
                        expect_variant = false;
                        continue;
                    }
                    TokKind::Punct(b',') => expect_variant = true,
                    TokKind::Punct(b'=') => expect_variant = false,
                    TokKind::Ident if expect_variant => {
                        variants.push(ir.ident_text(toks[k], source).to_string());
                        expect_variant = false;
                    }
                    _ => {}
                }
                k += 1;
            }
            if variants.is_empty() {
                return Err(format!("`enum {enum_name}` declared zero variants"));
            }
            return Ok(variants);
        }
        i += 1;
    }
    Err(format!("missing production `enum {enum_name}` definition"))
}

/// Extracts the exact variant count of production `enum <enum_name> { ... }` via [`RustIr`].
pub fn extract_rust_enum_variant_count(
    source: &str,
    ir: &RustIr,
    enum_name: &str,
) -> Result<usize, String> {
    extract_rust_enum_variants(source, ir, enum_name).map(|v| v.len())
}

/// Extracts a production `const <const_name>: [<ty>; <N>] = [v0, v1, ...];` integer array via
/// [`RustIr`] tokens (preserving platform-gated `#[cfg(windows)]` / `#[cfg(unix)]` production
/// items while excluding `#[cfg(test)]`).
pub fn extract_rust_const_u64_array(
    source: &str,
    ir: &RustIr,
    const_name: &str,
) -> Result<Vec<u64>, String> {
    let toks = prod_tokens_no_attrs(ir);
    let n = toks.len();
    for i in 0..n.saturating_sub(3) {
        if toks[i].kind != TokKind::Ident
            || ir.ident_text(toks[i], source) != "const"
            || toks[i + 1].kind != TokKind::Ident
            || ir.ident_text(toks[i + 1], source) != const_name
            || toks[i + 2].kind != TokKind::Punct(b':')
        {
            continue;
        }
        // Locate `=` at top level before `;`.
        let mut j = i + 3;
        while j < n && toks[j].kind != TokKind::Punct(b'=') && toks[j].kind != TokKind::Punct(b';')
        {
            if matches!(
                toks[j].kind,
                TokKind::OpenBracket | TokKind::OpenParen | TokKind::OpenBrace
            ) {
                j = find_matching_delim_in_slice(&toks, j).unwrap_or(n);
            }
            j += 1;
        }
        if j >= n || toks[j].kind != TokKind::Punct(b'=') {
            return Err(format!("`const {const_name}` missing `=` initializer"));
        }
        let arr_open = j + 1;
        if toks.get(arr_open).map(|t| t.kind) != Some(TokKind::OpenBracket) {
            return Err(format!("`const {const_name}` initializer is not `[...]`"));
        }
        let arr_close = find_matching_delim_in_slice(&toks, arr_open)
            .ok_or_else(|| format!("`const {const_name}` has unbalanced `[...]`"))?;
        let mut vals = Vec::new();
        let mut k = arr_open + 1;
        while k < arr_close {
            match toks[k].kind {
                TokKind::Number => {
                    let raw = &source[toks[k].start..toks[k].end];
                    vals.push(parse_rust_u64_lit(raw)?);
                }
                TokKind::Punct(b',') => {}
                other => {
                    return Err(format!(
                        "`const {const_name}` contains non-literal token `{other:?}`"
                    ));
                }
            }
            k += 1;
        }
        if vals.is_empty() {
            return Err(format!("`const {const_name}` array is empty"));
        }
        return Ok(vals);
    }
    Err(format!("missing production `const {const_name}` array"))
}

/// Extracted `const MIN_PREFIX_SIZE: usize = <expr>;` expression from `trait PrefixPod` or an
/// `impl PrefixPod for <Type>` block in `substrate/interpretation/ffi/src/types.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixMinSizeExpr {
    /// Inherited or explicitly equal to `size_of::<Self>()`.
    SizeOfSelf,
    /// Explicit integer byte literal (e.g., `const MIN_PREFIX_SIZE: usize = 64;`).
    Explicit(u32),
}

fn parse_min_prefix_size_const_in_block(
    source: &str,
    ir: &RustIr,
    toks: &[Token],
    open_brace: usize,
    close_brace: usize,
) -> Result<Option<PrefixMinSizeExpr>, String> {
    let mut i = open_brace + 1;
    while i < close_brace {
        if matches!(toks[i].kind, TokKind::OpenBrace) {
            i = find_matching_delim_in_slice(toks, i).unwrap_or(close_brace) + 1;
            continue;
        }
        if toks[i].kind == TokKind::Ident
            && ir.ident_text(toks[i], source) == "const"
            && i + 2 < close_brace
            && toks[i + 1].kind == TokKind::Ident
            && ir.ident_text(toks[i + 1], source) == "MIN_PREFIX_SIZE"
            && toks[i + 2].kind == TokKind::Punct(b':')
        {
            let mut j = i + 3;
            while j < close_brace
                && toks[j].kind != TokKind::Punct(b'=')
                && toks[j].kind != TokKind::Punct(b';')
            {
                j += 1;
            }
            if j >= close_brace || toks[j].kind != TokKind::Punct(b'=') {
                return Err("`const MIN_PREFIX_SIZE` missing `=` initializer".to_string());
            }
            let rhs_start = j + 1;
            let mut rhs_end = rhs_start;
            while rhs_end < close_brace && toks[rhs_end].kind != TokKind::Punct(b';') {
                rhs_end += 1;
            }
            let rhs = &toks[rhs_start..rhs_end];
            if rhs.len() == 1 && rhs[0].kind == TokKind::Number {
                let raw = &source[rhs[0].start..rhs[0].end];
                let val = parse_rust_u64_lit(raw)?;
                let val_u32 = u32::try_from(val)
                    .map_err(|_| format!("`MIN_PREFIX_SIZE` value `{val}` overflows u32"))?;
                return Ok(Some(PrefixMinSizeExpr::Explicit(val_u32)));
            }
            let compact: String = rhs.iter().map(|t| &source[t.start..t.end]).collect();
            if compact == "size_of::<Self>()" || compact == "core::mem::size_of::<Self>()" {
                return Ok(Some(PrefixMinSizeExpr::SizeOfSelf));
            }
            return Err(format!(
                "unsupported `MIN_PREFIX_SIZE` initializer `{compact}`"
            ));
        }
        i += 1;
    }
    Ok(None)
}

/// Extracts `trait PrefixPod`'s default `MIN_PREFIX_SIZE` and every `impl PrefixPod for <Type>`
/// block's effective `MIN_PREFIX_SIZE` from `substrate/interpretation/ffi/src/types.rs`.
pub fn extract_prefix_pod_min_sizes(
    source: &str,
    ir: &RustIr,
) -> Result<BTreeMap<String, PrefixMinSizeExpr>, String> {
    let toks = prod_tokens_no_attrs(ir);
    let n = toks.len();

    let mut trait_default: Option<PrefixMinSizeExpr> = None;
    let mut impls: Vec<(String, Option<PrefixMinSizeExpr>)> = Vec::new();

    let mut i = 0usize;
    while i + 2 < n {
        if toks[i].kind == TokKind::Ident
            && ir.ident_text(toks[i], source) == "trait"
            && toks[i + 1].kind == TokKind::Ident
            && ir.ident_text(toks[i + 1], source) == "PrefixPod"
        {
            let mut j = i + 2;
            while j < n && toks[j].kind != TokKind::OpenBrace {
                j += 1;
            }
            if j < n {
                let close = find_matching_delim_in_slice(&toks, j)
                    .ok_or("unbalanced `trait PrefixPod` braces")?;
                trait_default = parse_min_prefix_size_const_in_block(source, ir, &toks, j, close)?;
                i = close + 1;
                continue;
            }
        }
        if toks[i].kind == TokKind::Ident
            && ir.ident_text(toks[i], source) == "impl"
            && i + 4 < n
            && toks[i + 1].kind == TokKind::Ident
            && ir.ident_text(toks[i + 1], source) == "PrefixPod"
            && toks[i + 2].kind == TokKind::Ident
            && ir.ident_text(toks[i + 2], source) == "for"
            && toks[i + 3].kind == TokKind::Ident
        {
            let ty_name = ir.ident_text(toks[i + 3], source).to_string();
            let mut j = i + 4;
            while j < n && toks[j].kind != TokKind::OpenBrace {
                j += 1;
            }
            if j < n {
                let close = find_matching_delim_in_slice(&toks, j)
                    .ok_or_else(|| format!("unbalanced `impl PrefixPod for {ty_name}` braces"))?;
                let ov = parse_min_prefix_size_const_in_block(source, ir, &toks, j, close)?;
                impls.push((ty_name, ov));
                i = close + 1;
                continue;
            }
        }
        i += 1;
    }

    let default_expr = trait_default
        .ok_or("missing default `const MIN_PREFIX_SIZE` inside `trait PrefixPod`".to_string())?;
    let mut out = BTreeMap::new();
    for (ty_name, ov) in impls {
        out.insert(ty_name, ov.unwrap_or(default_expr));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scanner::ParsedRustFile;

    #[test]
    fn rust_ir_const_extractors_preserve_cfg_windows_and_catch_drift() {
        let enum_src = concat!(
            "enum SlotProbe {\n",
            "    Absent,\n",
            "    Valid(Box<LoadedSlot>),\n",
            "    Corrupt(SlotSealError),\n",
            "    KeyUnwrapFailed,\n",
            "    Acl(AclEnforceError),\n",
            "    TransientIo(std::io::ErrorKind),\n",
            "}\n",
        );
        let parsed = ParsedRustFile::from_source(enum_src.to_string());
        assert_eq!(
            extract_rust_enum_variant_count(&parsed.source, &parsed.ir, "SlotProbe"),
            Ok(6)
        );
        assert!(
            extract_rust_enum_variant_count(&parsed.source, &parsed.ir, "MissingEnum").is_err()
        );

        let backoff_src = concat!(
            "#[cfg(windows)]\n",
            "fn retry_windows_sharing_io() {\n",
            "    const BACKOFF_MS: [u64; 5] = [10, 20, 40, 80, 150];\n",
            "    let _ = BACKOFF_MS;\n",
            "}\n",
            "#[cfg(test)]\n",
            "mod tests {\n",
            "    const BACKOFF_MS: [u64; 1] = [999];\n",
            "}\n",
        );
        let bp = ParsedRustFile::from_source(backoff_src.to_string());
        assert_eq!(
            extract_rust_const_u64_array(&bp.source, &bp.ir, "BACKOFF_MS"),
            Ok(vec![10, 20, 40, 80, 150])
        );

        let pod_src = concat!(
            "pub(crate) trait PrefixPod: Copy {\n",
            "    const MIN_PREFIX_SIZE: usize = size_of::<Self>();\n",
            "}\n",
            "impl PrefixPod for LmnkAbiInfo { fn decode_le_bytes(_b: &[u8]) -> Self { todo!() } }\n",
            "impl PrefixPod for LmnkShadowSelectParams {\n",
            "    const MIN_PREFIX_SIZE: usize = 64;\n",
            "    fn decode_le_bytes(_b: &[u8]) -> Self { todo!() }\n",
            "}\n",
        );
        let pp = ParsedRustFile::from_source(pod_src.to_string());
        let map = extract_prefix_pod_min_sizes(&pp.source, &pp.ir).expect("extract pods");
        assert_eq!(map.get("LmnkAbiInfo"), Some(&PrefixMinSizeExpr::SizeOfSelf));
        assert_eq!(
            map.get("LmnkShadowSelectParams"),
            Some(&PrefixMinSizeExpr::Explicit(64))
        );
    }
}
