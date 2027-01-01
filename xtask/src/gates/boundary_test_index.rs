// name: xtask/src/gates/boundary_test_index.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-pass `RustIr`-driven test-assertion indexer for [`super::boundary_coverage`].
//!
//! Enforces a Positive-Only rule for monitored error-enum variants and C-ABI `LMNK_ERR_*`
//! status macros: an occurrence counts as genuine coverage ONLY when it appears in a positive
//! assertion or pattern-match position (`matches!`, `assert_eq!`, `==`, non-panicking `match`
//! arm, `if let` / `let ... else`, or a multi-column table-driven test whose loop/helper asserts
//! against a live call), rejecting bare error arrays looped for `Display`/`Debug`, manual
//! self-constructions, `From`/`into` of manual errors, or-patterns (`A | B`), negated assertions,
//! panicking match arms, `use` imports, mock `return Err(...)` helpers, and status-string tables.

use std::collections::{BTreeMap, BTreeSet};

use crate::scanner::rust_ir::Token;
use crate::scanner::{RustIr, TokKind};

/// Pre-indexed set of genuinely asserted `(EnumName, VariantName)` pairs and `LMNK_ERR_*` macros.
#[derive(Debug, Default)]
pub(crate) struct TestCoverageIndex {
    variants: BTreeSet<(String, String)>,
    c_errs: BTreeSet<String>,
}

struct ScopeState<'a> {
    toks: &'a [Token],
    src: &'a str,
    manual_vars: BTreeSet<String>,
    c_aliases: BTreeMap<String, String>,
    table_lits: BTreeMap<String, (usize, usize)>,
}

impl TestCoverageIndex {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn index_source(&mut self, src: &str) {
        let ir = RustIr::parse(src);
        let toks = &ir.tokens;
        if toks.is_empty() {
            return;
        }
        let file_c_aliases = collect_c_err_const_aliases(toks, src, 0, toks.len());
        let fn_bodies = collect_fn_bodies(toks, src);
        if fn_bodies.is_empty() {
            self.index_block(toks, src, 0, toks.len(), &file_c_aliases);
        } else {
            for (s, e) in fn_bodies {
                self.index_block(toks, src, s, e, &file_c_aliases);
            }
        }
    }

    pub(crate) fn has_variant(&self, enum_name: &str, variant_name: &str) -> bool {
        self.variants
            .contains(&(enum_name.to_string(), variant_name.to_string()))
    }

    pub(crate) fn has_c_err(&self, macro_name: &str) -> bool {
        self.c_errs.contains(macro_name)
    }

    fn index_block(
        &mut self,
        toks: &[Token],
        src: &str,
        start: usize,
        end: usize,
        outer_aliases: &BTreeMap<String, String>,
    ) {
        let mut c_aliases = outer_aliases.clone();
        c_aliases.extend(collect_c_err_const_aliases(toks, src, start, end));
        let mut st = ScopeState {
            toks,
            src,
            manual_vars: BTreeSet::new(),
            c_aliases,
            table_lits: BTreeMap::new(),
        };
        self.scan_range(&mut st, start, end);
    }

    fn scan_range(&mut self, st: &mut ScopeState<'_>, start: usize, end: usize) {
        let mut i = start;
        while i < end {
            let t = st.toks[i];
            if t.kind == TokKind::Ident {
                let word = tok_text(t, st.src);
                let handled = match word {
                    "let" => self.handle_let(st, i, end),
                    "if" | "while" => self.handle_if_or_while(st, i, end),
                    "match" => self.handle_match(st, i, end),
                    "for" => self.handle_for_loop(st, i, end),
                    "matches" | "assert_eq" | "debug_assert_eq" | "assert" | "debug_assert" => {
                        self.handle_macro_call(st, word, i, end)
                    }
                    _ => {
                        if is_lower_ident(word)
                            && word != "lmnk_status_to_string"
                            && i + 1 < end
                            && st.toks[i + 1].kind == TokKind::OpenParen
                            && let Some(close) = st.toks[i + 1].pair
                            && close < end
                        {
                            self.handle_table_helper_call(st, i + 2, close);
                        }
                        None
                    }
                };
                if let Some(next_i) = handled {
                    i = next_i;
                    continue;
                }
            }
            if is_open_delim(t.kind)
                && let Some(close) = t.pair
                && close < end
            {
                self.scan_range(st, i + 1, close);
                i = close + 1;
                continue;
            }
            i += 1;
        }
    }

    fn handle_let(&mut self, st: &mut ScopeState<'_>, let_idx: usize, end: usize) -> Option<usize> {
        let eq_idx = find_top_level_single_eq(st.toks, let_idx + 1, end)?;
        let semi_idx = find_top_level(st.toks, eq_idx + 1, end, |k, _| {
            k[0].kind == TokKind::Punct(b';')
        })
        .unwrap_or(end);

        if let Some(else_idx) = find_top_level_ident(st.toks, st.src, eq_idx + 1, semi_idx, "else")
        {
            if !is_manual_or_const_expr(st, eq_idx + 1, else_idx) {
                self.record_pattern_slice(st, let_idx + 1, eq_idx);
            }
            self.scan_range(st, eq_idx + 1, semi_idx);
            return Some((semi_idx + 1).min(end));
        }

        if let Some(var) = simple_let_binding_ident(st.toks, st.src, let_idx + 1, eq_idx) {
            if let Some(tbl) = extract_table_array_range(st.toks, st.src, eq_idx + 1, semi_idx) {
                st.table_lits.insert(var.clone(), tbl);
                st.manual_vars.remove(&var);
            } else if is_manual_or_const_expr(st, eq_idx + 1, semi_idx) {
                st.manual_vars.insert(var);
            } else {
                st.manual_vars.remove(&var);
            }
        }
        self.scan_range(st, eq_idx + 1, semi_idx);
        Some((semi_idx + 1).min(end))
    }

    fn handle_if_or_while(
        &mut self,
        st: &mut ScopeState<'_>,
        kw_idx: usize,
        end: usize,
    ) -> Option<usize> {
        let brace_idx = find_top_level_open_brace(st.toks, kw_idx + 1, end)?;
        let close = st.toks[brace_idx].pair?;
        if close >= end {
            return None;
        }
        let mut cursor = kw_idx + 1;
        while cursor < brace_idx {
            let seg_end = find_top_level_pair_punct(st.toks, cursor, brace_idx, b'&', b'&')
                .unwrap_or(brace_idx);
            if st.toks[cursor].kind == TokKind::Ident && tok_text(st.toks[cursor], st.src) == "let"
            {
                if let Some(eq_idx) = find_top_level_single_eq(st.toks, cursor + 1, seg_end) {
                    if !is_manual_or_const_expr(st, eq_idx + 1, seg_end) {
                        self.record_pattern_slice(st, cursor + 1, eq_idx);
                    }
                    self.scan_range(st, eq_idx + 1, seg_end);
                }
            } else {
                self.scan_equality_in_expr(st, cursor, seg_end);
                self.scan_range(st, cursor, seg_end);
            }
            cursor = (seg_end + 2).min(brace_idx);
        }
        self.scan_range(st, brace_idx + 1, close);
        Some(close + 1)
    }

    fn handle_match(
        &mut self,
        st: &mut ScopeState<'_>,
        match_idx: usize,
        end: usize,
    ) -> Option<usize> {
        let brace_idx = find_top_level_open_brace(st.toks, match_idx + 1, end)?;
        let close = st.toks[brace_idx].pair?;
        if close >= end {
            return None;
        }
        let scrutinee_manual = is_manual_or_const_expr(st, match_idx + 1, brace_idx);
        self.scan_range(st, match_idx + 1, brace_idx);

        let mut pos = brace_idx + 1;
        while pos < close {
            let Some(arrow) = find_top_level_pair_punct(st.toks, pos, close, b'=', b'>') else {
                break;
            };
            let guard_if = find_top_level_ident(st.toks, st.src, pos, arrow, "if");
            let pat_end = guard_if.unwrap_or(arrow);
            let body_start = arrow + 2;
            let (body_end, next_pos) = find_match_arm_end(st.toks, body_start, close);
            if !scrutinee_manual && !body_is_panic_only(st.toks, st.src, body_start, body_end) {
                self.record_pattern_slice(st, pos, pat_end);
                if let Some(if_idx) = guard_if {
                    self.scan_equality_in_expr(st, if_idx + 1, arrow);
                }
            }
            self.scan_range(st, body_start, body_end);
            pos = next_pos;
        }
        Some(close + 1)
    }

    fn handle_for_loop(
        &mut self,
        st: &mut ScopeState<'_>,
        for_idx: usize,
        end: usize,
    ) -> Option<usize> {
        let in_idx = find_for_in_keyword(st.toks, st.src, for_idx + 1, end)?;
        let brace_idx = find_top_level_open_brace(st.toks, in_idx + 1, end)?;
        let close = st.toks[brace_idx].pair?;
        if close >= end {
            return None;
        }
        let pat_idents = collect_pattern_bound_idents(st.toks, st.src, for_idx + 1, in_idx);
        let inline_tbl = extract_table_array_range(st.toks, st.src, in_idx + 1, brace_idx);
        let named_tbl = extract_iter_var_ident(st.toks, st.src, in_idx + 1, brace_idx)
            .and_then(|name| st.table_lits.get(name).copied());

        if let Some((arr_s, arr_e)) = inline_tbl.or(named_tbl)
            && body_asserts_any_bound_ident(st, brace_idx + 1, close, &pat_idents)
        {
            self.record_table_elements(st, arr_s, arr_e);
        }

        let iter_manual = inline_tbl.is_none()
            && named_tbl.is_none()
            && is_manual_or_const_expr(st, in_idx + 1, brace_idx);
        let mut added = Vec::new();
        if iter_manual {
            for id in &pat_idents {
                if st.manual_vars.insert(id.clone()) {
                    added.push(id.clone());
                }
            }
        }
        self.scan_range(st, brace_idx + 1, close);
        for id in added {
            st.manual_vars.remove(&id);
        }
        Some(close + 1)
    }

    fn handle_macro_call(
        &mut self,
        st: &mut ScopeState<'_>,
        name: &str,
        ident_idx: usize,
        end: usize,
    ) -> Option<usize> {
        if ident_idx + 2 >= end || st.toks[ident_idx + 1].kind != TokKind::Punct(b'!') {
            return None;
        }
        let open = ident_idx + 2;
        if !is_open_delim(st.toks[open].kind) {
            return None;
        }
        let close = st.toks[open].pair?;
        if close >= end {
            return None;
        }
        let negated = ident_idx > 0 && st.toks[ident_idx - 1].kind == TokKind::Punct(b'!');
        let args = split_top_level_commas(st.toks, open + 1, close);
        match name {
            "matches" if !negated && args.len() >= 2 => {
                let (s_s, s_e) = args[0];
                let (p_s, p_e_raw) = args[1];
                let guard_if = find_top_level_ident(st.toks, st.src, p_s, p_e_raw, "if");
                if !is_manual_or_const_expr(st, s_s, s_e) {
                    self.record_pattern_slice(st, p_s, guard_if.unwrap_or(p_e_raw));
                    if let Some(if_idx) = guard_if {
                        self.scan_equality_in_expr(st, if_idx + 1, p_e_raw);
                    }
                }
            }
            "assert_eq" | "debug_assert_eq" if args.len() >= 2 => {
                self.record_eq_pair(st, args[0], args[1]);
            }
            "assert" | "debug_assert" => {
                if let Some(&(c_s, c_e)) = args.first() {
                    self.scan_equality_in_expr(st, c_s, c_e);
                }
            }
            _ => {}
        }
        self.scan_range(st, open + 1, close);
        Some(close + 1)
    }

    fn record_eq_pair(&mut self, st: &ScopeState<'_>, a: (usize, usize), b: (usize, usize)) {
        let a_manual = is_manual_or_const_expr(st, a.0, a.1);
        let b_manual = is_manual_or_const_expr(st, b.0, b.1);
        if !a_manual && !is_format_or_display_expr(st.toks, st.src, b.0, b.1) {
            self.record_expected_value_slice(st, b.0, b.1);
        }
        if !b_manual && !is_format_or_display_expr(st.toks, st.src, a.0, a.1) {
            self.record_expected_value_slice(st, a.0, a.1);
        }
    }

    fn scan_equality_in_expr(&mut self, st: &ScopeState<'_>, start: usize, end: usize) {
        let mut cursor = start;
        while cursor < end {
            let seg_end =
                find_top_level_pair_punct(st.toks, cursor, end, b'&', b'&').unwrap_or(end);
            if let Some(eq_pos) = find_top_level_pair_punct(st.toks, cursor, seg_end, b'=', b'=') {
                self.record_eq_pair(st, (cursor, eq_pos), (eq_pos + 2, seg_end));
            }
            cursor = (seg_end + 2).min(end);
        }
    }

    fn record_c_err_token(&mut self, st: &ScopeState<'_>, idx: usize) {
        if st.toks[idx].kind == TokKind::Ident {
            let word = tok_text(st.toks[idx], st.src);
            if word.starts_with("LMNK_ERR_") {
                self.c_errs.insert(word.to_string());
            } else if let Some(target) = st.c_aliases.get(word) {
                self.c_errs.insert(target.clone());
            }
        }
    }

    fn record_pattern_slice(&mut self, st: &ScopeState<'_>, start: usize, end: usize) {
        if has_top_level_single_pipe(st.toks, start, end) {
            return;
        }
        let mut i = start;
        while i < end {
            if let Some((e, v, next)) = read_qualified_enum_variant(st.toks, st.src, i, end) {
                self.variants.insert((e.to_string(), v.to_string()));
                i = next;
                continue;
            }
            self.record_c_err_token(st, i);
            if is_open_delim(st.toks[i].kind)
                && let Some(close) = st.toks[i].pair
                && close < end
            {
                self.record_pattern_slice(st, i + 1, close);
                i = close + 1;
                continue;
            }
            i += 1;
        }
    }

    fn record_expected_value_slice(&mut self, st: &ScopeState<'_>, start: usize, end: usize) {
        let mut i = start;
        while i < end {
            if st.toks[i].kind == TokKind::Ident
                && tok_text(st.toks[i], st.src) == "lmnk_status_to_string"
                && i + 1 < end
                && st.toks[i + 1].kind == TokKind::OpenParen
                && let Some(close) = st.toks[i + 1].pair
            {
                i = (close + 1).min(end);
                continue;
            }
            if let Some((e, v, next)) = read_qualified_enum_variant(st.toks, st.src, i, end) {
                self.variants.insert((e.to_string(), v.to_string()));
                i = next;
                continue;
            }
            self.record_c_err_token(st, i);
            i += 1;
        }
    }

    fn handle_table_helper_call(&mut self, st: &ScopeState<'_>, start: usize, end: usize) {
        let args = split_top_level_commas(st.toks, start, end);
        if args.len() < 2
            || !args
                .iter()
                .any(|&(a, b)| contains_real_call(st.toks, st.src, a, b))
        {
            return;
        }
        for &(a, b) in &args {
            if let Some(name) = extract_iter_var_ident(st.toks, st.src, a, b)
                && let Some(&(s, e)) = st.table_lits.get(name)
            {
                self.record_table_elements(st, s, e);
            } else if let Some((s, e)) = extract_table_array_range(st.toks, st.src, a, b) {
                self.record_table_elements(st, s, e);
            }
        }
    }

    fn record_table_elements(&mut self, st: &ScopeState<'_>, arr_s: usize, arr_e: usize) {
        for (s, e) in split_top_level_commas(st.toks, arr_s, arr_e) {
            if s < e {
                self.record_expected_value_slice(st, s, e);
            }
        }
    }
}

#[inline]
fn is_open_delim(k: TokKind) -> bool {
    matches!(
        k,
        TokKind::OpenParen | TokKind::OpenBracket | TokKind::OpenBrace
    )
}

#[inline]
fn tok_text(tok: Token, src: &str) -> &str {
    let raw = &src[tok.start..tok.end];
    if tok.kind == TokKind::Ident {
        raw.strip_prefix("r#").unwrap_or(raw)
    } else {
        raw
    }
}

#[inline]
fn is_upper_ident(s: &str) -> bool {
    s.as_bytes().first().is_some_and(u8::is_ascii_uppercase)
}

#[inline]
fn is_lower_ident(s: &str) -> bool {
    s.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
}

fn read_qualified_enum_variant<'a>(
    toks: &[Token],
    src: &'a str,
    idx: usize,
    end: usize,
) -> Option<(&'a str, &'a str, usize)> {
    if idx + 2 < end
        && toks[idx].kind == TokKind::Ident
        && toks[idx + 1].kind == TokKind::DoubleColon
        && toks[idx + 2].kind == TokKind::Ident
    {
        let (e, v) = (tok_text(toks[idx], src), tok_text(toks[idx + 2], src));
        if is_upper_ident(e) && is_upper_ident(v) {
            return Some((e, v, idx + 3));
        }
    }
    None
}

fn collect_fn_bodies(toks: &[Token], src: &str) -> Vec<(usize, usize)> {
    let mut bodies = Vec::new();
    let mut i = 0usize;
    while i < toks.len() {
        if toks[i].kind == TokKind::Ident && tok_text(toks[i], src) == "fn" {
            let mut j = i + 1;
            while j < toks.len() {
                match toks[j].kind {
                    TokKind::Punct(b';') => break,
                    TokKind::OpenParen | TokKind::OpenBracket => {
                        j = toks[j].pair.map_or(j + 1, |c| c + 1);
                    }
                    TokKind::OpenBrace => {
                        if let Some(close) = toks[j].pair {
                            bodies.push((j + 1, close));
                            i = close;
                        }
                        break;
                    }
                    _ => j += 1,
                }
            }
        }
        i += 1;
    }
    bodies
}

fn collect_c_err_const_aliases(
    toks: &[Token],
    src: &str,
    start: usize,
    end: usize,
) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let mut i = start;
    while i + 3 < end {
        if toks[i].kind == TokKind::Ident
            && tok_text(toks[i], src) == "const"
            && toks[i + 1].kind == TokKind::Ident
            && let Some(eq_idx) = find_top_level_single_eq(toks, i + 2, end)
        {
            let alias = tok_text(toks[i + 1], src);
            let semi = find_top_level(toks, eq_idx + 1, end, |k, _| {
                k[0].kind == TokKind::Punct(b';')
            })
            .unwrap_or(end);
            let mut last = None;
            let only_path = toks[eq_idx + 1..semi].iter().all(|tok| match tok.kind {
                TokKind::Ident => {
                    last = Some(tok_text(*tok, src));
                    true
                }
                TokKind::DoubleColon => true,
                _ => false,
            });
            if only_path
                && let Some(target) = last
                && target.starts_with("LMNK_ERR_")
            {
                map.insert(alias.to_string(), target.to_string());
            }
            i = (semi + 1).min(end);
            continue;
        }
        i += 1;
    }
    map
}

fn simple_let_binding_ident(toks: &[Token], src: &str, start: usize, end: usize) -> Option<String> {
    let mut i = start;
    if i < end && toks[i].kind == TokKind::Ident && tok_text(toks[i], src) == "mut" {
        i += 1;
    }
    if i >= end || toks[i].kind != TokKind::Ident {
        return None;
    }
    let name = tok_text(toks[i], src);
    if !is_lower_ident(name) || (i + 1 < end && toks[i + 1].kind != TokKind::Punct(b':')) {
        return None;
    }
    Some(name.to_string())
}

fn skip_turbofish(toks: &[Token], idx: usize, end: usize) -> Option<usize> {
    if idx + 1 >= end
        || toks[idx].kind != TokKind::DoubleColon
        || toks[idx + 1].kind != TokKind::Punct(b'<')
    {
        return None;
    }
    let (mut depth, mut i) = (0usize, idx + 1);
    while i < end {
        if is_open_delim(toks[i].kind) {
            i = toks[i].pair.map_or(i + 1, |c| c + 1);
        } else if toks[i].kind == TokKind::Punct(b'<') {
            depth += 1;
            i += 1;
        } else if toks[i].kind == TokKind::Punct(b'>') {
            depth = depth.saturating_sub(1);
            i += 1;
            if depth == 0 {
                return Some(i);
            }
        } else {
            i += 1;
        }
    }
    None
}

fn find_top_level<F>(toks: &[Token], start: usize, end: usize, mut pred: F) -> Option<usize>
where
    F: FnMut(&[Token], usize) -> bool,
{
    let mut i = start;
    while i < end {
        if is_open_delim(toks[i].kind) {
            i = toks[i].pair.map_or(i + 1, |c| c + 1);
            continue;
        }
        if pred(&toks[i..end], i) {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn split_top_level_commas(toks: &[Token], start: usize, end: usize) -> Vec<(usize, usize)> {
    let mut parts = Vec::new();
    let (mut seg_start, mut i) = (start, start);
    while i < end {
        if let Some(after) = skip_turbofish(toks, i, end) {
            i = after;
        } else if is_open_delim(toks[i].kind) {
            i = toks[i].pair.map_or(i + 1, |c| c + 1);
        } else if toks[i].kind == TokKind::Punct(b',') {
            parts.push((seg_start, i));
            seg_start = i + 1;
            i += 1;
        } else {
            i += 1;
        }
    }
    if seg_start < end {
        parts.push((seg_start, end));
    }
    parts
}

fn find_for_in_keyword(toks: &[Token], src: &str, start: usize, end: usize) -> Option<usize> {
    let mut i = start;
    while i < end {
        match toks[i].kind {
            TokKind::OpenParen | TokKind::OpenBracket => i = toks[i].pair.map_or(i + 1, |c| c + 1),
            TokKind::OpenBrace | TokKind::Punct(b';') => return None,
            TokKind::Ident if tok_text(toks[i], src) == "in" => return Some(i),
            _ => i += 1,
        }
    }
    None
}

fn find_top_level_single_eq(toks: &[Token], start: usize, end: usize) -> Option<usize> {
    find_top_level(toks, start, end, |rest, idx| {
        rest[0].kind == TokKind::Punct(b'=')
            && !(idx > start
                && matches!(
                    toks[idx - 1].kind,
                    TokKind::Punct(b'=' | b'!' | b'<' | b'>')
                ))
            && !matches!(
                rest.get(1).map(|t| t.kind),
                Some(TokKind::Punct(b'=' | b'>'))
            )
    })
}

fn find_top_level_pair_punct(
    toks: &[Token],
    start: usize,
    end: usize,
    first: u8,
    second: u8,
) -> Option<usize> {
    find_top_level(toks, start, end, |rest, _| {
        rest.len() >= 2
            && rest[0].kind == TokKind::Punct(first)
            && rest[1].kind == TokKind::Punct(second)
    })
}

fn find_top_level_open_brace(toks: &[Token], start: usize, end: usize) -> Option<usize> {
    let mut i = start;
    while i < end {
        match toks[i].kind {
            TokKind::OpenParen | TokKind::OpenBracket => i = toks[i].pair.map_or(i + 1, |c| c + 1),
            TokKind::OpenBrace => return Some(i),
            _ => i += 1,
        }
    }
    None
}

fn find_top_level_ident(
    toks: &[Token],
    src: &str,
    start: usize,
    end: usize,
    needle: &str,
) -> Option<usize> {
    find_top_level(toks, start, end, |rest, _| {
        rest[0].kind == TokKind::Ident && tok_text(rest[0], src) == needle
    })
}

fn has_top_level_single_pipe(toks: &[Token], start: usize, end: usize) -> bool {
    find_top_level(toks, start, end, |rest, idx| {
        rest[0].kind == TokKind::Punct(b'|')
            && !(idx > start && toks[idx - 1].kind == TokKind::Punct(b'|'))
            && rest.get(1).map(|t| t.kind) != Some(TokKind::Punct(b'|'))
    })
    .is_some()
}

fn find_match_arm_end(toks: &[Token], body_start: usize, close: usize) -> (usize, usize) {
    if body_start >= close {
        return (close, close);
    }
    if toks[body_start].kind == TokKind::OpenBrace
        && let Some(block_close) = toks[body_start].pair
        && block_close < close
    {
        let next = if block_close + 1 < close && toks[block_close + 1].kind == TokKind::Punct(b',')
        {
            block_close + 2
        } else {
            block_close + 1
        };
        return (block_close + 1, next);
    }
    match find_top_level(toks, body_start, close, |r, _| {
        r[0].kind == TokKind::Punct(b',')
    }) {
        Some(comma) => (comma, comma + 1),
        None => (close, close),
    }
}

fn body_is_panic_only(toks: &[Token], src: &str, mut start: usize, mut end: usize) -> bool {
    if start < end && toks[start].kind == TokKind::OpenBrace && toks[start].pair == Some(end - 1) {
        start += 1;
        end -= 1;
    }
    start + 1 < end
        && toks[start].kind == TokKind::Ident
        && toks[start + 1].kind == TokKind::Punct(b'!')
        && matches!(
            tok_text(toks[start], src),
            "panic" | "unreachable" | "unimplemented" | "todo"
        )
}

fn is_format_or_display_expr(toks: &[Token], src: &str, start: usize, end: usize) -> bool {
    if start + 1 < end
        && toks[start].kind == TokKind::Ident
        && toks[start + 1].kind == TokKind::Punct(b'!')
        && tok_text(toks[start], src) == "format"
    {
        return true;
    }
    find_top_level(toks, start, end, |rest, _| {
        rest.len() >= 2
            && rest[0].kind == TokKind::Punct(b'.')
            && rest[1].kind == TokKind::Ident
            && matches!(tok_text(rest[1], src), "to_string" | "to_owned")
    })
    .is_some()
}

fn strip_ref_and_iter(
    toks: &[Token],
    src: &str,
    mut start: usize,
    mut end: usize,
) -> (usize, usize) {
    while start < end && toks[start].kind == TokKind::Punct(b'&') {
        start += 1;
    }
    if end >= start + 4
        && toks[end - 2].kind == TokKind::OpenParen
        && toks[end - 1].kind == TokKind::CloseParen
        && toks[end - 3].kind == TokKind::Ident
        && toks[end - 4].kind == TokKind::Punct(b'.')
        && matches!(tok_text(toks[end - 3], src), "iter" | "into_iter")
    {
        end -= 4;
    }
    (start, end)
}

fn extract_array_inner(
    toks: &[Token],
    src: &str,
    start: usize,
    end: usize,
) -> Option<(usize, usize)> {
    if start < end && toks[start].kind == TokKind::OpenBracket && toks[start].pair == Some(end - 1)
    {
        Some((start + 1, end - 1))
    } else if start + 2 < end
        && toks[start].kind == TokKind::Ident
        && tok_text(toks[start], src) == "vec"
        && toks[start + 1].kind == TokKind::Punct(b'!')
        && matches!(
            toks[start + 2].kind,
            TokKind::OpenBracket | TokKind::OpenParen
        )
        && toks[start + 2].pair == Some(end - 1)
    {
        Some((start + 3, end - 1))
    } else {
        None
    }
}

fn is_manual_or_const_expr(st: &ScopeState<'_>, mut start: usize, mut end: usize) -> bool {
    let (toks, src) = (st.toks, st.src);
    loop {
        if start >= end {
            return true;
        }
        if matches!(toks[start].kind, TokKind::Punct(b'&' | b'*' | b'-' | b'!')) {
            start += 1;
            if start < end
                && toks[start].kind == TokKind::Ident
                && tok_text(toks[start], src) == "mut"
            {
                start += 1;
            }
            continue;
        }
        if toks[start].kind == TokKind::OpenParen && toks[start].pair == Some(end - 1) {
            start += 1;
            end -= 1;
            continue;
        }
        break;
    }

    if start + 1 == end {
        return match toks[start].kind {
            TokKind::Number | TokKind::StrLit | TokKind::CharLit => true,
            TokKind::Ident => {
                let w = tok_text(toks[start], src);
                matches!(w, "true" | "false" | "None" | "_")
                    || w.starts_with("LMNK_ERR_")
                    || st.manual_vars.contains(w)
                    || st.c_aliases.contains_key(w)
            }
            _ => false,
        };
    }

    if toks[start].kind == TokKind::Ident
        && tok_text(toks[start], src) == "lmnk_status_to_string"
        && start + 1 < end
        && toks[start + 1].kind == TokKind::OpenParen
        && toks[start + 1].pair == Some(end - 1)
    {
        return true;
    }

    if end >= start + 4
        && toks[end - 2].kind == TokKind::OpenParen
        && toks[end - 1].kind == TokKind::CloseParen
        && toks[end - 3].kind == TokKind::Ident
        && toks[end - 4].kind == TokKind::Punct(b'.')
        && matches!(
            tok_text(toks[end - 3], src),
            "into" | "clone" | "as_ref" | "to_string" | "to_owned"
        )
    {
        return is_manual_or_const_expr(st, start, end - 4);
    }

    if let Some((arr_s, arr_e)) = extract_array_inner(toks, src, start, end) {
        return split_top_level_commas(toks, arr_s, arr_e)
            .iter()
            .all(|&(a, b)| is_manual_or_const_expr(st, a, b));
    }

    let (mut p, mut last_seg) = (start, None);
    while p < end && toks[p].kind == TokKind::Ident {
        last_seg = Some(tok_text(toks[p], src));
        p += 1;
        if p < end && toks[p].kind == TokKind::DoubleColon {
            p += 1;
        } else {
            break;
        }
    }
    if let Some(seg) = last_seg {
        if p == end {
            return is_upper_ident(seg) || seg.starts_with("LMNK_ERR_");
        }
        if (toks[p].kind == TokKind::OpenParen || toks[p].kind == TokKind::OpenBrace)
            && toks[p].pair == Some(end - 1)
            && (is_upper_ident(seg) || matches!(seg, "from" | "new" | "default"))
        {
            if toks[p].kind == TokKind::OpenBrace {
                return split_top_level_commas(toks, p + 1, end - 1)
                    .iter()
                    .all(|&(fs, fe)| {
                        fs >= fe
                            || match find_top_level(toks, fs, fe, |r, _| {
                                r[0].kind == TokKind::Punct(b':')
                            }) {
                                Some(col) => is_manual_or_const_expr(st, col + 1, fe),
                                None => is_manual_or_const_expr(st, fs, fe),
                            }
                    });
            }
            return split_top_level_commas(toks, p + 1, end - 1)
                .iter()
                .all(|&(a, b)| is_manual_or_const_expr(st, a, b));
        }
    }
    false
}

fn extract_table_array_range(
    toks: &[Token],
    src: &str,
    start: usize,
    end: usize,
) -> Option<(usize, usize)> {
    let (s, e) = strip_ref_and_iter(toks, src, start, end);
    let (arr_s, arr_e) = extract_array_inner(toks, src, s, e)?;
    let elems = split_top_level_commas(toks, arr_s, arr_e);
    if elems.is_empty() {
        return None;
    }
    let mut saw_multi = false;
    for &(el_s, el_e) in &elems {
        if el_s >= el_e {
            continue;
        }
        if toks[el_s].kind == TokKind::OpenParen && toks[el_s].pair == Some(el_e - 1) {
            let cols = split_top_level_commas(toks, el_s + 1, el_e - 1);
            if cols.len() >= 2 && !(cols.len() == 2 && cols[1].0 == cols[1].1) {
                saw_multi = true;
                continue;
            }
            return None;
        }
        if toks[el_s].kind == TokKind::Ident
            && is_upper_ident(tok_text(toks[el_s], src))
            && el_s + 1 < el_e
            && toks[el_s + 1].kind == TokKind::OpenBrace
            && toks[el_s + 1].pair == Some(el_e - 1)
        {
            let fields = split_top_level_commas(toks, el_s + 2, el_e - 1);
            if fields.iter().filter(|&&(a, b)| a < b).count() >= 2 {
                saw_multi = true;
                continue;
            }
            return None;
        }
        return None;
    }
    saw_multi.then_some((arr_s, arr_e))
}

fn extract_iter_var_ident<'a>(
    toks: &[Token],
    src: &'a str,
    start: usize,
    end: usize,
) -> Option<&'a str> {
    let (s, e) = strip_ref_and_iter(toks, src, start, end);
    (s + 1 == e && toks[s].kind == TokKind::Ident).then(|| tok_text(toks[s], src))
}

fn collect_pattern_bound_idents(
    toks: &[Token],
    src: &str,
    start: usize,
    end: usize,
) -> Vec<String> {
    toks[start..end]
        .iter()
        .filter_map(|tok| {
            (tok.kind == TokKind::Ident)
                .then(|| tok_text(*tok, src))
                .and_then(|w| {
                    (is_lower_ident(w) && !matches!(w, "mut" | "ref" | "_")).then(|| w.to_string())
                })
        })
        .collect()
}

fn range_mentions_any_ident(
    toks: &[Token],
    src: &str,
    start: usize,
    end: usize,
    idents: &[String],
) -> bool {
    toks[start..end]
        .iter()
        .any(|tok| tok.kind == TokKind::Ident && idents.iter().any(|id| id == tok_text(*tok, src)))
}

fn contains_real_call(toks: &[Token], src: &str, start: usize, end: usize) -> bool {
    (start..end.saturating_sub(1)).any(|i| {
        toks[i].kind == TokKind::Ident
            && toks[i + 1].kind == TokKind::OpenParen
            && is_lower_ident(tok_text(toks[i], src))
            && !matches!(
                tok_text(toks[i], src),
                "from"
                    | "new"
                    | "default"
                    | "into"
                    | "clone"
                    | "as_ref"
                    | "to_string"
                    | "to_owned"
                    | "lmnk_status_to_string"
            )
    })
}

fn body_asserts_any_bound_ident(
    st: &ScopeState<'_>,
    start: usize,
    end: usize,
    bound_idents: &[String],
) -> bool {
    if bound_idents.is_empty() {
        return false;
    }
    let (toks, src) = (st.toks, st.src);
    for i in start..end.saturating_sub(2) {
        if toks[i].kind == TokKind::Ident
            && toks[i + 1].kind == TokKind::Punct(b'!')
            && matches!(tok_text(toks[i], src), "assert_eq" | "debug_assert_eq")
            && matches!(toks[i + 2].kind, TokKind::OpenParen | TokKind::OpenBracket)
            && let Some(close) = toks[i + 2].pair
            && close < end
        {
            let args = split_top_level_commas(toks, i + 3, close);
            if args.len() >= 2 {
                let (a, b) = (args[0], args[1]);
                let ok_side = |x: (usize, usize), y: (usize, usize)| {
                    range_mentions_any_ident(toks, src, x.0, x.1, bound_idents)
                        && !is_format_or_display_expr(toks, src, x.0, x.1)
                        && !is_manual_or_const_expr(st, y.0, y.1)
                        && contains_real_call(toks, src, y.0, y.1)
                };
                if ok_side(a, b) || ok_side(b, a) {
                    return true;
                }
            }
        }
    }
    false
}
