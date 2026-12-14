// name: xtask/src/scanner/rust_ir.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-pass, zero-dependency Rust mini-lexer, strict delimiter balance tree, and structural
//! query layer (`RustIr`) shared across Static Verification Envelope gates via [`super::RepoTree`].
//!
//! Guarantees fail-closed syntax verification:
//! - Unclosed block comments (`/* ...`), string/raw-string literals, or unbalanced `{}`/`()`/`[]`
//!   produce explicit [`IrError`] entries instead of silently masking trailing production code.
//! - `#[cfg(test)]` removal operates on exact token byte spans (never blanking trailing items on
//!   the closing `}` or `;` line).

use super::rust_lex::{is_ident_cont, is_ident_start};

/// Fail-closed lexical or delimiter-balance error encountered while parsing a Rust file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrError {
    /// 1-based line number where the error was detected.
    pub line: usize,
    /// 0-based byte offset in the source text.
    pub byte_offset: usize,
    /// Concise diagnostic message.
    pub message: String,
}

/// Lexical token category produced by [`RustIr::parse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokKind {
    /// ASCII identifier or keyword (`foo`, `r#type`, `std`, `unsafe`).
    Ident,
    /// Numeric literal token (`42`, `0xFF`, `1.0`).
    Number,
    /// String, byte-string, C-string, or raw-string literal.
    StrLit,
    /// Character or byte-character literal.
    CharLit,
    /// Lifetime token (`'a`, `'static`, `'_`).
    Lifetime,
    /// `::` path separator.
    DoubleColon,
    /// Single ASCII punctuation byte (other than paired delimiters).
    Punct(u8),
    /// `{` delimiter (paired via [`Token::pair`]).
    OpenBrace,
    /// `}` delimiter (paired via [`Token::pair`]).
    CloseBrace,
    /// `(` delimiter (paired via [`Token::pair`]).
    OpenParen,
    /// `)` delimiter (paired via [`Token::pair`]).
    CloseParen,
    /// `[` delimiter (paired via [`Token::pair`]).
    OpenBracket,
    /// `]` delimiter (paired via [`Token::pair`]).
    CloseBracket,
}

/// Single lexical token with byte span, 1-based line number, and optional matching delimiter index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token {
    /// Token classification.
    pub kind: TokKind,
    /// Inclusive start byte offset in source.
    pub start: usize,
    /// Exclusive end byte offset in source.
    pub end: usize,
    /// 1-based line number of `start`.
    pub line: usize,
    /// Matching delimiter token index for `{}` / `()` / `[]` tokens when balanced.
    pub pair: Option<usize>,
}

/// Flattened `use` path extracted from production Rust code (with arbitrary brace nesting expanded).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsePathEntry {
    /// 1-based line number of the leaf or root token.
    pub line: usize,
    /// Path segments (e.g. `["std", "time", "Instant"]`).
    pub segments: Vec<String>,
    /// `true` when the path terminates in a wildcard `*` (e.g. `use std::*;`).
    pub is_wildcard: bool,
    /// Optional `as <alias>` identifier on this path leaf.
    pub alias: Option<String>,
}

/// Extracted `pub [unsafe] extern "C" fn <name>(...) { ... }` definition in production code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternCFnSpan {
    /// Exported function name.
    pub name: String,
    /// 1-based line number of the `extern` keyword.
    pub line: usize,
    /// `true` when declared `pub unsafe extern "C" fn`.
    pub is_unsafe: bool,
    /// Token index of the opening `{` of the function body.
    pub body_open_tok: usize,
    /// Token index of the closing `}` of the function body.
    pub body_close_tok: usize,
}

/// Single-pass parsed Rust IR cached per file inside [`super::RepoTree`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RustIr {
    /// Ordered non-comment tokens across the full file.
    pub tokens: Vec<Token>,
    /// Exact byte ranges `[start, end)` belonging exclusively to `#[cfg(test)]` items.
    pub cfg_test_spans: Vec<(usize, usize)>,
    /// Fail-closed lexical or delimiter-balance errors detected during parsing.
    pub parse_errors: Vec<IrError>,
}

fn is_raw_str_start(bytes: &[u8], idx: usize) -> Option<(usize, usize)> {
    let n = bytes.len();
    let r_pos = if bytes[idx] == b'r' {
        idx
    } else if matches!(bytes[idx], b'b' | b'c') && idx + 1 < n && bytes[idx + 1] == b'r' {
        idx + 1
    } else {
        return None;
    };
    let mut j = r_pos + 1;
    let mut hashes = 0usize;
    while j < n && bytes[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if j < n && bytes[j] == b'"' {
        Some((j, hashes))
    } else {
        None
    }
}

fn is_cfg_test_attr_tokens(tokens: &[Token], src: &str, hash_idx: usize) -> Option<usize> {
    let open = hash_idx + 1;
    if tokens.get(open).map(|t| t.kind) != Some(TokKind::OpenBracket) {
        return None;
    }
    let close = tokens[open].pair?;
    if close != open + 5 {
        return None;
    }
    let t_cfg = tokens.get(open + 1)?;
    let t_lp = tokens.get(open + 2)?;
    let t_test = tokens.get(open + 3)?;
    let t_rp = tokens.get(open + 4)?;
    if t_cfg.kind == TokKind::Ident
        && &src[t_cfg.start..t_cfg.end] == "cfg"
        && t_lp.kind == TokKind::OpenParen
        && t_test.kind == TokKind::Ident
        && &src[t_test.start..t_test.end] == "test"
        && t_rp.kind == TokKind::CloseParen
    {
        Some(close)
    } else {
        None
    }
}

fn find_item_end_token(tokens: &[Token], src: &str, start_idx: usize) -> Option<usize> {
    let mut idx = start_idx;
    while idx < tokens.len()
        && tokens[idx].kind == TokKind::Punct(b'#')
        && tokens.get(idx + 1).map(|t| t.kind) == Some(TokKind::OpenBracket)
    {
        idx = tokens[idx + 1].pair? + 1;
    }
    let mut kw_idx = idx;
    if tokens
        .get(kw_idx)
        .is_some_and(|t| t.kind == TokKind::Ident && &src[t.start..t.end] == "pub")
    {
        kw_idx += 1;
        if tokens.get(kw_idx).map(|t| t.kind) == Some(TokKind::OpenParen) {
            kw_idx = tokens[kw_idx].pair? + 1;
        }
    }
    let terminates_with_semi = tokens.get(kw_idx).is_some_and(|t| {
        t.kind == TokKind::Ident
            && matches!(&src[t.start..t.end], "use" | "const" | "static" | "type")
    });
    while idx < tokens.len() {
        match tokens[idx].kind {
            TokKind::Punct(b'#') => {
                if tokens.get(idx + 1).map(|t| t.kind) == Some(TokKind::OpenBracket) {
                    idx = tokens[idx + 1].pair? + 1;
                    continue;
                }
                idx += 1;
            }
            TokKind::OpenParen | TokKind::OpenBracket => {
                idx = tokens[idx].pair? + 1;
            }
            TokKind::OpenBrace => {
                let close = tokens[idx].pair?;
                if terminates_with_semi {
                    idx = close + 1;
                } else {
                    return Some(close);
                }
            }
            TokKind::Punct(b';') => {
                return Some(idx);
            }
            _ => idx += 1,
        }
    }
    None
}

impl RustIr {
    /// Parses `source` in a single pass into balanced tokens, exact `#[cfg(test)]` byte spans,
    /// and fail-closed syntax errors.
    pub fn parse(source: &str) -> Self {
        let bytes = source.as_bytes();
        let n = bytes.len();
        let mut tokens = Vec::with_capacity(n / 6);
        let mut errors = Vec::new();
        let mut stack: Vec<(usize, TokKind)> = Vec::new();
        let mut i = 0usize;
        let mut line = 1usize;

        while i < n {
            let b = bytes[i];
            if b == b'\n' {
                line += 1;
                i += 1;
                continue;
            }
            if b.is_ascii_whitespace() {
                i += 1;
                continue;
            }
            // Line comment `//...`
            if b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
                i += 2;
                while i < n && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            // Nested block comment `/* ... */`
            if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
                let start_off = i;
                let start_line = line;
                let mut depth = 1usize;
                i += 2;
                while i < n && depth > 0 {
                    if bytes[i] == b'\n' {
                        line += 1;
                        i += 1;
                    } else if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                        depth += 1;
                        i += 2;
                    } else if i + 1 < n && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        depth -= 1;
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                if depth > 0 {
                    errors.push(IrError {
                        line: start_line,
                        byte_offset: start_off,
                        message: "unclosed block comment `/*`".to_string(),
                    });
                }
                continue;
            }
            // Raw string literal (`r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`)
            if let Some((quote_pos, hashes)) = is_raw_str_start(bytes, i) {
                let start_off = i;
                let start_line = line;
                let mut j = quote_pos + 1;
                let mut closed = false;
                while j < n {
                    if bytes[j] == b'\n' {
                        line += 1;
                        j += 1;
                    } else if bytes[j] == b'"' {
                        let mut k = j + 1;
                        let mut matched = 0usize;
                        while matched < hashes && k < n && bytes[k] == b'#' {
                            matched += 1;
                            k += 1;
                        }
                        if matched == hashes {
                            j = k;
                            closed = true;
                            break;
                        }
                        j += 1;
                    } else {
                        j += 1;
                    }
                }
                if !closed {
                    errors.push(IrError {
                        line: start_line,
                        byte_offset: start_off,
                        message: "unclosed raw string literal".to_string(),
                    });
                }
                tokens.push(Token {
                    kind: TokKind::StrLit,
                    start: start_off,
                    end: j,
                    line: start_line,
                    pair: None,
                });
                i = j;
                continue;
            }
            // Standard string literal (`"..."`, `b"..."`, `c"..."`)
            let str_q = if b == b'"' {
                Some(i)
            } else if matches!(b, b'b' | b'c') && i + 1 < n && bytes[i + 1] == b'"' {
                Some(i + 1)
            } else {
                None
            };
            if let Some(sq) = str_q {
                let start_off = i;
                let start_line = line;
                let mut j = sq + 1;
                let mut closed = false;
                while j < n {
                    if bytes[j] == b'\\' {
                        if j + 1 < n && bytes[j + 1] == b'\n' {
                            line += 1;
                        }
                        j = (j + 2).min(n);
                    } else if bytes[j] == b'\n' {
                        line += 1;
                        j += 1;
                    } else if bytes[j] == b'"' {
                        j += 1;
                        closed = true;
                        break;
                    } else {
                        j += 1;
                    }
                }
                if !closed {
                    errors.push(IrError {
                        line: start_line,
                        byte_offset: start_off,
                        message: "unclosed string literal".to_string(),
                    });
                }
                tokens.push(Token {
                    kind: TokKind::StrLit,
                    start: start_off,
                    end: j,
                    line: start_line,
                    pair: None,
                });
                i = j;
                continue;
            }
            // Byte-char literal `b'x'` or char literal `'x'` vs lifetime `'a`
            let char_q = if b == b'\'' {
                Some(i)
            } else if b == b'b' && i + 1 < n && bytes[i + 1] == b'\'' {
                Some(i + 1)
            } else {
                None
            };
            if let Some(q) = char_q {
                let start_off = i;
                let start_line = line;
                let mut parsed_char = None;
                if q + 2 < n && bytes[q + 1] == b'\\' {
                    let mut j = q + 3;
                    while j < n && bytes[j] != b'\n' {
                        if bytes[j] == b'\'' {
                            parsed_char = Some(j + 1);
                            break;
                        }
                        j += 1;
                    }
                } else if q + 1 < n
                    && let Some(ch) = source[q + 1..].chars().next()
                    && !matches!(ch, '\'' | '\\' | '\n' | '\r')
                {
                    let after = q + 1 + ch.len_utf8();
                    if after < n && bytes[after] == b'\'' {
                        parsed_char = Some(after + 1);
                    }
                }
                if let Some(end_pos) = parsed_char {
                    tokens.push(Token {
                        kind: TokKind::CharLit,
                        start: start_off,
                        end: end_pos,
                        line: start_line,
                        pair: None,
                    });
                    i = end_pos;
                    continue;
                }
                if b == b'\'' && q + 1 < n && is_ident_start(bytes[q + 1]) {
                    let mut j = q + 2;
                    while j < n && is_ident_cont(bytes[j]) {
                        j += 1;
                    }
                    tokens.push(Token {
                        kind: TokKind::Lifetime,
                        start: start_off,
                        end: j,
                        line: start_line,
                        pair: None,
                    });
                    i = j;
                    continue;
                }
            }
            // Raw identifier `r#ident`
            if b == b'r' && i + 2 < n && bytes[i + 1] == b'#' && is_ident_start(bytes[i + 2]) {
                let start_off = i;
                let mut j = i + 3;
                while j < n && is_ident_cont(bytes[j]) {
                    j += 1;
                }
                tokens.push(Token {
                    kind: TokKind::Ident,
                    start: start_off,
                    end: j,
                    line,
                    pair: None,
                });
                i = j;
                continue;
            }
            // Identifier
            if is_ident_start(b) {
                let start_off = i;
                let mut j = i + 1;
                while j < n && is_ident_cont(bytes[j]) {
                    j += 1;
                }
                tokens.push(Token {
                    kind: TokKind::Ident,
                    start: start_off,
                    end: j,
                    line,
                    pair: None,
                });
                i = j;
                continue;
            }
            // Number
            if b.is_ascii_digit() {
                let start_off = i;
                let mut j = i + 1;
                while j < n && (is_ident_cont(bytes[j]) || bytes[j] == b'_') {
                    j += 1;
                }
                tokens.push(Token {
                    kind: TokKind::Number,
                    start: start_off,
                    end: j,
                    line,
                    pair: None,
                });
                i = j;
                continue;
            }
            // Double colon `::`
            if b == b':' && i + 1 < n && bytes[i + 1] == b':' {
                tokens.push(Token {
                    kind: TokKind::DoubleColon,
                    start: i,
                    end: i + 2,
                    line,
                    pair: None,
                });
                i += 2;
                continue;
            }
            // Paired delimiters
            let delim = match b {
                b'{' => Some((TokKind::OpenBrace, true)),
                b'}' => Some((TokKind::CloseBrace, false)),
                b'(' => Some((TokKind::OpenParen, true)),
                b')' => Some((TokKind::CloseParen, false)),
                b'[' => Some((TokKind::OpenBracket, true)),
                b']' => Some((TokKind::CloseBracket, false)),
                _ => None,
            };
            if let Some((kind, is_open)) = delim {
                let tok_idx = tokens.len();
                if is_open {
                    stack.push((tok_idx, kind));
                    tokens.push(Token {
                        kind,
                        start: i,
                        end: i + 1,
                        line,
                        pair: None,
                    });
                } else {
                    let expected = match kind {
                        TokKind::CloseBrace => TokKind::OpenBrace,
                        TokKind::CloseParen => TokKind::OpenParen,
                        TokKind::CloseBracket => TokKind::OpenBracket,
                        _ => unreachable!(),
                    };
                    match stack.pop() {
                        Some((open_idx, open_kind)) if open_kind == expected => {
                            tokens[open_idx].pair = Some(tok_idx);
                            tokens.push(Token {
                                kind,
                                start: i,
                                end: i + 1,
                                line,
                                pair: Some(open_idx),
                            });
                        }
                        Some((open_idx, _)) => {
                            errors.push(IrError {
                                line,
                                byte_offset: i,
                                message: format!(
                                    "mismatched closing `{}` (unclosed delimiter opened at line {})",
                                    b as char, tokens[open_idx].line
                                ),
                            });
                            tokens.push(Token {
                                kind,
                                start: i,
                                end: i + 1,
                                line,
                                pair: None,
                            });
                        }
                        None => {
                            errors.push(IrError {
                                line,
                                byte_offset: i,
                                message: format!("unexpected unmatched closing `{}`", b as char),
                            });
                            tokens.push(Token {
                                kind,
                                start: i,
                                end: i + 1,
                                line,
                                pair: None,
                            });
                        }
                    }
                }
                i += 1;
                continue;
            }
            // Any other ASCII punctuation or non-ASCII UTF-8 char
            let step = source[i..].chars().next().map_or(1, char::len_utf8);
            tokens.push(Token {
                kind: TokKind::Punct(b),
                start: i,
                end: i + step,
                line,
                pair: None,
            });
            i += step;
        }

        for (open_idx, _) in stack {
            let tok = tokens[open_idx];
            errors.push(IrError {
                line: tok.line,
                byte_offset: tok.start,
                message: format!("unclosed delimiter `{}`", &source[tok.start..tok.end]),
            });
        }

        // Locate exact byte spans of `#[cfg(test)]` items (fail-closed if unclosed).
        let mut cfg_test_spans = Vec::new();
        let mut ti = 0usize;
        while ti < tokens.len() {
            if tokens[ti].kind == TokKind::Punct(b'#')
                && let Some(attr_close) = is_cfg_test_attr_tokens(&tokens, source, ti)
            {
                let span_start = tokens[ti].start;
                if let Some(end_tok) = find_item_end_token(&tokens, source, attr_close + 1) {
                    let span_end = tokens[end_tok].end;
                    cfg_test_spans.push((span_start, span_end));
                    ti = end_tok + 1;
                    continue;
                }
                errors.push(IrError {
                    line: tokens[ti].line,
                    byte_offset: span_start,
                    message: "unclosed `#[cfg(test)]` item".to_string(),
                });
                break;
            }
            ti += 1;
        }

        Self {
            tokens,
            cfg_test_spans,
            parse_errors: errors,
        }
    }

    /// Returns `true` when `byte_offset` lies inside any `#[cfg(test)]` item span.
    #[inline]
    pub fn is_in_cfg_test(&self, byte_offset: usize) -> bool {
        self.cfg_test_spans
            .iter()
            .any(|&(s, e)| byte_offset >= s && byte_offset < e)
    }

    /// Blanks ONLY the exact byte spans of `#[cfg(test)]` items (replacing non-`\n` bytes with
    /// ASCII spaces), preserving 1-based line numbers and keeping any trailing production code on
    /// the closing `}` / `;` line intact.
    pub fn blank_cfg_test_exact(&self, source: &str) -> String {
        if self.cfg_test_spans.is_empty() {
            return source.to_string();
        }
        let mut out = source.as_bytes().to_vec();
        for &(start, end) in &self.cfg_test_spans {
            for b in &mut out[start..end.min(source.len())] {
                if *b != b'\n' {
                    *b = b' ';
                }
            }
        }
        String::from_utf8(out).unwrap_or_else(|_| source.to_string())
    }

    /// Returns ONLY top-level crate inner attributes (`#![...]`) appearing before the first
    /// non-attribute item token in the file (rejecting nested `mod dummy { #![...] }` spoofing).
    pub fn top_level_inner_attrs(&self, source: &str) -> Vec<(usize, String)> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < self.tokens.len() {
            if self.tokens[i].kind == TokKind::Punct(b'#')
                && self.tokens.get(i + 1).map(|t| t.kind) == Some(TokKind::Punct(b'!'))
                && self.tokens.get(i + 2).map(|t| t.kind) == Some(TokKind::OpenBracket)
                && let Some(close) = self.tokens[i + 2].pair
            {
                let compact: String = source[self.tokens[i + 2].start..self.tokens[close].end]
                    .chars()
                    .filter(|c| !c.is_ascii_whitespace())
                    .collect();
                out.push((self.tokens[i].line, compact));
                i = close + 1;
                continue;
            }
            break;
        }
        out
    }

    /// Extracts all flattened `use` paths from production (non-`#[cfg(test)]`) code, expanding
    /// arbitrarily nested `{ ... }` import trees and preserving `*` wildcards and `as` aliases.
    pub fn extract_prod_use_paths(&self, source: &str) -> Vec<UsePathEntry> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < self.tokens.len() {
            let tok = self.tokens[i];
            if self.is_in_cfg_test(tok.start) {
                i += 1;
                continue;
            }
            if tok.kind == TokKind::Ident && &source[tok.start..tok.end] == "use" {
                let mut end = i + 1;
                while end < self.tokens.len() {
                    match self.tokens[end].kind {
                        TokKind::OpenBrace | TokKind::OpenParen | TokKind::OpenBracket => {
                            end = self.tokens[end].pair.map_or(end + 1, |p| p + 1);
                        }
                        TokKind::Punct(b';') => break,
                        _ => end += 1,
                    }
                }
                if end < self.tokens.len() && self.tokens[end].kind == TokKind::Punct(b';') {
                    let mut prefix = Vec::new();
                    self.expand_use_tree(source, i + 1, end, &mut prefix, &mut out);
                    i = end + 1;
                    continue;
                }
            }
            i += 1;
        }
        out
    }

    fn expand_use_tree(
        &self,
        source: &str,
        mut pos: usize,
        end: usize,
        prefix: &mut Vec<String>,
        out: &mut Vec<UsePathEntry>,
    ) {
        let saved_len = prefix.len();
        if pos < end && self.tokens[pos].kind == TokKind::DoubleColon {
            pos += 1;
        }
        while pos < end {
            match self.tokens[pos].kind {
                TokKind::Ident => {
                    let seg = &source[self.tokens[pos].start..self.tokens[pos].end];
                    let seg_line = self.tokens[pos].line;
                    if seg == "as" {
                        let alias = self.tokens.get(pos + 1).and_then(|t| {
                            (t.kind == TokKind::Ident).then(|| source[t.start..t.end].to_string())
                        });
                        if !prefix.is_empty() {
                            out.push(UsePathEntry {
                                line: seg_line,
                                segments: prefix.clone(),
                                is_wildcard: false,
                                alias,
                            });
                        }
                        prefix.truncate(saved_len);
                        return;
                    }
                    if seg != "self" {
                        prefix.push(seg.to_string());
                    }
                    pos += 1;
                    if pos < end && self.tokens[pos].kind == TokKind::DoubleColon {
                        pos += 1;
                        continue;
                    }
                    if pos < end
                        && self.tokens[pos].kind == TokKind::Ident
                        && &source[self.tokens[pos].start..self.tokens[pos].end] == "as"
                    {
                        continue;
                    }
                    if !prefix.is_empty() {
                        out.push(UsePathEntry {
                            line: seg_line,
                            segments: prefix.clone(),
                            is_wildcard: false,
                            alias: None,
                        });
                    }
                    prefix.truncate(saved_len);
                    return;
                }
                TokKind::Punct(b'*') => {
                    out.push(UsePathEntry {
                        line: self.tokens[pos].line,
                        segments: prefix.clone(),
                        is_wildcard: true,
                        alias: None,
                    });
                    prefix.truncate(saved_len);
                    return;
                }
                TokKind::OpenBrace => {
                    if let Some(close) = self.tokens[pos].pair
                        && close < end
                    {
                        let mut item_start = pos + 1;
                        let mut cur = item_start;
                        while cur < close {
                            match self.tokens[cur].kind {
                                TokKind::OpenBrace => {
                                    cur = self.tokens[cur].pair.map_or(cur + 1, |p| p + 1);
                                }
                                TokKind::Punct(b',') => {
                                    if item_start < cur {
                                        self.expand_use_tree(source, item_start, cur, prefix, out);
                                    }
                                    item_start = cur + 1;
                                    cur += 1;
                                }
                                _ => cur += 1,
                            }
                        }
                        if item_start < close {
                            self.expand_use_tree(source, item_start, close, prefix, out);
                        }
                    }
                    prefix.truncate(saved_len);
                    return;
                }
                _ => break,
            }
        }
        prefix.truncate(saved_len);
    }

    /// Extracts all production `pub [unsafe] extern "C" fn <name>(...) { ... }` spans.
    pub fn extract_pub_extern_c_fns(&self, source: &str) -> Vec<ExternCFnSpan> {
        let mut out = Vec::new();
        let n = self.tokens.len();
        let mut i = 0usize;
        while i < n {
            let tok = self.tokens[i];
            if self.is_in_cfg_test(tok.start) {
                i += 1;
                continue;
            }
            if tok.kind == TokKind::Ident && &source[tok.start..tok.end] == "extern" {
                let mut is_pub = false;
                let mut is_unsafe = false;
                if i >= 1
                    && self.tokens[i - 1].kind == TokKind::Ident
                    && &source[self.tokens[i - 1].start..self.tokens[i - 1].end] == "pub"
                {
                    is_pub = true;
                } else if i >= 2
                    && self.tokens[i - 1].kind == TokKind::Ident
                    && &source[self.tokens[i - 1].start..self.tokens[i - 1].end] == "unsafe"
                    && self.tokens[i - 2].kind == TokKind::Ident
                    && &source[self.tokens[i - 2].start..self.tokens[i - 2].end] == "pub"
                {
                    is_pub = true;
                    is_unsafe = true;
                }
                if is_pub
                    && i + 3 < n
                    && self.tokens[i + 1].kind == TokKind::StrLit
                    && &source[self.tokens[i + 1].start..self.tokens[i + 1].end] == "\"C\""
                    && self.tokens[i + 2].kind == TokKind::Ident
                    && &source[self.tokens[i + 2].start..self.tokens[i + 2].end] == "fn"
                    && self.tokens[i + 3].kind == TokKind::Ident
                {
                    let name = source[self.tokens[i + 3].start..self.tokens[i + 3].end].to_string();
                    let mut k = i + 4;
                    while k < n {
                        match self.tokens[k].kind {
                            TokKind::OpenParen | TokKind::OpenBracket => {
                                k = self.tokens[k].pair.map_or(k + 1, |p| p + 1);
                            }
                            TokKind::OpenBrace => {
                                if let Some(close) = self.tokens[k].pair {
                                    out.push(ExternCFnSpan {
                                        name,
                                        line: tok.line,
                                        is_unsafe,
                                        body_open_tok: k,
                                        body_close_tok: close,
                                    });
                                    i = close;
                                }
                                break;
                            }
                            TokKind::Punct(b';') => break,
                            _ => k += 1,
                        }
                    }
                }
            }
            i += 1;
        }
        out
    }

    /// Returns `(kw_idx, open_brace_idx, close_brace_idx)` for every production `unsafe { ... }`
    /// block.
    pub fn iter_prod_unsafe_blocks(&self, source: &str) -> Vec<(usize, usize, usize)> {
        let mut out = Vec::new();
        for (idx, tok) in self.tokens.iter().enumerate() {
            if self.is_in_cfg_test(tok.start) {
                continue;
            }
            if tok.kind == TokKind::Ident
                && &source[tok.start..tok.end] == "unsafe"
                && self.tokens.get(idx + 1).map(|t| t.kind) == Some(TokKind::OpenBrace)
                && let Some(close) = self.tokens[idx + 1].pair
            {
                out.push((idx, idx + 1, close));
            }
        }
        out
    }

    /// Detects multi-line or single-line `*const ... as *mut` casts in production code via the
    /// token stream, returning 1-based line numbers.
    pub fn find_const_to_mut_casts(&self, source: &str) -> Vec<usize> {
        let mut hits = Vec::new();
        let n = self.tokens.len();
        let mut i = 0usize;
        while i + 2 < n {
            if self.is_in_cfg_test(self.tokens[i].start) {
                i += 1;
                continue;
            }
            if self.tokens[i].kind == TokKind::Punct(b'*')
                && self.tokens[i + 1].kind == TokKind::Ident
                && &source[self.tokens[i + 1].start..self.tokens[i + 1].end] == "const"
            {
                let mut j = i + 2;
                let mut depth = 0usize;
                while j + 2 < n {
                    match self.tokens[j].kind {
                        TokKind::Punct(b';') | TokKind::Punct(b',') if depth == 0 => break,
                        TokKind::OpenBrace | TokKind::OpenParen | TokKind::OpenBracket => {
                            depth += 1;
                        }
                        TokKind::CloseBrace | TokKind::CloseParen | TokKind::CloseBracket => {
                            if depth == 0 {
                                break;
                            }
                            depth -= 1;
                        }
                        TokKind::Ident
                            if &source[self.tokens[j].start..self.tokens[j].end] == "as"
                                && self.tokens[j + 1].kind == TokKind::Punct(b'*')
                                && self.tokens[j + 2].kind == TokKind::Ident
                                && &source[self.tokens[j + 2].start..self.tokens[j + 2].end]
                                    == "mut" =>
                        {
                            hits.push(self.tokens[j].line);
                            break;
                        }
                        _ => {}
                    }
                    j += 1;
                }
            }
            i += 1;
        }
        hits
    }

    /// Detects any bare `as *mut` cast inside production code whose expression statement spans
    /// lines (complementing [`Self::find_const_to_mut_casts`] when the source expression is an
    /// identifier typed `*const T`).
    pub fn find_bare_as_mut_ptr_casts(&self, source: &str) -> Vec<usize> {
        let mut hits = Vec::new();
        let n = self.tokens.len();
        for i in 0..n.saturating_sub(2) {
            if self.is_in_cfg_test(self.tokens[i].start) {
                continue;
            }
            if self.tokens[i].kind == TokKind::Ident
                && &source[self.tokens[i].start..self.tokens[i].end] == "as"
                && self.tokens[i + 1].kind == TokKind::Punct(b'*')
                && self.tokens[i + 2].kind == TokKind::Ident
                && &source[self.tokens[i + 2].start..self.tokens[i + 2].end] == "mut"
            {
                hits.push(self.tokens[i].line);
            }
        }
        hits
    }

    /// Scans doc comments (`///` and `//!`) in `source` for bare ```` ```compile_fail ```` code
    /// fences lacking an explicit compiler error code (e.g. `,E0277`). Returns 1-based line
    /// numbers of offending fence openings.
    pub fn find_bare_compile_fail_doctests(source: &str) -> Vec<usize> {
        let mut hits = Vec::new();
        let mut in_fence = false;
        for (idx, raw_line) in source.lines().enumerate() {
            let trimmed = raw_line.trim_start();
            let doc_body = if let Some(rest) = trimmed.strip_prefix("///") {
                rest.trim_start()
            } else if let Some(rest) = trimmed.strip_prefix("//!") {
                rest.trim_start()
            } else {
                in_fence = false;
                continue;
            };
            if let Some(after_ticks) = doc_body.strip_prefix("```") {
                if in_fence {
                    in_fence = false;
                } else {
                    in_fence = true;
                    let info = after_ticks.trim();
                    let tags: Vec<&str> = info
                        .split([',', ' ', '\t'])
                        .filter(|s| !s.is_empty())
                        .collect();
                    let has_compile_fail = tags.contains(&"compile_fail");
                    let has_error_code = tags.iter().any(|t| {
                        t.starts_with('E')
                            && t.len() == 5
                            && t[1..].bytes().all(|b| b.is_ascii_digit())
                    });
                    if has_compile_fail && !has_error_code {
                        hits.push(idx + 1);
                    }
                }
            }
        }
        hits
    }
}
