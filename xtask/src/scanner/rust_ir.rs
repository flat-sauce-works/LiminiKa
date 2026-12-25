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

/// Extracted production `extern crate <name> [as <alias>];` declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternCrateEntry {
    /// 1-based line number of the `extern` keyword.
    pub line: usize,
    /// Normalized crate identifier (with any `r#` prefix stripped).
    pub crate_name: String,
    /// Optional normalized alias identifier.
    pub alias: Option<String>,
}

/// Extracted Rust outer (`#[...]`) or inner (`#![...]`) attribute span from [`RustIr`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttrSpan {
    /// Inclusive byte offset of `#`.
    pub start_byte: usize,
    /// Exclusive byte offset after closing `]`.
    pub end_byte: usize,
    /// 1-based line number of `#`.
    pub line: usize,
    /// `true` for inner attributes (`#![...]`), `false` for outer attributes (`#[...]`).
    pub is_inner: bool,
    /// Whitespace-free bracket text `[...]` (with `r#` prefixes normalized).
    pub compact: String,
    /// `true` when this attribute lies inside a `#[cfg(test)]` span.
    pub in_cfg_test: bool,
}

/// Extracted production `struct` or `enum` definition for transitive type-closure audits (`EA-04`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeDefSpan {
    /// Normalized type identifier.
    pub name: String,
    /// 1-based line number of `struct` or `enum`.
    pub line: usize,
    /// `true` for `enum`, `false` for `struct`.
    pub is_enum: bool,
    /// `true` when preceded by `pub` (including `pub(...)`).
    pub is_pub: bool,
    /// `true` strictly when preceded by unrestricted `pub` (not `pub(crate)` / `pub(super)`).
    pub is_unrestricted_pub: bool,
    /// `true` when carrying an attached `#[non_exhaustive]` outer attribute.
    pub has_non_exhaustive: bool,
    /// Short trait names extracted from attached `#[derive(...)]` and `#[cfg_attr(..., derive(...))]`.
    pub derives: Vec<String>,
    /// Opening delimiter token index (`{` or `(`) when a body exists.
    pub body_open_tok: Option<usize>,
    /// Closing delimiter token index (`}` or `)`) when a body exists.
    pub body_close_tok: Option<usize>,
    /// Normalized type identifiers referenced inside the body `(1-based line, ident)`.
    pub body_type_idents: Vec<(usize, String)>,
}

/// Extracted `extern "C"` / `"C-unwind"` exported function definition in production code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternCFnSpan {
    /// Exported function name.
    pub name: String,
    /// 1-based line number of the `extern` keyword.
    pub line: usize,
    /// `true` when declared `unsafe extern`.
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
    /// `true` when the file declares a leading top-level `#![cfg(test)]` inner attribute
    /// strictly before the first non-inner-attribute item (single SSOT shared by all gates and
    /// `prod_loc` aggregations; strictly equivalent to inline `#[cfg(test)] mod tests`).
    pub is_file_cfg_test: bool,
    /// Exact byte ranges `[start, end)` belonging exclusively to `#[cfg(test)]` items (or
    /// `[(0, source.len())]` when [`Self::is_file_cfg_test`] is `true`).
    pub cfg_test_spans: Vec<(usize, usize)>,
    /// Fail-closed lexical or delimiter-balance errors detected during parsing.
    pub parse_errors: Vec<IrError>,
}

#[inline]
fn tok_leaf(kind: TokKind, start: usize, end: usize, line: usize) -> Token {
    Token {
        kind,
        start,
        end,
        line,
        pair: None,
    }
}

#[inline]
fn copy_tok_bytes(src_bytes: &[u8], out: &mut [u8], tok: Token) {
    let start =
        if tok.kind == TokKind::Ident && src_bytes.get(tok.start..tok.start + 2) == Some(b"r#") {
            tok.start + 2
        } else {
            tok.start
        };
    let end = tok.end.min(src_bytes.len());
    for pos in start..end {
        if src_bytes[pos] != b'\n' {
            out[pos] = src_bytes[pos];
        }
    }
}

#[inline]
fn newline_blank_buf(src_bytes: &[u8]) -> Vec<u8> {
    src_bytes
        .iter()
        .map(|&b| if b == b'\n' { b'\n' } else { b' ' })
        .collect()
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

#[inline]
fn norm_ident_slice(tok: Token, src: &str) -> &str {
    let raw = &src[tok.start..tok.end];
    if tok.kind == TokKind::Ident {
        raw.strip_prefix("r#").unwrap_or(raw)
    } else {
        raw
    }
}

fn is_top_level_file_cfg_test(tokens: &[Token], src: &str) -> bool {
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i].kind == TokKind::Punct(b'#')
            && tokens.get(i + 1).map(|t| t.kind) == Some(TokKind::Punct(b'!'))
            && tokens.get(i + 2).map(|t| t.kind) == Some(TokKind::OpenBracket)
            && let Some(close) = tokens[i + 2].pair
        {
            if close == i + 7 {
                let t_cfg = tokens[i + 3];
                let t_lp = tokens[i + 4];
                let t_test = tokens[i + 5];
                let t_rp = tokens[i + 6];
                if t_cfg.kind == TokKind::Ident
                    && norm_ident_slice(t_cfg, src) == "cfg"
                    && t_lp.kind == TokKind::OpenParen
                    && t_test.kind == TokKind::Ident
                    && norm_ident_slice(t_test, src) == "test"
                    && t_rp.kind == TokKind::CloseParen
                {
                    return true;
                }
            }
            i = close + 1;
            continue;
        }
        break;
    }
    false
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
        && norm_ident_slice(*t_cfg, src) == "cfg"
        && t_lp.kind == TokKind::OpenParen
        && t_test.kind == TokKind::Ident
        && norm_ident_slice(*t_test, src) == "test"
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
    let first_kw = tokens
        .get(kw_idx)
        .filter(|t| t.kind == TokKind::Ident)
        .map(|t| &src[t.start..t.end]);
    let is_item_keyword = matches!(
        first_kw,
        Some(
            "fn" | "mod"
                | "struct"
                | "enum"
                | "trait"
                | "impl"
                | "use"
                | "const"
                | "static"
                | "type"
                | "extern"
                | "macro_rules"
                | "unsafe"
                | "async"
        )
    );
    let terminates_with_semi = match first_kw {
        Some("use" | "static" | "type") => true,
        Some("const") => {
            let next_kw = tokens
                .get(kw_idx + 1)
                .filter(|t| t.kind == TokKind::Ident)
                .map(|t| &src[t.start..t.end]);
            !matches!(next_kw, Some("fn" | "unsafe"))
        }
        Some("extern") => {
            let next_kw = tokens
                .get(kw_idx + 1)
                .filter(|t| t.kind == TokKind::Ident)
                .map(|t| &src[t.start..t.end]);
            matches!(next_kw, Some("crate"))
        }
        _ => false,
    };

    if is_item_keyword {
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
                TokKind::CloseBrace | TokKind::CloseParen | TokKind::CloseBracket => {
                    return None;
                }
                _ => idx += 1,
            }
        }
        return None;
    }

    // Non-item-keyword target (struct field, enum variant, match arm, statement, block, or expr):
    // never cross an enclosing closing delimiter (`}`, `)`, `]`) and stop on top-level `,` or `;`.
    if tokens.get(idx).map(|t| t.kind) == Some(TokKind::OpenBrace) {
        return tokens[idx].pair;
    }
    let mut angle_depth = 0usize;
    let mut saw_fat_arrow = false;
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
                if saw_fat_arrow {
                    if tokens.get(close + 1).map(|t| t.kind) == Some(TokKind::Punct(b',')) {
                        return Some(close + 1);
                    }
                    return Some(close);
                }
                idx = close + 1;
            }
            TokKind::Punct(b'<') => {
                angle_depth += 1;
                idx += 1;
            }
            TokKind::Punct(b'>') => {
                let is_arrow = idx > start_idx
                    && matches!(
                        tokens[idx - 1].kind,
                        TokKind::Punct(b'=') | TokKind::Punct(b'-')
                    );
                if is_arrow {
                    if tokens[idx - 1].kind == TokKind::Punct(b'=') {
                        saw_fat_arrow = true;
                    }
                } else {
                    angle_depth = angle_depth.saturating_sub(1);
                }
                idx += 1;
            }
            TokKind::Punct(b';') if angle_depth == 0 => {
                return Some(idx);
            }
            TokKind::Punct(b',') if angle_depth == 0 => {
                return Some(idx);
            }
            TokKind::CloseBrace | TokKind::CloseParen | TokKind::CloseBracket => {
                return (idx > start_idx).then_some(idx - 1);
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
                tokens.push(tok_leaf(TokKind::StrLit, start_off, j, start_line));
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
                tokens.push(tok_leaf(TokKind::StrLit, start_off, j, start_line));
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
                    tokens.push(tok_leaf(TokKind::CharLit, start_off, end_pos, start_line));
                    i = end_pos;
                    continue;
                }
                if b == b'\'' && q + 1 < n && is_ident_start(bytes[q + 1]) {
                    let mut j = q + 2;
                    while j < n && is_ident_cont(bytes[j]) {
                        j += 1;
                    }
                    tokens.push(tok_leaf(TokKind::Lifetime, start_off, j, start_line));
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
                tokens.push(tok_leaf(TokKind::Ident, start_off, j, line));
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
                tokens.push(tok_leaf(TokKind::Ident, start_off, j, line));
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
                tokens.push(tok_leaf(TokKind::Number, start_off, j, line));
                i = j;
                continue;
            }
            // Double colon `::`
            if b == b':' && i + 1 < n && bytes[i + 1] == b':' {
                tokens.push(tok_leaf(TokKind::DoubleColon, i, i + 2, line));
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
                    tokens.push(tok_leaf(kind, i, i + 1, line));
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
                            tokens.push(tok_leaf(kind, i, i + 1, line));
                        }
                        None => {
                            errors.push(IrError {
                                line,
                                byte_offset: i,
                                message: format!("unexpected unmatched closing `{}`", b as char),
                            });
                            tokens.push(tok_leaf(kind, i, i + 1, line));
                        }
                    }
                }
                i += 1;
                continue;
            }
            // Any other ASCII punctuation or non-ASCII UTF-8 char
            let step = source[i..].chars().next().map_or(1, char::len_utf8);
            tokens.push(tok_leaf(TokKind::Punct(b), i, i + step, line));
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

        // Recognize leading top-level `#![cfg(test)]` (single SSOT for sibling test-only files)
        // or locate exact byte spans of `#[cfg(test)]` items (fail-closed if unclosed).
        let is_file_cfg_test = is_top_level_file_cfg_test(&tokens, source);
        let mut cfg_test_spans = Vec::new();
        if is_file_cfg_test {
            if !source.is_empty() {
                cfg_test_spans.push((0, source.len()));
            }
        } else {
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
        }

        Self {
            tokens,
            is_file_cfg_test,
            cfg_test_spans,
            parse_errors: errors,
        }
    }

    /// Returns the normalized text of `tok`, stripping any leading `r#` raw-identifier prefix.
    #[inline]
    pub fn ident_text<'a>(&self, tok: Token, source: &'a str) -> &'a str {
        norm_ident_slice(tok, source)
    }

    /// Returns `true` when `byte_offset` lies inside a `#![cfg(test)]` file or any `#[cfg(test)]`
    /// item span.
    #[inline]
    pub fn is_in_cfg_test(&self, byte_offset: usize) -> bool {
        self.is_file_cfg_test
            || self
                .cfg_test_spans
                .iter()
                .any(|&(s, e)| byte_offset >= s && byte_offset < e)
    }

    /// Reconstructs comment-stripped Rust code directly from [`Self::tokens`], preserving exact
    /// byte offsets and 1-based line numbers while selectively excluding `#[cfg(test)]` spans,
    /// string/char literals, and attributes (`#[...]` / `#![...]`). Raw identifier `r#` prefixes
    /// are blanked to ASCII spaces so downstream identifier matchers see normalized names.
    pub fn render_code_preserve_lines(
        &self,
        source: &str,
        include_cfg_test: bool,
        include_literals: bool,
        include_attrs: bool,
    ) -> String {
        let src_bytes = source.as_bytes();
        let mut out = newline_blank_buf(src_bytes);
        let n = self.tokens.len();
        let mut i = 0usize;
        while i < n {
            let tok = self.tokens[i];
            if !include_cfg_test && self.is_in_cfg_test(tok.start) {
                i += 1;
                continue;
            }
            if !include_attrs && tok.kind == TokKind::Punct(b'#') {
                let bracket_idx =
                    if self.tokens.get(i + 1).map(|t| t.kind) == Some(TokKind::Punct(b'!')) {
                        i + 2
                    } else {
                        i + 1
                    };
                if self.tokens.get(bracket_idx).map(|t| t.kind) == Some(TokKind::OpenBracket)
                    && let Some(close) = self.tokens[bracket_idx].pair
                {
                    i = close + 1;
                    continue;
                }
            }
            if !include_literals && matches!(tok.kind, TokKind::StrLit | TokKind::CharLit) {
                i += 1;
                continue;
            }
            copy_tok_bytes(src_bytes, &mut out, tok);
            i += 1;
        }
        String::from_utf8(out).unwrap_or_default()
    }

    /// Reconstructs ONLY `#[cfg(test)]` code from [`Self::tokens`], stripping comments and
    /// string/char literals while preserving exact byte offsets and line numbers.
    pub fn render_test_only_code(&self, source: &str) -> String {
        if self.cfg_test_spans.is_empty() {
            return String::new();
        }
        let src_bytes = source.as_bytes();
        let mut out = newline_blank_buf(src_bytes);
        for &tok in &self.tokens {
            if self.is_in_cfg_test(tok.start)
                && !matches!(tok.kind, TokKind::StrLit | TokKind::CharLit)
            {
                copy_tok_bytes(src_bytes, &mut out, tok);
            }
        }
        String::from_utf8(out).unwrap_or_default()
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

    /// Extracts all outer (`#[...]`) and inner (`#![...]`) attributes from the parsed token stream.
    pub fn iter_attributes(&self, source: &str, include_cfg_test: bool) -> Vec<AttrSpan> {
        let mut out = Vec::new();
        let n = self.tokens.len();
        let mut i = 0usize;
        while i < n {
            let tok = self.tokens[i];
            let in_test = self.is_in_cfg_test(tok.start);
            if !include_cfg_test && in_test {
                i += 1;
                continue;
            }
            if tok.kind == TokKind::Punct(b'#') {
                let (is_inner, bracket_idx) =
                    if self.tokens.get(i + 1).map(|t| t.kind) == Some(TokKind::Punct(b'!')) {
                        (true, i + 2)
                    } else {
                        (false, i + 1)
                    };
                if self.tokens.get(bracket_idx).map(|t| t.kind) == Some(TokKind::OpenBracket)
                    && let Some(close) = self.tokens[bracket_idx].pair
                {
                    let mut compact = String::new();
                    for t in &self.tokens[bracket_idx..=close] {
                        compact.push_str(self.ident_text(*t, source));
                    }
                    out.push(AttrSpan {
                        start_byte: tok.start,
                        end_byte: self.tokens[close].end,
                        line: tok.line,
                        is_inner,
                        compact,
                        in_cfg_test: in_test,
                    });
                    i = close + 1;
                    continue;
                }
            }
            i += 1;
        }
        out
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
                let mut compact = String::new();
                for t in &self.tokens[i + 2..=close] {
                    compact.push_str(self.ident_text(*t, source));
                }
                out.push((self.tokens[i].line, compact));
                i = close + 1;
                continue;
            }
            break;
        }
        out
    }

    /// Extracts all production `extern crate <name> [as <alias>];` declarations.
    pub fn extract_prod_extern_crate_aliases(&self, source: &str) -> Vec<ExternCrateEntry> {
        let mut out = Vec::new();
        let n = self.tokens.len();
        let mut i = 0usize;
        while i + 2 < n {
            let tok = self.tokens[i];
            if self.is_in_cfg_test(tok.start) {
                i += 1;
                continue;
            }
            if tok.kind == TokKind::Ident
                && &source[tok.start..tok.end] == "extern"
                && self.tokens[i + 1].kind == TokKind::Ident
                && &source[self.tokens[i + 1].start..self.tokens[i + 1].end] == "crate"
                && self.tokens[i + 2].kind == TokKind::Ident
            {
                let crate_name = self.ident_text(self.tokens[i + 2], source).to_string();
                let mut alias = None;
                if i + 4 < n
                    && self.tokens[i + 3].kind == TokKind::Ident
                    && &source[self.tokens[i + 3].start..self.tokens[i + 3].end] == "as"
                    && self.tokens[i + 4].kind == TokKind::Ident
                {
                    alias = Some(self.ident_text(self.tokens[i + 4], source).to_string());
                }
                out.push(ExternCrateEntry {
                    line: tok.line,
                    crate_name,
                    alias,
                });
            }
            i += 1;
        }
        out
    }

    /// Extracts all production macro invocations `<ident>!` (returning `(1-based line, norm_ident)`).
    pub fn extract_prod_macro_calls(&self, source: &str) -> Vec<(usize, String)> {
        let mut out = Vec::new();
        let n = self.tokens.len();
        for i in 0..n.saturating_sub(1) {
            let tok = self.tokens[i];
            if self.is_in_cfg_test(tok.start) {
                continue;
            }
            if tok.kind == TokKind::Ident && self.tokens[i + 1].kind == TokKind::Punct(b'!') {
                out.push((tok.line, self.ident_text(tok, source).to_string()));
            }
        }
        out
    }

    /// Extracts production `struct` and `enum` definitions with attached `derive(...)` traits
    /// (including `cfg_attr(..., derive(...))`) and normalized body type identifiers (`EA-04`).
    pub fn extract_prod_type_defs(&self, source: &str) -> Vec<TypeDefSpan> {
        let mut out = Vec::new();
        let attrs = self.iter_attributes(source, false);
        let n = self.tokens.len();
        let mut i = 0usize;
        while i + 1 < n {
            let tok = self.tokens[i];
            if self.is_in_cfg_test(tok.start) {
                i += 1;
                continue;
            }
            if tok.kind == TokKind::Ident
                && matches!(&source[tok.start..tok.end], "struct" | "enum")
                && self.tokens[i + 1].kind == TokKind::Ident
            {
                let is_enum = &source[tok.start..tok.end] == "enum";
                let name = self.ident_text(self.tokens[i + 1], source).to_string();
                let line = tok.line;
                let mut is_pub = false;
                let mut is_unrestricted_pub = false;
                let mut header_start_byte = tok.start;
                if i >= 1 {
                    let prev = self.tokens[i - 1];
                    if prev.kind == TokKind::Ident && &source[prev.start..prev.end] == "pub" {
                        is_pub = true;
                        is_unrestricted_pub = true;
                        header_start_byte = prev.start;
                    } else if prev.kind == TokKind::CloseParen
                        && let Some(open_p) = prev.pair
                        && open_p >= 1
                        && self.tokens[open_p - 1].kind == TokKind::Ident
                        && &source[self.tokens[open_p - 1].start..self.tokens[open_p - 1].end]
                            == "pub"
                    {
                        is_pub = true;
                        header_start_byte = self.tokens[open_p - 1].start;
                    }
                }
                // Walk backwards across consecutive outer attributes immediately before the item.
                let mut attr_floor = header_start_byte;
                let mut derives = Vec::new();
                let mut has_non_exhaustive = false;
                for attr in attrs.iter().rev() {
                    if attr.is_inner || attr.end_byte > attr_floor {
                        continue;
                    }
                    let between = &source[attr.end_byte..attr_floor];
                    let only_ws_or_comments = between.lines().all(|l| {
                        let t = l.trim();
                        t.is_empty() || t.starts_with("//")
                    });
                    if !only_ws_or_comments {
                        break;
                    }
                    attr_floor = attr.start_byte;
                    if attr.compact == "[non_exhaustive]" {
                        has_non_exhaustive = true;
                    }
                    collect_derives_from_compact_attr(&attr.compact, &mut derives);
                }

                // Locate body `{ ... }` or `(...)` or `;`.
                let mut k = i + 2;
                let mut angle = 0usize;
                let mut body_open_tok = None;
                let mut body_close_tok = None;
                while k < n {
                    match self.tokens[k].kind {
                        TokKind::Punct(b'<') => angle += 1,
                        TokKind::Punct(b'>') => angle = angle.saturating_sub(1),
                        TokKind::OpenBrace | TokKind::OpenParen if angle == 0 => {
                            if let Some(close) = self.tokens[k].pair {
                                body_open_tok = Some(k);
                                body_close_tok = Some(close);
                                i = close;
                            }
                            break;
                        }
                        TokKind::Punct(b';') if angle == 0 => {
                            i = k;
                            break;
                        }
                        _ => {}
                    }
                    k += 1;
                }

                let mut body_type_idents = Vec::new();
                if let (Some(bo), Some(bc)) = (body_open_tok, body_close_tok) {
                    let mut ti = bo + 1;
                    while ti < bc {
                        let bt = self.tokens[ti];
                        if bt.kind == TokKind::Punct(b'#')
                            && self.tokens.get(ti + 1).map(|t| t.kind) == Some(TokKind::OpenBracket)
                            && let Some(ac) = self.tokens[ti + 1].pair
                        {
                            ti = ac + 1;
                            continue;
                        }
                        if bt.kind == TokKind::Ident {
                            body_type_idents
                                .push((bt.line, self.ident_text(bt, source).to_string()));
                        }
                        ti += 1;
                    }
                }
                out.push(TypeDefSpan {
                    name,
                    line,
                    is_enum,
                    is_pub,
                    is_unrestricted_pub,
                    has_non_exhaustive,
                    derives,
                    body_open_tok,
                    body_close_tok,
                    body_type_idents,
                });
            }
            i += 1;
        }
        out
    }

    /// Extracts ordered named field identifiers from a production `struct <struct_name> { ... }`
    /// definition (skipping outer attributes and visibility qualifiers).
    pub fn extract_struct_field_names(
        &self,
        source: &str,
        struct_name: &str,
    ) -> Option<Vec<String>> {
        let def = self
            .extract_prod_type_defs(source)
            .into_iter()
            .find(|d| !d.is_enum && d.name == struct_name)?;
        let (bo, bc) = (def.body_open_tok?, def.body_close_tok?);
        if self.tokens[bo].kind != TokKind::OpenBrace {
            return Some(Vec::new());
        }
        let mut fields = Vec::new();
        let mut i = bo + 1;
        let mut expect_field_name = true;
        while i < bc {
            let tok = self.tokens[i];
            if tok.kind == TokKind::Punct(b'#')
                && self.tokens.get(i + 1).map(|t| t.kind) == Some(TokKind::OpenBracket)
                && let Some(ac) = self.tokens[i + 1].pair
            {
                i = ac + 1;
                continue;
            }
            if expect_field_name {
                if tok.kind == TokKind::Ident {
                    let txt = self.ident_text(tok, source);
                    if txt == "pub" {
                        i += 1;
                        if i < bc
                            && self.tokens[i].kind == TokKind::OpenParen
                            && let Some(cp) = self.tokens[i].pair
                        {
                            i = cp + 1;
                        }
                        continue;
                    }
                    if i + 1 < bc && self.tokens[i + 1].kind == TokKind::Punct(b':') {
                        fields.push(txt.to_string());
                        expect_field_name = false;
                        i += 2;
                        continue;
                    }
                }
            } else {
                match tok.kind {
                    TokKind::OpenParen | TokKind::OpenBracket | TokKind::OpenBrace => {
                        i = tok.pair.map_or(i + 1, |c| c + 1);
                        continue;
                    }
                    TokKind::Punct(b',') => expect_field_name = true,
                    _ => {}
                }
            }
            i += 1;
        }
        Some(fields)
    }

    /// Extracts all flattened `use` paths from `source`, optionally including `#[cfg(test)]`
    /// regions, expanding nested `{ ... }` trees and preserving `*` wildcards and `as` aliases.
    pub fn extract_use_paths(&self, source: &str, include_tests: bool) -> Vec<UsePathEntry> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < self.tokens.len() {
            let tok = self.tokens[i];
            if !include_tests && self.is_in_cfg_test(tok.start) {
                i += 1;
                continue;
            }
            if tok.kind == TokKind::Ident && &source[tok.start..tok.end] == "use" {
                let prev_is_path_or_plus = i > 0
                    && matches!(
                        self.tokens[i - 1].kind,
                        TokKind::Punct(b'.') | TokKind::DoubleColon | TokKind::Punct(b'+')
                    );
                let next_is_generic_capture = self
                    .tokens
                    .get(i + 1)
                    .is_some_and(|t| t.kind == TokKind::Punct(b'<'));
                if prev_is_path_or_plus || next_is_generic_capture {
                    i += 1;
                    continue;
                }
                let mut end = i + 1;
                while end < self.tokens.len() {
                    match self.tokens[end].kind {
                        TokKind::OpenBrace | TokKind::OpenParen | TokKind::OpenBracket => {
                            end = self.tokens[end].pair.map_or(end + 1, |p| p + 1);
                        }
                        TokKind::Punct(b';') | TokKind::CloseBrace => break,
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

    /// Extracts all flattened `use` paths from production (non-`#[cfg(test)]`) code.
    pub fn extract_prod_use_paths(&self, source: &str) -> Vec<UsePathEntry> {
        self.extract_use_paths(source, false)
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
                    let seg = self.ident_text(self.tokens[pos], source);
                    let seg_line = self.tokens[pos].line;
                    if seg == "as" && &source[self.tokens[pos].start..self.tokens[pos].end] == "as"
                    {
                        let alias = self.tokens.get(pos + 1).and_then(|t| {
                            (t.kind == TokKind::Ident)
                                .then(|| self.ident_text(*t, source).to_string())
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

    /// Extracts all production exported `extern "C"` / `"C-unwind"` function spans (both `pub`
    /// and `#[no_mangle]` / `#[unsafe(no_mangle)]` items).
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
                let mut is_exported = false;
                let mut is_unsafe = false;
                let mut head_idx = i;
                if i >= 1
                    && self.tokens[i - 1].kind == TokKind::Ident
                    && &source[self.tokens[i - 1].start..self.tokens[i - 1].end] == "unsafe"
                {
                    is_unsafe = true;
                    head_idx = i - 1;
                }
                if head_idx >= 1
                    && self.tokens[head_idx - 1].kind == TokKind::Ident
                    && &source[self.tokens[head_idx - 1].start..self.tokens[head_idx - 1].end]
                        == "pub"
                {
                    is_exported = true;
                    head_idx -= 1;
                }
                // Also recognize `#[no_mangle]` / `#[unsafe(no_mangle)]` on non-pub `extern "C" fn`.
                if !is_exported
                    && head_idx >= 1
                    && self.tokens[head_idx - 1].kind == TokKind::CloseBracket
                {
                    let mut cur = head_idx;
                    while cur >= 2
                        && self.tokens[cur - 1].kind == TokKind::CloseBracket
                        && let Some(open_b) = self.tokens[cur - 1].pair
                        && open_b >= 1
                        && self.tokens[open_b - 1].kind == TokKind::Punct(b'#')
                    {
                        let mut compact = String::new();
                        for t in &self.tokens[open_b..cur] {
                            compact.push_str(self.ident_text(*t, source));
                        }
                        if compact.contains("no_mangle") {
                            is_exported = true;
                            break;
                        }
                        cur = open_b - 1;
                    }
                }
                let abi_is_c = i + 1 < n
                    && self.tokens[i + 1].kind == TokKind::StrLit
                    && matches!(
                        &source[self.tokens[i + 1].start..self.tokens[i + 1].end],
                        "\"C\"" | "\"C-unwind\""
                    );
                if is_exported
                    && abi_is_c
                    && i + 3 < n
                    && self.tokens[i + 2].kind == TokKind::Ident
                    && &source[self.tokens[i + 2].start..self.tokens[i + 2].end] == "fn"
                    && self.tokens[i + 3].kind == TokKind::Ident
                {
                    let name = self.ident_text(self.tokens[i + 3], source).to_string();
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

    /// Extracts all `std::<sub>[::leaf]` references across both brace-expanded `use` items and
    /// inline token paths (normalized across `r#` raw identifiers), optionally including test code.
    pub fn iter_std_cap_refs(
        &self,
        source: &str,
        include_tests: bool,
    ) -> Vec<(usize, String, Option<String>, bool)> {
        let mut out = Vec::new();
        for entry in self.extract_use_paths(source, include_tests) {
            if entry.segments.first().map(String::as_str) == Some("std")
                && let Some(sub) = entry.segments.get(1)
            {
                let leaf = entry.segments.get(2).cloned();
                out.push((entry.line, sub.clone(), leaf, entry.is_wildcard));
            }
        }
        let n = self.tokens.len();
        for i in 0..n.saturating_sub(2) {
            let tok = self.tokens[i];
            if (!include_tests && self.is_in_cfg_test(tok.start)) || tok.kind != TokKind::Ident {
                continue;
            }
            if self.ident_text(tok, source) != "std" {
                continue;
            }
            if i > 0 && self.tokens[i - 1].kind == TokKind::DoubleColon {
                let prev_is_leading = i == 1
                    || !matches!(
                        self.tokens[i - 2].kind,
                        TokKind::Ident | TokKind::CloseParen | TokKind::CloseBracket
                    );
                if !prev_is_leading {
                    continue;
                }
            }
            if self.tokens[i + 1].kind != TokKind::DoubleColon
                || self.tokens[i + 2].kind != TokKind::Ident
            {
                continue;
            }
            // Braced `use std::<sub>::{...}` groups are already expanded above.
            if i + 4 < n
                && self.tokens[i + 3].kind == TokKind::DoubleColon
                && self.tokens[i + 4].kind == TokKind::OpenBrace
            {
                continue;
            }
            let sub = self.ident_text(self.tokens[i + 2], source).to_string();
            let leaf = if i + 4 < n
                && self.tokens[i + 3].kind == TokKind::DoubleColon
                && self.tokens[i + 4].kind == TokKind::Ident
            {
                Some(self.ident_text(self.tokens[i + 4], source).to_string())
            } else {
                None
            };
            let is_wildcard = i + 4 < n
                && self.tokens[i + 3].kind == TokKind::DoubleColon
                && self.tokens[i + 4].kind == TokKind::Punct(b'*');
            out.push((tok.line, sub, leaf, is_wildcard));
        }
        out
    }

    /// Extracts all production `std::<sub>[::leaf]` references (Shared SSOT for Axiom `EA-01`
    /// and the Static Zero-Use Ratchet).
    pub fn iter_prod_std_cap_refs(
        &self,
        source: &str,
    ) -> Vec<(usize, String, Option<String>, bool)> {
        self.iter_std_cap_refs(source, false)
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

    /// Scans doc comments (`///`, `//!`, `/** ... */`, and `/*! ... */`) in `source` for:
    /// 1. Bare `compile_fail` doctests lacking an explicit rustc error code (`E\d{4}`), and
    /// 2. Disallowed `ignore` or `no_run` doctest fences (3+ backticks or `~~~`).
    ///
    /// Returns `(1-based line number, reason_tag)` pairs.
    pub fn find_disallowed_doctests(source: &str) -> Vec<(usize, &'static str)> {
        let mut hits = Vec::new();
        let mut in_fence: Option<(u8, usize)> = None;
        let mut block_doc_depth = 0usize;

        for (idx, raw_line) in source.lines().enumerate() {
            let trimmed = raw_line.trim_start();
            let doc_body_owned: String;
            let doc_body: &str = if block_doc_depth > 0 {
                let mut body = trimmed;
                if let Some(end_pos) = body.find("*/") {
                    body = &body[..end_pos];
                    block_doc_depth = block_doc_depth.saturating_sub(1);
                }
                body.trim_start_matches('*').trim_start()
            } else if let Some(rest) = trimmed.strip_prefix("///") {
                if rest.starts_with('/') {
                    in_fence = None;
                    continue;
                }
                rest.trim_start()
            } else if let Some(rest) = trimmed.strip_prefix("//!") {
                rest.trim_start()
            } else if let Some(rest) = trimmed
                .strip_prefix("/**")
                .filter(|r| !r.starts_with('*') && !r.starts_with('/'))
                .or_else(|| trimmed.strip_prefix("/*!"))
            {
                if let Some(end_pos) = rest.find("*/") {
                    doc_body_owned = rest[..end_pos].trim().to_string();
                } else {
                    block_doc_depth = 1;
                    doc_body_owned = rest.trim().to_string();
                }
                doc_body_owned.as_str()
            } else {
                in_fence = None;
                continue;
            };

            let fence_char = doc_body.as_bytes().first().copied();
            if let Some(fc @ (b'`' | b'~')) = fence_char {
                let run_len = doc_body.bytes().take_while(|&b| b == fc).count();
                if run_len >= 3 {
                    let after = doc_body[run_len..].trim();
                    if let Some((open_ch, open_len)) = in_fence {
                        if fc == open_ch && run_len >= open_len && after.is_empty() {
                            in_fence = None;
                        }
                    } else {
                        in_fence = Some((fc, run_len));
                        let tags: Vec<&str> = after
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
                            hits.push((idx + 1, "bare_compile_fail"));
                        }
                        if tags.contains(&"ignore") {
                            hits.push((idx + 1, "ignore"));
                        }
                        if tags.contains(&"no_run") {
                            hits.push((idx + 1, "no_run"));
                        }
                    }
                }
            }
        }
        hits
    }
}

fn collect_derives_from_compact_attr(compact: &str, out: &mut Vec<String>) {
    let mut pos = 0usize;
    while let Some(rel) = compact[pos..].find("derive(") {
        let start = pos + rel + "derive(".len();
        let bytes = compact.as_bytes();
        let mut depth = 1usize;
        let mut k = start;
        while k < bytes.len() && depth > 0 {
            match bytes[k] {
                b'(' => depth += 1,
                b')' => depth -= 1,
                _ => {}
            }
            k += 1;
        }
        if depth == 0 {
            let inner = &compact[start..k - 1];
            for item in inner.split(',') {
                let short = item.rsplit("::").next().unwrap_or(item).trim();
                if !short.is_empty() && !out.iter().any(|d| d == short) {
                    out.push(short.to_string());
                }
            }
        }
        pos = k;
    }
}
