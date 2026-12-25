// name: xtask/src/scanner/rust_lex.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-dependency C/C++/`.lmnk` comment & literal strippers and lightweight identifier/attribute
//! helpers. Rust `.rs` files are lexed once via [`super::ParsedRustFile`] cached in
//! [`super::RepoTree`].

use std::collections::BTreeSet;

/// Returns `true` when `b` can start an ASCII Rust identifier.
#[inline]
pub fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

/// Returns `true` when `b` can continue an ASCII Rust identifier.
#[inline]
pub fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Returns the 1-based line number of `byte_offset` inside `text`.
pub fn line_number_at(text: &str, byte_offset: usize) -> usize {
    let end = byte_offset.min(text.len());
    text.as_bytes()[..end]
        .iter()
        .filter(|&&b| b == b'\n')
        .count()
        + 1
}

/// Splits a `snake_case` or `CamelCase` identifier into ordered lowercase semantic word tokens.
pub fn split_ident_tokens_ordered(ident: &str) -> Vec<String> {
    let mut words = Vec::new();
    for seg in ident.split('_') {
        if seg.is_empty() {
            continue;
        }
        let bytes = seg.as_bytes();
        let n = bytes.len();
        let mut i = 0;
        while i < n {
            if bytes[i].is_ascii_digit() {
                let start = i;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                words.push(seg[start..i].to_ascii_lowercase());
            } else if bytes[i].is_ascii_uppercase() {
                let start = i;
                if i + 1 < n && bytes[i + 1].is_ascii_uppercase() {
                    while i < n && bytes[i].is_ascii_uppercase() {
                        if i + 1 < n && bytes[i + 1].is_ascii_lowercase() {
                            break;
                        }
                        i += 1;
                    }
                    words.push(seg[start..i].to_ascii_lowercase());
                } else {
                    i += 1;
                    while i < n && bytes[i].is_ascii_lowercase() {
                        i += 1;
                    }
                    words.push(seg[start..i].to_ascii_lowercase());
                }
            } else if bytes[i].is_ascii_lowercase() {
                let start = i;
                while i < n && bytes[i].is_ascii_lowercase() {
                    i += 1;
                }
                words.push(seg[start..i].to_ascii_lowercase());
            } else {
                i += 1;
            }
        }
    }
    words
}

/// Splits a `snake_case` or `CamelCase` identifier into lowercase semantic words.
pub fn split_ident_tokens(ident: &str) -> BTreeSet<String> {
    split_ident_tokens_ordered(ident).into_iter().collect()
}

/// Advances past a C/C++/`.lmnk` quoted string or character literal (`"..."`, `'...'`),
/// handling escaped quotes (`'\"'`, `'\''`) and escaped backslashes (`'\\'`, `"\\"`) without
/// mis-skipping closing quotes.
fn advance_past_c_like_literal(text: &str, idx: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    if idx >= n {
        return None;
    }
    let ch = bytes[idx];
    if ch == b'"' {
        let mut j = idx + 1;
        while j < n {
            if bytes[j] == b'\\' {
                j = (j + 2).min(n);
            } else if bytes[j] == b'"' {
                return Some(j + 1);
            } else {
                j += 1;
            }
        }
        return Some(n);
    }
    if ch == b'\'' {
        if idx + 2 < n && bytes[idx + 1] == b'\\' {
            // Skip `\` and the escaped byte itself (so `'\\'` and `'\''` close cleanly at the
            // immediately following `'`).
            let mut j = idx + 3;
            while j < n && bytes[j] != b'\n' {
                if bytes[j] == b'\'' {
                    return Some(j + 1);
                }
                j += 1;
            }
        } else if idx + 1 < n
            && let Some(first_char) = text[idx + 1..].chars().next()
            && !matches!(first_char, '\'' | '\\' | '\n' | '\r')
        {
            let after = idx + 1 + first_char.len_utf8();
            if after < n && bytes[after] == b'\'' {
                return Some(after + 1);
            }
        }
    }
    None
}

/// Replaces `//` line comments and nested `/* ... */` block comments with spaces, preserving `\n`.
/// Used for C/C++ headers, C/C++ tests, and `.lmnk` blueprints; Rust `.rs` files should use
/// [`super::rust_ir::RustIr`] cached inside [`super::RepoTree`].
pub fn strip_comments_preserve_lines(text: &str) -> String {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;

    while i < n {
        if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            let nl = text[i + 2..].find('\n').map(|r| i + 2 + r);
            match nl {
                None => {
                    for _ in i..n {
                        out.push(' ');
                    }
                    break;
                }
                Some(j) => {
                    for _ in i..j {
                        out.push(' ');
                    }
                    i = j;
                }
            }
            continue;
        }

        if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            let mut depth = 1usize;
            out.push_str("  ");
            i += 2;
            while i < n && depth > 0 {
                if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    out.push_str("  ");
                    i += 2;
                } else if i + 1 < n && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    out.push_str("  ");
                    i += 2;
                } else if bytes[i] == b'\n' {
                    out.push('\n');
                    i += 1;
                } else {
                    out.push(' ');
                    i += 1;
                }
            }
            continue;
        }

        if let Some(next_i) = advance_past_c_like_literal(text, i) {
            out.push_str(&text[i..next_i]);
            i = next_i;
            continue;
        }

        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Replaces C/C++/`.lmnk` string and char literals with spaces while preserving line numbers.
pub fn strip_literals_preserve_lines(clean_text: &str) -> String {
    let n = clean_text.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;

    while i < n {
        if let Some(next_i) = advance_past_c_like_literal(clean_text, i) {
            let nl_count = clean_text.as_bytes()[i..next_i]
                .iter()
                .filter(|&&b| b == b'\n')
                .count();
            if nl_count > 0 {
                for _ in 0..nl_count {
                    out.push('\n');
                }
            } else {
                out.push(' ');
            }
            i = next_i;
            continue;
        }
        let ch = clean_text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Returns all `(byte_offset, ident)` occurrences in `text`.
pub fn iter_idents(text: &str) -> Vec<(usize, &str)> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if is_ident_start(bytes[i]) {
            let start = i;
            i += 1;
            while i < n && is_ident_cont(bytes[i]) {
                i += 1;
            }
            out.push((start, &text[start..i]));
        } else {
            i += 1;
        }
    }
    out
}

/// Skips ASCII whitespace starting at `idx`.
pub fn skip_ws(bytes: &[u8], mut idx: usize) -> usize {
    while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
        idx += 1;
    }
    idx
}

/// Parses an identifier at `idx`, returning `(ident, next_idx)`.
pub fn read_ident(text: &str, idx: usize) -> Option<(&str, usize)> {
    let bytes = text.as_bytes();
    if idx >= bytes.len() || !is_ident_start(bytes[idx]) {
        return None;
    }
    let mut end = idx + 1;
    while end < bytes.len() && is_ident_cont(bytes[end]) {
        end += 1;
    }
    Some((&text[idx..end], end))
}

/// Skips a balanced delimiter group starting at `bytes[start] == open` (`[`/`]`/`(`/`)`/`{`/`}`),
/// returning the index immediately after the matching `close` (or `bytes.len()` if unclosed).
pub fn skip_balanced_delim(bytes: &[u8], start: usize, open: u8, close: u8) -> usize {
    let mut depth = 0usize;
    let mut j = start;
    while j < bytes.len() {
        if bytes[j] == open {
            depth += 1;
        } else if bytes[j] == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return j + 1;
            }
        }
        j += 1;
    }
    j
}

/// Returns `true` when `code` contains `needle` as a standalone ASCII identifier token.
pub fn contains_exact_ident(code: &str, needle: &str) -> bool {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let m = needle.len();
    if m == 0 || m > n || !is_ident_start(needle.as_bytes()[0]) {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = code[start..].find(needle) {
        let idx = start + rel;
        let prev_ok = idx == 0 || !is_ident_cont(bytes[idx - 1]);
        let after = idx + m;
        let next_ok = after == n || !is_ident_cont(bytes[after]);
        if prev_ok && next_ok {
            return true;
        }
        start = after;
    }
    false
}

/// Extracts all inner (`#![...]`) and outer (`#[...]`) attribute blocks from stripped Rust code,
/// returning `(start_byte, end_byte, is_inner, whitespace_free_bracket_text)`.
pub fn iter_all_attributes_with_spans(code: &str) -> Vec<(usize, usize, bool, String)> {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        if bytes[i] == b'#' {
            let mut j = i + 1;
            let mut is_inner = false;
            if j < n && bytes[j] == b'!' {
                is_inner = true;
                j += 1;
            }
            j = skip_ws(bytes, j);
            if j < n && bytes[j] == b'[' {
                let k = skip_balanced_delim(bytes, j, b'[', b']');
                let compact: String = code[j..k]
                    .chars()
                    .filter(|c| !c.is_ascii_whitespace())
                    .collect();
                out.push((i, k, is_inner, compact));
                i = k;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Extracts all inner (`#![...]`) and outer (`#[...]`) attribute blocks from stripped Rust code,
/// returning `(byte_offset, is_inner, whitespace_free_bracket_text)`.
pub fn iter_all_attributes(code: &str) -> Vec<(usize, bool, String)> {
    iter_all_attributes_with_spans(code)
        .into_iter()
        .map(|(start, _, is_inner, compact)| (start, is_inner, compact))
        .collect()
}

/// Extracts all top-level variant names of `pub enum <enum_name> { ... }` from attribute-free
/// production Rust code (`ParsedRustFile::prod_code_no_attrs`).
pub fn parse_rust_enum_variants_from_code(
    code: &str,
    enum_name: &str,
) -> Result<Vec<String>, String> {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut pos = 0usize;

    while pos < n {
        let Some((ident, next)) = read_ident(code, pos) else {
            pos += 1;
            continue;
        };
        if ident == "enum" {
            let name_pos = skip_ws(bytes, next);
            if let Some((found, after_name)) = read_ident(code, name_pos)
                && found == enum_name
            {
                let mut brace_pos = after_name;
                while brace_pos < n && bytes[brace_pos] != b'{' && bytes[brace_pos] != b';' {
                    brace_pos += 1;
                }
                if brace_pos >= n || bytes[brace_pos] != b'{' {
                    return Err(format!("`enum {enum_name}` missing body `{{ ... }}`"));
                }
                let mut variants = Vec::new();
                let mut i = brace_pos + 1;
                let mut depth = 1usize;
                let mut expect_variant = true;
                while i < n && depth > 0 {
                    let b = bytes[i];
                    if depth == 1 {
                        if b == b'}' {
                            break;
                        }
                        if b == b',' {
                            expect_variant = true;
                            i += 1;
                            continue;
                        }
                        if matches!(b, b'{' | b'(' | b'[') {
                            depth += 1;
                            expect_variant = false;
                            i += 1;
                            continue;
                        }
                        if expect_variant
                            && is_ident_start(b)
                            && let Some((vname, after_v)) = read_ident(code, i)
                        {
                            variants.push(vname.to_string());
                            expect_variant = false;
                            i = after_v;
                            continue;
                        }
                        if b == b'=' {
                            expect_variant = false;
                        }
                        i += 1;
                    } else {
                        if matches!(b, b'{' | b'(' | b'[') {
                            depth += 1;
                        } else if matches!(b, b'}' | b')' | b']') {
                            depth = depth.saturating_sub(1);
                        }
                        i += 1;
                    }
                }
                if variants.is_empty() {
                    return Err(format!("`enum {enum_name}` parsed zero variants"));
                }
                return Ok(variants);
            }
        }
        pos = next;
    }
    Err(format!("missing `pub enum {enum_name}` definition"))
}
