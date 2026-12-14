// name: xtask/src/scanner/rust_lex.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-dependency Rust lexical scanner, `#[cfg(test)]` splitter, attribute iterator, and
//! production `enum` / `extern "C" fn` item extractors.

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

/// Splits a `snake_case` or `CamelCase` identifier into lowercase semantic words.
pub fn split_ident_tokens(ident: &str) -> BTreeSet<String> {
    let mut words = BTreeSet::new();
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
                words.insert(seg[start..i].to_ascii_lowercase());
            } else if bytes[i].is_ascii_uppercase() {
                let start = i;
                if i + 1 < n && bytes[i + 1].is_ascii_uppercase() {
                    while i < n && bytes[i].is_ascii_uppercase() {
                        if i + 1 < n && bytes[i + 1].is_ascii_lowercase() {
                            break;
                        }
                        i += 1;
                    }
                    words.insert(seg[start..i].to_ascii_lowercase());
                } else {
                    i += 1;
                    while i < n && bytes[i].is_ascii_lowercase() {
                        i += 1;
                    }
                    words.insert(seg[start..i].to_ascii_lowercase());
                }
            } else if bytes[i].is_ascii_lowercase() {
                let start = i;
                while i < n && bytes[i].is_ascii_lowercase() {
                    i += 1;
                }
                words.insert(seg[start..i].to_ascii_lowercase());
            } else {
                i += 1;
            }
        }
    }
    words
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

/// Replaces Rust outer (`#[...]`) and inner (`#![...]`) attributes with spaces while preserving
/// exact 1-based line numbers. Assumes comments and string literals have already been stripped.
pub fn strip_attributes_preserve_lines(code_only: &str) -> String {
    let bytes = code_only.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;

    while i < n {
        if bytes[i] == b'#' {
            let mut j = i + 1;
            if j < n && bytes[j] == b'!' {
                j += 1;
            }
            while j < n && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < n && bytes[j] == b'[' {
                let mut depth = 0usize;
                let mut k = i;
                while k < n {
                    let b = bytes[k];
                    if b == b'\n' {
                        out.push('\n');
                    } else {
                        out.push(' ');
                    }
                    if b == b'[' {
                        depth += 1;
                    } else if b == b']' {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            k += 1;
                            break;
                        }
                    }
                    k += 1;
                }
                i = k;
                continue;
            }
        }
        let ch = code_only[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Returns 0-based line indices belonging exclusively to `#[cfg(test)]` items (only lines whose
/// entire non-whitespace content falls inside an exact [`super::rust_ir::RustIr`] `#[cfg(test)]`
/// byte span are excluded; trailing production code on the closing line is preserved).
pub fn find_cfg_test_module_lines(lines: &[&str]) -> BTreeSet<usize> {
    if lines.is_empty()
        || !lines
            .iter()
            .any(|line| line.contains("cfg") && line.contains("test"))
    {
        return BTreeSet::new();
    }
    let joined = lines.join("\n");
    let ir = super::rust_ir::RustIr::parse(&joined);
    if ir.cfg_test_spans.is_empty() {
        return BTreeSet::new();
    }
    let blanked = ir.blank_cfg_test_exact(&joined);
    let mut excluded = BTreeSet::new();
    for (idx, (orig, masked)) in lines.iter().zip(blanked.split('\n')).enumerate() {
        if masked.trim().is_empty()
            && (!orig.trim().is_empty() || is_line_inside_spans(&joined, idx, &ir.cfg_test_spans))
        {
            excluded.insert(idx);
        }
    }
    excluded
}

fn is_line_inside_spans(joined: &str, target_line_idx: usize, spans: &[(usize, usize)]) -> bool {
    let mut offset = 0usize;
    for (idx, line) in joined.split('\n').enumerate() {
        if idx == target_line_idx {
            return spans.iter().any(|&(s, e)| offset >= s && offset < e);
        }
        offset += line.len() + 1;
    }
    false
}

/// Returns `(1-based lineno, line)` pairs excluding `#[cfg(test)]` blocks.
pub fn strip_cfg_test_tail<'a>(lines: &[&'a str]) -> Vec<(usize, &'a str)> {
    let excluded = find_cfg_test_module_lines(lines);
    lines
        .iter()
        .enumerate()
        .filter(|(idx, _)| !excluded.contains(idx))
        .map(|(idx, &line)| (idx + 1, line))
        .collect()
}

/// Replaces exact `#[cfg(test)]` byte spans with ASCII spaces while preserving 1-based line
/// numbers and keeping any trailing production code on the closing `}` / `;` line intact.
pub fn blank_cfg_test_modules(source: &str) -> String {
    if !source.contains("cfg") || !source.contains("test") {
        return source.to_string();
    }
    let ir = super::rust_ir::RustIr::parse(source);
    ir.blank_cfg_test_exact(source)
}

/// Strips `#[cfg(test)]` items (exact byte ranges), comments, and string/char literals via
/// [`super::rust_ir::RustIr`] while preserving 1-based line numbers and byte offsets.
pub fn extract_non_test_code(source: &str) -> String {
    let ir = super::rust_ir::RustIr::parse(source);
    ir.render_code_preserve_lines(source, false, false, true)
}

/// Strips comments and string/char literals via [`super::rust_ir::RustIr`] while preserving
/// `#[cfg(test)]` modules and 1-based line numbers.
pub fn strip_comments_and_literals_preserve_tests(source: &str) -> String {
    let ir = super::rust_ir::RustIr::parse(source);
    ir.render_code_preserve_lines(source, true, false, true)
}

/// Extracts ONLY test-module code (`#[cfg(test)]` spans) from `source` via
/// [`super::rust_ir::RustIr`], stripping comments and string/char literals while preserving lines.
pub fn extract_test_only_code(source: &str) -> String {
    if !source.contains("cfg") || !source.contains("test") {
        return String::new();
    }
    let ir = super::rust_ir::RustIr::parse(source);
    ir.render_test_only_code(source)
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

/// Extracts all inner (`#![...]`) and outer (`#[...]`) attribute blocks from stripped Rust code,
/// returning `(byte_offset, is_inner, whitespace_free_bracket_text)`.
pub fn iter_all_attributes(code: &str) -> Vec<(usize, bool, String)> {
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
                let mut depth = 0usize;
                let mut k = j;
                while k < n {
                    if bytes[k] == b'[' {
                        depth += 1;
                    } else if bytes[k] == b']' {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            k += 1;
                            break;
                        }
                    }
                    k += 1;
                }
                let compact: String = code[j..k]
                    .chars()
                    .filter(|c| !c.is_ascii_whitespace())
                    .collect();
                out.push((i, is_inner, compact));
                i = k;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Extracts all top-level variant names of `pub enum <enum_name> { ... }` from production Rust
/// source, skipping comments, literals, attributes, and nested struct/tuple payloads.
pub fn parse_rust_enum_variants(source: &str, enum_name: &str) -> Result<Vec<String>, String> {
    let code = strip_attributes_preserve_lines(&extract_non_test_code(source));
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut pos = 0usize;

    while pos < n {
        let Some((ident, next)) = read_ident(&code, pos) else {
            pos += 1;
            continue;
        };
        if ident == "enum" {
            let name_pos = skip_ws(bytes, next);
            if let Some((found, after_name)) = read_ident(&code, name_pos)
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
                            && let Some((vname, after_v)) = read_ident(&code, i)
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

/// Extracts all `pub [unsafe] extern "C" fn <name>(` exported symbol names from non-test Rust
/// source via [`super::rust_ir::RustIr`].
pub fn extract_extern_c_fns(source: &str) -> Vec<String> {
    let ir = super::rust_ir::RustIr::parse(source);
    ir.extract_pub_extern_c_fns(source)
        .into_iter()
        .map(|f| f.name)
        .collect()
}
