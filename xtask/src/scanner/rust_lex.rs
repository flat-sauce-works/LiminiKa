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

/// If `text[idx..]` starts a string, raw string (`r`, `br`, `cr`), or char literal, returns the
/// byte offset immediately following the literal. Lifetimes (`'a`, `'static`, `'_`) return `None`.
pub fn advance_past_literal(text: &str, idx: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    if idx >= n {
        return None;
    }

    let prev_is_ident = idx > 0 && is_ident_cont(bytes[idx - 1]);
    let ch = bytes[idx];

    if !prev_is_ident {
        let r_idx = if ch == b'r' {
            Some(idx)
        } else if matches!(ch, b'b' | b'c') && idx + 1 < n && bytes[idx + 1] == b'r' {
            Some(idx + 1)
        } else {
            None
        };
        if let Some(ri) = r_idx {
            let mut j = ri + 1;
            let mut hashes = 0usize;
            while j < n && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < n && bytes[j] == b'"' {
                let mut closing = String::with_capacity(1 + hashes);
                closing.push('"');
                for _ in 0..hashes {
                    closing.push('#');
                }
                return match text[j + 1..].find(&closing) {
                    Some(rel) => Some(j + 1 + rel + closing.len()),
                    None => Some(n),
                };
            }
        }
    }

    let str_quote_idx = if ch == b'"' {
        Some(idx)
    } else if !prev_is_ident && matches!(ch, b'b' | b'c') && idx + 1 < n && bytes[idx + 1] == b'"' {
        Some(idx + 1)
    } else {
        None
    };
    if let Some(sq) = str_quote_idx {
        let mut j = sq + 1;
        while j < n {
            if bytes[j] == b'\\' {
                j += 2;
            } else if bytes[j] == b'"' {
                return Some(j + 1);
            } else {
                j += 1;
            }
        }
        return Some(n);
    }

    let char_quote_idx = if ch == b'\'' && !prev_is_ident {
        Some(idx)
    } else if !prev_is_ident && ch == b'b' && idx + 1 < n && bytes[idx + 1] == b'\'' {
        Some(idx + 1)
    } else {
        None
    };
    if let Some(q) = char_quote_idx {
        if q + 1 < n && bytes[q + 1] == b'\\' {
            let mut j = q + 2;
            while j < n {
                if bytes[j] == b'\\' {
                    j += 2;
                } else if bytes[j] == b'\'' {
                    return Some(j + 1);
                } else if bytes[j] == b'\n' {
                    break;
                } else {
                    j += 1;
                }
            }
        } else if q + 1 < n
            && let Some(first_char) = text[q + 1..].chars().next()
            && !matches!(first_char, '\'' | '\\' | '\n' | '\r')
        {
            let after = q + 1 + first_char.len_utf8();
            if after < n && bytes[after] == b'\'' {
                return Some(after + 1);
            }
        }
    }

    None
}

/// Replaces `//` line comments and nested `/* ... */` block comments with spaces, preserving `\n`.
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

        if let Some(next_i) = advance_past_literal(text, i) {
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

/// Replaces string and char literals with spaces while preserving line numbers.
pub fn strip_literals_preserve_lines(clean_text: &str) -> String {
    let n = clean_text.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;

    while i < n {
        if let Some(next_i) = advance_past_literal(clean_text, i) {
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

fn is_cfg_test_attr(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix('#') else {
        return false;
    };
    let rest = rest.trim_start();
    let Some(rest) = rest.strip_prefix('[') else {
        return false;
    };
    let Some(inner) = rest.trim_end().strip_suffix(']') else {
        return false;
    };
    let inner = inner.trim();
    let Some(rest) = inner.strip_prefix("cfg") else {
        return false;
    };
    let rest = rest.trim_start();
    let Some(rest) = rest.strip_prefix('(') else {
        return false;
    };
    let Some(arg) = rest.trim_end().strip_suffix(')') else {
        return false;
    };
    arg.trim() == "test"
}

fn is_mod_decl(trimmed_start: &str) -> bool {
    let mut rest = trimmed_start;
    if let Some(after_pub) = rest.strip_prefix("pub") {
        let bytes = after_pub.as_bytes();
        if bytes.first().is_none_or(|&b| !is_ident_cont(b)) {
            let after_ws = after_pub.trim_start();
            if let Some(after_lp) = after_ws.strip_prefix('(') {
                if let Some(rp) = after_lp.find(')') {
                    rest = after_lp[rp + 1..].trim_start();
                } else {
                    return false;
                }
            } else if after_pub.len() != after_ws.len() {
                rest = after_ws;
            } else {
                return false;
            }
        }
    }
    let Some(after_mod) = rest.strip_prefix("mod") else {
        return false;
    };
    if after_mod
        .as_bytes()
        .first()
        .is_none_or(|b| !b.is_ascii_whitespace())
    {
        return false;
    }
    let name_part = after_mod.trim_start();
    name_part
        .as_bytes()
        .first()
        .is_some_and(|&b| is_ident_start(b))
}

/// Returns 0-based line indices belonging exclusively to `#[cfg(test)] mod ...` items from
/// already comment-and-literal-stripped lines (single-pass hot path).
fn find_cfg_test_module_lines_from_clean(clean_lines: &[&str]) -> BTreeSet<usize> {
    let mut excluded = BTreeSet::new();
    let n = clean_lines.len();
    let mut i = 0;

    while i < n {
        if !is_cfg_test_attr(clean_lines[i].trim()) {
            i += 1;
            continue;
        }

        let mut j = i + 1;
        while j < n {
            let stripped = clean_lines[j].trim();
            if stripped.is_empty() {
                j += 1;
                continue;
            }
            if stripped.starts_with("#[") {
                let mut bracket_depth = stripped.bytes().filter(|&b| b == b'[').count() as isize
                    - stripped.bytes().filter(|&b| b == b']').count() as isize;
                j += 1;
                while j < n && bracket_depth > 0 {
                    bracket_depth += clean_lines[j].bytes().filter(|&b| b == b'[').count() as isize
                        - clean_lines[j].bytes().filter(|&b| b == b']').count() as isize;
                    j += 1;
                }
                continue;
            }
            break;
        }

        if j >= n || !is_mod_decl(clean_lines[j].trim_start()) {
            i += 1;
            continue;
        }

        let mut brace_depth = 0isize;
        let mut saw_open_brace = false;
        let mut k = j;
        let mut closed = false;
        while k < n {
            let line_clean = clean_lines[k];
            if !saw_open_brace {
                let brace_pos = line_clean.find('{');
                let semi_pos = line_clean.find(';');
                if let Some(sp) = semi_pos
                    && brace_pos.is_none_or(|bp| sp < bp)
                {
                    for idx in i..=k {
                        excluded.insert(idx);
                    }
                    k += 1;
                    closed = true;
                    break;
                }
                if let Some(bp) = brace_pos {
                    saw_open_brace = true;
                    for b in line_clean[bp..].bytes() {
                        if b == b'{' {
                            brace_depth += 1;
                        } else if b == b'}' {
                            brace_depth -= 1;
                        }
                    }
                    if brace_depth <= 0 {
                        for idx in i..=k {
                            excluded.insert(idx);
                        }
                        k += 1;
                        closed = true;
                        break;
                    }
                }
            } else {
                for b in line_clean.bytes() {
                    if b == b'{' {
                        brace_depth += 1;
                    } else if b == b'}' {
                        brace_depth -= 1;
                    }
                }
                if brace_depth <= 0 {
                    for idx in i..=k {
                        excluded.insert(idx);
                    }
                    k += 1;
                    closed = true;
                    break;
                }
            }
            k += 1;
        }
        if !closed {
            for idx in i..n {
                excluded.insert(idx);
            }
            k = n;
        }
        i = k;
    }

    excluded
}

/// Returns 0-based line indices belonging exclusively to `#[cfg(test)] mod ...` items.
pub fn find_cfg_test_module_lines(lines: &[&str]) -> BTreeSet<usize> {
    if lines.is_empty()
        || !lines
            .iter()
            .any(|line| line.contains("cfg") && line.contains("test"))
    {
        return BTreeSet::new();
    }
    let joined = lines.join("\n");
    let clean_text = strip_literals_preserve_lines(&strip_comments_preserve_lines(&joined));
    let mut clean_lines: Vec<&str> = clean_text.split('\n').collect();
    while clean_lines.len() < lines.len() {
        clean_lines.push("");
    }
    find_cfg_test_module_lines_from_clean(&clean_lines)
}

/// Returns `(1-based lineno, line)` pairs excluding `#[cfg(test)] mod ...` blocks.
pub fn strip_cfg_test_tail<'a>(lines: &[&'a str]) -> Vec<(usize, &'a str)> {
    let excluded = find_cfg_test_module_lines(lines);
    lines
        .iter()
        .enumerate()
        .filter(|(idx, _)| !excluded.contains(idx))
        .map(|(idx, &line)| (idx + 1, line))
        .collect()
}

/// Replaces `#[cfg(test)] mod ...` lines with empty lines to preserve 1-based line numbers.
pub fn blank_cfg_test_modules(source: &str) -> String {
    let lines: Vec<&str> = source.lines().collect();
    let excluded = find_cfg_test_module_lines(&lines);
    lines
        .iter()
        .enumerate()
        .map(|(idx, &line)| if excluded.contains(&idx) { "" } else { line })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Strips `#[cfg(test)]` modules, comments, and string literals in a single lexical pass while
/// preserving 1-based line numbers.
pub fn extract_non_test_code(source: &str) -> String {
    let clean = strip_literals_preserve_lines(&strip_comments_preserve_lines(source));
    if !clean.contains("cfg") || !clean.contains("test") {
        return clean;
    }
    let clean_lines: Vec<&str> = clean.split('\n').collect();
    let excluded = find_cfg_test_module_lines_from_clean(&clean_lines);
    if excluded.is_empty() {
        return clean;
    }
    clean_lines
        .iter()
        .enumerate()
        .map(|(idx, &line)| if excluded.contains(&idx) { "" } else { line })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Strips comments and string/char literals while preserving `#[cfg(test)]` modules and 1-based
/// line numbers. Used by test-attribute and `#[ignore]` scanners that must inspect unit tests.
pub fn strip_comments_and_literals_preserve_tests(source: &str) -> String {
    let clean = strip_comments_preserve_lines(source);
    strip_literals_preserve_lines(&clean)
}

/// Extracts ONLY test-module code (`#[cfg(test)] mod ...`) from `source`, stripping comments and
/// string/char literals while preserving line structure.
pub fn extract_test_only_code(source: &str) -> String {
    let clean = strip_comments_and_literals_preserve_tests(source);
    if !clean.contains("cfg") || !clean.contains("test") {
        return String::new();
    }
    let clean_lines: Vec<&str> = clean.split('\n').collect();
    let test_lines = find_cfg_test_module_lines_from_clean(&clean_lines);
    if test_lines.is_empty() {
        return String::new();
    }
    clean_lines
        .iter()
        .enumerate()
        .map(|(idx, &line)| if test_lines.contains(&idx) { line } else { "" })
        .collect::<Vec<_>>()
        .join("\n")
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
/// source (comments stripped, ABI string preserved).
pub fn extract_extern_c_fns(source: &str) -> Vec<String> {
    let prod = blank_cfg_test_modules(source);
    let clean = strip_comments_preserve_lines(&prod);
    let bytes = clean.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut pos = 0usize;

    while pos < n {
        let Some((ident, next)) = read_ident(&clean, pos) else {
            pos += 1;
            continue;
        };
        if ident == "extern" {
            let before = clean[..pos].trim_end();
            let is_pub = before.ends_with("pub")
                || before.ends_with("pub unsafe")
                || (before.ends_with("unsafe")
                    && before[..before.len() - "unsafe".len()]
                        .trim_end()
                        .ends_with("pub"));
            if is_pub {
                let abi_pos = skip_ws(bytes, next);
                if clean[abi_pos..].starts_with("\"C\"") {
                    let fn_pos = skip_ws(bytes, abi_pos + 3);
                    if let Some((kw, after_kw)) = read_ident(&clean, fn_pos)
                        && kw == "fn"
                    {
                        let name_pos = skip_ws(bytes, after_kw);
                        if let Some((fn_name, after_name)) = read_ident(&clean, name_pos) {
                            let paren = skip_ws(bytes, after_name);
                            if paren < n && bytes[paren] == b'(' {
                                out.push(fn_name.to_string());
                                pos = paren + 1;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        pos = next;
    }
    out
}
