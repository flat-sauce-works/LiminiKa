// name: xtask/src/scanner.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-dependency Rust lexical scanner, path walkers, and non-test source extraction utilities.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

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

/// Formats `path` relative to `base` using forward slashes.
pub fn rel_posix(base: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(base).unwrap_or(path);
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

/// Returns `true` when `path` resides inside a `tests/` directory relative to `repo_root`.
pub fn is_test_path(repo_root: &Path, path: &Path) -> bool {
    let rel = path.strip_prefix(repo_root).unwrap_or(path);
    rel.components()
        .any(|c| c.as_os_str().to_str() == Some("tests"))
}

/// Recursively collects all `.rs` files under `dir`, sorted by POSIX path.
pub fn walk_rs_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    walk_ext_recursive(dir, "rs", &mut out);
    out.sort_by_key(|a| rel_posix(dir, a));
    out
}

fn walk_ext_recursive(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk_ext_recursive(&path, ext, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some(ext) {
            out.push(path);
        }
    }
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

/// Parses dependency entries `(1-based lineno, dep_name, raw_value)` from a `Cargo.toml` manifest.
pub fn parse_manifest_deps(manifest_text: &str) -> Vec<(usize, String, String)> {
    let mut deps = Vec::new();
    let mut section = String::new();
    for (idx, raw_line) in manifest_text.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        let in_deps = matches!(
            section.as_str(),
            "dependencies" | "dev-dependencies" | "build-dependencies"
        ) || section.ends_with(".dependencies")
            || section.ends_with(".dev-dependencies")
            || section.ends_with(".build-dependencies");
        if in_deps && let Some((raw_key, val)) = line.split_once('=') {
            let key = raw_key.trim();
            let base_key = key.split('.').next().unwrap_or(key).trim();
            deps.push((idx + 1, base_key.to_string(), val.trim().to_string()));
        }
    }
    deps
}

/// Parses `[workspace.package] version = "..."` from a root `Cargo.toml` text.
pub fn parse_workspace_version(manifest_text: &str) -> Option<String> {
    let mut section = String::new();
    for raw_line in manifest_text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        if section == "workspace.package"
            && let Some(rest) = line.strip_prefix("version")
            && let Some((_, val)) = rest.split_once('=')
        {
            let trimmed = val.trim();
            if let Some(inner) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
                return Some(inner.to_string());
            }
        }
    }
    None
}

/// Returns `true` when directory `name` matches an exact excluded name or excluded prefix.
pub fn is_excluded_dir_name(name: &str, exact: &[&str], prefixes: &[&str]) -> bool {
    exact.contains(&name) || prefixes.iter().any(|&p| name.starts_with(p))
}

/// Reads `[workspace.package].version` from `Cargo.toml` under `repo_root`.
pub fn read_workspace_version(repo_root: &Path) -> String {
    fs::read_to_string(repo_root.join("Cargo.toml"))
        .ok()
        .and_then(|text| parse_workspace_version(&text))
        .unwrap_or_else(|| "unknown".to_string())
}

/// Strips `# ...` comments outside single/double quotes (for YAML and CMake verification scans)
/// while preserving line structure.
pub fn strip_hash_comments(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for line in raw.lines() {
        let mut in_single = false;
        let mut in_double = false;
        let mut escaped = false;
        let bytes = line.as_bytes();
        let mut cut = bytes.len();
        for (idx, &b) in bytes.iter().enumerate() {
            if in_double {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_double = false;
                }
            } else if in_single {
                if b == b'\'' {
                    in_single = false;
                }
            } else if b == b'"' {
                in_double = true;
            } else if b == b'\'' {
                in_single = true;
            } else if b == b'#' {
                cut = idx;
                break;
            }
        }
        out.push_str(&line[..cut]);
        out.push('\n');
    }
    out
}

/// Parses top-level workflow jobs under `jobs:` in a GitHub Actions YAML file into a deterministic
/// map of `job_id -> job_block_text`.
pub fn parse_ci_job_blocks(ci_yaml: &str) -> BTreeMap<String, String> {
    let mut jobs: BTreeMap<String, String> = BTreeMap::new();
    let mut in_jobs = false;
    let mut current_job: Option<String> = None;
    let mut current_buf = String::new();

    for line in ci_yaml.lines() {
        let trimmed = line.trim();
        if !line.starts_with(' ') && !line.starts_with('\t') && !trimmed.is_empty() {
            if trimmed.starts_with('#') {
                if let Some(ref mut buf) = current_job.as_ref().map(|_| &mut current_buf) {
                    buf.push_str(line);
                    buf.push('\n');
                }
                continue;
            }
            if let Some(prev) = current_job.take() {
                jobs.insert(prev, std::mem::take(&mut current_buf));
            }
            in_jobs = trimmed == "jobs:";
            continue;
        }
        if !in_jobs {
            continue;
        }
        if let Some(after_two) = line.strip_prefix("  ")
            && !after_two.starts_with(' ')
            && !after_two.starts_with('\t')
            && !after_two.starts_with('#')
            && let Some(job_id) = after_two.trim_end().strip_suffix(':')
            && !job_id.is_empty()
            && job_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            if let Some(prev) = current_job.take() {
                jobs.insert(prev, std::mem::take(&mut current_buf));
            }
            current_job = Some(job_id.to_string());
            current_buf.push_str(line);
            current_buf.push('\n');
            continue;
        }
        if current_job.is_some() {
            current_buf.push_str(line);
            current_buf.push('\n');
        }
    }
    if let Some(prev) = current_job.take() {
        jobs.insert(prev, current_buf);
    }
    jobs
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

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Zero-dependency pure-Rust FIPS 180-4 SHA-256 digest rendered as lowercase 64-char hex.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, &word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut hex = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(hex, "{word:08x}");
    }
    hex
}

/// Recursively collects all regular files under `dir`.
pub fn collect_all_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_all_files(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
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

/// Returns `true` when `needle` appears in `haystack` bounded by non-ASCII-alphanumeric characters.
pub fn contains_ascii_word_or_token(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(needle) {
        let pos = start + rel;
        let end = pos + needle.len();
        let left_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

/// Parses a single `key = "value"` entry inside `[target_section]` of a TOML document.
pub fn parse_toml_section_value(text: &str, target_section: &str, key: &str) -> Option<String> {
    let mut section = String::new();
    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        if section == target_section
            && let Some((lhs, rhs)) = line.split_once('=')
            && lhs.trim() == key
            && let Some(inner) = rhs
                .trim()
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
        {
            return Some(inner.to_string());
        }
    }
    None
}

/// Parses a string array (`key = [ "a", "b" ]`, single or multiline) inside `[target_section]`.
pub fn parse_toml_string_array(text: &str, target_section: &str, key: &str) -> Vec<String> {
    let mut section = String::new();
    let mut collecting = false;
    let mut buf = String::new();
    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if !collecting && line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        if !collecting {
            if section == target_section
                && let Some((lhs, rhs)) = line.split_once('=')
                && lhs.trim() == key
            {
                let rhs_trim = rhs.trim();
                if let Some(after_open) = rhs_trim.strip_prefix('[') {
                    if let Some(before_close) = after_open.strip_suffix(']') {
                        buf.push_str(before_close);
                        break;
                    }
                    buf.push_str(after_open);
                    buf.push(' ');
                    collecting = true;
                }
            }
        } else if let Some((before_close, _)) = line.split_once(']') {
            buf.push_str(before_close);
            break;
        } else {
            buf.push_str(line);
            buf.push(' ');
        }
    }

    let mut out = Vec::new();
    let mut rest = buf.as_str();
    while let Some(start) = rest.find('"') {
        let after = &rest[start + 1..];
        let Some(end) = after.find('"') else {
            break;
        };
        out.push(after[..end].to_string());
        rest = &after[end + 1..];
    }
    out
}

/// Parses all `[[bin]]` `path = "..."` entries from a `Cargo.toml` manifest, resolving relative to
/// `manifest_dir` (POSIX slashes).
pub fn parse_manifest_bin_paths(manifest_text: &str, manifest_dir: &str) -> Vec<String> {
    let mut in_bin = false;
    let mut out = Vec::new();
    for raw_line in manifest_text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line == "[[bin]]" {
            in_bin = true;
            continue;
        }
        if line.starts_with('[') {
            in_bin = false;
            continue;
        }
        if in_bin
            && let Some((lhs, rhs)) = line.split_once('=')
            && lhs.trim() == "path"
            && let Some(inner) = rhs
                .trim()
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
        {
            let rel = if manifest_dir.is_empty() {
                inner.to_string()
            } else {
                format!("{manifest_dir}/{inner}")
            };
            out.push(rel.replace('\\', "/"));
        }
    }
    out.sort();
    out
}

/// Single non-ignored repository file discovered by [`RepoTree::scan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoFile {
    /// Repository-relative POSIX path (`/` separators).
    pub rel: String,
    /// File byte length from filesystem metadata.
    pub size_bytes: u64,
}

/// Complete `.gitignore`-driven inventory of non-ignored repository files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoTree {
    /// Sorted list of all non-ignored regular files.
    pub files: Vec<RepoFile>,
    /// Sum of `size_bytes` across all `files`.
    pub total_bytes: u64,
    /// `true` when obtained via `git ls-files`, `false` when using the offline `.gitignore` walk.
    pub used_git: bool,
}

#[derive(Debug, Clone)]
struct GitIgnoreRule {
    negated: bool,
    dir_only: bool,
    anchored: bool,
    pattern: String,
}

fn parse_gitignore_rules(text: &str) -> Vec<GitIgnoreRule> {
    let mut rules = Vec::new();
    for raw in text.lines() {
        let line = raw.trim_end_matches('\r').trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (negated, rest) = match line.strip_prefix('!') {
            Some(r) => (true, r),
            None => (false, line),
        };
        let (dir_only, rest) = match rest.strip_suffix('/') {
            Some(r) => (true, r),
            None => (false, rest),
        };
        let (leading_slash, rest) = match rest.strip_prefix('/') {
            Some(r) => (true, r),
            None => (false, rest),
        };
        if rest.is_empty() {
            continue;
        }
        let anchored = leading_slash || rest.contains('/');
        rules.push(GitIgnoreRule {
            negated,
            dir_only,
            anchored,
            pattern: rest.to_string(),
        });
    }
    rules
}

fn glob_match_segment(pat: &[u8], text: &[u8]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < text.len() {
        if pi < pat.len() && pat[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if pi < pat.len() && pat[pi] == b'?' {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == b'[' {
            if let Some(close_rel) = pat[pi + 1..].iter().position(|&b| b == b']') {
                let class = &pat[pi + 1..pi + 1 + close_rel];
                if class.contains(&text[ti]) {
                    pi = pi + 2 + close_rel;
                    ti += 1;
                    continue;
                }
            }
            if let Some(sp) = star_pi {
                pi = sp + 1;
                star_ti += 1;
                ti = star_ti;
            } else {
                return false;
            }
        } else if pi < pat.len() && pat[pi] == text[ti] {
            pi += 1;
            ti += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == b'*' {
        pi += 1;
    }
    pi == pat.len()
}

fn glob_match_path(pattern: &str, rel_posix: &str) -> bool {
    let pat_segs: Vec<&str> = pattern.split('/').collect();
    let path_segs: Vec<&str> = rel_posix.split('/').collect();
    glob_match_segs(&pat_segs, &path_segs)
}

fn glob_match_segs(pat: &[&str], path: &[&str]) -> bool {
    if pat.is_empty() {
        return path.is_empty();
    }
    if pat[0] == "**" {
        if glob_match_segs(&pat[1..], path) {
            return true;
        }
        if !path.is_empty() {
            return glob_match_segs(pat, &path[1..]);
        }
        return false;
    }
    if path.is_empty() {
        return false;
    }
    glob_match_segment(pat[0].as_bytes(), path[0].as_bytes())
        && glob_match_segs(&pat[1..], &path[1..])
}

fn rule_matches(rule: &GitIgnoreRule, rel_posix: &str, is_dir: bool) -> bool {
    if rule.dir_only && !is_dir {
        return false;
    }
    if rule.anchored {
        glob_match_path(&rule.pattern, rel_posix)
    } else {
        let base = rel_posix.rsplit('/').next().unwrap_or(rel_posix);
        glob_match_segment(rule.pattern.as_bytes(), base.as_bytes())
    }
}

fn is_path_ignored(rules: &[GitIgnoreRule], rel_posix: &str, is_dir: bool) -> bool {
    let mut ignored = false;
    for rule in rules {
        if rule_matches(rule, rel_posix, is_dir) {
            ignored = !rule.negated;
        }
    }
    ignored
}

fn walk_gitignore_fallback(
    root: &Path,
    dir: &Path,
    rules: &[GitIgnoreRule],
    out: &mut BTreeMap<String, u64>,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == ".git" {
            continue;
        }
        let rel = rel_posix(root, &path);
        if path.is_dir() {
            if is_path_ignored(rules, &rel, true) {
                continue;
            }
            walk_gitignore_fallback(root, &path, rules, out);
        } else if path.is_file() {
            if is_path_ignored(rules, &rel, false) {
                continue;
            }
            let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
            out.insert(rel, size);
        }
    }
}

impl RepoTree {
    /// Scans non-ignored repository files using `git ls-files --cached --others --exclude-standard`
    /// when `.git` is present, falling back cleanly to the offline `.gitignore` walker otherwise.
    pub fn scan(repo_root: &Path) -> Result<Self, String> {
        if repo_root.join(".git").exists()
            && let Ok(tree) = Self::scan_git(repo_root)
        {
            return Ok(tree);
        }
        Ok(Self::scan_fallback(repo_root))
    }

    /// Scans non-ignored repository files via `git ls-files -z --cached --others --exclude-standard`.
    pub fn scan_git(repo_root: &Path) -> Result<Self, String> {
        let output = Command::new("git")
            .args([
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
            ])
            .current_dir(repo_root)
            .output()
            .map_err(|e| format!("failed to run git ls-files: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "git ls-files failed (exit {:?})",
                output.status.code()
            ));
        }
        let mut by_rel: BTreeMap<String, u64> = BTreeMap::new();
        for raw in output.stdout.split(|&b| b == 0) {
            if raw.is_empty() {
                continue;
            }
            if let Ok(rel) = std::str::from_utf8(raw) {
                let norm = rel.replace('\\', "/");
                if norm == ".git" || norm.starts_with(".git/") {
                    continue;
                }
                let full = repo_root.join(&norm);
                if let Ok(meta) = fs::metadata(&full)
                    && meta.is_file()
                {
                    by_rel.insert(norm, meta.len());
                }
            }
        }
        let mut total_bytes = 0u64;
        let files: Vec<RepoFile> = by_rel
            .into_iter()
            .map(|(rel, size_bytes)| {
                total_bytes = total_bytes.saturating_add(size_bytes);
                RepoFile { rel, size_bytes }
            })
            .collect();
        Ok(Self {
            files,
            total_bytes,
            used_git: true,
        })
    }

    /// Scans non-ignored repository files offline by explicitly skipping `.git/` and applying
    /// `.gitignore` rules without invoking `git`.
    pub fn scan_fallback(repo_root: &Path) -> Self {
        let rules = fs::read_to_string(repo_root.join(".gitignore"))
            .map(|text| parse_gitignore_rules(&text))
            .unwrap_or_default();
        let mut by_rel: BTreeMap<String, u64> = BTreeMap::new();
        walk_gitignore_fallback(repo_root, repo_root, &rules, &mut by_rel);
        let mut total_bytes = 0u64;
        let files: Vec<RepoFile> = by_rel
            .into_iter()
            .map(|(rel, size_bytes)| {
                total_bytes = total_bytes.saturating_add(size_bytes);
                RepoFile { rel, size_bytes }
            })
            .collect();
        Self {
            files,
            total_bytes,
            used_git: false,
        }
    }

    /// Returns a deterministic set of all POSIX relative file paths in the scanned tree.
    pub fn rel_set(&self) -> BTreeSet<&str> {
        self.files.iter().map(|f| f.rel.as_str()).collect()
    }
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
