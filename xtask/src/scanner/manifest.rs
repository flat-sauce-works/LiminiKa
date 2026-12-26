// name: xtask/src/scanner/manifest.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-dependency Cargo manifest (TOML) and GitHub Actions YAML parsers, including a strict
//! table-scoped `[package.metadata.*]` key-value parser.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Typed TOML value parsed by [`parse_toml_table_kv`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TomlValue {
    /// Quoted UTF-8 string value.
    Str(String),
    /// Boolean value (`true` or `false`).
    Bool(bool),
    /// Ordered array of quoted strings.
    StrArray(Vec<String>),
}

impl TomlValue {
    /// Returns the string slice when `self` is [`TomlValue::Str`].
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Strips `# ...` comments outside single/double quotes (for TOML, YAML, and CMake scans)
/// while preserving line structure.
pub fn strip_hash_comments(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for line in raw.lines() {
        out.push_str(strip_hash_comment_line(line));
        out.push('\n');
    }
    out
}

fn strip_hash_comment_line(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let bytes = line.as_bytes();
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
            return &line[..idx];
        }
    }
    line
}

fn parse_toml_quoted_string(raw: &str) -> Result<String, String> {
    let bytes = raw.as_bytes();
    if bytes.len() < 2 {
        return Err(format!("unterminated TOML string `{raw}`"));
    }
    if bytes[0] == b'\'' && bytes[bytes.len() - 1] == b'\'' {
        let inner = &raw[1..raw.len() - 1];
        if inner.contains('\'') {
            return Err(format!("unescaped single quote in TOML literal `{raw}`"));
        }
        return Ok(inner.to_string());
    }
    if bytes[0] != b'"' || bytes[bytes.len() - 1] != b'"' {
        return Err(format!("expected quoted TOML string, got `{raw}`"));
    }
    let mut out = String::with_capacity(raw.len().saturating_sub(2));
    let mut i = 1usize;
    let end = bytes.len() - 1;
    while i < end {
        if bytes[i] == b'\\' {
            i += 1;
            if i >= end {
                return Err(format!("dangling escape in TOML string `{raw}`"));
            }
            match bytes[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                other => {
                    return Err(format!(
                        "unsupported escape `\\{}` in TOML string `{raw}`",
                        other as char
                    ));
                }
            }
            i += 1;
        } else if bytes[i] == b'"' {
            return Err(format!("unexpected unescaped quote in TOML string `{raw}`"));
        } else {
            let ch = raw[i..end]
                .chars()
                .next()
                .ok_or_else(|| "invalid UTF-8 in TOML string".to_string())?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Ok(out)
}

fn parse_toml_str_array_body(body: &str) -> Result<Vec<String>, String> {
    let mut items = Vec::new();
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Ok(items);
    }
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | b',') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let quote = bytes[i];
        if quote != b'"' && quote != b'\'' {
            return Err(format!(
                "expected quoted string element in TOML array at `{}`",
                &trimmed[i..]
            ));
        }
        let start = i;
        i += 1;
        let mut escaped = false;
        let mut closed = false;
        while i < bytes.len() {
            if quote == b'"' && escaped {
                escaped = false;
            } else if quote == b'"' && bytes[i] == b'\\' {
                escaped = true;
            } else if bytes[i] == quote {
                i += 1;
                closed = true;
                break;
            }
            i += 1;
        }
        if !closed {
            return Err("unterminated string inside TOML array".to_string());
        }
        items.push(parse_toml_quoted_string(&trimmed[start..i])?);
    }
    Ok(items)
}

fn parse_toml_table_header(line: &str) -> Result<Option<String>, String> {
    if !line.starts_with('[') {
        return Ok(None);
    }
    let inner = if let Some(rest) = line.strip_prefix("[[") {
        let Some(name) = rest.strip_suffix("]]") else {
            return Err(format!("malformed TOML array-of-tables header `{line}`"));
        };
        name
    } else {
        let Some(name) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
            return Err(format!("malformed TOML table header `{line}`"));
        };
        name
    };
    let normalized = inner
        .split('.')
        .map(str::trim)
        .collect::<Vec<_>>()
        .join(".");
    Ok(Some(normalized))
}

/// Strictly parses all key-value pairs inside exact table `[target_section]` of a TOML document.
///
/// Handles `#` comments outside quotes, quoted strings, booleans, and single/multiline string
/// arrays; strictly respects `[table]` / `[[array]]` boundaries so keys from sibling tables can
/// never bleed in; rejects duplicate keys, malformed table headers, and unclosed values.
pub fn parse_toml_table_kv(
    text: &str,
    target_section: &str,
) -> Result<Option<BTreeMap<String, TomlValue>>, String> {
    let mut section = String::new();
    let mut found_section = false;
    let mut entries: BTreeMap<String, TomlValue> = BTreeMap::new();
    let mut pending_array: Option<(String, String)> = None;

    for (idx, raw_line) in text.lines().enumerate() {
        let lineno = idx + 1;
        let line = strip_hash_comment_line(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if let Some((key, mut buf)) = pending_array.take() {
            if let Some((before, after)) = line.split_once(']') {
                if !after.trim().is_empty() {
                    return Err(format!(
                        "line {lineno}: unexpected trailing tokens `{}` after TOML array",
                        after.trim()
                    ));
                }
                buf.push(' ');
                buf.push_str(before);
                let arr =
                    parse_toml_str_array_body(&buf).map_err(|e| format!("line {lineno}: {e}"))?;
                if entries
                    .insert(key.clone(), TomlValue::StrArray(arr))
                    .is_some()
                {
                    return Err(format!(
                        "line {lineno}: duplicate key `{key}` in [{target_section}]"
                    ));
                }
            } else {
                buf.push(' ');
                buf.push_str(line);
                pending_array = Some((key, buf));
            }
            continue;
        }

        if let Some(header) = parse_toml_table_header(line)? {
            section = header;
            if section == target_section {
                if found_section {
                    return Err(format!(
                        "line {lineno}: duplicate table header `[{target_section}]`"
                    ));
                }
                found_section = true;
            }
            continue;
        }

        if section != target_section {
            continue;
        }

        let Some((lhs, rhs)) = line.split_once('=') else {
            return Err(format!(
                "line {lineno}: expected `key = value` inside `[{target_section}]`, got `{line}`"
            ));
        };
        let key = lhs.trim();
        if key.is_empty()
            || !key
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(format!(
                "line {lineno}: invalid TOML key `{key}` inside `[{target_section}]`"
            ));
        }
        let val_raw = rhs.trim();
        let value = if val_raw == "true" {
            TomlValue::Bool(true)
        } else if val_raw == "false" {
            TomlValue::Bool(false)
        } else if val_raw.starts_with('"') || val_raw.starts_with('\'') {
            TomlValue::Str(
                parse_toml_quoted_string(val_raw).map_err(|e| format!("line {lineno}: {e}"))?,
            )
        } else if let Some(after_open) = val_raw.strip_prefix('[') {
            if let Some((before, after)) = after_open.split_once(']') {
                if !after.trim().is_empty() {
                    return Err(format!(
                        "line {lineno}: unexpected trailing tokens `{}` after TOML array",
                        after.trim()
                    ));
                }
                TomlValue::StrArray(
                    parse_toml_str_array_body(before).map_err(|e| format!("line {lineno}: {e}"))?,
                )
            } else {
                pending_array = Some((key.to_string(), after_open.to_string()));
                continue;
            }
        } else {
            return Err(format!(
                "line {lineno}: unsupported TOML value `{val_raw}` for `{key}` in `[{target_section}]`"
            ));
        };

        if entries.insert(key.to_string(), value).is_some() {
            return Err(format!(
                "line {lineno}: duplicate key `{key}` in `[{target_section}]`"
            ));
        }
    }

    if let Some((key, _)) = pending_array {
        return Err(format!(
            "unterminated TOML array for `{key}` inside `[{target_section}]`"
        ));
    }

    if found_section {
        Ok(Some(entries))
    } else {
        Ok(None)
    }
}

/// Parses dependency entries `(1-based lineno, dep_name, raw_value, is_dev_dep)` from a
/// `Cargo.toml` manifest.
pub fn parse_manifest_deps_classified(manifest_text: &str) -> Vec<(usize, String, String, bool)> {
    let mut deps = Vec::new();
    let mut section = String::new();
    for (idx, raw_line) in manifest_text.lines().enumerate() {
        let line = strip_hash_comment_line(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        let is_dev = section == "dev-dependencies" || section.ends_with(".dev-dependencies");
        let in_deps = is_dev
            || matches!(section.as_str(), "dependencies" | "build-dependencies")
            || section.ends_with(".dependencies")
            || section.ends_with(".build-dependencies");
        if in_deps && let Some((raw_key, val)) = line.split_once('=') {
            let key = raw_key.trim();
            let base_key = key.split('.').next().unwrap_or(key).trim();
            deps.push((
                idx + 1,
                base_key.to_string(),
                val.trim().to_string(),
                is_dev,
            ));
        }
    }
    deps
}

/// Parses dependency entries `(1-based lineno, dep_name, raw_value)` from a `Cargo.toml` manifest.
pub fn parse_manifest_deps(manifest_text: &str) -> Vec<(usize, String, String)> {
    parse_manifest_deps_classified(manifest_text)
        .into_iter()
        .map(|(line, dep, val, _)| (line, dep, val))
        .collect()
}

/// Parses `[workspace.package] version = "..."` from a root `Cargo.toml` text.
pub fn parse_workspace_version(manifest_text: &str) -> Option<String> {
    parse_toml_section_value(manifest_text, "workspace.package", "version")
}

/// Reads `[workspace.package].version` from `Cargo.toml` under `repo_root`.
pub fn read_workspace_version(repo_root: &Path) -> String {
    fs::read_to_string(repo_root.join("Cargo.toml"))
        .ok()
        .and_then(|text| parse_workspace_version(&text))
        .unwrap_or_else(|| "unknown".to_string())
}

/// Parses `[workspace.package] rust-version = "..."` from a root `Cargo.toml` text.
pub fn parse_workspace_msrv(manifest_text: &str) -> Option<String> {
    parse_toml_section_value(manifest_text, "workspace.package", "rust-version")
        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit() || b == b'.'))
}

/// Reads `[workspace.package].rust-version` from `Cargo.toml` under `repo_root`.
pub fn read_workspace_msrv(repo_root: &Path) -> Result<String, String> {
    let raw = fs::read_to_string(repo_root.join("Cargo.toml"))
        .map_err(|e| format!("failed to read root `Cargo.toml`: {e}"))?;
    parse_workspace_msrv(&raw).ok_or_else(|| {
        "missing or malformed `[workspace.package].rust-version` in root `Cargo.toml`".to_string()
    })
}

fn parse_rust_u32_const(source: &str, const_name: &str) -> Option<u32> {
    let needle = format!("pub const {const_name}: u32 =");
    for raw_line in source.lines() {
        let line = raw_line.trim();
        if let Some(after) = line.strip_prefix(&needle) {
            let expr = after.split(';').next()?.trim();
            let clean: String = expr.chars().filter(|&c| c != '_').collect();
            if let Some(hex) = clean
                .strip_prefix("0x")
                .or_else(|| clean.strip_prefix("0X"))
            {
                return u32::from_str_radix(hex, 16).ok();
            }
            return clean.parse::<u32>().ok();
        }
    }
    None
}

/// Reads `ABI_VERSION_{MAJOR,MINOR,PATCH}` from `wire_ssot_rel_path` and formats the canonical
/// packed hexadecimal ABI string (`0x0000_0A00`).
pub fn read_abi_version_hex(repo_root: &Path, wire_ssot_rel_path: &str) -> String {
    let Ok(src) = fs::read_to_string(repo_root.join(wire_ssot_rel_path)) else {
        return "unknown".to_string();
    };
    let Some(maj) = parse_rust_u32_const(&src, "ABI_VERSION_MAJOR") else {
        return "unknown".to_string();
    };
    let Some(min) = parse_rust_u32_const(&src, "ABI_VERSION_MINOR") else {
        return "unknown".to_string();
    };
    let Some(pat) = parse_rust_u32_const(&src, "ABI_VERSION_PATCH") else {
        return "unknown".to_string();
    };
    let packed = (maj << 16) | (min << 8) | pat;
    format!("0x{:04X}_{:04X}", packed >> 16, packed & 0xFFFF)
}

fn parse_toml_section_raw<'a>(text: &'a str, target_section: &str, key: &str) -> Option<&'a str> {
    let mut section = "";
    for raw_line in text.lines() {
        let line = strip_hash_comment_line(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if let Some(inner) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            section = inner.trim();
            continue;
        }
        if section == target_section
            && let Some((lhs, rhs)) = line.split_once('=')
            && lhs.trim() == key
        {
            return Some(rhs.trim());
        }
    }
    None
}

/// Parses a single `key = "value"` entry inside `[target_section]` of a TOML document.
pub fn parse_toml_section_value(text: &str, target_section: &str, key: &str) -> Option<String> {
    parse_toml_section_raw(text, target_section, key)?
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .map(str::to_string)
}

/// Parses a string array (`key = [ "a", "b" ]`, single or multiline) inside `[target_section]`.
pub fn parse_toml_string_array(text: &str, target_section: &str, key: &str) -> Vec<String> {
    let mut section = String::new();
    let mut collecting = false;
    let mut buf = String::new();
    for raw_line in text.lines() {
        let line = strip_hash_comment_line(raw_line).trim();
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

/// Structured supply-chain security policy parsed from a `deny.toml` manifest, independent of
/// comments and formatting whitespace.
#[derive(Debug, Clone, PartialEq)]
pub struct DenyTomlPolicy {
    /// Allowed SPDX license identifiers under `[licenses].allow`.
    pub licenses_allow: Vec<String>,
    /// Optional `[licenses].confidence-threshold` numeric value.
    pub confidence_threshold: Option<f64>,
    /// Optional `[bans].wildcards` directive (`"deny"` / `"warn"` / `"allow"`).
    pub bans_wildcards: Option<String>,
    /// Optional `[advisories].unmaintained` directive (`"all"` / `"workspace"` / ...).
    pub advisories_unmaintained: Option<String>,
    /// Optional `[advisories].yanked` directive (`"deny"` / `"warn"` / `"allow"`).
    pub advisories_yanked: Option<String>,
    /// Optional `[sources].unknown-registry` directive (`"deny"` / `"warn"` / `"allow"`).
    pub sources_unknown_registry: Option<String>,
    /// Optional `[sources].unknown-git` directive (`"deny"` / `"warn"` / `"allow"`).
    pub sources_unknown_git: Option<String>,
    /// Allowed crate registries under `[sources].allow-registry`.
    pub sources_allow_registry: Vec<String>,
    /// Allowed git repositories under `[sources].allow-git`.
    pub sources_allow_git: Vec<String>,
}

/// Parses a single numeric `key = <f64>` entry inside `[target_section]` of a TOML document.
pub fn parse_toml_section_f64(text: &str, target_section: &str, key: &str) -> Option<f64> {
    parse_toml_section_raw(text, target_section, key)?
        .parse()
        .ok()
}

/// Parses core security directives from a `deny.toml` file for structural subset-strictness checks.
pub fn parse_deny_toml_policy(text: &str) -> DenyTomlPolicy {
    DenyTomlPolicy {
        licenses_allow: parse_toml_string_array(text, "licenses", "allow"),
        confidence_threshold: parse_toml_section_f64(text, "licenses", "confidence-threshold"),
        bans_wildcards: parse_toml_section_value(text, "bans", "wildcards"),
        advisories_unmaintained: parse_toml_section_value(text, "advisories", "unmaintained"),
        advisories_yanked: parse_toml_section_value(text, "advisories", "yanked"),
        sources_unknown_registry: parse_toml_section_value(text, "sources", "unknown-registry"),
        sources_unknown_git: parse_toml_section_value(text, "sources", "unknown-git"),
        sources_allow_registry: parse_toml_string_array(text, "sources", "allow-registry"),
        sources_allow_git: parse_toml_string_array(text, "sources", "allow-git"),
    }
}

/// Parses all `[[bin]]` `path = "..."` entries from a `Cargo.toml` manifest, resolving relative to
/// `manifest_dir` (POSIX slashes).
pub fn parse_manifest_bin_paths(manifest_text: &str, manifest_dir: &str) -> Vec<String> {
    let mut in_bin = false;
    let mut out = Vec::new();
    for raw_line in manifest_text.lines() {
        let line = strip_hash_comment_line(raw_line).trim();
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

/// Returns `true` when `val_part` begins a YAML block scalar header (`|`, `>`, `|-`, `>-`, etc.).
pub fn is_yaml_block_scalar_header(val_part: &str) -> bool {
    let before_comment = match val_part.find(" #").or_else(|| val_part.find("\t#")) {
        Some(idx) => val_part[..idx].trim_end(),
        None => val_part.trim_end(),
    };
    let Some(rest) = before_comment
        .strip_prefix('|')
        .or_else(|| before_comment.strip_prefix('>'))
    else {
        return false;
    };
    let (mut saw_chomp, mut saw_indent) = (false, false);
    for b in rest.bytes() {
        if (b == b'-' || b == b'+') && !saw_chomp {
            saw_chomp = true;
        } else if (b'1'..=b'9').contains(&b) && !saw_indent {
            saw_indent = true;
        } else {
            return false;
        }
    }
    true
}

/// Strips an unquoted YAML `#` inline comment from `s`, preserving quoted `#` characters.
pub fn strip_yaml_inline_comment(s: &str) -> &str {
    let bytes = s.as_bytes();
    let (mut in_single, mut in_double, mut i) = (false, false, 0usize);
    while i < bytes.len() {
        let b = bytes[i];
        if in_double {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
        } else {
            match b {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b'#' if i == 0 || bytes[i - 1] == b' ' || bytes[i - 1] == b'\t' => {
                    return s[..i].trim_end();
                }
                _ => {}
            }
        }
        i += 1;
    }
    s.trim_end()
}

/// Splits a YAML mapping entry `key: value` into `(key, trimmed_value)`.
pub fn split_yaml_mapping_entry(content: &str) -> Option<(&str, &str)> {
    let bytes = content.as_bytes();
    if bytes.is_empty() || matches!(bytes[0], b'\'' | b'"' | b'[' | b'{') {
        return None;
    }
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b':' && (idx + 1 == bytes.len() || matches!(bytes[idx + 1], b' ' | b'\t')) {
            return Some((&content[..idx], content[idx + 1..].trim_start()));
        }
    }
    None
}

fn unquote_yaml_scalar(s: &str) -> &str {
    let t = strip_yaml_inline_comment(s).trim();
    let b = t.as_bytes();
    if b.len() >= 2
        && ((b[0] == b'"' && b[b.len() - 1] == b'"') || (b[0] == b'\'' && b[b.len() - 1] == b'\''))
    {
        &t[1..b.len() - 1]
    } else {
        t
    }
}

fn step_expr_delims(b: u8, depth: &mut usize, quote: &mut u8) -> bool {
    if *quote != 0 {
        if b == *quote {
            *quote = 0;
        }
        return true;
    }
    match b {
        b'\'' | b'"' => *quote = b,
        b'(' => *depth += 1,
        b')' => *depth = depth.saturating_sub(1),
        _ => return false,
    }
    true
}

fn strip_balanced_outer_parens(mut s: &str) -> &str {
    loop {
        let t = s.trim();
        let bytes = t.as_bytes();
        if bytes.len() < 2 || bytes[0] != b'(' || bytes[bytes.len() - 1] != b')' {
            return t;
        }
        let (mut depth, mut quote, mut ok) = (0usize, 0u8, true);
        for (idx, &b) in bytes.iter().enumerate() {
            let _ = step_expr_delims(b, &mut depth, &mut quote);
            if quote == 0 && b == b')' && depth == 0 && idx + 1 < bytes.len() {
                ok = false;
                break;
            }
        }
        if ok && depth == 0 {
            s = &t[1..t.len() - 1];
        } else {
            return t;
        }
    }
}

fn split_top_level_binop<'a>(expr: &'a str, op: &[u8; 2]) -> Vec<&'a str> {
    let bytes = expr.as_bytes();
    let (mut parts, mut start, mut depth, mut quote, mut i) = (Vec::new(), 0, 0usize, 0u8, 0);
    while i < bytes.len() {
        if !step_expr_delims(bytes[i], &mut depth, &mut quote)
            && depth == 0
            && i + 1 < bytes.len()
            && &bytes[i..i + 2] == op
        {
            parts.push(expr[start..i].trim());
            i += 2;
            start = i;
            continue;
        }
        i += 1;
    }
    parts.push(expr[start..].trim());
    parts
}

/// Evaluates whether a GitHub Actions boolean `if:` expression guarantees `atom_ok` across every
/// logical `||` disjunct (requiring at least one `&&` conjunct in each disjunct to satisfy
/// `atom_ok` after whitespace removal, lowercasing, and `"` -> `'` normalization).
pub fn gh_expr_guarantees(if_expr: &str, atom_ok: fn(&str) -> bool) -> bool {
    fn eval(expr: &str, atom_ok: fn(&str) -> bool) -> bool {
        let trimmed = strip_balanced_outer_parens(expr);
        if trimmed.is_empty() {
            return false;
        }
        let disjuncts = split_top_level_binop(trimmed, b"||");
        if disjuncts.len() > 1 {
            return disjuncts.iter().all(|d| eval(d, atom_ok));
        }
        let conjuncts = split_top_level_binop(trimmed, b"&&");
        if conjuncts.len() > 1 {
            return conjuncts.iter().any(|c| eval(c, atom_ok));
        }
        let norm: String = trimmed
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .map(|c| {
                if c == '"' {
                    '\''
                } else {
                    c.to_ascii_lowercase()
                }
            })
            .collect();
        atom_ok(&norm)
    }
    let inner = unquote_yaml_scalar(if_expr).trim();
    let body = inner
        .strip_prefix("${{")
        .and_then(|s| s.strip_suffix("}}"))
        .map_or(inner, str::trim);
    eval(body, atom_ok)
}

/// Parsed step metadata inside a GitHub Actions workflow job.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ParsedWorkflowStep {
    /// 1-based line number of the `- ` step header.
    pub line: usize,
    /// Optional unquoted `name:` scalar.
    pub name: Option<String>,
    /// Optional `if:` expression (including folded/literal block scalars).
    pub if_expr: Option<String>,
    /// Optional lowercased `shell:` value.
    pub shell: Option<String>,
    /// Whether this step contains a `run:` command.
    pub has_run: bool,
}

/// Parsed job metadata inside a GitHub Actions workflow file.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ParsedWorkflowJob {
    /// Job identifier under `jobs:`.
    pub id: String,
    /// Optional job-level `if:` expression.
    pub if_expr: Option<String>,
    /// Whether `runs-on:` directly names a Windows runner.
    pub runs_on_has_windows: bool,
    /// Whether `runs-on:` references a `matrix.*` expression.
    pub runs_on_uses_matrix: bool,
    /// Whether the `strategy:` block references a Windows runner.
    pub matrix_has_windows: bool,
    /// Optional job-level `defaults.run.shell` value (lowercased).
    pub job_default_shell: Option<String>,
    /// Ordered list of steps under `steps:`.
    pub steps: Vec<ParsedWorkflowStep>,
}

/// Parsed top-level GitHub Actions workflow structure.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ParsedWorkflow {
    /// Optional workflow-level `defaults.run.shell` value (lowercased).
    pub default_shell: Option<String>,
    /// Ordered list of jobs under `jobs:`.
    pub jobs: Vec<ParsedWorkflowJob>,
}

#[derive(Clone, Copy)]
enum WfBlockTarget {
    Skip,
    JobIf,
    StepIf,
}

enum WfJobSection {
    None,
    RunsOnList,
    Strategy,
    Defaults(Option<usize>),
    Steps(Option<usize>, Option<usize>),
}

fn set_non_empty(slot: &mut Option<String>, val: String) {
    if !val.is_empty() {
        *slot = Some(val);
    }
}

fn scan_wf_defaults_shell(
    trimmed: &str,
    indent: usize,
    run_indent: &mut Option<usize>,
    out_shell: &mut Option<String>,
    block_scalar: &mut Option<(usize, WfBlockTarget)>,
) {
    let Some((key, val_part)) = split_yaml_mapping_entry(trimmed) else {
        return;
    };
    if is_yaml_block_scalar_header(val_part) {
        *block_scalar = Some((indent, WfBlockTarget::Skip));
    } else if key == "run" && val_part.is_empty() {
        *run_indent = Some(indent);
    } else if let Some(run_ind) = *run_indent {
        if indent <= run_ind {
            *run_indent = None;
        } else if key == "shell" {
            set_non_empty(
                out_shell,
                unquote_yaml_scalar(val_part).to_ascii_lowercase(),
            );
        }
    }
}

fn apply_wf_step_kv(
    step: &mut ParsedWorkflowStep,
    key: &str,
    val_part: &str,
    key_indent: usize,
    block_scalar: &mut Option<(usize, WfBlockTarget)>,
) {
    let is_block = is_yaml_block_scalar_header(val_part);
    match key {
        "name" if !is_block => set_non_empty(&mut step.name, unquote_yaml_scalar(val_part).into()),
        "if" if is_block => {
            step.if_expr = Some(String::new());
            *block_scalar = Some((key_indent, WfBlockTarget::StepIf));
        }
        "if" => set_non_empty(&mut step.if_expr, unquote_yaml_scalar(val_part).into()),
        "shell" if !is_block => {
            set_non_empty(
                &mut step.shell,
                unquote_yaml_scalar(val_part).to_ascii_lowercase(),
            );
        }
        "run" => {
            step.has_run = true;
            if is_block {
                *block_scalar = Some((key_indent, WfBlockTarget::Skip));
            }
        }
        _ if is_block => *block_scalar = Some((key_indent, WfBlockTarget::Skip)),
        _ => {}
    }
}

/// Parses workflow-level `defaults.run.shell` and per-job `if`/`runs-on`/`strategy`/`defaults`/
/// `steps` metadata from a GitHub Actions workflow YAML file, safely skipping literal/folded block
/// scalar bodies (such as `run: |` shell scripts).
pub fn parse_workflow_yaml(yaml: &str) -> ParsedWorkflow {
    let (mut out, mut top_defaults_run, mut in_jobs) = (ParsedWorkflow::default(), None, false);
    let (mut current_job, mut job_key_indent) = (None::<ParsedWorkflowJob>, None::<usize>);
    let (mut section, mut block_scalar) = (WfJobSection::None, None::<(usize, WfBlockTarget)>);

    for (idx, raw_line) in yaml.lines().enumerate() {
        let (lineno, trimmed) = (idx + 1, raw_line.trim());
        let indent = raw_line.bytes().take_while(|&b| b == b' ').count();

        if let Some((parent_indent, target)) = block_scalar {
            if trimmed.is_empty() {
                continue;
            }
            if indent > parent_indent {
                let dest = match target {
                    WfBlockTarget::JobIf => current_job.as_mut().map(|j| &mut j.if_expr),
                    WfBlockTarget::StepIf => current_job
                        .as_mut()
                        .and_then(|j| j.steps.last_mut())
                        .map(|s| &mut s.if_expr),
                    WfBlockTarget::Skip => None,
                };
                if let Some(slot) = dest {
                    let buf = slot.get_or_insert_with(String::new);
                    if !buf.is_empty() {
                        buf.push(' ');
                    }
                    buf.push_str(trimmed);
                }
                continue;
            }
            block_scalar = None;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        if indent == 0 {
            if let Some(job) = current_job.take() {
                out.jobs.push(job);
            }
            (top_defaults_run, in_jobs, job_key_indent, section) =
                (None, false, None, WfJobSection::None);
            if let Some((key, val_part)) = split_yaml_mapping_entry(trimmed) {
                if is_yaml_block_scalar_header(val_part) {
                    block_scalar = Some((0, WfBlockTarget::Skip));
                } else if key == "defaults" {
                    top_defaults_run = Some(None);
                } else if key == "jobs" {
                    in_jobs = true;
                }
            }
            continue;
        }

        if let Some(run_ind) = top_defaults_run.as_mut() {
            scan_wf_defaults_shell(
                trimmed,
                indent,
                run_ind,
                &mut out.default_shell,
                &mut block_scalar,
            );
            continue;
        }
        if !in_jobs {
            continue;
        }

        if indent == 2
            && !trimmed.starts_with("- ")
            && let Some((job_id, val_part)) = split_yaml_mapping_entry(trimmed)
            && val_part.is_empty()
            && !job_id.is_empty()
            && job_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            if let Some(job) = current_job.take() {
                out.jobs.push(job);
            }
            current_job = Some(ParsedWorkflowJob {
                id: job_id.to_string(),
                ..ParsedWorkflowJob::default()
            });
            (job_key_indent, section) = (None, WfJobSection::None);
            continue;
        }

        let Some(job) = current_job.as_mut() else {
            continue;
        };
        if indent == *job_key_indent.get_or_insert(indent) && !trimmed.starts_with("- ") {
            section = WfJobSection::None;
            if let Some((key, val_part)) = split_yaml_mapping_entry(trimmed) {
                let is_block = is_yaml_block_scalar_header(val_part);
                match key {
                    "if" if is_block => {
                        job.if_expr = Some(String::new());
                        block_scalar = Some((indent, WfBlockTarget::JobIf));
                    }
                    "if" => set_non_empty(&mut job.if_expr, unquote_yaml_scalar(val_part).into()),
                    "runs-on" if !is_block => {
                        let low = strip_yaml_inline_comment(val_part).to_ascii_lowercase();
                        if low.is_empty() {
                            section = WfJobSection::RunsOnList;
                        } else {
                            job.runs_on_has_windows |= low.contains("windows");
                            job.runs_on_uses_matrix |= low.contains("matrix.");
                        }
                    }
                    "strategy" => section = WfJobSection::Strategy,
                    "defaults" => section = WfJobSection::Defaults(None),
                    "steps" => section = WfJobSection::Steps(None, None),
                    _ if is_block => block_scalar = Some((indent, WfBlockTarget::Skip)),
                    _ => {}
                }
            }
            continue;
        }

        match &mut section {
            WfJobSection::None => {}
            WfJobSection::RunsOnList => {
                let low = strip_yaml_inline_comment(trimmed).to_ascii_lowercase();
                job.runs_on_has_windows |= low.contains("windows");
                job.runs_on_uses_matrix |= low.contains("matrix.");
            }
            WfJobSection::Strategy => {
                job.matrix_has_windows |= strip_yaml_inline_comment(trimmed)
                    .to_ascii_lowercase()
                    .contains("windows");
            }
            WfJobSection::Defaults(run_ind) => {
                scan_wf_defaults_shell(
                    trimmed,
                    indent,
                    run_ind,
                    &mut job.job_default_shell,
                    &mut block_scalar,
                );
            }
            WfJobSection::Steps(item_indent, key_indent) => {
                if (trimmed == "-" || trimmed.starts_with("- "))
                    && indent == *item_indent.get_or_insert(indent)
                {
                    let mut step = ParsedWorkflowStep {
                        line: lineno,
                        ..ParsedWorkflowStep::default()
                    };
                    if let Some(after_dash) = trimmed.strip_prefix('-') {
                        let spaces = after_dash.bytes().take_while(|&b| b == b' ').count();
                        let key_col = indent + 1 + spaces;
                        *key_indent = Some(key_col);
                        if let Some((k, v)) = split_yaml_mapping_entry(&after_dash[spaces..]) {
                            apply_wf_step_kv(&mut step, k, v, key_col, &mut block_scalar);
                        }
                    }
                    job.steps.push(step);
                } else if let Some(item_ind) = *item_indent
                    && indent > item_ind
                    && let Some(step) = job.steps.last_mut()
                    && let Some((k, v)) = split_yaml_mapping_entry(trimmed)
                {
                    if indent == *key_indent.get_or_insert(indent) {
                        apply_wf_step_kv(step, k, v, indent, &mut block_scalar);
                    } else if is_yaml_block_scalar_header(v) {
                        block_scalar = Some((indent, WfBlockTarget::Skip));
                    }
                }
            }
        }
    }
    if let Some(job) = current_job.take() {
        out.jobs.push(job);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_toml_table_parser_respects_boundaries_comments_quotes_and_rejects_errors() {
        let manifest = r#"
[package]
name = "demo"
role = "wrong_table_must_not_bleed"

[package.metadata.liminika]
# inline and full-line comments
role = "core_runtime" # trailing comment with [fake]
envelope_profile = "core_no_std"
unsafe_policy = "forbid"
tags = [
    "alpha#not_comment",
    "beta",
]

[package.metadata.other]
role = "other_table_must_not_bleed"
"#;
        let tbl = parse_toml_table_kv(manifest, "package.metadata.liminika")
            .expect("valid toml")
            .expect("section present");
        assert_eq!(
            tbl.get("role").and_then(TomlValue::as_str),
            Some("core_runtime")
        );
        assert_eq!(
            tbl.get("envelope_profile").and_then(TomlValue::as_str),
            Some("core_no_std")
        );
        assert_eq!(
            tbl.get("unsafe_policy").and_then(TomlValue::as_str),
            Some("forbid")
        );
        assert_eq!(
            tbl.get("tags"),
            Some(&TomlValue::StrArray(vec![
                "alpha#not_comment".to_string(),
                "beta".to_string()
            ]))
        );
        assert_eq!(tbl.len(), 4);

        let dup = "[package.metadata.liminika]\nrole = \"a\"\nrole = \"b\"\n";
        assert!(parse_toml_table_kv(dup, "package.metadata.liminika").is_err());

        let unclosed = "[package.metadata.liminika]\nrole = \"unterminated\n";
        assert!(parse_toml_table_kv(unclosed, "package.metadata.liminika").is_err());

        let absent = "[package]\nname = \"demo\"\n";
        assert_eq!(
            parse_toml_table_kv(absent, "package.metadata.liminika").expect("ok"),
            None
        );
    }
}
