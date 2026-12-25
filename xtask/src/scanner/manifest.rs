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

/// Parses a single `key = "value"` entry inside `[target_section]` of a TOML document.
pub fn parse_toml_section_value(text: &str, target_section: &str, key: &str) -> Option<String> {
    let mut section = String::new();
    for raw_line in text.lines() {
        let line = strip_hash_comment_line(raw_line).trim();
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
    let mut section = String::new();
    for raw_line in text.lines() {
        let line = strip_hash_comment_line(raw_line).trim();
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
        {
            return rhs.trim().parse::<f64>().ok();
        }
    }
    None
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
