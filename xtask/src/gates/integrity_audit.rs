// name: xtask/src/gates/integrity_audit.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Long-term code integrity hygiene, offline `INV-03` frozen archive SHA-256 & `CITATION.cff`
//! validation, `.gitignore` required-patterns guard, and public Markdown terminology/tone gates
//! driven strictly by [`crate::envelope`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::envelope::{
    ADAPTER_FORBIDDEN_MODEL_TOKENS, ALLOWED_FFI_UNSAFE_FILES, COMPANION_FORBIDDEN_EXACT_WORDS,
    CONSTITUTIONAL_BANNED_VOCAB, COPYLEFT_FORBIDDEN_TOKENS, CrateSpec, EXCISION_MAP_REL_PATH,
    FROZEN_ARCHIVE_PATHS, FROZEN_ARCHIVE_SHA256_MANIFEST, ISOLATED_HYGIENE_DIRS, LIB_STDOUT_MACROS,
    LIMINIKA_BINARY_CONTAINER_EXTS, NONDETERMINISTIC_API_IDENTS, NORMALIZED_FORBIDDEN_COMPOUNDS,
    NORMALIZED_FORBIDDEN_DOT_EXTS, NORMALIZED_FORBIDDEN_WORDS, PROD_PANIC_MACROS,
    PROD_PANIC_METHODS, PUBLIC_DOC_EXCLAMATION_ALLOWLIST, PUBLIC_DOC_FORBIDDEN_TOKENS,
    PUBLIC_DOC_HYPE_WORDS, REQUIRED_GITIGNORE_PATTERNS, WORKSPACE_CRATES, WorkspaceTier,
};
use crate::gates::constitution::scan_disallowed_allow_or_expect_parsed;
use crate::gates::purity::check_file_basic_hygiene;
use crate::gates::workflow_audit::audit_yaml_syntax_traps;
use crate::scanner::{
    ParsedRustFile, RepoTree, collect_all_files, contains_ascii_word_or_token, iter_idents,
    line_number_at, rel_posix, scan_two_stage_forbidden_line, sha256_hex, skip_ws,
};

/// Offline `INV-03` check verifying every file under [`FROZEN_ARCHIVE_PATHS`] matches
/// [`FROZEN_ARCHIVE_SHA256_MANIFEST`] exactly (catches modifications, deletions, or rogue files).
pub fn check_frozen_archive_integrity(repo_root: &Path) -> Vec<String> {
    let mut expected: BTreeMap<&str, &str> = BTreeMap::new();
    for &(rel, digest) in FROZEN_ARCHIVE_SHA256_MANIFEST {
        expected.insert(rel, digest);
    }

    let mut actual_files = Vec::new();
    for &frozen in FROZEN_ARCHIVE_PATHS {
        let target = repo_root.join(frozen.trim_end_matches('/'));
        if target.is_dir() {
            collect_all_files(&target, &mut actual_files);
        } else if target.is_file() {
            actual_files.push(target);
        }
    }
    actual_files.sort_by_key(|p| rel_posix(repo_root, p));

    let mut violations = Vec::new();
    let mut seen = BTreeSet::new();
    for path in actual_files {
        let rel = rel_posix(repo_root, &path);
        seen.insert(rel.clone());
        let Some(&want_hex) = expected.get(rel.as_str()) else {
            violations.push(format!(
                "Frozen archive gate (INV-03): unexpected file `{rel}` inside frozen archive path"
            ));
            continue;
        };
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                violations.push(format!(
                    "Frozen archive gate (INV-03): failed to read `{rel}`: {e}"
                ));
                continue;
            }
        };
        let got_hex = sha256_hex(&bytes);
        if got_hex != want_hex {
            violations.push(format!(
                "Frozen archive gate (INV-03): SHA-256 mismatch for `{rel}` \
                 (expected {want_hex}, got {got_hex})"
            ));
        }
    }

    for &rel in expected.keys() {
        if !seen.contains(rel) {
            violations.push(format!(
                "Frozen archive gate (INV-03): missing frozen archive file `{rel}`"
            ));
        }
    }
    violations
}

fn unquote_cff_scalar(raw: &str) -> &str {
    let s = raw.trim();
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

fn is_valid_iso_date(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return false;
    }
    let (Ok(y), Ok(m), Ok(d)) = (
        s[0..4].parse::<u16>(),
        s[5..7].parse::<u8>(),
        s[8..10].parse::<u8>(),
    ) else {
        return false;
    };
    (1900..=2999).contains(&y) && (1..=12).contains(&m) && (1..=31).contains(&d)
}

/// Offline zero-dependency CFF v1.2.0 schema and YAML syntax validator for `CITATION.cff`
/// (replaces external `pip install cffconvert==2.0.0` CI dependency while keeping `CITATION.cff`
/// strictly untouched).
pub fn audit_citation_cff_schema(yaml: &str) -> Vec<String> {
    let mut violations = Vec::new();
    if yaml.contains('\r') {
        violations
            .push("Citation CFF gate: CITATION.cff must use pure LF line endings".to_string());
    }
    violations.extend(audit_yaml_syntax_traps("CITATION.cff", yaml));

    let mut top_values: BTreeMap<String, String> = BTreeMap::new();
    let mut current_top: Option<String> = None;
    let mut author_entries = 0usize;
    let mut license_entries: Vec<String> = Vec::new();
    let mut pref_keys: BTreeMap<String, String> = BTreeMap::new();
    let mut pref_authors = 0usize;
    let mut in_pref_authors = false;

    for (idx, raw_line) in yaml.lines().enumerate() {
        let lineno = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = raw_line.bytes().take_while(|&b| b == b' ').count();
        if indent == 0 {
            in_pref_authors = false;
            let Some((key, val)) = trimmed.split_once(':') else {
                violations.push(format!(
                    "Citation CFF gate: CITATION.cff:{lineno}: expected top-level `key: value`"
                ));
                continue;
            };
            let k = key.trim().to_string();
            let v = unquote_cff_scalar(val).to_string();
            if top_values.insert(k.clone(), v.clone()).is_some() {
                violations.push(format!(
                    "Citation CFF gate: CITATION.cff:{lineno}: duplicate top-level key `{k}`"
                ));
            }
            if k == "license" && !v.is_empty() {
                license_entries.push(v);
            }
            current_top = Some(k);
            continue;
        }
        match current_top.as_deref() {
            Some("authors") => {
                if let Some(item) = trimmed.strip_prefix("- ") {
                    let body = item.trim();
                    if body.starts_with("name:")
                        || body.starts_with("family-names:")
                        || body.starts_with("given-names:")
                        || body.starts_with("entity-name:")
                    {
                        author_entries += 1;
                    }
                }
            }
            Some("license") => {
                if let Some(item) = trimmed.strip_prefix("- ") {
                    let val = unquote_cff_scalar(item);
                    if !val.is_empty() {
                        license_entries.push(val.to_string());
                    }
                }
            }
            Some("preferred-citation") => {
                if indent == 2 {
                    in_pref_authors = false;
                    if let Some((k, v)) = trimmed.split_once(':') {
                        let key = k.trim().to_string();
                        if key == "authors" {
                            in_pref_authors = true;
                        }
                        pref_keys.insert(key, unquote_cff_scalar(v).to_string());
                    }
                } else if in_pref_authors && trimmed.starts_with("- ") {
                    pref_authors += 1;
                }
            }
            _ => {}
        }
    }

    match top_values.get("cff-version").map(String::as_str) {
        Some("1.2.0") => {}
        other => violations.push(format!(
            "Citation CFF gate: `cff-version` must be `1.2.0`, got `{other:?}`"
        )),
    }
    for req in ["message", "title"] {
        if top_values.get(req).is_none_or(|v| v.is_empty()) {
            violations.push(format!(
                "Citation CFF gate: missing non-empty required CFF v1.2.0 key `{req}`"
            ));
        }
    }
    if !top_values.contains_key("authors") || author_entries == 0 {
        violations.push(
            "Citation CFF gate: required `authors` list must contain at least one author entry"
                .to_string(),
        );
    }
    if let Some(date) = top_values.get("date-released")
        && !is_valid_iso_date(date)
    {
        violations.push(format!(
            "Citation CFF gate: `date-released` must be ISO YYYY-MM-DD, got `{date}`"
        ));
    }
    for url_key in ["url", "repository-code"] {
        if let Some(u) = top_values.get(url_key)
            && !(u.starts_with("https://") || u.starts_with("http://"))
        {
            violations.push(format!(
                "Citation CFF gate: `{url_key}` must start with https:// or http://, got `{u}`"
            ));
        }
    }
    if top_values.contains_key("license") && license_entries.is_empty() {
        violations.push("Citation CFF gate: `license` declared with zero entries".to_string());
    }
    for lic in &license_entries {
        let lower = lic.to_ascii_lowercase();
        for &bad in COPYLEFT_FORBIDDEN_TOKENS {
            if lower.contains(&bad.to_ascii_lowercase()) {
                violations.push(format!(
                    "Citation CFF gate: disallowed copyleft license `{lic}`"
                ));
            }
        }
    }
    if top_values.contains_key("preferred-citation") {
        for req in ["type", "title"] {
            if pref_keys.get(req).is_none_or(|v| v.is_empty()) {
                violations.push(format!(
                    "Citation CFF gate: `preferred-citation` missing required `{req}`"
                ));
            }
        }
        if pref_authors == 0 {
            violations.push(
                "Citation CFF gate: `preferred-citation.authors` must have >= 1 entry".to_string(),
            );
        }
        if let Some(yr) = pref_keys.get("year")
            && !yr.parse::<u16>().is_ok_and(|y| (1900..=2999).contains(&y))
        {
            violations.push(format!(
                "Citation CFF gate: invalid `preferred-citation.year` `{yr}`"
            ));
        }
    }
    violations
}

/// Offline `INV-03` schema check reading `CITATION.cff` from `repo_root`.
pub fn check_citation_cff_schema(repo_root: &Path) -> Vec<String> {
    let path = repo_root.join("CITATION.cff");
    match fs::read_to_string(&path) {
        Ok(yaml) => audit_citation_cff_schema(&yaml),
        Err(e) => vec![format!(
            "Citation CFF gate: failed to read `CITATION.cff`: {e}"
        )],
    }
}

fn scan_nondeterministic_hash_collections_code(code: &str, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for (offset, ident) in iter_idents(code) {
        if matches!(ident, "HashMap" | "HashSet") {
            let lineno = line_number_at(code, offset);
            violations.push(format!(
                "Determinism gate: {rel_path}:{lineno}: non-deterministic `{ident}` is forbidden \
                 in Rank 0/1 System production code (use `BTreeMap`/`BTreeSet`)"
            ));
        }
    }
    violations
}

/// Scans production source for non-deterministic stdlib APIs (`HashMap`, `HashSet`, `SystemTime`,
/// `Instant`, `std::env`).
#[cfg(test)]
pub fn scan_nondeterministic_apis(raw_source: &str, rel_path: &str) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_nondeterministic_apis_parsed(&parsed, rel_path)
}

fn scan_nondeterministic_apis_parsed(parsed: &ParsedRustFile, rel_path: &str) -> Vec<String> {
    let code = parsed.prod_code();
    let mut violations = Vec::new();
    for (offset, ident) in iter_idents(code) {
        if NONDETERMINISTIC_API_IDENTS.contains(&ident) {
            let lineno = line_number_at(code, offset);
            violations.push(format!(
                "Determinism gate: {rel_path}:{lineno}: non-deterministic API `{ident}` is \
                 forbidden in pure core/projection production code"
            ));
        }
    }
    for (line, sub, _, _) in parsed.ir.iter_prod_std_cap_refs(&parsed.source) {
        if sub == "env" {
            let msg = format!(
                "Determinism gate: {rel_path}:{line}: `std::env` is forbidden in pure \
                 core/projection production code"
            );
            if !violations.contains(&msg) {
                violations.push(msg);
            }
        }
    }
    violations
}

/// Scans non-test production source for panic sources (`.unwrap(`, `.unwrap_unchecked(`,
/// `.expect(`, `panic!(`, `todo!(`, `unimplemented!(`).
#[cfg(test)]
pub fn scan_prod_panic_sources(raw_source: &str, rel_path: &str) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_prod_panic_sources_code(parsed.prod_code(), rel_path)
}

fn scan_prod_panic_sources_code(code: &str, rel_path: &str) -> Vec<String> {
    let bytes = code.as_bytes();
    let mut violations = Vec::new();
    for (offset, ident) in iter_idents(code) {
        let after = skip_ws(bytes, offset + ident.len());
        if PROD_PANIC_MACROS.contains(&ident) && bytes.get(after) == Some(&b'!') {
            let lineno = line_number_at(code, offset);
            violations.push(format!(
                "Panic-free gate: {rel_path}:{lineno}: `{ident}!` is forbidden in production code"
            ));
        } else if PROD_PANIC_METHODS.contains(&ident) && bytes.get(after) == Some(&b'(') {
            let mut before = offset;
            while before > 0 && bytes[before - 1].is_ascii_whitespace() {
                before -= 1;
            }
            if before > 0 && bytes[before - 1] == b'.' {
                let lineno = line_number_at(code, offset);
                violations.push(format!(
                    "Panic-free gate: {rel_path}:{lineno}: `.{ident}()` is forbidden in \
                     production code"
                ));
            }
        }
    }
    violations
}

/// Scans non-test library production source for stdout/stderr debug macros (`println!`, `eprintln!`,
/// `print!`, `eprint!`, `dbg!`).
#[cfg(test)]
pub fn scan_lib_stdout_macros(raw_source: &str, rel_path: &str) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_lib_stdout_macros_code(parsed.prod_code(), rel_path)
}

fn scan_lib_stdout_macros_code(code: &str, rel_path: &str) -> Vec<String> {
    let bytes = code.as_bytes();
    let mut violations = Vec::new();
    for (offset, ident) in iter_idents(code) {
        if LIB_STDOUT_MACROS.contains(&ident) {
            let after = skip_ws(bytes, offset + ident.len());
            if bytes.get(after) == Some(&b'!') {
                let lineno = line_number_at(code, offset);
                violations.push(format!(
                    "Library stdout gate: {rel_path}:{lineno}: `{ident}!` is forbidden in library \
                     production code"
                ));
            }
        }
    }
    violations
}

/// Rejects `#[derive(...Debug...)]` (including `cfg_attr(..., derive(...Debug...))`) on any
/// `struct`/`enum` whose body holds a `Zeroizing` member using cached [`ParsedRustFile`] type defs.
#[cfg(test)]
pub fn scan_secret_debug_derives(raw_source: &str, rel_path: &str) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_secret_debug_derives_parsed(&parsed, rel_path)
}

fn scan_secret_debug_derives_parsed(parsed: &ParsedRustFile, rel_path: &str) -> Vec<String> {
    parsed
        .prod_type_defs()
        .iter()
        .filter(|def| {
            def.derives.iter().any(|t| t == "Debug")
                && def.body_type_idents.iter().any(|(_, id)| id == "Zeroizing")
        })
        .map(|def| {
            format!(
                "Secret Debug gate: {rel_path}:{}: `#[derive(...Debug...)]` is forbidden on \
                 types holding `Zeroizing` secret material (implement redacted `fmt::Debug`)",
                def.line
            )
        })
        .collect()
}

/// Scans non-test executable code AND string literals (excluding comments) inside
/// `adapters/{llm,projection}/src/` for hardcoded model names or evaluation probe tokens.
#[cfg(test)]
pub fn scan_adapter_model_hardcoding(raw_source: &str, rel_path: &str) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_adapter_model_hardcoding_parsed(&parsed, rel_path)
}

fn scan_adapter_model_hardcoding_parsed(parsed: &ParsedRustFile, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for (idx, line) in parsed.prod_no_comments().lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        for &tok in ADAPTER_FORBIDDEN_MODEL_TOKENS {
            if contains_ascii_word_or_token(&lower, tok) {
                violations.push(format!(
                    "Anti-overfitting gate: {rel_path}:{}: disallowed model/probe literal `{tok}` \
                     in adapter production code",
                    idx + 1
                ));
            }
        }
    }
    violations
}

/// Enforces LF, two-line SPDX header, `<= 120` cols, `< 2,000` prod LOC, zero raw CJK, and zero
/// `#[allow(...)]`/`#[expect(...)]` across isolated `archive/eval/candle_eval/{src,tests}/` and
/// `fuzz/fuzz_targets/`.
pub fn check_isolated_crate_hygiene(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    for &iso_dir in ISOLATED_HYGIENE_DIRS {
        for rel in tree.rs_files_under(iso_dir) {
            let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
                violations.push(format!("Isolated hygiene gate: failed to read `{rel}`"));
                continue;
            };
            violations.extend(check_file_basic_hygiene(
                &parsed,
                rel,
                "Isolated hygiene gate",
                true,
            ));
            violations.extend(scan_disallowed_allow_or_expect_parsed(&parsed, rel, false));
        }
    }
    violations
}

/// Pure validator verifying every required `.gitignore` protection pattern in
/// [`REQUIRED_GITIGNORE_PATTERNS`] plus every `*.<ext>` derived from the single-SSOT
/// [`LIMINIKA_BINARY_CONTAINER_EXTS`] is present as an active non-comment line and is never
/// negated by an exact `!<pattern>` rule (while preserving legitimate unrelated negations such as
/// `!.env.example` or `!apps/liminika/models/.gitkeep`).
pub fn audit_gitignore_required_patterns(raw: &str) -> Vec<String> {
    let mut violations = Vec::new();
    if raw.contains('\r') {
        violations.push("Gitignore gate: `.gitignore` must use pure LF line endings".to_string());
    }
    let active_lines: BTreeSet<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    let mut required: Vec<String> = REQUIRED_GITIGNORE_PATTERNS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    for &ext in LIMINIKA_BINARY_CONTAINER_EXTS {
        required.push(format!("*.{ext}"));
    }
    for pattern in &required {
        if !active_lines.contains(pattern.as_str()) {
            violations.push(format!(
                "Gitignore gate: `.gitignore` is missing required ignore pattern `{pattern}`"
            ));
        }
        let negated = format!("!{pattern}");
        if active_lines.contains(negated.as_str()) {
            violations.push(format!(
                "Gitignore gate: `.gitignore` must not negate required ignore pattern `{negated}`"
            ));
        }
    }
    violations
}

/// Pure validator verifying `.gitattributes` uses pure LF and marks every extension in the
/// single-SSOT [`LIMINIKA_BINARY_CONTAINER_EXTS`] strictly as `binary` (and never `text`).
pub fn audit_gitattributes_required_binary_patterns(raw: &str) -> Vec<String> {
    let mut violations = Vec::new();
    if raw.contains('\r') {
        violations
            .push("Gitattributes gate: `.gitattributes` must use pure LF line endings".to_string());
    }
    let mut attrs_by_glob: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for line in raw.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_ascii_whitespace();
        if let Some(glob) = parts.next() {
            attrs_by_glob.entry(glob).or_default().extend(parts);
        }
    }
    for &ext in LIMINIKA_BINARY_CONTAINER_EXTS {
        let glob = format!("*.{ext}");
        let attrs = attrs_by_glob.get(glob.as_str());
        let has_binary = attrs.is_some_and(|list| list.contains(&"binary"));
        let has_text = attrs.is_some_and(|list| {
            list.iter()
                .any(|a| *a == "text" || a.starts_with("text=") || a.starts_with("eol="))
        });
        if !has_binary || has_text {
            violations.push(format!(
                "Gitattributes gate: `.gitattributes` must mark `{glob}` strictly as `binary`"
            ));
        }
    }
    violations
}

/// Scans non-frozen source files or public Markdown docs for transient internal audit labels
/// (`AUD-<digits>` or `AUD<digits>-<digits>`) while ignoring normal English words such as
/// `AUDIT`, `AUDIO`, or `AUDIENCE`.
pub fn scan_transient_audit_labels(text: &str, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i + 4 < bytes.len() {
            if &bytes[i..i + 3] == b"AUD" {
                let left_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
                if left_ok {
                    let mut j = i + 3;
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                    if j + 1 < bytes.len() && bytes[j] == b'-' && bytes[j + 1].is_ascii_digit() {
                        let mut end = j + 1;
                        while end < bytes.len() && bytes[end].is_ascii_digit() {
                            end += 1;
                        }
                        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
                        if right_ok {
                            let label = &line[i..end];
                            violations.push(format!(
                                "Transient label gate: {rel_path}:{}: internal audit label \
                                 `{label}` must not remain in source or public docs",
                                idx + 1
                            ));
                            i = end;
                            continue;
                        }
                    }
                }
            }
            i += 1;
        }
    }
    violations
}

/// Verifies that the workspace `.gitignore` preserves every mandatory exclusion pattern.
pub fn check_gitignore_required_patterns(repo_root: &Path) -> Vec<String> {
    let path = repo_root.join(".gitignore");
    match fs::read_to_string(&path) {
        Ok(raw) => audit_gitignore_required_patterns(&raw),
        Err(e) => vec![format!("Gitignore gate: failed to read `.gitignore`: {e}")],
    }
}

/// Verifies that the workspace `.gitattributes` marks every binary container extension as `binary`.
pub fn check_gitattributes_required_binary_patterns(repo_root: &Path) -> Vec<String> {
    let path = repo_root.join(".gitattributes");
    match fs::read_to_string(&path) {
        Ok(raw) => audit_gitattributes_required_binary_patterns(&raw),
        Err(e) => vec![format!(
            "Gitattributes gate: failed to read `.gitattributes`: {e}"
        )],
    }
}

fn strip_inline_backticks(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_tick = false;
    for ch in line.chars() {
        if ch == '`' {
            in_tick = !in_tick;
            out.push(' ');
        } else if !in_tick {
            out.push(ch);
        }
    }
    out
}

fn strip_markdown_link_urls(line: &str) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b']' && i + 1 < bytes.len() && bytes[i + 1] == b'(' {
            out.push(']');
            i += 2;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                match bytes[i] {
                    b'(' => depth += 1,
                    b')' => depth -= 1,
                    _ => {}
                }
                i += 1;
            }
        } else {
            let ch = line[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn contains_internal_step_label(line: &str) -> bool {
    let bytes = line.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = line[pos..].find("Step ") {
        let start = pos + rel;
        let left_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let after = start + 5;
        if left_ok && after < bytes.len() && bytes[after].is_ascii_digit() {
            let next = after + 1;
            if next < bytes.len() && bytes[next].is_ascii_uppercase() {
                let end = next + 1;
                if end == bytes.len() || !bytes[end].is_ascii_alphanumeric() {
                    return true;
                }
            }
        }
        pos = start + 5;
    }
    false
}

/// Scans public Markdown prose (skipping fenced code blocks and inline backticks) for forbidden
/// terminology, companion-app vocabulary, internal step labels, promotional hype (including
/// standalone `magic`), and unescaped `!`.
pub fn scan_public_doc_prose(raw_md: &str, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let mut in_fence = false;

    for (idx, raw_line) in raw_md.lines().enumerate() {
        let trimmed = raw_line.trim_start();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let lineno = idx + 1;
        for hit in scan_two_stage_forbidden_line(
            raw_line,
            NORMALIZED_FORBIDDEN_COMPOUNDS,
            NORMALIZED_FORBIDDEN_WORDS,
            NORMALIZED_FORBIDDEN_DOT_EXTS,
        ) {
            violations.push(format!(
                "Public doc normalized gate: {rel_path}:{lineno}: forbidden {hit}"
            ));
        }
        for hit in scan_two_stage_forbidden_line(raw_line, &[], CONSTITUTIONAL_BANNED_VOCAB, &[]) {
            violations.push(format!(
                "Public doc constitutional vocab gate: {rel_path}:{lineno}: forbidden {hit}"
            ));
        }
        let prose = strip_inline_backticks(raw_line);
        let lower = prose.to_ascii_lowercase();

        for &tok in PUBLIC_DOC_FORBIDDEN_TOKENS {
            if contains_ascii_word_or_token(&lower, tok) {
                violations.push(format!(
                    "Public doc terminology gate: {rel_path}:{lineno}: forbidden term `{tok}`"
                ));
            }
        }
        for &exact in COMPANION_FORBIDDEN_EXACT_WORDS {
            if contains_ascii_word_or_token(&prose, exact) {
                violations.push(format!(
                    "Public doc terminology gate: {rel_path}:{lineno}: companion-only term \
                     `{exact}`"
                ));
            }
        }
        if contains_internal_step_label(&prose) {
            violations.push(format!(
                "Public doc terminology gate: {rel_path}:{lineno}: internal step label \
                 (`Step <N><A-Z>`) is forbidden in public docs"
            ));
        }
        for &hype in PUBLIC_DOC_HYPE_WORDS {
            if contains_ascii_word_or_token(&lower, hype) {
                violations.push(format!(
                    "Public doc tone gate: {rel_path}:{lineno}: promotional hype word `{hype}`"
                ));
            }
        }

        let mut cleaned = strip_markdown_link_urls(&prose);
        for &allowed in PUBLIC_DOC_EXCLAMATION_ALLOWLIST {
            cleaned = cleaned.replace(allowed, "");
        }
        cleaned = cleaned.replace("#![", "");
        cleaned = cleaned.replace("![", "");
        cleaned = cleaned.replace("[!NOTE]", "");
        cleaned = cleaned.replace("[!TIP]", "");
        cleaned = cleaned.replace("[!IMPORTANT]", "");
        cleaned = cleaned.replace("[!WARNING]", "");
        cleaned = cleaned.replace("[!CAUTION]", "");
        let t_clean = cleaned.trim();
        if (t_clean.starts_with("<!-- BEGIN:AUTO_") || t_clean.starts_with("<!-- END:AUTO_"))
            && t_clean.ends_with("-->")
        {
            cleaned = t_clean.replacen("<!--", "", 1);
        }
        if cleaned.contains('!') {
            violations.push(format!(
                "Public doc tone gate: {rel_path}:{lineno}: exclamation mark `!` is forbidden in \
                 neutral technical prose"
            ));
        }
    }

    violations
}

/// Checks every non-frozen `.md` file discovered in `tree` (excluding `docs/paper/`) for
/// terminology and neutral technical tone.
pub fn check_public_docs_terminology_and_tone(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    for file in &tree.files {
        if file.rel.starts_with("docs/paper/")
            || file.rel.starts_with("archive/")
            || file.rel == EXCISION_MAP_REL_PATH
        {
            continue;
        }
        if !file.rel.ends_with(".md") && !file.rel.ends_with(".MD") {
            continue;
        }
        let full = repo_root.join(&file.rel);
        let Ok(raw) = fs::read_to_string(&full) else {
            violations.push(format!("Public doc gate: failed to read `{}`", file.rel));
            continue;
        };
        violations.extend(scan_public_doc_prose(&raw, &file.rel));
        violations.extend(scan_transient_audit_labels(&raw, &file.rel));
    }
    violations
}

/// Runs long-term corrosion gates for a single workspace crate using the shared [`RepoTree`] cache.
pub fn check_single_crate_integrity(
    repo_root: &Path,
    tree: &RepoTree,
    spec: &CrateSpec,
) -> Vec<String> {
    let mut violations = Vec::new();
    for rel in tree.rs_files_under(spec.dir) {
        let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
            continue;
        };
        violations.extend(scan_transient_audit_labels(&parsed.source, rel));
        let is_test = rel.contains("/tests/");
        let allow_ffi_unsafe_attr = ALLOWED_FFI_UNSAFE_FILES.contains(&rel);
        if spec.envelope_profile != crate::envelope::EnvelopeProfile::VerificationEnvelope
            || !is_test
        {
            violations.extend(scan_disallowed_allow_or_expect_parsed(
                &parsed,
                rel,
                allow_ffi_unsafe_attr && !is_test,
            ));
        }
        if is_test || spec.tier == WorkspaceTier::Tooling {
            continue;
        }
        let code = parsed.prod_code();
        let is_example = rel.contains("/examples/");
        let is_rank0_or_1 = !is_example && spec.module_rank(rel).is_some_and(|r| r <= 1);
        if spec.zero_external_deps_transitive && is_rank0_or_1 {
            violations.extend(scan_nondeterministic_apis_parsed(&parsed, rel));
        } else if is_rank0_or_1 {
            violations.extend(scan_nondeterministic_hash_collections_code(code, rel));
        }
        violations.extend(scan_prod_panic_sources_code(code, rel));
        if !spec.has_bin && !is_example {
            violations.extend(scan_lib_stdout_macros_code(code, rel));
        }
        violations.extend(scan_secret_debug_derives_parsed(&parsed, rel));
        if spec.tier == WorkspaceTier::Adapter {
            violations.extend(scan_adapter_model_hardcoding_parsed(&parsed, rel));
        }
    }
    violations
}

/// Runs long-term corrosion gates across workspace crates (shared [`RepoTree`] `RustIr` cache):
/// non-determinism, production panics, library stdout/stderr leaks, secret `#[derive(Debug)]`,
/// global `#[allow/expect]`, and adapter model hardcoding.
pub fn check_code_integrity_hygiene(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    for spec in WORKSPACE_CRATES {
        violations.extend(check_single_crate_integrity(repo_root, tree, spec));
    }
    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_and_negative_controls_for_nondeterminism_panics_stdout_and_secret_debug() {
        let bad_det = "use std::collections::HashMap;\nuse std::env;\n\
            pub fn f() { let _ = SystemTime::now(); let _ = std::env::var(\"X\"); }\n";
        assert!(
            scan_nondeterministic_apis(bad_det, "substrate/interpretation/runtime/src/bad.rs")
                .len()
                >= 3
        );
        let ok_det = "use std::collections::BTreeMap;\n\
            pub fn f() -> BTreeMap<u32, u32> { BTreeMap::new() }\n\
            #[cfg(test)]\nmod tests { use std::collections::HashMap; }\n";
        assert!(
            scan_nondeterministic_apis(ok_det, "substrate/interpretation/runtime/src/ok.rs")
                .is_empty()
        );

        let bad_panic = "pub fn f(x: Option<u8>) -> u8 {\n\
            let _ = x.unwrap(); let _ = x.expect(\"e\"); panic!(\"boom\");\n}\n";
        assert_eq!(
            scan_prod_panic_sources(bad_panic, "substrate/abstraction/core/src/bad.rs").len(),
            3
        );
        let ok_panic = "pub fn f(x: Option<u8>) -> u8 { x.unwrap_or(0) }\n\
            #[cfg(test)]\nmod tests { fn t() { Some(1).unwrap(); panic!(); } }\n";
        assert!(
            scan_prod_panic_sources(ok_panic, "substrate/abstraction/core/src/ok.rs").is_empty()
        );

        let bad_print = "pub fn f() { println!(\"hi\"); dbg!(1); }\n";
        assert_eq!(
            scan_lib_stdout_macros(bad_print, "substrate/interpretation/runtime/src/bad.rs").len(),
            2
        );
        let ok_print = "pub fn f() -> &'static str { \"println!(no)\" }\n";
        assert!(
            scan_lib_stdout_macros(ok_print, "substrate/interpretation/runtime/src/ok.rs")
                .is_empty()
        );

        let bad_secret =
            "#[derive(Debug, Clone)]\npub struct LeakKey { seed: Zeroizing<[u8; 32]> }\n";
        assert_eq!(
            scan_secret_debug_derives(bad_secret, "platform/fs/src/bad.rs").len(),
            1
        );
        let bad_cfg_secret = concat!(
            "#[cfg_attr(all(), derive(Debug))]\n",
            "pub struct CfgLeakKey { seed: Zeroizing<[u8; 32]> }\n",
        );
        assert_eq!(
            scan_secret_debug_derives(bad_cfg_secret, "platform/fs/src/bad2.rs").len(),
            1
        );
        let ok_secret = "#[derive(Clone)]\npub struct SafeKey { seed: Zeroizing<[u8; 32]> }\n";
        assert!(scan_secret_debug_derives(ok_secret, "platform/fs/src/ok.rs").is_empty());

        let bad_model = "pub fn route() -> &'static str { \"phi-4\" }\n";
        assert_eq!(
            scan_adapter_model_hardcoding(bad_model, "adapters/llm/src/bad.rs").len(),
            1
        );
        let ok_model =
            "// Standard half-split layout (Llama / Phi-4 style).\npub fn route() -> u32 { 1 }\n";
        assert!(scan_adapter_model_hardcoding(ok_model, "adapters/llm/src/ok.rs").is_empty());
    }

    #[test]
    fn positive_and_negative_controls_for_frozen_sha256_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(FROZEN_ARCHIVE_PATHS.len(), 5);
        assert_eq!(FROZEN_ARCHIVE_SHA256_MANIFEST.len(), 11);
        assert!(
            FROZEN_ARCHIVE_SHA256_MANIFEST
                .iter()
                .any(|&(rel, _)| rel == "adapters/llm/src/pooling/startup_prior_probes.txt")
        );
    }

    #[test]
    fn positive_and_negative_controls_for_citation_cff_schema() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let live_hits = check_citation_cff_schema(root);
        assert!(
            live_hits.is_empty(),
            "live CITATION.cff failed offline CFF v1.2.0 gate: {live_hits:?}"
        );

        let bad_cff = concat!(
            "cff-version: 1.1.0\n",
            "title: \"\"\n",
            "title: \"Duplicate\"\n",
            "date-released: \"2026-13-99\"\n",
            "url: \"ftp://invalid.example\"\n",
            "preferred-citation:\n",
            "  year: notayear\n",
        );
        let bad_hits = audit_citation_cff_schema(bad_cff);
        assert!(bad_hits.iter().any(|m| m.contains("cff-version")));
        assert!(
            bad_hits
                .iter()
                .any(|m| m.contains("duplicate top-level key"))
        );
        assert!(
            bad_hits
                .iter()
                .any(|m| m.contains("required CFF v1.2.0 key `message`"))
        );
        assert!(bad_hits.iter().any(|m| m.contains("authors")));
        assert!(bad_hits.iter().any(|m| m.contains("date-released")));
        assert!(bad_hits.iter().any(|m| m.contains("https://")));
        assert!(bad_hits.iter().any(|m| m.contains("preferred-citation")));
    }

    #[test]
    fn positive_and_negative_controls_for_gitignore_and_gitattributes_ssot() {
        use crate::envelope::{
            ALLOWED_REPO_EXTENSIONS, BINARY_OR_NON_LF_EXTS, FORBIDDEN_REPO_EXTENSIONS,
        };

        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        // Single-SSOT cross-table consistency for all LiminiKa binary container extensions.
        for &ext in LIMINIKA_BINARY_CONTAINER_EXTS {
            assert!(
                BINARY_OR_NON_LF_EXTS.contains(&ext),
                "LIMINIKA_BINARY_CONTAINER_EXTS `{ext}` missing from BINARY_OR_NON_LF_EXTS"
            );
            assert!(
                FORBIDDEN_REPO_EXTENSIONS.contains(&ext),
                "LIMINIKA_BINARY_CONTAINER_EXTS `{ext}` missing from FORBIDDEN_REPO_EXTENSIONS"
            );
            assert!(
                !ALLOWED_REPO_EXTENSIONS.contains(&ext),
                "LIMINIKA_BINARY_CONTAINER_EXTS `{ext}` must not appear in ALLOWED_REPO_EXTENSIONS"
            );
        }

        let live_hits = check_gitignore_required_patterns(root);
        assert!(
            live_hits.is_empty(),
            "live .gitignore failed required patterns gate: {live_hits:?}"
        );
        let live_attr_hits = check_gitattributes_required_binary_patterns(root);
        assert!(
            live_attr_hits.is_empty(),
            "live .gitattributes failed binary container SSOT gate: {live_attr_hits:?}"
        );

        let missing_hits = audit_gitignore_required_patterns("target/\n# __pycache__/\n");
        assert!(missing_hits.iter().any(|m| m.contains("__pycache__/")));
        assert!(missing_hits.iter().any(|m| m.contains("fuzz/Cargo.lock")));
        assert!(missing_hits.iter().any(|m| m.contains(".scratch/")));
        assert!(missing_hits.iter().any(|m| m.contains("*.lmnkb")));
        assert!(missing_hits.iter().any(|m| m.contains("lmnk.conf")));

        let mut negated_raw = REQUIRED_GITIGNORE_PATTERNS.join("\n");
        for &ext in LIMINIKA_BINARY_CONTAINER_EXTS {
            negated_raw.push_str(&format!("\n*.{ext}"));
        }
        negated_raw.push_str("\n!.env.example\n!fuzz/Cargo.lock\n!*.ndjson\n!*.lmnkb\n");
        let neg_hits = audit_gitignore_required_patterns(&negated_raw);
        assert!(neg_hits.iter().any(|m| m.contains("!fuzz/Cargo.lock")));
        assert!(neg_hits.iter().any(|m| m.contains("!*.ndjson")));
        assert!(neg_hits.iter().any(|m| m.contains("!*.lmnkb")));
        assert!(!neg_hits.iter().any(|m| m.contains(".env.example")));

        // Mutation control for `.gitattributes`: missing `*.lmnkb binary` or marking as `text`
        // must fail closed.
        let attr_missing =
            "*.lmnkc binary\n*.lmnkl binary\n*.lmnkp binary\n*.lmsr binary\n*.lmsn binary\n";
        let attr_missing_hits = audit_gitattributes_required_binary_patterns(attr_missing);
        assert!(
            attr_missing_hits.iter().any(|m| m.contains("*.lmnkb")),
            "missing *.lmnkb binary must fail closed, got {attr_missing_hits:?}"
        );
        let attr_text_mut = format!("{attr_missing}*.lmnkb text eol=lf\n");
        let attr_text_hits = audit_gitattributes_required_binary_patterns(&attr_text_mut);
        assert!(
            attr_text_hits.iter().any(|m| m.contains("*.lmnkb")),
            "*.lmnkb marked text must fail closed, got {attr_text_hits:?}"
        );
    }

    #[test]
    fn positive_and_negative_controls_for_transient_audit_label_guard() {
        let clean = "// AUDIT log and AUDIO buffer for AUDIENCE verification.\n";
        assert!(scan_transient_audit_labels(clean, "docs/guides/shadow.md").is_empty());

        let dirty = concat!(
            "// Fix ",
            "AUD",
            "-01 and ",
            "AUD",
            "2-14 plus ",
            "AUD",
            "3-07.\n"
        );
        let hits = scan_transient_audit_labels(dirty, "substrate/abstraction/kernel/src/step.rs");
        assert_eq!(hits.len(), 3, "expected 3 transient label hits: {hits:?}");
    }

    #[test]
    fn positive_and_negative_controls_for_public_doc_terminology_and_tone() {
        let bad_md = concat!(
            "Our Oracle uses Spine and Ego with a zero-knob revolutionary magic design!\n",
            "See SKILL.md from Step 1B for MonitorKernelAccess.\n",
        );
        let hits = scan_public_doc_prose(bad_md, "docs/bad.md");
        assert!(hits.iter().any(|v| v.contains("oracle")));
        assert!(hits.iter().any(|v| v.contains("Spine")));
        assert!(hits.iter().any(|v| v.contains("Ego")));
        assert!(hits.iter().any(|v| v.contains("zero-knob")));
        assert!(hits.iter().any(|v| v.contains("revolutionary")));
        assert!(hits.iter().any(|v| v.contains("`magic`")));
        assert!(hits.iter().any(|v| v.contains("skill.md")));
        assert!(hits.iter().any(|v| v.contains("internal step label")));
        assert!(hits.iter().any(|v| v.contains("exclamation mark")));

        let clean_md = concat!(
            "> [!NOTE]\n",
            "> Verified `#![no_std]` and `#![forbid(unsafe_code)]` with `LMNK_CONTAINER_SIGNATURE` ",
            "(`magic` member) format signature, category, liminal, heartbeat, synchronize, chr.\n",
            "[![Core: no_std](https://img.shields.io/badge/Core-%23!%5Bno__std%5D-blue.svg)](#arch)\n",
            "Inspired by *Doki Doki Literature Club!* (*Limina* + *Monika*).\n",
            "<!-- BEGIN:AUTO_ALLOWLIST_SUMMARY -->\n",
            "<!-- END:AUTO_ALLOWLIST_SUMMARY -->\n",
            "```rust\n// Inside code fence: Oracle! Spine! Step 1B! magic!\n```\n",
        );
        let ok_hits = scan_public_doc_prose(clean_md, "docs/ok.md");
        assert!(ok_hits.is_empty(), "unexpected doc hits: {ok_hits:?}");

        let sneaky_comment = "<!-- BEGIN:AUTO_ALLOWLIST_SUMMARY! -->\n<!-- ordinary comment! -->\n";
        let sneaky_hits = scan_public_doc_prose(sneaky_comment, "docs/sneaky.md");
        assert_eq!(
            sneaky_hits.len(),
            2,
            "expected both sneaky `!` caught: {sneaky_hits:?}"
        );

        let variant_cases = [
            concat!("ev", "er_gr", "een"),
            concat!("ev", "er-gr", "een"),
            concat!("EV", "ER GR", "EEN"),
            concat!("Eg", "oNet"),
            concat!("eg", "o_state"),
            concat!("E.G", ".O"),
            concat!("Presence_", "Anchor"),
            concat!("avatar", ".chr"),
        ];
        for bad_variant in variant_cases {
            let vhits = scan_public_doc_prose(bad_variant, "docs/variant.md");
            assert!(
                !vhits.is_empty(),
                "expected normalized doc violation for `{bad_variant}`"
            );
        }
    }
}
