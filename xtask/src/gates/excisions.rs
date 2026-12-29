// name: xtask/src/gates/excisions.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Five-Clause Tombstone Gate and `--why-locus <query>` reverse-lookup engine driven strictly by
//! [`crate::envelope::EXCISIONS`]:
//! - Clause 1: Two-tier lifecycle (`Permanent <= 8` vs `Migration { prune_at }`).
//! - Clause 2 (`EA-05`): Overdue Migration Fail when `workspace_version >= prune_at`.
//! - Clause 3: No-Ghost-Path Guard rejecting deleted-path tombstones whose parent vanished.
//! - Clause 4: Positive-Control Checks proving every `Permanent` record fires on injection.
//! - Clause 5: Two-table `docs/maps/EXCISION_MAP.md` separation (`render/excision_map.rs`).
//!
//! Enforces three active scanning layers:
//! - Layer A (`path_tombstones`): ensures deleted files/directories never reappear in [`RepoTree`].
//! - Layer B (`ident_tombstones`): exact Rust/C identifier token scan (`iter_idents`).
//! - Layer C (`doc_tombstones`): scans Rust comments, test names, C comments, and public Markdown.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::envelope::{
    EXCISION_MAP_REL_PATH, EXCISIONS, ExcisionRecord, ExcisionTier, MAX_PERMANENT_EXCISIONS,
};
#[cfg(test)]
use crate::scanner::ParsedRustFile;
use crate::scanner::{
    RepoTree, contains_ascii_word_or_token, iter_idents, line_number_at, read_ident, skip_ws,
    split_ident_tokens_ordered, strip_comments_preserve_lines, strip_literals_preserve_lines,
};

/// Paths inherently self-referential or frozen that are exempt from tombstone scanning.
const TOMBSTONE_SELF_OR_FROZEN_PREFIXES: &[&str] = &[
    "CITATION.cff",
    "docs/paper/",
    "archive/fixtures/",
    "archive/eval/benchmarks.md",
    EXCISION_MAP_REL_PATH,
    "xtask/src/envelope/excisions.rs",
    "xtask/src/envelope/policy.rs",
    "xtask/src/gates/excisions.rs",
    "xtask/src/gates/integrity_audit.rs",
];

fn is_tombstone_exempt(rel: &str) -> bool {
    TOMBSTONE_SELF_OR_FROZEN_PREFIXES
        .iter()
        .any(|p| rel == *p || (p.ends_with('/') && rel.starts_with(p)))
}

/// Strictly parses a SemVer string (`MAJOR.MINOR.PATCH[-prerelease][+build]`) into its
/// `(major, minor, patch)` numeric core tuple, failing closed on malformed input.
pub fn parse_semver_core(raw: &str) -> Result<(u32, u32, u32), String> {
    if raw.is_empty() || raw.trim() != raw {
        return Err(format!("malformed SemVer `{raw}` (empty or padded)"));
    }
    let (without_build, build) = match raw.split_once('+') {
        Some((head, b)) => (head, Some(b)),
        None => (raw, None),
    };
    if let Some(b) = build
        && (b.is_empty()
            || !b
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'.' || c == b'-'))
    {
        return Err(format!("malformed SemVer build metadata in `{raw}`"));
    }
    let (core, pre) = match without_build.split_once('-') {
        Some((head, p)) => (head, Some(p)),
        None => (without_build, None),
    };
    if let Some(p) = pre
        && (p.is_empty()
            || !p
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'.' || c == b'-'))
    {
        return Err(format!("malformed SemVer prerelease in `{raw}`"));
    }
    let mut parts = core.split('.');
    let parse_part = |seg: Option<&str>| -> Result<u32, String> {
        let s = seg.ok_or_else(|| format!("malformed SemVer core in `{raw}`"))?;
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("non-numeric SemVer component `{s}` in `{raw}`"));
        }
        s.parse::<u32>()
            .map_err(|_| format!("SemVer overflow `{s}` in `{raw}`"))
    };
    let maj = parse_part(parts.next())?;
    let min = parse_part(parts.next())?;
    let pat = parse_part(parts.next())?;
    if parts.next().is_some() {
        return Err(format!("too many SemVer components in `{raw}`"));
    }
    Ok((maj, min, pat))
}

/// Clause 1 & Clause 2 (`EA-05`): enforces `Permanent <= MAX_PERMANENT_EXCISIONS` (`<= 8`) and
/// fails closed whenever any `Migration { prune_at }` record has `workspace_version >= prune_at`.
pub fn audit_excision_lifecycle(
    records: &[ExcisionRecord],
    workspace_version: &str,
) -> Vec<String> {
    let mut violations = Vec::new();
    let permanent_count = records.iter().filter(|r| r.tier.is_permanent()).count();
    if permanent_count > MAX_PERMANENT_EXCISIONS {
        violations.push(format!(
            "Envelope Axiom EA-05 (Permanent cap): {permanent_count} Permanent excision records \
             exceed strict cap {MAX_PERMANENT_EXCISIONS}"
        ));
    }

    let ws_ver = match parse_semver_core(workspace_version) {
        Ok(v) => v,
        Err(err) => {
            violations.push(format!(
                "Envelope Axiom EA-05 (SemVer parse): cannot verify Migration prune_at: {err}"
            ));
            return violations;
        }
    };

    for rec in records {
        if let ExcisionTier::Migration { prune_at } = rec.tier
            && ws_ver >= prune_at
        {
            violations.push(format!(
                "Envelope Axiom EA-05 (overdue migration tombstone): `{}` reached prune_at \
                 v{}.{}.{} at workspace version v{}.{}.{} — prune this migration record",
                rec.id, prune_at.0, prune_at.1, prune_at.2, ws_ver.0, ws_ver.1, ws_ver.2
            ));
        }
    }
    violations
}

/// Clause 3 (No-Ghost-Path Guard): fails closed when a non-root `path_tombstone` targets a parent
/// directory that has no tracked files in `rel_paths` and is not itself an active path tombstone.
pub fn audit_no_ghost_paths(records: &[ExcisionRecord], rel_paths: &BTreeSet<&str>) -> Vec<String> {
    let all_tomb_paths: BTreeSet<&str> = records
        .iter()
        .flat_map(|r| r.path_tombstones.iter())
        .map(|p| p.trim_end_matches('/'))
        .collect();
    let mut violations = Vec::new();
    for rec in records {
        for &dead_path in rec.path_tombstones {
            let clean = dead_path.trim_end_matches('/');
            let Some((parent, _leaf)) = clean.rsplit_once('/') else {
                // Root-level tombstone (e.g. `crates`, `bridges`, `tests`) is always live.
                continue;
            };
            let parent_prefix = format!("{parent}/");
            let parent_exists = rel_paths.iter().any(|p| p.starts_with(&parent_prefix))
                || all_tomb_paths.contains(parent);
            if !parent_exists {
                violations.push(format!(
                    "Tombstone gate ({} ghost path): deleted-path tombstone `{dead_path}` targets \
                     vanished parent directory `{parent}`",
                    rec.id
                ));
            }
        }
    }
    violations
}

/// Checks Layer A (`path_tombstones`) against `rel_paths` from `RepoTree`.
pub fn audit_path_tombstones(
    records: &[ExcisionRecord],
    rel_paths: &BTreeSet<&str>,
) -> Vec<String> {
    let mut violations = Vec::new();
    for rec in records {
        for &dead_path in rec.path_tombstones {
            let dir_prefix = format!("{}/", dead_path.trim_end_matches('/'));
            let resurrected = rel_paths.contains(dead_path)
                || rel_paths.iter().any(|p| p.starts_with(&dir_prefix));
            if resurrected {
                violations.push(format!(
                    "Tombstone gate ({} path): excised path `{dead_path}` reappeared in RepoTree \
                     (replacement: {})",
                    rec.id, rec.replacement
                ));
            }
        }
    }
    violations
}

fn ident_contains_ordered_word_seq(ident_words: &[String], target_words: &[&str]) -> bool {
    if target_words.is_empty() || ident_words.len() < target_words.len() {
        return false;
    }
    ident_words
        .windows(target_words.len())
        .any(|win| win.iter().zip(target_words.iter()).all(|(a, b)| a == b))
}

fn p04_vocab_matches_ident(ident: &str, vocab_tok: &str) -> bool {
    if ident == vocab_tok {
        return true;
    }
    let words = split_ident_tokens_ordered(ident);
    let target: Vec<&str> = vocab_tok.split('_').filter(|s| !s.is_empty()).collect();
    ident_contains_ordered_word_seq(&words, &target)
}

/// Checks Layer B (`ident_tombstones`) via exact identifier tokens (`iter_idents`) in comment- and
/// literal-stripped source text, plus CamelCase/snake_case consecutive word-token matching for
/// constitutional `P-04` vocabulary across production and test Rust/C/spec files.
pub fn scan_ident_tombstones_in_code(
    records: &[ExcisionRecord],
    stripped_code: &str,
    rel_path: &str,
) -> Vec<String> {
    if is_tombstone_exempt(rel_path) {
        return Vec::new();
    }
    let apply_p04_subtokens = !rel_path.starts_with("archive/eval/");
    let mut tomb_to_rec: Vec<(&str, &ExcisionRecord)> = Vec::new();
    for rec in records {
        for &tok in rec.ident_tombstones {
            tomb_to_rec.push((tok, rec));
        }
    }
    if tomb_to_rec.is_empty() {
        return Vec::new();
    }

    let mut violations = Vec::new();
    let mut reported: BTreeSet<(&str, usize)> = BTreeSet::new();
    for (offset, ident) in iter_idents(stripped_code) {
        for &(tok, rec) in &tomb_to_rec {
            let matched = if rec.id == "P-04" && apply_p04_subtokens {
                p04_vocab_matches_ident(ident, tok)
            } else {
                ident == tok
            };
            if matched {
                let lineno = line_number_at(stripped_code, offset);
                if reported.insert((tok, lineno)) {
                    violations.push(format!(
                        "Tombstone gate ({} ident): {rel_path}:{lineno}: excised identifier \
                         `{tok}` reappeared in `{ident}` (replacement: {})",
                        rec.id, rec.replacement
                    ));
                }
            }
        }
    }
    violations
}

/// Extracts `//` and `/* ... */` comment lines with 1-based line numbers. When `skip_rust_headers`
/// is true, skips standard 2-line `// name:` / `// SPDX-` headers and checks line-start `//`.
fn extract_slash_comment_lines(raw: &str, skip_rust_headers: bool) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut in_block = false;
    for (idx, raw_line) in raw.lines().enumerate() {
        let lineno = idx + 1;
        if in_block {
            if let Some(end) = raw_line.find("*/") {
                out.push((lineno, raw_line[..end].to_string()));
                in_block = false;
            } else {
                out.push((lineno, raw_line.to_string()));
            }
            continue;
        }
        let trimmed = raw_line.trim_start();
        if skip_rust_headers && trimmed.starts_with("//") {
            if idx < 2 && (trimmed.starts_with("// name:") || trimmed.starts_with("// SPDX-")) {
                continue;
            }
            out.push((lineno, trimmed.to_string()));
        } else if !skip_rust_headers && let Some(sl) = raw_line.find("//") {
            out.push((lineno, raw_line[sl + 2..].to_string()));
        } else if let Some(bs) = raw_line.find("/*") {
            let rest = &raw_line[bs + 2..];
            if let Some(end) = rest.find("*/") {
                out.push((lineno, rest[..end].to_string()));
            } else {
                out.push((lineno, rest.to_string()));
                in_block = true;
            }
        }
    }
    out
}

/// Extracts Rust `///`/`//!` doc comments, `//` line comments (excluding standard 2-line path and
/// SPDX headers), `/* ... */` block comments, and `fn <name>` test function identifiers from raw
/// Rust source, returning `(1-based lineno, line_text)` pairs for Layer C scanning.
fn extract_rust_doc_and_test_fn_lines(raw_rs: &str, code_stripped: &str) -> Vec<(usize, String)> {
    let mut out = extract_slash_comment_lines(raw_rs, true);
    let bytes = code_stripped.as_bytes();
    let n = bytes.len();
    let mut pos = 0usize;
    while pos < n {
        if let Some((ident, next)) = read_ident(code_stripped, pos) {
            if ident == "fn" {
                let name_pos = skip_ws(bytes, next);
                if let Some((fn_name, after_name)) = read_ident(code_stripped, name_pos) {
                    let p = skip_ws(bytes, after_name);
                    if p < n && (bytes[p] == b'(' || bytes[p] == b'<') {
                        out.push((line_number_at(code_stripped, pos), format!("fn {fn_name}")));
                    }
                    pos = after_name;
                    continue;
                }
            }
            pos = next;
        } else {
            pos += 1;
        }
    }
    out
}

/// Extracts C/C++ comment lines (`//` and `/* ... */`) with 1-based line numbers for Layer C
/// scanning.
fn extract_c_comment_lines(raw_c: &str) -> Vec<(usize, String)> {
    extract_slash_comment_lines(raw_c, false)
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn line_matches_doc_tombstone(lower_line: &str, tombstone: &str) -> bool {
    let lower_tok = tombstone.to_ascii_lowercase();
    if lower_tok.ends_with('_') {
        let bytes = lower_line.as_bytes();
        let mut start = 0usize;
        while let Some(rel) = lower_line[start..].find(&lower_tok) {
            let idx = start + rel;
            let left_ok = idx == 0 || !is_ident_byte(bytes[idx - 1]);
            if left_ok {
                return true;
            }
            start = idx + lower_tok.len();
        }
        false
    } else if lower_tok.contains(' ') || lower_tok.contains('`') || lower_tok.contains("::") {
        lower_line.contains(&lower_tok)
    } else if lower_tok.bytes().all(is_ident_byte) {
        let bytes = lower_line.as_bytes();
        let mut start = 0usize;
        while let Some(rel) = lower_line[start..].find(&lower_tok) {
            let idx = start + rel;
            let end = idx + lower_tok.len();
            let left_ok = idx == 0 || !is_ident_byte(bytes[idx - 1]);
            let right_ok = end == bytes.len() || !is_ident_byte(bytes[end]);
            if left_ok && right_ok {
                return true;
            }
            start = idx + 1;
        }
        false
    } else {
        contains_ascii_word_or_token(lower_line, &lower_tok)
    }
}

fn line_matches_p04_doc_tombstone(raw_line: &str, tombstone: &str) -> bool {
    let target: Vec<&str> = tombstone.split('_').filter(|s| !s.is_empty()).collect();
    if target.is_empty() {
        return false;
    }
    // Check CamelCase/snake_case tokens inside every identifier on the line.
    for (_, ident) in iter_idents(raw_line) {
        let words = split_ident_tokens_ordered(ident);
        if ident_contains_ordered_word_seq(&words, &target) {
            return true;
        }
    }
    // Check multi-word hyphenated or space-separated forms (e.g., `Twin-World` for `twin_world`).
    if target.len() > 1 {
        let mut line_words: Vec<String> = Vec::new();
        for (_, ident) in iter_idents(raw_line) {
            line_words.extend(split_ident_tokens_ordered(ident));
        }
        if ident_contains_ordered_word_seq(&line_words, &target) {
            return true;
        }
    }
    false
}

/// Checks Layer C (`doc_tombstones`) across `(1-based lineno, text)` lines extracted from Rust
/// doc comments + test names, C header comments, or public Markdown documents.
pub fn scan_doc_tombstones_in_lines(
    records: &[ExcisionRecord],
    lines: &[(usize, String)],
    rel_path: &str,
) -> Vec<String> {
    if is_tombstone_exempt(rel_path) {
        return Vec::new();
    }
    let apply_p04_subtokens = !rel_path.starts_with("archive/eval/");
    let mut violations = Vec::new();
    let mut reported: BTreeSet<(&str, usize)> = BTreeSet::new();
    for (lineno, text) in lines {
        let lower = text.to_ascii_lowercase();
        for rec in records {
            for &tok in rec.doc_tombstones {
                let matched = line_matches_doc_tombstone(&lower, tok)
                    || (rec.id == "P-04"
                        && apply_p04_subtokens
                        && line_matches_p04_doc_tombstone(text, tok));
                if matched && reported.insert((tok, *lineno)) {
                    violations.push(format!(
                        "Tombstone gate ({} doc): {rel_path}:{lineno}: obsolete excised phrase or \
                         token `{tok}` (replacement: {})",
                        rec.id, rec.replacement
                    ));
                }
            }
        }
    }
    violations
}

/// Runs the complete 3-layer Tombstone Gate plus No-Ghost-Path Guard across `repo_root`.
pub fn check_excision_tombstones(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();

    // Validate excision ledger structural integrity (unique IDs, non-empty rationale & locus).
    let mut seen_ids = BTreeSet::new();
    for rec in EXCISIONS {
        if !seen_ids.insert(rec.id) {
            violations.push(format!("Excision ledger: duplicate ID `{}`", rec.id));
        }
        if rec.locus.trim().is_empty() || rec.rationale.trim().is_empty() {
            violations.push(format!(
                "Excision ledger ({}): empty locus or rationale",
                rec.id
            ));
        }
    }

    // Layer A: deleted paths + Clause 3 No-Ghost-Path Guard.
    let rel_set = tree.rel_set();
    violations.extend(audit_path_tombstones(EXCISIONS, &rel_set));
    violations.extend(audit_no_ghost_paths(EXCISIONS, &rel_set));

    // Layer B & Layer C across all relevant non-exempt files in `tree`.
    for file in &tree.files {
        let rel = file.rel.as_str();
        if is_tombstone_exempt(rel) {
            continue;
        }
        let is_active_rs = (rel.starts_with("substrate/")
            || rel.starts_with("adapters/")
            || rel.starts_with("platform/")
            || rel.starts_with("apps/")
            || rel.starts_with("xtask/")
            || rel.starts_with("archive/eval/")
            || rel.starts_with("fuzz/"))
            && rel.ends_with(".rs");
        let is_c_surface = (rel.starts_with("ffi/include/")
            || rel.starts_with("ffi/tests/")
            || rel.starts_with("ffi/examples/"))
            && (rel.ends_with(".h")
                || rel.ends_with(".hpp")
                || rel.ends_with(".c")
                || rel.ends_with(".cpp"));
        let is_lmnk_example = rel.starts_with("examples/spec/") && rel.ends_with(".lmnk");
        let is_public_md = rel.ends_with(".md") || rel.ends_with(".MD");

        if !(is_active_rs || is_c_surface || is_lmnk_example || is_public_md) {
            continue;
        }
        if is_active_rs {
            let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
                continue;
            };
            let code = parsed.full_code();
            if !rel.starts_with("xtask/") {
                violations.extend(scan_ident_tombstones_in_code(EXCISIONS, code, rel));
            }
            let doc_lines = if rel.starts_with("fuzz/") {
                parsed
                    .source
                    .lines()
                    .enumerate()
                    .map(|(i, l)| (i + 1, l.to_string()))
                    .collect()
            } else {
                extract_rust_doc_and_test_fn_lines(&parsed.source, code)
            };
            violations.extend(scan_doc_tombstones_in_lines(EXCISIONS, &doc_lines, rel));
        } else if is_c_surface {
            let Ok(raw) = fs::read_to_string(repo_root.join(rel)) else {
                continue;
            };
            let code = strip_literals_preserve_lines(&strip_comments_preserve_lines(&raw));
            violations.extend(scan_ident_tombstones_in_code(EXCISIONS, &code, rel));
            let comment_lines = extract_c_comment_lines(&raw);
            violations.extend(scan_doc_tombstones_in_lines(EXCISIONS, &comment_lines, rel));
        } else if is_lmnk_example {
            let Ok(raw) = fs::read_to_string(repo_root.join(rel)) else {
                continue;
            };
            let code = strip_literals_preserve_lines(&strip_comments_preserve_lines(&raw));
            violations.extend(scan_ident_tombstones_in_code(EXCISIONS, &code, rel));
        } else if is_public_md {
            let Ok(raw) = fs::read_to_string(repo_root.join(rel)) else {
                continue;
            };
            let md_lines: Vec<(usize, String)> = raw
                .lines()
                .enumerate()
                .map(|(i, l)| (i + 1, l.to_string()))
                .collect();
            violations.extend(scan_doc_tombstones_in_lines(EXCISIONS, &md_lines, rel));
        }
    }

    violations
}

/// Searches [`EXCISIONS`] case-insensitively across `id`, `locus`, `offset_or_scope`,
/// `replacement`, and all tombstone lists, formatting a concise reverse-lookup report.
pub fn query_why_locus(query: &str) -> String {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return "Empty query for `--why-locus`; pass a struct name, file, flag, or P-xx/MIG-* ID.\n"
            .to_string();
    }
    let matches: Vec<&ExcisionRecord> = EXCISIONS
        .iter()
        .filter(|rec| {
            rec.id.to_ascii_lowercase().contains(&q)
                || rec.locus.to_ascii_lowercase().contains(&q)
                || rec.offset_or_scope.to_ascii_lowercase().contains(&q)
                || rec.replacement.to_ascii_lowercase().contains(&q)
                || rec
                    .path_tombstones
                    .iter()
                    .any(|p| p.to_ascii_lowercase().contains(&q))
                || rec
                    .ident_tombstones
                    .iter()
                    .any(|t| t.to_ascii_lowercase().contains(&q))
                || rec
                    .doc_tombstones
                    .iter()
                    .any(|d| d.to_ascii_lowercase().contains(&q))
        })
        .collect();

    if matches.is_empty() {
        return format!(
            "No excision records matched `{query}` (searched {} records in \
             xtask/src/envelope/excisions.rs).\n",
            EXCISIONS.len()
        );
    }

    let mut out = format!(
        "Excision reverse-lookup for `{query}` ({} match(es)):\n",
        matches.len()
    );
    for rec in matches {
        let tier_label = match rec.tier {
            ExcisionTier::Permanent => "Permanent".to_string(),
            ExcisionTier::Migration { prune_at } => {
                format!(
                    "Migration (prune_at v{}.{}.{})",
                    prune_at.0, prune_at.1, prune_at.2
                )
            }
        };
        out.push_str(&format!(
            "\n[{}] {} ({}, {tier_label})\n  Milestone:   {}\n  Scope:       {}\n  Replacement: {}\n  \
             Rationale:   {}\n  Guard:       {}\n  Reconstruct: {}\n",
            rec.id,
            rec.locus,
            rec.disposition.label(),
            rec.excised_in,
            rec.offset_or_scope,
            rec.replacement,
            rec.rationale,
            rec.guarding_anchor,
            rec.reconstruction_trigger,
        ));
        if !rec.path_tombstones.is_empty() {
            out.push_str(&format!(
                "  Path tombs:  {}\n",
                rec.path_tombstones.join(", ")
            ));
        }
        if !rec.ident_tombstones.is_empty() {
            out.push_str(&format!(
                "  Ident tombs: {}\n",
                rec.ident_tombstones.join(", ")
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envelope::excisions::ExcisionDisposition;

    #[test]
    fn positive_and_negative_controls_for_three_layer_tombstone_gate_and_why_locus() {
        // Layer A: deleted path resurrection fails; unrelated path passes.
        let mut live = BTreeSet::new();
        live.insert("substrate/abstraction/kernel/src/lane_select.rs");
        assert!(audit_path_tombstones(EXCISIONS, &live).is_empty());

        live.insert("substrate/abstraction/core/src/pending_map.rs");
        let path_hits = audit_path_tombstones(EXCISIONS, &live);
        assert!(path_hits.iter().any(|h| h.contains("MIG-V10-REORG")));

        // Layer B: exact ident match fails; partial superstring passes; self/frozen exempt.
        let fake_ident = concat!("pub fn f() { let _ = ", "Pending", "Map; }\n");
        let ident_hits = scan_ident_tombstones_in_code(
            EXCISIONS,
            fake_ident,
            "substrate/abstraction/core/src/demo.rs",
        );
        assert!(ident_hits.iter().any(|h| h.contains("MIG-V10-REORG")));

        let superstring_ok = concat!("pub fn f() { let _ = my_", "Pending", "Map_count; }\n");
        assert!(
            scan_ident_tombstones_in_code(
                EXCISIONS,
                superstring_ok,
                "substrate/abstraction/core/src/demo.rs"
            )
            .is_empty()
        );
        assert!(
            scan_ident_tombstones_in_code(EXCISIONS, fake_ident, "docs/paper/en/GCSO.md")
                .is_empty()
        );
        assert!(
            scan_ident_tombstones_in_code(EXCISIONS, fake_ident, EXCISION_MAP_REL_PATH).is_empty()
        );

        // Layer C: Rust doc comments, test names, C header comments, and public MD caught.
        let bad_rust = concat!(
            "/// Canonical `v0.",
            "7` section ID 5 and ",
            "Pending",
            "Map note.\n",
            "#[test]\nfn render_domain_",
            "map_mermaid() {}\n",
        );
        let doc_lines = extract_rust_doc_and_test_fn_lines(
            bad_rust,
            ParsedRustFile::from_source(bad_rust.to_string()).full_code(),
        );
        let doc_hits =
            scan_doc_tombstones_in_lines(EXCISIONS, &doc_lines, "substrate/demo/src/a.rs");
        assert!(doc_hits.iter().any(|h| h.contains("P-01")));
        assert!(doc_hits.iter().any(|h| h.contains("P-03")));
        assert!(doc_hits.iter().any(|h| h.contains("MIG-V10-REORG")));

        // Rust `/* ... */` block comments are also scanned by Layer C.
        let bad_rust_block = concat!("/* legacy ", "0x0000", "0700 comment */\npub fn x() {}\n");
        let block_lines = extract_rust_doc_and_test_fn_lines(
            bad_rust_block,
            ParsedRustFile::from_source(bad_rust_block.to_string()).full_code(),
        );
        assert!(
            scan_doc_tombstones_in_lines(EXCISIONS, &block_lines, "substrate/demo/src/b.rs")
                .iter()
                .any(|h| h.contains("P-01"))
        );

        let bad_c = concat!("/* Legacy ", "0x0000", "0700 header */\n");
        let c_lines = extract_c_comment_lines(bad_c);
        let c_hits =
            scan_doc_tombstones_in_lines(EXCISIONS, &c_lines, "ffi/include/liminika/demo.h");
        assert!(c_hits.iter().any(|h| h.contains("P-01")));

        // Frozen benchmarks.md and EXCISION_MAP.md are exempt from Layer C.
        assert!(
            scan_doc_tombstones_in_lines(EXCISIONS, &doc_lines, "archive/eval/benchmarks.md")
                .is_empty()
        );
        assert!(
            scan_doc_tombstones_in_lines(EXCISIONS, &doc_lines, EXCISION_MAP_REL_PATH).is_empty()
        );

        // Identifier doc tombstones require identifier boundaries on both sides.
        let safe_super = "/// Uses `domain_map_mut_guard` safely.\n";
        let safe_lines = extract_rust_doc_and_test_fn_lines(
            safe_super,
            ParsedRustFile::from_source(safe_super.to_string()).full_code(),
        );
        assert!(
            scan_doc_tombstones_in_lines(
                EXCISIONS,
                &safe_lines,
                "substrate/interpretation/runtime/src/demo.rs"
            )
            .is_empty()
        );
        let exact_obsolete = concat!("/// Calls `domain_map_", "mut` directly.\n");
        let exact_lines = extract_rust_doc_and_test_fn_lines(
            exact_obsolete,
            ParsedRustFile::from_source(exact_obsolete.to_string()).full_code(),
        );
        assert!(
            scan_doc_tombstones_in_lines(
                EXCISIONS,
                &exact_lines,
                "substrate/interpretation/runtime/src/demo.rs"
            )
            .iter()
            .any(|h| h.contains("P-02"))
        );

        // Permanent `P-04` CamelCase/snake_case sub-token expansion across `tests/` and comments
        // (including retired `"chaos"` and `"dossier"` terms).
        let bad_p04_test = concat!(
            "enum Twin",
            "WorldOp { A }\n",
            "fn check_pairwise_",
            "oracle_ref() {}\n",
            "struct Flight",
            "Recorder;\n",
            "struct Fake",
            "ChaosRunner;\n",
            "fn emit_failure_",
            "dossier() {}\n",
        );
        let p04_hits = scan_ident_tombstones_in_code(
            EXCISIONS,
            bad_p04_test,
            "substrate/interpretation/runtime/tests/demo_p04.rs",
        );
        assert!(p04_hits.iter().any(|h| h.contains("twin_world")));
        assert!(p04_hits.iter().any(|h| h.contains("oracle")));
        assert!(p04_hits.iter().any(|h| h.contains("flight_recorder")));
        assert!(p04_hits.iter().any(|h| h.contains("chaos")));
        assert!(p04_hits.iter().any(|h| h.contains("dossier")));

        // Migration `MIG-V11-SHADOW` ident & doc positive controls (and `--why-locus` reverse lookup).
        let bad_v11 = concat!(
            "use liminika_shadow::",
            "LaneMount",
            "Board;\n",
            "type T = ",
            "PureShadow",
            "GatewayHandler;\n",
        );
        let v11_hits = scan_ident_tombstones_in_code(
            EXCISIONS,
            bad_v11,
            "apps/liminika/kit/src/shadow/demo_v11.rs",
        );
        assert!(
            v11_hits
                .iter()
                .any(|h| h.contains("MIG-V11-SHADOW") && h.contains("LaneMountBoard"))
        );
        assert!(
            v11_hits
                .iter()
                .any(|h| h.contains("MIG-V11-SHADOW") && h.contains("PureShadowGatewayHandler"))
        );
        let bad_v11_doc = concat!("/// Uses ", "verify_", "chaos_controls.\n");
        let v11_doc_lines = extract_rust_doc_and_test_fn_lines(
            bad_v11_doc,
            ParsedRustFile::from_source(bad_v11_doc.to_string()).full_code(),
        );
        assert!(
            scan_doc_tombstones_in_lines(
                EXCISIONS,
                &v11_doc_lines,
                "apps/liminika/kit/src/shadow/demo_v11.rs",
            )
            .iter()
            .any(|h| h.contains("MIG-V11-SHADOW"))
        );
        let q3 = query_why_locus("LaneMountBoard");
        assert!(q3.contains("MIG-V11-SHADOW"));

        // Benign identifiers (`golden`, reversed `WorldTwin`) must NOT false-positive.
        let safe_p04 = "fn golden_output() {}\nstruct WorldTwin;\n";
        assert!(
            scan_ident_tombstones_in_code(
                EXCISIONS,
                safe_p04,
                "substrate/interpretation/runtime/tests/demo_p04.rs",
            )
            .is_empty()
        );

        let bad_p04_doc = concat!("// Checks Twin-", "World invariance.\n");
        let p04_doc_lines = extract_rust_doc_and_test_fn_lines(
            bad_p04_doc,
            ParsedRustFile::from_source(bad_p04_doc.to_string()).full_code(),
        );
        assert!(
            scan_doc_tombstones_in_lines(
                EXCISIONS,
                &p04_doc_lines,
                "substrate/interpretation/runtime/tests/demo_p04.rs",
            )
            .iter()
            .any(|h| h.contains("P-04") && h.contains("twin_world"))
        );

        // `--why-locus` reverse lookup works on structs, modules, and unknown queries.
        let q1 = query_why_locus("CONTAINER_MAGIC");
        assert!(q1.contains("P-01"));
        let q2 = query_why_locus("PendingMap");
        assert!(q2.contains("MIG-V10-REORG"));
        let q_none = query_why_locus("nonexistent_symbol_xyz");
        assert!(q_none.contains("No excision records matched"));
    }

    #[test]
    fn clause4_positive_control_checks_fire_for_every_permanent_excision_record() {
        let perm_ids: Vec<&str> = EXCISIONS
            .iter()
            .filter(|r| r.tier.is_permanent())
            .map(|r| r.id)
            .collect();
        assert_eq!(perm_ids, vec!["P-01", "P-02", "P-03", "P-04"]);
        assert!(perm_ids.len() <= MAX_PERMANENT_EXCISIONS);

        let canaries = [
            (
                "P-01",
                concat!("pub fn f() { let _ = ", "CONTAINER_", "VERSION_V07; }\n"),
            ),
            (
                "P-02",
                concat!("pub fn f() { let _ = ", "telemetry_", "index_mut(); }\n"),
            ),
            (
                "P-03",
                concat!("pub fn f() { let _ = ", "Sidecar", "TurnResult; }\n"),
            ),
            ("P-04", concat!("pub fn f() { let _ = ", "air", "lock; }\n")),
        ];
        for (expected_id, snippet) in canaries {
            let hits = scan_ident_tombstones_in_code(
                EXCISIONS,
                snippet,
                "substrate/interpretation/runtime/src/positive_control.rs",
            );
            assert!(
                hits.iter().any(|h| h.contains(expected_id)),
                "Permanent positive control `{expected_id}` failed to fire on `{snippet}`; got: {hits:?}"
            );
        }
    }

    #[test]
    fn clause2_and_clause3_controls_for_overdue_migrations_permanent_cap_and_ghost_paths() {
        // SemVer core parsing: valid core, prerelease, build; invalid rejected fail-closed.
        assert_eq!(parse_semver_core("0.9.0"), Ok((0, 9, 0)));
        assert_eq!(parse_semver_core("0.11.0-rc.1+build.4"), Ok((0, 11, 0)));
        assert!(parse_semver_core("0.9").is_err());
        assert!(parse_semver_core("0.9.0-").is_err());
        assert!(parse_semver_core(" 0.9.0").is_err());

        // Live EXCISIONS passes through 0.11.x (pre-1.0 migrations active) and fails at 1.0.0.
        assert!(audit_excision_lifecycle(EXCISIONS, "0.9.0").is_empty());
        assert!(audit_excision_lifecycle(EXCISIONS, "0.10.0").is_empty());
        assert!(audit_excision_lifecycle(EXCISIONS, "0.11.0-alpha.1").is_empty());
        let overdue_100 = audit_excision_lifecycle(EXCISIONS, "1.0.0");
        assert!(overdue_100.iter().any(|v| v.contains("MIG-V10-REORG")));
        assert!(overdue_100.iter().any(|v| v.contains("MIG-V11-SHADOW")));

        // Synthetic overdue Migration fails closed even on prerelease (EA-05).
        let synthetic_mig = [ExcisionRecord {
            id: "MIG-SYNTH",
            tier: ExcisionTier::Migration {
                prune_at: (0, 11, 0),
            },
            locus: "test",
            offset_or_scope: "test",
            excised_in: "v0.9.0",
            disposition: ExcisionDisposition::Deleted,
            path_tombstones: &[],
            ident_tombstones: &[],
            doc_tombstones: &[],
            replacement: "None",
            rationale: "test",
            guarding_anchor: "test",
            reconstruction_trigger: "None",
        }];
        assert!(audit_excision_lifecycle(&synthetic_mig, "0.10.0").is_empty());
        let overdue_synth = audit_excision_lifecycle(&synthetic_mig, "0.11.0-alpha.1");
        assert!(overdue_synth.iter().any(|v| v.contains("MIG-SYNTH")));

        // Permanent > 8 fails closed.
        let dummy_perm = ExcisionRecord {
            id: "P-OVER",
            tier: ExcisionTier::Permanent,
            locus: "test",
            offset_or_scope: "test",
            excised_in: "v0.10.0",
            disposition: ExcisionDisposition::Deleted,
            path_tombstones: &[],
            ident_tombstones: &[],
            doc_tombstones: &[],
            replacement: "None",
            rationale: "test",
            guarding_anchor: "test",
            reconstruction_trigger: "None",
        };
        let too_many = vec![dummy_perm; MAX_PERMANENT_EXCISIONS + 1];
        let cap_hits = audit_excision_lifecycle(&too_many, "0.9.0");
        assert!(cap_hits.iter().any(|v| v.contains("Permanent cap")));

        // Clause 3: No-Ghost-Path Guard.
        let mut tree_paths = BTreeSet::new();
        tree_paths.insert("substrate/abstraction/kernel/src/lib.rs");
        tree_paths.insert("docs/maps/ARCHITECTURE_MAP.md");

        let ok_records = [ExcisionRecord {
            id: "MIG-OK",
            tier: ExcisionTier::Migration {
                prune_at: (1, 0, 0),
            },
            locus: "test",
            offset_or_scope: "test",
            excised_in: "v0.10.0",
            disposition: ExcisionDisposition::Deleted,
            path_tombstones: &[
                "legacy_root",
                "docs/architecture",
                "substrate/abstraction/kernel/src/ensemble.rs",
                "legacy_root/sub",
            ],
            ident_tombstones: &[],
            doc_tombstones: &[],
            replacement: "None",
            rationale: "test",
            guarding_anchor: "test",
            reconstruction_trigger: "None",
        }];
        assert!(
            audit_no_ghost_paths(&ok_records, &tree_paths).is_empty(),
            "root, live-parent, and tombstoned-parent paths must pass"
        );

        let ghost_records = [ExcisionRecord {
            id: "MIG-GHOST",
            path_tombstones: &["nonexistent_dir/sub/deleted.rs"],
            ..ok_records[0]
        }];
        let ghost_hits = audit_no_ghost_paths(&ghost_records, &tree_paths);
        assert!(ghost_hits.iter().any(|v| v.contains("ghost path")));
    }
}
