// name: xtask/src/gates/excisions.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Three-layer active Tombstone Gate and `--why-locus <query>` reverse-lookup engine driven
//! strictly by [`crate::envelope::EXCISIONS`]:
//! - Layer A (`path_tombstones`): ensures deleted files/directories never reappear in [`RepoTree`].
//! - Layer B (`ident_tombstones`): exact Rust/C identifier token scan (`iter_idents`) across
//!   active sources, C headers, C tests, and `.lmnk` examples.
//! - Layer C (`doc_tombstones`): scans Rust `///`/`//!` doc comments, test function names, C/C++
//!   header comments, and non-frozen public Markdown files for obsolete generation phrases/tokens.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::envelope::{EXCISION_MAP_REL_PATH, EXCISIONS, ExcisionRecord};
#[cfg(test)]
use crate::scanner::strip_comments_and_literals_preserve_tests;
use crate::scanner::{
    RepoTree, contains_ascii_word_or_token, iter_idents, line_number_at, read_ident, skip_ws,
    strip_comments_preserve_lines, strip_literals_preserve_lines,
};

/// Paths inherently self-referential or frozen that are exempt from tombstone scanning.
const TOMBSTONE_SELF_OR_FROZEN_PREFIXES: &[&str] = &[
    "CITATION.cff",
    "docs/paper/",
    "archive/fixtures/",
    "archive/eval/benchmarks.md",
    EXCISION_MAP_REL_PATH,
    "xtask/src/envelope/excisions.rs",
    "xtask/src/gates/excisions.rs",
];

fn is_tombstone_exempt(rel: &str) -> bool {
    TOMBSTONE_SELF_OR_FROZEN_PREFIXES
        .iter()
        .any(|p| rel == *p || (p.ends_with('/') && rel.starts_with(p)))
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

/// Checks Layer B (`ident_tombstones`) via exact identifier tokens (`iter_idents`) in comment- and
/// literal-stripped source text.
pub fn scan_ident_tombstones_in_code(
    records: &[ExcisionRecord],
    stripped_code: &str,
    rel_path: &str,
) -> Vec<String> {
    if is_tombstone_exempt(rel_path) {
        return Vec::new();
    }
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
            if ident == tok {
                let lineno = line_number_at(stripped_code, offset);
                if reported.insert((tok, lineno)) {
                    violations.push(format!(
                        "Tombstone gate ({} ident): {rel_path}:{lineno}: excised identifier \
                         `{tok}` reappeared (replacement: {})",
                        rec.id, rec.replacement
                    ));
                }
            }
        }
    }
    violations
}

/// Extracts Rust `///`/`//!` doc comments, `//` line comments (excluding standard 2-line path and
/// SPDX headers), `/* ... */` block comments, and `fn <name>` test function identifiers from raw
/// Rust source, returning `(1-based lineno, line_text)` pairs for Layer C scanning.
fn extract_rust_doc_and_test_fn_lines(raw_rs: &str, code_stripped: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut in_block = false;
    for (idx, raw_line) in raw_rs.lines().enumerate() {
        let lineno = idx + 1;
        let trimmed = raw_line.trim_start();
        if in_block {
            if let Some(end) = raw_line.find("*/") {
                out.push((lineno, raw_line[..end].to_string()));
                in_block = false;
            } else {
                out.push((lineno, raw_line.to_string()));
            }
            continue;
        }
        if trimmed.starts_with("//") {
            if idx < 2 && (trimmed.starts_with("// name:") || trimmed.starts_with("// SPDX-")) {
                continue;
            }
            out.push((lineno, trimmed.to_string()));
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
    let mut out = Vec::new();
    let mut in_block = false;
    for (idx, line) in raw_c.lines().enumerate() {
        let lineno = idx + 1;
        if in_block {
            if let Some(end) = line.find("*/") {
                out.push((lineno, line[..end].to_string()));
                in_block = false;
            } else {
                out.push((lineno, line.to_string()));
            }
            continue;
        }
        if let Some(sl) = line.find("//") {
            out.push((lineno, line[sl + 2..].to_string()));
        } else if let Some(bs) = line.find("/*") {
            let rest = &line[bs + 2..];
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

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn line_matches_doc_tombstone(lower_line: &str, tombstone: &str) -> bool {
    let lower_tok = tombstone.to_ascii_lowercase();
    if lower_tok.ends_with('_') {
        // Prefix token (e.g., `empty_ensemble_`): require left identifier boundary only.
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
        // Exact identifier token: require non-identifier boundaries on both sides so
        // `resolve_junctions` does not false-match `resolve_junctions_in_step`.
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
    let mut violations = Vec::new();
    let mut reported: BTreeSet<(&str, usize)> = BTreeSet::new();
    for (lineno, text) in lines {
        let lower = text.to_ascii_lowercase();
        for rec in records {
            for &tok in rec.doc_tombstones {
                if line_matches_doc_tombstone(&lower, tok) && reported.insert((tok, *lineno)) {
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

/// Runs the complete 3-layer Tombstone Gate across `repo_root` using `tree`.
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

    // Layer A: deleted paths.
    let rel_set = tree.rel_set();
    violations.extend(audit_path_tombstones(EXCISIONS, &rel_set));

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
            let Ok(parsed) = tree.get_or_parse_rs(repo_root, rel) else {
                continue;
            };
            let code = parsed
                .ir
                .render_code_preserve_lines(&parsed.source, true, false, true);
            if !rel.starts_with("xtask/") {
                violations.extend(scan_ident_tombstones_in_code(EXCISIONS, &code, rel));
            }
            let doc_lines = extract_rust_doc_and_test_fn_lines(&parsed.source, &code);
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
        return "Empty query for `--why-locus`; pass a struct name, file, flag, or EXC-xx ID.\n"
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
        out.push_str(&format!(
            "\n[{}] {} ({})\n  Milestone:   {}\n  Scope:       {}\n  Replacement: {}\n  \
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

    #[test]
    fn positive_and_negative_controls_for_three_layer_tombstone_gate_and_why_locus() {
        // Layer A: deleted path resurrection fails; unrelated path passes.
        let mut live = BTreeSet::new();
        live.insert("crates/kernel/src/lane_select.rs");
        assert!(audit_path_tombstones(EXCISIONS, &live).is_empty());

        live.insert("crates/kernel/src/ensemble.rs");
        let path_hits = audit_path_tombstones(EXCISIONS, &live);
        assert!(path_hits.iter().any(|h| h.contains("EXC-10")));

        // Layer B: exact ident match fails; partial superstring passes; self/frozen exempt.
        let fake_ident = concat!("pub fn f() { let _ = ", "breach", "_streak; }\n");
        let ident_hits =
            scan_ident_tombstones_in_code(EXCISIONS, fake_ident, "crates/kernel/src/demo.rs");
        assert!(ident_hits.iter().any(|h| h.contains("EXC-05")));

        let superstring_ok = concat!("pub fn f() { let _ = my_", "breach", "_streak_count; }\n");
        assert!(
            scan_ident_tombstones_in_code(EXCISIONS, superstring_ok, "crates/kernel/src/demo.rs")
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
            "7` section ID 5: 16x",
            "64 signed vector bank.\n",
            "#[test]\nfn empty_",
            "ensemble_case() {}\n",
        );
        let doc_lines = extract_rust_doc_and_test_fn_lines(
            bad_rust,
            &strip_comments_and_literals_preserve_tests(bad_rust),
        );
        let doc_hits = scan_doc_tombstones_in_lines(EXCISIONS, &doc_lines, "crates/demo/src/a.rs");
        assert!(doc_hits.iter().any(|h| h.contains("EXC-12")));
        assert!(doc_hits.iter().any(|h| h.contains("EXC-11")));
        assert!(doc_hits.iter().any(|h| h.contains("EXC-10")));

        // Rust `/* ... */` block comments are also scanned by Layer C.
        let bad_rust_block = concat!("/* legacy ", "0x0000", "0700 comment */\npub fn x() {}\n");
        let block_lines = extract_rust_doc_and_test_fn_lines(
            bad_rust_block,
            &strip_comments_and_literals_preserve_tests(bad_rust_block),
        );
        assert!(
            scan_doc_tombstones_in_lines(EXCISIONS, &block_lines, "crates/demo/src/b.rs")
                .iter()
                .any(|h| h.contains("EXC-12"))
        );

        let bad_c = concat!("/* Legacy ", "0x0000", "0700 header */\n");
        let c_lines = extract_c_comment_lines(bad_c);
        let c_hits =
            scan_doc_tombstones_in_lines(EXCISIONS, &c_lines, "ffi/include/liminika/demo.h");
        assert!(c_hits.iter().any(|h| h.contains("EXC-12")));

        // Frozen benchmarks.md and EXCISION_MAP.md are exempt from Layer C.
        assert!(
            scan_doc_tombstones_in_lines(EXCISIONS, &doc_lines, "archive/eval/benchmarks.md")
                .is_empty()
        );
        assert!(
            scan_doc_tombstones_in_lines(EXCISIONS, &doc_lines, EXCISION_MAP_REL_PATH).is_empty()
        );

        // Identifier doc tombstones require identifier boundaries on both sides (so
        // `resolve_junctions` does not false-match `resolve_junctions_in_step`).
        let safe_super = "/// Delegates internally via `resolve_junctions_in_step`.\n";
        let safe_lines = extract_rust_doc_and_test_fn_lines(
            safe_super,
            &strip_comments_and_literals_preserve_tests(safe_super),
        );
        assert!(
            scan_doc_tombstones_in_lines(EXCISIONS, &safe_lines, "crates/kernel/src/demo.rs")
                .is_empty()
        );
        let exact_obsolete = concat!("/// Calls `resolve_", "junctions` directly.\n");
        let exact_lines = extract_rust_doc_and_test_fn_lines(
            exact_obsolete,
            &strip_comments_and_literals_preserve_tests(exact_obsolete),
        );
        assert!(
            scan_doc_tombstones_in_lines(EXCISIONS, &exact_lines, "crates/kernel/src/demo.rs")
                .iter()
                .any(|h| h.contains("EXC-28"))
        );

        // `--why-locus` reverse lookup works on structs, modules, and unknown queries.
        let q1 = query_why_locus("PortObservation");
        assert!(q1.contains("EXC-01"));
        let q2 = query_why_locus("lane_select");
        assert!(q2.contains("EXC-10"));
        let q_none = query_why_locus("nonexistent_symbol_xyz");
        assert!(q_none.contains("No excision records matched"));
    }
}
