// name: xtask/src/gates/doc_tone.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Public Markdown terminology, companion-app vocabulary isolation, internal step-label
//! prohibition, and neutral technical prose tone gate driven by [`crate::scanner::RepoTree`].

use std::fs;
use std::path::Path;

use crate::envelope::{
    COMPANION_FORBIDDEN_EXACT_WORDS, CONSTITUTIONAL_BANNED_VOCAB, EXCISION_MAP_REL_PATH,
    NORMALIZED_FORBIDDEN_COMPOUNDS, NORMALIZED_FORBIDDEN_DOT_EXTS, NORMALIZED_FORBIDDEN_WORDS,
    PUBLIC_DOC_EXCLAMATION_ALLOWLIST, PUBLIC_DOC_FORBIDDEN_TOKENS, PUBLIC_DOC_HYPE_WORDS,
};
use crate::scanner::{RepoTree, contains_ascii_word_or_token, scan_two_stage_forbidden_line};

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
    }
    violations
}

#[cfg(test)]
mod tests {
    use super::*;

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

        // Paired positive controls for two-stage normalized variants & `.chr` extension.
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
