// name: xtask/src/gates/purity_metadata.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Read-only `CoreDomainAgnostic` metadata and foreign-language boundary scanner covering all
//! domain-neutral crate `Cargo.toml` `description` values (single- and multi-line), C/C++ public
//! headers (`ffi/include/liminika/*.{h,hpp}`), Python bindings (`ffi/bindings/python/`), and
//! `ffi/abi_manifest.json`.

use std::fs;
use std::path::Path;

use crate::envelope::{
    CONSTITUTIONAL_BANNED_VOCAB, CORE_DOMAIN_CATEGORIES, DOMAIN_BANNED_COMPOUNDS,
    GLOBAL_BANNED_COMPOUNDS, NORMALIZED_FORBIDDEN_COMPOUNDS, NORMALIZED_FORBIDDEN_DOT_EXTS,
    NORMALIZED_FORBIDDEN_WORDS, VocabPolicy, WORKSPACE_CRATES,
};
use crate::scanner::{RepoTree, scan_two_stage_forbidden_line, split_ident_tokens};

/// Scans non-Rust core-domain metadata text (C/C++ public headers, Python bindings, JSON ABI
/// manifest, and neutral crate `Cargo.toml` `description` fields) for constitutional, normalized
/// two-stage, and external-domain vocabulary without enforcing the Rust spatial `field`/`fields`
/// rule on C/JSON/Python syntax.
pub fn scan_core_domain_metadata_text(text: &str, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let lineno = idx + 1;
        for hit in scan_two_stage_forbidden_line(
            line,
            NORMALIZED_FORBIDDEN_COMPOUNDS,
            NORMALIZED_FORBIDDEN_WORDS,
            NORMALIZED_FORBIDDEN_DOT_EXTS,
        ) {
            violations.push(format!(
                "Domain-agnostic metadata gate (normalized): {rel_path}:{lineno}: disallowed {hit}"
            ));
        }
        let lower = line.to_ascii_lowercase();
        for &compound in GLOBAL_BANNED_COMPOUNDS
            .iter()
            .chain(DOMAIN_BANNED_COMPOUNDS.iter())
        {
            if lower.contains(compound) {
                violations.push(format!(
                    "Domain-agnostic metadata gate: {rel_path}:{lineno}: disallowed term \
                     `{compound}`"
                ));
            }
        }
        let bytes = line.as_bytes();
        let n = bytes.len();
        let mut i = 0;
        while i < n {
            if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
                let start = i;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let word = &line[start..i];
                for sub in split_ident_tokens(word) {
                    if CONSTITUTIONAL_BANNED_VOCAB.contains(&sub.as_str()) {
                        violations.push(format!(
                            "Domain-agnostic metadata gate: {rel_path}:{lineno}: disallowed word \
                             `{sub}` in `{word}`"
                        ));
                    } else if let Some(category) = CORE_DOMAIN_CATEGORIES
                        .iter()
                        .find_map(|&(cat, words)| words.contains(&sub.as_str()).then_some(cat))
                    {
                        violations.push(format!(
                            "Domain-agnostic metadata gate ({category}): {rel_path}:{lineno}: \
                             disallowed domain word `{sub}` in `{word}`"
                        ));
                    }
                }
            } else {
                i += 1;
            }
        }
    }
    violations
}

/// Extracts single-line and multi-line `[package]` `description` lines `(1-based lineno, text)`
/// from a `Cargo.toml` manifest.
pub fn extract_package_description_lines(toml_text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut in_package = false;
    let mut multi_delim: Option<&'static str> = None;

    for (idx, line) in toml_text.lines().enumerate() {
        let lineno = idx + 1;
        let trimmed = line.trim();
        if let Some(delim) = multi_delim {
            out.push((lineno, line.to_string()));
            if trimmed.contains(delim) {
                multi_delim = None;
            }
            continue;
        }
        if trimmed.starts_with('[') && !trimmed.starts_with("[[") {
            in_package = trimmed == "[package]";
            continue;
        }
        if !in_package {
            continue;
        }
        let Some(rest) = trimmed.strip_prefix("description") else {
            continue;
        };
        let rest_ws = rest.trim_start();
        let Some(after_eq) = rest_ws.strip_prefix('=') else {
            continue;
        };
        let rhs = after_eq.trim_start();
        out.push((lineno, line.to_string()));
        for delim in ["\"\"\"", "'''"] {
            if let Some(after_open) = rhs.strip_prefix(delim)
                && !after_open.contains(delim)
            {
                multi_delim = Some(delim);
                break;
            }
        }
    }
    out
}

/// Runs read-only `CoreDomainAgnostic` metadata checks across all domain-neutral crate manifests,
/// C/C++ public headers, Python bindings, and `ffi/abi_manifest.json`.
pub fn check_core_domain_metadata(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();

    // 1. Every `CoreDomainAgnostic` crate manifest `[package].description` (single & multi-line).
    for spec in WORKSPACE_CRATES {
        if spec.vocab_policy != VocabPolicy::CoreDomainAgnostic {
            continue;
        }
        let rel = format!("{}/Cargo.toml", spec.dir);
        match fs::read_to_string(repo_root.join(&rel)) {
            Ok(text) => {
                for (lineno, desc_line) in extract_package_description_lines(&text) {
                    for err in scan_core_domain_metadata_text(&desc_line, &rel) {
                        violations.push(err.replace(":1:", &format!(":{lineno}:")));
                    }
                }
            }
            Err(e) => violations.push(format!(
                "Domain-agnostic metadata gate: failed reading `{rel}`: {e}"
            )),
        }
    }

    // 2. Public C/C++ headers, Python ctypes bindings, and ABI manifest JSON.
    for file in &tree.files {
        let rel = file.rel.as_str();
        let is_c_header = rel.starts_with("ffi/include/liminika/")
            && (rel.ends_with(".h") || rel.ends_with(".hpp"));
        let is_py_binding = rel.starts_with("ffi/bindings/python/")
            && (rel.ends_with(".py") || rel.ends_with(".md"));
        let is_abi_manifest = rel == "ffi/abi_manifest.json";
        if is_c_header || is_py_binding || is_abi_manifest {
            match fs::read_to_string(repo_root.join(rel)) {
                Ok(text) => violations.extend(scan_core_domain_metadata_text(&text, rel)),
                Err(e) => violations.push(format!(
                    "Domain-agnostic metadata gate: failed reading `{rel}`: {e}"
                )),
            }
        }
    }

    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_scanner_handles_multiline_toml_hpp_python_json_and_two_stage_compounds() {
        let toml = "[package]\nname = \"demo\"\ndescription = \"\"\"\nDomain-agnostic substrate\n\
                    with hidden chatbot integration\n\"\"\"\n[dependencies]\ndescription = \"ok\"\n";
        let lines = extract_package_description_lines(toml);
        assert_eq!(lines.len(), 4);
        let hits: Vec<String> = lines
            .iter()
            .flat_map(|(ln, txt)| {
                scan_core_domain_metadata_text(txt, "adapters/shadow/Cargo.toml")
                    .into_iter()
                    .map(move |e| e.replace(":1:", &format!(":{ln}:")))
            })
            .collect();
        assert!(
            hits.iter()
                .any(|h| h.contains(":5:") && h.contains("chatbot")),
            "expected multiline Cargo.toml hit on line 5, got {hits:?}"
        );

        let hpp_bad = "// Bridge for PresenceAnchor over vllm\n";
        let hpp_hits = scan_core_domain_metadata_text(hpp_bad, "ffi/include/liminika/liminika.hpp");
        assert!(hpp_hits.iter().any(|h| h.contains("normalized")));
        assert!(hpp_hits.iter().any(|h| h.contains("vllm")));

        let py_bad = "# Wrapper over openai endpoint\n";
        assert!(
            !scan_core_domain_metadata_text(py_bad, "ffi/bindings/python/liminika_ffi/_abi.py")
                .is_empty()
        );

        let json_bad = "{ \"doc\": \"stores qdrant vectors\" }\n";
        assert!(!scan_core_domain_metadata_text(json_bad, "ffi/abi_manifest.json").is_empty());

        let clean = "/* Safe memcpy transfer over fixed C POD fields */\n\
                     description = \"Domain-agnostic pure integer substrate\"\n";
        assert!(
            scan_core_domain_metadata_text(clean, "ffi/include/liminika/lmnk_abi.h").is_empty()
        );
    }
}
