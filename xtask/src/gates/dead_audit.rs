// name: xtask/src/gates/dead_audit.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Static Dead-Surface Audit: Hybrid dead-export and zero-consumer `pub` audit (`--audit-dead`, optionally
//! paired with `--with-rustc`).
//!
//! Classifies public Rust items (`fn`, `struct`, `enum`, `type`, `const`, `trait`) with zero
//! production references outside their defining occurrence into 3 non-blocking diagnostic buckets:
//! 1. **Completely Orphaned** (`0` production, `0` test, `0` doctest/FFI consumers)
//! 2. **Test-Only** (`0` production, `>= 1` test/bench/fuzz consumer)
//! 3. **Doctest / FFI Contract** (`0` production, `>= 1` doctest or C-ABI header/test consumer)

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

use crate::envelope::{SUB_MANIFESTS, SubManifestKind, WORKSPACE_CRATES, WorkspaceTier};
#[cfg(test)]
use crate::scanner::ParsedRustFile;
use crate::scanner::{
    RepoTree, iter_idents, line_number_at, read_ident, skip_ws, strip_comments_preserve_lines,
    strip_literals_preserve_lines,
};

/// Extracted `pub` item candidate inspected by `--audit-dead`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PubItem {
    /// Owning crate directory (e.g., `"substrate/abstraction/kernel"`).
    pub crate_dir: String,
    /// Repository-relative POSIX source file.
    pub file: String,
    /// 1-based line number of the declaration.
    pub line: usize,
    /// Item kind (`fn`, `struct`, `enum`, `type`, `const`, `trait`).
    pub kind: &'static str,
    /// Item identifier name.
    pub name: String,
    /// `true` when declared `pub [unsafe] extern "C" fn`.
    pub is_extern_c: bool,
}

/// Structured 3-bucket summary returned by [`classify_pub_items`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DeadAuditReport {
    /// Total `pub` items scanned across active library crates.
    pub total_pub_items: usize,
    /// Bucket 1: completely orphaned (`0` prod, `0` test, `0` doctest/FFI).
    pub completely_orphaned: Vec<PubItem>,
    /// Bucket 2: test-only (`0` prod, `>= 1` test).
    pub test_only: Vec<PubItem>,
    /// Bucket 3: doctest or C-ABI contract (`0` prod, `>= 1` doctest or FFI).
    pub doctest_or_ffi: Vec<PubItem>,
}

/// Extracts top-level `pub` items (`fn`, `struct`, `enum`, `type`, `const`, `trait`) from a
/// single non-test Rust source file.
#[cfg(test)]
pub fn extract_top_level_pub_items(crate_dir: &str, rel_file: &str, raw_rs: &str) -> Vec<PubItem> {
    let parsed = ParsedRustFile::from_source(raw_rs.to_string());
    extract_top_level_pub_items_from_code(crate_dir, rel_file, parsed.prod_code())
}

fn extract_top_level_pub_items_from_code(
    crate_dir: &str,
    rel_file: &str,
    code: &str,
) -> Vec<PubItem> {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut items = Vec::new();
    let mut i = 0usize;
    let mut brace_depth = 0usize;

    while i < n {
        if bytes[i] == b'{' {
            brace_depth += 1;
            i += 1;
            continue;
        }
        if bytes[i] == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if brace_depth != 0 {
            i += 1;
            continue;
        }
        let Some((ident, next)) = read_ident(code, i) else {
            i += 1;
            continue;
        };
        if ident == "pub" {
            let mut p = skip_ws(bytes, next);
            // Skip restricted visibility `pub(crate)` / `pub(super)` / `pub(in ...)`.
            if p < n && bytes[p] == b'(' {
                i = p + 1;
                continue;
            }
            let mut is_extern_c = false;
            while let Some((kw, after_kw)) = read_ident(code, p) {
                match kw {
                    "const" => {
                        let peek = skip_ws(bytes, after_kw);
                        if let Some((next_kw, _)) = read_ident(code, peek)
                            && matches!(next_kw, "fn" | "unsafe" | "extern")
                        {
                            p = peek;
                            continue;
                        }
                        // `pub const NAME: ...`
                        if let Some((name, after_name)) = read_ident(code, peek) {
                            let colon = skip_ws(bytes, after_name);
                            if colon < n && bytes[colon] == b':' {
                                items.push(PubItem {
                                    crate_dir: crate_dir.to_string(),
                                    file: rel_file.to_string(),
                                    line: line_number_at(code, i),
                                    kind: "const",
                                    name: name.to_string(),
                                    is_extern_c: false,
                                });
                            }
                        }
                        break;
                    }
                    "unsafe" | "async" => {
                        p = skip_ws(bytes, after_kw);
                    }
                    "extern" => {
                        p = skip_ws(bytes, after_kw);
                        is_extern_c = true;
                        // Skip stripped ABI literal gap (originally `"C"`).
                        while p < n && bytes[p].is_ascii_whitespace() {
                            p += 1;
                        }
                    }
                    "fn" | "struct" | "enum" | "type" | "trait" => {
                        let kind: &'static str = match kw {
                            "fn" => "fn",
                            "struct" => "struct",
                            "enum" => "enum",
                            "type" => "type",
                            _ => "trait",
                        };
                        let name_pos = skip_ws(bytes, after_kw);
                        if let Some((name, _)) = read_ident(code, name_pos) {
                            items.push(PubItem {
                                crate_dir: crate_dir.to_string(),
                                file: rel_file.to_string(),
                                line: line_number_at(code, i),
                                kind,
                                name: name.to_string(),
                                is_extern_c,
                            });
                        }
                        break;
                    }
                    _ => break,
                }
            }
        }
        i = next;
    }

    items
}

/// Extracts Rust doctest fenced code lines from `///` / `//!` doc comments.
fn extract_doctest_code(raw_rs: &str) -> String {
    let mut out = String::new();
    let mut in_fence = false;
    for line in raw_rs.lines() {
        let trimmed = line.trim_start();
        let doc_body = if let Some(rest) = trimmed.strip_prefix("///") {
            rest.trim_start()
        } else if let Some(rest) = trimmed.strip_prefix("//!") {
            rest.trim_start()
        } else {
            in_fence = false;
            continue;
        };
        if doc_body.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            out.push_str(doc_body);
            out.push('\n');
        }
    }
    out
}

/// Counts identifier occurrences across a text slice.
fn count_idents(text: &str) -> BTreeMap<String, usize> {
    let mut map: BTreeMap<String, usize> = BTreeMap::new();
    for (_, id) in iter_idents(text) {
        *map.entry(id.to_string()).or_insert(0) += 1;
    }
    map
}

/// Strips `pub use ...;` statements so re-exports in `lib.rs` do not count as real consumers.
fn strip_pub_use_lines(code: &str) -> String {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if let Some((ident, next)) = read_ident(code, i) {
            if ident == "pub" {
                let p = skip_ws(bytes, next);
                if let Some((kw, after_kw)) = read_ident(code, p)
                    && kw == "use"
                {
                    let mut j = after_kw;
                    let mut depth = 0usize;
                    while j < n {
                        match bytes[j] {
                            b'{' => depth += 1,
                            b'}' => depth = depth.saturating_sub(1),
                            b';' if depth == 0 => {
                                j += 1;
                                break;
                            }
                            _ => {}
                        }
                        j += 1;
                    }
                    i = j;
                    continue;
                }
            }
            out.push_str(ident);
            i = next;
        } else {
            let ch = code[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Classifies `items` into the 3 non-blocking dead-export buckets from pre-extracted corpora.
pub fn classify_pub_items(
    items: &[PubItem],
    prod_ident_counts: &BTreeMap<String, usize>,
    test_idents: &BTreeSet<String>,
    doctest_and_ffi_idents: &BTreeSet<String>,
) -> DeadAuditReport {
    let mut report = DeadAuditReport {
        total_pub_items: items.len(),
        ..DeadAuditReport::default()
    };
    let mut decl_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for item in items {
        *decl_counts.entry(item.name.as_str()).or_insert(0) += 1;
    }

    for item in items {
        let total_prod = prod_ident_counts.get(&item.name).copied().unwrap_or(0);
        let own_decls = decl_counts.get(item.name.as_str()).copied().unwrap_or(1);
        let non_decl_prod_refs = total_prod.saturating_sub(own_decls);
        if non_decl_prod_refs > 0 {
            continue;
        }
        if item.is_extern_c || doctest_and_ffi_idents.contains(&item.name) {
            report.doctest_or_ffi.push(item.clone());
        } else if test_idents.contains(&item.name) {
            report.test_only.push(item.clone());
        } else {
            report.completely_orphaned.push(item.clone());
        }
    }
    report
}

/// Runs Static Dead-Surface Audit (`--audit-dead`) across the active workspace library crates.
pub fn run_dead_audit(repo_root: &Path, with_rustc: bool) -> Result<String, String> {
    let tree = RepoTree::scan(repo_root).map_err(|e| format!("RepoTree scan failed: {e}"))?;

    let lib_crate_dirs: BTreeSet<&str> = WORKSPACE_CRATES
        .iter()
        .filter(|c| c.has_lib && c.tier != WorkspaceTier::Tooling)
        .map(|c| c.dir)
        .collect();

    let mut pub_items = Vec::new();
    let mut prod_corpus = String::new();
    let mut test_corpus = String::new();
    let mut doctest_ffi_corpus = String::new();

    for file in &tree.files {
        let rel = file.rel.as_str();
        if rel.ends_with(".rs") {
            let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
                continue;
            };
            if rel.contains("/tests/") || rel.contains("/benches/") || rel.starts_with("fuzz/") {
                test_corpus.push_str(parsed.full_code());
                test_corpus.push('\n');
            } else if rel.starts_with("substrate/")
                || rel.starts_with("adapters/")
                || rel.starts_with("platform/")
                || rel.starts_with("apps/")
                || rel.starts_with("archive/eval/candle_eval/src/")
            {
                let prod_code = parsed.prod_code();
                if let Some(&cdir) = lib_crate_dirs
                    .iter()
                    .find(|d| rel.starts_with(&format!("{d}/src/")))
                {
                    pub_items.extend(extract_top_level_pub_items_from_code(cdir, rel, prod_code));
                }
                let prod = strip_pub_use_lines(prod_code);
                prod_corpus.push_str(&prod);
                prod_corpus.push('\n');

                let ut = parsed.test_only_code();
                if !ut.is_empty() {
                    test_corpus.push_str(ut);
                    test_corpus.push('\n');
                }
                let dt = extract_doctest_code(&parsed.source);
                if !dt.is_empty() {
                    doctest_ffi_corpus.push_str(&dt);
                    doctest_ffi_corpus.push('\n');
                }
            }
        } else if (rel.starts_with("ffi/include/") || rel.starts_with("ffi/tests/"))
            && (rel.ends_with(".h")
                || rel.ends_with(".hpp")
                || rel.ends_with(".c")
                || rel.ends_with(".cpp"))
            && let Ok(raw) = fs::read_to_string(repo_root.join(rel))
        {
            doctest_ffi_corpus.push_str(&strip_literals_preserve_lines(
                &strip_comments_preserve_lines(&raw),
            ));
            doctest_ffi_corpus.push('\n');
        }
    }

    let prod_counts = count_idents(&prod_corpus);
    let test_idents: BTreeSet<String> = iter_idents(&test_corpus)
        .into_iter()
        .map(|(_, id)| id.to_string())
        .collect();
    let doc_ffi_idents: BTreeSet<String> = iter_idents(&doctest_ffi_corpus)
        .into_iter()
        .map(|(_, id)| id.to_string())
        .collect();

    let report = classify_pub_items(&pub_items, &prod_counts, &test_idents, &doc_ffi_idents);

    let mut out = format!(
        "Dead-export & zero-consumer `pub` audit (Static Dead-Surface Audit — non-blocking):\n\
         Scanned {} top-level `pub` items across {} active library crates.\n\
         Summary: Bucket 1 (Completely Orphaned) = {} | Bucket 2 (Test-Only) = {} | \
         Bucket 3 (Doctest/FFI Contract) = {}\n",
        report.total_pub_items,
        lib_crate_dirs.len(),
        report.completely_orphaned.len(),
        report.test_only.len(),
        report.doctest_or_ffi.len(),
    );

    out.push_str("\n[Bucket 1: Completely Orphaned (0 prod, 0 test, 0 doctest/FFI)]\n");
    if report.completely_orphaned.is_empty() {
        out.push_str("  (none)\n");
    } else {
        for item in &report.completely_orphaned {
            out.push_str(&format!(
                "  {}:{}  pub {} {}\n",
                item.file, item.line, item.kind, item.name
            ));
        }
    }

    out.push_str("\n[Bucket 2: Test-Only (0 prod, >= 1 test/bench/fuzz)]\n");
    if report.test_only.is_empty() {
        out.push_str("  (none)\n");
    } else {
        for item in &report.test_only {
            out.push_str(&format!(
                "  {}:{}  pub {} {}\n",
                item.file, item.line, item.kind, item.name
            ));
        }
    }

    out.push_str("\n[Bucket 3: Doctest / FFI Contract (0 prod, >= 1 doctest or C-ABI)]\n");
    if report.doctest_or_ffi.is_empty() {
        out.push_str("  (none)\n");
    } else {
        for item in &report.doctest_or_ffi {
            out.push_str(&format!(
                "  {}:{}  pub {} {}\n",
                item.file, item.line, item.kind, item.name
            ));
        }
    }

    if with_rustc {
        out.push_str(
            "\n[Compiler-Assisted Check: RUSTFLAGS=\"-W unreachable-pub -W dead-code\"]\n",
        );
        let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
        let cmd_out = Command::new(&cargo)
            .args([
                "check",
                "--locked",
                "--workspace",
                "--exclude",
                "xtask",
                "--lib",
                "--all-features",
                "--target-dir",
                "target/dead-audit",
            ])
            .env("RUSTFLAGS", "-W unreachable-pub -W dead-code")
            .current_dir(repo_root)
            .output()
            .map_err(|e| format!("failed to run compiler-assisted dead audit: {e}"))?;
        let stderr = String::from_utf8_lossy(&cmd_out.stderr);
        let mut all_warn_lines: Vec<String> = stderr
            .lines()
            .filter(|l| {
                l.contains("warning:")
                    || l.contains("unreachable_pub")
                    || l.contains("dead_code")
                    || l.contains("--> ")
            })
            .map(str::to_string)
            .collect();

        for sub in SUB_MANIFESTS {
            if sub.kind != SubManifestKind::IsolatedWorkspace || sub.decoupled_eval {
                continue;
            }
            let target_dir = format!("target/dead-audit-{}", sub.dir.replace('/', "-"));
            let sub_out = Command::new(&cargo)
                .args([
                    "check",
                    "--locked",
                    "--manifest-path",
                    sub.manifest_rel,
                    "--lib",
                    "--target-dir",
                    target_dir.as_str(),
                ])
                .env("RUSTFLAGS", "-W unreachable-pub -W dead-code")
                .current_dir(repo_root)
                .output()
                .map_err(|e| format!("failed to run dead audit for `{}`: {e}", sub.dir))?;
            let sub_stderr = String::from_utf8_lossy(&sub_out.stderr);
            for line in sub_stderr.lines() {
                if line.contains("warning:")
                    || line.contains("unreachable_pub")
                    || line.contains("dead_code")
                    || line.contains("--> ")
                {
                    all_warn_lines.push(line.to_string());
                }
            }
        }

        if all_warn_lines.is_empty() {
            out.push_str("  (0 unreachable-pub / dead-code warnings)\n");
        } else {
            for line in all_warn_lines.iter().take(80) {
                out.push_str(&format!("  {line}\n"));
            }
            if all_warn_lines.len() > 80 {
                out.push_str(&format!(
                    "  ... ({} additional warning lines truncated)\n",
                    all_warn_lines.len() - 80
                ));
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_and_negative_controls_for_three_bucket_dead_audit() {
        let src = r#"
pub const LIVE_CONST: u8 = 1;
pub const ORPHAN_CONST: u8 = 2;
pub fn test_only_helper() -> u8 { LIVE_CONST }
pub extern "C" fn lmnk_ffi_entry() -> u32 { 0 }
/// ```
/// let _ = doctest_only_fn();
/// ```
pub fn doctest_only_fn() -> u8 { LIVE_CONST }
pub(crate) fn internal_only() {}
"#;
        let items = extract_top_level_pub_items(
            "substrate/abstraction/demo",
            "substrate/abstraction/demo/src/lib.rs",
            src,
        );
        let names: Vec<&str> = items.iter().map(|i| i.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "LIVE_CONST",
                "ORPHAN_CONST",
                "test_only_helper",
                "lmnk_ffi_entry",
                "doctest_only_fn"
            ]
        );

        let parsed = ParsedRustFile::from_source(src.to_string());
        let prod = strip_pub_use_lines(parsed.prod_code());
        let prod_counts = count_idents(&prod);
        let test_idents: BTreeSet<String> = ["test_only_helper".to_string()].into_iter().collect();
        let doc_ffi_idents: BTreeSet<String> = iter_idents(&extract_doctest_code(src))
            .into_iter()
            .map(|(_, id)| id.to_string())
            .collect();

        let rep = classify_pub_items(&items, &prod_counts, &test_idents, &doc_ffi_idents);
        assert_eq!(rep.total_pub_items, 5);
        assert_eq!(rep.completely_orphaned.len(), 1);
        assert_eq!(rep.completely_orphaned[0].name, "ORPHAN_CONST");
        assert_eq!(rep.test_only.len(), 1);
        assert_eq!(rep.test_only[0].name, "test_only_helper");
        let bucket3: Vec<&str> = rep.doctest_or_ffi.iter().map(|i| i.name.as_str()).collect();
        assert_eq!(bucket3, vec!["lmnk_ffi_entry", "doctest_only_fn"]);
    }
}
