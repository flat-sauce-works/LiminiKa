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
    RepoTree, is_ident_cont, is_ident_start, iter_idents, line_number_at, parse_manifest_deps,
    read_ident, skip_balanced_delim, skip_ws, strip_comments_preserve_lines,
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

/// Structured 3-bucket summary returned by [`classify_pub_items_scoped`].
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

const FORMAT_CAPTURE_MACROS: &[&str] = &[
    "format",
    "format_args",
    "write",
    "writeln",
    "print",
    "println",
    "eprint",
    "eprintln",
    "panic",
    "assert",
    "assert_eq",
    "assert_ne",
    "debug_assert",
    "debug_assert_eq",
    "debug_assert_ne",
    "unimplemented",
    "todo",
];

fn push_inline_format_placeholders(lit_inner: &str, out: &mut Vec<String>) {
    let bytes = lit_inner.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        if bytes[i] == b'{' {
            if i + 1 < n && bytes[i + 1] == b'{' {
                i += 2;
                continue;
            }
            let start = i + 1;
            if start < n && is_ident_start(bytes[start]) {
                let mut end = start + 1;
                while end < n && is_ident_cont(bytes[end]) {
                    end += 1;
                }
                if end < n && matches!(bytes[end], b'}' | b':') {
                    out.push(lit_inner[start..end].to_string());
                }
                i = end;
                continue;
            }
        } else if bytes[i] == b'}' && i + 1 < n && bytes[i + 1] == b'}' {
            i += 2;
            continue;
        }
        i += 1;
    }
}

/// Extracts Rust inline format-argument identifiers (e.g., `format!("{CONST}")` or
/// `writeln!(out, "{VAL:?}")`) from `prod_no_comments` so constants/locals used strictly inside
/// format-string captures are not misclassified as dead exports.
pub fn extract_format_string_idents(prod_no_comments: &str) -> Vec<String> {
    let bytes = prod_no_comments.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        let Some((ident, next)) = read_ident(prod_no_comments, i) else {
            i += 1;
            continue;
        };
        if !FORMAT_CAPTURE_MACROS.contains(&ident) {
            i = next;
            continue;
        }
        let bang = skip_ws(bytes, next);
        if bang >= n || bytes[bang] != b'!' {
            i = next;
            continue;
        }
        let open = skip_ws(bytes, bang + 1);
        let Some((o, c)) = bytes.get(open).and_then(|&b| match b {
            b'(' => Some((b'(', b')')),
            b'[' => Some((b'[', b']')),
            b'{' => Some((b'{', b'}')),
            _ => None,
        }) else {
            i = bang + 1;
            continue;
        };
        let mut j = open + 1;
        let mut depth = 1usize;
        while j < n && depth > 0 {
            match bytes[j] {
                b'"' => {
                    let s_start = j + 1;
                    j += 1;
                    while j < n {
                        if bytes[j] == b'\\' {
                            j = (j + 2).min(n);
                        } else if bytes[j] == b'"' {
                            push_inline_format_placeholders(
                                &prod_no_comments[s_start..j],
                                &mut out,
                            );
                            j += 1;
                            break;
                        } else {
                            j += 1;
                        }
                    }
                }
                b'r' if j + 1 < n && matches!(bytes[j + 1], b'#' | b'"') => {
                    let mut hashes = 0usize;
                    let mut k = j + 1;
                    while k < n && bytes[k] == b'#' {
                        hashes += 1;
                        k += 1;
                    }
                    if k < n && bytes[k] == b'"' {
                        let s_start = k + 1;
                        k += 1;
                        while k < n {
                            if bytes[k] == b'"'
                                && k + hashes < n
                                && bytes[k + 1..=k + hashes].iter().all(|&b| b == b'#')
                            {
                                push_inline_format_placeholders(
                                    &prod_no_comments[s_start..k],
                                    &mut out,
                                );
                                k += hashes + 1;
                                break;
                            }
                            k += 1;
                        }
                        j = k;
                    } else {
                        j += 1;
                    }
                }
                b if b == o => {
                    depth += 1;
                    j += 1;
                }
                b if b == c => {
                    depth -= 1;
                    j += 1;
                }
                _ => j += 1,
            }
        }
        i = j;
    }
    out
}

/// Counts identifier occurrences across `text`, returning `(all_counts, free_ident_counts)` where
/// `free_ident_counts` excludes dot-preceded `.method()` / `.field` accesses so method calls of
/// the same name cannot mask an unused top-level `pub fn`.
fn count_idents_split(
    text: &str,
    extra_format_idents: &[String],
) -> (BTreeMap<String, usize>, BTreeMap<String, usize>) {
    let bytes = text.as_bytes();
    let mut all_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut free_map: BTreeMap<String, usize> = BTreeMap::new();
    for (offset, id) in iter_idents(text) {
        *all_map.entry(id.to_string()).or_insert(0) += 1;
        let mut prev = offset;
        while prev > 0 && bytes[prev - 1].is_ascii_whitespace() {
            prev -= 1;
        }
        let dot_preceded =
            prev > 0 && bytes[prev - 1] == b'.' && !(prev >= 2 && bytes[prev - 2] == b'.');
        if !dot_preceded {
            *free_map.entry(id.to_string()).or_insert(0) += 1;
        }
    }
    for id in extra_format_idents {
        *all_map.entry(id.clone()).or_insert(0) += 1;
        *free_map.entry(id.clone()).or_insert(0) += 1;
    }
    (all_map, free_map)
}

#[cfg(test)]
fn count_idents(text: &str) -> BTreeMap<String, usize> {
    count_idents_split(text, &[]).0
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
                    while j < n {
                        match bytes[j] {
                            b'{' => j = skip_balanced_delim(bytes, j, b'{', b'}'),
                            b';' => {
                                j += 1;
                                break;
                            }
                            _ => j += 1,
                        }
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

/// Computes the set of workspace crate directories that can transitively import `crate_dir`
/// (including `crate_dir` itself, plus any isolated eval workspace depending on it).
fn reachable_consumer_crates(
    crate_dir: &str,
    eval_dep_pkgs: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut reachable_dirs: BTreeSet<String> = [crate_dir.to_string()].into_iter().collect();
    let mut reachable_pkgs: BTreeSet<&str> = WORKSPACE_CRATES
        .iter()
        .filter(|c| c.dir == crate_dir)
        .map(|c| c.pkg_name)
        .collect();
    loop {
        let mut grew = false;
        for spec in WORKSPACE_CRATES {
            if spec.tier == WorkspaceTier::Tooling || reachable_dirs.contains(spec.dir) {
                continue;
            }
            if spec
                .allowed_internal_deps
                .iter()
                .any(|d| reachable_pkgs.contains(d))
            {
                reachable_dirs.insert(spec.dir.to_string());
                reachable_pkgs.insert(spec.pkg_name);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    if reachable_pkgs.iter().any(|p| eval_dep_pkgs.contains(*p)) {
        reachable_dirs.insert("archive/eval/candle_eval".to_string());
    }
    reachable_dirs
}

/// Classifies `items` into the 3 non-blocking dead-export buckets from pre-extracted corpora.
#[cfg(test)]
pub fn classify_pub_items(
    items: &[PubItem],
    prod_ident_counts: &BTreeMap<String, usize>,
    test_idents: &BTreeSet<String>,
    doctest_and_ffi_idents: &BTreeSet<String>,
) -> DeadAuditReport {
    let mut by_crate_all: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut by_crate_free: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut reach: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let all_dirs: BTreeSet<String> = items.iter().map(|i| i.crate_dir.clone()).collect();
    for dir in &all_dirs {
        reach.insert(dir.clone(), all_dirs.clone());
    }
    if let Some(first) = all_dirs.iter().next() {
        by_crate_all.insert(first.clone(), prod_ident_counts.clone());
        by_crate_free.insert(first.clone(), prod_ident_counts.clone());
    }
    classify_pub_items_scoped(
        items,
        &by_crate_all,
        &by_crate_free,
        &reach,
        test_idents,
        doctest_and_ffi_idents,
    )
}

/// Crate-DAG and dot-free-aware 3-bucket dead-export classifier.
pub fn classify_pub_items_scoped(
    items: &[PubItem],
    prod_all_by_crate: &BTreeMap<String, BTreeMap<String, usize>>,
    prod_free_by_crate: &BTreeMap<String, BTreeMap<String, usize>>,
    reachable_by_crate: &BTreeMap<String, BTreeSet<String>>,
    test_idents: &BTreeSet<String>,
    doctest_and_ffi_idents: &BTreeSet<String>,
) -> DeadAuditReport {
    let mut report = DeadAuditReport {
        total_pub_items: items.len(),
        ..DeadAuditReport::default()
    };

    for item in items {
        let Some(consumers) = reachable_by_crate.get(&item.crate_dir) else {
            continue;
        };
        let counts_by_crate = if item.kind == "fn" {
            prod_free_by_crate
        } else {
            prod_all_by_crate
        };
        let total_prod: usize = consumers
            .iter()
            .filter_map(|dir| counts_by_crate.get(dir)?.get(&item.name))
            .sum();
        let own_decls = items
            .iter()
            .filter(|other| other.name == item.name && consumers.contains(&other.crate_dir))
            .count()
            .max(1);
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
    let all_prod_crate_dirs: Vec<&str> = WORKSPACE_CRATES
        .iter()
        .filter(|c| c.tier != WorkspaceTier::Tooling)
        .map(|c| c.dir)
        .chain(std::iter::once("archive/eval/candle_eval"))
        .collect();

    let eval_dep_pkgs: BTreeSet<String> =
        fs::read_to_string(repo_root.join("archive/eval/candle_eval/Cargo.toml"))
            .map(|text| {
                parse_manifest_deps(&text)
                    .into_iter()
                    .map(|(_, dep, _)| dep)
                    .collect()
            })
            .unwrap_or_default();

    let mut pub_items = Vec::new();
    let mut prod_all_by_crate: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut prod_free_by_crate: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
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
            } else if let Some(&owner_dir) = all_prod_crate_dirs
                .iter()
                .find(|d| rel.starts_with(&format!("{d}/src/")))
            {
                let prod_code = parsed.prod_code();
                if lib_crate_dirs.contains(owner_dir) {
                    pub_items.extend(extract_top_level_pub_items_from_code(
                        owner_dir, rel, prod_code,
                    ));
                }
                let prod = strip_pub_use_lines(prod_code);
                let fmt_idents = extract_format_string_idents(parsed.prod_no_comments());
                let (file_all, file_free) = count_idents_split(&prod, &fmt_idents);
                let all_entry = prod_all_by_crate.entry(owner_dir.to_string()).or_default();
                for (k, v) in file_all {
                    *all_entry.entry(k).or_insert(0) += v;
                }
                let free_entry = prod_free_by_crate.entry(owner_dir.to_string()).or_default();
                for (k, v) in file_free {
                    *free_entry.entry(k).or_insert(0) += v;
                }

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

    let reachable_by_crate: BTreeMap<String, BTreeSet<String>> = lib_crate_dirs
        .iter()
        .map(|&d| (d.to_string(), reachable_consumer_crates(d, &eval_dep_pkgs)))
        .collect();
    let test_idents: BTreeSet<String> = iter_idents(&test_corpus)
        .into_iter()
        .map(|(_, id)| id.to_string())
        .collect();
    let doc_ffi_idents: BTreeSet<String> = iter_idents(&doctest_ffi_corpus)
        .into_iter()
        .map(|(_, id)| id.to_string())
        .collect();

    let report = classify_pub_items_scoped(
        &pub_items,
        &prod_all_by_crate,
        &prod_free_by_crate,
        &reachable_by_crate,
        &test_idents,
        &doc_ffi_idents,
    );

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

    #[test]
    fn dead_audit_recognizes_inline_format_captures_and_catches_method_and_crate_shadowing() {
        // 1. Inline `format!("{FMT_CONST}")` and `writeln!(buf, "{FMT_DEBUG:?}")` are live,
        //    while plain non-format strings `"{NOT_FMT}"` and escaped `"{{ESCAPED}}"` are ignored.
        let fmt_src = r#"
pub const FMT_CONST: u32 = 1;
pub const FMT_DEBUG: u32 = 2;
pub const NOT_FMT: u32 = 3;
pub const ESCAPED: u32 = 4;
pub fn render(buf: &mut String) -> String {
    let _ = "{NOT_FMT}";
    let _ = format!("{{ESCAPED}} {FMT_CONST}");
    let _ = writeln!(buf, "{FMT_DEBUG:?}");
    String::new()
}
"#;
        let parsed = ParsedRustFile::from_source(fmt_src.to_string());
        let extracted = extract_format_string_idents(parsed.prod_no_comments());
        assert!(extracted.iter().any(|id| id == "FMT_CONST"));
        assert!(extracted.iter().any(|id| id == "FMT_DEBUG"));
        assert!(!extracted.iter().any(|id| id == "NOT_FMT"));
        assert!(!extracted.iter().any(|id| id == "ESCAPED"));

        // 2. Method call `pipe.heal_slot()` inside a wrapper `pub fn heal_slot()` must NOT mask
        //    `heal_slot` as used, and an upstream crate's call must NOT count for an unreachable
        //    downstream wrapper with the same name.
        let wrapper_src = "pub fn heal_slot(pipe: &mut Pipe) { pipe.heal_slot(); }\n";
        let wrapper_items = extract_top_level_pub_items(
            "apps/liminika/kit",
            "apps/liminika/kit/src/slot.rs",
            wrapper_src,
        );
        let wrapper_parsed = ParsedRustFile::from_source(wrapper_src.to_string());
        let (all_map, free_map) = count_idents_split(wrapper_parsed.prod_code(), &[]);
        let mut prod_all = BTreeMap::new();
        let mut prod_free = BTreeMap::new();
        prod_all.insert("apps/liminika/kit".to_string(), all_map);
        prod_free.insert("apps/liminika/kit".to_string(), free_map);
        let mut reach = BTreeMap::new();
        reach.insert(
            "apps/liminika/kit".to_string(),
            ["apps/liminika/kit".to_string()].into_iter().collect(),
        );
        let rep = classify_pub_items_scoped(
            &wrapper_items,
            &prod_all,
            &prod_free,
            &reach,
            &BTreeSet::new(),
            &BTreeSet::new(),
        );
        assert_eq!(rep.completely_orphaned.len(), 1);
        assert_eq!(rep.completely_orphaned[0].name, "heal_slot");
    }
}
