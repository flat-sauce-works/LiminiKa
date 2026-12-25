// name: xtask/src/scanner/repo_tree.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `.gitignore`-driven repository tree inventory ([`RepoTree`]) and path walking utilities.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, OnceLock};

use super::rust_ir::{ExternCFnSpan, RustIr, TypeDefSpan};

/// Formats `path` relative to `base` using forward slashes.
pub fn rel_posix(base: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(base).unwrap_or(path);
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

/// Returns `true` when `path` resides inside a `tests/` directory relative to `repo_root`.
#[cfg(test)]
pub fn is_test_path(repo_root: &Path, path: &Path) -> bool {
    let rel = path.strip_prefix(repo_root).unwrap_or(path);
    rel.components()
        .any(|c| c.as_os_str().to_str() == Some("tests"))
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

/// Returns `true` when directory `name` matches an exact excluded name or excluded prefix.
pub fn is_excluded_dir_name(name: &str, exact: &[&str], prefixes: &[&str]) -> bool {
    exact.contains(&name) || prefixes.iter().any(|&p| name.starts_with(p))
}

/// Single non-ignored repository file discovered by [`RepoTree::scan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoFile {
    /// Repository-relative POSIX path (`/` separators).
    pub rel: String,
    /// File byte length from filesystem metadata.
    pub size_bytes: u64,
}

/// Cached raw source text, single-pass [`RustIr`], and lazily-memoized projections for one `.rs`
/// file in [`RepoTree`], guaranteeing every file is lexed and projected at most once across all
/// gates and renderers.
#[derive(Debug, Clone)]
pub struct ParsedRustFile {
    /// Original UTF-8 Rust source text.
    pub source: String,
    /// Single-pass balanced token stream, `#[cfg(test)]` byte spans, and syntax errors.
    pub ir: RustIr,
    prod_code: OnceLock<String>,
    prod_code_no_attrs: OnceLock<String>,
    prod_no_comments: OnceLock<String>,
    full_code: OnceLock<String>,
    test_only_code: OnceLock<String>,
    prod_text: OnceLock<String>,
    prod_loc: OnceLock<usize>,
    prod_code_lines: OnceLock<usize>,
    prod_type_defs: OnceLock<Vec<TypeDefSpan>>,
    extern_c_fns: OnceLock<Vec<ExternCFnSpan>>,
    top_level_inner_attrs: OnceLock<Vec<(usize, String)>>,
}

impl PartialEq for ParsedRustFile {
    fn eq(&self, other: &Self) -> bool {
        self.source == other.source && self.ir == other.ir
    }
}

impl Eq for ParsedRustFile {}

impl ParsedRustFile {
    /// Parses `source` once into a [`ParsedRustFile`] with empty lazy projection caches.
    pub fn from_source(source: String) -> Self {
        let ir = RustIr::parse(&source);
        Self {
            source,
            ir,
            prod_code: OnceLock::new(),
            prod_code_no_attrs: OnceLock::new(),
            prod_no_comments: OnceLock::new(),
            full_code: OnceLock::new(),
            test_only_code: OnceLock::new(),
            prod_text: OnceLock::new(),
            prod_loc: OnceLock::new(),
            prod_code_lines: OnceLock::new(),
            prod_type_defs: OnceLock::new(),
            extern_c_fns: OnceLock::new(),
            top_level_inner_attrs: OnceLock::new(),
        }
    }

    /// Returns production code with `#[cfg(test)]`, comments, and literals stripped (attrs kept).
    pub fn prod_code(&self) -> &str {
        self.prod_code
            .get_or_init(|| {
                self.ir
                    .render_code_preserve_lines(&self.source, false, false, true)
            })
            .as_str()
    }

    /// Returns production code with `#[cfg(test)]`, comments, literals, and attributes stripped.
    pub fn prod_code_no_attrs(&self) -> &str {
        self.prod_code_no_attrs
            .get_or_init(|| {
                self.ir
                    .render_code_preserve_lines(&self.source, false, false, false)
            })
            .as_str()
    }

    /// Returns production code with `#[cfg(test)]` and comments stripped (literals and attrs kept).
    pub fn prod_no_comments(&self) -> &str {
        self.prod_no_comments
            .get_or_init(|| {
                self.ir
                    .render_code_preserve_lines(&self.source, false, true, true)
            })
            .as_str()
    }

    /// Returns full code (preserving `#[cfg(test)]`) with comments and literals stripped.
    pub fn full_code(&self) -> &str {
        self.full_code
            .get_or_init(|| {
                self.ir
                    .render_code_preserve_lines(&self.source, true, false, true)
            })
            .as_str()
    }

    /// Returns only `#[cfg(test)]` code with comments and literals stripped.
    pub fn test_only_code(&self) -> &str {
        self.test_only_code
            .get_or_init(|| self.ir.render_test_only_code(&self.source))
            .as_str()
    }

    /// Returns raw source with exact `#[cfg(test)]` byte spans replaced by ASCII spaces.
    pub fn prod_text(&self) -> &str {
        self.prod_text
            .get_or_init(|| self.ir.blank_cfg_test_exact(&self.source))
            .as_str()
    }

    /// Returns the exact count of non-`#[cfg(test)]` lines in O(N) without re-lexing (`0` for
    /// `#![cfg(test)]` sibling test files via the single `RustIr::is_file_cfg_test` SSOT).
    pub fn prod_loc(&self) -> usize {
        *self.prod_loc.get_or_init(|| {
            if self.ir.is_file_cfg_test {
                return 0;
            }
            if self.ir.cfg_test_spans.is_empty() {
                return self.source.lines().count();
            }
            let blanked = self.prod_text();
            let mut offset = 0usize;
            let mut count = 0usize;
            for (orig, masked) in self.source.lines().zip(blanked.lines()) {
                let in_span = self
                    .ir
                    .cfg_test_spans
                    .iter()
                    .any(|&(s, e)| offset >= s && offset < e);
                let excluded = masked.trim().is_empty() && (!orig.trim().is_empty() || in_span);
                if !excluded {
                    count += 1;
                }
                offset += orig.len() + 1;
            }
            count
        })
    }

    /// Returns the exact count of non-empty pure executable production code lines (excluding
    /// comments, blank lines, `#[cfg(test)]` blocks, and `#![cfg(test)]` files).
    pub fn prod_code_lines(&self) -> usize {
        *self.prod_code_lines.get_or_init(|| {
            if self.ir.is_file_cfg_test {
                return 0;
            }
            self.prod_no_comments()
                .lines()
                .filter(|line| !line.trim().is_empty())
                .count()
        })
    }

    /// Returns cached production `struct`/`enum` definitions extracted from [`Self::ir`].
    pub fn prod_type_defs(&self) -> &[TypeDefSpan] {
        self.prod_type_defs
            .get_or_init(|| self.ir.extract_prod_type_defs(&self.source))
            .as_slice()
    }

    /// Returns cached `pub [unsafe] extern "C" fn` exports extracted from [`Self::ir`].
    pub fn extern_c_fns(&self) -> &[ExternCFnSpan] {
        self.extern_c_fns
            .get_or_init(|| self.ir.extract_pub_extern_c_fns(&self.source))
            .as_slice()
    }

    /// Returns cached crate-top inner `#![...]` attributes preceding the first item.
    pub fn top_level_inner_attrs(&self) -> &[(usize, String)] {
        self.top_level_inner_attrs
            .get_or_init(|| self.ir.top_level_inner_attrs(&self.source))
            .as_slice()
    }
}

/// Complete `.gitignore`-driven inventory of non-ignored repository files with a shared per-file
/// [`RustIr`] parse cache so each `.rs` file is lexed at most once across all gates.
#[derive(Debug, Clone)]
pub struct RepoTree {
    /// Sorted list of all non-ignored regular files.
    pub files: Vec<RepoFile>,
    /// Sum of `size_bytes` across all `files`.
    pub total_bytes: u64,
    /// `true` when obtained via `git ls-files`, `false` when using the offline `.gitignore` walk.
    pub used_git: bool,
    rust_ir_cache: RefCell<BTreeMap<String, Arc<ParsedRustFile>>>,
}

impl PartialEq for RepoTree {
    fn eq(&self, other: &Self) -> bool {
        self.files == other.files
            && self.total_bytes == other.total_bytes
            && self.used_git == other.used_git
    }
}

impl Eq for RepoTree {}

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

    fn from_rel_map(by_rel: BTreeMap<String, u64>, used_git: bool) -> Self {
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
            used_git,
            rust_ir_cache: RefCell::new(BTreeMap::new()),
        }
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
        Ok(Self::from_rel_map(by_rel, true))
    }

    /// Scans non-ignored repository files offline by explicitly skipping `.git/` and applying
    /// `.gitignore` rules without invoking `git`.
    pub fn scan_fallback(repo_root: &Path) -> Self {
        let rules = fs::read_to_string(repo_root.join(".gitignore"))
            .map(|text| parse_gitignore_rules(&text))
            .unwrap_or_default();
        let mut by_rel: BTreeMap<String, u64> = BTreeMap::new();
        walk_gitignore_fallback(repo_root, repo_root, &rules, &mut by_rel);
        Self::from_rel_map(by_rel, false)
    }

    /// Constructs a synthetic [`RepoTree`] from pre-built file descriptors (used by self-tests).
    #[cfg(test)]
    pub fn from_parts(files: Vec<RepoFile>, total_bytes: u64, used_git: bool) -> Self {
        Self {
            files,
            total_bytes,
            used_git,
            rust_ir_cache: RefCell::new(BTreeMap::new()),
        }
    }

    /// Reads and parses `rel` into a cached [`ParsedRustFile`] at most once per [`RepoTree`].
    pub fn parsed_rust(&self, repo_root: &Path, rel: &str) -> Result<Arc<ParsedRustFile>, String> {
        if let Some(cached) = self.rust_ir_cache.borrow().get(rel) {
            return Ok(Arc::clone(cached));
        }
        let source = fs::read_to_string(repo_root.join(rel))
            .map_err(|e| format!("failed to read `{rel}`: {e}"))?;
        let parsed = Arc::new(ParsedRustFile::from_source(source));
        self.rust_ir_cache
            .borrow_mut()
            .insert(rel.to_string(), Arc::clone(&parsed));
        Ok(parsed)
    }

    /// Iterates POSIX paths of all `.rs` files in this tree residing under `dir_prefix`
    /// (with or without a trailing `/`), avoiding redundant filesystem `read_dir` walks.
    pub fn rs_files_under<'a>(&'a self, dir_prefix: &str) -> Vec<&'a str> {
        let prefix = dir_prefix.trim_end_matches('/');
        self.files
            .iter()
            .filter_map(|f| {
                let rel = f.rel.as_str();
                if !rel.ends_with(".rs") {
                    return None;
                }
                if prefix.is_empty()
                    || (rel.starts_with(prefix) && rel.as_bytes().get(prefix.len()) == Some(&b'/'))
                {
                    Some(rel)
                } else {
                    None
                }
            })
            .collect()
    }

    /// Returns the number of `.rs` files currently cached in this [`RepoTree`].
    #[cfg(test)]
    pub fn cached_rs_count(&self) -> usize {
        self.rust_ir_cache.borrow().len()
    }

    /// Returns a deterministic set of all POSIX relative file paths in the scanned tree.
    pub fn rel_set(&self) -> BTreeSet<&str> {
        self.files.iter().map(|f| f.rel.as_str()).collect()
    }
}
