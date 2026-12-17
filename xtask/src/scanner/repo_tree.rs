// name: xtask/src/scanner/repo_tree.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `.gitignore`-driven repository tree inventory ([`RepoTree`]) and path walking utilities.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use super::rust_ir::RustIr;

/// Formats `path` relative to `base` using forward slashes.
pub fn rel_posix(base: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(base).unwrap_or(path);
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

/// Returns `true` when `path` resides inside a `tests/` directory relative to `repo_root`.
pub fn is_test_path(repo_root: &Path, path: &Path) -> bool {
    let rel = path.strip_prefix(repo_root).unwrap_or(path);
    rel.components()
        .any(|c| c.as_os_str().to_str() == Some("tests"))
}

/// Recursively collects all `.rs` files under `dir`, sorted by POSIX path.
pub fn walk_rs_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    walk_ext_recursive(dir, "rs", &mut out);
    out.sort_by_key(|a| rel_posix(dir, a));
    out
}

fn walk_ext_recursive(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk_ext_recursive(&path, ext, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some(ext) {
            out.push(path);
        }
    }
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

/// Cached raw source text and single-pass [`RustIr`] for one `.rs` file in [`RepoTree`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedRustFile {
    /// Original UTF-8 Rust source text.
    pub source: String,
    /// Single-pass balanced token stream, `#[cfg(test)]` byte spans, and syntax errors.
    pub ir: RustIr,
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
        let mut total_bytes = 0u64;
        let files: Vec<RepoFile> = by_rel
            .into_iter()
            .map(|(rel, size_bytes)| {
                total_bytes = total_bytes.saturating_add(size_bytes);
                RepoFile { rel, size_bytes }
            })
            .collect();
        Ok(Self {
            files,
            total_bytes,
            used_git: true,
            rust_ir_cache: RefCell::new(BTreeMap::new()),
        })
    }

    /// Scans non-ignored repository files offline by explicitly skipping `.git/` and applying
    /// `.gitignore` rules without invoking `git`.
    pub fn scan_fallback(repo_root: &Path) -> Self {
        let rules = fs::read_to_string(repo_root.join(".gitignore"))
            .map(|text| parse_gitignore_rules(&text))
            .unwrap_or_default();
        let mut by_rel: BTreeMap<String, u64> = BTreeMap::new();
        walk_gitignore_fallback(repo_root, repo_root, &rules, &mut by_rel);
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
            used_git: false,
            rust_ir_cache: RefCell::new(BTreeMap::new()),
        }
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
    pub fn get_or_parse_rs(
        &self,
        repo_root: &Path,
        rel: &str,
    ) -> Result<Arc<ParsedRustFile>, String> {
        if let Some(cached) = self.rust_ir_cache.borrow().get(rel) {
            return Ok(Arc::clone(cached));
        }
        let source = fs::read_to_string(repo_root.join(rel))
            .map_err(|e| format!("failed to read `{rel}`: {e}"))?;
        let ir = RustIr::parse(&source);
        let parsed = Arc::new(ParsedRustFile { source, ir });
        self.rust_ir_cache
            .borrow_mut()
            .insert(rel.to_string(), Arc::clone(&parsed));
        Ok(parsed)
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
