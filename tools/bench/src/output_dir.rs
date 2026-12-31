// name: tools/bench/src/output_dir.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Three-tier benchmark output directory resolver (`--output-dir > LMNK_DATA_DIR/bench >
//! .scratch/bench`) with non-overwrite, symlink, traversal, and tracked-repository write guards.

use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};

use liminika_kit::ValueOrigin;

use crate::provenance::{extract_safe_basename, has_disallowed_control_or_bidi};

/// Resolved benchmark output run directory and its 3-tier provenance label.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedOutputDir {
    /// Final validated run directory (`<root>/{mode}/{run_id}`).
    pub path: PathBuf,
    /// Provenance origin (`"cli"`, `"env_data_dir"`, or `"repo_scratch_default"`).
    pub origin: &'static str,
}

fn strip_windows_verbatim(p: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(s) = p.to_str()
            && let Some(stripped) = s.strip_prefix(r"\\?\")
        {
            return PathBuf::from(stripped);
        }
    }
    p
}

fn normalize_lexically(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !matches!(
                    out.components().next_back(),
                    Some(Component::RootDir | Component::Prefix(_))
                ) {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn resolve_non_strict(path: &Path) -> PathBuf {
    let lex = normalize_lexically(path);
    let mut cur = lex.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if let Ok(canon) = fs::canonicalize(cur) {
            let mut base = strip_windows_verbatim(canon);
            for seg in tail.into_iter().rev() {
                base.push(seg);
            }
            return normalize_lexically(&base);
        }
        if let Some(name) = cur.file_name() {
            tail.push(name.to_os_string());
        }
        match cur.parent() {
            Some(parent) if parent != cur => cur = parent,
            _ => return lex,
        }
    }
}

fn is_bare_fs_root(path: &Path) -> bool {
    path.parent().is_none() || path.parent() == Some(path)
}

fn validate_output_target_safe(candidate_root: &Path, repo_root: &Path) -> Result<PathBuf, String> {
    let resolved_repo = resolve_non_strict(repo_root);
    let resolved_cand = resolve_non_strict(candidate_root);
    if is_bare_fs_root(&resolved_cand) {
        return Err("output directory cannot be a bare filesystem root".to_string());
    }
    if let Ok(rel) = resolved_cand.strip_prefix(&resolved_repo) {
        let parts: Vec<&str> = rel
            .components()
            .filter_map(|c| match c {
                Component::Normal(s) => s.to_str(),
                _ => None,
            })
            .collect();
        if parts.len() < 2 || parts[0] != ".scratch" {
            return Err(
                "output directory inside repository is restricted strictly to .scratch/<subdir>"
                    .to_string(),
            );
        }
    }
    Ok(resolved_cand)
}

/// Resolves the benchmark output directory via strict 3-tier precedence with overwrite, symlink,
/// traversal, and tracked-repository write protection:
/// 1. `--output-dir <path>` -> `<output_dir>/{mode}/{run_id}` (`"cli"`)
/// 2. Explicit `data_dir` (`origin != ValueOrigin::OsDefault`) -> `<data_dir>/bench/{mode}/{run_id}`
///    (`"env_data_dir"`)
/// 3. Default -> `<repo_root>/.scratch/bench/{mode}/{run_id}` (`"repo_scratch_default"`)
///
/// # Errors
/// Fails closed on invalid mode/run_id, control/BiDi chars, tracked repository paths, symlinks,
/// root escape, non-directory collision, or existing non-empty run directory without `resume`.
pub fn resolve_output_dir(
    cli_output_dir: Option<&str>,
    data_dir: Option<(&str, ValueOrigin)>,
    repo_root: &Path,
    mode: &str,
    run_id: &str,
    resume: bool,
    cwd: Option<&Path>,
) -> Result<ResolvedOutputDir, String> {
    if !matches!(mode, "dev" | "eval" | "diag") {
        return Err(format!("unsupported benchmark mode: {mode}"));
    }
    if extract_safe_basename(run_id).as_deref() != Some(run_id)
        || run_id.contains('/')
        || run_id.contains('\\')
    {
        return Err("run_id must be a single safe filename segment without separators".to_string());
    }

    let base_cwd = match cwd {
        Some(p) => p.to_path_buf(),
        None => env::current_dir().map_err(|e| format!("failed to query cwd: {e}"))?,
    };

    let (safe_root, origin) = if let Some(cli_raw) = cli_output_dir {
        if cli_raw.trim().is_empty() {
            return Err("--output-dir must not be empty".to_string());
        }
        if has_disallowed_control_or_bidi(cli_raw) {
            return Err("--output-dir contains disallowed control or BiDi characters".to_string());
        }
        let raw_cand = Path::new(cli_raw);
        let cand_root = if raw_cand.is_absolute() {
            raw_cand.to_path_buf()
        } else {
            base_cwd.join(raw_cand)
        };
        (validate_output_target_safe(&cand_root, repo_root)?, "cli")
    } else if let Some((raw_data, orig)) = data_dir
        && orig != ValueOrigin::OsDefault
        && !raw_data.trim().is_empty()
    {
        if has_disallowed_control_or_bidi(raw_data) {
            return Err(
                "resolved data_dir contains disallowed control or BiDi characters".to_string(),
            );
        }
        let raw_path = Path::new(raw_data);
        let base_data = if raw_path.is_absolute() {
            raw_path.to_path_buf()
        } else {
            base_cwd.join(raw_path)
        };
        let cand = base_data.join("bench");
        (
            validate_output_target_safe(&cand, repo_root)?,
            "env_data_dir",
        )
    } else {
        let cand = repo_root.join(".scratch").join("bench");
        (
            validate_output_target_safe(&cand, repo_root)?,
            "repo_scratch_default",
        )
    };

    let mode_dir = safe_root.join(mode);
    if let Ok(meta) = fs::symlink_metadata(&mode_dir)
        && meta.file_type().is_symlink()
    {
        return Err(format!(
            "refusing to write through symlink mode directory: {mode}"
        ));
    }
    let raw_out = mode_dir.join(run_id);
    if let Ok(meta) = fs::symlink_metadata(&raw_out)
        && meta.file_type().is_symlink()
    {
        return Err(format!(
            "refusing to write through symlink run path: {run_id}"
        ));
    }
    let out_dir = resolve_non_strict(&raw_out);
    let resolved_root = resolve_non_strict(&safe_root);
    if out_dir.strip_prefix(&resolved_root).is_err() {
        return Err("resolved output run directory escaped output root".to_string());
    }
    validate_output_target_safe(&out_dir, repo_root)?;

    if let Ok(meta) = fs::metadata(&out_dir) {
        if !meta.is_dir() {
            return Err(format!(
                "output run path already exists as non-directory: {run_id}"
            ));
        }
        if !resume {
            let mut entries = fs::read_dir(&out_dir)
                .map_err(|e| format!("failed to inspect existing run directory: {e}"))?;
            if entries.next().is_some() {
                return Err(format!(
                    "refusing to overwrite existing non-empty run directory without --resume: \
                     {run_id}"
                ));
            }
        }
    }

    Ok(ResolvedOutputDir {
        path: out_dir,
        origin,
    })
}
