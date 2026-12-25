// name: xtask/src/render/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure write-only Markdown, Mermaid, and ABI contract IR rendering sinks
//! (`ARCHITECTURE_MAP.md`, `VERIFICATION_MAP.md`, `EXCISION_MAP.md`, `BOUNDARY_CELL_MAP.md`,
//! `ALLOWLIST_MAP.md`, `design_rationale.md` sentinel, and `ffi/abi_manifest.json`).
//!
//! Depends strictly on `crate::envelope` and `crate::scanner` (never on `crate::gates`, enforcing
//! an acyclic unidirectional dataflow with zero backflow from rendered diagrams).

pub mod abi_manifest;
pub mod allowlist_map;
pub mod architecture_map;
pub mod benchmarks;
pub mod boundary_cell_map;
pub mod excision_map;
pub mod verification_map;

pub use self::abi_manifest::{check_abi_manifest_freshness, render_abi_manifest_json};
pub use self::allowlist_map::{
    check_allowlist_map_freshness, check_design_rationale_sentinel_freshness,
    render_allowlist_map_md, sync_design_rationale_sentinel,
};
#[cfg(test)]
pub use self::architecture_map::check_architecture_map_freshness;
pub use self::architecture_map::{
    check_architecture_map_freshness_with_tree, format_hotspots, render_architecture_map_md,
    render_mermaid_workspace,
};
pub use self::benchmarks::{BenchmarkRenderStatus, check_benchmarks_file, render_benchmarks_file};
pub use self::boundary_cell_map::{check_boundary_cell_map_freshness, render_boundary_cell_map_md};
pub use self::excision_map::{check_excision_map_freshness, render_excision_map_md};
pub use self::verification_map::{check_verification_map_freshness, render_verification_map_md};

use std::fs;
use std::path::Path;

use crate::scanner::RepoTree;

/// Runs read-only freshness verification across all 5 generated maps, `ffi/abi_manifest.json`,
/// and the `docs/guides/design_rationale.md` auto-allowlist sentinel block.
pub fn check_all_generated_artifacts_freshness(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = check_architecture_map_freshness_with_tree(repo_root, tree);
    violations.extend(check_verification_map_freshness(repo_root));
    violations.extend(check_excision_map_freshness(repo_root));
    violations.extend(check_boundary_cell_map_freshness(repo_root));
    violations.extend(check_allowlist_map_freshness(repo_root));
    violations.extend(check_abi_manifest_freshness(repo_root));
    violations.extend(check_design_rationale_sentinel_freshness(repo_root));
    violations
}

/// Verifies that a rendered LF-only generated file at `rel_path` exists and matches `expected`
/// verbatim, failing closed on missing file, read error, CR bytes, or stale contents.
pub(crate) fn check_rendered_file_freshness(
    repo_root: &Path,
    rel_path: &str,
    gate_label: &str,
    regen_flag: &str,
    render_expected: impl FnOnce() -> String,
) -> Vec<String> {
    let map_path = repo_root.join(rel_path);
    if !map_path.is_file() {
        return vec![format!(
            "{gate_label}: missing {rel_path}; generate with \
             `cargo xtask {regen_flag} --output {rel_path}`"
        )];
    }
    let expected = render_expected();
    let Ok(actual) = fs::read_to_string(&map_path) else {
        return vec![format!("{gate_label}: failed to read {rel_path}")];
    };
    if actual.contains('\r') {
        return vec![format!(
            "{gate_label}: {rel_path} contains CR (`\\r`); regenerate with \
             `cargo xtask {regen_flag} --output {rel_path}`"
        )];
    }
    if actual != expected {
        return vec![format!(
            "{gate_label}: {rel_path} is stale; regenerate with \
             `cargo xtask {regen_flag} --output {rel_path}`"
        )];
    }
    Vec::new()
}

/// Pure write-only sentinel splicer replacing strictly the text between `begin_marker` and
/// `end_marker`, leaving every byte outside the sentinel pair untouched.
pub(crate) fn splice_sentinel_block(
    target_md: &str,
    begin_marker: &str,
    end_marker: &str,
    rendered_body: &str,
) -> Result<String, String> {
    let begin_hits: Vec<usize> = target_md
        .match_indices(begin_marker)
        .map(|(i, _)| i)
        .collect();
    let end_hits: Vec<usize> = target_md
        .match_indices(end_marker)
        .map(|(i, _)| i)
        .collect();
    if begin_hits.len() != 1 {
        return Err(format!(
            "expected exactly 1 `{begin_marker}` sentinel, found {}",
            begin_hits.len()
        ));
    }
    if end_hits.len() != 1 {
        return Err(format!(
            "expected exactly 1 `{end_marker}` sentinel, found {}",
            end_hits.len()
        ));
    }
    let after_begin = begin_hits[0] + begin_marker.len();
    let end_idx = end_hits[0];
    if end_idx < after_begin {
        return Err(format!(
            "sentinel `{end_marker}` appears before `{begin_marker}`"
        ));
    }
    let body_trimmed = rendered_body.trim_end_matches('\n');
    let mut out =
        String::with_capacity(after_begin + body_trimmed.len() + (target_md.len() - end_idx) + 4);
    out.push_str(&target_md[..after_begin]);
    out.push('\n');
    out.push_str(body_trimmed);
    out.push('\n');
    out.push_str(&target_md[end_idx..]);
    Ok(out)
}
