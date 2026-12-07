// name: xtask/src/gates/mermaid.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Production LOC hotspot reporting, live Mermaid workspace DAG rendering, and
//! `docs/architecture/ARCHITECTURE_MAP.md` generation and freshness checks.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::scanner::{
    extract_non_test_code, is_test_path, rel_posix, strip_cfg_test_tail, walk_rs_files,
};

use super::dag::parse_manifest_deps;
use super::{
    ACTIVE_CRATES, ARCHITECTURE_MAP_REL_PATH, FFI_BOUNDARY_CRATES, PURE_NO_STD_CRATES, SPEC_CRATES,
    ZERO_EXTERNAL_DEP_PACKAGES, ZERO_FS_CRATES,
};

/// Formats production LOC hotspot table across active workspace crates.
pub fn format_hotspots(repo_root: &Path) -> String {
    let mut rows: Vec<(usize, String)> = Vec::new();
    for &crate_dir in ACTIVE_CRATES {
        let src_dir = repo_root.join(crate_dir).join("src");
        if !src_dir.is_dir() {
            continue;
        }
        for rs_file in walk_rs_files(&src_dir) {
            if is_test_path(repo_root, &rs_file) {
                continue;
            }
            let rel = rel_posix(repo_root, &rs_file);
            let raw = fs::read_to_string(&rs_file).expect("read rs file for hotspots");
            let lines: Vec<&str> = raw.lines().collect();
            let prod_loc = strip_cfg_test_tail(&lines).len();
            rows.push((prod_loc, rel));
        }
    }
    rows.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut out = String::from("Active workspace production LOC report:\n");
    let mut total = 0usize;
    for (loc, rel) in &rows {
        total += *loc;
        out.push_str(&format!("  {loc:5}  {rel}\n"));
    }
    out.push_str(&format!("  {total:5}  TOTAL\n"));
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkspaceTier {
    CoreRuntime,
    Adapter,
    Tooling,
}

impl WorkspaceTier {
    const fn label(self) -> &'static str {
        match self {
            Self::CoreRuntime => "Core Runtime (`crates/`)",
            Self::Adapter => "Official Adapter (`adapters/`)",
            Self::Tooling => "Tooling",
        }
    }
}

struct CrateSummary {
    tier: WorkspaceTier,
    dir: &'static str,
    node_id: &'static str,
    level: &'static str,
    pkg_name: String,
    prod_loc: usize,
    internal_deps: Vec<String>,
    external_dep_count: usize,
    is_no_std: bool,
    forbids_unsafe: bool,
    zero_float: bool,
    zero_fs: bool,
}

fn collect_crate_summaries(repo_root: &Path) -> Vec<CrateSummary> {
    let specs: &[(WorkspaceTier, &str, &str, &str)] = &[
        (WorkspaceTier::CoreRuntime, "crates/liminal", "Lv0", "Lv.0"),
        (WorkspaceTier::CoreRuntime, "crates/kernel", "Lv1", "Lv.1"),
        (WorkspaceTier::CoreRuntime, "crates/core", "Lv2", "Lv.2"),
        (
            WorkspaceTier::CoreRuntime,
            "crates/spec",
            "Spec",
            "Lv.3 Spec",
        ),
        (
            WorkspaceTier::CoreRuntime,
            "crates/host",
            "Host",
            "Lv.3 Host",
        ),
        (
            WorkspaceTier::CoreRuntime,
            "crates/store",
            "Store",
            "Lv.3 Store",
        ),
        (WorkspaceTier::CoreRuntime, "crates/cli", "Cli", "Lv.3 CLI"),
        (WorkspaceTier::CoreRuntime, "crates/ffi", "Ffi", "Lv.3 FFI"),
        (
            WorkspaceTier::Adapter,
            "adapters/llm",
            "AdapterLlm",
            "Adapter LLM",
        ),
        (WorkspaceTier::Tooling, "xtask", "Xtask", "Tooling"),
    ];
    let local_pkg_names: BTreeSet<&str> = ZERO_EXTERNAL_DEP_PACKAGES
        .iter()
        .copied()
        .chain(["liminika-store", "liminika-cli", "liminika-llm"])
        .collect();

    let mut out = Vec::with_capacity(specs.len());
    for &(tier, dir, node_id, level) in specs {
        let manifest_path = repo_root.join(dir).join("Cargo.toml");
        let manifest = fs::read_to_string(&manifest_path).unwrap_or_default();
        let pkg_name = manifest
            .lines()
            .find_map(|l| {
                let t = l.trim();
                t.strip_prefix("name = \"")
                    .and_then(|r| r.strip_suffix('"'))
                    .map(str::to_string)
            })
            .unwrap_or_else(|| dir.to_string());

        let mut internal_deps = Vec::new();
        let mut external_dep_count = 0usize;
        for (_, dep, _) in parse_manifest_deps(&manifest) {
            if local_pkg_names.contains(dep.as_str()) {
                internal_deps.push(dep);
            } else {
                external_dep_count += 1;
            }
        }
        internal_deps.sort();

        let src_dir = repo_root.join(dir).join("src");
        let mut prod_loc = 0usize;
        if src_dir.is_dir() {
            for rs_file in walk_rs_files(&src_dir) {
                if is_test_path(repo_root, &rs_file) {
                    continue;
                }
                let raw = fs::read_to_string(&rs_file).unwrap_or_default();
                let lines: Vec<&str> = raw.lines().collect();
                prod_loc += strip_cfg_test_tail(&lines).len();
            }
        }

        let entry_path = if src_dir.join("lib.rs").is_file() {
            src_dir.join("lib.rs")
        } else {
            src_dir.join("main.rs")
        };
        let entry_raw = fs::read_to_string(&entry_path).unwrap_or_default();
        let entry_compact: String = extract_non_test_code(&entry_raw)
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect();
        let is_no_std = entry_compact.contains("#![no_std]");
        let forbids_unsafe = entry_compact.contains("#![forbid(unsafe_code)]");
        let zero_float = PURE_NO_STD_CRATES.contains(&dir)
            || SPEC_CRATES.contains(&dir)
            || FFI_BOUNDARY_CRATES.contains(&dir);
        let zero_fs = PURE_NO_STD_CRATES.contains(&dir) || ZERO_FS_CRATES.contains(&dir);

        out.push(CrateSummary {
            tier,
            dir,
            node_id,
            level,
            pkg_name,
            prod_loc,
            internal_deps,
            external_dep_count,
            is_no_std,
            forbids_unsafe,
            zero_float,
            zero_fs,
        });
    }
    out
}

fn format_mermaid_node(s: &CrateSummary) -> String {
    let mut badges = Vec::new();
    if s.is_no_std {
        badges.push("#![no_std]");
    } else {
        badges.push("std");
    }
    if s.forbids_unsafe {
        badges.push("0 unsafe");
    } else if FFI_BOUNDARY_CRATES.contains(&s.dir) {
        badges.push("audited FFI unsafe");
    }
    if s.zero_float {
        badges.push("0 float");
    }
    if s.zero_fs && !s.is_no_std {
        badges.push("0 fs/WASM");
    }
    let ext_label = if s.external_dep_count == 0 {
        "0 ext deps".to_string()
    } else {
        format!("{} audited ext deps", s.external_dep_count)
    };
    format!(
        "{}[\"{} {}<br/>({}, {}, {} prod LOC)\"]",
        s.node_id,
        s.level,
        s.pkg_name,
        badges.join(", "),
        ext_label,
        s.prod_loc
    )
}

/// Dynamically renders a 2-tier Mermaid `flowchart TD` separating Core Runtime (`crates/`) from
/// Official Adapters (`adapters/`) directly from live workspace manifests and production LOC.
pub fn render_mermaid_workspace(repo_root: &Path) -> String {
    let summaries = collect_crate_summaries(repo_root);
    let id_by_pkg: BTreeMap<&str, &str> = summaries
        .iter()
        .map(|s| (s.pkg_name.as_str(), s.node_id))
        .collect();

    let mut out = String::from("flowchart TD\n");
    out.push_str("  subgraph CoreRuntime[\"crates/ (Core Runtime — 100% Domain-Agnostic)\"]\n");
    for s in summaries
        .iter()
        .filter(|s| s.tier == WorkspaceTier::CoreRuntime)
    {
        out.push_str(&format!("    {}\n", format_mermaid_node(s)));
    }
    out.push_str("  end\n");
    out.push_str("  subgraph Adapters[\"adapters/ (Official Minimal Adapters)\"]\n");
    for s in summaries
        .iter()
        .filter(|s| s.tier == WorkspaceTier::Adapter)
    {
        out.push_str(&format!("    {}\n", format_mermaid_node(s)));
    }
    out.push_str("  end\n");
    for s in summaries
        .iter()
        .filter(|s| s.tier == WorkspaceTier::Tooling)
    {
        out.push_str(&format!("  {}\n", format_mermaid_node(s)));
    }
    for s in &summaries {
        for dep in &s.internal_deps {
            if let Some(&target_id) = id_by_pkg.get(dep.as_str()) {
                out.push_str(&format!("  {} --> {}\n", s.node_id, target_id));
            }
        }
    }
    out
}

/// Renders the auto-generated `docs/architecture/ARCHITECTURE_MAP.md` Markdown report directly
/// from live workspace manifests, source files, and `Cargo.lock`.
pub fn render_architecture_map_md(repo_root: &Path) -> String {
    let summaries = collect_crate_summaries(repo_root);
    let mermaid = render_mermaid_workspace(repo_root);
    let total_loc: usize = summaries.iter().map(|s| s.prod_loc).sum();

    let mut out = String::from(
        "# LiminiKa `v0.8.0` Workspace Architecture Map\n\n\
         > Auto-generated by `cargo xtask --mermaid-workspace --output docs/architecture/ARCHITECTURE_MAP.md`.\n\
         > Verified automatically for staleness by `cargo xtask --check`.\n\n\
         ## Crate Dependency DAG\n\n\
         ```mermaid\n",
    );
    out.push_str(&mermaid);
    out.push_str(
        "```\n\n\
         ## Active Crate Inventory\n\n\
         | Tier | Layer | Crate | Path | Prod LOC | Direct Ext Deps | Purity Badges |\n\
         | :--- | :--- | :--- | :--- | ---: | ---: | :--- |\n",
    );
    for s in &summaries {
        let mut badges = Vec::new();
        badges.push(if s.is_no_std { "`#![no_std]`" } else { "`std`" });
        if s.forbids_unsafe {
            badges.push("`0 unsafe`");
        } else if FFI_BOUNDARY_CRATES.contains(&s.dir) {
            badges.push("`audited FFI unsafe`");
        }
        if s.zero_float {
            badges.push("`0 float`");
        }
        if s.zero_fs {
            badges.push("`0 std::fs`");
            badges.push("`WASM`");
        }
        out.push_str(&format!(
            "| {} | {} | `{}` | `{}` | {} | {} | {} |\n",
            s.tier.label(),
            s.level,
            s.pkg_name,
            s.dir,
            s.prod_loc,
            s.external_dep_count,
            badges.join(", ")
        ));
    }
    out.push_str(&format!(
        "| **Total** | — | **{} crates** | — | **{}** | — | Unidirectional 2-tier DAG verified |\n",
        summaries.len(),
        total_loc
    ));
    out
}

/// Verifies that `docs/architecture/ARCHITECTURE_MAP.md` exists and matches live workspace state
/// exactly, failing closed if missing or stale.
pub fn check_architecture_map_freshness(repo_root: &Path) -> Vec<String> {
    let map_path = repo_root.join(ARCHITECTURE_MAP_REL_PATH);
    if !map_path.is_file() {
        return vec![format!(
            "Architecture map gate: missing {ARCHITECTURE_MAP_REL_PATH}; generate with \
             `cargo xtask --mermaid-workspace --output {ARCHITECTURE_MAP_REL_PATH}`"
        )];
    }
    let expected = render_architecture_map_md(repo_root);
    let Ok(actual) = fs::read_to_string(&map_path) else {
        return vec![format!(
            "Architecture map gate: failed to read {ARCHITECTURE_MAP_REL_PATH}"
        )];
    };
    if actual.contains('\r') {
        return vec![format!(
            "Architecture map gate: {ARCHITECTURE_MAP_REL_PATH} contains CR (`\\r`); regenerate with \
             `cargo xtask --mermaid-workspace --output {ARCHITECTURE_MAP_REL_PATH}`"
        )];
    }
    if actual != expected {
        return vec![format!(
            "Architecture map gate: {ARCHITECTURE_MAP_REL_PATH} is stale; regenerate with \
             `cargo xtask --mermaid-workspace --output {ARCHITECTURE_MAP_REL_PATH}`"
        )];
    }
    Vec::new()
}
