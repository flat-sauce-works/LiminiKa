// name: xtask/src/render/architecture_map.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Production LOC hotspot reporting, live Mermaid workspace DAG rendering, and
//! `docs/maps/ARCHITECTURE_MAP.md` generation and freshness checks.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::Command;

use crate::envelope::{
    ADVISORY_FILE_PROD_CODE_LINES, ARCHITECTURE_MAP_REL_PATH, AbstractionFamily,
    BINARY_OR_NON_LF_EXTS, BoundaryRole, CircularLayer, EnvelopeProfile, FFI_C_CPP_CODE_EXTS,
    FFI_C_HEADER_EXTS, MAX_INTEGRATION_TEST_LINES_PCT, MAX_POLYGLOT_FILE_LINES,
    MAX_POLYGLOT_PROD_FILES_PER_UNIT, MAX_POLYGLOT_PROD_TOTAL_LINES_PER_UNIT,
    MAX_XTASK_PROD_LOC_PCT, MIN_INTEGRATION_TEST_LINES_FLOOR, MIN_XTASK_PROD_LOC_FLOOR,
    POLYGLOT_CODE_EXTS, POLYGLOT_FOLD_AXES, UnsafePolicy, WIRE_SSOT_REL_PATH, WORKSPACE_CRATES,
    WorkspaceTier, classify_circular_path, effective_integration_test_lines_cap,
    effective_xtask_prod_loc_cap, ratio_basis_points,
};
use crate::scanner::{
    RepoTree, parse_manifest_deps_classified, read_abi_version_hex, read_workspace_version,
    scan_polyglot_terminals, scan_public_env_var_surface,
};

fn collect_recent_git_churn(
    repo_root: &Path,
    commit_window: usize,
) -> Option<BTreeMap<String, usize>> {
    if !repo_root.join(".git").exists() {
        return None;
    }
    let limit = format!("-n{commit_window}");
    let output = Command::new("git")
        .args(["log", &limit, "--name-only", "--pretty=format:"])
        .current_dir(repo_root)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            let norm = trimmed.replace('\\', "/");
            *counts.entry(norm).or_insert(0) += 1;
        }
    }
    Some(counts)
}

fn format_ratio_pct(actual: usize, denom: usize) -> String {
    match ratio_basis_points(actual, denom) {
        Some(bp) => format!("{}.{:02}%", bp / 100, bp % 100),
        None => "N/A".to_string(),
    }
}

/// Formats production LOC hotspot table across active workspace crates, floored ratio budget
/// diagnostics, soft pure-code folding advisories (`> ADVISORY_FILE_PROD_CODE_LINES`), and
/// optional Git churn x LOC instability diagnostics (last 50 commits) when `.git` is available.
pub fn format_hotspots(repo_root: &Path, tree: &RepoTree) -> String {
    let mut rows: Vec<(usize, usize, String)> = Vec::new();
    let mut system_prod_loc = 0usize;
    let mut xtask_prod_loc = 0usize;

    for spec in WORKSPACE_CRATES {
        let src_prefix = format!("{}/src", spec.dir);
        for rel in tree.rs_files_under(&src_prefix) {
            if rel.contains("/tests/") {
                continue;
            }
            if let Ok(parsed) = tree.parsed_rust(repo_root, rel) {
                let loc = parsed.prod_loc();
                let code_lines = parsed.prod_code_lines();
                if spec.envelope_profile == EnvelopeProfile::VerificationEnvelope {
                    xtask_prod_loc += loc;
                } else if spec.boundary_role != BoundaryRole::Envelope {
                    system_prod_loc += loc;
                }
                rows.push((loc, code_lines, rel.to_string()));
            }
        }
    }
    rows.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
    let mut out = String::from("Active workspace production LOC report:\n");
    let mut total = 0usize;
    for (loc, _, rel) in &rows {
        total += *loc;
        out.push_str(&format!("  {loc:5}  {rel}\n"));
    }
    out.push_str(&format!("  {total:5}  TOTAL\n"));

    let system_crate_count = WORKSPACE_CRATES
        .iter()
        .filter(|s| s.boundary_role != BoundaryRole::Envelope)
        .count();
    let xtask_cap = effective_xtask_prod_loc_cap(system_prod_loc).unwrap_or(0);
    let xtask_pct = format_ratio_pct(xtask_prod_loc, system_prod_loc);
    out.push_str(&format!(
        "\nFloored Ratio LOC Budgets (denominator = root System {system_crate_count}-crate \
         prod LOC {system_prod_loc}):\n\
         \x20 xtask/src/: {xtask_prod_loc} / {xtask_cap} prod LOC ({xtask_pct}; \
         max(floor {MIN_XTASK_PROD_LOC_FLOOR}, {MAX_XTASK_PROD_LOC_PCT}%))\n"
    ));

    let mut test_rows: Vec<(usize, String)> = Vec::new();
    for spec in WORKSPACE_CRATES {
        let tests_prefix = format!("{}/tests", spec.dir);
        for rel in tree.rs_files_under(&tests_prefix) {
            if let Ok(parsed) = tree.parsed_rust(repo_root, rel) {
                test_rows.push((parsed.source.lines().count(), rel.to_string()));
            }
        }
    }
    test_rows.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let test_total: usize = test_rows.iter().map(|(loc, _)| *loc).sum();
    let test_cap = effective_integration_test_lines_cap(system_prod_loc).unwrap_or(0);
    let test_pct = format_ratio_pct(test_total, system_prod_loc);
    out.push_str(&format!(
        "  */tests/*.rs: {test_total} / {test_cap} lines ({test_pct}; \
         advisory reference max(floor {MIN_INTEGRATION_TEST_LINES_FLOOR}, \
         {MAX_INTEGRATION_TEST_LINES_PCT}%), never fails --check)\n"
    ));
    if let Some(advisory) =
        crate::gates::format_integration_test_line_advisory(test_total, system_prod_loc)
    {
        out.push_str(&format!("  Note: {advisory}\n"));
    }

    let mut folding_advisories: Vec<(usize, usize, &str)> = rows
        .iter()
        .filter_map(|(loc, code_lines, rel)| {
            (*code_lines > ADVISORY_FILE_PROD_CODE_LINES).then_some((
                *code_lines,
                *loc,
                rel.as_str(),
            ))
        })
        .collect();
    folding_advisories.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.2.cmp(b.2)));
    out.push_str(&format!(
        "\nFolding Advisory (on-touch fold candidates; pure prod_code > \
         {ADVISORY_FILE_PROD_CODE_LINES} lines, advisory only; {} file(s)):\n",
        folding_advisories.len()
    ));
    if folding_advisories.is_empty() {
        out.push_str("  (none)\n");
    } else {
        for (code_lines, loc, rel) in &folding_advisories {
            out.push_str(&format!(
                "  prod_code={code_lines:5}  prod_loc={loc:5}  {rel}\n"
            ));
        }
    }

    out.push_str(&format!(
        "\nActive workspace integration tests ({} files, {} total lines; top 5):\n",
        test_rows.len(),
        test_total
    ));
    for (loc, rel) in test_rows.iter().take(5) {
        out.push_str(&format!("  {loc:5}  {rel}\n"));
    }

    if let Some(churn_map) = collect_recent_git_churn(repo_root, 50) {
        let mut churn_rows: Vec<(usize, usize, usize, &str)> = rows
            .iter()
            .filter_map(|(loc, _, rel)| {
                let commits = churn_map.get(rel).copied().unwrap_or(0);
                (commits > 0).then_some((commits.saturating_mul(*loc), commits, *loc, rel.as_str()))
            })
            .collect();
        churn_rows.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.3.cmp(b.3)));
        if !churn_rows.is_empty() {
            out.push_str("\nTop Git Churn x Prod LOC hotspots (last 50 commits):\n");
            for (score, commits, loc, rel) in churn_rows.iter().take(15) {
                out.push_str(&format!(
                    "  score={score:6}  commits={commits:2}  loc={loc:5}  {rel}\n"
                ));
            }
        }
    }
    out
}

struct CrateSummary {
    tier: WorkspaceTier,
    boundary_role: BoundaryRole,
    crate_rank: Option<u8>,
    abstraction_family: Option<AbstractionFamily>,
    node_id: &'static str,
    level: &'static str,
    dir: &'static str,
    pkg_name: String,
    prod_loc: usize,
    internal_deps: Vec<String>,
    dev_only_internal_deps: Vec<String>,
    external_dep_count: usize,
    is_no_std: bool,
    forbids_unsafe: bool,
    audited_ffi: bool,
    zero_float: bool,
    zero_fs: bool,
    wasm_compatible: bool,
    thin_shell_count: usize,
    std_net_count: usize,
    std_fs_count: usize,
    std_time_count: usize,
    std_process_count: usize,
}

fn collect_crate_summaries(repo_root: &Path, tree: &RepoTree) -> Vec<CrateSummary> {
    let local_pkg_names: BTreeSet<&str> = WORKSPACE_CRATES.iter().map(|s| s.pkg_name).collect();
    let mut out = Vec::with_capacity(WORKSPACE_CRATES.len());

    for spec in WORKSPACE_CRATES {
        let manifest_path = repo_root.join(spec.dir).join("Cargo.toml");
        let manifest = fs::read_to_string(&manifest_path).unwrap_or_default();
        let pkg_name = manifest
            .lines()
            .find_map(|l| {
                let t = l.trim();
                t.strip_prefix("name = \"")
                    .and_then(|r| r.strip_suffix('"'))
                    .map(str::to_string)
            })
            .unwrap_or_else(|| spec.pkg_name.to_string());

        let mut prod_internal = BTreeSet::new();
        let mut dev_internal = BTreeSet::new();
        let mut external_dep_count = 0usize;
        for (_, dep, _, is_dev) in parse_manifest_deps_classified(&manifest) {
            if local_pkg_names.contains(dep.as_str()) {
                if is_dev {
                    dev_internal.insert(dep);
                } else {
                    prod_internal.insert(dep);
                }
            } else {
                external_dep_count += 1;
            }
        }
        let internal_deps: Vec<String> = prod_internal.iter().cloned().collect();
        let dev_only_internal_deps: Vec<String> =
            dev_internal.difference(&prod_internal).cloned().collect();

        let src_prefix = format!("{}/src", spec.dir);
        let mut prod_loc = 0usize;
        for rel in tree.rs_files_under(&src_prefix) {
            if rel.contains("/tests/") {
                continue;
            }
            if let Ok(parsed) = tree.parsed_rust(repo_root, rel) {
                prod_loc += parsed.prod_loc();
            }
        }

        let entry_rel = if spec.has_lib {
            format!("{}/src/lib.rs", spec.dir)
        } else {
            format!("{}/src/main.rs", spec.dir)
        };
        let (is_no_std, forbids_unsafe) = tree
            .parsed_rust(repo_root, &entry_rel)
            .map(|p| {
                let attrs = p.top_level_inner_attrs();
                (
                    attrs.iter().any(|(_, a)| a == "[no_std]"),
                    attrs.iter().any(|(_, a)| a == "[forbid(unsafe_code)]"),
                )
            })
            .unwrap_or((false, false));

        out.push(CrateSummary {
            tier: spec.tier,
            boundary_role: spec.boundary_role,
            crate_rank: spec.crate_rank(),
            abstraction_family: spec.abstraction_family,
            node_id: spec.node_id,
            level: spec.level,
            dir: spec.dir,
            pkg_name,
            prod_loc,
            internal_deps,
            dev_only_internal_deps,
            external_dep_count,
            is_no_std,
            forbids_unsafe,
            audited_ffi: spec.unsafe_policy == UnsafePolicy::AuditedFfi,
            zero_float: spec.zero_float,
            zero_fs: spec.no_std || spec.zero_fs,
            wasm_compatible: spec.wasm_compatible,
            thin_shell_count: spec.thin_shell_src_files.len(),
            std_net_count: spec.allowed_std_net_src_files.len(),
            std_fs_count: spec.allowed_std_fs_src_files.len(),
            std_time_count: spec.allowed_std_time_src_files.len(),
            std_process_count: spec.allowed_std_process_src_files.len(),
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
    } else if s.audited_ffi {
        badges.push("audited FFI unsafe");
    }
    if s.zero_float {
        badges.push("0 float");
    }
    if s.zero_fs && !s.is_no_std {
        badges.push("0 fs");
    }
    if s.wasm_compatible {
        badges.push("WASM");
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

fn render_mermaid_from_summaries(summaries: &[CrateSummary]) -> String {
    let id_by_pkg: BTreeMap<&str, &str> = summaries
        .iter()
        .map(|s| (s.pkg_name.as_str(), s.node_id))
        .collect();

    let mut out = String::from("flowchart TD\n");
    for (tier, header) in [
        (
            WorkspaceTier::CoreRuntime,
            "Substrate[\"substrate/ (Pure Domain-Agnostic Substrate)\"]",
        ),
        (
            WorkspaceTier::Adapter,
            "Adapters[\"adapters/ (Pure Domain-Translation Adapters)\"]",
        ),
        (
            WorkspaceTier::Platform,
            "Platform[\"platform/ (Environment-Isolation Capability Realization)\"]",
        ),
        (
            WorkspaceTier::App,
            "Apps[\"apps/liminika/ (Official Application Shells)\"]",
        ),
    ] {
        let items: Vec<&CrateSummary> = summaries.iter().filter(|s| s.tier == tier).collect();
        if !items.is_empty() {
            out.push_str(&format!("  subgraph {header}\n"));
            for s in items {
                out.push_str(&format!("    {}\n", format_mermaid_node(s)));
            }
            out.push_str("  end\n");
        }
    }
    for s in summaries
        .iter()
        .filter(|s| s.tier == WorkspaceTier::Tooling)
    {
        out.push_str(&format!("  {}\n", format_mermaid_node(s)));
    }
    for s in summaries {
        for dep in &s.internal_deps {
            if let Some(&target_id) = id_by_pkg.get(dep.as_str()) {
                out.push_str(&format!("  {} --> {}\n", s.node_id, target_id));
            }
        }
        for dep in &s.dev_only_internal_deps {
            if let Some(&target_id) = id_by_pkg.get(dep.as_str()) {
                out.push_str(&format!("  {} -.->|dev| {}\n", s.node_id, target_id));
            }
        }
    }
    out
}

/// Dynamically renders a Mermaid `flowchart TD` of active workspace crates using cached [`RepoTree`].
pub fn render_mermaid_workspace(repo_root: &Path, tree: &RepoTree) -> String {
    let summaries = collect_crate_summaries(repo_root, tree);
    render_mermaid_from_summaries(&summaries)
}

/// Renders the auto-generated `docs/maps/ARCHITECTURE_MAP.md` Markdown report directly
/// from live workspace manifests, cached [`RepoTree`] parsed sources, and `Cargo.lock`.
pub fn render_architecture_map_md(repo_root: &Path, tree: &RepoTree) -> String {
    let summaries = collect_crate_summaries(repo_root, tree);
    let mermaid = render_mermaid_from_summaries(&summaries);
    let total_loc: usize = summaries.iter().map(|s| s.prod_loc).sum();
    let version = read_workspace_version(repo_root);
    let abi_hex = read_abi_version_hex(repo_root, WIRE_SSOT_REL_PATH);

    let mut out = format!(
        "# LiminiKa Workspace Architecture Map (crate `v{version}`, ABI `{abi_hex}`)\n\n\
         > Auto-generated by `cargo xtask --mermaid-workspace --output {ARCHITECTURE_MAP_REL_PATH}`.\n\
         > Verified automatically for staleness by `cargo xtask --check`.\n\
         > Companion maps: [VERIFICATION_MAP.md](./VERIFICATION_MAP.md) | \
         [EXCISION_MAP.md](./EXCISION_MAP.md) | \
         [BOUNDARY_CELL_MAP.md](./BOUNDARY_CELL_MAP.md) | \
         [ALLOWLIST_MAP.md](./ALLOWLIST_MAP.md).\n\n\
         ## Crate Dependency DAG\n\n\
         Solid arrows (`-->`) denote `[dependencies]`; dashed arrows (`-.->|dev|`) denote \
         `[dev-dependencies]`-only test edges.\n\n\
         ```mermaid\n"
    );
    out.push_str(&mermaid);
    out.push_str(
        "```\n\n\
         ## Active Crate Inventory\n\n\
         | Tier | Role | Layer | Crate | Path | Prod LOC | Direct Ext Deps | Purity Badges |\n\
         | :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- |\n",
    );
    for s in &summaries {
        let mut badges = Vec::new();
        badges.push(if s.is_no_std { "`#![no_std]`" } else { "`std`" });
        if s.forbids_unsafe {
            badges.push("`0 unsafe`");
        } else if s.audited_ffi {
            badges.push("`audited FFI unsafe`");
        }
        if s.zero_float {
            badges.push("`0 float`");
        }
        if s.zero_fs {
            badges.push("`0 std::fs`");
        }
        if s.wasm_compatible {
            badges.push("`WASM`");
        }
        out.push_str(&format!(
            "| {} | `{}` | {} | `{}` | `{}` | {} | {} | {} |\n",
            s.tier.label(),
            s.boundary_role.label(),
            s.level,
            s.pkg_name,
            s.dir,
            s.prod_loc,
            s.external_dep_count,
            badges.join(", ")
        ));
    }
    out.push_str(&format!(
        "| **Total** | — | — | **{} crates** | — | **{}** | — | Unidirectional 5-tier (R0/R1/R2) DAG verified |\n",
        summaries.len(),
        total_loc
    ));
    out.push_str(
        "\n## Relative Topology Ranks & Default-Deny Capability Matrix\n\n\
         - **Law R1** (Orthogonal Abstraction Isolation): `Rank 0 -> Rank 0` edges stay strictly \
         within the same `AbstractionFamily` (`CoreBoundary` vs `ProjectionMath`).\n\
         - **Law R2** (Realization Thin-Shell Cut): `Rank 2` thin-shell files must not directly \
         reference `Rank 0` crates (`",
    );
    out.push_str(
        "0` exceptions across the workspace).\n\
         - **Law R3** (Monotonic Rank Direction): `Rank(u) >= Rank(v)` across `System` crates \
         (`0` exceptions across the workspace).\n\n\
         | Crate | Rank | Domain | Thin-Shell | `unsafe` | `std::net` | `std::fs` \
         | `std::time` (clock) | `std::process` |\n\
         | :--- | :---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: |\n",
    );
    for s in &summaries {
        let rank_str = match s.crate_rank {
            Some(r) => format!("`R{r}`"),
            None => "`Envelope`".to_string(),
        };
        let family_str = match s.abstraction_family {
            Some(d) => format!("`{}`", d.label()),
            None => "—".to_string(),
        };
        let unsafe_str = if s.audited_ffi {
            "`audited_ffi`"
        } else {
            "`forbid`"
        };
        if s.crate_rank.is_none() {
            out.push_str(&format!(
                "| `{}` | {} | {} | — | {} | `0` | tooling | tooling | tooling |\n",
                s.pkg_name, rank_str, family_str, unsafe_str
            ));
        } else {
            out.push_str(&format!(
                "| `{}` | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                s.pkg_name,
                rank_str,
                family_str,
                s.thin_shell_count,
                unsafe_str,
                s.std_net_count,
                s.std_fs_count,
                s.std_time_count,
                s.std_process_count
            ));
        }
    }
    out.push_str(
        "\n## Circular 4-Layer Membership (`Human <-> Envelope <-> System(R0/R1/R2) <-> Physical`)\n\n\
         Every tracked repository file belongs deterministically to one circular path (floating \
         files fail closed in `xtask` `tree_audit`).\n\n\
         | Circular Layer | Circular Path | Tracked Files |\n\
         | :--- | :--- | ---: |\n",
    );
    let mut ring_counts: BTreeMap<(CircularLayer, String), usize> = BTreeMap::new();
    for file in &tree.files {
        if let Some((layer, path)) = classify_circular_path(&file.rel) {
            *ring_counts.entry((layer, path)).or_insert(0) += 1;
        }
    }
    for ((layer, cpath), count) in &ring_counts {
        out.push_str(&format!("| `{}` | `{cpath}` | {count} |\n", layer.label()));
    }
    out.push_str(&format!(
        "| **Total** | **{} circular paths** | **{}** |\n",
        ring_counts.len(),
        tree.files.len()
    ));

    let poly = scan_polyglot_terminals(
        repo_root,
        tree,
        POLYGLOT_CODE_EXTS,
        FFI_C_HEADER_EXTS,
        FFI_C_CPP_CODE_EXTS,
        BINARY_OR_NON_LF_EXTS,
        POLYGLOT_FOLD_AXES,
    );
    out.push_str(&format!(
        "\n## Polyglot Terminal Inventory (`ffi/` Only)\n\n\
         Non-Rust executable code is confined strictly to `ffi/` (outside `ffi/`: **{}** code \
         files, **{}** shebang scripts; enforced by `xtask` `polyglot_terminal`). Each \
         `ffi/bindings/` leaf unit (flat `<lang>/` or `4^d` folded `{{native,vm,script,wasm}}/\
         <lang>/`) caps Bucket 1 production code at `<= {MAX_POLYGLOT_PROD_FILES_PER_UNIT}` files, \
         `<= {MAX_POLYGLOT_FILE_LINES}` lines/file, and \
         `<= {MAX_POLYGLOT_PROD_TOTAL_LINES_PER_UNIT}` total lines.\n\n\
         | Surface / Leaf Unit | Layout | Bucket 1 Prod (Files / Lines) \
         | Bucket 2 Manifest/Header/Example | Bucket 3 Tests (Files / Lines) |\n\
         | :--- | :--- | ---: | ---: | ---: |\n\
         | `ffi/include` (C/C++ ABI headers) | C-ABI | — | {} / {} | — |\n\
         | `ffi/examples` (C/C++ examples) | C-ABI | — | {} / {} | — |\n\
         | `ffi/tests` (C/C++ CTest suite) | C-ABI | — | — | {} / {} |\n",
        poly.outside_ffi_code.len(),
        poly.outside_ffi_shebang.len(),
        poly.ffi_c_surface.include_files,
        poly.ffi_c_surface.include_lines,
        poly.ffi_c_surface.example_files,
        poly.ffi_c_surface.example_lines,
        poly.ffi_c_surface.test_files,
        poly.ffi_c_surface.test_lines,
    ));
    for unit in &poly.binding_units {
        let prod_lines: usize = unit.prod_files.iter().map(|(_, l)| *l).sum();
        let test_lines: usize = unit.test_files.iter().map(|(_, l)| *l).sum();
        out.push_str(&format!(
            "| `{}` | `{}` | {} / {} | {} | {} / {} |\n",
            unit.root,
            unit.layout,
            unit.prod_files.len(),
            prod_lines,
            unit.manifest_header_example_files.len(),
            unit.test_files.len(),
            test_lines,
        ));
    }

    let env_entries = scan_public_env_var_surface(repo_root);
    out.push_str(
        "\n## Public Environment Variable Surface (`LMNK_*` vs. FFI Boundary)\n\n\
         Auto-extracted directly from primary source parsers (`apps/liminika/kit/src/\
         environment_parse.rs` and `ffi/`). Secret-bearing `LMNK_*` names fail closed in the \
         environment resolver; FFI binding variables (`LMNK_FFI_*`, `LMNK_ABI_MANIFEST`) stay \
         outside `lmnk.conf` (test-only deterministic seeds such as `LMNK_DIFF_SEED` and \
         `LMNK_DST_SEED` are omitted from runtime resolution).\n\n\
         | Env Variable | Surface | `lmnk.conf` Key | Primary Source |\n\
         | :--- | :--- | :--- | :--- |\n",
    );
    for entry in &env_entries {
        out.push_str(&format!(
            "| `{}` | {} | {} | `{}` |\n",
            entry.env_var, entry.surface, entry.config_key, entry.source_file
        ));
    }
    out
}

/// Verifies that `docs/maps/ARCHITECTURE_MAP.md` exists and matches live workspace state
/// exactly using the shared [`RepoTree`], failing closed if missing or stale.
pub fn check_architecture_map_freshness_with_tree(
    repo_root: &Path,
    tree: &RepoTree,
) -> Vec<String> {
    super::check_rendered_file_freshness(
        repo_root,
        ARCHITECTURE_MAP_REL_PATH,
        "Architecture map gate",
        "--mermaid-workspace",
        || render_architecture_map_md(repo_root, tree),
    )
}

/// Convenience wrapper scanning a fresh [`RepoTree`] for tests.
#[cfg(test)]
pub fn check_architecture_map_freshness(repo_root: &Path) -> Vec<String> {
    match RepoTree::scan(repo_root) {
        Ok(tree) => check_architecture_map_freshness_with_tree(repo_root, &tree),
        Err(e) => vec![format!("Architecture map gate: failed to scan repo: {e}")],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scanner::ParsedRustFile;

    #[test]
    fn prod_code_lines_excludes_comments_blanks_and_cfg_test_without_penalizing_docs() {
        let src = concat!(
            "// name: demo.rs\n",
            "// SPDX-License-Identifier: MIT OR Apache-2.0\n",
            "//! Thorough module documentation.\n",
            "\n",
            "/// Doc comment line 1.\n",
            "/// Doc comment line 2.\n",
            "pub fn live_add(a: u32, b: u32) -> u32 {\n",
            "    /* block comment */\n",
            "    a.wrapping_add(b)\n",
            "}\n",
            "\n",
            "#[cfg(test)]\n",
            "mod tests {\n",
            "    #[test]\n",
            "    fn t() { assert_eq!(super::live_add(1, 2), 3); }\n",
            "}\n",
        );
        let parsed = ParsedRustFile::from_source(src.to_string());
        assert_eq!(parsed.prod_loc(), 11);
        assert_eq!(parsed.prod_code_lines(), 3);

        let file_test = concat!(
            "//! Sibling test file.\n",
            "#![cfg(test)]\n",
            "#[test]\n",
            "fn ok() {}\n",
        );
        let parsed_test = ParsedRustFile::from_source(file_test.to_string());
        assert_eq!(parsed_test.prod_loc(), 0);
        assert_eq!(parsed_test.prod_code_lines(), 0);

        assert_eq!(format_ratio_pct(25_367, 72_976), "34.76%");
        assert_eq!(format_ratio_pct(35_465, 72_976), "48.59%");
        assert_eq!(format_ratio_pct(1, 0), "N/A");
    }

    #[test]
    fn format_hotspots_reports_floored_ratio_budgets_and_folding_advisory() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let tree = RepoTree::scan(root).expect("scan repo");
        let report = format_hotspots(root, &tree);
        assert!(report.contains("Floored Ratio LOC Budgets"));
        assert!(report.contains("Folding Advisory"));
        assert!(report.contains("advisory only"));
    }
}
