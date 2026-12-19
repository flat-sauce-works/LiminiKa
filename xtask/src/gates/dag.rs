// name: xtask/src/gates/dag.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Data-driven unidirectional workspace DAG, lockfile external-dependency policy, adapter feature
//! isolation, and zero-`std::fs` crate gates.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::envelope::{
    AbstractionFamily, BoundaryRole, CrateSpec, LEGACY_R3_RANK_INVERSION_EXCEPTIONS,
    RuntimeFeatureIsolation, WORKSPACE_CRATES, WorkspaceTier,
};
use crate::scanner::{
    ParsedRustFile, RepoTree, iter_idents, line_number_at, parse_manifest_deps, read_ident, skip_ws,
};

struct LockPackage {
    name: String,
    source: Option<String>,
    deps: Vec<String>,
}

fn parse_cargo_lock(text: &str) -> Vec<LockPackage> {
    let mut pkgs = Vec::new();
    let mut cur: Option<LockPackage> = None;
    let mut in_deps = false;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line == "[[package]]" {
            if let Some(prev) = cur.take() {
                pkgs.push(prev);
            }
            cur = Some(LockPackage {
                name: String::new(),
                source: None,
                deps: Vec::new(),
            });
            in_deps = false;
            continue;
        }
        let Some(pkg) = cur.as_mut() else {
            continue;
        };
        if in_deps {
            if line == "]" {
                in_deps = false;
            } else if let Some(rest) = line.strip_prefix('"') {
                let inner = rest.trim_end_matches(',').trim_end_matches('"');
                if let Some(dep_name) = inner.split_whitespace().next() {
                    pkg.deps.push(dep_name.to_string());
                }
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("name = \"")
            && let Some(name) = rest.strip_suffix('"')
        {
            pkg.name = name.to_string();
        } else if let Some(rest) = line.strip_prefix("source = \"")
            && let Some(src) = rest.strip_suffix('"')
        {
            pkg.source = Some(src.to_string());
        } else if line == "dependencies = [" {
            in_deps = true;
        }
    }
    if let Some(last) = cur {
        pkgs.push(last);
    }
    pkgs
}

fn validate_lock_pkg_deps(
    pkg: &LockPackage,
    spec: &CrateSpec,
    zero_ext_pkgs: &BTreeSet<&str>,
    violations: &mut Vec<String>,
) {
    if spec.zero_external_deps_transitive {
        for dep in &pkg.deps {
            if !zero_ext_pkgs.contains(dep.as_str()) {
                violations.push(format!(
                    "Lockfile zero-external-dep gate: `{}` depends on disallowed package `{dep}`",
                    pkg.name
                ));
            }
        }
    } else {
        for dep in &pkg.deps {
            let allowed = spec.allowed_internal_deps.contains(&dep.as_str())
                || spec.allowed_external_deps.contains(&dep.as_str());
            if !allowed {
                violations.push(format!(
                    "Lockfile allowlist gate: `{}` depends on disallowed `{dep}`",
                    pkg.name
                ));
            }
        }
    }
}

/// Verifies per-crate external dependency policy across root `Cargo.lock` directly from
/// [`WORKSPACE_CRATES`].
pub fn check_lockfile_per_crate_dep_policy(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    let lock_path = repo_root.join("Cargo.lock");
    let Ok(text) = fs::read_to_string(&lock_path) else {
        violations.push("Lockfile gate: missing Cargo.lock".to_string());
        return violations;
    };

    let pkgs = parse_cargo_lock(&text);
    let root_specs: Vec<&CrateSpec> = WORKSPACE_CRATES
        .iter()
        .filter(|spec| spec.is_root_member)
        .collect();
    let specs_by_pkg: BTreeMap<&str, &CrateSpec> = root_specs
        .iter()
        .copied()
        .map(|spec| (spec.pkg_name, spec))
        .collect();
    let zero_ext_pkgs: BTreeSet<&str> = root_specs
        .iter()
        .copied()
        .filter(|spec| spec.zero_external_deps_transitive)
        .map(|spec| spec.pkg_name)
        .collect();
    let mut seen_local = BTreeSet::new();

    for pkg in &pkgs {
        if let Some(ref src) = pkg.source {
            if src != "registry+https://github.com/rust-lang/crates.io-index" {
                violations.push(format!(
                    "Lockfile dep gate: `{}` uses disallowed source `{src}`",
                    pkg.name
                ));
            }
            if specs_by_pkg.contains_key(pkg.name.as_str()) {
                violations.push(format!(
                    "Lockfile dep gate: local crate `{}` unexpectedly has external source `{src}`",
                    pkg.name
                ));
            }
            continue;
        }

        seen_local.insert(pkg.name.as_str());
        let Some(&spec) = specs_by_pkg.get(pkg.name.as_str()) else {
            violations.push(format!(
                "Lockfile dep gate: unexpected local package `{}`",
                pkg.name
            ));
            continue;
        };
        validate_lock_pkg_deps(pkg, spec, &zero_ext_pkgs, &mut violations);
    }

    for spec in &root_specs {
        if !seen_local.contains(spec.pkg_name) {
            violations.push(format!(
                "Lockfile dep gate: missing required local package `{}` in Cargo.lock",
                spec.pkg_name
            ));
        }
    }
    violations
}

/// Checks lockfile external-dependency policy for a single workspace crate.
pub fn check_single_crate_lockfile_policy(repo_root: &Path, spec: &CrateSpec) -> Vec<String> {
    let mut violations = Vec::new();
    let lock_path = repo_root.join("Cargo.lock");
    let Ok(text) = fs::read_to_string(&lock_path) else {
        violations.push("Lockfile gate: missing Cargo.lock".to_string());
        return violations;
    };
    let pkgs = parse_cargo_lock(&text);
    let zero_ext_pkgs: BTreeSet<&str> = WORKSPACE_CRATES
        .iter()
        .filter(|s| s.is_root_member && s.zero_external_deps_transitive)
        .map(|s| s.pkg_name)
        .collect();
    let Some(pkg) = pkgs
        .iter()
        .find(|p| p.source.is_none() && p.name == spec.pkg_name)
    else {
        violations.push(format!(
            "Lockfile dep gate: missing required local package `{}` in Cargo.lock",
            spec.pkg_name
        ));
        return violations;
    };
    validate_lock_pkg_deps(pkg, spec, &zero_ext_pkgs, &mut violations);
    violations
}

/// Checks manifest dependency edges, disallowed source references, and adapter feature isolation
/// for a single workspace crate using the shared [`RepoTree`] parse cache.
pub fn check_single_crate_dag(repo_root: &Path, tree: &RepoTree, spec: &CrateSpec) -> Vec<String> {
    let mut violations = Vec::new();
    let rel_manifest = format!("{}/Cargo.toml", spec.dir);
    let full = repo_root.join(&rel_manifest);
    match fs::read_to_string(&full) {
        Ok(text) => {
            let deps = parse_manifest_deps(&text);
            let mut seen = BTreeSet::new();
            for (lineno, dep_name, _) in deps {
                let allowed = spec.allowed_internal_deps.contains(&dep_name.as_str())
                    || spec.allowed_external_deps.contains(&dep_name.as_str());
                if !allowed {
                    violations.push(format!(
                        "DAG gate ({rel_manifest}:{lineno}): disallowed dependency `{dep_name}`"
                    ));
                }
                seen.insert(dep_name);
            }
            for &req in spec
                .allowed_internal_deps
                .iter()
                .chain(spec.allowed_external_deps.iter())
            {
                if !seen.contains(req) {
                    violations.push(format!(
                        "DAG gate ({rel_manifest}): missing required dependency `{req}`"
                    ));
                }
            }
        }
        Err(_) => {
            violations.push(format!("DAG gate: missing manifest {rel_manifest}"));
        }
    }

    if spec.tier == WorkspaceTier::Tooling {
        return violations;
    }

    let mut forbidden: Vec<&'static str> = WORKSPACE_CRATES
        .iter()
        .filter(|other| {
            other.tier != WorkspaceTier::Tooling
                && other.pkg_name != spec.pkg_name
                && !spec.allowed_internal_deps.contains(&other.pkg_name)
        })
        .map(|other| other.ident_name)
        .collect();
    if spec.no_std {
        forbidden.push("std");
        forbidden.push("alloc");
    }

    let src_dir = repo_root.join(spec.dir).join("src");
    if !src_dir.is_dir() {
        return violations;
    }
    let adapter_prefix = spec
        .runtime_feature_isolation
        .map(|iso| format!("{}/src/{}/", spec.dir, iso.adapter_subdir));
    let lib_rel = format!("{}/src/lib.rs", spec.dir);

    let src_prefix = format!("{}/src", spec.dir);
    for rel in tree.rs_files_under(&src_prefix) {
        if rel.contains("/tests/") {
            continue;
        }
        let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
            continue;
        };
        let code = parsed.prod_code();
        let bytes = code.as_bytes();
        for (offset, ident) in iter_idents(code) {
            if !forbidden.contains(&ident) {
                continue;
            }
            if matches!(ident, "std" | "alloc") {
                let after = offset + ident.len();
                let is_path_root = code[after..].starts_with("::");
                let before = code[..offset].trim_end();
                let is_extern_or_use = before.ends_with("use") || before.ends_with("crate");
                let prev_colon = offset >= 2 && &bytes[offset - 2..offset] == b"::";
                if prev_colon || !(is_path_root || is_extern_or_use) {
                    continue;
                }
            }
            let lineno = line_number_at(code, offset);
            violations.push(format!(
                "Purity/DAG gate: {rel}:{lineno}: disallowed reference `{ident}`"
            ));
        }

        if let Some(iso) = spec.runtime_feature_isolation {
            let in_adapter = adapter_prefix
                .as_deref()
                .is_some_and(|prefix| rel.starts_with(prefix));
            if in_adapter {
                continue;
            }
            if rel == lib_rel {
                violations.extend(scan_adapter_lib_feature_gates_parsed(&parsed, rel, &iso));
                continue;
            }
            for (offset, ident) in iter_idents(code) {
                if iso.non_adapter_forbidden_idents.contains(&ident) {
                    let lineno = line_number_at(code, offset);
                    violations.push(format!(
                        "Adapter feature-isolation gate: {rel}:{lineno}: `{ident}` is only \
                         allowed in `{}/` and feature-gated `lib.rs`",
                        iso.adapter_subdir
                    ));
                }
            }
        }
    }

    violations
}

/// Enforces unidirectional dependency edges across all active workspace manifests in
/// [`WORKSPACE_CRATES`], forbids references to non-permitted workspace crates in `src/`, and
/// enforces `--no-default-features` runtime-adapter isolation for adapters declaring
/// [`RuntimeFeatureIsolation`].
pub fn check_dependency_dag(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    for spec in WORKSPACE_CRATES {
        violations.extend(check_single_crate_dag(repo_root, tree, spec));
    }
    violations
}

fn is_cfg_feature_attr(text: &str, feature_name: &str) -> bool {
    let compact: String = text.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let expected = format!("#[cfg(feature=\"{feature_name}\")]");
    compact == expected
}

/// Verifies that every runtime-only item declared in `isolation.lib_guarded_idents` inside an
/// adapter's `src/lib.rs` is guarded by `#[cfg(feature = "<feature_name>")]`.
#[cfg(test)]
pub fn scan_adapter_lib_feature_gates(
    raw_source: &str,
    rel_path: &str,
    isolation: &RuntimeFeatureIsolation,
) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_adapter_lib_feature_gates_parsed(&parsed, rel_path, isolation)
}

fn scan_adapter_lib_feature_gates_parsed(
    parsed: &ParsedRustFile,
    rel_path: &str,
    isolation: &RuntimeFeatureIsolation,
) -> Vec<String> {
    let mut violations = Vec::new();
    let code = parsed.prod_code();
    let attr_lines: Vec<&str> = parsed.prod_no_comments().lines().collect();

    for (offset, ident) in iter_idents(code) {
        if !isolation.lib_guarded_idents.contains(&ident) {
            continue;
        }
        let lineno = line_number_at(code, offset);
        let idx = lineno - 1;
        let mut has_gate = false;
        let mut back = idx;
        let mut checked = 0usize;
        loop {
            let line = attr_lines.get(back).copied().unwrap_or("").trim();
            if back < idx && (line.ends_with(';') || line.ends_with('}')) {
                break;
            }
            if is_cfg_feature_attr(line, isolation.feature_name) {
                has_gate = true;
                break;
            }
            if back == 0 || checked >= 8 {
                break;
            }
            if back < idx
                && !line.is_empty()
                && !line.starts_with("#[")
                && !line.starts_with("pub ")
                && !line.starts_with("use ")
            {
                break;
            }
            back -= 1;
            checked += 1;
        }
        if !has_gate {
            violations.push(format!(
                "Adapter feature-isolation gate: {rel_path}:{lineno}: `{ident}` in `lib.rs` \
                 must be guarded by `#[cfg(feature = \"{}\")]`",
                isolation.feature_name
            ));
        }
    }
    violations
}

/// Scans `raw_source` (after stripping comments and string literals) for any `std::<module_name>`
/// path or braced import such as `use std::{fs};` / `use std::{io, net::TcpStream};`.
#[cfg(test)]
pub fn scan_disallowed_std_module_in_source(
    raw_source: &str,
    rel_path: &str,
    crate_dir: &str,
    module_name: &str,
    gate_label: &str,
) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_disallowed_std_module_in_code(
        parsed.full_code(),
        rel_path,
        crate_dir,
        module_name,
        gate_label,
    )
}

fn scan_disallowed_std_module_in_code(
    code: &str,
    rel_path: &str,
    crate_dir: &str,
    module_name: &str,
    gate_label: &str,
) -> Vec<String> {
    let mut violations = Vec::new();
    let bytes = code.as_bytes();
    let n = bytes.len();

    for (offset, ident) in iter_idents(code) {
        if ident != "std" {
            continue;
        }
        let mut pos = skip_ws(bytes, offset + ident.len());
        if pos + 1 >= n || bytes[pos] != b':' || bytes[pos + 1] != b':' {
            continue;
        }
        pos = skip_ws(bytes, pos + 2);
        if pos >= n {
            continue;
        }
        if let Some((next_ident, _)) = read_ident(code, pos) {
            if next_ident == module_name {
                let lineno = line_number_at(code, offset);
                violations.push(format!(
                    "{gate_label}: {rel_path}:{lineno}: `std::{module_name}` is forbidden in \
                     `{crate_dir}`"
                ));
            }
        } else if bytes[pos] == b'{' {
            let mut depth = 0usize;
            let group_start = pos;
            let mut end = pos;
            while end < n {
                if bytes[end] == b'{' {
                    depth += 1;
                } else if bytes[end] == b'}' {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        end += 1;
                        break;
                    }
                }
                end += 1;
            }
            let group_slice = &code[group_start..end];
            for (rel_off, group_ident) in iter_idents(group_slice) {
                if group_ident == module_name {
                    let lineno = line_number_at(code, group_start + rel_off);
                    violations.push(format!(
                        "{gate_label}: {rel_path}:{lineno}: braced `std::{{...{module_name}...}}` \
                         import is forbidden in `{crate_dir}`"
                    ));
                }
            }
        }
    }

    violations
}

/// Scans `raw_source` (including tests, after stripping comments and string literals) for any
/// `std::fs` path or braced import such as `use std::{fs};` / `use std::{io, fs::File};`.
#[cfg(test)]
pub fn scan_disallowed_std_fs_in_source(
    raw_source: &str,
    rel_path: &str,
    crate_dir: &str,
) -> Vec<String> {
    scan_disallowed_std_module_in_source(raw_source, rel_path, crate_dir, "fs", "Zero-fs gate")
}

/// Scans `raw_source` (after stripping comments and string literals) for any `std::net` path or
/// braced import such as `use std::net::TcpStream;` / `use std::{io, net::SocketAddr};`.
#[cfg(test)]
pub fn scan_disallowed_std_net_in_source(
    raw_source: &str,
    rel_path: &str,
    crate_dir: &str,
) -> Vec<String> {
    scan_disallowed_std_module_in_source(
        raw_source,
        rel_path,
        crate_dir,
        "net",
        "Boundary-role std::net air-gap gate",
    )
}

/// Unified single-pass capability and three-role ontological boundary check for one crate:
/// - `Abstraction` contract + zero-`std::fs` + `std::net` air-gap across `src/` & `tests/`
/// - `Interpretation` / `Realization` / `Envelope` `std::net` air-gap (including tests where
///   required) + `thin_shell_src_files <= 2` ceiling
/// - Default-Deny `std::fs`, `std::net`, `std::time` (beyond `Duration`), `std::process` in `src/`.
pub fn check_single_crate_capabilities_and_roles(
    repo_root: &Path,
    tree: &RepoTree,
    spec: &CrateSpec,
) -> Vec<String> {
    let mut violations = Vec::new();
    let role_by_pkg: BTreeMap<&str, BoundaryRole> = WORKSPACE_CRATES
        .iter()
        .map(|s| (s.pkg_name, s.boundary_role))
        .collect();

    if spec.boundary_role == BoundaryRole::Abstraction {
        if !spec.zero_fs
            || !spec.zero_external_deps_transitive
            || !spec.wasm_compatible
            || spec.unsafe_policy != crate::envelope::UnsafePolicy::Forbid
        {
            violations.push(format!(
                "Boundary-role gate ({}): `Abstraction` crate requires zero_fs, \
                 zero_external_deps_transitive, wasm_compatible, and unsafe_policy = `forbid`",
                spec.dir
            ));
        }
        for &dep in spec.allowed_internal_deps {
            if role_by_pkg.get(dep) == Some(&BoundaryRole::Realization) {
                violations.push(format!(
                    "Boundary-role gate ({}): `Abstraction` crate `{}` must not depend directly \
                     on `Realization` crate `{dep}`",
                    spec.dir, spec.pkg_name
                ));
            }
        }
    }

    if matches!(spec.tier, WorkspaceTier::Platform | WorkspaceTier::App)
        && spec.thin_shell_src_files.len() > 2
    {
        violations.push(format!(
            "Default-Deny thin-shell gate ({}): Realization thin_shell_src_files ({}) exceeds \
             the 2-file fractal cutting ceiling",
            spec.dir,
            spec.thin_shell_src_files.len()
        ));
    }

    let src_prefix = format!("{}/src/", spec.dir);
    for rel in tree.rs_files_under(spec.dir) {
        let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
            continue;
        };
        let in_src = rel.starts_with(&src_prefix) && !rel.contains("/tests/");
        let full_code = parsed.full_code();
        let prod = parsed.prod_code();

        // 1. Whole-crate `zero_fs` (including `tests/` and `#[cfg(test)]`; `src/` also checked by EA-01).
        if spec.zero_fs {
            violations.extend(scan_disallowed_std_module_in_code(
                full_code,
                rel,
                spec.dir,
                "fs",
                "Zero-fs gate",
            ));
        }

        // 2. Role-scoped `std::net` air-gap (including tests for Abstraction/Interpretation;
        //    production `src/` capabilities `fs`/`net`/`time`/`process`/`os`/`env` run once in EA-01).
        match spec.boundary_role {
            BoundaryRole::Abstraction | BoundaryRole::Interpretation => {
                violations.extend(scan_disallowed_std_module_in_code(
                    full_code,
                    rel,
                    spec.dir,
                    "net",
                    "Boundary-role std::net air-gap gate",
                ));
            }
            BoundaryRole::Realization => {
                if in_src && !spec.allowed_std_net_src_files.contains(&rel) {
                    violations.extend(scan_disallowed_std_module_in_code(
                        full_code,
                        rel,
                        spec.dir,
                        "net",
                        "Boundary-role std::net air-gap gate",
                    ));
                }
            }
            BoundaryRole::Envelope => {
                if in_src {
                    violations.extend(scan_disallowed_std_module_in_code(
                        prod,
                        rel,
                        spec.dir,
                        "net",
                        "Boundary-role std::net air-gap gate",
                    ));
                }
            }
        }
    }

    violations
}

/// Scans production non-test code via `RustIr` (`EA-01` SSOT) for non-deterministic OS clock usage
/// under `std::time` (permitting only pure `std::time::Duration`).
#[cfg(test)]
pub fn scan_disallowed_std_clock_in_source(
    raw_source: &str,
    rel_path: &str,
    crate_dir: &str,
) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    let spec = WORKSPACE_CRATES
        .iter()
        .find(|s| {
            s.allowed_std_time_src_files.is_empty() && s.boundary_role != BoundaryRole::Envelope
        })
        .expect("non-envelope crate without std::time allowlist");
    crate::gates::axioms::audit_axiom_ea01_source(&parsed.source, &parsed.ir, rel_path, spec)
        .into_iter()
        .filter(|msg| msg.contains("`std::time`"))
        .map(|msg| format!("Default-Deny std::time gate ({crate_dir}): {msg}"))
        .collect()
}

/// Scans production non-test code for any `std::process` path or braced import.
#[cfg(test)]
pub fn scan_disallowed_std_process_in_source(
    raw_source: &str,
    rel_path: &str,
    crate_dir: &str,
) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    scan_disallowed_std_module_in_code(
        parsed.prod_code(),
        rel_path,
        crate_dir,
        "process",
        "Default-Deny std::process gate",
    )
}

/// Pure node descriptor used to verify Relative Topology Laws R1 and R3 in `O(V + E)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelativeTopologyNode<'a> {
    /// Cargo package name.
    pub pkg_name: &'a str,
    /// Auto-computed crate rank (`0` = Abstraction, `1` = Interpretation, `2` = Realization).
    pub rank: u8,
    /// Orthogonal abstraction domain (`Some(...)` strictly when `rank == 0`).
    pub abstraction_family: Option<AbstractionFamily>,
}

/// Pure verifier checking Relative Topology Laws R1 and R3 across an arbitrary crate graph:
/// - **Law R1**: `Rank 0 -> Rank 0` edges are allowed strictly within the same `AbstractionFamily`
///   (cross-domain abstraction coupling must pass through a `Rank 1` Interpretation gateway).
/// - **Law R3**: `Rank(u) < Rank(v)` upward rank inversions are forbidden unless explicitly
///   ratcheted in `legacy_r3_exceptions`.
pub fn validate_relative_topology_edges(
    nodes: &[RelativeTopologyNode<'_>],
    edges: &[(&str, &str)],
    legacy_r3_exceptions: &[(&str, &str)],
) -> Vec<String> {
    let by_pkg: BTreeMap<&str, RelativeTopologyNode<'_>> =
        nodes.iter().copied().map(|n| (n.pkg_name, n)).collect();
    let mut violations = Vec::new();

    for node in nodes {
        if node.rank == 0 && node.abstraction_family.is_none() {
            violations.push(format!(
                "Relative topology Law R1: Rank 0 crate `{}` must declare an AbstractionFamily",
                node.pkg_name
            ));
        }
        if node.rank != 0 && node.abstraction_family.is_some() {
            violations.push(format!(
                "Relative topology Law R1: non-Rank-0 crate `{}` (Rank {}) must not declare an \
                 AbstractionFamily",
                node.pkg_name, node.rank
            ));
        }
    }

    for &(src, dst) in edges {
        let (Some(u), Some(v)) = (by_pkg.get(src), by_pkg.get(dst)) else {
            continue;
        };
        if u.rank == 0 && v.rank == 0 && u.abstraction_family != v.abstraction_family {
            violations.push(format!(
                "Relative topology Law R1: Rank 0 crate `{src}` ({:?}) must not directly depend \
                 on orthogonal Rank 0 crate `{dst}` ({:?}) without a Rank 1 Interpretation gateway",
                u.abstraction_family, v.abstraction_family
            ));
        }
        if u.rank < v.rank && !legacy_r3_exceptions.contains(&(src, dst)) {
            violations.push(format!(
                "Relative topology Law R3: upward rank inversion `{src}` (Rank {}) -> `{dst}` \
                 (Rank {}) is forbidden",
                u.rank, v.rank
            ));
        }
    }
    violations
}

/// Scans a `Rank 2` thin-shell file for Law R2 violations: direct `use` or path references to any
/// `Rank 0` abstraction crate identifier (`liminika_{liminal,kernel,core,projection}`).
#[cfg(test)]
pub fn scan_rank2_thin_shell_rank0_cut(
    raw_source: &str,
    rel_path: &str,
    rank0_idents: &[&str],
) -> Vec<String> {
    let parsed = ParsedRustFile::from_source(raw_source.to_string());
    let code = parsed.prod_code();
    let mut violations = Vec::new();
    for (offset, ident) in iter_idents(code) {
        if rank0_idents.contains(&ident) {
            let lineno = line_number_at(code, offset);
            violations.push(format!(
                "Relative topology Law R2: Rank 2 thin-shell `{rel_path}:{lineno}` must not \
                 directly reference Rank 0 abstraction crate `{ident}` (route through a Rank 1 \
                 Interpretation module)"
            ));
        }
    }
    violations
}

/// Enforces auto-computed Relative Topology Laws R1, R2, and R3 for a single `System` crate.
pub fn check_single_crate_relative_topology(
    repo_root: &Path,
    tree: &RepoTree,
    spec: &CrateSpec,
) -> Vec<String> {
    let Some(u_rank) = spec.crate_rank() else {
        return Vec::new();
    };
    let nodes: Vec<RelativeTopologyNode<'_>> = WORKSPACE_CRATES
        .iter()
        .filter_map(|c| {
            c.crate_rank().map(|rank| RelativeTopologyNode {
                pkg_name: c.pkg_name,
                rank,
                abstraction_family: c.abstraction_family,
            })
        })
        .collect();
    let rank0_idents: Vec<&str> = WORKSPACE_CRATES
        .iter()
        .filter(|c| c.crate_rank() == Some(0))
        .map(|c| c.ident_name)
        .collect();

    let mut edges: Vec<(&str, &str)> = spec
        .allowed_internal_deps
        .iter()
        .map(|&dst| (spec.pkg_name, dst))
        .collect();

    // Also inspect live Cargo.toml edges so undeclared violations are caught immediately.
    let rel_manifest = format!("{}/Cargo.toml", spec.dir);
    let live_deps: Vec<String> = fs::read_to_string(repo_root.join(&rel_manifest))
        .map(|text| {
            parse_manifest_deps(&text)
                .into_iter()
                .map(|(_, dep, _)| dep)
                .collect()
        })
        .unwrap_or_default();
    for dep in &live_deps {
        if !edges.iter().any(|&(_, d)| d == dep.as_str()) {
            edges.push((spec.pkg_name, dep.as_str()));
        }
    }

    let mut violations =
        validate_relative_topology_edges(&nodes, &edges, LEGACY_R3_RANK_INVERSION_EXCEPTIONS);

    // Law R2: Rank 2 thin-shell files must not cut directly into Rank 0 abstraction crates
    // (0 exceptions across the entire workspace).
    if u_rank == 2 {
        for &shell_rel in spec.thin_shell_src_files {
            if spec.module_rank(shell_rel) != Some(2) {
                continue;
            }
            if let Ok(parsed) = tree.parsed_rust(repo_root, shell_rel) {
                let code = parsed.prod_code();
                for (offset, ident) in iter_idents(code) {
                    if rank0_idents.contains(&ident) {
                        let lineno = line_number_at(code, offset);
                        violations.push(format!(
                            "Relative topology Law R2: Rank 2 thin-shell `{shell_rel}:{lineno}` \
                             must not directly reference Rank 0 abstraction crate `{ident}` (route \
                             through a Rank 1 Interpretation module)"
                        ));
                    }
                }
            }
        }
    }
    violations
}

/// Enforces auto-computed Relative Topology Laws R1, R2, and R3 across all `System` crates.
pub fn check_relative_topology_laws(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    for spec in WORKSPACE_CRATES {
        violations.extend(check_single_crate_relative_topology(repo_root, tree, spec));
    }
    violations
}

/// Enforces unified capabilities (`zero_fs`, Default-Deny 5-capability matrix) and three-role
/// ontological boundary topology (`Abstraction` / `Interpretation` / `Realization` / `Envelope`)
/// across all crates in [`WORKSPACE_CRATES`] plus `examples/` and `benches/` air-gap in one pass.
pub fn check_capabilities_and_boundary_roles(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    for spec in WORKSPACE_CRATES {
        violations.extend(check_single_crate_capabilities_and_roles(
            repo_root, tree, spec,
        ));
    }
    for file in &tree.files {
        let rel = file.rel.as_str();
        if !rel.ends_with(".rs") {
            continue;
        }
        let is_example_or_bench =
            rel.starts_with("examples/") || rel.contains("/examples/") || rel.contains("/benches/");
        if !is_example_or_bench {
            continue;
        }
        if let Ok(parsed) = tree.parsed_rust(repo_root, rel) {
            violations.extend(scan_disallowed_std_module_in_code(
                parsed.full_code(),
                rel,
                "examples/benches",
                "net",
                "Boundary-role std::net air-gap gate",
            ));
        }
    }
    violations
}
