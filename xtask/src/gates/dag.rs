// name: xtask/src/gates/dag.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Data-driven unidirectional workspace DAG, lockfile external-dependency policy, adapter feature
//! isolation, and zero-`std::fs` crate gates.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::envelope::{
    BoundaryRole, CrateSpec, RuntimeFeatureIsolation, WORKSPACE_CRATES, WorkspaceTier,
};
use crate::scanner::{
    blank_cfg_test_modules, extract_non_test_code, is_test_path, iter_idents, line_number_at,
    parse_manifest_deps, read_ident, rel_posix, skip_ws, strip_comments_preserve_lines,
    strip_literals_preserve_lines, walk_rs_files,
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

fn check_isolated_bridge_lockfile(repo_root: &Path, spec: &CrateSpec) -> Vec<String> {
    let mut violations = Vec::new();
    let rel_lock = format!("{}/Cargo.lock", spec.dir);
    let Ok(text) = fs::read_to_string(repo_root.join(&rel_lock)) else {
        violations.push(format!(
            "Lockfile gate: missing isolated bridge lockfile `{rel_lock}`"
        ));
        return violations;
    };
    let pkgs = parse_cargo_lock(&text);
    let allowed_local: BTreeSet<&str> = WORKSPACE_CRATES.iter().map(|s| s.pkg_name).collect();
    let mut saw_self = false;

    for pkg in &pkgs {
        if let Some(ref src) = pkg.source {
            if spec.zero_external_deps_transitive {
                violations.push(format!(
                    "Lockfile zero-external-dep gate ({rel_lock}): `{}` pulls external crate `{}` \
                     from `{src}` (zero external deps required)",
                    spec.pkg_name, pkg.name
                ));
            } else if src != "registry+https://github.com/rust-lang/crates.io-index" {
                violations.push(format!(
                    "Lockfile dep gate ({rel_lock}): `{}` uses disallowed source `{src}`",
                    pkg.name
                ));
            }
            continue;
        }
        if !allowed_local.contains(pkg.name.as_str()) {
            violations.push(format!(
                "Lockfile dep gate ({rel_lock}): unexpected local package `{}`",
                pkg.name
            ));
            continue;
        }
        if pkg.name == spec.pkg_name {
            saw_self = true;
            for dep in &pkg.deps {
                let allowed = spec.allowed_internal_deps.contains(&dep.as_str())
                    || spec.allowed_external_deps.contains(&dep.as_str());
                if !allowed {
                    violations.push(format!(
                        "Lockfile allowlist gate ({rel_lock}): `{}` depends on disallowed `{dep}`",
                        pkg.name
                    ));
                }
            }
        }
    }
    if !saw_self {
        violations.push(format!(
            "Lockfile dep gate ({rel_lock}): missing required local package `{}`",
            spec.pkg_name
        ));
    }
    violations
}

/// Verifies per-crate external dependency policy across root `Cargo.lock` and standalone bridge
/// lockfiles directly from [`WORKSPACE_CRATES`]:
/// - Root workspace crates (`is_root_member == true`) must match root `Cargo.lock` 1:1 (zero
///   reverse edges to standalone bridges).
/// - Crates with `zero_external_deps_transitive` must have strictly zero direct or transitive
///   external crates.io dependencies.
/// - All external packages originate strictly from standard crates.io (zero git/unknown registries).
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

    for spec in &root_specs {
        if !seen_local.contains(spec.pkg_name) {
            violations.push(format!(
                "Lockfile dep gate: missing required local package `{}` in Cargo.lock",
                spec.pkg_name
            ));
        }
    }

    for spec in WORKSPACE_CRATES.iter().filter(|s| !s.is_root_member) {
        violations.extend(check_isolated_bridge_lockfile(repo_root, spec));
    }
    violations
}

/// Checks lockfile external-dependency policy for a single workspace or bridge crate.
pub fn check_single_crate_lockfile_policy(repo_root: &Path, spec: &CrateSpec) -> Vec<String> {
    if !spec.is_root_member {
        return check_isolated_bridge_lockfile(repo_root, spec);
    }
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
    violations
}

/// Checks manifest dependency edges, disallowed source references, and adapter feature isolation
/// for a single workspace crate.
pub fn check_single_crate_dag(repo_root: &Path, spec: &CrateSpec) -> Vec<String> {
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
    let bridge_prefix = spec
        .runtime_feature_isolation
        .map(|iso| format!("{}/src/{}/", spec.dir, iso.bridge_subdir));
    let lib_rel = format!("{}/src/lib.rs", spec.dir);

    for rs_file in walk_rs_files(&src_dir) {
        if is_test_path(repo_root, &rs_file) {
            continue;
        }
        let rel = rel_posix(repo_root, &rs_file);
        let raw = fs::read_to_string(&rs_file).expect("read workspace crate file");
        let code = extract_non_test_code(&raw);
        let bytes = code.as_bytes();
        for (offset, ident) in iter_idents(&code) {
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
            let lineno = line_number_at(&code, offset);
            violations.push(format!(
                "Purity/DAG gate: {rel}:{lineno}: disallowed reference `{ident}`"
            ));
        }

        if let Some(iso) = spec.runtime_feature_isolation {
            let in_bridge = bridge_prefix
                .as_deref()
                .is_some_and(|prefix| rel.starts_with(prefix));
            if in_bridge {
                continue;
            }
            if rel == lib_rel {
                violations.extend(scan_adapter_lib_feature_gates(&raw, &rel, &iso));
                continue;
            }
            for (offset, ident) in iter_idents(&code) {
                if iso.non_bridge_forbidden_idents.contains(&ident) {
                    let lineno = line_number_at(&code, offset);
                    violations.push(format!(
                        "Adapter feature-isolation gate: {rel}:{lineno}: `{ident}` is only \
                         allowed in `{}/` and feature-gated `lib.rs`",
                        iso.bridge_subdir
                    ));
                }
            }
        }
    }

    violations
}

/// Enforces unidirectional dependency edges across all active workspace manifests in
/// [`WORKSPACE_CRATES`], forbids references to non-permitted workspace crates in `src/`, and
/// enforces `--no-default-features` runtime-bridge isolation for adapters declaring
/// [`RuntimeFeatureIsolation`].
pub fn check_dependency_dag(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    for spec in WORKSPACE_CRATES {
        violations.extend(check_single_crate_dag(repo_root, spec));
    }
    violations
}

fn is_cfg_feature_attr(text: &str, feature_name: &str) -> bool {
    let compact: String = text.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let expected = format!("#[cfg(feature=\"{feature_name}\")]");
    compact == expected
}

/// Verifies that every runtime-only item declared in `isolation.lib_guarded_idents` inside an
/// adapter's `src/lib.rs` is guarded by `#[cfg(feature = "<feature_name>")]` (normalized across
/// whitespace variants).
pub fn scan_adapter_lib_feature_gates(
    raw_source: &str,
    rel_path: &str,
    isolation: &RuntimeFeatureIsolation,
) -> Vec<String> {
    let mut violations = Vec::new();
    let prod = blank_cfg_test_modules(raw_source);
    let no_comments = strip_comments_preserve_lines(&prod);
    let code = strip_literals_preserve_lines(&no_comments);
    let attr_lines: Vec<&str> = no_comments.lines().collect();

    for (offset, ident) in iter_idents(&code) {
        if !isolation.lib_guarded_idents.contains(&ident) {
            continue;
        }
        let lineno = line_number_at(&code, offset);
        let idx = lineno - 1;
        let mut has_gate = false;
        let mut back = idx;
        let mut checked = 0usize;
        // Walk backwards across the item header and stacked attributes to locate the cfg gate.
        // Never cross a completed preceding item (`;` or `}`) so an adjacent item's gate cannot
        // mask an unguarded re-export below it.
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
pub fn scan_disallowed_std_module_in_source(
    raw_source: &str,
    rel_path: &str,
    crate_dir: &str,
    module_name: &str,
    gate_label: &str,
) -> Vec<String> {
    let mut violations = Vec::new();
    let no_comments = strip_comments_preserve_lines(raw_source);
    let code = strip_literals_preserve_lines(&no_comments);
    let bytes = code.as_bytes();
    let n = bytes.len();

    for (offset, ident) in iter_idents(&code) {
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
        if let Some((next_ident, _)) = read_ident(&code, pos) {
            if next_ident == module_name {
                let lineno = line_number_at(&code, offset);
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
                    let lineno = line_number_at(&code, group_start + rel_off);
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
pub fn scan_disallowed_std_fs_in_source(
    raw_source: &str,
    rel_path: &str,
    crate_dir: &str,
) -> Vec<String> {
    scan_disallowed_std_module_in_source(raw_source, rel_path, crate_dir, "fs", "Zero-fs gate")
}

/// Scans `raw_source` (after stripping comments and string literals) for any `std::net` path or
/// braced import such as `use std::net::TcpStream;` / `use std::{io, net::SocketAddr};`.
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

/// Checks `zero_fs` compliance for a single crate (no-op when `spec.zero_fs == false`).
pub fn check_single_crate_zero_fs(repo_root: &Path, spec: &CrateSpec) -> Vec<String> {
    if !spec.zero_fs {
        return Vec::new();
    }
    let mut violations = Vec::new();
    let root = repo_root.join(spec.dir);
    if !root.is_dir() {
        return violations;
    }
    for rs_file in walk_rs_files(&root) {
        let rel = rel_posix(repo_root, &rs_file);
        let raw = fs::read_to_string(&rs_file).expect("read zero-fs crate file");
        violations.extend(scan_disallowed_std_fs_in_source(&raw, &rel, spec.dir));
    }
    violations
}

/// Verifies that crates with `zero_fs == true` in [`WORKSPACE_CRATES`] never import or reference
/// `std::fs` anywhere across `src/` OR `tests/` (including `#[cfg(test)]`).
pub fn check_zero_fs_crates(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    for spec in WORKSPACE_CRATES.iter().filter(|c| c.zero_fs) {
        violations.extend(check_single_crate_zero_fs(repo_root, spec));
    }
    violations
}

/// Enforces the three-role ontological boundary contract (`Abstraction` / `Interpretation` /
/// `Realization` / `Envelope`) for a single crate:
/// - `Abstraction`: `0 std::fs`, `0 std::net`, `0 unsafe`, `0` ext deps, `WASM`, and `0` deps on
///   `Realization` crates.
/// - `Interpretation`: `0 std::net` everywhere; `std::fs` in `src/` strictly limited to
///   `spec.allowed_std_fs_src_files`.
/// - `Realization`: `std::net` in `src/` strictly limited to `spec.allowed_std_net_src_files`.
/// - `Envelope`: `0 std::net` in `src/` and `0` internal runtime deps.
pub fn check_single_crate_boundary_role(repo_root: &Path, spec: &CrateSpec) -> Vec<String> {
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

    let crate_root = repo_root.join(spec.dir);
    if !crate_root.is_dir() {
        return violations;
    }

    for rs_file in walk_rs_files(&crate_root) {
        let rel = rel_posix(repo_root, &rs_file);
        let in_src = rel.starts_with(&format!("{}/src/", spec.dir));
        let Ok(raw) = fs::read_to_string(&rs_file) else {
            continue;
        };

        match spec.boundary_role {
            BoundaryRole::Abstraction => {
                violations.extend(scan_disallowed_std_fs_in_source(&raw, &rel, spec.dir));
                violations.extend(scan_disallowed_std_net_in_source(&raw, &rel, spec.dir));
            }
            BoundaryRole::Interpretation => {
                violations.extend(scan_disallowed_std_net_in_source(&raw, &rel, spec.dir));
                if in_src && !spec.allowed_std_fs_src_files.contains(&rel.as_str()) {
                    let prod = extract_non_test_code(&raw);
                    violations.extend(scan_disallowed_std_module_in_source(
                        &prod,
                        &rel,
                        spec.dir,
                        "fs",
                        "Boundary-role Interpretation std::fs gate",
                    ));
                }
            }
            BoundaryRole::Realization => {
                if in_src && !spec.allowed_std_net_src_files.contains(&rel.as_str()) {
                    violations.extend(scan_disallowed_std_net_in_source(&raw, &rel, spec.dir));
                }
            }
            BoundaryRole::Envelope => {
                if in_src {
                    let prod = extract_non_test_code(&raw);
                    violations.extend(scan_disallowed_std_net_in_source(&prod, &rel, spec.dir));
                }
            }
        }
    }

    violations
}

/// Enforces the three-role boundary topology (`Abstraction` / `Interpretation` / `Realization` /
/// `Envelope`) across all crates in [`WORKSPACE_CRATES`].
pub fn check_boundary_role_topology(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    for spec in WORKSPACE_CRATES {
        violations.extend(check_single_crate_boundary_role(repo_root, spec));
    }
    violations
}
