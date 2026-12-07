// name: xtask/src/gates/dag.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unidirectional workspace DAG, lockfile external-dependency policy, adapter feature isolation,
//! and zero-`std::fs` crate gates.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::scanner::{
    blank_cfg_test_modules, extract_non_test_code, is_test_path, iter_idents, line_number_at,
    read_ident, rel_posix, skip_ws, strip_comments_preserve_lines, strip_literals_preserve_lines,
    walk_rs_files,
};

use super::{ALLOWED_STORE_EXTERNAL_DEPS, ZERO_EXTERNAL_DEP_PACKAGES, ZERO_FS_CRATES};

pub(super) fn parse_manifest_deps(manifest_text: &str) -> Vec<(usize, String, String)> {
    let mut deps = Vec::new();
    let mut section = String::new();
    for (idx, raw_line) in manifest_text.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        let in_deps = matches!(
            section.as_str(),
            "dependencies" | "dev-dependencies" | "build-dependencies"
        ) || section.ends_with(".dependencies")
            || section.ends_with(".dev-dependencies")
            || section.ends_with(".build-dependencies");
        if in_deps && let Some((raw_key, val)) = line.split_once('=') {
            let key = raw_key.trim();
            let base_key = key.split('.').next().unwrap_or(key).trim();
            deps.push((idx + 1, base_key.to_string(), val.trim().to_string()));
        }
    }
    deps
}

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

/// Verifies per-crate external dependency policy across `Cargo.lock`:
/// - `liminika-liminal`, `liminika-kernel`, `liminika-core`, `liminika-spec`, `liminika-host`,
///   `liminika-ffi`, and `xtask` have strictly zero direct or transitive external dependencies.
/// - `liminika-store` is the sole crate permitted to depend directly on the 5 audited
///   cryptographic crates (`blake3`, `ed25519-dalek`, `getrandom`, `sha2`, `zeroize`).
/// - `liminika-cli` depends directly only on core runtime crates (`spec`, `host`, `store`, 0 LLM).
/// - `liminika-llm` depends directly only on internal workspace crates (0 direct external deps).
/// - All external packages originate strictly from standard crates.io (zero git/unknown registries).
pub fn check_lockfile_per_crate_dep_policy(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    let lock_path = repo_root.join("Cargo.lock");
    let Ok(text) = fs::read_to_string(&lock_path) else {
        violations.push("Lockfile gate: missing Cargo.lock".to_string());
        return violations;
    };

    let pkgs = parse_cargo_lock(&text);
    let zero_dep_set: BTreeSet<&str> = ZERO_EXTERNAL_DEP_PACKAGES.iter().copied().collect();
    let store_allowed_direct: BTreeSet<&str> = [
        "liminika-liminal",
        "liminika-kernel",
        "liminika-core",
        "liminika-spec",
        "liminika-host",
    ]
    .into_iter()
    .chain(ALLOWED_STORE_EXTERNAL_DEPS.iter().copied())
    .collect();
    let cli_allowed_direct: BTreeSet<&str> = ["liminika-spec", "liminika-host", "liminika-store"]
        .into_iter()
        .collect();
    let llm_allowed_direct: BTreeSet<&str> = [
        "liminika-liminal",
        "liminika-kernel",
        "liminika-core",
        "liminika-spec",
        "liminika-host",
        "liminika-store",
    ]
    .into_iter()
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
            if zero_dep_set.contains(pkg.name.as_str())
                || matches!(
                    pkg.name.as_str(),
                    "liminika-store" | "liminika-cli" | "liminika-llm"
                )
            {
                violations.push(format!(
                    "Lockfile dep gate: local crate `{}` unexpectedly has external source `{src}`",
                    pkg.name
                ));
            }
            continue;
        }

        seen_local.insert(pkg.name.as_str());
        if zero_dep_set.contains(pkg.name.as_str()) {
            for dep in &pkg.deps {
                if !zero_dep_set.contains(dep.as_str()) {
                    violations.push(format!(
                        "Lockfile zero-external-dep gate: `{}` depends on disallowed package `{dep}`",
                        pkg.name
                    ));
                }
            }
        } else if pkg.name == "liminika-store" {
            for dep in &pkg.deps {
                if !store_allowed_direct.contains(dep.as_str()) {
                    violations.push(format!(
                        "Lockfile store allowlist gate: `liminika-store` depends on disallowed `{dep}`"
                    ));
                }
            }
        } else if pkg.name == "liminika-cli" {
            for dep in &pkg.deps {
                if !cli_allowed_direct.contains(dep.as_str()) {
                    violations.push(format!(
                        "Lockfile cli allowlist gate: `liminika-cli` depends on disallowed `{dep}`"
                    ));
                }
            }
        } else if pkg.name == "liminika-llm" {
            for dep in &pkg.deps {
                if !llm_allowed_direct.contains(dep.as_str()) {
                    violations.push(format!(
                        "Lockfile adapter allowlist gate: `liminika-llm` depends on disallowed `{dep}`"
                    ));
                }
            }
        } else {
            violations.push(format!(
                "Lockfile dep gate: unexpected local package `{}`",
                pkg.name
            ));
        }
    }

    for &req in
        ZERO_EXTERNAL_DEP_PACKAGES
            .iter()
            .chain(&["liminika-store", "liminika-cli", "liminika-llm"])
    {
        if !seen_local.contains(req) {
            violations.push(format!(
                "Lockfile dep gate: missing required local package `{req}` in Cargo.lock"
            ));
        }
    }
    violations
}

/// Enforces unidirectional dependency edges across all 10 active workspace manifests and forbids
/// any `crates/*` crate from depending on or referencing `adapters/*` (`liminika-llm`) or any
/// non-FFI crate from depending on `liminika-ffi`.
pub fn check_dependency_dag(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    let rules: &[(&str, &[&str])] = &[
        ("crates/liminal/Cargo.toml", &[]),
        ("crates/kernel/Cargo.toml", &["liminika-liminal"]),
        (
            "crates/core/Cargo.toml",
            &["liminika-liminal", "liminika-kernel"],
        ),
        ("crates/spec/Cargo.toml", &[]),
        (
            "crates/host/Cargo.toml",
            &["liminika-liminal", "liminika-kernel", "liminika-core"],
        ),
        (
            "crates/store/Cargo.toml",
            &[
                "liminika-liminal",
                "liminika-kernel",
                "liminika-core",
                "liminika-spec",
                "liminika-host",
                "blake3",
                "ed25519-dalek",
                "getrandom",
                "sha2",
                "zeroize",
            ],
        ),
        (
            "crates/cli/Cargo.toml",
            &["liminika-spec", "liminika-host", "liminika-store"],
        ),
        (
            "crates/ffi/Cargo.toml",
            &["liminika-liminal", "liminika-kernel", "liminika-core"],
        ),
        (
            "adapters/llm/Cargo.toml",
            &[
                "liminika-liminal",
                "liminika-kernel",
                "liminika-core",
                "liminika-spec",
                "liminika-host",
                "liminika-store",
            ],
        ),
        ("xtask/Cargo.toml", &[]),
    ];

    for &(rel_manifest, allowed_deps) in rules {
        let full = repo_root.join(rel_manifest);
        let Ok(text) = fs::read_to_string(&full) else {
            violations.push(format!("DAG gate: missing manifest {rel_manifest}"));
            continue;
        };
        let deps = parse_manifest_deps(&text);
        let mut seen = BTreeSet::new();
        for (lineno, dep_name, _) in deps {
            if !allowed_deps.contains(&dep_name.as_str()) {
                violations.push(format!(
                    "DAG gate ({rel_manifest}:{lineno}): disallowed dependency `{dep_name}`"
                ));
            }
            seen.insert(dep_name);
        }
        for &req in allowed_deps {
            if !seen.contains(req) {
                violations.push(format!(
                    "DAG gate ({rel_manifest}): missing required dependency `{req}`"
                ));
            }
        }
    }

    let liminal_forbidden: &[&str] = &[
        "liminika_kernel",
        "liminika_core",
        "liminika_spec",
        "liminika_host",
        "liminika_store",
        "liminika_cli",
        "liminika_ffi",
        "liminika_llm",
        "std",
        "alloc",
    ];
    let kernel_forbidden: &[&str] = &[
        "liminika_core",
        "liminika_spec",
        "liminika_host",
        "liminika_store",
        "liminika_cli",
        "liminika_ffi",
        "liminika_llm",
        "std",
        "alloc",
    ];
    let core_forbidden: &[&str] = &[
        "liminika_spec",
        "liminika_host",
        "liminika_store",
        "liminika_cli",
        "liminika_ffi",
        "liminika_llm",
        "std",
        "alloc",
    ];
    let spec_forbidden: &[&str] = &[
        "liminika_liminal",
        "liminika_kernel",
        "liminika_core",
        "liminika_host",
        "liminika_store",
        "liminika_cli",
        "liminika_ffi",
        "liminika_llm",
    ];
    let host_forbidden: &[&str] = &[
        "liminika_spec",
        "liminika_store",
        "liminika_cli",
        "liminika_ffi",
        "liminika_llm",
    ];
    let store_forbidden: &[&str] = &["liminika_cli", "liminika_ffi", "liminika_llm"];
    let cli_forbidden: &[&str] = &["liminika_ffi", "liminika_llm"];
    let ffi_forbidden: &[&str] = &[
        "liminika_spec",
        "liminika_host",
        "liminika_store",
        "liminika_cli",
        "liminika_llm",
    ];
    let adapter_core_forbidden: &[&str] = &[
        "liminika_spec",
        "liminika_host",
        "liminika_store",
        "liminika_cli",
        "liminika_ffi",
    ];

    for (crate_dir, forbidden) in [
        ("crates/liminal", liminal_forbidden),
        ("crates/kernel", kernel_forbidden),
        ("crates/core", core_forbidden),
        ("crates/spec", spec_forbidden),
        ("crates/host", host_forbidden),
        ("crates/store", store_forbidden),
        ("crates/cli", cli_forbidden),
        ("crates/ffi", ffi_forbidden),
    ] {
        let src_dir = repo_root.join(crate_dir).join("src");
        if !src_dir.is_dir() {
            continue;
        }
        for rs_file in walk_rs_files(&src_dir) {
            if is_test_path(repo_root, &rs_file) {
                continue;
            }
            let rel = rel_posix(repo_root, &rs_file);
            let raw = fs::read_to_string(&rs_file).expect("read pure crate file");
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
        }
    }

    // Ensure non-runtime core modules inside `adapters/llm/src/` stay strictly isolated from
    // `liminika_host`, `liminika_store`, and `liminika_spec` (preserving `--no-default-features`),
    // and ensure `adapters/llm/src/lib.rs` gates runtime re-exports behind `#[cfg(feature="runtime")]`.
    let llm_src_dir = repo_root.join("adapters/llm/src");
    if llm_src_dir.is_dir() {
        for rs_file in walk_rs_files(&llm_src_dir) {
            if is_test_path(repo_root, &rs_file) {
                continue;
            }
            let rel = rel_posix(repo_root, &rs_file);
            if rel.starts_with("adapters/llm/src/runtime_bridge/") {
                continue;
            }
            let raw = fs::read_to_string(&rs_file).expect("read adapter core file");
            if rel == "adapters/llm/src/lib.rs" {
                violations.extend(scan_adapter_lib_feature_gates(&raw, &rel));
                continue;
            }
            let code = extract_non_test_code(&raw);
            for (offset, ident) in iter_idents(&code) {
                if adapter_core_forbidden.contains(&ident) {
                    let lineno = line_number_at(&code, offset);
                    violations.push(format!(
                        "Adapter feature-isolation gate: {rel}:{lineno}: `{ident}` is only \
                         allowed in `runtime_bridge/` and feature-gated `lib.rs`"
                    ));
                }
            }
        }
    }

    violations
}

fn is_cfg_feature_runtime_attr(text: &str) -> bool {
    let compact: String = text.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    compact == "#[cfg(feature=\"runtime\")]"
}

/// Verifies that every runtime-only item (`runtime_bridge`, `liminika_host`, `liminika_spec`,
/// `liminika_store`) in `adapters/llm/src/lib.rs` is guarded by a `#[cfg(feature = "runtime")]`
/// attribute (normalized across whitespace variants such as `#[cfg(feature="runtime")]`).
pub fn scan_adapter_lib_feature_gates(raw_source: &str, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let prod = blank_cfg_test_modules(raw_source);
    let no_comments = strip_comments_preserve_lines(&prod);
    let code = strip_literals_preserve_lines(&no_comments);
    let attr_lines: Vec<&str> = no_comments.lines().collect();

    for (offset, ident) in iter_idents(&code) {
        if !matches!(
            ident,
            "runtime_bridge" | "liminika_host" | "liminika_spec" | "liminika_store"
        ) {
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
            if is_cfg_feature_runtime_attr(line) {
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
                 must be guarded by `#[cfg(feature = \"runtime\")]`"
            ));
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
            if next_ident == "fs" {
                let lineno = line_number_at(&code, offset);
                violations.push(format!(
                    "Zero-fs gate: {rel_path}:{lineno}: `std::fs` is forbidden in `{crate_dir}` \
                     (must remain pure in-memory / WASM-compatible)"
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
                if group_ident == "fs" {
                    let lineno = line_number_at(&code, group_start + rel_off);
                    violations.push(format!(
                        "Zero-fs gate: {rel_path}:{lineno}: braced `std::{{...fs...}}` import is \
                         forbidden in `{crate_dir}` (must remain pure in-memory / WASM-compatible)"
                    ));
                }
            }
        }
    }

    violations
}

/// Verifies that `ZERO_FS_CRATES` (`crates/spec` and `crates/host`) never import or reference
/// `std::fs` anywhere across `src/` OR `tests/` (including `#[cfg(test)]`).
pub fn check_zero_fs_crates(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    for &crate_dir in ZERO_FS_CRATES {
        let root = repo_root.join(crate_dir);
        if !root.is_dir() {
            continue;
        }
        for rs_file in walk_rs_files(&root) {
            let rel = rel_posix(repo_root, &rs_file);
            let raw = fs::read_to_string(&rs_file).expect("read zero-fs crate file");
            violations.extend(scan_disallowed_std_fs_in_source(&raw, &rel, crate_dir));
        }
    }
    violations
}
