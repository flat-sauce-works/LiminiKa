// name: xtask/src/gates.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Workspace 3-tier architecture, unidirectional 10-crate DAG, zero-float,
//! zero-`std::fs` (`crates/spec`, `crates/host`), domain-agnostic vocabulary across all
//! `crates/*`, single-ledger `invariants.rs` magic-number prohibition, pure LUT isolation,
//! unconditional `#![forbid(unsafe_code)]` across all 9 non-FFI crates, audited FFI boundary gate
//! on `crates/ffi`, clearance grant confinement, and file-hygiene gates.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::scanner::{
    blank_cfg_test_modules, extract_non_test_code, is_ident_cont, is_test_path, iter_idents,
    line_number_at, read_ident, rel_posix, skip_ws, split_ident_tokens,
    strip_attributes_preserve_lines, strip_cfg_test_tail, strip_comments_preserve_lines,
    strip_literals_preserve_lines, walk_rs_files,
};

/// Active workspace crate directories subject to `xtask --check` (10 crates).
pub const ACTIVE_CRATES: &[&str] = &[
    "crates/liminal",
    "crates/kernel",
    "crates/core",
    "crates/spec",
    "crates/host",
    "crates/store",
    "crates/cli",
    "crates/ffi",
    "adapters/llm",
    "xtask",
];

/// Pure `#![no_std]` / zero-float / domain-agnostic / single-ledger crates (`Lv.0`..`Lv.2`).
pub const PURE_NO_STD_CRATES: &[&str] = &["crates/liminal", "crates/kernel", "crates/core"];

/// Structure-only declarative `.lmnk` specification parser crates (`std`, zero `unsafe`, zero float,
/// zero external deps, zero `std::fs`, WASM-compatible, domain-agnostic vocabulary).
pub const SPEC_CRATES: &[&str] = &["crates/spec"];

/// Pure in-memory domain-agnostic host runtime crates (`std`, zero `unsafe`, zero external deps,
/// zero `std::fs`, WASM-compatible, domain-agnostic vocabulary).
pub const HOST_CRATES: &[&str] = &["crates/host"];

/// Cold-path persistence & cryptography crates (`std`, zero `unsafe`, audited crypto allowlist
/// only, domain-agnostic vocabulary).
pub const STORE_CRATES: &[&str] = &["crates/store"];

/// Thin core-runtime CLI dispatcher crates (`std`, zero `unsafe`, zero direct ext deps, zero adapter
/// deps, domain-agnostic vocabulary).
pub const CLI_CRATES: &[&str] = &["crates/cli"];

/// Isolated pure-kernel C-ABI boundary crates (`std`, `#![deny(unsafe_code)]`,
/// `#![deny(unsafe_op_in_unsafe_fn)]`, mandatory `// SAFETY:` comments, `0 c_void`, `0 float`,
/// `0 ext deps`, domain-agnostic vocabulary).
pub const FFI_BOUNDARY_CRATES: &[&str] = &["crates/ffi"];

/// Official upper-tier domain adapter crates (`std`, zero `unsafe`, zero direct external deps).
pub const ADAPTER_CRATES: &[&str] = &["adapters/llm"];

/// `std` crates forbidden from importing or calling `std::fs` anywhere (including tests).
pub const ZERO_FS_CRATES: &[&str] = &["crates/spec", "crates/host"];

/// Crates requiring `#![forbid(unsafe_code)]` unconditionally.
pub const FORBID_UNSAFE_CRATES: &[&str] = &[
    "crates/liminal",
    "crates/kernel",
    "crates/core",
    "crates/spec",
    "crates/host",
    "crates/store",
    "crates/cli",
    "adapters/llm",
];

/// Workspace crates required to maintain strictly zero external dependencies in `Cargo.lock`.
pub const ZERO_EXTERNAL_DEP_PACKAGES: &[&str] = &[
    "liminika-liminal",
    "liminika-kernel",
    "liminika-core",
    "liminika-spec",
    "liminika-host",
    "liminika-ffi",
    "xtask",
];

/// Audited permissive external cryptographic crates permitted exclusively in `liminika-store`.
pub const ALLOWED_STORE_EXTERNAL_DEPS: &[&str] =
    &["blake3", "ed25519-dalek", "getrandom", "sha2", "zeroize"];

/// Canonical path of the auto-generated workspace architecture map checked for staleness.
pub const ARCHITECTURE_MAP_REL_PATH: &str = "docs/architecture/ARCHITECTURE_MAP.md";

/// Files permitted to define or call `Clearance::mint_verified` in production code (`Lv.0` axiom
/// definition and `Lv.1` seam resolution gate only).
pub const ALLOWED_CLEARANCE_GRANT_FILES: &[&str] =
    &["crates/liminal/src/axiom.rs", "crates/kernel/src/seam.rs"];

/// Pure mathematical lookup-table files allowed to construct numeric tables while strictly
/// forbidding any `fn` definitions, floats, or `unsafe` blocks.
pub const ALLOWED_PURE_LUT_FILES: &[&str] = &["crates/core/src/crc32_lut.rs"];

const MAX_PROD_LOC_PER_FILE: usize = 2000;
const MAX_LINE_COLS: usize = 120;

const PRIMITIVE_NUMERIC_TYPES: &[&str] = &[
    "u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32", "i64", "i128", "isize", "f32",
    "f64",
];

const INTEGER_SUFFIXES: &[&str] = &[
    "u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32", "i64", "i128", "isize",
];

const GLOBAL_BANNED_WORDS: &[&str] = &[
    "gold",
    "moe",
    "hallucination",
    "hallucinations",
    "paranoia",
    "pheromone",
    "pheromones",
];

const LLM_BANNED_WORDS: &[&str] = &[
    "token",
    "tokens",
    "tokenizer",
    "tokenizers",
    "prompt",
    "prompts",
    "logit",
    "logits",
    "rope",
    "rotary",
    "persona",
    "personas",
    "vocab",
    "gguf",
    "safetensors",
    "candle",
    "llm",
    "llms",
    "attention",
    "transformer",
    "embedding",
    "embeddings",
    "cka",
    "rank1",
];

const BANNED_COMPOUND_SUBSTRINGS: &[&str] =
    &["kv_cache", "head_dim", "meta-os", "meta_os", "self_ref"];

fn parse_manifest_deps(manifest_text: &str) -> Vec<(usize, String, String)> {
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
///   and `xtask` have strictly zero direct or transitive external dependencies.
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
            if is_test_path(&rs_file) {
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
    // `liminika_host`, `liminika_store`, and `liminika_spec` (preserving `--no-default-features`).
    let llm_src_dir = repo_root.join("adapters/llm/src");
    if llm_src_dir.is_dir() {
        for rs_file in walk_rs_files(&llm_src_dir) {
            if is_test_path(&rs_file) {
                continue;
            }
            let rel = rel_posix(repo_root, &rs_file);
            let is_runtime_bridge = rel == "adapters/llm/src/lib.rs"
                || rel == "adapters/llm/src/runtime_bridge.rs"
                || rel.starts_with("adapters/llm/src/runtime_bridge/");
            if is_runtime_bridge {
                continue;
            }
            let raw = fs::read_to_string(&rs_file).expect("read adapter core file");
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
            let no_comments = strip_comments_preserve_lines(&raw);
            let code = strip_literals_preserve_lines(&no_comments);
            for (idx, line) in code.lines().enumerate() {
                if line.contains("std::fs") {
                    violations.push(format!(
                        "Zero-fs gate: {rel}:{}: `std::fs` is forbidden in `{crate_dir}` \
                         (must remain pure in-memory / WASM-compatible)",
                        idx + 1
                    ));
                }
            }
        }
    }
    violations
}

/// Checks `#![no_std]`, `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`, and single
/// `invariants.rs` ledger presence across `crates/liminal`, `crates/kernel`, and `crates/core`
/// (plus `#![forbid(unsafe_code)]` on `xtask/src/main.rs`).
pub fn check_pure_crate_attributes_and_ledgers(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    for &crate_dir in PURE_NO_STD_CRATES {
        let lib_rs = repo_root.join(crate_dir).join("src/lib.rs");
        let rel_lib = rel_posix(repo_root, &lib_rs);
        let unsafe_attr = if FORBID_UNSAFE_CRATES.contains(&crate_dir) {
            "#![forbid(unsafe_code)]"
        } else {
            "#![deny(unsafe_code)]"
        };
        match fs::read_to_string(&lib_rs) {
            Ok(raw) => {
                for req in ["#![no_std]", unsafe_attr, "#![deny(missing_docs)]"] {
                    if !raw.contains(req) {
                        violations.push(format!(
                            "Purity gate: {rel_lib}: missing mandatory crate attribute `{req}`"
                        ));
                    }
                }
            }
            Err(_) => {
                violations.push(format!("Purity gate: missing {rel_lib}"));
            }
        }

        let inv_rs = repo_root.join(crate_dir).join("src/invariants.rs");
        if !inv_rs.is_file() {
            violations.push(format!(
                "Invariants ledger gate: missing single ledger `{crate_dir}/src/invariants.rs`"
            ));
        }
        let legacy_consts = repo_root.join(crate_dir).join("src/constants.rs");
        if legacy_consts.exists() {
            violations.push(format!(
                "Invariants ledger gate: retired `{crate_dir}/src/constants.rs` must be merged \
                 into `invariants.rs`"
            ));
        }
    }
    for &crate_dir in SPEC_CRATES
        .iter()
        .chain(HOST_CRATES.iter())
        .chain(STORE_CRATES.iter())
        .chain(ADAPTER_CRATES.iter())
        .chain(CLI_CRATES.iter())
    {
        let lib_rs = repo_root.join(crate_dir).join("src/lib.rs");
        let rel_lib = rel_posix(repo_root, &lib_rs);
        match fs::read_to_string(&lib_rs) {
            Ok(raw) => {
                for req in ["#![forbid(unsafe_code)]", "#![deny(missing_docs)]"] {
                    if !raw.contains(req) {
                        violations.push(format!(
                            "Lv.3 purity gate: {rel_lib}: missing mandatory attribute `{req}`"
                        ));
                    }
                }
            }
            Err(_) => {
                violations.push(format!("Lv.3 purity gate: missing {rel_lib}"));
            }
        }
    }
    for &crate_dir in CLI_CRATES {
        let main_rs = repo_root.join(crate_dir).join("src/main.rs");
        let rel_main = rel_posix(repo_root, &main_rs);
        match fs::read_to_string(&main_rs) {
            Ok(raw) => {
                for req in ["#![forbid(unsafe_code)]", "#![deny(missing_docs)]"] {
                    if !raw.contains(req) {
                        violations.push(format!(
                            "Lv.3 CLI purity gate: {rel_main}: missing mandatory attribute `{req}`"
                        ));
                    }
                }
            }
            Err(_) => {
                violations.push(format!("Lv.3 CLI purity gate: missing {rel_main}"));
            }
        }
    }
    for &crate_dir in FFI_BOUNDARY_CRATES {
        let lib_rs = repo_root.join(crate_dir).join("src/lib.rs");
        let rel_lib = rel_posix(repo_root, &lib_rs);
        match fs::read_to_string(&lib_rs) {
            Ok(raw) => {
                for req in [
                    "#![deny(unsafe_code)]",
                    "#![deny(unsafe_op_in_unsafe_fn)]",
                    "#![deny(missing_docs)]",
                    "catch_unwind",
                ] {
                    if !raw.contains(req) {
                        violations.push(format!(
                            "FFI boundary gate: {rel_lib}: missing mandatory guard `{req}`"
                        ));
                    }
                }
            }
            Err(_) => {
                violations.push(format!("FFI boundary gate: missing {rel_lib}"));
            }
        }
    }
    let xtask_main = repo_root.join("xtask/src/main.rs");
    match fs::read_to_string(&xtask_main) {
        Ok(raw) if !raw.contains("#![forbid(unsafe_code)]") => {
            violations.push(
                "Purity gate: xtask/src/main.rs: missing mandatory `#![forbid(unsafe_code)]`"
                    .to_string(),
            );
        }
        Err(_) => {
            violations.push("Purity gate: missing xtask/src/main.rs".to_string());
        }
        _ => {}
    }
    violations
}

/// Scans non-test source inside any `forbid(unsafe_code)` crate and rejects any `unsafe` keyword
/// or `allow(unsafe_code)` override.
pub fn scan_disallowed_unsafe_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code_only = extract_non_test_code(raw_source);
    let mut violations = Vec::new();
    for (offset, ident) in iter_idents(&code_only) {
        if ident == "unsafe" {
            let lineno = line_number_at(&code_only, offset);
            violations.push(format!(
                "Unsafe prohibition gate: {rel_path}:{lineno}: `unsafe` is forbidden across all \
                 non-FFI workspace crates"
            ));
        }
        if ident == "unsafe_code" {
            let before = code_only[..offset].trim_end();
            let before_paren = before.strip_suffix('(').unwrap_or(before).trim_end();
            if before_paren.ends_with("allow") {
                let lineno = line_number_at(&code_only, offset);
                violations.push(format!(
                    "Unsafe prohibition gate: {rel_path}:{lineno}: `allow(unsafe_code)` is \
                     forbidden across all non-FFI workspace crates"
                ));
            }
        }
    }
    violations
}

/// Audits production source inside `FFI_BOUNDARY_CRATES` (`crates/ffi`):
/// - Enforces zero floats (`f32`/`f64`), zero `c_void`, zero `#![allow(unsafe_code)]`, and zero
///   `#[allow(clippy::...)]`.
/// - Enforces an immediately preceding `// SAFETY:` comment before every `unsafe { ... }` block.
pub fn scan_ffi_boundary_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let code_only = extract_non_test_code(raw_source);
    let code_no_attrs = strip_attributes_preserve_lines(&code_only);
    violations.extend(scan_float_usage_in_source(&code_no_attrs, rel_path));

    for (offset, ident) in iter_idents(&code_only) {
        if ident == "c_void" {
            let lineno = line_number_at(&code_only, offset);
            violations.push(format!(
                "FFI boundary gate: {rel_path}:{lineno}: `c_void` is forbidden (use strongly \
                 typed pointers)"
            ));
        }
    }

    let prod_text = blank_cfg_test_modules(raw_source);
    let lines: Vec<&str> = prod_text.lines().collect();
    for (idx, line) in lines.iter().enumerate() {
        let lineno = idx + 1;
        let trimmed = line.trim();
        if trimmed.contains("#![allow(unsafe_code)]") {
            violations.push(format!(
                "FFI boundary gate: {rel_path}:{lineno}: crate-wide `#![allow(unsafe_code)]` is \
                 forbidden (scope `#[allow(unsafe_code)]` to audited boundary items)"
            ));
        }
        if trimmed.contains("allow(clippy::") {
            violations.push(format!(
                "FFI boundary gate: {rel_path}:{lineno}: `allow(clippy::...)` is forbidden"
            ));
        }
        let code_line = line.split("//").next().unwrap_or("");
        if code_line.contains("unsafe {") {
            let mut has_safety = false;
            let mut back = idx;
            let mut checked = 0usize;
            while back > 0 && checked < 6 {
                back -= 1;
                let prev = lines[back].trim();
                if prev.contains("SAFETY:") {
                    has_safety = true;
                    break;
                }
                if prev.is_empty()
                    || prev.starts_with("//")
                    || prev.starts_with("#[")
                    || prev.ends_with("match")
                    || prev.ends_with('=')
                {
                    checked += 1;
                    continue;
                }
                break;
            }
            if !has_safety {
                violations.push(format!(
                    "FFI boundary gate: {rel_path}:{lineno}: `unsafe {{ ... }}` block requires \
                     an immediately preceding `// SAFETY:` justification comment"
                ));
            }
        }
    }
    violations
}

/// Confines production calls to `Clearance::mint_verified` strictly to
/// `ALLOWED_CLEARANCE_GRANT_FILES` so downstream modules cannot bypass seam verification.
pub fn scan_disallowed_clearance_grant_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code_only = extract_non_test_code(raw_source);
    let mut violations = Vec::new();
    for (offset, ident) in iter_idents(&code_only) {
        if ident == "mint_verified" {
            let lineno = line_number_at(&code_only, offset);
            violations.push(format!(
                "Clearance confinement gate: {rel_path}:{lineno}: `mint_verified` is confined to \
                 `crates/liminal/src/axiom.rs` and `crates/kernel/src/seam.rs`"
            ));
        }
    }
    violations
}

/// Verifies a pure mathematical LUT file (`crc32_lut.rs`):
/// - Forbids any `fn` declarations in non-test code (zero executable logic leakage)
/// - Enforces zero float types/literals and zero `unsafe`
/// - Requires `///` rationale doc comments on every `const` table item.
pub fn scan_pure_lut_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let mut violations = scan_invariants_ledger_source(raw_source, rel_path);
    violations.extend(scan_disallowed_unsafe_in_source(raw_source, rel_path));

    let code_only = extract_non_test_code(raw_source);
    let code_no_attrs = strip_attributes_preserve_lines(&code_only);
    for (offset, ident) in iter_idents(&code_no_attrs) {
        if ident == "fn" {
            let lineno = line_number_at(&code_no_attrs, offset);
            violations.push(format!(
                "Pure LUT gate: {rel_path}:{lineno}: `fn` definitions are forbidden inside pure \
                 LUT files (move logic into an implementation module)"
            ));
        }
    }
    violations
}

/// Scans stripped Rust code for float types (`f32`/`f64`) or float literals (`1.0`, `1e3`, etc.).
pub fn scan_float_usage_in_source(code_no_attrs: &str, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for (offset, ident) in iter_idents(code_no_attrs) {
        if matches!(ident, "f32" | "f64") {
            let lineno = line_number_at(code_no_attrs, offset);
            violations.push(format!(
                "Zero-float gate: {rel_path}:{lineno}: disallowed float type `{ident}`"
            ));
        }
    }
    let bytes = code_no_attrs.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        if bytes[i].is_ascii_digit() && (i == 0 || !is_ident_cont(bytes[i - 1])) {
            let (end, is_float, tok) = parse_numeric_token(code_no_attrs, i);
            if is_float {
                let lineno = line_number_at(code_no_attrs, i);
                violations.push(format!(
                    "Zero-float gate: {rel_path}:{lineno}: disallowed float literal `{tok}`"
                ));
            }
            i = end;
            continue;
        }
        i += 1;
    }
    violations
}

fn parse_numeric_token(text: &str, start: usize) -> (usize, bool, &str) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = start;
    let mut is_float = false;

    if i + 1 < n
        && bytes[i] == b'0'
        && matches!(bytes[i + 1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
    {
        i += 2;
        while i < n && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
            i += 1;
        }
        while i < n && is_ident_cont(bytes[i]) {
            i += 1;
        }
        return (i, false, &text[start..i]);
    }

    while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
        i += 1;
    }

    if i + 1 < n && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
        is_float = true;
        i += 1;
        while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
    }

    if i < n && matches!(bytes[i], b'e' | b'E') {
        let mut exp_i = i + 1;
        if exp_i < n && matches!(bytes[exp_i], b'+' | b'-') {
            exp_i += 1;
        }
        if exp_i < n && bytes[exp_i].is_ascii_digit() {
            is_float = true;
            i = exp_i;
            while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
        }
    }

    let suffix_start = i;
    while i < n && is_ident_cont(bytes[i]) {
        i += 1;
    }
    let suffix = &text[suffix_start..i];
    if matches!(suffix, "f32" | "f64") {
        is_float = true;
    }

    (i, is_float, &text[start..i])
}

fn eval_integer_literal(raw_tok: &str) -> Option<u128> {
    let mut body = raw_tok;
    for suf in INTEGER_SUFFIXES {
        if let Some(stripped) = body.strip_suffix(suf)
            && !stripped.is_empty()
        {
            body = stripped;
            break;
        }
    }
    let (radix, digits) =
        if let Some(rest) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
            (16, rest)
        } else if let Some(rest) = body.strip_prefix("0b").or_else(|| body.strip_prefix("0B")) {
            (2, rest)
        } else if let Some(rest) = body.strip_prefix("0o").or_else(|| body.strip_prefix("0O")) {
            (8, rest)
        } else {
            (10, body)
        };
    let cleaned: String = digits.chars().filter(|&c| c != '_').collect();
    if cleaned.is_empty() {
        return None;
    }
    u128::from_str_radix(&cleaned, radix).ok()
}

/// Scans stripped attribute-free production code outside `invariants.rs` for:
/// 1. Numeric `const` definitions (except const generic parameters `<const N: usize>`), and
/// 2. Raw numeric literals `>= 2` (allowing mathematical identity elements `0` and `1`).
pub fn scan_magic_numbers_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code_only = extract_non_test_code(raw_source);
    let code_no_attrs = strip_attributes_preserve_lines(&code_only);
    let mut violations = scan_float_usage_in_source(&code_no_attrs, rel_path);

    let bytes = code_no_attrs.as_bytes();
    let n = bytes.len();

    // 1. Reject numeric `const` item definitions outside `invariants.rs` (skip `<const N: usize>`).
    for (offset, ident) in iter_idents(&code_no_attrs) {
        if ident != "const" {
            continue;
        }
        // Skip const generic parameter lists (`<const N: usize>` or `, const N: usize>`).
        let before_trimmed = code_no_attrs[..offset].trim_end();
        if before_trimmed.ends_with('<') || before_trimmed.ends_with(',') {
            continue;
        }
        let ws1 = skip_ws(bytes, offset + ident.len());
        let Some((next_word, after_name)) = read_ident(&code_no_attrs, ws1) else {
            continue;
        };
        if matches!(next_word, "fn" | "unsafe" | "_") {
            continue;
        }
        let ws2 = skip_ws(bytes, after_name);
        if ws2 >= n || bytes[ws2] != b':' {
            continue;
        }
        let type_start = skip_ws(bytes, ws2 + 1);
        let mut type_end = type_start;
        while type_end < n && !matches!(bytes[type_end], b'=' | b';' | b'>' | b',') {
            type_end += 1;
        }
        // Must actually be a `const NAME: TYPE = ...;` item (ends at `=` or `;`, not `>` or `,`).
        if type_end >= n || !matches!(bytes[type_end], b'=' | b';') {
            continue;
        }
        let type_slice = &code_no_attrs[type_start..type_end];
        let is_numeric_const = iter_idents(type_slice)
            .iter()
            .any(|&(_, ty_tok)| PRIMITIVE_NUMERIC_TYPES.contains(&ty_tok));
        if is_numeric_const {
            let lineno = line_number_at(&code_no_attrs, offset);
            violations.push(format!(
                "Invariants ledger gate (numeric const outside invariants.rs): \
                 {rel_path}:{lineno}: `const {next_word}: {}`",
                type_slice.trim()
            ));
        }
    }

    // 2. Reject any raw integer literal >= 2 outside `invariants.rs` (0 and 1 are allowed).
    let mut i = 0;
    while i < n {
        if bytes[i].is_ascii_digit() && (i == 0 || !is_ident_cont(bytes[i - 1])) {
            let (end, is_float, tok) = parse_numeric_token(&code_no_attrs, i);
            if !is_float {
                let allowed_identity = matches!(eval_integer_literal(tok), Some(0 | 1));
                if !allowed_identity {
                    let lineno = line_number_at(&code_no_attrs, i);
                    violations.push(format!(
                        "Magic-number gate: {rel_path}:{lineno}: raw numeric literal `{tok}` \
                         outside invariants.rs (define a documented invariant instead)"
                    ));
                }
            }
            i = end;
            continue;
        }
        i += 1;
    }

    violations
}

/// Verifies every `const` item in `invariants.rs` (or a pure LUT file) carries an immediately
/// preceding `///` rationale doc comment and zero float tokens.
pub fn scan_invariants_ledger_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code_only = extract_non_test_code(raw_source);
    let code_no_attrs = strip_attributes_preserve_lines(&code_only);
    let mut violations = scan_float_usage_in_source(&code_no_attrs, rel_path);

    let all_lines: Vec<&str> = raw_source.lines().collect();
    let prod_lines = strip_cfg_test_tail(&all_lines);

    for (pos, &(lineno, raw_line)) in prod_lines.iter().enumerate() {
        let trimmed = raw_line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        let rest = if let Some(after_pub) = trimmed.strip_prefix("pub") {
            let after_ws = after_pub.trim_start();
            if let Some(after_lp) = after_ws.strip_prefix('(') {
                if let Some(rp) = after_lp.find(')') {
                    after_lp[rp + 1..].trim_start()
                } else {
                    trimmed
                }
            } else if after_pub.len() != after_ws.len() {
                after_ws
            } else {
                trimmed
            }
        } else {
            trimmed
        };

        let Some(after_const) = rest.strip_prefix("const") else {
            continue;
        };
        if after_const
            .as_bytes()
            .first()
            .is_none_or(|b| !b.is_ascii_whitespace())
        {
            continue;
        }
        let after_ws = after_const.trim_start();
        let Some((name, _)) = read_ident(after_ws, 0) else {
            continue;
        };
        if matches!(name, "fn" | "unsafe" | "_") {
            continue;
        }

        let mut has_doc = false;
        let mut back = pos;
        while back > 0 {
            back -= 1;
            let prev = prod_lines[back].1.trim();
            if prev.starts_with("#[") {
                continue;
            }
            if prev.starts_with("///") && prev.trim_start_matches('/').trim().len() >= 4 {
                has_doc = true;
            }
            break;
        }
        if !has_doc {
            violations.push(format!(
                "Invariants ledger gate: {rel_path}:{lineno}: `const {name}` lacks a `///` \
                 rationale doc comment"
            ));
        }
    }

    violations
}

/// Rejects any `crate::host` import or reference inside `adapters/llm/src/` core modules so
/// `--no-default-features` math/prebake stays strictly isolated from host/store substrate.
pub fn scan_llm_host_isolation_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let code_only = extract_non_test_code(raw_source);
    let mut violations = Vec::new();
    for (idx, line) in code_only.lines().enumerate() {
        if line.contains("crate::host") {
            violations.push(format!(
                "Adapter isolation gate: {rel_path}:{}: `crate::host` is forbidden inside `llm/`",
                idx + 1
            ));
        }
    }
    violations
}

/// Scans non-test source in `ADAPTER_CRATES` for global banned terms (while allowing legitimate
/// LLM domain terminology inside `adapters/llm/src/`).
pub fn scan_adapter_vocabulary_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let prod_text = blank_cfg_test_modules(raw_source);
    let mut violations = Vec::new();

    for (idx, line) in prod_text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let lineno = idx + 1;
        let lower = line.to_ascii_lowercase();
        for &compound in &["meta-os", "meta_os", "self_ref"] {
            if lower.contains(compound) {
                violations.push(format!(
                    "Vocabulary gate: {rel_path}:{lineno}: disallowed term `{compound}`"
                ));
            }
        }

        let bytes = line.as_bytes();
        let n = bytes.len();
        let mut i = 0;
        while i < n {
            if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
                let start = i;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let word = &line[start..i];
                let lower_word = word.to_ascii_lowercase();
                let sub_words = split_ident_tokens(word);
                for sub in &sub_words {
                    if GLOBAL_BANNED_WORDS.contains(&sub.as_str()) {
                        violations.push(format!(
                            "Vocabulary gate: {rel_path}:{lineno}: disallowed word `{sub}` in \
                             `{word}`"
                        ));
                    } else if matches!(sub.as_str(), "field" | "fields")
                        && !lower_word.contains("bitfield")
                        && !lower.contains("phase field")
                    {
                        violations.push(format!(
                            "Vocabulary gate: {rel_path}:{lineno}: disallowed spatial term \
                             `{sub}` in `{word}` (use `space` or `member`)"
                        ));
                    }
                }
            } else {
                i += 1;
            }
        }
    }

    violations
}

/// Scans non-test source (including doc and line comments) in pure core crates for forbidden
/// global vocabulary and domain-leaking LLM terminology.
pub fn scan_pure_vocabulary_in_source(raw_source: &str, rel_path: &str) -> Vec<String> {
    let prod_text = blank_cfg_test_modules(raw_source);
    let mut violations = Vec::new();

    for (idx, line) in prod_text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let lineno = idx + 1;
        let lower = line.to_ascii_lowercase();
        for &compound in BANNED_COMPOUND_SUBSTRINGS {
            if lower.contains(compound) {
                violations.push(format!(
                    "Vocabulary gate: {rel_path}:{lineno}: disallowed term `{compound}`"
                ));
            }
        }

        let bytes = line.as_bytes();
        let n = bytes.len();
        let mut i = 0;
        while i < n {
            if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
                let start = i;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let word = &line[start..i];
                let lower_word = word.to_ascii_lowercase();
                let sub_words = split_ident_tokens(word);
                for sub in &sub_words {
                    if GLOBAL_BANNED_WORDS.contains(&sub.as_str()) {
                        violations.push(format!(
                            "Vocabulary gate: {rel_path}:{lineno}: disallowed word `{sub}` in `{word}`"
                        ));
                    } else if LLM_BANNED_WORDS.contains(&sub.as_str()) {
                        violations.push(format!(
                            "Domain-agnostic gate: {rel_path}:{lineno}: disallowed LLM word `{sub}` \
                             in `{word}`"
                        ));
                    } else if matches!(sub.as_str(), "field" | "fields")
                        && !lower_word.contains("bitfield")
                        && !lower.contains("phase field")
                    {
                        violations.push(format!(
                            "Vocabulary gate: {rel_path}:{lineno}: disallowed spatial term \
                             `{sub}` in `{word}` (use `space` or `member`)"
                        ));
                    }
                }
            } else {
                i += 1;
            }
        }
    }

    violations
}

/// Returns `true` when `ch` falls in the disallowed raw CJK / Kana / Hangul / fullwidth ranges.
#[inline]
pub fn is_disallowed_raw_cjk_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{3000}'..='\u{30FF}'
            | '\u{31F0}'..='\u{31FF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{AC00}'..='\u{D7AF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{FF00}'..='\u{FFEF}'
    )
}

/// Scans `text` for raw CJK / Kana / Hangul / fullwidth characters.
pub fn scan_raw_cjk_in_source(text: &str, rel_path: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if let Some((col_idx, ch)) = line
            .chars()
            .enumerate()
            .find(|&(_, c)| is_disallowed_raw_cjk_char(c))
        {
            violations.push(format!(
                "Raw CJK/fullwidth char (U+{:04X}): {rel_path}:{}:{}",
                ch as u32,
                idx + 1,
                col_idx + 1,
            ));
        }
    }
    violations
}

/// Enforces LF, two-line SPDX header, `<= 120` columns, zero raw CJK, `< 2,000` prod LOC,
/// single-ledger `invariants.rs` magic-number prohibition, pure LUT isolation, `unsafe` leaf
/// isolation, and domain-agnostic vocabulary across active workspace crates.
pub fn check_active_sources(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();

    for &crate_dir in ACTIVE_CRATES {
        let is_pure = PURE_NO_STD_CRATES.contains(&crate_dir);
        let is_spec = SPEC_CRATES.contains(&crate_dir);
        let is_host = HOST_CRATES.contains(&crate_dir);
        let is_store = STORE_CRATES.contains(&crate_dir);
        let is_adapter = ADAPTER_CRATES.contains(&crate_dir);
        let is_cli = CLI_CRATES.contains(&crate_dir);
        let is_ffi = FFI_BOUNDARY_CRATES.contains(&crate_dir);
        let crate_root = repo_root.join(crate_dir);
        if !crate_root.is_dir() {
            violations.push(format!("Active crate gate: missing directory {crate_dir}"));
            continue;
        }

        for rs_file in walk_rs_files(&crate_root) {
            let rel = rel_posix(repo_root, &rs_file);
            let raw = fs::read_to_string(&rs_file).expect("read active workspace rs file");

            if raw.contains('\r') {
                violations.push(format!("Hygiene gate (LF): {rel}: contains CR (`\\r`)"));
            }

            let lines: Vec<&str> = raw.lines().collect();
            let expected_l1 = format!("// name: {rel}");
            let expected_l2 = "// SPDX-License-Identifier: MIT OR Apache-2.0";
            if lines.first().copied() != Some(expected_l1.as_str()) {
                violations.push(format!(
                    "Hygiene gate (header): {rel}:1: expected `{expected_l1}`"
                ));
            }
            if lines.get(1).copied() != Some(expected_l2) {
                violations.push(format!(
                    "Hygiene gate (SPDX): {rel}:2: expected `{expected_l2}`"
                ));
            }

            violations.extend(scan_raw_cjk_in_source(&raw, &rel));

            for (idx, line) in lines.iter().enumerate() {
                let col_len = line.chars().count();
                if col_len > MAX_LINE_COLS {
                    violations.push(format!(
                        "Hygiene gate (width > {MAX_LINE_COLS}): {rel}:{}: {col_len} chars",
                        idx + 1
                    ));
                }
            }

            if is_test_path(&rs_file) {
                continue;
            }

            let prod_loc = strip_cfg_test_tail(&lines).len();
            if prod_loc >= MAX_PROD_LOC_PER_FILE {
                violations.push(format!(
                    "Prod LOC ceiling (>= {MAX_PROD_LOC_PER_FILE}): {rel}: {prod_loc} prod LOC"
                ));
            }

            if is_pure {
                let file_name = rs_file.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if file_name == "invariants.rs" {
                    violations.extend(scan_invariants_ledger_source(&raw, &rel));
                } else if ALLOWED_PURE_LUT_FILES.contains(&rel.as_str()) {
                    violations.extend(scan_pure_lut_source(&raw, &rel));
                } else {
                    violations.extend(scan_magic_numbers_in_source(&raw, &rel));
                }
                violations.extend(scan_disallowed_unsafe_in_source(&raw, &rel));
                if !ALLOWED_CLEARANCE_GRANT_FILES.contains(&rel.as_str()) {
                    violations.extend(scan_disallowed_clearance_grant_in_source(&raw, &rel));
                }
                violations.extend(scan_pure_vocabulary_in_source(&raw, &rel));
            } else if is_spec {
                let code_only = extract_non_test_code(&raw);
                let code_no_attrs = strip_attributes_preserve_lines(&code_only);
                violations.extend(scan_float_usage_in_source(&code_no_attrs, &rel));
                violations.extend(scan_disallowed_unsafe_in_source(&raw, &rel));
                violations.extend(scan_disallowed_clearance_grant_in_source(&raw, &rel));
                violations.extend(scan_pure_vocabulary_in_source(&raw, &rel));
            } else if is_host || is_store || is_cli {
                violations.extend(scan_disallowed_unsafe_in_source(&raw, &rel));
                violations.extend(scan_disallowed_clearance_grant_in_source(&raw, &rel));
                violations.extend(scan_pure_vocabulary_in_source(&raw, &rel));
            } else if is_ffi {
                violations.extend(scan_ffi_boundary_source(&raw, &rel));
                violations.extend(scan_disallowed_clearance_grant_in_source(&raw, &rel));
                violations.extend(scan_pure_vocabulary_in_source(&raw, &rel));
            } else if is_adapter {
                violations.extend(scan_disallowed_unsafe_in_source(&raw, &rel));
                violations.extend(scan_disallowed_clearance_grant_in_source(&raw, &rel));
                violations.extend(scan_adapter_vocabulary_in_source(&raw, &rel));
                let is_runtime_bridge = rel == "adapters/llm/src/lib.rs"
                    || rel == "adapters/llm/src/runtime_bridge.rs"
                    || rel.starts_with("adapters/llm/src/runtime_bridge/");
                if !is_runtime_bridge {
                    violations.extend(scan_llm_host_isolation_in_source(&raw, &rel));
                }
            }
        }
    }

    violations
}

/// Runs the full verification suite across all 10 active workspace crates (`crates/{liminal,
/// kernel,core,spec,host,store,cli,ffi}`, `adapters/llm`, `xtask`) and checks
/// `docs/architecture/ARCHITECTURE_MAP.md` freshness.
pub fn run_checks(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    violations.extend(check_lockfile_per_crate_dep_policy(repo_root));
    violations.extend(check_dependency_dag(repo_root));
    violations.extend(check_zero_fs_crates(repo_root));
    violations.extend(check_pure_crate_attributes_and_ledgers(repo_root));
    violations.extend(check_active_sources(repo_root));
    violations.extend(check_architecture_map_freshness(repo_root));
    violations
}

/// Formats production LOC hotspot table across active workspace crates.
pub fn format_hotspots(repo_root: &Path) -> String {
    let mut rows: Vec<(usize, String)> = Vec::new();
    for &crate_dir in ACTIVE_CRATES {
        let src_dir = repo_root.join(crate_dir).join("src");
        if !src_dir.is_dir() {
            continue;
        }
        for rs_file in walk_rs_files(&src_dir) {
            if is_test_path(&rs_file) {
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
                if is_test_path(&rs_file) {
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
        let is_no_std = entry_raw.lines().any(|l| l.trim() == "#![no_std]");
        let forbids_unsafe = entry_raw
            .lines()
            .any(|l| l.trim() == "#![forbid(unsafe_code)]");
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

/// Verifies that `docs/architecture/ARCHITECTURE_MAP.md` (when present) matches live workspace
/// state exactly, preventing stale architecture documentation from drifting out of sync with code.
pub fn check_architecture_map_freshness(repo_root: &Path) -> Vec<String> {
    let map_path = repo_root.join(ARCHITECTURE_MAP_REL_PATH);
    if !map_path.is_file() {
        return Vec::new();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magic_number_gate_rejects_raw_literals_numeric_consts_and_floats() {
        let bad_cases = [
            ("let x = 2u8;", "2u8"),
            ("let y = val >> 2;", "2"),
            ("struct S { buf: [u8; 16] }", "16"),
            ("let mask = 0xFFu8;", "0xFFu8"),
            ("let bits = 0b10;", "0b10"),
            ("const HIDDEN_KNOB: u8 = 1;", "HIDDEN_KNOB"),
            ("pub const FLOOR: usize = 0;", "FLOOR"),
            ("const LUT: [u16; 4] = [0, 1, 1, 1];", "LUT"),
            ("fn bad(x: f32) -> f64 { 0.5 }", "f32"),
            ("let ratio = 1.5;", "1.5"),
        ];
        for (src, needle) in bad_cases {
            let hits = scan_magic_numbers_in_source(src, "crates/kernel/src/demo.rs");
            assert!(
                !hits.is_empty() && hits.iter().any(|h| h.contains(needle)),
                "expected violation containing `{needle}` for `{src}`, got: {hits:?}"
            );
        }
    }

    #[test]
    fn magic_number_gate_allows_whitelisted_identities_const_generics_attrs_and_tests() {
        let clean = r#"
// Comment with numbers: 16 bytes, 128 Q0.7, 0xFF, 3.14159
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct Bank<const N: usize> {
    pub items: [u8; N],
}

impl<const N: usize> Bank<N> {
    pub const fn step(self, x: usize) -> usize {
        let _msg = "literal 42 and 0xFF inside string";
        (x >> 0) + 1usize + 0x1 + 0b1
    }
}

#[cfg(test)]
mod tests {
    const TEST_MAGIC: u8 = 42;
    #[test]
    fn ok() {
        assert_eq!(TEST_MAGIC, 42);
    }
}
"#;
        let hits = scan_magic_numbers_in_source(clean, "crates/core/src/clean.rs");
        assert!(hits.is_empty(), "unexpected false positives: {hits:?}");
    }

    #[test]
    fn pure_lut_gate_allows_documented_tables_and_rejects_fn_or_floats() {
        let valid_lut = concat!(
            "/// Pure CRC32 slice-16 lookup table.\n",
            "pub(crate) const TABLE: [u32; 4] = [0, 1, 2, 3];\n",
        );
        assert!(scan_pure_lut_source(valid_lut, "crates/core/src/crc32_lut.rs").is_empty());

        let bad_fn = concat!(
            "/// Table.\n",
            "pub const T: [u32; 2] = [0, 1];\n",
            "pub fn sneak_logic(x: u32) -> u32 { x + 42 }\n",
        );
        let hits = scan_pure_lut_source(bad_fn, "crates/core/src/crc32_lut.rs");
        assert!(hits.iter().any(|h| h.contains("Pure LUT gate")));

        let bad_float = "/// Bad.\npub const T: [f32; 2] = [0.0, 1.0];\n";
        let fhits = scan_pure_lut_source(bad_float, "crates/core/src/crc32_lut.rs");
        assert!(fhits.iter().any(|h| h.contains("Zero-float gate")));
    }

    #[test]
    fn forbid_unsafe_and_clearance_confinement_gates_work() {
        let bad_block = "pub fn f() { unsafe { core::hint::unreachable_unchecked(); } }\n";
        let hits = scan_disallowed_unsafe_in_source(bad_block, "crates/core/src/container.rs");
        assert!(hits.iter().any(|h| h.contains("Unsafe prohibition gate")));

        let bad_allow = "#![allow(unsafe_code)]\npub fn f() {}\n";
        let ahits = scan_disallowed_unsafe_in_source(bad_allow, "crates/core/src/container.rs");
        assert!(ahits.iter().any(|h| h.contains("allow(unsafe_code)")));

        let good_forbid = "#![forbid(unsafe_code)]\npub fn f() {}\n";
        assert!(scan_disallowed_unsafe_in_source(good_forbid, "crates/core/src/lib.rs").is_empty());

        let bad_grant = concat!(
            "pub fn forge(r: &PolicyEvalReport, v: u8) {\n",
            "    let _ = Clearance::<Action, _>::mint_verified(r, true, v);\n",
            "}\n",
        );
        let ghits =
            scan_disallowed_clearance_grant_in_source(bad_grant, "crates/core/src/trace_bank.rs");
        assert!(
            ghits
                .iter()
                .any(|h| h.contains("Clearance confinement gate"))
        );

        let bad_host = "use crate::host::AnchorPager;\npub fn f() {}\n";
        let hhits = scan_llm_host_isolation_in_source(bad_host, "adapters/llm/src/bridge.rs");
        assert!(hhits.iter().any(|h| h.contains("Adapter isolation gate")));

        let adapter_ok = "// Apply RoPE token steering with head_dim.\npub fn rope_step() {}\n";
        assert!(
            scan_adapter_vocabulary_in_source(adapter_ok, "adapters/llm/src/bridge.rs").is_empty()
        );
        let adapter_bad = "// Prevent hallucination in Meta-OS.\npub fn bad() {}\n";
        assert!(
            scan_adapter_vocabulary_in_source(adapter_bad, "adapters/llm/src/bridge.rs").len() >= 2
        );
    }

    #[test]
    fn invariants_ledger_requires_doc_comments_and_forbids_floats() {
        let missing_doc = "pub const MAX_PORTS: usize = 16;\n";
        let hits = scan_invariants_ledger_source(missing_doc, "crates/core/src/invariants.rs");
        assert_eq!(hits.len(), 1);
        assert!(hits[0].contains("MAX_PORTS"));

        let float_in_ledger = "/// Bad float.\npub const EPS: f32 = 0.05;\n";
        let fhits = scan_invariants_ledger_source(float_in_ledger, "crates/core/src/invariants.rs");
        assert!(fhits.iter().any(|h| h.contains("f32")));
        assert!(fhits.iter().any(|h| h.contains("0.05")));
    }

    #[test]
    fn vocabulary_gate_blocks_llm_head_dim_and_forbidden_terms() {
        let bad = concat!(
            "// Computes next token probability for persona prompt with head_dim.\n",
            "pub struct ActionToken;\n",
            "pub fn apply_rope(logits: &[u8]) {}\n",
            "// Avoid gold pheromone hallucination in Meta-OS kv_cache.\n",
        );
        let hits = scan_pure_vocabulary_in_source(bad, "crates/core/src/bad.rs");
        for expected in [
            "token",
            "persona",
            "prompt",
            "head_dim",
            "rope",
            "logits",
            "gold",
            "pheromone",
            "hallucination",
            "meta-os",
            "kv_cache",
        ] {
            assert!(
                hits.iter().any(|h| h.contains(expected)),
                "expected `{expected}` violation, got: {hits:?}"
            );
        }

        let clean = "// Pure domain-agnostic boundary witness and vector composer.\n\
                     pub fn compose_slots(sig: u32) -> u32 { sig }\n";
        assert!(scan_pure_vocabulary_in_source(clean, "crates/core/src/ok.rs").is_empty());
    }

    #[test]
    fn raw_cjk_gate_rejects_cjk_and_allows_ascii_and_math() {
        assert_eq!(scan_raw_cjk_in_source("// \u{3042}\n", "a.rs").len(), 1);
        assert_eq!(
            scan_raw_cjk_in_source("let s = \"\u{6771}\";\n", "b.rs").len(),
            1
        );
        assert!(
            scan_raw_cjk_in_source("// math: \u{2014} \u{00D7} \u{2264}\n", "ok.rs").is_empty()
        );
    }

    #[test]
    fn ffi_boundary_gate_enforces_safety_comments_and_bans_c_void_and_floats() {
        let good = concat!(
            "#[allow(unsafe_code)]\n",
            "pub unsafe fn ok(p: *const u32) -> u32 {\n",
            "    // SAFETY: Caller guarantees valid pointer.\n",
            "    unsafe { *p }\n",
            "}\n",
        );
        assert!(scan_ffi_boundary_source(good, "crates/ffi/src/lib.rs").is_empty());

        let bad = concat!(
            "#![allow(unsafe_code)]\n",
            "use core::ffi::c_void;\n",
            "#[allow(clippy::all)]\n",
            "pub unsafe fn bad(p: *const c_void) -> f32 {\n",
            "    let _ = unsafe { p.cast::<u8>().read() };\n",
            "    1.0\n",
            "}\n",
        );
        let hits = scan_ffi_boundary_source(bad, "crates/ffi/src/bad.rs");
        assert!(hits.iter().any(|h| h.contains("c_void")));
        assert!(hits.iter().any(|h| h.contains("#![allow(unsafe_code)]")));
        assert!(hits.iter().any(|h| h.contains("allow(clippy::")));
        assert!(hits.iter().any(|h| h.contains("SAFETY:")));
        assert!(hits.iter().any(|h| h.contains("Zero-float gate")));
    }
}
