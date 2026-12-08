// name: xtask/src/gates/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Workspace 3-tier architecture, data-driven unidirectional crate DAG, zero-float,
//! zero-`std::fs` (`crates/spec`, `crates/host`), multi-domain vocabulary isolation across all
//! `crates/*`, single-ledger `invariants.rs` magic-number prohibition, pure LUT isolation,
//! unconditional `#![forbid(unsafe_code)]` across non-FFI crates, audited FFI boundary gate
//! on `crates/ffi`, clearance grant confinement, and file-hygiene gates.

mod dag;
mod mermaid;
mod purity;

use std::path::Path;

use self::dag::{check_dependency_dag, check_lockfile_per_crate_dep_policy, check_zero_fs_crates};
use self::mermaid::check_architecture_map_freshness;
pub use self::mermaid::{format_hotspots, render_architecture_map_md, render_mermaid_workspace};
use self::purity::{check_active_sources, check_pure_crate_attributes_and_ledgers};

/// Architectural tier of an active workspace crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceTier {
    /// Domain-agnostic core runtime under `crates/`.
    CoreRuntime,
    /// Official upper-tier adapter under `adapters/`.
    Adapter,
    /// Repository verification and automation tooling.
    Tooling,
}

impl WorkspaceTier {
    /// Human-readable Markdown inventory label for this tier.
    pub const fn label(self) -> &'static str {
        match self {
            Self::CoreRuntime => "Core Runtime (`crates/`)",
            Self::Adapter => "Official Adapter (`adapters/`)",
            Self::Tooling => "Tooling",
        }
    }
}

/// `unsafe` code policy enforced for a workspace crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnsafePolicy {
    /// Unconditional `#![forbid(unsafe_code)]` with zero `unsafe` keywords or overrides.
    Forbid,
    /// Audited FFI boundary (`#![deny(unsafe_code)]`, `#![deny(unsafe_op_in_unsafe_fn)]`,
    /// `catch_unwind`, `// SAFETY:` comments, zero `c_void`, zero crate-wide overrides).
    AuditedFfi,
}

/// Vocabulary isolation policy enforced for a workspace crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VocabPolicy {
    /// Strictly domain-agnostic: blocks global banned terms and all external domain vocabularies
    /// (LLM/ML, network/web, DB/storage, GUI/game/media, cloud/async).
    CoreDomainAgnostic,
    /// Adapter-level: blocks global banned terms and spatial `field`/`fields` while permitting
    /// legitimate domain vocabulary.
    AdapterGlobalOnly,
    /// Tooling crate exempt from production vocabulary scanning (e.g., defines the word lists).
    ToolingExempt,
}

/// Feature-gate isolation specification for adapters supporting `--no-default-features`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeFeatureIsolation {
    /// Feature name guarding runtime re-exports in `src/lib.rs` (e.g., `"runtime"`).
    pub feature_name: &'static str,
    /// Subdirectory under `src/` where runtime-gated modules reside (e.g., `"runtime_bridge"`).
    pub bridge_subdir: &'static str,
    /// Crate/module identifiers that must carry `#[cfg(feature = "<feature_name>")]` in `src/lib.rs`.
    pub lib_guarded_idents: &'static [&'static str],
    /// Crate identifiers forbidden inside non-bridge `src/` modules.
    pub non_bridge_forbidden_idents: &'static [&'static str],
}

/// Single-source-of-truth specification for an active workspace crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrateSpec {
    /// Repository-relative directory path (e.g., `"crates/liminal"`).
    pub dir: &'static str,
    /// Cargo package name (e.g., `"liminika-liminal"`).
    pub pkg_name: &'static str,
    /// Rust crate identifier (e.g., `"liminika_liminal"`).
    pub ident_name: &'static str,
    /// Architectural tier (`CoreRuntime`, `Adapter`, or `Tooling`).
    pub tier: WorkspaceTier,
    /// Stable Mermaid node identifier.
    pub node_id: &'static str,
    /// Human-readable layer label for diagrams and inventory tables.
    pub level: &'static str,
    /// Exact set of allowed internal workspace package dependencies.
    pub allowed_internal_deps: &'static [&'static str],
    /// Exact set of allowed direct external crates.io dependencies.
    pub allowed_external_deps: &'static [&'static str],
    /// When `true`, `Cargo.lock` must contain strictly zero direct or transitive external deps.
    pub zero_external_deps_transitive: bool,
    /// When `true`, `src/lib.rs` must declare `#![no_std]` and avoid `std`/`alloc` references.
    pub no_std: bool,
    /// Enforced `unsafe` code policy.
    pub unsafe_policy: UnsafePolicy,
    /// When `true`, all floating-point types and literals are forbidden in production code.
    pub zero_float: bool,
    /// When `true`, `std::fs` is forbidden across `src/` and `tests/` (including `#[cfg(test)]`).
    pub zero_fs: bool,
    /// When `true`, crate targets `wasm32-unknown-unknown` cleanly.
    pub wasm_compatible: bool,
    /// When `true`, requires single `src/invariants.rs` ledger and forbids raw literals `>= 2`.
    pub single_invariants_ledger: bool,
    /// Enforced vocabulary gate policy.
    pub vocab_policy: VocabPolicy,
    /// Whether the crate has a `src/lib.rs` target.
    pub has_lib: bool,
    /// Whether the crate has a `src/main.rs` target.
    pub has_bin: bool,
    /// Optional `--no-default-features` runtime-bridge isolation rules.
    pub runtime_feature_isolation: Option<RuntimeFeatureIsolation>,
}

/// Audited permissive external cryptographic crates permitted exclusively in `liminika-store`.
pub const ALLOWED_STORE_EXTERNAL_DEPS: &[&str] =
    &["blake3", "ed25519-dalek", "getrandom", "sha2", "zeroize"];

const LLM_RUNTIME_ISOLATION: RuntimeFeatureIsolation = RuntimeFeatureIsolation {
    feature_name: "runtime",
    bridge_subdir: "runtime_bridge",
    lib_guarded_idents: &[
        "runtime_bridge",
        "liminika_host",
        "liminika_spec",
        "liminika_store",
    ],
    non_bridge_forbidden_idents: &[
        "liminika_spec",
        "liminika_host",
        "liminika_store",
        "liminika_cli",
        "liminika_ffi",
    ],
};

/// Single-source-of-truth table of all active workspace crates.
///
/// Adding a new adapter or core crate requires adding one [`CrateSpec`] entry here; all DAG,
/// lockfile, purity, attribute, zero-`std::fs`, hotspot, and Mermaid diagram gates derive
/// automatically from this table.
pub const WORKSPACE_CRATES: &[CrateSpec] = &[
    CrateSpec {
        dir: "crates/liminal",
        pkg_name: "liminika-liminal",
        ident_name: "liminika_liminal",
        tier: WorkspaceTier::CoreRuntime,
        node_id: "Lv0",
        level: "Lv.0",
        allowed_internal_deps: &[],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: true,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: true,
        zero_fs: false,
        wasm_compatible: true,
        single_invariants_ledger: true,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "crates/kernel",
        pkg_name: "liminika-kernel",
        ident_name: "liminika_kernel",
        tier: WorkspaceTier::CoreRuntime,
        node_id: "Lv1",
        level: "Lv.1",
        allowed_internal_deps: &["liminika-liminal"],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: true,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: true,
        zero_fs: false,
        wasm_compatible: true,
        single_invariants_ledger: true,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "crates/core",
        pkg_name: "liminika-core",
        ident_name: "liminika_core",
        tier: WorkspaceTier::CoreRuntime,
        node_id: "Lv2",
        level: "Lv.2",
        allowed_internal_deps: &["liminika-liminal", "liminika-kernel"],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: true,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: true,
        zero_fs: false,
        wasm_compatible: true,
        single_invariants_ledger: true,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "crates/spec",
        pkg_name: "liminika-spec",
        ident_name: "liminika_spec",
        tier: WorkspaceTier::CoreRuntime,
        node_id: "Spec",
        level: "Lv.3 Spec",
        allowed_internal_deps: &[],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: true,
        zero_fs: true,
        wasm_compatible: true,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "crates/host",
        pkg_name: "liminika-host",
        ident_name: "liminika_host",
        tier: WorkspaceTier::CoreRuntime,
        node_id: "Host",
        level: "Lv.3 Host",
        allowed_internal_deps: &["liminika-liminal", "liminika-kernel", "liminika-core"],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: true,
        wasm_compatible: true,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "crates/store",
        pkg_name: "liminika-store",
        ident_name: "liminika_store",
        tier: WorkspaceTier::CoreRuntime,
        node_id: "Store",
        level: "Lv.3 Store",
        allowed_internal_deps: &[
            "liminika-liminal",
            "liminika-kernel",
            "liminika-core",
            "liminika-spec",
            "liminika-host",
        ],
        allowed_external_deps: ALLOWED_STORE_EXTERNAL_DEPS,
        zero_external_deps_transitive: false,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: false,
        wasm_compatible: false,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "crates/cli",
        pkg_name: "liminika-cli",
        ident_name: "liminika_cli",
        tier: WorkspaceTier::CoreRuntime,
        node_id: "Cli",
        level: "Lv.3 CLI",
        allowed_internal_deps: &["liminika-spec", "liminika-host", "liminika-store"],
        allowed_external_deps: &[],
        zero_external_deps_transitive: false,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: false,
        wasm_compatible: false,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: true,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "crates/ffi",
        pkg_name: "liminika-ffi",
        ident_name: "liminika_ffi",
        tier: WorkspaceTier::CoreRuntime,
        node_id: "Ffi",
        level: "Lv.3 FFI",
        allowed_internal_deps: &["liminika-liminal", "liminika-kernel", "liminika-core"],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: false,
        unsafe_policy: UnsafePolicy::AuditedFfi,
        zero_float: true,
        zero_fs: false,
        wasm_compatible: false,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "adapters/llm",
        pkg_name: "liminika-llm",
        ident_name: "liminika_llm",
        tier: WorkspaceTier::Adapter,
        node_id: "AdapterLlm",
        level: "Adapter LLM",
        allowed_internal_deps: &[
            "liminika-liminal",
            "liminika-kernel",
            "liminika-core",
            "liminika-spec",
            "liminika-host",
            "liminika-store",
        ],
        allowed_external_deps: &[],
        zero_external_deps_transitive: false,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: false,
        wasm_compatible: false,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::AdapterGlobalOnly,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: Some(LLM_RUNTIME_ISOLATION),
    },
    CrateSpec {
        dir: "xtask",
        pkg_name: "xtask",
        ident_name: "xtask",
        tier: WorkspaceTier::Tooling,
        node_id: "Xtask",
        level: "Tooling",
        allowed_internal_deps: &[],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: false,
        wasm_compatible: false,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::ToolingExempt,
        has_lib: false,
        has_bin: true,
        runtime_feature_isolation: None,
    },
];

/// Canonical path of the auto-generated workspace architecture map checked for staleness.
pub const ARCHITECTURE_MAP_REL_PATH: &str = "docs/architecture/ARCHITECTURE_MAP.md";

/// Files permitted to define or call `Clearance::mint_verified` in production code (`Lv.0` axiom
/// definition and `Lv.1` seam resolution gate only).
pub const ALLOWED_CLEARANCE_GRANT_FILES: &[&str] =
    &["crates/liminal/src/axiom.rs", "crates/kernel/src/seam.rs"];

/// Pure mathematical lookup-table files allowed to construct numeric tables while strictly
/// forbidding any `fn` definitions, floats, or `unsafe` blocks.
pub const ALLOWED_PURE_LUT_FILES: &[&str] = &["crates/core/src/crc32_lut.rs"];

/// Runs the full verification suite across all active workspace crates defined in
/// [`WORKSPACE_CRATES`] and checks `docs/architecture/ARCHITECTURE_MAP.md` freshness.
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

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::scanner::is_test_path;

    use super::dag::{scan_adapter_lib_feature_gates, scan_disallowed_std_fs_in_source};
    use super::mermaid::{check_architecture_map_freshness, parse_workspace_version};
    use super::purity::{
        has_non_test_code_compact, scan_adapter_vocabulary_in_source,
        scan_disallowed_clearance_grant_in_source, scan_disallowed_clippy_allow_in_source,
        scan_disallowed_unsafe_in_source, scan_ffi_boundary_source, scan_float_usage_in_source,
        scan_invariants_ledger_source, scan_llm_host_isolation_in_source,
        scan_magic_numbers_in_source, scan_pure_lut_source, scan_pure_vocabulary_in_source,
        scan_raw_cjk_in_source,
    };
    use super::{LLM_RUNTIME_ISOLATION, WORKSPACE_CRATES, WorkspaceTier};

    #[test]
    fn workspace_crate_specs_have_unique_ids_and_valid_dag_references() {
        let mut dirs = std::collections::BTreeSet::new();
        let mut pkgs = std::collections::BTreeSet::new();
        let mut nodes = std::collections::BTreeSet::new();
        for spec in WORKSPACE_CRATES {
            assert!(dirs.insert(spec.dir), "duplicate dir {}", spec.dir);
            assert!(
                pkgs.insert(spec.pkg_name),
                "duplicate pkg {}",
                spec.pkg_name
            );
            assert!(
                nodes.insert(spec.node_id),
                "duplicate node {}",
                spec.node_id
            );
            assert!(spec.has_lib || spec.has_bin, "{} needs target", spec.dir);
        }
        for spec in WORKSPACE_CRATES {
            for &dep in spec.allowed_internal_deps {
                let target = WORKSPACE_CRATES
                    .iter()
                    .find(|c| c.pkg_name == dep)
                    .unwrap_or_else(|| panic!("unknown internal dep `{dep}` in {}", spec.dir));
                if spec.tier == WorkspaceTier::CoreRuntime {
                    assert_eq!(
                        target.tier,
                        WorkspaceTier::CoreRuntime,
                        "core crate {} must never depend on non-core crate {}",
                        spec.dir,
                        target.dir
                    );
                }
            }
        }
    }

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

        for bad_attr in [
            "#![allow(unsafe_code)]\npub fn f() {}\n",
            "#[allow(dead_code, unsafe_code)]\npub fn f() {}\n",
            "#[expect(unsafe_code)]\npub fn f() {}\n",
            "#[expect(dead_code, rustc::unsafe_code)]\npub fn f() {}\n",
            "#[cfg_attr(all(), allow(dead_code, unsafe_code))]\npub fn f() {}\n",
        ] {
            let ahits = scan_disallowed_unsafe_in_source(bad_attr, "crates/core/src/container.rs");
            assert!(
                ahits.iter().any(|h| h.contains("unsafe_code")),
                "expected unsafe_code override violation for `{bad_attr}`, got: {ahits:?}"
            );
        }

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
    fn vocabulary_gate_blocks_multi_domain_terms_and_allows_os_core_terms() {
        let bad = concat!(
            "// Computes next token probability for persona prompt with head_dim.\n",
            "pub struct ActionToken;\n",
            "pub fn apply_rope(logits: &[u8]) {}\n",
            "// Avoid gold pheromone hallucination in Meta-OS kv_cache.\n",
            "// Reject cuda vram tensor onnx lora finetune perplexity chatml.\n",
            "// Reject websocket grpc graphql tcp udp tls dns oauth jwt socket rest_api.\n",
            "// Reject sqlite postgres mysql redis mongodb rocksdb lmdb duckdb parquet.\n",
            "// Reject tauri electron webview webgl wgpu vulkan opengl vrm gltf sprite shader mascot.\n",
            "// Reject docker kubernetes kafka rabbitmq tokio async_std reqwest.\n",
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
            "cuda",
            "vram",
            "tensor",
            "onnx",
            "lora",
            "finetune",
            "perplexity",
            "chatml",
            "websocket",
            "grpc",
            "graphql",
            "tcp",
            "udp",
            "tls",
            "dns",
            "oauth",
            "jwt",
            "socket",
            "rest_api",
            "sqlite",
            "postgres",
            "mysql",
            "redis",
            "mongodb",
            "rocksdb",
            "lmdb",
            "duckdb",
            "parquet",
            "tauri",
            "electron",
            "webview",
            "webgl",
            "wgpu",
            "vulkan",
            "opengl",
            "vrm",
            "gltf",
            "sprite",
            "shader",
            "mascot",
            "docker",
            "kubernetes",
            "kafka",
            "rabbitmq",
            "tokio",
            "async_std",
            "reqwest",
        ] {
            assert!(
                hits.iter().any(|h| h.contains(expected)),
                "expected `{expected}` violation, got: {hits:?}"
            );
        }

        // Legitimate OS/core/stdlib terms must never trigger false positives.
        let clean = concat!(
            "// Pure domain-agnostic host port channel table index store frame window.\n",
            "// Handles manifest.json, Mermaid/HTML escaping, and BTreeSet stream reaction with unity gain.\n",
            "pub fn compose_slots(sig: u32) -> u32 { sig }\n",
        );
        assert!(
            scan_pure_vocabulary_in_source(clean, "crates/core/src/ok.rs").is_empty(),
            "unexpected false positive on clean OS core vocabulary"
        );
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
        assert!(hits.iter().any(|h| h.contains("SAFETY:")));
        assert!(hits.iter().any(|h| h.contains("Zero-float gate")));

        // Clippy allow/expect gate applies uniformly to crates/ffi as well.
        let clippy_hits = scan_disallowed_clippy_allow_in_source(bad, "crates/ffi/src/bad.rs");
        assert!(clippy_hits.iter().any(|h| h.contains("allow(clippy::")));
    }

    #[test]
    fn lexical_hardening_catches_trailing_dot_floats_and_allows_methods_ranges_tuples() {
        for bad in ["let a = 1.;", "let b = 0. + 1.;", "let c = (0.);"] {
            let fhits = scan_float_usage_in_source(bad, "crates/kernel/src/demo.rs");
            assert!(
                !fhits.is_empty(),
                "expected trailing-dot float violation for `{bad}`"
            );
            let mhits = scan_magic_numbers_in_source(bad, "crates/kernel/src/demo.rs");
            assert!(
                !mhits.is_empty(),
                "expected magic-number float violation for `{bad}`"
            );
        }
        let clean = concat!(
            "pub fn ok(t: ((u32, u32), u32)) -> u32 {\n",
            "    let _bytes = 0u32.to_le_bytes();\n",
            "    let _m = 0.to_le_bytes();\n",
            "    for _ in 0..1 {}\n",
            "    for _ in 0..=1 {}\n",
            "    t.0.1 + t.1\n",
            "}\n",
        );
        assert!(
            scan_float_usage_in_source(clean, "crates/kernel/src/ok.rs").is_empty(),
            "unexpected float false positive on method/range/tuple"
        );
        assert!(
            scan_magic_numbers_in_source(clean, "crates/kernel/src/ok.rs").is_empty(),
            "unexpected magic-number false positive on method/range/tuple"
        );
    }

    #[test]
    fn lexical_hardening_catches_clippy_allow_comment_spoof_multiline_unsafe_and_block_comments() {
        for bad in [
            "#[allow(clippy::too_many_arguments)]\npub fn f() {}\n",
            "#![allow(clippy::all)]\npub fn f() {}\n",
            "#[allow(\n    dead_code,\n    clippy::needless_return\n)]\npub fn f() {}\n",
            "#[cfg_attr(not(test), allow(clippy::unwrap_used))]\npub fn f() {}\n",
        ] {
            let hits = scan_disallowed_clippy_allow_in_source(bad, "crates/host/src/demo.rs");
            assert!(
                hits.iter().any(|h| h.contains("allow(clippy::")),
                "expected clippy allow violation for `{bad}`"
            );
        }
        let ok_clippy = concat!(
            "// #[allow(clippy::all)]\n",
            "#[deny(clippy::all)]\n",
            "pub fn f() -> &'static str { \"#[allow(clippy::all)]\" }\n",
            "#[cfg(test)]\nmod tests {\n    #[allow(clippy::all)]\n    fn t() {}\n}\n",
        );
        assert!(
            scan_disallowed_clippy_allow_in_source(ok_clippy, "crates/host/src/ok.rs").is_empty()
        );

        assert!(!has_non_test_code_compact(
            "// #![no_std]\npub fn f() {}\n",
            "#![no_std]"
        ));
        assert!(!has_non_test_code_compact(
            "/* #![no_std] */\npub fn f() {}\n",
            "#![no_std]"
        ));
        assert!(has_non_test_code_compact(
            "#![ no_std ]\npub fn f() {}\n",
            "#![no_std]"
        ));

        let multiline_unsafe = concat!(
            "#[allow(unsafe_code)]\n",
            "pub unsafe fn bad(p: *const u32) -> u32 {\n",
            "    unsafe\n",
            "    {\n",
            "        *p\n",
            "    }\n",
            "}\n",
        );
        let uhits = scan_ffi_boundary_source(multiline_unsafe, "crates/ffi/src/bad.rs");
        assert!(uhits.iter().any(|h| h.contains("SAFETY:")));

        let block_spoof = concat!(
            "/* sneaky */ pub const HIDDEN: u8 = 5;\n",
            "/* block doc */\n",
            "pub const ALSO_HIDDEN: u8 = 6;\n",
        );
        let lhits = scan_invariants_ledger_source(block_spoof, "crates/kernel/src/invariants.rs");
        assert!(lhits.iter().any(|h| h.contains("HIDDEN")));
        assert!(lhits.iter().any(|h| h.contains("ALSO_HIDDEN")));
    }

    #[test]
    fn lexical_hardening_narrows_phase_field_catches_braced_fs_and_fails_closed_on_missing_map() {
        let ok_phase = "// Computes phase field delta cleanly.\npub fn f() {}\n";
        assert!(scan_pure_vocabulary_in_source(ok_phase, "crates/core/src/ok.rs").is_empty());
        assert!(scan_adapter_vocabulary_in_source(ok_phase, "adapters/llm/src/ok.rs").is_empty());

        let sneaky_phase =
            "// Computes phase field inside a second spatial field.\npub fn f() {}\n";
        assert_eq!(
            scan_pure_vocabulary_in_source(sneaky_phase, "crates/core/src/bad.rs").len(),
            1
        );
        assert_eq!(
            scan_adapter_vocabulary_in_source(sneaky_phase, "adapters/llm/src/bad.rs").len(),
            1
        );

        for bad_fs in [
            "use std::{fs};\n",
            "use std::{io, fs::File};\n",
            "use std::{\n    io,\n    fs,\n};\n",
            "fn f() { let _ = std :: fs :: read(\"a\"); }\n",
        ] {
            let fshits =
                scan_disallowed_std_fs_in_source(bad_fs, "crates/host/src/bad.rs", "crates/host");
            assert!(
                !fshits.is_empty(),
                "expected zero-fs violation for `{bad_fs}`"
            );
        }
        assert!(
            scan_disallowed_std_fs_in_source(
                "use std::{io, path::Path};\nlet fs = 1;\n",
                "crates/host/src/ok.rs",
                "crates/host"
            )
            .is_empty()
        );

        let fake_root = Path::new("/tmp/tests/LiminiKa");
        assert!(!is_test_path(
            fake_root,
            &fake_root.join("crates/kernel/src/tests.rs")
        ));
        assert!(!is_test_path(
            fake_root,
            &fake_root.join("crates/kernel/src/lib.rs")
        ));
        assert!(is_test_path(
            fake_root,
            &fake_root.join("crates/kernel/tests/unit.rs")
        ));

        let ok_lib = concat!(
            "#[cfg(feature=\"runtime\")]\n",
            "pub mod runtime_bridge;\n",
            "#[cfg(feature = \"runtime\")]\n",
            "pub use liminika_host as host;\n",
        );
        assert!(
            scan_adapter_lib_feature_gates(
                ok_lib,
                "adapters/llm/src/lib.rs",
                &LLM_RUNTIME_ISOLATION
            )
            .is_empty()
        );
        let bad_lib = "pub mod runtime_bridge;\npub use liminika_host as host;\n";
        assert_eq!(
            scan_adapter_lib_feature_gates(
                bad_lib,
                "adapters/llm/src/lib.rs",
                &LLM_RUNTIME_ISOLATION
            )
            .len(),
            2
        );
        let crossed_lib = concat!(
            "#[cfg(feature = \"runtime\")]\n",
            "pub mod runtime_bridge;\n",
            "pub use liminika_host as host;\n",
        );
        assert_eq!(
            scan_adapter_lib_feature_gates(
                crossed_lib,
                "adapters/llm/src/lib.rs",
                &LLM_RUNTIME_ISOLATION
            )
            .len(),
            1
        );

        let missing_hits = check_architecture_map_freshness(Path::new(
            "nonexistent_dir_for_missing_arch_map_test",
        ));
        assert_eq!(missing_hits.len(), 1);
        assert!(missing_hits[0].contains("missing"));

        let expect_clippy = "#[expect(clippy::too_many_arguments)]\npub fn f() {}\n";
        assert_eq!(
            scan_disallowed_clippy_allow_in_source(expect_clippy, "crates/core/src/bad.rs").len(),
            1
        );
        let multi_unsafe = "#![allow(dead_code, unsafe_code)]\npub fn f() {}\n";
        assert!(
            scan_ffi_boundary_source(multi_unsafe, "crates/ffi/src/lib.rs")
                .iter()
                .any(|v| v.contains("unsafe_code"))
        );
        let multiline_attr_const = concat!(
            "/// Well-documented invariant constant.\n",
            "/// .\n",
            "#[cfg(\n",
            "    all()\n",
            ")]\n",
            "pub const OK_CONST: u8 = 4;\n",
        );
        assert!(
            scan_invariants_ledger_source(multiline_attr_const, "crates/kernel/src/invariants.rs")
                .is_empty()
        );

        // Workspace version extraction reads [workspace.package] without hardcoding releases.
        let sample_toml = "[workspace]\nmembers = []\n\n[workspace.package]\nversion = \"0.9.0\"\n";
        assert_eq!(
            parse_workspace_version(sample_toml).as_deref(),
            Some("0.9.0")
        );
    }
}
