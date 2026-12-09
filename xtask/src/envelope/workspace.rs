// name: xtask/src/envelope/workspace.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Declarative workspace topology table (`WORKSPACE_CRATES`) and canonical generated map paths.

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
    /// Tooling crate exempt from production vocabulary scanning (defines the policy word lists).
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

/// Runtime-bridge feature-isolation rule for `adapters/llm`.
pub const LLM_RUNTIME_ISOLATION: RuntimeFeatureIsolation = RuntimeFeatureIsolation {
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
        dir: "adapters/projection",
        pkg_name: "liminika-projection",
        ident_name: "liminika_projection",
        tier: WorkspaceTier::Adapter,
        node_id: "AdapterProjection",
        level: "Adapter Projection",
        allowed_internal_deps: &[],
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
            "liminika-projection",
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

/// Canonical path of the auto-generated verification envelope map checked for staleness.
pub const VERIFICATION_MAP_REL_PATH: &str = "docs/architecture/VERIFICATION_MAP.md";
