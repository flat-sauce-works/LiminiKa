// name: xtask/src/envelope/workspace.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Declarative workspace topology table (`WORKSPACE_CRATES`) and canonical generated map paths.

/// Three-role ontological boundary classification enforced across all crates (`Abstraction` <->
/// `Interpretation` <-> `Realization`, governed externally by `Envelope`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryRole {
    /// Pure abstraction (`0 std::fs`, `0 std::net`, `0 unsafe`, `0` external deps, WASM,
    /// `0` dependencies on `Realization` crates).
    Abstraction,
    /// Boundary interpretation gateway mediating abstraction and realization (`0 std::net`,
    /// `0 std::fs`, `0` external deps, `0` dependencies on `Realization` crates).
    Interpretation,
    /// Physical realization and application wiring layer (`platform/*` and `apps/*`).
    Realization,
    /// Upper non-AI verification constitution (`xtask`, `0` runtime dependencies).
    Envelope,
}

impl BoundaryRole {
    /// Human-readable label rendered in `ARCHITECTURE_MAP.md`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Abstraction => "Abstraction",
            Self::Interpretation => "Interpretation",
            Self::Realization => "Realization",
            Self::Envelope => "Envelope",
        }
    }

    /// Auto-computed relative topology rank (`0` = Abstraction, `1` = Interpretation,
    /// `2` = Realization, `None` = external Envelope).
    pub const fn rank(self) -> Option<u8> {
        match self {
            Self::Abstraction => Some(0),
            Self::Interpretation => Some(1),
            Self::Realization => Some(2),
            Self::Envelope => None,
        }
    }
}

/// Orthogonal pure-abstraction family governing Relative Topology Law R1 (`Rank 0 -> Rank 0`
/// dependencies are allowed strictly within the same family; cross-family coupling must pass
/// through a `Rank 1` Interpretation gateway).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbstractionFamily {
    /// Domain-agnostic core boundary lattice & kernel substrate (`liminal`, `kernel`, `core`).
    CoreBoundary,
    /// Domain-agnostic continuous projection & spectral math (`adapters/projection`).
    ProjectionMath,
}

impl AbstractionFamily {
    /// Human-readable family label rendered in `ARCHITECTURE_MAP.md`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::CoreBoundary => "CoreBoundary",
            Self::ProjectionMath => "ProjectionMath",
        }
    }
}

/// Classification of non-root Cargo manifests discovered under the repository tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubManifestKind {
    /// Standalone isolated workspace requiring its own `Cargo.lock`, `deny.toml` (subset-strict),
    /// and CI supply-chain coverage.
    IsolatedWorkspace,
    /// Standalone `cargo-fuzz` harness requiring strictly zero tracked `Cargo.lock`.
    FuzzHarness,
}

/// Single-source-of-truth declaration for a non-root standalone Cargo manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubManifestSpec {
    /// Repository-relative directory (e.g., `"archive/eval/candle_eval"`).
    pub dir: &'static str,
    /// Repository-relative manifest path (e.g., `"archive/eval/candle_eval/Cargo.toml"`).
    pub manifest_rel: &'static str,
    /// Structural kind (`IsolatedWorkspace` or `FuzzHarness`).
    pub kind: SubManifestKind,
    /// When `true`, decoupled from default `--ci-local` (executed only with `--eval`).
    pub decoupled_eval: bool,
    /// Required lockfile path for `IsolatedWorkspace` (`None` for `FuzzHarness`).
    pub lockfile_rel: Option<&'static str>,
    /// Required `deny.toml` path for `IsolatedWorkspace` (`None` for `FuzzHarness`).
    pub deny_toml_rel: Option<&'static str>,
    /// Required `cargo test` invocation token verified in `.github/workflows/ci.yml`.
    pub ci_test_token: Option<&'static str>,
    /// Required `cargo clippy` invocation token verified in `.github/workflows/ci.yml`.
    pub ci_clippy_token: Option<&'static str>,
    /// Required `cargo deny` invocation token verified in `.github/workflows/ci.yml`.
    pub ci_deny_token: Option<&'static str>,
    /// Whether `--ci-local` runs `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps`.
    pub run_rustdoc: bool,
    /// Extra arguments passed to `cargo test --locked --manifest-path ...` in `--ci-local`.
    pub test_args: &'static [&'static str],
    /// Whether `--ci-local` also executes `--doc` tests for this workspace.
    pub run_doctests: bool,
}

/// Registered non-root standalone Cargo manifests enforced by bidirectional tree discovery and
/// four-way lockstep verification.
pub const SUB_MANIFESTS: &[SubManifestSpec] = &[
    SubManifestSpec {
        dir: "archive/eval/candle_eval",
        manifest_rel: "archive/eval/candle_eval/Cargo.toml",
        kind: SubManifestKind::IsolatedWorkspace,
        decoupled_eval: true,
        lockfile_rel: Some("archive/eval/candle_eval/Cargo.lock"),
        deny_toml_rel: Some("archive/eval/candle_eval/deny.toml"),
        ci_test_token: Some(
            "cargo test --locked --manifest-path archive/eval/candle_eval/Cargo.toml",
        ),
        ci_clippy_token: Some(
            "cargo clippy --locked --manifest-path archive/eval/candle_eval/Cargo.toml",
        ),
        ci_deny_token: Some(concat!(
            "cargo deny --locked --manifest-path archive/eval/candle_eval/Cargo.toml ",
            "--config archive/eval/candle_eval/deny.toml"
        )),
        run_rustdoc: false,
        test_args: &["--lib", "--bins"],
        run_doctests: false,
    },
    SubManifestSpec {
        dir: "fuzz",
        manifest_rel: "fuzz/Cargo.toml",
        kind: SubManifestKind::FuzzHarness,
        decoupled_eval: false,
        lockfile_rel: None,
        deny_toml_rel: None,
        ci_test_token: None,
        ci_clippy_token: None,
        ci_deny_token: None,
        run_rustdoc: false,
        test_args: &[],
        run_doctests: false,
    },
];

/// Architectural tier of an active workspace crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceTier {
    /// Domain-agnostic pure core substrate under `substrate/`.
    CoreRuntime,
    /// Official environment-independent adapter under `adapters/`.
    Adapter,
    /// Permanently frozen single-capability OS/crypto realization layer under `platform/`.
    Platform,
    /// Official application wiring under `apps/liminika/`.
    App,
    /// Repository verification and automation tooling (`xtask`).
    Tooling,
}

impl WorkspaceTier {
    /// Human-readable Markdown inventory label for this tier.
    pub const fn label(self) -> &'static str {
        match self {
            Self::CoreRuntime => "Pure Substrate (`substrate/`)",
            Self::Adapter => "Pure Adapter (`adapters/`)",
            Self::Platform => "Platform Layer (`platform/`)",
            Self::App => "Official App (`apps/liminika/`)",
            Self::Tooling => "Tooling (`xtask/`)",
        }
    }
}

/// Self-declared role inside `[package.metadata.liminika]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrateRole {
    /// Domain-agnostic core substrate crate under `substrate/`.
    CoreRuntime,
    /// Environment-independent pure adapter crate under `adapters/` (`0 std::fs`, `0 ext`, WASM).
    PortableAdapter,
    /// Workload adapter crate under `adapters/` (`0 unsafe`, `0 ext`, `0 std::fs`, WASM).
    WorkloadAdapter,
    /// Single-capability OS or cryptographic realization layer under `platform/`.
    PlatformLayer,
    /// Application wiring shell under `apps/`.
    AppShell,
    /// Verification envelope tooling crate (`xtask`).
    Tooling,
}

impl CrateRole {
    /// Canonical TOML string representation in `[package.metadata.liminika].role`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CoreRuntime => "core_runtime",
            Self::PortableAdapter => "portable_adapter",
            Self::WorkloadAdapter => "workload_adapter",
            Self::PlatformLayer => "platform_layer",
            Self::AppShell => "app_shell",
            Self::Tooling => "tooling",
        }
    }

    /// Parses a canonical role string from `[package.metadata.liminika].role`.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "core_runtime" => Some(Self::CoreRuntime),
            "portable_adapter" => Some(Self::PortableAdapter),
            "workload_adapter" => Some(Self::WorkloadAdapter),
            "platform_layer" => Some(Self::PlatformLayer),
            "app_shell" => Some(Self::AppShell),
            "tooling" => Some(Self::Tooling),
            _ => None,
        }
    }

    /// Expected [`WorkspaceTier`] implied by this role.
    pub const fn tier(self) -> WorkspaceTier {
        match self {
            Self::CoreRuntime => WorkspaceTier::CoreRuntime,
            Self::PortableAdapter | Self::WorkloadAdapter => WorkspaceTier::Adapter,
            Self::PlatformLayer => WorkspaceTier::Platform,
            Self::AppShell => WorkspaceTier::App,
            Self::Tooling => WorkspaceTier::Tooling,
        }
    }
}

/// Self-declared conformance profile inside `[package.metadata.liminika].envelope_profile`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvelopeProfile {
    /// `#![no_std]`, zero-float, zero-ext, zero-unsafe, WASM core micro crate (`Lv.0..=Lv.2`).
    CoreNoStd,
    /// `std`, zero-fs, zero-ext, zero-unsafe, WASM core substrate (`spec`, `codec`, `runtime`).
    CoreStdPure,
    /// `std`, zero-float, zero-ext, audited C-ABI FFI boundary (`ffi`).
    CoreFfiAudited,
    /// Core-grade pure adapter (`0 unsafe`, `0 std::fs`, `0 ext`, WASM, domain-agnostic vocab).
    PortableAdapter,
    /// Pure workload adapter (`0 unsafe`, `0 ext`, `0 std::fs`, WASM, optional runtime gate).
    WorkloadAdapter,
    /// Single-capability physical realization crate (`platform/{fs,crypto,net,process}`).
    PlatformLayer,
    /// Official CLI binary application (`apps/liminika/cli`).
    AppCli,
    /// Official runtime application library (`apps/liminika/llama`).
    AppShell,
    /// Zero-dependency verification envelope runner (`xtask`).
    VerificationEnvelope,
}

impl EnvelopeProfile {
    /// Canonical TOML string representation in `[package.metadata.liminika].envelope_profile`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CoreNoStd => "core_no_std",
            Self::CoreStdPure => "core_std_pure",
            Self::CoreFfiAudited => "core_ffi_audited",
            Self::PortableAdapter => "portable_adapter",
            Self::WorkloadAdapter => "workload_adapter",
            Self::PlatformLayer => "platform_layer",
            Self::AppCli => "app_cli",
            Self::AppShell => "app_shell",
            Self::VerificationEnvelope => "verification_envelope",
        }
    }

    /// Parses a canonical profile string from `[package.metadata.liminika].envelope_profile`.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "core_no_std" => Some(Self::CoreNoStd),
            "core_std_pure" => Some(Self::CoreStdPure),
            "core_ffi_audited" => Some(Self::CoreFfiAudited),
            "portable_adapter" => Some(Self::PortableAdapter),
            "workload_adapter" => Some(Self::WorkloadAdapter),
            "platform_layer" => Some(Self::PlatformLayer),
            "app_cli" => Some(Self::AppCli),
            "app_shell" => Some(Self::AppShell),
            "verification_envelope" => Some(Self::VerificationEnvelope),
            _ => None,
        }
    }

    /// Required [`CrateRole`] for this conformance profile.
    pub const fn expected_role(self) -> CrateRole {
        match self {
            Self::CoreNoStd | Self::CoreStdPure | Self::CoreFfiAudited => CrateRole::CoreRuntime,
            Self::PortableAdapter => CrateRole::PortableAdapter,
            Self::WorkloadAdapter => CrateRole::WorkloadAdapter,
            Self::PlatformLayer => CrateRole::PlatformLayer,
            Self::AppCli | Self::AppShell => CrateRole::AppShell,
            Self::VerificationEnvelope => CrateRole::Tooling,
        }
    }

    /// Required [`UnsafePolicy`] for this conformance profile.
    pub const fn expected_unsafe_policy(self) -> UnsafePolicy {
        match self {
            Self::CoreFfiAudited => UnsafePolicy::AuditedFfi,
            _ => UnsafePolicy::Forbid,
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

impl UnsafePolicy {
    /// Canonical TOML string representation in `[package.metadata.liminika].unsafe_policy`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Forbid => "forbid",
            Self::AuditedFfi => "audited_ffi",
        }
    }

    /// Parses a canonical unsafe policy string from `[package.metadata.liminika].unsafe_policy`.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "forbid" => Some(Self::Forbid),
            "audited_ffi" => Some(Self::AuditedFfi),
            _ => None,
        }
    }
}

/// Vocabulary isolation policy enforced for a workspace crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VocabPolicy {
    /// Strictly domain-agnostic: blocks global banned terms and all external domain vocabularies
    /// (LLM/ML, network/web, DB/storage, GUI/game/media, cloud/async).
    CoreDomainAgnostic,
    /// Adapter/app-level: blocks global banned terms and spatial `field`/`fields` while permitting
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
    /// Subdirectory under `src/` where runtime-gated modules reside (e.g., `"runtime_adapter"`).
    pub adapter_subdir: &'static str,
    /// Crate/module identifiers that must carry `#[cfg(feature = "<feature_name>")]` in `src/lib.rs`.
    pub lib_guarded_idents: &'static [&'static str],
    /// Crate identifiers forbidden inside non-runtime `src/` modules.
    pub non_adapter_forbidden_idents: &'static [&'static str],
}

/// Single-source-of-truth specification for an active workspace crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrateSpec {
    /// Repository-relative directory path (e.g., `"substrate/abstraction/liminal"`).
    pub dir: &'static str,
    /// Cargo package name (e.g., `"liminika-liminal"`).
    pub pkg_name: &'static str,
    /// Rust crate identifier (e.g., `"liminika_liminal"`).
    pub ident_name: &'static str,
    /// Architectural tier (`CoreRuntime`, `Adapter`, `Platform`, `App`, or `Tooling`).
    pub tier: WorkspaceTier,
    /// Self-declared role verified against `[package.metadata.liminika].role`.
    pub role: CrateRole,
    /// Self-declared conformance profile verified against `[package.metadata.liminika]`.
    pub envelope_profile: EnvelopeProfile,
    /// Ontological three-role boundary classification.
    pub boundary_role: BoundaryRole,
    /// Orthogonal pure-abstraction family (`Some(...)` strictly for `Rank 0` `Abstraction` crates).
    pub abstraction_family: Option<AbstractionFamily>,
    /// `true` when this crate is a member of root `Cargo.toml` `[workspace].members`.
    pub is_root_member: bool,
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
    /// Declared `Rank 2` thin-shell physical-cutting `src/` files inside `Realization` crates.
    pub thin_shell_src_files: &'static [&'static str],
    /// Explicitly locked `src/` files allowed to reference `std::fs` (Default-Deny otherwise).
    pub allowed_std_fs_src_files: &'static [&'static str],
    /// Explicitly locked `src/` files allowed to reference `std::net` (Default-Deny otherwise).
    pub allowed_std_net_src_files: &'static [&'static str],
    /// Explicitly locked `src/` files allowed to reference non-deterministic OS clocks.
    pub allowed_std_time_src_files: &'static [&'static str],
    /// Explicitly locked `src/` files allowed to reference `std::process` (Default-Deny otherwise).
    pub allowed_std_process_src_files: &'static [&'static str],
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
    /// Optional `--no-default-features` runtime-adapter isolation rules.
    pub runtime_feature_isolation: Option<RuntimeFeatureIsolation>,
}

impl CrateSpec {
    /// Returns the crate-level auto-computed topology rank (`0`, `1`, `2`, or `None` for Envelope).
    pub const fn crate_rank(&self) -> Option<u8> {
        self.boundary_role.rank()
    }

    /// Returns the module-level auto-computed topology rank for `rel_path`.
    pub fn module_rank(&self, rel_path: &str) -> Option<u8> {
        match self.boundary_role {
            BoundaryRole::Abstraction => Some(0),
            BoundaryRole::Interpretation => Some(1),
            BoundaryRole::Realization => {
                if self.thin_shell_src_files.contains(&rel_path) {
                    Some(2)
                } else {
                    Some(1)
                }
            }
            BoundaryRole::Envelope => None,
        }
    }
}

/// Per-crate explicit external dependency allowlists for all four frozen `platform/*` layers
/// (never shared across platform crates; only `platform/crypto` carries audited crypto crates).
pub const ALLOWED_PLATFORM_FS_EXTERNAL_DEPS: &[&str] = &[];

/// Audited permissive external cryptographic crates permitted exclusively in
/// `liminika-platform-crypto`.
pub const ALLOWED_PLATFORM_CRYPTO_EXTERNAL_DEPS: &[&str] = &[
    "blake3",
    "chacha20poly1305",
    "ed25519-dalek",
    "getrandom",
    "subtle",
    "zeroize",
];

/// External dependency allowlist for `liminika-platform-net` (`0` external deps).
pub const ALLOWED_PLATFORM_NET_EXTERNAL_DEPS: &[&str] = &[];

/// External dependency allowlist for `liminika-platform-process` (`0` external deps).
pub const ALLOWED_PLATFORM_PROCESS_EXTERNAL_DEPS: &[&str] = &[];

/// Runtime-adapter feature-isolation rule for `adapters/llm`.
pub const LLM_RUNTIME_ISOLATION: RuntimeFeatureIsolation = RuntimeFeatureIsolation {
    feature_name: "runtime",
    adapter_subdir: "runtime_adapter",
    lib_guarded_idents: &[
        "runtime_adapter",
        "liminika_codec",
        "liminika_runtime",
        "liminika_spec",
    ],
    non_adapter_forbidden_idents: &[
        "liminika_spec",
        "liminika_codec",
        "liminika_runtime",
        "liminika_platform_fs",
        "liminika_platform_crypto",
        "liminika_platform_net",
        "liminika_platform_process",
        "liminika_cli",
        "liminika_ffi",
    ],
};

/// Retired Law R3 rank-inversion ratchet (`0` exceptions across the entire workspace).
pub const LEGACY_R3_RANK_INVERSION_EXCEPTIONS: &[(&str, &str)] = &[];

/// Single-source-of-truth table of all active root workspace crates (`16` members).
pub const WORKSPACE_CRATES: &[CrateSpec] = &[
    CrateSpec {
        dir: "substrate/abstraction/liminal",
        pkg_name: "liminika-liminal",
        ident_name: "liminika_liminal",
        tier: WorkspaceTier::CoreRuntime,
        role: CrateRole::CoreRuntime,
        envelope_profile: EnvelopeProfile::CoreNoStd,
        boundary_role: BoundaryRole::Abstraction,
        abstraction_family: Some(AbstractionFamily::CoreBoundary),
        is_root_member: true,
        node_id: "Lv0",
        level: "Lv.0",
        allowed_internal_deps: &[],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: true,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: true,
        zero_fs: true,
        thin_shell_src_files: &[],
        allowed_std_fs_src_files: &[],
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: &[],
        allowed_std_process_src_files: &[],
        wasm_compatible: true,
        single_invariants_ledger: true,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "substrate/abstraction/kernel",
        pkg_name: "liminika-kernel",
        ident_name: "liminika_kernel",
        tier: WorkspaceTier::CoreRuntime,
        role: CrateRole::CoreRuntime,
        envelope_profile: EnvelopeProfile::CoreNoStd,
        boundary_role: BoundaryRole::Abstraction,
        abstraction_family: Some(AbstractionFamily::CoreBoundary),
        is_root_member: true,
        node_id: "Lv1",
        level: "Lv.1",
        allowed_internal_deps: &["liminika-liminal"],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: true,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: true,
        zero_fs: true,
        thin_shell_src_files: &[],
        allowed_std_fs_src_files: &[],
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: &[],
        allowed_std_process_src_files: &[],
        wasm_compatible: true,
        single_invariants_ledger: true,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "substrate/abstraction/core",
        pkg_name: "liminika-core",
        ident_name: "liminika_core",
        tier: WorkspaceTier::CoreRuntime,
        role: CrateRole::CoreRuntime,
        envelope_profile: EnvelopeProfile::CoreNoStd,
        boundary_role: BoundaryRole::Abstraction,
        abstraction_family: Some(AbstractionFamily::CoreBoundary),
        is_root_member: true,
        node_id: "Lv2",
        level: "Lv.2",
        allowed_internal_deps: &["liminika-liminal", "liminika-kernel"],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: true,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: true,
        zero_fs: true,
        thin_shell_src_files: &[],
        allowed_std_fs_src_files: &[],
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: &[],
        allowed_std_process_src_files: &[],
        wasm_compatible: true,
        single_invariants_ledger: true,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "substrate/interpretation/spec",
        pkg_name: "liminika-spec",
        ident_name: "liminika_spec",
        tier: WorkspaceTier::CoreRuntime,
        role: CrateRole::CoreRuntime,
        envelope_profile: EnvelopeProfile::CoreStdPure,
        boundary_role: BoundaryRole::Interpretation,
        abstraction_family: None,
        is_root_member: true,
        node_id: "Spec",
        level: "Lv.3 Spec",
        allowed_internal_deps: &[],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: true,
        zero_fs: true,
        thin_shell_src_files: &[],
        allowed_std_fs_src_files: &[],
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: &[],
        allowed_std_process_src_files: &[],
        wasm_compatible: true,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "substrate/interpretation/codec",
        pkg_name: "liminika-codec",
        ident_name: "liminika_codec",
        tier: WorkspaceTier::CoreRuntime,
        role: CrateRole::CoreRuntime,
        envelope_profile: EnvelopeProfile::CoreStdPure,
        boundary_role: BoundaryRole::Interpretation,
        abstraction_family: None,
        is_root_member: true,
        node_id: "Codec",
        level: "Lv.3 Codec",
        allowed_internal_deps: &[
            "liminika-liminal",
            "liminika-kernel",
            "liminika-core",
            "liminika-spec",
        ],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: true,
        zero_fs: true,
        thin_shell_src_files: &[],
        allowed_std_fs_src_files: &[],
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: &[],
        allowed_std_process_src_files: &[],
        wasm_compatible: true,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "substrate/interpretation/runtime",
        pkg_name: "liminika-runtime",
        ident_name: "liminika_runtime",
        tier: WorkspaceTier::CoreRuntime,
        role: CrateRole::CoreRuntime,
        envelope_profile: EnvelopeProfile::CoreStdPure,
        boundary_role: BoundaryRole::Interpretation,
        abstraction_family: None,
        is_root_member: true,
        node_id: "Runtime",
        level: "Lv.3 Runtime",
        allowed_internal_deps: &[
            "liminika-liminal",
            "liminika-kernel",
            "liminika-core",
            "liminika-codec",
        ],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: true,
        thin_shell_src_files: &[],
        allowed_std_fs_src_files: &[],
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: &[],
        allowed_std_process_src_files: &[],
        wasm_compatible: true,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "substrate/interpretation/ffi",
        pkg_name: "liminika-ffi",
        ident_name: "liminika_ffi",
        tier: WorkspaceTier::CoreRuntime,
        role: CrateRole::CoreRuntime,
        envelope_profile: EnvelopeProfile::CoreFfiAudited,
        boundary_role: BoundaryRole::Interpretation,
        abstraction_family: None,
        is_root_member: true,
        node_id: "Ffi",
        level: "Lv.3 FFI",
        allowed_internal_deps: &["liminika-liminal", "liminika-kernel", "liminika-core"],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: false,
        unsafe_policy: UnsafePolicy::AuditedFfi,
        zero_float: true,
        zero_fs: true,
        thin_shell_src_files: &[],
        allowed_std_fs_src_files: &[],
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: &[],
        allowed_std_process_src_files: &[],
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
        role: CrateRole::PortableAdapter,
        envelope_profile: EnvelopeProfile::PortableAdapter,
        boundary_role: BoundaryRole::Abstraction,
        abstraction_family: Some(AbstractionFamily::ProjectionMath),
        is_root_member: true,
        node_id: "AdapterProjection",
        level: "Adapter Projection",
        allowed_internal_deps: &[],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: true,
        thin_shell_src_files: &[],
        allowed_std_fs_src_files: &[],
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: &[],
        allowed_std_process_src_files: &[],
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
        role: CrateRole::WorkloadAdapter,
        envelope_profile: EnvelopeProfile::WorkloadAdapter,
        boundary_role: BoundaryRole::Interpretation,
        abstraction_family: None,
        is_root_member: true,
        node_id: "AdapterLlm",
        level: "Adapter LLM",
        allowed_internal_deps: &[
            "liminika-liminal",
            "liminika-kernel",
            "liminika-core",
            "liminika-spec",
            "liminika-runtime",
            "liminika-projection",
        ],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: true,
        thin_shell_src_files: &[],
        allowed_std_fs_src_files: &[],
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: &[],
        allowed_std_process_src_files: &[],
        wasm_compatible: true,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::AdapterGlobalOnly,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: Some(LLM_RUNTIME_ISOLATION),
    },
    CrateSpec {
        dir: "platform/fs",
        pkg_name: "liminika-platform-fs",
        ident_name: "liminika_platform_fs",
        tier: WorkspaceTier::Platform,
        role: CrateRole::PlatformLayer,
        envelope_profile: EnvelopeProfile::PlatformLayer,
        boundary_role: BoundaryRole::Realization,
        abstraction_family: None,
        is_root_member: true,
        node_id: "PlatformFs",
        level: "Platform FS",
        allowed_internal_deps: &["liminika-codec"],
        allowed_external_deps: ALLOWED_PLATFORM_FS_EXTERNAL_DEPS,
        zero_external_deps_transitive: true,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: false,
        thin_shell_src_files: &["platform/fs/src/fs_io.rs", "platform/fs/src/path_guard.rs"],
        allowed_std_fs_src_files: &["platform/fs/src/fs_io.rs", "platform/fs/src/path_guard.rs"],
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: &[],
        allowed_std_process_src_files: &[],
        wasm_compatible: false,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "platform/crypto",
        pkg_name: "liminika-platform-crypto",
        ident_name: "liminika_platform_crypto",
        tier: WorkspaceTier::Platform,
        role: CrateRole::PlatformLayer,
        envelope_profile: EnvelopeProfile::PlatformLayer,
        boundary_role: BoundaryRole::Realization,
        abstraction_family: None,
        is_root_member: true,
        node_id: "PlatformCrypto",
        level: "Platform Crypto",
        allowed_internal_deps: &["liminika-codec"],
        allowed_external_deps: ALLOWED_PLATFORM_CRYPTO_EXTERNAL_DEPS,
        zero_external_deps_transitive: false,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: true,
        thin_shell_src_files: &["platform/crypto/src/lib.rs"],
        allowed_std_fs_src_files: &[],
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: &[],
        allowed_std_process_src_files: &[],
        wasm_compatible: false,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "platform/net",
        pkg_name: "liminika-platform-net",
        ident_name: "liminika_platform_net",
        tier: WorkspaceTier::Platform,
        role: CrateRole::PlatformLayer,
        envelope_profile: EnvelopeProfile::PlatformLayer,
        boundary_role: BoundaryRole::Realization,
        abstraction_family: None,
        is_root_member: true,
        node_id: "PlatformNet",
        level: "Platform Net",
        allowed_internal_deps: &["liminika-codec"],
        allowed_external_deps: ALLOWED_PLATFORM_NET_EXTERNAL_DEPS,
        zero_external_deps_transitive: true,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: true,
        thin_shell_src_files: &["platform/net/src/transport.rs"],
        allowed_std_fs_src_files: &[],
        allowed_std_net_src_files: &["platform/net/src/transport.rs"],
        allowed_std_time_src_files: &["platform/net/src/transport.rs"],
        allowed_std_process_src_files: &[],
        wasm_compatible: false,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::AdapterGlobalOnly,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "platform/process",
        pkg_name: "liminika-platform-process",
        ident_name: "liminika_platform_process",
        tier: WorkspaceTier::Platform,
        role: CrateRole::PlatformLayer,
        envelope_profile: EnvelopeProfile::PlatformLayer,
        boundary_role: BoundaryRole::Realization,
        abstraction_family: None,
        is_root_member: true,
        node_id: "PlatformProcess",
        level: "Platform Process",
        allowed_internal_deps: &["liminika-codec"],
        allowed_external_deps: ALLOWED_PLATFORM_PROCESS_EXTERNAL_DEPS,
        zero_external_deps_transitive: true,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: false,
        thin_shell_src_files: &[
            "platform/process/src/acl.rs",
            "platform/process/src/launcher.rs",
        ],
        allowed_std_fs_src_files: &["platform/process/src/acl.rs"],
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: &[],
        allowed_std_process_src_files: &[
            "platform/process/src/acl.rs",
            "platform/process/src/launcher.rs",
        ],
        wasm_compatible: false,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "apps/liminika/cli",
        pkg_name: "liminika-cli",
        ident_name: "liminika_cli",
        tier: WorkspaceTier::App,
        role: CrateRole::AppShell,
        envelope_profile: EnvelopeProfile::AppCli,
        boundary_role: BoundaryRole::Realization,
        abstraction_family: None,
        is_root_member: true,
        node_id: "AppCli",
        level: "App CLI",
        allowed_internal_deps: &[
            "liminika-liminal",
            "liminika-kernel",
            "liminika-core",
            "liminika-spec",
            "liminika-runtime",
            "liminika-platform-fs",
            "liminika-platform-crypto",
            "liminika-platform-process",
            "liminika-kit",
        ],
        allowed_external_deps: &[],
        zero_external_deps_transitive: false,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: false,
        thin_shell_src_files: &["apps/liminika/cli/src/main.rs"],
        allowed_std_fs_src_files: &[],
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: &[],
        allowed_std_process_src_files: &["apps/liminika/cli/src/main.rs"],
        wasm_compatible: false,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: true,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "apps/liminika/kit",
        pkg_name: "liminika-kit",
        ident_name: "liminika_kit",
        tier: WorkspaceTier::App,
        role: CrateRole::AppShell,
        envelope_profile: EnvelopeProfile::AppShell,
        boundary_role: BoundaryRole::Realization,
        abstraction_family: None,
        is_root_member: true,
        node_id: "AppKit",
        level: "App Kit",
        allowed_internal_deps: &[
            "liminika-spec",
            "liminika-runtime",
            "liminika-llm",
            "liminika-platform-fs",
            "liminika-platform-crypto",
            "liminika-platform-net",
            "liminika-platform-process",
            "liminika-llama",
        ],
        allowed_external_deps: &[],
        zero_external_deps_transitive: false,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: false,
        thin_shell_src_files: &[],
        allowed_std_fs_src_files: &[],
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: &[],
        allowed_std_process_src_files: &[],
        wasm_compatible: false,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::AdapterGlobalOnly,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "apps/liminika/llama",
        pkg_name: "liminika-llama",
        ident_name: "liminika_llama",
        tier: WorkspaceTier::App,
        role: CrateRole::AppShell,
        envelope_profile: EnvelopeProfile::AppShell,
        boundary_role: BoundaryRole::Realization,
        abstraction_family: None,
        is_root_member: true,
        node_id: "AppLlama",
        level: "App Llama",
        allowed_internal_deps: &[
            "liminika-liminal",
            "liminika-kernel",
            "liminika-runtime",
            "liminika-llm",
            "liminika-platform-net",
            "liminika-platform-process",
        ],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: true,
        thin_shell_src_files: &["apps/liminika/llama/src/transport.rs"],
        allowed_std_fs_src_files: &[],
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: &[],
        allowed_std_process_src_files: &[],
        wasm_compatible: false,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::AdapterGlobalOnly,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    },
    CrateSpec {
        dir: "xtask",
        pkg_name: "xtask",
        ident_name: "xtask",
        tier: WorkspaceTier::Tooling,
        role: CrateRole::Tooling,
        envelope_profile: EnvelopeProfile::VerificationEnvelope,
        boundary_role: BoundaryRole::Envelope,
        abstraction_family: None,
        is_root_member: true,
        node_id: "Xtask",
        level: "Tooling",
        allowed_internal_deps: &[],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: false,
        thin_shell_src_files: &[],
        allowed_std_fs_src_files: &[],
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: &[],
        allowed_std_process_src_files: &[],
        wasm_compatible: false,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::ToolingExempt,
        has_lib: false,
        has_bin: true,
        runtime_feature_isolation: None,
    },
];

/// Epistemic ring layer in the circular 4-layer model
/// (`Human <-> Envelope <-> System(R0/R1/R2) <-> Physical`), where every tracked repository file
/// belongs deterministically to a single path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CircularLayer {
    /// Outer deterministic verification, governance, documentation, and frozen archive shell.
    Envelope,
    /// System Rank 0 pure formal abstraction (`substrate/abstraction/*`, `adapters/projection`).
    SystemR0,
    /// System Rank 1 pure interpretation (`substrate/interpretation/*`, `adapters/llm`, `ffi/`).
    SystemR1,
    /// System Rank 2 physical realization and application wiring (`platform/*`, `apps/*`).
    SystemR2,
}

impl CircularLayer {
    /// Human-readable label rendered in `docs/maps/ARCHITECTURE_MAP.md`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Envelope => "Envelope",
            Self::SystemR0 => "System R0 (Abstraction)",
            Self::SystemR1 => "System R1 (Interpretation)",
            Self::SystemR2 => "System R2 (Realization)",
        }
    }
}

/// Deterministically classifies a repository-relative POSIX path into `(CircularLayer, circular_path)`.
/// Returns `None` for any floating/unclassified file or directory so `tree_audit` fails closed.
pub fn classify_circular_path(rel: &str) -> Option<(CircularLayer, String)> {
    for spec in WORKSPACE_CRATES {
        let prefix = format!("{}/", spec.dir);
        if rel.starts_with(&prefix) {
            let short = spec.dir.rsplit('/').next().unwrap_or(spec.dir);
            return match spec.tier {
                WorkspaceTier::Tooling => {
                    Some((CircularLayer::Envelope, format!("envelope/{short}")))
                }
                WorkspaceTier::CoreRuntime | WorkspaceTier::Adapter => match spec.boundary_role {
                    BoundaryRole::Abstraction => {
                        Some((CircularLayer::SystemR0, format!("r0/{short}")))
                    }
                    BoundaryRole::Interpretation => {
                        Some((CircularLayer::SystemR1, format!("r1/{short}")))
                    }
                    _ => None,
                },
                WorkspaceTier::Platform => Some((CircularLayer::SystemR2, format!("r2/{short}"))),
                WorkspaceTier::App => Some((CircularLayer::SystemR2, format!("app/{short}"))),
            };
        }
    }
    if rel == "apps/liminika/models/.gitkeep" {
        return Some((CircularLayer::SystemR2, "app/models".to_string()));
    }
    if rel.starts_with("ffi/") {
        return Some((CircularLayer::SystemR1, "ffi".to_string()));
    }
    if let Some(rest) = rel.strip_prefix("docs/") {
        let sub = rest.split('/').next()?;
        if matches!(sub, "maps" | "specs" | "guides" | "paper") && rest.contains('/') {
            return Some((CircularLayer::Envelope, format!("docs/{sub}")));
        }
        return None;
    }
    if let Some(rest) = rel.strip_prefix("archive/") {
        let sub = rest.split('/').next()?;
        if matches!(sub, "eval" | "fixtures") && rest.contains('/') {
            return Some((CircularLayer::Envelope, format!("archive/{sub}")));
        }
        return None;
    }
    if rel.starts_with("examples/") {
        return Some((CircularLayer::Envelope, "examples".to_string()));
    }
    if rel.starts_with("fuzz/") {
        return Some((CircularLayer::Envelope, "fuzz".to_string()));
    }
    if rel.starts_with(".github/") {
        return Some((CircularLayer::Envelope, "envelope/ci".to_string()));
    }
    if rel.starts_with(".cargo/")
        || matches!(
            rel,
            "Cargo.toml"
                | "Cargo.lock"
                | "deny.toml"
                | ".clang-format"
                | ".editorconfig"
                | ".gitattributes"
                | ".gitignore"
        )
    {
        return Some((CircularLayer::Envelope, "envelope/workspace".to_string()));
    }
    if matches!(
        rel,
        "AGENTS.md"
            | "CITATION.cff"
            | "CONTRIBUTING.md"
            | "LICENSE-APACHE"
            | "LICENSE-CC-BY-4.0"
            | "LICENSE-MIT"
            | "LICENSE.md"
            | "README.md"
            | "README_ja.md"
    ) {
        return Some((CircularLayer::Envelope, "envelope/governance".to_string()));
    }
    None
}

/// Canonical path of the auto-generated workspace architecture map checked for staleness.
pub const ARCHITECTURE_MAP_REL_PATH: &str = "docs/maps/ARCHITECTURE_MAP.md";

/// Canonical path of the auto-generated verification envelope map checked for staleness.
pub const VERIFICATION_MAP_REL_PATH: &str = "docs/maps/VERIFICATION_MAP.md";

/// Canonical path of the auto-generated topological excision map checked for staleness.
pub const EXCISION_MAP_REL_PATH: &str = "docs/maps/EXCISION_MAP.md";

/// Canonical path of the auto-generated boundary cell witness map checked for staleness.
pub const BOUNDARY_CELL_MAP_REL_PATH: &str = "docs/maps/BOUNDARY_CELL_MAP.md";

/// Canonical `Lv.0` wire-protocol constants SSOT read by map renderers for ABI version display.
pub const WIRE_SSOT_REL_PATH: &str = "substrate/abstraction/liminal/src/invariants.rs";
