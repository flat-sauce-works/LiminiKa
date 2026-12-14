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
    /// `0 std::fs` except explicitly locked legacy exceptions).
    Interpretation,
    /// Physical realization and cutting layer (disk, process, or loopback TCP, with `std::net`
    /// confined strictly to declared transport modules).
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

/// Orthogonal pure-abstraction domain governing Relative Topology Law R1 (`Rank 0 -> Rank 0`
/// dependencies are allowed strictly within the same domain; cross-domain resonance must pass
/// through a `Rank 1` Interpretation gateway).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbstractionDomain {
    /// Domain-agnostic core boundary lattice & kernel substrate (`liminal`, `kernel`, `core`).
    CoreBoundary,
    /// Domain-agnostic continuous projection & spectral math (`adapters/projection`).
    ProjectionMath,
}

impl AbstractionDomain {
    /// Human-readable domain label rendered in `ARCHITECTURE_MAP.md`.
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
    /// CI coverage, and `--ci-local` execution.
    IsolatedWorkspace,
    /// Standalone `cargo-fuzz` harness requiring strictly zero tracked `Cargo.lock`.
    FuzzHarness,
}

/// Single-source-of-truth declaration for a non-root standalone Cargo manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubManifestSpec {
    /// Repository-relative directory (e.g., `"bridges/llama"`).
    pub dir: &'static str,
    /// Repository-relative manifest path (e.g., `"bridges/llama/Cargo.toml"`).
    pub manifest_rel: &'static str,
    /// Structural kind (`IsolatedWorkspace` or `FuzzHarness`).
    pub kind: SubManifestKind,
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
        dir: "eval/candle_eval",
        manifest_rel: "eval/candle_eval/Cargo.toml",
        kind: SubManifestKind::IsolatedWorkspace,
        lockfile_rel: Some("eval/candle_eval/Cargo.lock"),
        deny_toml_rel: Some("eval/candle_eval/deny.toml"),
        ci_test_token: Some("cargo test --locked --manifest-path eval/candle_eval/Cargo.toml"),
        ci_clippy_token: Some("cargo clippy --locked --manifest-path eval/candle_eval/Cargo.toml"),
        ci_deny_token: Some(
            "cargo deny --locked --manifest-path eval/candle_eval/Cargo.toml --config eval/candle_eval/deny.toml",
        ),
        run_rustdoc: false,
        test_args: &["--lib", "--bins"],
        run_doctests: false,
    },
    SubManifestSpec {
        dir: "bridges/llama",
        manifest_rel: "bridges/llama/Cargo.toml",
        kind: SubManifestKind::IsolatedWorkspace,
        lockfile_rel: Some("bridges/llama/Cargo.lock"),
        deny_toml_rel: Some("bridges/llama/deny.toml"),
        ci_test_token: Some("cargo test --locked --manifest-path bridges/llama/Cargo.toml"),
        ci_clippy_token: Some("cargo clippy --locked --manifest-path bridges/llama/Cargo.toml"),
        ci_deny_token: Some(
            "cargo deny --locked --manifest-path bridges/llama/Cargo.toml --config bridges/llama/deny.toml",
        ),
        run_rustdoc: true,
        test_args: &["--all-targets"],
        run_doctests: true,
    },
    SubManifestSpec {
        dir: "fuzz",
        manifest_rel: "fuzz/Cargo.toml",
        kind: SubManifestKind::FuzzHarness,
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
    /// Domain-agnostic core runtime under `crates/`.
    CoreRuntime,
    /// Official environment-independent adapter under `adapters/`.
    Adapter,
    /// Environment-dependent integration shell under `bridges/` (`0 unsafe` by default).
    RuntimeBridge,
    /// Repository verification and automation tooling.
    Tooling,
}

impl WorkspaceTier {
    /// Human-readable Markdown inventory label for this tier.
    pub const fn label(self) -> &'static str {
        match self {
            Self::CoreRuntime => "Core Runtime (`crates/`)",
            Self::Adapter => "Official Adapter (`adapters/`)",
            Self::RuntimeBridge => "Runtime Bridge (`bridges/`)",
            Self::Tooling => "Tooling",
        }
    }
}

/// Self-declared role inside `[package.metadata.liminika]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrateRole {
    /// Domain-agnostic core runtime crate under `crates/`.
    CoreRuntime,
    /// Environment-independent pure adapter crate under `adapters/` (`0 std::fs`, `0 ext`, WASM).
    PortableAdapter,
    /// Domain adapter crate under `adapters/` (`0 unsafe`, `0 direct ext`, feature-gated runtime).
    DomainAdapter,
    /// Environment-dependent bridge shell under `bridges/` (`0 unsafe` default, FFI opt-in).
    RuntimeBridge,
    /// Verification envelope tooling crate (`xtask`).
    Tooling,
}

impl CrateRole {
    /// Canonical TOML string representation in `[package.metadata.liminika].role`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CoreRuntime => "core_runtime",
            Self::PortableAdapter => "portable_adapter",
            Self::DomainAdapter => "domain_adapter",
            Self::RuntimeBridge => "runtime_bridge",
            Self::Tooling => "tooling",
        }
    }

    /// Parses a canonical role string from `[package.metadata.liminika].role`.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "core_runtime" => Some(Self::CoreRuntime),
            "portable_adapter" => Some(Self::PortableAdapter),
            "domain_adapter" => Some(Self::DomainAdapter),
            "runtime_bridge" => Some(Self::RuntimeBridge),
            "tooling" => Some(Self::Tooling),
            _ => None,
        }
    }

    /// Expected [`WorkspaceTier`] implied by this role.
    pub const fn tier(self) -> WorkspaceTier {
        match self {
            Self::CoreRuntime => WorkspaceTier::CoreRuntime,
            Self::PortableAdapter | Self::DomainAdapter => WorkspaceTier::Adapter,
            Self::RuntimeBridge => WorkspaceTier::RuntimeBridge,
            Self::Tooling => WorkspaceTier::Tooling,
        }
    }
}

/// Self-declared conformance profile inside `[package.metadata.liminika].envelope_profile`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvelopeProfile {
    /// `#![no_std]`, zero-float, zero-ext, zero-unsafe, WASM core micro crate (`Lv.0..=Lv.2`).
    CoreNoStd,
    /// `std`, zero-fs, zero-ext, zero-unsafe, WASM core substrate (`spec`, `host`).
    CoreStdPure,
    /// `std`, zero-unsafe core persistence/crypto crate (`store`).
    CoreStdIo,
    /// `std`, zero-unsafe domain-agnostic CLI dispatcher (`cli`).
    CoreCli,
    /// `std`, zero-float, zero-ext, audited C-ABI FFI boundary (`ffi`).
    CoreFfiAudited,
    /// Core-grade pure adapter (`0 unsafe`, `0 std::fs`, `0 ext`, WASM, domain-agnostic vocab).
    PortableAdapter,
    /// Domain adapter (`0 unsafe`, `0 direct ext`, optional runtime-bridge feature gate).
    DomainAdapter,
    /// Default safe runtime bridge (`0 unsafe` via `#![forbid(unsafe_code)]`).
    RuntimeBridge,
    /// Explicitly audited FFI/language-binding runtime bridge (`crates/ffi`-level constitution).
    RuntimeBridgeFfi,
    /// Zero-dependency verification envelope runner (`xtask`).
    VerificationEnvelope,
}

impl EnvelopeProfile {
    /// Canonical TOML string representation in `[package.metadata.liminika].envelope_profile`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CoreNoStd => "core_no_std",
            Self::CoreStdPure => "core_std_pure",
            Self::CoreStdIo => "core_std_io",
            Self::CoreCli => "core_cli",
            Self::CoreFfiAudited => "core_ffi_audited",
            Self::PortableAdapter => "portable_adapter",
            Self::DomainAdapter => "domain_adapter",
            Self::RuntimeBridge => "runtime_bridge",
            Self::RuntimeBridgeFfi => "runtime_bridge_ffi",
            Self::VerificationEnvelope => "verification_envelope",
        }
    }

    /// Parses a canonical profile string from `[package.metadata.liminika].envelope_profile`.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "core_no_std" => Some(Self::CoreNoStd),
            "core_std_pure" => Some(Self::CoreStdPure),
            "core_std_io" => Some(Self::CoreStdIo),
            "core_cli" => Some(Self::CoreCli),
            "core_ffi_audited" => Some(Self::CoreFfiAudited),
            "portable_adapter" => Some(Self::PortableAdapter),
            "domain_adapter" => Some(Self::DomainAdapter),
            "runtime_bridge" => Some(Self::RuntimeBridge),
            "runtime_bridge_ffi" => Some(Self::RuntimeBridgeFfi),
            "verification_envelope" => Some(Self::VerificationEnvelope),
            _ => None,
        }
    }

    /// Required [`CrateRole`] for this conformance profile.
    pub const fn expected_role(self) -> CrateRole {
        match self {
            Self::CoreNoStd
            | Self::CoreStdPure
            | Self::CoreStdIo
            | Self::CoreCli
            | Self::CoreFfiAudited => CrateRole::CoreRuntime,
            Self::PortableAdapter => CrateRole::PortableAdapter,
            Self::DomainAdapter => CrateRole::DomainAdapter,
            Self::RuntimeBridge | Self::RuntimeBridgeFfi => CrateRole::RuntimeBridge,
            Self::VerificationEnvelope => CrateRole::Tooling,
        }
    }

    /// Required [`UnsafePolicy`] for this conformance profile.
    pub const fn expected_unsafe_policy(self) -> UnsafePolicy {
        match self {
            Self::CoreFfiAudited | Self::RuntimeBridgeFfi => UnsafePolicy::AuditedFfi,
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
    /// Architectural tier (`CoreRuntime`, `Adapter`, `RuntimeBridge`, or `Tooling`).
    pub tier: WorkspaceTier,
    /// Self-declared role verified against `[package.metadata.liminika].role`.
    pub role: CrateRole,
    /// Self-declared conformance profile verified against `[package.metadata.liminika]`.
    pub envelope_profile: EnvelopeProfile,
    /// Ontological three-role boundary classification (`Abstraction` / `Interpretation` /
    /// `Realization` / `Envelope`).
    pub boundary_role: BoundaryRole,
    /// Orthogonal pure-abstraction domain (`Some(...)` strictly for `Rank 0` `Abstraction` crates).
    pub abstraction_domain: Option<AbstractionDomain>,
    /// `true` when this crate is a member of root `Cargo.toml` `[workspace].members`;
    /// `false` for standalone isolated bridge workspaces under `bridges/*`.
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
    /// Explicitly locked `src/` files allowed to reference non-deterministic OS clocks
    /// (`std::time::{Instant, SystemTime, UNIX_EPOCH}`; pure `std::time::Duration` is always allowed).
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
    /// Optional `--no-default-features` runtime-bridge isolation rules.
    pub runtime_feature_isolation: Option<RuntimeFeatureIsolation>,
}

impl CrateSpec {
    /// Returns the crate-level auto-computed topology rank (`0`, `1`, `2`, or `None` for Envelope).
    pub const fn crate_rank(&self) -> Option<u8> {
        self.boundary_role.rank()
    }

    /// Returns the module-level auto-computed topology rank for `rel_path`:
    /// `Realization` crates promote only declared `thin_shell_src_files` to `Rank 2`, while all
    /// pure internal modules of a `Realization` crate remain `Rank 1` Interpretation gateways.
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

/// Explicitly locked legacy `std::fs` exception inside `BoundaryRole::Interpretation` crates.
pub const ALLOWED_INTERPRETATION_STD_FS_FILES: &[&str] =
    &["adapters/llm/src/runtime_bridge/slot_cache.rs"];

/// Explicitly locked legacy `std::time` (OS clock) ratchet inside `adapters/llm` (growth denied).
pub const ALLOWED_LLM_STD_TIME_FILES: &[&str] = &[
    "adapters/llm/src/bridge.rs",
    "adapters/llm/src/corpus.rs",
    "adapters/llm/src/runtime_bridge/slot_cache.rs",
];

/// Explicitly locked legacy `std::process` ratchet inside `adapters/llm` (`slot_cache.rs` PID salt).
pub const ALLOWED_LLM_STD_PROCESS_FILES: &[&str] =
    &["adapters/llm/src/runtime_bridge/slot_cache.rs"];

/// Explicitly locked legacy `std::fs` thin-shell ratchet inside `crates/store` (growth denied).
pub const ALLOWED_STORE_STD_FS_FILES: &[&str] = &[
    "crates/store/src/integrity.rs",
    "crates/store/src/package.rs",
    "crates/store/src/path_guard.rs",
    "crates/store/src/state_io.rs",
];

/// Explicitly locked legacy `std::time` (OS clock) ratchet inside `crates/store` (growth denied).
pub const ALLOWED_STORE_STD_TIME_FILES: &[&str] = &[
    "crates/store/src/package.rs",
    "crates/store/src/state_io.rs",
];

/// Explicitly locked legacy `std::process` ratchet inside `crates/store` (growth denied).
pub const ALLOWED_STORE_STD_PROCESS_FILES: &[&str] = &[
    "crates/store/src/integrity.rs",
    "crates/store/src/package.rs",
    "crates/store/src/state_io.rs",
];

/// Explicitly locked thin-shell files inside `crates/cli`.
pub const ALLOWED_CLI_THIN_SHELL_FILES: &[&str] =
    &["crates/cli/src/commands.rs", "crates/cli/src/main.rs"];

/// Explicitly locked legacy `std::fs` ratchet inside `crates/cli`.
pub const ALLOWED_CLI_STD_FS_FILES: &[&str] = &["crates/cli/src/commands.rs"];

/// Explicitly locked `std::process` entry point inside `crates/cli` (`ExitCode`).
pub const ALLOWED_CLI_STD_PROCESS_FILES: &[&str] = &["crates/cli/src/main.rs"];

/// Explicitly locked physical transport thin-shell file inside `bridges/llama` (sole `std::net`
/// and OS-clock locus; `0 std::fs`, `0 std::process`, `0 unsafe`, `0` Law R2 exceptions).
pub const ALLOWED_BRIDGE_LLAMA_STD_NET_FILES: &[&str] = &["bridges/llama/src/transport.rs"];

/// Legacy Law R2 ratchet: existing mixed I/O + codec files in `crates/store` awaiting thin-shell
/// extraction. All `bridges/*`, `crates/cli`, and future `Realization` crates carry strictly `0`
/// Law R2 exceptions.
pub const LEGACY_R2_THIN_SHELL_RANK0_EXCEPTIONS: &[&str] = &[
    "crates/store/src/integrity.rs",
    "crates/store/src/package.rs",
    "crates/store/src/state_io.rs",
];

/// Legacy Law R3 ratchet: sole permitted `Rank 1 -> Rank 2` dependency (`liminika-llm [runtime] ->
/// liminika-store`). Any new upward rank inversion fails closed immediately.
pub const LEGACY_R3_RANK_INVERSION_EXCEPTIONS: &[(&str, &str)] =
    &[("liminika-llm", "liminika-store")];

/// Single-source-of-truth table of all active workspace and runtime-bridge crates.
///
/// Adding a new core, adapter, or bridge crate requires adding one [`CrateSpec`] entry here; all
/// DAG, lockfile, purity, boundary-role, attribute, zero-`std::fs`/`std::net`, hotspot, and
/// Mermaid diagram gates derive automatically from this table.
pub const WORKSPACE_CRATES: &[CrateSpec] = &[
    CrateSpec {
        dir: "crates/liminal",
        pkg_name: "liminika-liminal",
        ident_name: "liminika_liminal",
        tier: WorkspaceTier::CoreRuntime,
        role: CrateRole::CoreRuntime,
        envelope_profile: EnvelopeProfile::CoreNoStd,
        boundary_role: BoundaryRole::Abstraction,
        abstraction_domain: Some(AbstractionDomain::CoreBoundary),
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
        dir: "crates/kernel",
        pkg_name: "liminika-kernel",
        ident_name: "liminika_kernel",
        tier: WorkspaceTier::CoreRuntime,
        role: CrateRole::CoreRuntime,
        envelope_profile: EnvelopeProfile::CoreNoStd,
        boundary_role: BoundaryRole::Abstraction,
        abstraction_domain: Some(AbstractionDomain::CoreBoundary),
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
        dir: "crates/core",
        pkg_name: "liminika-core",
        ident_name: "liminika_core",
        tier: WorkspaceTier::CoreRuntime,
        role: CrateRole::CoreRuntime,
        envelope_profile: EnvelopeProfile::CoreNoStd,
        boundary_role: BoundaryRole::Abstraction,
        abstraction_domain: Some(AbstractionDomain::CoreBoundary),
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
        dir: "crates/spec",
        pkg_name: "liminika-spec",
        ident_name: "liminika_spec",
        tier: WorkspaceTier::CoreRuntime,
        role: CrateRole::CoreRuntime,
        envelope_profile: EnvelopeProfile::CoreStdPure,
        boundary_role: BoundaryRole::Interpretation,
        abstraction_domain: None,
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
        dir: "crates/host",
        pkg_name: "liminika-host",
        ident_name: "liminika_host",
        tier: WorkspaceTier::CoreRuntime,
        role: CrateRole::CoreRuntime,
        envelope_profile: EnvelopeProfile::CoreStdPure,
        boundary_role: BoundaryRole::Interpretation,
        abstraction_domain: None,
        is_root_member: true,
        node_id: "Host",
        level: "Lv.3 Host",
        allowed_internal_deps: &["liminika-liminal", "liminika-kernel", "liminika-core"],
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
        dir: "crates/store",
        pkg_name: "liminika-store",
        ident_name: "liminika_store",
        tier: WorkspaceTier::CoreRuntime,
        role: CrateRole::CoreRuntime,
        envelope_profile: EnvelopeProfile::CoreStdIo,
        boundary_role: BoundaryRole::Realization,
        abstraction_domain: None,
        is_root_member: true,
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
        thin_shell_src_files: ALLOWED_STORE_STD_FS_FILES,
        allowed_std_fs_src_files: ALLOWED_STORE_STD_FS_FILES,
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: ALLOWED_STORE_STD_TIME_FILES,
        allowed_std_process_src_files: ALLOWED_STORE_STD_PROCESS_FILES,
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
        role: CrateRole::CoreRuntime,
        envelope_profile: EnvelopeProfile::CoreCli,
        boundary_role: BoundaryRole::Realization,
        abstraction_domain: None,
        is_root_member: true,
        node_id: "Cli",
        level: "Lv.3 CLI",
        allowed_internal_deps: &["liminika-spec", "liminika-host", "liminika-store"],
        allowed_external_deps: &[],
        zero_external_deps_transitive: false,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: false,
        thin_shell_src_files: ALLOWED_CLI_THIN_SHELL_FILES,
        allowed_std_fs_src_files: ALLOWED_CLI_STD_FS_FILES,
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: &[],
        allowed_std_process_src_files: ALLOWED_CLI_STD_PROCESS_FILES,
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
        role: CrateRole::CoreRuntime,
        envelope_profile: EnvelopeProfile::CoreFfiAudited,
        boundary_role: BoundaryRole::Interpretation,
        abstraction_domain: None,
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
        abstraction_domain: Some(AbstractionDomain::ProjectionMath),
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
        role: CrateRole::DomainAdapter,
        envelope_profile: EnvelopeProfile::DomainAdapter,
        boundary_role: BoundaryRole::Interpretation,
        abstraction_domain: None,
        is_root_member: true,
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
        thin_shell_src_files: &[],
        allowed_std_fs_src_files: ALLOWED_INTERPRETATION_STD_FS_FILES,
        allowed_std_net_src_files: &[],
        allowed_std_time_src_files: ALLOWED_LLM_STD_TIME_FILES,
        allowed_std_process_src_files: ALLOWED_LLM_STD_PROCESS_FILES,
        wasm_compatible: false,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::AdapterGlobalOnly,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: Some(LLM_RUNTIME_ISOLATION),
    },
    CrateSpec {
        dir: "bridges/llama",
        pkg_name: "liminika-bridge-llama",
        ident_name: "liminika_bridge_llama",
        tier: WorkspaceTier::RuntimeBridge,
        role: CrateRole::RuntimeBridge,
        envelope_profile: EnvelopeProfile::RuntimeBridge,
        boundary_role: BoundaryRole::Realization,
        abstraction_domain: None,
        is_root_member: false,
        node_id: "BridgeLlama",
        level: "Bridge Llama",
        allowed_internal_deps: &[
            "liminika-liminal",
            "liminika-kernel",
            "liminika-core",
            "liminika-host",
            "liminika-projection",
            "liminika-llm",
        ],
        allowed_external_deps: &[],
        zero_external_deps_transitive: true,
        no_std: false,
        unsafe_policy: UnsafePolicy::Forbid,
        zero_float: false,
        zero_fs: false,
        thin_shell_src_files: ALLOWED_BRIDGE_LLAMA_STD_NET_FILES,
        allowed_std_fs_src_files: &[],
        allowed_std_net_src_files: ALLOWED_BRIDGE_LLAMA_STD_NET_FILES,
        allowed_std_time_src_files: ALLOWED_BRIDGE_LLAMA_STD_NET_FILES,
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
        abstraction_domain: None,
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

/// Canonical path of the auto-generated workspace architecture map checked for staleness.
pub const ARCHITECTURE_MAP_REL_PATH: &str = "docs/architecture/ARCHITECTURE_MAP.md";

/// Canonical path of the auto-generated verification envelope map checked for staleness.
pub const VERIFICATION_MAP_REL_PATH: &str = "docs/architecture/VERIFICATION_MAP.md";

/// Canonical path of the auto-generated topological excision map checked for staleness.
pub const EXCISION_MAP_REL_PATH: &str = "docs/architecture/EXCISION_MAP.md";

/// Canonical `Lv.0` wire-protocol constants SSOT read by map renderers for ABI version display.
pub const WIRE_SSOT_REL_PATH: &str = "crates/liminal/src/invariants.rs";
