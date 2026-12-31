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

    /// Canonical 4-layer circular ring classification for this boundary role.
    pub const fn circular_layer(self) -> CircularLayer {
        match self {
            Self::Envelope => CircularLayer::Envelope,
            Self::Abstraction => CircularLayer::SystemR0,
            Self::Interpretation => CircularLayer::SystemR1,
            Self::Realization => CircularLayer::SystemR2,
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
    /// Environment-isolation single-capability OS/crypto realization layer under `platform/`.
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
            Self::Tooling => "Tooling (`xtask/`, `tools/`)",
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
    /// Envelope-layer tool crate under `tools/` (one-way deps onto System, 0 direct external deps).
    EnvelopeTool,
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
            Self::EnvelopeTool => "envelope_tool",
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
            "envelope_tool" => Some(Self::EnvelopeTool),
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
            Self::EnvelopeTool | Self::Tooling => WorkspaceTier::Tooling,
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
    /// Envelope-layer tool crate under `tools/` (0 direct external deps, one-way System deps).
    EnvelopeTool,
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
            Self::EnvelopeTool => "envelope_tool",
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
            "envelope_tool" => Some(Self::EnvelopeTool),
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
            Self::EnvelopeTool => CrateRole::EnvelopeTool,
            Self::VerificationEnvelope => CrateRole::Tooling,
        }
    }

    /// Default ontological [`BoundaryRole`] implied by this conformance profile.
    pub const fn expected_boundary_role(self) -> BoundaryRole {
        match self {
            Self::CoreNoStd | Self::PortableAdapter => BoundaryRole::Abstraction,
            Self::CoreStdPure | Self::CoreFfiAudited | Self::WorkloadAdapter => {
                BoundaryRole::Interpretation
            }
            Self::PlatformLayer | Self::AppCli | Self::AppShell => BoundaryRole::Realization,
            Self::EnvelopeTool | Self::VerificationEnvelope => BoundaryRole::Envelope,
        }
    }

    /// Required [`UnsafePolicy`] for this conformance profile.
    pub const fn expected_unsafe_policy(self) -> UnsafePolicy {
        match self {
            Self::CoreFfiAudited => UnsafePolicy::AuditedFfi,
            _ => UnsafePolicy::Forbid,
        }
    }

    /// Returns a [`CrateSpec`] pre-populated with strict profile defaults so individual crates
    /// only declare explicit dependencies and opt-outs.
    pub const fn default_spec(self) -> CrateSpec {
        let role = self.expected_role();
        let is_no_std = matches!(self, Self::CoreNoStd);
        let is_envelope_tool = matches!(self, Self::EnvelopeTool);
        CrateSpec {
            tier: role.tier(),
            role,
            envelope_profile: self,
            boundary_role: self.expected_boundary_role(),
            unsafe_policy: self.expected_unsafe_policy(),
            no_std: is_no_std,
            single_invariants_ledger: is_no_std,
            zero_float: !is_envelope_tool,
            zero_fs: !is_envelope_tool,
            zero_external_deps_transitive: !is_envelope_tool,
            vocab_policy: if is_envelope_tool {
                VocabPolicy::AdapterGlobalOnly
            } else {
                VocabPolicy::CoreDomainAgnostic
            },
            wasm_compatible: matches!(
                self,
                Self::CoreNoStd | Self::CoreStdPure | Self::PortableAdapter | Self::WorkloadAdapter
            ),
            has_lib: !matches!(self, Self::VerificationEnvelope),
            has_bin: matches!(
                self,
                Self::AppCli | Self::EnvelopeTool | Self::VerificationEnvelope
            ),
            ..CrateSpec::STRICT_DEFAULT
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
    /// When `true`, `wasm32-unknown-unknown` build passes `--no-default-features` (e.g., `kit`,
    /// whose portable minimal profile is WASM-clean while default features enable OS platforms).
    pub wasm_no_default_features: bool,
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
    /// Strictest default-axiom crate specification: omitting any field automatically enforces
    /// `#![forbid(unsafe_code)]`, zero float, zero `std::fs`, zero external deps (direct and
    /// transitive), zero OS capability files, WASM compatibility, and domain-agnostic vocabulary.
    /// Individual crates opt out only where strictly justified.
    pub const STRICT_DEFAULT: Self = Self {
        dir: "",
        pkg_name: "",
        ident_name: "",
        tier: WorkspaceTier::CoreRuntime,
        role: CrateRole::CoreRuntime,
        envelope_profile: EnvelopeProfile::CoreStdPure,
        boundary_role: BoundaryRole::Interpretation,
        abstraction_family: None,
        is_root_member: true,
        node_id: "",
        level: "",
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
        wasm_no_default_features: false,
        single_invariants_ledger: false,
        vocab_policy: VocabPolicy::CoreDomainAgnostic,
        has_lib: true,
        has_bin: false,
        runtime_feature_isolation: None,
    };

    /// Returns the crate-level auto-computed topology rank (`0`, `1`, `2`, or `None` for Envelope).
    pub const fn crate_rank(&self) -> Option<u8> {
        self.boundary_role.rank()
    }

    /// Returns the canonical 4-layer [`CircularLayer`] owning this workspace crate.
    pub const fn circular_layer(&self) -> CircularLayer {
        self.boundary_role.circular_layer()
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

/// Per-crate explicit external dependency allowlists for all four environment-isolation
/// `platform/*` layers (never shared across platform crates; only `platform/crypto` carries
/// audited crypto crates).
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

/// Runtime-bridge feature-isolation rule for `adapters/shadow`.
pub const SHADOW_RUNTIME_ISOLATION: RuntimeFeatureIsolation = RuntimeFeatureIsolation {
    feature_name: "runtime",
    adapter_subdir: "runtime_bridge",
    lib_guarded_idents: &[
        "runtime_bridge",
        "liminika_kernel",
        "liminika_codec",
        "liminika_runtime",
        "liminika_spec",
    ],
    non_adapter_forbidden_idents: &[
        "liminika_kernel",
        "liminika_spec",
        "liminika_codec",
        "liminika_runtime",
        "liminika_llm",
        "liminika_projection",
        "liminika_platform_fs",
        "liminika_platform_crypto",
        "liminika_platform_net",
        "liminika_platform_process",
        "liminika_cli",
        "liminika_kit",
        "liminika_llama",
        "liminika_ffi",
    ],
};

macro_rules! crate_entry {
    {
        $dir:literal, $pkg:literal, $ident:literal, $node:literal, $level:literal,
        $prof:ident $(, $field:ident : $val:expr )* $(,)?
    } => {
        CrateSpec {
            dir: $dir, pkg_name: $pkg, ident_name: $ident, node_id: $node, level: $level,
            $( $field: $val, )*
            ..EnvelopeProfile::$prof.default_spec()
        }
    };
}

/// Single-source-of-truth table of all active root workspace crates (`19` members).
///
/// Every entry inherits [`EnvelopeProfile::default_spec`] (layered over
/// [`CrateSpec::STRICT_DEFAULT`]) so only explicit dependencies and opt-outs appear below.
pub const WORKSPACE_CRATES: &[CrateSpec] = &[
    crate_entry! {
        "substrate/abstraction/liminal", "liminika-liminal", "liminika_liminal", "Lv0", "Lv.0", CoreNoStd,
        abstraction_family: Some(AbstractionFamily::CoreBoundary),
    },
    crate_entry! {
        "substrate/abstraction/kernel", "liminika-kernel", "liminika_kernel", "Lv1", "Lv.1", CoreNoStd,
        abstraction_family: Some(AbstractionFamily::CoreBoundary),
        allowed_internal_deps: &["liminika-liminal"],
    },
    crate_entry! {
        "substrate/abstraction/core", "liminika-core", "liminika_core", "Lv2", "Lv.2", CoreNoStd,
        abstraction_family: Some(AbstractionFamily::CoreBoundary),
        allowed_internal_deps: &["liminika-liminal", "liminika-kernel"],
    },
    crate_entry! {
        "substrate/interpretation/spec", "liminika-spec", "liminika_spec", "Spec", "Lv.3 Spec", CoreStdPure,
    },
    crate_entry! {
        "substrate/interpretation/codec", "liminika-codec", "liminika_codec", "Codec", "Lv.3 Codec", CoreStdPure,
        allowed_internal_deps: &["liminika-liminal", "liminika-kernel", "liminika-core", "liminika-spec"],
    },
    crate_entry! {
        "substrate/interpretation/runtime", "liminika-runtime", "liminika_runtime", "Runtime", "Lv.3 Runtime",
        CoreStdPure,
        allowed_internal_deps: &["liminika-liminal", "liminika-kernel", "liminika-core", "liminika-codec"],
    },
    crate_entry! {
        "substrate/interpretation/ffi", "liminika-ffi", "liminika_ffi", "Ffi", "Lv.3 FFI", CoreFfiAudited,
        allowed_internal_deps: &["liminika-liminal", "liminika-kernel", "liminika-core"],
    },
    crate_entry! {
        "adapters/projection", "liminika-projection", "liminika_projection",
        "AdapterProjection", "Adapter Projection", PortableAdapter,
        abstraction_family: Some(AbstractionFamily::ProjectionMath), zero_float: false,
    },
    crate_entry! {
        "adapters/llm", "liminika-llm", "liminika_llm", "AdapterLlm", "Adapter LLM", WorkloadAdapter,
        allowed_internal_deps: &[
            "liminika-liminal", "liminika-kernel", "liminika-core",
            "liminika-spec", "liminika-runtime", "liminika-projection",
        ],
        zero_float: false, vocab_policy: VocabPolicy::AdapterGlobalOnly,
        runtime_feature_isolation: Some(LLM_RUNTIME_ISOLATION),
    },
    crate_entry! {
        "adapters/shadow", "liminika-shadow", "liminika_shadow", "AdapterShadow", "Adapter Shadow",
        WorkloadAdapter,
        allowed_internal_deps: &[
            "liminika-liminal", "liminika-kernel", "liminika-core", "liminika-runtime",
        ],
        runtime_feature_isolation: Some(SHADOW_RUNTIME_ISOLATION),
    },
    crate_entry! {
        "platform/fs", "liminika-platform-fs", "liminika_platform_fs", "PlatformFs", "Platform FS", PlatformLayer,
        allowed_internal_deps: &["liminika-codec"], allowed_external_deps: ALLOWED_PLATFORM_FS_EXTERNAL_DEPS,
        zero_fs: false,
        thin_shell_src_files: &["platform/fs/src/fs_io.rs", "platform/fs/src/path_guard.rs"],
        allowed_std_fs_src_files: &["platform/fs/src/fs_io.rs", "platform/fs/src/path_guard.rs"],
    },
    crate_entry! {
        "platform/crypto", "liminika-platform-crypto", "liminika_platform_crypto",
        "PlatformCrypto", "Platform Crypto", PlatformLayer,
        allowed_internal_deps: &["liminika-codec"], allowed_external_deps: ALLOWED_PLATFORM_CRYPTO_EXTERNAL_DEPS,
        zero_external_deps_transitive: false, thin_shell_src_files: &["platform/crypto/src/lib.rs"],
    },
    crate_entry! {
        "platform/net", "liminika-platform-net", "liminika_platform_net", "PlatformNet", "Platform Net", PlatformLayer,
        allowed_internal_deps: &["liminika-codec"], allowed_external_deps: ALLOWED_PLATFORM_NET_EXTERNAL_DEPS,
        thin_shell_src_files: &["platform/net/src/transport.rs"],
        allowed_std_net_src_files: &["platform/net/src/transport.rs"],
        allowed_std_time_src_files: &["platform/net/src/transport.rs"],
        vocab_policy: VocabPolicy::AdapterGlobalOnly,
    },
    crate_entry! {
        "platform/process", "liminika-platform-process", "liminika_platform_process",
        "PlatformProcess", "Platform Process", PlatformLayer,
        allowed_internal_deps: &["liminika-codec"], allowed_external_deps: ALLOWED_PLATFORM_PROCESS_EXTERNAL_DEPS,
        zero_fs: false,
        thin_shell_src_files: &["platform/process/src/acl.rs", "platform/process/src/launcher.rs"],
        allowed_std_fs_src_files: &["platform/process/src/acl.rs"],
        allowed_std_process_src_files: &["platform/process/src/acl.rs", "platform/process/src/launcher.rs"],
    },
    crate_entry! {
        "apps/liminika/cli", "liminika-cli", "liminika_cli", "AppCli", "App CLI", AppCli,
        allowed_internal_deps: &[
            "liminika-liminal", "liminika-kernel", "liminika-core", "liminika-spec",
            "liminika-runtime", "liminika-platform-fs", "liminika-platform-crypto",
            "liminika-platform-process", "liminika-kit",
        ],
        zero_external_deps_transitive: false, zero_fs: false,
        thin_shell_src_files: &["apps/liminika/cli/src/main.rs"],
        allowed_std_process_src_files: &["apps/liminika/cli/src/main.rs"],
    },
    crate_entry! {
        "apps/liminika/kit", "liminika-kit", "liminika_kit", "AppKit", "App Kit", AppShell,
        allowed_internal_deps: &[
            "liminika-spec", "liminika-runtime", "liminika-shadow", "liminika-llm",
            "liminika-platform-fs", "liminika-platform-crypto", "liminika-platform-net",
            "liminika-platform-process", "liminika-llama",
        ],
        zero_external_deps_transitive: false, zero_fs: false,
        wasm_compatible: true, wasm_no_default_features: true,
        vocab_policy: VocabPolicy::AdapterGlobalOnly,
    },
    crate_entry! {
        "apps/liminika/llama", "liminika-llama", "liminika_llama", "AppLlama", "App Llama", AppShell,
        allowed_internal_deps: &[
            "liminika-liminal", "liminika-kernel", "liminika-runtime", "liminika-llm", "liminika-platform-net",
        ],
        thin_shell_src_files: &["apps/liminika/llama/src/transport.rs"],
        vocab_policy: VocabPolicy::AdapterGlobalOnly,
    },
    crate_entry! {
        "tools/bench", "liminika-bench", "liminika_bench", "ToolsBench", "Envelope Tool",
        EnvelopeTool,
        allowed_internal_deps: &[
            "liminika-codec", "liminika-spec", "liminika-runtime", "liminika-shadow",
            "liminika-llm", "liminika-platform-net", "liminika-llama", "liminika-kit",
        ],
    },
    crate_entry! {
        "xtask", "xtask", "xtask", "Xtask", "Tooling", VerificationEnvelope,
        zero_float: false, zero_fs: false, vocab_policy: VocabPolicy::ToolingExempt,
    },
];

/// Epistemic ring layer in the circular 4-layer model
/// (`Human <-> Envelope <-> System(R0/R1/R2) <-> Physical`), where every tracked repository file
/// belongs deterministically to a single path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CircularLayer {
    /// Outer deterministic verification, governance, documentation, and frozen archive shell.
    Envelope,
    /// System Rank 0 pure formal abstraction (`substrate/abstraction/*`, `adapters/projection`).
    SystemR0,
    /// System Rank 1 pure interpretation (`substrate/interpretation/*`, `adapters/{llm,shadow}`, `ffi/`).
    SystemR1,
    /// System Rank 2 physical realization and application wiring (`platform/*`, `apps/*`).
    SystemR2,
}

impl CircularLayer {
    /// Exhaustive ordered list of the 4 epistemic circular layers (`0..=3`).
    pub const ALL: [Self; 4] = [
        Self::Envelope,
        Self::SystemR0,
        Self::SystemR1,
        Self::SystemR2,
    ];

    /// Zero-based layer coordinate (`0..=3`) matching `CellFoldPath::coords[0]`.
    pub const fn ordinal(self) -> u8 {
        match self {
            Self::Envelope => 0,
            Self::SystemR0 => 1,
            Self::SystemR1 => 2,
            Self::SystemR2 => 3,
        }
    }

    /// Human-readable label rendered in generated architecture and boundary maps.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Envelope => "Envelope",
            Self::SystemR0 => "System R0 (Abstraction)",
            Self::SystemR1 => "System R1 (Interpretation)",
            Self::SystemR2 => "System R2 (Realization)",
        }
    }
}

/// Resolves the owning [`CircularLayer`] for a root workspace package name via [`WORKSPACE_CRATES`].
pub fn circular_layer_for_crate(pkg_name: &str) -> Option<CircularLayer> {
    WORKSPACE_CRATES
        .iter()
        .find(|spec| spec.pkg_name == pkg_name)
        .map(CrateSpec::circular_layer)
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
                    if spec.dir.starts_with("tools/") {
                        Some((CircularLayer::Envelope, spec.dir.to_string()))
                    } else {
                        Some((CircularLayer::Envelope, format!("envelope/{short}")))
                    }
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
    if let Some(rest) = rel.strip_prefix("tools/") {
        let sub = rest.split('/').next()?;
        if matches!(sub, "bench") && rest.contains('/') {
            return Some((CircularLayer::Envelope, format!("tools/{sub}")));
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
