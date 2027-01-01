// name: apps/liminika/cli/src/commands.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-external-dependency CLI argument parser and thin subcommand dispatcher delegating
//! `R2` workflows to [`liminika_kit`] (`0 std::fs`, `0 std::env`, `0 unsafe`).
//!
//! Supported subcommands:
//! - `check <file.lmnk> [--detach-local] [--json]`
//! - `pack <file.lmnk> --out <out.lmnkp> [--detach-local] [--hash blake3]`
//!   `[--sign-key <key>] [--asset-root <dir>] [--json]`
//! - `verify <file.lmnkp|file.lmnk> [--pubkey <pub>] [--simulate] [--map] [--steps N] [--json]`
//! - `verify --conformance [--target runtime|shadow|gateway|integrity|all] [--seed N] [--seeds N]`
//!   `[--steps N] [--json]`
//! - `inspect <file.lmnk> [--mermaid] [--detach-local] [--json]`
//! - `keygen --secret <secret.key> --public <public.pub> [--force] [--json]`
//! - `init <out.lmnk> [--force] [--json]`
//! - `hash <file> [--json]`
//! - `env [--config <path>] [--home-dir <path>] [--json]`
//! - `serve [--shadow] [--bind <127.x.y.z:port|[::1]:port>]`
//!   `(--bearer-file <path> | --generate-bearer-file <path> [--force])`
//!   `[--ablation <stage>] [--telemetry-log <path>] [--max-requests <N>] [--json]`

use std::fmt::{self, Write as _};
use std::io::Write;
use std::path::{Path, PathBuf};

use liminika_kit::{
    EnvironmentError, EnvironmentSnapshot, GatewayError, HostPlatform, KitError,
    PackBlueprintOptions, blueprint_rel_label, check_blueprint_file,
    generate_signing_keypair_files, hash_bounded_file_blake3, pack_blueprint_file,
    render_ddmin_map_json, render_ddmin_map_mermaid, simulate_blueprint_file,
    simulate_package_file, verify_package_file, write_starter_blueprint_file,
};
use liminika_runtime::{
    DEFAULT_SIMULATION_STEPS, EXT_BLUEPRINT, EXT_PACKAGE, HashScheme, IntegrityError,
    LmnkPackageError, MAX_SIMULATION_STEPS, NetError, PagerError, PathGuardError, ProcessError,
    RetainedStoreError, RuleTablePartitionSummary, RuntimeError, SlotHookErrorKind,
    SlotRecoveryAction, SlotSealError, SpecCompileFailure, StateStoreError, StorageError,
    TelemetryScope, canonical_lossless_rule_table_summary, digest_to_hex, escape_json,
    format_simulation_report_json, format_simulation_report_text,
};

use crate::blueprint::{DEFAULT_STARTER_ROOT_NAME, render_starter_blueprint};
use crate::env_cmd::{EnvCommandOptions, cmd_env, parse_env_args};
use crate::serve::{ServeOptions, cmd_serve, parse_serve_args};
use crate::verify_conformance::{
    VerifyConformanceOptions, cmd_verify_conformance, parse_verify_conformance_args,
};

/// Parsed top-level CLI command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliCommand {
    /// Print CLI usage text.
    Help,
    /// Print CLI version banner.
    Version,
    /// Parse, validate, compile, and statically audit a `.lmnk` blueprint through `TopologyGraph`.
    Check {
        /// Path to the `.lmnk` blueprint file.
        input: PathBuf,
        /// Strip `local_only` subtrees and `.lmnkl` bindings before auditing.
        detach_local: bool,
        /// Emit canonical machine-readable JSON output with zero host paths.
        json: bool,
    },
    /// Pack a `.lmnk` blueprint into a 64B-aligned Store-only `.lmnkp` package with three-stage
    /// validation and optional Ed25519 signing.
    Pack {
        /// Path to the input `.lmnk` blueprint file.
        input: PathBuf,
        /// Output `.lmnkp` package path.
        output: PathBuf,
        /// Strip `local_only` subtrees before packing.
        detach_local: bool,
        /// Cryptographic content digest scheme (`blake3`).
        hash: HashScheme,
        /// Optional path to a raw 32-byte Ed25519 signing seed file.
        sign_key: Option<PathBuf>,
        /// Optional directory root for resolving relative `resource` paths (defaults to input dir).
        asset_root: Option<PathBuf>,
        /// Emit canonical machine-readable JSON output with zero host paths.
        json: bool,
    },
    /// Verify a `.lmnkp` package (or `.lmnk` blueprint with `--simulate`) fail-closed:
    /// 64B Store-ZIP framing, three-stage validation, BLAKE3 digest, optional strict
    /// Ed25519 signature, immutable resources, graph audit, and optional bounded in-memory
    /// simulation with `ddmin` counterexample shrinking and public-seal verification.
    Verify {
        /// Path to the `.lmnkp` package file (or `.lmnk` blueprint when `simulate` is `true`).
        input: PathBuf,
        /// Optional path to a raw 32-byte Ed25519 verifying public key file (`.lmnkp` only).
        pubkey: Option<PathBuf>,
        /// Run bounded in-memory paired-run simulation, public-seal audit, and `ddmin` shrinking.
        simulate: bool,
        /// Emit single-run `ddmin --map` structured coordinate JSON (`--json`) or layered Mermaid
        /// verification map (requires `--simulate`; duplicate `--map` fails closed).
        map: bool,
        /// Bounded simulation event budget (`1..=256`, default `16`).
        steps: usize,
        /// Emit canonical machine-readable JSON output with zero host paths.
        json: bool,
    },
    /// Inspect a `.lmnk` blueprint and emit either a write-only Mermaid graph (`--mermaid`) or a
    /// space summary.
    Inspect {
        /// Path to the `.lmnk` blueprint file.
        input: PathBuf,
        /// Emit raw Mermaid `flowchart TD` from `TopologyGraph::render_mermaid`.
        mermaid: bool,
        /// Strip `local_only` subtrees before rendering.
        detach_local: bool,
        /// Emit canonical machine-readable JSON output with zero host paths.
        json: bool,
    },
    /// Generate a fresh CSPRNG Ed25519 signing seed and verifying public key pair.
    Keygen {
        /// Output path for the raw 32-byte secret signing seed.
        secret_out: PathBuf,
        /// Output path for the raw 32-byte verifying public key.
        public_out: PathBuf,
        /// Overwrite existing regular key files (symlinks and reparse points are always rejected).
        force: bool,
        /// Emit canonical machine-readable JSON output with zero host paths or secret bytes.
        json: bool,
    },
    /// Initialize a self-contained starter `.lmnk` blueprint on disk.
    Init {
        /// Output path for the generated `.lmnk` blueprint.
        output: PathBuf,
        /// Overwrite an existing `.lmnk` file if present.
        force: bool,
        /// Emit canonical machine-readable JSON output with zero host paths.
        json: bool,
    },
    /// Compute the canonical lowercase 64-hex BLAKE3 digest of a bounded regular file.
    Hash {
        /// Path to the regular file to hash (`<= LMNKP_MAX_PACKAGE_BYTES`).
        input: PathBuf,
        /// Emit canonical machine-readable JSON output with zero host paths.
        json: bool,
    },
    /// Inspect redacted environment and `lmnk.conf` path resolution (zero host paths).
    Env(EnvCommandOptions),
    /// Serve the domain-agnostic `Shadow` local loopback gateway.
    Serve(ServeOptions),
    /// Run seeded adversarial conformance checks (`verify --conformance`) with automatic `ddmin`
    /// shrinking and Schema v1 harmless failure report emission.
    VerifyConformance(VerifyConformanceOptions),
}

/// Structured fail-closed error returned by `liminika-cli`.
#[non_exhaustive]
#[derive(Debug)]
pub enum CliError {
    /// Invalid or missing command-line flags or arguments.
    Usage(String),
    /// Path guard rejection on an input or output filesystem path.
    PathGuard(PathGuardError),
    /// `.lmnk` specification parsing, compilation, or `TopologyGraph` static audit failure.
    Compile(SpecCompileFailure),
    /// `.lmnkp` packing or verification failure.
    Package(LmnkPackageError),
    /// Cryptographic key or integrity error.
    Integrity(IntegrityError),
    /// Per-File Slot Seal (`LMSL`) persistence or recovery failure.
    SlotSeal(SlotSealError),
    /// Confined physical storage or owner-only ACL enforcement failure.
    Storage(StorageError),
    /// Runtime confinement, integrity, residency, or state-store failure.
    Runtime(RuntimeError),
    /// Loopback gateway endpoint, Bearer credential, security boundary, or transport error.
    Gateway(GatewayError),
    /// Bounded in-memory simulation or `.lmnkp` public-seal audit detected a violation.
    SimulationFailed(String),
    /// Seeded `verify --conformance` suite detected an invariant violation and emitted a
    /// minimized Schema v1 failure report (exit code `1`).
    ConformanceViolationDetected,
    /// Non-I/O policy, process-launch, shadow, or future facade rejection (exit code `3`).
    PolicyRejected(String),
    /// Bounded filesystem or output-stream I/O error.
    Io(String),
}

impl CliError {
    /// Returns the deterministic process exit code for this error:
    /// - `1`: runtime, I/O, specification parse error, or `verify --conformance` invariant violation report
    /// - `2`: CLI argument or flag misuse
    /// - `3`: policy, path-confinement, integrity, package-verification, or simulation violation
    #[must_use]
    pub const fn exit_code(&self) -> u8 {
        match self {
            Self::Usage(_) => 2,
            Self::Io(_) | Self::ConformanceViolationDetected => 1,
            Self::PathGuard(_) | Self::SimulationFailed(_) | Self::PolicyRejected(_) => 3,
            Self::Compile(SpecCompileFailure::Spec { .. }) => 1,
            Self::Compile(_) => 3,
            Self::Integrity(IntegrityError::Io(_) | IntegrityError::RngFailed) => 1,
            Self::Integrity(_) => 3,
            Self::Package(LmnkPackageError::Io) => 1,
            Self::Package(LmnkPackageError::Compile(SpecCompileFailure::Spec { .. })) => 1,
            Self::Package(LmnkPackageError::Integrity(
                IntegrityError::Io(_) | IntegrityError::RngFailed,
            )) => 1,
            Self::Package(_) => 3,
            Self::SlotSeal(e) => match KitError::SlotSeal(*e).slot_recovery_action() {
                Some(SlotRecoveryAction::RetryTransientIo) => 1,
                _ => 3,
            },
            Self::Storage(StorageError::TransientIo(_)) => 1,
            Self::Storage(_) => 3,
            Self::Runtime(RuntimeError::Pager(PagerError::StateStore(StateStoreError::Io(_)))) => 1,
            Self::Runtime(RuntimeError::Pager(PagerError::SlotHook(h)))
                if matches!(h.kind, SlotHookErrorKind::Io) =>
            {
                1
            }
            Self::Runtime(_) => 3,
            Self::Gateway(GatewayError::InvalidConfig) => 2,
            Self::Gateway(
                GatewayError::Io(_)
                | GatewayError::TimedOut
                | GatewayError::WorkerPanicked
                | GatewayError::Net(
                    NetError::Io(_) | NetError::ConnectFailed(_) | NetError::DeadlineExceeded,
                ),
            ) => 1,
            Self::Gateway(_) => 3,
        }
    }

    /// Returns a stable, host-path-free machine-readable error code identifier for `--json` output.
    #[must_use]
    pub const fn error_code(&self) -> &'static str {
        match self {
            Self::Usage(_) => "usage_error",
            Self::PathGuard(_) => "path_guard_rejected",
            Self::Compile(SpecCompileFailure::Spec { .. }) => "spec_parse_error",
            Self::Compile(_) => "policy_compile_rejected",
            Self::Package(LmnkPackageError::LocalContamination) => "package_local_contamination",
            Self::Package(LmnkPackageError::EphemeralPersistenceDenied) => {
                "package_ephemeral_denied"
            }
            Self::Package(LmnkPackageError::Io) => "package_io_error",
            Self::Package(LmnkPackageError::Compile(SpecCompileFailure::Spec { .. })) => {
                "spec_parse_error"
            }
            Self::Package(LmnkPackageError::Integrity(
                IntegrityError::Io(_) | IntegrityError::RngFailed,
            )) => "integrity_io_error",
            Self::Package(_) => "package_verification_failed",
            Self::Integrity(IntegrityError::Io(_) | IntegrityError::RngFailed) => {
                "integrity_io_error"
            }
            Self::Integrity(IntegrityError::Acl(_)) => "key_acl_violation",
            Self::Integrity(_) => "integrity_verification_failed",
            Self::SlotSeal(e) => match KitError::SlotSeal(*e).slot_recovery_action() {
                Some(action) => action.as_str(),
                None => "slot_seal_error",
            },
            Self::Storage(StorageError::TransientIo(_)) => "storage_io_error",
            Self::Storage(StorageError::Acl(_)) => "storage_acl_violation",
            Self::Storage(_) => "storage_integrity_error",
            Self::Runtime(RuntimeError::Pager(PagerError::StateStore(StateStoreError::Io(_)))) => {
                "runtime_io_error"
            }
            Self::Runtime(RuntimeError::Pager(PagerError::SlotHook(h)))
                if matches!(h.kind, SlotHookErrorKind::Io) =>
            {
                "runtime_io_error"
            }
            Self::Runtime(_) => "runtime_integrity_error",
            Self::Gateway(GatewayError::InvalidConfig) => "gateway_invalid_config",
            Self::Gateway(GatewayError::WorkerPanicked) => "gateway_worker_panicked",
            Self::Gateway(
                GatewayError::Io(_)
                | GatewayError::TimedOut
                | GatewayError::Net(
                    NetError::Io(_) | NetError::ConnectFailed(_) | NetError::DeadlineExceeded,
                ),
            ) => "gateway_io_error",
            Self::Gateway(_) => "gateway_policy_rejected",
            Self::SimulationFailed(_) => "simulation_failed",
            Self::ConformanceViolationDetected => "conformance_violation_detected",
            Self::PolicyRejected(_) => "policy_rejected",
            Self::Io(_) => "io_error",
        }
    }
}

/// Formats any [`CliError`] as canonical host-path-free JSON for `--json` failure reporting.
#[must_use]
pub fn format_cli_error_json(err: &CliError) -> String {
    format!(
        "{{\n  \"ok\": false,\n  \"error_code\": \"{}\",\n  \"exit_code\": {}\n}}",
        err.error_code(),
        err.exit_code(),
    )
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(msg) => write!(f, "usage: {msg}"),
            Self::PathGuard(e) => write!(f, "path guard rejected path: {e}"),
            Self::Compile(e) => write!(f, "{e}"),
            Self::Package(e) => write!(f, "{e}"),
            Self::Integrity(e) => write!(f, "{e}"),
            Self::SlotSeal(e) => write!(f, "{e}"),
            Self::Storage(e) => write!(f, "{e}"),
            Self::Runtime(e) => write!(f, "{e}"),
            Self::Gateway(e) => write!(f, "{e}"),
            Self::SimulationFailed(msg) => write!(f, "simulation verification failed: {msg}"),
            Self::ConformanceViolationDetected => {
                f.write_str("conformance verification detected an invariant violation")
            }
            Self::PolicyRejected(msg) => write!(f, "policy rejected: {msg}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for CliError {}

impl From<PathGuardError> for CliError {
    fn from(e: PathGuardError) -> Self {
        Self::PathGuard(e)
    }
}

impl From<SpecCompileFailure> for CliError {
    fn from(e: SpecCompileFailure) -> Self {
        Self::Compile(e)
    }
}

impl From<KitError> for CliError {
    fn from(err: KitError) -> Self {
        match err {
            KitError::PathGuard(e) => Self::PathGuard(e),
            KitError::Compile(e) => Self::Compile(e),
            KitError::Package(e) => Self::Package(e),
            KitError::Integrity(e) => Self::Integrity(e),
            KitError::SlotSeal(e) => Self::SlotSeal(e),
            KitError::Storage(e) => Self::Storage(e),
            KitError::FileLimitExceeded => Self::Storage(StorageError::LimitExceeded),
            KitError::Runtime(e) => Self::Runtime(e),
            KitError::Gateway(e) => Self::Gateway(e),
            KitError::Net(e) => Self::Gateway(GatewayError::Net(e)),
            KitError::Process(ProcessError::SpawnFailed(kind)) => {
                Self::Io(format!("process spawn failed ({kind:?})"))
            }
            KitError::Process(ProcessError::ExitFailed) => {
                Self::Io("child process exited with non-zero status".to_string())
            }
            KitError::Process(e) => Self::PolicyRejected(e.to_string()),
            KitError::Shadow(e) => Self::PolicyRejected(e.to_string()),
            KitError::ShadowBridge(e) => Self::PolicyRejected(e.to_string()),
            KitError::Environment(EnvironmentError::ConfigIo(kind)) => {
                Self::Io(format!("config I/O error ({kind:?})"))
            }
            KitError::Environment(e) => Self::PolicyRejected(e.to_string()),
            KitError::Broadcast(e) => Self::PolicyRejected(e.to_string()),
            KitError::Verify(e) => Self::PolicyRejected(e.to_string()),
            KitError::TraceCodec(e) => Self::PolicyRejected(e.to_string()),
            KitError::DistinctPathsRequired => {
                Self::Usage("target paths must refer to distinct files".to_string())
            }
            KitError::InvalidBlueprintExtension => Self::Usage(format!(
                "`init` output path must use `.{EXT_BLUEPRINT}` extension"
            )),
            KitError::Retained(RetainedStoreError::StorageIo(kind)) => {
                Self::Io(format!("retained storage ({kind:?})"))
            }
            KitError::Retained(e) => Self::PolicyRejected(e.to_string()),
            KitError::Io(kind) => Self::Io(format!("{kind:?}")),
            KitError::InvalidUtf8 => Self::Io(err.to_string()),
            KitError::AlreadyExists => Self::Io(
                "refusing to overwrite existing target file (pass `--force` to replace)"
                    .to_string(),
            ),
            // Fail closed on any future `#[non_exhaustive]` KitError variant (never downgrade to 1).
            other => Self::PolicyRejected(other.to_string()),
        }
    }
}

impl From<LmnkPackageError> for CliError {
    fn from(e: LmnkPackageError) -> Self {
        Self::Package(e)
    }
}

impl From<IntegrityError> for CliError {
    fn from(e: IntegrityError) -> Self {
        Self::Integrity(e)
    }
}

/// Parses an iterator of CLI argument strings (excluding `argv[0]`) into a [`CliCommand`].
///
/// # Errors
/// Returns [`CliError::Usage`] on unknown commands, unknown flags, or missing required values.
pub fn parse_cli_args<I, S>(args: I) -> Result<CliCommand, CliError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut it = args.into_iter().map(|s| s.as_ref().to_string());
    let Some(cmd) = it.next() else {
        return Ok(CliCommand::Help);
    };

    match cmd.as_str() {
        "-h" | "--help" | "help" => Ok(CliCommand::Help),
        "-V" | "--version" | "version" => Ok(CliCommand::Version),
        "check" => parse_check_args(&mut it),
        "pack" => parse_pack_args(&mut it),
        "verify" => parse_verify_args(&mut it),
        "inspect" => parse_inspect_args(&mut it),
        "keygen" => parse_keygen_args(&mut it),
        "init" => parse_init_args(&mut it),
        "hash" => parse_hash_args(&mut it),
        "env" => parse_env_args(&mut it),
        "serve" => parse_serve_args(&mut it),
        other => Err(CliError::Usage(format!(
            "unknown subcommand '{other}' (run `liminika --help`)"
        ))),
    }
}

fn parse_check_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut input: Option<PathBuf> = None;
    let mut detach_local = false;
    let mut json = false;
    for arg in it.by_ref() {
        match arg.as_str() {
            "--detach-local" => {
                if detach_local {
                    return Err(CliError::Usage(
                        "duplicate `--detach-local` flag on `check`".to_string(),
                    ));
                }
                detach_local = true;
            }
            "--json" => {
                if json {
                    return Err(CliError::Usage(
                        "duplicate `--json` flag on `check`".to_string(),
                    ));
                }
                json = true;
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `check`")));
            }
            path => {
                if input.is_some() {
                    return Err(CliError::Usage(format!(
                        "`check` accepts exactly one <file.{EXT_BLUEPRINT}> argument"
                    )));
                }
                input = Some(PathBuf::from(path));
            }
        }
    }
    let Some(input) = input else {
        return Err(CliError::Usage(format!(
            "liminika check <file.{EXT_BLUEPRINT}> [--detach-local] [--json]"
        )));
    };
    Ok(CliCommand::Check {
        input,
        detach_local,
        json,
    })
}

fn parse_pack_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut detach_local = false;
    let mut hash: Option<HashScheme> = None;
    let mut sign_key: Option<PathBuf> = None;
    let mut asset_root: Option<PathBuf> = None;
    let mut json = false;

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out" | "-o" => {
                if output.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--out` flag on `pack`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage(format!("missing value for `--out <out.{EXT_PACKAGE}>`"))
                })?;
                output = Some(PathBuf::from(val));
            }
            "--detach-local" => {
                if detach_local {
                    return Err(CliError::Usage(
                        "duplicate `--detach-local` flag on `pack`".to_string(),
                    ));
                }
                detach_local = true;
            }
            "--hash" => {
                if hash.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--hash` flag on `pack`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--hash blake3`".to_string())
                })?;
                hash = Some(parse_hash_scheme(&val)?);
            }
            "--sign-key" => {
                if sign_key.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--sign-key` flag on `pack`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--sign-key <key>`".to_string())
                })?;
                sign_key = Some(PathBuf::from(val));
            }
            "--asset-root" => {
                if asset_root.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--asset-root` flag on `pack`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--asset-root <dir>`".to_string())
                })?;
                asset_root = Some(PathBuf::from(val));
            }
            "--json" => {
                if json {
                    return Err(CliError::Usage(
                        "duplicate `--json` flag on `pack`".to_string(),
                    ));
                }
                json = true;
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `pack`")));
            }
            path => {
                if input.is_some() {
                    return Err(CliError::Usage(format!(
                        "`pack` accepts one positional <file.{EXT_BLUEPRINT}>; \
                         use `--out <out.{EXT_PACKAGE}>`"
                    )));
                }
                input = Some(PathBuf::from(path));
            }
        }
    }

    let (Some(input), Some(output)) = (input, output) else {
        return Err(CliError::Usage(format!(
            "liminika pack <file.{EXT_BLUEPRINT}> --out <out.{EXT_PACKAGE}> [--detach-local] \
             [--hash blake3] [--sign-key <key>] [--asset-root <dir>] [--json]"
        )));
    };
    Ok(CliCommand::Pack {
        input,
        output,
        detach_local,
        hash: hash.unwrap_or_default(),
        sign_key,
        asset_root,
        json,
    })
}

fn has_verify_conformance_flag(raw_args: &[String]) -> bool {
    let mut idx = 0usize;
    while idx < raw_args.len() {
        match raw_args[idx].as_str() {
            "--conformance" => return true,
            "--pubkey" | "--steps" | "--target" | "--seed" | "--seeds" => {
                idx += 2;
            }
            _ => {
                idx += 1;
            }
        }
    }
    false
}

fn parse_verify_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let raw_args: Vec<String> = it.collect();
    if has_verify_conformance_flag(&raw_args) {
        return parse_verify_conformance_args(&raw_args);
    }
    let mut it = raw_args.into_iter();
    let mut input: Option<PathBuf> = None;
    let mut pubkey: Option<PathBuf> = None;
    let mut simulate = false;
    let mut map = false;
    let mut steps = DEFAULT_SIMULATION_STEPS;
    let mut steps_explicit = false;
    let mut json = false;

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--pubkey" => {
                if pubkey.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--pubkey` flag on `verify`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--pubkey <pub>`".to_string())
                })?;
                pubkey = Some(PathBuf::from(val));
            }
            "--simulate" => {
                if simulate {
                    return Err(CliError::Usage(
                        "duplicate `--simulate` flag on `verify`".to_string(),
                    ));
                }
                simulate = true;
            }
            "--map" => {
                if map {
                    return Err(CliError::Usage(
                        "duplicate `--map` flag on `verify`".to_string(),
                    ));
                }
                map = true;
            }
            "--steps" => {
                if steps_explicit {
                    return Err(CliError::Usage(
                        "duplicate `--steps` flag on `verify`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--steps <N>`".to_string())
                })?;
                let parsed = val.parse::<usize>().map_err(|_| {
                    CliError::Usage(format!(
                        "invalid `--steps` value '{val}' (expected integer 1..={MAX_SIMULATION_STEPS})"
                    ))
                })?;
                if parsed == 0 || parsed > MAX_SIMULATION_STEPS {
                    return Err(CliError::Usage(format!(
                        "`--steps` value {parsed} out of range (expected 1..={MAX_SIMULATION_STEPS})"
                    )));
                }
                steps = parsed;
                steps_explicit = true;
            }
            "--json" => {
                if json {
                    return Err(CliError::Usage(
                        "duplicate `--json` flag on `verify`".to_string(),
                    ));
                }
                json = true;
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `verify`")));
            }
            path => {
                if input.is_some() {
                    return Err(CliError::Usage(format!(
                        "`verify` accepts exactly one <file.{EXT_PACKAGE}|file.{EXT_BLUEPRINT}> \
                         argument"
                    )));
                }
                input = Some(PathBuf::from(path));
            }
        }
    }

    let Some(input) = input else {
        return Err(CliError::Usage(format!(
            "liminika verify <file.{EXT_PACKAGE}|file.{EXT_BLUEPRINT}> [--pubkey <pub>] \
             [--simulate] [--map] [--steps N] [--json]"
        )));
    };
    if steps_explicit && !simulate {
        return Err(CliError::Usage(
            "`--steps` requires `--simulate` on `verify`".to_string(),
        ));
    }
    if map && !simulate {
        return Err(CliError::Usage(
            "`--map` requires `--simulate` on `verify`".to_string(),
        ));
    }
    Ok(CliCommand::Verify {
        input,
        pubkey,
        simulate,
        map,
        steps,
        json,
    })
}

fn parse_init_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut output: Option<PathBuf> = None;
    let mut force = false;
    let mut json = false;

    for arg in it.by_ref() {
        match arg.as_str() {
            "--force" => {
                if force {
                    return Err(CliError::Usage(
                        "duplicate `--force` flag on `init`".to_string(),
                    ));
                }
                force = true;
            }
            "--json" => {
                if json {
                    return Err(CliError::Usage(
                        "duplicate `--json` flag on `init`".to_string(),
                    ));
                }
                json = true;
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `init`")));
            }
            path => {
                if output.is_some() {
                    return Err(CliError::Usage(format!(
                        "`init` accepts exactly one <out.{EXT_BLUEPRINT}> argument"
                    )));
                }
                output = Some(PathBuf::from(path));
            }
        }
    }

    let Some(output) = output else {
        return Err(CliError::Usage(format!(
            "liminika init <out.{EXT_BLUEPRINT}> [--force] [--json]"
        )));
    };
    Ok(CliCommand::Init {
        output,
        force,
        json,
    })
}

fn parse_hash_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut input: Option<PathBuf> = None;
    let mut json = false;
    for arg in it.by_ref() {
        match arg.as_str() {
            "--json" => {
                if json {
                    return Err(CliError::Usage(
                        "duplicate `--json` flag on `hash`".to_string(),
                    ));
                }
                json = true;
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `hash`")));
            }
            path => {
                if input.is_some() {
                    return Err(CliError::Usage(
                        "`hash` accepts exactly one <file> argument".to_string(),
                    ));
                }
                input = Some(PathBuf::from(path));
            }
        }
    }
    let Some(input) = input else {
        return Err(CliError::Usage("liminika hash <file> [--json]".to_string()));
    };
    Ok(CliCommand::Hash { input, json })
}

fn parse_inspect_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut input: Option<PathBuf> = None;
    let mut mermaid = false;
    let mut detach_local = false;
    let mut json = false;

    for arg in it.by_ref() {
        match arg.as_str() {
            "--mermaid" => {
                if mermaid {
                    return Err(CliError::Usage(
                        "duplicate `--mermaid` flag on `inspect`".to_string(),
                    ));
                }
                mermaid = true;
            }
            "--detach-local" => {
                if detach_local {
                    return Err(CliError::Usage(
                        "duplicate `--detach-local` flag on `inspect`".to_string(),
                    ));
                }
                detach_local = true;
            }
            "--json" => {
                if json {
                    return Err(CliError::Usage(
                        "duplicate `--json` flag on `inspect`".to_string(),
                    ));
                }
                json = true;
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `inspect`")));
            }
            path => {
                if input.is_some() {
                    return Err(CliError::Usage(format!(
                        "`inspect` accepts exactly one <file.{EXT_BLUEPRINT}> argument"
                    )));
                }
                input = Some(PathBuf::from(path));
            }
        }
    }

    let Some(input) = input else {
        return Err(CliError::Usage(format!(
            "liminika inspect <file.{EXT_BLUEPRINT}> [--mermaid] [--detach-local] [--json]"
        )));
    };
    Ok(CliCommand::Inspect {
        input,
        mermaid,
        detach_local,
        json,
    })
}

fn parse_keygen_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut secret_out: Option<PathBuf> = None;
    let mut public_out: Option<PathBuf> = None;
    let mut force = false;
    let mut json = false;
    let mut positional: Vec<PathBuf> = Vec::new();

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--secret" => {
                if secret_out.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--secret` flag on `keygen`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--secret <secret.key>`".to_string())
                })?;
                secret_out = Some(PathBuf::from(val));
            }
            "--public" => {
                if public_out.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--public` flag on `keygen`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--public <public.pub>`".to_string())
                })?;
                public_out = Some(PathBuf::from(val));
            }
            "--force" => {
                if force {
                    return Err(CliError::Usage(
                        "duplicate `--force` flag on `keygen`".to_string(),
                    ));
                }
                force = true;
            }
            "--json" => {
                if json {
                    return Err(CliError::Usage(
                        "duplicate `--json` flag on `keygen`".to_string(),
                    ));
                }
                json = true;
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `keygen`")));
            }
            path => positional.push(PathBuf::from(path)),
        }
    }

    if secret_out.is_none() && public_out.is_none() && positional.len() == 2 {
        secret_out = Some(positional[0].clone());
        public_out = Some(positional[1].clone());
    } else if !positional.is_empty() {
        return Err(CliError::Usage(
            "liminika keygen --secret <secret.key> --public <public.pub> [--force] [--json]"
                .to_string(),
        ));
    }

    let (Some(secret_out), Some(public_out)) = (secret_out, public_out) else {
        return Err(CliError::Usage(
            "liminika keygen --secret <secret.key> --public <public.pub> [--force] [--json]"
                .to_string(),
        ));
    };
    if secret_out == public_out {
        return Err(CliError::Usage(
            "`--secret` and `--public` must refer to distinct paths".to_string(),
        ));
    }
    Ok(CliCommand::Keygen {
        secret_out,
        public_out,
        force,
        json,
    })
}

fn parse_hash_scheme(raw: &str) -> Result<HashScheme, CliError> {
    match raw.to_ascii_lowercase().as_str() {
        "blake3" => Ok(HashScheme::Blake3),
        other => Err(CliError::Usage(format!(
            "unsupported hash scheme '{other}' (expected `blake3`)"
        ))),
    }
}

/// Parses and executes CLI arguments, writing deterministic output to `out`.
///
/// # Errors
/// Returns [`CliError`] on usage, path guard, validation, integrity, or I/O errors.
pub fn run_cli_args<I, S, W>(args: I, out: &mut W) -> Result<(), CliError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
    W: Write,
{
    let empty = EnvironmentSnapshot::empty(HostPlatform::current());
    run_cli_args_with_env(args, &empty, None, out)
}

/// Parses and executes CLI arguments with a caller-supplied [`EnvironmentSnapshot`] and `cwd`.
///
/// # Errors
/// Returns [`CliError`] on usage, path guard, configuration, validation, integrity, or I/O errors.
pub fn run_cli_args_with_env<I, S, W>(
    args: I,
    snapshot: &EnvironmentSnapshot,
    cwd: Option<&str>,
    out: &mut W,
) -> Result<(), CliError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
    W: Write,
{
    let cmd = parse_cli_args(args)?;
    execute_command_with_env(&cmd, snapshot, cwd, out)
}

/// Executes a parsed [`CliCommand`], writing deterministic output to `out`.
///
/// # Errors
/// Returns [`CliError`] on path guard, validation, integrity, or I/O failures.
pub fn execute_command<W: Write>(cmd: &CliCommand, out: &mut W) -> Result<(), CliError> {
    let empty = EnvironmentSnapshot::empty(HostPlatform::current());
    execute_command_with_env(cmd, &empty, None, out)
}

/// Executes a parsed [`CliCommand`] with a caller-supplied [`EnvironmentSnapshot`] and `cwd`.
///
/// # Errors
/// Returns [`CliError`] on path guard, configuration, validation, integrity, or I/O failures.
pub fn execute_command_with_env<W: Write>(
    cmd: &CliCommand,
    snapshot: &EnvironmentSnapshot,
    cwd: Option<&str>,
    out: &mut W,
) -> Result<(), CliError> {
    match cmd {
        CliCommand::Help => write_usage(out),
        CliCommand::Version => write_line(out, &format!("liminika {}", env!("CARGO_PKG_VERSION"))),
        CliCommand::Check {
            input,
            detach_local,
            json,
        } => cmd_check(input, *detach_local, *json, out),
        CliCommand::Pack {
            input,
            output,
            detach_local,
            hash,
            sign_key,
            asset_root,
            json,
        } => cmd_pack(
            &PackArgs {
                input,
                output,
                detach_local: *detach_local,
                hash: *hash,
                sign_key_path: sign_key.as_deref(),
                asset_root_override: asset_root.as_deref(),
                json: *json,
            },
            out,
        ),
        CliCommand::Verify {
            input,
            pubkey,
            simulate,
            map,
            steps,
            json,
        } => cmd_verify(
            &VerifyArgs {
                input,
                pubkey_path: pubkey.as_deref(),
                simulate: *simulate,
                map: *map,
                steps: *steps,
                json: *json,
            },
            out,
        ),
        CliCommand::Inspect {
            input,
            mermaid,
            detach_local,
            json,
        } => cmd_inspect(input, *mermaid, *detach_local, *json, out),
        CliCommand::Keygen {
            secret_out,
            public_out,
            force,
            json,
        } => cmd_keygen(secret_out, public_out, *force, *json, out),
        CliCommand::Init {
            output,
            force,
            json,
        } => cmd_init(output, *force, *json, out),
        CliCommand::Hash { input, json } => cmd_hash(input, *json, out),
        CliCommand::Env(opts) => cmd_env(opts, snapshot, cwd, out),
        CliCommand::Serve(opts) => cmd_serve(opts, out),
        CliCommand::VerifyConformance(opts) => cmd_verify_conformance(opts, out),
    }
}

fn write_usage<W: Write>(out: &mut W) -> Result<(), CliError> {
    write_line(
        out,
        &format!(
            "LiminiKa CLI v{}\n\
             \n\
             Usage:\n\
               liminika check <file.{EXT_BLUEPRINT}> [--detach-local] [--json]\n\
               liminika pack <file.{EXT_BLUEPRINT}> --out <out.{EXT_PACKAGE}> [--detach-local] \
             [--hash blake3] [--sign-key <key>] [--asset-root <dir>] [--json]\n\
               liminika verify <file.{EXT_PACKAGE}|file.{EXT_BLUEPRINT}> [--pubkey <pub>] \
             [--simulate] [--map] [--steps N] [--json]\n\
               liminika verify --conformance [--target runtime|shadow|gateway|integrity|all] \
             [--seed N] [--seeds N] [--steps N] [--json]\n\
               liminika inspect <file.{EXT_BLUEPRINT}> [--mermaid] [--detach-local] [--json]\n\
               liminika keygen --secret <secret.key> --public <public.pub> [--force] [--json]\n\
               liminika init <out.{EXT_BLUEPRINT}> [--force] [--json]\n\
               liminika hash <file> [--json]\n\
               liminika env [--config <path>] [--home-dir <path>] [--json]\n\
               liminika serve [--shadow] [--bind <127.x.y.z:port|[::1]:port>] \
             (--bearer-file <path> | --generate-bearer-file <path> [--force]) \
             [--ablation <stage>] [--telemetry-log <path>] [--telemetry-max-bytes <N>] \
             [--max-requests <N>] [--max-connections <N>] [--max-body-bytes <N>] [--json]\n\
               liminika --version | --help",
            env!("CARGO_PKG_VERSION")
        ),
    )
}

fn write_line<W: Write>(out: &mut W, text: &str) -> Result<(), CliError> {
    writeln!(out, "{text}").map_err(|e| CliError::Io(e.to_string()))
}

fn cmd_check<W: Write>(
    input: &Path,
    detach_local: bool,
    json: bool,
    out: &mut W,
) -> Result<(), CliError> {
    let checked = check_blueprint_file(input, detach_local)?;
    let graph = &checked.graph;

    if json {
        let payload = format!(
            "{{\n  \"ok\": true,\n  \"command\": \"check\",\n  \"target\": \"{}\",\n  \
             \"spaces\": {},\n  \"portable\": {},\n  \"local\": {},\n  \"resources\": {},\n  \
             \"public_base_crc32\": \"0x{:08x}\",\n  \"map_crc32\": \"0x{:08x}\"\n}}",
            escape_json(&checked.rel_label),
            graph.len(),
            checked.portable_count,
            checked.local_count,
            checked.resource_count,
            graph.public_base_crc32(),
            graph.map_crc32(TelemetryScope::LocalInclusive),
        );
        return write_line(out, &payload);
    }

    write_line(
        out,
        &format!(
            "OK {} spaces={} portable={} local={} resources={} \
             public_base_crc32=0x{:08X} map_crc32=0x{:08X}",
            input.display(),
            graph.len(),
            checked.portable_count,
            checked.local_count,
            checked.resource_count,
            graph.public_base_crc32(),
            graph.map_crc32(TelemetryScope::LocalInclusive),
        ),
    )
}

struct PackArgs<'a> {
    input: &'a Path,
    output: &'a Path,
    detach_local: bool,
    hash: HashScheme,
    sign_key_path: Option<&'a Path>,
    asset_root_override: Option<&'a Path>,
    json: bool,
}

fn cmd_pack<W: Write>(args: &PackArgs<'_>, out: &mut W) -> Result<(), CliError> {
    let summary = pack_blueprint_file(&PackBlueprintOptions {
        input: args.input,
        output: args.output,
        detach_local: args.detach_local,
        hash: args.hash,
        sign_key_path: args.sign_key_path,
        asset_root_override: args.asset_root_override,
    })?;

    if args.json {
        let payload = format!(
            "{{\n  \"ok\": true,\n  \"command\": \"pack\",\n  \"input\": \"{}\",\n  \
             \"output\": \"{}\",\n  \"bytes\": {},\n  \"hash\": \"{}\",\n  \
             \"signed\": {},\n  \"detach_local\": {}\n}}",
            escape_json(&summary.input_label),
            escape_json(&summary.output_label),
            summary.bytes_written,
            summary.hash,
            summary.signed,
            summary.detach_local,
        );
        return write_line(out, &payload);
    }

    write_line(
        out,
        &format!(
            "PACKED {} -> {} bytes={} hash={} signed={} detach_local={}",
            args.input.display(),
            args.output.display(),
            summary.bytes_written,
            summary.hash,
            summary.signed,
            summary.detach_local,
        ),
    )
}

struct VerifyArgs<'a> {
    input: &'a Path,
    pubkey_path: Option<&'a Path>,
    simulate: bool,
    map: bool,
    steps: usize,
    json: bool,
}

fn cmd_verify<W: Write>(args: &VerifyArgs<'_>, out: &mut W) -> Result<(), CliError> {
    let input = args.input;
    let pubkey_path = args.pubkey_path;
    let simulate = args.simulate;
    let map = args.map;
    let steps = args.steps;
    let json = args.json;

    let is_lmnk_ext = input
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(EXT_BLUEPRINT));

    if is_lmnk_ext && simulate {
        if pubkey_path.is_some() {
            return Err(CliError::Usage(
                "`--pubkey` is valid only for `.lmnkp` package verification".to_string(),
            ));
        }
        let outcome = simulate_blueprint_file(input, steps)?;
        let rendered = if map {
            if json {
                render_ddmin_map_json(
                    &outcome.target_label,
                    &outcome.graph,
                    &outcome.report,
                    TelemetryScope::LocalInclusive,
                )
            } else {
                render_ddmin_map_mermaid(
                    &outcome.graph,
                    &outcome.report,
                    TelemetryScope::LocalInclusive,
                )
            }
        } else if json {
            format_simulation_report_json(&outcome.target_label, &outcome.report)
        } else {
            let target_label = input.display().to_string();
            format_simulation_report_text(&target_label, &outcome.report)
        };
        write_line(out, &rendered)?;
        if !outcome.report.passed {
            let reason = outcome.report.violation.as_ref().map_or_else(
                || "bounded simulation failed".to_string(),
                |v| v.detail.clone(),
            );
            return Err(CliError::SimulationFailed(reason));
        }
        return Ok(());
    }

    if simulate {
        let outcome = simulate_package_file(input, pubkey_path, steps)?;
        if map {
            let rendered = if json {
                render_ddmin_map_json(
                    &outcome.target_label,
                    &outcome.graph,
                    &outcome.report,
                    TelemetryScope::PublicOnly,
                )
            } else {
                render_ddmin_map_mermaid(
                    &outcome.graph,
                    &outcome.report,
                    TelemetryScope::PublicOnly,
                )
            };
            write_line(out, &rendered)?;
        } else if json {
            write_line(
                out,
                &format_simulation_report_json(&outcome.target_label, &outcome.report),
            )?;
        } else {
            let target_label = input.display().to_string();
            let digest_hex = digest_to_hex(outcome.verified.integrity.computed_hash.as_slice());
            write_line(
                out,
                &format!(
                    "VERIFIED {} trust={} hash={} digest={} spaces={} resources={} \
                     public_base_crc32=0x{:08X}",
                    input.display(),
                    outcome.verified.integrity.trust_level,
                    outcome.verified.integrity.scheme,
                    digest_hex,
                    outcome.report.spaces_total,
                    outcome.verified.document.resources.len(),
                    outcome.report.public_base_crc32,
                ),
            )?;
            write_line(
                out,
                &format_simulation_report_text(&target_label, &outcome.report),
            )?;
        }
        if !outcome.report.passed {
            let reason = outcome.report.violation.as_ref().map_or_else(
                || "bounded simulation failed".to_string(),
                |v| v.detail.clone(),
            );
            return Err(CliError::SimulationFailed(reason));
        }
        return Ok(());
    }

    let summary = verify_package_file(input, pubkey_path)?;

    if json {
        let payload = format!(
            "{{\n  \"ok\": true,\n  \"command\": \"verify\",\n  \"target\": \"{}\",\n  \
             \"trust\": \"{}\",\n  \"hash\": \"{}\",\n  \"digest\": \"{}\",\n  \
             \"spaces\": {},\n  \"resources\": {},\n  \"public_base_crc32\": \"0x{:08x}\"\n}}",
            escape_json(&summary.target_label),
            summary.verified.integrity.trust_level,
            summary.verified.integrity.scheme,
            summary.digest_hex,
            summary.spaces_count,
            summary.verified.document.resources.len(),
            summary.public_base_crc32,
        );
        return write_line(out, &payload);
    }

    write_line(
        out,
        &format!(
            "VERIFIED {} trust={} hash={} digest={} spaces={} resources={} \
             public_base_crc32=0x{:08X}",
            input.display(),
            summary.verified.integrity.trust_level,
            summary.verified.integrity.scheme,
            summary.digest_hex,
            summary.spaces_count,
            summary.verified.document.resources.len(),
            summary.public_base_crc32,
        ),
    )
}

fn cmd_inspect<W: Write>(
    input: &Path,
    mermaid: bool,
    detach_local: bool,
    json: bool,
    out: &mut W,
) -> Result<(), CliError> {
    let checked = check_blueprint_file(input, detach_local)?;
    let graph = &checked.graph;
    let rel = &checked.rel_label;
    let rule_summary: RuleTablePartitionSummary = canonical_lossless_rule_table_summary();

    if json {
        let mut payload = String::with_capacity(512);
        let _ = writeln!(payload, "{{");
        let _ = writeln!(payload, "  \"ok\": true,");
        let _ = writeln!(payload, "  \"command\": \"inspect\",");
        let _ = writeln!(payload, "  \"target\": \"{}\",", escape_json(rel));
        let _ = writeln!(payload, "  \"spaces_count\": {},", graph.len());
        let _ = writeln!(
            payload,
            "  \"public_base_crc32\": \"0x{:08x}\",",
            graph.public_base_crc32()
        );
        let _ = writeln!(
            payload,
            "  \"map_crc32\": \"0x{:08x}\",",
            graph.map_crc32(TelemetryScope::LocalInclusive)
        );
        let _ = writeln!(
            payload,
            "  \"rule_table_partitions\": {{\"unobserved\": {}, \"interior\": {}, \
             \"exterior\": {}, \"undefined\": {}, \"diff_from_baseline\": {}}},",
            rule_summary.unobserved.count(),
            rule_summary.interior.count(),
            rule_summary.exterior.count(),
            rule_summary.undefined.count(),
            rule_summary.diff_from_baseline.count(),
        );
        if mermaid {
            let diagram = graph.render_mermaid(None, TelemetryScope::LocalInclusive);
            let _ = writeln!(payload, "  \"mermaid\": \"{}\",", escape_json(&diagram));
        }
        payload.push_str("  \"spaces\": [");
        if !graph.is_empty() {
            payload.push('\n');
            for idx in 0..graph.len() {
                let id = liminika_runtime::SpaceId(idx as u32);
                if let Some(node) = graph.node(id) {
                    let name = graph.name(id).unwrap_or("space");
                    let scope = if node.is_local_only {
                        "LocalOnly"
                    } else {
                        "Portable"
                    };
                    let parents_json: Vec<String> = graph
                        .parents(id)
                        .iter()
                        .zip(graph.parent_ports(id))
                        .map(|(p, port)| format!("{{\"id\": {}, \"port\": {port}}}", p.0))
                        .collect();
                    let req_mask = graph.required_parent_mask(id);
                    let comma = if idx + 1 < graph.len() { "," } else { "" };
                    let _ = writeln!(
                        payload,
                        "    {{\"id\": {}, \"name\": \"{}\", \"scope\": \"{scope}\", \
                         \"parents\": [{}], \"required_parent_mask\": \"0x{:02x}\", \
                         \"tags\": \"0x{:02x}\", \"topology_crc32\": \"0x{:08x}\"}}{comma}",
                        id.0,
                        escape_json(name),
                        parents_json.join(", "),
                        req_mask,
                        node.transitive_tags.raw(),
                        node.topology_crc32,
                    );
                }
            }
            payload.push_str("  ]\n");
        } else {
            payload.push_str("]\n");
        }
        payload.push('}');
        return write_line(out, &payload);
    }

    if mermaid {
        let diagram = graph.render_mermaid(None, TelemetryScope::LocalInclusive);
        out.write_all(diagram.as_bytes())
            .map_err(|e| CliError::Io(e.to_string()))?;
        return Ok(());
    }

    write_line(
        out,
        &format!(
            "INSPECT {} spaces={} public_base_crc32=0x{:08X} map_crc32=0x{:08X} \
             rule_table={}/{}/{}/{}(diff={})",
            input.display(),
            graph.len(),
            graph.public_base_crc32(),
            graph.map_crc32(TelemetryScope::LocalInclusive),
            rule_summary.unobserved.count(),
            rule_summary.interior.count(),
            rule_summary.exterior.count(),
            rule_summary.undefined.count(),
            rule_summary.diff_from_baseline.count(),
        ),
    )?;
    for idx in 0..graph.len() {
        let id = liminika_runtime::SpaceId(idx as u32);
        if let Some(node) = graph.node(id) {
            let name = graph.name(id).unwrap_or("space");
            let scope = if node.is_local_only {
                "LocalOnly"
            } else {
                "Portable"
            };
            let parent_entries: Vec<String> = graph
                .parents(id)
                .iter()
                .zip(graph.parent_ports(id))
                .map(|(p, port)| format!("S{}@p{port}", p.0))
                .collect();
            let parent_str = if parent_entries.is_empty() {
                "root".to_string()
            } else {
                parent_entries.join("|")
            };
            let req_mask = graph.required_parent_mask(id);
            write_line(
                out,
                &format!(
                    "  S{} {} [{}] parent={} req=0x{:02X} tags=0x{:02X} topology_crc32=0x{:08X}",
                    id.0,
                    name,
                    scope,
                    parent_str,
                    req_mask,
                    node.transitive_tags.raw(),
                    node.topology_crc32,
                ),
            )?;
        }
    }
    Ok(())
}

fn cmd_keygen<W: Write>(
    secret_out: &Path,
    public_out: &Path,
    force: bool,
    json: bool,
    out: &mut W,
) -> Result<(), CliError> {
    let summary = generate_signing_keypair_files(secret_out, public_out, force)?;
    if json {
        let payload = format!(
            "{{\n  \"ok\": true,\n  \"command\": \"keygen\",\n  \"secret_name\": \"{}\",\n  \
             \"public_name\": \"{}\",\n  \"pubkey_hex\": \"{}\",\n  \"overwritten\": {}\n}}",
            escape_json(&summary.secret_label),
            escape_json(&summary.public_label),
            summary.pubkey_hex,
            summary.overwritten,
        );
        return write_line(out, &payload);
    }
    write_line(
        out,
        &format!(
            "KEYGEN secret={} public={} pubkey_hex={}",
            secret_out.display(),
            public_out.display(),
            summary.pubkey_hex,
        ),
    )
}

fn cmd_init<W: Write>(output: &Path, force: bool, json: bool, out: &mut W) -> Result<(), CliError> {
    let label = blueprint_rel_label(output);
    let stem = output
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(DEFAULT_STARTER_ROOT_NAME);
    let content = render_starter_blueprint(&label, stem);
    let summary = write_starter_blueprint_file(output, &content, force)?;

    if json {
        let payload = format!(
            "{{\n  \"ok\": true,\n  \"command\": \"init\",\n  \"target\": \"{}\",\n  \
             \"bytes\": {},\n  \"spaces\": {},\n  \"overwritten\": {}\n}}",
            escape_json(&summary.target_label),
            summary.bytes_written,
            summary.spaces_count,
            summary.overwritten,
        );
        return write_line(out, &payload);
    }

    write_line(
        out,
        &format!(
            "INITIALIZED {} bytes={} spaces={}",
            output.display(),
            summary.bytes_written,
            summary.spaces_count,
        ),
    )
}

fn cmd_hash<W: Write>(input: &Path, json: bool, out: &mut W) -> Result<(), CliError> {
    let digest = hash_bounded_file_blake3(input)?;
    let hex = digest_to_hex(&digest);
    if json {
        let label = blueprint_rel_label(input);
        let payload = format!(
            "{{\n  \"ok\": true,\n  \"command\": \"hash\",\n  \"target\": \"{}\",\n  \
             \"hash\": \"blake3\",\n  \"digest\": \"{}\"\n}}",
            escape_json(&label),
            hex,
        );
        return write_line(out, &payload);
    }
    out.write_all(format!("{hex}\n").as_bytes())
        .map_err(|e| CliError::Io(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cli_args_handles_all_subcommands_and_rejects_bad_flags() {
        assert_eq!(parse_cli_args(["--help"]).unwrap(), CliCommand::Help);
        assert_eq!(parse_cli_args(["--version"]).unwrap(), CliCommand::Version);
        assert_eq!(
            parse_cli_args(["check", "a.lmnk"]).unwrap(),
            CliCommand::Check {
                input: PathBuf::from("a.lmnk"),
                detach_local: false,
                json: false,
            }
        );
        assert_eq!(
            parse_cli_args(["check", "a.lmnk", "--json"]).unwrap(),
            CliCommand::Check {
                input: PathBuf::from("a.lmnk"),
                detach_local: false,
                json: true,
            }
        );
        assert_eq!(
            parse_cli_args(["pack", "a.lmnk", "--out", "a.lmnkp"]).unwrap(),
            CliCommand::Pack {
                input: PathBuf::from("a.lmnk"),
                output: PathBuf::from("a.lmnkp"),
                detach_local: false,
                hash: HashScheme::Blake3,
                sign_key: None,
                asset_root: None,
                json: false,
            }
        );
        assert_eq!(
            parse_cli_args([
                "pack",
                "a.lmnk",
                "--out",
                "a.lmnkp",
                "--detach-local",
                "--hash",
                "blake3",
                "--sign-key",
                "k.key",
                "--json",
            ])
            .unwrap(),
            CliCommand::Pack {
                input: PathBuf::from("a.lmnk"),
                output: PathBuf::from("a.lmnkp"),
                detach_local: true,
                hash: HashScheme::Blake3,
                sign_key: Some(PathBuf::from("k.key")),
                asset_root: None,
                json: true,
            }
        );
        assert!(
            parse_cli_args(["pack", "a.lmnk", "--out", "b.lmnkp", "--hash", "sha256"]).is_err()
        );
        assert_eq!(
            parse_cli_args(["verify", "a.lmnkp", "--pubkey", "k.pub", "--json"]).unwrap(),
            CliCommand::Verify {
                input: PathBuf::from("a.lmnkp"),
                pubkey: Some(PathBuf::from("k.pub")),
                simulate: false,
                map: false,
                steps: DEFAULT_SIMULATION_STEPS,
                json: true,
            }
        );
        assert_eq!(
            parse_cli_args([
                "verify",
                "a.lmnk",
                "--simulate",
                "--map",
                "--steps",
                "24",
                "--json",
            ])
            .unwrap(),
            CliCommand::Verify {
                input: PathBuf::from("a.lmnk"),
                pubkey: None,
                simulate: true,
                map: true,
                steps: 24,
                json: true,
            }
        );
        assert!(parse_cli_args(["verify", "a.lmnk", "--map"]).is_err());
        assert!(parse_cli_args(["verify", "a.lmnk", "--simulate", "--map", "--map"]).is_err());
        assert_eq!(
            parse_cli_args(["init", "starter.lmnk", "--force", "--json"]).unwrap(),
            CliCommand::Init {
                output: PathBuf::from("starter.lmnk"),
                force: true,
                json: true,
            }
        );
        assert!(parse_cli_args(["verify", "a.lmnkp", "--steps", "16"]).is_err());
        assert!(parse_cli_args(["verify", "a.lmnk", "--simulate", "--steps", "0"]).is_err());
        assert_eq!(
            parse_cli_args(["inspect", "a.lmnk", "--mermaid", "--json"]).unwrap(),
            CliCommand::Inspect {
                input: PathBuf::from("a.lmnk"),
                mermaid: true,
                detach_local: false,
                json: true,
            }
        );
        assert_eq!(
            parse_cli_args([
                "keygen", "--secret", "s.key", "--public", "p.pub", "--force", "--json",
            ])
            .unwrap(),
            CliCommand::Keygen {
                secret_out: PathBuf::from("s.key"),
                public_out: PathBuf::from("p.pub"),
                force: true,
                json: true,
            }
        );

        assert_eq!(
            parse_cli_args(["hash", "assets/table.bin"]).unwrap(),
            CliCommand::Hash {
                input: PathBuf::from("assets/table.bin"),
                json: false,
            }
        );
        assert_eq!(
            parse_cli_args(["hash", "assets/table.bin", "--json"]).unwrap(),
            CliCommand::Hash {
                input: PathBuf::from("assets/table.bin"),
                json: true,
            }
        );
        assert!(parse_cli_args(["hash", "assets/table.bin", "--json", "--json"]).is_err());
        assert!(parse_cli_args(["hash"]).is_err());
        assert!(parse_cli_args(["hash", "a.bin", "b.bin"]).is_err());
        assert!(parse_cli_args(["hash", "--unknown", "a.bin"]).is_err());
        assert!(parse_cli_args(["check", "a.lmnk", "--json", "--json"]).is_err());
        assert!(parse_cli_args(["init", "a.lmnk", "--force", "--force"]).is_err());
        assert!(parse_cli_args(["verify", "--pubkey", "k.pub", "--conformance"]).is_err());

        assert!(parse_cli_args(["pack", "a.lmnk", "--out", "b.lmnkp", "--hash", "md5"]).is_err());
        assert!(
            parse_cli_args(["keygen", "--secret", "same.key", "--public", "same.key"]).is_err()
        );
        assert!(parse_cli_args(["unknown-cmd"]).is_err());
    }

    #[test]
    fn cli_error_boundary_matrix_fires_all_six_cli_error_variants() {
        use std::fs;
        let check = |input: PathBuf| CliCommand::Check {
            input,
            detach_local: false,
            json: false,
        };
        let mut out = Vec::new();
        assert!(matches!(
            parse_cli_args(["unknown-subcmd"]),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            execute_command(&check(PathBuf::from("")), &mut out),
            Err(CliError::PathGuard(_))
        ));
        let tmp =
            std::env::temp_dir().join(format!("liminika_cli_err_matrix_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let _ = fs::create_dir_all(&tmp);
        assert!(matches!(
            execute_command(&check(tmp.join("missing_file.lmnk")), &mut out),
            Err(CliError::Io(_))
        ));
        let bad_lmnk = tmp.join("bad_syntax.lmnk");
        fs::write(&bad_lmnk, "lmnk 1.0\nspace broken {").expect("write bad lmnk");
        assert!(matches!(
            execute_command(&check(bad_lmnk), &mut out),
            Err(CliError::Compile(_))
        ));

        let bad_pkg = tmp.join("corrupt.lmnkp");
        fs::write(&bad_pkg, b"NOT_A_VALID_LMNKP_ZIP").expect("write bad pkg");
        assert!(matches!(
            execute_command(
                &CliCommand::Verify {
                    input: bad_pkg,
                    pubkey: None,
                    simulate: false,
                    map: false,
                    steps: DEFAULT_SIMULATION_STEPS,
                    json: false,
                },
                &mut out,
            ),
            Err(CliError::Package(_))
        ));

        let bad_pub = tmp.join("bad.pub");
        fs::write(&bad_pub, b"short_key").expect("write bad pubkey");
        let valid_lmnk = tmp.join("ok.lmnk");
        let valid_pkg = tmp.join("ok.lmnkp");
        fs::write(&valid_lmnk, "lmnk 1.0\nspace root { role = anchor }\n").expect("write ok lmnk");
        execute_command(
            &CliCommand::Pack {
                input: valid_lmnk,
                output: valid_pkg.clone(),
                detach_local: false,
                hash: HashScheme::Blake3,
                sign_key: None,
                asset_root: None,
                json: false,
            },
            &mut out,
        )
        .expect("pack valid pkg");
        assert!(matches!(
            execute_command(
                &CliCommand::Verify {
                    input: valid_pkg,
                    pubkey: Some(bad_pub),
                    simulate: false,
                    map: false,
                    steps: DEFAULT_SIMULATION_STEPS,
                    json: false,
                },
                &mut out,
            ),
            Err(CliError::Integrity(_))
        ));

        // Genuine CliError::SimulationFailed via execute_command on a valid `.lmnk` exceeding
        // MAX_SIMULATION_SPACES (256).
        let oversize_lmnk = tmp.join("oversize_sim.lmnk");
        let mut oversize_src = String::from("lmnk 1.0\n");
        for i in 0..=liminika_runtime::MAX_SIMULATION_SPACES {
            oversize_src.push_str(&format!("space s{i} {{ role = anchor }}\n"));
        }
        fs::write(&oversize_lmnk, oversize_src).expect("write oversize sim lmnk");
        let sim_err = execute_command(
            &CliCommand::Verify {
                input: oversize_lmnk,
                pubkey: None,
                simulate: true,
                map: false,
                steps: DEFAULT_SIMULATION_STEPS,
                json: false,
            },
            &mut out,
        )
        .expect_err("oversize blueprint must trigger genuine CliError::SimulationFailed");
        assert!(matches!(sim_err, CliError::SimulationFailed(_)));
        assert!(sim_err.to_string().contains("simulation"));

        // `read_lmnk_file` / `read_lmnkp_file` via `liminika-kit` must route through
        // `platform/fs::read_bounded_file` and reject non-regular directory targets fail-closed.
        assert!(matches!(
            liminika_kit::read_lmnk_file(&tmp).map_err(CliError::from),
            Err(CliError::Io(_)) | Err(CliError::PathGuard(_))
        ));
        assert!(matches!(
            liminika_kit::read_lmnkp_file(&tmp).map_err(CliError::from),
            Err(CliError::Io(_)) | Err(CliError::PathGuard(_))
        ));

        // Genuine CliError::SlotSeal via liminika-kit on an ephemeral pipeline write.
        let mut recovery_raw = [0x42u8; 32];
        let ring = liminika_runtime::SlotKeyRing::recovery_only(
            liminika_runtime::SlotKek::from_bytes_zeroizing(&mut recovery_raw)
                .expect("recovery kek"),
        );
        let pipe = liminika_kit::open_sealed_pipeline(
            &tmp,
            ring,
            liminika_runtime::PersistenceMode::Persistent,
            liminika_runtime::IntegrityPolicy::RequireContentHash,
        )
        .expect("open pipeline");
        let expect = liminika_runtime::StateLoadExpectation {
            topology_crc32: 1,
            space_binding_blake3: [0x11; 32],
            is_local_only: true,
            parent_count: 0,
        };
        let seal_err = pipe
            .heal_degraded_slot("spaces/s0.lmnkl", expect)
            .map_err(KitError::from)
            .map_err(CliError::from)
            .expect_err("recovery-only heal must trigger genuine CliError::SlotSeal");
        assert!(matches!(
            seal_err,
            CliError::SlotSeal(SlotSealError::PrimaryKekRequired)
        ));
        assert_eq!(seal_err.exit_code(), 3);
        assert_eq!(
            seal_err.error_code(),
            SlotRecoveryAction::RecoveryKeyRequired.as_str()
        );
        assert!(format_cli_error_json(&seal_err).contains("recovery_key_required"));

        // Key-file ACL violations and Runtime-mediated integrity/poison failures MUST map to
        // exit code 3 (never downgraded to exit code 1 I/O).
        let key_acl = CliError::from(KitError::Integrity(KitError::map_storage_for_key(
            StorageError::Acl(liminika_runtime::AclEnforceError::VerificationFailed),
        )));
        assert!(matches!(
            key_acl,
            CliError::Integrity(IntegrityError::Acl(_))
        ));
        assert_eq!(key_acl.exit_code(), 3);
        assert_eq!(key_acl.error_code(), "key_acl_violation");

        let storage_acl = CliError::from(KitError::Storage(StorageError::Acl(
            liminika_runtime::AclEnforceError::VerificationFailed,
        )));
        assert!(matches!(
            storage_acl,
            CliError::Storage(StorageError::Acl(_))
        ));
        assert_eq!(storage_acl.exit_code(), 3);
        assert_eq!(storage_acl.error_code(), "storage_acl_violation");

        let runtime_poison = CliError::from(KitError::Runtime(RuntimeError::Pager(
            PagerError::StateStore(StateStoreError::from(SlotSealError::IntegrityUndefined)),
        )));
        assert!(matches!(runtime_poison, CliError::Runtime(_)));
        assert_eq!(runtime_poison.exit_code(), 3);
        assert_eq!(runtime_poison.error_code(), "runtime_integrity_error");

        let runtime_io = CliError::from(KitError::Runtime(RuntimeError::Pager(
            PagerError::StateStore(StateStoreError::Io(std::io::ErrorKind::WouldBlock)),
        )));
        assert_eq!(runtime_io.exit_code(), 1);
        assert_eq!(runtime_io.error_code(), "runtime_io_error");

        // Policy/limit/process/shadow KitError variants stay exit 3 (never downgraded to 1),
        // while NetError::DeadlineExceeded maps to transient exit 1.
        let file_limit = CliError::from(KitError::FileLimitExceeded);
        assert_eq!(file_limit.exit_code(), 3);
        let proc_policy = CliError::from(KitError::Process(ProcessError::InvalidPermit));
        assert!(matches!(proc_policy, CliError::PolicyRejected(_)));
        assert_eq!(proc_policy.exit_code(), 3);
        assert_eq!(proc_policy.error_code(), "policy_rejected");
        let proc_io = CliError::from(KitError::Process(ProcessError::SpawnFailed(
            std::io::ErrorKind::NotFound,
        )));
        assert_eq!(proc_io.exit_code(), 1);
        let net_deadline = CliError::from(KitError::Net(NetError::DeadlineExceeded));
        assert_eq!(net_deadline.exit_code(), 1);
        assert_eq!(net_deadline.error_code(), "gateway_io_error");

        let _ = fs::remove_dir_all(&tmp);
    }
}
