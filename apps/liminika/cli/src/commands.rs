// name: apps/liminika/cli/src/commands.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-external-dependency CLI argument parser and thin subcommand dispatcher over
//! `liminika-spec`, `liminika-runtime`, and `liminika-platform-{fs,crypto,process}`.
//!
//! Supported subcommands:
//! - `check <file.lmnk> [--detach-local] [--json]`
//! - `pack <file.lmnk> --out <out.lmnkp> [--detach-local] [--hash blake3]`
//!   `[--sign-key <key>] [--asset-root <dir>] [--json]`
//! - `verify <file.lmnkp|file.lmnk> [--pubkey <pub>] [--simulate] [--map] [--steps N] [--json]`
//! - `inspect <file.lmnk> [--mermaid] [--detach-local] [--json]`
//! - `keygen --secret <secret.key> --public <public.pub> [--force] [--json]`
//! - `init <out.lmnk> [--force] [--json]`
//! - `hash <file>`

use std::fmt::{self, Write as _};
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use liminika_platform_crypto::{
    AuditedCryptoProvider, OsNonceSource, SigningKeyPair, validate_verifying_key_slice,
    verify_lmnkp, verify_lmnkp_bytes,
};
use liminika_platform_fs::{
    LocalFileIoError, ensure_local_output_creatable, read_bounded_file, read_confined_bounded_file,
    read_secret_seed_into, same_existing_file_identity, validate_local_output_path,
    write_atomic_key_public_checked, write_atomic_local_file, write_atomic_package_file,
    write_atomic_secret_seed_checked,
};
#[cfg(windows)]
use liminika_platform_process::WindowsSystem32AclEnforcer;
use liminika_runtime::{
    DEFAULT_SIMULATION_STEPS, EXT_BLUEPRINT, EXT_PACKAGE, HashAlgorithm, IntegrityError,
    IntegrityPolicy, LMNKP_MAX_PACKAGE_BYTES, LmnkPackageError, MAX_SIMULATION_STEPS,
    PathGuardError, PublicSealReport, RuleTablePartitionSummary, SigningKeyPort, SpecCompileError,
    SpecCompileFailure, StateSealCipher, TelemetryScope, TopologyGraph, VerifyingPublicKey,
    canonical_lossless_rule_table_summary, compile_spec_to_blueprint, default_runtime_bounds,
    default_runtime_residual, digest_to_hex, escape_json, find_host_path_fragment,
    format_ddmin_map_json, format_ddmin_map_mermaid, format_simulation_report_json,
    format_simulation_report_text, pack_lmnk_with_loader_and_port, scrub_vec_capacity,
    simulate_lmnk_source_with_graph, simulate_verified_package, verify_lmnkp_public_seal,
};
use liminika_spec::{LMNK_SPEC_MAX_INPUT_BYTES, parse_and_validate_lmnk};

use crate::blueprint::{DEFAULT_STARTER_ROOT_NAME, render_starter_blueprint};

/// Verifies a `.lmnkp` package's cryptographic integrity via `platform/crypto` and audits its
/// public distribution seal strictly through [`liminika_runtime::verify_lmnkp_public_seal`].
///
/// # Errors
/// Returns [`LmnkPackageError`] when framing, hash/signature integrity, or spec parsing fails.
pub fn verify_lmnkp_public_seal_bytes(
    bytes: &[u8],
    policy: &IntegrityPolicy,
) -> Result<PublicSealReport, LmnkPackageError> {
    let verified = verify_lmnkp_bytes(bytes, policy)?;
    Ok(verify_lmnkp_public_seal(&verified))
}

/// Upper byte bound enforced when reading a `.lmnk` source file from disk (`1 MiB`).
const MAX_LMNK_READ_BYTES: u64 = LMNK_SPEC_MAX_INPUT_BYTES as u64;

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
        /// Cryptographic content digest algorithm (`blake3`).
        hash: HashAlgorithm,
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
    },
}

/// Structured fail-closed error returned by `liminika-cli`.
#[derive(Debug)]
pub enum CliError {
    /// Invalid or missing command-line flags or arguments.
    Usage(String),
    /// Path guard rejection on an input or output filesystem path.
    PathGuard(PathGuardError),
    /// `.lmnk` specification parsing, compilation, or `TopologyGraph` static audit failure.
    Compile(SpecCompileError),
    /// `.lmnkp` packing or verification failure.
    Package(LmnkPackageError),
    /// Cryptographic key or integrity error.
    Integrity(IntegrityError),
    /// Bounded in-memory simulation or `.lmnkp` public-seal audit detected a violation.
    SimulationFailed(String),
    /// Bounded filesystem or output-stream I/O error.
    Io(String),
}

impl CliError {
    /// Returns the deterministic process exit code for this error:
    /// - `1`: runtime, I/O, or specification parse error
    /// - `2`: CLI argument or flag misuse
    /// - `3`: policy, path-confinement, integrity, package-verification, or simulation violation
    #[must_use]
    pub const fn exit_code(&self) -> u8 {
        match self {
            Self::Usage(_) => 2,
            Self::Io(_) => 1,
            Self::PathGuard(_) | Self::SimulationFailed(_) => 3,
            Self::Compile(SpecCompileError::Spec(_)) => 1,
            Self::Compile(_) => 3,
            Self::Integrity(IntegrityError::Io(_) | IntegrityError::RngFailed) => 1,
            Self::Integrity(_) => 3,
            Self::Package(LmnkPackageError::Io) => 1,
            Self::Package(LmnkPackageError::Compile(SpecCompileFailure::Spec { .. })) => 1,
            Self::Package(LmnkPackageError::Integrity(
                IntegrityError::Io(_) | IntegrityError::RngFailed,
            )) => 1,
            Self::Package(_) => 3,
        }
    }

    /// Returns a stable, host-path-free machine-readable error code identifier for `--json` output.
    #[must_use]
    pub const fn error_code(&self) -> &'static str {
        match self {
            Self::Usage(_) => "usage_error",
            Self::PathGuard(_) => "path_guard_rejected",
            Self::Compile(SpecCompileError::Spec(_)) => "spec_parse_error",
            Self::Compile(_) => "policy_compile_rejected",
            Self::Package(LmnkPackageError::LocalContamination) => "package_local_contamination",
            Self::Package(LmnkPackageError::EphemeralPersistenceDenied) => {
                "package_ephemeral_denied"
            }
            Self::Package(LmnkPackageError::Io) => "package_io_error",
            Self::Package(_) => "package_verification_failed",
            Self::Integrity(IntegrityError::Io(_) | IntegrityError::RngFailed) => {
                "integrity_io_error"
            }
            Self::Integrity(_) => "integrity_verification_failed",
            Self::SimulationFailed(_) => "simulation_failed",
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
            Self::SimulationFailed(msg) => write!(f, "simulation verification failed: {msg}"),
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

impl From<SpecCompileError> for CliError {
    fn from(e: SpecCompileError) -> Self {
        Self::Compile(e)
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
            "--detach-local" => detach_local = true,
            "--json" => json = true,
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `check`")));
            }
            path => {
                if input.is_some() {
                    return Err(CliError::Usage(
                        "`check` accepts exactly one <file.lmnk> argument".to_string(),
                    ));
                }
                input = Some(PathBuf::from(path));
            }
        }
    }
    let Some(input) = input else {
        return Err(CliError::Usage(
            "liminika check <file.lmnk> [--detach-local] [--json]".to_string(),
        ));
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
    let mut hash = HashAlgorithm::default();
    let mut sign_key: Option<PathBuf> = None;
    let mut asset_root: Option<PathBuf> = None;
    let mut json = false;

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out" | "-o" => {
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--out <out.lmnkp>`".to_string())
                })?;
                output = Some(PathBuf::from(val));
            }
            "--detach-local" => detach_local = true,
            "--hash" => {
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--hash blake3`".to_string())
                })?;
                hash = parse_hash_algorithm(&val)?;
            }
            "--sign-key" => {
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--sign-key <key>`".to_string())
                })?;
                sign_key = Some(PathBuf::from(val));
            }
            "--asset-root" => {
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--asset-root <dir>`".to_string())
                })?;
                asset_root = Some(PathBuf::from(val));
            }
            "--json" => json = true,
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `pack`")));
            }
            path => {
                if input.is_some() {
                    return Err(CliError::Usage(
                        "`pack` accepts one positional <file.lmnk>; use `--out <out.lmnkp>`"
                            .to_string(),
                    ));
                }
                input = Some(PathBuf::from(path));
            }
        }
    }

    let (Some(input), Some(output)) = (input, output) else {
        return Err(CliError::Usage(
            "liminika pack <file.lmnk> --out <out.lmnkp> [--detach-local] \
             [--hash blake3] [--sign-key <key>] [--asset-root <dir>] [--json]"
                .to_string(),
        ));
    };
    Ok(CliCommand::Pack {
        input,
        output,
        detach_local,
        hash,
        sign_key,
        asset_root,
        json,
    })
}

fn parse_verify_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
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
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--pubkey <pub>`".to_string())
                })?;
                pubkey = Some(PathBuf::from(val));
            }
            "--simulate" => simulate = true,
            "--map" => {
                if map {
                    return Err(CliError::Usage(
                        "duplicate `--map` flag on `verify`".to_string(),
                    ));
                }
                map = true;
            }
            "--steps" => {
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
            "--json" => json = true,
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `verify`")));
            }
            path => {
                if input.is_some() {
                    return Err(CliError::Usage(
                        "`verify` accepts exactly one <file.lmnkp|file.lmnk> argument".to_string(),
                    ));
                }
                input = Some(PathBuf::from(path));
            }
        }
    }

    let Some(input) = input else {
        return Err(CliError::Usage(
            "liminika verify <file.lmnkp|file.lmnk> [--pubkey <pub>] [--simulate] \
             [--map] [--steps N] [--json]"
                .to_string(),
        ));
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
            "--force" => force = true,
            "--json" => json = true,
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `init`")));
            }
            path => {
                if output.is_some() {
                    return Err(CliError::Usage(
                        "`init` accepts exactly one <out.lmnk> argument".to_string(),
                    ));
                }
                output = Some(PathBuf::from(path));
            }
        }
    }

    let Some(output) = output else {
        return Err(CliError::Usage(
            "liminika init <out.lmnk> [--force] [--json]".to_string(),
        ));
    };
    Ok(CliCommand::Init {
        output,
        force,
        json,
    })
}

fn parse_hash_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut input: Option<PathBuf> = None;
    for arg in it.by_ref() {
        match arg.as_str() {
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
        return Err(CliError::Usage("liminika hash <file>".to_string()));
    };
    Ok(CliCommand::Hash { input })
}

fn parse_inspect_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut input: Option<PathBuf> = None;
    let mut mermaid = false;
    let mut detach_local = false;
    let mut json = false;

    for arg in it.by_ref() {
        match arg.as_str() {
            "--mermaid" => mermaid = true,
            "--detach-local" => detach_local = true,
            "--json" => json = true,
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `inspect`")));
            }
            path => {
                if input.is_some() {
                    return Err(CliError::Usage(
                        "`inspect` accepts exactly one <file.lmnk> argument".to_string(),
                    ));
                }
                input = Some(PathBuf::from(path));
            }
        }
    }

    let Some(input) = input else {
        return Err(CliError::Usage(
            "liminika inspect <file.lmnk> [--mermaid] [--detach-local] [--json]".to_string(),
        ));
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
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--secret <secret.key>`".to_string())
                })?;
                secret_out = Some(PathBuf::from(val));
            }
            "--public" => {
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--public <public.pub>`".to_string())
                })?;
                public_out = Some(PathBuf::from(val));
            }
            "--force" => force = true,
            "--json" => json = true,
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

fn parse_hash_algorithm(raw: &str) -> Result<HashAlgorithm, CliError> {
    match raw.to_ascii_lowercase().as_str() {
        "blake3" => Ok(HashAlgorithm::Blake3),
        other => Err(CliError::Usage(format!(
            "unsupported hash algorithm '{other}' (expected `blake3`)"
        ))),
    }
}

/// Parses and executes CLI arguments, writing deterministic output to `out`.
///
/// # Errors
/// Returns [`CliError`] on argument errors, path guard violations, validation/audit failures,
/// package integrity errors, or I/O errors.
pub fn run_cli_args<I, S, W>(args: I, out: &mut W) -> Result<(), CliError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
    W: Write,
{
    let cmd = parse_cli_args(args)?;
    execute_command(&cmd, out)
}

/// Executes a parsed [`CliCommand`], writing deterministic output to `out`.
///
/// # Errors
/// Returns [`CliError`] on path guard violations, `.lmnk` spec or graph validation failures,
/// package validation-gate rejections, cryptographic verification errors, or I/O failures.
pub fn execute_command<W: Write>(cmd: &CliCommand, out: &mut W) -> Result<(), CliError> {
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
        CliCommand::Hash { input } => cmd_hash(input, out),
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
               liminika inspect <file.{EXT_BLUEPRINT}> [--mermaid] [--detach-local] [--json]\n\
               liminika keygen --secret <secret.key> --public <public.pub> [--force] [--json]\n\
               liminika init <out.{EXT_BLUEPRINT}> [--force] [--json]\n\
               liminika hash <file>\n\
               liminika --version | --help",
            env!("CARGO_PKG_VERSION")
        ),
    )
}

fn write_line<W: Write>(out: &mut W, text: &str) -> Result<(), CliError> {
    writeln!(out, "{text}").map_err(|e| CliError::Io(e.to_string()))
}

fn read_lmnk_bounded(path: &Path) -> Result<String, CliError> {
    let buf = read_bounded_file(path, MAX_LMNK_READ_BYTES).map_err(|err| match err {
        LocalFileIoError::PathGuard(pg) => CliError::PathGuard(pg),
        LocalFileIoError::LimitExceeded => CliError::Io(format!(
            "'{}' exceeds maximum source ceiling ({MAX_LMNK_READ_BYTES} B)",
            path.display()
        )),
        other => CliError::Io(format!("cannot read '{}': {other}", path.display())),
    })?;
    String::from_utf8(buf)
        .map_err(|_| CliError::Io(format!("'{}' is not valid UTF-8", path.display())))
}

fn read_lmnkp_bounded(path: &Path) -> Result<Vec<u8>, CliError> {
    read_bounded_file(path, LMNKP_MAX_PACKAGE_BYTES as u64).map_err(|err| match err {
        LocalFileIoError::PathGuard(pg) => CliError::PathGuard(pg),
        LocalFileIoError::LimitExceeded => CliError::Package(LmnkPackageError::LimitExceeded),
        other => CliError::Io(format!("cannot read '{}': {other}", path.display())),
    })
}

fn sanitized_logical_name(path: &Path, fallback: &str) -> String {
    let candidate = path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| {
            !s.is_empty()
                && *s != "."
                && *s != ".."
                && !s.contains('/')
                && !s.contains('\\')
                && !s.contains(':')
                && !s.chars().any(char::is_control)
                && find_host_path_fragment(s).is_none()
        })
        .unwrap_or(fallback);
    candidate.to_string()
}

fn blueprint_rel_label(path: &Path) -> String {
    sanitized_logical_name(path, "source.lmnk")
}

fn cmd_check<W: Write>(
    input: &Path,
    detach_local: bool,
    json: bool,
    out: &mut W,
) -> Result<(), CliError> {
    let raw = read_lmnk_bounded(input)?;
    let parsed = parse_and_validate_lmnk(&raw).map_err(SpecCompileError::from)?;
    let doc = if detach_local {
        parsed.detach_local()
    } else {
        parsed
    };
    let rel = blueprint_rel_label(input);
    let bp = compile_spec_to_blueprint(
        &doc,
        &rel,
        default_runtime_bounds(),
        default_runtime_residual(),
    )?;
    let graph = TopologyGraph::from_blueprint(&bp).map_err(SpecCompileError::from)?;

    let local_count = (0..graph.len())
        .filter(|&i| {
            graph
                .node(liminika_runtime::SpaceId(i as u32))
                .is_some_and(|n| n.is_local_only)
        })
        .count();
    let portable_count = graph.len().saturating_sub(local_count);

    if json {
        let payload = format!(
            "{{\n  \"ok\": true,\n  \"command\": \"check\",\n  \"target\": \"{}\",\n  \
             \"spaces\": {},\n  \"portable\": {},\n  \"local\": {},\n  \"resources\": {},\n  \
             \"public_base_crc32\": \"0x{:08x}\",\n  \"map_crc32\": \"0x{:08x}\"\n}}",
            escape_json(&rel),
            graph.len(),
            portable_count,
            local_count,
            doc.resources.len(),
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
            portable_count,
            local_count,
            doc.resources.len(),
            graph.public_base_crc32(),
            graph.map_crc32(TelemetryScope::LocalInclusive),
        ),
    )
}

struct PackArgs<'a> {
    input: &'a Path,
    output: &'a Path,
    detach_local: bool,
    hash: HashAlgorithm,
    sign_key_path: Option<&'a Path>,
    asset_root_override: Option<&'a Path>,
    json: bool,
}

fn load_signing_key_file(path: &Path) -> Result<SigningKeyPair, IntegrityError> {
    const MAX_KEY_FILE_BYTES: u64 = 1024;
    let mut raw = Vec::new();
    #[cfg(windows)]
    let res = {
        let acl_enforcer = WindowsSystem32AclEnforcer::new();
        read_secret_seed_into(path, MAX_KEY_FILE_BYTES, &mut raw, &acl_enforcer)
    };
    #[cfg(not(windows))]
    let res = read_secret_seed_into(path, MAX_KEY_FILE_BYTES, &mut raw);
    let key = match res {
        Ok(()) => SigningKeyPair::from_seed_slice(&raw),
        Err(LocalFileIoError::PathGuard(pg)) => Err(IntegrityError::PathGuard(pg)),
        Err(LocalFileIoError::LimitExceeded) => Err(IntegrityError::InvalidKey),
        Err(LocalFileIoError::NonceFailed) => Err(IntegrityError::RngFailed),
        Err(LocalFileIoError::Acl(_) | LocalFileIoError::AlreadyExists) => {
            Err(IntegrityError::Io(std::io::ErrorKind::PermissionDenied))
        }
        Err(LocalFileIoError::Io { kind }) => Err(IntegrityError::Io(kind)),
        Err(_) => Err(IntegrityError::Io(std::io::ErrorKind::Other)),
    };
    scrub_vec_capacity(&mut raw);
    key
}

fn load_verifying_key_file(path: &Path) -> Result<VerifyingPublicKey, IntegrityError> {
    const MAX_KEY_FILE_BYTES: u64 = 1024;
    let buf = read_bounded_file(path, MAX_KEY_FILE_BYTES).map_err(|e| match e {
        LocalFileIoError::PathGuard(pg) => IntegrityError::PathGuard(pg),
        LocalFileIoError::LimitExceeded => IntegrityError::InvalidKey,
        LocalFileIoError::NonceFailed => IntegrityError::RngFailed,
        LocalFileIoError::Acl(_) | LocalFileIoError::AlreadyExists => {
            IntegrityError::Io(std::io::ErrorKind::PermissionDenied)
        }
        LocalFileIoError::Io { kind } => IntegrityError::Io(kind),
        _ => IntegrityError::Io(std::io::ErrorKind::Other),
    })?;
    validate_verifying_key_slice(&buf)
}

fn map_fs_err_for_key(err: LocalFileIoError) -> IntegrityError {
    match err {
        LocalFileIoError::PathGuard(pg) => IntegrityError::PathGuard(pg),
        LocalFileIoError::LimitExceeded => IntegrityError::InvalidKey,
        LocalFileIoError::NonceFailed => IntegrityError::RngFailed,
        LocalFileIoError::AlreadyExists => IntegrityError::Io(std::io::ErrorKind::AlreadyExists),
        LocalFileIoError::Acl(_) => IntegrityError::Io(std::io::ErrorKind::PermissionDenied),
        LocalFileIoError::Io { kind } => IntegrityError::Io(kind),
        _ => IntegrityError::Io(std::io::ErrorKind::Other),
    }
}

fn cmd_pack<W: Write>(args: &PackArgs<'_>, out: &mut W) -> Result<(), CliError> {
    let raw = read_lmnk_bounded(args.input)?;
    validate_local_output_path(args.output)?;

    let signing_key = match args.sign_key_path {
        Some(kp_path) => Some(load_signing_key_file(kp_path)?),
        None => None,
    };

    let inferred_root: Option<&Path> = match args.asset_root_override {
        Some(dir) => Some(dir),
        None => args
            .input
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .or(Some(Path::new("."))),
    };

    let key_ref: Option<&dyn SigningKeyPort> =
        signing_key.as_ref().map(|k| k as &dyn SigningKeyPort);
    let pkg_bytes = pack_lmnk_with_loader_and_port(
        &raw,
        args.detach_local,
        args.hash,
        &AuditedCryptoProvider,
        key_ref,
        |_res_name, res_path, remaining_budget| {
            let root = inferred_root.ok_or(LmnkPackageError::Io)?;
            match read_confined_bounded_file(root, res_path, remaining_budget as u64) {
                Ok(Some((_, raw_bytes))) => Ok(raw_bytes),
                Ok(None) => Err(LmnkPackageError::Io),
                Err(LocalFileIoError::PathGuard(pg)) => Err(LmnkPackageError::from(pg)),
                Err(LocalFileIoError::LimitExceeded) => Err(LmnkPackageError::LimitExceeded),
                Err(_) => Err(LmnkPackageError::Io),
            }
        },
    )?;
    write_atomic_package_file(args.output, &pkg_bytes, &OsNonceSource)
        .map_err(|e| map_local_file_io_err(args.output, e))?;

    if args.json {
        let in_name = blueprint_rel_label(args.input);
        let out_name = sanitized_logical_name(args.output, "package.lmnkp");
        let payload = format!(
            "{{\n  \"ok\": true,\n  \"command\": \"pack\",\n  \"input\": \"{}\",\n  \
             \"output\": \"{}\",\n  \"bytes\": {},\n  \"hash\": \"{}\",\n  \
             \"signed\": {},\n  \"detach_local\": {}\n}}",
            escape_json(&in_name),
            escape_json(&out_name),
            pkg_bytes.len(),
            args.hash,
            signing_key.is_some(),
            args.detach_local,
        );
        return write_line(out, &payload);
    }

    write_line(
        out,
        &format!(
            "PACKED {} -> {} bytes={} hash={} signed={} detach_local={}",
            args.input.display(),
            args.output.display(),
            pkg_bytes.len(),
            args.hash,
            signing_key.is_some(),
            args.detach_local,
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
        let raw = read_lmnk_bounded(input)?;
        let rel = blueprint_rel_label(input);
        let (graph, report) = simulate_lmnk_source_with_graph(&raw, &rel, steps)?;
        let rendered = if map {
            if json {
                format_ddmin_map_json(&rel, &graph, &report, TelemetryScope::LocalInclusive)
            } else {
                format_ddmin_map_mermaid(&graph, &report, TelemetryScope::LocalInclusive)
            }
        } else if json {
            format_simulation_report_json(&rel, &report)
        } else {
            let target_label = input.display().to_string();
            format_simulation_report_text(&target_label, &report)
        };
        write_line(out, &rendered)?;
        if !report.passed {
            let reason = report.violation.as_ref().map_or_else(
                || "bounded simulation failed".to_string(),
                |v| v.detail.clone(),
            );
            return Err(CliError::SimulationFailed(reason));
        }
        return Ok(());
    }

    let bytes = read_lmnkp_bounded(input)?;
    let policy = match pubkey_path {
        Some(pk_path) => IntegrityPolicy::RequireSignature(load_verifying_key_file(pk_path)?),
        None => IntegrityPolicy::RequireContentHash,
    };

    if simulate {
        let verified = verify_lmnkp_bytes(&bytes, &policy)?;
        let (graph, report) = simulate_verified_package(&verified, steps)?;
        if map {
            let safe_target = sanitized_logical_name(input, "package.lmnkp");
            let rendered = if json {
                format_ddmin_map_json(&safe_target, &graph, &report, TelemetryScope::PublicOnly)
            } else {
                format_ddmin_map_mermaid(&graph, &report, TelemetryScope::PublicOnly)
            };
            write_line(out, &rendered)?;
        } else if json {
            let safe_target = sanitized_logical_name(input, "package.lmnkp");
            write_line(out, &format_simulation_report_json(&safe_target, &report))?;
        } else {
            let target_label = input.display().to_string();
            let digest_hex = digest_to_hex(&verified.integrity.computed_hash);
            write_line(
                out,
                &format!(
                    "VERIFIED {} trust={} hash={} digest={} spaces={} resources={} \
                     public_base_crc32=0x{:08X}",
                    input.display(),
                    verified.integrity.trust_level,
                    verified.integrity.algorithm,
                    digest_hex,
                    report.spaces_total,
                    verified.document.resources.len(),
                    report.public_base_crc32,
                ),
            )?;
            write_line(out, &format_simulation_report_text(&target_label, &report))?;
        }
        if !report.passed {
            let reason = report.violation.as_ref().map_or_else(
                || "bounded simulation failed".to_string(),
                |v| v.detail.clone(),
            );
            return Err(CliError::SimulationFailed(reason));
        }
        return Ok(());
    }

    let verified = verify_lmnkp(bytes, &policy)?;
    let (_bp, audited) =
        verified.rebuild_audited_blueprint(default_runtime_bounds(), default_runtime_residual())?;
    let digest_hex = digest_to_hex(&verified.integrity.computed_hash);

    if json {
        let safe_target = sanitized_logical_name(input, "package.lmnkp");
        let payload = format!(
            "{{\n  \"ok\": true,\n  \"command\": \"verify\",\n  \"target\": \"{}\",\n  \
             \"trust\": \"{}\",\n  \"hash\": \"{}\",\n  \"digest\": \"{}\",\n  \
             \"spaces\": {},\n  \"resources\": {},\n  \"public_base_crc32\": \"0x{:08x}\"\n}}",
            escape_json(&safe_target),
            verified.integrity.trust_level,
            verified.integrity.algorithm,
            digest_hex,
            audited.len(),
            verified.document.resources.len(),
            audited.public_base_crc32(),
        );
        return write_line(out, &payload);
    }

    write_line(
        out,
        &format!(
            "VERIFIED {} trust={} hash={} digest={} spaces={} resources={} \
             public_base_crc32=0x{:08X}",
            input.display(),
            verified.integrity.trust_level,
            verified.integrity.algorithm,
            digest_hex,
            audited.len(),
            verified.document.resources.len(),
            audited.public_base_crc32(),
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
    let raw = read_lmnk_bounded(input)?;
    let parsed = parse_and_validate_lmnk(&raw).map_err(SpecCompileError::from)?;
    let doc = if detach_local {
        parsed.detach_local()
    } else {
        parsed
    };
    let rel = blueprint_rel_label(input);
    let bp = compile_spec_to_blueprint(
        &doc,
        &rel,
        default_runtime_bounds(),
        default_runtime_residual(),
    )?;
    let graph = TopologyGraph::from_blueprint(&bp).map_err(SpecCompileError::from)?;
    let rule_summary: RuleTablePartitionSummary = canonical_lossless_rule_table_summary();

    if json {
        let mut payload = String::with_capacity(512);
        let _ = writeln!(payload, "{{");
        let _ = writeln!(payload, "  \"ok\": true,");
        let _ = writeln!(payload, "  \"command\": \"inspect\",");
        let _ = writeln!(payload, "  \"target\": \"{}\",", escape_json(&rel));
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

fn lexical_normalize_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    let mut has_root = false;
    let mut normal_depth = 0usize;

    for comp in path.components() {
        match comp {
            Component::Prefix(prefix) => {
                normalized.push(prefix.as_os_str());
            }
            Component::RootDir => {
                normalized.push(comp.as_os_str());
                has_root = true;
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if normal_depth > 0 {
                    normalized.pop();
                    normal_depth -= 1;
                } else if !has_root {
                    normalized.push(comp.as_os_str());
                }
            }
            Component::Normal(seg) => {
                normalized.push(seg);
                normal_depth += 1;
            }
        }
    }
    normalized
}

fn resolve_path_identity(path: &Path) -> Result<PathBuf, CliError> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| CliError::Io(format!("failed to resolve current directory: {e}")))?
            .join(path)
    };

    // Stage 1: Exact canonical path when target already exists (resolving symlinks).
    if let Ok(canon) = std::fs::canonicalize(&abs) {
        return Ok(canon);
    }

    // Stage 2: Canonicalize existing parent + file name when target does not yet exist.
    if let (Some(parent), Some(file_name)) = (abs.parent(), abs.file_name())
        && !parent.as_os_str().is_empty()
        && let Ok(canon_parent) = std::fs::canonicalize(parent)
    {
        return Ok(canon_parent.join(file_name));
    }

    // Stage 3: Lexically normalize `.` / `..`, canonicalize the deepest existing ancestor, and
    // re-attach the remaining non-existent components.
    let lex = lexical_normalize_path(&abs);
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cursor = lex.as_path();
    loop {
        if let Ok(canon) = std::fs::canonicalize(cursor) {
            let mut resolved = canon;
            for seg in tail.into_iter().rev() {
                resolved.push(seg);
            }
            return Ok(resolved);
        }
        let Some(name) = cursor.file_name() else {
            return Ok(lex);
        };
        tail.push(name.to_os_string());
        let Some(parent) = cursor.parent() else {
            return Ok(lex);
        };
        if parent.as_os_str().is_empty() || parent == cursor {
            return Ok(lex);
        }
        cursor = parent;
    }
}

#[cfg(windows)]
fn normalize_identity_key(path: &Path) -> String {
    let raw = path.to_string_lossy().replace('/', "\\");
    let stripped = if let Some(unc) = raw.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{unc}")
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        raw
    };
    stripped.to_lowercase()
}

#[cfg(target_os = "macos")]
fn normalize_identity_key(path: &Path) -> String {
    path.to_string_lossy().to_lowercase()
}

#[cfg(not(any(windows, target_os = "macos")))]
fn normalize_identity_key(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn ensure_distinct_output_paths(secret_out: &Path, public_out: &Path) -> Result<(), CliError> {
    if secret_out == public_out || same_existing_file_identity(secret_out, public_out) {
        return Err(CliError::Usage(
            "`--secret` and `--public` must refer to distinct paths".to_string(),
        ));
    }
    let secret_id = normalize_identity_key(&resolve_path_identity(secret_out)?);
    let public_id = normalize_identity_key(&resolve_path_identity(public_out)?);
    if secret_id == public_id {
        return Err(CliError::Usage(
            "`--secret` and `--public` must refer to distinct paths".to_string(),
        ));
    }
    Ok(())
}

fn map_local_file_io_err(path: &Path, err: LocalFileIoError) -> CliError {
    match err {
        LocalFileIoError::PathGuard(pg) => CliError::PathGuard(pg),
        LocalFileIoError::AlreadyExists => CliError::Io(format!(
            "refusing to overwrite existing '{}' (pass `--force` to replace)",
            path.display()
        )),
        _ => CliError::Io(format!("cannot write '{}': {err}", path.display())),
    }
}

fn cmd_keygen<W: Write>(
    secret_out: &Path,
    public_out: &Path,
    force: bool,
    json: bool,
    out: &mut W,
) -> Result<(), CliError> {
    validate_local_output_path(secret_out)?;
    validate_local_output_path(public_out)?;
    ensure_distinct_output_paths(secret_out, public_out)?;
    ensure_local_output_creatable(secret_out, force)
        .map_err(|e| map_local_file_io_err(secret_out, e))?;
    ensure_local_output_creatable(public_out, force)
        .map_err(|e| map_local_file_io_err(public_out, e))?;

    let kp = SigningKeyPair::generate()?;
    let nonce_src = OsNonceSource::new();
    #[cfg(windows)]
    let acl_enforcer = WindowsSystem32AclEnforcer::new();
    kp.save_via(|seed| {
        #[cfg(windows)]
        {
            write_atomic_secret_seed_checked(secret_out, seed, force, &nonce_src, &acl_enforcer)
                .map_err(map_fs_err_for_key)
        }
        #[cfg(not(windows))]
        {
            write_atomic_secret_seed_checked(secret_out, seed, force, &nonce_src)
                .map_err(map_fs_err_for_key)
        }
    })?;
    let pk = kp.verifying_key();
    write_atomic_key_public_checked(public_out, pk.as_bytes(), force, &nonce_src)
        .map_err(map_fs_err_for_key)?;
    let pub_hex = digest_to_hex(pk.as_bytes());
    if json {
        let sec_name = sanitized_logical_name(secret_out, "secret.key");
        let pub_name = sanitized_logical_name(public_out, "public.pub");
        let payload = format!(
            "{{\n  \"ok\": true,\n  \"command\": \"keygen\",\n  \"secret_name\": \"{}\",\n  \
             \"public_name\": \"{}\",\n  \"pubkey_hex\": \"{}\",\n  \"overwritten\": {}\n}}",
            escape_json(&sec_name),
            escape_json(&pub_name),
            pub_hex,
            force,
        );
        return write_line(out, &payload);
    }
    write_line(
        out,
        &format!(
            "KEYGEN secret={} public={} pubkey_hex={}",
            secret_out.display(),
            public_out.display(),
            pub_hex,
        ),
    )
}

fn cmd_init<W: Write>(output: &Path, force: bool, json: bool, out: &mut W) -> Result<(), CliError> {
    validate_local_output_path(output)?;
    let has_lmnk_ext = output
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(EXT_BLUEPRINT));
    if !has_lmnk_ext {
        return Err(CliError::Usage(format!(
            "`init` output path must use `.{EXT_BLUEPRINT}` extension"
        )));
    }
    let label = blueprint_rel_label(output);
    let stem = output
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(DEFAULT_STARTER_ROOT_NAME);
    let content = render_starter_blueprint(&label, stem);
    let parsed = parse_and_validate_lmnk(&content).map_err(SpecCompileError::from)?;

    write_atomic_local_file(output, content.as_bytes(), force, &OsNonceSource)
        .map_err(|e| map_local_file_io_err(output, e))?;

    if json {
        let payload = format!(
            "{{\n  \"ok\": true,\n  \"command\": \"init\",\n  \"target\": \"{}\",\n  \
             \"bytes\": {},\n  \"spaces\": {},\n  \"overwritten\": {}\n}}",
            escape_json(&label),
            content.len(),
            parsed.spaces.len(),
            force,
        );
        return write_line(out, &payload);
    }

    write_line(
        out,
        &format!(
            "INITIALIZED {} bytes={} spaces={}",
            output.display(),
            content.len(),
            parsed.spaces.len(),
        ),
    )
}

fn cmd_hash<W: Write>(input: &Path, out: &mut W) -> Result<(), CliError> {
    let bytes =
        read_bounded_file(input, LMNKP_MAX_PACKAGE_BYTES as u64).map_err(|err| match err {
            LocalFileIoError::PathGuard(pg) => CliError::PathGuard(pg),
            LocalFileIoError::LimitExceeded => CliError::Io(format!(
                "'{}' exceeds maximum hash file ceiling ({LMNKP_MAX_PACKAGE_BYTES} B)",
                input.display()
            )),
            other => CliError::Io(format!("cannot read '{}': {other}", input.display())),
        })?;
    let digest = AuditedCryptoProvider.digest(HashAlgorithm::Blake3, &bytes);
    let hex = digest_to_hex(&digest);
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
                hash: HashAlgorithm::Blake3,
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
                hash: HashAlgorithm::Blake3,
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
            }
        );
        assert!(parse_cli_args(["hash"]).is_err());
        assert!(parse_cli_args(["hash", "a.bin", "b.bin"]).is_err());
        assert!(parse_cli_args(["hash", "--unknown", "a.bin"]).is_err());

        assert!(parse_cli_args(["pack", "a.lmnk", "--out", "b.lmnkp", "--hash", "md5"]).is_err());
        assert!(
            parse_cli_args(["keygen", "--secret", "same.key", "--public", "same.key"]).is_err()
        );
        assert!(parse_cli_args(["unknown-cmd"]).is_err());
    }

    #[test]
    fn cli_error_boundary_matrix_fires_all_six_cli_error_variants() {
        use std::fs;

        let mut out = Vec::new();
        assert!(matches!(
            parse_cli_args(["unknown-subcmd"]),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            execute_command(
                &CliCommand::Check {
                    input: PathBuf::from(""),
                    detach_local: false,
                    json: false,
                },
                &mut out,
            ),
            Err(CliError::PathGuard(_))
        ));

        let tmp =
            std::env::temp_dir().join(format!("liminika_cli_err_matrix_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let _ = fs::create_dir_all(&tmp);

        let missing_lmnk = tmp.join("missing_file.lmnk");
        assert!(matches!(
            execute_command(
                &CliCommand::Check {
                    input: missing_lmnk,
                    detach_local: false,
                    json: false,
                },
                &mut out,
            ),
            Err(CliError::Io(_))
        ));

        let bad_lmnk = tmp.join("bad_syntax.lmnk");
        fs::write(&bad_lmnk, "lmnk 1.0\nspace broken {").expect("write bad lmnk");
        assert!(matches!(
            execute_command(
                &CliCommand::Check {
                    input: bad_lmnk,
                    detach_local: false,
                    json: false,
                },
                &mut out,
            ),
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
                hash: HashAlgorithm::Blake3,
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

        // `read_lmnk_bounded` / `read_lmnkp_bounded` must route through `platform/fs`
        // `read_bounded_file` and reject non-regular directory targets fail-closed.
        assert!(matches!(
            read_lmnk_bounded(&tmp),
            Err(CliError::Io(_)) | Err(CliError::PathGuard(_))
        ));
        assert!(matches!(
            read_lmnkp_bounded(&tmp),
            Err(CliError::Io(_)) | Err(CliError::PathGuard(_))
        ));

        let _ = fs::remove_dir_all(&tmp);
    }
}
