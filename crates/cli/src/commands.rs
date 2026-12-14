// name: crates/cli/src/commands.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-external-dependency CLI argument parser and thin subcommand dispatcher over
//! `liminika-spec`, `liminika-host`, and `liminika-store`.
//!
//! Supported subcommands:
//! - `check <file.lmnk> [--detach-local]`
//! - `pack <file.lmnk> --out <out.lmnkp> [--detach-local] [--hash blake3|sha256]`
//!   `[--sign-key <key>] [--asset-root <dir>]`
//! - `verify <file.lmnkp> [--pubkey <pub>]`
//! - `inspect <file.lmnk> [--mermaid] [--detach-local]`
//! - `keygen --secret <secret.key> --public <public.pub>`

use std::fmt;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

use liminika_host::{EXT_BLUEPRINT, EXT_PACKAGE, PathGuardError, TopologyAtlas};
use liminika_spec::{LMNK_SPEC_MAX_INPUT_BYTES, parse_and_validate_lmnk};
use liminika_store::{
    HashAlgorithm, IntegrityError, IntegrityPolicy, LMNKP_MAX_PACKAGE_BYTES, LmnkPackageError,
    SigningKeyPair, SpecCompileError, VerifyingPublicKey, compile_spec_to_blueprint,
    default_host_bounds, default_host_residual, digest_to_hex, pack_lmnk_to_lmnkp,
    validate_local_output_path, verify_lmnkp, write_lmnkp_file_atomic,
};

/// Upper byte bound enforced when reading a `.lmnk` source file from disk (`1 MiB`).
const MAX_LMNK_READ_BYTES: u64 = LMNK_SPEC_MAX_INPUT_BYTES as u64;

/// Parsed top-level CLI command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliCommand {
    /// Print CLI usage text.
    Help,
    /// Print CLI version banner.
    Version,
    /// Parse, validate, compile, and statically audit a `.lmnk` blueprint through `TopologyAtlas`.
    Check {
        /// Path to the `.lmnk` blueprint file.
        input: PathBuf,
        /// Strip `local_only` subtrees and `.lmnkl` bindings before auditing.
        detach_local: bool,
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
        /// Cryptographic content digest algorithm (`blake3` default or `sha256` compat).
        hash: HashAlgorithm,
        /// Optional path to a raw 32-byte Ed25519 signing seed file.
        sign_key: Option<PathBuf>,
        /// Optional directory root for resolving relative `resource` paths (defaults to input dir).
        asset_root: Option<PathBuf>,
    },
    /// Verify a `.lmnkp` package fail-closed (64B Store-ZIP framing, three-stage validation,
    /// SHA-256/BLAKE3 digest, optional strict Ed25519 signature, immutable resources, and Atlas).
    Verify {
        /// Path to the `.lmnkp` package file.
        input: PathBuf,
        /// Optional path to a raw 32-byte Ed25519 verifying public key file.
        pubkey: Option<PathBuf>,
    },
    /// Inspect a `.lmnk` blueprint and emit either a write-only Mermaid graph (`--mermaid`) or a
    /// space summary.
    Inspect {
        /// Path to the `.lmnk` blueprint file.
        input: PathBuf,
        /// Emit raw Mermaid `flowchart TD` from `TopologyAtlas::render_mermaid`.
        mermaid: bool,
        /// Strip `local_only` subtrees before rendering.
        detach_local: bool,
    },
    /// Generate a fresh CSPRNG Ed25519 signing seed and verifying public key pair.
    Keygen {
        /// Output path for the raw 32-byte secret signing seed.
        secret_out: PathBuf,
        /// Output path for the raw 32-byte verifying public key.
        public_out: PathBuf,
    },
}

/// Structured fail-closed error returned by `liminika-cli`.
#[derive(Debug)]
pub enum CliError {
    /// Invalid or missing command-line flags or arguments.
    Usage(String),
    /// Path guard rejection on an input or output filesystem path.
    PathGuard(PathGuardError),
    /// `.lmnk` specification parsing, compilation, or `TopologyAtlas` static audit failure.
    Compile(SpecCompileError),
    /// `.lmnkp` packing or verification failure.
    Package(LmnkPackageError),
    /// Cryptographic key or integrity error.
    Integrity(IntegrityError),
    /// Bounded filesystem or output-stream I/O error.
    Io(String),
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(msg) => write!(f, "usage: {msg}"),
            Self::PathGuard(e) => write!(f, "path guard rejected path: {e}"),
            Self::Compile(e) => write!(f, "{e}"),
            Self::Package(e) => write!(f, "{e}"),
            Self::Integrity(e) => write!(f, "{e}"),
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
        other => Err(CliError::Usage(format!(
            "unknown subcommand '{other}' (run `liminika --help`)"
        ))),
    }
}

fn parse_check_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut input: Option<PathBuf> = None;
    let mut detach_local = false;
    for arg in it.by_ref() {
        match arg.as_str() {
            "--detach-local" => detach_local = true,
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
            "liminika check <file.lmnk> [--detach-local]".to_string(),
        ));
    };
    Ok(CliCommand::Check {
        input,
        detach_local,
    })
}

fn parse_pack_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut detach_local = false;
    let mut hash = HashAlgorithm::default();
    let mut sign_key: Option<PathBuf> = None;
    let mut asset_root: Option<PathBuf> = None;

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
                    CliError::Usage("missing value for `--hash blake3|sha256`".to_string())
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
             [--hash blake3|sha256] [--sign-key <key>] [--asset-root <dir>]"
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
    })
}

fn parse_verify_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut input: Option<PathBuf> = None;
    let mut pubkey: Option<PathBuf> = None;

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--pubkey" => {
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--pubkey <pub>`".to_string())
                })?;
                pubkey = Some(PathBuf::from(val));
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `verify`")));
            }
            path => {
                if input.is_some() {
                    return Err(CliError::Usage(
                        "`verify` accepts exactly one <file.lmnkp> argument".to_string(),
                    ));
                }
                input = Some(PathBuf::from(path));
            }
        }
    }

    let Some(input) = input else {
        return Err(CliError::Usage(
            "liminika verify <file.lmnkp> [--pubkey <pub>]".to_string(),
        ));
    };
    Ok(CliCommand::Verify { input, pubkey })
}

fn parse_inspect_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut input: Option<PathBuf> = None;
    let mut mermaid = false;
    let mut detach_local = false;

    for arg in it.by_ref() {
        match arg.as_str() {
            "--mermaid" => mermaid = true,
            "--detach-local" => detach_local = true,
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
            "liminika inspect <file.lmnk> [--mermaid] [--detach-local]".to_string(),
        ));
    };
    Ok(CliCommand::Inspect {
        input,
        mermaid,
        detach_local,
    })
}

fn parse_keygen_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut secret_out: Option<PathBuf> = None;
    let mut public_out: Option<PathBuf> = None;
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
            "liminika keygen --secret <secret.key> --public <public.pub>".to_string(),
        ));
    }

    let (Some(secret_out), Some(public_out)) = (secret_out, public_out) else {
        return Err(CliError::Usage(
            "liminika keygen --secret <secret.key> --public <public.pub>".to_string(),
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
    })
}

fn parse_hash_algorithm(raw: &str) -> Result<HashAlgorithm, CliError> {
    match raw.to_ascii_lowercase().as_str() {
        "sha256" => Ok(HashAlgorithm::Sha256),
        "blake3" => Ok(HashAlgorithm::Blake3),
        other => Err(CliError::Usage(format!(
            "unsupported hash algorithm '{other}' (expected `sha256` or `blake3`)"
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
/// Returns [`CliError`] on path guard violations, `.lmnk` spec or Atlas validation failures,
/// package validation-gate rejections, cryptographic verification errors, or I/O failures.
pub fn execute_command<W: Write>(cmd: &CliCommand, out: &mut W) -> Result<(), CliError> {
    match cmd {
        CliCommand::Help => write_usage(out),
        CliCommand::Version => write_line(out, &format!("liminika {}", env!("CARGO_PKG_VERSION"))),
        CliCommand::Check {
            input,
            detach_local,
        } => cmd_check(input, *detach_local, out),
        CliCommand::Pack {
            input,
            output,
            detach_local,
            hash,
            sign_key,
            asset_root,
        } => cmd_pack(
            input,
            output,
            *detach_local,
            *hash,
            sign_key.as_deref(),
            asset_root.as_deref(),
            out,
        ),
        CliCommand::Verify { input, pubkey } => cmd_verify(input, pubkey.as_deref(), out),
        CliCommand::Inspect {
            input,
            mermaid,
            detach_local,
        } => cmd_inspect(input, *mermaid, *detach_local, out),
        CliCommand::Keygen {
            secret_out,
            public_out,
        } => cmd_keygen(secret_out, public_out, out),
    }
}

fn write_usage<W: Write>(out: &mut W) -> Result<(), CliError> {
    write_line(
        out,
        &format!(
            "LiminiKa CLI v{}\n\
             \n\
             Usage:\n\
               liminika check <file.{EXT_BLUEPRINT}> [--detach-local]\n\
               liminika pack <file.{EXT_BLUEPRINT}> --out <out.{EXT_PACKAGE}> [--detach-local] [--hash blake3|sha256] \
             [--sign-key <key>] [--asset-root <dir>]\n\
               liminika verify <file.{EXT_PACKAGE}> [--pubkey <pub>]\n\
               liminika inspect <file.{EXT_BLUEPRINT}> [--mermaid] [--detach-local]\n\
               liminika keygen --secret <secret.key> --public <public.pub>\n\
               liminika --version | --help",
            env!("CARGO_PKG_VERSION")
        ),
    )
}

fn write_line<W: Write>(out: &mut W, text: &str) -> Result<(), CliError> {
    writeln!(out, "{text}").map_err(|e| CliError::Io(e.to_string()))
}

fn read_lmnk_bounded(path: &Path) -> Result<String, CliError> {
    validate_local_output_path(path)?;
    let file = File::open(path)
        .map_err(|e| CliError::Io(format!("cannot open '{}': {e}", path.display())))?;
    let mut buf = Vec::new();
    file.take(MAX_LMNK_READ_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| CliError::Io(format!("cannot read '{}': {e}", path.display())))?;
    if (buf.len() as u64) > MAX_LMNK_READ_BYTES {
        return Err(CliError::Io(format!(
            "'{}' exceeds maximum source ceiling ({MAX_LMNK_READ_BYTES} B)",
            path.display()
        )));
    }
    String::from_utf8(buf)
        .map_err(|_| CliError::Io(format!("'{}' is not valid UTF-8", path.display())))
}

fn read_lmnkp_bounded(path: &Path) -> Result<Vec<u8>, CliError> {
    validate_local_output_path(path)?;
    let file = File::open(path)
        .map_err(|e| CliError::Io(format!("cannot open '{}': {e}", path.display())))?;
    let mut buf = Vec::new();
    file.take((LMNKP_MAX_PACKAGE_BYTES as u64) + 1)
        .read_to_end(&mut buf)
        .map_err(|e| CliError::Io(format!("cannot read '{}': {e}", path.display())))?;
    if buf.len() > LMNKP_MAX_PACKAGE_BYTES {
        return Err(CliError::Package(LmnkPackageError::LimitExceeded(format!(
            "'{}' exceeds maximum package ceiling ({LMNKP_MAX_PACKAGE_BYTES} B)",
            path.display()
        ))));
    }
    Ok(buf)
}

fn blueprint_rel_label(path: &Path) -> String {
    path.file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("source.lmnk")
        .to_string()
}

fn cmd_check<W: Write>(input: &Path, detach_local: bool, out: &mut W) -> Result<(), CliError> {
    let raw = read_lmnk_bounded(input)?;
    let parsed = parse_and_validate_lmnk(&raw).map_err(SpecCompileError::from)?;
    let doc = if detach_local {
        parsed.detach_local()
    } else {
        parsed
    };
    let rel = blueprint_rel_label(input);
    let bp = compile_spec_to_blueprint(&doc, &rel, default_host_bounds(), default_host_residual())?;
    let atlas = TopologyAtlas::from_blueprint(&bp).map_err(SpecCompileError::from)?;

    let local_count = (0..atlas.len())
        .filter(|&i| {
            atlas
                .node(liminika_host::SpaceId(i as u32))
                .is_some_and(|n| n.is_local_only)
        })
        .count();
    let portable_count = atlas.len().saturating_sub(local_count);

    write_line(
        out,
        &format!(
            "OK {} spaces={} portable={} local={} resources={} \
             public_base_crc32=0x{:08X} active_map_crc32=0x{:08X}",
            input.display(),
            atlas.len(),
            portable_count,
            local_count,
            doc.resources.len(),
            atlas.public_base_crc32(),
            atlas.active_map_crc32(),
        ),
    )
}

fn cmd_pack<W: Write>(
    input: &Path,
    output: &Path,
    detach_local: bool,
    hash: HashAlgorithm,
    sign_key_path: Option<&Path>,
    asset_root_override: Option<&Path>,
    out: &mut W,
) -> Result<(), CliError> {
    let raw = read_lmnk_bounded(input)?;
    validate_local_output_path(output)?;

    let signing_key = match sign_key_path {
        Some(kp_path) => Some(SigningKeyPair::load_raw_file(kp_path)?),
        None => None,
    };

    let inferred_root: Option<&Path> = match asset_root_override {
        Some(dir) => Some(dir),
        None => input
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .or(Some(Path::new("."))),
    };

    let pkg_bytes = pack_lmnk_to_lmnkp(
        &raw,
        inferred_root,
        detach_local,
        hash,
        signing_key.as_ref(),
    )?;
    write_lmnkp_file_atomic(output, &pkg_bytes)?;

    write_line(
        out,
        &format!(
            "PACKED {} -> {} bytes={} hash={} signed={} detach_local={}",
            input.display(),
            output.display(),
            pkg_bytes.len(),
            hash,
            signing_key.is_some(),
            detach_local,
        ),
    )
}

fn cmd_verify<W: Write>(
    input: &Path,
    pubkey_path: Option<&Path>,
    out: &mut W,
) -> Result<(), CliError> {
    let bytes = read_lmnkp_bounded(input)?;
    let policy = match pubkey_path {
        Some(pk_path) => {
            IntegrityPolicy::RequireSignature(VerifyingPublicKey::load_raw_file(pk_path)?)
        }
        None => IntegrityPolicy::RequireContentHash,
    };

    let verified = verify_lmnkp(bytes, &policy)?;
    let (_bp, atlas) = verified.rebuild_atlas(default_host_bounds(), default_host_residual())?;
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
            atlas.len(),
            verified.document.resources.len(),
            atlas.public_base_crc32(),
        ),
    )
}

fn cmd_inspect<W: Write>(
    input: &Path,
    mermaid: bool,
    detach_local: bool,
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
    let bp = compile_spec_to_blueprint(&doc, &rel, default_host_bounds(), default_host_residual())?;
    let atlas = TopologyAtlas::from_blueprint(&bp).map_err(SpecCompileError::from)?;

    if mermaid {
        let diagram = atlas.render_mermaid(None);
        out.write_all(diagram.as_bytes())
            .map_err(|e| CliError::Io(e.to_string()))?;
        return Ok(());
    }

    write_line(
        out,
        &format!(
            "INSPECT {} spaces={} public_base_crc32=0x{:08X} active_map_crc32=0x{:08X}",
            input.display(),
            atlas.len(),
            atlas.public_base_crc32(),
            atlas.active_map_crc32(),
        ),
    )?;
    for idx in 0..atlas.len() {
        let id = liminika_host::SpaceId(idx as u32);
        if let Some(node) = atlas.node(id) {
            let name = atlas.name(id).unwrap_or("space");
            let scope = if node.is_local_only {
                "LocalOnly"
            } else {
                "Portable"
            };
            let parent_str = match node.parent {
                Some(p) => format!("S{}@p{}", p.0, node.parent_port),
                None => "root".to_string(),
            };
            write_line(
                out,
                &format!(
                    "  S{} {} [{}] parent={} tags=0x{:02X} topology_crc32=0x{:08X}",
                    id.0,
                    name,
                    scope,
                    parent_str,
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

#[cfg(unix)]
fn same_existing_file_identity(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt as _;

    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(ma), Ok(mb)) => ma.dev() == mb.dev() && ma.ino() == mb.ino(),
        _ => false,
    }
}

#[cfg(not(unix))]
fn same_existing_file_identity(_a: &Path, _b: &Path) -> bool {
    false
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

fn cmd_keygen<W: Write>(secret_out: &Path, public_out: &Path, out: &mut W) -> Result<(), CliError> {
    validate_local_output_path(secret_out)?;
    validate_local_output_path(public_out)?;
    ensure_distinct_output_paths(secret_out, public_out)?;
    let kp = SigningKeyPair::generate()?;
    kp.save_raw_file(secret_out)?;
    let pk = kp.verifying_key();
    pk.save_raw_file(public_out)?;
    let pub_hex = digest_to_hex(pk.as_bytes());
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
                "sha256",
                "--sign-key",
                "k.key",
            ])
            .unwrap(),
            CliCommand::Pack {
                input: PathBuf::from("a.lmnk"),
                output: PathBuf::from("a.lmnkp"),
                detach_local: true,
                hash: HashAlgorithm::Sha256,
                sign_key: Some(PathBuf::from("k.key")),
                asset_root: None,
            }
        );
        assert_eq!(
            parse_cli_args(["verify", "a.lmnkp", "--pubkey", "k.pub"]).unwrap(),
            CliCommand::Verify {
                input: PathBuf::from("a.lmnkp"),
                pubkey: Some(PathBuf::from("k.pub")),
            }
        );
        assert_eq!(
            parse_cli_args(["inspect", "a.lmnk", "--mermaid"]).unwrap(),
            CliCommand::Inspect {
                input: PathBuf::from("a.lmnk"),
                mermaid: true,
                detach_local: false,
            }
        );
        assert_eq!(
            parse_cli_args(["keygen", "--secret", "s.key", "--public", "p.pub"]).unwrap(),
            CliCommand::Keygen {
                secret_out: PathBuf::from("s.key"),
                public_out: PathBuf::from("p.pub"),
            }
        );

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
                },
                &mut out,
            ),
            Err(CliError::PathGuard(_))
        ));

        let tmp =
            std::env::temp_dir().join(format!("liminika_cli_err_matrix_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);

        let missing_lmnk = tmp.join("missing_file.lmnk");
        assert!(matches!(
            execute_command(
                &CliCommand::Check {
                    input: missing_lmnk,
                    detach_local: false,
                },
                &mut out,
            ),
            Err(CliError::Io(_))
        ));

        let bad_lmnk = tmp.join("bad_syntax.lmnk");
        fs::write(&bad_lmnk, "space broken {").expect("write bad lmnk");
        assert!(matches!(
            execute_command(
                &CliCommand::Check {
                    input: bad_lmnk,
                    detach_local: false,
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
                },
                &mut out,
            ),
            Err(CliError::Package(_))
        ));

        let bad_pub = tmp.join("bad.pub");
        fs::write(&bad_pub, b"short_key").expect("write bad pubkey");
        let valid_lmnk = tmp.join("ok.lmnk");
        let valid_pkg = tmp.join("ok.lmnkp");
        fs::write(&valid_lmnk, "space root { role = anchor }\n").expect("write ok lmnk");
        execute_command(
            &CliCommand::Pack {
                input: valid_lmnk,
                output: valid_pkg.clone(),
                detach_local: false,
                hash: HashAlgorithm::Blake3,
                sign_key: None,
                asset_root: None,
            },
            &mut out,
        )
        .expect("pack valid pkg");
        assert!(matches!(
            execute_command(
                &CliCommand::Verify {
                    input: valid_pkg,
                    pubkey: Some(bad_pub),
                },
                &mut out,
            ),
            Err(CliError::Integrity(_))
        ));

        let _ = fs::remove_dir_all(&tmp);
    }
}
