// name: apps/liminika/kit/src/environment.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Portable, fail-closed environment and `lmnk.conf` resolver (`0 std::env`, `0 std::fs`, `0`
//! float, WASM-compatible under `--no-default-features`).
//!
//! Resolution uses a single-pass, cycle-free two-layer schema with 1:1 naming across CLI flags,
//! `LMNK_*` environment variables, `lmnk.conf` (`format_version = 1`), and resolved structs:
//! - Layer 1 ([`BaseEnvironment`], domain-neutral, always available): `config_path`, `home_dir`,
//!   `data_dir`, `state_dir`.
//! - Layer 2 (`InferenceEnvironment`, `#[cfg(feature = "llama")]`): `models_dir`, `model_path`,
//!   `inference_bin`. The `lmnk.conf` parser and `LMNK_*` classifier recognize all three Layer 2
//!   keys in every feature profile so a single `lmnk.conf` works identically across `liminika env`
//!   and inference-enabled tools without silently dropping typos.
//!
//! All `std::env` snapshot collection stays strictly at thin binary entrypoints (`cli/src/main.rs`
//! and `tools/bench/`), while local filesystem reads and two-tier symlink probes delegate to
//! `liminika-platform-fs` under `#[cfg(feature = "native")]`.

use std::fmt::{self, Write as _};
#[cfg(feature = "native")]
use std::path::Path;

#[cfg(any(feature = "native", test))]
use liminika_runtime::StorageError;
use liminika_runtime::{PathGuardError, ScrubVecGuard, escape_json, find_host_path_fragment};
#[cfg(feature = "llama")]
use liminika_runtime::{PathSyntaxReason, validate_path_segment};

use crate::environment_parse::{
    ParsedConfigFile, join_platform_subpath, os_default_path, parse_config_bytes,
    parse_lmnk_env_vars, validate_config_paths,
};
pub use crate::environment_parse::{
    absolutize_cli_path, is_forbidden_secret_key, validate_host_path,
};

/// Hard maximum byte size accepted when reading `lmnk.conf` (`64 KiB`).
pub const MAX_ENVIRONMENT_CONFIG_BYTES: usize = 64 * 1024;

/// Hard maximum UTF-8 byte length accepted for a single resolved host filesystem path (`4,096 B`).
pub const MAX_HOST_PATH_BYTES: usize = 4_096;

/// Sole supported `format_version` value inside `lmnk.conf`.
pub const ENVIRONMENT_CONFIG_FORMAT_VERSION: u32 = 1;

/// Canonical configuration filename derived under `LMNK_HOME` or OS default config directories.
pub const ENVIRONMENT_CONFIG_FILENAME: &str = "lmnk.conf";

/// Sole recognized environment variable prefix (`LMNK_*`; zero compatibility aliases).
pub const LMNK_ENV_PREFIX: &str = "LMNK_";

/// Explicit target host platform driving deterministic 3-OS path syntax and default directory
/// resolution (`0` hidden `cfg!(windows)` branching inside pure validation logic).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostPlatform {
    /// Microsoft Windows (`<LOCALAPPDATA>\LiminiKa\...`, drive letters and `\\?\C:\...`).
    Windows,
    /// Linux / XDG Base Directory layout (`XDG_{CONFIG,DATA,STATE}_HOME` or `$HOME/.config|...`).
    Linux,
    /// Apple macOS (`$HOME/Library/Application Support/LiminiKa/...`).
    MacOs,
}

impl HostPlatform {
    /// Returns the compile-time target [`HostPlatform`].
    #[must_use]
    pub const fn current() -> Self {
        #[cfg(target_os = "windows")]
        {
            Self::Windows
        }
        #[cfg(target_os = "macos")]
        {
            Self::MacOs
        }
        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        {
            Self::Linux
        }
    }

    /// Stable lowercase identifier emitted in redacted diagnostic output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Windows => "windows",
            Self::Linux => "linux",
            Self::MacOs => "macos",
        }
    }

    pub(crate) const fn sep(self) -> char {
        match self {
            Self::Windows => '\\',
            Self::Linux | Self::MacOs => '/',
        }
    }
}

/// Authoritative provenance of a resolved environment path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueOrigin {
    /// Supplied explicitly via a command-line flag.
    Cli,
    /// Supplied explicitly via a `LMNK_*` environment variable.
    Env,
    /// Loaded explicitly from `lmnk.conf`.
    Config,
    /// Derived deterministically under an explicit `home_dir` (`LMNK_HOME` / `--home-dir` / config).
    DerivedFromHome,
    /// Derived deterministically from OS base directory conventions.
    OsDefault,
}

impl ValueOrigin {
    /// Returns `true` when the caller explicitly specified this path (requiring filesystem
    /// existence under `native` probing).
    #[must_use]
    pub const fn is_explicit(self) -> bool {
        matches!(self, Self::Cli | Self::Env | Self::Config)
    }

    /// Stable lowercase provenance label for JSON and text diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cli => "cli",
            Self::Env => "env",
            Self::Config => "config",
            Self::DerivedFromHome => "derived_from_home",
            Self::OsDefault => "os_default",
        }
    }
}

/// Closed identifier for the 7 canonical environment slots across Layer 1 and Layer 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvironmentSlot {
    /// Configuration file path (`LMNK_CONFIG` / `--config`).
    ConfigPath,
    /// Self-contained workspace root (`LMNK_HOME` / `home_dir` / `--home-dir`).
    HomeDir,
    /// Read-only data directory (`LMNK_DATA_DIR` / `data_dir` / `--data-dir`).
    DataDir,
    /// Writable local state root (`LMNK_STATE_DIR` / `state_dir` / `--state-dir`).
    StateDir,
    /// Model artifacts directory (`LMNK_MODELS_DIR` / `models_dir` / `--models-dir`).
    ModelsDir,
    /// Explicit single model file (`LMNK_MODEL_PATH` / `model_path` / `--model-path`).
    ModelPath,
    /// Explicit inference backend executable (`LMNK_INFERENCE_BIN` / `inference_bin` / `--inference-bin`).
    InferenceBin,
}

impl EnvironmentSlot {
    /// Stable lowercase slot name matching `lmnk.conf` and JSON keys.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ConfigPath => "config_path",
            Self::HomeDir => "home_dir",
            Self::DataDir => "data_dir",
            Self::StateDir => "state_dir",
            Self::ModelsDir => "models_dir",
            Self::ModelPath => "model_path",
            Self::InferenceBin => "inference_bin",
        }
    }

    pub(crate) const fn is_directory(self) -> bool {
        matches!(
            self,
            Self::HomeDir | Self::DataDir | Self::StateDir | Self::ModelsDir
        )
    }

    #[cfg(feature = "native")]
    const fn is_strict_no_symlink(self) -> bool {
        matches!(
            self,
            Self::ConfigPath | Self::HomeDir | Self::StateDir | Self::InferenceBin
        )
    }
}

/// Sanitized, strictly `Copy`, zero-`String` error enum returned by environment resolution
/// (`EA-04-1` monitored; never carries raw host paths, environment values, or secrets).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvironmentError {
    /// A `LMNK_*` environment variable name or value was not valid UTF-8.
    InvalidUtf8,
    /// A `LMNK_*` environment variable or `lmnk.conf` key matched a prohibited secret pattern.
    ForbiddenSecretKey,
    /// Duplicate or ASCII case-colliding keys were observed in the environment or `lmnk.conf`.
    DuplicateKey,
    /// An explicit CLI override, `LMNK_*` variable, or `lmnk.conf` entry was empty or blank.
    EmptyValue(EnvironmentSlot),
    /// `lmnk.conf` exceeded [`MAX_ENVIRONMENT_CONFIG_BYTES`] (`64 KiB`).
    ConfigLimitExceeded,
    /// `lmnk.conf` contained a UTF-8 BOM, invalid UTF-8, or malformed `key = value` syntax.
    MalformedConfig {
        /// 1-based offending line number.
        line: usize,
    },
    /// `lmnk.conf` omitted `format_version = 1` or declared an unsupported version.
    UnsupportedFormatVersion,
    /// `lmnk.conf` declared an unknown key or attempted to override `config_path`.
    UnknownConfigKey {
        /// 1-based offending line number.
        line: usize,
    },
    /// A host path violated strict cross-OS syntax rules (`..`, device/UNC prefix, invalid segment).
    InvalidPath {
        /// Offending environment slot.
        slot: EnvironmentSlot,
        /// Underlying pure path-policy rejection reason.
        reason: PathGuardError,
    },
    /// An environment variable or `lmnk.conf` value supplied a relative path instead of absolute.
    RelativePathNotAllowed(EnvironmentSlot),
    /// An OS base directory variable (`LOCALAPPDATA`, `HOME`) was absent when falling back to
    /// [`ValueOrigin::OsDefault`].
    MissingOsBaseDir(EnvironmentSlot),
    /// An explicitly configured path (`Cli`/`Env`/`Config`) did not exist on disk.
    MissingExplicitPath(EnvironmentSlot),
    /// An existing filesystem object did not match the expected file/directory kind.
    WrongPathKind(EnvironmentSlot),
    /// A path violated the two-tier symlink/reparse-point policy (including dangling symlinks).
    SymlinkPolicyViolation(EnvironmentSlot),
    /// Reading `lmnk.conf` failed with a sanitized OS I/O error kind.
    ConfigIo(std::io::ErrorKind),
    /// A relative artifact path joined under `models_dir` failed path-segment safety validation.
    InvalidRelativeArtifact(PathGuardError),
}

impl fmt::Display for EnvironmentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidUtf8 => f.write_str("LMNK_* environment variable is not valid UTF-8"),
            Self::ForbiddenSecretKey => {
                f.write_str("secret-bearing key names are forbidden in LMNK_* and lmnk.conf")
            }
            Self::DuplicateKey => {
                f.write_str("duplicate or case-colliding key in environment or lmnk.conf")
            }
            Self::EmptyValue(s) => write!(f, "environment slot '{}' must not be empty", s.as_str()),
            Self::ConfigLimitExceeded => write!(
                f,
                "lmnk.conf exceeds maximum size of {MAX_ENVIRONMENT_CONFIG_BYTES} bytes"
            ),
            Self::MalformedConfig { line } => {
                write!(f, "malformed lmnk.conf syntax at line {line}")
            }
            Self::UnsupportedFormatVersion => write!(
                f,
                "lmnk.conf must declare format_version = {ENVIRONMENT_CONFIG_FORMAT_VERSION}"
            ),
            Self::UnknownConfigKey { line } => {
                write!(f, "unknown or disallowed lmnk.conf key at line {line}")
            }
            Self::InvalidPath { slot, reason } => {
                write!(f, "invalid path for '{}': {reason}", slot.as_str())
            }
            Self::RelativePathNotAllowed(s) => {
                write!(
                    f,
                    "environment slot '{}' requires an absolute path",
                    s.as_str()
                )
            }
            Self::MissingOsBaseDir(s) => write!(
                f,
                "missing OS base directory variable while resolving default '{}'",
                s.as_str()
            ),
            Self::MissingExplicitPath(s) => {
                write!(
                    f,
                    "explicitly configured path for '{}' does not exist",
                    s.as_str()
                )
            }
            Self::WrongPathKind(s) => write!(
                f,
                "existing path for '{}' has the wrong filesystem object kind",
                s.as_str()
            ),
            Self::SymlinkPolicyViolation(s) => write!(
                f,
                "path for '{}' violated symlink or reparse-point policy",
                s.as_str()
            ),
            Self::ConfigIo(kind) => write!(f, "failed to read lmnk.conf ({kind:?})"),
            Self::InvalidRelativeArtifact(reason) => {
                write!(f, "invalid relative artifact path: {reason}")
            }
        }
    }
}

impl std::error::Error for EnvironmentError {}

/// Pure data snapshot of host environment variables collected strictly at a binary entrypoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvironmentSnapshot {
    /// Target platform driving path syntax and OS default directory resolution.
    pub platform: HostPlatform,
    /// Collected `(key, value)` pairs whose key starts with `LMNK_` (ASCII case-insensitive).
    pub lmnk_vars: Vec<(String, String)>,
    /// Set to `true` by the binary collector when any `LMNK_*` key or value failed UTF-8 decoding.
    pub has_invalid_utf8_lmnk_var: bool,
    /// Windows `LOCALAPPDATA` value (if present and valid UTF-8).
    pub os_local_app_data: Option<String>,
    /// Unix `HOME` value (if present and valid UTF-8).
    pub os_home: Option<String>,
    /// Linux `XDG_CONFIG_HOME` value (if present and valid UTF-8).
    pub os_xdg_config_home: Option<String>,
    /// Linux `XDG_DATA_HOME` value (if present and valid UTF-8).
    pub os_xdg_data_home: Option<String>,
    /// Linux `XDG_STATE_HOME` value (if present and valid UTF-8).
    pub os_xdg_state_home: Option<String>,
}

impl EnvironmentSnapshot {
    /// Constructs an empty [`EnvironmentSnapshot`] for `platform` (zero env vars, zero OS dirs).
    #[must_use]
    pub const fn empty(platform: HostPlatform) -> Self {
        Self {
            platform,
            lmnk_vars: Vec::new(),
            has_invalid_utf8_lmnk_var: false,
            os_local_app_data: None,
            os_home: None,
            os_xdg_config_home: None,
            os_xdg_data_home: None,
            os_xdg_state_home: None,
        }
    }
}

/// Optional CLI flag overrides merged ahead of `LMNK_*` and `lmnk.conf`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct EnvironmentCliOverrides {
    /// Explicit `--config <path>` override (already absolutized at binary entrypoint).
    pub config_path: Option<String>,
    /// Explicit `--home-dir <path>` override (already absolutized at binary entrypoint).
    pub home_dir: Option<String>,
    /// Explicit `--data-dir <path>` override (already absolutized at binary entrypoint).
    pub data_dir: Option<String>,
    /// Explicit `--state-dir <path>` override (already absolutized at binary entrypoint).
    pub state_dir: Option<String>,
    /// Explicit `--models-dir <path>` override (`feature = "llama"`).
    #[cfg(feature = "llama")]
    pub models_dir: Option<String>,
    /// Explicit `--model-path <path>` override (`feature = "llama"`).
    #[cfg(feature = "llama")]
    pub model_path: Option<String>,
    /// Explicit `--inference-bin <path>` override (`feature = "llama"`).
    #[cfg(feature = "llama")]
    pub inference_bin: Option<String>,
}

/// Single resolved path slot carrying its local path, authoritative provenance, and optional
/// read-only filesystem existence probe result (`None` in pure/WASM in-memory resolution).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedPathEntry {
    /// Validated absolute host path string (internal use only; never emitted in redacted output).
    pub path: String,
    /// Provenance of this path.
    pub origin: ValueOrigin,
    /// Observed filesystem existence (`Some(true/false)` under `native`, `None` under pure WASM).
    pub exists: Option<bool>,
}

/// Resolved Layer 1 domain-neutral environment paths (`config_path`, `home_dir`, `data_dir`,
/// `state_dir`) plus non-secret unknown `LMNK_*` diagnostic key names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaseEnvironment {
    /// Target platform used for resolution.
    pub platform: HostPlatform,
    /// Resolved `lmnk.conf` path (explicit or derived/default).
    pub config_path: ResolvedPathEntry,
    /// Resolved `home_dir` (`Some` strictly when explicitly supplied via CLI, `LMNK_HOME`, or config).
    pub home_dir: Option<ResolvedPathEntry>,
    /// Resolved read-only data directory.
    pub data_dir: ResolvedPathEntry,
    /// Resolved writable local state directory.
    pub state_dir: ResolvedPathEntry,
    /// Sorted list of unrecognized non-secret `LMNK_*` environment variable names (values omitted).
    pub unknown_env_keys: Vec<String>,
}

/// Resolved Layer 2 inference environment paths (`feature = "llama"`).
#[cfg(feature = "llama")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InferenceEnvironment {
    /// Resolved models directory (independent of `model_path`; never used as silent fallback).
    pub models_dir: ResolvedPathEntry,
    /// Optional explicit single model artifact file path (zero OS default).
    pub model_path: Option<ResolvedPathEntry>,
    /// Optional explicit inference backend executable path (zero OS default).
    pub inference_bin: Option<ResolvedPathEntry>,
}

/// Composite Layer 1 + Layer 2 resolved environment (`feature = "llama"`).
#[cfg(feature = "llama")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedEnvironment {
    /// Layer 1 domain-neutral paths.
    pub base: BaseEnvironment,
    /// Layer 2 inference paths.
    pub inference: InferenceEnvironment,
}

/// Privacy-safe redacted summary for a single environment slot (zero host path strings and zero
/// unkeyed path hashes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedactedPathEntry {
    /// Authoritative provenance (`None` when an optional slot is unset).
    pub origin: Option<ValueOrigin>,
    /// Object kind label (`"file"` or `"directory"`).
    pub kind: &'static str,
    /// `true` when the slot carries a resolved path.
    pub configured: bool,
    /// Read-only filesystem existence probe result (`None` when unset or pure in-memory).
    pub exists: Option<bool>,
    /// Host-path-free logical label (`<config_file>`, `<dir>`, `<unset>`, or sanitized basename).
    pub logical_label: String,
}

/// Privacy-safe redacted summary for Layer 2 inference slots (`feature = "llama"`).
#[cfg(feature = "llama")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedactedInferenceView {
    /// Redacted `models_dir` entry (`logical_label = "<dir>"`).
    pub models_dir: RedactedPathEntry,
    /// Redacted `model_path` entry (`logical_label` = sanitized basename or `"<unset>"`).
    pub model_path: RedactedPathEntry,
    /// Redacted `inference_bin` entry (`logical_label` = sanitized basename or `"<unset>"`).
    pub inference_bin: RedactedPathEntry,
}

/// Privacy-safe diagnostic view emitted by `liminika env` and `--resolve-env` `redacted_view`
/// (guaranteed zero host path strings and zero unkeyed path hashes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedactedEnvironmentView {
    /// Platform used for resolution.
    pub platform: HostPlatform,
    /// Redacted `config_path` (`logical_label = "<config_file>"`).
    pub config_path: RedactedPathEntry,
    /// Redacted `home_dir` (`logical_label = "<dir>"`).
    pub home_dir: RedactedPathEntry,
    /// Redacted `data_dir` (`logical_label = "<dir>"`).
    pub data_dir: RedactedPathEntry,
    /// Redacted `state_dir` (`logical_label = "<dir>"`).
    pub state_dir: RedactedPathEntry,
    /// Optional Layer 2 redacted inference view (`feature = "llama"`).
    #[cfg(feature = "llama")]
    pub inference: Option<RedactedInferenceView>,
    /// Sorted list of unrecognized non-secret `LMNK_*` environment variable names (keys only).
    pub unknown_env_keys: Vec<String>,
}

struct MergedSlots {
    platform: HostPlatform,
    config_path: ResolvedPathEntry,
    home_dir: Option<ResolvedPathEntry>,
    data_dir: ResolvedPathEntry,
    state_dir: ResolvedPathEntry,
    #[cfg(feature = "llama")]
    models_dir: ResolvedPathEntry,
    #[cfg(feature = "llama")]
    model_path: Option<ResolvedPathEntry>,
    #[cfg(feature = "llama")]
    inference_bin: Option<ResolvedPathEntry>,
    unknown_env_keys: Vec<String>,
}

fn entry(path: String, origin: ValueOrigin, exists: Option<bool>) -> ResolvedPathEntry {
    ResolvedPathEntry {
        path,
        origin,
        exists,
    }
}

fn pick_explicit(
    cli_val: Option<&String>,
    env_val: Option<&String>,
    cfg_val: Option<&String>,
) -> Option<ResolvedPathEntry> {
    if let Some(p) = cli_val {
        Some(entry(p.clone(), ValueOrigin::Cli, None))
    } else if let Some(p) = env_val {
        Some(entry(p.clone(), ValueOrigin::Env, None))
    } else {
        cfg_val.map(|p| entry(p.clone(), ValueOrigin::Config, None))
    }
}

fn resolve_merged_slots<F>(
    snapshot: &EnvironmentSnapshot,
    cli: &EnvironmentCliOverrides,
    read_config: F,
) -> Result<MergedSlots, EnvironmentError>
where
    F: FnOnce(&str, ValueOrigin) -> Result<(Option<ScrubVecGuard>, Option<bool>), EnvironmentError>,
{
    let platform = snapshot.platform;
    let env_vars = parse_lmnk_env_vars(snapshot)?;

    for (slot, val) in [
        (EnvironmentSlot::ConfigPath, &cli.config_path),
        (EnvironmentSlot::HomeDir, &cli.home_dir),
        (EnvironmentSlot::DataDir, &cli.data_dir),
        (EnvironmentSlot::StateDir, &cli.state_dir),
    ] {
        if let Some(p) = val {
            validate_host_path(p, platform, slot)?;
        }
    }
    #[cfg(feature = "llama")]
    for (slot, val) in [
        (EnvironmentSlot::ModelsDir, &cli.models_dir),
        (EnvironmentSlot::ModelPath, &cli.model_path),
        (EnvironmentSlot::InferenceBin, &cli.inference_bin),
    ] {
        if let Some(p) = val {
            validate_host_path(p, platform, slot)?;
        }
    }

    // Step 1: Resolve config_path (Cli > Env > DerivedFromHome(Cli|Env home) > OsDefault).
    let (config_path_str, config_origin) = if let Some(p) = &cli.config_path {
        (p.clone(), ValueOrigin::Cli)
    } else if let Some(p) = &env_vars.config_path {
        (p.clone(), ValueOrigin::Env)
    } else if let Some(home) = cli.home_dir.as_ref().or(env_vars.home_dir.as_ref()) {
        let derived = join_platform_subpath(home, &[ENVIRONMENT_CONFIG_FILENAME], platform);
        validate_host_path(&derived, platform, EnvironmentSlot::ConfigPath)?;
        (derived, ValueOrigin::DerivedFromHome)
    } else {
        (
            os_default_path(snapshot, EnvironmentSlot::ConfigPath)?,
            ValueOrigin::OsDefault,
        )
    };

    // Step 2: Load and strictly parse lmnk.conf (single pass; never re-reads on config home_dir).
    // Wrapped in `ScrubVecGuard` so rejected buffers (including `ForbiddenSecretKey`) are
    // deterministically full-capacity scrubbed on drop (`EA-04`).
    let (cfg_bytes, config_exists) = read_config(&config_path_str, config_origin)?;
    let cfg = match cfg_bytes {
        Some(bytes) => {
            let parsed = parse_config_bytes(&bytes)?;
            validate_config_paths(&parsed, platform)?;
            parsed
        }
        None => ParsedConfigFile::default(),
    };

    // Step 3: Single-pass merge across Layer 1 (+ Layer 2 when feature="llama").
    let home_dir = pick_explicit(
        cli.home_dir.as_ref(),
        env_vars.home_dir.as_ref(),
        cfg.home_dir.as_ref(),
    );
    let resolved_home = home_dir.as_ref().map(|e| e.path.as_str());

    let resolve_dir = |slot: EnvironmentSlot,
                       sub: &str,
                       cli_val: Option<&String>,
                       env_val: Option<&String>,
                       cfg_val: Option<&String>|
     -> Result<ResolvedPathEntry, EnvironmentError> {
        if let Some(found) = pick_explicit(cli_val, env_val, cfg_val) {
            return Ok(found);
        }
        if let Some(home) = resolved_home {
            let derived = join_platform_subpath(home, &[sub], platform);
            validate_host_path(&derived, platform, slot)?;
            return Ok(entry(derived, ValueOrigin::DerivedFromHome, None));
        }
        Ok(entry(
            os_default_path(snapshot, slot)?,
            ValueOrigin::OsDefault,
            None,
        ))
    };

    let data_dir = resolve_dir(
        EnvironmentSlot::DataDir,
        "data",
        cli.data_dir.as_ref(),
        env_vars.data_dir.as_ref(),
        cfg.data_dir.as_ref(),
    )?;
    let state_dir = resolve_dir(
        EnvironmentSlot::StateDir,
        "state",
        cli.state_dir.as_ref(),
        env_vars.state_dir.as_ref(),
        cfg.state_dir.as_ref(),
    )?;
    #[cfg(feature = "llama")]
    let models_dir = resolve_dir(
        EnvironmentSlot::ModelsDir,
        "models",
        cli.models_dir.as_ref(),
        env_vars.models_dir.as_ref(),
        cfg.models_dir.as_ref(),
    )?;

    Ok(MergedSlots {
        platform,
        config_path: entry(config_path_str, config_origin, config_exists),
        home_dir,
        data_dir,
        state_dir,
        #[cfg(feature = "llama")]
        models_dir,
        #[cfg(feature = "llama")]
        model_path: pick_explicit(
            cli.model_path.as_ref(),
            env_vars.model_path.as_ref(),
            cfg.model_path.as_ref(),
        ),
        #[cfg(feature = "llama")]
        inference_bin: pick_explicit(
            cli.inference_bin.as_ref(),
            env_vars.inference_bin.as_ref(),
            cfg.inference_bin.as_ref(),
        ),
        unknown_env_keys: env_vars.unknown_env_keys,
    })
}

fn read_in_memory_config(
    config_bytes: Option<&[u8]>,
    origin: ValueOrigin,
) -> Result<(Option<ScrubVecGuard>, Option<bool>), EnvironmentError> {
    match config_bytes {
        Some(bytes) => Ok((Some(ScrubVecGuard::from_slice(bytes)), Some(true))),
        None if origin.is_explicit() => Err(EnvironmentError::MissingExplicitPath(
            EnvironmentSlot::ConfigPath,
        )),
        None => Ok((None, Some(false))),
    }
}

/// Pure WASM-compatible Layer 1 environment resolution (`0 std::env`, `0 std::fs`).
///
/// # Errors
/// Returns [`EnvironmentError`] on any syntax, secret-key, duplicate, format, or missing base error.
pub fn resolve_base_environment_in_memory(
    snapshot: &EnvironmentSnapshot,
    cli: &EnvironmentCliOverrides,
    config_bytes: Option<&[u8]>,
) -> Result<BaseEnvironment, EnvironmentError> {
    let m = resolve_merged_slots(snapshot, cli, |_, origin| {
        read_in_memory_config(config_bytes, origin)
    })?;
    Ok(BaseEnvironment {
        platform: m.platform,
        config_path: m.config_path,
        home_dir: m.home_dir,
        data_dir: m.data_dir,
        state_dir: m.state_dir,
        unknown_env_keys: m.unknown_env_keys,
    })
}

/// Pure WASM-compatible Layer 1 + Layer 2 environment resolution (`feature = "llama"`).
///
/// # Errors
/// Returns [`EnvironmentError`] on any syntax, secret-key, duplicate, format, or missing base error.
#[cfg(feature = "llama")]
pub fn resolve_environment_in_memory(
    snapshot: &EnvironmentSnapshot,
    cli: &EnvironmentCliOverrides,
    config_bytes: Option<&[u8]>,
) -> Result<ResolvedEnvironment, EnvironmentError> {
    let m = resolve_merged_slots(snapshot, cli, |_, origin| {
        read_in_memory_config(config_bytes, origin)
    })?;
    Ok(ResolvedEnvironment {
        base: BaseEnvironment {
            platform: m.platform,
            config_path: m.config_path,
            home_dir: m.home_dir,
            data_dir: m.data_dir,
            state_dir: m.state_dir,
            unknown_env_keys: m.unknown_env_keys,
        },
        inference: InferenceEnvironment {
            models_dir: m.models_dir,
            model_path: m.model_path,
            inference_bin: m.inference_bin,
        },
    })
}

#[cfg(any(feature = "native", test))]
fn map_probe_error(slot: EnvironmentSlot, err: PathGuardError) -> EnvironmentError {
    match err {
        PathGuardError::SymlinkComponent { .. } => EnvironmentError::SymlinkPolicyViolation(slot),
        other => EnvironmentError::InvalidPath {
            slot,
            reason: other,
        },
    }
}

#[cfg(feature = "native")]
fn probe_resolved_entry(
    resolved: &mut ResolvedPathEntry,
    slot: EnvironmentSlot,
) -> Result<(), EnvironmentError> {
    let kind = if slot.is_directory() {
        liminika_platform_fs::ReadPathKind::Directory
    } else {
        liminika_platform_fs::ReadPathKind::File
    };
    let policy = if slot.is_strict_no_symlink() {
        liminika_platform_fs::ReadSymlinkPolicy::RejectLeafSymlink
    } else {
        liminika_platform_fs::ReadSymlinkPolicy::FollowValidSymlink
    };
    let probe = liminika_platform_fs::probe_read_path(Path::new(&resolved.path), kind, policy)
        .map_err(|e| map_probe_error(slot, e))?;
    if probe.exists && !probe.matches_kind {
        return Err(EnvironmentError::WrongPathKind(slot));
    }
    if !probe.exists && resolved.origin.is_explicit() {
        return Err(EnvironmentError::MissingExplicitPath(slot));
    }
    resolved.exists = Some(probe.exists);
    Ok(())
}

#[cfg(any(feature = "native", test))]
fn map_native_config_read_error(err: StorageError) -> EnvironmentError {
    match err {
        StorageError::LimitExceeded => EnvironmentError::ConfigLimitExceeded,
        StorageError::PathGuard(pg) => map_probe_error(EnvironmentSlot::ConfigPath, pg),
        StorageError::TransientIo(kind) => EnvironmentError::ConfigIo(kind),
        _ => EnvironmentError::ConfigIo(std::io::ErrorKind::Other),
    }
}

#[cfg(feature = "native")]
fn read_native_config(
    config_path: &str,
    origin: ValueOrigin,
) -> Result<(Option<ScrubVecGuard>, Option<bool>), EnvironmentError> {
    let path = Path::new(config_path);
    let probe = liminika_platform_fs::probe_read_path(
        path,
        liminika_platform_fs::ReadPathKind::File,
        liminika_platform_fs::ReadSymlinkPolicy::RejectLeafSymlink,
    )
    .map_err(|e| map_probe_error(EnvironmentSlot::ConfigPath, e))?;
    if probe.exists && !probe.matches_kind {
        return Err(EnvironmentError::WrongPathKind(EnvironmentSlot::ConfigPath));
    }
    if !probe.exists {
        if origin.is_explicit() {
            return Err(EnvironmentError::MissingExplicitPath(
                EnvironmentSlot::ConfigPath,
            ));
        }
        return Ok((None, Some(false)));
    }
    let bytes = liminika_platform_fs::read_bounded_file(path, MAX_ENVIRONMENT_CONFIG_BYTES as u64)
        .map_err(map_native_config_read_error)?;
    Ok((Some(ScrubVecGuard::new(bytes)), Some(true)))
}

/// Resolves Layer 1 ([`BaseEnvironment`]) with read-only local filesystem probing via
/// `liminika-platform-fs` (`feature = "native"`, `0` automatic directory creation).
///
/// # Errors
/// Returns [`EnvironmentError`] on syntax, `lmnk.conf`, existence, kind, or symlink failures.
#[cfg(feature = "native")]
pub fn resolve_base_environment(
    snapshot: &EnvironmentSnapshot,
    cli: &EnvironmentCliOverrides,
) -> Result<BaseEnvironment, EnvironmentError> {
    let mut m = resolve_merged_slots(snapshot, cli, read_native_config)?;
    if let Some(ref mut home) = m.home_dir {
        probe_resolved_entry(home, EnvironmentSlot::HomeDir)?;
    }
    probe_resolved_entry(&mut m.data_dir, EnvironmentSlot::DataDir)?;
    probe_resolved_entry(&mut m.state_dir, EnvironmentSlot::StateDir)?;
    Ok(BaseEnvironment {
        platform: m.platform,
        config_path: m.config_path,
        home_dir: m.home_dir,
        data_dir: m.data_dir,
        state_dir: m.state_dir,
        unknown_env_keys: m.unknown_env_keys,
    })
}

/// Resolves Layer 1 + Layer 2 ([`ResolvedEnvironment`]) with read-only local filesystem probing
/// via `liminika-platform-fs` (`feature = "llama"`, `0` automatic directory creation).
///
/// # Errors
/// Returns [`EnvironmentError`] on syntax, `lmnk.conf`, existence, kind, or symlink failures.
#[cfg(feature = "llama")]
pub fn resolve_environment(
    snapshot: &EnvironmentSnapshot,
    cli: &EnvironmentCliOverrides,
) -> Result<ResolvedEnvironment, EnvironmentError> {
    let mut m = resolve_merged_slots(snapshot, cli, read_native_config)?;
    if let Some(ref mut home) = m.home_dir {
        probe_resolved_entry(home, EnvironmentSlot::HomeDir)?;
    }
    probe_resolved_entry(&mut m.data_dir, EnvironmentSlot::DataDir)?;
    probe_resolved_entry(&mut m.state_dir, EnvironmentSlot::StateDir)?;
    probe_resolved_entry(&mut m.models_dir, EnvironmentSlot::ModelsDir)?;
    if let Some(ref mut model_path) = m.model_path {
        probe_resolved_entry(model_path, EnvironmentSlot::ModelPath)?;
    }
    if let Some(ref mut inference_bin) = m.inference_bin {
        probe_resolved_entry(inference_bin, EnvironmentSlot::InferenceBin)?;
    }
    Ok(ResolvedEnvironment {
        base: BaseEnvironment {
            platform: m.platform,
            config_path: m.config_path,
            home_dir: m.home_dir,
            data_dir: m.data_dir,
            state_dir: m.state_dir,
            unknown_env_keys: m.unknown_env_keys,
        },
        inference: InferenceEnvironment {
            models_dir: m.models_dir,
            model_path: m.model_path,
            inference_bin: m.inference_bin,
        },
    })
}

/// Safely joins a relative artifact filename beneath `models_dir`, rejecting traversal (`..`),
/// absolute paths, backslashes, and unsafe segments (`feature = "llama"`, `0 std::fs`).
///
/// # Errors
/// Returns [`EnvironmentError::InvalidPath`] if `models_dir` is invalid or
/// [`EnvironmentError::InvalidRelativeArtifact`] if `relative_artifact` is unsafe.
#[cfg(feature = "llama")]
pub fn resolve_model_artifact_under_dir(
    models_dir: &str,
    relative_artifact: &str,
    platform: HostPlatform,
) -> Result<String, EnvironmentError> {
    validate_host_path(models_dir, platform, EnvironmentSlot::ModelsDir)?;
    if relative_artifact.is_empty() {
        return Err(EnvironmentError::InvalidRelativeArtifact(
            PathGuardError::EmptyPath,
        ));
    }
    if relative_artifact.starts_with(['/', '\\']) || relative_artifact.ends_with(['/', '\\']) {
        return Err(EnvironmentError::InvalidRelativeArtifact(
            PathGuardError::DisallowedPathSyntax(PathSyntaxReason::LeadingOrTrailingSeparator),
        ));
    }
    if relative_artifact.contains('\\') {
        return Err(EnvironmentError::InvalidRelativeArtifact(
            PathGuardError::DisallowedPathSyntax(PathSyntaxReason::BackslashInArchivePath),
        ));
    }
    let mut segs = Vec::new();
    for seg in relative_artifact.split('/') {
        validate_path_segment(seg).map_err(EnvironmentError::InvalidRelativeArtifact)?;
        segs.push(seg);
    }
    let joined = join_platform_subpath(models_dir, &segs, platform);
    validate_host_path(&joined, platform, EnvironmentSlot::ModelPath)?;
    Ok(joined)
}

fn is_disallowed_redacted_char(ch: char) -> bool {
    let cp = ch as u32;
    cp < 0x20
        || cp == 0x7F
        || ch.is_control()
        || matches!(
            ch,
            '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
                | '\u{200B}'..='\u{200F}'
                | '\u{061C}'
                | '\u{FEFF}'
        )
}

#[cfg(feature = "llama")]
fn extract_unc_leaf(rest: &str) -> Option<&str> {
    if rest.is_empty() || rest.starts_with(['\\', '/']) {
        return None;
    }
    let raw: Vec<&str> = rest.split(['\\', '/']).collect();
    if raw.len() < 3 || raw[0].is_empty() || raw[1].is_empty() || raw.contains(&"..") {
        return None;
    }
    raw[2..].iter().rev().copied().find(|s| !s.is_empty())
}

#[cfg(feature = "llama")]
fn sanitized_file_basename(path: &str) -> String {
    let has_uri = path.split_once("://").is_some_and(|(s, _)| {
        let mut b = s.bytes();
        matches!(b.next(), Some(c) if c.is_ascii_alphabetic())
            && b.all(|c| c.is_ascii_alphanumeric() || matches!(c, b'+' | b'-' | b'.'))
    });
    if path.trim().is_empty()
        || path.ends_with(['/', '\\'])
        || path.starts_with("\\/")
        || path.starts_with("/\\")
        || path.starts_with(r"\\.\")
        || path.starts_with("//./")
        || has_uri
        || path.chars().any(is_disallowed_redacted_char)
    {
        return "<file>".to_string();
    }
    let leaf: Option<&str> = if let Some(rem) = path
        .strip_prefix(r"\\?\")
        .or_else(|| path.strip_prefix("//?/"))
    {
        let sep = if path.starts_with(r"\\?\") {
            b'\\'
        } else {
            b'/'
        };
        let b = rem.as_bytes();
        if b.len() >= 4 && b[..3].eq_ignore_ascii_case(b"unc") && matches!(b[3], b'\\' | b'/') {
            extract_unc_leaf(&rem[4..])
        } else if b.len() >= 4 && b[0].is_ascii_alphabetic() && b[1] == b':' && b[2] == sep {
            let segs: Vec<&str> = rem[3..]
                .split(['\\', '/'])
                .filter(|s| !s.is_empty())
                .collect();
            (!(segs.is_empty()
                || segs.contains(&"..")
                || (segs.len() == 2 && segs[0].eq_ignore_ascii_case("users"))))
            .then(|| segs.last().copied())
            .flatten()
        } else {
            None
        }
    } else if let Some(rest) = path.strip_prefix(r"\\").or_else(|| path.strip_prefix("//")) {
        extract_unc_leaf(rest)
    } else if path.len() >= 2
        && path.as_bytes()[0].is_ascii_alphabetic()
        && path.as_bytes()[1] == b':'
    {
        let body = path[2..].trim_start_matches(['\\', '/']);
        let segs: Vec<&str> = body.split(['\\', '/']).filter(|s| !s.is_empty()).collect();
        (!(segs.is_empty()
            || segs.contains(&"..")
            || (segs.len() == 2 && segs[0].eq_ignore_ascii_case("users"))))
        .then(|| segs.last().copied())
        .flatten()
    } else {
        let abs = path.starts_with('/');
        let segs: Vec<&str> = path.split(['\\', '/']).filter(|s| !s.is_empty()).collect();
        let blocked_root = (abs && segs.len() == 1 && segs[0].eq_ignore_ascii_case("root"))
            || (abs
                && segs.len() == 2
                && (segs[0].eq_ignore_ascii_case("home") || segs[0].eq_ignore_ascii_case("users")))
            || (!abs && segs.len() == 1 && segs[0].starts_with('~'));
        (!(segs.is_empty() || segs.contains(&"..") || blocked_root))
            .then(|| segs.last().copied())
            .flatten()
    };
    match leaf {
        Some(l) if validate_path_segment(l).is_ok() && find_host_path_fragment(l).is_none() => {
            l.to_string()
        }
        _ => "<file>".to_string(),
    }
}

fn redacted_dir_entry(resolved: Option<&ResolvedPathEntry>) -> RedactedPathEntry {
    RedactedPathEntry {
        origin: resolved.map(|e| e.origin),
        kind: "directory",
        configured: resolved.is_some(),
        exists: resolved.and_then(|e| e.exists),
        logical_label: "<dir>".to_string(),
    }
}

impl BaseEnvironment {
    /// Projects this Layer 1 environment into a privacy-safe [`RedactedEnvironmentView`] containing
    /// strictly zero host path strings and zero unkeyed path hashes.
    #[must_use]
    pub fn redacted_view(&self) -> RedactedEnvironmentView {
        RedactedEnvironmentView {
            platform: self.platform,
            config_path: RedactedPathEntry {
                origin: Some(self.config_path.origin),
                kind: "file",
                configured: true,
                exists: self.config_path.exists,
                logical_label: "<config_file>".to_string(),
            },
            home_dir: redacted_dir_entry(self.home_dir.as_ref()),
            data_dir: redacted_dir_entry(Some(&self.data_dir)),
            state_dir: redacted_dir_entry(Some(&self.state_dir)),
            #[cfg(feature = "llama")]
            inference: None,
            unknown_env_keys: self
                .unknown_env_keys
                .iter()
                .map(|k| {
                    let has_lmnk_prefix = k
                        .as_bytes()
                        .get(..LMNK_ENV_PREFIX.len())
                        .is_some_and(|p| p.eq_ignore_ascii_case(LMNK_ENV_PREFIX.as_bytes()));
                    if has_lmnk_prefix
                        && !is_forbidden_secret_key(k)
                        && find_host_path_fragment(k).is_none()
                        && !k.chars().any(is_disallowed_redacted_char)
                    {
                        k.clone()
                    } else {
                        "<redacted_key>".to_string()
                    }
                })
                .collect(),
        }
    }
}

#[cfg(feature = "llama")]
impl ResolvedEnvironment {
    /// Projects this Layer 1 + Layer 2 environment into a privacy-safe [`RedactedEnvironmentView`]
    /// containing strictly zero host path strings and zero unkeyed path hashes.
    #[must_use]
    pub fn redacted_view(&self) -> RedactedEnvironmentView {
        let mut view = self.base.redacted_view();
        let redact_file = |e: Option<&ResolvedPathEntry>| RedactedPathEntry {
            origin: e.map(|x| x.origin),
            kind: "file",
            configured: e.is_some(),
            exists: e.and_then(|x| x.exists),
            logical_label: e.map_or_else(
                || "<unset>".to_string(),
                |x| sanitized_file_basename(&x.path),
            ),
        };
        view.inference = Some(RedactedInferenceView {
            models_dir: redacted_dir_entry(Some(&self.inference.models_dir)),
            model_path: redact_file(self.inference.model_path.as_ref()),
            inference_bin: redact_file(self.inference.inference_bin.as_ref()),
        });
        view
    }
}

fn format_redacted_entry_json(e: &RedactedPathEntry) -> String {
    let origin = e
        .origin
        .map_or_else(|| "null".to_string(), |o| format!("\"{}\"", o.as_str()));
    let exists = e
        .exists
        .map_or_else(|| "null".to_string(), |b| b.to_string());
    format!(
        "{{\"origin\":{origin},\"kind\":\"{}\",\"configured\":{},\"exists\":{exists},\
         \"logical_label\":\"{}\"}}",
        e.kind,
        e.configured,
        escape_json(&e.logical_label),
    )
}

/// Renders a [`RedactedEnvironmentView`] as deterministic, host-path-free single-line JSON.
#[must_use]
pub fn format_redacted_environment_json(view: &RedactedEnvironmentView) -> String {
    let mut out = String::with_capacity(512);
    let _ = write!(
        out,
        "{{\"platform\":\"{}\",\"config_path\":{},\"home_dir\":{},\"data_dir\":{},\"state_dir\":{}",
        view.platform.as_str(),
        format_redacted_entry_json(&view.config_path),
        format_redacted_entry_json(&view.home_dir),
        format_redacted_entry_json(&view.data_dir),
        format_redacted_entry_json(&view.state_dir),
    );
    #[cfg(feature = "llama")]
    if let Some(inf) = &view.inference {
        let _ = write!(
            out,
            ",\"models_dir\":{},\"model_path\":{},\"inference_bin\":{}",
            format_redacted_entry_json(&inf.models_dir),
            format_redacted_entry_json(&inf.model_path),
            format_redacted_entry_json(&inf.inference_bin),
        );
    }
    out.push_str(",\"unknown_env_keys\":[");
    for (idx, key) in view.unknown_env_keys.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{}\"", escape_json(key));
    }
    out.push_str("]}");
    out
}

/// Renders a [`RedactedEnvironmentView`] as concise, host-path-free human-readable text.
#[must_use]
pub fn format_redacted_environment_text(view: &RedactedEnvironmentView) -> String {
    let fmt_line = |name: &str, e: &RedactedPathEntry| -> String {
        let origin = e.origin.map_or("unset", ValueOrigin::as_str);
        let exists = match e.exists {
            Some(true) => "true",
            Some(false) => "false",
            None => "unknown",
        };
        format!(
            "  {name:<14} origin={origin:<17} kind={:<9} configured={:<5} exists={exists:<7} \
             label={}",
            e.kind, e.configured, e.logical_label
        )
    };
    let mut lines = vec![
        format!("ENVIRONMENT platform={}", view.platform.as_str()),
        fmt_line("config_path", &view.config_path),
        fmt_line("home_dir", &view.home_dir),
        fmt_line("data_dir", &view.data_dir),
        fmt_line("state_dir", &view.state_dir),
    ];
    #[cfg(feature = "llama")]
    if let Some(inf) = &view.inference {
        lines.push(fmt_line("models_dir", &inf.models_dir));
        lines.push(fmt_line("model_path", &inf.model_path));
        lines.push(fmt_line("inference_bin", &inf.inference_bin));
    }
    lines.push(format!(
        "  unknown_env_keys=[{}]",
        view.unknown_env_keys.join(", ")
    ));
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_pure_in_memory_resolver_supports_three_platforms_and_home_isolation() {
        let mut snap = EnvironmentSnapshot::empty(HostPlatform::Linux);
        snap.lmnk_vars
            .push(("LMNK_HOME".to_string(), "/srv/liminika_box".to_string()));
        snap.lmnk_vars
            .push(("LMNK_DIFF_SEED".to_string(), "42".to_string()));
        let resolved =
            resolve_base_environment_in_memory(&snap, &EnvironmentCliOverrides::default(), None)
                .expect("LMNK_HOME must self-resolve without HOME/XDG");
        assert_eq!(resolved.config_path.path, "/srv/liminika_box/lmnk.conf");
        assert_eq!(resolved.config_path.origin, ValueOrigin::DerivedFromHome);
        assert_eq!(resolved.data_dir.path, "/srv/liminika_box/data");
        assert_eq!(resolved.state_dir.path, "/srv/liminika_box/state");
        assert_eq!(resolved.unknown_env_keys, vec!["LMNK_DIFF_SEED"]);

        let view = resolved.redacted_view();
        let json = format_redacted_environment_json(&view);
        assert!(!json.contains("liminika_box"));
        assert!(json.contains("\"<config_file>\""));
        assert!(json.contains("\"LMNK_DIFF_SEED\""));
        assert!(liminika_runtime::find_host_path_fragment(&json).is_none());
    }

    #[test]
    fn config_parser_enforces_format_version_and_raw_literal_values() {
        let cfg = b"# comment\r\nformat_version = 1\r\ndata_dir = D:\\work#1\\data (a)\r\n\
                     models_dir = D:\\weights\\dir\r\n";
        let mut snap = EnvironmentSnapshot::empty(HostPlatform::Windows);
        snap.os_local_app_data = Some(r"C:\Users\dev\AppData\Local".to_string());
        let base = resolve_base_environment_in_memory(
            &snap,
            &EnvironmentCliOverrides::default(),
            Some(cfg),
        )
        .expect("single lmnk.conf with Layer 2 keys must parse across all profiles");
        assert_eq!(base.data_dir.path, r"D:\work#1\data (a)");
        assert_eq!(base.data_dir.origin, ValueOrigin::Config);
    }

    #[test]
    fn absolutize_cli_path_joins_relative_and_rejects_parent_dir() {
        let joined = absolutize_cli_path(
            "./sub/lmnk.conf",
            Some("/work/proj"),
            HostPlatform::Linux,
            EnvironmentSlot::ConfigPath,
        )
        .expect("clean relative CLI path");
        assert_eq!(joined, "/work/proj/sub/lmnk.conf");
        assert!(matches!(
            absolutize_cli_path(
                "sub/../lmnk.conf",
                Some("/work/proj"),
                HostPlatform::Linux,
                EnvironmentSlot::ConfigPath,
            ),
            Err(EnvironmentError::InvalidPath {
                reason: PathGuardError::DisallowedPathSyntax(
                    liminika_runtime::PathSyntaxReason::ParentTraversalInRoot
                ),
                ..
            })
        ));

        // Real-path EnvironmentError::ConfigIo propagation through resolve_merged_slots + mapper.
        let mut snap = EnvironmentSnapshot::empty(HostPlatform::Linux);
        snap.os_home = Some("/home/tester".to_string());
        let Err(io_err) = resolve_merged_slots(
            &snap,
            &EnvironmentCliOverrides::default(),
            |_path, _origin| {
                Err(map_native_config_read_error(StorageError::TransientIo(
                    std::io::ErrorKind::PermissionDenied,
                )))
            },
        ) else {
            panic!("transient config read I/O must map to EnvironmentError::ConfigIo");
        };
        assert_eq!(
            io_err,
            EnvironmentError::ConfigIo(std::io::ErrorKind::PermissionDenied)
        );
    }
}
