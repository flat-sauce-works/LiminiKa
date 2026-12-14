// name: crates/store/src/package.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-`std`, zero-dependency **PKZIP Store-only (Method 0)** `.lmnkp` distribution package layer
//! with exact 64-byte payload alignment, **three-stage validation** against local/ephemeral
//! contamination, content-addressed immutable resource sealing (`CONTAINER_FLAG_IMMUTABLE`), and
//! audited SHA-256 (`integrity.sha256`) / BLAKE3 (`integrity.blake3`) + Ed25519
//! (`signature.ed25519`) integrity verification.
//!
//! # Trust Boundary (TOCTOU / `SIGBUS` Isolation)
//! - External `.lmnkp` archives are always treated as untrusted inputs and read into a bounded
//!   owned `Vec<u8>` buffer (`Read::take(LMNKP_MAX_PACKAGE_BYTES + 1)`) before parsing; never
//!   directly OS-`mmap` an external `.lmnkp` path.
//! - Parser paths avoid all unchecked indexing, enforce strict size/entry caps, reject non-Store
//!   compression, encryption, data descriptors, ZIP64 sentinels, trailing polyglot bytes, path
//!   traversal, duplicate names, LFH-vs-CD mismatches, overlapping spans, and CRC32 mismatches.

use std::collections::HashSet;
use std::fmt;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use liminika_core::{
    CONTAINER_FLAG_IMMUTABLE, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE,
    CONTAINER_SIGNATURE_BYTES, ContainerError, ContainerHeader, ContainerView, MAX_CONTAINER_BYTES,
    SectionInput, compute_crc32_ieee,
};
use liminika_host::{
    AtlasBlueprint, EXT_BLUEPRINT, EXT_LOCAL_STATE, EXT_PACKAGE, HOST_BOUND_AXES, TopologyAtlas,
    WallClockSec,
};
use liminika_kernel::{PhysicalBoundSpec, ResidualPolicy};
use liminika_spec::{SpecDocument, SpecHash, parse_and_validate_lmnk};

use crate::integrity::{
    ARCHIVE_ENTRY_BLAKE3, ARCHIVE_ENTRY_SHA256, ARCHIVE_ENTRY_SIGNATURE, HashAlgorithm,
    IntegrityError, IntegrityPolicy, IntegrityReport, SigningKeyPair,
    compute_archive_entries_digest, compute_digest_bytes, digest_to_hex, parse_hex_digest,
    seal_container_sections_with_hash, verify_archive_entries_integrity,
    verify_container_integrity,
};
use crate::path_guard::{
    PathGuardError, reject_symlink_or_reparse_at, validate_archive_relative_path,
    validate_confined_relative_path, validate_local_output_path,
};
use crate::spec_bridge::{
    SpecCompileError, compile_spec_to_blueprint, default_host_bounds, default_host_residual,
};

/// Hard upper byte limit (`MAX_CONTAINER_BYTES = 64 MiB`) enforced for any `.lmnkp` package.
pub const LMNKP_MAX_PACKAGE_BYTES: usize = MAX_CONTAINER_BYTES;

/// Maximum number of entries allowed inside a `.lmnkp` package (`64`).
pub const LMNKP_MAX_ENTRIES: usize = 64;

/// Maximum UTF-8 byte length for any `.lmnkp` entry name (`256`).
pub const LMNKP_MAX_NAME_BYTES: usize = 256;

/// Canonical PKZIP extra-header ID (`"LM"` LE) used to pad payloads to 64-byte boundaries.
pub const LMNKP_ALIGN_EXTRA_HEADER_ID: u16 = 0x4C4D;

/// Canonical `.lmnkp` JSON metadata manifest entry name.
pub const LMNKP_ENTRY_MANIFEST: &str = "manifest.json";

/// Canonical `.lmnkp` portable structure-only `.lmnk` specification source entry name.
pub const LMNKP_ENTRY_SOURCE: &str = "source.lmnk";

/// Extensible `Lv.2` section kind (`0x0110`) wrapping an immutable resource payload inside an
/// `LMNK` container (`CONTAINER_FLAG_PORTABLE_PACKAGE | CONTAINER_FLAG_IMMUTABLE`).
pub const SECTION_KIND_IMMUTABLE_ASSET: u16 = 0x0110;

/// Relative directory prefix for sealed immutable resource containers inside `.lmnkp`.
pub(crate) const LMNKP_RESOURCE_PREFIX: &str = "resources/";

const PKZIP_LOCAL_HEADER_SIG: u32 = 0x0403_4B50;
const PKZIP_CENTRAL_HEADER_SIG: u32 = 0x0201_4B50;
const PKZIP_EOCD_SIG: u32 = 0x0605_4B50;
const PKZIP_VERSION_NEEDED: u16 = 20;
const PKZIP_VERSION_MADE_BY: u16 = 20;
const PKZIP_METHOD_STORE: u16 = 0;
const PKZIP_FLAG_UTF8: u16 = 0x0800;
const PKZIP_LFH_FIXED_BYTES: usize = 30;
const PKZIP_CD_FIXED_BYTES: usize = 46;
const PKZIP_EOCD_FIXED_BYTES: usize = 22;
const PKZIP_ZIP64_EXTRA_ID: u16 = 0x0001;

/// Structured fail-closed errors returned when building, loading, or verifying `.lmnkp` packages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LmnkPackageError {
    /// Archive exceeds [`LMNKP_MAX_PACKAGE_BYTES`], [`LMNKP_MAX_ENTRIES`], or [`LMNKP_MAX_NAME_BYTES`].
    LimitExceeded(String),
    /// Entry name failed UTF-8, path-traversal, Win32 device, or uniqueness checks.
    InvalidEntryName(String),
    /// Archive framing, signatures, EOCD layout, or extra-header TLV records are malformed.
    MalformedArchive(String),
    /// Unsupported ZIP feature (non-Store method, encryption, data descriptor, multi-disk, ZIP64).
    UnsupportedFeature(String),
    /// Local File Header and Central Directory Header disagree on entry metadata.
    HeaderMismatch(String),
    /// Entry payload spans overlap, leave interstitial gaps, or fall out of bounds.
    SpanViolation(String),
    /// IEEE 802.3 CRC32 verification failed for an entry payload.
    ChecksumMismatch {
        /// Name of the entry whose CRC32 mismatched.
        name: String,
        /// Expected CRC32 stored in the ZIP headers.
        expected: u32,
        /// Computed CRC32 of the stored payload bytes.
        actual: u32,
    },
    /// Required 64-byte payload alignment was violated.
    AlignmentViolation(String),
    /// Local-only artifact (`.lmnkl`, `CONTAINER_FLAG_LOCAL`, or `.lmnk` `local_only`) was rejected.
    LocalContamination(String),
    /// Ephemeral artifact (`RESTRICT_EPHEMERAL`) cannot be persisted into `.lmnkp`.
    EphemeralPersistenceDenied(String),
    /// Immutable external resource hash disagreed with the `.lmnk` declaration.
    ResourceDigestMismatch {
        /// Declared resource identifier.
        name: String,
        /// Expected lowercase hex digest.
        expected: String,
        /// Computed lowercase hex digest.
        actual: String,
    },
    /// Cryptographic integrity (SHA-256 / BLAKE3 / Ed25519) check failed.
    Integrity(IntegrityError),
    /// `.lmnk` specification compilation or `TopologyAtlas` verification failed.
    Compile(SpecCompileError),
    /// Filesystem or confinement path guard error.
    Io(String),
}

impl fmt::Display for LmnkPackageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded(msg) => write!(f, "package limit exceeded: {msg}"),
            Self::InvalidEntryName(msg) => write!(f, "invalid package entry name: {msg}"),
            Self::MalformedArchive(msg) => write!(f, "malformed .lmnkp archive: {msg}"),
            Self::UnsupportedFeature(msg) => write!(f, "unsupported ZIP feature: {msg}"),
            Self::HeaderMismatch(msg) => write!(f, "LFH/CD header mismatch: {msg}"),
            Self::SpanViolation(msg) => write!(f, "package span violation: {msg}"),
            Self::ChecksumMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "CRC32 mismatch for '{name}': expected 0x{expected:08x}, computed 0x{actual:08x}"
            ),
            Self::AlignmentViolation(msg) => write!(f, "64B alignment violation: {msg}"),
            Self::LocalContamination(msg) => write!(f, "local contamination denied: {msg}"),
            Self::EphemeralPersistenceDenied(msg) => {
                write!(f, "ephemeral persistence denied: {msg}")
            }
            Self::ResourceDigestMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "immutable resource '{name}' digest mismatch: expected {expected}, computed {actual}"
            ),
            Self::Integrity(e) => write!(f, "integrity error: {e}"),
            Self::Compile(e) => write!(f, "compile error: {e}"),
            Self::Io(msg) => write!(f, "package I/O error: {msg}"),
        }
    }
}

impl std::error::Error for LmnkPackageError {}

impl From<IntegrityError> for LmnkPackageError {
    fn from(e: IntegrityError) -> Self {
        Self::Integrity(e)
    }
}

impl From<SpecCompileError> for LmnkPackageError {
    fn from(e: SpecCompileError) -> Self {
        Self::Compile(e)
    }
}

impl From<PathGuardError> for LmnkPackageError {
    fn from(e: PathGuardError) -> Self {
        Self::InvalidEntryName(e.to_string())
    }
}

/// Validates a `.lmnkp` entry name using the shared OS-independent `path_guard`.
fn validate_package_entry_name(name: &str) -> Result<(), LmnkPackageError> {
    if name.len() > LMNKP_MAX_NAME_BYTES {
        return Err(LmnkPackageError::LimitExceeded(format!(
            "entry name length {} exceeds {}",
            name.len(),
            LMNKP_MAX_NAME_BYTES
        )));
    }
    validate_archive_relative_path(name).map_err(|err| match err {
        PathGuardError::LengthExceeded { len, max } => {
            LmnkPackageError::LimitExceeded(format!("entry name length {len} exceeds {max}"))
        }
        other => LmnkPackageError::InvalidEntryName(format!("entry '{name}': {other}")),
    })
}

/// Enforces the **three-stage validation check** on every `.lmnkp` entry (both on pack and load):
/// 1. Extension check: rejects any `.lmnkl` entry name (case-insensitive).
/// 2. Binary flag check: inspects every entry bearing `"LMNK"` format signature regardless of
///    filename, rejecting `CONTAINER_FLAG_LOCAL` and malformed containers fail-closed.
/// 3. Source-spec check: validates every `.lmnk` entry fail-closed against non-UTF-8, syntax errors,
///    `local_only` / `.lmnkl` state bindings, and `RESTRICT_EPHEMERAL`.
fn validate_portable_package_entry(name: &str, payload: &[u8]) -> Result<(), LmnkPackageError> {
    let lower = name.to_ascii_lowercase();
    let forbidden_local_ext = format!(".{EXT_LOCAL_STATE}");
    if lower.ends_with(&forbidden_local_ext) {
        return Err(LmnkPackageError::LocalContamination(format!(
            "entry '{name}' uses forbidden local-only .{EXT_LOCAL_STATE} extension"
        )));
    }

    if payload.len() >= CONTAINER_SIGNATURE_BYTES.len()
        && payload.get(0..CONTAINER_SIGNATURE_BYTES.len())
            == Some(CONTAINER_SIGNATURE_BYTES.as_slice())
    {
        if let Ok(hdr) = ContainerHeader::from_le_bytes(payload)
            && (hdr.container_flags & CONTAINER_FLAG_LOCAL) != 0
        {
            return Err(LmnkPackageError::LocalContamination(format!(
                "entry '{name}' carries forbidden CONTAINER_FLAG_LOCAL"
            )));
        }
        match ContainerView::parse(payload) {
            Ok(view) => {
                if (view.header().container_flags & CONTAINER_FLAG_LOCAL) != 0 {
                    return Err(LmnkPackageError::LocalContamination(format!(
                        "entry '{name}' carries forbidden CONTAINER_FLAG_LOCAL"
                    )));
                }
            }
            Err(ContainerError::LocalContamination) => {
                return Err(LmnkPackageError::LocalContamination(format!(
                    "entry '{name}' rejected by core container local contamination gate"
                )));
            }
            Err(err) => {
                return Err(LmnkPackageError::MalformedArchive(format!(
                    "entry '{name}' has LMNK format signature but failed container verification: {err:?}"
                )));
            }
        }
    }

    let blueprint_ext = format!(".{EXT_BLUEPRINT}");
    if lower.ends_with(&blueprint_ext) {
        let src = std::str::from_utf8(payload).map_err(|_| {
            LmnkPackageError::MalformedArchive(format!("entry '{name}' is not valid UTF-8"))
        })?;
        let doc = parse_and_validate_lmnk(src).map_err(|e| {
            LmnkPackageError::MalformedArchive(format!(
                "entry '{name}' failed .{EXT_BLUEPRINT} spec validation: {e}"
            ))
        })?;
        if doc.has_ephemeral_elements() {
            return Err(LmnkPackageError::EphemeralPersistenceDenied(format!(
                "entry '{name}' contains ephemeral restriction"
            )));
        }
        if doc.has_local_elements() {
            return Err(LmnkPackageError::LocalContamination(format!(
                "entry '{name}' contains local_only space(s) or .lmnkl state path; detach local elements before packing"
            )));
        }
    }

    Ok(())
}

/// Formats a canonical deterministic JSON `manifest.json` without external serialization crates.
#[must_use]
pub fn format_manifest_json(
    public_base_crc32: u32,
    space_count: usize,
    resource_count: usize,
    hash_algorithm: HashAlgorithm,
    source_entry: &str,
) -> String {
    let escaped_source = escape_json_str(source_entry);
    format!(
        concat!(
            "{{\n",
            "  \"format\": \"lmnkp\",\n",
            "  \"format_version\": 2,\n",
            "  \"schema\": \"v0.7.0\",\n",
            "  \"public_base_crc32\": \"0x{pcrc:08x}\",\n",
            "  \"space_count\": {spaces},\n",
            "  \"resource_count\": {resources},\n",
            "  \"hash_algorithm\": \"{algo}\",\n",
            "  \"source_entry\": \"{source}\"\n",
            "}}\n"
        ),
        pcrc = public_base_crc32,
        spaces = space_count,
        resources = resource_count,
        algo = hash_algorithm,
        source = escaped_source,
    )
}

fn escape_json_str(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

#[derive(Debug, Clone)]
struct PendingEntry {
    name: String,
    payload: Vec<u8>,
    align_64: bool,
}

/// Deterministic PKZIP-2.0 Store-only (Method 0) `.lmnkp` package builder with 64B alignment and
/// triple hard-reject validation.
#[derive(Debug, Default, Clone)]
pub struct LmnkPackageBuilder {
    entries: Vec<PendingEntry>,
    seen_names: HashSet<String>,
    accumulated_bytes: usize,
}

impl LmnkPackageBuilder {
    /// Creates an empty [`LmnkPackageBuilder`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a raw entry, optionally padding its Local File Header extra header so the payload
    /// starts at an exact multiple of `64` bytes from byte `0` of the `.lmnkp` archive.
    ///
    /// # Errors
    /// Returns [`LmnkPackageError`] on invalid/duplicate names, capacity overflow, or validation-gate
    /// rejection (`.lmnkl`, `CONTAINER_FLAG_LOCAL`, or `.lmnk` `local_only`/`ephemeral`).
    pub fn add_entry(
        &mut self,
        name: impl Into<String>,
        payload: Vec<u8>,
        align_64: bool,
    ) -> Result<&mut Self, LmnkPackageError> {
        let name = name.into();
        validate_package_entry_name(&name)?;
        validate_portable_package_entry(&name, &payload)?;
        if self.entries.len() >= LMNKP_MAX_ENTRIES {
            return Err(LmnkPackageError::LimitExceeded(format!(
                "entry count exceeds maximum {LMNKP_MAX_ENTRIES}"
            )));
        }
        if payload.len() > LMNKP_MAX_PACKAGE_BYTES {
            return Err(LmnkPackageError::LimitExceeded(format!(
                "entry '{name}' payload ({} B) exceeds maximum {LMNKP_MAX_PACKAGE_BYTES}",
                payload.len()
            )));
        }
        let entry_wire_bytes = PKZIP_LFH_FIXED_BYTES
            .checked_add(PKZIP_CD_FIXED_BYTES)
            .and_then(|v| v.checked_add(name.len()))
            .and_then(|v| v.checked_add(name.len()))
            .and_then(|v| v.checked_add(payload.len()))
            .ok_or_else(|| {
                LmnkPackageError::LimitExceeded("archive wire size overflow".to_string())
            })?;
        let projected_total = self
            .accumulated_bytes
            .checked_add(entry_wire_bytes)
            .and_then(|v| v.checked_add(PKZIP_EOCD_FIXED_BYTES))
            .ok_or_else(|| {
                LmnkPackageError::LimitExceeded("archive wire size overflow".to_string())
            })?;
        if projected_total > LMNKP_MAX_PACKAGE_BYTES {
            return Err(LmnkPackageError::LimitExceeded(format!(
                "cumulative package size ({projected_total} B) exceeds maximum {LMNKP_MAX_PACKAGE_BYTES}"
            )));
        }
        let canonical = name.to_ascii_lowercase();
        if !self.seen_names.insert(canonical) {
            return Err(LmnkPackageError::InvalidEntryName(format!(
                "duplicate entry '{name}' (case-insensitive collision)"
            )));
        }
        self.accumulated_bytes += entry_wire_bytes;
        self.entries.push(PendingEntry {
            name,
            payload,
            align_64,
        });
        Ok(self)
    }

    /// Adds the canonical `manifest.json` entry (`align_64 = false`).
    ///
    /// # Errors
    /// Propagates validation or capacity errors from [`Self::add_entry`].
    pub fn add_manifest_json(
        &mut self,
        manifest_json: impl Into<String>,
    ) -> Result<&mut Self, LmnkPackageError> {
        self.add_entry(
            LMNKP_ENTRY_MANIFEST,
            manifest_json.into().into_bytes(),
            false,
        )
    }

    /// Adds the canonical portable `source.lmnk` entry (`align_64 = false`).
    ///
    /// # Errors
    /// Propagates validation or capacity errors from [`Self::add_entry`].
    pub fn add_source_lmnk(
        &mut self,
        source_bytes: Vec<u8>,
    ) -> Result<&mut Self, LmnkPackageError> {
        self.add_entry(LMNKP_ENTRY_SOURCE, source_bytes, false)
    }

    /// Adds a 64B-aligned sealed immutable resource container (`resources/<name>.bin`).
    ///
    /// # Errors
    /// Propagates validation or capacity errors from [`Self::add_entry`].
    pub fn add_immutable_resource_container(
        &mut self,
        resource_name: &str,
        container_bytes: Vec<u8>,
    ) -> Result<&mut Self, LmnkPackageError> {
        let entry_name = format!("{LMNKP_RESOURCE_PREFIX}{resource_name}.bin");
        self.add_entry(entry_name, container_bytes, true)
    }

    /// Returns the remaining raw byte budget available before hitting `LMNKP_MAX_PACKAGE_BYTES`.
    fn remaining_payload_budget(&self) -> usize {
        LMNKP_MAX_PACKAGE_BYTES
            .saturating_sub(self.accumulated_bytes)
            .saturating_sub(PKZIP_EOCD_FIXED_BYTES)
    }

    /// Builds an unsigned Store-only `.lmnkp` byte buffer without integrity entries.
    ///
    /// # Errors
    /// Returns [`LmnkPackageError`] on size/alignment overflow.
    pub fn build(&self) -> Result<Vec<u8>, LmnkPackageError> {
        self.build_from_slices(&self.entries, &[])
    }

    /// Builds a cryptographically sealed `.lmnkp` byte buffer with either `integrity.sha256` or
    /// `integrity.blake3` plus optional algorithm-bound `signature.ed25519`.
    ///
    /// # Errors
    /// Returns [`LmnkPackageError`] on duplicate integrity entries or size/alignment overflow.
    pub fn build_sealed(
        &self,
        hash_algo: HashAlgorithm,
        signing_key: Option<&SigningKeyPair>,
    ) -> Result<Vec<u8>, LmnkPackageError> {
        for forbidden in [
            ARCHIVE_ENTRY_SHA256,
            ARCHIVE_ENTRY_BLAKE3,
            ARCHIVE_ENTRY_SIGNATURE,
        ] {
            if self.seen_names.contains(forbidden) {
                return Err(LmnkPackageError::InvalidEntryName(format!(
                    "integrity entry '{forbidden}' must be generated by build_sealed"
                )));
            }
        }
        let extra_entries = 1usize + usize::from(signing_key.is_some());
        if self.entries.len() + extra_entries > LMNKP_MAX_ENTRIES {
            return Err(LmnkPackageError::LimitExceeded(format!(
                "entry count with integrity metadata exceeds {LMNKP_MAX_ENTRIES}"
            )));
        }

        let refs: Vec<(&str, &[u8])> = self
            .entries
            .iter()
            .map(|e| (e.name.as_str(), e.payload.as_slice()))
            .collect();
        let digest = compute_archive_entries_digest(hash_algo, &refs);

        let mut extra = Vec::with_capacity(extra_entries);
        extra.push(PendingEntry {
            name: hash_algo.archive_entry_name().to_string(),
            payload: digest.to_vec(),
            align_64: false,
        });
        if let Some(kp) = signing_key {
            let sig = kp.sign_archive_digest(hash_algo, &digest);
            extra.push(PendingEntry {
                name: ARCHIVE_ENTRY_SIGNATURE.to_string(),
                payload: sig.to_vec(),
                align_64: false,
            });
        }
        self.build_from_slices(&self.entries, &extra)
    }

    fn build_from_slices(
        &self,
        primary: &[PendingEntry],
        extra: &[PendingEntry],
    ) -> Result<Vec<u8>, LmnkPackageError> {
        struct BuiltRecord<'a> {
            name: &'a str,
            flags: u16,
            crc32: u32,
            size_u32: u32,
            lfh_offset: u32,
        }

        let mut out = Vec::new();
        let mut records = Vec::with_capacity(primary.len() + extra.len());

        for entry in primary.iter().chain(extra.iter()) {
            let lfh_offset = out.len();
            let lfh_offset_u32 = u32::try_from(lfh_offset).map_err(|_| {
                LmnkPackageError::LimitExceeded("LFH offset exceeds u32".to_string())
            })?;
            let name_bytes = entry.name.as_bytes();
            let name_len_u16 = u16::try_from(name_bytes.len()).map_err(|_| {
                LmnkPackageError::LimitExceeded("entry name exceeds u16".to_string())
            })?;
            let size_u32 = u32::try_from(entry.payload.len()).map_err(|_| {
                LmnkPackageError::LimitExceeded("entry payload exceeds u32".to_string())
            })?;
            let crc32 = compute_crc32_ieee(&entry.payload);
            let flags = PKZIP_FLAG_UTF8;

            let lfh_base_end = lfh_offset
                .checked_add(PKZIP_LFH_FIXED_BYTES)
                .and_then(|v| v.checked_add(name_bytes.len()))
                .ok_or_else(|| LmnkPackageError::LimitExceeded("LFH size overflow".to_string()))?;

            let extra_total = if entry.align_64 {
                let rem = lfh_base_end & 63;
                if rem == 0 {
                    0usize
                } else {
                    let needed = 64 - rem;
                    if needed < 4 { needed + 64 } else { needed }
                }
            } else {
                0usize
            };

            let extra_len_u16 = u16::try_from(extra_total).map_err(|_| {
                LmnkPackageError::AlignmentViolation("extra header length exceeds u16".to_string())
            })?;

            let projected_end = lfh_base_end
                .checked_add(extra_total)
                .and_then(|v| v.checked_add(entry.payload.len()))
                .ok_or_else(|| {
                    LmnkPackageError::LimitExceeded("archive size overflow".to_string())
                })?;
            if projected_end > LMNKP_MAX_PACKAGE_BYTES {
                return Err(LmnkPackageError::LimitExceeded(format!(
                    "package payload length {projected_end} exceeds {LMNKP_MAX_PACKAGE_BYTES}"
                )));
            }

            // Local File Header (30 bytes)
            out.extend_from_slice(&PKZIP_LOCAL_HEADER_SIG.to_le_bytes());
            out.extend_from_slice(&PKZIP_VERSION_NEEDED.to_le_bytes());
            out.extend_from_slice(&flags.to_le_bytes());
            out.extend_from_slice(&PKZIP_METHOD_STORE.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&crc32.to_le_bytes());
            out.extend_from_slice(&size_u32.to_le_bytes());
            out.extend_from_slice(&size_u32.to_le_bytes());
            out.extend_from_slice(&name_len_u16.to_le_bytes());
            out.extend_from_slice(&extra_len_u16.to_le_bytes());
            out.extend_from_slice(name_bytes);

            if extra_total > 0 {
                let data_size = extra_total.checked_sub(4).ok_or_else(|| {
                    LmnkPackageError::AlignmentViolation(
                        "extra_total unexpectedly < 4 for 64B alignment".to_string(),
                    )
                })?;
                let data_size_u16 = u16::try_from(data_size).map_err(|_| {
                    LmnkPackageError::AlignmentViolation("extra data_size exceeds u16".to_string())
                })?;
                out.extend_from_slice(&LMNKP_ALIGN_EXTRA_HEADER_ID.to_le_bytes());
                out.extend_from_slice(&data_size_u16.to_le_bytes());
                out.resize(out.len() + data_size, 0);
            }

            let data_offset = out.len();
            if entry.align_64 && (data_offset & 63) != 0 {
                return Err(LmnkPackageError::AlignmentViolation(format!(
                    "internal 64B alignment error for '{}' at offset {data_offset}",
                    entry.name
                )));
            }
            out.extend_from_slice(&entry.payload);

            records.push(BuiltRecord {
                name: entry.name.as_str(),
                flags,
                crc32,
                size_u32,
                lfh_offset: lfh_offset_u32,
            });
        }

        let cd_offset = out.len();
        let cd_offset_u32 = u32::try_from(cd_offset)
            .map_err(|_| LmnkPackageError::LimitExceeded("CD offset exceeds u32".to_string()))?;

        for rec in &records {
            let name_bytes = rec.name.as_bytes();
            let name_len_u16 = u16::try_from(name_bytes.len()).map_err(|_| {
                LmnkPackageError::LimitExceeded("CD entry name exceeds u16".to_string())
            })?;
            out.extend_from_slice(&PKZIP_CENTRAL_HEADER_SIG.to_le_bytes());
            out.extend_from_slice(&PKZIP_VERSION_MADE_BY.to_le_bytes());
            out.extend_from_slice(&PKZIP_VERSION_NEEDED.to_le_bytes());
            out.extend_from_slice(&rec.flags.to_le_bytes());
            out.extend_from_slice(&PKZIP_METHOD_STORE.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&rec.crc32.to_le_bytes());
            out.extend_from_slice(&rec.size_u32.to_le_bytes());
            out.extend_from_slice(&rec.size_u32.to_le_bytes());
            out.extend_from_slice(&name_len_u16.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&0_u32.to_le_bytes());
            out.extend_from_slice(&rec.lfh_offset.to_le_bytes());
            out.extend_from_slice(name_bytes);
        }

        let cd_size = out.len() - cd_offset;
        let cd_size_u32 = u32::try_from(cd_size)
            .map_err(|_| LmnkPackageError::LimitExceeded("CD size exceeds u32".to_string()))?;
        let count_u16 = u16::try_from(records.len())
            .map_err(|_| LmnkPackageError::LimitExceeded("entry count exceeds u16".to_string()))?;

        // End of Central Directory (22 bytes, comment length = 0)
        out.extend_from_slice(&PKZIP_EOCD_SIG.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&count_u16.to_le_bytes());
        out.extend_from_slice(&count_u16.to_le_bytes());
        out.extend_from_slice(&cd_size_u32.to_le_bytes());
        out.extend_from_slice(&cd_offset_u32.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());

        if out.len() > LMNKP_MAX_PACKAGE_BYTES {
            return Err(LmnkPackageError::LimitExceeded(format!(
                "built package length {} exceeds {LMNKP_MAX_PACKAGE_BYTES}",
                out.len()
            )));
        }

        Ok(out)
    }
}

/// Verified metadata descriptor for one Store-only entry inside a parsed `.lmnkp` package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LmnkPackageEntry {
    /// Sanitized POSIX relative entry name.
    pub name: String,
    /// Exact byte offset of the entry payload from byte `0` of the `.lmnkp` buffer.
    pub data_offset: usize,
    /// Exact byte length of the uncompressed payload.
    pub data_len: usize,
    /// Verified IEEE 802.3 CRC32 of the payload.
    pub crc32: u32,
}

/// Owned, bounds-checked `.lmnkp` package verified against PKZIP framing and triple hard-reject.
#[derive(Debug, Clone)]
pub struct LmnkPackageOwned {
    bytes: Vec<u8>,
    entries: Vec<LmnkPackageEntry>,
}

impl LmnkPackageOwned {
    /// Reads an untrusted `.lmnkp` file into a bounded owned buffer (`Read::take`, never `mmap`)
    /// and validates its PKZIP framing and triple hard-reject rules.
    ///
    /// # Errors
    /// Returns [`LmnkPackageError`] on path guard rejection, I/O error, size overflow, framing
    /// corruption, or local/ephemeral contamination.
    pub fn load_from_path(path: &Path) -> Result<Self, LmnkPackageError> {
        validate_local_output_path(path)?;
        let file = File::open(path).map_err(|e| LmnkPackageError::Io(e.to_string()))?;
        let mut buf = Vec::new();
        file.take((LMNKP_MAX_PACKAGE_BYTES as u64) + 1)
            .read_to_end(&mut buf)
            .map_err(|e| LmnkPackageError::Io(e.to_string()))?;
        if buf.len() > LMNKP_MAX_PACKAGE_BYTES {
            return Err(LmnkPackageError::LimitExceeded(format!(
                "file '{}' exceeds maximum package ceiling ({LMNKP_MAX_PACKAGE_BYTES} B)",
                path.display()
            )));
        }
        Self::from_bytes(buf)
    }

    /// Parses and validates an owned `.lmnkp` byte buffer fail-closed.
    ///
    /// # Errors
    /// Returns [`LmnkPackageError`] on any framing, CRC32, span, or triple hard-reject violation.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, LmnkPackageError> {
        let entries = parse_and_validate_zip_bytes(&bytes)?;
        Ok(Self { bytes, entries })
    }

    /// Returns all parsed entries in archive order.
    #[must_use]
    pub fn entries(&self) -> &[LmnkPackageEntry] {
        &self.entries
    }

    /// Borrows the raw payload slice for `name`, if present.
    #[must_use]
    pub fn entry_bytes(&self, name: &str) -> Option<&[u8]> {
        let entry = self.entries.iter().find(|e| e.name == name)?;
        self.bytes
            .get(entry.data_offset..entry.data_offset + entry.data_len)
    }

    /// Verifies cryptographic archive integrity (`integrity.sha256` or `integrity.blake3` +
    /// optional `signature.ed25519`) under `policy`.
    ///
    /// # Errors
    /// Returns [`LmnkPackageError::Integrity`] if digest or signature verification fails.
    pub fn verify_integrity(
        &self,
        policy: &IntegrityPolicy,
    ) -> Result<IntegrityReport, LmnkPackageError> {
        let mut pairs: Vec<(&str, &[u8])> = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            let payload = self
                .bytes
                .get(entry.data_offset..entry.data_offset + entry.data_len)
                .ok_or_else(|| {
                    LmnkPackageError::SpanViolation(format!("entry '{}' out of bounds", entry.name))
                })?;
            pairs.push((entry.name.as_str(), payload));
        }
        Ok(verify_archive_entries_integrity(&pairs, policy)?)
    }
}

/// Verified `.lmnkp` package together with its cryptographic [`IntegrityReport`] and parsed
/// portable [`SpecDocument`].
#[derive(Debug, Clone)]
pub struct VerifiedPackage {
    /// Verified owned package archive.
    pub archive: LmnkPackageOwned,
    /// Cryptographic digest and Ed25519 verification report.
    pub integrity: IntegrityReport,
    /// Parsed and validated portable structure-only `.lmnk` document from `source.lmnk`.
    pub document: SpecDocument,
}

impl VerifiedPackage {
    /// Rebuilds the [`AtlasBlueprint`] and immutable [`TopologyAtlas`] directly from the verified
    /// portable `source.lmnk` inside this `.lmnkp` package.
    ///
    /// # Errors
    /// Returns [`SpecCompileError`] if compilation or `TopologyAtlas` verification fails.
    pub fn rebuild_atlas(
        &self,
        default_bounds: [PhysicalBoundSpec; HOST_BOUND_AXES],
        default_residual: ResidualPolicy,
    ) -> Result<(AtlasBlueprint, Arc<TopologyAtlas>), SpecCompileError> {
        let blueprint = compile_spec_to_blueprint(
            &self.document,
            LMNKP_ENTRY_SOURCE,
            default_bounds,
            default_residual,
        )?;
        let atlas = TopologyAtlas::from_blueprint(&blueprint)?;
        Ok((blueprint, atlas))
    }

    /// Extracts and verifies the raw payload bytes of a sealed immutable resource container
    /// (`resources/<resource_name>.bin`) using `policy`.
    ///
    /// # Errors
    /// Returns [`LmnkPackageError`] if the resource container is missing, misaligned, fails
    /// cryptographic verification, or lacks `CONTAINER_FLAG_IMMUTABLE`.
    pub fn extract_immutable_resource(
        &self,
        resource_name: &str,
        policy: &IntegrityPolicy,
    ) -> Result<&[u8], LmnkPackageError> {
        let entry_name = format!("{LMNKP_RESOURCE_PREFIX}{resource_name}.bin");
        let entry = self
            .archive
            .entries()
            .iter()
            .find(|e| e.name == entry_name)
            .ok_or_else(|| {
                LmnkPackageError::MalformedArchive(format!(
                    "missing sealed immutable resource entry '{entry_name}'"
                ))
            })?;
        if (entry.data_offset & 63) != 0 {
            return Err(LmnkPackageError::AlignmentViolation(format!(
                "immutable resource '{entry_name}' offset {} is not 64B-aligned",
                entry.data_offset
            )));
        }
        let container_bytes = self
            .archive
            .entry_bytes(&entry_name)
            .ok_or_else(|| LmnkPackageError::SpanViolation(entry_name.clone()))?;
        let _rep = verify_container_integrity(container_bytes, policy)?;
        let view = ContainerView::parse(container_bytes).map_err(|e| {
            LmnkPackageError::MalformedArchive(format!(
                "resource container '{entry_name}' parse error: {e:?}"
            ))
        })?;
        let flags = view.header().container_flags;
        if (flags & CONTAINER_FLAG_LOCAL) != 0 {
            return Err(LmnkPackageError::LocalContamination(format!(
                "resource container '{entry_name}' unexpectedly carries CONTAINER_FLAG_LOCAL"
            )));
        }
        if (flags & CONTAINER_FLAG_IMMUTABLE) == 0 {
            return Err(LmnkPackageError::MalformedArchive(format!(
                "resource container '{entry_name}' missing CONTAINER_FLAG_IMMUTABLE"
            )));
        }
        view.find_section(SECTION_KIND_IMMUTABLE_ASSET)
            .map(|(_, payload)| payload)
            .ok_or_else(|| {
                LmnkPackageError::MalformedArchive(format!(
                    "resource container '{entry_name}' missing SECTION_KIND_IMMUTABLE_ASSET"
                ))
            })
    }
}

/// High-level packer turning a `.lmnk` blueprint + referenced immutable resources into a sealed,
/// 64B-aligned `.lmnkp` distribution package.
///
/// - When `detach_local == false`, any `local_only` space or `.lmnkl` state path is **hard-rejected**
///   with [`LmnkPackageError::LocalContamination`].
/// - When `detach_local == true`, `local_only` subtrees and `.lmnkl` paths are cleanly stripped via
///   [`SpecDocument::detach_local`], preserving [`TopologyAtlas::public_base_crc32`] bit-for-bit.
/// - Every referenced `resource` under `asset_root` is confined via `path_guard`, verified against
///   its declared `sha256` or `blake3` digest, and wrapped into a 64B-aligned `LMNK` container
///   (`CONTAINER_FLAG_PORTABLE_PACKAGE | CONTAINER_FLAG_IMMUTABLE`).
///
/// # Errors
/// Returns [`LmnkPackageError`] on `.lmnk` spec or Atlas error, local/ephemeral contamination, missing or
/// mismatched resource digest, or I/O/alignment error.
pub fn pack_lmnk_to_lmnkp(
    spec_src: &str,
    asset_root: Option<&Path>,
    detach_local: bool,
    hash_algo: HashAlgorithm,
    signing_key: Option<&SigningKeyPair>,
) -> Result<Vec<u8>, LmnkPackageError> {
    let raw_doc = parse_and_validate_lmnk(spec_src).map_err(SpecCompileError::from)?;
    if raw_doc.has_ephemeral_elements() {
        return Err(LmnkPackageError::EphemeralPersistenceDenied(
            "source .lmnk contains ephemeral restriction".to_string(),
        ));
    }
    if !detach_local && raw_doc.has_local_elements() {
        return Err(LmnkPackageError::LocalContamination(
            "source .lmnk contains local_only space(s) or .lmnkl state path; \
             pass detach_local = true to strip local subtrees"
                .to_string(),
        ));
    }

    let portable_doc = if detach_local {
        raw_doc.detach_local()
    } else {
        raw_doc
    };
    if portable_doc.spaces.is_empty() {
        return Err(LmnkPackageError::LocalContamination(
            "no portable spaces remain after detaching local_only subtrees".to_string(),
        ));
    }

    // Compile and statically audit the portable blueprint through TopologyAtlas SSOT.
    let bp = compile_spec_to_blueprint(
        &portable_doc,
        LMNKP_ENTRY_SOURCE,
        default_host_bounds(),
        default_host_residual(),
    )?;
    let atlas = TopologyAtlas::from_blueprint(&bp).map_err(SpecCompileError::from)?;

    let canonical_lmnk = portable_doc.render_canonical();
    let manifest = format_manifest_json(
        atlas.public_base_crc32(),
        atlas.len(),
        portable_doc.resources.len(),
        hash_algo,
        LMNKP_ENTRY_SOURCE,
    );

    let mut builder = LmnkPackageBuilder::new();
    builder.add_manifest_json(manifest)?;
    builder.add_source_lmnk(canonical_lmnk.into_bytes())?;

    // Absorb and verify every content-addressed immutable resource declared by portable spaces.
    for res in &portable_doc.resources {
        let root = asset_root.ok_or_else(|| {
            LmnkPackageError::Io(format!(
                "resource '{}' requires asset_root directory to read '{}'",
                res.name, res.path
            ))
        })?;
        let safe_path = validate_confined_relative_path(root, &res.path)?;
        let file = File::open(&safe_path).map_err(|e| {
            LmnkPackageError::Io(format!(
                "cannot open resource '{}' at '{}': {e}",
                res.name, res.path
            ))
        })?;
        let remaining_budget = builder.remaining_payload_budget();
        let read_cap = (remaining_budget as u64).saturating_add(1);
        let mut raw_bytes = Vec::new();
        file.take(read_cap)
            .read_to_end(&mut raw_bytes)
            .map_err(|e| LmnkPackageError::Io(e.to_string()))?;
        if raw_bytes.len() > remaining_budget {
            return Err(LmnkPackageError::LimitExceeded(format!(
                "resource '{}' exceeds remaining package byte cap ({remaining_budget} B)",
                res.name
            )));
        }

        let (res_algo, expected_hex) = match &res.digest {
            SpecHash::Sha256(h) => (HashAlgorithm::Sha256, h.as_str()),
            SpecHash::Blake3(h) => (HashAlgorithm::Blake3, h.as_str()),
        };
        let expected_bytes = parse_hex_digest(expected_hex)?;
        let actual_bytes = compute_digest_bytes(res_algo, &raw_bytes);
        if actual_bytes != expected_bytes {
            return Err(LmnkPackageError::ResourceDigestMismatch {
                name: res.name.clone(),
                expected: expected_hex.to_string(),
                actual: digest_to_hex(&actual_bytes),
            });
        }

        let sec = SectionInput {
            kind: SECTION_KIND_IMMUTABLE_ASSET,
            flags: 0,
            payload: &raw_bytes,
        };
        let container_bytes = seal_container_sections_with_hash(
            hash_algo,
            CONTAINER_FLAG_PORTABLE_PACKAGE | CONTAINER_FLAG_IMMUTABLE,
            atlas.public_base_crc32(),
            WallClockSec::ZERO,
            &[sec],
            signing_key,
        )?;
        builder.add_immutable_resource_container(&res.name, container_bytes)?;
    }

    builder.build_sealed(hash_algo, signing_key)
}

/// Verifies an untrusted `.lmnkp` byte buffer fail-closed:
/// 1. Validates PKZIP Store-only framing, CRC32, spans, path guard, and three-stage validation.
/// 2. Verifies archive-wide SHA-256 or BLAKE3 digest + Ed25519 signature under `policy`.
/// 3. Parses `source.lmnk`, confirms every declared `resource` has a 64B-aligned verified
///    `CONTAINER_FLAG_IMMUTABLE` container whose inner payload matches its declared digest.
///
/// # Errors
/// Returns [`LmnkPackageError`] on any framing, validation-gate, integrity, resource, or `.lmnk`
/// spec failure.
pub fn verify_lmnkp(
    bytes: Vec<u8>,
    policy: &IntegrityPolicy,
) -> Result<VerifiedPackage, LmnkPackageError> {
    let archive = LmnkPackageOwned::from_bytes(bytes)?;
    let integrity = archive.verify_integrity(policy)?;

    let manifest_bytes = archive.entry_bytes(LMNKP_ENTRY_MANIFEST).ok_or_else(|| {
        LmnkPackageError::MalformedArchive(format!(
            "missing required entry '{LMNKP_ENTRY_MANIFEST}'"
        ))
    })?;
    let manifest_str = std::str::from_utf8(manifest_bytes).map_err(|_| {
        LmnkPackageError::MalformedArchive(format!("'{LMNKP_ENTRY_MANIFEST}' is not valid UTF-8"))
    })?;
    if !manifest_str.trim_start().starts_with('{') || !manifest_str.trim_end().ends_with('}') {
        return Err(LmnkPackageError::MalformedArchive(format!(
            "'{LMNKP_ENTRY_MANIFEST}' is not a valid JSON object"
        )));
    }

    let src_bytes = archive.entry_bytes(LMNKP_ENTRY_SOURCE).ok_or_else(|| {
        LmnkPackageError::MalformedArchive(format!("missing required entry '{LMNKP_ENTRY_SOURCE}'"))
    })?;
    let src_str = std::str::from_utf8(src_bytes).map_err(|_| {
        LmnkPackageError::MalformedArchive(format!("'{LMNKP_ENTRY_SOURCE}' is not valid UTF-8"))
    })?;
    let document = parse_and_validate_lmnk(src_str).map_err(SpecCompileError::from)?;
    if document.has_local_elements() {
        return Err(LmnkPackageError::LocalContamination(
            "verified package source.lmnk still contains local elements".to_string(),
        ));
    }
    if document.has_ephemeral_elements() {
        return Err(LmnkPackageError::EphemeralPersistenceDenied(
            "verified package source.lmnk contains ephemeral restriction".to_string(),
        ));
    }

    let verified = VerifiedPackage {
        archive,
        integrity,
        document,
    };

    // Run full TopologyAtlas compilation and static DAG/taint audit inside `verify_lmnkp` so
    // direct library callers reject cyclic parents and indirect egress hazards fail-closed.
    let _ = verified.rebuild_atlas(default_host_bounds(), default_host_residual())?;

    // Verify every immutable resource container embedded for the portable document.
    for res in &verified.document.resources {
        let payload = verified.extract_immutable_resource(&res.name, policy)?;
        let (res_algo, expected_hex) = match &res.digest {
            SpecHash::Sha256(h) => (HashAlgorithm::Sha256, h.as_str()),
            SpecHash::Blake3(h) => (HashAlgorithm::Blake3, h.as_str()),
        };
        let expected_bytes = parse_hex_digest(expected_hex)?;
        let actual_bytes = compute_digest_bytes(res_algo, payload);
        if actual_bytes != expected_bytes {
            return Err(LmnkPackageError::ResourceDigestMismatch {
                name: res.name.clone(),
                expected: expected_hex.to_string(),
                actual: digest_to_hex(&actual_bytes),
            });
        }
    }

    Ok(verified)
}

static LMNKP_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempPackageGuard {
    path: PathBuf,
    armed: bool,
}

impl TempPackageGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempPackageGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Atomically writes a serialized `.lmnkp` package to `output` with syntax validation,
/// symlink/reparse rejection, sibling temp-file `sync_all`, and retry-backed atomic rename.
///
/// # Errors
/// Returns [`LmnkPackageError`] on invalid path syntax, symlink/reparse targets, or I/O failure.
pub fn write_lmnkp_file_atomic(output: &Path, pkg_bytes: &[u8]) -> Result<(), LmnkPackageError> {
    validate_local_output_path(output)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let default_label = format!("package.{EXT_PACKAGE}");
    let label = output
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(&default_label);
    if parent != Path::new(".") {
        std::fs::create_dir_all(parent).map_err(|e| {
            LmnkPackageError::Io(format!("cannot create '{}': {e}", parent.display()))
        })?;
    }
    reject_symlink_or_reparse_at(parent, "<parent>")?;
    reject_symlink_or_reparse_at(output, label)?;

    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos()) as u64;
    let mut created = None;
    for _ in 0..16 {
        let seq = LMNKP_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{label}.{pid}.{nanos:016x}.{seq}.tmp"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => {
                created = Some((tmp_path, file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(LmnkPackageError::Io(format!(
                    "cannot create temp file for '{}': {e}",
                    output.display()
                )));
            }
        }
    }
    let (tmp_path, mut file) = created.ok_or_else(|| {
        LmnkPackageError::Io(format!(
            "failed to allocate unique temp package next to '{}'",
            output.display()
        ))
    })?;
    let mut guard = TempPackageGuard::new(tmp_path.clone());
    file.write_all(pkg_bytes)
        .map_err(|e| LmnkPackageError::Io(format!("cannot write '{}': {e}", tmp_path.display())))?;
    file.sync_all()
        .map_err(|e| LmnkPackageError::Io(format!("cannot sync '{}': {e}", tmp_path.display())))?;
    drop(file);

    reject_symlink_or_reparse_at(output, label)?;
    crate::state_io::rename_with_retry(&tmp_path, output)
        .map_err(|e| LmnkPackageError::Io(format!("cannot rename '{}': {e}", output.display())))?;
    guard.disarm();
    Ok(())
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, LmnkPackageError> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| LmnkPackageError::MalformedArchive("u16 offset overflow".into()))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| LmnkPackageError::MalformedArchive("unexpected EOF reading u16".into()))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, LmnkPackageError> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| LmnkPackageError::MalformedArchive("u32 offset overflow".into()))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| LmnkPackageError::MalformedArchive("unexpected EOF reading u32".into()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Validates a Local File Header extra buffer strictly against the LiminiKa canonical alignment
/// format: either empty (`0 B`) or a single `LMNKP_ALIGN_EXTRA_HEADER_ID` (`0x4C4D`) record with
/// `data_size <= 63` and all zero padding bytes (eliminating unauthenticated metadata smuggling).
fn validate_lfh_extra_tlv(extra: &[u8]) -> Result<(), LmnkPackageError> {
    if extra.is_empty() {
        return Ok(());
    }
    let header_id = read_u16_le(extra, 0)?;
    let data_size = usize::from(read_u16_le(extra, 2)?);
    if header_id == PKZIP_ZIP64_EXTRA_ID {
        return Err(LmnkPackageError::UnsupportedFeature(
            "ZIP64 extra header is not supported".to_string(),
        ));
    }
    if header_id != LMNKP_ALIGN_EXTRA_HEADER_ID {
        return Err(LmnkPackageError::UnsupportedFeature(format!(
            "unsupported LFH extra header ID 0x{header_id:04X} (only 0x{LMNKP_ALIGN_EXTRA_HEADER_ID:04X} allowed)"
        )));
    }
    if data_size > 63 {
        return Err(LmnkPackageError::MalformedArchive(format!(
            "alignment extra record length {data_size} exceeds 63-byte 64B-pad ceiling"
        )));
    }
    let expected_len = 4 + data_size;
    if extra.len() != expected_len {
        return Err(LmnkPackageError::MalformedArchive(
            "unexpected trailing or multiple extra TLV records in LFH".to_string(),
        ));
    }
    if extra[4..expected_len].iter().any(|&b| b != 0) {
        return Err(LmnkPackageError::MalformedArchive(
            "non-zero padding byte inside LFH alignment extra record".to_string(),
        ));
    }
    Ok(())
}

fn parse_and_validate_zip_bytes(bytes: &[u8]) -> Result<Vec<LmnkPackageEntry>, LmnkPackageError> {
    if bytes.len() > LMNKP_MAX_PACKAGE_BYTES {
        return Err(LmnkPackageError::LimitExceeded(format!(
            "package length {} exceeds {LMNKP_MAX_PACKAGE_BYTES}",
            bytes.len()
        )));
    }
    if bytes.len() < PKZIP_EOCD_FIXED_BYTES {
        return Err(LmnkPackageError::MalformedArchive(
            "archive shorter than 22-byte EOCD".to_string(),
        ));
    }

    // Strict zero-comment EOCD pinned at exact end of archive (blocks trailing polyglot bytes).
    let eocd_off = bytes.len() - PKZIP_EOCD_FIXED_BYTES;
    if read_u32_le(bytes, eocd_off)? != PKZIP_EOCD_SIG {
        return Err(LmnkPackageError::MalformedArchive(
            "missing EOCD signature at archive end (trailing polyglot bytes or ZIP comment denied)"
                .to_string(),
        ));
    }
    let disk_num = read_u16_le(bytes, eocd_off + 4)?;
    let cd_disk = read_u16_le(bytes, eocd_off + 6)?;
    let disk_entries = read_u16_le(bytes, eocd_off + 8)?;
    let total_entries = read_u16_le(bytes, eocd_off + 10)?;
    let cd_size = read_u32_le(bytes, eocd_off + 12)?;
    let cd_offset = read_u32_le(bytes, eocd_off + 16)?;
    let comment_len = read_u16_le(bytes, eocd_off + 20)?;

    if disk_num != 0 || cd_disk != 0 || disk_entries != total_entries {
        return Err(LmnkPackageError::UnsupportedFeature(
            "multi-disk ZIP archives are not supported".to_string(),
        ));
    }
    if comment_len != 0 {
        return Err(LmnkPackageError::UnsupportedFeature(
            "non-zero EOCD comment is rejected".to_string(),
        ));
    }
    if total_entries == u16::MAX || cd_size == u32::MAX || cd_offset == u32::MAX {
        return Err(LmnkPackageError::UnsupportedFeature(
            "ZIP64 sentinel values are not supported".to_string(),
        ));
    }
    let entry_count = usize::from(total_entries);
    if entry_count > LMNKP_MAX_ENTRIES {
        return Err(LmnkPackageError::LimitExceeded(format!(
            "archive entry count {entry_count} exceeds {LMNKP_MAX_ENTRIES}"
        )));
    }

    let cd_start = cd_offset as usize;
    let cd_len = cd_size as usize;
    let cd_end = cd_start
        .checked_add(cd_len)
        .ok_or_else(|| LmnkPackageError::SpanViolation("CD span overflow".into()))?;
    if cd_end != eocd_off {
        return Err(LmnkPackageError::SpanViolation(format!(
            "CD end ({cd_end}) does not meet EOCD start ({eocd_off})"
        )));
    }

    let mut pos = cd_start;
    let mut seen = HashSet::with_capacity(entry_count);
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(entry_count);
    let mut entries = Vec::with_capacity(entry_count);

    for _ in 0..entry_count {
        if pos + PKZIP_CD_FIXED_BYTES > cd_end {
            return Err(LmnkPackageError::MalformedArchive(
                "truncated Central Directory Header".to_string(),
            ));
        }
        if read_u32_le(bytes, pos)? != PKZIP_CENTRAL_HEADER_SIG {
            return Err(LmnkPackageError::MalformedArchive(
                "invalid Central Directory Header signature".to_string(),
            ));
        }
        let cd_version_made_by = read_u16_le(bytes, pos + 4)?;
        let cd_version_needed = read_u16_le(bytes, pos + 6)?;
        let cd_flags = read_u16_le(bytes, pos + 8)?;
        let cd_method = read_u16_le(bytes, pos + 10)?;
        let cd_mod_time = read_u16_le(bytes, pos + 12)?;
        let cd_mod_date = read_u16_le(bytes, pos + 14)?;
        let cd_crc32 = read_u32_le(bytes, pos + 16)?;
        let cd_comp_size = read_u32_le(bytes, pos + 20)?;
        let cd_uncomp_size = read_u32_le(bytes, pos + 24)?;
        let cd_name_len = usize::from(read_u16_le(bytes, pos + 28)?);
        let cd_extra_len = usize::from(read_u16_le(bytes, pos + 30)?);
        let cd_comment_len = usize::from(read_u16_le(bytes, pos + 32)?);
        let cd_disk_start = read_u16_le(bytes, pos + 34)?;
        let cd_internal_attr = read_u16_le(bytes, pos + 36)?;
        let cd_external_attr = read_u32_le(bytes, pos + 38)?;
        let lfh_offset = read_u32_le(bytes, pos + 42)? as usize;

        if cd_disk_start != 0 || cd_comment_len != 0 || cd_extra_len != 0 {
            return Err(LmnkPackageError::UnsupportedFeature(
                "multi-disk, per-entry comments, or Central Directory extra records are rejected"
                    .to_string(),
            ));
        }
        if cd_version_made_by != PKZIP_VERSION_MADE_BY
            || cd_version_needed != PKZIP_VERSION_NEEDED
            || cd_internal_attr != 0
            || cd_external_attr != 0
        {
            return Err(LmnkPackageError::UnsupportedFeature(
                "non-canonical PKZIP version_made_by, version_needed, or file attributes are \
                 rejected"
                    .to_string(),
            ));
        }
        if cd_method != PKZIP_METHOD_STORE {
            return Err(LmnkPackageError::UnsupportedFeature(format!(
                "compression method {cd_method} rejected (Store-only 0 required)"
            )));
        }
        if (cd_flags & !PKZIP_FLAG_UTF8) != 0 {
            return Err(LmnkPackageError::UnsupportedFeature(format!(
                "unsupported ZIP flags 0x{cd_flags:04x} (only UTF-8 0x{PKZIP_FLAG_UTF8:04x} allowed)"
            )));
        }
        if cd_comp_size != cd_uncomp_size {
            return Err(LmnkPackageError::HeaderMismatch(
                "Store entry compressed size != uncompressed size".to_string(),
            ));
        }
        if cd_comp_size == u32::MAX || lfh_offset == (u32::MAX as usize) {
            return Err(LmnkPackageError::UnsupportedFeature(
                "ZIP64 size/offset sentinel rejected".to_string(),
            ));
        }

        let name_start = pos + PKZIP_CD_FIXED_BYTES;
        let name_end = name_start + cd_name_len;
        let extra_end = name_end + cd_extra_len;
        let rec_end = extra_end + cd_comment_len;
        if rec_end > cd_end {
            return Err(LmnkPackageError::MalformedArchive(
                "CD variable section overruns Central Directory".to_string(),
            ));
        }
        let cd_name_bytes = bytes
            .get(name_start..name_end)
            .ok_or_else(|| LmnkPackageError::MalformedArchive("CD name out of bounds".into()))?;
        let name = std::str::from_utf8(cd_name_bytes)
            .map_err(|_| LmnkPackageError::InvalidEntryName("non-UTF-8 entry name".to_string()))?
            .to_string();
        if !name.is_ascii() && (cd_flags & PKZIP_FLAG_UTF8) == 0 {
            return Err(LmnkPackageError::UnsupportedFeature(format!(
                "non-ASCII entry '{name}' requires UTF-8 flag 0x{PKZIP_FLAG_UTF8:04x}"
            )));
        }
        validate_package_entry_name(&name)?;
        if !seen.insert(name.to_ascii_lowercase()) {
            return Err(LmnkPackageError::InvalidEntryName(format!(
                "duplicate entry '{name}' in Central Directory"
            )));
        }

        // Cross-check Local File Header against Central Directory Header.
        let lfh_hdr_end = lfh_offset
            .checked_add(PKZIP_LFH_FIXED_BYTES)
            .ok_or_else(|| LmnkPackageError::SpanViolation("LFH offset overflow".into()))?;
        if lfh_hdr_end > cd_start {
            return Err(LmnkPackageError::SpanViolation(format!(
                "LFH for '{name}' extends into Central Directory"
            )));
        }
        if read_u32_le(bytes, lfh_offset)? != PKZIP_LOCAL_HEADER_SIG {
            return Err(LmnkPackageError::MalformedArchive(format!(
                "invalid Local File Header signature for '{name}'"
            )));
        }
        let lfh_version_needed = read_u16_le(bytes, lfh_offset + 4)?;
        let lfh_flags = read_u16_le(bytes, lfh_offset + 6)?;
        let lfh_method = read_u16_le(bytes, lfh_offset + 8)?;
        let lfh_mod_time = read_u16_le(bytes, lfh_offset + 10)?;
        let lfh_mod_date = read_u16_le(bytes, lfh_offset + 12)?;
        let lfh_crc32 = read_u32_le(bytes, lfh_offset + 14)?;
        let lfh_comp_size = read_u32_le(bytes, lfh_offset + 18)?;
        let lfh_uncomp_size = read_u32_le(bytes, lfh_offset + 22)?;
        let lfh_name_len = usize::from(read_u16_le(bytes, lfh_offset + 26)?);
        let lfh_extra_len = usize::from(read_u16_le(bytes, lfh_offset + 28)?);

        if (lfh_flags & !PKZIP_FLAG_UTF8) != 0 {
            return Err(LmnkPackageError::UnsupportedFeature(format!(
                "unsupported LFH general purpose flags 0x{lfh_flags:04x} for '{name}'"
            )));
        }
        if lfh_version_needed != cd_version_needed
            || lfh_flags != cd_flags
            || lfh_method != cd_method
            || lfh_mod_time != cd_mod_time
            || lfh_mod_date != cd_mod_date
            || lfh_crc32 != cd_crc32
            || lfh_comp_size != cd_comp_size
            || lfh_uncomp_size != cd_uncomp_size
            || lfh_name_len != cd_name_len
        {
            return Err(LmnkPackageError::HeaderMismatch(format!(
                "LFH and CD headers disagree for '{name}'"
            )));
        }

        let lfh_name_end = lfh_hdr_end + lfh_name_len;
        let data_offset = lfh_name_end + lfh_extra_len;
        let data_len = cd_uncomp_size as usize;
        let data_end = data_offset
            .checked_add(data_len)
            .ok_or_else(|| LmnkPackageError::SpanViolation("payload span overflow".into()))?;
        if data_end > cd_start {
            return Err(LmnkPackageError::SpanViolation(format!(
                "payload for '{name}' extends past Central Directory start"
            )));
        }
        let lfh_name_bytes = bytes
            .get(lfh_hdr_end..lfh_name_end)
            .ok_or_else(|| LmnkPackageError::MalformedArchive("LFH name out of bounds".into()))?;
        if lfh_name_bytes != cd_name_bytes {
            return Err(LmnkPackageError::HeaderMismatch(format!(
                "LFH and CD entry names disagree for '{name}'"
            )));
        }
        let lfh_extra = bytes
            .get(lfh_name_end..data_offset)
            .ok_or_else(|| LmnkPackageError::MalformedArchive("LFH extra out of bounds".into()))?;
        validate_lfh_extra_tlv(lfh_extra)?;

        let payload = bytes
            .get(data_offset..data_end)
            .ok_or_else(|| LmnkPackageError::SpanViolation(format!("'{name}' payload OOB")))?;
        let actual_crc = compute_crc32_ieee(payload);
        if actual_crc != cd_crc32 {
            return Err(LmnkPackageError::ChecksumMismatch {
                name,
                expected: cd_crc32,
                actual: actual_crc,
            });
        }

        // Three-stage validation check on every entry during load.
        validate_portable_package_entry(&name, payload)?;

        spans.push((lfh_offset, data_end));
        entries.push(LmnkPackageEntry {
            name,
            data_offset,
            data_len,
            crc32: cd_crc32,
        });
        pos = rec_end;
    }

    if pos != cd_end {
        return Err(LmnkPackageError::SpanViolation(
            "Central Directory contained unparsed trailing bytes".to_string(),
        ));
    }

    // Prove exact contiguous non-overlapping coverage of `[0..cd_start)`.
    spans.sort_unstable_by_key(|&(start, _)| start);
    let mut cursor = 0usize;
    for (start, end) in spans {
        if start != cursor {
            return Err(LmnkPackageError::SpanViolation(format!(
                "overlapping or gapped entry span: expected offset {cursor}, found {start}"
            )));
        }
        cursor = end;
    }
    if cursor != cd_start {
        return Err(LmnkPackageError::SpanViolation(format!(
            "interstitial gap before Central Directory: data ended at {cursor}, CD starts at {cd_start}"
        )));
    }

    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrity::digest_to_hex;

    #[test]
    fn pack_lmnk_enforces_remaining_package_budget_across_multiple_resources() {
        let dir = std::env::temp_dir().join(format!("liminika_pkg_budget_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let assets = dir.join("assets");
        std::fs::create_dir_all(&assets).expect("create assets dir");

        // 33 MiB asset: fits once under the 64 MiB ceiling, but a second reference exceeds
        // the remaining package budget and must be rejected fail-closed with LimitExceeded.
        let chunk = vec![0xA5u8; 33 * 1024 * 1024];
        let asset_path = assets.join("half_plus.bin");
        std::fs::write(&asset_path, &chunk).expect("write asset");
        let blake_hex = digest_to_hex(&compute_digest_bytes(HashAlgorithm::Blake3, &chunk));
        drop(chunk);

        let src = format!(
            r#"
resource r1 {{
    path = "assets/half_plus.bin"
    blake3 = "{blake_hex}"
}}

resource r2 {{
    path = "assets/half_plus.bin"
    blake3 = "{blake_hex}"
}}

space root {{
    role = anchor
    uses = r1
    uses = r2
}}
"#
        );

        let err = pack_lmnk_to_lmnkp(&src, Some(&dir), true, HashAlgorithm::Blake3, None)
            .expect_err("combined resources exceeding 64 MiB must fail closed");
        assert!(
            matches!(err, LmnkPackageError::LimitExceeded(_)),
            "expected LimitExceeded, got {err:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
