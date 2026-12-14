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

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use liminika_core::{
    CONTAINER_FLAG_IMMUTABLE, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE,
    CONTAINER_SIGNATURE_BYTES, ContainerError, ContainerHeader, ContainerView, MAX_CONTAINER_BYTES,
    SectionInput,
};
use liminika_host::{
    AtlasBlueprint, EXT_BLUEPRINT, EXT_LOCAL_STATE, EXT_PACKAGE, HOST_BOUND_AXES, TopologyAtlas,
    WallClockSec,
};
use liminika_kernel::{PhysicalBoundSpec, ResidualPolicy};
use liminika_spec::{SpecDocument, SpecHash, parse_and_validate_lmnk};

use crate::fs_io::{
    FsIoError, read_bounded_file, read_confined_bounded_file, write_atomic_package_file,
};
use crate::integrity::{
    ARCHIVE_ENTRY_BLAKE3, ARCHIVE_ENTRY_SHA256, ARCHIVE_ENTRY_SIGNATURE, HashAlgorithm,
    IntegrityError, IntegrityPolicy, IntegrityReport, SigningKeyPair,
    compute_archive_entries_digest, compute_digest_bytes, digest_to_hex, parse_hex_digest,
    seal_container_sections_with_hash, verify_archive_entries_integrity,
    verify_container_integrity,
};
use crate::path_guard::{PathGuardError, validate_archive_relative_path};
use crate::spec_bridge::{
    SpecCompileError, compile_spec_to_blueprint, default_host_bounds, default_host_residual,
};
use crate::zip_codec::{
    PKZIP_CD_FIXED_BYTES, PKZIP_EOCD_FIXED_BYTES, PKZIP_LFH_FIXED_BYTES, PendingEntry,
    build_zip_from_slices, parse_and_validate_zip_bytes,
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
pub(crate) fn validate_package_entry_name(name: &str) -> Result<(), LmnkPackageError> {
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
pub(crate) fn validate_portable_package_entry(
    name: &str,
    payload: &[u8],
) -> Result<(), LmnkPackageError> {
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

/// Deterministic PKZIP-2.0 Store-only (Method 0) `.lmnkp` package builder with 64B alignment and
/// triple hard-reject validation.
#[derive(Debug, Default, Clone)]
pub struct LmnkPackageBuilder {
    entries: Vec<PendingEntry>,
    seen_names: BTreeSet<String>,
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
        let max_align_extra = if align_64 { 67 } else { 0 };
        let entry_wire_bytes = PKZIP_LFH_FIXED_BYTES
            .checked_add(PKZIP_CD_FIXED_BYTES)
            .and_then(|v| v.checked_add(name.len()))
            .and_then(|v| v.checked_add(name.len()))
            .and_then(|v| v.checked_add(max_align_extra))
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
        build_zip_from_slices(&self.entries, &[])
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
        build_zip_from_slices(&self.entries, &extra)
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
        let buf =
            read_bounded_file(path, LMNKP_MAX_PACKAGE_BYTES as u64).map_err(|err| match err {
                FsIoError::PathGuard(pg) => LmnkPackageError::from(pg),
                FsIoError::LimitExceeded => LmnkPackageError::LimitExceeded(format!(
                    "file '{}' exceeds maximum package ceiling ({LMNKP_MAX_PACKAGE_BYTES} B)",
                    path.display()
                )),
                FsIoError::Rng(msg)
                | FsIoError::NotFound(msg)
                | FsIoError::Io(msg)
                | FsIoError::IoKind(_, msg) => LmnkPackageError::Io(msg),
            })?;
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
        if (flags & CONTAINER_FLAG_PORTABLE_PACKAGE) == 0 {
            return Err(LmnkPackageError::MalformedArchive(format!(
                "resource container '{entry_name}' missing CONTAINER_FLAG_PORTABLE_PACKAGE"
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

    fn resource_container_topology_crc32(
        &self,
        resource_name: &str,
    ) -> Result<u32, LmnkPackageError> {
        let entry_name = format!("{LMNKP_RESOURCE_PREFIX}{resource_name}.bin");
        let container_bytes = self
            .archive
            .entry_bytes(&entry_name)
            .ok_or_else(|| LmnkPackageError::SpanViolation(entry_name.clone()))?;
        let view = ContainerView::parse(container_bytes).map_err(|e| {
            LmnkPackageError::MalformedArchive(format!(
                "resource container '{entry_name}' parse error: {e:?}"
            ))
        })?;
        Ok(view.header().topology_crc32)
    }
}

/// Strictly parses flat JSON key/value members of `manifest.json` (zero external deps, rejects
/// duplicate keys, unknown keys, trailing garbage, and mismatched members).
fn verify_manifest_json(
    manifest_str: &str,
    expected_public_base_crc32: u32,
    expected_space_count: usize,
    expected_resource_count: usize,
    expected_algo: HashAlgorithm,
) -> Result<(), LmnkPackageError> {
    let trimmed = manifest_str.trim();
    let Some(inner) = trimmed.strip_prefix('{').and_then(|s| s.strip_suffix('}')) else {
        return Err(LmnkPackageError::MalformedArchive(format!(
            "'{LMNKP_ENTRY_MANIFEST}' is not a valid JSON object"
        )));
    };
    let mut entries: BTreeMap<String, String> = BTreeMap::new();
    let bytes = inner.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let skip_ws = |idx: &mut usize| {
        while *idx < n && bytes[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
    };
    let parse_json_str = |idx: &mut usize| -> Result<String, LmnkPackageError> {
        if *idx >= n || bytes[*idx] != b'"' {
            return Err(LmnkPackageError::MalformedArchive(format!(
                "'{LMNKP_ENTRY_MANIFEST}' expected quoted JSON string"
            )));
        }
        *idx += 1;
        let mut out = String::new();
        while *idx < n {
            let b = bytes[*idx];
            if b == b'"' {
                *idx += 1;
                return Ok(out);
            }
            if b == b'\\' {
                *idx += 1;
                if *idx >= n {
                    return Err(LmnkPackageError::MalformedArchive(format!(
                        "'{LMNKP_ENTRY_MANIFEST}' unterminated string escape"
                    )));
                }
                match bytes[*idx] {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    _ => {
                        return Err(LmnkPackageError::MalformedArchive(format!(
                            "'{LMNKP_ENTRY_MANIFEST}' unsupported JSON escape"
                        )));
                    }
                }
                *idx += 1;
                continue;
            }
            if b < 0x20 {
                return Err(LmnkPackageError::MalformedArchive(format!(
                    "'{LMNKP_ENTRY_MANIFEST}' raw control byte in JSON string"
                )));
            }
            let ch = inner[*idx..]
                .chars()
                .next()
                .ok_or_else(|| LmnkPackageError::MalformedArchive("invalid UTF-8".into()))?;
            out.push(ch);
            *idx += ch.len_utf8();
        }
        Err(LmnkPackageError::MalformedArchive(format!(
            "'{LMNKP_ENTRY_MANIFEST}' unterminated JSON string"
        )))
    };

    skip_ws(&mut i);
    while i < n {
        let key = parse_json_str(&mut i)?;
        skip_ws(&mut i);
        if i >= n || bytes[i] != b':' {
            return Err(LmnkPackageError::MalformedArchive(format!(
                "'{LMNKP_ENTRY_MANIFEST}' expected ':' after key '{key}'"
            )));
        }
        i += 1;
        skip_ws(&mut i);
        let val = if i < n && bytes[i] == b'"' {
            format!("\"{}\"", parse_json_str(&mut i)?)
        } else {
            let start = i;
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i == start {
                return Err(LmnkPackageError::MalformedArchive(format!(
                    "'{LMNKP_ENTRY_MANIFEST}' invalid JSON value for key '{key}'"
                )));
            }
            inner[start..i].to_string()
        };
        if entries.insert(key.clone(), val).is_some() {
            return Err(LmnkPackageError::MalformedArchive(format!(
                "'{LMNKP_ENTRY_MANIFEST}' contains duplicate JSON key '{key}'"
            )));
        }
        skip_ws(&mut i);
        if i < n {
            if bytes[i] == b',' {
                i += 1;
                skip_ws(&mut i);
                if i >= n {
                    return Err(LmnkPackageError::MalformedArchive(format!(
                        "'{LMNKP_ENTRY_MANIFEST}' trailing comma in JSON object"
                    )));
                }
            } else {
                return Err(LmnkPackageError::MalformedArchive(format!(
                    "'{LMNKP_ENTRY_MANIFEST}' unexpected trailing lexeme in JSON object"
                )));
            }
        }
    }

    let expected_crc_str = format!("\"0x{expected_public_base_crc32:08x}\"");
    let expected_algo_str = format!("\"{expected_algo}\"");
    let expected_source_str = format!("\"{LMNKP_ENTRY_SOURCE}\"");
    let checks: &[(&str, &str)] = &[
        ("format", "\"lmnkp\""),
        ("format_version", "2"),
        ("public_base_crc32", expected_crc_str.as_str()),
        ("space_count", &expected_space_count.to_string()),
        ("resource_count", &expected_resource_count.to_string()),
        ("hash_algorithm", expected_algo_str.as_str()),
        ("source_entry", expected_source_str.as_str()),
    ];
    for &(k, want) in checks {
        let got = entries.get(k).map(String::as_str);
        let ok = if k == "public_base_crc32" {
            got.is_some_and(|g| g.eq_ignore_ascii_case(want))
        } else {
            got == Some(want)
        };
        if !ok {
            return Err(LmnkPackageError::MalformedArchive(format!(
                "'{LMNKP_ENTRY_MANIFEST}' member '{k}' mismatch: expected {want}, got {got:?}"
            )));
        }
    }
    if let Some(schema) = entries.get("schema")
        && (!schema.starts_with('"') || !schema.ends_with('"') || schema.len() < 3)
    {
        return Err(LmnkPackageError::MalformedArchive(format!(
            "'{LMNKP_ENTRY_MANIFEST}' invalid schema member"
        )));
    }
    for key in entries.keys() {
        let known = matches!(
            key.as_str(),
            "format"
                | "format_version"
                | "schema"
                | "public_base_crc32"
                | "space_count"
                | "resource_count"
                | "hash_algorithm"
                | "source_entry"
        );
        if !known {
            return Err(LmnkPackageError::MalformedArchive(format!(
                "'{LMNKP_ENTRY_MANIFEST}' contains unexpected key '{key}'"
            )));
        }
    }
    Ok(())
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
    pack_lmnk_with_loader(
        spec_src,
        detach_local,
        hash_algo,
        signing_key,
        |res_name, res_path, remaining_budget| {
            let root = asset_root.ok_or_else(|| {
                LmnkPackageError::Io(format!(
                    "resource '{res_name}' requires asset_root directory to read '{res_path}'"
                ))
            })?;
            match read_confined_bounded_file(root, res_path, remaining_budget as u64) {
                Ok(Some((_, raw_bytes))) => Ok(raw_bytes),
                Ok(None) => Err(LmnkPackageError::Io(format!(
                    "cannot open resource '{res_name}' at '{res_path}': not found"
                ))),
                Err(FsIoError::PathGuard(pg)) => Err(LmnkPackageError::from(pg)),
                Err(FsIoError::LimitExceeded) => Err(LmnkPackageError::LimitExceeded(format!(
                    "resource '{res_name}' exceeds remaining package byte cap ({remaining_budget} B)"
                ))),
                Err(
                    FsIoError::Rng(msg)
                    | FsIoError::NotFound(msg)
                    | FsIoError::Io(msg)
                    | FsIoError::IoKind(_, msg),
                ) => Err(LmnkPackageError::Io(format!(
                    "cannot read resource '{res_name}' at '{res_path}': {msg}"
                ))),
            }
        },
    )
}

/// Pure in-memory `.lmnkp` packer turning a `.lmnk` blueprint + in-memory resource slices
/// `(resource_path, bytes)` into a sealed, 64B-aligned `.lmnkp` package with zero filesystem I/O.
///
/// # Errors
/// Returns [`LmnkPackageError`] on `.lmnk` spec or Atlas error, local/ephemeral contamination,
/// missing or mismatched resource digest, or size/alignment error.
pub fn pack_lmnk_bytes_to_lmnkp(
    spec_src: &str,
    resources: &[(&str, &[u8])],
    detach_local: bool,
    hash_algo: HashAlgorithm,
    signing_key: Option<&SigningKeyPair>,
) -> Result<Vec<u8>, LmnkPackageError> {
    pack_lmnk_with_loader(
        spec_src,
        detach_local,
        hash_algo,
        signing_key,
        |res_name, res_path, remaining_budget| {
            let Some(&(_, raw)) = resources
                .iter()
                .find(|&&(p, _)| p == res_path || p == res_name)
            else {
                return Err(LmnkPackageError::Io(format!(
                    "in-memory resource '{res_name}' ('{res_path}') not supplied"
                )));
            };
            if raw.len() > remaining_budget {
                return Err(LmnkPackageError::LimitExceeded(format!(
                    "resource '{res_name}' exceeds remaining package byte cap ({remaining_budget} B)"
                )));
            }
            Ok(raw.to_vec())
        },
    )
}

fn pack_lmnk_with_loader<F>(
    spec_src: &str,
    detach_local: bool,
    hash_algo: HashAlgorithm,
    signing_key: Option<&SigningKeyPair>,
    mut load_resource: F,
) -> Result<Vec<u8>, LmnkPackageError>
where
    F: FnMut(&str, &str, usize) -> Result<Vec<u8>, LmnkPackageError>,
{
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
        let remaining_budget = builder.remaining_payload_budget();
        let raw_bytes = load_resource(&res.name, &res.path, remaining_budget)?;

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
    let manifest_str = std::str::from_utf8(manifest_bytes)
        .map_err(|_| {
            LmnkPackageError::MalformedArchive(format!(
                "'{LMNKP_ENTRY_MANIFEST}' is not valid UTF-8"
            ))
        })?
        .to_string();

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
    let (_bp, atlas) = verified.rebuild_atlas(default_host_bounds(), default_host_residual())?;

    // Strictly validate `manifest.json` against the rebuilt TopologyAtlas and integrity report.
    verify_manifest_json(
        &manifest_str,
        atlas.public_base_crc32(),
        atlas.len(),
        verified.document.resources.len(),
        verified.integrity.algorithm,
    )?;

    // Reject any undeclared surplus entries inside the verified `.lmnkp` archive.
    let mut allowed_entries: BTreeSet<String> = BTreeSet::new();
    allowed_entries.insert(LMNKP_ENTRY_MANIFEST.to_string());
    allowed_entries.insert(LMNKP_ENTRY_SOURCE.to_string());
    allowed_entries.insert(match verified.integrity.algorithm {
        HashAlgorithm::Sha256 => ARCHIVE_ENTRY_SHA256.to_string(),
        HashAlgorithm::Blake3 => ARCHIVE_ENTRY_BLAKE3.to_string(),
    });
    allowed_entries.insert(ARCHIVE_ENTRY_SIGNATURE.to_string());
    for res in &verified.document.resources {
        allowed_entries.insert(format!("{LMNKP_RESOURCE_PREFIX}{}.bin", res.name));
    }
    for entry in verified.archive.entries() {
        if !allowed_entries.contains(&entry.name) {
            return Err(LmnkPackageError::MalformedArchive(format!(
                "undeclared surplus entry '{}' in verified package",
                entry.name
            )));
        }
    }

    // Verify every immutable resource container embedded for the portable document.
    for res in &verified.document.resources {
        let payload = verified.extract_immutable_resource(&res.name, policy)?;
        let res_topo_crc = verified.resource_container_topology_crc32(&res.name)?;
        if res_topo_crc != atlas.public_base_crc32() {
            return Err(LmnkPackageError::MalformedArchive(format!(
                "resource container '{}' topology_crc32 0x{res_topo_crc:08X} does not match \
                 atlas public_base_crc32 0x{:08X}",
                res.name,
                atlas.public_base_crc32()
            )));
        }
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

/// Pure in-memory slice variant of [`verify_lmnkp`] performing zero filesystem I/O.
///
/// # Errors
/// Returns [`LmnkPackageError`] on any framing, validation-gate, integrity, resource, or `.lmnk`
/// spec failure.
pub fn verify_lmnkp_bytes(
    bytes: &[u8],
    policy: &IntegrityPolicy,
) -> Result<VerifiedPackage, LmnkPackageError> {
    verify_lmnkp(bytes.to_vec(), policy)
}

/// Atomically writes a serialized `.lmnkp` package to `output` with syntax validation,
/// symlink/reparse rejection, sibling temp-file `sync_all`, and retry-backed atomic rename.
///
/// # Errors
/// Returns [`LmnkPackageError`] on invalid path syntax, symlink/reparse targets, or I/O failure.
pub fn write_lmnkp_file_atomic(output: &Path, pkg_bytes: &[u8]) -> Result<(), LmnkPackageError> {
    let default_label = format!("package.{EXT_PACKAGE}");
    write_atomic_package_file(output, &default_label, pkg_bytes).map_err(|err| match err {
        FsIoError::PathGuard(pg) => LmnkPackageError::from(pg),
        FsIoError::LimitExceeded => LmnkPackageError::LimitExceeded(format!(
            "package write exceeds ceiling ({LMNKP_MAX_PACKAGE_BYTES} B)"
        )),
        FsIoError::Rng(msg)
        | FsIoError::NotFound(msg)
        | FsIoError::Io(msg)
        | FsIoError::IoKind(_, msg) => LmnkPackageError::Io(msg),
    })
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

    #[test]
    fn pack_and_verify_lmnkp_bytes_in_memory_roundtrip() {
        let payload = b"pure-in-memory-immutable-asset-bytes";
        let blake_hex = digest_to_hex(&compute_digest_bytes(HashAlgorithm::Blake3, payload));
        let src = format!(
            "resource r_mem {{\n    path = \"assets/mem.bin\"\n    blake3 = \"{blake_hex}\"\n}}\n\
             space root {{\n    role = anchor\n    uses = r_mem\n}}\n"
        );
        let bytes = pack_lmnk_bytes_to_lmnkp(
            &src,
            &[("assets/mem.bin", payload.as_slice())],
            true,
            HashAlgorithm::Blake3,
            None,
        )
        .expect("pure in-memory pack");
        let verified = verify_lmnkp_bytes(&bytes, &IntegrityPolicy::RequireContentHash)
            .expect("pure in-memory verify");
        let extracted = verified
            .extract_immutable_resource("r_mem", &IntegrityPolicy::RequireContentHash)
            .expect("extract resource");
        assert_eq!(extracted, payload);
    }

    #[test]
    fn canonical_zip_manifest_and_surplus_entry_hardening_fail_closed() {
        let src = "space root { role = anchor }\n";
        let valid = pack_lmnk_bytes_to_lmnkp(src, &[], false, HashAlgorithm::Blake3, None)
            .expect("pack valid");

        // 1. Non-zero DOS mod_time in first LFH + CD must be rejected fail-closed.
        let mut bad_time = valid.clone();
        bad_time[10] = 1;
        if let Some(cd_pos) = bad_time
            .windows(4)
            .position(|w| w == 0x0201_4B50u32.to_le_bytes())
        {
            bad_time[cd_pos + 12] = 1;
        }
        assert!(matches!(
            verify_lmnkp(bad_time, &IntegrityPolicy::RequireContentHash),
            Err(LmnkPackageError::UnsupportedFeature(_))
        ));

        // 2. Tampered manifest.json (mismatched space_count) must fail closed even when resealed.
        let (_, _, atlas) = crate::compile_lmnk_source_to_atlas(
            src,
            LMNKP_ENTRY_SOURCE,
            default_host_bounds(),
            default_host_residual(),
        )
        .expect("compile");
        let bad_manifest = format!(
            "{{\n  \"format\": \"lmnkp\",\n  \"format_version\": 2,\n  \
             \"public_base_crc32\": \"0x{:08x}\",\n  \"space_count\": 99,\n  \
             \"resource_count\": 0,\n  \"hash_algorithm\": \"blake3\",\n  \
             \"source_entry\": \"source.lmnk\"\n}}\n",
            atlas.public_base_crc32()
        );
        let mut b = LmnkPackageBuilder::new();
        b.add_entry(LMNKP_ENTRY_MANIFEST, bad_manifest.into_bytes(), false)
            .unwrap();
        b.add_entry(LMNKP_ENTRY_SOURCE, src.as_bytes().to_vec(), false)
            .unwrap();
        let bad_manifest_zip = b.build_sealed(HashAlgorithm::Blake3, None).unwrap();
        assert!(matches!(
            verify_lmnkp(bad_manifest_zip, &IntegrityPolicy::RequireContentHash),
            Err(LmnkPackageError::MalformedArchive(_))
        ));

        // 3. Undeclared surplus entry in a resealed archive must be rejected fail-closed.
        let good_manifest = format!(
            "{{\n  \"format\": \"lmnkp\",\n  \"format_version\": 2,\n  \
             \"public_base_crc32\": \"0x{:08x}\",\n  \"space_count\": 1,\n  \
             \"resource_count\": 0,\n  \"hash_algorithm\": \"blake3\",\n  \
             \"source_entry\": \"source.lmnk\"\n}}\n",
            atlas.public_base_crc32()
        );
        let mut b2 = LmnkPackageBuilder::new();
        b2.add_entry(LMNKP_ENTRY_MANIFEST, good_manifest.into_bytes(), false)
            .unwrap();
        b2.add_entry(LMNKP_ENTRY_SOURCE, src.as_bytes().to_vec(), false)
            .unwrap();
        b2.add_entry("surplus/hidden.txt", b"extra".to_vec(), false)
            .unwrap();
        let surplus_zip = b2.build_sealed(HashAlgorithm::Blake3, None).unwrap();
        assert!(matches!(
            verify_lmnkp(surplus_zip, &IntegrityPolicy::RequireContentHash),
            Err(LmnkPackageError::MalformedArchive(_))
        ));
    }
}
