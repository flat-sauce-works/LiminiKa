// name: substrate/interpretation/codec/src/package.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` PKZIP Store-only (Method 0) `.lmnkp` distribution package layer (`0` external deps,
//! `0 std::fs`, `0 unsafe`, WASM-compatible) with exact 64-byte resource alignment, three-stage
//! validation against local/ephemeral contamination, raw content-addressed resources, and
//! port-backed BLAKE3 + Ed25519 integrity verification.
//!
//! Canonical archive entry set:
//! - `source.lmnk`: detached canonical `.lmnk 1.0` portable blueprint SSOT
//! - `base.lmnkb` (optional): 64B-aligned portable domain-agnostic `.lmnkb` base artifact with
//!   covered `ArtifactProvenance` (`SECTION_KIND_PROVENANCE = 4`)
//! - `resources/<name>.bin`: 64B-aligned raw immutable binaries matching `source.lmnk` `blake3`
//! - `integrity.lmnkhash`: `8 B CryptoFrameHeader` + `LMNK-V1-PKG-HASH\0` scheme-bound
//!   transcript digest over `source.lmnk`, optional `base.lmnkb`, and all `resources/*.bin`
//!   (`40 B` for BLAKE3)
//! - `signature.lmnksig` (optional): `8 B CryptoFrameHeader` + `LMNK-V1-PKG-SIG\0` signature
//!   over `integrity.lmnkhash` (`72 B` for Ed25519)

use std::collections::BTreeSet;
use std::fmt;

use liminika_core::{
    CONTAINER_FLAG_LOCAL, CONTAINER_PROFILE_BASE, CONTAINER_SIGNATURE_BYTES, ContainerError,
    ContainerHeader, ContainerView, MAX_CONTAINER_BYTES,
};
use liminika_kernel::{PhysicalBoundSpec, ResidualPolicy};
use liminika_liminal::Unclassified;
use liminika_spec::{SpecDocument, SpecHash, parse_and_validate_lmnk};

use crate::RUNTIME_BOUND_AXES;
use crate::base_artifact::{
    BaseArtifactError, BaseArtifactPolicy, VerifiedBaseArtifact, verify_lmnkb_with_port,
};
use crate::blueprint::{AuditedBlueprint, GraphBlueprint, audit_blueprint};
use crate::framing::{
    ARCHIVE_ENTRY_HASH, ARCHIVE_ENTRY_SIGNATURE, DigestPort, HashScheme, SignatureVerifierPort,
    encode_hash_frame, encode_signature_frame,
};
use crate::integrity_codec::{
    IntegrityError, IntegrityPolicy, IntegrityReport, build_archive_sig_message,
    compute_archive_entries_digest_with_port, parse_hex_digest,
    verify_archive_entries_integrity_with_port,
};
use crate::path_policy::{PathCollisionIndex, PathGuardError, validate_archive_relative_path};
use crate::ports::{SigningKeyPort, ct_eq_32};
use crate::spec_compiler::{
    SpecCompileError, SpecCompileFailure, compile_spec_to_blueprint, default_runtime_bounds,
    default_runtime_residual,
};
use crate::zip_codec::{
    PKZIP_CD_FIXED_BYTES, PKZIP_EOCD_FIXED_BYTES, PKZIP_LFH_FIXED_BYTES, StagedZipEntry,
    build_zip_from_slices, parse_and_validate_zip_bytes,
};
use crate::{EXT_BASE, EXT_BLUEPRINT, EXT_CACHE, EXT_LOCAL_STATE, EXT_PACKAGE};

/// Hard upper byte limit (`MAX_CONTAINER_BYTES = 64 MiB`) enforced for any `.lmnkp` package.
pub const LMNKP_MAX_PACKAGE_BYTES: usize = MAX_CONTAINER_BYTES;

/// Maximum number of entries allowed inside a `.lmnkp` package (`64`).
pub const LMNKP_MAX_ENTRIES: usize = 64;

/// Maximum UTF-8 byte length for any `.lmnkp` entry name (`256`).
pub const LMNKP_MAX_NAME_BYTES: usize = 256;

/// Canonical PKZIP extra-header ID (`"LM"` LE) used to pad resource payloads to 64-byte boundaries.
pub const LMNKP_ALIGN_EXTRA_HEADER_ID: u16 = 0x4C4D;

/// Canonical `.lmnkp` portable structure-only `.lmnk 1.0` specification source entry name.
pub const LMNKP_ENTRY_SOURCE: &str = "source.lmnk";

/// Canonical optional `.lmnkp` 64B-aligned portable `.lmnkb` base artifact entry name.
pub const LMNKP_ENTRY_BASE: &str = "base.lmnkb";

/// Relative directory prefix for raw immutable resource payloads inside `.lmnkp`.
pub(crate) const LMNKP_RESOURCE_PREFIX: &str = "resources/";

/// Structured fail-closed `Copy`, zero-`String` errors returned when building, loading, or
/// verifying `.lmnkp` packages (`NoRawStringInSecurityError` / `Envelope Axiom EA-04`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LmnkPackageError {
    /// Archive exceeds [`LMNKP_MAX_PACKAGE_BYTES`], [`LMNKP_MAX_ENTRIES`], or
    /// [`LMNKP_MAX_NAME_BYTES`].
    LimitExceeded,
    /// Entry name failed UTF-8, path-traversal, Win32 device, or cross-OS collision checks.
    InvalidEntryName(PathGuardError),
    /// Archive framing, signatures, EOCD layout, entry order, extra TLV, or entry set is
    /// malformed.
    MalformedArchive,
    /// Unsupported ZIP feature (non-Store method, encryption, non-canonical DOS timestamp,
    /// non-zero attributes, data descriptor, multi-disk, or ZIP64).
    UnsupportedFeature,
    /// Local File Header and Central Directory Header disagree on entry metadata.
    HeaderMismatch,
    /// Entry payload spans overlap, leave interstitial gaps, or fall out of bounds.
    SpanViolation,
    /// IEEE 802.3 CRC32 verification failed for an entry payload.
    ChecksumMismatch {
        /// Expected CRC32 stored in the ZIP headers.
        expected: u32,
        /// Computed CRC32 of the stored payload bytes.
        actual: u32,
    },
    /// Required 64-byte payload alignment was violated.
    AlignmentViolation,
    /// Local-only artifact (`.lmnkl`, `CONTAINER_FLAG_LOCAL`, or confined `.lmnk`) was rejected.
    LocalContamination,
    /// Ephemeral artifact (`RESTRICT_EPHEMERAL`) cannot be persisted into `.lmnkp`.
    EphemeralPersistenceDenied,
    /// Immutable external resource BLAKE3 digest disagreed with the `.lmnk` declaration.
    ResourceDigestMismatch,
    /// Cryptographic integrity (BLAKE3 / Ed25519) check failed.
    Integrity(IntegrityError),
    /// `.lmnk 1.0` specification compilation or static blueprint audit failed.
    Compile(SpecCompileFailure),
    /// Resource loading or backing-store I/O error.
    Io,
}

impl fmt::Display for LmnkPackageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded => f.write_str("package size, entry count, or name limit exceeded"),
            Self::InvalidEntryName(e) => write!(f, "invalid package entry name: {e}"),
            Self::MalformedArchive => f.write_str("malformed .lmnkp archive"),
            Self::UnsupportedFeature => f.write_str("unsupported or non-canonical ZIP feature"),
            Self::HeaderMismatch => f.write_str("LFH/CD header mismatch"),
            Self::SpanViolation => f.write_str("package span violation"),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "CRC32 mismatch: expected 0x{expected:08x}, computed 0x{actual:08x}"
            ),
            Self::AlignmentViolation => f.write_str("64-byte alignment violation"),
            Self::LocalContamination => f.write_str("local contamination denied"),
            Self::EphemeralPersistenceDenied => f.write_str("ephemeral persistence denied"),
            Self::ResourceDigestMismatch => {
                f.write_str("immutable resource BLAKE3 digest mismatch")
            }
            Self::Integrity(e) => write!(f, "integrity error: {e}"),
            Self::Compile(e) => write!(f, "compile error: {e}"),
            Self::Io => f.write_str("package I/O error"),
        }
    }
}

impl std::error::Error for LmnkPackageError {}

impl From<IntegrityError> for LmnkPackageError {
    fn from(e: IntegrityError) -> Self {
        Self::Integrity(e)
    }
}

impl From<SpecCompileFailure> for LmnkPackageError {
    fn from(e: SpecCompileFailure) -> Self {
        Self::Compile(e)
    }
}

impl From<SpecCompileError> for LmnkPackageError {
    fn from(e: SpecCompileError) -> Self {
        Self::Compile(SpecCompileFailure::from(&e))
    }
}

impl From<PathGuardError> for LmnkPackageError {
    fn from(e: PathGuardError) -> Self {
        match e {
            PathGuardError::LengthExceeded { .. } => Self::LimitExceeded,
            other => Self::InvalidEntryName(other),
        }
    }
}

/// Validates a `.lmnkp` entry name using the shared OS-independent `path_policy`.
pub(crate) fn validate_package_entry_name(name: &str) -> Result<(), LmnkPackageError> {
    if name.len() > LMNKP_MAX_NAME_BYTES {
        return Err(LmnkPackageError::LimitExceeded);
    }
    validate_archive_relative_path(name).map_err(LmnkPackageError::from)
}

/// Enforces the **three-stage validation check** on every `.lmnkp` entry (both on pack and load):
/// 1. Extension check: rejects any `.lmnkl` or `.lmnkc` entry name (case-insensitive) as
///    `LocalContamination`, and rejects nested `.lmnkp` archives fail-closed.
/// 2. Binary flag check: inspects every entry bearing `"LMNK"` format signature regardless of
///    filename, rejecting `CONTAINER_FLAG_LOCAL` and malformed containers fail-closed (and
///    enforcing `CONTAINER_PROFILE_BASE` on `.lmnkb` entries).
/// 3. Source-spec check: validates every `.lmnk` entry fail-closed against non-UTF-8, syntax
///    errors, confined/local state bindings, and `RESTRICT_EPHEMERAL`.
pub(crate) fn validate_portable_package_entry(
    name: &str,
    payload: &[u8],
) -> Result<(), LmnkPackageError> {
    let lower = name.to_ascii_lowercase();
    let forbidden_local_ext = format!(".{EXT_LOCAL_STATE}");
    let forbidden_cache_ext = format!(".{EXT_CACHE}");
    let forbidden_nested_pkg_ext = format!(".{EXT_PACKAGE}");
    let base_ext = format!(".{EXT_BASE}");
    if lower.ends_with(&forbidden_local_ext) || lower.ends_with(&forbidden_cache_ext) {
        return Err(LmnkPackageError::LocalContamination);
    }
    if lower.ends_with(&forbidden_nested_pkg_ext) {
        return Err(LmnkPackageError::MalformedArchive);
    }

    let is_base_entry = lower.ends_with(&base_ext);
    if payload.len() >= CONTAINER_SIGNATURE_BYTES.len()
        && payload.get(0..CONTAINER_SIGNATURE_BYTES.len())
            == Some(CONTAINER_SIGNATURE_BYTES.as_slice())
    {
        if let Ok(hdr) = ContainerHeader::from_le_bytes(payload)
            && (hdr.container_flags & CONTAINER_FLAG_LOCAL) != 0
        {
            return Err(LmnkPackageError::LocalContamination);
        }
        match ContainerView::parse(payload) {
            Ok(view) => {
                if (view.header().container_flags & CONTAINER_FLAG_LOCAL) != 0 {
                    return Err(LmnkPackageError::LocalContamination);
                }
                if is_base_entry && view.header().profile_kind != CONTAINER_PROFILE_BASE {
                    return Err(LmnkPackageError::MalformedArchive);
                }
            }
            Err(ContainerError::LocalContamination) => {
                return Err(LmnkPackageError::LocalContamination);
            }
            Err(_) => {
                return Err(LmnkPackageError::MalformedArchive);
            }
        }
    } else if is_base_entry {
        return Err(LmnkPackageError::MalformedArchive);
    }

    let blueprint_ext = format!(".{EXT_BLUEPRINT}");
    if lower.ends_with(&blueprint_ext) {
        let src = std::str::from_utf8(payload).map_err(|_| LmnkPackageError::MalformedArchive)?;
        let doc = parse_and_validate_lmnk(src).map_err(|_| LmnkPackageError::MalformedArchive)?;
        if doc.has_ephemeral_elements() {
            return Err(LmnkPackageError::EphemeralPersistenceDenied);
        }
        if doc.has_local_elements() {
            return Err(LmnkPackageError::LocalContamination);
        }
    }

    Ok(())
}

/// Deterministic PKZIP-2.0 Store-only (Method 0) `.lmnkp` package builder with 64B alignment and
/// triple hard-reject validation.
#[derive(Debug, Default, Clone)]
pub struct LmnkPackageBuilder {
    entries: Vec<StagedZipEntry>,
    path_index: PathCollisionIndex,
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
    /// rejection (`.lmnkl`, `CONTAINER_FLAG_LOCAL`, or confined/ephemeral `.lmnk`).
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
            return Err(LmnkPackageError::LimitExceeded);
        }
        if payload.len() > LMNKP_MAX_PACKAGE_BYTES {
            return Err(LmnkPackageError::LimitExceeded);
        }
        let max_align_extra = if align_64 { 67 } else { 0 };
        let entry_wire_bytes = PKZIP_LFH_FIXED_BYTES
            .checked_add(PKZIP_CD_FIXED_BYTES)
            .and_then(|v| v.checked_add(name.len()))
            .and_then(|v| v.checked_add(name.len()))
            .and_then(|v| v.checked_add(max_align_extra))
            .and_then(|v| v.checked_add(payload.len()))
            .ok_or(LmnkPackageError::LimitExceeded)?;
        let projected_total = self
            .accumulated_bytes
            .checked_add(entry_wire_bytes)
            .and_then(|v| v.checked_add(PKZIP_EOCD_FIXED_BYTES))
            .ok_or(LmnkPackageError::LimitExceeded)?;
        if projected_total > LMNKP_MAX_PACKAGE_BYTES {
            return Err(LmnkPackageError::LimitExceeded);
        }
        self.path_index.insert_unique(&name)?;
        self.accumulated_bytes += entry_wire_bytes;
        self.entries.push(StagedZipEntry {
            name,
            payload,
            align_64,
        });
        Ok(self)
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

    /// Adds the canonical 64B-aligned portable `base.lmnkb` base artifact entry (`align_64 = true`).
    ///
    /// # Errors
    /// Propagates validation or capacity errors from [`Self::add_entry`].
    pub fn add_base_lmnkb(&mut self, base_bytes: Vec<u8>) -> Result<&mut Self, LmnkPackageError> {
        self.add_entry(LMNKP_ENTRY_BASE, base_bytes, true)
    }

    /// Adds a 64B-aligned raw immutable resource payload (`resources/<name>.bin`).
    ///
    /// # Errors
    /// Propagates validation or capacity errors from [`Self::add_entry`].
    pub fn add_resource_bytes(
        &mut self,
        resource_name: &str,
        raw_bytes: Vec<u8>,
    ) -> Result<&mut Self, LmnkPackageError> {
        let entry_name = format!("{LMNKP_RESOURCE_PREFIX}{resource_name}.bin");
        self.add_entry(entry_name, raw_bytes, true)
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

    /// Builds a cryptographically sealed `.lmnkp` byte buffer with `integrity.lmnkhash` (`40 B`)
    /// plus optional scheme-bound `signature.lmnksig` (`72 B`) via `digest_port` and `signing_key`.
    ///
    /// # Errors
    /// Returns [`LmnkPackageError`] on duplicate integrity entries or size/alignment overflow.
    pub fn build_sealed_with_port(
        &self,
        hash_scheme: HashScheme,
        digest_port: &dyn DigestPort,
        signing_key: Option<&dyn SigningKeyPort>,
    ) -> Result<Vec<u8>, LmnkPackageError> {
        for forbidden in [
            ARCHIVE_ENTRY_HASH,
            ARCHIVE_ENTRY_SIGNATURE,
            "integrity.blake3",
            "signature.ed25519",
        ] {
            if self.path_index.contains_folded(forbidden) {
                return Err(LmnkPackageError::MalformedArchive);
            }
        }
        let extra_entries = 1usize + usize::from(signing_key.is_some());
        if self.entries.len() + extra_entries > LMNKP_MAX_ENTRIES {
            return Err(LmnkPackageError::LimitExceeded);
        }

        let refs: Vec<(&str, &[u8])> = self
            .entries
            .iter()
            .map(|e| (e.name.as_str(), e.payload.as_slice()))
            .collect();
        let digest = compute_archive_entries_digest_with_port(hash_scheme, &refs, digest_port)?;
        let hash_frame = encode_hash_frame(hash_scheme, digest.as_slice())
            .map_err(|_| IntegrityError::MalformedPayload)?;

        let mut extra = Vec::with_capacity(extra_entries);
        extra.push(StagedZipEntry {
            name: ARCHIVE_ENTRY_HASH.to_string(),
            payload: hash_frame,
            align_64: false,
        });
        if let Some(kp) = signing_key {
            let sig_scheme = kp.scheme();
            let pk = kp.verifying_key_bytes();
            if pk.len() != sig_scheme.public_key_len() || pk.iter().all(|&b| b == 0) {
                return Err(LmnkPackageError::Integrity(IntegrityError::InvalidKey));
            }
            let msg = build_archive_sig_message(hash_scheme, sig_scheme, digest.as_slice())?;
            let sig = kp
                .sign_message(msg.as_bytes())
                .map_err(IntegrityError::from)?;
            let sig_frame = encode_signature_frame(sig_scheme, &sig)
                .map_err(|_| IntegrityError::MalformedPayload)?;
            extra.push(StagedZipEntry {
                name: ARCHIVE_ENTRY_SIGNATURE.to_string(),
                payload: sig_frame,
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

    /// Verifies cryptographic archive integrity (`integrity.lmnkhash` + optional `signature.lmnksig`)
    /// under `policy` via `digest_port` and `sig_port`.
    ///
    /// # Errors
    /// Returns [`LmnkPackageError::Integrity`] if digest or signature verification fails.
    pub fn verify_integrity_with_port(
        &self,
        policy: &IntegrityPolicy,
        digest_port: &dyn DigestPort,
        sig_port: &dyn SignatureVerifierPort,
    ) -> Result<IntegrityReport, LmnkPackageError> {
        let mut pairs: Vec<(&str, &[u8])> = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            let payload = self
                .bytes
                .get(entry.data_offset..entry.data_offset + entry.data_len)
                .ok_or(LmnkPackageError::SpanViolation)?;
            pairs.push((entry.name.as_str(), payload));
        }
        Ok(verify_archive_entries_integrity_with_port(
            &pairs,
            policy,
            digest_port,
            sig_port,
        )?)
    }
}

/// Verified `.lmnkp` package together with its cryptographic [`IntegrityReport`], parsed
/// portable [`SpecDocument`], and optional verified embedded `base.lmnkb` [`VerifiedBaseArtifact`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct VerifiedPackage {
    /// Verified owned package archive.
    pub archive: LmnkPackageOwned,
    /// Cryptographic digest and Ed25519 verification report.
    pub integrity: IntegrityReport,
    /// Parsed and validated portable structure-only `.lmnk 1.0` document from `source.lmnk`.
    pub document: SpecDocument,
    /// Verified 64B-aligned embedded `base.lmnkb` artifact (`CONTAINER_PROFILE_BASE = 4`,
    /// `CONTAINER_FLAG_LOCAL == 0`, authenticated `ArtifactProvenance`), if present in the bundle.
    pub base_artifact: Option<VerifiedBaseArtifact>,
}

impl VerifiedPackage {
    /// Rebuilds the [`GraphBlueprint`] and proof-carrying [`AuditedBlueprint`] directly from the
    /// verified portable `source.lmnk` inside this `.lmnkp` package.
    ///
    /// # Errors
    /// Returns [`SpecCompileError`] if compilation or static blueprint auditing fails.
    pub fn rebuild_audited_blueprint(
        &self,
        default_bounds: [PhysicalBoundSpec; RUNTIME_BOUND_AXES],
        default_residual: ResidualPolicy,
    ) -> Result<(GraphBlueprint, AuditedBlueprint), SpecCompileError> {
        let blueprint = compile_spec_to_blueprint(
            &self.document,
            LMNKP_ENTRY_SOURCE,
            default_bounds,
            default_residual,
        )?;
        let audited = audit_blueprint(&blueprint)?;
        Ok((blueprint, audited))
    }

    /// Borrows the verified 64B-aligned raw payload bytes of an immutable resource
    /// (`resources/<resource_name>.bin`) directly from the verified `.lmnkp` archive.
    ///
    /// # Errors
    /// Returns [`LmnkPackageError::MalformedArchive`] if the entry is missing,
    /// [`LmnkPackageError::AlignmentViolation`] if its offset is not 64B-aligned, or
    /// [`LmnkPackageError::SpanViolation`] if its span is out of bounds.
    pub fn extract_resource(&self, resource_name: &str) -> Result<&[u8], LmnkPackageError> {
        let entry_name = format!("{LMNKP_RESOURCE_PREFIX}{resource_name}.bin");
        let entry = self
            .archive
            .entries()
            .iter()
            .find(|e| e.name == entry_name)
            .ok_or(LmnkPackageError::MalformedArchive)?;
        if (entry.data_offset & 63) != 0 {
            return Err(LmnkPackageError::AlignmentViolation);
        }
        self.archive
            .entry_bytes(&entry_name)
            .ok_or(LmnkPackageError::SpanViolation)
    }

    /// Borrows the verified 64B-aligned raw payload bytes of the optional embedded `base.lmnkb`
    /// base artifact directly from the verified `.lmnkp` archive.
    ///
    /// # Errors
    /// Returns [`LmnkPackageError::AlignmentViolation`] if its offset is not 64B-aligned, or
    /// [`LmnkPackageError::SpanViolation`] if its span is out of bounds.
    pub fn extract_base_lmnkb(&self) -> Result<Option<&[u8]>, LmnkPackageError> {
        let Some(entry) = self
            .archive
            .entries()
            .iter()
            .find(|e| e.name == LMNKP_ENTRY_BASE)
        else {
            return Ok(None);
        };
        if (entry.data_offset & 63) != 0 {
            return Err(LmnkPackageError::AlignmentViolation);
        }
        self.archive
            .entry_bytes(LMNKP_ENTRY_BASE)
            .map(Some)
            .ok_or(LmnkPackageError::SpanViolation)
    }
}

/// Pure `R1` canonical `.lmnkp` packer taking a caller-supplied resource loader closure and
/// cryptographic ports (`digest_port`, `signing_key`).
///
/// Emits `source.lmnk`, 64B-aligned raw `resources/<name>.bin`, `integrity.lmnkhash`, and optional
/// `signature.lmnksig` with zero JSON metadata and zero nested container wrapping.
///
/// # Errors
/// Returns [`LmnkPackageError`] on `.lmnk 1.0` spec/graph error, local/ephemeral contamination,
/// missing or mismatched resource BLAKE3 digest, or size/alignment error.
pub fn pack_lmnk_with_loader_and_port<F>(
    spec_src: &str,
    detach_local: bool,
    hash_scheme: HashScheme,
    digest_port: &dyn DigestPort,
    signing_key: Option<&dyn SigningKeyPort>,
    mut load_resource: F,
) -> Result<Vec<u8>, LmnkPackageError>
where
    F: FnMut(&str, &str, usize) -> Result<Vec<u8>, LmnkPackageError>,
{
    let raw_doc = parse_and_validate_lmnk(spec_src).map_err(SpecCompileFailure::from)?;
    if raw_doc.has_ephemeral_elements() {
        return Err(LmnkPackageError::EphemeralPersistenceDenied);
    }
    if !detach_local && raw_doc.has_local_elements() {
        return Err(LmnkPackageError::LocalContamination);
    }

    let portable_doc = if detach_local {
        raw_doc.detach_local()
    } else {
        raw_doc
    };
    if portable_doc.spaces.is_empty() {
        return Err(LmnkPackageError::LocalContamination);
    }

    let bp = compile_spec_to_blueprint(
        &portable_doc,
        LMNKP_ENTRY_SOURCE,
        default_runtime_bounds(),
        default_runtime_residual(),
    )?;
    let _audited = audit_blueprint(&bp).map_err(SpecCompileFailure::from)?;

    let canonical_lmnk = portable_doc.render_canonical();
    let mut builder = LmnkPackageBuilder::new();
    builder.add_source_lmnk(canonical_lmnk.into_bytes())?;

    for res in &portable_doc.resources {
        let remaining_budget = builder.remaining_payload_budget();
        let raw_bytes = load_resource(&res.name, &res.path, remaining_budget)?;

        let (res_scheme, expected_hex) = match &res.digest {
            SpecHash::Blake3(h) => (HashScheme::Blake3, h.as_str()),
        };
        let expected_bytes = parse_hex_digest(expected_hex)?;
        let mut actual_bytes = [0u8; 32];
        let written = digest_port
            .digest_chunks(res_scheme, &[&raw_bytes], &mut actual_bytes)
            .map_err(IntegrityError::from)?;
        if written != 32 || !ct_eq_32(&actual_bytes, &expected_bytes) {
            return Err(LmnkPackageError::ResourceDigestMismatch);
        }

        builder.add_resource_bytes(&res.name, raw_bytes)?;
    }

    builder.build_sealed_with_port(hash_scheme, digest_port, signing_key)
}

/// Pure in-memory `.lmnkp` packer turning a `.lmnk 1.0` blueprint + in-memory resource slices
/// `(resource_path, bytes)` into a sealed, 64B-aligned `.lmnkp` package with zero filesystem I/O.
///
/// # Errors
/// Returns [`LmnkPackageError`] on `.lmnk 1.0` spec or graph error, local/ephemeral contamination,
/// missing or mismatched resource BLAKE3 digest, or size/alignment error.
pub fn pack_lmnk_bytes_to_lmnkp_with_port(
    spec_src: &str,
    resources: &[(&str, &[u8])],
    detach_local: bool,
    hash_scheme: HashScheme,
    digest_port: &dyn DigestPort,
    signing_key: Option<&dyn SigningKeyPort>,
) -> Result<Vec<u8>, LmnkPackageError> {
    pack_lmnk_with_loader_and_port(
        spec_src,
        detach_local,
        hash_scheme,
        digest_port,
        signing_key,
        |res_name, res_path, remaining_budget| {
            let Some(&(_, raw)) = resources
                .iter()
                .find(|&&(p, _)| p == res_path || p == res_name)
            else {
                return Err(LmnkPackageError::Io);
            };
            if raw.len() > remaining_budget {
                return Err(LmnkPackageError::LimitExceeded);
            }
            Ok(raw.to_vec())
        },
    )
}

/// Pure in-memory `.lmnkp` packer turning a `.lmnk 1.0` blueprint, optional 64B-aligned portable
/// `base.lmnkb` base artifact, and in-memory resource slices `(resource_path, bytes)` into a
/// sealed 4-element `.lmnkp` package with zero filesystem I/O.
///
/// # Errors
/// Returns [`LmnkPackageError`] on `.lmnk 1.0` spec or graph error, invalid or local-tainted
/// `base.lmnkb`, local/ephemeral contamination, missing or mismatched resource BLAKE3 digest, or
/// size/alignment error.
pub fn pack_lmnk_bytes_with_base_to_lmnkp_with_port(
    spec_src: &str,
    base_lmnkb: Option<&[u8]>,
    resources: &[(&str, &[u8])],
    detach_local: bool,
    hash_scheme: HashScheme,
    digest_port: &dyn DigestPort,
    signing_key: Option<&dyn SigningKeyPort>,
) -> Result<Vec<u8>, LmnkPackageError> {
    struct NoSigVerifier;
    impl SignatureVerifierPort for NoSigVerifier {
        fn validate_public_key(
            &self,
            _scheme: crate::framing::SigScheme,
            _pk: &[u8],
        ) -> Result<(), crate::framing::CoreCryptoError> {
            Err(crate::framing::CoreCryptoError::InvalidKey)
        }

        fn verify_strict(
            &self,
            _scheme: crate::framing::SigScheme,
            _pk: &[u8],
            _msg: &[u8],
            _sig: &[u8],
        ) -> Result<(), crate::framing::CoreCryptoError> {
            Err(crate::framing::CoreCryptoError::SignatureVerificationFailed)
        }
    }

    let raw_doc = parse_and_validate_lmnk(spec_src).map_err(SpecCompileFailure::from)?;
    if raw_doc.has_ephemeral_elements() {
        return Err(LmnkPackageError::EphemeralPersistenceDenied);
    }
    if !detach_local && raw_doc.has_local_elements() {
        return Err(LmnkPackageError::LocalContamination);
    }
    let portable_doc = if detach_local {
        raw_doc.detach_local()
    } else {
        raw_doc
    };
    if portable_doc.spaces.is_empty() {
        return Err(LmnkPackageError::LocalContamination);
    }
    let bp = compile_spec_to_blueprint(
        &portable_doc,
        LMNKP_ENTRY_SOURCE,
        default_runtime_bounds(),
        default_runtime_residual(),
    )?;
    let _audited = audit_blueprint(&bp).map_err(SpecCompileFailure::from)?;

    let mut builder = LmnkPackageBuilder::new();
    builder.add_source_lmnk(portable_doc.render_canonical().into_bytes())?;

    if let Some(base_bytes) = base_lmnkb {
        verify_lmnkb_with_port(
            Unclassified::new(base_bytes),
            &BaseArtifactPolicy::RequireContentHash,
            None,
            digest_port,
            &NoSigVerifier,
        )
        .map_err(map_base_artifact_err)?;
        builder.add_base_lmnkb(base_bytes.to_vec())?;
    }

    for res in &portable_doc.resources {
        let remaining_budget = builder.remaining_payload_budget();
        let Some(&(_, raw)) = resources
            .iter()
            .find(|&&(p, _)| p == res.path || p == res.name)
        else {
            return Err(LmnkPackageError::Io);
        };
        if raw.len() > remaining_budget {
            return Err(LmnkPackageError::LimitExceeded);
        }
        let (res_scheme, expected_hex) = match &res.digest {
            SpecHash::Blake3(h) => (HashScheme::Blake3, h.as_str()),
        };
        let expected_bytes = parse_hex_digest(expected_hex)?;
        let mut actual_bytes = [0u8; 32];
        let written = digest_port
            .digest_chunks(res_scheme, &[raw], &mut actual_bytes)
            .map_err(IntegrityError::from)?;
        if written != 32 || !ct_eq_32(&actual_bytes, &expected_bytes) {
            return Err(LmnkPackageError::ResourceDigestMismatch);
        }
        builder.add_resource_bytes(&res.name, raw.to_vec())?;
    }

    builder.build_sealed_with_port(hash_scheme, digest_port, signing_key)
}

fn map_base_artifact_err(err: BaseArtifactError) -> LmnkPackageError {
    match err {
        BaseArtifactError::LocalContamination => LmnkPackageError::LocalContamination,
        BaseArtifactError::Integrity(ie) => LmnkPackageError::Integrity(ie),
        _ => LmnkPackageError::MalformedArchive,
    }
}

/// Verifies an untrusted `.lmnkp` byte buffer fail-closed via `digest_port` and `sig_port`:
/// 1. Validates PKZIP Store-only framing, CRC32, spans, path guard, 64B alignment on resource
///    entries and optional `base.lmnkb`, and three-stage validation (rejecting `.lmnkl`, `.lmnkc`,
///    and nested `.lmnkp`).
/// 2. Verifies archive-wide BLAKE3 transcript (`integrity.lmnkhash`) + optional/required Ed25519
///    signature (`signature.lmnksig`) under `policy`.
/// 3. Parses `source.lmnk`, compiles and audits its blueprint, enforces exact entry-set equality
///    (zero surplus/missing entries), verifies optional 64B-aligned `base.lmnkb` through the
///    unified `Lv.2` `.lmnkb` tamper-evidence & provenance validator (`CONTAINER_FLAG_LOCAL == 0`),
///    checks 64B alignment on every `resources/<name>.bin`, and verifies each raw resource BLAKE3
///    digest against `source.lmnk`.
///
/// # Errors
/// Returns [`LmnkPackageError`] on any framing, validation-gate, integrity, base-artifact,
/// resource, or `.lmnk 1.0` spec failure.
pub fn verify_lmnkp_with_port(
    bytes: Vec<u8>,
    policy: &IntegrityPolicy,
    digest_port: &dyn DigestPort,
    sig_port: &dyn SignatureVerifierPort,
) -> Result<VerifiedPackage, LmnkPackageError> {
    let archive = LmnkPackageOwned::from_bytes(bytes)?;
    let integrity = archive.verify_integrity_with_port(policy, digest_port, sig_port)?;

    let src_bytes = archive
        .entry_bytes(LMNKP_ENTRY_SOURCE)
        .ok_or(LmnkPackageError::MalformedArchive)?;
    let src_str = std::str::from_utf8(src_bytes).map_err(|_| LmnkPackageError::MalformedArchive)?;
    let document = parse_and_validate_lmnk(src_str).map_err(SpecCompileFailure::from)?;
    if document.has_local_elements() {
        return Err(LmnkPackageError::LocalContamination);
    }
    if document.has_ephemeral_elements() {
        return Err(LmnkPackageError::EphemeralPersistenceDenied);
    }

    let base_artifact = if let Some(base_entry) = archive
        .entries()
        .iter()
        .find(|e| e.name == LMNKP_ENTRY_BASE)
    {
        if (base_entry.data_offset & 63) != 0 {
            return Err(LmnkPackageError::AlignmentViolation);
        }
        let base_bytes = archive
            .entry_bytes(LMNKP_ENTRY_BASE)
            .ok_or(LmnkPackageError::SpanViolation)?;
        let verified_base = verify_lmnkb_with_port(
            Unclassified::new(base_bytes),
            &BaseArtifactPolicy::RequireContentHash,
            None,
            digest_port,
            sig_port,
        )
        .map_err(map_base_artifact_err)?;
        Some(verified_base)
    } else {
        None
    };

    let verified = VerifiedPackage {
        archive,
        integrity,
        document,
        base_artifact,
    };

    let (_bp, _audited) =
        verified.rebuild_audited_blueprint(default_runtime_bounds(), default_runtime_residual())?;

    let mut allowed_entries: BTreeSet<String> = BTreeSet::new();
    allowed_entries.insert(LMNKP_ENTRY_SOURCE.to_string());
    allowed_entries.insert(ARCHIVE_ENTRY_HASH.to_string());
    if verified
        .archive
        .entry_bytes(ARCHIVE_ENTRY_SIGNATURE)
        .is_some()
    {
        allowed_entries.insert(ARCHIVE_ENTRY_SIGNATURE.to_string());
    }
    if verified.base_artifact.is_some() {
        allowed_entries.insert(LMNKP_ENTRY_BASE.to_string());
    }
    for res in &verified.document.resources {
        allowed_entries.insert(format!("{LMNKP_RESOURCE_PREFIX}{}.bin", res.name));
    }
    for entry in verified.archive.entries() {
        if !allowed_entries.contains(&entry.name) {
            return Err(LmnkPackageError::MalformedArchive);
        }
    }

    for res in &verified.document.resources {
        let payload = verified.extract_resource(&res.name)?;
        let (res_scheme, expected_hex) = match &res.digest {
            SpecHash::Blake3(h) => (HashScheme::Blake3, h.as_str()),
        };
        let expected_bytes = parse_hex_digest(expected_hex)?;
        let mut actual_bytes = [0u8; 32];
        let written = digest_port
            .digest_chunks(res_scheme, &[payload], &mut actual_bytes)
            .map_err(IntegrityError::from)?;
        if written != 32 || !ct_eq_32(&actual_bytes, &expected_bytes) {
            return Err(LmnkPackageError::ResourceDigestMismatch);
        }
    }

    Ok(verified)
}

/// Pure in-memory slice variant of [`verify_lmnkp_with_port`] performing zero filesystem I/O.
///
/// # Errors
/// Returns [`LmnkPackageError`] on any framing, validation-gate, integrity, resource, or `.lmnk 1.0`
/// spec failure.
pub fn verify_lmnkp_bytes_with_port(
    bytes: &[u8],
    policy: &IntegrityPolicy,
    digest_port: &dyn DigestPort,
    sig_port: &dyn SignatureVerifierPort,
) -> Result<VerifiedPackage, LmnkPackageError> {
    verify_lmnkp_with_port(bytes.to_vec(), policy, digest_port, sig_port)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::{CoreCryptoError, SigScheme};
    use crate::integrity_codec::digest_to_hex;
    use liminika_core::compute_crc32_ieee;

    #[derive(Clone, Copy)]
    struct StubCrypto;

    impl StubCrypto {
        fn digest_bytes(&self, data: &[u8]) -> [u8; 32] {
            let mut out = [0u8; 32];
            self.digest_chunks(HashScheme::Blake3, &[data], &mut out)
                .expect("digest");
            out
        }
    }

    impl DigestPort for StubCrypto {
        fn digest_chunks(
            &self,
            scheme: HashScheme,
            chunks: &[&[u8]],
            out: &mut [u8],
        ) -> Result<usize, CoreCryptoError> {
            let need = scheme.digest_len();
            if out.len() < need {
                return Err(CoreCryptoError::BufferTooSmall);
            }
            let mut acc = Vec::new();
            acc.extend_from_slice(&scheme.code_u16().to_le_bytes());
            for c in chunks {
                acc.extend_from_slice(&(c.len() as u64).to_le_bytes());
                acc.extend_from_slice(c);
            }
            for i in 0..8usize {
                acc.push(i as u8);
                let crc = compute_crc32_ieee(&acc);
                out[i * 4..(i + 1) * 4].copy_from_slice(&crc.to_le_bytes());
            }
            Ok(need)
        }
    }

    impl SignatureVerifierPort for StubCrypto {
        fn validate_public_key(
            &self,
            scheme: SigScheme,
            pubkey: &[u8],
        ) -> Result<(), CoreCryptoError> {
            if pubkey.len() != scheme.public_key_len() || pubkey.iter().all(|&b| b == 0) {
                return Err(CoreCryptoError::InvalidKey);
            }
            Ok(())
        }

        fn verify_strict(
            &self,
            _scheme: SigScheme,
            _pubkey: &[u8],
            _message: &[u8],
            _signature: &[u8],
        ) -> Result<(), CoreCryptoError> {
            Err(CoreCryptoError::SignatureVerificationFailed)
        }
    }

    #[test]
    fn pack_and_verify_lmnkp_canonical_store_zip_bytes_in_memory_roundtrip() {
        let crypto = StubCrypto;
        let payload = b"pure-in-memory-raw-immutable-asset-bytes";
        let blake_hex = digest_to_hex(&crypto.digest_bytes(payload));
        let src = format!(
            "lmnk 1.0\n\
             resource r_mem {{\n    path = \"assets/mem.bin\"\n    blake3 = \"{blake_hex}\"\n}}\n\
             space root {{\n    uses = r_mem\n}}\n"
        );
        let bytes = pack_lmnk_bytes_to_lmnkp_with_port(
            &src,
            &[("assets/mem.bin", payload.as_slice())],
            true,
            HashScheme::Blake3,
            &crypto,
            None,
        )
        .expect("pure in-memory pack");
        let verified = verify_lmnkp_bytes_with_port(
            &bytes,
            &IntegrityPolicy::RequireContentHash,
            &crypto,
            &crypto,
        )
        .expect("pure in-memory verify");
        let names: Vec<&str> = verified
            .archive
            .entries()
            .iter()
            .map(|e| e.name.as_str())
            .collect();
        assert_eq!(
            names,
            vec!["integrity.lmnkhash", "resources/r_mem.bin", "source.lmnk"]
        );
        let extracted = verified
            .extract_resource("r_mem")
            .expect("extract raw resource");
        assert_eq!(extracted, payload);
        // Confirm raw payload is stored directly (no nested LMNK container wrapper).
        assert!(!extracted.starts_with(b"LMNK"));
    }

    #[test]
    fn canonical_store_zip_rejects_surplus_entries_misaligned_resources_and_non_canonical_ts() {
        let crypto = StubCrypto;
        let src = "lmnk 1.0\nspace root {}\n";
        let valid =
            pack_lmnk_bytes_to_lmnkp_with_port(src, &[], false, HashScheme::Blake3, &crypto, None)
                .expect("pack valid");

        // 1a. Non-canonical DOS mod_time in first LFH + CD must be rejected fail-closed.
        let mut bad_time = valid.clone();
        bad_time[10] = 1;
        if let Some(cd_pos) = bad_time
            .windows(4)
            .position(|w| w == 0x0201_4B50u32.to_le_bytes())
        {
            bad_time[cd_pos + 12] = 1;
        }
        assert_eq!(
            verify_lmnkp_with_port(
                bad_time,
                &IntegrityPolicy::RequireContentHash,
                &crypto,
                &crypto
            )
            .unwrap_err(),
            LmnkPackageError::UnsupportedFeature
        );

        // 1b. Legacy zero DOS mod_date (0x0000 instead of 1980-01-01 0x0021) must fail closed.
        let mut zero_date = valid.clone();
        zero_date[12..14].copy_from_slice(&0x0000u16.to_le_bytes());
        if let Some(cd_pos) = zero_date
            .windows(4)
            .position(|w| w == 0x0201_4B50u32.to_le_bytes())
        {
            zero_date[cd_pos + 14..cd_pos + 16].copy_from_slice(&0x0000u16.to_le_bytes());
        }
        assert_eq!(
            verify_lmnkp_with_port(
                zero_date,
                &IntegrityPolicy::RequireContentHash,
                &crypto,
                &crypto
            )
            .unwrap_err(),
            LmnkPackageError::UnsupportedFeature
        );

        // 1c. Verify fixed canonical 1980-01-01 00:00:00 DOS timestamp and OS-neutral metadata.
        assert_eq!(&valid[10..12], &0x0000u16.to_le_bytes());
        assert_eq!(&valid[12..14], &0x0021u16.to_le_bytes());
        let cd_pos = valid
            .windows(4)
            .position(|w| w == 0x0201_4B50u32.to_le_bytes())
            .expect("CD header");
        assert_eq!(&valid[cd_pos + 4..cd_pos + 6], &20u16.to_le_bytes());
        assert_eq!(&valid[cd_pos + 12..cd_pos + 14], &0x0000u16.to_le_bytes());
        assert_eq!(&valid[cd_pos + 14..cd_pos + 16], &0x0021u16.to_le_bytes());
        assert_eq!(&valid[cd_pos + 36..cd_pos + 38], &0u16.to_le_bytes());
        assert_eq!(&valid[cd_pos + 38..cd_pos + 42], &0u32.to_le_bytes());

        // 2. Undeclared surplus entry in a resealed archive must fail closed.
        let mut b2 = LmnkPackageBuilder::new();
        b2.add_entry(LMNKP_ENTRY_SOURCE, src.as_bytes().to_vec(), false)
            .unwrap();
        b2.add_entry("surplus/hidden.txt", b"extra".to_vec(), false)
            .unwrap();
        let surplus_zip = b2
            .build_sealed_with_port(HashScheme::Blake3, &crypto, None)
            .unwrap();
        assert_eq!(
            verify_lmnkp_with_port(
                surplus_zip,
                &IntegrityPolicy::RequireContentHash,
                &crypto,
                &crypto
            )
            .unwrap_err(),
            LmnkPackageError::MalformedArchive
        );

        // 3. Unaligned resource entry (`align_64 = false`) fails with AlignmentViolation
        //    at both ZIP parse time and full verification.
        let raw_payload = b"unaligned-resource-bytes";
        let hex = digest_to_hex(&crypto.digest_bytes(raw_payload));
        let res_src = format!(
            "lmnk 1.0\nresource r0 {{\n    path = \"r0.bin\"\n    blake3 = \"{hex}\"\n}}\nspace root {{ uses = r0 }}\n"
        );
        let mut b_unaligned = LmnkPackageBuilder::new();
        b_unaligned
            .add_entry(LMNKP_ENTRY_SOURCE, res_src.into_bytes(), false)
            .unwrap();
        b_unaligned
            .add_entry("resources/r0.bin", raw_payload.to_vec(), false)
            .unwrap();
        let unaligned_zip = b_unaligned
            .build_sealed_with_port(HashScheme::Blake3, &crypto, None)
            .unwrap();
        assert_eq!(
            LmnkPackageOwned::from_bytes(unaligned_zip.clone()).unwrap_err(),
            LmnkPackageError::AlignmentViolation
        );
        assert_eq!(
            verify_lmnkp_with_port(
                unaligned_zip,
                &IntegrityPolicy::RequireContentHash,
                &crypto,
                &crypto
            )
            .unwrap_err(),
            LmnkPackageError::AlignmentViolation
        );
    }

    #[test]
    fn zip_builder_is_order_invariant_and_blocks_case_dir_and_unicode_collisions() {
        let crypto = StubCrypto;
        let entries_a = [
            ("resources/zeta.bin", b"zeta-payload".to_vec(), true),
            ("source.lmnk", b"lmnk 1.0\nspace r {}\n".to_vec(), false),
            ("resources/alpha.bin", b"alpha-payload".to_vec(), true),
            ("notes/readme.txt", b"hello".to_vec(), false),
        ];
        let entries_b = [
            ("notes/readme.txt", b"hello".to_vec(), false),
            ("resources/alpha.bin", b"alpha-payload".to_vec(), true),
            ("source.lmnk", b"lmnk 1.0\nspace r {}\n".to_vec(), false),
            ("resources/zeta.bin", b"zeta-payload".to_vec(), true),
        ];

        let mut ba = LmnkPackageBuilder::new();
        for (name, data, align) in entries_a {
            ba.add_entry(name, data, align).expect("add A");
        }
        let mut bb = LmnkPackageBuilder::new();
        for (name, data, align) in entries_b {
            bb.add_entry(name, data, align).expect("add B");
        }

        let raw_a = ba.build().expect("build A");
        let raw_b = bb.build().expect("build B");
        assert_eq!(raw_a, raw_b, "unsigned ZIP bytes must be order-invariant");

        let sealed_a = ba
            .build_sealed_with_port(HashScheme::Blake3, &crypto, None)
            .expect("sealed A");
        let sealed_b = bb
            .build_sealed_with_port(HashScheme::Blake3, &crypto, None)
            .expect("sealed B");
        assert_eq!(
            sealed_a, sealed_b,
            "sealed ZIP bytes must be order-invariant"
        );

        let parsed = LmnkPackageOwned::from_bytes(sealed_a).expect("parse canonical sealed zip");
        let names: Vec<&str> = parsed.entries().iter().map(|e| e.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "integrity.lmnkhash",
                "notes/readme.txt",
                "resources/alpha.bin",
                "resources/zeta.bin",
                "source.lmnk",
            ]
        );

        // Intermediate directory ASCII case-folding collision must fail closed.
        let mut dir_case = LmnkPackageBuilder::new();
        dir_case
            .add_entry("resources/a.bin", b"1".to_vec(), false)
            .expect("first dir entry");
        assert!(matches!(
            dir_case.add_entry("Resources/b.bin", b"2".to_vec(), false),
            Err(LmnkPackageError::InvalidEntryName(_))
        ));

        // File-vs-directory prefix collision must fail closed.
        let mut file_dir = LmnkPackageBuilder::new();
        file_dir
            .add_entry("resources", b"1".to_vec(), false)
            .expect("file entry");
        assert!(matches!(
            file_dir.add_entry("resources/a.bin", b"2".to_vec(), false),
            Err(LmnkPackageError::InvalidEntryName(_))
        ));

        // Unicode NFD/NFC entry names must fail closed.
        let mut uni = LmnkPackageBuilder::new();
        assert!(matches!(
            uni.add_entry("cafe\u{0301}.txt", b"nfd".to_vec(), false),
            Err(LmnkPackageError::InvalidEntryName(_))
        ));
        assert!(matches!(
            uni.add_entry("caf\u{00E9}.txt", b"nfc".to_vec(), false),
            Err(LmnkPackageError::InvalidEntryName(_))
        ));

        // Forged unsorted ZIP (swapped entry names "b.bin" before "a.bin") must fail decode.
        let mut sorted_b = LmnkPackageBuilder::new();
        sorted_b
            .add_entry("a.bin", b"1".to_vec(), false)
            .expect("a");
        sorted_b
            .add_entry("b.bin", b"2".to_vec(), false)
            .expect("b");
        let mut forged = sorted_b.build().expect("build sorted");
        for idx in 0..forged.len().saturating_sub(5) {
            if &forged[idx..idx + 5] == b"a.bin" {
                forged[idx] = b'b';
            } else if &forged[idx..idx + 5] == b"b.bin" {
                forged[idx] = b'a';
            }
        }
        assert_eq!(
            LmnkPackageOwned::from_bytes(forged).unwrap_err(),
            LmnkPackageError::MalformedArchive
        );

        // Forged decode-side directory case-folding collision must also fail closed.
        let mut forged_case_b = LmnkPackageBuilder::new();
        forged_case_b
            .add_entry("Xesources/a.bin", b"1".to_vec(), false)
            .expect("Xesources");
        forged_case_b
            .add_entry("resources/b.bin", b"2".to_vec(), false)
            .expect("resources");
        let mut forged_case = forged_case_b.build().expect("build disjoint");
        for idx in 0..forged_case.len().saturating_sub(9) {
            if &forged_case[idx..idx + 9] == b"Xesources" {
                forged_case[idx] = b'R';
            }
        }
        assert!(matches!(
            LmnkPackageOwned::from_bytes(forged_case),
            Err(LmnkPackageError::InvalidEntryName(_))
        ));
    }

    #[test]
    fn four_element_lmnkp_base_lmnkb_stage1_cache_reject_alignment_and_surplus_guard() {
        use crate::base_artifact::{BaseArtifactPolicy, encode_lmnkb_with_port};
        use crate::provenance::{ArtifactOriginKind, ArtifactProvenance};
        use liminika_core::{
            CONTAINER_DOMAIN_TAG_FORK_MIN, CONTAINER_FLAG_LOCAL, CONTAINER_PROFILE_BASE,
            SectionInput,
        };

        let crypto = StubCrypto;
        let payload = b"four-element-resource-bytes";
        let blake_hex = digest_to_hex(&crypto.digest_bytes(payload));
        let src = format!(
            "lmnk 1.0\n\
             resource r_four {{\n    path = \"assets/r_four.bin\"\n    blake3 = \"{blake_hex}\"\n}}\n\
             space root {{\n    uses = r_four\n    port p0 {{ role = anchor }}\n}}\n"
        );
        let fork_tag = CONTAINER_DOMAIN_TAG_FORK_MIN + 7;
        let prov = ArtifactProvenance::new_root(
            ArtifactOriginKind::Authored,
            fork_tag,
            "MIT",
            "liminika-pkg-test",
        )
        .expect("prov");
        let base_secs = [SectionInput {
            kind: 0x0500,
            flags: 0,
            payload: b"embedded-base-payload",
        }];
        let base_bytes =
            encode_lmnkb_with_port(fork_tag, 0, &prov, &base_secs, &crypto, None).expect("base");

        // 1. Valid 4-element bundle roundtrip: source.lmnk + 64B-aligned base.lmnkb + resources +
        //    integrity.lmnkhash.
        let pkg = pack_lmnk_bytes_with_base_to_lmnkp_with_port(
            &src,
            Some(&base_bytes),
            &[("assets/r_four.bin", payload.as_slice())],
            true,
            HashScheme::Blake3,
            &crypto,
            None,
        )
        .expect("pack 4-element");
        let verified = verify_lmnkp_with_port(
            pkg.clone(),
            &IntegrityPolicy::RequireContentHash,
            &crypto,
            &crypto,
        )
        .expect("verify 4-element");
        let base_verified = verified
            .base_artifact
            .as_ref()
            .expect("base_artifact present");
        assert_eq!(base_verified.header.domain_tag, fork_tag);
        assert_eq!(base_verified.provenance.declared_license_spdx, "MIT");
        assert_eq!(
            verified.extract_base_lmnkb().expect("extract base"),
            Some(base_bytes.as_slice())
        );
        let base_entry = verified
            .archive
            .entries()
            .iter()
            .find(|e| e.name == LMNKP_ENTRY_BASE)
            .expect("base entry");
        assert_eq!(base_entry.data_offset & 63, 0);

        // 2. Stage 1 rejects .lmnkc (LocalContamination) and nested .lmnkp (MalformedArchive).
        let mut bad_cache = LmnkPackageBuilder::new();
        assert_eq!(
            bad_cache
                .add_entry("cache/artifact.lmnkc", b"not-even-magic".to_vec(), false)
                .unwrap_err(),
            LmnkPackageError::LocalContamination
        );
        assert_eq!(
            bad_cache
                .add_entry("CACHE/UPPER.LMNKC", b"upper".to_vec(), false)
                .unwrap_err(),
            LmnkPackageError::LocalContamination
        );
        assert_eq!(
            bad_cache
                .add_entry("nested/inner.lmnkp", b"PK".to_vec(), false)
                .unwrap_err(),
            LmnkPackageError::MalformedArchive
        );

        // 3. Unaligned base.lmnkb (align_64 = false) fails closed with AlignmentViolation on load.
        let mut unaligned_b = LmnkPackageBuilder::new();
        unaligned_b
            .add_source_lmnk(src.as_bytes().to_vec())
            .expect("src");
        unaligned_b
            .add_entry(LMNKP_ENTRY_BASE, base_bytes.clone(), false)
            .expect("unaligned base staged");
        let unaligned_pkg = unaligned_b
            .build_sealed_with_port(HashScheme::Blake3, &crypto, None)
            .expect("build unaligned");
        assert_eq!(
            verify_lmnkp_with_port(
                unaligned_pkg,
                &IntegrityPolicy::RequireContentHash,
                &crypto,
                &crypto,
            )
            .unwrap_err(),
            LmnkPackageError::AlignmentViolation
        );

        // 4. Surplus .lmnkb path (extra.lmnkb) fails closed (CELL-17 zero surplus entries).
        let mut surplus_b = LmnkPackageBuilder::new();
        surplus_b
            .add_source_lmnk(src.as_bytes().to_vec())
            .expect("src");
        surplus_b
            .add_resource_bytes("r_four", payload.to_vec())
            .expect("res");
        surplus_b
            .add_entry("extra.lmnkb", base_bytes.clone(), true)
            .expect("extra base");
        let surplus_pkg = surplus_b
            .build_sealed_with_port(HashScheme::Blake3, &crypto, None)
            .expect("build surplus");
        assert_eq!(
            verify_lmnkp_with_port(
                surplus_pkg,
                &IntegrityPolicy::RequireContentHash,
                &crypto,
                &crypto,
            )
            .unwrap_err(),
            LmnkPackageError::MalformedArchive
        );

        // 5. Tampered embedded base.lmnkb (1-bit flip inside base payload, then re-sealed at ZIP level)
        //    must still fail closed via unified Lv.2 .lmnkb verification.
        let mut bad_base = base_bytes;
        let flip_pos = bad_base.len() - 64;
        bad_base[flip_pos] ^= 0x01;
        let mut tam_b = LmnkPackageBuilder::new();
        tam_b.add_source_lmnk(src.as_bytes().to_vec()).expect("src");
        tam_b
            .add_resource_bytes("r_four", payload.to_vec())
            .expect("res");
        // Container CRC32 catches flip immediately in Stage 2 or Lv.2 verify.
        assert!(tam_b.add_base_lmnkb(bad_base).is_err());

        // 6. Local-tainted CONTAINER_FLAG_LOCAL .lmnkb is rejected as LocalContamination.
        let prov_bytes = prov.to_le_bytes(true).expect("prov bytes");
        let local_secs = [SectionInput {
            kind: liminika_core::SECTION_KIND_PROVENANCE,
            flags: 0,
            payload: &prov_bytes,
        }];
        let local_base = crate::integrity_codec::seal_container_sections_with_port(
            CONTAINER_PROFILE_BASE,
            CONTAINER_FLAG_LOCAL,
            0,
            fork_tag,
            &local_secs,
            &crypto,
            None,
        )
        .expect("local base");
        assert_eq!(
            pack_lmnk_bytes_with_base_to_lmnkp_with_port(
                &src,
                Some(&local_base),
                &[("assets/r_four.bin", payload.as_slice())],
                true,
                HashScheme::Blake3,
                &crypto,
                None,
            )
            .unwrap_err(),
            LmnkPackageError::LocalContamination
        );
        let _ = BaseArtifactPolicy::RequireContentHash;
    }
}
