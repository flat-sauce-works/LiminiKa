// name: substrate/interpretation/runtime/src/integrity_codec.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` canonical cryptographic integrity transcript framing and verification over
//! [`StateSealCipher`], [`PackageSignaturePort`], and [`KeyProvider`] (`0` external deps,
//! `0 std::fs`, `0 unsafe`, WASM-compatible).
//!
//! Defines the domain-separated container (`0xFF01`/`0xFF02`/`0xFF03`) and `.lmnkp` archive
//! digest/signature framing rules while delegating actual cryptographic primitives strictly to
//! `platform/crypto` implementations of the `R1` ports.

use std::fmt;

use liminika_core::{
    CONTAINER_HEADER_BYTES, CONTAINER_RESERVED_LEN, CONTAINER_SIGNATURE, CONTAINER_VERSION_V09,
    ContainerError, ContainerHeader, ContainerView, SEC_OFF_FLAGS, SEC_OFF_LENGTH, SEC_OFF_OFFSET,
    SECTION_ENTRY_BYTES, SECTION_KIND_BLAKE3_DIGEST, SECTION_KIND_CONTENT_HASH,
    SECTION_KIND_SIGNATURE, SectionInput, encode_container, required_container_len,
};

use crate::clock::WallClockSec;
use crate::path_policy::PathGuardError;
use crate::ports::{
    CryptoPortError, HashAlgorithm, IntegrityFailureKind, KeyProvider, PackageSignaturePort,
    StateSealCipher, StorageError,
};

/// Exact byte length of a SHA-256 (`0xFF01`) or BLAKE3 (`0xFF03`) content digest (`32`).
pub const CONTENT_HASH_BYTES: usize = 32;

/// Exact byte length of an Ed25519 `Signature` (`0xFF02`) payload (`64`).
pub const SIGNATURE_BYTES: usize = 64;

/// Exact byte length of an Ed25519 verifying public key (`32`).
pub const PUBLIC_KEY_BYTES: usize = 32;

/// Exact byte length of an Ed25519 secret signing seed (`32`).
pub const SECRET_KEY_SEED_BYTES: usize = 32;

/// Canonical `.lmnkp` archive entry name for SHA-256 content hash (`32` raw bytes).
pub const ARCHIVE_ENTRY_SHA256: &str = "integrity.sha256";

/// Canonical `.lmnkp` archive entry name for BLAKE3 content hash (`32` raw bytes).
pub const ARCHIVE_ENTRY_BLAKE3: &str = "integrity.blake3";

/// Canonical `.lmnkp` archive entry name for detached Ed25519 signature (`64` raw bytes).
pub const ARCHIVE_ENTRY_SIGNATURE: &str = "signature.ed25519";

const CONTAINER_HASH_DOMAIN: &[u8] = b"LMNK-V07-CONTENT-HASH-V1\0";
const CONTAINER_SIG_DOMAIN: &[u8] = b"LMNK-V07-SIGNATURE-V2\0";
const ARCHIVE_HASH_DOMAIN: &[u8] = b"LMNKP-V07-CONTENT-HASH-V1\0";
const ARCHIVE_SIG_DOMAIN: &[u8] = b"LMNKP-V07-SIGNATURE-V2\0";
const MAX_BOUND_SIG_MESSAGE_BYTES: usize = 64;

const _: () = {
    assert!(CONTAINER_SIG_DOMAIN.len() + 2 + CONTENT_HASH_BYTES <= MAX_BOUND_SIG_MESSAGE_BYTES);
    assert!(ARCHIVE_SIG_DOMAIN.len() + 2 + CONTENT_HASH_BYTES <= MAX_BOUND_SIG_MESSAGE_BYTES);
};

/// Cryptographic trust level established after verifying an artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrityTrustLevel {
    /// Artifact carries neither a content hash nor a signature (permitted only by `AllowUnsigned`).
    Unsigned,
    /// Artifact carries a verified SHA-256 (`0xFF01`) or BLAKE3 (`0xFF03`) content hash.
    ContentHashVerified,
    /// Artifact carries both a verified content hash and a strictly verified Ed25519 signature
    /// bound to the exact [`HashAlgorithm`] and trusted [`VerifyingPublicKey`].
    SignatureVerified,
}

impl fmt::Display for IntegrityTrustLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsigned => f.write_str("Unsigned"),
            Self::ContentHashVerified => f.write_str("ContentHashVerified"),
            Self::SignatureVerified => f.write_str("SignatureVerified"),
        }
    }
}

/// Caller-enforced verification policy for Container v3 (`0x0000_0900`) `LMNK` binary containers
/// and `.lmnkp` packages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrityPolicy {
    /// Allows unsigned local artifacts while still failing closed on tampered integrity payloads.
    AllowUnsigned,
    /// Requires a valid SHA-256 or BLAKE3 content hash; rejects unsigned artifacts.
    RequireContentHash,
    /// Requires both a valid content hash and strict Ed25519 signature by the given key.
    RequireSignature(VerifyingPublicKey),
}

/// Verification summary emitted by container and archive integrity checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntegrityReport {
    /// Established trust level.
    pub trust_level: IntegrityTrustLevel,
    /// Hash algorithm verified (defaults to [`HashAlgorithm::Blake3`] when unsigned).
    pub algorithm: HashAlgorithm,
    /// Recomputed canonical 32-byte content hash.
    pub computed_hash: [u8; CONTENT_HASH_BYTES],
    /// Embedded content hash if present.
    pub embedded_hash: Option<[u8; CONTENT_HASH_BYTES]>,
    /// Embedded `0xFF02` / `signature.ed25519` signature if present.
    pub embedded_signature: Option<[u8; SIGNATURE_BYTES]>,
}

/// Structured fail-closed error returned by cryptographic integrity operations (`Copy`, zero
/// raw strings; satisfies `EA-04` `NoRawStringInSecurityError`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrityError {
    /// Underlying `Lv.2` container framing or CRC32 error.
    Container(ContainerError),
    /// Path guard rejection during key file I/O.
    PathGuard(PathGuardError),
    /// Coarse OS I/O error kind during key file I/O.
    Io(std::io::ErrorKind),
    /// OS entropy source failed or returned degenerate all-zero entropy.
    RngFailed,
    /// Key bytes had an invalid length, weak curve point, or all-zero seed.
    InvalidKey,
    /// Integrity payload had an unexpected length, non-zero flags, bad order, or dual hashes.
    MalformedPayload,
    /// Signature appeared without a paired SHA-256 (`0xFF01`) or BLAKE3 (`0xFF03`) digest.
    SignatureWithoutContentHash,
    /// Embedded content hash disagreed with the recomputed canonical transcript hash.
    ContentHashMismatch,
    /// Strict Ed25519 signature verification failed (including cross-algorithm swap).
    SignatureVerificationFailed,
    /// Artifact did not meet the caller's minimum [`IntegrityPolicy`].
    PolicyRequirementUnmet,
}

impl fmt::Display for IntegrityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Container(e) => write!(f, "container error: {e:?}"),
            Self::PathGuard(e) => write!(f, "path guard error: {e}"),
            Self::Io(kind) => write!(f, "integrity I/O error: {kind:?}"),
            Self::RngFailed => f.write_str("CSPRNG entropy error"),
            Self::InvalidKey => f.write_str("invalid or weak Ed25519 key material"),
            Self::MalformedPayload => f.write_str("malformed cryptographic integrity payload"),
            Self::SignatureWithoutContentHash => {
                f.write_str("signature 0xFF02 present without content hash (0xFF01 or 0xFF03)")
            }
            Self::ContentHashMismatch => f.write_str("cryptographic content hash mismatch"),
            Self::SignatureVerificationFailed => {
                f.write_str("Ed25519 verify_strict signature verification failed")
            }
            Self::PolicyRequirementUnmet => f.write_str("integrity policy requirement unmet"),
        }
    }
}

impl std::error::Error for IntegrityError {}

impl From<ContainerError> for IntegrityError {
    fn from(e: ContainerError) -> Self {
        Self::Container(e)
    }
}

impl From<PathGuardError> for IntegrityError {
    fn from(e: PathGuardError) -> Self {
        Self::PathGuard(e)
    }
}

impl From<CryptoPortError> for IntegrityError {
    fn from(e: CryptoPortError) -> Self {
        match e {
            CryptoPortError::RngFailed => Self::RngFailed,
            CryptoPortError::InvalidKey => Self::InvalidKey,
            CryptoPortError::SignatureVerificationFailed => Self::SignatureVerificationFailed,
            CryptoPortError::MalformedPayload => Self::MalformedPayload,
        }
    }
}

impl From<StorageError> for IntegrityError {
    fn from(e: StorageError) -> Self {
        match e {
            StorageError::PathGuard(pg) => Self::PathGuard(pg),
            StorageError::TransientIo(kind) => Self::Io(kind),
            StorageError::LimitExceeded => Self::InvalidKey,
            StorageError::IntegrityUndefined(IntegrityFailureKind::RngFailed) => Self::RngFailed,
            StorageError::IntegrityUndefined(IntegrityFailureKind::InvalidKey) => Self::InvalidKey,
            StorageError::IntegrityUndefined(IntegrityFailureKind::ContentHashMismatch) => {
                Self::ContentHashMismatch
            }
            StorageError::IntegrityUndefined(IntegrityFailureKind::SignatureVerificationFailed) => {
                Self::SignatureVerificationFailed
            }
            StorageError::IntegrityUndefined(IntegrityFailureKind::SignatureWithoutContentHash) => {
                Self::SignatureWithoutContentHash
            }
            StorageError::IntegrityUndefined(IntegrityFailureKind::PolicyRequirementUnmet) => {
                Self::PolicyRequirementUnmet
            }
            StorageError::IntegrityUndefined(_) => Self::MalformedPayload,
            StorageError::AlreadyExists
            | StorageError::EphemeralPersistDenied
            | StorageError::Acl(_) => Self::Io(std::io::ErrorKind::PermissionDenied),
        }
    }
}

/// Validated 32-byte Ed25519 verifying public key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VerifyingPublicKey([u8; PUBLIC_KEY_BYTES]);

impl VerifyingPublicKey {
    /// Validates and wraps a 32-byte verifying public key using `sig_port`.
    ///
    /// # Errors
    /// Returns [`IntegrityError::InvalidKey`] if `bytes` fails curve or weak-key validation.
    pub fn from_bytes_with_port(
        bytes: [u8; PUBLIC_KEY_BYTES],
        sig_port: &dyn PackageSignaturePort,
    ) -> Result<Self, IntegrityError> {
        sig_port.validate_public_key(&bytes)?;
        Ok(Self(bytes))
    }

    /// Parses and validates a public key from a raw byte slice using `sig_port`.
    ///
    /// # Errors
    /// Returns [`IntegrityError::InvalidKey`] if length is not `32` or key validation fails.
    pub fn from_slice_with_port(
        bytes: &[u8],
        sig_port: &dyn PackageSignaturePort,
    ) -> Result<Self, IntegrityError> {
        let arr: [u8; PUBLIC_KEY_BYTES] =
            bytes.try_into().map_err(|_| IntegrityError::InvalidKey)?;
        Self::from_bytes_with_port(arr, sig_port)
    }

    /// Constructs a [`VerifyingPublicKey`] from raw bytes already validated by a trusted
    /// [`KeyProvider`] (internal/platform constructor).
    #[inline(always)]
    #[must_use]
    pub const fn from_validated_raw(bytes: [u8; PUBLIC_KEY_BYTES]) -> Self {
        Self(bytes)
    }

    /// Returns the raw 32-byte public key.
    #[inline(always)]
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; PUBLIC_KEY_BYTES] {
        &self.0
    }
}

/// Fixed-stack domain-separated signature message buffer (`<= 64 B`, zero heap alloc).
pub struct BoundSigMessage {
    buf: [u8; MAX_BOUND_SIG_MESSAGE_BYTES],
    len: usize,
}

impl BoundSigMessage {
    /// Borrows the exact domain-separated bytes to sign or verify.
    #[inline(always)]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

fn build_bound_sig_message(
    domain: &[u8],
    algo: HashAlgorithm,
    digest: &[u8; CONTENT_HASH_BYTES],
) -> BoundSigMessage {
    let total = domain.len() + 2 + CONTENT_HASH_BYTES;
    debug_assert!(total <= MAX_BOUND_SIG_MESSAGE_BYTES);
    let mut buf = [0u8; MAX_BOUND_SIG_MESSAGE_BYTES];
    buf[..domain.len()].copy_from_slice(domain);
    let algo_start = domain.len();
    buf[algo_start..algo_start + 2].copy_from_slice(&algo.section_kind().to_le_bytes());
    let digest_start = algo_start + 2;
    buf[digest_start..total].copy_from_slice(digest);
    BoundSigMessage { buf, len: total }
}

/// Builds the canonical container signature transcript bound to `algo.section_kind()`.
#[must_use]
pub fn build_container_sig_message(
    algo: HashAlgorithm,
    content_hash: &[u8; CONTENT_HASH_BYTES],
) -> BoundSigMessage {
    build_bound_sig_message(CONTAINER_SIG_DOMAIN, algo, content_hash)
}

/// Builds the canonical `.lmnkp` archive signature transcript bound to `algo.section_kind()`.
#[must_use]
pub fn build_archive_sig_message(
    algo: HashAlgorithm,
    content_hash: &[u8; CONTENT_HASH_BYTES],
) -> BoundSigMessage {
    build_bound_sig_message(ARCHIVE_SIG_DOMAIN, algo, content_hash)
}

/// Encodes a 32-byte digest as lowercase hexadecimal (64 ASCII characters).
#[must_use]
pub fn digest_to_hex(digest: &[u8; CONTENT_HASH_BYTES]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(CONTENT_HASH_BYTES * 2);
    for &b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Parses a 64-character ASCII hexadecimal digest into 32 raw bytes.
///
/// # Errors
/// Returns [`IntegrityError::MalformedPayload`] if length is not `64` or any nibble is non-hex.
pub fn parse_hex_digest(hex: &str) -> Result<[u8; CONTENT_HASH_BYTES], IntegrityError> {
    if hex.len() != CONTENT_HASH_BYTES * 2 {
        return Err(IntegrityError::MalformedPayload);
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; CONTENT_HASH_BYTES];
    for i in 0..CONTENT_HASH_BYTES {
        let hi = decode_hex_nibble(bytes[i * 2])?;
        let lo = decode_hex_nibble(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn decode_hex_nibble(b: u8) -> Result<u8, IntegrityError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(IntegrityError::MalformedPayload),
    }
}

fn is_security_section_kind(kind: u16) -> bool {
    matches!(
        kind,
        SECTION_KIND_CONTENT_HASH | SECTION_KIND_SIGNATURE | SECTION_KIND_BLAKE3_DIGEST
    )
}

/// Computes the canonical domain-separated digest over container header invariants and
/// non-security sections in exact container order via `cipher`.
#[must_use]
pub fn compute_container_digest_with_port(
    algo: HashAlgorithm,
    header: &ContainerHeader,
    sections: &[SectionInput<'_>],
    cipher: &dyn StateSealCipher,
) -> [u8; CONTENT_HASH_BYTES] {
    let mut prefix = Vec::with_capacity(CONTAINER_HASH_DOMAIN.len() + 26 + sections.len() * 12);
    prefix.extend_from_slice(CONTAINER_HASH_DOMAIN);
    prefix.extend_from_slice(&algo.section_kind().to_le_bytes());
    prefix.extend_from_slice(&header.signature.to_le_bytes());
    prefix.extend_from_slice(&header.version.to_le_bytes());
    prefix.extend_from_slice(&header.topology_crc32.to_le_bytes());
    prefix.extend_from_slice(&header.container_flags.to_le_bytes());
    prefix.extend_from_slice(&header.timestamp_epoch_sec.to_le_bytes());

    let mut sec_headers: Vec<[u8; 12]> = Vec::with_capacity(sections.len());
    let mut non_sec_payloads: Vec<&[u8]> = Vec::with_capacity(sections.len());
    for sec in sections {
        if is_security_section_kind(sec.kind) {
            continue;
        }
        let mut sh = [0u8; 12];
        sh[0..2].copy_from_slice(&sec.kind.to_le_bytes());
        sh[2..4].copy_from_slice(&sec.flags.to_le_bytes());
        sh[4..12].copy_from_slice(&(sec.payload.len() as u64).to_le_bytes());
        sec_headers.push(sh);
        non_sec_payloads.push(sec.payload);
    }

    let mut chunks: Vec<&[u8]> = Vec::with_capacity(1 + sec_headers.len() * 2);
    chunks.push(&prefix);
    for (sh, payload) in sec_headers.iter().zip(non_sec_payloads.iter()) {
        chunks.push(sh.as_slice());
        chunks.push(*payload);
    }
    cipher.digest_chunks(algo, &chunks)
}

/// Computes the canonical domain-separated digest over `.lmnkp` archive entries sorted by UTF-8
/// entry name (excluding integrity/signature entries) via `cipher`.
#[must_use]
pub fn compute_archive_entries_digest_with_port(
    algo: HashAlgorithm,
    entries: &[(&str, &[u8])],
    cipher: &dyn StateSealCipher,
) -> [u8; CONTENT_HASH_BYTES] {
    let mut filtered: Vec<(&str, &[u8])> = entries
        .iter()
        .copied()
        .filter(|&(name, _)| {
            name != ARCHIVE_ENTRY_SHA256
                && name != ARCHIVE_ENTRY_BLAKE3
                && name != ARCHIVE_ENTRY_SIGNATURE
        })
        .collect();
    filtered.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

    let mut prefix = Vec::with_capacity(ARCHIVE_HASH_DOMAIN.len() + 2);
    prefix.extend_from_slice(ARCHIVE_HASH_DOMAIN);
    prefix.extend_from_slice(&algo.section_kind().to_le_bytes());

    let mut lens: Vec<[u8; 16]> = Vec::with_capacity(filtered.len());
    for &(name, payload) in &filtered {
        let mut pair = [0u8; 16];
        pair[0..8].copy_from_slice(&(name.len() as u64).to_le_bytes());
        pair[8..16].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        lens.push(pair);
    }

    let mut chunks: Vec<&[u8]> = Vec::with_capacity(1 + filtered.len() * 4);
    chunks.push(&prefix);
    for (idx, &(name, payload)) in filtered.iter().enumerate() {
        chunks.push(&lens[idx][0..8]);
        chunks.push(name.as_bytes());
        chunks.push(&lens[idx][8..16]);
        chunks.push(payload);
    }
    cipher.digest_chunks(algo, &chunks)
}

/// Encodes `sections` into a 64-byte-aligned `Lv.2` `LMNK` container sealed via `cipher` and
/// optional `signing_key`.
///
/// # Errors
/// Returns [`IntegrityError`] if `sections` pre-populate security kinds or violate container limits.
pub fn seal_container_sections_with_port(
    algo: HashAlgorithm,
    container_flags: u32,
    topology_crc32: u32,
    timestamp: WallClockSec,
    sections: &[SectionInput<'_>],
    cipher: &dyn StateSealCipher,
    signing_key: Option<&dyn KeyProvider>,
) -> Result<Vec<u8>, IntegrityError> {
    for sec in sections {
        if is_security_section_kind(sec.kind) {
            return Err(IntegrityError::MalformedPayload);
        }
    }
    let timestamp_epoch_sec = timestamp.raw();
    let pseudo_header = ContainerHeader {
        signature: CONTAINER_SIGNATURE,
        version: CONTAINER_VERSION_V09,
        topology_crc32,
        container_flags,
        total_size: 0,
        timestamp_epoch_sec,
        section_table_offset: CONTAINER_HEADER_BYTES as u32,
        section_count: 0,
        header_size: CONTAINER_HEADER_BYTES as u16,
        section_table_crc32: 0,
        reserved_future: [0; CONTAINER_RESERVED_LEN],
        header_crc32: 0,
    };
    let hash = compute_container_digest_with_port(algo, &pseudo_header, sections, cipher);
    let sig_opt = signing_key.map(|kp| {
        let msg = build_container_sig_message(algo, &hash);
        kp.sign_message(msg.as_bytes())
    });

    let mut all_sections: Vec<SectionInput<'_>> = Vec::with_capacity(sections.len() + 2);
    all_sections.extend_from_slice(sections);
    all_sections.push(SectionInput {
        kind: algo.section_kind(),
        flags: 0,
        payload: &hash,
    });
    if let Some(ref sig) = sig_opt {
        all_sections.push(SectionInput {
            kind: SECTION_KIND_SIGNATURE,
            flags: 0,
            payload: sig,
        });
    }

    let req_len = required_container_len(&all_sections)?;
    let mut out = vec![0u8; req_len];
    let written = encode_container(
        container_flags,
        topology_crc32,
        timestamp_epoch_sec,
        &all_sections,
        &mut out,
    )?;
    out.truncate(written);
    Ok(out)
}

/// Parses a Container v3 (`0x0000_0900`) `LMNK` binary container and verifies its digest and
/// optional signature fail-closed via `cipher` and `sig_port`.
///
/// # Errors
/// Returns [`IntegrityError`] on container corruption, tampering, conflicting dual hashes,
/// standalone signatures, algorithm downgrade/swap, or unmet [`IntegrityPolicy`].
pub fn verify_container_integrity_with_port(
    bytes: &[u8],
    policy: &IntegrityPolicy,
    cipher: &dyn StateSealCipher,
    sig_port: &dyn PackageSignaturePort,
) -> Result<IntegrityReport, IntegrityError> {
    let view = ContainerView::parse(bytes)?;
    let header = view.header();

    let mut non_security: Vec<SectionInput<'_>> = Vec::with_capacity(view.section_count());
    let mut embedded_sha256: Option<[u8; CONTENT_HASH_BYTES]> = None;
    let mut embedded_blake3: Option<[u8; CONTENT_HASH_BYTES]> = None;
    let mut embedded_signature: Option<[u8; SIGNATURE_BYTES]> = None;

    let mut seen_security_section = false;
    for idx in 0..view.section_count() {
        let entry_off = CONTAINER_HEADER_BYTES + idx * SECTION_ENTRY_BYTES;
        let rec = bytes
            .get(entry_off..entry_off + SECTION_ENTRY_BYTES)
            .ok_or(ContainerError::Corrupted)?;
        let kind = u16::from_le_bytes([rec[0], rec[1]]);
        let flags = u16::from_le_bytes([rec[SEC_OFF_FLAGS], rec[SEC_OFF_FLAGS + 1]]);
        let start = u32::from_le_bytes([
            rec[SEC_OFF_OFFSET],
            rec[SEC_OFF_OFFSET + 1],
            rec[SEC_OFF_OFFSET + 2],
            rec[SEC_OFF_OFFSET + 3],
        ]) as usize;
        let len = u32::from_le_bytes([
            rec[SEC_OFF_LENGTH],
            rec[SEC_OFF_LENGTH + 1],
            rec[SEC_OFF_LENGTH + 2],
            rec[SEC_OFF_LENGTH + 3],
        ]) as usize;
        let end = start.checked_add(len).ok_or(ContainerError::Corrupted)?;
        let payload = bytes.get(start..end).ok_or(ContainerError::Corrupted)?;
        if kind == SECTION_KIND_CONTENT_HASH {
            if flags != 0 {
                return Err(IntegrityError::MalformedPayload);
            }
            seen_security_section = true;
            let arr: [u8; CONTENT_HASH_BYTES] = payload
                .try_into()
                .map_err(|_| IntegrityError::MalformedPayload)?;
            if embedded_sha256.is_some() {
                return Err(IntegrityError::MalformedPayload);
            }
            embedded_sha256 = Some(arr);
        } else if kind == SECTION_KIND_BLAKE3_DIGEST {
            if flags != 0 {
                return Err(IntegrityError::MalformedPayload);
            }
            seen_security_section = true;
            let arr: [u8; CONTENT_HASH_BYTES] = payload
                .try_into()
                .map_err(|_| IntegrityError::MalformedPayload)?;
            if embedded_blake3.is_some() {
                return Err(IntegrityError::MalformedPayload);
            }
            embedded_blake3 = Some(arr);
        } else if kind == SECTION_KIND_SIGNATURE {
            if flags != 0 {
                return Err(IntegrityError::MalformedPayload);
            }
            seen_security_section = true;
            let arr: [u8; SIGNATURE_BYTES] = payload
                .try_into()
                .map_err(|_| IntegrityError::MalformedPayload)?;
            if embedded_signature.is_some() {
                return Err(IntegrityError::MalformedPayload);
            }
            embedded_signature = Some(arr);
        } else {
            if seen_security_section {
                return Err(IntegrityError::MalformedPayload);
            }
            non_security.push(SectionInput {
                kind,
                flags,
                payload,
            });
        }
    }

    let (algo, embedded_hash) = match (embedded_sha256, embedded_blake3) {
        (Some(_), Some(_)) => return Err(IntegrityError::MalformedPayload),
        (Some(h), None) => (HashAlgorithm::Sha256, Some(h)),
        (None, Some(h)) => (HashAlgorithm::Blake3, Some(h)),
        (None, None) => (HashAlgorithm::default(), None),
    };

    let computed_hash = compute_container_digest_with_port(algo, header, &non_security, cipher);
    finalize_integrity_verification(
        CONTAINER_SIG_DOMAIN,
        algo,
        computed_hash,
        embedded_hash,
        embedded_signature,
        policy,
        sig_port,
    )
}

/// Verifies `.lmnkp` archive entries (`integrity.sha256` or `integrity.blake3`, plus optional
/// `signature.ed25519`) fail-closed via `cipher` and `sig_port`.
///
/// # Errors
/// Returns [`IntegrityError`] on conflicting hashes, tampered payloads, standalone signatures,
/// cross-algorithm swap, or unmet [`IntegrityPolicy`].
pub fn verify_archive_entries_integrity_with_port(
    entries: &[(&str, &[u8])],
    policy: &IntegrityPolicy,
    cipher: &dyn StateSealCipher,
    sig_port: &dyn PackageSignaturePort,
) -> Result<IntegrityReport, IntegrityError> {
    let mut embedded_sha256: Option<[u8; CONTENT_HASH_BYTES]> = None;
    let mut embedded_blake3: Option<[u8; CONTENT_HASH_BYTES]> = None;
    let mut embedded_signature: Option<[u8; SIGNATURE_BYTES]> = None;

    for &(name, payload) in entries {
        if name == ARCHIVE_ENTRY_SHA256 {
            if embedded_sha256.is_some() {
                return Err(IntegrityError::MalformedPayload);
            }
            let arr: [u8; CONTENT_HASH_BYTES] = payload
                .try_into()
                .map_err(|_| IntegrityError::MalformedPayload)?;
            embedded_sha256 = Some(arr);
        } else if name == ARCHIVE_ENTRY_BLAKE3 {
            if embedded_blake3.is_some() {
                return Err(IntegrityError::MalformedPayload);
            }
            let arr: [u8; CONTENT_HASH_BYTES] = payload
                .try_into()
                .map_err(|_| IntegrityError::MalformedPayload)?;
            embedded_blake3 = Some(arr);
        } else if name == ARCHIVE_ENTRY_SIGNATURE {
            if embedded_signature.is_some() {
                return Err(IntegrityError::MalformedPayload);
            }
            let arr: [u8; SIGNATURE_BYTES] = payload
                .try_into()
                .map_err(|_| IntegrityError::MalformedPayload)?;
            embedded_signature = Some(arr);
        } else if name.eq_ignore_ascii_case(ARCHIVE_ENTRY_SHA256)
            || name.eq_ignore_ascii_case(ARCHIVE_ENTRY_BLAKE3)
            || name.eq_ignore_ascii_case(ARCHIVE_ENTRY_SIGNATURE)
        {
            return Err(IntegrityError::MalformedPayload);
        }
    }

    let (algo, embedded_hash) = match (embedded_sha256, embedded_blake3) {
        (Some(_), Some(_)) => return Err(IntegrityError::MalformedPayload),
        (Some(h), None) => (HashAlgorithm::Sha256, Some(h)),
        (None, Some(h)) => (HashAlgorithm::Blake3, Some(h)),
        (None, None) => (HashAlgorithm::default(), None),
    };

    let computed_hash = compute_archive_entries_digest_with_port(algo, entries, cipher);
    finalize_integrity_verification(
        ARCHIVE_SIG_DOMAIN,
        algo,
        computed_hash,
        embedded_hash,
        embedded_signature,
        policy,
        sig_port,
    )
}

fn ct_eq_digest(a: &[u8; CONTENT_HASH_BYTES], b: &[u8; CONTENT_HASH_BYTES]) -> bool {
    let mut diff = 0u8;
    for i in 0..CONTENT_HASH_BYTES {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn finalize_integrity_verification(
    sig_domain: &[u8],
    algo: HashAlgorithm,
    computed_hash: [u8; CONTENT_HASH_BYTES],
    embedded_hash: Option<[u8; CONTENT_HASH_BYTES]>,
    embedded_signature: Option<[u8; SIGNATURE_BYTES]>,
    policy: &IntegrityPolicy,
    sig_port: &dyn PackageSignaturePort,
) -> Result<IntegrityReport, IntegrityError> {
    if embedded_signature.is_some() && embedded_hash.is_none() {
        return Err(IntegrityError::SignatureWithoutContentHash);
    }
    if let Some(emb) = embedded_hash
        && !ct_eq_digest(&emb, &computed_hash)
    {
        return Err(IntegrityError::ContentHashMismatch);
    }

    let trust_level = match (policy, embedded_hash, embedded_signature) {
        (IntegrityPolicy::RequireSignature(trusted_pk), Some(_), Some(sig_bytes)) => {
            let msg = build_bound_sig_message(sig_domain, algo, &computed_hash);
            sig_port.verify_strict(trusted_pk.as_bytes(), msg.as_bytes(), &sig_bytes)?;
            IntegrityTrustLevel::SignatureVerified
        }
        (IntegrityPolicy::RequireSignature(_), _, None) => {
            return Err(IntegrityError::PolicyRequirementUnmet);
        }
        (IntegrityPolicy::RequireContentHash, Some(_), _) => {
            IntegrityTrustLevel::ContentHashVerified
        }
        (IntegrityPolicy::RequireContentHash, None, _) => {
            return Err(IntegrityError::PolicyRequirementUnmet);
        }
        (IntegrityPolicy::AllowUnsigned, Some(_), _) => IntegrityTrustLevel::ContentHashVerified,
        (IntegrityPolicy::AllowUnsigned, None, None) => IntegrityTrustLevel::Unsigned,
        (_, None, Some(_)) => {
            return Err(IntegrityError::SignatureWithoutContentHash);
        }
    };

    Ok(IntegrityReport {
        trust_level,
        algorithm: algo,
        computed_hash,
        embedded_hash,
        embedded_signature,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ports::CryptoPortError;

    struct StubCrypto;

    impl StateSealCipher for StubCrypto {
        fn digest(&self, algo: HashAlgorithm, data: &[u8]) -> [u8; 32] {
            self.digest_chunks(algo, &[data])
        }

        fn digest_chunks(&self, algo: HashAlgorithm, chunks: &[&[u8]]) -> [u8; 32] {
            let mut out = [0u8; 32];
            out[0] = match algo {
                HashAlgorithm::Sha256 => 0x25,
                HashAlgorithm::Blake3 => 0xB3,
            };
            for c in chunks {
                for (i, &b) in c.iter().enumerate() {
                    out[i % 32] ^= b;
                }
            }
            out
        }
    }

    impl PackageSignaturePort for StubCrypto {
        fn verify_strict(
            &self,
            _public_key: &[u8; 32],
            _message: &[u8],
            _signature: &[u8; 64],
        ) -> Result<(), CryptoPortError> {
            Ok(())
        }

        fn validate_public_key(&self, _public_key: &[u8; 32]) -> Result<(), CryptoPortError> {
            Ok(())
        }
    }

    #[test]
    fn integrity_finalize_rejects_standalone_signature_and_content_hash_mismatch() {
        let stub = StubCrypto;
        let digest = [0x11u8; 32];
        let tampered = [0x22u8; 32];
        let sig = [0xAAu8; 64];

        assert_eq!(
            finalize_integrity_verification(
                CONTAINER_SIG_DOMAIN,
                HashAlgorithm::Blake3,
                digest,
                None,
                Some(sig),
                &IntegrityPolicy::AllowUnsigned,
                &stub,
            ),
            Err(IntegrityError::SignatureWithoutContentHash)
        );
        assert_eq!(
            finalize_integrity_verification(
                CONTAINER_SIG_DOMAIN,
                HashAlgorithm::Blake3,
                digest,
                Some(tampered),
                None,
                &IntegrityPolicy::RequireContentHash,
                &stub,
            ),
            Err(IntegrityError::ContentHashMismatch)
        );
    }
}
