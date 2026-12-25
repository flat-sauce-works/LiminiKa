// name: substrate/interpretation/codec/src/integrity_codec.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` canonical cryptographic integrity transcript framing and verification over
//! [`StateSealCipher`], [`SignatureVerifier`], and [`SigningKeyPort`] (`0` external deps,
//! `0 std::fs`, `0 unsafe`, WASM-compatible).
//!
//! Defines the domain-separated container (`0xFF01`/`0xFF02`) and `.lmnkp` archive
//! digest/signature framing rules while delegating actual cryptographic primitives strictly to
//! `platform/crypto` implementations of the `R1` ports.

use std::fmt;

use liminika_core::{
    CONTAINER_FORMAT_VERSION, CONTAINER_HEADER_CRC_SPAN, CONTAINER_RESERVED_LEN,
    CONTAINER_SIGNATURE, ContainerError, ContainerHeader, ContainerView, SECTION_KIND_CONTENT_HASH,
    SECTION_KIND_SIGNATURE, SECTION_NS_SECURITY_MIN, SectionInput, encode_container,
    required_container_len,
};
use liminika_liminal::Unclassified;

use crate::clock::WallClockSec;
use crate::framing::{
    ARCHIVE_ENTRY_HASH, ARCHIVE_ENTRY_SIGNATURE, CryptoEnvelopeKind, CryptoEnvelopeOutcome,
    CryptoEnvelopePolicy, FramingReject, HASH_SCHEME_BLAKE3, MAX_HASH_BYTES, SIG_SCHEME_ED25519,
    SigScheme, classify_crypto_envelope, encode_hash_envelope, encode_signature_envelope,
};
use crate::path_policy::PathGuardError;
use crate::ports::{
    AclEnforceError, CryptoError, HashAlgorithm, IntegrityFailureKind, SignatureVerifier,
    SigningKeyPort, StateSealCipher, StorageError, ct_eq_32,
};

/// Exact byte length of a BLAKE3 (`0xFF01`) content digest (`32`).
pub const CONTENT_HASH_BYTES: usize = 32;

/// Exact byte length of an Ed25519 `Signature` (`0xFF02`) payload (`64`).
pub const SIGNATURE_BYTES: usize = 64;

/// Exact byte length of an Ed25519 verifying public key (`32`).
pub const PUBLIC_KEY_BYTES: usize = 32;

/// Exact byte length of an Ed25519 secret signing seed (`32`).
pub const SECRET_KEY_SEED_BYTES: usize = 32;

const LEGACY_ARCHIVE_ENTRY_BLAKE3: &str = "integrity.blake3";
const LEGACY_ARCHIVE_ENTRY_SIGNATURE: &str = "signature.ed25519";

const CONTAINER_HASH_DOMAIN: &[u8] = b"LMNK-V1-HASH\0";
const CONTAINER_SIG_DOMAIN: &[u8] = b"LMNK-V1-SIG\0";
const ARCHIVE_HASH_DOMAIN: &[u8] = b"LMNK-V1-PKG-HASH\0";
const ARCHIVE_SIG_DOMAIN: &[u8] = b"LMNK-V1-PKG-SIG\0";
const MAX_BOUND_SIG_MESSAGE_BYTES: usize = 160;

const _: () = {
    assert!(CONTAINER_SIG_DOMAIN.len() + 2 + 2 + 4 + MAX_HASH_BYTES <= MAX_BOUND_SIG_MESSAGE_BYTES);
    assert!(ARCHIVE_SIG_DOMAIN.len() + 2 + 2 + 4 + MAX_HASH_BYTES <= MAX_BOUND_SIG_MESSAGE_BYTES);
    assert!(CONTENT_HASH_BYTES <= MAX_HASH_BYTES);
};

/// Cryptographic trust level established after verifying an artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrityTrustLevel {
    /// Artifact carries neither a content hash nor a signature (permitted only by `AllowUnsigned`).
    Unsigned,
    /// Artifact carries a verified BLAKE3 (`0xFF01`) content hash.
    ContentHashVerified,
    /// Artifact carries both a verified BLAKE3 content hash and a strictly verified Ed25519
    /// signature bound to the trusted [`VerifyingPublicKey`].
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

/// Caller-enforced verification policy for `LMNK` binary containers and `.lmnkp` packages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrityPolicy {
    /// Allows unsigned local artifacts while still failing closed on tampered integrity payloads.
    AllowUnsigned,
    /// Requires a valid BLAKE3 content hash; rejects unsigned artifacts.
    RequireContentHash,
    /// Requires both a valid BLAKE3 content hash and strict Ed25519 signature by the given key.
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
    /// Embedded `0xFF02` / `signature.lmnksig` signature if present.
    pub embedded_signature: Option<[u8; SIGNATURE_BYTES]>,
}

/// Structured fail-closed error returned by cryptographic integrity operations (`Copy`, zero
/// raw strings; satisfies `EA-04` `NoRawStringInSecurityError`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrityError {
    /// Underlying `Lv.2` container framing or CRC32 error.
    Container(ContainerError),
    /// Path guard rejection during key file I/O.
    PathGuard(PathGuardError),
    /// Owner-only ACL verification failed on a secret key file.
    Acl(AclEnforceError),
    /// Coarse OS I/O error kind during key file I/O.
    Io(std::io::ErrorKind),
    /// OS entropy source failed or returned degenerate all-zero entropy.
    RngFailed,
    /// Key bytes had an invalid length, weak curve point, or all-zero seed.
    InvalidKey,
    /// Integrity payload had an unexpected length, non-zero flags, bad order, or dual hashes.
    MalformedPayload,
    /// Hash envelope carried a structurally valid future PQ or fork-band scheme (`Lacuna::Exterior`).
    UnsupportedHashScheme(u8),
    /// Signature envelope carried a structurally valid future PQ or fork-band scheme (`Lacuna::Exterior`).
    UnsupportedSignatureScheme(u8),
    /// Signature envelope scheme disagreed with the pinned [`VerifyingPublicKey::scheme`].
    KeySchemeMismatch {
        /// Scheme identifier pinned on the trusted verifying key.
        expected: u8,
        /// Different scheme identifier found in the untrusted envelope.
        found: u8,
    },
    /// Signature appeared without a paired BLAKE3 (`0xFF01`) digest.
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
            Self::Acl(e) => write!(f, "key file ACL error: {e}"),
            Self::Io(kind) => write!(f, "integrity I/O error: {kind:?}"),
            Self::RngFailed => f.write_str("CSPRNG entropy error"),
            Self::InvalidKey => f.write_str("invalid or weak Ed25519 key material"),
            Self::MalformedPayload => f.write_str("malformed cryptographic integrity payload"),
            Self::UnsupportedHashScheme(s) => write!(f, "unsupported hash envelope scheme {s}"),
            Self::UnsupportedSignatureScheme(s) => {
                write!(f, "unsupported signature envelope scheme {s}")
            }
            Self::KeySchemeMismatch { expected, found } => write!(
                f,
                "signature envelope scheme {found} disagrees with pinned key scheme {expected}"
            ),
            Self::SignatureWithoutContentHash => {
                f.write_str("signature 0xFF02 present without BLAKE3 content hash (0xFF01)")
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

impl From<CryptoError> for IntegrityError {
    fn from(e: CryptoError) -> Self {
        match e {
            CryptoError::RngFailed => Self::RngFailed,
            CryptoError::InvalidKey => Self::InvalidKey,
            CryptoError::SignatureVerificationFailed => Self::SignatureVerificationFailed,
            CryptoError::InvalidNonce => Self::RngFailed,
            CryptoError::AeadAuthFailed | CryptoError::MalformedPayload => Self::MalformedPayload,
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
            StorageError::Acl(e) => Self::Acl(e),
            StorageError::AlreadyExists | StorageError::EphemeralPersistDenied => {
                Self::Io(std::io::ErrorKind::PermissionDenied)
            }
        }
    }
}

/// Validated scheme-pinned verifying public key (`Ed25519`, `32 B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VerifyingPublicKey {
    scheme: SigScheme,
    bytes: [u8; PUBLIC_KEY_BYTES],
}

impl VerifyingPublicKey {
    /// Validates and wraps a 32-byte Ed25519 verifying public key using `sig_port`.
    ///
    /// # Errors
    /// Returns [`IntegrityError::InvalidKey`] if `bytes` fails curve or weak-key validation.
    pub fn from_bytes_with_port(
        bytes: [u8; PUBLIC_KEY_BYTES],
        sig_port: &dyn SignatureVerifier,
    ) -> Result<Self, IntegrityError> {
        let scheme = SigScheme::Ed25519;
        sig_port.validate_public_key(scheme, &bytes)?;
        Ok(Self { scheme, bytes })
    }

    /// Parses and validates a scheme-tagged public key from a raw byte slice using `sig_port`.
    ///
    /// # Errors
    /// Returns [`IntegrityError::InvalidKey`] if length disagrees with `scheme` or key validation
    /// fails.
    pub fn from_scheme_slice_with_port(
        scheme: SigScheme,
        bytes: &[u8],
        sig_port: &dyn SignatureVerifier,
    ) -> Result<Self, IntegrityError> {
        if bytes.len() != scheme.public_key_len() {
            return Err(IntegrityError::InvalidKey);
        }
        sig_port.validate_public_key(scheme, bytes)?;
        let arr: [u8; PUBLIC_KEY_BYTES] =
            bytes.try_into().map_err(|_| IntegrityError::InvalidKey)?;
        Ok(Self { scheme, bytes: arr })
    }

    /// Parses and validates an Ed25519 public key from a raw byte slice using `sig_port`.
    ///
    /// # Errors
    /// Returns [`IntegrityError::InvalidKey`] if length is not `32` or key validation fails.
    pub fn from_slice_with_port(
        bytes: &[u8],
        sig_port: &dyn SignatureVerifier,
    ) -> Result<Self, IntegrityError> {
        Self::from_scheme_slice_with_port(SigScheme::Ed25519, bytes, sig_port)
    }

    /// Constructs a [`VerifyingPublicKey`] from raw bytes already validated by a trusted
    /// [`SigningKeyPort`] (internal/platform constructor).
    #[inline(always)]
    #[must_use]
    pub const fn from_validated_raw(bytes: [u8; PUBLIC_KEY_BYTES]) -> Self {
        Self {
            scheme: SigScheme::Ed25519,
            bytes,
        }
    }

    /// Returns the pinned [`SigScheme`] enforced strictly prior to cryptographic verification.
    #[inline(always)]
    #[must_use]
    pub const fn scheme(&self) -> SigScheme {
        self.scheme
    }

    /// Returns the raw 32-byte public key.
    #[inline(always)]
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; PUBLIC_KEY_BYTES] {
        &self.bytes
    }

    /// Borrows the raw verifying key bytes as a slice.
    #[inline(always)]
    #[must_use]
    pub const fn as_slice(&self) -> &[u8] {
        &self.bytes
    }
}

/// Fixed-stack domain-separated signature message buffer (`<= 160 B`, zero heap alloc, sized for
/// up to [`MAX_HASH_BYTES`] = `128 B` future PQ digests).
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

fn build_bound_sig_message_slice(
    domain: &[u8],
    algo: HashAlgorithm,
    sig_scheme: SigScheme,
    digest: &[u8],
) -> BoundSigMessage {
    debug_assert!(digest.len() <= MAX_HASH_BYTES);
    let digest_len = digest.len().min(MAX_HASH_BYTES);
    let total = domain.len() + 2 + 2 + 4 + digest_len;
    debug_assert!(total <= MAX_BOUND_SIG_MESSAGE_BYTES);
    let mut buf = [0u8; MAX_BOUND_SIG_MESSAGE_BYTES];
    buf[..domain.len()].copy_from_slice(domain);
    let algo_start = domain.len();
    buf[algo_start..algo_start + 2].copy_from_slice(&algo.section_kind().to_le_bytes());
    let scheme_start = algo_start + 2;
    buf[scheme_start..scheme_start + 2].copy_from_slice(&sig_scheme.code_u16().to_le_bytes());
    let len_start = scheme_start + 2;
    buf[len_start..len_start + 4].copy_from_slice(&(digest_len as u32).to_le_bytes());
    let digest_start = len_start + 4;
    buf[digest_start..total].copy_from_slice(&digest[..digest_len]);
    BoundSigMessage { buf, len: total }
}

fn build_bound_sig_message(
    domain: &[u8],
    algo: HashAlgorithm,
    sig_scheme: SigScheme,
    digest: &[u8; CONTENT_HASH_BYTES],
) -> BoundSigMessage {
    build_bound_sig_message_slice(domain, algo, sig_scheme, digest)
}

/// Builds the canonical container signature transcript bound to `algo.section_kind()` and
/// `sig_scheme.code_u16()`.
#[must_use]
pub fn build_container_sig_message(
    algo: HashAlgorithm,
    sig_scheme: SigScheme,
    content_hash: &[u8; CONTENT_HASH_BYTES],
) -> BoundSigMessage {
    build_bound_sig_message(CONTAINER_SIG_DOMAIN, algo, sig_scheme, content_hash)
}

/// Builds the canonical `.lmnkp` archive signature transcript bound to `algo.section_kind()` and
/// `sig_scheme.code_u16()`.
#[must_use]
pub fn build_archive_sig_message(
    algo: HashAlgorithm,
    sig_scheme: SigScheme,
    content_hash: &[u8; CONTENT_HASH_BYTES],
) -> BoundSigMessage {
    build_bound_sig_message(ARCHIVE_SIG_DOMAIN, algo, sig_scheme, content_hash)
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
    kind >= SECTION_NS_SECURITY_MIN
}

/// Computes the canonical domain-separated BLAKE3 digest over the full 60-byte canonical
/// `ContainerHeader` (with self-referential `total_size = 0`, `section_count = non_security_count`,
/// and `section_table_crc32 = 0` normalized) and all non-security sections (`kind < 0xFF00`) in
/// exact container order via `cipher`.
#[must_use]
pub fn compute_container_digest_with_port(
    algo: HashAlgorithm,
    header: &ContainerHeader,
    sections: &[SectionInput<'_>],
    cipher: &dyn StateSealCipher,
) -> [u8; CONTENT_HASH_BYTES] {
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

    let canonical_header = ContainerHeader {
        total_size: 0,
        section_count: sec_headers.len() as u16,
        section_table_crc32: 0,
        header_crc32: 0,
        ..*header
    };
    let canonical_hdr_bytes = canonical_header.to_le_bytes();

    let mut prefix =
        Vec::with_capacity(CONTAINER_HASH_DOMAIN.len() + 2 + CONTAINER_HEADER_CRC_SPAN);
    prefix.extend_from_slice(CONTAINER_HASH_DOMAIN);
    prefix.extend_from_slice(&algo.section_kind().to_le_bytes());
    prefix.extend_from_slice(&canonical_hdr_bytes[..CONTAINER_HEADER_CRC_SPAN]);

    let mut chunks: Vec<&[u8]> = Vec::with_capacity(1 + sec_headers.len() * 2);
    chunks.push(&prefix);
    for (sh, payload) in sec_headers.iter().zip(non_sec_payloads.iter()) {
        chunks.push(sh.as_slice());
        chunks.push(*payload);
    }
    cipher.digest_chunks(algo, &chunks)
}

/// Computes the canonical domain-separated BLAKE3 digest over `.lmnkp` archive entries sorted by
/// UTF-8 entry name (excluding integrity/signature entries) via `cipher`.
#[must_use]
pub fn compute_archive_entries_digest_with_port(
    algo: HashAlgorithm,
    entries: &[(&str, &[u8])],
    cipher: &dyn StateSealCipher,
) -> [u8; CONTENT_HASH_BYTES] {
    let mut filtered: Vec<(&str, &[u8])> = entries
        .iter()
        .copied()
        .filter(|&(name, _)| name != ARCHIVE_ENTRY_HASH && name != ARCHIVE_ENTRY_SIGNATURE)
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

/// Encodes `sections` into a 64-byte-aligned `Lv.2` `LMNK` container sealed via BLAKE3 (`0xFF01`)
/// and optional Ed25519 signature (`0xFF02`) through `cipher` and `signing_key`.
///
/// # Errors
/// Returns [`IntegrityError`] if `sections` pre-populate security kinds (`>= 0xFF00`) or violate
/// container limits.
pub fn seal_container_sections_with_port(
    profile_kind: u16,
    container_flags: u32,
    topology_crc32: u32,
    timestamp: WallClockSec,
    sections: &[SectionInput<'_>],
    cipher: &dyn StateSealCipher,
    signing_key: Option<&dyn SigningKeyPort>,
) -> Result<Vec<u8>, IntegrityError> {
    for sec in sections {
        if is_security_section_kind(sec.kind) {
            return Err(IntegrityError::MalformedPayload);
        }
    }
    let algo = HashAlgorithm::Blake3;
    let timestamp_epoch_sec = timestamp.raw();
    let pseudo_header = ContainerHeader {
        signature: CONTAINER_SIGNATURE,
        version: CONTAINER_FORMAT_VERSION,
        topology_crc32,
        container_flags,
        total_size: 0,
        timestamp_epoch_sec,
        profile_kind,
        format_minor: 0,
        section_count: sections.len() as u16,
        header_reserved: 0,
        section_table_crc32: 0,
        reserved_future: [0; CONTAINER_RESERVED_LEN],
        header_crc32: 0,
    };
    let hash = compute_container_digest_with_port(algo, &pseudo_header, sections, cipher);
    let hash_env = encode_hash_envelope(algo.scheme(), &hash);
    let sig_env_opt = match signing_key {
        Some(kp) => {
            let sig_scheme = kp.scheme();
            let msg = build_container_sig_message(algo, sig_scheme, &hash);
            let raw_sig = kp.sign_message(msg.as_bytes())?;
            let sig_env = encode_signature_envelope(sig_scheme, &raw_sig)
                .map_err(|_| IntegrityError::MalformedPayload)?;
            Some(sig_env)
        }
        None => None,
    };

    let mut all_sections: Vec<SectionInput<'_>> = Vec::with_capacity(sections.len() + 2);
    all_sections.extend_from_slice(sections);
    all_sections.push(SectionInput {
        kind: SECTION_KIND_CONTENT_HASH,
        flags: 0,
        payload: &hash_env,
    });
    if let Some(ref sig_env) = sig_env_opt {
        all_sections.push(SectionInput {
            kind: SECTION_KIND_SIGNATURE,
            flags: 0,
            payload: sig_env,
        });
    }

    let req_len = required_container_len(&all_sections)?;
    let mut out = vec![0u8; req_len];
    let written = encode_container(
        profile_kind,
        container_flags,
        topology_crc32,
        timestamp_epoch_sec,
        &all_sections,
        &mut out,
    )?;
    out.truncate(written);
    Ok(out)
}

fn map_hash_framing_reject(err: FramingReject) -> IntegrityError {
    match err {
        FramingReject::UnsupportedScheme(s) => IntegrityError::UnsupportedHashScheme(s as u8),
        FramingReject::MissingRequired => IntegrityError::PolicyRequirementUnmet,
        FramingReject::Malformed
        | FramingReject::UnsupportedVersion(_)
        | FramingReject::SchemeDowngrade { .. }
        | FramingReject::KeySchemeMismatch { .. } => IntegrityError::MalformedPayload,
    }
}

fn map_sig_framing_reject(err: FramingReject) -> IntegrityError {
    match err {
        FramingReject::UnsupportedScheme(s) => IntegrityError::UnsupportedSignatureScheme(s as u8),
        FramingReject::KeySchemeMismatch { expected, found } => {
            IntegrityError::KeySchemeMismatch { expected, found }
        }
        FramingReject::MissingRequired => IntegrityError::PolicyRequirementUnmet,
        FramingReject::Malformed
        | FramingReject::UnsupportedVersion(_)
        | FramingReject::SchemeDowngrade { .. } => IntegrityError::MalformedPayload,
    }
}

type ClassifiedHashAndSig = (
    Option<[u8; CONTENT_HASH_BYTES]>,
    Option<[u8; SIGNATURE_BYTES]>,
);

fn classify_hash_and_sig_envelopes(
    raw_hash: Option<&[u8]>,
    raw_sig: Option<&[u8]>,
    policy: &IntegrityPolicy,
) -> Result<ClassifiedHashAndSig, IntegrityError> {
    if raw_sig.is_some() && raw_hash.is_none() {
        return Err(IntegrityError::SignatureWithoutContentHash);
    }

    let hash_outcome = classify_crypto_envelope(
        raw_hash.map(Unclassified::new),
        CryptoEnvelopePolicy {
            kind: CryptoEnvelopeKind::Hash,
            min_scheme: HASH_SCHEME_BLAKE3,
            pinned_scheme: None,
            required: false,
        },
    )
    .map_err(map_hash_framing_reject)?;

    let embedded_hash = match hash_outcome {
        CryptoEnvelopeOutcome::Unobserved => None,
        CryptoEnvelopeOutcome::Interior(obs) => {
            let env = obs.into_inner();
            let arr: [u8; CONTENT_HASH_BYTES] = env
                .payload
                .try_into()
                .map_err(|_| IntegrityError::MalformedPayload)?;
            Some(arr)
        }
    };

    let pinned_sig_scheme = match policy {
        IntegrityPolicy::RequireSignature(pk) => Some(pk.scheme().code()),
        IntegrityPolicy::AllowUnsigned | IntegrityPolicy::RequireContentHash => None,
    };
    let sig_outcome = classify_crypto_envelope(
        raw_sig.map(Unclassified::new),
        CryptoEnvelopePolicy {
            kind: CryptoEnvelopeKind::Signature,
            min_scheme: SIG_SCHEME_ED25519,
            pinned_scheme: pinned_sig_scheme,
            required: false,
        },
    )
    .map_err(map_sig_framing_reject)?;

    let embedded_signature = match sig_outcome {
        CryptoEnvelopeOutcome::Unobserved => None,
        CryptoEnvelopeOutcome::Interior(obs) => {
            let env = obs.into_inner();
            let arr: [u8; SIGNATURE_BYTES] = env
                .payload
                .try_into()
                .map_err(|_| IntegrityError::MalformedPayload)?;
            Some(arr)
        }
    };

    Ok((embedded_hash, embedded_signature))
}

/// Parses an `LMNK` binary container and verifies its `8 B`-enveloped BLAKE3 (`0xFF01`, `40 B`)
/// digest and optional `8 B`-enveloped Ed25519 signature (`0xFF02`, `72 B`) fail-closed via
/// `framing::classify_crypto_envelope`, `cipher`, and `sig_port`.
///
/// # Errors
/// Returns [`IntegrityError`] on container corruption, tampering, unknown security sections
/// (`0xFF00..=0xFFFF` outside `{0xFF01, 0xFF02}`), unsupported future/fork schemes, key-scheme
/// mismatch, standalone signatures, or unmet [`IntegrityPolicy`].
pub fn verify_container_integrity_with_port(
    bytes: &[u8],
    policy: &IntegrityPolicy,
    cipher: &dyn StateSealCipher,
    sig_port: &dyn SignatureVerifier,
) -> Result<IntegrityReport, IntegrityError> {
    let view = ContainerView::parse(bytes)?;
    let header = view.header();

    let mut non_security: Vec<SectionInput<'_>> = Vec::with_capacity(view.section_count());
    let mut raw_hash: Option<&[u8]> = None;
    let mut raw_sig: Option<&[u8]> = None;

    let mut seen_security_section = false;
    for idx in 0..view.section_count() {
        let (entry, payload) = view.section_at(idx).ok_or(ContainerError::Corrupted)?;
        if entry.kind == SECTION_KIND_CONTENT_HASH {
            if entry.flags != 0 || raw_hash.is_some() {
                return Err(IntegrityError::MalformedPayload);
            }
            seen_security_section = true;
            raw_hash = Some(payload);
        } else if entry.kind == SECTION_KIND_SIGNATURE {
            if entry.flags != 0 || raw_sig.is_some() {
                return Err(IntegrityError::MalformedPayload);
            }
            seen_security_section = true;
            raw_sig = Some(payload);
        } else if is_security_section_kind(entry.kind) {
            return Err(IntegrityError::MalformedPayload);
        } else {
            if seen_security_section {
                return Err(IntegrityError::MalformedPayload);
            }
            non_security.push(SectionInput {
                kind: entry.kind,
                flags: entry.flags,
                payload,
            });
        }
    }

    let (embedded_blake3, embedded_signature) =
        classify_hash_and_sig_envelopes(raw_hash, raw_sig, policy)?;

    let algo = HashAlgorithm::Blake3;
    let computed_hash = compute_container_digest_with_port(algo, header, &non_security, cipher);
    finalize_integrity_verification(
        CONTAINER_SIG_DOMAIN,
        algo,
        computed_hash,
        embedded_blake3,
        embedded_signature,
        policy,
        sig_port,
    )
}

/// Verifies `.lmnkp` archive entries (`integrity.lmnkhash` plus optional `signature.lmnksig`)
/// fail-closed via `framing::classify_crypto_envelope`, `cipher`, and `sig_port`.
///
/// Rejects legacy `"integrity.blake3"` and `"signature.ed25519"` entry names fail-closed.
///
/// # Errors
/// Returns [`IntegrityError`] on duplicate hashes, tampered payloads, legacy entry names,
/// unsupported future/fork schemes, key-scheme mismatch, standalone signatures, or unmet
/// [`IntegrityPolicy`].
pub fn verify_archive_entries_integrity_with_port(
    entries: &[(&str, &[u8])],
    policy: &IntegrityPolicy,
    cipher: &dyn StateSealCipher,
    sig_port: &dyn SignatureVerifier,
) -> Result<IntegrityReport, IntegrityError> {
    let mut raw_hash: Option<&[u8]> = None;
    let mut raw_sig: Option<&[u8]> = None;

    for &(name, payload) in entries {
        if name == ARCHIVE_ENTRY_HASH {
            if raw_hash.is_some() {
                return Err(IntegrityError::MalformedPayload);
            }
            raw_hash = Some(payload);
        } else if name == ARCHIVE_ENTRY_SIGNATURE {
            if raw_sig.is_some() {
                return Err(IntegrityError::MalformedPayload);
            }
            raw_sig = Some(payload);
        } else if name.eq_ignore_ascii_case(ARCHIVE_ENTRY_HASH)
            || name.eq_ignore_ascii_case(ARCHIVE_ENTRY_SIGNATURE)
            || name.eq_ignore_ascii_case(LEGACY_ARCHIVE_ENTRY_BLAKE3)
            || name.eq_ignore_ascii_case(LEGACY_ARCHIVE_ENTRY_SIGNATURE)
        {
            return Err(IntegrityError::MalformedPayload);
        }
    }

    let (embedded_blake3, embedded_signature) =
        classify_hash_and_sig_envelopes(raw_hash, raw_sig, policy)?;

    let algo = HashAlgorithm::Blake3;
    let computed_hash = compute_archive_entries_digest_with_port(algo, entries, cipher);
    finalize_integrity_verification(
        ARCHIVE_SIG_DOMAIN,
        algo,
        computed_hash,
        embedded_blake3,
        embedded_signature,
        policy,
        sig_port,
    )
}

fn finalize_integrity_verification(
    sig_domain: &[u8],
    algo: HashAlgorithm,
    computed_hash: [u8; CONTENT_HASH_BYTES],
    embedded_hash: Option<[u8; CONTENT_HASH_BYTES]>,
    embedded_signature: Option<[u8; SIGNATURE_BYTES]>,
    policy: &IntegrityPolicy,
    sig_port: &dyn SignatureVerifier,
) -> Result<IntegrityReport, IntegrityError> {
    if embedded_signature.is_some() && embedded_hash.is_none() {
        return Err(IntegrityError::SignatureWithoutContentHash);
    }
    if let Some(emb) = embedded_hash
        && !ct_eq_32(&emb, &computed_hash)
    {
        return Err(IntegrityError::ContentHashMismatch);
    }

    let trust_level = match (policy, embedded_hash, embedded_signature) {
        (IntegrityPolicy::RequireSignature(trusted_pk), Some(_), Some(sig_bytes)) => {
            let sig_scheme = trusted_pk.scheme();
            let msg = build_bound_sig_message(sig_domain, algo, sig_scheme, &computed_hash);
            sig_port.verify_strict(
                sig_scheme,
                trusted_pk.as_slice(),
                msg.as_bytes(),
                &sig_bytes,
            )?;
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
    use crate::ports::CryptoError;

    struct StubCrypto;

    impl StateSealCipher for StubCrypto {
        fn digest(&self, algo: HashAlgorithm, data: &[u8]) -> [u8; 32] {
            self.digest_chunks(algo, &[data])
        }

        fn digest_chunks(&self, algo: HashAlgorithm, chunks: &[&[u8]]) -> [u8; 32] {
            let mut out = [0u8; 32];
            out[0] = match algo {
                HashAlgorithm::Blake3 => 0xB3,
            };
            for c in chunks {
                for (i, &b) in c.iter().enumerate() {
                    out[i % 32] ^= b;
                }
            }
            out
        }

        fn seal_aead_in_place(
            &self,
            _key: &[u8; 32],
            _nonce: &[u8; 24],
            _aad: &[u8],
            _buffer: &mut [u8],
        ) -> Result<[u8; 16], CryptoError> {
            Err(CryptoError::AeadAuthFailed)
        }

        fn open_aead_in_place(
            &self,
            _key: &[u8; 32],
            _nonce: &[u8; 24],
            _aad: &[u8],
            buffer: &mut [u8],
            _tag: &[u8; 16],
        ) -> Result<(), CryptoError> {
            crate::state_store::scrub_bytes(buffer);
            Err(CryptoError::AeadAuthFailed)
        }
    }

    impl SignatureVerifier for StubCrypto {
        fn verify_strict(
            &self,
            _scheme: SigScheme,
            _public_key: &[u8],
            _message: &[u8],
            _signature: &[u8],
        ) -> Result<(), CryptoError> {
            Ok(())
        }

        fn validate_public_key(
            &self,
            _scheme: SigScheme,
            _public_key: &[u8],
        ) -> Result<(), CryptoError> {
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

    #[test]
    fn canonical_60b_header_digest_catches_profile_kind_tamper_with_recomputed_crc32() {
        use liminika_core::{
            CONTAINER_FLAG_SNAPSHOT, CONTAINER_HEADER_BYTES, CONTAINER_PROFILE_CACHE,
            CONTAINER_PROFILE_STATE, HDR_OFF_HEADER_CRC32, HDR_OFF_PROFILE_KIND,
            SECTION_KIND_KERNEL_STATE, compute_crc32_ieee,
        };

        let stub = StubCrypto;
        let payload = [0x42u8; 20];
        let sec = SectionInput {
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            payload: &payload,
        };
        let sealed = seal_container_sections_with_port(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_SNAPSHOT,
            0x1234_5678,
            WallClockSec::ZERO,
            &[sec],
            &stub,
            None,
        )
        .expect("seal");
        assert!(
            verify_container_integrity_with_port(
                &sealed,
                &IntegrityPolicy::RequireContentHash,
                &stub,
                &stub,
            )
            .is_ok()
        );

        // Mutate profile_kind from State (1) to Cache (2) and recompute header_crc32:
        // ContainerView::parse accepts it, but canonical 60 B BLAKE3 digest MUST fail closed.
        let mut tampered = sealed;
        tampered[HDR_OFF_PROFILE_KIND..HDR_OFF_PROFILE_KIND + 2]
            .copy_from_slice(&CONTAINER_PROFILE_CACHE.to_le_bytes());
        let new_crc = compute_crc32_ieee(&tampered[..CONTAINER_HEADER_CRC_SPAN]);
        tampered[HDR_OFF_HEADER_CRC32..CONTAINER_HEADER_BYTES]
            .copy_from_slice(&new_crc.to_le_bytes());
        assert!(ContainerView::parse(&tampered).is_ok());
        assert_eq!(
            verify_container_integrity_with_port(
                &tampered,
                &IntegrityPolicy::RequireContentHash,
                &stub,
                &stub,
            )
            .unwrap_err(),
            IntegrityError::ContentHashMismatch
        );
    }

    #[test]
    fn crypto_envelope_rejects_legacy_names_fork_band_and_key_scheme_mismatch() {
        use crate::framing::{CryptoEnvelopeHeader, HashScheme};

        let stub = StubCrypto;
        let src = b"lmnk 1.0\nspace root {}\n";
        let valid_digest = compute_archive_entries_digest_with_port(
            HashAlgorithm::Blake3,
            &[("source.lmnk", src.as_slice())],
            &stub,
        );
        let valid_hash_env = encode_hash_envelope(HashScheme::Blake3, &valid_digest);

        // 1. Legacy entry names fail closed.
        assert_eq!(
            verify_archive_entries_integrity_with_port(
                &[
                    ("source.lmnk", src.as_slice()),
                    ("integrity.blake3", &valid_digest[..]),
                ],
                &IntegrityPolicy::RequireContentHash,
                &stub,
                &stub,
            )
            .unwrap_err(),
            IntegrityError::MalformedPayload
        );
        assert_eq!(
            verify_archive_entries_integrity_with_port(
                &[
                    ("source.lmnk", src.as_slice()),
                    (ARCHIVE_ENTRY_HASH, &valid_hash_env[..]),
                    ("signature.ed25519", &[0xAAu8; 64]),
                ],
                &IntegrityPolicy::RequireContentHash,
                &stub,
                &stub,
            )
            .unwrap_err(),
            IntegrityError::MalformedPayload
        );

        // 2. Fork-band hash envelope (0x81) -> UnsupportedHashScheme(0x81).
        let mut fork_hash = vec![0u8; 8 + 48];
        fork_hash[..8].copy_from_slice(
            &CryptoEnvelopeHeader {
                envelope_version: 1,
                scheme_id: 0x81,
                reserved: 0,
                payload_len: 48,
            }
            .encode(),
        );
        assert_eq!(
            verify_archive_entries_integrity_with_port(
                &[
                    ("source.lmnk", src.as_slice()),
                    (ARCHIVE_ENTRY_HASH, &fork_hash),
                ],
                &IntegrityPolicy::RequireContentHash,
                &stub,
                &stub,
            )
            .unwrap_err(),
            IntegrityError::UnsupportedHashScheme(0x81)
        );

        // 3. Fork-band signature envelope (0x81):
        //    - without pinned key -> UnsupportedSignatureScheme(0x81) (Exterior)
        //    - with pinned Ed25519 key -> KeySchemeMismatch (Undefined before crypto verify)
        let mut fork_sig = vec![0u8; 8 + 96];
        fork_sig[..8].copy_from_slice(
            &CryptoEnvelopeHeader {
                envelope_version: 1,
                scheme_id: 0x81,
                reserved: 0,
                payload_len: 96,
            }
            .encode(),
        );
        assert_eq!(
            verify_archive_entries_integrity_with_port(
                &[
                    ("source.lmnk", src.as_slice()),
                    (ARCHIVE_ENTRY_HASH, &valid_hash_env),
                    (ARCHIVE_ENTRY_SIGNATURE, &fork_sig),
                ],
                &IntegrityPolicy::RequireContentHash,
                &stub,
                &stub,
            )
            .unwrap_err(),
            IntegrityError::UnsupportedSignatureScheme(0x81)
        );
        let pk = VerifyingPublicKey::from_validated_raw([0x77u8; 32]);
        assert_eq!(
            verify_archive_entries_integrity_with_port(
                &[
                    ("source.lmnk", src.as_slice()),
                    (ARCHIVE_ENTRY_HASH, &valid_hash_env),
                    (ARCHIVE_ENTRY_SIGNATURE, &fork_sig),
                ],
                &IntegrityPolicy::RequireSignature(pk),
                &stub,
                &stub,
            )
            .unwrap_err(),
            IntegrityError::KeySchemeMismatch {
                expected: SIG_SCHEME_ED25519,
                found: 0x81,
            }
        );
    }

    #[test]
    fn bound_sig_message_prefixes_digest_len_and_is_injective_across_lengths() {
        let digest_32 = [0x5Au8; 32];
        let c_msg =
            build_container_sig_message(HashAlgorithm::Blake3, SigScheme::Ed25519, &digest_32);
        let a_msg =
            build_archive_sig_message(HashAlgorithm::Blake3, SigScheme::Ed25519, &digest_32);

        // CONTAINER_SIG_DOMAIN (12) + algo (2) + scheme (2) + digest_len (4) + digest (32) = 52 B
        assert_eq!(c_msg.as_bytes().len(), CONTAINER_SIG_DOMAIN.len() + 8 + 32);
        // ARCHIVE_SIG_DOMAIN (16) + algo (2) + scheme (2) + digest_len (4) + digest (32) = 56 B
        assert_eq!(a_msg.as_bytes().len(), ARCHIVE_SIG_DOMAIN.len() + 8 + 32);
        let c_len_off = CONTAINER_SIG_DOMAIN.len() + 4;
        assert_eq!(
            &c_msg.as_bytes()[c_len_off..c_len_off + 4],
            &32u32.to_le_bytes()
        );
        let a_len_off = ARCHIVE_SIG_DOMAIN.len() + 4;
        assert_eq!(
            &a_msg.as_bytes()[a_len_off..a_len_off + 4],
            &32u32.to_le_bytes()
        );

        // Injectivity across distinct digest lengths (including prefix-extension and 128 B PQ max).
        let short_digest = [0xABu8; 32];
        let mut extended_digest = [0xABu8; 64];
        extended_digest[32..].fill(0xCD);
        let m32 = build_bound_sig_message_slice(
            CONTAINER_SIG_DOMAIN,
            HashAlgorithm::Blake3,
            SigScheme::Ed25519,
            &short_digest,
        );
        let m64 = build_bound_sig_message_slice(
            CONTAINER_SIG_DOMAIN,
            HashAlgorithm::Blake3,
            SigScheme::Ed25519,
            &extended_digest,
        );
        assert_ne!(m32.as_bytes(), &m64.as_bytes()[..m32.as_bytes().len()]);

        let max_digest = [0x77u8; MAX_HASH_BYTES];
        let m128 = build_bound_sig_message_slice(
            ARCHIVE_SIG_DOMAIN,
            HashAlgorithm::Blake3,
            SigScheme::Ed25519,
            &max_digest,
        );
        assert_eq!(
            m128.as_bytes().len(),
            ARCHIVE_SIG_DOMAIN.len() + 8 + MAX_HASH_BYTES
        );
        assert_eq!(
            &m128.as_bytes()[a_len_off..a_len_off + 4],
            &(MAX_HASH_BYTES as u32).to_le_bytes()
        );

        let acl_err = IntegrityError::from(StorageError::Acl(AclEnforceError::VerificationFailed));
        assert_eq!(
            acl_err,
            IntegrityError::Acl(AclEnforceError::VerificationFailed)
        );
        assert!(acl_err.to_string().contains("ACL"));
    }
}
