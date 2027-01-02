// name: substrate/interpretation/codec/src/integrity_codec.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` canonical cryptographic integrity transcript framing and verification over `Lv.2`
//! [`DigestPort`], [`SignatureVerifierPort`], and [`SigningKeyPort`] (`0` external deps,
//! `0 std::fs`, `0 unsafe`, WASM-compatible).
//!
//! Unifies `LMNK` binary containers (`0xFF01`/`0xFF02`) onto `liminika_core` `LMNK-V1-*`
//! canonical transcripts (`digest_canonical_container`, `digest_canonical_container_parts`,
//! `encode_canonical_sig_transcript`) and `.lmnkp` archives onto `LMNK-V1-PKG-*` scheme-bound
//! transcripts while delegating all cryptographic primitives strictly to realization ports.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use liminika_core::{
    CANONICAL_SIG_TRANSCRIPT_MAX_BYTES, CONTAINER_FORMAT_VERSION, CONTAINER_RESERVED_LEN,
    CONTAINER_SIGNATURE, ContainerError, ContainerHeader, ContainerView, CoreCryptoError,
    DigestPort, HashScheme, MAX_HASH_BYTES, MAX_PUBLIC_KEY_BYTES, SECTION_KIND_CONTENT_HASH,
    SECTION_KIND_SIGNATURE, SECTION_NS_SECURITY_MIN, SectionInput, SigScheme,
    SignatureVerifierPort, digest_canonical_container, digest_canonical_container_parts,
    encode_canonical_sig_transcript, encode_container, required_container_len,
};
use liminika_liminal::{Clearance, Observed, Unclassified};

use crate::framing::{
    ARCHIVE_ENTRY_HASH, ARCHIVE_ENTRY_SIGNATURE, CryptoFrameKind, CryptoFrameOutcome,
    CryptoFramePolicy, FramingReject, HASH_SCHEME_BLAKE3, SIG_SCHEME_ED25519,
    classify_crypto_frame, encode_hash_frame, encode_signature_frame,
};
use crate::path_policy::PathGuardError;
use crate::ports::{
    AclEnforceError, CryptoError, IntegrityFailureKind, SigningKeyPort, StorageError, ct_eq_slice,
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

const ARCHIVE_HASH_DOMAIN: &[u8] = b"LMNK-V1-PKG-HASH\0";
const ARCHIVE_SIG_DOMAIN: &[u8] = b"LMNK-V1-PKG-SIG\0";
const MAX_BOUND_SIG_MESSAGE_BYTES: usize = CANONICAL_SIG_TRANSCRIPT_MAX_BYTES;

const _: () = {
    assert!(ARCHIVE_SIG_DOMAIN.len() + 2 + 2 + 4 + MAX_HASH_BYTES <= MAX_BOUND_SIG_MESSAGE_BYTES);
    assert!(CONTENT_HASH_BYTES <= MAX_HASH_BYTES);
    assert!(PUBLIC_KEY_BYTES <= MAX_PUBLIC_KEY_BYTES);
};

/// Fixed-stack PQ-ready cryptographic digest container (`<= MAX_HASH_BYTES = 128 B`, `Copy`,
/// zero heap allocation).
#[derive(Clone, Copy)]
pub struct BoundedDigest {
    bytes: [u8; MAX_HASH_BYTES],
    len: u8,
}

impl BoundedDigest {
    /// Constructs a [`BoundedDigest`] from a non-empty raw digest slice (`1..=MAX_HASH_BYTES`).
    ///
    /// # Errors
    /// Returns [`IntegrityError::MalformedPayload`] if `slice` is empty or exceeds
    /// [`MAX_HASH_BYTES`].
    pub fn from_slice(slice: &[u8]) -> Result<Self, IntegrityError> {
        if slice.is_empty() || slice.len() > MAX_HASH_BYTES {
            return Err(IntegrityError::MalformedPayload);
        }
        let mut bytes = [0u8; MAX_HASH_BYTES];
        bytes[..slice.len()].copy_from_slice(slice);
        Ok(Self {
            bytes,
            len: slice.len() as u8,
        })
    }

    /// Constructs a 32-byte BLAKE3 [`BoundedDigest`].
    #[inline]
    #[must_use]
    pub const fn from_blake3(digest: [u8; CONTENT_HASH_BYTES]) -> Self {
        let mut bytes = [0u8; MAX_HASH_BYTES];
        let mut i = 0usize;
        while i < CONTENT_HASH_BYTES {
            bytes[i] = digest[i];
            i += 1;
        }
        Self {
            bytes,
            len: CONTENT_HASH_BYTES as u8,
        }
    }

    /// Returns the exact digest byte slice.
    #[inline(always)]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }

    /// Returns the digest as a 32-byte array when `len == 32`.
    #[inline]
    #[must_use]
    pub fn as_blake3(&self) -> Option<[u8; CONTENT_HASH_BYTES]> {
        self.as_slice().try_into().ok()
    }

    /// Returns the active digest byte length.
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` if the digest length is zero.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl PartialEq for BoundedDigest {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for BoundedDigest {}

impl Hash for BoundedDigest {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

impl fmt::Debug for BoundedDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BoundedDigest({})", digest_to_hex(self.as_slice()))
    }
}

/// Cryptographic trust level established after verifying an artifact.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntegrityTrustLevel {
    /// Artifact carries neither a content hash nor a signature (permitted only by `AllowUnsigned`).
    Unsigned,
    /// Artifact carries a verified content hash (`0xFF01` / `integrity.lmnkhash`).
    ContentHashVerified,
    /// Artifact carries both a verified content hash and a strictly verified signature bound to
    /// the trusted [`VerifyingPublicKey`].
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

/// Explicit signature verification status reported inside [`IntegrityReport`], preventing callers
/// from mistaking an unverified signature frame for a cryptographically verified signature.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SignatureStatus {
    /// No signature section or archive signature entry was present.
    Absent,
    /// A structurally valid signature frame was present, but caller policy did not pin a
    /// verifying key (`AllowUnsigned` or `RequireContentHash`), so cryptographic verification was
    /// intentionally not performed.
    UncheckedPresent {
        /// Wire [`SigScheme`] parsed from the framing header.
        scheme: SigScheme,
    },
    /// The signature was strictly verified over the canonical transcript under the policy-pinned
    /// [`VerifyingPublicKey`].
    Verified {
        /// Verified [`SigScheme`] matching the pinned key.
        scheme: SigScheme,
    },
}

/// Caller-enforced verification policy for `LMNK` binary containers and `.lmnkp` packages.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IntegrityPolicy {
    /// Allows unsigned local artifacts while still failing closed on tampered integrity payloads.
    AllowUnsigned,
    /// Requires a valid content hash; rejects unsigned artifacts.
    RequireContentHash,
    /// Requires both a valid content hash and a strictly verified signature by the given key.
    RequireSignature(VerifyingPublicKey),
}

/// Verification summary emitted by container and archive integrity checks.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntegrityReport {
    /// Established trust level.
    pub trust_level: IntegrityTrustLevel,
    /// Hash scheme verified (defaults to [`HashScheme::Blake3`] when unsigned).
    pub scheme: HashScheme,
    /// Recomputed canonical content hash (PQ-bounded up to `MAX_HASH_BYTES`).
    pub computed_hash: BoundedDigest,
    /// Embedded content hash if present.
    pub embedded_hash: Option<BoundedDigest>,
    /// Explicit verification status of any embedded signature (`Absent`, `UncheckedPresent`, or
    /// `Verified`).
    pub signature_status: SignatureStatus,
}

impl IntegrityReport {
    /// Returns the recomputed 32-byte BLAKE3 digest when `scheme == HashScheme::Blake3`.
    #[inline]
    #[must_use]
    pub fn computed_blake3(&self) -> Option<[u8; CONTENT_HASH_BYTES]> {
        self.computed_hash.as_blake3()
    }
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
    /// Hash frame carried a structurally valid future PQ or fork-band scheme (`Lacuna::Exterior`).
    UnsupportedHashScheme(u8),
    /// Signature frame carried a structurally valid future PQ or fork-band scheme (`Lacuna::Exterior`).
    UnsupportedSignatureScheme(u8),
    /// Signature frame scheme disagreed with the pinned [`VerifyingPublicKey::scheme`].
    KeySchemeMismatch {
        /// Scheme identifier pinned on the trusted verifying key.
        expected: u8,
        /// Different scheme identifier found in the untrusted frame.
        found: u8,
    },
    /// Signature appeared without a paired content hash (`0xFF01`).
    SignatureWithoutContentHash,
    /// Embedded content hash disagreed with the recomputed canonical transcript hash.
    ContentHashMismatch,
    /// Strict signature verification failed (including cross-profile or cross-algorithm swap).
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
            Self::InvalidKey => f.write_str("invalid or weak verifying key material"),
            Self::MalformedPayload => f.write_str("malformed cryptographic integrity payload"),
            Self::UnsupportedHashScheme(s) => write!(f, "unsupported hash frame scheme {s}"),
            Self::UnsupportedSignatureScheme(s) => {
                write!(f, "unsupported signature frame scheme {s}")
            }
            Self::KeySchemeMismatch { expected, found } => write!(
                f,
                "signature frame scheme {found} disagrees with pinned key scheme {expected}"
            ),
            Self::SignatureWithoutContentHash => {
                f.write_str("signature 0xFF02 present without content hash (0xFF01)")
            }
            Self::ContentHashMismatch => f.write_str("cryptographic content hash mismatch"),
            Self::SignatureVerificationFailed => {
                f.write_str("strict asymmetric signature verification failed")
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

impl From<CoreCryptoError> for IntegrityError {
    fn from(e: CoreCryptoError) -> Self {
        match e {
            CoreCryptoError::InvalidKey => Self::InvalidKey,
            CoreCryptoError::SignatureVerificationFailed => Self::SignatureVerificationFailed,
            CoreCryptoError::Container(ce) => Self::Container(ce),
            _ => Self::MalformedPayload,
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

/// Validated, PQ-bounded scheme-pinned verifying public key (`<= MAX_PUBLIC_KEY_BYTES = 2,592 B`,
/// compact `24 B` handle with `O(1)` shared `Arc<[u8]>` clone).
///
/// Can only be constructed through a [`SignatureVerifierPort`] validation call so unvalidated or
/// weak public keys can never bypass curve/key verification.
#[derive(Clone)]
pub struct VerifyingPublicKey {
    scheme: SigScheme,
    bytes: Arc<[u8]>,
}

impl VerifyingPublicKey {
    /// Validates and wraps a 32-byte Ed25519 verifying public key using `sig_port`.
    ///
    /// # Errors
    /// Returns [`IntegrityError::InvalidKey`] if `bytes` fails curve or weak-key validation.
    pub fn from_bytes_with_port(
        bytes: [u8; PUBLIC_KEY_BYTES],
        sig_port: &dyn SignatureVerifierPort,
    ) -> Result<Self, IntegrityError> {
        Self::from_scheme_slice_with_port(SigScheme::Ed25519, &bytes, sig_port)
    }

    /// Parses and validates a scheme-tagged public key from a raw byte slice using `sig_port`.
    ///
    /// # Errors
    /// Returns [`IntegrityError::InvalidKey`] if length disagrees with `scheme`, exceeds
    /// [`MAX_PUBLIC_KEY_BYTES`], or fails key validation.
    pub fn from_scheme_slice_with_port(
        scheme: SigScheme,
        bytes: &[u8],
        sig_port: &dyn SignatureVerifierPort,
    ) -> Result<Self, IntegrityError> {
        if bytes.len() != scheme.public_key_len() || bytes.len() > MAX_PUBLIC_KEY_BYTES {
            return Err(IntegrityError::InvalidKey);
        }
        sig_port
            .validate_public_key(scheme, bytes)
            .map_err(|_| IntegrityError::InvalidKey)?;
        Ok(Self {
            scheme,
            bytes: Arc::from(bytes),
        })
    }

    /// Parses and validates an Ed25519 public key from a raw byte slice using `sig_port`.
    ///
    /// # Errors
    /// Returns [`IntegrityError::InvalidKey`] if length is not `32` or key validation fails.
    pub fn from_slice_with_port(
        bytes: &[u8],
        sig_port: &dyn SignatureVerifierPort,
    ) -> Result<Self, IntegrityError> {
        Self::from_scheme_slice_with_port(SigScheme::Ed25519, bytes, sig_port)
    }

    /// Returns the pinned [`SigScheme`] enforced strictly prior to cryptographic verification.
    #[inline(always)]
    #[must_use]
    pub const fn scheme(&self) -> SigScheme {
        self.scheme
    }

    /// Borrows the exact raw verifying key bytes as a slice.
    #[inline(always)]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the raw 32-byte Ed25519 public key when `scheme == SigScheme::Ed25519`.
    #[inline]
    #[must_use]
    pub fn as_ed25519_bytes(&self) -> Option<[u8; PUBLIC_KEY_BYTES]> {
        if self.scheme == SigScheme::Ed25519 {
            self.as_slice().try_into().ok()
        } else {
            None
        }
    }
}

impl PartialEq for VerifyingPublicKey {
    fn eq(&self, other: &Self) -> bool {
        self.scheme == other.scheme && self.as_slice() == other.as_slice()
    }
}

impl Eq for VerifyingPublicKey {}

impl Hash for VerifyingPublicKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.scheme.hash(state);
        self.as_slice().hash(state);
    }
}

impl fmt::Debug for VerifyingPublicKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "VerifyingPublicKey {{ scheme: {:?}, len: {} }}",
            self.scheme,
            self.bytes.len()
        )
    }
}

/// Fixed-stack domain-separated signature transcript buffer (`0 alloc`, sized for up to
/// [`MAX_HASH_BYTES`] = `128 B` future PQ digests).
pub struct BoundSigMessage {
    buf: [u8; MAX_BOUND_SIG_MESSAGE_BYTES],
    len: usize,
}

impl BoundSigMessage {
    /// Borrows the exact domain-separated transcript bytes to sign or verify.
    #[inline(always)]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

/// Builds the canonical `LMNK-V1` container signature transcript bound to `header` (`version`,
/// `domain_tag`, `profile_kind`, `container_flags`), `hash_scheme.code_u16()`,
/// `sig_scheme.code_u16()`, `digest.len() as u32`, and `digest`.
///
/// # Errors
/// Returns [`IntegrityError::MalformedPayload`] if `digest.len()` disagrees with `hash_scheme`.
pub fn build_container_sig_message(
    header: &ContainerHeader,
    hash_scheme: HashScheme,
    sig_scheme: SigScheme,
    digest: &[u8],
) -> Result<BoundSigMessage, IntegrityError> {
    let mut buf = [0u8; MAX_BOUND_SIG_MESSAGE_BYTES];
    let len = encode_canonical_sig_transcript(header, hash_scheme, sig_scheme, digest, &mut buf)?;
    Ok(BoundSigMessage { buf, len })
}

/// Builds the canonical `LMNK-V1-PKG` `.lmnkp` archive signature transcript bound to
/// `hash_scheme.code_u16()`, `sig_scheme.code_u16()`, `digest.len() as u32`, and `digest`.
///
/// # Errors
/// Returns [`IntegrityError::MalformedPayload`] if `digest.len()` disagrees with `hash_scheme`.
pub fn build_archive_sig_message(
    hash_scheme: HashScheme,
    sig_scheme: SigScheme,
    digest: &[u8],
) -> Result<BoundSigMessage, IntegrityError> {
    if digest.len() != hash_scheme.digest_len() || digest.len() > MAX_HASH_BYTES {
        return Err(IntegrityError::MalformedPayload);
    }
    let total = ARCHIVE_SIG_DOMAIN.len() + 2 + 2 + 4 + digest.len();
    if total > MAX_BOUND_SIG_MESSAGE_BYTES {
        return Err(IntegrityError::MalformedPayload);
    }
    let mut buf = [0u8; MAX_BOUND_SIG_MESSAGE_BYTES];
    let mut pos = 0usize;
    buf[pos..pos + ARCHIVE_SIG_DOMAIN.len()].copy_from_slice(ARCHIVE_SIG_DOMAIN);
    pos += ARCHIVE_SIG_DOMAIN.len();
    buf[pos..pos + 2].copy_from_slice(&hash_scheme.code_u16().to_le_bytes());
    pos += 2;
    buf[pos..pos + 2].copy_from_slice(&sig_scheme.code_u16().to_le_bytes());
    pos += 2;
    buf[pos..pos + 4].copy_from_slice(&(digest.len() as u32).to_le_bytes());
    pos += 4;
    buf[pos..pos + digest.len()].copy_from_slice(digest);
    Ok(BoundSigMessage { buf, len: total })
}

/// Encodes a cryptographic digest slice as lowercase hexadecimal (`2 * digest.len()` ASCII chars).
#[must_use]
pub fn digest_to_hex(digest: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(digest.len() * 2);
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

/// Computes the canonical `LMNK-V1-HASH` digest over `header` and strictly ascending non-security
/// `sections` via `liminika_core::digest_canonical_container_parts` and `digest_port`.
///
/// # Errors
/// Returns [`IntegrityError`] if `sections` are non-ascending, empty-payload, or `digest_port`
/// rejects the request.
pub fn compute_container_digest_with_port(
    scheme: HashScheme,
    header: &ContainerHeader,
    sections: &[SectionInput<'_>],
    digest_port: &dyn DigestPort,
) -> Result<BoundedDigest, IntegrityError> {
    let mut buf = [0u8; MAX_HASH_BYTES];
    let written =
        digest_canonical_container_parts(header, sections, scheme, digest_port, &mut buf)?;
    BoundedDigest::from_slice(&buf[..written])
}

/// Computes the canonical `LMNK-V1-PKG-HASH` digest over `.lmnkp` archive entries sorted by UTF-8
/// entry name (excluding integrity/signature entries), binding `scheme.code_u16()`, via
/// `digest_port`.
///
/// # Errors
/// Returns [`IntegrityError`] if `digest_port` rejects the scheme or returns an invalid length.
pub fn compute_archive_entries_digest_with_port(
    scheme: HashScheme,
    entries: &[(&str, &[u8])],
    digest_port: &dyn DigestPort,
) -> Result<BoundedDigest, IntegrityError> {
    let mut filtered: Vec<(&str, &[u8])> = entries
        .iter()
        .copied()
        .filter(|&(name, _)| name != ARCHIVE_ENTRY_HASH && name != ARCHIVE_ENTRY_SIGNATURE)
        .collect();
    filtered.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

    let mut prefix = [0u8; ARCHIVE_HASH_DOMAIN.len() + 2];
    prefix[..ARCHIVE_HASH_DOMAIN.len()].copy_from_slice(ARCHIVE_HASH_DOMAIN);
    prefix[ARCHIVE_HASH_DOMAIN.len()..].copy_from_slice(&scheme.code_u16().to_le_bytes());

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

    let mut out = [0u8; MAX_HASH_BYTES];
    let written = digest_port.digest_chunks(scheme, &chunks, &mut out)?;
    if written != scheme.digest_len() {
        return Err(IntegrityError::MalformedPayload);
    }
    BoundedDigest::from_slice(&out[..written])
}

/// Encodes strictly ascending non-security `sections` into a 64-byte-aligned `Lv.2` `LMNK`
/// container sealed via canonical `LMNK-V1-*` BLAKE3 (`0xFF01`) and optional Ed25519 signature
/// (`0xFF02`) through `digest_port` and `signing_key`.
///
/// # Errors
/// Returns [`IntegrityError`] if `sections` pre-populate security kinds (`>= 0xFF00`), are not
/// strictly ascending, or violate container limits.
pub fn seal_container_sections_with_port(
    profile_kind: u16,
    container_flags: u32,
    topology_crc32: u32,
    domain_tag: u64,
    sections: &[SectionInput<'_>],
    digest_port: &dyn DigestPort,
    signing_key: Option<&dyn SigningKeyPort>,
) -> Result<Vec<u8>, IntegrityError> {
    for sec in sections {
        if is_security_section_kind(sec.kind) {
            return Err(IntegrityError::MalformedPayload);
        }
    }
    let hash_scheme = HashScheme::Blake3;
    let pseudo_header = ContainerHeader {
        signature: CONTAINER_SIGNATURE,
        version: CONTAINER_FORMAT_VERSION,
        topology_crc32,
        container_flags,
        total_size: 0,
        domain_tag,
        profile_kind,
        format_minor: 0,
        section_count: sections.len() as u16,
        header_reserved: 0,
        section_table_crc32: 0,
        reserved_future: [0; CONTAINER_RESERVED_LEN],
        header_crc32: 0,
    };
    let hash =
        compute_container_digest_with_port(hash_scheme, &pseudo_header, sections, digest_port)?;
    let hash_env = encode_hash_frame(hash_scheme, hash.as_slice())
        .map_err(|_| IntegrityError::MalformedPayload)?;
    let sig_env_opt = match signing_key {
        Some(kp) => {
            let sig_scheme = kp.scheme();
            let pk = kp.verifying_key_bytes();
            if pk.len() != sig_scheme.public_key_len() || pk.iter().all(|&b| b == 0) {
                return Err(IntegrityError::InvalidKey);
            }
            let msg = build_container_sig_message(
                &pseudo_header,
                hash_scheme,
                sig_scheme,
                hash.as_slice(),
            )?;
            let raw_sig = kp.sign_message(msg.as_bytes())?;
            let sig_env = encode_signature_frame(sig_scheme, &raw_sig)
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
        domain_tag,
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

struct ClassifiedHashAndSig<'a> {
    hash_scheme: HashScheme,
    embedded_hash: Option<BoundedDigest>,
    embedded_signature: Option<(SigScheme, &'a [u8])>,
}

fn classify_hash_and_sig_frames<'a>(
    raw_hash: Option<&'a [u8]>,
    raw_sig: Option<&'a [u8]>,
    policy: &IntegrityPolicy,
) -> Result<ClassifiedHashAndSig<'a>, IntegrityError> {
    if raw_sig.is_some() && raw_hash.is_none() {
        return Err(IntegrityError::SignatureWithoutContentHash);
    }

    let hash_outcome = classify_crypto_frame(
        raw_hash.map(Unclassified::new),
        CryptoFramePolicy {
            kind: CryptoFrameKind::Hash,
            min_scheme: HASH_SCHEME_BLAKE3,
            pinned_scheme: None,
            required: false,
        },
    )
    .map_err(map_hash_framing_reject)?;

    let (hash_scheme, embedded_hash) = match hash_outcome {
        CryptoFrameOutcome::Unobserved => (HashScheme::Blake3, None),
        CryptoFrameOutcome::Interior(obs) => {
            let env = obs.into_inner();
            let scheme = HashScheme::from_code(env.header.scheme_id)
                .ok_or(IntegrityError::UnsupportedHashScheme(env.header.scheme_id))?;
            let digest = BoundedDigest::from_slice(env.payload)?;
            (scheme, Some(digest))
        }
    };

    let pinned_sig_scheme = match policy {
        IntegrityPolicy::RequireSignature(pk) => Some(pk.scheme().code()),
        IntegrityPolicy::AllowUnsigned | IntegrityPolicy::RequireContentHash => None,
    };
    let sig_outcome = classify_crypto_frame(
        raw_sig.map(Unclassified::new),
        CryptoFramePolicy {
            kind: CryptoFrameKind::Signature,
            min_scheme: SIG_SCHEME_ED25519,
            pinned_scheme: pinned_sig_scheme,
            required: false,
        },
    )
    .map_err(map_sig_framing_reject)?;

    let embedded_signature = match sig_outcome {
        CryptoFrameOutcome::Unobserved => None,
        CryptoFrameOutcome::Interior(obs) => {
            let env = obs.into_inner();
            let scheme = SigScheme::from_code(env.header.scheme_id).ok_or(
                IntegrityError::UnsupportedSignatureScheme(env.header.scheme_id),
            )?;
            Some((scheme, env.payload))
        }
    };

    Ok(ClassifiedHashAndSig {
        hash_scheme,
        embedded_hash,
        embedded_signature,
    })
}

/// Verifies an already-parsed [`ContainerView`] against `policy` via `framing`, `digest_port`,
/// and `sig_port` without re-parsing the outer container buffer.
///
/// # Errors
/// Returns [`IntegrityError`] on unknown security sections (`0xFF00..=0xFFFF` outside
/// `{0xFF01, 0xFF02}`), tampered content, unsupported PQ/fork schemes, key-scheme mismatch,
/// standalone signatures, or unmet [`IntegrityPolicy`].
pub fn verify_container_view_integrity_with_port(
    view: &ContainerView<'_>,
    policy: &IntegrityPolicy,
    digest_port: &dyn DigestPort,
    sig_port: &dyn SignatureVerifierPort,
) -> Result<IntegrityReport, IntegrityError> {
    let mut raw_hash: Option<&[u8]> = None;
    let mut raw_sig: Option<&[u8]> = None;

    for idx in 0..view.section_count() {
        let (entry, payload) = view.section_at(idx).ok_or(ContainerError::Corrupted)?;
        if entry.kind == SECTION_KIND_CONTENT_HASH {
            if entry.flags != 0 || raw_hash.is_some() {
                return Err(IntegrityError::MalformedPayload);
            }
            raw_hash = Some(payload);
        } else if entry.kind == SECTION_KIND_SIGNATURE {
            if entry.flags != 0 || raw_sig.is_some() {
                return Err(IntegrityError::MalformedPayload);
            }
            raw_sig = Some(payload);
        } else if is_security_section_kind(entry.kind) {
            return Err(IntegrityError::MalformedPayload);
        }
    }

    let classified = classify_hash_and_sig_frames(raw_hash, raw_sig, policy)?;
    let mut digest_buf = [0u8; MAX_HASH_BYTES];
    let written =
        digest_canonical_container(view, classified.hash_scheme, digest_port, &mut digest_buf)?;
    let computed_hash = BoundedDigest::from_slice(&digest_buf[..written])?;
    let header = *view.header();
    finalize_integrity_verification(
        SigTranscriptTarget::Container(&header),
        classified.hash_scheme,
        computed_hash,
        classified.embedded_hash,
        classified.embedded_signature,
        policy,
        sig_port,
    )
}

/// Parses an untrusted `Unclassified<&[u8]>` `LMNK` binary container once via
/// [`ContainerView::parse_unclassified`] and verifies its `0xFF01`/`0xFF02` security sections
/// fail-closed, returning both the observed [`ContainerView`] clearance and [`IntegrityReport`].
///
/// # Errors
/// Returns [`IntegrityError`] on container parsing, structural ordering, or integrity failure.
pub fn parse_and_verify_container_with_port<'a>(
    raw: Unclassified<&'a [u8]>,
    policy: &IntegrityPolicy,
    digest_port: &dyn DigestPort,
    sig_port: &dyn SignatureVerifierPort,
) -> Result<(Clearance<Observed, ContainerView<'a>>, IntegrityReport), IntegrityError> {
    let obs = ContainerView::parse_unclassified(raw)?;
    let report =
        verify_container_view_integrity_with_port(obs.as_ref(), policy, digest_port, sig_port)?;
    Ok((obs, report))
}

/// Parses an untrusted `Unclassified<&[u8]>` `LMNK` binary container and verifies its `8 B`-
/// framed content hash (`0xFF01`) and optional signature (`0xFF02`) fail-closed via
/// `framing::classify_crypto_frame`, `digest_port`, and `sig_port`.
///
/// # Errors
/// Returns [`IntegrityError`] on container corruption, tampering, unknown security sections,
/// unsupported future/fork schemes, key-scheme mismatch, standalone signatures, or unmet
/// [`IntegrityPolicy`].
pub fn verify_container_integrity_with_port(
    raw: Unclassified<&[u8]>,
    policy: &IntegrityPolicy,
    digest_port: &dyn DigestPort,
    sig_port: &dyn SignatureVerifierPort,
) -> Result<IntegrityReport, IntegrityError> {
    let (_obs, report) = parse_and_verify_container_with_port(raw, policy, digest_port, sig_port)?;
    Ok(report)
}

/// Verifies `.lmnkp` archive entries (`integrity.lmnkhash` plus optional `signature.lmnksig`)
/// fail-closed via `framing::classify_crypto_frame`, `digest_port`, and `sig_port`.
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
    digest_port: &dyn DigestPort,
    sig_port: &dyn SignatureVerifierPort,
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

    let classified = classify_hash_and_sig_frames(raw_hash, raw_sig, policy)?;
    let computed_hash =
        compute_archive_entries_digest_with_port(classified.hash_scheme, entries, digest_port)?;
    finalize_integrity_verification(
        SigTranscriptTarget::Archive,
        classified.hash_scheme,
        computed_hash,
        classified.embedded_hash,
        classified.embedded_signature,
        policy,
        sig_port,
    )
}

enum SigTranscriptTarget<'a> {
    Container(&'a ContainerHeader),
    Archive,
}

fn finalize_integrity_verification(
    target: SigTranscriptTarget<'_>,
    hash_scheme: HashScheme,
    computed_hash: BoundedDigest,
    embedded_hash: Option<BoundedDigest>,
    embedded_signature: Option<(SigScheme, &[u8])>,
    policy: &IntegrityPolicy,
    sig_port: &dyn SignatureVerifierPort,
) -> Result<IntegrityReport, IntegrityError> {
    if embedded_signature.is_some() && embedded_hash.is_none() {
        return Err(IntegrityError::SignatureWithoutContentHash);
    }
    if let Some(emb) = embedded_hash
        && !ct_eq_slice(emb.as_slice(), computed_hash.as_slice())
    {
        return Err(IntegrityError::ContentHashMismatch);
    }

    let (trust_level, signature_status) = match (policy, embedded_hash, embedded_signature) {
        (IntegrityPolicy::RequireSignature(trusted_pk), Some(_), Some((sig_scheme, sig_bytes))) => {
            if sig_scheme != trusted_pk.scheme() {
                return Err(IntegrityError::KeySchemeMismatch {
                    expected: trusted_pk.scheme().code(),
                    found: sig_scheme.code(),
                });
            }
            let msg = match target {
                SigTranscriptTarget::Container(hdr) => build_container_sig_message(
                    hdr,
                    hash_scheme,
                    sig_scheme,
                    computed_hash.as_slice(),
                )?,
                SigTranscriptTarget::Archive => {
                    build_archive_sig_message(hash_scheme, sig_scheme, computed_hash.as_slice())?
                }
            };
            sig_port.verify_strict(sig_scheme, trusted_pk.as_slice(), msg.as_bytes(), sig_bytes)?;
            (
                IntegrityTrustLevel::SignatureVerified,
                SignatureStatus::Verified { scheme: sig_scheme },
            )
        }
        (IntegrityPolicy::RequireSignature(_), _, None) => {
            return Err(IntegrityError::PolicyRequirementUnmet);
        }
        (IntegrityPolicy::RequireContentHash, Some(_), sig_opt) => (
            IntegrityTrustLevel::ContentHashVerified,
            match sig_opt {
                Some((scheme, _)) => SignatureStatus::UncheckedPresent { scheme },
                None => SignatureStatus::Absent,
            },
        ),
        (IntegrityPolicy::RequireContentHash, None, _) => {
            return Err(IntegrityError::PolicyRequirementUnmet);
        }
        (IntegrityPolicy::AllowUnsigned, Some(_), sig_opt) => (
            IntegrityTrustLevel::ContentHashVerified,
            match sig_opt {
                Some((scheme, _)) => SignatureStatus::UncheckedPresent { scheme },
                None => SignatureStatus::Absent,
            },
        ),
        (IntegrityPolicy::AllowUnsigned, None, None) => {
            (IntegrityTrustLevel::Unsigned, SignatureStatus::Absent)
        }
        (_, None, Some(_)) => {
            return Err(IntegrityError::SignatureWithoutContentHash);
        }
    };

    Ok(IntegrityReport {
        trust_level,
        scheme: hash_scheme,
        computed_hash,
        embedded_hash,
        signature_status,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_core::{
        CONTAINER_DOMAIN_TAG_CORE, CONTAINER_FLAG_SNAPSHOT, CONTAINER_HEADER_BYTES,
        CONTAINER_HEADER_CRC_SPAN, CONTAINER_PROFILE_CACHE, CONTAINER_PROFILE_STATE,
        HDR_OFF_HEADER_CRC32, HDR_OFF_PROFILE_KIND, SECTION_KIND_KERNEL_STATE, compute_crc32_ieee,
    };

    struct StubDigestAndSig;

    impl DigestPort for StubDigestAndSig {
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
            out[..need].fill(0);
            out[0] = scheme.code();
            let mut acc = 0x1357_9BDFu32;
            for &c in chunks {
                acc ^= compute_crc32_ieee(c);
                for (i, &b) in c.iter().enumerate() {
                    out[i % need] ^= b;
                }
            }
            out[need - 4..need].copy_from_slice(&acc.to_le_bytes());
            Ok(need)
        }
    }

    impl SignatureVerifierPort for StubDigestAndSig {
        fn validate_public_key(
            &self,
            scheme: SigScheme,
            public_key: &[u8],
        ) -> Result<(), CoreCryptoError> {
            if public_key.len() != scheme.public_key_len() || public_key.iter().all(|&b| b == 0) {
                return Err(CoreCryptoError::InvalidKey);
            }
            Ok(())
        }

        fn verify_strict(
            &self,
            scheme: SigScheme,
            public_key: &[u8],
            message: &[u8],
            signature: &[u8],
        ) -> Result<(), CoreCryptoError> {
            self.validate_public_key(scheme, public_key)?;
            if signature.len() != scheme.signature_len() {
                return Err(CoreCryptoError::InvalidLength);
            }
            let expected = compute_crc32_ieee(message).to_le_bytes();
            if signature[..4] != expected || signature[4] != public_key[0] {
                return Err(CoreCryptoError::SignatureVerificationFailed);
            }
            Ok(())
        }
    }

    struct StubSigner([u8; PUBLIC_KEY_BYTES]);

    impl SigningKeyPort for StubSigner {
        fn scheme(&self) -> SigScheme {
            SigScheme::Ed25519
        }

        fn verifying_key_bytes(&self) -> &[u8] {
            &self.0
        }

        fn sign_message(&self, message: &[u8]) -> Result<Vec<u8>, CryptoError> {
            let mut sig = vec![0u8; SIGNATURE_BYTES];
            sig[..4].copy_from_slice(&compute_crc32_ieee(message).to_le_bytes());
            sig[4] = self.0[0];
            Ok(sig)
        }
    }

    #[test]
    fn integrity_finalize_rejects_standalone_sig_hash_mismatch_and_marks_unchecked_present() {
        let stub = StubDigestAndSig;
        let digest = BoundedDigest::from_blake3([0x11u8; 32]);
        let tampered = BoundedDigest::from_blake3([0x22u8; 32]);
        let sig = [0xAAu8; 64];

        assert_eq!(
            finalize_integrity_verification(
                SigTranscriptTarget::Archive,
                HashScheme::Blake3,
                digest,
                None,
                Some((SigScheme::Ed25519, &sig)),
                &IntegrityPolicy::AllowUnsigned,
                &stub,
            ),
            Err(IntegrityError::SignatureWithoutContentHash)
        );
        assert_eq!(
            finalize_integrity_verification(
                SigTranscriptTarget::Archive,
                HashScheme::Blake3,
                digest,
                Some(tampered),
                None,
                &IntegrityPolicy::RequireContentHash,
                &stub,
            ),
            Err(IntegrityError::ContentHashMismatch)
        );
        let unchecked = finalize_integrity_verification(
            SigTranscriptTarget::Archive,
            HashScheme::Blake3,
            digest,
            Some(digest),
            Some((SigScheme::Ed25519, &sig)),
            &IntegrityPolicy::RequireContentHash,
            &stub,
        )
        .expect("unchecked sig under RequireContentHash");
        assert_eq!(
            unchecked.trust_level,
            IntegrityTrustLevel::ContentHashVerified
        );
        assert_eq!(
            unchecked.signature_status,
            SignatureStatus::UncheckedPresent {
                scheme: SigScheme::Ed25519,
            }
        );
    }

    #[test]
    fn canonical_v1_transcript_catches_profile_kind_and_cross_profile_sig_transplant() {
        let stub = StubDigestAndSig;
        let signer = StubSigner([0x77u8; PUBLIC_KEY_BYTES]);
        let pk = VerifyingPublicKey::from_bytes_with_port(signer.0, &stub).expect("pk");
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
            CONTAINER_DOMAIN_TAG_CORE,
            &[sec],
            &stub,
            Some(&signer),
        )
        .expect("seal");
        let rep = verify_container_integrity_with_port(
            Unclassified::new(&sealed),
            &IntegrityPolicy::RequireSignature(pk.clone()),
            &stub,
            &stub,
        )
        .expect("verify signed");
        assert_eq!(rep.trust_level, IntegrityTrustLevel::SignatureVerified);
        assert_eq!(
            rep.signature_status,
            SignatureStatus::Verified {
                scheme: SigScheme::Ed25519,
            }
        );

        // Mutate profile_kind from State (1) to Cache (2) and recompute header_crc32:
        // ContainerView::parse accepts it, but canonical LMNK-V1 digest MUST fail closed.
        let mut tampered = sealed;
        tampered[HDR_OFF_PROFILE_KIND..HDR_OFF_PROFILE_KIND + 2]
            .copy_from_slice(&CONTAINER_PROFILE_CACHE.to_le_bytes());
        let new_crc = compute_crc32_ieee(&tampered[..CONTAINER_HEADER_CRC_SPAN]);
        tampered[HDR_OFF_HEADER_CRC32..CONTAINER_HEADER_BYTES]
            .copy_from_slice(&new_crc.to_le_bytes());
        assert!(ContainerView::parse(&tampered).is_ok());
        assert_eq!(
            verify_container_integrity_with_port(
                Unclassified::new(&tampered),
                &IntegrityPolicy::RequireContentHash,
                &stub,
                &stub,
            )
            .unwrap_err(),
            IntegrityError::ContentHashMismatch
        );

        // Cross-profile signature transplant: recompute Cache digest, transplant State signature.
        let view_t = ContainerView::parse(&tampered).expect("view");
        let cache_digest =
            compute_container_digest_with_port(HashScheme::Blake3, view_t.header(), &[sec], &stub)
                .expect("cache digest");
        let state_msg = build_container_sig_message(
            &ContainerHeader {
                profile_kind: CONTAINER_PROFILE_STATE,
                ..*view_t.header()
            },
            HashScheme::Blake3,
            SigScheme::Ed25519,
            cache_digest.as_slice(),
        )
        .expect("state msg");
        let transplanted_sig = signer.sign_message(state_msg.as_bytes()).expect("sign");
        let hash_env = encode_hash_frame(HashScheme::Blake3, cache_digest.as_slice()).unwrap();
        let sig_env = encode_signature_frame(SigScheme::Ed25519, &transplanted_sig).unwrap();
        let all = [
            sec,
            SectionInput {
                kind: SECTION_KIND_CONTENT_HASH,
                flags: 0,
                payload: &hash_env,
            },
            SectionInput {
                kind: SECTION_KIND_SIGNATURE,
                flags: 0,
                payload: &sig_env,
            },
        ];
        let req = required_container_len(&all).expect("len");
        let mut cross_buf = vec![0u8; req];
        let n = encode_container(
            CONTAINER_PROFILE_CACHE,
            CONTAINER_FLAG_SNAPSHOT,
            0x1234_5678,
            CONTAINER_DOMAIN_TAG_CORE,
            &all,
            &mut cross_buf,
        )
        .expect("encode cross");
        cross_buf.truncate(n);
        assert_eq!(
            verify_container_integrity_with_port(
                Unclassified::new(&cross_buf),
                &IntegrityPolicy::RequireSignature(pk.clone()),
                &stub,
                &stub,
            )
            .unwrap_err(),
            IntegrityError::SignatureVerificationFailed
        );
    }

    #[test]
    fn crypto_frame_rejects_legacy_names_fork_band_and_key_scheme_mismatch() {
        use crate::framing::CryptoFrameHeader;

        let stub = StubDigestAndSig;
        let src = b"lmnk 1.0\nspace root {}\n";
        let valid_digest = compute_archive_entries_digest_with_port(
            HashScheme::Blake3,
            &[("source.lmnk", src.as_slice())],
            &stub,
        )
        .expect("archive digest");
        let valid_hash_env =
            encode_hash_frame(HashScheme::Blake3, valid_digest.as_slice()).expect("hash env");

        // 1. Legacy entry names fail closed.
        assert_eq!(
            verify_archive_entries_integrity_with_port(
                &[
                    ("source.lmnk", src.as_slice()),
                    ("integrity.blake3", valid_digest.as_slice()),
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
                    (ARCHIVE_ENTRY_HASH, valid_hash_env.as_slice()),
                    ("signature.ed25519", &[0xAAu8; 64]),
                ],
                &IntegrityPolicy::RequireContentHash,
                &stub,
                &stub,
            )
            .unwrap_err(),
            IntegrityError::MalformedPayload
        );

        // 2. Fork-band hash frame (0x81) -> UnsupportedHashScheme(0x81).
        let mut fork_hash = vec![0u8; 8 + 48];
        fork_hash[..8].copy_from_slice(
            &CryptoFrameHeader {
                frame_version: 1,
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

        // 3. Fork-band signature frame (0x81):
        //    - without pinned key -> UnsupportedSignatureScheme(0x81) (Exterior)
        //    - with pinned Ed25519 key -> KeySchemeMismatch (Undefined before crypto verify)
        let mut fork_sig = vec![0u8; 8 + 96];
        fork_sig[..8].copy_from_slice(
            &CryptoFrameHeader {
                frame_version: 1,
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
                    (ARCHIVE_ENTRY_HASH, valid_hash_env.as_slice()),
                    (ARCHIVE_ENTRY_SIGNATURE, &fork_sig),
                ],
                &IntegrityPolicy::RequireContentHash,
                &stub,
                &stub,
            )
            .unwrap_err(),
            IntegrityError::UnsupportedSignatureScheme(0x81)
        );
        let pk = VerifyingPublicKey::from_bytes_with_port([0x77u8; 32], &stub).expect("pk");
        assert_eq!(
            verify_archive_entries_integrity_with_port(
                &[
                    ("source.lmnk", src.as_slice()),
                    (ARCHIVE_ENTRY_HASH, valid_hash_env.as_slice()),
                    (ARCHIVE_ENTRY_SIGNATURE, &fork_sig),
                ],
                &IntegrityPolicy::RequireSignature(pk.clone()),
                &stub,
                &stub,
            )
            .unwrap_err(),
            IntegrityError::KeySchemeMismatch {
                expected: SIG_SCHEME_ED25519,
                found: 0x81,
            }
        );

        // 4. Archive vs container signature transcript domain separation + error conversions.
        let hdr = ContainerHeader {
            signature: CONTAINER_SIGNATURE,
            version: CONTAINER_FORMAT_VERSION,
            topology_crc32: 1,
            container_flags: CONTAINER_FLAG_SNAPSHOT,
            total_size: 0,
            domain_tag: CONTAINER_DOMAIN_TAG_CORE,
            profile_kind: CONTAINER_PROFILE_STATE,
            format_minor: 0,
            section_count: 1,
            header_reserved: 0,
            section_table_crc32: 0,
            reserved_future: [0; CONTAINER_RESERVED_LEN],
            header_crc32: 0,
        };
        let c_msg = build_container_sig_message(
            &hdr,
            HashScheme::Blake3,
            SigScheme::Ed25519,
            valid_digest.as_slice(),
        )
        .expect("c_msg");
        let a_msg = build_archive_sig_message(
            HashScheme::Blake3,
            SigScheme::Ed25519,
            valid_digest.as_slice(),
        )
        .expect("a_msg");
        assert_ne!(c_msg.as_bytes(), a_msg.as_bytes());
        assert_eq!(
            IntegrityError::from(CoreCryptoError::InvalidKey),
            IntegrityError::InvalidKey
        );
        assert_eq!(
            IntegrityError::from(StorageError::Acl(AclEnforceError::VerificationFailed)),
            IntegrityError::Acl(AclEnforceError::VerificationFailed)
        );
    }

    #[test]
    fn container_and_archive_security_section_framing_fails_closed() {
        use liminika_core::{SECTION_KIND_CONTENT_HASH, encode_container};

        let stub = StubDigestAndSig;
        let payload = [0x11u8; 16];
        let mut digest = [0u8; 32];
        stub.digest_chunks(HashScheme::Blake3, &[&payload], &mut digest)
            .expect("digest");

        // Security section (`0xFF01`) with `flags != 0` fails closed at Lv.2 encode.
        let mut bad_sec_flags = vec![0u8; 512];
        assert_eq!(
            encode_container(
                CONTAINER_PROFILE_STATE,
                CONTAINER_FLAG_SNAPSHOT,
                0x1234_5678,
                0,
                &[
                    SectionInput {
                        kind: SECTION_KIND_KERNEL_STATE,
                        flags: 0,
                        payload: &payload,
                    },
                    SectionInput {
                        kind: SECTION_KIND_CONTENT_HASH,
                        flags: 1,
                        payload: &digest,
                    },
                ],
                &mut bad_sec_flags,
            ),
            Err(ContainerError::InvalidArgument)
        );

        // Non-security sections placed after security sections fail closed under ascending order.
        let mut bad_order = vec![0u8; 512];
        assert_eq!(
            encode_container(
                CONTAINER_PROFILE_STATE,
                CONTAINER_FLAG_SNAPSHOT,
                0x1234_5678,
                0,
                &[
                    SectionInput {
                        kind: SECTION_KIND_CONTENT_HASH,
                        flags: 0,
                        payload: &digest,
                    },
                    SectionInput {
                        kind: SECTION_KIND_KERNEL_STATE,
                        flags: 0,
                        payload: &payload,
                    },
                ],
                &mut bad_order,
            ),
            Err(ContainerError::InvalidArgument)
        );

        // Non-canonical case variant of reserved integrity entry (`INTEGRITY.BLAKE3`) rejected.
        let case_entries: [(&str, &[u8]); 1] = [("INTEGRITY.BLAKE3", &[0u8; 32])];
        assert_eq!(
            verify_archive_entries_integrity_with_port(
                &case_entries,
                &IntegrityPolicy::RequireContentHash,
                &stub,
                &stub,
            )
            .unwrap_err(),
            IntegrityError::MalformedPayload
        );
    }
}
