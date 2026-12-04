// name: src/host/src/integrity.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cryptographic integrity (`ContentHash 0xFF01` SHA-256) and detached signature
//! (`Signature 0xFF02` Ed25519 `verify_strict`) built directly over `Lv.2` `liminika-core`
//! containers using audited external crates (`sha2`, `ed25519-dalek`, `zeroize`, `getrandom`).
//!
//! Zero custom cryptographic primitives appear anywhere in this module.

use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use liminika_core::{
    CONTAINER_HEADER_BYTES, ContainerError, ContainerHeader, ContainerView, SEC_OFF_FLAGS,
    SEC_OFF_LENGTH, SEC_OFF_OFFSET, SECTION_ENTRY_BYTES, SECTION_KIND_CONTENT_HASH,
    SECTION_KIND_SIGNATURE, SectionInput, encode_container, required_container_len,
};
use sha2::{Digest, Sha256};
use zeroize::{Zeroize, Zeroizing};

use crate::path_guard::{PathGuardError, validate_local_output_path};

/// Exact byte length of a SHA-256 `ContentHash` (`0xFF01`) digest (`32`).
pub const CONTENT_HASH_BYTES: usize = 32;

/// Exact byte length of an Ed25519 `Signature` (`0xFF02`) payload (`64`).
pub const SIGNATURE_BYTES: usize = 64;

/// Exact byte length of an Ed25519 verifying public key (`32`).
pub const PUBLIC_KEY_BYTES: usize = 32;

/// Exact byte length of an Ed25519 secret signing seed (`32`).
pub const SECRET_KEY_SEED_BYTES: usize = 32;

const CONTAINER_HASH_DOMAIN: &[u8] = b"LMNK-V07-CONTENT-HASH-V1\0";
const CONTAINER_SIG_DOMAIN: &[u8] = b"LMNK-V07-SIGNATURE-V1\0";
const MAX_KEY_FILE_BYTES: u64 = 1024;

/// Cryptographic trust level established after verifying an artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrityTrustLevel {
    /// Artifact carries neither a content hash nor a signature (permitted only by `AllowUnsigned`).
    Unsigned,
    /// Artifact carries a verified SHA-256 `ContentHash` (`0xFF01`).
    ContentHashVerified,
    /// Artifact carries both a verified SHA-256 `ContentHash` and a strictly verified Ed25519
    /// signature matching the caller-supplied trusted [`VerifyingPublicKey`].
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

/// Caller-enforced verification policy for `v0.7` `LMNK` binary containers.
///
/// Regardless of policy, any present but corrupted, mismatched, malformed, or standalone
/// integrity section fails closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrityPolicy {
    /// Allows unsigned local containers while still failing closed on tampered integrity sections.
    AllowUnsigned,
    /// Requires a valid SHA-256 `ContentHash` (`0xFF01`); rejects unsigned containers.
    RequireContentHash,
    /// Requires both a valid SHA-256 `ContentHash` and strict Ed25519 signature by the given key.
    RequireSignature(VerifyingPublicKey),
}

/// Verification summary emitted by [`verify_container_integrity`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntegrityReport {
    /// Established trust level.
    pub trust_level: IntegrityTrustLevel,
    /// Recomputed canonical SHA-256 content hash over header invariants and non-security sections.
    pub computed_hash: [u8; CONTENT_HASH_BYTES],
    /// Embedded `0xFF01` content hash if present.
    pub embedded_hash: Option<[u8; CONTENT_HASH_BYTES]>,
    /// Embedded `0xFF02` signature if present.
    pub embedded_signature: Option<[u8; SIGNATURE_BYTES]>,
}

/// Structured fail-closed error returned by cryptographic integrity operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IntegrityError {
    /// Underlying `Lv.2` container framing or CRC32 error.
    Container(ContainerError),
    /// Path guard rejection during key file I/O.
    PathGuard(PathGuardError),
    /// I/O error reading key material.
    Io(String),
    /// OS entropy source error during key generation.
    Rng(String),
    /// Key bytes had an invalid length or failed Ed25519 curve validation.
    InvalidKey(String),
    /// Integrity section (`0xFF01` or `0xFF02`) had an unexpected byte length.
    MalformedPayload(String),
    /// `0xFF02` signature appeared without a paired `0xFF01` content hash.
    SignatureWithoutContentHash,
    /// Embedded SHA-256 hash disagreed with the recomputed canonical transcript hash.
    ContentHashMismatch,
    /// Strict Ed25519 signature verification failed.
    SignatureVerificationFailed,
    /// Artifact did not meet the caller's minimum [`IntegrityPolicy`].
    PolicyRequirementUnmet(String),
}

impl fmt::Display for IntegrityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Container(e) => write!(f, "container error: {e:?}"),
            Self::PathGuard(e) => write!(f, "path guard error: {e}"),
            Self::Io(msg) => write!(f, "integrity I/O error: {msg}"),
            Self::Rng(msg) => write!(f, "CSPRNG error: {msg}"),
            Self::InvalidKey(msg) => write!(f, "invalid Ed25519 key: {msg}"),
            Self::MalformedPayload(msg) => write!(f, "malformed integrity payload: {msg}"),
            Self::SignatureWithoutContentHash => {
                f.write_str("signature section 0xFF02 present without content hash 0xFF01")
            }
            Self::ContentHashMismatch => f.write_str("SHA-256 content hash mismatch"),
            Self::SignatureVerificationFailed => {
                f.write_str("Ed25519 verify_strict signature verification failed")
            }
            Self::PolicyRequirementUnmet(msg) => {
                write!(f, "integrity policy requirement unmet: {msg}")
            }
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

/// Validated 32-byte Ed25519 verifying public key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VerifyingPublicKey([u8; PUBLIC_KEY_BYTES]);

impl VerifyingPublicKey {
    /// Validates and wraps a 32-byte Ed25519 verifying public key.
    ///
    /// # Errors
    /// Returns [`IntegrityError::InvalidKey`] if `bytes` is not a valid compressed Edwards point.
    pub fn from_bytes(bytes: [u8; PUBLIC_KEY_BYTES]) -> Result<Self, IntegrityError> {
        let _ = VerifyingKey::from_bytes(&bytes)
            .map_err(|e| IntegrityError::InvalidKey(format!("invalid public key: {e}")))?;
        Ok(Self(bytes))
    }

    /// Parses a public key from a raw 32-byte slice.
    ///
    /// # Errors
    /// Returns [`IntegrityError::InvalidKey`] if the slice length is not `32` or invalid.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, IntegrityError> {
        let arr: [u8; PUBLIC_KEY_BYTES] = bytes.try_into().map_err(|_| {
            IntegrityError::InvalidKey(format!(
                "expected {PUBLIC_KEY_BYTES} public key bytes, got {}",
                bytes.len()
            ))
        })?;
        Self::from_bytes(arr)
    }

    /// Loads a raw 32-byte verifying key from `path` with bounded reads (`MAX_KEY_FILE_BYTES`).
    ///
    /// # Errors
    /// Returns [`IntegrityError`] on path guard rejection, I/O error, or invalid key bytes.
    pub fn load_raw_file(path: &Path) -> Result<Self, IntegrityError> {
        validate_local_output_path(path)?;
        let file = File::open(path).map_err(|e| IntegrityError::Io(e.to_string()))?;
        let mut buf = Vec::new();
        file.take(MAX_KEY_FILE_BYTES + 1)
            .read_to_end(&mut buf)
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
        if (buf.len() as u64) > MAX_KEY_FILE_BYTES {
            return Err(IntegrityError::InvalidKey(
                "public key file exceeds size ceiling".to_string(),
            ));
        }
        Self::from_slice(&buf)
    }

    /// Returns the raw 32-byte public key.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; PUBLIC_KEY_BYTES] {
        &self.0
    }

    fn to_dalek(self) -> Result<VerifyingKey, IntegrityError> {
        VerifyingKey::from_bytes(&self.0)
            .map_err(|e| IntegrityError::InvalidKey(format!("invalid public key: {e}")))
    }
}

/// Zeroizing Ed25519 signing keypair backed by OS CSPRNG (`getrandom`).
pub struct SigningKeyPair {
    seed: Zeroizing<[u8; SECRET_KEY_SEED_BYTES]>,
    public: VerifyingPublicKey,
}

impl fmt::Debug for SigningKeyPair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SigningKeyPair {{ public: {:?}, seed: [REDACTED] }}",
            self.public
        )
    }
}

impl SigningKeyPair {
    /// Generates a fresh Ed25519 signing keypair from OS cryptographic randomness (`getrandom`).
    ///
    /// # Errors
    /// Returns [`IntegrityError::Rng`] if OS entropy fails.
    pub fn generate() -> Result<Self, IntegrityError> {
        let mut raw = [0u8; SECRET_KEY_SEED_BYTES];
        getrandom::fill(&mut raw).map_err(|e| IntegrityError::Rng(e.to_string()))?;
        let kp = Self::from_seed(raw);
        raw.zeroize();
        Ok(kp)
    }

    /// Constructs a [`SigningKeyPair`] deterministically from a 32-byte seed, scrubbing the local
    /// copy on drop via [`Zeroizing`].
    #[must_use]
    pub fn from_seed(seed: [u8; SECRET_KEY_SEED_BYTES]) -> Self {
        let signing = SigningKey::from_bytes(&seed);
        let pub_bytes = signing.verifying_key().to_bytes();
        Self {
            seed: Zeroizing::new(seed),
            public: VerifyingPublicKey(pub_bytes),
        }
    }

    /// Returns the paired [`VerifyingPublicKey`].
    #[must_use]
    pub const fn verifying_key(&self) -> VerifyingPublicKey {
        self.public
    }

    /// Signs a 32-byte container content hash under the `v0.7` signature domain separator.
    #[must_use]
    pub fn sign_container_hash(
        &self,
        content_hash: &[u8; CONTENT_HASH_BYTES],
    ) -> [u8; SIGNATURE_BYTES] {
        let signing = SigningKey::from_bytes(&self.seed);
        let mut msg = [0u8; 22 + CONTENT_HASH_BYTES];
        msg[..CONTAINER_SIG_DOMAIN.len()].copy_from_slice(CONTAINER_SIG_DOMAIN);
        msg[CONTAINER_SIG_DOMAIN.len()..].copy_from_slice(content_hash);
        let sig: Signature = signing.sign(&msg);
        sig.to_bytes()
    }
}

/// Computes a raw SHA-256 digest over arbitrary bytes (used for content-addressed resource refs).
#[must_use]
pub fn compute_sha256_bytes(data: &[u8]) -> [u8; CONTENT_HASH_BYTES] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize().into()
}

/// Computes the canonical domain-separated SHA-256 transcript over container header invariants
/// and non-security sections in exact container order.
#[must_use]
pub fn compute_container_content_hash(
    header: &ContainerHeader,
    sections: &[SectionInput<'_>],
) -> [u8; CONTENT_HASH_BYTES] {
    let mut hasher = Sha256::new();
    hasher.update(CONTAINER_HASH_DOMAIN);
    hasher.update(header.magic.to_le_bytes());
    hasher.update(header.version.to_le_bytes());
    hasher.update(header.topology_crc32.to_le_bytes());
    hasher.update(header.container_flags.to_le_bytes());
    hasher.update(header.timestamp_epoch_sec.to_le_bytes());

    for sec in sections {
        if sec.kind == SECTION_KIND_CONTENT_HASH || sec.kind == SECTION_KIND_SIGNATURE {
            continue;
        }
        hasher.update(sec.kind.to_le_bytes());
        hasher.update(sec.flags.to_le_bytes());
        hasher.update((sec.payload.len() as u64).to_le_bytes());
        hasher.update(sec.payload);
    }
    hasher.finalize().into()
}

/// Encodes `sections` into a 64-byte-aligned `Lv.2` `LMNK` container sealed with `0xFF01`
/// SHA-256 and, when `signing_key` is `Some`, a strict Ed25519 `0xFF02` signature.
///
/// # Errors
/// Returns [`IntegrityError`] if `sections` violate container limits or flags (e.g.,
/// `LOCAL | PORTABLE_PACKAGE` contamination).
pub fn seal_container_sections(
    container_flags: u32,
    topology_crc32: u32,
    timestamp_epoch_sec: u64,
    sections: &[SectionInput<'_>],
    signing_key: Option<&SigningKeyPair>,
) -> Result<Vec<u8>, IntegrityError> {
    for sec in sections {
        if sec.kind == SECTION_KIND_CONTENT_HASH || sec.kind == SECTION_KIND_SIGNATURE {
            return Err(IntegrityError::MalformedPayload(
                "caller must not pre-populate security sections before sealing".to_string(),
            ));
        }
    }
    let pseudo_header = ContainerHeader {
        magic: liminika_core::CONTAINER_MAGIC,
        version: liminika_core::CONTAINER_VERSION_V07,
        topology_crc32,
        container_flags,
        total_size: 0,
        timestamp_epoch_sec,
        section_table_offset: liminika_core::CONTAINER_HEADER_BYTES as u32,
        section_count: 0,
        header_size: liminika_core::CONTAINER_HEADER_BYTES as u16,
        reserved_future: [0; liminika_core::CONTAINER_RESERVED_LEN],
        header_crc32: 0,
    };
    let hash = compute_container_content_hash(&pseudo_header, sections);
    let sig_opt = signing_key.map(|kp| kp.sign_container_hash(&hash));

    let mut all_sections: Vec<SectionInput<'_>> = Vec::with_capacity(sections.len() + 2);
    all_sections.extend_from_slice(sections);
    all_sections.push(SectionInput {
        kind: SECTION_KIND_CONTENT_HASH,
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

/// Parses a `v0.7` `LMNK` binary container and verifies its SHA-256 (`0xFF01`) and Ed25519
/// (`0xFF02`, `verify_strict`) security sections against `policy` fail-closed.
///
/// # Errors
/// Returns [`IntegrityError`] on container corruption, tampering, malformed integrity payloads,
/// standalone signatures, or unmet [`IntegrityPolicy`].
pub fn verify_container_integrity(
    bytes: &[u8],
    policy: &IntegrityPolicy,
) -> Result<IntegrityReport, IntegrityError> {
    let view = ContainerView::parse(bytes)?;
    let header = view.header();

    let mut non_security: Vec<SectionInput<'_>> = Vec::with_capacity(view.section_count());
    let mut embedded_hash: Option<[u8; CONTENT_HASH_BYTES]> = None;
    let mut embedded_signature: Option<[u8; SIGNATURE_BYTES]> = None;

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
            let arr: [u8; CONTENT_HASH_BYTES] = payload.try_into().map_err(|_| {
                IntegrityError::MalformedPayload(format!(
                    "expected {CONTENT_HASH_BYTES} bytes for 0xFF01, got {}",
                    payload.len()
                ))
            })?;
            embedded_hash = Some(arr);
        } else if kind == SECTION_KIND_SIGNATURE {
            let arr: [u8; SIGNATURE_BYTES] = payload.try_into().map_err(|_| {
                IntegrityError::MalformedPayload(format!(
                    "expected {SIGNATURE_BYTES} bytes for 0xFF02, got {}",
                    payload.len()
                ))
            })?;
            embedded_signature = Some(arr);
        } else {
            non_security.push(SectionInput {
                kind,
                flags,
                payload,
            });
        }
    }

    let computed_hash = compute_container_content_hash(header, &non_security);

    if embedded_signature.is_some() && embedded_hash.is_none() {
        return Err(IntegrityError::SignatureWithoutContentHash);
    }

    if let Some(emb) = embedded_hash
        && emb != computed_hash
    {
        return Err(IntegrityError::ContentHashMismatch);
    }

    let trust_level = match (policy, embedded_hash, embedded_signature) {
        (IntegrityPolicy::RequireSignature(trusted_pk), Some(_), Some(sig_bytes)) => {
            verify_sig_strict(*trusted_pk, &computed_hash, &sig_bytes)?;
            IntegrityTrustLevel::SignatureVerified
        }
        (IntegrityPolicy::RequireSignature(_), _, None) => {
            return Err(IntegrityError::PolicyRequirementUnmet(
                "signature section 0xFF02 required by policy".to_string(),
            ));
        }
        (IntegrityPolicy::RequireContentHash, Some(_), _) => {
            IntegrityTrustLevel::ContentHashVerified
        }
        (IntegrityPolicy::RequireContentHash, None, _) => {
            return Err(IntegrityError::PolicyRequirementUnmet(
                "content hash section 0xFF01 required by policy".to_string(),
            ));
        }
        (IntegrityPolicy::AllowUnsigned, Some(_), _) => IntegrityTrustLevel::ContentHashVerified,
        (IntegrityPolicy::AllowUnsigned, None, None) => IntegrityTrustLevel::Unsigned,
        (_, None, Some(_)) => {
            return Err(IntegrityError::SignatureWithoutContentHash);
        }
    };

    Ok(IntegrityReport {
        trust_level,
        computed_hash,
        embedded_hash,
        embedded_signature,
    })
}

fn verify_sig_strict(
    trusted_pk: VerifyingPublicKey,
    content_hash: &[u8; CONTENT_HASH_BYTES],
    sig_bytes: &[u8; SIGNATURE_BYTES],
) -> Result<(), IntegrityError> {
    let vk = trusted_pk.to_dalek()?;
    let sig = Signature::from_bytes(sig_bytes);
    let mut msg = [0u8; 22 + CONTENT_HASH_BYTES];
    msg[..CONTAINER_SIG_DOMAIN.len()].copy_from_slice(CONTAINER_SIG_DOMAIN);
    msg[CONTAINER_SIG_DOMAIN.len()..].copy_from_slice(content_hash);
    vk.verify_strict(&msg, &sig)
        .map_err(|_| IntegrityError::SignatureVerificationFailed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_core::{
        CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_SNAPSHOT, SECTION_KIND_BOUND_BANK,
        SECTION_KIND_TRACE_BANK,
    };

    #[test]
    fn seal_verify_strict_tamper_reorder_and_standalone_signature_fail_closed() {
        let kp = SigningKeyPair::generate().expect("CSPRNG keygen");
        let wrong_kp = SigningKeyPair::from_seed([0x5Au8; SECRET_KEY_SEED_BYTES]);

        let sec_a = SectionInput {
            kind: SECTION_KIND_TRACE_BANK,
            flags: 0,
            payload: b"trace-bank-bytes-v07",
        };
        let sec_b = SectionInput {
            kind: SECTION_KIND_BOUND_BANK,
            flags: 0,
            payload: b"bound-bank-bytes-v07",
        };
        let flags = CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL;
        let signed = seal_container_sections(
            flags,
            0x1234_5678,
            1_700_000_000,
            &[sec_a, sec_b],
            Some(&kp),
        )
        .expect("seal signed");

        // Valid signature passes RequireSignature with trusted key, fails with wrong key.
        let rep = verify_container_integrity(
            &signed,
            &IntegrityPolicy::RequireSignature(kp.verifying_key()),
        )
        .expect("verified");
        assert_eq!(rep.trust_level, IntegrityTrustLevel::SignatureVerified);
        assert!(matches!(
            verify_container_integrity(
                &signed,
                &IntegrityPolicy::RequireSignature(wrong_kp.verifying_key())
            ),
            Err(IntegrityError::SignatureVerificationFailed)
        ));

        // 1-bit payload tamper with recomputed CRC32 still fails SHA-256 content hash check.
        let view = ContainerView::parse(&signed).unwrap();
        let (_, hash_payload) = view.find_section(SECTION_KIND_CONTENT_HASH).unwrap();
        let (_, sig_payload) = view.find_section(SECTION_KIND_SIGNATURE).unwrap();
        let mut tampered_a = sec_a.payload.to_vec();
        tampered_a[0] ^= 0x01;
        let tampered_secs = [
            SectionInput {
                kind: SECTION_KIND_TRACE_BANK,
                flags: 0,
                payload: &tampered_a,
            },
            sec_b,
            SectionInput {
                kind: SECTION_KIND_CONTENT_HASH,
                flags: 0,
                payload: hash_payload,
            },
            SectionInput {
                kind: SECTION_KIND_SIGNATURE,
                flags: 0,
                payload: sig_payload,
            },
        ];
        let mut tampered_buf = vec![0u8; required_container_len(&tampered_secs).unwrap()];
        encode_container(
            flags,
            0x1234_5678,
            1_700_000_000,
            &tampered_secs,
            &mut tampered_buf,
        )
        .unwrap();
        assert_eq!(
            verify_container_integrity(&tampered_buf, &IntegrityPolicy::AllowUnsigned).unwrap_err(),
            IntegrityError::ContentHashMismatch
        );

        // Section reorder attack fails SHA-256 content hash check.
        let reordered_secs = [
            sec_b,
            sec_a,
            SectionInput {
                kind: SECTION_KIND_CONTENT_HASH,
                flags: 0,
                payload: hash_payload,
            },
            SectionInput {
                kind: SECTION_KIND_SIGNATURE,
                flags: 0,
                payload: sig_payload,
            },
        ];
        let mut reordered_buf = vec![0u8; required_container_len(&reordered_secs).unwrap()];
        encode_container(
            flags,
            0x1234_5678,
            1_700_000_000,
            &reordered_secs,
            &mut reordered_buf,
        )
        .unwrap();
        assert_eq!(
            verify_container_integrity(&reordered_buf, &IntegrityPolicy::AllowUnsigned)
                .unwrap_err(),
            IntegrityError::ContentHashMismatch
        );

        // Standalone 0xFF02 without 0xFF01 fails closed.
        let solo_sig_secs = [
            sec_a,
            SectionInput {
                kind: SECTION_KIND_SIGNATURE,
                flags: 0,
                payload: sig_payload,
            },
        ];
        let mut solo_buf = vec![0u8; required_container_len(&solo_sig_secs).unwrap()];
        encode_container(
            flags,
            0x1234_5678,
            1_700_000_000,
            &solo_sig_secs,
            &mut solo_buf,
        )
        .unwrap();
        assert_eq!(
            verify_container_integrity(&solo_buf, &IntegrityPolicy::AllowUnsigned).unwrap_err(),
            IntegrityError::SignatureWithoutContentHash
        );

        // Invalid key length rejected.
        assert!(matches!(
            VerifyingPublicKey::from_slice(&[0u8; 16]),
            Err(IntegrityError::InvalidKey(_))
        ));
    }
}
