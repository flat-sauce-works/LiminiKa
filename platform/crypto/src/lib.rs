// name: platform/crypto/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Frozen physical cryptographic capability layer (`liminika-platform-crypto`, `Rank 2`).
//!
//! Sole workspace confinement room for the 5 audited cryptographic crates (`blake3`,
//! `ed25519-dalek`, `getrandom`, `sha2`, `zeroize`):
//! - `0` `std::fs`, `0` `std::net`, `0` `std::process`, `0` `std::env`.
//! - `0` `Rank 0` imports (`Law R2 = 0`).
//! - Implements [`liminika_runtime::TempNonceSource`], [`liminika_runtime::StateSealCipher`],
//!   [`liminika_runtime::SignatureVerifier`], and [`liminika_runtime::KeyProvider`].

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::fmt;

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use liminika_runtime::{
    CONTENT_HASH_BYTES, CryptoError, DormantSpaceState, HashAlgorithm, IntegrityError,
    IntegrityPolicy, IntegrityReport, KeyProvider, LmnkPackageError, PUBLIC_KEY_BYTES,
    SECRET_KEY_SEED_BYTES, SIGNATURE_BYTES, SignatureVerifier, StateIoError, StateLoadExpectation,
    StateSealCipher, TempNonceSource, VerifiedPackage, VerifyingPublicKey,
    build_archive_sig_message, build_container_sig_message, decode_lmnkl_for_space_with_port,
    encode_lmnkl_with_port, pack_lmnk_bytes_to_lmnkp_with_port,
    verify_archive_entries_integrity_with_port, verify_container_integrity_with_port,
    verify_lmnkp_bytes_with_port, verify_lmnkp_with_port,
};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

/// OS CSPRNG-backed [`TempNonceSource`] powered by `getrandom`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct OsNonceSource;

impl OsNonceSource {
    /// Constructs an [`OsNonceSource`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TempNonceSource for OsNonceSource {
    fn next_nonce_16(&self) -> Result<[u8; 16], CryptoError> {
        let mut buf = [0u8; 16];
        getrandom::fill(&mut buf).map_err(|_| CryptoError::RngFailed)?;
        if buf.iter().all(|&b| b == 0) {
            return Err(CryptoError::RngFailed);
        }
        Ok(buf)
    }
}

enum StreamHasher {
    Blake3(Box<blake3::Hasher>),
    Sha256(Sha256),
}

impl StreamHasher {
    fn new(algo: HashAlgorithm) -> Self {
        match algo {
            HashAlgorithm::Blake3 => Self::Blake3(Box::new(blake3::Hasher::new())),
            HashAlgorithm::Sha256 => Self::Sha256(Sha256::new()),
        }
    }

    fn update(&mut self, data: &[u8]) {
        match self {
            Self::Blake3(hasher) => {
                hasher.update(data);
            }
            Self::Sha256(hasher) => {
                hasher.update(data);
            }
        }
    }

    fn finalize(self) -> [u8; CONTENT_HASH_BYTES] {
        match self {
            Self::Blake3(hasher) => *hasher.finalize().as_bytes(),
            Self::Sha256(hasher) => hasher.finalize().into(),
        }
    }
}

/// Audited physical cryptographic provider implementing [`StateSealCipher`] (BLAKE3 / SHA-256) and
/// [`SignatureVerifier`] (Ed25519 `verify_strict`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AuditedCryptoProvider;

impl AuditedCryptoProvider {
    /// Constructs an [`AuditedCryptoProvider`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl StateSealCipher for AuditedCryptoProvider {
    fn digest(&self, algo: HashAlgorithm, data: &[u8]) -> [u8; 32] {
        compute_digest_bytes(algo, data)
    }

    fn digest_chunks(&self, algo: HashAlgorithm, chunks: &[&[u8]]) -> [u8; 32] {
        let mut hasher = StreamHasher::new(algo);
        for chunk in chunks {
            hasher.update(chunk);
        }
        hasher.finalize()
    }
}

impl SignatureVerifier for AuditedCryptoProvider {
    fn validate_public_key(&self, pubkey: &[u8; 32]) -> Result<(), CryptoError> {
        let vk = VerifyingKey::from_bytes(pubkey).map_err(|_| CryptoError::InvalidKey)?;
        if vk.is_weak() {
            return Err(CryptoError::InvalidKey);
        }
        Ok(())
    }

    fn verify_strict(
        &self,
        pubkey: &[u8; 32],
        message: &[u8],
        signature: &[u8; 64],
    ) -> Result<(), CryptoError> {
        let vk = VerifyingKey::from_bytes(pubkey).map_err(|_| CryptoError::InvalidKey)?;
        if vk.is_weak() {
            return Err(CryptoError::InvalidKey);
        }
        let sig = Signature::from_bytes(signature);
        vk.verify_strict(message, &sig)
            .map_err(|_| CryptoError::SignatureVerificationFailed)
    }
}

/// Move-only, zeroizing Ed25519 signing keypair backed by OS CSPRNG (`getrandom`).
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
    /// Returns [`IntegrityError::RngFailed`] if OS entropy fails or returns an all-zero seed.
    pub fn generate() -> Result<Self, IntegrityError> {
        let mut seed = Zeroizing::new([0u8; SECRET_KEY_SEED_BYTES]);
        getrandom::fill(&mut *seed).map_err(|_| IntegrityError::RngFailed)?;
        if seed.iter().all(|&b| b == 0) {
            return Err(IntegrityError::RngFailed);
        }
        Ok(Self::from_zeroizing_seed(seed))
    }

    fn from_zeroizing_seed(seed: Zeroizing<[u8; SECRET_KEY_SEED_BYTES]>) -> Self {
        let signing = SigningKey::from_bytes(&seed);
        let pub_bytes = signing.verifying_key().to_bytes();
        Self {
            seed,
            public: VerifyingPublicKey::from_validated_raw(pub_bytes),
        }
    }

    /// Validates and constructs a [`SigningKeyPair`] deterministically from a 32-byte seed,
    /// rejecting degenerate all-zero seeds fail-closed and scrubbing the local copy on drop via
    /// [`Zeroizing`].
    ///
    /// # Errors
    /// Returns [`CryptoError::InvalidKey`] if all 32 bytes are zero.
    pub fn from_seed(seed: [u8; SECRET_KEY_SEED_BYTES]) -> Result<Self, CryptoError> {
        let seed = Zeroizing::new(seed);
        if seed.iter().all(|&b| b == 0) {
            return Err(CryptoError::InvalidKey);
        }
        Ok(Self::from_zeroizing_seed(seed))
    }

    /// Validates and constructs a [`SigningKeyPair`] from a raw seed byte slice, rejecting
    /// wrong lengths and degenerate all-zero seeds fail-closed.
    ///
    /// # Errors
    /// Returns [`IntegrityError::InvalidKey`] if length is not `32` or all bytes are zero.
    pub fn from_seed_slice(bytes: &[u8]) -> Result<Self, IntegrityError> {
        if bytes.len() != SECRET_KEY_SEED_BYTES || bytes.iter().all(|&b| b == 0) {
            return Err(IntegrityError::InvalidKey);
        }
        let mut seed = Zeroizing::new([0u8; SECRET_KEY_SEED_BYTES]);
        seed.copy_from_slice(bytes);
        Ok(Self::from_zeroizing_seed(seed))
    }

    /// Returns the paired [`VerifyingPublicKey`].
    #[inline(always)]
    #[must_use]
    pub const fn verifying_key(&self) -> VerifyingPublicKey {
        self.public
    }

    /// Passes the 32-byte seed temporarily to a scoped persistence sink without exposing a raw
    /// getter reference outside the callback.
    ///
    /// # Errors
    /// Propagates any error returned by `sink`.
    pub fn save_via<E, F>(&self, sink: F) -> Result<(), E>
    where
        F: FnOnce(&[u8]) -> Result<(), E>,
    {
        sink(self.seed.as_slice())
    }

    /// Signs a 32-byte container digest bound to `algo.section_kind()` (`0xFF01` or `0xFF03`).
    #[must_use]
    pub fn sign_container_digest(
        &self,
        algo: HashAlgorithm,
        content_hash: &[u8; CONTENT_HASH_BYTES],
    ) -> [u8; SIGNATURE_BYTES] {
        let msg = build_container_sig_message(algo, content_hash);
        self.sign_message(msg.as_bytes())
    }

    /// Signs a 32-byte `.lmnkp` archive digest bound to `algo.section_kind()`.
    #[must_use]
    pub fn sign_archive_digest(
        &self,
        algo: HashAlgorithm,
        content_hash: &[u8; CONTENT_HASH_BYTES],
    ) -> [u8; SIGNATURE_BYTES] {
        let msg = build_archive_sig_message(algo, content_hash);
        self.sign_message(msg.as_bytes())
    }
}

impl KeyProvider for SigningKeyPair {
    fn verifying_key_bytes(&self) -> [u8; PUBLIC_KEY_BYTES] {
        *self.public.as_bytes()
    }

    fn sign_message(&self, message: &[u8]) -> [u8; SIGNATURE_BYTES] {
        let signing = SigningKey::from_bytes(&self.seed);
        let sig: Signature = signing.sign(message);
        sig.to_bytes()
    }
}

/// Computes a raw 32-byte digest over `data` using the selected audited [`HashAlgorithm`].
#[must_use]
pub fn compute_digest_bytes(algo: HashAlgorithm, data: &[u8]) -> [u8; CONTENT_HASH_BYTES] {
    match algo {
        HashAlgorithm::Sha256 => {
            let mut hasher = Sha256::new();
            hasher.update(data);
            hasher.finalize().into()
        }
        HashAlgorithm::Blake3 => *blake3::hash(data).as_bytes(),
    }
}

/// Computes a raw BLAKE3 digest over `data`.
#[must_use]
pub fn compute_blake3_bytes(data: &[u8]) -> [u8; CONTENT_HASH_BYTES] {
    compute_digest_bytes(HashAlgorithm::Blake3, data)
}

/// Validates and wraps a 32-byte Ed25519 verifying public key using [`AuditedCryptoProvider`].
///
/// # Errors
/// Returns [`IntegrityError::InvalidKey`] if `bytes` is invalid or weak.
pub fn validate_verifying_key_bytes(
    bytes: [u8; PUBLIC_KEY_BYTES],
) -> Result<VerifyingPublicKey, IntegrityError> {
    VerifyingPublicKey::from_bytes_with_port(bytes, &AuditedCryptoProvider)
}

/// Parses and validates a 32-byte Ed25519 verifying public key slice using
/// [`AuditedCryptoProvider`].
///
/// # Errors
/// Returns [`IntegrityError::InvalidKey`] if length is not `32` or key validation fails.
pub fn validate_verifying_key_slice(bytes: &[u8]) -> Result<VerifyingPublicKey, IntegrityError> {
    VerifyingPublicKey::from_slice_with_port(bytes, &AuditedCryptoProvider)
}

/// Verifies a Container v3 (`0x0000_0A00`) `LMNK` binary container via [`AuditedCryptoProvider`].
///
/// # Errors
/// Returns [`IntegrityError`] on corruption, tampering, or unmet [`IntegrityPolicy`].
pub fn verify_container_integrity(
    bytes: &[u8],
    policy: &IntegrityPolicy,
) -> Result<IntegrityReport, IntegrityError> {
    verify_container_integrity_with_port(
        bytes,
        policy,
        &AuditedCryptoProvider,
        &AuditedCryptoProvider,
    )
}

/// Verifies `.lmnkp` archive integrity entries via [`AuditedCryptoProvider`].
///
/// # Errors
/// Returns [`IntegrityError`] on corruption, tampering, or unmet [`IntegrityPolicy`].
pub fn verify_archive_entries_integrity(
    entries: &[(&str, &[u8])],
    policy: &IntegrityPolicy,
) -> Result<IntegrityReport, IntegrityError> {
    verify_archive_entries_integrity_with_port(
        entries,
        policy,
        &AuditedCryptoProvider,
        &AuditedCryptoProvider,
    )
}

/// Encodes [`DormantSpaceState`] into `.lmnkl` v3 bytes sealed via [`AuditedCryptoProvider`].
///
/// # Errors
/// Returns [`StateIoError`] on reserved bits or framing errors.
pub fn encode_lmnkl(
    state: &DormantSpaceState,
    signing_key: Option<&SigningKeyPair>,
) -> Result<Vec<u8>, StateIoError> {
    let kp: Option<&dyn KeyProvider> = signing_key.map(|k| k as &dyn KeyProvider);
    encode_lmnkl_with_port(state, &AuditedCryptoProvider, kp)
}

/// Decodes and verifies a `.lmnkl` v3 buffer via [`AuditedCryptoProvider`].
///
/// # Errors
/// Returns [`StateIoError`] on integrity, schema, topology, downgrade, or binding failure.
pub fn decode_lmnkl_for_space(
    bytes: &[u8],
    expect: StateLoadExpectation,
    policy: &IntegrityPolicy,
) -> Result<DormantSpaceState, StateIoError> {
    decode_lmnkl_for_space_with_port(
        bytes,
        expect,
        policy,
        &AuditedCryptoProvider,
        &AuditedCryptoProvider,
    )
}

/// Pure in-memory `.lmnkp` packer sealed via [`AuditedCryptoProvider`].
///
/// # Errors
/// Returns [`LmnkPackageError`] on spec, contamination, resource digest, or size failure.
pub fn pack_lmnk_bytes_to_lmnkp(
    spec_src: &str,
    resources: &[(&str, &[u8])],
    detach_local: bool,
    hash_algo: HashAlgorithm,
    signing_key: Option<&SigningKeyPair>,
) -> Result<Vec<u8>, LmnkPackageError> {
    let kp: Option<&dyn KeyProvider> = signing_key.map(|k| k as &dyn KeyProvider);
    pack_lmnk_bytes_to_lmnkp_with_port(
        spec_src,
        resources,
        detach_local,
        hash_algo,
        &AuditedCryptoProvider,
        kp,
    )
}

/// Verifies an owned `.lmnkp` byte buffer via [`AuditedCryptoProvider`].
///
/// # Errors
/// Returns [`LmnkPackageError`] on framing, integrity, manifest, or resource failure.
pub fn verify_lmnkp(
    bytes: Vec<u8>,
    policy: &IntegrityPolicy,
) -> Result<VerifiedPackage, LmnkPackageError> {
    verify_lmnkp_with_port(
        bytes,
        policy,
        &AuditedCryptoProvider,
        &AuditedCryptoProvider,
    )
}

/// Verifies a `.lmnkp` byte slice via [`AuditedCryptoProvider`].
///
/// # Errors
/// Returns [`LmnkPackageError`] on framing, integrity, manifest, or resource failure.
pub fn verify_lmnkp_bytes(
    bytes: &[u8],
    policy: &IntegrityPolicy,
) -> Result<VerifiedPackage, LmnkPackageError> {
    verify_lmnkp_bytes_with_port(
        bytes,
        policy,
        &AuditedCryptoProvider,
        &AuditedCryptoProvider,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_runtime::{
        ARCHIVE_ENTRY_BLAKE3, ARCHIVE_ENTRY_SHA256, ARCHIVE_ENTRY_SIGNATURE, IntegrityTrustLevel,
        digest_to_hex, parse_hex_digest,
    };

    #[test]
    fn os_nonce_and_ed25519_verify_strict_reject_weak_keys_and_zero_seeds() {
        let nonce_src = OsNonceSource::new();
        let n1 = nonce_src.next_nonce_16().expect("n1");
        let n2 = nonce_src.next_nonce_16().expect("n2");
        assert_ne!(n1, [0u8; 16]);
        assert_ne!(n1, n2);

        let kp = SigningKeyPair::generate().expect("keygen");
        let wrong_kp =
            SigningKeyPair::from_seed([0x5Au8; SECRET_KEY_SEED_BYTES]).expect("non-zero seed");
        assert_eq!(
            SigningKeyPair::from_seed([0u8; SECRET_KEY_SEED_BYTES]).unwrap_err(),
            CryptoError::InvalidKey
        );
        let dbg_str = format!("{kp:?}");
        assert!(dbg_str.contains("[REDACTED]"));

        // Reject degenerate zero seed and weak/identity points.
        assert_eq!(
            SigningKeyPair::from_seed_slice(&[0u8; SECRET_KEY_SEED_BYTES]).unwrap_err(),
            IntegrityError::InvalidKey
        );
        assert_eq!(
            SigningKeyPair::from_seed_slice(&[1u8; 16]).unwrap_err(),
            IntegrityError::InvalidKey
        );
        let mut identity_pt = [0u8; PUBLIC_KEY_BYTES];
        identity_pt[0] = 1;
        assert_eq!(
            validate_verifying_key_bytes(identity_pt).unwrap_err(),
            IntegrityError::InvalidKey
        );
        assert_eq!(
            validate_verifying_key_bytes([0u8; PUBLIC_KEY_BYTES]).unwrap_err(),
            IntegrityError::InvalidKey
        );

        let d = compute_blake3_bytes(b"liminika-platform-crypto");
        assert_eq!(parse_hex_digest(&digest_to_hex(&d)).unwrap(), d);

        let provider = AuditedCryptoProvider::new();
        let sig = kp.sign_message(b"hello-world");
        assert!(
            provider
                .verify_strict(kp.verifying_key().as_bytes(), b"hello-world", &sig)
                .is_ok()
        );
        assert_eq!(
            provider
                .verify_strict(wrong_kp.verifying_key().as_bytes(), b"hello-world", &sig)
                .unwrap_err(),
            CryptoError::SignatureVerificationFailed
        );

        // Streaming chunk digest must match single-buffer reference for both BLAKE3 and SHA-256.
        let big_a: Vec<u8> = (0..(128 * 1024usize)).map(|i| (i & 0xFF) as u8).collect();
        let big_b: Vec<u8> = (0..(64 * 1024usize))
            .map(|i| ((i.wrapping_mul(17)) & 0xFF) as u8)
            .collect();
        let mut concat = Vec::with_capacity(big_a.len() + big_b.len());
        concat.extend_from_slice(&big_a);
        concat.extend_from_slice(&big_b);
        for algo in [HashAlgorithm::Blake3, HashAlgorithm::Sha256] {
            assert_eq!(
                provider.digest_chunks(algo, &[&big_a, &big_b]),
                compute_digest_bytes(algo, &concat)
            );
        }

        // Duplicate archive integrity entries fail closed.
        let fake_hash = [0xAAu8; CONTENT_HASH_BYTES];
        let fake_sig = [0xBBu8; SIGNATURE_BYTES];
        for dup_entries in [
            vec![
                ("manifest.json", b"{}" as &[u8]),
                (ARCHIVE_ENTRY_BLAKE3, &fake_hash[..]),
                (ARCHIVE_ENTRY_BLAKE3, &fake_hash[..]),
            ],
            vec![
                ("manifest.json", b"{}" as &[u8]),
                (ARCHIVE_ENTRY_SHA256, &fake_hash[..]),
                (ARCHIVE_ENTRY_SHA256, &fake_hash[..]),
            ],
            vec![
                ("manifest.json", b"{}" as &[u8]),
                (ARCHIVE_ENTRY_BLAKE3, &fake_hash[..]),
                (ARCHIVE_ENTRY_SIGNATURE, &fake_sig[..]),
                (ARCHIVE_ENTRY_SIGNATURE, &fake_sig[..]),
            ],
        ] {
            assert_eq!(
                verify_archive_entries_integrity(
                    &dup_entries,
                    &IntegrityPolicy::RequireContentHash
                )
                .unwrap_err(),
                IntegrityError::MalformedPayload
            );
        }

        // Signed .lmnkp roundtrip across both algorithms.
        let src = "space root { role = anchor }\n";
        for algo in [HashAlgorithm::Blake3, HashAlgorithm::Sha256] {
            let pkg = pack_lmnk_bytes_to_lmnkp(src, &[], false, algo, Some(&kp)).expect("pack");
            let verified =
                verify_lmnkp(pkg, &IntegrityPolicy::RequireSignature(kp.verifying_key()))
                    .expect("verify");
            assert_eq!(
                verified.integrity.trust_level,
                IntegrityTrustLevel::SignatureVerified
            );
            assert_eq!(verified.integrity.algorithm, algo);
        }
    }
}
