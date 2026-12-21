// name: platform/crypto/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Frozen physical cryptographic capability layer (`liminika-platform-crypto`, `Rank 2`).
//!
//! Sole workspace confinement room for the 6 audited cryptographic crates (`blake3`,
//! `chacha20poly1305`, `ed25519-dalek`, `getrandom`, `subtle`, `zeroize`):
//! - `0` `std::fs`, `0` `std::net`, `0` `std::process`, `0` `std::env`.
//! - `0` `Rank 0` imports (`Law R2 = 0`).
//! - Implements [`liminika_codec::TempNonceSource`], [`liminika_codec::StateSealCipher`],
//!   [`liminika_codec::SignatureVerifier`], and [`liminika_codec::SigningKeyPort`].

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::fmt;

use chacha20poly1305::aead::{AeadInOut, KeyInit};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use liminika_codec::{
    CONTENT_HASH_BYTES, CryptoError, DormantSpaceState, HashAlgorithm, IntegrityError,
    IntegrityPolicy, IntegrityReport, LmnkPackageError, MAX_PUBLIC_KEY_BYTES, MAX_SIGNATURE_BYTES,
    PUBLIC_KEY_BYTES, SECRET_KEY_SEED_BYTES, SIGNATURE_BYTES, SigScheme, SignatureVerifier,
    SigningKeyPort, SlotKek, StateIoError, StateLoadExpectation, StateSealCipher, TempNonceSource,
    VerifiedPackage, VerifyingPublicKey, build_archive_sig_message, build_container_sig_message,
    decode_lmnkl_for_space_with_port, encode_lmnkl_with_port, pack_lmnk_bytes_to_lmnkp_with_port,
    verify_archive_entries_integrity_with_port, verify_container_integrity_with_port,
    verify_lmnkp_bytes_with_port, verify_lmnkp_with_port,
};
use subtle::ConstantTimeEq;
use zeroize::{Zeroize, Zeroizing};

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
        if bool::from(buf.ct_eq(&[0u8; 16])) {
            return Err(CryptoError::RngFailed);
        }
        Ok(buf)
    }

    fn next_nonce_24(&self) -> Result<[u8; 24], CryptoError> {
        let mut buf = [0u8; 24];
        getrandom::fill(&mut buf).map_err(|_| CryptoError::RngFailed)?;
        if bool::from(buf.ct_eq(&[0u8; 24])) {
            return Err(CryptoError::RngFailed);
        }
        Ok(buf)
    }

    fn next_random_32(&self) -> Result<[u8; 32], CryptoError> {
        let mut buf = [0u8; 32];
        getrandom::fill(&mut buf).map_err(|_| CryptoError::RngFailed)?;
        if bool::from(buf.ct_eq(&[0u8; 32])) {
            return Err(CryptoError::RngFailed);
        }
        Ok(buf)
    }
}

/// Generates a fresh 256-bit [`SlotKek`] from OS cryptographic randomness (`getrandom`), rejecting
/// degenerate all-zero outputs fail-closed.
///
/// # Errors
/// Returns [`CryptoError::RngFailed`] if OS entropy fails or returns all zeroes.
pub fn generate_slot_kek() -> Result<SlotKek, CryptoError> {
    let mut raw = Zeroizing::new([0u8; 32]);
    getrandom::fill(&mut *raw).map_err(|_| CryptoError::RngFailed)?;
    if bool::from(raw.ct_eq(&[0u8; 32])) {
        return Err(CryptoError::RngFailed);
    }
    SlotKek::from_bytes_zeroizing(&mut raw)
}

/// Audited physical cryptographic provider implementing [`StateSealCipher`] (BLAKE3 +
/// XChaCha20-Poly1305) and [`SignatureVerifier`] (Ed25519 `verify_strict`).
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
        match algo {
            HashAlgorithm::Blake3 => {
                let mut hasher = Box::new(blake3::Hasher::new());
                for chunk in chunks {
                    hasher.update(chunk);
                }
                *hasher.finalize().as_bytes()
            }
        }
    }

    fn seal_aead_in_place(
        &self,
        key: &[u8; 32],
        nonce: &[u8; 24],
        aad: &[u8],
        buffer: &mut [u8],
    ) -> Result<[u8; 16], CryptoError> {
        if bool::from(key.ct_eq(&[0u8; 32])) {
            buffer.zeroize();
            return Err(CryptoError::InvalidKey);
        }
        if bool::from(nonce.ct_eq(&[0u8; 24])) {
            buffer.zeroize();
            return Err(CryptoError::InvalidNonce);
        }
        let cipher = XChaCha20Poly1305::new(key.into());
        let xnonce = XNonce::from(*nonce);
        let tag = cipher
            .encrypt_inout_detached(&xnonce, aad, buffer.into())
            .map_err(|_| {
                buffer.zeroize();
                CryptoError::AeadAuthFailed
            })?;
        let mut out_tag = [0u8; 16];
        out_tag.copy_from_slice(tag.as_slice());
        Ok(out_tag)
    }

    fn open_aead_in_place(
        &self,
        key: &[u8; 32],
        nonce: &[u8; 24],
        aad: &[u8],
        buffer: &mut [u8],
        tag: &[u8; 16],
    ) -> Result<(), CryptoError> {
        if bool::from(key.ct_eq(&[0u8; 32])) {
            buffer.zeroize();
            return Err(CryptoError::InvalidKey);
        }
        if bool::from(nonce.ct_eq(&[0u8; 24])) {
            buffer.zeroize();
            return Err(CryptoError::InvalidNonce);
        }
        let cipher = XChaCha20Poly1305::new(key.into());
        let xnonce = XNonce::from(*nonce);
        let tag_arr = chacha20poly1305::Tag::from(*tag);
        if cipher
            .decrypt_inout_detached(&xnonce, aad, buffer.into(), &tag_arr)
            .is_err()
        {
            buffer.zeroize();
            return Err(CryptoError::AeadAuthFailed);
        }
        Ok(())
    }
}

impl SignatureVerifier for AuditedCryptoProvider {
    fn validate_public_key(&self, scheme: SigScheme, pubkey: &[u8]) -> Result<(), CryptoError> {
        if pubkey.len() > MAX_PUBLIC_KEY_BYTES {
            return Err(CryptoError::InvalidKey);
        }
        match scheme {
            SigScheme::Ed25519 => {
                let key_arr: &[u8; PUBLIC_KEY_BYTES] =
                    pubkey.try_into().map_err(|_| CryptoError::InvalidKey)?;
                let vk = VerifyingKey::from_bytes(key_arr).map_err(|_| CryptoError::InvalidKey)?;
                if vk.is_weak() {
                    return Err(CryptoError::InvalidKey);
                }
                Ok(())
            }
        }
    }

    fn verify_strict(
        &self,
        scheme: SigScheme,
        pubkey: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), CryptoError> {
        if pubkey.len() > MAX_PUBLIC_KEY_BYTES {
            return Err(CryptoError::InvalidKey);
        }
        if signature.len() > MAX_SIGNATURE_BYTES {
            return Err(CryptoError::MalformedPayload);
        }
        match scheme {
            SigScheme::Ed25519 => {
                let key_arr: &[u8; PUBLIC_KEY_BYTES] =
                    pubkey.try_into().map_err(|_| CryptoError::InvalidKey)?;
                let vk = VerifyingKey::from_bytes(key_arr).map_err(|_| CryptoError::InvalidKey)?;
                if vk.is_weak() {
                    return Err(CryptoError::InvalidKey);
                }
                let sig_arr: &[u8; SIGNATURE_BYTES] = signature
                    .try_into()
                    .map_err(|_| CryptoError::MalformedPayload)?;
                let sig = Signature::from_bytes(sig_arr);
                vk.verify_strict(message, &sig)
                    .map_err(|_| CryptoError::SignatureVerificationFailed)
            }
        }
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
        if bool::from(seed.ct_eq(&[0u8; SECRET_KEY_SEED_BYTES])) {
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

    /// Validates and constructs a [`SigningKeyPair`] deterministically from a 32-byte seed and
    /// unconditionally zeroes the caller-owned `seed` buffer in place on both `Ok` and `Err`
    /// paths (preventing stack residue).
    ///
    /// # Errors
    /// Returns [`CryptoError::InvalidKey`] if all 32 bytes are zero.
    pub fn from_seed_zeroizing(
        seed: &mut [u8; SECRET_KEY_SEED_BYTES],
    ) -> Result<Self, CryptoError> {
        let owned = Zeroizing::new(*seed);
        seed.zeroize();
        if bool::from(owned.ct_eq(&[0u8; SECRET_KEY_SEED_BYTES])) {
            return Err(CryptoError::InvalidKey);
        }
        Ok(Self::from_zeroizing_seed(owned))
    }

    /// Validates and constructs a [`SigningKeyPair`] from a raw seed byte slice, rejecting
    /// wrong lengths and degenerate all-zero seeds fail-closed.
    ///
    /// # Errors
    /// Returns [`IntegrityError::InvalidKey`] if length is not `32` or all bytes are zero.
    pub fn from_seed_slice(bytes: &[u8]) -> Result<Self, IntegrityError> {
        if bytes.len() != SECRET_KEY_SEED_BYTES
            || bool::from(bytes.ct_eq(&[0u8; SECRET_KEY_SEED_BYTES]))
        {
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

    /// Signs a 32-byte container digest bound to `algo.section_kind()` (`0xFF01`) and `Ed25519`.
    #[must_use]
    pub fn sign_container_digest(
        &self,
        algo: HashAlgorithm,
        content_hash: &[u8; CONTENT_HASH_BYTES],
    ) -> [u8; SIGNATURE_BYTES] {
        let msg = build_container_sig_message(algo, SigScheme::Ed25519, content_hash);
        let signing = SigningKey::from_bytes(&self.seed);
        signing.sign(msg.as_bytes()).to_bytes()
    }

    /// Signs a 32-byte `.lmnkp` archive digest bound to `algo.section_kind()` and `Ed25519`.
    #[must_use]
    pub fn sign_archive_digest(
        &self,
        algo: HashAlgorithm,
        content_hash: &[u8; CONTENT_HASH_BYTES],
    ) -> [u8; SIGNATURE_BYTES] {
        let msg = build_archive_sig_message(algo, SigScheme::Ed25519, content_hash);
        let signing = SigningKey::from_bytes(&self.seed);
        signing.sign(msg.as_bytes()).to_bytes()
    }
}

impl SigningKeyPort for SigningKeyPair {
    fn scheme(&self) -> SigScheme {
        self.public.scheme()
    }

    fn verifying_key_bytes(&self) -> &[u8] {
        self.public.as_slice()
    }

    fn sign_message(&self, message: &[u8]) -> Result<Vec<u8>, CryptoError> {
        let signing = SigningKey::from_bytes(&self.seed);
        let sig: Signature = signing.sign(message);
        Ok(sig.to_bytes().to_vec())
    }
}

/// Computes a raw 32-byte digest over `data` using the selected audited [`HashAlgorithm`].
#[must_use]
pub fn compute_digest_bytes(algo: HashAlgorithm, data: &[u8]) -> [u8; CONTENT_HASH_BYTES] {
    match algo {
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
    let kp: Option<&dyn SigningKeyPort> = signing_key.map(|k| k as &dyn SigningKeyPort);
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
    let kp: Option<&dyn SigningKeyPort> = signing_key.map(|k| k as &dyn SigningKeyPort);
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
    use liminika_codec::{
        ARCHIVE_ENTRY_HASH, ARCHIVE_ENTRY_SIGNATURE, HashScheme, IntegrityTrustLevel,
        digest_to_hex, encode_hash_envelope, encode_signature_envelope, parse_hex_digest,
    };

    #[test]
    fn os_nonce_and_ed25519_verify_strict_reject_weak_keys_and_zero_seeds() {
        let nonce_src = OsNonceSource::new();
        let n1 = nonce_src.next_nonce_16().expect("n1");
        let n2 = nonce_src.next_nonce_16().expect("n2");
        assert_ne!(n1, [0u8; 16]);
        assert_ne!(n1, n2);

        let kp = SigningKeyPair::generate().expect("keygen");
        let mut wrong_seed = [0x5Au8; SECRET_KEY_SEED_BYTES];
        let wrong_kp = SigningKeyPair::from_seed_zeroizing(&mut wrong_seed).expect("non-zero seed");
        assert_eq!(wrong_seed, [0u8; SECRET_KEY_SEED_BYTES]);
        let mut zero_seed = [0u8; SECRET_KEY_SEED_BYTES];
        assert_eq!(
            SigningKeyPair::from_seed_zeroizing(&mut zero_seed).unwrap_err(),
            CryptoError::InvalidKey
        );
        assert_eq!(zero_seed, [0u8; SECRET_KEY_SEED_BYTES]);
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
        let sig = kp.sign_message(b"hello-world").expect("sign");
        assert!(
            provider
                .verify_strict(
                    SigScheme::Ed25519,
                    kp.verifying_key().as_slice(),
                    b"hello-world",
                    &sig,
                )
                .is_ok()
        );
        assert_eq!(
            provider
                .verify_strict(
                    SigScheme::Ed25519,
                    wrong_kp.verifying_key().as_slice(),
                    b"hello-world",
                    &sig,
                )
                .unwrap_err(),
            CryptoError::SignatureVerificationFailed
        );
        // Truncated/oversized key and signature slices fail closed.
        assert_eq!(
            provider
                .validate_public_key(SigScheme::Ed25519, &[1u8; 16])
                .unwrap_err(),
            CryptoError::InvalidKey
        );
        assert_eq!(
            provider
                .verify_strict(
                    SigScheme::Ed25519,
                    kp.verifying_key().as_slice(),
                    b"hello-world",
                    &[0u8; 32],
                )
                .unwrap_err(),
            CryptoError::MalformedPayload
        );

        // Streaming chunk digest must match single-buffer reference for BLAKE3.
        let big_a: Vec<u8> = (0..(128 * 1024usize)).map(|i| (i & 0xFF) as u8).collect();
        let big_b: Vec<u8> = (0..(64 * 1024usize))
            .map(|i| ((i.wrapping_mul(17)) & 0xFF) as u8)
            .collect();
        let mut concat = Vec::with_capacity(big_a.len() + big_b.len());
        concat.extend_from_slice(&big_a);
        concat.extend_from_slice(&big_b);
        assert_eq!(
            provider.digest_chunks(HashAlgorithm::Blake3, &[&big_a, &big_b]),
            compute_digest_bytes(HashAlgorithm::Blake3, &concat)
        );

        // Duplicate archive integrity entries fail closed.
        let fake_hash = encode_hash_envelope(HashScheme::Blake3, &[0xAAu8; CONTENT_HASH_BYTES]);
        let fake_sig =
            encode_signature_envelope(SigScheme::Ed25519, &[0xBBu8; SIGNATURE_BYTES]).unwrap();
        for dup_entries in [
            vec![
                ("source.lmnk", b"lmnk 1.0\nspace r {}\n" as &[u8]),
                (ARCHIVE_ENTRY_HASH, &fake_hash[..]),
                (ARCHIVE_ENTRY_HASH, &fake_hash[..]),
            ],
            vec![
                ("source.lmnk", b"lmnk 1.0\nspace r {}\n" as &[u8]),
                (ARCHIVE_ENTRY_HASH, &fake_hash[..]),
                (ARCHIVE_ENTRY_SIGNATURE, fake_sig.as_slice()),
                (ARCHIVE_ENTRY_SIGNATURE, fake_sig.as_slice()),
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

        // Signed .lmnkp roundtrip with BLAKE3.
        let src = "lmnk 1.0\nspace root { role = anchor }\n";
        let pkg = pack_lmnk_bytes_to_lmnkp(src, &[], false, HashAlgorithm::Blake3, Some(&kp))
            .expect("pack");
        let verified = verify_lmnkp(pkg, &IntegrityPolicy::RequireSignature(kp.verifying_key()))
            .expect("verify");
        assert_eq!(
            verified.integrity.trust_level,
            IntegrityTrustLevel::SignatureVerified
        );
        assert_eq!(verified.integrity.algorithm, HashAlgorithm::Blake3);
    }

    fn decode_hex(hex: &str) -> Vec<u8> {
        let cleaned: Vec<u8> = hex
            .bytes()
            .filter(|b| !b.is_ascii_whitespace() && *b != b':')
            .collect();
        assert_eq!(cleaned.len() % 2, 0, "hex string must have even length");
        cleaned
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| {
                let hi = (pair[0] as char).to_digit(16).expect("hex hi") as u8;
                let lo = (pair[1] as char).to_digit(16).expect("hex lo") as u8;
                (hi << 4) | lo
            })
            .collect()
    }

    #[test]
    fn xchacha20poly1305_and_rfc8439_wycheproof_vectors_and_zero_scrub_on_failure() {
        use chacha20poly1305::{ChaCha20Poly1305, Nonce};

        let provider = AuditedCryptoProvider::new();

        // 1. Official draft-irtf-cfrg-xchacha-03 Section A.3.1 XChaCha20-Poly1305 vector.
        let key: [u8; 32] =
            decode_hex("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f")
                .try_into()
                .unwrap();
        let nonce: [u8; 24] = decode_hex("404142434445464748494a4b4c4d4e4f5051525354555657")
            .try_into()
            .unwrap();
        let aad = decode_hex("50515253c0c1c2c3c4c5c6c7");
        let plaintext = b"Ladies and Gentlemen of the class of '99: \
            If I could offer you only one tip for the future, sunscreen would be it.";
        let expected_ct = decode_hex(
            "bd6d179d3e83d43b9576579493c0e939572a1700252bfaccbed2902c21396cbb\
             731c7f1b0b4aa6440bf3a82f4eda7e39ae64c6708c54c216cb96b72e1213b452\
             2f8c9ba40db5d945b11b69b982c1bb9e3f3fac2bc369488f76b2383565d3fff9\
             21f9664c97637da9768812f615c68b13b52e",
        );
        let expected_tag: [u8; 16] = decode_hex("c0875924c1c7987947deafd8780acf49")
            .try_into()
            .unwrap();

        let mut buf = plaintext.to_vec();
        let tag = provider
            .seal_aead_in_place(&key, &nonce, &aad, &mut buf)
            .expect("seal draft-irtf-cfrg-xchacha-03 A.3.1");
        assert_eq!(buf, expected_ct);
        assert_eq!(tag, expected_tag);

        provider
            .open_aead_in_place(&key, &nonce, &aad, &mut buf, &tag)
            .expect("open draft-irtf-cfrg-xchacha-03 A.3.1");
        assert_eq!(buf.as_slice(), plaintext.as_slice());

        // 2. Official RFC 8439 Section 2.8.2 ChaCha20-Poly1305 cross-check vector.
        let rfc_nonce: [u8; 12] = decode_hex("070000004041424344454647").try_into().unwrap();
        let rfc_expected_ct = decode_hex(
            "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d6\
             3dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b36\
             92ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc\
             3ff4def08e4b7a9de576d26586cec64b6116",
        );
        let rfc_expected_tag: [u8; 16] = decode_hex("1ae10b594f09e26a7e902ecbd0600691")
            .try_into()
            .unwrap();
        let rfc_cipher = ChaCha20Poly1305::new((&key).into());
        let mut rfc_buf = plaintext.to_vec();
        let rfc_tag = rfc_cipher
            .encrypt_inout_detached(&Nonce::from(rfc_nonce), &aad, rfc_buf.as_mut_slice().into())
            .expect("rfc8439 seal");
        assert_eq!(rfc_buf, rfc_expected_ct);
        assert_eq!(rfc_tag.as_slice(), &rfc_expected_tag);

        // 3. Wycheproof-class 1-bit tamper matrix (tag, AAD, nonce, key, ciphertext) must fail
        //    closed AND zero-scrub the output buffer in place.
        for bit_byte in 0..16 {
            let mut bad_tag = expected_tag;
            bad_tag[bit_byte] ^= 1u8 << (bit_byte % 8);
            let mut attempt = expected_ct.clone();
            assert_eq!(
                provider.open_aead_in_place(&key, &nonce, &aad, &mut attempt, &bad_tag),
                Err(CryptoError::AeadAuthFailed)
            );
            assert!(
                attempt.iter().all(|&b| b == 0),
                "failed open must zero-scrub buffer"
            );
        }
        for bit_byte in 0..aad.len() {
            let mut bad_aad = aad.clone();
            bad_aad[bit_byte] ^= 0x80;
            let mut attempt = expected_ct.clone();
            assert_eq!(
                provider.open_aead_in_place(&key, &nonce, &bad_aad, &mut attempt, &expected_tag),
                Err(CryptoError::AeadAuthFailed)
            );
            assert!(attempt.iter().all(|&b| b == 0));
        }
        for bit_byte in 0..24 {
            let mut bad_nonce = nonce;
            bad_nonce[bit_byte] ^= 0x01;
            let mut attempt = expected_ct.clone();
            assert_eq!(
                provider.open_aead_in_place(&key, &bad_nonce, &aad, &mut attempt, &expected_tag),
                Err(CryptoError::AeadAuthFailed)
            );
            assert!(attempt.iter().all(|&b| b == 0));
        }
        for bit_byte in 0..32 {
            let mut bad_key = key;
            bad_key[bit_byte] ^= 0x04;
            let mut attempt = expected_ct.clone();
            assert_eq!(
                provider.open_aead_in_place(&bad_key, &nonce, &aad, &mut attempt, &expected_tag),
                Err(CryptoError::AeadAuthFailed)
            );
            assert!(attempt.iter().all(|&b| b == 0));
        }
        for pos in [0usize, 1, 15, 16, 63, 64, expected_ct.len() - 1] {
            let mut bad_ct = expected_ct.clone();
            bad_ct[pos] ^= 0x10;
            assert_eq!(
                provider.open_aead_in_place(&key, &nonce, &aad, &mut bad_ct, &expected_tag),
                Err(CryptoError::AeadAuthFailed)
            );
            assert!(bad_ct.iter().all(|&b| b == 0));
        }

        // 4. Boundary lengths (0, 1, 15, 16, 63, 64, 65, 4096 B) + empty/non-empty AAD.
        for len in [0usize, 1, 15, 16, 63, 64, 65, 4096] {
            for case_aad in [&[][..], b"LMNK-V1-SEAL-AAD\0"[..].as_ref()] {
                let orig: Vec<u8> = (0..len).map(|i| ((i * 37) ^ 0xA5) as u8).collect();
                let mut work = orig.clone();
                let t = provider
                    .seal_aead_in_place(&key, &nonce, case_aad, &mut work)
                    .expect("seal boundary len");
                provider
                    .open_aead_in_place(&key, &nonce, case_aad, &mut work, &t)
                    .expect("open boundary len");
                assert_eq!(work, orig);
            }
        }

        // 5. Degenerate all-zero key/nonce rejection + OS CSPRNG 24B/32B & generate_slot_kek.
        let mut scratch = vec![0xAAu8; 32];
        assert_eq!(
            provider.seal_aead_in_place(&[0u8; 32], &nonce, &aad, &mut scratch),
            Err(CryptoError::InvalidKey)
        );
        assert!(scratch.iter().all(|&b| b == 0));
        let mut scratch2 = vec![0xBBu8; 32];
        assert_eq!(
            provider.seal_aead_in_place(&key, &[0u8; 24], &aad, &mut scratch2),
            Err(CryptoError::InvalidNonce)
        );
        assert!(scratch2.iter().all(|&b| b == 0));
        let mut scratch3 = vec![0xCCu8; 32];
        assert_eq!(
            provider.open_aead_in_place(&[0u8; 32], &nonce, &aad, &mut scratch3, &expected_tag),
            Err(CryptoError::InvalidKey)
        );
        assert!(scratch3.iter().all(|&b| b == 0));
        let mut scratch4 = vec![0xDDu8; 32];
        assert_eq!(
            provider.open_aead_in_place(&key, &[0u8; 24], &aad, &mut scratch4, &expected_tag),
            Err(CryptoError::InvalidNonce)
        );
        assert!(scratch4.iter().all(|&b| b == 0));

        let nonce_src = OsNonceSource::new();
        let n24_1 = nonce_src.next_nonce_24().expect("n24_1");
        let n24_2 = nonce_src.next_nonce_24().expect("n24_2");
        assert_ne!(n24_1, [0u8; 24]);
        assert_ne!(n24_1, n24_2);
        let r32_1 = nonce_src.next_random_32().expect("r32_1");
        let r32_2 = nonce_src.next_random_32().expect("r32_2");
        assert_ne!(r32_1, [0u8; 32]);
        assert_ne!(r32_1, r32_2);
        let _kek = generate_slot_kek().expect("generate_slot_kek");
    }
}
