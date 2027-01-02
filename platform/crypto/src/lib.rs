// name: platform/crypto/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Frozen physical cryptographic capability layer (`liminika-platform-crypto`, `Rank 2`).
//!
//! Sole workspace confinement room for the 6 audited cryptographic crates (`blake3`,
//! `chacha20poly1305`, `ed25519-dalek`, `getrandom`, `subtle`, `zeroize`):
//! - `0` `std::fs`, `0` `std::net`, `0` `std::process`, `0` `std::env`.
//! - `0` `Rank 0` imports (`Law R2 = 0`).
//! - Implements the unified `Lv.2` cryptographic realization ports ([`DigestPort`],
//!   [`SignatureVerifierPort`], [`AeadCipherPort`]) plus `R1` [`TempNonceSource`] and
//!   [`SigningKeyPort`] with zero custom wire or archive formatting helpers.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::fmt;

use chacha20poly1305::aead::{AeadInOut, KeyInit};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use liminika_codec::{
    AeadCipherPort, AeadScheme, CONTENT_HASH_BYTES, CoreCryptoError, CryptoError, DigestPort,
    HashScheme, IntegrityError, MAX_PUBLIC_KEY_BYTES, MAX_SIGNATURE_BYTES, PUBLIC_KEY_BYTES,
    SECRET_KEY_SEED_BYTES, SIGNATURE_BYTES, SigScheme, SignatureVerifierPort, SigningKeyPort,
    SlotKek, TempNonceSource, VerifyingPublicKey, XCHACHA20_KEY_BYTES, XCHACHA20_NONCE_BYTES,
    XCHACHA20_TAG_BYTES,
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

/// Audited physical cryptographic provider implementing [`DigestPort`] (BLAKE3),
/// [`AeadCipherPort`] (XChaCha20-Poly1305), and [`SignatureVerifierPort`] (Ed25519
/// `verify_strict`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AuditedCryptoProvider;

impl AuditedCryptoProvider {
    /// Constructs an [`AuditedCryptoProvider`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl DigestPort for AuditedCryptoProvider {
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
        match scheme {
            HashScheme::Blake3 => {
                let mut hasher = Box::new(blake3::Hasher::new());
                for chunk in chunks {
                    hasher.update(chunk);
                }
                out[..need].copy_from_slice(hasher.finalize().as_bytes());
                Ok(need)
            }
            _ => Err(CoreCryptoError::UnsupportedScheme),
        }
    }
}

impl AeadCipherPort for AuditedCryptoProvider {
    fn seal_in_place(
        &self,
        scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buffer: &mut [u8],
        tag_out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        match scheme {
            AeadScheme::XChaCha20Poly1305 => {
                let Ok(key_arr) = <&[u8; XCHACHA20_KEY_BYTES]>::try_from(key) else {
                    buffer.zeroize();
                    return Err(CoreCryptoError::InvalidKey);
                };
                if bool::from(key_arr.ct_eq(&[0u8; XCHACHA20_KEY_BYTES])) {
                    buffer.zeroize();
                    return Err(CoreCryptoError::InvalidKey);
                }
                let Ok(nonce_arr) = <&[u8; XCHACHA20_NONCE_BYTES]>::try_from(nonce) else {
                    buffer.zeroize();
                    return Err(CoreCryptoError::InvalidNonce);
                };
                if bool::from(nonce_arr.ct_eq(&[0u8; XCHACHA20_NONCE_BYTES])) {
                    buffer.zeroize();
                    return Err(CoreCryptoError::InvalidNonce);
                }
                if tag_out.len() < XCHACHA20_TAG_BYTES {
                    buffer.zeroize();
                    return Err(CoreCryptoError::BufferTooSmall);
                }
                let cipher = XChaCha20Poly1305::new(key_arr.into());
                let xnonce = XNonce::from(*nonce_arr);
                let tag = cipher
                    .encrypt_inout_detached(&xnonce, aad, buffer.into())
                    .map_err(|_| {
                        buffer.zeroize();
                        CoreCryptoError::AuthenticationFailed
                    })?;
                tag_out[..XCHACHA20_TAG_BYTES].copy_from_slice(tag.as_slice());
                Ok(XCHACHA20_TAG_BYTES)
            }
            _ => {
                buffer.zeroize();
                Err(CoreCryptoError::UnsupportedScheme)
            }
        }
    }

    fn open_in_place(
        &self,
        scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buffer: &mut [u8],
        tag: &[u8],
    ) -> Result<(), CoreCryptoError> {
        match scheme {
            AeadScheme::XChaCha20Poly1305 => {
                let Ok(key_arr) = <&[u8; XCHACHA20_KEY_BYTES]>::try_from(key) else {
                    buffer.zeroize();
                    return Err(CoreCryptoError::InvalidKey);
                };
                if bool::from(key_arr.ct_eq(&[0u8; XCHACHA20_KEY_BYTES])) {
                    buffer.zeroize();
                    return Err(CoreCryptoError::InvalidKey);
                }
                let Ok(nonce_arr) = <&[u8; XCHACHA20_NONCE_BYTES]>::try_from(nonce) else {
                    buffer.zeroize();
                    return Err(CoreCryptoError::InvalidNonce);
                };
                if bool::from(nonce_arr.ct_eq(&[0u8; XCHACHA20_NONCE_BYTES])) {
                    buffer.zeroize();
                    return Err(CoreCryptoError::InvalidNonce);
                }
                let Ok(tag_arr_ref) = <&[u8; XCHACHA20_TAG_BYTES]>::try_from(tag) else {
                    buffer.zeroize();
                    return Err(CoreCryptoError::InvalidLength);
                };
                let cipher = XChaCha20Poly1305::new(key_arr.into());
                let xnonce = XNonce::from(*nonce_arr);
                let tag_arr = chacha20poly1305::Tag::from(*tag_arr_ref);
                if cipher
                    .decrypt_inout_detached(&xnonce, aad, buffer.into(), &tag_arr)
                    .is_err()
                {
                    buffer.zeroize();
                    return Err(CoreCryptoError::AuthenticationFailed);
                }
                Ok(())
            }
            _ => {
                buffer.zeroize();
                Err(CoreCryptoError::UnsupportedScheme)
            }
        }
    }
}

impl SignatureVerifierPort for AuditedCryptoProvider {
    fn validate_public_key(&self, scheme: SigScheme, pubkey: &[u8]) -> Result<(), CoreCryptoError> {
        if pubkey.len() > MAX_PUBLIC_KEY_BYTES {
            return Err(CoreCryptoError::InvalidKey);
        }
        match scheme {
            SigScheme::Ed25519 => {
                let key_arr: &[u8; PUBLIC_KEY_BYTES] =
                    pubkey.try_into().map_err(|_| CoreCryptoError::InvalidKey)?;
                let vk =
                    VerifyingKey::from_bytes(key_arr).map_err(|_| CoreCryptoError::InvalidKey)?;
                if vk.is_weak() {
                    return Err(CoreCryptoError::InvalidKey);
                }
                Ok(())
            }
            _ => Err(CoreCryptoError::UnsupportedScheme),
        }
    }

    fn verify_strict(
        &self,
        scheme: SigScheme,
        pubkey: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), CoreCryptoError> {
        if pubkey.len() > MAX_PUBLIC_KEY_BYTES {
            return Err(CoreCryptoError::InvalidKey);
        }
        if signature.len() > MAX_SIGNATURE_BYTES {
            return Err(CoreCryptoError::InvalidLength);
        }
        match scheme {
            SigScheme::Ed25519 => {
                let key_arr: &[u8; PUBLIC_KEY_BYTES] =
                    pubkey.try_into().map_err(|_| CoreCryptoError::InvalidKey)?;
                let vk =
                    VerifyingKey::from_bytes(key_arr).map_err(|_| CoreCryptoError::InvalidKey)?;
                if vk.is_weak() {
                    return Err(CoreCryptoError::InvalidKey);
                }
                let sig_arr: &[u8; SIGNATURE_BYTES] = signature
                    .try_into()
                    .map_err(|_| CoreCryptoError::InvalidLength)?;
                let sig = Signature::from_bytes(sig_arr);
                vk.verify_strict(message, &sig)
                    .map_err(|_| CoreCryptoError::SignatureVerificationFailed)
            }
            _ => Err(CoreCryptoError::UnsupportedScheme),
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
        Self::from_zeroizing_seed(seed).map_err(|_| IntegrityError::RngFailed)
    }

    fn from_zeroizing_seed(
        seed: Zeroizing<[u8; SECRET_KEY_SEED_BYTES]>,
    ) -> Result<Self, CryptoError> {
        let signing = SigningKey::from_bytes(&seed);
        let pub_bytes = signing.verifying_key().to_bytes();
        let public = VerifyingPublicKey::from_bytes_with_port(pub_bytes, &AuditedCryptoProvider)
            .map_err(|_| CryptoError::InvalidKey)?;
        Ok(Self { seed, public })
    }

    /// Validates and constructs a [`SigningKeyPair`] deterministically from a 32-byte seed and
    /// unconditionally zeroes the caller-owned `seed` buffer in place on both `Ok` and `Err`
    /// paths (preventing stack residue).
    ///
    /// # Errors
    /// Returns [`CryptoError::InvalidKey`] if all 32 bytes are zero or key derivation fails.
    pub fn from_seed_zeroizing(
        seed: &mut [u8; SECRET_KEY_SEED_BYTES],
    ) -> Result<Self, CryptoError> {
        let owned = Zeroizing::new(*seed);
        seed.zeroize();
        if bool::from(owned.ct_eq(&[0u8; SECRET_KEY_SEED_BYTES])) {
            return Err(CryptoError::InvalidKey);
        }
        Self::from_zeroizing_seed(owned)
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
        Self::from_zeroizing_seed(seed).map_err(IntegrityError::from)
    }

    /// Returns the paired [`VerifyingPublicKey`].
    #[inline(always)]
    #[must_use]
    pub fn verifying_key(&self) -> VerifyingPublicKey {
        self.public.clone()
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

/// Computes a raw 32-byte BLAKE3 digest over `data`.
#[must_use]
pub fn compute_blake3_bytes(data: &[u8]) -> [u8; CONTENT_HASH_BYTES] {
    *blake3::hash(data).as_bytes()
}

/// Parses and validates a 32-byte Ed25519 verifying public key slice using
/// [`AuditedCryptoProvider`].
///
/// # Errors
/// Returns [`IntegrityError::InvalidKey`] if length is not `32` or key validation fails.
pub fn validate_verifying_key_slice(bytes: &[u8]) -> Result<VerifyingPublicKey, IntegrityError> {
    VerifyingPublicKey::from_slice_with_port(bytes, &AuditedCryptoProvider)
}

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_codec::{
        ARCHIVE_ENTRY_HASH, ARCHIVE_ENTRY_SIGNATURE, IntegrityPolicy, IntegrityTrustLevel,
        SignatureStatus, digest_to_hex, encode_hash_frame, encode_signature_frame,
        parse_hex_digest, verify_lmnkp_with_port,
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
            validate_verifying_key_slice(&identity_pt).unwrap_err(),
            IntegrityError::InvalidKey
        );
        assert_eq!(
            validate_verifying_key_slice(&[0u8; PUBLIC_KEY_BYTES]).unwrap_err(),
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
            CoreCryptoError::SignatureVerificationFailed
        );
        assert_eq!(
            provider
                .verify_strict(
                    SigScheme::Ed25519,
                    wrong_kp.verifying_key().as_slice(),
                    b"hello-world",
                    &sig,
                )
                .map_err(CryptoError::from),
            Err(CryptoError::SignatureVerificationFailed)
        );
        // Truncated/oversized key and signature slices fail closed.
        assert_eq!(
            provider
                .validate_public_key(SigScheme::Ed25519, &[1u8; 16])
                .unwrap_err(),
            CoreCryptoError::InvalidKey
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
            CoreCryptoError::InvalidLength
        );

        // Streaming chunk digest must match single-buffer reference for BLAKE3.
        let big_a: Vec<u8> = (0..(128 * 1024usize)).map(|i| (i & 0xFF) as u8).collect();
        let big_b: Vec<u8> = (0..(64 * 1024usize))
            .map(|i| ((i.wrapping_mul(17)) & 0xFF) as u8)
            .collect();
        let mut concat = Vec::with_capacity(big_a.len() + big_b.len());
        concat.extend_from_slice(&big_a);
        concat.extend_from_slice(&big_b);
        let mut chunked_out = [0u8; 32];
        assert_eq!(
            provider.digest_chunks(HashScheme::Blake3, &[&big_a, &big_b], &mut chunked_out),
            Ok(32)
        );
        assert_eq!(chunked_out, compute_blake3_bytes(&concat));

        // Duplicate archive integrity entries fail closed.
        let fake_hash =
            encode_hash_frame(HashScheme::Blake3, &[0xAAu8; CONTENT_HASH_BYTES]).unwrap();
        let fake_sig =
            encode_signature_frame(SigScheme::Ed25519, &[0xBBu8; SIGNATURE_BYTES]).unwrap();
        for dup_entries in [
            vec![
                ("source.lmnk", b"lmnk 1.0\nspace r {}\n" as &[u8]),
                (ARCHIVE_ENTRY_HASH, fake_hash.as_slice()),
                (ARCHIVE_ENTRY_HASH, fake_hash.as_slice()),
            ],
            vec![
                ("source.lmnk", b"lmnk 1.0\nspace r {}\n" as &[u8]),
                (ARCHIVE_ENTRY_HASH, fake_hash.as_slice()),
                (ARCHIVE_ENTRY_SIGNATURE, fake_sig.as_slice()),
                (ARCHIVE_ENTRY_SIGNATURE, fake_sig.as_slice()),
            ],
        ] {
            assert_eq!(
                liminika_codec::verify_archive_entries_integrity_with_port(
                    &dup_entries,
                    &IntegrityPolicy::RequireContentHash,
                    &provider,
                    &provider,
                )
                .unwrap_err(),
                IntegrityError::MalformedPayload
            );
        }

        // Signed .lmnkp roundtrip with BLAKE3 via unified Lv.2 ports.
        let src = "lmnk 1.0\nspace root { role = anchor }\n";
        let pkg = liminika_codec::pack_lmnk_bytes_to_lmnkp_with_port(
            src,
            &[],
            false,
            HashScheme::Blake3,
            &provider,
            Some(&kp),
        )
        .expect("pack");
        let verified = verify_lmnkp_with_port(
            pkg,
            &IntegrityPolicy::RequireSignature(kp.verifying_key()),
            &provider,
            &provider,
        )
        .expect("verify");
        assert_eq!(
            verified.integrity.trust_level,
            IntegrityTrustLevel::SignatureVerified
        );
        assert_eq!(verified.integrity.scheme, HashScheme::Blake3);
        assert_eq!(
            verified.integrity.signature_status,
            SignatureStatus::Verified {
                scheme: SigScheme::Ed25519,
            }
        );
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
        let mut tag = [0u8; 16];
        assert_eq!(
            provider.seal_in_place(
                AeadScheme::XChaCha20Poly1305,
                &key,
                &nonce,
                &aad,
                &mut buf,
                &mut tag,
            ),
            Ok(16)
        );
        assert_eq!(buf, expected_ct);
        assert_eq!(tag, expected_tag);

        provider
            .open_in_place(
                AeadScheme::XChaCha20Poly1305,
                &key,
                &nonce,
                &aad,
                &mut buf,
                &tag,
            )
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
                provider.open_in_place(
                    AeadScheme::XChaCha20Poly1305,
                    &key,
                    &nonce,
                    &aad,
                    &mut attempt,
                    &bad_tag,
                ),
                Err(CoreCryptoError::AuthenticationFailed)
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
                provider.open_in_place(
                    AeadScheme::XChaCha20Poly1305,
                    &key,
                    &nonce,
                    &bad_aad,
                    &mut attempt,
                    &expected_tag,
                ),
                Err(CoreCryptoError::AuthenticationFailed)
            );
            assert!(attempt.iter().all(|&b| b == 0));
        }
        for bit_byte in 0..24 {
            let mut bad_nonce = nonce;
            bad_nonce[bit_byte] ^= 0x01;
            let mut attempt = expected_ct.clone();
            assert_eq!(
                provider.open_in_place(
                    AeadScheme::XChaCha20Poly1305,
                    &key,
                    &bad_nonce,
                    &aad,
                    &mut attempt,
                    &expected_tag,
                ),
                Err(CoreCryptoError::AuthenticationFailed)
            );
            assert!(attempt.iter().all(|&b| b == 0));
        }
        for bit_byte in 0..32 {
            let mut bad_key = key;
            bad_key[bit_byte] ^= 0x04;
            let mut attempt = expected_ct.clone();
            assert_eq!(
                provider.open_in_place(
                    AeadScheme::XChaCha20Poly1305,
                    &bad_key,
                    &nonce,
                    &aad,
                    &mut attempt,
                    &expected_tag,
                ),
                Err(CoreCryptoError::AuthenticationFailed)
            );
            assert!(attempt.iter().all(|&b| b == 0));
        }
        for pos in [0usize, 1, 15, 16, 63, 64, expected_ct.len() - 1] {
            let mut bad_ct = expected_ct.clone();
            bad_ct[pos] ^= 0x10;
            assert_eq!(
                provider.open_in_place(
                    AeadScheme::XChaCha20Poly1305,
                    &key,
                    &nonce,
                    &aad,
                    &mut bad_ct,
                    &expected_tag,
                ),
                Err(CoreCryptoError::AuthenticationFailed)
            );
            assert!(bad_ct.iter().all(|&b| b == 0));
        }

        // 4. Boundary lengths (0, 1, 15, 16, 63, 64, 65, 4096 B) + empty/non-empty AAD.
        for len in [0usize, 1, 15, 16, 63, 64, 65, 4096] {
            for case_aad in [&[][..], b"LMNK-V1-SEAL-AAD\0"[..].as_ref()] {
                let orig: Vec<u8> = (0..len).map(|i| ((i * 37) ^ 0xA5) as u8).collect();
                let mut work = orig.clone();
                let mut t = [0u8; 16];
                assert_eq!(
                    provider.seal_in_place(
                        AeadScheme::XChaCha20Poly1305,
                        &key,
                        &nonce,
                        case_aad,
                        &mut work,
                        &mut t,
                    ),
                    Ok(16)
                );
                provider
                    .open_in_place(
                        AeadScheme::XChaCha20Poly1305,
                        &key,
                        &nonce,
                        case_aad,
                        &mut work,
                        &t,
                    )
                    .expect("open boundary len");
                assert_eq!(work, orig);
            }
        }

        // 5. Degenerate all-zero key/nonce rejection + OS CSPRNG 24B/32B & generate_slot_kek.
        let mut scratch = vec![0xAAu8; 32];
        let mut dummy_tag = [0u8; 16];
        assert_eq!(
            provider.seal_in_place(
                AeadScheme::XChaCha20Poly1305,
                &[0u8; 32],
                &nonce,
                &aad,
                &mut scratch,
                &mut dummy_tag,
            ),
            Err(CoreCryptoError::InvalidKey)
        );
        assert!(scratch.iter().all(|&b| b == 0));
        let mut scratch2 = vec![0xBBu8; 32];
        assert_eq!(
            provider.seal_in_place(
                AeadScheme::XChaCha20Poly1305,
                &key,
                &[0u8; 24],
                &aad,
                &mut scratch2,
                &mut dummy_tag,
            ),
            Err(CoreCryptoError::InvalidNonce)
        );
        assert!(scratch2.iter().all(|&b| b == 0));
        let mut scratch3 = vec![0xCCu8; 32];
        assert_eq!(
            provider.open_in_place(
                AeadScheme::XChaCha20Poly1305,
                &[0u8; 32],
                &nonce,
                &aad,
                &mut scratch3,
                &expected_tag,
            ),
            Err(CoreCryptoError::InvalidKey)
        );
        assert!(scratch3.iter().all(|&b| b == 0));
        let mut scratch4 = vec![0xDDu8; 32];
        assert_eq!(
            provider.open_in_place(
                AeadScheme::XChaCha20Poly1305,
                &key,
                &[0u8; 24],
                &aad,
                &mut scratch4,
                &expected_tag,
            ),
            Err(CoreCryptoError::InvalidNonce)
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

    #[test]
    fn test_lmnkp_detach_local_preserves_public_base_crc32_and_seals_immutable_resources() {
        use liminika_codec::{
            IntegrityError, IntegrityPolicy, IntegrityTrustLevel, LMNKP_ENTRY_SOURCE,
            LmnkPackageError, compile_lmnk_source_to_audited_blueprint, default_runtime_bounds,
            default_runtime_residual, digest_to_hex, pack_lmnk_bytes_to_lmnkp_with_port,
            verify_lmnkp_with_port,
        };

        let anchor_payload = b"immutable-anchor-table-v1-blake3-bytes";
        let blake_payload = b"immutable-projection-table-v1-blake3-bytes";
        let anchor_hex = digest_to_hex(&compute_blake3_bytes(anchor_payload));
        let blake_hex = digest_to_hex(&compute_blake3_bytes(blake_payload));

        // Deliberately place the `local_only` sibling BEFORE the portable sibling so index
        // shifting would break `public_base_crc32` if public digests depended on mixed SpaceIds.
        let src = format!(
            "lmnk 1.0\n\
             resource anchor_tbl {{\n\
             \x20   path = \"assets/anchor_tbl.bin\"\n\
             \x20   blake3 = \"{anchor_hex}\"\n\
             }}\n\
             resource proj_tbl {{\n\
             \x20   path = \"assets/proj_blake.bin\"\n\
             \x20   blake3 = \"{blake_hex}\"\n\
             }}\n\
             space hub_root {{\n\
             \x20   role = anchor\n\
             \x20   state = \"state/hub_root.lmnkl\"\n\
             \x20   cadence = 1h\n\
             \x20   uses = anchor_tbl\n\
             }}\n\
             space private_before_portable {{\n\
             \x20   parents = hub_root:1\n\
             \x20   zone = confined\n\
             \x20   role = subspace | temporal\n\
             \x20   state = \"state/private.lmnkl\"\n\
             \x20   sig_hint = 0xDEADBEEF\n\
             }}\n\
             space portable_branch {{\n\
             \x20   parents = hub_root:2\n\
             \x20   role = subspace\n\
             \x20   sig_hint = 0x11223344\n\
             \x20   cadence = 10m\n\
             \x20   uses = proj_tbl\n\
             }}\n"
        );
        let resources: &[(&str, &[u8])] = &[
            ("assets/anchor_tbl.bin", anchor_payload),
            ("assets/proj_blake.bin", blake_payload),
        ];

        let (_doc_full, _bp_full, audited_full) = compile_lmnk_source_to_audited_blueprint(
            &src,
            LMNKP_ENTRY_SOURCE,
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("compile full audited blueprint");
        assert_eq!(audited_full.len(), 3);
        let full_public_crc = audited_full.public_base_crc32();
        let full_map_crc = audited_full.into_parts().full_map_crc32;

        let kp = SigningKeyPair::generate().expect("keygen");
        let wrong_kp = SigningKeyPair::generate().expect("wrong keygen");
        let provider = AuditedCryptoProvider::new();

        // 1. Packing with `detach_local = false` hard-rejects local contamination.
        assert_eq!(
            pack_lmnk_bytes_to_lmnkp_with_port(
                &src,
                resources,
                false,
                HashScheme::Blake3,
                &provider,
                Some(&kp),
            ),
            Err(LmnkPackageError::LocalContamination)
        );

        // 2. Packing with `detach_local = true` seals BLAKE3 + Ed25519 cleanly.
        let pkg_bytes = pack_lmnk_bytes_to_lmnkp_with_port(
            &src,
            resources,
            true,
            HashScheme::Blake3,
            &provider,
            Some(&kp),
        )
        .expect("pack detached .lmnkp");
        let policy = IntegrityPolicy::RequireSignature(kp.verifying_key());
        let verified = verify_lmnkp_with_port(pkg_bytes.clone(), &policy, &provider, &provider)
            .expect("verify .lmnkp");
        assert_eq!(verified.integrity.scheme, HashScheme::Blake3);
        assert_eq!(
            verified.integrity.trust_level,
            IntegrityTrustLevel::SignatureVerified
        );

        // Wrong Ed25519 verifying key fails closed.
        let wrong_policy = IntegrityPolicy::RequireSignature(wrong_kp.verifying_key());
        assert!(matches!(
            verify_lmnkp_with_port(pkg_bytes.clone(), &wrong_policy, &provider, &provider),
            Err(LmnkPackageError::Integrity(
                IntegrityError::SignatureVerificationFailed
            ))
        ));

        // Rebuilt portable blueprint preserves `public_base_crc32` bit-for-bit while diverging
        // from the local-inclusive `full_map_crc32`.
        let (_bp_portable, audited_portable) = verified
            .rebuild_audited_blueprint(default_runtime_bounds(), default_runtime_residual())
            .expect("rebuild portable blueprint");
        assert_eq!(audited_portable.len(), 2);
        assert_eq!(audited_portable.public_base_crc32(), full_public_crc);
        assert_ne!(audited_portable.into_parts().full_map_crc32, full_map_crc);

        assert_eq!(
            verified.extract_resource("anchor_tbl").expect("anchor_tbl"),
            anchor_payload
        );
        assert_eq!(
            verified.extract_resource("proj_tbl").expect("proj_tbl"),
            blake_payload
        );

        // 1-bit tamper in the middle of the archive fails closed.
        let mut tampered = pkg_bytes.clone();
        let mid = tampered.len() / 2;
        tampered[mid] ^= 0x01;
        assert!(matches!(
            verify_lmnkp_with_port(tampered, &policy, &provider, &provider),
            Err(LmnkPackageError::ChecksumMismatch { .. }
                | LmnkPackageError::Integrity(_)
                | LmnkPackageError::MalformedArchive)
        ));

        // Trailing polyglot bytes after EOCD fail closed.
        let mut polyglot = pkg_bytes;
        polyglot.extend_from_slice(b"POLYGLOT");
        assert_eq!(
            verify_lmnkp_with_port(polyglot, &policy, &provider, &provider).unwrap_err(),
            LmnkPackageError::MalformedArchive
        );

        // 3. Mismatched immutable resource digest fails closed during pack.
        let bad_resources: &[(&str, &[u8])] = &[
            ("assets/anchor_tbl.bin", b"corrupted-asset-bytes"),
            ("assets/proj_blake.bin", blake_payload),
        ];
        assert_eq!(
            pack_lmnk_bytes_to_lmnkp_with_port(
                &src,
                bad_resources,
                true,
                HashScheme::Blake3,
                &provider,
                Some(&kp),
            ),
            Err(LmnkPackageError::ResourceDigestMismatch)
        );
    }

    #[test]
    fn lmnkp_3os_deterministic_reference_blake3_and_privacy_invariants() {
        use liminika_codec::{LmnkPackageOwned, digest_to_hex, pack_lmnk_bytes_to_lmnkp_with_port};

        let spec = concat!(
            "lmnk 1.0\n",
            "space root {\n",
            "    role = anchor\n",
            "}\n",
            "space leaf {\n",
            "    parents = root\n",
            "    role = temporal\n",
            "}\n",
        );

        let provider = AuditedCryptoProvider::new();
        let pkg_blake3 = pack_lmnk_bytes_to_lmnkp_with_port(
            spec,
            &[],
            false,
            HashScheme::Blake3,
            &provider,
            None,
        )
        .expect("deterministic blake3 pack");

        assert_eq!(
            pkg_blake3,
            pack_lmnk_bytes_to_lmnkp_with_port(
                spec,
                &[],
                false,
                HashScheme::Blake3,
                &provider,
                None,
            )
            .expect("second blake3 pack")
        );

        let owned_b3 = LmnkPackageOwned::from_bytes(pkg_blake3.clone()).expect("parse b3");
        let names_b3: Vec<&str> = owned_b3.entries().iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names_b3, vec!["integrity.lmnkhash", "source.lmnk"]);
        assert_eq!(&pkg_blake3[10..12], &0x0000u16.to_le_bytes());
        assert_eq!(&pkg_blake3[12..14], &0x0021u16.to_le_bytes());
        let eocd = pkg_blake3.len() - 22;
        assert_eq!(&pkg_blake3[eocd..eocd + 4], &0x0605_4B50u32.to_le_bytes());
        assert_eq!(&pkg_blake3[eocd + 20..eocd + 22], &0u16.to_le_bytes());

        let mut b3_out = [0u8; 32];
        provider
            .digest_chunks(HashScheme::Blake3, &[&pkg_blake3], &mut b3_out)
            .expect("digest pkg");
        let b3_hex = digest_to_hex(&b3_out);
        assert_eq!(
            (pkg_blake3.len(), b3_hex.as_str()),
            (
                371,
                "a1884d31e93274e45a81e0514996163f81c9e750993ddf69ccef6f7f5478e8f5",
            ),
            "3-OS deterministic reference blake3 .lmnkp length & BLAKE3 diverged"
        );
    }
}
