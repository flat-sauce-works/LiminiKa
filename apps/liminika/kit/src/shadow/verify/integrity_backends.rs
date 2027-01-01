// name: apps/liminika/kit/src/shadow/verify/integrity_backends.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cryptographic port backends for [`crate::shadow::verify::IntegrityVerifyTarget`]
//! (WASM-compatible deterministic integer backend under `--no-default-features` plus real
//! `AuditedCryptoProvider` backend under `feature = "native"`).

use liminika_runtime::{
    AeadCipherPort, AeadScheme, BLAKE3_DIGEST_BYTES, CoreCryptoError, CounterNonceSource,
    CryptoError, DigestPort, ED25519_PUBLIC_KEY_BYTES, ED25519_SIGNATURE_BYTES, HashScheme,
    MAX_PUBLIC_KEY_BYTES, MAX_SIGNATURE_BYTES, SigScheme, SignatureVerifierPort, SigningKeyPort,
    TempNonceSource, XCHACHA20_KEY_BYTES, XCHACHA20_NONCE_BYTES, XCHACHA20_TAG_BYTES, scrub_bytes,
};
use liminika_shadow::SplitMix64;

/// Combined port bundle implemented by any cryptographic backend tested by
/// [`crate::shadow::verify::IntegrityVerifyTarget`].
pub trait IntegrityTargetBackend:
    DigestPort + AeadCipherPort + SignatureVerifierPort + Send + Sync
{
    /// Returns a deterministic signing key port seeded from `seed`.
    ///
    /// # Errors
    /// Returns [`CryptoError::InvalidKey`] if seed derivation fails.
    fn signing_key_for_seed(&self, seed: u64) -> Result<Box<dyn SigningKeyPort>, CryptoError>;

    /// Returns a fresh deterministic nonce source seeded from `seed`.
    fn nonce_source_for_seed(&self, seed: u64) -> Box<dyn TempNonceSource>;
}

/// Pure WASM-compatible deterministic cryptographic port backend (`0` external deps, `0` float).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WasmDeterministicCryptoBackend;

impl WasmDeterministicCryptoBackend {
    /// Constructs a [`WasmDeterministicCryptoBackend`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

/// The 8 canonical Ed25519 small-order torsion point encodings rejected by `VerifyingKey::is_weak`
/// (plus the `[0x01, 0..0, 0x80]` / `[0xec, 0xff..0xff]` sign-bit variants of order-1/order-2).
const ED25519_SMALL_ORDER_POINTS: [[u8; ED25519_PUBLIC_KEY_BYTES]; 8] = [
    [
        0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0,
    ],
    [
        0xc7, 0x17, 0x6a, 0x70, 0x3d, 0x4d, 0xd8, 0x4f, 0xba, 0x3c, 0x0b, 0x76, 0x0d, 0x10, 0x67,
        0x0f, 0x2a, 0x20, 0x53, 0xfa, 0x2c, 0x39, 0xcc, 0xc6, 0x4e, 0xc7, 0xfd, 0x77, 0x92, 0xac,
        0x03, 0x7a,
    ],
    [0; ED25519_PUBLIC_KEY_BYTES],
    [
        0x26, 0xe8, 0x95, 0x8f, 0xc2, 0xb2, 0x27, 0xb0, 0x45, 0xc3, 0xf4, 0x89, 0xf2, 0xef, 0x98,
        0xf0, 0xd5, 0xdf, 0xac, 0x05, 0xd3, 0xc6, 0x33, 0x39, 0xb1, 0x38, 0x02, 0x88, 0x6d, 0x53,
        0xfc, 0x05,
    ],
    [
        0xec, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0x7f,
    ],
    [
        0x26, 0xe8, 0x95, 0x8f, 0xc2, 0xb2, 0x27, 0xb0, 0x45, 0xc3, 0xf4, 0x89, 0xf2, 0xef, 0x98,
        0xf0, 0xd5, 0xdf, 0xac, 0x05, 0xd3, 0xc6, 0x33, 0x39, 0xb1, 0x38, 0x02, 0x88, 0x6d, 0x53,
        0xfc, 0x85,
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0x80,
    ],
    [
        0xc7, 0x17, 0x6a, 0x70, 0x3d, 0x4d, 0xd8, 0x4f, 0xba, 0x3c, 0x0b, 0x76, 0x0d, 0x10, 0x67,
        0x0f, 0x2a, 0x20, 0x53, 0xfa, 0x2c, 0x39, 0xcc, 0xc6, 0x4e, 0xc7, 0xfd, 0x77, 0x92, 0xac,
        0x03, 0xfa,
    ],
];

fn is_weak_ed25519_pk(pk: &[u8; ED25519_PUBLIC_KEY_BYTES]) -> bool {
    ED25519_SMALL_ORDER_POINTS.iter().any(|weak| weak == pk)
}

struct WasmDeterministicSigner {
    pub_key: [u8; ED25519_PUBLIC_KEY_BYTES],
}

impl WasmDeterministicSigner {
    fn from_seed(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed ^ 0x4C4D_4E4B_5349_474E);
        let mut pub_key = [0u8; ED25519_PUBLIC_KEY_BYTES];
        for chunk in pub_key.as_chunks_mut::<8>().0 {
            *chunk = rng.next_u64().to_le_bytes();
        }
        pub_key[0] |= 0x01;
        if is_weak_ed25519_pk(&pub_key) {
            pub_key[1] ^= 0x5A;
        }
        Self { pub_key }
    }
}

fn wasm_keyed_hash32(domain: &[u8], chunks: &[&[u8]]) -> [u8; BLAKE3_DIGEST_BYTES] {
    let mut s = [
        0x243F_6A88_85A3_08D3u64,
        0x1319_8A2E_0370_7344u64,
        0xA409_3822_299F_31D0u64,
        0x082E_FA98_EC4E_6C89u64,
    ];
    let mut absorb = |byte: u8, idx: u64| {
        let lane = (idx & 3) as usize;
        let mix = (u64::from(byte) ^ (idx.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
            .wrapping_mul(0xBF58_476D_1CE4_E5B9);
        s[lane] = s[lane].rotate_left(13) ^ mix;
        s[(lane + 1) & 3] = s[(lane + 1) & 3].wrapping_add(s[lane]).rotate_left(7);
    };
    let mut idx = 0u64;
    for &b in domain {
        absorb(b, idx);
        idx = idx.wrapping_add(1);
    }
    absorb(0xFF, idx);
    idx = idx.wrapping_add(1);
    for chunk in chunks {
        for &b in *chunk {
            absorb(b, idx);
            idx = idx.wrapping_add(1);
        }
    }
    for &b in &idx.to_le_bytes() {
        absorb(b, idx);
        idx = idx.wrapping_add(1);
    }
    for _ in 0..8 {
        for i in 0..4 {
            let next = s[(i + 1) & 3];
            s[i] = (s[i] ^ next.rotate_left(17)).wrapping_mul(0x94D0_49BB_1331_11EB);
        }
    }
    let mut out = [0u8; BLAKE3_DIGEST_BYTES];
    for (i, lane) in s.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&lane.to_le_bytes());
    }
    out
}

fn wasm_signature_bytes(pub_key: &[u8], message: &[u8]) -> [u8; ED25519_SIGNATURE_BYTES] {
    let lo = wasm_keyed_hash32(b"WASM-SIG-LO", &[pub_key, message]);
    let hi = wasm_keyed_hash32(b"WASM-SIG-HI", &[pub_key, message]);
    let mut sig = [0u8; ED25519_SIGNATURE_BYTES];
    sig[..32].copy_from_slice(&lo);
    sig[32..].copy_from_slice(&hi);
    sig
}

fn xor_keystream(key: &[u8], nonce: &[u8], buffer: &mut [u8]) {
    for (block_idx, chunk) in buffer.chunks_mut(32).enumerate() {
        let ctr = (block_idx as u64).to_le_bytes();
        let ks = wasm_keyed_hash32(b"WASM-STREAM", &[key, nonce, &ctr]);
        for (b, k) in chunk.iter_mut().zip(ks.iter()) {
            *b ^= *k;
        }
    }
}

fn check_aead_kn(scheme: AeadScheme, key: &[u8], nonce: &[u8]) -> Result<(), CoreCryptoError> {
    if scheme != AeadScheme::XChaCha20Poly1305 {
        return Err(CoreCryptoError::UnsupportedScheme);
    }
    if key.len() != XCHACHA20_KEY_BYTES || key.iter().all(|&b| b == 0) {
        return Err(CoreCryptoError::InvalidKey);
    }
    if nonce.len() != XCHACHA20_NONCE_BYTES || nonce.iter().all(|&b| b == 0) {
        return Err(CoreCryptoError::InvalidNonce);
    }
    Ok(())
}

impl DigestPort for WasmDeterministicCryptoBackend {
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
                out[..BLAKE3_DIGEST_BYTES]
                    .copy_from_slice(&wasm_keyed_hash32(b"WASM-BLAKE3", chunks));
                Ok(BLAKE3_DIGEST_BYTES)
            }
            _ => Err(CoreCryptoError::UnsupportedScheme),
        }
    }
}

impl SignatureVerifierPort for WasmDeterministicCryptoBackend {
    fn validate_public_key(&self, scheme: SigScheme, pk: &[u8]) -> Result<(), CoreCryptoError> {
        if pk.len() > MAX_PUBLIC_KEY_BYTES {
            return Err(CoreCryptoError::InvalidKey);
        }
        match scheme {
            SigScheme::Ed25519 => {
                let key_arr: &[u8; ED25519_PUBLIC_KEY_BYTES] =
                    pk.try_into().map_err(|_| CoreCryptoError::InvalidKey)?;
                if is_weak_ed25519_pk(key_arr) {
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
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), CoreCryptoError> {
        if public_key.len() > MAX_PUBLIC_KEY_BYTES {
            return Err(CoreCryptoError::InvalidKey);
        }
        if signature.len() > MAX_SIGNATURE_BYTES {
            return Err(CoreCryptoError::InvalidLength);
        }
        self.validate_public_key(scheme, public_key)?;
        if signature.len() != ED25519_SIGNATURE_BYTES {
            return Err(CoreCryptoError::InvalidLength);
        }
        let expected = wasm_signature_bytes(public_key, message);
        let diff = expected
            .iter()
            .zip(signature.iter())
            .fold(0u8, |acc, (&a, &b)| acc | (a ^ b));
        if diff == 0 {
            Ok(())
        } else {
            Err(CoreCryptoError::SignatureVerificationFailed)
        }
    }
}

impl AeadCipherPort for WasmDeterministicCryptoBackend {
    fn seal_in_place(
        &self,
        scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buffer: &mut [u8],
        tag_out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        if let Err(err) = check_aead_kn(scheme, key, nonce) {
            scrub_bytes(buffer);
            return Err(err);
        }
        if tag_out.len() < XCHACHA20_TAG_BYTES {
            scrub_bytes(buffer);
            return Err(CoreCryptoError::BufferTooSmall);
        }
        xor_keystream(key, nonce, buffer);
        let aad_len = (aad.len() as u64).to_le_bytes();
        let buf_len = (buffer.len() as u64).to_le_bytes();
        let mac = wasm_keyed_hash32(b"WASM-TAG", &[key, nonce, &aad_len, aad, &buf_len, buffer]);
        tag_out[..XCHACHA20_TAG_BYTES].copy_from_slice(&mac[..XCHACHA20_TAG_BYTES]);
        Ok(XCHACHA20_TAG_BYTES)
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
        if let Err(err) = check_aead_kn(scheme, key, nonce) {
            scrub_bytes(buffer);
            return Err(err);
        }
        if tag.len() != XCHACHA20_TAG_BYTES {
            scrub_bytes(buffer);
            return Err(CoreCryptoError::InvalidLength);
        }
        let aad_len = (aad.len() as u64).to_le_bytes();
        let buf_len = (buffer.len() as u64).to_le_bytes();
        let mac = wasm_keyed_hash32(b"WASM-TAG", &[key, nonce, &aad_len, aad, &buf_len, buffer]);
        let diff = mac[..XCHACHA20_TAG_BYTES]
            .iter()
            .zip(tag.iter())
            .fold(0u8, |acc, (&a, &b)| acc | (a ^ b));
        if diff != 0 {
            scrub_bytes(buffer);
            return Err(CoreCryptoError::AuthenticationFailed);
        }
        xor_keystream(key, nonce, buffer);
        Ok(())
    }
}

impl SigningKeyPort for WasmDeterministicSigner {
    fn scheme(&self) -> SigScheme {
        SigScheme::Ed25519
    }

    fn verifying_key_bytes(&self) -> &[u8] {
        &self.pub_key
    }

    fn sign_message(&self, message: &[u8]) -> Result<Vec<u8>, CryptoError> {
        Ok(wasm_signature_bytes(&self.pub_key, message).to_vec())
    }
}

impl IntegrityTargetBackend for WasmDeterministicCryptoBackend {
    fn signing_key_for_seed(&self, seed: u64) -> Result<Box<dyn SigningKeyPort>, CryptoError> {
        Ok(Box::new(WasmDeterministicSigner::from_seed(seed)))
    }

    fn nonce_source_for_seed(&self, seed: u64) -> Box<dyn TempNonceSource> {
        Box::new(CounterNonceSource::new(seed.wrapping_add(1)))
    }
}

/// Real `platform/crypto` (`AuditedCryptoProvider`) backend using genuine BLAKE3, Ed25519
/// `verify_strict`, and XChaCha20-Poly1305 (`feature = "native"`).
#[cfg(feature = "native")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NativeAuditedCryptoBackend;

#[cfg(feature = "native")]
impl NativeAuditedCryptoBackend {
    /// Constructs a [`NativeAuditedCryptoBackend`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

#[cfg(feature = "native")]
impl DigestPort for NativeAuditedCryptoBackend {
    fn digest_chunks(
        &self,
        scheme: HashScheme,
        chunks: &[&[u8]],
        out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        liminika_platform_crypto::AuditedCryptoProvider::new().digest_chunks(scheme, chunks, out)
    }
}

#[cfg(feature = "native")]
impl SignatureVerifierPort for NativeAuditedCryptoBackend {
    fn validate_public_key(&self, scheme: SigScheme, pk: &[u8]) -> Result<(), CoreCryptoError> {
        liminika_platform_crypto::AuditedCryptoProvider::new().validate_public_key(scheme, pk)
    }

    fn verify_strict(
        &self,
        scheme: SigScheme,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), CoreCryptoError> {
        liminika_platform_crypto::AuditedCryptoProvider::new()
            .verify_strict(scheme, public_key, message, signature)
    }
}

#[cfg(feature = "native")]
impl AeadCipherPort for NativeAuditedCryptoBackend {
    fn seal_in_place(
        &self,
        scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buffer: &mut [u8],
        tag_out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        liminika_platform_crypto::AuditedCryptoProvider::new()
            .seal_in_place(scheme, key, nonce, aad, buffer, tag_out)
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
        liminika_platform_crypto::AuditedCryptoProvider::new()
            .open_in_place(scheme, key, nonce, aad, buffer, tag)
    }
}

#[cfg(feature = "native")]
impl IntegrityTargetBackend for NativeAuditedCryptoBackend {
    fn signing_key_for_seed(&self, seed: u64) -> Result<Box<dyn SigningKeyPort>, CryptoError> {
        let mut rng = SplitMix64::new(seed ^ 0x4E41_5449_5645_4B45);
        let mut raw = [0u8; 32];
        for chunk in raw.as_chunks_mut::<8>().0 {
            *chunk = rng.next_u64().to_le_bytes();
        }
        raw[0] |= 0x01;
        let kp = liminika_platform_crypto::SigningKeyPair::from_seed_zeroizing(&mut raw)
            .map_err(|_| CryptoError::InvalidKey)?;
        Ok(Box::new(kp))
    }

    fn nonce_source_for_seed(&self, seed: u64) -> Box<dyn TempNonceSource> {
        Box::new(CounterNonceSource::new(seed.wrapping_add(1)))
    }
}
