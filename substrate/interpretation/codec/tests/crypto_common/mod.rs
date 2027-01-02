// name: substrate/interpretation/codec/tests/crypto_common/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic authenticated test cryptography and zeroizing `SlotKek` constructor shared across
//! `substrate/interpretation/codec/tests/` integration suites (`0 unsafe`, `0 #[allow]`,
//! WASM-compatible).

use liminika_codec::{
    AeadCipherPort, AeadScheme, CoreCryptoError, DigestPort, HashScheme, SigScheme,
    SignatureVerifierPort, SlotKek, scrub_bytes,
};
use liminika_core::compute_crc32_ieee;

/// Deterministic CRC32-backed [`DigestPort`], [`AeadCipherPort`], and [`SignatureVerifierPort`]
/// enforcing zero-key/zero-nonce rejection, full error-path scrubbing, and live deterministic
/// signature verification.
#[derive(Clone, Copy)]
pub struct TestAuthCrypto;

impl TestAuthCrypto {
    fn mix_out<const N: usize>(acc: &mut Vec<u8>) -> [u8; N] {
        let mut out = [0u8; N];
        for i in 0..(N / 4) {
            acc.push(i as u8);
            out[i * 4..(i + 1) * 4].copy_from_slice(&compute_crc32_ieee(acc).to_le_bytes());
        }
        out
    }

    fn keyed_tag(key: &[u8; 32], nonce: &[u8; 24], aad: &[u8], ct: &[u8]) -> [u8; 16] {
        let mut acc = Vec::with_capacity(80 + aad.len() + ct.len());
        acc.extend_from_slice(b"LMNK-TEST-AUTH-TAG-V1\0");
        acc.extend_from_slice(key);
        acc.extend_from_slice(nonce);
        acc.extend_from_slice(&(aad.len() as u64).to_le_bytes());
        acc.extend_from_slice(aad);
        acc.extend_from_slice(&(ct.len() as u64).to_le_bytes());
        acc.extend_from_slice(ct);
        Self::mix_out(&mut acc)
    }

    fn apply_keystream(key: &[u8; 32], nonce: &[u8; 24], buf: &mut [u8]) {
        let mut seed = [0u8; 60];
        seed[0..32].copy_from_slice(key);
        seed[32..56].copy_from_slice(nonce);
        for (idx, chunk) in buf.chunks_mut(4).enumerate() {
            seed[56..60].copy_from_slice(&(idx as u32).to_le_bytes());
            let mask = compute_crc32_ieee(&seed).to_le_bytes();
            for (b, m) in chunk.iter_mut().zip(mask.iter()) {
                *b ^= *m;
            }
        }
    }

    fn validate_key_nonce(
        key: &[u8],
        nonce: &[u8],
        buf: &mut [u8],
    ) -> Result<([u8; 32], [u8; 24]), CoreCryptoError> {
        let Ok(k) = <[u8; 32]>::try_from(key) else {
            scrub_bytes(buf);
            return Err(CoreCryptoError::InvalidKey);
        };
        let Ok(n) = <[u8; 24]>::try_from(nonce) else {
            scrub_bytes(buf);
            return Err(CoreCryptoError::InvalidNonce);
        };
        if k.iter().all(|&b| b == 0) {
            scrub_bytes(buf);
            return Err(CoreCryptoError::InvalidKey);
        }
        if n == [0u8; 24] {
            scrub_bytes(buf);
            return Err(CoreCryptoError::InvalidNonce);
        }
        Ok((k, n))
    }
}

impl DigestPort for TestAuthCrypto {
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
        let d: [u8; 32] = Self::mix_out(&mut acc);
        out[..32].copy_from_slice(&d);
        Ok(need)
    }
}

impl AeadCipherPort for TestAuthCrypto {
    fn seal_in_place(
        &self,
        scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buf: &mut [u8],
        tag_out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        let (k_arr, n_arr) = Self::validate_key_nonce(key, nonce, buf)?;
        if tag_out.len() < scheme.tag_len() {
            scrub_bytes(buf);
            return Err(CoreCryptoError::BufferTooSmall);
        }
        Self::apply_keystream(&k_arr, &n_arr, buf);
        let tag = Self::keyed_tag(&k_arr, &n_arr, aad, buf);
        tag_out[..16].copy_from_slice(&tag);
        Ok(16)
    }

    fn open_in_place(
        &self,
        scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buf: &mut [u8],
        tag: &[u8],
    ) -> Result<(), CoreCryptoError> {
        let (k_arr, n_arr) = Self::validate_key_nonce(key, nonce, buf)?;
        if tag.len() != scheme.tag_len() {
            scrub_bytes(buf);
            return Err(CoreCryptoError::InvalidLength);
        }
        if Self::keyed_tag(&k_arr, &n_arr, aad, buf).as_slice() != tag {
            scrub_bytes(buf);
            return Err(CoreCryptoError::AuthenticationFailed);
        }
        Self::apply_keystream(&k_arr, &n_arr, buf);
        Ok(())
    }
}

impl SignatureVerifierPort for TestAuthCrypto {
    fn validate_public_key(&self, scheme: SigScheme, pk: &[u8]) -> Result<(), CoreCryptoError> {
        if pk.len() != scheme.public_key_len() || pk.iter().all(|&b| b == 0) {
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
        let mut digest = [0u8; 32];
        let _ = self.digest_chunks(HashScheme::Blake3, &[public_key, message], &mut digest)?;
        if signature[..32] != digest || signature[32..64] != digest {
            return Err(CoreCryptoError::SignatureVerificationFailed);
        }
        Ok(())
    }
}

/// Builds a deterministic non-zero [`SlotKek`] and verifies zeroization of its raw stack buffer.
pub fn make_kek(byte: u8) -> SlotKek {
    let mut raw = [byte; 32];
    let kek = SlotKek::from_bytes_zeroizing(&mut raw).expect("non-zero test kek");
    assert_eq!(raw, [0u8; 32]);
    kek
}
