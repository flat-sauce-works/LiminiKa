// name: adapters/llm/tests/stub_crypto/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic zero-dependency `DigestPort`, `AeadCipherPort`, and `SignatureVerifierPort` test
//! stub shared by `liminika-llm` runtime integration tests.

use liminika_core::{
    AeadCipherPort, AeadScheme, CoreCryptoError, DigestPort, HashScheme, SigScheme,
    SignatureVerifierPort, compute_crc32_ieee,
};
use liminika_runtime::scrub_bytes;

#[derive(Clone, Copy)]
pub struct TestStubCrypto;

impl TestStubCrypto {
    fn crc_out<const N: usize>(acc: &mut Vec<u8>) -> [u8; N] {
        let mut out = [0u8; N];
        for i in 0..(N / 4) {
            acc.push(i as u8);
            out[i * 4..(i + 1) * 4].copy_from_slice(&compute_crc32_ieee(acc).to_le_bytes());
        }
        out
    }

    fn tag(key: &[u8; 32], nonce: &[u8; 24], aad: &[u8], ct: &[u8]) -> [u8; 16] {
        let mut acc = Vec::with_capacity(64 + aad.len() + ct.len());
        acc.extend_from_slice(key);
        acc.extend_from_slice(nonce);
        acc.extend_from_slice(&(aad.len() as u64).to_le_bytes());
        acc.extend_from_slice(aad);
        acc.extend_from_slice(&(ct.len() as u64).to_le_bytes());
        acc.extend_from_slice(ct);
        Self::crc_out(&mut acc)
    }

    fn keystream(key: &[u8; 32], nonce: &[u8; 24], buf: &mut [u8]) {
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
}

impl DigestPort for TestStubCrypto {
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
        let d: [u8; 32] = Self::crc_out(&mut acc);
        out[..32].copy_from_slice(&d);
        Ok(need)
    }
}

impl AeadCipherPort for TestStubCrypto {
    fn seal_in_place(
        &self,
        scheme: AeadScheme,
        k: &[u8],
        n: &[u8],
        aad: &[u8],
        buf: &mut [u8],
        tag_out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        let Ok(k_arr) = <&[u8; 32]>::try_from(k) else {
            scrub_bytes(buf);
            return Err(CoreCryptoError::InvalidKey);
        };
        let Ok(n_arr) = <&[u8; 24]>::try_from(n) else {
            scrub_bytes(buf);
            return Err(CoreCryptoError::InvalidNonce);
        };
        if tag_out.len() < scheme.tag_len() {
            scrub_bytes(buf);
            return Err(CoreCryptoError::BufferTooSmall);
        }
        Self::keystream(k_arr, n_arr, buf);
        let tag = Self::tag(k_arr, n_arr, aad, buf);
        tag_out[..16].copy_from_slice(&tag);
        Ok(16)
    }

    fn open_in_place(
        &self,
        scheme: AeadScheme,
        k: &[u8],
        n: &[u8],
        aad: &[u8],
        buf: &mut [u8],
        tag: &[u8],
    ) -> Result<(), CoreCryptoError> {
        let Ok(k_arr) = <&[u8; 32]>::try_from(k) else {
            scrub_bytes(buf);
            return Err(CoreCryptoError::InvalidKey);
        };
        let Ok(n_arr) = <&[u8; 24]>::try_from(n) else {
            scrub_bytes(buf);
            return Err(CoreCryptoError::InvalidNonce);
        };
        if tag.len() != scheme.tag_len() {
            scrub_bytes(buf);
            return Err(CoreCryptoError::InvalidLength);
        }
        if Self::tag(k_arr, n_arr, aad, buf).as_slice() != tag {
            scrub_bytes(buf);
            return Err(CoreCryptoError::AuthenticationFailed);
        }
        Self::keystream(k_arr, n_arr, buf);
        Ok(())
    }
}

impl SignatureVerifierPort for TestStubCrypto {
    fn validate_public_key(&self, scheme: SigScheme, pk: &[u8]) -> Result<(), CoreCryptoError> {
        if scheme != SigScheme::Ed25519 || pk.len() != 32 || pk.iter().all(|&b| b == 0) {
            return Err(CoreCryptoError::InvalidKey);
        }
        Ok(())
    }

    fn verify_strict(
        &self,
        _: SigScheme,
        _: &[u8],
        _: &[u8],
        _: &[u8],
    ) -> Result<(), CoreCryptoError> {
        Err(CoreCryptoError::SignatureVerificationFailed)
    }
}
