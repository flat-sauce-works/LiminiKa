// name: adapters/llm/tests/stub_crypto/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic zero-dependency `StateSealCipher` and `SignatureVerifier` test stub shared by
//! `liminika-llm` runtime integration tests.

use liminika_core::compute_crc32_ieee;
use liminika_runtime::{
    CryptoError, HashAlgorithm, SigScheme, SignatureVerifier, StateSealCipher, scrub_bytes,
};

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

impl StateSealCipher for TestStubCrypto {
    fn digest(&self, algo: HashAlgorithm, data: &[u8]) -> [u8; 32] {
        self.digest_chunks(algo, &[data])
    }

    fn digest_chunks(&self, algo: HashAlgorithm, chunks: &[&[u8]]) -> [u8; 32] {
        let mut acc = Vec::new();
        acc.extend_from_slice(&algo.section_kind().to_le_bytes());
        for c in chunks {
            acc.extend_from_slice(&(c.len() as u64).to_le_bytes());
            acc.extend_from_slice(c);
        }
        Self::crc_out(&mut acc)
    }

    fn seal_aead_in_place(
        &self,
        k: &[u8; 32],
        n: &[u8; 24],
        aad: &[u8],
        buf: &mut [u8],
    ) -> Result<[u8; 16], CryptoError> {
        Self::keystream(k, n, buf);
        Ok(Self::tag(k, n, aad, buf))
    }

    fn open_aead_in_place(
        &self,
        k: &[u8; 32],
        n: &[u8; 24],
        aad: &[u8],
        buf: &mut [u8],
        tag: &[u8; 16],
    ) -> Result<(), CryptoError> {
        if Self::tag(k, n, aad, buf) != *tag {
            scrub_bytes(buf);
            return Err(CryptoError::AeadAuthFailed);
        }
        Self::keystream(k, n, buf);
        Ok(())
    }
}

impl SignatureVerifier for TestStubCrypto {
    fn validate_public_key(&self, scheme: SigScheme, pk: &[u8]) -> Result<(), CryptoError> {
        if scheme != SigScheme::Ed25519 || pk.len() != 32 || pk.iter().all(|&b| b == 0) {
            return Err(CryptoError::InvalidKey);
        }
        Ok(())
    }

    fn verify_strict(&self, _: SigScheme, _: &[u8], _: &[u8], _: &[u8]) -> Result<(), CryptoError> {
        Err(CryptoError::SignatureVerificationFailed)
    }
}
