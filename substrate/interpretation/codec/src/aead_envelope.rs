// name: substrate/interpretation/codec/src/aead_envelope.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Internal shared two-tier DEK-wrap + 4 KiB zero-padded bucket AEAD core (`0 unsafe`,
//! `0 float`, `0 std::fs`, `0` external deps, WASM-compatible).
//!
//! Shared exclusively by orthogonal sealed formats [`crate::replay_codec`] (`LMR2`) and
//! [`crate::memory_seal`] (`LMM2`). Callers supply format-specific headers, four-byte tags, and
//! disjoint domain-separated AADs so ciphertexts remain non-transplantable across formats,
//! domains, and spaces even under an identical [`SlotKek`].

use crate::framing::{AeadCipherPort, AeadScheme};
use crate::ports::{CryptoError, SlotKek, TempNonceSource, ct_is_zero_32};
use crate::state_store::{ScrubBytesGuard, ScrubVecGuard, scrub_bytes};

/// Detached Poly1305 authentication tag byte length (`16 B`).
pub(crate) const AEAD_TAG_BYTES: usize = 16;

/// Move-only, zero-scrubbing ephemeral 256-bit Data Encryption Key (DEK).
pub(crate) struct EnvelopeDek {
    bytes: [u8; 32],
}

impl EnvelopeDek {
    pub(crate) fn generate(
        nonce_source: &dyn TempNonceSource,
    ) -> Result<Self, EnvelopeCryptoReject> {
        let mut raw = nonce_source
            .next_random_32()
            .map_err(EnvelopeCryptoReject::Crypto)?;
        if ct_is_zero_32(&raw) {
            scrub_bytes(&mut raw);
            return Err(EnvelopeCryptoReject::Crypto(CryptoError::RngFailed));
        }
        let dek = Self { bytes: raw };
        scrub_bytes(&mut raw);
        Ok(dek)
    }

    pub(crate) fn from_unwrapped_zeroizing(
        raw: &mut [u8; 32],
    ) -> Result<Self, EnvelopeCryptoReject> {
        if ct_is_zero_32(raw) {
            scrub_bytes(raw);
            return Err(EnvelopeCryptoReject::KeyUnwrapFailed);
        }
        let dek = Self { bytes: *raw };
        scrub_bytes(raw);
        Ok(dek)
    }

    #[inline(always)]
    pub(crate) const fn as_bytes(&self) -> &[u8; 32] {
        &self.bytes
    }
}

impl Drop for EnvelopeDek {
    fn drop(&mut self) {
        scrub_bytes(&mut self.bytes);
    }
}

/// Internal error union mapped onto format-specific `Copy` boundary errors by callers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EnvelopeCryptoReject {
    Crypto(CryptoError),
    KeyUnwrapFailed,
    AuthenticationFailed,
    LimitExceeded,
}

/// Computes the canonical 4 KiB-aligned bucket size covering a 4-byte little-endian length prefix
/// plus `inner_len` bytes, failing closed on overflow or ceiling breach.
#[inline]
pub(crate) fn compute_padded_bucket_len(
    inner_len: usize,
    bucket_alignment: usize,
    max_bucket_bytes: usize,
) -> Result<usize, EnvelopeCryptoReject> {
    if bucket_alignment == 0 {
        return Err(EnvelopeCryptoReject::LimitExceeded);
    }
    let raw_framed = inner_len
        .checked_add(4)
        .ok_or(EnvelopeCryptoReject::LimitExceeded)?;
    let bucket_len = raw_framed
        .div_ceil(bucket_alignment)
        .checked_mul(bucket_alignment)
        .ok_or(EnvelopeCryptoReject::LimitExceeded)?;
    if bucket_len > max_bucket_bytes {
        return Err(EnvelopeCryptoReject::LimitExceeded);
    }
    Ok(bucket_len)
}

/// Generates a non-zero 192-bit XChaCha20 nonce via `nonce_source`, failing closed on all-zero
/// output.
#[inline]
pub(crate) fn generate_nonzero_nonce_24(
    nonce_source: &dyn TempNonceSource,
) -> Result<[u8; 24], EnvelopeCryptoReject> {
    let nonce = nonce_source
        .next_nonce_24()
        .map_err(EnvelopeCryptoReject::Crypto)?;
    if nonce == [0u8; 24] {
        return Err(EnvelopeCryptoReject::Crypto(CryptoError::RngFailed));
    }
    Ok(nonce)
}

/// Wraps `dek` under `kek` with XChaCha20-Poly1305 and caller-provided `kw_aad`, rejecting
/// all-zero `kw_nonce` fail-closed.
pub(crate) fn wrap_dek_xchacha20(
    kek: &SlotKek,
    aead: &dyn AeadCipherPort,
    kw_nonce: &[u8; 24],
    kw_aad: &[u8],
    dek: &EnvelopeDek,
) -> Result<[u8; 48], EnvelopeCryptoReject> {
    if *kw_nonce == [0u8; 24] {
        return Err(EnvelopeCryptoReject::Crypto(CryptoError::InvalidNonce));
    }
    let mut kw_ct = ScrubBytesGuard::new(*dek.as_bytes());
    let mut kw_tag = [0u8; AEAD_TAG_BYTES];
    let kw_tag_len = aead
        .seal_in_place(
            AeadScheme::XChaCha20Poly1305,
            kek.as_bytes(),
            kw_nonce,
            kw_aad,
            kw_ct.as_mut_array(),
            &mut kw_tag,
        )
        .map_err(|e| EnvelopeCryptoReject::Crypto(CryptoError::from(e)))?;
    if kw_tag_len != AEAD_TAG_BYTES {
        return Err(EnvelopeCryptoReject::Crypto(CryptoError::MalformedPayload));
    }
    let mut kw_ct_and_tag = [0u8; 48];
    kw_ct_and_tag[0..32].copy_from_slice(kw_ct.as_slice());
    kw_ct_and_tag[32..48].copy_from_slice(&kw_tag);
    Ok(kw_ct_and_tag)
}

/// Unwraps a `48 B` XChaCha20-Poly1305 DEK wrap under `kek` and `kw_aad`, rejecting all-zero
/// `kw_nonce` and all-zero unwrapped DEKs fail-closed.
pub(crate) fn unwrap_dek_xchacha20(
    kek: &SlotKek,
    aead: &dyn AeadCipherPort,
    kw_nonce: &[u8; 24],
    kw_aad: &[u8],
    kw_ct_and_tag: &[u8; 48],
) -> Result<EnvelopeDek, EnvelopeCryptoReject> {
    if *kw_nonce == [0u8; 24] {
        return Err(EnvelopeCryptoReject::KeyUnwrapFailed);
    }
    let mut kw_buf = ScrubBytesGuard::zeroed();
    kw_buf.as_mut_array().copy_from_slice(&kw_ct_and_tag[0..32]);
    let mut kw_tag = [0u8; AEAD_TAG_BYTES];
    kw_tag.copy_from_slice(&kw_ct_and_tag[32..48]);
    if aead
        .open_in_place(
            AeadScheme::XChaCha20Poly1305,
            kek.as_bytes(),
            kw_nonce,
            kw_aad,
            kw_buf.as_mut_array(),
            &kw_tag,
        )
        .is_err()
    {
        return Err(EnvelopeCryptoReject::KeyUnwrapFailed);
    }
    EnvelopeDek::from_unwrapped_zeroizing(kw_buf.as_mut_array())
}

/// Seals a prepared, zero-padded `bucket` in place under `dek`, `payload_nonce`, and
/// `payload_aad`, returning the detached `16 B` authentication tag.
pub(crate) fn seal_prepared_bucket_xchacha20(
    dek: &EnvelopeDek,
    aead: &dyn AeadCipherPort,
    payload_nonce: &[u8; 24],
    payload_aad: &[u8],
    bucket: &mut ScrubVecGuard,
) -> Result<[u8; AEAD_TAG_BYTES], EnvelopeCryptoReject> {
    if *payload_nonce == [0u8; 24] {
        return Err(EnvelopeCryptoReject::Crypto(CryptoError::InvalidNonce));
    }
    let mut tag = [0u8; AEAD_TAG_BYTES];
    let tag_len = aead
        .seal_in_place(
            AeadScheme::XChaCha20Poly1305,
            dek.as_bytes(),
            payload_nonce,
            payload_aad,
            bucket,
            &mut tag,
        )
        .map_err(|e| EnvelopeCryptoReject::Crypto(CryptoError::from(e)))?;
    if tag_len != AEAD_TAG_BYTES {
        return Err(EnvelopeCryptoReject::Crypto(CryptoError::MalformedPayload));
    }
    Ok(tag)
}

/// Decrypts a padded ciphertext bucket under `dek`, `payload_nonce`, and `payload_aad`, verifies
/// `min_inner_len <= inner_len` and `4 + inner_len <= bucket.len()`, and rejects any non-zero
/// trailing padding byte fail-closed (scrubbing the plaintext buffer on any error).
pub(crate) fn open_padded_bucket_xchacha20(
    dek: &EnvelopeDek,
    aead: &dyn AeadCipherPort,
    payload_nonce: &[u8; 24],
    payload_aad: &[u8],
    bucket_ct: &[u8],
    tag: &[u8],
    min_inner_len: usize,
) -> Result<(ScrubVecGuard, usize), EnvelopeCryptoReject> {
    if *payload_nonce == [0u8; 24] || tag.len() != AEAD_TAG_BYTES || bucket_ct.len() < 4 {
        return Err(EnvelopeCryptoReject::AuthenticationFailed);
    }
    let mut bucket = ScrubVecGuard::from_slice(bucket_ct);
    let mut payload_tag = [0u8; AEAD_TAG_BYTES];
    payload_tag.copy_from_slice(tag);
    if aead
        .open_in_place(
            AeadScheme::XChaCha20Poly1305,
            dek.as_bytes(),
            payload_nonce,
            payload_aad,
            &mut bucket,
            &payload_tag,
        )
        .is_err()
    {
        return Err(EnvelopeCryptoReject::AuthenticationFailed);
    }

    let inner_len = u32::from_le_bytes([bucket[0], bucket[1], bucket[2], bucket[3]]) as usize;
    let payload_end = match 4usize.checked_add(inner_len) {
        Some(end) if inner_len >= min_inner_len && end <= bucket.len() => end,
        _ => return Err(EnvelopeCryptoReject::AuthenticationFailed),
    };
    if bucket[payload_end..].iter().any(|&b| b != 0) {
        return Err(EnvelopeCryptoReject::AuthenticationFailed);
    }
    Ok((bucket, payload_end))
}
