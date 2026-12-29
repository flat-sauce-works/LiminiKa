// name: substrate/abstraction/core/src/crypto_port.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic `#![no_std]` / `0 alloc` / `0 unsafe` / `0 float` slice-based cryptographic
//! verification ports and canonical `LMNK-V1-*` container transcript feeders (`Lv.2`, WASM).
//!
//! Defines the single source of truth for PQ-ready variable-length cryptographic scheme
//! identifiers ([`HashScheme`], [`SigScheme`], [`AeadScheme`]), slice-based realization ports
//! ([`DigestPort`], [`SignatureVerifierPort`], [`AeadCipherPort`]), and zero-allocation canonical
//! container transcript helpers ([`digest_canonical_container`],
//! [`digest_canonical_container_parts`], [`encode_canonical_sig_transcript`]) shared upward by
//! `codec`, adapters, `platform/crypto`, and WASM hosts without introducing any external
//! dependencies.

#![deny(missing_docs)]

use core::fmt;

use crate::container::{ContainerError, ContainerHeader, ContainerView, SectionInput};
use crate::invariants::{
    AEAD_SCHEME_XCHACHA20_POLY1305, BLAKE3_DIGEST_BYTES, CANONICAL_CHUNKS_PER_SECTION,
    CANONICAL_CONTAINER_HASH_DOMAIN, CANONICAL_CONTAINER_SIG_DOMAIN, CANONICAL_HASH_PREFIX_BYTES,
    CANONICAL_MAX_NON_SECURITY_CHUNKS, CANONICAL_SEC_HDR_BYTES,
    CANONICAL_SIG_TRANSCRIPT_FIXED_BYTES, CONTAINER_HEADER_CRC_SPAN, ED25519_PUBLIC_KEY_BYTES,
    ED25519_SIGNATURE_BYTES, HASH_SCHEME_BLAKE3, MAX_CONTAINER_SECTIONS, MAX_HASH_BYTES,
    SECTION_KIND_CONTENT_HASH, SECTION_KIND_SIGNATURE, SECTION_NS_SECURITY_MIN, SIG_SCHEME_ED25519,
    U16_BYTES, U32_BYTES, U64_BYTES, XCHACHA20_KEY_BYTES, XCHACHA20_NONCE_BYTES,
    XCHACHA20_TAG_BYTES,
};

/// Audited cryptographic hash scheme identifier (`Copy`, `#[repr(u8)]`, `#[non_exhaustive]`).
#[non_exhaustive]
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HashScheme {
    /// Canonical BLAKE3 256-bit digest (`scheme_id = 1`, `32 B` payload, `40 B` envelope).
    #[default]
    Blake3 = HASH_SCHEME_BLAKE3,
}

impl HashScheme {
    /// Returns the wire `scheme_id` byte (`1`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Returns the wire `scheme_id` promoted to `u16` for canonical transcript binding.
    #[inline(always)]
    #[must_use]
    pub const fn code_u16(self) -> u16 {
        self as u16
    }

    /// Maps a wire `scheme_id` byte to an active audited [`HashScheme`].
    #[inline(always)]
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            HASH_SCHEME_BLAKE3 => Some(Self::Blake3),
            _ => None,
        }
    }

    /// Exact raw digest payload byte length for this scheme (`32` for BLAKE3).
    #[inline(always)]
    #[must_use]
    pub const fn digest_len(self) -> usize {
        match self {
            Self::Blake3 => BLAKE3_DIGEST_BYTES,
        }
    }

    /// Returns the paired `Lv.2` security section ID (`0xFF01`).
    #[inline(always)]
    #[must_use]
    pub const fn section_kind(self) -> u16 {
        match self {
            Self::Blake3 => SECTION_KIND_CONTENT_HASH,
        }
    }
}

impl fmt::Display for HashScheme {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Blake3 => f.write_str("blake3"),
        }
    }
}

/// Audited cryptographic signature scheme identifier (`Copy`, `#[repr(u8)]`, `#[non_exhaustive]`).
#[non_exhaustive]
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SigScheme {
    /// Canonical strict Ed25519 signature (`scheme_id = 1`, `64 B` signature, `32 B` public key).
    #[default]
    Ed25519 = SIG_SCHEME_ED25519,
}

impl SigScheme {
    /// Returns the wire `scheme_id` byte (`1`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Returns the wire `scheme_id` promoted to `u16` for canonical transcript binding.
    #[inline(always)]
    #[must_use]
    pub const fn code_u16(self) -> u16 {
        self as u16
    }

    /// Maps a wire `scheme_id` byte to an active audited [`SigScheme`].
    #[inline(always)]
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            SIG_SCHEME_ED25519 => Some(Self::Ed25519),
            _ => None,
        }
    }

    /// Exact raw signature byte length for this scheme (`64` for Ed25519).
    #[inline(always)]
    #[must_use]
    pub const fn signature_len(self) -> usize {
        match self {
            Self::Ed25519 => ED25519_SIGNATURE_BYTES,
        }
    }

    /// Exact raw verifying public key byte length for this scheme (`32` for Ed25519).
    #[inline(always)]
    #[must_use]
    pub const fn public_key_len(self) -> usize {
        match self {
            Self::Ed25519 => ED25519_PUBLIC_KEY_BYTES,
        }
    }

    /// Returns the paired `Lv.2` security section ID (`0xFF02`).
    #[inline(always)]
    #[must_use]
    pub const fn section_kind(self) -> u16 {
        match self {
            Self::Ed25519 => SECTION_KIND_SIGNATURE,
        }
    }
}

impl fmt::Display for SigScheme {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Ed25519 => f.write_str("ed25519"),
        }
    }
}

/// Audited symmetric AEAD cipher scheme identifier (`Copy`, `#[repr(u16)]`, `#[non_exhaustive]`).
#[non_exhaustive]
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AeadScheme {
    /// Canonical XChaCha20-Poly1305 (`scheme_id = 1`, `32 B` key, `24 B` nonce, `16 B` tag).
    #[default]
    XChaCha20Poly1305 = AEAD_SCHEME_XCHACHA20_POLY1305,
}

impl AeadScheme {
    /// Returns the wire `scheme_id` (`1`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u16 {
        self as u16
    }

    /// Maps a wire `scheme_id` to an active audited [`AeadScheme`].
    #[inline(always)]
    #[must_use]
    pub const fn from_code(code: u16) -> Option<Self> {
        match code {
            AEAD_SCHEME_XCHACHA20_POLY1305 => Some(Self::XChaCha20Poly1305),
            _ => None,
        }
    }

    /// Exact symmetric key byte length for this scheme (`32` for XChaCha20-Poly1305).
    #[inline(always)]
    #[must_use]
    pub const fn key_len(self) -> usize {
        match self {
            Self::XChaCha20Poly1305 => XCHACHA20_KEY_BYTES,
        }
    }

    /// Exact nonce byte length for this scheme (`24` for XChaCha20-Poly1305).
    #[inline(always)]
    #[must_use]
    pub const fn nonce_len(self) -> usize {
        match self {
            Self::XChaCha20Poly1305 => XCHACHA20_NONCE_BYTES,
        }
    }

    /// Exact detached authentication tag byte length for this scheme (`16` for XChaCha20-Poly1305).
    #[inline(always)]
    #[must_use]
    pub const fn tag_len(self) -> usize {
        match self {
            Self::XChaCha20Poly1305 => XCHACHA20_TAG_BYTES,
        }
    }
}

impl fmt::Display for AeadScheme {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::XChaCha20Poly1305 => f.write_str("xchacha20-poly1305"),
        }
    }
}

/// Structured fail-closed error returned by slice-based `Lv.2` cryptographic ports and canonical
/// transcript feeders (`#![no_std]`, `Copy`, zero heap allocation).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoreCryptoError {
    /// Provider does not support the requested scheme identifier.
    UnsupportedScheme,
    /// Caller supplied a key that failed length, curve, or weak-key validation.
    InvalidKey,
    /// Caller supplied a nonce with invalid length or degenerate all-zero value.
    InvalidNonce,
    /// Caller supplied an input digest, signature, tag, or section list with invalid length/order.
    InvalidLength,
    /// Caller-supplied output slice was shorter than required by the scheme or transcript.
    BufferTooSmall,
    /// Symmetric AEAD authentication tag verification failed.
    AuthenticationFailed,
    /// Strict asymmetric signature verification failed.
    SignatureVerificationFailed,
    /// Underlying `Lv.2` container structural or ordering violation.
    Container(ContainerError),
}

impl fmt::Display for CoreCryptoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnsupportedScheme => f.write_str("unsupported cryptographic scheme"),
            Self::InvalidKey => f.write_str("invalid or weak cryptographic key"),
            Self::InvalidNonce => f.write_str("invalid or degenerate cryptographic nonce"),
            Self::InvalidLength => f.write_str("invalid cryptographic payload length or order"),
            Self::BufferTooSmall => f.write_str("output buffer too small for cryptographic result"),
            Self::AuthenticationFailed => f.write_str("AEAD authentication tag mismatch"),
            Self::SignatureVerificationFailed => {
                f.write_str("strict asymmetric signature verification failed")
            }
            Self::Container(err) => write!(f, "container error: {err}"),
        }
    }
}

impl core::error::Error for CoreCryptoError {}

impl From<ContainerError> for CoreCryptoError {
    #[inline(always)]
    fn from(err: ContainerError) -> Self {
        Self::Container(err)
    }
}

/// Zero-dependency `#![no_std]` slice-based multi-chunk cryptographic digest port (`0 alloc`).
pub trait DigestPort: Send + Sync {
    /// Computes the digest of `chunks` concatenated in exact order under `scheme`, writing the
    /// exact digest bytes into `&mut out[..written]` and returning `written`.
    ///
    /// # Errors
    /// Returns [`CoreCryptoError::BufferTooSmall`] if `out.len() < scheme.digest_len()` or
    /// [`CoreCryptoError::UnsupportedScheme`] if the implementation does not support `scheme`.
    fn digest_chunks(
        &self,
        scheme: HashScheme,
        chunks: &[&[u8]],
        out: &mut [u8],
    ) -> Result<usize, CoreCryptoError>;
}

/// Zero-dependency `#![no_std]` slice-based asymmetric signature verification port (`0 alloc`).
pub trait SignatureVerifierPort: Send + Sync {
    /// Validates `public_key` for `scheme` (length, canonical encoding, and non-weak key checks).
    ///
    /// # Errors
    /// Returns [`CoreCryptoError::InvalidKey`] on invalid/weak keys or
    /// [`CoreCryptoError::UnsupportedScheme`] when unsupported.
    fn validate_public_key(
        &self,
        scheme: SigScheme,
        public_key: &[u8],
    ) -> Result<(), CoreCryptoError>;

    /// Strictly verifies `signature` over `message` under `public_key` for `scheme`.
    ///
    /// # Errors
    /// Returns [`CoreCryptoError::InvalidKey`], [`CoreCryptoError::InvalidLength`],
    /// [`CoreCryptoError::SignatureVerificationFailed`], or
    /// [`CoreCryptoError::UnsupportedScheme`].
    fn verify_strict(
        &self,
        scheme: SigScheme,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), CoreCryptoError>;
}

/// Zero-dependency `#![no_std]` slice-based detached-tag in-place symmetric AEAD port (`0 alloc`).
pub trait AeadCipherPort: Send + Sync {
    /// Encrypts `buffer` in place under `(scheme, key, nonce, aad)`, writing the detached
    /// authentication tag into `&mut tag_out[..tag_len]` and returning `tag_len`.
    ///
    /// # Errors
    /// Returns [`CoreCryptoError::InvalidKey`], [`CoreCryptoError::InvalidNonce`],
    /// [`CoreCryptoError::BufferTooSmall`], or [`CoreCryptoError::UnsupportedScheme`].
    fn seal_in_place(
        &self,
        scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buffer: &mut [u8],
        tag_out: &mut [u8],
    ) -> Result<usize, CoreCryptoError>;

    /// Authenticates `tag` and decrypts `buffer` in place under `(scheme, key, nonce, aad)`.
    /// Implementations must scrub `buffer` on authentication failure.
    ///
    /// # Errors
    /// Returns [`CoreCryptoError::InvalidKey`], [`CoreCryptoError::InvalidNonce`],
    /// [`CoreCryptoError::InvalidLength`], [`CoreCryptoError::AuthenticationFailed`], or
    /// [`CoreCryptoError::UnsupportedScheme`].
    fn open_in_place(
        &self,
        scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buffer: &mut [u8],
        tag: &[u8],
    ) -> Result<(), CoreCryptoError>;
}

/// Feeds the canonical `LMNK-V1` container hash transcript (`0 alloc`, `#![no_std]`) over
/// `header` and strictly ascending non-security `sections` (`kind < SECTION_NS_SECURITY_MIN`) into
/// `port`, binding `CANONICAL_CONTAINER_HASH_DOMAIN`, `scheme.code_u16()`, `version`, `domain_tag`,
/// `profile_kind`, `format_minor`, `container_flags`, `topology_crc32`, and every canonical
/// section header `(kind, flags, payload.len() as u64)` plus payload bytes.
///
/// # Errors
/// Returns [`CoreCryptoError::BufferTooSmall`] if `out.len() < scheme.digest_len()`,
/// [`CoreCryptoError::InvalidLength`] if `sections.len() > MAX_CONTAINER_SECTIONS` or non-security
/// sections are not strictly ascending, [`CoreCryptoError::Container`] if a section has non-zero
/// flags or an empty payload, or propagates errors from `port`.
pub fn digest_canonical_container_parts(
    header: &ContainerHeader,
    sections: &[SectionInput<'_>],
    scheme: HashScheme,
    port: &dyn DigestPort,
    out: &mut [u8],
) -> Result<usize, CoreCryptoError> {
    let expected_len = scheme.digest_len();
    if out.len() < expected_len || expected_len > MAX_HASH_BYTES {
        return Err(CoreCryptoError::BufferTooSmall);
    }
    if sections.len() > (MAX_CONTAINER_SECTIONS as usize) {
        return Err(CoreCryptoError::InvalidLength);
    }

    let mut sec_headers = [[0u8; CANONICAL_SEC_HDR_BYTES]; MAX_CONTAINER_SECTIONS as usize];
    let mut payloads: [&[u8]; MAX_CONTAINER_SECTIONS as usize] =
        [&[]; MAX_CONTAINER_SECTIONS as usize];
    let mut non_sec_count = 0usize;
    let mut prev_kind = 0u16;

    let mut i = 0usize;
    while i < sections.len() {
        let sec = sections[i];
        if sec.kind < SECTION_NS_SECURITY_MIN {
            if non_sec_count > 0 && prev_kind >= sec.kind {
                return Err(CoreCryptoError::InvalidLength);
            }
            if sec.flags != 0 || sec.payload.is_empty() {
                return Err(CoreCryptoError::Container(ContainerError::InvalidArgument));
            }
            prev_kind = sec.kind;
            let sh = &mut sec_headers[non_sec_count];
            let flags_off = U16_BYTES;
            let len_off = U16_BYTES + U16_BYTES;
            sh[0..flags_off].copy_from_slice(&sec.kind.to_le_bytes());
            sh[flags_off..len_off].copy_from_slice(&sec.flags.to_le_bytes());
            sh[len_off..CANONICAL_SEC_HDR_BYTES]
                .copy_from_slice(&(sec.payload.len() as u64).to_le_bytes());
            payloads[non_sec_count] = sec.payload;
            non_sec_count += 1;
        }
        i += 1;
    }

    let canonical_header = ContainerHeader {
        total_size: 0,
        section_count: non_sec_count as u16,
        header_reserved: 0,
        section_table_crc32: 0,
        header_crc32: 0,
        ..*header
    };
    let canonical_hdr_bytes = canonical_header.to_le_bytes();

    let mut prefix = [0u8; CANONICAL_HASH_PREFIX_BYTES];
    let dom_len = CANONICAL_CONTAINER_HASH_DOMAIN.len();
    let hdr_off = dom_len + U16_BYTES;
    prefix[..dom_len].copy_from_slice(CANONICAL_CONTAINER_HASH_DOMAIN);
    prefix[dom_len..hdr_off].copy_from_slice(&scheme.code_u16().to_le_bytes());
    prefix[hdr_off..CANONICAL_HASH_PREFIX_BYTES]
        .copy_from_slice(&canonical_hdr_bytes[..CONTAINER_HEADER_CRC_SPAN]);

    let mut chunks: [&[u8]; CANONICAL_MAX_NON_SECURITY_CHUNKS] =
        [&[]; CANONICAL_MAX_NON_SECURITY_CHUNKS];
    chunks[0] = &prefix;
    let mut k = 0usize;
    while k < non_sec_count {
        let hdr_slot = 1 + k * CANONICAL_CHUNKS_PER_SECTION;
        chunks[hdr_slot] = &sec_headers[k];
        chunks[hdr_slot + 1] = payloads[k];
        k += 1;
    }
    let chunk_count = 1 + non_sec_count * CANONICAL_CHUNKS_PER_SECTION;
    let written = port.digest_chunks(scheme, &chunks[..chunk_count], out)?;
    if written != expected_len {
        return Err(CoreCryptoError::InvalidLength);
    }
    Ok(written)
}

/// Feeds a validated [`ContainerView`] directly into [`digest_canonical_container_parts`] with
/// zero heap allocation (`0 alloc`, `#![no_std]`).
///
/// # Errors
/// Returns [`CoreCryptoError`] if the buffer is too small, a section lookup fails, or `port`
/// rejects the digest request.
pub fn digest_canonical_container(
    view: &ContainerView<'_>,
    scheme: HashScheme,
    port: &dyn DigestPort,
    out: &mut [u8],
) -> Result<usize, CoreCryptoError> {
    let count = view.section_count();
    if count > (MAX_CONTAINER_SECTIONS as usize) {
        return Err(CoreCryptoError::InvalidLength);
    }
    let mut sections = [SectionInput {
        kind: 0,
        flags: 0,
        payload: &[],
    }; MAX_CONTAINER_SECTIONS as usize];
    let mut i = 0usize;
    while i < count {
        let Some((entry, payload)) = view.section_at(i) else {
            return Err(CoreCryptoError::Container(ContainerError::Corrupted));
        };
        sections[i] = SectionInput {
            kind: entry.kind,
            flags: entry.flags,
            payload,
        };
        i += 1;
    }
    digest_canonical_container_parts(view.header(), &sections[..count], scheme, port, out)
}

/// Encodes the canonical `LMNK-V1` container signature transcript into caller-owned `out`
/// (`0 alloc`, `#![no_std]`), binding `CANONICAL_CONTAINER_SIG_DOMAIN`, `version`, `domain_tag`,
/// `profile_kind`, `container_flags`, `hash_scheme.code_u16()`, `sig_scheme.code_u16()`,
/// `digest.len() as u32`, and `digest`.
///
/// # Errors
/// Returns [`CoreCryptoError::InvalidLength`] if `digest.len()` disagrees with
/// `hash_scheme.digest_len()` or exceeds [`MAX_HASH_BYTES`], or [`CoreCryptoError::BufferTooSmall`]
/// if `out.len()` is shorter than the encoded transcript length.
pub fn encode_canonical_sig_transcript(
    header: &ContainerHeader,
    hash_scheme: HashScheme,
    sig_scheme: SigScheme,
    digest: &[u8],
    out: &mut [u8],
) -> Result<usize, CoreCryptoError> {
    if digest.len() != hash_scheme.digest_len() || digest.len() > MAX_HASH_BYTES {
        return Err(CoreCryptoError::InvalidLength);
    }
    let total = CANONICAL_SIG_TRANSCRIPT_FIXED_BYTES + digest.len();
    if out.len() < total {
        return Err(CoreCryptoError::BufferTooSmall);
    }
    let mut pos = 0usize;
    let dom_len = CANONICAL_CONTAINER_SIG_DOMAIN.len();
    out[pos..pos + dom_len].copy_from_slice(CANONICAL_CONTAINER_SIG_DOMAIN);
    pos += dom_len;
    out[pos..pos + U32_BYTES].copy_from_slice(&header.version.to_le_bytes());
    pos += U32_BYTES;
    out[pos..pos + U64_BYTES].copy_from_slice(&header.domain_tag.to_le_bytes());
    pos += U64_BYTES;
    out[pos..pos + U16_BYTES].copy_from_slice(&header.profile_kind.to_le_bytes());
    pos += U16_BYTES;
    out[pos..pos + U32_BYTES].copy_from_slice(&header.container_flags.to_le_bytes());
    pos += U32_BYTES;
    out[pos..pos + U16_BYTES].copy_from_slice(&hash_scheme.code_u16().to_le_bytes());
    pos += U16_BYTES;
    out[pos..pos + U16_BYTES].copy_from_slice(&sig_scheme.code_u16().to_le_bytes());
    pos += U16_BYTES;
    out[pos..pos + U32_BYTES].copy_from_slice(&(digest.len() as u32).to_le_bytes());
    pos += U32_BYTES;
    out[pos..pos + digest.len()].copy_from_slice(digest);
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::{encode_container, required_container_len};
    use crate::crc32::compute_crc32_ieee;
    use crate::invariants::{
        CANONICAL_SIG_TRANSCRIPT_MAX_BYTES, CONTAINER_DOMAIN_TAG_CORE,
        CONTAINER_DOMAIN_TAG_FORK_MIN, CONTAINER_FLAG_PORTABLE_PACKAGE, CONTAINER_PROFILE_BASE,
        MAX_AEAD_KEY_BYTES, MAX_AEAD_NONCE_BYTES, MAX_AEAD_TAG_BYTES, MAX_PUBLIC_KEY_BYTES,
        MAX_SIGNATURE_BYTES, SECTION_KIND_KERNEL_STATE, SECTION_KIND_PROVENANCE,
        SECTION_KIND_TRACE_BANK,
    };

    struct TestDigestPort;

    impl DigestPort for TestDigestPort {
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
            let mut acc = 0x5A5A_A5A5u32;
            let mut total_bytes = 0u64;
            for &chunk in chunks {
                acc ^= compute_crc32_ieee(chunk).rotate_left((total_bytes as u32) & 31);
                total_bytes = total_bytes.wrapping_add(chunk.len() as u64);
            }
            out[..need].fill(0);
            out[0..4].copy_from_slice(&acc.to_le_bytes());
            out[4..12].copy_from_slice(&total_bytes.to_le_bytes());
            out[12] = scheme.code();
            Ok(need)
        }
    }

    struct TestSigPort;

    impl SignatureVerifierPort for TestSigPort {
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
            if signature[0..4] != expected || signature[4] != public_key[0] {
                return Err(CoreCryptoError::SignatureVerificationFailed);
            }
            Ok(())
        }
    }

    struct TestAeadPort;

    impl AeadCipherPort for TestAeadPort {
        fn seal_in_place(
            &self,
            scheme: AeadScheme,
            key: &[u8],
            nonce: &[u8],
            aad: &[u8],
            buffer: &mut [u8],
            tag_out: &mut [u8],
        ) -> Result<usize, CoreCryptoError> {
            if key.len() != scheme.key_len() || key.iter().all(|&b| b == 0) {
                return Err(CoreCryptoError::InvalidKey);
            }
            if nonce.len() != scheme.nonce_len() || nonce.iter().all(|&b| b == 0) {
                return Err(CoreCryptoError::InvalidNonce);
            }
            let tlen = scheme.tag_len();
            if tag_out.len() < tlen {
                return Err(CoreCryptoError::BufferTooSmall);
            }
            for (idx, b) in buffer.iter_mut().enumerate() {
                *b ^= key[idx % key.len()] ^ nonce[idx % nonce.len()];
            }
            let tag_crc = compute_crc32_ieee(aad) ^ compute_crc32_ieee(buffer);
            tag_out[..tlen].fill(0);
            tag_out[0..4].copy_from_slice(&tag_crc.to_le_bytes());
            Ok(tlen)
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
            if key.len() != scheme.key_len() || key.iter().all(|&b| b == 0) {
                return Err(CoreCryptoError::InvalidKey);
            }
            if nonce.len() != scheme.nonce_len() || nonce.iter().all(|&b| b == 0) {
                return Err(CoreCryptoError::InvalidNonce);
            }
            if tag.len() != scheme.tag_len() {
                return Err(CoreCryptoError::InvalidLength);
            }
            let expected = compute_crc32_ieee(aad) ^ compute_crc32_ieee(buffer);
            if tag[0..4] != expected.to_le_bytes() {
                buffer.fill(0);
                return Err(CoreCryptoError::AuthenticationFailed);
            }
            for (idx, b) in buffer.iter_mut().enumerate() {
                *b ^= key[idx % key.len()] ^ nonce[idx % nonce.len()];
            }
            Ok(())
        }
    }

    #[test]
    fn scheme_metadata_pq_ceilings_and_error_display_contracts() {
        assert_eq!(
            HashScheme::from_code(HASH_SCHEME_BLAKE3),
            Some(HashScheme::Blake3)
        );
        assert_eq!(HashScheme::from_code(2), None);
        assert_eq!(HashScheme::Blake3.code(), 1);
        assert_eq!(HashScheme::Blake3.code_u16(), 1);
        assert_eq!(HashScheme::Blake3.digest_len(), 32);
        assert_eq!(HashScheme::Blake3.section_kind(), SECTION_KIND_CONTENT_HASH);

        assert_eq!(
            SigScheme::from_code(SIG_SCHEME_ED25519),
            Some(SigScheme::Ed25519)
        );
        assert_eq!(SigScheme::from_code(2), None);
        assert_eq!(SigScheme::Ed25519.code(), 1);
        assert_eq!(SigScheme::Ed25519.code_u16(), 1);
        assert_eq!(SigScheme::Ed25519.public_key_len(), 32);
        assert_eq!(SigScheme::Ed25519.signature_len(), 64);
        assert_eq!(SigScheme::Ed25519.section_kind(), SECTION_KIND_SIGNATURE);

        assert_eq!(
            AeadScheme::from_code(AEAD_SCHEME_XCHACHA20_POLY1305),
            Some(AeadScheme::XChaCha20Poly1305)
        );
        assert_eq!(AeadScheme::from_code(2), None);
        assert_eq!(AeadScheme::XChaCha20Poly1305.code(), 1);
        assert_eq!(AeadScheme::XChaCha20Poly1305.key_len(), 32);
        assert_eq!(AeadScheme::XChaCha20Poly1305.nonce_len(), 24);
        assert_eq!(AeadScheme::XChaCha20Poly1305.tag_len(), 16);
        assert!(MAX_AEAD_KEY_BYTES >= AeadScheme::XChaCha20Poly1305.key_len());
        assert!(MAX_AEAD_NONCE_BYTES >= AeadScheme::XChaCha20Poly1305.nonce_len());
        assert!(MAX_AEAD_TAG_BYTES >= AeadScheme::XChaCha20Poly1305.tag_len());
        assert!(MAX_HASH_BYTES >= HashScheme::Blake3.digest_len());
        assert!(MAX_PUBLIC_KEY_BYTES >= SigScheme::Ed25519.public_key_len());
        assert!(MAX_SIGNATURE_BYTES >= SigScheme::Ed25519.signature_len());

        // Exercise every CoreCryptoError variant and its core::error::Error + Display impl.
        let all_errs: [CoreCryptoError; 8] = [
            CoreCryptoError::UnsupportedScheme,
            CoreCryptoError::InvalidKey,
            CoreCryptoError::InvalidNonce,
            CoreCryptoError::InvalidLength,
            CoreCryptoError::BufferTooSmall,
            CoreCryptoError::AuthenticationFailed,
            CoreCryptoError::SignatureVerificationFailed,
            CoreCryptoError::Container(ContainerError::Corrupted),
        ];
        assert_eq!(
            CoreCryptoError::from(ContainerError::Corrupted),
            CoreCryptoError::Container(ContainerError::Corrupted)
        );
        for err in all_errs {
            let as_err: &dyn core::error::Error = &err;
            assert!(as_err.source().is_none());
        }
    }

    #[test]
    fn canonical_transcript_binds_domain_tag_and_rejects_unsorted_or_short_buffers() {
        let secs = [
            SectionInput {
                kind: SECTION_KIND_TRACE_BANK,
                flags: 0,
                payload: b"trace-data",
            },
            SectionInput {
                kind: SECTION_KIND_PROVENANCE,
                flags: 0,
                payload: b"origin-facts",
            },
        ];
        let req = required_container_len(&secs).expect("len");
        let mut buf_core = [0u8; 512];
        let n_core = encode_container(
            CONTAINER_PROFILE_BASE,
            CONTAINER_FLAG_PORTABLE_PACKAGE,
            0x1122_3344,
            CONTAINER_DOMAIN_TAG_CORE,
            &secs,
            &mut buf_core,
        )
        .expect("encode core");
        assert_eq!(n_core, req);

        let mut buf_fork = [0u8; 512];
        let n_fork = encode_container(
            CONTAINER_PROFILE_BASE,
            CONTAINER_FLAG_PORTABLE_PACKAGE,
            0x1122_3344,
            CONTAINER_DOMAIN_TAG_FORK_MIN,
            &secs,
            &mut buf_fork,
        )
        .expect("encode fork");

        let view_core = ContainerView::parse(&buf_core[..n_core]).expect("view core");
        let view_fork = ContainerView::parse(&buf_fork[..n_fork]).expect("view fork");

        let digest_port = TestDigestPort;
        let mut d_core = [0u8; 32];
        let mut d_fork = [0u8; 32];
        assert_eq!(
            digest_canonical_container(&view_core, HashScheme::Blake3, &digest_port, &mut d_core),
            Ok(32)
        );
        assert_eq!(
            digest_canonical_container(&view_fork, HashScheme::Blake3, &digest_port, &mut d_fork),
            Ok(32)
        );
        assert_ne!(d_core, d_fork);

        // Short digest buffer fails closed.
        let mut short = [0u8; 16];
        assert_eq!(
            digest_canonical_container(&view_core, HashScheme::Blake3, &digest_port, &mut short),
            Err(CoreCryptoError::BufferTooSmall)
        );

        // Empty payload in direct parts helper propagates CoreCryptoError::Container.
        let empty_sec = [SectionInput {
            kind: SECTION_KIND_TRACE_BANK,
            flags: 0,
            payload: b"",
        }];
        assert_eq!(
            digest_canonical_container_parts(
                view_core.header(),
                &empty_sec,
                HashScheme::Blake3,
                &digest_port,
                &mut d_core,
            ),
            Err(CoreCryptoError::Container(ContainerError::InvalidArgument))
        );

        // Unsorted sections fail closed in direct parts helper.
        let unsorted = [
            SectionInput {
                kind: SECTION_KIND_KERNEL_STATE,
                flags: 0,
                payload: b"k",
            },
            SectionInput {
                kind: SECTION_KIND_TRACE_BANK,
                flags: 0,
                payload: b"t",
            },
        ];
        assert_eq!(
            digest_canonical_container_parts(
                view_core.header(),
                &unsorted,
                HashScheme::Blake3,
                &digest_port,
                &mut d_core,
            ),
            Err(CoreCryptoError::InvalidLength)
        );

        // Canonical signature transcript binds header fields + scheme IDs + digest.
        let mut msg_core = [0u8; CANONICAL_SIG_TRANSCRIPT_MAX_BYTES];
        let mut msg_fork = [0u8; CANONICAL_SIG_TRANSCRIPT_MAX_BYTES];
        let m1_len = encode_canonical_sig_transcript(
            view_core.header(),
            HashScheme::Blake3,
            SigScheme::Ed25519,
            &d_core,
            &mut msg_core,
        )
        .expect("sig transcript core");
        let m2_len = encode_canonical_sig_transcript(
            view_fork.header(),
            HashScheme::Blake3,
            SigScheme::Ed25519,
            &d_core,
            &mut msg_fork,
        )
        .expect("sig transcript fork");
        assert_eq!(m1_len, m2_len);
        assert_ne!(&msg_core[..m1_len], &msg_fork[..m2_len]);

        // Signature port + AEAD port slice contracts.
        let sig_port = TestSigPort;
        let pk = [0x33u8; 32];
        assert!(
            sig_port
                .validate_public_key(SigScheme::Ed25519, &pk)
                .is_ok()
        );
        assert_eq!(
            sig_port.validate_public_key(SigScheme::Ed25519, &[0u8; 32]),
            Err(CoreCryptoError::InvalidKey)
        );
        let mut sig = [0u8; 64];
        sig[0..4].copy_from_slice(&compute_crc32_ieee(&msg_core[..m1_len]).to_le_bytes());
        sig[4] = pk[0];
        assert!(
            sig_port
                .verify_strict(SigScheme::Ed25519, &pk, &msg_core[..m1_len], &sig)
                .is_ok()
        );
        sig[0] ^= 1;
        assert_eq!(
            sig_port.verify_strict(SigScheme::Ed25519, &pk, &msg_core[..m1_len], &sig),
            Err(CoreCryptoError::SignatureVerificationFailed)
        );

        let aead_port = TestAeadPort;
        let key = [0x11u8; 32];
        let nonce = [0x22u8; 24];
        let mut payload = *b"canonical-aead-slice";
        let orig = payload;
        let mut tag = [0u8; 16];
        assert_eq!(
            aead_port.seal_in_place(
                AeadScheme::XChaCha20Poly1305,
                &key,
                &nonce,
                b"aad",
                &mut payload,
                &mut tag,
            ),
            Ok(16)
        );
        assert_ne!(payload, orig);
        assert!(
            aead_port
                .open_in_place(
                    AeadScheme::XChaCha20Poly1305,
                    &key,
                    &nonce,
                    b"aad",
                    &mut payload,
                    &tag,
                )
                .is_ok()
        );
        assert_eq!(payload, orig);

        // Tampered tag scrubs buffer and fails closed with AuthenticationFailed.
        assert_eq!(
            aead_port.seal_in_place(
                AeadScheme::XChaCha20Poly1305,
                &key,
                &nonce,
                b"aad",
                &mut payload,
                &mut tag,
            ),
            Ok(16)
        );
        tag[0] ^= 0xFF;
        assert_eq!(
            aead_port.open_in_place(
                AeadScheme::XChaCha20Poly1305,
                &key,
                &nonce,
                b"aad",
                &mut payload,
                &tag,
            ),
            Err(CoreCryptoError::AuthenticationFailed)
        );
        assert_eq!(payload, [0u8; 20]);
    }
}
