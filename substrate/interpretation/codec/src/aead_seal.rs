// name: substrate/interpretation/codec/src/aead_seal.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Internal shared two-tier DEK-wrap + variable-length self-framed header + 4 KiB zero-padded
//! bucket AEAD core (`0 unsafe`, `0 float`, `0 std::fs`, `0` external deps, WASM-compatible).
//!
//! Shared exclusively by all three orthogonal sealed formats: [`crate::seal`] (`LMSL`),
//! [`crate::replay_codec`] (`LMSR`), and [`crate::retained_seal`] (`LMSN`). Every format passes
//! through [`crate::framing::classify_seal_frame`] and parses into [`ParsedSealEnvelope`] so
//! scheme `1` (fixed local `SlotKek` wrap) and scheme `2` (variable-length opaque [`WrappedDek`]
//! wrap) share one payload-AAD derivation covering `header[0..header_bytes]` in full.

use std::fmt;

use crate::framing::{AeadCipherPort, AeadScheme, MAX_SEAL_HEADER_BYTES, ValidatedSealFrame};
use crate::key_wrap::{
    DekWrapContext, DekWrapError, DekWrapPort, LOCAL_KEYWRAP_WIRE_BYTES, MAX_WRAPPED_DEK_BYTES,
    SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305, WrapKeyRole, WrappedDek,
};
use crate::ports::{CryptoError, SlotKek, TempNonceSource, ct_is_zero_32};
use crate::seal::{
    KEYWRAP_FLAG_PRIMARY, KEYWRAP_FLAG_RECOVERY, KeyWrapEntry, LMSL_HEADER_BYTES,
    SEAL_SCHEME_XCHACHA20_POLY1305,
};
use crate::state_store::{ScrubBytesGuard, ScrubVecGuard, scrub_bytes};

/// Detached Poly1305 authentication tag byte length (`16 B`).
pub(crate) const AEAD_TAG_BYTES: usize = 16;

/// Fixed prefix size before variable-length wrapped DEK bytes in scheme `2` headers (`88 B`):
/// `56 B` format header prefix + `24 B` `payload_nonce` + `8 B` wrap-length descriptor.
pub(crate) const OPAQUE_HEADER_PREFIX_BYTES: usize = 88;

/// Fixed header byte size for scheme `1` `LMSR` and `LMSN` frames (`160 B`).
const SINGLE_LOCAL_HEADER_BYTES: usize = 160;

/// Move-only, redacted, zero-scrubbing ephemeral 256-bit Data Encryption Key (`EA-04`).
///
/// Rejects degenerate all-zero keys fail-closed and scrubs its backing bytes on `Drop`.
///
/// ```compile_fail,E0382
/// use liminika_codec::SealDek;
///
/// fn consume(_: SealDek) {}
/// fn cannot_reuse(dek: SealDek) {
///     consume(dek);
///     consume(dek);
/// }
/// ```
pub struct SealDek {
    bytes: [u8; 32],
}

impl SealDek {
    /// Constructs a [`SealDek`] from raw 32-byte key material and unconditionally zeroes the
    /// caller-owned `raw` buffer in place on both `Ok` and `Err` paths.
    ///
    /// # Errors
    /// Returns [`CryptoError::InvalidKey`] when all 32 bytes are zero.
    pub fn from_bytes_zeroizing(raw: &mut [u8; 32]) -> Result<Self, CryptoError> {
        if ct_is_zero_32(raw) {
            scrub_bytes(raw);
            return Err(CryptoError::InvalidKey);
        }
        let dek = Self { bytes: *raw };
        scrub_bytes(raw);
        Ok(dek)
    }

    pub(crate) fn generate(nonce_source: &dyn TempNonceSource) -> Result<Self, SealCryptoReject> {
        let mut raw = nonce_source
            .next_random_32()
            .map_err(SealCryptoReject::Crypto)?;
        if ct_is_zero_32(&raw) {
            scrub_bytes(&mut raw);
            return Err(SealCryptoReject::Crypto(CryptoError::RngFailed));
        }
        let dek = Self { bytes: raw };
        scrub_bytes(&mut raw);
        Ok(dek)
    }

    pub(crate) fn from_unwrapped_zeroizing(raw: &mut [u8; 32]) -> Result<Self, SealCryptoReject> {
        if ct_is_zero_32(raw) {
            scrub_bytes(raw);
            return Err(SealCryptoReject::KeyUnwrapFailed);
        }
        let dek = Self { bytes: *raw };
        scrub_bytes(raw);
        Ok(dek)
    }

    /// Borrows the raw 32-byte ephemeral Data Encryption Key material for [`DekWrapPort`]
    /// encryption or payload AEAD sealing.
    #[inline(always)]
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.bytes
    }
}

impl fmt::Debug for SealDek {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SealDek([REDACTED])")
    }
}

impl Drop for SealDek {
    fn drop(&mut self) {
        scrub_bytes(&mut self.bytes);
    }
}

/// Internal error union mapped onto format-specific `Copy` boundary errors by callers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SealCryptoReject {
    Crypto(CryptoError),
    KeyProviderUnavailable,
    RoleUnavailable(WrapKeyRole),
    KeyUnwrapFailed,
    AuthenticationFailed,
    MalformedFrame,
    LimitExceeded,
}

impl From<DekWrapError> for SealCryptoReject {
    fn from(err: DekWrapError) -> Self {
        match err {
            DekWrapError::ProviderUnavailable => Self::KeyProviderUnavailable,
            DekWrapError::RoleUnavailable(role) => Self::RoleUnavailable(role),
            DekWrapError::AuthenticationFailed => Self::KeyUnwrapFailed,
            DekWrapError::InvalidWrappedDek => Self::MalformedFrame,
            DekWrapError::Crypto(c) => Self::Crypto(c),
        }
    }
}

/// Computes the exact 8-byte-aligned scheme-`2` outer header byte length for `wrapped_total`
/// wrapped-DEK payload bytes (`align8(88 + wrapped_total) <= MAX_SEAL_HEADER_BYTES`).
#[inline]
pub(crate) fn aligned_opaque_header_bytes(wrapped_total: usize) -> Result<usize, SealCryptoReject> {
    let raw = OPAQUE_HEADER_PREFIX_BYTES
        .checked_add(wrapped_total)
        .ok_or(SealCryptoReject::MalformedFrame)?;
    let aligned = raw.div_ceil(8).saturating_mul(8);
    if aligned > MAX_SEAL_HEADER_BYTES {
        return Err(SealCryptoReject::MalformedFrame);
    }
    Ok(aligned)
}

/// Closed parsed representation of the key-wrap section in an authenticated outer header.
pub(crate) enum ParsedWrapEntries<'a> {
    /// Scheme `1` single-entry local XChaCha20-Poly1305 wrap (`LMSR` / `LMSN`, `160 B` header).
    SingleLocal {
        kw_nonce: [u8; 24],
        kw_ct_and_tag: [u8; 48],
        payload_nonce: [u8; 24],
    },
    /// Scheme `2` single-entry opaque variable-length wrap (`LMSR` / `LMSN`).
    SingleOpaque {
        payload_nonce: [u8; 24],
        wrapped_dek: &'a [u8],
    },
    /// Scheme `1` dual-entry local XChaCha20-Poly1305 wrap (`LMSL`, `224 B` header).
    DualLocal {
        kw0: KeyWrapEntry,
        kw1: KeyWrapEntry,
        payload_nonce: [u8; 24],
    },
    /// Scheme `2` dual-entry opaque variable-length wrap (`LMSL`).
    DualOpaque {
        payload_nonce: [u8; 24],
        primary: Option<&'a [u8]>,
        recovery: Option<&'a [u8]>,
    },
}

/// Single-SSOT parsed outer seal envelope carrying the exact verified `header_raw` slice
/// (`0..header_bytes`) so payload AEAD AAD construction automatically covers every header byte,
/// wrap-length prefix, opaque wrapped DEK, and trailing zero padding byte.
pub(crate) struct ParsedSealEnvelope<'a> {
    pub(crate) header_raw: &'a [u8],
    pub(crate) bucket: &'a [u8],
    pub(crate) tag: &'a [u8],
    pub(crate) wraps: ParsedWrapEntries<'a>,
}

impl<'a> ParsedSealEnvelope<'a> {
    /// Returns the authenticated non-zero 24-byte payload AEAD nonce.
    #[inline]
    pub(crate) const fn payload_nonce(&self) -> &[u8; 24] {
        match &self.wraps {
            ParsedWrapEntries::SingleLocal { payload_nonce, .. }
            | ParsedWrapEntries::SingleOpaque { payload_nonce, .. }
            | ParsedWrapEntries::DualLocal { payload_nonce, .. }
            | ParsedWrapEntries::DualOpaque { payload_nonce, .. } => payload_nonce,
        }
    }

    /// Derives the canonical payload AEAD associated data covering `domain_prefix || header_raw`.
    #[inline]
    pub(crate) fn build_payload_aad(&self, domain_prefix: &[u8]) -> Vec<u8> {
        build_variable_payload_aad(domain_prefix, self.header_raw)
    }
}

/// Builds canonical payload AEAD associated data covering `domain_prefix || header_raw` for both
/// fixed scheme-`1` and variable-length scheme-`2` headers.
#[inline]
pub(crate) fn build_variable_payload_aad(domain_prefix: &[u8], header_raw: &[u8]) -> Vec<u8> {
    let mut aad = Vec::with_capacity(domain_prefix.len() + header_raw.len());
    aad.extend_from_slice(domain_prefix);
    aad.extend_from_slice(header_raw);
    aad
}

/// Validates and parses the `@56..header_bytes` wrap section for single-wrap formats (`LMSR`,
/// `LMSN`) across scheme `1` and scheme `2`.
pub(crate) fn parse_single_wrap_tail<'a>(
    header: &'a [u8],
    seal_scheme_id: u16,
) -> Result<ParsedWrapEntries<'a>, SealCryptoReject> {
    match seal_scheme_id {
        SEAL_SCHEME_XCHACHA20_POLY1305 => {
            if header.len() != SINGLE_LOCAL_HEADER_BYTES || header[152..160] != [0u8; 8] {
                return Err(SealCryptoReject::MalformedFrame);
            }
            let mut kw_nonce = [0u8; 24];
            kw_nonce.copy_from_slice(&header[56..80]);
            let mut kw_ct_and_tag = [0u8; 48];
            kw_ct_and_tag.copy_from_slice(&header[80..128]);
            let mut payload_nonce = [0u8; 24];
            payload_nonce.copy_from_slice(&header[128..152]);
            if kw_nonce == [0u8; 24] || payload_nonce == [0u8; 24] {
                return Err(SealCryptoReject::MalformedFrame);
            }
            Ok(ParsedWrapEntries::SingleLocal {
                kw_nonce,
                kw_ct_and_tag,
                payload_nonce,
            })
        }
        SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305 => {
            if header.len() < OPAQUE_HEADER_PREFIX_BYTES
                || header.len() > MAX_SEAL_HEADER_BYTES
                || !header.len().is_multiple_of(8)
            {
                return Err(SealCryptoReject::MalformedFrame);
            }
            let mut payload_nonce = [0u8; 24];
            payload_nonce.copy_from_slice(&header[56..80]);
            if payload_nonce == [0u8; 24] {
                return Err(SealCryptoReject::MalformedFrame);
            }
            let wrapped_len = usize::from(u16::from_le_bytes([header[80], header[81]]));
            if wrapped_len == 0 || wrapped_len > MAX_WRAPPED_DEK_BYTES || header[82..88] != [0u8; 6]
            {
                return Err(SealCryptoReject::MalformedFrame);
            }
            let expected_header = aligned_opaque_header_bytes(wrapped_len)?;
            if header.len() != expected_header {
                return Err(SealCryptoReject::MalformedFrame);
            }
            let wrapped_end = OPAQUE_HEADER_PREFIX_BYTES + wrapped_len;
            if header[wrapped_end..].iter().any(|&b| b != 0) {
                return Err(SealCryptoReject::MalformedFrame);
            }
            Ok(ParsedWrapEntries::SingleOpaque {
                payload_nonce,
                wrapped_dek: &header[OPAQUE_HEADER_PREFIX_BYTES..wrapped_end],
            })
        }
        _ => Err(SealCryptoReject::MalformedFrame),
    }
}

/// Validates and parses the `@56..header_bytes` wrap section for dual-wrap `LMSL` across
/// scheme `1` and scheme `2`.
pub(crate) fn parse_dual_wrap_tail<'a>(
    header: &'a [u8],
    seal_scheme_id: u16,
    keywrap_flags: u8,
) -> Result<ParsedWrapEntries<'a>, SealCryptoReject> {
    let has_kw0 = (keywrap_flags & KEYWRAP_FLAG_PRIMARY) != 0;
    let has_kw1 = (keywrap_flags & KEYWRAP_FLAG_RECOVERY) != 0;
    match seal_scheme_id {
        SEAL_SCHEME_XCHACHA20_POLY1305 => {
            if header.len() != LMSL_HEADER_BYTES {
                return Err(SealCryptoReject::MalformedFrame);
            }
            let mut kw0 = KeyWrapEntry::EMPTY;
            kw0.nonce.copy_from_slice(&header[56..80]);
            kw0.ct_and_tag.copy_from_slice(&header[80..128]);
            let mut kw1 = KeyWrapEntry::EMPTY;
            kw1.nonce.copy_from_slice(&header[128..152]);
            kw1.ct_and_tag.copy_from_slice(&header[152..200]);
            if (!has_kw0 && !kw0.is_all_zero()) || (!has_kw1 && !kw1.is_all_zero()) {
                return Err(SealCryptoReject::MalformedFrame);
            }
            if (has_kw0 && kw0.nonce == [0u8; 24]) || (has_kw1 && kw1.nonce == [0u8; 24]) {
                return Err(SealCryptoReject::MalformedFrame);
            }
            let mut payload_nonce = [0u8; 24];
            payload_nonce.copy_from_slice(&header[200..224]);
            if payload_nonce == [0u8; 24] {
                return Err(SealCryptoReject::MalformedFrame);
            }
            Ok(ParsedWrapEntries::DualLocal {
                kw0,
                kw1,
                payload_nonce,
            })
        }
        SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305 => {
            if header.len() < OPAQUE_HEADER_PREFIX_BYTES
                || header.len() > MAX_SEAL_HEADER_BYTES
                || !header.len().is_multiple_of(8)
            {
                return Err(SealCryptoReject::MalformedFrame);
            }
            let mut payload_nonce = [0u8; 24];
            payload_nonce.copy_from_slice(&header[56..80]);
            if payload_nonce == [0u8; 24] {
                return Err(SealCryptoReject::MalformedFrame);
            }
            let primary_len = usize::from(u16::from_le_bytes([header[80], header[81]]));
            let recovery_len = usize::from(u16::from_le_bytes([header[82], header[83]]));
            if header[84..88] != [0u8; 4] {
                return Err(SealCryptoReject::MalformedFrame);
            }
            if has_kw0 != (primary_len > 0) || has_kw1 != (recovery_len > 0) {
                return Err(SealCryptoReject::MalformedFrame);
            }
            if primary_len > MAX_WRAPPED_DEK_BYTES || recovery_len > MAX_WRAPPED_DEK_BYTES {
                return Err(SealCryptoReject::MalformedFrame);
            }
            let total_wrapped = primary_len
                .checked_add(recovery_len)
                .ok_or(SealCryptoReject::MalformedFrame)?;
            let expected_header = aligned_opaque_header_bytes(total_wrapped)?;
            if header.len() != expected_header {
                return Err(SealCryptoReject::MalformedFrame);
            }
            let p_start = OPAQUE_HEADER_PREFIX_BYTES;
            let p_end = p_start + primary_len;
            let r_end = p_end + recovery_len;
            if header[r_end..].iter().any(|&b| b != 0) {
                return Err(SealCryptoReject::MalformedFrame);
            }
            Ok(ParsedWrapEntries::DualOpaque {
                payload_nonce,
                primary: if has_kw0 {
                    Some(&header[p_start..p_end])
                } else {
                    None
                },
                recovery: if has_kw1 {
                    Some(&header[p_end..r_end])
                } else {
                    None
                },
            })
        }
        _ => Err(SealCryptoReject::MalformedFrame),
    }
}

/// Parses a `ValidatedSealFrame` from `classify_seal_frame` into a single-wrap
/// [`ParsedSealEnvelope`] (`LMSR` / `LMSN`).
pub(crate) fn parse_single_wrap_envelope<'a>(
    frame: ValidatedSealFrame<'a>,
) -> Result<ParsedSealEnvelope<'a>, SealCryptoReject> {
    let wraps = parse_single_wrap_tail(frame.header, frame.seal_scheme_id)?;
    Ok(ParsedSealEnvelope {
        header_raw: frame.header,
        bucket: frame.bucket,
        tag: frame.tag,
        wraps,
    })
}

/// Parses a `ValidatedSealFrame` from `classify_seal_frame` into a dual-wrap
/// [`ParsedSealEnvelope`] (`LMSL`).
pub(crate) fn parse_dual_wrap_envelope<'a>(
    frame: ValidatedSealFrame<'a>,
    keywrap_flags: u8,
) -> Result<ParsedSealEnvelope<'a>, SealCryptoReject> {
    let wraps = parse_dual_wrap_tail(frame.header, frame.seal_scheme_id, keywrap_flags)?;
    Ok(ParsedSealEnvelope {
        header_raw: frame.header,
        bucket: frame.bucket,
        tag: frame.tag,
        wraps,
    })
}

/// Appends the `@56..header_bytes` tail for single-wrap formats (`LMSR`, `LMSN`) and patches
/// `header[8..10]` (`header_bytes`) to the exact aligned byte length.
pub(crate) fn encode_single_wrap_header(
    prefix56: &[u8; 56],
    seal_scheme_id: u16,
    payload_nonce: &[u8; 24],
    wrapped: &WrappedDek,
) -> Result<Vec<u8>, SealCryptoReject> {
    if *payload_nonce == [0u8; 24] {
        return Err(SealCryptoReject::Crypto(CryptoError::InvalidNonce));
    }
    match seal_scheme_id {
        SEAL_SCHEME_XCHACHA20_POLY1305 => {
            let raw = wrapped.as_bytes();
            if raw.len() != LOCAL_KEYWRAP_WIRE_BYTES || raw[0..24] == [0u8; 24] {
                return Err(SealCryptoReject::MalformedFrame);
            }
            let mut out = vec![0u8; SINGLE_LOCAL_HEADER_BYTES];
            out[0..56].copy_from_slice(prefix56);
            out[8..10].copy_from_slice(&(SINGLE_LOCAL_HEADER_BYTES as u16).to_le_bytes());
            out[56..128].copy_from_slice(raw);
            out[128..152].copy_from_slice(payload_nonce);
            // @152..160 zero reserved
            Ok(out)
        }
        SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305 => {
            let raw = wrapped.as_bytes();
            let header_len = aligned_opaque_header_bytes(raw.len())?;
            let mut out = vec![0u8; header_len];
            out[0..56].copy_from_slice(prefix56);
            out[8..10].copy_from_slice(&(header_len as u16).to_le_bytes());
            out[56..80].copy_from_slice(payload_nonce);
            out[80..82].copy_from_slice(&(raw.len() as u16).to_le_bytes());
            // @82..88 zero reserved
            out[88..88 + raw.len()].copy_from_slice(raw);
            // @88+raw.len()..header_len zero padding
            Ok(out)
        }
        _ => Err(SealCryptoReject::MalformedFrame),
    }
}

/// Appends the `@56..header_bytes` tail for dual-wrap `LMSL` and patches `header[8..10]`
/// (`header_bytes`) to the exact aligned byte length.
pub(crate) fn encode_dual_wrap_header(
    prefix56: &[u8; 56],
    seal_scheme_id: u16,
    payload_nonce: &[u8; 24],
    primary: Option<&WrappedDek>,
    recovery: Option<&WrappedDek>,
) -> Result<Vec<u8>, SealCryptoReject> {
    if *payload_nonce == [0u8; 24] || (primary.is_none() && recovery.is_none()) {
        return Err(SealCryptoReject::Crypto(CryptoError::InvalidNonce));
    }
    match seal_scheme_id {
        SEAL_SCHEME_XCHACHA20_POLY1305 => {
            let mut out = vec![0u8; LMSL_HEADER_BYTES];
            out[0..56].copy_from_slice(prefix56);
            out[8..10].copy_from_slice(&(LMSL_HEADER_BYTES as u16).to_le_bytes());
            if let Some(p) = primary {
                let raw = p.as_bytes();
                if raw.len() != LOCAL_KEYWRAP_WIRE_BYTES || raw[0..24] == [0u8; 24] {
                    return Err(SealCryptoReject::MalformedFrame);
                }
                out[56..128].copy_from_slice(raw);
            }
            if let Some(r) = recovery {
                let raw = r.as_bytes();
                if raw.len() != LOCAL_KEYWRAP_WIRE_BYTES || raw[0..24] == [0u8; 24] {
                    return Err(SealCryptoReject::MalformedFrame);
                }
                out[128..200].copy_from_slice(raw);
            }
            out[200..224].copy_from_slice(payload_nonce);
            Ok(out)
        }
        SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305 => {
            let p_bytes = primary.map_or(&[][..], WrappedDek::as_bytes);
            let r_bytes = recovery.map_or(&[][..], WrappedDek::as_bytes);
            let total = p_bytes
                .len()
                .checked_add(r_bytes.len())
                .ok_or(SealCryptoReject::MalformedFrame)?;
            let header_len = aligned_opaque_header_bytes(total)?;
            let mut out = vec![0u8; header_len];
            out[0..56].copy_from_slice(prefix56);
            out[8..10].copy_from_slice(&(header_len as u16).to_le_bytes());
            out[56..80].copy_from_slice(payload_nonce);
            out[80..82].copy_from_slice(&(p_bytes.len() as u16).to_le_bytes());
            out[82..84].copy_from_slice(&(r_bytes.len() as u16).to_le_bytes());
            // @84..88 zero reserved
            let p_end = 88 + p_bytes.len();
            out[88..p_end].copy_from_slice(p_bytes);
            out[p_end..p_end + r_bytes.len()].copy_from_slice(r_bytes);
            // trailing 0..7 B zero padding
            Ok(out)
        }
        _ => Err(SealCryptoReject::MalformedFrame),
    }
}

/// Validates the port's active `seal_scheme_id` before sealing (`1` or `2` only).
#[inline]
pub(crate) fn active_port_seal_scheme(keys: &dyn DekWrapPort) -> Result<u16, SealCryptoReject> {
    match keys.seal_scheme_id() {
        SEAL_SCHEME_XCHACHA20_POLY1305 => Ok(SEAL_SCHEME_XCHACHA20_POLY1305),
        SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305 => {
            Ok(SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305)
        }
        _ => Err(SealCryptoReject::MalformedFrame),
    }
}

/// Unwraps the single DEK carried inside a parsed `LMSR` or `LMSN` envelope through `keys`,
/// preserving `ProviderUnavailable` (`Lacuna::Unobserved`) without collapsing it to auth error.
pub(crate) fn unwrap_single_dek_from_envelope(
    env: &ParsedSealEnvelope<'_>,
    context: &DekWrapContext,
    keys: &dyn DekWrapPort,
    aead: &dyn AeadCipherPort,
) -> Result<SealDek, SealCryptoReject> {
    let wrapped = match &env.wraps {
        ParsedWrapEntries::SingleLocal {
            kw_nonce,
            kw_ct_and_tag,
            ..
        } => {
            let mut raw = Vec::with_capacity(LOCAL_KEYWRAP_WIRE_BYTES);
            raw.extend_from_slice(kw_nonce);
            raw.extend_from_slice(kw_ct_and_tag);
            WrappedDek::try_new(raw)?
        }
        ParsedWrapEntries::SingleOpaque { wrapped_dek, .. } => WrappedDek::from_slice(wrapped_dek)?,
        ParsedWrapEntries::DualLocal { .. } | ParsedWrapEntries::DualOpaque { .. } => {
            return Err(SealCryptoReject::MalformedFrame);
        }
    };
    match keys.unwrap_dek(&wrapped, context, aead) {
        Ok(dek) => Ok(dek),
        Err(DekWrapError::ProviderUnavailable) => Err(SealCryptoReject::KeyProviderUnavailable),
        Err(
            DekWrapError::AuthenticationFailed
            | DekWrapError::RoleUnavailable(_)
            | DekWrapError::InvalidWrappedDek,
        ) => Err(SealCryptoReject::KeyUnwrapFailed),
        Err(DekWrapError::Crypto(c)) => Err(SealCryptoReject::Crypto(c)),
    }
}

/// Computes the canonical 4 KiB-aligned bucket size covering a 4-byte little-endian length prefix
/// plus `inner_len` bytes, failing closed on overflow or ceiling breach.
#[inline]
pub(crate) fn compute_padded_bucket_len(
    inner_len: usize,
    bucket_alignment: usize,
    max_bucket_bytes: usize,
) -> Result<usize, SealCryptoReject> {
    if bucket_alignment == 0 {
        return Err(SealCryptoReject::LimitExceeded);
    }
    let raw_framed = inner_len
        .checked_add(4)
        .ok_or(SealCryptoReject::LimitExceeded)?;
    let bucket_len = raw_framed
        .div_ceil(bucket_alignment)
        .checked_mul(bucket_alignment)
        .ok_or(SealCryptoReject::LimitExceeded)?;
    if bucket_len > max_bucket_bytes {
        return Err(SealCryptoReject::LimitExceeded);
    }
    Ok(bucket_len)
}

/// Generates a non-zero 192-bit XChaCha20 nonce via `nonce_source`, failing closed on all-zero
/// output.
#[inline]
pub(crate) fn generate_nonzero_nonce_24(
    nonce_source: &dyn TempNonceSource,
) -> Result<[u8; 24], SealCryptoReject> {
    let nonce = nonce_source
        .next_nonce_24()
        .map_err(SealCryptoReject::Crypto)?;
    if nonce == [0u8; 24] {
        return Err(SealCryptoReject::Crypto(CryptoError::RngFailed));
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
    dek: &SealDek,
) -> Result<[u8; 48], SealCryptoReject> {
    if *kw_nonce == [0u8; 24] {
        return Err(SealCryptoReject::Crypto(CryptoError::InvalidNonce));
    }
    let mut kw_ct = ScrubBytesGuard::zeroed();
    kw_ct.copy_from_slice(dek.as_bytes());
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
        .map_err(|e| SealCryptoReject::Crypto(CryptoError::from(e)))?;
    if kw_tag_len != AEAD_TAG_BYTES {
        return Err(SealCryptoReject::Crypto(CryptoError::MalformedPayload));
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
) -> Result<SealDek, SealCryptoReject> {
    if *kw_nonce == [0u8; 24] {
        return Err(SealCryptoReject::KeyUnwrapFailed);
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
        return Err(SealCryptoReject::KeyUnwrapFailed);
    }
    SealDek::from_unwrapped_zeroizing(kw_buf.as_mut_array())
}

/// Seals a prepared, zero-padded `bucket` in place under `dek`, `payload_nonce`, and
/// `payload_aad`, returning the detached `16 B` authentication tag.
pub(crate) fn seal_prepared_bucket_xchacha20(
    dek: &SealDek,
    aead: &dyn AeadCipherPort,
    payload_nonce: &[u8; 24],
    payload_aad: &[u8],
    bucket: &mut ScrubVecGuard,
) -> Result<[u8; AEAD_TAG_BYTES], SealCryptoReject> {
    if *payload_nonce == [0u8; 24] {
        return Err(SealCryptoReject::Crypto(CryptoError::InvalidNonce));
    }
    let mut tag = [0u8; AEAD_TAG_BYTES];
    let tag_len = match aead.seal_in_place(
        AeadScheme::XChaCha20Poly1305,
        dek.as_bytes(),
        payload_nonce,
        payload_aad,
        bucket,
        &mut tag,
    ) {
        Ok(len) => len,
        Err(e) => {
            scrub_bytes(bucket);
            return Err(SealCryptoReject::Crypto(CryptoError::from(e)));
        }
    };
    if tag_len != AEAD_TAG_BYTES {
        scrub_bytes(bucket);
        return Err(SealCryptoReject::Crypto(CryptoError::MalformedPayload));
    }
    Ok(tag)
}

/// Decrypts a padded ciphertext bucket under `dek`, `payload_nonce`, and `payload_aad`, verifies
/// `min_inner_len <= inner_len` and `4 + inner_len <= bucket.len()`, and rejects any non-zero
/// trailing padding byte fail-closed (scrubbing the plaintext buffer on any error).
pub(crate) fn open_padded_bucket_xchacha20(
    dek: &SealDek,
    aead: &dyn AeadCipherPort,
    payload_nonce: &[u8; 24],
    payload_aad: &[u8],
    bucket_ct: &[u8],
    tag: &[u8],
    min_inner_len: usize,
) -> Result<(ScrubVecGuard, usize), SealCryptoReject> {
    if *payload_nonce == [0u8; 24] || tag.len() != AEAD_TAG_BYTES || bucket_ct.len() < 4 {
        return Err(SealCryptoReject::AuthenticationFailed);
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
        return Err(SealCryptoReject::AuthenticationFailed);
    }

    let inner_len = u32::from_le_bytes([bucket[0], bucket[1], bucket[2], bucket[3]]) as usize;
    let payload_end = match 4usize.checked_add(inner_len) {
        Some(end) if inner_len >= min_inner_len && end <= bucket.len() => end,
        _ => return Err(SealCryptoReject::AuthenticationFailed),
    };
    if bucket[payload_end..].iter().any(|&b| b != 0) {
        return Err(SealCryptoReject::AuthenticationFailed);
    }
    Ok((bucket, payload_end))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::CoreCryptoError;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct SentinelScribblingAead {
        writes: AtomicUsize,
        mode: u8, // 0 = Err after scribble, 1 = Ok(99) dishonest tag_len after scribble
    }

    impl AeadCipherPort for SentinelScribblingAead {
        fn seal_in_place(
            &self,
            _scheme: AeadScheme,
            _key: &[u8],
            _nonce: &[u8],
            _aad: &[u8],
            buffer: &mut [u8],
            _tag_out: &mut [u8],
        ) -> Result<usize, CoreCryptoError> {
            buffer.fill(0xA5);
            self.writes.fetch_add(1, Ordering::SeqCst);
            if self.mode == 0 {
                Err(CoreCryptoError::AuthenticationFailed)
            } else {
                Ok(99)
            }
        }

        fn open_in_place(
            &self,
            _scheme: AeadScheme,
            _key: &[u8],
            _nonce: &[u8],
            _aad: &[u8],
            buffer: &mut [u8],
            _tag: &[u8],
        ) -> Result<(), CoreCryptoError> {
            buffer.fill(0x5A);
            self.writes.fetch_add(1, Ordering::SeqCst);
            Err(CoreCryptoError::AuthenticationFailed)
        }
    }

    #[test]
    fn dishonest_aead_scribbling_buffer_before_err_or_bad_tag_len_is_scrubbed_immediately() {
        let mut raw_dek = [0x3Cu8; 32];
        let dek = SealDek::from_bytes_zeroizing(&mut raw_dek).expect("dek");
        let nonce = [0x11u8; 24];

        for mode in [0u8, 1u8] {
            let aead = SentinelScribblingAead {
                writes: AtomicUsize::new(0),
                mode,
            };
            let mut bucket = ScrubVecGuard::new(vec![0x77u8; 64]);
            let err = seal_prepared_bucket_xchacha20(&dek, &aead, &nonce, b"aad", &mut bucket)
                .expect_err("dishonest AEAD must fail closed");
            assert!(matches!(err, SealCryptoReject::Crypto(_)));
            assert_eq!(aead.writes.load(Ordering::SeqCst), 1);
            assert!(
                bucket.iter().all(|&b| b == 0),
                "bucket must be zero-scrubbed immediately on AEAD failure (mode={mode})"
            );
        }

        let open_aead = SentinelScribblingAead {
            writes: AtomicUsize::new(0),
            mode: 0,
        };
        let err = open_padded_bucket_xchacha20(
            &dek,
            &open_aead,
            &nonce,
            b"aad",
            &[0x22u8; 64],
            &[0x33u8; 16],
            4,
        )
        .err()
        .expect("dishonest open must fail closed");
        assert_eq!(err, SealCryptoReject::AuthenticationFailed);
        assert_eq!(open_aead.writes.load(Ordering::SeqCst), 1);
    }
}
