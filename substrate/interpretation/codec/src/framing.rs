// name: substrate/interpretation/codec/src/framing.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Axiom-subordinate single cryptographic framing gate (`Unclassified x Lacuna`, `0 unsafe`,
//! `0 float`, `0 std::fs`, `0` external deps, WASM-compatible).
//!
//! Routes all seven cryptographic and integrity wire formats through one uniform four-state
//! [`liminika_liminal::Lacuna`] classifier prior to any cryptographic verification or decryption:
//! - `.lmnkp` archive entries: `integrity.lmnkhash` (`40 B`) and `signature.lmnksig` (`72 B`)
//! - `LMNK` container security sections: `0xFF01` (`40 B`) and `0xFF02` (`72 B`)
//! - Sealed AEAD frames: `LMSL` (`.lmnkl` Per-File Slot Seal, `header_bytes: u16`), `LMSR`
//!   (Level-2 replay snapshot, `header_bytes: u16` + `flags: u16`), and `LMSN` (confined folded
//!   retained node, `header_bytes: u16` + `flags: u16`)
//!
//! Classification contract:
//! - [`liminika_liminal::Lacuna::Unobserved`]: absent optional frame (permitted only when
//!   `required == false`).
//! - [`liminika_liminal::Lacuna::Interior`]: bounded, aligned, zero-reserved frame matching the
//!   active audited suite (`BLAKE3 = 1`, `Ed25519 = 1`, `XChaCha20-Poly1305 = 1`), `min_scheme`,
//!   and any pinned key scheme. Only `Interior` frames advance to cryptographic verification or
//!   decryption.
//! - [`liminika_liminal::Lacuna::Exterior`]: bounded, aligned, structurally valid unknown official
//!   future PQ band or fork-reserved band (`>= min_scheme`, no conflicting pinned key). Rejected
//!   fail-closed as an unsupported scheme rather than corruption.
//! - [`liminika_liminal::Lacuna::Undefined`]: truncated, oversized, misaligned, non-zero reserved
//!   bits, trailing bytes, scheme downgrade (`< min_scheme`), or pinned key-scheme mismatch.

use std::fmt;

pub use liminika_core::{
    AEAD_SCHEME_XCHACHA20_POLY1305, AeadCipherPort, AeadScheme, BLAKE3_DIGEST_BYTES,
    CANONICAL_SIG_TRANSCRIPT_MAX_BYTES, CoreCryptoError, DigestPort, ED25519_PUBLIC_KEY_BYTES,
    ED25519_SIGNATURE_BYTES, HASH_SCHEME_BLAKE3, HashScheme, MAX_AEAD_KEY_BYTES,
    MAX_AEAD_NONCE_BYTES, MAX_AEAD_TAG_BYTES, MAX_HASH_BYTES, MAX_PUBLIC_KEY_BYTES,
    MAX_SIGNATURE_BYTES, SIG_SCHEME_ED25519, SigScheme, SignatureVerifierPort, XCHACHA20_KEY_BYTES,
    XCHACHA20_NONCE_BYTES, XCHACHA20_TAG_BYTES, digest_canonical_container,
    digest_canonical_container_parts, encode_canonical_sig_transcript,
};
use liminika_liminal::{Clearance, Lacuna, Observed, Unclassified};

/// Fixed byte size of the canonical [`CryptoFrameHeader`] (`8 B`).
pub const CRYPTO_FRAME_HEADER_BYTES: usize = 8;

/// Active [`CryptoFrameHeader`] wire version (`1`).
pub const CRYPTO_FRAME_VERSION_V1: u8 = 1;

/// Hard upper bound on self-framed sealed AEAD outer headers (`LMSL` / `LMSR` / `LMSN`, `8,192 B`).
pub const MAX_SEAL_HEADER_BYTES: usize = 8_192;

/// Exact wire byte length of a `v1` BLAKE3 crypto frame (`8 B` header + `32 B` digest = `40 B`).
pub const BLAKE3_FRAME_BYTES: usize = CRYPTO_FRAME_HEADER_BYTES + 32;

/// Exact wire byte length of a `v1` Ed25519 crypto frame (`8 B` header + `64 B` sig = `72 B`).
#[cfg(test)]
const ED25519_FRAME_BYTES: usize = CRYPTO_FRAME_HEADER_BYTES + 64;

/// Minimum detached AEAD tag byte length accepted for structurally valid unknown future PQ
/// schemes (`16 B`).
const MIN_SEAL_TAG_BYTES: usize = 16;

/// Canonical `.lmnkp` archive entry name carrying the `8 B`-framed content hash (`40 B` BLAKE3).
pub const ARCHIVE_ENTRY_HASH: &str = "integrity.lmnkhash";

/// Canonical `.lmnkp` archive entry name carrying the `8 B`-framed signature (`72 B` Ed25519).
pub const ARCHIVE_ENTRY_SIGNATURE: &str = "signature.lmnksig";

/// Discriminator selecting hash vs. signature rules in [`classify_crypto_frame`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CryptoFrameKind {
    /// Content hash frame (`0xFF01` / `integrity.lmnkhash`, `<= MAX_HASH_BYTES`).
    Hash,
    /// Detached signature frame (`0xFF02` / `signature.lmnksig`, `<= MAX_SIGNATURE_BYTES`).
    Signature,
}

/// Canonical `8 B` self-describing cryptographic frame header shared by `integrity.lmnkhash`,
/// `signature.lmnksig`, `LMNK 0xFF01`, and `LMNK 0xFF02`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CryptoFrameHeader {
    /// Frame format version (`@0`, strictly `1`).
    pub frame_version: u8,
    /// Scheme code (`@1`: `1 = BLAKE3` for hash, `1 = Ed25519` for signature).
    pub scheme_id: u8,
    /// Reserved alignment member (`@2..4`, strictly `0`).
    pub reserved: u16,
    /// Exact byte length of the immediately following raw cryptographic payload (`@4..8`).
    pub payload_len: u32,
}

impl CryptoFrameHeader {
    /// Encodes this header into its exact canonical `8 B` little-endian wire representation.
    #[inline]
    #[must_use]
    pub const fn encode(self) -> [u8; CRYPTO_FRAME_HEADER_BYTES] {
        let res = self.reserved.to_le_bytes();
        let len = self.payload_len.to_le_bytes();
        [
            self.frame_version,
            self.scheme_id,
            res[0],
            res[1],
            len[0],
            len[1],
            len[2],
            len[3],
        ]
    }
}

/// Encodes a cryptographic digest slice into its canonical `8 + N` byte [`CryptoFrameHeader`]
/// wire frame (`40 B` for BLAKE3, up to `8 + MAX_HASH_BYTES` for PQ digests).
///
/// # Errors
/// Returns [`FramingReject::Malformed`] if `digest.len()` disagrees with `scheme.digest_len()` or
/// exceeds [`MAX_HASH_BYTES`].
pub fn encode_hash_frame(scheme: HashScheme, digest: &[u8]) -> Result<Vec<u8>, FramingReject> {
    if digest.len() != scheme.digest_len() || digest.len() > MAX_HASH_BYTES {
        return Err(FramingReject::Malformed);
    }
    let hdr = CryptoFrameHeader {
        frame_version: CRYPTO_FRAME_VERSION_V1,
        scheme_id: scheme.code(),
        reserved: 0,
        payload_len: digest.len() as u32,
    };
    let mut out = Vec::with_capacity(CRYPTO_FRAME_HEADER_BYTES + digest.len());
    out.extend_from_slice(&hdr.encode());
    out.extend_from_slice(digest);
    Ok(out)
}

/// Encodes a detached signature slice into its canonical `8 + N` byte [`CryptoFrameHeader`]
/// wire frame (`72 B` for Ed25519).
///
/// # Errors
/// Returns [`FramingReject::Malformed`] if `signature.len()` disagrees with `scheme.signature_len()`
/// or exceeds [`MAX_SIGNATURE_BYTES`].
pub fn encode_signature_frame(
    scheme: SigScheme,
    signature: &[u8],
) -> Result<Vec<u8>, FramingReject> {
    if signature.len() != scheme.signature_len() || signature.len() > MAX_SIGNATURE_BYTES {
        return Err(FramingReject::Malformed);
    }
    let hdr = CryptoFrameHeader {
        frame_version: CRYPTO_FRAME_VERSION_V1,
        scheme_id: scheme.code(),
        reserved: 0,
        payload_len: signature.len() as u32,
    };
    let mut out = Vec::with_capacity(CRYPTO_FRAME_HEADER_BYTES + signature.len());
    out.extend_from_slice(&hdr.encode());
    out.extend_from_slice(signature);
    Ok(out)
}

/// Structured fail-closed rejection produced by the single `Unclassified x Lacuna` framing gate
/// (`Copy`, zero `String`, audited under `EA-04-1`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FramingReject {
    /// Required frame was absent (`Lacuna::Unobserved` promoted to required rejection).
    MissingRequired,
    /// Truncated, oversized, misaligned, non-zero reserved bits, trailing bytes, or zero scheme
    /// (`Lacuna::Undefined`).
    Malformed,
    /// Unsupported outer format version on `LMSL`, `LMSR`, or `LMSN` (`Lacuna::Undefined`).
    UnsupportedVersion(u16),
    /// Wire scheme fell below the caller's `min_scheme` floor (`Lacuna::Undefined`).
    SchemeDowngrade {
        /// Minimum acceptable scheme identifier configured by caller policy.
        min_required: u16,
        /// Lower scheme identifier observed on the wire.
        found: u16,
    },
    /// Wire scheme disagreed with the caller's pinned key scheme before crypto verification
    /// (`Lacuna::Undefined`).
    KeySchemeMismatch {
        /// Scheme identifier pinned on the trusted verifying key.
        expected: u8,
        /// Different scheme identifier observed in the untrusted frame.
        found: u8,
    },
    /// Structurally sound bounded frame in an unknown official future PQ or fork band
    /// (`Lacuna::Exterior`, cleanly separated from corruption).
    UnsupportedScheme(u16),
}

impl FramingReject {
    /// Returns the four-state [`Lacuna`] classification corresponding to this rejection.
    #[inline(always)]
    #[must_use]
    pub const fn lacuna(self) -> Lacuna {
        match self {
            Self::MissingRequired => Lacuna::Unobserved,
            Self::UnsupportedScheme(_) => Lacuna::Exterior,
            Self::Malformed
            | Self::UnsupportedVersion(_)
            | Self::SchemeDowngrade { .. }
            | Self::KeySchemeMismatch { .. } => Lacuna::Undefined,
        }
    }
}

impl fmt::Display for FramingReject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::MissingRequired => f.write_str("required cryptographic frame is absent"),
            Self::Malformed => f.write_str("malformed cryptographic or sealed frame"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported frame format version {v}"),
            Self::SchemeDowngrade {
                min_required,
                found,
            } => write!(
                f,
                "cryptographic scheme downgrade rejected: found {found} < min {min_required}"
            ),
            Self::KeySchemeMismatch { expected, found } => write!(
                f,
                "frame scheme {found} disagrees with pinned verifying key scheme {expected}"
            ),
            Self::UnsupportedScheme(s) => {
                write!(f, "unsupported future or fork cryptographic scheme {s}")
            }
        }
    }
}

impl std::error::Error for FramingReject {}

/// Caller policy passed into [`classify_crypto_frame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CryptoFramePolicy {
    /// Hash vs. signature framing rules.
    pub kind: CryptoFrameKind,
    /// Minimum acceptable `scheme_id` (`>= 1`).
    pub min_scheme: u8,
    /// Optional pinned verifying-key `scheme_id` enforced strictly prior to crypto verification.
    pub pinned_scheme: Option<u8>,
    /// When `true`, absence fails closed with [`FramingReject::MissingRequired`].
    pub required: bool,
}

/// Validated `Lacuna::Interior` cryptographic frame slice unlocked via `Clearance<Observed, _>`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidatedCryptoFrame<'a> {
    /// Authenticated `8 B` frame header.
    pub header: CryptoFrameHeader,
    /// Exact cryptographic payload slice (`32 B` BLAKE3 or `64 B` Ed25519).
    pub payload: &'a [u8],
}

/// Successful classification output of [`classify_crypto_frame`].
#[non_exhaustive]
#[derive(Debug)]
pub enum CryptoFrameOutcome<'a> {
    /// Optional frame was absent (`Lacuna::Unobserved`).
    Unobserved,
    /// Frame satisfied `Lacuna::Interior` and is authorized to enter cryptographic verification.
    Interior(Clearance<Observed, ValidatedCryptoFrame<'a>>),
}

enum CryptoInspect {
    Interior(CryptoFrameHeader),
    Exterior(u16),
    Undefined(FramingReject),
}

fn inspect_crypto_bytes(raw: &[u8], policy: CryptoFramePolicy) -> CryptoInspect {
    let max_payload = match policy.kind {
        CryptoFrameKind::Hash => MAX_HASH_BYTES,
        CryptoFrameKind::Signature => MAX_SIGNATURE_BYTES,
    };
    if raw.len() < CRYPTO_FRAME_HEADER_BYTES || raw.len() > CRYPTO_FRAME_HEADER_BYTES + max_payload
    {
        return CryptoInspect::Undefined(FramingReject::Malformed);
    }
    let frame_version = raw[0];
    let scheme_id = raw[1];
    let reserved = u16::from_le_bytes([raw[2], raw[3]]);
    let payload_len = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if frame_version != CRYPTO_FRAME_VERSION_V1 {
        return CryptoInspect::Undefined(FramingReject::UnsupportedVersion(u16::from(
            frame_version,
        )));
    }
    if reserved != 0 || scheme_id == 0 {
        return CryptoInspect::Undefined(FramingReject::Malformed);
    }
    let payload_usize = payload_len as usize;
    if payload_usize == 0
        || payload_usize > max_payload
        || CRYPTO_FRAME_HEADER_BYTES.checked_add(payload_usize) != Some(raw.len())
    {
        return CryptoInspect::Undefined(FramingReject::Malformed);
    }
    if scheme_id < policy.min_scheme {
        return CryptoInspect::Undefined(FramingReject::SchemeDowngrade {
            min_required: u16::from(policy.min_scheme),
            found: u16::from(scheme_id),
        });
    }
    if let Some(expected) = policy.pinned_scheme
        && scheme_id != expected
    {
        return CryptoInspect::Undefined(FramingReject::KeySchemeMismatch {
            expected,
            found: scheme_id,
        });
    }
    let active_expected_len = match policy.kind {
        CryptoFrameKind::Hash => HashScheme::from_code(scheme_id).map(HashScheme::digest_len),
        CryptoFrameKind::Signature => SigScheme::from_code(scheme_id).map(SigScheme::signature_len),
    };
    match active_expected_len {
        Some(expected_len) => {
            if payload_usize != expected_len {
                return CryptoInspect::Undefined(FramingReject::Malformed);
            }
            CryptoInspect::Interior(CryptoFrameHeader {
                frame_version,
                scheme_id,
                reserved,
                payload_len,
            })
        }
        None => CryptoInspect::Exterior(u16::from(scheme_id)),
    }
}

/// Classifies an optional untrusted `Unclassified<&[u8]>` hash or signature frame through the
/// four-state `Lacuna` gate.
///
/// Only `Lacuna::Interior` yields `Ok(CryptoFrameOutcome::Interior(Clearance<Observed, _>))`.
/// `Lacuna::Exterior` (valid future PQ or fork band) fails closed with
/// [`FramingReject::UnsupportedScheme`], and `Lacuna::Undefined` fails closed with the exact
/// structural/downgrade/key-mismatch reason.
///
/// # Errors
/// Returns [`FramingReject`] whenever the frame is missing (when required), `Exterior`, or
/// `Undefined`.
pub fn classify_crypto_frame<'a>(
    raw: Option<Unclassified<&'a [u8]>>,
    policy: CryptoFramePolicy,
) -> Result<CryptoFrameOutcome<'a>, FramingReject> {
    let Some(unclassified) = raw else {
        return if policy.required {
            Err(FramingReject::MissingRequired)
        } else {
            Ok(CryptoFrameOutcome::Unobserved)
        };
    };

    let mut verdict: Option<CryptoInspect> = None;
    let classified = unclassified.classify_with(|bytes| {
        let inspected = inspect_crypto_bytes(bytes, policy);
        let lac = match inspected {
            CryptoInspect::Interior(_) => Lacuna::Interior,
            CryptoInspect::Exterior(_) => Lacuna::Exterior,
            CryptoInspect::Undefined(_) => Lacuna::Undefined,
        };
        verdict = Some(inspected);
        lac
    });

    match (classified, verdict) {
        (Ok(obs), Some(CryptoInspect::Interior(header))) => {
            let bytes = obs.into_inner();
            let frame = ValidatedCryptoFrame {
                header,
                payload: &bytes[CRYPTO_FRAME_HEADER_BYTES..],
            };
            match Unclassified::new(frame).classify(Lacuna::Interior) {
                Ok(validated) => Ok(CryptoFrameOutcome::Interior(validated)),
                Err(_) => Err(FramingReject::Malformed),
            }
        }
        (Ok(_), Some(CryptoInspect::Exterior(scheme))) => {
            Err(FramingReject::UnsupportedScheme(scheme))
        }
        (_, Some(CryptoInspect::Undefined(reject))) => Err(reject),
        _ => Err(FramingReject::Malformed),
    }
}

/// Caller policy for self-framed AEAD seals (`LMSL`, `LMSR`, and `LMSN`) passed to
/// [`classify_seal_frame`].
///
/// All three formats share an identical canonical first 16-byte wire prefix:
/// - `@0..4`: `magic`
/// - `@4..6`: `format_version: u16`
/// - `@6..8`: `seal_scheme_id: u16`
/// - `@8..10`: `header_bytes: u16` (`% 8 == 0`, `16..=MAX_SEAL_HEADER_BYTES`)
/// - `@10..12`: flags / slot-metadata member (enforced `== 0` when `require_zero_flags == true`)
/// - `@12..16`: `bucket_len: u32`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SealFramePolicy {
    /// Expected 4-byte outer seal tag (`b"LMSL"`, `b"LMSR"`, or `b"LMSN"`).
    pub magic: [u8; 4],
    /// Expected `format_version: u16` at `@4..6` (`1`).
    pub expected_version: u16,
    /// Active fixed-header `seal_scheme_id: u16` at `@6..8` (`1 = XChaCha20-Poly1305`).
    pub active_scheme: u16,
    /// Exact outer header byte length required for `active_scheme` (`224` for `LMSL`, `160` for
    /// `LMSR` and `LMSN`).
    pub active_header_bytes: usize,
    /// Optional active variable-length opaque-wrap scheme (`Some(2)`).
    pub opaque_wrap_scheme: Option<u16>,
    /// Minimum aligned outer header byte length required for `opaque_wrap_scheme` (`96 B`).
    pub opaque_wrap_min_header_bytes: usize,
    /// When `true`, enforces `@10..12` (`flags: u16`) strictly equal to `0` (`LMSR` / `LMSN`).
    pub require_zero_flags: bool,
    /// Minimum acceptable `seal_scheme_id` enforced before scheme support check.
    pub min_seal_scheme: u16,
    /// Mandatory ciphertext bucket alignment granularity (`4,096 B`).
    pub bucket_alignment: usize,
    /// Hard upper bound on ciphertext bucket bytes (`64 MiB` for `LMSL`, `4 MiB` for `LMSR`/`LMSN`).
    pub max_bucket_bytes: usize,
    /// Detached AEAD authentication tag byte length for active schemes (`16 B`).
    pub tag_bytes: usize,
}

impl SealFramePolicy {
    /// Canonical `LMSL` framing policy covering fixed scheme `1` and variable-length opaque-wrap
    /// scheme `2` under `min_seal_scheme`.
    #[must_use]
    pub const fn for_lmsl(min_seal_scheme: u16) -> Self {
        Self {
            magic: crate::seal::LMSL_MAGIC,
            expected_version: crate::seal::LMSL_FORMAT_VERSION_V1,
            active_scheme: crate::seal::SEAL_SCHEME_XCHACHA20_POLY1305,
            active_header_bytes: crate::seal::LMSL_HEADER_BYTES,
            opaque_wrap_scheme: Some(crate::key_wrap::SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305),
            opaque_wrap_min_header_bytes: crate::key_wrap::OPAQUE_WRAP_MIN_HEADER_BYTES,
            require_zero_flags: false,
            min_seal_scheme,
            bucket_alignment: crate::seal::LMSL_BUCKET_ALIGNMENT,
            max_bucket_bytes: crate::seal::LMSL_MAX_BUCKET_BYTES,
            tag_bytes: crate::seal::LMSL_TAG_BYTES,
        }
    }

    /// Canonical `LMSR` framing policy covering fixed scheme `1` and variable-length opaque-wrap
    /// scheme `2` under `min_seal_scheme`.
    #[must_use]
    pub const fn for_lmsr(min_seal_scheme: u16) -> Self {
        Self {
            magic: crate::replay_codec::LMSR_MAGIC,
            expected_version: crate::replay_codec::LMSR_FORMAT_VERSION_V1,
            active_scheme: crate::replay_codec::LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
            active_header_bytes: crate::replay_codec::LMSR_HEADER_BYTES,
            opaque_wrap_scheme: Some(crate::key_wrap::SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305),
            opaque_wrap_min_header_bytes: crate::key_wrap::OPAQUE_WRAP_MIN_HEADER_BYTES,
            require_zero_flags: true,
            min_seal_scheme,
            bucket_alignment: crate::replay_codec::LMSR_BUCKET_ALIGNMENT,
            max_bucket_bytes: crate::replay_codec::LMSR_MAX_BUCKET_BYTES,
            tag_bytes: crate::replay_codec::LMSR_TAG_BYTES,
        }
    }

    /// Canonical `LMSN` framing policy covering fixed scheme `1` and variable-length opaque-wrap
    /// scheme `2` under `min_seal_scheme`.
    #[must_use]
    pub const fn for_lmsn(min_seal_scheme: u16) -> Self {
        Self {
            magic: crate::retained_seal::LMSN_MAGIC,
            expected_version: crate::retained_seal::LMSN_FORMAT_VERSION_V1,
            active_scheme: crate::retained_seal::LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
            active_header_bytes: crate::retained_seal::LMSN_HEADER_BYTES,
            opaque_wrap_scheme: Some(crate::key_wrap::SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305),
            opaque_wrap_min_header_bytes: crate::key_wrap::OPAQUE_WRAP_MIN_HEADER_BYTES,
            require_zero_flags: true,
            min_seal_scheme,
            bucket_alignment: crate::retained_seal::LMSN_BUCKET_ALIGNMENT,
            max_bucket_bytes: crate::retained_seal::LMSN_MAX_BUCKET_BYTES,
            tag_bytes: crate::retained_seal::LMSN_TAG_BYTES,
        }
    }
}

/// Validated `Lacuna::Interior` self-framed AEAD frame slices unlocked via
/// `Clearance<Observed, _>`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidatedSealFrame<'a> {
    /// Verified `format_version` (`1`).
    pub format_version: u16,
    /// Verified active `seal_scheme_id` (`1`).
    pub seal_scheme_id: u16,
    /// Verified self-framed `header_bytes` (`224` for `LMSL`, `160` for `LMSR`/`LMSN`).
    pub header_bytes: u16,
    /// Verified aligned ciphertext `bucket_len`.
    pub bucket_len: u32,
    /// Exact plaintext header slice (`&raw[..header_bytes]`).
    pub header: &'a [u8],
    /// Exact ciphertext bucket slice (`&raw[header_bytes..header_bytes + bucket_len]`).
    pub bucket: &'a [u8],
    /// Exact detached authentication tag slice (`&raw[header_bytes + bucket_len..]`).
    pub tag: &'a [u8],
}

enum SealInspect {
    Interior {
        format_version: u16,
        seal_scheme_id: u16,
        header_bytes: u16,
        bucket_len: u32,
    },
    Exterior(u16),
    Undefined(FramingReject),
}

fn inspect_seal_bytes(raw: &[u8], policy: SealFramePolicy) -> SealInspect {
    if raw.len() < 16 || raw[0..4] != policy.magic || policy.bucket_alignment == 0 {
        return SealInspect::Undefined(FramingReject::Malformed);
    }
    let format_version = u16::from_le_bytes([raw[4], raw[5]]);
    if format_version != policy.expected_version {
        return SealInspect::Undefined(FramingReject::UnsupportedVersion(format_version));
    }
    let seal_scheme_id = u16::from_le_bytes([raw[6], raw[7]]);
    if seal_scheme_id == 0 {
        return SealInspect::Undefined(FramingReject::Malformed);
    }
    if seal_scheme_id < policy.min_seal_scheme {
        return SealInspect::Undefined(FramingReject::SchemeDowngrade {
            min_required: policy.min_seal_scheme,
            found: seal_scheme_id,
        });
    }
    let header_bytes = u16::from_le_bytes([raw[8], raw[9]]);
    let header_usize = usize::from(header_bytes);
    if !(16..=MAX_SEAL_HEADER_BYTES).contains(&header_usize)
        || !header_usize.is_multiple_of(8)
        || raw.len() < header_usize
    {
        return SealInspect::Undefined(FramingReject::Malformed);
    }
    if policy.require_zero_flags {
        let flags = u16::from_le_bytes([raw[10], raw[11]]);
        if flags != 0 {
            return SealInspect::Undefined(FramingReject::Malformed);
        }
    }
    let bucket_len = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
    let bucket_usize = bucket_len as usize;
    if bucket_usize < policy.bucket_alignment
        || !bucket_usize.is_multiple_of(policy.bucket_alignment)
        || bucket_usize > policy.max_bucket_bytes
    {
        return SealInspect::Undefined(FramingReject::Malformed);
    }
    let Some(payload_end) = header_usize.checked_add(bucket_usize) else {
        return SealInspect::Undefined(FramingReject::Malformed);
    };
    let Some(observed_tag_len) = raw.len().checked_sub(payload_end) else {
        return SealInspect::Undefined(FramingReject::Malformed);
    };
    if !(MIN_SEAL_TAG_BYTES..=MAX_AEAD_TAG_BYTES).contains(&observed_tag_len) {
        return SealInspect::Undefined(FramingReject::Malformed);
    }
    // Classify unknown future PQ or fork-band AEAD schemes as `Lacuna::Exterior` strictly BEFORE
    // checking active-scheme `header_bytes` and `tag_bytes` (`16 B`) so PQ schemes with 32 B / 64 B
    // authentication tags are never misclassified as `Malformed (Undefined)`.
    if seal_scheme_id == policy.active_scheme {
        if header_usize != policy.active_header_bytes || observed_tag_len != policy.tag_bytes {
            return SealInspect::Undefined(FramingReject::Malformed);
        }
    } else if policy.opaque_wrap_scheme == Some(seal_scheme_id) {
        if header_usize < policy.opaque_wrap_min_header_bytes
            || observed_tag_len != policy.tag_bytes
        {
            return SealInspect::Undefined(FramingReject::Malformed);
        }
    } else {
        return SealInspect::Exterior(seal_scheme_id);
    }
    SealInspect::Interior {
        format_version,
        seal_scheme_id,
        header_bytes,
        bucket_len,
    }
}

/// Classifies an untrusted `Unclassified<&[u8]>` sealed AEAD frame (`LMSL`, `LMSR`, or `LMSN`) through
/// the four-state `Lacuna` gate.
///
/// Only `Lacuna::Interior` yields `Ok(Clearance<Observed, ValidatedSealFrame<'a>>)` eligible for
/// DEK unwrap and AEAD decryption. Unknown future official PQ (`2..=0x7FFF`) and fork-reserved
/// (`0x8000..=0xFFFF`) frames with valid bounded `header_bytes` and bucket framing classify as
/// `Lacuna::Exterior` and fail closed with [`FramingReject::UnsupportedScheme`].
///
/// # Errors
/// Returns [`FramingReject`] whenever the frame is `Exterior` or `Undefined`.
pub fn classify_seal_frame<'a>(
    raw: Unclassified<&'a [u8]>,
    policy: SealFramePolicy,
) -> Result<Clearance<Observed, ValidatedSealFrame<'a>>, FramingReject> {
    let mut verdict: Option<SealInspect> = None;
    let classified = raw.classify_with(|bytes| {
        let inspected = inspect_seal_bytes(bytes, policy);
        let lac = match inspected {
            SealInspect::Interior { .. } => Lacuna::Interior,
            SealInspect::Exterior(_) => Lacuna::Exterior,
            SealInspect::Undefined(_) => Lacuna::Undefined,
        };
        verdict = Some(inspected);
        lac
    });

    match (classified, verdict) {
        (
            Ok(obs),
            Some(SealInspect::Interior {
                format_version,
                seal_scheme_id,
                header_bytes,
                bucket_len,
            }),
        ) => {
            let bytes = obs.into_inner();
            let hb = usize::from(header_bytes);
            let bl = bucket_len as usize;
            let frame = ValidatedSealFrame {
                format_version,
                seal_scheme_id,
                header_bytes,
                bucket_len,
                header: &bytes[..hb],
                bucket: &bytes[hb..hb + bl],
                tag: &bytes[hb + bl..],
            };
            Unclassified::new(frame)
                .classify(Lacuna::Interior)
                .map_err(|_| FramingReject::Malformed)
        }
        (Ok(_), Some(SealInspect::Exterior(scheme))) => {
            Err(FramingReject::UnsupportedScheme(scheme))
        }
        (_, Some(SealInspect::Undefined(reject))) => Err(reject),
        _ => Err(FramingReject::Malformed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crypto_frame_gate_classifies_all_four_lacuna_states() {
        let digest = [0x42u8; 32];
        let frame = encode_hash_frame(HashScheme::Blake3, &digest).expect("hash frame");
        assert_eq!(frame.len(), BLAKE3_FRAME_BYTES);
        assert_eq!(
            encode_hash_frame(HashScheme::Blake3, &[0x42u8; 16]).unwrap_err(),
            FramingReject::Malformed
        );

        let opt_policy = CryptoFramePolicy {
            kind: CryptoFrameKind::Hash,
            min_scheme: HASH_SCHEME_BLAKE3,
            pinned_scheme: None,
            required: false,
        };
        // 1. Unobserved (optional absent) vs MissingRequired (required absent).
        assert!(matches!(
            classify_crypto_frame(None, opt_policy),
            Ok(CryptoFrameOutcome::Unobserved)
        ));
        let req_policy = CryptoFramePolicy {
            required: true,
            ..opt_policy
        };
        let miss = classify_crypto_frame(None, req_policy).unwrap_err();
        assert_eq!(miss, FramingReject::MissingRequired);
        assert_eq!(miss.lacuna(), Lacuna::Unobserved);

        // 2. Interior (valid active BLAKE3 frame).
        match classify_crypto_frame(Some(Unclassified::new(&frame)), req_policy).expect("interior")
        {
            CryptoFrameOutcome::Interior(obs) => {
                let inner = obs.into_inner();
                assert_eq!(inner.header.scheme_id, HASH_SCHEME_BLAKE3);
                assert_eq!(inner.payload, &digest);
            }
            CryptoFrameOutcome::Unobserved => panic!("expected Interior"),
        }

        // 3. Exterior (bounded future official scheme 2 and fork band 0x81).
        for ext_scheme in [2u8, 0x81u8] {
            let mut ext = vec![0u8; CRYPTO_FRAME_HEADER_BYTES + 64];
            let hdr = CryptoFrameHeader {
                frame_version: CRYPTO_FRAME_VERSION_V1,
                scheme_id: ext_scheme,
                reserved: 0,
                payload_len: 64,
            };
            ext[..8].copy_from_slice(&hdr.encode());
            let err = classify_crypto_frame(Some(Unclassified::new(&ext)), req_policy).unwrap_err();
            assert_eq!(err, FramingReject::UnsupportedScheme(u16::from(ext_scheme)));
            assert_eq!(err.lacuna(), Lacuna::Exterior);
        }

        // 4. Undefined: downgrade, pinned key mismatch, non-zero reserved, trailing bytes, OOM cap.
        let downgrade_policy = CryptoFramePolicy {
            min_scheme: 2,
            ..req_policy
        };
        let dg =
            classify_crypto_frame(Some(Unclassified::new(&frame)), downgrade_policy).unwrap_err();
        assert_eq!(
            dg,
            FramingReject::SchemeDowngrade {
                min_required: 2,
                found: 1
            }
        );
        assert_eq!(dg.lacuna(), Lacuna::Undefined);

        let sig_bytes = [0xABu8; 64];
        let sig_frame = encode_signature_frame(SigScheme::Ed25519, &sig_bytes).expect("sig frame");
        assert_eq!(sig_frame.len(), ED25519_FRAME_BYTES);
        let mut fork_sig = vec![0u8; 8 + 96];
        fork_sig[..8].copy_from_slice(
            &CryptoFrameHeader {
                frame_version: 1,
                scheme_id: 0x81,
                reserved: 0,
                payload_len: 96,
            }
            .encode(),
        );
        let pinned_sig_policy = CryptoFramePolicy {
            kind: CryptoFrameKind::Signature,
            min_scheme: SIG_SCHEME_ED25519,
            pinned_scheme: Some(SIG_SCHEME_ED25519),
            required: true,
        };
        let km = classify_crypto_frame(Some(Unclassified::new(&fork_sig)), pinned_sig_policy)
            .unwrap_err();
        assert_eq!(
            km,
            FramingReject::KeySchemeMismatch {
                expected: 1,
                found: 0x81
            }
        );
        assert_eq!(km.lacuna(), Lacuna::Undefined);

        let mut bad_ver = frame.clone();
        bad_ver[0] = 2;
        let uv = classify_crypto_frame(Some(Unclassified::new(&bad_ver)), req_policy).unwrap_err();
        assert_eq!(uv, FramingReject::UnsupportedVersion(2));
        assert_eq!(uv.lacuna(), Lacuna::Undefined);

        let mut trailing = frame.clone();
        trailing.push(0x00);
        assert_eq!(
            classify_crypto_frame(Some(Unclassified::new(&trailing)), req_policy).unwrap_err(),
            FramingReject::Malformed
        );

        let mut bad_res = frame;
        bad_res[2] = 1;
        assert_eq!(
            classify_crypto_frame(Some(Unclassified::new(&bad_res)), req_policy).unwrap_err(),
            FramingReject::Malformed
        );

        let oversized = vec![0u8; CRYPTO_FRAME_HEADER_BYTES + MAX_HASH_BYTES + 1];
        assert_eq!(
            classify_crypto_frame(Some(Unclassified::new(&oversized)), req_policy).unwrap_err(),
            FramingReject::Malformed
        );
    }

    #[test]
    fn seal_frame_gate_separates_future_pq_exterior_from_undefined_and_downgrade() {
        let policy = SealFramePolicy::for_lmsr(1);

        // Future PQ expanded header (scheme 3) with 16 B, 32 B, and 64 B tags -> Exterior.
        for pq_tag_len in [16usize, 32, MAX_AEAD_TAG_BYTES] {
            let mut future_pq = vec![0u8; 2048 + 4096 + pq_tag_len];
            future_pq[0..4].copy_from_slice(b"LMSR");
            future_pq[4..6].copy_from_slice(&1u16.to_le_bytes());
            future_pq[6..8].copy_from_slice(&3u16.to_le_bytes());
            future_pq[8..10].copy_from_slice(&2048u16.to_le_bytes());
            future_pq[12..16].copy_from_slice(&4096u32.to_le_bytes());
            let pq_err = classify_seal_frame(Unclassified::new(&future_pq), policy).unwrap_err();
            assert_eq!(pq_err, FramingReject::UnsupportedScheme(3));
            assert_eq!(pq_err.lacuna(), Lacuna::Exterior);

            // Fork band 0x8001 -> Exterior.
            future_pq[6..8].copy_from_slice(&0x8001u16.to_le_bytes());
            let fork_err = classify_seal_frame(Unclassified::new(&future_pq), policy).unwrap_err();
            assert_eq!(fork_err, FramingReject::UnsupportedScheme(0x8001));
            assert_eq!(fork_err.lacuna(), Lacuna::Exterior);
        }

        // Future PQ with zero tag or oversized tag (> MAX_AEAD_TAG_BYTES) -> Undefined Malformed.
        for bad_tag_len in [0usize, 15, MAX_AEAD_TAG_BYTES + 1] {
            let mut bad_pq = vec![0u8; 2048 + 4096 + bad_tag_len];
            bad_pq[0..4].copy_from_slice(b"LMSR");
            bad_pq[4..6].copy_from_slice(&1u16.to_le_bytes());
            bad_pq[6..8].copy_from_slice(&3u16.to_le_bytes());
            bad_pq[8..10].copy_from_slice(&2048u16.to_le_bytes());
            bad_pq[12..16].copy_from_slice(&4096u32.to_le_bytes());
            let err = classify_seal_frame(Unclassified::new(&bad_pq), policy).unwrap_err();
            assert_eq!(err, FramingReject::Malformed);
            assert_eq!(err.lacuna(), Lacuna::Undefined);
        }

        // Unaligned header_bytes (2050 % 8 != 0) -> Undefined Malformed.
        let mut unaligned = vec![0u8; 2050 + 4096 + 16];
        unaligned[0..4].copy_from_slice(b"LMSR");
        unaligned[4..6].copy_from_slice(&1u16.to_le_bytes());
        unaligned[6..8].copy_from_slice(&3u16.to_le_bytes());
        unaligned[8..10].copy_from_slice(&2050u16.to_le_bytes());
        unaligned[12..16].copy_from_slice(&4096u32.to_le_bytes());
        assert_eq!(
            classify_seal_frame(Unclassified::new(&unaligned), policy).unwrap_err(),
            FramingReject::Malformed
        );

        // Active scheme 2 (variable-length opaque wrap) accepts aligned header >= 96 B with 16 B tag.
        let mut scheme2 = vec![0u8; 240 + 4096 + 16];
        scheme2[0..4].copy_from_slice(b"LMSR");
        scheme2[4..6].copy_from_slice(&1u16.to_le_bytes());
        scheme2[6..8].copy_from_slice(&2u16.to_le_bytes());
        scheme2[8..10].copy_from_slice(&240u16.to_le_bytes());
        scheme2[12..16].copy_from_slice(&4096u32.to_le_bytes());
        let s2_frame = classify_seal_frame(Unclassified::new(&scheme2), policy)
            .expect("scheme 2 interior")
            .into_inner();
        assert_eq!(s2_frame.seal_scheme_id, 2);
        assert_eq!(s2_frame.header.len(), 240);

        // Scheme 2 with undersized header (< 96 B) or 32 B tag fails closed as Malformed.
        let mut s2_short = vec![0u8; 88 + 4096 + 16];
        s2_short[0..4].copy_from_slice(b"LMSR");
        s2_short[4..6].copy_from_slice(&1u16.to_le_bytes());
        s2_short[6..8].copy_from_slice(&2u16.to_le_bytes());
        s2_short[8..10].copy_from_slice(&88u16.to_le_bytes());
        s2_short[12..16].copy_from_slice(&4096u32.to_le_bytes());
        assert_eq!(
            classify_seal_frame(Unclassified::new(&s2_short), policy).unwrap_err(),
            FramingReject::Malformed
        );
        let mut s2_bad_tag = vec![0u8; 240 + 4096 + 32];
        s2_bad_tag[..16].copy_from_slice(&scheme2[..16]);
        assert_eq!(
            classify_seal_frame(Unclassified::new(&s2_bad_tag), policy).unwrap_err(),
            FramingReject::Malformed
        );

        // Downgrade (min_seal_scheme = 2, found = 1) -> Undefined SchemeDowngrade.
        let mut active = vec![0u8; 160 + 4096 + 16];
        active[0..4].copy_from_slice(b"LMSR");
        active[4..6].copy_from_slice(&1u16.to_le_bytes());
        active[6..8].copy_from_slice(&1u16.to_le_bytes());
        active[8..10].copy_from_slice(&160u16.to_le_bytes());
        active[12..16].copy_from_slice(&4096u32.to_le_bytes());
        let dg_err = classify_seal_frame(
            Unclassified::new(&active),
            SealFramePolicy {
                min_seal_scheme: 2,
                ..policy
            },
        )
        .unwrap_err();
        assert_eq!(
            dg_err,
            FramingReject::SchemeDowngrade {
                min_required: 2,
                found: 1
            }
        );
        assert_eq!(dg_err.lacuna(), Lacuna::Undefined);

        // Active Interior passes with exact slices.
        let obs = classify_seal_frame(Unclassified::new(&active), policy).expect("interior");
        let frame = obs.into_inner();
        assert_eq!(frame.header.len(), 160);
        assert_eq!(frame.bucket.len(), 4096);
        assert_eq!(frame.tag.len(), 16);

        // Active scheme with 32 B tag (wrong for scheme 1) fails closed as Malformed.
        let mut active_bad_tag = vec![0u8; 160 + 4096 + 32];
        active_bad_tag[..16].copy_from_slice(&active[..16]);
        assert_eq!(
            classify_seal_frame(Unclassified::new(&active_bad_tag), policy).unwrap_err(),
            FramingReject::Malformed
        );

        // Non-zero flags when require_zero_flags is true and zero bucket alignment fail closed.
        let mut bad_flags = active.clone();
        bad_flags[10] = 1;
        assert_eq!(
            classify_seal_frame(Unclassified::new(&bad_flags), policy).unwrap_err(),
            FramingReject::Malformed
        );
        assert_eq!(
            classify_seal_frame(
                Unclassified::new(&active),
                SealFramePolicy {
                    bucket_alignment: 0,
                    ..policy
                },
            )
            .unwrap_err(),
            FramingReject::Malformed
        );
    }
}
