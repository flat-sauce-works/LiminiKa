// name: substrate/interpretation/codec/src/retained_seal.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Orthogonal `LMSN` two-tier DEK-wrap AEAD sealed frame and opaque record codec for confined
//! `4^d` folded retained nodes (`0 unsafe`, `0 float`, `0 std::fs`, `0` external deps,
//! WASM-compatible).
//!
//! Strictly orthogonal to both Per-File Slot Seal (`LMSL`) and Level-2 replay snapshots (`LMSR`):
//! - Independent 4-byte format tag `b"LMSN"` sharing the canonical `16 B` self-framed prefix
//!   governed by [`crate::framing::classify_seal_frame`].
//! - Dual spatial and domain AAD binding (`space_binding_blake3` + `domain_tag: u64`) under
//!   disjoint domain separators (`LMNK-V1-RETAINED-KW\0` and `LMNK-V1-RETAINED-PAYLOAD\0`).
//! - Move-only, redacted, full-capacity `Drop`-scrubbing [`ConfinedRetainedNode`] (`EA-04`).
//!
//! ```compile_fail,E0599
//! use liminika_codec::ConfinedRetainedNode;
//!
//! fn cannot_clone(node: ConfinedRetainedNode) {
//!     let _ = node.clone();
//! }
//! ```

use std::fmt;

use liminika_core::{BLAKE3_DIGEST_BYTES, HashScheme};
use liminika_liminal::{Lacuna, Unclassified};

use crate::aead_seal::{
    AEAD_TAG_BYTES, ParsedWrapEntries, SealCryptoReject, SealDek, active_port_seal_scheme,
    build_variable_payload_aad, compute_padded_bucket_len, encode_single_wrap_header,
    generate_nonzero_nonce_24, open_padded_bucket_xchacha20, parse_single_wrap_envelope,
    parse_single_wrap_tail, seal_prepared_bucket_xchacha20, unwrap_single_dek_from_envelope,
};
use crate::base_artifact::BaseArtifactError;
use crate::framing::{
    AeadCipherPort, DigestPort, FramingReject, MAX_SEAL_HEADER_BYTES, SealFramePolicy,
    classify_seal_frame,
};
use crate::key_wrap::{
    DekWrapContext, DekWrapError, DekWrapPort, SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305,
};
use crate::path_policy::PathGuardError;
use crate::ports::{CryptoError, StorageError, TempNonceSource, ct_eq_32};
use crate::state_store::{ScrubVecGuard, scrub_bytes, scrub_slot_in_place, scrub_vec_capacity};

/// Independent 4-byte format tag for confined folded retained nodes (`b"LMSN"`), strictly
/// disjoint from `LMSL` and `LMSR`.
pub const LMSN_MAGIC: [u8; 4] = *b"LMSN";
/// Active `LMSN` outer seal format version (`1`).
pub const LMSN_FORMAT_VERSION_V1: u16 = 1;
/// Active `LMSN` AEAD seal scheme (`1 = XChaCha20-Poly1305`).
pub const LMSN_SEAL_SCHEME_XCHACHA20_POLY1305: u16 = 1;
/// Exact wire byte size of the naturally 8-byte-aligned `LMSN` plaintext header (`160 B`).
pub const LMSN_HEADER_BYTES: usize = 160;
/// Detached Poly1305 authentication tag byte length (`16 B`).
pub const LMSN_TAG_BYTES: usize = AEAD_TAG_BYTES;
/// Fixed 4 KiB payload bucket alignment granularity (`4,096 B`).
pub const LMSN_BUCKET_ALIGNMENT: usize = 4_096;
/// Hard ceiling on `LMSN` ciphertext bucket bytes (`4 MiB`).
pub const LMSN_MAX_BUCKET_BYTES: usize = 4 * 1024 * 1024;
/// Hard ceiling on total `LMSN` sealed frame bytes (`8,192 B` max header + `4 MiB` + `16 B`).
pub const LMSN_MAX_SEAL_BYTES: u64 =
    (MAX_SEAL_HEADER_BYTES + LMSN_MAX_BUCKET_BYTES + LMSN_TAG_BYTES) as u64;
/// Active inner retained node payload schema version (`1`).
pub const LMSN_INNER_SCHEMA_V1: u16 = 1;
/// Fixed inner header bytes inside an `LMSN` plaintext payload (`40 B`, `align(8)`).
pub const LMSN_INNER_HEADER_BYTES: usize = 40;
/// Fixed per-record metadata header bytes in opaque record streams (`72 B`, `align(8)`).
pub const RETAINED_RECORD_HEADER_BYTES: usize = 72;
/// Maximum opaque records permitted in a single folded retained node (`256`).
pub const MAX_RECORDS_PER_RETAINED_NODE: usize = 256;
/// Maximum hierarchy depth permitted for 4-way folded retained nodes (`8`, up to `4^8 = 65,536`
/// leaves).
pub const MAX_RETAINED_STORE_DEPTH: u8 = 8;

/// Disjoint domain separator for `LMSN` DEK-wrap AEAD associated data (`20 B`).
pub const DOMAIN_RETAINED_LMSN_KW_AAD: &[u8] = b"LMNK-V1-RETAINED-KW\0";
/// Disjoint domain separator for `LMSN` payload AEAD associated data (`25 B`).
pub const DOMAIN_RETAINED_LMSN_PAYLOAD_AAD: &[u8] = b"LMNK-V1-RETAINED-PAYLOAD\0";

/// Domain-agnostic structural classification of an opaque retained record.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RetainedRecordKind {
    /// Immutable or append-only factual opaque record (`1`).
    Fact = 1,
    /// Scoped active constraint subject to generation superseding or revocation (`2`).
    Constraint = 2,
    /// Structural revocation tombstone invalidating older constraints under the same
    /// non-zero `scope_key` (`3`).
    RevocationTombstone = 3,
}

impl RetainedRecordKind {
    /// Returns the canonical wire byte code (`1..=3`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Parses a canonical wire byte code (`1..=3`) fail-closed.
    #[inline(always)]
    #[must_use]
    pub const fn from_code(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Fact),
            2 => Some(Self::Constraint),
            3 => Some(Self::RevocationTombstone),
            _ => None,
        }
    }
}

/// Fixed-width metadata header for one domain-agnostic opaque retained record (`Copy`, zero text).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RetainedRecordMeta {
    /// Monotonic caller-assigned span identifier.
    pub span_id: u64,
    /// Monotonic logical epoch at record creation.
    pub epoch: u64,
    /// Optional non-zero structural scope identifier used for superseding and revocation (`0` =
    /// unscoped).
    pub scope_key: u64,
    /// Monotonic generation within `scope_key`.
    pub generation: u64,
    /// Structural record classification (`Fact`, `Constraint`, `RevocationTombstone`).
    pub kind: RetainedRecordKind,
    /// Content digest (`BLAKE3`) of the associated opaque payload bytes.
    pub payload_digest: [u8; BLAKE3_DIGEST_BYTES],
}

impl RetainedRecordMeta {
    /// Inert zeroed metadata used for deterministic scrubbing.
    pub const ZEROED: Self = Self {
        span_id: 0,
        epoch: 0,
        scope_key: 0,
        generation: 0,
        kind: RetainedRecordKind::Fact,
        payload_digest: [0u8; BLAKE3_DIGEST_BYTES],
    };
}

/// Public-zone opaque retained record pairing fixed metadata with arbitrary caller bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpaqueRetainedRecord {
    /// Fixed structural metadata header.
    pub meta: RetainedRecordMeta,
    /// Arbitrary caller-owned opaque payload bytes (never scanned for natural-language keywords
    /// or host paths at the codec layer).
    pub payload: Vec<u8>,
}

/// Structured fail-closed error returned by the `4^d` folded retained store and `LMSN` seal codec
/// (`Copy`, zero `String`, audited under `EA-04-1`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetainedStoreError {
    /// Backing [`crate::ports::LocalBlobStore`] reported transient I/O failure (`Lacuna::Exterior`).
    StorageIo(std::io::ErrorKind),
    /// Referenced cold retained node was absent from [`crate::ports::LocalBlobStore`]
    /// (`Lacuna::Exterior`).
    MissingNode,
    /// Structurally valid unknown future PQ or fork `LMSN` seal scheme (`Lacuna::Exterior`).
    UnsupportedSealScheme(u16),
    /// Underlying `.lmnkb` base artifact or provenance verification failed.
    BaseArtifact(BaseArtifactError),
    /// `LMSN` outer seal scheme fell below caller's `min_seal_scheme` floor (`Lacuna::Undefined`).
    SealSchemeDowngrade {
        /// Minimum acceptable scheme identifier configured by caller policy.
        min_required: u16,
        /// Lower scheme identifier observed on the wire.
        found: u16,
    },
    /// Unsupported `LMSN` outer seal format version (`Lacuna::Undefined`).
    UnsupportedFormatVersion(u16),
    /// Malformed `LMSN` framing, zero nonce, non-zero reserved bytes, or cross-format tag.
    MalformedFrame,
    /// External key-wrap provider was temporarily unavailable (`Lacuna::Unobserved`).
    KeyProviderUnavailable,
    /// `LMSN` DEK unwrap failed under the supplied [`DekWrapPort`].
    KeyUnwrapFailed,
    /// `LMSN` payload AEAD authentication or zero-padding check failed.
    AuthenticationFailed,
    /// Verified node `domain_tag` disagreed with caller's expected domain.
    DomainTagMismatch,
    /// Verified `LMSN` node `space_binding_blake3` disagreed with caller's expected space.
    SpaceBindingMismatch,
    /// Verified container or opaque payload digest disagreed with its expected BLAKE3 digest.
    DigestMismatch,
    /// Folded node violated strict descending depth (`child.depth < parent.depth`) or epoch
    /// containment bounds (cyclic graph DoS protection).
    CycleOrDepthViolation,
    /// Opaque retained node header, child list, or record stream failed structural validation.
    MalformedPayload,
    /// Per-node byte cap, per-turn expansion cap, depth cap, or total node cap was exceeded.
    LimitExceeded,
    /// Underlying cryptographic port error.
    Crypto(CryptoError),
    /// Backing storage path guard rejected the derived blob key.
    PathGuard(PathGuardError),
    /// Confined retained operation was denied because irreversible `BroadcastProfile` lockout is
    /// active.
    BroadcastLockoutActive,
}

impl RetainedStoreError {
    /// Returns the four-state [`Lacuna`] classification for this failure.
    ///
    /// Cold storage absence/I/O and unknown future PQ schemes classify as [`Lacuna::Exterior`];
    /// tamper, digest/domain/space mismatch, cycle, downgrade, and cap violations classify as
    /// [`Lacuna::Undefined`].
    #[inline(always)]
    #[must_use]
    pub const fn lacuna(self) -> Lacuna {
        match self {
            Self::KeyProviderUnavailable => Lacuna::Unobserved,
            Self::StorageIo(_) | Self::MissingNode | Self::UnsupportedSealScheme(_) => {
                Lacuna::Exterior
            }
            Self::BaseArtifact(err) => err.lacuna(),
            _ => Lacuna::Undefined,
        }
    }
}

impl fmt::Display for RetainedStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::StorageIo(kind) => write!(f, "retained blob storage I/O failure ({kind:?})"),
            Self::MissingNode => f.write_str("requested cold retained node is absent from store"),
            Self::UnsupportedSealScheme(s) => write!(f, "unsupported LMSN seal scheme {s}"),
            Self::BaseArtifact(e) => write!(f, "retained node base artifact error: {e}"),
            Self::SealSchemeDowngrade {
                min_required,
                found,
            } => write!(
                f,
                "LMSN seal scheme downgrade rejected: found {found} < min {min_required}"
            ),
            Self::UnsupportedFormatVersion(v) => write!(f, "unsupported LMSN format version {v}"),
            Self::MalformedFrame => f.write_str("malformed LMSN retained node frame"),
            Self::KeyProviderUnavailable => {
                f.write_str("LMSN key-wrap provider temporarily unavailable")
            }
            Self::KeyUnwrapFailed => f.write_str("LMSN DEK unwrap failed"),
            Self::AuthenticationFailed => f.write_str("LMSN payload authentication failed"),
            Self::DomainTagMismatch => {
                f.write_str("retained node domain_tag disagreed with expected domain")
            }
            Self::SpaceBindingMismatch => {
                f.write_str("LMSN space_binding_blake3 disagreed with expected space")
            }
            Self::DigestMismatch => {
                f.write_str("retained node or opaque payload digest disagreed with expected BLAKE3")
            }
            Self::CycleOrDepthViolation => {
                f.write_str("retained store violated strict descending depth or epoch bounds")
            }
            Self::MalformedPayload => {
                f.write_str("malformed retained node header, child list, or record stream")
            }
            Self::LimitExceeded => f.write_str("retained store node or expansion ceiling exceeded"),
            Self::Crypto(e) => write!(f, "retained store crypto error: {e}"),
            Self::PathGuard(e) => write!(f, "retained store storage path guard error: {e}"),
            Self::BroadcastLockoutActive => {
                f.write_str("confined retained operation denied under broadcast lockout")
            }
        }
    }
}

impl std::error::Error for RetainedStoreError {}

impl From<BaseArtifactError> for RetainedStoreError {
    fn from(e: BaseArtifactError) -> Self {
        Self::BaseArtifact(e)
    }
}

impl From<CryptoError> for RetainedStoreError {
    fn from(e: CryptoError) -> Self {
        Self::Crypto(e)
    }
}

impl From<StorageError> for RetainedStoreError {
    fn from(e: StorageError) -> Self {
        match e {
            StorageError::TransientIo(kind) => Self::StorageIo(kind),
            StorageError::PathGuard(pg) => Self::PathGuard(pg),
            StorageError::LimitExceeded => Self::LimitExceeded,
            _ => Self::MalformedPayload,
        }
    }
}

impl From<SealCryptoReject> for RetainedStoreError {
    fn from(e: SealCryptoReject) -> Self {
        match e {
            SealCryptoReject::Crypto(c) => Self::Crypto(c),
            SealCryptoReject::KeyProviderUnavailable => Self::KeyProviderUnavailable,
            SealCryptoReject::KeyUnwrapFailed | SealCryptoReject::RoleUnavailable(_) => {
                Self::KeyUnwrapFailed
            }
            SealCryptoReject::AuthenticationFailed => Self::AuthenticationFailed,
            SealCryptoReject::MalformedFrame => Self::MalformedFrame,
            SealCryptoReject::LimitExceeded => Self::LimitExceeded,
        }
    }
}

impl From<DekWrapError> for RetainedStoreError {
    fn from(e: DekWrapError) -> Self {
        match e {
            DekWrapError::ProviderUnavailable => Self::KeyProviderUnavailable,
            DekWrapError::AuthenticationFailed | DekWrapError::RoleUnavailable(_) => {
                Self::KeyUnwrapFailed
            }
            DekWrapError::InvalidWrappedDek => Self::MalformedFrame,
            DekWrapError::Crypto(c) => Self::Crypto(c),
        }
    }
}

#[inline(always)]
const fn align_up_8(len: usize) -> Option<usize> {
    match len.checked_add(7) {
        Some(v) => Some(v & !7),
        None => None,
    }
}

/// Checks that a small digest slice contains neither all-zero digests nor duplicate entries.
pub(crate) fn validate_distinct_nonzero_digests(
    digests: &[[u8; 32]],
) -> Result<(), RetainedStoreError> {
    for (i, d) in digests.iter().enumerate() {
        if *d == [0u8; 32] {
            return Err(RetainedStoreError::MalformedPayload);
        }
        for other in &digests[i + 1..] {
            if d == other {
                return Err(RetainedStoreError::MalformedPayload);
            }
        }
    }
    Ok(())
}

/// Computes the canonical `32 B` BLAKE3 digest of an opaque record payload via `digest_port`.
///
/// # Errors
/// Returns [`RetainedStoreError::Crypto`] if `digest_port` fails.
pub fn compute_opaque_payload_digest(
    digest_port: &dyn DigestPort,
    payload: &[u8],
) -> Result<[u8; BLAKE3_DIGEST_BYTES], RetainedStoreError> {
    let mut out = [0u8; BLAKE3_DIGEST_BYTES];
    let written = digest_port
        .digest_chunks(HashScheme::Blake3, &[payload], &mut out)
        .map_err(|e| RetainedStoreError::Crypto(CryptoError::from(e)))?;
    if written != BLAKE3_DIGEST_BYTES {
        return Err(RetainedStoreError::Crypto(CryptoError::MalformedPayload));
    }
    Ok(out)
}

/// Serializes a slice of `(RetainedRecordMeta, &[u8])` entries into a deterministic `align(8)`
/// little-endian [`ScrubVecGuard`] byte stream, validating record count and byte ceilings.
pub(crate) fn encode_opaque_records_stream(
    records: &[(RetainedRecordMeta, &[u8])],
    max_total_bytes: usize,
) -> Result<ScrubVecGuard, RetainedStoreError> {
    if records.len() > MAX_RECORDS_PER_RETAINED_NODE {
        return Err(RetainedStoreError::LimitExceeded);
    }
    let mut total = 0usize;
    for (_, payload) in records {
        let padded = align_up_8(payload.len()).ok_or(RetainedStoreError::LimitExceeded)?;
        total = total
            .checked_add(RETAINED_RECORD_HEADER_BYTES)
            .and_then(|v| v.checked_add(padded))
            .ok_or(RetainedStoreError::LimitExceeded)?;
        if total > max_total_bytes {
            return Err(RetainedStoreError::LimitExceeded);
        }
    }
    let mut out = ScrubVecGuard::new(Vec::with_capacity(total));
    for (meta, payload) in records {
        let payload_len =
            u32::try_from(payload.len()).map_err(|_| RetainedStoreError::LimitExceeded)?;
        out.extend_from_slice(&meta.span_id.to_le_bytes());
        out.extend_from_slice(&meta.epoch.to_le_bytes());
        out.extend_from_slice(&meta.scope_key.to_le_bytes());
        out.extend_from_slice(&meta.generation.to_le_bytes());
        out.push(meta.kind.code());
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&payload_len.to_le_bytes());
        out.extend_from_slice(&meta.payload_digest);
        out.extend_from_slice(payload);
        let pad =
            align_up_8(payload.len()).ok_or(RetainedStoreError::LimitExceeded)? - payload.len();
        let next_len = out.len() + pad;
        out.resize(next_len, 0u8);
    }
    Ok(out)
}

fn parse_one_record_frame<'a>(
    bytes: &'a [u8],
    cursor: usize,
    digest_port: &dyn DigestPort,
) -> Result<(RetainedRecordMeta, &'a [u8], usize), RetainedStoreError> {
    let hdr_end = cursor
        .checked_add(RETAINED_RECORD_HEADER_BYTES)
        .ok_or(RetainedStoreError::MalformedPayload)?;
    if hdr_end > bytes.len() {
        return Err(RetainedStoreError::MalformedPayload);
    }
    let h = &bytes[cursor..hdr_end];
    let span_id = u64::from_le_bytes([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]]);
    let epoch = u64::from_le_bytes([h[8], h[9], h[10], h[11], h[12], h[13], h[14], h[15]]);
    let scope_key = u64::from_le_bytes([h[16], h[17], h[18], h[19], h[20], h[21], h[22], h[23]]);
    let generation = u64::from_le_bytes([h[24], h[25], h[26], h[27], h[28], h[29], h[30], h[31]]);
    let kind = RetainedRecordKind::from_code(h[32]).ok_or(RetainedStoreError::MalformedPayload)?;
    if h[33..36] != [0u8; 3] {
        return Err(RetainedStoreError::MalformedPayload);
    }
    let payload_len = u32::from_le_bytes([h[36], h[37], h[38], h[39]]) as usize;
    let mut payload_digest = [0u8; BLAKE3_DIGEST_BYTES];
    payload_digest.copy_from_slice(&h[40..72]);

    let padded_len = align_up_8(payload_len).ok_or(RetainedStoreError::LimitExceeded)?;
    let payload_end = hdr_end
        .checked_add(payload_len)
        .ok_or(RetainedStoreError::MalformedPayload)?;
    let next_cursor = hdr_end
        .checked_add(padded_len)
        .ok_or(RetainedStoreError::MalformedPayload)?;
    if next_cursor > bytes.len() {
        return Err(RetainedStoreError::MalformedPayload);
    }
    if bytes[payload_end..next_cursor].iter().any(|&b| b != 0) {
        return Err(RetainedStoreError::MalformedPayload);
    }
    let payload_slice = &bytes[hdr_end..payload_end];
    let computed = compute_opaque_payload_digest(digest_port, payload_slice)?;
    if !ct_eq_32(&computed, &payload_digest) {
        return Err(RetainedStoreError::DigestMismatch);
    }
    Ok((
        RetainedRecordMeta {
            span_id,
            epoch,
            scope_key,
            generation,
            kind,
            payload_digest,
        },
        payload_slice,
        next_cursor,
    ))
}

/// Parses and validates an `align(8)` public opaque record stream, verifying zero padding and
/// every record's `BLAKE3` `payload_digest` fail-closed.
pub(crate) fn decode_opaque_records_stream(
    bytes: &[u8],
    expected_count: usize,
    max_total_bytes: usize,
    digest_port: &dyn DigestPort,
) -> Result<Vec<OpaqueRetainedRecord>, RetainedStoreError> {
    if expected_count > MAX_RECORDS_PER_RETAINED_NODE || bytes.len() > max_total_bytes {
        return Err(RetainedStoreError::LimitExceeded);
    }
    if !bytes.len().is_multiple_of(8) {
        return Err(RetainedStoreError::MalformedPayload);
    }
    let mut cursor = 0usize;
    let mut out = Vec::with_capacity(expected_count);
    for _ in 0..expected_count {
        let (meta, payload_slice, next_cursor) =
            parse_one_record_frame(bytes, cursor, digest_port)?;
        out.push(OpaqueRetainedRecord {
            meta,
            payload: payload_slice.to_vec(),
        });
        cursor = next_cursor;
    }
    if cursor != bytes.len() {
        return Err(RetainedStoreError::MalformedPayload);
    }
    Ok(out)
}

/// Parses and validates an `align(8)` confined opaque record stream directly into `Drop`-scrubbing
/// [`ConfinedRecordSlot`] entries so any mid-stream parse or digest failure deterministically
/// zeroes all previously decoded plaintext slots before returning `Err`.
fn decode_confined_records_stream(
    bytes: &[u8],
    expected_count: usize,
    max_total_bytes: usize,
    digest_port: &dyn DigestPort,
) -> Result<Vec<ConfinedRecordSlot>, RetainedStoreError> {
    if expected_count > MAX_RECORDS_PER_RETAINED_NODE || bytes.len() > max_total_bytes {
        return Err(RetainedStoreError::LimitExceeded);
    }
    if !bytes.len().is_multiple_of(8) {
        return Err(RetainedStoreError::MalformedPayload);
    }
    let mut cursor = 0usize;
    let mut out = Vec::with_capacity(expected_count);
    for _ in 0..expected_count {
        let (meta, payload_slice, next_cursor) =
            parse_one_record_frame(bytes, cursor, digest_port)?;
        out.push(ConfinedRecordSlot {
            meta,
            payload: payload_slice.to_vec(),
        });
        cursor = next_cursor;
    }
    if cursor != bytes.len() {
        return Err(RetainedStoreError::MalformedPayload);
    }
    Ok(out)
}

/// Parsed `160 B` naturally 8-byte-aligned `LMSN` plaintext outer header (strictly disjoint from
/// `LMSL` and `LMSR`, carrying both `domain_tag` and `space_binding_blake3`).
///
/// Wire layout (`160 B`, self-framed for PQ expansion):
/// - `@0..4`: `b"LMSN"`
/// - `@4..6`: `format_version: u16` (`1`)
/// - `@6..8`: `seal_scheme_id: u16` (`1 = XChaCha20-Poly1305`)
/// - `@8..10`: `header_bytes: u16` (`160`, `% 8 == 0`, `<= 8,192`)
/// - `@10..12`: `flags: u16` (`0`)
/// - `@12..16`: `bucket_len: u32`
/// - `@16..24`: `domain_tag: u64`
/// - `@24..56`: `space_binding_blake3: [u8; 32]`
/// - `@56..80`: `kw_nonce: [u8; 24]`
/// - `@80..128`: `kw_ct_and_tag: [u8; 48]`
/// - `@128..152`: `payload_nonce: [u8; 24]`
/// - `@152..160`: `reserved: [u8; 8]` (`[0; 8]`)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmsnHeader {
    /// Outer seal format version (`1`).
    pub format_version: u16,
    /// AEAD seal scheme identifier (`1 = XChaCha20-Poly1305`).
    pub seal_scheme_id: u16,
    /// Self-framed outer plaintext header byte length (`160` for `seal_scheme_id == 1`).
    pub header_bytes: u16,
    /// Reserved outer header flags (`0`).
    pub flags: u16,
    /// Ciphertext bucket length (positive multiple of `4,096 B`).
    pub bucket_len: u32,
    /// Caller domain discriminator bound into both KW and payload AADs.
    pub domain_tag: u64,
    /// Spatial binding BLAKE3 digest bound into both KW and payload AADs.
    pub space_binding_blake3: [u8; 32],
    /// Non-zero 192-bit nonce for DEK wrap under `SlotKek`.
    pub kw_nonce: [u8; 24],
    /// `32 B` wrapped DEK + `16 B` Poly1305 authentication tag.
    pub kw_ct_and_tag: [u8; 48],
    /// Non-zero 192-bit nonce for 4 KiB payload bucket AEAD under DEK.
    pub payload_nonce: [u8; 24],
}

impl LmsnHeader {
    /// Serializes this header into its exact `160 B` canonical little-endian wire layout.
    #[must_use]
    pub fn encode(&self) -> [u8; LMSN_HEADER_BYTES] {
        let mut out = [0u8; LMSN_HEADER_BYTES];
        out[0..4].copy_from_slice(&LMSN_MAGIC);
        out[4..6].copy_from_slice(&self.format_version.to_le_bytes());
        out[6..8].copy_from_slice(&self.seal_scheme_id.to_le_bytes());
        out[8..10].copy_from_slice(&self.header_bytes.to_le_bytes());
        out[10..12].copy_from_slice(&self.flags.to_le_bytes());
        out[12..16].copy_from_slice(&self.bucket_len.to_le_bytes());
        out[16..24].copy_from_slice(&self.domain_tag.to_le_bytes());
        out[24..56].copy_from_slice(&self.space_binding_blake3);
        out[56..80].copy_from_slice(&self.kw_nonce);
        out[80..128].copy_from_slice(&self.kw_ct_and_tag);
        out[128..152].copy_from_slice(&self.payload_nonce);
        out
    }

    /// Parses and structurally validates a self-framed `LMSN` header (`160 B` for scheme `1`,
    /// variable aligned `header_bytes <= 8,192 B` for scheme `2`) fail-closed.
    ///
    /// # Errors
    /// Returns [`RetainedStoreError`] on tag mismatch, unsupported version/scheme, invalid
    /// `header_bytes`/`flags`, misaligned bucket length, all-zero nonces, or non-zero
    /// reserved/padding tail.
    pub fn decode(raw: &[u8]) -> Result<Self, RetainedStoreError> {
        if raw.len() < 16 || raw[0..4] != LMSN_MAGIC {
            return Err(RetainedStoreError::MalformedFrame);
        }
        let format_version = u16::from_le_bytes([raw[4], raw[5]]);
        if format_version != LMSN_FORMAT_VERSION_V1 {
            return Err(RetainedStoreError::UnsupportedFormatVersion(format_version));
        }
        let seal_scheme_id = u16::from_le_bytes([raw[6], raw[7]]);
        if seal_scheme_id == 0 {
            return Err(RetainedStoreError::MalformedFrame);
        }
        let header_bytes = u16::from_le_bytes([raw[8], raw[9]]);
        let header_usize = usize::from(header_bytes);
        if !(16..=MAX_SEAL_HEADER_BYTES).contains(&header_usize)
            || !header_usize.is_multiple_of(8)
            || raw.len() < header_usize
        {
            return Err(RetainedStoreError::MalformedFrame);
        }
        let flags = u16::from_le_bytes([raw[10], raw[11]]);
        if flags != 0 {
            return Err(RetainedStoreError::MalformedFrame);
        }
        let bucket_len = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let bucket_usize = bucket_len as usize;
        if bucket_usize < LMSN_BUCKET_ALIGNMENT
            || !bucket_usize.is_multiple_of(LMSN_BUCKET_ALIGNMENT)
            || bucket_usize > LMSN_MAX_BUCKET_BYTES
        {
            return Err(RetainedStoreError::MalformedFrame);
        }
        if seal_scheme_id != LMSN_SEAL_SCHEME_XCHACHA20_POLY1305
            && seal_scheme_id != SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305
        {
            return Err(RetainedStoreError::UnsupportedSealScheme(seal_scheme_id));
        }
        if header_usize < 56 {
            return Err(RetainedStoreError::MalformedFrame);
        }
        let domain_tag = u64::from_le_bytes([
            raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
        ]);
        let mut space_binding_blake3 = [0u8; 32];
        space_binding_blake3.copy_from_slice(&raw[24..56]);
        let wraps = parse_single_wrap_tail(&raw[..header_usize], seal_scheme_id)?;
        let (kw_nonce, kw_ct_and_tag, payload_nonce) = match wraps {
            ParsedWrapEntries::SingleLocal {
                kw_nonce,
                kw_ct_and_tag,
                payload_nonce,
            } => (kw_nonce, kw_ct_and_tag, payload_nonce),
            ParsedWrapEntries::SingleOpaque { payload_nonce, .. } => {
                ([0u8; 24], [0u8; 48], payload_nonce)
            }
            ParsedWrapEntries::DualLocal { .. } | ParsedWrapEntries::DualOpaque { .. } => {
                return Err(RetainedStoreError::MalformedFrame);
            }
        };
        Ok(Self {
            format_version,
            seal_scheme_id,
            header_bytes,
            flags,
            bucket_len,
            domain_tag,
            space_binding_blake3,
            kw_nonce,
            kw_ct_and_tag,
            payload_nonce,
        })
    }
}

pub(crate) const fn map_lmsn_framing_reject(rej: FramingReject) -> RetainedStoreError {
    match rej {
        FramingReject::UnsupportedVersion(v) => RetainedStoreError::UnsupportedFormatVersion(v),
        FramingReject::SchemeDowngrade {
            min_required,
            found,
        } => RetainedStoreError::SealSchemeDowngrade {
            min_required,
            found,
        },
        FramingReject::UnsupportedScheme(s) => RetainedStoreError::UnsupportedSealScheme(s),
        FramingReject::Malformed
        | FramingReject::MissingRequired
        | FramingReject::KeySchemeMismatch { .. } => RetainedStoreError::MalformedFrame,
    }
}

/// Canonical 32-byte BLAKE3 content digest identifying one persisted folded retained node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RetainedNodeDigest(pub [u8; 32]);

impl RetainedNodeDigest {
    /// Borrows the raw 32-byte BLAKE3 digest.
    #[inline(always)]
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// Borrowed move-only descriptor passed to [`seal_confined_retained_node`] (non-`Copy`,
/// zero-scrubbed on `Drop`; members are crate-private to prevent unrestricted raw-byte exposure).
pub struct ConfinedRetainedSealInput<'a> {
    pub(crate) domain_tag: u64,
    pub(crate) space_binding_blake3: [u8; 32],
    pub(crate) depth: u8,
    pub(crate) min_epoch: u64,
    pub(crate) max_epoch: u64,
    pub(crate) child_digests: &'a [[u8; 32]],
    pub(crate) records: &'a [(RetainedRecordMeta, &'a [u8])],
}

impl<'a> ConfinedRetainedSealInput<'a> {
    /// Constructs a move-only confined sealing descriptor bound to `(domain_tag,
    /// space_binding_blake3)` over inclusive `epoch_bounds = (min_epoch, max_epoch)`.
    #[inline]
    #[must_use]
    pub const fn new(
        domain_tag: u64,
        space_binding_blake3: [u8; 32],
        depth: u8,
        epoch_bounds: (u64, u64),
        child_digests: &'a [[u8; 32]],
        records: &'a [(RetainedRecordMeta, &'a [u8])],
    ) -> Self {
        Self {
            domain_tag,
            space_binding_blake3,
            depth,
            min_epoch: epoch_bounds.0,
            max_epoch: epoch_bounds.1,
            child_digests,
            records,
        }
    }

    /// Zero-scrubs owned binding metadata on drop (`0 unsafe`, `black_box(&mut ...)` + `SeqCst`).
    pub fn zero_scrub(&mut self) {
        scrub_slot_in_place(&mut self.domain_tag, 0);
        scrub_bytes(&mut self.space_binding_blake3);
        scrub_slot_in_place(&mut self.depth, 0);
        scrub_slot_in_place(&mut self.min_epoch, 0);
        scrub_slot_in_place(&mut self.max_epoch, 0);
    }
}

impl fmt::Debug for ConfinedRetainedSealInput<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedRetainedSealInput([REDACTED])")
    }
}

impl Drop for ConfinedRetainedSealInput<'_> {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

pub(crate) struct ConfinedRecordSlot {
    pub(crate) meta: RetainedRecordMeta,
    pub(crate) payload: Vec<u8>,
}

impl ConfinedRecordSlot {
    pub(crate) fn zero_scrub(&mut self) {
        scrub_vec_capacity(&mut self.payload);
        scrub_slot_in_place(&mut self.meta, RetainedRecordMeta::ZEROED);
    }
}

impl Drop for ConfinedRecordSlot {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

/// Move-only, redacted, full-capacity `Drop`-scrubbing decrypted `LMSN` confined retained node
/// (`EA-04`; exposes strictly metadata and constant-time digest verification with zero raw secret
/// byte getters).
pub struct ConfinedRetainedNode {
    domain_tag: u64,
    space_binding_blake3: [u8; 32],
    depth: u8,
    min_epoch: u64,
    max_epoch: u64,
    child_count: u8,
    child_digests: [[u8; 32]; 4],
    records: Vec<ConfinedRecordSlot>,
}

pub(crate) enum RecordFilterAction {
    Keep,
    FilteredOut,
    OutOfEpoch,
}

impl ConfinedRetainedNode {
    /// Returns the authenticated caller `domain_tag`.
    #[inline(always)]
    #[must_use]
    pub const fn domain_tag(&self) -> u64 {
        self.domain_tag
    }

    /// Returns the folded node depth (`0 = leaf`, `1..=8 = rollup`).
    #[inline(always)]
    #[must_use]
    pub const fn depth(&self) -> u8 {
        self.depth
    }

    /// Returns the inclusive `(min_epoch, max_epoch)` covered by this node.
    #[inline(always)]
    #[must_use]
    pub const fn epoch_bounds(&self) -> (u64, u64) {
        (self.min_epoch, self.max_epoch)
    }

    /// Returns the number of child digests linked by this node (`0..=4`).
    #[inline(always)]
    #[must_use]
    pub const fn child_count(&self) -> u8 {
        self.child_count
    }

    /// Constant-time check verifying that `self` is bound to `expected_space_binding`.
    #[inline(always)]
    #[must_use]
    pub fn verify_space_binding(&self, expected_space_binding: &[u8; 32]) -> bool {
        ct_eq_32(&self.space_binding_blake3, expected_space_binding)
    }

    /// Returns the number of decrypted opaque confined records in this node.
    #[inline(always)]
    #[must_use]
    pub fn record_count(&self) -> usize {
        self.records.len()
    }

    /// Returns the fixed metadata header of the confined record at `index`, if present.
    #[inline(always)]
    #[must_use]
    pub fn record_meta_at(&self, index: usize) -> Option<RetainedRecordMeta> {
        self.records.get(index).map(|r| r.meta)
    }

    /// Returns the byte length of the confined record payload at `index`, if present.
    #[inline(always)]
    #[must_use]
    pub fn record_payload_len(&self, index: usize) -> Option<usize> {
        self.records.get(index).map(|r| r.payload.len())
    }

    /// Verifies in constant time that the confined record at `index` hashes to `expected_blake3`
    /// without returning raw secret bytes across the `EA-04` boundary.
    #[must_use]
    pub fn verify_record_payload_digest(
        &self,
        index: usize,
        digest_port: &dyn DigestPort,
        expected_blake3: &[u8; 32],
    ) -> bool {
        let Some(rec) = self.records.get(index) else {
            return false;
        };
        let Ok(computed) = compute_opaque_payload_digest(digest_port, &rec.payload) else {
            return false;
        };
        ct_eq_32(&computed, expected_blake3)
    }

    pub(crate) fn child_digest_at(&self, idx: usize) -> Option<RetainedNodeDigest> {
        if idx < usize::from(self.child_count) {
            Some(RetainedNodeDigest(self.child_digests[idx]))
        } else {
            None
        }
    }

    pub(crate) fn total_payload_bytes(&self) -> usize {
        self.records.iter().map(|r| r.payload.len()).sum()
    }

    /// Physically removes and immediately scrubs every revoked, superseded, or out-of-epoch
    /// [`ConfinedRecordSlot`] from `self.records`, returning `(active, filtered_out, kept_bytes)`.
    pub(crate) fn filter_and_scrub_records<F>(&mut self, mut decide: F) -> (usize, usize, usize)
    where
        F: FnMut(&RetainedRecordMeta) -> RecordFilterAction,
    {
        let mut raw_slots = core::mem::take(&mut self.records);
        let mut kept = Vec::with_capacity(raw_slots.len());
        let mut active = 0usize;
        let mut filtered_out = 0usize;
        let mut kept_bytes = 0usize;
        for slot in &mut raw_slots {
            match decide(&slot.meta) {
                RecordFilterAction::Keep => {
                    let meta = slot.meta;
                    let payload = core::mem::take(&mut slot.payload);
                    scrub_slot_in_place(&mut slot.meta, RetainedRecordMeta::ZEROED);
                    active = active.saturating_add(1);
                    kept_bytes = kept_bytes.saturating_add(payload.len());
                    kept.push(ConfinedRecordSlot { meta, payload });
                }
                RecordFilterAction::FilteredOut => {
                    filtered_out = filtered_out.saturating_add(1);
                    slot.zero_scrub();
                }
                RecordFilterAction::OutOfEpoch => {
                    slot.zero_scrub();
                }
            }
        }
        raw_slots.clear();
        self.records = kept;
        (active, filtered_out, kept_bytes)
    }

    /// Deterministically zeroes all sensitive payloads, child digests, and headers across full
    /// capacity (`black_box(&mut ...)` + `SeqCst` compiler fence).
    pub fn zero_scrub(&mut self) {
        for slot in &mut self.records {
            slot.zero_scrub();
        }
        self.records.clear();
        scrub_bytes(&mut self.space_binding_blake3);
        for d in &mut self.child_digests {
            scrub_bytes(d);
        }
        scrub_slot_in_place(&mut self.domain_tag, 0);
        scrub_slot_in_place(&mut self.depth, 0);
        scrub_slot_in_place(&mut self.min_epoch, 0);
        scrub_slot_in_place(&mut self.max_epoch, 0);
        scrub_slot_in_place(&mut self.child_count, 0);
    }
}

impl fmt::Debug for ConfinedRetainedNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedRetainedNode([REDACTED])")
    }
}

impl Drop for ConfinedRetainedNode {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

/// Seals a confined folded retained node into an orthogonal `LMSN` two-tier DEK-wrap 4 KiB padded
/// AEAD frame bound to `(domain_tag, space_binding_blake3)` through `keys` (emitting fixed
/// `160 B` scheme `1` for local [`crate::ports::SlotKek`] / [`crate::ports::SlotKeyRing`] or
/// variable-length aligned scheme `2` for non-exposed [`DekWrapPort`] providers).
///
/// # Errors
/// Returns [`RetainedStoreError`] on depth/epoch/child/record/limit validation, key-provider
/// error, RNG failure, or AEAD failure.
pub fn seal_confined_retained_node(
    input: &ConfinedRetainedSealInput<'_>,
    keys: &dyn DekWrapPort,
    aead: &dyn AeadCipherPort,
    nonce_source: &dyn TempNonceSource,
) -> Result<Vec<u8>, RetainedStoreError> {
    if input.space_binding_blake3 == [0u8; 32] {
        return Err(RetainedStoreError::SpaceBindingMismatch);
    }
    if input.depth > MAX_RETAINED_STORE_DEPTH
        || input.min_epoch > input.max_epoch
        || input.child_digests.len() > 4
    {
        return Err(RetainedStoreError::CycleOrDepthViolation);
    }
    if (input.depth == 0 && !input.child_digests.is_empty())
        || (input.depth > 0 && input.child_digests.is_empty())
        || (input.depth > 0 && !input.records.is_empty())
    {
        return Err(RetainedStoreError::MalformedPayload);
    }
    validate_distinct_nonzero_digests(input.child_digests)?;

    let child_table_bytes = input.child_digests.len() * BLAKE3_DIGEST_BYTES;
    let max_rec_bytes =
        LMSN_MAX_BUCKET_BYTES.saturating_sub(4 + LMSN_INNER_HEADER_BYTES + child_table_bytes);
    let rec_stream = encode_opaque_records_stream(input.records, max_rec_bytes)?;
    let inner_len = LMSN_INNER_HEADER_BYTES
        .checked_add(child_table_bytes)
        .and_then(|v| v.checked_add(rec_stream.len()))
        .ok_or(RetainedStoreError::LimitExceeded)?;
    let bucket_len =
        compute_padded_bucket_len(inner_len, LMSN_BUCKET_ALIGNMENT, LMSN_MAX_BUCKET_BYTES)?;

    let seal_scheme_id = active_port_seal_scheme(keys)?;
    let dek = SealDek::generate(nonce_source)?;
    let kw_ctx = DekWrapContext::for_confined_retained(
        LMSN_FORMAT_VERSION_V1,
        seal_scheme_id,
        input.domain_tag,
        input.space_binding_blake3,
    )?;
    let wrapped_dek = keys.wrap_dek(&dek, &kw_ctx, aead, nonce_source)?;
    let payload_nonce = generate_nonzero_nonce_24(nonce_source)?;

    let mut prefix56 = [0u8; 56];
    prefix56[0..4].copy_from_slice(&LMSN_MAGIC);
    prefix56[4..6].copy_from_slice(&LMSN_FORMAT_VERSION_V1.to_le_bytes());
    prefix56[6..8].copy_from_slice(&seal_scheme_id.to_le_bytes());
    // @8..10 header_bytes filled by encode_single_wrap_header, @10..12 flags = 0
    prefix56[12..16].copy_from_slice(&(bucket_len as u32).to_le_bytes());
    prefix56[16..24].copy_from_slice(&input.domain_tag.to_le_bytes());
    prefix56[24..56].copy_from_slice(&input.space_binding_blake3);

    let header_raw =
        encode_single_wrap_header(&prefix56, seal_scheme_id, &payload_nonce, &wrapped_dek)?;
    let payload_aad = build_variable_payload_aad(DOMAIN_RETAINED_LMSN_PAYLOAD_AAD, &header_raw);

    let mut bucket = ScrubVecGuard::zeroed(bucket_len);
    bucket[0..4].copy_from_slice(&(inner_len as u32).to_le_bytes());
    let mut c = 4usize;
    bucket[c..c + 2].copy_from_slice(&LMSN_INNER_SCHEMA_V1.to_le_bytes());
    bucket[c + 2] = input.depth;
    bucket[c + 3] = input.child_digests.len() as u8;
    bucket[c + 4..c + 8].copy_from_slice(&(input.records.len() as u32).to_le_bytes());
    bucket[c + 8..c + 16].copy_from_slice(&input.min_epoch.to_le_bytes());
    bucket[c + 16..c + 24].copy_from_slice(&input.max_epoch.to_le_bytes());
    bucket[c + 24..c + 28].copy_from_slice(&(rec_stream.len() as u32).to_le_bytes());
    // @28..40 reserved zeros
    c += LMSN_INNER_HEADER_BYTES;
    for digest in input.child_digests {
        bucket[c..c + BLAKE3_DIGEST_BYTES].copy_from_slice(digest);
        c += BLAKE3_DIGEST_BYTES;
    }
    bucket[c..c + rec_stream.len()].copy_from_slice(&rec_stream);
    drop(rec_stream);

    let tag =
        seal_prepared_bucket_xchacha20(&dek, aead, &payload_nonce, &payload_aad, &mut bucket)?;

    let mut out = Vec::with_capacity(header_raw.len() + bucket_len + LMSN_TAG_BYTES);
    out.extend_from_slice(&header_raw);
    out.extend_from_slice(&bucket);
    out.extend_from_slice(&tag);
    Ok(out)
}

/// Verifies framing (`framing::classify_seal_frame`), scheme floor, dual `(domain_tag,
/// space_binding_blake3)` binding, AEAD authentication, zero padding, child uniqueness, and record
/// payload digests of an `LMSN` confined retained node (scheme `1` or variable-length scheme `2`)
/// fail-closed, returning an `EA-04` [`ConfinedRetainedNode`].
///
/// # Errors
/// Returns [`RetainedStoreError`] on framing/PQ `Exterior` scheme, downgrade, cross-format
/// (`LMSL`/`LMSR`) transplant, cross-domain/cross-space transplant, key-provider outage, DEK
/// unwrap failure, AEAD failure, non-zero padding, or malformed inner payload.
pub fn unseal_confined_retained_node(
    seal_bytes: &[u8],
    min_seal_scheme: u16,
    expected_domain_tag: u64,
    expected_space_binding: &[u8; 32],
    keys: &dyn DekWrapPort,
    aead: &dyn AeadCipherPort,
    digest_port: &dyn DigestPort,
) -> Result<ConfinedRetainedNode, RetainedStoreError> {
    if (seal_bytes.len() as u64) > LMSN_MAX_SEAL_BYTES {
        return Err(RetainedStoreError::LimitExceeded);
    }
    let frame = classify_seal_frame(
        Unclassified::new(seal_bytes),
        SealFramePolicy::for_lmsn(min_seal_scheme),
    )
    .map_err(map_lmsn_framing_reject)?
    .into_inner();
    let header = LmsnHeader::decode(frame.header)?;
    let env = parse_single_wrap_envelope(frame)?;
    if header.domain_tag != expected_domain_tag {
        return Err(RetainedStoreError::DomainTagMismatch);
    }
    if !ct_eq_32(&header.space_binding_blake3, expected_space_binding) {
        return Err(RetainedStoreError::SpaceBindingMismatch);
    }

    let kw_ctx = DekWrapContext::for_confined_retained(
        header.format_version,
        header.seal_scheme_id,
        expected_domain_tag,
        *expected_space_binding,
    )?;
    let dek = unwrap_single_dek_from_envelope(&env, &kw_ctx, keys, aead)?;
    let payload_aad = env.build_payload_aad(DOMAIN_RETAINED_LMSN_PAYLOAD_AAD);

    let (bucket, payload_end) = open_padded_bucket_xchacha20(
        &dek,
        aead,
        env.payload_nonce(),
        &payload_aad,
        env.bucket,
        env.tag,
        LMSN_INNER_HEADER_BYTES,
    )?;

    let inner = &bucket[4..payload_end];
    let schema = u16::from_le_bytes([inner[0], inner[1]]);
    let depth = inner[2];
    let child_count = inner[3];
    let rec_count = u32::from_le_bytes([inner[4], inner[5], inner[6], inner[7]]) as usize;
    let min_epoch = u64::from_le_bytes([
        inner[8], inner[9], inner[10], inner[11], inner[12], inner[13], inner[14], inner[15],
    ]);
    let max_epoch = u64::from_le_bytes([
        inner[16], inner[17], inner[18], inner[19], inner[20], inner[21], inner[22], inner[23],
    ]);
    let rec_stream_len = u32::from_le_bytes([inner[24], inner[25], inner[26], inner[27]]) as usize;
    let inner_kind = u16::from_le_bytes([inner[28], inner[29]]);
    if schema != LMSN_INNER_SCHEMA_V1
        || inner_kind != crate::retained_checkpoint::LMSN_INNER_KIND_NODE
        || inner[30..40] != [0u8; 10]
        || usize::from(child_count) > 4
    {
        return Err(RetainedStoreError::MalformedPayload);
    }
    if depth > MAX_RETAINED_STORE_DEPTH || min_epoch > max_epoch {
        return Err(RetainedStoreError::CycleOrDepthViolation);
    }
    if (depth == 0 && child_count != 0)
        || (depth > 0 && child_count == 0)
        || (depth > 0 && rec_count > 0)
    {
        return Err(RetainedStoreError::MalformedPayload);
    }

    let child_table_bytes = usize::from(child_count) * BLAKE3_DIGEST_BYTES;
    let expected_inner = LMSN_INNER_HEADER_BYTES
        .checked_add(child_table_bytes)
        .and_then(|v| v.checked_add(rec_stream_len));
    if expected_inner != Some(inner.len()) {
        return Err(RetainedStoreError::MalformedPayload);
    }

    struct ChildDigestsGuard([[u8; 32]; 4]);
    impl Drop for ChildDigestsGuard {
        fn drop(&mut self) {
            for d in &mut self.0 {
                scrub_bytes(d);
            }
        }
    }

    let mut child_digests_guard = ChildDigestsGuard([[0u8; 32]; 4]);
    let mut cursor = LMSN_INNER_HEADER_BYTES;
    for dst in child_digests_guard
        .0
        .iter_mut()
        .take(usize::from(child_count))
    {
        dst.copy_from_slice(&inner[cursor..cursor + BLAKE3_DIGEST_BYTES]);
        cursor += BLAKE3_DIGEST_BYTES;
    }
    validate_distinct_nonzero_digests(&child_digests_guard.0[..usize::from(child_count)])?;

    let records = decode_confined_records_stream(
        &inner[cursor..],
        rec_count,
        LMSN_MAX_BUCKET_BYTES,
        digest_port,
    )?;

    let child_digests = core::mem::take(&mut child_digests_guard.0);
    Ok(ConfinedRetainedNode {
        domain_tag: header.domain_tag,
        space_binding_blake3: header.space_binding_blake3,
        depth,
        min_epoch,
        max_epoch,
        child_count,
        child_digests,
        records,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::{AeadScheme, CoreCryptoError};
    use crate::ports::{CounterNonceSource, SlotKek, SlotKeyRing};
    use crate::replay_codec::{
        LMSR_SEAL_SCHEME_XCHACHA20_POLY1305, Level2ReplayPayload, seal_level2_replay_snapshot,
        unseal_level2_replay_snapshot,
    };
    use crate::seal::{SEAL_SCHEME_XCHACHA20_POLY1305, SlotId, seal_slot_bytes, unseal_slot_bytes};

    struct TestRetainedCipher;

    fn fnv_mix(seed: u64, data: &[u8]) -> u64 {
        let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
        for &b in data {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h
    }

    impl TestRetainedCipher {
        fn digest_32(&self, chunks: &[&[u8]]) -> [u8; 32] {
            let mut out = [0u8; 32];
            for (lane, dst) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let mut h =
                    0x517c_c1b7_2722_0a95u64.wrapping_add((lane as u64).wrapping_mul(0x9e37));
                for c in chunks {
                    h = fnv_mix(h, c);
                    h = fnv_mix(h, &(c.len() as u64).to_le_bytes());
                }
                dst.copy_from_slice(&h.to_le_bytes());
            }
            out
        }
    }

    impl DigestPort for TestRetainedCipher {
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
            out[..32].copy_from_slice(&self.digest_32(chunks));
            Ok(need)
        }
    }

    impl AeadCipherPort for TestRetainedCipher {
        fn seal_in_place(
            &self,
            scheme: AeadScheme,
            key: &[u8],
            nonce: &[u8],
            aad: &[u8],
            buffer: &mut [u8],
            tag_out: &mut [u8],
        ) -> Result<usize, CoreCryptoError> {
            if key.len() != scheme.key_len() {
                return Err(CoreCryptoError::InvalidKey);
            }
            if nonce.len() != scheme.nonce_len() {
                return Err(CoreCryptoError::InvalidNonce);
            }
            if tag_out.len() < scheme.tag_len() {
                return Err(CoreCryptoError::BufferTooSmall);
            }
            let ks = self.digest_32(&[b"KS", key, nonce]);
            for (i, b) in buffer.iter_mut().enumerate() {
                *b ^= ks[i % 32] ^ ((i.wrapping_mul(31)) as u8);
            }
            let mac = self.digest_32(&[b"MAC", key, nonce, aad, buffer]);
            tag_out[..16].copy_from_slice(&mac[..16]);
            Ok(16)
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
            if key.len() != scheme.key_len() {
                return Err(CoreCryptoError::InvalidKey);
            }
            if nonce.len() != scheme.nonce_len() {
                return Err(CoreCryptoError::InvalidNonce);
            }
            if tag.len() != scheme.tag_len() {
                return Err(CoreCryptoError::InvalidLength);
            }
            let mac = self.digest_32(&[b"MAC", key, nonce, aad, buffer]);
            if mac[..16] != *tag {
                scrub_bytes(buffer);
                return Err(CoreCryptoError::AuthenticationFailed);
            }
            let ks = self.digest_32(&[b"KS", key, nonce]);
            for (i, b) in buffer.iter_mut().enumerate() {
                *b ^= ks[i % 32] ^ ((i.wrapping_mul(31)) as u8);
            }
            Ok(())
        }
    }

    struct ZeroNonceSource;

    impl TempNonceSource for ZeroNonceSource {
        fn next_nonce_16(&self) -> Result<[u8; 16], CryptoError> {
            Ok([0u8; 16])
        }
        fn next_nonce_24(&self) -> Result<[u8; 24], CryptoError> {
            Ok([0u8; 24])
        }
        fn next_random_32(&self) -> Result<[u8; 32], CryptoError> {
            Ok([0x77u8; 32])
        }
    }

    #[test]
    fn lmsn_three_way_cross_transplant_dual_aad_nonce_downgrade_and_pq_exterior() {
        let cipher = TestRetainedCipher;
        let nonces = CounterNonceSource::new(42);
        let domain_a = 0x1000_0001u64;
        let domain_b = 0x1000_0002u64;
        let space_a = [0xAAu8; 32];
        let space_b = [0xBBu8; 32];

        let mut raw1 = [0x5Au8; 32];
        let mut raw2 = [0x5Au8; 32];
        let mut raw3 = [0x5Au8; 32];
        let kek_m = SlotKek::from_bytes_zeroizing(&mut raw1).expect("kek_m");
        let kek_r = SlotKek::from_bytes_zeroizing(&mut raw2).expect("kek_r");
        let kek_s = SlotKek::from_bytes_zeroizing(&mut raw3).expect("kek_s");
        let ring = SlotKeyRing::new(kek_s, None).expect("ring");

        let payload = b"opaque-confined-retained-payload";
        let payload_digest = compute_opaque_payload_digest(&cipher, payload).expect("digest");
        let meta = RetainedRecordMeta {
            span_id: 1,
            epoch: 10,
            scope_key: 7,
            generation: 1,
            kind: RetainedRecordKind::Constraint,
            payload_digest,
        };
        let recs = [(meta, payload.as_slice())];
        let seal_in = ConfinedRetainedSealInput::new(domain_a, space_a, 0, (10, 10), &[], &recs);

        let lmsn = seal_confined_retained_node(&seal_in, &kek_m, &cipher, &nonces).expect("lmsn");
        assert_eq!(
            lmsn.len(),
            LMSN_HEADER_BYTES + LMSN_BUCKET_ALIGNMENT + LMSN_TAG_BYTES
        );

        // Reject internal rollup node carrying inline records or duplicate child digests.
        assert_eq!(
            seal_confined_retained_node(
                &ConfinedRetainedSealInput::new(
                    domain_a,
                    space_a,
                    1,
                    (10, 10),
                    &[[0x11u8; 32]],
                    &recs,
                ),
                &kek_m,
                &cipher,
                &nonces,
            )
            .unwrap_err(),
            RetainedStoreError::MalformedPayload
        );
        assert_eq!(
            seal_confined_retained_node(
                &ConfinedRetainedSealInput::new(
                    domain_a,
                    space_a,
                    1,
                    (10, 10),
                    &[[0x11u8; 32], [0x11u8; 32]],
                    &[],
                ),
                &kek_m,
                &cipher,
                &nonces,
            )
            .unwrap_err(),
            RetainedStoreError::MalformedPayload
        );

        // Happy path roundtrip + redacted Debug + constant-time verification + zero_scrub.
        let mut opened = unseal_confined_retained_node(
            &lmsn,
            LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
            domain_a,
            &space_a,
            &kek_m,
            &cipher,
            &cipher,
        )
        .expect("unseal lmsn");
        assert_eq!(format!("{opened:?}"), "ConfinedRetainedNode([REDACTED])");
        assert_eq!(opened.domain_tag(), domain_a);
        assert_eq!(opened.depth(), 0);
        assert_eq!(opened.epoch_bounds(), (10, 10));
        assert_eq!(opened.child_count(), 0);
        assert!(opened.verify_space_binding(&space_a));
        assert!(!opened.verify_space_binding(&space_b));
        assert_eq!(opened.record_count(), 1);
        assert_eq!(opened.record_meta_at(0), Some(meta));
        assert_eq!(opened.record_payload_len(0), Some(payload.len()));
        assert!(opened.verify_record_payload_digest(0, &cipher, &payload_digest));
        opened.zero_scrub();
        assert_eq!(opened.record_count(), 0);

        // Cross-domain & cross-space transplant under identical KEK rejected fail-closed.
        assert_eq!(
            unseal_confined_retained_node(&lmsn, 1, domain_b, &space_a, &kek_m, &cipher, &cipher)
                .unwrap_err(),
            RetainedStoreError::DomainTagMismatch
        );
        assert_eq!(
            unseal_confined_retained_node(&lmsn, 1, domain_a, &space_b, &kek_m, &cipher, &cipher)
                .unwrap_err(),
            RetainedStoreError::SpaceBindingMismatch
        );

        // Header rewrite of domain_tag or space_binding_blake3 fails at DEK unwrap (AAD).
        let mut forged_domain = lmsn.clone();
        forged_domain[16..24].copy_from_slice(&domain_b.to_le_bytes());
        assert_eq!(
            unseal_confined_retained_node(
                &forged_domain,
                1,
                domain_b,
                &space_a,
                &kek_m,
                &cipher,
                &cipher,
            )
            .unwrap_err(),
            RetainedStoreError::KeyUnwrapFailed
        );

        // 3-way cross-format transplant rejection under identical SlotKek:
        // LMSL <-> LMSR, LMSL <-> LMSN, LMSR <-> LMSN.
        let lmsl = seal_slot_bytes(b"LMNK", SlotId::SlotA, 1, space_a, &ring, &cipher, &nonces)
            .expect("lmsl");
        let lmsr = seal_level2_replay_snapshot(
            &Level2ReplayPayload {
                public_base_crc32: 0x1234,
                level1_blake3: space_a,
                confined_records: &[],
                opaque_payload: payload,
            },
            &kek_r,
            &cipher,
            &nonces,
        )
        .expect("lmsr");

        assert_eq!(
            unseal_confined_retained_node(&lmsl, 1, domain_a, &space_a, &kek_m, &cipher, &cipher)
                .unwrap_err(),
            RetainedStoreError::MalformedFrame
        );
        assert_eq!(
            unseal_confined_retained_node(&lmsr, 1, domain_a, &space_a, &kek_m, &cipher, &cipher)
                .unwrap_err(),
            RetainedStoreError::MalformedFrame
        );
        assert!(
            unseal_slot_bytes(
                &lmsn,
                SlotId::SlotA,
                space_a,
                SEAL_SCHEME_XCHACHA20_POLY1305,
                &ring,
                &cipher,
            )
            .is_err()
        );
        assert!(
            unseal_level2_replay_snapshot(
                &lmsn,
                LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek_r,
                &cipher,
            )
            .is_err()
        );
        assert!(
            unseal_level2_replay_snapshot(
                &lmsl,
                LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek_r,
                &cipher,
            )
            .is_err()
        );
        assert!(
            unseal_slot_bytes(
                &lmsr,
                SlotId::SlotA,
                space_a,
                SEAL_SCHEME_XCHACHA20_POLY1305,
                &ring,
                &cipher,
            )
            .is_err()
        );

        // Even if an attacker rewrites LMSR's 4-byte tag to "LMSN", disjoint KW AAD fails closed.
        let mut rewritten = lmsr;
        rewritten[0..4].copy_from_slice(&LMSN_MAGIC);
        rewritten[16..24].copy_from_slice(&domain_a.to_le_bytes());
        assert_eq!(
            unseal_confined_retained_node(
                &rewritten, 1, domain_a, &space_a, &kek_m, &cipher, &cipher,
            )
            .unwrap_err(),
            RetainedStoreError::KeyUnwrapFailed
        );

        // All-zero nonce rejection on both seal and unseal.
        assert_eq!(
            seal_confined_retained_node(&seal_in, &kek_m, &cipher, &ZeroNonceSource).unwrap_err(),
            RetainedStoreError::Crypto(CryptoError::RngFailed)
        );
        let mut zero_kw_nonce = lmsn.clone();
        zero_kw_nonce[56..80].fill(0);
        assert_eq!(
            unseal_confined_retained_node(
                &zero_kw_nonce,
                1,
                domain_a,
                &space_a,
                &kek_m,
                &cipher,
                &cipher,
            )
            .unwrap_err(),
            RetainedStoreError::MalformedFrame
        );
        let mut zero_pl_nonce = lmsn.clone();
        zero_pl_nonce[128..152].fill(0);
        assert_eq!(
            unseal_confined_retained_node(
                &zero_pl_nonce,
                1,
                domain_a,
                &space_a,
                &kek_m,
                &cipher,
                &cipher,
            )
            .unwrap_err(),
            RetainedStoreError::MalformedFrame
        );

        // min_seal_scheme downgrade -> Undefined; future PQ scheme (with 32 B tag) -> Exterior.
        let dg =
            unseal_confined_retained_node(&lmsn, 2, domain_a, &space_a, &kek_m, &cipher, &cipher)
                .unwrap_err();
        assert_eq!(
            dg,
            RetainedStoreError::SealSchemeDowngrade {
                min_required: 2,
                found: 1
            }
        );
        assert_eq!(dg.lacuna(), Lacuna::Undefined);

        let mut future_pq = vec![0u8; 2048 + 4096 + 32];
        future_pq[0..4].copy_from_slice(&LMSN_MAGIC);
        future_pq[4..6].copy_from_slice(&1u16.to_le_bytes());
        future_pq[6..8].copy_from_slice(&3u16.to_le_bytes());
        future_pq[8..10].copy_from_slice(&2048u16.to_le_bytes());
        future_pq[12..16].copy_from_slice(&4096u32.to_le_bytes());
        let pq_err = unseal_confined_retained_node(
            &future_pq, 1, domain_a, &space_a, &kek_m, &cipher, &cipher,
        )
        .unwrap_err();
        assert_eq!(pq_err, RetainedStoreError::UnsupportedSealScheme(3));
        assert_eq!(pq_err.lacuna(), Lacuna::Exterior);

        // Unsupported version & payload bit-flip fail closed.
        let mut bad_ver = lmsn.clone();
        bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert_eq!(
            unseal_confined_retained_node(
                &bad_ver, 1, domain_a, &space_a, &kek_m, &cipher, &cipher
            )
            .unwrap_err(),
            RetainedStoreError::UnsupportedFormatVersion(2)
        );
        let mut flipped = lmsn;
        flipped[LMSN_HEADER_BYTES + 10] ^= 0x01;
        assert_eq!(
            unseal_confined_retained_node(
                &flipped, 1, domain_a, &space_a, &kek_m, &cipher, &cipher
            )
            .unwrap_err(),
            RetainedStoreError::AuthenticationFailed
        );
    }
}
