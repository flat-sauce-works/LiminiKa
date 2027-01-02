// name: substrate/interpretation/codec/src/replay_codec.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` independent-magic `LMSR` two-tier DEK-wrap AEAD Level-2 replay snapshot codec
//! (`0 unsafe`, `0 float`, `0 std::fs`, `0` external deps, WASM-compatible).
//!
//! Operates over [`DigestPort`], [`AeadCipherPort`], [`TempNonceSource`], [`DekWrapPort`], and
//! [`LocalBlobStore`], strictly isolated from Per-File Slot Seal (`LMSL`) and confined retained
//! nodes (`LMSN`) even under an identical key-wrapping provider.

use std::fmt;

use liminika_liminal::Unclassified;

use crate::aead_seal::{
    AEAD_TAG_BYTES, ParsedWrapEntries, SealCryptoReject, SealDek, active_port_seal_scheme,
    build_variable_payload_aad, compute_padded_bucket_len, encode_single_wrap_header,
    generate_nonzero_nonce_24, open_padded_bucket_xchacha20, parse_single_wrap_envelope,
    parse_single_wrap_tail, seal_prepared_bucket_xchacha20, unwrap_single_dek_from_envelope,
};
use crate::framing::{
    AeadCipherPort, DigestPort, FramingReject, HashScheme, MAX_SEAL_HEADER_BYTES, SealFramePolicy,
    classify_seal_frame,
};
use crate::key_wrap::{
    DekWrapContext, DekWrapError, DekWrapPort, SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305,
};
use crate::ports::{LocalBlobStore, TempNonceSource, ct_eq_32};
use crate::state_store::{ScrubBytesGuard, ScrubVecGuard, scrub_bytes, scrub_vec_capacity};
use crate::trace_codec::{
    MAX_LEVEL1_TRACE_RECORDS, SHADOW_TRACE_RECORD_BYTES, ShadowTraceRecord, TraceCodecError,
};

/// Independent 4-byte magic for Level-2 AEAD sealed replay snapshots (`b"LMSR"`), strictly
/// disjoint from Per-File Slot Seal (`b"LMSL"`) and confined retained nodes (`b"LMSN"`).
pub const LMSR_MAGIC: [u8; 4] = *b"LMSR";
/// Active Level-2 `LMSR` outer seal format version (`1`).
pub const LMSR_FORMAT_VERSION_V1: u16 = 1;
/// Active Level-2 `LMSR` AEAD seal scheme (`1 = XChaCha20-Poly1305`).
pub const LMSR_SEAL_SCHEME_XCHACHA20_POLY1305: u16 = 1;
/// Exact wire byte size of the naturally 8-byte-aligned `LMSR` plaintext header (`160 B`).
pub const LMSR_HEADER_BYTES: usize = 160;
/// Detached Poly1305 authentication tag byte length (`16 B`).
pub const LMSR_TAG_BYTES: usize = AEAD_TAG_BYTES;
/// Fixed 4 KiB payload bucket alignment granularity for Level-2 replay snapshots (`4,096 B`).
pub const LMSR_BUCKET_ALIGNMENT: usize = 4_096;
/// Hard ceiling on Level-2 ciphertext bucket bytes (`4 MiB`).
pub const LMSR_MAX_BUCKET_BYTES: usize = 4 * 1024 * 1024;
/// Hard ceiling on total Level-2 `LMSR` seal bytes (`8,192 B` max header + `4 MiB` + `16 B`).
pub const LMSR_MAX_FRAME_BYTES: u64 =
    (MAX_SEAL_HEADER_BYTES + LMSR_MAX_BUCKET_BYTES + LMSR_TAG_BYTES) as u64;
/// Current Level-2 inner plaintext payload schema version (`1`).
pub const LMSR_INNER_SCHEMA_V1: u16 = 1;
/// Fixed header bytes inside Level-2 inner plaintext (`12 B`).
const LMSR_INNER_HEADER_BYTES: usize = 12;

/// Domain separator for Level-2 `LMSR` DEK-wrap AEAD associated data (`21 B`).
pub const DOMAIN_REPLAY_L2_KW_AAD: &[u8] = b"LMNK-V1-REPLAY-L2-KW\0";
/// Domain separator for Level-2 `LMSR` payload AEAD associated data (`18 B`).
pub const DOMAIN_REPLAY_L2_PAYLOAD_AAD: &[u8] = b"LMNK-V1-REPLAY-L2\0";

fn map_seal_reject(e: SealCryptoReject) -> TraceCodecError {
    match e {
        SealCryptoReject::Crypto(c) => TraceCodecError::Crypto(c),
        SealCryptoReject::KeyProviderUnavailable => TraceCodecError::KeyProviderUnavailable,
        SealCryptoReject::KeyUnwrapFailed | SealCryptoReject::RoleUnavailable(_) => {
            TraceCodecError::KeyUnwrapFailed
        }
        SealCryptoReject::AuthenticationFailed => TraceCodecError::AuthenticationFailed,
        SealCryptoReject::MalformedFrame => TraceCodecError::MalformedFrame,
        SealCryptoReject::LimitExceeded => TraceCodecError::LimitExceeded,
    }
}

fn map_wrap_error_on_seal(e: DekWrapError) -> TraceCodecError {
    match e {
        DekWrapError::ProviderUnavailable => TraceCodecError::KeyProviderUnavailable,
        DekWrapError::AuthenticationFailed | DekWrapError::RoleUnavailable(_) => {
            TraceCodecError::KeyUnwrapFailed
        }
        DekWrapError::InvalidWrappedDek => TraceCodecError::MalformedFrame,
        DekWrapError::Crypto(c) => TraceCodecError::Crypto(c),
    }
}

/// Parsed `160 B` naturally 8-byte-aligned `LMSR` plaintext outer header (zero host paths, zero
/// wall-clock timestamps, strictly disjoint from `LMSL` and `LMSN`).
///
/// Wire layout (`160 B`, self-framed for PQ expansion):
/// - `@0..4`: `b"LMSR"`
/// - `@4..6`: `format_version: u16` (`1`)
/// - `@6..8`: `seal_scheme_id: u16` (`1 = XChaCha20-Poly1305`)
/// - `@8..10`: `header_bytes: u16` (`160`, `% 8 == 0`, `<= 8,192`)
/// - `@10..12`: `flags: u16` (`0`)
/// - `@12..16`: `bucket_len: u32`
/// - `@16..20`: `public_base_crc32: u32`
/// - `@20..24`: `reserved_u32: u32` (`0`)
/// - `@24..56`: `level1_blake3: [u8; 32]`
/// - `@56..80`: `kw_nonce: [u8; 24]`
/// - `@80..128`: `kw_ct_and_tag: [u8; 48]`
/// - `@128..152`: `payload_nonce: [u8; 24]`
/// - `@152..160`: `reserved: [u8; 8]` (`[0; 8]`)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmsrHeader {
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
    /// Bound topology `public_base_crc32`.
    pub public_base_crc32: u32,
    /// Bound Level-1 `LMNK` trace container BLAKE3 digest.
    pub level1_blake3: [u8; 32],
    /// 192-bit nonce for DEK wrap under `SlotKek`.
    pub kw_nonce: [u8; 24],
    /// `32 B` wrapped DEK + `16 B` Poly1305 authentication tag.
    pub kw_ct_and_tag: [u8; 48],
    /// 192-bit nonce for 4 KiB payload bucket AEAD under DEK.
    pub payload_nonce: [u8; 24],
}

impl LmsrHeader {
    /// Serializes this header into its exact `160 B` canonical little-endian wire layout.
    #[must_use]
    pub fn encode(&self) -> [u8; LMSR_HEADER_BYTES] {
        let mut out = [0u8; LMSR_HEADER_BYTES];
        out[0..4].copy_from_slice(&LMSR_MAGIC);
        out[4..6].copy_from_slice(&self.format_version.to_le_bytes());
        out[6..8].copy_from_slice(&self.seal_scheme_id.to_le_bytes());
        out[8..10].copy_from_slice(&self.header_bytes.to_le_bytes());
        out[10..12].copy_from_slice(&self.flags.to_le_bytes());
        out[12..16].copy_from_slice(&self.bucket_len.to_le_bytes());
        out[16..20].copy_from_slice(&self.public_base_crc32.to_le_bytes());
        // @20..24 reserved_u32 == 0
        out[24..56].copy_from_slice(&self.level1_blake3);
        out[56..80].copy_from_slice(&self.kw_nonce);
        out[80..128].copy_from_slice(&self.kw_ct_and_tag);
        out[128..152].copy_from_slice(&self.payload_nonce);
        // @152..160 reserved == [0; 8]
        out
    }

    /// Parses and structurally validates a self-framed `LMSR` header (`160 B` for scheme `1`,
    /// variable aligned `header_bytes <= 8,192 B` for scheme `2`) fail-closed.
    ///
    /// # Errors
    /// Returns [`TraceCodecError`] on magic mismatch, unsupported version/scheme, invalid
    /// `header_bytes`/`flags`, misaligned bucket length, zero nonce, or non-zero reserved/padding
    /// tail.
    pub fn decode(raw: &[u8]) -> Result<Self, TraceCodecError> {
        if raw.len() < 16 || raw[0..4] != LMSR_MAGIC {
            return Err(TraceCodecError::MalformedFrame);
        }
        let format_version = u16::from_le_bytes([raw[4], raw[5]]);
        if format_version != LMSR_FORMAT_VERSION_V1 {
            return Err(TraceCodecError::UnsupportedFormatVersion(format_version));
        }
        let seal_scheme_id = u16::from_le_bytes([raw[6], raw[7]]);
        if seal_scheme_id == 0 {
            return Err(TraceCodecError::MalformedFrame);
        }
        let header_bytes = u16::from_le_bytes([raw[8], raw[9]]);
        let header_usize = usize::from(header_bytes);
        if !(16..=MAX_SEAL_HEADER_BYTES).contains(&header_usize)
            || !header_usize.is_multiple_of(8)
            || raw.len() < header_usize
        {
            return Err(TraceCodecError::MalformedFrame);
        }
        let flags = u16::from_le_bytes([raw[10], raw[11]]);
        if flags != 0 {
            return Err(TraceCodecError::MalformedFrame);
        }
        let bucket_len = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let bucket_usize = bucket_len as usize;
        if bucket_usize < LMSR_BUCKET_ALIGNMENT
            || !bucket_usize.is_multiple_of(LMSR_BUCKET_ALIGNMENT)
            || bucket_usize > LMSR_MAX_BUCKET_BYTES
        {
            return Err(TraceCodecError::MalformedFrame);
        }
        if seal_scheme_id != LMSR_SEAL_SCHEME_XCHACHA20_POLY1305
            && seal_scheme_id != SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305
        {
            return Err(TraceCodecError::UnsupportedSealScheme(seal_scheme_id));
        }
        if header_usize < 56 || raw[20..24] != [0u8; 4] {
            return Err(TraceCodecError::MalformedFrame);
        }
        let public_base_crc32 = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
        let mut level1_blake3 = [0u8; 32];
        level1_blake3.copy_from_slice(&raw[24..56]);
        let wraps = parse_single_wrap_tail(&raw[..header_usize], seal_scheme_id)
            .map_err(map_seal_reject)?;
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
                return Err(TraceCodecError::MalformedFrame);
            }
        };
        Ok(Self {
            format_version,
            seal_scheme_id,
            header_bytes,
            flags,
            bucket_len,
            public_base_crc32,
            level1_blake3,
            kw_nonce,
            kw_ct_and_tag,
            payload_nonce,
        })
    }
}

fn scrub_trace_records_vec(records: &mut Vec<ShadowTraceRecord>) {
    crate::state_store::scrub_vec_full_capacity(records, ShadowTraceRecord::empty());
}

/// Move-only, redacted, zero-scrubbing Level-2 decrypted replay snapshot (`EA-04`).
///
/// ```compile_fail,E0599
/// use liminika_codec::ConfinedReplaySnapshot;
///
/// fn cannot_clone(snap: ConfinedReplaySnapshot) {
///     let _ = snap.clone();
/// }
/// ```
pub struct ConfinedReplaySnapshot {
    public_base_crc32: u32,
    level1_blake3: [u8; 32],
    confined_records: Vec<ShadowTraceRecord>,
    opaque_payload: Vec<u8>,
}

impl ConfinedReplaySnapshot {
    /// Returns the authenticated topology `public_base_crc32`.
    #[inline(always)]
    #[must_use]
    pub const fn public_base_crc32(&self) -> u32 {
        self.public_base_crc32
    }

    /// Constant-time verification of the authenticated Level-1 trace container BLAKE3 digest
    /// without returning a raw byte array out of the confined snapshot.
    #[inline(always)]
    #[must_use]
    pub fn verify_level1_blake3(&self, expected: &[u8; 32]) -> bool {
        ct_eq_32(&self.level1_blake3, expected)
    }

    /// Returns the number of decrypted confined [`ShadowTraceRecord`] entries.
    #[inline(always)]
    #[must_use]
    pub fn confined_record_count(&self) -> usize {
        self.confined_records.len()
    }

    /// Returns the decrypted confined [`ShadowTraceRecord`] at `index` (copying fixed `64 B` POD).
    #[inline(always)]
    #[must_use]
    pub fn confined_record_at(&self, index: usize) -> Option<ShadowTraceRecord> {
        self.confined_records.get(index).copied()
    }

    /// Returns the byte length of the decrypted confined opaque replay payload.
    #[inline(always)]
    #[must_use]
    pub fn opaque_payload_len(&self) -> usize {
        self.opaque_payload.len()
    }

    /// Verifies in constant time that the decrypted opaque payload's BLAKE3 digest equals
    /// `expected_blake3` without returning raw secret bytes across the API boundary.
    #[must_use]
    pub fn verify_opaque_payload_digest(
        &self,
        digest_port: &dyn DigestPort,
        expected_blake3: &[u8; 32],
    ) -> bool {
        let mut actual = ScrubBytesGuard::<32>::zeroed();
        if digest_port.digest_chunks(
            HashScheme::Blake3,
            &[&self.opaque_payload],
            actual.as_mut_array(),
        ) != Ok(32)
        {
            return false;
        }
        ct_eq_32(actual.as_slice(), expected_blake3)
    }

    /// Deterministically zeroes all sensitive payload and record memory across full capacity.
    pub fn zero_scrub(&mut self) {
        scrub_trace_records_vec(&mut self.confined_records);
        scrub_vec_capacity(&mut self.opaque_payload);
        scrub_bytes(&mut self.level1_blake3);
        crate::state_store::scrub_slot_in_place(&mut self.public_base_crc32, 0);
    }
}

impl fmt::Debug for ConfinedReplaySnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedReplaySnapshot([REDACTED])")
    }
}

impl Drop for ConfinedReplaySnapshot {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

/// Borrowed Level-2 replay snapshot payload and binding inputs passed to
/// [`seal_level2_replay_snapshot`] and [`store_level2_replay_blob`].
#[derive(Debug, Clone, Copy)]
pub struct Level2ReplayPayload<'a> {
    /// Bound topology `public_base_crc32`.
    pub public_base_crc32: u32,
    /// Bound Level-1 `LMNK` trace container BLAKE3 digest.
    pub level1_blake3: [u8; 32],
    /// Confined [`ShadowTraceRecord`] slice to seal inside the encrypted bucket.
    pub confined_records: &'a [ShadowTraceRecord],
    /// Optional confined opaque snapshot bytes (e.g., encrypted ingress state).
    pub opaque_payload: &'a [u8],
}

/// Seals a Level-2 confined replay snapshot into an independent-magic `LMSR` two-tier DEK-wrap
/// 4 KiB padded AEAD frame through `keys` (emitting fixed `160 B` scheme `1` for local
/// [`crate::ports::SlotKek`] / [`crate::ports::SlotKeyRing`] or variable-length aligned scheme
/// `2` for non-exposed [`DekWrapPort`] providers).
///
/// # Errors
/// Returns [`TraceCodecError`] on record/ceiling validation failure, key-provider error, RNG
/// error, or AEAD failure.
pub fn seal_level2_replay_snapshot(
    payload: &Level2ReplayPayload<'_>,
    keys: &dyn DekWrapPort,
    aead: &dyn AeadCipherPort,
    nonce_source: &dyn TempNonceSource,
) -> Result<Vec<u8>, TraceCodecError> {
    let public_base_crc32 = payload.public_base_crc32;
    let level1_blake3 = payload.level1_blake3;
    let confined_records = payload.confined_records;
    let opaque_payload = payload.opaque_payload;
    if confined_records.len() > MAX_LEVEL1_TRACE_RECORDS {
        return Err(TraceCodecError::LimitExceeded);
    }
    let rec_bytes_len = confined_records
        .len()
        .checked_mul(SHADOW_TRACE_RECORD_BYTES)
        .ok_or(TraceCodecError::LimitExceeded)?;
    let inner_len = LMSR_INNER_HEADER_BYTES
        .checked_add(rec_bytes_len)
        .and_then(|v| v.checked_add(opaque_payload.len()))
        .ok_or(TraceCodecError::LimitExceeded)?;
    let bucket_len =
        compute_padded_bucket_len(inner_len, LMSR_BUCKET_ALIGNMENT, LMSR_MAX_BUCKET_BYTES)
            .map_err(map_seal_reject)?;

    let seal_scheme_id = active_port_seal_scheme(keys).map_err(map_seal_reject)?;
    let dek = SealDek::generate(nonce_source).map_err(map_seal_reject)?;
    let kw_ctx = DekWrapContext::for_level2_replay(
        LMSR_FORMAT_VERSION_V1,
        seal_scheme_id,
        public_base_crc32,
        level1_blake3,
    )
    .map_err(map_wrap_error_on_seal)?;
    let wrapped_dek = keys
        .wrap_dek(&dek, &kw_ctx, aead, nonce_source)
        .map_err(map_wrap_error_on_seal)?;
    let payload_nonce = generate_nonzero_nonce_24(nonce_source).map_err(map_seal_reject)?;

    let mut prefix56 = [0u8; 56];
    prefix56[0..4].copy_from_slice(&LMSR_MAGIC);
    prefix56[4..6].copy_from_slice(&LMSR_FORMAT_VERSION_V1.to_le_bytes());
    prefix56[6..8].copy_from_slice(&seal_scheme_id.to_le_bytes());
    // @8..10 header_bytes filled by encode_single_wrap_header, @10..12 flags = 0
    prefix56[12..16].copy_from_slice(&(bucket_len as u32).to_le_bytes());
    prefix56[16..20].copy_from_slice(&public_base_crc32.to_le_bytes());
    // @20..24 reserved_u32 = 0
    prefix56[24..56].copy_from_slice(&level1_blake3);

    let header_raw =
        encode_single_wrap_header(&prefix56, seal_scheme_id, &payload_nonce, &wrapped_dek)
            .map_err(map_seal_reject)?;
    let payload_aad = build_variable_payload_aad(DOMAIN_REPLAY_L2_PAYLOAD_AAD, &header_raw);

    let mut bucket = ScrubVecGuard::zeroed(bucket_len);
    bucket[0..4].copy_from_slice(&(inner_len as u32).to_le_bytes());
    let mut cursor = 4usize;
    bucket[cursor..cursor + 2].copy_from_slice(&LMSR_INNER_SCHEMA_V1.to_le_bytes());
    bucket[cursor + 2..cursor + 4].copy_from_slice(&0u16.to_le_bytes());
    bucket[cursor + 4..cursor + 8].copy_from_slice(&(confined_records.len() as u32).to_le_bytes());
    bucket[cursor + 8..cursor + 12].copy_from_slice(&(opaque_payload.len() as u32).to_le_bytes());
    cursor += LMSR_INNER_HEADER_BYTES;
    for rec in confined_records {
        let mut raw_rec = rec.to_le_bytes()?;
        let mut encoded = ScrubBytesGuard::zeroed();
        encoded.copy_from_slice(&raw_rec);
        scrub_bytes(&mut raw_rec);
        bucket[cursor..cursor + SHADOW_TRACE_RECORD_BYTES].copy_from_slice(encoded.as_slice());
        cursor += SHADOW_TRACE_RECORD_BYTES;
    }
    bucket[cursor..cursor + opaque_payload.len()].copy_from_slice(opaque_payload);

    let tag = seal_prepared_bucket_xchacha20(&dek, aead, &payload_nonce, &payload_aad, &mut bucket)
        .map_err(map_seal_reject)?;

    let mut out = Vec::with_capacity(header_raw.len() + bucket_len + LMSR_TAG_BYTES);
    out.extend_from_slice(&header_raw);
    out.extend_from_slice(&bucket);
    out.extend_from_slice(&tag);
    Ok(out)
}

/// Verifies and decrypts a Level-2 `LMSR` replay snapshot (scheme `1` or variable-length scheme
/// `2`) under `keys` and `min_seal_scheme` through the single `framing::classify_seal_frame`
/// gate, scrubbing all temporary plaintext buffers on any failure.
///
/// # Errors
/// Returns [`TraceCodecError`] on framing mismatch, scheme downgrade, unsupported future PQ or
/// fork scheme, cross-format `LMSL`/`LMSN` rejection, key-provider outage, DEK unwrap failure,
/// AEAD authentication failure, non-zero bucket padding, or malformed inner payload.
pub fn unseal_level2_replay_snapshot(
    frame_bytes: &[u8],
    min_seal_scheme: u16,
    keys: &dyn DekWrapPort,
    aead: &dyn AeadCipherPort,
) -> Result<ConfinedReplaySnapshot, TraceCodecError> {
    if min_seal_scheme == 0 {
        return Err(TraceCodecError::UnsupportedSealScheme(0));
    }
    if (frame_bytes.len() as u64) > LMSR_MAX_FRAME_BYTES {
        return Err(TraceCodecError::LimitExceeded);
    }
    let frame = classify_seal_frame(
        Unclassified::new(frame_bytes),
        SealFramePolicy::for_lmsr(min_seal_scheme),
    )
    .map_err(|rej| match rej {
        FramingReject::UnsupportedVersion(v) => TraceCodecError::UnsupportedFormatVersion(v),
        FramingReject::SchemeDowngrade {
            min_required,
            found,
        } => TraceCodecError::SealSchemeDowngrade {
            min_required,
            found,
        },
        FramingReject::UnsupportedScheme(s) => TraceCodecError::UnsupportedSealScheme(s),
        FramingReject::Malformed
        | FramingReject::MissingRequired
        | FramingReject::KeySchemeMismatch { .. } => TraceCodecError::MalformedFrame,
    })?
    .into_inner();
    let header = LmsrHeader::decode(frame.header)?;
    let env = parse_single_wrap_envelope(frame).map_err(map_seal_reject)?;

    let kw_ctx = DekWrapContext::for_level2_replay(
        header.format_version,
        header.seal_scheme_id,
        header.public_base_crc32,
        header.level1_blake3,
    )
    .map_err(map_wrap_error_on_seal)?;
    let dek =
        unwrap_single_dek_from_envelope(&env, &kw_ctx, keys, aead).map_err(map_seal_reject)?;
    let payload_aad = env.build_payload_aad(DOMAIN_REPLAY_L2_PAYLOAD_AAD);

    let (mut bucket, payload_end) = open_padded_bucket_xchacha20(
        &dek,
        aead,
        env.payload_nonce(),
        &payload_aad,
        env.bucket,
        env.tag,
        LMSR_INNER_HEADER_BYTES,
    )
    .map_err(map_seal_reject)?;

    let (rec_count, opaque_len) = {
        let inner = &bucket[4..payload_end];
        let schema = u16::from_le_bytes([inner[0], inner[1]]);
        let res = u16::from_le_bytes([inner[2], inner[3]]);
        let rec_count = u32::from_le_bytes([inner[4], inner[5], inner[6], inner[7]]) as usize;
        let opaque_len = u32::from_le_bytes([inner[8], inner[9], inner[10], inner[11]]) as usize;
        let expected_inner = rec_count
            .checked_mul(SHADOW_TRACE_RECORD_BYTES)
            .and_then(|v| v.checked_add(LMSR_INNER_HEADER_BYTES))
            .and_then(|v| v.checked_add(opaque_len));
        if schema != LMSR_INNER_SCHEMA_V1
            || res != 0
            || rec_count > MAX_LEVEL1_TRACE_RECORDS
            || expected_inner != Some(inner.len())
        {
            return Err(TraceCodecError::MalformedRecord);
        }
        (rec_count, opaque_len)
    };

    struct ScrubRecordsGuard(Vec<ShadowTraceRecord>);
    impl Drop for ScrubRecordsGuard {
        fn drop(&mut self) {
            scrub_trace_records_vec(&mut self.0);
        }
    }

    let mut confined_records = ScrubRecordsGuard(Vec::with_capacity(rec_count));
    let mut cursor = 4 + LMSR_INNER_HEADER_BYTES;
    for _ in 0..rec_count {
        let rec =
            ShadowTraceRecord::from_le_bytes(&bucket[cursor..cursor + SHADOW_TRACE_RECORD_BYTES])?;
        confined_records.0.push(rec);
        cursor += SHADOW_TRACE_RECORD_BYTES;
    }

    // In-place shift avoids a second multi-MiB copy while scrubbing trailing bytes immediately.
    bucket.copy_within(cursor..cursor + opaque_len, 0);
    scrub_bytes(&mut bucket[opaque_len..]);
    bucket.truncate(opaque_len);
    let opaque_payload = bucket.into_inner();
    let records = core::mem::take(&mut confined_records.0);

    Ok(ConfinedReplaySnapshot {
        public_base_crc32: header.public_base_crc32,
        level1_blake3: header.level1_blake3,
        confined_records: records,
        opaque_payload,
    })
}

/// Seals and persists a Level-2 `LMSR` replay snapshot via [`LocalBlobStore`] (owner-only ACL +
/// `PathGuard` enforced by the physical realization).
///
/// # Errors
/// Returns [`TraceCodecError`] on sealing or backing-store failure.
pub fn store_level2_replay_blob(
    store: &dyn LocalBlobStore,
    key: &str,
    payload: &Level2ReplayPayload<'_>,
    keys: &dyn DekWrapPort,
    aead: &dyn AeadCipherPort,
    nonce_source: &dyn TempNonceSource,
) -> Result<usize, TraceCodecError> {
    let rel_key = crate::path_policy::ValidatedRelKey::parse(key)
        .map_err(crate::ports::StorageError::from)?;
    let sealed = seal_level2_replay_snapshot(payload, keys, aead, nonce_source)?;
    let len = sealed.len();
    store.put_blob(&rel_key, &sealed)?;
    Ok(len)
}

/// Loads, verifies binding against `(expected_public_base_crc32, expected_level1_blake3)`, and
/// decrypts a Level-2 `LMSR` replay snapshot from [`LocalBlobStore`] enforcing `min_seal_scheme`
/// fail-closed (rejecting `min_seal_scheme == 0` with [`TraceCodecError::UnsupportedSealScheme`]
/// and any lower-scheme blob with [`TraceCodecError::SealSchemeDowngrade`]).
///
/// # Errors
/// Returns [`TraceCodecError`] if `min_seal_scheme == 0`, the blob is missing, fails AEAD/framing
/// or scheme-floor verification, or does not match the expected Level-1 binding.
pub fn load_level2_replay_blob_with_min_scheme(
    store: &dyn LocalBlobStore,
    key: &str,
    min_seal_scheme: u16,
    expected_public_base_crc32: u32,
    expected_level1_blake3: [u8; 32],
    keys: &dyn DekWrapPort,
    aead: &dyn AeadCipherPort,
) -> Result<ConfinedReplaySnapshot, TraceCodecError> {
    if min_seal_scheme == 0 {
        return Err(TraceCodecError::UnsupportedSealScheme(0));
    }
    let rel_key = crate::path_policy::ValidatedRelKey::parse(key)
        .map_err(crate::ports::StorageError::from)?;
    let Some(raw_bytes) = store.get_blob(&rel_key, LMSR_MAX_FRAME_BYTES)? else {
        return Err(TraceCodecError::MissingBlob);
    };
    let raw = ScrubVecGuard::new(raw_bytes);
    let snap = unseal_level2_replay_snapshot(&raw, min_seal_scheme, keys, aead)?;
    drop(raw);
    if snap.public_base_crc32 != expected_public_base_crc32
        || !ct_eq_32(&snap.level1_blake3, &expected_level1_blake3)
    {
        return Err(TraceCodecError::BindingMismatch);
    }
    Ok(snap)
}

/// Loads, verifies binding against `(expected_public_base_crc32, expected_level1_blake3)`, and
/// decrypts a Level-2 `LMSR` replay snapshot from [`LocalBlobStore`] under the default scheme `1`
/// floor. Use [`load_level2_replay_blob_with_min_scheme`] to enforce scheme-`2` downgrade
/// rejection.
///
/// # Errors
/// Returns [`TraceCodecError`] if the blob is missing, fails AEAD/framing verification, or does
/// not match the expected Level-1 binding.
pub fn load_level2_replay_blob(
    store: &dyn LocalBlobStore,
    key: &str,
    expected_public_base_crc32: u32,
    expected_level1_blake3: [u8; 32],
    keys: &dyn DekWrapPort,
    aead: &dyn AeadCipherPort,
) -> Result<ConfinedReplaySnapshot, TraceCodecError> {
    load_level2_replay_blob_with_min_scheme(
        store,
        key,
        LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
        expected_public_base_crc32,
        expected_level1_blake3,
        keys,
        aead,
    )
}

#[cfg(test)]
mod tests {
    use liminika_liminal::ShadowStatus;

    use super::*;
    use crate::ports::SlotKek;
    use crate::ports::{CounterNonceSource, MemoryBlobStore, SlotKeyRing};
    use crate::seal::{SlotId, seal_slot_bytes, unseal_slot_bytes};
    use crate::trace_codec::TraceChannel;

    use crate::framing::{AeadScheme, CoreCryptoError};
    use crate::ports::CryptoError;

    /// Pure deterministic test-only cipher implementing `DigestPort` + `AeadCipherPort` for `R1`
    /// replay codec unit tests (real XChaCha20-Poly1305 + BLAKE3 E2E lives in
    /// `apps/liminika/cli/tests/`).
    struct TestReplayCipher;

    fn fnv_mix(seed: u64, data: &[u8]) -> u64 {
        let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
        for &b in data {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h
    }

    impl TestReplayCipher {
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

    impl DigestPort for TestReplayCipher {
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

    impl AeadCipherPort for TestReplayCipher {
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
            let ks_seed = self.digest_32(&[b"KS", key, nonce]);
            for (i, b) in buffer.iter_mut().enumerate() {
                let mask = ks_seed[i % 32] ^ ((i.wrapping_mul(31)) as u8);
                *b ^= mask;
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
            let ks_seed = self.digest_32(&[b"KS", key, nonce]);
            for (i, b) in buffer.iter_mut().enumerate() {
                let mask = ks_seed[i % 32] ^ ((i.wrapping_mul(31)) as u8);
                *b ^= mask;
            }
            Ok(())
        }
    }

    #[test]
    fn level2_lmsr_isolates_from_lmsl_under_same_kek_and_fires_all_error_variants() {
        let cipher = TestReplayCipher;
        let nonces = CounterNonceSource::new(100);
        let mut kek_raw_1 = [0xA5u8; 32];
        let mut wrong_raw = [0x5Au8; 32];
        let mut kek_raw_2 = [0xA5u8; 32];
        let kek = SlotKek::from_bytes_zeroizing(&mut kek_raw_1).expect("kek");
        let wrong_kek = SlotKek::from_bytes_zeroizing(&mut wrong_raw).expect("wrong kek");
        let ring = SlotKeyRing::new(
            SlotKek::from_bytes_zeroizing(&mut kek_raw_2).expect("ring kek"),
            None,
        )
        .expect("ring");

        let mut rec = ShadowTraceRecord::empty();
        rec.step_index = 4;
        rec.space_id = 9;
        rec.channel = TraceChannel::Critical.code();
        rec.shadow_status = ShadowStatus::Evaluated.code();
        rec.outcome_lacuna = 1;
        rec.selected_slot = 0;
        let l1_digest = [0x33u8; 32];
        let secret_payload = b"confined-level2-replay-witness";

        let l2_payload = Level2ReplayPayload {
            public_base_crc32: 0xCAFE_BABE,
            level1_blake3: l1_digest,
            confined_records: &[rec],
            opaque_payload: secret_payload,
        };
        let lmsr =
            seal_level2_replay_snapshot(&l2_payload, &kek, &cipher, &nonces).expect("seal LMSR");

        // Same-KEK cross-format transplant: LMSR fed to LMSL Slot Seal MUST fail closed.
        assert_eq!(
            unseal_slot_bytes(
                &lmsr,
                SlotId::SlotA,
                [0x77u8; 32],
                crate::seal::SEAL_SCHEME_XCHACHA20_POLY1305,
                &ring,
                &cipher
            )
            .err(),
            Some(crate::seal::SlotSealError::MalformedFrame)
        );

        // Same-KEK cross-format transplant: LMSL Slot Seal fed to LMSR MUST fail closed.
        let lmsl = seal_slot_bytes(
            b"inner-lmnk-placeholder",
            SlotId::SlotA,
            1,
            [0x77u8; 32],
            &ring,
            &cipher,
            &nonces,
        )
        .expect("seal LMSL");
        assert_eq!(
            unseal_level2_replay_snapshot(
                &lmsl,
                LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::MalformedFrame
        );

        // Round-trip + redacted Debug + constant-time opaque payload digest verification.
        let snap = unseal_level2_replay_snapshot(
            &lmsr,
            LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
            &kek,
            &cipher,
        )
        .expect("unseal LMSR");
        assert_eq!(format!("{snap:?}"), "ConfinedReplaySnapshot([REDACTED])");
        assert_eq!(snap.public_base_crc32(), 0xCAFE_BABE);
        assert!(snap.verify_level1_blake3(&l1_digest));
        assert!(!snap.verify_level1_blake3(&[0u8; 32]));
        assert_eq!(snap.confined_record_count(), 1);
        assert_eq!(snap.confined_record_at(0), Some(rec));
        assert_eq!(snap.opaque_payload_len(), secret_payload.len());
        let mut expected_opaque_hash = [0u8; 32];
        assert_eq!(
            cipher.digest_chunks(
                HashScheme::Blake3,
                &[secret_payload],
                &mut expected_opaque_hash
            ),
            Ok(32)
        );
        assert!(snap.verify_opaque_payload_digest(&cipher, &expected_opaque_hash));

        // Scheme downgrade (min_seal_scheme = 2 vs active 1) -> SealSchemeDowngrade.
        assert_eq!(
            unseal_level2_replay_snapshot(&lmsr, 2, &kek, &cipher).unwrap_err(),
            TraceCodecError::SealSchemeDowngrade {
                min_required: 2,
                found: 1,
            }
        );

        // Future PQ expanded header (scheme=3, header_bytes=2048) & fork band (0x8001) -> Exterior
        // UnsupportedSealScheme.
        for ext_scheme in [3u16, 0x8001u16] {
            let mut future = vec![0u8; 2048 + LMSR_BUCKET_ALIGNMENT + LMSR_TAG_BYTES];
            future[0..4].copy_from_slice(&LMSR_MAGIC);
            future[4..6].copy_from_slice(&LMSR_FORMAT_VERSION_V1.to_le_bytes());
            future[6..8].copy_from_slice(&ext_scheme.to_le_bytes());
            future[8..10].copy_from_slice(&2048u16.to_le_bytes());
            future[12..16].copy_from_slice(&(LMSR_BUCKET_ALIGNMENT as u32).to_le_bytes());
            assert_eq!(
                unseal_level2_replay_snapshot(
                    &future,
                    LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
                    &kek,
                    &cipher
                )
                .unwrap_err(),
                TraceCodecError::UnsupportedSealScheme(ext_scheme)
            );
        }

        // Wrong KEK -> KeyUnwrapFailed.
        assert_eq!(
            unseal_level2_replay_snapshot(
                &lmsr,
                LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
                &wrong_kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::KeyUnwrapFailed
        );

        // 1-bit flip in ciphertext -> AuthenticationFailed.
        let mut tamper_ct = lmsr.clone();
        tamper_ct[LMSR_HEADER_BYTES + 12] ^= 0x01;
        assert_eq!(
            unseal_level2_replay_snapshot(
                &tamper_ct,
                LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::AuthenticationFailed
        );

        // Unsupported version / scheme / non-zero flags / non-zero reserved tail.
        let mut bad_ver = lmsr.clone();
        bad_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
        assert_eq!(
            unseal_level2_replay_snapshot(
                &bad_ver,
                LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::UnsupportedFormatVersion(99)
        );
        let mut bad_scheme = lmsr.clone();
        bad_scheme[6..8].copy_from_slice(&7u16.to_le_bytes());
        assert_eq!(
            unseal_level2_replay_snapshot(
                &bad_scheme,
                LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::UnsupportedSealScheme(7)
        );
        let mut bad_flags = lmsr.clone();
        bad_flags[10..12].copy_from_slice(&1u16.to_le_bytes());
        assert_eq!(
            unseal_level2_replay_snapshot(
                &bad_flags,
                LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::MalformedFrame
        );
        let mut bad_res = lmsr.clone();
        bad_res[159] = 1;
        assert_eq!(
            unseal_level2_replay_snapshot(
                &bad_res,
                LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::MalformedFrame
        );

        // LocalBlobStore store + missing + binding mismatch + valid load.
        let blobs = MemoryBlobStore::new();
        assert_eq!(
            load_level2_replay_blob(
                &blobs,
                "replay/missing.lmsr",
                0xCAFE_BABE,
                l1_digest,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::MissingBlob
        );
        let stored_len = store_level2_replay_blob(
            &blobs,
            "replay/r0.lmsr",
            &l2_payload,
            &kek,
            &cipher,
            &nonces,
        )
        .expect("store blob");
        assert_eq!(stored_len, lmsr.len());
        assert_eq!(
            load_level2_replay_blob(
                &blobs,
                "replay/r0.lmsr",
                0xDEAD_BEEF,
                l1_digest,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::BindingMismatch
        );
        let mut loaded = load_level2_replay_blob(
            &blobs,
            "replay/r0.lmsr",
            0xCAFE_BABE,
            l1_digest,
            &kek,
            &cipher,
        )
        .expect("load blob");
        assert_eq!(loaded.confined_record_at(0), Some(rec));
        loaded.zero_scrub();
        assert_eq!(loaded.confined_record_count(), 0);
        assert_eq!(loaded.opaque_payload_len(), 0);
        assert_eq!(loaded.public_base_crc32(), 0);
        assert!(!loaded.verify_level1_blake3(&l1_digest));

        // Real production paths for TraceCodecError::{Crypto, Storage, LimitExceeded}.
        struct FailingNonceSource;
        impl TempNonceSource for FailingNonceSource {
            fn next_nonce_16(&self) -> Result<[u8; 16], CryptoError> {
                Err(CryptoError::RngFailed)
            }
            fn next_nonce_24(&self) -> Result<[u8; 24], CryptoError> {
                Err(CryptoError::RngFailed)
            }
            fn next_random_32(&self) -> Result<[u8; 32], CryptoError> {
                Err(CryptoError::RngFailed)
            }
        }
        assert_eq!(
            seal_level2_replay_snapshot(&l2_payload, &kek, &cipher, &FailingNonceSource)
                .unwrap_err(),
            TraceCodecError::Crypto(CryptoError::RngFailed)
        );
        assert!(matches!(
            store_level2_replay_blob(
                &blobs,
                "../escape.lmsr",
                &l2_payload,
                &kek,
                &cipher,
                &nonces,
            ),
            Err(TraceCodecError::Storage(_))
        ));
        let oversized = vec![0xAAu8; LMSR_MAX_BUCKET_BYTES + 1];
        let oversized_payload = Level2ReplayPayload {
            public_base_crc32: 0x0102_0304,
            level1_blake3: l1_digest,
            confined_records: &[],
            opaque_payload: &oversized,
        };
        assert_eq!(
            seal_level2_replay_snapshot(&oversized_payload, &kek, &cipher, &nonces).unwrap_err(),
            TraceCodecError::LimitExceeded
        );
    }

    #[test]
    fn load_level2_replay_blob_with_min_scheme_rejects_zero_and_scheme1_downgrade() {
        use crate::key_wrap::{
            DekWrapContext, DekWrapError, SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305, WrapKeyRole,
            WrappedDek,
        };

        struct Scheme2ReplayWrap([u8; 32]);
        impl DekWrapPort for Scheme2ReplayWrap {
            fn supports_role(&self, role: WrapKeyRole) -> bool {
                role == WrapKeyRole::Primary
            }
            fn wrap_dek(
                &self,
                dek: &SealDek,
                ctx: &DekWrapContext,
                aead: &dyn AeadCipherPort,
                nonces: &dyn TempNonceSource,
            ) -> Result<WrappedDek, DekWrapError> {
                let n = nonces.next_nonce_24()?;
                let mut ct = *dek.as_bytes();
                let mut tag = [0u8; 16];
                aead.seal_in_place(
                    AeadScheme::XChaCha20Poly1305,
                    &self.0,
                    &n,
                    ctx.canonical_aad(),
                    &mut ct,
                    &mut tag,
                )
                .map_err(|e| DekWrapError::Crypto(e.into()))?;
                let mut raw = Vec::with_capacity(72);
                raw.extend_from_slice(&n);
                raw.extend_from_slice(&ct);
                raw.extend_from_slice(&tag);
                WrappedDek::try_new(raw)
            }
            fn unwrap_dek(
                &self,
                wrapped: &WrappedDek,
                ctx: &DekWrapContext,
                aead: &dyn AeadCipherPort,
            ) -> Result<SealDek, DekWrapError> {
                let b = wrapped.as_bytes();
                if b.len() != 72 {
                    return Err(DekWrapError::InvalidWrappedDek);
                }
                let mut n = [0u8; 24];
                n.copy_from_slice(&b[0..24]);
                let mut pt = [0u8; 32];
                pt.copy_from_slice(&b[24..56]);
                if aead
                    .open_in_place(
                        AeadScheme::XChaCha20Poly1305,
                        &self.0,
                        &n,
                        ctx.canonical_aad(),
                        &mut pt,
                        &b[56..72],
                    )
                    .is_err()
                {
                    scrub_bytes(&mut pt);
                    return Err(DekWrapError::AuthenticationFailed);
                }
                SealDek::from_bytes_zeroizing(&mut pt)
                    .map_err(|_| DekWrapError::AuthenticationFailed)
            }
        }

        let cipher = TestReplayCipher;
        let nonces = CounterNonceSource::new(711);
        let mut raw_k1 = [0x21u8; 32];
        let kek1 = SlotKek::from_bytes_zeroizing(&mut raw_k1).expect("kek1");
        let wrap2 = Scheme2ReplayWrap([0x62u8; 32]);
        let blobs = MemoryBlobStore::new();
        let l1_digest = [0x44u8; 32];
        let payload = Level2ReplayPayload {
            public_base_crc32: 0x1234_5678,
            level1_blake3: l1_digest,
            confined_records: &[],
            opaque_payload: b"confined-replay-opaque",
        };
        let expected_opaque_digest = cipher.digest_32(&[payload.opaque_payload]);

        store_level2_replay_blob(&blobs, "replay/s1.lmsr", &payload, &kek1, &cipher, &nonces)
            .expect("store scheme 1");
        store_level2_replay_blob(&blobs, "replay/s2.lmsr", &payload, &wrap2, &cipher, &nonces)
            .expect("store scheme 2");

        // 1. min_seal_scheme == 0 fails closed on both direct unseal and blob load paths.
        let raw_s1 = blobs
            .get_blob(
                &crate::path_policy::ValidatedRelKey::parse("replay/s1.lmsr").expect("key"),
                LMSR_MAX_FRAME_BYTES,
            )
            .expect("get s1")
            .expect("s1 present");
        assert_eq!(
            unseal_level2_replay_snapshot(&raw_s1, 0, &kek1, &cipher).unwrap_err(),
            TraceCodecError::UnsupportedSealScheme(0)
        );
        assert_eq!(
            load_level2_replay_blob_with_min_scheme(
                &blobs,
                "replay/s1.lmsr",
                0,
                0x1234_5678,
                l1_digest,
                &kek1,
                &cipher,
            )
            .unwrap_err(),
            TraceCodecError::UnsupportedSealScheme(0)
        );

        // 2. Scheme-1 blob rejected under min_seal_scheme == 2.
        assert_eq!(
            load_level2_replay_blob_with_min_scheme(
                &blobs,
                "replay/s1.lmsr",
                SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305,
                0x1234_5678,
                l1_digest,
                &kek1,
                &cipher,
            )
            .unwrap_err(),
            TraceCodecError::SealSchemeDowngrade {
                min_required: SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305,
                found: LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
            }
        );

        // 3. Scheme-2 blob accepted under min_seal_scheme == 2 and passes scrubbed digest check.
        let snap2 = load_level2_replay_blob_with_min_scheme(
            &blobs,
            "replay/s2.lmsr",
            SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305,
            0x1234_5678,
            l1_digest,
            &wrap2,
            &cipher,
        )
        .expect("load scheme 2");
        assert!(snap2.verify_opaque_payload_digest(&cipher, &expected_opaque_digest));
        assert!(!snap2.verify_opaque_payload_digest(&cipher, &[0xFFu8; 32]));
    }
}
