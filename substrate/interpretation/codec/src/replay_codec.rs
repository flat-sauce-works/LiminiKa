// name: substrate/interpretation/codec/src/replay_codec.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` independent-magic `LMR2` two-tier DEK-wrap AEAD Level-2 replay snapshot codec
//! (`0 unsafe`, `0 float`, `0 std::fs`, `0` external deps, WASM-compatible).
//!
//! Operates over [`DigestPort`], [`AeadCipherPort`], [`TempNonceSource`], [`SlotKek`], and
//! [`LocalBlobStore`], strictly isolated from Per-File Slot Seal (`LMSL`) even under an identical
//! [`SlotKek`].

use std::fmt;

use liminika_liminal::Unclassified;

use crate::framing::{
    AeadCipherPort, AeadScheme, DigestPort, FramingReject, HashScheme, MAX_SEAL_HEADER_BYTES,
    SealFramePolicy, classify_seal_frame,
};
use crate::ports::{
    CryptoError, LocalBlobStore, SlotKek, TempNonceSource, ct_eq_32, ct_is_zero_32,
};
use crate::state_store::{ScrubBytesGuard, ScrubVecGuard, scrub_bytes, scrub_vec_capacity};
use crate::trace_codec::{
    MAX_LEVEL1_TRACE_RECORDS, SHADOW_TRACE_RECORD_BYTES, ShadowTraceRecord, TraceCodecError,
};

/// Independent 4-byte magic for Level-2 AEAD sealed replay snapshots (`b"LMR2"`), strictly
/// disjoint from Per-File Slot Seal (`b"LMSL"`).
pub const LMR2_MAGIC: [u8; 4] = *b"LMR2";
/// Active Level-2 `LMR2` outer envelope format version (`1`).
pub const LMR2_FORMAT_VERSION_V1: u16 = 1;
/// Active Level-2 `LMR2` AEAD seal scheme (`1 = XChaCha20-Poly1305`).
pub const LMR2_SEAL_SCHEME_XCHACHA20_POLY1305: u16 = 1;
/// Exact wire byte size of the naturally 8-byte-aligned `LMR2` plaintext header (`160 B`).
pub const LMR2_HEADER_BYTES: usize = 160;
/// Detached Poly1305 authentication tag byte length (`16 B`).
pub const LMR2_TAG_BYTES: usize = 16;
/// Fixed 4 KiB payload bucket alignment granularity for Level-2 replay snapshots (`4,096 B`).
pub const LMR2_BUCKET_ALIGNMENT: usize = 4_096;
/// Hard ceiling on Level-2 ciphertext bucket bytes (`4 MiB`).
pub const LMR2_MAX_BUCKET_BYTES: usize = 4 * 1024 * 1024;
/// Hard ceiling on total Level-2 `LMR2` envelope bytes.
pub const LMR2_MAX_ENVELOPE_BYTES: u64 =
    (LMR2_HEADER_BYTES + LMR2_MAX_BUCKET_BYTES + LMR2_TAG_BYTES) as u64;
/// Current Level-2 inner plaintext payload schema version (`1`).
pub const LMR2_INNER_SCHEMA_V1: u16 = 1;
/// Fixed header bytes inside Level-2 inner plaintext (`12 B`).
const LMR2_INNER_HEADER_BYTES: usize = 12;

/// Domain separator for Level-2 `LMR2` DEK-wrap AEAD associated data (`21 B`).
pub const DOMAIN_REPLAY_L2_KW_AAD: &[u8] = b"LMNK-V1-REPLAY-L2-KW\0";
/// Domain separator for Level-2 `LMR2` payload AEAD associated data (`18 B`).
pub const DOMAIN_REPLAY_L2_PAYLOAD_AAD: &[u8] = b"LMNK-V1-REPLAY-L2\0";

const LMR2_KW_AAD_BYTES: usize = 21 + 2 + 2 + 4 + 32;
const LMR2_PAYLOAD_AAD_BYTES: usize = 18 + LMR2_HEADER_BYTES;

struct Lmr2Dek {
    bytes: [u8; 32],
}

impl Lmr2Dek {
    fn generate(nonce_source: &dyn TempNonceSource) -> Result<Self, TraceCodecError> {
        let mut raw = nonce_source.next_random_32()?;
        if ct_is_zero_32(&raw) {
            scrub_bytes(&mut raw);
            return Err(TraceCodecError::Crypto(CryptoError::RngFailed));
        }
        let dek = Self { bytes: raw };
        scrub_bytes(&mut raw);
        Ok(dek)
    }

    fn from_unwrapped_zeroizing(raw: &mut [u8; 32]) -> Result<Self, TraceCodecError> {
        if ct_is_zero_32(raw) {
            scrub_bytes(raw);
            return Err(TraceCodecError::KeyUnwrapFailed);
        }
        let dek = Self { bytes: *raw };
        scrub_bytes(raw);
        Ok(dek)
    }

    #[inline(always)]
    const fn as_bytes(&self) -> &[u8; 32] {
        &self.bytes
    }
}

impl Drop for Lmr2Dek {
    fn drop(&mut self) {
        scrub_bytes(&mut self.bytes);
    }
}

/// Parsed `160 B` naturally 8-byte-aligned `LMR2` plaintext outer header (zero host paths, zero
/// wall-clock timestamps, strictly disjoint from `LMSL`).
///
/// Wire layout (`160 B`, self-framed for PQ expansion):
/// - `@0..4`: `b"LMR2"`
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
pub struct Lmr2Header {
    /// Outer envelope format version (`1`).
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

impl Lmr2Header {
    /// Serializes this header into its exact `160 B` canonical little-endian wire layout.
    #[must_use]
    pub fn encode(&self) -> [u8; LMR2_HEADER_BYTES] {
        let mut out = [0u8; LMR2_HEADER_BYTES];
        out[0..4].copy_from_slice(&LMR2_MAGIC);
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

    /// Parses and structurally validates a self-framed `160 B` `LMR2` header fail-closed.
    ///
    /// # Errors
    /// Returns [`TraceCodecError`] on magic mismatch, unsupported version/scheme, invalid
    /// `header_bytes`/`flags`, misaligned bucket length, zero nonce, or non-zero reserved tail.
    pub fn decode(raw: &[u8]) -> Result<Self, TraceCodecError> {
        if raw.len() < 16 || raw[0..4] != LMR2_MAGIC {
            return Err(TraceCodecError::MalformedEnvelope);
        }
        let format_version = u16::from_le_bytes([raw[4], raw[5]]);
        if format_version != LMR2_FORMAT_VERSION_V1 {
            return Err(TraceCodecError::UnsupportedFormatVersion(format_version));
        }
        let seal_scheme_id = u16::from_le_bytes([raw[6], raw[7]]);
        if seal_scheme_id == 0 {
            return Err(TraceCodecError::MalformedEnvelope);
        }
        let header_bytes = u16::from_le_bytes([raw[8], raw[9]]);
        let header_usize = usize::from(header_bytes);
        if !(16..=MAX_SEAL_HEADER_BYTES).contains(&header_usize)
            || !header_usize.is_multiple_of(8)
            || raw.len() < header_usize
        {
            return Err(TraceCodecError::MalformedEnvelope);
        }
        let flags = u16::from_le_bytes([raw[10], raw[11]]);
        if flags != 0 {
            return Err(TraceCodecError::MalformedEnvelope);
        }
        if seal_scheme_id != LMR2_SEAL_SCHEME_XCHACHA20_POLY1305 {
            return Err(TraceCodecError::UnsupportedSealScheme(seal_scheme_id));
        }
        if header_usize != LMR2_HEADER_BYTES {
            return Err(TraceCodecError::MalformedEnvelope);
        }
        let bucket_len = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let bucket_usize = bucket_len as usize;
        if bucket_usize < LMR2_BUCKET_ALIGNMENT
            || !bucket_usize.is_multiple_of(LMR2_BUCKET_ALIGNMENT)
            || bucket_usize > LMR2_MAX_BUCKET_BYTES
        {
            return Err(TraceCodecError::MalformedEnvelope);
        }
        let public_base_crc32 = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
        if raw[20..24] != [0u8; 4] || raw[152..160] != [0u8; 8] {
            return Err(TraceCodecError::MalformedEnvelope);
        }
        let mut level1_blake3 = [0u8; 32];
        level1_blake3.copy_from_slice(&raw[24..56]);
        let mut kw_nonce = [0u8; 24];
        kw_nonce.copy_from_slice(&raw[56..80]);
        let mut kw_ct_and_tag = [0u8; 48];
        kw_ct_and_tag.copy_from_slice(&raw[80..128]);
        let mut payload_nonce = [0u8; 24];
        payload_nonce.copy_from_slice(&raw[128..152]);
        if kw_nonce == [0u8; 24] || payload_nonce == [0u8; 24] {
            return Err(TraceCodecError::MalformedEnvelope);
        }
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
    let cap = records.capacity();
    records.resize(cap, ShadowTraceRecord::empty());
    for rec in records.iter_mut() {
        *rec = ShadowTraceRecord::empty();
        core::hint::black_box(&mut *rec);
    }
    records.clear();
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
        let mut actual = [0u8; 32];
        if digest_port.digest_chunks(HashScheme::Blake3, &[&self.opaque_payload], &mut actual)
            != Ok(32)
        {
            return false;
        }
        ct_eq_32(&actual, expected_blake3)
    }

    /// Deterministically zeroes all sensitive payload and record memory across full capacity.
    pub fn zero_scrub(&mut self) {
        scrub_trace_records_vec(&mut self.confined_records);
        scrub_vec_capacity(&mut self.opaque_payload);
        scrub_bytes(&mut self.level1_blake3);
        self.public_base_crc32 = 0;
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

fn build_lmr2_kw_aad(
    format_version: u16,
    seal_scheme_id: u16,
    public_base_crc32: u32,
    level1_blake3: &[u8; 32],
) -> [u8; LMR2_KW_AAD_BYTES] {
    let mut aad = [0u8; LMR2_KW_AAD_BYTES];
    aad[0..21].copy_from_slice(DOMAIN_REPLAY_L2_KW_AAD);
    aad[21..23].copy_from_slice(&format_version.to_le_bytes());
    aad[23..25].copy_from_slice(&seal_scheme_id.to_le_bytes());
    aad[25..29].copy_from_slice(&public_base_crc32.to_le_bytes());
    aad[29..61].copy_from_slice(level1_blake3);
    aad
}

fn build_lmr2_payload_aad(header_raw: &[u8; LMR2_HEADER_BYTES]) -> [u8; LMR2_PAYLOAD_AAD_BYTES] {
    let mut aad = [0u8; LMR2_PAYLOAD_AAD_BYTES];
    aad[0..18].copy_from_slice(DOMAIN_REPLAY_L2_PAYLOAD_AAD);
    aad[18..LMR2_PAYLOAD_AAD_BYTES].copy_from_slice(header_raw);
    aad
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

/// Seals a Level-2 confined replay snapshot into an independent-magic `LMR2` two-tier DEK-wrap
/// 4 KiB padded AEAD envelope.
///
/// # Errors
/// Returns [`TraceCodecError`] on record/ceiling validation failure, RNG error, or AEAD failure.
pub fn seal_level2_replay_snapshot(
    payload: &Level2ReplayPayload<'_>,
    kek: &SlotKek,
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
    let inner_len = LMR2_INNER_HEADER_BYTES
        .checked_add(rec_bytes_len)
        .and_then(|v| v.checked_add(opaque_payload.len()))
        .ok_or(TraceCodecError::LimitExceeded)?;
    let raw_framed = inner_len
        .checked_add(4)
        .ok_or(TraceCodecError::LimitExceeded)?;
    let bucket_len = raw_framed
        .div_ceil(LMR2_BUCKET_ALIGNMENT)
        .checked_mul(LMR2_BUCKET_ALIGNMENT)
        .ok_or(TraceCodecError::LimitExceeded)?;
    if bucket_len > LMR2_MAX_BUCKET_BYTES {
        return Err(TraceCodecError::LimitExceeded);
    }

    let dek = Lmr2Dek::generate(nonce_source)?;
    let kw_nonce = nonce_source.next_nonce_24()?;
    let payload_nonce = nonce_source.next_nonce_24()?;
    if kw_nonce == [0u8; 24] || payload_nonce == [0u8; 24] {
        return Err(TraceCodecError::Crypto(CryptoError::RngFailed));
    }

    let kw_aad = build_lmr2_kw_aad(
        LMR2_FORMAT_VERSION_V1,
        LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
        public_base_crc32,
        &level1_blake3,
    );
    let mut kw_ct = ScrubBytesGuard::new(*dek.as_bytes());
    let mut kw_tag = [0u8; LMR2_TAG_BYTES];
    let kw_tag_len = aead
        .seal_in_place(
            AeadScheme::XChaCha20Poly1305,
            kek.as_bytes(),
            &kw_nonce,
            &kw_aad,
            kw_ct.as_mut_array(),
            &mut kw_tag,
        )
        .map_err(|e| TraceCodecError::Crypto(CryptoError::from(e)))?;
    if kw_tag_len != LMR2_TAG_BYTES {
        return Err(TraceCodecError::Crypto(CryptoError::MalformedPayload));
    }
    let mut kw_ct_and_tag = [0u8; 48];
    kw_ct_and_tag[0..32].copy_from_slice(kw_ct.as_slice());
    kw_ct_and_tag[32..48].copy_from_slice(&kw_tag);

    let header = Lmr2Header {
        format_version: LMR2_FORMAT_VERSION_V1,
        seal_scheme_id: LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
        header_bytes: LMR2_HEADER_BYTES as u16,
        flags: 0,
        bucket_len: bucket_len as u32,
        public_base_crc32,
        level1_blake3,
        kw_nonce,
        kw_ct_and_tag,
        payload_nonce,
    };
    let header_raw = header.encode();
    let payload_aad = build_lmr2_payload_aad(&header_raw);

    let mut bucket = ScrubVecGuard::zeroed(bucket_len);
    bucket[0..4].copy_from_slice(&(inner_len as u32).to_le_bytes());
    let mut cursor = 4usize;
    bucket[cursor..cursor + 2].copy_from_slice(&LMR2_INNER_SCHEMA_V1.to_le_bytes());
    bucket[cursor + 2..cursor + 4].copy_from_slice(&0u16.to_le_bytes());
    bucket[cursor + 4..cursor + 8].copy_from_slice(&(confined_records.len() as u32).to_le_bytes());
    bucket[cursor + 8..cursor + 12].copy_from_slice(&(opaque_payload.len() as u32).to_le_bytes());
    cursor += LMR2_INNER_HEADER_BYTES;
    for rec in confined_records {
        let encoded = ScrubBytesGuard::new(rec.to_le_bytes()?);
        bucket[cursor..cursor + SHADOW_TRACE_RECORD_BYTES].copy_from_slice(encoded.as_slice());
        cursor += SHADOW_TRACE_RECORD_BYTES;
    }
    bucket[cursor..cursor + opaque_payload.len()].copy_from_slice(opaque_payload);

    let mut tag = [0u8; LMR2_TAG_BYTES];
    let tag_len = aead
        .seal_in_place(
            AeadScheme::XChaCha20Poly1305,
            dek.as_bytes(),
            &payload_nonce,
            &payload_aad,
            &mut bucket,
            &mut tag,
        )
        .map_err(|e| TraceCodecError::Crypto(CryptoError::from(e)))?;
    if tag_len != LMR2_TAG_BYTES {
        return Err(TraceCodecError::Crypto(CryptoError::MalformedPayload));
    }

    let mut out = Vec::with_capacity(LMR2_HEADER_BYTES + bucket_len + LMR2_TAG_BYTES);
    out.extend_from_slice(&header_raw);
    out.extend_from_slice(&bucket);
    out.extend_from_slice(&tag);
    Ok(out)
}

/// Verifies and decrypts a Level-2 `LMR2` replay snapshot under `kek` and `min_seal_scheme`
/// through the single `framing::classify_seal_frame` gate, scrubbing all temporary plaintext
/// buffers on any failure.
///
/// # Errors
/// Returns [`TraceCodecError`] on framing mismatch, scheme downgrade, unsupported future PQ or
/// fork scheme, cross-format `LMSL` rejection, DEK unwrap failure, AEAD authentication failure,
/// non-zero bucket padding, or malformed inner payload.
pub fn unseal_level2_replay_snapshot(
    envelope_bytes: &[u8],
    min_seal_scheme: u16,
    kek: &SlotKek,
    aead: &dyn AeadCipherPort,
) -> Result<ConfinedReplaySnapshot, TraceCodecError> {
    if (envelope_bytes.len() as u64) > LMR2_MAX_ENVELOPE_BYTES {
        return Err(TraceCodecError::LimitExceeded);
    }
    let frame = classify_seal_frame(
        Unclassified::new(envelope_bytes),
        SealFramePolicy {
            magic: LMR2_MAGIC,
            expected_version: LMR2_FORMAT_VERSION_V1,
            active_scheme: LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
            active_header_bytes: LMR2_HEADER_BYTES,
            require_zero_flags: true,
            min_seal_scheme,
            bucket_alignment: LMR2_BUCKET_ALIGNMENT,
            max_bucket_bytes: LMR2_MAX_BUCKET_BYTES,
            tag_bytes: LMR2_TAG_BYTES,
        },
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
        | FramingReject::KeySchemeMismatch { .. } => TraceCodecError::MalformedEnvelope,
    })?
    .into_inner();
    let header = Lmr2Header::decode(frame.header)?;

    let kw_aad = build_lmr2_kw_aad(
        header.format_version,
        header.seal_scheme_id,
        header.public_base_crc32,
        &header.level1_blake3,
    );
    let mut kw_buf = ScrubBytesGuard::zeroed();
    kw_buf
        .as_mut_array()
        .copy_from_slice(&header.kw_ct_and_tag[0..32]);
    let mut kw_tag = [0u8; 16];
    kw_tag.copy_from_slice(&header.kw_ct_and_tag[32..48]);
    if aead
        .open_in_place(
            AeadScheme::XChaCha20Poly1305,
            kek.as_bytes(),
            &header.kw_nonce,
            &kw_aad,
            kw_buf.as_mut_array(),
            &kw_tag,
        )
        .is_err()
    {
        return Err(TraceCodecError::KeyUnwrapFailed);
    }
    let dek = Lmr2Dek::from_unwrapped_zeroizing(kw_buf.as_mut_array())?;

    let mut header_raw = [0u8; LMR2_HEADER_BYTES];
    header_raw.copy_from_slice(frame.header);
    let payload_aad = build_lmr2_payload_aad(&header_raw);

    let mut bucket = ScrubVecGuard::from_slice(frame.bucket);
    let mut payload_tag = [0u8; 16];
    payload_tag.copy_from_slice(frame.tag);

    if aead
        .open_in_place(
            AeadScheme::XChaCha20Poly1305,
            dek.as_bytes(),
            &header.payload_nonce,
            &payload_aad,
            &mut bucket,
            &payload_tag,
        )
        .is_err()
    {
        return Err(TraceCodecError::AuthenticationFailed);
    }

    let inner_len = u32::from_le_bytes([bucket[0], bucket[1], bucket[2], bucket[3]]) as usize;
    let payload_end = match 4usize.checked_add(inner_len) {
        Some(end) if inner_len >= LMR2_INNER_HEADER_BYTES && end <= bucket.len() => end,
        _ => return Err(TraceCodecError::AuthenticationFailed),
    };
    if bucket[payload_end..].iter().any(|&b| b != 0) {
        return Err(TraceCodecError::AuthenticationFailed);
    }

    let (rec_count, opaque_len) = {
        let inner = &bucket[4..payload_end];
        let schema = u16::from_le_bytes([inner[0], inner[1]]);
        let res = u16::from_le_bytes([inner[2], inner[3]]);
        let rec_count = u32::from_le_bytes([inner[4], inner[5], inner[6], inner[7]]) as usize;
        let opaque_len = u32::from_le_bytes([inner[8], inner[9], inner[10], inner[11]]) as usize;
        let expected_inner = rec_count
            .checked_mul(SHADOW_TRACE_RECORD_BYTES)
            .and_then(|v| v.checked_add(LMR2_INNER_HEADER_BYTES))
            .and_then(|v| v.checked_add(opaque_len));
        if schema != LMR2_INNER_SCHEMA_V1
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
    let mut cursor = 4 + LMR2_INNER_HEADER_BYTES;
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

/// Seals and persists a Level-2 `LMR2` replay snapshot via [`LocalBlobStore`] (owner-only ACL +
/// `PathGuard` enforced by the physical realization).
///
/// # Errors
/// Returns [`TraceCodecError`] on sealing or backing-store failure.
pub fn store_level2_replay_blob(
    store: &dyn LocalBlobStore,
    key: &str,
    payload: &Level2ReplayPayload<'_>,
    kek: &SlotKek,
    aead: &dyn AeadCipherPort,
    nonce_source: &dyn TempNonceSource,
) -> Result<usize, TraceCodecError> {
    let sealed = seal_level2_replay_snapshot(payload, kek, aead, nonce_source)?;
    let len = sealed.len();
    store.put_blob(key, &sealed)?;
    Ok(len)
}

/// Loads, verifies binding against `(expected_public_base_crc32, expected_level1_blake3)`, and
/// decrypts a Level-2 `LMR2` replay snapshot from [`LocalBlobStore`].
///
/// # Errors
/// Returns [`TraceCodecError`] if the blob is missing, fails AEAD/framing verification, or does
/// not match the expected Level-1 binding.
pub fn load_level2_replay_blob(
    store: &dyn LocalBlobStore,
    key: &str,
    expected_public_base_crc32: u32,
    expected_level1_blake3: [u8; 32],
    kek: &SlotKek,
    aead: &dyn AeadCipherPort,
) -> Result<ConfinedReplaySnapshot, TraceCodecError> {
    let Some(raw_bytes) = store.get_blob(key, LMR2_MAX_ENVELOPE_BYTES)? else {
        return Err(TraceCodecError::MissingBlob);
    };
    let raw = ScrubVecGuard::new(raw_bytes);
    let snap = unseal_level2_replay_snapshot(&raw, LMR2_SEAL_SCHEME_XCHACHA20_POLY1305, kek, aead)?;
    drop(raw);
    if snap.public_base_crc32 != expected_public_base_crc32
        || !ct_eq_32(&snap.level1_blake3, &expected_level1_blake3)
    {
        return Err(TraceCodecError::BindingMismatch);
    }
    Ok(snap)
}

#[cfg(test)]
mod tests {
    use liminika_liminal::ShadowStatus;

    use super::*;
    use crate::integrity_codec::IntegrityError;
    use crate::ports::{CounterNonceSource, MemoryBlobStore, SlotKeyRing, StorageError};
    use crate::seal::{SlotId, seal_slot_bytes, unseal_slot_bytes};
    use crate::trace_codec::TraceChannel;

    use crate::framing::CoreCryptoError;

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
    fn level2_lmr2_isolates_from_lmsl_under_same_kek_and_fires_all_error_variants() {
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
        let lmr2 =
            seal_level2_replay_snapshot(&l2_payload, &kek, &cipher, &nonces).expect("seal LMR2");

        // Same-KEK cross-format transplant: LMR2 fed to LMSL Slot Seal MUST fail closed.
        assert_eq!(
            unseal_slot_bytes(
                &lmr2,
                SlotId::SlotA,
                [0x77u8; 32],
                crate::seal::SEAL_SCHEME_XCHACHA20_POLY1305,
                &ring,
                &cipher
            )
            .err(),
            Some(crate::seal::SlotSealError::MalformedEnvelope)
        );

        // Same-KEK cross-format transplant: LMSL Slot Seal fed to LMR2 MUST fail closed.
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
                LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::MalformedEnvelope
        );

        // Round-trip + redacted Debug + constant-time opaque payload digest verification.
        let snap = unseal_level2_replay_snapshot(
            &lmr2,
            LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
            &kek,
            &cipher,
        )
        .expect("unseal LMR2");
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
            unseal_level2_replay_snapshot(&lmr2, 2, &kek, &cipher).unwrap_err(),
            TraceCodecError::SealSchemeDowngrade {
                min_required: 2,
                found: 1,
            }
        );

        // Future PQ expanded header (scheme=2, header_bytes=2048) & fork band (0x8001) -> Exterior
        // UnsupportedSealScheme.
        for ext_scheme in [2u16, 0x8001u16] {
            let mut future = vec![0u8; 2048 + LMR2_BUCKET_ALIGNMENT + LMR2_TAG_BYTES];
            future[0..4].copy_from_slice(&LMR2_MAGIC);
            future[4..6].copy_from_slice(&LMR2_FORMAT_VERSION_V1.to_le_bytes());
            future[6..8].copy_from_slice(&ext_scheme.to_le_bytes());
            future[8..10].copy_from_slice(&2048u16.to_le_bytes());
            future[12..16].copy_from_slice(&(LMR2_BUCKET_ALIGNMENT as u32).to_le_bytes());
            assert_eq!(
                unseal_level2_replay_snapshot(
                    &future,
                    LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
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
                &lmr2,
                LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
                &wrong_kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::KeyUnwrapFailed
        );

        // 1-bit flip in ciphertext -> AuthenticationFailed.
        let mut tamper_ct = lmr2.clone();
        tamper_ct[LMR2_HEADER_BYTES + 12] ^= 0x01;
        assert_eq!(
            unseal_level2_replay_snapshot(
                &tamper_ct,
                LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::AuthenticationFailed
        );

        // Unsupported version / scheme / non-zero flags / non-zero reserved tail.
        let mut bad_ver = lmr2.clone();
        bad_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
        assert_eq!(
            unseal_level2_replay_snapshot(
                &bad_ver,
                LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::UnsupportedFormatVersion(99)
        );
        let mut bad_scheme = lmr2.clone();
        bad_scheme[6..8].copy_from_slice(&7u16.to_le_bytes());
        assert_eq!(
            unseal_level2_replay_snapshot(
                &bad_scheme,
                LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::UnsupportedSealScheme(7)
        );
        let mut bad_flags = lmr2.clone();
        bad_flags[10..12].copy_from_slice(&1u16.to_le_bytes());
        assert_eq!(
            unseal_level2_replay_snapshot(
                &bad_flags,
                LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::MalformedEnvelope
        );
        let mut bad_res = lmr2.clone();
        bad_res[159] = 1;
        assert_eq!(
            unseal_level2_replay_snapshot(
                &bad_res,
                LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::MalformedEnvelope
        );

        // LocalBlobStore store + missing + binding mismatch + valid load.
        let blobs = MemoryBlobStore::new();
        assert_eq!(
            load_level2_replay_blob(
                &blobs,
                "replay/missing.lmr2",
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
            "replay/r0.lmr2",
            &l2_payload,
            &kek,
            &cipher,
            &nonces,
        )
        .expect("store blob");
        assert_eq!(stored_len, lmr2.len());
        assert_eq!(
            load_level2_replay_blob(
                &blobs,
                "replay/r0.lmr2",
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
            "replay/r0.lmr2",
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

        // Fire Display across remaining error variants for 100% coverage.
        for err in [
            TraceCodecError::MalformedRecord,
            TraceCodecError::InvalidContainer,
            TraceCodecError::Integrity(IntegrityError::ContentHashMismatch),
            TraceCodecError::Crypto(CryptoError::RngFailed),
            TraceCodecError::Storage(StorageError::LimitExceeded),
            TraceCodecError::MalformedEnvelope,
            TraceCodecError::UnsupportedFormatVersion(2),
            TraceCodecError::UnsupportedSealScheme(2),
            TraceCodecError::SealSchemeDowngrade {
                min_required: 2,
                found: 1,
            },
            TraceCodecError::KeyUnwrapFailed,
            TraceCodecError::AuthenticationFailed,
            TraceCodecError::LimitExceeded,
            TraceCodecError::MissingBlob,
            TraceCodecError::BindingMismatch,
        ] {
            assert!(!err.to_string().is_empty());
        }
    }
}
