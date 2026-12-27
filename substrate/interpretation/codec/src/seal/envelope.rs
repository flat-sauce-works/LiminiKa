// name: substrate/interpretation/codec/src/seal/envelope.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Natural 8-byte-aligned `224 B` `LMSL` outer envelope codec, 4 KiB zero-padded payload bucketing,
//! and double-AAD XChaCha20-Poly1305 seal/unseal (`0` external deps, `0 unsafe`, WASM).

use liminika_liminal::Unclassified;

use crate::framing::{
    AeadCipherPort, AeadScheme, FramingReject, MAX_SEAL_HEADER_BYTES, SealFramePolicy,
    classify_seal_frame,
};
use crate::ports::{CryptoError, KeyProvider, TempNonceSource, ct_eq_32, ct_is_zero_32};
use crate::seal::{
    DOMAIN_KEYWRAP_AAD, DOMAIN_SEAL_PAYLOAD_AAD, KEYWRAP_FLAG_PRIMARY, KEYWRAP_FLAG_RECOVERY,
    KEYWRAP_KNOWN_FLAGS, LMSL_BUCKET_ALIGNMENT, LMSL_FORMAT_VERSION_V1, LMSL_HEADER_BYTES,
    LMSL_KEYWRAP_ENTRY_BYTES, LMSL_MAGIC, LMSL_MAX_BUCKET_BYTES, LMSL_TAG_BYTES,
    SEAL_SCHEME_XCHACHA20_POLY1305, SlotId, SlotSealError,
};
use crate::state_store::{ScrubBytesGuard, ScrubVecGuard, scrub_bytes, scrub_vec_capacity};

const KEYWRAP_AAD_BYTES: usize = 62;
const PAYLOAD_AAD_BYTES: usize = 17 + LMSL_HEADER_BYTES;

/// Move-only zero-scrubbing 256-bit per-save Data Encryption Key (DEK).
struct DataEncryptionKey {
    bytes: [u8; 32],
}

impl DataEncryptionKey {
    fn generate(nonce_source: &dyn TempNonceSource) -> Result<Self, SlotSealError> {
        let mut raw = nonce_source.next_random_32()?;
        if ct_is_zero_32(&raw) {
            scrub_bytes(&mut raw);
            return Err(SlotSealError::Crypto(crate::ports::CryptoError::RngFailed));
        }
        let dek = Self { bytes: raw };
        scrub_bytes(&mut raw);
        Ok(dek)
    }

    fn from_unwrapped_zeroizing(raw: &mut [u8; 32]) -> Result<Self, SlotSealError> {
        if ct_is_zero_32(raw) {
            scrub_bytes(raw);
            return Err(SlotSealError::KeyUnwrapFailed);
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

impl Drop for DataEncryptionKey {
    fn drop(&mut self) {
        scrub_bytes(&mut self.bytes);
    }
}

/// One `72 B` wrapped-DEK entry (`24 B` nonce + `32 B` wrapped DEK + `16 B` Poly1305 tag).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyWrapEntry {
    /// 192-bit XChaCha20-Poly1305 nonce (`[0; 24]` iff absent).
    pub nonce: [u8; 24],
    /// `32 B` encrypted DEK followed by `16 B` Poly1305 authentication tag (`[0; 48]` iff absent).
    pub ct_and_tag: [u8; 48],
}

impl KeyWrapEntry {
    /// Zeroed empty entry mandated for absent `KeyWrap` slots.
    pub const EMPTY: Self = Self {
        nonce: [0u8; 24],
        ct_and_tag: [0u8; 48],
    };

    #[inline]
    fn is_all_zero(&self) -> bool {
        self.nonce == [0u8; 24] && self.ct_and_tag == [0u8; 48]
    }
}

/// Parsed `224 B` naturally 8-byte-aligned `LMSL` outer plaintext header.
///
/// Strictly omits `topology_crc32`, `rel_path`, wall-clock timestamps, and raw space names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmslHeader {
    /// Outer envelope format version (`1`).
    pub format_version: u16,
    /// AEAD seal scheme (`1 = XChaCha20-Poly1305`).
    pub seal_scheme_id: u16,
    /// Physical slot role (`SlotA`, `SlotB`, or `Export`, `@10`).
    pub slot_id: SlotId,
    /// Presence bitmask (`bit 0 = KeyWrap[0]`, `bit 1 = KeyWrap[1]`, `@11`).
    pub keywrap_flags: u8,
    /// Self-framed plaintext header byte length (`224 B` for `seal_scheme_id == 1`, `@8..10`).
    pub header_bytes: u16,
    /// Ciphertext bucket byte length (positive multiple of `4,096 B`).
    pub bucket_len: u32,
    /// Strictly positive monotonic save sequence (`>= 1`).
    pub save_seq: u64,
    /// Pathless 256-bit `space_binding_blake3`.
    pub space_binding_blake3: [u8; 32],
    /// Two fixed `72 B` wrapped-DEK entries (`[0]` Primary Device KEK, `[1]` Recovery Portable KEK).
    pub key_wrap: [KeyWrapEntry; 2],
    /// 192-bit XChaCha20-Poly1305 payload nonce.
    pub payload_nonce: [u8; 24],
}

impl LmslHeader {
    /// Serializes this header into its exact canonical `224 B` Little-Endian wire layout.
    #[must_use]
    pub fn encode(&self) -> [u8; LMSL_HEADER_BYTES] {
        let mut out = [0u8; LMSL_HEADER_BYTES];
        out[0..4].copy_from_slice(&LMSL_MAGIC);
        out[4..6].copy_from_slice(&self.format_version.to_le_bytes());
        out[6..8].copy_from_slice(&self.seal_scheme_id.to_le_bytes());
        out[8..10].copy_from_slice(&self.header_bytes.to_le_bytes());
        out[10] = self.slot_id.code();
        out[11] = self.keywrap_flags;
        out[12..16].copy_from_slice(&self.bucket_len.to_le_bytes());
        out[16..24].copy_from_slice(&self.save_seq.to_le_bytes());
        out[24..56].copy_from_slice(&self.space_binding_blake3);
        out[56..80].copy_from_slice(&self.key_wrap[0].nonce);
        out[80..128].copy_from_slice(&self.key_wrap[0].ct_and_tag);
        out[128..152].copy_from_slice(&self.key_wrap[1].nonce);
        out[152..200].copy_from_slice(&self.key_wrap[1].ct_and_tag);
        out[200..224].copy_from_slice(&self.payload_nonce);
        out
    }

    /// Parses and structurally validates a self-framed `224 B` `LMSL` header fail-closed.
    ///
    /// # Errors
    /// Returns [`SlotSealError`] on invalid magic, version, scheme, header_bytes, slot ID,
    /// keywrap flags, non-zero absent bytes, misaligned bucket length, `save_seq == 0`, or zero
    /// nonce.
    pub fn decode(raw: &[u8]) -> Result<Self, SlotSealError> {
        if raw.len() < 16 || raw[0..4] != LMSL_MAGIC {
            return Err(SlotSealError::MalformedEnvelope);
        }
        let format_version = u16::from_le_bytes([raw[4], raw[5]]);
        if format_version != LMSL_FORMAT_VERSION_V1 {
            return Err(SlotSealError::UnsupportedFormatVersion(format_version));
        }
        let seal_scheme_id = u16::from_le_bytes([raw[6], raw[7]]);
        if seal_scheme_id == 0 {
            return Err(SlotSealError::MalformedEnvelope);
        }
        let header_bytes = u16::from_le_bytes([raw[8], raw[9]]);
        let header_usize = usize::from(header_bytes);
        if !(16..=MAX_SEAL_HEADER_BYTES).contains(&header_usize)
            || !header_usize.is_multiple_of(8)
            || raw.len() < header_usize
        {
            return Err(SlotSealError::MalformedEnvelope);
        }
        if seal_scheme_id != SEAL_SCHEME_XCHACHA20_POLY1305 {
            return Err(SlotSealError::UnsupportedSealScheme(seal_scheme_id));
        }
        if header_usize != LMSL_HEADER_BYTES {
            return Err(SlotSealError::MalformedEnvelope);
        }
        let slot_id = SlotId::from_code(raw[10]).ok_or(SlotSealError::MalformedEnvelope)?;
        let keywrap_flags = raw[11];
        if keywrap_flags == 0 || (keywrap_flags & !KEYWRAP_KNOWN_FLAGS) != 0 {
            return Err(SlotSealError::MalformedEnvelope);
        }
        let bucket_len = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let bucket_usize = bucket_len as usize;
        if bucket_usize < LMSL_BUCKET_ALIGNMENT
            || !bucket_usize.is_multiple_of(LMSL_BUCKET_ALIGNMENT)
            || bucket_usize > LMSL_MAX_BUCKET_BYTES
        {
            return Err(SlotSealError::MalformedEnvelope);
        }
        let save_seq = u64::from_le_bytes([
            raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
        ]);
        if save_seq == 0 {
            return Err(SlotSealError::MalformedEnvelope);
        }
        let mut space_binding_blake3 = [0u8; 32];
        space_binding_blake3.copy_from_slice(&raw[24..56]);

        let mut kw0 = KeyWrapEntry::EMPTY;
        kw0.nonce.copy_from_slice(&raw[56..80]);
        kw0.ct_and_tag.copy_from_slice(&raw[80..128]);
        let mut kw1 = KeyWrapEntry::EMPTY;
        kw1.nonce.copy_from_slice(&raw[128..152]);
        kw1.ct_and_tag.copy_from_slice(&raw[152..200]);

        let has_kw0 = (keywrap_flags & KEYWRAP_FLAG_PRIMARY) != 0;
        let has_kw1 = (keywrap_flags & KEYWRAP_FLAG_RECOVERY) != 0;
        if !has_kw0 && !kw0.is_all_zero() {
            return Err(SlotSealError::MalformedEnvelope);
        }
        if !has_kw1 && !kw1.is_all_zero() {
            return Err(SlotSealError::MalformedEnvelope);
        }
        if has_kw0 && kw0.nonce == [0u8; 24] {
            return Err(SlotSealError::MalformedEnvelope);
        }
        if has_kw1 && kw1.nonce == [0u8; 24] {
            return Err(SlotSealError::MalformedEnvelope);
        }

        let mut payload_nonce = [0u8; 24];
        payload_nonce.copy_from_slice(&raw[200..224]);
        if payload_nonce == [0u8; 24] {
            return Err(SlotSealError::MalformedEnvelope);
        }

        Ok(Self {
            format_version,
            seal_scheme_id,
            slot_id,
            keywrap_flags,
            header_bytes,
            bucket_len,
            save_seq,
            space_binding_blake3,
            key_wrap: [kw0, kw1],
            payload_nonce,
        })
    }
}

/// Decrypted result returned by [`unseal_slot_bytes`], auto-scrubbing `inner_lmnk` on drop.
pub struct UnsealedSlot {
    /// Authenticated outer `LMSL` header.
    pub header: LmslHeader,
    /// Decrypted inner `LMNK` container bytes (unpacked from the 4 KiB bucket).
    pub inner_lmnk: Vec<u8>,
    /// `true` when decrypted strictly via Recovery Portable KEK (`KeyWrap[1]`).
    pub used_recovery_only: bool,
}

impl Drop for UnsealedSlot {
    fn drop(&mut self) {
        scrub_vec_capacity(&mut self.inner_lmnk);
    }
}

fn build_keywrap_aad(
    format_version: u16,
    seal_scheme_id: u16,
    wrap_index: u8,
    slot_id: SlotId,
    save_seq: u64,
    space_binding_blake3: &[u8; 32],
) -> [u8; KEYWRAP_AAD_BYTES] {
    let mut aad = [0u8; KEYWRAP_AAD_BYTES];
    aad[0..16].copy_from_slice(DOMAIN_KEYWRAP_AAD);
    aad[16..18].copy_from_slice(&format_version.to_le_bytes());
    aad[18..20].copy_from_slice(&seal_scheme_id.to_le_bytes());
    aad[20] = wrap_index;
    aad[21] = slot_id.code();
    aad[22..30].copy_from_slice(&save_seq.to_le_bytes());
    aad[30..62].copy_from_slice(space_binding_blake3);
    aad
}

fn build_payload_aad(header_raw: &[u8; LMSL_HEADER_BYTES]) -> [u8; PAYLOAD_AAD_BYTES] {
    let mut aad = [0u8; PAYLOAD_AAD_BYTES];
    aad[0..17].copy_from_slice(DOMAIN_SEAL_PAYLOAD_AAD);
    aad[17..].copy_from_slice(header_raw);
    aad
}

struct KeyWrapContext<'a> {
    slot_id: SlotId,
    save_seq: u64,
    space_binding_blake3: &'a [u8; 32],
}

fn wrap_dek(
    aead: &dyn AeadCipherPort,
    nonce_source: &dyn TempNonceSource,
    kek_bytes: &[u8; 32],
    dek: &DataEncryptionKey,
    wrap_index: u8,
    ctx: KeyWrapContext<'_>,
) -> Result<KeyWrapEntry, SlotSealError> {
    let nonce = nonce_source.next_nonce_24()?;
    if nonce == [0u8; 24] {
        return Err(SlotSealError::Crypto(CryptoError::RngFailed));
    }
    let aad = build_keywrap_aad(
        LMSL_FORMAT_VERSION_V1,
        SEAL_SCHEME_XCHACHA20_POLY1305,
        wrap_index,
        ctx.slot_id,
        ctx.save_seq,
        ctx.space_binding_blake3,
    );
    let mut wrapped = ScrubBytesGuard::new(*dek.as_bytes());
    let mut tag = [0u8; LMSL_TAG_BYTES];
    let tag_len = aead
        .seal_in_place(
            AeadScheme::XChaCha20Poly1305,
            kek_bytes,
            &nonce,
            &aad,
            wrapped.as_mut_array(),
            &mut tag,
        )
        .map_err(|e| SlotSealError::Crypto(CryptoError::from(e)))?;
    if tag_len != LMSL_TAG_BYTES {
        return Err(SlotSealError::Crypto(CryptoError::MalformedPayload));
    }
    let mut ct_and_tag = [0u8; 48];
    ct_and_tag[0..32].copy_from_slice(wrapped.as_slice());
    ct_and_tag[32..48].copy_from_slice(&tag);
    Ok(KeyWrapEntry { nonce, ct_and_tag })
}

fn try_unwrap_dek(
    aead: &dyn AeadCipherPort,
    kek_bytes: &[u8; 32],
    entry: &KeyWrapEntry,
    wrap_index: u8,
    header: &LmslHeader,
) -> Result<DataEncryptionKey, SlotSealError> {
    let aad = build_keywrap_aad(
        header.format_version,
        header.seal_scheme_id,
        wrap_index,
        header.slot_id,
        header.save_seq,
        &header.space_binding_blake3,
    );
    let mut buf = ScrubBytesGuard::zeroed();
    buf.as_mut_array().copy_from_slice(&entry.ct_and_tag[0..32]);
    let mut tag = [0u8; 16];
    tag.copy_from_slice(&entry.ct_and_tag[32..48]);
    if aead
        .open_in_place(
            AeadScheme::XChaCha20Poly1305,
            kek_bytes,
            &entry.nonce,
            &aad,
            buf.as_mut_array(),
            &tag,
        )
        .is_err()
    {
        return Err(SlotSealError::KeyUnwrapFailed);
    }
    DataEncryptionKey::from_unwrapped_zeroizing(buf.as_mut_array())
}

/// Seals `inner_lmnk` into a 4 KiB padded `LMSL` outer envelope authenticated under `KeyWrap[2]`
/// and double-AAD XChaCha20-Poly1305.
///
/// - For `SlotId::SlotA` / `SlotId::SlotB`: requires `keys.primary_kek()` (`KeyWrap[0]`) and
///   additionally wraps under `keys.recovery_kek()` (`KeyWrap[1]`) when configured.
/// - For `SlotId::Export`: requires `keys.recovery_kek()` (`KeyWrap[1]`) and strictly omits
///   `KeyWrap[0]` (`keywrap_flags == 0b10`, `key_wrap[0] == [0u8; 72]`).
///
/// # Errors
/// Returns [`SlotSealError`] on missing required KEK, empty/oversized payload, `save_seq == 0`,
/// or cryptographic/RNG failure.
pub fn seal_slot_bytes(
    inner_lmnk: &[u8],
    slot_id: SlotId,
    save_seq: u64,
    space_binding_blake3: [u8; 32],
    keys: &dyn KeyProvider,
    aead: &dyn AeadCipherPort,
    nonce_source: &dyn TempNonceSource,
) -> Result<Vec<u8>, SlotSealError> {
    if save_seq == 0 {
        return Err(SlotSealError::MalformedEnvelope);
    }
    if inner_lmnk.is_empty() {
        return Err(SlotSealError::MalformedEnvelope);
    }
    let framed_len = inner_lmnk
        .len()
        .checked_add(4)
        .ok_or(SlotSealError::MalformedEnvelope)?;
    let bucket_len = framed_len
        .div_ceil(LMSL_BUCKET_ALIGNMENT)
        .saturating_mul(LMSL_BUCKET_ALIGNMENT)
        .max(LMSL_BUCKET_ALIGNMENT);
    if bucket_len > LMSL_MAX_BUCKET_BYTES || u32::try_from(bucket_len).is_err() {
        return Err(SlotSealError::MalformedEnvelope);
    }

    let dek = DataEncryptionKey::generate(nonce_source)?;
    let wrap_ctx = KeyWrapContext {
        slot_id,
        save_seq,
        space_binding_blake3: &space_binding_blake3,
    };
    let (keywrap_flags, kw0, kw1) = match slot_id {
        SlotId::SlotA | SlotId::SlotB => {
            let primary = keys
                .primary_kek()
                .ok_or(SlotSealError::PrimaryKekRequired)?;
            let w0 = wrap_dek(
                aead,
                nonce_source,
                primary.as_bytes(),
                &dek,
                0,
                KeyWrapContext { ..wrap_ctx },
            )?;
            if let Some(rec) = keys.recovery_kek() {
                let w1 = wrap_dek(
                    aead,
                    nonce_source,
                    rec.as_bytes(),
                    &dek,
                    1,
                    KeyWrapContext { ..wrap_ctx },
                )?;
                (KEYWRAP_FLAG_PRIMARY | KEYWRAP_FLAG_RECOVERY, w0, w1)
            } else {
                (KEYWRAP_FLAG_PRIMARY, w0, KeyWrapEntry::EMPTY)
            }
        }
        SlotId::Export => {
            let rec = keys
                .recovery_kek()
                .ok_or(SlotSealError::RecoveryKekRequired)?;
            let w1 = wrap_dek(
                aead,
                nonce_source,
                rec.as_bytes(),
                &dek,
                1,
                KeyWrapContext {
                    slot_id: SlotId::Export,
                    ..wrap_ctx
                },
            )?;
            (KEYWRAP_FLAG_RECOVERY, KeyWrapEntry::EMPTY, w1)
        }
    };

    let payload_nonce = nonce_source.next_nonce_24()?;
    if payload_nonce == [0u8; 24] {
        return Err(SlotSealError::Crypto(CryptoError::RngFailed));
    }
    let header = LmslHeader {
        format_version: LMSL_FORMAT_VERSION_V1,
        seal_scheme_id: SEAL_SCHEME_XCHACHA20_POLY1305,
        slot_id,
        keywrap_flags,
        header_bytes: LMSL_HEADER_BYTES as u16,
        bucket_len: bucket_len as u32,
        save_seq,
        space_binding_blake3,
        key_wrap: [kw0, kw1],
        payload_nonce,
    };
    let header_raw = header.encode();
    let payload_aad = build_payload_aad(&header_raw);

    let mut bucket = ScrubVecGuard::zeroed(bucket_len);
    bucket[0..4].copy_from_slice(&(inner_lmnk.len() as u32).to_le_bytes());
    bucket[4..4 + inner_lmnk.len()].copy_from_slice(inner_lmnk);

    let mut tag = [0u8; LMSL_TAG_BYTES];
    let tag_len = aead
        .seal_in_place(
            AeadScheme::XChaCha20Poly1305,
            dek.as_bytes(),
            &payload_nonce,
            &payload_aad,
            &mut bucket,
            &mut tag,
        )
        .map_err(|e| SlotSealError::Crypto(CryptoError::from(e)))?;
    if tag_len != LMSL_TAG_BYTES {
        return Err(SlotSealError::Crypto(CryptoError::MalformedPayload));
    }

    let mut envelope = Vec::with_capacity(LMSL_HEADER_BYTES + bucket_len + LMSL_TAG_BYTES);
    envelope.extend_from_slice(&header_raw);
    envelope.extend_from_slice(&bucket);
    envelope.extend_from_slice(&tag);
    Ok(envelope)
}

/// Authenticates and decrypts an `LMSL` outer envelope fail-closed, verifying exact length,
/// `min_seal_scheme`, `expected_slot`, `expected_space_binding`, `KeyWrap` unwrap, payload AEAD
/// over the full `224 B` header AAD, and strict zero-filled 4 KiB bucket padding.
///
/// # Errors
/// Returns [`SlotSealError`] on any framing, downgrade, slot-ID, space-binding, KEK unwrap, AEAD
/// tag, or bucket-padding violation.
pub fn unseal_slot_bytes(
    envelope: &[u8],
    expected_slot: SlotId,
    expected_space_binding: [u8; 32],
    min_seal_scheme: u16,
    keys: &dyn KeyProvider,
    aead: &dyn AeadCipherPort,
) -> Result<UnsealedSlot, SlotSealError> {
    let frame = classify_seal_frame(
        Unclassified::new(envelope),
        SealFramePolicy {
            magic: LMSL_MAGIC,
            expected_version: LMSL_FORMAT_VERSION_V1,
            active_scheme: SEAL_SCHEME_XCHACHA20_POLY1305,
            active_header_bytes: LMSL_HEADER_BYTES,
            require_zero_flags: false,
            min_seal_scheme,
            bucket_alignment: LMSL_BUCKET_ALIGNMENT,
            max_bucket_bytes: LMSL_MAX_BUCKET_BYTES,
            tag_bytes: LMSL_TAG_BYTES,
        },
    )
    .map_err(|rej| match rej {
        FramingReject::UnsupportedVersion(v) => SlotSealError::UnsupportedFormatVersion(v),
        FramingReject::SchemeDowngrade {
            min_required,
            found,
        } => SlotSealError::SealSchemeDowngrade {
            min_required,
            found,
        },
        FramingReject::UnsupportedScheme(s) => SlotSealError::UnsupportedSealScheme(s),
        FramingReject::Malformed
        | FramingReject::MissingRequired
        | FramingReject::KeySchemeMismatch { .. } => SlotSealError::MalformedEnvelope,
    })?
    .into_inner();
    let header = LmslHeader::decode(frame.header)?;
    let bucket_len = header.bucket_len as usize;
    if header.slot_id != expected_slot {
        return Err(SlotSealError::SlotIdMismatch {
            expected: expected_slot.code(),
            found: header.slot_id.code(),
        });
    }
    if expected_slot == SlotId::Export
        && (header.keywrap_flags != KEYWRAP_FLAG_RECOVERY || !header.key_wrap[0].is_all_zero())
    {
        return Err(SlotSealError::MalformedEnvelope);
    }
    if !ct_eq_32(&header.space_binding_blake3, &expected_space_binding) {
        return Err(SlotSealError::SpaceBindingMismatch);
    }

    let has_kw0 = (header.keywrap_flags & KEYWRAP_FLAG_PRIMARY) != 0;
    let has_kw1 = (header.keywrap_flags & KEYWRAP_FLAG_RECOVERY) != 0;

    let mut unwrapped: Option<(DataEncryptionKey, bool)> = None;
    if expected_slot != SlotId::Export
        && has_kw0
        && let Some(primary) = keys.primary_kek()
        && let Ok(dek) = try_unwrap_dek(aead, primary.as_bytes(), &header.key_wrap[0], 0, &header)
    {
        unwrapped = Some((dek, false));
    }
    if unwrapped.is_none()
        && has_kw1
        && let Some(rec) = keys.recovery_kek()
        && let Ok(dek) = try_unwrap_dek(aead, rec.as_bytes(), &header.key_wrap[1], 1, &header)
    {
        unwrapped = Some((dek, true));
    }
    let Some((dek, used_recovery_only)) = unwrapped else {
        return Err(SlotSealError::KeyUnwrapFailed);
    };

    let mut header_raw = [0u8; LMSL_HEADER_BYTES];
    header_raw.copy_from_slice(frame.header);
    let payload_aad = build_payload_aad(&header_raw);

    let mut bucket = ScrubVecGuard::from_slice(frame.bucket);
    let mut tag = [0u8; LMSL_TAG_BYTES];
    tag.copy_from_slice(frame.tag);

    if aead
        .open_in_place(
            AeadScheme::XChaCha20Poly1305,
            dek.as_bytes(),
            &header.payload_nonce,
            &payload_aad,
            &mut bucket,
            &tag,
        )
        .is_err()
    {
        return Err(SlotSealError::AuthenticationFailed);
    }

    let inner_len = u32::from_le_bytes([bucket[0], bucket[1], bucket[2], bucket[3]]) as usize;
    if inner_len == 0 || inner_len > bucket_len - 4 {
        return Err(SlotSealError::AuthenticationFailed);
    }
    if bucket[4 + inner_len..].iter().any(|&b| b != 0) {
        return Err(SlotSealError::AuthenticationFailed);
    }
    // In-place shift avoids a second multi-MiB copy while scrubbing trailing bytes immediately.
    bucket.copy_within(4..4 + inner_len, 0);
    scrub_bytes(&mut bucket[inner_len..]);
    bucket.truncate(inner_len);
    let inner_lmnk = bucket.into_inner();

    // Sanity-check keywrap entry size constant against header layout.
    debug_assert_eq!(LMSL_KEYWRAP_ENTRY_BYTES * 2, 144);

    Ok(UnsealedSlot {
        header,
        inner_lmnk,
        used_recovery_only,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ports::{KeyProvider, SlotKek};
    use liminika_core::{AeadCipherPort, AeadScheme, CoreCryptoError};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct StaticKeys(SlotKek);
    impl KeyProvider for StaticKeys {
        fn primary_kek(&self) -> Option<&SlotKek> {
            Some(&self.0)
        }
        fn recovery_kek(&self) -> Option<&SlotKek> {
            None
        }
    }

    struct PermissiveAead;
    impl AeadCipherPort for PermissiveAead {
        fn seal_in_place(
            &self,
            _scheme: AeadScheme,
            _key: &[u8],
            nonce: &[u8],
            _aad: &[u8],
            _in_out: &mut [u8],
            out_tag: &mut [u8],
        ) -> Result<usize, CoreCryptoError> {
            if nonce.len() != 24 || out_tag.len() < 16 {
                return Err(CoreCryptoError::InvalidLength);
            }
            out_tag[..16].fill(0xA5);
            Ok(16)
        }
        fn open_in_place(
            &self,
            _scheme: AeadScheme,
            _key: &[u8],
            _nonce: &[u8],
            _aad: &[u8],
            _in_out: &mut [u8],
            _tag: &[u8],
        ) -> Result<(), CoreCryptoError> {
            Ok(())
        }
    }

    struct ZeroAtCallNonceSource {
        zero_call_idx: usize,
        calls: AtomicUsize,
    }
    impl TempNonceSource for ZeroAtCallNonceSource {
        fn next_nonce_16(&self) -> Result<[u8; 16], CryptoError> {
            Ok([0x33; 16])
        }
        fn next_nonce_24(&self) -> Result<[u8; 24], CryptoError> {
            let idx = self.calls.fetch_add(1, Ordering::Relaxed);
            if idx == self.zero_call_idx {
                Ok([0u8; 24])
            } else {
                Ok([(idx as u8).wrapping_add(1); 24])
            }
        }
        fn next_random_32(&self) -> Result<[u8; 32], CryptoError> {
            Ok([0x44; 32])
        }
    }

    #[test]
    fn seal_slot_bytes_rejects_all_zero_wrap_and_payload_nonces() {
        let mut raw_kek = [0x11; 32];
        let keys = StaticKeys(SlotKek::from_bytes_zeroizing(&mut raw_kek).expect("valid kek"));
        // Call 0: wrap_dek nonce, call 1: payload nonce.
        for zero_idx in [0usize, 1usize] {
            let rng = ZeroAtCallNonceSource {
                zero_call_idx: zero_idx,
                calls: AtomicUsize::new(0),
            };
            let err = seal_slot_bytes(
                b"inner-lmnk-bytes",
                SlotId::SlotA,
                1,
                [0x22; 32],
                &keys,
                &PermissiveAead,
                &rng,
            )
            .unwrap_err();
            assert_eq!(err, SlotSealError::Crypto(CryptoError::RngFailed));
        }
    }
}
