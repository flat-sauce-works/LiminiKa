// name: substrate/interpretation/codec/src/seal/frame.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Natural 8-byte-aligned `LMSL` outer frame codec (fixed `224 B` scheme `1` and variable-length
//! opaque-wrap scheme `2`), 4 KiB zero-padded payload bucketing, and double-AAD
//! XChaCha20-Poly1305 seal/unseal (`0` external deps, `0 unsafe`, WASM).

use liminika_liminal::Unclassified;

use crate::aead_seal::{
    ParsedWrapEntries, SealCryptoReject, SealDek, active_port_seal_scheme,
    build_variable_payload_aad, compute_padded_bucket_len, encode_dual_wrap_header,
    generate_nonzero_nonce_24, open_padded_bucket_xchacha20, parse_dual_wrap_envelope,
    parse_dual_wrap_tail, seal_prepared_bucket_xchacha20,
};
use crate::framing::{
    AeadCipherPort, FramingReject, MAX_SEAL_HEADER_BYTES, SealFramePolicy, classify_seal_frame,
};
use crate::key_wrap::{
    DekWrapContext, DekWrapError, DekWrapPort, LOCAL_KEYWRAP_WIRE_BYTES,
    SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305, WrapKeyRole, WrappedDek,
};
use crate::ports::{TempNonceSource, ct_eq_32};
use crate::seal::{
    DOMAIN_SEAL_PAYLOAD_AAD, KEYWRAP_FLAG_PRIMARY, KEYWRAP_FLAG_RECOVERY, KEYWRAP_KNOWN_FLAGS,
    LMSL_BUCKET_ALIGNMENT, LMSL_FORMAT_VERSION_V1, LMSL_HEADER_BYTES, LMSL_KEYWRAP_ENTRY_BYTES,
    LMSL_MAGIC, LMSL_MAX_BUCKET_BYTES, LMSL_TAG_BYTES, SEAL_SCHEME_XCHACHA20_POLY1305, SlotId,
    SlotSealError,
};
use crate::state_store::{ScrubVecGuard, scrub_bytes, scrub_slot_in_place, scrub_vec_capacity};

fn map_seal_reject(reject: SealCryptoReject) -> SlotSealError {
    match reject {
        SealCryptoReject::Crypto(err) => SlotSealError::Crypto(err),
        SealCryptoReject::KeyProviderUnavailable => SlotSealError::KeyProviderUnavailable,
        SealCryptoReject::RoleUnavailable(WrapKeyRole::Primary) => {
            SlotSealError::PrimaryKekRequired
        }
        SealCryptoReject::RoleUnavailable(WrapKeyRole::Recovery) => {
            SlotSealError::RecoveryKekRequired
        }
        SealCryptoReject::KeyUnwrapFailed => SlotSealError::KeyUnwrapFailed,
        SealCryptoReject::AuthenticationFailed => SlotSealError::AuthenticationFailed,
        SealCryptoReject::LimitExceeded | SealCryptoReject::MalformedFrame => {
            SlotSealError::MalformedFrame
        }
    }
}

fn map_wrap_error_on_seal(err: DekWrapError) -> SlotSealError {
    match err {
        DekWrapError::ProviderUnavailable => SlotSealError::KeyProviderUnavailable,
        DekWrapError::RoleUnavailable(WrapKeyRole::Primary) => SlotSealError::PrimaryKekRequired,
        DekWrapError::RoleUnavailable(WrapKeyRole::Recovery) => SlotSealError::RecoveryKekRequired,
        DekWrapError::AuthenticationFailed => SlotSealError::KeyUnwrapFailed,
        DekWrapError::InvalidWrappedDek => SlotSealError::MalformedFrame,
        DekWrapError::Crypto(c) => SlotSealError::Crypto(c),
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
    pub(crate) fn is_all_zero(&self) -> bool {
        self.nonce == [0u8; 24] && self.ct_and_tag == [0u8; 48]
    }
}

/// Extracts `save_seq >= 1` from a structurally valid `LMSL` outer prefix (`scheme >= 1`,
/// including scheme `2` and future PQ schemes) for crash-safe release deletion ordering.
pub(crate) fn peek_lmsl_release_save_seq(raw: &[u8]) -> Option<u64> {
    if raw.len() < 24 || raw[0..4] != LMSL_MAGIC {
        return None;
    }
    let format_version = u16::from_le_bytes([raw[4], raw[5]]);
    let seal_scheme_id = u16::from_le_bytes([raw[6], raw[7]]);
    let header_bytes = usize::from(u16::from_le_bytes([raw[8], raw[9]]));
    if format_version != LMSL_FORMAT_VERSION_V1
        || seal_scheme_id == 0
        || !(24..=MAX_SEAL_HEADER_BYTES).contains(&header_bytes)
        || !header_bytes.is_multiple_of(8)
        || raw.len() < header_bytes
    {
        return None;
    }
    let save_seq = u64::from_le_bytes([
        raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
    ]);
    (save_seq > 0).then_some(save_seq)
}

/// Parsed `224 B` naturally 8-byte-aligned `LMSL` outer plaintext header.
///
/// Strictly omits `topology_crc32`, `rel_path`, wall-clock timestamps, and raw space names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmslHeader {
    /// Outer frame format version (`1`).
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

    /// Parses and structurally validates a self-framed `LMSL` header (`224 B` for scheme `1`,
    /// variable aligned `header_bytes <= 8,192 B` for scheme `2`) fail-closed.
    ///
    /// # Errors
    /// Returns [`SlotSealError`] on invalid magic, version, scheme, header_bytes, slot ID,
    /// keywrap flags, non-zero absent/padding bytes, misaligned bucket length, `save_seq == 0`, or
    /// zero nonce.
    pub fn decode(raw: &[u8]) -> Result<Self, SlotSealError> {
        if raw.len() < 16 || raw[0..4] != LMSL_MAGIC {
            return Err(SlotSealError::MalformedFrame);
        }
        let format_version = u16::from_le_bytes([raw[4], raw[5]]);
        if format_version != LMSL_FORMAT_VERSION_V1 {
            return Err(SlotSealError::UnsupportedFormatVersion(format_version));
        }
        let seal_scheme_id = u16::from_le_bytes([raw[6], raw[7]]);
        if seal_scheme_id == 0 {
            return Err(SlotSealError::MalformedFrame);
        }
        let header_bytes = u16::from_le_bytes([raw[8], raw[9]]);
        let header_usize = usize::from(header_bytes);
        if !(16..=MAX_SEAL_HEADER_BYTES).contains(&header_usize)
            || !header_usize.is_multiple_of(8)
            || raw.len() < header_usize
        {
            return Err(SlotSealError::MalformedFrame);
        }
        let bucket_len = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let bucket_usize = bucket_len as usize;
        if bucket_usize < LMSL_BUCKET_ALIGNMENT
            || !bucket_usize.is_multiple_of(LMSL_BUCKET_ALIGNMENT)
            || bucket_usize > LMSL_MAX_BUCKET_BYTES
        {
            return Err(SlotSealError::MalformedFrame);
        }
        if seal_scheme_id != SEAL_SCHEME_XCHACHA20_POLY1305
            && seal_scheme_id != SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305
        {
            return Err(SlotSealError::UnsupportedSealScheme(seal_scheme_id));
        }
        let slot_id = SlotId::from_code(raw[10]).ok_or(SlotSealError::MalformedFrame)?;
        let keywrap_flags = raw[11];
        if keywrap_flags == 0 || (keywrap_flags & !KEYWRAP_KNOWN_FLAGS) != 0 {
            return Err(SlotSealError::MalformedFrame);
        }
        if header_usize < 56 {
            return Err(SlotSealError::MalformedFrame);
        }
        let save_seq = u64::from_le_bytes([
            raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
        ]);
        if save_seq == 0 {
            return Err(SlotSealError::MalformedFrame);
        }
        let mut space_binding_blake3 = [0u8; 32];
        space_binding_blake3.copy_from_slice(&raw[24..56]);

        let wraps = parse_dual_wrap_tail(&raw[..header_usize], seal_scheme_id, keywrap_flags)
            .map_err(map_seal_reject)?;
        let (key_wrap, payload_nonce) = match wraps {
            ParsedWrapEntries::DualLocal {
                kw0,
                kw1,
                payload_nonce,
            } => ([kw0, kw1], payload_nonce),
            ParsedWrapEntries::DualOpaque { payload_nonce, .. } => {
                ([KeyWrapEntry::EMPTY; 2], payload_nonce)
            }
            ParsedWrapEntries::SingleLocal { .. } | ParsedWrapEntries::SingleOpaque { .. } => {
                return Err(SlotSealError::MalformedFrame);
            }
        };

        Ok(Self {
            format_version,
            seal_scheme_id,
            slot_id,
            keywrap_flags,
            header_bytes,
            bucket_len,
            save_seq,
            space_binding_blake3,
            key_wrap,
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
        scrub_bytes(&mut self.header.space_binding_blake3);
        scrub_slot_in_place(&mut self.header.save_seq, 0);
        scrub_slot_in_place(&mut self.used_recovery_only, false);
    }
}

/// Seals `inner_lmnk` into a 4 KiB padded `LMSL` outer frame authenticated through `keys`
/// (emitting fixed `224 B` scheme `1` for local [`crate::ports::SlotKeyRing`] or variable-length
/// aligned scheme `2` for non-exposed [`DekWrapPort`] providers) and double-AAD
/// XChaCha20-Poly1305.
///
/// - For `SlotId::SlotA` / `SlotId::SlotB`: requires [`WrapKeyRole::Primary`] and additionally
///   wraps under [`WrapKeyRole::Recovery`] when supported by `keys`.
/// - For `SlotId::Export`: requires [`WrapKeyRole::Recovery`] and strictly omits Primary wrap
///   (`keywrap_flags == 0b10`).
///
/// # Errors
/// Returns [`SlotSealError`] on missing required key role, temporary provider outage,
/// empty/oversized payload, `save_seq == 0`, or cryptographic/RNG failure.
pub fn seal_slot_bytes(
    inner_lmnk: &[u8],
    slot_id: SlotId,
    save_seq: u64,
    space_binding_blake3: [u8; 32],
    keys: &dyn DekWrapPort,
    aead: &dyn AeadCipherPort,
    nonce_source: &dyn TempNonceSource,
) -> Result<Vec<u8>, SlotSealError> {
    if save_seq == 0 || inner_lmnk.is_empty() {
        return Err(SlotSealError::MalformedFrame);
    }
    let bucket_len = compute_padded_bucket_len(
        inner_lmnk.len(),
        LMSL_BUCKET_ALIGNMENT,
        LMSL_MAX_BUCKET_BYTES,
    )
    .map_err(map_seal_reject)?;
    if u32::try_from(bucket_len).is_err() {
        return Err(SlotSealError::MalformedFrame);
    }

    let seal_scheme_id = active_port_seal_scheme(keys).map_err(map_seal_reject)?;
    let dek = SealDek::generate(nonce_source).map_err(map_seal_reject)?;
    let (keywrap_flags, primary_wrapped, recovery_wrapped) = match slot_id {
        SlotId::SlotA | SlotId::SlotB => {
            if !keys.supports_role(WrapKeyRole::Primary) {
                return Err(SlotSealError::PrimaryKekRequired);
            }
            let p_ctx = DekWrapContext::for_slot_seal(
                LMSL_FORMAT_VERSION_V1,
                seal_scheme_id,
                WrapKeyRole::Primary,
                slot_id,
                save_seq,
                space_binding_blake3,
            )
            .map_err(map_wrap_error_on_seal)?;
            let w0 = keys
                .wrap_dek(&dek, &p_ctx, aead, nonce_source)
                .map_err(map_wrap_error_on_seal)?;
            if keys.supports_role(WrapKeyRole::Recovery) {
                let r_ctx = DekWrapContext::for_slot_seal(
                    LMSL_FORMAT_VERSION_V1,
                    seal_scheme_id,
                    WrapKeyRole::Recovery,
                    slot_id,
                    save_seq,
                    space_binding_blake3,
                )
                .map_err(map_wrap_error_on_seal)?;
                let w1 = keys
                    .wrap_dek(&dek, &r_ctx, aead, nonce_source)
                    .map_err(map_wrap_error_on_seal)?;
                (
                    KEYWRAP_FLAG_PRIMARY | KEYWRAP_FLAG_RECOVERY,
                    Some(w0),
                    Some(w1),
                )
            } else {
                (KEYWRAP_FLAG_PRIMARY, Some(w0), None)
            }
        }
        SlotId::Export => {
            if !keys.supports_role(WrapKeyRole::Recovery) {
                return Err(SlotSealError::RecoveryKekRequired);
            }
            let r_ctx = DekWrapContext::for_slot_seal(
                LMSL_FORMAT_VERSION_V1,
                seal_scheme_id,
                WrapKeyRole::Recovery,
                SlotId::Export,
                save_seq,
                space_binding_blake3,
            )
            .map_err(map_wrap_error_on_seal)?;
            let w1 = keys
                .wrap_dek(&dek, &r_ctx, aead, nonce_source)
                .map_err(map_wrap_error_on_seal)?;
            (KEYWRAP_FLAG_RECOVERY, None, Some(w1))
        }
    };

    let payload_nonce = generate_nonzero_nonce_24(nonce_source).map_err(map_seal_reject)?;
    let mut prefix56 = [0u8; 56];
    prefix56[0..4].copy_from_slice(&LMSL_MAGIC);
    prefix56[4..6].copy_from_slice(&LMSL_FORMAT_VERSION_V1.to_le_bytes());
    prefix56[6..8].copy_from_slice(&seal_scheme_id.to_le_bytes());
    // @8..10 header_bytes filled by encode_dual_wrap_header
    prefix56[10] = slot_id.code();
    prefix56[11] = keywrap_flags;
    prefix56[12..16].copy_from_slice(&(bucket_len as u32).to_le_bytes());
    prefix56[16..24].copy_from_slice(&save_seq.to_le_bytes());
    prefix56[24..56].copy_from_slice(&space_binding_blake3);

    let header_raw = encode_dual_wrap_header(
        &prefix56,
        seal_scheme_id,
        &payload_nonce,
        primary_wrapped.as_ref(),
        recovery_wrapped.as_ref(),
    )
    .map_err(map_seal_reject)?;
    let payload_aad = build_variable_payload_aad(DOMAIN_SEAL_PAYLOAD_AAD, &header_raw);

    let mut bucket = ScrubVecGuard::zeroed(bucket_len);
    bucket[0..4].copy_from_slice(&(inner_lmnk.len() as u32).to_le_bytes());
    bucket[4..4 + inner_lmnk.len()].copy_from_slice(inner_lmnk);

    let tag = seal_prepared_bucket_xchacha20(&dek, aead, &payload_nonce, &payload_aad, &mut bucket)
        .map_err(map_seal_reject)?;

    let mut frame = Vec::with_capacity(header_raw.len() + bucket_len + LMSL_TAG_BYTES);
    frame.extend_from_slice(&header_raw);
    frame.extend_from_slice(&bucket);
    frame.extend_from_slice(&tag);
    Ok(frame)
}

fn local_entry_to_wrapped(entry: &KeyWrapEntry) -> Result<WrappedDek, SlotSealError> {
    let mut raw = Vec::with_capacity(LOCAL_KEYWRAP_WIRE_BYTES);
    raw.extend_from_slice(&entry.nonce);
    raw.extend_from_slice(&entry.ct_and_tag);
    WrappedDek::try_new(raw).map_err(|_| SlotSealError::MalformedFrame)
}

/// Authenticates and decrypts an `LMSL` outer frame (scheme `1` or variable-length scheme `2`)
/// fail-closed, verifying exact length, `min_seal_scheme`, `expected_slot`,
/// `expected_space_binding`, `DekWrapPort` unwrap, payload AEAD over the full
/// `header[0..header_bytes]` AAD, and strict zero-filled 4 KiB bucket padding.
///
/// # Errors
/// Returns [`SlotSealError`] on any framing, downgrade, slot-ID, space-binding, provider outage,
/// unwrap, AEAD tag, or bucket-padding violation.
pub fn unseal_slot_bytes(
    frame_bytes: &[u8],
    expected_slot: SlotId,
    expected_space_binding: [u8; 32],
    min_seal_scheme: u16,
    keys: &dyn DekWrapPort,
    aead: &dyn AeadCipherPort,
) -> Result<UnsealedSlot, SlotSealError> {
    if (frame_bytes.len() as u64) > super::LMSL_MAX_FRAME_BYTES {
        return Err(SlotSealError::MalformedFrame);
    }
    let frame = classify_seal_frame(
        Unclassified::new(frame_bytes),
        SealFramePolicy::for_lmsl(min_seal_scheme),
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
        | FramingReject::KeySchemeMismatch { .. } => SlotSealError::MalformedFrame,
    })?
    .into_inner();
    let header = LmslHeader::decode(frame.header)?;
    let env = parse_dual_wrap_envelope(frame, header.keywrap_flags).map_err(map_seal_reject)?;
    if header.slot_id != expected_slot {
        return Err(SlotSealError::SlotIdMismatch {
            expected: expected_slot.code(),
            found: header.slot_id.code(),
        });
    }
    let (primary_wrapped, recovery_wrapped) = match &env.wraps {
        ParsedWrapEntries::DualLocal { kw0, kw1, .. } => {
            let has_kw0 = (header.keywrap_flags & KEYWRAP_FLAG_PRIMARY) != 0;
            let has_kw1 = (header.keywrap_flags & KEYWRAP_FLAG_RECOVERY) != 0;
            if expected_slot == SlotId::Export
                && (header.keywrap_flags != KEYWRAP_FLAG_RECOVERY || !kw0.is_all_zero())
            {
                return Err(SlotSealError::MalformedFrame);
            }
            (
                if has_kw0 {
                    Some(local_entry_to_wrapped(kw0)?)
                } else {
                    None
                },
                if has_kw1 {
                    Some(local_entry_to_wrapped(kw1)?)
                } else {
                    None
                },
            )
        }
        ParsedWrapEntries::DualOpaque {
            primary, recovery, ..
        } => {
            if expected_slot == SlotId::Export
                && (header.keywrap_flags != KEYWRAP_FLAG_RECOVERY || primary.is_some())
            {
                return Err(SlotSealError::MalformedFrame);
            }
            (
                match primary {
                    Some(bytes) => Some(
                        WrappedDek::from_slice(bytes).map_err(|_| SlotSealError::MalformedFrame)?,
                    ),
                    None => None,
                },
                match recovery {
                    Some(bytes) => Some(
                        WrappedDek::from_slice(bytes).map_err(|_| SlotSealError::MalformedFrame)?,
                    ),
                    None => None,
                },
            )
        }
        ParsedWrapEntries::SingleLocal { .. } | ParsedWrapEntries::SingleOpaque { .. } => {
            return Err(SlotSealError::MalformedFrame);
        }
    };
    if !ct_eq_32(&header.space_binding_blake3, &expected_space_binding) {
        return Err(SlotSealError::SpaceBindingMismatch);
    }

    let mut unwrapped: Option<(SealDek, bool)> = None;
    if expected_slot != SlotId::Export
        && let Some(ref w0) = primary_wrapped
        && keys.supports_role(WrapKeyRole::Primary)
    {
        let p_ctx = DekWrapContext::for_slot_seal(
            header.format_version,
            header.seal_scheme_id,
            WrapKeyRole::Primary,
            header.slot_id,
            header.save_seq,
            header.space_binding_blake3,
        )
        .map_err(|_| SlotSealError::MalformedFrame)?;
        match keys.unwrap_dek(w0, &p_ctx, aead) {
            Ok(dek) => unwrapped = Some((dek, false)),
            Err(DekWrapError::ProviderUnavailable) => {
                return Err(SlotSealError::KeyProviderUnavailable);
            }
            Err(_) => {}
        }
    }
    if unwrapped.is_none()
        && let Some(ref w1) = recovery_wrapped
        && keys.supports_role(WrapKeyRole::Recovery)
    {
        let r_ctx = DekWrapContext::for_slot_seal(
            header.format_version,
            header.seal_scheme_id,
            WrapKeyRole::Recovery,
            header.slot_id,
            header.save_seq,
            header.space_binding_blake3,
        )
        .map_err(|_| SlotSealError::MalformedFrame)?;
        match keys.unwrap_dek(w1, &r_ctx, aead) {
            Ok(dek) => unwrapped = Some((dek, true)),
            Err(DekWrapError::ProviderUnavailable) => {
                return Err(SlotSealError::KeyProviderUnavailable);
            }
            Err(_) => {}
        }
    }
    let Some((dek, used_recovery_only)) = unwrapped else {
        return Err(SlotSealError::KeyUnwrapFailed);
    };

    let payload_aad = env.build_payload_aad(DOMAIN_SEAL_PAYLOAD_AAD);
    let (mut bucket, payload_end) = open_padded_bucket_xchacha20(
        &dek,
        aead,
        env.payload_nonce(),
        &payload_aad,
        env.bucket,
        env.tag,
        1,
    )
    .map_err(map_seal_reject)?;
    let inner_len = payload_end - 4;
    // In-place shift avoids a second multi-MiB copy while scrubbing trailing bytes immediately.
    bucket.copy_within(4..payload_end, 0);
    scrub_bytes(&mut bucket[inner_len..]);
    bucket.truncate(inner_len);
    let inner_lmnk = bucket.into_inner();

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
    use crate::ports::{CryptoError, SlotKek};
    use liminika_core::{AeadCipherPort, AeadScheme, CoreCryptoError};
    use std::sync::atomic::{AtomicUsize, Ordering};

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
        let keys = SlotKek::from_bytes_zeroizing(&mut raw_kek).expect("valid kek");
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
