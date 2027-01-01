// name: substrate/interpretation/codec/src/key_wrap.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` non-exposed envelope key-wrapping port and boundary value types (`0 unsafe`,
//! `0 float`, `0 std::fs`, `0` external deps, WASM-compatible).
//!
//! Realizes `Non-Definition of Realization` across all three orthogonal sealed formats (`LMSL`,
//! `LMSR`, and `LMSN`): callers never assume raw Key Encryption Key (KEK) material resides in
//! local memory. Standard in-memory [`SlotKeyRing`] and [`SlotKek`] implement [`DekWrapPort`]
//! under scheme `1` (`SEAL_SCHEME_XCHACHA20_POLY1305`), while external non-exposed providers
//! implement [`DekWrapPort`] under variable-length opaque-wrap scheme `2`
//! ([`SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305`]).

use std::fmt;
use std::sync::Arc;

use liminika_liminal::Lacuna;

use crate::aead_seal::{
    SealCryptoReject, SealDek, generate_nonzero_nonce_24, unwrap_dek_xchacha20, wrap_dek_xchacha20,
};
use crate::framing::AeadCipherPort;
use crate::ports::{CryptoError, SlotKek, SlotKeyRing, TempNonceSource};
use crate::replay_codec::DOMAIN_REPLAY_L2_KW_AAD;
use crate::retained_seal::DOMAIN_RETAINED_LMSN_KW_AAD;
use crate::seal::{DOMAIN_KEYWRAP_AAD, SEAL_SCHEME_XCHACHA20_POLY1305, SlotId};

/// Active AEAD seal scheme identifier for variable-length opaque envelope key wrapping paired
/// with XChaCha20-Poly1305 payload encryption (`2`).
pub const SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305: u16 = 2;

/// Maximum validated byte length of one opaque [`WrappedDek`] (`4,048 B`).
///
/// Derived structurally from `MAX_SEAL_HEADER_BYTES` (`8,192 B`) and the `88 B` fixed scheme-`2`
/// header prefix so even a dual-wrapped `LMSL` header (`Primary` + `Recovery`) satisfies
/// `88 + 2 * 4_048 = 8_184 <= 8_192` (`% 8 == 0`) with zero runtime overflow.
pub const MAX_WRAPPED_DEK_BYTES: usize = 4_048;

/// Minimum aligned scheme-`2` outer header size (`align8(88 + 1) = 96 B`).
pub const OPAQUE_WRAP_MIN_HEADER_BYTES: usize = 96;

/// Fixed wire length of one scheme-`1` local XChaCha20-Poly1305 wrapped DEK (`24 B` nonce +
/// `48 B` ciphertext and tag = `72 B`).
pub const LOCAL_KEYWRAP_WIRE_BYTES: usize = 72;

const MAX_CANONICAL_KW_AAD_BYTES: usize = 64;

/// Logical wrapping key slot role bound into [`DekWrapContext`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WrapKeyRole {
    /// Primary operational wrapping key (`LMSL KeyWrap[0]`, `LMSR`, and `LMSN`).
    Primary = 0,
    /// Secondary portable recovery wrapping key (`LMSL KeyWrap[1]` and `Export` capsules).
    Recovery = 1,
}

impl WrapKeyRole {
    /// Returns the wire index byte (`0 = Primary`, `1 = Recovery`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Parses a wire wrap-index byte fail-closed (`0` or `1` only).
    #[inline(always)]
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Primary),
            1 => Some(Self::Recovery),
            _ => None,
        }
    }
}

/// Disjoint sealed container format family bound into [`DekWrapContext`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SealFormatKind {
    /// Per-File Slot Seal (`LMSL`, `.lmnkl`).
    SlotSeal,
    /// Level-2 replay snapshot (`LMSR`).
    Level2Replay,
    /// Confined `4^d` retained node or watermark checkpoint (`LMSN`).
    ConfinedRetained,
}

/// Structured fail-closed error returned across [`DekWrapPort`] (`Copy`, zero `String`,
/// audited under `EA-04-1`).
///
/// Semantically separates transient provider unavailability ([`Lacuna::Unobserved`]) from
/// authentication, role, length, and cryptographic failures ([`Lacuna::Undefined`]) so slot
/// persistence pipelines never quarantine healthy slots during temporary provider outages.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DekWrapError {
    /// External key-wrapping provider is temporarily unreachable, locked, or rate-limited
    /// (`Lacuna::Unobserved`; callers must fail closed without quarantining healthy slots).
    ProviderUnavailable,
    /// Requested [`WrapKeyRole`] is not configured on this [`DekWrapPort`].
    RoleUnavailable(WrapKeyRole),
    /// Wrapping key was absent, mismatched, or failed context/tag authentication on unwrap.
    AuthenticationFailed,
    /// Wrapped DEK length or format violated [`WrappedDek`] bounds (`1..=4_048 B`) or the
    /// port's expected scheme encoding.
    InvalidWrappedDek,
    /// Underlying local cryptographic or entropy operation failed.
    Crypto(CryptoError),
}

impl DekWrapError {
    /// Returns the four-state [`Lacuna`] classification corresponding to this error.
    #[inline(always)]
    #[must_use]
    pub const fn lacuna(self) -> Lacuna {
        match self {
            Self::ProviderUnavailable => Lacuna::Unobserved,
            Self::RoleUnavailable(_)
            | Self::AuthenticationFailed
            | Self::InvalidWrappedDek
            | Self::Crypto(_) => Lacuna::Undefined,
        }
    }
}

impl fmt::Display for DekWrapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ProviderUnavailable => {
                f.write_str("envelope key-wrap provider temporarily unavailable")
            }
            Self::RoleUnavailable(role) => {
                write!(f, "envelope key-wrap role unavailable: {role:?}")
            }
            Self::AuthenticationFailed => f.write_str("envelope DEK unwrap authentication failed"),
            Self::InvalidWrappedDek => f.write_str("invalid wrapped DEK length or scheme encoding"),
            Self::Crypto(err) => write!(f, "envelope key-wrap crypto error: {err}"),
        }
    }
}

impl std::error::Error for DekWrapError {}

impl From<CryptoError> for DekWrapError {
    fn from(err: CryptoError) -> Self {
        Self::Crypto(err)
    }
}

/// Validated non-empty opaque wrapped-DEK byte sequence (`1..=MAX_WRAPPED_DEK_BYTES`).
///
/// Private members and single-point validation make empty or header-overflowing wrapped DEKs
/// unrepresentable before reaching `LMSL`, `LMSR`, or `LMSN` encoders.
///
/// ```compile_fail,E0451
/// use liminika_codec::WrappedDek;
///
/// fn bypass() -> WrappedDek {
///     WrappedDek { bytes: Vec::new() }
/// }
/// ```
#[derive(Clone, PartialEq, Eq)]
pub struct WrappedDek {
    bytes: Vec<u8>,
}

impl WrappedDek {
    /// Validates and wraps an owned byte vector into a [`WrappedDek`].
    ///
    /// # Errors
    /// Returns [`DekWrapError::InvalidWrappedDek`] when `bytes` is empty or exceeds
    /// [`MAX_WRAPPED_DEK_BYTES`].
    pub fn try_new(bytes: Vec<u8>) -> Result<Self, DekWrapError> {
        if bytes.is_empty() || bytes.len() > MAX_WRAPPED_DEK_BYTES {
            return Err(DekWrapError::InvalidWrappedDek);
        }
        Ok(Self { bytes })
    }

    /// Validates and copies `bytes` into a [`WrappedDek`].
    ///
    /// # Errors
    /// Returns [`DekWrapError::InvalidWrappedDek`] when `bytes` is empty or exceeds
    /// [`MAX_WRAPPED_DEK_BYTES`].
    pub fn from_slice(bytes: &[u8]) -> Result<Self, DekWrapError> {
        if bytes.is_empty() || bytes.len() > MAX_WRAPPED_DEK_BYTES {
            return Err(DekWrapError::InvalidWrappedDek);
        }
        Ok(Self {
            bytes: bytes.to_vec(),
        })
    }

    /// Borrows the validated opaque wrapped-DEK bytes.
    #[inline(always)]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the validated byte length (`1..=MAX_WRAPPED_DEK_BYTES`).
    #[inline(always)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Always returns `false` for a validated [`WrappedDek`].
    #[inline(always)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Consumes `self` and returns the inner wrapped-DEK ciphertext bytes.
    #[inline(always)]
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

impl fmt::Debug for WrappedDek {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "WrappedDek {{ len: {} }}", self.bytes.len())
    }
}

/// Typed, injective wrapping context carrying the canonical `LMNK-V1-*` associated data for one
/// `LMSL`, `LMSR`, or `LMSN` wrap/unwrap operation (`Copy`, zero heap allocation).
///
/// Private members prevent callers from assembling raw AAD slices or transplanting wrapped DEKs
/// across formats, schemes, roles, slots, or bindings.
///
/// ```compile_fail,E0451
/// use liminika_codec::{DekWrapContext, SealFormatKind, WrapKeyRole};
///
/// fn bypass() -> DekWrapContext {
///     DekWrapContext {
///         format_kind: SealFormatKind::SlotSeal,
///         format_version: 1,
///         seal_scheme_id: 2,
///         role: WrapKeyRole::Primary,
///         aad_buf: [0u8; 64],
///         aad_len: 0,
///     }
/// }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DekWrapContext {
    format_kind: SealFormatKind,
    format_version: u16,
    seal_scheme_id: u16,
    role: WrapKeyRole,
    aad_buf: [u8; MAX_CANONICAL_KW_AAD_BYTES],
    aad_len: u8,
}

impl DekWrapContext {
    /// Constructs a canonical `LMSL` key-wrap context (`62 B` `"LMNK-V1-KEYWRAP\0"` AAD).
    ///
    /// # Errors
    /// Returns [`DekWrapError::InvalidWrappedDek`] when `seal_scheme_id == 0`, `save_seq == 0`,
    /// or `slot_id == SlotId::Export` with `role != WrapKeyRole::Recovery`.
    pub fn for_slot_seal(
        format_version: u16,
        seal_scheme_id: u16,
        role: WrapKeyRole,
        slot_id: SlotId,
        save_seq: u64,
        space_binding_blake3: [u8; 32],
    ) -> Result<Self, DekWrapError> {
        if seal_scheme_id == 0
            || save_seq == 0
            || (slot_id == SlotId::Export && role != WrapKeyRole::Recovery)
        {
            return Err(DekWrapError::InvalidWrappedDek);
        }
        let mut aad_buf = [0u8; MAX_CANONICAL_KW_AAD_BYTES];
        aad_buf[0..16].copy_from_slice(DOMAIN_KEYWRAP_AAD);
        aad_buf[16..18].copy_from_slice(&format_version.to_le_bytes());
        aad_buf[18..20].copy_from_slice(&seal_scheme_id.to_le_bytes());
        aad_buf[20] = role.code();
        aad_buf[21] = slot_id.code();
        aad_buf[22..30].copy_from_slice(&save_seq.to_le_bytes());
        aad_buf[30..62].copy_from_slice(&space_binding_blake3);
        Ok(Self {
            format_kind: SealFormatKind::SlotSeal,
            format_version,
            seal_scheme_id,
            role,
            aad_buf,
            aad_len: 62,
        })
    }

    /// Constructs a canonical `LMSR` key-wrap context (`61 B` `"LMNK-V1-REPLAY-L2-KW\0"` AAD).
    ///
    /// # Errors
    /// Returns [`DekWrapError::InvalidWrappedDek`] when `seal_scheme_id == 0`.
    pub fn for_level2_replay(
        format_version: u16,
        seal_scheme_id: u16,
        public_base_crc32: u32,
        level1_blake3: [u8; 32],
    ) -> Result<Self, DekWrapError> {
        if seal_scheme_id == 0 {
            return Err(DekWrapError::InvalidWrappedDek);
        }
        let mut aad_buf = [0u8; MAX_CANONICAL_KW_AAD_BYTES];
        aad_buf[0..21].copy_from_slice(DOMAIN_REPLAY_L2_KW_AAD);
        aad_buf[21..23].copy_from_slice(&format_version.to_le_bytes());
        aad_buf[23..25].copy_from_slice(&seal_scheme_id.to_le_bytes());
        aad_buf[25..29].copy_from_slice(&public_base_crc32.to_le_bytes());
        aad_buf[29..61].copy_from_slice(&level1_blake3);
        Ok(Self {
            format_kind: SealFormatKind::Level2Replay,
            format_version,
            seal_scheme_id,
            role: WrapKeyRole::Primary,
            aad_buf,
            aad_len: 61,
        })
    }

    /// Constructs a canonical `LMSN` key-wrap context (`64 B` `"LMNK-V1-RETAINED-KW\0"` AAD).
    ///
    /// # Errors
    /// Returns [`DekWrapError::InvalidWrappedDek`] when `seal_scheme_id == 0`.
    pub fn for_confined_retained(
        format_version: u16,
        seal_scheme_id: u16,
        domain_tag: u64,
        space_binding_blake3: [u8; 32],
    ) -> Result<Self, DekWrapError> {
        if seal_scheme_id == 0 {
            return Err(DekWrapError::InvalidWrappedDek);
        }
        let mut aad_buf = [0u8; MAX_CANONICAL_KW_AAD_BYTES];
        aad_buf[0..20].copy_from_slice(DOMAIN_RETAINED_LMSN_KW_AAD);
        aad_buf[20..22].copy_from_slice(&format_version.to_le_bytes());
        aad_buf[22..24].copy_from_slice(&seal_scheme_id.to_le_bytes());
        aad_buf[24..32].copy_from_slice(&domain_tag.to_le_bytes());
        aad_buf[32..64].copy_from_slice(&space_binding_blake3);
        Ok(Self {
            format_kind: SealFormatKind::ConfinedRetained,
            format_version,
            seal_scheme_id,
            role: WrapKeyRole::Primary,
            aad_buf,
            aad_len: 64,
        })
    }

    /// Returns the sealed container format family bound by this context.
    #[inline(always)]
    #[must_use]
    pub const fn format_kind(&self) -> SealFormatKind {
        self.format_kind
    }

    /// Returns the outer format version bound by this context.
    #[inline(always)]
    #[must_use]
    pub const fn format_version(&self) -> u16 {
        self.format_version
    }

    /// Returns the seal scheme identifier bound by this context.
    #[inline(always)]
    #[must_use]
    pub const fn seal_scheme_id(&self) -> u16 {
        self.seal_scheme_id
    }

    /// Returns the logical wrapping key role bound by this context.
    #[inline(always)]
    #[must_use]
    pub const fn role(&self) -> WrapKeyRole {
        self.role
    }

    /// Borrows the exact canonical `LMNK-V1-*` associated-data transcript.
    #[inline(always)]
    #[must_use]
    pub fn canonical_aad(&self) -> &[u8] {
        &self.aad_buf[..usize::from(self.aad_len)]
    }
}

/// Single `R1` abstract non-exposed envelope key-wrapping port shared across `LMSL`, `LMSR`,
/// and `LMSN` (`Non-Definition of Realization`).
///
/// Implementations never expose raw Key Encryption Key material across the boundary. Standard
/// local realizations ([`SlotKeyRing`], [`SlotKek`]) emit scheme `1`
/// (`SEAL_SCHEME_XCHACHA20_POLY1305`), while external non-exposed providers default to
/// variable-length opaque-wrap scheme `2` ([`SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305`]).
pub trait DekWrapPort: Send + Sync {
    /// Returns the `seal_scheme_id` emitted by this port when sealing new envelopes.
    ///
    /// Defaults to [`SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305`] (`2`).
    fn seal_scheme_id(&self) -> u16 {
        SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305
    }

    /// Returns `true` when this port has a usable wrapping key configured for `role`.
    fn supports_role(&self, role: WrapKeyRole) -> bool;

    /// Wraps an ephemeral `EA-04` [`SealDek`] under `context.role()`, authenticating
    /// `context.canonical_aad()`.
    ///
    /// # Errors
    /// Returns [`DekWrapError::ProviderUnavailable`] (`Lacuna::Unobserved`) on transient outage,
    /// [`DekWrapError::RoleUnavailable`] when `context.role()` is absent, or a structural/crypto
    /// error.
    fn wrap_dek(
        &self,
        dek: &SealDek,
        context: &DekWrapContext,
        aead: &dyn AeadCipherPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<WrappedDek, DekWrapError>;

    /// Unwraps a previously wrapped [`WrappedDek`] under `context.role()`, authenticating
    /// `context.canonical_aad()` and returning an `EA-04` [`SealDek`].
    ///
    /// # Errors
    /// Returns [`DekWrapError::ProviderUnavailable`] (`Lacuna::Unobserved`) on transient outage,
    /// [`DekWrapError::RoleUnavailable`] when `context.role()` is absent, or
    /// [`DekWrapError::AuthenticationFailed`] / [`DekWrapError::InvalidWrappedDek`] on key or
    /// context mismatch.
    fn unwrap_dek(
        &self,
        wrapped: &WrappedDek,
        context: &DekWrapContext,
        aead: &dyn AeadCipherPort,
    ) -> Result<SealDek, DekWrapError>;
}

impl<T: DekWrapPort + ?Sized> DekWrapPort for Arc<T> {
    fn seal_scheme_id(&self) -> u16 {
        (**self).seal_scheme_id()
    }

    fn supports_role(&self, role: WrapKeyRole) -> bool {
        (**self).supports_role(role)
    }

    fn wrap_dek(
        &self,
        dek: &SealDek,
        context: &DekWrapContext,
        aead: &dyn AeadCipherPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<WrappedDek, DekWrapError> {
        (**self).wrap_dek(dek, context, aead, nonce_source)
    }

    fn unwrap_dek(
        &self,
        wrapped: &WrappedDek,
        context: &DekWrapContext,
        aead: &dyn AeadCipherPort,
    ) -> Result<SealDek, DekWrapError> {
        (**self).unwrap_dek(wrapped, context, aead)
    }
}

impl<T: DekWrapPort + ?Sized> DekWrapPort for Box<T> {
    fn seal_scheme_id(&self) -> u16 {
        (**self).seal_scheme_id()
    }

    fn supports_role(&self, role: WrapKeyRole) -> bool {
        (**self).supports_role(role)
    }

    fn wrap_dek(
        &self,
        dek: &SealDek,
        context: &DekWrapContext,
        aead: &dyn AeadCipherPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<WrappedDek, DekWrapError> {
        (**self).wrap_dek(dek, context, aead, nonce_source)
    }

    fn unwrap_dek(
        &self,
        wrapped: &WrappedDek,
        context: &DekWrapContext,
        aead: &dyn AeadCipherPort,
    ) -> Result<SealDek, DekWrapError> {
        (**self).unwrap_dek(wrapped, context, aead)
    }
}

fn map_local_reject(reject: SealCryptoReject) -> DekWrapError {
    match reject {
        SealCryptoReject::Crypto(err) => DekWrapError::Crypto(err),
        SealCryptoReject::KeyUnwrapFailed | SealCryptoReject::AuthenticationFailed => {
            DekWrapError::AuthenticationFailed
        }
        SealCryptoReject::KeyProviderUnavailable => DekWrapError::ProviderUnavailable,
        SealCryptoReject::RoleUnavailable(role) => DekWrapError::RoleUnavailable(role),
        SealCryptoReject::LimitExceeded | SealCryptoReject::MalformedFrame => {
            DekWrapError::InvalidWrappedDek
        }
    }
}

fn wrap_dek_local_xchacha20(
    kek: &SlotKek,
    dek: &SealDek,
    context: &DekWrapContext,
    aead: &dyn AeadCipherPort,
    nonce_source: &dyn TempNonceSource,
) -> Result<WrappedDek, DekWrapError> {
    if context.seal_scheme_id() != SEAL_SCHEME_XCHACHA20_POLY1305 {
        return Err(DekWrapError::InvalidWrappedDek);
    }
    let kw_nonce = generate_nonzero_nonce_24(nonce_source).map_err(map_local_reject)?;
    let kw_ct_and_tag = wrap_dek_xchacha20(kek, aead, &kw_nonce, context.canonical_aad(), dek)
        .map_err(map_local_reject)?;
    let mut wire = Vec::with_capacity(LOCAL_KEYWRAP_WIRE_BYTES);
    wire.extend_from_slice(&kw_nonce);
    wire.extend_from_slice(&kw_ct_and_tag);
    WrappedDek::try_new(wire)
}

fn unwrap_dek_local_xchacha20(
    kek: &SlotKek,
    wrapped: &WrappedDek,
    context: &DekWrapContext,
    aead: &dyn AeadCipherPort,
) -> Result<SealDek, DekWrapError> {
    if context.seal_scheme_id() != SEAL_SCHEME_XCHACHA20_POLY1305 {
        return Err(DekWrapError::AuthenticationFailed);
    }
    let raw = wrapped.as_bytes();
    if raw.len() != LOCAL_KEYWRAP_WIRE_BYTES {
        return Err(DekWrapError::InvalidWrappedDek);
    }
    let mut kw_nonce = [0u8; 24];
    kw_nonce.copy_from_slice(&raw[0..24]);
    let mut kw_ct_and_tag = [0u8; 48];
    kw_ct_and_tag.copy_from_slice(&raw[24..72]);
    unwrap_dek_xchacha20(
        kek,
        aead,
        &kw_nonce,
        context.canonical_aad(),
        &kw_ct_and_tag,
    )
    .map_err(map_local_reject)
}

impl DekWrapPort for SlotKek {
    #[inline(always)]
    fn seal_scheme_id(&self) -> u16 {
        SEAL_SCHEME_XCHACHA20_POLY1305
    }

    #[inline(always)]
    fn supports_role(&self, role: WrapKeyRole) -> bool {
        role == WrapKeyRole::Primary
    }

    fn wrap_dek(
        &self,
        dek: &SealDek,
        context: &DekWrapContext,
        aead: &dyn AeadCipherPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<WrappedDek, DekWrapError> {
        if context.role() != WrapKeyRole::Primary {
            return Err(DekWrapError::RoleUnavailable(context.role()));
        }
        wrap_dek_local_xchacha20(self, dek, context, aead, nonce_source)
    }

    fn unwrap_dek(
        &self,
        wrapped: &WrappedDek,
        context: &DekWrapContext,
        aead: &dyn AeadCipherPort,
    ) -> Result<SealDek, DekWrapError> {
        if context.role() != WrapKeyRole::Primary {
            return Err(DekWrapError::RoleUnavailable(context.role()));
        }
        unwrap_dek_local_xchacha20(self, wrapped, context, aead)
    }
}

impl DekWrapPort for SlotKeyRing {
    #[inline(always)]
    fn seal_scheme_id(&self) -> u16 {
        SEAL_SCHEME_XCHACHA20_POLY1305
    }

    #[inline(always)]
    fn supports_role(&self, role: WrapKeyRole) -> bool {
        match role {
            WrapKeyRole::Primary => self.primary_ref().is_some(),
            WrapKeyRole::Recovery => self.recovery_ref().is_some(),
        }
    }

    fn wrap_dek(
        &self,
        dek: &SealDek,
        context: &DekWrapContext,
        aead: &dyn AeadCipherPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<WrappedDek, DekWrapError> {
        let kek = match context.role() {
            WrapKeyRole::Primary => self.primary_ref(),
            WrapKeyRole::Recovery => self.recovery_ref(),
        }
        .ok_or(DekWrapError::RoleUnavailable(context.role()))?;
        wrap_dek_local_xchacha20(kek, dek, context, aead, nonce_source)
    }

    fn unwrap_dek(
        &self,
        wrapped: &WrappedDek,
        context: &DekWrapContext,
        aead: &dyn AeadCipherPort,
    ) -> Result<SealDek, DekWrapError> {
        let kek = match context.role() {
            WrapKeyRole::Primary => self.primary_ref(),
            WrapKeyRole::Recovery => self.recovery_ref(),
        }
        .ok_or(DekWrapError::RoleUnavailable(context.role()))?;
        unwrap_dek_local_xchacha20(kek, wrapped, context, aead)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::{AeadScheme, CoreCryptoError};
    use crate::ports::CounterNonceSource;

    struct TestAead;

    impl AeadCipherPort for TestAead {
        fn seal_in_place(
            &self,
            scheme: AeadScheme,
            key: &[u8],
            nonce: &[u8],
            aad: &[u8],
            plaintext_in_ciphertext_out: &mut [u8],
            tag_out: &mut [u8],
        ) -> Result<usize, CoreCryptoError> {
            if scheme != AeadScheme::XChaCha20Poly1305
                || key.len() != 32
                || nonce.len() != 24
                || tag_out.len() < 16
            {
                return Err(CoreCryptoError::InvalidLength);
            }
            for (i, b) in plaintext_in_ciphertext_out.iter_mut().enumerate() {
                *b ^= key[i % 32] ^ nonce[i % 24] ^ ((i as u8).wrapping_mul(17));
            }
            let mut acc = [0u8; 16];
            for (i, &b) in key.iter().chain(nonce).chain(aad).enumerate() {
                acc[i % 16] = acc[i % 16].wrapping_add(b.rotate_left((i % 7) as u32));
            }
            for (i, &b) in plaintext_in_ciphertext_out.iter().enumerate() {
                acc[i % 16] ^= b.wrapping_mul(31);
            }
            tag_out[..16].copy_from_slice(&acc);
            Ok(16)
        }

        fn open_in_place(
            &self,
            scheme: AeadScheme,
            key: &[u8],
            nonce: &[u8],
            aad: &[u8],
            ciphertext_in_plaintext_out: &mut [u8],
            tag: &[u8],
        ) -> Result<(), CoreCryptoError> {
            if scheme != AeadScheme::XChaCha20Poly1305
                || key.len() != 32
                || nonce.len() != 24
                || tag.len() != 16
            {
                return Err(CoreCryptoError::InvalidLength);
            }
            let mut acc = [0u8; 16];
            for (i, &b) in key.iter().chain(nonce).chain(aad).enumerate() {
                acc[i % 16] = acc[i % 16].wrapping_add(b.rotate_left((i % 7) as u32));
            }
            for (i, &b) in ciphertext_in_plaintext_out.iter().enumerate() {
                acc[i % 16] ^= b.wrapping_mul(31);
            }
            if acc != tag[..16] {
                return Err(CoreCryptoError::AuthenticationFailed);
            }
            for (i, b) in ciphertext_in_plaintext_out.iter_mut().enumerate() {
                *b ^= key[i % 32] ^ nonce[i % 24] ^ ((i as u8).wrapping_mul(17));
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
            Ok([0u8; 32])
        }
    }

    struct UnavailablePort;

    impl DekWrapPort for UnavailablePort {
        fn supports_role(&self, _role: WrapKeyRole) -> bool {
            true
        }
        fn wrap_dek(
            &self,
            _dek: &SealDek,
            _context: &DekWrapContext,
            _aead: &dyn AeadCipherPort,
            _nonce_source: &dyn TempNonceSource,
        ) -> Result<WrappedDek, DekWrapError> {
            Err(DekWrapError::ProviderUnavailable)
        }
        fn unwrap_dek(
            &self,
            _wrapped: &WrappedDek,
            _context: &DekWrapContext,
            _aead: &dyn AeadCipherPort,
        ) -> Result<SealDek, DekWrapError> {
            Err(DekWrapError::ProviderUnavailable)
        }
    }

    #[test]
    fn wrapped_dek_context_and_all_dek_wrap_error_variants_fire_real_paths() {
        assert_eq!(WrapKeyRole::from_code(0), Some(WrapKeyRole::Primary));
        assert_eq!(WrapKeyRole::from_code(1), Some(WrapKeyRole::Recovery));
        assert_eq!(WrapKeyRole::from_code(2), None);

        assert_eq!(
            WrappedDek::try_new(Vec::new()).unwrap_err(),
            DekWrapError::InvalidWrappedDek
        );
        assert_eq!(
            WrappedDek::from_slice(&[]).unwrap_err(),
            DekWrapError::InvalidWrappedDek
        );
        assert_eq!(
            WrappedDek::try_new(vec![0xAA; MAX_WRAPPED_DEK_BYTES + 1]).unwrap_err(),
            DekWrapError::InvalidWrappedDek
        );
        let max_valid = WrappedDek::from_slice(&vec![0x55; MAX_WRAPPED_DEK_BYTES]).expect("max");
        assert_eq!(max_valid.len(), MAX_WRAPPED_DEK_BYTES);
        assert!(!max_valid.is_empty());
        assert!(format!("{max_valid:?}").contains("4048"));
        assert_eq!(max_valid.into_bytes().len(), MAX_WRAPPED_DEK_BYTES);

        // Context constructors validate invariants and emit injective AADs.
        assert_eq!(
            DekWrapContext::for_slot_seal(1, 0, WrapKeyRole::Primary, SlotId::SlotA, 1, [0x11; 32])
                .unwrap_err(),
            DekWrapError::InvalidWrappedDek
        );
        assert_eq!(
            DekWrapContext::for_slot_seal(
                1,
                2,
                WrapKeyRole::Primary,
                SlotId::Export,
                1,
                [0x11; 32],
            )
            .unwrap_err(),
            DekWrapError::InvalidWrappedDek
        );
        assert_eq!(
            DekWrapContext::for_level2_replay(1, 0, 1, [0x22; 32]).unwrap_err(),
            DekWrapError::InvalidWrappedDek
        );
        assert_eq!(
            DekWrapContext::for_confined_retained(1, 0, 1, [0x33; 32]).unwrap_err(),
            DekWrapError::InvalidWrappedDek
        );

        let ctx_l = DekWrapContext::for_slot_seal(
            1,
            SEAL_SCHEME_XCHACHA20_POLY1305,
            WrapKeyRole::Primary,
            SlotId::SlotA,
            1,
            [0x11; 32],
        )
        .expect("lmsl ctx");
        let ctx_r = DekWrapContext::for_level2_replay(
            1,
            SEAL_SCHEME_XCHACHA20_POLY1305,
            0xAABB_CCDD,
            [0x11; 32],
        )
        .expect("lmsr ctx");
        let ctx_n =
            DekWrapContext::for_confined_retained(1, SEAL_SCHEME_XCHACHA20_POLY1305, 1, [0x11; 32])
                .expect("lmsn ctx");
        assert_eq!(ctx_l.format_kind(), SealFormatKind::SlotSeal);
        assert_eq!(ctx_r.format_kind(), SealFormatKind::Level2Replay);
        assert_eq!(ctx_n.format_kind(), SealFormatKind::ConfinedRetained);
        assert_ne!(ctx_l.canonical_aad(), ctx_r.canonical_aad());
        assert_ne!(ctx_l.canonical_aad(), ctx_n.canonical_aad());
        assert_ne!(ctx_r.canonical_aad(), ctx_n.canonical_aad());

        let mut dek_raw = [0x7Au8; 32];
        let dek = SealDek::from_bytes_zeroizing(&mut dek_raw).expect("dek");
        assert_eq!(dek_raw, [0u8; 32]);
        assert!(format!("{dek:?}").contains("REDACTED"));

        let mut k1_raw = [0x11u8; 32];
        let k1 = SlotKek::from_bytes_zeroizing(&mut k1_raw).expect("k1");
        let mut k2_raw = [0x22u8; 32];
        let k2 = SlotKek::from_bytes_zeroizing(&mut k2_raw).expect("k2");
        let nonces = CounterNonceSource::new(1);

        let wrapped = k1.wrap_dek(&dek, &ctx_l, &TestAead, &nonces).expect("wrap");
        let unwrapped = k1.unwrap_dek(&wrapped, &ctx_l, &TestAead).expect("unwrap");
        assert_eq!(unwrapped.as_bytes(), dek.as_bytes());

        // Real paths for all 5 DekWrapError variants + Lacuna mapping.
        let e_auth = k2.unwrap_dek(&wrapped, &ctx_l, &TestAead).unwrap_err();
        assert_eq!(e_auth, DekWrapError::AuthenticationFailed);
        assert_eq!(e_auth.lacuna(), Lacuna::Undefined);

        let ctx_rec = DekWrapContext::for_slot_seal(
            1,
            SEAL_SCHEME_XCHACHA20_POLY1305,
            WrapKeyRole::Recovery,
            SlotId::SlotA,
            1,
            [0x11; 32],
        )
        .expect("rec ctx");
        let e_role = k1.wrap_dek(&dek, &ctx_rec, &TestAead, &nonces).unwrap_err();
        assert_eq!(e_role, DekWrapError::RoleUnavailable(WrapKeyRole::Recovery));
        assert_eq!(e_role.lacuna(), Lacuna::Undefined);

        let e_crypto = k1
            .wrap_dek(&dek, &ctx_l, &TestAead, &ZeroNonceSource)
            .unwrap_err();
        assert_eq!(e_crypto, DekWrapError::Crypto(CryptoError::RngFailed));
        assert_eq!(e_crypto.lacuna(), Lacuna::Undefined);

        let e_unavail = UnavailablePort
            .wrap_dek(&dek, &ctx_l, &TestAead, &nonces)
            .unwrap_err();
        assert_eq!(e_unavail, DekWrapError::ProviderUnavailable);
        assert_eq!(e_unavail.lacuna(), Lacuna::Unobserved);

        let bad_len = WrappedDek::from_slice(&[0x33; 16]).expect("16 B");
        let e_len = k1.unwrap_dek(&bad_len, &ctx_l, &TestAead).unwrap_err();
        assert_eq!(e_len, DekWrapError::InvalidWrappedDek);
        assert_eq!(e_len.lacuna(), Lacuna::Undefined);

        // Arc<T> and Box<T> blanket impls preserve full behavior.
        let arc_port: Arc<dyn DekWrapPort> =
            Arc::new(SlotKeyRing::new(k1, Some(k2)).expect("ring"));
        let box_port: Box<dyn DekWrapPort> = Box::new(Arc::clone(&arc_port));
        assert_eq!(box_port.seal_scheme_id(), SEAL_SCHEME_XCHACHA20_POLY1305);
        assert!(box_port.supports_role(WrapKeyRole::Primary));
        assert!(box_port.supports_role(WrapKeyRole::Recovery));
        let w_rec = box_port
            .wrap_dek(&dek, &ctx_rec, &TestAead, &nonces)
            .expect("wrap rec");
        let u_rec = arc_port
            .unwrap_dek(&w_rec, &ctx_rec, &TestAead)
            .expect("unwrap rec");
        assert_eq!(u_rec.as_bytes(), dek.as_bytes());
    }
}
