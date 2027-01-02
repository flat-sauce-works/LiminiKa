// name: substrate/interpretation/codec/tests/wrap_common/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Non-exposed variable-length scheme-`2` [`DekWrapPort`] test fixture shared by
//! `crash_at_every_step_vfs` and `dek_wrap_port_contract` (`0 unsafe`, `0 #[allow]`,
//! WASM-compatible).

use std::sync::atomic::{AtomicBool, Ordering};

use liminika_codec::{
    AeadCipherPort, AeadScheme, CryptoError, DekWrapContext, DekWrapError, DekWrapPort,
    MAX_WRAPPED_DEK_BYTES, SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305, SealDek, TempNonceSource,
    WrapKeyRole, WrappedDek, scrub_bytes,
};

/// Non-exposed opaque envelope key-wrap provider producing arbitrary caller-configured wrapped
/// DEK byte lengths (`52..=MAX_WRAPPED_DEK_BYTES`), never exposing raw KEK material outside the
/// port boundary.
pub struct OpaqueEnvelopeWrapPort {
    primary_secret: Option<[u8; 32]>,
    recovery_secret: Option<[u8; 32]>,
    wrapped_len: usize,
    unavailable: AtomicBool,
}

impl OpaqueEnvelopeWrapPort {
    /// Constructs a scheme-`2` opaque wrap provider with optional primary/recovery secrets and
    /// fixed opaque wrapped DEK output byte length.
    pub fn new(primary: Option<u8>, recovery: Option<u8>, wrapped_len: usize) -> Self {
        assert!(
            (52..=MAX_WRAPPED_DEK_BYTES).contains(&wrapped_len),
            "test wrapped_len must fit 4 B nonce seed + 32 B ct + 16 B tag"
        );
        Self {
            primary_secret: primary.map(|b| [b; 32]),
            recovery_secret: recovery.map(|b| [b; 32]),
            wrapped_len,
            unavailable: AtomicBool::new(false),
        }
    }

    /// Toggles simulated transient provider outage (`Lacuna::Unobserved`).
    pub fn set_unavailable(&self, unavailable: bool) {
        self.unavailable.store(unavailable, Ordering::SeqCst);
    }

    fn role_secret(&self, role: WrapKeyRole) -> Option<&[u8; 32]> {
        match role {
            WrapKeyRole::Primary => self.primary_secret.as_ref(),
            WrapKeyRole::Recovery => self.recovery_secret.as_ref(),
        }
    }
}

impl DekWrapPort for OpaqueEnvelopeWrapPort {
    fn supports_role(&self, role: WrapKeyRole) -> bool {
        self.role_secret(role).is_some()
    }

    fn wrap_dek(
        &self,
        dek: &SealDek,
        context: &DekWrapContext,
        aead: &dyn AeadCipherPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<WrappedDek, DekWrapError> {
        if self.unavailable.load(Ordering::SeqCst) {
            return Err(DekWrapError::ProviderUnavailable);
        }
        if context.seal_scheme_id() != SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305 {
            return Err(DekWrapError::InvalidWrappedDek);
        }
        let secret = self
            .role_secret(context.role())
            .ok_or(DekWrapError::RoleUnavailable(context.role()))?;
        let nonce = nonce_source.next_nonce_24()?;
        if nonce == [0u8; 24] {
            return Err(DekWrapError::Crypto(CryptoError::RngFailed));
        }
        let mut full_nonce = [0u8; 24];
        for i in 0..24 {
            full_nonce[i] = nonce[i % 4].wrapping_add(i as u8).max(1);
        }
        let mut ct = *dek.as_bytes();
        let mut tag = [0u8; 16];
        aead.seal_in_place(
            AeadScheme::XChaCha20Poly1305,
            secret,
            &full_nonce,
            context.canonical_aad(),
            &mut ct,
            &mut tag,
        )
        .map_err(|e| DekWrapError::Crypto(e.into()))?;
        let mut out = vec![0xA7u8; self.wrapped_len];
        out[0..4].copy_from_slice(&nonce[0..4]);
        out[4..36].copy_from_slice(&ct);
        out[36..52].copy_from_slice(&tag);
        WrappedDek::try_new(out)
    }

    fn unwrap_dek(
        &self,
        wrapped: &WrappedDek,
        context: &DekWrapContext,
        aead: &dyn AeadCipherPort,
    ) -> Result<SealDek, DekWrapError> {
        if self.unavailable.load(Ordering::SeqCst) {
            return Err(DekWrapError::ProviderUnavailable);
        }
        if context.seal_scheme_id() != SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305 {
            return Err(DekWrapError::AuthenticationFailed);
        }
        let secret = self
            .role_secret(context.role())
            .ok_or(DekWrapError::RoleUnavailable(context.role()))?;
        let raw = wrapped.as_bytes();
        if raw.len() < 52 {
            return Err(DekWrapError::InvalidWrappedDek);
        }
        let mut full_nonce = [0u8; 24];
        for i in 0..24 {
            full_nonce[i] = raw[i % 4].wrapping_add(i as u8).max(1);
        }
        let mut pt = [0u8; 32];
        pt.copy_from_slice(&raw[4..36]);
        let tag = &raw[36..52];
        if aead
            .open_in_place(
                AeadScheme::XChaCha20Poly1305,
                secret,
                &full_nonce,
                context.canonical_aad(),
                &mut pt,
                tag,
            )
            .is_err()
        {
            scrub_bytes(&mut pt);
            return Err(DekWrapError::AuthenticationFailed);
        }
        SealDek::from_bytes_zeroizing(&mut pt).map_err(|_| DekWrapError::AuthenticationFailed)
    }
}
