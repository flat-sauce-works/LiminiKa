// name: substrate/interpretation/codec/src/seal/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` Per-File Slot Seal engine (`0` external deps, `0 std::fs`, `0 unsafe`, WASM).
//!
//! Realizes the sole persisted `.lmnkl` storage pipeline over `<stem>.a.lmnkl` and
//! `<stem>.b.lmnkl`:
//! - Natural 8-byte-aligned `224 B` `LMSL` outer frame with `KeyWrap[2]` (Primary Device KEK +
//!   optional Recovery Portable KEK), double-AAD XChaCha20-Poly1305 sealing, and 4 KiB padded
//!   payload buckets hiding all space names, paths, `topology_crc32`, and wall-clock timestamps.
//! - Exhaustive 64-state (`8 x 8`) strictly read-only [`SealedSlotPipeline::load_with_health`],
//!   unconditionally fail-closed on `TransientIo` and `KeyUnwrapFailed` (defeating unauthenticated
//!   `save_seq` rollback attacks).
//! - Explicit `N + 1` [`SealedSlotPipeline::heal_degraded_slot`], crash-resumable 2-slot
//!   [`SealedSlotPipeline::rotate_kek`], affine-witnessed [`SealedSlotPipeline::export_sealed_capsule`]
//!   producing [`SealedExportLease`], atomic create-new [`SealedSlotPipeline::import_sealed_export`],
//!   and 4-file deterministic [`SealedSlotPipeline::persistent_release_space`].

use std::fmt;

use liminika_core::MAX_CONTAINER_BYTES;

use crate::blueprint::RootDomain;
use crate::framing::{DigestPort, HashScheme, MAX_SEAL_HEADER_BYTES};
use crate::path_policy::PathGuardError;
use crate::ports::{AclEnforceError, CryptoError, StorageError, ct_eq_32, ct_is_zero_32};
use crate::state_io::StateIoError;
use crate::state_store::{
    StateStoreError, StateVerificationFailure, scrub_bytes, scrub_vec_capacity,
};

/// Low-level `LMSL` `224 B` seal framing, 4 KiB bucket padding, and double-AAD seal/unseal.
pub mod frame;
/// Strict 2-slot 64-state `SealedSlotPipeline` implementing [`crate::state_store::SpaceStateStore`].
pub mod pipeline;
#[cfg(test)]
mod pipeline_tests;

pub use self::frame::{KeyWrapEntry, LmslHeader, UnsealedSlot, seal_slot_bytes, unseal_slot_bytes};
pub use self::pipeline::SealedSlotPipeline;

/// 4-byte outer frame magic for Per-File Slot Seal (`b"LMSL"`).
pub const LMSL_MAGIC: [u8; 4] = *b"LMSL";
/// Current `LMSL` outer frame format version (`1`).
pub const LMSL_FORMAT_VERSION_V1: u16 = 1;
/// Active AEAD seal scheme identifier (`1 = XChaCha20-Poly1305`).
pub const SEAL_SCHEME_XCHACHA20_POLY1305: u16 = 1;
/// Exact serialized byte size of the naturally 8-byte-aligned `LMSL` plaintext header (`224 B`).
pub const LMSL_HEADER_BYTES: usize = 224;
/// Exact serialized byte size of one `KeyWrapEntry` (`24 B` nonce + `48 B` ciphertext+tag = `72 B`).
pub const LMSL_KEYWRAP_ENTRY_BYTES: usize = 72;
/// Exact detached Poly1305 tag byte size (`16 B`).
pub const LMSL_TAG_BYTES: usize = 16;
/// Fixed payload bucket alignment granularity (`4,096 B` = 4 KiB).
pub const LMSL_BUCKET_ALIGNMENT: usize = 4096;
/// Maximum allowed ciphertext bucket size (`64 MiB`, exact multiple of `4,096 B`).
pub const LMSL_MAX_BUCKET_BYTES: usize = MAX_CONTAINER_BYTES;
/// Maximum allowed total `LMSL` frame size (`8,192 B` max header + `64 MiB` bucket + `16 B` tag).
pub const LMSL_MAX_FRAME_BYTES: u64 =
    (MAX_SEAL_HEADER_BYTES + LMSL_MAX_BUCKET_BYTES + LMSL_TAG_BYTES) as u64;

/// `keywrap_flags` bit `0`: `KeyWrap[0]` (Primary Device KEK) is present.
pub const KEYWRAP_FLAG_PRIMARY: u8 = 0b01;
/// `keywrap_flags` bit `1`: `KeyWrap[1]` (Recovery Portable KEK) is present.
pub const KEYWRAP_FLAG_RECOVERY: u8 = 0b10;
/// Bitmask of all defined `keywrap_flags` bits (`0b11`).
pub const KEYWRAP_KNOWN_FLAGS: u8 = KEYWRAP_FLAG_PRIMARY | KEYWRAP_FLAG_RECOVERY;

/// Domain separator for Pathless 256-bit `space_binding_blake3`.
pub const DOMAIN_SPACE_BIND: &[u8] = b"LMNK-V1-SPACE-BIND\0";
/// Domain separator for `KeyWrap[i]` AEAD associated data.
pub const DOMAIN_KEYWRAP_AAD: &[u8] = b"LMNK-V1-KEYWRAP\0";
/// Domain separator for `LMSL` payload AEAD associated data.
pub const DOMAIN_SEAL_PAYLOAD_AAD: &[u8] = b"LMNK-V1-SEAL-AAD\0";

/// Computes the deterministic Pathless 256-bit `space_binding_blake3` over
/// `("LMNK-V1-SPACE-BIND\0", blueprint_scope, space_name, domain, zone)`.
///
/// Uses fixed `u64` little-endian length prefixes (`0` unchecked truncation) and strictly excludes
/// host paths, `state_rel`, `topology_crc32`, and wall-clock timestamps so moving state
/// directories or editing unrelated public blueprint nodes never invalidates sealed persistent
/// state.
#[must_use]
pub fn compute_space_binding_blake3(
    digest_port: &dyn DigestPort,
    blueprint_scope: &str,
    space_name: &str,
    domain: RootDomain,
    is_local_only: bool,
) -> [u8; 32] {
    let scope_len = (blueprint_scope.len() as u64).to_le_bytes();
    let name_len = (space_name.len() as u64).to_le_bytes();
    let dom_zone = [domain.code(), u8::from(is_local_only)];
    let mut out = [0u8; 32];
    if !matches!(
        digest_port.digest_chunks(
            HashScheme::Blake3,
            &[
                DOMAIN_SPACE_BIND,
                &scope_len,
                blueprint_scope.as_bytes(),
                &name_len,
                space_name.as_bytes(),
                &dom_zone,
            ],
            &mut out,
        ),
        Ok(32)
    ) {
        crate::state_store::scrub_bytes(&mut out);
    }
    out
}

/// Physical slot role bound into `LMSL` header byte `@10` and both AEAD AADs.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotId {
    /// Primary ping-pong physical slot (`<stem>.a.lmnkl`).
    SlotA = 0,
    /// Secondary ping-pong physical slot (`<stem>.b.lmnkl`).
    SlotB = 1,
    /// Portable recovery-only export capsule (never written directly to A/B).
    Export = 2,
}

impl SlotId {
    /// Returns the wire byte value (`0`, `1`, or `2`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Parses a wire `slot_id` byte fail-closed (`0..=2` only).
    #[inline(always)]
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::SlotA),
            1 => Some(Self::SlotB),
            2 => Some(Self::Export),
            _ => None,
        }
    }

    /// Returns the alternating ping-pong peer slot for `SlotA`/`SlotB` (`Export` maps to `SlotA`).
    #[inline(always)]
    #[must_use]
    pub const fn peer(self) -> Self {
        match self {
            Self::SlotA => Self::SlotB,
            Self::SlotB | Self::Export => Self::SlotA,
        }
    }
}

/// Health classification returned by read-only [`SealedSlotPipeline::load_with_health`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotHealth {
    /// Active slot (and optional older peer) authenticated cleanly with zero corruption.
    Healthy {
        /// Slot providing the highest authenticated `save_seq`.
        active_slot: SlotId,
        /// Monotonic `save_seq` of the loaded snapshot.
        save_seq: u64,
        /// `true` when unwrapped strictly via Recovery Portable KEK (`KeyWrap[1]`).
        used_recovery_only: bool,
    },
    /// Active slot authenticated cleanly while its peer slot was structurally corrupt; disk was
    /// left strictly untouched until an explicit [`SealedSlotPipeline::heal_degraded_slot`] call.
    DegradedCorruptPeer {
        /// Healthy slot providing the loaded snapshot.
        active_slot: SlotId,
        /// Corrupt peer slot eligible for explicit `N + 1` re-seal.
        corrupt_slot: SlotId,
        /// Monotonic `save_seq` of the loaded snapshot.
        save_seq: u64,
        /// `true` when unwrapped strictly via Recovery Portable KEK (`KeyWrap[1]`).
        used_recovery_only: bool,
    },
}

/// Receipt returned after an atomic sealed slot write (`save`, `heal`, `rotate_kek`, or `import`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SaveReceipt {
    /// Physical slot written (`SlotA` or `SlotB`).
    pub slot: SlotId,
    /// Monotonic `save_seq` stamped into the written slot.
    pub save_seq: u64,
}

/// Affine (`!Copy`, `!Clone`) space-bound human-authorization witness required to mint one
/// [`SealedExportLease`] via [`SealedSlotPipeline::export_sealed_capsule`].
///
/// Bound at creation to a non-zero target `space_binding_blake3` so an export witness minted for
/// one space can never be substituted to export another space.
///
/// ```compile_fail,E0382
/// use liminika_codec::HumanExportWitness;
///
/// fn consume(_: HumanExportWitness) {}
/// fn cannot_reuse(w: HumanExportWitness) {
///     consume(w);
///     consume(w);
/// }
/// ```
#[derive(PartialEq, Eq)]
pub struct HumanExportWitness {
    space_binding_blake3: [u8; 32],
}

impl fmt::Debug for HumanExportWitness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HumanExportWitness([REDACTED])")
    }
}

impl HumanExportWitness {
    /// Mints a one-shot human export witness bound to a specific non-zero `space_binding_blake3`.
    ///
    /// # Errors
    /// Returns [`SlotSealError::SpaceBindingMismatch`] if `space_binding_blake3` is all zeroes.
    pub fn for_human_export(space_binding_blake3: [u8; 32]) -> Result<Self, SlotSealError> {
        if ct_is_zero_32(&space_binding_blake3) {
            return Err(SlotSealError::SpaceBindingMismatch);
        }
        Ok(Self {
            space_binding_blake3,
        })
    }

    #[inline]
    pub(crate) fn matches_binding(&self, expected: &[u8; 32]) -> bool {
        ct_eq_32(&self.space_binding_blake3, expected)
    }
}

impl Drop for HumanExportWitness {
    fn drop(&mut self) {
        scrub_bytes(&mut self.space_binding_blake3);
    }
}

/// Affine (`!Copy`, `!Clone`), zero-scrubbing single-capsule export lease containing a verified
/// Recovery-only (`slot_id = Export`, `KeyWrap[0]` stripped) sealed `.lmnkl` capsule (`EA-04`).
///
/// ```compile_fail,E0382
/// use liminika_codec::SealedExportLease;
///
/// fn consume(_: SealedExportLease) {}
/// fn cannot_reuse(lease: SealedExportLease) {
///     consume(lease);
///     consume(lease);
/// }
/// ```
pub struct SealedExportLease {
    capsule_bytes: Vec<u8>,
    save_seq: u64,
    space_binding_blake3: [u8; 32],
}

impl SealedExportLease {
    pub(crate) const fn new(
        capsule_bytes: Vec<u8>,
        save_seq: u64,
        space_binding_blake3: [u8; 32],
    ) -> Self {
        Self {
            capsule_bytes,
            save_seq,
            space_binding_blake3,
        }
    }

    /// Borrows the verified, Recovery-only encrypted export capsule bytes.
    #[inline(always)]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.capsule_bytes
    }

    /// Returns the monotonic `save_seq` sealed inside the export capsule.
    #[inline(always)]
    #[must_use]
    pub const fn save_seq(&self) -> u64 {
        self.save_seq
    }

    /// Returns the Pathless `space_binding_blake3` bound into the export capsule.
    #[inline(always)]
    #[must_use]
    pub const fn space_binding_blake3(&self) -> [u8; 32] {
        self.space_binding_blake3
    }
}

impl Drop for SealedExportLease {
    fn drop(&mut self) {
        scrub_vec_capacity(&mut self.capsule_bytes);
        crate::state_store::scrub_slot_in_place(&mut self.save_seq, 0);
        crate::state_store::scrub_bytes(&mut self.space_binding_blake3);
    }
}

/// Coarse caller-actionable recovery classification derived from [`SlotSealError`] (`Copy`,
/// zero raw strings, `#[non_exhaustive]`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotRecoveryAction {
    /// Backing storage or OS entropy hit a transient failure; retry without mutating keys or slots.
    RetryTransientIo,
    /// Active key ring lacks the Primary or Recovery KEK needed to unwrap or heal the slot.
    RecoveryKeyRequired,
    /// Slot bytes failed authentication, anti-rollback, or structural/semantic integrity checks.
    TamperOrCorrupt,
    /// Slot header or inner schema requires a newer format version or cryptographic seal scheme.
    UnsupportedFutureScheme,
    /// Caller configuration, path locator, ephemeral mode, or precondition prevented the operation.
    InvalidInputOrConfig,
}

impl SlotRecoveryAction {
    /// Returns a stable snake_case machine-readable identifier for CLI/JSON diagnostics.
    #[inline(always)]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RetryTransientIo => "retry_transient_io",
            Self::RecoveryKeyRequired => "recovery_key_required",
            Self::TamperOrCorrupt => "tamper_or_corrupt",
            Self::UnsupportedFutureScheme => "unsupported_future_scheme",
            Self::InvalidInputOrConfig => "invalid_input_or_config",
        }
    }
}

impl fmt::Display for SlotRecoveryAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Single-SSOT quarantine eligibility classification derived from [`SlotSealError`].
///
/// Only confirmed structural, cryptographic, or inner semantic corruption (`ConfirmedCorrupt`)
/// may downgrade a peer slot to [`SlotHealth::DegradedCorruptPeer`] or be quarantined.
/// Transient backing-store I/O, temporary external key-provider unavailability
/// ([`liminika_liminal::Lacuna::Unobserved`]), key-unwrap mismatches, OS ACL failures, and
/// unsupported future format/scheme versions ([`liminika_liminal::Lacuna::Exterior`]) strictly
/// classify as `DoNotQuarantine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotQuarantineEligibility {
    /// Confirmed corruption eligible for degraded peer reporting and explicit quarantine.
    ConfirmedCorrupt,
    /// Non-corrupt operational, key-provider, ACL, or future-version failure; never quarantine.
    DoNotQuarantine,
}

/// Structured fail-closed error returned across the Per-File Slot Seal boundary (`Copy`, zero
/// raw strings; satisfies `EA-04` `NoRawStringInSecurityError`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotSealError {
    /// Attempted to write or mutate storage while configured in `PersistenceMode::Ephemeral`.
    EphemeralPersistDenied,
    /// Logical or physical locator failed path guard or `.a`/`.b` stem reservation validation.
    PathGuard(PathGuardError),
    /// Transient backing-store OS I/O error (`ErrorKind` only; never falls back to older slot).
    TransientIo(std::io::ErrorKind),
    /// External key-wrap provider was temporarily unavailable (`Lacuna::Unobserved`; fail-closed
    /// without fallback or `.corrupt` quarantine).
    KeyProviderUnavailable,
    /// Owner-only OS ACL enforcement or verification failed (persistent tamper/misconfiguration;
    /// fail-closed without falling back to the peer slot).
    Acl(AclEnforceError),
    /// Underlying cryptographic realization failure (RNG, invalid key/nonce, AEAD failure).
    Crypto(CryptoError),
    /// Inner `LMNK` container verification or semantic check failed after outer decryption.
    StateIo(StateIoError),
    /// Outer `LMSL` frame was truncated, oversized, misaligned, or had invalid framing flags.
    MalformedFrame,
    /// Payload AEAD authentication tag verification failed, or decrypted inner length / zero
    /// bucket padding was tampered.
    AuthenticationFailed,
    /// Outer `LMSL` `format_version` was unsupported (`!= 1`).
    UnsupportedFormatVersion(u16),
    /// Outer `LMSL` `seal_scheme_id` was unsupported (`>= 3`).
    UnsupportedSealScheme(u16),
    /// Slot used a `seal_scheme_id` below the configured `min_seal_scheme` floor.
    SealSchemeDowngrade {
        /// Minimum required scheme identifier.
        min_required: u16,
        /// Observed scheme identifier in the slot.
        found: u16,
    },
    /// Outer `LMSL` `slot_id` disagreed with the expected physical slot (`SlotA`/`SlotB`/`Export`).
    SlotIdMismatch {
        /// Expected slot wire code.
        expected: u8,
        /// Observed slot wire code.
        found: u8,
    },
    /// Outer `LMSL` `space_binding_blake3` disagreed with the target space's expected binding.
    SpaceBindingMismatch,
    /// All present `KeyWrap` entries failed unwrap with the active [`crate::key_wrap::DekWrapPort`]
    /// (unconditionally fail-closed without trusting unauthenticated `save_seq`).
    KeyUnwrapFailed,
    /// Slot pair violated A/B state-machine integrity (e.g., `Valid(N) == Valid(N)` clone or
    /// both slots corrupt).
    IntegrityUndefined,
    /// Loaded `save_seq` regressed below the process-local monotonic high-water mark.
    RollbackDetected {
        /// Highest `save_seq` previously observed or written in this process.
        high_water: u64,
        /// Lower `save_seq` observed on reload.
        observed: u64,
    },
    /// Monotonic `save_seq` reached `u64::MAX` and cannot increment without overflow.
    SaveSeqOverflow,
    /// Operation requires the Primary Device KEK (`KeyWrap[0]`) and is forbidden on Recovery-only
    /// boot.
    PrimaryKekRequired,
    /// Operation (`export_sealed_capsule` / `import_sealed_export`) requires the Recovery Portable
    /// KEK (`KeyWrap[1]`).
    RecoveryKekRequired,
    /// `heal_degraded_slot` was invoked when no corrupt peer slot existed.
    NoDegradedSlot,
    /// `import_sealed_export` refused to overwrite or mix with an existing `.a.lmnkl`/`.b.lmnkl`
    /// slot.
    AlreadyExists,
    /// Requested logical space had no persisted state slots.
    NotFound,
}

impl SlotSealError {
    /// Single-SSOT decision determining whether this error represents confirmed slot corruption
    /// eligible for degraded peer reporting or quarantine versus a non-corrupt failure.
    #[inline]
    #[must_use]
    pub const fn quarantine_eligibility(&self) -> SlotQuarantineEligibility {
        match self {
            Self::MalformedFrame
            | Self::AuthenticationFailed
            | Self::SealSchemeDowngrade { .. }
            | Self::SlotIdMismatch { .. }
            | Self::SpaceBindingMismatch
            | Self::IntegrityUndefined
            | Self::RollbackDetected { .. }
            | Self::Crypto(
                CryptoError::AeadAuthFailed
                | CryptoError::SignatureVerificationFailed
                | CryptoError::MalformedPayload,
            ) => SlotQuarantineEligibility::ConfirmedCorrupt,
            Self::StateIo(StateIoError::UnsupportedSchema(_)) => {
                SlotQuarantineEligibility::DoNotQuarantine
            }
            Self::StateIo(_) => SlotQuarantineEligibility::ConfirmedCorrupt,
            Self::EphemeralPersistDenied
            | Self::PathGuard(_)
            | Self::TransientIo(_)
            | Self::KeyProviderUnavailable
            | Self::Acl(_)
            | Self::KeyUnwrapFailed
            | Self::UnsupportedFormatVersion(_)
            | Self::UnsupportedSealScheme(_)
            | Self::SaveSeqOverflow
            | Self::PrimaryKekRequired
            | Self::RecoveryKekRequired
            | Self::NoDegradedSlot
            | Self::AlreadyExists
            | Self::NotFound
            | Self::Crypto(_) => SlotQuarantineEligibility::DoNotQuarantine,
        }
    }

    /// Classifies this structured slot-seal failure into an actionable [`SlotRecoveryAction`]
    /// suitable for caller workflows and machine-readable diagnostics.
    #[inline]
    #[must_use]
    pub const fn recovery_action(&self) -> SlotRecoveryAction {
        match self {
            Self::TransientIo(_)
            | Self::KeyProviderUnavailable
            | Self::Crypto(CryptoError::RngFailed) => SlotRecoveryAction::RetryTransientIo,
            Self::KeyUnwrapFailed | Self::PrimaryKekRequired | Self::RecoveryKekRequired => {
                SlotRecoveryAction::RecoveryKeyRequired
            }
            Self::UnsupportedFormatVersion(_)
            | Self::UnsupportedSealScheme(_)
            | Self::StateIo(StateIoError::UnsupportedSchema(_)) => {
                SlotRecoveryAction::UnsupportedFutureScheme
            }
            Self::Acl(_)
            | Self::MalformedFrame
            | Self::AuthenticationFailed
            | Self::SealSchemeDowngrade { .. }
            | Self::SlotIdMismatch { .. }
            | Self::SpaceBindingMismatch
            | Self::IntegrityUndefined
            | Self::RollbackDetected { .. }
            | Self::StateIo(_)
            | Self::Crypto(
                CryptoError::AeadAuthFailed
                | CryptoError::SignatureVerificationFailed
                | CryptoError::MalformedPayload,
            ) => SlotRecoveryAction::TamperOrCorrupt,
            Self::EphemeralPersistDenied
            | Self::PathGuard(_)
            | Self::SaveSeqOverflow
            | Self::NoDegradedSlot
            | Self::AlreadyExists
            | Self::NotFound
            | Self::Crypto(_) => SlotRecoveryAction::InvalidInputOrConfig,
        }
    }
}

impl fmt::Display for SlotSealError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EphemeralPersistDenied => f.write_str("slot seal write denied in ephemeral mode"),
            Self::PathGuard(e) => write!(f, "slot seal path guard error: {e}"),
            Self::TransientIo(kind) => write!(f, "slot seal transient I/O error: {kind:?}"),
            Self::KeyProviderUnavailable => {
                f.write_str("slot seal key-wrap provider temporarily unavailable")
            }
            Self::Acl(e) => write!(f, "slot seal ACL verification/enforcement error: {e}"),
            Self::Crypto(e) => write!(f, "slot seal crypto error: {e}"),
            Self::StateIo(e) => write!(f, "slot seal inner state error: {e}"),
            Self::MalformedFrame => f.write_str("malformed LMSL slot seal frame"),
            Self::AuthenticationFailed => {
                f.write_str("LMSL payload AEAD authentication or bucket padding check failed")
            }
            Self::UnsupportedFormatVersion(v) => {
                write!(f, "unsupported LMSL format version {v}")
            }
            Self::UnsupportedSealScheme(s) => write!(f, "unsupported LMSL seal scheme {s}"),
            Self::SealSchemeDowngrade {
                min_required,
                found,
            } => write!(
                f,
                "LMSL seal scheme downgrade rejected: found {found} < min {min_required}"
            ),
            Self::SlotIdMismatch { expected, found } => write!(
                f,
                "LMSL slot_id mismatch: expected {expected}, found {found}"
            ),
            Self::SpaceBindingMismatch => f.write_str("LMSL space_binding_blake3 mismatch"),
            Self::KeyUnwrapFailed => f.write_str("LMSL KeyWrap unwrap failed (fail-closed)"),
            Self::IntegrityUndefined => f.write_str("A/B slot seal integrity undefined"),
            Self::RollbackDetected {
                high_water,
                observed,
            } => write!(
                f,
                "slot seal rollback detected: observed save_seq {observed} < high_water {high_water}"
            ),
            Self::SaveSeqOverflow => f.write_str("slot seal save_seq u64 overflow"),
            Self::PrimaryKekRequired => {
                f.write_str("Primary Device KEK required for this slot seal operation")
            }
            Self::RecoveryKekRequired => {
                f.write_str("Recovery Portable KEK required for export/import operation")
            }
            Self::NoDegradedSlot => f.write_str("no degraded corrupt peer slot to heal"),
            Self::AlreadyExists => {
                f.write_str("target A/B slot already exists; refusing mixed-slot import")
            }
            Self::NotFound => f.write_str("no persisted slot state found for space"),
        }
    }
}

impl std::error::Error for SlotSealError {}

impl From<PathGuardError> for SlotSealError {
    fn from(e: PathGuardError) -> Self {
        Self::PathGuard(e)
    }
}

impl From<CryptoError> for SlotSealError {
    fn from(e: CryptoError) -> Self {
        Self::Crypto(e)
    }
}

impl From<StateIoError> for SlotSealError {
    fn from(e: StateIoError) -> Self {
        Self::StateIo(e)
    }
}

impl From<StorageError> for SlotSealError {
    fn from(e: StorageError) -> Self {
        match e {
            StorageError::PathGuard(pg) => Self::PathGuard(pg),
            StorageError::TransientIo(kind) => Self::TransientIo(kind),
            StorageError::Acl(e) => Self::Acl(e),
            StorageError::AlreadyExists => Self::AlreadyExists,
            StorageError::LimitExceeded => Self::MalformedFrame,
            StorageError::EphemeralPersistDenied => Self::EphemeralPersistDenied,
            StorageError::IntegrityUndefined(_) => Self::IntegrityUndefined,
        }
    }
}

impl From<SlotSealError> for StateStoreError {
    fn from(err: SlotSealError) -> Self {
        match err {
            SlotSealError::EphemeralPersistDenied => Self::EphemeralPersistDenied,
            SlotSealError::PathGuard(e) => Self::PathGuard(e),
            SlotSealError::TransientIo(kind) => Self::Io(kind),
            SlotSealError::KeyProviderUnavailable => Self::Io(std::io::ErrorKind::NotConnected),
            SlotSealError::AlreadyExists => Self::Io(std::io::ErrorKind::AlreadyExists),
            SlotSealError::StateIo(e) => Self::from(e),
            SlotSealError::SpaceBindingMismatch => {
                Self::VerificationFailed(StateVerificationFailure::SpaceBindingMismatch)
            }
            SlotSealError::KeyUnwrapFailed => {
                Self::VerificationFailed(StateVerificationFailure::KeyUnwrapFailed)
            }
            SlotSealError::RollbackDetected { .. } => {
                Self::VerificationFailed(StateVerificationFailure::RollbackDetected)
            }
            SlotSealError::Acl(_)
            | SlotSealError::Crypto(_)
            | SlotSealError::MalformedFrame
            | SlotSealError::AuthenticationFailed
            | SlotSealError::UnsupportedFormatVersion(_)
            | SlotSealError::UnsupportedSealScheme(_)
            | SlotSealError::SealSchemeDowngrade { .. }
            | SlotSealError::SlotIdMismatch { .. }
            | SlotSealError::IntegrityUndefined
            | SlotSealError::SaveSeqOverflow
            | SlotSealError::PrimaryKekRequired
            | SlotSealError::RecoveryKekRequired
            | SlotSealError::NoDegradedSlot
            | SlotSealError::NotFound => {
                Self::VerificationFailed(StateVerificationFailure::SlotIntegrityUndefined)
            }
        }
    }
}
