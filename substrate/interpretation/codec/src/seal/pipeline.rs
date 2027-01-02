// name: substrate/interpretation/codec/src/seal/pipeline.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strict 2-slot (`<stem>.a.lmnkl` / `<stem>.b.lmnkl`) 64-state Per-File Slot Seal pipeline
//! (`0` external deps, `0 std::fs`, `0 unsafe`, WASM).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Mutex, MutexGuard};

use crate::framing::{AeadCipherPort, DigestPort, SignatureVerifierPort};
use crate::integrity_codec::IntegrityPolicy;
use crate::key_wrap::{DekWrapPort, WrapKeyRole};
use crate::path_policy::{MAX_ARCHIVE_PATH_BYTES, ValidatedRelKey, derive_physical_slot_paths};
use crate::ports::{AclEnforceError, RawSlotStore, SigningKeyPort, StorageError, TempNonceSource};
use crate::seal::frame::{peek_lmsl_release_save_seq, seal_slot_bytes, unseal_slot_bytes};
use crate::seal::{
    HumanExportWitness, LMSL_MAX_FRAME_BYTES, SEAL_SCHEME_XCHACHA20_POLY1305, SaveReceipt,
    SealedExportLease, SlotHealth, SlotId, SlotQuarantineEligibility, SlotSealError,
    compute_space_binding_blake3,
};
use crate::state_io::{
    decode_lmnkl_structural_with_port, encode_lmnkl_with_port, validate_state_load_expectation,
};
use crate::state_store::{
    DormantSpaceState, PersistenceMode, ScrubVecGuard, SpaceBindingSpec, SpaceStateStore,
    StateLoadExpectation, StateStoreError,
};

#[derive(Debug)]
pub(super) struct LoadedSlot {
    pub(super) state: DormantSpaceState,
    pub(super) save_seq: u64,
    pub(super) used_recovery_only: bool,
}

#[derive(Debug)]
pub(super) enum SlotProbe {
    Absent,
    Valid(Box<LoadedSlot>),
    Corrupt(SlotSealError),
    NonCorruptFailClosed(SlotSealError),
    KeyProviderUnavailable,
    KeyUnwrapFailed,
    Acl(AclEnforceError),
    TransientIo(std::io::ErrorKind),
}

impl SlotProbe {
    /// Routes any unseal or inner-decode failure through [`SlotSealError::quarantine_eligibility`]
    /// so non-corrupt errors (temporary key-provider outage, key mismatch, future PQ scheme) can
    /// never enter `SlotProbe::Corrupt` or trigger degraded fallback / `.corrupt` quarantine.
    fn from_slot_error(err: SlotSealError) -> Self {
        match err {
            SlotSealError::Acl(e) => Self::Acl(e),
            SlotSealError::TransientIo(kind) => Self::TransientIo(kind),
            SlotSealError::KeyProviderUnavailable => Self::KeyProviderUnavailable,
            SlotSealError::KeyUnwrapFailed => Self::KeyUnwrapFailed,
            other => match other.quarantine_eligibility() {
                SlotQuarantineEligibility::ConfirmedCorrupt => Self::Corrupt(other),
                SlotQuarantineEligibility::DoNotQuarantine => Self::NonCorruptFailClosed(other),
            },
        }
    }
}

struct SealWriteTarget<'a> {
    phys_path: &'a ValidatedRelKey,
    slot_id: SlotId,
    save_seq: u64,
    space_binding_blake3: [u8; 32],
    create_new: bool,
}

pub(super) enum ImportSlotCheck {
    Absent,
    Exists,
    PathGuard(crate::path_policy::PathGuardError),
    Acl(AclEnforceError),
    TransientIo(std::io::ErrorKind),
}

/// Canonical severity-ordered precedence for `import_sealed_export` across `(SlotA, SlotB)`,
/// mirroring [`resolve_slot_pair`]: `PathGuard > Acl > TransientIo > AlreadyExists`.
pub(super) fn resolve_import_slot_pair(
    slot_a: ImportSlotCheck,
    slot_b: ImportSlotCheck,
) -> Result<(), SlotSealError> {
    for probe in [&slot_a, &slot_b] {
        if let ImportSlotCheck::PathGuard(pg) = *probe {
            return Err(SlotSealError::PathGuard(pg));
        }
    }
    for probe in [&slot_a, &slot_b] {
        if let ImportSlotCheck::Acl(e) = *probe {
            return Err(SlotSealError::Acl(e));
        }
    }
    for probe in [&slot_a, &slot_b] {
        if let ImportSlotCheck::TransientIo(kind) = *probe {
            return Err(SlotSealError::TransientIo(kind));
        }
    }
    if matches!(slot_a, ImportSlotCheck::Exists) || matches!(slot_b, ImportSlotCheck::Exists) {
        return Err(SlotSealError::AlreadyExists);
    }
    Ok(())
}

/// Typed crash-safe deletion rank for `persistent_release_space`:
/// - `Absent` / `CorruptOrAcl` rank `0` (deleted strictly before any `ValidHeaderSeq(n >= 1)`).
/// - `ValidHeaderSeq(n)` orders lower `save_seq` strictly before higher `save_seq`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ReleaseDeleteRank {
    AbsentOrCorrupt,
    ValidHeaderSeq(u64),
}

/// Pure `8 x 8 = 64`-state deterministic A/B slot resolver.
///
/// Enforces a strict monotonic severity precedence:
/// 1. Any `Acl` (`15` cells) fails closed unconditionally with `SlotSealError::Acl` (confirmed
///    ownership/permission tamper takes priority over transient I/O and all other states).
/// 2. Any remaining `TransientIo` (`13` cells) fails closed with `TransientIo` (zero fallback,
///    zero quarantine).
/// 3. Any remaining `KeyProviderUnavailable` (`11` cells) fails closed with
///    `KeyProviderUnavailable` (temporary external wrap-provider outage is never treated as
///    corruption).
/// 4. Any remaining `KeyUnwrapFailed` (`9` cells) fails closed unconditionally with
///    `KeyUnwrapFailed` (never trusting an unauthenticated plaintext `save_seq`).
/// 5. Any remaining `NonCorruptFailClosed` (`7` cells) fails closed with its preserved error.
/// 6. Among the remaining `9` `{Absent, Valid, Corrupt}` cells, `(Valid(N), Valid(N))` fails
///    closed with `IntegrityUndefined` (clone/rollback rejection), while `(Valid(N), Corrupt)` /
///    `(Corrupt, Valid(N))` returns the healthy slot plus `SlotHealth::DegradedCorruptPeer`
///    without mutating storage.
pub(super) fn resolve_slot_pair(
    slot_a: SlotProbe,
    slot_b: SlotProbe,
) -> Result<Option<(LoadedSlot, SlotHealth)>, SlotSealError> {
    if let SlotProbe::Acl(e) = slot_a {
        return Err(SlotSealError::Acl(e));
    }
    if let SlotProbe::Acl(e) = slot_b {
        return Err(SlotSealError::Acl(e));
    }
    if let SlotProbe::TransientIo(kind) = slot_a {
        return Err(SlotSealError::TransientIo(kind));
    }
    if let SlotProbe::TransientIo(kind) = slot_b {
        return Err(SlotSealError::TransientIo(kind));
    }
    if matches!(slot_a, SlotProbe::KeyProviderUnavailable)
        || matches!(slot_b, SlotProbe::KeyProviderUnavailable)
    {
        return Err(SlotSealError::KeyProviderUnavailable);
    }
    if matches!(slot_a, SlotProbe::KeyUnwrapFailed) || matches!(slot_b, SlotProbe::KeyUnwrapFailed)
    {
        return Err(SlotSealError::KeyUnwrapFailed);
    }
    if let SlotProbe::NonCorruptFailClosed(err) = slot_a {
        return Err(err);
    }
    if let SlotProbe::NonCorruptFailClosed(err) = slot_b {
        return Err(err);
    }

    match (slot_a, slot_b) {
        (SlotProbe::Absent, SlotProbe::Absent) => Ok(None),
        (SlotProbe::Valid(va), SlotProbe::Absent) => {
            let health = SlotHealth::Healthy {
                active_slot: SlotId::SlotA,
                save_seq: va.save_seq,
                used_recovery_only: va.used_recovery_only,
            };
            Ok(Some((*va, health)))
        }
        (SlotProbe::Absent, SlotProbe::Valid(vb)) => {
            let health = SlotHealth::Healthy {
                active_slot: SlotId::SlotB,
                save_seq: vb.save_seq,
                used_recovery_only: vb.used_recovery_only,
            };
            Ok(Some((*vb, health)))
        }
        (SlotProbe::Valid(va), SlotProbe::Valid(vb)) => {
            if va.save_seq == vb.save_seq {
                return Err(SlotSealError::IntegrityUndefined);
            }
            if va.save_seq > vb.save_seq {
                let health = SlotHealth::Healthy {
                    active_slot: SlotId::SlotA,
                    save_seq: va.save_seq,
                    used_recovery_only: va.used_recovery_only,
                };
                Ok(Some((*va, health)))
            } else {
                let health = SlotHealth::Healthy {
                    active_slot: SlotId::SlotB,
                    save_seq: vb.save_seq,
                    used_recovery_only: vb.used_recovery_only,
                };
                Ok(Some((*vb, health)))
            }
        }
        (SlotProbe::Valid(va), SlotProbe::Corrupt(_)) => {
            let health = SlotHealth::DegradedCorruptPeer {
                active_slot: SlotId::SlotA,
                corrupt_slot: SlotId::SlotB,
                save_seq: va.save_seq,
                used_recovery_only: va.used_recovery_only,
            };
            Ok(Some((*va, health)))
        }
        (SlotProbe::Corrupt(_), SlotProbe::Valid(vb)) => {
            let health = SlotHealth::DegradedCorruptPeer {
                active_slot: SlotId::SlotB,
                corrupt_slot: SlotId::SlotA,
                save_seq: vb.save_seq,
                used_recovery_only: vb.used_recovery_only,
            };
            Ok(Some((*vb, health)))
        }
        (SlotProbe::Corrupt(err), SlotProbe::Absent)
        | (SlotProbe::Absent, SlotProbe::Corrupt(err)) => Err(err),
        (SlotProbe::Corrupt(ea), SlotProbe::Corrupt(eb)) => {
            if ea == eb {
                Err(ea)
            } else {
                Err(SlotSealError::IntegrityUndefined)
            }
        }
        (SlotProbe::TransientIo(_), _)
        | (_, SlotProbe::TransientIo(_))
        | (SlotProbe::Acl(_), _)
        | (_, SlotProbe::Acl(_))
        | (SlotProbe::KeyProviderUnavailable, _)
        | (_, SlotProbe::KeyProviderUnavailable)
        | (SlotProbe::KeyUnwrapFailed, _)
        | (_, SlotProbe::KeyUnwrapFailed)
        | (SlotProbe::NonCorruptFailClosed(_), _)
        | (_, SlotProbe::NonCorruptFailClosed(_)) => Err(SlotSealError::IntegrityUndefined),
    }
}

/// Single-lock serialized mutable state for [`SealedSlotPipeline`].
///
/// Consolidating key ring, anti-rollback high-water map, and slot alternation cache behind one
/// `Mutex<PipelineState>` eliminates lock-ordering hazards and guarantees every public pipeline
/// read-modify-write sequence (`save`, `load_with_health`, `heal_degraded_slot`, `rotate_kek`,
/// `export_sealed_capsule`, `import_sealed_export`, `persistent_release_space`, `replace_keys`)
/// acquires the lock at most once without re-entrant self-deadlock.
struct PipelineState {
    keys: Box<dyn DekWrapPort>,
    high_water_save_seq: BTreeMap<String, u64>,
    last_active_slot: BTreeMap<String, (SlotId, u64)>,
}

/// Port-backed Per-File Slot Seal [`SpaceStateStore`] persisting every `.lmnkl` space across
/// strictly two physical slots (`<stem>.a.lmnkl` and `<stem>.b.lmnkl`).
pub struct SealedSlotPipeline<S, C, N> {
    slots: S,
    crypto: C,
    nonce_source: N,
    mode: PersistenceMode,
    integrity_policy: IntegrityPolicy,
    signing_key: Option<Box<dyn SigningKeyPort>>,
    min_seal_scheme: u16,
    state: Mutex<PipelineState>,
}

impl<S, C, N> fmt::Debug for SealedSlotPipeline<S, C, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.state.lock() {
            Ok(st) => write!(
                f,
                "SealedSlotPipeline {{ mode: {:?}, integrity_policy: {:?}, min_seal_scheme: {}, \
                 has_primary_kek: {}, has_recovery_kek: {}, has_signing_key: {} }}",
                self.mode,
                self.integrity_policy,
                self.min_seal_scheme,
                st.keys.supports_role(WrapKeyRole::Primary),
                st.keys.supports_role(WrapKeyRole::Recovery),
                self.signing_key.is_some()
            ),
            Err(_) => write!(
                f,
                "SealedSlotPipeline {{ mode: {:?}, integrity_policy: {:?}, min_seal_scheme: {}, \
                 state: <poisoned>, has_signing_key: {} }}",
                self.mode,
                self.integrity_policy,
                self.min_seal_scheme,
                self.signing_key.is_some()
            ),
        }
    }
}

impl<S, C, N> SealedSlotPipeline<S, C, N>
where
    S: RawSlotStore,
    C: DigestPort + AeadCipherPort + SignatureVerifierPort,
    N: TempNonceSource,
{
    /// Creates a [`SealedSlotPipeline`] over `slots`, `crypto`, `nonce_source`, and `keys`.
    #[must_use]
    pub fn new(
        slots: S,
        crypto: C,
        nonce_source: N,
        keys: Box<dyn DekWrapPort>,
        mode: PersistenceMode,
        integrity_policy: IntegrityPolicy,
    ) -> Self {
        Self {
            slots,
            crypto,
            nonce_source,
            mode,
            integrity_policy,
            signing_key: None,
            min_seal_scheme: SEAL_SCHEME_XCHACHA20_POLY1305,
            state: Mutex::new(PipelineState {
                keys,
                high_water_save_seq: BTreeMap::new(),
                last_active_slot: BTreeMap::new(),
            }),
        }
    }

    /// Attaches an optional Ed25519 [`SigningKeyPort`] for inner `LMNK` container signing.
    #[must_use]
    pub fn with_signing_key(mut self, signing_key: Box<dyn SigningKeyPort>) -> Self {
        self.signing_key = Some(signing_key);
        self
    }

    /// Sets the minimum acceptable `seal_scheme_id` enforced on both active and fallback slots.
    #[must_use]
    pub const fn with_min_seal_scheme(mut self, min_seal_scheme: u16) -> Self {
        self.min_seal_scheme = min_seal_scheme;
        self
    }

    /// Returns the configured [`PersistenceMode`].
    #[inline(always)]
    #[must_use]
    pub const fn mode(&self) -> PersistenceMode {
        self.mode
    }

    /// Borrows the underlying [`RawSlotStore`].
    #[inline(always)]
    #[must_use]
    pub const fn raw_store(&self) -> &S {
        &self.slots
    }

    #[inline]
    fn lock_state(&self) -> Result<MutexGuard<'_, PipelineState>, SlotSealError> {
        self.state
            .lock()
            .map_err(|_| SlotSealError::IntegrityUndefined)
    }

    /// Atomically replaces the active [`DekWrapPort`] via shared reference (`&self`, safe across
    /// `Arc<SealedSlotPipeline>`) while preserving process-local monotonic `high_water_save_seq`
    /// anti-rollback tracking.
    ///
    /// - The previous key-wrap port is dropped immediately, zero-scrubbing any local KEK bytes
    ///   via [`Drop`].
    /// - Cached `last_active_slot` entries are cleared so the next [`Self::save`] re-authenticates
    ///   on-disk slots under the replacement port.
    /// - Replacing with a Recovery-only port immediately enforces
    ///   [`SlotSealError::PrimaryKekRequired`] on [`Self::save`] and
    ///   [`Self::heal_degraded_slot`].
    ///
    /// # Errors
    /// Returns [`SlotSealError::IntegrityUndefined`] fail-closed if the internal serialization
    /// lock was poisoned by an earlier backing-store panic (still dropping `new_keys`).
    pub fn replace_keys<K: DekWrapPort + 'static>(&self, new_keys: K) -> Result<(), SlotSealError> {
        let mut st = self.lock_state()?;
        st.keys = Box::new(new_keys);
        st.last_active_slot.clear();
        Ok(())
    }

    fn read_raw_slot(
        &self,
        phys_path: &ValidatedRelKey,
    ) -> Result<Result<ScrubVecGuard, SlotProbe>, SlotSealError> {
        match self
            .slots
            .read_confined_slot(phys_path, LMSL_MAX_FRAME_BYTES)
        {
            Ok(Some(bytes)) => {
                let guard = ScrubVecGuard::new(bytes);
                if (guard.len() as u64) > LMSL_MAX_FRAME_BYTES {
                    return Ok(Err(SlotProbe::Corrupt(SlotSealError::MalformedFrame)));
                }
                Ok(Ok(guard))
            }
            Ok(None) => Ok(Err(SlotProbe::Absent)),
            Err(StorageError::PathGuard(pg)) => Err(SlotSealError::PathGuard(pg)),
            Err(StorageError::LimitExceeded) => {
                Ok(Err(SlotProbe::Corrupt(SlotSealError::MalformedFrame)))
            }
            Err(StorageError::TransientIo(kind)) => Ok(Err(SlotProbe::TransientIo(kind))),
            Err(StorageError::Acl(e)) => Ok(Err(SlotProbe::Acl(e))),
            Err(other) => Ok(Err(SlotProbe::Corrupt(SlotSealError::from(other)))),
        }
    }

    fn probe_single_slot_bytes(
        &self,
        raw: &[u8],
        expected_slot: SlotId,
        expected_space_binding: [u8; 32],
        keys: &dyn DekWrapPort,
    ) -> SlotProbe {
        let unsealed = match unseal_slot_bytes(
            raw,
            expected_slot,
            expected_space_binding,
            self.min_seal_scheme,
            keys,
            &self.crypto,
        ) {
            Ok(u) => u,
            Err(err) => return SlotProbe::from_slot_error(err),
        };

        match decode_lmnkl_structural_with_port(
            &unsealed.inner_lmnk,
            &self.integrity_policy,
            &self.crypto,
            &self.crypto,
        ) {
            Ok(state) => SlotProbe::Valid(Box::new(LoadedSlot {
                state,
                save_seq: unsealed.header.save_seq,
                used_recovery_only: unsealed.used_recovery_only,
            })),
            Err(e) => SlotProbe::from_slot_error(SlotSealError::StateIo(e)),
        }
    }

    fn probe_single_slot(
        &self,
        phys_path: &ValidatedRelKey,
        expected_slot: SlotId,
        expected_space_binding: [u8; 32],
        keys: &dyn DekWrapPort,
    ) -> Result<SlotProbe, SlotSealError> {
        let raw = match self.read_raw_slot(phys_path)? {
            Ok(raw) => raw,
            Err(probe) => return Ok(probe),
        };
        let probe = self.probe_single_slot_bytes(&raw, expected_slot, expected_space_binding, keys);
        drop(raw);
        Ok(probe)
    }

    pub(super) fn probe_single_slot_dual_keys(
        &self,
        phys_path: &ValidatedRelKey,
        expected_slot: SlotId,
        expected_space_binding: [u8; 32],
        preferred_keys: &dyn DekWrapPort,
        fallback_keys: &dyn DekWrapPort,
    ) -> Result<SlotProbe, SlotSealError> {
        let raw = match self.read_raw_slot(phys_path)? {
            Ok(raw) => raw,
            Err(probe) => return Ok(probe),
        };
        let first = self.probe_single_slot_bytes(
            &raw,
            expected_slot,
            expected_space_binding,
            preferred_keys,
        );
        let probe = if matches!(first, SlotProbe::KeyUnwrapFailed) {
            self.probe_single_slot_bytes(&raw, expected_slot, expected_space_binding, fallback_keys)
        } else {
            first
        };
        drop(raw);
        Ok(probe)
    }

    fn current_high_water_locked(st: &PipelineState, rel_path: &str) -> u64 {
        st.high_water_save_seq.get(rel_path).copied().unwrap_or(0)
    }

    fn check_high_water_locked(
        st: &PipelineState,
        rel_path: &str,
        observed: u64,
    ) -> Result<(), SlotSealError> {
        let hw = Self::current_high_water_locked(st, rel_path);
        if hw > 0 && observed < hw {
            return Err(SlotSealError::RollbackDetected {
                high_water: hw,
                observed,
            });
        }
        Ok(())
    }

    fn enforce_high_water_locked(
        st: &mut PipelineState,
        rel_path: &str,
        observed: u64,
    ) -> Result<(), SlotSealError> {
        if let Some(&hw) = st.high_water_save_seq.get(rel_path)
            && observed < hw
        {
            return Err(SlotSealError::RollbackDetected {
                high_water: hw,
                observed,
            });
        }
        st.high_water_save_seq
            .insert(rel_path.to_string(), observed);
        Ok(())
    }

    fn record_written_slot_locked(
        st: &mut PipelineState,
        rel_path: &str,
        slot: SlotId,
        save_seq: u64,
    ) {
        let entry = st
            .high_water_save_seq
            .entry(rel_path.to_string())
            .or_insert(0);
        if save_seq > *entry {
            *entry = save_seq;
        }
        st.last_active_slot
            .insert(rel_path.to_string(), (slot, save_seq));
    }

    fn write_sealed_slot(
        &self,
        target: SealWriteTarget<'_>,
        state: &DormantSpaceState,
        keys: &dyn DekWrapPort,
    ) -> Result<(), SlotSealError> {
        let inner = ScrubVecGuard::new(encode_lmnkl_with_port(
            state,
            &self.crypto,
            self.signing_key.as_deref(),
        )?);
        let frame = ScrubVecGuard::new(seal_slot_bytes(
            &inner,
            target.slot_id,
            target.save_seq,
            target.space_binding_blake3,
            keys,
            &self.crypto,
            &self.nonce_source,
        )?);
        drop(inner);
        let write_res = if target.create_new {
            self.slots
                .write_confined_slot_create_new(target.phys_path, &frame)
        } else {
            self.slots
                .write_confined_slot_atomic(target.phys_path, &frame)
        };
        drop(frame);
        write_res.map_err(SlotSealError::from)
    }

    fn derive_physical_slot_keys(
        rel_path: &str,
    ) -> Result<(ValidatedRelKey, ValidatedRelKey), SlotSealError> {
        let (path_a, path_b) = derive_physical_slot_paths(rel_path)?;
        Ok((
            ValidatedRelKey::from_known_valid(path_a),
            ValidatedRelKey::from_known_valid(path_b),
        ))
    }

    fn load_with_health_locked(
        &self,
        st: &mut PipelineState,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<Option<(DormantSpaceState, SlotHealth)>, SlotSealError> {
        let (path_a, path_b) = Self::derive_physical_slot_keys(rel_path)?;
        let probe_a = self.probe_single_slot(
            &path_a,
            SlotId::SlotA,
            expect.space_binding_blake3,
            st.keys.as_ref(),
        )?;
        let probe_b = self.probe_single_slot(
            &path_b,
            SlotId::SlotB,
            expect.space_binding_blake3,
            st.keys.as_ref(),
        )?;
        let Some((loaded, health)) = resolve_slot_pair(probe_a, probe_b)? else {
            return Ok(None);
        };
        validate_state_load_expectation(&loaded.state, expect)?;
        Self::enforce_high_water_locked(st, rel_path, loaded.save_seq)?;

        let active_slot = match health {
            SlotHealth::Healthy { active_slot, .. }
            | SlotHealth::DegradedCorruptPeer { active_slot, .. } => active_slot,
        };
        if loaded.used_recovery_only {
            st.last_active_slot.remove(rel_path);
        } else {
            st.last_active_slot
                .insert(rel_path.to_string(), (active_slot, loaded.save_seq));
        }
        Ok(Some((loaded.state, health)))
    }

    /// Strictly read-only 64-state load over `<stem>.a.lmnkl` and `<stem>.b.lmnkl` (`0` writes,
    /// `0` quarantines, `0` deletes; safe on read-only mounts and deterministic under `INV-10`).
    ///
    /// # Errors
    /// Returns [`SlotSealError`] on path guard failure, `TransientIo`, `Acl`, `KeyUnwrapFailed`,
    /// rollback below process high-water mark, scheme downgrade, space-binding mismatch,
    /// `Valid(N) == Valid(N)` clone, dual corruption, or inner semantic verification failure.
    pub fn load_with_health(
        &self,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<Option<(DormantSpaceState, SlotHealth)>, SlotSealError> {
        let mut st = self.lock_state()?;
        self.load_with_health_locked(&mut st, rel_path, expect)
    }

    /// Atomically seals and writes `state` into the alternating physical slot (`SlotA(1) ->
    /// SlotB(2) -> SlotA(3) ...`) with a fresh 256-bit DEK, fresh 192-bit nonces, and checked
    /// `save_seq = current.checked_add(1)`.
    ///
    /// # Errors
    /// Returns [`SlotSealError`] in ephemeral mode, on Recovery-only boot, on `save_seq`
    /// overflow, or when cold slot probing encounters `TransientIo` / `Acl` / `KeyUnwrapFailed` /
    /// integrity corruption.
    pub fn save(
        &self,
        rel_path: &str,
        space_binding_blake3: [u8; 32],
        state: &DormantSpaceState,
    ) -> Result<SaveReceipt, SlotSealError> {
        if self.mode == PersistenceMode::Ephemeral {
            return Err(SlotSealError::EphemeralPersistDenied);
        }
        let mut st = self.lock_state()?;
        if !st.keys.supports_role(WrapKeyRole::Primary) {
            return Err(SlotSealError::PrimaryKekRequired);
        }
        let (path_a, path_b) = Self::derive_physical_slot_keys(rel_path)?;

        let cached = st.last_active_slot.get(rel_path).copied();

        let (target_slot, next_seq) = if let Some((prev_slot, prev_seq)) = cached {
            let base_seq = prev_seq.max(Self::current_high_water_locked(&st, rel_path));
            let next_seq = base_seq
                .checked_add(1)
                .ok_or(SlotSealError::SaveSeqOverflow)?;
            (prev_slot.peer(), next_seq)
        } else {
            let probe_a = self.probe_single_slot(
                &path_a,
                SlotId::SlotA,
                space_binding_blake3,
                st.keys.as_ref(),
            )?;
            let probe_b = self.probe_single_slot(
                &path_b,
                SlotId::SlotB,
                space_binding_blake3,
                st.keys.as_ref(),
            )?;
            match resolve_slot_pair(probe_a, probe_b)? {
                None => {
                    let hw = Self::current_high_water_locked(&st, rel_path);
                    let next_seq = hw.checked_add(1).ok_or(SlotSealError::SaveSeqOverflow)?;
                    (SlotId::SlotA, next_seq)
                }
                Some((loaded, health)) => {
                    if loaded.used_recovery_only {
                        return Err(SlotSealError::PrimaryKekRequired);
                    }
                    Self::enforce_high_water_locked(&mut st, rel_path, loaded.save_seq)?;
                    let active_slot = match health {
                        SlotHealth::Healthy { active_slot, .. }
                        | SlotHealth::DegradedCorruptPeer { active_slot, .. } => active_slot,
                    };
                    let next_seq = loaded
                        .save_seq
                        .checked_add(1)
                        .ok_or(SlotSealError::SaveSeqOverflow)?;
                    (active_slot.peer(), next_seq)
                }
            }
        };

        let phys = match target_slot {
            SlotId::SlotA => &path_a,
            SlotId::SlotB => &path_b,
            SlotId::Export => return Err(SlotSealError::MalformedFrame),
        };
        self.write_sealed_slot(
            SealWriteTarget {
                phys_path: phys,
                slot_id: target_slot,
                save_seq: next_seq,
                space_binding_blake3,
                create_new: false,
            },
            state,
            st.keys.as_ref(),
        )?;
        Self::record_written_slot_locked(&mut st, rel_path, target_slot, next_seq);
        Ok(SaveReceipt {
            slot: target_slot,
            save_seq: next_seq,
        })
    }

    /// Explicitly heals a confirmed degraded corrupt peer slot by re-sealing the authenticated
    /// healthy state into `corrupt_slot` with `save_seq = N + 1`, a fresh 256-bit DEK, and fresh
    /// 192-bit nonces.
    ///
    /// Strictly refused on Recovery-only boot (`PrimaryKekRequired`), in ephemeral mode, and
    /// whenever the pair is healthy, absent, or encounters `TransientIo` / `Acl` /
    /// `KeyUnwrapFailed`.
    ///
    /// # Errors
    /// Returns [`SlotSealError`] when healing is forbidden, unnecessary, or fails verification.
    pub fn heal_degraded_slot(
        &self,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<SaveReceipt, SlotSealError> {
        if self.mode == PersistenceMode::Ephemeral {
            return Err(SlotSealError::EphemeralPersistDenied);
        }
        let mut st = self.lock_state()?;
        if !st.keys.supports_role(WrapKeyRole::Primary) {
            return Err(SlotSealError::PrimaryKekRequired);
        }
        let (path_a, path_b) = Self::derive_physical_slot_keys(rel_path)?;
        let Some((state, health)) = self.load_with_health_locked(&mut st, rel_path, expect)? else {
            return Err(SlotSealError::NoDegradedSlot);
        };
        let SlotHealth::DegradedCorruptPeer {
            corrupt_slot,
            save_seq,
            used_recovery_only,
            ..
        } = health
        else {
            return Err(SlotSealError::NoDegradedSlot);
        };
        if used_recovery_only {
            return Err(SlotSealError::PrimaryKekRequired);
        }
        let next_seq = save_seq
            .checked_add(1)
            .ok_or(SlotSealError::SaveSeqOverflow)?;
        let phys = match corrupt_slot {
            SlotId::SlotA => &path_a,
            SlotId::SlotB => &path_b,
            SlotId::Export => return Err(SlotSealError::MalformedFrame),
        };
        self.write_sealed_slot(
            SealWriteTarget {
                phys_path: phys,
                slot_id: corrupt_slot,
                save_seq: next_seq,
                space_binding_blake3: expect.space_binding_blake3,
                create_new: false,
            },
            &state,
            st.keys.as_ref(),
        )?;
        Self::record_written_slot_locked(&mut st, rel_path, corrupt_slot, next_seq);
        Ok(SaveReceipt {
            slot: corrupt_slot,
            save_seq: next_seq,
        })
    }

    /// Explicitly quarantines one confirmed corrupt physical slot (`<stem>.{a,b}.lmnkl` ->
    /// `<stem>.{a,b}.lmnkl.corrupt`) outside `load_with_health`.
    ///
    /// # Errors
    /// Returns [`SlotSealError`] in ephemeral mode, on invalid locator, `SlotId::Export`, or if
    /// the `.corrupt` path would exceed `MAX_ARCHIVE_PATH_BYTES`.
    pub fn quarantine_corrupt_slot(
        &self,
        rel_path: &str,
        slot: SlotId,
    ) -> Result<(), SlotSealError> {
        if self.mode == PersistenceMode::Ephemeral {
            return Err(SlotSealError::EphemeralPersistDenied);
        }
        let _st = self.lock_state()?;
        let (path_a, path_b) = Self::derive_physical_slot_keys(rel_path)?;
        let phys = match slot {
            SlotId::SlotA => path_a,
            SlotId::SlotB => path_b,
            SlotId::Export => return Err(SlotSealError::MalformedFrame),
        };
        if phys.as_str().len() + ".corrupt".len() > MAX_ARCHIVE_PATH_BYTES {
            return Err(SlotSealError::PathGuard(
                crate::path_policy::PathGuardError::LengthExceeded {
                    len: phys.as_str().len() + ".corrupt".len(),
                    max: MAX_ARCHIVE_PATH_BYTES,
                },
            ));
        }
        self.slots.quarantine_corrupt(&phys);
        Ok(())
    }

    /// Crash-resumable 2-slot KEK rotation authenticating both `.a.lmnkl` and `.b.lmnkl` against
    /// `(new_keys, old_keys)` before sequentially converging both slots (`N+1` on peer, then
    /// `N+2` on winner) strictly under `new_keys`.
    ///
    /// # Errors
    /// Returns [`SlotSealError`] in ephemeral mode, when `new_keys` lacks a Primary KEK, when no
    /// valid state exists, or on any I/O, unwrap, integrity, or overflow error.
    pub fn rotate_kek(
        &self,
        rel_path: &str,
        expect: StateLoadExpectation,
        old_keys: &dyn DekWrapPort,
        new_keys: &dyn DekWrapPort,
    ) -> Result<SaveReceipt, SlotSealError> {
        if self.mode == PersistenceMode::Ephemeral {
            return Err(SlotSealError::EphemeralPersistDenied);
        }
        if !new_keys.supports_role(WrapKeyRole::Primary) {
            return Err(SlotSealError::PrimaryKekRequired);
        }
        let mut st = self.lock_state()?;
        let (path_a, path_b) = Self::derive_physical_slot_keys(rel_path)?;
        let probe_a = self.probe_single_slot_dual_keys(
            &path_a,
            SlotId::SlotA,
            expect.space_binding_blake3,
            new_keys,
            old_keys,
        )?;
        let probe_b = self.probe_single_slot_dual_keys(
            &path_b,
            SlotId::SlotB,
            expect.space_binding_blake3,
            new_keys,
            old_keys,
        )?;
        let Some((loaded, health)) = resolve_slot_pair(probe_a, probe_b)? else {
            return Err(SlotSealError::NotFound);
        };
        validate_state_load_expectation(&loaded.state, expect)?;
        Self::enforce_high_water_locked(&mut st, rel_path, loaded.save_seq)?;

        let active_slot = match health {
            SlotHealth::Healthy { active_slot, .. }
            | SlotHealth::DegradedCorruptPeer { active_slot, .. } => active_slot,
        };
        let peer_slot = active_slot.peer();
        let seq1 = loaded
            .save_seq
            .checked_add(1)
            .ok_or(SlotSealError::SaveSeqOverflow)?;
        let seq2 = seq1.checked_add(1).ok_or(SlotSealError::SaveSeqOverflow)?;

        let (peer_path, active_path) = match active_slot {
            SlotId::SlotA => (&path_b, &path_a),
            SlotId::SlotB => (&path_a, &path_b),
            SlotId::Export => return Err(SlotSealError::MalformedFrame),
        };
        // Step 1: Write peer slot first so winning slot remains intact on mid-rotation crash.
        // Invalidate the warm active-slot cache instead of caching the new_keys write because
        // `st.keys` still holds `old_keys` until `replace_keys(new_keys)` is called; any
        // premature `save()` must re-probe disk and fail closed with `KeyUnwrapFailed`.
        self.write_sealed_slot(
            SealWriteTarget {
                phys_path: peer_path,
                slot_id: peer_slot,
                save_seq: seq1,
                space_binding_blake3: expect.space_binding_blake3,
                create_new: false,
            },
            &loaded.state,
            new_keys,
        )?;
        Self::enforce_high_water_locked(&mut st, rel_path, seq1)?;
        st.last_active_slot.remove(rel_path);

        // Step 2: Converge the original winning slot so zero old-KEK material remains on disk.
        self.write_sealed_slot(
            SealWriteTarget {
                phys_path: active_path,
                slot_id: active_slot,
                save_seq: seq2,
                space_binding_blake3: expect.space_binding_blake3,
                create_new: false,
            },
            &loaded.state,
            new_keys,
        )?;
        Self::enforce_high_water_locked(&mut st, rel_path, seq2)?;
        st.last_active_slot.remove(rel_path);
        Ok(SaveReceipt {
            slot: active_slot,
            save_seq: seq2,
        })
    }

    /// Consumes a one-shot [`HumanExportWitness`] to mint a Recovery-only [`SealedExportLease`]
    /// (`slot_id = Export`, `KeyWrap[0]` completely stripped, fresh DEK & nonces) for portable
    /// backup export.
    ///
    /// # Errors
    /// Returns [`SlotSealError::RecoveryKekRequired`] when no Recovery Portable KEK is configured,
    /// [`SlotSealError::NotFound`] when no slot exists, or any load/sealing error.
    pub fn export_sealed_capsule(
        &self,
        witness: HumanExportWitness,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<SealedExportLease, SlotSealError> {
        if !witness.matches_binding(&expect.space_binding_blake3) {
            return Err(SlotSealError::SpaceBindingMismatch);
        }
        let mut st = self.lock_state()?;
        if !st.keys.supports_role(WrapKeyRole::Recovery) {
            return Err(SlotSealError::RecoveryKekRequired);
        }
        let Some((state, health)) = self.load_with_health_locked(&mut st, rel_path, expect)? else {
            return Err(SlotSealError::NotFound);
        };
        let save_seq = match health {
            SlotHealth::Healthy { save_seq, .. }
            | SlotHealth::DegradedCorruptPeer { save_seq, .. } => save_seq,
        };
        let inner = ScrubVecGuard::new(encode_lmnkl_with_port(
            &state,
            &self.crypto,
            self.signing_key.as_deref(),
        )?);
        let capsule = seal_slot_bytes(
            &inner,
            SlotId::Export,
            save_seq,
            expect.space_binding_blake3,
            st.keys.as_ref(),
            &self.crypto,
            &self.nonce_source,
        )?;
        drop(inner);
        Ok(SealedExportLease::new(
            capsule,
            save_seq,
            expect.space_binding_blake3,
        ))
    }

    /// Authenticates a Recovery-only `Export` capsule and atomically imports it into a fresh
    /// `<stem>.a.lmnkl` slot via `write_confined_slot_create_new`, failing closed with
    /// [`SlotSealError::AlreadyExists`] if EITHER `.a.lmnkl` or `.b.lmnkl` already exists (defeating
    /// mixed-slot A/B contamination).
    ///
    /// # Errors
    /// Returns [`SlotSealError`] in ephemeral mode, when Primary or Recovery KEK is missing, when
    /// either target slot exists, or on capsule authentication/verification failure.
    pub fn import_sealed_export(
        &self,
        rel_path: &str,
        capsule_bytes: &[u8],
        expect: StateLoadExpectation,
    ) -> Result<SaveReceipt, SlotSealError> {
        if self.mode == PersistenceMode::Ephemeral {
            return Err(SlotSealError::EphemeralPersistDenied);
        }
        let mut st = self.lock_state()?;
        if !st.keys.supports_role(WrapKeyRole::Primary) {
            return Err(SlotSealError::PrimaryKekRequired);
        }
        if !st.keys.supports_role(WrapKeyRole::Recovery) {
            return Err(SlotSealError::RecoveryKekRequired);
        }
        let (path_a, path_b) = Self::derive_physical_slot_keys(rel_path)?;

        // Fail-closed symmetric mixed-slot check: probe BOTH `.a.lmnkl` and `.b.lmnkl` before
        // deciding so `(Valid, Acl)` and `(Acl, Valid)` obey identical `Acl > TransientIo >
        // AlreadyExists` precedence.
        let probe_import = |phys: &ValidatedRelKey| match self.slots.read_confined_slot(phys, 1) {
            Ok(None) => ImportSlotCheck::Absent,
            Ok(Some(_)) | Err(StorageError::LimitExceeded) => ImportSlotCheck::Exists,
            Err(StorageError::PathGuard(pg)) => ImportSlotCheck::PathGuard(pg),
            Err(StorageError::Acl(e)) => ImportSlotCheck::Acl(e),
            Err(StorageError::TransientIo(kind)) => ImportSlotCheck::TransientIo(kind),
            Err(_) => ImportSlotCheck::Exists,
        };
        resolve_import_slot_pair(probe_import(&path_a), probe_import(&path_b))?;

        let unsealed = unseal_slot_bytes(
            capsule_bytes,
            SlotId::Export,
            expect.space_binding_blake3,
            self.min_seal_scheme,
            st.keys.as_ref(),
            &self.crypto,
        )?;
        let state = decode_lmnkl_structural_with_port(
            &unsealed.inner_lmnk,
            &self.integrity_policy,
            &self.crypto,
            &self.crypto,
        )?;
        validate_state_load_expectation(&state, expect)?;

        let import_seq = unsealed.header.save_seq.max(1);
        Self::check_high_water_locked(&st, rel_path, import_seq)?;
        self.write_sealed_slot(
            SealWriteTarget {
                phys_path: &path_a,
                slot_id: SlotId::SlotA,
                save_seq: import_seq,
                space_binding_blake3: expect.space_binding_blake3,
                create_new: true,
            },
            &state,
            st.keys.as_ref(),
        )?;
        Self::record_written_slot_locked(&mut st, rel_path, SlotId::SlotA, import_seq);
        Ok(SaveReceipt {
            slot: SlotId::SlotA,
            save_seq: import_seq,
        })
    }

    /// Deterministically classifies one slot for crash-safe release deletion ordering:
    /// - `PathGuard` / `TransientIo` -> fail closed (never guess delete order on transient I/O,
    ///   which could delete a newer locked slot before an older slot and cause rollback on crash)
    /// - Absent / corrupt / ACL-tampered / oversized -> `AbsentOrCorrupt` (deleted strictly first)
    /// - Valid `LMSL` header (`save_seq >= 1`) -> `ValidHeaderSeq(save_seq)` (lower deleted first)
    fn inspect_release_delete_rank(
        &self,
        phys_path: &ValidatedRelKey,
    ) -> Result<ReleaseDeleteRank, SlotSealError> {
        match self
            .slots
            .read_confined_slot(phys_path, LMSL_MAX_FRAME_BYTES)
        {
            Ok(Some(bytes)) => {
                let raw = ScrubVecGuard::new(bytes);
                if (raw.len() as u64) > LMSL_MAX_FRAME_BYTES {
                    return Ok(ReleaseDeleteRank::AbsentOrCorrupt);
                }
                match peek_lmsl_release_save_seq(&raw) {
                    Some(seq) => Ok(ReleaseDeleteRank::ValidHeaderSeq(seq)),
                    None => Ok(ReleaseDeleteRank::AbsentOrCorrupt),
                }
            }
            Ok(None) | Err(StorageError::Acl(_)) | Err(StorageError::LimitExceeded) => {
                Ok(ReleaseDeleteRank::AbsentOrCorrupt)
            }
            Err(StorageError::PathGuard(pg)) => Err(SlotSealError::PathGuard(pg)),
            Err(StorageError::TransientIo(kind)) => Err(SlotSealError::TransientIo(kind)),
            Err(_) => Ok(ReleaseDeleteRank::AbsentOrCorrupt),
        }
    }

    /// Deterministically erases all orphan temp files, `.corrupt` files, and physical A/B slots
    /// for logical `rel_path`, deleting corrupt/ACL-tampered and older (`lower save_seq`) slots
    /// strictly before the newest (`higher save_seq`) slot so a mid-release power failure can
    /// never resurrect an older state on reboot (`Persistent Release`).
    ///
    /// # Errors
    /// Returns [`SlotSealError`] on invalid locator, transient I/O preventing safe order
    /// determination, or backing-store deletion failure.
    pub fn persistent_release_space(&self, rel_path: &str) -> Result<(), SlotSealError> {
        let (path_a, path_b) = Self::derive_physical_slot_keys(rel_path)?;
        let rel_key = ValidatedRelKey::parse(rel_path)?;
        let stem_key = ValidatedRelKey::parse(&rel_path[..rel_path.len() - 6])?;
        if self.mode == PersistenceMode::Ephemeral {
            let mut st = self.lock_state()?;
            st.high_water_save_seq.remove(rel_path);
            st.last_active_slot.remove(rel_path);
            return Ok(());
        }
        let mut st = self.lock_state()?;
        // 1. Inspect both slots BEFORE mutating anything so a transient I/O error fails closed
        //    with zero partial deletion and zero risk of rollback resurrection.
        let rank_a = self.inspect_release_delete_rank(&path_a)?;
        let rank_b = self.inspect_release_delete_rank(&path_b)?;

        // 2. Sweep strictly matching orphan temp files first (never touching sibling prefixes).
        let _ = self.slots.sweep_orphan_temps(&path_a)?;
        let _ = self.slots.sweep_orphan_temps(&path_b)?;
        let _ = self.slots.sweep_orphan_temps(&rel_key)?;
        let _ = self.slots.sweep_orphan_temps(&stem_key)?;

        // 3. Remove quarantined `.corrupt` siblings before active slots.
        let corrupt_a = format!("{path_a}.corrupt");
        if let Ok(corrupt_a_key) = ValidatedRelKey::parse(&corrupt_a) {
            self.slots.delete_slot(&corrupt_a_key)?;
        }
        let corrupt_b = format!("{path_b}.corrupt");
        if let Ok(corrupt_b_key) = ValidatedRelKey::parse(&corrupt_b) {
            self.slots.delete_slot(&corrupt_b_key)?;
        }

        // 4. Delete absent/corrupt/ACL (rank 0) and older (`lower save_seq`) slot strictly BEFORE
        //    the newest (`higher save_seq`) slot so a crash after deleting the first slot never
        //    exposes an older snapshot for rollback resurrection, while always invoking
        //    `delete_slot` on both paths so backing stores also scrub any quarantined entries.
        if rank_b < rank_a {
            self.slots.delete_slot(&path_b)?;
            self.slots.delete_slot(&path_a)?;
        } else {
            self.slots.delete_slot(&path_a)?;
            self.slots.delete_slot(&path_b)?;
        }

        st.high_water_save_seq.remove(rel_path);
        st.last_active_slot.remove(rel_path);
        Ok(())
    }
}

impl<S, C, N> SpaceStateStore for SealedSlotPipeline<S, C, N>
where
    S: RawSlotStore,
    C: DigestPort + AeadCipherPort + SignatureVerifierPort,
    N: TempNonceSource,
{
    #[inline(always)]
    fn mode(&self) -> PersistenceMode {
        self.mode
    }

    fn compute_space_binding(&self, spec: SpaceBindingSpec<'_>) -> [u8; 32] {
        compute_space_binding_blake3(
            &self.crypto,
            spec.blueprint_scope,
            spec.space_name,
            spec.domain,
            spec.is_local_only,
        )
    }

    fn load_state(
        &self,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<Option<DormantSpaceState>, StateStoreError> {
        self.load_with_health(rel_path, expect)
            .map(|opt| opt.map(|(state, _)| state))
            .map_err(StateStoreError::from)
    }

    fn save_state(
        &self,
        rel_path: &str,
        space_binding_blake3: [u8; 32],
        state: &DormantSpaceState,
    ) -> Result<(), StateStoreError> {
        self.save(rel_path, space_binding_blake3, state)
            .map(|_| ())
            .map_err(StateStoreError::from)
    }

    fn delete_state(&self, rel_path: &str) -> Result<(), StateStoreError> {
        self.persistent_release_space(rel_path)
            .map_err(StateStoreError::from)
    }
}
