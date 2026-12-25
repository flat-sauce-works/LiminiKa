// name: substrate/interpretation/codec/src/seal/pipeline.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strict 2-slot (`<stem>.a.lmnkl` / `<stem>.b.lmnkl`) 36-state Per-File Slot Seal pipeline
//! (`0` external deps, `0 std::fs`, `0 unsafe`, WASM).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Mutex, MutexGuard};

use crate::integrity_codec::IntegrityPolicy;
use crate::path_policy::{MAX_ARCHIVE_PATH_BYTES, derive_physical_slot_paths};
use crate::ports::{
    AclEnforceError, KeyProvider, RawSlotStore, SignatureVerifier, SigningKeyPort, SlotKeyRing,
    StateSealCipher, StorageError, TempNonceSource,
};
use crate::seal::envelope::{LmslHeader, seal_slot_bytes, unseal_slot_bytes};
use crate::seal::{
    HumanExportWitness, LMSL_MAX_ENVELOPE_BYTES, SEAL_SCHEME_XCHACHA20_POLY1305, SaveReceipt,
    SealedExportLease, SlotHealth, SlotId, SlotSealError, compute_space_binding_blake3,
};
use crate::state_io::{
    decode_lmnkl_structural_with_port, encode_lmnkl_with_port, validate_state_load_expectation,
};
use crate::state_store::{
    DormantSpaceState, PersistenceMode, ScrubVecGuard, SpaceBindingSpec, SpaceStateStore,
    StateLoadExpectation, StateStoreError,
};

#[derive(Debug)]
struct LoadedSlot {
    state: DormantSpaceState,
    save_seq: u64,
    used_recovery_only: bool,
}

#[derive(Debug)]
enum SlotProbe {
    Absent,
    Valid(Box<LoadedSlot>),
    Corrupt(SlotSealError),
    KeyUnwrapFailed,
    Acl(AclEnforceError),
    TransientIo(std::io::ErrorKind),
}

struct SealWriteTarget<'a> {
    phys_path: &'a str,
    slot_id: SlotId,
    save_seq: u64,
    space_binding_blake3: [u8; 32],
    create_new: bool,
}

enum ImportSlotCheck {
    Absent,
    Exists,
    PathGuard(crate::path_policy::PathGuardError),
    Acl(AclEnforceError),
    TransientIo(std::io::ErrorKind),
}

/// Canonical severity-ordered precedence for `import_sealed_export` across `(SlotA, SlotB)`,
/// mirroring [`resolve_slot_pair`]: `PathGuard > Acl > TransientIo > AlreadyExists`.
fn resolve_import_slot_pair(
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

/// Pure `6 x 6 = 36`-state deterministic A/B slot resolver.
///
/// Enforces a strict monotonic severity precedence:
/// 1. Any `Acl` (11 cells) fails closed unconditionally with `SlotSealError::Acl` (confirmed
///    ownership/permission tamper takes priority over transient I/O and all other states).
/// 2. Any remaining `TransientIo` (9 cells) fails closed with `TransientIo` (zero fallback, zero
///    quarantine).
/// 3. Any remaining `KeyUnwrapFailed` (7 cells) fails closed unconditionally with
///    `KeyUnwrapFailed` (never trusting an unauthenticated plaintext `save_seq`).
/// 4. `(Valid(N), Valid(N))` fails closed with `IntegrityUndefined` (clone/rollback rejection).
/// 5. `(Valid(N), Corrupt)` / `(Corrupt, Valid(N))` returns the healthy slot plus
///    `SlotHealth::DegradedCorruptPeer` without mutating storage.
fn resolve_slot_pair(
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
    if matches!(slot_a, SlotProbe::KeyUnwrapFailed) || matches!(slot_b, SlotProbe::KeyUnwrapFailed)
    {
        return Err(SlotSealError::KeyUnwrapFailed);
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
        | (SlotProbe::KeyUnwrapFailed, _)
        | (_, SlotProbe::KeyUnwrapFailed) => Err(SlotSealError::IntegrityUndefined),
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
    keys: Box<dyn KeyProvider>,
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
                st.keys.primary_kek().is_some(),
                st.keys.recovery_kek().is_some(),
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
    C: StateSealCipher + SignatureVerifier,
    N: TempNonceSource,
{
    /// Creates a [`SealedSlotPipeline`] over `slots`, `crypto`, `nonce_source`, and `keys`.
    #[must_use]
    pub fn new(
        slots: S,
        crypto: C,
        nonce_source: N,
        keys: Box<dyn KeyProvider>,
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

    /// Atomically replaces the active [`SlotKeyRing`] via shared reference (`&self`, safe across
    /// `Arc<SealedSlotPipeline>`) while preserving process-local monotonic `high_water_save_seq`
    /// anti-rollback tracking.
    ///
    /// - The previous key provider is dropped immediately, zero-scrubbing prior KEK bytes via
    ///   [`Drop`].
    /// - Cached `last_active_slot` entries are cleared so the next [`Self::save`] re-authenticates
    ///   on-disk slots under the replacement key ring.
    /// - Replacing with a Recovery-only key ring immediately enforces
    ///   [`SlotSealError::PrimaryKekRequired`] on [`Self::save`] and
    ///   [`Self::heal_degraded_slot`]; replacing with a key ring carrying a Primary KEK enables
    ///   normal saves and degraded-slot healing on slots sealed under that Primary KEK.
    ///
    /// # Errors
    /// Returns [`SlotSealError::IntegrityUndefined`] fail-closed if the internal serialization
    /// lock was poisoned by an earlier backing-store panic (still dropping and scrubbing
    /// `new_keys`).
    pub fn replace_keys(&self, new_keys: SlotKeyRing) -> Result<(), SlotSealError> {
        let mut st = self.lock_state()?;
        st.keys = Box::new(new_keys);
        st.last_active_slot.clear();
        Ok(())
    }

    fn read_raw_slot(
        &self,
        phys_path: &str,
    ) -> Result<Result<ScrubVecGuard, SlotProbe>, SlotSealError> {
        match self
            .slots
            .read_confined_slot(phys_path, LMSL_MAX_ENVELOPE_BYTES)
        {
            Ok(Some(bytes)) => Ok(Ok(ScrubVecGuard::new(bytes))),
            Ok(None) => Ok(Err(SlotProbe::Absent)),
            Err(StorageError::PathGuard(pg)) => Err(SlotSealError::PathGuard(pg)),
            Err(StorageError::LimitExceeded) => {
                Ok(Err(SlotProbe::Corrupt(SlotSealError::MalformedEnvelope)))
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
        keys: &dyn KeyProvider,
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
            Err(SlotSealError::KeyUnwrapFailed) => return SlotProbe::KeyUnwrapFailed,
            Err(err) => return SlotProbe::Corrupt(err),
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
            Err(e) => SlotProbe::Corrupt(SlotSealError::StateIo(e)),
        }
    }

    fn probe_single_slot(
        &self,
        phys_path: &str,
        expected_slot: SlotId,
        expected_space_binding: [u8; 32],
        keys: &dyn KeyProvider,
    ) -> Result<SlotProbe, SlotSealError> {
        let raw = match self.read_raw_slot(phys_path)? {
            Ok(raw) => raw,
            Err(probe) => return Ok(probe),
        };
        let probe = self.probe_single_slot_bytes(&raw, expected_slot, expected_space_binding, keys);
        drop(raw);
        Ok(probe)
    }

    fn probe_single_slot_dual_keys(
        &self,
        phys_path: &str,
        expected_slot: SlotId,
        expected_space_binding: [u8; 32],
        preferred_keys: &dyn KeyProvider,
        fallback_keys: &dyn KeyProvider,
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
        keys: &dyn KeyProvider,
    ) -> Result<(), SlotSealError> {
        let inner = ScrubVecGuard::new(encode_lmnkl_with_port(
            state,
            &self.crypto,
            self.signing_key.as_deref(),
        )?);
        let envelope = ScrubVecGuard::new(seal_slot_bytes(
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
                .write_confined_slot_create_new(target.phys_path, &envelope, true)
        } else {
            self.slots
                .write_confined_slot_atomic(target.phys_path, &envelope, true)
        };
        drop(envelope);
        write_res.map_err(SlotSealError::from)
    }

    fn load_with_health_locked(
        &self,
        st: &mut PipelineState,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<Option<(DormantSpaceState, SlotHealth)>, SlotSealError> {
        let (path_a, path_b) = derive_physical_slot_paths(rel_path)?;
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
        st.last_active_slot
            .insert(rel_path.to_string(), (active_slot, loaded.save_seq));
        Ok(Some((loaded.state, health)))
    }

    /// Strictly read-only 25-state load over `<stem>.a.lmnkl` and `<stem>.b.lmnkl` (`0` writes,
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
        if st.keys.primary_kek().is_none() {
            return Err(SlotSealError::PrimaryKekRequired);
        }
        let (path_a, path_b) = derive_physical_slot_paths(rel_path)?;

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
            SlotId::Export => return Err(SlotSealError::MalformedEnvelope),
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
        if st.keys.primary_kek().is_none() {
            return Err(SlotSealError::PrimaryKekRequired);
        }
        let (path_a, path_b) = derive_physical_slot_paths(rel_path)?;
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
            SlotId::Export => return Err(SlotSealError::MalformedEnvelope),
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
        let (path_a, path_b) = derive_physical_slot_paths(rel_path)?;
        let phys = match slot {
            SlotId::SlotA => path_a,
            SlotId::SlotB => path_b,
            SlotId::Export => return Err(SlotSealError::MalformedEnvelope),
        };
        if phys.len() + ".corrupt".len() > MAX_ARCHIVE_PATH_BYTES {
            return Err(SlotSealError::PathGuard(
                crate::path_policy::PathGuardError::LengthExceeded {
                    len: phys.len() + ".corrupt".len(),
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
        old_keys: &dyn KeyProvider,
        new_keys: &dyn KeyProvider,
    ) -> Result<SaveReceipt, SlotSealError> {
        if self.mode == PersistenceMode::Ephemeral {
            return Err(SlotSealError::EphemeralPersistDenied);
        }
        if new_keys.primary_kek().is_none() {
            return Err(SlotSealError::PrimaryKekRequired);
        }
        let mut st = self.lock_state()?;
        let (path_a, path_b) = derive_physical_slot_paths(rel_path)?;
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
            SlotId::Export => return Err(SlotSealError::MalformedEnvelope),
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
        _witness: HumanExportWitness,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<SealedExportLease, SlotSealError> {
        let mut st = self.lock_state()?;
        if st.keys.recovery_kek().is_none() {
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
    /// chimera A/B slot mixing).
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
        if st.keys.primary_kek().is_none() {
            return Err(SlotSealError::PrimaryKekRequired);
        }
        if st.keys.recovery_kek().is_none() {
            return Err(SlotSealError::RecoveryKekRequired);
        }
        let (path_a, path_b) = derive_physical_slot_paths(rel_path)?;

        // Fail-closed symmetric chimera check: probe BOTH `.a.lmnkl` and `.b.lmnkl` before
        // deciding so `(Valid, Acl)` and `(Acl, Valid)` obey identical `Acl > TransientIo >
        // AlreadyExists` precedence.
        let probe_import = |phys: &str| match self.slots.read_confined_slot(phys, 1) {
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
        phys_path: &str,
    ) -> Result<ReleaseDeleteRank, SlotSealError> {
        match self
            .slots
            .read_confined_slot(phys_path, LMSL_MAX_ENVELOPE_BYTES)
        {
            Ok(Some(bytes)) => {
                let raw = ScrubVecGuard::new(bytes);
                match LmslHeader::decode(&raw) {
                    Ok(h) if h.save_seq > 0 => Ok(ReleaseDeleteRank::ValidHeaderSeq(h.save_seq)),
                    _ => Ok(ReleaseDeleteRank::AbsentOrCorrupt),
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
        let (path_a, path_b) = derive_physical_slot_paths(rel_path)?;
        if self.mode == PersistenceMode::Ephemeral {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        // 1. Inspect both slots BEFORE mutating anything so a transient I/O error fails closed
        //    with zero partial deletion and zero risk of rollback resurrection.
        let rank_a = self.inspect_release_delete_rank(&path_a)?;
        let rank_b = self.inspect_release_delete_rank(&path_b)?;

        // 2. Sweep strictly matching orphan temp files first (never touching sibling prefixes).
        let stem_rel = &rel_path[..rel_path.len() - 6];
        let _ = self.slots.sweep_orphan_temps(&path_a)?;
        let _ = self.slots.sweep_orphan_temps(&path_b)?;
        let _ = self.slots.sweep_orphan_temps(rel_path)?;
        let _ = self.slots.sweep_orphan_temps(stem_rel)?;

        // 3. Remove quarantined `.corrupt` siblings before active slots.
        let corrupt_a = format!("{path_a}.corrupt");
        if corrupt_a.len() <= MAX_ARCHIVE_PATH_BYTES {
            self.slots.delete_slot(&corrupt_a)?;
        }
        let corrupt_b = format!("{path_b}.corrupt");
        if corrupt_b.len() <= MAX_ARCHIVE_PATH_BYTES {
            self.slots.delete_slot(&corrupt_b)?;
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
    C: StateSealCipher + SignatureVerifier,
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;
    use crate::blueprint::RootDomain;
    use crate::clock::{DecayUnitSec, WallClockSec};
    use crate::ports::{
        CounterNonceSource, CryptoError, HashAlgorithm, MemorySlotStore, SlotKek, SlotKeyRing,
        ct_is_zero_32,
    };
    use crate::seal::{
        KEYWRAP_FLAG_RECOVERY, KeyWrapEntry, LMSL_BUCKET_ALIGNMENT, LMSL_FORMAT_VERSION_V1,
        LMSL_HEADER_BYTES, LMSL_MAGIC, LMSL_TAG_BYTES, LmslHeader, SlotRecoveryAction,
    };
    use crate::state_io::StateIoError;
    use crate::state_store::{
        LMNKL_SCHEMA_VERSION, RUNTIME_TRACE_CAP, STATE_META_FLAG_EVER_CONFIDENTIAL,
        STATE_META_FLAG_LOCAL_ONLY, SpaceStateMeta, scrub_bytes,
    };
    use liminika_core::{BoundBank, TraceBank, compute_crc32_ieee};
    use liminika_kernel::{KernelState, PhysicalBoundSpec};
    use liminika_liminal::{BoundaryPulse, LogicalEpoch};

    #[derive(Clone, Copy)]
    struct TestAuthCipher;

    impl TestAuthCipher {
        fn crc_out<const N: usize>(acc: &mut Vec<u8>) -> [u8; N] {
            let mut out = [0u8; N];
            for i in 0..(N / 4) {
                acc.push(i as u8);
                out[i * 4..(i + 1) * 4].copy_from_slice(&compute_crc32_ieee(acc).to_le_bytes());
            }
            out
        }

        fn keyed_tag(key: &[u8; 32], nonce: &[u8; 24], aad: &[u8], ct: &[u8]) -> [u8; 16] {
            let mut acc = Vec::with_capacity(78 + aad.len() + ct.len());
            acc.extend_from_slice(b"TEST-AUTH-TAG\0");
            acc.extend_from_slice(key);
            acc.extend_from_slice(nonce);
            acc.extend_from_slice(&(aad.len() as u64).to_le_bytes());
            acc.extend_from_slice(aad);
            acc.extend_from_slice(&(ct.len() as u64).to_le_bytes());
            acc.extend_from_slice(ct);
            Self::crc_out(&mut acc)
        }

        fn apply_keystream(key: &[u8; 32], nonce: &[u8; 24], buf: &mut [u8]) {
            let mut seed = [0u8; 60];
            seed[0..32].copy_from_slice(key);
            seed[32..56].copy_from_slice(nonce);
            for (idx, chunk) in buf.chunks_mut(4).enumerate() {
                seed[56..60].copy_from_slice(&(idx as u32).to_le_bytes());
                let mask = compute_crc32_ieee(&seed).to_le_bytes();
                for (b, m) in chunk.iter_mut().zip(mask.iter()) {
                    *b ^= *m;
                }
            }
        }

        fn check_kn(key: &[u8; 32], nonce: &[u8; 24], buf: &mut [u8]) -> Result<(), CryptoError> {
            if ct_is_zero_32(key) {
                scrub_bytes(buf);
                return Err(CryptoError::InvalidKey);
            }
            if *nonce == [0u8; 24] {
                scrub_bytes(buf);
                return Err(CryptoError::InvalidNonce);
            }
            Ok(())
        }
    }

    impl StateSealCipher for TestAuthCipher {
        fn digest(&self, algo: HashAlgorithm, data: &[u8]) -> [u8; 32] {
            self.digest_chunks(algo, &[data])
        }
        fn digest_chunks(&self, algo: HashAlgorithm, chunks: &[&[u8]]) -> [u8; 32] {
            let mut acc = Vec::new();
            acc.extend_from_slice(&algo.section_kind().to_le_bytes());
            for c in chunks {
                acc.extend_from_slice(&(c.len() as u64).to_le_bytes());
                acc.extend_from_slice(c);
            }
            Self::crc_out(&mut acc)
        }
        fn seal_aead_in_place(
            &self,
            k: &[u8; 32],
            n: &[u8; 24],
            aad: &[u8],
            buf: &mut [u8],
        ) -> Result<[u8; 16], CryptoError> {
            Self::check_kn(k, n, buf)?;
            Self::apply_keystream(k, n, buf);
            Ok(Self::keyed_tag(k, n, aad, buf))
        }
        fn open_aead_in_place(
            &self,
            k: &[u8; 32],
            n: &[u8; 24],
            aad: &[u8],
            buf: &mut [u8],
            tag: &[u8; 16],
        ) -> Result<(), CryptoError> {
            Self::check_kn(k, n, buf)?;
            if Self::keyed_tag(k, n, aad, buf) != *tag {
                scrub_bytes(buf);
                return Err(CryptoError::AeadAuthFailed);
            }
            Self::apply_keystream(k, n, buf);
            Ok(())
        }
    }

    impl SignatureVerifier for TestAuthCipher {
        fn validate_public_key(
            &self,
            scheme: crate::framing::SigScheme,
            pk: &[u8],
        ) -> Result<(), CryptoError> {
            let arr: &[u8; 32] = pk.try_into().map_err(|_| CryptoError::InvalidKey)?;
            if pk.len() != scheme.public_key_len() || ct_is_zero_32(arr) {
                return Err(CryptoError::InvalidKey);
            }
            Ok(())
        }
        fn verify_strict(
            &self,
            _: crate::framing::SigScheme,
            _: &[u8],
            _: &[u8],
            _: &[u8],
        ) -> Result<(), CryptoError> {
            Err(CryptoError::SignatureVerificationFailed)
        }
    }

    #[derive(Default)]
    struct FaultStore {
        inner: MemorySlotStore,
        read_calls: AtomicUsize,
        writes: AtomicUsize,
        fail_on_write: AtomicUsize,
        slot_deletes: AtomicUsize,
        fail_on_delete: AtomicUsize,
        delete_log: Mutex<Vec<String>>,
        arm_panic: AtomicBool,
        acl_path: Option<&'static str>,
        acl_armed: AtomicBool,
        fail_slot_b_io: AtomicBool,
    }

    impl RawSlotStore for FaultStore {
        fn read_confined_slot(&self, rel: &str, max: u64) -> Result<Option<Vec<u8>>, StorageError> {
            self.read_calls.fetch_add(1, Ordering::SeqCst);
            if self.arm_panic.load(Ordering::SeqCst) {
                panic!("intentional mock store panic to poison pipeline mutex");
            }
            if self.acl_armed.load(Ordering::SeqCst) && self.acl_path == Some(rel) {
                return Err(StorageError::Acl(AclEnforceError::VerificationFailed));
            }
            if self.fail_slot_b_io.load(Ordering::SeqCst) && rel.ends_with(".b.lmnkl") {
                return Err(StorageError::TransientIo(std::io::ErrorKind::WouldBlock));
            }
            self.inner.read_confined_slot(rel, max)
        }

        fn write_confined_slot_atomic(
            &self,
            rel: &str,
            bytes: &[u8],
            owner_only: bool,
        ) -> Result<(), StorageError> {
            let n = self.writes.fetch_add(1, Ordering::SeqCst) + 1;
            let target = self.fail_on_write.load(Ordering::SeqCst);
            if target != 0 && n == target {
                return Err(StorageError::TransientIo(std::io::ErrorKind::Interrupted));
            }
            self.inner
                .write_confined_slot_atomic(rel, bytes, owner_only)
        }

        fn write_confined_slot_create_new(
            &self,
            rel: &str,
            bytes: &[u8],
            owner_only: bool,
        ) -> Result<(), StorageError> {
            self.inner
                .write_confined_slot_create_new(rel, bytes, owner_only)
        }

        fn quarantine_corrupt(&self, rel: &str) {
            self.inner.quarantine_corrupt(rel);
        }

        fn delete_slot(&self, rel: &str) -> Result<(), StorageError> {
            if !rel.ends_with(".corrupt") {
                let n = self.slot_deletes.fetch_add(1, Ordering::SeqCst) + 1;
                let fail_at = self.fail_on_delete.load(Ordering::SeqCst);
                if fail_at != 0 && n == fail_at {
                    return Err(StorageError::TransientIo(std::io::ErrorKind::Interrupted));
                }
                self.delete_log.lock().unwrap().push(rel.to_string());
            }
            self.inner.delete_slot(rel)
        }

        fn sweep_orphan_temps(&self, rel: &str) -> Result<usize, StorageError> {
            self.inner.sweep_orphan_temps(rel)
        }
    }

    fn make_state(topo_crc: u32, epoch: u32, local_only: bool) -> DormantSpaceState {
        let mut ks = KernelState::new(4_000, 0);
        ks.epoch_id = LogicalEpoch::new(epoch);
        let mut pulse = BoundaryPulse::zeroed();
        pulse.epoch_id = LogicalEpoch::new(epoch);
        let bounds = [
            PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
            PhysicalBoundSpec::new(22_000, 2_000, 2, 16, 40),
        ];
        DormantSpaceState {
            meta: SpaceStateMeta {
                schema_version: LMNKL_SCHEMA_VERSION,
                logical_epoch_id: LogicalEpoch::new(epoch),
                last_active_unix_sec: WallClockSec::new(1_700_000_000 + u64::from(epoch)),
                decay_unit_sec: DecayUnitSec::new(60),
                topology_crc32: topo_crc,
                phase_window_bits: 0,
                origin_flags: if local_only {
                    STATE_META_FLAG_LOCAL_ONLY | STATE_META_FLAG_EVER_CONFIDENTIAL
                } else {
                    0
                },
                last_seen_parent_epochs: [LogicalEpoch::ZERO; crate::blueprint::MAX_LAYER_PARENTS],
                bound_axis_count: crate::RUNTIME_BOUND_AXES as u8,
                last_pulse: pulse,
            },
            kernel_state: ks,
            trace_bank: TraceBank::<RUNTIME_TRACE_CAP>::empty(),
            bound_bank: BoundBank::new(bounds, [4_000, 4_000]).unwrap(),
        }
    }

    fn make_kek(byte: u8) -> SlotKek {
        let mut raw = [byte; 32];
        let kek = SlotKek::from_bytes_zeroizing(&mut raw).unwrap();
        assert_eq!(raw, [0u8; 32]);
        kek
    }

    fn make_ring(p: u8, r: Option<u8>) -> Box<dyn KeyProvider> {
        Box::new(mk_ring(p, r))
    }

    fn mk_ring(p: u8, r: Option<u8>) -> SlotKeyRing {
        SlotKeyRing::new(make_kek(p), r.map(make_kek)).unwrap()
    }

    fn hl(active_slot: SlotId, save_seq: u64) -> SlotHealth {
        SlotHealth::Healthy {
            active_slot,
            save_seq,
            used_recovery_only: false,
        }
    }

    fn deg(
        active_slot: SlotId,
        corrupt_slot: SlotId,
        save_seq: u64,
        used_recovery_only: bool,
    ) -> SlotHealth {
        SlotHealth::DegradedCorruptPeer {
            active_slot,
            corrupt_slot,
            save_seq,
            used_recovery_only,
        }
    }

    fn rc(slot: SlotId, save_seq: u64) -> SaveReceipt {
        SaveReceipt { slot, save_seq }
    }

    fn mk_pipe<S: RawSlotStore>(
        store: S,
        nonce: u64,
        keys: Box<dyn KeyProvider>,
    ) -> SealedSlotPipeline<S, TestAuthCipher, CounterNonceSource> {
        SealedSlotPipeline::new(
            store,
            TestAuthCipher,
            CounterNonceSource::new(nonce),
            keys,
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        )
    }

    fn mk_bind(bp: &str, name: &str) -> [u8; 32] {
        compute_space_binding_blake3(&TestAuthCipher, bp, name, RootDomain::State, true)
    }

    fn mk_exp(crc: u32, bind: [u8; 32]) -> StateLoadExpectation {
        StateLoadExpectation {
            topology_crc32: crc,
            space_binding_blake3: bind,
            is_local_only: true,
            parent_count: 0,
        }
    }

    fn rd(s: &impl RawSlotStore, rel: &str) -> Vec<u8> {
        s.read_confined_slot(rel, LMSL_MAX_ENVELOPE_BYTES)
            .unwrap()
            .unwrap()
    }

    fn wr(s: &impl RawSlotStore, rel: &str, bytes: &[u8]) {
        s.write_confined_slot_atomic(rel, bytes, true).unwrap();
    }

    type Pipe<S> = SealedSlotPipeline<S, TestAuthCipher, CounterNonceSource>;
    use SlotId as S;
    use SlotRecoveryAction as RA;
    use SlotSealError as E;
    const ACL_E: AclEnforceError = AclEnforceError::VerificationFailed;
    const IO_INT: std::io::ErrorKind = std::io::ErrorKind::Interrupted;
    const IO_WB: std::io::ErrorKind = std::io::ErrorKind::WouldBlock;

    fn sv<St: RawSlotStore>(
        p: &Pipe<St>,
        r: &str,
        b: [u8; 32],
        st: &DormantSpaceState,
    ) -> SaveReceipt {
        p.save(r, b, st).unwrap()
    }
    fn ld<St: RawSlotStore>(
        p: &Pipe<St>,
        r: &str,
        e: StateLoadExpectation,
    ) -> (DormantSpaceState, SlotHealth) {
        p.load_with_health(r, e).unwrap().unwrap()
    }
    fn lde<St: RawSlotStore>(p: &Pipe<St>, r: &str, e: StateLoadExpectation) -> E {
        p.load_with_health(r, e).unwrap_err()
    }
    fn uns_e(raw: &[u8], slot: S, bind: [u8; 32], min: u16, ring: &SlotKeyRing) -> E {
        unseal_slot_bytes(raw, slot, bind, min, ring, &TestAuthCipher)
            .err()
            .unwrap()
    }
    fn del(s: &impl RawSlotStore, rel: &str) {
        s.delete_slot(rel).unwrap();
    }

    #[test]
    fn exhaustive_25_state_slot_matrix_and_unauthenticated_save_seq_rollback_defense() {
        #[derive(Clone, Copy)]
        enum PK {
            Absent,
            Valid,
            Corrupt,
            KeyUnwrap,
            Acl,
            Io,
        }
        const ALL: [PK; 6] = [
            PK::Absent,
            PK::Valid,
            PK::Corrupt,
            PK::KeyUnwrap,
            PK::Acl,
            PK::Io,
        ];

        let (s1, s2) = (make_state(0x1111, 1, true), make_state(0x1111, 2, true));
        let mk_p = |k: PK, seq: u64, st: &DormantSpaceState| match k {
            PK::Absent => SlotProbe::Absent,
            PK::Valid => SlotProbe::Valid(Box::new(LoadedSlot {
                state: st.clone(),
                save_seq: seq,
                used_recovery_only: false,
            })),
            PK::Corrupt => SlotProbe::Corrupt(E::MalformedEnvelope),
            PK::KeyUnwrap => SlotProbe::KeyUnwrapFailed,
            PK::Acl => SlotProbe::Acl(ACL_E),
            PK::Io => SlotProbe::TransientIo(IO_INT),
        };

        let mut cells = 0usize;
        for a in ALL {
            for b in ALL {
                cells += 1;
                let res = resolve_slot_pair(mk_p(a, 10, &s1), mk_p(b, 11, &s2));
                match (a, b) {
                    (PK::Acl, _) | (_, PK::Acl) => assert_eq!(res.unwrap_err(), E::Acl(ACL_E)),
                    (PK::Io, _) | (_, PK::Io) => {
                        assert_eq!(res.unwrap_err(), E::TransientIo(IO_INT))
                    }
                    (PK::KeyUnwrap, _) | (_, PK::KeyUnwrap) => {
                        assert_eq!(res.unwrap_err(), E::KeyUnwrapFailed)
                    }
                    (PK::Absent, PK::Absent) => assert!(res.unwrap().is_none()),
                    (PK::Valid, PK::Absent) => {
                        assert_eq!(res.unwrap().unwrap().1, hl(S::SlotA, 10))
                    }
                    (PK::Absent, PK::Valid) | (PK::Valid, PK::Valid) => {
                        let (l, h) = res.unwrap().unwrap();
                        assert_eq!((l.save_seq, h), (11, hl(S::SlotB, 11)));
                    }
                    (PK::Valid, PK::Corrupt) => {
                        assert_eq!(res.unwrap().unwrap().1, deg(S::SlotA, S::SlotB, 10, false))
                    }
                    (PK::Corrupt, PK::Valid) => {
                        assert_eq!(res.unwrap().unwrap().1, deg(S::SlotB, S::SlotA, 11, false))
                    }
                    _ => assert_eq!(res.unwrap_err(), E::MalformedEnvelope),
                }
            }
        }
        assert_eq!(cells, 36);
        let dup = resolve_slot_pair(mk_p(PK::Valid, 10, &s1), mk_p(PK::Valid, 10, &s2));
        assert_eq!(dup.unwrap_err(), E::IntegrityUndefined);

        let pipe = mk_pipe(MemorySlotStore::new(), 1, make_ring(0x11, Some(0x22)));
        let bind = mk_bind("bp.lmnk", "confined_space");
        let exp = mk_exp(0x1111, bind);
        assert_eq!(sv(&pipe, "spaces/s.lmnkl", bind, &s1), rc(S::SlotA, 1));
        assert_eq!(sv(&pipe, "spaces/s.lmnkl", bind, &s2), rc(S::SlotB, 2));

        let mut b_bytes = rd(pipe.raw_store(), "spaces/s.b.lmnkl");
        b_bytes[16..24].copy_from_slice(&1u64.to_le_bytes());
        wr(pipe.raw_store(), "spaces/s.b.lmnkl", &b_bytes);
        assert_eq!(lde(&pipe, "spaces/s.lmnkl", exp), E::KeyUnwrapFailed);
    }

    #[test]
    fn slot_seal_lifecycle_heal_swap_topology_change_export_import_rotation_and_release() {
        let pipe = mk_pipe(MemorySlotStore::new(), 100, make_ring(0x31, Some(0x42)));
        let bind = mk_bind("dialogue.lmnk", "local_mem");
        let exp = mk_exp(0xCAFE_BABE, bind);
        let (st1, st2) = (
            make_state(0xCAFE_BABE, 1, true),
            make_state(0xCAFE_BABE, 2, true),
        );
        let (rel, fa, fb) = ("local/mem.lmnkl", "local/mem.a.lmnkl", "local/mem.b.lmnkl");
        sv(&pipe, rel, bind, &st1);
        sv(&pipe, rel, bind, &st2);

        // 1. Corrupt SlotA -> strictly read-only DegradedCorruptPeer.
        let orig_a = rd(pipe.raw_store(), fa);
        assert_eq!(orig_a.len(), LMSL_HEADER_BYTES + 4096 + 16);
        let mut corrupt_a = orig_a.clone();
        corrupt_a[0] ^= 0xFF;
        wr(pipe.raw_store(), fa, &corrupt_a);

        let (loaded, health) = ld(&pipe, rel, exp);
        assert_eq!(loaded, st2);
        assert_eq!(health, deg(S::SlotB, S::SlotA, 2, false));
        assert_eq!(pipe.raw_store().quarantined_count(), 0);
        assert_eq!(rd(pipe.raw_store(), fa), corrupt_a);

        // 2. Explicit N+1 heal re-seals ONLY SlotA with save_seq=3.
        assert_eq!(pipe.heal_degraded_slot(rel, exp).unwrap(), rc(S::SlotA, 3));
        assert_eq!(ld(&pipe, rel, exp).1, hl(S::SlotA, 3));
        assert_eq!(
            pipe.heal_degraded_slot(rel, exp).unwrap_err(),
            SlotSealError::NoDegradedSlot
        );

        // 3. Pathless topology_crc32 change: outer LMSL succeeds, inner LMNK catches TopologyCrcMismatch.
        let a_bytes = rd(pipe.raw_store(), fa);
        let ring = mk_ring(0x31, Some(0x42));
        let unsealed = unseal_slot_bytes(&a_bytes, S::SlotA, bind, 1, &ring, &TestAuthCipher);
        assert!(!unsealed.unwrap().inner_lmnk.is_empty());
        let mismatch = lde(&pipe, rel, mk_exp(0xDEAD_0001, bind));
        assert!(matches!(
            mismatch,
            E::StateIo(StateIoError::TopologyCrcMismatch { .. })
        ));

        // 4. Swapping .a/.b filenames fails closed.
        let b_bytes = rd(pipe.raw_store(), fb);
        wr(pipe.raw_store(), fa, &b_bytes);
        wr(pipe.raw_store(), fb, &a_bytes);
        assert_eq!(lde(&pipe, rel, exp), E::IntegrityUndefined);
        wr(pipe.raw_store(), fa, &a_bytes);
        wr(pipe.raw_store(), fb, &b_bytes);

        // 5. Export -> SealedExportLease & Import chimera rejection.
        let hw = HumanExportWitness::for_human_export();
        let lease = pipe.export_sealed_capsule(hw, rel, exp).unwrap();
        let eh = LmslHeader::decode(lease.as_bytes()).unwrap();
        assert_eq!(
            (eh.slot_id, eh.keywrap_flags),
            (S::Export, KEYWRAP_FLAG_RECOVERY)
        );
        assert_eq!(eh.key_wrap[0], KeyWrapEntry::EMPTY);
        assert_eq!((lease.save_seq(), lease.space_binding_blake3()), (3, bind));
        let lb = lease.as_bytes();
        let e_dup = pipe.import_sealed_export(rel, lb, exp).unwrap_err();
        assert_eq!(e_dup, E::AlreadyExists);
        wr(pipe.raw_store(), "local/chimera.b.lmnkl", &b_bytes);
        let ch = pipe.import_sealed_export("local/chimera.lmnkl", lb, exp);
        assert_eq!(ch.unwrap_err(), E::AlreadyExists);
        let imp = pipe.import_sealed_export("local/imported.lmnkl", lb, exp);
        assert_eq!(imp.unwrap(), rc(S::SlotA, 3));
        assert_eq!(ld(&pipe, "local/imported.lmnkl", exp).0, st2);

        // 6. Quarantine + 4-file Persistent Release leaves zero residue.
        pipe.quarantine_corrupt_slot(rel, S::SlotB).unwrap();
        assert_eq!(pipe.raw_store().quarantined_count(), 1);
        pipe.persistent_release_space(rel).unwrap();
        assert!(pipe.load_with_health(rel, exp).unwrap().is_none());
        assert_eq!(pipe.raw_store().quarantined_count(), 0);
    }

    #[test]
    fn crash_resumable_two_slot_kek_rotation_and_recovery_only_heal_denial() {
        let (old_r, new_r) = (mk_ring(0x51, Some(0x62)), mk_ring(0x73, Some(0x84)));
        let pipe = mk_pipe(FaultStore::default(), 500, make_ring(0x51, Some(0x62)));
        let bind = mk_bind("rot.lmnk", "s");
        let exp = mk_exp(0x4242, bind);
        let st = make_state(0x4242, 7, true);
        let (rel, fa, fb) = ("rot/s.lmnkl", "rot/s.a.lmnkl", "rot/s.b.lmnkl");
        sv(&pipe, rel, bind, &st);

        pipe.raw_store().fail_on_write.store(3, Ordering::SeqCst);
        let e1 = pipe.rotate_kek(rel, exp, &old_r, &new_r).unwrap_err();
        assert_eq!(e1, E::TransientIo(IO_INT));
        pipe.raw_store().fail_on_write.store(0, Ordering::SeqCst);
        let r2 = pipe.rotate_kek(rel, exp, &old_r, &new_r).unwrap();
        assert_eq!(r2, rc(S::SlotB, 4));

        let (a_bytes, b_bytes) = (rd(pipe.raw_store(), fa), rd(pipe.raw_store(), fb));
        let fresh = MemorySlotStore::new();
        wr(&fresh, fa, &a_bytes);
        wr(&fresh, fb, &b_bytes);
        let new_pipe = mk_pipe(fresh, 900, make_ring(0x73, Some(0x84)));
        assert_eq!(ld(&new_pipe, rel, exp), (st.clone(), hl(S::SlotB, 4)));

        let rec_store = MemorySlotStore::new();
        wr(&rec_store, fa, b"corrupt");
        wr(&rec_store, fb, &b_bytes);
        let rec_k = Box::new(SlotKeyRing::recovery_only(make_kek(0x84)));
        let rec_pipe = mk_pipe(rec_store, 1000, rec_k);
        assert_eq!(ld(&rec_pipe, rel, exp).1, deg(S::SlotB, S::SlotA, 4, true));
        let e_sv = rec_pipe.save(rel, bind, &st).unwrap_err();
        let e_hl = rec_pipe.heal_degraded_slot(rel, exp).unwrap_err();
        assert_eq!((e_sv, e_hl), (E::PrimaryKekRequired, E::PrimaryKekRequired));
    }

    #[test]
    fn slot_seal_error_matrix_fires_every_monitored_variant_and_enforces_high_water_and_scheme() {
        let bind = mk_bind("m.lmnk", "s");
        let exp = mk_exp(0x5555, bind);
        let st = make_state(0x5555, 1, true);

        let eph = SealedSlotPipeline::new(
            MemorySlotStore::new(),
            TestAuthCipher,
            CounterNonceSource::new(1),
            make_ring(0x11, None),
            PersistenceMode::Ephemeral,
            IntegrityPolicy::RequireContentHash,
        );
        let e_eph = eph.save("s.lmnkl", bind, &st).unwrap_err();
        assert_eq!(e_eph, E::EphemeralPersistDenied);
        let hw = HumanExportWitness::for_human_export();
        let e_rk = eph.export_sealed_capsule(hw, "s.lmnkl", exp).err().unwrap();
        assert_eq!(e_rk, SlotSealError::RecoveryKekRequired);

        let pipe = mk_pipe(MemorySlotStore::new(), 10, make_ring(0x11, Some(0x22)));
        assert!(matches!(
            pipe.save("bad.a.lmnkl", bind, &st),
            Err(E::PathGuard(_))
        ));
        let hw2 = HumanExportWitness::for_human_export();
        let e_nf = pipe.export_sealed_capsule(hw2, "missing.lmnkl", exp).err();
        assert_eq!(e_nf.unwrap(), SlotSealError::NotFound);

        assert_eq!(sv(&pipe, "x.lmnkl", bind, &st).save_seq, 1);
        let a_raw = rd(pipe.raw_store(), "x.a.lmnkl");

        let mut bad_ver = a_raw.clone();
        bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
        let ev = LmslHeader::decode(&bad_ver).unwrap_err();
        assert_eq!(ev, SlotSealError::UnsupportedFormatVersion(2));
        let mut bad_scheme = a_raw.clone();
        bad_scheme[6..8].copy_from_slice(&9u16.to_le_bytes());
        let es = LmslHeader::decode(&bad_scheme).unwrap_err();
        assert_eq!(es, SlotSealError::UnsupportedSealScheme(9));

        let ring = mk_ring(0x11, Some(0x22));
        for ext_scheme in [2u16, 0x8001u16] {
            let mut pq = vec![0u8; 2048 + LMSL_BUCKET_ALIGNMENT + LMSL_TAG_BYTES];
            pq[0..4].copy_from_slice(&LMSL_MAGIC);
            pq[4..6].copy_from_slice(&LMSL_FORMAT_VERSION_V1.to_le_bytes());
            pq[6..8].copy_from_slice(&ext_scheme.to_le_bytes());
            pq[10..12].copy_from_slice(&2048u16.to_le_bytes());
            pq[12..16].copy_from_slice(&(LMSL_BUCKET_ALIGNMENT as u32).to_le_bytes());
            let e_ext = uns_e(&pq, S::SlotA, bind, 1, &ring);
            assert_eq!(e_ext, SlotSealError::UnsupportedSealScheme(ext_scheme));
        }
        let mut tamper_hb = a_raw.clone();
        tamper_hb[10] ^= 0x08;
        assert_eq!(
            uns_e(&tamper_hb, S::SlotA, bind, 1, &ring),
            E::MalformedEnvelope
        );
        let e_dg = uns_e(&a_raw, S::SlotA, bind, 2, &ring);
        assert_eq!(
            e_dg,
            SlotSealError::SealSchemeDowngrade {
                min_required: 2,
                found: 1
            }
        );
        let e_si = uns_e(&a_raw, S::SlotB, bind, 1, &ring);
        assert_eq!(
            e_si,
            SlotSealError::SlotIdMismatch {
                expected: 1,
                found: 0
            }
        );
        let mut wrong_bind = bind;
        wrong_bind[0] ^= 1;
        let e_sb = uns_e(&a_raw, S::SlotA, wrong_bind, 1, &ring);
        assert_eq!(e_sb, E::SpaceBindingMismatch);

        sv(&pipe, "x.lmnkl", bind, &st);
        del(pipe.raw_store(), "x.b.lmnkl");
        let e_rb = lde(&pipe, "x.lmnkl", exp);
        assert_eq!(
            e_rb,
            E::RollbackDetected {
                high_water: 2,
                observed: 1
            }
        );

        let inner = encode_lmnkl_with_port(&st, &TestAuthCipher, None).unwrap();
        let ns = CounterNonceSource::new(77);
        let max_env = seal_slot_bytes(
            &inner,
            S::SlotA,
            u64::MAX,
            bind,
            &ring,
            &TestAuthCipher,
            &ns,
        )
        .unwrap();
        let ovf_store = MemorySlotStore::new();
        wr(&ovf_store, "ovf.a.lmnkl", &max_env);
        let ovf_pipe = mk_pipe(ovf_store, 88, make_ring(0x11, Some(0x22)));
        let e_ovf = ovf_pipe.save("ovf.lmnkl", bind, &st).unwrap_err();
        assert_eq!(e_ovf, SlotSealError::SaveSeqOverflow);

        let ce: E = CryptoError::RngFailed.into();
        assert!(ce == SlotSealError::Crypto(CryptoError::RngFailed) && !ce.to_string().is_empty());
        assert!(!format!("{pipe:?}").is_empty());
    }

    #[test]
    fn persistent_release_deletes_older_slot_first_defeating_crash_resurrection_and_preserves_siblings()
     {
        let pipe = mk_pipe(FaultStore::default(), 900, make_ring(0x61, Some(0x62)));
        let bind = mk_bind("crash.lmnk", "alpha");
        let exp = mk_exp(0x3333, bind);
        let rel = "spaces/alpha.lmnkl";
        for ep in 1..=5u32 {
            sv(&pipe, rel, bind, &make_state(0x3333, ep, true));
        }
        let keep1 = "spaces/.alpha_2.a.lmnkl.tmp.0.11111111";
        let keep2 = "spaces/.alpha_backup.a.lmnkl.tmp.0.22222222";
        wr(
            pipe.raw_store(),
            "spaces/.alpha.a.lmnkl.tmp.0.deadbeef",
            b"orphan-a",
        );
        wr(
            pipe.raw_store(),
            "spaces/.alpha.b.lmnkl.tmp.1.cafebabe",
            b"orphan-b",
        );
        wr(pipe.raw_store(), keep1, b"sibling-keep-1");
        wr(pipe.raw_store(), keep2, b"sibling-keep-2");

        pipe.raw_store().fail_on_delete.store(2, Ordering::SeqCst);
        let e_del = pipe.persistent_release_space(rel).unwrap_err();
        assert_eq!(e_del, E::TransientIo(IO_INT));
        let log = pipe.raw_store().delete_log.lock().unwrap();
        assert_eq!(log.as_slice(), &["spaces/alpha.b.lmnkl".to_string()]);
        drop(log);
        let (reloaded, health) = ld(&pipe, rel, exp);
        assert_eq!(reloaded.meta.logical_epoch_id, LogicalEpoch::new(5));
        assert_eq!(health, hl(S::SlotA, 5));

        pipe.raw_store().fail_on_delete.store(0, Ordering::SeqCst);
        pipe.persistent_release_space(rel).unwrap();
        assert!(pipe.load_with_health(rel, exp).unwrap().is_none());
        let k1 = pipe.raw_store().read_confined_slot(keep1, 64).unwrap();
        let k2 = pipe.raw_store().read_confined_slot(keep2, 64).unwrap();
        assert_eq!(
            (k1, k2),
            (
                Some(b"sibling-keep-1".to_vec()),
                Some(b"sibling-keep-2".to_vec())
            )
        );
    }

    #[test]
    fn rotate_kek_reads_each_slot_strictly_once_under_dual_key_probe() {
        let (old_r, new_r) = (mk_ring(0x11, Some(0x12)), mk_ring(0x21, Some(0x22)));
        let wrong_r = mk_ring(0x31, Some(0x32));
        let pipe = mk_pipe(FaultStore::default(), 777, make_ring(0x11, Some(0x12)));
        let bind = mk_bind("dual_read.lmnk", "alpha");
        let exp = mk_exp(0x4444, bind);
        let rel = "spaces/dual.lmnkl";
        sv(&pipe, rel, bind, &make_state(0x4444, 1, true));
        sv(&pipe, rel, bind, &make_state(0x4444, 2, true));

        pipe.raw_store().read_calls.store(0, Ordering::SeqCst);
        let rot = pipe.rotate_kek(rel, exp, &old_r, &new_r).unwrap();
        assert_eq!(rot.save_seq, 4);
        assert_eq!(pipe.raw_store().read_calls.load(Ordering::SeqCst), 2);

        let s_next = make_state(0x4444, 3, true);
        assert_eq!(
            pipe.save(rel, bind, &s_next).unwrap_err(),
            SlotSealError::KeyUnwrapFailed
        );

        pipe.replace_keys(mk_ring(0x21, Some(0x22))).unwrap();
        assert!(matches!(
            ld(&pipe, rel, exp).1,
            SlotHealth::Healthy { save_seq: 4, .. }
        ));
        assert_eq!(sv(&pipe, rel, bind, &s_next).save_seq, 5);

        wr(pipe.raw_store(), "spaces/corrupt.a.lmnkl", b"not-lmsl");
        let cases = [
            ("spaces/dual.a.lmnkl", &old_r, &wrong_r, 0u8),
            ("spaces/missing.a.lmnkl", &new_r, &old_r, 1),
            ("spaces/corrupt.a.lmnkl", &new_r, &old_r, 2),
        ];
        for (path, k1, k2, kind) in cases {
            pipe.raw_store().read_calls.store(0, Ordering::SeqCst);
            let p = pipe
                .probe_single_slot_dual_keys(path, S::SlotA, bind, k1, k2)
                .unwrap();
            assert_eq!(pipe.raw_store().read_calls.load(Ordering::SeqCst), 1);
            assert!(match kind {
                0 => matches!(p, SlotProbe::KeyUnwrapFailed),
                1 => matches!(p, SlotProbe::Absent),
                _ => matches!(p, SlotProbe::Corrupt(_)),
            });
        }
    }

    #[test]
    fn poisoned_pipeline_fails_closed_without_panicking_via_mock_store() {
        let st = FaultStore {
            arm_panic: AtomicBool::new(true),
            ..Default::default()
        };
        let pipe = Arc::new(mk_pipe(st, 0x7500, make_ring(0x75, None)));
        let (rel, exp) = ("spaces/poison.lmnkl", mk_exp(0x1234, [0x75; 32]));
        let p2 = Arc::clone(&pipe);
        let res = std::thread::spawn(move || {
            let _ = p2.load_with_health(rel, exp);
        })
        .join();
        assert!(res.is_err());

        pipe.raw_store().arm_panic.store(false, Ordering::SeqCst);
        assert!(format!("{pipe:?}").contains("<poisoned>"));
        assert_eq!(lde(&pipe, rel, exp), E::IntegrityUndefined);
        let e_sv = pipe.save(rel, [0x75; 32], &make_state(0x1234, 1, true));
        let e_rk = pipe.replace_keys(mk_ring(0x76, None));
        assert_eq!(
            (e_sv, e_rk),
            (Err(E::IntegrityUndefined), Err(E::IntegrityUndefined))
        );
    }

    #[test]
    fn acl_tamper_fails_closed_without_peer_fallback_and_classifies_tamper() {
        let bind = mk_bind("bp_acl", "s0");
        let exp = mk_exp(0x8888, bind);
        let rel = "spaces/acl_tamper.lmnkl";
        let store = FaultStore {
            acl_path: Some("spaces/acl_tamper.a.lmnkl"),
            ..Default::default()
        };
        let pipe = mk_pipe(store, 0x8800, make_ring(0x88, None));
        let sa = sv(&pipe, rel, bind, &make_state(0x8888, 1, true)).slot;
        let sb = sv(&pipe, rel, bind, &make_state(0x8888, 2, true)).slot;
        assert_eq!((sa, sb), (S::SlotA, S::SlotB));
        pipe.raw_store().acl_armed.store(true, Ordering::SeqCst);

        let err = lde(&pipe, rel, exp);
        assert_eq!(err, E::Acl(ACL_E));
        assert_eq!(err.recovery_action(), RA::TamperOrCorrupt);
        assert_eq!(err.recovery_action().as_str(), "tamper_or_corrupt");

        let ex = || ImportSlotCheck::Exists;
        let acl = || ImportSlotCheck::Acl(ACL_E);
        assert_eq!(resolve_import_slot_pair(ex(), acl()), Err(E::Acl(ACL_E)));
        assert_eq!(resolve_import_slot_pair(acl(), ex()), Err(E::Acl(ACL_E)));
        let wb = ImportSlotCheck::TransientIo(IO_WB);
        assert_eq!(
            resolve_import_slot_pair(ex(), wb),
            Err(E::TransientIo(IO_WB))
        );

        pipe.persistent_release_space(rel).unwrap();
        pipe.raw_store().acl_armed.store(false, Ordering::SeqCst);
        assert!(pipe.load_with_health(rel, exp).unwrap().is_none());
    }

    #[test]
    fn persistent_release_fails_closed_on_transient_io_without_deleting_newer_slot() {
        let bind = mk_bind("bp_rel", "s0");
        let exp = mk_exp(0x9999, bind);
        let rel = "spaces/rel_io.lmnkl";
        let pipe = mk_pipe(FaultStore::default(), 0x9900, make_ring(0x99, None));
        sv(&pipe, rel, bind, &make_state(0x9999, 1, true));
        sv(&pipe, rel, bind, &make_state(0x9999, 2, true));

        pipe.raw_store()
            .fail_slot_b_io
            .store(true, Ordering::SeqCst);
        let err = pipe.persistent_release_space(rel).unwrap_err();
        assert_eq!(err, E::TransientIo(IO_WB));
        pipe.raw_store()
            .fail_slot_b_io
            .store(false, Ordering::SeqCst);
        assert_eq!(ld(&pipe, rel, exp).1, hl(S::SlotB, 2));
    }
}
