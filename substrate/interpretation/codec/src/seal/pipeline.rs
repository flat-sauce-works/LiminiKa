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
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::blueprint::RootDomain;
    use crate::clock::{DecayUnitSec, WallClockSec};
    use crate::ports::{
        CounterNonceSource, CryptoError, HashAlgorithm, MemorySlotStore, SlotKek, SlotKeyRing,
        ct_is_zero_32,
    };
    use crate::seal::{LMSL_HEADER_BYTES, LmslHeader};
    use crate::state_io::StateIoError;
    use crate::state_store::{
        LMNKL_SCHEMA_VERSION, RUNTIME_TRACE_CAP, STATE_META_FLAG_EVER_CONFIDENTIAL,
        STATE_META_FLAG_LOCAL_ONLY, SpaceStateMeta, scrub_bytes,
    };
    use liminika_core::{BoundBank, TraceBank, compute_crc32_ieee};
    use liminika_kernel::{KernelState, PhysicalBoundSpec};
    use liminika_liminal::{BoundaryPulse, LogicalEpoch};

    /// Pure `#[cfg(test)]`-only deterministic authenticated cipher for `0`-dep `R1` state-machine
    /// verification (never compiled into production builds; real XChaCha20-Poly1305 is verified
    /// in `liminika-platform-crypto` and `liminika-cli` E2E suites).
    #[derive(Clone, Copy)]
    struct TestAuthCipher;

    impl TestAuthCipher {
        fn keyed_tag(key: &[u8; 32], nonce: &[u8; 24], aad: &[u8], ct: &[u8]) -> [u8; 16] {
            let mut acc = Vec::with_capacity(64 + aad.len() + ct.len());
            acc.extend_from_slice(b"TEST-AUTH-TAG\0");
            acc.extend_from_slice(key);
            acc.extend_from_slice(nonce);
            acc.extend_from_slice(&(aad.len() as u64).to_le_bytes());
            acc.extend_from_slice(aad);
            acc.extend_from_slice(&(ct.len() as u64).to_le_bytes());
            acc.extend_from_slice(ct);
            let mut tag = [0u8; 16];
            for i in 0..4usize {
                acc.push(i as u8);
                let c = compute_crc32_ieee(&acc);
                tag[i * 4..(i + 1) * 4].copy_from_slice(&c.to_le_bytes());
            }
            tag
        }

        fn apply_keystream(key: &[u8; 32], nonce: &[u8; 24], buf: &mut [u8]) {
            let mut seed = [0u8; 60];
            seed[0..32].copy_from_slice(key);
            seed[32..56].copy_from_slice(nonce);
            for (blk_idx, chunk) in buf.chunks_mut(4).enumerate() {
                seed[56..60].copy_from_slice(&(blk_idx as u32).to_le_bytes());
                let mask = compute_crc32_ieee(&seed).to_le_bytes();
                for (b, m) in chunk.iter_mut().zip(mask.iter()) {
                    *b ^= *m;
                }
            }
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
            let mut out = [0u8; 32];
            for i in 0..8usize {
                acc.push(i as u8);
                let crc = compute_crc32_ieee(&acc);
                out[i * 4..(i + 1) * 4].copy_from_slice(&crc.to_le_bytes());
            }
            out
        }

        fn seal_aead_in_place(
            &self,
            key: &[u8; 32],
            nonce: &[u8; 24],
            aad: &[u8],
            buffer: &mut [u8],
        ) -> Result<[u8; 16], CryptoError> {
            if ct_is_zero_32(key) {
                scrub_bytes(buffer);
                return Err(CryptoError::InvalidKey);
            }
            if *nonce == [0u8; 24] {
                scrub_bytes(buffer);
                return Err(CryptoError::InvalidNonce);
            }
            Self::apply_keystream(key, nonce, buffer);
            Ok(Self::keyed_tag(key, nonce, aad, buffer))
        }

        fn open_aead_in_place(
            &self,
            key: &[u8; 32],
            nonce: &[u8; 24],
            aad: &[u8],
            buffer: &mut [u8],
            tag: &[u8; 16],
        ) -> Result<(), CryptoError> {
            if ct_is_zero_32(key) {
                scrub_bytes(buffer);
                return Err(CryptoError::InvalidKey);
            }
            if *nonce == [0u8; 24] {
                scrub_bytes(buffer);
                return Err(CryptoError::InvalidNonce);
            }
            let expected = Self::keyed_tag(key, nonce, aad, buffer);
            if expected != *tag {
                scrub_bytes(buffer);
                return Err(CryptoError::AeadAuthFailed);
            }
            Self::apply_keystream(key, nonce, buffer);
            Ok(())
        }
    }

    impl SignatureVerifier for TestAuthCipher {
        fn validate_public_key(
            &self,
            scheme: crate::framing::SigScheme,
            pubkey: &[u8],
        ) -> Result<(), CryptoError> {
            let arr: &[u8; 32] = pubkey.try_into().map_err(|_| CryptoError::InvalidKey)?;
            if pubkey.len() != scheme.public_key_len() || ct_is_zero_32(arr) {
                return Err(CryptoError::InvalidKey);
            }
            Ok(())
        }

        fn verify_strict(
            &self,
            _scheme: crate::framing::SigScheme,
            _pubkey: &[u8],
            _message: &[u8],
            _signature: &[u8],
        ) -> Result<(), CryptoError> {
            Err(CryptoError::SignatureVerificationFailed)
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
        let pk = make_kek(p);
        let rk = r.map(make_kek);
        Box::new(SlotKeyRing::new(pk, rk).unwrap())
    }

    #[test]
    fn exhaustive_25_state_slot_matrix_and_unauthenticated_save_seq_rollback_defense() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum ProbeKind {
            Absent,
            Valid,
            Corrupt,
            KeyUnwrapFailed,
            Acl,
            TransientIo,
        }
        const ALL_PROBES: [ProbeKind; 6] = [
            ProbeKind::Absent,
            ProbeKind::Valid,
            ProbeKind::Corrupt,
            ProbeKind::KeyUnwrapFailed,
            ProbeKind::Acl,
            ProbeKind::TransientIo,
        ];

        let s1 = make_state(0x1111, 1, true);
        let s2 = make_state(0x1111, 2, true);
        let mk_probe = |kind: ProbeKind, seq: u64, state: &DormantSpaceState| -> SlotProbe {
            match kind {
                ProbeKind::Absent => SlotProbe::Absent,
                ProbeKind::Valid => SlotProbe::Valid(Box::new(LoadedSlot {
                    state: state.clone(),
                    save_seq: seq,
                    used_recovery_only: false,
                })),
                ProbeKind::Corrupt => SlotProbe::Corrupt(SlotSealError::MalformedEnvelope),
                ProbeKind::KeyUnwrapFailed => SlotProbe::KeyUnwrapFailed,
                ProbeKind::Acl => SlotProbe::Acl(AclEnforceError::VerificationFailed),
                ProbeKind::TransientIo => SlotProbe::TransientIo(std::io::ErrorKind::Interrupted),
            }
        };

        // Exhaustively cover ALL 6 x 6 = 36 state pairs deterministically (including all 11 Acl cells).
        let mut cell_count = 0usize;
        for a in ALL_PROBES {
            for b in ALL_PROBES {
                cell_count += 1;
                let res = resolve_slot_pair(mk_probe(a, 10, &s1), mk_probe(b, 11, &s2));
                match (a, b) {
                    // 11 Acl cells (including Acl x TransientIo) -> strictly Err(Acl)
                    (ProbeKind::Acl, _) | (_, ProbeKind::Acl) => {
                        assert_eq!(
                            res.unwrap_err(),
                            SlotSealError::Acl(AclEnforceError::VerificationFailed)
                        );
                    }
                    // 9 remaining TransientIo cells -> strictly Err(TransientIo)
                    (ProbeKind::TransientIo, _) | (_, ProbeKind::TransientIo) => {
                        assert_eq!(
                            res.unwrap_err(),
                            SlotSealError::TransientIo(std::io::ErrorKind::Interrupted)
                        );
                    }
                    // 7 remaining KeyUnwrapFailed cells (including Valid + KeyUnwrapFailed) -> Err(KeyUnwrapFailed)
                    (ProbeKind::KeyUnwrapFailed, _) | (_, ProbeKind::KeyUnwrapFailed) => {
                        assert_eq!(res.unwrap_err(), SlotSealError::KeyUnwrapFailed);
                    }
                    (ProbeKind::Absent, ProbeKind::Absent) => assert!(res.unwrap().is_none()),
                    (ProbeKind::Valid, ProbeKind::Absent) => {
                        let (_, h) = res.unwrap().unwrap();
                        assert_eq!(
                            h,
                            SlotHealth::Healthy {
                                active_slot: SlotId::SlotA,
                                save_seq: 10,
                                used_recovery_only: false,
                            }
                        );
                    }
                    (ProbeKind::Absent, ProbeKind::Valid) => {
                        let (_, h) = res.unwrap().unwrap();
                        assert_eq!(
                            h,
                            SlotHealth::Healthy {
                                active_slot: SlotId::SlotB,
                                save_seq: 11,
                                used_recovery_only: false,
                            }
                        );
                    }
                    (ProbeKind::Valid, ProbeKind::Valid) => {
                        let (loaded, h) = res.unwrap().unwrap();
                        assert_eq!(loaded.save_seq, 11);
                        assert_eq!(
                            h,
                            SlotHealth::Healthy {
                                active_slot: SlotId::SlotB,
                                save_seq: 11,
                                used_recovery_only: false,
                            }
                        );
                    }
                    (ProbeKind::Valid, ProbeKind::Corrupt) => {
                        let (_, h) = res.unwrap().unwrap();
                        assert_eq!(
                            h,
                            SlotHealth::DegradedCorruptPeer {
                                active_slot: SlotId::SlotA,
                                corrupt_slot: SlotId::SlotB,
                                save_seq: 10,
                                used_recovery_only: false,
                            }
                        );
                    }
                    (ProbeKind::Corrupt, ProbeKind::Valid) => {
                        let (_, h) = res.unwrap().unwrap();
                        assert_eq!(
                            h,
                            SlotHealth::DegradedCorruptPeer {
                                active_slot: SlotId::SlotB,
                                corrupt_slot: SlotId::SlotA,
                                save_seq: 11,
                                used_recovery_only: false,
                            }
                        );
                    }
                    (ProbeKind::Corrupt, ProbeKind::Absent)
                    | (ProbeKind::Absent, ProbeKind::Corrupt)
                    | (ProbeKind::Corrupt, ProbeKind::Corrupt) => {
                        assert_eq!(res.unwrap_err(), SlotSealError::MalformedEnvelope);
                    }
                }
            }
        }
        assert_eq!(cell_count, 36);

        // Equal save_seq (Valid(N), Valid(N)) fails closed as IntegrityUndefined.
        assert_eq!(
            resolve_slot_pair(
                mk_probe(ProbeKind::Valid, 10, &s1),
                mk_probe(ProbeKind::Valid, 10, &s2)
            )
            .unwrap_err(),
            SlotSealError::IntegrityUndefined
        );

        // Adversarial end-to-end unauthenticated save_seq rollback attack:
        // SlotA has save_seq=1, SlotB has save_seq=2; attacker tampers SlotB plaintext save_seq
        // down to 1 -> KeyWrap AAD fails -> KeyUnwrapFailed -> MUST NOT fall back to SlotA!
        let store = MemorySlotStore::new();
        let pipe = SealedSlotPipeline::new(
            store,
            TestAuthCipher,
            CounterNonceSource::new(1),
            make_ring(0x11, Some(0x22)),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let bind = compute_space_binding_blake3(
            &TestAuthCipher,
            "bp.lmnk",
            "confined_space",
            RootDomain::State,
            true,
        );
        let expect = StateLoadExpectation {
            topology_crc32: 0x1111,
            space_binding_blake3: bind,
            is_local_only: true,
            parent_count: 0,
        };
        let r1 = pipe.save("spaces/s.lmnkl", bind, &s1).expect("save 1");
        assert_eq!(
            r1,
            SaveReceipt {
                slot: SlotId::SlotA,
                save_seq: 1
            }
        );
        let r2 = pipe.save("spaces/s.lmnkl", bind, &s2).expect("save 2");
        assert_eq!(
            r2,
            SaveReceipt {
                slot: SlotId::SlotB,
                save_seq: 2
            }
        );

        let mut b_bytes = pipe
            .raw_store()
            .read_confined_slot("spaces/s.b.lmnkl", LMSL_MAX_ENVELOPE_BYTES)
            .unwrap()
            .unwrap();
        // Tamper plaintext save_seq @16..24 from 2 down to 1.
        b_bytes[16..24].copy_from_slice(&1u64.to_le_bytes());
        pipe.raw_store()
            .write_confined_slot_atomic("spaces/s.b.lmnkl", &b_bytes, true)
            .unwrap();
        assert_eq!(
            pipe.load_with_health("spaces/s.lmnkl", expect).unwrap_err(),
            SlotSealError::KeyUnwrapFailed
        );
    }

    #[test]
    fn slot_seal_lifecycle_heal_swap_topology_change_export_import_rotation_and_release() {
        let pipe = SealedSlotPipeline::new(
            MemorySlotStore::new(),
            TestAuthCipher,
            CounterNonceSource::new(100),
            make_ring(0x31, Some(0x42)),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let bind = compute_space_binding_blake3(
            &TestAuthCipher,
            "dialogue.lmnk",
            "local_mem",
            RootDomain::State,
            true,
        );
        let expect = StateLoadExpectation {
            topology_crc32: 0xCAFE_BABE,
            space_binding_blake3: bind,
            is_local_only: true,
            parent_count: 0,
        };
        let st1 = make_state(0xCAFE_BABE, 1, true);
        let st2 = make_state(0xCAFE_BABE, 2, true);

        pipe.save("local/mem.lmnkl", bind, &st1).expect("save a");
        pipe.save("local/mem.lmnkl", bind, &st2).expect("save b");

        // 1. Corrupt SlotA -> read-only load returns SlotB + DegradedCorruptPeer without mutating disk.
        let orig_a = pipe
            .raw_store()
            .read_confined_slot("local/mem.a.lmnkl", LMSL_MAX_ENVELOPE_BYTES)
            .unwrap()
            .unwrap();
        assert_eq!(orig_a.len(), LMSL_HEADER_BYTES + 4096 + 16);
        let mut corrupt_a = orig_a.clone();
        corrupt_a[0] ^= 0xFF; // corrupt magic
        pipe.raw_store()
            .write_confined_slot_atomic("local/mem.a.lmnkl", &corrupt_a, true)
            .unwrap();

        let (loaded, health) = pipe
            .load_with_health("local/mem.lmnkl", expect)
            .expect("degraded load")
            .expect("present");
        assert_eq!(loaded, st2);
        assert_eq!(
            health,
            SlotHealth::DegradedCorruptPeer {
                active_slot: SlotId::SlotB,
                corrupt_slot: SlotId::SlotA,
                save_seq: 2,
                used_recovery_only: false,
            }
        );
        // Strictly read-only: disk bytes and quarantine count untouched.
        assert_eq!(pipe.raw_store().quarantined_count(), 0);
        assert_eq!(
            pipe.raw_store()
                .read_confined_slot("local/mem.a.lmnkl", LMSL_MAX_ENVELOPE_BYTES)
                .unwrap()
                .unwrap(),
            corrupt_a
        );

        // 2. Explicit N+1 heal re-seals ONLY SlotA with save_seq=3.
        let healed = pipe
            .heal_degraded_slot("local/mem.lmnkl", expect)
            .expect("heal slot A");
        assert_eq!(
            healed,
            SaveReceipt {
                slot: SlotId::SlotA,
                save_seq: 3,
            }
        );
        let (_, health_after) = pipe
            .load_with_health("local/mem.lmnkl", expect)
            .expect("healthy load")
            .expect("present");
        assert_eq!(
            health_after,
            SlotHealth::Healthy {
                active_slot: SlotId::SlotA,
                save_seq: 3,
                used_recovery_only: false,
            }
        );
        assert_eq!(
            pipe.heal_degraded_slot("local/mem.lmnkl", expect)
                .unwrap_err(),
            SlotSealError::NoDegradedSlot
        );

        // 3. Pathless topology_crc32 change: outer LMSL decryption succeeds, inner LMNK catches
        //    TopologyCrcMismatch!
        let a_bytes = pipe
            .raw_store()
            .read_confined_slot("local/mem.a.lmnkl", LMSL_MAX_ENVELOPE_BYTES)
            .unwrap()
            .unwrap();
        let unsealed = unseal_slot_bytes(
            &a_bytes,
            SlotId::SlotA,
            bind,
            1,
            &SlotKeyRing::new(make_kek(0x31), Some(make_kek(0x42))).unwrap(),
            &TestAuthCipher,
        )
        .expect("outer LMSL unseal must succeed regardless of topology_crc32");
        assert!(!unsealed.inner_lmnk.is_empty());
        let changed_topo_expect = StateLoadExpectation {
            topology_crc32: 0xDEAD_0001,
            ..expect
        };
        assert!(matches!(
            pipe.load_with_health("local/mem.lmnkl", changed_topo_expect),
            Err(SlotSealError::StateIo(
                StateIoError::TopologyCrcMismatch { .. }
            ))
        ));

        // 4. Swapping .a.lmnkl and .b.lmnkl filenames fails closed (SlotIdMismatch on both).
        let b_bytes = pipe
            .raw_store()
            .read_confined_slot("local/mem.b.lmnkl", LMSL_MAX_ENVELOPE_BYTES)
            .unwrap()
            .unwrap();
        pipe.raw_store()
            .write_confined_slot_atomic("local/mem.a.lmnkl", &b_bytes, true)
            .unwrap();
        pipe.raw_store()
            .write_confined_slot_atomic("local/mem.b.lmnkl", &a_bytes, true)
            .unwrap();
        assert!(matches!(
            pipe.load_with_health("local/mem.lmnkl", expect),
            Err(SlotSealError::IntegrityUndefined)
        ));
        // Restore unswapped slots.
        pipe.raw_store()
            .write_confined_slot_atomic("local/mem.a.lmnkl", &a_bytes, true)
            .unwrap();
        pipe.raw_store()
            .write_confined_slot_atomic("local/mem.b.lmnkl", &b_bytes, true)
            .unwrap();

        // 5. Export -> SealedExportLease (KeyWrap[0] stripped, slot_id=Export) & Import chimera
        //    rejection when .a or .b already exists.
        let lease = pipe
            .export_sealed_capsule(
                HumanExportWitness::for_human_export(),
                "local/mem.lmnkl",
                expect,
            )
            .expect("export capsule");
        let export_hdr = LmslHeader::decode(lease.as_bytes()).expect("decode export hdr");
        assert_eq!(export_hdr.slot_id, SlotId::Export);
        assert_eq!(export_hdr.keywrap_flags, crate::seal::KEYWRAP_FLAG_RECOVERY);
        assert_eq!(export_hdr.key_wrap[0], crate::seal::KeyWrapEntry::EMPTY);
        assert_eq!(lease.save_seq(), 3);
        assert_eq!(lease.space_binding_blake3(), bind);

        // Existing target fails with AlreadyExists (even if only .b exists!).
        assert_eq!(
            pipe.import_sealed_export("local/mem.lmnkl", lease.as_bytes(), expect)
                .unwrap_err(),
            SlotSealError::AlreadyExists
        );
        pipe.raw_store()
            .write_confined_slot_atomic("local/chimera.b.lmnkl", &b_bytes, true)
            .unwrap();
        assert_eq!(
            pipe.import_sealed_export("local/chimera.lmnkl", lease.as_bytes(), expect)
                .unwrap_err(),
            SlotSealError::AlreadyExists
        );
        // Clean target imports cleanly via create_new.
        let imported = pipe
            .import_sealed_export("local/imported.lmnkl", lease.as_bytes(), expect)
            .expect("import fresh");
        assert_eq!(
            imported,
            SaveReceipt {
                slot: SlotId::SlotA,
                save_seq: 3,
            }
        );
        let (imp_state, _) = pipe
            .load_with_health("local/imported.lmnkl", expect)
            .unwrap()
            .unwrap();
        assert_eq!(imp_state, st2);

        // 6. Explicit quarantine + 4-file Persistent Release leaves zero residue.
        pipe.quarantine_corrupt_slot("local/mem.lmnkl", SlotId::SlotB)
            .expect("quarantine B");
        assert_eq!(pipe.raw_store().quarantined_count(), 1);
        pipe.persistent_release_space("local/mem.lmnkl")
            .expect("persistent release");
        assert_eq!(
            pipe.load_with_health("local/mem.lmnkl", expect).unwrap(),
            None
        );
        assert_eq!(pipe.raw_store().quarantined_count(), 0);
    }

    struct FailNthWriteStore {
        inner: MemorySlotStore,
        writes: AtomicUsize,
        fail_on_write: AtomicUsize,
    }

    impl RawSlotStore for FailNthWriteStore {
        fn read_confined_slot(
            &self,
            rel_path: &str,
            max_bytes: u64,
        ) -> Result<Option<Vec<u8>>, StorageError> {
            self.inner.read_confined_slot(rel_path, max_bytes)
        }

        fn write_confined_slot_atomic(
            &self,
            rel_path: &str,
            bytes: &[u8],
            owner_only: bool,
        ) -> Result<(), StorageError> {
            let n = self.writes.fetch_add(1, Ordering::SeqCst) + 1;
            let target = self.fail_on_write.load(Ordering::SeqCst);
            if target != 0 && n == target {
                return Err(StorageError::TransientIo(std::io::ErrorKind::Interrupted));
            }
            self.inner
                .write_confined_slot_atomic(rel_path, bytes, owner_only)
        }

        fn write_confined_slot_create_new(
            &self,
            rel_path: &str,
            bytes: &[u8],
            owner_only: bool,
        ) -> Result<(), StorageError> {
            self.inner
                .write_confined_slot_create_new(rel_path, bytes, owner_only)
        }

        fn quarantine_corrupt(&self, rel_path: &str) {
            self.inner.quarantine_corrupt(rel_path);
        }

        fn delete_slot(&self, rel_path: &str) -> Result<(), StorageError> {
            self.inner.delete_slot(rel_path)
        }

        fn sweep_orphan_temps(&self, rel_path: &str) -> Result<usize, StorageError> {
            self.inner.sweep_orphan_temps(rel_path)
        }
    }

    #[test]
    fn crash_resumable_two_slot_kek_rotation_and_recovery_only_heal_denial() {
        let store = FailNthWriteStore {
            inner: MemorySlotStore::new(),
            writes: AtomicUsize::new(0),
            fail_on_write: AtomicUsize::new(0),
        };
        let old_ring = SlotKeyRing::new(make_kek(0x51), Some(make_kek(0x62))).unwrap();
        let new_ring = SlotKeyRing::new(make_kek(0x73), Some(make_kek(0x84))).unwrap();

        let pipe = SealedSlotPipeline::new(
            store,
            TestAuthCipher,
            CounterNonceSource::new(500),
            make_ring(0x51, Some(0x62)),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let bind =
            compute_space_binding_blake3(&TestAuthCipher, "rot.lmnk", "s", RootDomain::State, true);
        let expect = StateLoadExpectation {
            topology_crc32: 0x4242,
            space_binding_blake3: bind,
            is_local_only: true,
            parent_count: 0,
        };
        let st = make_state(0x4242, 7, true);
        pipe.save("rot/s.lmnkl", bind, &st).expect("initial save");

        // Inject crash on the 2nd write of rotate_kek (write #3 overall: 1=save, 2=rot_step1, 3=FAIL).
        pipe.raw_store().fail_on_write.store(3, Ordering::SeqCst);
        assert_eq!(
            pipe.rotate_kek("rot/s.lmnkl", expect, &old_ring, &new_ring)
                .unwrap_err(),
            SlotSealError::TransientIo(std::io::ErrorKind::Interrupted)
        );
        // Clear fault and resume rotation -> authenticates BOTH old SlotA(1) & new SlotB(2) and
        // converges both slots to new_ring at (3, 4)!
        pipe.raw_store().fail_on_write.store(0, Ordering::SeqCst);
        let receipt = pipe
            .rotate_kek("rot/s.lmnkl", expect, &old_ring, &new_ring)
            .expect("resume rotation");
        assert_eq!(
            receipt,
            SaveReceipt {
                slot: SlotId::SlotB,
                save_seq: 4,
            }
        );

        // Verify a fresh pipeline holding ONLY new_ring loads cleanly with zero old KEK.
        let a_bytes = pipe
            .raw_store()
            .read_confined_slot("rot/s.a.lmnkl", LMSL_MAX_ENVELOPE_BYTES)
            .unwrap()
            .unwrap();
        let b_bytes = pipe
            .raw_store()
            .read_confined_slot("rot/s.b.lmnkl", LMSL_MAX_ENVELOPE_BYTES)
            .unwrap()
            .unwrap();
        let fresh_store = MemorySlotStore::new();
        fresh_store
            .write_confined_slot_atomic("rot/s.a.lmnkl", &a_bytes, true)
            .unwrap();
        fresh_store
            .write_confined_slot_atomic("rot/s.b.lmnkl", &b_bytes, true)
            .unwrap();
        let new_pipe = SealedSlotPipeline::new(
            fresh_store,
            TestAuthCipher,
            CounterNonceSource::new(900),
            make_ring(0x73, Some(0x84)),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let (loaded, health) = new_pipe
            .load_with_health("rot/s.lmnkl", expect)
            .expect("load with new keys only")
            .expect("present");
        assert_eq!(loaded, st);
        assert_eq!(
            health,
            SlotHealth::Healthy {
                active_slot: SlotId::SlotB,
                save_seq: 4,
                used_recovery_only: false,
            }
        );

        // Recovery-only boot: can read via KeyWrap[1], MUST refuse save & heal_degraded_slot!
        let rec_store = MemorySlotStore::new();
        rec_store
            .write_confined_slot_atomic("rot/s.a.lmnkl", b"corrupt", true)
            .unwrap();
        rec_store
            .write_confined_slot_atomic("rot/s.b.lmnkl", &b_bytes, true)
            .unwrap();
        let rec_pipe = SealedSlotPipeline::new(
            rec_store,
            TestAuthCipher,
            CounterNonceSource::new(1000),
            Box::new(SlotKeyRing::recovery_only(make_kek(0x84))),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let (_, rec_health) = rec_pipe
            .load_with_health("rot/s.lmnkl", expect)
            .expect("recovery read-only load")
            .expect("present");
        assert_eq!(
            rec_health,
            SlotHealth::DegradedCorruptPeer {
                active_slot: SlotId::SlotB,
                corrupt_slot: SlotId::SlotA,
                save_seq: 4,
                used_recovery_only: true,
            }
        );
        assert_eq!(
            rec_pipe.save("rot/s.lmnkl", bind, &st).unwrap_err(),
            SlotSealError::PrimaryKekRequired
        );
        assert_eq!(
            rec_pipe
                .heal_degraded_slot("rot/s.lmnkl", expect)
                .unwrap_err(),
            SlotSealError::PrimaryKekRequired
        );
    }

    #[test]
    fn slot_seal_error_matrix_fires_every_monitored_variant_and_enforces_high_water_and_scheme() {
        let bind =
            compute_space_binding_blake3(&TestAuthCipher, "m.lmnk", "s", RootDomain::State, true);
        let expect = StateLoadExpectation {
            topology_crc32: 0x5555,
            space_binding_blake3: bind,
            is_local_only: true,
            parent_count: 0,
        };
        let st = make_state(0x5555, 1, true);

        // Ephemeral refusal
        let eph = SealedSlotPipeline::new(
            MemorySlotStore::new(),
            TestAuthCipher,
            CounterNonceSource::new(1),
            make_ring(0x11, None),
            PersistenceMode::Ephemeral,
            IntegrityPolicy::RequireContentHash,
        );
        assert_eq!(
            eph.save("s.lmnkl", bind, &st).unwrap_err(),
            SlotSealError::EphemeralPersistDenied
        );
        assert_eq!(
            eph.export_sealed_capsule(HumanExportWitness::for_human_export(), "s.lmnkl", expect)
                .err()
                .unwrap(),
            SlotSealError::RecoveryKekRequired
        );

        // PathGuard, NotFound, SpaceBindingMismatch, UnsupportedFormatVersion,
        // UnsupportedSealScheme, SealSchemeDowngrade, SlotIdMismatch, RollbackDetected,
        // SaveSeqOverflow, Crypto
        let pipe = SealedSlotPipeline::new(
            MemorySlotStore::new(),
            TestAuthCipher,
            CounterNonceSource::new(10),
            make_ring(0x11, Some(0x22)),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        assert!(matches!(
            pipe.save("bad.a.lmnkl", bind, &st),
            Err(SlotSealError::PathGuard(_))
        ));
        assert_eq!(
            pipe.export_sealed_capsule(
                HumanExportWitness::for_human_export(),
                "missing.lmnkl",
                expect
            )
            .err()
            .unwrap(),
            SlotSealError::NotFound
        );

        let r1 = pipe.save("x.lmnkl", bind, &st).expect("save 1");
        assert_eq!(r1.save_seq, 1);
        let a_raw = pipe
            .raw_store()
            .read_confined_slot("x.a.lmnkl", LMSL_MAX_ENVELOPE_BYTES)
            .unwrap()
            .unwrap();

        // Format version, seal scheme, slot ID, space binding, scheme downgrade checks.
        let mut bad_ver = a_raw.clone();
        bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert_eq!(
            LmslHeader::decode(&bad_ver).unwrap_err(),
            SlotSealError::UnsupportedFormatVersion(2)
        );
        let mut bad_scheme = a_raw.clone();
        bad_scheme[6..8].copy_from_slice(&9u16.to_le_bytes());
        assert_eq!(
            LmslHeader::decode(&bad_scheme).unwrap_err(),
            SlotSealError::UnsupportedSealScheme(9)
        );
        // PQ self-framing: future PQ expanded header (scheme=2, header_bytes=2048) & fork band
        // (0x8001) classify as Lacuna::Exterior -> UnsupportedSealScheme, while 1-bit tamper on
        // header_bytes (@10..12) fails closed as MalformedEnvelope.
        let ring = SlotKeyRing::new(make_kek(0x11), Some(make_kek(0x22))).unwrap();
        for ext_scheme in [2u16, 0x8001u16] {
            let mut future_pq =
                vec![0u8; 2048 + crate::seal::LMSL_BUCKET_ALIGNMENT + crate::seal::LMSL_TAG_BYTES];
            future_pq[0..4].copy_from_slice(&crate::seal::LMSL_MAGIC);
            future_pq[4..6].copy_from_slice(&crate::seal::LMSL_FORMAT_VERSION_V1.to_le_bytes());
            future_pq[6..8].copy_from_slice(&ext_scheme.to_le_bytes());
            future_pq[10..12].copy_from_slice(&2048u16.to_le_bytes());
            future_pq[12..16]
                .copy_from_slice(&(crate::seal::LMSL_BUCKET_ALIGNMENT as u32).to_le_bytes());
            assert_eq!(
                unseal_slot_bytes(&future_pq, SlotId::SlotA, bind, 1, &ring, &TestAuthCipher)
                    .err()
                    .unwrap(),
                SlotSealError::UnsupportedSealScheme(ext_scheme)
            );
        }
        let mut tamper_hb = a_raw.clone();
        tamper_hb[10] ^= 0x08;
        assert_eq!(
            unseal_slot_bytes(&tamper_hb, SlotId::SlotA, bind, 1, &ring, &TestAuthCipher)
                .err()
                .unwrap(),
            SlotSealError::MalformedEnvelope
        );
        assert_eq!(
            unseal_slot_bytes(&a_raw, SlotId::SlotA, bind, 2, &ring, &TestAuthCipher)
                .err()
                .unwrap(),
            SlotSealError::SealSchemeDowngrade {
                min_required: 2,
                found: 1,
            }
        );
        assert_eq!(
            unseal_slot_bytes(&a_raw, SlotId::SlotB, bind, 1, &ring, &TestAuthCipher)
                .err()
                .unwrap(),
            SlotSealError::SlotIdMismatch {
                expected: 1,
                found: 0,
            }
        );
        let mut wrong_bind = bind;
        wrong_bind[0] ^= 1;
        assert_eq!(
            unseal_slot_bytes(&a_raw, SlotId::SlotA, wrong_bind, 1, &ring, &TestAuthCipher)
                .err()
                .unwrap(),
            SlotSealError::SpaceBindingMismatch
        );

        // Save 2 -> high_water = 2, then overwrite disk back to save_seq=1 -> RollbackDetected!
        pipe.save("x.lmnkl", bind, &st).expect("save 2");
        pipe.raw_store().delete_slot("x.b.lmnkl").unwrap();
        assert_eq!(
            pipe.load_with_health("x.lmnkl", expect).unwrap_err(),
            SlotSealError::RollbackDetected {
                high_water: 2,
                observed: 1,
            }
        );

        // SaveSeqOverflow via u64::MAX seed.
        let inner = encode_lmnkl_with_port(&st, &TestAuthCipher, None).unwrap();
        let max_env = seal_slot_bytes(
            &inner,
            SlotId::SlotA,
            u64::MAX,
            bind,
            &ring,
            &TestAuthCipher,
            &CounterNonceSource::new(77),
        )
        .unwrap();
        let ovf_store = MemorySlotStore::new();
        ovf_store
            .write_confined_slot_atomic("ovf.a.lmnkl", &max_env, true)
            .unwrap();
        let ovf_pipe = SealedSlotPipeline::new(
            ovf_store,
            TestAuthCipher,
            CounterNonceSource::new(88),
            make_ring(0x11, Some(0x22)),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        assert_eq!(
            ovf_pipe.save("ovf.lmnkl", bind, &st).unwrap_err(),
            SlotSealError::SaveSeqOverflow
        );

        // Fire Crypto variant & verify Display formatting on every variant.
        let crypto_err: SlotSealError = CryptoError::RngFailed.into();
        assert_eq!(crypto_err, SlotSealError::Crypto(CryptoError::RngFailed));
        assert!(!crypto_err.to_string().is_empty());
        assert!(!format!("{pipe:?}").is_empty());
    }

    #[test]
    fn persistent_release_deletes_older_slot_first_defeating_crash_resurrection_and_preserves_siblings()
     {
        struct CrashOnNthSlotDeleteStore {
            inner: MemorySlotStore,
            slot_deletes: AtomicUsize,
            fail_on_slot_delete: AtomicUsize,
            delete_log: Mutex<Vec<String>>,
        }

        impl RawSlotStore for CrashOnNthSlotDeleteStore {
            fn read_confined_slot(
                &self,
                rel_path: &str,
                max_bytes: u64,
            ) -> Result<Option<Vec<u8>>, StorageError> {
                self.inner.read_confined_slot(rel_path, max_bytes)
            }

            fn write_confined_slot_atomic(
                &self,
                rel_path: &str,
                bytes: &[u8],
                owner_only: bool,
            ) -> Result<(), StorageError> {
                self.inner
                    .write_confined_slot_atomic(rel_path, bytes, owner_only)
            }

            fn write_confined_slot_create_new(
                &self,
                rel_path: &str,
                bytes: &[u8],
                owner_only: bool,
            ) -> Result<(), StorageError> {
                self.inner
                    .write_confined_slot_create_new(rel_path, bytes, owner_only)
            }

            fn quarantine_corrupt(&self, rel_path: &str) {
                self.inner.quarantine_corrupt(rel_path);
            }

            fn delete_slot(&self, rel_path: &str) -> Result<(), StorageError> {
                if !rel_path.ends_with(".corrupt") {
                    let n = self.slot_deletes.fetch_add(1, Ordering::SeqCst) + 1;
                    let fail_at = self.fail_on_slot_delete.load(Ordering::SeqCst);
                    if fail_at != 0 && n == fail_at {
                        return Err(StorageError::TransientIo(std::io::ErrorKind::Interrupted));
                    }
                    self.delete_log.lock().unwrap().push(rel_path.to_string());
                }
                self.inner.delete_slot(rel_path)
            }

            fn sweep_orphan_temps(&self, rel_path: &str) -> Result<usize, StorageError> {
                self.inner.sweep_orphan_temps(rel_path)
            }
        }

        let store = CrashOnNthSlotDeleteStore {
            inner: MemorySlotStore::new(),
            slot_deletes: AtomicUsize::new(0),
            fail_on_slot_delete: AtomicUsize::new(0),
            delete_log: Mutex::new(Vec::new()),
        };
        let pipe = SealedSlotPipeline::new(
            store,
            TestAuthCipher,
            CounterNonceSource::new(900),
            make_ring(0x61, Some(0x62)),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let bind = compute_space_binding_blake3(
            &TestAuthCipher,
            "crash.lmnk",
            "alpha",
            crate::blueprint::RootDomain::State,
            true,
        );
        let expect = StateLoadExpectation {
            topology_crc32: 0x3333,
            space_binding_blake3: bind,
            is_local_only: true,
            parent_count: 0,
        };
        // Save 5 times: SlotA ends at seq=5 (newest), SlotB ends at seq=4 (older).
        for ep in 1..=5u32 {
            let st = make_state(0x3333, ep, true);
            pipe.save("spaces/alpha.lmnkl", bind, &st).unwrap();
        }
        // Seed orphan temp files for alpha AND sibling spaces `alpha_2` / `alpha_backup`.
        pipe.raw_store()
            .write_confined_slot_atomic("spaces/.alpha.a.lmnkl.tmp.0.deadbeef", b"orphan-a", true)
            .unwrap();
        pipe.raw_store()
            .write_confined_slot_atomic("spaces/.alpha.b.lmnkl.tmp.1.cafebabe", b"orphan-b", true)
            .unwrap();
        pipe.raw_store()
            .write_confined_slot_atomic(
                "spaces/.alpha_2.a.lmnkl.tmp.0.11111111",
                b"sibling-keep-1",
                true,
            )
            .unwrap();
        pipe.raw_store()
            .write_confined_slot_atomic(
                "spaces/.alpha_backup.a.lmnkl.tmp.0.22222222",
                b"sibling-keep-2",
                true,
            )
            .unwrap();

        // Inject simulated power failure on the 2nd slot delete (right after 1st slot delete).
        pipe.raw_store()
            .fail_on_slot_delete
            .store(2, Ordering::SeqCst);
        let crash_err = pipe
            .persistent_release_space("spaces/alpha.lmnkl")
            .unwrap_err();
        assert_eq!(
            crash_err,
            SlotSealError::TransientIo(std::io::ErrorKind::Interrupted)
        );
        // SlotB (seq=4) MUST have been deleted first; SlotA (seq=5) MUST survive -> ZERO rollback!
        assert_eq!(
            pipe.raw_store().delete_log.lock().unwrap().as_slice(),
            &["spaces/alpha.b.lmnkl".to_string()]
        );
        let (reloaded, health) = pipe
            .load_with_health("spaces/alpha.lmnkl", expect)
            .expect("reboot after mid-delete crash must not roll back")
            .expect("newest slot survives");
        assert_eq!(reloaded.meta.logical_epoch_id, LogicalEpoch::new(5));
        assert_eq!(
            health,
            SlotHealth::Healthy {
                active_slot: SlotId::SlotA,
                save_seq: 5,
                used_recovery_only: false,
            }
        );

        // Retry persistent_release_space after recovery -> idempotently removes remaining SlotA.
        pipe.raw_store()
            .fail_on_slot_delete
            .store(0, Ordering::SeqCst);
        pipe.persistent_release_space("spaces/alpha.lmnkl")
            .expect("idempotent retry succeeds");
        assert_eq!(
            pipe.load_with_health("spaces/alpha.lmnkl", expect).unwrap(),
            None
        );
        // Sibling temp files with prefix `alpha_2` / `alpha_backup` MUST remain completely intact.
        assert_eq!(
            pipe.raw_store()
                .read_confined_slot("spaces/.alpha_2.a.lmnkl.tmp.0.11111111", 64)
                .unwrap(),
            Some(b"sibling-keep-1".to_vec())
        );
        assert_eq!(
            pipe.raw_store()
                .read_confined_slot("spaces/.alpha_backup.a.lmnkl.tmp.0.22222222", 64)
                .unwrap(),
            Some(b"sibling-keep-2".to_vec())
        );
    }

    #[test]
    fn rotate_kek_reads_each_slot_strictly_once_under_dual_key_probe() {
        struct CountingReadStore {
            inner: MemorySlotStore,
            read_calls: AtomicUsize,
        }

        impl RawSlotStore for CountingReadStore {
            fn read_confined_slot(
                &self,
                rel_path: &str,
                max_bytes: u64,
            ) -> Result<Option<Vec<u8>>, StorageError> {
                self.read_calls.fetch_add(1, Ordering::SeqCst);
                self.inner.read_confined_slot(rel_path, max_bytes)
            }

            fn write_confined_slot_atomic(
                &self,
                rel_path: &str,
                bytes: &[u8],
                owner_only: bool,
            ) -> Result<(), StorageError> {
                self.inner
                    .write_confined_slot_atomic(rel_path, bytes, owner_only)
            }

            fn write_confined_slot_create_new(
                &self,
                rel_path: &str,
                bytes: &[u8],
                owner_only: bool,
            ) -> Result<(), StorageError> {
                self.inner
                    .write_confined_slot_create_new(rel_path, bytes, owner_only)
            }

            fn quarantine_corrupt(&self, rel_path: &str) {
                self.inner.quarantine_corrupt(rel_path);
            }

            fn delete_slot(&self, rel_path: &str) -> Result<(), StorageError> {
                self.inner.delete_slot(rel_path)
            }

            fn sweep_orphan_temps(&self, rel_path: &str) -> Result<usize, StorageError> {
                self.inner.sweep_orphan_temps(rel_path)
            }
        }

        let store = CountingReadStore {
            inner: MemorySlotStore::new(),
            read_calls: AtomicUsize::new(0),
        };
        let old_ring = make_ring(0x11, Some(0x12));
        let new_ring = make_ring(0x21, Some(0x22));
        let wrong_ring = make_ring(0x31, Some(0x32));
        let pipe = SealedSlotPipeline::new(
            store,
            TestAuthCipher,
            CounterNonceSource::new(777),
            make_ring(0x11, Some(0x12)),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let bind = compute_space_binding_blake3(
            &TestAuthCipher,
            "dual_read.lmnk",
            "alpha",
            RootDomain::State,
            true,
        );
        let expect = StateLoadExpectation {
            topology_crc32: 0x4444,
            space_binding_blake3: bind,
            is_local_only: true,
            parent_count: 0,
        };
        // Populate both SlotA (seq=1) and SlotB (seq=2) under old_ring.
        pipe.save("spaces/dual.lmnkl", bind, &make_state(0x4444, 1, true))
            .unwrap();
        pipe.save("spaces/dual.lmnkl", bind, &make_state(0x4444, 2, true))
            .unwrap();

        // 1. rotate_kek falls back from new_ring -> old_ring on BOTH slots with strictly 2 reads
        //    (1 per physical slot instead of 2 per slot).
        pipe.raw_store().read_calls.store(0, Ordering::SeqCst);
        let receipt = pipe
            .rotate_kek(
                "spaces/dual.lmnkl",
                expect,
                old_ring.as_ref(),
                new_ring.as_ref(),
            )
            .expect("rotate_kek must succeed");
        assert_eq!(receipt.save_seq, 4);
        assert_eq!(
            pipe.raw_store().read_calls.load(Ordering::SeqCst),
            2,
            "rotate_kek must read each physical slot strictly once"
        );

        // Regression: calling `save()` immediately after `rotate_kek()` (before `replace_keys`)
        // MUST miss the invalidated warm cache, probe disk, and fail closed with `KeyUnwrapFailed`
        // rather than writing a mixed-key chimera under `old_keys`.
        let s_next = make_state(0x4444, 3, true);
        assert_eq!(
            pipe.save("spaces/dual.lmnkl", bind, &s_next).unwrap_err(),
            SlotSealError::KeyUnwrapFailed
        );

        // Switching the pipeline to `new_ring` recovers cleanly with intact seq and next save.
        pipe.replace_keys(SlotKeyRing::new(make_kek(0x21), Some(make_kek(0x22))).unwrap())
            .expect("replace_keys to new_ring");
        let (_, health) = pipe
            .load_with_health("spaces/dual.lmnkl", expect)
            .expect("load after replace_keys")
            .expect("slot intact");
        assert!(matches!(health, SlotHealth::Healthy { save_seq: 4, .. }));
        let next_receipt = pipe
            .save("spaces/dual.lmnkl", bind, &s_next)
            .expect("save under new_ring after replace_keys");
        assert_eq!(next_receipt.save_seq, 5);

        // 2. Dual-key probe with two mismatched rings returns KeyUnwrapFailed in strictly 1 read.
        pipe.raw_store().read_calls.store(0, Ordering::SeqCst);
        let unwrap_probe = pipe
            .probe_single_slot_dual_keys(
                "spaces/dual.a.lmnkl",
                SlotId::SlotA,
                bind,
                old_ring.as_ref(),
                wrong_ring.as_ref(),
            )
            .expect("probe ok");
        assert!(matches!(unwrap_probe, SlotProbe::KeyUnwrapFailed));
        assert_eq!(pipe.raw_store().read_calls.load(Ordering::SeqCst), 1);

        // 3. Absent and corrupt slots also perform strictly 1 read.
        pipe.raw_store().read_calls.store(0, Ordering::SeqCst);
        let absent_probe = pipe
            .probe_single_slot_dual_keys(
                "spaces/missing.a.lmnkl",
                SlotId::SlotA,
                bind,
                new_ring.as_ref(),
                old_ring.as_ref(),
            )
            .expect("absent probe");
        assert!(matches!(absent_probe, SlotProbe::Absent));
        assert_eq!(pipe.raw_store().read_calls.load(Ordering::SeqCst), 1);

        pipe.raw_store()
            .write_confined_slot_atomic("spaces/corrupt.a.lmnkl", b"not-lmsl", true)
            .unwrap();
        pipe.raw_store().read_calls.store(0, Ordering::SeqCst);
        let corrupt_probe = pipe
            .probe_single_slot_dual_keys(
                "spaces/corrupt.a.lmnkl",
                SlotId::SlotA,
                bind,
                new_ring.as_ref(),
                old_ring.as_ref(),
            )
            .expect("corrupt probe");
        assert!(matches!(corrupt_probe, SlotProbe::Corrupt(_)));
        assert_eq!(pipe.raw_store().read_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn replace_keys_preserves_high_water_enforces_recovery_only_and_classifies_recovery_actions() {
        use crate::seal::SlotRecoveryAction;

        let store = MemorySlotStore::new();
        let bind = compute_space_binding_blake3(
            &TestAuthCipher,
            "bp_replace",
            "s0",
            RootDomain::State,
            true,
        );
        let expect = StateLoadExpectation {
            topology_crc32: 0x5555,
            space_binding_blake3: bind,
            is_local_only: true,
            parent_count: 0,
        };
        let rel = "spaces/replace_keys.lmnkl";
        let old_primary = make_kek(0x11);
        let recovery = make_kek(0x22);
        let new_primary = make_kek(0x33);

        let pipe = SealedSlotPipeline::new(
            store,
            TestAuthCipher,
            CounterNonceSource::new(0x50),
            Box::new(SlotKeyRing::new(old_primary, Some(make_kek(0x22))).expect("initial ring")),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let r1 = pipe
            .save(rel, bind, &make_state(0x5555, 1, true))
            .expect("save 1");
        assert_eq!(r1.save_seq, 1);
        let r2 = pipe
            .save(rel, bind, &make_state(0x5555, 2, true))
            .expect("save 2");
        assert_eq!(r2.save_seq, 2);

        // Save snapshot of SlotB(save_seq=2) before rotating so we can attempt a post-replace
        // rollback attack.
        let old_slot_b_bytes = pipe
            .raw_store()
            .read_confined_slot("spaces/replace_keys.b.lmnkl", LMSL_MAX_ENVELOPE_BYTES)
            .unwrap()
            .expect("slot b bytes");

        // 1. Replace with Recovery-only key ring: heal and save MUST fail closed with
        //    PrimaryKekRequired -> RecoveryKeyRequired.
        pipe.replace_keys(SlotKeyRing::recovery_only(make_kek(0x22)))
            .expect("replace with recovery-only");
        assert_eq!(
            pipe.save(rel, bind, &make_state(0x5555, 3, true)),
            Err(SlotSealError::PrimaryKekRequired)
        );
        assert_eq!(
            SlotSealError::PrimaryKekRequired.recovery_action(),
            SlotRecoveryAction::RecoveryKeyRequired
        );

        // Corrupt SlotA(1) while in Recovery-only mode: read-only load succeeds as
        // DegradedCorruptPeer(used_recovery_only=true), and heal is refused.
        pipe.raw_store()
            .write_confined_slot_atomic("spaces/replace_keys.a.lmnkl", b"corrupt-a", true)
            .unwrap();
        let (_, health_rec) = pipe
            .load_with_health(rel, expect)
            .expect("recovery load")
            .expect("some");
        assert!(matches!(
            health_rec,
            SlotHealth::DegradedCorruptPeer {
                active_slot: SlotId::SlotB,
                corrupt_slot: SlotId::SlotA,
                save_seq: 2,
                used_recovery_only: true,
            }
        ));
        assert_eq!(
            pipe.heal_degraded_slot(rel, expect),
            Err(SlotSealError::PrimaryKekRequired)
        );

        // 2. Rotate KEK from Recovery-only to new Primary + Recovery (converges to save_seq=4).
        let old_rec_ring = SlotKeyRing::recovery_only(recovery);
        let new_ring_ref =
            SlotKeyRing::new(make_kek(0x33), Some(make_kek(0x22))).expect("new ring ref");
        let rot = pipe
            .rotate_kek(rel, expect, &old_rec_ring, &new_ring_ref)
            .expect("rotate from recovery to new primary");
        assert_eq!(rot.save_seq, 4);

        // 3. Replace pipeline keys with new Primary + Recovery and verify high_water_save_seq (4)
        //    was strictly preserved (anti-rollback against restoring save_seq=2).
        pipe.replace_keys(
            SlotKeyRing::new(new_primary, Some(make_kek(0x22))).expect("replacement ring"),
        )
        .expect("replace with new primary");
        let slot_a_seq3 = pipe
            .raw_store()
            .read_confined_slot("spaces/replace_keys.a.lmnkl", LMSL_MAX_ENVELOPE_BYTES)
            .unwrap()
            .expect("slot a seq3");
        let slot_b_seq4 = pipe
            .raw_store()
            .read_confined_slot("spaces/replace_keys.b.lmnkl", LMSL_MAX_ENVELOPE_BYTES)
            .unwrap()
            .expect("slot b seq4");
        pipe.raw_store()
            .delete_slot("spaces/replace_keys.a.lmnkl")
            .unwrap();
        pipe.raw_store()
            .write_confined_slot_atomic("spaces/replace_keys.b.lmnkl", &old_slot_b_bytes, true)
            .unwrap();
        let rb_err = pipe
            .load_with_health(rel, expect)
            .expect_err("replace_keys must never rewind high_water_save_seq");
        assert_eq!(
            rb_err,
            SlotSealError::RollbackDetected {
                high_water: 4,
                observed: 2,
            }
        );
        assert_eq!(
            rb_err.recovery_action(),
            SlotRecoveryAction::TamperOrCorrupt
        );

        // 4. Restore seq4 on SlotB and corrupt SlotA: with new Primary active via replace_keys,
        //    heal_degraded_slot succeeds cleanly with save_seq = 5.
        pipe.raw_store()
            .write_confined_slot_atomic("spaces/replace_keys.a.lmnkl", b"corrupt-peer", true)
            .unwrap();
        pipe.raw_store()
            .write_confined_slot_atomic("spaces/replace_keys.b.lmnkl", &slot_b_seq4, true)
            .unwrap();
        let heal = pipe
            .heal_degraded_slot(rel, expect)
            .expect("heal succeeds once new primary is installed via replace_keys");
        assert_eq!(heal.slot, SlotId::SlotA);
        assert_eq!(heal.save_seq, 5);
        assert!(!slot_a_seq3.is_empty());

        // 5. Verify all 5 SlotRecoveryAction classes and stable Display/as_str strings.
        assert_eq!(
            SlotSealError::TransientIo(std::io::ErrorKind::Interrupted)
                .recovery_action()
                .to_string(),
            "retry_transient_io"
        );
        assert_eq!(
            SlotSealError::KeyUnwrapFailed.recovery_action(),
            SlotRecoveryAction::RecoveryKeyRequired
        );
        assert_eq!(
            SlotSealError::UnsupportedSealScheme(99).recovery_action(),
            SlotRecoveryAction::UnsupportedFutureScheme
        );
        assert_eq!(
            SlotSealError::StateIo(StateIoError::UnsupportedSchema(9)).recovery_action(),
            SlotRecoveryAction::UnsupportedFutureScheme
        );
        assert_eq!(
            SlotSealError::NotFound.recovery_action(),
            SlotRecoveryAction::InvalidInputOrConfig
        );
    }

    #[test]
    fn f03_and_f04_high_water_not_poisoned_on_semantic_reject_and_save_import_monotonic() {
        use std::sync::Arc;

        let store = Arc::new(MemorySlotStore::new());
        let ring = SlotKeyRing::new(make_kek(0x41), Some(make_kek(0x42))).expect("ring");
        let pipe = SealedSlotPipeline::new(
            Arc::clone(&store),
            TestAuthCipher,
            CounterNonceSource::new(0x4100),
            Box::new(ring),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let rel = "spaces/f03_f04.lmnkl";
        let binding = [0x44u8; 32];
        let state_v1 = make_state(0x1111_2222, 1, true);
        let expect_v1 = StateLoadExpectation {
            topology_crc32: 0x1111_2222,
            space_binding_blake3: binding,
            is_local_only: true,
            parent_count: 0,
        };

        // Save seq=1 under topology 0x1111_2222 and export a Recovery capsule at seq=1.
        let s1 = pipe.save(rel, binding, &state_v1).expect("save seq 1");
        assert_eq!(s1.save_seq, 1);
        let lease_seq1 = pipe
            .export_sealed_capsule(HumanExportWitness::for_human_export(), rel, expect_v1)
            .expect("export seq 1");

        // Advance to seq=2 with mismatched topology, then verify `load_with_health` rejects
        // `TopologyCrcMismatch` AND `ConfidentialDowngradeDenied` WITHOUT poisoning high_water.
        let wrong_topo_state = make_state(0x9999_8888, 2, true);
        let s2 = pipe
            .save(rel, binding, &wrong_topo_state)
            .expect("save seq 2 with mismatched topo");
        assert_eq!(s2.save_seq, 2);

        // Fresh pipeline has high_water=0; semantic rejections MUST leave high_water=0.
        let probe_pipe = SealedSlotPipeline::new(
            Arc::clone(&store),
            TestAuthCipher,
            CounterNonceSource::new(0x4200),
            Box::new(SlotKeyRing::new(make_kek(0x41), Some(make_kek(0x42))).expect("ring2")),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let topo_err = probe_pipe
            .load_with_health(rel, expect_v1)
            .expect_err("TopologyCrcMismatch");
        assert!(matches!(
            topo_err,
            SlotSealError::StateIo(StateIoError::TopologyCrcMismatch { .. })
        ));
        let downgrade_err = probe_pipe
            .load_with_health(
                rel,
                StateLoadExpectation {
                    topology_crc32: 0x9999_8888,
                    space_binding_blake3: binding,
                    is_local_only: false,
                    parent_count: 0,
                },
            )
            .expect_err("ConfidentialDowngradeDenied");
        assert!(matches!(
            downgrade_err,
            SlotSealError::StateIo(StateIoError::ConfidentialDowngradeDenied)
        ));
        // Because high_water was NOT poisoned by seq=2, deleting seq=2 and loading seq=1 succeeds.
        store.delete_slot("spaces/f03_f04.b.lmnkl").unwrap();
        let (loaded1, _) = probe_pipe
            .load_with_health(rel, expect_v1)
            .expect("seq=1 must still load cleanly because seq=2 was semantically rejected")
            .expect("some");
        assert_eq!(loaded1.meta.topology_crc32, 0x1111_2222);

        // F-04a: After `replace_keys` clears `last_active_slot` and both physical slots vanish,
        // `save()` MUST continue above `high_water_save_seq` (seq=2 -> seq=3), NOT reset to 1.
        pipe.replace_keys(
            SlotKeyRing::new(make_kek(0x41), Some(make_kek(0x42))).expect("replace ring"),
        )
        .expect("replace keys");
        store.delete_slot("spaces/f03_f04.a.lmnkl").unwrap();
        store.delete_slot("spaces/f03_f04.b.lmnkl").unwrap();
        let state_v3 = make_state(0x1111_2222, 3, true);
        let s3 = pipe.save(rel, binding, &state_v3).expect("save after wipe");
        assert_eq!(s3.save_seq, 3);
        let (reloaded, _) = pipe
            .load_with_health(rel, expect_v1)
            .expect("load_with_health after wipe+save must not self-DoS")
            .expect("some");
        assert_eq!(reloaded.meta.logical_epoch_id, LogicalEpoch::new(3));

        // F-04b: Deleting both slots and attempting to import an older seq=1 export capsule into
        // the SAME pipeline that already observed high_water=3 MUST fail with `RollbackDetected`.
        store.delete_slot("spaces/f03_f04.a.lmnkl").unwrap();
        store.delete_slot("spaces/f03_f04.b.lmnkl").unwrap();
        let import_rb = pipe
            .import_sealed_export(rel, lease_seq1.as_bytes(), expect_v1)
            .expect_err("older export into higher-water pipeline must be rejected");
        assert_eq!(
            import_rb,
            SlotSealError::RollbackDetected {
                high_water: 3,
                observed: 1,
            }
        );

        // Positive control: a fresh recovery pipeline (5-year clean restore) imports seq=1 cleanly.
        let fresh_store = MemorySlotStore::new();
        let fresh_pipe = SealedSlotPipeline::new(
            fresh_store,
            TestAuthCipher,
            CounterNonceSource::new(0x4300),
            Box::new(SlotKeyRing::new(make_kek(0x55), Some(make_kek(0x42))).expect("fresh ring")),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let imported = fresh_pipe
            .import_sealed_export(rel, lease_seq1.as_bytes(), expect_v1)
            .expect("fresh pipeline 5-year recovery import succeeds");
        assert_eq!(imported.save_seq, 1);
    }

    #[test]
    fn shared_arc_pipeline_serializes_concurrent_saves_loads_and_key_replacement() {
        use std::sync::{Arc, Barrier};

        fn assert_send_sync_store<T: SpaceStateStore + Send + Sync>() {}
        assert_send_sync_store::<
            Arc<SealedSlotPipeline<MemorySlotStore, TestAuthCipher, CounterNonceSource>>,
        >();

        let store = MemorySlotStore::new();
        let bind =
            compute_space_binding_blake3(&TestAuthCipher, "bp_m07", "s0", RootDomain::State, true);
        let expect = StateLoadExpectation {
            topology_crc32: 0x7777,
            space_binding_blake3: bind,
            is_local_only: true,
            parent_count: 0,
        };
        let rel = "spaces/shared_arc.lmnkl";
        let pipe = Arc::new(SealedSlotPipeline::new(
            store,
            TestAuthCipher,
            CounterNonceSource::new(0x7000),
            Box::new(SlotKeyRing::new(make_kek(0x71), Some(make_kek(0x72))).expect("ring")),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        ));
        let store_view: Box<dyn SpaceStateStore> = Box::new(Arc::clone(&pipe));
        store_view
            .save_state(rel, bind, &make_state(0x7777, 1, true))
            .expect("initial save via Arc<SealedSlotPipeline> SpaceStateStore");

        let barrier = Arc::new(Barrier::new(4));
        let mut handles = Vec::new();
        for tid in 0..4u32 {
            let p = Arc::clone(&pipe);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                for iter in 0..8u32 {
                    if tid % 2 == 0 {
                        let st = make_state(0x7777, tid * 100 + iter + 2, true);
                        let rec = p.save(rel, bind, &st).expect("serialized save");
                        assert!(rec.save_seq >= 2);
                    } else if iter == 3 {
                        p.replace_keys(
                            SlotKeyRing::new(make_kek(0x71), Some(make_kek(0x72)))
                                .expect("same-key refresh"),
                        )
                        .expect("serialized replace_keys(&self)");
                    } else {
                        let loaded = p
                            .load_with_health(rel, expect)
                            .expect("serialized read-only load");
                        assert!(loaded.is_some());
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("worker thread must not deadlock or panic");
        }
        let (_, health) = pipe
            .load_with_health(rel, expect)
            .expect("post-concurrency load")
            .expect("some");
        assert!(matches!(health, SlotHealth::Healthy { save_seq, .. } if save_seq == 17));
    }

    #[test]
    fn poisoned_pipeline_fails_closed_without_panicking_via_mock_store() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        struct PanickingSlotStore {
            inner: MemorySlotStore,
            arm_panic: Arc<AtomicBool>,
        }

        impl RawSlotStore for PanickingSlotStore {
            fn read_confined_slot(
                &self,
                rel_path: &str,
                max_bytes: u64,
            ) -> Result<Option<Vec<u8>>, StorageError> {
                if self.arm_panic.load(Ordering::SeqCst) {
                    panic!("intentional mock store panic to poison pipeline mutex");
                }
                self.inner.read_confined_slot(rel_path, max_bytes)
            }

            fn write_confined_slot_atomic(
                &self,
                rel_path: &str,
                bytes: &[u8],
                owner_only: bool,
            ) -> Result<(), StorageError> {
                self.inner
                    .write_confined_slot_atomic(rel_path, bytes, owner_only)
            }

            fn write_confined_slot_create_new(
                &self,
                rel_path: &str,
                bytes: &[u8],
                owner_only: bool,
            ) -> Result<(), StorageError> {
                self.inner
                    .write_confined_slot_create_new(rel_path, bytes, owner_only)
            }

            fn quarantine_corrupt(&self, rel_path: &str) {
                self.inner.quarantine_corrupt(rel_path);
            }

            fn delete_slot(&self, rel_path: &str) -> Result<(), StorageError> {
                self.inner.delete_slot(rel_path)
            }

            fn sweep_orphan_temps(&self, rel_path: &str) -> Result<usize, StorageError> {
                self.inner.sweep_orphan_temps(rel_path)
            }
        }

        let arm = Arc::new(AtomicBool::new(true));
        let pipe = Arc::new(SealedSlotPipeline::new(
            PanickingSlotStore {
                inner: MemorySlotStore::new(),
                arm_panic: Arc::clone(&arm),
            },
            TestAuthCipher,
            CounterNonceSource::new(0x7500),
            Box::new(SlotKeyRing::new(make_kek(0x75), None).expect("ring")),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        ));
        let expect = StateLoadExpectation {
            topology_crc32: 0x1234,
            space_binding_blake3: [0x75; 32],
            is_local_only: true,
            parent_count: 0,
        };
        let p2 = Arc::clone(&pipe);
        let join = std::thread::spawn(move || {
            let _ = p2.load_with_health("spaces/poison.lmnkl", expect);
        })
        .join();
        assert!(join.is_err(), "mock store panic must poison the mutex");

        arm.store(false, Ordering::SeqCst);
        let dbg = format!("{pipe:?}");
        assert!(dbg.contains("<poisoned>"));
        assert_eq!(
            pipe.load_with_health("spaces/poison.lmnkl", expect),
            Err(SlotSealError::IntegrityUndefined)
        );
        assert_eq!(
            pipe.save(
                "spaces/poison.lmnkl",
                [0x75; 32],
                &make_state(0x1234, 1, true)
            ),
            Err(SlotSealError::IntegrityUndefined)
        );
        assert_eq!(
            pipe.replace_keys(SlotKeyRing::new(make_kek(0x76), None).expect("ring2")),
            Err(SlotSealError::IntegrityUndefined)
        );
    }

    #[test]
    fn acl_tamper_fails_closed_without_peer_fallback_and_classifies_tamper() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        use crate::seal::SlotRecoveryAction;

        struct AclFaultStore {
            inner: MemorySlotStore,
            acl_fail_path: &'static str,
            armed: Arc<AtomicBool>,
        }

        impl RawSlotStore for AclFaultStore {
            fn read_confined_slot(
                &self,
                rel_path: &str,
                max_bytes: u64,
            ) -> Result<Option<Vec<u8>>, StorageError> {
                if self.armed.load(Ordering::SeqCst) && rel_path == self.acl_fail_path {
                    return Err(StorageError::Acl(AclEnforceError::VerificationFailed));
                }
                self.inner.read_confined_slot(rel_path, max_bytes)
            }

            fn write_confined_slot_atomic(
                &self,
                rel_path: &str,
                bytes: &[u8],
                owner_only: bool,
            ) -> Result<(), StorageError> {
                self.inner
                    .write_confined_slot_atomic(rel_path, bytes, owner_only)
            }

            fn write_confined_slot_create_new(
                &self,
                rel_path: &str,
                bytes: &[u8],
                owner_only: bool,
            ) -> Result<(), StorageError> {
                self.inner
                    .write_confined_slot_create_new(rel_path, bytes, owner_only)
            }

            fn quarantine_corrupt(&self, rel_path: &str) {
                self.inner.quarantine_corrupt(rel_path);
            }

            fn delete_slot(&self, rel_path: &str) -> Result<(), StorageError> {
                self.inner.delete_slot(rel_path)
            }

            fn sweep_orphan_temps(&self, rel_path: &str) -> Result<usize, StorageError> {
                self.inner.sweep_orphan_temps(rel_path)
            }
        }

        let bind =
            compute_space_binding_blake3(&TestAuthCipher, "bp_acl", "s0", RootDomain::State, true);
        let expect = StateLoadExpectation {
            topology_crc32: 0x8888,
            space_binding_blake3: bind,
            is_local_only: true,
            parent_count: 0,
        };
        let rel = "spaces/acl_tamper.lmnkl";
        let armed = Arc::new(AtomicBool::new(false));
        let store = AclFaultStore {
            inner: MemorySlotStore::new(),
            acl_fail_path: "spaces/acl_tamper.a.lmnkl",
            armed: Arc::clone(&armed),
        };
        let pipe = SealedSlotPipeline::new(
            store,
            TestAuthCipher,
            CounterNonceSource::new(0x8800),
            Box::new(SlotKeyRing::new(make_kek(0x88), None).expect("ring")),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        // Seed both SlotA (seq=1) and SlotB (seq=2), then simulate post-write ACL tampering on SlotA.
        let r1 = pipe
            .save(rel, bind, &make_state(0x8888, 1, true))
            .expect("save seq 1 -> SlotA");
        assert_eq!(r1.slot, SlotId::SlotA);
        let r2 = pipe
            .save(rel, bind, &make_state(0x8888, 2, true))
            .expect("save seq 2 -> SlotB");
        assert_eq!(r2.slot, SlotId::SlotB);
        armed.store(true, Ordering::SeqCst);

        // Even though SlotB is completely valid, SlotA ACL tamper MUST fail closed with
        // SlotSealError::Acl (NEVER falling back to SlotB and NEVER classifying as TransientIo).
        let err = pipe
            .load_with_health(rel, expect)
            .expect_err("ACL tamper on SlotA must fail closed without peer fallback");
        assert_eq!(err, SlotSealError::Acl(AclEnforceError::VerificationFailed));
        assert_eq!(err.recovery_action(), SlotRecoveryAction::TamperOrCorrupt);
        assert_eq!(err.recovery_action().as_str(), "tamper_or_corrupt");

        // Symmetric import_sealed_export: `(Valid, Acl)` and `(Acl, Valid)` MUST both return Acl.
        assert_eq!(
            resolve_import_slot_pair(
                ImportSlotCheck::Exists,
                ImportSlotCheck::Acl(AclEnforceError::VerificationFailed)
            ),
            Err(SlotSealError::Acl(AclEnforceError::VerificationFailed))
        );
        assert_eq!(
            resolve_import_slot_pair(
                ImportSlotCheck::Acl(AclEnforceError::VerificationFailed),
                ImportSlotCheck::Exists
            ),
            Err(SlotSealError::Acl(AclEnforceError::VerificationFailed))
        );
        assert_eq!(
            resolve_import_slot_pair(
                ImportSlotCheck::Exists,
                ImportSlotCheck::TransientIo(std::io::ErrorKind::WouldBlock)
            ),
            Err(SlotSealError::TransientIo(std::io::ErrorKind::WouldBlock))
        );

        // `persistent_release_space` with `(Acl(SlotA), Valid(SlotB seq=2))` deletes ACL-tampered
        // SlotA BEFORE valid SlotB (preserving newest state on mid-release crash).
        pipe.persistent_release_space(rel)
            .expect("persistent_release_space succeeds when SlotA has ACL error");
        armed.store(false, Ordering::SeqCst);
        assert!(
            pipe.load_with_health(rel, expect)
                .expect("post release")
                .is_none()
        );
    }

    #[test]
    fn persistent_release_fails_closed_on_transient_io_without_deleting_newer_slot() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct TransientSlotBStore {
            inner: MemorySlotStore,
            fail_slot_b: Arc<AtomicBool>,
        }
        impl RawSlotStore for TransientSlotBStore {
            fn read_confined_slot(
                &self,
                rel_path: &str,
                max_bytes: u64,
            ) -> Result<Option<Vec<u8>>, StorageError> {
                if self.fail_slot_b.load(Ordering::SeqCst) && rel_path.ends_with(".b.lmnkl") {
                    return Err(StorageError::TransientIo(std::io::ErrorKind::WouldBlock));
                }
                self.inner.read_confined_slot(rel_path, max_bytes)
            }
            fn write_confined_slot_atomic(
                &self,
                rel_path: &str,
                bytes: &[u8],
                owner_only: bool,
            ) -> Result<(), StorageError> {
                self.inner
                    .write_confined_slot_atomic(rel_path, bytes, owner_only)
            }
            fn write_confined_slot_create_new(
                &self,
                rel_path: &str,
                bytes: &[u8],
                owner_only: bool,
            ) -> Result<(), StorageError> {
                self.inner
                    .write_confined_slot_create_new(rel_path, bytes, owner_only)
            }
            fn quarantine_corrupt(&self, rel_path: &str) {
                self.inner.quarantine_corrupt(rel_path);
            }
            fn delete_slot(&self, rel_path: &str) -> Result<(), StorageError> {
                self.inner.delete_slot(rel_path)
            }
            fn sweep_orphan_temps(&self, rel_path: &str) -> Result<usize, StorageError> {
                self.inner.sweep_orphan_temps(rel_path)
            }
        }

        let bind =
            compute_space_binding_blake3(&TestAuthCipher, "bp_rel", "s0", RootDomain::State, true);
        let expect = StateLoadExpectation {
            topology_crc32: 0x9999,
            space_binding_blake3: bind,
            is_local_only: true,
            parent_count: 0,
        };
        let rel = "spaces/rel_io.lmnkl";
        let fail_b = Arc::new(AtomicBool::new(false));
        let pipe = SealedSlotPipeline::new(
            TransientSlotBStore {
                inner: MemorySlotStore::new(),
                fail_slot_b: Arc::clone(&fail_b),
            },
            TestAuthCipher,
            CounterNonceSource::new(0x9900),
            Box::new(SlotKeyRing::new(make_kek(0x99), None).expect("ring")),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        pipe.save(rel, bind, &make_state(0x9999, 1, true))
            .expect("save seq 1 -> SlotA");
        pipe.save(rel, bind, &make_state(0x9999, 2, true))
            .expect("save seq 2 -> SlotB");

        fail_b.store(true, Ordering::SeqCst);
        let err = pipe
            .persistent_release_space(rel)
            .expect_err("transient I/O on SlotB must fail closed before deleting either slot");
        assert_eq!(
            err,
            SlotSealError::TransientIo(std::io::ErrorKind::WouldBlock)
        );

        // Disarming transient I/O confirms SlotB (seq=2) is still intact (no rollback).
        fail_b.store(false, Ordering::SeqCst);
        let (_, health) = pipe
            .load_with_health(rel, expect)
            .expect("reload after transient error")
            .expect("still present");
        assert!(matches!(
            health,
            SlotHealth::Healthy {
                active_slot: SlotId::SlotB,
                save_seq: 2,
                ..
            }
        ));
    }
}
