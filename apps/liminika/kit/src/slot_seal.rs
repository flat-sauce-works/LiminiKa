// name: apps/liminika/kit/src/slot_seal.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Facade 2: Per-File Slot Seal (`<stem>.a.lmnkl` / `<stem>.b.lmnkl`) physical pipeline wiring
//! (`open`, read-only `inspect_slot_health`, explicit `N + 1` `heal`, crash-resumable `rotate_kek`,
//! Recovery-only `export`/`import`, and 4-file `persistent_release_slot`) with `0 std::fs` and
//! `0 unsafe`.

use std::path::Path;

use liminika_platform_crypto::{AuditedCryptoProvider, OsNonceSource};
use liminika_platform_fs::{FsSlotStore, validate_local_output_path};
#[cfg(windows)]
use liminika_platform_process::WindowsSystem32AclEnforcer;
use liminika_runtime::{
    DormantSpaceState, HumanExportWitness, IntegrityPolicy, KeyProvider, PersistenceMode,
    SaveReceipt, SealedExportLease, SealedSlotPipeline, SlotHealth, SlotId, SlotKeyRing,
    StateLoadExpectation,
};

use crate::error::KitError;

/// Concrete `R2` Per-File Slot Seal pipeline wired over `platform/{fs,crypto,process}`.
pub type PhysicalSlotSealPipeline =
    SealedSlotPipeline<FsSlotStore, AuditedCryptoProvider, OsNonceSource>;

/// Opens a confined [`FsSlotStore`] rooted at `state_root` with `OsNonceSource` and (on Windows)
/// mandatory `WindowsSystem32AclEnforcer`.
///
/// # Errors
/// Returns [`KitError::PathGuard`] if `state_root` is empty or fails path-guard checks.
pub fn open_fs_slot_store(state_root: &Path) -> Result<FsSlotStore, KitError> {
    validate_local_output_path(state_root)?;
    #[cfg(windows)]
    {
        Ok(FsSlotStore::new(
            state_root.to_path_buf(),
            Box::new(OsNonceSource::new()),
            Box::new(WindowsSystem32AclEnforcer::new()),
        ))
    }
    #[cfg(not(windows))]
    {
        Ok(FsSlotStore::new(
            state_root.to_path_buf(),
            Box::new(OsNonceSource::new()),
        ))
    }
}

/// Opens a concrete [`PhysicalSlotSealPipeline`] rooted at `state_root` using `key_ring`, `mode`,
/// and `integrity_policy`.
///
/// # Errors
/// Returns [`KitError::PathGuard`] if `state_root` fails path-guard validation.
pub fn open_sealed_pipeline(
    state_root: &Path,
    key_ring: SlotKeyRing,
    mode: PersistenceMode,
    integrity_policy: IntegrityPolicy,
) -> Result<PhysicalSlotSealPipeline, KitError> {
    let store = open_fs_slot_store(state_root)?;
    Ok(SealedSlotPipeline::new(
        store,
        AuditedCryptoProvider,
        OsNonceSource::new(),
        Box::new(key_ring),
        mode,
        integrity_policy,
    ))
}

/// Strictly read-only 25-state A/B slot inspection (`0` disk writes even when a peer slot is
/// corrupt).
///
/// # Errors
/// Returns [`KitError::SlotSeal`] on transient I/O, unwrap failure, rollback, structural
/// corruption of both slots, or semantic expectation mismatch.
pub fn inspect_slot_health(
    pipeline: &PhysicalSlotSealPipeline,
    rel_path: &str,
    expect: StateLoadExpectation,
) -> Result<Option<(DormantSpaceState, SlotHealth)>, KitError> {
    Ok(pipeline.load_with_health(rel_path, expect)?)
}

/// Explicitly heals a confirmed degraded peer slot by re-sealing the healthy state into the
/// corrupt peer slot with `save_seq = N + 1` (refused on Recovery-only boot).
///
/// # Errors
/// Returns [`KitError::SlotSeal`] if healing is disallowed, unnecessary, or fails verification.
pub fn heal_degraded_slot(
    pipeline: &PhysicalSlotSealPipeline,
    rel_path: &str,
    expect: StateLoadExpectation,
) -> Result<SaveReceipt, KitError> {
    Ok(pipeline.heal_degraded_slot(rel_path, expect)?)
}

/// Explicitly quarantines one confirmed corrupt physical slot (`<stem>.{a,b}.lmnkl.corrupt`).
///
/// # Errors
/// Returns [`KitError::SlotSeal`] in ephemeral mode or on invalid locator/slot.
pub fn quarantine_corrupt_slot(
    pipeline: &PhysicalSlotSealPipeline,
    rel_path: &str,
    slot: SlotId,
) -> Result<(), KitError> {
    Ok(pipeline.quarantine_corrupt_slot(rel_path, slot)?)
}

/// Executes crash-resumable 2-slot KEK rotation from `old_keys` to `new_keys`.
///
/// # Errors
/// Returns [`KitError::SlotSeal`] if `new_keys` lacks a Primary KEK or verification fails.
pub fn rotate_slot_kek(
    pipeline: &PhysicalSlotSealPipeline,
    rel_path: &str,
    expect: StateLoadExpectation,
    old_keys: &dyn KeyProvider,
    new_keys: &dyn KeyProvider,
) -> Result<SaveReceipt, KitError> {
    Ok(pipeline.rotate_kek(rel_path, expect, old_keys, new_keys)?)
}

/// Atomically replaces the active [`SlotKeyRing`] on `pipeline` via shared reference (`&self`,
/// safe across `Arc<PhysicalSlotSealPipeline>`) while preserving monotonic `high_water_save_seq`
/// anti-rollback state and immediately zero-scrubbing the replaced key ring on drop.
///
/// # Errors
/// Returns [`KitError::SlotSeal`] if the pipeline's internal serialization lock was poisoned.
pub fn replace_slot_keys(
    pipeline: &PhysicalSlotSealPipeline,
    new_keys: SlotKeyRing,
) -> Result<(), KitError> {
    Ok(pipeline.replace_keys(new_keys)?)
}

/// Consumes an affine [`HumanExportWitness`] to mint a Recovery-only [`SealedExportLease`]
/// (`KeyWrap[0]` stripped, `slot_id = Export`).
///
/// # Errors
/// Returns [`KitError::SlotSeal`] if no Recovery KEK is configured or slot authentication fails.
pub fn export_sealed_slot(
    pipeline: &PhysicalSlotSealPipeline,
    witness: HumanExportWitness,
    rel_path: &str,
    expect: StateLoadExpectation,
) -> Result<SealedExportLease, KitError> {
    Ok(pipeline.export_sealed_capsule(witness, rel_path, expect)?)
}

/// Authenticates a Recovery-only export capsule and imports it into a fresh `.a.lmnkl` slot
/// (failing closed with `AlreadyExists` if either `.a.lmnkl` or `.b.lmnkl` exists).
///
/// # Errors
/// Returns [`KitError::SlotSeal`] on chimera conflict, missing keys, or authentication failure.
pub fn import_sealed_slot(
    pipeline: &PhysicalSlotSealPipeline,
    rel_path: &str,
    capsule_bytes: &[u8],
    expect: StateLoadExpectation,
) -> Result<SaveReceipt, KitError> {
    Ok(pipeline.import_sealed_export(rel_path, capsule_bytes, expect)?)
}

/// Permanently sweeps strictly matching orphan temp files and deletes all 4 physical files for
/// `rel_path` (`.corrupt` siblings, then older/corrupt slot before newer slot).
///
/// # Errors
/// Returns [`KitError::SlotSeal`] on path-guard or OS deletion failure.
pub fn persistent_release_slot(
    pipeline: &PhysicalSlotSealPipeline,
    rel_path: &str,
) -> Result<(), KitError> {
    Ok(pipeline.persistent_release_space(rel_path)?)
}
