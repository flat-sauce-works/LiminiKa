// name: apps/liminika/kit/src/slot_seal.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Facade 2: Per-File Slot Seal (`<stem>.a.lmnkl` / `<stem>.b.lmnkl`) physical pipeline wiring
//! (`open_fs_slot_store`, `open_sealed_pipeline`) over `platform/{fs,crypto,process}` with
//! `0 std::fs` and `0 unsafe`. Callers invoke health inspection, `N + 1` heal, quarantine, KEK
//! rotation, in-place key replacement, Recovery-only export/import, and 4-file persistent release
//! directly on [`PhysicalSlotSealPipeline`].

use std::path::Path;

use liminika_platform_crypto::{AuditedCryptoProvider, OsNonceSource};
use liminika_platform_fs::{FsSlotStore, validate_local_output_path};
#[cfg(windows)]
use liminika_platform_process::WindowsSystem32AclEnforcer;
use liminika_runtime::{IntegrityPolicy, PersistenceMode, SealedSlotPipeline, SlotKeyRing};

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
