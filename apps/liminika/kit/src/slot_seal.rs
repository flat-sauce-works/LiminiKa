// name: apps/liminika/kit/src/slot_seal.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Per-File Slot Seal (`<stem>.a.lmnkl` / `<stem>.b.lmnkl`) generic port wiring
//! (`open_sealed_pipeline_with_ports`, WASM-compatible) and physical `native` convenience
//! wrappers (`open_fs_slot_store`, `open_sealed_pipeline`) over `platform/{fs,crypto,process}`
//! (`0 std::fs`, `0 unsafe`).

#[cfg(feature = "native")]
use std::path::Path;

#[cfg(feature = "native")]
use liminika_platform_crypto::{AuditedCryptoProvider, OsNonceSource};
#[cfg(feature = "native")]
use liminika_platform_fs::{FsSlotStore, validate_local_output_path};
#[cfg(all(feature = "native", windows))]
use liminika_platform_process::WindowsSystem32AclEnforcer;
use liminika_runtime::{
    AeadCipherPort, DigestPort, IntegrityPolicy, PersistenceMode, RawSlotStore, SealedSlotPipeline,
    SignatureVerifierPort, SlotKeyRing, TempNonceSource,
};

#[cfg(feature = "native")]
use crate::error::KitError;

/// Concrete `R2` Per-File Slot Seal pipeline wired over `platform/{fs,crypto,process}`
/// (`feature = "native"`).
#[cfg(feature = "native")]
pub type PhysicalSlotSealPipeline =
    SealedSlotPipeline<FsSlotStore, AuditedCryptoProvider, OsNonceSource>;

/// Opens a port-generic [`SealedSlotPipeline`] over any [`RawSlotStore`], cryptographic port
/// bundle, and [`TempNonceSource`] (`0` OS I/O, WASM-compatible).
#[must_use]
pub fn open_sealed_pipeline_with_ports<S, C, N>(
    store: S,
    crypto: C,
    nonce_source: N,
    key_ring: SlotKeyRing,
    mode: PersistenceMode,
    integrity_policy: IntegrityPolicy,
) -> SealedSlotPipeline<S, C, N>
where
    S: RawSlotStore,
    C: DigestPort + AeadCipherPort + SignatureVerifierPort,
    N: TempNonceSource,
{
    SealedSlotPipeline::new(
        store,
        crypto,
        nonce_source,
        Box::new(key_ring),
        mode,
        integrity_policy,
    )
}

/// Opens a confined [`FsSlotStore`] rooted at `state_root` with `OsNonceSource` and (on Windows)
/// mandatory `WindowsSystem32AclEnforcer` (`feature = "native"`).
///
/// # Errors
/// Returns [`KitError::PathGuard`] if `state_root` is empty or fails path-guard checks.
#[cfg(feature = "native")]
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
/// and `integrity_policy` (`feature = "native"`).
///
/// # Errors
/// Returns [`KitError::PathGuard`] if `state_root` fails path-guard validation.
#[cfg(feature = "native")]
pub fn open_sealed_pipeline(
    state_root: &Path,
    key_ring: SlotKeyRing,
    mode: PersistenceMode,
    integrity_policy: IntegrityPolicy,
) -> Result<PhysicalSlotSealPipeline, KitError> {
    let store = open_fs_slot_store(state_root)?;
    Ok(open_sealed_pipeline_with_ports(
        store,
        AuditedCryptoProvider,
        OsNonceSource::new(),
        key_ring,
        mode,
        integrity_policy,
    ))
}
