// name: archive/eval/candle_eval/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared evaluation library for `liminika-candle-eval` harnesses (`#![forbid(unsafe_code)]`).
//!
//! Consolidates fixture parsers, quantitative metrics, exact numeric/formula slot matching,
//! hardware device-memory/RAM telemetry, structured JSON report helpers, 8K+ chunked `F16`/`F32` KV
//! model loaders (`Phi-4-mini Q4_K_M` and `Ministral-3-3B Q4_K`), and the Read-Only frozen
//! EN/JA `GCSO.md` long-context ruler.

#![forbid(unsafe_code)]

use std::ffi::OsStr;
use std::path::{Component, Path, PathBuf};

use liminika_platform_crypto::{AuditedCryptoProvider, OsNonceSource, SigningKeyPair};
use liminika_platform_fs::{
    FsSlotStore, read_secret_seed_into, write_atomic_local_file, write_atomic_secret_seed_checked,
};
use liminika_runtime::{
    IntegrityPolicy, PersistenceMode, SealedSlotPipeline, SlotKek, SlotKeyRing, SlotSealError,
    StorageError, VerifyingPublicKey,
};

/// Shared Read-Only parsers for frozen `archive/fixtures/` suites.
pub mod fixtures;
/// Quantitative scoring, logit divergence, latency stats, and exact numeric/formula slot matcher.
pub mod metrics;
/// Concrete 8K+ chunked `F16`/`F32` KV local LLM backends (`Phi-4-mini` and `Ministral-3-3B`).
pub mod models;
/// Structured JSON report writer using `serde_json::Value`.
pub mod report;
/// Read-Only frozen EN/JA `GCSO.md` long-context slicer and 4-category ruler.
pub mod ruler;
/// Hardware device-memory, process RAM, disk footprint, and model fingerprint telemetry.
pub mod telemetry;

/// Type alias for disk-backed Per-File Slot Seal `.lmnkl` state storage used by evaluation
/// harnesses.
pub type EvalLocalStateStore =
    SealedSlotPipeline<FsSlotStore, AuditedCryptoProvider, OsNonceSource>;

/// Resolves the LiminiKa repository root from `archive/eval/candle_eval` (depth 3).
#[must_use]
pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .expect("archive/eval/candle_eval must reside 3 levels under repository root")
        .to_path_buf()
}

/// Resolves the local model weights directory from an optional `LMNK_MODELS_DIR` value
/// (`None` falls back to `<repo_root>/apps/liminika/models`; explicit empty, blank, non-UTF-8,
/// relative, or `..`-containing values fail closed to match `liminika-kit::environment`).
///
/// # Errors
/// Returns a sanitized error message when `raw_env` is present but empty, blank, non-UTF-8,
/// relative, or contains parent directory traversal (`..`).
pub fn resolve_models_dir_from_raw(
    root: &Path,
    raw_env: Option<&OsStr>,
) -> Result<PathBuf, String> {
    let Some(env_dir) = raw_env else {
        return Ok(root.join("apps/liminika/models"));
    };
    let text = env_dir
        .to_str()
        .ok_or_else(|| "LMNK_MODELS_DIR is not valid UTF-8".to_string())?;
    if text.trim().is_empty() {
        return Err("LMNK_MODELS_DIR must not be empty".to_string());
    }
    let path = Path::new(text);
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err("LMNK_MODELS_DIR must not contain parent traversal".to_string());
    }
    if !path.is_absolute() {
        return Err("LMNK_MODELS_DIR must be an absolute path".to_string());
    }
    Ok(path.to_path_buf())
}

/// Resolves the local model weights directory (`LMNK_MODELS_DIR` env override or
/// `<repo_root>/apps/liminika/models`), failing closed on explicit empty, blank, non-UTF-8,
/// relative, or `..`-containing overrides.
///
/// # Errors
/// Returns an error if `LMNK_MODELS_DIR` is set to an invalid value.
pub fn models_dir(root: &Path) -> Result<PathBuf, String> {
    let env_dir = std::env::var_os("LMNK_MODELS_DIR");
    resolve_models_dir_from_raw(root, env_dir.as_deref())
}

/// Opens a raw disk-backed [`FsSlotStore`] over `platform/{fs,crypto,process}`.
pub fn open_eval_fs_slot_store(root_dir: &Path) -> Result<FsSlotStore, StorageError> {
    #[cfg(windows)]
    {
        Ok(FsSlotStore::new(
            root_dir.to_path_buf(),
            Box::new(OsNonceSource),
            Box::new(liminika_platform_process::WindowsSystem32AclEnforcer::new()),
        ))
    }
    #[cfg(not(windows))]
    {
        Ok(FsSlotStore::new(
            root_dir.to_path_buf(),
            Box::new(OsNonceSource),
        ))
    }
}

/// Opens a disk-backed Per-File Slot Seal `.lmnkl` [`EvalLocalStateStore`] over
/// `platform/{fs,crypto,process}`.
pub fn open_eval_local_state_store(
    root_dir: &Path,
    policy: IntegrityPolicy,
    signer: Option<SigningKeyPair>,
) -> Result<EvalLocalStateStore, SlotSealError> {
    let raw_store = open_eval_fs_slot_store(root_dir).map_err(SlotSealError::from)?;
    let mut eval_kek_raw =
        liminika_platform_crypto::compute_blake3_bytes(b"LMNK-EVAL-PRIMARY-KEK\0");
    let primary = SlotKek::from_bytes_zeroizing(&mut eval_kek_raw)?;
    let ring = SlotKeyRing::new(primary, None)?;
    let mut store = SealedSlotPipeline::new(
        raw_store,
        AuditedCryptoProvider::new(),
        OsNonceSource::new(),
        Box::new(ring),
        PersistenceMode::Persistent,
        policy,
    );
    if let Some(sk) = signer {
        store = store.with_signing_key(Box::new(sk));
    }
    Ok(store)
}

/// Writes a 32-byte raw Ed25519 signing seed to `path` atomically with owner-only permissions.
pub fn save_signing_key_file(kp: &SigningKeyPair, path: &Path) -> Result<(), String> {
    #[cfg(windows)]
    let acl = liminika_platform_process::WindowsSystem32AclEnforcer::new();
    kp.save_via(|seed| {
        #[cfg(windows)]
        {
            write_atomic_secret_seed_checked(path, seed, true, &OsNonceSource, &acl)
                .map_err(|e| format!("save signing key: {e}"))
        }
        #[cfg(not(windows))]
        {
            write_atomic_secret_seed_checked(path, seed, true, &OsNonceSource)
                .map_err(|e| format!("save signing key: {e}"))
        }
    })
}

/// Loads a 32-byte raw Ed25519 signing seed from `path` with deterministic scrubbing.
pub fn load_signing_key_file(path: &Path) -> Result<SigningKeyPair, String> {
    let mut raw = Vec::new();
    #[cfg(windows)]
    {
        let acl = liminika_platform_process::WindowsSystem32AclEnforcer::new();
        read_secret_seed_into(path, 32, &mut raw, &acl)
            .map_err(|e| format!("load signing key: {e}"))?;
    }
    #[cfg(not(windows))]
    {
        read_secret_seed_into(path, 32, &mut raw).map_err(|e| format!("load signing key: {e}"))?;
    }
    let mut seed = [0u8; 32];
    if raw.len() != 32 {
        liminika_runtime::scrub_vec_capacity(&mut raw);
        return Err("signing key must be 32 bytes".to_string());
    }
    seed.copy_from_slice(&raw);
    liminika_runtime::scrub_vec_capacity(&mut raw);
    let kp_res = SigningKeyPair::from_seed_zeroizing(&mut seed);
    kp_res.map_err(|e| format!("invalid signing key: {e}"))
}

/// Writes a 32-byte raw Ed25519 verifying public key to `path`.
pub fn save_verifying_key_file(vk: VerifyingPublicKey, path: &Path) -> Result<(), String> {
    write_atomic_local_file(path, vk.as_slice(), true, &OsNonceSource)
        .map_err(|e| format!("save verifying key: {e}"))
}

/// Loads a 32-byte raw Ed25519 verifying public key from `path`.
pub fn load_verifying_key_file(path: &Path) -> Result<VerifyingPublicKey, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("load verifying key: {e}"))?;
    let arr: [u8; 32] = bytes
        .try_into()
        .map_err(|_| "verifying key must be 32 bytes".to_string())?;
    VerifyingPublicKey::from_bytes_with_port(arr, &AuditedCryptoProvider::new())
        .map_err(|e| format!("invalid verifying key: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_models_dir_fails_closed_on_empty_blank_relative_or_parent_traversal() {
        let root = repo_root();
        assert_eq!(
            resolve_models_dir_from_raw(&root, None).expect("default fallback"),
            root.join("apps/liminika/models")
        );
        assert!(resolve_models_dir_from_raw(&root, Some(OsStr::new(""))).is_err());
        assert!(resolve_models_dir_from_raw(&root, Some(OsStr::new("   "))).is_err());
        assert!(resolve_models_dir_from_raw(&root, Some(OsStr::new("relative/models"))).is_err());
        let parent_abs = root.join("sub").join("..").join("models");
        assert!(resolve_models_dir_from_raw(&root, Some(parent_abs.as_os_str())).is_err());
        let valid_abs = root.join("apps/liminika/models");
        assert_eq!(
            resolve_models_dir_from_raw(&root, Some(valid_abs.as_os_str())).expect("valid abs"),
            valid_abs
        );
    }
}
