// name: apps/liminika/kit/src/gateway/bearer_file.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Separated owner-only Bearer credential file load and OS-CSPRNG generation facades
//! (`feature = "native"`, `0 std::fs` in `liminika-kit`, `0` new `declassify` calls, `EA-04`
//! full-capacity memory scrubbing).
//!
//! Loading an existing credential file and generating a new CSPRNG credential file are
//! intentionally distinct operations so callers never silently create credentials when expecting
//! an existing secret or overwrite credentials without explicit `force`.

use std::path::Path;

use liminika_platform_crypto::OsNonceSource;
use liminika_platform_fs::{
    are_distinct_output_paths, ensure_local_output_creatable, parent_dir_for_save,
    read_secret_seed_into, reject_deepest_existing_ancestor_reparse, reject_symlink_or_reparse_at,
    validate_local_output_path, write_atomic_secret_seed_checked,
};
#[cfg(windows)]
use liminika_platform_process::WindowsSystem32AclEnforcer;
use liminika_runtime::{IntegrityError, TempNonceSource as _, scrub_bytes, scrub_vec_capacity};

use crate::error::KitError;
use crate::gateway::security::ConfinedBearerToken;

/// Exact ASCII byte length of a freshly generated 256-bit OS-CSPRNG hex Bearer secret (`64` bytes).
pub const GENERATED_BEARER_SECRET_BYTES: usize = 64;

/// Hard maximum file size accepted when loading an existing Bearer credential file (`512` bytes).
pub const MAX_BEARER_FILE_BYTES: u64 = 512;

struct ScrubVecGuard(Vec<u8>);

impl Drop for ScrubVecGuard {
    fn drop(&mut self) {
        scrub_vec_capacity(&mut self.0);
    }
}

struct ScrubArray32Guard([u8; 32]);

impl Drop for ScrubArray32Guard {
    fn drop(&mut self) {
        scrub_bytes(&mut self.0);
    }
}

/// Loads an existing owner-only regular Bearer credential file from `path` into a Move-only
/// `EA-04` [`ConfinedBearerToken`].
///
/// Rejects missing files (`KitError::Io(NotFound)`), symlinks/reparse points, non-regular files,
/// overly permissive permissions (Unix non-`0o600` / Windows non-owner-only ACL), oversized files,
/// empty content, and non-visible-ASCII bytes. Tolerates at most one trailing `\n` or `\r\n`.
///
/// # Errors
/// Returns [`KitError`] fail-closed while scrubbing all temporary buffers across full capacity.
pub fn load_owner_only_bearer_file(path: &Path) -> Result<ConfinedBearerToken, KitError> {
    let mut raw = ScrubVecGuard(Vec::new());
    #[cfg(windows)]
    let read_res = {
        let acl_enforcer = WindowsSystem32AclEnforcer::new();
        read_secret_seed_into(path, MAX_BEARER_FILE_BYTES, &mut raw.0, &acl_enforcer)
    };
    #[cfg(not(windows))]
    let read_res = read_secret_seed_into(path, MAX_BEARER_FILE_BYTES, &mut raw.0);

    if let Err(err) = read_res {
        return Err(KitError::from_local_storage(err));
    }

    // Permit at most one trailing LF or CRLF on operator-maintained credential files while still
    // rejecting internal whitespace, extra lines, or control characters in `from_bytes`.
    if raw.0.last() == Some(&b'\n') {
        raw.0.pop();
        if raw.0.last() == Some(&b'\r') {
            raw.0.pop();
        }
    }

    let owned = std::mem::take(&mut raw.0);
    ConfinedBearerToken::from_bytes(owned).map_err(KitError::Gateway)
}

/// Generates a fresh 256-bit OS-CSPRNG Bearer secret (`64` lowercase ASCII hex bytes), atomically
/// persists it to `path` with owner-only ACL enforcement, and returns it as a Move-only `EA-04`
/// [`ConfinedBearerToken`].
///
/// Refuses to overwrite an existing file unless `force == true` (`KitError::AlreadyExists`),
/// unconditionally rejects symlinks/reparse points and directories, and scrubs every intermediate
/// buffer across full capacity on both success and failure (`0` secret bytes emitted).
///
/// # Errors
/// Returns [`KitError`] on path guard violation, existing target without `force`, OS RNG failure,
/// ACL enforcement error, or atomic write error.
pub fn generate_owner_only_bearer_file(
    path: &Path,
    force: bool,
) -> Result<ConfinedBearerToken, KitError> {
    validate_local_output_path(path)?;
    ensure_local_output_creatable(path, force)?;

    let nonce_src = OsNonceSource::new();
    let entropy = ScrubArray32Guard(
        nonce_src
            .next_random_32()
            .map_err(|_| KitError::Integrity(IntegrityError::RngFailed))?,
    );

    let mut secret_bytes = ScrubVecGuard(Vec::with_capacity(GENERATED_BEARER_SECRET_BYTES));
    encode_hex_lowercase_into(&entropy.0, &mut secret_bytes.0);
    drop(entropy);

    #[cfg(windows)]
    let write_res = {
        let acl_enforcer = WindowsSystem32AclEnforcer::new();
        write_atomic_secret_seed_checked(path, &secret_bytes.0, force, &nonce_src, &acl_enforcer)
    };
    #[cfg(not(windows))]
    let write_res = write_atomic_secret_seed_checked(path, &secret_bytes.0, force, &nonce_src);

    if let Err(err) = write_res {
        return Err(KitError::from_local_storage(err));
    }

    let owned = std::mem::take(&mut secret_bytes.0);
    ConfinedBearerToken::from_bytes(owned).map_err(KitError::Gateway)
}

/// Verifies that two local credential/output paths pass Track B path-guard & ancestor-reparse
/// validation and resolve to distinct file identities (preventing e.g. a telemetry log path from
/// aliasing a Bearer credential file or writing a credential before a bad log path is rejected).
///
/// # Errors
/// Returns [`KitError::DistinctPathsRequired`], [`KitError::PathGuard`], or [`KitError::Io`].
pub fn ensure_distinct_service_paths(a: &Path, b: &Path) -> Result<(), KitError> {
    validate_local_output_path(a)?;
    validate_local_output_path(b)?;
    reject_deepest_existing_ancestor_reparse(parent_dir_for_save(a))?;
    reject_deepest_existing_ancestor_reparse(parent_dir_for_save(b))?;
    // AUD-17: Reject leaf symlinks/reparse points BEFORE canonicalization/distinctness checks so
    // symlink targets always surface `KitError::PathGuard` (exit 3) rather than `DistinctPathsRequired` (exit 2).
    reject_symlink_or_reparse_at(a, 0)?;
    reject_symlink_or_reparse_at(b, 0)?;
    ensure_local_output_creatable(b, true)?;
    if !are_distinct_output_paths(a, b)? {
        return Err(KitError::DistinctPathsRequired);
    }
    Ok(())
}

fn encode_hex_lowercase_into(src: &[u8; 32], dst: &mut Vec<u8>) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &byte in src {
        dst.push(HEX[usize::from(byte >> 4)]);
        dst.push(HEX[usize::from(byte & 0x0F)]);
    }
}
