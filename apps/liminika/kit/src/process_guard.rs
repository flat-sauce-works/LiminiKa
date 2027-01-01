// name: apps/liminika/kit/src/process_guard.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Three-OS Drop-safe [`VerifiedChildGuard`] lifecycle facade over `liminika-platform-process`
//! (`feature = "process"`, `0 std::process` in `liminika-kit`, `0` LLM dependencies, `0 unsafe`).

use std::path::Path;

use liminika_platform_process::{VerifiedChild, VerifiedProcessLauncher};
use liminika_runtime::{Clearance, Commit, JunctionMatchInfo, VerifiedLaunchPermit};

use crate::error::KitError;

/// RAII cleanup guard wrapping a verified non-shell [`VerifiedChild`] so child processes are
/// deterministically terminated and reaped on explicit stop or unwind/drop across Windows, Linux,
/// and macOS (`0 std::process` in `liminika-kit`).
#[derive(Debug)]
pub struct VerifiedChildGuard {
    child: Option<VerifiedChild>,
}

impl VerifiedChildGuard {
    /// Wraps an already-spawned [`VerifiedChild`] in a Drop-safe cleanup guard.
    #[inline]
    #[must_use]
    pub const fn from_child(child: VerifiedChild) -> Self {
        Self { child: Some(child) }
    }

    /// Returns the OS process identifier while the child has not yet been reaped.
    #[inline]
    #[must_use]
    pub fn id(&self) -> Option<u32> {
        self.child.as_ref().map(VerifiedChild::id)
    }

    /// Polls child exit status without blocking, marking the guard reaped once exited.
    ///
    /// # Errors
    /// Returns [`KitError::Process`] on OS status-query failure.
    pub fn try_wait_code(&mut self) -> Result<Option<i32>, KitError> {
        let Some(child) = self.child.as_mut() else {
            return Ok(None);
        };
        let status = child.try_wait_code()?;
        if status.is_some() {
            self.child = None;
        }
        Ok(status)
    }

    /// Blocks until the child exits, reaps it, and returns its exit code (`-1` on signal).
    ///
    /// # Errors
    /// Returns [`KitError::Process`] if waiting fails or the child was already reaped.
    pub fn wait_code(&mut self) -> Result<i32, KitError> {
        let Some(mut child) = self.child.take() else {
            return Err(KitError::Process(
                liminika_runtime::ProcessError::SpawnFailed(std::io::ErrorKind::InvalidInput),
            ));
        };
        child.wait_code().map_err(KitError::Process)
    }

    /// Idempotently terminates and reaps the child process if still active.
    ///
    /// # Errors
    /// Returns [`KitError::Process`] if OS reap fails.
    pub fn terminate_and_wait(&mut self) -> Result<(), KitError> {
        let Some(mut child) = self.child.take() else {
            return Ok(());
        };
        child.kill_and_wait().map_err(KitError::Process)
    }
}

impl Drop for VerifiedChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill_and_wait();
        }
    }
}

/// Mints a single-use [`VerifiedLaunchPermit`] strictly by consuming an authentic caller-provided
/// `Lv.1` [`Clearance<Commit, JunctionMatchInfo>`] (rejecting untrusted, ephemeral, or zero
/// `topology_crc32` clearances fail-closed; `feature = "native"`, `0` LLM deps).
///
/// # Errors
/// Returns [`KitError::Process`] (`InvalidPermit`) when clearance validation fails.
pub fn mint_verified_launch_permit(
    clearance: Clearance<Commit, JunctionMatchInfo>,
    topology_crc32: u32,
    epoch_id: u32,
) -> Result<VerifiedLaunchPermit, KitError> {
    Ok(VerifiedLaunchPermit::from_commit_clearance(
        clearance,
        topology_crc32,
        epoch_id,
    )?)
}

/// Spawns a verified non-shell local executable strictly by consuming an authentic caller-provided
/// `Lv.1` [`Clearance<Commit, JunctionMatchInfo>`] and wraps it in a Drop-safe
/// [`VerifiedChildGuard`] (`feature = "native"`, `0` LLM deps, `0 std::process` in `kit/src/`).
///
/// # Errors
/// Returns [`KitError::Process`] on invalid clearance, disallowed path/symlink, or spawn failure.
pub fn spawn_guarded_verified_process(
    clearance: Clearance<Commit, JunctionMatchInfo>,
    topology_crc32: u32,
    epoch_id: u32,
    executable: &Path,
    args: &[&str],
) -> Result<VerifiedChildGuard, KitError> {
    let permit = mint_verified_launch_permit(clearance, topology_crc32, epoch_id)?;
    let child = VerifiedProcessLauncher::new().spawn_verified_child(permit, executable, args)?;
    Ok(VerifiedChildGuard::from_child(child))
}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<VerifiedChildGuard>();
};
