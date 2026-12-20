// name: platform/process/src/launcher.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Verified non-shell child-process launcher consuming [`liminika_codec::VerifiedLaunchPermit`].

use std::path::Path;
use std::process::{Child, Command, Stdio};

use liminika_codec::{ProcessError, VerifiedLaunchPermit};

use crate::acl::validate_executable_path;

/// Opaque handle to a verified non-shell child process spawned via
/// [`VerifiedProcessLauncher::spawn_verified_child`].
///
/// Wraps [`Child`] so higher `R2` application shells (`liminika-kit`) can manage verified child
/// lifecycles without importing `std::process` directly under Axiom `EA-01`.
#[derive(Debug)]
pub struct VerifiedChild {
    inner: Child,
}

impl VerifiedChild {
    /// Returns the OS-assigned process identifier for this verified child.
    #[must_use]
    pub fn id(&self) -> u32 {
        self.inner.id()
    }

    /// Checks whether the child has exited without blocking.
    ///
    /// Returns `Ok(Some(code))` when exited (with `code = -1` if terminated by signal),
    /// `Ok(None)` while still running, or [`ProcessError::SpawnFailed`] on OS query failure.
    ///
    /// # Errors
    /// Returns [`ProcessError::SpawnFailed`] if the OS status query fails.
    pub fn try_wait_code(&mut self) -> Result<Option<i32>, ProcessError> {
        self.inner
            .try_wait()
            .map(|opt| opt.map(|status| status.code().unwrap_or(-1)))
            .map_err(|e| ProcessError::SpawnFailed(e.kind()))
    }

    /// Blocks until the verified child exits and returns its exit code (`-1` on signal).
    ///
    /// # Errors
    /// Returns [`ProcessError::SpawnFailed`] if waiting fails at the OS boundary.
    pub fn wait_code(&mut self) -> Result<i32, ProcessError> {
        self.inner
            .wait()
            .map(|status| status.code().unwrap_or(-1))
            .map_err(|e| ProcessError::SpawnFailed(e.kind()))
    }

    /// Terminates the verified child process and reaps it.
    ///
    /// # Errors
    /// Returns [`ProcessError::SpawnFailed`] if termination fails at the OS boundary.
    pub fn kill_and_wait(&mut self) -> Result<(), ProcessError> {
        let _ = self.inner.kill();
        self.inner
            .wait()
            .map(|_| ())
            .map_err(|e| ProcessError::SpawnFailed(e.kind()))
    }
}

/// Verified child-process launcher that refuses shell invocation and requires a single-use
/// [`VerifiedLaunchPermit`] on every spawn.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedProcessLauncher;

impl VerifiedProcessLauncher {
    /// Constructs a [`VerifiedProcessLauncher`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Spawns `executable` directly (no shell) with `args` after consuming `permit`, returning an
    /// opaque [`VerifiedChild`] handle (`0 std::process` required in callers).
    ///
    /// # Errors
    /// Returns [`ProcessError::InvalidPermit`] on invalid permit/path or [`ProcessError::SpawnFailed`]
    /// if OS process creation fails.
    pub fn spawn_verified_child(
        &self,
        permit: VerifiedLaunchPermit,
        executable: &Path,
        args: &[&str],
    ) -> Result<VerifiedChild, ProcessError> {
        self.spawn_verified(permit, executable, args)
            .map(|inner| VerifiedChild { inner })
    }

    /// Spawns `executable` directly (no shell) with `args` after consuming `permit`.
    ///
    /// Rejects non-absolute paths, empty paths, `..` traversal, symlink/reparse components,
    /// non-regular executables, and zero `topology_crc32` permits fail-closed, and clears the
    /// inherited parent environment (re-injecting strictly `SystemRoot` / `WINDIR` on Windows).
    ///
    /// # Errors
    /// Returns [`ProcessError::InvalidPermit`] on invalid permit/path or [`ProcessError::SpawnFailed`]
    /// if OS process creation fails.
    pub fn spawn_verified(
        &self,
        permit: VerifiedLaunchPermit,
        executable: &Path,
        args: &[&str],
    ) -> Result<Child, ProcessError> {
        if permit.topology_crc32() == 0 {
            return Err(ProcessError::InvalidPermit);
        }
        validate_executable_path(executable)?;

        let mut cmd = Command::new(executable);
        cmd.env_clear();
        #[cfg(windows)]
        {
            for (key, val) in crate::acl::windows_minimal_bootstrap_env() {
                cmd.env(key, val);
            }
        }
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| ProcessError::SpawnFailed(e.kind()))
    }
}
