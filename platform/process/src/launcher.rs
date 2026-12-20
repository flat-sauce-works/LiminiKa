// name: platform/process/src/launcher.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Verified non-shell child-process launcher consuming [`liminika_codec::VerifiedLaunchPermit`].

use std::path::Path;
use std::process::{Child, Command, Stdio};

use liminika_codec::{ProcessError, VerifiedLaunchPermit};

use crate::acl::validate_executable_path;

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
