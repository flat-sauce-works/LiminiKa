// name: platform/process/src/launcher.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Verified non-shell child-process launcher consuming [`liminika_runtime::VerifiedLaunchPermit`].

use std::path::Path;
use std::process::{Child, Command, Stdio};

use liminika_runtime::{ProcessError, VerifiedLaunchPermit};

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
    /// Rejects non-absolute executable paths, empty paths, and zero `topology_crc32` permits
    /// fail-closed.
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
        if permit.topology_crc32() == 0
            || executable.as_os_str().is_empty()
            || !executable.is_absolute()
        {
            return Err(ProcessError::InvalidPermit);
        }
        Command::new(executable)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| ProcessError::SpawnFailed(e.kind()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launcher_rejects_zero_crc_or_relative_executable_fail_closed() {
        let launcher = VerifiedProcessLauncher::new();
        assert_eq!(
            launcher
                .spawn_verified(VerifiedLaunchPermit::new(0, 1), Path::new("/bin/true"), &[])
                .unwrap_err(),
            ProcessError::InvalidPermit
        );
        assert_eq!(
            launcher
                .spawn_verified(
                    VerifiedLaunchPermit::new(0x1234, 1),
                    Path::new("relative_bin"),
                    &[]
                )
                .unwrap_err(),
            ProcessError::InvalidPermit
        );
    }
}
