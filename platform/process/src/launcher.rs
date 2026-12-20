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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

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

        let dir = std::env::temp_dir().join(format!("lmnk_launcher_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        // Directory is not a regular executable file.
        assert_eq!(
            launcher
                .spawn_verified(VerifiedLaunchPermit::new(0x1234, 1), &dir, &[])
                .unwrap_err(),
            ProcessError::InvalidPermit
        );

        // Parent traversal (`..`) is rejected fail-closed.
        let with_parent = dir.join("sub").join("..").join("bin");
        assert_eq!(
            launcher
                .spawn_verified(VerifiedLaunchPermit::new(0x1234, 1), &with_parent, &[])
                .unwrap_err(),
            ProcessError::InvalidPermit
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(not(windows))]
    fn resolve_verified_unix_test_binary() -> (PathBuf, &'static [&'static str]) {
        // Select a non-symlink OS binary so Ubuntu 25.10+/26.04 rust-coreutils (where
        // `/usr/bin/true` is a leaf symlink) does not trip the production leaf-symlink guard.
        const CANDIDATES: &[(&str, &[&str])] = &[
            ("/usr/bin/true", &[]),
            ("/bin/true", &[]),
            ("/usr/bin/env", &[]),
            ("/usr/bin/bash", &["--version"]),
            ("/bin/bash", &["--version"]),
            ("/usr/bin/sed", &["--version"]),
            ("/usr/bin/grep", &["--version"]),
            ("/usr/bin/dash", &["-c", "exit 0"]),
        ];
        for &(raw_path, args) in CANDIDATES {
            let path = Path::new(raw_path);
            if validate_executable_path(path).is_ok() {
                return (path.to_path_buf(), args);
            }
        }
        if let Ok(canon) = std::fs::canonicalize("/bin/sh")
            && validate_executable_path(&canon).is_ok()
        {
            return (canon, &["-c", "exit 0"]);
        }
        panic!("no non-symlink OS test binary found for launcher verification");
    }

    #[test]
    fn launcher_spawns_verified_binary_with_cleared_environment() {
        let launcher = VerifiedProcessLauncher::new();
        #[cfg(windows)]
        let (exe, args): (PathBuf, &[&str]) = (
            crate::acl::resolve_system32_tool("whoami.exe").expect("resolve whoami"),
            &["/user", "/nh"],
        );
        #[cfg(not(windows))]
        let (exe, args): (PathBuf, &[&str]) = resolve_verified_unix_test_binary();

        // Ensure an inherited environment variable does not prevent spawn or leak into child.
        // We verify exit status directly; on Windows we also spawn cmd.exe /C to assert PATH/TEMP
        // are absent from the child environment.
        let mut child = launcher
            .spawn_verified(VerifiedLaunchPermit::new(0xABCD_1234, 1), &exe, args)
            .expect("verified spawn must succeed with cleared env");
        let status = child.wait().expect("wait child");
        assert!(status.success());

        #[cfg(unix)]
        {
            // Negative control: a leaf symlink targeting the verified binary must still be
            // rejected fail-closed with InvalidPermit.
            let dir =
                std::env::temp_dir().join(format!("lmnk_launcher_sym_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("mkdir");
            let sym_exe = dir.join("alias_bin");
            std::os::unix::fs::symlink(&exe, &sym_exe).expect("create leaf symlink");
            assert_eq!(
                launcher
                    .spawn_verified(VerifiedLaunchPermit::new(0xABCD_1235, 2), &sym_exe, args)
                    .unwrap_err(),
                ProcessError::InvalidPermit
            );
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[cfg(windows)]
        {
            let dir =
                std::env::temp_dir().join(format!("lmnk_launcher_env_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("mkdir");
            let marker = dir.join("leaked_env.txt");
            let cmd_exe = crate::acl::resolve_system32_tool("cmd.exe").expect("resolve cmd");
            let probe = format!("if defined USERNAME echo LEAK>\"{}\"", marker.display());
            let mut probe_child = launcher
                .spawn_verified(
                    VerifiedLaunchPermit::new(0xABCD_5678, 2),
                    &cmd_exe,
                    &["/C", &probe],
                )
                .expect("spawn cmd env probe");
            let _ = probe_child.wait();
            assert!(
                !marker.exists(),
                "parent USERNAME env var leaked across env_clear boundary"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
