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

/// Spawns a pre-validated absolute probe executable directly (no shell, cleared environment with
/// validated Windows `SystemRoot`/`WINDIR`/`ProgramFiles` bootstrap only, `stdin`/`stderr` routed
/// to null) and captures at most `max_stdout_bytes` within a bounded polling timeout (`0 std::time`
/// clocks).
///
/// Fails closed (`None`) on executable validation failure, spawn error, reader thread creation
/// failure, timeout, non-zero exit status, stdout ceiling overflow, or reader thread error.
#[cfg(any(windows, target_os = "linux", target_os = "macos"))]
pub(crate) fn run_bounded_ascii_probe(
    executable: &Path,
    args: &[&str],
    timeout_ms: u32,
    max_stdout_bytes: usize,
) -> Option<Vec<u8>> {
    use std::io::Read as _;

    const POLL_INTERVAL_MS: u64 = 10;

    validate_executable_path(executable).ok()?;

    let mut cmd = Command::new(executable);
    cmd.env_clear();
    #[cfg(windows)]
    {
        for (key, val) in crate::acl::windows_probe_bootstrap_env() {
            cmd.env(key, val);
        }
    }
    let mut child = cmd
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let stdout = child.stdout.take()?;
    let cap_plus_one = (max_stdout_bytes as u64).saturating_add(1);
    let Ok(reader) = std::thread::Builder::new().spawn(move || -> Option<Vec<u8>> {
        let mut buf = Vec::new();
        stdout.take(cap_plus_one).read_to_end(&mut buf).ok()?;
        if buf.len() > max_stdout_bytes {
            return None;
        }
        Some(buf)
    }) else {
        let _ = child.kill();
        let _ = child.wait();
        return None;
    };

    let max_polls = u64::from(timeout_ms).div_ceil(POLL_INTERVAL_MS).max(1);
    let mut exit_status = None;
    for poll in 0..=max_polls {
        match child.try_wait() {
            Ok(Some(status)) => {
                exit_status = Some(status);
                break;
            }
            Ok(None) if poll < max_polls => {
                std::thread::sleep(core::time::Duration::from_millis(POLL_INTERVAL_MS));
            }
            _ => break,
        }
    }

    if exit_status.is_none() {
        let _ = child.kill();
        let _ = child.wait();
        let _ = reader.join();
        return None;
    }

    let bytes = reader.join().ok().flatten()?;
    if !exit_status?.success() {
        return None;
    }
    Some(bytes)
}

#[cfg(all(test, any(windows, target_os = "linux", target_os = "macos")))]
mod tests {
    use super::*;

    #[test]
    fn bounded_ascii_probe_rejects_relative_and_missing_paths_fail_closed() {
        assert_eq!(
            run_bounded_ascii_probe(Path::new("nvidia-smi"), &[], 500, 1024),
            None
        );
        assert_eq!(run_bounded_ascii_probe(Path::new(""), &[], 500, 1024), None);
        #[cfg(windows)]
        assert_eq!(
            run_bounded_ascii_probe(
                Path::new(r"C:\Windows\System32\lmnk_nonexistent_probe_tool.exe"),
                &[],
                500,
                1024,
            ),
            None
        );
        #[cfg(unix)]
        assert_eq!(
            run_bounded_ascii_probe(
                Path::new("/usr/bin/lmnk_nonexistent_probe_tool"),
                &[],
                500,
                1024,
            ),
            None
        );
    }
}
