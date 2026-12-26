// name: apps/liminika/kit/src/shadow_board/native_telemetry.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Physical bounded owner-only NDJSON [`ColdTelemetrySink`] backed by `liminika-platform-fs`
//! (`feature = "native"`, `0 std::fs` in `liminika-kit`, `0` LLM deps, `0 unsafe`).

use std::path::Path;

use liminika_platform_crypto::OsNonceSource;
use liminika_platform_fs::OwnerOnlyAppendFile;
#[cfg(windows)]
use liminika_platform_process::WindowsSystem32AclEnforcer;

use crate::error::KitError;
use crate::shadow_board::telemetry_format::ColdTelemetrySink;

/// Default maximum total byte ceiling for [`FsNdjsonTelemetrySink`] (`16 MiB`).
pub const DEFAULT_TELEMETRY_LOG_MAX_BYTES: u64 = 16 * 1024 * 1024;

/// Hard maximum configurable byte ceiling for [`FsNdjsonTelemetrySink`] (`64 MiB`).
pub const HARD_MAX_TELEMETRY_LOG_BYTES: u64 = 64 * 1024 * 1024;

/// Physical file-backed [`ColdTelemetrySink`] holding a verified [`OwnerOnlyAppendFile`] handle
/// (`0` per-line ACL re-invocation, `0` post-open path TOCTOU, fail-closed on byte ceiling).
///
/// Receives strictly public 1-line NDJSON telemetry records (`PublicShadowTelemetryEvent`) and
/// rejects symlinks, reparse points, non-owner-only existing files, control bytes, and ceiling
/// overflow fail-closed.
#[derive(Debug)]
pub struct FsNdjsonTelemetrySink {
    file: OwnerOnlyAppendFile,
}

impl FsNdjsonTelemetrySink {
    /// Opens an existing owner-only NDJSON log file or atomically creates a new owner-only file at
    /// `path` with strict total ceiling `max_bytes` (`1..=HARD_MAX_TELEMETRY_LOG_BYTES`).
    ///
    /// # Errors
    /// Returns [`KitError`] on invalid ceiling, path guard/symlink rejection, non-owner-only
    /// existing file, size ceiling overflow, or OS I/O error.
    pub fn open(path: &Path, max_bytes: u64) -> Result<Self, KitError> {
        if max_bytes == 0 || max_bytes > HARD_MAX_TELEMETRY_LOG_BYTES {
            return Err(KitError::FileLimitExceeded);
        }
        let nonce_src = OsNonceSource::new();
        #[cfg(windows)]
        let file = {
            let acl_enforcer = WindowsSystem32AclEnforcer::new();
            OwnerOnlyAppendFile::open_or_create(path, max_bytes, &nonce_src, &acl_enforcer)?
        };
        #[cfg(not(windows))]
        let file = OwnerOnlyAppendFile::open_or_create(path, max_bytes, &nonce_src)?;
        Ok(Self { file })
    }

    /// Returns the total byte count currently accounted for in the backing NDJSON log file.
    #[inline]
    #[must_use]
    pub const fn bytes_written(&self) -> u64 {
        self.file.bytes_written()
    }

    /// Returns the hard byte ceiling enforced by this sink.
    #[inline]
    #[must_use]
    pub const fn max_bytes(&self) -> u64 {
        self.file.max_bytes()
    }
}

impl ColdTelemetrySink for FsNdjsonTelemetrySink {
    fn check_capacity(&self, line_bytes: usize) -> Result<(), KitError> {
        if line_bytes == 0 || !self.file.can_append_line(line_bytes) {
            return Err(KitError::FileLimitExceeded);
        }
        Ok(())
    }

    fn emit_ndjson_line(&mut self, line: &str) -> Result<(), KitError> {
        if line.is_empty() || line.bytes().any(|b| b < 0x20 || b == 0x7F) {
            return Err(KitError::Io(std::io::ErrorKind::InvalidInput));
        }
        self.file
            .append_line(line.as_bytes())
            .map_err(KitError::from_local_storage)
    }

    fn flush(&mut self) -> Result<(), KitError> {
        self.file.flush().map_err(KitError::from_local_storage)
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<FsNdjsonTelemetrySink>();
};
