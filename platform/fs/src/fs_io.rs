// name: platform/fs/src/fs_io.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thin physical filesystem I/O shell (`liminika-platform-fs`, `Rank 2`, `0` external deps,
//! `0 std::net`, `0 std::process`, `0 std::env`, `0 Rank 0` imports).
//!
//! Provides hardened atomic file primitives with `PathOpenGuard`, ancestor symlink/reparse
//! checks, caller-injected 128-bit temp-file nonces ([`liminika_codec::TempNonceSource`]), and
//! mandatory Windows ACL delegation ([`liminika_codec::FileAclEnforcer`]). The `RawSlotStore` and
//! `LocalBlobStore` realization [`crate::FsSlotStore`] lives in [`crate::slot_store`] and
//! delegates all `std::fs` operations here so `std::fs` stays confined to two files.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(windows)]
use liminika_codec::FileAclEnforcer;
use liminika_codec::{
    IntegrityFailureKind, PathGuardError, StorageError, TempNonceSource, ValidatedRelKey,
    is_orphan_temp_for_target, scrub_bytes, scrub_vec_capacity, slot_temp_file_prefix,
};

use crate::path_guard::{
    is_known_os_system_ancestor_symlink, is_symlink_or_reparse_point,
    reject_deepest_existing_ancestor_reparse, reject_symlink_or_reparse_at,
    validate_confined_rel_key_checked, validate_confined_relative_path_checked,
    validate_local_output_path,
};

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
const MAX_TEMP_CREATE_ATTEMPTS: usize = 16;

// Positive-only architecture allowlist for Unix `O_NOFOLLOW` so unlisted architectures fall back
// cleanly to `0` instead of risking bit collisions (e.g. Linux `aarch64`/`arm` `0x0001_0000` is
// `O_DIRECT`, while `O_NOFOLLOW` is `0o100000 = 0x0000_8000`).
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "m68k"
    )
))]
const UNIX_O_NOFOLLOW: i32 = 0x0000_8000;
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "s390x",
        target_arch = "loongarch64"
    )
))]
const UNIX_O_NOFOLLOW: i32 = 0x0002_0000;
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
const UNIX_O_NOFOLLOW: i32 = 0x0100;
#[cfg(all(
    unix,
    not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        all(
            target_os = "linux",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "riscv64",
                target_arch = "riscv32",
                target_arch = "s390x",
                target_arch = "loongarch64"
            )
        )
    ))
))]
const UNIX_O_NOFOLLOW: i32 = 0;

#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "s390x",
        target_arch = "loongarch64",
        target_arch = "m68k"
    )
))]
const UNIX_ELOOP: i32 = 40;
#[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
const UNIX_ELOOP: i32 = 90;
#[cfg(all(
    target_os = "linux",
    any(target_arch = "sparc", target_arch = "sparc64")
))]
const UNIX_ELOOP: i32 = 62;
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
const UNIX_ELOOP: i32 = 62;
#[cfg(all(
    unix,
    not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "riscv64",
                target_arch = "riscv32",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "s390x",
                target_arch = "loongarch64",
                target_arch = "m68k",
                target_arch = "mips",
                target_arch = "mips64",
                target_arch = "sparc",
                target_arch = "sparc64"
            )
        )
    ))
))]
const UNIX_ELOOP: i32 = 0;

#[cfg(target_os = "freebsd")]
const UNIX_NOFOLLOW_ALT_ERRNO: i32 = 31; // EMLINK on O_NOFOLLOW leaf symlink
#[cfg(target_os = "netbsd")]
const UNIX_NOFOLLOW_ALT_ERRNO: i32 = 79; // EFTYPE on O_NOFOLLOW leaf symlink
#[cfg(all(unix, not(any(target_os = "freebsd", target_os = "netbsd"))))]
const UNIX_NOFOLLOW_ALT_ERRNO: i32 = 0;

#[cfg(unix)]
#[inline]
fn map_unix_open_err(e: std::io::Error) -> StorageError {
    if UNIX_O_NOFOLLOW != 0
        && let Some(code) = e.raw_os_error()
        && ((UNIX_ELOOP != 0 && code == UNIX_ELOOP)
            || (UNIX_NOFOLLOW_ALT_ERRNO != 0 && code == UNIX_NOFOLLOW_ALT_ERRNO))
    {
        return StorageError::PathGuard(PathGuardError::SymlinkComponent { depth: 0 });
    }
    StorageError::TransientIo(e.kind())
}

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn armed(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = remove_file_with_retry(&self.path);
        }
    }
}

/// Returns the parent directory to use when saving a file at `path`, normalizing bare filenames to `.`.
#[must_use]
pub fn parent_dir_for_save(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn next_nonce_temp_path(
    parent_dir: &Path,
    target: &Path,
    nonce_source: &dyn TempNonceSource,
) -> Result<PathBuf, StorageError> {
    let nonce = nonce_source
        .next_nonce_16()
        .map_err(|_| StorageError::IntegrityUndefined(IntegrityFailureKind::RngFailed))?;
    if nonce == [0u8; 16] {
        return Err(StorageError::IntegrityUndefined(
            IntegrityFailureKind::RngFailed,
        ));
    }
    let hi = u64::from_le_bytes([
        nonce[0], nonce[1], nonce[2], nonce[3], nonce[4], nonce[5], nonce[6], nonce[7],
    ]);
    let lo = u64::from_le_bytes([
        nonce[8], nonce[9], nonce[10], nonce[11], nonce[12], nonce[13], nonce[14], nonce[15],
    ]);
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let stem = target.file_name().and_then(|n| n.to_str()).unwrap_or("tmp");
    let prefix = slot_temp_file_prefix(stem);
    let file_name = format!("{prefix}{seq}.{hi:016x}{lo:016x}");
    Ok(parent_dir.join(file_name))
}

#[cfg(unix)]
fn sync_parent_dir(dir: &Path) -> Result<(), StorageError> {
    use std::os::unix::fs::OpenOptionsExt as _;

    let target = if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    };
    let exempt_os_ancestor = is_known_os_system_ancestor_symlink(target);
    let mut opts = OpenOptions::new();
    opts.read(true);
    if !exempt_os_ancestor && UNIX_O_NOFOLLOW != 0 {
        opts.custom_flags(UNIX_O_NOFOLLOW);
    }
    let dir_file = opts.open(target).map_err(map_unix_open_err)?;
    let meta = dir_file
        .metadata()
        .map_err(|e| StorageError::TransientIo(e.kind()))?;
    if !exempt_os_ancestor && is_symlink_or_reparse_point(&meta) {
        return Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
            depth: 0,
        }));
    }
    if !meta.is_dir() {
        return Err(StorageError::TransientIo(std::io::ErrorKind::InvalidInput));
    }
    dir_file
        .sync_all()
        .map_err(|e| StorageError::TransientIo(e.kind()))
}

#[cfg(not(unix))]
#[inline]
fn sync_parent_dir(_dir: &Path) -> Result<(), StorageError> {
    Ok(())
}

/// Bounded retry for transient Windows sharing/lock contention (`ERROR_SHARING_VIOLATION`,
/// `ERROR_LOCK_VIOLATION`, `ERROR_USER_MAPPED_FILE`, and optional `PermissionDenied` during
/// antivirus minifilter or post-`icacls` handle drain).
#[cfg(windows)]
fn retry_windows_sharing_io<T, F>(retry_permission_denied: bool, mut op: F) -> std::io::Result<T>
where
    F: FnMut() -> std::io::Result<T>,
{
    const BACKOFF_MS: [u64; 8] = [10, 20, 40, 80, 150, 250, 400, 600];
    const ERROR_SHARING_VIOLATION: i32 = 32;
    const ERROR_LOCK_VIOLATION: i32 = 33;
    const ERROR_USER_MAPPED_FILE: i32 = 1224;

    for &delay_ms in &BACKOFF_MS {
        match op() {
            Ok(val) => return Ok(val),
            Err(e)
                if (retry_permission_denied
                    && e.kind() == std::io::ErrorKind::PermissionDenied)
                    || matches!(
                        e.raw_os_error(),
                        Some(
                            ERROR_SHARING_VIOLATION | ERROR_LOCK_VIOLATION | ERROR_USER_MAPPED_FILE
                        )
                    ) =>
            {
                std::thread::sleep(core::time::Duration::from_millis(delay_ms));
            }
            Err(e) => return Err(e),
        }
    }
    op()
}

fn hard_link_create_new(from: &Path, to: &Path) -> Result<(), StorageError> {
    #[cfg(windows)]
    let res = retry_windows_sharing_io(true, || fs::hard_link(from, to));
    #[cfg(not(windows))]
    let res = fs::hard_link(from, to);

    res.map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            StorageError::AlreadyExists
        } else {
            StorageError::TransientIo(e.kind())
        }
    })
}

fn rename_with_retry(from: &Path, to: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        retry_windows_sharing_io(true, || fs::rename(from, to))
    }
    #[cfg(not(windows))]
    {
        fs::rename(from, to)
    }
}

fn remove_file_with_retry(path: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        retry_windows_sharing_io(true, || fs::remove_file(path))
    }
    #[cfg(not(windows))]
    {
        fs::remove_file(path)
    }
}

fn create_dir_with_retry(path: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        retry_windows_sharing_io(true, || fs::create_dir(path))
    }
    #[cfg(not(windows))]
    {
        fs::create_dir(path)
    }
}

fn verify_safe_existing_dir(
    path: &Path,
    meta: &fs::Metadata,
    nondir_kind: std::io::ErrorKind,
) -> Result<(), StorageError> {
    if is_symlink_or_reparse_point(meta) {
        if !is_known_os_system_ancestor_symlink(path) {
            return Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
                depth: 0,
            }));
        }
        return match fs::metadata(path) {
            Ok(target_meta) if target_meta.is_dir() => Ok(()),
            Ok(_) => Err(StorageError::TransientIo(nondir_kind)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
                    depth: 0,
                }))
            }
            Err(e) => Err(StorageError::TransientIo(e.kind())),
        };
    }
    if !meta.is_dir() {
        return Err(StorageError::TransientIo(nondir_kind));
    }
    Ok(())
}

fn ensure_safe_dir_all(dir: &Path) -> Result<(), StorageError> {
    if dir.as_os_str().is_empty() || dir == Path::new(".") {
        return Ok(());
    }
    reject_deepest_existing_ancestor_reparse(dir)?;

    let mut missing_tail: Vec<std::ffi::OsString> = Vec::new();
    let mut base = dir;
    loop {
        if base.as_os_str().is_empty() || base == Path::new(".") {
            break;
        }
        match fs::symlink_metadata(base) {
            Ok(meta) => {
                verify_safe_existing_dir(base, &meta, std::io::ErrorKind::AlreadyExists)?;
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let Some(name) = base.file_name() else {
                    break;
                };
                missing_tail.push(name.to_os_string());
                let Some(parent) = base.parent() else {
                    break;
                };
                if parent == base {
                    break;
                }
                base = parent;
            }
            Err(e) => return Err(StorageError::TransientIo(e.kind())),
        }
    }

    let mut cur = base.to_path_buf();
    for (idx, seg) in missing_tail.into_iter().rev().enumerate() {
        cur.push(&seg);
        let parent_of_cur = parent_dir_for_save(&cur).to_path_buf();
        match create_dir_with_retry(&cur) {
            Ok(()) => {
                sync_parent_dir(&parent_of_cur)?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(StorageError::TransientIo(e.kind())),
        }
        reject_symlink_or_reparse_at(&cur, idx + 1)?;
    }

    let final_meta = fs::symlink_metadata(dir).map_err(|e| StorageError::TransientIo(e.kind()))?;
    verify_safe_existing_dir(dir, &final_meta, std::io::ErrorKind::InvalidInput)
}

fn verify_regular_fd_meta(
    file: &File,
    require_owner_only_unix: bool,
) -> Result<fs::Metadata, StorageError> {
    let fd_meta = file
        .metadata()
        .map_err(|e| StorageError::TransientIo(e.kind()))?;
    if is_symlink_or_reparse_point(&fd_meta) {
        return Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
            depth: 0,
        }));
    }
    if !fd_meta.file_type().is_file() {
        return Err(StorageError::TransientIo(std::io::ErrorKind::InvalidInput));
    }
    #[cfg(unix)]
    if require_owner_only_unix {
        use std::os::unix::fs::PermissionsExt as _;
        if (fd_meta.permissions().mode() & 0o077) != 0 {
            return Err(StorageError::Acl(
                liminika_codec::AclEnforceError::VerificationFailed,
            ));
        }
    }
    #[cfg(not(unix))]
    let _ = require_owner_only_unix;
    Ok(fd_meta)
}

fn open_regular_file_nofollow(
    path: &Path,
    require_owner_only_unix: bool,
) -> Result<(File, u64), StorageError> {
    let pre_meta = fs::symlink_metadata(path).map_err(|e| StorageError::TransientIo(e.kind()))?;
    if is_symlink_or_reparse_point(&pre_meta) {
        return Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
            depth: 0,
        }));
    }
    if !pre_meta.file_type().is_file() {
        return Err(StorageError::TransientIo(std::io::ErrorKind::InvalidInput));
    }

    #[cfg(unix)]
    let open_res = {
        use std::os::unix::fs::OpenOptionsExt as _;
        let mut opts = OpenOptions::new();
        opts.read(true);
        if UNIX_O_NOFOLLOW != 0 {
            opts.custom_flags(UNIX_O_NOFOLLOW);
        }
        opts.open(path)
    };
    #[cfg(windows)]
    let open_res = {
        use std::os::windows::fs::OpenOptionsExt as _;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        retry_windows_sharing_io(true, || {
            OpenOptions::new()
                .read(true)
                .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
                .open(path)
        })
    };
    #[cfg(not(any(unix, windows)))]
    let open_res = File::open(path);

    #[cfg(unix)]
    let file = open_res.map_err(map_unix_open_err)?;
    #[cfg(not(unix))]
    let file = open_res.map_err(|e| StorageError::TransientIo(e.kind()))?;
    let fd_meta = verify_regular_fd_meta(&file, require_owner_only_unix)?;
    Ok((file, fd_meta.len()))
}

/// Replaces `buf` with a zero-initialized `Vec<u8>` of length `next_len`, copies existing bytes,
/// and scrubs the full allocated capacity of the replaced buffer before returning it so no raw
/// secret heap allocation is ever freed unscrubbed (`EA-04`, `0 unsafe`).
pub(crate) fn grow_scrubbing_zeroed(buf: &mut Vec<u8>, next_len: usize) -> Vec<u8> {
    let mut grown = vec![0u8; next_len];
    grown[..buf.len()].copy_from_slice(buf);
    let mut old = core::mem::replace(buf, grown);
    scrub_vec_capacity(&mut old);
    old
}

/// Reads at most `max_bytes` from `reader` into `out` using `hinted_len` to pre-allocate tightly
/// (`hinted_len + 1` capped at `max_bytes + 1`) so steady-state reads perform zero heap
/// reallocations. When `scrub == true`, any concurrent growth uses [`grow_scrubbing_zeroed`],
/// unused tail capacity is scrubbed before truncation, and every error path scrubs `out` across
/// its full allocated capacity.
pub(crate) fn read_bounded_from_reader<R: Read>(
    reader: &mut R,
    hinted_len: u64,
    max_bytes: u64,
    out: &mut Vec<u8>,
    scrub: bool,
) -> Result<(), StorageError> {
    const MAX_ALLOC_CAP: usize = isize::MAX as usize;

    if scrub {
        scrub_vec_capacity(out);
    } else {
        out.clear();
    }
    if hinted_len > max_bytes || hinted_len >= (MAX_ALLOC_CAP as u64) {
        return Err(StorageError::LimitExceeded);
    }
    let max_cap = usize::try_from(max_bytes.saturating_add(1))
        .map_or(MAX_ALLOC_CAP, |v| v.min(MAX_ALLOC_CAP));
    let hint_cap = usize::try_from(hinted_len.saturating_add(1))
        .map_or(MAX_ALLOC_CAP, |v| v.min(MAX_ALLOC_CAP))
        .min(max_cap);
    if out.capacity() < hint_cap {
        let mut old = core::mem::replace(out, Vec::with_capacity(hint_cap));
        if scrub {
            scrub_vec_capacity(&mut old);
        }
    }
    let initial_len = out.capacity().min(max_cap);
    out.resize(initial_len, 0);

    let mut total = 0usize;
    loop {
        if total == out.len() {
            if (total as u64) > max_bytes || total >= max_cap {
                if scrub {
                    scrub_vec_capacity(out);
                } else {
                    out.clear();
                }
                return Err(StorageError::LimitExceeded);
            }
            let next_len = out
                .len()
                .saturating_mul(2)
                .max(64)
                .max(total.saturating_add(1))
                .min(max_cap);
            if scrub {
                let _scrubbed_old = grow_scrubbing_zeroed(out, next_len);
            } else {
                out.resize(next_len, 0);
            }
        }
        match reader.read(&mut out[total..]) {
            Ok(0) => break,
            Ok(n) => {
                if n > out.len() - total {
                    if scrub {
                        scrub_vec_capacity(out);
                    } else {
                        out.clear();
                    }
                    return Err(StorageError::TransientIo(std::io::ErrorKind::InvalidData));
                }
                total += n;
                if (total as u64) > max_bytes {
                    if scrub {
                        scrub_vec_capacity(out);
                    } else {
                        out.clear();
                    }
                    return Err(StorageError::LimitExceeded);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                if scrub {
                    scrub_vec_capacity(out);
                } else {
                    out.clear();
                }
                return Err(StorageError::TransientIo(e.kind()));
            }
        }
    }
    if scrub {
        scrub_bytes(&mut out[total..]);
    }
    out.truncate(total);
    Ok(())
}

fn read_bounded_into(
    mut file: File,
    hinted_len: u64,
    max_bytes: u64,
    out: &mut Vec<u8>,
    scrub_on_err: bool,
) -> Result<(), StorageError> {
    read_bounded_from_reader(&mut file, hinted_len, max_bytes, out, scrub_on_err)
}

/// Validates `path` via Local OS Path Guard + `PathOpenGuard` and reads up to `max_bytes` into a
/// `Vec<u8>`.
///
/// # Errors
/// Returns [`StorageError`] on path guard rejection, non-regular/symlink target, ceiling
/// overflow, or OS I/O error.
pub fn read_bounded_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>, StorageError> {
    validate_local_output_path(path)?;
    reject_deepest_existing_ancestor_reparse(parent_dir_for_save(path))?;
    let (file, hinted_len) = open_regular_file_nofollow(path, false)?;
    let mut buf = Vec::new();
    read_bounded_into(file, hinted_len, max_bytes, &mut buf, false)?;
    Ok(buf)
}

/// Validates `path` via Local OS Path Guard + `PathOpenGuard` (enforcing Windows owner-only ACL
/// verification via `acl_enforcer`) and reads up to `max_bytes` directly into caller-owned `out`.
///
/// Pre-allocates tightly from verified file-descriptor metadata to avoid unscrubbed heap
/// reallocations during steady-state reads, scrubs any displaced allocation on concurrent growth,
/// and scrubs `out` across its full allocated capacity on error via
/// `liminika_codec::scrub_vec_capacity`.
///
/// # Errors
/// Returns [`StorageError`] on path guard rejection, overly permissive ACL, ceiling overflow,
/// or OS I/O failure.
#[cfg(windows)]
pub fn read_secret_seed_into(
    path: &Path,
    max_bytes: u64,
    out: &mut Vec<u8>,
    acl_enforcer: &dyn FileAclEnforcer,
) -> Result<(), StorageError> {
    scrub_vec_capacity(out);
    validate_local_output_path(path)?;
    reject_deepest_existing_ancestor_reparse(parent_dir_for_save(path))?;
    // Check existence and leaf reparse BEFORE invoking `icacls` so missing files return
    // `TransientIo(NotFound)` symmetrically with Unix without weakening ACL checks on existing
    // files.
    let meta = fs::symlink_metadata(path).map_err(|e| StorageError::TransientIo(e.kind()))?;
    if is_symlink_or_reparse_point(&meta) {
        return Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
            depth: 0,
        }));
    }
    if !meta.file_type().is_file() {
        return Err(StorageError::TransientIo(std::io::ErrorKind::InvalidInput));
    }
    if let Err(err) = acl_enforcer.verify_owner_only(path) {
        if matches!(
            err,
            liminika_codec::AclEnforceError::Io(std::io::ErrorKind::NotFound)
        ) {
            return Err(StorageError::TransientIo(std::io::ErrorKind::NotFound));
        }
        return Err(StorageError::Acl(err));
    }
    let (file, hinted_len) = open_regular_file_nofollow(path, true)?;
    read_bounded_into(file, hinted_len, max_bytes, out, true)
}

/// Validates `path` via Local OS Path Guard + `PathOpenGuard` (enforcing Unix `0o600` owner-only
/// permissions for secret key files) and reads up to `max_bytes` directly into caller-owned `out`.
///
/// Pre-allocates tightly from verified file-descriptor metadata to avoid unscrubbed heap
/// reallocations during steady-state reads, scrubs any displaced allocation on concurrent growth,
/// and scrubs `out` across its full allocated capacity on error via
/// `liminika_codec::scrub_vec_capacity`.
///
/// # Errors
/// Returns [`StorageError`] on path guard rejection, overly permissive mode, ceiling overflow,
/// or OS I/O failure.
#[cfg(not(windows))]
pub fn read_secret_seed_into(
    path: &Path,
    max_bytes: u64,
    out: &mut Vec<u8>,
) -> Result<(), StorageError> {
    scrub_vec_capacity(out);
    validate_local_output_path(path)?;
    reject_deepest_existing_ancestor_reparse(parent_dir_for_save(path))?;
    let (file, hinted_len) = open_regular_file_nofollow(path, true)?;
    read_bounded_into(file, hinted_len, max_bytes, out, true)
}

/// Validates a confined relative path under `root` and reads up to `max_bytes` via `PathOpenGuard`,
/// returning `Ok(None)` when the target file does not exist (`ErrorKind::NotFound`).
///
/// # Errors
/// Returns [`StorageError`] on path guard rejection, symlink/non-regular target, ceiling
/// overflow, or OS I/O failure.
pub fn read_confined_bounded_file(
    root: &Path,
    rel_path: &str,
    max_bytes: u64,
) -> Result<Option<(PathBuf, Vec<u8>)>, StorageError> {
    let checked = validate_confined_relative_path_checked(root, rel_path)?;
    if !checked.target_exists {
        return Ok(None);
    }
    let (file, hinted_len) = match open_regular_file_nofollow(&checked.path, false) {
        Ok(f) => f,
        Err(StorageError::TransientIo(std::io::ErrorKind::NotFound)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut bytes = Vec::new();
    read_bounded_into(file, hinted_len, max_bytes, &mut bytes, false)?;
    Ok(Some((checked.path, bytes)))
}

fn create_nonce_temp_file(
    parent_dir: &Path,
    target: &Path,
    owner_only_unix: bool,
    nonce_source: &dyn TempNonceSource,
) -> Result<(PathBuf, File), StorageError> {
    for _ in 0..MAX_TEMP_CREATE_ATTEMPTS {
        let candidate = next_nonce_temp_path(parent_dir, target, nonce_source)?;
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        if owner_only_unix {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        #[cfg(not(unix))]
        let _ = owner_only_unix;

        #[cfg(windows)]
        let open_res = retry_windows_sharing_io(true, || opts.open(&candidate));
        #[cfg(not(windows))]
        let open_res = opts.open(&candidate);

        match open_res {
            Ok(file) => {
                #[cfg(unix)]
                if owner_only_unix {
                    use std::os::unix::fs::PermissionsExt as _;
                    file.set_permissions(fs::Permissions::from_mode(0o600))
                        .map_err(|e| StorageError::TransientIo(e.kind()))?;
                }
                return Ok((candidate, file));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(StorageError::TransientIo(e.kind())),
        }
    }
    Err(StorageError::AlreadyExists)
}

fn write_temp_and_publish(
    parent_dir: &Path,
    path: &Path,
    bytes: &[u8],
    owner_only_unix: bool,
    overwrite: bool,
    nonce_source: &dyn TempNonceSource,
) -> Result<(), StorageError> {
    let (tmp_path, file) = create_nonce_temp_file(parent_dir, path, owner_only_unix, nonce_source)?;
    let mut guard = TempFileGuard::armed(tmp_path.clone());
    {
        let mut file = file;
        file.write_all(bytes)
            .map_err(|e| StorageError::TransientIo(e.kind()))?;
        file.sync_all()
            .map_err(|e| StorageError::TransientIo(e.kind()))?;
    }

    reject_symlink_or_reparse_at(path, 0)?;
    if !overwrite {
        hard_link_create_new(&tmp_path, path)?;
        let _ = remove_file_with_retry(&tmp_path);
    } else {
        rename_with_retry(&tmp_path, path).map_err(|e| StorageError::TransientIo(e.kind()))?;
    }
    guard.disarm();
    sync_parent_dir(parent_dir)?;
    Ok(())
}

/// Validates `path` via Local OS Path Guard and writes `bytes` safely without following symlinks or
/// Windows NTFS reparse points.
///
/// # Errors
/// Returns [`StorageError`] on path guard/symlink rejection, existing target when `!overwrite`,
/// nonce failure, or filesystem I/O error.
pub fn write_atomic_local_file(
    path: &Path,
    bytes: &[u8],
    overwrite: bool,
    nonce_source: &dyn TempNonceSource,
) -> Result<(), StorageError> {
    let parent_dir = prepare_local_write_target(path, overwrite)?;
    write_temp_and_publish(parent_dir, path, bytes, false, overwrite, nonce_source)
}

/// Validates `path` via Local OS Path Guard and verifies it is safe to write (rejecting any
/// symlink/reparse point, directory, or existing file when `overwrite == false`).
///
/// # Errors
/// Returns [`StorageError`] on path guard rejection, symlink/reparse point, existing file when
/// `!overwrite`, or filesystem I/O error.
pub fn ensure_local_output_creatable(path: &Path, overwrite: bool) -> Result<(), StorageError> {
    validate_local_output_path(path)?;
    reject_deepest_existing_ancestor_reparse(parent_dir_for_save(path))?;
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if is_symlink_or_reparse_point(&meta) {
                return Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
                    depth: 0,
                }));
            }
            if meta.is_dir() {
                return Err(StorageError::TransientIo(std::io::ErrorKind::IsADirectory));
            }
            if !overwrite {
                return Err(StorageError::AlreadyExists);
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(StorageError::TransientIo(e.kind())),
    }
}

/// Quarantines a corrupted or tampered file to `<target>.corrupt`, refusing symlink, reparse-point,
/// or directory destinations.
pub fn quarantine_corrupt_file(target: &Path) {
    let corrupt_path = append_suffix(target, ".corrupt");
    match fs::symlink_metadata(&corrupt_path) {
        Ok(meta) => {
            if is_symlink_or_reparse_point(&meta) || meta.is_dir() {
                return;
            }
            let _ = remove_file_with_retry(&corrupt_path);
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(_) => return,
    }
    if rename_with_retry(target, &corrupt_path).is_ok() {
        let _ = sync_parent_dir(parent_dir_for_save(target));
    }
}

/// Quarantines a confined relative key under `root_dir` to `.corrupt` if it resolves safely.
pub(crate) fn quarantine_corrupt_confined_key(root_dir: &Path, rel_key: &ValidatedRelKey) {
    if let Ok(checked) = validate_confined_rel_key_checked(root_dir, rel_key)
        && checked.target_exists
    {
        quarantine_corrupt_file(&checked.path);
    }
}

fn prepare_local_write_target(path: &Path, overwrite: bool) -> Result<&Path, StorageError> {
    ensure_local_output_creatable(path, overwrite)?;
    let parent_dir = parent_dir_for_save(path);
    ensure_safe_dir_all(parent_dir)?;
    Ok(parent_dir)
}

/// Atomically writes a secret signing seed with platform owner-only ACL / permission hardening,
/// refusing to overwrite any existing file when `overwrite == false` and always rejecting
/// symlinks/reparse points.
///
/// On Windows, `acl_enforcer` is a mandatory non-`Option` [`liminika_codec::FileAclEnforcer`]
/// applied to the newly created empty sibling temp file BEFORE opening it with `share_mode(0)` and
/// writing `seed`.
///
/// # Errors
/// Returns [`StorageError`] on path guard/symlink rejection, existing target when `!overwrite`,
/// nonce failure, ACL enforcement failure, or I/O error.
#[cfg(windows)]
pub fn write_atomic_secret_seed_checked(
    path: &Path,
    seed: &[u8],
    overwrite: bool,
    nonce_source: &dyn TempNonceSource,
    acl_enforcer: &dyn FileAclEnforcer,
) -> Result<(), StorageError> {
    let parent_dir = prepare_local_write_target(path, overwrite)?;
    write_secret_seed_windows(
        parent_dir,
        path,
        seed,
        overwrite,
        nonce_source,
        acl_enforcer,
    )
}

/// Atomically writes a secret signing seed with Unix `0o600` owner-only permissions.
///
/// # Errors
/// Returns [`StorageError`] on path guard/symlink rejection, existing target when `!overwrite`,
/// nonce failure, or I/O error.
#[cfg(not(windows))]
pub fn write_atomic_secret_seed_checked(
    path: &Path,
    seed: &[u8],
    overwrite: bool,
    nonce_source: &dyn TempNonceSource,
) -> Result<(), StorageError> {
    let parent_dir = prepare_local_write_target(path, overwrite)?;
    write_temp_and_publish(parent_dir, path, seed, true, overwrite, nonce_source)
}

#[cfg(windows)]
fn write_secret_seed_windows(
    parent_dir: &Path,
    path: &Path,
    seed: &[u8],
    overwrite: bool,
    nonce_source: &dyn TempNonceSource,
    acl_enforcer: &dyn FileAclEnforcer,
) -> Result<(), StorageError> {
    use std::os::windows::fs::OpenOptionsExt as _;

    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

    let (tmp_path, empty_file) = create_nonce_temp_file(parent_dir, path, true, nonce_source)?;
    drop(empty_file);
    let mut guard = TempFileGuard::armed(tmp_path.clone());

    reject_symlink_or_reparse_at(&tmp_path, 0)?;
    acl_enforcer.enforce_owner_only(&tmp_path)?;
    reject_symlink_or_reparse_at(&tmp_path, 0)?;

    {
        let mut file = retry_windows_sharing_io(true, || {
            OpenOptions::new()
                .write(true)
                .share_mode(0)
                .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
                .open(&tmp_path)
        })
        .map_err(|e| StorageError::TransientIo(e.kind()))?;
        let meta = file
            .metadata()
            .map_err(|e| StorageError::TransientIo(e.kind()))?;
        if is_symlink_or_reparse_point(&meta) || !meta.file_type().is_file() {
            return Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
                depth: 0,
            }));
        }
        file.set_len(0)
            .map_err(|e| StorageError::TransientIo(e.kind()))?;
        file.write_all(seed)
            .map_err(|e| StorageError::TransientIo(e.kind()))?;
        file.sync_all()
            .map_err(|e| StorageError::TransientIo(e.kind()))?;
    }

    reject_symlink_or_reparse_at(path, 0)?;
    if !overwrite {
        hard_link_create_new(&tmp_path, path)?;
        let _ = remove_file_with_retry(&tmp_path);
    } else {
        rename_with_retry(&tmp_path, path).map_err(|e| StorageError::TransientIo(e.kind()))?;
    }
    guard.disarm();
    Ok(())
}

/// Verified, bounded, owner-only append-only file handle (`0` per-line ACL re-invocation, `0`
/// post-open path TOCTOU, fail-closed on symlink/reparse points, non-owner-only existing files,
/// or byte-ceiling overflow).
#[derive(Debug)]
pub struct OwnerOnlyAppendFile {
    file: File,
    bytes_written: u64,
    max_bytes: u64,
}

impl OwnerOnlyAppendFile {
    /// Opens an existing owner-only regular file or atomically creates a new owner-only file at
    /// `path` for bounded single-line appending up to `max_bytes` total bytes.
    ///
    /// On Windows, `acl_enforcer` is a mandatory non-`Option` [`liminika_codec::FileAclEnforcer`]
    /// enforcing owner-only ACLs before publishing new files and verifying existing files before
    /// opening.
    ///
    /// # Errors
    /// Returns [`StorageError`] on `max_bytes == 0`, path guard/symlink rejection, non-regular
    /// target, overly permissive existing ACL, size ceiling overflow, or OS I/O error.
    #[cfg(windows)]
    pub fn open_or_create(
        path: &Path,
        max_bytes: u64,
        nonce_source: &dyn TempNonceSource,
        acl_enforcer: &dyn FileAclEnforcer,
    ) -> Result<Self, StorageError> {
        Self::open_or_create_inner(path, max_bytes, nonce_source, acl_enforcer)
    }

    /// Opens an existing owner-only (`0o600`) regular file or atomically creates a new `0o600`
    /// file at `path` for bounded single-line appending up to `max_bytes` total bytes.
    ///
    /// # Errors
    /// Returns [`StorageError`] on `max_bytes == 0`, path guard/symlink rejection, non-regular
    /// target, overly permissive existing mode, size ceiling overflow, or OS I/O error.
    #[cfg(not(windows))]
    pub fn open_or_create(
        path: &Path,
        max_bytes: u64,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<Self, StorageError> {
        let _ = nonce_source;
        Self::open_or_create_inner(path, max_bytes)
    }

    #[cfg(windows)]
    fn open_or_create_inner(
        path: &Path,
        max_bytes: u64,
        nonce_source: &dyn TempNonceSource,
        acl_enforcer: &dyn FileAclEnforcer,
    ) -> Result<Self, StorageError> {
        use std::os::windows::fs::OpenOptionsExt as _;

        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

        if max_bytes == 0 {
            return Err(StorageError::LimitExceeded);
        }
        validate_local_output_path(path)?;
        reject_symlink_or_reparse_at(path, 0)?;
        let parent_dir = parent_dir_for_save(path);
        ensure_safe_dir_all(parent_dir)?;

        match fs::symlink_metadata(path) {
            Ok(meta) => {
                if is_symlink_or_reparse_point(&meta) {
                    return Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
                        depth: 0,
                    }));
                }
                if !meta.file_type().is_file() {
                    return Err(StorageError::TransientIo(std::io::ErrorKind::InvalidInput));
                }
                if meta.len() > max_bytes {
                    return Err(StorageError::LimitExceeded);
                }
                acl_enforcer.verify_owner_only(path)?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let (tmp_path, empty_file) =
                    create_nonce_temp_file(parent_dir, path, true, nonce_source)?;
                drop(empty_file);
                let mut guard = TempFileGuard::armed(tmp_path.clone());
                reject_symlink_or_reparse_at(&tmp_path, 0)?;
                acl_enforcer.enforce_owner_only(&tmp_path)?;
                reject_symlink_or_reparse_at(&tmp_path, 0)?;
                hard_link_create_new(&tmp_path, path)?;
                let _ = remove_file_with_retry(&tmp_path);
                guard.disarm();
                acl_enforcer.verify_owner_only(path)?;
            }
            Err(e) => return Err(StorageError::TransientIo(e.kind())),
        }

        // Open with `write(true)` + `share_mode(1)` (`FILE_SHARE_READ`) and seek to EOF instead of
        // bare `FILE_APPEND_DATA`: `share_mode(1)` excludes concurrent writers/deletes on Windows
        // while keeping `FILE_WRITE_DATA` so `set_len` rollback can truncate partial lines cleanly.
        let mut file = retry_windows_sharing_io(true, || {
            OpenOptions::new()
                .write(true)
                .share_mode(1)
                .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
                .open(path)
        })
        .map_err(|e| StorageError::TransientIo(e.kind()))?;
        let fd_meta = verify_regular_fd_meta(&file, false)?;
        let existing_len = fd_meta.len();
        if existing_len > max_bytes {
            return Err(StorageError::LimitExceeded);
        }
        file.seek(SeekFrom::End(0))
            .map_err(|e| StorageError::TransientIo(e.kind()))?;
        Ok(Self {
            file,
            bytes_written: existing_len,
            max_bytes,
        })
    }

    #[cfg(not(windows))]
    fn open_or_create_inner(path: &Path, max_bytes: u64) -> Result<Self, StorageError> {
        if max_bytes == 0 {
            return Err(StorageError::LimitExceeded);
        }
        validate_local_output_path(path)?;
        reject_symlink_or_reparse_at(path, 0)?;
        let parent_dir = parent_dir_for_save(path);
        ensure_safe_dir_all(parent_dir)?;

        let file = match fs::symlink_metadata(path) {
            Ok(meta) => {
                if is_symlink_or_reparse_point(&meta) {
                    return Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
                        depth: 0,
                    }));
                }
                if !meta.file_type().is_file() {
                    return Err(StorageError::TransientIo(std::io::ErrorKind::InvalidInput));
                }
                if meta.len() > max_bytes {
                    return Err(StorageError::LimitExceeded);
                }
                let mut opts = OpenOptions::new();
                opts.append(true);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::OpenOptionsExt as _;
                    if UNIX_O_NOFOLLOW != 0 {
                        opts.custom_flags(UNIX_O_NOFOLLOW);
                    }
                }
                #[cfg(unix)]
                let opened = opts.open(path).map_err(map_unix_open_err)?;
                #[cfg(not(unix))]
                let opened = opts
                    .open(path)
                    .map_err(|e| StorageError::TransientIo(e.kind()))?;
                opened
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let mut opts = OpenOptions::new();
                opts.write(true).create_new(true).append(true);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::OpenOptionsExt as _;
                    opts.mode(0o600);
                    if UNIX_O_NOFOLLOW != 0 {
                        opts.custom_flags(UNIX_O_NOFOLLOW);
                    }
                }
                #[cfg(unix)]
                let created = opts.open(path).map_err(map_unix_open_err)?;
                #[cfg(not(unix))]
                let created = opts
                    .open(path)
                    .map_err(|err| StorageError::TransientIo(err.kind()))?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt as _;
                    created
                        .set_permissions(fs::Permissions::from_mode(0o600))
                        .map_err(|err| StorageError::TransientIo(err.kind()))?;
                }
                sync_parent_dir(parent_dir)?;
                created
            }
            Err(e) => return Err(StorageError::TransientIo(e.kind())),
        };

        let fd_meta = verify_regular_fd_meta(&file, true)?;
        let existing_len = fd_meta.len();
        if existing_len > max_bytes {
            return Err(StorageError::LimitExceeded);
        }
        Ok(Self {
            file,
            bytes_written: existing_len,
            max_bytes,
        })
    }

    /// Appends one single-line record plus `\n` strictly if `bytes_written + line.len() + 1 <= max_bytes`.
    ///
    /// Rejects empty lines, control bytes (`< 0x20`, `0x7F`, including `\r`/`\n`/`\0`), and byte
    /// ceiling overflow fail-closed without writing partial bytes.
    ///
    /// # Errors
    /// Returns [`StorageError::LimitExceeded`] or [`StorageError::TransientIo`].
    pub fn append_line(&mut self, line: &[u8]) -> Result<(), StorageError> {
        if line.is_empty() || line.iter().any(|&b| b < 0x20 || b == 0x7F) {
            return Err(StorageError::TransientIo(std::io::ErrorKind::InvalidInput));
        }
        let add_len = (line.len() as u64)
            .checked_add(1)
            .ok_or(StorageError::LimitExceeded)?;
        let next_total = self
            .bytes_written
            .checked_add(add_len)
            .ok_or(StorageError::LimitExceeded)?;
        if next_total > self.max_bytes {
            return Err(StorageError::LimitExceeded);
        }
        // Single contiguous write_all + rollback & metadata resync on partial I/O error
        // so NDJSON lines are never split across writes and `bytes_written` never under-accounts.
        let mut framed = Vec::with_capacity(line.len() + 1);
        framed.extend_from_slice(line);
        framed.push(b'\n');
        if let Err(e) = self.file.write_all(&framed) {
            let _ = self.file.set_len(self.bytes_written);
            let _ = self.file.seek(SeekFrom::End(0));
            if let Ok(meta) = self.file.metadata() {
                self.bytes_written = meta.len();
            }
            return Err(StorageError::TransientIo(e.kind()));
        }
        self.bytes_written = next_total;
        Ok(())
    }

    /// Flushes and syncs appended records to the backing filesystem.
    ///
    /// # Errors
    /// Returns [`StorageError::TransientIo`] on flush/sync failure.
    pub fn flush(&mut self) -> Result<(), StorageError> {
        self.file
            .flush()
            .map_err(|e| StorageError::TransientIo(e.kind()))?;
        self.file
            .sync_data()
            .map_err(|e| StorageError::TransientIo(e.kind()))
    }

    /// Returns the total byte count currently accounted for in the backing file.
    #[inline]
    #[must_use]
    pub const fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Returns the hard maximum byte ceiling enforced by this append handle.
    #[inline]
    #[must_use]
    pub const fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    /// Returns remaining byte capacity before `max_bytes` is reached.
    #[inline]
    #[must_use]
    pub const fn remaining_bytes(&self) -> u64 {
        self.max_bytes.saturating_sub(self.bytes_written)
    }

    /// Returns `true` iff a single line of `line_len` bytes (plus its trailing `\n`) fits within
    /// `max_bytes` without arithmetic overflow.
    #[inline]
    #[must_use]
    pub const fn can_append_line(&self, line_len: usize) -> bool {
        if line_len == 0 {
            return false;
        }
        match (line_len as u64).checked_add(1) {
            Some(add_len) => match self.bytes_written.checked_add(add_len) {
                Some(next_total) => next_total <= self.max_bytes,
                None => false,
            },
            None => false,
        }
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<OwnerOnlyAppendFile>();
};

// ---------------------------------------------------------------------------
// Internal helpers consumed by `crate::slot_store::FsSlotStore` so `std::fs`
// and `std::os` remain strictly confined to `fs_io.rs` and `path_guard.rs`.
// ---------------------------------------------------------------------------

pub(crate) fn read_confined_slot_file(
    root_dir: &Path,
    rel_key: &ValidatedRelKey,
    max_bytes: u64,
    #[cfg(windows)] acl_enforcer: &dyn FileAclEnforcer,
) -> Result<Option<Vec<u8>>, StorageError> {
    let checked = validate_confined_rel_key_checked(root_dir, rel_key)?;
    if !checked.target_exists {
        return Ok(None);
    }
    #[cfg(windows)]
    if let Err(err) = acl_enforcer.verify_owner_only(&checked.path) {
        if matches!(
            err,
            liminika_codec::AclEnforceError::Io(std::io::ErrorKind::NotFound)
        ) {
            return Ok(None);
        }
        return Err(StorageError::Acl(err));
    }
    let (file, hinted_len) = match open_regular_file_nofollow(&checked.path, true) {
        Ok(f) => f,
        Err(StorageError::TransientIo(std::io::ErrorKind::NotFound)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut bytes = Vec::new();
    read_bounded_into(file, hinted_len, max_bytes, &mut bytes, true)?;
    Ok(Some(bytes))
}

pub(crate) fn write_confined_slot_file(
    root_dir: &Path,
    rel_key: &ValidatedRelKey,
    bytes: &[u8],
    overwrite: bool,
    nonce_source: &dyn TempNonceSource,
    #[cfg(windows)] acl_enforcer: &dyn FileAclEnforcer,
) -> Result<(), StorageError> {
    let checked = validate_confined_rel_key_checked(root_dir, rel_key)?;
    if !overwrite && checked.target_exists {
        return Err(StorageError::AlreadyExists);
    }
    let target = &checked.path;

    if overwrite {
        let legacy_tmp = append_suffix(target, ".tmp");
        match fs::symlink_metadata(&legacy_tmp) {
            Ok(meta) => {
                if is_symlink_or_reparse_point(&meta) {
                    return Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
                        depth: 0,
                    }));
                }
                if meta.is_dir() {
                    return Err(StorageError::TransientIo(std::io::ErrorKind::IsADirectory));
                }
                remove_file_with_retry(&legacy_tmp)
                    .map_err(|e| StorageError::TransientIo(e.kind()))?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(StorageError::TransientIo(e.kind())),
        }
    }

    let parent_dir = parent_dir_for_save(target);
    if !checked.parent_exists {
        ensure_safe_dir_all(parent_dir)?;
    }

    #[cfg(windows)]
    {
        write_secret_seed_windows(
            parent_dir,
            target,
            bytes,
            overwrite,
            nonce_source,
            acl_enforcer,
        )
    }

    #[cfg(not(windows))]
    {
        write_temp_and_publish(parent_dir, target, bytes, true, overwrite, nonce_source)
    }
}

pub(crate) fn delete_confined_slot_file(
    root_dir: &Path,
    rel_key: &ValidatedRelKey,
) -> Result<(), StorageError> {
    let checked = validate_confined_rel_key_checked(root_dir, rel_key)?;
    if !checked.target_exists {
        return Ok(());
    }
    match remove_file_with_retry(&checked.path) {
        Ok(()) => {
            sync_parent_dir(parent_dir_for_save(&checked.path))?;
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(StorageError::TransientIo(e.kind())),
    }
}

pub(crate) fn sweep_orphan_temps_in_confined_dir(
    root_dir: &Path,
    rel_key: &ValidatedRelKey,
) -> Result<usize, StorageError> {
    let checked = validate_confined_rel_key_checked(root_dir, rel_key)?;
    let Some(target_name) = checked.path.file_name().and_then(|n| n.to_str()) else {
        return Err(StorageError::PathGuard(PathGuardError::MissingFileName));
    };
    if !checked.parent_exists {
        return Ok(0);
    }
    let parent_dir = parent_dir_for_save(&checked.path);

    let mut removed = 0usize;
    let rd = fs::read_dir(parent_dir).map_err(|e| StorageError::TransientIo(e.kind()))?;
    for entry_res in rd {
        let entry = entry_res.map_err(|e| StorageError::TransientIo(e.kind()))?;
        let os_name = entry.file_name();
        let Some(name_str) = os_name.to_str() else {
            continue;
        };
        if !is_orphan_temp_for_target(name_str, target_name) {
            continue;
        }
        let candidate = parent_dir.join(&os_name);
        let meta = match fs::symlink_metadata(&candidate) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(StorageError::TransientIo(e.kind())),
        };
        if is_symlink_or_reparse_point(&meta) {
            return Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
                depth: 0,
            }));
        }
        if meta.is_dir() {
            return Err(StorageError::TransientIo(std::io::ErrorKind::IsADirectory));
        }
        match remove_file_with_retry(&candidate) {
            Ok(()) => removed += 1,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(StorageError::TransientIo(e.kind())),
        }
    }
    if removed > 0 {
        sync_parent_dir(parent_dir)?;
    }
    Ok(removed)
}

/// Hard byte ceiling (`64 KiB`) when reading Linux `/proc/meminfo`.
pub(crate) const MAX_PROC_MEMINFO_BYTES: u64 = 64 * 1024;

/// Reads up to `max_bytes` from Linux `/proc/meminfo` without panicking, confining `std::fs` to
/// `platform/fs/src/fs_io.rs` (`EA-01`). Returns `None` on non-Linux targets, I/O errors, or
/// ceiling overflow.
#[cfg(target_os = "linux")]
pub(crate) fn read_linux_proc_meminfo_bounded(max_bytes: u64) -> Option<Vec<u8>> {
    use std::os::unix::fs::OpenOptionsExt as _;

    let mut opts = OpenOptions::new();
    opts.read(true);
    if UNIX_O_NOFOLLOW != 0 {
        opts.custom_flags(UNIX_O_NOFOLLOW);
    }
    let file = opts.open("/proc/meminfo").ok()?;
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .ok()?;
    if (buf.len() as u64) > max_bytes {
        return None;
    }
    Some(buf)
}

#[cfg(not(target_os = "linux"))]
#[inline]
pub(crate) fn read_linux_proc_meminfo_bounded(_max_bytes: u64) -> Option<Vec<u8>> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(windows)]
    use liminika_codec::AclEnforceError;
    use liminika_codec::CounterNonceSource;
    #[cfg(windows)]
    use std::sync::atomic::{AtomicUsize, Ordering as AtomOrd};

    #[cfg(windows)]
    struct CountingAclEnforcer {
        calls: std::sync::Arc<AtomicUsize>,
    }

    #[cfg(windows)]
    impl FileAclEnforcer for CountingAclEnforcer {
        fn enforce_owner_only(&self, _path: &Path) -> Result<(), AclEnforceError> {
            self.calls.fetch_add(1, AtomOrd::SeqCst);
            Ok(())
        }

        fn verify_owner_only(&self, _path: &Path) -> Result<(), AclEnforceError> {
            self.calls.fetch_add(1, AtomOrd::SeqCst);
            Ok(())
        }
    }

    #[cfg(windows)]
    struct RejectingVerifyAclEnforcer;

    #[cfg(windows)]
    impl FileAclEnforcer for RejectingVerifyAclEnforcer {
        fn enforce_owner_only(&self, _path: &Path) -> Result<(), AclEnforceError> {
            Ok(())
        }

        fn verify_owner_only(&self, _path: &Path) -> Result<(), AclEnforceError> {
            Err(AclEnforceError::VerificationFailed)
        }
    }

    #[test]
    fn read_secret_seed_into_scrubs_output_buffer_on_limit_exceeded() {
        let dir = std::env::temp_dir().join(format!("liminika_seed_scrub_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let nonce = CounterNonceSource::new(7);

        // Positive control on Unix: overly permissive secret files (e.g., 0o644) must be rejected
        // with PermissionDenied while still scrubbing caller-owned `out`.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let permissive_path = dir.join("permissive.key");
            write_atomic_local_file(&permissive_path, &[0xABu8; 64], true, &nonce)
                .expect("write permissive");
            fs::set_permissions(&permissive_path, fs::Permissions::from_mode(0o644))
                .expect("chmod 0o644");
            let mut perm_out = vec![0xEEu8; 8];
            let perm_err = read_secret_seed_into(&permissive_path, 32, &mut perm_out).unwrap_err();
            assert_eq!(
                perm_err,
                StorageError::Acl(liminika_codec::AclEnforceError::VerificationFailed)
            );
            assert!(perm_out.is_empty());
        }

        // Owner-only file (`0o600` on Unix via `owner_only_unix = true`) reaches the size ceiling
        // check deterministically on Linux, macOS, and Windows and scrubs `out` on LimitExceeded.
        let file_path = dir.join("oversized.key");
        write_temp_and_publish(&dir, &file_path, &[0xABu8; 64], true, true, &nonce)
            .expect("write owner-only");

        #[cfg(windows)]
        {
            let mut rejected_out = vec![0xEEu8; 8];
            let acl_err = read_secret_seed_into(
                &file_path,
                32,
                &mut rejected_out,
                &RejectingVerifyAclEnforcer,
            )
            .unwrap_err();
            assert_eq!(
                acl_err,
                StorageError::Acl(AclEnforceError::VerificationFailed)
            );
            assert!(rejected_out.is_empty());

            let calls = std::sync::Arc::new(AtomicUsize::new(0));
            let ok_acl = CountingAclEnforcer {
                calls: std::sync::Arc::clone(&calls),
            };
            let mut out = vec![0xFFu8; 8];
            let err = read_secret_seed_into(&file_path, 32, &mut out, &ok_acl).unwrap_err();
            assert_eq!(err, StorageError::LimitExceeded);
            assert!(out.is_empty());
            assert_eq!(calls.load(AtomOrd::SeqCst), 1);
        }
        #[cfg(not(windows))]
        {
            let mut out = vec![0xFFu8; 8];
            let err = read_secret_seed_into(&file_path, 32, &mut out).unwrap_err();
            assert_eq!(err, StorageError::LimitExceeded);
            assert!(out.is_empty());
        }

        // Atomic create-new (`overwrite = false`) must publish via hard_link, reject existing
        // target with AlreadyExists without altering contents, and leave zero sibling temp files.
        let create_new_path = dir.join("atomic_new.bin");
        write_atomic_local_file(&create_new_path, b"first-version", false, &nonce)
            .expect("initial atomic create-new succeeds");
        assert_eq!(
            write_atomic_local_file(&create_new_path, b"second-version", false, &nonce)
                .unwrap_err(),
            StorageError::AlreadyExists
        );
        assert_eq!(fs::read(&create_new_path).unwrap(), b"first-version");

        #[cfg(windows)]
        {
            let seed_path = dir.join("atomic_seed.key");
            let calls = std::sync::Arc::new(AtomicUsize::new(0));
            let ok_acl = CountingAclEnforcer {
                calls: std::sync::Arc::clone(&calls),
            };
            write_atomic_secret_seed_checked(&seed_path, &[0x11u8; 32], false, &nonce, &ok_acl)
                .expect("initial atomic secret create-new succeeds");
            assert_eq!(
                write_atomic_secret_seed_checked(&seed_path, &[0x22u8; 32], false, &nonce, &ok_acl)
                    .unwrap_err(),
                StorageError::AlreadyExists
            );
            assert_eq!(fs::read(&seed_path).unwrap(), [0x11u8; 32]);
        }

        for entry in fs::read_dir(&dir).expect("read_dir") {
            let name = entry.expect("entry").file_name();
            let s = name.to_string_lossy();
            assert!(
                !s.contains(".tmp."),
                "leftover temp file after atomic create-new: {s}"
            );
        }

        // Missing secret seed file must return `TransientIo(NotFound)` symmetrically on all OSes
        // without misclassifying as `StorageError::Acl`.
        let missing_seed = dir.join("does_not_exist.key");
        let mut out_missing = Vec::new();
        #[cfg(windows)]
        let missing_err = {
            let calls = std::sync::Arc::new(AtomicUsize::new(0));
            let ok_acl = CountingAclEnforcer {
                calls: std::sync::Arc::clone(&calls),
            };
            let e = read_secret_seed_into(&missing_seed, 32, &mut out_missing, &ok_acl)
                .expect_err("missing seed must fail closed");
            assert_eq!(calls.load(AtomOrd::SeqCst), 0);
            e
        };
        #[cfg(not(windows))]
        let missing_err = read_secret_seed_into(&missing_seed, 32, &mut out_missing)
            .expect_err("missing seed must fail closed");
        assert_eq!(
            missing_err,
            StorageError::TransientIo(std::io::ErrorKind::NotFound)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ex04_windows_sharing_retry_ablation_proves_bounded_recovery_and_fail_closed() {
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt as _;
            use std::sync::Arc;
            use std::sync::Barrier;

            let dir = std::env::temp_dir()
                .join(format!("liminika_fs_ex04_ablation_{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create ex04 dir");
            let target = dir.join("locked_slot.bin");
            fs::write(&target, b"sealed-payload").expect("seed file");

            // 1. Real NTFS exclusive-handle contention ablation (0 retries vs bounded backoff):
            //    Hold `share_mode(0)` for 25 ms on a worker thread, proving:
            //    - 0-retry open fails immediately with ERROR_SHARING_VIOLATION (32)
            //    - `retry_windows_sharing_io` recovers cleanly once the handle drains.
            let barrier = Arc::new(Barrier::new(2));
            let lock_path = target.clone();
            let b_worker = Arc::clone(&barrier);
            let holder = std::thread::spawn(move || {
                let _exclusive = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .share_mode(0)
                    .open(&lock_path)
                    .expect("acquire exclusive share_mode(0) handle");
                b_worker.wait();
                std::thread::sleep(core::time::Duration::from_millis(25));
            });
            barrier.wait();

            let zero_retry_err = OpenOptions::new()
                .read(true)
                .open(&target)
                .expect_err("0-retry open under active share_mode(0) lock must fail");
            assert_eq!(zero_retry_err.raw_os_error(), Some(32));

            let recovered =
                retry_windows_sharing_io(false, || OpenOptions::new().read(true).open(&target));
            holder.join().expect("holder thread joined");
            assert!(
                recovered.is_ok(),
                "bounded retry_windows_sharing_io must recover once transient lock drains: {recovered:?}"
            );

            // 2. Transient ERROR_USER_MAPPED_FILE (1224) recovers cleanly without exhausting.
            let mut mapped_calls = 0usize;
            let mapped_ok = retry_windows_sharing_io(false, || -> std::io::Result<usize> {
                mapped_calls += 1;
                if mapped_calls < 3 {
                    Err(std::io::Error::from_raw_os_error(1224))
                } else {
                    Ok(mapped_calls)
                }
            })
            .expect("transient ERROR_USER_MAPPED_FILE (1224) must retry and recover");
            assert_eq!(mapped_ok, 3);

            // 3. Negative controls: non-retryable errors (NotFound, AlreadyExists) fail in
            //    strictly 1 attempt (0 retries), and permanent sharing conflict exhausts strictly
            //    after 9 attempts (1 + 8 backoffs).
            let mut non_retry_calls = 0usize;
            let nr_err = retry_windows_sharing_io(true, || -> std::io::Result<()> {
                non_retry_calls += 1;
                Err(std::io::Error::new(std::io::ErrorKind::NotFound, "missing"))
            })
            .expect_err("NotFound must not retry");
            assert_eq!(nr_err.kind(), std::io::ErrorKind::NotFound);
            assert_eq!(non_retry_calls, 1);

            let mut exists_calls = 0usize;
            let exists_err = retry_windows_sharing_io(true, || -> std::io::Result<()> {
                exists_calls += 1;
                Err(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    "exists",
                ))
            })
            .expect_err("AlreadyExists must not retry");
            assert_eq!(exists_err.kind(), std::io::ErrorKind::AlreadyExists);
            assert_eq!(exists_calls, 1);

            let mut perm_calls = 0usize;
            let perm_err = retry_windows_sharing_io(false, || -> std::io::Result<()> {
                perm_calls += 1;
                Err(std::io::Error::from_raw_os_error(32))
            })
            .expect_err("permanent sharing violation must fail closed after bounded attempts");
            assert_eq!(perm_err.raw_os_error(), Some(32));
            assert_eq!(perm_calls, 9);

            let _ = fs::remove_dir_all(&dir);
        }
        #[cfg(not(windows))]
        {
            let missing = Path::new("/nonexistent_liminika_ex04_probe_path");
            assert_eq!(
                read_bounded_file(missing, 64).unwrap_err(),
                StorageError::TransientIo(std::io::ErrorKind::NotFound)
            );
        }
    }

    #[test]
    fn write_atomic_local_file_fast_fails_without_temp_churn_on_no_overwrite_and_dir() {
        struct CountingNonceSource {
            inner: CounterNonceSource,
            calls: std::sync::atomic::AtomicUsize,
        }
        impl TempNonceSource for CountingNonceSource {
            fn next_nonce_16(&self) -> Result<[u8; 16], liminika_codec::CryptoError> {
                self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                self.inner.next_nonce_16()
            }
            fn next_nonce_24(&self) -> Result<[u8; 24], liminika_codec::CryptoError> {
                self.inner.next_nonce_24()
            }
            fn next_random_32(&self) -> Result<[u8; 32], liminika_codec::CryptoError> {
                self.inner.next_random_32()
            }
        }

        let dir = std::env::temp_dir().join(format!("liminika_fs_no_churn_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");

        let target = dir.join("existing.lmnk");
        let nonce = CountingNonceSource {
            inner: CounterNonceSource::new(101),
            calls: std::sync::atomic::AtomicUsize::new(0),
        };
        write_atomic_local_file(&target, b"initial", false, &nonce).expect("initial create");
        assert_eq!(nonce.calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        // `!overwrite` against an existing target must fail closed BEFORE allocating a temp nonce.
        assert_eq!(
            write_atomic_local_file(&target, b"clobber", false, &nonce).unwrap_err(),
            StorageError::AlreadyExists
        );
        assert_eq!(
            nonce.calls.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "!overwrite fast-fail must not create or churn sibling temp files"
        );
        assert_eq!(fs::read(&target).unwrap(), b"initial");

        // Directory target fails closed with IsADirectory BEFORE allocating a temp nonce.
        let sub_dir = dir.join("dir_target");
        fs::create_dir_all(&sub_dir).expect("mkdir sub_dir");
        assert_eq!(
            write_atomic_local_file(&sub_dir, b"bytes", true, &nonce).unwrap_err(),
            StorageError::TransientIo(std::io::ErrorKind::IsADirectory)
        );
        assert_eq!(nonce.calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        // `overwrite = true` cleanly replaces target using one new temp nonce.
        write_atomic_local_file(&target, b"updated", true, &nonce).expect("overwrite");
        assert_eq!(nonce.calls.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert_eq!(fs::read(&target).unwrap(), b"updated");

        // Failing TempNonceSource maps deterministically to IntegrityUndefined(RngFailed).
        struct FailingNonceSource;
        impl TempNonceSource for FailingNonceSource {
            fn next_nonce_16(&self) -> Result<[u8; 16], liminika_codec::CryptoError> {
                Err(liminika_codec::CryptoError::RngFailed)
            }
            fn next_nonce_24(&self) -> Result<[u8; 24], liminika_codec::CryptoError> {
                Err(liminika_codec::CryptoError::RngFailed)
            }
            fn next_random_32(&self) -> Result<[u8; 32], liminika_codec::CryptoError> {
                Err(liminika_codec::CryptoError::RngFailed)
            }
        }
        assert_eq!(
            write_atomic_local_file(&dir.join("rng_fail.lmnk"), b"x", false, &FailingNonceSource)
                .unwrap_err(),
            StorageError::IntegrityUndefined(IntegrityFailureKind::RngFailed)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn owner_only_append_file_enforces_acl_symlink_and_byte_ceiling() {
        let dir =
            std::env::temp_dir().join(format!("liminika_append_file_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let nonce = CounterNonceSource::new(41);
        let log_path = dir.join("telemetry.ndjson");

        #[cfg(windows)]
        let open_ok = |p: &Path, cap: u64| {
            let calls = std::sync::Arc::new(AtomicUsize::new(0));
            let ok_acl = CountingAclEnforcer { calls };
            OwnerOnlyAppendFile::open_or_create(p, cap, &nonce, &ok_acl)
        };
        #[cfg(not(windows))]
        let open_ok = |p: &Path, cap: u64| OwnerOnlyAppendFile::open_or_create(p, cap, &nonce);

        // Zero ceiling and directory targets fail closed immediately.
        assert_eq!(
            open_ok(&log_path, 0).unwrap_err(),
            StorageError::LimitExceeded
        );
        assert_eq!(
            open_ok(&dir, 128).unwrap_err(),
            StorageError::TransientIo(std::io::ErrorKind::InvalidInput)
        );

        // Create new file, append bounded line, reject control bytes and ceiling overflow.
        let mut handle = open_ok(&log_path, 24).expect("create owner-only append file");
        assert_eq!(handle.bytes_written(), 0);
        assert_eq!(handle.max_bytes(), 24);
        handle.append_line(br#"{"step":0}"#).expect("append line 1");
        assert_eq!(handle.bytes_written(), 11);
        assert_eq!(
            handle.append_line(b"").unwrap_err(),
            StorageError::TransientIo(std::io::ErrorKind::InvalidInput)
        );
        assert_eq!(
            handle.append_line(b"line\nbreak").unwrap_err(),
            StorageError::TransientIo(std::io::ErrorKind::InvalidInput)
        );
        // 11 + 14 (13 + '\n') = 25 > 24 -> fail closed without writing partial bytes.
        assert_eq!(
            handle.append_line(b"0123456789abc").unwrap_err(),
            StorageError::LimitExceeded
        );
        assert_eq!(handle.bytes_written(), 11);
        handle.flush().expect("flush");
        drop(handle);

        // Reopen existing owner-only file and append a second line up to exact 24 B ceiling.
        let mut reopened = open_ok(&log_path, 24).expect("reopen existing owner-only file");
        assert_eq!(reopened.bytes_written(), 11);
        assert_eq!(reopened.remaining_bytes(), 13);
        assert!(reopened.can_append_line(12));
        assert!(!reopened.can_append_line(13));
        assert!(!reopened.can_append_line(0));
        reopened
            .append_line(br#"{"step":100}"#)
            .expect("append line 2 hitting exact 24 B");
        assert_eq!(reopened.bytes_written(), 24);
        assert_eq!(reopened.remaining_bytes(), 0);
        // Verify rollback truncation (`set_len`) succeeds on the open handle across all OSes
        // (including Windows, where `FILE_WRITE_DATA` + `share_mode(1)` replaces bare append).
        reopened
            .file
            .set_len(24)
            .expect("set_len must succeed on open OwnerOnlyAppendFile handle");
        reopened.flush().expect("flush 2");
        drop(reopened);

        let content = fs::read_to_string(&log_path).expect("read back log");
        assert_eq!(content, "{\"step\":0}\n{\"step\":100}\n");

        // Non-owner-only existing file must be rejected fail-closed.
        #[cfg(windows)]
        {
            let err = OwnerOnlyAppendFile::open_or_create(
                &log_path,
                64,
                &nonce,
                &RejectingVerifyAclEnforcer,
            )
            .unwrap_err();
            assert_eq!(err, StorageError::Acl(AclEnforceError::VerificationFailed));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let perm_path = dir.join("world_readable.ndjson");
            fs::write(&perm_path, b"seed\n").expect("write world readable");
            fs::set_permissions(&perm_path, fs::Permissions::from_mode(0o644)).expect("chmod 644");
            let err = OwnerOnlyAppendFile::open_or_create(&perm_path, 64, &nonce).unwrap_err();
            assert_eq!(
                err,
                StorageError::Acl(liminika_codec::AclEnforceError::VerificationFailed)
            );

            let link_path = dir.join("link.ndjson");
            std::os::unix::fs::symlink(&log_path, &link_path).expect("symlink");
            assert!(matches!(
                OwnerOnlyAppendFile::open_or_create(&link_path, 64, &nonce),
                Err(StorageError::PathGuard(
                    PathGuardError::SymlinkComponent { .. }
                ))
            ));
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
