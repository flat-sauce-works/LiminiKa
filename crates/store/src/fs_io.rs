// name: crates/store/src/fs_io.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thin physical filesystem I/O shell for `liminika-store` (`Rank 2`, `0` `Rank 0` imports).
//!
//! Confines all `std::fs`, `std::os`, `std::env`, and `std::process` operations into one pure-byte
//! shell alongside [`crate::path_guard`]:
//! - `PathOpenGuard` regular-file opens (`symlink_metadata` pre-check blocking symlinks/FIFOs,
//!   platform `O_NOFOLLOW` / `FILE_FLAG_OPEN_REPARSE_POINT`, post-open `fstat` regular-file and
//!   Unix `0o600` mode verification).
//! - Ancestor-verified step-by-step directory creation rejecting symlink/reparse ancestors before
//!   creating missing directories.
//! - Atomic sibling CSPRNG temp-file writes (`getrandom`, `create_new`, `sync_all`, symlink/reparse
//!   verification, owner-only permissions on local state/secret files, and retry-backed rename on
//!   Windows sharing/lock violations).
//! - Platform-hardened secret seed writes (Unix `0o600` mode; Windows `SystemRoot`-validated
//!   `whoami.exe` + `icacls.exe` owner-only ACL with exclusive `share_mode(0)` and post-ACL
//!   verification).
//! - Fail-closed `.corrupt` quarantine with symlink/reparse and directory protection.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use zeroize::Zeroizing;

use crate::path_guard::{
    PathGuardError, is_symlink_or_reparse_point, reject_deepest_existing_ancestor_reparse,
    reject_symlink_or_reparse_at, validate_confined_relative_path, validate_local_output_path,
};

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
const MAX_TEMP_CREATE_ATTEMPTS: usize = 16;

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
const UNIX_O_NOFOLLOW: i32 = 0x0001_0000;
#[cfg(all(
    target_os = "linux",
    not(any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "sparc",
        target_arch = "sparc64"
    ))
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
        all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")),
        all(
            target_os = "linux",
            not(any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "sparc",
                target_arch = "sparc64"
            ))
        )
    ))
))]
const UNIX_O_NOFOLLOW: i32 = 0;

/// Structured fail-closed error returned by exported `liminika-store` thin-shell file operations
/// (`Copy`, zero raw strings or host paths).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LocalFileIoError {
    /// Path failed Track A or Track B validation or traversed a symlink/reparse point.
    PathGuard(PathGuardError),
    /// Target file already exists when `overwrite == false`.
    AlreadyExists,
    /// Read payload exceeded the caller-supplied byte ceiling.
    LimitExceeded,
    /// Underlying OS I/O or entropy error exposing strictly its coarse [`std::io::ErrorKind`].
    Io {
        /// Standard I/O error kind.
        kind: std::io::ErrorKind,
    },
}

impl fmt::Display for LocalFileIoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PathGuard(e) => write!(f, "path guard error: {e}"),
            Self::AlreadyExists => f.write_str("target file already exists"),
            Self::LimitExceeded => f.write_str("file exceeds configured byte ceiling"),
            Self::Io { kind } => write!(f, "local file I/O error: {kind:?}"),
        }
    }
}

impl std::error::Error for LocalFileIoError {}

impl From<PathGuardError> for LocalFileIoError {
    fn from(err: PathGuardError) -> Self {
        Self::PathGuard(err)
    }
}

/// Crate-internal error returned by the thin filesystem shell before mapping into public store
/// error types.
pub(crate) enum FsIoError {
    PathGuard(PathGuardError),
    Rng(String),
    LimitExceeded,
    NotFound(String),
    Io(String),
    IoKind(std::io::ErrorKind, String),
}

impl From<PathGuardError> for FsIoError {
    fn from(err: PathGuardError) -> Self {
        Self::PathGuard(err)
    }
}

impl From<FsIoError> for LocalFileIoError {
    fn from(err: FsIoError) -> Self {
        match err {
            FsIoError::PathGuard(pg) => Self::PathGuard(pg),
            FsIoError::Rng(_) | FsIoError::Io(_) => Self::Io {
                kind: std::io::ErrorKind::Other,
            },
            FsIoError::LimitExceeded => Self::LimitExceeded,
            FsIoError::NotFound(_) => Self::Io {
                kind: std::io::ErrorKind::NotFound,
            },
            FsIoError::IoKind(kind, _) => Self::Io { kind },
        }
    }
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
            let _ = fs::remove_file(&self.path);
        }
    }
}

pub(crate) fn parent_dir_for_save(path: &Path) -> &Path {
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

fn next_csprng_temp_path(parent_dir: &Path, target: &Path) -> Result<PathBuf, FsIoError> {
    let mut nonce = [0u8; 8];
    getrandom::fill(&mut nonce).map_err(|e| FsIoError::Rng(format!("getrandom failed: {e}")))?;
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let stem = target.file_name().and_then(|n| n.to_str()).unwrap_or("tmp");
    let file_name = format!(
        ".{stem}.tmp.{}.{}.{:016x}",
        std::process::id(),
        seq,
        u64::from_le_bytes(nonce),
    );
    Ok(parent_dir.join(file_name))
}

/// Ensures `dir` exists as a real non-symlink/non-reparse directory, checking the deepest existing
/// ancestor BEFORE creating any missing child directories step-by-step.
fn ensure_safe_dir_all(dir: &Path) -> Result<(), FsIoError> {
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
                if is_symlink_or_reparse_point(&meta) {
                    return Err(FsIoError::PathGuard(PathGuardError::SymlinkComponent {
                        depth: 0,
                    }));
                }
                if !meta.is_dir() {
                    return Err(FsIoError::IoKind(
                        std::io::ErrorKind::AlreadyExists,
                        format!("directory ancestor '{}' is not a directory", base.display()),
                    ));
                }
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
            Err(e) => return Err(FsIoError::IoKind(e.kind(), e.to_string())),
        }
    }

    let mut cur = base.to_path_buf();
    for (idx, seg) in missing_tail.into_iter().rev().enumerate() {
        cur.push(&seg);
        match fs::create_dir(&cur) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(FsIoError::IoKind(e.kind(), e.to_string())),
        }
        reject_symlink_or_reparse_at(&cur, idx + 1)?;
    }

    let final_meta =
        fs::symlink_metadata(dir).map_err(|e| FsIoError::IoKind(e.kind(), e.to_string()))?;
    if is_symlink_or_reparse_point(&final_meta) {
        return Err(FsIoError::PathGuard(PathGuardError::SymlinkComponent {
            depth: 0,
        }));
    }
    if !final_meta.is_dir() {
        return Err(FsIoError::IoKind(
            std::io::ErrorKind::InvalidInput,
            format!("parent path '{}' is not a directory", dir.display()),
        ));
    }
    Ok(())
}

/// Unified `PathOpenGuard`: opens an existing regular file without following symlinks/reparse
/// points and without blocking on FIFOs/special files.
fn open_regular_file_nofollow(
    path: &Path,
    label: &str,
    require_owner_only_unix: bool,
) -> Result<File, FsIoError> {
    let pre_meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(FsIoError::NotFound(e.to_string()));
        }
        Err(e) => return Err(FsIoError::IoKind(e.kind(), e.to_string())),
    };
    if is_symlink_or_reparse_point(&pre_meta) {
        return Err(FsIoError::PathGuard(PathGuardError::SymlinkComponent {
            depth: 0,
        }));
    }
    if !pre_meta.file_type().is_file() {
        return Err(FsIoError::IoKind(
            std::io::ErrorKind::InvalidInput,
            format!("target '{label}' is not a regular file"),
        ));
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
        OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)
    };
    #[cfg(not(any(unix, windows)))]
    let open_res = File::open(path);

    let file = match open_res {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(FsIoError::NotFound(e.to_string()));
        }
        Err(e) => return Err(FsIoError::IoKind(e.kind(), e.to_string())),
    };

    let fd_meta = file
        .metadata()
        .map_err(|e| FsIoError::IoKind(e.kind(), e.to_string()))?;
    if is_symlink_or_reparse_point(&fd_meta) {
        return Err(FsIoError::PathGuard(PathGuardError::SymlinkComponent {
            depth: 0,
        }));
    }
    if !fd_meta.file_type().is_file() {
        return Err(FsIoError::IoKind(
            std::io::ErrorKind::InvalidInput,
            format!("opened target '{label}' is not a regular file"),
        ));
    }
    #[cfg(unix)]
    if require_owner_only_unix {
        use std::os::unix::fs::PermissionsExt as _;
        if (fd_meta.permissions().mode() & 0o077) != 0 {
            return Err(FsIoError::IoKind(
                std::io::ErrorKind::PermissionDenied,
                format!("secret key file '{label}' has overly permissive group/other permissions"),
            ));
        }
    }
    #[cfg(not(unix))]
    let _ = require_owner_only_unix;

    Ok(file)
}

/// Renames `from` onto `to`, retrying transient Windows sharing/lock violations.
pub(crate) fn rename_with_retry(from: &Path, to: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        const MAX_ATTEMPTS: usize = 5;
        const ERROR_SHARING_VIOLATION: i32 = 32;
        const ERROR_LOCK_VIOLATION: i32 = 33;
        let mut last_err = None;
        for attempt in 0..MAX_ATTEMPTS {
            match fs::rename(from, to) {
                Ok(()) => return Ok(()),
                Err(e)
                    if (e.kind() == std::io::ErrorKind::PermissionDenied
                        || matches!(
                            e.raw_os_error(),
                            Some(ERROR_SHARING_VIOLATION | ERROR_LOCK_VIOLATION)
                        ))
                        && attempt + 1 < MAX_ATTEMPTS =>
                {
                    last_err = Some(e);
                    std::thread::sleep(std::time::Duration::from_millis((attempt as u64 + 1) * 5));
                }
                Err(e) => return Err(e),
            }
        }
        Err(last_err.unwrap_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "rename retry exhausted",
            )
        }))
    }
    #[cfg(not(windows))]
    {
        fs::rename(from, to)
    }
}

/// Returns `true` when `a` and `b` refer to the same existing filesystem object (Unix `(dev, ino)`
/// identity check; `false` on platforms without inode identity or when either path does not exist).
#[must_use]
pub fn same_existing_file_identity(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        match (fs::metadata(a), fs::metadata(b)) {
            (Ok(ma), Ok(mb)) => ma.dev() == mb.dev() && ma.ino() == mb.ino(),
            _ => false,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (a, b);
        false
    }
}

/// Validates `path` via Track B path guard + `PathOpenGuard` and reads up to `max_bytes` into a
/// `Vec<u8>`.
pub(crate) fn read_bounded_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>, FsIoError> {
    validate_local_output_path(path)?;
    let label = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let file = open_regular_file_nofollow(path, label, false)?;
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| FsIoError::IoKind(e.kind(), e.to_string()))?;
    if (buf.len() as u64) > max_bytes {
        return Err(FsIoError::LimitExceeded);
    }
    Ok(buf)
}

/// Validates `path` via Track B path guard + `PathOpenGuard` (enforcing Unix `0o600` owner-only
/// permissions for secret key files) and reads up to `max_bytes` into a zeroizing buffer.
pub(crate) fn read_secret_seed_file_zeroizing(
    path: &Path,
    max_bytes: u64,
) -> Result<Zeroizing<Vec<u8>>, FsIoError> {
    validate_local_output_path(path)?;
    let label = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("signing_key");
    let file = open_regular_file_nofollow(path, label, true)?;
    let mut buf = Zeroizing::new(Vec::new());
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| FsIoError::IoKind(e.kind(), e.to_string()))?;
    if (buf.len() as u64) > max_bytes {
        return Err(FsIoError::LimitExceeded);
    }
    Ok(buf)
}

/// Validates a confined relative path under `root` and reads up to `max_bytes` via `PathOpenGuard`.
///
/// Returns `Ok(None)` when the target file does not exist (`ErrorKind::NotFound`).
pub(crate) fn read_confined_bounded_file(
    root: &Path,
    rel_path: &str,
    max_bytes: u64,
) -> Result<Option<(PathBuf, Vec<u8>)>, FsIoError> {
    let target = validate_confined_relative_path(root, rel_path)?;
    let label = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("state");
    let file = match open_regular_file_nofollow(&target, label, false) {
        Ok(f) => f,
        Err(FsIoError::NotFound(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| FsIoError::IoKind(e.kind(), e.to_string()))?;
    if (bytes.len() as u64) > max_bytes {
        return Err(FsIoError::LimitExceeded);
    }
    Ok(Some((target, bytes)))
}

/// Validates a confined relative path beneath `root` and reads up to `max_bytes` from a regular
/// non-symlink file via `PathOpenGuard`.
///
/// # Errors
/// Returns [`LocalFileIoError`] on path guard rejection, symlink/non-regular target, size cap
/// violation, or OS I/O failure.
pub fn read_confined_regular_file(
    root: &Path,
    rel_path: &str,
    max_bytes: u64,
) -> Result<Vec<u8>, LocalFileIoError> {
    let target = validate_confined_relative_path(root, rel_path)?;
    let label = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("confined");
    let file = open_regular_file_nofollow(&target, label, false)?;
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| LocalFileIoError::Io { kind: e.kind() })?;
    if (bytes.len() as u64) > max_bytes {
        return Err(LocalFileIoError::LimitExceeded);
    }
    Ok(bytes)
}

fn create_csprng_temp_file(
    parent_dir: &Path,
    target: &Path,
    owner_only_unix: bool,
) -> Result<(PathBuf, File), FsIoError> {
    for _ in 0..MAX_TEMP_CREATE_ATTEMPTS {
        let candidate = next_csprng_temp_path(parent_dir, target)?;
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        if owner_only_unix {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        #[cfg(not(unix))]
        let _ = owner_only_unix;

        match opts.open(&candidate) {
            Ok(file) => {
                #[cfg(unix)]
                if owner_only_unix {
                    use std::os::unix::fs::PermissionsExt as _;
                    file.set_permissions(fs::Permissions::from_mode(0o600))
                        .map_err(|e| FsIoError::IoKind(e.kind(), e.to_string()))?;
                }
                return Ok((candidate, file));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(FsIoError::IoKind(e.kind(), e.to_string())),
        }
    }
    Err(FsIoError::IoKind(
        std::io::ErrorKind::AlreadyExists,
        format!(
            "failed to allocate unique CSPRNG temp file next to '{}'",
            target.display()
        ),
    ))
}

fn write_atomic_csprng_file(
    path: &Path,
    bytes: &[u8],
    owner_only_unix: bool,
) -> Result<(), FsIoError> {
    reject_symlink_or_reparse_at(path, 0)?;
    let parent_dir = parent_dir_for_save(path);
    ensure_safe_dir_all(parent_dir)?;

    let (tmp_path, file) = create_csprng_temp_file(parent_dir, path, owner_only_unix)?;
    // Declare guard BEFORE binding `file` inside the inner scope so `file` is closed before
    // `TempFileGuard::drop` removes `tmp_path` on error (required on Windows).
    let mut guard = TempFileGuard::armed(tmp_path.clone());
    {
        let mut file = file;
        file.write_all(bytes)
            .map_err(|e| FsIoError::IoKind(e.kind(), e.to_string()))?;
        file.sync_all()
            .map_err(|e| FsIoError::IoKind(e.kind(), e.to_string()))?;
    }

    reject_symlink_or_reparse_at(path, 0)?;
    rename_with_retry(&tmp_path, path).map_err(|e| FsIoError::IoKind(e.kind(), e.to_string()))?;
    guard.disarm();
    Ok(())
}

/// Validates `path` via Track B path guard and writes `bytes` safely without following symlinks or
/// Windows NTFS reparse points.
///
/// When `overwrite == false`, fails closed with [`LocalFileIoError::AlreadyExists`] using atomic
/// `create_new(true)`. When `overwrite == true`, writes to a CSPRNG sibling temporary file,
/// flushes with `sync_all()`, re-verifies no symlink/reparse point exists at `path`, and replaces
/// `path` atomically.
///
/// # Errors
/// Returns [`LocalFileIoError`] on path guard/symlink rejection, existing target when
/// `!overwrite`, or filesystem I/O error.
pub fn write_atomic_local_file(
    path: &Path,
    bytes: &[u8],
    overwrite: bool,
) -> Result<(), LocalFileIoError> {
    validate_local_output_path(path)?;
    reject_symlink_or_reparse_at(path, 0)?;
    let parent_dir = parent_dir_for_save(path);
    ensure_safe_dir_all(parent_dir)?;

    if !overwrite {
        let mut file = match OpenOptions::new().write(true).create_new(true).open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                return Err(LocalFileIoError::AlreadyExists);
            }
            Err(e) => {
                return Err(LocalFileIoError::Io { kind: e.kind() });
            }
        };
        file.write_all(bytes)
            .map_err(|e| LocalFileIoError::Io { kind: e.kind() })?;
        file.sync_all()
            .map_err(|e| LocalFileIoError::Io { kind: e.kind() })?;
        return Ok(());
    }

    write_atomic_csprng_file(path, bytes, false)?;
    Ok(())
}

/// Validates `rel_path` beneath `root`, ensures `root` and relative parent directories exist
/// without traversing symlinks/reparse points, and atomically writes `bytes` via a CSPRNG sibling
/// temp file.
///
/// # Errors
/// Returns [`LocalFileIoError`] on path guard/symlink rejection or filesystem I/O error.
pub fn write_atomic_confined_file(
    root: &Path,
    rel_path: &str,
    bytes: &[u8],
) -> Result<PathBuf, LocalFileIoError> {
    if root.as_os_str().is_empty() {
        return Err(LocalFileIoError::PathGuard(PathGuardError::EmptyPath));
    }
    ensure_safe_dir_all(root)?;
    let target = validate_confined_relative_path(root, rel_path)?;
    write_atomic_csprng_file(&target, bytes, false)?;
    Ok(target)
}

/// Validates `path` via Track B path guard and verifies it is safe to write (rejecting any
/// symlink/reparse point, directory, or existing file when `overwrite == false`).
///
/// # Errors
/// Returns [`LocalFileIoError`] on path guard rejection, symlink/reparse point, existing file when
/// `!overwrite`, or filesystem I/O error.
pub fn ensure_local_output_creatable(path: &Path, overwrite: bool) -> Result<(), LocalFileIoError> {
    validate_local_output_path(path)?;
    reject_symlink_or_reparse_at(path, 0)?;
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if is_symlink_or_reparse_point(&meta) {
                return Err(LocalFileIoError::PathGuard(
                    PathGuardError::SymlinkComponent { depth: 0 },
                ));
            }
            if meta.is_dir() {
                return Err(LocalFileIoError::Io {
                    kind: std::io::ErrorKind::IsADirectory,
                });
            }
            if !overwrite {
                return Err(LocalFileIoError::AlreadyExists);
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(LocalFileIoError::Io { kind: e.kind() }),
    }
}

/// Atomically writes `bytes` to a Track-B-validated local output path using a CSPRNG sibling temp
/// file, `sync_all`, symlink/reparse checks, and `rename_with_retry`.
///
/// When `overwrite == false`, fails closed with `AlreadyExists` via atomic `create_new(true)`.
pub(crate) fn write_atomic_key_public_checked(
    path: &Path,
    _default_label: &str,
    bytes: &[u8],
    overwrite: bool,
) -> Result<(), FsIoError> {
    if !overwrite {
        write_atomic_local_file(path, bytes, false).map_err(|e| match e {
            LocalFileIoError::PathGuard(pg) => FsIoError::PathGuard(pg),
            LocalFileIoError::AlreadyExists => FsIoError::IoKind(
                std::io::ErrorKind::AlreadyExists,
                "target key file already exists".to_string(),
            ),
            LocalFileIoError::LimitExceeded => FsIoError::LimitExceeded,
            LocalFileIoError::Io { kind } => {
                FsIoError::IoKind(kind, format!("local key write error: {kind:?}"))
            }
        })?;
        return Ok(());
    }
    validate_local_output_path(path)?;
    write_atomic_csprng_file(path, bytes, false)
}

/// Atomically writes `bytes` to a Track-B-validated local output path using a CSPRNG sibling temp
/// file, `sync_all`, symlink/reparse checks, and `rename_with_retry`.
pub(crate) fn write_atomic_key_public(
    path: &Path,
    default_label: &str,
    bytes: &[u8],
) -> Result<(), FsIoError> {
    write_atomic_key_public_checked(path, default_label, bytes, true)
}

/// Atomically writes a serialized package buffer to `output` with path validation, symlink/reparse
/// rejection, CSPRNG sibling temp-file `sync_all`, and retry-backed atomic rename.
pub(crate) fn write_atomic_package_file(
    output: &Path,
    _default_label: &str,
    bytes: &[u8],
) -> Result<(), FsIoError> {
    validate_local_output_path(output)?;
    write_atomic_csprng_file(output, bytes, false)
}

/// Atomically writes confined `.lmnkl` state bytes beneath `root_dir/rel_path`, cleaning stale
/// legacy `.tmp` siblings while rejecting symlink/reparse targets and enforcing owner-only (`0600`)
/// permissions on Unix.
pub(crate) fn write_atomic_confined_state(
    root_dir: &Path,
    rel_path: &str,
    _ext_tag: &str,
    encoded: &[u8],
) -> Result<PathBuf, FsIoError> {
    let target = validate_confined_relative_path(root_dir, rel_path)?;
    reject_symlink_or_reparse_at(&target, 0)?;

    let legacy_tmp = append_suffix(&target, ".tmp");
    reject_symlink_or_reparse_at(&legacy_tmp, 0)?;
    if let Ok(meta) = fs::symlink_metadata(&legacy_tmp) {
        if meta.is_dir() {
            return Err(FsIoError::Io(format!(
                "legacy temp path '{}' is a directory",
                legacy_tmp.display()
            )));
        }
        fs::remove_file(&legacy_tmp).map_err(|e| FsIoError::Io(e.to_string()))?;
    }

    write_atomic_csprng_file(&target, encoded, true)?;
    Ok(target)
}

/// Quarantines a corrupted or tampered state file to `<target>.corrupt`, refusing symlink,
/// reparse-point, or directory destinations.
pub(crate) fn quarantine_corrupt_file(target: &Path) {
    let corrupt_path = append_suffix(target, ".corrupt");
    if reject_symlink_or_reparse_at(&corrupt_path, 0).is_err() {
        return;
    }
    if let Ok(meta) = fs::symlink_metadata(&corrupt_path) {
        if meta.is_dir() {
            return;
        }
        let _ = fs::remove_file(&corrupt_path);
    }
    let _ = rename_with_retry(target, &corrupt_path);
}

/// Quarantines a confined relative file path under `root_dir` to `.corrupt` if it resolves safely.
pub(crate) fn quarantine_corrupt_confined(root_dir: &Path, rel_path: &str) {
    if let Ok(target) = validate_confined_relative_path(root_dir, rel_path) {
        quarantine_corrupt_file(&target);
    }
}

/// Atomically writes a secret signing seed with platform owner-only ACL / permission hardening.
pub(crate) fn write_atomic_secret_seed(path: &Path, seed: &[u8]) -> Result<(), FsIoError> {
    write_atomic_secret_seed_checked(path, seed, true)
}

/// Atomically writes a secret signing seed with platform owner-only ACL / permission hardening,
/// refusing to overwrite any existing file when `overwrite == false` and always rejecting
/// symlinks/reparse points.
pub(crate) fn write_atomic_secret_seed_checked(
    path: &Path,
    seed: &[u8],
    overwrite: bool,
) -> Result<(), FsIoError> {
    validate_local_output_path(path)?;
    reject_symlink_or_reparse_at(path, 0)?;
    if !overwrite {
        match fs::symlink_metadata(path) {
            Ok(_) => {
                return Err(FsIoError::IoKind(
                    std::io::ErrorKind::AlreadyExists,
                    "target secret key file already exists".to_string(),
                ));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(FsIoError::IoKind(e.kind(), e.to_string())),
        }
    }
    let parent_dir = parent_dir_for_save(path);
    ensure_safe_dir_all(parent_dir)?;
    write_secret_seed_platform(parent_dir, path, seed, overwrite)
}

#[cfg(unix)]
fn write_secret_seed_platform(
    parent_dir: &Path,
    path: &Path,
    seed: &[u8],
    overwrite: bool,
) -> Result<(), FsIoError> {
    let (tmp_path, file) = create_csprng_temp_file(parent_dir, path, true)?;
    let mut guard = TempFileGuard::armed(tmp_path.clone());
    {
        let mut file = file;
        file.write_all(seed)
            .map_err(|e| FsIoError::Io(e.to_string()))?;
        file.sync_all().map_err(|e| FsIoError::Io(e.to_string()))?;
    }
    reject_symlink_or_reparse_at(path, 0)?;
    if !overwrite {
        fs::hard_link(&tmp_path, path).map_err(|e| FsIoError::IoKind(e.kind(), e.to_string()))?;
        let _ = fs::remove_file(&tmp_path);
    } else {
        fs::rename(&tmp_path, path).map_err(|e| FsIoError::Io(e.to_string()))?;
    }
    guard.disarm();
    Ok(())
}

#[cfg(windows)]
pub(crate) fn resolve_system32_tool(tool_name: &str) -> Result<PathBuf, FsIoError> {
    use std::path::Component;

    let sys_root = std::env::var_os("SystemRoot").ok_or_else(|| {
        FsIoError::Io(
            "SystemRoot environment variable is unset; cannot apply owner-only ACL".to_string(),
        )
    })?;
    let sys_root_str = sys_root.to_str().ok_or_else(|| {
        FsIoError::Io("SystemRoot environment variable contains non-UTF-8 characters".to_string())
    })?;
    let bytes = sys_root_str.as_bytes();
    if bytes.len() < 3
        || !bytes[0].is_ascii_alphabetic()
        || bytes[1] != b':'
        || !matches!(bytes[2], b'\\' | b'/')
        || sys_root_str.starts_with(r"\\")
        || sys_root_str.starts_with("//")
        || sys_root_str.chars().any(char::is_control)
    {
        return Err(FsIoError::Io(
            "SystemRoot must be an absolute local drive path without UNC or control characters"
                .to_string(),
        ));
    }

    let root_path = Path::new(sys_root_str);
    let mut cur = PathBuf::new();
    let mut depth = 0usize;
    for comp in root_path.components() {
        match comp {
            Component::Prefix(_) | Component::RootDir => cur.push(comp.as_os_str()),
            Component::Normal(seg) => {
                cur.push(seg);
                depth = depth.saturating_add(1);
                reject_symlink_or_reparse_at(&cur, depth)?;
            }
            Component::CurDir | Component::ParentDir => {
                return Err(FsIoError::Io(
                    "SystemRoot must not contain relative `.` or `..` components".to_string(),
                ));
            }
        }
    }

    cur.push("System32");
    depth = depth.saturating_add(1);
    reject_symlink_or_reparse_at(&cur, depth)?;
    cur.push(tool_name);
    depth = depth.saturating_add(1);
    reject_symlink_or_reparse_at(&cur, depth)?;

    let meta = fs::symlink_metadata(&cur).map_err(|e| {
        FsIoError::Io(format!(
            "required system utility '{}' cannot be inspected: {e}",
            cur.display()
        ))
    })?;
    if is_symlink_or_reparse_point(&meta) || !meta.file_type().is_file() {
        return Err(FsIoError::Io(format!(
            "required system utility '{}' is not a regular non-reparse executable",
            cur.display()
        )));
    }
    Ok(cur)
}

#[cfg(any(windows, test))]
pub(crate) fn parse_whoami_csv_sid(raw: &[u8]) -> Result<String, FsIoError> {
    const MAX_SID_BYTES: usize = 184;

    let mut end = raw.len();
    while end > 0 && matches!(raw[end - 1], b' ' | b'\t' | b'\r' | b'\n') {
        end -= 1;
    }
    let trimmed = &raw[..end];
    if trimmed.is_empty() || trimmed[trimmed.len() - 1] != b'"' {
        return Err(FsIoError::Io(
            "unexpected whoami CSV output format".to_string(),
        ));
    }
    if trimmed.contains(&b'\n') {
        return Err(FsIoError::Io(
            "expected single-line whoami CSV output".to_string(),
        ));
    }
    let without_trailing_quote = &trimmed[..trimmed.len() - 1];
    let Some(open_quote) = without_trailing_quote.iter().rposition(|&b| b == b'"') else {
        return Err(FsIoError::Io(
            "missing opening quote around SID in whoami CSV output".to_string(),
        ));
    };
    if open_quote < 3
        || without_trailing_quote[open_quote - 1] != b','
        || without_trailing_quote[open_quote - 2] != b'"'
        || without_trailing_quote[0] != b'"'
    {
        return Err(FsIoError::Io(
            "malformed account/SID delimiter in whoami CSV output".to_string(),
        ));
    }

    let sid_bytes = &without_trailing_quote[open_quote + 1..];
    if sid_bytes.len() > MAX_SID_BYTES || !sid_bytes.starts_with(b"S-1-") {
        return Err(FsIoError::Io(
            "invalid Windows owner SID prefix from whoami".to_string(),
        ));
    }
    let mut sub_count = 0usize;
    for part in sid_bytes[4..].split(|&b| b == b'-') {
        if part.is_empty() || !part.iter().all(u8::is_ascii_digit) {
            return Err(FsIoError::Io(
                "invalid Windows owner SID sub-authority from whoami".to_string(),
            ));
        }
        sub_count += 1;
    }
    if sub_count < 2 {
        return Err(FsIoError::Io(
            "truncated Windows owner SID from whoami".to_string(),
        ));
    }

    let sid = std::str::from_utf8(sid_bytes)
        .map_err(|_| FsIoError::Io("non-ASCII Windows owner SID".to_string()))?;
    Ok(sid.to_string())
}

#[cfg(windows)]
fn current_windows_owner_sid(whoami_exe: &Path) -> Result<String, FsIoError> {
    let output = std::process::Command::new(whoami_exe)
        .args(["/user", "/fo", "csv", "/nh"])
        .output()
        .map_err(|e| FsIoError::Io(format!("failed to execute whoami.exe: {e}")))?;
    if !output.status.success() {
        return Err(FsIoError::Io(format!(
            "whoami.exe exited with status {}",
            output.status
        )));
    }
    parse_whoami_csv_sid(&output.stdout)
}

#[cfg(windows)]
fn write_secret_seed_platform(
    parent_dir: &Path,
    path: &Path,
    seed: &[u8],
    overwrite: bool,
) -> Result<(), FsIoError> {
    use std::os::windows::fs::{MetadataExt as _, OpenOptionsExt as _};

    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

    let whoami_exe = resolve_system32_tool("whoami.exe")?;
    let icacls_exe = resolve_system32_tool("icacls.exe")?;
    let owner_sid = current_windows_owner_sid(&whoami_exe)?;

    let tmp_path = next_csprng_temp_path(parent_dir, path)?;
    {
        let mut create_opts = OpenOptions::new();
        create_opts.write(true).create_new(true);
        let _empty = create_opts
            .open(&tmp_path)
            .map_err(|e| FsIoError::Io(e.to_string()))?;
    }
    let mut guard = TempFileGuard::armed(tmp_path.clone());

    reject_symlink_or_reparse_at(&tmp_path, 0)?;
    let abs_tmp = if tmp_path.is_absolute() {
        tmp_path.clone()
    } else {
        std::env::current_dir()
            .map_err(|e| FsIoError::Io(e.to_string()))?
            .join(&tmp_path)
    };
    let grant_arg = format!("*{owner_sid}:(F)");
    let acl_status = std::process::Command::new(&icacls_exe)
        .arg(&abs_tmp)
        .args([
            "/inheritance:r",
            "/remove",
            "*S-1-1-0",
            "/remove",
            "*S-1-5-11",
            "/remove",
            "*S-1-5-32-545",
            "/grant:r",
            &grant_arg,
            "/L",
            "/Q",
        ])
        .output()
        .map_err(|e| FsIoError::Io(format!("failed to execute icacls.exe: {e}")))?
        .status;
    if !acl_status.success() {
        return Err(FsIoError::Io(format!(
            "icacls.exe failed to apply owner-only ACL (status {acl_status})"
        )));
    }

    // Post-ACL verification: confirm icacls inspection succeeds, owner full-control `:(F)` is
    // present, and no broad world/users ACEs (`Everyone`, `BUILTIN\Users`, `Authenticated Users`)
    // remain attached. Also re-verify no reparse point was substituted during ACL hardening.
    reject_symlink_or_reparse_at(&tmp_path, 0)?;
    let verify_out = std::process::Command::new(&icacls_exe)
        .arg(&abs_tmp)
        .arg("/L")
        .output()
        .map_err(|e| FsIoError::Io(format!("failed to verify ACL via icacls.exe: {e}")))?;
    let verify_lower = String::from_utf8_lossy(&verify_out.stdout).to_ascii_lowercase();
    let has_broad_ace = verify_lower.contains("everyone:")
        || verify_lower.contains("builtin\\users:")
        || verify_lower.contains("authenticated users:")
        || verify_lower.contains("*s-1-1-0:")
        || verify_lower.contains("*s-1-5-11:")
        || verify_lower.contains("*s-1-5-32-545:");
    if !verify_out.status.success()
        || !verify_out.stdout.windows(3).any(|w| w == b"(F)")
        || has_broad_ace
    {
        return Err(FsIoError::Io(
            "icacls.exe post-verification failed: owner-only ACL not confirmed".to_string(),
        ));
    }

    {
        let mut file = OpenOptions::new()
            .write(true)
            .share_mode(0)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(&tmp_path)
            .map_err(|e| FsIoError::Io(e.to_string()))?;
        let meta = file.metadata().map_err(|e| FsIoError::Io(e.to_string()))?;
        if meta.file_type().is_symlink()
            || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
            || !meta.file_type().is_file()
        {
            return Err(FsIoError::PathGuard(PathGuardError::SymlinkComponent {
                depth: 0,
            }));
        }
        file.set_len(0).map_err(|e| FsIoError::Io(e.to_string()))?;
        file.write_all(seed)
            .map_err(|e| FsIoError::Io(e.to_string()))?;
        file.sync_all().map_err(|e| FsIoError::Io(e.to_string()))?;
    }

    reject_symlink_or_reparse_at(path, 0)?;
    if !overwrite {
        match fs::symlink_metadata(path) {
            Ok(_) => {
                return Err(FsIoError::IoKind(
                    std::io::ErrorKind::AlreadyExists,
                    "target secret key file already exists".to_string(),
                ));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(FsIoError::IoKind(e.kind(), e.to_string())),
        }
    }
    rename_with_retry(&tmp_path, path).map_err(|e| FsIoError::Io(e.to_string()))?;
    guard.disarm();
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn write_secret_seed_platform(
    _parent_dir: &Path,
    path: &Path,
    seed: &[u8],
    overwrite: bool,
) -> Result<(), FsIoError> {
    if !overwrite && fs::symlink_metadata(path).is_ok() {
        return Err(FsIoError::IoKind(
            std::io::ErrorKind::AlreadyExists,
            "target secret key file already exists".to_string(),
        ));
    }
    write_atomic_csprng_file(path, seed, true)
}
