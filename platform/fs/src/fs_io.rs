// name: platform/fs/src/fs_io.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thin physical filesystem I/O shell (`liminika-platform-fs`, `Rank 2`, `0` external deps,
//! `0 std::net`, `0 std::process`, `0 std::env`, `0 Rank 0` imports).
//!
//! Realizes [`liminika_codec::RawSlotStore`] via [`FsSlotStore`] and provides hardened atomic
//! file primitives with `PathOpenGuard`, ancestor symlink/reparse checks, caller-injected 128-bit
//! temp-file nonces ([`liminika_codec::TempNonceSource`]), and mandatory Windows ACL delegation
//! ([`liminika_codec::FileAclEnforcer`]).

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(windows)]
use liminika_codec::FileAclEnforcer;
use liminika_codec::{
    IntegrityFailureKind, LocalBlobStore, PathGuardError, RawSlotStore, StorageError,
    TempNonceSource, is_orphan_temp_for_target, scrub_vec_capacity, slot_temp_file_prefix,
};

use crate::path_guard::{
    is_symlink_or_reparse_point, reject_deepest_existing_ancestor_reparse,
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
    let mut opts = OpenOptions::new();
    opts.read(true);
    if UNIX_O_NOFOLLOW != 0 {
        opts.custom_flags(UNIX_O_NOFOLLOW);
    }
    let dir_file = opts
        .open(target)
        .map_err(|e| StorageError::TransientIo(e.kind()))?;
    let meta = dir_file
        .metadata()
        .map_err(|e| StorageError::TransientIo(e.kind()))?;
    if is_symlink_or_reparse_point(&meta) {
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

fn hard_link_create_new(from: &Path, to: &Path) -> Result<(), StorageError> {
    #[cfg(windows)]
    {
        const MAX_ATTEMPTS: usize = 5;
        const ERROR_SHARING_VIOLATION: i32 = 32;
        const ERROR_LOCK_VIOLATION: i32 = 33;
        let mut last_err = None;
        for attempt in 0..MAX_ATTEMPTS {
            match fs::hard_link(from, to) {
                Ok(()) => return Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    return Err(StorageError::AlreadyExists);
                }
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
                Err(e) => return Err(StorageError::TransientIo(e.kind())),
            }
        }
        Err(StorageError::TransientIo(
            last_err.map_or(std::io::ErrorKind::PermissionDenied, |e| e.kind()),
        ))
    }
    #[cfg(not(windows))]
    {
        fs::hard_link(from, to).map_err(|e| {
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                StorageError::AlreadyExists
            } else {
                StorageError::TransientIo(e.kind())
            }
        })
    }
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
                if is_symlink_or_reparse_point(&meta) {
                    return Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
                        depth: 0,
                    }));
                }
                if !meta.is_dir() {
                    return Err(StorageError::TransientIo(std::io::ErrorKind::AlreadyExists));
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
            Err(e) => return Err(StorageError::TransientIo(e.kind())),
        }
    }

    let mut cur = base.to_path_buf();
    for (idx, seg) in missing_tail.into_iter().rev().enumerate() {
        cur.push(&seg);
        let parent_of_cur = parent_dir_for_save(&cur).to_path_buf();
        match fs::create_dir(&cur) {
            Ok(()) => {
                sync_parent_dir(&parent_of_cur)?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(StorageError::TransientIo(e.kind())),
        }
        reject_symlink_or_reparse_at(&cur, idx + 1)?;
    }

    let final_meta = fs::symlink_metadata(dir).map_err(|e| StorageError::TransientIo(e.kind()))?;
    if is_symlink_or_reparse_point(&final_meta) {
        return Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
            depth: 0,
        }));
    }
    if !final_meta.is_dir() {
        return Err(StorageError::TransientIo(std::io::ErrorKind::InvalidInput));
    }
    Ok(())
}

fn open_regular_file_nofollow(
    path: &Path,
    require_owner_only_unix: bool,
) -> Result<File, StorageError> {
    let pre_meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) => return Err(StorageError::TransientIo(e.kind())),
    };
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
        OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)
    };
    #[cfg(not(any(unix, windows)))]
    let open_res = File::open(path);

    let file = open_res.map_err(|e| StorageError::TransientIo(e.kind()))?;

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
            return Err(StorageError::TransientIo(
                std::io::ErrorKind::PermissionDenied,
            ));
        }
    }
    #[cfg(not(unix))]
    let _ = require_owner_only_unix;

    Ok(file)
}

fn rename_with_retry(from: &Path, to: &Path) -> std::io::Result<()> {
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

fn lexical_normalize_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    let mut has_root = false;
    let mut normal_depth = 0usize;
    for comp in path.components() {
        match comp {
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => {
                normalized.push(comp.as_os_str());
                has_root = true;
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if normal_depth > 0 {
                    normalized.pop();
                    normal_depth -= 1;
                } else if !has_root {
                    normalized.push(comp.as_os_str());
                }
            }
            Component::Normal(seg) => {
                normalized.push(seg);
                normal_depth += 1;
            }
        }
    }
    normalized
}

fn resolve_output_path_identity(path: &Path) -> Result<PathBuf, StorageError> {
    let abs = std::path::absolute(path).map_err(|e| StorageError::TransientIo(e.kind()))?;
    if let Ok(canon) = fs::canonicalize(&abs) {
        return Ok(canon);
    }
    if let (Some(parent), Some(file_name)) = (abs.parent(), abs.file_name())
        && !parent.as_os_str().is_empty()
        && let Ok(canon_parent) = fs::canonicalize(parent)
    {
        return Ok(canon_parent.join(file_name));
    }
    let lex = lexical_normalize_path(&abs);
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cursor = lex.as_path();
    loop {
        if let Ok(canon) = fs::canonicalize(cursor) {
            let mut resolved = canon;
            for seg in tail.into_iter().rev() {
                resolved.push(seg);
            }
            return Ok(resolved);
        }
        let Some(name) = cursor.file_name() else {
            return Ok(lex);
        };
        tail.push(name.to_os_string());
        let Some(parent) = cursor.parent() else {
            return Ok(lex);
        };
        if parent.as_os_str().is_empty() || parent == cursor {
            return Ok(lex);
        }
        cursor = parent;
    }
}

#[cfg(windows)]
fn normalize_output_identity_key(path: &Path) -> String {
    let raw = path.to_string_lossy().replace('/', "\\");
    let stripped = if let Some(unc) = raw.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{unc}")
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        raw
    };
    stripped.to_lowercase()
}

#[cfg(target_os = "macos")]
fn normalize_output_identity_key(path: &Path) -> String {
    path.to_string_lossy().to_lowercase()
}

#[cfg(not(any(windows, target_os = "macos")))]
fn normalize_output_identity_key(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// Returns `Ok(true)` when `a` and `b` resolve to strictly distinct filesystem output targets
/// across symlinks, relative segments, and OS case-folding rules, or `Ok(false)` when aliased.
///
/// # Errors
/// Returns [`StorageError::TransientIo`] if path absolutization fails.
pub fn are_distinct_output_paths(a: &Path, b: &Path) -> Result<bool, StorageError> {
    if a == b || same_existing_file_identity(a, b) {
        return Ok(false);
    }
    let id_a = normalize_output_identity_key(&resolve_output_path_identity(a)?);
    let id_b = normalize_output_identity_key(&resolve_output_path_identity(b)?);
    Ok(id_a != id_b)
}

/// Validates `path` via Track B path guard + `PathOpenGuard` and reads up to `max_bytes` into a
/// `Vec<u8>`.
///
/// # Errors
/// Returns [`StorageError`] on path guard rejection, non-regular/symlink target, ceiling
/// overflow, or OS I/O error.
pub fn read_bounded_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>, StorageError> {
    validate_local_output_path(path)?;
    reject_deepest_existing_ancestor_reparse(parent_dir_for_save(path))?;
    let file = open_regular_file_nofollow(path, false)?;
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| StorageError::TransientIo(e.kind()))?;
    if (buf.len() as u64) > max_bytes {
        return Err(StorageError::LimitExceeded);
    }
    Ok(buf)
}

/// Validates `path` via Track B path guard + `PathOpenGuard` (enforcing Windows owner-only ACL
/// verification via `acl_enforcer`) and reads up to `max_bytes` directly into caller-owned `out`.
///
/// On error, scrubs `out` across its full allocated capacity via `liminika_codec::scrub_vec_capacity`.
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
    acl_enforcer.verify_owner_only(path)?;
    let file = open_regular_file_nofollow(path, true)?;
    if let Err(e) = file.take(max_bytes.saturating_add(1)).read_to_end(out) {
        scrub_vec_capacity(out);
        return Err(StorageError::TransientIo(e.kind()));
    }
    if (out.len() as u64) > max_bytes {
        scrub_vec_capacity(out);
        return Err(StorageError::LimitExceeded);
    }
    Ok(())
}

/// Validates `path` via Track B path guard + `PathOpenGuard` (enforcing Unix `0o600` owner-only
/// permissions for secret key files) and reads up to `max_bytes` directly into caller-owned `out`.
///
/// On error, scrubs `out` across its full allocated capacity via `liminika_codec::scrub_vec_capacity`.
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
    let file = open_regular_file_nofollow(path, true)?;
    if let Err(e) = file.take(max_bytes.saturating_add(1)).read_to_end(out) {
        scrub_vec_capacity(out);
        return Err(StorageError::TransientIo(e.kind()));
    }
    if (out.len() as u64) > max_bytes {
        scrub_vec_capacity(out);
        return Err(StorageError::LimitExceeded);
    }
    Ok(())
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
    let target = validate_confined_relative_path(root, rel_path)?;
    let file = match open_regular_file_nofollow(&target, false) {
        Ok(f) => f,
        Err(StorageError::TransientIo(std::io::ErrorKind::NotFound)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| StorageError::TransientIo(e.kind()))?;
    if (bytes.len() as u64) > max_bytes {
        return Err(StorageError::LimitExceeded);
    }
    Ok(Some((target, bytes)))
}

/// Validates a confined relative path beneath `root` and reads up to `max_bytes` from a regular
/// non-symlink file via `PathOpenGuard`.
///
/// # Errors
/// Returns [`StorageError`] on path guard rejection, symlink/non-regular target, size cap
/// violation, or OS I/O failure.
pub fn read_confined_regular_file(
    root: &Path,
    rel_path: &str,
    max_bytes: u64,
) -> Result<Vec<u8>, StorageError> {
    let target = validate_confined_relative_path(root, rel_path)?;
    let file = open_regular_file_nofollow(&target, false)?;
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| StorageError::TransientIo(e.kind()))?;
    if (bytes.len() as u64) > max_bytes {
        return Err(StorageError::LimitExceeded);
    }
    Ok(bytes)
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

        match opts.open(&candidate) {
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

fn write_atomic_nonce_file(
    path: &Path,
    bytes: &[u8],
    owner_only_unix: bool,
    nonce_source: &dyn TempNonceSource,
) -> Result<(), StorageError> {
    reject_symlink_or_reparse_at(path, 0)?;
    let parent_dir = parent_dir_for_save(path);
    ensure_safe_dir_all(parent_dir)?;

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
    rename_with_retry(&tmp_path, path).map_err(|e| StorageError::TransientIo(e.kind()))?;
    guard.disarm();
    sync_parent_dir(parent_dir)?;
    Ok(())
}

/// Validates `path` via Track B path guard and writes `bytes` safely without following symlinks or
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
    validate_local_output_path(path)?;
    reject_symlink_or_reparse_at(path, 0)?;
    let parent_dir = parent_dir_for_save(path);
    ensure_safe_dir_all(parent_dir)?;

    if !overwrite {
        let (tmp_path, file) = create_nonce_temp_file(parent_dir, path, false, nonce_source)?;
        let mut guard = TempFileGuard::armed(tmp_path.clone());
        {
            let mut file = file;
            file.write_all(bytes)
                .map_err(|e| StorageError::TransientIo(e.kind()))?;
            file.sync_all()
                .map_err(|e| StorageError::TransientIo(e.kind()))?;
        }
        reject_symlink_or_reparse_at(path, 0)?;
        hard_link_create_new(&tmp_path, path)?;
        let _ = fs::remove_file(&tmp_path);
        guard.disarm();
        sync_parent_dir(parent_dir)?;
        return Ok(());
    }

    write_atomic_nonce_file(path, bytes, false, nonce_source)
}

/// Validates `rel_path` beneath `root`, ensures `root` and relative parent directories exist
/// without traversing symlinks/reparse points, and atomically writes `bytes`.
///
/// # Errors
/// Returns [`StorageError`] on path guard/symlink rejection, nonce failure, or I/O error.
pub fn write_atomic_confined_file(
    root: &Path,
    rel_path: &str,
    bytes: &[u8],
    nonce_source: &dyn TempNonceSource,
) -> Result<PathBuf, StorageError> {
    if root.as_os_str().is_empty() {
        return Err(StorageError::PathGuard(PathGuardError::EmptyPath));
    }
    ensure_safe_dir_all(root)?;
    let target = validate_confined_relative_path(root, rel_path)?;
    write_atomic_nonce_file(&target, bytes, false, nonce_source)?;
    Ok(target)
}

/// Validates `path` via Track B path guard and verifies it is safe to write (rejecting any
/// symlink/reparse point, directory, or existing file when `overwrite == false`).
///
/// # Errors
/// Returns [`StorageError`] on path guard rejection, symlink/reparse point, existing file when
/// `!overwrite`, or filesystem I/O error.
pub fn ensure_local_output_creatable(path: &Path, overwrite: bool) -> Result<(), StorageError> {
    validate_local_output_path(path)?;
    reject_symlink_or_reparse_at(path, 0)?;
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

/// Atomically writes public key bytes to `path`, refusing overwrite when `overwrite == false`.
///
/// # Errors
/// Returns [`StorageError`] on path guard/symlink rejection, existing target when `!overwrite`,
/// nonce failure, or I/O error.
pub fn write_atomic_key_public_checked(
    path: &Path,
    bytes: &[u8],
    overwrite: bool,
    nonce_source: &dyn TempNonceSource,
) -> Result<(), StorageError> {
    write_atomic_local_file(path, bytes, overwrite, nonce_source)
}

/// Atomically writes a serialized `.lmnkp` package buffer to `output`.
///
/// # Errors
/// Returns [`StorageError`] on path guard/symlink rejection, nonce failure, or I/O error.
pub fn write_atomic_package_file(
    output: &Path,
    bytes: &[u8],
    nonce_source: &dyn TempNonceSource,
) -> Result<(), StorageError> {
    validate_local_output_path(output)?;
    write_atomic_nonce_file(output, bytes, false, nonce_source)
}

/// Quarantines a corrupted or tampered file to `<target>.corrupt`, refusing symlink, reparse-point,
/// or directory destinations.
pub fn quarantine_corrupt_file(target: &Path) {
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
    if rename_with_retry(target, &corrupt_path).is_ok() {
        let _ = sync_parent_dir(parent_dir_for_save(target));
    }
}

/// Quarantines a confined relative file path under `root_dir` to `.corrupt` if it resolves safely.
pub fn quarantine_corrupt_confined(root_dir: &Path, rel_path: &str) {
    if let Ok(target) = validate_confined_relative_path(root_dir, rel_path) {
        quarantine_corrupt_file(&target);
    }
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
    validate_local_output_path(path)?;
    reject_symlink_or_reparse_at(path, 0)?;
    if !overwrite {
        match fs::symlink_metadata(path) {
            Ok(_) => return Err(StorageError::AlreadyExists),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(StorageError::TransientIo(e.kind())),
        }
    }
    let parent_dir = parent_dir_for_save(path);
    ensure_safe_dir_all(parent_dir)?;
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
    validate_local_output_path(path)?;
    reject_symlink_or_reparse_at(path, 0)?;
    if !overwrite {
        match fs::symlink_metadata(path) {
            Ok(_) => return Err(StorageError::AlreadyExists),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(StorageError::TransientIo(e.kind())),
        }
    }
    let parent_dir = parent_dir_for_save(path);
    ensure_safe_dir_all(parent_dir)?;
    write_secret_seed_non_windows(parent_dir, path, seed, overwrite, nonce_source)
}

#[cfg(unix)]
fn write_secret_seed_non_windows(
    parent_dir: &Path,
    path: &Path,
    seed: &[u8],
    overwrite: bool,
    nonce_source: &dyn TempNonceSource,
) -> Result<(), StorageError> {
    let (tmp_path, file) = create_nonce_temp_file(parent_dir, path, true, nonce_source)?;
    let mut guard = TempFileGuard::armed(tmp_path.clone());
    {
        let mut file = file;
        file.write_all(seed)
            .map_err(|e| StorageError::TransientIo(e.kind()))?;
        file.sync_all()
            .map_err(|e| StorageError::TransientIo(e.kind()))?;
    }
    reject_symlink_or_reparse_at(path, 0)?;
    if !overwrite {
        hard_link_create_new(&tmp_path, path)?;
        let _ = fs::remove_file(&tmp_path);
    } else {
        fs::rename(&tmp_path, path).map_err(|e| StorageError::TransientIo(e.kind()))?;
    }
    guard.disarm();
    sync_parent_dir(parent_dir)?;
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn write_secret_seed_non_windows(
    _parent_dir: &Path,
    path: &Path,
    seed: &[u8],
    overwrite: bool,
    nonce_source: &dyn TempNonceSource,
) -> Result<(), StorageError> {
    if !overwrite && fs::symlink_metadata(path).is_ok() {
        return Err(StorageError::AlreadyExists);
    }
    write_atomic_nonce_file(path, seed, true, nonce_source)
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
    use std::os::windows::fs::{MetadataExt as _, OpenOptionsExt as _};

    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

    let (tmp_path, empty_file) = create_nonce_temp_file(parent_dir, path, true, nonce_source)?;
    drop(empty_file);
    let mut guard = TempFileGuard::armed(tmp_path.clone());

    reject_symlink_or_reparse_at(&tmp_path, 0)?;
    acl_enforcer.enforce_owner_only(&tmp_path)?;
    reject_symlink_or_reparse_at(&tmp_path, 0)?;

    {
        const MAX_OPEN_ATTEMPTS: usize = 5;
        const ERROR_SHARING_VIOLATION: i32 = 32;
        const ERROR_LOCK_VIOLATION: i32 = 33;

        let mut file = {
            let mut opened = None;
            let mut last_err = None;
            for attempt in 0..MAX_OPEN_ATTEMPTS {
                match OpenOptions::new()
                    .write(true)
                    .share_mode(0)
                    .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
                    .open(&tmp_path)
                {
                    Ok(f) => {
                        opened = Some(f);
                        break;
                    }
                    Err(e)
                        if matches!(
                            e.raw_os_error(),
                            Some(ERROR_SHARING_VIOLATION | ERROR_LOCK_VIOLATION)
                        ) && attempt + 1 < MAX_OPEN_ATTEMPTS =>
                    {
                        last_err = Some(e);
                        std::thread::sleep(std::time::Duration::from_millis(
                            (attempt as u64 + 1) * 5,
                        ));
                    }
                    Err(e) => return Err(StorageError::TransientIo(e.kind())),
                }
            }
            match opened {
                Some(f) => f,
                None => {
                    return Err(StorageError::TransientIo(
                        last_err.map_or(std::io::ErrorKind::PermissionDenied, |e| e.kind()),
                    ));
                }
            }
        };
        let meta = file
            .metadata()
            .map_err(|e| StorageError::TransientIo(e.kind()))?;
        if meta.file_type().is_symlink()
            || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
            || !meta.file_type().is_file()
        {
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
        let _ = fs::remove_file(&tmp_path);
        guard.disarm();
        return Ok(());
    }
    rename_with_retry(&tmp_path, path).map_err(|e| StorageError::TransientIo(e.kind()))?;
    guard.disarm();
    Ok(())
}

/// Physical local filesystem realization of [`liminika_codec::RawSlotStore`].
///
/// On Windows, construction requires a non-`Option` [`liminika_codec::FileAclEnforcer`] so
/// owner-only ACL enforcement can never be silently omitted (`Fail-Closed`):
///
/// ```compile_fail,E0061
/// #[cfg(windows)]
/// fn missing_acl_enforcer_must_not_compile() {
///     use std::path::PathBuf;
///     use liminika_platform_fs::FsSlotStore;
///     use liminika_codec::CounterNonceSource;
///
///     let _ = FsSlotStore::new(PathBuf::from("state"), Box::new(CounterNonceSource::new(1)));
/// }
/// #[cfg(not(windows))]
/// compile_error!("windows-only arity check");
/// ```
pub struct FsSlotStore {
    root_dir: PathBuf,
    nonce_source: Box<dyn TempNonceSource>,
    #[cfg(windows)]
    acl_enforcer: Box<dyn FileAclEnforcer>,
}

impl fmt::Debug for FsSlotStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FsSlotStore {{ root_dir: {:?} }}", self.root_dir)
    }
}

impl FsSlotStore {
    /// Creates a physical [`FsSlotStore`] rooted at `root_dir` with injected `nonce_source` and
    /// mandatory Windows `acl_enforcer`.
    #[cfg(windows)]
    #[must_use]
    pub fn new(
        root_dir: PathBuf,
        nonce_source: Box<dyn TempNonceSource>,
        acl_enforcer: Box<dyn FileAclEnforcer>,
    ) -> Self {
        Self {
            root_dir,
            nonce_source,
            acl_enforcer,
        }
    }

    /// Creates a physical [`FsSlotStore`] rooted at `root_dir` with injected `nonce_source`.
    #[cfg(not(windows))]
    #[must_use]
    pub fn new(root_dir: PathBuf, nonce_source: Box<dyn TempNonceSource>) -> Self {
        Self {
            root_dir,
            nonce_source,
        }
    }

    /// Borrows the confined root directory.
    #[inline(always)]
    #[must_use]
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }
}

impl RawSlotStore for FsSlotStore {
    fn read_confined_slot(
        &self,
        rel_path: &str,
        max_bytes: u64,
    ) -> Result<Option<Vec<u8>>, StorageError> {
        let target = validate_confined_relative_path(&self.root_dir, rel_path)?;
        match fs::symlink_metadata(&target) {
            Ok(meta) => {
                if is_symlink_or_reparse_point(&meta) {
                    return Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
                        depth: 0,
                    }));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(StorageError::TransientIo(e.kind())),
        }
        #[cfg(windows)]
        self.acl_enforcer.verify_owner_only(&target)?;
        let file = match open_regular_file_nofollow(&target, true) {
            Ok(f) => f,
            Err(StorageError::TransientIo(std::io::ErrorKind::NotFound)) => return Ok(None),
            Err(e) => return Err(e),
        };
        let mut bytes = Vec::new();
        if let Err(e) = file
            .take(max_bytes.saturating_add(1))
            .read_to_end(&mut bytes)
        {
            scrub_vec_capacity(&mut bytes);
            return Err(StorageError::TransientIo(e.kind()));
        }
        if (bytes.len() as u64) > max_bytes {
            scrub_vec_capacity(&mut bytes);
            return Err(StorageError::LimitExceeded);
        }
        Ok(Some(bytes))
    }

    fn write_confined_slot_atomic(
        &self,
        rel_path: &str,
        bytes: &[u8],
        owner_only: bool,
    ) -> Result<(), StorageError> {
        let target = validate_confined_relative_path(&self.root_dir, rel_path)?;
        reject_symlink_or_reparse_at(&target, 0)?;

        let legacy_tmp = append_suffix(&target, ".tmp");
        reject_symlink_or_reparse_at(&legacy_tmp, 0)?;
        if let Ok(meta) = fs::symlink_metadata(&legacy_tmp) {
            if meta.is_dir() {
                return Err(StorageError::TransientIo(std::io::ErrorKind::IsADirectory));
            }
            fs::remove_file(&legacy_tmp).map_err(|e| StorageError::TransientIo(e.kind()))?;
        }

        #[cfg(windows)]
        if owner_only {
            let parent_dir = parent_dir_for_save(&target);
            ensure_safe_dir_all(parent_dir)?;
            write_secret_seed_windows(
                parent_dir,
                &target,
                bytes,
                true,
                self.nonce_source.as_ref(),
                self.acl_enforcer.as_ref(),
            )?;
            return Ok(());
        }

        write_atomic_nonce_file(&target, bytes, owner_only, self.nonce_source.as_ref())?;
        Ok(())
    }

    fn write_confined_slot_create_new(
        &self,
        rel_path: &str,
        bytes: &[u8],
        owner_only: bool,
    ) -> Result<(), StorageError> {
        let target = validate_confined_relative_path(&self.root_dir, rel_path)?;
        reject_symlink_or_reparse_at(&target, 0)?;
        match fs::symlink_metadata(&target) {
            Ok(meta) => {
                if is_symlink_or_reparse_point(&meta) {
                    return Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
                        depth: 0,
                    }));
                }
                return Err(StorageError::AlreadyExists);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(StorageError::TransientIo(e.kind())),
        }

        let parent_dir = parent_dir_for_save(&target);
        ensure_safe_dir_all(parent_dir)?;

        #[cfg(windows)]
        if owner_only {
            write_secret_seed_windows(
                parent_dir,
                &target,
                bytes,
                false,
                self.nonce_source.as_ref(),
                self.acl_enforcer.as_ref(),
            )?;
            return Ok(());
        }

        let (tmp_path, file) =
            create_nonce_temp_file(parent_dir, &target, owner_only, self.nonce_source.as_ref())?;
        let mut guard = TempFileGuard::armed(tmp_path.clone());
        {
            let mut file = file;
            file.write_all(bytes)
                .map_err(|e| StorageError::TransientIo(e.kind()))?;
            file.sync_all()
                .map_err(|e| StorageError::TransientIo(e.kind()))?;
        }
        reject_symlink_or_reparse_at(&target, 0)?;
        hard_link_create_new(&tmp_path, &target)?;
        let _ = fs::remove_file(&tmp_path);
        guard.disarm();
        sync_parent_dir(parent_dir)?;
        Ok(())
    }

    fn quarantine_corrupt(&self, rel_path: &str) {
        quarantine_corrupt_confined(&self.root_dir, rel_path);
    }

    fn delete_slot(&self, rel_path: &str) -> Result<(), StorageError> {
        let target = validate_confined_relative_path(&self.root_dir, rel_path)?;
        reject_symlink_or_reparse_at(&target, 0)?;
        match fs::symlink_metadata(&target) {
            Ok(meta) => {
                if is_symlink_or_reparse_point(&meta) {
                    return Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
                        depth: 0,
                    }));
                }
                if meta.is_dir() {
                    return Err(StorageError::TransientIo(std::io::ErrorKind::IsADirectory));
                }
                fs::remove_file(&target).map_err(|e| StorageError::TransientIo(e.kind()))?;
                sync_parent_dir(parent_dir_for_save(&target))?;
                Ok(())
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(StorageError::TransientIo(e.kind())),
        }
    }

    fn sweep_orphan_temps(&self, rel_path: &str) -> Result<usize, StorageError> {
        let target = validate_confined_relative_path(&self.root_dir, rel_path)?;
        let Some(target_name) = target.file_name().and_then(|n| n.to_str()) else {
            return Err(StorageError::PathGuard(PathGuardError::MissingFileName));
        };
        let parent_dir = parent_dir_for_save(&target);
        match fs::symlink_metadata(parent_dir) {
            Ok(meta) => {
                if is_symlink_or_reparse_point(&meta) {
                    return Err(StorageError::PathGuard(PathGuardError::SymlinkComponent {
                        depth: 0,
                    }));
                }
                if !meta.is_dir() {
                    return Err(StorageError::TransientIo(std::io::ErrorKind::InvalidInput));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(e) => return Err(StorageError::TransientIo(e.kind())),
        }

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
            match fs::remove_file(&candidate) {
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
}

impl LocalBlobStore for FsSlotStore {
    fn put_blob(&self, key: &str, bytes: &[u8]) -> Result<(), StorageError> {
        self.write_confined_slot_atomic(key, bytes, true)
    }

    fn get_blob(&self, key: &str, max_bytes: u64) -> Result<Option<Vec<u8>>, StorageError> {
        self.read_confined_slot(key, max_bytes)
    }

    fn delete_blob(&self, key: &str) -> Result<(), StorageError> {
        self.delete_slot(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(windows)]
    use liminika_codec::AclEnforceError;
    use liminika_codec::{CounterNonceSource, MemorySlotStore};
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

    fn assert_raw_slot_store_contract(store: &dyn RawSlotStore) {
        assert!(matches!(
            store.write_confined_slot_atomic("../escape.lmnkl", b"bad", true),
            Err(StorageError::PathGuard(_))
        ));
        assert!(matches!(
            store.write_confined_slot_create_new("../escape.lmnkl", b"bad", true),
            Err(StorageError::PathGuard(_))
        ));
        store
            .write_confined_slot_create_new("spaces/exclusive.a.lmnkl", b"first-only", true)
            .expect("create_new first");
        assert_eq!(
            store.write_confined_slot_create_new("spaces/exclusive.a.lmnkl", b"clobber", true),
            Err(StorageError::AlreadyExists)
        );
        assert_eq!(
            store
                .read_confined_slot("spaces/exclusive.a.lmnkl", 64)
                .unwrap(),
            Some(b"first-only".to_vec())
        );
        store
            .delete_slot("spaces/exclusive.a.lmnkl")
            .expect("cleanup exclusive");
        assert_eq!(
            store
                .read_confined_slot("spaces/missing.lmnkl", 64)
                .unwrap(),
            None
        );
        store
            .write_confined_slot_atomic("spaces/slot.lmnkl", b"payload-v1", true)
            .expect("write v1");
        assert_eq!(
            store.read_confined_slot("spaces/slot.lmnkl", 64).unwrap(),
            Some(b"payload-v1".to_vec())
        );
        store
            .write_confined_slot_atomic("spaces/slot.lmnkl", b"payload-v2-longer", true)
            .expect("overwrite v2");
        assert_eq!(
            store.read_confined_slot("spaces/slot.lmnkl", 64).unwrap(),
            Some(b"payload-v2-longer".to_vec())
        );
        assert!(matches!(
            store.read_confined_slot("spaces/slot.lmnkl", 4),
            Err(StorageError::LimitExceeded)
        ));
        store.quarantine_corrupt("spaces/slot.lmnkl");
        assert_eq!(
            store.read_confined_slot("spaces/slot.lmnkl", 64).unwrap(),
            None
        );

        // delete_slot: rejects traversal, removes existing slot, and is idempotent on missing slot.
        assert!(matches!(
            store.delete_slot("../escape.lmnkl"),
            Err(StorageError::PathGuard(_))
        ));
        store
            .write_confined_slot_atomic("spaces/ephemeral.lmnkl", b"erase-me", true)
            .expect("write before delete");
        assert_eq!(
            store
                .read_confined_slot("spaces/ephemeral.lmnkl", 64)
                .unwrap(),
            Some(b"erase-me".to_vec())
        );
        store
            .delete_slot("spaces/ephemeral.lmnkl")
            .expect("delete existing slot");
        assert_eq!(
            store
                .read_confined_slot("spaces/ephemeral.lmnkl", 64)
                .unwrap(),
            None
        );
        store
            .delete_slot("spaces/ephemeral.lmnkl")
            .expect("idempotent delete on missing slot");

        // Cross-OS case-folding, intermediate directory, file/dir, and Unicode NFD/NFC collisions
        // fail closed identically on MemorySlotStore and FsSlotStore with zero raw path leakage.
        store
            .write_confined_slot_atomic("zones/ConfinedSpace.lmnkl", b"secret-slot", true)
            .expect("write exact-case slot");
        for bad_case in [
            "zones/confinedspace.lmnkl",
            "Zones/Other.lmnkl",
            "zones",
            "zones/ConfinedSpace.lmnkl/child.lmnkl",
            "zones/caf\u{00E9}.lmnkl",
            "zones/cafe\u{0301}.lmnkl",
        ] {
            let w_err = store
                .write_confined_slot_atomic(bad_case, b"collide", true)
                .expect_err("collision/unicode write must fail closed");
            assert!(matches!(w_err, StorageError::PathGuard(_)));
            let w_msg = format!("{w_err} | {w_err:?}");
            assert!(!w_msg.contains("ConfinedSpace") && !w_msg.contains("zones"));

            let r_err = store
                .read_confined_slot(bad_case, 64)
                .expect_err("collision/unicode read must fail closed");
            assert!(matches!(r_err, StorageError::PathGuard(_)));

            let d_err = store
                .delete_slot(bad_case)
                .expect_err("collision/unicode delete must fail closed");
            assert!(matches!(d_err, StorageError::PathGuard(_)));
        }
        store
            .delete_slot("zones/ConfinedSpace.lmnkl")
            .expect("exact-case delete succeeds");

        // sweep_orphan_temps: removes strictly matching `.tmp.*` / `.tmp` siblings while leaving
        // sibling spaces sharing a bare prefix (`alpha_2`, `alpha_backup`) completely untouched.
        assert!(matches!(
            store.sweep_orphan_temps("../escape.lmnkl"),
            Err(StorageError::PathGuard(_))
        ));
        store
            .write_confined_slot_atomic("sweep/.alpha.a.lmnkl.tmp.0.00112233", b"tmp-a", true)
            .expect("seed orphan a");
        store
            .write_confined_slot_atomic("sweep/alpha.a.lmnkl.tmp", b"legacy-tmp", true)
            .expect("seed legacy orphan");
        store
            .write_confined_slot_atomic("sweep/.alpha_2.a.lmnkl.tmp.0.44556677", b"keep-1", true)
            .expect("seed sibling alpha_2");
        store
            .write_confined_slot_atomic(
                "sweep/.alpha_backup.a.lmnkl.tmp.0.8899aabb",
                b"keep-2",
                true,
            )
            .expect("seed sibling alpha_backup");
        assert_eq!(store.sweep_orphan_temps("sweep/alpha.a.lmnkl").unwrap(), 2);
        assert_eq!(
            store
                .read_confined_slot("sweep/.alpha.a.lmnkl.tmp.0.00112233", 64)
                .unwrap(),
            None
        );
        assert_eq!(
            store
                .read_confined_slot("sweep/alpha.a.lmnkl.tmp", 64)
                .unwrap(),
            None
        );
        assert_eq!(
            store
                .read_confined_slot("sweep/.alpha_2.a.lmnkl.tmp.0.44556677", 64)
                .unwrap(),
            Some(b"keep-1".to_vec())
        );
        assert_eq!(
            store
                .read_confined_slot("sweep/.alpha_backup.a.lmnkl.tmp.0.8899aabb", 64)
                .unwrap(),
            Some(b"keep-2".to_vec())
        );
        store
            .delete_slot("sweep/.alpha_2.a.lmnkl.tmp.0.44556677")
            .unwrap();
        store
            .delete_slot("sweep/.alpha_backup.a.lmnkl.tmp.0.8899aabb")
            .unwrap();
    }

    #[test]
    fn memory_and_fs_slot_stores_satisfy_identical_raw_slot_store_contract() {
        let mem = MemorySlotStore::new();
        assert_raw_slot_store_contract(&mem);

        let dir =
            std::env::temp_dir().join(format!("liminika_fs_slot_contract_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");

        #[cfg(windows)]
        let acl_calls = std::sync::Arc::new(AtomicUsize::new(0));
        #[cfg(windows)]
        let fs_store = FsSlotStore::new(
            dir.clone(),
            Box::new(CounterNonceSource::new(1)),
            Box::new(CountingAclEnforcer {
                calls: std::sync::Arc::clone(&acl_calls),
            }),
        );
        #[cfg(not(windows))]
        let fs_store = FsSlotStore::new(dir.clone(), Box::new(CounterNonceSource::new(1)));

        assert_raw_slot_store_contract(&fs_store);
        assert!(dir.join("spaces/slot.lmnkl.corrupt").is_file());
        #[cfg(windows)]
        assert!(
            acl_calls.load(AtomOrd::SeqCst) >= 15,
            "Windows ACL enforcer must be invoked on both confined writes and reads"
        );
        assert_local_blob_store_contract(&liminika_codec::MemoryBlobStore::new());
        assert_local_blob_store_contract(&fs_store);

        // Positive/negative owner-only ACL enforcement on FsSlotStore::read_confined_slot (R0-D3).
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            fs_store
                .write_confined_slot_atomic("acl/slot.a.lmnkl", b"secret-slot", true)
                .expect("write 0o600 slot");
            assert_eq!(
                fs_store
                    .read_confined_slot("acl/slot.a.lmnkl", 64)
                    .expect("0o600 read succeeds"),
                Some(b"secret-slot".to_vec())
            );
            let slot_path = dir.join("acl/slot.a.lmnkl");
            fs::set_permissions(&slot_path, fs::Permissions::from_mode(0o644))
                .expect("chmod 0o644");
            assert_eq!(
                fs_store
                    .read_confined_slot("acl/slot.a.lmnkl", 64)
                    .unwrap_err(),
                StorageError::TransientIo(std::io::ErrorKind::PermissionDenied)
            );
        }
        #[cfg(windows)]
        {
            let rejecting_store = FsSlotStore::new(
                dir.clone(),
                Box::new(CounterNonceSource::new(99)),
                Box::new(RejectingVerifyAclEnforcer),
            );
            rejecting_store
                .write_confined_slot_atomic("acl/slot.a.lmnkl", b"secret-slot", true)
                .expect("write slot");
            assert_eq!(
                rejecting_store
                    .read_confined_slot("acl/slot.a.lmnkl", 64)
                    .unwrap_err(),
                StorageError::Acl(AclEnforceError::VerificationFailed)
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    fn assert_local_blob_store_contract(store: &dyn LocalBlobStore) {
        assert!(matches!(
            store.put_blob("../escape.blob", b"bad"),
            Err(StorageError::PathGuard(_))
        ));
        assert_eq!(store.get_blob("replay/missing.lmr2", 64).unwrap(), None);
        store
            .put_blob("replay/snap0.lmr2", b"sealed-l2-blob")
            .expect("put_blob");
        assert_eq!(
            store.get_blob("replay/snap0.lmr2", 64).unwrap(),
            Some(b"sealed-l2-blob".to_vec())
        );
        assert_eq!(
            store.get_blob("replay/snap0.lmr2", 4),
            Err(StorageError::LimitExceeded)
        );
        store.delete_blob("replay/snap0.lmr2").expect("delete_blob");
        assert_eq!(store.get_blob("replay/snap0.lmr2", 64).unwrap(), None);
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
                StorageError::TransientIo(std::io::ErrorKind::PermissionDenied)
            );
            assert!(perm_out.is_empty());
        }

        // Owner-only file (`0o600` on Unix via `owner_only_unix = true`) reaches the size ceiling
        // check deterministically on Linux, macOS, and Windows and scrubs `out` on LimitExceeded.
        let file_path = dir.join("oversized.key");
        write_atomic_nonce_file(&file_path, &[0xABu8; 64], true, &nonce).expect("write owner-only");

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

        let _ = fs::remove_dir_all(&dir);
    }
}
