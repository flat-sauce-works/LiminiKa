// name: crates/store/src/fs_io.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thin physical filesystem I/O shell for `liminika-store` (`Rank 2`, `0` `Rank 0` imports).
//!
//! Confines all `std::fs`, OS wall-clock nonce (`SystemTime`), and `std::process` operations into
//! one pure-byte shell alongside [`crate::path_guard`]:
//! - Bounded reads (`Read::take(max_bytes + 1)`) returning raw byte buffers or `Zeroizing<Vec<u8>>`.
//! - Atomic sibling temp-file writes (`create_new`, `sync_all`, symlink/reparse verification, and
//!   retry-backed rename on Windows sharing/lock violations).
//! - Platform-hardened secret seed writes (Unix `0o600` mode; Windows `whoami.exe` + `icacls.exe`
//!   owner-only ACL with exclusive `share_mode(0)` and `FILE_FLAG_OPEN_REPARSE_POINT`).
//! - Fail-closed `.corrupt` quarantine with symlink/reparse and directory protection.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use zeroize::Zeroizing;

use crate::path_guard::{
    PathGuardError, reject_symlink_or_reparse_at, validate_confined_relative_path,
    validate_local_output_path,
};

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
const MAX_TEMP_CREATE_ATTEMPTS: usize = 16;

/// Crate-internal error returned by the thin filesystem shell before mapping into public store
/// error types.
pub(crate) enum FsIoError {
    PathGuard(PathGuardError),
    Rng(String),
    LimitExceeded,
    Io(String),
}

impl From<PathGuardError> for FsIoError {
    fn from(err: PathGuardError) -> Self {
        Self::PathGuard(err)
    }
}

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn disarmed(path: PathBuf) -> Self {
        Self { path, armed: false }
    }

    fn armed(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn arm(&mut self) {
        self.armed = true;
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
    let stem = target.file_name().and_then(|n| n.to_str()).unwrap_or("key");
    let file_name = format!(
        ".{stem}.tmp.{}.{}.{:016x}",
        std::process::id(),
        seq,
        u64::from_le_bytes(nonce),
    );
    Ok(parent_dir.join(file_name))
}

fn next_clock_temp_path(parent_dir: &Path, tag: &str) -> PathBuf {
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos()) as u64;
    let file_name = format!(".{tag}.{}.{nanos:016x}.{seq}.tmp", std::process::id());
    parent_dir.join(file_name)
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

/// Validates `path` via Track B path guard and reads up to `max_bytes` into a `Vec<u8>`.
pub(crate) fn read_bounded_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>, FsIoError> {
    validate_local_output_path(path)?;
    let file = File::open(path).map_err(|e| FsIoError::Io(e.to_string()))?;
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| FsIoError::Io(e.to_string()))?;
    if (buf.len() as u64) > max_bytes {
        return Err(FsIoError::LimitExceeded);
    }
    Ok(buf)
}

/// Validates `path` via Track B path guard and reads up to `max_bytes` into a zeroizing buffer.
pub(crate) fn read_bounded_file_zeroizing(
    path: &Path,
    max_bytes: u64,
) -> Result<Zeroizing<Vec<u8>>, FsIoError> {
    validate_local_output_path(path)?;
    let file = File::open(path).map_err(|e| FsIoError::Io(e.to_string()))?;
    let mut buf = Zeroizing::new(Vec::new());
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| FsIoError::Io(e.to_string()))?;
    if (buf.len() as u64) > max_bytes {
        return Err(FsIoError::LimitExceeded);
    }
    Ok(buf)
}

/// Validates a confined relative path under `root` and reads up to `max_bytes`.
///
/// Returns `Ok(None)` when the target file does not exist (`ErrorKind::NotFound`).
pub(crate) fn read_confined_bounded_file(
    root: &Path,
    rel_path: &str,
    max_bytes: u64,
) -> Result<Option<(PathBuf, Vec<u8>)>, FsIoError> {
    let target = validate_confined_relative_path(root, rel_path)?;
    let file = match File::open(&target) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(FsIoError::Io(e.to_string())),
    };
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| FsIoError::Io(e.to_string()))?;
    if (bytes.len() as u64) > max_bytes {
        return Err(FsIoError::LimitExceeded);
    }
    Ok(Some((target, bytes)))
}

/// Atomically writes `bytes` to a Track-B-validated local output path using a CSPRNG sibling temp
/// file, `sync_all`, symlink/reparse checks, and `rename_with_retry`.
pub(crate) fn write_atomic_key_public(
    path: &Path,
    default_label: &str,
    bytes: &[u8],
) -> Result<(), FsIoError> {
    validate_local_output_path(path)?;
    let label = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(default_label);
    reject_symlink_or_reparse_at(path, label)?;
    let parent_dir = parent_dir_for_save(path);
    if parent_dir != Path::new(".") {
        fs::create_dir_all(parent_dir).map_err(|e| FsIoError::Io(e.to_string()))?;
        reject_symlink_or_reparse_at(parent_dir, "<parent>")?;
    }
    let tmp_path = next_csprng_temp_path(parent_dir, path)?;
    let mut guard = TempFileGuard::disarmed(tmp_path.clone());
    {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| FsIoError::Io(e.to_string()))?;
        guard.arm();
        file.write_all(bytes)
            .map_err(|e| FsIoError::Io(e.to_string()))?;
        file.sync_all().map_err(|e| FsIoError::Io(e.to_string()))?;
    }
    reject_symlink_or_reparse_at(path, label)?;
    rename_with_retry(&tmp_path, path).map_err(|e| FsIoError::Io(e.to_string()))?;
    guard.disarm();
    Ok(())
}

/// Atomically writes a serialized package buffer to `output` with path validation, symlink/reparse
/// rejection, sibling temp-file `sync_all`, and retry-backed atomic rename.
pub(crate) fn write_atomic_package_file(
    output: &Path,
    default_label: &str,
    bytes: &[u8],
) -> Result<(), FsIoError> {
    validate_local_output_path(output)?;
    let parent = parent_dir_for_save(output);
    let label = output
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(default_label);
    if parent != Path::new(".") {
        fs::create_dir_all(parent)
            .map_err(|e| FsIoError::Io(format!("cannot create '{}': {e}", parent.display())))?;
    }
    reject_symlink_or_reparse_at(parent, "<parent>")?;
    reject_symlink_or_reparse_at(output, label)?;

    let mut created = None;
    for _ in 0..MAX_TEMP_CREATE_ATTEMPTS {
        let tmp_path = next_clock_temp_path(parent, label);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => {
                created = Some((tmp_path, file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(FsIoError::Io(format!(
                    "cannot create temp file for '{}': {e}",
                    output.display()
                )));
            }
        }
    }
    let (tmp_path, file) = created.ok_or_else(|| {
        FsIoError::Io(format!(
            "failed to allocate unique temp package next to '{}'",
            output.display()
        ))
    })?;
    let mut guard = TempFileGuard::armed(tmp_path.clone());
    {
        let mut file = file;
        file.write_all(bytes)
            .map_err(|e| FsIoError::Io(format!("cannot write '{}': {e}", tmp_path.display())))?;
        file.sync_all()
            .map_err(|e| FsIoError::Io(format!("cannot sync '{}': {e}", tmp_path.display())))?;
    }

    reject_symlink_or_reparse_at(output, label)?;
    rename_with_retry(&tmp_path, output)
        .map_err(|e| FsIoError::Io(format!("cannot rename '{}': {e}", output.display())))?;
    guard.disarm();
    Ok(())
}

/// Atomically writes confined `.lmnkl` state bytes beneath `root_dir/rel_path`, cleaning stale
/// legacy `.tmp` siblings while rejecting symlink/reparse targets.
pub(crate) fn write_atomic_confined_state(
    root_dir: &Path,
    rel_path: &str,
    ext_tag: &str,
    encoded: &[u8],
) -> Result<PathBuf, FsIoError> {
    let target = validate_confined_relative_path(root_dir, rel_path)?;
    let label = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("state.lmnkl");
    reject_symlink_or_reparse_at(&target, label)?;

    let legacy_tmp = append_suffix(&target, ".tmp");
    reject_symlink_or_reparse_at(&legacy_tmp, ".tmp")?;
    if let Ok(meta) = fs::symlink_metadata(&legacy_tmp) {
        if meta.is_dir() {
            return Err(FsIoError::Io(format!(
                "legacy temp path '{}' is a directory",
                legacy_tmp.display()
            )));
        }
        fs::remove_file(&legacy_tmp).map_err(|e| FsIoError::Io(e.to_string()))?;
    }

    let parent_dir = parent_dir_for_save(&target);
    if parent_dir != Path::new(".") {
        fs::create_dir_all(parent_dir).map_err(|e| FsIoError::Io(e.to_string()))?;
    }

    let mut created: Option<(PathBuf, File)> = None;
    for _ in 0..MAX_TEMP_CREATE_ATTEMPTS {
        let candidate = next_clock_temp_path(parent_dir, ext_tag);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                created = Some((candidate, file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(FsIoError::Io(e.to_string())),
        }
    }
    let (tmp_path, file) = created.ok_or_else(|| {
        FsIoError::Io(format!(
            "failed to allocate unique temp state file next to '{}'",
            target.display()
        ))
    })?;
    // Declare guard BEFORE binding `file` inside the inner scope so `file` is always closed
    // before `TempFileGuard::drop` removes `tmp_path` on error (required on Windows).
    let mut guard = TempFileGuard::armed(tmp_path.clone());
    {
        let mut file = file;
        file.write_all(encoded)
            .map_err(|e| FsIoError::Io(e.to_string()))?;
        file.sync_all().map_err(|e| FsIoError::Io(e.to_string()))?;
    }

    reject_symlink_or_reparse_at(&target, label)?;
    rename_with_retry(&tmp_path, &target).map_err(|e| FsIoError::Io(e.to_string()))?;
    guard.disarm();
    Ok(target)
}

/// Quarantines a corrupted or tampered state file to `<target>.corrupt`, refusing symlink,
/// reparse-point, or directory destinations.
pub(crate) fn quarantine_corrupt_file(target: &Path) {
    let corrupt_path = append_suffix(target, ".corrupt");
    if reject_symlink_or_reparse_at(&corrupt_path, ".corrupt").is_err() {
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
    validate_local_output_path(path)?;
    let label = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("signing_key");
    reject_symlink_or_reparse_at(path, label)?;
    let parent_dir = parent_dir_for_save(path);
    if parent_dir != Path::new(".") {
        fs::create_dir_all(parent_dir).map_err(|e| FsIoError::Io(e.to_string()))?;
        reject_symlink_or_reparse_at(parent_dir, "<parent>")?;
    }
    write_secret_seed_platform(parent_dir, path, label, seed)
}

#[cfg(unix)]
fn write_secret_seed_platform(
    parent_dir: &Path,
    path: &Path,
    label: &str,
    seed: &[u8],
) -> Result<(), FsIoError> {
    use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};

    let tmp_path = next_csprng_temp_path(parent_dir, path)?;
    let mut guard = TempFileGuard::disarmed(tmp_path.clone());
    {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true).mode(0o600);
        let mut file = opts
            .open(&tmp_path)
            .map_err(|e| FsIoError::Io(e.to_string()))?;
        guard.arm();
        file.set_permissions(fs::Permissions::from_mode(0o600))
            .map_err(|e| FsIoError::Io(e.to_string()))?;
        file.write_all(seed)
            .map_err(|e| FsIoError::Io(e.to_string()))?;
        file.sync_all().map_err(|e| FsIoError::Io(e.to_string()))?;
    }
    reject_symlink_or_reparse_at(path, label)?;
    fs::rename(&tmp_path, path).map_err(|e| FsIoError::Io(e.to_string()))?;
    guard.disarm();
    Ok(())
}

#[cfg(windows)]
pub(crate) fn resolve_system32_tool(tool_name: &str) -> Result<PathBuf, FsIoError> {
    let sys_root = std::env::var_os("SystemRoot").ok_or_else(|| {
        FsIoError::Io(
            "SystemRoot environment variable is unset; cannot apply owner-only ACL".to_string(),
        )
    })?;
    if sys_root.is_empty() {
        return Err(FsIoError::Io(
            "SystemRoot environment variable is empty; cannot apply owner-only ACL".to_string(),
        ));
    }
    let exe = PathBuf::from(sys_root).join("System32").join(tool_name);
    if !exe.is_file() {
        return Err(FsIoError::Io(format!(
            "required system utility '{}' not found",
            exe.display()
        )));
    }
    Ok(exe)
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
    label: &str,
    seed: &[u8],
) -> Result<(), FsIoError> {
    use std::os::windows::fs::{MetadataExt as _, OpenOptionsExt as _};

    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

    let whoami_exe = resolve_system32_tool("whoami.exe")?;
    let icacls_exe = resolve_system32_tool("icacls.exe")?;
    let owner_sid = current_windows_owner_sid(&whoami_exe)?;

    let tmp_path = next_csprng_temp_path(parent_dir, path)?;
    let mut guard = TempFileGuard::disarmed(tmp_path.clone());
    {
        let mut create_opts = OpenOptions::new();
        create_opts.write(true).create_new(true);
        let _empty = create_opts
            .open(&tmp_path)
            .map_err(|e| FsIoError::Io(e.to_string()))?;
        guard.arm();
    }

    reject_symlink_or_reparse_at(&tmp_path, label)?;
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
        .args(["/inheritance:r", "/grant:r", &grant_arg, "/L", "/Q"])
        .output()
        .map_err(|e| FsIoError::Io(format!("failed to execute icacls.exe: {e}")))?
        .status;
    if !acl_status.success() {
        return Err(FsIoError::Io(format!(
            "icacls.exe failed to apply owner-only ACL (status {acl_status})"
        )));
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
        {
            return Err(FsIoError::PathGuard(PathGuardError::SymlinkComponent(
                label.to_string(),
            )));
        }
        file.set_len(0).map_err(|e| FsIoError::Io(e.to_string()))?;
        file.write_all(seed)
            .map_err(|e| FsIoError::Io(e.to_string()))?;
        file.sync_all().map_err(|e| FsIoError::Io(e.to_string()))?;
    }

    reject_symlink_or_reparse_at(path, label)?;
    rename_with_retry(&tmp_path, path).map_err(|e| FsIoError::Io(e.to_string()))?;
    guard.disarm();
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn write_secret_seed_platform(
    parent_dir: &Path,
    path: &Path,
    label: &str,
    seed: &[u8],
) -> Result<(), FsIoError> {
    let tmp_path = next_csprng_temp_path(parent_dir, path)?;
    let mut guard = TempFileGuard::disarmed(tmp_path.clone());
    {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| FsIoError::Io(e.to_string()))?;
        guard.arm();
        file.write_all(seed)
            .map_err(|e| FsIoError::Io(e.to_string()))?;
        file.sync_all().map_err(|e| FsIoError::Io(e.to_string()))?;
    }
    reject_symlink_or_reparse_at(path, label)?;
    fs::rename(&tmp_path, path).map_err(|e| FsIoError::Io(e.to_string()))?;
    guard.disarm();
    Ok(())
}
