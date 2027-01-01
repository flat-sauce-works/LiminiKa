// name: platform/process/src/acl.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Windows System32 owner-only ACL realization of [`liminika_codec::FileAclEnforcer`].
//!
//! Resolves `whoami.exe` and `icacls.exe` exclusively beneath a verified non-reparse
//! `%SystemRoot%\System32` directory, removes broad inherited ACEs (`Everyone`,
//! `Authenticated Users`, `BUILTIN\Users`), grants owner full control (`*<SID>:(F)`), and runs
//! post-ACL verification fail-closed.

#[cfg(windows)]
use std::collections::hash_map::RandomState;
#[cfg(windows)]
use std::hash::BuildHasher as _;
use std::path::{Component, Path, PathBuf, Prefix};
#[cfg(windows)]
use std::sync::OnceLock;
#[cfg(windows)]
use std::sync::atomic::{AtomicU64, Ordering};

use liminika_codec::{AclEnforceError, FileAclEnforcer, ProcessError};
#[cfg(windows)]
use liminika_codec::{PathGuardError, PathSyntaxReason};

#[cfg(windows)]
static CACHED_OWNER_SID: OnceLock<String> = OnceLock::new();

#[cfg(windows)]
static SDDL_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(windows)]
const MAX_SDDL_SAVE_BYTES: u64 = 64 * 1024;

/// Physical Windows System32 [`FileAclEnforcer`] (`whoami.exe` + `icacls.exe`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WindowsSystem32AclEnforcer;

impl WindowsSystem32AclEnforcer {
    /// Constructs a [`WindowsSystem32AclEnforcer`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

#[cfg(windows)]
fn is_symlink_or_reparse_point(meta: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt as _;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
    meta.file_type().is_symlink() || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
}

#[cfg(not(windows))]
fn is_symlink_or_reparse_point(meta: &std::fs::Metadata) -> bool {
    meta.file_type().is_symlink()
}

#[cfg(target_os = "macos")]
fn is_known_os_system_ancestor_symlink(path: &Path) -> bool {
    matches!(path.to_str(), Some("/var" | "/tmp"))
}

#[cfg(target_os = "linux")]
fn is_known_os_system_ancestor_symlink(path: &Path) -> bool {
    matches!(path.to_str(), Some("/bin" | "/sbin" | "/lib" | "/lib64"))
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
const fn is_known_os_system_ancestor_symlink(_path: &Path) -> bool {
    false
}

/// Validates a Windows local disk prefix strictly under Positive-Only Cut (`Prefix::Disk` or
/// `Prefix::VerbatimDisk` only), rejecting UNC, VerbatimUNC, DeviceNS, and Verbatim namespaces.
#[inline]
fn is_allowed_disk_prefix(prefix: Prefix<'_>) -> bool {
    matches!(prefix, Prefix::Disk(_) | Prefix::VerbatimDisk(_))
}

#[cfg(windows)]
fn is_valid_windows_normal_segment(seg: &str) -> bool {
    !seg.is_empty()
        && !seg.chars().any(char::is_control)
        && !seg.contains(':')
        && !seg.ends_with('.')
        && !seg.ends_with(' ')
}

#[cfg(windows)]
fn is_valid_windows_bootstrap_dir(val: &std::ffi::OsStr) -> bool {
    let Some(s) = val.to_str() else {
        return false;
    };
    if s.is_empty() || s.chars().any(char::is_control) {
        return false;
    }
    let path = Path::new(s);
    if !path.is_absolute() {
        return false;
    }
    let mut saw_disk = false;
    let mut saw_root = false;
    let mut saw_normal = false;
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => {
                if !is_allowed_disk_prefix(p.kind()) {
                    return false;
                }
                saw_disk = true;
            }
            Component::RootDir => {
                if !saw_disk {
                    return false;
                }
                saw_root = true;
            }
            Component::CurDir => {}
            Component::ParentDir => return false,
            Component::Normal(seg) => {
                let Some(seg_str) = seg.to_str() else {
                    return false;
                };
                if !is_valid_windows_normal_segment(seg_str) {
                    return false;
                }
                saw_normal = true;
            }
        }
    }
    saw_disk && saw_root && saw_normal
}

/// Validates an executable path for [`crate::VerifiedProcessLauncher`], confining all `std::fs`
/// and `std::os` metadata inspection to `platform/process/src/acl.rs` (`EA-01`).
pub(crate) fn validate_executable_path(executable: &Path) -> Result<(), ProcessError> {
    if executable.as_os_str().is_empty() || !executable.is_absolute() {
        return Err(ProcessError::InvalidPermit);
    }
    let Some(raw_str) = executable.to_str() else {
        return Err(ProcessError::InvalidPermit);
    };
    if raw_str.chars().any(char::is_control) {
        return Err(ProcessError::InvalidPermit);
    }
    let components: Vec<Component<'_>> = executable.components().collect();
    if components.iter().any(|c| matches!(c, Component::ParentDir)) {
        return Err(ProcessError::InvalidPermit);
    }
    let Some(last_normal_idx) = components
        .iter()
        .rposition(|c| matches!(c, Component::Normal(_)))
    else {
        return Err(ProcessError::InvalidPermit);
    };
    let mut saw_disk_prefix = false;
    let mut saw_root_after_disk = false;
    let mut cur = PathBuf::new();
    for (idx, comp) in components.into_iter().enumerate() {
        match comp {
            Component::Prefix(prefix_comp) => {
                if !is_allowed_disk_prefix(prefix_comp.kind()) {
                    return Err(ProcessError::InvalidPermit);
                }
                saw_disk_prefix = true;
                cur.push(prefix_comp.as_os_str());
            }
            Component::RootDir => {
                if saw_disk_prefix {
                    saw_root_after_disk = true;
                }
                cur.push(comp.as_os_str());
            }
            Component::CurDir => {}
            Component::ParentDir => return Err(ProcessError::InvalidPermit),
            Component::Normal(seg) => {
                let Some(seg_str) = seg.to_str() else {
                    return Err(ProcessError::InvalidPermit);
                };
                if seg_str.chars().any(char::is_control) {
                    return Err(ProcessError::InvalidPermit);
                }
                let is_leaf = idx == last_normal_idx;
                #[cfg(windows)]
                {
                    if !is_valid_windows_normal_segment(seg_str) {
                        return Err(ProcessError::InvalidPermit);
                    }
                    if is_leaf {
                        let lower = seg_str.to_ascii_lowercase();
                        if lower.len() <= 4 || !lower.ends_with(".exe") {
                            return Err(ProcessError::InvalidPermit);
                        }
                    }
                }
                cur.push(seg);
                let meta = std::fs::symlink_metadata(&cur)
                    .map_err(|e| ProcessError::SpawnFailed(e.kind()))?;
                if is_symlink_or_reparse_point(&meta) {
                    if is_leaf || !is_known_os_system_ancestor_symlink(&cur) {
                        return Err(ProcessError::InvalidPermit);
                    }
                } else if is_leaf && !meta.file_type().is_file() {
                    return Err(ProcessError::InvalidPermit);
                }
            }
        }
    }
    if saw_disk_prefix && !saw_root_after_disk {
        return Err(ProcessError::InvalidPermit);
    }
    Ok(())
}

/// Returns the minimal OS bootstrap environment variables needed on Windows after `.env_clear()`,
/// keeping `std::env` strictly confined to `platform/process/src/acl.rs` (`EA-01`).
#[cfg(windows)]
pub(crate) fn windows_minimal_bootstrap_env() -> Vec<(&'static str, std::ffi::OsString)> {
    let mut vars = Vec::new();
    for key in ["SystemRoot", "WINDIR"] {
        if let Some(val) = std::env::var_os(key)
            && is_valid_windows_bootstrap_dir(&val)
        {
            vars.push((key, val));
        }
    }
    vars
}

/// Returns the Windows bootstrap environment for read-only physical resource probes:
/// [`windows_minimal_bootstrap_env`] plus a validated local-disk `ProgramFiles` directory (needed
/// by vendor device-management libraries to locate their installation directory). Keeps
/// `std::env` strictly confined to `platform/process/src/acl.rs` (`EA-01`).
#[cfg(windows)]
pub(crate) fn windows_probe_bootstrap_env() -> Vec<(&'static str, std::ffi::OsString)> {
    let mut vars = windows_minimal_bootstrap_env();
    if let Some(val) = std::env::var_os("ProgramFiles")
        && is_valid_windows_bootstrap_dir(&val)
    {
        vars.push(("ProgramFiles", val));
    }
    vars
}

#[cfg(windows)]
fn reject_reparse_at(path: &Path, depth: usize) -> Result<(), AclEnforceError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if is_symlink_or_reparse_point(&meta) {
                return Err(AclEnforceError::PathGuard(
                    PathGuardError::SymlinkComponent { depth },
                ));
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(AclEnforceError::Io(e.kind())),
    }
}

#[cfg(windows)]
fn reject_ancestor_and_leaf_reparse(path: &Path) -> Result<PathBuf, AclEnforceError> {
    let mut cur = PathBuf::new();
    let mut depth = 0usize;
    let mut saw_disk_prefix = false;
    let mut saw_root_after_disk = false;
    for comp in path.components() {
        match comp {
            Component::Prefix(prefix_comp) => {
                if !is_allowed_disk_prefix(prefix_comp.kind()) {
                    return Err(AclEnforceError::PathGuard(
                        PathGuardError::DisallowedPathSyntax(
                            PathSyntaxReason::DisallowedNamespacePrefix,
                        ),
                    ));
                }
                saw_disk_prefix = true;
                cur.push(prefix_comp.as_os_str());
            }
            Component::RootDir => {
                if saw_disk_prefix {
                    saw_root_after_disk = true;
                }
                cur.push(comp.as_os_str());
            }
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(AclEnforceError::PathGuard(
                    PathGuardError::DisallowedPathSyntax(PathSyntaxReason::ParentTraversalInRoot),
                ));
            }
            Component::Normal(seg) => {
                let seg_str = seg
                    .to_str()
                    .ok_or(AclEnforceError::PathGuard(PathGuardError::InvalidUtf8))?;
                if !is_valid_windows_normal_segment(seg_str) {
                    return Err(AclEnforceError::PathGuard(
                        PathGuardError::DisallowedPathSyntax(
                            PathSyntaxReason::DisallowedNamespacePrefix,
                        ),
                    ));
                }
                cur.push(seg);
                depth = depth.saturating_add(1);
                reject_reparse_at(&cur, depth)?;
            }
        }
    }
    if saw_disk_prefix && !saw_root_after_disk {
        return Err(AclEnforceError::PathGuard(
            PathGuardError::DisallowedPathSyntax(PathSyntaxReason::DriveRelativePath),
        ));
    }
    Ok(cur)
}

#[cfg(windows)]
const MAX_SDDL_TMP_ATTEMPTS: usize = 64;

#[cfg(windows)]
const WIN_ERROR_SHARING_VIOLATION: i32 = 32;

#[cfg(windows)]
const WIN_ERROR_LOCK_VIOLATION: i32 = 33;

#[cfg(windows)]
fn next_unpredictable_sddl_dir_name(pid: u32, seq: u64) -> String {
    let tid = std::thread::current().id();
    let hi = RandomState::new().hash_one((pid, tid, seq, 0xA5A5_5A5A_1357_2468u64));
    let lo = RandomState::new().hash_one((seq, pid, tid, 0x5A5A_A5A5_9BDF_ECA8u64, hi));
    format!("lmnk_sddl_{pid}_{seq}_{hi:016x}{lo:016x}")
}

#[cfg(windows)]
fn yield_retry_backoff(attempt: usize) {
    // Bounded millisecond backoff (< 1 s cumulative across retries) using `core::time::Duration`
    // so `platform/process` never imports `std::time` clocks while letting `icacls`/Defender
    // handle drains settle under heavy parallel NTFS load.
    const BACKOFF_MS: [u64; 5] = [10, 25, 50, 100, 150];
    let ms = BACKOFF_MS[attempt.min(BACKOFF_MS.len() - 1)];
    std::thread::sleep(core::time::Duration::from_millis(ms));
}

#[cfg(windows)]
struct SddlTempDirGuard {
    dir: PathBuf,
    sddl_file: PathBuf,
}

#[cfg(windows)]
impl SddlTempDirGuard {
    fn create() -> Result<Self, AclEnforceError> {
        let tmp_root = std::env::temp_dir();
        reject_ancestor_and_leaf_reparse(&tmp_root)?;
        let pid = std::process::id();
        for _ in 0..MAX_SDDL_TMP_ATTEMPTS {
            let seq = SDDL_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = tmp_root.join(next_unpredictable_sddl_dir_name(pid, seq));
            match std::fs::create_dir(&dir) {
                Ok(()) => {
                    reject_reparse_at(&dir, 0)?;
                    let sddl_file = dir.join("acl.sddl");
                    return Ok(Self { dir, sddl_file });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(AclEnforceError::Io(e.kind())),
            }
        }
        Err(AclEnforceError::VerificationFailed)
    }
}

#[cfg(windows)]
impl Drop for SddlTempDirGuard {
    fn drop(&mut self) {
        for attempt in 0..3usize {
            let file_done = match std::fs::remove_file(&self.sddl_file) {
                Ok(()) => true,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
                Err(_) => false,
            };
            let dir_done = match std::fs::remove_dir(&self.dir) {
                Ok(()) => true,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
                Err(_) => false,
            };
            if file_done && dir_done {
                break;
            }
            if attempt < 2 {
                yield_retry_backoff(attempt);
            }
        }
    }
}

/// Validates a candidate Windows `%SystemRoot%` string fail-closed (cross-OS pure helper
/// shared by `resolve_system32_tool` and portable unit tests).
///
/// # Errors
/// Returns [`AclEnforceError::InvalidSystemRoot`] when missing, empty, UNC/verbatim, relative, or
/// containing traversal segments.
#[cfg(any(windows, test))]
pub(crate) fn validate_windows_system_root_str(
    sys_root: Option<&str>,
) -> Result<&str, AclEnforceError> {
    let raw = sys_root.ok_or(AclEnforceError::InvalidSystemRoot)?;
    let bytes = raw.as_bytes();
    if bytes.len() < 3
        || !bytes[0].is_ascii_alphabetic()
        || bytes[1] != b':'
        || (bytes[2] != b'\\' && bytes[2] != b'/')
    {
        return Err(AclEnforceError::InvalidSystemRoot);
    }
    if bytes.iter().any(|&b| b == 0 || b < 0x20 || b == 0x7F) {
        return Err(AclEnforceError::InvalidSystemRoot);
    }
    for seg in raw[3..].split(['\\', '/']) {
        if seg == "." || seg == ".." {
            return Err(AclEnforceError::InvalidSystemRoot);
        }
    }
    Ok(raw)
}

/// Resolves a trusted executable inside `%SystemRoot%\System32`, rejecting relative/UNC
/// `SystemRoot` values and any symlink/reparse component along the path.
///
/// # Errors
/// Returns [`AclEnforceError`] if `SystemRoot` is invalid or `tool_name` is missing or a reparse
/// point.
#[cfg(windows)]
pub fn resolve_system32_tool(tool_name: &str) -> Result<PathBuf, AclEnforceError> {
    let sys_root = std::env::var_os("SystemRoot").ok_or(AclEnforceError::InvalidSystemRoot)?;
    if !is_valid_windows_bootstrap_dir(&sys_root) {
        return Err(AclEnforceError::InvalidSystemRoot);
    }
    let sys_root_str = validate_windows_system_root_str(sys_root.to_str())?;
    let root_path = Path::new(sys_root_str);
    let mut cur = PathBuf::new();
    let mut depth = 0usize;
    for comp in root_path.components() {
        match comp {
            Component::Prefix(prefix_comp) => {
                if !is_allowed_disk_prefix(prefix_comp.kind()) {
                    return Err(AclEnforceError::InvalidSystemRoot);
                }
                cur.push(prefix_comp.as_os_str());
            }
            Component::RootDir => cur.push(comp.as_os_str()),
            Component::Normal(seg) => {
                cur.push(seg);
                depth = depth.saturating_add(1);
                reject_reparse_at(&cur, depth)?;
            }
            Component::CurDir | Component::ParentDir => {
                return Err(AclEnforceError::InvalidSystemRoot);
            }
        }
    }

    cur.push("System32");
    depth = depth.saturating_add(1);
    reject_reparse_at(&cur, depth)?;
    cur.push(tool_name);
    depth = depth.saturating_add(1);
    reject_reparse_at(&cur, depth)?;

    let meta = std::fs::symlink_metadata(&cur).map_err(|_| AclEnforceError::ToolMissing)?;
    if is_symlink_or_reparse_point(&meta) || !meta.file_type().is_file() {
        return Err(AclEnforceError::ToolMissing);
    }
    Ok(cur)
}

/// Parses a single-line CSV `whoami.exe /user /fo csv /nh` output buffer and returns the ASCII
/// owner SID (`S-1-...`), tolerating non-UTF-8 locales (such as CP932) and commas inside the
/// account-name column while rejecting malformed or multi-line outputs fail-closed.
///
/// # Errors
/// Returns [`AclEnforceError::CommandFailed`] if `raw` does not carry a valid Windows SID.
pub fn parse_whoami_csv_sid(raw: &[u8]) -> Result<String, AclEnforceError> {
    const MAX_SID_BYTES: usize = 184;

    let mut start = 0usize;
    while start < raw.len() && matches!(raw[start], b'\r' | b'\n') {
        start += 1;
    }
    let mut end = raw.len();
    while end > start && matches!(raw[end - 1], b' ' | b'\t' | b'\r' | b'\n') {
        end -= 1;
    }
    let trimmed = &raw[start..end];
    if trimmed.is_empty() || trimmed[trimmed.len() - 1] != b'"' {
        return Err(AclEnforceError::CommandFailed);
    }
    if trimmed.contains(&b'\n') {
        return Err(AclEnforceError::CommandFailed);
    }
    let without_trailing_quote = &trimmed[..trimmed.len() - 1];
    let Some(open_quote) = without_trailing_quote.iter().rposition(|&b| b == b'"') else {
        return Err(AclEnforceError::CommandFailed);
    };
    if open_quote < 3
        || without_trailing_quote[open_quote - 1] != b','
        || without_trailing_quote[open_quote - 2] != b'"'
        || without_trailing_quote[0] != b'"'
    {
        return Err(AclEnforceError::CommandFailed);
    }

    let sid_bytes = &without_trailing_quote[open_quote + 1..];
    if sid_bytes.len() > MAX_SID_BYTES || !sid_bytes.starts_with(b"S-1-") {
        return Err(AclEnforceError::CommandFailed);
    }
    let mut sub_count = 0usize;
    for part in sid_bytes[4..].split(|&b| b == b'-') {
        if part.is_empty() || !part.iter().all(u8::is_ascii_digit) {
            return Err(AclEnforceError::CommandFailed);
        }
        sub_count += 1;
    }
    if sub_count < 2 {
        return Err(AclEnforceError::CommandFailed);
    }

    let sid = std::str::from_utf8(sid_bytes).map_err(|_| AclEnforceError::CommandFailed)?;
    Ok(sid.to_string())
}

#[cfg(windows)]
fn current_windows_owner_sid(whoami_exe: &Path) -> Result<String, AclEnforceError> {
    let output = std::process::Command::new(whoami_exe)
        .args(["/user", "/fo", "csv", "/nh"])
        .output()
        .map_err(|e| AclEnforceError::Io(e.kind()))?;
    if !output.status.success() {
        return Err(AclEnforceError::CommandFailed);
    }
    parse_whoami_csv_sid(&output.stdout)
}

#[cfg(windows)]
fn cached_windows_owner_sid() -> Result<String, AclEnforceError> {
    if let Some(sid) = CACHED_OWNER_SID.get() {
        return Ok(sid.clone());
    }
    let whoami_exe = resolve_system32_tool("whoami.exe")?;
    let sid = current_windows_owner_sid(&whoami_exe)?;
    let _ = CACHED_OWNER_SID.set(sid.clone());
    Ok(sid)
}

fn decode_icacls_save_text(raw: &[u8]) -> Result<String, AclEnforceError> {
    if raw.is_empty() {
        return Err(AclEnforceError::VerificationFailed);
    }
    let (utf16_bytes, is_utf16) = if raw.len() >= 2 && raw[0] == 0xFF && raw[1] == 0xFE {
        (&raw[2..], true)
    } else if raw.len() >= 2
        && raw.len().is_multiple_of(2)
        && raw.iter().skip(1).step_by(2).any(|&b| b == 0)
    {
        (raw, true)
    } else {
        (raw, false)
    };

    if is_utf16 {
        if !utf16_bytes.len().is_multiple_of(2) {
            return Err(AclEnforceError::VerificationFailed);
        }
        let units: Vec<u16> = utf16_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        String::from_utf16(&units).map_err(|_| AclEnforceError::VerificationFailed)
    } else {
        if raw.contains(&0) {
            return Err(AclEnforceError::VerificationFailed);
        }
        std::str::from_utf8(raw)
            .map(str::to_string)
            .map_err(|_| AclEnforceError::VerificationFailed)
    }
}

fn trustee_matches_owner_sid(trustee: &str, owner_sid: &str) -> bool {
    if trustee.eq_ignore_ascii_case(owner_sid) {
        return true;
    }
    if owner_sid.eq_ignore_ascii_case("S-1-5-18") && trustee.eq_ignore_ascii_case("SY") {
        return true;
    }
    if owner_sid.eq_ignore_ascii_case("S-1-5-19") && trustee.eq_ignore_ascii_case("LS") {
        return true;
    }
    if owner_sid.eq_ignore_ascii_case("S-1-5-20") && trustee.eq_ignore_ascii_case("NS") {
        return true;
    }
    if owner_sid.starts_with("S-1-5-21-")
        && owner_sid.ends_with("-500")
        && trustee.eq_ignore_ascii_case("LA")
    {
        return true;
    }
    false
}

#[cfg(any(windows, test))]
fn is_valid_canonical_sid(s: &str) -> bool {
    const MAX_SID_BYTES: usize = 184;
    let bytes = s.as_bytes();
    if bytes.len() > MAX_SID_BYTES || !bytes.starts_with(b"S-1-") {
        return false;
    }
    let mut sub_count = 0usize;
    for part in bytes[4..].split(|&b| b == b'-') {
        if part.is_empty() || !part.iter().all(u8::is_ascii_digit) {
            return false;
        }
        sub_count += 1;
    }
    sub_count >= 2
}

#[cfg(any(windows, test))]
fn sddl_trustee_to_canonical_sid(trustee: &str, owner_sid: &str) -> Option<String> {
    if is_valid_canonical_sid(trustee) {
        return Some(trustee.to_string());
    }
    let well_known = match trustee.to_ascii_uppercase().as_str() {
        "WD" => Some("S-1-1-0"),
        "CO" => Some("S-1-3-0"),
        "CG" => Some("S-1-3-1"),
        "OW" => Some("S-1-3-4"),
        "IU" => Some("S-1-5-4"),
        "SU" => Some("S-1-5-6"),
        "AN" => Some("S-1-5-7"),
        "PS" => Some("S-1-5-10"),
        "AU" => Some("S-1-5-11"),
        "RC" => Some("S-1-5-12"),
        "SY" => Some("S-1-5-18"),
        "LS" => Some("S-1-5-19"),
        "NS" => Some("S-1-5-20"),
        "WR" => Some("S-1-5-33"),
        "BA" => Some("S-1-5-32-544"),
        "BU" => Some("S-1-5-32-545"),
        "BG" => Some("S-1-5-32-546"),
        "PU" => Some("S-1-5-32-547"),
        "AO" => Some("S-1-5-32-548"),
        "SO" => Some("S-1-5-32-549"),
        "PO" => Some("S-1-5-32-550"),
        "BO" => Some("S-1-5-32-551"),
        "RE" => Some("S-1-5-32-552"),
        "RU" => Some("S-1-5-32-554"),
        "RD" => Some("S-1-5-32-555"),
        "NO" => Some("S-1-5-32-556"),
        "AC" => Some("S-1-15-2-1"),
        _ => None,
    };
    if let Some(sid) = well_known {
        return Some(sid.to_string());
    }
    if owner_sid.starts_with("S-1-5-21-")
        && let Some((domain_prefix, _rid)) = owner_sid.rsplit_once('-')
    {
        let rid = match trustee.to_ascii_uppercase().as_str() {
            "LA" => Some("500"),
            "LG" => Some("501"),
            "DA" => Some("512"),
            "DU" => Some("513"),
            "DG" => Some("514"),
            "DC" => Some("515"),
            "DD" => Some("516"),
            "CA" => Some("517"),
            "SA" => Some("518"),
            "EA" => Some("519"),
            "PA" => Some("520"),
            _ => None,
        };
        if let Some(r) = rid {
            let candidate = format!("{domain_prefix}-{r}");
            if is_valid_canonical_sid(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

fn extract_dacl_section(sddl: &str) -> Result<&str, AclEnforceError> {
    let bytes = sddl.as_bytes();
    let mut depth = 0usize;
    let mut dacl_start: Option<usize> = None;
    let mut dacl_end = sddl.len();
    let mut saw_sacl = false;

    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => {
                if depth == 0 {
                    return Err(AclEnforceError::VerificationFailed);
                }
                depth -= 1;
            }
            b':' if depth == 0 && i >= 1 => {
                let tag = bytes[i - 1];
                if tag == b'D' {
                    if dacl_start.is_some() {
                        return Err(AclEnforceError::VerificationFailed);
                    }
                    dacl_start = Some(i + 1);
                } else if tag == b'S' && dacl_start.is_some() && !saw_sacl {
                    dacl_end = i - 1;
                    saw_sacl = true;
                }
            }
            _ => {}
        }
        i += 1;
    }
    if depth != 0 {
        return Err(AclEnforceError::VerificationFailed);
    }
    let start = dacl_start.ok_or(AclEnforceError::VerificationFailed)?;
    Ok(&sddl[start..dacl_end])
}

fn validate_dacl_flags(flags: &str) -> Result<(), AclEnforceError> {
    if flags.contains("NO_ACCESS_CONTROL") {
        return Err(AclEnforceError::VerificationFailed);
    }
    let mut saw_protected = false;
    let mut rest = flags;
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix("AI") {
            rest = after;
        } else if let Some(after) = rest.strip_prefix("AR") {
            rest = after;
        } else if let Some(after) = rest.strip_prefix('P') {
            saw_protected = true;
            rest = after;
        } else {
            return Err(AclEnforceError::VerificationFailed);
        }
    }
    if !saw_protected {
        return Err(AclEnforceError::VerificationFailed);
    }
    Ok(())
}

fn validate_owner_ace(ace_body: &str, owner_sid: &str) -> Result<(), AclEnforceError> {
    let parts: Vec<&str> = ace_body.split(';').collect();
    if parts.len() != 6 {
        return Err(AclEnforceError::VerificationFailed);
    }
    let [ace_type, ace_flags, rights, obj_guid, inh_obj_guid, trustee] =
        [parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]];
    if ace_type != "A" || !obj_guid.is_empty() || !inh_obj_guid.is_empty() {
        return Err(AclEnforceError::VerificationFailed);
    }
    if !ace_flags.len().is_multiple_of(2) {
        return Err(AclEnforceError::VerificationFailed);
    }
    for flag_pair in ace_flags.as_bytes().as_chunks::<2>().0 {
        if flag_pair == b"ID" {
            return Err(AclEnforceError::VerificationFailed);
        }
    }
    let is_full_rights = rights.eq_ignore_ascii_case("FA")
        || rights.eq_ignore_ascii_case("GA")
        || rights
            .strip_prefix("0x")
            .or_else(|| rights.strip_prefix("0X"))
            .and_then(|hex| u32::from_str_radix(hex, 16).ok())
            .is_some_and(|mask| mask == 0x001F_01FF || mask == 0x1000_0000);
    if !is_full_rights {
        return Err(AclEnforceError::VerificationFailed);
    }
    if !trustee_matches_owner_sid(trustee, owner_sid) {
        return Err(AclEnforceError::VerificationFailed);
    }
    Ok(())
}

/// Parses a locale-independent `icacls <path> /save <tmp>` SDDL dump (UTF-16LE with or without
/// BOM, or UTF-8) and verifies fail-closed that:
/// 1. Exactly one file entry matching `expected_file_name` is present,
/// 2. Its DACL is protected (`D:P` / `D:PAI`, inheritance blocked),
/// 3. Every ACE is a non-inherited full-control Access-Allowed ACE (`A`, no `ID`) strictly bound
///    to `owner_sid` (rejecting `WD`/`AU`/`BU`/`SY`/`BA` or any other trustee).
///
/// # Errors
/// Returns [`AclEnforceError::VerificationFailed`] on malformed SDDL, unprotected DACL, inherited
/// ACEs, missing owner full control, or any non-owner trustee.
pub fn verify_icacls_save_sddl(
    raw: &[u8],
    expected_file_name: &str,
    owner_sid: &str,
) -> Result<(), AclEnforceError> {
    if expected_file_name.is_empty() || !owner_sid.starts_with("S-1-") {
        return Err(AclEnforceError::VerificationFailed);
    }
    let text = decode_icacls_save_text(raw)?;
    let lines: Vec<&str> = text
        .lines()
        .map(|l| l.trim_end_matches('\r'))
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() != 2 {
        return Err(AclEnforceError::VerificationFailed);
    }
    let saved_name = lines[0].trim_start_matches('\u{FEFF}');
    if !saved_name.eq_ignore_ascii_case(expected_file_name) {
        return Err(AclEnforceError::VerificationFailed);
    }
    let dacl = extract_dacl_section(lines[1].trim())?;
    let first_paren = dacl.find('(').ok_or(AclEnforceError::VerificationFailed)?;
    validate_dacl_flags(&dacl[..first_paren])?;

    let mut rest = &dacl[first_paren..];
    let mut ace_count = 0usize;
    while !rest.is_empty() {
        let Some(after_open) = rest.strip_prefix('(') else {
            return Err(AclEnforceError::VerificationFailed);
        };
        let Some(close_idx) = after_open.find(')') else {
            return Err(AclEnforceError::VerificationFailed);
        };
        validate_owner_ace(&after_open[..close_idx], owner_sid)?;
        ace_count += 1;
        rest = &after_open[close_idx + 1..];
    }
    if ace_count == 0 {
        return Err(AclEnforceError::VerificationFailed);
    }
    Ok(())
}

#[cfg(any(windows, test))]
fn extract_non_owner_dacl_sids(
    raw: &[u8],
    expected_file_name: &str,
    owner_sid: &str,
) -> Result<Vec<String>, AclEnforceError> {
    const MAX_RESIDUAL_TRUSTEES: usize = 32;
    let text = decode_icacls_save_text(raw)?;
    let lines: Vec<&str> = text
        .lines()
        .map(|l| l.trim_end_matches('\r'))
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() != 2 {
        return Err(AclEnforceError::VerificationFailed);
    }
    let saved_name = lines[0].trim_start_matches('\u{FEFF}');
    if !saved_name.eq_ignore_ascii_case(expected_file_name) {
        return Err(AclEnforceError::VerificationFailed);
    }
    let dacl = extract_dacl_section(lines[1].trim())?;
    let Some(first_paren) = dacl.find('(') else {
        return Ok(Vec::new());
    };
    let mut rest = &dacl[first_paren..];
    let mut extra_sids: Vec<String> = Vec::new();
    while !rest.is_empty() {
        let Some(after_open) = rest.strip_prefix('(') else {
            return Err(AclEnforceError::VerificationFailed);
        };
        let Some(close_idx) = after_open.find(')') else {
            return Err(AclEnforceError::VerificationFailed);
        };
        let ace_body = &after_open[..close_idx];
        let parts: Vec<&str> = ace_body.split(';').collect();
        if parts.len() >= 6 {
            let trustee = parts[5];
            if !trustee_matches_owner_sid(trustee, owner_sid) {
                let Some(sid) = sddl_trustee_to_canonical_sid(trustee, owner_sid) else {
                    return Err(AclEnforceError::VerificationFailed);
                };
                if !sid.eq_ignore_ascii_case(owner_sid)
                    && !extra_sids.iter().any(|s| s.eq_ignore_ascii_case(&sid))
                {
                    if extra_sids.len() >= MAX_RESIDUAL_TRUSTEES {
                        return Err(AclEnforceError::VerificationFailed);
                    }
                    extra_sids.push(sid);
                }
            }
        }
        rest = &after_open[close_idx + 1..];
    }
    Ok(extra_sids)
}

#[cfg(windows)]
fn absolutize_and_check_reparse(path: &Path) -> Result<PathBuf, AclEnforceError> {
    let abs_path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| AclEnforceError::Io(e.kind()))?
            .join(path)
    };
    // Return the component-normalized `PathBuf` so forward slashes (`/`) from cross-OS joins
    // become native Windows backslashes before invoking `icacls.exe`, which treats `/` as a flag.
    reject_ancestor_and_leaf_reparse(&abs_path)
}

#[cfg(windows)]
fn read_icacls_save_sddl(
    abs_path: &Path,
    icacls_exe: &Path,
) -> Result<(String, Vec<u8>), AclEnforceError> {
    use std::io::Read as _;

    reject_ancestor_and_leaf_reparse(abs_path)?;
    let target_meta =
        std::fs::symlink_metadata(abs_path).map_err(|e| AclEnforceError::Io(e.kind()))?;
    if is_symlink_or_reparse_point(&target_meta) || !target_meta.file_type().is_file() {
        return Err(AclEnforceError::VerificationFailed);
    }
    let expected_name = abs_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or(AclEnforceError::VerificationFailed)?
        .to_string();

    let tmp_guard = SddlTempDirGuard::create()?;
    let mut saved_ok = false;
    for attempt in 0..4usize {
        let save_status = std::process::Command::new(icacls_exe)
            .arg(abs_path)
            .arg("/save")
            .arg(&tmp_guard.sddl_file)
            .args(["/L", "/Q"])
            .output()
            .map_err(|e| AclEnforceError::Io(e.kind()))?
            .status;
        if save_status.success() {
            saved_ok = true;
            break;
        }
        if attempt < 3 {
            let _ = std::fs::remove_file(&tmp_guard.sddl_file);
            yield_retry_backoff(attempt);
        }
    }
    if !saved_ok {
        return Err(AclEnforceError::VerificationFailed);
    }

    let mut sddl_meta = None;
    for attempt in 0..5usize {
        match std::fs::symlink_metadata(&tmp_guard.sddl_file) {
            Ok(meta) => {
                sddl_meta = Some(meta);
                break;
            }
            Err(e)
                if (matches!(
                    e.kind(),
                    std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied
                ) || matches!(
                    e.raw_os_error(),
                    Some(WIN_ERROR_SHARING_VIOLATION | WIN_ERROR_LOCK_VIOLATION)
                )) && attempt < 4 =>
            {
                yield_retry_backoff(attempt);
            }
            Err(_) => return Err(AclEnforceError::VerificationFailed),
        }
    }
    let sddl_meta = sddl_meta.ok_or(AclEnforceError::VerificationFailed)?;
    if is_symlink_or_reparse_point(&sddl_meta) || !sddl_meta.file_type().is_file() {
        return Err(AclEnforceError::VerificationFailed);
    }
    let mut opened = None;
    for attempt in 0..5usize {
        match std::fs::File::open(&tmp_guard.sddl_file) {
            Ok(f) => {
                opened = Some(f);
                break;
            }
            Err(e)
                if (e.kind() == std::io::ErrorKind::PermissionDenied
                    || matches!(
                        e.raw_os_error(),
                        Some(WIN_ERROR_SHARING_VIOLATION | WIN_ERROR_LOCK_VIOLATION)
                    ))
                    && attempt < 4 =>
            {
                yield_retry_backoff(attempt);
            }
            Err(_) => return Err(AclEnforceError::VerificationFailed),
        }
    }
    let file = opened.ok_or(AclEnforceError::VerificationFailed)?;
    let mut raw = Vec::new();
    file.take(MAX_SDDL_SAVE_BYTES + 1)
        .read_to_end(&mut raw)
        .map_err(|_| AclEnforceError::VerificationFailed)?;
    if (raw.len() as u64) > MAX_SDDL_SAVE_BYTES {
        return Err(AclEnforceError::VerificationFailed);
    }

    Ok((expected_name, raw))
}

#[cfg(windows)]
fn verify_owner_only_with_tools(
    abs_path: &Path,
    icacls_exe: &Path,
    owner_sid: &str,
) -> Result<(), AclEnforceError> {
    let (expected_name, raw) = read_icacls_save_sddl(abs_path, icacls_exe)?;
    verify_icacls_save_sddl(&raw, &expected_name, owner_sid)
}

#[cfg(windows)]
fn apply_icacls_owner_only(
    abs_path: &Path,
    icacls_exe: &Path,
    owner_sid: &str,
    remove_sids: &[&str],
) -> Result<(), AclEnforceError> {
    for attempt in 0..4usize {
        let mut cmd = std::process::Command::new(icacls_exe);
        cmd.arg(abs_path).arg("/inheritance:r");
        for sid in remove_sids {
            if !sid.eq_ignore_ascii_case(owner_sid) {
                cmd.arg("/remove").arg(format!("*{sid}"));
            }
        }
        cmd.arg("/grant:r")
            .arg(format!("*{owner_sid}:(F)"))
            .args(["/L", "/Q"]);
        let status = cmd
            .output()
            .map_err(|e| AclEnforceError::Io(e.kind()))?
            .status;
        if status.success() {
            return Ok(());
        }
        if attempt < 3 {
            yield_retry_backoff(attempt);
        }
    }
    Err(AclEnforceError::CommandFailed)
}

impl FileAclEnforcer for WindowsSystem32AclEnforcer {
    #[cfg(windows)]
    fn enforce_owner_only(&self, path: &Path) -> Result<(), AclEnforceError> {
        // Strip inherited ACEs plus well-known explicit trustees that Windows Server / elevated
        // admin accounts (`CREATOR OWNER`, Default DACL `BA`/`SY`) may stamp onto newly created
        // temp files before granting strictly `owner_sid` Full Control.
        const BASE_REMOVE_SIDS: &[&str] = &[
            "S-1-1-0",      // Everyone (WD)
            "S-1-5-11",     // Authenticated Users (AU)
            "S-1-5-32-545", // BUILTIN\Users (BU)
            "S-1-5-32-544", // BUILTIN\Administrators (BA)
            "S-1-5-18",     // NT AUTHORITY\SYSTEM (SY)
            "S-1-3-0",      // CREATOR OWNER (CO)
            "S-1-3-1",      // CREATOR GROUP (CG)
        ];

        let icacls_exe = resolve_system32_tool("icacls.exe")?;
        let owner_sid = cached_windows_owner_sid()?;
        let abs_path = absolutize_and_check_reparse(path)?;

        apply_icacls_owner_only(&abs_path, &icacls_exe, &owner_sid, BASE_REMOVE_SIDS)?;

        let (expected_name, raw) = read_icacls_save_sddl(&abs_path, &icacls_exe)?;
        if verify_icacls_save_sddl(&raw, &expected_name, &owner_sid).is_ok() {
            return Ok(());
        }

        // One bounded cleanup pass for any unexpected explicit host trustee (e.g. AD group,
        // logon SID, capability SID) observed in the DACL, followed by strict fail-closed verify.
        let residual = extract_non_owner_dacl_sids(&raw, &expected_name, &owner_sid)?;
        if residual.is_empty() {
            return Err(AclEnforceError::VerificationFailed);
        }
        let residual_refs: Vec<&str> = residual.iter().map(String::as_str).collect();
        apply_icacls_owner_only(&abs_path, &icacls_exe, &owner_sid, &residual_refs)?;

        verify_owner_only_with_tools(&abs_path, &icacls_exe, &owner_sid)
    }

    #[cfg(not(windows))]
    fn enforce_owner_only(&self, _path: &Path) -> Result<(), AclEnforceError> {
        Err(AclEnforceError::ToolMissing)
    }

    #[cfg(windows)]
    fn verify_owner_only(&self, path: &Path) -> Result<(), AclEnforceError> {
        let icacls_exe = resolve_system32_tool("icacls.exe")?;
        let owner_sid = cached_windows_owner_sid()?;
        let abs_path = absolutize_and_check_reparse(path)?;
        verify_owner_only_with_tools(&abs_path, &icacls_exe, &owner_sid)
    }

    #[cfg(not(windows))]
    fn verify_owner_only(&self, _path: &Path) -> Result<(), AclEnforceError> {
        Err(AclEnforceError::ToolMissing)
    }
}

/// Resolves a trusted Windows `nvidia-smi.exe` executable strictly under verified
/// `%SystemRoot%\System32` or `%ProgramFiles%\NVIDIA Corporation\NVSMI`, never falling back to
/// `PATH` or the current working directory (CWE-426 defense).
#[cfg(windows)]
pub(crate) fn resolve_trusted_nvidia_smi() -> Option<PathBuf> {
    if let Ok(path) = resolve_system32_tool("nvidia-smi.exe") {
        return Some(path);
    }
    let prog_files = std::env::var_os("ProgramFiles")?;
    if !is_valid_windows_bootstrap_dir(&prog_files) {
        return None;
    }
    let candidate = Path::new(&prog_files)
        .join("NVIDIA Corporation")
        .join("NVSMI")
        .join("nvidia-smi.exe");
    validate_executable_path(&candidate).ok()?;
    Some(candidate)
}

/// Resolves the first existing trusted absolute Unix probe executable from fixed OS locations,
/// rejecting relative paths, `PATH` lookups, traversal, and leaf symlinks (CWE-426 defense).
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(crate) fn resolve_trusted_unix_probe(candidates: &[&str]) -> Option<PathBuf> {
    for &raw in candidates {
        let path = Path::new(raw);
        if validate_executable_path(path).is_ok() {
            return Some(path.to_path_buf());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_utf16le(s: &str, with_bom: bool) -> Vec<u8> {
        let mut out = Vec::new();
        if with_bom {
            out.extend_from_slice(&[0xFF, 0xFE]);
        }
        for u in s.encode_utf16() {
            out.extend_from_slice(&u.to_le_bytes());
        }
        out
    }

    #[test]
    fn whoami_csv_sid_parser_handles_cp932_commas_and_rejects_malformed_sids() {
        assert_eq!(
            parse_whoami_csv_sid(b"\"HOST\\alice\",\"S-1-5-21-100-200-300-1001\"\r\n").unwrap(),
            "S-1-5-21-100-200-300-1001"
        );
        assert_eq!(
            parse_whoami_csv_sid(b"\"HOST\\\x8e\x52\x93\x63\",\"S-1-5-21-1-2-3-500\"\r\n").unwrap(),
            "S-1-5-21-1-2-3-500"
        );
        assert_eq!(
            parse_whoami_csv_sid(b"\"CORP\\Doe, Jane\",\"S-1-5-18\"\n").unwrap(),
            "S-1-5-18"
        );

        for malformed in [
            b"" as &[u8],
            b"\"HOST\\alice\",\"S-1-5\"\r\n",
            b"\"HOST\\alice\",\"S-1-5-abc\"\r\n",
            b"\"HOST\\alice\",\"S-2-5-18\"\r\n",
            b"\"HOST\\alice\",\"S-1-5-18\"extra\r\n",
            b"\"HOST\\alice\",\"S-1-5-18\"\n\"HOST\\bob\",\"S-1-5-19\"\n",
            b"HOST\\alice,S-1-5-18\r\n",
            b"\"HOST\\alice\",\"S-1-5--18\"\r\n",
        ] {
            assert_eq!(
                parse_whoami_csv_sid(malformed),
                Err(AclEnforceError::CommandFailed),
                "expected malformed whoami output to be rejected: {malformed:?}"
            );
        }
    }

    #[test]
    fn icacls_save_sddl_verifier_enforces_locale_independent_owner_only_dacl() {
        let owner = "S-1-5-21-100-200-300-1001";

        // Valid UTF-16LE without BOM (observed Windows 11 format) and with BOM.
        let valid_no_bom = to_utf16le(&format!("secret.key\r\nD:P(A;;FA;;;{owner})\r\n"), false);
        assert_eq!(
            verify_icacls_save_sddl(&valid_no_bom, "secret.key", owner),
            Ok(())
        );
        let valid_pai_bom = to_utf16le(&format!("secret.key\r\nD:PAI(A;;FA;;;{owner})\r\n"), true);
        assert_eq!(
            verify_icacls_save_sddl(&valid_pai_bom, "secret.key", owner),
            Ok(())
        );
        // Valid with trailing SACL sections (elevated Windows Server SeSecurityPrivilege outputs).
        for valid_elevated in [
            format!("secret.key\r\nD:P(A;;FA;;;{owner})S:(ML;;NW;;;LW)\r\n"),
            format!("secret.key\r\nD:PAI(A;;FA;;;{owner})S:AI(ML;;NW;;;HI)\r\n"),
            format!("secret.key\r\nD:P(A;;FA;;;{owner})S:AI\r\n"),
            format!("secret.key\r\nD:P(A;;FA;;;{owner})S:NO_ACCESS_CONTROL\r\n"),
            format!("secret.key\r\nD:PARAI(A;;0x001f01ff;;;{owner})S:\r\n"),
            format!(
                "secret.key\r\nO:BAG:S-1-5-21-100-200-300-513D:P(A;;FA;;;{owner})S:(ML;;NW;;;HI)\r\n"
            ),
        ] {
            let encoded = to_utf16le(&valid_elevated, false);
            assert_eq!(
                verify_icacls_save_sddl(&encoded, "secret.key", owner),
                Ok(()),
                "expected elevated SDDL to pass: {valid_elevated}"
            );
        }
        // Built-in Administrator (-500) abbreviated as LA, SYSTEM as SY, services as LS/NS.
        let valid_la = to_utf16le("secret.key\r\nD:P(A;;FA;;;LA)\r\n", false);
        assert_eq!(
            verify_icacls_save_sddl(&valid_la, "secret.key", "S-1-5-21-1-2-3-500"),
            Ok(())
        );
        let valid_sy = to_utf16le("secret.key\r\nD:P(A;;FA;;;SY)\r\n", false);
        assert_eq!(
            verify_icacls_save_sddl(&valid_sy, "secret.key", "S-1-5-18"),
            Ok(())
        );
        let valid_ls = to_utf16le("secret.key\r\nD:P(A;;FA;;;LS)\r\n", false);
        assert_eq!(
            verify_icacls_save_sddl(&valid_ls, "secret.key", "S-1-5-19"),
            Ok(())
        );
        let valid_ns = to_utf16le("secret.key\r\nD:P(A;;FA;;;NS)\r\n", false);
        assert_eq!(
            verify_icacls_save_sddl(&valid_ns, "secret.key", "S-1-5-20"),
            Ok(())
        );

        // Residual non-owner trustee extraction handles elevated BA/SY/domain/capability SIDs
        // while rejecting unknown non-SID strings fail-closed.
        let elevated_residual = to_utf16le(
            &format!(
                "secret.key\r\nD:PAI(A;;FA;;;BA)(A;;FA;;;SY)(A;;FA;;;S-1-15-3-1024-1)(A;;FA;;;{owner})S:AI\r\n"
            ),
            false,
        );
        assert_eq!(
            extract_non_owner_dacl_sids(&elevated_residual, "secret.key", owner).unwrap(),
            vec![
                "S-1-5-32-544".to_string(),
                "S-1-5-18".to_string(),
                "S-1-15-3-1024-1".to_string(),
            ]
        );
        let bad_trustee = to_utf16le(
            &format!("secret.key\r\nD:P(A;;FA;;;BOGUS_TRUSTEE)(A;;FA;;;{owner})\r\n"),
            false,
        );
        assert_eq!(
            extract_non_owner_dacl_sids(&bad_trustee, "secret.key", owner),
            Err(AclEnforceError::VerificationFailed)
        );

        // Negative controls: localized/broad SIDs, unprotected DACL, inherited ACE, extra trustees.
        for bad_sddl in [
            // Broad Everyone (WD) / Authenticated Users (AU) / Builtin Users (BU) / explicit SIDs.
            format!("secret.key\r\nD:P(A;;FA;;;{owner})(A;;FR;;;WD)\r\n"),
            format!("secret.key\r\nD:P(A;;FA;;;{owner})(A;;FR;;;AU)\r\n"),
            format!("secret.key\r\nD:P(A;;FA;;;{owner})(A;;FR;;;BU)\r\n"),
            format!("secret.key\r\nD:P(A;;FA;;;{owner})(A;;FR;;;S-1-1-0)\r\n"),
            format!("secret.key\r\nD:P(A;;FA;;;{owner})(A;;FR;;;S-1-5-11)\r\n"),
            format!("secret.key\r\nD:P(A;;FA;;;{owner})(A;;FR;;;S-1-5-32-545)\r\n"),
            // Non-owner SYSTEM or Administrators ACE when owner is regular user.
            format!("secret.key\r\nD:P(A;;FA;;;SY)(A;;FA;;;BA)(A;;FA;;;{owner})\r\n"),
            // Missing Protected flag `P` (unprotected DACL).
            format!("secret.key\r\nD:AI(A;;FA;;;{owner})\r\n"),
            format!("secret.key\r\nD:(A;;FA;;;{owner})\r\n"),
            // Inherited ACE (`ID`) present even under `D:P`.
            format!("secret.key\r\nD:P(A;ID;FA;;;{owner})\r\n"),
            // Deny ACE or non-owner user SID.
            format!("secret.key\r\nD:P(D;;FA;;;{owner})\r\n"),
            "secret.key\r\nD:P(A;;FA;;;S-1-5-21-100-200-300-1002)\r\n".to_string(),
            // Duplicate DACL section after SACL or wrong filename or empty DACL.
            format!("secret.key\r\nD:P(A;;FA;;;{owner})S:AI()D:P(A;;FA;;;WD)\r\n"),
            format!("other.key\r\nD:P(A;;FA;;;{owner})\r\n"),
            "secret.key\r\nD:P\r\n".to_string(),
        ] {
            let encoded = to_utf16le(&bad_sddl, false);
            assert_eq!(
                verify_icacls_save_sddl(&encoded, "secret.key", owner),
                Err(AclEnforceError::VerificationFailed),
                "expected SDDL to be rejected fail-closed: {bad_sddl}"
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_acl_enforcer_hardens_regular_file_and_resolves_system32() {
        let whoami = resolve_system32_tool("whoami.exe").expect("resolve whoami");
        assert!(resolve_system32_tool("icacls.exe").is_ok());
        assert_eq!(
            resolve_system32_tool("nonexistent_lmnk_tool.exe"),
            Err(AclEnforceError::ToolMissing)
        );
        let sid_uncached = current_windows_owner_sid(&whoami).expect("uncached whoami sid");
        let sid_cached = cached_windows_owner_sid().expect("cached whoami sid");
        assert_eq!(sid_uncached, sid_cached);

        let dir = std::env::temp_dir().join(format!("liminika_acl_proc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let f = dir.join("secret.bin");
        std::fs::write(&f, b"seed").expect("write");

        let enforcer = WindowsSystem32AclEnforcer::new();
        enforcer.enforce_owner_only(&f).expect("enforce acl");
        enforcer.verify_owner_only(&f).expect("verify acl");

        // Positive regression for elevated Windows Server (`runneradmin`): explicitly stamp
        // `BUILTIN\Administrators` (`*S-1-5-32-544:(F)`) onto the file, verify `verify_owner_only`
        // rejects it fail-closed, then verify `enforce_owner_only` strips it and passes verification.
        let icacls = resolve_system32_tool("icacls.exe").expect("resolve icacls");
        let stamp_status = std::process::Command::new(&icacls)
            .arg(&f)
            .args(["/grant", "*S-1-5-32-544:(F)", "/L", "/Q"])
            .output()
            .expect("stamp explicit BA ACE")
            .status;
        assert!(stamp_status.success(), "icacls stamp BA must succeed");
        assert_eq!(
            enforcer.verify_owner_only(&f),
            Err(AclEnforceError::VerificationFailed)
        );
        enforcer
            .enforce_owner_only(&f)
            .expect("enforce acl must strip explicit BA ACE");
        enforcer
            .verify_owner_only(&f)
            .expect("verify acl after stripping BA ACE");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn sddl_temp_dir_guard_generates_unpredictable_unique_dirs_and_cleans_up() {
        let mut names = std::collections::BTreeSet::new();
        let mut paths = Vec::new();
        for _ in 0..8 {
            let guard = SddlTempDirGuard::create().expect("create unique sddl temp dir");
            assert!(guard.dir.is_dir());
            let name = guard
                .dir
                .file_name()
                .and_then(|n| n.to_str())
                .expect("utf-8 dir name")
                .to_string();
            let suffix = name.rsplit('_').next().expect("entropy hex suffix");
            assert_eq!(suffix.len(), 32, "expected 128-bit hex suffix: {name}");
            assert!(suffix.bytes().all(|b| b.is_ascii_hexdigit()));
            assert!(names.insert(name));
            paths.push(guard.dir.clone());
        }
        for p in paths {
            assert!(!p.exists(), "temp dir must be cleaned up on drop: {p:?}");
        }
    }

    #[test]
    fn validate_executable_path_rejects_relative_dir_traversal_and_unix_leaf_symlink() {
        assert_eq!(
            validate_executable_path(Path::new("")),
            Err(ProcessError::InvalidPermit)
        );
        assert_eq!(
            validate_executable_path(Path::new("relative_bin")),
            Err(ProcessError::InvalidPermit)
        );

        let dir = std::env::temp_dir().join(format!("lmnk_acl_exec_val_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        assert_eq!(
            validate_executable_path(&dir),
            Err(ProcessError::InvalidPermit)
        );
        let with_parent = dir.join("sub").join("..").join("bin");
        assert_eq!(
            validate_executable_path(&with_parent),
            Err(ProcessError::InvalidPermit)
        );

        #[cfg(unix)]
        {
            let target = dir.join("real_file");
            std::fs::write(&target, b"#!/bin/sh\n").expect("write target");
            let sym = dir.join("leaf_link");
            std::os::unix::fs::symlink(&target, &sym).expect("create symlink");
            assert_eq!(
                validate_executable_path(&sym),
                Err(ProcessError::InvalidPermit)
            );
        }

        #[cfg(windows)]
        {
            // Positive control: uppercase `.EXE` regular file under a local disk root passes.
            let ok_upper = dir.join("SAFE_TOOL.EXE");
            std::fs::write(&ok_upper, b"MZ").expect("write upper exe");
            assert_eq!(validate_executable_path(&ok_upper), Ok(()));

            // Negative controls: shell scripts (.bat/.cmd), UNC, DeviceNS, ADS, trailing dot/space,
            // and control chars all fail closed before touching the OS launcher.
            let bat = dir.join("script.bat");
            let cmd = dir.join("script.cmd");
            std::fs::write(&bat, b"@echo off\r\n").expect("write bat");
            std::fs::write(&cmd, b"@echo off\r\n").expect("write cmd");
            for bad in [
                bat.as_path(),
                cmd.as_path(),
                Path::new(r"\\attacker\share\evil.exe"),
                Path::new(r"\\?\UNC\attacker\share\evil.exe"),
                Path::new(r"\\.\C:\Windows\System32\whoami.exe"),
                Path::new(r"C:\Windows\System32\whoami.exe:ads"),
                Path::new(r"C:\Windows\System32\whoami.exe."),
                Path::new(r"C:\Windows\System32\whoami.exe "),
                Path::new("C:\\Windows\\System32\\who\x07ami.exe"),
            ] {
                assert_eq!(
                    validate_executable_path(bad),
                    Err(ProcessError::InvalidPermit),
                    "expected InvalidPermit for {bad:?}"
                );
            }

            // Reparse ancestor walker also rejects UNC / DeviceNS / ADS fail-closed.
            assert!(matches!(
                reject_ancestor_and_leaf_reparse(Path::new(r"\\attacker\share\secret.bin")),
                Err(AclEnforceError::PathGuard(
                    PathGuardError::DisallowedPathSyntax(
                        PathSyntaxReason::DisallowedNamespacePrefix
                    )
                ))
            ));
            assert!(matches!(
                reject_ancestor_and_leaf_reparse(Path::new(r"\\.\C:\secret.bin")),
                Err(AclEnforceError::PathGuard(
                    PathGuardError::DisallowedPathSyntax(
                        PathSyntaxReason::DisallowedNamespacePrefix
                    )
                ))
            ));

            // Bootstrap env dir validator accepts local disk SystemRoot and rejects UNC / traversal.
            assert!(is_valid_windows_bootstrap_dir(std::ffi::OsStr::new(
                r"C:\Windows"
            )));
            for bad_env in [
                r"\\attacker\Windows",
                r"\\.\C:\Windows",
                r"Windows",
                r"C:\Windows\..\Temp",
                r"C:\Windows:stream",
                "C:\\Win\x00dows",
            ] {
                assert!(
                    !is_valid_windows_bootstrap_dir(std::ffi::OsStr::new(bad_env)),
                    "expected bootstrap dir rejection for {bad_env:?}"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ex03_executable_os_ancestor_symlink_ablation_proves_narrow_exemption() {
        // Runtime/data dirs and user-controlled symlink ancestors are NEVER exempted on any OS.
        for never_allowed in [
            Path::new("/var/run"),
            Path::new("/var/lock"),
            Path::new("/etc"),
            Path::new("/home/user/bin"),
            Path::new("/tmp/attacker_bin"),
        ] {
            assert!(
                !is_known_os_system_ancestor_symlink(never_allowed),
                "unexpected executable ancestor exemption for {never_allowed:?}"
            );
        }

        #[cfg(target_os = "linux")]
        {
            assert!(is_known_os_system_ancestor_symlink(Path::new("/bin")));
            assert!(is_known_os_system_ancestor_symlink(Path::new("/sbin")));
            assert!(is_known_os_system_ancestor_symlink(Path::new("/lib")));
            assert!(is_known_os_system_ancestor_symlink(Path::new("/lib64")));
            // Counterfactual ablation: usr-merged `/bin` is a real OS symlink on modern Linux;
            // non-leaf ancestor `/bin` is admitted only while leaf executable symlinks fail closed.
            if let Ok(bin_meta) = std::fs::symlink_metadata("/bin")
                && is_symlink_or_reparse_point(&bin_meta)
                && let Ok(leaf_meta) = std::fs::symlink_metadata("/bin/sh")
                && !is_symlink_or_reparse_point(&leaf_meta)
            {
                assert!(validate_executable_path(Path::new("/bin/sh")).is_ok());
            }
        }
        #[cfg(target_os = "macos")]
        {
            assert!(is_known_os_system_ancestor_symlink(Path::new("/var")));
            assert!(is_known_os_system_ancestor_symlink(Path::new("/tmp")));
        }
        #[cfg(not(windows))]
        {
            // Non-Windows WindowsSystem32AclEnforcer stub must fail closed rather than no-op Ok.
            let stub = WindowsSystem32AclEnforcer::new();
            assert_eq!(
                stub.enforce_owner_only(Path::new("/tmp/dummy")),
                Err(AclEnforceError::ToolMissing)
            );
            assert_eq!(
                stub.verify_owner_only(Path::new("/tmp/dummy")),
                Err(AclEnforceError::ToolMissing)
            );
        }

        // Cross-OS real-path coverage for AclEnforceError::{InvalidSystemRoot, Io}.
        for bad_root in [
            None,
            Some(""),
            Some("Windows"),
            Some(r"\\server\share\Windows"),
            Some(r"C:\Windows\..\Evil"),
        ] {
            assert_eq!(
                validate_windows_system_root_str(bad_root),
                Err(AclEnforceError::InvalidSystemRoot)
            );
        }
        assert_eq!(
            validate_windows_system_root_str(Some(r"C:\Windows")),
            Ok(r"C:\Windows")
        );
        #[cfg(windows)]
        {
            let missing = std::env::temp_dir().join(format!(
                "lmnk_acl_missing_target_{}.bin",
                std::process::id()
            ));
            let _ = std::fs::remove_file(&missing);
            assert_eq!(
                WindowsSystem32AclEnforcer::new().verify_owner_only(&missing),
                Err(AclEnforceError::Io(std::io::ErrorKind::NotFound))
            );

            // Forward-slash Windows paths (`C:/.../sub/file.key`) must normalize cleanly before
            // invoking `icacls.exe`, which otherwise treats `/` as a CLI switch.
            let dir =
                std::env::temp_dir().join(format!("lmnk_acl_slash_norm_{}", std::process::id()));
            let sub = dir.join("sub dir");
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&sub).expect("create slash test dir");
            let file_path = sub.join("secret.key");
            std::fs::write(&file_path, b"payload").expect("write slash test file");
            let forward_slash = PathBuf::from(file_path.to_string_lossy().replace('\\', "/"));
            let enforcer = WindowsSystem32AclEnforcer::new();
            enforcer
                .enforce_owner_only(&forward_slash)
                .expect("enforce_owner_only must accept forward-slash Windows paths");
            enforcer
                .verify_owner_only(&forward_slash)
                .expect("verify_owner_only must accept forward-slash Windows paths");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
