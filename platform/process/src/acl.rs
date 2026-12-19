// name: platform/process/src/acl.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Windows System32 owner-only ACL realization of [`liminika_runtime::FileAclEnforcer`].
//!
//! Resolves `whoami.exe` and `icacls.exe` exclusively beneath a verified non-reparse
//! `%SystemRoot%\System32` directory, removes broad inherited ACEs (`Everyone`,
//! `Authenticated Users`, `BUILTIN\Users`), grants owner full control (`*<SID>:(F)`), and runs
//! post-ACL verification fail-closed.

use std::path::{Component, Path, PathBuf};
#[cfg(windows)]
use std::sync::OnceLock;
#[cfg(windows)]
use std::sync::atomic::{AtomicU64, Ordering};

use liminika_runtime::{AclEnforceError, FileAclEnforcer, ProcessError};
#[cfg(windows)]
use liminika_runtime::{PathGuardError, PathSyntaxReason};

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
    matches!(path.to_str(), Some("/var" | "/tmp" | "/etc"))
}

#[cfg(target_os = "linux")]
fn is_known_os_system_ancestor_symlink(path: &Path) -> bool {
    matches!(
        path.to_str(),
        Some("/bin" | "/sbin" | "/lib" | "/lib64" | "/var/run" | "/var/lock")
    )
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
const fn is_known_os_system_ancestor_symlink(_path: &Path) -> bool {
    false
}

/// Validates an executable path for [`crate::VerifiedProcessLauncher`], confining all `std::fs`
/// and `std::os` metadata inspection to `platform/process/src/acl.rs` (`EA-01`).
pub(crate) fn validate_executable_path(executable: &Path) -> Result<(), ProcessError> {
    if executable.as_os_str().is_empty() || !executable.is_absolute() {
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
    let mut cur = PathBuf::new();
    for (idx, comp) in components.into_iter().enumerate() {
        match comp {
            Component::Prefix(_) | Component::RootDir => cur.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => return Err(ProcessError::InvalidPermit),
            Component::Normal(seg) => {
                cur.push(seg);
                let meta = std::fs::symlink_metadata(&cur)
                    .map_err(|e| ProcessError::SpawnFailed(e.kind()))?;
                let is_leaf = idx == last_normal_idx;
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
    Ok(())
}

/// Returns the minimal OS bootstrap environment variables needed on Windows after `.env_clear()`,
/// keeping `std::env` strictly confined to `platform/process/src/acl.rs` (`EA-01`).
#[cfg(windows)]
pub(crate) fn windows_minimal_bootstrap_env() -> Vec<(&'static str, std::ffi::OsString)> {
    let mut vars = Vec::new();
    for key in ["SystemRoot", "WINDIR"] {
        if let Some(val) = std::env::var_os(key)
            && let Some(s) = val.to_str()
            && !s.chars().any(char::is_control)
        {
            vars.push((key, val));
        }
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
fn reject_ancestor_and_leaf_reparse(path: &Path) -> Result<(), AclEnforceError> {
    let mut cur = PathBuf::new();
    let mut depth = 0usize;
    for comp in path.components() {
        match comp {
            Component::Prefix(_) | Component::RootDir => cur.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(AclEnforceError::PathGuard(
                    PathGuardError::DisallowedPathSyntax(PathSyntaxReason::ParentTraversalInRoot),
                ));
            }
            Component::Normal(seg) => {
                cur.push(seg);
                depth = depth.saturating_add(1);
                reject_reparse_at(&cur, depth)?;
            }
        }
    }
    Ok(())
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
        for _ in 0..16 {
            let seq = SDDL_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = tmp_root.join(format!("lmnk_sddl_{pid}_{seq}"));
            match std::fs::create_dir(&dir) {
                Ok(()) => {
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
        let _ = std::fs::remove_file(&self.sddl_file);
        let _ = std::fs::remove_dir(&self.dir);
    }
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
    let sys_root_str = sys_root
        .to_str()
        .ok_or(AclEnforceError::InvalidSystemRoot)?;
    let bytes = sys_root_str.as_bytes();
    if bytes.len() < 3
        || !bytes[0].is_ascii_alphabetic()
        || bytes[1] != b':'
        || !matches!(bytes[2], b'\\' | b'/')
        || sys_root_str.starts_with(r"\\")
        || sys_root_str.starts_with("//")
        || sys_root_str.chars().any(char::is_control)
    {
        return Err(AclEnforceError::InvalidSystemRoot);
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

    let mut end = raw.len();
    while end > 0 && matches!(raw[end - 1], b' ' | b'\t' | b'\r' | b'\n') {
        end -= 1;
    }
    let trimmed = &raw[..end];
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
    if owner_sid.ends_with("-500") && trustee.eq_ignore_ascii_case("LA") {
        return true;
    }
    false
}

fn extract_dacl_section(sddl: &str) -> Result<&str, AclEnforceError> {
    let bytes = sddl.as_bytes();
    let mut depth = 0usize;
    let mut dacl_start: Option<usize> = None;
    let mut dacl_end = sddl.len();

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
                } else if tag == b'S' && dacl_start.is_some() {
                    dacl_end = i - 1;
                    break;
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
        || rights.eq_ignore_ascii_case("0x1f01ff");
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

#[cfg(windows)]
fn absolutize_and_check_reparse(path: &Path) -> Result<PathBuf, AclEnforceError> {
    let abs_path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| AclEnforceError::Io(e.kind()))?
            .join(path)
    };
    reject_ancestor_and_leaf_reparse(&abs_path)?;
    Ok(abs_path)
}

#[cfg(windows)]
fn verify_owner_only_with_tools(
    abs_path: &Path,
    icacls_exe: &Path,
    owner_sid: &str,
) -> Result<(), AclEnforceError> {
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
        .ok_or(AclEnforceError::VerificationFailed)?;

    let tmp_guard = SddlTempDirGuard::create()?;
    let save_status = std::process::Command::new(icacls_exe)
        .arg(abs_path)
        .arg("/save")
        .arg(&tmp_guard.sddl_file)
        .args(["/L", "/Q"])
        .output()
        .map_err(|e| AclEnforceError::Io(e.kind()))?
        .status;
    if !save_status.success() {
        return Err(AclEnforceError::VerificationFailed);
    }

    let sddl_meta = std::fs::symlink_metadata(&tmp_guard.sddl_file)
        .map_err(|_| AclEnforceError::VerificationFailed)?;
    if is_symlink_or_reparse_point(&sddl_meta) || !sddl_meta.file_type().is_file() {
        return Err(AclEnforceError::VerificationFailed);
    }
    let file = std::fs::File::open(&tmp_guard.sddl_file)
        .map_err(|_| AclEnforceError::VerificationFailed)?;
    let mut raw = Vec::new();
    file.take(MAX_SDDL_SAVE_BYTES + 1)
        .read_to_end(&mut raw)
        .map_err(|_| AclEnforceError::VerificationFailed)?;
    if (raw.len() as u64) > MAX_SDDL_SAVE_BYTES {
        return Err(AclEnforceError::VerificationFailed);
    }

    verify_icacls_save_sddl(&raw, expected_name, owner_sid)
}

impl FileAclEnforcer for WindowsSystem32AclEnforcer {
    #[cfg(windows)]
    fn enforce_owner_only(&self, path: &Path) -> Result<(), AclEnforceError> {
        let icacls_exe = resolve_system32_tool("icacls.exe")?;
        let owner_sid = cached_windows_owner_sid()?;
        let abs_path = absolutize_and_check_reparse(path)?;

        let grant_arg = format!("*{owner_sid}:(F)");
        let acl_status = std::process::Command::new(&icacls_exe)
            .arg(&abs_path)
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
            .map_err(|e| AclEnforceError::Io(e.kind()))?
            .status;
        if !acl_status.success() {
            return Err(AclEnforceError::CommandFailed);
        }

        verify_owner_only_with_tools(&abs_path, &icacls_exe, &owner_sid)
    }

    #[cfg(not(windows))]
    fn enforce_owner_only(&self, _path: &Path) -> Result<(), AclEnforceError> {
        Ok(())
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
        Ok(())
    }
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
        // Valid with trailing SACL section.
        let valid_with_sacl = to_utf16le(
            &format!("secret.key\r\nD:P(A;;FA;;;{owner})S:(ML;;NW;;;LW)\r\n"),
            false,
        );
        assert_eq!(
            verify_icacls_save_sddl(&valid_with_sacl, "secret.key", owner),
            Ok(())
        );
        // Built-in Administrator (-500) abbreviated as LA and SYSTEM as SY.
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
            // Wrong filename or empty DACL.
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
        let _ = std::fs::remove_dir_all(&dir);
    }
}
