// name: platform/process/src/acl.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Windows System32 owner-only ACL realization of [`liminika_runtime::FileAclEnforcer`].
//!
//! Resolves `whoami.exe` and `icacls.exe` exclusively beneath a verified non-reparse
//! `%SystemRoot%\System32` directory, removes broad inherited ACEs (`Everyone`,
//! `Authenticated Users`, `BUILTIN\Users`), grants owner full control (`*<SID>:(F)`), and runs
//! post-ACL verification fail-closed.

use std::path::Path;
#[cfg(windows)]
use std::path::{Component, PathBuf};

#[cfg(windows)]
use liminika_runtime::PathGuardError;
use liminika_runtime::{AclEnforceError, FileAclEnforcer};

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

impl FileAclEnforcer for WindowsSystem32AclEnforcer {
    #[cfg(windows)]
    fn enforce_owner_only(&self, path: &Path) -> Result<(), AclEnforceError> {
        let whoami_exe = resolve_system32_tool("whoami.exe")?;
        let icacls_exe = resolve_system32_tool("icacls.exe")?;
        let owner_sid = current_windows_owner_sid(&whoami_exe)?;

        reject_reparse_at(path, 0)?;
        let abs_path = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .map_err(|e| AclEnforceError::Io(e.kind()))?
                .join(path)
        };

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

        reject_reparse_at(path, 0)?;
        let verify_out = std::process::Command::new(&icacls_exe)
            .arg(&abs_path)
            .arg("/L")
            .output()
            .map_err(|e| AclEnforceError::Io(e.kind()))?;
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
            return Err(AclEnforceError::VerificationFailed);
        }
        Ok(())
    }

    #[cfg(not(windows))]
    fn enforce_owner_only(&self, _path: &Path) -> Result<(), AclEnforceError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[cfg(windows)]
    #[test]
    fn windows_acl_enforcer_hardens_regular_file_and_resolves_system32() {
        assert!(resolve_system32_tool("whoami.exe").is_ok());
        assert!(resolve_system32_tool("icacls.exe").is_ok());
        assert_eq!(
            resolve_system32_tool("nonexistent_lmnk_tool.exe"),
            Err(AclEnforceError::ToolMissing)
        );

        let dir = std::env::temp_dir().join(format!("liminika_acl_proc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let f = dir.join("secret.bin");
        std::fs::write(&f, b"seed").expect("write");

        let enforcer = WindowsSystem32AclEnforcer::new();
        enforcer.enforce_owner_only(&f).expect("enforce acl");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
