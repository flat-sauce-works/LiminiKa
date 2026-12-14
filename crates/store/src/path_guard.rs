// name: crates/store/src/path_guard.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Local filesystem path sanitizer and confined-directory symlink guard (Track B).
//!
//! Pure-string Track A validation ([`validate_archive_relative_path`], [`PathGuardError`],
//! [`is_windows_reserved_device_name`], [`validate_path_segment`]) is defined in
//! `liminika-host::path_policy` (zero `std::fs`, WASM-compatible) and re-exported here alongside
//! local filesystem Track B checks:
//! - [`validate_local_output_path`]: Local filesystem paths with Win32 device namespace
//!   (`\\.\...`), ADS (`:`), and reserved device name protection.
//! - [`validate_confined_relative_path`]: Confined join beneath a root directory rejecting
//!   traversal and symbolic link prefixes.
//! - [`validate_windows_style_output_path`]: OS-independent validator for Windows-style local
//!   output path strings.

use std::fs;
use std::path::{Component, Path, PathBuf, Prefix};

pub use liminika_host::path_policy::{
    MAX_ARCHIVE_PATH_BYTES, PathGuardError, is_windows_reserved_device_name,
    validate_archive_relative_path, validate_path_segment,
};

/// **Track B**: Validates a local filesystem output file path via `Path::components()`.
///
/// # Errors
/// Returns [`PathGuardError`] when any path component fails safety validation.
pub fn validate_local_output_path(path: &Path) -> Result<(), PathGuardError> {
    if path.as_os_str().is_empty() {
        return Err(PathGuardError::EmptyPath);
    }
    let raw_str = path.to_str().ok_or(PathGuardError::InvalidUtf8)?;
    if raw_str.ends_with('/') || raw_str.ends_with('\\') {
        return Err(PathGuardError::MissingFileName);
    }
    if raw_str.starts_with(r"\/") || raw_str.starts_with(r"/\") {
        return Err(PathGuardError::DisallowedPathSyntax(
            "mixed leading separator prefix is rejected".to_string(),
        ));
    }

    let mut saw_normal = false;
    let mut last_was_normal = false;
    let mut saw_disk_prefix = false;
    let mut saw_root_after_disk = false;

    for comp in path.components() {
        match comp {
            Component::Prefix(prefix_comp) => {
                match prefix_comp.kind() {
                    Prefix::Disk(_) | Prefix::VerbatimDisk(_) => {
                        saw_disk_prefix = true;
                    }
                    Prefix::DeviceNS(_)
                    | Prefix::Verbatim(_)
                    | Prefix::VerbatimUNC(_, _)
                    | Prefix::UNC(_, _) => {
                        return Err(PathGuardError::DisallowedPathSyntax(
                            "Win32 device, UNC, or non-disk verbatim namespace prefix is rejected"
                                .to_string(),
                        ));
                    }
                }
                last_was_normal = false;
            }
            Component::RootDir => {
                if saw_disk_prefix {
                    saw_root_after_disk = true;
                }
                last_was_normal = false;
            }
            Component::CurDir | Component::ParentDir => {
                last_was_normal = false;
            }
            Component::Normal(os_seg) => {
                let seg = os_seg.to_str().ok_or(PathGuardError::InvalidUtf8)?;
                validate_path_segment(seg)?;
                saw_normal = true;
                last_was_normal = true;
            }
        }
    }

    if saw_disk_prefix && !saw_root_after_disk {
        return Err(PathGuardError::DisallowedPathSyntax(
            "drive-relative path without root separator is rejected".to_string(),
        ));
    }
    if !saw_normal || !last_was_normal {
        return Err(PathGuardError::MissingFileName);
    }
    Ok(())
}

/// Returns `true` when `meta` describes a symbolic link or an NTFS reparse point such as a
/// directory junction (`FILE_ATTRIBUTE_REPARSE_POINT = 0x0400`).
#[cfg(windows)]
pub(crate) fn is_symlink_or_reparse_point(meta: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt as _;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
    meta.file_type().is_symlink() || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
}

/// Returns `true` when `meta` describes a symbolic link.
#[cfg(not(windows))]
pub(crate) fn is_symlink_or_reparse_point(meta: &fs::Metadata) -> bool {
    meta.file_type().is_symlink()
}

/// Walks upward from `dir` to its deepest existing ancestor and fails closed if that ancestor is
/// a symbolic link or Windows NTFS reparse point.
///
/// Inspecting only the deepest existing directory avoids false positives on standard OS root
/// symlinks (such as macOS `/var -> /private/var`) while still rejecting symlink/junction parents
/// before any directory creation occurs.
///
/// # Errors
/// Returns [`PathGuardError`] if the deepest existing ancestor is a symlink/reparse point or
/// cannot be inspected.
pub fn reject_deepest_existing_ancestor_reparse(dir: &Path) -> Result<(), PathGuardError> {
    let mut cur = dir;
    loop {
        if cur.as_os_str().is_empty() || cur == Path::new(".") {
            return Ok(());
        }
        match fs::symlink_metadata(cur) {
            Ok(meta) => {
                if is_symlink_or_reparse_point(&meta) {
                    let label = cur
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("<ancestor>");
                    return Err(PathGuardError::SymlinkComponent(label.to_string()));
                }
                return Ok(());
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let Some(parent) = cur.parent() else {
                    return Ok(());
                };
                if parent == cur {
                    return Ok(());
                }
                cur = parent;
            }
            Err(e) => {
                let label = cur
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("<ancestor>");
                return Err(PathGuardError::DisallowedPathSyntax(format!(
                    "failed to inspect ancestor `{label}`: {e}"
                )));
            }
        }
    }
}

/// Checks `path` via `symlink_metadata` and fails closed if `path` is a symlink or Windows NTFS
/// reparse point, or cannot be inspected for any reason other than `ErrorKind::NotFound`.
///
/// # Errors
/// Returns [`PathGuardError::SymlinkComponent`] if `path` is a symbolic link or NTFS reparse
/// point, or [`PathGuardError::DisallowedPathSyntax`] on any other metadata inspection error.
pub fn reject_symlink_or_reparse_at(path: &Path, label: &str) -> Result<(), PathGuardError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if is_symlink_or_reparse_point(&meta) {
                return Err(PathGuardError::SymlinkComponent(label.to_string()));
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(PathGuardError::DisallowedPathSyntax(format!(
            "failed to inspect path component `{label}`: {e}"
        ))),
    }
}

/// Validates and joins a strict relative path `relative` under `root`, rejecting traversal,
/// reserved names, and any existing symlink or Windows NTFS reparse-point prefix on `root` itself
/// or along the resolved path beneath `root`.
///
/// # Errors
/// Returns [`PathGuardError`] if `relative` fails Track A validation, `root` is empty or a
/// symlink/reparse point, the combined path fails Track B validation, or any existing component
/// beneath `root` is a symbolic link or reparse point.
pub fn validate_confined_relative_path(
    root: &Path,
    relative: &str,
) -> Result<PathBuf, PathGuardError> {
    validate_archive_relative_path(relative)?;
    if root.as_os_str().is_empty() {
        return Err(PathGuardError::EmptyPath);
    }
    if root.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(PathGuardError::DisallowedPathSyntax(
            "confined root path must not contain parent traversal (`..`) components".to_string(),
        ));
    }
    // Syntactically validate the joined path BEFORE any `fs::symlink_metadata` syscall so UNC
    // roots (`\\attacker\share`), device prefixes, or drive-relative roots never trigger network
    // probes or filesystem metadata queries before rejection.
    let mut precheck = root.to_path_buf();
    for segment in relative.split('/') {
        precheck.push(segment);
    }
    validate_local_output_path(&precheck)?;

    let normalized_root: PathBuf = root.components().collect();
    let root_label = normalized_root
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("<root>");
    reject_symlink_or_reparse_at(&normalized_root, root_label)?;
    let mut cur = normalized_root;
    for segment in relative.split('/') {
        cur.push(segment);
        reject_symlink_or_reparse_at(&cur, segment)?;
    }
    Ok(cur)
}

/// OS-independent validator for Windows-style local output path strings.
///
/// # Errors
/// Returns [`PathGuardError`] on device prefixes, invalid segments, or missing file name.
pub fn validate_windows_style_output_path(raw: &str) -> Result<(), PathGuardError> {
    if raw.is_empty() {
        return Err(PathGuardError::EmptyPath);
    }
    if raw.starts_with(r"\\.\") || raw.starts_with(r"//./") {
        return Err(PathGuardError::DisallowedPathSyntax(
            "Win32 device namespace prefix (\\\\.\\) is rejected".to_string(),
        ));
    }

    let bytes = raw.as_bytes();
    let starts_two_seps =
        bytes.len() >= 2 && matches!(bytes[0], b'/' | b'\\') && matches!(bytes[1], b'/' | b'\\');
    let remainder = if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        if bytes.len() < 3 || !matches!(bytes[2], b'/' | b'\\') {
            return Err(PathGuardError::DisallowedPathSyntax(
                "drive-relative path without root separator is rejected".to_string(),
            ));
        }
        &raw[2..]
    } else if let Some(stripped) = raw.strip_prefix(r"\\?\") {
        let sb = stripped.as_bytes();
        if sb.len() >= 3
            && sb[0].is_ascii_alphabetic()
            && sb[1] == b':'
            && matches!(sb[2], b'/' | b'\\')
        {
            &stripped[2..]
        } else {
            return Err(PathGuardError::DisallowedPathSyntax(
                "Win32 non-disk or drive-relative verbatim prefix (\\\\?\\) is rejected"
                    .to_string(),
            ));
        }
    } else if starts_two_seps {
        return Err(PathGuardError::DisallowedPathSyntax(
            "UNC or mixed-separator network path prefix is rejected".to_string(),
        ));
    } else {
        raw
    };

    if remainder.is_empty() || remainder.ends_with('/') || remainder.ends_with('\\') {
        return Err(PathGuardError::MissingFileName);
    }

    let mut saw_normal = false;
    let mut last_was_normal = false;
    for raw_seg in remainder.split(['/', '\\']) {
        if raw_seg.is_empty() {
            continue;
        }
        if raw_seg == "." || raw_seg == ".." {
            last_was_normal = false;
            continue;
        }
        validate_path_segment(raw_seg)?;
        saw_normal = true;
        last_was_normal = true;
    }

    if !saw_normal || !last_was_normal {
        return Err(PathGuardError::MissingFileName);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_and_confined_paths_accept_canonical_entries_and_reject_hazards() {
        for good_win in [
            r"C:\Users\dev\LiminiKa\out\space.lmnkl",
            r"D:\packs\workshop\bundle.lmnkp",
            r"C:/Users/dev/out/key.pub",
        ] {
            assert_eq!(validate_windows_style_output_path(good_win), Ok(()));
            #[cfg(windows)]
            assert_eq!(validate_local_output_path(Path::new(good_win)), Ok(()));
        }

        for bad_win in [
            r"C:\Users\dev\CON.lmnkl",
            r"C:\Users\AUX\out.lmnkc",
            r"D:\out\lpt¹.lmnkp",
            r"C:\out\file.lmnkl:hidden_stream",
            r"C:\out\trailing.",
            r"C:\out\trailing ",
            r"\\.\CON",
            r"\\?\GLOBALROOT\Device\HarddiskVolume1\escape.lmnkl",
            r"\\?\UNC\server\share\escape.lmnkl",
            r"\\server\share\escape.lmnkl",
            r"//server/share/escape.lmnkl",
            r"\/server\share\escape.lmnkl",
            r"/\server/share/escape.lmnkl",
            r"\\?\C:rel.lmnkl",
            r"C:rel.lmnkl",
            r"C:",
            r"C:\",
            r"C:\out\",
        ] {
            assert!(validate_windows_style_output_path(bad_win).is_err());
            #[cfg(windows)]
            assert!(validate_local_output_path(Path::new(bad_win)).is_err());
        }

        // UNC / mixed-separator / drive-relative roots must be syntactically rejected BEFORE any
        // filesystem metadata probe (`DisallowedPathSyntax`, never an I/O probe error).
        for bad_root in [
            r"\\192.0.2.1\share",
            r"\/192.0.2.1\share",
            r"/\192.0.2.1/share",
            r"\\?\C:rel",
            r"C:",
        ] {
            let err = validate_confined_relative_path(Path::new(bad_root), "spaces/root.lmnkl")
                .expect_err("hazard root must be rejected before metadata probe");
            #[cfg(windows)]
            assert!(
                matches!(err, PathGuardError::DisallowedPathSyntax(_)),
                "unexpected error for {bad_root}: {err:?}"
            );
            #[cfg(not(windows))]
            let _ = err;
        }

        let root = std::env::temp_dir();
        assert!(validate_confined_relative_path(&root, "spaces/root.lmnkl").is_ok());
        assert!(validate_confined_relative_path(&root, "../escape.lmnkl").is_err());
        assert!(validate_confined_relative_path(Path::new(""), "spaces/root.lmnkl").is_err());
        let parent_traversal_root = root.join("sub").join("..");
        assert!(matches!(
            validate_confined_relative_path(&parent_traversal_root, "spaces/root.lmnkl"),
            Err(PathGuardError::DisallowedPathSyntax(_))
        ));
    }

    #[test]
    fn confined_path_rejects_symlink_or_junction_root_itself() {
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let base = std::env::temp_dir().join(format!(
            "lmnk_root_reparse_test_{}_{nanos}",
            std::process::id()
        ));
        let real_dir = base.join("real_target");
        let link_root = base.join("linked_root");
        fs::create_dir_all(&real_dir).expect("create real target dir");

        // Regular directory root (with or without trailing separator) must succeed.
        assert!(validate_confined_relative_path(&real_dir, "spaces/root.lmnkl").is_ok());
        let real_with_sep = PathBuf::from(format!(
            "{}{}",
            real_dir.display(),
            std::path::MAIN_SEPARATOR
        ));
        assert_eq!(real_with_sep.components().as_path(), real_dir.as_path());
        assert!(validate_confined_relative_path(&real_with_sep, "spaces/root.lmnkl").is_ok());

        #[cfg(unix)]
        let linked = {
            std::os::unix::fs::symlink(&real_dir, &link_root).expect("create test symlink root");
            true
        };
        #[cfg(windows)]
        let linked = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &link_root.to_string_lossy(),
                &real_dir.to_string_lossy(),
            ])
            .output()
            .is_ok_and(|o| o.status.success());
        #[cfg(not(any(unix, windows)))]
        let linked = false;

        if linked {
            let err = validate_confined_relative_path(&link_root, "spaces/root.lmnkl")
                .expect_err("symlink or junction root must be rejected");
            assert!(matches!(err, PathGuardError::SymlinkComponent(_)));

            // Trailing separator on junction/symlink root must also be rejected without
            // dereferencing.
            let with_sep = PathBuf::from(format!(
                "{}{}",
                link_root.display(),
                std::path::MAIN_SEPARATOR
            ));
            let err_sep = validate_confined_relative_path(&with_sep, "spaces/root.lmnkl")
                .expect_err("trailing-separator symlink/junction root must be rejected");
            assert!(matches!(err_sep, PathGuardError::SymlinkComponent(_)));

            // Trailing `/.` (`CurDir`) on junction/symlink root must also be rejected (Store-P1-4).
            let with_dot = link_root.join(".");
            let err_dot = validate_confined_relative_path(&with_dot, "spaces/root.lmnkl")
                .expect_err("trailing-CurDir symlink/junction root must be rejected");
            assert!(matches!(err_dot, PathGuardError::SymlinkComponent(_)));

            // Direct parent-directory reparse guard (Store-P1-5).
            assert!(matches!(
                reject_symlink_or_reparse_at(&link_root, "<parent>"),
                Err(PathGuardError::SymlinkComponent(_))
            ));
            let _ = fs::remove_dir(&link_root);
        }

        let _ = fs::remove_dir_all(&base);
    }
}
