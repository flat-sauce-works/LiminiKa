// name: platform/fs/src/path_guard.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Local filesystem path sanitizer and confined-directory symlink/reparse guard (Track B).
//!
//! Pure-string Track A validation ([`validate_archive_relative_path`], [`PathGuardError`],
//! [`is_windows_reserved_device_name`], [`validate_path_segment`]) is defined in
//! `liminika_codec::path_policy` (zero `std::fs`, WASM-compatible) and re-exported here alongside
//! local filesystem Track B checks.

use std::fs;
use std::path::{Component, Path, PathBuf, Prefix};

pub use liminika_codec::path_policy::{
    MAX_ARCHIVE_PATH_BYTES, PathGuardError, PathSyntaxReason, check_relative_path_pair_collision,
    derive_physical_slot_paths, is_windows_reserved_device_name, validate_archive_relative_path,
    validate_logical_state_locator, validate_path_segment,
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
            PathSyntaxReason::MixedLeadingSeparator,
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
                            PathSyntaxReason::DisallowedNamespacePrefix,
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
            PathSyntaxReason::DriveRelativePath,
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

/// Returns `true` strictly for well-known OS-managed root directory symlinks (`/var` ->
/// `/private/var`, `/tmp` -> `/private/tmp`, `/etc` -> `/private/etc` on macOS; merged-usr and
/// runtime links on Linux) so traversing system temp/runtime roots does not false-positive while
/// every user-controlled ancestor beneath them remains strictly checked fail-closed.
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

/// Walks every existing ancestor component of `dir` top-down from root to leaf and fails closed if
/// any ancestor (other than a strictly matched OS-managed root directory symlink such as macOS
/// `/var` or `/tmp`) is a symbolic link or Windows NTFS reparse point.
///
/// # Errors
/// Returns [`PathGuardError`] if any existing ancestor is a symlink/reparse point or cannot be
/// inspected.
pub fn reject_deepest_existing_ancestor_reparse(dir: &Path) -> Result<(), PathGuardError> {
    if dir.as_os_str().is_empty() || dir == Path::new(".") {
        return Ok(());
    }
    let mut cur = PathBuf::new();
    let mut depth = 0usize;
    for comp in dir.components() {
        match comp {
            Component::Prefix(_) | Component::RootDir => {
                cur.push(comp.as_os_str());
            }
            Component::CurDir => {
                if cur.as_os_str().is_empty() {
                    cur.push(comp.as_os_str());
                }
            }
            Component::ParentDir => {
                cur.push(comp.as_os_str());
                depth = depth.saturating_add(1);
            }
            Component::Normal(seg) => {
                cur.push(seg);
                depth = depth.saturating_add(1);
                match fs::symlink_metadata(&cur) {
                    Ok(meta) => {
                        if is_symlink_or_reparse_point(&meta)
                            && !is_known_os_system_ancestor_symlink(&cur)
                        {
                            return Err(PathGuardError::SymlinkComponent { depth });
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        return Ok(());
                    }
                    Err(_) => {
                        return Err(PathGuardError::DisallowedPathSyntax(
                            PathSyntaxReason::MetadataInspectionFailed,
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Checks `path` via `symlink_metadata` and fails closed if `path` is a symlink or Windows NTFS
/// reparse point, or cannot be inspected for any reason other than `ErrorKind::NotFound`.
///
/// # Errors
/// Returns [`PathGuardError::SymlinkComponent`] if `path` is a symbolic link or NTFS reparse
/// point, or [`PathGuardError::DisallowedPathSyntax`] on any other metadata inspection error.
pub fn reject_symlink_or_reparse_at(path: &Path, depth: usize) -> Result<(), PathGuardError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if is_symlink_or_reparse_point(&meta) {
                return Err(PathGuardError::SymlinkComponent { depth });
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(_) => Err(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::MetadataInspectionFailed,
        )),
    }
}

/// Validates and joins a strict printable-ASCII relative path `relative` under `root`, rejecting
/// traversal, reserved names, Unicode NFD/NFC hazards in `relative` (while permitting non-ASCII
/// host OS directory names inside `root`), cross-OS ASCII case-folding collisions on existing
/// sibling files or intermediate directories beneath `root`, file-vs-directory collisions, and any
/// existing symlink or Windows NTFS reparse-point prefix on `root` itself or beneath `root`.
///
/// # Errors
/// Returns [`PathGuardError`] (`Copy`, zero raw path strings) if `relative` fails Track A
/// validation, `root` is empty or a symlink/reparse point, the combined path fails Track B
/// validation, any existing sibling or intermediate directory collides via ASCII case-folding or
/// file/directory mismatch, or any existing component beneath `root` is a symlink/reparse point.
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
            PathSyntaxReason::ParentTraversalInRoot,
        ));
    }
    let mut precheck = root.to_path_buf();
    for segment in relative.split('/') {
        precheck.push(segment);
    }
    validate_local_output_path(&precheck)?;

    let normalized_root: PathBuf = root.components().collect();
    reject_deepest_existing_ancestor_reparse(&normalized_root)?;
    let segments: Vec<&str> = relative.split('/').collect();
    let last_idx = segments.len().saturating_sub(1);
    let mut cur = normalized_root;
    let mut parent_exists = true;

    for (idx, &segment) in segments.iter().enumerate() {
        if parent_exists {
            match fs::symlink_metadata(&cur) {
                Ok(meta) => {
                    if is_symlink_or_reparse_point(&meta) {
                        return Err(PathGuardError::SymlinkComponent { depth: idx });
                    }
                    if !meta.is_dir() {
                        return Err(PathGuardError::DisallowedPathSyntax(
                            PathSyntaxReason::FileDirectoryCollision,
                        ));
                    }
                    let entries = fs::read_dir(&cur).map_err(|_| {
                        PathGuardError::DisallowedPathSyntax(
                            PathSyntaxReason::MetadataInspectionFailed,
                        )
                    })?;
                    for entry_res in entries {
                        let entry = entry_res.map_err(|_| {
                            PathGuardError::DisallowedPathSyntax(
                                PathSyntaxReason::MetadataInspectionFailed,
                            )
                        })?;
                        if let Some(existing_name) = entry.file_name().to_str()
                            && existing_name.eq_ignore_ascii_case(segment)
                            && existing_name != segment
                        {
                            return Err(PathGuardError::DisallowedPathSyntax(
                                PathSyntaxReason::CaseFoldingCollision,
                            ));
                        }
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    parent_exists = false;
                }
                Err(_) => {
                    return Err(PathGuardError::DisallowedPathSyntax(
                        PathSyntaxReason::MetadataInspectionFailed,
                    ));
                }
            }
        }

        cur.push(segment);
        if parent_exists {
            match fs::symlink_metadata(&cur) {
                Ok(meta) => {
                    if is_symlink_or_reparse_point(&meta) {
                        return Err(PathGuardError::SymlinkComponent { depth: idx + 1 });
                    }
                    if idx == last_idx && meta.is_dir() {
                        return Err(PathGuardError::DisallowedPathSyntax(
                            PathSyntaxReason::FileDirectoryCollision,
                        ));
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    parent_exists = false;
                }
                Err(_) => {
                    return Err(PathGuardError::DisallowedPathSyntax(
                        PathSyntaxReason::MetadataInspectionFailed,
                    ));
                }
            }
        }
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
            PathSyntaxReason::DisallowedNamespacePrefix,
        ));
    }

    let bytes = raw.as_bytes();
    let starts_two_seps =
        bytes.len() >= 2 && matches!(bytes[0], b'/' | b'\\') && matches!(bytes[1], b'/' | b'\\');
    let remainder = if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        if bytes.len() < 3 || !matches!(bytes[2], b'/' | b'\\') {
            return Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::DriveRelativePath,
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
                PathSyntaxReason::DisallowedNamespacePrefix,
            ));
        }
    } else if starts_two_seps {
        return Err(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::DisallowedNamespacePrefix,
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
        assert!(validate_logical_state_locator("spaces/root.lmnkl").is_ok());
        assert_eq!(
            validate_logical_state_locator("spaces/root.a.lmnkl"),
            Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::ReservedSlotSuffix
            ))
        );
        assert_eq!(
            validate_logical_state_locator("spaces/root.B.LMNKL"),
            Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::ReservedSlotSuffix
            ))
        );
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
            assert!(matches!(err, PathGuardError::SymlinkComponent { .. }));

            let with_sep = PathBuf::from(format!(
                "{}{}",
                link_root.display(),
                std::path::MAIN_SEPARATOR
            ));
            let err_sep = validate_confined_relative_path(&with_sep, "spaces/root.lmnkl")
                .expect_err("trailing-separator symlink/junction root must be rejected");
            assert!(matches!(err_sep, PathGuardError::SymlinkComponent { .. }));

            let with_dot = link_root.join(".");
            let err_dot = validate_confined_relative_path(&with_dot, "spaces/root.lmnkl")
                .expect_err("trailing-CurDir symlink/junction root must be rejected");
            assert!(matches!(err_dot, PathGuardError::SymlinkComponent { .. }));

            assert!(matches!(
                reject_symlink_or_reparse_at(&link_root, 0),
                Err(PathGuardError::SymlinkComponent { .. })
            ));

            // Ancestor symlink/junction above an existing regular subdirectory must also be
            // rejected (prevents deepest-existing-only bypass).
            let nested_existing_under_real = real_dir.join("existing_sub");
            fs::create_dir_all(&nested_existing_under_real).expect("create nested existing sub");
            let through_link_existing = link_root.join("existing_sub");
            assert!(matches!(
                reject_deepest_existing_ancestor_reparse(&through_link_existing),
                Err(PathGuardError::SymlinkComponent { .. })
            ));
            let through_link_missing = link_root.join("existing_sub").join("missing_child");
            assert!(matches!(
                reject_deepest_existing_ancestor_reparse(&through_link_missing),
                Err(PathGuardError::SymlinkComponent { .. })
            ));
            assert!(matches!(
                validate_confined_relative_path(&through_link_existing, "spaces/root.lmnkl"),
                Err(PathGuardError::SymlinkComponent { .. })
            ));
            let _ = fs::remove_dir(&link_root);
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn confined_path_enforces_cross_os_case_folding_unicode_isolation_and_zero_path_leak() {
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        // Non-ASCII host root directory (e.g. non-ASCII Windows/macOS user profile) MUST work.
        let base = std::env::temp_dir().join(format!(
            "lmnk_case_unicode_\u{592A}\u{90CE}_{}_{nanos}",
            std::process::id()
        ));
        let root = base.join("SECRET_HOST_ROOT_\u{7A7A}\u{9593}");
        let spaces_dir = root.join("spaces");
        fs::create_dir_all(&spaces_dir).expect("create unicode host root");
        fs::write(spaces_dir.join("Alpha.lmnkl"), b"v1").expect("seed Alpha.lmnkl");

        // Exact-case ASCII relative path under Unicode host root succeeds.
        assert!(validate_confined_relative_path(&root, "spaces/Alpha.lmnkl").is_ok());
        assert!(validate_confined_relative_path(&root, "spaces/Beta.lmnkl").is_ok());

        // Leaf case-folding collision fails closed without leaking host root or confined name.
        let leaf_err = validate_confined_relative_path(&root, "spaces/alpha.lmnkl")
            .expect_err("leaf case collision must fail closed");
        assert_eq!(
            leaf_err,
            PathGuardError::DisallowedPathSyntax(PathSyntaxReason::CaseFoldingCollision)
        );
        let leaf_disp = leaf_err.to_string();
        let leaf_dbg = format!("{leaf_err:?}");
        assert!(!leaf_disp.contains("SECRET_HOST_ROOT") && !leaf_dbg.contains("SECRET_HOST_ROOT"));
        assert!(!leaf_disp.contains("Alpha") && !leaf_dbg.contains("Alpha"));

        // Intermediate directory case-folding collision fails closed on all OSes.
        let dir_err = validate_confined_relative_path(&root, "Spaces/Gamma.lmnkl")
            .expect_err("intermediate directory case collision must fail closed");
        assert_eq!(
            dir_err,
            PathGuardError::DisallowedPathSyntax(PathSyntaxReason::CaseFoldingCollision)
        );

        // File-vs-directory collisions fail closed in both directions.
        let file_as_dir = validate_confined_relative_path(&root, "spaces/Alpha.lmnkl/child.lmnkl")
            .expect_err("file used as directory prefix must fail closed");
        assert_eq!(
            file_as_dir,
            PathGuardError::DisallowedPathSyntax(PathSyntaxReason::FileDirectoryCollision)
        );
        let dir_as_file = validate_confined_relative_path(&root, "spaces")
            .expect_err("existing directory used as file target must fail closed");
        assert_eq!(
            dir_as_file,
            PathGuardError::DisallowedPathSyntax(PathSyntaxReason::FileDirectoryCollision)
        );

        // Non-ASCII NFD/NFC relative paths fail closed under Unicode host root without leak.
        for bad_rel in [
            "spaces/CONFINED_caf\u{00E9}.lmnkl",
            "spaces/CONFINED_cafe\u{0301}.lmnkl",
        ] {
            let err = validate_confined_relative_path(&root, bad_rel)
                .expect_err("non-ASCII relative path must fail closed");
            assert!(matches!(err, PathGuardError::DisallowedCharacter { .. }));
            let d = err.to_string();
            assert!(!d.contains("CONFINED_") && !d.contains("SECRET_HOST_ROOT"));
        }

        let _ = fs::remove_dir_all(&base);
    }
}
