// name: platform/fs/src/path_guard.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Local OS path guard and confined-directory symlink/reparse sanitizer.
//!
//! Pure-string Archive-Relative Path Policy validation ([`validate_archive_relative_path`],
//! [`PathGuardError`], [`is_windows_reserved_device_name`], [`validate_path_segment`]) is defined
//! in `liminika_codec::path_policy` (zero `std::fs`, WASM-compatible) and re-exported here
//! alongside Local OS Path Guard checks.

use std::fs;
use std::path::{Component, Path, PathBuf, Prefix};

use liminika_codec::StorageError;
pub use liminika_codec::path_policy::{
    MAX_ARCHIVE_PATH_BYTES, PathGuardError, PathSyntaxReason, ValidatedRelKey,
    derive_physical_slot_paths, is_windows_reserved_device_name, validate_archive_relative_path,
    validate_logical_state_locator, validate_path_segment,
};

#[inline]
const fn is_allowed_disk_prefix(prefix: Prefix<'_>) -> bool {
    matches!(prefix, Prefix::Disk(_) | Prefix::VerbatimDisk(_))
}

/// **Local OS Path Guard**: Validates a local filesystem output file path via `Path::components()`.
///
/// Intended strictly for caller-chosen CLI output file paths (paired with
/// [`are_distinct_output_paths`] canonical aliasing checks): intermediate `Component::ParentDir`
/// (`..`) segments are permitted when the path still terminates in a normal file name. Do not use
/// this validator for environment or configuration root paths; use [`probe_read_path`] or
/// `liminika_kit::environment::validate_host_path` instead, which reject `..` at every position.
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
                if !is_allowed_disk_prefix(prefix_comp.kind()) {
                    return Err(PathGuardError::DisallowedPathSyntax(
                        PathSyntaxReason::DisallowedNamespacePrefix,
                    ));
                }
                saw_disk_prefix = true;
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
/// `/private/var`, `/tmp` -> `/private/tmp`, `/etc` -> `/private/etc` on macOS; `/var/run` ->
/// `/run`, `/var/lock` -> `/run/lock` on Linux) so traversing system temp/runtime roots does not
/// false-positive while every user-controlled ancestor beneath them remains strictly fail-closed.
#[cfg(target_os = "macos")]
pub(crate) fn is_known_os_system_ancestor_symlink(path: &Path) -> bool {
    matches!(path.to_str(), Some("/var" | "/tmp" | "/etc"))
}

#[cfg(target_os = "linux")]
pub(crate) fn is_known_os_system_ancestor_symlink(path: &Path) -> bool {
    matches!(path.to_str(), Some("/var/run" | "/var/lock"))
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub(crate) const fn is_known_os_system_ancestor_symlink(_path: &Path) -> bool {
    false
}

fn verify_exempt_os_ancestor_dir(cur: &Path, depth: usize) -> Result<(), PathGuardError> {
    match fs::metadata(cur) {
        Ok(target_meta) if target_meta.is_dir() => Ok(()),
        Ok(_) => Err(PathGuardError::SymlinkComponent { depth }),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            Err(PathGuardError::SymlinkComponent { depth })
        }
        Err(_) => Err(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::MetadataInspectionFailed,
        )),
    }
}

fn walk_ancestor_reparse_pass_with<F>(
    dir: &Path,
    is_exempt_os_ancestor: &F,
) -> Result<(bool, bool), PathGuardError>
where
    F: Fn(&Path) -> bool,
{
    let mut cur = PathBuf::new();
    let mut depth = 0usize;
    let mut saw_disk_prefix = false;
    let mut saw_root_after_disk = false;
    let mut saw_parent_dir = false;
    let mut missing_or_nondir = false;
    let mut parent_after_missing = false;

    for comp in dir.components() {
        match comp {
            Component::Prefix(prefix_comp) => {
                if !is_allowed_disk_prefix(prefix_comp.kind()) {
                    return Err(PathGuardError::DisallowedPathSyntax(
                        PathSyntaxReason::DisallowedNamespacePrefix,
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
            Component::CurDir => {
                if cur.as_os_str().is_empty() {
                    cur.push(comp.as_os_str());
                }
            }
            Component::ParentDir => {
                saw_parent_dir = true;
                if missing_or_nondir {
                    parent_after_missing = true;
                }
                cur.push(comp.as_os_str());
                depth = depth.saturating_add(1);
            }
            Component::Normal(seg) => {
                cur.push(seg);
                depth = depth.saturating_add(1);
                if missing_or_nondir {
                    continue;
                }
                match fs::symlink_metadata(&cur) {
                    Ok(meta) => {
                        if is_symlink_or_reparse_point(&meta) {
                            if !is_exempt_os_ancestor(&cur) {
                                return Err(PathGuardError::SymlinkComponent { depth });
                            }
                            verify_exempt_os_ancestor_dir(&cur, depth)?;
                        } else if !meta.is_dir() {
                            missing_or_nondir = true;
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        missing_or_nondir = true;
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
    if saw_disk_prefix && !saw_root_after_disk {
        return Err(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::DriveRelativePath,
        ));
    }
    Ok((saw_parent_dir, parent_after_missing))
}

pub(crate) fn reject_deepest_existing_ancestor_reparse_with<F>(
    dir: &Path,
    is_exempt_os_ancestor: &F,
) -> Result<(), PathGuardError>
where
    F: Fn(&Path) -> bool,
{
    if dir.as_os_str().is_empty() || dir == Path::new(".") {
        return Ok(());
    }
    let (saw_parent_dir, parent_after_missing) =
        walk_ancestor_reparse_pass_with(dir, is_exempt_os_ancestor)?;
    if saw_parent_dir {
        let resolved = if dir.is_absolute() {
            lexical_normalize_path(dir)
        } else {
            let abs = std::path::absolute(dir).map_err(|_| {
                PathGuardError::DisallowedPathSyntax(PathSyntaxReason::MetadataInspectionFailed)
            })?;
            lexical_normalize_path(&abs)
        };
        let _ = walk_ancestor_reparse_pass_with(&resolved, is_exempt_os_ancestor)?;
        if parent_after_missing {
            return Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::ParentTraversalInRoot,
            ));
        }
    }
    Ok(())
}

/// Walks every existing ancestor component of `dir` top-down from root to leaf (covering both the
/// raw component walk and, when `..` is present, the lexically normalized ancestor chain) and
/// fails closed if any ancestor (other than a strictly matched OS-managed root directory symlink
/// such as macOS `/var` or `/tmp`) is a symbolic link or Windows NTFS reparse point, or if `..`
/// follows a non-existent or non-directory component.
///
/// # Errors
/// Returns [`PathGuardError`] if any existing ancestor is a symlink/reparse point, if `..`
/// traverses across a missing or non-directory segment, or if metadata cannot be inspected.
pub fn reject_deepest_existing_ancestor_reparse(dir: &Path) -> Result<(), PathGuardError> {
    reject_deepest_existing_ancestor_reparse_with(dir, &is_known_os_system_ancestor_symlink)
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

/// Outcome of [`validate_confined_relative_path_checked`] exposing the validated target path and
/// fresh (uncached) filesystem existence state observed during the single top-down walk.
pub(crate) struct ScopedPathCheck {
    pub(crate) path: PathBuf,
    pub(crate) target_exists: bool,
    pub(crate) parent_exists: bool,
}

/// Validates root syntax, normalizes components, and walks every existing ancestor of `root`
/// top-down in a single pass, returning `(normalized_root, root_metadata)` without caching or
/// following symlinks/reparse points.
fn validate_and_probe_confined_root(
    root: &Path,
    extra_cap: usize,
) -> Result<(PathBuf, Option<fs::Metadata>), PathGuardError> {
    if root.as_os_str().is_empty() {
        return Err(PathGuardError::EmptyPath);
    }
    let raw_str = root.to_str().ok_or(PathGuardError::InvalidUtf8)?;
    if raw_str.starts_with(r"\/") || raw_str.starts_with(r"/\") {
        return Err(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::MixedLeadingSeparator,
        ));
    }

    let mut saw_disk_prefix = false;
    let mut saw_root_after_disk = false;
    let mut normal_count = 0usize;
    for comp in root.components() {
        match comp {
            Component::Prefix(prefix_comp) => {
                if !is_allowed_disk_prefix(prefix_comp.kind()) {
                    return Err(PathGuardError::DisallowedPathSyntax(
                        PathSyntaxReason::DisallowedNamespacePrefix,
                    ));
                }
                saw_disk_prefix = true;
            }
            Component::RootDir => {
                if saw_disk_prefix {
                    saw_root_after_disk = true;
                }
            }
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(PathGuardError::DisallowedPathSyntax(
                    PathSyntaxReason::ParentTraversalInRoot,
                ));
            }
            Component::Normal(os_seg) => {
                let seg = os_seg.to_str().ok_or(PathGuardError::InvalidUtf8)?;
                validate_path_segment(seg)?;
                normal_count += 1;
            }
        }
    }
    if saw_disk_prefix && !saw_root_after_disk {
        return Err(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::DriveRelativePath,
        ));
    }

    let mut cur = PathBuf::with_capacity(root.as_os_str().len().saturating_add(extra_cap));
    let mut depth = 0usize;
    let mut ancestor_missing = false;
    let mut root_meta: Option<fs::Metadata> = None;

    for comp in root.components() {
        match comp {
            Component::Prefix(prefix_comp) => {
                if !is_allowed_disk_prefix(prefix_comp.kind()) {
                    return Err(PathGuardError::DisallowedPathSyntax(
                        PathSyntaxReason::DisallowedNamespacePrefix,
                    ));
                }
                cur.push(prefix_comp.as_os_str());
            }
            Component::RootDir => {
                cur.push(comp.as_os_str());
            }
            Component::CurDir => {
                if cur.as_os_str().is_empty() {
                    cur.push(comp.as_os_str());
                }
            }
            Component::ParentDir => {
                return Err(PathGuardError::DisallowedPathSyntax(
                    PathSyntaxReason::ParentTraversalInRoot,
                ));
            }
            Component::Normal(seg) => {
                cur.push(seg);
                depth = depth.saturating_add(1);
                if ancestor_missing {
                    continue;
                }
                match fs::symlink_metadata(&cur) {
                    Ok(meta) => {
                        let is_final_root = depth == normal_count;
                        let is_reparse = is_symlink_or_reparse_point(&meta);
                        if is_reparse {
                            if is_final_root || !is_known_os_system_ancestor_symlink(&cur) {
                                return Err(PathGuardError::SymlinkComponent {
                                    depth: if is_final_root { 0 } else { depth },
                                });
                            }
                            verify_exempt_os_ancestor_dir(&cur, depth)?;
                        } else if !is_final_root && !meta.file_type().is_dir() {
                            return Err(PathGuardError::DisallowedPathSyntax(
                                PathSyntaxReason::FileDirectoryCollision,
                            ));
                        }
                        if is_final_root {
                            root_meta = Some(meta);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        ancestor_missing = true;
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

    if normal_count == 0 {
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if is_symlink_or_reparse_point(&meta) {
                    return Err(PathGuardError::SymlinkComponent { depth: 0 });
                }
                root_meta = Some(meta);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => {
                return Err(PathGuardError::DisallowedPathSyntax(
                    PathSyntaxReason::MetadataInspectionFailed,
                ));
            }
        }
    }

    Ok((cur, root_meta))
}

/// Scans `dir` via `fs::read_dir` (uncached, `0 unsafe`) and fails closed on any ASCII
/// case-folding collision against `segment` across both case-sensitive and case-insensitive
/// filesystems.
fn check_dir_case_folding_collision(dir: &Path, segment: &str) -> Result<(), PathGuardError> {
    let seg_bytes = segment.as_bytes();
    let entries = fs::read_dir(dir).map_err(|_| {
        PathGuardError::DisallowedPathSyntax(PathSyntaxReason::MetadataInspectionFailed)
    })?;
    for entry_res in entries {
        let entry = entry_res.map_err(|_| {
            PathGuardError::DisallowedPathSyntax(PathSyntaxReason::MetadataInspectionFailed)
        })?;
        let os_name = entry.file_name();
        // `segment` is validated strict printable ASCII (0x20..=0x7E). In both UTF-8 and Windows
        // WTF-8, ASCII bytes never appear inside multi-byte sequences and ASCII case-folding
        // preserves byte length, so byte-length pre-filtering + `as_encoded_bytes()` avoids UTF-8
        // validation on non-matching sibling entries without relaxing collision semantics.
        let existing_bytes = os_name.as_encoded_bytes();
        if existing_bytes.len() == seg_bytes.len()
            && existing_bytes.eq_ignore_ascii_case(seg_bytes)
            && existing_bytes != seg_bytes
        {
            return Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::CaseFoldingCollision,
            ));
        }
    }
    Ok(())
}

/// Single-pass uncached confined relative key validator returning fresh existence metadata for
/// internal `platform/fs` callers, constructing the OS [`PathBuf`] strictly segment-by-segment
/// from [`ValidatedRelKey::segments`] so Windows ACL tools never observe raw `/` separators.
pub(crate) fn validate_confined_rel_key_checked(
    root: &Path,
    key: &ValidatedRelKey,
) -> Result<ScopedPathCheck, PathGuardError> {
    let (mut cur, mut cur_meta) =
        validate_and_probe_confined_root(root, key.as_str().len().saturating_add(1))?;

    let mut segments = key.segments().enumerate().peekable();
    let mut parent_exists_for_leaf = false;
    let mut target_exists = false;

    while let Some((idx, segment)) = segments.next() {
        let is_last = segments.peek().is_none();
        let parent_exists = if let Some(meta) = cur_meta.take() {
            if is_symlink_or_reparse_point(&meta) {
                return Err(PathGuardError::SymlinkComponent { depth: idx });
            }
            if !meta.is_dir() {
                return Err(PathGuardError::DisallowedPathSyntax(
                    PathSyntaxReason::FileDirectoryCollision,
                ));
            }
            check_dir_case_folding_collision(&cur, segment)?;
            true
        } else {
            false
        };

        if is_last {
            parent_exists_for_leaf = parent_exists;
        }

        cur.push(segment);
        if parent_exists {
            match fs::symlink_metadata(&cur) {
                Ok(meta) => {
                    if is_symlink_or_reparse_point(&meta) {
                        return Err(PathGuardError::SymlinkComponent { depth: idx + 1 });
                    }
                    if is_last {
                        if meta.is_dir() {
                            return Err(PathGuardError::DisallowedPathSyntax(
                                PathSyntaxReason::FileDirectoryCollision,
                            ));
                        }
                        target_exists = true;
                    } else {
                        cur_meta = Some(meta);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(_) => {
                    return Err(PathGuardError::DisallowedPathSyntax(
                        PathSyntaxReason::MetadataInspectionFailed,
                    ));
                }
            }
        }
    }

    Ok(ScopedPathCheck {
        path: cur,
        target_exists,
        parent_exists: parent_exists_for_leaf,
    })
}

/// Validates and joins a strict printable-ASCII relative path `relative` under `root`, rejecting
/// traversal, reserved names, Unicode NFD/NFC hazards in `relative` (while permitting non-ASCII
/// host OS directory names inside `root`), cross-OS ASCII case-folding collisions on existing
/// sibling files or intermediate directories beneath `root`, file-vs-directory collisions, and any
/// existing symlink or Windows NTFS reparse-point prefix on `root` itself or beneath `root`.
///
/// # Errors
/// Returns [`PathGuardError`] (`Copy`, zero raw path strings) if `relative` fails Archive-Relative
/// Path Policy validation, `root` is empty or a symlink/reparse point, the combined path fails
/// Local OS Path Guard validation, any existing sibling or intermediate directory collides via
/// ASCII case-folding or file/directory mismatch, or any existing component beneath `root` is a
/// symlink/reparse point.
/// Single-pass uncached confined relative path validator delegating to
/// [`validate_confined_rel_key_checked`] after parsing `relative` into a [`ValidatedRelKey`].
pub(crate) fn validate_confined_relative_path_checked(
    root: &Path,
    relative: &str,
) -> Result<ScopedPathCheck, PathGuardError> {
    let key = ValidatedRelKey::parse(relative)?;
    validate_confined_rel_key_checked(root, &key)
}

/// Validates that `relative` satisfies the Archive-Relative Path Policy, that `root` and every
/// ancestor/child component are free of symlinks/reparse points and cross-OS case-folding or
/// file/directory collisions, and returns the component-normalized [`PathBuf`].
///
/// # Errors
/// Returns [`PathGuardError`] (`Copy`, zero raw path strings) on syntax, traversal, symlink, or
/// collision failure.
pub fn validate_confined_relative_path(
    root: &Path,
    relative: &str,
) -> Result<PathBuf, PathGuardError> {
    validate_confined_relative_path_checked(root, relative).map(|checked| checked.path)
}

/// OS-independent validator for Windows-style local output file path strings.
///
/// Mirrors [`validate_local_output_path`] strictly for caller-chosen CLI output file paths
/// (permitting intermediate `..` segments when the path terminates in a normal file name).
/// Environment and configuration root paths must reject `..` at every position.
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

/// Returns `true` when `a` and `b` refer to the same existing filesystem object (Unix `(dev, ino)`
/// identity check; Windows zero-`unsafe` MSRV-compatible `share_mode(0)` FCB exclusivity probe for
/// NTFS hardlink aliasing; `false` when either path does not exist or is non-regular).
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
    #[cfg(windows)]
    {
        use std::os::windows::fs::{MetadataExt as _, OpenOptionsExt as _};

        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        const ERROR_SHARING_VIOLATION: i32 = 32;
        const ERROR_LOCK_VIOLATION: i32 = 33;
        const ERROR_USER_MAPPED_FILE: i32 = 1224;
        const RETRY_DELAYS_MS: [u64; 4] = [5, 10, 20, 40];

        let (Ok(ma), Ok(mb)) = (fs::symlink_metadata(a), fs::symlink_metadata(b)) else {
            return false;
        };
        if is_symlink_or_reparse_point(&ma)
            || is_symlink_or_reparse_point(&mb)
            || !ma.file_type().is_file()
            || !mb.file_type().is_file()
            || ma.file_size() != mb.file_size()
            || ma.creation_time() != mb.creation_time()
            || ma.file_attributes() != mb.file_attributes()
        {
            return false;
        }
        let open_exclusive_read = |p: &Path| {
            fs::OpenOptions::new()
                .read(true)
                .share_mode(0)
                .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
                .open(p)
        };
        let is_sharing_or_lock = |e: &std::io::Error| {
            matches!(
                e.raw_os_error(),
                Some(ERROR_SHARING_VIOLATION | ERROR_LOCK_VIOLATION | ERROR_USER_MAPPED_FILE)
            )
        };
        let open_exclusive_with_retry = |p: &Path| -> std::io::Result<fs::File> {
            for &delay_ms in &RETRY_DELAYS_MS {
                match open_exclusive_read(p) {
                    Ok(f) => return Ok(f),
                    Err(e) if is_sharing_or_lock(&e) => {
                        std::thread::sleep(core::time::Duration::from_millis(delay_ms));
                    }
                    Err(e) => return Err(e),
                }
            }
            open_exclusive_read(p)
        };

        match open_exclusive_with_retry(a) {
            Ok(hold_a) => match open_exclusive_read(b) {
                Ok(_) => false,
                Err(e) if is_sharing_or_lock(&e) => {
                    drop(hold_a);
                    match open_exclusive_with_retry(b) {
                        Ok(_) => true,
                        Err(e2) if e2.kind() == std::io::ErrorKind::NotFound => false,
                        Err(_) => true,
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
                Err(_) => true,
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(_) => {
                // `a` is held open externally (for example by a reader with `FILE_SHARE_READ`).
                // If `b` opens exclusively, `a` and `b` cannot share an FCB (distinct files);
                // otherwise fail closed on a metadata-identical contended pair.
                match open_exclusive_read(b) {
                    Ok(_) => false,
                    Err(e2) if e2.kind() == std::io::ErrorKind::NotFound => false,
                    Err(_) => true,
                }
            }
        }
    }
    #[cfg(not(any(unix, windows)))]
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

/// Intentionally fail-closed across both default case-insensitive APFS and case-sensitive APFS
/// volumes: normalizing to lowercase may conservatively reject case-distinct sibling output paths
/// as aliased on case-sensitive macOS mounts, but never permits colliding outputs to overwrite
/// each other across OS mounts.
#[cfg(target_os = "macos")]
fn normalize_output_identity_key(path: &Path) -> String {
    path.to_string_lossy().to_lowercase()
}

#[cfg(not(any(windows, target_os = "macos")))]
fn normalize_output_identity_key(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// Expected filesystem object kind for [`probe_read_path`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadPathKind {
    /// Regular file target.
    File,
    /// Directory target.
    Directory,
}

/// Symlink and Windows NTFS reparse-point handling policy for [`probe_read_path`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadSymlinkPolicy {
    /// Reject any non-OS-system ancestor symlink/reparse point and unconditionally reject a leaf
    /// symlink/reparse point (trust-boundary files and writable state roots).
    RejectLeafSymlink,
    /// Enforce strict path syntax (banning `..`, device/UNC prefixes, and invalid segments), then
    /// follow valid symlinks to verify target existence and object kind while failing closed on
    /// broken/dangling symlinks.
    FollowValidSymlink,
}

/// Read-only filesystem probe outcome returned by [`probe_read_path`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadPathProbe {
    /// `true` when the target path exists on the local filesystem.
    pub exists: bool,
    /// `true` when `exists` is `true` and the resolved object matches the requested [`ReadPathKind`].
    pub matches_kind: bool,
}

fn validate_strict_read_path_components(
    path: &Path,
    kind: ReadPathKind,
) -> Result<usize, PathGuardError> {
    if path.as_os_str().is_empty() {
        return Err(PathGuardError::EmptyPath);
    }
    let raw_str = path.to_str().ok_or(PathGuardError::InvalidUtf8)?;
    if raw_str.starts_with(r"\/") || raw_str.starts_with(r"/\") {
        return Err(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::MixedLeadingSeparator,
        ));
    }
    if kind == ReadPathKind::File
        && (raw_str.ends_with('/')
            || raw_str.ends_with('\\')
            || raw_str == "."
            || raw_str.ends_with("/.")
            || raw_str.ends_with(r"\."))
    {
        return Err(PathGuardError::MissingFileName);
    }

    let mut saw_disk_prefix = false;
    let mut saw_root_after_disk = false;
    let mut normal_count = 0usize;
    for comp in path.components() {
        match comp {
            Component::Prefix(prefix_comp) => {
                if !is_allowed_disk_prefix(prefix_comp.kind()) {
                    return Err(PathGuardError::DisallowedPathSyntax(
                        PathSyntaxReason::DisallowedNamespacePrefix,
                    ));
                }
                saw_disk_prefix = true;
            }
            Component::RootDir => {
                if saw_disk_prefix {
                    saw_root_after_disk = true;
                }
            }
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(PathGuardError::DisallowedPathSyntax(
                    PathSyntaxReason::ParentTraversalInRoot,
                ));
            }
            Component::Normal(os_seg) => {
                let seg = os_seg.to_str().ok_or(PathGuardError::InvalidUtf8)?;
                validate_path_segment(seg)?;
                normal_count += 1;
            }
        }
    }
    if saw_disk_prefix && !saw_root_after_disk {
        return Err(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::DriveRelativePath,
        ));
    }
    if kind == ReadPathKind::File && normal_count == 0 {
        return Err(PathGuardError::MissingFileName);
    }
    Ok(normal_count)
}

/// Validates `path` strictly (forbidding `..` at every position, UNC/device namespaces, and invalid
/// segments) and probes read-only filesystem existence and object kind under `policy`.
///
/// Never creates directories or mutates the filesystem.
///
/// # Errors
/// Returns [`PathGuardError`] on syntax rejection, symlink/reparse policy violation (including
/// broken symlinks under [`ReadSymlinkPolicy::FollowValidSymlink`]), or uninspectable metadata.
pub fn probe_read_path(
    path: &Path,
    kind: ReadPathKind,
    policy: ReadSymlinkPolicy,
) -> Result<ReadPathProbe, PathGuardError> {
    let normal_count = validate_strict_read_path_components(path, kind)?;
    match policy {
        ReadSymlinkPolicy::RejectLeafSymlink => {
            let mut cur = PathBuf::with_capacity(path.as_os_str().len());
            let mut depth = 0usize;
            let mut ancestor_missing = false;
            let mut leaf_meta: Option<fs::Metadata> = None;

            for comp in path.components() {
                match comp {
                    Component::Prefix(prefix_comp) => cur.push(prefix_comp.as_os_str()),
                    Component::RootDir => cur.push(comp.as_os_str()),
                    Component::CurDir => {
                        if cur.as_os_str().is_empty() {
                            cur.push(comp.as_os_str());
                        }
                    }
                    Component::ParentDir => {
                        return Err(PathGuardError::DisallowedPathSyntax(
                            PathSyntaxReason::ParentTraversalInRoot,
                        ));
                    }
                    Component::Normal(seg) => {
                        cur.push(seg);
                        depth = depth.saturating_add(1);
                        if ancestor_missing {
                            continue;
                        }
                        match fs::symlink_metadata(&cur) {
                            Ok(meta) => {
                                let is_final = depth == normal_count;
                                let is_reparse = is_symlink_or_reparse_point(&meta);
                                if is_reparse
                                    && (is_final || !is_known_os_system_ancestor_symlink(&cur))
                                {
                                    return Err(PathGuardError::SymlinkComponent {
                                        depth: if is_final { 0 } else { depth },
                                    });
                                }
                                if !is_final && !is_reparse && !meta.file_type().is_dir() {
                                    return Err(PathGuardError::DisallowedPathSyntax(
                                        PathSyntaxReason::FileDirectoryCollision,
                                    ));
                                }
                                if is_final {
                                    leaf_meta = Some(meta);
                                }
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                                ancestor_missing = true;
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

            if normal_count == 0 {
                match fs::symlink_metadata(&cur) {
                    Ok(meta) => {
                        if is_symlink_or_reparse_point(&meta) {
                            return Err(PathGuardError::SymlinkComponent { depth: 0 });
                        }
                        leaf_meta = Some(meta);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(_) => {
                        return Err(PathGuardError::DisallowedPathSyntax(
                            PathSyntaxReason::MetadataInspectionFailed,
                        ));
                    }
                }
            }

            Ok(match leaf_meta {
                Some(meta) => ReadPathProbe {
                    exists: true,
                    matches_kind: match kind {
                        ReadPathKind::File => meta.file_type().is_file(),
                        ReadPathKind::Directory => meta.file_type().is_dir(),
                    },
                },
                None => ReadPathProbe {
                    exists: false,
                    matches_kind: false,
                },
            })
        }
        ReadSymlinkPolicy::FollowValidSymlink => match fs::metadata(path) {
            Ok(meta) => Ok(ReadPathProbe {
                exists: true,
                matches_kind: match kind {
                    ReadPathKind::File => meta.is_file(),
                    ReadPathKind::Directory => meta.is_dir(),
                },
            }),
            Err(err) => classify_follow_metadata_failure(path, normal_count, err.kind()),
        },
    }
}

fn classify_follow_metadata_failure(
    path: &Path,
    normal_count: usize,
    root_err: std::io::ErrorKind,
) -> Result<ReadPathProbe, PathGuardError> {
    let mut cur = PathBuf::with_capacity(path.as_os_str().len());
    let mut depth = 0usize;
    for comp in path.components() {
        match comp {
            Component::Prefix(prefix_comp) => cur.push(prefix_comp.as_os_str()),
            Component::RootDir => cur.push(comp.as_os_str()),
            Component::CurDir => {
                if cur.as_os_str().is_empty() {
                    cur.push(comp.as_os_str());
                }
            }
            Component::ParentDir => {
                return Err(PathGuardError::DisallowedPathSyntax(
                    PathSyntaxReason::ParentTraversalInRoot,
                ));
            }
            Component::Normal(seg) => {
                cur.push(seg);
                depth = depth.saturating_add(1);
                let is_final = depth == normal_count;
                match fs::symlink_metadata(&cur) {
                    Ok(lmeta) => {
                        if is_symlink_or_reparse_point(&lmeta) {
                            match fs::metadata(&cur) {
                                Ok(tmeta) => {
                                    if !is_final && !tmeta.is_dir() {
                                        return Err(PathGuardError::DisallowedPathSyntax(
                                            PathSyntaxReason::FileDirectoryCollision,
                                        ));
                                    }
                                }
                                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                                    return Err(PathGuardError::SymlinkComponent {
                                        depth: if is_final { 0 } else { depth },
                                    });
                                }
                                Err(_) => {
                                    return Err(PathGuardError::DisallowedPathSyntax(
                                        PathSyntaxReason::MetadataInspectionFailed,
                                    ));
                                }
                            }
                        } else if !is_final && !lmeta.file_type().is_dir() {
                            return Err(PathGuardError::DisallowedPathSyntax(
                                PathSyntaxReason::FileDirectoryCollision,
                            ));
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        return Ok(ReadPathProbe {
                            exists: false,
                            matches_kind: false,
                        });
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
    if root_err == std::io::ErrorKind::NotFound {
        Ok(ReadPathProbe {
            exists: false,
            matches_kind: false,
        })
    } else {
        Err(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::MetadataInspectionFailed,
        ))
    }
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
        {
            std::os::unix::fs::symlink(&real_dir, &link_root).expect("create test symlink root");
        }
        #[cfg(windows)]
        {
            let out = std::process::Command::new("cmd")
                .args([
                    "/C",
                    "mklink",
                    "/J",
                    &link_root.to_string_lossy(),
                    &real_dir.to_string_lossy(),
                ])
                .output()
                .expect("run cmd mklink /J");
            assert!(
                out.status.success(),
                "mklink /J must succeed on NTFS: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }

        #[cfg(any(unix, windows))]
        {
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

    #[cfg(windows)]
    #[test]
    fn reject_deepest_existing_ancestor_reparse_blocks_unc_and_device_namespaces() {
        for bad in [
            Path::new(r"\\attacker\share\dir"),
            Path::new(r"\\?\UNC\attacker\share\dir"),
            Path::new(r"\\.\C:\Temp"),
        ] {
            assert_eq!(
                reject_deepest_existing_ancestor_reparse(bad),
                Err(PathGuardError::DisallowedPathSyntax(
                    PathSyntaxReason::DisallowedNamespacePrefix
                )),
                "expected DisallowedNamespacePrefix for {bad:?}"
            );
        }
    }

    #[test]
    fn ex02_os_system_ancestor_symlink_ablation_proves_narrow_exemption() {
        // Non-storage / usr-merged binary paths and user paths are NEVER exempted on any OS.
        for never_allowed in [
            Path::new("/bin"),
            Path::new("/sbin"),
            Path::new("/lib"),
            Path::new("/lib64"),
            Path::new("/usr"),
            Path::new("/home/user/link"),
            Path::new("/tmp/user_symlink"),
            Path::new("/var/tmp_user_link"),
        ] {
            assert!(
                !is_known_os_system_ancestor_symlink(never_allowed),
                "unexpected storage-root ancestor exemption for {never_allowed:?}"
            );
        }

        // Target-OS positive and counterfactual ablation:
        // - macOS: `/var` and `/tmp` are OS-managed symlinks (`/private/var`, `/private/tmp`),
        //   required so `std::env::temp_dir()` confined roots pass while user symlinks fail closed.
        // - Linux: `/var/run` and `/var/lock` are OS runtime symlinks (`/run`, `/run/lock`), while
        //   user symlinks under temp_dir still fail closed.
        #[cfg(target_os = "macos")]
        {
            assert!(is_known_os_system_ancestor_symlink(Path::new("/var")));
            assert!(is_known_os_system_ancestor_symlink(Path::new("/tmp")));
            assert!(is_known_os_system_ancestor_symlink(Path::new("/etc")));
            if let Ok(meta) = fs::symlink_metadata("/var") {
                assert!(is_symlink_or_reparse_point(&meta));
                assert!(reject_deepest_existing_ancestor_reparse(&std::env::temp_dir()).is_ok());
            }
        }
        #[cfg(target_os = "linux")]
        {
            assert!(is_known_os_system_ancestor_symlink(Path::new("/var/run")));
            assert!(is_known_os_system_ancestor_symlink(Path::new("/var/lock")));
            if let Ok(meta) = fs::symlink_metadata("/var/run")
                && is_symlink_or_reparse_point(&meta)
            {
                assert!(
                    reject_deepest_existing_ancestor_reparse(Path::new("/var/run/nonexistent_sub"))
                        .is_ok()
                );
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let base = std::env::temp_dir()
                .join(format!("liminika_pg_ex02_ablation_{}", std::process::id()));
            let _ = fs::remove_dir_all(&base);
            let real_dir = base.join("real_root");
            fs::create_dir_all(&real_dir).expect("create real_dir");
            let user_link = base.join("user_link");
            symlink(&real_dir, &user_link).expect("create user symlink");
            assert!(matches!(
                reject_deepest_existing_ancestor_reparse(&user_link.join("child")),
                Err(PathGuardError::SymlinkComponent { .. })
            ));
            let _ = fs::remove_dir_all(&base);
        }
    }

    #[test]
    fn same_existing_file_identity_detects_hardlink_aliasing_and_separates_distinct_files() {
        let base =
            std::env::temp_dir().join(format!("liminika_pg_hardlink_id_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).expect("create dir");
        let file_a = base.join("a.bin");
        let file_b = base.join("b.bin");
        let hard_a = base.join("a_hardlink.bin");
        fs::write(&file_a, b"identical-content-1234").expect("write a");
        fs::write(&file_b, b"identical-content-1234").expect("write b");

        // Distinct files with identical length & bytes MUST NOT alias.
        assert!(!same_existing_file_identity(&file_a, &file_b));
        assert!(are_distinct_output_paths(&file_a, &file_b).expect("distinct"));

        // Hardlink alias MUST be detected on both Unix (dev, ino) and Windows (share_mode(0) FCB).
        if fs::hard_link(&file_a, &hard_a).is_ok() {
            assert!(same_existing_file_identity(&file_a, &hard_a));
            assert!(!are_distinct_output_paths(&file_a, &hard_a).expect("aliased"));

            // Even while another handle holds `file_a` open with FILE_SHARE_READ, hardlink
            // aliasing MUST fail closed (`true`), while an unrelated distinct file stays `false`.
            #[cfg(windows)]
            {
                use std::os::windows::fs::OpenOptionsExt as _;
                let _reader_hold = fs::OpenOptions::new()
                    .read(true)
                    .share_mode(1)
                    .open(&file_a)
                    .expect("hold file_a with FILE_SHARE_READ");
                assert!(same_existing_file_identity(&file_a, &hard_a));
                assert!(!are_distinct_output_paths(&file_a, &hard_a).expect("held hardlink"));
                assert!(!same_existing_file_identity(&file_a, &file_b));
                assert!(are_distinct_output_paths(&file_a, &file_b).expect("held distinct"));
            }
        }
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn probe_read_path_enforces_two_tier_symlink_policy_and_rejects_parent_dir() {
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let base = std::env::temp_dir().join(format!(
            "liminika_probe_read_path_{}_{nanos}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let dir_target = base.join("data_dir");
        let file_target = dir_target.join("artifact.bin");
        fs::create_dir_all(&dir_target).expect("create dir_target");
        fs::write(&file_target, b"ok").expect("write file_target");

        // Regular directory and file succeed under both policies.
        for policy in [
            ReadSymlinkPolicy::RejectLeafSymlink,
            ReadSymlinkPolicy::FollowValidSymlink,
        ] {
            assert_eq!(
                probe_read_path(&dir_target, ReadPathKind::Directory, policy),
                Ok(ReadPathProbe {
                    exists: true,
                    matches_kind: true,
                })
            );
            assert_eq!(
                probe_read_path(&file_target, ReadPathKind::File, policy),
                Ok(ReadPathProbe {
                    exists: true,
                    matches_kind: true,
                })
            );
            // Kind mismatches are surfaced honestly (`exists: true, matches_kind: false`).
            assert_eq!(
                probe_read_path(&dir_target, ReadPathKind::File, policy),
                Ok(ReadPathProbe {
                    exists: true,
                    matches_kind: false,
                })
            );
            assert_eq!(
                probe_read_path(&file_target, ReadPathKind::Directory, policy),
                Ok(ReadPathProbe {
                    exists: true,
                    matches_kind: false,
                })
            );
            // Missing target returns `exists: false` without mutating disk.
            let missing = base.join("missing_entry");
            assert_eq!(
                probe_read_path(&missing, ReadPathKind::Directory, policy),
                Ok(ReadPathProbe {
                    exists: false,
                    matches_kind: false,
                })
            );
            assert!(!missing.exists());
            // ParentDir (`..`) is rejected at every position.
            let with_parent = dir_target.join("..").join("data_dir");
            assert_eq!(
                probe_read_path(&with_parent, ReadPathKind::Directory, policy),
                Err(PathGuardError::DisallowedPathSyntax(
                    PathSyntaxReason::ParentTraversalInRoot
                ))
            );
        }

        // Trailing separator on file path fails closed; on directory path succeeds.
        let file_trailing = PathBuf::from(format!(
            "{}{}",
            file_target.display(),
            std::path::MAIN_SEPARATOR
        ));
        assert_eq!(
            probe_read_path(
                &file_trailing,
                ReadPathKind::File,
                ReadSymlinkPolicy::FollowValidSymlink
            ),
            Err(PathGuardError::MissingFileName)
        );
        let dir_trailing = PathBuf::from(format!(
            "{}{}",
            dir_target.display(),
            std::path::MAIN_SEPARATOR
        ));
        assert_eq!(
            probe_read_path(
                &dir_trailing,
                ReadPathKind::Directory,
                ReadSymlinkPolicy::RejectLeafSymlink
            ),
            Ok(ReadPathProbe {
                exists: true,
                matches_kind: true,
            })
        );

        // Two-tier symlink/junction discrimination (unconditionally enforced on Unix & Windows).
        let link_dir = base.join("linked_dir");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&dir_target, &link_dir).expect("symlink dir");
        }
        #[cfg(windows)]
        {
            let out = std::process::Command::new("cmd")
                .args([
                    "/C",
                    "mklink",
                    "/J",
                    &link_dir.to_string_lossy(),
                    &dir_target.to_string_lossy(),
                ])
                .output()
                .expect("run cmd mklink /J");
            assert!(
                out.status.success(),
                "mklink /J must succeed on NTFS: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }

        #[cfg(any(unix, windows))]
        {
            assert!(matches!(
                probe_read_path(
                    &link_dir,
                    ReadPathKind::Directory,
                    ReadSymlinkPolicy::RejectLeafSymlink
                ),
                Err(PathGuardError::SymlinkComponent { .. })
            ));
            assert_eq!(
                probe_read_path(
                    &link_dir,
                    ReadPathKind::Directory,
                    ReadSymlinkPolicy::FollowValidSymlink
                ),
                Ok(ReadPathProbe {
                    exists: true,
                    matches_kind: true,
                })
            );
            let _ = fs::remove_dir(&link_dir);
        }

        // Dangling symlink must fail closed even under FollowValidSymlink.
        #[cfg(unix)]
        {
            let broken_link = base.join("dangling_file");
            std::os::unix::fs::symlink(base.join("does_not_exist.bin"), &broken_link)
                .expect("create dangling symlink");
            assert!(matches!(
                probe_read_path(
                    &broken_link,
                    ReadPathKind::File,
                    ReadSymlinkPolicy::FollowValidSymlink
                ),
                Err(PathGuardError::SymlinkComponent { .. })
            ));
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn validate_local_output_path_rejects_invalid_utf8_os_string() {
        use std::ffi::OsString;

        #[cfg(windows)]
        let bad_os: OsString = {
            use std::os::windows::ffi::OsStringExt as _;
            OsString::from_wide(&[0x0061, 0xD800, 0x0062])
        };
        #[cfg(unix)]
        let bad_os: OsString = {
            use std::os::unix::ffi::OsStringExt as _;
            OsString::from_vec(vec![b'a', 0xFF, b'b'])
        };
        let bad_utf8_path = PathBuf::from(bad_os);
        assert_eq!(
            validate_local_output_path(&bad_utf8_path),
            Err(PathGuardError::InvalidUtf8)
        );
    }

    #[test]
    fn reject_ancestor_reparse_blocks_parent_dir_lexical_collapse_across_links() {
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let base = std::env::temp_dir().join(format!(
            "liminika_parent_collapse_reparse_{}_{nanos}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let real_target = base.join("real_target");
        let existing_sub = base.join("existing_sub");
        let benign_dir = base.join("benign_dir");
        let regular_file = base.join("plain_file.txt");
        fs::create_dir_all(&real_target).expect("mkdir real_target");
        fs::create_dir_all(&existing_sub).expect("mkdir existing_sub");
        fs::create_dir_all(&benign_dir).expect("mkdir benign_dir");
        fs::write(&regular_file, b"regular").expect("write regular file");

        let link_dir = base.join("evil_link");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&real_target, &link_dir).expect("symlink dir");
        #[cfg(windows)]
        {
            let out = std::process::Command::new("cmd")
                .args([
                    "/C",
                    "mklink",
                    "/J",
                    &link_dir.to_string_lossy(),
                    &real_target.to_string_lossy(),
                ])
                .output()
                .expect("run cmd mklink /J");
            assert!(
                out.status.success(),
                "mklink /J must succeed on NTFS: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }

        #[cfg(any(unix, windows))]
        {
            // 1. Nonexistent segment + `..` collapsing into junction/symlink -> SymlinkComponent.
            let single_collapse = base
                .join("nonexistent")
                .join("..")
                .join("evil_link")
                .join("sub");
            assert!(matches!(
                reject_deepest_existing_ancestor_reparse(&single_collapse),
                Err(PathGuardError::SymlinkComponent { .. })
            ));

            // 2. Multi-segment `a/b/../../evil_link/sub` lexical collapse -> SymlinkComponent.
            let multi_collapse = base
                .join("missing_a")
                .join("missing_b")
                .join("..")
                .join("..")
                .join("evil_link")
                .join("sub");
            assert!(matches!(
                reject_deepest_existing_ancestor_reparse(&multi_collapse),
                Err(PathGuardError::SymlinkComponent { .. })
            ));

            // 3. Regular file + `..` collapsing into junction/symlink -> SymlinkComponent.
            let file_collapse = base
                .join("plain_file.txt")
                .join("..")
                .join("evil_link")
                .join("sub");
            assert!(matches!(
                reject_deepest_existing_ancestor_reparse(&file_collapse),
                Err(PathGuardError::SymlinkComponent { .. })
            ));

            // 4. Existing junction/symlink followed by `../benign_dir` -> SymlinkComponent.
            let through_then_up = link_dir.join("..").join("benign_dir");
            assert!(matches!(
                reject_deepest_existing_ancestor_reparse(&through_then_up),
                Err(PathGuardError::SymlinkComponent { .. })
            ));

            // 5. Existing real directory + `../evil_link/sub` -> SymlinkComponent.
            let existing_then_link = existing_sub.join("..").join("evil_link").join("sub");
            assert!(matches!(
                reject_deepest_existing_ancestor_reparse(&existing_then_link),
                Err(PathGuardError::SymlinkComponent { .. })
            ));

            // 6. Nonexistent + `../benign_dir` (no link, but parent traversal after missing
            //    segment) -> fail-closed ParentTraversalInRoot across all OSes.
            let missing_then_benign = base.join("nonexistent").join("..").join("benign_dir");
            assert_eq!(
                reject_deepest_existing_ancestor_reparse(&missing_then_benign),
                Err(PathGuardError::DisallowedPathSyntax(
                    PathSyntaxReason::ParentTraversalInRoot
                ))
            );

            // 7. Legitimate existing directory + `../benign_dir/new_child` -> accepted.
            let benign_parent_walk = existing_sub.join("..").join("benign_dir").join("new_child");
            assert_eq!(
                reject_deepest_existing_ancestor_reparse(&benign_parent_walk),
                Ok(())
            );

            let _ = fs::remove_dir(&link_dir);
        }

        let _ = fs::remove_dir_all(&base);
    }
}
