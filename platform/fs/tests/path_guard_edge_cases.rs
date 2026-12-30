// name: platform/fs/tests/path_guard_edge_cases.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cross-OS edge-case integration tests for `probe_read_path`:
//! - Dangling ancestor symlink/junction fails closed with `SymlinkComponent { depth > 0 }` under
//!   `FollowValidSymlink` (and dangling leaf fails closed with `depth == 0`).
//! - Regular file used as an ancestor directory (`/file/child`) fails closed uniformly with
//!   `FileDirectoryCollision` across Unix and Windows under both symlink policies.
//! - Trailing `/.`, `\.`, and `.` fail closed with `MissingFileName` for `ReadPathKind::File`
//!   while remaining valid for `ReadPathKind::Directory`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use liminika_codec::{PathGuardError, PathSyntaxReason};
use liminika_platform_fs::{ReadPathKind, ReadPathProbe, ReadSymlinkPolicy, probe_read_path};

fn unique_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("lmnk_{tag}_{}_{nanos}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test dir");
    dir
}

#[cfg(windows)]
fn create_junction_required(link: &Path, target: &Path) {
    let out = std::process::Command::new("cmd")
        .args([
            "/C",
            "mklink",
            "/J",
            &link.to_string_lossy(),
            &target.to_string_lossy(),
        ])
        .output()
        .expect("run cmd mklink /J");
    assert!(
        out.status.success(),
        "mklink /J must succeed on NTFS: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn probe_read_path_rejects_file_ancestor_and_trailing_curdir_uniformly_across_os() {
    let base = unique_test_dir("pg_file_anc_curdir");
    let dir = base.join("sub");
    fs::create_dir_all(&dir).expect("mkdir sub");
    let reg_file = dir.join("leaf.bin");
    fs::write(&reg_file, b"payload").expect("write leaf.bin");

    // 1. Regular file used as ancestor directory fails closed uniformly on Unix & Windows.
    let under_file = reg_file.join("child.bin");
    for kind in [ReadPathKind::File, ReadPathKind::Directory] {
        for policy in [
            ReadSymlinkPolicy::RejectLeafSymlink,
            ReadSymlinkPolicy::FollowValidSymlink,
        ] {
            assert_eq!(
                probe_read_path(&under_file, kind, policy),
                Err(PathGuardError::DisallowedPathSyntax(
                    PathSyntaxReason::FileDirectoryCollision
                )),
                "expected FileDirectoryCollision for kind={kind:?} policy={policy:?}"
            );
        }
    }

    // 2. Trailing `/.`, `\.`, `/./.`, and bare `.` fail closed for ReadPathKind::File under both
    //    policies, while `dir/.` succeeds for ReadPathKind::Directory.
    let file_dot_slash = PathBuf::from(format!("{}/.", reg_file.display()));
    let file_dot_backslash = PathBuf::from(format!(r"{}\.", reg_file.display()));
    let file_nested_dot = PathBuf::from(format!("{}/./.", reg_file.display()));
    for policy in [
        ReadSymlinkPolicy::RejectLeafSymlink,
        ReadSymlinkPolicy::FollowValidSymlink,
    ] {
        for bad_file in [
            Path::new("."),
            file_dot_slash.as_path(),
            file_dot_backslash.as_path(),
            file_nested_dot.as_path(),
        ] {
            assert_eq!(
                probe_read_path(bad_file, ReadPathKind::File, policy),
                Err(PathGuardError::MissingFileName),
                "expected MissingFileName for {bad_file:?} under {policy:?}"
            );
        }
        assert_eq!(
            probe_read_path(&dir.join("."), ReadPathKind::Directory, policy),
            Ok(ReadPathProbe {
                exists: true,
                matches_kind: true,
            })
        );
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn probe_read_path_follow_valid_symlink_rejects_dangling_ancestor_and_leaf_unconditionally() {
    let base = unique_test_dir("pg_dangling_anc");
    let doomed_target = base.join("doomed_target");
    fs::create_dir_all(&doomed_target).expect("create doomed target");
    let dangling_link = base.join("dangling_dir");

    #[cfg(unix)]
    std::os::unix::fs::symlink(&doomed_target, &dangling_link).expect("create unix symlink");
    #[cfg(windows)]
    create_junction_required(&dangling_link, &doomed_target);

    // Removing the target turns the symlink / NTFS junction into a genuine dangling link without
    // requiring elevated Windows privileges.
    fs::remove_dir(&doomed_target).expect("remove target to create dangling link");

    // 1. Dangling leaf link fails closed with depth == 0.
    for kind in [ReadPathKind::File, ReadPathKind::Directory] {
        assert_eq!(
            probe_read_path(&dangling_link, kind, ReadSymlinkPolicy::FollowValidSymlink),
            Err(PathGuardError::SymlinkComponent { depth: 0 }),
            "dangling leaf must fail closed for {kind:?}"
        );
    }

    // 2. Dangling ancestor link (`/dangling_dir/child.bin`) fails closed with non-zero depth.
    let child_through_dangling = dangling_link.join("child.bin");
    for kind in [ReadPathKind::File, ReadPathKind::Directory] {
        let err = probe_read_path(
            &child_through_dangling,
            kind,
            ReadSymlinkPolicy::FollowValidSymlink,
        )
        .expect_err("dangling ancestor link must fail closed under FollowValidSymlink");
        assert!(
            matches!(err, PathGuardError::SymlinkComponent { depth } if depth > 0),
            "expected non-zero ancestor SymlinkComponent depth, got {err:?}"
        );
    }

    // 3. Valid symlink/junction to a directory with a missing child still reports exists: false.
    let valid_target = base.join("valid_target");
    fs::create_dir_all(&valid_target).expect("create valid target");
    let valid_link = base.join("valid_dir");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&valid_target, &valid_link).expect("create valid unix symlink");
    #[cfg(windows)]
    create_junction_required(&valid_link, &valid_target);

    assert_eq!(
        probe_read_path(
            &valid_link.join("absent.bin"),
            ReadPathKind::File,
            ReadSymlinkPolicy::FollowValidSymlink
        ),
        Ok(ReadPathProbe {
            exists: false,
            matches_kind: false,
        })
    );

    // 4. Valid symlink to a regular file used as an ancestor directory fails closed on Unix.
    #[cfg(unix)]
    {
        let reg_file = valid_target.join("real.bin");
        fs::write(&reg_file, b"ok").expect("write real.bin");
        let file_link = base.join("file_link");
        std::os::unix::fs::symlink(&reg_file, &file_link).expect("create file symlink");
        assert_eq!(
            probe_read_path(
                &file_link.join("nested.bin"),
                ReadPathKind::File,
                ReadSymlinkPolicy::FollowValidSymlink
            ),
            Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::FileDirectoryCollision
            ))
        );
        assert!(matches!(
            probe_read_path(
                &file_link.join("nested.bin"),
                ReadPathKind::File,
                ReadSymlinkPolicy::RejectLeafSymlink
            ),
            Err(PathGuardError::SymlinkComponent { depth }) if depth > 0
        ));
    }

    let _ = fs::remove_dir(&dangling_link);
    let _ = fs::remove_dir(&valid_link);
    let _ = fs::remove_dir_all(&base);
}
