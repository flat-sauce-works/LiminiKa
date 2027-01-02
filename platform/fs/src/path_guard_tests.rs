// name: platform/fs/src/path_guard_tests.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cross-OS unit tests verifying ancestor-reparse traversal beneath OS-managed exempt root
//! directory symlinks (exercised via parameterized predicates without production test toggles),
//! physical-vs-lexical `..` interaction across links, drive-relative path rejection, and
//! file-vs-directory intermediate root collision parity.

#![cfg(test)]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use liminika_codec::{PathGuardError, PathSyntaxReason};

#[cfg(windows)]
use crate::path_guard::reject_deepest_existing_ancestor_reparse;
use crate::path_guard::{
    reject_deepest_existing_ancestor_reparse_with, validate_confined_relative_path,
};

#[cfg(any(unix, windows))]
fn create_test_dir_link(target: &Path, link: &Path) {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link).expect("create test directory symlink");
    }
    #[cfg(windows)]
    {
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
}

#[cfg(any(unix, windows))]
fn remove_test_dir_link(link: &Path) {
    #[cfg(unix)]
    {
        let _ = fs::remove_file(link);
    }
    #[cfg(windows)]
    {
        let _ = fs::remove_dir(link);
    }
}

#[cfg(any(unix, windows))]
#[test]
fn exempt_os_ancestor_link_continues_walk_and_rejects_descendant_links_and_traversals() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let base =
        std::env::temp_dir().join(format!("lmnk_pg_exempt_sim_{}_{nanos}", std::process::id()));
    let _ = fs::remove_dir_all(&base);

    // Mirror an OS-managed root symlink (such as macOS `/var -> /private/var` or Linux
    // `/var/run -> /run`) on both Windows (NTFS junction) and Unix (symlink) via the
    // parameterized internal walker (`0` production test toggles).
    let backing_parent = base.join("backing_parent");
    let backing_root = backing_parent.join("backing_root");
    let existing_sub = backing_root.join("existing_sub");
    let benign_dir = backing_root.join("benign_dir");
    let real_user_target = backing_root.join("real_user_target");
    let plain_file = backing_root.join("plain_file.txt");
    let physical_sibling_target = backing_parent.join("physical_sibling_target");
    let lexical_sibling_target = base.join("lexical_sibling_target");

    for dir in [
        &existing_sub,
        &benign_dir,
        &real_user_target,
        &physical_sibling_target,
        &lexical_sibling_target,
    ] {
        fs::create_dir_all(dir).expect("create fixture directory");
    }
    fs::write(&plain_file, b"regular-file").expect("write regular file fixture");

    let user_link = backing_root.join("user_link");
    let physical_sibling_link = backing_parent.join("physical_sibling_link");
    let lexical_sibling_link = base.join("lexical_sibling_link");
    let exempt_link = base.join("exempt_link");

    create_test_dir_link(&real_user_target, &user_link);
    create_test_dir_link(&physical_sibling_target, &physical_sibling_link);
    create_test_dir_link(&lexical_sibling_target, &lexical_sibling_link);
    create_test_dir_link(&backing_root, &exempt_link);

    // Exempt `exempt_link` alongside any real host OS ancestor symlinks (e.g. `/var` on macOS).
    let is_exempt = |p: &Path| {
        p == exempt_link.as_path() || crate::path_guard::is_known_os_system_ancestor_symlink(p)
    };

    // 1. Regular existing and missing subdirectories beneath the exempt ancestor succeed.
    assert_eq!(
        reject_deepest_existing_ancestor_reparse_with(
            &exempt_link.join("existing_sub"),
            &is_exempt
        ),
        Ok(())
    );
    assert_eq!(
        reject_deepest_existing_ancestor_reparse_with(
            &exempt_link.join("existing_sub").join("new_missing_child"),
            &is_exempt
        ),
        Ok(())
    );

    // 2. User-controlled link beneath the exempt ancestor MUST still be visited and rejected
    //    (proves traversal never aborts early at the exempt symlink's `!meta.is_dir()`).
    for through_user in [
        exempt_link.join("user_link"),
        exempt_link.join("user_link").join("child"),
        exempt_link.join("user_link").join("..").join("benign_dir"),
        exempt_link
            .join("existing_sub")
            .join("..")
            .join("user_link")
            .join("sub"),
        exempt_link
            .join("nonexistent")
            .join("..")
            .join("user_link")
            .join("sub"),
        exempt_link
            .join("plain_file.txt")
            .join("..")
            .join("user_link")
            .join("sub"),
    ] {
        assert!(
            matches!(
                reject_deepest_existing_ancestor_reparse_with(&through_user, &is_exempt),
                Err(PathGuardError::SymlinkComponent { .. })
            ),
            "expected SymlinkComponent under exempt ancestor for {through_user:?}"
        );
    }

    // 3. Parent traversal after missing segment or regular file beneath the exempt ancestor fails
    //    closed with ParentTraversalInRoot.
    for bad_parent in [
        exempt_link
            .join("nonexistent")
            .join("..")
            .join("benign_dir"),
        exempt_link
            .join("plain_file.txt")
            .join("..")
            .join("benign_dir"),
    ] {
        assert_eq!(
            reject_deepest_existing_ancestor_reparse_with(&bad_parent, &is_exempt),
            Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::ParentTraversalInRoot
            )),
            "expected ParentTraversalInRoot under exempt ancestor for {bad_parent:?}"
        );
    }

    // 4. Legitimate existing directory + `../benign_dir/new_child` beneath the exempt ancestor
    //    MUST succeed (proves exempt ancestor never poisons `missing_or_nondir`).
    assert_eq!(
        reject_deepest_existing_ancestor_reparse_with(
            &exempt_link
                .join("existing_sub")
                .join("..")
                .join("benign_dir")
                .join("new_child"),
            &is_exempt
        ),
        Ok(())
    );

    // 5. Walking `..` back over the exempt ancestor catches sibling user links lexically on all
    //    OSes and physically on POSIX where `symlink/..` resolves relative to the link target.
    assert!(matches!(
        reject_deepest_existing_ancestor_reparse_with(
            &exempt_link
                .join("..")
                .join("lexical_sibling_link")
                .join("sub"),
            &is_exempt
        ),
        Err(PathGuardError::SymlinkComponent { .. })
    ));
    #[cfg(unix)]
    assert!(matches!(
        reject_deepest_existing_ancestor_reparse_with(
            &exempt_link
                .join("..")
                .join("physical_sibling_link")
                .join("sub"),
            &is_exempt
        ),
        Err(PathGuardError::SymlinkComponent { .. })
    ));

    // 6. Broken/dangling or non-directory exempt links still fail closed with SymlinkComponent.
    #[cfg(unix)]
    {
        let dangling_exempt = base.join("dangling_exempt");
        let file_exempt = base.join("file_exempt");
        std::os::unix::fs::symlink(base.join("does_not_exist"), &dangling_exempt)
            .expect("create dangling exempt symlink");
        std::os::unix::fs::symlink(&plain_file, &file_exempt)
            .expect("create file-target exempt symlink");

        let exempt_broken = |p: &Path| {
            p == dangling_exempt.as_path()
                || p == file_exempt.as_path()
                || crate::path_guard::is_known_os_system_ancestor_symlink(p)
        };
        assert!(matches!(
            reject_deepest_existing_ancestor_reparse_with(
                &dangling_exempt.join("child"),
                &exempt_broken
            ),
            Err(PathGuardError::SymlinkComponent { .. })
        ));
        assert!(matches!(
            reject_deepest_existing_ancestor_reparse_with(
                &file_exempt.join("child"),
                &exempt_broken
            ),
            Err(PathGuardError::SymlinkComponent { .. })
        ));
        let _ = fs::remove_file(&dangling_exempt);
        let _ = fs::remove_file(&file_exempt);
    }

    remove_test_dir_link(&exempt_link);
    remove_test_dir_link(&lexical_sibling_link);
    remove_test_dir_link(&physical_sibling_link);
    remove_test_dir_link(&user_link);
    let _ = fs::remove_dir_all(&base);
}

#[test]
fn confined_root_rejects_regular_file_ancestor_and_direct_walker_rejects_drive_relative() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let base =
        std::env::temp_dir().join(format!("lmnk_pg_file_anc_{}_{nanos}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).expect("mkdir base");

    let regular_file = base.join("not_a_dir.txt");
    fs::write(&regular_file, b"plain").expect("write regular file");
    let nested_under_file: PathBuf = regular_file.join("nested_root");
    assert_eq!(
        validate_confined_relative_path(&nested_under_file, "spaces/root.lmnkl"),
        Err(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::FileDirectoryCollision
        ))
    );

    #[cfg(windows)]
    assert_eq!(
        reject_deepest_existing_ancestor_reparse(Path::new(r"C:rel_dir\sub")),
        Err(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::DriveRelativePath
        ))
    );

    let _ = fs::remove_dir_all(&base);
}
