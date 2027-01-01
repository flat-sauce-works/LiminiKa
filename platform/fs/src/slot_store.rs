// name: platform/fs/src/slot_store.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Physical [`FsSlotStore`] realization of [`liminika_codec::RawSlotStore`] and
//! [`liminika_codec::LocalBlobStore`] (`0` direct `std::fs` / `std::os` imports; delegates all
//! physical filesystem syscalls to [`crate::fs_io`]).

use std::fmt;
use std::path::{Path, PathBuf};

#[cfg(windows)]
use liminika_codec::FileAclEnforcer;
use liminika_codec::{
    LocalBlobStore, RawSlotStore, StorageError, TempNonceSource, ValidatedRelKey,
};

use crate::fs_io::{
    delete_confined_slot_file, quarantine_corrupt_confined_key, read_confined_slot_file,
    sweep_orphan_temps_in_confined_dir, write_confined_slot_file,
};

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
        rel_key: &ValidatedRelKey,
        max_bytes: u64,
    ) -> Result<Option<Vec<u8>>, StorageError> {
        read_confined_slot_file(
            &self.root_dir,
            rel_key,
            max_bytes,
            #[cfg(windows)]
            self.acl_enforcer.as_ref(),
        )
    }

    fn write_confined_slot_atomic(
        &self,
        rel_key: &ValidatedRelKey,
        bytes: &[u8],
    ) -> Result<(), StorageError> {
        write_confined_slot_file(
            &self.root_dir,
            rel_key,
            bytes,
            true,
            self.nonce_source.as_ref(),
            #[cfg(windows)]
            self.acl_enforcer.as_ref(),
        )
    }

    fn write_confined_slot_create_new(
        &self,
        rel_key: &ValidatedRelKey,
        bytes: &[u8],
    ) -> Result<(), StorageError> {
        write_confined_slot_file(
            &self.root_dir,
            rel_key,
            bytes,
            false,
            self.nonce_source.as_ref(),
            #[cfg(windows)]
            self.acl_enforcer.as_ref(),
        )
    }

    fn quarantine_corrupt(&self, rel_key: &ValidatedRelKey) {
        quarantine_corrupt_confined_key(&self.root_dir, rel_key);
    }

    fn delete_slot(&self, rel_key: &ValidatedRelKey) -> Result<(), StorageError> {
        delete_confined_slot_file(&self.root_dir, rel_key)
    }

    fn sweep_orphan_temps(&self, rel_key: &ValidatedRelKey) -> Result<usize, StorageError> {
        sweep_orphan_temps_in_confined_dir(&self.root_dir, rel_key)
    }
}

impl LocalBlobStore for FsSlotStore {
    fn put_blob(&self, key: &ValidatedRelKey, bytes: &[u8]) -> Result<(), StorageError> {
        self.write_confined_slot_atomic(key, bytes)
    }

    fn get_blob(
        &self,
        key: &ValidatedRelKey,
        max_bytes: u64,
    ) -> Result<Option<Vec<u8>>, StorageError> {
        self.read_confined_slot(key, max_bytes)
    }

    fn delete_blob(&self, key: &ValidatedRelKey) -> Result<(), StorageError> {
        self.delete_slot(key)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    #[cfg(windows)]
    use std::sync::atomic::{AtomicUsize, Ordering as AtomOrd};

    use super::*;
    #[cfg(windows)]
    use liminika_codec::AclEnforceError;
    use liminika_codec::{CounterNonceSource, MemorySlotStore};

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

    fn rk(raw: &str) -> ValidatedRelKey {
        ValidatedRelKey::parse(raw).expect("valid test rel key")
    }

    fn assert_raw_slot_store_contract(store: &dyn RawSlotStore) {
        assert!(ValidatedRelKey::parse("../escape.lmnkl").is_err());
        let excl = rk("spaces/exclusive.a.lmnkl");
        store
            .write_confined_slot_create_new(&excl, b"first-only")
            .expect("create_new first");
        assert_eq!(
            store.write_confined_slot_create_new(&excl, b"clobber"),
            Err(StorageError::AlreadyExists)
        );
        assert_eq!(
            store.read_confined_slot(&excl, 64).unwrap(),
            Some(b"first-only".to_vec())
        );
        store.delete_slot(&excl).expect("cleanup exclusive");
        assert_eq!(
            store
                .read_confined_slot(&rk("spaces/missing.lmnkl"), 64)
                .unwrap(),
            None
        );
        let slot = rk("spaces/slot.lmnkl");
        store
            .write_confined_slot_atomic(&slot, b"payload-first")
            .expect("write first");
        assert_eq!(
            store.read_confined_slot(&slot, 64).unwrap(),
            Some(b"payload-first".to_vec())
        );
        store
            .write_confined_slot_atomic(&slot, b"payload-second-longer")
            .expect("overwrite second");
        assert_eq!(
            store.read_confined_slot(&slot, 64).unwrap(),
            Some(b"payload-second-longer".to_vec())
        );
        assert!(matches!(
            store.read_confined_slot(&slot, 4),
            Err(StorageError::LimitExceeded)
        ));
        store.quarantine_corrupt(&slot);
        assert_eq!(store.read_confined_slot(&slot, 64).unwrap(), None);

        // delete_slot: removes existing slot and is idempotent on missing slot.
        let ephem = rk("spaces/ephemeral.lmnkl");
        store
            .write_confined_slot_atomic(&ephem, b"erase-me")
            .expect("write before delete");
        assert_eq!(
            store.read_confined_slot(&ephem, 64).unwrap(),
            Some(b"erase-me".to_vec())
        );
        store.delete_slot(&ephem).expect("delete existing slot");
        assert_eq!(store.read_confined_slot(&ephem, 64).unwrap(), None);
        store
            .delete_slot(&ephem)
            .expect("idempotent delete on missing slot");

        // Cross-OS case-folding, intermediate directory, file/dir, and Unicode NFD/NFC collisions
        // fail closed identically on MemorySlotStore and FsSlotStore with zero raw path leakage.
        let exact_case = rk("zones/ConfinedSpace.lmnkl");
        store
            .write_confined_slot_atomic(&exact_case, b"secret-slot")
            .expect("write exact-case slot");
        for bad_unicode in ["zones/caf\u{00E9}.lmnkl", "zones/cafe\u{0301}.lmnkl"] {
            assert!(ValidatedRelKey::parse(bad_unicode).is_err());
        }
        for bad_case in [
            "zones/confinedspace.lmnkl",
            "Zones/Other.lmnkl",
            "zones",
            "zones/ConfinedSpace.lmnkl/child.lmnkl",
        ] {
            let bad_key = rk(bad_case);
            let w_err = store
                .write_confined_slot_atomic(&bad_key, b"collide")
                .expect_err("collision write must fail closed");
            assert!(matches!(w_err, StorageError::PathGuard(_)));
            let w_msg = format!("{w_err} | {w_err:?}");
            assert!(!w_msg.contains("ConfinedSpace") && !w_msg.contains("zones"));

            let r_err = store
                .read_confined_slot(&bad_key, 64)
                .expect_err("collision read must fail closed");
            assert!(matches!(r_err, StorageError::PathGuard(_)));

            let d_err = store
                .delete_slot(&bad_key)
                .expect_err("collision delete must fail closed");
            assert!(matches!(d_err, StorageError::PathGuard(_)));
        }
        store
            .delete_slot(&exact_case)
            .expect("exact-case delete succeeds");

        // sweep_orphan_temps: removes strictly matching `.tmp.*` / `.tmp` siblings while leaving
        // sibling spaces sharing a bare prefix (`alpha_2`, `alpha_backup`) completely untouched.
        let tmp_a = rk("sweep/.alpha.a.lmnkl.tmp.0.00112233");
        let tmp_legacy = rk("sweep/alpha.a.lmnkl.tmp");
        let keep_1 = rk("sweep/.alpha_2.a.lmnkl.tmp.0.44556677");
        let keep_2 = rk("sweep/.alpha_backup.a.lmnkl.tmp.0.8899aabb");
        store
            .write_confined_slot_atomic(&tmp_a, b"tmp-a")
            .expect("seed orphan a");
        store
            .write_confined_slot_atomic(&tmp_legacy, b"legacy-tmp")
            .expect("seed legacy orphan");
        store
            .write_confined_slot_atomic(&keep_1, b"keep-1")
            .expect("seed sibling alpha_2");
        store
            .write_confined_slot_atomic(&keep_2, b"keep-2")
            .expect("seed sibling alpha_backup");
        assert_eq!(
            store
                .sweep_orphan_temps(&rk("sweep/alpha.a.lmnkl"))
                .unwrap(),
            2
        );
        assert_eq!(store.read_confined_slot(&tmp_a, 64).unwrap(), None);
        assert_eq!(store.read_confined_slot(&tmp_legacy, 64).unwrap(), None);
        assert_eq!(
            store.read_confined_slot(&keep_1, 64).unwrap(),
            Some(b"keep-1".to_vec())
        );
        assert_eq!(
            store.read_confined_slot(&keep_2, 64).unwrap(),
            Some(b"keep-2".to_vec())
        );
        store.delete_slot(&keep_1).unwrap();
        store.delete_slot(&keep_2).unwrap();
    }

    fn assert_local_blob_store_contract(store: &dyn LocalBlobStore) {
        assert!(ValidatedRelKey::parse("../escape.blob").is_err());
        assert_eq!(
            store.get_blob(&rk("replay/missing.lmsr"), 64).unwrap(),
            None
        );
        let snap0 = rk("replay/snap0.lmsr");
        store.put_blob(&snap0, b"sealed-l2-blob").expect("put_blob");
        assert_eq!(
            store.get_blob(&snap0, 64).unwrap(),
            Some(b"sealed-l2-blob".to_vec())
        );
        assert_eq!(store.get_blob(&snap0, 4), Err(StorageError::LimitExceeded));
        store.delete_blob(&snap0).expect("delete_blob");
        assert_eq!(store.get_blob(&snap0, 64).unwrap(), None);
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

        // Positive/negative owner-only ACL enforcement on FsSlotStore::read_confined_slot.
        let acl_slot = rk("acl/slot.a.lmnkl");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            fs_store
                .write_confined_slot_atomic(&acl_slot, b"secret-slot")
                .expect("write 0o600 slot");
            assert_eq!(
                fs_store
                    .read_confined_slot(&acl_slot, 64)
                    .expect("0o600 read succeeds"),
                Some(b"secret-slot".to_vec())
            );
            let slot_path = dir.join(acl_slot.to_os_rel_path());
            fs::set_permissions(&slot_path, fs::Permissions::from_mode(0o644))
                .expect("chmod 0o644");
            assert_eq!(
                fs_store.read_confined_slot(&acl_slot, 64).unwrap_err(),
                StorageError::Acl(liminika_codec::AclEnforceError::VerificationFailed)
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
                .write_confined_slot_atomic(&acl_slot, b"secret-slot")
                .expect("write slot");
            assert_eq!(
                rejecting_store
                    .read_confined_slot(&acl_slot, 64)
                    .unwrap_err(),
                StorageError::Acl(AclEnforceError::VerificationFailed)
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
