// name: apps/liminika/cli/tests/common/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared test wiring helpers composing `liminika-runtime` + `liminika-platform-{fs,crypto,process}`
//! for full-stack integration and fault-injection tests.

use std::path::{Path, PathBuf};

use liminika_core::SectionInput;
use liminika_platform_crypto::{
    AuditedCryptoProvider, OsNonceSource, SigningKeyPair, validate_verifying_key_slice,
};
use liminika_platform_fs::{
    FsSlotStore, LocalFileIoError, read_bounded_file, read_confined_bounded_file,
    validate_confined_relative_path,
};
#[cfg(windows)]
use liminika_platform_process::WindowsSystem32AclEnforcer;
use liminika_runtime::{
    DormantSpaceState, HashAlgorithm, IntegrityError, IntegrityPolicy, KeyProvider,
    LMNKP_MAX_PACKAGE_BYTES, LmnkPackageError, LmnkPackageOwned, PersistenceMode, SealedStateStore,
    SpaceStateStore, StateIoError, StateLoadExpectation, StateStoreError, VerifyingPublicKey,
    WallClockSec, pack_lmnk_with_loader_and_port, seal_container_sections_with_port,
};

#[derive(Debug)]
pub struct TestSealedStore {
    root_dir: PathBuf,
    inner: SealedStateStore<FsSlotStore, AuditedCryptoProvider>,
}

impl TestSealedStore {
    pub fn new(root_dir: PathBuf, mode: PersistenceMode, policy: IntegrityPolicy) -> Self {
        let nonce_src = Box::new(OsNonceSource::new());
        #[cfg(windows)]
        let fs_store = FsSlotStore::new(
            root_dir.clone(),
            nonce_src,
            Box::new(WindowsSystem32AclEnforcer::new()),
        );
        #[cfg(not(windows))]
        let fs_store = FsSlotStore::new(root_dir.clone(), nonce_src);
        let inner = SealedStateStore::new(fs_store, AuditedCryptoProvider::new(), mode, policy);
        Self { root_dir, inner }
    }

    pub fn with_signing_key(mut self, signing_key: SigningKeyPair) -> Self {
        self.inner = self.inner.with_signing_key(Box::new(signing_key));
        self
    }

    pub fn save_state_file(
        &self,
        rel_path: &str,
        state: &DormantSpaceState,
    ) -> Result<PathBuf, StateIoError> {
        self.inner.save_state_slot(rel_path, state)?;
        let target = validate_confined_relative_path(&self.root_dir, rel_path)?;
        Ok(target)
    }

    pub fn load_state_file_for_space(
        &self,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<Option<DormantSpaceState>, StateIoError> {
        self.inner.load_state_slot_for_space(rel_path, expect)
    }
}

impl SpaceStateStore for TestSealedStore {
    fn mode(&self) -> PersistenceMode {
        self.inner.mode()
    }

    fn load_state(
        &self,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<Option<DormantSpaceState>, StateStoreError> {
        self.inner.load_state(rel_path, expect)
    }

    fn save_state(&self, rel_path: &str, state: &DormantSpaceState) -> Result<(), StateStoreError> {
        self.inner.save_state(rel_path, state)
    }
}

pub fn load_verifying_key_raw_file(path: &Path) -> Result<VerifyingPublicKey, IntegrityError> {
    let buf = read_bounded_file(path, 1024).map_err(|e| match e {
        LocalFileIoError::PathGuard(pg) => IntegrityError::PathGuard(pg),
        LocalFileIoError::LimitExceeded => IntegrityError::InvalidKey,
        LocalFileIoError::NonceFailed => IntegrityError::RngFailed,
        LocalFileIoError::AlreadyExists | LocalFileIoError::Acl(_) => {
            IntegrityError::Io(std::io::ErrorKind::PermissionDenied)
        }
        LocalFileIoError::Io { kind } => IntegrityError::Io(kind),
        _ => IntegrityError::Io(std::io::ErrorKind::Other),
    })?;
    validate_verifying_key_slice(&buf)
}

pub fn pack_lmnk_to_lmnkp(
    spec_src: &str,
    asset_root: Option<&Path>,
    detach_local: bool,
    hash_algo: HashAlgorithm,
    signing_key: Option<&SigningKeyPair>,
) -> Result<Vec<u8>, LmnkPackageError> {
    let kp: Option<&dyn KeyProvider> = signing_key.map(|k| k as &dyn KeyProvider);
    pack_lmnk_with_loader_and_port(
        spec_src,
        detach_local,
        hash_algo,
        &AuditedCryptoProvider,
        kp,
        |res_name, res_path, remaining_budget| {
            let root = asset_root.ok_or_else(|| {
                LmnkPackageError::Io(format!(
                    "resource '{res_name}' requires asset_root directory to read '{res_path}'"
                ))
            })?;
            match read_confined_bounded_file(root, res_path, remaining_budget as u64) {
                Ok(Some((_, raw_bytes))) => Ok(raw_bytes),
                Ok(None) => Err(LmnkPackageError::Io(format!(
                    "cannot open resource '{res_name}' at '{res_path}': not found"
                ))),
                Err(LocalFileIoError::PathGuard(pg)) => Err(LmnkPackageError::from(pg)),
                Err(LocalFileIoError::LimitExceeded) => {
                    Err(LmnkPackageError::LimitExceeded(format!(
                        "resource '{res_name}' exceeds remaining package byte cap ({remaining_budget} B)"
                    )))
                }
                Err(err) => Err(LmnkPackageError::Io(format!(
                    "cannot read resource '{res_name}' at '{res_path}': {err}"
                ))),
            }
        },
    )
}

pub fn load_lmnkp_from_path(path: &Path) -> Result<LmnkPackageOwned, LmnkPackageError> {
    let buf = read_bounded_file(path, LMNKP_MAX_PACKAGE_BYTES as u64).map_err(|err| match err {
        LocalFileIoError::PathGuard(pg) => LmnkPackageError::from(pg),
        LocalFileIoError::LimitExceeded => LmnkPackageError::LimitExceeded(format!(
            "file '{}' exceeds ceiling ({LMNKP_MAX_PACKAGE_BYTES} B)",
            path.display()
        )),
        other => LmnkPackageError::Io(other.to_string()),
    })?;
    LmnkPackageOwned::from_bytes(buf)
}

pub fn seal_container_sections(
    container_flags: u32,
    topology_crc32: u32,
    timestamp: WallClockSec,
    sections: &[SectionInput<'_>],
    signing_key: Option<&SigningKeyPair>,
) -> Result<Vec<u8>, IntegrityError> {
    seal_container_sections_with_hash(
        HashAlgorithm::default(),
        container_flags,
        topology_crc32,
        timestamp,
        sections,
        signing_key,
    )
}

pub fn seal_container_sections_with_hash(
    algo: HashAlgorithm,
    container_flags: u32,
    topology_crc32: u32,
    timestamp: WallClockSec,
    sections: &[SectionInput<'_>],
    signing_key: Option<&SigningKeyPair>,
) -> Result<Vec<u8>, IntegrityError> {
    let kp: Option<&dyn KeyProvider> = signing_key.map(|k| k as &dyn KeyProvider);
    seal_container_sections_with_port(
        algo,
        container_flags,
        topology_crc32,
        timestamp,
        sections,
        &AuditedCryptoProvider,
        kp,
    )
}

#[used]
static _ANCHOR_NEW_STORE: fn(PathBuf, PersistenceMode, IntegrityPolicy) -> TestSealedStore =
    TestSealedStore::new;
#[used]
static _ANCHOR_WITH_KEY: fn(TestSealedStore, SigningKeyPair) -> TestSealedStore =
    TestSealedStore::with_signing_key;
#[used]
static _ANCHOR_SAVE: fn(
    &TestSealedStore,
    &str,
    &DormantSpaceState,
) -> Result<PathBuf, StateIoError> = TestSealedStore::save_state_file;
#[used]
static _ANCHOR_LOAD: fn(
    &TestSealedStore,
    &str,
    StateLoadExpectation,
) -> Result<Option<DormantSpaceState>, StateIoError> = TestSealedStore::load_state_file_for_space;
#[used]
static _ANCHOR_LOAD_VK: fn(&Path) -> Result<VerifyingPublicKey, IntegrityError> =
    load_verifying_key_raw_file;
type PackLmnkFn = fn(
    &str,
    Option<&Path>,
    bool,
    HashAlgorithm,
    Option<&SigningKeyPair>,
) -> Result<Vec<u8>, LmnkPackageError>;
type SealSectionsFn = fn(
    u32,
    u32,
    WallClockSec,
    &[SectionInput<'_>],
    Option<&SigningKeyPair>,
) -> Result<Vec<u8>, IntegrityError>;
type SealSectionsHashFn = fn(
    HashAlgorithm,
    u32,
    u32,
    WallClockSec,
    &[SectionInput<'_>],
    Option<&SigningKeyPair>,
) -> Result<Vec<u8>, IntegrityError>;

#[used]
static _ANCHOR_PACK: PackLmnkFn = pack_lmnk_to_lmnkp;
#[used]
static _ANCHOR_LOAD_PKG: fn(&Path) -> Result<LmnkPackageOwned, LmnkPackageError> =
    load_lmnkp_from_path;
#[used]
static _ANCHOR_SEAL: SealSectionsFn = seal_container_sections;
#[used]
static _ANCHOR_SEAL_HASH: SealSectionsHashFn = seal_container_sections_with_hash;
