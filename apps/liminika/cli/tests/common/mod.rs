// name: apps/liminika/cli/tests/common/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared test wiring helpers composing `liminika-runtime` + `liminika-platform-{fs,crypto,process}`
//! for full-stack integration and fault-injection tests over real XChaCha20-Poly1305 Per-File
//! Slot Seal.

use std::path::{Path, PathBuf};

use liminika_core::SectionInput;
use liminika_platform_crypto::{
    AuditedCryptoProvider, OsNonceSource, SigningKeyPair, validate_verifying_key_slice,
};
use liminika_platform_fs::{
    FsSlotStore, derive_physical_slot_paths, read_bounded_file, read_confined_bounded_file,
    validate_confined_relative_path,
};
#[cfg(windows)]
use liminika_platform_process::WindowsSystem32AclEnforcer;
use liminika_runtime::{
    DormantSpaceState, HashAlgorithm, HumanExportWitness, IntegrityError, IntegrityFailureKind,
    IntegrityPolicy, LMNKP_MAX_PACKAGE_BYTES, LmnkPackageError, LmnkPackageOwned, PersistenceMode,
    SaveReceipt, SealedExportLease, SealedSlotPipeline, SigningKeyPort, SlotHealth, SlotId,
    SlotKek, SlotKeyRing, SlotSealError, SpaceBindingSpec, SpaceStateStore, StateLoadExpectation,
    StateStoreError, StorageError, VerifyingPublicKey, WallClockSec,
    pack_lmnk_with_loader_and_port, seal_container_sections_with_port,
};

#[derive(Debug)]
pub struct TestSealedStore {
    root_dir: PathBuf,
    inner: SealedSlotPipeline<FsSlotStore, AuditedCryptoProvider, OsNonceSource>,
}

impl TestSealedStore {
    pub fn new(root_dir: PathBuf, mode: PersistenceMode, policy: IntegrityPolicy) -> Self {
        let mut p_raw = [0xA1u8; 32];
        let mut r_raw = [0xB2u8; 32];
        let primary = SlotKek::from_bytes_zeroizing(&mut p_raw).expect("test primary KEK");
        let recovery = SlotKek::from_bytes_zeroizing(&mut r_raw).expect("test recovery KEK");
        let ring = SlotKeyRing::new(primary, Some(recovery)).expect("test keyring");
        Self::with_keyring(root_dir, mode, policy, ring)
    }

    pub fn with_keyring(
        root_dir: PathBuf,
        mode: PersistenceMode,
        policy: IntegrityPolicy,
        ring: SlotKeyRing,
    ) -> Self {
        let nonce_src = Box::new(OsNonceSource::new());
        #[cfg(windows)]
        let fs_store = FsSlotStore::new(
            root_dir.clone(),
            nonce_src,
            Box::new(WindowsSystem32AclEnforcer::new()),
        );
        #[cfg(not(windows))]
        let fs_store = FsSlotStore::new(root_dir.clone(), nonce_src);
        let inner = SealedSlotPipeline::new(
            fs_store,
            AuditedCryptoProvider::new(),
            OsNonceSource::new(),
            Box::new(ring),
            mode,
            policy,
        );
        Self { root_dir, inner }
    }

    pub fn with_signing_key(mut self, signing_key: SigningKeyPair) -> Self {
        self.inner = self.inner.with_signing_key(Box::new(signing_key));
        self
    }

    pub fn save_state_file(
        &self,
        rel_path: &str,
        space_binding_blake3: [u8; 32],
        state: &DormantSpaceState,
    ) -> Result<(PathBuf, SaveReceipt), SlotSealError> {
        let receipt = self.inner.save(rel_path, space_binding_blake3, state)?;
        let (path_a, path_b) = derive_physical_slot_paths(rel_path)?;
        let phys = match receipt.slot {
            SlotId::SlotA => path_a,
            SlotId::SlotB => path_b,
            SlotId::Export => return Err(SlotSealError::MalformedEnvelope),
        };
        let target = validate_confined_relative_path(&self.root_dir, &phys)?;
        Ok((target, receipt))
    }

    pub fn load_state_file_for_space(
        &self,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<Option<(DormantSpaceState, SlotHealth)>, SlotSealError> {
        self.inner.load_with_health(rel_path, expect)
    }

    pub fn heal_degraded_slot(
        &self,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<SaveReceipt, SlotSealError> {
        self.inner.heal_degraded_slot(rel_path, expect)
    }

    pub fn quarantine_corrupt_slot(
        &self,
        rel_path: &str,
        slot: SlotId,
    ) -> Result<(), SlotSealError> {
        self.inner.quarantine_corrupt_slot(rel_path, slot)
    }

    pub fn export_sealed_capsule(
        &self,
        witness: HumanExportWitness,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<SealedExportLease, SlotSealError> {
        self.inner.export_sealed_capsule(witness, rel_path, expect)
    }

    pub fn import_sealed_export(
        &self,
        rel_path: &str,
        capsule_bytes: &[u8],
        expect: StateLoadExpectation,
    ) -> Result<SaveReceipt, SlotSealError> {
        self.inner
            .import_sealed_export(rel_path, capsule_bytes, expect)
    }

    pub fn persistent_release_space(&self, rel_path: &str) -> Result<(), SlotSealError> {
        self.inner.persistent_release_space(rel_path)
    }
}

impl SpaceStateStore for TestSealedStore {
    fn mode(&self) -> PersistenceMode {
        self.inner.mode()
    }

    fn compute_space_binding(&self, spec: SpaceBindingSpec<'_>) -> [u8; 32] {
        self.inner.compute_space_binding(spec)
    }

    fn load_state(
        &self,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<Option<DormantSpaceState>, StateStoreError> {
        self.inner.load_state(rel_path, expect)
    }

    fn save_state(
        &self,
        rel_path: &str,
        space_binding_blake3: [u8; 32],
        state: &DormantSpaceState,
    ) -> Result<(), StateStoreError> {
        self.inner.save_state(rel_path, space_binding_blake3, state)
    }

    fn delete_state(&self, rel_path: &str) -> Result<(), StateStoreError> {
        self.inner.delete_state(rel_path)
    }
}

pub fn load_verifying_key_raw_file(path: &Path) -> Result<VerifyingPublicKey, IntegrityError> {
    let buf = read_bounded_file(path, 1024).map_err(|e| match e {
        StorageError::PathGuard(pg) => IntegrityError::PathGuard(pg),
        StorageError::LimitExceeded => IntegrityError::InvalidKey,
        StorageError::IntegrityUndefined(IntegrityFailureKind::RngFailed) => {
            IntegrityError::RngFailed
        }
        StorageError::AlreadyExists => IntegrityError::Io(std::io::ErrorKind::PermissionDenied),
        StorageError::Acl(e) => IntegrityError::Acl(e),
        StorageError::TransientIo(kind) => IntegrityError::Io(kind),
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
    let kp: Option<&dyn SigningKeyPort> = signing_key.map(|k| k as &dyn SigningKeyPort);
    pack_lmnk_with_loader_and_port(
        spec_src,
        detach_local,
        hash_algo,
        &AuditedCryptoProvider,
        kp,
        |_res_name, res_path, remaining_budget| {
            let root = asset_root.ok_or(LmnkPackageError::Io)?;
            match read_confined_bounded_file(root, res_path, remaining_budget as u64) {
                Ok(Some((_, raw_bytes))) => Ok(raw_bytes),
                Ok(None) => Err(LmnkPackageError::Io),
                Err(StorageError::PathGuard(pg)) => Err(LmnkPackageError::from(pg)),
                Err(StorageError::LimitExceeded) => Err(LmnkPackageError::LimitExceeded),
                Err(_) => Err(LmnkPackageError::Io),
            }
        },
    )
}

pub fn load_lmnkp_from_path(path: &Path) -> Result<LmnkPackageOwned, LmnkPackageError> {
    let buf = read_bounded_file(path, LMNKP_MAX_PACKAGE_BYTES as u64).map_err(|err| match err {
        StorageError::PathGuard(pg) => LmnkPackageError::from(pg),
        StorageError::LimitExceeded => LmnkPackageError::LimitExceeded,
        _ => LmnkPackageError::Io,
    })?;
    LmnkPackageOwned::from_bytes(buf)
}

pub fn seal_container_sections(
    profile_kind: u16,
    container_flags: u32,
    topology_crc32: u32,
    timestamp: WallClockSec,
    sections: &[SectionInput<'_>],
    signing_key: Option<&SigningKeyPair>,
) -> Result<Vec<u8>, IntegrityError> {
    let kp: Option<&dyn SigningKeyPort> = signing_key.map(|k| k as &dyn SigningKeyPort);
    seal_container_sections_with_port(
        profile_kind,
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
type SaveStateFn = fn(
    &TestSealedStore,
    &str,
    [u8; 32],
    &DormantSpaceState,
) -> Result<(PathBuf, SaveReceipt), SlotSealError>;
type LoadStateFn = fn(
    &TestSealedStore,
    &str,
    StateLoadExpectation,
) -> Result<Option<(DormantSpaceState, SlotHealth)>, SlotSealError>;

#[used]
static _ANCHOR_SAVE: SaveStateFn = TestSealedStore::save_state_file;
#[used]
static _ANCHOR_LOAD: LoadStateFn = TestSealedStore::load_state_file_for_space;
#[used]
static _ANCHOR_HEAL: fn(
    &TestSealedStore,
    &str,
    StateLoadExpectation,
) -> Result<SaveReceipt, SlotSealError> = TestSealedStore::heal_degraded_slot;
#[used]
static _ANCHOR_QUARANTINE: fn(&TestSealedStore, &str, SlotId) -> Result<(), SlotSealError> =
    TestSealedStore::quarantine_corrupt_slot;
#[used]
static _ANCHOR_EXPORT: fn(
    &TestSealedStore,
    HumanExportWitness,
    &str,
    StateLoadExpectation,
) -> Result<SealedExportLease, SlotSealError> = TestSealedStore::export_sealed_capsule;
#[used]
static _ANCHOR_IMPORT: fn(
    &TestSealedStore,
    &str,
    &[u8],
    StateLoadExpectation,
) -> Result<SaveReceipt, SlotSealError> = TestSealedStore::import_sealed_export;
#[used]
static _ANCHOR_RELEASE: fn(&TestSealedStore, &str) -> Result<(), SlotSealError> =
    TestSealedStore::persistent_release_space;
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
    u16,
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
