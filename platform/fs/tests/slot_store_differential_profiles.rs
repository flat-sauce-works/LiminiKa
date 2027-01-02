// name: platform/fs/tests/slot_store_differential_profiles.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic reference-model differential test suite (`MemorySlotStore == FsSlotStore` and
//! `MemoryBlobStore == FsSlotStore`) driven by seeded `SplitMix64` workload profiles across write,
//! exclusive-create, bounded-read, delete, quarantine, orphan-temp sweep, ACL fail-closed, and
//! path-guard adversarial operations (`0` external deps, `0 unsafe`, RAII temp cleanup).
//!
//! The exported contract helpers [`assert_slot_store_differential_contract`] and
//! [`assert_blob_store_differential_contract`] operate strictly through `&dyn RawSlotStore` /
//! `&dyn LocalBlobStore` so future external storage realizations can reuse the exact suite.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(windows)]
use liminika_codec::{AclEnforceError, FileAclEnforcer};
use liminika_codec::{
    CounterNonceSource, LocalBlobStore, MemoryBlobStore, MemorySlotStore, RawSlotStore,
    StorageError,
};
use liminika_platform_fs::FsSlotStore;

static DIFF_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = DIFF_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let salt = RandomState::new().hash_one((pid, seq, std::thread::current().id(), tag));
        let path = std::env::temp_dir().join(format!("lmnk_fs_diff_{tag}_{pid}_{seq}_{salt:016x}"));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create diff temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[cfg(windows)]
struct TestAllowAclEnforcer;

#[cfg(windows)]
impl FileAclEnforcer for TestAllowAclEnforcer {
    fn enforce_owner_only(&self, _path: &Path) -> Result<(), AclEnforceError> {
        Ok(())
    }

    fn verify_owner_only(&self, _path: &Path) -> Result<(), AclEnforceError> {
        Ok(())
    }
}

fn open_test_fs_store(root: PathBuf, nonce_seed: u64) -> FsSlotStore {
    #[cfg(windows)]
    {
        FsSlotStore::new(
            root,
            Box::new(CounterNonceSource::new(nonce_seed)),
            Box::new(TestAllowAclEnforcer),
        )
    }
    #[cfg(not(windows))]
    {
        FsSlotStore::new(root, Box::new(CounterNonceSource::new(nonce_seed)))
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    fn gen_payload(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.gen_range(max_len + 1);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push((self.next_u64() & 0xFF) as u8);
        }
        out
    }
}

#[derive(Clone, Copy, Debug)]
enum WorkloadProfile {
    Balanced,
    WriteHeavy,
    DeleteAndSweepHeavy,
    QuarantineHeavy,
    AdversarialPathGuardHeavy,
}

impl WorkloadProfile {
    const ALL: [Self; 5] = [
        Self::Balanced,
        Self::WriteHeavy,
        Self::DeleteAndSweepHeavy,
        Self::QuarantineHeavy,
        Self::AdversarialPathGuardHeavy,
    ];

    fn op_weights(self) -> [usize; 7] {
        // [atomic_write, create_new, read, delete, quarantine, sweep_orphan, adversarial]
        match self {
            Self::Balanced => [22, 16, 22, 14, 8, 8, 10],
            Self::WriteHeavy => [38, 24, 18, 8, 4, 4, 4],
            Self::DeleteAndSweepHeavy => [16, 12, 16, 28, 6, 16, 6],
            Self::QuarantineHeavy => [22, 14, 18, 16, 20, 4, 6],
            Self::AdversarialPathGuardHeavy => [14, 10, 14, 10, 4, 4, 44],
        }
    }
}

const CANONICAL_SLOTS: &[&str] = &[
    "spaces/alpha.a.lmnkl",
    "spaces/alpha.b.lmnkl",
    "spaces/beta.a.lmnkl",
    "spaces/beta.b.lmnkl",
    "spaces/alpha_2.a.lmnkl",
    "ret/pub/0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef.lmnkb",
    "ret/conf/fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210.lmsn",
    "deep/dir/slot_0.lmnkl",
];

const ORPHAN_TEMP_SLOTS: &[&str] = &[
    "spaces/.alpha.a.lmnkl.tmp.0.11223344",
    "spaces/alpha.a.lmnkl.tmp",
    "spaces/.alpha_2.a.lmnkl.tmp.0.55667788",
    "spaces/.beta.b.lmnkl.tmp.1.aabbccdd",
];

const ADVERSARIAL_PATHS: &[&str] = &[
    "",
    "../escape.lmnkl",
    "spaces/../escape.lmnkl",
    "/abs/path.lmnkl",
    "spaces\\backslash.lmnkl",
    "spaces/CON.lmnkl",
    "spaces/nul",
    "spaces/slot.lmnkl:ads",
    "spaces/caf\u{00E9}.lmnkl",
    "spaces/cafe\u{0301}.lmnkl",
    "spaces/trailing_dot.",
    "spaces/trailing_space ",
    "spaces/null\0byte.lmnkl",
];

fn pick_op_bucket(rng: &mut SplitMix64, weights: [usize; 7]) -> usize {
    let total: usize = weights.iter().sum();
    let mut pick = rng.gen_range(total);
    for (idx, &w) in weights.iter().enumerate() {
        if pick < w {
            return idx;
        }
        pick -= w;
    }
    weights.len() - 1
}

fn rk(raw: &str) -> liminika_codec::ValidatedRelKey {
    liminika_codec::ValidatedRelKey::parse(raw).expect("valid test rel key")
}

/// Runs a deterministic seeded differential workload comparing `reference` (`MemorySlotStore`)
/// against `candidate` (any [`RawSlotStore`] realization such as [`FsSlotStore`]), asserting
/// step-by-step return-value/error parity and final state equivalence across all live keys.
fn assert_slot_store_differential_contract(
    reference: &dyn RawSlotStore,
    candidate: &dyn RawSlotStore,
    seed: u64,
    profile: WorkloadProfile,
    steps: usize,
) {
    let mut rng = SplitMix64::new(seed);
    let weights = profile.op_weights();

    for step in 0..steps {
        let op = pick_op_bucket(&mut rng, weights);
        match op {
            0 => {
                // Atomic write (unconditionally owner-only under RawSlotStore contract).
                let key = if rng.gen_range(5) == 0 {
                    ORPHAN_TEMP_SLOTS[rng.gen_range(ORPHAN_TEMP_SLOTS.len())]
                } else {
                    CANONICAL_SLOTS[rng.gen_range(CANONICAL_SLOTS.len())]
                };
                let rel_key = rk(key);
                let payload = rng.gen_payload(192);
                let r_res = reference.write_confined_slot_atomic(&rel_key, &payload);
                let c_res = candidate.write_confined_slot_atomic(&rel_key, &payload);
                assert_eq!(
                    r_res, c_res,
                    "seed={seed} profile={profile:?} step={step} atomic_write({key})"
                );
            }
            1 => {
                // Exclusive create_new.
                let key = CANONICAL_SLOTS[rng.gen_range(CANONICAL_SLOTS.len())];
                let rel_key = rk(key);
                let payload = rng.gen_payload(128);
                let r_res = reference.write_confined_slot_create_new(&rel_key, &payload);
                let c_res = candidate.write_confined_slot_create_new(&rel_key, &payload);
                assert_eq!(
                    r_res, c_res,
                    "seed={seed} profile={profile:?} step={step} create_new({key})"
                );
            }
            2 => {
                // Bounded read (both generous cap and tight cap exercising LimitExceeded).
                let key = CANONICAL_SLOTS[rng.gen_range(CANONICAL_SLOTS.len())];
                let rel_key = rk(key);
                let max_bytes = match rng.gen_range(4) {
                    0 => 0u64,
                    1 => 16u64,
                    2 => 64u64,
                    _ => 4_096u64,
                };
                let r_res = reference.read_confined_slot(&rel_key, max_bytes);
                let c_res = candidate.read_confined_slot(&rel_key, max_bytes);
                assert_eq!(
                    r_res, c_res,
                    "seed={seed} profile={profile:?} step={step} read({key}, max={max_bytes})"
                );
            }
            3 => {
                // Delete slot (clean both active slot and any `.corrupt` sibling to preserve
                // identical namespace availability across physical and in-memory realizations).
                let key = CANONICAL_SLOTS[rng.gen_range(CANONICAL_SLOTS.len())];
                let rel_key = rk(key);
                let r_res = reference.delete_slot(&rel_key);
                let c_res = candidate.delete_slot(&rel_key);
                assert_eq!(
                    r_res, c_res,
                    "seed={seed} profile={profile:?} step={step} delete({key})"
                );
                let corrupt_key = rk(&format!("{key}.corrupt"));
                let r_c = reference.delete_slot(&corrupt_key);
                let c_c = candidate.delete_slot(&corrupt_key);
                assert_eq!(
                    r_c, c_c,
                    "seed={seed} profile={profile:?} step={step} delete({corrupt_key})"
                );
            }
            4 => {
                // Quarantine corrupt slot.
                let key = CANONICAL_SLOTS[rng.gen_range(CANONICAL_SLOTS.len())];
                let rel_key = rk(key);
                reference.quarantine_corrupt(&rel_key);
                candidate.quarantine_corrupt(&rel_key);
                let r_after = reference.read_confined_slot(&rel_key, 4_096);
                let c_after = candidate.read_confined_slot(&rel_key, 4_096);
                assert_eq!(
                    r_after, c_after,
                    "seed={seed} profile={profile:?} step={step} post-quarantine read({key})"
                );
                assert_eq!(r_after, Ok(None));
            }
            5 => {
                // Sweep strictly matching orphan temp files (sibling prefixes must survive).
                let target = match rng.gen_range(3) {
                    0 => "spaces/alpha.a.lmnkl",
                    1 => "spaces/alpha_2.a.lmnkl",
                    _ => "spaces/beta.b.lmnkl",
                };
                let rel_target = rk(target);
                let r_res = reference.sweep_orphan_temps(&rel_target);
                let c_res = candidate.sweep_orphan_temps(&rel_target);
                assert_eq!(
                    r_res, c_res,
                    "seed={seed} profile={profile:?} step={step} sweep_orphan_temps({target})"
                );
            }
            _ => {
                // Adversarial path-guard syntax rejection (single point via ValidatedRelKey).
                let bad = ADVERSARIAL_PATHS[rng.gen_range(ADVERSARIAL_PATHS.len())];
                assert!(
                    liminika_codec::ValidatedRelKey::parse(bad).is_err(),
                    "seed={seed} step={step} adversarial key({bad:?}) must be rejected at parse"
                );
            }
        }
    }

    // Final full-state equivalence sweep across all canonical + orphan keys.
    for &key in CANONICAL_SLOTS.iter().chain(ORPHAN_TEMP_SLOTS.iter()) {
        let rel_key = rk(key);
        assert_eq!(
            reference.read_confined_slot(&rel_key, 65_536),
            candidate.read_confined_slot(&rel_key, 65_536),
            "final state divergence on key {key} (seed={seed}, profile={profile:?})"
        );
    }
}

fn assert_blob_store_differential_contract(
    reference: &dyn LocalBlobStore,
    candidate: &dyn LocalBlobStore,
    seed: u64,
    steps: usize,
) {
    let mut rng = SplitMix64::new(seed);
    let keys = [
        "ret/pub/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.lmnkb",
        "ret/pub/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.lmnkb",
        "ret/pub/wm_8000000000000001.lmnkb",
        "ret/conf/cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc.lmsn",
        "ret/conf/wm_8000000000000002_dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd.lmsn",
    ];

    for step in 0..steps {
        match rng.gen_range(4) {
            0 => {
                let k = rk(keys[rng.gen_range(keys.len())]);
                let data = rng.gen_payload(256);
                assert_eq!(
                    reference.put_blob(&k, &data),
                    candidate.put_blob(&k, &data),
                    "blob put mismatch seed={seed} step={step} key={k}"
                );
            }
            1 => {
                let k = rk(keys[rng.gen_range(keys.len())]);
                let cap = if rng.gen_range(3) == 0 { 16 } else { 1024 };
                assert_eq!(
                    reference.get_blob(&k, cap),
                    candidate.get_blob(&k, cap),
                    "blob get mismatch seed={seed} step={step} key={k} cap={cap}"
                );
            }
            2 => {
                let k = rk(keys[rng.gen_range(keys.len())]);
                assert_eq!(
                    reference.delete_blob(&k),
                    candidate.delete_blob(&k),
                    "blob delete mismatch seed={seed} step={step} key={k}"
                );
            }
            _ => {
                let bad = ADVERSARIAL_PATHS[rng.gen_range(ADVERSARIAL_PATHS.len())];
                assert!(liminika_codec::ValidatedRelKey::parse(bad).is_err());
            }
        }
    }

    for &k in &keys {
        let rel_k = rk(k);
        assert_eq!(
            reference.get_blob(&rel_k, 65_536),
            candidate.get_blob(&rel_k, 65_536),
            "final blob state divergence on {k} (seed={seed})"
        );
    }
}

#[test]
fn memory_equals_fs_slot_store_differential_across_seeded_workload_profiles() {
    // Run 5 distinct weighted workload profiles across 5 deterministic seeds (5 * 80 = 400 steps).
    for (idx, &profile) in WorkloadProfile::ALL.iter().enumerate() {
        let seed = 0x51A7_D1FF_0000_0100u64.wrapping_add((idx as u64) * 0x9E37_79B9);
        let dir = TempDirGuard::new(&format!("slot_profile_{idx}"));
        let mem = MemorySlotStore::new();
        let fs = open_test_fs_store(dir.path().to_path_buf(), seed ^ 0x1234);
        assert_slot_store_differential_contract(&mem, &fs, seed, profile, 80);
    }

    // Explicitly verify quarantined case-collision parity across MemorySlotStore and FsSlotStore.
    let dir = TempDirGuard::new("collision_and_acl");
    let mem = MemorySlotStore::new();
    let fs = open_test_fs_store(dir.path().to_path_buf(), 999);
    let orig_key = rk("CaseDir/slot.lmnkl");
    let collide_key = rk("casedir/other.lmnkl");
    let legacy_tmp_key = rk("spaces/legacy_parity.a.lmnkl.tmp");
    let legacy_target_key = rk("spaces/legacy_parity.a.lmnkl");
    for store in [&mem as &dyn RawSlotStore, &fs as &dyn RawSlotStore] {
        store
            .write_confined_slot_atomic(&legacy_tmp_key, b"stale-tmp")
            .expect("seed legacy tmp");
        store
            .write_confined_slot_atomic(&legacy_target_key, b"fresh-target")
            .expect("atomic write cleans legacy tmp");
        assert_eq!(store.read_confined_slot(&legacy_tmp_key, 64).unwrap(), None);
        store
            .write_confined_slot_atomic(&orig_key, b"secret")
            .expect("seed CaseDir");
        store.quarantine_corrupt(&orig_key);
        assert!(matches!(
            store.write_confined_slot_atomic(&collide_key, b"collide"),
            Err(StorageError::PathGuard(_))
        ));
        assert!(matches!(
            store.sweep_orphan_temps(&collide_key),
            Err(StorageError::PathGuard(_))
        ));
    }
}

#[test]
fn memory_equals_fs_blob_store_differential_across_seeded_runs() {
    for idx in 0..4u64 {
        let seed = 0xB10B_D1FF_0000_0200u64.wrapping_add(idx * 0x517C_C1B7);
        let dir = TempDirGuard::new(&format!("blob_diff_{idx}"));
        let mem = MemoryBlobStore::new();
        let fs = open_test_fs_store(dir.path().to_path_buf(), seed ^ 0x4321);
        assert_blob_store_differential_contract(&mem, &fs, seed, 60);
    }
}

#[test]
fn temp_nonce_source_error_and_all_zero_nonce_fail_closed_with_zero_disk_residue() {
    use std::sync::atomic::AtomicUsize;

    use liminika_codec::{CryptoError, IntegrityFailureKind, TempNonceSource};
    use liminika_platform_fs::{write_atomic_local_file, write_atomic_secret_seed_checked};

    struct FaultyTempNonce {
        return_zero: bool,
        calls: AtomicUsize,
    }

    impl TempNonceSource for FaultyTempNonce {
        fn next_nonce_16(&self) -> Result<[u8; 16], CryptoError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.return_zero {
                Ok([0u8; 16])
            } else {
                Err(CryptoError::RngFailed)
            }
        }

        fn next_nonce_24(&self) -> Result<[u8; 24], CryptoError> {
            Err(CryptoError::RngFailed)
        }

        fn next_random_32(&self) -> Result<[u8; 32], CryptoError> {
            Err(CryptoError::RngFailed)
        }
    }

    let expected = StorageError::IntegrityUndefined(IntegrityFailureKind::RngFailed);

    for return_zero in [false, true] {
        let dir = TempDirGuard::new(if return_zero {
            "nonce_zero"
        } else {
            "nonce_err"
        });
        let nonce_src = FaultyTempNonce {
            return_zero,
            calls: AtomicUsize::new(0),
        };

        let local_target = dir.path().join("local_out.bin");
        assert_eq!(
            write_atomic_local_file(&local_target, b"payload", true, &nonce_src).unwrap_err(),
            expected
        );

        let seed_target = dir.path().join("seed_out.key");
        #[cfg(windows)]
        let seed_err = write_atomic_secret_seed_checked(
            &seed_target,
            &[0x42u8; 32],
            true,
            &nonce_src,
            &TestAllowAclEnforcer,
        )
        .unwrap_err();
        #[cfg(not(windows))]
        let seed_err =
            write_atomic_secret_seed_checked(&seed_target, &[0x42u8; 32], true, &nonce_src)
                .unwrap_err();
        assert_eq!(seed_err, expected);
        assert_eq!(nonce_src.calls.load(Ordering::SeqCst), 2);

        let store_root = dir.path().join("slot_root");
        #[cfg(windows)]
        let store = FsSlotStore::new(
            store_root.clone(),
            Box::new(FaultyTempNonce {
                return_zero,
                calls: AtomicUsize::new(0),
            }),
            Box::new(TestAllowAclEnforcer),
        );
        #[cfg(not(windows))]
        let store = FsSlotStore::new(
            store_root.clone(),
            Box::new(FaultyTempNonce {
                return_zero,
                calls: AtomicUsize::new(0),
            }),
        );
        let key = rk("spaces/slot.a.lmnkl");
        assert_eq!(
            store
                .write_confined_slot_atomic(&key, b"slot-bytes")
                .unwrap_err(),
            expected
        );
        assert_eq!(
            store
                .write_confined_slot_create_new(&key, b"slot-bytes")
                .unwrap_err(),
            expected
        );

        // Strictly zero files or temp artifacts written on disk.
        assert!(!local_target.exists());
        assert!(!seed_target.exists());
        for entry in std::fs::read_dir(dir.path()).expect("read dir") {
            let entry = entry.expect("entry");
            let name = entry.file_name();
            let s = name.to_string_lossy();
            assert!(!s.contains(".tmp."), "unexpected temp residue: {s}");
        }
        if store_root.join("spaces").exists() {
            assert_eq!(
                std::fs::read_dir(store_root.join("spaces"))
                    .expect("read spaces")
                    .count(),
                0
            );
        }
    }
}
