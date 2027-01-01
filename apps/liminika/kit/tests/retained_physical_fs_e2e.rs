// name: apps/liminika/kit/tests/retained_physical_fs_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Physical `FsSlotStore` integration tests for `PublicRetainedStore`, `ConfinedRetainedStore`,
//! and `ShadowRetainedSession` over real OS filesystems, real `AuditedCryptoProvider`
//! (BLAKE3 + XChaCha20-Poly1305 + Ed25519), and real 3-OS owner-only ACL enforcement (`0` LLM,
//! `0` network, `feature = "native"`):
//! - Real `64`-hex `.lmnkb` & `LMSN` keys + `0x0502` / `LMSN` watermark checkpoints on disk.
//! - Multi-level `4^d` cascade rollups, Ed25519-signed checkpoints, cold restart reopen with exact
//!   `PublicRetainedStatsSnapshot` and revocation non-resurrection parity.
//! - Confined `LMSN` ciphertext zero-plaintext verification on raw disk bytes, 3-OS owner-only ACL
//!   verification (`0o600` on Unix, `WindowsSystem32AclEnforcer` on Windows), Depth-3 physical
//!   file deletion, and post-`BroadcastProfile`-lockout physical purge.
//! - Non-ASCII + space root directory compatibility across all 3 OSes.
//! - Paired-world `INV-09` 0-bit non-interference on real physical `FsSlotStore`.
//! - Real-disk Crash-at-Every-Step fault injection over `FsSlotStore` wrapping real XChaCha20.

#![cfg(feature = "native")]

mod fs_common;

use std::fs;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use fs_common::TempDirGuard;
use liminika_kit::{
    CompositeTurnRequest, PublicRetainedStatsSnapshot, RetainedReleaseDepth, ShadowAblationStage,
    ShadowCompositeBoard, ShadowRetainedSession, format_telemetry_event_ndjson, open_fs_slot_store,
};
use liminika_platform_crypto::{
    AuditedCryptoProvider, OsNonceSource, SigningKeyPair, validate_verifying_key_slice,
};
use liminika_platform_fs::FsSlotStore;
#[cfg(windows)]
use liminika_platform_process::WindowsSystem32AclEnforcer;
#[cfg(windows)]
use liminika_runtime::FileAclEnforcer as _;
use liminika_runtime::{
    BaseArtifactPolicy, ConfinedRetainedStore, LMSN_MAX_SEAL_BYTES, LocalBlobStore,
    PublicRetainedRangeQuery, PublicRetainedSigner, PublicRetainedStore, RetainedRecordInput,
    RetainedRecordKind, RetainedStoreConfig, RetainedStoreError, ScopeMasks, SigningKeyPort as _,
    SlotKek, StorageError, confined_retained_blob_key, public_retained_blob_key,
};
use liminika_shadow::{ExpansionPolicy, LocalFrameSpec, NullContextProvider, ObservationSignal};

const CONFINED_CANARY: &[u8] = b"PHYSICAL_DISK_CONFINED_CANARY_7731";
const PUBLIC_DOMAIN: u64 = 0x8000_0000_0000_3101;
const CONFINED_DOMAIN: u64 = 0x8000_0000_0000_3102;

fn assert_owner_only_on_disk(path: &Path) {
    assert!(
        path.is_file(),
        "expected regular file at {}",
        path.display()
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = fs::metadata(path).expect("stat file").permissions().mode();
        assert_eq!(
            mode & 0o077,
            0,
            "expected owner-only 0o600 permissions on {}, got {mode:o}",
            path.display()
        );
    }
    #[cfg(windows)]
    {
        WindowsSystem32AclEnforcer::new()
            .verify_owner_only(path)
            .unwrap_or_else(|e| {
                panic!("expected owner-only NTFS ACL on {}: {e:?}", path.display())
            });
    }
}

fn collect_all_files_recursive(root: &Path, out: &mut Vec<std::path::PathBuf>) {
    if let Ok(rd) = fs::read_dir(root) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_all_files_recursive(&p, out);
            } else if p.is_file() {
                out.push(p);
            }
        }
    }
}

fn make_kek(byte: u8) -> SlotKek {
    let mut raw = [byte; 32];
    SlotKek::from_bytes_zeroizing(&mut raw).expect("kek")
}

struct FaultInjectingFsBlobStore {
    inner: FsSlotStore,
    fail_on_put: usize,
    puts: AtomicUsize,
    fired: AtomicBool,
}

impl FaultInjectingFsBlobStore {
    fn new(inner: FsSlotStore, fail_on_put: usize) -> Self {
        Self {
            inner,
            fail_on_put,
            puts: AtomicUsize::new(0),
            fired: AtomicBool::new(false),
        }
    }

    fn disarm(&self) {
        self.puts.store(usize::MAX / 2, Ordering::SeqCst);
    }
}

impl LocalBlobStore for FaultInjectingFsBlobStore {
    fn put_blob(
        &self,
        key: &liminika_runtime::ValidatedRelKey,
        bytes: &[u8],
    ) -> Result<(), StorageError> {
        let step = self.puts.fetch_add(1, Ordering::SeqCst) + 1;
        if step == self.fail_on_put {
            self.fired.store(true, Ordering::SeqCst);
            return Err(StorageError::TransientIo(io::ErrorKind::WriteZero));
        }
        self.inner.put_blob(key, bytes)
    }

    fn get_blob(
        &self,
        key: &liminika_runtime::ValidatedRelKey,
        max_bytes: u64,
    ) -> Result<Option<Vec<u8>>, StorageError> {
        self.inner.get_blob(key, max_bytes)
    }

    fn delete_blob(&self, key: &liminika_runtime::ValidatedRelKey) -> Result<(), StorageError> {
        self.inner.delete_blob(key)
    }
}

#[test]
fn physical_fs_retained_public_and_confined_rollup_reopen_acl_purge_and_non_ascii_root_e2e() {
    let guard = TempDirGuard::new("retained_phys");
    // Exercise non-ASCII + space root directory across Windows, Linux, and macOS.
    let unicode_root = guard.path().join("retained dir \u{65E5}\u{672C}\u{8A9E}");
    fs::create_dir_all(&unicode_root).expect("create unicode root");

    let fs_store = open_fs_slot_store(&unicode_root).expect("open FsSlotStore");
    let crypto = AuditedCryptoProvider::new();
    let nonces = OsNonceSource::new();
    let signing_key = SigningKeyPair::generate().expect("ed25519 keygen");
    let verify_key =
        validate_verifying_key_slice(signing_key.verifying_key_bytes()).expect("verifying key");
    let trusted_policy = BaseArtifactPolicy::RequireTrustedSigner(verify_key);
    let signer = PublicRetainedSigner::new(&signing_key, &crypto);
    let kek = make_kek(0x6D);
    let space_bind = [0x91u8; 32];

    let cfg = RetainedStoreConfig {
        leaf_record_capacity: 2,
        max_expand_nodes_per_turn: 4,
        max_expand_bytes_per_turn: 32_768,
        max_stored_nodes: 256,
    };

    let pub_store = PublicRetainedStore::new(
        PUBLIC_DOMAIN,
        0x51A7_0001,
        "MIT OR Apache-2.0",
        "physical-fs-retained-e2e",
        cfg,
    )
    .expect("public store");
    let conf_store =
        ConfinedRetainedStore::new(CONFINED_DOMAIN, space_bind, cfg).expect("confined store");
    let board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("board");
    let mut session = ShadowRetainedSession::new(board, pub_store, Some(conf_store));

    // 1. Append 32 public records (16 leaves -> 4 depth-1 -> 1 depth-2) + signed watermark
    //    revoking Turn 1 Scope 77 Constraint at Turn 30 while preserving Turn 10 Scope 88.
    for turn in 1u64..=32 {
        let (scope_key, generation, kind, payload): (u64, u64, RetainedRecordKind, String) =
            match turn {
                1 => (
                    77,
                    1,
                    RetainedRecordKind::Constraint,
                    "revoked_physical_scope77".to_string(),
                ),
                10 => (
                    88,
                    1,
                    RetainedRecordKind::Constraint,
                    "surviving_physical_scope88".to_string(),
                ),
                30 => (
                    77,
                    2,
                    RetainedRecordKind::RevocationTombstone,
                    String::new(),
                ),
                _ => (
                    0,
                    1,
                    RetainedRecordKind::Fact,
                    format!("physical_public_fact_{turn:03}"),
                ),
            };
        let _ = session
            .append_public_retained_record(
                RetainedRecordInput {
                    span_id: turn,
                    epoch: turn,
                    scope_key,
                    generation,
                    kind,
                    payload: payload.as_bytes(),
                },
                &fs_store,
                &crypto,
                Some(signer),
            )
            .expect("append public to FsSlotStore");
    }

    let stats_before_restart = session.public_retained_stats();
    assert_eq!(stats_before_restart.cold_leaf_count, 16);
    assert_eq!(stats_before_restart.folded_rollup_nodes, 5);
    assert_eq!(stats_before_restart.total_nodes_stored, 21);
    assert_eq!(stats_before_restart.total_records_appended, 32);
    assert_eq!(stats_before_restart.max_active_depth, 2);
    assert_eq!(stats_before_restart.frontier_ref_count, 1);
    assert_eq!(stats_before_restart.active_constraint_scopes, 1);

    let depth2_root = session.public_retained().frontier_at_depth(2)[0].node_blake3;
    let pub_leaf0 = session.public_retained().leaf_refs()[0].node_blake3;
    let pub_leaf0_disk = unicode_root.join(public_retained_blob_key(&pub_leaf0).to_os_rel_path());
    assert_owner_only_on_disk(&pub_leaf0_disk);

    // 2. Append 16 confined records (8 leaves -> 2 depth-1 rollups) + watermark onto real disk.
    for turn in 1u64..=16 {
        let (scope_key, generation, kind) = match turn {
            2 => (99, 1, RetainedRecordKind::Constraint),
            14 => (99, 2, RetainedRecordKind::RevocationTombstone),
            _ => (0, 1, RetainedRecordKind::Fact),
        };
        let _ = session
            .append_confined_retained_record(
                RetainedRecordInput {
                    span_id: turn,
                    epoch: turn,
                    scope_key,
                    generation,
                    kind,
                    payload: CONFINED_CANARY,
                },
                &fs_store,
                &kek,
                &crypto,
                &crypto,
                &nonces,
            )
            .expect("append confined to FsSlotStore");
    }

    // Verify every persisted confined LMSN file on real disk obeys 3-OS owner-only ACL and
    // contains ZERO bytes of the confined plaintext canary.
    let conf_dir = unicode_root.join("ret").join("conf");
    let mut conf_files = Vec::new();
    collect_all_files_recursive(&conf_dir, &mut conf_files);
    // 8 leaves + 2 depth-1 rollups + 1 LMSN watermark checkpoint = 11 files.
    assert_eq!(conf_files.len(), 11);
    for cf in &conf_files {
        assert_owner_only_on_disk(cf);
        let raw = fs::read(cf).expect("read raw lmsn file");
        assert!(
            !raw.windows(CONFINED_CANARY.len())
                .any(|w| w == CONFINED_CANARY),
            "plaintext canary leaked in physical LMSN file {}",
            cf.display()
        );
    }

    // 3. Cold restart public session from depth-2 root digest on real disk: exact stats parity,
    //    Ed25519 signature verification, depth-2 range drill-down, and non-resurrection.
    let fresh_pub = PublicRetainedStore::new(
        PUBLIC_DOMAIN,
        0x51A7_0001,
        "MIT OR Apache-2.0",
        "physical-fs-retained-e2e",
        cfg,
    )
    .expect("fresh pub");
    let fresh_board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("fresh board");
    let mut reopened = ShadowRetainedSession::new(fresh_board, fresh_pub, None);
    let indexed = reopened
        .reopen_public_retained_from_digests(
            &[depth2_root],
            &fs_store,
            &trusted_policy,
            &crypto,
            &crypto,
        )
        .expect("reopen from physical FsSlotStore");
    assert_eq!(indexed, 1);

    let stats_after_restart = reopened.public_retained_stats();
    assert_eq!(stats_after_restart, stats_before_restart);

    // Unbounded range > max_expand_nodes_per_turn (6 leaves > 4) fails closed with LimitExceeded.
    assert_eq!(
        reopened
            .public_retained()
            .expand_subtree_in_epoch_range(
                PublicRetainedRangeQuery {
                    root_digests: &[depth2_root],
                    epoch_range: (1, 12),
                    include_active_leaf: false,
                },
                &fs_store,
                &trusted_policy,
                &crypto,
                &crypto,
            )
            .unwrap_err(),
        RetainedStoreError::LimitExceeded
    );

    let ranged_revoked = reopened
        .public_retained()
        .expand_subtree_in_epoch_range(
            PublicRetainedRangeQuery {
                root_digests: &[depth2_root],
                epoch_range: (1, 4),
                include_active_leaf: false,
            },
            &fs_store,
            &trusted_policy,
            &crypto,
            &crypto,
        )
        .expect("reopened depth-2 range 1..=4");
    assert!(
        ranged_revoked
            .records
            .iter()
            .all(|r| r.payload != b"revoked_physical_scope77"),
        "revoked constraint resurrected after physical disk restart"
    );

    let ranged_surviving = reopened
        .public_retained()
        .expand_subtree_in_epoch_range(
            PublicRetainedRangeQuery {
                root_digests: &[depth2_root],
                epoch_range: (9, 12),
                include_active_leaf: false,
            },
            &fs_store,
            &trusted_policy,
            &crypto,
            &crypto,
        )
        .expect("reopened depth-2 range 9..=12");
    assert!(
        ranged_surviving
            .records
            .iter()
            .any(|r| r.payload == b"surviving_physical_scope88")
    );

    // 4. Cold restart confined store on real disk: revoked Turn-2 constraint stays filtered out.
    let conf_leaf0 = session
        .confined_zone()
        .expect("confined zone")
        .leaf_digest_at(0)
        .expect("conf leaf0")
        .0;
    let cold_conf =
        ConfinedRetainedStore::new(CONFINED_DOMAIN, space_bind, cfg).expect("cold conf");
    let conf_batch = cold_conf
        .expand_nodes(&[conf_leaf0], &fs_store, &kek, &crypto, &crypto)
        .expect("cold confined expand from disk");
    assert_eq!(conf_batch.summary().filtered_out_count, 1);
    assert_eq!(conf_batch.summary().active_records, 1);

    // 5. Depth-3 physical purge unlinks EVERY confined `.lmsn` file from disk!
    let purged = session
        .release_confined_retained(
            0,
            0,
            RetainedReleaseDepth::ColdBlobDeleteAndScrub,
            Some(&fs_store),
        )
        .expect("depth-3 physical purge");
    assert_eq!(purged, 11);
    for cf in &conf_files {
        assert!(
            !cf.exists(),
            "Depth-3 physical purge left residual file on disk: {}",
            cf.display()
        );
    }
    assert_eq!(
        fs_store
            .get_blob(
                &confined_retained_blob_key(&conf_leaf0),
                LMSN_MAX_SEAL_BYTES
            )
            .expect("probe deleted lmsn"),
        None
    );

    // 6. Irreversible BroadcastProfile lockout blocks further confined writes and leaves public
    //    store operational.
    let _ = session.lock_broadcast_irreversible();
    assert!(session.is_broadcast_locked());
    assert!(!session.has_confined_zone());
    assert_eq!(
        session
            .append_confined_retained_record(
                RetainedRecordInput {
                    span_id: 99,
                    epoch: 99,
                    scope_key: 0,
                    generation: 1,
                    kind: RetainedRecordKind::Fact,
                    payload: b"blocked",
                },
                &fs_store,
                &kek,
                &crypto,
                &crypto,
                &nonces,
            )
            .unwrap_err(),
        liminika_kit::KitError::Retained(RetainedStoreError::BroadcastLockoutActive)
    );
}

#[test]
fn physical_fs_retained_paired_world_ni_and_real_disk_fault_atomicity_e2e() {
    let dir_a = TempDirGuard::new("ni_world_a");
    let dir_b = TempDirGuard::new("ni_world_b");
    let store_a = open_fs_slot_store(dir_a.path()).expect("store a");
    let store_b = open_fs_slot_store(dir_b.path()).expect("store b");
    let crypto = AuditedCryptoProvider::new();
    let nonces = OsNonceSource::new();
    let kek = make_kek(0x4E);
    let cfg = RetainedStoreConfig {
        leaf_record_capacity: 2,
        max_expand_nodes_per_turn: 4,
        max_expand_bytes_per_turn: 16_384,
        max_stored_nodes: 128,
    };

    let make_session = |with_confined: bool| {
        let board = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FramePartition,
        )
        .expect("board");
        let pub_s =
            PublicRetainedStore::new(PUBLIC_DOMAIN + 10, 0x77, "MIT", "ni-phys", cfg).expect("p");
        let conf_s = with_confined
            .then(|| ConfinedRetainedStore::new(CONFINED_DOMAIN + 10, [0x77u8; 32], cfg).unwrap());
        ShadowRetainedSession::new(board, pub_s, conf_s)
    };

    let mut world_a = make_session(false);
    let mut world_b = make_session(true);

    // Interleave confined physical LMSN writes, rollups, and step_confined_isolated in World B
    // while keeping public operations identical across World A and World B.
    let conf_spec = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 1,
            read: 1,
            write: 0,
        },
        signal: ObservationSignal::unobserved(0x5555),
        base_cost: 12,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };

    let mut ndjson_a = Vec::new();
    let mut ndjson_b = Vec::new();
    for turn in 1u64..=8 {
        if turn % 2 == 0 {
            let _ = world_b
                .append_confined_retained_record(
                    RetainedRecordInput {
                        span_id: turn,
                        epoch: turn,
                        scope_key: 5,
                        generation: turn,
                        kind: RetainedRecordKind::Fact,
                        payload: CONFINED_CANARY,
                    },
                    &store_b,
                    &kek,
                    &crypto,
                    &crypto,
                    &nonces,
                )
                .expect("world_b confined append");
            let _ = world_b
                .step_confined_isolated(&conf_spec, &[], &NullContextProvider, None, 1_000 + turn)
                .expect("world_b confined step");
        }
        let rec = RetainedRecordInput {
            span_id: turn,
            epoch: turn,
            scope_key: 0,
            generation: 1,
            kind: RetainedRecordKind::Fact,
            payload: b"shared_public_record",
        };
        let pa = world_a
            .append_public_retained_record(rec, &store_a, &crypto, None)
            .expect("world_a pub");
        let pb = world_b
            .append_public_retained_record(rec, &store_b, &crypto, None)
            .expect("world_b pub");
        assert_eq!(pa, pb);

        let req = CompositeTurnRequest {
            ablation_stage: Some(ShadowAblationStage::FramePartition),
            locality_sig: 0x100 + turn as u32,
            now_unix_sec: 2_000 + turn,
            ..CompositeTurnRequest::default()
        };
        let out_a = world_a
            .step_public(&req, &NullContextProvider)
            .expect("step a");
        let out_b = world_b
            .step_public(&req, &NullContextProvider)
            .expect("step b");
        assert_eq!(out_a, out_b);
        ndjson_a.push(format_telemetry_event_ndjson(&out_a.event));
        ndjson_b.push(format_telemetry_event_ndjson(&out_b.event));
    }

    assert_eq!(ndjson_a, ndjson_b);
    let snap_a: PublicRetainedStatsSnapshot = world_a.public_retained_stats();
    let snap_b: PublicRetainedStatsSnapshot = world_b.public_retained_stats();
    assert_eq!(snap_a, snap_b);

    // Every physical public `.lmnkb` file on disk in World A and World B must be bit-identical.
    for leaf in world_a.public_retained().leaf_refs() {
        let key = public_retained_blob_key(&leaf.node_blake3);
        let rel_path = key.to_os_rel_path();
        assert_eq!(
            fs::read(dir_a.path().join(&rel_path)).expect("read a"),
            fs::read(dir_b.path().join(&rel_path)).expect("read b"),
            "INV-09 violation: physical public .lmnkb bytes differed on {key}"
        );
    }

    // Real-disk Crash-at-Every-Step fault injection on `ConfinedRetainedStore` wrapping physical
    // `FsSlotStore` + real `AuditedCryptoProvider` across all 3 writes of a depth-1 rollup flush
    // (leaf #4 + depth-1 rollup + LMSN watermark checkpoint).
    for fail_step in 1..=3usize {
        let dir_f = TempDirGuard::new(&format!("disk_fault_{fail_step}"));
        let raw_fs = open_fs_slot_store(dir_f.path()).expect("raw fs");
        let mut conf =
            ConfinedRetainedStore::new(CONFINED_DOMAIN + 20, [0x3Au8; 32], cfg).expect("conf");
        for i in 1u64..=7 {
            let _ = conf
                .append_record(
                    RetainedRecordInput {
                        span_id: i,
                        epoch: i,
                        scope_key: if i == 1 { 3 } else { 0 },
                        generation: 1,
                        kind: if i == 1 {
                            RetainedRecordKind::Constraint
                        } else {
                            RetainedRecordKind::Fact
                        },
                        payload: CONFINED_CANARY,
                    },
                    &raw_fs,
                    &kek,
                    &crypto,
                    &crypto,
                    &nonces,
                )
                .expect("seed 7");
        }
        let mut files_before = Vec::new();
        collect_all_files_recursive(dir_f.path(), &mut files_before);
        files_before.sort();

        let fault_fs = FaultInjectingFsBlobStore::new(
            open_fs_slot_store(dir_f.path()).expect("fault fs"),
            fail_step,
        );
        let pre_nodes = conf.total_nodes_stored();
        let trigger_rec = RetainedRecordInput {
            span_id: 8,
            epoch: 8,
            scope_key: 3,
            generation: 2,
            kind: RetainedRecordKind::RevocationTombstone,
            payload: b"",
        };
        let err = conf
            .append_record(trigger_rec, &fault_fs, &kek, &crypto, &crypto, &nonces)
            .expect_err("real-disk fault must fire");
        assert!(matches!(err, RetainedStoreError::StorageIo(_)));
        assert!(fault_fs.fired.load(Ordering::SeqCst));
        assert_eq!(conf.total_nodes_stored(), pre_nodes);

        let mut files_after_fail = Vec::new();
        collect_all_files_recursive(dir_f.path(), &mut files_after_fail);
        files_after_fail.sort();
        assert_eq!(
            files_after_fail, files_before,
            "real-disk INV-11 rollback at step {fail_step} left orphan files on disk"
        );

        fault_fs.disarm();
        let created = conf
            .append_record(trigger_rec, &fault_fs, &kek, &crypto, &crypto, &nonces)
            .expect("retry after real-disk fault succeeds");
        assert_eq!(created, 2);
    }
}
