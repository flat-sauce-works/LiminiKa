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
    CompositeTurnRequest, KitError, PublicRetainedStatsSnapshot, RetainedReleaseDepth,
    ShadowAblationStage, ShadowCompositeBoard, ShadowRetainedSession, check_blueprint_file,
    format_telemetry_event_ndjson, open_fs_slot_store, open_persistent_runtime_session,
    open_sealed_pipeline,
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
    BaseArtifactPolicy, ConfinedRetainedStore, DecayUnitSec, HumanExportWitness, IntegrityPolicy,
    LMSN_MAX_SEAL_BYTES, LocalBlobStore, PersistenceMode, PublicRetainedRangeQuery,
    PublicRetainedSigner, PublicRetainedStore, RawSlotStore, RetainedRecordInput,
    RetainedRecordKind, RetainedStoreConfig, RetainedStoreError, RootDomain, ScopeMasks,
    SigningKeyPort as _, SimulationProbe, SlotHealth, SlotId, SlotKek, SlotKeyRing,
    SlotRecoveryAction, SlotSealError, SpaceId, StateLoadExpectation, StaticTelemetrySource,
    StorageError, WallClockSec, compute_space_binding_blake3, confined_retained_blob_key,
    public_retained_blob_key,
};
use liminika_shadow::{ExpansionPolicy, LocalFrameSpec, NullContextProvider, ObservationSignal};

const CONFINED_CANARY: &[u8] = b"PHYSICAL_DISK_CONFINED_CANARY_7731";
const PUBLIC_DOMAIN: u64 = 0x8000_0000_0000_3101;
const CONFINED_DOMAIN: u64 = 0x8000_0000_0000_3102;
const CONFINED_SLOT_BLUEPRINT: &str = r#"// name: phys_slot_e2e.lmnk
// SPDX-License-Identifier: MIT OR Apache-2.0

lmnk 1.0

space kit_root {
    cadence = 1h
    port anchor_port {
        slot = 0
        role = anchor
        tags = pinned_guard
        restrict = pinned
    }
    port local_port {
        slot = 1
        role = subspace
    }
    lane local_lane {
        ports = anchor_port | local_port
        required = anchor_port
        bypass_ok = true
    }
}

space confined_space {
    parents = kit_root:local_port
    zone = confined
    tags = secret
    state = "spaces/confined_space.lmnkl"
    cadence = 10m
}
"#;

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

#[test]
fn full_key_recovery_lifecycle_rotate_replace_keys_heal_export_import_release_e2e() {
    let dir_guard = TempDirGuard::new("full_key_recovery");
    let dir = dir_guard.path().to_path_buf();
    let lmnk_path = dir.join("phys_slot_e2e.lmnk");
    fs::write(&lmnk_path, CONFINED_SLOT_BLUEPRINT).expect("write blueprint");
    let checked = check_blueprint_file(&lmnk_path, false).expect("check blueprint");

    let state_root = dir.join("slots_live");
    let rel = "spaces/confined_space.lmnkl";
    let sid = SpaceId(1);
    let topo_crc = checked
        .graph
        .node(sid)
        .expect("confined node")
        .topology_crc32;
    let bind = compute_space_binding_blake3(
        &AuditedCryptoProvider,
        "phys_slot_e2e.lmnk",
        "confined_space",
        RootDomain::State,
        true,
    );
    let expect = StateLoadExpectation {
        topology_crc32: topo_crc,
        space_binding_blake3: bind,
        is_local_only: true,
        parent_count: 1,
    };

    // Normal operation under Primary #1 + Recovery KEK, writing SlotA(1) & SlotB(2).
    let initial_ring = SlotKeyRing::new(make_kek(0xA1), Some(make_kek(0xB1))).expect("ring 1");
    let (_, mut rt, _) = open_persistent_runtime_session(
        &lmnk_path,
        &state_root,
        initial_ring,
        8,
        DecayUnitSec::DISABLED,
        WallClockSec::new(5_000),
    )
    .expect("session 1");
    let tel = StaticTelemetrySource::new([1_024, 1_024]);
    for sec in [5_010u64, 5_020] {
        let _ = rt
            .step_probe(
                &SimulationProbe {
                    focus_id: sid,
                    query_sig: 0,
                    conflict_q7: 0,
                    inject_secret: false,
                    request_egress: false,
                    hop_budget: 4,
                    now_unix_sec: WallClockSec::new(sec),
                },
                &tel,
            )
            .expect("confined step");
        rt.flush_all().expect("flush");
    }
    drop(rt);

    // Primary #1 device key is lost AND SlotA(1) has bitrot on disk.
    let slot_a_path = state_root.join("spaces").join("confined_space.a.lmnkl");
    let slot_b_path = state_root.join("spaces").join("confined_space.b.lmnkl");
    let mut slot_a_bytes = fs::read(&slot_a_path).expect("read slot A");
    let old_slot_b_bytes = fs::read(&slot_b_path).expect("read slot B seq=2");
    let last_idx = slot_a_bytes.len() - 1;
    slot_a_bytes[last_idx] ^= 0xFF;
    fs::write(&slot_a_path, &slot_a_bytes).expect("corrupt slot A");

    // 1. Boot strictly Recovery-only: read-only inspect diagnoses DegradedCorruptPeer without
    //    modifying disk; heal refuses with PrimaryKekRequired -> RecoveryKeyRequired.
    let pipe = open_sealed_pipeline(
        &state_root,
        SlotKeyRing::recovery_only(make_kek(0xB1)),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
    )
    .expect("open recovery-only pipeline");
    let (loaded_rec, health_rec) = pipe
        .load_with_health(rel, expect)
        .expect("recovery-only load")
        .expect("some state");
    assert_eq!(
        fs::read(&slot_a_path).expect("disk unchanged after read-only inspect"),
        slot_a_bytes
    );
    assert!(matches!(
        health_rec,
        SlotHealth::DegradedCorruptPeer {
            active_slot: SlotId::SlotB,
            corrupt_slot: SlotId::SlotA,
            save_seq: 2,
            used_recovery_only: true,
        }
    ));
    let heal_denied = pipe
        .heal_degraded_slot(rel, expect)
        .map_err(KitError::from)
        .expect_err("recovery-only boot must refuse heal_degraded_slot");
    assert_eq!(
        heal_denied,
        KitError::SlotSeal(SlotSealError::PrimaryKekRequired)
    );
    assert_eq!(
        heal_denied.slot_recovery_action(),
        Some(SlotRecoveryAction::RecoveryKeyRequired)
    );

    // 2. Rotate KEK from Recovery-only to new device Primary #2 + same Recovery KEK.
    let old_recovery_ref = SlotKeyRing::recovery_only(make_kek(0xB1));
    let new_primary_ref =
        SlotKeyRing::new(make_kek(0xA2), Some(make_kek(0xB1))).expect("new primary ref");
    let rotated = pipe
        .rotate_kek(rel, expect, &old_recovery_ref, &new_primary_ref)
        .expect("rotate from recovery to new primary");
    assert_eq!(rotated.save_seq, 4);

    // 3. Install new Primary #2 + Recovery via replace_keys: high_water_save_seq (4) never rewinds.
    pipe.replace_keys(
        SlotKeyRing::new(make_kek(0xA2), Some(make_kek(0xB1))).expect("replacement ring"),
    )
    .expect("replace_keys succeeds");
    let seq4_slot_b = fs::read(&slot_b_path).expect("read seq4 slot B");
    let slot_a_key = liminika_runtime::ValidatedRelKey::parse("spaces/confined_space.a.lmnkl")
        .expect("slot a key");
    let slot_b_key = liminika_runtime::ValidatedRelKey::parse("spaces/confined_space.b.lmnkl")
        .expect("slot b key");
    pipe.raw_store()
        .delete_slot(&slot_a_key)
        .expect("temporarily remove slot A");
    pipe.raw_store()
        .write_confined_slot_atomic(&slot_b_key, &old_slot_b_bytes)
        .expect("inject rollback seq2 with owner-only ACL");
    let rb_err = pipe
        .load_with_health(rel, expect)
        .map_err(KitError::from)
        .expect_err("replace_keys must preserve high_water_save_seq anti-rollback");
    assert_eq!(
        rb_err,
        KitError::SlotSeal(SlotSealError::RollbackDetected {
            high_water: 4,
            observed: 2,
        })
    );
    assert_eq!(
        rb_err.slot_recovery_action(),
        Some(SlotRecoveryAction::TamperOrCorrupt)
    );

    // 4. Restore seq=4 SlotB and corrupt SlotA again: heal_degraded_slot succeeds (seq=5).
    pipe.raw_store()
        .write_confined_slot_atomic(&slot_b_key, &seq4_slot_b)
        .expect("restore seq4 slot B with owner-only ACL");
    pipe.raw_store()
        .write_confined_slot_atomic(&slot_a_key, b"corrupt-after-rotate")
        .expect("corrupt slot A post-rotate with owner-only ACL");
    let (_, health_post) = pipe
        .load_with_health(rel, expect)
        .expect("post-rotate inspect")
        .expect("some");
    assert!(matches!(
        health_post,
        SlotHealth::DegradedCorruptPeer {
            active_slot: SlotId::SlotB,
            corrupt_slot: SlotId::SlotA,
            save_seq: 4,
            used_recovery_only: false,
        }
    ));
    let healed = pipe
        .heal_degraded_slot(rel, expect)
        .expect("heal under new Primary #2");
    assert_eq!(healed.slot, SlotId::SlotA);
    assert_eq!(healed.save_seq, 5);

    // 5. Replacing back to Recovery-only re-engages PrimaryKekRequired fail-closed guard.
    pipe.replace_keys(SlotKeyRing::recovery_only(make_kek(0xB1)))
        .expect("replace to recovery-only");
    assert_eq!(
        pipe.heal_degraded_slot(rel, expect).map_err(KitError::from),
        Err(KitError::SlotSeal(SlotSealError::PrimaryKekRequired))
    );
    pipe.replace_keys(
        SlotKeyRing::new(make_kek(0xA2), Some(make_kek(0xB1))).expect("restore primary ring"),
    )
    .expect("restore primary ring");

    // 6. Export -> import -> duplicate import reject -> ACL negative control -> quarantine/release.
    let lease = pipe
        .export_sealed_capsule(
            HumanExportWitness::for_human_export(bind).expect("bound export witness"),
            rel,
            expect,
        )
        .expect("export sealed capsule");
    let fresh_root = dir.join("slots_migrated");
    let fresh_pipe = open_sealed_pipeline(
        &fresh_root,
        SlotKeyRing::new(make_kek(0xA3), Some(make_kek(0xB1))).expect("fresh device ring"),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
    )
    .expect("open fresh store");
    let imp = fresh_pipe
        .import_sealed_export(rel, lease.as_bytes(), expect)
        .expect("import capsule");
    assert_eq!(imp.slot, SlotId::SlotA);
    assert_eq!(imp.save_seq, 5);

    assert_eq!(
        fresh_pipe
            .import_sealed_export(rel, lease.as_bytes(), expect)
            .map_err(KitError::from),
        Err(KitError::SlotSeal(SlotSealError::AlreadyExists))
    );

    let (loaded_migrated, health_migrated) = fresh_pipe
        .load_with_health(rel, expect)
        .expect("inspect migrated")
        .expect("some migrated");
    assert!(matches!(
        health_migrated,
        SlotHealth::Healthy {
            active_slot: SlotId::SlotA,
            save_seq: 5,
            used_recovery_only: false,
        }
    ));
    assert_eq!(
        loaded_migrated.meta.logical_epoch_id,
        loaded_rec.meta.logical_epoch_id
    );

    // Real-OS owner-only ACL negative control on read_confined_slot.
    let imported_slot_a = fresh_root.join("spaces").join("confined_space.a.lmnkl");
    #[cfg(windows)]
    {
        let icacls =
            liminika_platform_process::resolve_system32_tool("icacls.exe").expect("resolve icacls");
        let st = std::process::Command::new(&icacls)
            .arg(&imported_slot_a)
            .args(["/grant", "*S-1-5-32-544:(R)", "/L", "/Q"])
            .output()
            .expect("stamp non-owner ACE")
            .status;
        assert!(st.success(), "icacls grant non-owner ACE must succeed");
        let acl_err = fresh_pipe
            .load_with_health(rel, expect)
            .map_err(KitError::from)
            .expect_err("non-owner ACE must fail closed with SlotSealError::Acl");
        assert!(matches!(acl_err, KitError::SlotSeal(SlotSealError::Acl(_))));
        assert_eq!(
            acl_err.slot_recovery_action(),
            Some(SlotRecoveryAction::TamperOrCorrupt)
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&imported_slot_a, fs::Permissions::from_mode(0o644))
            .expect("chmod 0o644");
        let acl_err = fresh_pipe
            .load_with_health(rel, expect)
            .map_err(KitError::from)
            .expect_err("0o644 permissions must fail closed with SlotSealError::Acl");
        assert!(matches!(acl_err, KitError::SlotSeal(SlotSealError::Acl(_))));
        assert_eq!(
            acl_err.slot_recovery_action(),
            Some(SlotRecoveryAction::TamperOrCorrupt)
        );
    }

    // Seed real-FS orphan temp files for target AND sibling prefix `confined_space_2` before release.
    let orphan_target = fresh_root
        .join("spaces")
        .join(".confined_space.a.lmnkl.tmp.0.deadbeefcafebabe");
    let orphan_sibling = fresh_root
        .join("spaces")
        .join(".confined_space_2.a.lmnkl.tmp.0.1122334455667788");
    fs::write(&orphan_target, b"partial-tmp").expect("write orphan target tmp");
    fs::write(&orphan_sibling, b"sibling-tmp").expect("write orphan sibling tmp");

    fresh_pipe
        .quarantine_corrupt_slot(rel, SlotId::SlotA)
        .expect("quarantine slot A");
    fresh_pipe
        .persistent_release_space(rel)
        .expect("persistent release migrated slot + orphan temps");
    assert!(!orphan_target.exists(), "target orphan temp must be swept");
    assert!(
        orphan_sibling.exists(),
        "sibling prefix temp must NOT be deleted collaterally"
    );
    assert!(
        fresh_pipe
            .load_with_health(rel, expect)
            .expect("post-release inspect")
            .is_none()
    );
}

#[test]
fn shared_arc_pipeline_real_fs_concurrent_runtime_step_rotate_and_replace_keys() {
    use std::sync::{Arc, Barrier};

    let dir_guard = TempDirGuard::new("shared_arc_pipeline");
    let dir = dir_guard.path().to_path_buf();
    let bp_path = dir.join("phys_slot_e2e.lmnk");
    fs::write(&bp_path, CONFINED_SLOT_BLUEPRINT).expect("write blueprint");
    let slots_root = dir.join("slots");

    let origin = WallClockSec::new(1_770_000_200);
    let initial_ring =
        SlotKeyRing::new(make_kek(0xC1), Some(make_kek(0xD1))).expect("initial key ring");
    let (checked, mut rt, pipe) = open_persistent_runtime_session(
        &bp_path,
        &slots_root,
        initial_ring,
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("open shared persistent runtime session");

    let rel = "spaces/confined_space.lmnkl";
    let sid = SpaceId(1);
    let topo_crc = checked
        .graph
        .node(sid)
        .expect("confined_space node")
        .topology_crc32;
    let expect = StateLoadExpectation {
        topology_crc32: topo_crc,
        space_binding_blake3: compute_space_binding_blake3(
            &AuditedCryptoProvider,
            "phys_slot_e2e.lmnk",
            "confined_space",
            RootDomain::State,
            true,
        ),
        is_local_only: true,
        parent_count: 1,
    };

    let tel = StaticTelemetrySource::new([1_024, 1_024]);
    let _ = rt
        .step_probe(
            &SimulationProbe {
                focus_id: sid,
                query_sig: 0x00C1_0001,
                conflict_q7: 0,
                inject_secret: false,
                request_egress: false,
                hop_budget: 8,
                now_unix_sec: origin.saturating_add_sec(1),
            },
            &tel,
        )
        .expect("initial confined step");
    rt.flush_all()
        .expect("flush initial state via shared Arc pipeline");

    let barrier = Arc::new(Barrier::new(2));
    let pipe_reader = Arc::clone(&pipe);
    let barrier_r = Arc::clone(&barrier);
    let reader = std::thread::spawn(move || {
        barrier_r.wait();
        for _ in 0..4 {
            let loaded = pipe_reader
                .load_with_health(rel, expect)
                .expect("concurrent load_with_health");
            assert!(loaded.is_some());
        }
    });
    barrier.wait();
    for step in 2..=5u64 {
        let _ = rt
            .step_probe(
                &SimulationProbe {
                    focus_id: sid,
                    query_sig: 0x00C1_0000 + step as u32,
                    conflict_q7: 0,
                    inject_secret: false,
                    request_egress: false,
                    hop_budget: 8,
                    now_unix_sec: origin.saturating_add_sec(step),
                },
                &tel,
            )
            .expect("concurrent runtime step");
        rt.flush_all().expect("concurrent runtime flush");
    }
    reader.join().expect("reader thread joined cleanly");

    let old_ref = SlotKeyRing::new(make_kek(0xC1), Some(make_kek(0xD1))).expect("old ref");
    let new_ref = SlotKeyRing::new(make_kek(0xC2), Some(make_kek(0xD1))).expect("new ref");
    let rot = pipe
        .rotate_kek(rel, expect, &old_ref, &new_ref)
        .expect("rotate KEK");
    assert!(rot.save_seq >= 4);
    pipe.replace_keys(
        SlotKeyRing::new(make_kek(0xC2), Some(make_kek(0xD1))).expect("install new key ring"),
    )
    .expect("replace_keys succeeds while Runtime holds Arc");

    let _ = rt
        .step_probe(
            &SimulationProbe {
                focus_id: sid,
                query_sig: 0x00C2_0001,
                conflict_q7: 0,
                inject_secret: false,
                request_egress: false,
                hop_budget: 8,
                now_unix_sec: origin.saturating_add_sec(10),
            },
            &tel,
        )
        .expect("post-rotation runtime step");
    rt.flush_all()
        .expect("post-rotation flush uses new KEK via shared Arc");
    let (_, health_after) = pipe
        .load_with_health(rel, expect)
        .expect("post-rotation inspect")
        .expect("some");
    assert!(matches!(
        health_after,
        SlotHealth::Healthy {
            save_seq,
            used_recovery_only: false,
            ..
        } if save_seq == rot.save_seq + 1
    ));
}
