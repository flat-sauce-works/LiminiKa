// name: apps/liminika/cli/tests/state_persistence_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Disk-backed persistence and cryptographic integrity integration proofs over
//! `liminika-runtime` + `platform/{fs,crypto,process}` using real XChaCha20-Poly1305 Per-File
//! Slot Seal (`<stem>.a.lmnkl` / `<stem>.b.lmnkl`):
//! 1. 100-generation absence decay + Ed25519 + XChaCha20-Poly1305 `.a`/`.b` restart roundtrip,
//!    power-loss single-slot corruption -> read-only load -> explicit `N+1` heal ->
//!    `SealedExportLease` cloud backup & chimera import rejection -> 4-file `Persistent Release`.
//! 2. `TestSealedStore` ephemeral persistence hard-denial + `Runtime` disk restart roundtrip.
//! 3. Stale `.tmp` cleanup + alternating A/B overwrite + symlink refusal.
//! 4. Explicit `.corrupt` quarantine symlink/junction/directory refusal.
//! 5. Confidential downgrade barrier + space-binding isolation without quarantining valid slots.

mod common;

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use liminika_core::{BoundBank, TraceBank, TraceDeposit};
use liminika_kernel::{
    KernelInput, KernelMode, KernelState, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR,
    PORT_ROLE_TEMPORAL, PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology, StepBudget,
    TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{
    AgeEpochs, BoundaryPulse, Lacuna, LogicalEpoch, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD,
    PolicyTag, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame, TagClause,
};
use liminika_platform_crypto::{AuditedCryptoProvider, OsNonceSource, SigningKeyPair};
use liminika_platform_fs::{read_bounded_file, write_atomic_local_file};
use liminika_runtime::{
    DecayUnitSec, DormantSpaceState, GraphBlueprint, HumanExportWitness, IntegrityPolicy,
    LMNKL_SCHEMA_VERSION, PageLocator, PathGuardError, PathSyntaxReason, PersistenceMode,
    RUNTIME_BOUND_AXES, RUNTIME_TRACE_CAP, RawSlotStore, RootDomain, Runtime,
    STATE_META_FLAG_EVER_CONFIDENTIAL, STATE_META_FLAG_LOCAL_ONLY, SaveReceipt, SlotHealth, SlotId,
    SlotSealError, SpaceBlueprint, SpaceId, SpaceStateMeta, StateIoError, StateLoadExpectation,
    StaticTelemetrySource, StepRequest, WallClockSec, compute_space_binding_blake3,
    compute_topology_crc32, decode_lmnkl_for_space_with_port, encode_lmnkl_with_port,
};

use common::TestSealedStore;

fn default_bounds() -> [PhysicalBoundSpec; RUNTIME_BOUND_AXES] {
    [
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(22_000, 2_000, 2, 16, 40),
    ]
}

fn default_residual() -> ResidualPolicy {
    ResidualPolicy::new(KernelMode::Strict, 2, 8, 0)
}

fn make_leaf_topology(local_only: bool) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 2;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = if local_only {
        PortSpec::new(
            PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            PORT_ROLE_TEMPORAL,
        )
    } else {
        PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL)
    };
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "liminika_store_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn real_space_binding(scope: &str, name: &str, local_only: bool) -> [u8; 32] {
    compute_space_binding_blake3(
        &AuditedCryptoProvider::new(),
        scope,
        name,
        RootDomain::State,
        local_only,
    )
}

#[test]
fn test_100_epoch_decay_restart_roundtrip_and_corrupt_quarantine() {
    let root_dir = unique_temp_dir("decay100");
    let kp = SigningKeyPair::generate().expect("keygen");
    let verifying_key = kp.verifying_key();
    let store = TestSealedStore::new(
        root_dir.clone(),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireSignature(verifying_key),
    )
    .with_signing_key(kp);

    let topo = make_leaf_topology(true);
    let topo_crc = compute_topology_crc32(&topo);
    let bounds = default_bounds();
    let mut bbank = BoundBank::new(bounds, [8_000, 8_000]).unwrap();
    let _ = bbank.observe_all(&[30_000, 10_000], &[false, true]);
    assert!(bbank.summary().has_ceiling_or_fault());

    let mut tbank: TraceBank<RUNTIME_TRACE_CAP> = TraceBank::empty();
    let _ = tbank.deposit(TraceDeposit {
        id: 1,
        locality_sig: 0xAA_BB_CC_DD,
        policy_tag: PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        restrict_mask: RESTRICT_PINNED,
        amount_q7: 90,
        floor_q7: 40,
    });
    let _ = tbank.deposit(TraceDeposit {
        id: 2,
        locality_sig: 0x11_22_33_44,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
        amount_q7: 60,
        floor_q7: 0,
    });

    for _ in 0..100 {
        let _ = tbank.decay_all(2);
    }
    assert_eq!(tbank.active_count(), 1);
    assert_eq!(tbank.pinned_count(), 1);
    assert_eq!(tbank.get(0).unwrap().age_epochs, AgeEpochs::new(100));
    assert_eq!(tbank.get(0).unwrap().trace.level_q7, 90);

    let _ = tbank.deposit(TraceDeposit {
        id: 3,
        locality_sig: 0x55_66_77_88,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
        amount_q7: 40,
        floor_q7: 0,
    });

    let mut kstate = KernelState::new(8_000, 0);
    kstate.epoch_id = LogicalEpoch::new(100);
    kstate.residual_trace.deposit(32);

    let live = DormantSpaceState {
        meta: SpaceStateMeta {
            schema_version: LMNKL_SCHEMA_VERSION,
            origin_flags: STATE_META_FLAG_LOCAL_ONLY | STATE_META_FLAG_EVER_CONFIDENTIAL,
            logical_epoch_id: LogicalEpoch::new(100),
            last_active_unix_sec: WallClockSec::new(1_700_000_000),
            decay_unit_sec: DecayUnitSec::new(60),
            topology_crc32: topo_crc,
            last_seen_parent_epochs: [LogicalEpoch::ZERO; 4],
            bound_axis_count: liminika_runtime::RUNTIME_BOUND_AXES as u8,
            phase_window_bits: 0,
            last_pulse: BoundaryPulse::zeroed(),
        },
        kernel_state: kstate,
        trace_bank: tbank,
        bound_bank: bbank,
    };

    let bind = real_space_binding("decay100.lmnk", "space0", true);
    let expect_ok = StateLoadExpectation {
        topology_crc32: topo_crc,
        space_binding_blake3: bind,
        is_local_only: true,
        parent_count: 0,
    };
    let (saved_a, r1) = store
        .save_state_file("local/space0.lmnkl", bind, &live)
        .expect("save signed slot A");
    assert_eq!(
        r1,
        SaveReceipt {
            slot: SlotId::SlotA,
            save_seq: 1,
        }
    );
    assert!(saved_a.ends_with("space0.a.lmnkl"));
    assert!(saved_a.exists());

    // Second save alternates cleanly to slot B (save_seq = 2).
    let (saved_b, r2) = store
        .save_state_file("local/space0.lmnkl", bind, &live)
        .expect("save signed slot B");
    assert_eq!(
        r2,
        SaveReceipt {
            slot: SlotId::SlotB,
            save_seq: 2,
        }
    );
    assert!(saved_b.ends_with("space0.b.lmnkl"));
    assert!(saved_b.exists());

    let (mut reloaded, health) = store
        .load_state_file_for_space("local/space0.lmnkl", expect_ok)
        .expect("load verified")
        .expect("some state");
    assert_eq!(reloaded, live);
    assert_eq!(
        health,
        SlotHealth::Healthy {
            active_slot: SlotId::SlotB,
            save_seq: 2,
            used_recovery_only: false,
        }
    );
    assert!(reloaded.bound_bank.summary().has_ceiling_or_fault());

    let rollback_ticks = reloaded.apply_absence_decay(WallClockSec::new(1_699_999_000), 2, 0);
    assert_eq!(rollback_ticks, 0);
    assert_eq!(reloaded, live);

    let before_unpinned = reloaded.trace_bank.get(1).unwrap().trace.level_q7;
    let applied = reloaded.apply_absence_decay(WallClockSec::new(1_700_000_300), 2, 0);
    assert_eq!(applied, 5);
    assert_eq!(reloaded.trace_bank.get(0).unwrap().trace.level_q7, 90);
    assert!(reloaded.trace_bank.get(1).unwrap().trace.level_q7 < before_unpinned);

    // TopologyCrcMismatch fails closed inside inner LMNK while load() remains strictly read-only.
    let mismatch = store.load_state_file_for_space(
        "local/space0.lmnkl",
        StateLoadExpectation {
            topology_crc32: topo_crc ^ 0xFFFF,
            space_binding_blake3: bind,
            is_local_only: true,
            parent_count: 0,
        },
    );
    assert!(matches!(
        mismatch,
        Err(SlotSealError::StateIo(
            StateIoError::TopologyCrcMismatch { .. }
        ))
    ));
    assert!(saved_a.exists());
    assert!(saved_b.exists());

    // Simulated power loss corrupting Slot A -> read-only load returns Slot B + DegradedCorruptPeer
    // -> explicit N+1 heal repairs Slot A to save_seq = 3 on real NTFS.
    fs::write(&saved_a, b"TRUNCATED_POWER_LOSS").expect("corrupt slot A");
    let (degraded_state, degraded_health) = store
        .load_state_file_for_space("local/space0.lmnkl", expect_ok)
        .expect("degraded read-only load")
        .expect("present");
    assert_eq!(degraded_state, live);
    assert_eq!(
        degraded_health,
        SlotHealth::DegradedCorruptPeer {
            active_slot: SlotId::SlotB,
            corrupt_slot: SlotId::SlotA,
            save_seq: 2,
            used_recovery_only: false,
        }
    );
    assert_eq!(fs::read(&saved_a).unwrap(), b"TRUNCATED_POWER_LOSS");

    let healed = store
        .heal_degraded_slot("local/space0.lmnkl", expect_ok)
        .expect("explicit N+1 heal on real NTFS");
    assert_eq!(
        healed,
        SaveReceipt {
            slot: SlotId::SlotA,
            save_seq: 3,
        }
    );

    // Export SealedExportLease -> import rejects existing target -> clean import succeeds.
    let lease = store
        .export_sealed_capsule(
            HumanExportWitness::for_human_export(),
            "local/space0.lmnkl",
            expect_ok,
        )
        .expect("export lease");
    assert_eq!(
        store
            .import_sealed_export("local/space0.lmnkl", lease.as_bytes(), expect_ok)
            .unwrap_err(),
        SlotSealError::AlreadyExists
    );
    let imp_receipt = store
        .import_sealed_export("local/restored.lmnkl", lease.as_bytes(), expect_ok)
        .expect("import create_new");
    assert_eq!(
        imp_receipt,
        SaveReceipt {
            slot: SlotId::SlotA,
            save_seq: 3,
        }
    );
    let (restored_state, _) = store
        .load_state_file_for_space("local/restored.lmnkl", expect_ok)
        .expect("reload restored")
        .expect("present");
    assert_eq!(restored_state, live);

    // Explicit quarantine + 4-file Persistent Release erases .a, .b, .a.corrupt, .b.corrupt.
    store
        .quarantine_corrupt_slot("local/space0.lmnkl", SlotId::SlotB)
        .expect("explicit quarantine B");
    let corrupt_b = root_dir.join("local").join("space0.b.lmnkl.corrupt");
    assert!(corrupt_b.exists());
    assert!(!saved_b.exists());

    store
        .persistent_release_space("local/space0.lmnkl")
        .expect("4-file persistent release");
    assert!(!saved_a.exists());
    assert!(!saved_b.exists());
    assert!(!corrupt_b.exists());
    assert_eq!(
        store
            .load_state_file_for_space("local/space0.lmnkl", expect_ok)
            .unwrap(),
        None
    );

    let _ = fs::remove_dir_all(&root_dir);
}

#[test]
fn test_ephemeral_deny_epoch_parity_and_pager_disk_roundtrip() {
    let root_dir = unique_temp_dir("ephemeral_and_pager");
    let topo = make_leaf_topology(true);
    let topo_crc = compute_topology_crc32(&topo);
    let bounds = default_bounds();
    let bind = real_space_binding("root.lmnk", "root", true);

    // 1. Ephemeral TestSealedStore refuses disk persistence.
    let eph_store = TestSealedStore::new(
        root_dir.clone(),
        PersistenceMode::Ephemeral,
        IntegrityPolicy::AllowUnsigned,
    );
    let mut state = DormantSpaceState {
        meta: SpaceStateMeta {
            schema_version: LMNKL_SCHEMA_VERSION,
            origin_flags: STATE_META_FLAG_LOCAL_ONLY,
            logical_epoch_id: LogicalEpoch::new(9),
            last_active_unix_sec: WallClockSec::new(1_700_000_000),
            decay_unit_sec: DecayUnitSec::DISABLED,
            topology_crc32: topo_crc,
            last_seen_parent_epochs: [LogicalEpoch::ZERO; 4],
            bound_axis_count: liminika_runtime::RUNTIME_BOUND_AXES as u8,
            phase_window_bits: 0,
            last_pulse: BoundaryPulse::zeroed(),
        },
        kernel_state: KernelState::new(0, 0),
        trace_bank: TraceBank::empty(),
        bound_bank: BoundBank::new(bounds, [0, 0]).unwrap(),
    };
    assert_eq!(
        eph_store
            .save_state_file("state.lmnkl", bind, &state)
            .unwrap_err(),
        SlotSealError::EphemeralPersistDenied
    );

    // 2. 3-section epoch mismatch (SpaceStateMeta vs KernelState) fails closed on inner `.lmnkl`.
    state.kernel_state.epoch_id = LogicalEpoch::new(10);
    let encoded = encode_lmnkl_with_port(&state, &AuditedCryptoProvider, None)
        .expect("encode mismatched fixture");
    assert!(matches!(
        decode_lmnkl_for_space_with_port(
            &encoded,
            StateLoadExpectation {
                topology_crc32: topo_crc,
                space_binding_blake3: bind,
                is_local_only: true,
                parent_count: 0,
            },
            &IntegrityPolicy::RequireContentHash,
            &AuditedCryptoProvider,
            &AuditedCryptoProvider,
        ),
        Err(StateIoError::InvalidSectionPayload(_))
    ));

    // 3. PageManager wired to Box<TestSealedStore> flushes to .a.lmnkl and reloads across restart.
    let bp = GraphBlueprint {
        spaces: vec![SpaceBlueprint {
            name: "root".to_string(),
            parents: Vec::new(),
            required_parent_mask: 0,
            role_flags: PORT_ROLE_ANCHOR,
            temporal_kind: liminika_liminal::TemporalKind::Temporal,
            is_local_only: true,
            locality_sig_hint: 0xAA_BB_CC_DD,
            space_tag: 0,
            topology: topo,
            bound_specs: bounds,
            residual: default_residual(),
            page_locator: PageLocator {
                blueprint_rel: "root.lmnk".to_string(),
                state_rel: Some("local/root.lmnkl".to_string()),
            },
            executor_slot: None,
            absence_mode: Some(liminika_runtime::AbsenceClockMode::WallClockSec(
                DecayUnitSec::new(60),
            )),
            root_domain: None,
        }],
        cross_links: Vec::new(),
    };
    let kp = SigningKeyPair::generate().expect("keygen");
    let vk = kp.verifying_key();
    let store1 = TestSealedStore::new(
        root_dir.clone(),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireSignature(vk),
    )
    .with_signing_key(kp);
    let mut runtime1 = Runtime::new(
        &bp,
        Box::new(store1),
        4,
        DecayUnitSec::new(60),
        WallClockSec::new(1_700_000_000),
    )
    .expect("runtime1");
    let telemetry = StaticTelemetrySource::new([5_000, 4_000]);
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::new(0b01, 0b01, 0);
    input.observations[0].lacuna_code = Lacuna::Interior.code();
    input.observations[0].confidence_q7 = 96;
    let mut budget = StepBudget::new(2);
    let _ = runtime1
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &input,
                query_sig: 0xAA_BB_CC_DD,
                telemetry: &telemetry,
                hop_budget: &mut budget,
                now_unix_sec: WallClockSec::new(1_700_000_000),
            },
            None,
        )
        .expect("step1");
    assert_eq!(runtime1.flush_all().expect("flush"), 1);
    assert!(root_dir.join("local").join("root.a.lmnkl").exists());

    let store2 = TestSealedStore::new(
        root_dir.clone(),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireSignature(vk),
    );
    let mut runtime2 = Runtime::new(
        &bp,
        Box::new(store2),
        4,
        DecayUnitSec::new(60),
        WallClockSec::new(1_700_000_120),
    )
    .expect("runtime2");
    let mut budget2 = StepBudget::new(2);
    let rep2 = runtime2
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &input,
                query_sig: 0xAA_BB_CC_DD,
                telemetry: &telemetry,
                hop_budget: &mut budget2,
                now_unix_sec: WallClockSec::new(1_700_000_120),
            },
            None,
        )
        .expect("step2 after disk reload");
    assert_eq!(rep2.pulse.epoch_id, LogicalEpoch::new(2));

    let _ = fs::remove_dir_all(&root_dir);
}

#[test]
fn local_state_store_cleans_stale_tmp_and_preserves_target_on_rename_error() {
    let root_dir = unique_temp_dir("atomic_tmp_guard");
    let store = TestSealedStore::new(
        root_dir.clone(),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
    );
    let topo = make_leaf_topology(true);
    let topo_crc = compute_topology_crc32(&topo);
    let bind = real_space_binding("tmp.lmnk", "space", true);
    let make_state = |epoch: u32| {
        let mut ks = KernelState::new(0, 0);
        ks.epoch_id = LogicalEpoch::new(epoch);
        let mut pulse = BoundaryPulse::zeroed();
        pulse.epoch_id = LogicalEpoch::new(epoch);
        DormantSpaceState {
            meta: SpaceStateMeta {
                schema_version: LMNKL_SCHEMA_VERSION,
                origin_flags: STATE_META_FLAG_LOCAL_ONLY,
                logical_epoch_id: LogicalEpoch::new(epoch),
                last_active_unix_sec: WallClockSec::new(1_700_000_000),
                decay_unit_sec: DecayUnitSec::DISABLED,
                topology_crc32: topo_crc,
                last_seen_parent_epochs: [LogicalEpoch::ZERO; 4],
                bound_axis_count: liminika_runtime::RUNTIME_BOUND_AXES as u8,
                phase_window_bits: 0,
                last_pulse: pulse,
            },
            kernel_state: ks,
            trace_bank: TraceBank::empty(),
            bound_bank: BoundBank::new(default_bounds(), [0, 0]).unwrap(),
        }
    };
    let expect_local = StateLoadExpectation {
        topology_crc32: topo_crc,
        space_binding_blake3: bind,
        is_local_only: true,
        parent_count: 0,
    };
    let state = make_state(1);

    // 1. Pre-existing regular stale `.a.lmnkl.tmp` is cleaned and replaced without orphan `.tmp`.
    let target_a = root_dir.join("local").join("space.a.lmnkl");
    fs::create_dir_all(target_a.parent().unwrap()).expect("mkdir");
    let tmp_path_a = root_dir.join("local").join("space.a.lmnkl.tmp");
    fs::write(&tmp_path_a, b"stale-temp-bytes").expect("write stale tmp");
    let (saved_a, r1) = store
        .save_state_file("local/space.lmnkl", bind, &state)
        .expect("save over stale tmp");
    assert_eq!(r1.slot, SlotId::SlotA);
    assert_eq!(saved_a, target_a);
    assert!(!tmp_path_a.exists());
    let (loaded, _) = store
        .load_state_file_for_space("local/space.lmnkl", expect_local)
        .expect("load")
        .expect("some state");
    assert_eq!(loaded.meta.logical_epoch_id, LogicalEpoch::new(1));

    // 2. Second save alternates to `.b.lmnkl` cleanly and leaves no orphan `.tmp`.
    let state2 = make_state(2);
    let (saved_b, r2) = store
        .save_state_file("local/space.lmnkl", bind, &state2)
        .expect("second alternating save");
    assert_eq!(r2.slot, SlotId::SlotB);
    assert!(saved_b.ends_with("space.b.lmnkl"));
    let (loaded2, _) = store
        .load_state_file_for_space("local/space.lmnkl", expect_local)
        .expect("load2")
        .expect("some state2");
    assert_eq!(loaded2.meta.logical_epoch_id, LogicalEpoch::new(2));

    // 3. If next target slot's `.tmp` is a symlink on Unix, save fails closed without following it.
    #[cfg(unix)]
    {
        let outside = root_dir.join("local").join("victim.bin");
        fs::write(&outside, b"untouched").expect("write victim");
        std::os::unix::fs::symlink(&outside, &tmp_path_a).expect("symlink");
        let err = store
            .save_state_file("local/space.lmnkl", bind, &state2)
            .unwrap_err();
        assert!(matches!(
            err,
            SlotSealError::PathGuard(liminika_runtime::PathGuardError::SymlinkComponent { .. })
        ));
        assert_eq!(fs::read(&outside).unwrap(), b"untouched");
        let _ = fs::remove_file(&tmp_path_a);
    }

    let _ = fs::remove_dir_all(&root_dir);
}

#[test]
fn corrupt_quarantine_refuses_symlink_reparse_or_directory_destination() {
    let root_dir = unique_temp_dir("corrupt_symlink_guard");
    let store = TestSealedStore::new(
        root_dir.clone(),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
    );
    let topo = make_leaf_topology(true);
    let topo_crc = compute_topology_crc32(&topo);
    let bind = real_space_binding("quarantine.lmnk", "q", true);
    let mut ks = KernelState::new(0, 0);
    ks.epoch_id = LogicalEpoch::new(3);
    let mut pulse = BoundaryPulse::zeroed();
    pulse.epoch_id = LogicalEpoch::new(3);
    let state = DormantSpaceState {
        meta: SpaceStateMeta {
            schema_version: LMNKL_SCHEMA_VERSION,
            origin_flags: STATE_META_FLAG_LOCAL_ONLY,
            logical_epoch_id: LogicalEpoch::new(3),
            last_active_unix_sec: WallClockSec::new(1_700_000_000),
            decay_unit_sec: DecayUnitSec::DISABLED,
            topology_crc32: topo_crc,
            last_seen_parent_epochs: [LogicalEpoch::ZERO; 4],
            bound_axis_count: liminika_runtime::RUNTIME_BOUND_AXES as u8,
            phase_window_bits: 0,
            last_pulse: pulse,
        },
        kernel_state: ks,
        trace_bank: TraceBank::empty(),
        bound_bank: BoundBank::new(default_bounds(), [0, 0]).unwrap(),
    };

    // 1. Pre-existing directory at `.a.lmnkl.corrupt` is never removed or overwritten on quarantine.
    let (dir_target, _) = store
        .save_state_file("local/dir_case.lmnkl", bind, &state)
        .expect("save dir_case");
    let dir_corrupt = root_dir.join("local").join("dir_case.a.lmnkl.corrupt");
    fs::create_dir_all(&dir_corrupt).expect("mkdir .corrupt");
    let marker = dir_corrupt.join("keep.txt");
    fs::write(&marker, b"keep").expect("write marker");
    store
        .quarantine_corrupt_slot("local/dir_case.lmnkl", SlotId::SlotA)
        .expect("quarantine call");
    assert!(
        dir_target.exists(),
        "target must stay intact when .corrupt is a dir"
    );
    assert_eq!(fs::read(&marker).unwrap(), b"keep");

    // 2. Unix symlink at `.a.lmnkl.corrupt` is refused without overwriting the symlink target.
    #[cfg(unix)]
    {
        let (sym_target, _) = store
            .save_state_file("local/sym_case.lmnkl", bind, &state)
            .expect("save sym_case");
        let victim = root_dir.join("local").join("corrupt_victim.bin");
        fs::write(&victim, b"victim-untouched").expect("write victim");
        let sym_corrupt = root_dir.join("local").join("sym_case.a.lmnkl.corrupt");
        std::os::unix::fs::symlink(&victim, &sym_corrupt).expect("symlink .corrupt");
        store
            .quarantine_corrupt_slot("local/sym_case.lmnkl", SlotId::SlotA)
            .expect("quarantine call");
        assert_eq!(fs::read(&victim).unwrap(), b"victim-untouched");
        assert!(
            sym_target.exists(),
            "quarantine must refuse to rename over a .corrupt symlink"
        );
        assert!(
            fs::symlink_metadata(&sym_corrupt)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        let _ = fs::remove_file(&sym_corrupt);
    }

    // 3. Windows junction at `.a.lmnkl.corrupt` (when permitted by the host environment) is refused.
    #[cfg(windows)]
    {
        let (junc_target, _) = store
            .save_state_file("local/junc_case.lmnkl", bind, &state)
            .expect("save junc_case");
        let victim_dir = root_dir.join("local").join("junc_victim_dir");
        fs::create_dir_all(&victim_dir).expect("mkdir victim_dir");
        let victim_file = victim_dir.join("sentinel.txt");
        fs::write(&victim_file, b"junction-untouched").expect("write sentinel");
        let junc_corrupt = root_dir.join("local").join("junc_case.a.lmnkl.corrupt");
        let mklink = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &junc_corrupt.to_string_lossy(),
                &victim_dir.to_string_lossy(),
            ])
            .output();
        if mklink.is_ok_and(|o| o.status.success()) {
            store
                .quarantine_corrupt_slot("local/junc_case.lmnkl", SlotId::SlotA)
                .expect("quarantine call");
            assert_eq!(fs::read(&victim_file).unwrap(), b"junction-untouched");
            assert!(
                junc_target.exists(),
                "quarantine must refuse to rename over a .corrupt junction"
            );
            let _ = fs::remove_dir(&junc_corrupt);
        }
    }

    let _ = fs::remove_dir_all(&root_dir);
}

#[test]
fn confidential_lmnkl_downgrade_barrier_integration_roundtrip() {
    use liminika_liminal::{POLICY_TAG_SECRET, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS};

    let root_dir = unique_temp_dir("downgrade_barrier");
    let topo = make_leaf_topology(true);
    let topo_crc = compute_topology_crc32(&topo);
    let bounds = default_bounds();
    let bind = real_space_binding("barrier.lmnk", "confined", true);
    let mut wrong_bind = bind;
    wrong_bind[0] ^= 0xFF;

    let mut last_pulse = BoundaryPulse::zeroed();
    last_pulse.active_tag_mask = POLICY_TAG_SECRET;
    last_pulse.taint_restrict_mask = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
    let mut ks = KernelState::new(4, 0);
    ks.epoch_id = LogicalEpoch::new(4);

    let state = DormantSpaceState {
        meta: SpaceStateMeta {
            schema_version: LMNKL_SCHEMA_VERSION,
            origin_flags: STATE_META_FLAG_LOCAL_ONLY | STATE_META_FLAG_EVER_CONFIDENTIAL,
            logical_epoch_id: LogicalEpoch::new(4),
            last_active_unix_sec: WallClockSec::new(1_770_000_000),
            decay_unit_sec: DecayUnitSec::DISABLED,
            topology_crc32: topo_crc,
            last_seen_parent_epochs: [LogicalEpoch::ZERO; 4],
            bound_axis_count: liminika_runtime::RUNTIME_BOUND_AXES as u8,
            phase_window_bits: 0,
            last_pulse,
        },
        kernel_state: ks,
        trace_bank: TraceBank::empty(),
        bound_bank: BoundBank::new(bounds, [0, 0]).unwrap(),
    };
    assert!(state.has_confidential_markers());

    let expect_public = StateLoadExpectation {
        topology_crc32: topo_crc,
        space_binding_blake3: bind,
        is_local_only: false,
        parent_count: 0,
    };
    let expect_local = StateLoadExpectation {
        topology_crc32: topo_crc,
        space_binding_blake3: bind,
        is_local_only: true,
        parent_count: 0,
    };
    let expect_wrong_bind = StateLoadExpectation {
        topology_crc32: topo_crc,
        space_binding_blake3: wrong_bind,
        is_local_only: true,
        parent_count: 0,
    };

    let raw = encode_lmnkl_with_port(&state, &AuditedCryptoProvider, None)
        .expect("encode inner confidential state");
    assert_eq!(
        decode_lmnkl_for_space_with_port(
            &raw,
            expect_public,
            &IntegrityPolicy::RequireContentHash,
            &AuditedCryptoProvider,
            &AuditedCryptoProvider,
        )
        .unwrap_err(),
        StateIoError::ConfidentialDowngradeDenied
    );
    let ok = decode_lmnkl_for_space_with_port(
        &raw,
        expect_local,
        &IntegrityPolicy::RequireContentHash,
        &AuditedCryptoProvider,
        &AuditedCryptoProvider,
    )
    .expect("local_only space accepts confidential state");
    assert!(ok.has_confidential_markers());

    let store = TestSealedStore::new(
        root_dir.clone(),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
    );
    let (saved, _) = store
        .save_state_file("local/confined.lmnkl", bind, &state)
        .expect("save confidential slot");
    // Downgrade denial and space-binding mismatch MUST leave the valid slot untouched.
    assert_eq!(
        store
            .load_state_file_for_space("local/confined.lmnkl", expect_public)
            .unwrap_err(),
        SlotSealError::StateIo(StateIoError::ConfidentialDowngradeDenied)
    );
    assert!(saved.exists());
    assert_eq!(
        store
            .load_state_file_for_space("local/confined.lmnkl", expect_wrong_bind)
            .unwrap_err(),
        SlotSealError::SpaceBindingMismatch
    );
    assert!(saved.exists());
    let (loaded, _) = store
        .load_state_file_for_space("local/confined.lmnkl", expect_local)
        .expect("local_only reload succeeds")
        .expect("saved state exists");
    assert_eq!(loaded.meta.logical_epoch_id, LogicalEpoch::new(4));

    let _ = fs::remove_dir_all(&root_dir);
}

#[test]
fn storage_error_matrix_covers_all_four_fail_closed_variants() {
    let root_dir = unique_temp_dir("storage_err_matrix");
    fs::create_dir_all(&root_dir).expect("create root dir");

    let store = liminika_kit::open_fs_slot_store(&root_dir).expect("open FsSlotStore");
    let nonce = OsNonceSource::new();

    // 1. PathGuard: parent-traversal relative path rejected before any I/O.
    let err_pg = store
        .write_confined_slot_atomic("../escape_canary.bin", b"hi", false)
        .unwrap_err();
    assert!(matches!(
        err_pg,
        liminika_runtime::StorageError::PathGuard(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::EmptyOrTraversalSegment
        ))
    ));
    assert!(!format!("{err_pg}").contains("escape_canary"));
    assert!(!format!("{err_pg:?}").contains("escape_canary"));

    // 2. AlreadyExists: overwrite == false fails closed on existing regular file.
    store
        .write_confined_slot_atomic("slot_canary.bin", b"0123456789", true)
        .expect("write");
    let target = root_dir.join("slot_canary.bin");
    let err_exists = write_atomic_local_file(&target, b"new", false, &nonce).unwrap_err();
    assert_eq!(err_exists, liminika_runtime::StorageError::AlreadyExists);
    assert!(!format!("{err_exists}").contains("slot_canary"));

    // 3. LimitExceeded: reading above max_bytes fails closed without truncating.
    let err_limit = store.read_confined_slot("slot_canary.bin", 4).unwrap_err();
    assert_eq!(err_limit, liminika_runtime::StorageError::LimitExceeded);
    assert!(!format!("{err_limit}").contains("slot_canary"));

    // 4. TransientIo: reading a missing regular file returns coarse ErrorKind with zero path leak.
    let err_io = read_bounded_file(&root_dir.join("missing_canary.bin"), 64).unwrap_err();
    assert_eq!(
        err_io,
        liminika_runtime::StorageError::TransientIo(std::io::ErrorKind::NotFound)
    );
    assert!(!format!("{err_io}").contains("missing_canary"));
    assert!(!format!("{err_io:?}").contains("missing_canary"));

    let _ = fs::remove_dir_all(&root_dir);
}
