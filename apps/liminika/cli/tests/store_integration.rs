// name: apps/liminika/cli/tests/store_integration.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Disk-backed persistence and cryptographic integrity integration proofs over
//! `liminika-runtime` + `platform/{fs,crypto}`:
//! 1. 100-generation absence decay + Ed25519-signed `.lmnkl` restart roundtrip via `LocalStateStore`
//!    + wall-clock absence decay + clock-rollback safety + `.corrupt` quarantine.
//! 2. `LocalStateStore` ephemeral persistence hard-denial.
//! 3. 4-section epoch mismatch (`HostMeta` vs `KernelState`) fail-closed rejection on `.lmnkl` decode.
//! 4. End-to-end `DomainRuntime` wired to `Box::new(LocalStateStore)` restart roundtrip.

mod common;

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use liminika_core::{BoundBank, PendingMap, TraceBank, TraceDeposit};
use liminika_kernel::{
    ChannelFace, ChannelMaskSpec, KernelInput, KernelMode, KernelState, LANE_FLAG_BYPASS_OK,
    LaneSpec, MIN_OVERLAP_BITS, PORT_ROLE_ANCHOR, PORT_ROLE_TEMPORAL, PhysicalBoundSpec, PortSpec,
    ResidualPolicy, SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{
    AgeEpochs, BoundaryPulse, Lacuna, LogicalEpoch, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD,
    PolicyTag, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame, TagClause,
};
use liminika_platform_crypto::{
    OsNonceSource, SigningKeyPair, decode_lmnkl_for_space, encode_lmnkl,
};
use liminika_platform_fs::{
    LocalFileIoError, read_confined_regular_file, write_atomic_confined_file,
    write_atomic_local_file,
};
use liminika_runtime::{
    DecayUnitSec, DomainRuntime, DomainStepRequest, DormantSpaceState, GraphBlueprint,
    HOST_BOUND_AXES, HOST_META_FLAG_EVER_CONFIDENTIAL, HOST_META_FLAG_LOCAL_ONLY, HOST_PENDING_CAP,
    HOST_TRACE_CAP, HostMeta, IntegrityPolicy, LMNKL_SCHEMA_VERSION, PageLocator, PathGuardError,
    PathSyntaxReason, PersistenceMode, SpaceBlueprint, SpaceId, StateIoError, StateLoadExpectation,
    StaticTelemetrySource, WallClockSec, compute_topology_crc32,
};

use common::LocalStateStore;

fn default_bounds() -> [PhysicalBoundSpec; HOST_BOUND_AXES] {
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

#[test]
fn test_100_epoch_decay_restart_roundtrip_and_corrupt_quarantine() {
    let root_dir = unique_temp_dir("evap100");
    let kp = SigningKeyPair::generate().expect("keygen");
    let verifying_key = kp.verifying_key();
    let store = LocalStateStore::new(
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

    let mut tbank: TraceBank<HOST_TRACE_CAP> = TraceBank::empty();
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
    let mut hmap: PendingMap<HOST_PENDING_CAP> = PendingMap::empty();
    let mut budget = StepBudget::new(4);
    let shape = ChannelMaskSpec::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
    let pred = ChannelFace::actual(7, shape, PolicyTag::NONE, 0, 50, 0x55_66_77_88)
        .unwrap()
        .abstract_upward(&mut budget, 2)
        .unwrap();
    assert!(hmap.retain_predicted(pred, LogicalEpoch::new(100)));
    let _ = hmap.tick_decay(2);

    let mut kstate = KernelState::new(8_000, 0);
    kstate.epoch_id = LogicalEpoch::new(100);
    kstate.residual_trace.deposit(32);

    let live = DormantSpaceState {
        meta: HostMeta {
            schema_version: LMNKL_SCHEMA_VERSION,
            origin_flags: HOST_META_FLAG_LOCAL_ONLY | HOST_META_FLAG_EVER_CONFIDENTIAL,
            logical_epoch_id: LogicalEpoch::new(100),
            last_active_unix_sec: WallClockSec::new(1_700_000_000),
            decay_unit_sec: DecayUnitSec::new(60),
            topology_crc32: topo_crc,
            space_binding_crc32: 0x1122_3344,
            last_seen_parent_epoch: LogicalEpoch::ZERO,
            phase_window_bits: 0,
            last_pulse: BoundaryPulse::zeroed(),
        },
        kernel_state: kstate,
        trace_bank: tbank,
        bound_bank: bbank,
        pending_map: hmap,
    };

    let expect_ok = StateLoadExpectation {
        topology_crc32: topo_crc,
        space_binding_crc32: 0x1122_3344,
        is_local_only: true,
    };
    let saved_path = store
        .save_state_file("local/space0.lmnkl", &live)
        .expect("save signed .lmnkl");
    assert!(saved_path.exists());

    let mut reloaded = store
        .load_state_file_for_space("local/space0.lmnkl", expect_ok)
        .expect("load verified")
        .expect("some state");
    assert_eq!(reloaded, live);
    assert!(reloaded.bound_bank.summary().has_ceiling_or_fault());

    let rollback_ticks = reloaded.apply_absence_decay(WallClockSec::new(1_699_999_000), 2, 0);
    assert_eq!(rollback_ticks, 0);
    assert_eq!(reloaded, live);

    let before_unpinned = reloaded.trace_bank.get(1).unwrap().trace.level_q7;
    let applied = reloaded.apply_absence_decay(WallClockSec::new(1_700_000_300), 2, 0);
    assert_eq!(applied, 5);
    assert_eq!(reloaded.trace_bank.get(0).unwrap().trace.level_q7, 90);
    assert!(reloaded.trace_bank.get(1).unwrap().trace.level_q7 < before_unpinned);

    let mismatch = store.load_state_file_for_space(
        "local/space0.lmnkl",
        StateLoadExpectation {
            topology_crc32: topo_crc ^ 0xFFFF,
            space_binding_crc32: 0x1122_3344,
            is_local_only: true,
        },
    );
    assert!(matches!(
        mismatch,
        Err(StateIoError::TopologyCrcMismatch { .. })
    ));
    let corrupt_path = root_dir.join("local/space0.lmnkl.corrupt");
    assert!(corrupt_path.exists());
    assert!(!saved_path.exists());

    let _ = fs::remove_dir_all(&root_dir);
}

#[test]
fn test_ephemeral_deny_epoch_parity_and_pager_disk_roundtrip() {
    let root_dir = unique_temp_dir("ephemeral_and_pager");
    let topo = make_leaf_topology(true);
    let topo_crc = compute_topology_crc32(&topo);
    let bounds = default_bounds();

    // 1. Ephemeral LocalStateStore refuses disk persistence.
    let eph_store = LocalStateStore::new(
        root_dir.clone(),
        PersistenceMode::Ephemeral,
        IntegrityPolicy::AllowUnsigned,
    );
    let mut state = DormantSpaceState {
        meta: HostMeta {
            schema_version: LMNKL_SCHEMA_VERSION,
            origin_flags: HOST_META_FLAG_LOCAL_ONLY,
            logical_epoch_id: LogicalEpoch::new(9),
            last_active_unix_sec: WallClockSec::new(1_700_000_000),
            decay_unit_sec: DecayUnitSec::DISABLED,
            topology_crc32: topo_crc,
            space_binding_crc32: 0x2233_4455,
            last_seen_parent_epoch: LogicalEpoch::ZERO,
            phase_window_bits: 0,
            last_pulse: BoundaryPulse::zeroed(),
        },
        kernel_state: KernelState::new(0, 0),
        trace_bank: TraceBank::empty(),
        bound_bank: BoundBank::new(bounds, [0, 0]).unwrap(),
        pending_map: PendingMap::empty(),
    };
    assert_eq!(
        eph_store
            .save_state_file("state.lmnkl", &state)
            .unwrap_err(),
        StateIoError::EphemeralPersistDenied
    );

    // 2. 4-section epoch mismatch (HostMeta vs KernelState) fails closed on `.lmnkl` decode.
    state.kernel_state.epoch_id = LogicalEpoch::new(10);
    let encoded = encode_lmnkl(&state, None).expect("encode mismatched fixture");
    assert!(matches!(
        decode_lmnkl_for_space(
            &encoded,
            StateLoadExpectation {
                topology_crc32: topo_crc,
                space_binding_crc32: 0x2233_4455,
                is_local_only: true,
            },
            &IntegrityPolicy::RequireContentHash
        ),
        Err(StateIoError::InvalidSectionPayload(_))
    ));

    // 3. PageManager wired to Box<LocalStateStore> flushes and reloads cleanly across restart.
    let bp = GraphBlueprint {
        spaces: vec![SpaceBlueprint {
            name: "root".to_string(),
            parent: None,
            parent_port: 0,
            role_flags: PORT_ROLE_ANCHOR,
            temporal_kind: liminika_liminal::TemporalKind::Temporal,
            is_local_only: true,
            locality_sig_hint: 0xAA_BB_CC_DD,
            domain_tag: 0,
            topology: topo,
            bound_specs: bounds,
            residual: default_residual(),
            page_locator: PageLocator {
                blueprint_rel: "root.lmnk".to_string(),
                state_rel: Some("local/root.lmnkl".to_string()),
            },
            executor_slot: None,
            absence_mode: Some(liminika_runtime::AbsenceClockMode::HostPhysicalSec(
                DecayUnitSec::new(60),
            )),
        }],
        cross_links: Vec::new(),
    };
    let kp = SigningKeyPair::generate().expect("keygen");
    let vk = kp.verifying_key();
    let store1 = LocalStateStore::new(
        root_dir.clone(),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireSignature(vk),
    )
    .with_signing_key(kp);
    let mut runtime1 = DomainRuntime::new(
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
        .step_domain(
            DomainStepRequest {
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
    assert!(root_dir.join("local/root.lmnkl").exists());

    let store2 = LocalStateStore::new(
        root_dir.clone(),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireSignature(vk),
    );
    let mut runtime2 = DomainRuntime::new(
        &bp,
        Box::new(store2),
        4,
        DecayUnitSec::new(60),
        WallClockSec::new(1_700_000_120),
    )
    .expect("runtime2");
    let mut budget2 = StepBudget::new(2);
    let rep2 = runtime2
        .step_domain(
            DomainStepRequest {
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
    let store = LocalStateStore::new(
        root_dir.clone(),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
    );
    let topo = make_leaf_topology(true);
    let topo_crc = compute_topology_crc32(&topo);
    let make_state = |epoch: u32| {
        let mut ks = KernelState::new(0, 0);
        ks.epoch_id = LogicalEpoch::new(epoch);
        let mut pulse = BoundaryPulse::zeroed();
        pulse.epoch_id = LogicalEpoch::new(epoch);
        DormantSpaceState {
            meta: HostMeta {
                schema_version: LMNKL_SCHEMA_VERSION,
                origin_flags: HOST_META_FLAG_LOCAL_ONLY,
                logical_epoch_id: LogicalEpoch::new(epoch),
                last_active_unix_sec: WallClockSec::new(1_700_000_000),
                decay_unit_sec: DecayUnitSec::DISABLED,
                topology_crc32: topo_crc,
                space_binding_crc32: 0x3344_5566,
                last_seen_parent_epoch: LogicalEpoch::ZERO,
                phase_window_bits: 0,
                last_pulse: pulse,
            },
            kernel_state: ks,
            trace_bank: TraceBank::empty(),
            bound_bank: BoundBank::new(default_bounds(), [0, 0]).unwrap(),
            pending_map: PendingMap::empty(),
        }
    };
    let expect_local = StateLoadExpectation {
        topology_crc32: topo_crc,
        space_binding_crc32: 0x3344_5566,
        is_local_only: true,
    };
    let state = make_state(1);

    // 1. Pre-existing regular stale `.tmp` is cleaned and replaced cleanly without orphan `.tmp`.
    let target = root_dir.join("local/space.lmnkl");
    fs::create_dir_all(target.parent().unwrap()).expect("mkdir");
    let tmp_path = root_dir.join("local/space.lmnkl.tmp");
    fs::write(&tmp_path, b"stale-temp-bytes").expect("write stale tmp");
    let saved = store
        .save_state_file("local/space.lmnkl", &state)
        .expect("save over stale tmp");
    assert_eq!(saved, target);
    assert!(!tmp_path.exists());
    let loaded = store
        .load_state_file_for_space("local/space.lmnkl", expect_local)
        .expect("load")
        .expect("some state");
    assert_eq!(loaded.meta.logical_epoch_id, LogicalEpoch::new(1));

    // 2. Overwriting an existing state file succeeds cleanly and leaves no orphan `.tmp`.
    let state2 = make_state(2);
    store
        .save_state_file("local/space.lmnkl", &state2)
        .expect("overwrite save");
    assert!(!tmp_path.exists());
    let loaded2 = store
        .load_state_file_for_space("local/space.lmnkl", expect_local)
        .expect("load2")
        .expect("some state2");
    assert_eq!(loaded2.meta.logical_epoch_id, LogicalEpoch::new(2));

    // 3. If `.tmp` is a symlink on Unix, save fails closed without following it.
    #[cfg(unix)]
    {
        let outside = root_dir.join("local/victim.bin");
        fs::write(&outside, b"untouched").expect("write victim");
        std::os::unix::fs::symlink(&outside, &tmp_path).expect("symlink");
        let err = store
            .save_state_file("local/space.lmnkl", &state2)
            .unwrap_err();
        assert!(matches!(
            err,
            StateIoError::PathGuard(liminika_runtime::PathGuardError::SymlinkComponent { .. })
        ));
        assert_eq!(fs::read(&outside).unwrap(), b"untouched");
        let _ = fs::remove_file(&tmp_path);
    }

    let _ = fs::remove_dir_all(&root_dir);
}

#[test]
fn corrupt_quarantine_refuses_symlink_reparse_or_directory_destination() {
    let root_dir = unique_temp_dir("corrupt_symlink_guard");
    let store = LocalStateStore::new(
        root_dir.clone(),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
    );
    let topo = make_leaf_topology(true);
    let topo_crc = compute_topology_crc32(&topo);
    let mut ks = KernelState::new(0, 0);
    ks.epoch_id = LogicalEpoch::new(3);
    let mut pulse = BoundaryPulse::zeroed();
    pulse.epoch_id = LogicalEpoch::new(3);
    let state = DormantSpaceState {
        meta: HostMeta {
            schema_version: LMNKL_SCHEMA_VERSION,
            origin_flags: HOST_META_FLAG_LOCAL_ONLY,
            logical_epoch_id: LogicalEpoch::new(3),
            last_active_unix_sec: WallClockSec::new(1_700_000_000),
            decay_unit_sec: DecayUnitSec::DISABLED,
            topology_crc32: topo_crc,
            space_binding_crc32: 0x4455_6677,
            last_seen_parent_epoch: LogicalEpoch::ZERO,
            phase_window_bits: 0,
            last_pulse: pulse,
        },
        kernel_state: ks,
        trace_bank: TraceBank::empty(),
        bound_bank: BoundBank::new(default_bounds(), [0, 0]).unwrap(),
        pending_map: PendingMap::empty(),
    };
    let mismatch_expect = StateLoadExpectation {
        topology_crc32: topo_crc ^ 0xFFFF,
        space_binding_crc32: 0x4455_6677,
        is_local_only: true,
    };

    // 1. Pre-existing directory at `.corrupt` is never removed or overwritten on quarantine.
    let dir_target = store
        .save_state_file("local/dir_case.lmnkl", &state)
        .expect("save dir_case");
    let dir_corrupt = root_dir.join("local/dir_case.lmnkl.corrupt");
    fs::create_dir_all(&dir_corrupt).expect("mkdir .corrupt");
    let marker = dir_corrupt.join("keep.txt");
    fs::write(&marker, b"keep").expect("write marker");
    let err = store.load_state_file_for_space("local/dir_case.lmnkl", mismatch_expect);
    assert!(matches!(err, Err(StateIoError::TopologyCrcMismatch { .. })));
    assert!(
        dir_target.exists(),
        "target must stay intact when .corrupt is a dir"
    );
    assert_eq!(fs::read(&marker).unwrap(), b"keep");

    // 2. Unix symlink at `.corrupt` is refused without overwriting the symlink target.
    #[cfg(unix)]
    {
        let sym_target = store
            .save_state_file("local/sym_case.lmnkl", &state)
            .expect("save sym_case");
        let victim = root_dir.join("local/corrupt_victim.bin");
        fs::write(&victim, b"victim-untouched").expect("write victim");
        let sym_corrupt = root_dir.join("local/sym_case.lmnkl.corrupt");
        std::os::unix::fs::symlink(&victim, &sym_corrupt).expect("symlink .corrupt");
        let err = store.load_state_file_for_space("local/sym_case.lmnkl", mismatch_expect);
        assert!(matches!(err, Err(StateIoError::TopologyCrcMismatch { .. })));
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

    // 3. Windows junction at `.corrupt` (when permitted by the host environment) is refused.
    #[cfg(windows)]
    {
        let junc_target = store
            .save_state_file("local/junc_case.lmnkl", &state)
            .expect("save junc_case");
        let victim_dir = root_dir.join("local/junc_victim_dir");
        fs::create_dir_all(&victim_dir).expect("mkdir victim_dir");
        let victim_file = victim_dir.join("sentinel.txt");
        fs::write(&victim_file, b"junction-untouched").expect("write sentinel");
        let junc_corrupt = root_dir.join("local/junc_case.lmnkl.corrupt");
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
            let err = store.load_state_file_for_space("local/junc_case.lmnkl", mismatch_expect);
            assert!(matches!(err, Err(StateIoError::TopologyCrcMismatch { .. })));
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
    let bind_crc = 0x5566_7788u32;

    let mut last_pulse = BoundaryPulse::zeroed();
    last_pulse.active_tag_mask = POLICY_TAG_SECRET;
    last_pulse.taint_restrict_mask = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
    let mut ks = KernelState::new(4, 0);
    ks.epoch_id = LogicalEpoch::new(4);

    let state = DormantSpaceState {
        meta: HostMeta {
            schema_version: LMNKL_SCHEMA_VERSION,
            origin_flags: HOST_META_FLAG_LOCAL_ONLY | HOST_META_FLAG_EVER_CONFIDENTIAL,
            logical_epoch_id: LogicalEpoch::new(4),
            last_active_unix_sec: WallClockSec::new(1_770_000_000),
            decay_unit_sec: DecayUnitSec::DISABLED,
            topology_crc32: topo_crc,
            space_binding_crc32: bind_crc,
            last_seen_parent_epoch: LogicalEpoch::ZERO,
            phase_window_bits: 0,
            last_pulse,
        },
        kernel_state: ks,
        trace_bank: TraceBank::empty(),
        bound_bank: BoundBank::new(bounds, [0, 0]).unwrap(),
        pending_map: PendingMap::empty(),
    };
    assert!(state.has_confidential_markers());

    let expect_public = StateLoadExpectation {
        topology_crc32: topo_crc,
        space_binding_crc32: bind_crc,
        is_local_only: false,
    };
    let expect_local = StateLoadExpectation {
        topology_crc32: topo_crc,
        space_binding_crc32: bind_crc,
        is_local_only: true,
    };
    let expect_wrong_bind = StateLoadExpectation {
        topology_crc32: topo_crc,
        space_binding_crc32: bind_crc ^ 0xFF,
        is_local_only: true,
    };

    let raw = encode_lmnkl(&state, None).expect("encode confidential state");
    assert_eq!(
        decode_lmnkl_for_space(&raw, expect_public, &IntegrityPolicy::RequireContentHash)
            .unwrap_err(),
        StateIoError::ConfidentialDowngradeDenied
    );
    assert!(matches!(
        decode_lmnkl_for_space(
            &raw,
            expect_wrong_bind,
            &IntegrityPolicy::RequireContentHash
        ),
        Err(StateIoError::SpaceBindingCrcMismatch { .. })
    ));
    let ok = decode_lmnkl_for_space(&raw, expect_local, &IntegrityPolicy::RequireContentHash)
        .expect("local_only space accepts confidential state");
    assert!(ok.has_confidential_markers());

    let store = LocalStateStore::new(
        root_dir.clone(),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
    );
    let saved = store
        .save_state_file("local/vault.lmnkl", &state)
        .expect("save confidential state");
    // Downgrade denial and binding mismatch MUST NOT quarantine/delete the valid local state file.
    assert_eq!(
        store
            .load_state_file_for_space("local/vault.lmnkl", expect_public)
            .unwrap_err(),
        StateIoError::ConfidentialDowngradeDenied
    );
    assert!(saved.exists());
    assert!(matches!(
        store.load_state_file_for_space("local/vault.lmnkl", expect_wrong_bind),
        Err(StateIoError::SpaceBindingCrcMismatch { .. })
    ));
    assert!(saved.exists());
    let loaded = store
        .load_state_file_for_space("local/vault.lmnkl", expect_local)
        .expect("local_only reload succeeds")
        .expect("saved state exists");
    assert_eq!(loaded.meta.logical_epoch_id, LogicalEpoch::new(4));

    let _ = fs::remove_dir_all(&root_dir);
}

#[test]
fn local_file_io_error_matrix_covers_all_four_fail_closed_variants() {
    let root_dir = unique_temp_dir("local_file_io_err_matrix");
    fs::create_dir_all(&root_dir).expect("create root dir");

    // 1. PathGuard: parent-traversal relative path rejected before any I/O.
    let nonce = OsNonceSource::new();
    let err_pg =
        write_atomic_confined_file(&root_dir, "../escape_canary.bin", b"hi", &nonce).unwrap_err();
    assert!(matches!(
        err_pg,
        LocalFileIoError::PathGuard(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::EmptyOrTraversalSegment
        ))
    ));
    assert!(!format!("{err_pg}").contains("escape_canary"));
    assert!(!format!("{err_pg:?}").contains("escape_canary"));

    // 2. AlreadyExists: overwrite == false fails closed on existing regular file.
    let target = write_atomic_confined_file(&root_dir, "slot_canary.bin", b"0123456789", &nonce)
        .expect("write");
    let err_exists = write_atomic_local_file(&target, b"new", false, &nonce).unwrap_err();
    assert_eq!(err_exists, LocalFileIoError::AlreadyExists);
    assert!(!format!("{err_exists}").contains("slot_canary"));

    // 3. LimitExceeded: reading above max_bytes fails closed without truncating.
    let err_limit = read_confined_regular_file(&root_dir, "slot_canary.bin", 4).unwrap_err();
    assert_eq!(err_limit, LocalFileIoError::LimitExceeded);
    assert!(!format!("{err_limit}").contains("slot_canary"));

    // 4. Io { kind }: reading a missing file returns coarse ErrorKind with zero path leak.
    let err_io = read_confined_regular_file(&root_dir, "missing_canary.bin", 64).unwrap_err();
    assert_eq!(
        err_io,
        LocalFileIoError::Io {
            kind: std::io::ErrorKind::NotFound,
        }
    );
    assert!(!format!("{err_io}").contains("missing_canary"));
    assert!(!format!("{err_io:?}").contains("missing_canary"));

    let _ = fs::remove_dir_all(&root_dir);
}
