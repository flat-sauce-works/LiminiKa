// name: apps/liminika/kit/tests/kit_facades_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Real OS NTFS + real XChaCha20-Poly1305 + real loopback TCP E2E tests covering all
//! `liminika-kit` R2 facades with `0` direct `Rank 0` crate dependencies and `0` synthetic
//! `Clearance` forging.

#![cfg(feature = "native")]

mod fs_common;

use std::fs;
#[cfg(feature = "llama")]
use std::io::{Read, Write};
#[cfg(feature = "llama")]
use std::net::TcpListener;
use std::path::{Path, PathBuf};
#[cfg(feature = "llama")]
use std::thread;

use fs_common::TempDirGuard;

use liminika_kit::{
    ColdTelemetrySink, DEFAULT_TELEMETRY_LOG_MAX_BYTES, FsNdjsonTelemetrySink,
    GENERATED_BEARER_SECRET_BYTES, HARD_MAX_TELEMETRY_LOG_BYTES, KitError, MAX_BEARER_FILE_BYTES,
    PackBlueprintOptions, attach_locked_broadcast_profile, check_blueprint_file,
    emit_broadcast_frame, ensure_distinct_service_paths, enter_broadcast_mode,
    generate_owner_only_bearer_file, generate_signing_keypair_files, hash_bounded_file_blake3,
    load_owner_only_bearer_file, open_fs_slot_store, open_persistent_runtime_session,
    open_sealed_pipeline, pack_blueprint_file, render_ddmin_map_json, render_ddmin_map_mermaid,
    replay_level1_container, replay_level2_snapshot, seal_level1_trace_from_runtime,
    simulate_blueprint_file, simulate_package_file, spawn_guarded_verified_process,
    store_level2_snapshot, verify_package_file, verify_package_public_seal_bytes,
    write_starter_blueprint_file,
};
#[cfg(feature = "llama")]
use liminika_kit::{
    VerifiedChildGuard, execute_confined_loopback_turn, execute_public_loopback_turn,
    mint_verified_egress_permit, mint_verified_launch_permit, open_loopback_llama_client,
    probe_verified_loopback_target,
};
#[cfg(feature = "llama")]
use liminika_llama::SidecarClientConfig;
#[cfg(feature = "llama")]
use liminika_llm::confinement::{ConfinedText, PublicText};
#[cfg(feature = "llama")]
use liminika_llm::diagnostics::{EventSink, SanitizedEvent};
#[cfg(feature = "llama")]
use liminika_llm::wire::{LoopbackConfinedRequest, PublicCompletionRequest};
#[cfg(feature = "llama")]
use liminika_llm::wire_error::{LoopbackTarget, WireDialect};
use liminika_platform_crypto::{AuditedCryptoProvider, OsNonceSource};
#[cfg(feature = "llama")]
use liminika_platform_net::LoopbackTransportConfig;
#[cfg(feature = "llama")]
use liminika_runtime::{Action, AxisId, NetError};
use liminika_runtime::{
    AgeEpochs, Clearance, Commit, JunctionMatchInfo, LACUNA_CODE_EXTERIOR, PortObservation, Q7_MAX,
    Runtime, StepRequest,
};
use liminika_runtime::{
    DecayUnitSec, DigestPort, HashScheme, HumanExportWitness, IntegrityPolicy, KernelInput,
    LACUNA_CODE_INTERIOR, LMSR_SEAL_SCHEME_XCHACHA20_POLY1305, Level2ReplayPayload, LocalBlobStore,
    MapFilter, PersistenceMode, RawSlotStore, RootDomain, SEAL_SCHEME_XCHACHA20_POLY1305,
    ScopeFrame, ScopeMasks, ShadowBranchRequest, ShadowStepRequest, SimulationProbe, SlotHealth,
    SlotId, SlotKek, SlotKeyRing, SlotRecoveryAction, SlotSealError, SpaceId, StateLoadExpectation,
    StaticTelemetrySource, StepBudget, TelemetryScope, TraceCodecError, VerifyError, WallClockSec,
    compute_space_binding_blake3, seal_slot_bytes, unseal_level2_replay_snapshot,
    unseal_slot_bytes,
};

const KIT_TEST_BLUEPRINT: &str = r#"// name: kit_e2e.lmnk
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

    port pub_port {
        slot = 1
        role = subspace
        restrict = pinned
    }

    port egress_port {
        slot = 2
        role = subspace
        tags = egress_sink
    }

    port local_port {
        slot = 3
        role = subspace
    }

    lane public_egress_lane {
        ports = anchor_port | pub_port | egress_port
        required = anchor_port | egress_port
        bypass_ok = true
        egress_path = true
    }

    lane local_lane {
        ports = anchor_port | pub_port | local_port
        required = anchor_port
        bypass_ok = true
    }
}

space public_branch {
    parents = kit_root:pub_port
    restrict = pinned
    cadence = 1d
}

space confined_space {
    parents = kit_root:local_port
    zone = confined
    tags = secret
    state = "spaces/confined_space.lmnkl"
    cadence = 10m
}
"#;

fn test_kek(byte: u8) -> SlotKek {
    let mut raw = [byte; 32];
    let kek = SlotKek::from_bytes_zeroizing(&mut raw).expect("test kek");
    assert_eq!(raw, [0u8; 32]);
    kek
}

#[cfg(feature = "llama")]
struct TestEventSink {
    count: usize,
}

#[cfg(feature = "llama")]
impl TestEventSink {
    const fn new() -> Self {
        Self { count: 0 }
    }
}

#[cfg(feature = "llama")]
impl EventSink for TestEventSink {
    fn record(&mut self, _event: SanitizedEvent) {
        self.count += 1;
    }
}

struct SteppedClearances {
    #[cfg(feature = "llama")]
    action: Option<Clearance<Action, JunctionMatchInfo>>,
    commit: Option<Clearance<Commit, JunctionMatchInfo>>,
    epoch: u32,
}

fn step_runtime_for_clearances(
    rt: &mut Runtime,
    focus_id: SpaceId,
    request_write_mask: u16,
    now_sec: u64,
) -> SteppedClearances {
    let node = *rt.graph().node(focus_id).expect("space node");
    let sig = node.locality_sig_hint;
    let mut input = KernelInput::empty();
    let read_mask: u16 = if request_write_mask != 0 {
        0b0111
    } else {
        0b0001
    };
    input.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: read_mask,
        read: read_mask,
        write: request_write_mask,
    });
    for obs in input.observations.iter_mut().take(3) {
        *obs = PortObservation {
            locality_sig: sig,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_EXTERIOR,
            policy_tag: 0,
            restrict_mask: 0,
            conflict_q7: 64,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            reserved: 0,
        };
    }
    let telemetry = StaticTelemetrySource::new([1_024, 1_024]);
    let mut budget = StepBudget::new(8);
    let mut outcome = rt
        .step_space(
            StepRequest {
                focus_id,
                base_input: &input,
                query_sig: sig,
                telemetry: &telemetry,
                hop_budget: &mut budget,
                now_unix_sec: WallClockSec::new(now_sec),
            },
            None,
        )
        .expect("step_space must succeed");
    let epoch = outcome.pulse.epoch_id.raw();
    #[cfg(feature = "llama")]
    let action = outcome.decision.junctions.primary_action_clearance.take();
    let commit = outcome.decision.take_commit_clearance();
    SteppedClearances {
        #[cfg(feature = "llama")]
        action,
        commit,
        epoch,
    }
}

#[cfg(windows)]
fn resolve_verified_os_binary() -> (PathBuf, &'static [&'static str]) {
    let sysroot = std::env::var_os("SystemRoot").expect("SystemRoot must exist on Windows");
    let path = PathBuf::from(sysroot).join("System32").join("where.exe");
    assert!(path.is_file(), "expected where.exe at {}", path.display());
    (path, &["/?"] as &[&str])
}

#[cfg(not(windows))]
fn resolve_verified_os_binary() -> (PathBuf, &'static [&'static str]) {
    const CANDIDATES: &[(&str, &[&str])] = &[
        ("/usr/bin/true", &[]),
        ("/bin/true", &[]),
        ("/usr/bin/env", &[]),
        ("/usr/bin/bash", &["--version"]),
        ("/bin/bash", &["--version"]),
    ];
    for &(raw, args) in CANDIDATES {
        let p = Path::new(raw);
        if let Ok(meta) = fs::symlink_metadata(p)
            && !meta.file_type().is_symlink()
            && meta.file_type().is_file()
        {
            return (p.to_path_buf(), args);
        }
    }
    panic!("no non-symlink POSIX test binary found");
}

#[test]
fn facade1_session_and_facade3_broadcast_and_facade4_replay_real_os_e2e() {
    let dir_guard = TempDirGuard::new("facades_1_3_4");
    let dir = dir_guard.path().to_path_buf();
    let lmnk_path = dir.join("kit_e2e.lmnk");
    let init_summary = write_starter_blueprint_file(&lmnk_path, KIT_TEST_BLUEPRINT, false)
        .expect("write starter blueprint");
    assert_eq!(init_summary.spaces_count, 3);
    assert_eq!(
        write_starter_blueprint_file(&lmnk_path, KIT_TEST_BLUEPRINT, false).unwrap_err(),
        KitError::AlreadyExists
    );
    assert_eq!(
        write_starter_blueprint_file(&dir.join("bad.txt"), KIT_TEST_BLUEPRINT, false).unwrap_err(),
        KitError::InvalidBlueprintExtension
    );

    let checked = check_blueprint_file(&lmnk_path, false).expect("check blueprint");
    assert_eq!(checked.portable_count, 2);
    assert_eq!(checked.local_count, 1);

    // Keygen + distinct-path guard + signed pack + verify + public-seal audit + BLAKE3 hash.
    let secret_path = dir.join("author.key");
    let pub_path = dir.join("author.pub");
    assert_eq!(
        generate_signing_keypair_files(&secret_path, &secret_path, false).unwrap_err(),
        KitError::DistinctPathsRequired
    );
    let keygen = generate_signing_keypair_files(&secret_path, &pub_path, false).expect("keygen");
    assert_eq!(keygen.pubkey_hex.len(), 64);

    let pkg_path = dir.join("kit_e2e.lmnkp");
    let pack = pack_blueprint_file(&PackBlueprintOptions {
        input: &lmnk_path,
        output: &pkg_path,
        detach_local: true,
        hash: HashScheme::Blake3,
        sign_key_path: Some(&secret_path),
        asset_root_override: None,
    })
    .expect("pack signed detached package");
    assert!(pack.signed);
    assert!(pack.detach_local);

    let verified = verify_package_file(&pkg_path, Some(&pub_path)).expect("verify signed package");
    assert_eq!(verified.spaces_count, 2);
    assert_eq!(
        verified.public_base_crc32,
        checked.graph.public_base_crc32()
    );

    // Real-path IntegrityError::{PathGuard, Io} via verify_package_file verifying-key loader.
    assert!(matches!(
        verify_package_file(&pkg_path, Some(Path::new(""))),
        Err(KitError::Integrity(
            liminika_runtime::IntegrityError::PathGuard(_)
        ))
    ));
    assert!(matches!(
        verify_package_file(&pkg_path, Some(&dir.join("missing_author.pub"))),
        Err(KitError::Integrity(liminika_runtime::IntegrityError::Io(_)))
    ));

    let raw_pkg = fs::read(&pkg_path).expect("read packed bytes");
    let seal_rep = verify_package_public_seal_bytes(&raw_pkg, &IntegrityPolicy::RequireContentHash)
        .expect("verify public seal bytes");
    assert!(seal_rep.passed);

    let file_hash = hash_bounded_file_blake3(&pkg_path).expect("hash package");
    assert_eq!(file_hash.len(), 32);

    // Persistent Runtime session bootstrap (Facade 1).
    let state_root = dir.join("state_store");
    let kek_ring = SlotKeyRing::new(test_kek(0x41), Some(test_kek(0x42))).expect("valid key ring");
    let (session_checked, mut rt, _session_pipe) = open_persistent_runtime_session(
        &lmnk_path,
        &state_root,
        kek_ring,
        16,
        DecayUnitSec::DISABLED,
        WallClockSec::new(1_000),
    )
    .expect("open persistent runtime session");

    // Step public root once and exercise Facade 4 (Simulation + ddmin --map + Level-1 & Level-2 Replay).
    let sim_bp = simulate_blueprint_file(&lmnk_path, 8).expect("simulate blueprint");
    assert!(sim_bp.report.passed);
    let ddmin_json = render_ddmin_map_json(
        &sim_bp.target_label,
        &sim_bp.graph,
        &sim_bp.report,
        TelemetryScope::LocalInclusive,
    );
    assert!(ddmin_json.contains("\"public_base_crc32\""));
    let ddmin_mmd = render_ddmin_map_mermaid(
        &sim_bp.graph,
        &sim_bp.report,
        TelemetryScope::LocalInclusive,
    );
    assert!(ddmin_mmd.contains("flowchart TD"));

    let sim_pkg = simulate_package_file(&pkg_path, Some(&pub_path), 8).expect("simulate package");
    assert!(sim_pkg.report.passed);

    // Drive 2 public_branch (SpaceId(1)) probe turns + 1 confined_space (SpaceId(2)) probe turn:
    // PublicIngressRing records strictly the 2 public turns (0-bit NI under confined activity) and
    // seal_level1_trace_from_runtime seals them without any manual Vec<IngressSkeletonEntry>.
    let replay_tel = StaticTelemetrySource::new([1_024, 1_024]);
    let _ = rt
        .step_probe(
            &SimulationProbe {
                focus_id: SpaceId(1),
                query_sig: 0,
                conflict_q7: 0,
                inject_secret: false,
                request_egress: false,
                hop_budget: 4,
                now_unix_sec: WallClockSec::new(1_010),
            },
            &replay_tel,
        )
        .expect("public nominal probe 1");
    let _ = rt
        .step_probe(
            &SimulationProbe {
                focus_id: SpaceId(2),
                query_sig: 0,
                conflict_q7: 0,
                inject_secret: false,
                request_egress: false,
                hop_budget: 4,
                now_unix_sec: WallClockSec::new(9_999),
            },
            &replay_tel,
        )
        .expect("confined probe must not enter PublicIngressRing");
    let _ = rt
        .step_probe(
            &SimulationProbe {
                focus_id: SpaceId(1),
                query_sig: 0,
                conflict_q7: 32,
                inject_secret: false,
                request_egress: false,
                hop_budget: 4,
                now_unix_sec: WallClockSec::new(1_020),
            },
            &replay_tel,
        )
        .expect("public tension probe 2");
    let mut sh_in = KernelInput::empty();
    sh_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b01,
        read: 0b01,
        write: 0,
    });
    sh_in.observations[0].locality_sig = 0x11_22_33_44;
    sh_in.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    sh_in.observations[0].confidence_q7 = 100;
    let mut sh_budget = StepBudget::new(4);
    let _ = rt
        .step_shadow_public(
            ShadowStepRequest {
                branches: [
                    Some(ShadowBranchRequest {
                        focus_id: SpaceId(1),
                        base_input: &sh_in,
                        query_sig: 0x11_22_33_44,
                        cost: 10,
                        branch_tag: 1,
                        masked: false,
                    }),
                    Some(ShadowBranchRequest {
                        focus_id: SpaceId(1),
                        base_input: &sh_in,
                        query_sig: 0x11_22_33_44,
                        cost: 20,
                        branch_tag: 2,
                        masked: false,
                    }),
                    None,
                    None,
                ],
                required_mask: 0b0001,
                telemetry: &replay_tel,
                hop_budget: &mut sh_budget,
                now_unix_sec: WallClockSec::new(1_030),
            },
            None,
        )
        .expect("public shadow turn recorded into 0x0403");
    assert_eq!(rt.public_whole_view().public_ingress_ring().len(), 3);
    assert_eq!(
        rt.public_whole_view()
            .public_ingress_ring()
            .shadow_ring()
            .len(),
        1
    );
    assert!(
        rt.public_whole_view()
            .public_ingress_ring()
            .is_complete_from_genesis()
    );
    assert_eq!(
        rt.confined_ingress_snapshot()
            .expect("confined ingress before lock")
            .len(),
        1
    );

    let l1_bytes = seal_level1_trace_from_runtime(&rt).expect("seal auto L1 trace");
    let l1_rep = replay_level1_container(&session_checked.blueprint, &l1_bytes)
        .expect("replay auto L1 container");
    assert!(l1_rep.deterministic_match);
    assert_eq!(l1_rep.steps_replayed, 3);

    let blob_store = open_fs_slot_store(&dir.join("replay_blobs")).expect("open blob store");
    let l2_kek = test_kek(0x77);
    let l2_payload = Level2ReplayPayload {
        public_base_crc32: l1_rep.public_base_crc32,
        level1_blake3: l1_rep.level1_blake3,
        confined_records: &[],
        opaque_payload: b"kit-e2e-confined-replay-payload",
    };
    let written = store_level2_snapshot(&blob_store, "replay/snap.lmsr", &l2_payload, &l2_kek)
        .expect("store L2 snapshot");
    assert!(written > 160);
    let (l2_l1, l2_snap) = replay_level2_snapshot(
        &session_checked.blueprint,
        &l1_bytes,
        &blob_store,
        "replay/snap.lmsr",
        &l2_kek,
    )
    .expect("replay L2 snapshot");
    let mut expected_opaque_digest = [0u8; 32];
    AuditedCryptoProvider
        .digest_chunks(
            HashScheme::Blake3,
            &[b"kit-e2e-confined-replay-payload"],
            &mut expected_opaque_digest,
        )
        .expect("digest opaque payload");
    assert_eq!(l2_l1.level1_blake3, l1_rep.level1_blake3);
    assert_eq!(
        l2_snap.opaque_payload_len(),
        b"kit-e2e-confined-replay-payload".len()
    );
    assert!(l2_snap.verify_opaque_payload_digest(&AuditedCryptoProvider, &expected_opaque_digest));

    // Wrong KEK fails closed with KitError::Verify(VerifyError::TraceCodec(KeyUnwrapFailed)).
    let wrong_kek = test_kek(0x88);
    assert_eq!(
        replay_level2_snapshot(
            &session_checked.blueprint,
            &l1_bytes,
            &blob_store,
            "replay/snap.lmsr",
            &wrong_kek,
        )
        .err(),
        Some(KitError::Verify(VerifyError::TraceCodec(
            TraceCodecError::KeyUnwrapFailed
        )))
    );

    // Real XChaCha20-Poly1305 same-KEK LMSL <-> LMSR cross-format transplant rejection.
    let same_ring = SlotKeyRing::new(test_kek(0x77), None).expect("same ring");
    let nonces = OsNonceSource::new();
    let lmsl_bytes = seal_slot_bytes(
        b"inner-lmnk-slot-seal-payload",
        SlotId::SlotA,
        1,
        [0x99u8; 32],
        &same_ring,
        &AuditedCryptoProvider,
        &nonces,
    )
    .expect("seal real LMSL");
    assert_eq!(
        unseal_level2_replay_snapshot(
            &lmsl_bytes,
            LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
            &l2_kek,
            &AuditedCryptoProvider,
        )
        .err(),
        Some(TraceCodecError::MalformedFrame)
    );
    let lmsr_key = liminika_runtime::ValidatedRelKey::parse("replay/snap.lmsr").expect("key");
    let raw_lmsr = blob_store
        .get_blob(&lmsr_key, 1_048_576)
        .expect("read raw LMSR")
        .expect("LMSR present");
    assert_eq!(
        unseal_slot_bytes(
            &raw_lmsr,
            SlotId::SlotA,
            [0x99u8; 32],
            SEAL_SCHEME_XCHACHA20_POLY1305,
            &same_ring,
            &AuditedCryptoProvider,
        )
        .err(),
        Some(SlotSealError::MalformedFrame)
    );

    // 1-bit tamper on real-FS LMSR fails closed with AuthenticationFailed.
    let mut tampered_lmsr = raw_lmsr;
    let last_off = tampered_lmsr.len() - 32;
    tampered_lmsr[last_off] ^= 0x01;
    blob_store
        .put_blob(&lmsr_key, &tampered_lmsr)
        .expect("overwrite tampered LMSR");
    assert_eq!(
        replay_level2_snapshot(
            &session_checked.blueprint,
            &l1_bytes,
            &blob_store,
            "replay/snap.lmsr",
            &l2_kek,
        )
        .err(),
        Some(KitError::Verify(VerifyError::TraceCodec(
            TraceCodecError::AuthenticationFailed
        )))
    );

    // Facade 3: Broadcast confinement (rejects unlocked runtime, then locks irreversibly).
    assert!(matches!(
        attach_locked_broadcast_profile(&rt),
        Err(KitError::Broadcast(_))
    ));
    let profile = enter_broadcast_mode(&mut rt);
    let attached = attach_locked_broadcast_profile(&rt).expect("attach locked broadcast");
    assert_eq!(attached.public_base_crc32(), profile.public_base_crc32());
    let frame = emit_broadcast_frame(&profile, &rt, MapFilter::All).expect("emit broadcast frame");
    // `kit_root` inherits upward `LOCAL_ONLY` taint from `confined_space`, so only
    // `public_branch` (`1` space) is visible under strict `PublicOnly` broadcast projection.
    assert_eq!(frame.visible_space_count, 1);
    assert!(frame.mermaid_map.contains("public_branch"));
    assert!(
        !frame.mermaid_map.contains("confined_space"),
        "broadcast Mermaid frame must exclude confined_space"
    );
}

#[test]
fn full_key_recovery_lifecycle_rotate_replace_keys_heal_export_import_release_e2e() {
    let dir_guard = TempDirGuard::new("full_key_recovery");
    let dir = dir_guard.path().to_path_buf();
    let lmnk_path = dir.join("kit_e2e.lmnk");
    fs::write(&lmnk_path, KIT_TEST_BLUEPRINT).expect("write blueprint");
    let checked = check_blueprint_file(&lmnk_path, false).expect("check blueprint");

    let state_root = dir.join("slots_live");
    let rel = "spaces/confined_space.lmnkl";
    let topo_crc = checked
        .graph
        .node(SpaceId(2))
        .expect("confined node")
        .topology_crc32;
    let bind = compute_space_binding_blake3(
        &AuditedCryptoProvider,
        "kit_e2e.lmnk",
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

    // Stage 1: normal operation under Primary #1 + Recovery KEK, writing SlotA(1) & SlotB(2).
    let initial_ring = SlotKeyRing::new(test_kek(0xA1), Some(test_kek(0xB1))).expect("stage1 ring");
    let (_, mut rt, _) = open_persistent_runtime_session(
        &lmnk_path,
        &state_root,
        initial_ring,
        8,
        DecayUnitSec::DISABLED,
        WallClockSec::new(5_000),
    )
    .expect("stage1 session");
    let tel = StaticTelemetrySource::new([1_024, 1_024]);
    for sec in [5_010u64, 5_020] {
        let _ = rt
            .step_probe(
                &SimulationProbe {
                    focus_id: SpaceId(2),
                    query_sig: 0,
                    conflict_q7: 0,
                    inject_secret: false,
                    request_egress: false,
                    hop_budget: 4,
                    now_unix_sec: WallClockSec::new(sec),
                },
                &tel,
            )
            .expect("stage1 confined step");
        rt.flush_all().expect("stage1 flush");
    }
    drop(rt);

    // Stage 2: Primary #1 device key is lost AND SlotA(1) has bitrot on disk.
    let slot_a_path = state_root.join("spaces").join("confined_space.a.lmnkl");
    let slot_b_path = state_root.join("spaces").join("confined_space.b.lmnkl");
    let mut slot_a_bytes = fs::read(&slot_a_path).expect("read slot A");
    let old_slot_b_bytes = fs::read(&slot_b_path).expect("read slot B seq=2");
    let last_idx = slot_a_bytes.len() - 1;
    slot_a_bytes[last_idx] ^= 0xFF;
    fs::write(&slot_a_path, &slot_a_bytes).expect("corrupt slot A");

    // 1. Boot strictly Recovery-only: read-only inspect_slot_health diagnoses DegradedCorruptPeer
    //    (used_recovery_only = true) without modifying disk; heal is refused with
    //    PrimaryKekRequired -> SlotRecoveryAction::RecoveryKeyRequired.
    let pipe = open_sealed_pipeline(
        &state_root,
        SlotKeyRing::recovery_only(test_kek(0xB1)),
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
    let old_recovery_ref = SlotKeyRing::recovery_only(test_kek(0xB1));
    let new_primary_ref =
        SlotKeyRing::new(test_kek(0xA2), Some(test_kek(0xB1))).expect("new primary ref");
    let rotated = pipe
        .rotate_kek(rel, expect, &old_recovery_ref, &new_primary_ref)
        .expect("rotate from recovery to new primary");
    assert_eq!(rotated.save_seq, 4);

    // 3. Install new Primary #2 + Recovery in place via replace_keys: high_water_save_seq (4)
    //    must never rewind (re-injecting old SlotB seq=2 triggers RollbackDetected -> TamperOrCorrupt).
    pipe.replace_keys(
        SlotKeyRing::new(test_kek(0xA2), Some(test_kek(0xB1))).expect("replacement ring"),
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

    // 4. Restore seq=4 SlotB and corrupt SlotA again: under new Primary #2 (replace_keys),
    //    load_with_health reports used_recovery_only = false and heal_degraded_slot succeeds (seq=5).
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
    pipe.replace_keys(SlotKeyRing::recovery_only(test_kek(0xB1)))
        .expect("replace to recovery-only");
    assert_eq!(
        pipe.heal_degraded_slot(rel, expect).map_err(KitError::from),
        Err(KitError::SlotSeal(SlotSealError::PrimaryKekRequired))
    );
    pipe.replace_keys(
        SlotKeyRing::new(test_kek(0xA2), Some(test_kek(0xB1))).expect("restore primary ring"),
    )
    .expect("restore primary ring");

    // 6. Export Recovery-only capsule -> import into brand-new store -> reject duplicate import ->
    //    verify epoch parity -> real-OS owner-only ACL negative control -> quarantine + orphan temp
    //    sweep + crash-safe persistent_release_space.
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
        SlotKeyRing::new(test_kek(0xA3), Some(test_kek(0xB1))).expect("fresh device ring"),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
    )
    .expect("open fresh store");
    let imp = fresh_pipe
        .import_sealed_export(rel, lease.as_bytes(), expect)
        .expect("import capsule");
    assert_eq!(imp.slot, SlotId::SlotA);
    assert_eq!(imp.save_seq, 5);

    // Chimera prevention: second import into non-empty slot dir fails closed with AlreadyExists.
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

    // Real-OS owner-only ACL negative control on read_confined_slot:
    // stamping a non-owner ACE on Windows or `0o644` on Unix MUST reject reading the slot.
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

#[cfg(feature = "llama")]
#[test]
fn facade5_local_llama_authentic_clearance_non_forgery_real_loopback_and_process_e2e() {
    let dir_guard = TempDirGuard::new("facade_5_llama");
    let dir = dir_guard.path().to_path_buf();
    let lmnk_path = dir.join("kit_e2e.lmnk");
    fs::write(&lmnk_path, KIT_TEST_BLUEPRINT).expect("write blueprint");
    let checked = check_blueprint_file(&lmnk_path, false).expect("check blueprint");
    let crc = checked.graph.public_base_crc32();

    let state_root = dir.join("rt_state");
    let ring = SlotKeyRing::new(test_kek(0x61), Some(test_kek(0x62))).expect("ring");
    let (_, mut rt, _) = open_persistent_runtime_session(
        &lmnk_path,
        &state_root,
        ring,
        16,
        DecayUnitSec::DISABLED,
        WallClockSec::new(2_000),
    )
    .expect("open session");

    // 1. Negative control: internal-memory confined_space (SpaceId(2)) Action clearance MUST be
    //    rejected fail-closed for public egress (zero synthetic Clearance forging), while a fresh
    //    confined_space Action clearance cleanly authorizes confined loopback inference + erase.
    let confined_step = step_runtime_for_clearances(&mut rt, SpaceId(2), 0b0001, 2_010);
    let confined_action = confined_step
        .action
        .expect("confined space mints internal Action clearance");
    assert_eq!(
        mint_verified_egress_permit(confined_action, crc, true).unwrap_err(),
        KitError::Net(NetError::EgressDenied)
    );
    let confined_loopback_action = step_runtime_for_clearances(&mut rt, SpaceId(2), 0b0001, 2_015)
        .action
        .expect("confined space mints local Action clearance for LoopbackConfinedPermit");

    // 2. Positive control: public root (SpaceId(0)) mints genuine Action & Commit clearances.
    let pub_action_probe = step_runtime_for_clearances(&mut rt, SpaceId(0), 0b0100, 2_020).action;
    let pub_action_pub_turn =
        step_runtime_for_clearances(&mut rt, SpaceId(0), 0b0100, 2_030).action;
    let commit_step = step_runtime_for_clearances(&mut rt, SpaceId(0), 0b0100, 2_040);
    let pub_commit = commit_step.commit;
    let commit_epoch = commit_step.epoch;

    // Spawn a real loopback HTTP/1.1 + SSE server handling 3 connections (probe, public turn,
    // confined turn + slot erase).
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback listener");
    let port = listener.local_addr().expect("local addr").port();
    let server = thread::spawn(move || {
        // Conn 1: probe_verified_loopback_target (connect + immediate clean shutdown).
        let (_probe_sock, _) = listener.accept().expect("accept probe");

        // Conn 2: public /completion SSE turn.
        let (mut pub_sock, _) = listener.accept().expect("accept public turn");
        let mut req_buf = [0u8; 4096];
        let _ = pub_sock.read(&mut req_buf);
        let pub_sse = concat!(
            "HTTP/1.1 200 OK\r\n",
            "Content-Type: text/event-stream\r\n",
            "Connection: close\r\n\r\n",
            "data: {\"content\":\"kit-public-ok\",\"stop\":true,\"id_slot\":0}\n\n"
        );
        pub_sock
            .write_all(pub_sse.as_bytes())
            .expect("write public sse");
        drop(pub_sock);

        // Conn 3: confined /completion SSE turn.
        let (mut conf_sock, _) = listener.accept().expect("accept confined turn");
        let _ = conf_sock.read(&mut req_buf);
        let conf_sse = concat!(
            "HTTP/1.1 200 OK\r\n",
            "Content-Type: text/event-stream\r\n",
            "Connection: close\r\n\r\n",
            "data: {\"content\":\"kit-confined-ok\",\"stop\":true,\"id_slot\":1}\n\n"
        );
        conf_sock
            .write_all(conf_sse.as_bytes())
            .expect("write confined sse");
        drop(conf_sock);

        // Conn 4: post-confined KV slot erase call.
        let (mut erase_sock, _) = listener.accept().expect("accept slot erase");
        let _ = erase_sock.read(&mut req_buf);
        erase_sock
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
            .expect("write erase ok");
    });

    let target = LoopbackTarget::ipv4_loopback(port).expect("loopback target");
    probe_verified_loopback_target(
        target,
        pub_action_probe.expect("public action for probe"),
        crc,
        true,
        LoopbackTransportConfig::conservative(),
    )
    .expect("verified loopback probe must succeed");

    let mut client = open_loopback_llama_client(
        LoopbackTransportConfig::conservative(),
        SidecarClientConfig::new(AxisId::new(0).expect("axis 0")),
        None,
    );
    let pub_req = PublicCompletionRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local-model"),
        PublicText::new("hello"),
    );
    let mut pub_sink = TestEventSink::new();
    let pub_res = execute_public_loopback_turn(
        &mut client,
        &pub_req,
        pub_action_pub_turn.expect("public action for turn"),
        crc,
        &mut pub_sink,
    )
    .expect("verified public turn");
    assert_eq!(pub_res.text, "kit-public-ok");

    let mut conf_req = LoopbackConfinedRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local-model"),
        ConfinedText::new("private-note"),
    );
    conf_req.dedicated_slot_id = Some(1);
    let mut conf_sink = TestEventSink::new();
    let conf_res = execute_confined_loopback_turn(
        &mut client,
        &conf_req,
        confined_loopback_action,
        crc,
        &mut conf_sink,
    )
    .expect("verified confined turn");
    assert_eq!(conf_res.attempts, 1);
    assert!(conf_sink.count > 0);
    assert!(
        !client.is_kv_tainted(),
        "verified slot erase clears KV taint"
    );
    server.join().expect("server thread");

    // 3. Verified non-shell process launch via authentic Commit clearance (`0 std::process` in kit).
    let (bin_path, bin_args) = resolve_verified_os_binary();
    let mut guarded = spawn_guarded_verified_process(
        pub_commit.expect("public commit clearance"),
        crc,
        commit_epoch,
        &bin_path,
        bin_args,
    )
    .expect("verified process launch");
    assert!(guarded.id().is_some());
    let _ = guarded.try_wait_code();
    let exit_code = guarded.wait_code().expect("wait verified child");
    assert_eq!(exit_code, 0);

    // Verify that `VerifiedChildGuard::from_child` wraps and cleans up a `VerifiedChild`.
    let guard_step = step_runtime_for_clearances(&mut rt, SpaceId(0), 0b0100, 2_045);
    let permit_for_guard = mint_verified_launch_permit(
        guard_step.commit.expect("commit for guard"),
        crc,
        guard_step.epoch,
    )
    .expect("mint launch permit");
    let child_for_guard = liminika_platform_process::VerifiedProcessLauncher::new()
        .spawn_verified_child(permit_for_guard, &bin_path, bin_args)
        .expect("spawn child for guard");
    let mut wrapped = VerifiedChildGuard::from_child(child_for_guard);
    assert!(wrapped.id().is_some());
    wrapped.terminate_and_wait().expect("terminate wrapped");
    assert_eq!(wrapped.id(), None);

    // 4. Reject zero topology_crc32 on mint_verified_launch_permit.
    let zero_step = step_runtime_for_clearances(&mut rt, SpaceId(0), 0b0100, 2_050);
    assert!(matches!(
        mint_verified_launch_permit(zero_step.commit.expect("commit"), 0, zero_step.epoch),
        Err(KitError::Process(_))
    ));
}

#[test]
fn shared_arc_pipeline_real_fs_concurrent_runtime_step_rotate_and_replace_keys() {
    use std::sync::{Arc, Barrier};

    let dir_guard = TempDirGuard::new("shared_arc_pipeline");
    let dir = dir_guard.path().to_path_buf();
    let bp_path = dir.join("kit_e2e.lmnk");
    fs::write(&bp_path, KIT_TEST_BLUEPRINT).expect("write blueprint");
    let slots_root = dir.join("slots");

    let origin = WallClockSec::new(1_770_000_200);
    let initial_ring =
        SlotKeyRing::new(test_kek(0xC1), Some(test_kek(0xD1))).expect("initial key ring");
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
    let sid = SpaceId(2);
    let topo_crc = checked
        .graph
        .node(sid)
        .expect("confined_space node")
        .topology_crc32;
    let expect = StateLoadExpectation {
        topology_crc32: topo_crc,
        space_binding_blake3: compute_space_binding_blake3(
            &AuditedCryptoProvider,
            "kit_e2e.lmnk",
            "confined_space",
            RootDomain::State,
            true,
        ),
        is_local_only: true,
        parent_count: 1,
    };

    // Seed persisted state through Runtime::step_probe -> flush_all using the shared Arc pipeline.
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

    // Verify concurrent read-only health inspections and runtime flush_all never split-brain or
    // deadlock on real NTFS/Unix FS.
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

    // Rotate KEK and replace_keys in-place WITHOUT recreating Runtime: the exact same
    // Runtime immediately flushes under the replacement Primary KEK with zero split-brain.
    let old_ref = SlotKeyRing::new(test_kek(0xC1), Some(test_kek(0xD1))).expect("old ref");
    let new_ref = SlotKeyRing::new(test_kek(0xC2), Some(test_kek(0xD1))).expect("new ref");
    let rot = pipe
        .rotate_kek(rel, expect, &old_ref, &new_ref)
        .expect("rotate KEK");
    assert!(rot.save_seq >= 4);
    pipe.replace_keys(
        SlotKeyRing::new(test_kek(0xC2), Some(test_kek(0xD1))).expect("install new key ring"),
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

#[test]
fn kit_error_is_strictly_copy_and_displays_all_sanitized_variants() {
    fn assert_copy<T: Copy + std::error::Error>() {}
    assert_copy::<KitError>();

    let dir_guard = TempDirGuard::new("error_coverage");
    let dir = dir_guard.path().to_path_buf();
    // PathGuard
    assert!(matches!(
        check_blueprint_file(Path::new(""), false),
        Err(KitError::PathGuard(_))
    ));
    // Io (missing file)
    assert!(matches!(
        check_blueprint_file(&dir.join("missing.lmnk"), false),
        Err(KitError::Io(_))
    ));
    // InvalidUtf8
    let bad_utf8 = dir.join("bad_utf8.lmnk");
    fs::write(&bad_utf8, [0xFF, 0xFE, 0xFD]).expect("write invalid utf8");
    assert_eq!(
        check_blueprint_file(&bad_utf8, false).unwrap_err(),
        KitError::InvalidUtf8
    );
    // Compile
    let bad_spec = dir.join("bad_spec.lmnk");
    fs::write(&bad_spec, "lmnk 1.0\nspace broken {").expect("write bad spec");
    assert!(matches!(
        check_blueprint_file(&bad_spec, false),
        Err(KitError::Compile(_))
    ));
    // Package
    let bad_pkg = dir.join("bad.lmnkp");
    fs::write(&bad_pkg, b"NOT_A_ZIP").expect("write bad pkg");
    assert!(matches!(
        verify_package_file(&bad_pkg, None),
        Err(KitError::Package(_))
    ));
    // Integrity
    let bad_pub = dir.join("bad.pub");
    fs::write(&bad_pub, b"short").expect("write bad pub");
    assert!(matches!(
        liminika_kit::load_verifying_key_file(&bad_pub),
        Err(KitError::Integrity(_))
    ));

    // Real-path KitError::{Storage, Runtime, TraceCodec} and map_storage_for_key fail-closed check.
    let acl_bearer = dir.join("permissive.bearer");
    let _ = generate_owner_only_bearer_file(&acl_bearer, true).expect("gen bearer");
    #[cfg(windows)]
    {
        let icacls =
            liminika_platform_process::resolve_system32_tool("icacls.exe").expect("resolve icacls");
        let st = std::process::Command::new(&icacls)
            .arg(&acl_bearer)
            .args(["/grant", "*S-1-5-32-544:(R)", "/L", "/Q"])
            .output()
            .expect("grant non-owner ACE")
            .status;
        assert!(st.success());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&acl_bearer, fs::Permissions::from_mode(0o644)).expect("chmod 0o644");
    }
    assert!(matches!(
        load_owner_only_bearer_file(&acl_bearer),
        Err(KitError::Storage(liminika_runtime::StorageError::Acl(_)))
    ));

    let bp_ok = dir.join("ok_rt.lmnk");
    fs::write(&bp_ok, KIT_TEST_BLUEPRINT).expect("write ok bp");
    let mut rt_kek_raw = [0x44u8; 32];
    let rt_ring = SlotKeyRing::new(
        SlotKek::from_bytes_zeroizing(&mut rt_kek_raw).expect("rt kek"),
        None,
    )
    .expect("rt ring");
    let (_checked, mut rt_sess, _pipe) = liminika_kit::open_persistent_runtime_session(
        &bp_ok,
        &dir.join("rt_sess"),
        rt_ring,
        4,
        DecayUnitSec::DISABLED,
        WallClockSec::new(1_770_000_000),
    )
    .expect("open persistent runtime session");
    assert_eq!(
        rt_sess
            .release_residency(SpaceId(999))
            .map_err(KitError::from),
        Err(KitError::Runtime(liminika_runtime::RuntimeError::Pager(
            liminika_runtime::PagerError::UnknownSpace(SpaceId(999))
        )))
    );

    let replay_store = open_fs_slot_store(&dir.join("replay_store")).expect("open replay store");
    let mut replay_kek_raw = [0x55u8; 32];
    let replay_kek = SlotKek::from_bytes_zeroizing(&mut replay_kek_raw).expect("replay kek");
    let replay_payload = liminika_runtime::Level2ReplayPayload {
        public_base_crc32: 1,
        level1_blake3: [0x11u8; 32],
        confined_records: &[],
        opaque_payload: b"replay",
    };
    assert!(matches!(
        liminika_kit::store_level2_snapshot(
            &replay_store,
            "../escape.lmsr",
            &replay_payload,
            &replay_kek,
        ),
        Err(KitError::TraceCodec(_))
    ));

    // map_storage_for_key must not downgrade integrity/policy errors to Io (exit 1).
    assert_eq!(
        KitError::map_storage_for_key(liminika_runtime::StorageError::EphemeralPersistDenied),
        liminika_runtime::IntegrityError::MalformedPayload
    );
    assert_eq!(
        KitError::map_storage_for_key(liminika_runtime::StorageError::IntegrityUndefined(
            liminika_runtime::IntegrityFailureKind::ContentHashMismatch
        )),
        liminika_runtime::IntegrityError::MalformedPayload
    );
}

#[test]
fn native_telemetry_sink_token_file_and_verified_child_guard_e2e() {
    let dir_guard = TempDirGuard::new("native_step4b");
    let dir = dir_guard.path().to_path_buf();
    let log_path = dir.join("telemetry.ndjson");
    let tok_path = dir.join("gateway.token");

    const {
        assert!(DEFAULT_TELEMETRY_LOG_MAX_BYTES <= HARD_MAX_TELEMETRY_LOG_BYTES);
        assert!(GENERATED_BEARER_SECRET_BYTES == 64);
        assert!(MAX_BEARER_FILE_BYTES >= GENERATED_BEARER_SECRET_BYTES as u64);
    }

    // 1. Bounded owner-only NDJSON telemetry sink (positive + ceiling + invalid input).
    assert_eq!(
        FsNdjsonTelemetrySink::open(&log_path, 0).unwrap_err(),
        KitError::FileLimitExceeded
    );
    assert_eq!(
        FsNdjsonTelemetrySink::open(&log_path, HARD_MAX_TELEMETRY_LOG_BYTES + 1).unwrap_err(),
        KitError::FileLimitExceeded
    );
    let mut sink = FsNdjsonTelemetrySink::open(&log_path, 40).expect("open telemetry sink");
    assert_eq!(sink.bytes_written(), 0);
    assert_eq!(sink.max_bytes(), 40);
    sink.emit_ndjson_line(r#"{"step_seq":0}"#)
        .expect("emit line 1");
    sink.flush().expect("flush line 1");
    assert_eq!(sink.bytes_written(), 15);
    assert_eq!(
        sink.emit_ndjson_line("bad\nline").unwrap_err(),
        KitError::Io(std::io::ErrorKind::InvalidInput)
    );
    assert_eq!(
        sink.emit_ndjson_line(r#"{"step_seq":1,"overflow_padding":"1234567890"}"#)
            .unwrap_err(),
        KitError::FileLimitExceeded
    );
    drop(sink);
    assert_eq!(
        fs::read_to_string(&log_path).expect("read telemetry log"),
        "{\"step_seq\":0}\n"
    );

    // 2. Separated Bearer credential generation (refuses overwrite without force) vs loading.
    assert_eq!(
        load_owner_only_bearer_file(&tok_path).unwrap_err(),
        KitError::Io(std::io::ErrorKind::NotFound)
    );
    let gen_tok = generate_owner_only_bearer_file(&tok_path, false).expect("generate bearer");
    let raw_tok_text = fs::read_to_string(&tok_path).expect("read generated bearer");
    assert_eq!(raw_tok_text.len(), GENERATED_BEARER_SECRET_BYTES);
    assert!(gen_tok.verify_raw_token(raw_tok_text.as_bytes()));
    assert_eq!(
        generate_owner_only_bearer_file(&tok_path, false).unwrap_err(),
        KitError::AlreadyExists
    );
    let loaded_tok = load_owner_only_bearer_file(&tok_path).expect("load existing bearer");
    assert!(loaded_tok.verify_raw_token(raw_tok_text.as_bytes()));

    let regenerated = generate_owner_only_bearer_file(&tok_path, true).expect("force regenerate");
    let raw_tok_2 = fs::read_to_string(&tok_path).expect("read regenerated token");
    assert_ne!(raw_tok_2, raw_tok_text);
    assert!(regenerated.verify_raw_token(raw_tok_2.as_bytes()));

    // Distinct service paths guard rejects aliased paths and accepts distinct ones.
    ensure_distinct_service_paths(&tok_path, &log_path).expect("distinct paths");
    assert_eq!(
        ensure_distinct_service_paths(&tok_path, &tok_path).unwrap_err(),
        KitError::DistinctPathsRequired
    );

    // 3. Three-OS Drop-safe `VerifiedChildGuard` works strictly under `feature = "native"` (0 LLM).
    let bp_path = dir.join("guard_bp.lmnk");
    fs::write(&bp_path, KIT_TEST_BLUEPRINT).expect("write blueprint");
    let checked = check_blueprint_file(&bp_path, false).expect("check blueprint");
    let mut rt = Runtime::new(
        &checked.blueprint,
        Box::new(liminika_runtime::NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        WallClockSec::new(1_770_000_500),
    )
    .expect("runtime");
    let crc = checked.graph.node(SpaceId(0)).unwrap().topology_crc32;
    let (bin_path, bin_args) = resolve_verified_os_binary();

    let step1 = step_runtime_for_clearances(&mut rt, SpaceId(0), 0b0100, 1_770_000_501);
    let mut guard1 = spawn_guarded_verified_process(
        step1.commit.expect("commit 1"),
        crc,
        step1.epoch,
        &bin_path,
        bin_args,
    )
    .expect("spawn guarded child 1");
    assert!(guard1.id().is_some());
    let _ = guard1.try_wait_code().expect("try_wait_code");
    let _ = guard1.wait_code();
    // Idempotent terminate_and_wait after reap succeeds cleanly, and subsequent wait_code fails
    // closed with ProcessError::SpawnFailed.
    guard1.terminate_and_wait().expect("idempotent terminate");
    assert_eq!(guard1.id(), None);
    assert!(matches!(
        guard1.wait_code(),
        Err(KitError::Process(
            liminika_runtime::ProcessError::SpawnFailed(_)
        ))
    ));

    // Explicit terminate_and_wait + Drop guard on second child.
    let step2 = step_runtime_for_clearances(&mut rt, SpaceId(0), 0b0100, 1_770_000_502);
    let mut guard2 = spawn_guarded_verified_process(
        step2.commit.expect("commit 2"),
        crc,
        step2.epoch,
        &bin_path,
        bin_args,
    )
    .expect("spawn guarded child 2");
    guard2.terminate_and_wait().expect("terminate child 2");
    drop(guard2);
}

#[test]
fn real_kernel_commit_clearance_enforces_taint_rejection_and_verified_spawn() {
    use liminika_platform_process::VerifiedProcessLauncher;
    use liminika_runtime::{
        NoopStateStore, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, ProcessError,
        RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, VerifiedLaunchPermit,
        compile_lmnk_source_to_graph, default_runtime_bounds, default_runtime_residual,
    };

    let spec = r#"
lmnk 1.0
space pub_clean {
    sig_hint = 0x11223344
    port p0 { slot = 0 role = anchor }
    port p1 { slot = 1 }
    lane l0 { ports = p0 | p1 required = p0 bypass_ok = true }
}
space untrusted_sp {
    zone = confined
    sig_hint = 0x11223344
    port p0 { slot = 0 role = anchor tags = untrusted_in }
    port p1 { slot = 1 }
    lane l0 { ports = p0 | p1 required = p0 bypass_ok = true }
}
space ephemeral_sp {
    zone = confined
    sig_hint = 0x11223344
    port p0 { slot = 0 role = anchor restrict = ephemeral }
    port p1 { slot = 1 }
    lane l0 { ports = p0 | p1 required = p0 bypass_ok = true }
}
space confined_sp {
    zone = confined
    sig_hint = 0x11223344
    port p0 { slot = 0 role = anchor }
    port p1 { slot = 1 }
    lane l0 { ports = p0 | p1 required = p0 bypass_ok = true }
}
"#;
    let (_doc, bp, graph) = compile_lmnk_source_to_graph(
        spec,
        "launch_permit.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile launch permit blueprint");
    let crc = graph
        .node(SpaceId(0))
        .expect("pub_clean node")
        .topology_crc32;
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        WallClockSec::new(1_770_001_000),
    )
    .expect("runtime");
    let mut now_sec = 1_770_001_001u64;
    let mut step_commit = |rt: &mut Runtime, id: SpaceId, obs_tag: u8, obs_restrict: u8| {
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b11,
            read: 0b11,
            write: 0,
        });
        input.observations[0] = PortObservation {
            locality_sig: 0x1122_3344,
            lacuna_code: LACUNA_CODE_EXTERIOR,
            policy_tag: obs_tag,
            restrict_mask: obs_restrict,
            conflict_q7: 64,
            confidence_q7: Q7_MAX,
            ..PortObservation::unobserved()
        };
        input.observations[1] = PortObservation {
            locality_sig: 0x1122_3344,
            lacuna_code: LACUNA_CODE_EXTERIOR,
            conflict_q7: 64,
            confidence_q7: Q7_MAX,
            ..PortObservation::unobserved()
        };
        let telemetry = StaticTelemetrySource::new([1_024, 1_024]);
        let mut budget = StepBudget::new(8);
        now_sec += 1;
        let mut out = rt
            .step_space(
                StepRequest {
                    focus_id: id,
                    base_input: &input,
                    query_sig: 0x1122_3344,
                    telemetry: &telemetry,
                    hop_budget: &mut budget,
                    now_unix_sec: WallClockSec::new(now_sec),
                },
                None,
            )
            .expect("step_space");
        let ep = out.pulse.epoch_id.raw();
        (out.decision.take_commit_clearance(), ep)
    };

    // 1. Untrusted / ephemeral turns receive zero Commit clearance from Lv.1.
    assert!(
        step_commit(&mut rt, SpaceId(1), 0, 0).0.is_none(),
        "UNTRUSTED_IN space must not mint Commit clearance"
    );
    assert!(
        step_commit(&mut rt, SpaceId(2), 0, 0).0.is_none(),
        "RESTRICT_EPHEMERAL space must not mint Commit clearance"
    );

    // 2. Internal-memory spaces and turns carrying SECRET / LOCAL_ONLY / NO_EGRESS / LOCAL_ONLY
    //    restrict reject VerifiedLaunchPermit::from_commit_clearance fail-closed.
    for (tag, restrict) in [
        (POLICY_TAG_SECRET, 0),
        (POLICY_TAG_LOCAL_ONLY, 0),
        (0, RESTRICT_NO_EGRESS),
        (0, RESTRICT_LOCAL_ONLY),
    ] {
        let (commit_opt, ep) = step_commit(&mut rt, SpaceId(3), tag, restrict);
        let commit = commit_opt.expect("confined space mints internal Commit clearance");
        assert_eq!(
            VerifiedLaunchPermit::from_commit_clearance(commit, crc, ep).unwrap_err(),
            ProcessError::InvalidPermit
        );
    }

    let mut mint_clean = |rt: &mut Runtime| {
        let (commit, ep) = step_commit(rt, SpaceId(0), 0, 0);
        VerifiedLaunchPermit::from_commit_clearance(
            commit.expect("clean public turn must mint Commit clearance"),
            crc,
            ep,
        )
        .expect("clean Commit clearance must mint VerifiedLaunchPermit")
    };

    // 3. Invalid paths fail closed even with a real Commit-minted VerifiedLaunchPermit.
    let launcher = VerifiedProcessLauncher::new();
    assert_eq!(
        launcher
            .spawn_verified(mint_clean(&mut rt), Path::new("relative_bin"), &[])
            .unwrap_err(),
        ProcessError::InvalidPermit
    );

    let dir_guard = TempDirGuard::new("permit_launch_e2e");
    let dir = dir_guard.path().to_path_buf();
    assert_eq!(
        launcher
            .spawn_verified(mint_clean(&mut rt), &dir, &[])
            .unwrap_err(),
        ProcessError::InvalidPermit
    );
    let with_parent = dir.join("sub").join("..").join("bin");
    assert_eq!(
        launcher
            .spawn_verified(mint_clean(&mut rt), &with_parent, &[])
            .unwrap_err(),
        ProcessError::InvalidPermit
    );

    // 4. Real verified spawn through Runtime -> step_kernel_validated -> VerifiedLaunchPermit.
    #[cfg(windows)]
    let (exe, args): (PathBuf, &[&str]) = {
        let sysroot = std::env::var_os("SystemRoot").expect("SystemRoot must exist on Windows");
        let p = PathBuf::from(sysroot).join("System32").join("whoami.exe");
        assert!(p.is_file(), "expected System32 binary {}", p.display());
        (p, &["/user", "/nh"])
    };
    #[cfg(not(windows))]
    let (exe, args): (PathBuf, &[&str]) = resolve_verified_os_binary();

    let mut child = launcher
        .spawn_verified(mint_clean(&mut rt), &exe, args)
        .expect("verified spawn with real Commit clearance must succeed");
    let status = child.wait().expect("wait child");
    assert!(status.success());

    #[cfg(unix)]
    {
        // Negative control: Unix leaf symlink targeting the verified OS binary MUST be rejected.
        let sym_exe = dir.join("alias_bin");
        std::os::unix::fs::symlink(&exe, &sym_exe).expect("create leaf symlink");
        assert_eq!(
            launcher
                .spawn_verified(mint_clean(&mut rt), &sym_exe, args)
                .unwrap_err(),
            ProcessError::InvalidPermit
        );
    }

    #[cfg(windows)]
    {
        // Verify env_clear strips inherited parent USERNAME across the child process boundary.
        let marker = dir.join("leaked_env.txt");
        let sysroot = std::env::var_os("SystemRoot").expect("SystemRoot must exist on Windows");
        let cmd_exe = PathBuf::from(sysroot).join("System32").join("cmd.exe");
        let probe = format!("if defined USERNAME echo LEAK>\"{}\"", marker.display());
        let mut probe_child = launcher
            .spawn_verified(mint_clean(&mut rt), &cmd_exe, &["/C", &probe])
            .expect("spawn cmd env probe");
        let _ = probe_child.wait();
        assert!(
            !marker.exists(),
            "parent USERNAME env var leaked across env_clear boundary"
        );
    }
}

#[test]
fn real_disk_lmnkl_v1_epoch_reload_matches_ram_lru_hit_bit_exact() {
    use liminika_runtime::LogicalEpoch;

    let dir_guard = TempDirGuard::new("disk_lru_parity");
    let base = dir_guard.path();
    let origin = WallClockSec::new(1_700_000_000);
    let telemetry = StaticTelemetrySource::new([2_000, 2_000]);

    let make_in = |sig: u32| {
        let mut inp = KernelInput::empty();
        inp.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b01,
            read: 0b01,
            write: 0,
        });
        inp.observations[0].locality_sig = sig;
        inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
        inp.observations[0].confidence_q7 = 100;
        inp
    };

    // 1. Single-parent chain: RAM LRU hit (cap=4) vs real FsSlotStore `.lmnkl` reload (cap=1).
    let src = r#"
lmnk 1.0
space root {
    zone = confined
    role = anchor
    cadence = 60s
    state = "local/root.lmnkl"
}
space branch {
    parents = root:1
    zone = confined
    role = subspace
    cadence = 60s
    state = "local/branch.lmnkl"
}
space leaf {
    parents = branch:1
    zone = confined
    role = temporal
    parent_decay_epochs = 2
    state = "local/leaf.lmnkl"
}
"#;
    let bp_path = base.join("parity.lmnk");
    fs::write(&bp_path, src).expect("write parity.lmnk");

    let run_workload = |slot_dir: &Path, lru_cap: usize| {
        let ring = SlotKeyRing::new(test_kek(0xA1), Some(test_kek(0xB2))).expect("ring");
        let (_, mut rt, _) = open_persistent_runtime_session(
            &bp_path,
            slot_dir,
            ring,
            lru_cap,
            DecayUnitSec::new(60),
            origin,
        )
        .expect("open session");

        let mut b = StepBudget::new(4);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(1),
                    base_input: &make_in(0x1111_2222),
                    query_sig: 0x1111_2222,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin,
                },
                None,
            )
            .expect("step branch");
        let mut b = StepBudget::new(4);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(2),
                    base_input: &make_in(0x3333_4444),
                    query_sig: 0x3333_4444,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin,
                },
                None,
            )
            .expect("step leaf");

        for step_i in 1..=6u64 {
            let mut b = StepBudget::new(4);
            let _ = rt
                .step_space(
                    StepRequest {
                        focus_id: SpaceId(1),
                        base_input: &make_in(0x1111_2222),
                        query_sig: 0x1111_2222,
                        telemetry: &telemetry,
                        hop_budget: &mut b,
                        now_unix_sec: origin.saturating_add_sec(step_i * 10),
                    },
                    None,
                )
                .expect("advance branch");
        }

        let mut b = StepBudget::new(4);
        let out = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(2),
                    base_input: &make_in(0x3333_4444),
                    query_sig: 0x3333_4444,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(120),
                },
                None,
            )
            .expect("wake leaf");
        let hdr = rt
            .whole_view(TelemetryScope::LocalInclusive)
            .space_epoch_header(SpaceId(2))
            .expect("header");
        let st = rt
            .resident_state(SpaceId(2), TelemetryScope::LocalInclusive)
            .expect("state")
            .clone();
        (out, hdr, st)
    };

    let (out_ram, hdr_ram, st_ram) = run_workload(&base.join("ram_slots"), 4);
    let (out_disk, hdr_disk, st_disk) = run_workload(&base.join("disk_slots"), 1);
    assert_eq!((out_ram.absence_ticks, out_disk.absence_ticks), (3, 3));
    assert_eq!(
        (
            out_ram.pulse.parent_delta_epochs,
            out_disk.pulse.parent_delta_epochs
        ),
        (6, 6)
    );
    assert_eq!(out_ram.pulse, out_disk.pulse);
    assert_eq!(hdr_ram, hdr_disk);
    assert_eq!(hdr_disk.last_seen_parent_epoch, LogicalEpoch::new(7));
    assert_eq!(hdr_disk.phase_window_bits, (1u32 << 6) | 1);
    assert_eq!(st_ram, st_disk);

    // 2. Multi-parent (3 parents) paged vs unpaged real-disk `.lmnkl` v1 reload parity.
    let mp_src = r#"
lmnk 1.0
space root { zone = confined role = anchor cadence = 60s state = "local/mp_root.lmnkl" }
space p0 { parents = root:1 zone = confined role = subspace cadence = 60s state = "local/mp_p0.lmnkl" }
space p1 { parents = root:2 zone = confined role = subspace cadence = 60s state = "local/mp_p1.lmnkl" }
space p2 { parents = root:3 zone = confined role = subspace cadence = 60s state = "local/mp_p2.lmnkl" }
space join_leaf {
    parents = p0:1 | p1:1 | p2:1
    zone = confined
    role = temporal
    parent_decay_epochs = 2
    state = "local/mp_join_leaf.lmnkl"
}
"#;
    let mp_path = base.join("mp_parity.lmnk");
    fs::write(&mp_path, mp_src).expect("write mp_parity.lmnk");

    let run_mp = |slot_dir: &Path, lru_cap: usize| {
        let ring = SlotKeyRing::new(test_kek(0xA1), Some(test_kek(0xB2))).expect("ring");
        let (_, mut rt, _) = open_persistent_runtime_session(
            &mp_path,
            slot_dir,
            ring,
            lru_cap,
            DecayUnitSec::new(60),
            origin,
        )
        .expect("open mp session");
        let step_n = |rt: &mut Runtime, id: SpaceId, sig: u32, count: u64, t_base: u64| {
            for k in 0..count {
                let mut b = StepBudget::new(4);
                let _ = rt
                    .step_space(
                        StepRequest {
                            focus_id: id,
                            base_input: &make_in(sig),
                            query_sig: sig,
                            telemetry: &telemetry,
                            hop_budget: &mut b,
                            now_unix_sec: origin.saturating_add_sec(t_base + k * 5),
                        },
                        None,
                    )
                    .expect("mp step");
            }
        };
        step_n(&mut rt, SpaceId(1), 0x1010_0001, 1, 0);
        step_n(&mut rt, SpaceId(2), 0x1010_0002, 2, 10);
        step_n(&mut rt, SpaceId(3), 0x1010_0003, 3, 20);
        step_n(&mut rt, SpaceId(4), 0x2020_0004, 1, 35);
        step_n(&mut rt, SpaceId(1), 0x1010_0001, 2, 40);
        step_n(&mut rt, SpaceId(2), 0x1010_0002, 4, 60);
        step_n(&mut rt, SpaceId(3), 0x1010_0003, 6, 90);
        let mut b = StepBudget::new(4);
        let out = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(4),
                    base_input: &make_in(0x2020_0004),
                    query_sig: 0x2020_0004,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(150),
                },
                None,
            )
            .expect("wake join_leaf");
        let st = rt
            .resident_state(SpaceId(4), TelemetryScope::LocalInclusive)
            .expect("join_leaf state")
            .clone();
        (out, st)
    };
    let (mp_out_ram, mp_st_ram) = run_mp(&base.join("mp_ram_slots"), 16);
    let (mp_out_disk, mp_st_disk) = run_mp(&base.join("mp_disk_slots"), 1);
    assert_eq!(mp_out_ram.pulse, mp_out_disk.pulse);
    assert_eq!(mp_out_ram.absence_ticks, mp_out_disk.absence_ticks);
    assert_eq!(mp_st_ram, mp_st_disk);
    assert_eq!(
        mp_st_disk.meta.last_seen_parent_epochs,
        [
            LogicalEpoch::new(3),
            LogicalEpoch::new(6),
            LogicalEpoch::new(9),
            LogicalEpoch::ZERO,
        ]
    );
    assert_eq!(
        mp_st_disk.meta.bound_axis_count,
        liminika_runtime::RUNTIME_BOUND_AXES as u8
    );
}
