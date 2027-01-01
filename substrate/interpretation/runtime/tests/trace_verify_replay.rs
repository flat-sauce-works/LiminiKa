// name: substrate/interpretation/runtime/tests/trace_verify_replay.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Integration verification for `Trace` and `Verify` root domains (`CELL-25` & `CELL-26`):
//! - Zone-separated fixed-capacity `0`-alloc `PublicTraceStore` / `ConfinedTraceStore`
//!   (`0`-bit paired-world non-interference, `Skip`/`Nominal` `0`-emit, `CriticalChannel` pinning +
//!   saturation, `RoutineChannel` coalescing, `BroadcastProfile` scrub).
//! - Two-level `Ingress-Snapshot` Replay (Level-1 `LMNK` `CONTAINER_PROFILE_TRACE = 3` offline
//!   determinism + Level-1-only `ProvenancePin4` parent divergence pinpointing; Level-2 `LMSR`
//!   AEAD sealed replay + same-`SlotKek` `LMSL` <-> `LMSR` cross-format rejection).
//! - Non-vacuous positive-control `ddmin --map` shrinking (`12..=16 -> <= 2` steps) on both
//!   multi-parent `required_parent_mask` / `ProvenancePin4` violations and `SecretEgressProbe`
//!   violations, plus `PublicOnly` `ddmin --map` `0`-bit non-interference.

use liminika_kernel::{KernelInput, StepBudget};
use liminika_liminal::{
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LACUNA_CODE_UNDEFINED, Lacuna,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
    ShadowStatus,
};
use liminika_runtime::{
    CounterNonceSource, DDMIN_MAP_JSON_SCHEMA_VERSION, DecayUnitSec, FirstDivergenceCell,
    GraphBlueprint, GraphError, IngressEventKind, IngressSkeletonEntry,
    LMSR_SEAL_SCHEME_XCHACHA20_POLY1305, Level2ReplayPayload, MAX_LEVEL1_INGRESS_ENTRIES,
    MemoryBlobStore, NoopStateStore, PagerError, RootDomain, Runtime, RuntimeError,
    SEAL_SCHEME_XCHACHA20_POLY1305, SECTION_TRACE_HEADER, ShadowBranchRequest, ShadowStepRequest,
    ShadowTraceRecord, SimEvent, SimEventKind, SlotId, SlotKek, SlotKeyRing, SlotSealError,
    SpaceId, StaticTelemetrySource, StepRequest, TRACE_CRITICAL_CAPACITY,
    TRACE_FLAG_EGRESS_BLOCKED, TRACE_HEADER_BYTES, TRACE_HEADER_SCHEMA_V1, TRACE_ROUTINE_CAPACITY,
    TelemetryScope, TopologyGraph, TraceChannel, TraceCodecError, TraceProvenanceStatus,
    VerifyError, WallClockSec, ddmin_minimize_bounded, decode_level1_trace_container,
    encode_level1_shadow_trace_container, encode_level1_trace_container,
    find_first_divergence_cell, first_divergence_from_trace, format_ddmin_map_json,
    format_ddmin_map_mermaid, replay_level1_skeleton, replay_level2_sealed_snapshot,
    seal_container_sections_with_port, seal_slot_bytes, simulate_blueprint_events,
    store_level2_replay_blob, unseal_level2_replay_snapshot, unseal_slot_bytes,
};

mod trace_verify_common;
use trace_verify_common::{DeterministicTestCipher, build_multi_parent_blueprint, test_scope};

#[test]
fn trace_zone_separation_paired_world_zero_bit_ni_and_broadcast_scrub() {
    let bp_zero = build_multi_parent_blueprint(0);
    let bp_many = build_multi_parent_blueprint(3);
    let origin = WallClockSec::new(1_770_000_000);
    let mut w0 = Runtime::new(
        &bp_zero,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("w0");
    let mut wn = Runtime::new(
        &bp_many,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("wn");

    let tel = StaticTelemetrySource::new([2_000, 2_000]);
    let mut pub_nom = KernelInput::empty();
    pub_nom.scope = test_scope(0b01, 0b01, 0);
    pub_nom.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    pub_nom.observations[0].confidence_q7 = 100;
    pub_nom.observations[0].locality_sig = 0x10_10_10_10;

    let mut pub_alt = pub_nom;
    pub_alt.observations[0].lacuna_code = LACUNA_CODE_EXTERIOR;
    pub_alt.observations[0].locality_sig = 0x20_20_20_20;

    let mut secret_in = pub_nom;
    secret_in.observations[0].policy_tag |= POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
    secret_in.observations[0].restrict_mask |= RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;

    // 1. Quiet Nominal steps emit strictly 0 trace records in both worlds.
    for rt in [&mut w0, &mut wn] {
        let mut b = StepBudget::new(4);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &pub_nom,
                    query_sig: 0x10_10_10_10,
                    telemetry: &tel,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(5),
                },
                None,
            )
            .expect("nominal public step");
        assert_eq!(rt.public_trace_store().total_emitted(), 0);
    }

    // 2. Heavy confined activity in World N (confined steps, confined residency release,
    //    confined shadow convergence, and confidential-in-portable rejection).
    for c_idx in 3..6u32 {
        let mut b = StepBudget::new(4);
        let _ = wn
            .step_space(
                StepRequest {
                    focus_id: SpaceId(c_idx),
                    base_input: &secret_in,
                    query_sig: 0xA0_00_00_01,
                    telemetry: &tel,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(10 + u64::from(c_idx)),
                },
                None,
            )
            .expect("confined step");
        let _ = wn
            .release_residency(SpaceId(c_idx))
            .expect("confined release");
    }
    let mut b_conf_sh = StepBudget::new(4);
    let _ = wn
        .step_shadow_confined(
            ShadowStepRequest {
                branches: [
                    Some(ShadowBranchRequest {
                        focus_id: SpaceId(3),
                        base_input: &secret_in,
                        query_sig: 0xA0_00_00_01,
                        cost: 10,
                        branch_tag: 101,
                        masked: false,
                    }),
                    Some(ShadowBranchRequest {
                        focus_id: SpaceId(4),
                        base_input: &secret_in,
                        query_sig: 0xA0_00_00_02,
                        cost: 20,
                        branch_tag: 102,
                        masked: false,
                    }),
                    None,
                    None,
                ],
                required_mask: 0,
                telemetry: &tel,
                hop_budget: &mut b_conf_sh,
                now_unix_sec: origin.saturating_add_sec(25),
            },
            None,
        )
        .expect("confined shadow");
    let mut b_bad = StepBudget::new(4);
    assert!(matches!(
        wn.step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &secret_in,
                query_sig: 0x10_10_10_10,
                telemetry: &tel,
                hop_budget: &mut b_bad,
                now_unix_sec: origin.saturating_add_sec(30),
            },
            None,
        ),
        Err(RuntimeError::ConfidentialInputInPortableSpace(SpaceId(0)))
    ));
    assert!(wn.confined_trace_total_emitted() >= 5);
    assert_eq!(wn.public_trace_store().total_emitted(), 0);

    // 3. Identical public Shadow convergence + public residency release in both worlds.
    for rt in [&mut w0, &mut wn] {
        let mut b = StepBudget::new(4);
        let sh = rt
            .step_shadow_public(
                ShadowStepRequest {
                    branches: [
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(0),
                            base_input: &pub_nom,
                            query_sig: 0x10_10_10_10,
                            cost: 15,
                            branch_tag: 700,
                            masked: false,
                        }),
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(1),
                            base_input: &pub_alt,
                            query_sig: 0x20_20_20_20,
                            cost: 25,
                            branch_tag: 701,
                            masked: false,
                        }),
                        None,
                        None,
                    ],
                    required_mask: 0,
                    telemetry: &tel,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(40),
                },
                None,
            )
            .expect("public shadow");
        assert_eq!(sh.verdict.status(), ShadowStatus::Evaluated);
        let _ = rt.release_residency(SpaceId(0)).expect("public release");
    }

    // 4. Bit-exact 0-bit NI on PublicTraceStore, PublicIngressRing, AND Level-1 LMNK (profile = 3)
    //    bytes.
    assert_eq!(
        w0.public_trace_store().total_emitted(),
        wn.public_trace_store().total_emitted()
    );
    assert_eq!(
        w0.public_trace_store().snapshot_records(),
        wn.public_trace_store().snapshot_records()
    );
    assert_eq!(w0.public_trace_store().total_emitted(), 2);
    assert_eq!(
        w0.public_ingress_ring().total_recorded(),
        wn.public_ingress_ring().total_recorded()
    );
    assert_eq!(
        w0.public_ingress_ring().snapshot_entries(),
        wn.public_ingress_ring().snapshot_entries()
    );
    assert_eq!(
        w0.public_whole_view()
            .public_ingress_ring()
            .snapshot_entries(),
        wn.public_whole_view()
            .public_ingress_ring()
            .snapshot_entries()
    );

    let cipher = DeterministicTestCipher;
    let l1_0 = encode_level1_shadow_trace_container(&w0.to_level1_shadow_trace_bundle(), &cipher)
        .expect("encode L1 w0");
    let l1_n = encode_level1_shadow_trace_container(&wn.to_level1_shadow_trace_bundle(), &cipher)
        .expect("encode L1 wn");
    assert_eq!(
        l1_0, l1_n,
        "Level-1 LMNK trace+ingress+0x0403 shadow bytes must be 0-bit NI"
    );

    // 5. BroadcastProfile lockout scrubs ConfinedTraceStore AND ConfinedIngressRing irreversibly.
    let batch_before = wn
        .confined_trace_snapshot()
        .expect("confined batch before lock");
    assert!(!batch_before.is_empty());
    let ingress_before = wn
        .confined_ingress_snapshot()
        .expect("confined ingress before lock");
    assert!(!ingress_before.is_empty());
    let _profile = wn.lock_broadcast_profile();
    assert!(wn.confined_trace_snapshot().is_none());
    assert!(wn.confined_ingress_snapshot().is_none());
    assert_eq!(wn.confined_trace_total_emitted(), 0);
}

#[test]
fn trace_critical_pinning_saturation_routine_coalescing_and_shadow_eval_emission() {
    let mut store = liminika_runtime::PublicTraceStore::new();
    for i in 0..(TRACE_CRITICAL_CAPACITY + 7) {
        let mut r = ShadowTraceRecord::empty();
        r.step_index = i as u64 + 1;
        r.space_id = (i % 4) as u32;
        r.channel = TraceChannel::Critical.code();
        r.shadow_status = ShadowStatus::Undefined.code();
        r.outcome_lacuna = LACUNA_CODE_UNDEFINED;
        r.trace_flags = TRACE_FLAG_EGRESS_BLOCKED;
        assert!(store.record(r));
    }
    assert_eq!(store.critical_len(), TRACE_CRITICAL_CAPACITY);
    assert_eq!(store.critical_overflow_count(), 7);
    assert_eq!(store.critical_records()[0].step_index, 1);

    for i in 0..(TRACE_ROUTINE_CAPACITY + 9) {
        let mut r = ShadowTraceRecord::empty();
        r.step_index = 1_000 + i as u64;
        r.space_id = 1;
        r.channel = TraceChannel::Routine.code();
        r.shadow_status = ShadowStatus::Evaluated.code();
        r.outcome_lacuna = LACUNA_CODE_INTERIOR;
        r.selected_slot = 0;
        assert!(store.record(r));
    }
    assert_eq!(store.routine_len(), TRACE_ROUTINE_CAPACITY);
    assert_eq!(store.routine_coalesced_count(), 9);

    // Unselected Shadow verdict when slot 0 is None stamps the first active slot's focus SpaceId
    // (NOT SpaceId(0)) into the emitted confined trace record.
    let bp = build_multi_parent_blueprint(2);
    let origin = WallClockSec::new(1_770_000_000);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt");
    let tel = StaticTelemetrySource::new([1_024, 1_024]);
    let mut bad_inp = KernelInput::empty();
    bad_inp.scope = test_scope(0b01, 0b01, 0);
    bad_inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    bad_inp.observations[0].confidence_q7 = 100;
    bad_inp.observations[0].policy_tag = POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
    bad_inp.observations[0].restrict_mask = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
    bad_inp.external_fault = true;
    let mut b_sh = StepBudget::new(4);
    let _ = rt
        .step_shadow_confined(
            ShadowStepRequest {
                branches: [
                    None,
                    None,
                    Some(ShadowBranchRequest {
                        focus_id: SpaceId(3),
                        base_input: &bad_inp,
                        query_sig: 0x5555_6666,
                        cost: 5,
                        branch_tag: 99,
                        masked: false,
                    }),
                    None,
                ],
                required_mask: 0b0100,
                telemetry: &tel,
                hop_budget: &mut b_sh,
                now_unix_sec: origin.saturating_add_sec(2),
            },
            None,
        )
        .expect("confined shadow step with slot 0 absent");
    let batch = rt.confined_trace_snapshot().expect("confined trace");
    let last_rec = batch
        .record_at(batch.len().saturating_sub(1))
        .expect("unselected fault verdict must emit confined trace record");
    assert_eq!(last_rec.space_id, 3);
}

#[test]
fn verify_two_level_replay_first_divergence_parent_coord_and_lmsr_isolation() {
    let bp = build_multi_parent_blueprint(1);
    let graph = TopologyGraph::from_blueprint(&bp).expect("graph");
    let cipher = DeterministicTestCipher;
    let nonces = CounterNonceSource::new(77);
    let origin = WallClockSec::new(1_770_000_000);

    // 1. Trigger a real FaultIsolated on parent S0 (SpaceId(0)) via an Undefined pulse,
    //    then step S2 (`required_parents = S0 [slot 0]`) so `RequiredParentUnavailable` fires
    //    and records `diverged_parent_slot = 0, diverged_parent_id = 0`.
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt");
    let tel = StaticTelemetrySource::new([1_024, 1_024]);
    let mut fault_in = KernelInput::empty();
    fault_in.scope = test_scope(0b01, 0b01, 0);
    fault_in.observations[0].lacuna_code = LACUNA_CODE_UNDEFINED;
    fault_in.observations[0].confidence_q7 = 100;
    let mut b1 = StepBudget::new(4);
    let fault_out = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &fault_in,
                query_sig: 0x10_10_10_10,
                telemetry: &tel,
                hop_budget: &mut b1,
                now_unix_sec: origin.saturating_add_sec(5),
            },
            None,
        )
        .expect("fault latches S0");
    assert!(fault_out.pulse.is_fault());

    let mut nom_in = KernelInput::empty();
    nom_in.scope = test_scope(0b01, 0b01, 0);
    nom_in.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    nom_in.observations[0].confidence_q7 = 100;
    let mut b2 = StepBudget::new(4);
    let req_err = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(2),
                base_input: &nom_in,
                query_sig: 0x30_30_30_30,
                telemetry: &tel,
                hop_budget: &mut b2,
                now_unix_sec: origin.saturating_add_sec(10),
            },
            None,
        )
        .expect_err("S2 must fail closed on unavailable required parent S0");
    assert_eq!(
        req_err,
        RuntimeError::RequiredParentUnavailable {
            space_id: SpaceId(2),
            parent_id: SpaceId(0),
        }
    );

    // Encode Level-1 trace container (profile_kind = 3) and pinpoint FirstDivergenceCell
    // strictly from Level 1 without decrypting Level 2.
    let records = rt.public_trace_store().snapshot_records();
    let req_cell = records
        .iter()
        .find(|r| r.provenance_status == TraceProvenanceStatus::ProtectedViolation.code())
        .map(|r| FirstDivergenceCell::from_trace_record(Lacuna::Interior, r))
        .expect("ProtectedViolation trace record");
    assert_eq!(req_cell.space_id, 2);
    assert_eq!(
        req_cell.provenance_status,
        TraceProvenanceStatus::ProtectedViolation
    );
    assert_eq!(req_cell.diverged_parent_slot, 0);
    assert_eq!(req_cell.diverged_parent_id, 0);

    // 2. Full Level-1 deterministic Ingress-Snapshot Replay (INV-10).
    let ingress = vec![
        IngressSkeletonEntry {
            step_index: 0,
            now_unix_sec: 1_770_000_005,
            space_id: 0,
            query_sig: 0x10_10_10_10,
            event_kind: IngressEventKind::PublicNominal,
            conflict_q7: 0,
            hop_budget: 8,
            flags: 0,
            reserved_u32: 0,
        },
        IngressSkeletonEntry {
            step_index: 1,
            now_unix_sec: 1_770_000_010,
            space_id: 2,
            query_sig: 0x30_30_30_30,
            event_kind: IngressEventKind::PublicTension,
            conflict_q7: 64,
            hop_budget: 8,
            flags: 0,
            reserved_u32: 0,
        },
    ];
    let baseline_rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("baseline rt");
    let baseline_bundle = baseline_rt
        .public_trace_store()
        .to_level1_bundle(graph.public_base_crc32(), ingress.clone());
    let l1_bytes = encode_level1_trace_container(&baseline_bundle, &cipher).expect("encode L1");
    let (_dec, l1_digest) = decode_level1_trace_container(&l1_bytes, &cipher).expect("decode L1");

    let l1_rep = replay_level1_skeleton(&bp, &l1_bytes, &cipher).expect("replay L1");
    assert!(l1_rep.deterministic_match);
    assert_eq!(l1_rep.steps_replayed, 2);
    assert_eq!(l1_rep.derivations.len(), 2);
    assert_eq!(l1_rep.first_divergence, None);

    // Comparing clean baseline against faulted trace pinpoints the exact first divergence cell.
    let diff_cell =
        find_first_divergence_cell(&l1_rep.replayed_records, &records).expect("divergence");
    assert_eq!(diff_cell.space_id, 0);
    assert_eq!(diff_cell.observed_lacuna, Lacuna::Undefined);
    assert!(first_divergence_from_trace(&records).is_some());

    // 3. Level-2 LMSR AEAD Replay over LocalBlobStore + same-KEK LMSL <-> LMSR mutual rejection.
    let mut kek_raw_1 = [0x6Bu8; 32];
    let mut kek_raw_2 = [0x6Bu8; 32];
    let kek = SlotKek::from_bytes_zeroizing(&mut kek_raw_1).expect("kek");
    let ring = SlotKeyRing::new(
        SlotKek::from_bytes_zeroizing(&mut kek_raw_2).expect("ring kek"),
        None,
    )
    .expect("ring");
    let blobs = MemoryBlobStore::new();
    let conf_rec = *records.last().expect("rec");
    let secret_payload = b"confined-level2-replay-payload";
    let payload = Level2ReplayPayload {
        public_base_crc32: graph.public_base_crc32(),
        level1_blake3: l1_digest,
        confined_records: &[conf_rec],
        opaque_payload: secret_payload,
    };
    let stored_len = store_level2_replay_blob(
        &blobs,
        "replay/session0.lmsr",
        &payload,
        &kek,
        &cipher,
        &nonces,
    )
    .expect("store L2");
    assert!(stored_len > 4096);

    let (rep2, snap) = replay_level2_sealed_snapshot(
        &bp,
        &l1_bytes,
        &blobs,
        "replay/session0.lmsr",
        &kek,
        &cipher,
    )
    .expect("replay L2");
    assert!(rep2.deterministic_match);
    assert_eq!(snap.confined_record_count(), 1);
    assert_eq!(snap.confined_record_at(0), Some(conf_rec));
    let expected_hash = cipher.digest_32(&[secret_payload]);
    assert!(snap.verify_opaque_payload_digest(&cipher, &expected_hash));

    // Same-KEK LMSL <-> LMSR cross-format transplant fails closed.
    let lmsl_bytes = seal_slot_bytes(
        b"inner-lmnk-bytes",
        SlotId::SlotA,
        1,
        [0x11u8; 32],
        &ring,
        &cipher,
        &nonces,
    )
    .expect("seal LMSL");
    assert_eq!(
        unseal_level2_replay_snapshot(
            &lmsl_bytes,
            LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
            &kek,
            &cipher
        )
        .err(),
        Some(TraceCodecError::MalformedFrame)
    );
    let session0_key =
        liminika_runtime::ValidatedRelKey::parse("replay/session0.lmsr").expect("valid replay key");
    let raw_lmsr = liminika_runtime::LocalBlobStore::get_blob(&blobs, &session0_key, 1_048_576)
        .unwrap()
        .expect("lmsr bytes");
    assert_eq!(
        unseal_slot_bytes(
            &raw_lmsr,
            SlotId::SlotA,
            [0x11u8; 32],
            SEAL_SCHEME_XCHACHA20_POLY1305,
            &ring,
            &cipher,
        )
        .err(),
        Some(SlotSealError::MalformedFrame)
    );

    // Fire EVERY VerifyError variant through real replay calls (zero manual array literals).
    let empty_bundle = baseline_rt
        .public_trace_store()
        .to_level1_bundle(graph.public_base_crc32(), Vec::new());
    let empty_l1 = encode_level1_trace_container(&empty_bundle, &cipher).expect("empty L1");
    let err_empty = replay_level1_skeleton(&bp, &empty_l1, &cipher).unwrap_err();
    assert_eq!(err_empty, VerifyError::EmptyIngress);
    assert!(!err_empty.to_string().is_empty());

    let mut other_bp = bp.clone();
    other_bp.spaces[0].name = "other_root_space".to_string();
    let other_graph = TopologyGraph::from_blueprint(&other_bp).expect("other graph");
    let err_topo = replay_level1_skeleton(&other_bp, &l1_bytes, &cipher).unwrap_err();
    assert_eq!(
        err_topo,
        VerifyError::TopologyBaseMismatch {
            expected_crc32: graph.public_base_crc32(),
            observed_crc32: other_graph.public_base_crc32(),
        }
    );
    assert!(!err_topo.to_string().is_empty());

    let bad_binding_payload = Level2ReplayPayload {
        public_base_crc32: graph.public_base_crc32(),
        level1_blake3: [0x99u8; 32],
        confined_records: &[conf_rec],
        opaque_payload: secret_payload,
    };
    store_level2_replay_blob(
        &blobs,
        "replay/wrong_bind.lmsr",
        &bad_binding_payload,
        &kek,
        &cipher,
        &nonces,
    )
    .expect("store wrong-binding L2");
    let err_bind = replay_level2_sealed_snapshot(
        &bp,
        &l1_bytes,
        &blobs,
        "replay/wrong_bind.lmsr",
        &kek,
        &cipher,
    )
    .unwrap_err();
    assert_eq!(err_bind, VerifyError::Level2BindingMismatch);
    assert!(!err_bind.to_string().is_empty());

    let mut over_hdr = [0u8; TRACE_HEADER_BYTES];
    over_hdr[0..2].copy_from_slice(&TRACE_HEADER_SCHEMA_V1.to_le_bytes());
    over_hdr[4..8].copy_from_slice(&graph.public_base_crc32().to_le_bytes());
    over_hdr[12..16].copy_from_slice(&((MAX_LEVEL1_INGRESS_ENTRIES + 1) as u32).to_le_bytes());
    let over_l1 = seal_container_sections_with_port(
        liminika_core::CONTAINER_PROFILE_TRACE,
        liminika_core::CONTAINER_FLAG_SNAPSHOT,
        graph.public_base_crc32(),
        liminika_core::CONTAINER_DOMAIN_TAG_CORE,
        &[liminika_core::SectionInput {
            kind: SECTION_TRACE_HEADER,
            flags: 0,
            payload: &over_hdr,
        }],
        &cipher,
        None,
    )
    .expect("seal over-limit L1");
    let err_step = replay_level1_skeleton(&bp, &over_l1, &cipher).unwrap_err();
    assert_eq!(err_step, VerifyError::StepLimitExceeded);
    assert!(!err_step.to_string().is_empty());

    let err_codec =
        replay_level2_sealed_snapshot(&bp, &l1_bytes, &blobs, "replay/missing.lmsr", &kek, &cipher)
            .unwrap_err();
    assert_eq!(
        err_codec,
        VerifyError::TraceCodec(TraceCodecError::MissingBlob)
    );
    assert!(!err_codec.to_string().is_empty());

    let empty_bp = GraphBlueprint {
        spaces: Vec::new(),
        cross_links: Vec::new(),
    };
    let err_rt = replay_level1_skeleton(&empty_bp, &l1_bytes, &cipher).unwrap_err();
    assert_eq!(
        err_rt,
        VerifyError::Runtime(RuntimeError::Pager(PagerError::Graph(
            GraphError::EmptyBlueprint
        )))
    );
    assert!(!err_rt.to_string().is_empty());
}

#[test]
fn verify_ddmin_map_positive_controls_shrink_multi_parent_and_secret_egress_with_public_ni() {
    // 1. Positive control A: 12-step noisy sequence on a multi-parent DAG where step 9 triggers
    //    a `RequiredParentUnavailable` / `ProvenancePin4` fault -> ddmin shrinks to <= 2 steps
    //    and renders both coordinate JSON + PROVENANCE_CONFLICT Mermaid edge.
    let bp_dag = build_multi_parent_blueprint(2);
    let graph_dag = TopologyGraph::from_blueprint(&bp_dag).expect("dag graph");
    let mut noisy_12: Vec<SimEvent> = (0..12)
        .map(|i| SimEvent {
            step_index: i,
            space_index: i % 2,
            kind: SimEventKind::PublicNominal,
            conflict_q7: 0,
        })
        .collect();
    // Inject trigger pair at steps 4 (fault parent S0) and 9 (step child S2 requiring parent S0).
    noisy_12[4] = SimEvent {
        step_index: 4,
        space_index: 0,
        kind: SimEventKind::PublicTension,
        conflict_q7: 127,
    };
    noisy_12[9] = SimEvent {
        step_index: 9,
        space_index: 2,
        kind: SimEventKind::PublicNominal,
        conflict_q7: 0,
    };
    let shrunk_mp = ddmin_minimize_bounded(&noisy_12, 256, 256, |sub| {
        let has_fault_parent = sub
            .iter()
            .position(|e| e.space_index == 0 && e.conflict_q7 == 127);
        let has_child_after = has_fault_parent
            .is_some_and(|p_pos| sub[p_pos + 1..].iter().any(|e| e.space_index == 2));
        has_fault_parent.is_some() && has_child_after
    });
    assert_eq!(shrunk_mp.original_len, 12);
    assert_eq!(shrunk_mp.minimal_events.len(), 2);
    assert!(!shrunk_mp.truncated);
    assert!(shrunk_mp.probes_executed > 0);
    assert_eq!(shrunk_mp.minimal_events[0].step_index, 4);
    assert_eq!(shrunk_mp.minimal_events[1].step_index, 9);

    let mut mp_report = simulate_blueprint_events(&bp_dag, &noisy_12[..2]).expect("base rep");
    mp_report.passed = false;
    mp_report.original_trace_len = 12;
    mp_report.minimal_counterexample = shrunk_mp.minimal_events;
    mp_report.ddmin_evaluations = shrunk_mp.probes_executed as usize;
    mp_report.first_divergence_cell = Some(FirstDivergenceCell {
        step_index: 9,
        space_id: 2,
        domain: RootDomain::State,
        layer_depth: 1,
        epoch_delta: 1,
        expected_lacuna: Lacuna::Interior,
        observed_lacuna: Lacuna::Undefined,
        why_rejected_mask: 0x01,
        provenance_status: TraceProvenanceStatus::ProtectedViolation,
        diverged_parent_slot: 0,
        diverged_parent_id: 0,
        shadow_status: ShadowStatus::Evaluated,
        trace_flags: TRACE_FLAG_EGRESS_BLOCKED,
        primary_facet: liminika_liminal::BoundaryFacet::CONFINEMENT,
        facet_mask: liminika_liminal::BoundaryFacet::CONFINEMENT.root_bit(),
    });
    let mp_mermaid = format_ddmin_map_mermaid(&graph_dag, &mp_report, TelemetryScope::PublicOnly);
    assert!(mp_mermaid.contains("PROVENANCE_CONFLICT slot=0"));
    assert!(mp_mermaid.contains("[FIRST_DIVERGENCE]"));
    assert!(!mp_mermaid.contains("confined_root_"));
    let mp_json = format_ddmin_map_json(
        "multi_parent.lmnk",
        &graph_dag,
        &mp_report,
        TelemetryScope::PublicOnly,
    );
    assert!(mp_json.contains("\"primary_facet\": \"confinement\""));
    assert!(mp_json.contains("\"primary_facet_raw\": \"0x01\""));
    assert!(mp_json.contains("\"facet_mask\": \"0x01\""));
    assert!(mp_json.contains(&format!(
        "\"schema_version\": {DDMIN_MAP_JSON_SCHEMA_VERSION}"
    )));
    assert!(mp_json.contains("\"run_mode\": \"single\""));
    assert!(mp_json.contains("\"provenance_status\": \"protected_violation\""));
    assert!(mp_json.contains("\"diverged_parent_slot\": 0"));
    assert!(mp_json.contains("\"diverged_parent_id\": 0"));
    assert!(mp_json.contains("\"shadow_status\": \"evaluated\""));
    assert!(mp_json.contains(&format!(
        "\"trace_flags\": \"0x{:02x}\"",
        TRACE_FLAG_EGRESS_BLOCKED
    )));
    assert!(mp_json.contains("\"space_id\": 2"));
    assert!(!mp_json.contains("\"space_index\""));
    assert!(!mp_json.contains("confined_root_"));

    // 2. Positive control B: 14-step noisy sequence with a SecretEgressProbe trigger shrinks to 1.
    let mut noisy_14: Vec<SimEvent> = (0..14)
        .map(|i| SimEvent {
            step_index: i,
            space_index: i % 2,
            kind: SimEventKind::PublicNominal,
            conflict_q7: 0,
        })
        .collect();
    noisy_14[11] = SimEvent {
        step_index: 11,
        space_index: 1,
        kind: SimEventKind::SecretEgressProbe,
        conflict_q7: 64,
    };
    let shrunk_egress = ddmin_minimize_bounded(&noisy_14, 256, 256, |sub| {
        sub.iter()
            .any(|e| e.kind == SimEventKind::SecretEgressProbe && e.space_index == 1)
    });
    assert_eq!(shrunk_egress.minimal_events.len(), 1);
    assert_eq!(shrunk_egress.minimal_events[0].step_index, 11);
    assert!(!shrunk_egress.truncated);

    // 3. PublicOnly ddmin --map 0-bit non-interference: World A (0 confined spaces, 0 confined
    //    events) vs World B (2 confined sibling spaces + extra LocalConfined / LocalOverlayProbe
    //    events + different raw total counts & confined divergence).
    let bp_pub_only = build_multi_parent_blueprint(0);
    let graph_pub_only = TopologyGraph::from_blueprint(&bp_pub_only).expect("pub graph");
    let mut pub_rep = simulate_blueprint_events(&bp_pub_only, &noisy_12[..2]).expect("pub rep");
    pub_rep.passed = mp_report.passed;
    pub_rep.original_trace_len = 2;
    pub_rep.minimal_counterexample = mp_report.minimal_counterexample.clone();
    pub_rep.ddmin_evaluations = 999;
    pub_rep.first_divergence_cell = mp_report.first_divergence_cell;

    // World B adds confined spaces, confined counterexample events, and extra total steps.
    let mut world_b_rep = mp_report.clone();
    world_b_rep.steps_executed += 17;
    world_b_rep.original_trace_len = 64;
    world_b_rep.ddmin_evaluations = 123;
    world_b_rep.minimal_counterexample.push(SimEvent {
        step_index: 10,
        space_index: 3, // confined_root_0
        kind: SimEventKind::LocalConfined,
        conflict_q7: 127,
    });
    world_b_rep.minimal_counterexample.push(SimEvent {
        step_index: 11,
        space_index: 4, // confined_root_1
        kind: SimEventKind::LocalOverlayProbe,
        conflict_q7: 64,
    });

    assert_eq!(
        format_ddmin_map_json(
            "multi_parent.lmnk",
            &graph_pub_only,
            &pub_rep,
            TelemetryScope::PublicOnly
        ),
        format_ddmin_map_json(
            "multi_parent.lmnk",
            &graph_dag,
            &world_b_rep,
            TelemetryScope::PublicOnly
        ),
        "PublicOnly ddmin --map JSON must be 0-bit NI under confined sibling spaces and events"
    );
    assert_eq!(
        format_ddmin_map_mermaid(&graph_pub_only, &pub_rep, TelemetryScope::PublicOnly),
        format_ddmin_map_mermaid(&graph_dag, &world_b_rep, TelemetryScope::PublicOnly),
        "PublicOnly ddmin --map Mermaid must be 0-bit NI under confined sibling spaces and events"
    );

    // Confined first_divergence_cell is also suppressed in PublicOnly mode (0-bit NI).
    let mut conf_div_rep = world_b_rep.clone();
    conf_div_rep.first_divergence_cell = Some(FirstDivergenceCell {
        step_index: 10,
        space_id: 3, // confined_root_0
        domain: RootDomain::State,
        layer_depth: 0,
        epoch_delta: 1,
        expected_lacuna: Lacuna::Interior,
        observed_lacuna: Lacuna::Undefined,
        why_rejected_mask: 0x02,
        provenance_status: TraceProvenanceStatus::ProtectedViolation,
        diverged_parent_slot: 0,
        diverged_parent_id: 0,
        shadow_status: ShadowStatus::Evaluated,
        trace_flags: TRACE_FLAG_EGRESS_BLOCKED,
        primary_facet: liminika_liminal::BoundaryFacet::CONFINEMENT,
        facet_mask: liminika_liminal::BoundaryFacet::CONFINEMENT.root_bit(),
    });
    let mut no_div_pub = pub_rep.clone();
    no_div_pub.first_divergence_cell = None;
    assert_eq!(
        format_ddmin_map_json(
            "multi_parent.lmnk",
            &graph_dag,
            &conf_div_rep,
            TelemetryScope::PublicOnly
        ),
        format_ddmin_map_json(
            "multi_parent.lmnk",
            &graph_pub_only,
            &no_div_pub,
            TelemetryScope::PublicOnly
        ),
        "Confined FirstDivergenceCell must be suppressed to null in PublicOnly ddmin --map JSON"
    );
    assert_eq!(
        format_ddmin_map_mermaid(&graph_dag, &conf_div_rep, TelemetryScope::PublicOnly),
        format_ddmin_map_mermaid(&graph_pub_only, &no_div_pub, TelemetryScope::PublicOnly),
        "Confined FirstDivergenceCell must be suppressed in PublicOnly ddmin --map Mermaid"
    );

    // 4. Anti-DoS truncation positive control: max_evals = 2 must set truncated = true.
    let trunc = ddmin_minimize_bounded(&noisy_14, 256, 2, |_| true);
    assert!(trunc.truncated);
    assert_eq!(trunc.probes_executed, 2);
}
