// name: substrate/interpretation/runtime/tests/chained_segment_replay.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Integration proofs for 256-slot hash-chained Level-1 (`0x0400..=0x0404`) segment replay,
//! two-level `ddmin` shrinking beyond `MAX_DDMIN_STEPS = 256`, `CriticalChannel` saturation
//! fail-closed enforcement, `INV-09` zero-touch non-interference, `INV-11` drain atomicity, and
//! explicit `lru_capacity` parity on `> 8`-space graphs.

use liminika_core::{CoreCryptoError, DigestPort, HashScheme, compute_crc32_ieee};
use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_TEMPORAL, PhysicalBoundSpec,
    PortSpec, ResidualPolicy, SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS, step_kernel,
};
use liminika_liminal::{
    Clearance, Commit, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LogicalEpoch,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PORT_OBS_FLAG_VETOED, PolicyTag, PortObservation,
    Q7_MAX, RESTRICT_LOCAL_ONLY, ScopeFrame, ScopeMasks, ShadowStatus, TemporalKind,
};
use liminika_runtime::{
    BaseArtifactPolicy, DEFAULT_LRU_CAPACITY, DecayUnitSec, GraphBlueprint,
    INGRESS_RING_DEFAULT_CAPACITY, LocalBlobStore, MemoryBlobStore, NoopStateStore, PageLocator,
    PublicRetainedStore, RETAINED_REF_RING_CAPACITY, RetainedRecordInput, RetainedRecordKind,
    RetainedStoreConfig, RetainedStoreError, Runtime, ShadowBranchRequest, ShadowStepRequest,
    SpaceBlueprint, SpaceId, StaticTelemetrySource, StepRequest, TRACE_CRITICAL_CAPACITY,
    TRACE_ROUTINE_CAPACITY, TraceCodecError, VerifyError, WallClockSec,
    ddmin_minimize_level1_segments, encode_level1_shadow_trace_container, public_retained_blob_key,
    replay_level1_segments, replay_level1_segments_with_retained_store,
    replay_level1_skeleton_with_lru,
};

#[derive(Clone, Copy)]
struct DeterministicDigestPort;

impl DigestPort for DeterministicDigestPort {
    fn digest_chunks(
        &self,
        scheme: HashScheme,
        chunks: &[&[u8]],
        out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        let need = scheme.digest_len();
        if out.len() < need {
            return Err(CoreCryptoError::BufferTooSmall);
        }
        let mut buf = Vec::new();
        buf.extend_from_slice(&scheme.code_u16().to_le_bytes());
        for c in chunks {
            buf.extend_from_slice(&(c.len() as u64).to_le_bytes());
            buf.extend_from_slice(c);
        }
        for i in 0..8usize {
            buf.push(i as u8);
            let crc = compute_crc32_ieee(&buf);
            out[i * 4..(i + 1) * 4].copy_from_slice(&crc.to_le_bytes());
        }
        Ok(need)
    }
}

#[derive(Clone, Copy)]
struct FailingDigestPort;

impl DigestPort for FailingDigestPort {
    fn digest_chunks(
        &self,
        _scheme: HashScheme,
        _chunks: &[&[u8]],
        _out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        Err(CoreCryptoError::BufferTooSmall)
    }
}

fn build_multi_space_blueprint(public_count: usize, include_confined: bool) -> GraphBlueprint {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 2;
    topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR | PORT_ROLE_TEMPORAL);
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b0011, 0b0001, 64, LANE_FLAG_BYPASS_OK);

    let mut spaces = Vec::with_capacity(public_count + usize::from(include_confined));
    for i in 0..public_count {
        spaces.push(SpaceBlueprint {
            name: format!("pub_{i:02}"),
            parents: Vec::new(),
            required_parent_mask: 0,
            role_flags: PORT_ROLE_ANCHOR,
            temporal_kind: TemporalKind::Temporal,
            is_local_only: false,
            locality_sig_hint: 0x1000_0000 + (i as u32),
            space_tag: (i as u16) + 1,
            topology: topo,
            bound_specs: [PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40); 2],
            residual: ResidualPolicy::new(KernelMode::Residual, 1, 8, 0),
            page_locator: PageLocator {
                blueprint_rel: format!("pub_{i:02}.lmnk"),
                state_rel: None,
            },
            executor_slot: None,
            absence_mode: None,
            root_domain: None,
        });
    }

    if include_confined {
        let mut ctopo = SpaceTopology::empty();
        ctopo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
        ctopo.port_count = 1;
        ctopo.ports[0] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY,
            PORT_ROLE_ANCHOR,
        );
        ctopo.recompute_masks();
        ctopo.lane_count = 1;
        ctopo.lanes[0] = LaneSpec::new(0b0001, 0b0001, 64, LANE_FLAG_BYPASS_OK);
        spaces.push(SpaceBlueprint {
            name: "conf_leaf".to_string(),
            parents: Vec::new(),
            required_parent_mask: 0,
            role_flags: PORT_ROLE_ANCHOR,
            temporal_kind: TemporalKind::Temporal,
            is_local_only: true,
            locality_sig_hint: 0x9000_0001,
            space_tag: 0x9001,
            topology: ctopo,
            bound_specs: [PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40); 2],
            residual: ResidualPolicy::new(KernelMode::Residual, 1, 8, 0),
            page_locator: PageLocator {
                blueprint_rel: "conf_leaf.lmnk".to_string(),
                state_rel: Some("state/conf_leaf.lmnkl".to_string()),
            },
            executor_slot: None,
            absence_mode: None,
            root_domain: None,
        });
    }

    GraphBlueprint {
        spaces,
        cross_links: Vec::new(),
    }
}

fn make_exterior_input(sig: u32, conflict_q7: u8, vetoed: bool) -> KernelInput {
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b0001,
        read: 0b0001,
        write: 0,
    });
    input.observations[0].locality_sig = sig;
    input.observations[0].lacuna_code = if vetoed {
        LACUNA_CODE_INTERIOR
    } else {
        LACUNA_CODE_EXTERIOR
    };
    input.observations[0].conflict_q7 = conflict_q7;
    input.observations[0].confidence_q7 = 100;
    if vetoed {
        input.observations[0].obs_flags = PORT_OBS_FLAG_VETOED;
    }
    input
}

#[test]
fn chained_1024_turn_replay_tamper_reject_two_level_ddmin_ni_and_atomicity() {
    assert_eq!(TRACE_ROUTINE_CAPACITY, INGRESS_RING_DEFAULT_CAPACITY);
    assert_eq!(TRACE_ROUTINE_CAPACITY, 256);

    let bp = build_multi_space_blueprint(2, true);
    let origin = WallClockSec::new(1_770_000_000);
    let tel = StaticTelemetrySource::new([1_024, 1_024]);
    let digest = DeterministicDigestPort;
    let confined_sid = SpaceId(2);

    // Run paired worlds across 1,024 public turns (4 x 256-slot chained segments):
    // World A = pure public; World B = identical public turns interleaved with Confined turns.
    // Inject one intentional required-guard veto at global step 600 (inside segment 2).
    let mut rt_a = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        DEFAULT_LRU_CAPACITY,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_a");
    let mut rt_b = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        DEFAULT_LRU_CAPACITY,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_b");

    let mut segs_a = Vec::with_capacity(4);
    let mut segs_b = Vec::with_capacity(4);
    let mut global_step = 0u64;

    for seg_idx in 0..4usize {
        for local_i in 0..256usize {
            let is_fault_step = global_step == 600;
            let focus = SpaceId((global_step & 1) as u32);
            let sig = 0x1000_0000 + focus.0;
            let inp = make_exterior_input(sig, 24 + ((local_i % 32) as u8), is_fault_step);
            let req_mask = if is_fault_step { 0b0001 } else { 0 };
            let now = origin.saturating_add_sec(10 + global_step);

            for rt in [&mut rt_a, &mut rt_b] {
                let mut hb = StepBudget::new(4);
                let _ = rt
                    .step_shadow_public(
                        ShadowStepRequest {
                            branches: [
                                Some(ShadowBranchRequest {
                                    focus_id: focus,
                                    base_input: &inp,
                                    query_sig: sig,
                                    cost: 10 + (local_i as u32),
                                    branch_tag: (global_step as u32) + 1,
                                    masked: false,
                                }),
                                Some(ShadowBranchRequest {
                                    focus_id: focus,
                                    base_input: &inp,
                                    query_sig: sig,
                                    cost: 500 + (local_i as u32),
                                    branch_tag: (global_step as u32) + 2000,
                                    masked: false,
                                }),
                                None,
                                None,
                            ],
                            required_mask: req_mask,
                            telemetry: &tel,
                            hop_budget: &mut hb,
                            now_unix_sec: now,
                        },
                        None,
                    )
                    .expect("public shadow step");
            }

            // Interleave confined activity strictly in World B every 16th turn.
            if local_i % 16 == 0 {
                let mut conf_in = make_exterior_input(0x9000_0001, 40, false);
                conf_in.observations[0].policy_tag = POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
                let mut chb = StepBudget::new(4);
                let _ = rt_b.step_space(
                    StepRequest {
                        focus_id: confined_sid,
                        base_input: &conf_in,
                        query_sig: 0x9000_0001,
                        telemetry: &tel,
                        hop_budget: &mut chb,
                        now_unix_sec: now,
                    },
                    None,
                );
            }

            global_step += 1;
        }

        // INV-11 Atomicity check on segment 1: failing DigestPort must leave public buffers intact.
        if seg_idx == 1 {
            let pre_len = rt_a.public_ingress_ring().len();
            let pre_recs = rt_a.public_trace_store().routine_len();
            assert!(
                rt_a.drain_public_trace_segment(&FailingDigestPort, None)
                    .is_err()
            );
            assert_eq!(rt_a.public_ingress_ring().len(), pre_len);
            assert_eq!(rt_a.public_trace_store().routine_len(), pre_recs);
        }

        let drained_a = rt_a
            .drain_public_trace_segment(&digest, None)
            .expect("drain A");
        let drained_b = rt_b
            .drain_public_trace_segment(&digest, None)
            .expect("drain B");

        // INV-09 Zero-Touch NI: World A and World B drained segments and BLAKE3 chain digests are
        // strictly bit-identical across all 1,024 turns.
        assert_eq!(drained_a.chain.segment_index, seg_idx as u32);
        assert_eq!(drained_a.chain.start_step_index, (seg_idx * 256) as u64);
        assert_eq!(drained_a.steps_drained, 256);
        assert_eq!(drained_a.records_drained, 256);
        assert_eq!(drained_a.container_bytes, drained_b.container_bytes);
        assert_eq!(drained_a.segment_blake3, drained_b.segment_blake3);

        segs_a.push(drained_a);
        segs_b.push(drained_b);
    }

    // 1. Continuous 1,024-turn 4-segment replay passes with exact determinism and zero loss.
    let seg_refs: Vec<&[u8]> = segs_a
        .iter()
        .map(|s| s.container_bytes.as_slice())
        .collect();
    let rep = replay_level1_segments(&bp, &seg_refs, DEFAULT_LRU_CAPACITY, &digest)
        .expect("1024-turn replay");
    assert!(rep.deterministic_match);
    assert_eq!(rep.segments_replayed, 4);
    assert_eq!(rep.total_steps_replayed, 1_024);
    assert_eq!(rep.lru_capacity, DEFAULT_LRU_CAPACITY);
    assert!(!rep.ingress_history_wrapped);
    assert!(!rep.critical_overflow_detected);
    assert!(!rep.routine_coalescing_detected);
    assert_eq!(rep.first_divergence, None);
    assert_eq!(rep.first_diverging_segment, None);
    assert_eq!(rep.final_segment_blake3, segs_a[3].segment_blake3);

    // 2. Fail-closed chain integrity checks: reorder, missing middle segment, missing genesis,
    //    1-bit tamper, and lru_capacity == 0.
    let reordered = [seg_refs[0], seg_refs[2], seg_refs[1], seg_refs[3]];
    assert_eq!(
        replay_level1_segments(&bp, &reordered, DEFAULT_LRU_CAPACITY, &digest),
        Err(VerifyError::SegmentChainBroken)
    );
    let missing_mid = [seg_refs[0], seg_refs[2], seg_refs[3]];
    assert_eq!(
        replay_level1_segments(&bp, &missing_mid, DEFAULT_LRU_CAPACITY, &digest),
        Err(VerifyError::SegmentChainBroken)
    );
    let missing_genesis = [seg_refs[1], seg_refs[2]];
    assert_eq!(
        replay_level1_segments(&bp, &missing_genesis, DEFAULT_LRU_CAPACITY, &digest),
        Err(VerifyError::SegmentChainBroken)
    );
    assert_eq!(
        replay_level1_segments(&bp, &seg_refs, 0, &digest),
        Err(VerifyError::SegmentChainBroken)
    );
    let mut tampered_seg = segs_a[2].container_bytes.clone();
    tampered_seg[128] ^= 0x01;
    let tampered_chain = [
        seg_refs[0],
        seg_refs[1],
        tampered_seg.as_slice(),
        seg_refs[3],
    ];
    assert!(matches!(
        replay_level1_segments(&bp, &tampered_chain, DEFAULT_LRU_CAPACITY, &digest),
        Err(VerifyError::TraceCodec(_))
    ));

    // 3. Two-level ddmin positive control shrinks the Step 600 fault (beyond MAX_DDMIN_STEPS=256)
    //    across 1,024 turns to segment [2] and 1-minimal single step 600.
    let dd = ddmin_minimize_level1_segments(
        &bp,
        &seg_refs,
        DEFAULT_LRU_CAPACITY,
        256,
        &digest,
        |records, _derivs| {
            records
                .iter()
                .any(|r| r.shadow_status == ShadowStatus::Undefined.code())
        },
    )
    .expect("two-level ddmin");
    assert_eq!(dd.original_segment_count, 4);
    assert_eq!(dd.original_total_steps, 1_024);
    assert_eq!(dd.minimal_segment_indices, vec![2]);
    assert_eq!(dd.minimal_steps.len(), 1);
    assert_eq!(dd.minimal_steps[0].ingress.step_index, 600);
    assert!(!dd.truncated);
    assert!(dd.stage1_probes > 0 && dd.stage2_probes > 0);
}

#[test]
fn lru_capacity_parity_on_more_than_eight_spaces_and_critical_overflow_fail_closed() {
    let bp = build_multi_space_blueprint(12, false);
    let origin = WallClockSec::new(1_770_000_000);
    let tel = StaticTelemetrySource::new([1_024, 1_024]);
    let digest = DeterministicDigestPort;

    // 1. Live Runtime uses DEFAULT_LRU_CAPACITY = 8 across 12 public spaces under NoopStateStore
    //    with DecayUnitSec(1): Round 0 steps spaces 0..12 (evicting 0..4 from the 8-slot LRU).
    //    Round 1 advances the clock past MAX_ABSENCE_TICKS so spaces that remained resident in
    //    an oversized replay (lru_capacity = 32) trigger Temporal ClockDrift (`facet_mask`), while
    //    evicted spaces under live lru_capacity = 8 reload fresh without ClockDrift.
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        DEFAULT_LRU_CAPACITY,
        DecayUnitSec::new(1),
        origin,
    )
    .expect("rt 12-space");
    for round in 0..2u64 {
        for idx in 0..12u32 {
            let sig = 0x1000_0000 + idx;
            let inp = make_exterior_input(sig, 40, false);
            let mut hb = StepBudget::new(4);
            let now = if round == 0 {
                origin.saturating_add_sec(10 + u64::from(idx))
            } else {
                origin.saturating_add_sec(100_000 + u64::from(idx))
            };
            let _ = rt
                .step_shadow_public(
                    ShadowStepRequest {
                        branches: [
                            Some(ShadowBranchRequest {
                                focus_id: SpaceId(idx),
                                base_input: &inp,
                                query_sig: sig,
                                cost: 10 + idx,
                                branch_tag: (round as u32) * 100 + idx + 1,
                                masked: false,
                            }),
                            Some(ShadowBranchRequest {
                                focus_id: SpaceId(idx),
                                base_input: &inp,
                                query_sig: sig,
                                cost: 20 + idx,
                                branch_tag: (round as u32) * 100 + idx + 50,
                                masked: false,
                            }),
                            None,
                            None,
                        ],
                        required_mask: 0,
                        telemetry: &tel,
                        hop_budget: &mut hb,
                        now_unix_sec: now,
                    },
                    None,
                )
                .expect("shadow 12-space step");
        }
    }
    let drained = rt
        .drain_public_trace_segment(&digest, None)
        .expect("drain 12-space");
    assert_eq!(drained.records_drained, 24);
    let seg_slice = [drained.container_bytes.as_slice()];

    let matched = replay_level1_segments(&bp, &seg_slice, DEFAULT_LRU_CAPACITY, &digest)
        .expect("replay lru=8");
    assert!(matched.deterministic_match);
    assert_eq!(matched.lru_capacity, DEFAULT_LRU_CAPACITY);

    let mismatched = replay_level1_segments(&bp, &seg_slice, 32, &digest).expect("replay lru=32");
    assert!(
        !mismatched.deterministic_match,
        "mismatched lru_capacity (32 vs live 8) on 12 spaces must expose eviction divergence"
    );
    assert!(mismatched.first_divergence.is_some());

    // 2. CriticalChannel saturation (> 32 critical records) fails closed on both single-segment
    //    and chained-segment replay instead of returning false deterministic_match = true.
    let mut rt_crit = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        DEFAULT_LRU_CAPACITY,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt crit");
    for i in 0..(TRACE_CRITICAL_CAPACITY + 5) {
        let inp = make_exterior_input(0x1000_0000, 16, true);
        let mut hb = StepBudget::new(4);
        let _ = rt_crit
            .step_shadow_public(
                ShadowStepRequest {
                    branches: [
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(0),
                            base_input: &inp,
                            query_sig: 0x1000_0000,
                            cost: 10,
                            branch_tag: (i as u32) + 1,
                            masked: false,
                        }),
                        None,
                        None,
                        None,
                    ],
                    required_mask: 0b0001,
                    telemetry: &tel,
                    hop_budget: &mut hb,
                    now_unix_sec: origin.saturating_add_sec(10 + i as u64),
                },
                None,
            )
            .expect("vetoed critical step");
    }
    assert!(rt_crit.public_trace_store().critical_overflow_count() > 0);

    let single_bundle = rt_crit.to_level1_shadow_trace_bundle();
    let single_bytes =
        encode_level1_shadow_trace_container(&single_bundle, &digest).expect("encode single");
    let single_rep =
        replay_level1_skeleton_with_lru(&bp, &single_bytes, DEFAULT_LRU_CAPACITY, &digest)
            .expect("single replay");
    assert!(single_rep.critical_overflow_detected);
    assert!(!single_rep.deterministic_match);

    let drained_crit = rt_crit
        .drain_public_trace_segment(&digest, None)
        .expect("drain crit");
    let crit_rep = replay_level1_segments(
        &bp,
        &[drained_crit.container_bytes.as_slice()],
        DEFAULT_LRU_CAPACITY,
        &digest,
    )
    .expect("chained crit replay");
    assert!(crit_rep.critical_overflow_detected);
    assert!(!crit_rep.deterministic_match);
}

#[test]
fn chained_10240_turn_replay_with_0x0405_retained_refs_and_step_5000_two_level_ddmin() {
    let bp = build_multi_space_blueprint(2, true);
    let origin = WallClockSec::new(1_770_000_000);
    let tel = StaticTelemetrySource::new([1_024, 1_024]);
    let digest = DeterministicDigestPort;
    let confined_sid = SpaceId(2);
    let ret_domain = 0x8000_0000_0000_0405u64;

    let store = MemoryBlobStore::new();
    let ret_cfg = RetainedStoreConfig {
        leaf_record_capacity: 64,
        max_expand_nodes_per_turn: 4,
        max_expand_bytes_per_turn: 64 * 1024,
        max_stored_nodes: 2_048,
    };
    let mut ret_store = PublicRetainedStore::new(
        ret_domain,
        0x1122_3344,
        "MIT OR Apache-2.0",
        "rt-10k",
        ret_cfg,
    )
    .expect("retained store");

    let mut rt_a = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        DEFAULT_LRU_CAPACITY,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_a");
    let mut rt_b = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        DEFAULT_LRU_CAPACITY,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_b");

    // 40 segments x 256 turns = 10,240 continuous turns; inject one required-guard veto at global
    // Step 5,000 (segment 19, local offset 136).
    let mut segs_a = Vec::with_capacity(40);
    let mut global_step = 0u64;
    let mut first_leaf_digest = None;

    for seg_idx in 0..40usize {
        for local_i in 0..256usize {
            let is_fault_step = global_step == 5_000;
            let focus = SpaceId((global_step & 1) as u32);
            let sig = 0x1000_0000 + focus.0;
            let inp = make_exterior_input(sig, 20 + ((local_i % 32) as u8), is_fault_step);
            let req_mask = if is_fault_step { 0b0001 } else { 0 };
            let now = origin.saturating_add_sec(10 + global_step);

            for rt in [&mut rt_a, &mut rt_b] {
                let mut hb = StepBudget::new(4);
                let _ = rt
                    .step_shadow_public(
                        ShadowStepRequest {
                            branches: [
                                Some(ShadowBranchRequest {
                                    focus_id: focus,
                                    base_input: &inp,
                                    query_sig: sig,
                                    cost: 10 + (local_i as u32),
                                    branch_tag: (global_step as u32) + 1,
                                    masked: false,
                                }),
                                Some(ShadowBranchRequest {
                                    focus_id: focus,
                                    base_input: &inp,
                                    query_sig: sig,
                                    cost: 400 + (local_i as u32),
                                    branch_tag: (global_step as u32) + 20_000,
                                    masked: false,
                                }),
                                None,
                                None,
                            ],
                            required_mask: req_mask,
                            telemetry: &tel,
                            hop_budget: &mut hb,
                            now_unix_sec: now,
                        },
                        None,
                    )
                    .expect("public shadow step");
            }

            // Append a compact public retained record every 4 turns and record every newly
            // persisted `.lmnkb` node digest into both runtimes' `0x0405` rings.
            if global_step % 4 == 0 {
                let payload = global_step.to_le_bytes();
                let persisted = ret_store
                    .append_record(
                        RetainedRecordInput {
                            span_id: global_step + 1,
                            epoch: global_step + 1,
                            scope_key: 0,
                            generation: 1,
                            kind: RetainedRecordKind::Fact,
                            payload: &payload,
                        },
                        &store,
                        &digest,
                        None,
                    )
                    .expect("append retained");
                for nref in persisted {
                    if first_leaf_digest.is_none() && nref.depth == 0 {
                        first_leaf_digest = Some(nref.node_blake3);
                    }
                    assert!(rt_a.record_public_retained_ref(nref.domain_tag, nref.node_blake3));
                    assert!(rt_b.record_public_retained_ref(nref.domain_tag, nref.node_blake3));
                }
            }

            // Interleave confined activity strictly in World B every 32nd turn (`INV-09`).
            if local_i % 32 == 0 {
                let mut conf_in = make_exterior_input(0x9000_0001, 40, false);
                conf_in.observations[0].policy_tag = POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
                let mut chb = StepBudget::new(4);
                let _ = rt_b.step_space(
                    StepRequest {
                        focus_id: confined_sid,
                        base_input: &conf_in,
                        query_sig: 0x9000_0001,
                        telemetry: &tel,
                        hop_budget: &mut chb,
                        now_unix_sec: now,
                    },
                    None,
                );
            }

            global_step += 1;
        }

        // INV-11 atomicity: failing DigestPort preserves both ingress and `0x0405` rings intact.
        if seg_idx == 2 {
            let pre_ret_len = rt_a.public_retained_ref_ring().len();
            assert!(pre_ret_len > 0);
            assert!(
                rt_a.drain_public_trace_segment(&FailingDigestPort, None)
                    .is_err()
            );
            assert_eq!(rt_a.public_retained_ref_ring().len(), pre_ret_len);
        }

        let drained_a = rt_a
            .drain_public_trace_segment(&digest, None)
            .expect("drain A");
        let drained_b = rt_b
            .drain_public_trace_segment(&digest, None)
            .expect("drain B");
        assert_eq!(drained_a.container_bytes, drained_b.container_bytes);
        assert_eq!(drained_a.segment_blake3, drained_b.segment_blake3);
        assert_eq!(
            drained_a.retained_refs_drained,
            drained_b.retained_refs_drained
        );
        assert_eq!(rt_a.public_retained_ref_ring().len(), 0);
        segs_a.push(drained_a);
    }

    let seg_refs: Vec<&[u8]> = segs_a
        .iter()
        .map(|s| s.container_bytes.as_slice())
        .collect();
    let rep = replay_level1_segments_with_retained_store(
        &bp,
        &seg_refs,
        DEFAULT_LRU_CAPACITY,
        &store,
        &BaseArtifactPolicy::RequireContentHash,
        &digest,
        None,
    )
    .expect("10,240-turn replay with 0x0405 verification");
    assert!(rep.deterministic_match);
    assert_eq!(rep.segments_replayed, 40);
    assert_eq!(rep.total_steps_replayed, 10_240);
    assert!(!rep.retained_ref_overflow_detected);
    assert!(rep.retained_refs_verified >= 40);

    // Tampering a referenced `.lmnkb` retained blob fails closed with VerifyError::RetainedNode.
    let target_digest = first_leaf_digest.expect("at least one leaf digest");
    let target_key = public_retained_blob_key(&target_digest);
    let orig_blob = store
        .get_blob(&target_key, 65_536)
        .expect("get")
        .expect("present");
    let mut bad_blob = orig_blob.clone();
    bad_blob[64] ^= 0x01;
    store
        .put_blob(&target_key, &bad_blob)
        .expect("put tampered");
    let tamper_err = replay_level1_segments_with_retained_store(
        &bp,
        &seg_refs,
        DEFAULT_LRU_CAPACITY,
        &store,
        &BaseArtifactPolicy::RequireContentHash,
        &digest,
        None,
    )
    .unwrap_err();
    assert!(matches!(
        tamper_err,
        VerifyError::RetainedNode(RetainedStoreError::BaseArtifact(_))
    ));
    assert!(!tamper_err.to_string().is_empty());
    store.delete_blob(&target_key).expect("delete");
    assert_eq!(
        replay_level1_segments_with_retained_store(
            &bp,
            &seg_refs,
            DEFAULT_LRU_CAPACITY,
            &store,
            &BaseArtifactPolicy::RequireContentHash,
            &digest,
            None,
        ),
        Err(VerifyError::TraceCodec(TraceCodecError::MissingBlob))
    );
    store.put_blob(&target_key, &orig_blob).expect("restore");

    // Two-level ddmin shrinks Step 5,000 veto across 40 segments (10,240 turns) to segment [19]
    // and 1-minimal single step 5,000.
    let dd = ddmin_minimize_level1_segments(
        &bp,
        &seg_refs,
        DEFAULT_LRU_CAPACITY,
        256,
        &digest,
        |records, _derivs| {
            records
                .iter()
                .any(|r| r.shadow_status == ShadowStatus::Undefined.code())
        },
    )
    .expect("two-level ddmin 10,240T");
    assert_eq!(dd.original_segment_count, 40);
    assert_eq!(dd.original_total_steps, 10_240);
    assert_eq!(dd.minimal_segment_indices, vec![19]);
    assert_eq!(dd.minimal_steps.len(), 1);
    assert_eq!(dd.minimal_steps[0].ingress.step_index, 5_000);
    assert!(!dd.truncated);

    // 0x0405 ring saturation (> RETAINED_REF_RING_CAPACITY) fails closed in replay.
    let mut rt_sat = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        DEFAULT_LRU_CAPACITY,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_sat");
    let inp = make_exterior_input(0x1000_0000, 20, false);
    let mut hb = StepBudget::new(4);
    let _ = rt_sat
        .step_shadow_public(
            ShadowStepRequest {
                branches: [
                    Some(ShadowBranchRequest {
                        focus_id: SpaceId(0),
                        base_input: &inp,
                        query_sig: 0x1000_0000,
                        cost: 10,
                        branch_tag: 1,
                        masked: false,
                    }),
                    None,
                    None,
                    None,
                ],
                required_mask: 0,
                telemetry: &tel,
                hop_budget: &mut hb,
                now_unix_sec: origin.saturating_add_sec(1),
            },
            None,
        )
        .expect("step sat");
    for i in 0..=RETAINED_REF_RING_CAPACITY {
        let mut d = [0u8; 32];
        d[0..8].copy_from_slice(&((i + 1) as u64).to_le_bytes());
        let ok = rt_sat.record_public_retained_ref(ret_domain, d);
        if i < RETAINED_REF_RING_CAPACITY {
            assert!(ok);
        } else {
            assert!(!ok);
        }
    }
    let drained_sat = rt_sat
        .drain_public_trace_segment(&digest, None)
        .expect("drain sat");
    let sat_rep = replay_level1_segments(
        &bp,
        &[drained_sat.container_bytes.as_slice()],
        DEFAULT_LRU_CAPACITY,
        &digest,
    )
    .expect("replay sat");
    assert!(sat_rep.retained_ref_overflow_detected);
    assert!(!sat_rep.deterministic_match);
}

fn mint_commit_clearance_for_replay(
    target_epoch: LogicalEpoch,
) -> Clearance<Commit, liminika_kernel::JunctionMatchInfo> {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 2;
    topo.lane_count = 1;
    topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
    topo.lanes[0] = LaneSpec::new(0b11, 0b10, 64, LANE_FLAG_BYPASS_OK);
    topo.recompute_masks();
    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
        contact_lens: ContactLens::open(0x5566_7788, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 8,
    };
    let mut st = KernelState::new(0, 0);
    st.epoch_id = LogicalEpoch::new(target_epoch.raw().saturating_sub(1));
    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b11,
        read: 0b11,
        write: 0,
    });
    for obs in inp.observations.iter_mut().take(2) {
        *obs = PortObservation {
            locality_sig: 0x5566_7788,
            lacuna_code: LACUNA_CODE_EXTERIOR,
            conflict_q7: 64,
            confidence_q7: Q7_MAX,
            ..PortObservation::unobserved()
        };
    }
    step_kernel(&topo, &policy, &mut st, &inp)
        .take_commit_clearance()
        .expect("authentic Lv.1 Commit clearance")
}

#[test]
fn commit_topology_mutation_clears_public_retained_ref_ring_for_post_mutation_replay() {
    let bp_a = build_multi_space_blueprint(2, true);
    let bp_b = build_multi_space_blueprint(3, false);
    let origin = WallClockSec::new(1_770_050_000);
    let tel = StaticTelemetrySource::new([2_000, 2_000]);
    let digest = DeterministicDigestPort;
    let domain = 0x8000_0055u64;

    let mut rt = Runtime::new(
        &bp_a,
        Box::new(NoopStateStore::new()),
        DEFAULT_LRU_CAPACITY,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt");

    // 1. Run 3 public steps on topology A and record a 0x0405 retained ref at step_index == 2.
    for s in 0..3u64 {
        let inp = make_exterior_input(0x1000_0000 + s as u32, 20, false);
        let mut hb = StepBudget::new(4);
        let _ = rt
            .step_shadow_public(
                ShadowStepRequest {
                    branches: [
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(0),
                            base_input: &inp,
                            query_sig: 0x1000_0000 + s as u32,
                            cost: 10,
                            branch_tag: 1,
                            masked: false,
                        }),
                        None,
                        None,
                        None,
                    ],
                    required_mask: 0,
                    telemetry: &tel,
                    hop_budget: &mut hb,
                    now_unix_sec: origin.saturating_add_sec(s + 1),
                },
                None,
            )
            .expect("pre-mutation step");
    }
    assert!(rt.record_public_retained_ref(domain, [0xAAu8; 32]));
    assert_eq!(rt.public_retained_ref_ring().len(), 1);

    // 2. Replace topology via commit_topology_mutation: segment chain AND 0x0405 ring MUST reset.
    rt.commit_topology_mutation(
        mint_commit_clearance_for_replay(LogicalEpoch::new(1)),
        &bp_b,
        DecayUnitSec::DISABLED,
        None,
    )
    .expect("commit_topology_mutation");
    assert!(rt.public_retained_ref_ring().is_empty());
    assert_eq!(rt.public_retained_ref_ring().overflow_count(), 0);

    // 3. Execute fresh post-mutation public step (step_index resets to 0) + record_public_retained_ref
    //    + drain + Level-1 replay MUST all succeed without monotonicity failure or chain breakage.
    let inp_post = make_exterior_input(0x2000_0001, 20, false);
    let mut hb_post = StepBudget::new(4);
    let _ = rt
        .step_shadow_public(
            ShadowStepRequest {
                branches: [
                    Some(ShadowBranchRequest {
                        focus_id: SpaceId(0),
                        base_input: &inp_post,
                        query_sig: 0x2000_0001,
                        cost: 10,
                        branch_tag: 1,
                        masked: false,
                    }),
                    None,
                    None,
                    None,
                ],
                required_mask: 0,
                telemetry: &tel,
                hop_budget: &mut hb_post,
                now_unix_sec: origin.saturating_add_sec(10),
            },
            None,
        )
        .expect("post-mutation step");
    assert!(
        rt.record_public_retained_ref(domain, [0xBBu8; 32]),
        "post-mutation record_public_retained_ref must accept step_index 0 cleanly"
    );
    assert_eq!(rt.public_retained_ref_ring().len(), 1);

    let drained = rt
        .drain_public_trace_segment(&digest, None)
        .expect("drain post-mutation segment");
    assert_eq!(drained.chain.segment_index, 0);
    assert_eq!(drained.chain.prev_segment_blake3, [0u8; 32]);
    assert_eq!(drained.retained_refs_drained, 1);

    let report = replay_level1_segments(
        &bp_b,
        &[drained.container_bytes.as_slice()],
        DEFAULT_LRU_CAPACITY,
        &digest,
    )
    .expect("post-mutation replay must succeed cleanly");
    assert!(report.deterministic_match);
    assert!(!report.retained_ref_overflow_detected);
    assert_eq!(report.total_steps_replayed, 1);
    assert_eq!(report.retained_refs_verified, 1);
}
