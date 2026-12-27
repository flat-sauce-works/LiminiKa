// name: substrate/interpretation/runtime/tests/trace_verify_replay.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Integration verification for `Trace` and `Verify` root domains (`CELL-25` & `CELL-26`):
//! - Zone-separated fixed-capacity `0`-alloc `PublicTraceStore` / `ConfinedTraceStore`
//!   (`0`-bit paired-world non-interference, `Skip`/`Nominal` `0`-emit, `CriticalChannel` pinning +
//!   saturation, `RoutineChannel` coalescing, `BroadcastProfile` scrub).
//! - Two-level `Ingress-Snapshot` Replay (Level-1 `LMNK` `CONTAINER_PROFILE_TRACE = 3` offline
//!   determinism + Level-1-only `ProvenancePin4` parent divergence pinpointing; Level-2 `LMR2`
//!   AEAD sealed replay + same-`SlotKek` `LMSL` <-> `LMR2` cross-format rejection).
//! - Non-vacuous positive-control `ddmin --map` shrinking (`12..=16 -> <= 2` steps) on both
//!   multi-parent `required_parent_mask` / `ProvenancePin4` violations and `SecretEgressProbe`
//!   violations, plus `PublicOnly` `ddmin --map` `0`-bit non-interference.

use liminika_kernel::{
    KernelInput, KernelMode, LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, LaneSpec,
    PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE, PhysicalBoundSpec, PortSpec, ResidualPolicy,
    SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{
    BoundaryFacet, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LACUNA_CODE_UNDEFINED, Lacuna,
    MAX_PORTS, POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET,
    POLICY_TAG_UNTRUSTED_IN, PORT_OBS_FLAG_FAULT, PolicyTag, PublicShadowFrame, Q15_UNIT,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, SHADOW_BRANCH_FLAG_VETOED, ScopeFrame, ScopeMasks,
    ShadowBranch, ShadowStatus, TagClause, TemporalKind,
};
use liminika_runtime::{
    AeadCipherPort, AeadScheme, CoreCryptoError, CounterNonceSource, DDMIN_MAP_JSON_SCHEMA_VERSION,
    DecayUnitSec, DigestPort, FirstDivergenceCell, GraphBlueprint, GraphError, HashScheme,
    IngressEventKind, IngressSkeletonEntry, LMR2_SEAL_SCHEME_XCHACHA20_POLY1305, Level1ReplayStep,
    Level2ReplayPayload, MAX_LEVEL1_INGRESS_ENTRIES, MemoryBlobStore, NoopStateStore, PageLocator,
    PagerError, ParentBinding, RootDomain, Runtime, RuntimeError, SEAL_SCHEME_XCHACHA20_POLY1305,
    SECTION_TRACE_HEADER, ShadowBranchRequest, ShadowStepRequest, ShadowTraceRecord, SimEvent,
    SimEventKind, SimulationProbe, SlotId, SlotKek, SlotKeyRing, SlotSealError, SpaceBlueprint,
    SpaceId, StaticTelemetrySource, StepRequest, TRACE_CRITICAL_CAPACITY, TRACE_FLAG_CUTOFF,
    TRACE_FLAG_EGRESS_BLOCKED, TRACE_FLAG_FAULT_ISOLATED, TRACE_FLAG_REQUIRED_PARENT_UNAVAILABLE,
    TRACE_HEADER_BYTES, TRACE_HEADER_SCHEMA_V1, TRACE_ROUTINE_CAPACITY, TelemetryScope,
    TopologyGraph, TraceChannel, TraceCodecError, TraceProvenanceStatus, TxLifecycleState,
    VerifyError, WallClockSec, canonicalize_public_observation, ddmin_minimize_bounded,
    ddmin_minimize_level1_trace, decode_level1_shadow_trace_container,
    decode_level1_trace_container, encode_level1_shadow_trace_container,
    encode_level1_trace_container, find_first_divergence_cell, first_divergence_from_trace,
    format_ddmin_map_json, format_ddmin_map_mermaid, replay_level1_skeleton,
    replay_level2_sealed_snapshot, scrub_bytes, seal_container_sections_with_port, seal_slot_bytes,
    simulate_blueprint_events, store_level2_replay_blob, unseal_level2_replay_snapshot,
    unseal_slot_bytes,
};

fn test_scope(focal: u16, read: u16, write: u16) -> ScopeFrame {
    ScopeFrame::from_masks(ScopeMasks { focal, read, write })
}

struct DeterministicTestCipher;

fn fnv_mix(seed: u64, data: &[u8]) -> u64 {
    let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

impl DeterministicTestCipher {
    fn digest_32(&self, chunks: &[&[u8]]) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (lane, dst) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let mut h = 0x517c_c1b7_2722_0a95u64.wrapping_add((lane as u64).wrapping_mul(0x9e37));
            for c in chunks {
                h = fnv_mix(h, c);
                h = fnv_mix(h, &(c.len() as u64).to_le_bytes());
            }
            dst.copy_from_slice(&h.to_le_bytes());
        }
        out
    }
}

impl DigestPort for DeterministicTestCipher {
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
        out[..32].copy_from_slice(&self.digest_32(chunks));
        Ok(need)
    }
}

impl AeadCipherPort for DeterministicTestCipher {
    fn seal_in_place(
        &self,
        _scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buffer: &mut [u8],
        tag_out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        let ks = self.digest_32(&[b"KS", key, nonce]);
        for (i, b) in buffer.iter_mut().enumerate() {
            *b ^= ks[i % 32] ^ (i.wrapping_mul(31) as u8);
        }
        let mac = self.digest_32(&[b"MAC", key, nonce, aad, buffer]);
        tag_out[..16].copy_from_slice(&mac[..16]);
        Ok(16)
    }

    fn open_in_place(
        &self,
        _scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buffer: &mut [u8],
        tag: &[u8],
    ) -> Result<(), CoreCryptoError> {
        let mac = self.digest_32(&[b"MAC", key, nonce, aad, buffer]);
        if mac[..16] != *tag {
            scrub_bytes(buffer);
            return Err(CoreCryptoError::AuthenticationFailed);
        }
        let ks = self.digest_32(&[b"KS", key, nonce]);
        for (i, b) in buffer.iter_mut().enumerate() {
            *b ^= ks[i % 32] ^ (i.wrapping_mul(31) as u8);
        }
        Ok(())
    }
}

fn make_topology(ports: u8, local_only: bool) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = ports;
    for (i, slot) in topo.ports.iter_mut().enumerate().take(usize::from(ports)) {
        let tag = if local_only {
            PolicyTag::new(POLICY_TAG_LOCAL_ONLY)
        } else {
            PolicyTag::NONE
        };
        let restrict = if local_only {
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS
        } else {
            0
        };
        let role = if i == 0 {
            PORT_ROLE_ANCHOR
        } else {
            PORT_ROLE_SUBSPACE
        };
        *slot = PortSpec::new(tag, restrict, role);
    }
    topo.recompute_masks();
    topo.lane_count = 1;
    let mask = (1u16 << ports) - 1;
    topo.lanes[0] = LaneSpec::new(mask, 0b01, 64, LANE_FLAG_BYPASS_OK);
    topo
}

fn build_multi_parent_blueprint(extra_confined_roots: usize) -> GraphBlueprint {
    let bounds = [
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
    ];
    let res = ResidualPolicy::new(KernelMode::Strict, 2, 8, 0);
    let mk = |name: &str,
              parents: Vec<ParentBinding>,
              req_mask: u8,
              local_only: bool,
              sig: u32,
              ports: u8,
              domain: RootDomain| SpaceBlueprint {
        name: name.to_string(),
        parents,
        required_parent_mask: req_mask,
        role_flags: PORT_ROLE_ANCHOR,
        temporal_kind: TemporalKind::Temporal,
        is_local_only: local_only,
        locality_sig_hint: sig,
        space_tag: 1,
        topology: make_topology(ports, local_only),
        bound_specs: bounds,
        residual: res,
        page_locator: PageLocator {
            blueprint_rel: format!("{name}.lmnk"),
            state_rel: None,
        },
        executor_slot: None,
        absence_mode: None,
        root_domain: Some(domain),
    };

    // S0: guard_a (public root), S1: helper_b (public root),
    // S2: join_child (parents = S0 | S1, required_parents = S0 [mask = 0b01]).
    let mut spaces = vec![
        mk(
            "guard_a",
            Vec::new(),
            0,
            false,
            0x10_10_10_10,
            4,
            RootDomain::State,
        ),
        mk(
            "helper_b",
            Vec::new(),
            0,
            false,
            0x20_20_20_20,
            4,
            RootDomain::Contact,
        ),
        mk(
            "join_child",
            vec![
                ParentBinding { parent: 0, port: 1 },
                ParentBinding { parent: 1, port: 1 },
            ],
            0b01,
            false,
            0x30_30_30_30,
            2,
            RootDomain::State,
        ),
    ];
    for c in 0..extra_confined_roots {
        spaces.push(mk(
            &format!("confined_root_{c}"),
            Vec::new(),
            0,
            true,
            0xA0_00_00_01u32.wrapping_add(c as u32),
            2,
            RootDomain::State,
        ));
    }
    GraphBlueprint {
        spaces,
        cross_links: Vec::new(),
    }
}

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
fn verify_two_level_replay_first_divergence_parent_coord_and_lmr2_isolation() {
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

    // 3. Level-2 LMR2 AEAD Replay over LocalBlobStore + same-KEK LMSL <-> LMR2 mutual rejection.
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
        "replay/session0.lmr2",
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
        "replay/session0.lmr2",
        &kek,
        &cipher,
    )
    .expect("replay L2");
    assert!(rep2.deterministic_match);
    assert_eq!(snap.confined_record_count(), 1);
    assert_eq!(snap.confined_record_at(0), Some(conf_rec));
    let expected_hash = cipher.digest_32(&[secret_payload]);
    assert!(snap.verify_opaque_payload_digest(&cipher, &expected_hash));

    // Same-KEK LMSL <-> LMR2 cross-format transplant fails closed.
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
            LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
            &kek,
            &cipher
        )
        .err(),
        Some(TraceCodecError::MalformedEnvelope)
    );
    let raw_lmr2 =
        liminika_runtime::LocalBlobStore::get_blob(&blobs, "replay/session0.lmr2", 1_048_576)
            .unwrap()
            .expect("lmr2 bytes");
    assert_eq!(
        unseal_slot_bytes(
            &raw_lmr2,
            SlotId::SlotA,
            [0x11u8; 32],
            SEAL_SCHEME_XCHACHA20_POLY1305,
            &ring,
            &cipher,
        )
        .err(),
        Some(SlotSealError::MalformedEnvelope)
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
        "replay/wrong_bind.lmr2",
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
        "replay/wrong_bind.lmr2",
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
        replay_level2_sealed_snapshot(&bp, &l1_bytes, &blobs, "replay/missing.lmr2", &kek, &cipher)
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

#[test]
fn runtime_auto_ingress_ring_single_point_wraparound_ni_and_inv11_rollback() {
    let bp = build_multi_parent_blueprint(1);
    let origin = WallClockSec::new(1_700_000_000);
    let tel = StaticTelemetrySource::new([1_024, 1_024]);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt");

    // 1. Single recording point: step_public_pathless and step_probe each record strictly 1 entry
    //    (zero double recording).
    let mut pub_nom = KernelInput::empty();
    pub_nom.scope = test_scope(0b01, 0, 0);
    pub_nom.observations[0].locality_sig = 0x10_10_10_10;
    pub_nom.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    pub_nom.observations[0].confidence_q7 = 100;

    let mut b1 = StepBudget::new(4);
    let _ = rt
        .step_public_pathless(StepRequest {
            focus_id: SpaceId(0),
            base_input: &pub_nom,
            query_sig: 0x10_10_10_10,
            telemetry: &tel,
            hop_budget: &mut b1,
            now_unix_sec: origin.saturating_add_sec(10),
        })
        .expect("step_public_pathless");
    assert_eq!(rt.public_ingress_ring().total_recorded(), 1);
    assert_eq!(rt.public_ingress_ring().len(), 1);

    let _ = rt
        .step_probe(
            &liminika_runtime::SimulationProbe {
                focus_id: SpaceId(1),
                query_sig: 0x20_20_20_20,
                conflict_q7: 32,
                inject_secret: false,
                request_egress: false,
                hop_budget: 4,
                now_unix_sec: origin.saturating_add_sec(20),
            },
            &tel,
        )
        .expect("step_probe");
    assert_eq!(rt.public_ingress_ring().total_recorded(), 2);

    // 2. INV-11 failed turns and Disabled shadow turns MUST record 0 entries in either ring.
    let mut bad_secret = pub_nom;
    bad_secret.observations[0].policy_tag |= POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
    bad_secret.observations[0].restrict_mask |= RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
    let mut b_bad = StepBudget::new(4);
    assert!(matches!(
        rt.step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &bad_secret,
                query_sig: 0x10_10_10_10,
                telemetry: &tel,
                hop_budget: &mut b_bad,
                now_unix_sec: origin.saturating_add_sec(25),
            },
            None,
        ),
        Err(RuntimeError::ConfidentialInputInPortableSpace(SpaceId(0)))
    ));
    let mut b_disabled = StepBudget::new(4);
    let disabled = rt
        .step_shadow_public(
            ShadowStepRequest {
                branches: [None, None, None, None],
                required_mask: 0,
                telemetry: &tel,
                hop_budget: &mut b_disabled,
                now_unix_sec: origin.saturating_add_sec(26),
            },
            None,
        )
        .expect("empty shadow skip");
    assert!(disabled.committed_outcome.is_none());
    assert_eq!(rt.public_ingress_ring().total_recorded(), 2);
    assert_eq!(
        rt.confined_ingress_snapshot()
            .expect("conf")
            .total_recorded(),
        0
    );

    // 3. Auto-recorded Level-1 bundle replays bit-for-bit deterministically with zero manual Vec.
    let cipher = DeterministicTestCipher;
    let l1_bytes = encode_level1_trace_container(&rt.to_level1_trace_bundle(), &cipher)
        .expect("encode auto L1 bundle");
    let rep = replay_level1_skeleton(&bp, &l1_bytes, &cipher).expect("replay auto L1 bundle");
    assert!(rep.deterministic_match);
    assert_eq!(rep.steps_replayed, 2);

    // 4. Wrap-around past INGRESS_RING_DEFAULT_CAPACITY (256) preserves strict oldest-to-newest
    //    chronological ordering and exact dropped_count.
    let cap = liminika_runtime::INGRESS_RING_DEFAULT_CAPACITY;
    for extra in 0..(cap + 4) {
        let mut b = StepBudget::new(4);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &pub_nom,
                    query_sig: 0x10_10_10_10,
                    telemetry: &tel,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(100 + extra as u64),
                },
                None,
            )
            .expect("wrap step");
    }
    let expected_total = (2 + cap + 4) as u64;
    assert_eq!(rt.public_ingress_ring().total_recorded(), expected_total);
    assert_eq!(rt.public_ingress_ring().len(), cap);
    assert_eq!(rt.public_ingress_ring().dropped_count(), 6);
    assert!(!rt.public_ingress_ring().is_complete_from_genesis());
    let snap = rt
        .public_whole_view()
        .public_ingress_ring()
        .snapshot_entries();
    assert_eq!(snap.len(), cap);
    for (idx, entry) in snap.iter().enumerate() {
        assert_eq!(entry.step_index, 6 + idx as u64);
    }
}

#[test]
fn level1_public_shadow_replay_active_disabled_divergence_ddmin_and_ni() {
    let bp = build_multi_parent_blueprint(2);
    let origin = WallClockSec::new(1_770_000_000);
    let tel = StaticTelemetrySource::new([2_048, 1_536]);
    let cipher = DeterministicTestCipher;

    let mut clean0 = KernelInput::empty();
    clean0.scope = test_scope(0b01, 0, 0);
    clean0.observations[0].locality_sig = 0x10_10_10_10;
    clean0.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    clean0.observations[0].confidence_q7 = 100;

    let mut clean1 = clean0;
    clean1.observations[0].locality_sig = 0x20_20_20_20;

    let mut fault0 = clean0;
    fault0.external_fault = true;

    let mut sec_in = clean0;
    sec_in.observations[0].policy_tag |= POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
    sec_in.observations[0].restrict_mask |= RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;

    let run_mixed_public_sequence = |rt: &mut Runtime, interleave_confined: bool| {
        // Step 0: single-space public probe.
        let _ = rt
            .step_probe(
                &liminika_runtime::SimulationProbe {
                    focus_id: SpaceId(0),
                    query_sig: 0x10_10_10_10,
                    conflict_q7: 0,
                    inject_secret: false,
                    request_egress: false,
                    hop_budget: 6,
                    now_unix_sec: origin.saturating_add_sec(10),
                },
                &tel,
            )
            .expect("step 0 probe");

        if interleave_confined {
            let mut cb = StepBudget::new(4);
            let _ = rt
                .step_shadow_confined(
                    ShadowStepRequest {
                        branches: [
                            Some(ShadowBranchRequest {
                                focus_id: SpaceId(3),
                                base_input: &sec_in,
                                query_sig: 0x40_40_40_40,
                                cost: 5,
                                branch_tag: 900,
                                masked: false,
                            }),
                            None,
                            None,
                            None,
                        ],
                        required_mask: 0,
                        telemetry: &tel,
                        hop_budget: &mut cb,
                        now_unix_sec: origin.saturating_add_sec(12),
                    },
                    None,
                )
                .expect("confined active");
        }

        // Step 1: Active width-4 step_shadow_public (branch 0 wins on lower cost 10 < 25).
        let mut b1 = StepBudget::new(6);
        let out_act = rt
            .step_shadow_public(
                ShadowStepRequest {
                    branches: [
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(0),
                            base_input: &clean0,
                            query_sig: 0x10_10_10_10,
                            cost: 10,
                            branch_tag: 700,
                            masked: false,
                        }),
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(1),
                            base_input: &clean1,
                            query_sig: 0x20_20_20_20,
                            cost: 25,
                            branch_tag: 701,
                            masked: false,
                        }),
                        None,
                        None,
                    ],
                    required_mask: 0b0001,
                    telemetry: &tel,
                    hop_budget: &mut b1,
                    now_unix_sec: origin.saturating_add_sec(20),
                },
                None,
            )
            .expect("step 1 shadow active");
        assert_eq!(out_act.lifecycle, TxLifecycleState::Active);
        assert_eq!(out_act.verdict.selected_slot(), Some(0));

        // Phase-0 Err + Skip MUST record 0 ingress entries (INV-11).
        let mut b_err = StepBudget::new(4);
        assert!(
            rt.step_shadow_public(
                ShadowStepRequest {
                    branches: [
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(0),
                            base_input: &clean0,
                            query_sig: 0x10_10_10_10,
                            cost: 10,
                            branch_tag: 710,
                            masked: false,
                        }),
                        None,
                        None,
                        None,
                    ],
                    required_mask: 0b0100,
                    telemetry: &tel,
                    hop_budget: &mut b_err,
                    now_unix_sec: origin.saturating_add_sec(22),
                },
                None,
            )
            .is_err()
        );
        let _ = rt
            .step_shadow_public(
                ShadowStepRequest {
                    branches: [None, None, None, None],
                    required_mask: 0,
                    telemetry: &tel,
                    hop_budget: &mut b_err,
                    now_unix_sec: origin.saturating_add_sec(23),
                },
                None,
            )
            .expect("skip");

        // Step 2: Disabled all-masked Evaluated verdict.
        let mut b2 = StepBudget::new(6);
        let out_mask = rt
            .step_shadow_public(
                ShadowStepRequest {
                    branches: [
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(0),
                            base_input: &clean0,
                            query_sig: 0x10_10_10_10,
                            cost: 10,
                            branch_tag: 720,
                            masked: true,
                        }),
                        None,
                        None,
                        None,
                    ],
                    required_mask: 0,
                    telemetry: &tel,
                    hop_budget: &mut b2,
                    now_unix_sec: origin.saturating_add_sec(30),
                },
                None,
            )
            .expect("step 2 shadow all-masked");
        assert_eq!(out_mask.lifecycle, TxLifecycleState::Disabled);
        assert_eq!(out_mask.verdict.status(), ShadowStatus::Evaluated);

        if interleave_confined {
            let mut cb = StepBudget::new(4);
            let _ = rt
                .step_shadow_confined(
                    ShadowStepRequest {
                        branches: [
                            Some(ShadowBranchRequest {
                                focus_id: SpaceId(4),
                                base_input: &sec_in,
                                query_sig: 0x50_50_50_50,
                                cost: 8,
                                branch_tag: 901,
                                masked: true,
                            }),
                            None,
                            None,
                            None,
                        ],
                        required_mask: 0,
                        telemetry: &tel,
                        hop_budget: &mut cb,
                        now_unix_sec: origin.saturating_add_sec(35),
                    },
                    None,
                )
                .expect("confined disabled");
        }

        // Step 3: Disabled required_mask Undefined verdict (external_fault on required branch 0).
        let mut b3 = StepBudget::new(6);
        let out_undef = rt
            .step_shadow_public(
                ShadowStepRequest {
                    branches: [
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(0),
                            base_input: &fault0,
                            query_sig: 0x10_10_10_10,
                            cost: 5,
                            branch_tag: 730,
                            masked: false,
                        }),
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(1),
                            base_input: &clean1,
                            query_sig: 0x20_20_20_20,
                            cost: 15,
                            branch_tag: 731,
                            masked: false,
                        }),
                        None,
                        None,
                    ],
                    required_mask: 0b0001,
                    telemetry: &tel,
                    hop_budget: &mut b3,
                    now_unix_sec: origin.saturating_add_sec(40),
                },
                None,
            )
            .expect("step 3 shadow required undefined");
        assert_eq!(out_undef.lifecycle, TxLifecycleState::Disabled);
        assert_eq!(out_undef.verdict.status(), ShadowStatus::Undefined);
    };

    // 1 & 4. Paired-world 0-bit NI + bit-exact Level-1 replay across Active & Disabled shadow.
    let mut rt_a = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_a");
    let mut rt_b = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_b");
    run_mixed_public_sequence(&mut rt_a, false);
    run_mixed_public_sequence(&mut rt_b, true);

    let bundle_a = rt_a.to_level1_shadow_trace_bundle();
    let bundle_b = rt_b.to_level1_shadow_trace_bundle();
    assert_eq!(bundle_a.base.ingress.len(), 4);
    assert_eq!(bundle_a.shadow_ingress.len(), 3);
    assert_eq!(bundle_a.base.records.len(), 3);

    let l1_a = encode_level1_shadow_trace_container(&bundle_a, &cipher).expect("encode L1 A");
    let l1_b = encode_level1_shadow_trace_container(&bundle_b, &cipher).expect("encode L1 B");
    assert_eq!(l1_a, l1_b, "0x0400..=0x0403 bytes must be 0-bit NI");

    let rep_a = replay_level1_skeleton(&bp, &l1_a, &cipher).expect("replay L1 A");
    let rep_b = replay_level1_skeleton(&bp, &l1_b, &cipher).expect("replay L1 B");
    assert!(rep_a.deterministic_match);
    assert_eq!(rep_a.first_divergence, None);
    assert_eq!(rep_a.steps_replayed, 4);
    assert_eq!(rep_a.replayed_records, bundle_a.base.records);
    assert_eq!(rep_a, rep_b);

    // 2. Positive controls (Divergence): tamper 1 field in 0x0403 and 1 field in baseline record.
    let mut tampered_0403 = bundle_a.clone();
    tampered_0403.shadow_ingress[0].branches[0].cost = 999; // flips winner from slot 0 to slot 1
    let l1_tampered_sh =
        encode_level1_shadow_trace_container(&tampered_0403, &cipher).expect("encode tampered sh");
    let rep_t_sh = replay_level1_skeleton(&bp, &l1_tampered_sh, &cipher).expect("replay tampered");
    assert!(!rep_t_sh.deterministic_match);
    let div_sh = rep_t_sh
        .first_divergence
        .expect("divergence on 0x0403 tamper");
    assert_eq!(div_sh.step_index, 1);
    assert_eq!(div_sh.space_id, 1);

    let mut tampered_rec = bundle_a.clone();
    tampered_rec.base.records[2].why_rejected_mask = 0b0011;
    let l1_tampered_rec =
        encode_level1_shadow_trace_container(&tampered_rec, &cipher).expect("encode tampered rec");
    let rep_t_rec = replay_level1_skeleton(&bp, &l1_tampered_rec, &cipher).expect("replay t rec");
    assert!(!rep_t_rec.deterministic_match);
    let div_rec = rep_t_rec
        .first_divergence
        .expect("divergence on record tamper");
    assert_eq!(div_rec.step_index, 3);
    assert_eq!(div_rec.why_rejected_mask, 0b0001);
    assert_eq!(
        div_rec.primary_facet,
        liminika_liminal::BoundaryFacet::INTEGRITY
    );

    // 3. Positive control (ddmin real shrinking on 10-step mixed single-space + PublicShadow L1).
    let mut rt_dd = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_dd");
    for idx in 0..10u64 {
        let ts = origin.saturating_add_sec(100 + idx * 5);
        if idx == 7 {
            let mut b = StepBudget::new(6);
            let _ = rt_dd
                .step_shadow_public(
                    ShadowStepRequest {
                        branches: [
                            Some(ShadowBranchRequest {
                                focus_id: SpaceId(0),
                                base_input: &fault0,
                                query_sig: 0x10_10_10_10,
                                cost: 5,
                                branch_tag: 807,
                                masked: false,
                            }),
                            Some(ShadowBranchRequest {
                                focus_id: SpaceId(1),
                                base_input: &clean1,
                                query_sig: 0x20_20_20_20,
                                cost: 15,
                                branch_tag: 808,
                                masked: false,
                            }),
                            None,
                            None,
                        ],
                        required_mask: 0b0001,
                        telemetry: &tel,
                        hop_budget: &mut b,
                        now_unix_sec: ts,
                    },
                    None,
                )
                .expect("trigger step 7");
        } else if idx % 2 == 0 {
            let _ = rt_dd
                .step_probe(
                    &liminika_runtime::SimulationProbe {
                        focus_id: SpaceId((idx % 2) as u32),
                        query_sig: 0x10_10_10_10,
                        conflict_q7: 0,
                        inject_secret: false,
                        request_egress: false,
                        hop_budget: 6,
                        now_unix_sec: ts,
                    },
                    &tel,
                )
                .expect("noisy probe");
        } else {
            let mut b = StepBudget::new(6);
            let _ = rt_dd
                .step_shadow_public(
                    ShadowStepRequest {
                        branches: [
                            Some(ShadowBranchRequest {
                                focus_id: SpaceId(0),
                                base_input: &clean0,
                                query_sig: 0x10_10_10_10,
                                cost: 10,
                                branch_tag: 800 + idx as u32,
                                masked: false,
                            }),
                            Some(ShadowBranchRequest {
                                focus_id: SpaceId(1),
                                base_input: &clean1,
                                query_sig: 0x20_20_20_20,
                                cost: 20,
                                branch_tag: 810 + idx as u32,
                                masked: false,
                            }),
                            None,
                            None,
                        ],
                        required_mask: 0,
                        telemetry: &tel,
                        hop_budget: &mut b,
                        now_unix_sec: ts,
                    },
                    None,
                )
                .expect("noisy active shadow");
        }
    }
    let dd_l1 =
        encode_level1_shadow_trace_container(&rt_dd.to_level1_shadow_trace_bundle(), &cipher)
            .expect("encode 10-step dd L1");
    let (decoded_dd, _) =
        decode_level1_shadow_trace_container(&dd_l1, &cipher).expect("decode 10-step dd L1");
    assert_eq!(decoded_dd.base.ingress.len(), 10);
    assert_eq!(decoded_dd.shadow_ingress.len(), 5);

    let shrunk = ddmin_minimize_level1_trace(&bp, &decoded_dd, 256, |recs, _| {
        recs.iter()
            .any(|r| r.shadow_status == ShadowStatus::Undefined.code())
    })
    .expect("ddmin shrink");
    assert_eq!(shrunk.original_len, 10);
    assert_eq!(shrunk.minimal_events.len(), 1);
    assert!(!shrunk.truncated);
    assert!(shrunk.probes_executed > 0);
    assert_eq!(shrunk.minimal_events[0].ingress.step_index, 7);
    assert_eq!(
        shrunk.minimal_events[0].ingress.event_kind,
        IngressEventKind::PublicShadow
    );
    assert!(shrunk.minimal_events[0].shadow.is_some());

    // Re-encode the minimized subset into a valid 0x0400..=0x0403 container and verify replay.
    let min_bundle = Level1ReplayStep::to_shadow_bundle(
        decoded_dd.base.public_base_crc32,
        DecayUnitSec::new(decoded_dd.decay_unit_sec),
        Vec::new(),
        &shrunk.minimal_events,
    );
    assert_eq!(min_bundle.decay_unit_sec, decoded_dd.decay_unit_sec);
    let min_l1 = encode_level1_shadow_trace_container(&min_bundle, &cipher).expect("encode min L1");
    let min_rep = replay_level1_skeleton(&bp, &min_l1, &cipher).expect("replay min L1");
    assert_eq!(min_rep.steps_replayed, 1);
    assert_eq!(min_rep.replayed_records.len(), 1);
    let min_div = first_divergence_from_trace(&min_rep.replayed_records).expect("min undefined");
    assert_eq!(min_div.observed_lacuna, Lacuna::Undefined);
    assert_eq!(min_div.why_rejected_mask, 0b0001);
}

#[test]
fn asymmetric_shadow_mirror_differential_and_broken_mirror_controls() {
    // 4-space blueprint with asymmetric 4-port topologies:
    // - S0 (public root): port 0 anchor, port 1 UNTRUSTED_IN, port 2 EGRESS_SINK, port 3 subspace;
    //   TagClause forbids simultaneous UNTRUSTED_IN + EGRESS_SINK in read/observed taint.
    // - S1 (public root): clean 4-port sibling with distinct locality signature.
    // - S2 (public child of S0, required_parent_mask = 0b0001): hop_budget = 0 cutoff &
    //   RequiredParentUnavailable staging-failure error trace symmetry.
    // - S3 (local_only confined): step_probe SecretEgressProbe with non-zero write_mask.
    let mut clean_topo = SpaceTopology::empty();
    clean_topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    clean_topo.port_count = 4;
    clean_topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
    clean_topo.ports[2] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
    clean_topo.recompute_masks();
    clean_topo.lane_count = 2;
    clean_topo.lanes[0] = LaneSpec::new(0b1111, 0b0001, 64, LANE_FLAG_BYPASS_OK);
    clean_topo.lanes[1] = LaneSpec::new(0b0111, 0b0001, 80, LANE_FLAG_EGRESS_PATH);

    let mut pub_egress_topo = clean_topo;
    pub_egress_topo.ports[1] = PortSpec::new(PolicyTag::new(POLICY_TAG_UNTRUSTED_IN), 0, 0);
    pub_egress_topo.ports[3] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE);
    pub_egress_topo.tag_clauses[0] =
        TagClause::forbid_all(POLICY_TAG_UNTRUSTED_IN | POLICY_TAG_EGRESS_SINK);
    pub_egress_topo.lanes[0] = LaneSpec::new(0b0011, 0b0001, 64, LANE_FLAG_BYPASS_OK);
    pub_egress_topo.lanes[1] = LaneSpec::new(0b0101, 0b0001, 80, LANE_FLAG_EGRESS_PATH);
    pub_egress_topo.recompute_masks();

    let mut conf_topo = clean_topo;
    conf_topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
        RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        PORT_ROLE_ANCHOR,
    );
    conf_topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    conf_topo.recompute_masks();

    let bounds = [PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40); 2];
    let residual = ResidualPolicy::new(KernelMode::Strict, 2, 8, 0);
    let mk_space = |name: &str, parents, req_mask, local_only, sig, tag, topo| SpaceBlueprint {
        name: name.to_string(),
        parents,
        required_parent_mask: req_mask,
        role_flags: PORT_ROLE_ANCHOR,
        temporal_kind: TemporalKind::Temporal,
        is_local_only: local_only,
        locality_sig_hint: sig,
        space_tag: tag,
        topology: topo,
        bound_specs: bounds,
        residual,
        page_locator: PageLocator {
            blueprint_rel: format!("{name}.lmnk"),
            state_rel: None,
        },
        executor_slot: None,
        absence_mode: None,
        root_domain: None,
    };
    let s2_parent = vec![ParentBinding { parent: 0, port: 3 }];
    let bp = GraphBlueprint {
        spaces: vec![
            mk_space("s0", vec![], 0, false, 0x1111_2222, 1, pub_egress_topo),
            mk_space("s1", vec![], 0, false, 0x3333_4444, 2, clean_topo),
            mk_space("s2", s2_parent, 0b0001, false, 0x1111_2222, 3, clean_topo),
            mk_space("s3", vec![], 0, true, 0x5555_6666, 4, conf_topo),
        ],
        cross_links: Vec::new(),
    };
    let br = |id, inp, sig, cost, tag| ShadowBranchRequest {
        focus_id: SpaceId(id),
        base_input: inp,
        query_sig: sig,
        cost,
        branch_tag: tag,
        masked: false,
    };
    let origin = WallClockSec::new(1_770_000_000);
    let tel = StaticTelemetrySource::new([1_024, 1_024]);
    let cipher = DeterministicTestCipher;
    let run_sh = |rt: &mut Runtime, b0, b1, req_mask, budget, dt| {
        let mut hb = StepBudget::new(budget);
        rt.step_shadow_public(
            ShadowStepRequest {
                branches: [Some(b0), b1, None, None],
                required_mask: req_mask,
                telemetry: &tel,
                hop_budget: &mut hb,
                now_unix_sec: origin.saturating_add_sec(dt),
            },
            None,
        )
    };
    let new_rt = || {
        Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            16,
            DecayUnitSec::DISABLED,
            origin,
        )
        .expect("rt")
    };
    let mk_probe = |id, sig, c, sec, dt| SimulationProbe {
        focus_id: SpaceId(id),
        query_sig: sig,
        conflict_q7: c,
        inject_secret: sec,
        request_egress: true,
        hop_budget: 6,
        now_unix_sec: origin.saturating_add_sec(dt),
    };
    let mut rt_live = new_rt();

    // Case 0: PublicEgress & SecretEgressProbe verify non-zero write_mask.
    let probe_pub = rt_live
        .step_probe(&mk_probe(1, 0x3333_4444, 0, false, 5), &tel)
        .expect("public egress probe");
    assert!(
        probe_pub.egress_authorized
            && !probe_pub.policy_vetoed
            && !probe_pub.faulted
            && rt_live.public_ingress_ring().snapshot_entries()[0].event_kind
                == IngressEventKind::PublicEgress
    );
    let mut ref_restricts = [0u8; MAX_PORTS];
    let mut ref_tags = [PolicyTag::NONE; MAX_PORTS];
    ref_restricts[0] = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
    (ref_tags[0], ref_tags[1], ref_tags[2]) = (
        PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        PolicyTag::new(POLICY_TAG_EGRESS_SINK),
    );
    assert!(test_scope(0b0001, 0b0011, 0b0100).blocks_write_egress(&ref_restricts, &ref_tags));
    let probe_sec = new_rt()
        .step_probe(&mk_probe(3, 0x5555_6666, 20, true, 6), &tel)
        .expect("secret egress probe");
    assert!(probe_sec.policy_vetoed && !probe_sec.egress_authorized);

    // Step 1: Active width-4 shadow with strictly disjoint non-zero (focal, read, write) masks.
    let set_obs = |inp: &mut KernelInput, p: usize, sig: u32, lac: u8, conf: u8, cfl: u8| {
        inp.observations[p].locality_sig = sig;
        inp.observations[p].lacuna_code = lac;
        inp.observations[p].confidence_q7 = conf;
        inp.observations[p].conflict_q7 = cfl;
    };
    let mut asym_ext = KernelInput::empty();
    asym_ext.scope = test_scope(0b0001, 0b1000, 0b0100);
    set_obs(&mut asym_ext, 0, 0x1111_2222, LACUNA_CODE_INTERIOR, 100, 0);
    set_obs(&mut asym_ext, 3, 0x1111_2222, LACUNA_CODE_EXTERIOR, 100, 36);

    let mut asym_int = KernelInput::empty();
    asym_int.scope = test_scope(0b1000, 0b0001, 0b0010);
    set_obs(&mut asym_int, 0, 0x3333_4444, LACUNA_CODE_INTERIOR, 110, 0);
    set_obs(&mut asym_int, 3, 0x3333_4444, LACUNA_CODE_INTERIOR, 110, 0);

    let out1 = run_sh(
        &mut rt_live,
        br(0, &asym_ext, 0x9999_0000, 30, 0xAA01),
        Some(br(1, &asym_int, 0x3333_4444, 10, 0xBB02)),
        0,
        6,
        10,
    )
    .expect("step 1 asymmetric active");
    // Independent Lv.0 reference verdict prevents live/replay shared-bug self-confirmation.
    let sb = |lacuna, flags, cost, branch_tag| ShadowBranch {
        lacuna,
        flags,
        cost,
        branch_tag,
    };
    let ref_v1 = PublicShadowFrame::try_new(
        [
            sb(Lacuna::Exterior, 0, 30, 0xAA01),
            sb(Lacuna::Interior, 0, 10, 0xBB02),
            ShadowBranch::inactive(),
            ShadowBranch::inactive(),
        ],
        0b0011,
        0,
    )
    .expect("ref 1")
    .select_best();
    assert_eq!(out1.lifecycle, TxLifecycleState::Active);
    assert_eq!(
        (
            out1.verdict.selected_slot(),
            out1.verdict.selected_branch_tag(),
            out1.verdict.outcome_lacuna()
        ),
        (
            ref_v1.selected_slot(),
            ref_v1.selected_branch_tag(),
            ref_v1.outcome_lacuna()
        )
    );

    // Step 2: hop_budget == 0 cutoff boundary on S0 (resonant child S2 must NOT unfold).
    let out2 = run_sh(
        &mut rt_live,
        br(0, &asym_ext, 0x1111_2222, 12, 0xCC03),
        None,
        0b0001,
        0,
        15,
    )
    .expect("step 2 hop_budget=0 cutoff");
    let comm2 = out2.committed_outcome.as_ref().expect("commits root");
    assert_eq!(comm2.budget_remaining, 0);
    assert!(comm2.unfolded_children.is_empty());

    // Step 3: Asymmetric public egress-tag veto on required branch 0 -> Disabled + EGRESS_BLOCKED.
    let mut veto_in = KernelInput::empty();
    veto_in.scope = test_scope(0b0001, 0b0110, 0b1000);
    set_obs(&mut veto_in, 0, 0x1111_2222, LACUNA_CODE_INTERIOR, 100, 0);
    let out3 = run_sh(
        &mut rt_live,
        br(0, &veto_in, 0x9999_0000, 5, 0xDD04),
        Some(br(1, &asym_int, 0x3333_4444, 15, 0xDD05)),
        0b0001,
        4,
        20,
    )
    .expect("step 3 vetoed required branch");
    let ref_veto = PublicShadowFrame::try_new(
        [
            sb(Lacuna::Exterior, SHADOW_BRANCH_FLAG_VETOED, 5, 0xDD04),
            sb(Lacuna::Interior, 0, 15, 0xDD05),
            ShadowBranch::inactive(),
            ShadowBranch::inactive(),
        ],
        0b0011,
        0b0001,
    )
    .expect("ref veto")
    .select_best();
    assert_eq!(out3.lifecycle, TxLifecycleState::Disabled);
    assert_eq!(out3.verdict.status(), ref_veto.status());
    assert_eq!(out3.verdict.selected_slot(), None);

    // Case 4: Wire-invalid non-confidential fault -> canonicalizes preserving is_fault()
    // and emits TRACE_FLAG_FAULT_ISOLATED.
    let mut wire_fault = asym_ext;
    wire_fault.observations[3].reserved = 7;
    wire_fault.observations[3].pressure_q15 = Q15_UNIT + 500;
    wire_fault.observations[3].conflict_q7 = 0x80;
    assert!(wire_fault.observations[3].is_fault());
    assert!(canonicalize_public_observation(wire_fault.observations[3]).is_fault());
    let out4 = run_sh(
        &mut rt_live,
        br(0, &wire_fault, 0x9999_0000, 5, 0xEE06),
        Some(br(1, &asym_int, 0x3333_4444, 15, 0xEE07)),
        0b0001,
        4,
        25,
    )
    .expect("step 4 wire-invalid fault");
    assert_eq!(out4.lifecycle, TxLifecycleState::Disabled);
    assert_eq!(out4.verdict.status(), ShadowStatus::Undefined);

    // Full Mirror Differential Verification: live bundle <=> offline Level-1 replay 0-bit drift.
    let bundle = rt_live.to_level1_shadow_trace_bundle();
    let recs = &bundle.base.records;
    assert!(
        bundle.base.ingress.len() == 5
            && bundle.shadow_ingress.len() == 4
            && bundle.shadow_ingress[1].hop_budget == 0
            && (recs[1].trace_flags & TRACE_FLAG_CUTOFF) != 0
            && recs[1].primary_facet == BoundaryFacet::RESOURCE.raw()
            && (recs[2].trace_flags & TRACE_FLAG_EGRESS_BLOCKED) != 0
            && (recs[3].trace_flags & TRACE_FLAG_FAULT_ISOLATED) != 0
    );
    let l1_bytes = encode_level1_shadow_trace_container(&bundle, &cipher).expect("encode mirror");
    let rep = replay_level1_skeleton(&bp, &l1_bytes, &cipher).expect("replay mirror");
    assert!(rep.deterministic_match && rep.first_divergence.is_none());
    assert_eq!(rep.replayed_records, *recs);

    // Broken-Mirror Positive Controls (3 independent tampers MUST fire FirstDivergenceCell):
    let assert_tamper = |mutated: &liminika_runtime::Level1ShadowTraceBundle, idx: usize| {
        let raw = encode_level1_shadow_trace_container(mutated, &cipher).expect("encode tamper");
        let r = replay_level1_skeleton(&bp, &raw, &cipher).expect("replay tamper");
        assert!(!r.deterministic_match);
        let div = r.first_divergence.expect("tamper must diverge");
        assert_eq!(div.step_index, bundle.base.records[idx].step_index);
        div
    };
    let mut tamper_scope = bundle.clone();
    let b_s3 = &mut tamper_scope.shadow_ingress[2].branches[0];
    (b_s3.focal_mask, b_s3.read_mask, b_s3.write_mask) =
        (b_s3.read_mask, b_s3.write_mask, b_s3.focal_mask);
    let _ = assert_tamper(&tamper_scope, 2);
    let mut tamper_fault = bundle.clone();
    tamper_fault.shadow_ingress[3].branches[0].observations[3].obs_flags &= !PORT_OBS_FLAG_FAULT;
    let _ = assert_tamper(&tamper_fault, 3);
    let mut tamper_flags = bundle.clone();
    tamper_flags.base.records[1].trace_flags &= !TRACE_FLAG_CUTOFF;
    assert_ne!(
        assert_tamper(&tamper_flags, 1).trace_flags & TRACE_FLAG_CUTOFF,
        0
    );

    // Staging-failure error trace symmetry: RequiredParentUnavailable in step_shadow_public.
    let mut rt_err = new_rt();
    let mut b_f = StepBudget::new(4);
    let _ = rt_err
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &wire_fault,
                query_sig: 0x1111_2222,
                telemetry: &tel,
                hop_budget: &mut b_f,
                now_unix_sec: origin.saturating_add_sec(30),
            },
            None,
        )
        .expect("fault latches S0");
    assert_eq!(
        run_sh(
            &mut rt_err,
            br(2, &asym_int, 0x1111_2222, 10, 0xFF08),
            None,
            0b0001,
            4,
            35
        )
        .expect_err("S2 shadow fails closed on fault-isolated required parent S0"),
        RuntimeError::RequiredParentUnavailable {
            space_id: SpaceId(2),
            parent_id: SpaceId(0)
        }
    );
    let req_rec = rt_err
        .public_trace_store()
        .snapshot_records()
        .into_iter()
        .find(|r| r.trace_flags == TRACE_FLAG_REQUIRED_PARENT_UNAVAILABLE)
        .expect("staging failure must emit TRACE_FLAG_REQUIRED_PARENT_UNAVAILABLE record");
    assert_eq!(
        (
            req_rec.space_id,
            req_rec.provenance_status,
            req_rec.diverged_parent_slot,
            req_rec.diverged_parent_id
        ),
        (2, TraceProvenanceStatus::ProtectedViolation.code(), 0, 0)
    );
}
