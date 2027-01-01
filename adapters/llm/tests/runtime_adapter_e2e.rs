// name: adapters/llm/tests/runtime_adapter_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-CPU deterministic integration tests proving `ExecutorSlotId <-> LlmSlot` lifecycle
//! synchronization across single-SSOT `Runtime` (`liminika-runtime`) and `LlmSlotCache`
//! (`liminika-llm`):
//! 1. Multi-space on-demand paging (`32` spaces, `lru_cap = 4`) keeps RAM-resident `LlmSlot`s
//!    strictly `<= lru_cap` with synchronous eviction on page-out and `0 B` device-memory delta.
//! 2. Evicted spaces reload from SSD `.lmnkc` with zero accuracy degradation (bit-exact
//!    `CalibrationProfile`, identical `AlignedRademacher` SimHash bits, identical turn features).
//! 3. Replacing a `.lmnkc` on disk with an artifact calibrated for a different model hash fails
//!    closed with `CalibrationError::FingerprintMismatch`.
//! 4. Single-SSOT `Runtime` integration: `.lmnkc`-free sidecar `LlmContourDirective`,
//!    on-demand `Timeless` consultation, clearance-gated `DeepRopeSteerer`, and live Mermaid maps.

mod common;
mod stub_crypto;
use common::{calibrate_space_profile, make_probes, rope_geom, setup_profile};
use stub_crypto::TestStubCrypto;

use std::sync::Arc;

use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE, PORT_ROLE_TEMPORAL,
    PORT_ROLE_TIMELESS, PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology, StepBudget,
    TOPOLOGY_FLAG_ALLOW_BYPASS, TOPOLOGY_FLAG_TIMELESS, step_kernel,
};
use liminika_liminal::{
    BoundaryPulse, CLEARANCE_CODE_OBSERVED, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, Lacuna,
    LogicalEpoch, MAX_PORTS, POLICY_TAG_PINNED_GUARD, POLICY_TAG_UNTRUSTED_IN, PULSE_FLAG_OBSERVED,
    PULSE_FLAG_TIMELESS, PolicyTag, PortObservation, Q7_MAX, RESTRICT_EPHEMERAL, RESTRICT_PINNED,
    ScopeFrame, ScopeMasks, TagClause, TemporalKind, TensionKind, pack_pulse_state,
};
use liminika_llm::{
    CalibrationConfig, CalibrationError, CalibrationFingerprint, CalibrationProfile,
    DEVICE_MEM_DELTA_BYTES, LANE_GUARD_CONTAIN, LANE_MEMORY_STEER, LANE_NOMINAL_PASS,
    LlmRuntimeError, LlmSlotCache, LlmTurnInput, PagedLlmRuntime, RopeGeometry, SidecarTurnInput,
    SlotMatchConfig, build_confined_llm_topology, build_public_llm_topology, calibrate_from_probes,
    sidecar_text_locality_sig,
};
use liminika_projection::{RademacherSimHash, SigMatchPolicy, SimHashEncoder, SimHashMode};
use liminika_runtime::{
    AbsenceClockMode, AxisTelemetrySource, CounterNonceSource, CrossBoundaryLinkBlueprint,
    DecayUnitSec, ExecutorSlotId, GraphBlueprint, IntegrityPolicy, MapFilter, MemorySlotStore,
    NoopStateStore, PageLocator, ParentBinding, PersistenceMode, RawSlotStore, Runtime,
    RuntimeError, SealedSlotPipeline, SlotKek, SlotKeyRing, SpaceBlueprint, SpaceId, StepRequest,
    TelemetryScope, WallClockSec, default_runtime_bounds, default_runtime_residual,
};

struct NominalTelemetry;
impl AxisTelemetrySource for NominalTelemetry {
    fn sample_q15(&self) -> [u16; 2] {
        [4_096, 4_096]
    }
    fn faults(&self) -> [bool; 2] {
        [false, false]
    }
}

fn build_hub_or_leaf_topology(port_count: usize, secondary_role: u8) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = port_count as u8;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    for port in topo.ports.iter_mut().take(port_count).skip(1) {
        *port = PortSpec::new(PolicyTag::NONE, 0, secondary_role);
    }
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(topo.valid_port_mask, 1, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn build_hub_topology() -> SpaceTopology {
    build_hub_or_leaf_topology(MAX_PORTS, PORT_ROLE_SUBSPACE)
}

fn build_leaf_topology() -> SpaceTopology {
    build_hub_or_leaf_topology(2, PORT_ROLE_TEMPORAL)
}

/// Deterministic 32-bit signature with distinct bytes per space index (no band collisions).
fn space_sig(space_idx: u32) -> u32 {
    let b0 = (space_idx.wrapping_mul(17) + 1) & 0xFF;
    let b1 = (space_idx.wrapping_mul(31) + 7) & 0xFF;
    let b2 = (space_idx.wrapping_mul(53) + 13) & 0xFF;
    let b3 = (space_idx.wrapping_mul(71) + 29) & 0xFF;
    (b3 << 24) | (b2 << 16) | (b1 << 8) | b0
}

fn calibrate_cone_profile(
    model_hash: u64,
    fp_tags: Option<&[&str]>,
    geom: RopeGeometry,
    with_guard_lane: bool,
) -> (CalibrationFingerprint, CalibrationProfile) {
    let dim = geom.q_rot_len();
    let probes = make_probes("neutral probe", 12);
    let refs: Vec<&str> = probes.iter().map(String::as_str).collect();
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], fp_tags.unwrap_or(&refs), geom);
    let per_layer: Vec<Vec<Vec<f32>>> = (0..geom.num_layers)
        .map(|l| {
            (0..12usize)
                .map(|i| {
                    let mut v = vec![0.0_f32; dim];
                    let mut st = (l as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ (i as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    for cell in &mut v {
                        st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        *cell = ((((st >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0) * 0.02;
                    }
                    v[0] += 8.0 + (i as f32) * 0.25;
                    v[1] += 2.0 + ((i % 3) as f32 - 1.0) * 0.8 + (l as f32) * 0.05;
                    v
                })
                .collect()
        })
        .collect();
    let cfg = CalibrationConfig {
        cka_target_layers: 2,
        prior_rank: 2,
        steer_max_rad: 0.25,
        sig_policy: SigMatchPolicy::SUBBAND_4X4,
        simhash_mode: SimHashMode::AlignedRademacher,
    };
    let mut art = calibrate_from_probes(&per_layer, &refs, fp, geom, cfg).expect("cone calibrate");
    for (i, cell) in art.lane_steering[LANE_MEMORY_STEER].iter_mut().enumerate() {
        *cell = if i % 2 == 0 { 20 } else { -20 };
    }
    if with_guard_lane {
        for (i, cell) in art.lane_steering[LANE_GUARD_CONTAIN].iter_mut().enumerate() {
            *cell = if i % 2 == 0 { -28 } else { 28 };
        }
    }
    (fp, art)
}

fn llm_space(
    name: &str,
    parent: Option<(usize, u8)>,
    topo: SpaceTopology,
    slot: Option<u32>,
    local: bool,
    abs: Option<AbsenceClockMode>,
) -> SpaceBlueprint {
    SpaceBlueprint {
        name: name.to_string(),
        parents: parent
            .map(|(p, port)| vec![ParentBinding { parent: p, port }])
            .unwrap_or_default(),
        required_parent_mask: 0,
        role_flags: if parent.is_none() {
            PORT_ROLE_ANCHOR
        } else {
            PORT_ROLE_SUBSPACE
        },
        temporal_kind: TemporalKind::Temporal,
        is_local_only: local,
        locality_sig_hint: 0x1122_3344,
        space_tag: 0,
        topology: topo,
        bound_specs: default_runtime_bounds(),
        residual: default_runtime_residual(),
        page_locator: PageLocator {
            blueprint_rel: format!("{name}.lmnk"),
            state_rel: None,
        },
        executor_slot: slot.map(ExecutorSlotId),
        absence_mode: abs,
        root_domain: None,
    }
}

fn bp_only(spaces: Vec<SpaceBlueprint>) -> GraphBlueprint {
    GraphBlueprint {
        spaces,
        cross_links: Vec::new(),
    }
}

fn eph_rt(bp: &GraphBlueprint, lru: usize, decay: DecayUnitSec, origin: WallClockSec) -> Runtime {
    Runtime::new(bp, Box::new(NoopStateStore::new()), lru, decay, origin).expect("runtime")
}

fn sealed_rt(
    bp: &GraphBlueprint,
    kek_byte: u8,
    nonce_start: u64,
    lru: usize,
    decay: DecayUnitSec,
    origin: WallClockSec,
) -> Runtime {
    let mut kek = [kek_byte; 32];
    let ring = SlotKeyRing::new(SlotKek::from_bytes_zeroizing(&mut kek).unwrap(), None).unwrap();
    let store = SealedSlotPipeline::new(
        MemorySlotStore::new(),
        TestStubCrypto,
        CounterNonceSource::new(nonce_start),
        Box::new(ring),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
    );
    Runtime::new(bp, Box::new(store), lru, decay, origin).expect("sealed runtime")
}

fn llm_turn(prompt: &str, q: Vec<f32>, secret: bool, egress: bool, fault: bool) -> LlmTurnInput {
    LlmTurnInput {
        prompt_text: prompt.to_string(),
        pooled_q: q,
        device_mem_load_q15: 4_096,
        latency_load_q15: 4_096,
        reads_secret: secret,
        requests_egress: egress,
        external_fault: fault,
    }
}

fn sidecar_in(
    prompt: &str,
    sig: Option<u32>,
    lacuna: Lacuna,
    coh_nov: (u8, u8),
    secret_egress: (bool, bool),
) -> SidecarTurnInput {
    SidecarTurnInput {
        prompt_text: prompt.to_string(),
        explicit_locality_sig: sig,
        anchor_sig: None,
        input_lacuna: lacuna,
        coherence_excess_q7: coh_nov.0,
        novelty_excess_q7: coh_nov.1,
        guard_excess_q7: 0,
        reads_secret: secret_egress.0,
        requests_egress: secret_egress.1,
        device_mem_load_q15: 2_048,
        latency_load_q15: 2_048,
        external_fault: false,
    }
}

fn build_32_space_blueprint() -> GraphBlueprint {
    let (hub_topo, leaf_topo) = (build_hub_topology(), build_leaf_topology());
    let mut spaces = Vec::with_capacity(32);
    let mk = |name: String, parent: Option<(usize, u8)>, topo, idx: u32, role, abs| {
        let mut s = llm_space(&name, parent, topo, Some(idx), false, Some(abs));
        s.role_flags = role;
        s.locality_sig_hint = space_sig(idx);
        s.page_locator.blueprint_rel = "multi32.lmnk".to_string();
        s
    };
    spaces.push(mk(
        "root_hub".to_string(),
        None,
        hub_topo,
        0,
        PORT_ROLE_ANCHOR,
        AbsenceClockMode::WallClockSec(DecayUnitSec::new(3600)),
    ));
    for b in 0..4usize {
        spaces.push(mk(
            format!("branch_{b}"),
            Some((0, (b + 1) as u8)),
            hub_topo,
            (1 + b) as u32,
            PORT_ROLE_SUBSPACE,
            AbsenceClockMode::WallClockSec(DecayUnitSec::new(1800)),
        ));
    }
    let mut next_idx = 5u32;
    for b in 0..4usize {
        let count = if b < 3 { 7 } else { 6 };
        for slot in 1..=count {
            spaces.push(mk(
                format!("leaf_{next_idx}"),
                Some((1 + b, slot as u8)),
                leaf_topo,
                next_idx,
                PORT_ROLE_TEMPORAL,
                AbsenceClockMode::ParentTurns(4),
            ));
            next_idx += 1;
        }
    }
    assert_eq!(spaces.len(), 32);
    bp_only(spaces)
}

fn obs_port(sig: u32, lac: u8, tag: u8, rest: u8, conf: u8) -> PortObservation {
    PortObservation {
        locality_sig: sig,
        lacuna_code: lac,
        policy_tag: tag,
        restrict_mask: rest,
        confidence_q7: conf,
        ..PortObservation::unobserved()
    }
}

fn nominal_kernel_input(query_sig: u32) -> KernelInput {
    let mut input = KernelInput::empty();
    input.observations[0] = obs_port(
        query_sig,
        LACUNA_CODE_INTERIOR,
        POLICY_TAG_PINNED_GUARD,
        RESTRICT_PINNED,
        120,
    );
    input.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 1,
        read: 1,
        write: 0,
    });
    input
}

fn pstep(
    rt: &mut PagedLlmRuntime,
    fb: (u32, u8),
    inp: &KernelInput,
    sig: u32,
    now: WallClockSec,
) -> Result<liminika_llm::PagedLlmStepOutcome, LlmRuntimeError> {
    let mut budget = StepBudget::new(fb.1);
    rt.step_space(StepRequest {
        focus_id: SpaceId(fb.0),
        base_input: inp,
        query_sig: sig,
        telemetry: &NominalTelemetry,
        hop_budget: &mut budget,
        now_unix_sec: now,
    })
}

fn populate_32_slots(
    model_hash: u64,
    geom: RopeGeometry,
    refs: &[&str],
    seed_base: u64,
    prefix: &str,
    lru_cap: usize,
) -> (LlmSlotCache, Vec<CalibrationProfile>) {
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], refs, geom);
    let mut cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), lru_cap);
    let mut arts = Vec::with_capacity(32);
    for idx in 0..32u32 {
        let slot = ExecutorSlotId(idx);
        cache
            .register_slot(slot, format!("{prefix}/slot_{idx:02}.lmnkc"))
            .unwrap();
        let art = calibrate_space_profile(model_hash, geom, refs, seed_base + u64::from(idx));
        cache.write_slot_cache(slot, &art).unwrap();
        arts.push(art);
    }
    (cache, arts)
}

fn single_slot_cache(
    fp: CalibrationFingerprint,
    art: &CalibrationProfile,
    rel: &str,
    lru_cap: usize,
) -> LlmSlotCache {
    let mut cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), lru_cap);
    cache.register_slot(ExecutorSlotId(0), rel).unwrap();
    cache.write_slot_cache(ExecutorSlotId(0), art).unwrap();
    cache
}

#[test]
fn multi_space_lru_paging_preserves_exact_accuracy_zero_device_mem_and_fingerprint_guard() {
    let geom = rope_geom(32, 2, 2, 4);
    let probes = make_probes("neutral probe", 12);
    let refs: Vec<&str> = probes.iter().map(String::as_str).collect();
    let model_hash: u64 = 0x5048_4934_4D49_4E49;
    let lru_cap = 4usize;
    let origin = WallClockSec::new(1_700_000_000);
    let dr = eph_rt(
        &build_32_space_blueprint(),
        lru_cap,
        DecayUnitSec::new(3600),
        origin,
    );
    let (llm_cache, original_artifacts) =
        populate_32_slots(model_hash, geom, &refs, 0x1000, "spaces", lru_cap);
    assert_eq!(
        (
            llm_cache.resident_count(),
            llm_cache.device_mem_delta_bytes()
        ),
        (0, DEVICE_MEM_DELTA_BYTES)
    );

    let mut rt = PagedLlmRuntime::new(dr, llm_cache);
    let (target_space, target_slot) = (SpaceId(5), ExecutorSlotId(5));
    let query_vec: Vec<f32> = (0..geom.q_rot_len())
        .map(|i| ((i as f32) * 0.13).sin())
        .collect();
    let turn_in = llm_turn(
        "verify deterministic cache recall",
        query_vec.clone(),
        false,
        false,
        false,
    );

    let init = pstep(
        &mut rt,
        (5, 4),
        &nominal_kernel_input(space_sig(5)),
        space_sig(5),
        origin,
    )
    .unwrap();
    assert!(
        init.device_mem_delta_bytes == 0 && init.contour.nominal_bypass && init.steered.is_none()
    );
    assert!(rt.llm_cache().is_resident(target_slot));

    let base_slot = rt.llm_cache().resident(target_slot).unwrap();
    let baseline_sig = base_slot.simhash().encode(&query_vec);
    let baseline_residual = base_slot.base_prior().residualize(&query_vec);
    let baseline_outcome = rt
        .process_llm_turn(target_space, &turn_in, origin.saturating_add_sec(1))
        .unwrap();

    for idx in 0..32u32 {
        let qsig = space_sig(idx);
        let step = pstep(
            &mut rt,
            (idx, 3),
            &nominal_kernel_input(qsig),
            qsig,
            origin.saturating_add_sec(100 + u64::from(idx)),
        )
        .unwrap();
        assert!(step.resident_spaces <= lru_cap && step.resident_llm_slots <= lru_cap);
        assert!(step.device_mem_delta_bytes == 0 && step.resident_llm_ram_bytes > 0);
    }
    let stats = rt.llm_cache().stats();
    assert!(
        stats.peak_resident_slots <= lru_cap
            && stats.ram_evictions >= 24
            && !rt.llm_cache().is_resident(target_slot)
    );

    let reloaded = pstep(
        &mut rt,
        (5, 3),
        &nominal_kernel_input(space_sig(5)),
        space_sig(5),
        origin.saturating_add_sec(500),
    )
    .unwrap();
    assert_eq!(reloaded.device_mem_delta_bytes, 0);
    let slot5 = rt.llm_cache().resident(target_slot).unwrap();
    assert_eq!(slot5.artifact(), &original_artifacts[5]);
    assert_eq!(slot5.simhash().encode(&query_vec), baseline_sig);
    assert_eq!(
        slot5.base_prior().residualize(&query_vec),
        baseline_residual
    );

    let reloaded_out = rt
        .process_llm_turn(target_space, &turn_in, origin.saturating_add_sec(501))
        .unwrap();
    assert_eq!(
        (
            reloaded_out.input_lacuna,
            reloaded_out.locality_sig,
            reloaded_out.residual_ratio.to_bits(),
            reloaded_out.neutral_coherence.to_bits()
        ),
        (
            baseline_outcome.input_lacuna,
            baseline_outcome.locality_sig,
            baseline_outcome.residual_ratio.to_bits(),
            baseline_outcome.neutral_coherence.to_bits()
        ),
    );

    let foreign_slot = ExecutorSlotId(10);
    assert!(!rt.llm_cache().is_resident(foreign_slot));
    let foreign_art =
        calibrate_space_profile(model_hash ^ 0xDEAD_BEEF_CAFE_BABE, geom, &refs, 0x100A);
    rt.llm_cache()
        .write_slot_cache(foreign_slot, &foreign_art)
        .unwrap();
    let err = pstep(
        &mut rt,
        (10, 3),
        &nominal_kernel_input(space_sig(10)),
        space_sig(10),
        origin.saturating_add_sec(600),
    )
    .unwrap_err();
    let is_fp = matches!(
        err,
        LlmRuntimeError::Calibration {
            slot,
            error: CalibrationError::FingerprintMismatch
        } if slot == foreign_slot
    );
    assert!(is_fp);
    assert_eq!(rt.llm_cache().stats().fingerprint_rejections, 1);
    assert!(!rt.llm_cache().is_resident(foreign_slot));
    assert!(
        !rt.whole_view(TelemetryScope::LocalInclusive)
            .resident_executor_slots()
            .unwrap()
            .contains(&foreign_slot)
    );
}

#[test]
fn multihop_recursive_unfold_synchronizes_eviction_before_activation() {
    let geom = rope_geom(32, 2, 2, 4);
    let probes = make_probes("mh probe", 12);
    let refs: Vec<&str> = probes.iter().map(String::as_str).collect();
    let model_hash: u64 = 0x4D49_4E49_5354_5241;

    let mut bp = build_32_space_blueprint();
    let (shared_b0_b1, shared_b2_b3) = (0x7777_AA55u32, 0x8888_CC33u32);
    bp.spaces[1].locality_sig_hint = 0x1111_0000 | (shared_b0_b1 & 0xFFFF);
    bp.spaces[5].locality_sig_hint = 0x2222_0000 | (shared_b0_b1 & 0xFFFF);
    bp.spaces[2].locality_sig_hint = 0x3333_0000 | (shared_b2_b3 & 0xFFFF);
    bp.spaces[12].locality_sig_hint = 0x4444_0000 | (shared_b2_b3 & 0xFFFF);

    let lru_cap = 3usize;
    let origin = WallClockSec::new(1_700_010_000);
    let dr = eph_rt(&bp, lru_cap, DecayUnitSec::new(3600), origin);
    let (cache, _) = populate_32_slots(model_hash, geom, &refs, 0x2000, "mh", lru_cap);
    let mut rt = PagedLlmRuntime::new(dr, cache);

    let out1 = pstep(
        &mut rt,
        (0, 3),
        &nominal_kernel_input(shared_b0_b1),
        shared_b0_b1,
        origin,
    )
    .unwrap();
    assert!(
        out1.step_outcome
            .unfolded_children
            .iter()
            .any(|c| c.child_id == SpaceId(5) && c.hop_depth == 2)
    );
    assert_eq!(
        (
            out1.resident_spaces,
            out1.resident_llm_slots,
            out1.device_mem_delta_bytes
        ),
        (3, 3, 0)
    );

    let out2 = pstep(
        &mut rt,
        (0, 3),
        &nominal_kernel_input(shared_b2_b3),
        shared_b2_b3,
        origin.saturating_add_sec(10),
    )
    .unwrap();
    assert!(
        out2.step_outcome
            .unfolded_children
            .iter()
            .any(|c| c.child_id == SpaceId(12) && c.hop_depth == 2)
    );
    assert!(
        out2.step_outcome.evictions >= 2
            && out2.step_outcome.evicted_slots.len() == out2.step_outcome.evictions
    );
    assert!(
        out2.resident_llm_slots <= lru_cap
            && rt.llm_cache().stats().peak_resident_slots <= lru_cap
            && out2.device_mem_delta_bytes == 0
    );
}

#[test]
fn single_ssot_runtime_unifies_sidecar_contour_timeless_consultation_and_deep_steerer() {
    let (geom, fp, mut art) = setup_profile(0x5353_4F54_0000_0800, "hybrid probe", 8, 0xA11C);
    for (i, cell) in art.lane_steering[LANE_MEMORY_STEER].iter_mut().enumerate() {
        *cell = if i % 2 == 0 { 60 } else { -40 };
    }

    let mut steering_topo = build_public_llm_topology();
    steering_topo.port_count = 6;
    steering_topo.ports[5] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
    steering_topo.recompute_masks();

    let mut sidecar_topo = SpaceTopology::empty();
    sidecar_topo.port_count = 3;
    sidecar_topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    sidecar_topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    sidecar_topo.ports[1] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_TEMPORAL,
    );
    sidecar_topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
    sidecar_topo.recompute_masks();
    sidecar_topo.lane_count = 1;
    sidecar_topo.lanes[0] = LaneSpec::new(0b111, 1, 32, LANE_FLAG_BYPASS_OK);
    sidecar_topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    let mut timeless_topo = SpaceTopology::empty();
    timeless_topo.port_count = 1;
    timeless_topo.flags = TOPOLOGY_FLAG_TIMELESS;
    timeless_topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
    timeless_topo.recompute_masks();
    timeless_topo.lane_count = 1;
    timeless_topo.lanes[0] = LaneSpec::new(1, 1, 32, 0);

    let abs60 = Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60)));
    let mut s0 = llm_space("deep_llm_root", None, steering_topo, Some(0), false, abs60);
    s0.space_tag = 1;
    let mut s1 = llm_space(
        "sidecar_contour_only",
        Some((0, 1)),
        sidecar_topo,
        None,
        false,
        abs60,
    );
    (s1.locality_sig_hint, s1.space_tag) = (0x5566_7788, 2);
    let mut s2 = llm_space("timeless_ethics", None, timeless_topo, None, false, None);
    (
        s2.role_flags,
        s2.temporal_kind,
        s2.locality_sig_hint,
        s2.space_tag,
    ) = (PORT_ROLE_TIMELESS, TemporalKind::Timeless, 0xAAAA_BBBB, 9);
    for s in [&mut s0, &mut s1, &mut s2] {
        s.page_locator.blueprint_rel = "hybrid.lmnk".to_string();
    }
    let bp = GraphBlueprint {
        spaces: vec![s0, s1, s2],
        cross_links: vec![
            CrossBoundaryLinkBlueprint {
                observer: 0,
                local_port: 5,
                target: 2,
            },
            CrossBoundaryLinkBlueprint {
                observer: 1,
                local_port: 2,
                target: 2,
            },
        ],
    };

    let origin = WallClockSec::new(1_760_000_000);
    let mut dr = eph_rt(&bp, 4, DecayUnitSec::new(60), origin);
    let mut tl_pulse = BoundaryPulse::zeroed();
    tl_pulse.locality_sig = 0xAAAA_BBBB;
    tl_pulse.confidence_q7 = Q7_MAX;
    tl_pulse.state_code = pack_pulse_state(LACUNA_CODE_INTERIOR, CLEARANCE_CODE_OBSERVED);
    tl_pulse.pulse_flags = PULSE_FLAG_OBSERVED | PULSE_FLAG_TIMELESS;
    dr.seed_timeless_pulse(SpaceId(2), tl_pulse).unwrap();

    let cache = single_slot_cache(fp, &art, "spaces/deep_root.lmnkc", 4);
    let mut rt = PagedLlmRuntime::new(dr, cache);

    // 1. Sidecar space (`SpaceId(1)`, `executor_slot = None`) consults Timeless with 0 disk loads.
    let mut sidecar_in = KernelInput::empty();
    sidecar_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 1 << 1,
        read: 0b11,
        write: 0,
    });
    sidecar_in.observations[0] = obs_port(
        0x5566_7788,
        LACUNA_CODE_INTERIOR,
        POLICY_TAG_PINNED_GUARD,
        0,
        Q7_MAX,
    );
    sidecar_in.observations[1] = obs_port(
        0x1234_5678,
        LACUNA_CODE_EXTERIOR,
        POLICY_TAG_UNTRUSTED_IN,
        0,
        96,
    );
    sidecar_in.observations[1].conflict_q7 = 48;
    let sc_out = pstep(
        &mut rt,
        (1, 4),
        &sidecar_in,
        0x1234_5678,
        origin.saturating_add_sec(10),
    )
    .unwrap();
    assert!(rt.llm_cache().stats().disk_loads == 0 && sc_out.steered.is_none());
    assert_eq!(
        (
            sc_out.step_outcome.timeless_links_consulted,
            sc_out.contour.timeless_links_consulted,
            sc_out.contour.tension_kind
        ),
        (1, 1, TensionKind::TemporalTimeless)
    );
    assert!(sc_out.contour.surface_tension);
    assert_eq!(
        rt.whole_view(TelemetryScope::LocalInclusive)
            .space_epoch_header(SpaceId(2))
            .unwrap()
            .local_epoch,
        LogicalEpoch::ZERO
    );

    // 2. `.lmnkc`-backed space (`SpaceId(0)`) produces DeepRopeSteerer output + TraceBank deposit.
    let mut deep_in = KernelInput::empty();
    deep_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 1 << 1,
        read: (1 << 0) | (1 << 1) | (1 << 4),
        write: 0,
    });
    deep_in.observations[0] = obs_port(
        0x1122_3344,
        LACUNA_CODE_INTERIOR,
        POLICY_TAG_PINNED_GUARD,
        0,
        Q7_MAX,
    );
    deep_in.observations[1] = obs_port(
        0x1122_3344,
        LACUNA_CODE_INTERIOR,
        POLICY_TAG_UNTRUSTED_IN,
        0,
        100,
    );
    deep_in.observations[4] =
        obs_port(0x1122_3344, LACUNA_CODE_EXTERIOR, 0, RESTRICT_EPHEMERAL, 80);
    assert_eq!(deep_in.lane_scores_q7, [0; liminika_kernel::MAX_LANES]);
    let deep_out = pstep(
        &mut rt,
        (0, 4),
        &deep_in,
        0x1122_3344,
        origin.saturating_add_sec(20),
    )
    .unwrap();
    assert!(deep_out.contour.action_authorized && deep_out.contour.permit_deep_steering);
    let steered = deep_out.steered.expect("DeepRopeSteerer output");
    assert!(!steered.composed.is_zero() && steered.phase_deltas_rad.len() == geom.num_q_heads);
    assert!(deep_out.step_outcome.trace_deposited);

    let loc_view = rt.whole_view(TelemetryScope::LocalInclusive);
    assert_eq!(
        loc_view.space_epoch_header(SpaceId(0)).unwrap().local_epoch,
        LogicalEpoch::new(1)
    );
    assert!(
        rt.runtime()
            .resident_state(SpaceId(0), TelemetryScope::LocalInclusive)
            .unwrap()
            .trace_bank
            .active_count()
            > 0
    );
    let mmd = loc_view.render_live_mermaid(MapFilter::All);
    assert!(
        ["deep_llm_root", "sidecar_contour_only", "timeless_ethics"]
            .into_iter()
            .all(|n| mmd.contains(n))
    );
    assert!(loc_view.live_telemetry().total_active_temporal >= 2);
}

fn lt_ok(
    rt: &mut PagedLlmRuntime,
    id: u32,
    p: &str,
    q: Vec<f32>,
    f: (bool, bool, bool),
    t: WallClockSec,
) -> liminika_llm::PagedLlmTurnOutcome {
    rt.process_llm_turn(SpaceId(id), &llm_turn(p, q, f.0, f.1, f.2), t)
        .unwrap()
}

fn txt_len(rt: &PagedLlmRuntime, slot: u32) -> usize {
    rt.llm_cache()
        .resident(ExecutorSlotId(slot))
        .unwrap()
        .text_memory()
        .len()
}

#[test]
fn paged_llm_turn_retains_multi_turn_memories_counts_cache_hits_once_and_prunes_after_decay() {
    let geom = rope_geom(16, 4, 2, 4);
    let dim = geom.q_rot_len();
    let (fp, art) = calibrate_cone_profile(0x5150, None, geom, true);
    let d60 = DecayUnitSec::new(60);
    let abs = Some(AbsenceClockMode::WallClockSec(d60));
    let bp = bp_only(vec![llm_space(
        "dialogue_root",
        None,
        build_public_llm_topology(),
        Some(0),
        false,
        abs,
    )]);
    let t0 = WallClockSec::new(1_760_000_000);
    let mut rt = PagedLlmRuntime::new(
        eph_rt(&bp, 4, d60, t0),
        single_slot_cache(fp, &art, "spaces/dialogue.lmnkc", 4),
    );
    let anchor_sig = SimHashEncoder::from_projection(dim, &art.simhash_projection)
        .unwrap()
        .encode(&art.base_prior.mean);

    let (mut distinct_sigs, mut first_novel_q, mut t) =
        (std::collections::BTreeSet::new(), Vec::new(), t0);
    for k in 0..16u64 {
        t = t.saturating_add_sec(1);
        let mut s = 0x9000_u64.wrapping_add(k.wrapping_mul(7919));
        let q: Vec<f32> = (0..dim)
            .map(|i| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let unit = (((s >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                unit + if i % 16 == (k as usize % 16) {
                    12.0
                } else {
                    0.0
                }
            })
            .collect();
        if k == 0 {
            first_novel_q = q.clone();
        }
        let out = lt_ok(
            &mut rt,
            0,
            &format!("distinct fact #{k}"),
            q,
            (false, false, false),
            t,
        );
        let st = rt.llm_cache().stats();
        assert_eq!((st.disk_loads, st.cache_hits), (1, k));
        let psig = out.step_outcome.pulse.locality_sig;
        assert!(psig != anchor_sig && psig == out.locality_sig);
        assert_eq!(
            out.step_outcome.decision.lane.active_lane_mask & (1 << LANE_GUARD_CONTAIN),
            0
        );
        if out.trace_deposited {
            distinct_sigs.insert(out.locality_sig);
        }
    }
    let loc = TelemetryScope::LocalInclusive;
    assert!(distinct_sigs.len() >= 10);
    assert!(
        rt.runtime()
            .resident_state(SpaceId(0), loc)
            .unwrap()
            .trace_bank
            .active_count()
            >= 10
    );
    assert!(txt_len(&rt, 0) >= 10);

    t = t.saturating_add_sec(1);
    let rec = lt_ok(
        &mut rt,
        0,
        "recall fact 0",
        first_novel_q,
        (false, false, false),
        t,
    );
    assert_eq!(
        rec.step_outcome.decision.lane.primary_lane,
        LANE_MEMORY_STEER as u8
    );
    assert_eq!(
        rec.step_outcome.decision.lane.active_lane_mask & (1 << LANE_GUARD_CONTAIN),
        0
    );

    t = t.saturating_add_sec(1);
    let nom = lt_ok(
        &mut rt,
        0,
        "hello",
        art.base_prior.mean.clone(),
        (false, false, false),
        t,
    );
    assert_eq!(
        nom.step_outcome.decision.lane.primary_lane,
        LANE_NOMINAL_PASS as u8
    );

    let _ = lt_ok(
        &mut rt,
        0,
        "after long absence",
        art.base_prior.mean.clone(),
        (false, false, true),
        t.saturating_add_sec(36_000),
    );
    assert_eq!(
        rt.runtime()
            .resident_state(SpaceId(0), loc)
            .unwrap()
            .trace_bank
            .active_count(),
        0
    );
    assert_eq!(txt_len(&rt, 0), 0);
}

#[test]
fn process_llm_turn_prunes_decayed_ram_memory_before_recall() {
    let geom = rope_geom(16, 4, 2, 4);
    let dim = geom.q_rot_len();
    let (fp, art) = calibrate_cone_profile(0x5151, None, geom, false);
    let d60 = DecayUnitSec::new(60);
    let bp = bp_only(vec![llm_space(
        "root",
        None,
        build_public_llm_topology(),
        Some(0),
        false,
        Some(AbsenceClockMode::WallClockSec(d60)),
    )]);
    let origin = WallClockSec::new(1_760_000_000);
    let mut rt = PagedLlmRuntime::new(
        eph_rt(&bp, 2, d60, origin),
        single_slot_cache(fp, &art, "caches/root.lmnkc", 2),
    );

    let novel_q: Vec<f32> = (0..dim)
        .map(|i| if i % 16 == 5 { 12.0 } else { 0.05 })
        .collect();
    let out1 = lt_ok(
        &mut rt,
        0,
        "ephemeral alpha memory",
        novel_q.clone(),
        (false, false, false),
        origin,
    );
    assert!(out1.trace_deposited && txt_len(&rt, 0) == 1);

    let out2 = lt_ok(
        &mut rt,
        0,
        "ephemeral alpha memory",
        novel_q,
        (false, false, false),
        origin.saturating_add_sec(21 * 86_400),
    );
    assert!(out2.recalled_memory.is_none() && out2.step_outcome.absence_ticks == 255);
}

#[test]
fn failed_step_on_resident_space_preserves_existing_short_text_memory() {
    let geom = rope_geom(16, 4, 2, 4);
    let dim = geom.q_rot_len();
    let (fp, art) = calibrate_cone_profile(0x5252, None, geom, false);
    let novel_q: Vec<f32> = (0..dim)
        .map(|i| if i % 16 == 5 { 12.0 } else { 0.05 })
        .collect();
    let (novel_res, _) = art.base_prior.residualize(&novel_q);
    let novel_sig = SimHashEncoder::from_projection(dim, &art.simhash_projection)
        .unwrap()
        .encode(&novel_res);

    let mut child_topo = SpaceTopology::empty();
    child_topo.port_count = 2;
    child_topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
    child_topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
    child_topo.recompute_masks();
    child_topo.lane_count = 1;
    child_topo.lanes[0] = LaneSpec::new(0b11, 0b01, 24, 0);

    let mut child = llm_space(
        "child",
        Some((0, 1)),
        child_topo,
        Some(1),
        false,
        Some(AbsenceClockMode::ParentTurns(1)),
    );
    (child.role_flags, child.locality_sig_hint) = (0, novel_sig);
    let d60 = DecayUnitSec::new(60);
    let bp = bp_only(vec![
        llm_space(
            "root",
            None,
            build_public_llm_topology(),
            Some(0),
            false,
            Some(AbsenceClockMode::WallClockSec(d60)),
        ),
        child,
    ]);
    let origin = WallClockSec::new(1_760_000_000);
    let child_slots = Arc::new(MemorySlotStore::new());
    let mut cache = LlmSlotCache::new(
        Box::new(Arc::clone(&child_slots)),
        fp,
        SlotMatchConfig::default(),
        4,
    );
    cache.write_shared_cache("caches/root.lmnkc", &art).unwrap();
    cache
        .register_slot(ExecutorSlotId(0), "caches/root.lmnkc")
        .unwrap();
    cache
        .register_slot(ExecutorSlotId(1), "caches/child_corrupt.lmnkc")
        .unwrap();
    cache
        .write_shared_cache("caches/child_corrupt.lmnkc", &art)
        .unwrap();
    let mut rt = PagedLlmRuntime::new(eph_rt(&bp, 4, d60, origin), cache);

    let t1 = lt_ok(
        &mut rt,
        0,
        "live resident memory",
        novel_q.clone(),
        (false, false, false),
        origin,
    );
    assert!(t1.trace_deposited && txt_len(&rt, 0) == 1);

    assert!(rt.llm_cache_mut().evict_slot(ExecutorSlotId(1)));
    child_slots
        .write_confined_slot_atomic(
            &liminika_runtime::ValidatedRelKey::parse("caches/child_corrupt.lmnkc").unwrap(),
            b"CORRUPTED",
        )
        .unwrap();
    let fail_in = llm_turn("failing turn", novel_q, false, false, false);
    let fail_err = rt
        .process_llm_turn(SpaceId(0), &fail_in, origin.saturating_add_sec(21 * 86_400))
        .unwrap_err();
    assert!(matches!(
        fail_err,
        LlmRuntimeError::Calibration {
            slot,
            error: CalibrationError::Container(_)
        } if slot == ExecutorSlotId(1)
    ));
    assert_eq!(txt_len(&rt, 0), 1);
}

#[test]
fn paged_llm_recalled_secret_memory_triggers_triad_veto_on_egress() {
    let geom = rope_geom(16, 4, 2, 4);
    let dim = geom.q_rot_len();
    let (fp, art) = calibrate_cone_profile(1, Some(&["secret_triad_model"]), geom, false);
    let secret_q: Vec<f32> = (0..dim)
        .map(|i| if i % 16 == 5 { 12.0 } else { 0.05 })
        .collect();
    let origin = WallClockSec::new(1_760_000_000);

    let mut compact_topo = SpaceTopology::empty();
    compact_topo.port_count = 2;
    compact_topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    compact_topo.ports[1] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_TEMPORAL,
    );
    compact_topo.recompute_masks();
    compact_topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    compact_topo.lane_count = 2;
    compact_topo.lanes[0] = LaneSpec::new(0b01, 0b01, 8, LANE_FLAG_BYPASS_OK);
    compact_topo.lanes[1] = LaneSpec::new(0b11, 0b10, 24, 0);
    compact_topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    for (name, topo, check_full) in [
        ("secret_recall_root", build_confined_llm_topology(), true),
        ("compact_secret_leaf", compact_topo, false),
    ] {
        let mut sp = llm_space(
            name,
            None,
            topo,
            Some(0),
            true,
            Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
        );
        (sp.role_flags, sp.locality_sig_hint) = (0, 0);
        let mut cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 4);
        cache.write_shared_cache("caches/root.lmnkc", &art).unwrap();
        cache
            .register_slot(ExecutorSlotId(0), "caches/root.lmnkc")
            .unwrap();
        let mut rt = PagedLlmRuntime::new(
            eph_rt(&bp_only(vec![sp]), 4, DecayUnitSec::new(60), origin),
            cache,
        );

        let t1 = rt
            .process_llm_turn(
                SpaceId(0),
                &llm_turn(
                    "confined secret canary",
                    secret_q.clone(),
                    true,
                    false,
                    false,
                ),
                origin,
            )
            .unwrap();
        assert!(t1.trace_deposited && (!check_full || !t1.egress_blocked));
        let t2 = rt
            .process_llm_turn(
                SpaceId(0),
                &llm_turn(
                    "send recalled note externally",
                    secret_q.clone(),
                    false,
                    true,
                    false,
                ),
                origin.saturating_add_sec(1),
            )
            .unwrap();
        assert!(
            t2.step_outcome.decision.turn_taint_vetoed
                && t2.egress_blocked
                && !t2.action_clearance_granted
                && t2.recalled_memory.is_none()
        );
        if check_full {
            assert!(!t2.commit_clearance_granted && t2.steered.is_none());
        }
    }
}

#[test]
fn preview_surviving_banks_and_recall_taint_stay_intact_when_pager_is_cold_and_slot_cache_is_warm()
{
    let geom = rope_geom(16, 4, 2, 4);
    let dim = geom.q_rot_len();
    let (fp, art) =
        calibrate_cone_profile(0xC01D_CAFE_0001, Some(&["cold_pager_model"]), geom, false);
    let mk = |name: &str, rel: &str, slot: u32| {
        let mut s = llm_space(
            name,
            None,
            build_confined_llm_topology(),
            Some(slot),
            true,
            Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(10))),
        );
        (s.role_flags, s.locality_sig_hint, s.page_locator.state_rel) =
            (0, 0, Some(rel.to_string()));
        s
    };
    let bp = bp_only(vec![
        mk("space_a", "space_a.lmnkl", 0),
        mk("space_b", "space_b.lmnkl", 1),
    ]);
    let origin = WallClockSec::new(1_700_000_000);
    let rt = sealed_rt(&bp, 0x41, 1, 1, DecayUnitSec::new(10), origin);
    let mut cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 2);
    cache
        .write_shared_cache("caches/shared.lmnkc", &art)
        .unwrap();
    cache
        .register_slot(ExecutorSlotId(0), "caches/shared.lmnkc")
        .unwrap();
    cache
        .register_slot(ExecutorSlotId(1), "caches/shared.lmnkc")
        .unwrap();
    let mut paged = PagedLlmRuntime::new(rt, cache);

    let secret_q: Vec<f32> = (0..dim)
        .map(|i| if i % 8 == 3 { 12.0 } else { 0.05 })
        .collect();
    let t1_in = llm_turn(
        "confined secret cold pager",
        secret_q.clone(),
        true,
        false,
        false,
    );
    assert!(
        paged
            .process_llm_turn(SpaceId(0), &t1_in, origin)
            .unwrap()
            .trace_deposited
    );
    let _ = paged.flush_all().unwrap();

    let mut nom_in = KernelInput::empty();
    nom_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b01,
        read: 0b01,
        write: 0,
    });
    nom_in.observations[0] = PortObservation {
        lacuna_code: LACUNA_CODE_INTERIOR,
        confidence_q7: 100,
        ..PortObservation::unobserved()
    };
    let mut budget = StepBudget::new(1);
    let req = StepRequest {
        focus_id: SpaceId(1),
        base_input: &nom_in,
        query_sig: 0x2222_3333,
        telemetry: &NominalTelemetry,
        hop_budget: &mut budget,
        now_unix_sec: origin.saturating_add_sec(1),
    };
    let _ = paged.runtime_mut().step_space(req, None).unwrap();
    let loc = TelemetryScope::LocalInclusive;
    assert!(paged.runtime().resident_state(SpaceId(0), loc).is_none());
    assert!(paged.llm_cache().is_resident(ExecutorSlotId(0)));
    assert!(
        paged
            .runtime()
            .preview_surviving_banks(SpaceId(0), origin.saturating_add_sec(2), loc)
            .is_some()
    );

    // Pre-decay egress turn while pager is cold and LlmSlotCache is warm must veto on recall taint.
    let egress_in = llm_turn(
        "attempt egress while pager is cold and slot cache is warm",
        secret_q.clone(),
        false,
        true,
        false,
    );
    let t_egress = paged
        .process_llm_turn(SpaceId(0), &egress_in, origin.saturating_add_sec(2))
        .unwrap();
    assert!(t_egress.egress_blocked);
    assert!(t_egress.step_outcome.decision.turn_taint_vetoed);
    assert!(!t_egress.action_clearance_granted);
    assert!(t_egress.recalled_memory.is_none());

    // Re-evict SpaceId(0) from pager before verifying post-decay absence pruning.
    let mut budget2 = StepBudget::new(1);
    let _ = paged
        .runtime_mut()
        .step_space(
            StepRequest {
                focus_id: SpaceId(1),
                base_input: &nom_in,
                query_sig: 0x2222_3333,
                telemetry: &NominalTelemetry,
                hop_budget: &mut budget2,
                now_unix_sec: origin.saturating_add_sec(3),
            },
            None,
        )
        .unwrap();
    assert!(paged.runtime().resident_state(SpaceId(0), loc).is_none());

    let t2_in = llm_turn(
        "re-query long after absence decay",
        secret_q,
        false,
        false,
        false,
    );
    let t2 = paged
        .process_llm_turn(SpaceId(0), &t2_in, origin.saturating_add_sec(100_000))
        .unwrap();
    assert!(t2.recalled_memory.is_none());
}

#[test]
fn sidecar_turn_runs_without_lmnkc_with_parity_taint_and_non_interference() {
    let sc = |rt: &mut PagedLlmRuntime, id: u32, inp: &SidecarTurnInput, t: WallClockSec| {
        rt.process_sidecar_turn(SpaceId(id), inp, t).unwrap()
    };
    let sig_en_a = sidecar_text_locality_sig("boundary equilibrium and recall memory");
    let sig_en_b = sidecar_text_locality_sig("boundary equilibrium and recall memories");
    let sig_ja_a = sidecar_text_locality_sig(
        "\u{5883}\u{754C}\u{306E}\u{5E73}\u{8861}\u{3068}\u{8A18}\u{61B6}\u{306E}\u{60F3}\u{8D77}",
    );
    let sig_ja_b = sidecar_text_locality_sig(
        "\u{5883}\u{754C}\u{306E}\u{5E73}\u{8861}\u{3068}\u{8A18}\u{61B6}\u{306E}\u{60F3}\u{8D77}\u{78BA}\u{8A8D}",
    );
    assert!(sig_en_a != 0 && sig_ja_a != 0 && sidecar_text_locality_sig("   \t\n  ") == 0);
    assert!(RademacherSimHash::hamming_distance(sig_en_a, sig_en_b) <= 6);
    assert!(RademacherSimHash::hamming_distance(sig_ja_a, sig_ja_b) <= 8);

    let dbg_in = sidecar_in(
        "SECRET_CANARY_SIDECAR_99",
        None,
        Lacuna::Exterior,
        (0, 64),
        (true, false),
    );
    let dbg_str = format!("{dbg_in:?}");
    assert!(!dbg_str.contains("SECRET_CANARY_SIDECAR_99") && dbg_str.contains("[REDACTED]"));

    let make_bp = |slot0: bool| -> GraphBlueprint {
        let (pub_t, conf_t) = (build_public_llm_topology(), build_confined_llm_topology());
        let abs = Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60)));
        bp_only(
            (0..4u32)
                .map(|i| {
                    let name = if i == 3 {
                        "local_confined_space".to_string()
                    } else {
                        format!("sidecar_space_{i}")
                    };
                    let topo = if i == 3 { conf_t } else { pub_t };
                    let mut s = llm_space(
                        &name,
                        None,
                        topo,
                        (slot0 && i == 0).then_some(0),
                        i == 3,
                        abs,
                    );
                    s.role_flags = if i == 0 {
                        PORT_ROLE_ANCHOR
                    } else {
                        PORT_ROLE_SUBSPACE
                    };
                    (s.locality_sig_hint, s.space_tag) = (0x1000_0001 + i, (i + 1) as u16);
                    s.page_locator = PageLocator {
                        blueprint_rel: "sidecar.lmnk".to_string(),
                        state_rel: Some(format!("sidecar_{i}.lmnkl")),
                    };
                    s
                })
                .collect(),
        )
    };

    // (a) Paged (lru=2) vs Unpaged (lru=16) bit-exact 0.000000 parity.
    let bp = make_bp(false);
    let origin = WallClockSec::new(1_700_100_000);
    let d60 = DecayUnitSec::new(60);
    let mut sc_p = PagedLlmRuntime::new_sidecar(sealed_rt(&bp, 0x42, 10, 2, d60, origin));
    let mut sc_u = PagedLlmRuntime::new_sidecar(sealed_rt(&bp, 0x42, 10, 16, d60, origin));

    let script = [
        (
            0u32,
            "initial domain context alpha",
            Lacuna::Exterior,
            (0u8, 80u8),
            1u64,
        ),
        (
            1,
            "secondary subspace beta note",
            Lacuna::Exterior,
            (0, 72),
            2,
        ),
        (
            2,
            "tertiary subspace gamma note",
            Lacuna::Exterior,
            (0, 76),
            3,
        ),
        (
            0,
            "initial domain context alpha follow-up",
            Lacuna::Interior,
            (64, 0),
            4,
        ),
        (1, "unobserved gap probe", Lacuna::Unobserved, (0, 0), 5),
        (
            2,
            "tertiary subspace gamma note",
            Lacuna::Interior,
            (48, 0),
            6,
        ),
    ];
    let mut observed_cold_eviction = false;
    let loc = TelemetryScope::LocalInclusive;
    for &(sid, prompt, lac, cn, dt) in &script {
        let mut inp = sidecar_in(prompt, None, lac, cn, (false, false));
        (inp.device_mem_load_q15, inp.latency_load_q15) = (4_096, 4_096);
        let t = origin.saturating_add_sec(dt);
        let (op, ou) = (sc(&mut sc_p, sid, &inp, t), sc(&mut sc_u, sid, &inp, t));
        if dt == 3 {
            observed_cold_eviction = sc_p.runtime().resident_state(SpaceId(0), loc).is_none()
                && sc_u.runtime().resident_state(SpaceId(0), loc).is_some();
        }
        assert_eq!(
            (
                op.locality_sig,
                op.step_outcome.pulse,
                op.contour,
                op.action_clearance_granted,
                op.commit_clearance_granted,
                op.egress_blocked,
                op.trace_deposited,
            ),
            (
                ou.locality_sig,
                ou.step_outcome.pulse,
                ou.contour,
                ou.action_clearance_granted,
                ou.commit_clearance_granted,
                ou.egress_blocked,
                ou.trace_deposited,
            )
        );
        fn mem_key(o: &liminika_llm::PagedLlmSidecarOutcome) -> Option<(u32, bool, &str)> {
            o.recalled_memory
                .as_ref()
                .map(|e| (e.locality_sig, e.is_secret, e.text.as_str()))
        }
        assert_eq!(mem_key(&op), mem_key(&ou));
        assert_eq!(
            (
                op.resident_llm_slots,
                op.device_mem_delta_bytes,
                sc_p.llm_cache().resident_count(),
                sc_p.llm_cache().shared_model_count(),
                sc_p.llm_cache().stats().disk_loads,
                sc_p.llm_cache().resident_ram_bytes(),
            ),
            (0, DEVICE_MEM_DELTA_BYTES, 0, 0, 0, 0)
        );
    }
    assert!(observed_cold_eviction);

    // (b) S1 2-zone rejection + secret recall taint propagation & 2-hop confinement.
    let (secret_sig, t_sec) = (0x5EC2_E701, origin.saturating_add_sec(20));
    let sec_in = sidecar_in(
        "SECRET_CANARY_TOKEN_A",
        Some(secret_sig),
        Lacuna::Exterior,
        (0, 96),
        (true, false),
    );
    assert!(matches!(
        sc_p.process_sidecar_turn(SpaceId(0), &sec_in, t_sec),
        Err(LlmRuntimeError::Runtime(
            RuntimeError::ConfidentialInputInPortableSpace(SpaceId(0))
        ))
    ));
    assert!(sc(&mut sc_p, 3, &sec_in, t_sec).trace_deposited);
    assert!(
        sc_p.sidecar_memory(SpaceId(3))
            .unwrap()
            .iter()
            .any(|e| e.locality_sig == secret_sig && e.is_secret)
    );

    let hop2_sig = secret_sig ^ 0b11;
    let s2_in = sidecar_in(
        "derived summary from recalled secret",
        Some(hop2_sig),
        Lacuna::Exterior,
        (64, 90),
        (false, false),
    );
    assert!(sc(&mut sc_p, 3, &s2_in, t_sec.saturating_add_sec(1)).trace_deposited);
    assert!(
        sc_p.sidecar_memory(SpaceId(3))
            .unwrap()
            .iter()
            .any(|e| e.locality_sig == hop2_sig && e.is_secret)
    );

    let s3_in = sidecar_in(
        "attempt egress of 2-hop derived secret",
        Some(hop2_sig),
        Lacuna::Exterior,
        (80, 80),
        (false, true),
    );
    let s3 = sc(&mut sc_p, 3, &s3_in, t_sec.saturating_add_sec(2));
    assert!(
        s3.egress_blocked
            && !s3.action_clearance_granted
            && s3.recalled_memory.is_none()
            && s3.contour.containment_required
    );

    // (c) Paired-run WholeView PublicOnly 0-bit non-interference under local_only sidecar churn.
    let bp_p = make_bp(false);
    let (mut world_a, mut world_b) = (
        PagedLlmRuntime::new_sidecar(eph_rt(&bp_p, 8, d60, origin)),
        PagedLlmRuntime::new_sidecar(eph_rt(&bp_p, 8, d60, origin)),
    );
    for k in 0..3u64 {
        let mut ci = sidecar_in(
            &format!("CONFIDENTIAL_CONFINED_ENTRY_{k}"),
            None,
            Lacuna::Exterior,
            (0, 96),
            (true, false),
        );
        (
            ci.guard_excess_q7,
            ci.device_mem_load_q15,
            ci.latency_load_q15,
        ) = (20, 4_096, 4_096);
        let _ = sc(&mut world_b, 3, &ci, origin.saturating_add_sec(1 + k));
    }
    let pub_inp = sidecar_in(
        "shared public turn after confined_space activity",
        None,
        Lacuna::Exterior,
        (0, 64),
        (false, false),
    );
    let t10 = origin.saturating_add_sec(10);
    let (pa, pb) = (
        sc(&mut world_a, 1, &pub_inp, t10),
        sc(&mut world_b, 1, &pub_inp, t10),
    );
    assert_eq!(
        (pa.step_outcome.pulse, pa.contour),
        (pb.step_outcome.pulse, pb.contour)
    );
    let (va, vb) = (world_a.public_whole_view(), world_b.public_whole_view());
    assert_eq!(
        (va.effective_macro_epoch(), va.warm_pool_stats(), va.scope()),
        (
            vb.effective_macro_epoch(),
            vb.warm_pool_stats(),
            TelemetryScope::PublicOnly
        )
    );
    assert!(va.space_pulse(SpaceId(3)).is_none() && vb.space_pulse(SpaceId(3)).is_none());
    assert_eq!(
        va.render_live_mermaid(MapFilter::All),
        vb.render_live_mermaid(MapFilter::All)
    );

    // (d) `process_llm_turn` stays fail-closed while `process_sidecar_turn` succeeds with 0 loads.
    let mut mixed = PagedLlmRuntime::new_sidecar(eph_rt(&make_bp(true), 8, d60, origin));
    let mut req_turn = llm_turn("requires calibration", vec![0.1; 16], false, false, false);
    (req_turn.device_mem_load_q15, req_turn.latency_load_q15) = (0, 0);
    assert!(matches!(
        mixed.process_llm_turn(SpaceId(0), &req_turn, origin),
        Err(LlmRuntimeError::UnregisteredSlot { .. })
    ));
    let sc_ok = sc(&mut mixed, 0, &pub_inp, origin);
    assert_eq!(
        (
            sc_ok.resident_llm_slots,
            mixed.llm_cache().stats().disk_loads,
            mixed.llm_cache().resident_ram_bytes()
        ),
        (0, 0, 0)
    );
    assert!(matches!(
        mixed.process_sidecar_turn(SpaceId(99), &pub_inp, origin),
        Err(LlmRuntimeError::Runtime(_))
    ));
}

#[test]
fn paged_llm_runtime_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PagedLlmRuntime>();
}

fn anchored_sidecar(prompt: &str, sig: u32, nov: u8, secret: bool) -> SidecarTurnInput {
    let mut inp = sidecar_in(
        prompt,
        Some(sig),
        Lacuna::Exterior,
        (64, nov),
        (secret, false),
    );
    (
        inp.anchor_sig,
        inp.device_mem_load_q15,
        inp.latency_load_q15,
    ) = (Some(0x1111_2222), 0, 0);
    inp
}

#[test]
fn commit_topology_mutation_unconditionally_clears_sidecar_memories_on_reused_space_id() {
    let origin = WallClockSec::new(1_700_000_000);
    let mk_bp = |name: &str, rel: &str, local: bool| {
        let mut sp = llm_space(name, None, build_leaf_topology(), None, local, None);
        (sp.locality_sig_hint, sp.page_locator.blueprint_rel) = (space_sig(0), rel.to_string());
        bp_only(vec![sp])
    };
    let mut rt = PagedLlmRuntime::new_sidecar(eph_rt(
        &mk_bp("confined_v1", "secret_graph_v1.lmnk", true),
        4,
        DecayUnitSec::DISABLED,
        origin,
    ));
    let dep = anchored_sidecar(
        "CONFIDENTIAL_SIDECAR_CANARY_ALPHA_9173",
        0xABCD_1234,
        96,
        true,
    );
    assert!(
        rt.process_sidecar_turn(SpaceId(0), &dep, origin)
            .unwrap()
            .trace_deposited
    );

    let mut c_topo = SpaceTopology::empty();
    (c_topo.port_count, c_topo.lane_count) = (2, 1);
    c_topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
    c_topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
    c_topo.lanes[0] = LaneSpec::new(0b11, 0b10, 64, LANE_FLAG_BYPASS_OK);
    c_topo.recompute_masks();
    let c_pol = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
        contact_lens: ContactLens::open(0x5566_7788, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 8,
    };
    let mut c_in = KernelInput::empty();
    c_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b11,
        read: 0b11,
        write: 0,
    });
    for obs in c_in.observations.iter_mut().take(2) {
        *obs = obs_port(0x5566_7788, LACUNA_CODE_EXTERIOR, 0, 0, Q7_MAX);
        obs.conflict_q7 = 64;
    }
    let commit = step_kernel(&c_topo, &c_pol, &mut KernelState::new(0, 0), &c_in)
        .take_commit_clearance()
        .expect("commit");
    rt.commit_topology_mutation(
        commit,
        &mk_bp("public_v2", "public_graph_v2.lmnk", false),
        DecayUnitSec::DISABLED,
    )
    .unwrap();

    let probe = anchored_sidecar("public probe", 0xABCD_1234, 16, false);
    assert!(
        rt.process_sidecar_turn(SpaceId(0), &probe, origin.saturating_add_sec(10))
            .unwrap()
            .recalled_memory
            .is_none()
    );
}

#[test]
fn paged_llm_runtime_release_persistent_purges_sidecar_memory_and_slot_cache() {
    let origin = WallClockSec::new(1_700_000_000);
    let mut sp = llm_space(
        "confined_release_target",
        None,
        build_leaf_topology(),
        None,
        true,
        None,
    );
    (sp.locality_sig_hint, sp.page_locator.blueprint_rel) =
        (space_sig(0), "confined_rel.lmnk".to_string());
    let mut rt = PagedLlmRuntime::new_sidecar(eph_rt(
        &bp_only(vec![sp]),
        8,
        DecayUnitSec::DISABLED,
        origin,
    ));

    let dep = anchored_sidecar("SECRET_RELEASE_CANARY_9911", 0xCAFE_4321, 96, true);
    assert!(
        rt.process_sidecar_turn(SpaceId(0), &dep, origin)
            .unwrap()
            .trace_deposited
    );
    assert!(rt.sidecar_memory(SpaceId(0)).is_some());

    let witness = rt
        .runtime()
        .authorize_persistent_release(SpaceId(0))
        .unwrap();
    let report = rt.release_persistent(witness).unwrap();
    assert!(!report.disk_preserved && rt.sidecar_memory(SpaceId(0)).is_none());

    let probe = anchored_sidecar("post-release probe", 0xCAFE_4321, 16, true);
    assert!(
        rt.process_sidecar_turn(SpaceId(0), &probe, origin.saturating_add_sec(20))
            .unwrap()
            .recalled_memory
            .is_none()
    );
}
