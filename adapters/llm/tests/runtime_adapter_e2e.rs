// name: adapters/llm/tests/runtime_adapter_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-CPU deterministic integration tests proving `ExecutorSlotId <-> LlmSlot` lifecycle
//! synchronization across single-SSOT `Runtime` (`liminika-runtime`) and `LlmSlotCache`
//! (`liminika-llm`):
//! 1. Multi-space on-demand paging (`32` spaces, `lru_cap = 4`) keeps RAM-resident `LlmSlot`s
//!    strictly `<= lru_cap` with synchronous eviction on page-out and `0 B` GPU VRAM delta.
//! 2. Evicted spaces reload from SSD `.lmnkc` with zero accuracy degradation (bit-exact
//!    `CalibrationProfile`, identical `AlignedRademacher` SimHash bits, identical turn features).
//! 3. Replacing a `.lmnkc` on disk with an artifact calibrated for a different model hash fails
//!    closed with `CalibrationError::FingerprintMismatch`.
//! 4. Single-SSOT `Runtime` integration: `.lmnkc`-free sidecar `LlmContourDirective`,
//!    on-demand `Timeless` consultation, clearance-gated `DeepRopeSteerer`, and live Mermaid maps.

mod common;
use common::{
    broker_policy, btick, calibrate_space_profile, make_probes, rope_geom, setup_profile,
};

use std::sync::Arc;

use liminika_core::compute_crc32_ieee;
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
    ScopeFrame, TagClause, TemporalKind, TensionKind, pack_pulse_state,
};
use liminika_llm::{
    CalibrationConfig, CalibrationError, CalibrationFingerprint, CalibrationProfile,
    GPU_VRAM_DELTA_BYTES, LANE_GUARD_CONTAIN, LANE_MEMORY_STEER, LANE_NOMINAL_PASS,
    LlmBrokerClient, LlmRuntimeError, LlmSlotCache, LlmTurnInput, PagedLlmRuntime, RopeGeometry,
    SidecarTurnInput, SlotMatchConfig, build_confined_llm_topology, build_public_llm_topology,
    calibrate_from_probes, sidecar_text_locality_sig,
};
use liminika_projection::{
    RademacherSimHash, SIMHASH_BITS, SigMatchPolicy, SimHashEncoder, SimHashMode, SimHashProjection,
};
use liminika_runtime::{
    AbsenceClockMode, AxisId, AxisReading, AxisTelemetrySource, BrokerAction, BrokerClient,
    ClientId, CounterNonceSource, CrossBoundaryLinkBlueprint, CryptoError, DecayUnitSec,
    ExecutorSlotId, GraphBlueprint, HashAlgorithm, IntegrityPolicy, MapFilter, MemorySlotStore,
    NoopStateStore, ObserverIndex, OffloadTier, PageLocator, ParentBinding, PersistenceMode,
    RawSlotStore, ResourceBroker, Runtime, RuntimeError, SealedSlotPipeline, SigScheme,
    SignatureVerifier, SlotKek, SlotKeyRing, SpaceBlueprint, SpaceId, StateSealCipher, StepRequest,
    TelemetryScope, WallClockSec, default_runtime_bounds, default_runtime_residual, scrub_bytes,
};

#[derive(Clone, Copy)]
struct TestStubCrypto;

impl TestStubCrypto {
    fn crc_out<const N: usize>(acc: &mut Vec<u8>) -> [u8; N] {
        let mut out = [0u8; N];
        for i in 0..(N / 4) {
            acc.push(i as u8);
            out[i * 4..(i + 1) * 4].copy_from_slice(&compute_crc32_ieee(acc).to_le_bytes());
        }
        out
    }

    fn tag(key: &[u8; 32], nonce: &[u8; 24], aad: &[u8], ct: &[u8]) -> [u8; 16] {
        let mut acc = Vec::with_capacity(64 + aad.len() + ct.len());
        acc.extend_from_slice(key);
        acc.extend_from_slice(nonce);
        acc.extend_from_slice(&(aad.len() as u64).to_le_bytes());
        acc.extend_from_slice(aad);
        acc.extend_from_slice(&(ct.len() as u64).to_le_bytes());
        acc.extend_from_slice(ct);
        Self::crc_out(&mut acc)
    }

    fn keystream(key: &[u8; 32], nonce: &[u8; 24], buf: &mut [u8]) {
        let mut seed = [0u8; 60];
        seed[0..32].copy_from_slice(key);
        seed[32..56].copy_from_slice(nonce);
        for (idx, chunk) in buf.chunks_mut(4).enumerate() {
            seed[56..60].copy_from_slice(&(idx as u32).to_le_bytes());
            let mask = compute_crc32_ieee(&seed).to_le_bytes();
            for (b, m) in chunk.iter_mut().zip(mask.iter()) {
                *b ^= *m;
            }
        }
    }
}

impl StateSealCipher for TestStubCrypto {
    fn digest(&self, algo: HashAlgorithm, data: &[u8]) -> [u8; 32] {
        self.digest_chunks(algo, &[data])
    }
    fn digest_chunks(&self, algo: HashAlgorithm, chunks: &[&[u8]]) -> [u8; 32] {
        let mut acc = Vec::new();
        acc.extend_from_slice(&algo.section_kind().to_le_bytes());
        for c in chunks {
            acc.extend_from_slice(&(c.len() as u64).to_le_bytes());
            acc.extend_from_slice(c);
        }
        Self::crc_out(&mut acc)
    }
    fn seal_aead_in_place(
        &self,
        k: &[u8; 32],
        n: &[u8; 24],
        aad: &[u8],
        buf: &mut [u8],
    ) -> Result<[u8; 16], CryptoError> {
        Self::keystream(k, n, buf);
        Ok(Self::tag(k, n, aad, buf))
    }
    fn open_aead_in_place(
        &self,
        k: &[u8; 32],
        n: &[u8; 24],
        aad: &[u8],
        buf: &mut [u8],
        tag: &[u8; 16],
    ) -> Result<(), CryptoError> {
        if Self::tag(k, n, aad, buf) != *tag {
            scrub_bytes(buf);
            return Err(CryptoError::AeadAuthFailed);
        }
        Self::keystream(k, n, buf);
        Ok(())
    }
}

impl SignatureVerifier for TestStubCrypto {
    fn validate_public_key(&self, scheme: SigScheme, pk: &[u8]) -> Result<(), CryptoError> {
        if scheme != SigScheme::Ed25519 || pk.len() != 32 || pk.iter().all(|&b| b == 0) {
            return Err(CryptoError::InvalidKey);
        }
        Ok(())
    }
    fn verify_strict(&self, _: SigScheme, _: &[u8], _: &[u8], _: &[u8]) -> Result<(), CryptoError> {
        Err(CryptoError::SignatureVerificationFailed)
    }
}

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
        vram_load_q15: 4_096,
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
        vram_load_q15: 2_048,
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

fn nominal_kernel_input(query_sig: u32) -> KernelInput {
    let mut input = KernelInput::empty();
    input.observations[0] = PortObservation {
        locality_sig: query_sig,
        lacuna_code: LACUNA_CODE_INTERIOR,
        policy_tag: POLICY_TAG_PINNED_GUARD,
        restrict_mask: RESTRICT_PINNED,
        confidence_q7: 120,
        ..PortObservation::unobserved()
    };
    input.scope = ScopeFrame::new(1, 1, 0);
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

#[test]
fn multi_space_lru_paging_preserves_exact_accuracy_zero_vram_and_fingerprint_guard() {
    let geom = rope_geom(32, 2, 2, 4);
    let probes = make_probes("neutral probe", 12);
    let refs: Vec<&str> = probes.iter().map(String::as_str).collect();
    let model_hash: u64 = 0x5048_4934_4D49_4E49;
    let expected_fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &refs, geom);
    let lru_cap = 4usize;
    let origin = WallClockSec::new(1_700_000_000);
    let dr = eph_rt(
        &build_32_space_blueprint(),
        lru_cap,
        DecayUnitSec::new(3600),
        origin,
    );
    let mut llm_cache = LlmSlotCache::in_memory(expected_fp, SlotMatchConfig::default(), lru_cap);

    let mut original_artifacts = Vec::with_capacity(32);
    for idx in 0..32u32 {
        let slot = ExecutorSlotId(idx);
        llm_cache
            .register_slot(slot, format!("spaces/slot_{idx:02}.lmnkc"))
            .unwrap();
        let art = calibrate_space_profile(model_hash, geom, &refs, 0x1000 + u64::from(idx));
        llm_cache.write_slot_cache(slot, &art).unwrap();
        original_artifacts.push(art);
    }
    assert_eq!(
        (llm_cache.resident_count(), llm_cache.gpu_vram_delta_bytes()),
        (0, GPU_VRAM_DELTA_BYTES)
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
        init.gpu_vram_delta_bytes == 0 && init.contour.nominal_bypass && init.steered.is_none()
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
        assert!(step.gpu_vram_delta_bytes == 0 && step.resident_llm_ram_bytes > 0);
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
    assert_eq!(reloaded.gpu_vram_delta_bytes, 0);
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
            reloaded_out.neutral_coherence.to_bits(),
        ),
        (
            baseline_outcome.input_lacuna,
            baseline_outcome.locality_sig,
            baseline_outcome.residual_ratio.to_bits(),
            baseline_outcome.neutral_coherence.to_bits(),
        )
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
    assert!(is_fp && rt.llm_cache().stats().fingerprint_rejections == 1);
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
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &refs, geom);

    let mut bp = build_32_space_blueprint();
    let (shared_b0_b1, shared_b2_b3) = (0x7777_AA55u32, 0x8888_CC33u32);
    bp.spaces[1].locality_sig_hint = 0x1111_0000 | (shared_b0_b1 & 0xFFFF);
    bp.spaces[5].locality_sig_hint = 0x2222_0000 | (shared_b0_b1 & 0xFFFF);
    bp.spaces[2].locality_sig_hint = 0x3333_0000 | (shared_b2_b3 & 0xFFFF);
    bp.spaces[12].locality_sig_hint = 0x4444_0000 | (shared_b2_b3 & 0xFFFF);

    let lru_cap = 3usize;
    let origin = WallClockSec::new(1_700_010_000);
    let dr = eph_rt(&bp, lru_cap, DecayUnitSec::new(3600), origin);
    let mut cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), lru_cap);
    for idx in 0..32u32 {
        let slot = ExecutorSlotId(idx);
        cache
            .register_slot(slot, format!("mh/slot_{idx:02}.lmnkc"))
            .unwrap();
        let art = calibrate_space_profile(model_hash, geom, &refs, 0x2000 + u64::from(idx));
        cache.write_slot_cache(slot, &art).unwrap();
    }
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
            out1.gpu_vram_delta_bytes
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
        out2.resident_llm_slots <= lru_cap && rt.llm_cache().stats().peak_resident_slots <= lru_cap
    );
    assert_eq!(out2.gpu_vram_delta_bytes, 0);
}

#[test]
fn shared_arc_calibration_deduplicates_model_profile_across_512_spaces() {
    let geom = rope_geom(64, 4, 4, 4);
    let probes = make_probes("shared probe", 12);
    let refs: Vec<&str> = probes.iter().map(String::as_str).collect();
    let model_hash: u64 = 0x5348_4152_4544_4D4F;
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &refs, geom);
    let shared_art = calibrate_space_profile(model_hash, geom, &refs, 0xCAFE);

    let mut cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 64);
    let shared_rel = "models/shared_model.lmnkc";
    cache.write_shared_cache(shared_rel, &shared_art).unwrap();
    for idx in 0..512u32 {
        cache
            .register_slot(ExecutorSlotId(idx), shared_rel)
            .unwrap();
    }
    for idx in 0..64u32 {
        let _ = cache
            .ensure_loaded(SpaceId(idx), ExecutorSlotId(idx))
            .unwrap();
    }
    assert_eq!(
        (
            cache.shared_model_count(),
            cache.resident_count(),
            cache.gpu_vram_delta_bytes()
        ),
        (1, 64, GPU_VRAM_DELTA_BYTES)
    );

    let (s0, s63) = (
        cache.resident(ExecutorSlotId(0)).unwrap(),
        cache.resident(ExecutorSlotId(63)).unwrap(),
    );
    assert!(Arc::ptr_eq(s0.shared_artifact(), s63.shared_artifact()));
    assert!(Arc::ptr_eq(s0.shared_simhash(), s63.shared_simhash()));

    let model_ram = cache.shared_model_ram_bytes();
    assert!(model_ram < 1024 * 1024);
    assert!(cache.resident_ram_bytes() < (shared_art.estimated_ram_bytes() * 64) / 4);

    for idx in 64..512u32 {
        let _ = cache
            .ensure_loaded(SpaceId(idx), ExecutorSlotId(idx))
            .unwrap();
    }
    assert_eq!(
        (
            cache.shared_model_count(),
            cache.shared_model_ram_bytes(),
            cache.stats().shared_model_hits
        ),
        (1, model_ram, 511)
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

    let mut cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 4);
    cache
        .register_slot(ExecutorSlotId(0), "spaces/deep_root.lmnkc")
        .unwrap();
    cache.write_slot_cache(ExecutorSlotId(0), &art).unwrap();
    let mut rt = PagedLlmRuntime::new(dr, cache);

    // 1. Sidecar space (`SpaceId(1)`, `executor_slot = None`) consults Timeless with 0 disk loads.
    let mut sidecar_in = KernelInput::empty();
    sidecar_in.scope = ScopeFrame::new(1 << 1, 0b11, 0);
    sidecar_in.observations[0] = PortObservation {
        locality_sig: 0x5566_7788,
        lacuna_code: LACUNA_CODE_INTERIOR,
        policy_tag: POLICY_TAG_PINNED_GUARD,
        confidence_q7: Q7_MAX,
        ..PortObservation::unobserved()
    };
    sidecar_in.observations[1] = PortObservation {
        locality_sig: 0x1234_5678,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        policy_tag: POLICY_TAG_UNTRUSTED_IN,
        conflict_q7: 48,
        confidence_q7: 96,
        ..PortObservation::unobserved()
    };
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
    deep_in.scope = ScopeFrame::new(1 << 1, (1 << 0) | (1 << 1) | (1 << 4), 0);
    deep_in.observations[0] = sidecar_in.observations[0];
    deep_in.observations[0].locality_sig = 0x1122_3344;
    deep_in.observations[1] = PortObservation {
        locality_sig: 0x1122_3344,
        lacuna_code: LACUNA_CODE_INTERIOR,
        policy_tag: POLICY_TAG_UNTRUSTED_IN,
        confidence_q7: 100,
        ..PortObservation::unobserved()
    };
    deep_in.observations[4] = PortObservation {
        locality_sig: 0x1122_3344,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        restrict_mask: RESTRICT_EPHEMERAL,
        confidence_q7: 80,
        ..PortObservation::unobserved()
    };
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
    let mut cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 4);
    cache
        .register_slot(ExecutorSlotId(0), "spaces/dialogue.lmnkc")
        .unwrap();
    cache.write_slot_cache(ExecutorSlotId(0), &art).unwrap();
    let mut rt = PagedLlmRuntime::new(eph_rt(&bp, 4, d60, t0), cache);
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
fn process_llm_turn_prunes_decayed_ram_memory_before_recall_and_broker_quarantines_broken_cache() {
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
    let shared_slots = Arc::new(MemorySlotStore::new());
    let mut cache = LlmSlotCache::new(
        Box::new(Arc::clone(&shared_slots)),
        fp,
        SlotMatchConfig::default(),
        2,
    );
    cache
        .register_slot(ExecutorSlotId(0), "caches/root.lmnkc")
        .unwrap();
    cache.write_slot_cache(ExecutorSlotId(0), &art).unwrap();
    let mut rt = PagedLlmRuntime::new(eph_rt(&bp, 2, d60, origin), cache);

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

    let mut b_cache = LlmSlotCache::new(
        Box::new(Arc::clone(&shared_slots)),
        fp,
        SlotMatchConfig::default(),
        2,
    );
    b_cache
        .register_slot(ExecutorSlotId(0), "caches/root.lmnkc")
        .unwrap();
    let _ = b_cache
        .ensure_loaded(SpaceId(0), ExecutorSlotId(0))
        .unwrap();
    let mut dom = LlmBrokerClient::new(ClientId(1), SpaceId(0), 1, false, &mut b_cache);
    assert!(dom.suspend_client() && dom.is_suspended());
    assert_eq!(
        (dom.current_tier(), dom.queued_restore_count()),
        (OffloadTier::Tier2, 1)
    );

    shared_slots
        .write_confined_slot_atomic("caches/root.lmnkc", b"CORRUPTED_LMNKC", false)
        .unwrap();
    let mut broker = ResourceBroker::new(broker_policy(40, 80, 1, 2, 2)).unwrap();
    let (obs, axis0) = (ObserverIndex::new(2, 2), AxisId::new(0).unwrap());
    let mut domains = [dom];
    for tick in 0..6u32 {
        assert!(
            btick(&mut broker, axis0, 120, &mut domains, &obs, tick + 1)
                .actions
                .is_empty()
        );
    }
    assert_eq!(
        (
            domains[0].queued_restore_count(),
            domains[0].quarantined_restore_count()
        ),
        (0, 1)
    );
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
        .write_confined_slot_atomic("caches/child_corrupt.lmnkc", b"CORRUPTED", false)
        .unwrap();
    let fail_in = llm_turn("failing turn", novel_q, false, false, false);
    let _ = rt
        .process_llm_turn(SpaceId(0), &fail_in, origin.saturating_add_sec(21 * 86_400))
        .unwrap_err();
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
fn broker_client_quarantined_suspend_must_not_spurious_wake_after_tick_7() {
    let (_, fp, art) = setup_profile(0x5048_414E_544F_4D01, "phantom probe", 8, 0xFACE);
    let slots = Arc::new(MemorySlotStore::new());
    let mut cache = LlmSlotCache::new(
        Box::new(Arc::clone(&slots)),
        fp,
        SlotMatchConfig::default(),
        4,
    );
    cache
        .register_slot(ExecutorSlotId(0), "slots/s0.lmnkc")
        .unwrap();
    cache.write_slot_cache(ExecutorSlotId(0), &art).unwrap();
    let _ = cache.ensure_loaded(SpaceId(0), ExecutorSlotId(0)).unwrap();

    let axis0 = AxisId::new(0).unwrap();
    let mut dom = LlmBrokerClient::new(ClientId(1), SpaceId(0), axis0.bit(), false, &mut cache);
    assert!(
        dom.suspend_client()
            && dom.is_suspended()
            && dom.current_tier() == OffloadTier::Tier2
            && dom.queued_restore_count() == 1
    );
    slots
        .write_confined_slot_atomic("slots/s0.lmnkc", b"CORRUPTED_LMNKC", false)
        .unwrap();

    let mut broker = ResourceBroker::new(broker_policy(40, 80, 1, 2, 2)).unwrap();
    let obs = ObserverIndex::new(4, 4);
    let mut domains = [dom];

    for tick in 1..=6u32 {
        assert!(
            btick(&mut broker, axis0, 120, &mut domains, &obs, tick)
                .actions
                .is_empty()
        );
    }
    assert_eq!(domains[0].queued_restore_count(), 0);
    assert_eq!(domains[0].quarantined_restore_count(), 1);
    assert!(domains[0].is_suspended());

    for tick in 7..=20u32 {
        let dec = btick(&mut broker, axis0, 120, &mut domains, &obs, tick);
        assert!(dec.actions.is_empty() && domains[0].is_suspended());
        assert_eq!(domains[0].current_tier(), OffloadTier::Tier2);
    }
}

#[test]
fn paged_llm_runtime_arbitrates_llm_broker_client_via_recency_view_without_borrow_conflict() {
    let geom = rope_geom(16, 4, 2, 4);
    let probes = make_probes("direct broker probe", 8);
    let refs: Vec<&str> = probes.iter().map(String::as_str).collect();
    let model_hash: u64 = 0x51A7_000D;
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &refs, geom);
    let art = calibrate_space_profile(model_hash, geom, &refs, 0x000D);

    let mk = |name: &str, parent: Option<(usize, u8)>, slot: u32, sig: u32| {
        let topo = if parent.is_none() {
            build_hub_topology()
        } else {
            build_leaf_topology()
        };
        let mut s = llm_space(name, parent, topo, Some(slot), false, None);
        s.locality_sig_hint = sig;
        s
    };
    let bp = bp_only(vec![
        mk("focus_space", None, 0, 0x1111_0001),
        mk("stale_space", Some((0, 1)), 1, 0x2222_0002),
        mk("recent_space", Some((0, 2)), 2, 0x3333_0003),
    ]);
    let origin = WallClockSec::new(1_760_000_000);
    let host_rt = eph_rt(&bp, 8, DecayUnitSec::DISABLED, origin)
        .with_broker_policy(broker_policy(32, 64, 1, 4, 1))
        .unwrap();
    let mut cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 8);
    for slot in 0..3u32 {
        let sid = ExecutorSlotId(slot);
        cache.register_slot(sid, format!("s{slot}.lmnkc")).unwrap();
        cache.write_slot_cache(sid, &art).unwrap();
    }
    let mut paged = PagedLlmRuntime::new(host_rt, cache);

    for (sid, sig, dt) in [
        (1u32, 0x2222_0002, 1u64),
        (2, 0x3333_0003, 2),
        (0, 0x1111_0001, 3),
    ] {
        let mut inp = KernelInput::empty();
        inp.scope = ScopeFrame::new(0b01, 0b01, 0);
        inp.observations[0] = PortObservation {
            locality_sig: sig,
            lacuna_code: LACUNA_CODE_INTERIOR,
            confidence_q7: 100,
            ..PortObservation::unobserved()
        };
        let _ = pstep(
            &mut paged,
            (sid, 1),
            &inp,
            sig,
            origin.saturating_add_sec(dt),
        )
        .unwrap();
    }
    let _ = paged
        .llm_cache_mut()
        .ensure_loaded(SpaceId(1), ExecutorSlotId(1))
        .unwrap();
    paged
        .llm_cache_mut()
        .set_focus_floor(Some(ExecutorSlotId(0)), None);

    let axis0 = AxisId::new(0).unwrap();
    let decision = {
        let (runtime, llm_cache) = paged.parts_mut();
        let mut domains = [LlmBrokerClient::new(
            ClientId(7),
            SpaceId(0),
            axis0.bit(),
            false,
            llm_cache,
        )];
        runtime.arbitrate_resources(&[AxisReading::new(axis0, 8, false)], &mut domains)
    };
    let evicted = matches!(
        decision.actions.as_slice(),
        [BrokerAction::EvictedElasticSlot { axis, client_id: ClientId(7), .. }] if *axis == axis0
    );
    assert!(evicted && !paged.llm_cache().is_resident(ExecutorSlotId(1)));
    assert!(paged.llm_cache().is_resident(ExecutorSlotId(2)));
    assert!(paged.llm_cache().is_resident(ExecutorSlotId(0)));
    assert_eq!(paged.public_whole_view().tightest_axis(), Some(axis0));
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
    nom_in.scope = ScopeFrame::new(0b01, 0b01, 0);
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
        (inp.vram_load_q15, inp.latency_load_q15) = (4_096, 4_096);
        let t = origin.saturating_add_sec(dt);
        let (op, ou) = (sc(&mut sc_p, sid, &inp, t), sc(&mut sc_u, sid, &inp, t));
        if dt == 3 {
            observed_cold_eviction = sc_p.runtime().resident_state(SpaceId(0), loc).is_none()
                && sc_u.runtime().resident_state(SpaceId(0), loc).is_some();
        }
        assert_eq!(
            (op.locality_sig, op.step_outcome.pulse, op.contour),
            (ou.locality_sig, ou.step_outcome.pulse, ou.contour)
        );
        assert_eq!(op.action_clearance_granted, ou.action_clearance_granted);
        assert_eq!(op.commit_clearance_granted, ou.commit_clearance_granted);
        assert_eq!(
            (op.egress_blocked, op.trace_deposited),
            (ou.egress_blocked, ou.trace_deposited)
        );
        fn mem_key(o: &liminika_llm::PagedLlmSidecarOutcome) -> Option<(u32, bool, &str)> {
            o.recalled_memory
                .as_ref()
                .map(|e| (e.locality_sig, e.is_secret, e.text.as_str()))
        }
        assert_eq!(mem_key(&op), mem_key(&ou));
        assert_eq!(
            (op.resident_llm_slots, op.gpu_vram_delta_bytes),
            (0, GPU_VRAM_DELTA_BYTES)
        );
        assert_eq!(
            (
                sc_p.llm_cache().stats().disk_loads,
                sc_p.llm_cache().resident_ram_bytes()
            ),
            (0, 0)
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
    let mut world_a = PagedLlmRuntime::new_sidecar(eph_rt(&bp_p, 8, d60, origin));
    let mut world_b = PagedLlmRuntime::new_sidecar(eph_rt(&bp_p, 8, d60, origin));
    for k in 0..3u64 {
        let mut ci = sidecar_in(
            &format!("CONFIDENTIAL_CONFINED_ENTRY_{k}"),
            None,
            Lacuna::Exterior,
            (0, 96),
            (true, false),
        );
        (ci.guard_excess_q7, ci.vram_load_q15, ci.latency_load_q15) = (20, 4_096, 4_096);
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
    assert_eq!(va.effective_macro_epoch(), vb.effective_macro_epoch());
    assert_eq!(va.warm_pool_stats(), vb.warm_pool_stats());
    assert_eq!(va.scope(), TelemetryScope::PublicOnly);
    assert!(va.space_pulse(SpaceId(3)).is_none() && vb.space_pulse(SpaceId(3)).is_none());
    assert_eq!(
        va.render_live_mermaid(MapFilter::All),
        vb.render_live_mermaid(MapFilter::All)
    );

    // (d) `process_llm_turn` stays fail-closed while `process_sidecar_turn` succeeds with 0 loads.
    let mut mixed = PagedLlmRuntime::new_sidecar(eph_rt(&make_bp(true), 8, d60, origin));
    let mut req_turn = llm_turn("requires calibration", vec![0.1; 16], false, false, false);
    (req_turn.vram_load_q15, req_turn.latency_load_q15) = (0, 0);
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
}

#[test]
fn runtime_error_variants_are_sanitized_and_exercised() {
    let geom = rope_geom(8, 4, 2, 2);
    let fp = CalibrationFingerprint::new(0x1111, [0u8; 32], &["alpha"], geom);
    let mut cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 4);

    assert!(matches!(
        cache.register_slot(ExecutorSlotId(1), "slot_one.txt"),
        Err(LlmRuntimeError::InvalidCacheExtension)
    ));
    cache
        .register_slot(ExecutorSlotId(2), "missing_slot.lmnkc")
        .unwrap();
    let io_err = cache
        .ensure_loaded(SpaceId(0), ExecutorSlotId(2))
        .unwrap_err();
    assert!(
        matches!(io_err, LlmRuntimeError::Io { .. })
            && !io_err.to_string().contains("missing_slot.lmnkc")
    );

    let origin = WallClockSec::new(1_770_000_000);
    let mut sp = llm_space("root", None, build_leaf_topology(), None, false, None);
    sp.locality_sig_hint = space_sig(0);
    let mut rt = PagedLlmRuntime::new_sidecar(eph_rt(
        &bp_only(vec![sp]),
        4,
        DecayUnitSec::DISABLED,
        origin,
    ));
    let hi = sidecar_in("hello", None, Lacuna::Interior, (0, 0), (false, false));
    assert!(matches!(
        rt.process_sidecar_turn(SpaceId(99), &hi, origin),
        Err(LlmRuntimeError::Runtime(_))
    ));

    let probes_8 = ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7"];
    let mut bad_art = calibrate_space_profile(0x1111, geom, &probes_8, 1);
    let dim = bad_art.fingerprint.activation_dim as usize;
    bad_art.simhash_projection = SimHashProjection::ContinuousOrthogonal {
        axes: vec![vec![0.0_f32; dim]; SIMHASH_BITS],
    };
    let mut bad_cache = LlmSlotCache::in_memory(bad_art.fingerprint, SlotMatchConfig::default(), 4);
    bad_cache
        .register_slot(ExecutorSlotId(9), "degenerate.lmnkc")
        .unwrap();
    bad_cache
        .write_slot_cache(ExecutorSlotId(9), &bad_art)
        .unwrap();
    let scf = bad_cache
        .ensure_loaded(SpaceId(0), ExecutorSlotId(9))
        .unwrap_err();
    assert!(
        matches!(
            scf,
            LlmRuntimeError::SlotConstructionFailed(ExecutorSlotId(9))
        ) && scf.to_string().contains('9')
    );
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
    (inp.anchor_sig, inp.vram_load_q15, inp.latency_load_q15) = (Some(0x1111_2222), 0, 0);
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
    c_in.scope = ScopeFrame::new(0b11, 0b11, 0);
    for obs in c_in.observations.iter_mut().take(2) {
        *obs = PortObservation {
            locality_sig: 0x5566_7788,
            lacuna_code: LACUNA_CODE_EXTERIOR,
            conflict_q7: 64,
            confidence_q7: Q7_MAX,
            ..PortObservation::unobserved()
        };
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
