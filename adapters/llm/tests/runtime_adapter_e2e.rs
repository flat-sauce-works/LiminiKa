// name: adapters/llm/tests/runtime_adapter_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-CPU deterministic integration tests proving `ExecutorSlotId <-> LlmSlot` lifecycle
//! synchronization across single-SSOT `Runtime` (`liminika-runtime`) and `LlmSlotCache`
//! (`liminika-llm`):
//! 1. Multi-space on-demand paging (`32` spaces, `lru_cap = 4`) keeps RAM-resident `LlmSlot`s
//!    strictly `<= lru_cap` with synchronous eviction on page-out and `0 B` GPU VRAM delta.
//! 2. Evicted spaces reload from SSD `.lmnkc` with zero accuracy degradation (bit-exact
//!    `CalibrationProfile`, identical `AlignedRademacher` SimHash bits, identical turn features).
//! 3. Replacing a `.lmnkc` on disk with an artifact calibrated for a different model hash fails closed
//!    with `CalibrationError::FingerprintMismatch`.
//! 4. Single-SSOT `Runtime` integration: `.lmnkc`-free sidecar `LlmContourDirective`,
//!    on-demand `Timeless` consultation, clearance-gated `DeepRopeSteerer`, and live Mermaid maps.

use std::sync::Arc;

use liminika_core::compute_crc32_ieee;
use liminika_kernel::{
    KernelInput, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE,
    PORT_ROLE_TEMPORAL, PORT_ROLE_TIMELESS, PortSpec, SpaceTopology, StepBudget,
    TOPOLOGY_FLAG_ALLOW_BYPASS, TOPOLOGY_FLAG_TIMELESS,
};
use liminika_liminal::{
    AgeEpochs, BoundaryPulse, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LogicalEpoch, MAX_PORTS,
    POLICY_TAG_PINNED_GUARD, POLICY_TAG_UNTRUSTED_IN, PolicyTag, PortObservation, Q7_MAX,
    RESTRICT_PINNED, ScopeFrame, TagClause, TemporalKind, TensionKind,
};
use liminika_llm::{
    CalibrationConfig, CalibrationError, CalibrationFingerprint, CalibrationProfile,
    GPU_VRAM_DELTA_BYTES, LANE_GUARD_CONTAIN, LANE_MEMORY_STEER, LANE_NOMINAL_PASS,
    LlmBrokerClient, LlmRuntimeError, LlmSlotCache, LlmTurnInput, PagedLlmRuntime, RopeGeometry,
    RopeLayout, SidecarTurnInput, SlotMatchConfig, build_confined_llm_topology,
    build_public_llm_topology, calibrate_from_probes, sidecar_text_locality_sig,
};
use liminika_projection::{RademacherSimHash, SigMatchPolicy, SimHashMode};
use liminika_runtime::{
    AbsenceClockMode, AxisId, AxisReading, AxisTelemetrySource, BrokerAction, BrokerClient,
    BrokerPolicy, ClientId, CounterNonceSource, CrossBoundaryLinkBlueprint, CryptoError,
    DecayUnitSec, ExecutorSlotId, GraphBlueprint, HashAlgorithm, HoldTicks, IntegrityPolicy,
    MapFilter, MemorySlotStore, NoopStateStore, ObserverChannel, ObserverIndex, OffloadTier,
    PageLocator, PersistenceMode, RawSlotStore, ResourceBroker, Runtime, SealedSlotPipeline,
    SignatureVerifier, SlotKek, SlotKeyRing, SpaceBlueprint, SpaceId, StateSealCipher, StepRequest,
    TelemetryScope, WallClockSec, default_runtime_bounds, default_runtime_residual, scrub_bytes,
};

#[derive(Clone, Copy)]
struct TestStubCrypto;

impl TestStubCrypto {
    fn tag(key: &[u8; 32], nonce: &[u8; 24], aad: &[u8], ct: &[u8]) -> [u8; 16] {
        let mut acc = Vec::with_capacity(64 + aad.len() + ct.len());
        acc.extend_from_slice(key);
        acc.extend_from_slice(nonce);
        acc.extend_from_slice(&(aad.len() as u64).to_le_bytes());
        acc.extend_from_slice(aad);
        acc.extend_from_slice(&(ct.len() as u64).to_le_bytes());
        acc.extend_from_slice(ct);
        let mut out = [0u8; 16];
        for i in 0..4usize {
            acc.push(i as u8);
            out[i * 4..(i + 1) * 4].copy_from_slice(&compute_crc32_ieee(&acc).to_le_bytes());
        }
        out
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
        let mut out = [0u8; 32];
        for i in 0..8usize {
            acc.push(i as u8);
            let crc = compute_crc32_ieee(&acc);
            out[i * 4..(i + 1) * 4].copy_from_slice(&crc.to_le_bytes());
        }
        out
    }

    fn seal_aead_in_place(
        &self,
        key: &[u8; 32],
        nonce: &[u8; 24],
        aad: &[u8],
        buffer: &mut [u8],
    ) -> Result<[u8; 16], CryptoError> {
        Self::keystream(key, nonce, buffer);
        Ok(Self::tag(key, nonce, aad, buffer))
    }

    fn open_aead_in_place(
        &self,
        key: &[u8; 32],
        nonce: &[u8; 24],
        aad: &[u8],
        buffer: &mut [u8],
        tag: &[u8; 16],
    ) -> Result<(), CryptoError> {
        if Self::tag(key, nonce, aad, buffer) != *tag {
            scrub_bytes(buffer);
            return Err(CryptoError::AeadAuthFailed);
        }
        Self::keystream(key, nonce, buffer);
        Ok(())
    }
}

impl SignatureVerifier for TestStubCrypto {
    fn validate_public_key(
        &self,
        scheme: liminika_runtime::SigScheme,
        pubkey: &[u8],
    ) -> Result<(), CryptoError> {
        if scheme != liminika_runtime::SigScheme::Ed25519
            || pubkey.len() != 32
            || pubkey.iter().all(|&b| b == 0)
        {
            return Err(CryptoError::InvalidKey);
        }
        Ok(())
    }

    fn verify_strict(
        &self,
        _scheme: liminika_runtime::SigScheme,
        _pubkey: &[u8],
        _message: &[u8],
        _signature: &[u8],
    ) -> Result<(), CryptoError> {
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

fn build_hub_topology() -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = MAX_PORTS as u8;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    for port in topo.ports.iter_mut().take(MAX_PORTS).skip(1) {
        *port = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE);
    }
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(topo.valid_port_mask, 1, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn build_leaf_topology() -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 2;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(topo.valid_port_mask, 1, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

/// Deterministic 32-bit signature with distinct bytes per space index (no band collisions).
fn space_sig(space_idx: u32) -> u32 {
    let b0 = (space_idx.wrapping_mul(17) + 1) & 0xFF;
    let b1 = (space_idx.wrapping_mul(31) + 7) & 0xFF;
    let b2 = (space_idx.wrapping_mul(53) + 13) & 0xFF;
    let b3 = (space_idx.wrapping_mul(71) + 29) & 0xFF;
    (b3 << 24) | (b2 << 16) | (b1 << 8) | b0
}

fn synthetic_probes(dim: usize, space_seed: u64) -> Vec<Vec<Vec<f32>>> {
    let num_layers = 4usize;
    let num_probes = 12usize;
    let mut per_layer = Vec::with_capacity(num_layers);
    for layer in 0..num_layers {
        let mut layer_probes = Vec::with_capacity(num_probes);
        for probe in 0..num_probes {
            let mut v = Vec::with_capacity(dim);
            let mut state = space_seed
                ^ ((layer as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((probe as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            for d in 0..dim {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let unit = (((state >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                // Add a small deterministic per-space directional bias so each space has a unique
                // CalibrationProfile while staying well-conditioned for PCA and SimHash.
                let bias = if d % 4 == ((space_seed as usize) % 4) {
                    0.35
                } else {
                    0.0
                };
                v.push(unit + bias);
            }
            layer_probes.push(v);
        }
        per_layer.push(layer_probes);
    }
    per_layer
}

fn calibrate_space_profile(
    model_hash: u64,
    geom: RopeGeometry,
    probe_texts: &[&str],
    space_seed: u64,
) -> CalibrationProfile {
    let dim = geom.q_rot_len();
    let per_layer = synthetic_probes(dim, space_seed);
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], probe_texts, geom);
    let cfg = CalibrationConfig {
        cka_target_layers: 2,
        prior_rank: 2,
        steer_max_rad: 0.25,
        sig_policy: SigMatchPolicy::HAMMING_32,
        simhash_mode: SimHashMode::AlignedRademacher,
    };
    calibrate_from_probes(&per_layer, probe_texts, fp, geom, cfg)
        .expect("deterministic synthetic calibration must succeed")
}

fn build_32_space_blueprint() -> GraphBlueprint {
    // 1 root -> 4 branch hubs (ports 1..=4) -> 27 leaf spaces (each branch holds up to 7 leaves),
    // totaling 1 + 4 + 27 = 32 spaces, every space bound to a unique ExecutorSlotId(idx).
    let mut spaces = Vec::with_capacity(32);
    let hub_topo = build_hub_topology();
    let leaf_topo = build_leaf_topology();
    let bounds = default_runtime_bounds();
    let residual = default_runtime_residual();

    spaces.push(SpaceBlueprint {
        name: "root_hub".to_string(),
        parents: Vec::new(),
        required_parent_mask: 0,
        role_flags: PORT_ROLE_ANCHOR,
        temporal_kind: liminika_liminal::TemporalKind::Temporal,
        is_local_only: false,
        locality_sig_hint: space_sig(0),
        space_tag: 0,
        topology: hub_topo,
        bound_specs: bounds,
        residual,
        page_locator: PageLocator {
            blueprint_rel: "multi32.lmnk".to_string(),
            state_rel: None,
        },
        executor_slot: Some(ExecutorSlotId(0)),
        absence_mode: Some(liminika_runtime::AbsenceClockMode::WallClockSec(
            DecayUnitSec::new(3600),
        )),
        root_domain: None,
    });

    // Indices 1..=4: 4 branch hubs attached to root ports 1..=4.
    for branch in 0..4usize {
        let idx = 1 + branch;
        spaces.push(SpaceBlueprint {
            name: format!("branch_{branch}"),
            parents: vec![liminika_runtime::ParentBinding {
                parent: 0,
                port: (branch + 1) as u8,
            }],
            required_parent_mask: 0,
            role_flags: PORT_ROLE_SUBSPACE,
            temporal_kind: liminika_liminal::TemporalKind::Temporal,
            is_local_only: false,
            locality_sig_hint: space_sig(idx as u32),
            space_tag: 0,
            topology: hub_topo,
            bound_specs: bounds,
            residual,
            page_locator: PageLocator {
                blueprint_rel: "multi32.lmnk".to_string(),
                state_rel: None,
            },
            executor_slot: Some(ExecutorSlotId(idx as u32)),
            absence_mode: Some(liminika_runtime::AbsenceClockMode::WallClockSec(
                DecayUnitSec::new(1800),
            )),
            root_domain: None,
        });
    }

    // Indices 5..=31: 27 leaves spread across branches 1..=4 (ports 1..=7).
    let mut next_idx = 5usize;
    for branch in 0..4usize {
        let parent_idx = 1 + branch;
        let leaves_in_branch = if branch < 3 { 7 } else { 6 };
        for slot in 1..=leaves_in_branch {
            spaces.push(SpaceBlueprint {
                name: format!("leaf_{next_idx}"),
                parents: vec![liminika_runtime::ParentBinding {
                    parent: parent_idx,
                    port: slot as u8,
                }],
                required_parent_mask: 0,
                role_flags: PORT_ROLE_TEMPORAL,
                temporal_kind: liminika_liminal::TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: space_sig(next_idx as u32),
                space_tag: 0,
                topology: leaf_topo,
                bound_specs: bounds,
                residual,
                page_locator: PageLocator {
                    blueprint_rel: "multi32.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: Some(ExecutorSlotId(next_idx as u32)),
                absence_mode: Some(liminika_runtime::AbsenceClockMode::ParentTurns(4)),
                root_domain: None,
            });
            next_idx += 1;
        }
    }
    assert_eq!(spaces.len(), 32);
    GraphBlueprint {
        spaces,
        cross_links: Vec::new(),
    }
}

fn nominal_kernel_input(query_sig: u32) -> KernelInput {
    let mut input = KernelInput::empty();
    input.observations[0] = PortObservation {
        locality_sig: query_sig,
        pressure_q15: 0,
        lacuna_code: LACUNA_CODE_INTERIOR,
        policy_tag: POLICY_TAG_PINNED_GUARD,
        restrict_mask: RESTRICT_PINNED,
        conflict_q7: 0,
        deficit_q7: 0,
        confidence_q7: 120,
        obs_flags: 0,
        age_epochs: AgeEpochs::ZERO,
        reserved: 0,
    };
    input.scope = ScopeFrame::new(1, 1, 0);
    input
}

#[test]
fn multi_space_lru_paging_preserves_exact_accuracy_zero_vram_and_fingerprint_guard() {
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 32,
        rotary_dim: 32,
        num_q_heads: 2,
        num_kv_heads: 2,
        num_layers: 4,
    };
    geom.validate().expect("valid geometry");
    let probe_texts = [
        "alpha neutral probe zero",
        "beta neutral probe one",
        "gamma neutral probe two",
        "delta neutral probe three",
        "epsilon neutral probe four",
        "zeta neutral probe five",
        "eta neutral probe six",
        "theta neutral probe seven",
        "iota neutral probe eight",
        "kappa neutral probe nine",
        "lambda neutral probe ten",
        "mu neutral probe eleven",
    ];
    let model_hash: u64 = 0x5048_4934_4D49_4E49;
    let expected_fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &probe_texts, geom);

    let blueprint = build_32_space_blueprint();
    let lru_cap = 4usize;

    let runtime = Runtime::new(
        &blueprint,
        Box::new(NoopStateStore::new()),
        lru_cap,
        DecayUnitSec::new(3600),
        WallClockSec::new(1_700_000_000),
    )
    .expect("build 32-space Runtime");
    let mut llm_cache = LlmSlotCache::in_memory(expected_fp, SlotMatchConfig::default(), lru_cap);

    // Calibrate and persist 32 distinct Calibration v2 `.lmnkc` files to confined SSD cache.
    let mut original_artifacts = Vec::with_capacity(32);
    for idx in 0..32u32 {
        let slot = ExecutorSlotId(idx);
        let rel = format!("spaces/slot_{idx:02}.lmnkc");
        llm_cache.register_slot(slot, rel).expect("register slot");
        let art = calibrate_space_profile(model_hash, geom, &probe_texts, 0x1000 + u64::from(idx));
        llm_cache
            .write_slot_cache(slot, &art)
            .expect("write .lmnkc");
        original_artifacts.push(art);
    }

    // Before stepping, 0 slots are resident in CPU RAM and 0 B GPU VRAM is consumed.
    assert_eq!(llm_cache.resident_count(), 0);
    assert_eq!(llm_cache.gpu_vram_delta_bytes(), GPU_VRAM_DELTA_BYTES);

    let mut runtime = PagedLlmRuntime::new(runtime, llm_cache);
    let telemetry = NominalTelemetry;

    // 1. Touch first target space (leaf 5 under branch 1) and record baseline LLM turn output.
    let target_space = SpaceId(5);
    let target_slot = ExecutorSlotId(5);
    let query_vec: Vec<f32> = (0..geom.q_rot_len())
        .map(|i| ((i as f32) * 0.13).sin())
        .collect();
    let turn_input = LlmTurnInput {
        prompt_text: "verify deterministic cache recall".to_string(),
        pooled_q: query_vec.clone(),
        vram_load_q15: 4_096,
        latency_load_q15: 4_096,
        reads_secret: false,
        requests_egress: false,
        external_fault: false,
    };

    let mut budget = StepBudget::new(4);
    let init_step = runtime
        .step_space(StepRequest {
            focus_id: target_space,
            base_input: &nominal_kernel_input(space_sig(5)),
            query_sig: space_sig(5),
            telemetry: &telemetry,
            hop_budget: &mut budget,
            now_unix_sec: WallClockSec::new(1_700_000_000),
        })
        .expect("initial step on leaf 5");
    assert_eq!(init_step.gpu_vram_delta_bytes, 0);
    assert!(init_step.contour.nominal_bypass);
    assert!(init_step.steered.is_none());
    assert!(runtime.llm_cache().is_resident(target_slot));

    let baseline_sig = runtime
        .llm_cache()
        .resident(target_slot)
        .unwrap()
        .simhash()
        .encode(&query_vec);
    let baseline_residual = runtime
        .llm_cache()
        .resident(target_slot)
        .unwrap()
        .base_prior()
        .residualize(&query_vec);
    let baseline_outcome = runtime
        .process_llm_turn(target_space, &turn_input, WallClockSec::new(1_700_000_001))
        .expect("baseline LLM turn");

    // 2. Sweep across all 32 spaces via Runtime; verify strict LRU cap and 0 B VRAM growth.
    for idx in 0..32u32 {
        let sid = SpaceId(idx);
        let qsig = space_sig(idx);
        let mut hop_budget = StepBudget::new(3);
        let step = runtime
            .step_space(StepRequest {
                focus_id: sid,
                base_input: &nominal_kernel_input(qsig),
                query_sig: qsig,
                telemetry: &telemetry,
                hop_budget: &mut hop_budget,
                now_unix_sec: WallClockSec::new(1_700_000_100 + u64::from(idx)),
            })
            .expect("paged step must succeed");

        assert!(
            step.resident_spaces <= lru_cap,
            "runtime exceeded lru_cap ({} > {lru_cap})",
            step.resident_spaces
        );
        assert!(
            step.resident_llm_slots <= lru_cap,
            "LlmSlotCache exceeded lru_cap ({} > {lru_cap})",
            step.resident_llm_slots
        );
        assert_eq!(step.gpu_vram_delta_bytes, 0);
        assert!(step.resident_llm_ram_bytes > 0);
    }

    let mid_stats = runtime.llm_cache().stats();
    assert!(
        mid_stats.peak_resident_slots <= lru_cap,
        "peak resident slots {} exceeded cap {lru_cap}",
        mid_stats.peak_resident_slots
    );
    assert!(
        mid_stats.ram_evictions >= 24,
        "expected >= 24 RAM evictions across 32 spaces, got {}",
        mid_stats.ram_evictions
    );
    assert!(
        !runtime.llm_cache().is_resident(target_slot),
        "target_slot 5 should have been evicted from RAM after sweeping spaces 6..31"
    );

    // 3. Re-expand evicted target_space (leaf 5) from SSD `.lmnkc` -> verify bit-exact accuracy.
    let mut reload_budget = StepBudget::new(3);
    let reloaded_step = runtime
        .step_space(StepRequest {
            focus_id: target_space,
            base_input: &nominal_kernel_input(space_sig(5)),
            query_sig: space_sig(5),
            telemetry: &telemetry,
            hop_budget: &mut reload_budget,
            now_unix_sec: WallClockSec::new(1_700_000_500),
        })
        .expect("re-expand leaf 5 from SSD .lmnkc");
    assert_eq!(reloaded_step.gpu_vram_delta_bytes, 0);
    assert!(runtime.llm_cache().is_resident(target_slot));

    let reloaded_slot = runtime.llm_cache().resident(target_slot).unwrap();
    assert_eq!(
        reloaded_slot.artifact(),
        &original_artifacts[5],
        "reloaded CalibrationProfile must be bit-identical to original"
    );
    assert_eq!(
        reloaded_slot.simhash().encode(&query_vec),
        baseline_sig,
        "AlignedRademacher SimHash bits must be identical after SSD reload"
    );
    assert_eq!(
        reloaded_slot.base_prior().residualize(&query_vec),
        baseline_residual,
        "BasePriorProfile residualization must be bit-identical after SSD reload"
    );

    let reloaded_outcome = runtime
        .process_llm_turn(target_space, &turn_input, WallClockSec::new(1_700_000_501))
        .expect("reloaded LLM turn");
    assert_eq!(reloaded_outcome.input_lacuna, baseline_outcome.input_lacuna);
    assert_eq!(reloaded_outcome.locality_sig, baseline_outcome.locality_sig);
    assert_eq!(
        reloaded_outcome.residual_ratio.to_bits(),
        baseline_outcome.residual_ratio.to_bits()
    );
    assert_eq!(
        reloaded_outcome.neutral_coherence.to_bits(),
        baseline_outcome.neutral_coherence.to_bits()
    );

    // 4. FingerprintMismatch fail-closed barrier: overwrite slot 10 `.lmnkc` with a foreign model.
    let foreign_slot = ExecutorSlotId(10);
    let foreign_space = SpaceId(10);
    assert!(!runtime.llm_cache().is_resident(foreign_slot));
    let foreign_artifact = calibrate_space_profile(
        model_hash ^ 0xDEAD_BEEF_CAFE_BABE,
        geom,
        &probe_texts,
        0x100A,
    );
    runtime
        .llm_cache()
        .write_slot_cache(foreign_slot, &foreign_artifact)
        .expect("write foreign model .lmnkc");

    let mut bad_budget = StepBudget::new(3);
    let err = runtime
        .step_space(StepRequest {
            focus_id: foreign_space,
            base_input: &nominal_kernel_input(space_sig(10)),
            query_sig: space_sig(10),
            telemetry: &telemetry,
            hop_budget: &mut bad_budget,
            now_unix_sec: WallClockSec::new(1_700_000_600),
        })
        .expect_err("foreign model .lmnkc must fail closed");

    match err {
        LlmRuntimeError::Calibration {
            slot,
            error: CalibrationError::FingerprintMismatch,
        } => {
            assert_eq!(slot, foreign_slot);
        }
        other => panic!("expected CalibrationError::FingerprintMismatch, got: {other:?}"),
    }
    assert_eq!(runtime.llm_cache().stats().fingerprint_rejections, 1);
    assert!(!runtime.llm_cache().is_resident(foreign_slot));
    assert!(
        !runtime
            .whole_view(liminika_runtime::TelemetryScope::LocalInclusive)
            .resident_executor_slots()
            .unwrap()
            .contains(&foreign_slot),
        "PageManager must not keep foreign space resident after slot hook FingerprintMismatch"
    );
}

#[test]
fn multihop_recursive_unfold_synchronizes_eviction_before_activation() {
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 32,
        rotary_dim: 32,
        num_q_heads: 2,
        num_kv_heads: 2,
        num_layers: 4,
    };
    geom.validate().expect("valid geometry");
    let probe_texts = [
        "probe zero alpha",
        "probe one beta",
        "probe two gamma",
        "probe three delta",
        "probe four epsilon",
        "probe five zeta",
        "probe six eta",
        "probe seven theta",
        "probe eight iota",
        "probe nine kappa",
        "probe ten lambda",
        "probe eleven mu",
    ];
    let model_hash: u64 = 0x4D49_4E49_5354_5241;
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &probe_texts, geom);

    // Construct a 3-level hierarchy where every branch and its leaves share 2 resonant bands
    // with `branch_query`, so stepping `SpaceId(0)` unfolds branch -> leaf recursively across
    // multiple branches while `lru_cap = 3` forces synchronous evictions mid-turn.
    let mut bp = build_32_space_blueprint();
    let shared_b0_b1 = 0x7777_AA55u32;
    let shared_b2_b3 = 0x8888_CC33u32;
    bp.spaces[1].locality_sig_hint = 0x1111_0000 | (shared_b0_b1 & 0xFFFF);
    bp.spaces[5].locality_sig_hint = 0x2222_0000 | (shared_b0_b1 & 0xFFFF);
    bp.spaces[2].locality_sig_hint = 0x3333_0000 | (shared_b2_b3 & 0xFFFF);
    bp.spaces[12].locality_sig_hint = 0x4444_0000 | (shared_b2_b3 & 0xFFFF);

    let lru_cap = 3usize;
    let runtime = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        lru_cap,
        DecayUnitSec::new(3600),
        WallClockSec::new(1_700_010_000),
    )
    .expect("build Runtime");
    let mut llm_cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), lru_cap);
    for idx in 0..32u32 {
        let slot = ExecutorSlotId(idx);
        llm_cache
            .register_slot(slot, format!("mh/slot_{idx:02}.lmnkc"))
            .unwrap();
        let art = calibrate_space_profile(model_hash, geom, &probe_texts, 0x2000 + u64::from(idx));
        llm_cache.write_slot_cache(slot, &art).unwrap();
    }

    let mut runtime = PagedLlmRuntime::new(runtime, llm_cache);
    let telemetry = NominalTelemetry;

    // Turn 1: step root (SpaceId(0)) matching branch 1 + leaf 5 (2 hops).
    let mut budget1 = StepBudget::new(3);
    let out1 = runtime
        .step_space(StepRequest {
            focus_id: SpaceId(0),
            base_input: &nominal_kernel_input(shared_b0_b1),
            query_sig: shared_b0_b1,
            telemetry: &telemetry,
            hop_budget: &mut budget1,
            now_unix_sec: WallClockSec::new(1_700_010_000),
        })
        .expect("multihop turn 1");
    assert!(
        out1.step_outcome
            .unfolded_children
            .iter()
            .any(|c| c.child_id == SpaceId(5) && c.hop_depth == 2),
        "expected 2-hop unfold to leaf 5"
    );
    assert_eq!(out1.resident_spaces, 3);
    assert_eq!(out1.resident_llm_slots, 3);
    assert_eq!(out1.gpu_vram_delta_bytes, 0);

    // Turn 2: step root matching branch 2 + leaf 12 -> forces mid-turn eviction of branch 1/leaf 5.
    let mut budget2 = StepBudget::new(3);
    let out2 = runtime
        .step_space(StepRequest {
            focus_id: SpaceId(0),
            base_input: &nominal_kernel_input(shared_b2_b3),
            query_sig: shared_b2_b3,
            telemetry: &telemetry,
            hop_budget: &mut budget2,
            now_unix_sec: WallClockSec::new(1_700_010_010),
        })
        .expect("multihop turn 2");
    assert!(
        out2.step_outcome
            .unfolded_children
            .iter()
            .any(|c| c.child_id == SpaceId(12) && c.hop_depth == 2),
        "expected 2-hop unfold to leaf 12"
    );
    assert!(out2.step_outcome.evictions >= 2);
    assert_eq!(
        out2.step_outcome.evicted_slots.len(),
        out2.step_outcome.evictions
    );
    assert!(out2.resident_llm_slots <= lru_cap);
    assert!(runtime.llm_cache().stats().peak_resident_slots <= lru_cap);
    assert_eq!(out2.gpu_vram_delta_bytes, 0);
}

#[test]
fn shared_arc_calibration_deduplicates_model_profile_across_512_spaces() {
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 64,
        rotary_dim: 64,
        num_q_heads: 4,
        num_kv_heads: 4,
        num_layers: 4,
    };
    geom.validate().expect("valid geometry");
    let probe_texts = [
        "shared probe zero",
        "shared probe one",
        "shared probe two",
        "shared probe three",
        "shared probe four",
        "shared probe five",
        "shared probe six",
        "shared probe seven",
        "shared probe eight",
        "shared probe nine",
        "shared probe ten",
        "shared probe eleven",
    ];
    let model_hash: u64 = 0x5348_4152_4544_4D4F;
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &probe_texts, geom);
    let shared_art = calibrate_space_profile(model_hash, geom, &probe_texts, 0xCAFE);

    // Register 512 independent spaces all pointing at a single shared `.lmnkc` model artifact.
    let mut cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 64);
    let shared_rel = "models/shared_model.lmnkc";
    cache
        .write_shared_cache(shared_rel, &shared_art)
        .expect("write shared .lmnkc once");
    for idx in 0..512u32 {
        cache
            .register_slot(ExecutorSlotId(idx), shared_rel)
            .expect("register slot onto shared model cache");
    }

    // Load 64 simultaneous resident slots and verify strict Arc pointer sharing.
    for idx in 0..64u32 {
        let _ = cache
            .ensure_loaded(SpaceId(idx), ExecutorSlotId(idx))
            .expect("load slot");
    }
    assert_eq!(cache.shared_model_count(), 1);
    assert_eq!(cache.resident_count(), 64);
    assert_eq!(cache.gpu_vram_delta_bytes(), GPU_VRAM_DELTA_BYTES);

    let first_arc = Arc::clone(cache.resident(ExecutorSlotId(0)).unwrap().shared_artifact());
    let last_arc = Arc::clone(
        cache
            .resident(ExecutorSlotId(63))
            .unwrap()
            .shared_artifact(),
    );
    assert!(Arc::ptr_eq(&first_arc, &last_arc));
    assert!(Arc::ptr_eq(
        cache.resident(ExecutorSlotId(0)).unwrap().shared_simhash(),
        cache.resident(ExecutorSlotId(63)).unwrap().shared_simhash(),
    ));

    let model_ram = cache.shared_model_ram_bytes();
    let total_ram_64 = cache.resident_ram_bytes();
    let unshared_equivalent = shared_art.estimated_ram_bytes() * 64;
    assert!(model_ram < 1024 * 1024, "model profile must stay < 1 MiB");
    assert!(
        total_ram_64 < unshared_equivalent / 4,
        "Arc sharing must stay well below 64x duplication: total={total_ram_64} vs unshared={unshared_equivalent}"
    );

    // Sweep all 512 spaces: shared model count remains strictly 1 and RAM stays constant.
    for idx in 64..512u32 {
        let _ = cache
            .ensure_loaded(SpaceId(idx), ExecutorSlotId(idx))
            .expect("load cold space");
    }
    assert_eq!(cache.shared_model_count(), 1);
    assert_eq!(cache.shared_model_ram_bytes(), model_ram);
    assert_eq!(cache.stats().shared_model_hits, 511);
}

#[test]
fn byte_budget_lru_and_resource_broker_preserve_focus_floor_and_bit_exact_reload() {
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 32,
        rotary_dim: 32,
        num_q_heads: 2,
        num_kv_heads: 2,
        num_layers: 4,
    };
    geom.validate().expect("valid geometry");
    let probe_texts = [
        "broker probe zero",
        "broker probe one",
        "broker probe two",
        "broker probe three",
        "broker probe four",
        "broker probe five",
        "broker probe six",
        "broker probe seven",
        "broker probe eight",
        "broker probe nine",
        "broker probe ten",
        "broker probe eleven",
    ];
    let model_hash: u64 = 0x4252_4F4B_4552_3031;
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &probe_texts, geom);
    let art = calibrate_space_profile(model_hash, geom, &probe_texts, 0x7777);

    // Part A: Byte-budget LRU protects focus floor (primary + parent) while evicting unfocused.
    let mut cache_a = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 16);
    cache_a
        .write_shared_cache("models/shared.lmnkc", &art)
        .unwrap();
    for idx in 0..6u32 {
        cache_a
            .register_slot(ExecutorSlotId(idx), "models/shared.lmnkc")
            .unwrap();
    }
    cache_a.set_focus_floor(Some(ExecutorSlotId(0)), Some(ExecutorSlotId(1)));
    let _ = cache_a
        .ensure_loaded(SpaceId(0), ExecutorSlotId(0))
        .unwrap();
    let _ = cache_a
        .ensure_loaded(SpaceId(1), ExecutorSlotId(1))
        .unwrap();
    let one_slot_private = cache_a
        .resident(ExecutorSlotId(0))
        .unwrap()
        .private_ram_bytes();
    // Allow shared model + 3 private slots total (2 focus floor + 1 elastic).
    let tight_budget = cache_a.shared_model_ram_bytes() + one_slot_private * 3;
    cache_a.set_ram_byte_budget(tight_budget);

    for idx in 2..6u32 {
        let _ = cache_a
            .ensure_loaded(SpaceId(idx), ExecutorSlotId(idx))
            .unwrap();
        assert!(cache_a.resident_ram_bytes() <= tight_budget);
        assert!(
            cache_a.is_resident(ExecutorSlotId(0)) && cache_a.is_resident(ExecutorSlotId(1)),
            "focus floor (primary + parent) must never be evicted by soft byte budget"
        );
    }
    assert!(cache_a.stats().byte_budget_evictions >= 3);
    assert_eq!(cache_a.resident_count(), 3);

    // Edge case: sub-model byte budget (`1 B < shared_model_ram_bytes`) must never infinite-loop
    // and must keep the protected focus floor (primary + parent) strictly resident.
    cache_a.set_ram_byte_budget(1);
    let _ = cache_a
        .ensure_loaded(SpaceId(4), ExecutorSlotId(4))
        .unwrap();
    assert!(cache_a.is_resident(ExecutorSlotId(0)));
    assert!(cache_a.is_resident(ExecutorSlotId(1)));
    assert!(cache_a.is_resident(ExecutorSlotId(4)));
    cache_a.set_ram_byte_budget(tight_budget);

    // Part B: ResourceBroker arbitrates Focused Domain A vs Unfocused Domain B on Axis 0.
    let mut cache_b = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 16);
    cache_b
        .write_shared_cache("models/shared.lmnkc", &art)
        .unwrap();
    for idx in 10..14u32 {
        cache_b
            .register_slot(ExecutorSlotId(idx), "models/shared.lmnkc")
            .unwrap();
        let _ = cache_b
            .ensure_loaded(SpaceId(idx), ExecutorSlotId(idx))
            .unwrap();
    }
    // Capture baseline feature parity on Domain B slot 10 before broker eviction & reload.
    let query_vec: Vec<f32> = (0..geom.q_rot_len())
        .map(|i| ((i as f32) * 0.19).cos())
        .collect();
    let baseline_sig_b10 = cache_b
        .resident(ExecutorSlotId(10))
        .unwrap()
        .simhash()
        .encode(&query_vec);
    let baseline_res_b10 = cache_b
        .resident(ExecutorSlotId(10))
        .unwrap()
        .base_prior()
        .residualize(&query_vec);

    // Record observer recency so SpaceId(10) is oldest (largest Delta t) in Domain B.
    let mut observer = ObserverIndex::new(32, 16);
    let main_ch = ObserverChannel::new(0).unwrap();
    observer.record_observation(SpaceId(0), main_ch, LogicalEpoch::new(100));
    observer.record_observation(SpaceId(10), main_ch, LogicalEpoch::new(10));
    observer.record_observation(SpaceId(11), main_ch, LogicalEpoch::new(40));
    observer.record_observation(SpaceId(12), main_ch, LogicalEpoch::new(70));
    observer.record_observation(SpaceId(13), main_ch, LogicalEpoch::new(90));
    let now_epoch = LogicalEpoch::new(120);

    // Protect slot 13 as Domain B's internal floor while slots 10..=12 are elastic.
    cache_b.set_focus_floor(Some(ExecutorSlotId(13)), None);

    let axis0 = AxisId::new(0).unwrap();
    let policy = BrokerPolicy {
        pressure_enter_headroom_q7: 32,
        pressure_exit_headroom_q7: 80,
        evict_hold: HoldTicks::new(2),
        suspend_hold: HoldTicks::new(4),
        restore_hold: HoldTicks::new(2),
    };
    let mut broker = ResourceBroker::new(policy).expect("valid broker policy");

    let mut domains = [
        LlmBrokerClient::new(ClientId(1), SpaceId(0), axis0.bit(), true, &mut cache_a),
        LlmBrokerClient::new(ClientId(2), SpaceId(10), axis0.bit(), false, &mut cache_b),
    ];

    let high_pressure = [AxisReading::new(axis0, 16, false)];
    let nominal_reading = [AxisReading::new(axis0, 120, false)];

    // Tick 1: single pressure spike -> ignored by evict_hold = 2.
    let d1 = broker.arbitrate_tick(&high_pressure, &mut domains, &observer, now_epoch);
    assert!(d1.actions.is_empty());

    // Tick 2: sustained pressure -> evicts Domain B's single oldest slot (SpaceId(10), max Delta t).
    let d2 = broker.arbitrate_tick(&high_pressure, &mut domains, &observer, now_epoch);
    assert_eq!(d2.actions.len(), 1);
    assert!(matches!(
        d2.actions[0],
        BrokerAction::EvictedElasticSlot {
            axis,
            client_id: ClientId(2),
            ..
        } if axis == axis0
    ));
    assert!(!domains[1].cache().is_resident(ExecutorSlotId(10)));
    assert!(domains[1].cache().is_resident(ExecutorSlotId(11)));
    assert!(domains[0].cache().is_resident(ExecutorSlotId(0)));

    // Ticks 3..=4: evict remaining elastic slots 11 and 12 from Domain B in exact max Delta t order.
    let _ = broker.arbitrate_tick(&high_pressure, &mut domains, &observer, now_epoch);
    assert!(!domains[1].cache().is_resident(ExecutorSlotId(11)));
    let _ = broker.arbitrate_tick(&high_pressure, &mut domains, &observer, now_epoch);
    assert!(!domains[1].cache().is_resident(ExecutorSlotId(12)));
    assert!(domains[1].cache().is_resident(ExecutorSlotId(13)));

    // Sustained pressure until unfocused Domain B sleeps (Tier2) and focused Domain A reaches
    // FocusedFloorProtected while keeping its focus accuracy floor intact.
    let mut saw_b_sleep = false;
    let mut saw_a_floor_protected = false;
    for _ in 0..8 {
        if saw_b_sleep && saw_a_floor_protected {
            break;
        }
        let d = broker.arbitrate_tick(&high_pressure, &mut domains, &observer, now_epoch);
        if d.actions.iter().any(|a| {
            matches!(
                a,
                BrokerAction::SuspendClient {
                    axis,
                    client_id: ClientId(2),
                    ..
                } if *axis == axis0
            )
        }) {
            saw_b_sleep = true;
        }
        if d.actions.iter().any(|a| {
            matches!(
                a,
                BrokerAction::FocusedFloorProtected {
                    axis,
                    client_id: ClientId(1),
                    ..
                } if *axis == axis0
            )
        }) {
            saw_a_floor_protected = true;
        }
    }
    assert!(saw_b_sleep, "unfocused Domain B must enter Tier2 sleep");
    assert!(
        saw_a_floor_protected,
        "focused Domain A must emit FocusedFloorProtected rather than degrading accuracy"
    );
    assert_eq!(domains[1].current_tier(), OffloadTier::Tier2);
    assert_eq!(domains[1].cache().resident_count(), 0);
    assert_eq!(
        domains[1].cache().shared_model_count(),
        0,
        "Tier2 sleep must purge unused shared Arc<CalibrationProfile> entries"
    );
    assert_eq!(
        domains[1].cache().resident_ram_bytes(),
        0,
        "Tier2 sleep must release 100% of domain CPU RAM"
    );
    assert!(domains[0].cache().is_resident(ExecutorSlotId(0)));
    assert!(domains[0].cache().is_resident(ExecutorSlotId(1)));
    assert_eq!(
        domains[0].cache().gpu_vram_delta_bytes(),
        GPU_VRAM_DELTA_BYTES
    );

    // Sustained nominal -> gradual restoration wakes Domain B and reloads SSD `.lmnkc` bit-exact.
    for _ in 0..8 {
        let _ = broker.arbitrate_tick(&nominal_reading, &mut domains, &observer, now_epoch);
    }
    assert!(!domains[1].is_suspended());
    let reloaded_b10 = domains[1]
        .cache_mut()
        .ensure_loaded(SpaceId(10), ExecutorSlotId(10))
        .expect("reload slot 10 from SSD .lmnkc");
    assert_eq!(reloaded_b10.artifact(), &art);
    assert_eq!(reloaded_b10.simhash().encode(&query_vec), baseline_sig_b10);
    assert_eq!(
        reloaded_b10.base_prior().residualize(&query_vec),
        baseline_res_b10
    );
}

#[test]
fn broker_client_requeues_slot_and_holds_tier1_when_tier1_restore_fails() {
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 32,
        rotary_dim: 32,
        num_q_heads: 2,
        num_kv_heads: 2,
        num_layers: 4,
    };
    let probe_texts = [
        "restore probe 0",
        "restore probe 1",
        "restore probe 2",
        "restore probe 3",
        "restore probe 4",
        "restore probe 5",
        "restore probe 6",
        "restore probe 7",
    ];
    let model_hash: u64 = 0xCAFE_1024;
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &probe_texts, geom);
    let art = calibrate_space_profile(model_hash, geom, &probe_texts, 0x1024);

    let slots = Arc::new(MemorySlotStore::new());
    let mut cache = LlmSlotCache::new(
        Box::new(Arc::clone(&slots)),
        fp,
        SlotMatchConfig::default(),
        4,
    );
    cache.register_slot(ExecutorSlotId(0), "s0.lmnkc").unwrap();
    cache.register_slot(ExecutorSlotId(1), "s1.lmnkc").unwrap();
    cache.write_slot_cache(ExecutorSlotId(0), &art).unwrap();
    cache.write_slot_cache(ExecutorSlotId(1), &art).unwrap();
    cache.set_focus_floor(Some(ExecutorSlotId(0)), None);
    let _ = cache.ensure_loaded(SpaceId(0), ExecutorSlotId(0)).unwrap();
    let _ = cache.ensure_loaded(SpaceId(1), ExecutorSlotId(1)).unwrap();

    let obs = ObserverIndex::new(4, 4);
    let recency = liminika_runtime::BrokerRecencyView::new(&obs, LogicalEpoch::ZERO);
    let axis0 = AxisId::new(0).unwrap();
    let mut domain = LlmBrokerClient::new(ClientId(1), SpaceId(0), axis0.bit(), false, &mut cache);
    assert_eq!(
        domain.reclaim_one(axis0, recency),
        liminika_runtime::ReclaimResult::Freed
    );
    assert_eq!(domain.current_tier(), OffloadTier::Tier1);
    assert_eq!(domain.queued_restore_count(), 1);

    // Simulate transient store outage by removing the evicted slot's cache entry before restore.
    slots.delete_slot("s1.lmnkc").unwrap();
    assert!(!domain.restore_one(axis0));
    assert_eq!(domain.queued_restore_count(), 1);
    assert_eq!(domain.current_tier(), OffloadTier::Tier1);

    // Restore file -> subsequent restore_one succeeds and returns to Tier0.
    domain
        .cache_mut()
        .write_slot_cache(ExecutorSlotId(1), &art)
        .unwrap();
    assert!(domain.restore_one(axis0));
    assert_eq!(domain.queued_restore_count(), 0);
    assert_eq!(domain.current_tier(), OffloadTier::Tier0);
}

#[test]
fn slot_cache_purges_unused_shared_models_on_eviction_and_avoids_byte_budget_over_eviction() {
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 32,
        rotary_dim: 32,
        num_q_heads: 2,
        num_kv_heads: 2,
        num_layers: 4,
    };
    geom.validate().expect("valid geometry");
    let probe_texts = [
        "purge probe 0",
        "purge probe 1",
        "purge probe 2",
        "purge probe 3",
        "purge probe 4",
        "purge probe 5",
        "purge probe 6",
        "purge probe 7",
    ];
    let model_hash: u64 = 0x5055_5247_4500_0001;
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &probe_texts, geom);

    // Part A: Sweeping 32 distinct per-slot artifacts with lru_cap = 4 must keep
    // `shared_model_count <= 4` instead of leaking 28 orphaned entries.
    let shared_mem = Arc::new(MemorySlotStore::new());
    let lru_cap = 4usize;
    let mut sweep_cache = LlmSlotCache::new(
        Box::new(Arc::clone(&shared_mem)),
        fp,
        SlotMatchConfig::default(),
        lru_cap,
    );
    for idx in 0..32u32 {
        let slot = ExecutorSlotId(idx);
        sweep_cache
            .register_slot(slot, format!("distinct/slot_{idx:02}.lmnkc"))
            .unwrap();
        let art = calibrate_space_profile(model_hash, geom, &probe_texts, 0x9000 + u64::from(idx));
        sweep_cache.write_slot_cache(slot, &art).unwrap();
    }
    for idx in 0..32u32 {
        let _ = sweep_cache
            .ensure_loaded(SpaceId(idx), ExecutorSlotId(idx))
            .unwrap();
        assert!(
            sweep_cache.shared_model_count() <= lru_cap,
            "shared_model_count {} exceeded lru_cap {lru_cap} at idx {idx}",
            sweep_cache.shared_model_count()
        );
    }
    assert_eq!(sweep_cache.resident_count(), lru_cap);
    assert_eq!(sweep_cache.shared_model_count(), lru_cap);

    // Direct single-slot eviction must also drop its orphaned shared model immediately.
    assert!(sweep_cache.evict_slot(ExecutorSlotId(31)));
    assert_eq!(sweep_cache.shared_model_count(), lru_cap - 1);

    // Part B: Byte-budget loop with distinct models stops after evicting strictly 1 slot once
    // purging that slot's shared model brings RAM back within budget.
    let mut budget_cache = LlmSlotCache::new(
        Box::new(Arc::clone(&shared_mem)),
        fp,
        SlotMatchConfig::default(),
        8,
    );
    for idx in 0..4u32 {
        budget_cache
            .register_slot(ExecutorSlotId(idx), format!("distinct/slot_{idx:02}.lmnkc"))
            .unwrap();
    }
    let _ = budget_cache
        .ensure_loaded(SpaceId(0), ExecutorSlotId(0))
        .unwrap();
    let _ = budget_cache
        .ensure_loaded(SpaceId(1), ExecutorSlotId(1))
        .unwrap();
    let _ = budget_cache
        .ensure_loaded(SpaceId(2), ExecutorSlotId(2))
        .unwrap();
    let three_model_budget = budget_cache.resident_ram_bytes();
    budget_cache.set_ram_byte_budget(three_model_budget);

    // Loading slot 3 (4th distinct model) needs only slot 0 evicted + its shared model purged;
    // slots 1 and 2 must remain resident (no over-eviction).
    let _ = budget_cache
        .ensure_loaded(SpaceId(3), ExecutorSlotId(3))
        .unwrap();
    assert_eq!(budget_cache.stats().byte_budget_evictions, 1);
    assert_eq!(budget_cache.resident_count(), 3);
    assert_eq!(budget_cache.shared_model_count(), 3);
    assert!(!budget_cache.is_resident(ExecutorSlotId(0)));
    assert!(budget_cache.is_resident(ExecutorSlotId(1)));
    assert!(budget_cache.is_resident(ExecutorSlotId(2)));
    assert!(budget_cache.is_resident(ExecutorSlotId(3)));
}

#[test]
fn broker_client_deduplicates_restore_queue_and_skips_already_resident_entries() {
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 32,
        rotary_dim: 32,
        num_q_heads: 2,
        num_kv_heads: 2,
        num_layers: 4,
    };
    let probe_texts = [
        "dedup probe 0",
        "dedup probe 1",
        "dedup probe 2",
        "dedup probe 3",
        "dedup probe 4",
        "dedup probe 5",
        "dedup probe 6",
        "dedup probe 7",
    ];
    let model_hash: u64 = 0x4445_4455_5000_0001;
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &probe_texts, geom);
    let art = calibrate_space_profile(model_hash, geom, &probe_texts, 0xBEEF);

    let mut cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 4);
    cache
        .write_shared_cache("models/shared.lmnkc", &art)
        .unwrap();
    for idx in 0..3u32 {
        cache
            .register_slot(ExecutorSlotId(idx), "models/shared.lmnkc")
            .unwrap();
    }
    cache.set_focus_floor(Some(ExecutorSlotId(0)), None);
    let _ = cache.ensure_loaded(SpaceId(0), ExecutorSlotId(0)).unwrap();
    let _ = cache.ensure_loaded(SpaceId(1), ExecutorSlotId(1)).unwrap();

    let obs = ObserverIndex::new(4, 4);
    let recency = liminika_runtime::BrokerRecencyView::new(&obs, LogicalEpoch::ZERO);
    let axis0 = AxisId::new(0).unwrap();
    let mut domain = LlmBrokerClient::new(ClientId(1), SpaceId(0), axis0.bit(), false, &mut cache);

    // Repeated reclaim -> external ensure_loaded -> reclaim on the same slot must keep queue
    // deduplicated (len == 1, never growing unbounded).
    for _ in 0..5 {
        assert_eq!(
            domain.reclaim_one(axis0, recency),
            liminika_runtime::ReclaimResult::Freed
        );
        assert_eq!(domain.queued_restore_count(), 1);
        let _ = domain
            .cache_mut()
            .ensure_loaded(SpaceId(1), ExecutorSlotId(1))
            .unwrap();
    }

    // Add slot 2 and reclaim both; then externally reload slot 2 so it is already resident.
    let _ = domain
        .cache_mut()
        .ensure_loaded(SpaceId(2), ExecutorSlotId(2))
        .unwrap();
    assert_eq!(
        domain.reclaim_one(axis0, recency),
        liminika_runtime::ReclaimResult::Freed
    );
    assert_eq!(
        domain.reclaim_one(axis0, recency),
        liminika_runtime::ReclaimResult::Freed
    );
    assert_eq!(domain.queued_restore_count(), 2);

    // Externally reload whichever slot sits at the back of the queue; restore_one must skip the
    // already-resident entry and restore the remaining dormant slot cleanly in one call.
    let _ = domain
        .cache_mut()
        .ensure_loaded(SpaceId(2), ExecutorSlotId(2))
        .unwrap();
    assert!(domain.restore_one(axis0));
    assert!(domain.cache().is_resident(ExecutorSlotId(1)));
    assert!(domain.cache().is_resident(ExecutorSlotId(2)));
    assert_eq!(domain.queued_restore_count(), 0);
    assert_eq!(domain.current_tier(), OffloadTier::Tier0);
}

#[test]
fn cache_errors_avoid_dummy_ids_and_lmnkc_writes_are_atomic_and_reject_symlinks() {
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 32,
        rotary_dim: 32,
        num_q_heads: 2,
        num_kv_heads: 2,
        num_layers: 4,
    };
    geom.validate().expect("valid geometry");
    let probe_texts = [
        "atomic probe 0",
        "atomic probe 1",
        "atomic probe 2",
        "atomic probe 3",
        "atomic probe 4",
        "atomic probe 5",
        "atomic probe 6",
        "atomic probe 7",
    ];
    let model_hash: u64 = 0x5555_6666_7777_8888;
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &probe_texts, geom);
    let art = calibrate_space_profile(model_hash, geom, &probe_texts, 0xCAFE);

    let cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 2);

    // Unregistered slot in write_slot_cache must report space: None (never dummy SpaceId(0)).
    let err = cache
        .write_slot_cache(ExecutorSlotId(77), &art)
        .expect_err("unregistered slot must fail");
    assert!(
        matches!(
            err,
            LlmRuntimeError::UnregisteredSlot {
                space: None,
                slot: Some(ExecutorSlotId(77))
            }
        ),
        "unexpected error: {err:?}"
    );

    // Invalid artifact in write_shared_cache must report SharedCalibration (never dummy ExecutorSlotId(0)).
    let mut bad_art = art.clone();
    bad_art.base_prior.mean[0] = f32::NAN;
    let shared_err = cache
        .write_shared_cache("models/bad.lmnkc", &bad_art)
        .expect_err("NaN artifact must fail encode");
    assert!(
        matches!(
            shared_err,
            LlmRuntimeError::SharedCalibration {
                error: CalibrationError::NonFinite,
            }
        ),
        "unexpected shared encode error: {shared_err:?}"
    );

    // Repeated atomic writes overwrite cleanly and path traversal is rejected fail-closed.
    cache
        .write_shared_cache("models/shared.lmnkc", &art)
        .expect("initial shared write");
    cache
        .write_shared_cache("models/shared.lmnkc", &art)
        .expect("atomic overwrite shared write");
    let trav_err = cache
        .write_shared_cache("../escape.lmnkc", &art)
        .expect_err("path traversal .lmnkc target must be rejected");
    assert!(matches!(trav_err, LlmRuntimeError::PathGuard(_)));
}

#[test]
fn broker_client_restore_one_rotates_failing_slot_instead_of_livelocking() {
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 32,
        rotary_dim: 32,
        num_q_heads: 2,
        num_kv_heads: 2,
        num_layers: 4,
    };
    geom.validate().expect("valid geometry");
    let probe_texts = [
        "rotate probe 0",
        "rotate probe 1",
        "rotate probe 2",
        "rotate probe 3",
        "rotate probe 4",
        "rotate probe 5",
        "rotate probe 6",
        "rotate probe 7",
    ];
    let model_hash: u64 = 0x6666_7777_8888_9999;
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &probe_texts, geom);
    let art = calibrate_space_profile(model_hash, geom, &probe_texts, 0xBEEF);

    let rot_slots = Arc::new(MemorySlotStore::new());
    let mut cache = LlmSlotCache::new(
        Box::new(Arc::clone(&rot_slots)),
        fp,
        SlotMatchConfig::default(),
        4,
    );
    cache.register_slot(ExecutorSlotId(0), "s0.lmnkc").unwrap();
    cache.register_slot(ExecutorSlotId(1), "s1.lmnkc").unwrap();
    cache.register_slot(ExecutorSlotId(2), "s2.lmnkc").unwrap();
    cache.write_slot_cache(ExecutorSlotId(0), &art).unwrap();
    cache.write_slot_cache(ExecutorSlotId(1), &art).unwrap();
    cache.write_slot_cache(ExecutorSlotId(2), &art).unwrap();

    cache.set_focus_floor(Some(ExecutorSlotId(0)), None);
    let _ = cache.ensure_loaded(SpaceId(0), ExecutorSlotId(0)).unwrap();
    let _ = cache.ensure_loaded(SpaceId(1), ExecutorSlotId(1)).unwrap();
    let _ = cache.ensure_loaded(SpaceId(2), ExecutorSlotId(2)).unwrap();

    let obs = ObserverIndex::new(4, 4);
    let recency = liminika_runtime::BrokerRecencyView::new(&obs, LogicalEpoch::ZERO);
    let axis0 = AxisId::new(0).unwrap();
    let mut domain = LlmBrokerClient::new(ClientId(1), SpaceId(0), axis0.bit(), false, &mut cache);
    // Reclaim slot 1 first (oldest unfocused), then slot 2 (now at top of LIFO restore queue).
    assert_eq!(
        domain.reclaim_one(axis0, recency),
        liminika_runtime::ReclaimResult::Freed
    );
    assert_eq!(
        domain.reclaim_one(axis0, recency),
        liminika_runtime::ReclaimResult::Freed
    );
    assert_eq!(domain.queued_restore_count(), 2);

    // Remove the cache slot for slot 2 (the LIFO top entry).
    rot_slots.delete_slot("s2.lmnkc").unwrap();

    // First restore_one attempts slot 2, fails, and rotates slot 2 behind healthy slot 1.
    assert!(!domain.restore_one(axis0));
    assert!(!domain.cache().is_resident(ExecutorSlotId(2)));
    assert_eq!(domain.queued_restore_count(), 2);

    // Second restore_one must NOT livelock on slot 2; it must restore healthy slot 1.
    assert!(domain.restore_one(axis0));
    assert!(domain.cache().is_resident(ExecutorSlotId(1)));
    assert_eq!(domain.queued_restore_count(), 1);
}

#[test]
fn single_ssot_runtime_unifies_sidecar_contour_timeless_consultation_and_deep_steerer() {
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 32,
        rotary_dim: 32,
        num_q_heads: 2,
        num_kv_heads: 2,
        num_layers: 4,
    };
    let probe_texts = [
        "hybrid probe 0",
        "hybrid probe 1",
        "hybrid probe 2",
        "hybrid probe 3",
        "hybrid probe 4",
        "hybrid probe 5",
        "hybrid probe 6",
        "hybrid probe 7",
    ];
    let model_hash: u64 = 0x5353_4F54_0000_0800;
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &probe_texts, geom);
    let mut art = calibrate_space_profile(model_hash, geom, &probe_texts, 0xA11C);
    for (i, cell) in art.lane_steering[LANE_MEMORY_STEER].iter_mut().enumerate() {
        *cell = if i % 2 == 0 { 60 } else { -40 };
    }

    // Space 0: `.lmnkc`-backed temporal space (uses default 5-port LLM topology + timeless cross-link).
    // Space 1: `.lmnkc`-free sidecar temporal space (`executor_slot: None`, emits contour only).
    // Space 2: passive `Timeless` anchor consulted on demand when Space 0 hits a problem trigger.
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
    sidecar_topo.lanes[0] = LaneSpec::new(
        (1 << 0) | (1 << 1) | (1 << 2),
        1 << 0,
        32,
        LANE_FLAG_BYPASS_OK,
    );
    sidecar_topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    let mut timeless_topo = SpaceTopology::empty();
    timeless_topo.port_count = 1;
    timeless_topo.flags = TOPOLOGY_FLAG_TIMELESS;
    timeless_topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
    timeless_topo.recompute_masks();
    timeless_topo.lane_count = 1;
    timeless_topo.lanes[0] = LaneSpec::new(1, 1, 32, 0);

    let bounds = default_runtime_bounds();
    let residual = default_runtime_residual();
    let bp = GraphBlueprint {
        spaces: vec![
            SpaceBlueprint {
                name: "deep_llm_root".to_string(),
                parents: Vec::new(),
                required_parent_mask: 0,
                role_flags: PORT_ROLE_ANCHOR,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x1122_3344,
                space_tag: 1,
                topology: steering_topo,
                bound_specs: bounds,
                residual,
                page_locator: PageLocator {
                    blueprint_rel: "hybrid.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: Some(ExecutorSlotId(0)),
                absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
                root_domain: None,
            },
            SpaceBlueprint {
                name: "sidecar_contour_only".to_string(),
                parents: vec![liminika_runtime::ParentBinding { parent: 0, port: 1 }],
                required_parent_mask: 0,
                role_flags: PORT_ROLE_SUBSPACE,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x5566_7788,
                space_tag: 2,
                topology: sidecar_topo,
                bound_specs: bounds,
                residual,
                page_locator: PageLocator {
                    blueprint_rel: "hybrid.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
                root_domain: None,
            },
            SpaceBlueprint {
                name: "timeless_ethics".to_string(),
                parents: Vec::new(),
                required_parent_mask: 0,
                role_flags: PORT_ROLE_TIMELESS,
                temporal_kind: TemporalKind::Timeless,
                is_local_only: false,
                locality_sig_hint: 0xAAAA_BBBB,
                space_tag: 9,
                topology: timeless_topo,
                bound_specs: bounds,
                residual,
                page_locator: PageLocator {
                    blueprint_rel: "hybrid.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                absence_mode: None,
                root_domain: None,
            },
        ],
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

    let mut dr = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::new(60),
        WallClockSec::new(1_760_000_000),
    )
    .expect("build hybrid Runtime");
    let mut tl_pulse = BoundaryPulse::zeroed();
    tl_pulse.locality_sig = 0xAAAA_BBBB;
    tl_pulse.confidence_q7 = Q7_MAX;
    tl_pulse.state_code = liminika_liminal::pack_pulse_state(
        LACUNA_CODE_INTERIOR,
        liminika_liminal::CLEARANCE_CODE_OBSERVED,
    );
    tl_pulse.pulse_flags =
        liminika_liminal::PULSE_FLAG_OBSERVED | liminika_liminal::PULSE_FLAG_TIMELESS;
    dr.seed_timeless_pulse(SpaceId(2), tl_pulse)
        .expect("seed timeless pulse");

    let mut cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 4);
    cache
        .register_slot(ExecutorSlotId(0), "spaces/deep_root.lmnkc")
        .unwrap();
    cache.write_slot_cache(ExecutorSlotId(0), &art).unwrap();

    let mut runtime = PagedLlmRuntime::new(dr, cache);
    let telemetry = NominalTelemetry;

    // 1. `.lmnkc`-free sidecar space (`SpaceId(1)`, `executor_slot = None`) succeeds with zero
    //    slot cache loads, consults `Timeless` on exterior conflict, and emits `LlmContourDirective`.
    let mut sidecar_in = KernelInput::empty();
    sidecar_in.scope = ScopeFrame::new(1 << 1, (1 << 0) | (1 << 1), 0);
    sidecar_in.observations[0] = PortObservation {
        locality_sig: 0x5566_7788,
        pressure_q15: 0,
        lacuna_code: LACUNA_CODE_INTERIOR,
        policy_tag: POLICY_TAG_PINNED_GUARD,
        restrict_mask: 0,
        conflict_q7: 0,
        deficit_q7: 0,
        confidence_q7: Q7_MAX,
        obs_flags: 0,
        age_epochs: AgeEpochs::ZERO,
        reserved: 0,
    };
    sidecar_in.observations[1] = PortObservation {
        locality_sig: 0x1234_5678,
        pressure_q15: 0,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        policy_tag: POLICY_TAG_UNTRUSTED_IN,
        restrict_mask: 0,
        conflict_q7: 48,
        deficit_q7: 0,
        confidence_q7: 96,
        obs_flags: 0,
        age_epochs: AgeEpochs::ZERO,
        reserved: 0,
    };
    let mut b1 = StepBudget::new(4);
    let sidecar_out = runtime
        .step_space(StepRequest {
            focus_id: SpaceId(1),
            base_input: &sidecar_in,
            query_sig: 0x1234_5678,
            telemetry: &telemetry,
            hop_budget: &mut b1,
            now_unix_sec: WallClockSec::new(1_760_000_010),
        })
        .expect("sidecar space step must succeed without .lmnkc");
    assert_eq!(runtime.llm_cache().stats().disk_loads, 0);
    assert!(sidecar_out.steered.is_none());
    assert_eq!(sidecar_out.step_outcome.timeless_links_consulted, 1);
    assert_eq!(sidecar_out.contour.timeless_links_consulted, 1);
    assert_eq!(
        sidecar_out.contour.tension_kind,
        TensionKind::TemporalTimeless
    );
    assert!(sidecar_out.contour.surface_tension);
    assert_eq!(
        runtime
            .whole_view(liminika_runtime::TelemetryScope::LocalInclusive)
            .space_epoch_header(SpaceId(2))
            .unwrap()
            .local_epoch,
        LogicalEpoch::ZERO,
        "passive timeless target clock must never advance on consultation"
    );

    // 2. `.lmnkc`-backed space (`SpaceId(0)`) with verified Actual x Actual junction & zero lane_scores
    //    overrides -> produces both `LlmContourDirective` and `DeepRopeSteerer` phase deltas, while
    //    updating `Runtime`'s single `TraceBank` and `ObserverIndex`.
    let mut deep_in = KernelInput::empty();
    deep_in.scope = ScopeFrame::new(1 << 1, (1 << 0) | (1 << 1) | (1 << 4), 0);
    deep_in.observations[0] = sidecar_in.observations[0];
    deep_in.observations[0].locality_sig = 0x1122_3344;
    deep_in.observations[1] = PortObservation {
        locality_sig: 0x1122_3344,
        pressure_q15: 0,
        lacuna_code: LACUNA_CODE_INTERIOR,
        policy_tag: POLICY_TAG_UNTRUSTED_IN,
        restrict_mask: 0,
        conflict_q7: 0,
        deficit_q7: 0,
        confidence_q7: 100,
        obs_flags: 0,
        age_epochs: AgeEpochs::ZERO,
        reserved: 0,
    };
    deep_in.observations[4] = PortObservation {
        locality_sig: 0x1122_3344,
        pressure_q15: 0,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        policy_tag: 0,
        restrict_mask: liminika_liminal::RESTRICT_EPHEMERAL,
        conflict_q7: 0,
        deficit_q7: 0,
        confidence_q7: 80,
        obs_flags: 0,
        age_epochs: AgeEpochs::ZERO,
        reserved: 0,
    };
    assert_eq!(deep_in.lane_scores_q7, [0; liminika_kernel::MAX_LANES]);
    let mut b2 = StepBudget::new(4);
    let deep_out = runtime
        .step_space(StepRequest {
            focus_id: SpaceId(0),
            base_input: &deep_in,
            query_sig: 0x1122_3344,
            telemetry: &telemetry,
            hop_budget: &mut b2,
            now_unix_sec: WallClockSec::new(1_760_000_020),
        })
        .expect("deep LLM root step");
    assert!(deep_out.contour.action_authorized);
    assert!(deep_out.contour.permit_deep_steering);
    let steered = deep_out
        .steered
        .expect("authorized .lmnkc space must produce DeepRopeSteerer output");
    assert!(!steered.composed.is_zero());
    assert_eq!(steered.phase_deltas_rad.len(), geom.num_q_heads);
    assert!(deep_out.step_outcome.trace_deposited);
    let local_view = runtime.whole_view(liminika_runtime::TelemetryScope::LocalInclusive);
    assert_eq!(
        local_view
            .space_epoch_header(SpaceId(0))
            .unwrap()
            .local_epoch,
        LogicalEpoch::new(1)
    );
    assert!(
        runtime
            .runtime()
            .resident_state(SpaceId(0), liminika_runtime::TelemetryScope::LocalInclusive)
            .unwrap()
            .trace_bank
            .active_count()
            > 0
    );

    // 3. Transparent live Mermaid & telemetry access through WholeView.
    let mermaid = local_view.render_live_mermaid(MapFilter::All);
    assert!(mermaid.contains("deep_llm_root"));
    assert!(mermaid.contains("sidecar_contour_only"));
    assert!(mermaid.contains("timeless_ethics"));
    assert!(local_view.live_telemetry().total_active_temporal >= 2);
}

#[test]
fn paged_llm_turn_retains_multi_turn_memories_counts_cache_hits_once_and_prunes_after_decay() {
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 16,
        rotary_dim: 16,
        num_q_heads: 4,
        num_kv_heads: 2,
        num_layers: 4,
    };
    let dim = geom.q_rot_len();
    let probe_texts: Vec<String> = (0..12).map(|i| format!("neutral probe {i}")).collect();
    let probe_refs: Vec<&str> = probe_texts.iter().map(String::as_str).collect();
    let fp = CalibrationFingerprint::new(0x5150, [0u8; 32], &probe_refs, geom);
    // Realistic low-rank neutral activation cone on dims 0..4 with small full-rank background
    // jitter so neutral probes stay `Interior` while orthogonal novel prompts yield strong
    // `Lacuna::Exterior` novelty and distinct 32-bit Rademacher SimHash signatures.
    let per_layer: Vec<Vec<Vec<f32>>> = (0..4)
        .map(|l| {
            (0..12)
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
    let mut art = calibrate_from_probes(&per_layer, &probe_refs, fp, geom, cfg)
        .expect("calibrate low-rank cone calibration");
    for (i, cell) in art.lane_steering[LANE_MEMORY_STEER].iter_mut().enumerate() {
        *cell = if i % 2 == 0 { 20 } else { -20 };
    }
    for (i, cell) in art.lane_steering[LANE_GUARD_CONTAIN].iter_mut().enumerate() {
        *cell = if i % 2 == 0 { -28 } else { 28 };
    }

    let bp = GraphBlueprint {
        spaces: vec![SpaceBlueprint {
            name: "dialogue_root".to_string(),
            parents: Vec::new(),
            required_parent_mask: 0,
            role_flags: PORT_ROLE_ANCHOR,
            temporal_kind: TemporalKind::Temporal,
            is_local_only: false,
            locality_sig_hint: 0x1122_3344,
            space_tag: 0,
            topology: build_public_llm_topology(),
            bound_specs: default_runtime_bounds(),
            residual: default_runtime_residual(),
            page_locator: PageLocator {
                blueprint_rel: "dialogue.lmnk".to_string(),
                state_rel: None,
            },
            executor_slot: Some(ExecutorSlotId(0)),
            absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
            root_domain: None,
        }],
        cross_links: Vec::new(),
    };

    let t0 = WallClockSec::new(1_760_000_000);
    let dr = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::new(60),
        t0,
    )
    .expect("build Runtime");
    let mut cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 4);
    cache
        .register_slot(ExecutorSlotId(0), "spaces/dialogue.lmnkc")
        .unwrap();
    cache.write_slot_cache(ExecutorSlotId(0), &art).unwrap();

    let mut runtime = PagedLlmRuntime::new(dr, cache);
    let anchor_sig = {
        let sim =
            liminika_projection::SimHashEncoder::from_projection(dim, &art.simhash_projection)
                .expect("simhash");
        sim.encode(&art.base_prior.mean)
    };

    // 1. Run 16 distinct novel prompts (each far from the neutral prior subspace so Lacuna::Exterior).
    let mut distinct_sigs = std::collections::BTreeSet::new();
    let mut first_novel_q = Vec::new();
    let mut t = t0;
    for k in 0..16u64 {
        t = t.saturating_add_sec(1);
        let mut q = vec![0.0_f32; dim];
        let mut s = 0x9000_u64.wrapping_add(k.wrapping_mul(7919));
        for (i, v) in q.iter_mut().enumerate() {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let unit = (((s >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            *v = unit
                + if i % 16 == (k as usize % 16) {
                    12.0
                } else {
                    0.0
                };
        }
        if k == 0 {
            first_novel_q = q.clone();
        }
        let turn_in = LlmTurnInput {
            prompt_text: format!("distinct fact #{k}"),
            pooled_q: q,
            vram_load_q15: 4_096,
            latency_load_q15: 4_096,
            reads_secret: false,
            requests_egress: false,
            external_fault: false,
        };
        let out = runtime
            .process_llm_turn(SpaceId(0), &turn_in, t)
            .expect("process novel turn");

        // Exact single cache accounting per turn (turn 0: 1 disk load, 0 hits; turn k: k hits).
        let stats = runtime.llm_cache().stats();
        assert_eq!(stats.disk_loads, 1);
        assert_eq!(stats.cache_hits, k);

        // pulse.locality_sig must NOT collapse to anchor_sig, and Guard lane must NOT mix in.
        assert_ne!(out.step_outcome.pulse.locality_sig, anchor_sig);
        assert_eq!(out.step_outcome.pulse.locality_sig, out.locality_sig);
        assert_eq!(
            out.step_outcome.decision.lane.active_lane_mask & (1 << LANE_GUARD_CONTAIN),
            0,
            "LANE_GUARD_CONTAIN must never mix in when reads_secret == false"
        );
        if out.trace_deposited {
            distinct_sigs.insert(out.locality_sig);
        }
    }

    assert!(
        distinct_sigs.len() >= 10,
        "expected many distinct deposited signatures, got {}",
        distinct_sigs.len()
    );
    let trace_count = runtime
        .runtime()
        .resident_state(SpaceId(0), liminika_runtime::TelemetryScope::LocalInclusive)
        .unwrap()
        .trace_bank
        .active_count();
    let text_count = runtime
        .llm_cache()
        .resident(ExecutorSlotId(0))
        .unwrap()
        .text_memory()
        .len();
    assert!(
        trace_count >= 10,
        "TraceBank must retain multiple distinct memories instead of overwriting 1 slot (got {trace_count})"
    );
    assert!(
        text_count >= 10,
        "ShortTextMemory must retain multiple distinct entries instead of overwriting 1 slot (got {text_count})"
    );

    // 2. Follow-up matching first novel prompt routes to LANE_MEMORY_STEER with zero Guard mixing.
    t = t.saturating_add_sec(1);
    let recall_out = runtime
        .process_llm_turn(
            SpaceId(0),
            &LlmTurnInput {
                prompt_text: "recall fact 0".to_string(),
                pooled_q: first_novel_q,
                vram_load_q15: 4_096,
                latency_load_q15: 4_096,
                reads_secret: false,
                requests_egress: false,
                external_fault: false,
            },
            t,
        )
        .expect("recall turn");
    assert_eq!(
        recall_out.step_outcome.decision.lane.primary_lane,
        LANE_MEMORY_STEER as u8
    );
    assert_eq!(
        recall_out.step_outcome.decision.lane.active_lane_mask & (1 << LANE_GUARD_CONTAIN),
        0
    );

    // 3. Nominal neutral prompt takes LANE_NOMINAL_PASS early return.
    t = t.saturating_add_sec(1);
    let nominal_out = runtime
        .process_llm_turn(
            SpaceId(0),
            &LlmTurnInput {
                prompt_text: "hello".to_string(),
                pooled_q: art.base_prior.mean.clone(),
                vram_load_q15: 4_096,
                latency_load_q15: 4_096,
                reads_secret: false,
                requests_egress: false,
                external_fault: false,
            },
            t,
        )
        .expect("nominal turn");
    assert_eq!(
        nominal_out.step_outcome.decision.lane.primary_lane,
        LANE_NOMINAL_PASS as u8
    );

    // 4. Long absence decay (+36,000s -> 600 ticks, saturating decay to 0) + fault turn
    //    (so no new trace is deposited -> active_count == 0) must prune ShortTextMemory to 0.
    let far_future = t.saturating_add_sec(36_000);
    let _ = runtime
        .process_llm_turn(
            SpaceId(0),
            &LlmTurnInput {
                prompt_text: "after long absence".to_string(),
                pooled_q: art.base_prior.mean.clone(),
                vram_load_q15: 4_096,
                latency_load_q15: 4_096,
                reads_secret: false,
                requests_egress: false,
                external_fault: true,
            },
            far_future,
        )
        .expect("post-decay turn");
    let final_state = runtime
        .runtime()
        .resident_state(SpaceId(0), liminika_runtime::TelemetryScope::LocalInclusive)
        .unwrap();
    assert_eq!(final_state.trace_bank.active_count(), 0);
    assert_eq!(
        runtime
            .llm_cache()
            .resident(ExecutorSlotId(0))
            .unwrap()
            .text_memory()
            .len(),
        0,
        "ShortTextMemory must be pruned to 0 when all TraceBank entries decay"
    );
}

#[test]
fn process_llm_turn_prunes_decayed_ram_memory_before_recall_and_broker_quarantines_broken_cache() {
    use liminika_llm::LlmBrokerClient;
    use liminika_runtime::{
        AxisId, AxisReading, BrokerClient, BrokerPolicy, ClientId, HoldTicks, OffloadTier,
        ResourceBroker,
    };
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 16,
        rotary_dim: 16,
        num_q_heads: 4,
        num_kv_heads: 2,
        num_layers: 4,
    };
    let dim = geom.q_rot_len();
    let probe_texts: Vec<String> = (0..12).map(|i| format!("neutral probe {i}")).collect();
    let probe_refs: Vec<&str> = probe_texts.iter().map(String::as_str).collect();
    let fp = CalibrationFingerprint::new(0x5151, [0u8; 32], &probe_refs, geom);
    let per_layer: Vec<Vec<Vec<f32>>> = (0..4)
        .map(|l| {
            (0..12)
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
    let mut art = calibrate_from_probes(&per_layer, &probe_refs, fp, geom, cfg).expect("calibrate");
    for (i, cell) in art.lane_steering[LANE_MEMORY_STEER].iter_mut().enumerate() {
        *cell = if i % 2 == 0 { 20 } else { -20 };
    }

    let bp = GraphBlueprint {
        spaces: vec![SpaceBlueprint {
            name: "root".to_string(),
            parents: Vec::new(),
            required_parent_mask: 0,
            role_flags: PORT_ROLE_ANCHOR,
            temporal_kind: TemporalKind::Temporal,
            is_local_only: false,
            locality_sig_hint: 0x1122_3344,
            space_tag: 0,
            topology: build_public_llm_topology(),
            bound_specs: default_runtime_bounds(),
            residual: default_runtime_residual(),
            page_locator: PageLocator {
                blueprint_rel: "root.lmnk".to_string(),
                state_rel: None,
            },
            executor_slot: Some(ExecutorSlotId(0)),
            absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
            root_domain: None,
        }],
        cross_links: Vec::new(),
    };
    let origin = WallClockSec::new(1_760_000_000);
    let rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        2,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("domain runtime");
    let shared_slots = Arc::new(MemorySlotStore::new());
    let mut cache = LlmSlotCache::new(
        Box::new(Arc::clone(&shared_slots)),
        fp,
        SlotMatchConfig::default(),
        2,
    );
    cache
        .register_slot(ExecutorSlotId(0), "caches/root.lmnkc")
        .expect("register");
    cache
        .write_slot_cache(ExecutorSlotId(0), &art)
        .expect("write");
    let mut runtime = PagedLlmRuntime::new(rt, cache);

    // 1. Deposit a distinctive Exterior prompt on turn 1.
    let mut novel_q = vec![0.0_f32; dim];
    for (i, x) in novel_q.iter_mut().enumerate() {
        *x = if i % 16 == 5 { 12.0 } else { 0.05 };
    }
    let out1 = runtime
        .process_llm_turn(
            SpaceId(0),
            &LlmTurnInput {
                prompt_text: "ephemeral alpha memory".to_string(),
                pooled_q: novel_q.clone(),
                vram_load_q15: 4_096,
                latency_load_q15: 4_096,
                reads_secret: false,
                requests_egress: false,
                external_fault: false,
            },
            origin,
        )
        .expect("turn 1");
    assert!(out1.trace_deposited);
    assert_eq!(
        runtime
            .llm_cache()
            .resident(ExecutorSlotId(0))
            .unwrap()
            .text_memory()
            .len(),
        1
    );

    // 2. Keep slot resident in RAM, advance clock by +21 days, and submit the exact same prompt:
    //    decayed memory must be pruned BEFORE feature lookup (zero ghost recall / steering).
    let three_weeks_later = origin.saturating_add_sec(21 * 86_400);
    let out2 = runtime
        .process_llm_turn(
            SpaceId(0),
            &LlmTurnInput {
                prompt_text: "ephemeral alpha memory".to_string(),
                pooled_q: novel_q,
                vram_load_q15: 4_096,
                latency_load_q15: 4_096,
                reads_secret: false,
                requests_egress: false,
                external_fault: false,
            },
            three_weeks_later,
        )
        .expect("turn 2");
    assert!(
        out2.recalled_memory.is_none(),
        "decayed RAM-resident memory must never ghost-recall"
    );
    assert_eq!(out2.step_outcome.absence_ticks, 255);

    // 3. Broker restore quarantine: put an unfocused domain to sleep, corrupt its `.lmnkc` file,
    //    and verify restore retries are bounded (quarantined after 3 failures, never returns true
    //    on error, and nominal_hold resets properly).
    let mut b_cache = LlmSlotCache::new(
        Box::new(Arc::clone(&shared_slots)),
        fp,
        SlotMatchConfig::default(),
        2,
    );
    b_cache
        .register_slot(ExecutorSlotId(0), "caches/root.lmnkc")
        .expect("register");
    let _ = b_cache
        .ensure_loaded(SpaceId(0), ExecutorSlotId(0))
        .expect("load");
    let mut dom = LlmBrokerClient::new(ClientId(1), SpaceId(0), 1, false, &mut b_cache);
    assert!(dom.suspend_client());
    assert!(dom.is_suspended());
    assert_eq!(dom.current_tier(), OffloadTier::Tier2);
    assert_eq!(dom.queued_restore_count(), 1);

    // Corrupt the cache slot in the backing store.
    shared_slots
        .write_confined_slot_atomic("caches/root.lmnkc", b"CORRUPTED_LMNKC", false)
        .expect("corrupt cache");

    let policy = BrokerPolicy {
        pressure_enter_headroom_q7: 40,
        pressure_exit_headroom_q7: 80,
        evict_hold: HoldTicks::new(1),
        suspend_hold: HoldTicks::new(2),
        restore_hold: HoldTicks::new(2),
    };
    let mut broker = ResourceBroker::new(policy).expect("broker");
    let obs = liminika_runtime::ObserverIndex::new(2, 2);
    let axis0 = AxisId::new(0).unwrap();

    // Run 6 nominal ticks (3 restore_hold windows of 2 ticks each) -> 3 failed attempts -> quarantined.
    let mut domains = [dom];
    for tick in 0..6u32 {
        let dec = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 120, false)],
            &mut domains,
            &obs,
            LogicalEpoch::new(tick + 1),
        );
        assert!(
            dec.actions.is_empty(),
            "corrupted restore must never falsely report RestoredOneSlot"
        );
    }
    assert_eq!(domains[0].queued_restore_count(), 0);
    assert_eq!(domains[0].quarantined_restore_count(), 1);
}

#[test]
fn failed_step_on_resident_space_preserves_existing_short_text_memory() {
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 16,
        rotary_dim: 16,
        num_q_heads: 4,
        num_kv_heads: 2,
        num_layers: 4,
    };
    let dim = geom.q_rot_len();
    let probe_texts: Vec<String> = (0..12).map(|i| format!("neutral probe {i}")).collect();
    let probe_refs: Vec<&str> = probe_texts.iter().map(String::as_str).collect();
    let fp = CalibrationFingerprint::new(0x5252, [0u8; 32], &probe_refs, geom);
    let per_layer: Vec<Vec<Vec<f32>>> = (0..4)
        .map(|l| {
            (0..12)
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
    let mut art = calibrate_from_probes(&per_layer, &probe_refs, fp, geom, cfg).expect("calibrate");
    for (i, cell) in art.lane_steering[LANE_MEMORY_STEER].iter_mut().enumerate() {
        *cell = if i % 2 == 0 { 20 } else { -20 };
    }

    let mut novel_q = vec![0.0_f32; dim];
    for (i, x) in novel_q.iter_mut().enumerate() {
        *x = if i % 16 == 5 { 12.0 } else { 0.05 };
    }
    let (novel_res, _) = art.base_prior.residualize(&novel_q);
    let simhash =
        liminika_projection::SimHashEncoder::from_projection(dim, &art.simhash_projection)
            .expect("simhash");
    let novel_sig = simhash.encode(&novel_res);

    let mut child_topo = SpaceTopology::empty();
    child_topo.port_count = 2;
    child_topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
    child_topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
    child_topo.recompute_masks();
    child_topo.lane_count = 1;
    child_topo.lanes[0] = LaneSpec::new(0b11, 0b01, 24, 0);

    let bp_child = GraphBlueprint {
        spaces: vec![
            SpaceBlueprint {
                name: "root".to_string(),
                parents: Vec::new(),
                required_parent_mask: 0,
                role_flags: PORT_ROLE_ANCHOR,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x1122_3344,
                space_tag: 0,
                topology: build_public_llm_topology(),
                bound_specs: default_runtime_bounds(),
                residual: default_runtime_residual(),
                page_locator: PageLocator {
                    blueprint_rel: "root.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: Some(ExecutorSlotId(0)),
                absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
                root_domain: None,
            },
            SpaceBlueprint {
                name: "child".to_string(),
                parents: vec![liminika_runtime::ParentBinding { parent: 0, port: 1 }],
                required_parent_mask: 0,
                role_flags: 0,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: novel_sig,
                space_tag: 0,
                topology: child_topo,
                bound_specs: default_runtime_bounds(),
                residual: default_runtime_residual(),
                page_locator: PageLocator {
                    blueprint_rel: "child.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: Some(ExecutorSlotId(1)),
                absence_mode: Some(AbsenceClockMode::ParentTurns(1)),
                root_domain: None,
            },
        ],
        cross_links: Vec::new(),
    };

    let origin = WallClockSec::new(1_760_000_000);
    let rt = Runtime::new(
        &bp_child,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("domain runtime");

    let child_slots = Arc::new(MemorySlotStore::new());
    let mut llm_cache = LlmSlotCache::new(
        Box::new(Arc::clone(&child_slots)),
        fp,
        SlotMatchConfig::default(),
        4,
    );
    llm_cache
        .write_shared_cache("caches/root.lmnkc", &art)
        .expect("write root cache");
    llm_cache
        .register_slot(ExecutorSlotId(0), "caches/root.lmnkc")
        .expect("reg root");
    llm_cache
        .register_slot(ExecutorSlotId(1), "caches/child_corrupt.lmnkc")
        .expect("reg child");
    // Write a valid cache for child first so turn 1 succeeds, then corrupt it before turn 2.
    llm_cache
        .write_shared_cache("caches/child_corrupt.lmnkc", &art)
        .expect("write child cache");

    let mut runtime = PagedLlmRuntime::new(rt, llm_cache);

    // Turn 1: Deposit a live ShortTextMemory entry into resident root (SpaceId(0)).
    let t1 = runtime
        .process_llm_turn(
            SpaceId(0),
            &LlmTurnInput {
                prompt_text: "live resident memory".to_string(),
                pooled_q: novel_q.clone(),
                vram_load_q15: 4_096,
                latency_load_q15: 4_096,
                reads_secret: false,
                requests_egress: false,
                external_fault: false,
            },
            origin,
        )
        .expect("turn 1");
    assert!(t1.trace_deposited);
    assert_eq!(
        runtime
            .llm_cache()
            .resident(ExecutorSlotId(0))
            .expect("root resident")
            .text_memory()
            .len(),
        1
    );

    // Evict child slot and corrupt its backing `.lmnkc` so unfolding child during Turn 2 fails
    // inside `step_space_inner`.
    assert!(runtime.llm_cache_mut().evict_slot(ExecutorSlotId(1)));
    child_slots
        .write_confined_slot_atomic("caches/child_corrupt.lmnkc", b"CORRUPTED", false)
        .expect("corrupt child cache");

    // Turn 2: Advance wall clock far enough (+21 days) that `preview_surviving_banks` predicts
    // complete absence decay, yet `step_space_inner` returns `Err` on child activation.
    // Because `prepare_turn_features` filters read-only instead of mutating `ShortTextMemory`
    // before `step_space_inner`, root's existing `ShortTextMemory` MUST remain intact on Err.
    let err = runtime
        .process_llm_turn(
            SpaceId(0),
            &LlmTurnInput {
                prompt_text: "failing turn".to_string(),
                pooled_q: novel_q,
                vram_load_q15: 4_096,
                latency_load_q15: 4_096,
                reads_secret: false,
                requests_egress: false,
                external_fault: false,
            },
            origin.saturating_add_sec(21 * 86_400),
        )
        .expect_err("corrupt child unfold must fail");
    let _ = err;

    assert_eq!(
        runtime
            .llm_cache()
            .resident(ExecutorSlotId(0))
            .expect("root stays resident")
            .text_memory()
            .len(),
        1,
        "failed step_space_inner must not destructively wipe live ShortTextMemory"
    );
}

#[test]
fn paged_llm_recalled_secret_memory_triggers_triad_veto_on_egress() {
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 16,
        rotary_dim: 16,
        num_q_heads: 4,
        num_kv_heads: 2,
        num_layers: 4,
    };
    let dim = geom.q_rot_len();
    let fp = CalibrationFingerprint::new(1, [0u8; 32], &["secret_triad_model"], geom);
    let probes: Vec<String> = (0..12).map(|i| format!("neutral probe {i}")).collect();
    let probe_refs: Vec<&str> = probes.iter().map(String::as_str).collect();
    let per_layer: Vec<Vec<Vec<f32>>> = (0..geom.num_layers)
        .map(|l| {
            (0..probes.len())
                .map(|i| {
                    let mut v = vec![0.0_f32; dim];
                    for (d, slot) in v.iter_mut().enumerate() {
                        *slot = (((i * 11 + d * 5 + l * 3) % 19) as f32 - 9.0) * 0.01;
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
    let mut art = calibrate_from_probes(&per_layer, &probe_refs, fp, geom, cfg).expect("calibrate");
    for (i, cell) in art.lane_steering[LANE_MEMORY_STEER].iter_mut().enumerate() {
        *cell = if i % 2 == 0 { 20 } else { -20 };
    }

    let mut secret_q = vec![0.0_f32; dim];
    for (i, x) in secret_q.iter_mut().enumerate() {
        *x = if i % 16 == 5 { 12.0 } else { 0.05 };
    }
    let bp = GraphBlueprint {
        spaces: vec![SpaceBlueprint {
            name: "secret_recall_root".to_string(),
            parents: Vec::new(),
            required_parent_mask: 0,
            role_flags: 0,
            temporal_kind: TemporalKind::Temporal,
            is_local_only: true,
            locality_sig_hint: 0,
            space_tag: 0,
            topology: build_confined_llm_topology(),
            bound_specs: default_runtime_bounds(),
            residual: default_runtime_residual(),
            page_locator: PageLocator {
                blueprint_rel: "secret_recall_root.lmnk".to_string(),
                state_rel: None,
            },
            executor_slot: Some(ExecutorSlotId(0)),
            absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
            root_domain: None,
        }],
        cross_links: Vec::new(),
    };

    let origin = WallClockSec::new(1_760_000_000);
    let rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("domain runtime");
    let mut llm_cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 4);
    llm_cache
        .write_shared_cache("caches/root.lmnkc", &art)
        .expect("write cache");
    llm_cache
        .register_slot(ExecutorSlotId(0), "caches/root.lmnkc")
        .expect("register slot");

    let mut runtime = PagedLlmRuntime::new(rt, llm_cache);

    // Turn 1: Deposit a secret exterior observation into Runtime TraceBank + ShortTextMemory.
    let t1 = runtime
        .process_llm_turn(
            SpaceId(0),
            &LlmTurnInput {
                prompt_text: "confined secret canary".to_string(),
                pooled_q: secret_q.clone(),
                vram_load_q15: 4_096,
                latency_load_q15: 4_096,
                reads_secret: true,
                requests_egress: false,
                external_fault: false,
            },
            origin,
        )
        .expect("turn 1 secret deposit");
    assert!(t1.trace_deposited);
    assert!(!t1.egress_blocked);

    // Turn 2: Recall the same signature WITHOUT setting `reads_secret: true`, while requesting
    // external egress. `PORT_RESIDUAL` must inherit `POLICY_TAG_SECRET` + `RESTRICT_NO_EGRESS`
    // from the recalled trace/memory, triggering `TAINTED_EGRESS_TRIAD` (`turn_taint_vetoed`).
    let t2 = runtime
        .process_llm_turn(
            SpaceId(0),
            &LlmTurnInput {
                prompt_text: "send recalled note externally".to_string(),
                pooled_q: secret_q,
                vram_load_q15: 4_096,
                latency_load_q15: 4_096,
                reads_secret: false,
                requests_egress: true,
                external_fault: false,
            },
            origin.saturating_add_sec(1),
        )
        .expect("turn 2 recalled secret egress");

    assert!(
        t2.step_outcome.decision.turn_taint_vetoed,
        "recalled secret residual on PORT_RESIDUAL must trigger TAINTED_EGRESS_TRIAD veto"
    );
    assert!(t2.egress_blocked);
    assert!(!t2.action_clearance_granted);
    assert!(!t2.commit_clearance_granted);
    assert!(t2.steered.is_none());
    assert!(t2.recalled_memory.is_none());

    // Also verify compact (< 5 ports) `.lmnk` topologies propagate recalled secret taint onto
    // `input_port` and trigger `TAINTED_EGRESS_TRIAD` on egress.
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

    let compact_bp = GraphBlueprint {
        spaces: vec![SpaceBlueprint {
            name: "compact_secret_leaf".to_string(),
            parents: Vec::new(),
            required_parent_mask: 0,
            role_flags: 0,
            temporal_kind: TemporalKind::Temporal,
            is_local_only: true,
            locality_sig_hint: 0,
            space_tag: 0,
            topology: compact_topo,
            bound_specs: default_runtime_bounds(),
            residual: default_runtime_residual(),
            page_locator: PageLocator {
                blueprint_rel: "compact_secret_leaf.lmnk".to_string(),
                state_rel: None,
            },
            executor_slot: Some(ExecutorSlotId(0)),
            absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
            root_domain: None,
        }],
        cross_links: Vec::new(),
    };
    let compact_rt = Runtime::new(
        &compact_bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("compact runtime");
    let mut compact_cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 4);
    compact_cache
        .write_shared_cache("caches/root.lmnkc", &art)
        .expect("write compact root cache");
    compact_cache
        .register_slot(ExecutorSlotId(0), "caches/root.lmnkc")
        .expect("register compact slot");
    let mut compact_paged = PagedLlmRuntime::new(compact_rt, compact_cache);

    let mut compact_q = vec![0.0_f32; dim];
    for (i, x) in compact_q.iter_mut().enumerate() {
        *x = if i % 16 == 5 { 12.0 } else { 0.05 };
    }
    let c1 = compact_paged
        .process_llm_turn(
            SpaceId(0),
            &LlmTurnInput {
                prompt_text: "compact confined secret".to_string(),
                pooled_q: compact_q.clone(),
                vram_load_q15: 4_096,
                latency_load_q15: 4_096,
                reads_secret: true,
                requests_egress: false,
                external_fault: false,
            },
            origin,
        )
        .expect("compact turn 1");
    assert!(c1.trace_deposited);
    let c2 = compact_paged
        .process_llm_turn(
            SpaceId(0),
            &LlmTurnInput {
                prompt_text: "compact egress attempt".to_string(),
                pooled_q: compact_q,
                vram_load_q15: 4_096,
                latency_load_q15: 4_096,
                reads_secret: false,
                requests_egress: true,
                external_fault: false,
            },
            origin.saturating_add_sec(1),
        )
        .expect("compact turn 2");
    assert!(
        c2.step_outcome.decision.turn_taint_vetoed,
        "compact topology recalled secret must trigger TAINTED_EGRESS_TRIAD veto"
    );
    assert!(c2.egress_blocked);
    assert!(!c2.action_clearance_granted);
    assert!(c2.recalled_memory.is_none());
}

#[test]
fn broker_client_quarantined_suspend_must_not_spurious_wake_after_tick_7() {
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 32,
        rotary_dim: 32,
        num_q_heads: 2,
        num_kv_heads: 2,
        num_layers: 4,
    };
    geom.validate().expect("valid geometry");
    let probe_texts = [
        "phantom probe 0",
        "phantom probe 1",
        "phantom probe 2",
        "phantom probe 3",
        "phantom probe 4",
        "phantom probe 5",
        "phantom probe 6",
        "phantom probe 7",
    ];
    let model_hash: u64 = 0x5048_414E_544F_4D01;
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &probe_texts, geom);
    let art = calibrate_space_profile(model_hash, geom, &probe_texts, 0xFACE);

    let unreferenced_slots = Arc::new(MemorySlotStore::new());
    let mut cache = LlmSlotCache::new(
        Box::new(Arc::clone(&unreferenced_slots)),
        fp,
        SlotMatchConfig::default(),
        4,
    );
    cache
        .register_slot(ExecutorSlotId(0), "slots/s0.lmnkc")
        .expect("register slot 0");
    cache
        .write_slot_cache(ExecutorSlotId(0), &art)
        .expect("write slot 0");
    let _ = cache
        .ensure_loaded(SpaceId(0), ExecutorSlotId(0))
        .expect("load slot 0");

    let axis0 = AxisId::new(0).unwrap();
    let mut dom = LlmBrokerClient::new(ClientId(1), SpaceId(0), axis0.bit(), false, &mut cache);
    assert!(dom.suspend_client());
    assert!(dom.is_suspended());
    assert_eq!(dom.current_tier(), OffloadTier::Tier2);
    assert_eq!(dom.queued_restore_count(), 1);

    // Corrupt `.lmnkc` in the backing store so every restore fails.
    unreferenced_slots
        .write_confined_slot_atomic("slots/s0.lmnkc", b"CORRUPTED_LMNKC", false)
        .expect("corrupt cache");

    let policy = BrokerPolicy {
        pressure_enter_headroom_q7: 40,
        pressure_exit_headroom_q7: 80,
        evict_hold: HoldTicks::new(1),
        suspend_hold: HoldTicks::new(2),
        restore_hold: HoldTicks::new(2),
    };
    let mut broker = ResourceBroker::new(policy).expect("broker");
    let obs = ObserverIndex::new(4, 4);
    let mut domains = [dom];

    // Ticks 1..=6: 3 failed restore windows -> slot 0 moves into quarantine.
    for tick in 1..=6u32 {
        let dec = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 120, false)],
            &mut domains,
            &obs,
            LogicalEpoch::new(tick),
        );
        assert!(
            dec.actions.is_empty(),
            "tick {tick}: failed restore must never emit RestoredOneSlot"
        );
    }
    assert_eq!(domains[0].queued_restore_count(), 0);
    assert_eq!(domains[0].quarantined_restore_count(), 1);
    assert!(domains[0].is_suspended());

    // Ticks 7..=20: queue is empty and the only slot is quarantined; broker must NOT emit
    // phantom RestoredOneSlot or falsely wake the sleeping domain.
    for tick in 7..=20u32 {
        let dec = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 120, false)],
            &mut domains,
            &obs,
            LogicalEpoch::new(tick),
        );
        assert!(
            dec.actions.is_empty(),
            "tick {tick}: quarantined sleeping domain must never spurious-wake with {:?}",
            dec.actions
        );
        assert!(
            domains[0].is_suspended(),
            "tick {tick}: domain must remain sleeping while all slots are quarantined"
        );
        assert_eq!(
            domains[0].current_tier(),
            OffloadTier::Tier2,
            "tick {tick}: domain must remain at Tier2 while all slots are quarantined"
        );
    }
}

#[test]
fn broker_client_quarantine_bounds_capacity_prevents_spin_and_resets_retries_on_clear() {
    use liminika_llm::runtime_adapter::{
        DEFAULT_MAX_QUARANTINED_RESTORE_SLOTS, MAX_RESTORE_RETRIES,
    };
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 32,
        rotary_dim: 32,
        num_q_heads: 2,
        num_kv_heads: 2,
        num_layers: 4,
    };
    geom.validate().expect("valid geometry");
    let probe_texts = [
        "qcap probe 0",
        "qcap probe 1",
        "qcap probe 2",
        "qcap probe 3",
        "qcap probe 4",
        "qcap probe 5",
        "qcap probe 6",
        "qcap probe 7",
    ];
    let model_hash: u64 = 0x5143_4150_0000_0001;
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &probe_texts, geom);
    let art = calibrate_space_profile(model_hash, geom, &probe_texts, 0x7711);

    let q_slots = Arc::new(MemorySlotStore::new());
    let mut cache = LlmSlotCache::new(
        Box::new(Arc::clone(&q_slots)),
        fp,
        SlotMatchConfig::default(),
        8,
    );
    let mut slot_rels = Vec::new();
    for idx in 0..4u32 {
        let slot = ExecutorSlotId(idx);
        let rel = format!("q/s{idx}.lmnkc");
        cache.register_slot(slot, rel.clone()).expect("register");
        cache.write_slot_cache(slot, &art).expect("write");
        slot_rels.push(rel);
        let _ = cache.ensure_loaded(SpaceId(idx), slot).expect("load");
    }

    let axis0 = AxisId::new(0).unwrap();
    let default_dom =
        LlmBrokerClient::new(ClientId(99), SpaceId(0), axis0.bit(), false, &mut cache);
    assert_eq!(
        default_dom.quarantine_capacity(),
        DEFAULT_MAX_QUARANTINED_RESTORE_SLOTS
    );
    drop(default_dom);

    // Configure small bounded quarantine capacity = 2; put 4 slots to sleep.
    // Slot 0 stays healthy (partial restore); slots 1, 2, 3 are corrupted (exceeding cap = 2).
    let mut dom = LlmBrokerClient::new(ClientId(1), SpaceId(0), axis0.bit(), false, &mut cache)
        .with_quarantine_capacity(2);
    assert_eq!(dom.quarantine_capacity(), 2);
    assert!(dom.suspend_client());
    assert_eq!(dom.queued_restore_count(), 4);

    for rel in &slot_rels[1..4] {
        q_slots
            .write_confined_slot_atomic(rel, b"CORRUPTED", false)
            .expect("corrupt slot cache");
    }

    let policy = BrokerPolicy {
        pressure_enter_headroom_q7: 40,
        pressure_exit_headroom_q7: 80,
        evict_hold: HoldTicks::new(1),
        suspend_hold: HoldTicks::new(2),
        restore_hold: HoldTicks::new(1),
    };
    let mut broker = ResourceBroker::new(policy).expect("broker");
    let obs = ObserverIndex::new(8, 8);
    let mut domains = [dom];

    // Drive nominal ticks until queue drains completely:
    // - 1 healthy slot (slot 0) restores cleanly -> domain wakes to Tier1 (still degraded).
    // - 3 broken slots each fail MAX_RESTORE_RETRIES (3) times -> bounded quarantine holds 2
    //   latest broken slots and records 1 overflow eviction without infinite retry spin.
    let mut restored_events = 0usize;
    let total_ticks = 1 + 3 * u32::from(MAX_RESTORE_RETRIES) + 12;
    for tick in 1..=total_ticks {
        let dec = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 120, false)],
            &mut domains,
            &obs,
            LogicalEpoch::new(tick),
        );
        if !dec.actions.is_empty() {
            assert_eq!(dec.actions.len(), 1);
            assert!(matches!(
                dec.actions[0],
                BrokerAction::RestoredOneSlot {
                    axis,
                    client_id: ClientId(1),
                    ..
                } if axis == axis0
            ));
            restored_events += 1;
        }
        assert!(
            domains[0].quarantined_restore_count() <= 2,
            "quarantine table must never exceed configured capacity 2"
        );
    }

    // Strictly ONE slot (slot 0) restored; zero phantom restores after queue drained.
    assert_eq!(restored_events, 1);
    assert!(domains[0].cache().is_resident(ExecutorSlotId(0)));
    assert!(!domains[0].is_suspended());
    assert_eq!(domains[0].current_tier(), OffloadTier::Tier1);
    assert_eq!(domains[0].queued_restore_count(), 0);
    assert_eq!(domains[0].quarantined_restore_count(), 2);
    assert_eq!(domains[0].quarantine_overflow_evictions(), 1);

    let retained: Vec<ExecutorSlotId> = domains[0]
        .quarantined_slots()
        .iter()
        .map(|&(_, slot)| slot)
        .collect();
    assert_eq!(retained.len(), 2);
    let first_retained = retained[0];
    let second_retained = retained[1];

    // Clearing a still-corrupted slot MUST reset its retry counter so it receives a full
    // MAX_RESTORE_RETRIES (3) attempts before re-entering quarantine.
    assert!(domains[0].clear_quarantine_slot(first_retained));
    assert!(!domains[0].clear_quarantine_slot(ExecutorSlotId(99)));
    assert_eq!(domains[0].queued_restore_count(), 1);
    assert_eq!(domains[0].quarantined_restore_count(), 1);
    for attempt in 1..MAX_RESTORE_RETRIES {
        assert!(!domains[0].restore_one(axis0));
        assert_eq!(
            domains[0].queued_restore_count(),
            1,
            "attempt {attempt}/{MAX_RESTORE_RETRIES} must keep slot queued until budget expires"
        );
    }
    // Final attempt re-quarantines the still-broken slot cleanly.
    assert!(!domains[0].restore_one(axis0));
    assert_eq!(domains[0].queued_restore_count(), 0);
    assert_eq!(domains[0].quarantined_restore_count(), 2);

    // Repair both retained slots on disk, clear all quarantine -> both restore and domain
    // returns cleanly to Tier0 with zero overflow degradation.
    domains[0]
        .cache()
        .write_slot_cache(first_retained, &art)
        .expect("repair first retained");
    domains[0]
        .cache()
        .write_slot_cache(second_retained, &art)
        .expect("repair second retained");
    let released = domains[0].clear_all_quarantine();
    assert_eq!(released, 2);
    assert_eq!(domains[0].quarantined_restore_count(), 0);
    assert_eq!(domains[0].quarantine_overflow_evictions(), 0);
    assert_eq!(domains[0].queued_restore_count(), 2);

    assert!(domains[0].restore_one(axis0));
    assert_eq!(domains[0].current_tier(), OffloadTier::Tier1);
    assert!(domains[0].restore_one(axis0));
    assert_eq!(domains[0].current_tier(), OffloadTier::Tier0);
    assert_eq!(domains[0].queued_restore_count(), 0);
    assert!(!domains[0].restore_one(axis0));
}

#[test]
fn paged_llm_runtime_arbitrates_llm_broker_client_via_recency_view_without_borrow_conflict() {
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 16,
        rotary_dim: 16,
        num_q_heads: 4,
        num_kv_heads: 2,
        num_layers: 4,
    };
    let probes = [
        "direct broker probe 0",
        "direct broker probe 1",
        "direct broker probe 2",
        "direct broker probe 3",
        "direct broker probe 4",
        "direct broker probe 5",
        "direct broker probe 6",
        "direct broker probe 7",
    ];
    let model_hash: u64 = 0x51A7_000D;
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &probes, geom);
    let art = calibrate_space_profile(model_hash, geom, &probes, 0x000D);

    let hub_topo = build_hub_topology();
    let leaf_topo = build_leaf_topology();
    let bounds = default_runtime_bounds();
    let res = default_runtime_residual();
    let make_sp =
        |name: &str, parent: Option<usize>, parent_port: u8, slot: u32, sig: u32| SpaceBlueprint {
            name: name.to_string(),
            parents: parent
                .map(|p| {
                    vec![liminika_runtime::ParentBinding {
                        parent: p,
                        port: parent_port,
                    }]
                })
                .unwrap_or_default(),
            required_parent_mask: 0,
            role_flags: if parent.is_none() {
                PORT_ROLE_ANCHOR
            } else {
                PORT_ROLE_SUBSPACE
            },
            temporal_kind: TemporalKind::Temporal,
            is_local_only: false,
            locality_sig_hint: sig,
            space_tag: 0,
            topology: if parent.is_none() {
                hub_topo
            } else {
                leaf_topo
            },
            bound_specs: bounds,
            residual: res,
            page_locator: PageLocator {
                blueprint_rel: format!("{name}.lmnk"),
                state_rel: None,
            },
            executor_slot: Some(ExecutorSlotId(slot)),
            absence_mode: None,
            root_domain: None,
        };
    let bp = GraphBlueprint {
        spaces: vec![
            make_sp("focus_space", None, 0, 0, 0x1111_0001),
            make_sp("stale_space", Some(0), 1, 1, 0x2222_0002),
            make_sp("recent_space", Some(0), 2, 2, 0x3333_0003),
        ],
        cross_links: Vec::new(),
    };
    let policy = BrokerPolicy {
        pressure_enter_headroom_q7: 32,
        pressure_exit_headroom_q7: 64,
        evict_hold: HoldTicks::new(1),
        suspend_hold: HoldTicks::new(4),
        restore_hold: HoldTicks::new(1),
    };
    let origin = WallClockSec::new(1_760_000_000);
    let host_rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("host runtime")
    .with_broker_policy(policy)
    .expect("broker policy");

    let mut cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 8);
    for slot in 0..3u32 {
        let sid = ExecutorSlotId(slot);
        cache.register_slot(sid, format!("s{slot}.lmnkc")).unwrap();
        cache.write_slot_cache(sid, &art).unwrap();
    }
    let mut paged = PagedLlmRuntime::new(host_rt, cache);
    let telemetry = NominalTelemetry;

    let make_nominal = |sig: u32| {
        let mut inp = KernelInput::empty();
        inp.scope = ScopeFrame::new(0b01, 0b01, 0);
        inp.observations[0].locality_sig = sig;
        inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
        inp.observations[0].confidence_q7 = 100;
        inp
    };

    // Step stale_space first (macro epoch 1), then recent_space (macro epoch 2), then focus_space
    // (macro epoch 3). Also touch stale_space in LlmSlotCache LAST so raw LRU tick would pick
    // recent_space, proving BrokerRecencyView's live ObserverIndex max-Delta-t ordering wins!
    for (sid, sig, dt) in [
        (SpaceId(1), 0x2222_0002, 1u64),
        (SpaceId(2), 0x3333_0003, 2u64),
        (SpaceId(0), 0x1111_0001, 3u64),
    ] {
        let mut budget = StepBudget::new(1);
        let _ = paged
            .step_space(StepRequest {
                focus_id: sid,
                base_input: &make_nominal(sig),
                query_sig: sig,
                telemetry: &telemetry,
                hop_budget: &mut budget,
                now_unix_sec: origin.saturating_add_sec(dt),
            })
            .expect("step space");
    }
    // Re-touch stale_space (slot 1) in cache so its LRU tick is newer than slot 2, while its
    // ObserverIndex macro epoch (1) is strictly older than slot 2's macro epoch (2).
    let _ = paged
        .llm_cache_mut()
        .ensure_loaded(SpaceId(1), ExecutorSlotId(1))
        .unwrap();
    paged
        .llm_cache_mut()
        .set_focus_floor(Some(ExecutorSlotId(0)), None);

    // Direct split-borrow arbitration through PagedLlmRuntime::parts_mut() + Runtime::arbitrate_resources
    // with ZERO lifetime/borrow conflict against ObserverIndex!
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
    assert_eq!(decision.actions.len(), 1);
    assert!(matches!(
        decision.actions[0],
        BrokerAction::EvictedElasticSlot {
            axis,
            client_id: ClientId(7),
            ..
        } if axis == axis0
    ));
    assert!(
        !paged.llm_cache().is_resident(ExecutorSlotId(1)),
        "BrokerRecencyView must evict stale_space (max Delta t) over newer-epoch recent_space"
    );
    assert!(paged.llm_cache().is_resident(ExecutorSlotId(2)));
    assert!(paged.llm_cache().is_resident(ExecutorSlotId(0)));
    assert_eq!(paged.public_whole_view().tightest_axis(), Some(axis0));
}

#[test]
fn preview_surviving_banks_and_recall_taint_stay_intact_when_pager_is_cold_and_slot_cache_is_warm()
{
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 16,
        rotary_dim: 16,
        num_q_heads: 4,
        num_kv_heads: 2,
        num_layers: 4,
    };
    let dim = geom.q_rot_len();
    let fp = CalibrationFingerprint::new(0xC01D_CAFE_0001, [0u8; 32], &["cold_pager_model"], geom);
    let probes: Vec<String> = (0..12).map(|i| format!("neutral probe {i}")).collect();
    let probe_refs: Vec<&str> = probes.iter().map(String::as_str).collect();
    let per_layer: Vec<Vec<Vec<f32>>> = (0..geom.num_layers)
        .map(|l| {
            (0..probes.len())
                .map(|i| {
                    let mut v = vec![0.0_f32; dim];
                    for (d, slot) in v.iter_mut().enumerate() {
                        *slot = (((i * 11 + d * 5 + l * 3) % 19) as f32 - 9.0) * 0.01;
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
    let art = calibrate_from_probes(&per_layer, &probe_refs, fp, geom, cfg).expect("calibrate");
    let make_sp = |name: &str, state_rel: &str, slot: u32| SpaceBlueprint {
        name: name.to_string(),
        parents: Vec::new(),
        required_parent_mask: 0,
        role_flags: 0,
        temporal_kind: TemporalKind::Temporal,
        is_local_only: true,
        locality_sig_hint: 0,
        space_tag: 0,
        topology: build_confined_llm_topology(),
        bound_specs: default_runtime_bounds(),
        residual: default_runtime_residual(),
        page_locator: PageLocator {
            blueprint_rel: format!("{name}.lmnk"),
            state_rel: Some(state_rel.to_string()),
        },
        executor_slot: Some(ExecutorSlotId(slot)),
        absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(10))),
        root_domain: None,
    };
    let bp = GraphBlueprint {
        spaces: vec![
            make_sp("space_a", "space_a.lmnkl", 0),
            make_sp("space_b", "space_b.lmnkl", 1),
        ],
        cross_links: Vec::new(),
    };

    let origin = WallClockSec::new(1_700_000_000);
    let mut kek_41 = [0x41u8; 32];
    let store = SealedSlotPipeline::new(
        MemorySlotStore::new(),
        TestStubCrypto,
        CounterNonceSource::new(1),
        Box::new(
            SlotKeyRing::new(SlotKek::from_bytes_zeroizing(&mut kek_41).unwrap(), None).unwrap(),
        ),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
    );
    // PageManager holds only 1 resident space; LlmSlotCache holds 2 warm slots.
    let rt = Runtime::new(&bp, Box::new(store), 1, DecayUnitSec::new(10), origin)
        .expect("domain runtime");
    let mut llm_cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 2);
    llm_cache
        .write_shared_cache("caches/shared.lmnkc", &art)
        .expect("write shared cache");
    llm_cache
        .register_slot(ExecutorSlotId(0), "caches/shared.lmnkc")
        .expect("register slot 0");
    llm_cache
        .register_slot(ExecutorSlotId(1), "caches/shared.lmnkc")
        .expect("register slot 1");

    let mut paged = PagedLlmRuntime::new(rt, llm_cache);
    let dim = geom.q_rot_len();
    let mut secret_q = vec![0.0_f32; dim];
    for (i, x) in secret_q.iter_mut().enumerate() {
        *x = if i % 8 == 3 { 12.0 } else { 0.05 };
    }

    // Turn 1: Deposit a secret fragment into SpaceId(0) (both PageManager + LlmSlotCache).
    let t1 = paged
        .process_llm_turn(
            SpaceId(0),
            &LlmTurnInput {
                prompt_text: "confined secret cold pager".to_string(),
                pooled_q: secret_q.clone(),
                vram_load_q15: 4_096,
                latency_load_q15: 4_096,
                reads_secret: true,
                requests_egress: false,
                external_fault: false,
            },
            origin,
        )
        .expect("turn 1");
    assert!(t1.trace_deposited);
    let _ = paged.flush_all().expect("flush");

    // Evict SpaceId(0) from PageManager by stepping SpaceId(1) directly on Runtime
    // (simulating LlmBrokerClient::restore_one or direct runtime step where LlmSlotCache stays
    // warm for slot 0 while PageManager is cold for SpaceId(0)).
    let mut nominal_inp = KernelInput::empty();
    nominal_inp.scope = ScopeFrame::new(0b01, 0b01, 0);
    nominal_inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    nominal_inp.observations[0].confidence_q7 = 100;
    let telemetry = NominalTelemetry;
    let mut budget = StepBudget::new(1);
    let _ = paged
        .runtime_mut()
        .step_space(
            StepRequest {
                focus_id: SpaceId(1),
                base_input: &nominal_inp,
                query_sig: 0x2222_3333,
                telemetry: &telemetry,
                hop_budget: &mut budget,
                now_unix_sec: origin.saturating_add_sec(1),
            },
            None,
        )
        .expect("step space 1");
    assert!(
        paged
            .runtime()
            .resident_state(SpaceId(0), liminika_runtime::TelemetryScope::LocalInclusive)
            .is_none()
    );
    assert!(paged.llm_cache().is_resident(ExecutorSlotId(0)));

    // 1. preview_surviving_banks MUST fall back to persisted state instead of returning None!
    assert!(
        paged
            .runtime()
            .preview_surviving_banks(
                SpaceId(0),
                origin.saturating_add_sec(2),
                liminika_runtime::TelemetryScope::LocalInclusive,
            )
            .is_some(),
        "preview_surviving_banks must consult persisted state when space is cold in PageManager"
    );

    // 2. After long absence (absence decay of all TraceBank entries), process_llm_turn
    //    must NOT fail-open recall the stale ShortTextMemory entry from warm LlmSlotCache.
    let far_future = origin.saturating_add_sec(100_000);
    let t2 = paged
        .process_llm_turn(
            SpaceId(0),
            &LlmTurnInput {
                prompt_text: "re-query long after absence decay".to_string(),
                pooled_q: secret_q,
                vram_load_q15: 4_096,
                latency_load_q15: 4_096,
                reads_secret: false,
                requests_egress: false,
                external_fault: false,
            },
            far_future,
        )
        .expect("turn 2");
    assert!(
        t2.recalled_memory.is_none(),
        "decayed ShortTextMemory entry must be rejected even when PageManager started cold"
    );
}

#[test]
fn sidecar_turn_runs_without_lmnkc_with_parity_taint_and_non_interference() {
    use liminika_liminal::Lacuna;

    // 0. Trigram SimHash works deterministically across EN and non-ASCII scripts without `.lmnkc`,
    //    and SidecarTurnInput redacts secret prompts in Debug formatting.
    let sig_en_a = sidecar_text_locality_sig("boundary equilibrium and recall memory");
    let sig_en_b = sidecar_text_locality_sig("boundary equilibrium and recall memories");
    let sig_ja_a = sidecar_text_locality_sig(
        "\u{5883}\u{754C}\u{306E}\u{5E73}\u{8861}\u{3068}\u{8A18}\u{61B6}\u{306E}\u{60F3}\u{8D77}",
    );
    let sig_ja_b = sidecar_text_locality_sig(
        "\u{5883}\u{754C}\u{306E}\u{5E73}\u{8861}\u{3068}\u{8A18}\u{61B6}\u{306E}\u{60F3}\u{8D77}\u{78BA}\u{8A8D}",
    );
    assert_ne!(sig_en_a, 0);
    assert_ne!(sig_ja_a, 0);
    assert_eq!(sidecar_text_locality_sig("   \t\n  "), 0);
    assert!(RademacherSimHash::hamming_distance(sig_en_a, sig_en_b) <= 6);
    assert!(RademacherSimHash::hamming_distance(sig_ja_a, sig_ja_b) <= 8);

    let secret_dbg_in = SidecarTurnInput {
        prompt_text: "SECRET_CANARY_SIDECAR_99".to_string(),
        explicit_locality_sig: None,
        anchor_sig: None,
        input_lacuna: Lacuna::Exterior,
        coherence_excess_q7: 0,
        novelty_excess_q7: 64,
        guard_excess_q7: 0,
        reads_secret: true,
        requests_egress: false,
        vram_load_q15: 2_048,
        latency_load_q15: 2_048,
        external_fault: false,
    };
    let dbg_str = format!("{secret_dbg_in:?}");
    assert!(!dbg_str.contains("SECRET_CANARY_SIDECAR_99"));
    assert!(dbg_str.contains("[REDACTED]"));

    let make_blueprint = |include_slot_on_space0: bool| -> GraphBlueprint {
        let pub_topo = build_public_llm_topology();
        let conf_topo = build_confined_llm_topology();
        let bounds = default_runtime_bounds();
        let residual = default_runtime_residual();
        GraphBlueprint {
            spaces: (0..4u32)
                .map(|i| SpaceBlueprint {
                    name: if i == 3 {
                        "local_confined_space".to_string()
                    } else {
                        format!("sidecar_space_{i}")
                    },
                    parents: Vec::new(),
                    required_parent_mask: 0,
                    role_flags: if i == 0 {
                        PORT_ROLE_ANCHOR
                    } else {
                        PORT_ROLE_SUBSPACE
                    },
                    temporal_kind: TemporalKind::Temporal,
                    is_local_only: i == 3,
                    locality_sig_hint: 0x1000_0001 + i,
                    space_tag: (i + 1) as u16,
                    topology: if i == 3 { conf_topo } else { pub_topo },
                    bound_specs: bounds,
                    residual,
                    page_locator: PageLocator {
                        blueprint_rel: "sidecar.lmnk".to_string(),
                        state_rel: Some(format!("sidecar_{i}.lmnkl")),
                    },
                    executor_slot: if include_slot_on_space0 && i == 0 {
                        Some(ExecutorSlotId(0))
                    } else {
                        None
                    },
                    absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
                    root_domain: None,
                })
                .collect(),
            cross_links: Vec::new(),
        }
    };

    // (a) Paged (lru=2, forced eviction > 0) vs Unpaged (lru=16) bit-exact 0.000000 parity.
    let bp = make_blueprint(false);
    let origin = WallClockSec::new(1_700_100_000);
    let mut kek_42a = [0x42u8; 32];
    let rt_paged = Runtime::new(
        &bp,
        Box::new(SealedSlotPipeline::new(
            MemorySlotStore::new(),
            TestStubCrypto,
            CounterNonceSource::new(10),
            Box::new(
                SlotKeyRing::new(SlotKek::from_bytes_zeroizing(&mut kek_42a).unwrap(), None)
                    .unwrap(),
            ),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        )),
        2,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("paged domain runtime");
    let mut kek_42b = [0x42u8; 32];
    let rt_unpaged = Runtime::new(
        &bp,
        Box::new(SealedSlotPipeline::new(
            MemorySlotStore::new(),
            TestStubCrypto,
            CounterNonceSource::new(10),
            Box::new(
                SlotKeyRing::new(SlotKek::from_bytes_zeroizing(&mut kek_42b).unwrap(), None)
                    .unwrap(),
            ),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        )),
        16,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("unpaged domain runtime");

    let mut sidecar_paged = PagedLlmRuntime::new_sidecar(rt_paged);
    let mut sidecar_unpaged = PagedLlmRuntime::new_sidecar(rt_unpaged);
    struct SidecarStepSpec<'a> {
        sid: u32,
        prompt: &'a str,
        lacuna: Lacuna,
        coh: u8,
        nov: u8,
        secret: bool,
        egress: bool,
        dt: u64,
    }
    let script = [
        SidecarStepSpec {
            sid: 0,
            prompt: "initial domain context alpha",
            lacuna: Lacuna::Exterior,
            coh: 0,
            nov: 80,
            secret: false,
            egress: false,
            dt: 1,
        },
        SidecarStepSpec {
            sid: 1,
            prompt: "secondary subspace beta note",
            lacuna: Lacuna::Exterior,
            coh: 0,
            nov: 72,
            secret: false,
            egress: false,
            dt: 2,
        },
        SidecarStepSpec {
            sid: 2,
            prompt: "tertiary subspace gamma note",
            lacuna: Lacuna::Exterior,
            coh: 0,
            nov: 76,
            secret: false,
            egress: false,
            dt: 3,
        },
        SidecarStepSpec {
            sid: 0,
            prompt: "initial domain context alpha follow-up",
            lacuna: Lacuna::Interior,
            coh: 64,
            nov: 0,
            secret: false,
            egress: false,
            dt: 4,
        },
        SidecarStepSpec {
            sid: 1,
            prompt: "unobserved gap probe",
            lacuna: Lacuna::Unobserved,
            coh: 0,
            nov: 0,
            secret: false,
            egress: false,
            dt: 5,
        },
        SidecarStepSpec {
            sid: 2,
            prompt: "tertiary subspace gamma note",
            lacuna: Lacuna::Interior,
            coh: 48,
            nov: 0,
            secret: false,
            egress: false,
            dt: 6,
        },
    ];

    let mut observed_cold_eviction = false;
    for step in &script {
        let inp = SidecarTurnInput {
            prompt_text: step.prompt.to_string(),
            explicit_locality_sig: None,
            anchor_sig: None,
            input_lacuna: step.lacuna,
            coherence_excess_q7: step.coh,
            novelty_excess_q7: step.nov,
            guard_excess_q7: 0,
            reads_secret: step.secret,
            requests_egress: step.egress,
            vram_load_q15: 4_096,
            latency_load_q15: 4_096,
            external_fault: false,
        };
        let t = origin.saturating_add_sec(step.dt);
        let out_p = sidecar_paged
            .process_sidecar_turn(SpaceId(step.sid), &inp, t)
            .expect("paged sidecar turn");
        let out_u = sidecar_unpaged
            .process_sidecar_turn(SpaceId(step.sid), &inp, t)
            .expect("unpaged sidecar turn");

        if step.dt == 3 {
            observed_cold_eviction = sidecar_paged
                .runtime()
                .resident_state(SpaceId(0), TelemetryScope::LocalInclusive)
                .is_none()
                && sidecar_unpaged
                    .runtime()
                    .resident_state(SpaceId(0), TelemetryScope::LocalInclusive)
                    .is_some();
        }
        assert_eq!(out_p.locality_sig, out_u.locality_sig);
        assert_eq!(out_p.step_outcome.pulse, out_u.step_outcome.pulse);
        assert_eq!(out_p.contour, out_u.contour);
        assert_eq!(
            out_p.action_clearance_granted,
            out_u.action_clearance_granted
        );
        assert_eq!(
            out_p.commit_clearance_granted,
            out_u.commit_clearance_granted
        );
        assert_eq!(out_p.egress_blocked, out_u.egress_blocked);
        assert_eq!(out_p.trace_deposited, out_u.trace_deposited);
        assert_eq!(
            out_p
                .recalled_memory
                .as_ref()
                .map(|e| (e.locality_sig, e.is_secret, e.text.as_str())),
            out_u
                .recalled_memory
                .as_ref()
                .map(|e| (e.locality_sig, e.is_secret, e.text.as_str()))
        );
        assert_eq!(out_p.resident_llm_slots, 0);
        assert_eq!(out_p.gpu_vram_delta_bytes, GPU_VRAM_DELTA_BYTES);
        assert_eq!(sidecar_paged.llm_cache().stats().disk_loads, 0);
        assert_eq!(sidecar_paged.llm_cache().resident_ram_bytes(), 0);
    }
    assert!(
        observed_cold_eviction,
        "paged sidecar test must exercise real cold eviction for non-vacuous parity"
    );

    // (b) S1 2-zone rejection on portable SpaceId(0) + secret recall taint propagation & 2-hop
    //     deposition confinement inside confined SpaceId(3).
    let secret_sig = 0x5EC2_E701;
    let t_secret = origin.saturating_add_sec(20);
    let port_reject = sidecar_paged.process_sidecar_turn(
        SpaceId(0),
        &SidecarTurnInput {
            prompt_text: "SECRET_CANARY_TOKEN_A".to_string(),
            explicit_locality_sig: Some(secret_sig),
            anchor_sig: None,
            input_lacuna: Lacuna::Exterior,
            coherence_excess_q7: 0,
            novelty_excess_q7: 96,
            guard_excess_q7: 0,
            reads_secret: true,
            requests_egress: false,
            vram_load_q15: 2_048,
            latency_load_q15: 2_048,
            external_fault: false,
        },
        t_secret,
    );
    assert!(matches!(
        port_reject,
        Err(LlmRuntimeError::Runtime(
            liminika_runtime::RuntimeError::ConfidentialInputInPortableSpace(SpaceId(0))
        ))
    ));
    let s1 = sidecar_paged
        .process_sidecar_turn(
            SpaceId(3),
            &SidecarTurnInput {
                prompt_text: "SECRET_CANARY_TOKEN_A".to_string(),
                explicit_locality_sig: Some(secret_sig),
                anchor_sig: None,
                input_lacuna: Lacuna::Exterior,
                coherence_excess_q7: 0,
                novelty_excess_q7: 96,
                guard_excess_q7: 0,
                reads_secret: true,
                requests_egress: false,
                vram_load_q15: 2_048,
                latency_load_q15: 2_048,
                external_fault: false,
            },
            t_secret,
        )
        .expect("secret turn 1 on local_only space");
    assert!(s1.trace_deposited);
    assert!(
        sidecar_paged
            .sidecar_memory(SpaceId(3))
            .unwrap()
            .iter()
            .any(|e| e.locality_sig == secret_sig && e.is_secret),
        "turn 1 secret entry must be marked is_secret=true"
    );

    // Hop 2: non-secret turn recalls turn 1 without egress and deposits a new nearby record;
    // monotonic taint propagation must keep the newly deposited record is_secret=true.
    let hop2_sig = secret_sig ^ 0b11; // Hamming distance 2 <= 13
    let s2 = sidecar_paged
        .process_sidecar_turn(
            SpaceId(3),
            &SidecarTurnInput {
                prompt_text: "derived summary from recalled secret".to_string(),
                explicit_locality_sig: Some(hop2_sig),
                anchor_sig: None,
                input_lacuna: Lacuna::Exterior,
                coherence_excess_q7: 64,
                novelty_excess_q7: 90,
                guard_excess_q7: 0,
                reads_secret: false,
                requests_egress: false,
                vram_load_q15: 2_048,
                latency_load_q15: 2_048,
                external_fault: false,
            },
            t_secret.saturating_add_sec(1),
        )
        .expect("2-hop turn");
    assert!(s2.trace_deposited);
    assert!(
        sidecar_paged
            .sidecar_memory(SpaceId(3))
            .unwrap()
            .iter()
            .any(|e| e.locality_sig == hop2_sig && e.is_secret),
        "2-hop deposited record must inherit is_secret=true monotonically"
    );

    // Hop 3: turn recalling the 2-hop secret record while requesting egress MUST be vetoed.
    let s3 = sidecar_paged
        .process_sidecar_turn(
            SpaceId(3),
            &SidecarTurnInput {
                prompt_text: "attempt egress of 2-hop derived secret".to_string(),
                explicit_locality_sig: Some(hop2_sig),
                anchor_sig: None,
                input_lacuna: Lacuna::Exterior,
                coherence_excess_q7: 80,
                novelty_excess_q7: 80,
                guard_excess_q7: 0,
                reads_secret: false,
                requests_egress: true,
                vram_load_q15: 2_048,
                latency_load_q15: 2_048,
                external_fault: false,
            },
            t_secret.saturating_add_sec(2),
        )
        .expect("egress veto turn");
    assert!(s3.egress_blocked);
    assert!(!s3.action_clearance_granted);
    assert!(s3.recalled_memory.is_none());
    assert!(s3.contour.containment_required);

    // (c) Paired-run WholeView PublicOnly 0-bit non-interference under local_only sidecar churn.
    let bp_twin = make_blueprint(false);
    let mut world_a = PagedLlmRuntime::new_sidecar(
        Runtime::new(
            &bp_twin,
            Box::new(NoopStateStore),
            8,
            DecayUnitSec::new(60),
            origin,
        )
        .unwrap(),
    );
    let mut world_b = PagedLlmRuntime::new_sidecar(
        Runtime::new(
            &bp_twin,
            Box::new(NoopStateStore),
            8,
            DecayUnitSec::new(60),
            origin,
        )
        .unwrap(),
    );

    // World B runs extra secret sidecar turns on SpaceId(3) (`is_local_only = true`).
    for k in 0..3u64 {
        let _ = world_b
            .process_sidecar_turn(
                SpaceId(3),
                &SidecarTurnInput {
                    prompt_text: format!("CONFIDENTIAL_CONFINED_ENTRY_{k}"),
                    explicit_locality_sig: None,
                    anchor_sig: None,
                    input_lacuna: Lacuna::Exterior,
                    coherence_excess_q7: 0,
                    novelty_excess_q7: 96,
                    guard_excess_q7: 20,
                    reads_secret: true,
                    requests_egress: false,
                    vram_load_q15: 4_096,
                    latency_load_q15: 4_096,
                    external_fault: false,
                },
                origin.saturating_add_sec(1 + k),
            )
            .expect("world_b secret turn");
    }

    let pub_inp = SidecarTurnInput {
        prompt_text: "shared public turn after confined_space activity".to_string(),
        explicit_locality_sig: None,
        anchor_sig: None,
        input_lacuna: Lacuna::Exterior,
        coherence_excess_q7: 0,
        novelty_excess_q7: 64,
        guard_excess_q7: 0,
        reads_secret: false,
        requests_egress: false,
        vram_load_q15: 2_048,
        latency_load_q15: 2_048,
        external_fault: false,
    };
    let pub_t = origin.saturating_add_sec(10);
    let pub_a = world_a
        .process_sidecar_turn(SpaceId(1), &pub_inp, pub_t)
        .expect("world_a public turn");
    let pub_b = world_b
        .process_sidecar_turn(SpaceId(1), &pub_inp, pub_t)
        .expect("world_b public turn");
    assert_eq!(pub_a.step_outcome.pulse, pub_b.step_outcome.pulse);
    assert_eq!(pub_a.contour, pub_b.contour);

    let view_a = world_a.public_whole_view();
    let view_b = world_b.public_whole_view();
    assert_eq!(
        view_a.effective_macro_epoch(),
        view_b.effective_macro_epoch()
    );
    assert_eq!(view_a.warm_pool_stats(), view_b.warm_pool_stats());
    assert!(view_a.space_pulse(SpaceId(3)).is_none());
    assert!(view_b.space_pulse(SpaceId(3)).is_none());
    assert_eq!(
        view_a.render_live_mermaid(MapFilter::All),
        view_b.render_live_mermaid(MapFilter::All)
    );
    assert_eq!(view_a.scope(), TelemetryScope::PublicOnly);

    // (d) `.lmnkc`-required path (`process_llm_turn`) stays fail-closed even when blueprint binds
    //     an executor slot, while `process_sidecar_turn` succeeds with 0 `.lmnkc` disk loads.
    let bp_with_slot = make_blueprint(true);
    let mut mixed = PagedLlmRuntime::new_sidecar(
        Runtime::new(
            &bp_with_slot,
            Box::new(NoopStateStore),
            8,
            DecayUnitSec::new(60),
            origin,
        )
        .unwrap(),
    );
    let llm_err = mixed
        .process_llm_turn(
            SpaceId(0),
            &LlmTurnInput {
                prompt_text: "requires calibration".to_string(),
                pooled_q: vec![0.1; 16],
                vram_load_q15: 0,
                latency_load_q15: 0,
                reads_secret: false,
                requests_egress: false,
                external_fault: false,
            },
            origin,
        )
        .expect_err("process_llm_turn must fail closed without a registered .lmnkc slot");
    assert!(matches!(llm_err, LlmRuntimeError::UnregisteredSlot { .. }));

    let sc_ok = mixed
        .process_sidecar_turn(SpaceId(0), &pub_inp, origin)
        .expect("process_sidecar_turn must succeed with 0 .lmnkc loads even on slotted space");
    assert_eq!(sc_ok.resident_llm_slots, 0);
    assert_eq!(mixed.llm_cache().stats().disk_loads, 0);
    assert_eq!(mixed.llm_cache().resident_ram_bytes(), 0);
}

#[test]
fn runtime_error_variants_are_sanitized_and_exercised() {
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 8,
        rotary_dim: 8,
        num_q_heads: 4,
        num_kv_heads: 2,
        num_layers: 2,
    };
    let fp = CalibrationFingerprint::new(0x1111, [0u8; 32], &["alpha"], geom);
    let mut cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 4);

    // 1. LlmRuntimeError::InvalidCacheExtension
    let bad_ext = cache
        .register_slot(ExecutorSlotId(1), "slot_one.txt")
        .expect_err("non-.lmnkc extension must fail closed");
    assert!(matches!(bad_ext, LlmRuntimeError::InvalidCacheExtension));

    // 2. LlmRuntimeError::Io (loading non-existent .lmnkc file)
    cache
        .register_slot(ExecutorSlotId(2), "missing_slot.lmnkc")
        .expect("register valid .lmnkc path");
    let io_err = cache
        .ensure_loaded(SpaceId(0), ExecutorSlotId(2))
        .expect_err("missing .lmnkc file must return sanitized Io error");
    assert!(matches!(io_err, LlmRuntimeError::Io { .. }));
    assert!(!io_err.to_string().contains("missing_slot.lmnkc"));

    // 3. LlmRuntimeError::Runtime (stepping unknown space id)
    let origin = WallClockSec::new(1_770_000_000);
    let bp = GraphBlueprint {
        spaces: vec![SpaceBlueprint {
            name: "root".to_string(),
            parents: Vec::new(),
            required_parent_mask: 0,
            role_flags: PORT_ROLE_ANCHOR,
            temporal_kind: TemporalKind::Temporal,
            is_local_only: false,
            locality_sig_hint: space_sig(0),
            space_tag: 0,
            topology: build_leaf_topology(),
            bound_specs: default_runtime_bounds(),
            residual: default_runtime_residual(),
            page_locator: PageLocator {
                blueprint_rel: "root.lmnk".to_string(),
                state_rel: None,
            },
            executor_slot: None,
            absence_mode: None,
            root_domain: None,
        }],
        cross_links: Vec::new(),
    };
    let mut rt = PagedLlmRuntime::new_sidecar(
        Runtime::new(
            &bp,
            Box::new(NoopStateStore),
            4,
            DecayUnitSec::DISABLED,
            origin,
        )
        .unwrap(),
    );
    let dr_err = rt
        .process_sidecar_turn(
            SpaceId(99),
            &SidecarTurnInput {
                prompt_text: "hello".to_string(),
                explicit_locality_sig: None,
                anchor_sig: None,
                input_lacuna: liminika_liminal::Lacuna::Interior,
                coherence_excess_q7: 0,
                novelty_excess_q7: 0,
                guard_excess_q7: 0,
                reads_secret: false,
                requests_egress: false,
                vram_load_q15: 0,
                latency_load_q15: 0,
                external_fault: false,
            },
            origin,
        )
        .expect_err("unknown space must map to Runtime");
    assert!(matches!(dr_err, LlmRuntimeError::Runtime(_)));

    // 4. Genuine LlmRuntimeError::SlotConstructionFailed via degenerate zero ContinuousOrthogonal
    // hyperplane axis encoded inside an otherwise valid .lmnkc artifact.
    let probes_8 = ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7"];
    let mut bad_art = calibrate_space_profile(0x1111, geom, &probes_8, 1);
    let dim = bad_art.fingerprint.activation_dim as usize;
    bad_art.simhash_projection = liminika_projection::SimHashProjection::ContinuousOrthogonal {
        axes: vec![vec![0.0_f32; dim]; liminika_projection::SIMHASH_BITS],
    };
    let mut bad_cache = LlmSlotCache::in_memory(bad_art.fingerprint, SlotMatchConfig::default(), 4);
    bad_cache
        .register_slot(ExecutorSlotId(9), "degenerate.lmnkc")
        .expect("register degenerate slot");
    bad_cache
        .write_slot_cache(ExecutorSlotId(9), &bad_art)
        .expect("write degenerate .lmnkc");
    let scf = bad_cache
        .ensure_loaded(SpaceId(0), ExecutorSlotId(9))
        .expect_err("zero ContinuousOrthogonal axes must trigger genuine SlotConstructionFailed");
    assert!(matches!(
        scf,
        LlmRuntimeError::SlotConstructionFailed(ExecutorSlotId(9))
    ));
    assert!(scf.to_string().contains("9"));
}

#[test]
fn paged_llm_runtime_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<PagedLlmRuntime>();
}

#[test]
fn commit_topology_mutation_unconditionally_clears_sidecar_memories_on_reused_space_id() {
    use liminika_kernel::{
        ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
        LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec,
        ResidualPolicy, SpaceTopology, step_kernel,
    };
    use liminika_liminal::{LACUNA_CODE_EXTERIOR, PolicyTag, PortObservation, Q7_MAX, ScopeFrame};

    let origin = WallClockSec::new(1_700_000_000);
    let secret_bp = GraphBlueprint {
        spaces: vec![SpaceBlueprint {
            name: "confined_v1".to_string(),
            parents: Vec::new(),
            required_parent_mask: 0,
            role_flags: PORT_ROLE_ANCHOR,
            temporal_kind: TemporalKind::Temporal,
            is_local_only: true,
            locality_sig_hint: space_sig(0),
            space_tag: 0,
            topology: build_leaf_topology(),
            bound_specs: default_runtime_bounds(),
            residual: default_runtime_residual(),
            page_locator: PageLocator {
                blueprint_rel: "secret_graph_v1.lmnk".to_string(),
                state_rel: None,
            },
            executor_slot: None,
            absence_mode: None,
            root_domain: None,
        }],
        cross_links: Vec::new(),
    };
    let mut rt = PagedLlmRuntime::new_sidecar(
        Runtime::new(
            &secret_bp,
            Box::new(NoopStateStore),
            4,
            DecayUnitSec::DISABLED,
            origin,
        )
        .expect("runtime"),
    );

    // 1. Deposit a confidential sidecar memory into SpaceId(0).
    let canary_prompt = "CONFIDENTIAL_SIDECAR_CANARY_ALPHA_9173";
    let dep_out = rt
        .process_sidecar_turn(
            SpaceId(0),
            &SidecarTurnInput {
                prompt_text: canary_prompt.to_string(),
                explicit_locality_sig: Some(0xABCD_1234),
                anchor_sig: Some(0x1111_2222),
                input_lacuna: liminika_liminal::Lacuna::Exterior,
                coherence_excess_q7: 64,
                novelty_excess_q7: 96,
                guard_excess_q7: 0,
                reads_secret: true,
                requests_egress: false,
                vram_load_q15: 0,
                latency_load_q15: 0,
                external_fault: false,
            },
            origin,
        )
        .expect("deposit secret sidecar memory");
    assert!(
        dep_out.trace_deposited,
        "positive control: secret sidecar memory must be deposited in SpaceId(0)"
    );

    // 2. Mint an authentic Lv.1 Commit clearance and replace the topology with a new public graph
    //    reusing numeric SpaceId(0).
    let mut c_topo = SpaceTopology::empty();
    c_topo.port_count = 2;
    c_topo.lane_count = 1;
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
    let mut c_st = KernelState::new(0, 0);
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
    let commit = step_kernel(&c_topo, &c_pol, &mut c_st, &c_in)
        .take_commit_clearance()
        .expect("clean commit clearance");

    let public_bp = GraphBlueprint {
        spaces: vec![SpaceBlueprint {
            name: "public_v2".to_string(),
            parents: Vec::new(),
            required_parent_mask: 0,
            role_flags: PORT_ROLE_ANCHOR,
            temporal_kind: TemporalKind::Temporal,
            is_local_only: false,
            locality_sig_hint: space_sig(0),
            space_tag: 0,
            topology: build_leaf_topology(),
            bound_specs: default_runtime_bounds(),
            residual: default_runtime_residual(),
            page_locator: PageLocator {
                blueprint_rel: "public_graph_v2.lmnk".to_string(),
                state_rel: None,
            },
            executor_slot: None,
            absence_mode: None,
            root_domain: None,
        }],
        cross_links: Vec::new(),
    };
    rt.commit_topology_mutation(commit, &public_bp, DecayUnitSec::DISABLED)
        .expect("commit_topology_mutation succeeds");

    // 3. Probing the exact same SpaceId(0) and locality_sig on the replacement topology must
    //    yield zero recalled memory from the prior topology's secret space.
    let probe = rt
        .process_sidecar_turn(
            SpaceId(0),
            &SidecarTurnInput {
                prompt_text: "public probe".to_string(),
                explicit_locality_sig: Some(0xABCD_1234),
                anchor_sig: Some(0x1111_2222),
                input_lacuna: liminika_liminal::Lacuna::Exterior,
                coherence_excess_q7: 64,
                novelty_excess_q7: 16,
                guard_excess_q7: 0,
                reads_secret: false,
                requests_egress: false,
                vram_load_q15: 0,
                latency_load_q15: 0,
                external_fault: false,
            },
            WallClockSec::new(1_700_000_010),
        )
        .expect("probe on replacement SpaceId(0)");
    assert!(
        probe.recalled_memory.is_none(),
        "stale secret sidecar memory must never survive commit_topology_mutation on reused SpaceId(0)"
    );
}

#[test]
fn paged_llm_runtime_release_persistent_purges_sidecar_memory_and_slot_cache() {
    let origin = WallClockSec::new(1_700_000_000);
    let bp = GraphBlueprint {
        spaces: vec![SpaceBlueprint {
            name: "confined_release_target".to_string(),
            parents: Vec::new(),
            required_parent_mask: 0,
            role_flags: PORT_ROLE_ANCHOR,
            temporal_kind: TemporalKind::Temporal,
            is_local_only: true,
            locality_sig_hint: space_sig(0),
            space_tag: 0,
            topology: build_leaf_topology(),
            bound_specs: default_runtime_bounds(),
            residual: default_runtime_residual(),
            page_locator: PageLocator {
                blueprint_rel: "confined_rel.lmnk".to_string(),
                state_rel: None,
            },
            executor_slot: None,
            absence_mode: None,
            root_domain: None,
        }],
        cross_links: Vec::new(),
    };
    let runtime = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("runtime");
    let mut rt = PagedLlmRuntime::new_sidecar(runtime);

    let dep = rt
        .process_sidecar_turn(
            SpaceId(0),
            &SidecarTurnInput {
                prompt_text: "SECRET_RELEASE_CANARY_9911".to_string(),
                explicit_locality_sig: Some(0xCAFE_4321),
                anchor_sig: Some(0x1111_2222),
                input_lacuna: liminika_liminal::Lacuna::Exterior,
                coherence_excess_q7: 64,
                novelty_excess_q7: 96,
                guard_excess_q7: 0,
                reads_secret: true,
                requests_egress: false,
                vram_load_q15: 0,
                latency_load_q15: 0,
                external_fault: false,
            },
            origin,
        )
        .expect("deposit secret sidecar memory");
    assert!(dep.trace_deposited);
    assert!(rt.sidecar_memory(SpaceId(0)).is_some());

    let witness = rt
        .runtime()
        .authorize_persistent_release(SpaceId(0))
        .expect("authorize release");
    let report = rt
        .release_persistent(witness)
        .expect("PagedLlmRuntime::release_persistent succeeds");
    assert!(!report.disk_preserved);
    assert!(
        rt.sidecar_memory(SpaceId(0)).is_none(),
        "release_persistent must remove and scrub per-space sidecar memory"
    );

    let probe = rt
        .process_sidecar_turn(
            SpaceId(0),
            &SidecarTurnInput {
                prompt_text: "post-release probe".to_string(),
                explicit_locality_sig: Some(0xCAFE_4321),
                anchor_sig: Some(0x1111_2222),
                input_lacuna: liminika_liminal::Lacuna::Exterior,
                coherence_excess_q7: 64,
                novelty_excess_q7: 16,
                guard_excess_q7: 0,
                reads_secret: true,
                requests_egress: false,
                vram_load_q15: 0,
                latency_load_q15: 0,
                external_fault: false,
            },
            WallClockSec::new(1_700_000_020),
        )
        .expect("post-release probe");
    assert!(
        probe.recalled_memory.is_none(),
        "deleted secret sidecar memory must never be recalled after release_persistent"
    );
}
