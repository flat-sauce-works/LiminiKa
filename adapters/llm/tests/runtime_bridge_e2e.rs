// name: adapters/llm/tests/runtime_bridge_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-CPU deterministic integration tests proving `ExecutorSlotId <-> LlmSlot` lifecycle
//! synchronization across `PageManager` (`liminika-host`) and `LlmSlotCache` (`liminika-llm`):
//! 1. Multi-space on-demand paging (`32` spaces, `lru_cap = 4`) keeps RAM-resident `LlmSlot`s
//!    strictly `<= lru_cap` with synchronous eviction on page-out and `0 B` GPU VRAM delta.
//! 2. Evicted spaces reload from SSD `.lmnkc` with zero accuracy degradation (bit-exact
//!    `PrebakeArtifact`, identical `AlignedRademacher` SimHash bits, identical `LlmTurnOutcome`).
//! 3. Replacing a `.lmnkc` on disk with an artifact baked for a different model hash fails closed
//!    with `PrebakeError::FingerprintMismatch`.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use liminika_host::{
    AtlasBlueprint, AxisId, AxisReading, BrokerAction, BrokerDomain, BrokerPolicy, DomainId,
    EvaporationUnitSec, ExecutorSlotId, HoldTicks, HostTelemetrySource, NoopStateStore,
    ObserverChannel, ObserverIndex, OffloadTier, PageLocator, PageManager, PagedStepRequest,
    ResourceBroker, SpaceBlueprint, SpaceId, WallClockSec,
};
use liminika_kernel::{
    KernelInput, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_HYPOTHESIS,
    PORT_ROLE_SUBSPACE, PortSpec, SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS,
    TOPOLOGY_FLAG_ALLOW_ZOOM,
};
use liminika_liminal::{
    AgeEpochs, EpochLow16, LACUNA_CODE_INTERIOR, LogicalEpoch, MAX_PORTS, POLICY_TAG_PINNED_GUARD,
    PolicyTag, PortObservation, RESTRICT_PINNED, ScopeFrame, TagClause,
};
use liminika_llm::{
    BakeConfig, GPU_VRAM_DELTA_BYTES, LlmBridgeConfig, LlmBrokerDomain, LlmSlotCache, LlmTurnInput,
    PagedLlmRuntime, PrebakeArtifact, PrebakeError, PrebakeFingerprint, RopeGeometry, RopeLayout,
    RuntimeBridgeError, SigMatchPolicy, SimHashMode, bake_from_probes,
};
use liminika_store::{default_host_bounds, default_host_resonance};

static BRIDGE_SEQ: AtomicU64 = AtomicU64::new(0);

struct CalmTelemetry;

impl HostTelemetrySource for CalmTelemetry {
    fn sample_q15(&self) -> [u16; 2] {
        [4_096, 4_096]
    }

    fn faults(&self) -> [bool; 2] {
        [false, false]
    }
}

fn fresh_temp_dir(label: &str) -> PathBuf {
    let seq = BRIDGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("liminika_bridge_e2e_{label}_{pid}_{seq}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create bridge test dir");
    dir
}

fn build_hub_topology() -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = MAX_PORTS as u8;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS | TOPOLOGY_FLAG_ALLOW_ZOOM;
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
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_HYPOTHESIS);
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
                // PrebakeArtifact while staying well-conditioned for PCA and SimHash.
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

fn bake_space_artifact(
    model_hash: u64,
    geom: RopeGeometry,
    probe_texts: &[&str],
    space_seed: u64,
) -> PrebakeArtifact {
    let dim = geom.q_rot_len();
    let per_layer = synthetic_probes(dim, space_seed);
    let fp = PrebakeFingerprint::new(model_hash, probe_texts, geom);
    let cfg = BakeConfig {
        cka_target_layers: 2,
        prior_rank: 2,
        steer_max_rad: 0.25,
        sig_policy: SigMatchPolicy::HAMMING_32,
        simhash_mode: SimHashMode::AlignedRademacher,
    };
    bake_from_probes(&per_layer, probe_texts, fp, geom, cfg)
        .expect("deterministic synthetic prebake must succeed")
}

fn build_32_space_blueprint() -> AtlasBlueprint {
    // 1 root -> 4 branch hubs (ports 1..=4) -> 27 leaf spaces (each branch holds up to 7 leaves),
    // totaling 1 + 4 + 27 = 32 spaces, every space bound to a unique ExecutorSlotId(idx).
    let mut spaces = Vec::with_capacity(32);
    let hub_topo = build_hub_topology();
    let leaf_topo = build_leaf_topology();
    let bounds = default_host_bounds();
    let resonance = default_host_resonance();

    spaces.push(SpaceBlueprint {
        name: "root_hub".to_string(),
        parent: None,
        parent_port: 0,
        role_flags: PORT_ROLE_ANCHOR,
        temporal_kind: liminika_liminal::TemporalKind::Temporal,
        is_local_only: false,
        locality_sig_hint: space_sig(0),
        domain_tag: 0,
        topology: hub_topo,
        bound_specs: bounds,
        resonance,
        page_locator: PageLocator {
            blueprint_rel: "multi32.lmnk".to_string(),
            state_rel: None,
        },
        executor_slot: Some(ExecutorSlotId(0)),
        absence_mode: Some(liminika_host::AbsenceClockMode::HostPhysicalSec(
            EvaporationUnitSec::new(3600),
        )),
    });

    // Indices 1..=4: 4 branch hubs attached to root ports 1..=4.
    for branch in 0..4usize {
        let idx = 1 + branch;
        spaces.push(SpaceBlueprint {
            name: format!("branch_{branch}"),
            parent: Some(0),
            parent_port: (branch + 1) as u8,
            role_flags: PORT_ROLE_SUBSPACE,
            temporal_kind: liminika_liminal::TemporalKind::Temporal,
            is_local_only: false,
            locality_sig_hint: space_sig(idx as u32),
            domain_tag: 0,
            topology: hub_topo,
            bound_specs: bounds,
            resonance,
            page_locator: PageLocator {
                blueprint_rel: "multi32.lmnk".to_string(),
                state_rel: None,
            },
            executor_slot: Some(ExecutorSlotId(idx as u32)),
            absence_mode: Some(liminika_host::AbsenceClockMode::HostPhysicalSec(
                EvaporationUnitSec::new(1800),
            )),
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
                parent: Some(parent_idx),
                parent_port: slot as u8,
                role_flags: PORT_ROLE_HYPOTHESIS,
                temporal_kind: liminika_liminal::TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: space_sig(next_idx as u32),
                domain_tag: 0,
                topology: leaf_topo,
                bound_specs: bounds,
                resonance,
                page_locator: PageLocator {
                    blueprint_rel: "multi32.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: Some(ExecutorSlotId(next_idx as u32)),
                absence_mode: Some(liminika_host::AbsenceClockMode::ParentTurns(4)),
            });
            next_idx += 1;
        }
    }
    assert_eq!(spaces.len(), 32);
    AtlasBlueprint {
        spaces,
        cross_links: Vec::new(),
    }
}

fn calm_kernel_input(query_sig: u32) -> KernelInput {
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
        source_epoch_low16: EpochLow16::ZERO,
    };
    input.scope = ScopeFrame::new(1, 1, 0, 0);
    input
}

#[test]
fn multi_space_lru_paging_preserves_exact_accuracy_zero_vram_and_fingerprint_wall() {
    let tmp = fresh_temp_dir("32_spaces");
    let cache_dir = tmp.join("cache");
    fs::create_dir_all(&cache_dir).unwrap();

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
    let expected_fp = PrebakeFingerprint::new(model_hash, &probe_texts, geom);

    let blueprint = build_32_space_blueprint();
    let lru_cap = 4usize;

    let pager = PageManager::from_blueprint(
        &blueprint,
        Box::new(NoopStateStore::new()),
        lru_cap,
        EvaporationUnitSec::new(3600),
    )
    .expect("build 32-space pager");
    let mut llm_cache =
        LlmSlotCache::new(&cache_dir, expected_fp, LlmBridgeConfig::default(), lru_cap);

    // Bake and persist 32 distinct Prebake v2 `.lmnkc` files to confined SSD cache.
    let mut original_artifacts = Vec::with_capacity(32);
    for idx in 0..32u32 {
        let slot = ExecutorSlotId(idx);
        let rel = format!("spaces/slot_{idx:02}.lmnkc");
        llm_cache.register_slot(slot, rel).expect("register slot");
        let art = bake_space_artifact(model_hash, geom, &probe_texts, 0x1000 + u64::from(idx));
        llm_cache
            .write_slot_cache(slot, &art)
            .expect("write .lmnkc");
        original_artifacts.push(art);
    }

    // Before stepping, 0 slots are resident in CPU RAM and 0 B GPU VRAM is consumed.
    assert_eq!(llm_cache.resident_count(), 0);
    assert_eq!(llm_cache.gpu_vram_delta_bytes(), GPU_VRAM_DELTA_BYTES);

    let mut runtime = PagedLlmRuntime::new(pager, llm_cache);
    let telemetry = CalmTelemetry;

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
        .step_space(PagedStepRequest {
            root_id: target_space,
            base_input: &calm_kernel_input(space_sig(5)),
            query_sig: space_sig(5),
            telemetry: &telemetry,
            hop_budget: &mut budget,
            now_unix_sec: WallClockSec::new(1_700_000_000),
        })
        .expect("initial step on leaf 5");
    assert_eq!(init_step.gpu_vram_delta_bytes, 0);
    assert!(runtime.llm_cache().is_resident(target_slot));

    let baseline_sig = runtime
        .llm_cache()
        .resident(target_slot)
        .unwrap()
        .bridge()
        .simhash()
        .encode(&query_vec);
    let baseline_residual = runtime
        .llm_cache()
        .resident(target_slot)
        .unwrap()
        .bridge()
        .base_prior()
        .residualize(&query_vec);
    let baseline_outcome = runtime
        .run_llm_turn(target_space, &turn_input)
        .expect("baseline LLM turn");

    // 2. Sweep across all 32 spaces via PageManager; verify strict LRU cap and 0 B VRAM growth.
    for idx in 0..32u32 {
        let sid = SpaceId(idx);
        let qsig = space_sig(idx);
        let mut hop_budget = StepBudget::new(3);
        let step = runtime
            .step_space(PagedStepRequest {
                root_id: sid,
                base_input: &calm_kernel_input(qsig),
                query_sig: qsig,
                telemetry: &telemetry,
                hop_budget: &mut hop_budget,
                now_unix_sec: WallClockSec::new(1_700_000_100 + u64::from(idx)),
            })
            .expect("paged step must succeed");

        assert!(
            step.resident_pager_spaces <= lru_cap,
            "pager exceeded lru_cap ({} > {lru_cap})",
            step.resident_pager_spaces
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
        .step_space(PagedStepRequest {
            root_id: target_space,
            base_input: &calm_kernel_input(space_sig(5)),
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
        "reloaded PrebakeArtifact must be bit-identical to original"
    );
    assert_eq!(
        reloaded_slot.bridge().simhash().encode(&query_vec),
        baseline_sig,
        "AlignedRademacher SimHash bits must be identical after SSD reload"
    );
    assert_eq!(
        reloaded_slot.bridge().base_prior().residualize(&query_vec),
        baseline_residual,
        "BasePriorProfile residualization must be bit-identical after SSD reload"
    );

    let reloaded_outcome = runtime
        .run_llm_turn(target_space, &turn_input)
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
    let foreign_artifact = bake_space_artifact(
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
        .step_space(PagedStepRequest {
            root_id: foreign_space,
            base_input: &calm_kernel_input(space_sig(10)),
            query_sig: space_sig(10),
            telemetry: &telemetry,
            hop_budget: &mut bad_budget,
            now_unix_sec: WallClockSec::new(1_700_000_600),
        })
        .expect_err("foreign model .lmnkc must fail closed");

    match err {
        RuntimeBridgeError::Prebake {
            slot,
            error: PrebakeError::FingerprintMismatch,
        } => {
            assert_eq!(slot, foreign_slot);
        }
        other => panic!("expected PrebakeError::FingerprintMismatch, got: {other:?}"),
    }
    assert_eq!(runtime.llm_cache().stats().fingerprint_rejections, 1);
    assert!(!runtime.llm_cache().is_resident(foreign_slot));
    assert!(
        !runtime
            .pager()
            .resident_executor_slots()
            .contains(&foreign_slot),
        "PageManager must not keep foreign space resident after slot hook FingerprintMismatch"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn multihop_recursive_unfold_synchronizes_eviction_before_activation() {
    let tmp = fresh_temp_dir("multihop_sync");
    let cache_dir = tmp.join("cache");
    fs::create_dir_all(&cache_dir).unwrap();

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
    let fp = PrebakeFingerprint::new(model_hash, &probe_texts, geom);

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
    let pager = PageManager::from_blueprint(
        &bp,
        Box::new(NoopStateStore::new()),
        lru_cap,
        EvaporationUnitSec::new(3600),
    )
    .expect("build pager");
    let mut llm_cache = LlmSlotCache::new(&cache_dir, fp, LlmBridgeConfig::default(), lru_cap);
    for idx in 0..32u32 {
        let slot = ExecutorSlotId(idx);
        llm_cache
            .register_slot(slot, format!("mh/slot_{idx:02}.lmnkc"))
            .unwrap();
        let art = bake_space_artifact(model_hash, geom, &probe_texts, 0x2000 + u64::from(idx));
        llm_cache.write_slot_cache(slot, &art).unwrap();
    }

    let mut runtime = PagedLlmRuntime::new(pager, llm_cache);
    let telemetry = CalmTelemetry;

    // Turn 1: step root (SpaceId(0)) matching branch 1 + leaf 5 (2 hops).
    let mut budget1 = StepBudget::new(3);
    let out1 = runtime
        .step_space(PagedStepRequest {
            root_id: SpaceId(0),
            base_input: &calm_kernel_input(shared_b0_b1),
            query_sig: shared_b0_b1,
            telemetry: &telemetry,
            hop_budget: &mut budget1,
            now_unix_sec: WallClockSec::new(1_700_010_000),
        })
        .expect("multihop turn 1");
    assert!(
        out1.pager_report
            .unfolded_children
            .iter()
            .any(|c| c.child_id == SpaceId(5) && c.hop_depth == 2),
        "expected 2-hop unfold to leaf 5"
    );
    assert_eq!(out1.resident_pager_spaces, 3);
    assert_eq!(out1.resident_llm_slots, 3);
    assert_eq!(out1.gpu_vram_delta_bytes, 0);

    // Turn 2: step root matching branch 2 + leaf 12 -> forces mid-turn eviction of branch 1/leaf 5.
    let mut budget2 = StepBudget::new(3);
    let out2 = runtime
        .step_space(PagedStepRequest {
            root_id: SpaceId(0),
            base_input: &calm_kernel_input(shared_b2_b3),
            query_sig: shared_b2_b3,
            telemetry: &telemetry,
            hop_budget: &mut budget2,
            now_unix_sec: WallClockSec::new(1_700_010_010),
        })
        .expect("multihop turn 2");
    assert!(
        out2.pager_report
            .unfolded_children
            .iter()
            .any(|c| c.child_id == SpaceId(12) && c.hop_depth == 2),
        "expected 2-hop unfold to leaf 12"
    );
    assert!(out2.pager_report.evictions >= 2);
    assert_eq!(
        out2.pager_report.evicted_slots.len(),
        out2.pager_report.evictions
    );
    assert!(out2.resident_llm_slots <= lru_cap);
    assert!(runtime.llm_cache().stats().peak_resident_slots <= lru_cap);
    assert_eq!(out2.gpu_vram_delta_bytes, 0);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn shared_arc_prebake_deduplicates_model_profile_across_512_spaces() {
    let tmp = fresh_temp_dir("arc_shared_512");
    let cache_dir = tmp.join("cache");
    fs::create_dir_all(&cache_dir).unwrap();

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
    let fp = PrebakeFingerprint::new(model_hash, &probe_texts, geom);
    let shared_art = bake_space_artifact(model_hash, geom, &probe_texts, 0xCAFE);

    // Register 512 independent spaces all pointing at a single shared `.lmnkc` model artifact.
    let mut cache = LlmSlotCache::new(&cache_dir, fp, LlmBridgeConfig::default(), 64);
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
        cache
            .resident(ExecutorSlotId(0))
            .unwrap()
            .bridge()
            .shared_simhash(),
        cache
            .resident(ExecutorSlotId(63))
            .unwrap()
            .bridge()
            .shared_simhash(),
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

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn byte_budget_lru_and_resource_broker_preserve_focus_floor_and_bit_exact_reload() {
    let tmp = fresh_temp_dir("byte_budget_broker");
    let cache_dir_a = tmp.join("cache_a");
    let cache_dir_b = tmp.join("cache_b");
    fs::create_dir_all(&cache_dir_a).unwrap();
    fs::create_dir_all(&cache_dir_b).unwrap();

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
    let fp = PrebakeFingerprint::new(model_hash, &probe_texts, geom);
    let art = bake_space_artifact(model_hash, geom, &probe_texts, 0x7777);

    // Part A: Byte-budget LRU protects focus floor (primary + parent) while evicting unfocused.
    let mut cache_a = LlmSlotCache::new(&cache_dir_a, fp, LlmBridgeConfig::default(), 16);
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
    let mut cache_b = LlmSlotCache::new(&cache_dir_b, fp, LlmBridgeConfig::default(), 16);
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
    // Capture baseline turn outcome on Domain B slot 10 before broker eviction & reload.
    let query_vec: Vec<f32> = (0..geom.q_rot_len())
        .map(|i| ((i as f32) * 0.19).cos())
        .collect();
    let turn_input = LlmTurnInput {
        prompt_text: "broker reload parity check".to_string(),
        pooled_q: query_vec,
        vram_load_q15: 4_096,
        latency_load_q15: 4_096,
        reads_secret: false,
        requests_egress: false,
        external_fault: false,
    };
    let baseline_b10 = cache_b
        .resident_mut(ExecutorSlotId(10))
        .unwrap()
        .bridge_mut()
        .process_turn(&turn_input);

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
        sleep_hold: HoldTicks::new(4),
        restore_hold: HoldTicks::new(2),
    };
    let mut broker = ResourceBroker::new(policy).expect("valid broker policy");

    let mut domains = [
        LlmBrokerDomain::new(DomainId(1), SpaceId(0), axis0.bit(), true, &mut cache_a)
            .with_observer_index(&observer, now_epoch),
        LlmBrokerDomain::new(DomainId(2), SpaceId(10), axis0.bit(), false, &mut cache_b)
            .with_observer_index(&observer, now_epoch),
    ];

    let high_pressure = [AxisReading::new(axis0, 16, false)];
    let calm_reading = [AxisReading::new(axis0, 120, false)];

    // Tick 1: single pressure spike -> ignored by evict_hold = 2.
    let d1 = broker.arbitrate_tick(&high_pressure, &mut domains, &observer, now_epoch);
    assert!(d1.actions.is_empty());

    // Tick 2: sustained pressure -> evicts Domain B's single oldest slot (SpaceId(10), max Delta t).
    let d2 = broker.arbitrate_tick(&high_pressure, &mut domains, &observer, now_epoch);
    assert_eq!(
        d2.actions,
        vec![BrokerAction::EvictedElasticSlot {
            axis: axis0,
            domain_id: DomainId(2),
        }]
    );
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
        if d.actions.contains(&BrokerAction::PutDomainToSleep {
            axis: axis0,
            domain_id: DomainId(2),
        }) {
            saw_b_sleep = true;
        }
        if d.actions.contains(&BrokerAction::FocusedFloorProtected {
            axis: axis0,
            domain_id: DomainId(1),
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
        "Tier2 sleep must purge unused shared Arc<PrebakeArtifact> entries"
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

    // Sustained calm -> gradual restoration wakes Domain B and reloads SSD `.lmnkc` bit-exact.
    for _ in 0..8 {
        let _ = broker.arbitrate_tick(&calm_reading, &mut domains, &observer, now_epoch);
    }
    assert!(!domains[1].is_sleeping());
    let reloaded_b10 = domains[1]
        .cache_mut()
        .ensure_loaded(SpaceId(10), ExecutorSlotId(10))
        .expect("reload slot 10 from SSD .lmnkc");
    assert_eq!(reloaded_b10.artifact(), &art);
    let outcome_after_reload = reloaded_b10.bridge_mut().process_turn(&turn_input);
    assert_eq!(outcome_after_reload.input_lacuna, baseline_b10.input_lacuna);
    assert_eq!(outcome_after_reload.locality_sig, baseline_b10.locality_sig);
    assert_eq!(
        outcome_after_reload.residual_ratio.to_bits(),
        baseline_b10.residual_ratio.to_bits()
    );
    assert_eq!(
        outcome_after_reload.neutral_coherence.to_bits(),
        baseline_b10.neutral_coherence.to_bits()
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn broker_domain_requeues_slot_and_holds_tier1_when_tier1_restore_fails() {
    let tmp = fresh_temp_dir("broker_restore_requeue");
    let cache_root = tmp.join("cache");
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
    let fp = PrebakeFingerprint::new(model_hash, &probe_texts, geom);
    let art = bake_space_artifact(model_hash, geom, &probe_texts, 0x1024);

    let mut cache = LlmSlotCache::new(&cache_root, fp, LlmBridgeConfig::default(), 4);
    cache.register_slot(ExecutorSlotId(0), "s0.lmnkc").unwrap();
    cache.register_slot(ExecutorSlotId(1), "s1.lmnkc").unwrap();
    cache.write_slot_cache(ExecutorSlotId(0), &art).unwrap();
    let s1_path = cache.write_slot_cache(ExecutorSlotId(1), &art).unwrap();
    cache.set_focus_floor(Some(ExecutorSlotId(0)), None);
    let _ = cache.ensure_loaded(SpaceId(0), ExecutorSlotId(0)).unwrap();
    let _ = cache.ensure_loaded(SpaceId(1), ExecutorSlotId(1)).unwrap();

    let axis0 = AxisId::new(0).unwrap();
    let mut domain = LlmBrokerDomain::new(DomainId(1), SpaceId(0), axis0.bit(), false, &mut cache);
    assert_eq!(
        domain.reclaim_one(axis0),
        liminika_host::ReclaimResult::Freed
    );
    assert_eq!(domain.current_tier(), OffloadTier::Tier1);
    assert_eq!(domain.queued_restore_count(), 1);

    // Simulate transient disk outage by removing the evicted slot's cache file before restore.
    fs::remove_file(&s1_path).unwrap();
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

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn slot_cache_purges_unused_shared_models_on_eviction_and_avoids_byte_budget_over_eviction() {
    let tmp = fresh_temp_dir("shared_model_purge_budget");
    let cache_dir = tmp.join("cache");
    fs::create_dir_all(&cache_dir).unwrap();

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
    let fp = PrebakeFingerprint::new(model_hash, &probe_texts, geom);

    // Part A: Sweeping 32 distinct per-slot artifacts with lru_cap = 4 must keep
    // `shared_model_count <= 4` instead of leaking 28 orphaned entries.
    let lru_cap = 4usize;
    let mut sweep_cache = LlmSlotCache::new(&cache_dir, fp, LlmBridgeConfig::default(), lru_cap);
    for idx in 0..32u32 {
        let slot = ExecutorSlotId(idx);
        sweep_cache
            .register_slot(slot, format!("distinct/slot_{idx:02}.lmnkc"))
            .unwrap();
        let art = bake_space_artifact(model_hash, geom, &probe_texts, 0x9000 + u64::from(idx));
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
    let mut budget_cache = LlmSlotCache::new(&cache_dir, fp, LlmBridgeConfig::default(), 8);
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

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn broker_domain_deduplicates_restore_queue_and_skips_already_resident_entries() {
    let tmp = fresh_temp_dir("broker_queue_dedup");
    let cache_dir = tmp.join("cache");
    fs::create_dir_all(&cache_dir).unwrap();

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
    let fp = PrebakeFingerprint::new(model_hash, &probe_texts, geom);
    let art = bake_space_artifact(model_hash, geom, &probe_texts, 0xBEEF);

    let mut cache = LlmSlotCache::new(&cache_dir, fp, LlmBridgeConfig::default(), 4);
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

    let axis0 = AxisId::new(0).unwrap();
    let mut domain = LlmBrokerDomain::new(DomainId(1), SpaceId(0), axis0.bit(), false, &mut cache);

    // Repeated reclaim -> external ensure_loaded -> reclaim on the same slot must keep queue
    // deduplicated (len == 1, never growing unbounded).
    for _ in 0..5 {
        assert_eq!(
            domain.reclaim_one(axis0),
            liminika_host::ReclaimResult::Freed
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
        domain.reclaim_one(axis0),
        liminika_host::ReclaimResult::Freed
    );
    assert_eq!(
        domain.reclaim_one(axis0),
        liminika_host::ReclaimResult::Freed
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

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cache_errors_avoid_dummy_ids_and_lmnkc_writes_are_atomic_and_reject_symlinks() {
    let tmp = fresh_temp_dir("atomic_cache_errors");
    let cache_dir = tmp.join("cache");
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
    let fp = PrebakeFingerprint::new(model_hash, &probe_texts, geom);
    let art = bake_space_artifact(model_hash, geom, &probe_texts, 0xCAFE);

    let cache = LlmSlotCache::new(&cache_dir, fp, LlmBridgeConfig::default(), 2);

    // Unregistered slot in write_slot_cache must report space: None (never dummy SpaceId(0)).
    let err = cache
        .write_slot_cache(ExecutorSlotId(77), &art)
        .expect_err("unregistered slot must fail");
    assert!(
        matches!(
            err,
            RuntimeBridgeError::UnregisteredSlot {
                space: None,
                slot: Some(ExecutorSlotId(77))
            }
        ),
        "unexpected error: {err:?}"
    );

    // Invalid artifact in write_shared_cache must report SharedPrebake (never dummy ExecutorSlotId(0)).
    let mut bad_art = art.clone();
    bad_art.base_prior.mean[0] = f32::NAN;
    let shared_err = cache
        .write_shared_cache("models/bad.lmnkc", &bad_art)
        .expect_err("NaN artifact must fail encode");
    assert!(
        matches!(
            shared_err,
            RuntimeBridgeError::SharedPrebake {
                ref cache_rel_path,
                error: PrebakeError::NonFinite,
            } if cache_rel_path == "models/bad.lmnkc"
        ),
        "unexpected shared encode error: {shared_err:?}"
    );

    // Repeated atomic writes overwrite cleanly and leave zero temp files behind.
    let shared_path = cache
        .write_shared_cache("models/shared.lmnkc", &art)
        .expect("initial shared write");
    let shared_path_2 = cache
        .write_shared_cache("models/shared.lmnkc", &art)
        .expect("atomic overwrite shared write");
    assert_eq!(shared_path, shared_path_2);
    let models_dir = cache_dir.join("models");
    let has_tmp = fs::read_dir(&models_dir)
        .expect("read models dir")
        .filter_map(Result::ok)
        .any(|e| e.file_name().to_string_lossy().contains(".tmp."));
    assert!(!has_tmp, "no temp .lmnkc files should remain");

    #[cfg(unix)]
    {
        let victim = tmp.join("cache_victim.txt");
        fs::write(&victim, b"untouched").expect("write victim");
        let link_path = models_dir.join("symlink.lmnkc");
        std::os::unix::fs::symlink(&victim, &link_path).expect("symlink");
        let sym_err = cache
            .write_shared_cache("models/symlink.lmnkc", &art)
            .expect_err("symlink .lmnkc target must be rejected");
        assert!(matches!(sym_err, RuntimeBridgeError::PathGuard(_)));
        assert_eq!(fs::read(&victim).expect("read victim"), b"untouched");
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn broker_domain_restore_one_rotates_failing_slot_instead_of_livelocking() {
    let tmp = fresh_temp_dir("broker_restore_rotate");
    let cache_dir = tmp.join("cache");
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
    let fp = PrebakeFingerprint::new(model_hash, &probe_texts, geom);
    let art = bake_space_artifact(model_hash, geom, &probe_texts, 0xBEEF);

    let mut cache = LlmSlotCache::new(&cache_dir, fp, LlmBridgeConfig::default(), 4);
    cache.register_slot(ExecutorSlotId(0), "s0.lmnkc").unwrap();
    cache.register_slot(ExecutorSlotId(1), "s1.lmnkc").unwrap();
    cache.register_slot(ExecutorSlotId(2), "s2.lmnkc").unwrap();
    cache.write_slot_cache(ExecutorSlotId(0), &art).unwrap();
    cache.write_slot_cache(ExecutorSlotId(1), &art).unwrap();
    let bad_path = cache.write_slot_cache(ExecutorSlotId(2), &art).unwrap();

    cache.set_focus_floor(Some(ExecutorSlotId(0)), None);
    let _ = cache.ensure_loaded(SpaceId(0), ExecutorSlotId(0)).unwrap();
    let _ = cache.ensure_loaded(SpaceId(1), ExecutorSlotId(1)).unwrap();
    let _ = cache.ensure_loaded(SpaceId(2), ExecutorSlotId(2)).unwrap();

    let axis0 = AxisId::new(0).unwrap();
    let mut domain = LlmBrokerDomain::new(DomainId(1), SpaceId(0), axis0.bit(), false, &mut cache);
    // Reclaim slot 1 first (oldest unfocused), then slot 2 (now at top of LIFO restore queue).
    assert_eq!(
        domain.reclaim_one(axis0),
        liminika_host::ReclaimResult::Freed
    );
    assert_eq!(
        domain.reclaim_one(axis0),
        liminika_host::ReclaimResult::Freed
    );
    assert_eq!(domain.queued_restore_count(), 2);

    // Corrupt/remove the cache file for slot 2 (the LIFO top entry).
    fs::remove_file(&bad_path).expect("remove slot 2 cache");

    // First restore_one attempts slot 2, fails, and rotates slot 2 behind healthy slot 1.
    assert!(!domain.restore_one(axis0));
    assert!(!domain.cache().is_resident(ExecutorSlotId(2)));
    assert_eq!(domain.queued_restore_count(), 2);

    // Second restore_one must NOT livelock on slot 2; it must restore healthy slot 1.
    assert!(domain.restore_one(axis0));
    assert!(domain.cache().is_resident(ExecutorSlotId(1)));
    assert_eq!(domain.queued_restore_count(), 1);

    let _ = fs::remove_dir_all(&tmp);
}
