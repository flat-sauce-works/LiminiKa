// name: src/cli/tests/runtime_bridge_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-CPU deterministic integration tests proving `ExecutorSlotId <-> LlmSlot` lifecycle
//! synchronization across `PageManager` (`liminika-host`) and `LlmSlotCache` (`liminika-adapter`):
//! 1. Multi-space on-demand paging (`32` spaces, `lru_cap = 4`) keeps RAM-resident `LlmSlot`s
//!    strictly `<= lru_cap` with synchronous eviction on page-out and `0 B` GPU VRAM delta.
//! 2. Evicted spaces reload from SSD `.lmnkc` with zero accuracy degradation (bit-exact
//!    `PrebakeArtifact`, identical `AlignedRademacher` SimHash bits, identical `LlmTurnOutcome`).
//! 3. Replacing a `.lmnkc` on disk with an artifact baked for a different model hash fails closed
//!    with `PrebakeError::FingerprintMismatch`.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use liminika_adapter::llm::{
    BakeConfig, LlmBridgeConfig, LlmTurnInput, PrebakeArtifact, PrebakeError, PrebakeFingerprint,
    RopeGeometry, RopeLayout, SigMatchPolicy, SimHashMode, bake_from_probes,
};
use liminika_cli::{GPU_VRAM_DELTA_BYTES, LlmSlotCache, PagedLlmRuntime, RuntimeBridgeError};
use liminika_host::{
    AtlasBlueprint, EquilibriumStore, EvaporationUnitSec, ExecutorSlotId, HostTelemetrySource,
    IntegrityPolicy, PageLocator, PageManager, PagedStepRequest, PersistenceMode, SpaceBlueprint,
    SpaceId, WallClockSec, default_host_bounds, default_host_resonance,
};
use liminika_kernel::{
    KernelInput, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_HYPOTHESIS,
    PORT_ROLE_SUBSPACE, PortSpec, SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS,
    TOPOLOGY_FLAG_ALLOW_ZOOM,
};
use liminika_liminal::{
    AgeEpochs, EpochLow16, LACUNA_CODE_INTERIOR, MAX_PORTS, POLICY_TAG_PINNED_GUARD, PolicyTag,
    PortObservation, RESTRICT_PINNED, ScopeFrame, TagClause,
};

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
        sig_policy: SigMatchPolicy::HAMMING_3B,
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
        is_local_only: false,
        locality_sig_hint: space_sig(0),
        topology: hub_topo,
        bound_specs: bounds,
        resonance,
        page_locator: PageLocator {
            blueprint_rel: "multi32.lmnk".to_string(),
            state_rel: None,
        },
        executor_slot: Some(ExecutorSlotId(0)),
        evaporation_unit_sec: Some(EvaporationUnitSec::new(3600)),
    });

    // Indices 1..=4: 4 branch hubs attached to root ports 1..=4.
    for branch in 0..4usize {
        let idx = 1 + branch;
        spaces.push(SpaceBlueprint {
            name: format!("branch_{branch}"),
            parent: Some(0),
            parent_port: (branch + 1) as u8,
            role_flags: PORT_ROLE_SUBSPACE,
            is_local_only: false,
            locality_sig_hint: space_sig(idx as u32),
            topology: hub_topo,
            bound_specs: bounds,
            resonance,
            page_locator: PageLocator {
                blueprint_rel: "multi32.lmnk".to_string(),
                state_rel: None,
            },
            executor_slot: Some(ExecutorSlotId(idx as u32)),
            evaporation_unit_sec: Some(EvaporationUnitSec::new(1800)),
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
                is_local_only: false,
                locality_sig_hint: space_sig(next_idx as u32),
                topology: leaf_topo,
                bound_specs: bounds,
                resonance,
                page_locator: PageLocator {
                    blueprint_rel: "multi32.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: Some(ExecutorSlotId(next_idx as u32)),
                evaporation_unit_sec: Some(EvaporationUnitSec::new(600)),
            });
            next_idx += 1;
        }
    }
    assert_eq!(spaces.len(), 32);
    AtlasBlueprint { spaces }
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
    let state_dir = tmp.join("state");
    let cache_dir = tmp.join("cache");
    fs::create_dir_all(&state_dir).unwrap();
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

    let store = EquilibriumStore::new(
        state_dir,
        PersistenceMode::Ephemeral,
        IntegrityPolicy::AllowUnsigned,
    );
    let pager = PageManager::from_blueprint(
        &blueprint,
        store,
        None,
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
        .get_resident(target_slot)
        .unwrap()
        .bridge()
        .simhash()
        .encode(&query_vec);
    let baseline_residual = runtime
        .llm_cache()
        .get_resident(target_slot)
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

    let reloaded_slot = runtime.llm_cache().get_resident(target_slot).unwrap();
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

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn multihop_recursive_unfold_synchronizes_eviction_before_activation() {
    let tmp = fresh_temp_dir("multihop_sync");
    let state_dir = tmp.join("state");
    let cache_dir = tmp.join("cache");
    fs::create_dir_all(&state_dir).unwrap();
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
    let shared_b0_b1 = 0x0000_AA55u32;
    let shared_b2_b3 = 0x0000_CC33u32;
    bp.spaces[1].locality_sig_hint = 0x1111_0000 | shared_b0_b1;
    bp.spaces[5].locality_sig_hint = 0x2222_0000 | shared_b0_b1;
    bp.spaces[2].locality_sig_hint = 0x3333_0000 | shared_b2_b3;
    bp.spaces[12].locality_sig_hint = 0x4444_0000 | shared_b2_b3;

    let lru_cap = 3usize;
    let store = EquilibriumStore::new(
        state_dir,
        PersistenceMode::Ephemeral,
        IntegrityPolicy::AllowUnsigned,
    );
    let pager =
        PageManager::from_blueprint(&bp, store, None, lru_cap, EvaporationUnitSec::new(3600))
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
