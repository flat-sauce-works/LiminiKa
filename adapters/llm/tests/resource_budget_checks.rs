// name: adapters/llm/tests/resource_budget_checks.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic resource budget checks for `liminika-llm` and `liminika-projection`:
//! 1. Shared `Arc<PrebakeArtifact>` / `Arc<SimHashEncoder>` pointer identity and RAM dedup ceiling
//!    at `0 B` GPU VRAM delta across multi-slot registration.
//! 2. `.lmnkc`-free sidecar execution maintains strictly `0` disk loads, `0` resident `.lmnkc`
//!    slots, `0 B` `.lmnkc` cache RAM, and `0 B` GPU VRAM delta.
//! 3. `liminika-projection` packed Rademacher SimHash table for 3B-class dimension (`dim = 3072`)
//!    fits strictly within a 16 KiB L1-cache budget (`12,288 B`).

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use liminika_host::{
    AbsenceClockMode, AtlasBlueprint, DomainRuntime, EvaporationUnitSec, ExecutorSlotId,
    NoopStateStore, PageLocator, SpaceBlueprint, SpaceId, WallClockSec,
};
use liminika_kernel::PORT_ROLE_ANCHOR;
use liminika_liminal::{Lacuna, TemporalKind};
use liminika_llm::{
    BakeConfig, GPU_VRAM_DELTA_BYTES, LlmSlotCache, PagedLlmRuntime, PrebakeArtifact,
    PrebakeFingerprint, RopeGeometry, RopeLayout, SidecarTurnInput, SigMatchPolicy, SimHashMode,
    SlotMatchConfig, bake_from_probes, build_default_llm_topology,
};
use liminika_projection::{
    DEFAULT_SIMHASH_SEED, RademacherSimHash, SimHashEncoder, SimHashProjection,
};
use liminika_store::{default_host_bounds, default_host_resonance};

static BUDGET_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(label: &str) -> PathBuf {
    let seq = BUDGET_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "liminika_budget_{label}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn synthetic_artifact(geom: RopeGeometry, model_hash: u64, probes: &[&str]) -> PrebakeArtifact {
    let dim = geom.q_rot_len();
    let mut per_layer: Vec<Vec<Vec<f32>>> = Vec::with_capacity(geom.num_layers);
    for l in 0..geom.num_layers {
        let mut layer_vecs = Vec::with_capacity(probes.len());
        for p in 0..probes.len() {
            let mut v = Vec::with_capacity(dim);
            for d in 0..dim {
                let x = ((l * 131 + p * 37 + d * 17) as f32 * 0.031).sin();
                v.push(x);
            }
            layer_vecs.push(v);
        }
        per_layer.push(layer_vecs);
    }
    let fp = PrebakeFingerprint::new(model_hash, probes, geom);
    let cfg = BakeConfig {
        prior_rank: 2,
        cka_target_layers: 2,
        steer_max_rad: 0.12,
        sig_policy: SigMatchPolicy::HAMMING_32,
        simhash_mode: SimHashMode::AlignedRademacher,
    };
    bake_from_probes(&per_layer, probes, fp, geom, cfg).expect("synthetic prebake")
}

#[test]
fn shared_arc_prebake_pointer_identity_and_ram_dedup_budget() {
    const SLOTS: usize = 32;
    let tmp = fresh_temp_dir("arc_dedup");

    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 64,
        rotary_dim: 64,
        num_q_heads: 4,
        num_kv_heads: 2,
        num_layers: 4,
    };
    let probes = [
        "budget probe 0",
        "budget probe 1",
        "budget probe 2",
        "budget probe 3",
        "budget probe 4",
        "budget probe 5",
        "budget probe 6",
        "budget probe 7",
    ];
    let model_hash = 0xB0D6_E700_0000_0001;
    let fp = PrebakeFingerprint::new(model_hash, &probes, geom);
    let art = synthetic_artifact(geom, model_hash, &probes);

    let mut cache = LlmSlotCache::new(&tmp, fp, SlotMatchConfig::default(), SLOTS);
    cache
        .write_shared_cache("shared_model.lmnkc", &art)
        .expect("write shared cache");
    for i in 0..SLOTS {
        cache
            .register_slot(ExecutorSlotId(i as u32), "shared_model.lmnkc")
            .expect("register slot");
    }

    for i in 0..SLOTS {
        let _ = cache
            .ensure_loaded(SpaceId(i as u32), ExecutorSlotId(i as u32))
            .expect("load slot");
    }

    assert_eq!(cache.resident_count(), SLOTS);
    assert_eq!(cache.shared_model_count(), 1);
    assert_eq!(cache.stats().shared_model_hits, (SLOTS - 1) as u64);
    assert_eq!(cache.gpu_vram_delta_bytes(), GPU_VRAM_DELTA_BYTES);
    assert_eq!(GPU_VRAM_DELTA_BYTES, 0);

    let root_slot = cache.resident(ExecutorSlotId(0)).unwrap();
    let mut standalone_sum = 0usize;
    for i in 0..SLOTS {
        let slot = cache.resident(ExecutorSlotId(i as u32)).unwrap();
        assert!(
            Arc::ptr_eq(root_slot.shared_artifact(), slot.shared_artifact()),
            "slot {i} must share exact Arc<PrebakeArtifact> allocation"
        );
        assert!(
            Arc::ptr_eq(root_slot.shared_simhash(), slot.shared_simhash()),
            "slot {i} must share exact Arc<SimHashEncoder> allocation"
        );
        standalone_sum += slot.estimated_ram_bytes();
    }

    let dedup_bytes = cache.resident_ram_bytes();
    assert!(
        dedup_bytes * 4 < standalone_sum,
        "shared Arc deduplication must save > 4x RAM across {SLOTS} slots \
         (dedup={dedup_bytes} B, standalone_sum={standalone_sum} B)"
    );
    println!(
        "Arc dedup budget ({SLOTS} slots): dedup={dedup_bytes}B, standalone_sum={standalone_sum}B, \
         ratio={:.2}x",
        (standalone_sum as f64) / (dedup_bytes as f64)
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn sidecar_turn_zero_lmnkc_cache_footprint_and_zero_vram_delta() {
    let bp = AtlasBlueprint {
        spaces: vec![SpaceBlueprint {
            name: "sidecar_budget_root".to_string(),
            parent: None,
            parent_port: 0,
            role_flags: PORT_ROLE_ANCHOR,
            temporal_kind: TemporalKind::Temporal,
            is_local_only: false,
            locality_sig_hint: 0x51DE_0001,
            domain_tag: 1,
            topology: build_default_llm_topology(),
            bound_specs: default_host_bounds(),
            resonance: default_host_resonance(),
            page_locator: PageLocator {
                blueprint_rel: "sidecar_budget.lmnk".to_string(),
                state_rel: None,
            },
            executor_slot: None,
            absence_mode: Some(AbsenceClockMode::HostPhysicalSec(EvaporationUnitSec::new(
                60,
            ))),
        }],
        cross_links: Vec::new(),
    };
    let origin = WallClockSec::new(1_700_300_000);
    let rt = DomainRuntime::new(
        &bp,
        Box::new(NoopStateStore),
        4,
        EvaporationUnitSec::new(60),
        origin,
    )
    .expect("sidecar domain runtime");
    let mut sidecar = PagedLlmRuntime::new_sidecar(rt);

    for step in 0..8u64 {
        let out = sidecar
            .process_sidecar_turn(
                SpaceId(0),
                &SidecarTurnInput {
                    prompt_text: format!("sidecar turn {step} boundary observation"),
                    explicit_locality_sig: None,
                    anchor_sig: None,
                    input_lacuna: if step % 2 == 0 {
                        Lacuna::Exterior
                    } else {
                        Lacuna::Interior
                    },
                    coherence_excess_q7: 32,
                    novelty_excess_q7: if step % 2 == 0 { 64 } else { 0 },
                    guard_excess_q7: 0,
                    reads_secret: false,
                    requests_egress: false,
                    vram_load_q15: 2_048,
                    latency_load_q15: 2_048,
                    external_fault: false,
                },
                origin.saturating_add_sec(step + 1),
            )
            .expect("sidecar turn");

        assert_eq!(out.resident_llm_slots, 0);
        assert_eq!(out.gpu_vram_delta_bytes, 0);
        assert_eq!(sidecar.llm_cache().resident_count(), 0);
        assert_eq!(sidecar.llm_cache().shared_model_count(), 0);
        assert_eq!(sidecar.llm_cache().resident_ram_bytes(), 0);
        assert_eq!(sidecar.llm_cache().stats().disk_loads, 0);
    }
}

#[test]
fn projection_simhash_table_fits_l1_cache_budget() {
    const DIM_3B_CLASS: usize = 3_072;
    const L1_TABLE_CEILING_BYTES: usize = 16 * 1024;

    let hasher = RademacherSimHash::new(DIM_3B_CLASS, DEFAULT_SIMHASH_SEED).expect("3072-dim");
    let packed_bytes = core::mem::size_of_val(hasher.packed_signs());
    assert_eq!(packed_bytes, DIM_3B_CLASS * 4);
    assert!(
        packed_bytes <= L1_TABLE_CEILING_BYTES,
        "packed Rademacher table exceeded 16 KiB L1 budget (got {packed_bytes} B)"
    );

    let enc = SimHashEncoder::from_projection(
        DIM_3B_CLASS,
        &SimHashProjection::RandomRademacher {
            seed: DEFAULT_SIMHASH_SEED,
        },
    )
    .expect("simhash encoder");
    assert_eq!(enc.table_bytes(), 12_288);
    assert!(enc.table_bytes() <= L1_TABLE_CEILING_BYTES);
}
