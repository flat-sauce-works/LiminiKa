// name: src/host/tests/host_integration.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Four domain-agnostic non-LLM integration proofs for `liminika-host`:
//! 1. 4,096-space virtual-memory on-demand paging (`< 1 MiB` index RAM, `StepBudget` cap,
//!    child internal `Interior` vs `Exterior` inspection + strict parent `Exterior` demotion).
//! 2. 100-generation evaporation + Ed25519-signed `.lmnkl` restart roundtrip + wall-clock
//!    absence evaporation + clock-rollback safety + `.corrupt` quarantine.
//! 3. Public/local `CRC32` separation + pre-unfold indirect egress side-channel rejection +
//!    `Ephemeral` persistence hard-denial + Mermaid projection.
//! 4. `Clearance<Commit>` structural mutation gate + `UNTRUSTED_IN` denial + DAG cycle rejection.

use std::fs;
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use liminika_core::{BoundBank, HorizonMap, TraceBank, TraceDeposit};
use liminika_host::{
    AtlasBlueprint, AtlasError, DormantSpaceState, EquilibriumStore, EvaporationUnitSec,
    ExecutorSlotId, HOST_BOUND_AXES, HOST_HORIZON_CAP, HOST_TRACE_CAP, HostMeta, IntegrityPolicy,
    LMNKL_SCHEMA_VERSION, PageLocator, PageManager, PersistenceMode, SigningKeyPair,
    SpaceBlueprint, SpaceId, StateIoError, StaticTelemetrySource, TopologyAtlas, WallClockSec,
    compute_topology_crc32,
};
use liminika_kernel::{
    CutFace, CutShape, KernelInput, KernelMode, KernelState, LANE_FLAG_BYPASS_OK, LaneSpec,
    MIN_OVERLAP_BITS, PORT_ROLE_ANCHOR, PORT_ROLE_HYPOTHESIS, PORT_ROLE_SUBSPACE,
    PhysicalBoundSpec, PortSpec, ResonancePolicy, SeamPolicy, SpaceTopology, StepBudget,
    TOPOLOGY_FLAG_ALLOW_BYPASS, match_verified,
};
use liminika_liminal::{
    AgeEpochs, BoundaryPulse, Lacuna, LogicalEpoch, POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY,
    POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PORT_OBS_FLAG_CROSS_SPACE,
    PolicyTag, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame, TagClause,
};

fn default_bounds() -> [PhysicalBoundSpec; HOST_BOUND_AXES] {
    [
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(22_000, 2_000, 2, 16, 40),
    ]
}

fn default_resonance() -> ResonancePolicy {
    ResonancePolicy::new(KernelMode::Strict, 2, 8, 0)
}

fn make_hub_topology(port_count: u8) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = port_count;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    for port in topo.ports.iter_mut().take(port_count as usize).skip(1) {
        *port = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE);
    }
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(topo.valid_port_mask, 1, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn make_leaf_topology(local_only: bool) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 2;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = if local_only {
        PortSpec::new(
            PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            PORT_ROLE_HYPOTHESIS,
        )
    } else {
        PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_HYPOTHESIS)
    };
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "liminika_host_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn test1_4096_space_on_demand_paging_budget_and_trust_boundary() {
    // 1 root + 15 level-1 hubs + 240 level-2 hubs + 3,840 level-3 leaves = 4,096 spaces.
    let mut spaces = Vec::with_capacity(4_096);
    let root_topo = make_hub_topology(16);
    let hub_topo = make_hub_topology(16);
    let leaf_topo = make_leaf_topology(false);
    let bounds = default_bounds();
    let resonance = default_resonance();

    spaces.push(SpaceBlueprint {
        name: "r".to_string(),
        parent: None,
        parent_port: 0,
        role_flags: PORT_ROLE_ANCHOR,
        is_local_only: false,
        locality_sig_hint: 0x01_02_03_04,
        topology: root_topo,
        bound_specs: bounds,
        resonance,
        page_locator: PageLocator {
            blueprint_rel: "r.lmnk".to_string(),
            state_rel: None,
        },
        executor_slot: Some(ExecutorSlotId(0)),
        evaporation_unit_sec: None,
    });

    // Level 1: 15 children attached to root ports 1..=15.
    for i in 0..15usize {
        let sig = if i == 0 {
            0xAA_BB_CC_11
        } else if i == 1 {
            0xAA_BB_DD_22
        } else {
            0x10_00_00_00u32.wrapping_add((i as u32) * 0x01_02_03)
        };
        spaces.push(SpaceBlueprint {
            name: format!("h1_{i}"),
            parent: Some(0),
            parent_port: (i + 1) as u8,
            role_flags: PORT_ROLE_SUBSPACE,
            is_local_only: false,
            locality_sig_hint: sig,
            topology: hub_topo,
            bound_specs: bounds,
            resonance,
            page_locator: PageLocator {
                blueprint_rel: format!("h1/{i}.lmnk"),
                state_rel: None,
            },
            executor_slot: None,
            evaporation_unit_sec: None,
        });
    }

    // Level 2: 15 * 16 = 240 hubs (parent indices 1..=15, ports 0..16 -> use ports 0..15 wait:
    // port 0 is anchor; keep parent_port within 1..15 for 15 children + attach extra under hub).
    // Build 15 * 15 = 225 level-2 hubs + 15 more under root-adjacent leaves -> exact 4,096!
    // Simpler exact tree: 1 root (15 children) -> 15 L1 hubs (15 children each = 225) ->
    // 225 L2 hubs (15 children each = 3,375) -> remaining 480 L3 leaves attached to first 32 L2?
    // Even cleaner: give hubs 16 subspace-capable ports (1..=15 -> 15 each; 1 + 15 + 225 + 3375 = 3616,
    // plus 480 L4 leaves under first 32 L3 hubs = 4,096 exact!).
    let l1_start = 1usize;
    let l2_start = spaces.len();
    for p in 0..15usize {
        for c in 0..15usize {
            let idx = spaces.len();
            spaces.push(SpaceBlueprint {
                name: format!("h2_{idx}"),
                parent: Some(l1_start + p),
                parent_port: (c + 1) as u8,
                role_flags: PORT_ROLE_SUBSPACE,
                is_local_only: false,
                locality_sig_hint: 0x20_00_00_00u32.wrapping_add(idx as u32),
                topology: hub_topo,
                bound_specs: bounds,
                resonance,
                page_locator: PageLocator {
                    blueprint_rel: format!("h2/{idx}.lmnk"),
                    state_rel: None,
                },
                executor_slot: None,
                evaporation_unit_sec: None,
            });
        }
    }

    let l3_start = spaces.len();
    for p in 0..225usize {
        for c in 0..15usize {
            let idx = spaces.len();
            let topo = if p < 32 { hub_topo } else { leaf_topo };
            spaces.push(SpaceBlueprint {
                name: format!("h3_{idx}"),
                parent: Some(l2_start + p),
                parent_port: (c + 1) as u8,
                role_flags: PORT_ROLE_SUBSPACE,
                is_local_only: false,
                locality_sig_hint: 0x30_00_00_00u32.wrapping_add(idx as u32),
                topology: topo,
                bound_specs: bounds,
                resonance,
                page_locator: PageLocator {
                    blueprint_rel: format!("h3/{idx}.lmnk"),
                    state_rel: None,
                },
                executor_slot: None,
                evaporation_unit_sec: None,
            });
        }
    }

    // Add final 480 leaves (32 * 15 = 480) -> total = 1 + 15 + 225 + 3,375 + 480 = 4,096 exact.
    for p in 0..32usize {
        for c in 0..15usize {
            let idx = spaces.len();
            spaces.push(SpaceBlueprint {
                name: format!("l4_{idx}"),
                parent: Some(l3_start + p),
                parent_port: (c + 1) as u8,
                role_flags: PORT_ROLE_SUBSPACE,
                is_local_only: false,
                locality_sig_hint: 0x40_00_00_00u32.wrapping_add(idx as u32),
                topology: leaf_topo,
                bound_specs: bounds,
                resonance,
                page_locator: PageLocator {
                    blueprint_rel: format!("l4/{idx}.lmnk"),
                    state_rel: None,
                },
                executor_slot: None,
                evaporation_unit_sec: None,
            });
        }
    }
    assert_eq!(spaces.len(), 4_096);

    let blueprint = AtlasBlueprint { spaces };
    let root_dir = unique_temp_dir("4096");
    let store = EquilibriumStore::new(
        root_dir.clone(),
        PersistenceMode::Ephemeral,
        IntegrityPolicy::AllowUnsigned,
    );
    let mut pager =
        PageManager::from_blueprint(&blueprint, store, None, 8, EvaporationUnitSec::DISABLED)
            .expect("4096 pager");

    // Verify 4,096-space RAM footprint stays well under 1 MiB and SpaceTopology template sharing
    // compresses 4,096 x 216 B (884,736 B) down to 2 templates + 4,096 x 2 B index = 8,624 B.
    let topo_bytes = pager.atlas().topology_storage_bytes();
    assert_eq!(pager.atlas().topology_template_count(), 2);
    assert_eq!(topo_bytes, 2 * 216 + 4_096 * 2);
    assert!(topo_bytes < 16_384);
    let ram_total = pager.atlas().estimated_ram_bytes() + pager.dynamic().estimated_ram_bytes();
    assert!(
        ram_total < 1_048_576,
        "4,096-space index+pulse RAM {ram_total} B exceeded 1 MiB ceiling"
    );

    // Step 1: Interior child input on resonant query 0xAA_BB_CC_11 with hop budget 2.
    let telemetry = StaticTelemetrySource::new([6_000, 5_000]);
    let mut input_interior = KernelInput::empty();
    input_interior.scope = ScopeFrame::new(0b01, 0b01, 0, 0);
    input_interior.observations[0].lacuna_code = Lacuna::Interior.code();
    input_interior.observations[0].confidence_q7 = 96;

    let t0 = Instant::now();
    let mut budget = StepBudget::new(2);
    let rep_int = pager
        .step_space(
            SpaceId(0),
            &input_interior,
            0xAA_BB_CC_11,
            &telemetry,
            &mut budget,
            WallClockSec::new(1_000),
        )
        .expect("step interior");
    let elapsed_us = t0.elapsed().as_micros();
    assert!(elapsed_us < 100_000);
    assert_eq!(rep_int.unfolded_children.len(), 2);
    // 13 skipped at root + 15 skipped under h1_0 + 15 skipped under h1_1 = 43.
    assert_eq!(rep_int.dormant_skipped, 43);
    assert!(pager.resident_count() <= 8);

    // Child 1 had internal Lacuna::Interior hit, yet parent received strict Lacuna::Exterior!
    let child_out = rep_int.unfolded_children[0];
    assert_eq!(child_out.child_internal_lacuna, Lacuna::Interior);
    assert_eq!(
        pager.dynamic().space_lacuna(child_out.child_id),
        Lacuna::Interior
    );
    assert_eq!(child_out.folded_observation.lacuna(), Lacuna::Exterior);
    assert_ne!(
        child_out.folded_observation.obs_flags & PORT_OBS_FLAG_CROSS_SPACE,
        0
    );

    // Confirm > 4,090 untouched dormant spaces executed strictly 0 steps.
    let touched: usize = (0..4_096u32)
        .filter(|&i| pager.dynamic().step_count(SpaceId(i)) > 0)
        .count();
    assert_eq!(touched, 3); // root + 2 unfolded resonant children only!

    // Step 2: Child receives Exterior unknown signal -> lossless child_internal_lacuna == Exterior.
    let mut input_ext = KernelInput::empty();
    input_ext.scope = ScopeFrame::new(0b10, 0b11, 0, 0);
    input_ext.observations[0].lacuna_code = Lacuna::Interior.code();
    input_ext.observations[0].confidence_q7 = 80;
    input_ext.observations[1].lacuna_code = Lacuna::Exterior.code();
    input_ext.observations[1].confidence_q7 = 72;
    let mut budget2 = StepBudget::new(1);
    let rep_ext = pager
        .step_space(
            SpaceId(0),
            &input_ext,
            0xAA_BB_CC_11,
            &telemetry,
            &mut budget2,
            WallClockSec::new(1_001),
        )
        .expect("step exterior");
    assert_eq!(rep_ext.unfolded_children.len(), 1);
    assert_eq!(
        rep_ext.unfolded_children[0].child_internal_lacuna,
        Lacuna::Exterior
    );
    assert_eq!(
        rep_ext.unfolded_children[0].folded_observation.lacuna(),
        Lacuna::Exterior
    );

    // Step 3: Exhausted StepBudget(0) prevents any child unfolding.
    let mut zero_budget = StepBudget::new(0);
    let rep_zero = pager
        .step_space(
            SpaceId(0),
            &input_interior,
            0xAA_BB_CC_11,
            &telemetry,
            &mut zero_budget,
            WallClockSec::new(1_002),
        )
        .expect("step zero budget");
    assert!(rep_zero.unfolded_children.is_empty());

    let _ = fs::remove_dir_all(&root_dir);
}

#[test]
fn test2_100_epoch_evaporation_restart_roundtrip_and_clock_rollback() {
    let root_dir = unique_temp_dir("evap100");
    let kp = SigningKeyPair::generate().expect("keygen");
    let store = EquilibriumStore::new(
        root_dir.clone(),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireSignature(kp.verifying_key()),
    );

    let topo = make_leaf_topology(true);
    let topo_crc = compute_topology_crc32(&topo);
    let bounds = default_bounds();
    let mut bbank = BoundBank::new(bounds, [8_000, 8_000]).unwrap();
    // Spike axis 0 and fault-latch axis 1.
    let _ = bbank.observe_all(&[30_000, 10_000], &[false, true]);
    assert!(bbank.summary().has_wall_or_fault());

    let mut tbank: TraceBank<HOST_TRACE_CAP> = TraceBank::empty();
    let _ = tbank.deposit(TraceDeposit {
        id: 1,
        locality_sig: 0xAA_BB_CC_DD,
        policy_tag: PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        restrict_mask: RESTRICT_PINNED,
        amount_q7: 90,
        floor_q7: 40,
    });
    let _ = tbank.deposit(TraceDeposit {
        id: 2,
        locality_sig: 0x11_22_33_44,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
        amount_q7: 60,
        floor_q7: 0,
    });

    // Run 100 evaporation generations: unpinned decays to 0 & reclaims, pinned survives untouched.
    for _ in 0..100 {
        let _ = tbank.evaporate_all(2);
    }
    assert_eq!(tbank.active_count(), 1);
    assert_eq!(tbank.pinned_count(), 1);
    assert_eq!(tbank.get(0).unwrap().age_epochs, AgeEpochs::new(100));
    assert_eq!(tbank.get(0).unwrap().trace.level_q7, 90);

    // Add a fresh unpinned trace and decayed HorizonMap entry before restart save.
    let _ = tbank.deposit(TraceDeposit {
        id: 3,
        locality_sig: 0x55_66_77_88,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
        amount_q7: 40,
        floor_q7: 0,
    });
    let mut hmap: HorizonMap<HOST_HORIZON_CAP> = HorizonMap::empty();
    let mut budget = StepBudget::new(4);
    let shape = CutShape::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
    let pred = CutFace::actual(7, shape, PolicyTag::NONE, 0, 50, 0x55_66_77_88)
        .unwrap()
        .abstract_upward(&mut budget, 2)
        .unwrap();
    assert!(hmap.retain_predicted(pred, LogicalEpoch::new(100)));
    let _ = hmap.tick_decay(2);

    let mut kstate = KernelState::new(8_000, 0);
    kstate.epoch_id = LogicalEpoch::new(100);
    kstate.residual_trace.deposit(32);

    let live = DormantSpaceState {
        meta: HostMeta {
            schema_version: LMNKL_SCHEMA_VERSION,
            logical_epoch_id: LogicalEpoch::new(100),
            last_active_unix_sec: WallClockSec::new(1_700_000_000),
            evaporation_unit_sec: EvaporationUnitSec::new(60),
            topology_crc32: topo_crc,
            last_pulse: BoundaryPulse::zeroed(),
        },
        kernel_state: kstate,
        trace_bank: tbank,
        bound_bank: bbank,
        horizon_map: hmap,
    };

    let saved_path = store
        .save_state("local/space0.lmnkl", &live, Some(&kp))
        .expect("save signed .lmnkl");
    assert!(saved_path.exists());

    // Reload across simulated process restart and confirm bit-exact 4-organ equality.
    let mut reloaded = store
        .load_state("local/space0.lmnkl", topo_crc)
        .expect("load verified")
        .expect("some state");
    assert_eq!(reloaded, live);
    assert!(reloaded.bound_bank.summary().has_wall_or_fault());

    // Wall-clock rollback (now < last_active_unix_sec) applies 0 ticks safely.
    let rollback_ticks = reloaded.apply_absence_evaporation(WallClockSec::new(1_699_999_000), 2, 0);
    assert_eq!(rollback_ticks, 0);
    assert_eq!(reloaded, live);

    // Wall-clock advance (+300s / 60s = 5 ticks): unpinned & horizon decay, pinned stays 90.
    let before_unpinned = reloaded.trace_bank.get(1).unwrap().trace.level_q7;
    let applied = reloaded.apply_absence_evaporation(WallClockSec::new(1_700_000_300), 2, 0);
    assert_eq!(applied, 5);
    assert_eq!(reloaded.trace_bank.get(0).unwrap().trace.level_q7, 90);
    assert!(reloaded.trace_bank.get(1).unwrap().trace.level_q7 < before_unpinned);

    // Mismatched topology_crc32 fails closed and quarantines file to .corrupt.
    let mismatch = store.load_state("local/space0.lmnkl", topo_crc ^ 0xFFFF);
    assert!(matches!(
        mismatch,
        Err(StateIoError::TopologyCrcMismatch { .. })
    ));
    let corrupt_path = root_dir.join("local/space0.lmnkl.corrupt");
    assert!(corrupt_path.exists());
    assert!(!saved_path.exists());

    let _ = fs::remove_dir_all(&root_dir);
}

#[test]
fn test3_public_local_isolation_indirect_sidechannel_and_ephemeral_deny() {
    let bounds = default_bounds();
    let resonance = default_resonance();
    let root_topo = make_hub_topology(4);
    let pub_child_topo = make_leaf_topology(false);
    let local_child_topo = make_leaf_topology(true);

    let base_bp = AtlasBlueprint {
        spaces: vec![
            SpaceBlueprint {
                name: "root".to_string(),
                parent: None,
                parent_port: 0,
                role_flags: PORT_ROLE_ANCHOR,
                is_local_only: false,
                locality_sig_hint: 0x01_02_03_04,
                topology: root_topo,
                bound_specs: bounds,
                resonance,
                page_locator: PageLocator {
                    blueprint_rel: "root.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                evaporation_unit_sec: None,
            },
            SpaceBlueprint {
                name: "public_sub".to_string(),
                parent: Some(0),
                parent_port: 1,
                role_flags: PORT_ROLE_SUBSPACE,
                is_local_only: false,
                locality_sig_hint: 0x11_22_33_44,
                topology: pub_child_topo,
                bound_specs: bounds,
                resonance,
                page_locator: PageLocator {
                    blueprint_rel: "pub.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                evaporation_unit_sec: None,
            },
        ],
    };
    let atlas_base = TopologyAtlas::from_blueprint(&base_bp).expect("base atlas");

    // Adding a local_only overlay leaves public_base_crc32 100% invariant while changing active_map_crc32.
    let mut with_local_bp = base_bp.clone();
    with_local_bp.spaces.push(SpaceBlueprint {
        name: "local_vault".to_string(),
        parent: Some(0),
        parent_port: 2,
        role_flags: PORT_ROLE_SUBSPACE,
        is_local_only: true,
        locality_sig_hint: 0x99_88_77_66,
        topology: local_child_topo,
        bound_specs: bounds,
        resonance,
        page_locator: PageLocator {
            blueprint_rel: "local.lmnk".to_string(),
            state_rel: Some("local/vault.lmnkl".to_string()),
        },
        executor_slot: None,
        evaporation_unit_sec: None,
    });
    let atlas_with_local = TopologyAtlas::from_blueprint(&with_local_bp).expect("overlay atlas");
    assert_eq!(
        atlas_base.public_base_crc32(),
        atlas_with_local.public_base_crc32()
    );
    assert_ne!(
        atlas_base.active_map_crc32(),
        atlas_with_local.active_map_crc32()
    );

    // Mermaid projection from SSOT includes nodes, scope badges, and edges.
    let mmd = atlas_with_local.render_mermaid(None);
    assert!(mmd.starts_with("flowchart TD\n"));
    assert!(mmd.contains("local_vault [LocalOnly, Dormant]"));
    assert!(mmd.contains("S0 -->|\"p2"));

    // Indirect side-channel: local/secret child folded into parent lane with EGRESS_SINK is blocked!
    let mut leaky_parent = SpaceTopology::empty();
    leaky_parent.port_count = 3;
    leaky_parent.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    leaky_parent.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE);
    leaky_parent.ports[2] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
    leaky_parent.recompute_masks();
    leaky_parent.lane_count = 1;
    leaky_parent.lanes[0] = LaneSpec::new(0b111, 0b001, 64, 0);
    leaky_parent.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    let mut secret_child = make_leaf_topology(false);
    secret_child.ports[1] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_HYPOTHESIS,
    );
    secret_child.recompute_masks();

    let leaky_bp = AtlasBlueprint {
        spaces: vec![
            SpaceBlueprint {
                name: "leaky_root".to_string(),
                parent: None,
                parent_port: 0,
                role_flags: PORT_ROLE_ANCHOR,
                is_local_only: false,
                locality_sig_hint: 0,
                topology: leaky_parent,
                bound_specs: bounds,
                resonance,
                page_locator: PageLocator {
                    blueprint_rel: "leaky.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                evaporation_unit_sec: None,
            },
            SpaceBlueprint {
                name: "secret_sub".to_string(),
                parent: Some(0),
                parent_port: 1,
                role_flags: PORT_ROLE_SUBSPACE,
                is_local_only: false,
                locality_sig_hint: 0,
                topology: secret_child,
                bound_specs: bounds,
                resonance,
                page_locator: PageLocator {
                    blueprint_rel: "secret.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                evaporation_unit_sec: None,
            },
        ],
    };
    assert!(matches!(
        TopologyAtlas::from_blueprint(&leaky_bp),
        Err(AtlasError::IndirectEgressHazard {
            parent_index: 0,
            port: 1
        })
    ));

    // Ephemeral store physically refuses disk persistence.
    let root_dir = unique_temp_dir("ephemeral");
    let eph_store = EquilibriumStore::new(
        root_dir.clone(),
        PersistenceMode::Ephemeral,
        IntegrityPolicy::AllowUnsigned,
    );
    let dummy_state = DormantSpaceState {
        meta: HostMeta {
            schema_version: LMNKL_SCHEMA_VERSION,
            logical_epoch_id: LogicalEpoch::ZERO,
            last_active_unix_sec: WallClockSec::new(100),
            evaporation_unit_sec: EvaporationUnitSec::DISABLED,
            topology_crc32: compute_topology_crc32(&pub_child_topo),
            last_pulse: BoundaryPulse::zeroed(),
        },
        kernel_state: KernelState::new(0, 0),
        trace_bank: TraceBank::empty(),
        bound_bank: BoundBank::new(bounds, [0, 0]).unwrap(),
        horizon_map: HorizonMap::empty(),
    };
    assert_eq!(
        eph_store
            .save_state("state.lmnkl", &dummy_state, None)
            .unwrap_err(),
        StateIoError::EphemeralPersistDenied
    );
    let _ = fs::remove_dir_all(&root_dir);
}

#[test]
fn test4_clearance_commit_mutation_gate_and_dag_cycle_rejection() {
    let bounds = default_bounds();
    let resonance = default_resonance();
    let root_topo = make_hub_topology(4);
    let child_topo = make_leaf_topology(false);

    let bp1 = AtlasBlueprint {
        spaces: vec![SpaceBlueprint {
            name: "root".to_string(),
            parent: None,
            parent_port: 0,
            role_flags: PORT_ROLE_ANCHOR,
            is_local_only: false,
            locality_sig_hint: 0,
            topology: root_topo,
            bound_specs: bounds,
            resonance,
            page_locator: PageLocator {
                blueprint_rel: "root.lmnk".to_string(),
                state_rel: None,
            },
            executor_slot: None,
            evaporation_unit_sec: None,
        }],
    };
    let mut bp2 = bp1.clone();
    bp2.spaces.push(SpaceBlueprint {
        name: "child_v2".to_string(),
        parent: Some(0),
        parent_port: 1,
        role_flags: PORT_ROLE_SUBSPACE,
        is_local_only: false,
        locality_sig_hint: 0xAA_BB_CC_DD,
        topology: child_topo,
        bound_specs: bounds,
        resonance,
        page_locator: PageLocator {
            blueprint_rel: "child_v2.lmnk".to_string(),
            state_rel: None,
        },
        executor_slot: None,
        evaporation_unit_sec: None,
    });

    let root_dir = unique_temp_dir("mutate");
    let store = EquilibriumStore::new(
        root_dir.clone(),
        PersistenceMode::Ephemeral,
        IntegrityPolicy::AllowUnsigned,
    );
    let mut pager = PageManager::from_blueprint(&bp1, store, None, 4, EvaporationUnitSec::DISABLED)
        .expect("pager");
    assert_eq!(pager.atlas().len(), 1);

    // 1. UNTRUSTED_IN pair cannot mint Clearance<Commit> from Lv.1 seam.rs.
    let policy = SeamPolicy::with_egress_triad();
    let shape = CutShape::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
    let trusted_a =
        CutFace::actual(1, shape, PolicyTag::new(POLICY_TAG_PINNED_GUARD), 0, 100, 0).unwrap();
    let untrusted_b =
        CutFace::actual(2, shape, PolicyTag::new(POLICY_TAG_UNTRUSTED_IN), 0, 100, 0).unwrap();
    let untrusted_link = match_verified(&trusted_a, &untrusted_b, &policy).unwrap();
    assert!(untrusted_link.mint_commit_clearance(&policy).is_none());

    // 2. Trusted Actual x Actual link mints Clearance<Commit> -> atomically swaps TopologyAtlas!
    let trusted_b = CutFace::actual(3, shape, PolicyTag::NONE, 0, 100, 0).unwrap();
    let verified_link = match_verified(&trusted_a, &trusted_b, &policy).unwrap();
    let commit_clearance = verified_link
        .mint_commit_clearance(&policy)
        .expect("trusted commit clearance");
    pager
        .commit_atlas_mutation(commit_clearance, &bp2, EvaporationUnitSec::DISABLED)
        .expect("atomic atlas swap");
    assert_eq!(pager.atlas().len(), 2);

    // 3. Cyclic parent blueprint (0 -> 1 -> 0) fails closed with CycleDetected.
    let cyclic_bp = AtlasBlueprint {
        spaces: vec![
            SpaceBlueprint {
                name: "a".to_string(),
                parent: Some(1),
                parent_port: 1,
                role_flags: PORT_ROLE_SUBSPACE,
                is_local_only: false,
                locality_sig_hint: 0,
                topology: root_topo,
                bound_specs: bounds,
                resonance,
                page_locator: PageLocator {
                    blueprint_rel: "a.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                evaporation_unit_sec: None,
            },
            SpaceBlueprint {
                name: "b".to_string(),
                parent: Some(0),
                parent_port: 1,
                role_flags: PORT_ROLE_SUBSPACE,
                is_local_only: false,
                locality_sig_hint: 0,
                topology: root_topo,
                bound_specs: bounds,
                resonance,
                page_locator: PageLocator {
                    blueprint_rel: "b.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                evaporation_unit_sec: None,
            },
        ],
    };
    let commit_clearance_2 = verified_link.mint_commit_clearance(&policy).unwrap();
    assert_eq!(
        TopologyAtlas::commit_mutation(commit_clearance_2, &cyclic_bp).unwrap_err(),
        AtlasError::CycleDetected
    );

    let _ = fs::remove_dir_all(&root_dir);
}

#[test]
fn test5_4096_space_multihop_recursive_unfolding_and_budget_cutoff() {
    // 4-level 4,096-space hierarchy where a targeted resonance chain `r -> h1_0 -> h2_16 -> h3_241`
    // shares the resonant prefix `0xAA_BB_CC_xx` across 3 recursive hops.
    let mut spaces = Vec::with_capacity(4_096);
    let root_topo = make_hub_topology(16);
    let hub_topo = make_hub_topology(16);
    let leaf_topo = make_leaf_topology(false);
    let bounds = default_bounds();
    let resonance = default_resonance();

    spaces.push(SpaceBlueprint {
        name: "r".to_string(),
        parent: None,
        parent_port: 0,
        role_flags: PORT_ROLE_ANCHOR,
        is_local_only: false,
        locality_sig_hint: 0x01_02_03_04,
        topology: root_topo,
        bound_specs: bounds,
        resonance,
        page_locator: PageLocator {
            blueprint_rel: "r.lmnk".to_string(),
            state_rel: None,
        },
        executor_slot: Some(ExecutorSlotId(0)),
        evaporation_unit_sec: Some(EvaporationUnitSec::new(86_400)),
    });

    for i in 0..15usize {
        let sig = if i == 0 {
            0xAA_BB_CC_11
        } else {
            0x10_00_00_00u32.wrapping_add((i as u32) * 0x01_02_03)
        };
        spaces.push(SpaceBlueprint {
            name: format!("h1_{i}"),
            parent: Some(0),
            parent_port: (i + 1) as u8,
            role_flags: PORT_ROLE_SUBSPACE,
            is_local_only: false,
            locality_sig_hint: sig,
            topology: hub_topo,
            bound_specs: bounds,
            resonance,
            page_locator: PageLocator {
                blueprint_rel: format!("h1/{i}.lmnk"),
                state_rel: None,
            },
            executor_slot: None,
            evaporation_unit_sec: Some(EvaporationUnitSec::new(3_600)),
        });
    }

    let l1_start = 1usize;
    let l2_start = spaces.len();
    for p in 0..15usize {
        for c in 0..15usize {
            let idx = spaces.len();
            let sig = if p == 0 && c == 0 {
                0xAA_BB_CC_22
            } else {
                0x20_00_00_00u32.wrapping_add(idx as u32)
            };
            spaces.push(SpaceBlueprint {
                name: format!("h2_{idx}"),
                parent: Some(l1_start + p),
                parent_port: (c + 1) as u8,
                role_flags: PORT_ROLE_SUBSPACE,
                is_local_only: false,
                locality_sig_hint: sig,
                topology: hub_topo,
                bound_specs: bounds,
                resonance,
                page_locator: PageLocator {
                    blueprint_rel: format!("h2/{idx}.lmnk"),
                    state_rel: None,
                },
                executor_slot: None,
                evaporation_unit_sec: Some(EvaporationUnitSec::new(600)),
            });
        }
    }

    let l3_start = spaces.len();
    for p in 0..225usize {
        for c in 0..15usize {
            let idx = spaces.len();
            let sig = if p == 0 && c == 0 {
                0xAA_BB_CC_33
            } else {
                0x30_00_00_00u32.wrapping_add(idx as u32)
            };
            let topo = if p < 32 { hub_topo } else { leaf_topo };
            spaces.push(SpaceBlueprint {
                name: format!("h3_{idx}"),
                parent: Some(l2_start + p),
                parent_port: (c + 1) as u8,
                role_flags: PORT_ROLE_SUBSPACE,
                is_local_only: false,
                locality_sig_hint: sig,
                topology: topo,
                bound_specs: bounds,
                resonance,
                page_locator: PageLocator {
                    blueprint_rel: format!("h3/{idx}.lmnk"),
                    state_rel: None,
                },
                executor_slot: None,
                evaporation_unit_sec: Some(EvaporationUnitSec::new(60)),
            });
        }
    }

    for p in 0..32usize {
        for c in 0..15usize {
            let idx = spaces.len();
            spaces.push(SpaceBlueprint {
                name: format!("l4_{idx}"),
                parent: Some(l3_start + p),
                parent_port: (c + 1) as u8,
                role_flags: PORT_ROLE_SUBSPACE,
                is_local_only: false,
                locality_sig_hint: 0x40_00_00_00u32.wrapping_add(idx as u32),
                topology: leaf_topo,
                bound_specs: bounds,
                resonance,
                page_locator: PageLocator {
                    blueprint_rel: format!("l4/{idx}.lmnk"),
                    state_rel: None,
                },
                executor_slot: None,
                evaporation_unit_sec: Some(EvaporationUnitSec::new(60)),
            });
        }
    }
    assert_eq!(spaces.len(), 4_096);

    let blueprint = AtlasBlueprint { spaces };
    let root_dir = unique_temp_dir("multihop_4096");
    let store = EquilibriumStore::new(
        root_dir.clone(),
        PersistenceMode::Ephemeral,
        IntegrityPolicy::AllowUnsigned,
    );
    let mut pager =
        PageManager::from_blueprint(&blueprint, store, None, 8, EvaporationUnitSec::DISABLED)
            .expect("pager");
    // Unfold only the top 1 resonant child per parent so each hop descends cleanly 1 level deep.
    pager.set_max_unfolds_per_parent(1);

    let telemetry = StaticTelemetrySource::new([6_000, 5_000]);
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::new(0b01, 0b01, 0, 0);
    input.observations[0].lacuna_code = Lacuna::Interior.code();
    input.observations[0].confidence_q7 = 96;

    // 1. With 3-hop budget, unfolding traverses r (0) -> h1_0 (1) -> h2_16 (2) -> h3_241 (3).
    let mut budget_3 = StepBudget::new(3);
    let outcome_3 = pager
        .step_space(
            SpaceId(0),
            &input,
            0xAA_BB_CC_11,
            &telemetry,
            &mut budget_3,
            WallClockSec::new(1_700_000_000),
        )
        .expect("3-hop recursive step");

    assert_eq!(outcome_3.unfolded_children.len(), 3);
    assert_eq!(budget_3.used, 3);
    assert_eq!(outcome_3.unfolded_children[0].hop_depth, 1);
    assert_eq!(outcome_3.unfolded_children[1].hop_depth, 2);
    assert_eq!(outcome_3.unfolded_children[2].hop_depth, 3);
    assert_eq!(outcome_3.unfolded_children[0].child_id, SpaceId(1));
    assert_eq!(
        outcome_3.unfolded_children[1].child_id,
        SpaceId(l2_start as u32)
    );
    assert_eq!(
        outcome_3.unfolded_children[2].child_id,
        SpaceId(l3_start as u32)
    );

    // Zero-trust invariant: every cross-space observation injected at every hop is demoted to
    // Exterior with PORT_OBS_FLAG_CROSS_SPACE set!
    for child in &outcome_3.unfolded_children {
        assert_eq!(child.folded_observation.lacuna(), Lacuna::Exterior);
        assert_ne!(
            child.folded_observation.obs_flags & PORT_OBS_FLAG_CROSS_SPACE,
            0
        );
    }

    // 2. With 2-hop budget, unfolding deterministically stops at depth 2 (never reaches L3!).
    let mut budget_2 = StepBudget::new(2);
    let outcome_2 = pager
        .step_space(
            SpaceId(0),
            &input,
            0xAA_BB_CC_11,
            &telemetry,
            &mut budget_2,
            WallClockSec::new(1_700_000_010),
        )
        .expect("2-hop recursive step");
    assert_eq!(outcome_2.unfolded_children.len(), 2);
    assert_eq!(budget_2.used, 2);
    assert_eq!(outcome_2.unfolded_children[0].hop_depth, 1);
    assert_eq!(outcome_2.unfolded_children[1].hop_depth, 2);

    // Resident organs remain strictly bounded (<= 4 of 4,096 spaces!).
    assert!(pager.resident_count() <= 4);

    let _ = fs::remove_dir_all(&root_dir);
}

#[test]
fn test6_time_axis_boundary_conditions_rollback_huge_sleep_disabled_and_epoch_parity() {
    use liminika_host::{decode_lmnkl, encode_lmnkl};

    let topo = make_leaf_topology(true);
    let topo_crc = compute_topology_crc32(&topo);
    let bounds = default_bounds();
    let bbank = BoundBank::new(bounds, [4_000, 4_000]).unwrap();

    let mut tbank: TraceBank<HOST_TRACE_CAP> = TraceBank::empty();
    let _ = tbank.deposit(TraceDeposit {
        id: 1,
        locality_sig: 0xAA_BB_CC_DD,
        policy_tag: PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        restrict_mask: RESTRICT_PINNED,
        amount_q7: 88,
        floor_q7: 44,
    });
    let _ = tbank.deposit(TraceDeposit {
        id: 2,
        locality_sig: 0x11_22_33_44,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
        amount_q7: 64,
        floor_q7: 0,
    });

    // 1. Disabled evaporation unit (`0`) applies 0 ticks even across `u64::MAX` sleep.
    let mut kstate = KernelState::new(4_000, 4);
    kstate.epoch_id = LogicalEpoch::MAX;
    assert_eq!(kstate.epoch_id.next(), LogicalEpoch::MAX);
    kstate.residual_trace.deposit(40);
    let mut disabled_state = DormantSpaceState {
        meta: HostMeta {
            schema_version: LMNKL_SCHEMA_VERSION,
            logical_epoch_id: LogicalEpoch::MAX,
            last_active_unix_sec: WallClockSec::new(1_700_000_000),
            evaporation_unit_sec: EvaporationUnitSec::DISABLED,
            topology_crc32: topo_crc,
            last_pulse: BoundaryPulse::zeroed(),
        },
        kernel_state: kstate,
        trace_bank: tbank,
        bound_bank: bbank,
        horizon_map: HorizonMap::empty(),
    };
    assert_eq!(
        disabled_state.apply_absence_evaporation(WallClockSec::new(u64::MAX), 2, 4),
        0
    );
    assert_eq!(disabled_state.trace_bank.get(1).unwrap().trace.level_q7, 64);

    // 2. Huge sleep (`u64::MAX`) saturates at MAX_ABSENCE_TICKS (255): unpinned clears, pinned
    //    survives untouched, and residual trace settles strictly at floor (Strict floor=0 vs Echo floor=4).
    let mut huge_sleep_echo = disabled_state.clone();
    huge_sleep_echo.meta.evaporation_unit_sec = EvaporationUnitSec::new(60);
    let ticks = huge_sleep_echo.apply_absence_evaporation(WallClockSec::new(u64::MAX), 2, 4);
    assert_eq!(ticks, 255);
    assert_eq!(huge_sleep_echo.trace_bank.active_count(), 1);
    assert_eq!(
        huge_sleep_echo.trace_bank.get(0).unwrap().trace.level_q7,
        88
    );
    assert_eq!(huge_sleep_echo.kernel_state.residual_trace.level_q7, 4);

    let mut huge_sleep_strict = disabled_state.clone();
    huge_sleep_strict.meta.evaporation_unit_sec = EvaporationUnitSec::new(60);
    huge_sleep_strict.kernel_state.residual_trace = liminika_kernel::EnergyTrace::new(40, 0);
    let _ = huge_sleep_strict.apply_absence_evaporation(WallClockSec::new(u64::MAX), 2, 0);
    assert_eq!(huge_sleep_strict.kernel_state.residual_trace.level_q7, 0);

    // 3. 4-organ epoch mismatch (HostMeta vs KernelState) fails closed on `.lmnkl` decode.
    let mut mismatched = disabled_state;
    mismatched.meta.logical_epoch_id = LogicalEpoch::new(9);
    mismatched.kernel_state.epoch_id = LogicalEpoch::new(10);
    let encoded = encode_lmnkl(&mismatched, None).expect("encode mismatched fixture");
    assert!(matches!(
        decode_lmnkl(&encoded, topo_crc, &IntegrityPolicy::RequireContentHash),
        Err(StateIoError::InvalidSectionPayload(_))
    ));
}
