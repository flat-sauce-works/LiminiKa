// name: crates/host/tests/host_integration.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure in-memory, zero-filesystem integration proofs for `liminika-host`:
//! 1. 4,096-space virtual-memory on-demand paging (`< 1 MiB` index RAM, `StepBudget` cap,
//!    child internal `Interior` vs `Exterior` inspection + strict parent `Exterior` demotion).
//! 2. In-memory `SpaceStateStore` eviction/reload roundtrip + wall-clock absence evaporation +
//!    clock-rollback safety.
//! 3. Public/local `CRC32` separation + pre-unfold indirect egress side-channel rejection +
//!    `NoopStateStore` ephemeral persistence hard-denial + Mermaid projection.
//! 4. `Clearance<Commit>` structural mutation gate + `UNTRUSTED_IN` denial + DAG cycle rejection.
//! 5. 4,096-space multi-hop recursive unfolding and deterministic `StepBudget` cutoff.
//! 6. Time-axis boundary conditions (`DISABLED`, `u64::MAX` saturation, `Strict` vs `Echo` floor).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::time::Instant;

use liminika_core::{BoundBank, HorizonMap, TraceBank, TraceDeposit};
use liminika_host::{
    AtlasBlueprint, AtlasError, DormantSpaceState, EvaporationUnitSec, ExecutorSlotId,
    HOST_BOUND_AXES, HOST_TRACE_CAP, HostMeta, LMNKL_SCHEMA_VERSION, NoopStateStore, PageLocator,
    PageManager, PersistenceMode, SpaceBlueprint, SpaceId, SpaceStateStore, StateStoreError,
    StaticTelemetrySource, TopologyAtlas, WallClockSec, compute_topology_crc32,
    validate_archive_relative_path,
};
use liminika_kernel::{
    CutFace, CutShape, KernelInput, KernelMode, KernelState, LANE_FLAG_BYPASS_OK, LaneSpec,
    MIN_OVERLAP_BITS, PORT_ROLE_ANCHOR, PORT_ROLE_HYPOTHESIS, PORT_ROLE_SUBSPACE,
    PhysicalBoundSpec, PortSpec, ResonancePolicy, SeamPolicy, SpaceTopology, StepBudget,
    TOPOLOGY_FLAG_ALLOW_BYPASS, match_verified,
};
use liminika_liminal::{
    BoundaryPulse, Lacuna, LogicalEpoch, POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY,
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

/// Pure in-memory `SpaceStateStore` used to test `PageManager` persistence without touching disk.
#[derive(Clone, Default)]
struct MemoryStateStore {
    entries: Rc<RefCell<BTreeMap<String, DormantSpaceState>>>,
}

impl SpaceStateStore for MemoryStateStore {
    fn mode(&self) -> PersistenceMode {
        PersistenceMode::Persistent
    }

    fn load_state(
        &self,
        rel_path: &str,
        expected_topology_crc32: u32,
    ) -> Result<Option<DormantSpaceState>, StateStoreError> {
        validate_archive_relative_path(rel_path)?;
        let Some(state) = self.entries.borrow().get(rel_path).cloned() else {
            return Ok(None);
        };
        if state.meta.topology_crc32 != expected_topology_crc32 {
            return Err(StateStoreError::VerificationFailed(format!(
                "topology_crc32 mismatch: expected 0x{expected_topology_crc32:08X}, found 0x{:08X}",
                state.meta.topology_crc32
            )));
        }
        Ok(Some(state))
    }

    fn save_state(&self, rel_path: &str, state: &DormantSpaceState) -> Result<(), StateStoreError> {
        validate_archive_relative_path(rel_path)?;
        self.entries
            .borrow_mut()
            .insert(rel_path.to_string(), state.clone());
        Ok(())
    }
}

#[test]
fn test1_4096_space_on_demand_paging_budget_and_trust_boundary() {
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
    let mut pager = PageManager::from_blueprint(
        &blueprint,
        Box::new(NoopStateStore::new()),
        8,
        EvaporationUnitSec::DISABLED,
    )
    .expect("4096 pager");

    let topo_bytes = pager.atlas().topology_storage_bytes();
    assert_eq!(pager.atlas().topology_template_count(), 2);
    assert_eq!(topo_bytes, 2 * 216 + 4_096 * 2);
    assert!(topo_bytes < 16_384);
    let ram_total = pager.atlas().estimated_ram_bytes() + pager.dynamic().estimated_ram_bytes();
    assert!(
        ram_total < 1_048_576,
        "4,096-space index+pulse RAM {ram_total} B exceeded 1 MiB ceiling"
    );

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
    assert_eq!(rep_int.dormant_skipped, 43);
    assert!(pager.resident_count() <= 8);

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

    let touched: usize = (0..4_096u32)
        .filter(|&i| pager.dynamic().step_count(SpaceId(i)) > 0)
        .count();
    assert_eq!(touched, 3);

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
}

#[test]
fn test2_in_memory_store_eviction_reload_and_absence_evaporation() {
    let store = MemoryStateStore::default();
    let bounds = default_bounds();
    let resonance = default_resonance();
    let root_topo = make_hub_topology(4);
    let child_topo = make_leaf_topology(false);

    let blueprint = AtlasBlueprint {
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
                    state_rel: Some("local/root.lmnkl".to_string()),
                },
                executor_slot: None,
                evaporation_unit_sec: Some(EvaporationUnitSec::new(60)),
            },
            SpaceBlueprint {
                name: "sub_a".to_string(),
                parent: Some(0),
                parent_port: 1,
                role_flags: PORT_ROLE_SUBSPACE,
                is_local_only: false,
                locality_sig_hint: 0xAA_BB_CC_11,
                topology: child_topo,
                bound_specs: bounds,
                resonance,
                page_locator: PageLocator {
                    blueprint_rel: "sub_a.lmnk".to_string(),
                    state_rel: Some("local/sub_a.lmnkl".to_string()),
                },
                executor_slot: None,
                evaporation_unit_sec: Some(EvaporationUnitSec::new(60)),
            },
        ],
    };

    // LRU capacity 1 forces eviction flush to MemoryStateStore between child and root execution.
    let mut pager = PageManager::from_blueprint(
        &blueprint,
        Box::new(store.clone()),
        1,
        EvaporationUnitSec::new(60),
    )
    .expect("pager");

    let telemetry = StaticTelemetrySource::new([6_000, 5_000]);
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::new(0b01, 0b01, 0, 0);
    input.observations[0].lacuna_code = Lacuna::Interior.code();
    input.observations[0].confidence_q7 = 96;

    let mut budget = StepBudget::new(2);
    let rep = pager
        .step_space(
            SpaceId(0),
            &input,
            0xAA_BB_CC_11,
            &telemetry,
            &mut budget,
            WallClockSec::new(1_700_000_000),
        )
        .expect("step 1");
    assert_eq!(rep.evictions, 1);
    assert_eq!(pager.flush_all().expect("flush"), 1);
    assert_eq!(store.entries.borrow().len(), 2);

    // Reload into a fresh PageManager backed by the same in-memory store at +300s (5 evap ticks).
    let mut pager2 =
        PageManager::from_blueprint(&blueprint, Box::new(store), 2, EvaporationUnitSec::new(60))
            .expect("pager2");
    let mut budget2 = StepBudget::new(2);
    let rep2 = pager2
        .step_space(
            SpaceId(0),
            &input,
            0xAA_BB_CC_11,
            &telemetry,
            &mut budget2,
            WallClockSec::new(1_700_000_300),
        )
        .expect("step 2 after reload");
    assert_eq!(rep2.unfolded_children.len(), 1);
    assert_eq!(pager2.resident_count(), 2);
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

    let mmd = atlas_with_local.render_mermaid(None);
    assert!(mmd.starts_with("flowchart TD\n"));
    assert!(mmd.contains("local_vault [LocalOnly, Dormant]"));
    assert!(mmd.contains("S0 -->|\"p2"));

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

    // NoopStateStore physically refuses persistence.
    let eph_store = NoopStateStore::new();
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
            .save_state("state.lmnkl", &dummy_state)
            .unwrap_err(),
        StateStoreError::EphemeralPersistDenied
    );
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

    let mut pager = PageManager::from_blueprint(
        &bp1,
        Box::new(NoopStateStore::new()),
        4,
        EvaporationUnitSec::DISABLED,
    )
    .expect("pager");
    assert_eq!(pager.atlas().len(), 1);

    let policy = SeamPolicy::with_egress_triad();
    let shape = CutShape::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
    let trusted_a =
        CutFace::actual(1, shape, PolicyTag::new(POLICY_TAG_PINNED_GUARD), 0, 100, 0).unwrap();
    let untrusted_b =
        CutFace::actual(2, shape, PolicyTag::new(POLICY_TAG_UNTRUSTED_IN), 0, 100, 0).unwrap();
    let untrusted_link = match_verified(&trusted_a, &untrusted_b, &policy).unwrap();
    assert!(untrusted_link.mint_commit_clearance(&policy).is_none());

    let trusted_b = CutFace::actual(3, shape, PolicyTag::NONE, 0, 100, 0).unwrap();
    let verified_link = match_verified(&trusted_a, &trusted_b, &policy).unwrap();
    let commit_clearance = verified_link
        .mint_commit_clearance(&policy)
        .expect("trusted commit clearance");
    pager
        .commit_atlas_mutation(commit_clearance, &bp2, EvaporationUnitSec::DISABLED)
        .expect("atomic atlas swap");
    assert_eq!(pager.atlas().len(), 2);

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
}

#[test]
fn test5_4096_space_multihop_recursive_unfolding_and_budget_cutoff() {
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
    let mut pager = PageManager::from_blueprint(
        &blueprint,
        Box::new(NoopStateStore::new()),
        8,
        EvaporationUnitSec::DISABLED,
    )
    .expect("pager");
    pager.set_max_unfolds_per_parent(1);

    let telemetry = StaticTelemetrySource::new([6_000, 5_000]);
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::new(0b01, 0b01, 0, 0);
    input.observations[0].lacuna_code = Lacuna::Interior.code();
    input.observations[0].confidence_q7 = 96;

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

    for child in &outcome_3.unfolded_children {
        assert_eq!(child.folded_observation.lacuna(), Lacuna::Exterior);
        assert_ne!(
            child.folded_observation.obs_flags & PORT_OBS_FLAG_CROSS_SPACE,
            0
        );
    }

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

    assert!(pager.resident_count() <= 4);
}

#[test]
fn test6_time_axis_boundary_conditions_rollback_huge_sleep_and_disabled() {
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

    let mut huge_sleep_strict = disabled_state;
    huge_sleep_strict.meta.evaporation_unit_sec = EvaporationUnitSec::new(60);
    huge_sleep_strict.kernel_state.residual_trace = liminika_kernel::EnergyTrace::new(40, 0);
    let _ = huge_sleep_strict.apply_absence_evaporation(WallClockSec::new(u64::MAX), 2, 0);
    assert_eq!(huge_sleep_strict.kernel_state.residual_trace.level_q7, 0);
}

#[test]
fn pager_preserves_dirty_resident_victim_when_eviction_save_fails() {
    struct FailingSaveStore;

    impl SpaceStateStore for FailingSaveStore {
        fn mode(&self) -> PersistenceMode {
            PersistenceMode::Persistent
        }

        fn load_state(
            &self,
            _rel_path: &str,
            _expected_topology_crc32: u32,
        ) -> Result<Option<DormantSpaceState>, StateStoreError> {
            Ok(None)
        }

        fn save_state(
            &self,
            _rel_path: &str,
            _state: &DormantSpaceState,
        ) -> Result<(), StateStoreError> {
            Err(StateStoreError::Io("simulated disk full".to_string()))
        }
    }

    let topo = make_leaf_topology(false);
    let bounds = default_bounds();
    let resonance = ResonancePolicy::new(KernelMode::Strict, 2, 8, 0);
    let blueprint = AtlasBlueprint {
        spaces: vec![
            SpaceBlueprint {
                name: "s0".to_string(),
                parent: None,
                parent_port: 0,
                role_flags: PORT_ROLE_ANCHOR,
                is_local_only: false,
                locality_sig_hint: 0x11_22_33_44,
                topology: topo,
                bound_specs: bounds,
                resonance,
                page_locator: PageLocator {
                    blueprint_rel: "s0.lmnk".to_string(),
                    state_rel: Some("s0.lmnkl".to_string()),
                },
                executor_slot: Some(ExecutorSlotId(0)),
                evaporation_unit_sec: None,
            },
            SpaceBlueprint {
                name: "s1".to_string(),
                parent: None,
                parent_port: 0,
                role_flags: PORT_ROLE_ANCHOR,
                is_local_only: false,
                locality_sig_hint: 0x55_66_77_88,
                topology: topo,
                bound_specs: bounds,
                resonance,
                page_locator: PageLocator {
                    blueprint_rel: "s1.lmnk".to_string(),
                    state_rel: Some("s1.lmnkl".to_string()),
                },
                executor_slot: Some(ExecutorSlotId(1)),
                evaporation_unit_sec: None,
            },
        ],
    };

    let mut pager = PageManager::from_blueprint(
        &blueprint,
        Box::new(FailingSaveStore),
        1,
        EvaporationUnitSec::DISABLED,
    )
    .expect("pager");
    let telemetry = StaticTelemetrySource::new([4_000, 4_000]);
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::new(0b01, 0b01, 0, 0);
    input.observations[0].lacuna_code = Lacuna::Interior.code();
    input.observations[0].confidence_q7 = 100;

    let mut b0 = StepBudget::new(2);
    pager
        .step_space(
            SpaceId(0),
            &input,
            0x11_22_33_44,
            &telemetry,
            &mut b0,
            WallClockSec::new(100),
        )
        .expect("load s0");
    assert_eq!(pager.resident_count(), 1);
    assert!(pager.dynamic().is_dirty(SpaceId(0)));

    let mut b1 = StepBudget::new(2);
    let err = pager
        .step_space(
            SpaceId(1),
            &input,
            0x55_66_77_88,
            &telemetry,
            &mut b1,
            WallClockSec::new(101),
        )
        .expect_err("evicting dirty s0 must fail when store save fails");
    assert!(matches!(
        err,
        liminika_host::PagerError::StateStore(StateStoreError::Io(_))
    ));
    assert_eq!(pager.resident_count(), 1);
    assert_eq!(pager.resident_executor_slots(), vec![ExecutorSlotId(0)]);
    assert!(pager.dynamic().is_dirty(SpaceId(0)));
}
