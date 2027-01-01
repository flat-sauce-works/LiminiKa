// name: adapters/llm/tests/slot_cache_broker_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-CPU integration tests for `LlmSlotCache` byte-budget LRU, shared-model eviction,
//! atomic cache error paths, and `LlmBrokerClient` restore queue / quarantine invariants.

mod common;

use std::sync::Arc;

use common::{calibrate_space_profile, make_probes, rope_geom, setup_profile};
use liminika_kernel::{
    KernelInput, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE,
    PORT_ROLE_TEMPORAL, PortSpec, SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{
    LACUNA_CODE_INTERIOR, LogicalEpoch, MAX_PORTS, POLICY_TAG_PINNED_GUARD, PolicyTag,
    PortObservation, RESTRICT_PINNED, ScopeFrame, ScopeMasks, TagClause, TemporalKind,
};
use liminika_llm::runtime_adapter::{DEFAULT_MAX_QUARANTINED_RESTORE_SLOTS, MAX_RESTORE_RETRIES};
use liminika_llm::{
    CalibrationError, CalibrationFingerprint, DEVICE_MEM_DELTA_BYTES, LlmBrokerClient,
    LlmRuntimeError, LlmSlotCache, PagedLlmRuntime, SlotMatchConfig,
};
use liminika_projection::{SIMHASH_BITS, SimHashProjection};
use liminika_runtime::{
    AxisId, AxisReading, AxisTelemetrySource, BrokerAction, BrokerClient, BrokerDecision,
    BrokerPolicy, BrokerRecencyView, ClientId, DecayUnitSec, ExecutorSlotId, GraphBlueprint,
    HoldTicks, MemorySlotStore, NoopStateStore, ObserverChannel, ObserverIndex, OffloadTier,
    PageLocator, ParentBinding, RawSlotStore, ReclaimResult, ResourceBroker, Runtime,
    SpaceBlueprint, SpaceId, StepRequest, WallClockSec, default_runtime_bounds,
    default_runtime_residual,
};

fn broker_policy(enter: u8, exit: u8, evict: u32, suspend: u32, restore: u32) -> BrokerPolicy {
    BrokerPolicy {
        pressure_enter_headroom_q7: enter,
        pressure_exit_headroom_q7: exit,
        evict_hold: HoldTicks::new(evict),
        suspend_hold: HoldTicks::new(suspend),
        restore_hold: HoldTicks::new(restore),
    }
}

fn btick(
    broker: &mut ResourceBroker,
    axis: AxisId,
    headroom: u8,
    doms: &mut [LlmBrokerClient<'_>],
    obs: &ObserverIndex,
    epoch: u32,
) -> BrokerDecision {
    broker.arbitrate_tick(
        &[AxisReading::new(axis, headroom, false)],
        doms,
        obs,
        LogicalEpoch::new(epoch),
    )
}

#[test]
fn byte_budget_lru_and_resource_broker_preserve_focus_floor_and_bit_exact_reload() {
    let (geom, fp, art) = setup_profile(0x4252_4F4B_4552_3031, "broker probe", 12, 0x7777);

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
    let one_priv = cache_a
        .resident(ExecutorSlotId(0))
        .unwrap()
        .private_ram_bytes();
    let tight_budget = cache_a.shared_model_ram_bytes() + one_priv * 3;
    cache_a.set_ram_byte_budget(tight_budget);

    for idx in 2..6u32 {
        let _ = cache_a
            .ensure_loaded(SpaceId(idx), ExecutorSlotId(idx))
            .unwrap();
        assert!(cache_a.resident_ram_bytes() <= tight_budget);
        assert!(cache_a.is_resident(ExecutorSlotId(0)) && cache_a.is_resident(ExecutorSlotId(1)));
    }
    assert!(cache_a.stats().byte_budget_evictions >= 3 && cache_a.resident_count() == 3);

    cache_a.set_ram_byte_budget(1);
    let _ = cache_a
        .ensure_loaded(SpaceId(4), ExecutorSlotId(4))
        .unwrap();
    assert!(
        [0, 1, 4]
            .into_iter()
            .all(|i| cache_a.is_resident(ExecutorSlotId(i)))
    );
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
    let query_vec: Vec<f32> = (0..geom.q_rot_len())
        .map(|i| ((i as f32) * 0.19).cos())
        .collect();
    let b10 = cache_b.resident(ExecutorSlotId(10)).unwrap();
    let base_sig = b10.simhash().encode(&query_vec);
    let base_res = b10.base_prior().residualize(&query_vec);

    let mut observer = ObserverIndex::new(32, 16);
    let main_ch = ObserverChannel::new(0).unwrap();
    for (sid, ep) in [(0, 100), (10, 10), (11, 40), (12, 70), (13, 90)] {
        observer.record_observation(SpaceId(sid), main_ch, LogicalEpoch::new(ep));
    }
    cache_b.set_focus_floor(Some(ExecutorSlotId(13)), None);

    let axis0 = AxisId::new(0).unwrap();
    let mut broker = ResourceBroker::new(broker_policy(32, 80, 2, 4, 2)).unwrap();
    let mut doms = [
        LlmBrokerClient::new(ClientId(1), SpaceId(0), axis0.bit(), true, &mut cache_a),
        LlmBrokerClient::new(ClientId(2), SpaceId(10), axis0.bit(), false, &mut cache_b),
    ];

    assert!(
        btick(&mut broker, axis0, 16, &mut doms, &observer, 120)
            .actions
            .is_empty()
    );
    let d2 = btick(&mut broker, axis0, 16, &mut doms, &observer, 120);
    assert!(matches!(
        d2.actions.as_slice(),
        [BrokerAction::EvictedElasticSlot { axis, client_id: ClientId(2), .. }] if *axis == axis0
    ));
    assert!(!doms[1].cache().is_resident(ExecutorSlotId(10)));
    assert!(doms[1].cache().is_resident(ExecutorSlotId(11)));
    assert!(doms[0].cache().is_resident(ExecutorSlotId(0)));

    let _ = btick(&mut broker, axis0, 16, &mut doms, &observer, 120);
    assert!(!doms[1].cache().is_resident(ExecutorSlotId(11)));
    let _ = btick(&mut broker, axis0, 16, &mut doms, &observer, 120);
    assert!(!doms[1].cache().is_resident(ExecutorSlotId(12)));
    assert!(doms[1].cache().is_resident(ExecutorSlotId(13)));

    let (mut saw_sleep, mut saw_floor) = (false, false);
    for _ in 0..8 {
        if saw_sleep && saw_floor {
            break;
        }
        let d = btick(&mut broker, axis0, 16, &mut doms, &observer, 120);
        saw_sleep |= d.actions.iter().any(|a| {
            matches!(a, BrokerAction::SuspendClient { axis, client_id: ClientId(2), .. } if *axis == axis0)
        });
        saw_floor |= d.actions.iter().any(|a| {
            matches!(a, BrokerAction::FocusedFloorProtected { axis, client_id: ClientId(1), .. } if *axis == axis0)
        });
    }
    assert!(saw_sleep && saw_floor);
    assert_eq!(doms[1].current_tier(), OffloadTier::Tier2);
    assert_eq!(doms[1].cache().resident_count(), 0);
    assert_eq!(doms[1].cache().shared_model_count(), 0);
    assert_eq!(doms[1].cache().resident_ram_bytes(), 0);
    assert!(doms[0].cache().is_resident(ExecutorSlotId(0)));
    assert!(doms[0].cache().is_resident(ExecutorSlotId(1)));
    assert_eq!(
        doms[0].cache().device_mem_delta_bytes(),
        DEVICE_MEM_DELTA_BYTES
    );

    for _ in 0..8 {
        let _ = btick(&mut broker, axis0, 120, &mut doms, &observer, 120);
    }
    assert!(!doms[1].is_suspended());
    let rel = doms[1]
        .cache_mut()
        .ensure_loaded(SpaceId(10), ExecutorSlotId(10))
        .unwrap();
    assert_eq!(rel.artifact(), &art);
    assert_eq!(rel.simhash().encode(&query_vec), base_sig);
    assert_eq!(rel.base_prior().residualize(&query_vec), base_res);
}

#[test]
fn broker_client_requeues_slot_and_holds_tier1_when_tier1_restore_fails() {
    let (_, fp, art) = setup_profile(0xCAFE_1024, "restore probe", 8, 0x1024);
    let slots = Arc::new(MemorySlotStore::new());
    let mut cache = LlmSlotCache::new(
        Box::new(Arc::clone(&slots)),
        fp,
        SlotMatchConfig::default(),
        4,
    );
    for idx in 0..2u32 {
        let s = ExecutorSlotId(idx);
        cache.register_slot(s, format!("s{idx}.lmnkc")).unwrap();
        cache.write_slot_cache(s, &art).unwrap();
        let _ = cache.ensure_loaded(SpaceId(idx), s).unwrap();
    }
    cache.set_focus_floor(Some(ExecutorSlotId(0)), None);

    let obs = ObserverIndex::new(4, 4);
    let recency = BrokerRecencyView::new(&obs, LogicalEpoch::ZERO);
    let axis0 = AxisId::new(0).unwrap();
    let mut dom = LlmBrokerClient::new(ClientId(1), SpaceId(0), axis0.bit(), false, &mut cache);
    assert_eq!(dom.reclaim_one(axis0, recency), ReclaimResult::Freed);
    assert_eq!(
        (dom.current_tier(), dom.queued_restore_count()),
        (OffloadTier::Tier1, 1)
    );

    slots
        .delete_slot(&liminika_runtime::ValidatedRelKey::parse("s1.lmnkc").unwrap())
        .unwrap();
    assert!(!dom.restore_one(axis0));
    assert_eq!(
        (dom.queued_restore_count(), dom.current_tier()),
        (1, OffloadTier::Tier1)
    );

    dom.cache_mut()
        .write_slot_cache(ExecutorSlotId(1), &art)
        .unwrap();
    assert!(dom.restore_one(axis0));
    assert_eq!(
        (dom.queued_restore_count(), dom.current_tier()),
        (0, OffloadTier::Tier0)
    );
}

#[test]
fn slot_cache_purges_unused_shared_models_on_eviction_and_avoids_byte_budget_over_eviction() {
    let geom = rope_geom(32, 2, 2, 4);
    let probes = make_probes("purge probe", 8);
    let refs: Vec<&str> = probes.iter().map(String::as_str).collect();
    let model_hash: u64 = 0x5055_5247_4500_0001;
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &refs, geom);

    let shared_mem = Arc::new(MemorySlotStore::new());
    let lru_cap = 4usize;
    let mut sweep = LlmSlotCache::new(
        Box::new(Arc::clone(&shared_mem)),
        fp,
        SlotMatchConfig::default(),
        lru_cap,
    );
    for idx in 0..32u32 {
        let slot = ExecutorSlotId(idx);
        sweep
            .register_slot(slot, format!("distinct/slot_{idx:02}.lmnkc"))
            .unwrap();
        let art = calibrate_space_profile(model_hash, geom, &refs, 0x9000 + u64::from(idx));
        sweep.write_slot_cache(slot, &art).unwrap();
    }
    for idx in 0..32u32 {
        let _ = sweep
            .ensure_loaded(SpaceId(idx), ExecutorSlotId(idx))
            .unwrap();
        assert!(sweep.shared_model_count() <= lru_cap);
    }
    assert_eq!(
        (sweep.resident_count(), sweep.shared_model_count()),
        (lru_cap, lru_cap)
    );
    assert!(sweep.evict_slot(ExecutorSlotId(31)));
    assert_eq!(sweep.shared_model_count(), lru_cap - 1);

    let mut budget = LlmSlotCache::new(
        Box::new(Arc::clone(&shared_mem)),
        fp,
        SlotMatchConfig::default(),
        8,
    );
    for idx in 0..4u32 {
        budget
            .register_slot(ExecutorSlotId(idx), format!("distinct/slot_{idx:02}.lmnkc"))
            .unwrap();
    }
    for idx in 0..3u32 {
        let _ = budget
            .ensure_loaded(SpaceId(idx), ExecutorSlotId(idx))
            .unwrap();
    }
    budget.set_ram_byte_budget(budget.resident_ram_bytes());
    let _ = budget.ensure_loaded(SpaceId(3), ExecutorSlotId(3)).unwrap();
    assert_eq!(budget.stats().byte_budget_evictions, 1);
    assert_eq!(
        (budget.resident_count(), budget.shared_model_count()),
        (3, 3)
    );
    assert!(!budget.is_resident(ExecutorSlotId(0)));
    assert!(
        [1, 2, 3]
            .into_iter()
            .all(|i| budget.is_resident(ExecutorSlotId(i)))
    );
}

#[test]
fn broker_client_deduplicates_restore_queue_and_skips_already_resident_entries() {
    let (_, fp, art) = setup_profile(0x4445_4455_5000_0001, "dedup probe", 8, 0xBEEF);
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
    let recency = BrokerRecencyView::new(&obs, LogicalEpoch::ZERO);
    let axis0 = AxisId::new(0).unwrap();
    let mut dom = LlmBrokerClient::new(ClientId(1), SpaceId(0), axis0.bit(), false, &mut cache);

    for _ in 0..5 {
        assert_eq!(dom.reclaim_one(axis0, recency), ReclaimResult::Freed);
        assert_eq!(dom.queued_restore_count(), 1);
        let _ = dom
            .cache_mut()
            .ensure_loaded(SpaceId(1), ExecutorSlotId(1))
            .unwrap();
    }
    let _ = dom
        .cache_mut()
        .ensure_loaded(SpaceId(2), ExecutorSlotId(2))
        .unwrap();
    assert_eq!(dom.reclaim_one(axis0, recency), ReclaimResult::Freed);
    assert_eq!(dom.reclaim_one(axis0, recency), ReclaimResult::Freed);
    assert_eq!(dom.queued_restore_count(), 2);

    let _ = dom
        .cache_mut()
        .ensure_loaded(SpaceId(2), ExecutorSlotId(2))
        .unwrap();
    assert!(dom.restore_one(axis0));
    assert!(dom.cache().is_resident(ExecutorSlotId(1)));
    assert!(dom.cache().is_resident(ExecutorSlotId(2)));
    assert_eq!(
        (dom.queued_restore_count(), dom.current_tier()),
        (0, OffloadTier::Tier0)
    );
}

#[test]
fn cache_errors_avoid_dummy_ids_and_lmnkc_writes_are_atomic_and_reject_symlinks() {
    let (_, fp, art) = setup_profile(0x5555_6666_7777_8888, "atomic probe", 8, 0xCAFE);
    let cache = LlmSlotCache::in_memory(fp, SlotMatchConfig::default(), 2);

    assert!(matches!(
        cache
            .write_slot_cache(ExecutorSlotId(77), &art)
            .unwrap_err(),
        LlmRuntimeError::UnregisteredSlot {
            space: None,
            slot: Some(ExecutorSlotId(77))
        }
    ));

    let mut bad_art = art.clone();
    bad_art.base_prior.mean[0] = f32::NAN;
    assert!(matches!(
        cache
            .write_shared_cache("models/bad.lmnkc", &bad_art)
            .unwrap_err(),
        LlmRuntimeError::SharedCalibration {
            error: CalibrationError::NonFinite
        }
    ));

    cache
        .write_shared_cache("models/shared.lmnkc", &art)
        .unwrap();
    cache
        .write_shared_cache("models/shared.lmnkc", &art)
        .unwrap();
    assert!(matches!(
        cache
            .write_shared_cache("../escape.lmnkc", &art)
            .unwrap_err(),
        LlmRuntimeError::PathGuard(_)
    ));
}

#[test]
fn broker_client_restore_one_rotates_failing_slot_instead_of_livelocking() {
    let (_, fp, art) = setup_profile(0x6666_7777_8888_9999, "rotate probe", 8, 0xBEEF);
    let rot_slots = Arc::new(MemorySlotStore::new());
    let mut cache = LlmSlotCache::new(
        Box::new(Arc::clone(&rot_slots)),
        fp,
        SlotMatchConfig::default(),
        4,
    );
    for idx in 0..3u32 {
        let s = ExecutorSlotId(idx);
        cache.register_slot(s, format!("s{idx}.lmnkc")).unwrap();
        cache.write_slot_cache(s, &art).unwrap();
        let _ = cache.ensure_loaded(SpaceId(idx), s).unwrap();
    }
    cache.set_focus_floor(Some(ExecutorSlotId(0)), None);

    let obs = ObserverIndex::new(4, 4);
    let recency = BrokerRecencyView::new(&obs, LogicalEpoch::ZERO);
    let axis0 = AxisId::new(0).unwrap();
    let mut dom = LlmBrokerClient::new(ClientId(1), SpaceId(0), axis0.bit(), false, &mut cache);
    assert_eq!(dom.reclaim_one(axis0, recency), ReclaimResult::Freed);
    assert_eq!(dom.reclaim_one(axis0, recency), ReclaimResult::Freed);
    assert_eq!(dom.queued_restore_count(), 2);

    rot_slots
        .delete_slot(&liminika_runtime::ValidatedRelKey::parse("s2.lmnkc").unwrap())
        .unwrap();
    assert!(!dom.restore_one(axis0));
    assert!(!dom.cache().is_resident(ExecutorSlotId(2)) && dom.queued_restore_count() == 2);
    assert!(dom.restore_one(axis0));
    assert!(dom.cache().is_resident(ExecutorSlotId(1)) && dom.queued_restore_count() == 1);
}

#[test]
fn broker_client_quarantine_bounds_capacity_prevents_spin_and_resets_retries_on_clear() {
    let (_, fp, art) = setup_profile(0x5143_4150_0000_0001, "qcap probe", 8, 0x7711);
    let q_slots = Arc::new(MemorySlotStore::new());
    let mut cache = LlmSlotCache::new(
        Box::new(Arc::clone(&q_slots)),
        fp,
        SlotMatchConfig::default(),
        8,
    );
    let mut rels = Vec::new();
    for idx in 0..4u32 {
        let (slot, rel) = (ExecutorSlotId(idx), format!("q/s{idx}.lmnkc"));
        cache.register_slot(slot, rel.clone()).unwrap();
        cache.write_slot_cache(slot, &art).unwrap();
        rels.push(rel);
        let _ = cache.ensure_loaded(SpaceId(idx), slot).unwrap();
    }

    let axis0 = AxisId::new(0).unwrap();
    assert_eq!(
        LlmBrokerClient::new(ClientId(99), SpaceId(0), axis0.bit(), false, &mut cache)
            .quarantine_capacity(),
        DEFAULT_MAX_QUARANTINED_RESTORE_SLOTS
    );
    let mut dom = LlmBrokerClient::new(ClientId(1), SpaceId(0), axis0.bit(), false, &mut cache)
        .with_quarantine_capacity(2);
    assert!(
        dom.quarantine_capacity() == 2 && dom.suspend_client() && dom.queued_restore_count() == 4
    );
    for rel in &rels[1..4] {
        q_slots
            .write_confined_slot_atomic(
                &liminika_runtime::ValidatedRelKey::parse(rel).unwrap(),
                b"CORRUPTED",
            )
            .unwrap();
    }

    let mut broker = ResourceBroker::new(broker_policy(40, 80, 1, 2, 1)).unwrap();
    let obs = ObserverIndex::new(8, 8);
    let mut doms = [dom];
    let mut restored_events = 0usize;
    for tick in 1..=(1 + 3 * u32::from(MAX_RESTORE_RETRIES) + 12) {
        let dec = btick(&mut broker, axis0, 120, &mut doms, &obs, tick);
        if !dec.actions.is_empty() {
            assert!(matches!(
                dec.actions.as_slice(),
                [BrokerAction::RestoredOneSlot { axis, client_id: ClientId(1), .. }] if *axis == axis0
            ));
            restored_events += 1;
        }
        assert!(doms[0].quarantined_restore_count() <= 2);
    }
    assert_eq!(restored_events, 1);
    assert!(doms[0].cache().is_resident(ExecutorSlotId(0)) && !doms[0].is_suspended());
    assert_eq!(doms[0].current_tier(), OffloadTier::Tier1);
    assert_eq!(doms[0].queued_restore_count(), 0);
    assert_eq!(doms[0].quarantined_restore_count(), 2);
    assert_eq!(doms[0].quarantine_overflow_evictions(), 1);

    let retained: Vec<ExecutorSlotId> = doms[0]
        .quarantined_slots()
        .iter()
        .map(|&(_, s)| s)
        .collect();
    assert_eq!(retained.len(), 2);
    let (first_ret, second_ret) = (retained[0], retained[1]);

    assert!(doms[0].clear_quarantine_slot(first_ret));
    assert!(!doms[0].clear_quarantine_slot(ExecutorSlotId(99)));
    assert_eq!(
        (
            doms[0].queued_restore_count(),
            doms[0].quarantined_restore_count()
        ),
        (1, 1)
    );
    for _ in 1..MAX_RESTORE_RETRIES {
        assert!(!doms[0].restore_one(axis0) && doms[0].queued_restore_count() == 1);
    }
    assert!(!doms[0].restore_one(axis0));
    assert_eq!(
        (
            doms[0].queued_restore_count(),
            doms[0].quarantined_restore_count()
        ),
        (0, 2)
    );

    doms[0].cache().write_slot_cache(first_ret, &art).unwrap();
    doms[0].cache().write_slot_cache(second_ret, &art).unwrap();
    assert_eq!(doms[0].clear_all_quarantine(), 2);
    assert_eq!(doms[0].quarantined_restore_count(), 0);
    assert_eq!(doms[0].quarantine_overflow_evictions(), 0);
    assert_eq!(doms[0].queued_restore_count(), 2);
    assert!(doms[0].restore_one(axis0) && doms[0].current_tier() == OffloadTier::Tier1);
    assert!(doms[0].restore_one(axis0) && doms[0].current_tier() == OffloadTier::Tier0);
    assert!(doms[0].queued_restore_count() == 0 && !doms[0].restore_one(axis0));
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
        .write_confined_slot_atomic(
            &liminika_runtime::ValidatedRelKey::parse("slots/s0.lmnkc").unwrap(),
            b"CORRUPTED_LMNKC",
        )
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
    struct NominalTelemetry;
    impl AxisTelemetrySource for NominalTelemetry {
        fn sample_q15(&self) -> [u16; 2] {
            [4_096, 4_096]
        }
        fn faults(&self) -> [bool; 2] {
            [false, false]
        }
    }

    let build_topo = |port_count: usize, secondary_role: u8| {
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
    };
    let geom = rope_geom(16, 4, 2, 4);
    let probes = make_probes("direct broker probe", 8);
    let refs: Vec<&str> = probes.iter().map(String::as_str).collect();
    let model_hash: u64 = 0x51A7_000D;
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &refs, geom);
    let art = calibrate_space_profile(model_hash, geom, &refs, 0x000D);

    let mk = |name: &str, parent: Option<(usize, u8)>, slot: u32, sig: u32| {
        let topo = if parent.is_none() {
            build_topo(MAX_PORTS, PORT_ROLE_SUBSPACE)
        } else {
            build_topo(2, PORT_ROLE_TEMPORAL)
        };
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
            is_local_only: false,
            locality_sig_hint: sig,
            space_tag: 0,
            topology: topo,
            bound_specs: default_runtime_bounds(),
            residual: default_runtime_residual(),
            page_locator: PageLocator {
                blueprint_rel: format!("{name}.lmnk"),
                state_rel: None,
            },
            executor_slot: Some(ExecutorSlotId(slot)),
            absence_mode: None,
            root_domain: None,
        }
    };
    let bp = GraphBlueprint {
        spaces: vec![
            mk("focus_space", None, 0, 0x1111_0001),
            mk("stale_space", Some((0, 1)), 1, 0x2222_0002),
            mk("recent_space", Some((0, 2)), 2, 0x3333_0003),
        ],
        cross_links: Vec::new(),
    };
    let origin = WallClockSec::new(1_760_000_000);
    let host_rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("runtime")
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
        inp.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b01,
            read: 0b01,
            write: 0,
        });
        inp.observations[0] = PortObservation {
            locality_sig: sig,
            lacuna_code: LACUNA_CODE_INTERIOR,
            confidence_q7: 100,
            ..PortObservation::unobserved()
        };
        let mut budget = StepBudget::new(1);
        let _ = paged
            .step_space(StepRequest {
                focus_id: SpaceId(sid),
                base_input: &inp,
                query_sig: sig,
                telemetry: &NominalTelemetry,
                hop_budget: &mut budget,
                now_unix_sec: origin.saturating_add_sec(dt),
            })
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
            cache.device_mem_delta_bytes()
        ),
        (1, 64, DEVICE_MEM_DELTA_BYTES)
    );

    assert_eq!(DEVICE_MEM_DELTA_BYTES, 0);
    let s0 = cache.resident(ExecutorSlotId(0)).unwrap();
    for idx in 1..64u32 {
        let s = cache.resident(ExecutorSlotId(idx)).unwrap();
        assert!(Arc::ptr_eq(s0.shared_artifact(), s.shared_artifact()));
        assert!(Arc::ptr_eq(s0.shared_simhash(), s.shared_simhash()));
    }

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
fn slot_cache_error_variants_are_sanitized_and_exercised() {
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
