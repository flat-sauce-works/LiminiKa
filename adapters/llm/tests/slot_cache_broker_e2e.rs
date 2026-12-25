// name: adapters/llm/tests/slot_cache_broker_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-CPU integration tests for `LlmSlotCache` byte-budget LRU, shared-model eviction,
//! atomic cache error paths, and `LlmBrokerClient` restore queue / quarantine invariants.

mod common;

use std::sync::Arc;

use common::{
    broker_policy, btick, calibrate_space_profile, make_probes, rope_geom, setup_profile,
};
use liminika_liminal::LogicalEpoch;
use liminika_llm::runtime_adapter::{DEFAULT_MAX_QUARANTINED_RESTORE_SLOTS, MAX_RESTORE_RETRIES};
use liminika_llm::{
    CalibrationError, CalibrationFingerprint, GPU_VRAM_DELTA_BYTES, LlmBrokerClient,
    LlmRuntimeError, LlmSlotCache, SlotMatchConfig,
};
use liminika_runtime::{
    AxisId, BrokerAction, BrokerClient, BrokerRecencyView, ClientId, ExecutorSlotId,
    MemorySlotStore, ObserverChannel, ObserverIndex, OffloadTier, RawSlotStore, ReclaimResult,
    ResourceBroker, SpaceId,
};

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
    assert_eq!(doms[0].cache().gpu_vram_delta_bytes(), GPU_VRAM_DELTA_BYTES);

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

    slots.delete_slot("s1.lmnkc").unwrap();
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

    rot_slots.delete_slot("s2.lmnkc").unwrap();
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
            .write_confined_slot_atomic(rel, b"CORRUPTED", false)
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
