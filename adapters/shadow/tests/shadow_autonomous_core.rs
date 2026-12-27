// name: adapters/shadow/tests/shadow_autonomous_core.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `Lv.0..2` autonomous core integration tests for `liminika-shadow` (`0` OS I/O,
//! `0 float`, runs identically under both `--no-default-features` and `--all-features`):
//! 1. Width-4 x depth-4 `Sector` 4-Tree (`> 4` split, `<= 2` merge, depth-4 hard cap,
//!    `OutOfExecution` vs `InExecution` view, `Confined` redacted `Debug` & `FoldRecord` rings).
//! 2. Exact integer Tukey box-plot (`n < 4` warmup, `IQR == 0` guard, exact fence boundary vs
//!    exceedance, `i64` extreme range safety) and 1-vs-Rest Box-Pareto (dominance pruning,
//!    all-nondominated total-order tie-break, hard-constraint pre-filter, `Confined` rejection).
//! 3. Undirected `&[u8]` ingress defense (empty, oversized, invalid UTF-8, NUL, control, BiDi,
//!    BOM), directional flip of identical fragments across `Anchor`/`Pull`/`Deny`, auto-derived
//!    4th lane (`Mediate`) -> `Lanes4`, bounded `refine_once`, recursion `<= 1`, and
//!    `Unsatisfiable` circuit breaker.
//! 4. `StablePrefix` / `DynamicTail` partitioner (anti-crowding guarantee for `Deny`/`Pull` under
//!    `Anchor` flood, fail-closed `Deny` overflow, deterministic `u64` prefix digest stability).

use liminika_liminal::{Lacuna, POLICY_TAG_SECRET, Q7_UNIT};
use liminika_shadow::{
    ConfinedFoldLog, ConfinedSectorTree, EffectiveLaneKind, FOLD_RING_CAPACITY,
    FRAGMENT_EXACT_UNIT_CAP, FoldRecord, LANE_EXACT_UNIT_CAP, LaneMountTable, MAX_FRAGMENT_BYTES,
    MAX_MEDIATION_RECURSION, MAX_MOUNT_FRAGMENTS_PER_LANE, MAX_PARTITION_ITEMS, MountLaneKind,
    ObservationSignal, PARETO_AXES, PARETO_MAX_CANDIDATES, PartitionBudget, PartitionItem,
    PartitionRegion, PublicFoldLog, PublicParetoCandidate, PublicSectorTree, RouteLineage,
    SECTOR_LEAF_CAP, SECTOR_MAX_DEPTH, SECTOR_MAX_NODES, SECTOR_MAX_WIDTH, SECTOR_MERGE_THRESHOLD,
    SECTOR_SPLIT_THRESHOLD, SectorCoord, SectorEntry, ShadowSearchError, SlotStrategy,
    TUKEY_MAX_SAMPLES, TUKEY_WARMUP_MIN_SAMPLES, TukeyClassification, TukeySummary,
    UndirectedFragment, compute_tukey_summary, evaluate_public_box_pareto, plan_partition,
};

#[test]
fn sector_four_tree_split_merge_depth_four_cap_and_fold_rings() {
    assert_eq!(SECTOR_MAX_WIDTH, 4);
    assert_eq!(SECTOR_MAX_DEPTH, 4);
    assert_eq!(SECTOR_MAX_NODES, 341);
    assert_eq!(SECTOR_LEAF_CAP, 8);
    assert_eq!(SECTOR_SPLIT_THRESHOLD, 4);
    assert_eq!(SECTOR_MERGE_THRESHOLD, 2);
    assert_eq!(FOLD_RING_CAPACITY, 32);

    // Coordinate validation rejects depth > 4, slot >= 4, and non-zero trailing slots.
    assert_eq!(
        SectorCoord::try_new(5, [0, 0, 0, 0]),
        Err(ShadowSearchError::InvalidSectorCoord)
    );
    assert_eq!(
        SectorCoord::try_new(2, [1, 4, 0, 0]),
        Err(ShadowSearchError::InvalidSectorCoord)
    );
    assert_eq!(
        SectorCoord::try_new(1, [2, 1, 0, 0]),
        Err(ShadowSearchError::InvalidSectorCoord)
    );
    assert_eq!(
        SectorCoord::from_digest(0x1234, 5),
        Err(ShadowSearchError::InvalidSectorCoord)
    );
    let c4 = SectorCoord::from_digest(0b11_10_01_00, 4).expect("depth 4");
    assert_eq!(c4.depth(), 4);
    assert_eq!(c4.slots(), [0, 1, 2, 3]);
    assert_eq!(c4.routing_bits(), 0b11_10_01_00);
    assert_eq!(c4.child(0), Err(ShadowSearchError::InvalidSectorCoord));

    // RouteLineage bijection into SectorCoord.
    let lin = RouteLineage::root(0x55AA, None)
        .extend(2, None, 0x11)
        .expect("d1")
        .extend(3, None, 0x22)
        .expect("d2");
    let lin_coord = SectorCoord::from_lineage(lin);
    assert_eq!(lin_coord.depth(), 2);
    assert_eq!(lin_coord.slots(), [2, 3, 0, 0]);

    // 1. Insert 5 entries routed across distinct slots -> OutOfExecution split (> 4).
    let mut tree = PublicSectorTree::default();
    for i in 0u32..5 {
        let routing = (i as u8) & 0x03;
        let entry = SectorEntry {
            key_digest: 100 + i,
            routing_bits: routing,
            cost: 10 + i,
            lacuna: Lacuna::Interior,
            fold_epoch: 1,
        };
        let coord = tree.insert_entry(entry).expect("insert before split");
        assert_eq!(coord, SectorCoord::ROOT);
    }
    let rep_split = tree.rebalance_out_of_execution().expect("split > 4");
    assert_eq!(rep_split.splits, 1);
    assert_eq!(rep_split.merges, 0);
    assert_eq!(rep_split.active_leaves, 4);
    assert_eq!(rep_split.active_nodes, 5);
    {
        let view = tree.in_execution_view();
        assert_eq!(view.active_leaves(), 4);
        assert_eq!(view.active_nodes(), 5);
        let slot0 = SectorCoord::try_new(1, [0, 0, 0, 0]).expect("slot0");
        let snap0 = view.lookup_leaf(slot0);
        assert_eq!(snap0.coord, slot0);
        assert_eq!(snap0.entry_count, 2);
    }

    // 2. Remove 3 entries leaving 2 combined -> OutOfExecution merge (<= 2).
    assert!(tree.remove_entry_out_of_execution(100));
    assert!(tree.remove_entry_out_of_execution(101));
    assert!(tree.remove_entry_out_of_execution(102));
    assert!(!tree.remove_entry_out_of_execution(999));
    let rep_merge = tree.rebalance_out_of_execution().expect("merge <= 2");
    assert_eq!(rep_merge.splits, 0);
    assert_eq!(rep_merge.merges, 1);
    assert_eq!(rep_merge.active_leaves, 1);
    assert_eq!(rep_merge.active_nodes, 1);

    // 3. Force cascade down to depth 4 cap: 5 entries with identical routing_bits = 0b10_01_11_00.
    let mut deep_tree = PublicSectorTree::new();
    let same_bits: u8 = 0b10_01_11_00;
    for i in 0u32..5 {
        let _ = deep_tree
            .insert_entry(SectorEntry {
                key_digest: 500 + i,
                routing_bits: same_bits,
                cost: 20 + i,
                lacuna: Lacuna::Exterior,
                fold_epoch: 2,
            })
            .expect("deep insert");
    }
    let deep_rep = deep_tree
        .rebalance_out_of_execution()
        .expect("cascade to depth 4");
    assert_eq!(deep_rep.splits, 4);
    assert_eq!(deep_rep.depth_capped_leaves, 1);
    assert_eq!(deep_rep.active_leaves, 13);
    let deep_coord = SectorCoord::try_new(4, [0, 3, 1, 2]).expect("d4");
    let snap = deep_tree.in_execution_view().lookup_leaf(deep_coord);
    assert_eq!(snap.coord, deep_coord);
    assert_eq!(snap.entry_count, 5);

    // Filling depth-4 leaf past SECTOR_LEAF_CAP (8) fails closed with SectorCapacityExceeded.
    for i in 5u32..8 {
        let _ = deep_tree
            .insert_entry(SectorEntry {
                key_digest: 500 + i,
                routing_bits: same_bits,
                cost: 20 + i,
                lacuna: Lacuna::Exterior,
                fold_epoch: 2,
            })
            .expect("fill to 8");
    }
    assert_eq!(
        deep_tree.insert_entry(SectorEntry {
            key_digest: 599,
            routing_bits: same_bits,
            cost: 99,
            lacuna: Lacuna::Exterior,
            fold_epoch: 2,
        }),
        Err(ShadowSearchError::SectorCapacityExceeded)
    );

    // 4. ConfinedSectorTree: redacted Debug, isolated opaque coords, split/merge parity.
    let mut conf_tree = ConfinedSectorTree::default();
    for i in 0u32..5 {
        let _ = conf_tree
            .insert_entry(SectorEntry::from_digest(
                0xA000_0000 | i,
                30 + i,
                Lacuna::Interior,
                4,
            ))
            .expect("conf insert");
    }
    assert_eq!(format!("{conf_tree:?}"), "ConfinedSectorTree([REDACTED])");
    let conf_rep = conf_tree.rebalance_out_of_execution().expect("conf split");
    assert_eq!(conf_rep.splits, 1);
    {
        let cview = conf_tree.in_execution_view();
        assert_eq!(format!("{cview:?}"), "ConfinedSectorView([REDACTED])");
        assert_eq!(cview.active_leaves(), 4);
        let (rc, rcnt) =
            cview.lookup_leaf_coord_and_count(SectorCoord::try_new(1, [0, 0, 0, 0]).unwrap());
        assert_eq!(rc.depth(), 1);
        assert_eq!(rcnt, 2);
    }
    assert!(conf_tree.remove_entry_out_of_execution(0xA000_0000));
    assert!(conf_tree.remove_entry_out_of_execution(0xA000_0001));
    assert!(conf_tree.remove_entry_out_of_execution(0xA000_0002));
    assert_eq!(
        conf_tree
            .rebalance_out_of_execution()
            .expect("conf merge")
            .merges,
        1
    );

    // 5. PublicFoldLog & ConfinedFoldLog 32-entry ring wraparound + Tukey cost bridge.
    let mut pub_log = PublicFoldLog::default();
    assert!(pub_log.is_empty());
    assert_eq!(pub_log.latest(), None);
    for seq in 0u32..40 {
        pub_log.push(FoldRecord {
            turn_seq: seq,
            sector_coord: SectorCoord::ROOT,
            branch_tag: seq,
            lacuna: Lacuna::Interior,
            effective_cost: 10 + seq,
            friction_q7: 2,
            confidence_q7: 100,
            dominated_count: 1,
        });
    }
    assert_eq!(pub_log.len(), 32);
    assert_eq!(pub_log.total_recorded(), 40);
    assert_eq!(pub_log.latest().expect("latest").turn_seq, 39);
    let mut ordered = [FoldRecord::ZEROED; FOLD_RING_CAPACITY];
    assert_eq!(pub_log.copy_chronological(&mut ordered), 32);
    assert_eq!(ordered[0].turn_seq, 8);
    assert_eq!(ordered[31].turn_seq, 39);
    let mut costs = [0i64; FOLD_RING_CAPACITY];
    let c_len = pub_log.extract_costs_i64(&mut costs);
    assert_eq!(c_len, 32);
    let tukey = compute_tukey_summary(&costs[..c_len]);
    assert!(tukey.warmed_up);
    assert_eq!(tukey.classify(25), TukeyClassification::InFence);
    assert_eq!(tukey.classify(200), TukeyClassification::HighOutlier);

    let mut conf_log = ConfinedFoldLog::default();
    assert!(conf_log.is_empty());
    conf_log.push(ordered[0]);
    assert_eq!(conf_log.len(), 1);
    assert_eq!(conf_log.total_recorded(), 1);
    assert_eq!(format!("{conf_log:?}"), "ConfinedFoldLog([REDACTED])");
}

#[test]
fn integer_tukey_exact_fences_zero_iqr_and_box_pareto_total_order() {
    assert_eq!(TUKEY_MAX_SAMPLES, 32);
    assert_eq!(TUKEY_WARMUP_MIN_SAMPLES, 4);
    assert_eq!(PARETO_AXES, 4);
    assert_eq!(PARETO_MAX_CANDIDATES, 16);

    // 1. Empty & warmup (n < 4) suppress outlier classification.
    let empty = compute_tukey_summary(&[]);
    assert_eq!(empty, TukeySummary::EMPTY);
    assert_eq!(empty.classify(999_999), TukeyClassification::Warmup);
    let warm3 = compute_tukey_summary(&[10, 20, 30]);
    assert!(!warm3.warmed_up);
    assert_eq!(warm3.classify(10_000), TukeyClassification::Warmup);
    assert!(!TukeyClassification::Warmup.is_outlier());

    // 2. Exact half-integer quartile fence test (0 rounding loss):
    // [10, 11, 21, 22] => Q1=10.5 (x2=21), Q3=21.5 (x2=43), IQR=11.0 (x2=22).
    // Upper fence = 21.5 + 16.5 = 38.0 exactly; lower fence = 10.5 - 16.5 = -6.0 exactly.
    let exact = compute_tukey_summary(&[22, 10, 21, 11]);
    assert!(exact.warmed_up);
    assert_eq!(exact.q1_x2, 21);
    assert_eq!(exact.q2_x2, 32);
    assert_eq!(exact.q3_x2, 43);
    assert_eq!(exact.iqr_x2, 22);
    assert_eq!(exact.q1_floor(), 10);
    assert_eq!(exact.q2_floor(), 16);
    assert_eq!(exact.q3_floor(), 21);
    assert_eq!(exact.classify(38), TukeyClassification::InFence);
    assert_eq!(exact.classify(39), TukeyClassification::HighOutlier);
    assert!(exact.classify(39).is_outlier());
    assert_eq!(exact.classify(-6), TukeyClassification::InFence);
    assert_eq!(exact.classify(-7), TukeyClassification::LowOutlier);
    assert!(exact.classify(-7).is_outlier());

    // 3. IQR == 0 guard prevents spurious outlier blowup on flat series.
    let flat = compute_tukey_summary(&[50, 50, 50, 50, 50]);
    assert!(flat.is_zero_iqr());
    assert_eq!(flat.classify(50), TukeyClassification::InFence);
    assert_eq!(flat.classify(51), TukeyClassification::ZeroIqrGuarded);
    assert!(!flat.classify(51).is_outlier());

    // 4. Extreme i64 range does not overflow widened i128 fence math.
    let extreme = compute_tukey_summary(&[i64::MIN / 2, -100, 100, i64::MAX / 2]);
    assert!(extreme.warmed_up);
    assert_eq!(extreme.classify(0), TukeyClassification::InFence);

    // 5. PublicParetoCandidate rejects confidential & invalid signals fail-closed.
    let secret_sig = ObservationSignal {
        policy_tag: POLICY_TAG_SECRET,
        ..ObservationSignal::interior(0x1111, 100)
    };
    assert_eq!(
        PublicParetoCandidate::try_from_signal(1, 0, 10, &secret_sig, Lacuna::Interior, false),
        Err(ShadowSearchError::ZoneContamination)
    );
    let bad_sig = ObservationSignal {
        confidence_q7: Q7_UNIT + 1,
        ..ObservationSignal::interior(0x2222, 100)
    };
    assert_eq!(
        PublicParetoCandidate::try_from_signal(2, 1, 10, &bad_sig, Lacuna::Interior, false),
        Err(ShadowSearchError::InvalidSignal)
    );

    // 6. 1-vs-Rest Box-Pareto: hard-excluded candidate stripped BEFORE dominance/Tukey.
    // Candidate 99 has [0, 0, 0, 0] (would dominate everyone if not pre-filtered) but is denied.
    let denied_best = PublicParetoCandidate::new_public(99, 0, [0, 0, 0, 0], true);
    let strong = PublicParetoCandidate::new_public(10, 1, [10, 2, 1, 10], false);
    let trade_a = PublicParetoCandidate::new_public(20, 2, [8, 8, 2, 12], false);
    let trade_b = PublicParetoCandidate::new_public(30, 3, [12, 1, 2, 12], false);
    let dominated = PublicParetoCandidate::new_public(40, 4, [25, 20, 15, 40], false);
    let outlier_bad = PublicParetoCandidate::new_public(50, 5, [9, 900, 1, 12], false);

    let report = evaluate_public_box_pareto(&[
        denied_best,
        dominated,
        outlier_bad,
        trade_b,
        trade_a,
        strong,
    ])
    .expect("box pareto");
    assert_eq!(report.hard_excluded_count, 1);
    assert_eq!(report.admitted_count, 5);
    // Dominated candidate (40) is strictly ranked last below all non-dominated peers.
    let ranked = report.ranked();
    assert_eq!(ranked.last().expect("last").candidate_id, 40);
    assert!(!ranked.last().expect("last").is_nondominated());
    assert!(ranked.last().expect("last").dominated_by_count >= 1);
    // Candidate 50 has an extreme HighOutlier on axis 1 against Rest -> outranked by clean peers.
    let pos_50 = ranked
        .iter()
        .position(|e| e.candidate_id == 50)
        .expect("50");
    let pos_10 = ranked
        .iter()
        .position(|e| e.candidate_id == 10)
        .expect("10");
    assert!(pos_10 < pos_50);
    assert!(ranked[pos_50].rest_high_outlier_axes >= 1);
    // Top candidate converts into monotonic ExternalScoreSlot.
    let best = report.best().expect("best");
    assert!(best.is_nondominated());
    let slot_best = best.to_external_score_slot(10, report.admitted_count);
    let slot_worst = ranked
        .last()
        .expect("worst")
        .to_external_score_slot(10, report.admitted_count);
    assert_eq!(slot_best.delta_cost, 0);
    assert!(slot_worst.delta_cost > slot_best.delta_cost);
    assert_eq!(slot_best.confidence_q7, Q7_UNIT);

    // 7. Identical/all-nondominated candidates produce deterministic total order by candidate_id.
    let tied = [
        PublicParetoCandidate::new_public(7, 0, [10, 5, 5, 5], false),
        PublicParetoCandidate::new_public(3, 1, [10, 5, 5, 5], false),
        PublicParetoCandidate::new_public(5, 2, [10, 5, 5, 5], false),
    ];
    let tied_rep = evaluate_public_box_pareto(&tied).expect("tied");
    assert_eq!(tied_rep.frontier_count, 3);
    assert_eq!(
        [
            tied_rep.ranked()[0].candidate_id,
            tied_rep.ranked()[1].candidate_id,
            tied_rep.ranked()[2].candidate_id,
        ],
        [3, 5, 7]
    );

    // 8. Exceeding PARETO_MAX_CANDIDATES (16) fails closed with CapacityExceeded.
    let too_many = [PublicParetoCandidate::new_public(1, 0, [1, 1, 1, 1], false); 17];
    assert_eq!(
        evaluate_public_box_pareto(&too_many),
        Err(ShadowSearchError::CapacityExceeded)
    );

    // 9. Width-4 frontier augmented with non-frontier sibling peers activates Tukey fences
    //    (|Rest| = 3 + 2 = 5 >= 4) while strictly ranking only the 4 frontier slots (0..4).
    let f0 = PublicParetoCandidate::new_public(101, 0, [5, 110, 0, 0], false); // non-dominated outlier
    let f1 = PublicParetoCandidate::new_public(102, 1, [10, 1, 0, 0], false);
    let f2 = PublicParetoCandidate::new_public(103, 2, [11, 2, 0, 0], false);
    let f3 = PublicParetoCandidate::new_public(104, 3, [12, 1, 0, 0], false);
    let peer_a = PublicParetoCandidate::new_public(201, 0, [14, 2, 0, 0], false);
    let peer_b = PublicParetoCandidate::new_public(202, 0, [15, 1, 0, 0], false);
    let peer_denied = PublicParetoCandidate::new_public(203, 0, [0, 999, 0, 0], true);
    let peer_rep = liminika_shadow::pareto::evaluate_public_box_pareto_with_peers(
        &[f0, f1, f2, f3],
        &[peer_a, peer_b, peer_denied],
    )
    .expect("pareto with peers");
    assert_eq!(peer_rep.admitted_count, 4);
    assert_eq!(peer_rep.hard_excluded_count, 0);
    for e in peer_rep.ranked() {
        assert!(e.slot_index < 4);
    }
    let outlier_entry = peer_rep
        .ranked()
        .iter()
        .find(|e| e.candidate_id == 101)
        .expect("outlier entry");
    assert_eq!(outlier_entry.dominated_by_count, 0);
    assert!(outlier_entry.rest_high_outlier_axes >= 1);
    assert_ne!(peer_rep.best().expect("best").candidate_id, 101);
    assert_eq!(
        liminika_shadow::pareto::evaluate_public_box_pareto_with_peers(&[f1], &too_many),
        Err(ShadowSearchError::CapacityExceeded)
    );
}

#[test]
fn undirected_three_lane_mount_auto_mediate_recursion_and_unsatisfiable_breaker() {
    assert_eq!(MAX_FRAGMENT_BYTES, 4_096);
    assert_eq!(MAX_MOUNT_FRAGMENTS_PER_LANE, 8);
    assert_eq!(FRAGMENT_EXACT_UNIT_CAP, 32);
    assert_eq!(LANE_EXACT_UNIT_CAP, 64);
    assert_eq!(MAX_MEDIATION_RECURSION, 1);

    // 1. Fail-closed ingress validation: empty, whitespace, oversized, bad UTF-8, NUL, ctrl, BiDi, BOM.
    assert_eq!(
        UndirectedFragment::parse_bytes(b""),
        Err(ShadowSearchError::InvalidFragmentInput)
    );
    assert_eq!(
        UndirectedFragment::parse_bytes(b"   \t\r\n  "),
        Err(ShadowSearchError::InvalidFragmentInput)
    );
    let oversized = vec![b'a'; MAX_FRAGMENT_BYTES + 1];
    assert_eq!(
        UndirectedFragment::parse_bytes(&oversized),
        Err(ShadowSearchError::InvalidFragmentInput)
    );
    assert_eq!(
        UndirectedFragment::parse_bytes(&[0xFF, 0xFE]),
        Err(ShadowSearchError::InvalidFragmentInput)
    );
    assert_eq!(
        UndirectedFragment::parse_bytes(b"alpha\0beta"),
        Err(ShadowSearchError::InvalidFragmentInput)
    );
    assert_eq!(
        UndirectedFragment::parse_bytes(b"alpha\x07beta"),
        Err(ShadowSearchError::InvalidFragmentInput)
    );
    assert_eq!(
        UndirectedFragment::parse_bytes("alpha \u{202E} beta".as_bytes()),
        Err(ShadowSearchError::InvalidFragmentInput)
    );
    assert_eq!(
        UndirectedFragment::parse_bytes("\u{FEFF}alpha".as_bytes()),
        Err(ShadowSearchError::InvalidFragmentInput)
    );

    // 2. Identical undirected fragment changes behavior solely by which lane it is mounted into.
    let frag_shared = UndirectedFragment::parse_bytes(b"alpha beta gamma").expect("shared");
    let frag_target = UndirectedFragment::parse_bytes(b"alpha beta").expect("target");
    assert_eq!(frag_shared.byte_len(), 16);
    assert_eq!(frag_shared.unit_count(), 3);
    assert_ne!(frag_shared.content_digest64(), 0);
    assert_ne!(frag_shared.locality_sig(), 0);

    // Mount frag_shared as Anchor + frag_target as Pull => aligned Interior (0 friction).
    let mut aligned_table = LaneMountTable::default();
    aligned_table
        .mount(MountLaneKind::Anchor, frag_shared)
        .expect("mount anchor");
    aligned_table
        .mount(MountLaneKind::Pull, frag_target)
        .expect("mount pull");
    assert_eq!(aligned_table.mounted_count(MountLaneKind::Anchor), 1);
    assert_eq!(aligned_table.mounted_count(MountLaneKind::Pull), 1);
    assert_eq!(aligned_table.mounted_count(MountLaneKind::Deny), 0);
    let v_aligned = aligned_table.derive_mediation(0).expect("aligned");
    assert_eq!(v_aligned.mediate_lacuna, Lacuna::Interior);
    assert_eq!(v_aligned.friction_q7, 0);
    assert_eq!(v_aligned.denied_overlap_units, 0);
    assert_eq!(v_aligned.outside_anchor_units, 0);
    assert_eq!(v_aligned.lanes4.lanes()[0], Lacuna::Interior);
    assert_eq!(v_aligned.lanes4.lanes()[1], Lacuna::Interior);
    assert_eq!(v_aligned.lanes4.lanes()[2], Lacuna::Unobserved);
    assert_eq!(v_aligned.lanes4.lanes()[3], Lacuna::Interior);

    // Mount the EXACT SAME frag_shared as Deny + frag_target as Pull => Unsatisfiable breaker.
    let mut blocked_table = LaneMountTable::new();
    blocked_table
        .mount(MountLaneKind::Deny, frag_shared)
        .expect("mount deny");
    blocked_table
        .mount(MountLaneKind::Pull, frag_target)
        .expect("mount pull");
    assert_eq!(
        blocked_table.derive_mediation(0),
        Err(ShadowSearchError::MediationUnsatisfiable)
    );

    // 3. Partial Deny overlap + drift outside Anchor auto-derives Exterior Mediate, and refine_once
    // trims denied overlap out of Pull without softening Deny.
    let frag_anchor = UndirectedFragment::parse_bytes(b"core north south").expect("anchor");
    let frag_pull = UndirectedFragment::parse_bytes(b"core forbidden drift").expect("pull");
    let frag_deny = UndirectedFragment::parse_bytes(b"forbidden").expect("deny");
    let mut friction_table = LaneMountTable::new();
    friction_table
        .mount(MountLaneKind::Anchor, frag_anchor)
        .expect("anchor");
    friction_table
        .mount(MountLaneKind::Pull, frag_pull)
        .expect("pull");
    friction_table
        .mount(MountLaneKind::Deny, frag_deny)
        .expect("deny");

    let v0 = friction_table.derive_mediation(0).expect("friction v0");
    assert_eq!(v0.mediate_lacuna, Lacuna::Exterior);
    assert_eq!(v0.denied_overlap_units, 1);
    assert_eq!(v0.outside_anchor_units, 1);
    assert_eq!(v0.surviving_pull_units, 2);
    assert!(v0.friction_q7 > 0);
    assert_eq!(v0.active_mask, 0b1111);
    assert_eq!(v0.lanes4.lanes()[3], Lacuna::Exterior);

    let v1 = friction_table.refine_once().expect("refine once");
    assert_eq!(v1.recursion_depth, 1);
    assert_eq!(v1.denied_overlap_units, 0);
    assert_eq!(v1.outside_anchor_units, 1);
    assert_eq!(v1.surviving_pull_units, 2);
    assert!(v1.friction_q7 < v0.friction_q7);

    // Recursion > 1 fails closed.
    assert_eq!(
        friction_table.derive_mediation(2),
        Err(ShadowSearchError::MediationRecursionExceeded)
    );

    // Exceeding MAX_MOUNT_FRAGMENTS_PER_LANE (8) fails closed with CapacityExceeded.
    let mut cap_table = LaneMountTable::new();
    for _ in 0..MAX_MOUNT_FRAGMENTS_PER_LANE {
        cap_table
            .mount(MountLaneKind::Anchor, frag_anchor)
            .expect("within mount cap");
    }
    assert_eq!(
        cap_table.mount(MountLaneKind::Anchor, frag_anchor),
        Err(ShadowSearchError::CapacityExceeded)
    );

    // Signal projection bridges cleanly into Lv.0..2 ObservationSignal.
    let sig = v0.to_observation_signal(110);
    let (lac, _) = sig.classify(16).expect("classify projected signal");
    assert_eq!(lac, Lacuna::Exterior);
}

#[test]
fn stable_prefix_dynamic_tail_partitioner_guarantees_deny_pull_and_prefix_digest() {
    assert_eq!(MAX_PARTITION_ITEMS, 32);

    // 1. Invalid budget fails closed.
    let zero_budget = PartitionBudget {
        total_budget: 0,
        deny_reserved: 0,
        pull_reserved: 0,
        mediate_reserved: 0,
        slot_strategy: SlotStrategy::SharedSingleSlot,
    };
    assert_eq!(
        plan_partition(&[], zero_budget),
        Err(ShadowSearchError::InsufficientPartitionBudget)
    );
    let over_reserved = PartitionBudget {
        total_budget: 50,
        deny_reserved: 30,
        pull_reserved: 25,
        mediate_reserved: 5,
        slot_strategy: SlotStrategy::SharedSingleSlot,
    };
    assert_eq!(
        plan_partition(&[], over_reserved),
        Err(ShadowSearchError::InsufficientPartitionBudget)
    );

    // 2. Massive Anchor flood placed BEFORE Deny/Pull in input can NEVER crowd out Deny or Pull.
    let budget = PartitionBudget {
        total_budget: 100,
        deny_reserved: 20,
        pull_reserved: 30,
        mediate_reserved: 10,
        slot_strategy: SlotStrategy::SharedSingleSlot,
    };
    let turn_a_items = [
        PartitionItem {
            item_id: 1,
            lane: EffectiveLaneKind::Anchor,
            cost: 80,
            content_digest64: 0xAAAA_0001,
            cache_stable: true,
            priority_rank: 0,
        },
        PartitionItem {
            item_id: 2,
            lane: EffectiveLaneKind::Anchor,
            cost: 25,
            content_digest64: 0xAAAA_0002,
            cache_stable: true,
            priority_rank: 1,
        },
        PartitionItem {
            item_id: 3,
            lane: EffectiveLaneKind::Anchor,
            cost: 20,
            content_digest64: 0xAAAA_0003,
            cache_stable: true,
            priority_rank: 2,
        },
        PartitionItem {
            item_id: 10,
            lane: EffectiveLaneKind::Deny,
            cost: 20,
            content_digest64: 0xDDDD_0010,
            cache_stable: true,
            priority_rank: 0,
        },
        PartitionItem {
            item_id: 20,
            lane: EffectiveLaneKind::Pull,
            cost: 30,
            content_digest64: 0xBBBB_0020,
            cache_stable: false,
            priority_rank: 0,
        },
        PartitionItem {
            item_id: 30,
            lane: EffectiveLaneKind::Mediate,
            cost: 10,
            content_digest64: 0xCCCC_0030,
            cache_stable: false,
            priority_rank: 0,
        },
    ];
    let plan_a = plan_partition(&turn_a_items, budget).expect("plan A");
    assert_eq!(plan_a.lane_costs[EffectiveLaneKind::Deny as usize], 20);
    assert_eq!(plan_a.lane_costs[EffectiveLaneKind::Pull as usize], 30);
    assert_eq!(plan_a.lane_costs[EffectiveLaneKind::Mediate as usize], 10);
    // Remaining slack = 40 -> drops the 80-cost Anchor flood, admits 25-cost Anchor (leaves 15, drops 20).
    assert_eq!(plan_a.lane_costs[EffectiveLaneKind::Anchor as usize], 25);
    assert_eq!(plan_a.dropped_count, 2);
    assert_eq!(plan_a.total_cost(), 85);
    assert_eq!(plan_a.stable_prefix().len(), 2);
    assert_eq!(plan_a.dynamic_tail().len(), 2);
    assert_eq!(plan_a.stable_prefix()[0].lane, EffectiveLaneKind::Deny);
    assert_eq!(
        plan_a.stable_prefix()[0].region,
        PartitionRegion::StablePrefix
    );
    assert_eq!(plan_a.stable_prefix()[1].lane, EffectiveLaneKind::Anchor);
    assert_eq!(plan_a.dynamic_tail()[0].lane, EffectiveLaneKind::Pull);
    assert_eq!(
        plan_a.dynamic_tail()[0].region,
        PartitionRegion::DynamicTail
    );
    assert_eq!(plan_a.dynamic_tail()[1].lane, EffectiveLaneKind::Mediate);

    // 3. Turn B replaces DynamicTail (Pull + Mediate) while keeping Deny + Anchor unchanged:
    // StablePrefix digest MUST remain bit-identical and SharedSingleSlot reusable.
    let mut turn_b_items = turn_a_items;
    turn_b_items[4].content_digest64 = 0xBBBB_9999;
    turn_b_items[4].item_id = 21;
    turn_b_items[5].content_digest64 = 0xCCCC_8888;
    let plan_b = plan_partition(&turn_b_items, budget).expect("plan B");
    assert_eq!(plan_a.stable_prefix_digest, plan_b.stable_prefix_digest);
    assert!(plan_a.prefix_matches(&plan_b));
    assert!(plan_a.shared_slot_reusable(&plan_b));

    // Changing a StablePrefix item breaks prefix_matches immediately.
    let mut turn_c_items = turn_a_items;
    turn_c_items[3].content_digest64 ^= 1;
    let plan_c = plan_partition(&turn_c_items, budget).expect("plan C");
    assert_ne!(plan_a.stable_prefix_digest, plan_c.stable_prefix_digest);
    assert!(!plan_a.prefix_matches(&plan_c));

    // 4. Mandatory Deny exceeding total_budget fails closed (never silently truncated).
    let huge_deny = [PartitionItem {
        item_id: 77,
        lane: EffectiveLaneKind::Deny,
        cost: 101,
        content_digest64: 0xDEAD,
        cache_stable: true,
        priority_rank: 0,
    }];
    assert_eq!(
        plan_partition(&huge_deny, budget),
        Err(ShadowSearchError::InsufficientPartitionBudget)
    );
}
