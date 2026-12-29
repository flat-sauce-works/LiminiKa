// name: apps/liminika/kit/tests/memory_long_horizon_stress.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Tier 3 pure-Rust deterministic `10,000`-turn long-horizon stress test (`--no-default-features`
//! WASM-compatible, `0` LLM, `0` OS I/O, `0` network, `0` external deps):
//! - Proves `O(log_4 T)` `4^d` pyramid frontier scaling (`depth == 4`, `frontier_ref_count <= 16`)
//!   across `10,000` turns with `leaf_record_capacity = 32`.
//! - Proves structural old-constraint revocation (Turn `5` constraint revoked at Turn `60` never
//!   resurrects when expanding the Turn `5` leaf at Turn `10,000`).
//! - Proves `domain_tag` isolation, per-turn expansion cap (`<= 4` nodes), synthetic cycle
//!   rejection, 3-depth `Release` (Depth 1 mask, Depth 2 RAM + `ConfinedSectorTree`/
//!   `ConfinedFoldLog` scrub, Depth 3 cold `delete_blob` before RAM scrub), and irreversible
//!   `BroadcastProfile` lockout.
//! - Proves paired-world `INV-09` 0-bit non-interference across interleaved confined memory turns.

use liminika_kit::{
    CompositeTurnRequest, KitError, MemoryReleaseDepth, PublicMediationInput, ShadowAblationStage,
    ShadowCompositeBoard, ShadowLaneFragment, ShadowMemorySession, WasmDeterministicCryptoBackend,
};
use liminika_runtime::{
    BaseArtifactPolicy, ConfinedMemoryPyramid, CounterNonceSource, LocalBlobStore,
    MEMORY_NODE_SCHEMA_V1, MemoryBlobStore, MemoryNodeHeader, MemoryPyramidConfig,
    MemoryPyramidError, MemoryRecordInput, MemoryRecordKind, PublicMemoryNodeEncodeInput,
    PublicMemoryPyramid, ScopeMasks, SlotKek, encode_public_memory_node_lmnkb,
    public_memory_blob_key,
};
use liminika_shadow::{ExpansionPolicy, LocalFrameSpec, NullContextProvider, ObservationSignal};

const TOTAL_STRESS_TURNS: u64 = 10_000;
const REVOKED_SCOPE_KEY: u64 = 42;
const ACTIVE_SCOPE_KEY: u64 = 77;
const PUBLIC_DOMAIN_TAG: u64 = 0x8000_0000_0000_1000;
const CONFINED_DOMAIN_TAG: u64 = 0x8000_0000_0000_2000;

#[test]
fn ten_thousand_turn_memory_pyramid_scaling_revocation_release_and_ni_stress() {
    let backend = WasmDeterministicCryptoBackend;
    let store = MemoryBlobStore::new();
    let nonces = CounterNonceSource::new(0xDEAD_BEEF_1000_0001);
    let mut raw_kek = [0x6Bu8; 32];
    let kek = SlotKek::from_bytes_zeroizing(&mut raw_kek).expect("kek");

    let cfg = MemoryPyramidConfig {
        leaf_record_capacity: 32,
        max_expand_nodes_per_turn: 4,
        max_expand_bytes_per_turn: 128 * 1024,
        max_stored_nodes: 2_048,
    };
    let pub_mem = PublicMemoryPyramid::new(
        PUBLIC_DOMAIN_TAG,
        0xCAFE_BABE,
        "MIT OR Apache-2.0",
        "tier3-stress-10k",
        cfg,
    )
    .expect("public pyramid");
    let conf_mem =
        ConfinedMemoryPyramid::new(CONFINED_DOMAIN_TAG, [0xA4u8; 32], cfg).expect("conf pyramid");
    let board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("board");
    let mut session = ShadowMemorySession::new(board, pub_mem, Some(conf_mem));

    let deny_frag = ShadowLaneFragment::parse_public("forbidden_legacy_marker").expect("deny");
    let anchor_frag = ShadowLaneFragment::parse_public("stable_long_horizon_anchor").expect("anc");

    // 1. Run 10,000 deterministic turns into the `4^d` public pyramid:
    //    - Turn 5: Constraint under scope 42 (`gen = 1`).
    //    - Turn 60: RevocationTombstone under scope 42 (`gen = 2`).
    //    - Turn 100: Constraint under scope 77 (`gen = 1`), superseded at Turn 5,000 (`gen = 2`).
    //    - Every 500th turn: expand the latest cold leaf into `PublicMediationIr`.
    for turn in 1..=TOTAL_STRESS_TURNS {
        let (scope_key, generation, kind, payload_owned): (u64, u64, MemoryRecordKind, String) =
            match turn {
                5 => (
                    REVOKED_SCOPE_KEY,
                    1,
                    MemoryRecordKind::Constraint,
                    "revoked_turn5_constraint".to_string(),
                ),
                60 => (
                    REVOKED_SCOPE_KEY,
                    2,
                    MemoryRecordKind::RevocationTombstone,
                    String::new(),
                ),
                100 => (
                    ACTIVE_SCOPE_KEY,
                    1,
                    MemoryRecordKind::Constraint,
                    "superseded_turn100_rule".to_string(),
                ),
                5_000 => (
                    ACTIVE_SCOPE_KEY,
                    2,
                    MemoryRecordKind::Constraint,
                    "active_turn5000_rule".to_string(),
                ),
                _ => (
                    0,
                    1,
                    MemoryRecordKind::Fact,
                    format!("fact_t{turn:05}_forbidden_legacy_marker_ok"),
                ),
            };
        let _ = session
            .append_public_memory_record(
                MemoryRecordInput {
                    span_id: turn,
                    epoch: turn,
                    scope_key,
                    generation,
                    kind,
                    payload: payload_owned.as_bytes(),
                },
                &store,
                &backend,
                None,
            )
            .expect("append public 10k");

        if turn % 500 == 0
            && let Some(latest_leaf) = session.public_memory().leaf_refs().last().copied()
        {
            let exp = session
                .expand_public_memory_for_ir(
                    &[latest_leaf.node_blake3],
                    false,
                    &store,
                    &BaseArtifactPolicy::RequireContentHash,
                    &backend,
                    &backend,
                )
                .expect("periodic expand");
            let outcome = session
                .board_mut()
                .step_public(
                    &CompositeTurnRequest {
                        ablation_stage: Some(ShadowAblationStage::FramePartition),
                        anchor_fragment: Some(anchor_frag.fragment()),
                        deny_fragment: Some(deny_frag.fragment()),
                        ..CompositeTurnRequest::default()
                    },
                    &NullContextProvider,
                )
                .expect("step public");
            let ir_in = PublicMediationInput {
                anchor: Some(&anchor_frag),
                deny: Some(&deny_frag),
                memory_slots: &exp.slots,
                ..PublicMediationInput::default()
            };
            let ir = session.build_public_mediation_ir(&ir_in, &outcome);
            assert!(
                ir.memory_slots()
                    .iter()
                    .all(|s| !s.content.as_str().contains("forbidden_legacy_marker"))
            );
        }
    }

    let _ = session
        .flush_public_memory_leaf(&store, &backend, None)
        .expect("final flush");

    // 2. Verify O(log_4 T) pyramid depth and bounded active frontier (`313` leaves -> depth 4,
    //    256 leaves collapsed into 1 depth-4 root).
    assert_eq!(session.public_memory().total_records_appended(), 10_000);
    assert_eq!(session.public_memory().leaf_refs().len(), 313);
    assert_eq!(session.public_memory().max_active_depth(), 4);
    assert!(
        session.public_memory().frontier_ref_count() <= 16,
        "frontier must remain O(log_4 T), got {}",
        session.public_memory().frontier_ref_count()
    );

    // 3. Structural non-resurrection at Turn 10,000:
    //    - Leaf 0 (turns 1..=32) contains Turn 5 constraint -> MUST stay filtered out.
    //    - Leaf 3 (turns 97..=128) contains superseded Turn 100 constraint -> MUST stay filtered.
    //    - Leaf 156 (turns 4,993..=5,024) contains active Turn 5,000 constraint -> MUST survive.
    let leaf0 = session.public_memory().leaf_refs()[0].node_blake3;
    let leaf3 = session.public_memory().leaf_refs()[3].node_blake3;
    let leaf156 = session.public_memory().leaf_refs()[156].node_blake3;
    let turn10k_exp = session
        .expand_public_memory_for_ir(
            &[leaf0, leaf3, leaf156],
            false,
            &store,
            &BaseArtifactPolicy::RequireContentHash,
            &backend,
            &backend,
        )
        .expect("expand leaves at Turn 10,000");
    assert!(turn10k_exp.expansion.filtered_out_count >= 2);
    assert!(
        turn10k_exp
            .expansion
            .records
            .iter()
            .all(|r| r.payload.as_slice() != b"revoked_turn5_constraint")
    );
    assert!(
        turn10k_exp
            .expansion
            .records
            .iter()
            .all(|r| r.payload.as_slice() != b"superseded_turn100_rule")
    );
    assert!(
        turn10k_exp
            .expansion
            .records
            .iter()
            .any(|r| r.payload.as_slice() == b"active_turn5000_rule")
    );

    // 4. Fail-closed bounds: >4 nodes per turn -> LimitExceeded; wrong domain_tag ->
    //    DomainTagMismatch; non-descending cycle -> CycleOrDepthViolation.
    let five_leaves: Vec<[u8; 32]> = session
        .public_memory()
        .leaf_refs()
        .iter()
        .take(5)
        .map(|r| r.node_blake3)
        .collect();
    assert_eq!(
        session.expand_public_memory_for_ir(
            &five_leaves,
            false,
            &store,
            &BaseArtifactPolicy::RequireContentHash,
            &backend,
            &backend,
        ),
        Err(KitError::Memory(MemoryPyramidError::LimitExceeded))
    );

    let wrong_domain = PublicMemoryPyramid::new(
        PUBLIC_DOMAIN_TAG ^ 1,
        0xCAFE_BABE,
        "MIT OR Apache-2.0",
        "wrong-domain",
        cfg,
    )
    .expect("wrong domain");
    assert_eq!(
        wrong_domain.expand_nodes(
            &[leaf0],
            false,
            &store,
            &BaseArtifactPolicy::RequireContentHash,
            &backend,
            &backend,
        ),
        Err(MemoryPyramidError::DomainTagMismatch)
    );

    let cyc_hdr = MemoryNodeHeader {
        schema_version: MEMORY_NODE_SCHEMA_V1,
        depth: 1,
        child_count: 1,
        record_count: 0,
        min_epoch: 1,
        max_epoch: 32,
        total_payload_bytes: 0,
        node_flags: 0,
    };
    let (c1_bytes, c1_dig) = encode_public_memory_node_lmnkb(
        &PublicMemoryNodeEncodeInput {
            domain_tag: PUBLIC_DOMAIN_TAG,
            topology_crc32: 0xCAFE_BABE,
            header: cyc_hdr,
            child_digests: &[leaf0],
            records: &[],
            declared_license_spdx: "MIT",
            producer_tag: "cyc-child",
        },
        &backend,
        None,
    )
    .expect("cyc child");
    store
        .put_blob(&public_memory_blob_key(&c1_dig), &c1_bytes)
        .expect("put cyc child");
    let (p1_bytes, p1_dig) = encode_public_memory_node_lmnkb(
        &PublicMemoryNodeEncodeInput {
            domain_tag: PUBLIC_DOMAIN_TAG,
            topology_crc32: 0xCAFE_BABE,
            header: cyc_hdr,
            child_digests: &[c1_dig],
            records: &[],
            declared_license_spdx: "MIT",
            producer_tag: "cyc-parent",
        },
        &backend,
        None,
    )
    .expect("cyc parent");
    store
        .put_blob(&public_memory_blob_key(&p1_dig), &p1_bytes)
        .expect("put cyc parent");
    assert_eq!(
        session.expand_public_memory_for_ir(
            &[p1_dig],
            false,
            &store,
            &BaseArtifactPolicy::RequireContentHash,
            &backend,
            &backend,
        ),
        Err(KitError::Memory(MemoryPyramidError::CycleOrDepthViolation))
    );

    // 5. Confined `LMM2` 3-depth Release + `ConfinedSectorTree`/`ConfinedFoldLog` scrub +
    //    irreversible BroadcastProfile lockout.
    for i in 1..=64u64 {
        let _ = session
            .append_confined_memory_record(
                MemoryRecordInput {
                    span_id: i,
                    epoch: i,
                    scope_key: 99,
                    generation: i,
                    kind: MemoryRecordKind::Constraint,
                    payload: b"confined_stress_secret_payload",
                },
                &store,
                &kek,
                &backend,
                &backend,
                &nonces,
            )
            .expect("append confined");
    }
    let conf_spec = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 1,
            read: 1,
            write: 0,
        },
        signal: ObservationSignal::unobserved(0x55AA),
        base_cost: 12,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let _ = session
        .step_confined_isolated(&conf_spec, &[], &NullContextProvider, None, 2_000)
        .expect("confined step");
    let conf_zone = session.confined_zone().expect("zone");
    assert_eq!(conf_zone.leaf_count(), 2);
    let conf_leaf0 = conf_zone.leaf_digest_at(0).expect("conf leaf 0").0;

    // Depth 1: scope mask keeps cold blobs but filters scope 99 constraints on expansion.
    assert_eq!(
        session
            .release_confined_memory(99, 100, MemoryReleaseDepth::ScopeMask, None)
            .expect("depth 1"),
        0
    );
    let batch_d1 = session
        .expand_confined_memory_nodes(&[conf_leaf0], &store, &kek, &backend, &backend)
        .expect("expand after depth 1");
    assert_eq!(batch_d1.summary().active_records, 0);
    assert_eq!(batch_d1.summary().filtered_out_count, 32);

    // Depth 2: scrubs RAM buffers, ConfinedSectorTree, and ConfinedFoldLog.
    assert_eq!(
        session
            .release_confined_memory(99, 100, MemoryReleaseDepth::RamScrub, None)
            .expect("depth 2"),
        0
    );
    assert_eq!(session.confined_zone().expect("zone").fold_log_len(), 0);

    // Depth 3: deletes all cold `LMM2` blobs BEFORE RAM scrub.
    let purged = session
        .release_confined_memory(
            99,
            100,
            MemoryReleaseDepth::ColdBlobDeleteAndScrub,
            Some(&store),
        )
        .expect("depth 3");
    assert_eq!(purged, 2);
    assert_eq!(
        session.confined_zone().expect("zone").total_nodes_stored(),
        0
    );

    // Irreversible broadcast lockout permanently closes confined zone while keeping public reads.
    let _ = session.lock_broadcast_irreversible();
    assert!(session.is_broadcast_locked());
    assert!(!session.has_confined_zone());
    assert_eq!(
        session
            .expand_confined_memory_nodes(&[conf_leaf0], &store, &kek, &backend, &backend)
            .unwrap_err(),
        KitError::Memory(MemoryPyramidError::BroadcastLockoutActive)
    );
    assert!(
        session
            .expand_public_memory_for_ir(
                &[leaf156],
                false,
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &backend,
                &backend,
            )
            .is_ok()
    );

    // 6. Paired-world INV-09 0-bit non-interference: 128 public turns alone vs interleaved with
    //    confined memory + confined shadow steps yield bit-identical public digests and IR.
    let store_a = MemoryBlobStore::new();
    let store_b = MemoryBlobStore::new();
    let mut sess_a = ShadowMemorySession::new(
        ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FramePartition,
        )
        .expect("ba"),
        PublicMemoryPyramid::new(PUBLIC_DOMAIN_TAG, 0x11, "MIT", "ni-a", cfg).expect("pa"),
        None,
    );
    let mut sess_b = ShadowMemorySession::new(
        ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FramePartition,
        )
        .expect("bb"),
        PublicMemoryPyramid::new(PUBLIC_DOMAIN_TAG, 0x11, "MIT", "ni-a", cfg).expect("pb"),
        Some(ConfinedMemoryPyramid::new(CONFINED_DOMAIN_TAG, [0x22u8; 32], cfg).expect("cb")),
    );

    for t in 1..=128u64 {
        let p = format!("ni_fact_{t:03}");
        let rec = MemoryRecordInput {
            span_id: t,
            epoch: t,
            scope_key: 0,
            generation: 1,
            kind: MemoryRecordKind::Fact,
            payload: p.as_bytes(),
        };
        let ra = sess_a
            .append_public_memory_record(rec, &store_a, &backend, None)
            .expect("a");
        if t % 8 == 0 {
            let _ = sess_b
                .append_confined_memory_record(
                    MemoryRecordInput {
                        span_id: 900 + t,
                        epoch: 900 + t,
                        scope_key: 5,
                        generation: t,
                        kind: MemoryRecordKind::Fact,
                        payload: b"secret_ni_canary_bytes",
                    },
                    &store_b,
                    &kek,
                    &backend,
                    &backend,
                    &nonces,
                )
                .expect("b conf");
            let _ = sess_b
                .step_confined_isolated(&conf_spec, &[], &NullContextProvider, None, 3_000 + t)
                .expect("b step conf");
        }
        let rb = sess_b
            .append_public_memory_record(rec, &store_b, &backend, None)
            .expect("b");
        assert_eq!(ra, rb);
    }
    assert_eq!(
        sess_a.public_memory().leaf_refs(),
        sess_b.public_memory().leaf_refs()
    );
    assert_eq!(
        sess_a.board().state_snapshot(),
        sess_b.board().state_snapshot()
    );
}
