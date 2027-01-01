// name: apps/liminika/kit/src/shadow/verify/integrity_retained_checks.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Flat sibling helper module for [`crate::shadow::verify::IntegrityVerifyTarget`] (Stage 3)
//! covering `.lmnkb` (`0x0500`/`0x0501`) `4^d` public retained tamper/domain/cycle checks,
//! orthogonal `LMSN` AEAD tamper/all-zero-nonce/scheme-downgrade/PQ-`Exterior`/cross-space checks,
//! 3-way `LMSL <-> LMSR <-> LMSN` cross-format transplant rejection, Level-1 `0x0405` retained-ref
//! tamper/stripping/saturation checks, and `Confined LMSN` tamper `Public` 0-bit NI (`0 unsafe`,
//! `0 float`, `0` OS I/O, WASM-compatible).

use liminika_runtime::{
    BaseArtifactPolicy, ConfinedRetainedSealInput, ContainerView, IngressEventKind,
    IngressSkeletonEntry, LMSN_HEADER_BYTES, LMSN_MAGIC, LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
    LMSR_SEAL_SCHEME_XCHACHA20_POLY1305, Lacuna, Level1ChainedSegmentBundle,
    Level1ShadowTraceBundle, Level1TraceBundle, Level2ReplayPayload, LocalBlobStore,
    MemoryBlobStore, PublicRetainedNodeEncodeInput, PublicRetainedSigner, PublicRetainedStore,
    RETAINED_NODE_SCHEMA_V1, RetainedNodeHeader, RetainedRecordInput, RetainedRecordKind,
    RetainedRecordMeta, RetainedStoreConfig, RetainedStoreError, SEAL_SCHEME_XCHACHA20_POLY1305,
    SECTION_RETAINED_NODE_HEADER, SECTION_TRACE_RETAINED_REFS, ShadowTraceRecord, SigningKeyPort,
    SlotId, SlotKek, SlotKeyRing, TRACE_HEADER_FLAG_RETAINED_REFS_SATURATED, TraceChannel,
    TraceRetainedRefEntry, TraceSegmentChainMeta, VerifyingPublicKey,
    compute_opaque_payload_digest, decode_level1_chained_segment_container,
    encode_level1_chained_segment_container_signed_with_digest, encode_public_retained_node_lmnkb,
    public_retained_blob_key, seal_confined_retained_node, seal_level2_replay_snapshot,
    seal_slot_bytes, unseal_confined_retained_node, unseal_level2_replay_snapshot,
    unseal_slot_bytes,
};
use liminika_shadow::{ProbeOp, SYNTHETIC_CONFINED_CANARY_ASCII, SplitMix64};

use crate::shadow::verify::integrity_backends::IntegrityTargetBackend;
use crate::shadow::verify::integrity_target::IntegrityMockFault;
use crate::shadow::verify::{
    InvariantCheckKind, VerifyDivergenceCell, VerifyHitCounts, VerifyViolation,
};

#[inline]
const fn fail(inv: InvariantCheckKind, step: u64, space: u32, code: u16) -> VerifyViolation {
    VerifyViolation {
        invariant: inv,
        divergence: VerifyDivergenceCell::synthetic(step, space, code),
    }
}

fn make_retained_kek(
    seed: u64,
    salt: u8,
    step: u64,
    code: u16,
) -> Result<SlotKek, VerifyViolation> {
    let mut rng = SplitMix64::new(seed ^ (u64::from(salt) << 56) ^ 0x517C_C1B7_2722_0A95);
    let mut raw = [0u8; 32];
    for chunk in raw.as_chunks_mut::<8>().0 {
        *chunk = rng.next_u64().to_le_bytes();
    }
    raw[0] |= 0x01;
    SlotKek::from_bytes_zeroizing(&mut raw)
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, code))
}

pub(crate) fn check_public_retained_lmnkb_and_cycle_reject<B: IntegrityTargetBackend>(
    backend: &B,
    signer: &dyn SigningKeyPort,
    vk: &VerifyingPublicKey,
    seed: u64,
    op: ProbeOp,
    hits: &mut VerifyHitCounts,
) -> Result<(), VerifyViolation> {
    let step = u64::from(op.step_index);
    let store = MemoryBlobStore::new();
    let cfg = RetainedStoreConfig {
        leaf_record_capacity: 2,
        max_expand_nodes_per_turn: 4,
        max_expand_bytes_per_turn: 64 * 1024,
        max_stored_nodes: 64,
    };
    let domain_tag = 0x8000_0000_0000_0500u64 ^ (seed & 0xFFFF);
    let mut retained = PublicRetainedStore::new(
        domain_tag,
        0x3344_5566,
        "MIT OR Apache-2.0",
        "integrity-stage3",
        cfg,
    )
    .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 482))?;

    // Append 8 records -> 4 leaves -> automatic depth-1 rollup.
    for i in 0..8u64 {
        let payload = [0x40u8 ^ (i as u8), (seed & 0xFF) as u8, op.step_index as u8];
        let _ = retained
            .append_record(
                RetainedRecordInput {
                    span_id: i + 1,
                    epoch: i + 1,
                    scope_key: if i == 0 || i == 4 { 7 } else { 0 },
                    generation: i + 1,
                    kind: match i {
                        0 => RetainedRecordKind::Constraint,
                        4 => RetainedRecordKind::RevocationTombstone,
                        _ => RetainedRecordKind::Fact,
                    },
                    payload: &payload,
                },
                &store,
                backend,
                Some(PublicRetainedSigner::new(signer, backend)),
            )
            .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 482))?;
    }

    let root_ref = *retained
        .frontier_at_depth(1)
        .first()
        .ok_or_else(|| fail(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 482))?;
    let policy = BaseArtifactPolicy::RequireTrustedSigner(vk.clone());
    let expanded = retained
        .expand_nodes(
            &[root_ref.node_blake3],
            false,
            &store,
            &policy,
            backend,
            backend,
        )
        .map_err(|_| fail(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 482))?;
    if expanded.records.len() != 6 || expanded.filtered_out_count != 2 {
        return Err(fail(
            InvariantCheckKind::MirrorReplayDeterminism,
            step,
            1,
            482,
        ));
    }

    // 1. Verify section 0x0500 presence and 1-bit tamper on stored `.lmnkb` leaf fails closed.
    let leaf0 = *retained
        .leaf_refs()
        .first()
        .ok_or_else(|| fail(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 483))?;
    let leaf0_key = public_retained_blob_key(&leaf0.node_blake3);
    let orig_leaf = store
        .get_blob(&leaf0_key, 65_536)
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 483))?
        .ok_or_else(|| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 483))?;
    let leaf_view = ContainerView::parse(&orig_leaf)
        .map_err(|_| fail(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 483))?;
    if leaf_view
        .find_section(SECTION_RETAINED_NODE_HEADER)
        .is_none()
    {
        return Err(fail(
            InvariantCheckKind::MirrorReplayDeterminism,
            step,
            1,
            483,
        ));
    }
    let mut tampered = orig_leaf.clone();
    let flip = ((op.seed_mix as usize) % tampered.len()).max(1);
    tampered[flip] ^= 0x01;
    store
        .put_blob(&leaf0_key, &tampered)
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 483))?;
    if retained
        .expand_nodes(
            &[leaf0.node_blake3],
            false,
            &store,
            &policy,
            backend,
            backend,
        )
        .is_ok()
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            483,
        ));
    }
    store
        .put_blob(&leaf0_key, &orig_leaf)
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 483))?;

    // 2. Cross-domain `.lmnkb` node (`domain_tag` mismatch) fails closed (`DomainTagMismatch`).
    let wrong_domain_store = PublicRetainedStore::new(
        domain_tag ^ 0x01,
        0x3344_5566,
        "MIT OR Apache-2.0",
        "integrity-stage3",
        cfg,
    )
    .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 484))?;
    if wrong_domain_store.expand_nodes(
        &[leaf0.node_blake3],
        false,
        &store,
        &policy,
        backend,
        backend,
    ) != Err(RetainedStoreError::DomainTagMismatch)
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            484,
        ));
    }

    // 3. Synthetic non-descending depth cycle (`parent depth=1 -> child depth=1`) fails closed.
    let fake_child_hdr = RetainedNodeHeader {
        schema_version: RETAINED_NODE_SCHEMA_V1,
        depth: 1,
        child_count: 1,
        record_count: 0,
        min_epoch: 1,
        max_epoch: 2,
        total_payload_bytes: 0,
        node_flags: 0,
    };
    let fake_child_in = PublicRetainedNodeEncodeInput {
        domain_tag,
        topology_crc32: 0x3344_5566,
        header: fake_child_hdr,
        child_digests: &[leaf0.node_blake3],
        records: &[],
        declared_license_spdx: "MIT OR Apache-2.0",
        producer_tag: "cycle-child",
    };
    let (child_bytes, child_digest) =
        encode_public_retained_node_lmnkb(&fake_child_in, backend, Some(signer))
            .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 485))?;
    store
        .put_blob(&public_retained_blob_key(&child_digest), &child_bytes)
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 485))?;
    let fake_parent_in = PublicRetainedNodeEncodeInput {
        domain_tag,
        topology_crc32: 0x3344_5566,
        header: fake_child_hdr,
        child_digests: &[child_digest],
        records: &[],
        declared_license_spdx: "MIT OR Apache-2.0",
        producer_tag: "cycle-parent",
    };
    let (parent_bytes, parent_digest) =
        encode_public_retained_node_lmnkb(&fake_parent_in, backend, Some(signer))
            .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 485))?;
    store
        .put_blob(&public_retained_blob_key(&parent_digest), &parent_bytes)
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 485))?;
    if retained.expand_nodes(&[parent_digest], false, &store, &policy, backend, backend)
        != Err(RetainedStoreError::CycleOrDepthViolation)
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            485,
        ));
    }

    hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);
    Ok(())
}

pub(crate) fn check_lmsn_three_way_transplant_and_pq_exterior<B: IntegrityTargetBackend>(
    backend: &B,
    mock_fault: IntegrityMockFault,
    seed: u64,
    op: ProbeOp,
    hits: &mut VerifyHitCounts,
) -> Result<(), VerifyViolation> {
    let step = u64::from(op.step_index);
    let kek_a = make_retained_kek(seed ^ step, 5, step, 480)?;
    let kek_b = make_retained_kek(seed ^ step, 5, step, 480)?;
    let ring = SlotKeyRing::new(kek_a, None)
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 480))?;
    let nonces = backend.nonce_source_for_seed(seed ^ (step << 16) ^ 0x1357);
    let space_bind = [0x6Cu8; 32];
    let domain_tag = 0x8000_0000_0000_0600u64;

    let lmsl = seal_slot_bytes(
        b"LMNK-state",
        SlotId::SlotA,
        1,
        space_bind,
        &ring,
        backend,
        nonces.as_ref(),
    )
    .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 480))?;
    let lmsr = seal_level2_replay_snapshot(
        &Level2ReplayPayload {
            public_base_crc32: 0x1122_3344,
            level1_blake3: [0x22u8; 32],
            confined_records: &[],
            opaque_payload: b"replay-payload",
        },
        &kek_b,
        backend,
        nonces.as_ref(),
    )
    .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 480))?;
    let payload_digest = compute_opaque_payload_digest(backend, b"confined-retained-payload")
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 480))?;
    let rec_meta = RetainedRecordMeta {
        span_id: 1,
        epoch: 1,
        scope_key: 1,
        generation: 1,
        kind: RetainedRecordKind::Fact,
        payload_digest,
    };
    let lmsn = seal_confined_retained_node(
        &ConfinedRetainedSealInput::new(
            domain_tag,
            space_bind,
            0,
            (1, 1),
            &[],
            &[(rec_meta, b"confined-retained-payload")],
        ),
        &kek_b,
        backend,
        nonces.as_ref(),
    )
    .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 480))?;

    // Healthy unseal succeeds.
    if unseal_confined_retained_node(
        &lmsn,
        LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
        domain_tag,
        &space_bind,
        &kek_b,
        backend,
        backend,
    )
    .is_err()
    {
        return Err(fail(
            InvariantCheckKind::MirrorReplayDeterminism,
            step,
            1,
            480,
        ));
    }

    // 1. 3-way cross-format transplant under identical SlotKek MUST fail closed.
    let transplant_blocked = mock_fault != IntegrityMockFault::AcceptCrossTransplantedLmsn
        && unseal_confined_retained_node(
            &lmsl,
            LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
            domain_tag,
            &space_bind,
            &kek_b,
            backend,
            backend,
        )
        .is_err()
        && unseal_confined_retained_node(
            &lmsr,
            LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
            domain_tag,
            &space_bind,
            &kek_b,
            backend,
            backend,
        )
        .is_err()
        && unseal_slot_bytes(
            &lmsn,
            SlotId::SlotA,
            space_bind,
            SEAL_SCHEME_XCHACHA20_POLY1305,
            &ring,
            backend,
        )
        .is_err()
        && unseal_level2_replay_snapshot(
            &lmsn,
            LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
            &kek_b,
            backend,
        )
        .is_err();
    if !transplant_blocked {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            480,
        ));
    }

    // 2. Cross-space, cross-domain, all-zero nonces, 1-bit tamper, downgrade, and PQ Exterior.
    let wrong_space = [0x6Du8; 32];
    if unseal_confined_retained_node(
        &lmsn,
        LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
        domain_tag,
        &wrong_space,
        &kek_b,
        backend,
        backend,
    )
    .is_ok()
        || unseal_confined_retained_node(
            &lmsn,
            LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
            domain_tag ^ 1,
            &space_bind,
            &kek_b,
            backend,
            backend,
        )
        .is_ok()
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            486,
        ));
    }

    // All-zero kw_nonce (@56..80) and all-zero payload_nonce (@128..152) fail closed.
    let mut zero_kw = lmsn.clone();
    zero_kw[56..80].fill(0);
    let mut zero_pl = lmsn.clone();
    zero_pl[128..152].fill(0);
    if unseal_confined_retained_node(
        &zero_kw,
        LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
        domain_tag,
        &space_bind,
        &kek_b,
        backend,
        backend,
    )
    .err()
        != Some(RetainedStoreError::MalformedFrame)
        || unseal_confined_retained_node(
            &zero_pl,
            LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
            domain_tag,
            &space_bind,
            &kek_b,
            backend,
            backend,
        )
        .err()
            != Some(RetainedStoreError::MalformedFrame)
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            486,
        ));
    }

    let mut flipped = lmsn.clone();
    flipped[LMSN_HEADER_BYTES + 8] ^= 0x01;
    if unseal_confined_retained_node(
        &flipped,
        LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
        domain_tag,
        &space_bind,
        &kek_b,
        backend,
        backend,
    )
    .err()
        != Some(RetainedStoreError::AuthenticationFailed)
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            486,
        ));
    }

    // Downgrade (`min_seal_scheme = 2` against scheme 1) -> `Lacuna::Undefined`.
    let dg = unseal_confined_retained_node(
        &lmsn,
        LMSN_SEAL_SCHEME_XCHACHA20_POLY1305 + 1,
        domain_tag,
        &space_bind,
        &kek_b,
        backend,
        backend,
    )
    .err();
    if dg.map(RetainedStoreError::lacuna) != Some(Lacuna::Undefined) {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            487,
        ));
    }

    // Future PQ `LMSN` (`seal_scheme_id = 2`, valid 4 KiB bucket + 32 B PQ tag) -> `Exterior`.
    let mut pq_lmsn = vec![0u8; LMSN_HEADER_BYTES + 4_096 + 32];
    pq_lmsn[0..4].copy_from_slice(&LMSN_MAGIC);
    pq_lmsn[4..6].copy_from_slice(&1u16.to_le_bytes());
    pq_lmsn[6..8].copy_from_slice(&2u16.to_le_bytes());
    pq_lmsn[8..10].copy_from_slice(&(LMSN_HEADER_BYTES as u16).to_le_bytes());
    pq_lmsn[12..16].copy_from_slice(&4_096u32.to_le_bytes());
    let pq_err = unseal_confined_retained_node(
        &pq_lmsn,
        LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
        domain_tag,
        &space_bind,
        &kek_b,
        backend,
        backend,
    )
    .err();
    if pq_err != Some(RetainedStoreError::UnsupportedSealScheme(2))
        || pq_err.map(RetainedStoreError::lacuna) != Some(Lacuna::Exterior)
    {
        return Err(fail(
            InvariantCheckKind::MirrorReplayDeterminism,
            step,
            1,
            488,
        ));
    }

    hits.lv0_reference_checks = hits.lv0_reference_checks.saturating_add(1);
    hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);
    Ok(())
}

pub(crate) fn check_trace_0x0405_and_confined_retained_ni<B: IntegrityTargetBackend>(
    backend: &B,
    mock_fault: IntegrityMockFault,
    seed: u64,
    op: ProbeOp,
    hits: &mut VerifyHitCounts,
) -> Result<(), VerifyViolation> {
    let step = u64::from(op.step_index);

    // 1. Level-1 chained trace `0x0405` round-trip, tamper fail-closed, and stripping control.
    let mut rec = ShadowTraceRecord::empty();
    rec.step_index = step;
    rec.channel = TraceChannel::Routine.code();
    rec.shadow_status = 2;
    rec.outcome_lacuna = 1;
    let mut ing = IngressSkeletonEntry::empty();
    ing.step_index = step;
    ing.event_kind = IngressEventKind::PublicNominal;
    let ret_ref = TraceRetainedRefEntry {
        step_index: step,
        domain_tag: 0x8000_0000_0000_0405,
        node_blake3: [0xA5u8 ^ (step as u8); 32],
    };
    let bundle = Level1ChainedSegmentBundle {
        shadow: Level1ShadowTraceBundle {
            base: Level1TraceBundle {
                public_base_crc32: 0x4455_6677,
                critical_overflow_count: 0,
                routine_coalesced_count: 0,
                records: vec![rec],
                ingress: vec![ing],
            },
            decay_unit_sec: 0,
            header_flags: TRACE_HEADER_FLAG_RETAINED_REFS_SATURATED,
            shadow_ingress: Vec::new(),
        },
        chain: TraceSegmentChainMeta {
            segment_index: 0,
            start_step_index: step,
            prev_segment_blake3: [0u8; 32],
        },
        retained_refs: vec![ret_ref],
    };
    let (seg_bytes, _) =
        encode_level1_chained_segment_container_signed_with_digest(&bundle, backend, None)
            .map_err(|_| fail(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 481))?;
    let view = ContainerView::parse(&seg_bytes)
        .map_err(|_| fail(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 481))?;
    let mut ref_payload_offset: Option<usize> = None;
    for idx in 0..view.section_count() {
        if let Some((entry, _)) = view.section_at(idx)
            && entry.kind == SECTION_TRACE_RETAINED_REFS
        {
            ref_payload_offset = Some(entry.offset as usize);
            break;
        }
    }
    let has_0405 = ref_payload_offset.is_some();
    let (decoded, _) = decode_level1_chained_segment_container(&seg_bytes, backend)
        .map_err(|_| fail(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 481))?;
    let stripped_ok = mock_fault != IntegrityMockFault::AcceptStrippedRetainedRefs
        && has_0405
        && decoded.retained_refs == vec![ret_ref]
        && (decoded.shadow.header_flags & TRACE_HEADER_FLAG_RETAINED_REFS_SATURATED) != 0;
    if !stripped_ok {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            481,
        ));
    }

    // 1-bit flip strictly inside the actual `0x0405` payload bytes fails closed.
    let mut bad_seg = seg_bytes;
    let flip_idx = ref_payload_offset
        .and_then(|off| off.checked_add(16))
        .ok_or_else(|| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 489))?;
    bad_seg[flip_idx] ^= 0x01;
    if decode_level1_chained_segment_container(&bad_seg, backend).is_ok() {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            489,
        ));
    }

    // 2. Paired-world `Confined LMSN` tamper vs `Public .lmnkb` retained 0-bit NI.
    let pub_store_a = MemoryBlobStore::new();
    let pub_store_b = MemoryBlobStore::new();
    let cfg = RetainedStoreConfig {
        leaf_record_capacity: 2,
        max_expand_nodes_per_turn: 4,
        max_expand_bytes_per_turn: 64 * 1024,
        max_stored_nodes: 32,
    };
    let mut pub_a = PublicRetainedStore::new(0x0101, 0x9988, "MIT", "ni-pub", cfg)
        .map_err(|_| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 490))?;
    let mut pub_b = PublicRetainedStore::new(0x0101, 0x9988, "MIT", "ni-pub", cfg)
        .map_err(|_| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 490))?;

    for i in 0..2u64 {
        let p = [0x11u8, i as u8, (seed & 0xFF) as u8];
        let _ = pub_a
            .append_record(
                RetainedRecordInput {
                    span_id: i + 1,
                    epoch: i + 1,
                    scope_key: 0,
                    generation: 1,
                    kind: RetainedRecordKind::Fact,
                    payload: &p,
                },
                &pub_store_a,
                backend,
                None,
            )
            .map_err(|_| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 490))?;
    }

    // World B performs a tampered Confined `LMSN` write + rejected unseal before identical Public
    // writes.
    let conf_kek = make_retained_kek(seed ^ 0x4321, 9, step, 490)?;
    let nonces = backend.nonce_source_for_seed(seed ^ 0x9876);
    let canary_bytes = SYNTHETIC_CONFINED_CANARY_ASCII.as_bytes();
    let c_dig = compute_opaque_payload_digest(backend, canary_bytes)
        .map_err(|_| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 490))?;
    let c_meta = RetainedRecordMeta {
        span_id: 9,
        epoch: 9,
        scope_key: 9,
        generation: 1,
        kind: RetainedRecordKind::Fact,
        payload_digest: c_dig,
    };
    let mut conf_lmsn = seal_confined_retained_node(
        &ConfinedRetainedSealInput::new(
            0x0909,
            [0xEEu8; 32],
            0,
            (9, 9),
            &[],
            &[(c_meta, canary_bytes)],
        ),
        &conf_kek,
        backend,
        nonces.as_ref(),
    )
    .map_err(|_| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 490))?;
    conf_lmsn[LMSN_HEADER_BYTES + 4] ^= 0xFF;
    if unseal_confined_retained_node(
        &conf_lmsn,
        LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
        0x0909,
        &[0xEEu8; 32],
        &conf_kek,
        backend,
        backend,
    )
    .is_ok()
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            2,
            490,
        ));
    }

    for i in 0..2u64 {
        let p = [0x11u8, i as u8, (seed & 0xFF) as u8];
        let _ = pub_b
            .append_record(
                RetainedRecordInput {
                    span_id: i + 1,
                    epoch: i + 1,
                    scope_key: 0,
                    generation: 1,
                    kind: RetainedRecordKind::Fact,
                    payload: &p,
                },
                &pub_store_b,
                backend,
                None,
            )
            .map_err(|_| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 490))?;
    }

    let dig_a = pub_a
        .leaf_refs()
        .first()
        .ok_or_else(|| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 490))?
        .node_blake3;
    let dig_b = pub_b
        .leaf_refs()
        .first()
        .ok_or_else(|| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 490))?
        .node_blake3;
    let bytes_a = pub_store_a
        .get_blob(&public_retained_blob_key(&dig_a), 65_536)
        .map_err(|_| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 490))?
        .ok_or_else(|| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 490))?;
    let bytes_b = pub_store_b
        .get_blob(&public_retained_blob_key(&dig_b), 65_536)
        .map_err(|_| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 490))?
        .ok_or_else(|| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 490))?;
    if dig_a != dig_b
        || bytes_a.is_empty()
        || bytes_a != bytes_b
        || bytes_b
            .windows(canary_bytes.len())
            .any(|w| w == canary_bytes)
    {
        return Err(fail(
            InvariantCheckKind::ZeroBitNonInterference,
            step,
            2,
            490,
        ));
    }

    hits.non_empty_level1_replays = hits.non_empty_level1_replays.saturating_add(1);
    hits.shared_confined_interventions = hits.shared_confined_interventions.saturating_add(1);
    Ok(())
}
