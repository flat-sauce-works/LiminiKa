// name: substrate/interpretation/codec/tests/dek_wrap_port_contract.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Polymorphic `VA-1..VA-5` port-contract verification suite for [`DekWrapPort`] and
//! variable-length scheme-`2` (`LMSL` / `LMSR` / `LMSN`) self-framed envelope encryption.

mod crypto_common;
mod slot_common;
mod wrap_common;

use crypto_common::TestAuthCrypto;
use liminika_codec::{
    ConfinedRetainedSealInput, ConfinedRetainedStore, CounterNonceSource, DekWrapPort,
    HumanExportWitness, LMSL_HEADER_BYTES, LMSL_MAGIC, LMSN_HEADER_BYTES, LMSN_MAGIC,
    LMSR_HEADER_BYTES, LMSR_MAGIC, Level2ReplayPayload, LmslHeader, LmsnHeader, LmsrHeader,
    MAX_WRAPPED_DEK_BYTES, MemoryBlobStore, MemorySlotStore, RawSlotStore, RetainedRecordInput,
    RetainedRecordKind, RetainedRecordMeta, RetainedStoreConfig, RetainedStoreError, RootDomain,
    SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305, SEAL_SCHEME_XCHACHA20_POLY1305, ShadowTraceRecord,
    SlotHealth, SlotId, SlotQuarantineEligibility, SlotRecoveryAction, SlotSealError,
    TraceCodecError, ValidatedRelKey, compute_opaque_payload_digest, compute_space_binding_blake3,
    derive_physical_slot_paths, load_level2_replay_blob, seal_confined_retained_node,
    seal_level2_replay_snapshot, seal_slot_bytes, store_level2_replay_blob,
    unseal_confined_retained_node, unseal_level2_replay_snapshot, unseal_slot_bytes,
};
use liminika_liminal::Lacuna;
use slot_common::{make_state, mk_exp, mk_pipe, mk_ring};
use wrap_common::OpaqueEnvelopeWrapPort;

/// Reusable thin port-contract verifier (`VA-1`..`VA-5`) applicable to any [`DekWrapPort`]
/// realization (local scheme `1` or external non-exposed variable-length scheme `2`).
fn verify_dek_wrap_port_contract<F1, F2, K1, K2>(
    make_initial: F1,
    make_rotated: F2,
    expected_initial_scheme: u16,
    expected_rotated_scheme: u16,
) where
    F1: Fn() -> K1,
    F2: Fn() -> K2,
    K1: DekWrapPort + 'static,
    K2: DekWrapPort + 'static,
{
    let crypto = TestAuthCrypto;
    let nonces = CounterNonceSource::new(0x55AA_1000);
    let bind = compute_space_binding_blake3(&crypto, "contract_bp", "s0", RootDomain::State, true);
    let expect = mk_exp(0xC0DE_1234, bind);
    let rel = "spaces/contract.lmnkl";
    let (path_a, path_b) = derive_physical_slot_paths(rel).expect("slot paths");
    let key_a = ValidatedRelKey::parse(&path_a).expect("key a");
    let key_b = ValidatedRelKey::parse(&path_b).expect("key b");

    // 1. LMSL full lifecycle: save, load, heal, rotate, replace_keys, export/import, release.
    let pipe = mk_pipe(
        MemorySlotStore::new(),
        0x55AA_2000,
        Box::new(make_initial()),
    );
    let st1 = make_state(expect.topology_crc32, 1);
    let st2 = make_state(expect.topology_crc32, 2);
    let r1 = pipe.save(rel, bind, &st1).expect("save 1");
    assert_eq!((r1.slot, r1.save_seq), (SlotId::SlotA, 1));
    let raw_a = pipe
        .raw_store()
        .read_confined_slot(&key_a, u64::MAX)
        .expect("read a")
        .expect("present a");
    let hdr_a = LmslHeader::decode(&raw_a).expect("decode lmsl hdr");
    assert_eq!(hdr_a.seal_scheme_id, expected_initial_scheme);
    assert_eq!(usize::from(hdr_a.header_bytes) % 8, 0);

    let r2 = pipe.save(rel, bind, &st2).expect("save 2");
    assert_eq!((r2.slot, r2.save_seq), (SlotId::SlotB, 2));
    let (loaded, health) = pipe
        .load_with_health(rel, expect)
        .expect("load")
        .expect("some");
    assert_eq!(loaded, st2);
    assert!(matches!(
        health,
        SlotHealth::Healthy {
            active_slot: SlotId::SlotB,
            save_seq: 2,
            used_recovery_only: false,
        }
    ));

    // Corrupt peer SlotA -> DegradedCorruptPeer -> explicit N+1 heal.
    pipe.raw_store()
        .write_confined_slot_atomic(&key_a, b"corrupt-peer")
        .expect("corrupt a");
    let (_, deg_h) = pipe
        .load_with_health(rel, expect)
        .expect("degraded")
        .expect("some");
    assert!(matches!(
        deg_h,
        SlotHealth::DegradedCorruptPeer {
            active_slot: SlotId::SlotB,
            corrupt_slot: SlotId::SlotA,
            save_seq: 2,
            used_recovery_only: false,
        }
    ));
    let heal_r = pipe.heal_degraded_slot(rel, expect).expect("heal");
    assert_eq!((heal_r.slot, heal_r.save_seq), (SlotId::SlotA, 3));

    // 2-phase key rotation (including cross-scheme 1 <-> 2!) + replace_keys.
    let old_k = make_initial();
    let new_k = make_rotated();
    let rot_r = pipe
        .rotate_kek(rel, expect, &old_k, &new_k)
        .expect("rotate_kek");
    assert_eq!(rot_r.save_seq, 5);
    pipe.replace_keys(make_rotated()).expect("replace_keys");
    let (post_rot, _) = pipe
        .load_with_health(rel, expect)
        .expect("post rot load")
        .expect("some");
    assert_eq!(post_rot, st2);
    let raw_b_rot = pipe
        .raw_store()
        .read_confined_slot(&key_b, u64::MAX)
        .expect("read b")
        .expect("present b");
    assert_eq!(
        LmslHeader::decode(&raw_b_rot)
            .expect("hdr b")
            .seal_scheme_id,
        expected_rotated_scheme
    );

    // Export -> SealedExportLease -> Import into fresh logical space -> Persistent Release.
    let witness = HumanExportWitness::for_human_export(bind).expect("witness");
    assert_eq!(format!("{witness:?}"), "HumanExportWitness([REDACTED])");
    let lease = pipe
        .export_sealed_capsule(witness, rel, expect)
        .expect("export");
    assert_eq!(lease.save_seq(), 5);
    let imp_rel = "spaces/contract_imp.lmnkl";
    let imp_r = pipe
        .import_sealed_export(imp_rel, lease.as_bytes(), expect)
        .expect("import");
    assert_eq!((imp_r.slot, imp_r.save_seq), (SlotId::SlotA, 5));
    let (imp_loaded, _) = pipe
        .load_with_health(imp_rel, expect)
        .expect("load imp")
        .expect("some");
    assert_eq!(imp_loaded, st2);
    pipe.persistent_release_space(rel).expect("release rel");
    pipe.persistent_release_space(imp_rel).expect("release imp");
    assert!(pipe.load_with_health(rel, expect).expect("gone").is_none());

    // 2. LMSR Level-2 replay blob round-trip + binding check.
    let blob_store = MemoryBlobStore::new();
    let port_rot = make_rotated();
    let l1_digest = [0x42u8; 32];
    let rec = ShadowTraceRecord::empty();
    let l2_payload = Level2ReplayPayload {
        public_base_crc32: 0x1234_5678,
        level1_blake3: l1_digest,
        confined_records: &[rec],
        opaque_payload: b"confined-replay-opaque",
    };
    let l2_len = store_level2_replay_blob(
        &blob_store,
        "replay/contract.lmsr",
        &l2_payload,
        &port_rot,
        &crypto,
        &nonces,
    )
    .expect("store l2");
    assert!(l2_len >= 4096);
    let l2_snap = load_level2_replay_blob(
        &blob_store,
        "replay/contract.lmsr",
        0x1234_5678,
        l1_digest,
        &port_rot,
        &crypto,
    )
    .expect("load l2");
    assert_eq!(l2_snap.confined_record_count(), 1);
    assert!(l2_snap.verify_level1_blake3(&l1_digest));

    // 3. LMSN ConfinedRetainedStore 4-way rollup + watermark checkpoint + Depth-3 purge.
    let cfg = RetainedStoreConfig {
        leaf_record_capacity: 1,
        max_expand_nodes_per_turn: 4,
        max_expand_bytes_per_turn: 16_384,
        max_stored_nodes: 64,
    };
    let mut conf = ConfinedRetainedStore::new(0x0500, bind, cfg).expect("conf store");
    for i in 0u64..4 {
        let payload = format!("secret-record-{i}");
        let created = conf
            .append_record(
                RetainedRecordInput {
                    span_id: i + 1,
                    epoch: i + 1,
                    scope_key: 7,
                    generation: i + 1,
                    kind: RetainedRecordKind::Constraint,
                    payload: payload.as_bytes(),
                },
                &blob_store,
                &port_rot,
                &crypto,
                &crypto,
                &nonces,
            )
            .expect("append");
        if i == 3 {
            assert_eq!(created, 2); // 4th leaf + depth-1 rollup
        }
    }
    conf.release_depth1_mask_scope(7, 2).expect("mask scope");
    conf.persist_watermarks_checkpoint(&blob_store, &port_rot, &crypto, &nonces)
        .expect("persist wm");
    let root = conf.frontier_digest_at(1, 0).expect("depth 1 root");
    let batch = conf
        .expand_nodes(&[root.0], &blob_store, &port_rot, &crypto, &crypto)
        .expect("expand");
    assert_eq!(batch.len(), 4);
    // Generations 1..=3 are structurally superseded by generation 4 on scope_key 7.
    assert_eq!(batch.summary().active_records, 1);
    assert_eq!(batch.summary().filtered_out_count, 3);
    // Revoking generation 4 masks the remaining active constraint.
    conf.release_depth1_mask_scope(7, 4)
        .expect("mask latest gen");
    conf.persist_watermarks_checkpoint(&blob_store, &port_rot, &crypto, &nonces)
        .expect("persist wm 2");
    let batch_revoked = conf
        .expand_nodes(&[root.0], &blob_store, &port_rot, &crypto, &crypto)
        .expect("expand revoked");
    assert_eq!(batch_revoked.summary().active_records, 0);
    assert_eq!(batch_revoked.summary().filtered_out_count, 4);
    let purged = conf
        .release_depth3_purge_persistent(&blob_store)
        .expect("depth 3 purge");
    assert_eq!(purged, 6); // 4 leaves + 1 rollup + 1 watermark checkpoint
}

#[test]
fn va1_polymorphic_port_equivalence_across_local_and_varied_opaque_sizes_and_cross_scheme_rotation()
{
    // Local scheme 1 <-> scheme 1.
    verify_dek_wrap_port_contract(
        || mk_ring(0x11, Some(0x12)),
        || mk_ring(0x21, Some(0x22)),
        SEAL_SCHEME_XCHACHA20_POLY1305,
        SEAL_SCHEME_XCHACHA20_POLY1305,
    );

    // Non-exposed opaque scheme 2 across unaligned (65 B), aligned (128 B), large (512 B), and
    // maximum-ceiling (4,048 B -> dual LMSL 8,184 B <= 8,192 B) wrapped DEKs.
    for wrapped_len in [65usize, 128, 512, MAX_WRAPPED_DEK_BYTES] {
        verify_dek_wrap_port_contract(
            || OpaqueEnvelopeWrapPort::new(Some(0x31), Some(0x32), wrapped_len),
            || OpaqueEnvelopeWrapPort::new(Some(0x41), Some(0x42), wrapped_len),
            SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305,
            SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305,
        );
    }

    // Cross-scheme rotation: local scheme 1 -> opaque scheme 2, and opaque scheme 2 -> scheme 1.
    verify_dek_wrap_port_contract(
        || mk_ring(0x51, Some(0x52)),
        || OpaqueEnvelopeWrapPort::new(Some(0x61), Some(0x62), 65),
        SEAL_SCHEME_XCHACHA20_POLY1305,
        SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305,
    );
    verify_dek_wrap_port_contract(
        || OpaqueEnvelopeWrapPort::new(Some(0x71), Some(0x72), 97),
        || mk_ring(0x81, Some(0x82)),
        SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305,
        SEAL_SCHEME_XCHACHA20_POLY1305,
    );
}

#[test]
fn va2_provider_outage_non_quarantine_future_pq_non_rollback_and_recovery_save_guard() {
    let crypto = TestAuthCrypto;
    let nonces = CounterNonceSource::new(0x7700);
    let bind = compute_space_binding_blake3(&crypto, "bp_outage", "s0", RootDomain::State, true);
    let expect = mk_exp(0x0000_7711, bind);
    let rel = "spaces/outage.lmnkl";
    let (path_a, path_b) = derive_physical_slot_paths(rel).expect("paths");
    let key_b = ValidatedRelKey::parse(&path_b).expect("key b");

    let provider = std::sync::Arc::new(OpaqueEnvelopeWrapPort::new(Some(0xA1), Some(0xA2), 65));
    let pipe = mk_pipe(
        MemorySlotStore::new(),
        0x7710,
        Box::new(std::sync::Arc::clone(&provider)),
    );
    let st1 = make_state(expect.topology_crc32, 1);
    let st2 = make_state(expect.topology_crc32, 2);
    pipe.save(rel, bind, &st1).expect("save 1");
    pipe.save(rel, bind, &st2).expect("save 2");

    // 1. Temporary provider outage (Lacuna::Unobserved) fails closed with KeyProviderUnavailable,
    //    NEVER quarantines healthy slots, and recovers cleanly once provider returns.
    provider.set_unavailable(true);
    let outage_err = pipe.load_with_health(rel, expect).unwrap_err();
    assert_eq!(outage_err, SlotSealError::KeyProviderUnavailable);
    assert_eq!(
        outage_err.recovery_action(),
        SlotRecoveryAction::RetryTransientIo
    );
    assert_eq!(
        outage_err.quarantine_eligibility(),
        SlotQuarantineEligibility::DoNotQuarantine
    );
    assert_eq!(pipe.raw_store().quarantined_count(), 0);
    // Also exercise TraceCodecError::KeyProviderUnavailable and
    // RetainedStoreError::KeyProviderUnavailable through real production calls.
    let l2_payload = Level2ReplayPayload {
        public_base_crc32: 0x11,
        level1_blake3: [0x22; 32],
        confined_records: &[],
        opaque_payload: b"abc",
    };
    assert_eq!(
        seal_level2_replay_snapshot(&l2_payload, &*provider, &crypto, &nonces).unwrap_err(),
        TraceCodecError::KeyProviderUnavailable
    );
    let rec_dig = compute_opaque_payload_digest(&crypto, b"xyz").expect("dig");
    let rec_meta = RetainedRecordMeta {
        span_id: 1,
        epoch: 1,
        scope_key: 0,
        generation: 1,
        kind: RetainedRecordKind::Fact,
        payload_digest: rec_dig,
    };
    let lmsn_err = seal_confined_retained_node(
        &ConfinedRetainedSealInput::new(0x0500, bind, 0, (1, 1), &[], &[(rec_meta, b"xyz")]),
        &*provider,
        &crypto,
        &nonces,
    )
    .unwrap_err();
    assert_eq!(lmsn_err, RetainedStoreError::KeyProviderUnavailable);
    assert_eq!(lmsn_err.lacuna(), Lacuna::Unobserved);

    provider.set_unavailable(false);
    let (recovered, health) = pipe
        .load_with_health(rel, expect)
        .expect("recovered")
        .expect("some");
    assert_eq!(recovered, st2);
    assert!(matches!(
        health,
        SlotHealth::Healthy {
            active_slot: SlotId::SlotB,
            save_seq: 2,
            ..
        }
    ));

    // 2. Regression: future PQ scheme 3 on SlotB alongside valid SlotA MUST fail closed with
    //    UnsupportedSealScheme(3) (DoNotQuarantine) rather than silently rolling back to SlotA.
    let mut future_pq = vec![0u8; 256 + 4096 + 32];
    future_pq[0..4].copy_from_slice(&LMSL_MAGIC);
    future_pq[4..6].copy_from_slice(&1u16.to_le_bytes());
    future_pq[6..8].copy_from_slice(&3u16.to_le_bytes());
    future_pq[8..10].copy_from_slice(&256u16.to_le_bytes());
    future_pq[10] = SlotId::SlotB.code();
    future_pq[11] = 0b01;
    future_pq[12..16].copy_from_slice(&4096u32.to_le_bytes());
    future_pq[16..24].copy_from_slice(&99u64.to_le_bytes());
    pipe.raw_store()
        .write_confined_slot_atomic(&key_b, &future_pq)
        .expect("write future pq");
    let pq_err = pipe.load_with_health(rel, expect).unwrap_err();
    assert_eq!(pq_err, SlotSealError::UnsupportedSealScheme(3));
    assert_eq!(
        pq_err.quarantine_eligibility(),
        SlotQuarantineEligibility::DoNotQuarantine
    );
    assert_eq!(
        pq_err.recovery_action(),
        SlotRecoveryAction::UnsupportedFutureScheme
    );

    // 3. Regression: save() with mismatched primary + valid recovery (`used_recovery_only == true`)
    //    must fail closed with PrimaryKekRequired on both cold and post-load paths.
    let _ = path_a;
    pipe.persistent_release_space(rel).expect("release");
    let orig = mk_ring(0xB1, Some(0xB2));
    pipe.replace_keys(orig).expect("install orig");
    pipe.save(rel, bind, &st1).expect("save orig");
    let mismatched_primary = mk_ring(0xB9, Some(0xB2));
    pipe.replace_keys(mismatched_primary)
        .expect("install mismatched");
    let (_, rec_health) = pipe
        .load_with_health(rel, expect)
        .expect("load via recovery")
        .expect("some");
    assert!(matches!(
        rec_health,
        SlotHealth::Healthy {
            used_recovery_only: true,
            ..
        }
    ));
    assert_eq!(
        pipe.save(rel, bind, &st2).unwrap_err(),
        SlotSealError::PrimaryKekRequired
    );
}

#[test]
fn va3_negative_space_padding_tamper_cross_format_and_cross_scheme_transplants() {
    let crypto = TestAuthCrypto;
    let nonces = CounterNonceSource::new(0x9900);
    let bind = [0x6Bu8; 32];
    // 65 B opaque wrapped DEK -> non-zero padding bytes exist in header tail (7 B on single wrap,
    // 6 B on dual wrap).
    let port_s2 = OpaqueEnvelopeWrapPort::new(Some(0xC1), Some(0xC2), 65);
    let ring_s1 = mk_ring(0xC1, Some(0xC2));

    let lmsl_s2 = seal_slot_bytes(
        b"LMNK-SLOT",
        SlotId::SlotA,
        1,
        bind,
        &port_s2,
        &crypto,
        &nonces,
    )
    .expect("lmsl s2");
    let lmsl_hdr = LmslHeader::decode(&lmsl_s2).expect("lmsl s2 hdr");
    assert_eq!(
        lmsl_hdr.seal_scheme_id,
        SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305
    );
    assert_eq!(usize::from(lmsl_hdr.header_bytes), 224); // align8(88 + 65 + 65) = align8(218) = 224

    let l2_payload = Level2ReplayPayload {
        public_base_crc32: 0xABCD_1234,
        level1_blake3: bind,
        confined_records: &[],
        opaque_payload: b"replay-secret",
    };
    let lmsr_s2 =
        seal_level2_replay_snapshot(&l2_payload, &port_s2, &crypto, &nonces).expect("lmsr s2");
    let lmsr_hdr = LmsrHeader::decode(&lmsr_s2).expect("lmsr s2 hdr");
    assert_eq!(
        lmsr_hdr.seal_scheme_id,
        SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305
    );
    assert_eq!(usize::from(lmsr_hdr.header_bytes), 160); // align8(88 + 65) = align8(153) = 160

    let rec_dig = compute_opaque_payload_digest(&crypto, b"retained-secret").expect("dig");
    let rec_meta = RetainedRecordMeta {
        span_id: 1,
        epoch: 1,
        scope_key: 0,
        generation: 1,
        kind: RetainedRecordKind::Fact,
        payload_digest: rec_dig,
    };
    let lmsn_s2 = seal_confined_retained_node(
        &ConfinedRetainedSealInput::new(
            0x0500,
            bind,
            0,
            (1, 1),
            &[],
            &[(rec_meta, b"retained-secret")],
        ),
        &port_s2,
        &crypto,
        &nonces,
    )
    .expect("lmsn s2");
    let lmsn_hdr = LmsnHeader::decode(&lmsn_s2).expect("lmsn s2 hdr");
    assert_eq!(
        lmsn_hdr.seal_scheme_id,
        SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305
    );
    assert_eq!(usize::from(lmsn_hdr.header_bytes), 160);

    // 1. 1-bit non-zero flip in trailing 0..7 B header padding fails closed as MalformedFrame.
    let mut pad_lmsl = lmsl_s2.clone();
    pad_lmsl[usize::from(lmsl_hdr.header_bytes) - 1] ^= 0x01;
    assert_eq!(
        unseal_slot_bytes(&pad_lmsl, SlotId::SlotA, bind, 1, &port_s2, &crypto).err(),
        Some(SlotSealError::MalformedFrame)
    );
    let mut pad_lmsr = lmsr_s2.clone();
    pad_lmsr[usize::from(lmsr_hdr.header_bytes) - 1] ^= 0x01;
    assert_eq!(
        unseal_level2_replay_snapshot(&pad_lmsr, 1, &port_s2, &crypto).unwrap_err(),
        TraceCodecError::MalformedFrame
    );
    let mut pad_lmsn = lmsn_s2.clone();
    pad_lmsn[usize::from(lmsn_hdr.header_bytes) - 1] ^= 0x01;
    assert_eq!(
        unseal_confined_retained_node(&pad_lmsn, 1, 0x0500, &bind, &port_s2, &crypto, &crypto)
            .unwrap_err(),
        RetainedStoreError::MalformedFrame
    );

    // 2. Non-minimal header_bytes (extra 8 B of zero padding), wrapped_dek_len == 0,
    //    wrapped_dek_len > MAX_WRAPPED_DEK_BYTES, and truncation all fail closed.
    let mut non_minimal = Vec::with_capacity(lmsr_s2.len() + 8);
    non_minimal.extend_from_slice(&lmsr_s2[..160]);
    non_minimal.extend_from_slice(&[0u8; 8]);
    non_minimal.extend_from_slice(&lmsr_s2[160..]);
    non_minimal[8..10].copy_from_slice(&168u16.to_le_bytes());
    assert_eq!(
        unseal_level2_replay_snapshot(&non_minimal, 1, &port_s2, &crypto).unwrap_err(),
        TraceCodecError::MalformedFrame
    );

    let mut zero_len = lmsr_s2.clone();
    zero_len[80..82].copy_from_slice(&0u16.to_le_bytes());
    assert_eq!(
        unseal_level2_replay_snapshot(&zero_len, 1, &port_s2, &crypto).unwrap_err(),
        TraceCodecError::MalformedFrame
    );

    let mut over_max = lmsr_s2.clone();
    over_max[80..82].copy_from_slice(&((MAX_WRAPPED_DEK_BYTES + 1) as u16).to_le_bytes());
    assert_eq!(
        unseal_level2_replay_snapshot(&over_max, 1, &port_s2, &crypto).unwrap_err(),
        TraceCodecError::MalformedFrame
    );

    assert_eq!(
        unseal_level2_replay_snapshot(&lmsr_s2[..lmsr_s2.len() - 1], 1, &port_s2, &crypto)
            .unwrap_err(),
        TraceCodecError::MalformedFrame
    );

    // 3. 3-way cross-format transplants (LMSL <-> LMSR <-> LMSN) fail closed under scheme 2.
    assert_eq!(
        unseal_level2_replay_snapshot(&lmsl_s2, 1, &port_s2, &crypto).unwrap_err(),
        TraceCodecError::MalformedFrame
    );
    assert_eq!(
        unseal_level2_replay_snapshot(&lmsn_s2, 1, &port_s2, &crypto).unwrap_err(),
        TraceCodecError::MalformedFrame
    );
    assert_eq!(
        unseal_slot_bytes(&lmsr_s2, SlotId::SlotA, bind, 1, &port_s2, &crypto).err(),
        Some(SlotSealError::MalformedFrame)
    );
    assert_eq!(
        unseal_slot_bytes(&lmsn_s2, SlotId::SlotA, bind, 1, &port_s2, &crypto).err(),
        Some(SlotSealError::MalformedFrame)
    );
    assert_eq!(
        unseal_confined_retained_node(&lmsl_s2, 1, 0x0500, &bind, &port_s2, &crypto, &crypto)
            .unwrap_err(),
        RetainedStoreError::MalformedFrame
    );
    assert_eq!(
        unseal_confined_retained_node(&lmsr_s2, 1, 0x0500, &bind, &port_s2, &crypto, &crypto)
            .unwrap_err(),
        RetainedStoreError::MalformedFrame
    );

    // 4. Cross-scheme 1 <-> 2 rejection: scheme-1 key ring refuses scheme-2 frame and vice versa.
    assert_eq!(
        unseal_slot_bytes(&lmsl_s2, SlotId::SlotA, bind, 1, &ring_s1, &crypto).err(),
        Some(SlotSealError::KeyUnwrapFailed)
    );
    let lmsl_s1 = seal_slot_bytes(
        b"LMNK-S1",
        SlotId::SlotA,
        1,
        bind,
        &ring_s1,
        &crypto,
        &nonces,
    )
    .expect("lmsl s1");
    assert_eq!(lmsl_s1.len(), LMSL_HEADER_BYTES + 4096 + 16);
    assert_eq!(
        unseal_slot_bytes(&lmsl_s1, SlotId::SlotA, bind, 1, &port_s2, &crypto).err(),
        Some(SlotSealError::KeyUnwrapFailed)
    );
    // Scheme 1 backward compat verified for LMSR/LMSN fixed headers.
    let lmsr_s1 =
        seal_level2_replay_snapshot(&l2_payload, &ring_s1, &crypto, &nonces).expect("lmsr s1");
    assert_eq!(lmsr_s1.len(), LMSR_HEADER_BYTES + 4096 + 16);
    let lmsn_s1 = seal_confined_retained_node(
        &ConfinedRetainedSealInput::new(
            0x0500,
            bind,
            0,
            (1, 1),
            &[],
            &[(rec_meta, b"retained-secret")],
        ),
        &ring_s1,
        &crypto,
        &nonces,
    )
    .expect("lmsn s1");
    assert_eq!(lmsn_s1.len(), LMSN_HEADER_BYTES + 4096 + 16);

    // 5. Unknown future PQ (scheme 3) & fork (0x8001) classify as Exterior vs truncated Undefined.
    for (magic, tag_len) in [(LMSL_MAGIC, 32usize), (LMSR_MAGIC, 64), (LMSN_MAGIC, 32)] {
        let mut ext = vec![0u8; 256 + 4096 + tag_len];
        ext[0..4].copy_from_slice(&magic);
        ext[4..6].copy_from_slice(&1u16.to_le_bytes());
        ext[6..8].copy_from_slice(&3u16.to_le_bytes());
        ext[8..10].copy_from_slice(&256u16.to_le_bytes());
        ext[12..16].copy_from_slice(&4096u32.to_le_bytes());
        if magic == LMSL_MAGIC {
            assert_eq!(
                unseal_slot_bytes(&ext, SlotId::SlotA, bind, 1, &port_s2, &crypto).err(),
                Some(SlotSealError::UnsupportedSealScheme(3))
            );
            assert_eq!(
                unseal_slot_bytes(&ext[..200], SlotId::SlotA, bind, 1, &port_s2, &crypto).err(),
                Some(SlotSealError::MalformedFrame)
            );
        } else if magic == LMSR_MAGIC {
            assert_eq!(
                unseal_level2_replay_snapshot(&ext, 1, &port_s2, &crypto).unwrap_err(),
                TraceCodecError::UnsupportedSealScheme(3)
            );
            assert_eq!(
                unseal_level2_replay_snapshot(&ext[..200], 1, &port_s2, &crypto).unwrap_err(),
                TraceCodecError::MalformedFrame
            );
        } else {
            let err =
                unseal_confined_retained_node(&ext, 1, 0x0500, &bind, &port_s2, &crypto, &crypto)
                    .unwrap_err();
            assert_eq!(err, RetainedStoreError::UnsupportedSealScheme(3));
            assert_eq!(err.lacuna(), Lacuna::Exterior);
            let trunc = unseal_confined_retained_node(
                &ext[..200],
                1,
                0x0500,
                &bind,
                &port_s2,
                &crypto,
                &crypto,
            )
            .unwrap_err();
            assert_eq!(trunc, RetainedStoreError::MalformedFrame);
            assert_eq!(trunc.lacuna(), Lacuna::Undefined);
        }
    }
}

#[test]
fn va4_contract_violating_dek_wrap_scheme_lengths_and_asymmetric_two_key_failure() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use liminika_codec::{
        AeadCipherPort, DekWrapContext, DekWrapError, SealDek, TempNonceSource, WrapKeyRole,
        WrappedDek,
    };

    struct BadSchemeWrapPort {
        scheme_id: u16,
        wrapped_bytes: Vec<u8>,
        calls: AtomicUsize,
    }

    impl DekWrapPort for BadSchemeWrapPort {
        fn seal_scheme_id(&self) -> u16 {
            self.scheme_id
        }

        fn supports_role(&self, _role: WrapKeyRole) -> bool {
            true
        }

        fn wrap_dek(
            &self,
            _dek: &SealDek,
            _context: &DekWrapContext,
            _aead: &dyn AeadCipherPort,
            _nonce_source: &dyn TempNonceSource,
        ) -> Result<WrappedDek, DekWrapError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            WrappedDek::try_new(self.wrapped_bytes.clone())
        }

        fn unwrap_dek(
            &self,
            _wrapped: &WrappedDek,
            _context: &DekWrapContext,
            _aead: &dyn AeadCipherPort,
        ) -> Result<SealDek, DekWrapError> {
            Err(DekWrapError::AuthenticationFailed)
        }
    }

    struct AsymmetricRecoveryFailPort {
        primary_ring: liminika_codec::SlotKeyRing,
        recovery_err: DekWrapError,
        primary_wraps: AtomicUsize,
        recovery_attempts: AtomicUsize,
    }

    impl DekWrapPort for AsymmetricRecoveryFailPort {
        fn seal_scheme_id(&self) -> u16 {
            SEAL_SCHEME_XCHACHA20_POLY1305
        }

        fn supports_role(&self, _role: WrapKeyRole) -> bool {
            true
        }

        fn wrap_dek(
            &self,
            dek: &SealDek,
            context: &DekWrapContext,
            aead: &dyn AeadCipherPort,
            nonce_source: &dyn TempNonceSource,
        ) -> Result<WrappedDek, DekWrapError> {
            match context.role() {
                WrapKeyRole::Primary => {
                    self.primary_wraps.fetch_add(1, Ordering::SeqCst);
                    self.primary_ring.wrap_dek(dek, context, aead, nonce_source)
                }
                WrapKeyRole::Recovery => {
                    self.recovery_attempts.fetch_add(1, Ordering::SeqCst);
                    Err(self.recovery_err)
                }
            }
        }

        fn unwrap_dek(
            &self,
            wrapped: &WrappedDek,
            context: &DekWrapContext,
            aead: &dyn AeadCipherPort,
        ) -> Result<SealDek, DekWrapError> {
            self.primary_ring.unwrap_dek(wrapped, context, aead)
        }
    }

    let crypto = TestAuthCrypto;
    let nonces = CounterNonceSource::new(0xA400);
    let bind = compute_space_binding_blake3(&crypto, "va4_bp", "s0", RootDomain::State, true);
    let exp = mk_exp(0x00A4_0001, bind);
    let l2_payload = Level2ReplayPayload {
        public_base_crc32: 0x55,
        level1_blake3: bind,
        confined_records: &[],
        opaque_payload: b"l2",
    };
    let rec_dig = compute_opaque_payload_digest(&crypto, b"rec").expect("dig");
    let rec_meta = RetainedRecordMeta {
        span_id: 1,
        epoch: 1,
        scope_key: 0,
        generation: 1,
        kind: RetainedRecordKind::Fact,
        payload_digest: rec_dig,
    };
    let lmsn_recs = [(rec_meta, b"rec".as_slice())];
    let lmsn_in = ConfinedRetainedSealInput::new(0x0500, bind, 0, (1, 1), &[], &lmsn_recs);

    // 1. Invalid seal_scheme_id (0, 3, 99, 0x8001, u16::MAX) fails closed with MalformedFrame
    //    across LMSL, LMSR, and LMSN with zero panics.
    for bad_scheme in [0u16, 3, 99, 0x8001, u16::MAX] {
        let port = BadSchemeWrapPort {
            scheme_id: bad_scheme,
            wrapped_bytes: vec![0x42u8; 72],
            calls: AtomicUsize::new(0),
        };
        assert_eq!(
            seal_slot_bytes(b"LMNK", SlotId::SlotA, 1, bind, &port, &crypto, &nonces).unwrap_err(),
            SlotSealError::MalformedFrame
        );
        assert_eq!(
            seal_level2_replay_snapshot(&l2_payload, &port, &crypto, &nonces).unwrap_err(),
            TraceCodecError::MalformedFrame
        );
        assert_eq!(
            seal_confined_retained_node(&lmsn_in, &port, &crypto, &nonces).unwrap_err(),
            RetainedStoreError::MalformedFrame
        );
    }

    // 2. Scheme 1 returning len != 72 (1, 71, 73, 128) OR 72 B with all-zero 24 B kw_nonce
    //    fails closed with MalformedFrame across LMSL, LMSR, and LMSN.
    let mut bad_scheme1_payloads: Vec<Vec<u8>> = [1usize, 71, 73, 128]
        .into_iter()
        .map(|n| vec![0x33u8; n])
        .collect();
    let mut zero_kw_nonce = vec![0x33u8; 72];
    zero_kw_nonce[0..24].fill(0);
    bad_scheme1_payloads.push(zero_kw_nonce);

    for payload in bad_scheme1_payloads {
        let port = BadSchemeWrapPort {
            scheme_id: SEAL_SCHEME_XCHACHA20_POLY1305,
            wrapped_bytes: payload,
            calls: AtomicUsize::new(0),
        };
        assert_eq!(
            seal_slot_bytes(b"LMNK", SlotId::SlotA, 1, bind, &port, &crypto, &nonces).unwrap_err(),
            SlotSealError::MalformedFrame
        );
        assert_eq!(
            seal_level2_replay_snapshot(&l2_payload, &port, &crypto, &nonces).unwrap_err(),
            TraceCodecError::MalformedFrame
        );
        assert_eq!(
            seal_confined_retained_node(&lmsn_in, &port, &crypto, &nonces).unwrap_err(),
            RetainedStoreError::MalformedFrame
        );
        assert!(port.calls.load(Ordering::SeqCst) >= 3);
    }

    // 3. Asymmetric two-key wrap: Primary wrap succeeds, Recovery wrap fails with
    //    ProviderUnavailable or RoleUnavailable(Recovery) -> 0 B partial write, 0 quarantines,
    //    and pre-existing healthy slot reloads bit-identically.
    for (rec_err, expected_slot_err) in [
        (
            DekWrapError::ProviderUnavailable,
            SlotSealError::KeyProviderUnavailable,
        ),
        (
            DekWrapError::RoleUnavailable(WrapKeyRole::Recovery),
            SlotSealError::RecoveryKekRequired,
        ),
    ] {
        let rel = "spaces/asym_wrap.lmnkl";
        let (pa, pb) = derive_physical_slot_paths(rel).expect("paths");
        let ka = ValidatedRelKey::parse(&pa).expect("ka");
        let kb = ValidatedRelKey::parse(&pb).expect("kb");

        let pipe = mk_pipe(
            MemorySlotStore::new(),
            0xA410,
            Box::new(mk_ring(0x51, Some(0x52))),
        );
        let st1 = make_state(exp.topology_crc32, 1);
        let st2 = make_state(exp.topology_crc32, 2);
        pipe.save(rel, bind, &st1).expect("seed save 1");
        let slot_a_before = pipe
            .raw_store()
            .read_confined_slot(&ka, u64::MAX)
            .expect("read a")
            .expect("present a");
        assert!(
            pipe.raw_store()
                .read_confined_slot(&kb, u64::MAX)
                .expect("read b")
                .is_none()
        );

        let asym_port = std::sync::Arc::new(AsymmetricRecoveryFailPort {
            primary_ring: mk_ring(0x51, Some(0x52)),
            recovery_err: rec_err,
            primary_wraps: AtomicUsize::new(0),
            recovery_attempts: AtomicUsize::new(0),
        });
        pipe.replace_keys(std::sync::Arc::clone(&asym_port))
            .expect("install asymmetric port");
        assert_eq!(pipe.save(rel, bind, &st2).unwrap_err(), expected_slot_err);
        // VA-5 non-vacuous: Primary actually wrapped before Recovery failed.
        assert_eq!(asym_port.primary_wraps.load(Ordering::SeqCst), 1);
        assert_eq!(asym_port.recovery_attempts.load(Ordering::SeqCst), 1);
        assert_eq!(pipe.raw_store().quarantined_count(), 0);
        // Strictly 0 B partial write to SlotB and SlotA unchanged.
        assert_eq!(
            pipe.raw_store()
                .read_confined_slot(&ka, u64::MAX)
                .expect("read a after")
                .expect("present a after"),
            slot_a_before
        );
        assert!(
            pipe.raw_store()
                .read_confined_slot(&kb, u64::MAX)
                .expect("read b after")
                .is_none()
        );
        let (reloaded, _) = pipe
            .load_with_health(rel, exp)
            .expect("existing healthy slot reloads intact")
            .expect("some");
        assert_eq!(reloaded, st1);
    }
}
