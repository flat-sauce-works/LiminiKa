// name: substrate/interpretation/codec/tests/slot_seal_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Public-API integration tests for `SealedSlotPipeline`: key replacement with high-water
//! preservation, recovery-only KEK guards, semantic-rejection anti-rollback isolation, and
//! concurrent `Arc<SealedSlotPipeline>` serialization.

mod crypto_common;
mod slot_common;

use std::sync::{Arc, Barrier};

use crypto_common::{TestAuthCrypto, make_kek};
use liminika_codec::{
    HumanExportWitness, IntegrityPolicy, KEYWRAP_FLAG_RECOVERY, KeyWrapEntry, LMSL_HEADER_BYTES,
    LMSL_MAX_FRAME_BYTES, LmslHeader, MemorySlotStore, RawSlotStore, RootDomain, SlotHealth,
    SlotId, SlotKeyRing, SlotRecoveryAction, SlotSealError, SpaceStateStore, StateIoError,
    StateLoadExpectation, compute_space_binding_blake3, unseal_slot_bytes,
};
use liminika_liminal::LogicalEpoch;
use slot_common::{TestPipe as Pipe, make_state, mk_exp, mk_pipe, mk_ring};

use SlotId as S;
use SlotRecoveryAction as RA;

fn rk(raw: &str) -> liminika_codec::ValidatedRelKey {
    liminika_codec::ValidatedRelKey::parse(raw).expect("valid test rel key")
}

fn rd(s: &impl RawSlotStore, rel: &str) -> Vec<u8> {
    s.read_confined_slot(&rk(rel), LMSL_MAX_FRAME_BYTES)
        .unwrap()
        .unwrap()
}

fn wr(s: &impl RawSlotStore, rel: &str, bytes: &[u8]) {
    s.write_confined_slot_atomic(&rk(rel), bytes).unwrap();
}

#[test]
fn replace_keys_preserves_high_water_enforces_recovery_only_and_classifies_recovery_actions() {
    let bind =
        compute_space_binding_blake3(&TestAuthCrypto, "bp_replace", "s0", RootDomain::State, true);
    let exp = mk_exp(0x5555, bind);
    let rel = "spaces/replace_keys.lmnkl";
    let (fa, fb) = ("spaces/replace_keys.a.lmnkl", "spaces/replace_keys.b.lmnkl");
    let pipe = mk_pipe(
        MemorySlotStore::new(),
        0x50,
        Box::new(mk_ring(0x11, Some(0x22))),
    );
    assert_eq!(
        pipe.save(rel, bind, &make_state(0x5555, 1))
            .unwrap()
            .save_seq,
        1
    );
    assert_eq!(
        pipe.save(rel, bind, &make_state(0x5555, 2))
            .unwrap()
            .save_seq,
        2
    );
    let old_b = rd(pipe.raw_store(), fb);

    pipe.replace_keys(SlotKeyRing::recovery_only(make_kek(0x22)))
        .unwrap();
    assert_eq!(
        pipe.save(rel, bind, &make_state(0x5555, 3)),
        Err(SlotSealError::PrimaryKekRequired)
    );
    assert_eq!(
        SlotSealError::PrimaryKekRequired.recovery_action(),
        RA::RecoveryKeyRequired
    );

    wr(pipe.raw_store(), fa, b"corrupt-a");
    assert_eq!(
        pipe.load_with_health(rel, exp).unwrap().unwrap().1,
        SlotHealth::DegradedCorruptPeer {
            active_slot: S::SlotB,
            corrupt_slot: S::SlotA,
            save_seq: 2,
            used_recovery_only: true,
        }
    );
    assert_eq!(
        pipe.heal_degraded_slot(rel, exp),
        Err(SlotSealError::PrimaryKekRequired)
    );

    let old_rec = SlotKeyRing::recovery_only(make_kek(0x22));
    let new_ref = mk_ring(0x33, Some(0x22));
    assert_eq!(
        pipe.rotate_kek(rel, exp, &old_rec, &new_ref)
            .unwrap()
            .save_seq,
        4
    );

    pipe.replace_keys(mk_ring(0x33, Some(0x22))).unwrap();
    let (a3, b4) = (rd(pipe.raw_store(), fa), rd(pipe.raw_store(), fb));
    pipe.raw_store().delete_slot(&rk(fa)).unwrap();
    wr(pipe.raw_store(), fb, &old_b);
    let rb = pipe.load_with_health(rel, exp).unwrap_err();
    assert_eq!(
        rb,
        SlotSealError::RollbackDetected {
            high_water: 4,
            observed: 2
        }
    );
    assert_eq!(rb.recovery_action(), RA::TamperOrCorrupt);

    wr(pipe.raw_store(), fa, b"corrupt-peer");
    wr(pipe.raw_store(), fb, &b4);
    let heal_r = pipe.heal_degraded_slot(rel, exp).unwrap();
    assert_eq!((heal_r.slot, heal_r.save_seq), (S::SlotA, 5));
    assert!(!a3.is_empty());

    assert_eq!(
        SlotSealError::TransientIo(std::io::ErrorKind::Interrupted)
            .recovery_action()
            .to_string(),
        "retry_transient_io"
    );
    assert_eq!(
        SlotSealError::KeyUnwrapFailed.recovery_action(),
        RA::RecoveryKeyRequired
    );
    assert_eq!(
        SlotSealError::UnsupportedSealScheme(99).recovery_action(),
        RA::UnsupportedFutureScheme
    );
    assert_eq!(
        SlotSealError::StateIo(StateIoError::UnsupportedSchema(9)).recovery_action(),
        RA::UnsupportedFutureScheme
    );
    assert_eq!(
        SlotSealError::NotFound.recovery_action(),
        RA::InvalidInputOrConfig
    );
}

#[test]
fn high_water_not_poisoned_on_semantic_reject_and_save_import_monotonic() {
    let store = Arc::new(MemorySlotStore::new());
    let pipe = mk_pipe(
        Arc::clone(&store),
        0x4100,
        Box::new(mk_ring(0x41, Some(0x42))),
    );
    let (rel, fa, fb) = (
        "spaces/hw_monotonic.lmnkl",
        "spaces/hw_monotonic.a.lmnkl",
        "spaces/hw_monotonic.b.lmnkl",
    );
    let bind = [0x44u8; 32];
    let exp1 = mk_exp(0x1111_2222, bind);

    assert_eq!(
        pipe.save(rel, bind, &make_state(0x1111_2222, 1))
            .unwrap()
            .save_seq,
        1
    );
    let lease1 = pipe
        .export_sealed_capsule(
            HumanExportWitness::for_human_export(bind).unwrap(),
            rel,
            exp1,
        )
        .unwrap();
    assert_eq!(
        pipe.save(rel, bind, &make_state(0x9999_8888, 2))
            .unwrap()
            .save_seq,
        2
    );

    let probe = mk_pipe(
        Arc::clone(&store),
        0x4200,
        Box::new(mk_ring(0x41, Some(0x42))),
    );
    assert!(matches!(
        probe.load_with_health(rel, exp1),
        Err(SlotSealError::StateIo(
            StateIoError::TopologyCrcMismatch { .. }
        ))
    ));
    let mut exp_pub = mk_exp(0x9999_8888, bind);
    exp_pub.is_local_only = false;
    assert!(matches!(
        probe.load_with_health(rel, exp_pub),
        Err(SlotSealError::StateIo(
            StateIoError::ConfidentialDowngradeDenied
        ))
    ));
    store.delete_slot(&rk(fb)).unwrap();
    assert_eq!(
        probe
            .load_with_health(rel, exp1)
            .unwrap()
            .unwrap()
            .0
            .meta
            .topology_crc32,
        0x1111_2222
    );

    pipe.replace_keys(mk_ring(0x41, Some(0x42))).unwrap();
    store.delete_slot(&rk(fa)).unwrap();
    store.delete_slot(&rk(fb)).unwrap();
    assert_eq!(
        pipe.save(rel, bind, &make_state(0x1111_2222, 3))
            .unwrap()
            .save_seq,
        3
    );
    assert_eq!(
        pipe.load_with_health(rel, exp1)
            .unwrap()
            .unwrap()
            .0
            .meta
            .logical_epoch_id,
        LogicalEpoch::new(3)
    );

    store.delete_slot(&rk(fa)).unwrap();
    store.delete_slot(&rk(fb)).unwrap();
    assert_eq!(
        pipe.import_sealed_export(rel, lease1.as_bytes(), exp1)
            .unwrap_err(),
        SlotSealError::RollbackDetected {
            high_water: 3,
            observed: 1
        }
    );

    let fresh = mk_pipe(
        MemorySlotStore::new(),
        0x4300,
        Box::new(mk_ring(0x55, Some(0x42))),
    );
    assert_eq!(
        fresh
            .import_sealed_export(rel, lease1.as_bytes(), exp1)
            .unwrap()
            .save_seq,
        1
    );
}

#[test]
fn shared_arc_pipeline_serializes_concurrent_saves_loads_and_key_replacement() {
    fn assert_send_sync_store<T: SpaceStateStore + Send + Sync>() {}
    assert_send_sync_store::<Arc<Pipe<MemorySlotStore>>>();

    let bind = compute_space_binding_blake3(
        &TestAuthCrypto,
        "bp_concurrent",
        "s0",
        RootDomain::State,
        true,
    );
    let exp = mk_exp(0x7777, bind);
    let rel = "spaces/shared_arc.lmnkl";
    let pipe = Arc::new(mk_pipe(
        MemorySlotStore::new(),
        0x7000,
        Box::new(mk_ring(0x71, Some(0x72))),
    ));
    let store_view: Box<dyn SpaceStateStore> = Box::new(Arc::clone(&pipe));
    store_view
        .save_state(rel, bind, &make_state(0x7777, 1))
        .unwrap();

    let barrier = Arc::new(Barrier::new(4));
    let handles: Vec<_> = (0..4u32)
        .map(|tid| {
            let (p, b) = (Arc::clone(&pipe), Arc::clone(&barrier));
            std::thread::spawn(move || {
                b.wait();
                for iter in 0..8u32 {
                    if tid % 2 == 0 {
                        let st = make_state(0x7777, tid * 100 + iter + 2);
                        assert!(p.save(rel, bind, &st).unwrap().save_seq >= 2);
                    } else if iter == 3 {
                        p.replace_keys(mk_ring(0x71, Some(0x72))).unwrap();
                    } else {
                        assert!(p.load_with_health(rel, exp).unwrap().is_some());
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert!(matches!(
        pipe.load_with_health(rel, exp).unwrap().unwrap().1,
        SlotHealth::Healthy { save_seq: 17, .. }
    ));
}

#[test]
fn slot_seal_lifecycle_heal_swap_topology_change_export_import_and_release() {
    let pipe = mk_pipe(
        MemorySlotStore::new(),
        100,
        Box::new(mk_ring(0x31, Some(0x42))),
    );
    let bind = compute_space_binding_blake3(
        &TestAuthCrypto,
        "workload.lmnk",
        "local_mem",
        RootDomain::State,
        true,
    );
    let exp = mk_exp(0xCAFE_BABE, bind);
    let (st1, st2) = (make_state(0xCAFE_BABE, 1), make_state(0xCAFE_BABE, 2));
    let (rel, fa, fb) = ("local/mem.lmnkl", "local/mem.a.lmnkl", "local/mem.b.lmnkl");
    pipe.save(rel, bind, &st1).unwrap();
    pipe.save(rel, bind, &st2).unwrap();

    // 1. Corrupt SlotA -> strictly read-only DegradedCorruptPeer.
    let orig_a = rd(pipe.raw_store(), fa);
    assert_eq!(orig_a.len(), LMSL_HEADER_BYTES + 4096 + 16);
    let mut corrupt_a = orig_a.clone();
    corrupt_a[0] ^= 0xFF;
    wr(pipe.raw_store(), fa, &corrupt_a);

    let (loaded, health) = pipe.load_with_health(rel, exp).unwrap().unwrap();
    assert_eq!(loaded, st2);
    assert_eq!(
        health,
        SlotHealth::DegradedCorruptPeer {
            active_slot: S::SlotB,
            corrupt_slot: S::SlotA,
            save_seq: 2,
            used_recovery_only: false,
        }
    );
    assert_eq!(pipe.raw_store().quarantined_count(), 0);
    assert_eq!(rd(pipe.raw_store(), fa), corrupt_a);

    // 2. Explicit N+1 heal re-seals ONLY SlotA with save_seq=3.
    let heal2 = pipe.heal_degraded_slot(rel, exp).unwrap();
    assert_eq!((heal2.slot, heal2.save_seq), (S::SlotA, 3));
    assert_eq!(
        pipe.load_with_health(rel, exp).unwrap().unwrap().1,
        SlotHealth::Healthy {
            active_slot: S::SlotA,
            save_seq: 3,
            used_recovery_only: false,
        }
    );
    assert_eq!(
        pipe.heal_degraded_slot(rel, exp).unwrap_err(),
        SlotSealError::NoDegradedSlot
    );

    // 3. Pathless topology_crc32 change: outer LMSL succeeds, inner LMNK catches TopologyCrcMismatch.
    let a_bytes = rd(pipe.raw_store(), fa);
    let ring = mk_ring(0x31, Some(0x42));
    let unsealed = unseal_slot_bytes(&a_bytes, S::SlotA, bind, 1, &ring, &TestAuthCrypto);
    assert!(!unsealed.unwrap().inner_lmnk.is_empty());
    assert!(matches!(
        pipe.load_with_health(rel, mk_exp(0xDEAD_0001, bind)),
        Err(SlotSealError::StateIo(
            StateIoError::TopologyCrcMismatch { .. }
        ))
    ));

    // 4. Payload ciphertext 1-bit flip returns SlotSealError::AuthenticationFailed, and
    //    swapping .a/.b filenames fails closed.
    let b_bytes = rd(pipe.raw_store(), fb);
    let mut bad_payload = b_bytes.clone();
    bad_payload[LMSL_HEADER_BYTES + 8] ^= 0x01;
    assert_eq!(
        unseal_slot_bytes(&bad_payload, S::SlotB, bind, 1, &ring, &TestAuthCrypto).err(),
        Some(SlotSealError::AuthenticationFailed)
    );
    wr(pipe.raw_store(), fa, &b_bytes);
    wr(pipe.raw_store(), fb, &a_bytes);
    assert_eq!(
        pipe.load_with_health(rel, exp).unwrap_err(),
        SlotSealError::IntegrityUndefined
    );
    wr(pipe.raw_store(), fa, &a_bytes);
    wr(pipe.raw_store(), fb, &b_bytes);

    // 5. Export -> SealedExportLease & Import mixed-slot rejection.
    let hw = HumanExportWitness::for_human_export(bind).unwrap();
    let lease = pipe.export_sealed_capsule(hw, rel, exp).unwrap();
    let eh = LmslHeader::decode(lease.as_bytes()).unwrap();
    assert_eq!(
        (eh.slot_id, eh.keywrap_flags),
        (S::Export, KEYWRAP_FLAG_RECOVERY)
    );
    assert_eq!(eh.key_wrap[0], KeyWrapEntry::EMPTY);
    assert_eq!((lease.save_seq(), lease.space_binding_blake3()), (3, bind));
    let lb = lease.as_bytes();
    assert_eq!(
        pipe.import_sealed_export(rel, lb, exp).unwrap_err(),
        SlotSealError::AlreadyExists
    );
    wr(pipe.raw_store(), "local/mixed_slot.b.lmnkl", &b_bytes);
    assert_eq!(
        pipe.import_sealed_export("local/mixed_slot.lmnkl", lb, exp)
            .unwrap_err(),
        SlotSealError::AlreadyExists
    );
    let imp_r = pipe
        .import_sealed_export("local/imported.lmnkl", lb, exp)
        .unwrap();
    assert_eq!((imp_r.slot, imp_r.save_seq), (S::SlotA, 3));
    assert_eq!(
        pipe.load_with_health("local/imported.lmnkl", exp)
            .unwrap()
            .unwrap()
            .0,
        st2
    );

    // 6. Quarantine + 4-file Persistent Release leaves zero residue.
    pipe.quarantine_corrupt_slot(rel, S::SlotB).unwrap();
    assert_eq!(pipe.raw_store().quarantined_count(), 1);
    pipe.persistent_release_space(rel).unwrap();
    assert!(pipe.load_with_health(rel, exp).unwrap().is_none());
    assert_eq!(pipe.raw_store().quarantined_count(), 0);
}

#[test]
fn lmnkl_state_store_torn_write_bitrot_and_atomic_rollback_recovery() {
    use liminika_codec::{StateStoreError, decode_lmnkl_for_space_with_port};
    use liminika_core::ContainerError;

    #[derive(Debug, Default)]
    struct LmnklFaultHits {
        zero_trunc: usize,
        torn_write: usize,
        bitrot_all_bytes: usize,
        atomic_tmp_recovery: usize,
    }
    impl LmnklFaultHits {
        fn assert_all_hit(&self) -> Result<(), &'static str> {
            if self.zero_trunc == 0
                || self.torn_write == 0
                || self.bitrot_all_bytes == 0
                || self.atomic_tmp_recovery == 0
            {
                return Err("lmnkl fault Hit-Count Guard failed");
            }
            Ok(())
        }
    }

    let topo_crc = 0x51A7_E042;
    let bind = compute_space_binding_blake3(
        &TestAuthCrypto,
        "fault.lmnk",
        "space_a",
        RootDomain::State,
        true,
    );
    let exp = mk_exp(topo_crc, bind);
    let rel = "state/space_a.lmnkl";
    let fa = "state/space_a.a.lmnkl";
    let pipe = mk_pipe(
        MemorySlotStore::new(),
        0x71,
        Box::new(mk_ring(0xA1, Some(0xB2))),
    );
    let state = make_state(topo_crc, 42);
    pipe.save_state(rel, bind, &state)
        .expect("save healthy epoch 42");
    let loaded = pipe
        .load_state(rel, exp)
        .expect("reload healthy epoch 42")
        .expect("state present");
    assert_eq!(loaded.meta.logical_epoch_id, LogicalEpoch::new(42));

    let mut hits = LmnklFaultHits::default();

    // 1. Orphaned partial `.tmp.*` sibling must not corrupt already-committed `.a.lmnkl`.
    wr(
        pipe.raw_store(),
        "state/.space_a.a.lmnkl.tmp.99999.0000000000000001",
        b"PARTIAL_TORN_WRITE_BYTES",
    );
    let recovered = pipe
        .load_state(rel, exp)
        .expect("healthy target must survive sibling orphan tmp")
        .expect("state present");
    assert_eq!(recovered.meta.logical_epoch_id, LogicalEpoch::new(42));
    hits.atomic_tmp_recovery += 1;

    let valid_frame = rd(pipe.raw_store(), fa);
    let ring = mk_ring(0xA1, Some(0xB2));
    let unsealed = unseal_slot_bytes(&valid_frame, S::SlotA, bind, 1, &ring, &TestAuthCrypto)
        .expect("unseal valid LMSL frame");
    let valid_inner = unsealed.inner_lmnk.clone();
    assert!(
        decode_lmnkl_for_space_with_port(
            &valid_inner,
            exp,
            &IntegrityPolicy::RequireContentHash,
            &TestAuthCrypto,
            &TestAuthCrypto,
        )
        .is_ok()
    );

    // 2. 0-byte truncation (both outer LMSL and inner LMNK).
    assert_eq!(
        unseal_slot_bytes(&[], S::SlotA, bind, 1, &ring, &TestAuthCrypto)
            .err()
            .unwrap(),
        SlotSealError::MalformedFrame
    );
    assert!(matches!(
        decode_lmnkl_for_space_with_port(
            &[],
            exp,
            &IntegrityPolicy::RequireContentHash,
            &TestAuthCrypto,
            &TestAuthCrypto,
        ),
        Err(StateIoError::Integrity(
            liminika_codec::IntegrityError::Container(ContainerError::BufferTooSmall)
        ))
    ));
    hits.zero_trunc += 1;

    // 3. Torn-Write across outer LMSL (header, KeyWrap[2], bucket, tag).
    let step = (valid_frame.len() / 64).max(1);
    let mut cut = 1usize;
    while cut < valid_frame.len() {
        assert!(
            unseal_slot_bytes(
                &valid_frame[..cut],
                S::SlotA,
                bind,
                1,
                &ring,
                &TestAuthCrypto
            )
            .is_err(),
            "LMSL torn-write cut at {cut}/{} must fail closed",
            valid_frame.len()
        );
        hits.torn_write += 1;
        cut += step;
    }

    // 4. Silent Bitrot across EVERY byte of outer LMSL frame AND every byte of inner LMNK.
    for off in 0..valid_frame.len() {
        let mut flipped = valid_frame.clone();
        flipped[off] ^= 1u8 << ((off % 8) as u8);
        assert!(
            unseal_slot_bytes(&flipped, S::SlotA, bind, 1, &ring, &TestAuthCrypto).is_err(),
            "1-bit bitrot at LMSL offset {off}/{} must be rejected",
            valid_frame.len()
        );
        hits.bitrot_all_bytes += 1;
    }
    for off in 0..valid_inner.len() {
        let mut flipped = valid_inner.clone();
        flipped[off] ^= 1u8 << ((off % 8) as u8);
        assert!(
            decode_lmnkl_for_space_with_port(
                &flipped,
                exp,
                &IntegrityPolicy::RequireContentHash,
                &TestAuthCrypto,
                &TestAuthCrypto,
            )
            .is_err(),
            "1-bit bitrot at inner LMNK offset {off}/{} must be rejected",
            valid_inner.len()
        );
        hits.bitrot_all_bytes += 1;
    }

    // 5. Corrupt frame in slot store fails closed through `SpaceStateStore::load_state`.
    let mut corrupt = valid_frame;
    corrupt[LMSL_HEADER_BYTES + 16] ^= 0x01;
    wr(pipe.raw_store(), fa, &corrupt);
    let err = pipe
        .load_state(rel, exp)
        .expect_err("corrupt .a.lmnkl must fail closed");
    assert!(matches!(err, StateStoreError::VerificationFailed(_)));

    hits.assert_all_hit().expect("lmnkl fault Hit-Count Guard");
    assert!(LmnklFaultHits::default().assert_all_hit().is_err());
}

#[test]
fn confidential_lmnkl_downgrade_barrier_integration_roundtrip() {
    use liminika_codec::{decode_lmnkl_for_space_with_port, encode_lmnkl_with_port};
    use liminika_liminal::{POLICY_TAG_SECRET, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS};

    let topo_crc = 0x51A7_E004;
    let bind = compute_space_binding_blake3(
        &TestAuthCrypto,
        "barrier.lmnk",
        "confined",
        RootDomain::State,
        true,
    );
    let mut wrong_bind = bind;
    wrong_bind[0] ^= 0xFF;

    let mut state = make_state(topo_crc, 4);
    state.meta.last_pulse.active_tag_mask = POLICY_TAG_SECRET;
    state.meta.last_pulse.taint_restrict_mask = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
    assert!(state.has_confidential_markers());

    let expect_public = StateLoadExpectation {
        topology_crc32: topo_crc,
        space_binding_blake3: bind,
        is_local_only: false,
        parent_count: 0,
    };
    let expect_local = mk_exp(topo_crc, bind);
    let expect_wrong_bind = mk_exp(topo_crc, wrong_bind);

    let raw = encode_lmnkl_with_port(&state, &TestAuthCrypto, None).expect("encode inner");
    assert_eq!(
        decode_lmnkl_for_space_with_port(
            &raw,
            expect_public,
            &IntegrityPolicy::RequireContentHash,
            &TestAuthCrypto,
            &TestAuthCrypto,
        )
        .unwrap_err(),
        StateIoError::ConfidentialDowngradeDenied
    );
    let ok = decode_lmnkl_for_space_with_port(
        &raw,
        expect_local,
        &IntegrityPolicy::RequireContentHash,
        &TestAuthCrypto,
        &TestAuthCrypto,
    )
    .expect("local_only space accepts confidential state");
    assert!(ok.has_confidential_markers());

    let pipe = mk_pipe(
        MemorySlotStore::new(),
        0x72,
        Box::new(mk_ring(0xA1, Some(0xB2))),
    );
    let rel = "local/confined.lmnkl";
    pipe.save(rel, bind, &state)
        .expect("save confidential slot");
    assert_eq!(
        pipe.load_with_health(rel, expect_public).unwrap_err(),
        SlotSealError::StateIo(StateIoError::ConfidentialDowngradeDenied)
    );
    assert_eq!(
        pipe.load_with_health(rel, expect_wrong_bind).unwrap_err(),
        SlotSealError::SpaceBindingMismatch
    );
    assert_eq!(pipe.raw_store().quarantined_count(), 0);
    let (loaded, _) = pipe
        .load_with_health(rel, expect_local)
        .expect("local_only reload succeeds")
        .expect("saved state exists");
    assert_eq!(loaded.meta.logical_epoch_id, LogicalEpoch::new(4));
}

#[test]
fn storage_port_oversized_read_asymmetric_acl_and_import_conflict_contracts() {
    use std::collections::BTreeMap;
    use std::io;
    use std::sync::Mutex;

    use liminika_codec::{AclEnforceError, LMSL_MAGIC, StorageError, ValidatedRelKey};

    #[derive(Clone, Copy)]
    enum SlotFault {
        Acl,
        TransientIo,
        OversizedFuturePq,
        OversizedValidSeq(u64),
    }

    struct AdversarialSlotStore {
        inner: MemorySlotStore,
        read_faults: Mutex<BTreeMap<String, SlotFault>>,
        force_create_new_exists: std::sync::atomic::AtomicBool,
        deleted_order: Mutex<Vec<String>>,
    }

    impl AdversarialSlotStore {
        fn new() -> Self {
            Self {
                inner: MemorySlotStore::new(),
                read_faults: Mutex::new(BTreeMap::new()),
                force_create_new_exists: std::sync::atomic::AtomicBool::new(false),
                deleted_order: Mutex::new(Vec::new()),
            }
        }

        fn set_fault(&self, key: &str, fault: SlotFault) {
            self.read_faults
                .lock()
                .expect("lock")
                .insert(key.to_string(), fault);
        }

        fn clear_faults(&self) {
            self.read_faults.lock().expect("lock").clear();
        }
    }

    impl RawSlotStore for AdversarialSlotStore {
        fn read_confined_slot(
            &self,
            rel_key: &ValidatedRelKey,
            max_bytes: u64,
        ) -> Result<Option<Vec<u8>>, StorageError> {
            let fault = self
                .read_faults
                .lock()
                .expect("lock")
                .get(rel_key.as_str())
                .copied();
            if let Some(f) = fault {
                match f {
                    SlotFault::Acl => {
                        return Err(StorageError::Acl(AclEnforceError::VerificationFailed));
                    }
                    SlotFault::TransientIo => {
                        return Err(StorageError::TransientIo(io::ErrorKind::Interrupted));
                    }
                    SlotFault::OversizedFuturePq => {
                        // Deliberately violates `max_bytes` with a forged scheme-3 PQ header.
                        let mut big = vec![0u8; (LMSL_MAX_FRAME_BYTES as usize) + 16];
                        big[0..4].copy_from_slice(&LMSL_MAGIC);
                        big[4..6].copy_from_slice(&1u16.to_le_bytes());
                        big[6..8].copy_from_slice(&3u16.to_le_bytes());
                        big[8..10].copy_from_slice(&256u16.to_le_bytes());
                        big[10] = S::SlotB.code();
                        big[11] = 0b01;
                        big[12..16].copy_from_slice(&4096u32.to_le_bytes());
                        big[16..24].copy_from_slice(&99u64.to_le_bytes());
                        return Ok(Some(big));
                    }
                    SlotFault::OversizedValidSeq(seq) => {
                        let mut big = vec![0u8; (LMSL_MAX_FRAME_BYTES as usize) + 16];
                        big[0..4].copy_from_slice(&LMSL_MAGIC);
                        big[4..6].copy_from_slice(&1u16.to_le_bytes());
                        big[6..8].copy_from_slice(&1u16.to_le_bytes());
                        big[8..10].copy_from_slice(&(LMSL_HEADER_BYTES as u16).to_le_bytes());
                        big[10] = S::SlotB.code();
                        big[11] = 0b11;
                        big[12..16].copy_from_slice(&4096u32.to_le_bytes());
                        big[16..24].copy_from_slice(&seq.to_le_bytes());
                        return Ok(Some(big));
                    }
                }
            }
            self.inner.read_confined_slot(rel_key, max_bytes)
        }

        fn write_confined_slot_atomic(
            &self,
            rel_key: &ValidatedRelKey,
            bytes: &[u8],
        ) -> Result<(), StorageError> {
            self.inner.write_confined_slot_atomic(rel_key, bytes)
        }

        fn write_confined_slot_create_new(
            &self,
            rel_key: &ValidatedRelKey,
            bytes: &[u8],
        ) -> Result<(), StorageError> {
            if self
                .force_create_new_exists
                .load(std::sync::atomic::Ordering::SeqCst)
            {
                return Err(StorageError::AlreadyExists);
            }
            self.inner.write_confined_slot_create_new(rel_key, bytes)
        }

        fn delete_slot(&self, rel_key: &ValidatedRelKey) -> Result<(), StorageError> {
            self.deleted_order
                .lock()
                .expect("lock")
                .push(rel_key.as_str().to_string());
            self.inner.delete_slot(rel_key)
        }

        fn quarantine_corrupt(&self, rel_key: &ValidatedRelKey) {
            self.inner.quarantine_corrupt(rel_key);
        }

        fn sweep_orphan_temps(&self, rel_key: &ValidatedRelKey) -> Result<usize, StorageError> {
            self.inner.sweep_orphan_temps(rel_key)
        }
    }

    let rel = "spaces/adv_storage.lmnkl";
    let (fa, fb) = ("spaces/adv_storage.a.lmnkl", "spaces/adv_storage.b.lmnkl");
    let crc = 0x570A_1234;
    let bind =
        compute_space_binding_blake3(&TestAuthCrypto, "adv_bp", "s0", RootDomain::State, true);
    let exp = mk_exp(crc, bind);
    let pipe = mk_pipe(
        AdversarialSlotStore::new(),
        0x81,
        Box::new(mk_ring(0x11, Some(0x22))),
    );
    let st1 = make_state(crc, 1);
    let st2 = make_state(crc, 2);
    pipe.save(rel, bind, &st1).expect("save 1");
    pipe.save(rel, bind, &st2).expect("save 2");

    // 1. Oversized RawSlotStore ignoring max_bytes (forged future PQ scheme 3) fails closed as
    //    Corrupt(MalformedFrame) on SlotA (keeping newer healthy SlotB as DegradedCorruptPeer,
    //    NOT UnsupportedSealScheme(3)), and when both slots are oversized fails with MalformedFrame.
    pipe.raw_store().set_fault(fa, SlotFault::OversizedFuturePq);
    let (_, deg) = pipe
        .load_with_health(rel, exp)
        .expect("healthy B survives oversized corrupt A")
        .expect("some");
    assert!(matches!(
        deg,
        SlotHealth::DegradedCorruptPeer {
            active_slot: S::SlotB,
            corrupt_slot: S::SlotA,
            ..
        }
    ));
    pipe.raw_store().set_fault(fb, SlotFault::OversizedFuturePq);
    assert_eq!(
        pipe.load_with_health(rel, exp).unwrap_err(),
        SlotSealError::MalformedFrame
    );
    pipe.raw_store().clear_faults();

    // 2. Asymmetric (Valid, Acl), (Acl, Valid), (TransientIo, Acl), (Acl, TransientIo):
    //    always fails closed with SlotSealError::Acl, 0 quarantines, and healthy slot intact.
    for (fault_a, fault_b) in [
        (None, Some(SlotFault::Acl)),
        (Some(SlotFault::Acl), None),
        (Some(SlotFault::TransientIo), Some(SlotFault::Acl)),
        (Some(SlotFault::Acl), Some(SlotFault::TransientIo)),
    ] {
        pipe.raw_store().clear_faults();
        if let Some(f) = fault_a {
            pipe.raw_store().set_fault(fa, f);
        }
        if let Some(f) = fault_b {
            pipe.raw_store().set_fault(fb, f);
        }
        assert_eq!(
            pipe.load_with_health(rel, exp).unwrap_err(),
            SlotSealError::Acl(AclEnforceError::VerificationFailed)
        );
        assert_eq!(pipe.raw_store().inner.quarantined_count(), 0);
    }
    pipe.raw_store().clear_faults();
    let (reloaded, _) = pipe
        .load_with_health(rel, exp)
        .expect("healthy reload after ACL clears")
        .expect("present");
    assert_eq!(reloaded, st2);

    // 3. Import conflict (AlreadyExists) preserves existing slots byte-for-byte with 0 quarantines
    //    on pre-existing SlotA, pre-existing SlotB, AND TOCTOU create_new AlreadyExists race.
    let lease = pipe
        .export_sealed_capsule(
            HumanExportWitness::for_human_export(bind).expect("witness"),
            rel,
            exp,
        )
        .expect("export");
    let raw_a_before = rd(&pipe.raw_store().inner, fa);
    let raw_b_before = rd(&pipe.raw_store().inner, fb);
    assert_eq!(
        pipe.import_sealed_export(rel, lease.as_bytes(), exp)
            .unwrap_err(),
        SlotSealError::AlreadyExists
    );
    assert_eq!(rd(&pipe.raw_store().inner, fa), raw_a_before);
    assert_eq!(rd(&pipe.raw_store().inner, fb), raw_b_before);
    assert_eq!(pipe.raw_store().inner.quarantined_count(), 0);

    // TOCTOU create_new race on fresh logical target: probe sees Absent, create_new sees Exists.
    pipe.raw_store()
        .force_create_new_exists
        .store(true, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(
        pipe.import_sealed_export("spaces/raced_import.lmnkl", lease.as_bytes(), exp)
            .unwrap_err(),
        SlotSealError::AlreadyExists
    );
    pipe.raw_store()
        .force_create_new_exists
        .store(false, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(pipe.raw_store().inner.quarantined_count(), 0);

    // 4. persistent_release_space treats an oversized SlotB (even with header seq=99) as
    //    AbsentOrCorrupt and deletes SlotB strictly before healthy SlotA (seq=1).
    pipe.raw_store()
        .set_fault(fb, SlotFault::OversizedValidSeq(99));
    pipe.raw_store().deleted_order.lock().expect("lock").clear();
    pipe.persistent_release_space(rel).expect("release");
    let order = pipe.raw_store().deleted_order.lock().expect("lock").clone();
    let pos_b = order.iter().position(|k| k == fb).expect("slot B deleted");
    let pos_a = order.iter().position(|k| k == fa).expect("slot A deleted");
    assert!(
        pos_b < pos_a,
        "oversized slot B must be classified AbsentOrCorrupt and deleted before valid slot A: {order:?}"
    );
}
