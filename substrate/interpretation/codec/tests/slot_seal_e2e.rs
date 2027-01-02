// name: substrate/interpretation/codec/tests/slot_seal_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Public-API integration tests for `SealedSlotPipeline`: key replacement with high-water
//! preservation, recovery-only KEK guards, semantic-rejection anti-rollback isolation, and
//! concurrent `Arc<SealedSlotPipeline>` serialization.

use std::sync::{Arc, Barrier};

use liminika_codec::{
    AeadCipherPort, AeadScheme, CoreCryptoError, CounterNonceSource, DecayUnitSec, DekWrapPort,
    DigestPort, DormantSpaceState, HashScheme, HumanExportWitness, IntegrityPolicy,
    KEYWRAP_FLAG_RECOVERY, KeyWrapEntry, LMNKL_SCHEMA_VERSION, LMSL_HEADER_BYTES,
    LMSL_MAX_FRAME_BYTES, LmslHeader, MemorySlotStore, PersistenceMode, RUNTIME_BOUND_AXES,
    RUNTIME_TRACE_CAP, RawSlotStore, RootDomain, STATE_META_FLAG_EVER_CONFIDENTIAL,
    STATE_META_FLAG_LOCAL_ONLY, SealedSlotPipeline, SigScheme, SignatureVerifierPort, SlotHealth,
    SlotId, SlotKek, SlotKeyRing, SlotRecoveryAction, SlotSealError, SpaceStateMeta,
    SpaceStateStore, StateIoError, StateLoadExpectation, WallClockSec,
    compute_space_binding_blake3, scrub_bytes, unseal_slot_bytes,
};
use liminika_core::{BoundBank, TraceBank, compute_crc32_ieee};
use liminika_kernel::{KernelState, PhysicalBoundSpec};
use liminika_liminal::{BoundaryPulse, LogicalEpoch};

use SlotId as S;
use SlotRecoveryAction as RA;

#[derive(Clone, Copy)]
struct TestAuthCipher;

impl TestAuthCipher {
    fn crc_out<const N: usize>(acc: &mut Vec<u8>) -> [u8; N] {
        let mut out = [0u8; N];
        for i in 0..(N / 4) {
            acc.push(i as u8);
            out[i * 4..(i + 1) * 4].copy_from_slice(&compute_crc32_ieee(acc).to_le_bytes());
        }
        out
    }

    fn keyed_tag(key: &[u8; 32], nonce: &[u8; 24], aad: &[u8], ct: &[u8]) -> [u8; 16] {
        let mut acc = Vec::with_capacity(78 + aad.len() + ct.len());
        acc.extend_from_slice(b"TEST-AUTH-TAG\0");
        acc.extend_from_slice(key);
        acc.extend_from_slice(nonce);
        acc.extend_from_slice(&(aad.len() as u64).to_le_bytes());
        acc.extend_from_slice(aad);
        acc.extend_from_slice(&(ct.len() as u64).to_le_bytes());
        acc.extend_from_slice(ct);
        Self::crc_out(&mut acc)
    }

    fn apply_keystream(key: &[u8; 32], nonce: &[u8; 24], buf: &mut [u8]) {
        let mut seed = [0u8; 60];
        seed[0..32].copy_from_slice(key);
        seed[32..56].copy_from_slice(nonce);
        for (idx, chunk) in buf.chunks_mut(4).enumerate() {
            seed[56..60].copy_from_slice(&(idx as u32).to_le_bytes());
            let mask = compute_crc32_ieee(&seed).to_le_bytes();
            for (b, m) in chunk.iter_mut().zip(mask.iter()) {
                *b ^= *m;
            }
        }
    }

    fn check_kn(
        key: &[u8],
        nonce: &[u8],
        buf: &mut [u8],
    ) -> Result<([u8; 32], [u8; 24]), CoreCryptoError> {
        let Ok(k) = <[u8; 32]>::try_from(key) else {
            scrub_bytes(buf);
            return Err(CoreCryptoError::InvalidKey);
        };
        let Ok(n) = <[u8; 24]>::try_from(nonce) else {
            scrub_bytes(buf);
            return Err(CoreCryptoError::InvalidNonce);
        };
        if k.iter().all(|&b| b == 0) {
            scrub_bytes(buf);
            return Err(CoreCryptoError::InvalidKey);
        }
        if n == [0u8; 24] {
            scrub_bytes(buf);
            return Err(CoreCryptoError::InvalidNonce);
        }
        Ok((k, n))
    }
}

impl DigestPort for TestAuthCipher {
    fn digest_chunks(
        &self,
        scheme: HashScheme,
        chunks: &[&[u8]],
        out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        let need = scheme.digest_len();
        if out.len() < need {
            return Err(CoreCryptoError::BufferTooSmall);
        }
        let mut acc = Vec::new();
        acc.extend_from_slice(&scheme.code_u16().to_le_bytes());
        for c in chunks {
            acc.extend_from_slice(&(c.len() as u64).to_le_bytes());
            acc.extend_from_slice(c);
        }
        let d: [u8; 32] = Self::crc_out(&mut acc);
        out[..32].copy_from_slice(&d);
        Ok(need)
    }
}

impl AeadCipherPort for TestAuthCipher {
    fn seal_in_place(
        &self,
        scheme: AeadScheme,
        k: &[u8],
        n: &[u8],
        aad: &[u8],
        buf: &mut [u8],
        tag_out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        let (k_arr, n_arr) = Self::check_kn(k, n, buf)?;
        if tag_out.len() < scheme.tag_len() {
            scrub_bytes(buf);
            return Err(CoreCryptoError::BufferTooSmall);
        }
        Self::apply_keystream(&k_arr, &n_arr, buf);
        let tag = Self::keyed_tag(&k_arr, &n_arr, aad, buf);
        tag_out[..16].copy_from_slice(&tag);
        Ok(16)
    }
    fn open_in_place(
        &self,
        scheme: AeadScheme,
        k: &[u8],
        n: &[u8],
        aad: &[u8],
        buf: &mut [u8],
        tag: &[u8],
    ) -> Result<(), CoreCryptoError> {
        let (k_arr, n_arr) = Self::check_kn(k, n, buf)?;
        if tag.len() != scheme.tag_len() {
            scrub_bytes(buf);
            return Err(CoreCryptoError::InvalidLength);
        }
        if Self::keyed_tag(&k_arr, &n_arr, aad, buf).as_slice() != tag {
            scrub_bytes(buf);
            return Err(CoreCryptoError::AuthenticationFailed);
        }
        Self::apply_keystream(&k_arr, &n_arr, buf);
        Ok(())
    }
}

impl SignatureVerifierPort for TestAuthCipher {
    fn validate_public_key(&self, scheme: SigScheme, pk: &[u8]) -> Result<(), CoreCryptoError> {
        let arr: &[u8; 32] = pk.try_into().map_err(|_| CoreCryptoError::InvalidKey)?;
        if pk.len() != scheme.public_key_len() || arr.iter().all(|&b| b == 0) {
            return Err(CoreCryptoError::InvalidKey);
        }
        Ok(())
    }
    fn verify_strict(
        &self,
        _: SigScheme,
        _: &[u8],
        _: &[u8],
        _: &[u8],
    ) -> Result<(), CoreCryptoError> {
        Err(CoreCryptoError::SignatureVerificationFailed)
    }
}

type Pipe<St> = SealedSlotPipeline<St, TestAuthCipher, CounterNonceSource>;

fn make_state(topo_crc: u32, epoch: u32) -> DormantSpaceState {
    let mut ks = KernelState::new(4_000, 0);
    ks.epoch_id = LogicalEpoch::new(epoch);
    let mut pulse = BoundaryPulse::zeroed();
    pulse.epoch_id = LogicalEpoch::new(epoch);
    let bounds = [
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(22_000, 2_000, 2, 16, 40),
    ];
    DormantSpaceState {
        meta: SpaceStateMeta {
            schema_version: LMNKL_SCHEMA_VERSION,
            logical_epoch_id: LogicalEpoch::new(epoch),
            last_active_unix_sec: WallClockSec::new(1_700_000_000 + u64::from(epoch)),
            decay_unit_sec: DecayUnitSec::new(60),
            topology_crc32: topo_crc,
            phase_window_bits: 0,
            origin_flags: STATE_META_FLAG_LOCAL_ONLY | STATE_META_FLAG_EVER_CONFIDENTIAL,
            last_seen_parent_epochs: [LogicalEpoch::ZERO; 4],
            bound_axis_count: RUNTIME_BOUND_AXES as u8,
            last_pulse: pulse,
        },
        kernel_state: ks,
        trace_bank: TraceBank::<RUNTIME_TRACE_CAP>::empty(),
        bound_bank: BoundBank::new(bounds, [4_000, 4_000]).unwrap(),
    }
}

fn make_kek(byte: u8) -> SlotKek {
    let mut raw = [byte; 32];
    let kek = SlotKek::from_bytes_zeroizing(&mut raw).unwrap();
    assert_eq!(raw, [0u8; 32]);
    kek
}

fn mk_ring(p: u8, r: Option<u8>) -> SlotKeyRing {
    SlotKeyRing::new(make_kek(p), r.map(make_kek)).unwrap()
}

fn mk_pipe<St: RawSlotStore>(store: St, nonce: u64, keys: Box<dyn DekWrapPort>) -> Pipe<St> {
    SealedSlotPipeline::new(
        store,
        TestAuthCipher,
        CounterNonceSource::new(nonce),
        keys,
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
    )
}

fn mk_exp(crc: u32, bind: [u8; 32]) -> StateLoadExpectation {
    StateLoadExpectation {
        topology_crc32: crc,
        space_binding_blake3: bind,
        is_local_only: true,
        parent_count: 0,
    }
}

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
        compute_space_binding_blake3(&TestAuthCipher, "bp_replace", "s0", RootDomain::State, true);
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
        &TestAuthCipher,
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
        &TestAuthCipher,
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
    let unsealed = unseal_slot_bytes(&a_bytes, S::SlotA, bind, 1, &ring, &TestAuthCipher);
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
        unseal_slot_bytes(&bad_payload, S::SlotB, bind, 1, &ring, &TestAuthCipher).err(),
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
        &TestAuthCipher,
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
    let unsealed = unseal_slot_bytes(&valid_frame, S::SlotA, bind, 1, &ring, &TestAuthCipher)
        .expect("unseal valid LMSL frame");
    let valid_inner = unsealed.inner_lmnk.clone();
    assert!(
        decode_lmnkl_for_space_with_port(
            &valid_inner,
            exp,
            &IntegrityPolicy::RequireContentHash,
            &TestAuthCipher,
            &TestAuthCipher,
        )
        .is_ok()
    );

    // 2. 0-byte truncation (both outer LMSL and inner LMNK).
    assert_eq!(
        unseal_slot_bytes(&[], S::SlotA, bind, 1, &ring, &TestAuthCipher)
            .err()
            .unwrap(),
        SlotSealError::MalformedFrame
    );
    assert!(matches!(
        decode_lmnkl_for_space_with_port(
            &[],
            exp,
            &IntegrityPolicy::RequireContentHash,
            &TestAuthCipher,
            &TestAuthCipher,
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
                &TestAuthCipher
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
            unseal_slot_bytes(&flipped, S::SlotA, bind, 1, &ring, &TestAuthCipher).is_err(),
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
                &TestAuthCipher,
                &TestAuthCipher,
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
        &TestAuthCipher,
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

    let raw = encode_lmnkl_with_port(&state, &TestAuthCipher, None).expect("encode inner");
    assert_eq!(
        decode_lmnkl_for_space_with_port(
            &raw,
            expect_public,
            &IntegrityPolicy::RequireContentHash,
            &TestAuthCipher,
            &TestAuthCipher,
        )
        .unwrap_err(),
        StateIoError::ConfidentialDowngradeDenied
    );
    let ok = decode_lmnkl_for_space_with_port(
        &raw,
        expect_local,
        &IntegrityPolicy::RequireContentHash,
        &TestAuthCipher,
        &TestAuthCipher,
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
