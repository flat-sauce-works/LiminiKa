// name: substrate/interpretation/codec/src/seal/pipeline_tests.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unit tests for the 2-slot 64-state Per-File Slot Seal pipeline (`CELL-17` positive witness).

#![cfg(test)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::pipeline::*;
use super::*;
use crate::blueprint::RootDomain;
use crate::clock::{DecayUnitSec, WallClockSec};
use crate::encode_lmnkl_with_port;
use crate::framing::{
    AeadCipherPort, AeadScheme, CoreCryptoError, DigestPort, HashScheme, SigScheme,
    SignatureVerifierPort,
};
use crate::integrity_codec::IntegrityPolicy;
use crate::key_wrap::DekWrapPort;
use crate::path_policy::ValidatedRelKey;
use crate::ports::{
    AclEnforceError, CounterNonceSource, CryptoError, MemorySlotStore, RawSlotStore, SlotKek,
    SlotKeyRing, StorageError, ct_is_zero_32,
};
use crate::seal::frame::{seal_slot_bytes, unseal_slot_bytes};
use crate::seal::{
    LMSL_BUCKET_ALIGNMENT, LMSL_FORMAT_VERSION_V1, LMSL_MAGIC, LmslHeader, SlotRecoveryAction,
};
use crate::state_store::{
    DormantSpaceState, LMNKL_SCHEMA_VERSION, PersistenceMode, RUNTIME_TRACE_CAP,
    STATE_META_FLAG_EVER_CONFIDENTIAL, STATE_META_FLAG_LOCAL_ONLY, SpaceStateMeta,
    StateLoadExpectation, scrub_bytes,
};
use liminika_core::{BoundBank, TraceBank, compute_crc32_ieee};
use liminika_kernel::{KernelState, PhysicalBoundSpec};
use liminika_liminal::{BoundaryPulse, LogicalEpoch};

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
        if ct_is_zero_32(&k) {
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
        let tlen = scheme.tag_len();
        if tag_out.len() < tlen {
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
        if pk.len() != scheme.public_key_len() || ct_is_zero_32(arr) {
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

#[derive(Default)]
struct FaultStore {
    inner: MemorySlotStore,
    read_calls: AtomicUsize,
    writes: AtomicUsize,
    fail_on_write: AtomicUsize,
    slot_deletes: AtomicUsize,
    fail_on_delete: AtomicUsize,
    delete_log: Mutex<Vec<String>>,
    arm_panic: AtomicBool,
    acl_path: Option<&'static str>,
    acl_armed: AtomicBool,
    fail_slot_b_io: AtomicBool,
}

impl RawSlotStore for FaultStore {
    fn read_confined_slot(
        &self,
        rel_key: &ValidatedRelKey,
        max: u64,
    ) -> Result<Option<Vec<u8>>, StorageError> {
        let rel = rel_key.as_str();
        self.read_calls.fetch_add(1, Ordering::SeqCst);
        if self.arm_panic.load(Ordering::SeqCst) {
            panic!("intentional mock store panic to poison pipeline mutex");
        }
        if self.acl_armed.load(Ordering::SeqCst) && self.acl_path == Some(rel) {
            return Err(StorageError::Acl(AclEnforceError::VerificationFailed));
        }
        if self.fail_slot_b_io.load(Ordering::SeqCst) && rel.ends_with(".b.lmnkl") {
            return Err(StorageError::TransientIo(std::io::ErrorKind::WouldBlock));
        }
        self.inner.read_confined_slot(rel_key, max)
    }

    fn write_confined_slot_atomic(
        &self,
        rel_key: &ValidatedRelKey,
        bytes: &[u8],
    ) -> Result<(), StorageError> {
        let n = self.writes.fetch_add(1, Ordering::SeqCst) + 1;
        let target = self.fail_on_write.load(Ordering::SeqCst);
        if target != 0 && n == target {
            return Err(StorageError::TransientIo(std::io::ErrorKind::Interrupted));
        }
        self.inner.write_confined_slot_atomic(rel_key, bytes)
    }

    fn write_confined_slot_create_new(
        &self,
        rel_key: &ValidatedRelKey,
        bytes: &[u8],
    ) -> Result<(), StorageError> {
        self.inner.write_confined_slot_create_new(rel_key, bytes)
    }

    fn quarantine_corrupt(&self, rel_key: &ValidatedRelKey) {
        self.inner.quarantine_corrupt(rel_key);
    }

    fn delete_slot(&self, rel_key: &ValidatedRelKey) -> Result<(), StorageError> {
        let rel = rel_key.as_str();
        if !rel.ends_with(".corrupt") {
            let n = self.slot_deletes.fetch_add(1, Ordering::SeqCst) + 1;
            let fail_at = self.fail_on_delete.load(Ordering::SeqCst);
            if fail_at != 0 && n == fail_at {
                return Err(StorageError::TransientIo(std::io::ErrorKind::Interrupted));
            }
            self.delete_log.lock().unwrap().push(rel.to_string());
        }
        self.inner.delete_slot(rel_key)
    }

    fn sweep_orphan_temps(&self, rel_key: &ValidatedRelKey) -> Result<usize, StorageError> {
        self.inner.sweep_orphan_temps(rel_key)
    }
}

fn make_state(topo_crc: u32, epoch: u32, local_only: bool) -> DormantSpaceState {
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
            origin_flags: if local_only {
                STATE_META_FLAG_LOCAL_ONLY | STATE_META_FLAG_EVER_CONFIDENTIAL
            } else {
                0
            },
            last_seen_parent_epochs: [LogicalEpoch::ZERO; crate::blueprint::MAX_LAYER_PARENTS],
            bound_axis_count: crate::RUNTIME_BOUND_AXES as u8,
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

fn make_ring(p: u8, r: Option<u8>) -> Box<dyn DekWrapPort> {
    Box::new(mk_ring(p, r))
}

fn mk_ring(p: u8, r: Option<u8>) -> SlotKeyRing {
    SlotKeyRing::new(make_kek(p), r.map(make_kek)).unwrap()
}

fn hl(active_slot: SlotId, save_seq: u64) -> SlotHealth {
    SlotHealth::Healthy {
        active_slot,
        save_seq,
        used_recovery_only: false,
    }
}

fn deg(
    active_slot: SlotId,
    corrupt_slot: SlotId,
    save_seq: u64,
    used_recovery_only: bool,
) -> SlotHealth {
    SlotHealth::DegradedCorruptPeer {
        active_slot,
        corrupt_slot,
        save_seq,
        used_recovery_only,
    }
}

fn rc(slot: SlotId, save_seq: u64) -> SaveReceipt {
    SaveReceipt { slot, save_seq }
}

fn mk_pipe<S: RawSlotStore>(
    store: S,
    nonce: u64,
    keys: Box<dyn DekWrapPort>,
) -> SealedSlotPipeline<S, TestAuthCipher, CounterNonceSource> {
    SealedSlotPipeline::new(
        store,
        TestAuthCipher,
        CounterNonceSource::new(nonce),
        keys,
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
    )
}

fn mk_bind(bp: &str, name: &str) -> [u8; 32] {
    compute_space_binding_blake3(&TestAuthCipher, bp, name, RootDomain::State, true)
}

fn mk_exp(crc: u32, bind: [u8; 32]) -> StateLoadExpectation {
    StateLoadExpectation {
        topology_crc32: crc,
        space_binding_blake3: bind,
        is_local_only: true,
        parent_count: 0,
    }
}

fn rk(raw: &str) -> ValidatedRelKey {
    ValidatedRelKey::parse(raw).expect("valid test rel key")
}

fn rd(s: &impl RawSlotStore, rel: &str) -> Vec<u8> {
    s.read_confined_slot(&rk(rel), LMSL_MAX_FRAME_BYTES)
        .unwrap()
        .unwrap()
}

fn wr(s: &impl RawSlotStore, rel: &str, bytes: &[u8]) {
    s.write_confined_slot_atomic(&rk(rel), bytes).unwrap();
}

type Pipe<S> = SealedSlotPipeline<S, TestAuthCipher, CounterNonceSource>;
use SlotId as S;
use SlotRecoveryAction as RA;
const ACL_E: AclEnforceError = AclEnforceError::VerificationFailed;
const IO_INT: std::io::ErrorKind = std::io::ErrorKind::Interrupted;
const IO_WB: std::io::ErrorKind = std::io::ErrorKind::WouldBlock;

fn sv<St: RawSlotStore>(p: &Pipe<St>, r: &str, b: [u8; 32], st: &DormantSpaceState) -> SaveReceipt {
    p.save(r, b, st).unwrap()
}
fn ld<St: RawSlotStore>(
    p: &Pipe<St>,
    r: &str,
    e: StateLoadExpectation,
) -> (DormantSpaceState, SlotHealth) {
    p.load_with_health(r, e).unwrap().unwrap()
}
fn lde<St: RawSlotStore>(p: &Pipe<St>, r: &str, e: StateLoadExpectation) -> SlotSealError {
    p.load_with_health(r, e).unwrap_err()
}
fn uns_e(raw: &[u8], slot: S, bind: [u8; 32], min: u16, ring: &SlotKeyRing) -> SlotSealError {
    unseal_slot_bytes(raw, slot, bind, min, ring, &TestAuthCipher)
        .err()
        .unwrap()
}
fn del(s: &impl RawSlotStore, rel: &str) {
    s.delete_slot(&rk(rel)).unwrap();
}

#[test]
fn exhaustive_36_state_slot_matrix_and_unauthenticated_save_seq_rollback_defense() {
    #[derive(Clone, Copy)]
    enum PK {
        Absent,
        Valid,
        Corrupt,
        KeyUnwrap,
        Acl,
        Io,
    }
    const ALL: [PK; 6] = [
        PK::Absent,
        PK::Valid,
        PK::Corrupt,
        PK::KeyUnwrap,
        PK::Acl,
        PK::Io,
    ];

    let (s1, s2) = (make_state(0x1111, 1, true), make_state(0x1111, 2, true));
    let mk_p = |k: PK, seq: u64, st: &DormantSpaceState| match k {
        PK::Absent => SlotProbe::Absent,
        PK::Valid => SlotProbe::Valid(Box::new(LoadedSlot {
            state: st.clone(),
            save_seq: seq,
            used_recovery_only: false,
        })),
        PK::Corrupt => SlotProbe::Corrupt(SlotSealError::MalformedFrame),
        PK::KeyUnwrap => SlotProbe::KeyUnwrapFailed,
        PK::Acl => SlotProbe::Acl(ACL_E),
        PK::Io => SlotProbe::TransientIo(IO_INT),
    };

    let mut cells = 0usize;
    for a in ALL {
        for b in ALL {
            cells += 1;
            let res = resolve_slot_pair(mk_p(a, 10, &s1), mk_p(b, 11, &s2));
            match (a, b) {
                (PK::Acl, _) | (_, PK::Acl) => {
                    assert_eq!(res.unwrap_err(), SlotSealError::Acl(ACL_E))
                }
                (PK::Io, _) | (_, PK::Io) => {
                    assert_eq!(res.unwrap_err(), SlotSealError::TransientIo(IO_INT))
                }
                (PK::KeyUnwrap, _) | (_, PK::KeyUnwrap) => {
                    assert_eq!(res.unwrap_err(), SlotSealError::KeyUnwrapFailed)
                }
                (PK::Absent, PK::Absent) => assert!(res.unwrap().is_none()),
                (PK::Valid, PK::Absent) => {
                    assert_eq!(res.unwrap().unwrap().1, hl(S::SlotA, 10))
                }
                (PK::Absent, PK::Valid) | (PK::Valid, PK::Valid) => {
                    let (l, h) = res.unwrap().unwrap();
                    assert_eq!((l.save_seq, h), (11, hl(S::SlotB, 11)));
                }
                (PK::Valid, PK::Corrupt) => {
                    assert_eq!(res.unwrap().unwrap().1, deg(S::SlotA, S::SlotB, 10, false))
                }
                (PK::Corrupt, PK::Valid) => {
                    assert_eq!(res.unwrap().unwrap().1, deg(S::SlotB, S::SlotA, 11, false))
                }
                _ => assert_eq!(res.unwrap_err(), SlotSealError::MalformedFrame),
            }
        }
    }
    assert_eq!(cells, 36);
    let dup = resolve_slot_pair(mk_p(PK::Valid, 10, &s1), mk_p(PK::Valid, 10, &s2));
    assert_eq!(dup.unwrap_err(), SlotSealError::IntegrityUndefined);
    let diff_corrupt = resolve_slot_pair(
        SlotProbe::Corrupt(SlotSealError::MalformedFrame),
        SlotProbe::Corrupt(SlotSealError::SpaceBindingMismatch),
    );
    assert_eq!(diff_corrupt.unwrap_err(), SlotSealError::IntegrityUndefined);

    let pipe = mk_pipe(MemorySlotStore::new(), 1, make_ring(0x11, Some(0x22)));
    let bind = mk_bind("bp.lmnk", "confined_space");
    let exp = mk_exp(0x1111, bind);
    assert_eq!(sv(&pipe, "spaces/s.lmnkl", bind, &s1), rc(S::SlotA, 1));
    assert_eq!(sv(&pipe, "spaces/s.lmnkl", bind, &s2), rc(S::SlotB, 2));

    let mut b_bytes = rd(pipe.raw_store(), "spaces/s.b.lmnkl");
    b_bytes[16..24].copy_from_slice(&1u64.to_le_bytes());
    wr(pipe.raw_store(), "spaces/s.b.lmnkl", &b_bytes);
    assert_eq!(
        lde(&pipe, "spaces/s.lmnkl", exp),
        SlotSealError::KeyUnwrapFailed
    );
}

#[test]
fn crash_resumable_two_slot_kek_rotation_recovers_after_mid_write_fault() {
    let (old_r, new_r) = (mk_ring(0x51, Some(0x62)), mk_ring(0x73, Some(0x84)));
    let pipe = mk_pipe(FaultStore::default(), 500, make_ring(0x51, Some(0x62)));
    let bind = mk_bind("rot.lmnk", "s");
    let exp = mk_exp(0x4242, bind);
    let st = make_state(0x4242, 7, true);
    let (rel, fa, fb) = ("rot/s.lmnkl", "rot/s.a.lmnkl", "rot/s.b.lmnkl");
    sv(&pipe, rel, bind, &st);

    pipe.raw_store().fail_on_write.store(3, Ordering::SeqCst);
    let e1 = pipe.rotate_kek(rel, exp, &old_r, &new_r).unwrap_err();
    assert_eq!(e1, SlotSealError::TransientIo(IO_INT));
    pipe.raw_store().fail_on_write.store(0, Ordering::SeqCst);
    let r2 = pipe.rotate_kek(rel, exp, &old_r, &new_r).unwrap();
    assert_eq!(r2, rc(S::SlotB, 4));

    let (a_bytes, b_bytes) = (rd(pipe.raw_store(), fa), rd(pipe.raw_store(), fb));
    let fresh = MemorySlotStore::new();
    wr(&fresh, fa, &a_bytes);
    wr(&fresh, fb, &b_bytes);
    let new_pipe = mk_pipe(fresh, 900, make_ring(0x73, Some(0x84)));
    assert_eq!(ld(&new_pipe, rel, exp), (st, hl(S::SlotB, 4)));
}

#[test]
fn slot_seal_error_matrix_fires_every_monitored_variant_and_enforces_high_water_and_scheme() {
    let bind = mk_bind("m.lmnk", "s");
    let exp = mk_exp(0x5555, bind);
    let st = make_state(0x5555, 1, true);

    let eph = SealedSlotPipeline::new(
        MemorySlotStore::new(),
        TestAuthCipher,
        CounterNonceSource::new(1),
        make_ring(0x11, None),
        PersistenceMode::Ephemeral,
        IntegrityPolicy::RequireContentHash,
    );
    let e_eph = eph.save("s.lmnkl", bind, &st).unwrap_err();
    assert_eq!(e_eph, SlotSealError::EphemeralPersistDenied);
    assert_eq!(
        HumanExportWitness::for_human_export([0u8; 32]).unwrap_err(),
        SlotSealError::SpaceBindingMismatch
    );
    let hw = HumanExportWitness::for_human_export(bind).expect("witness");
    let e_rk = eph.export_sealed_capsule(hw, "s.lmnkl", exp).err().unwrap();
    assert_eq!(e_rk, SlotSealError::RecoveryKekRequired);

    let pipe = mk_pipe(MemorySlotStore::new(), 10, make_ring(0x11, Some(0x22)));
    assert!(matches!(
        pipe.save("bad.a.lmnkl", bind, &st),
        Err(SlotSealError::PathGuard(_))
    ));
    let mut wrong_hw_bind = bind;
    wrong_hw_bind[0] ^= 0x55;
    let wrong_hw = HumanExportWitness::for_human_export(wrong_hw_bind).expect("wrong hw");
    assert_eq!(
        pipe.export_sealed_capsule(wrong_hw, "missing.lmnkl", exp)
            .err()
            .unwrap(),
        SlotSealError::SpaceBindingMismatch
    );
    let hw2 = HumanExportWitness::for_human_export(bind).expect("witness 2");
    let e_nf = pipe.export_sealed_capsule(hw2, "missing.lmnkl", exp).err();
    assert_eq!(e_nf.unwrap(), SlotSealError::NotFound);

    assert_eq!(sv(&pipe, "x.lmnkl", bind, &st).save_seq, 1);
    let a_raw = rd(pipe.raw_store(), "x.a.lmnkl");

    let mut bad_ver = a_raw.clone();
    bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
    let ev = LmslHeader::decode(&bad_ver).unwrap_err();
    assert_eq!(ev, SlotSealError::UnsupportedFormatVersion(2));
    let mut bad_scheme = a_raw.clone();
    bad_scheme[6..8].copy_from_slice(&9u16.to_le_bytes());
    let es = LmslHeader::decode(&bad_scheme).unwrap_err();
    assert_eq!(es, SlotSealError::UnsupportedSealScheme(9));

    let ring = mk_ring(0x11, Some(0x22));
    for ext_scheme in [3u16, 0x8001u16] {
        let mut pq = vec![0u8; 2048 + LMSL_BUCKET_ALIGNMENT + 32];
        pq[0..4].copy_from_slice(&LMSL_MAGIC);
        pq[4..6].copy_from_slice(&LMSL_FORMAT_VERSION_V1.to_le_bytes());
        pq[6..8].copy_from_slice(&ext_scheme.to_le_bytes());
        pq[8..10].copy_from_slice(&2048u16.to_le_bytes());
        pq[12..16].copy_from_slice(&(LMSL_BUCKET_ALIGNMENT as u32).to_le_bytes());
        let e_ext = uns_e(&pq, S::SlotA, bind, 1, &ring);
        assert_eq!(e_ext, SlotSealError::UnsupportedSealScheme(ext_scheme));
    }
    let mut tamper_hb = a_raw.clone();
    tamper_hb[8] ^= 0x08;
    assert_eq!(
        uns_e(&tamper_hb, S::SlotA, bind, 1, &ring),
        SlotSealError::MalformedFrame
    );
    let mut tamper_tag = a_raw.clone();
    *tamper_tag.last_mut().unwrap() ^= 0x01;
    assert_eq!(
        uns_e(&tamper_tag, S::SlotA, bind, 1, &ring),
        SlotSealError::AuthenticationFailed
    );
    assert_eq!(
        SlotSealError::AuthenticationFailed.recovery_action(),
        SlotRecoveryAction::TamperOrCorrupt
    );
    let e_dg = uns_e(&a_raw, S::SlotA, bind, 2, &ring);
    assert_eq!(
        e_dg,
        SlotSealError::SealSchemeDowngrade {
            min_required: 2,
            found: 1
        }
    );
    let e_si = uns_e(&a_raw, S::SlotB, bind, 1, &ring);
    assert_eq!(
        e_si,
        SlotSealError::SlotIdMismatch {
            expected: 1,
            found: 0
        }
    );
    let mut wrong_bind = bind;
    wrong_bind[0] ^= 1;
    let e_sb = uns_e(&a_raw, S::SlotA, wrong_bind, 1, &ring);
    assert_eq!(e_sb, SlotSealError::SpaceBindingMismatch);

    sv(&pipe, "x.lmnkl", bind, &st);
    del(pipe.raw_store(), "x.b.lmnkl");
    let e_rb = lde(&pipe, "x.lmnkl", exp);
    assert_eq!(
        e_rb,
        SlotSealError::RollbackDetected {
            high_water: 2,
            observed: 1
        }
    );

    let inner = encode_lmnkl_with_port(&st, &TestAuthCipher, None).unwrap();
    let ns = CounterNonceSource::new(77);
    let max_env = seal_slot_bytes(
        &inner,
        S::SlotA,
        u64::MAX,
        bind,
        &ring,
        &TestAuthCipher,
        &ns,
    )
    .unwrap();
    let ovf_store = MemorySlotStore::new();
    wr(&ovf_store, "ovf.a.lmnkl", &max_env);
    let ovf_pipe = mk_pipe(ovf_store, 88, make_ring(0x11, Some(0x22)));
    let e_ovf = ovf_pipe.save("ovf.lmnkl", bind, &st).unwrap_err();
    assert_eq!(e_ovf, SlotSealError::SaveSeqOverflow);

    let ce: SlotSealError = CryptoError::RngFailed.into();
    assert!(ce == SlotSealError::Crypto(CryptoError::RngFailed) && !ce.to_string().is_empty());
    assert!(!format!("{pipe:?}").is_empty());
}

#[test]
fn persistent_release_deletes_older_slot_first_defeating_crash_resurrection_and_preserves_siblings()
{
    let pipe = mk_pipe(FaultStore::default(), 900, make_ring(0x61, Some(0x62)));
    let bind = mk_bind("crash.lmnk", "alpha");
    let exp = mk_exp(0x3333, bind);
    let rel = "spaces/alpha.lmnkl";
    for ep in 1..=5u32 {
        sv(&pipe, rel, bind, &make_state(0x3333, ep, true));
    }
    let keep1 = "spaces/.alpha_2.a.lmnkl.tmp.0.11111111";
    let keep2 = "spaces/.alpha_backup.a.lmnkl.tmp.0.22222222";
    wr(
        pipe.raw_store(),
        "spaces/.alpha.a.lmnkl.tmp.0.deadbeef",
        b"orphan-a",
    );
    wr(
        pipe.raw_store(),
        "spaces/.alpha.b.lmnkl.tmp.1.cafebabe",
        b"orphan-b",
    );
    wr(pipe.raw_store(), keep1, b"sibling-keep-1");
    wr(pipe.raw_store(), keep2, b"sibling-keep-2");

    pipe.raw_store().fail_on_delete.store(2, Ordering::SeqCst);
    let e_del = pipe.persistent_release_space(rel).unwrap_err();
    assert_eq!(e_del, SlotSealError::TransientIo(IO_INT));
    let log = pipe.raw_store().delete_log.lock().unwrap();
    assert_eq!(log.as_slice(), &["spaces/alpha.b.lmnkl".to_string()]);
    drop(log);
    let (reloaded, health) = ld(&pipe, rel, exp);
    assert_eq!(reloaded.meta.logical_epoch_id, LogicalEpoch::new(5));
    assert_eq!(health, hl(S::SlotA, 5));

    pipe.raw_store().fail_on_delete.store(0, Ordering::SeqCst);
    pipe.persistent_release_space(rel).unwrap();
    assert!(pipe.load_with_health(rel, exp).unwrap().is_none());
    let k1 = pipe.raw_store().read_confined_slot(&rk(keep1), 64).unwrap();
    let k2 = pipe.raw_store().read_confined_slot(&rk(keep2), 64).unwrap();
    assert_eq!(
        (k1, k2),
        (
            Some(b"sibling-keep-1".to_vec()),
            Some(b"sibling-keep-2".to_vec())
        )
    );
}

#[test]
fn rotate_kek_reads_each_slot_strictly_once_under_dual_key_probe() {
    let (old_r, new_r) = (mk_ring(0x11, Some(0x12)), mk_ring(0x21, Some(0x22)));
    let wrong_r = mk_ring(0x31, Some(0x32));
    let pipe = mk_pipe(FaultStore::default(), 777, make_ring(0x11, Some(0x12)));
    let bind = mk_bind("dual_read.lmnk", "alpha");
    let exp = mk_exp(0x4444, bind);
    let rel = "spaces/dual.lmnkl";
    sv(&pipe, rel, bind, &make_state(0x4444, 1, true));
    sv(&pipe, rel, bind, &make_state(0x4444, 2, true));

    pipe.raw_store().read_calls.store(0, Ordering::SeqCst);
    let rot = pipe.rotate_kek(rel, exp, &old_r, &new_r).unwrap();
    assert_eq!(rot.save_seq, 4);
    assert_eq!(pipe.raw_store().read_calls.load(Ordering::SeqCst), 2);

    let s_next = make_state(0x4444, 3, true);
    assert_eq!(
        pipe.save(rel, bind, &s_next).unwrap_err(),
        SlotSealError::KeyUnwrapFailed
    );

    pipe.replace_keys(mk_ring(0x21, Some(0x22))).unwrap();
    assert!(matches!(
        ld(&pipe, rel, exp).1,
        SlotHealth::Healthy { save_seq: 4, .. }
    ));
    assert_eq!(sv(&pipe, rel, bind, &s_next).save_seq, 5);

    wr(pipe.raw_store(), "spaces/corrupt.a.lmnkl", b"not-lmsl");
    let cases = [
        ("spaces/dual.a.lmnkl", &old_r, &wrong_r, 0u8),
        ("spaces/missing.a.lmnkl", &new_r, &old_r, 1),
        ("spaces/corrupt.a.lmnkl", &new_r, &old_r, 2),
    ];
    for (path, k1, k2, kind) in cases {
        pipe.raw_store().read_calls.store(0, Ordering::SeqCst);
        let p = pipe
            .probe_single_slot_dual_keys(&rk(path), S::SlotA, bind, k1, k2)
            .unwrap();
        assert_eq!(pipe.raw_store().read_calls.load(Ordering::SeqCst), 1);
        assert!(match kind {
            0 => matches!(p, SlotProbe::KeyUnwrapFailed),
            1 => matches!(p, SlotProbe::Absent),
            _ => matches!(p, SlotProbe::Corrupt(_)),
        });
    }
}

#[test]
fn poisoned_pipeline_fails_closed_without_panicking_via_mock_store() {
    let st = FaultStore {
        arm_panic: AtomicBool::new(true),
        ..Default::default()
    };
    let pipe = Arc::new(mk_pipe(st, 0x7500, make_ring(0x75, None)));
    let (rel, exp) = ("spaces/poison.lmnkl", mk_exp(0x1234, [0x75; 32]));
    let p2 = Arc::clone(&pipe);
    let res = std::thread::spawn(move || {
        let _ = p2.load_with_health(rel, exp);
    })
    .join();
    assert!(res.is_err());

    pipe.raw_store().arm_panic.store(false, Ordering::SeqCst);
    assert!(format!("{pipe:?}").contains("<poisoned>"));
    assert_eq!(lde(&pipe, rel, exp), SlotSealError::IntegrityUndefined);
    let e_sv = pipe.save(rel, [0x75; 32], &make_state(0x1234, 1, true));
    let e_rk = pipe.replace_keys(mk_ring(0x76, None));
    assert_eq!(
        (e_sv, e_rk),
        (
            Err(SlotSealError::IntegrityUndefined),
            Err(SlotSealError::IntegrityUndefined)
        )
    );
}

#[test]
fn acl_tamper_fails_closed_without_peer_fallback_and_classifies_tamper() {
    let bind = mk_bind("bp_acl", "s0");
    let exp = mk_exp(0x8888, bind);
    let rel = "spaces/acl_tamper.lmnkl";
    let store = FaultStore {
        acl_path: Some("spaces/acl_tamper.a.lmnkl"),
        ..Default::default()
    };
    let pipe = mk_pipe(store, 0x8800, make_ring(0x88, None));
    let sa = sv(&pipe, rel, bind, &make_state(0x8888, 1, true)).slot;
    let sb = sv(&pipe, rel, bind, &make_state(0x8888, 2, true)).slot;
    assert_eq!((sa, sb), (S::SlotA, S::SlotB));
    pipe.raw_store().acl_armed.store(true, Ordering::SeqCst);

    let err = lde(&pipe, rel, exp);
    assert_eq!(err, SlotSealError::Acl(ACL_E));
    assert_eq!(err.recovery_action(), RA::TamperOrCorrupt);
    assert_eq!(err.recovery_action().as_str(), "tamper_or_corrupt");

    let ex = || ImportSlotCheck::Exists;
    let acl = || ImportSlotCheck::Acl(ACL_E);
    let pg = || ImportSlotCheck::PathGuard(crate::path_policy::PathGuardError::EmptyPath);
    let wb = || ImportSlotCheck::TransientIo(IO_WB);
    // Full severity precedence: PathGuard > Acl > TransientIo > AlreadyExists.
    assert_eq!(
        resolve_import_slot_pair(pg(), acl()),
        Err(SlotSealError::PathGuard(
            crate::path_policy::PathGuardError::EmptyPath
        ))
    );
    assert_eq!(
        resolve_import_slot_pair(acl(), pg()),
        Err(SlotSealError::PathGuard(
            crate::path_policy::PathGuardError::EmptyPath
        ))
    );
    assert_eq!(
        resolve_import_slot_pair(acl(), wb()),
        Err(SlotSealError::Acl(ACL_E))
    );
    assert_eq!(
        resolve_import_slot_pair(wb(), acl()),
        Err(SlotSealError::Acl(ACL_E))
    );
    assert_eq!(
        resolve_import_slot_pair(ex(), acl()),
        Err(SlotSealError::Acl(ACL_E))
    );
    assert_eq!(
        resolve_import_slot_pair(acl(), ex()),
        Err(SlotSealError::Acl(ACL_E))
    );
    assert_eq!(
        resolve_import_slot_pair(ex(), wb()),
        Err(SlotSealError::TransientIo(IO_WB))
    );

    pipe.persistent_release_space(rel).unwrap();
    pipe.raw_store().acl_armed.store(false, Ordering::SeqCst);
    assert!(pipe.load_with_health(rel, exp).unwrap().is_none());
}

#[test]
fn persistent_release_fails_closed_on_transient_io_without_deleting_newer_slot() {
    let bind = mk_bind("bp_rel", "s0");
    let exp = mk_exp(0x9999, bind);
    let rel = "spaces/rel_io.lmnkl";
    let pipe = mk_pipe(FaultStore::default(), 0x9900, make_ring(0x99, None));
    sv(&pipe, rel, bind, &make_state(0x9999, 1, true));
    sv(&pipe, rel, bind, &make_state(0x9999, 2, true));

    pipe.raw_store()
        .fail_slot_b_io
        .store(true, Ordering::SeqCst);
    let err = pipe.persistent_release_space(rel).unwrap_err();
    assert_eq!(err, SlotSealError::TransientIo(IO_WB));
    pipe.raw_store()
        .fail_slot_b_io
        .store(false, Ordering::SeqCst);
    assert_eq!(ld(&pipe, rel, exp).1, hl(S::SlotB, 2));
}

#[test]
fn real_path_state_verification_failures_crypto_errors_and_rng_failed() {
    use crate::aead_seal::{SealCryptoReject, SealDek, wrap_dek_xchacha20};
    use crate::integrity_codec::{IntegrityError, seal_container_sections_with_port};
    use crate::ports::SigningKeyPort;
    use crate::state_store::{SpaceStateStore, StateStoreError, StateVerificationFailure};
    use liminika_core::{
        CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_SNAPSHOT, CONTAINER_PROFILE_STATE,
        SECTION_KIND_KERNEL_STATE, SectionInput, encode_container, required_container_len,
    };

    let bind = mk_bind("bp_svf", "s0");
    let exp = mk_exp(0x5151, bind);
    let rel = "spaces/svf.lmnkl";
    let slot_a = &rk("spaces/svf.a.lmnkl");
    let slot_b = &rk("spaces/svf.b.lmnkl");
    let ring = make_ring(0x51, None);
    let pipe = mk_pipe(FaultStore::default(), 0x5100, ring);
    let nonces = CounterNonceSource::new(0x51AA);
    let seal_raw = |inner: &[u8], slot: SlotId, seq: u64, b: [u8; 32], r: &dyn DekWrapPort| {
        seal_slot_bytes(inner, slot, seq, b, r, &TestAuthCipher, &nonces).expect("seal")
    };

    // 1. StateStoreError::PathGuard via real SealedSlotPipeline::load_state.
    assert!(matches!(
        pipe.load_state("../escape.lmnkl", exp),
        Err(StateStoreError::PathGuard(_))
    ));

    // 2. SlotSealError::IntegrityUndefined + StateVerificationFailure::SlotIntegrityUndefined
    //    via equal save_seq collision across Slot A and Slot B.
    let valid_inner = encode_lmnkl_with_port(&make_state(0x5151, 1, true), &TestAuthCipher, None)
        .expect("encode valid inner");
    let dup_ring = make_ring(0x51, None);
    let eq_a = seal_raw(&valid_inner, SlotId::SlotA, 5, bind, dup_ring.as_ref());
    let eq_b = seal_raw(&valid_inner, SlotId::SlotB, 5, bind, dup_ring.as_ref());
    pipe.raw_store()
        .write_confined_slot_atomic(slot_a, &eq_a)
        .unwrap();
    pipe.raw_store()
        .write_confined_slot_atomic(slot_b, &eq_b)
        .unwrap();
    assert_eq!(
        pipe.load_with_health(rel, exp).unwrap_err(),
        SlotSealError::IntegrityUndefined
    );
    assert_eq!(
        pipe.load_state(rel, exp).unwrap_err(),
        StateStoreError::VerificationFailed(StateVerificationFailure::SlotIntegrityUndefined)
    );
    pipe.raw_store().delete_slot(slot_b).unwrap();

    // 3. ContainerCorrupted: a structurally valid inner container with a non-zero outer
    //    `domain_tag` passes integrity under AllowUnsigned but is rejected by the state decoder.
    //    (Non-LMNK garbage is reported as IntegrityFailed because integrity parsing runs first.)
    let unsigned_pipe = SealedSlotPipeline::new(
        FaultStore::default(),
        TestAuthCipher,
        CounterNonceSource::new(0x5300),
        make_ring(0x51, None),
        PersistenceMode::Persistent,
        IntegrityPolicy::AllowUnsigned,
    );
    let dom_secs = [SectionInput {
        kind: SECTION_KIND_KERNEL_STATE,
        flags: 0,
        payload: &[0u8; 8],
    }];
    let mut bad_domain = vec![0u8; required_container_len(&dom_secs).unwrap()];
    let nd = encode_container(
        CONTAINER_PROFILE_STATE,
        CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT,
        0x5151,
        1,
        &dom_secs,
        &mut bad_domain,
    )
    .unwrap();
    bad_domain.truncate(nd);
    let corrupt_a = seal_raw(&bad_domain, SlotId::SlotA, 1, bind, dup_ring.as_ref());
    unsigned_pipe
        .raw_store()
        .write_confined_slot_atomic(slot_a, &corrupt_a)
        .unwrap();
    assert_eq!(
        unsigned_pipe.load_state(rel, exp).unwrap_err(),
        StateStoreError::VerificationFailed(StateVerificationFailure::ContainerCorrupted)
    );

    // 4. IntegrityFailed: require content hash on an unsigned/corrupted-hash inner container.
    let strict_pipe = SealedSlotPipeline::new(
        FaultStore::default(),
        TestAuthCipher,
        CounterNonceSource::new(0x5200),
        make_ring(0x51, None),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
    );
    let raw_secs = [SectionInput {
        kind: SECTION_KIND_KERNEL_STATE,
        flags: 0,
        payload: &[0u8; 8],
    }];
    let mut no_hash = vec![0u8; required_container_len(&raw_secs).unwrap()];
    let n = encode_container(
        CONTAINER_PROFILE_STATE,
        CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT,
        0x5151,
        0,
        &raw_secs,
        &mut no_hash,
    )
    .unwrap();
    no_hash.truncate(n);
    let no_hash_a = seal_raw(&no_hash, SlotId::SlotA, 1, bind, dup_ring.as_ref());
    strict_pipe
        .raw_store()
        .write_confined_slot_atomic(slot_a, &no_hash_a)
        .unwrap();
    assert_eq!(
        strict_pipe.load_state(rel, exp).unwrap_err(),
        StateStoreError::VerificationFailed(StateVerificationFailure::IntegrityFailed)
    );

    // 5. MissingLocalSnapshotFlags: inner container lacks CONTAINER_FLAG_LOCAL.
    let mut missing_flag = vec![0u8; required_container_len(&raw_secs).unwrap()];
    let n2 = encode_container(
        CONTAINER_PROFILE_STATE,
        CONTAINER_FLAG_SNAPSHOT,
        0x5151,
        0,
        &raw_secs,
        &mut missing_flag,
    )
    .unwrap();
    missing_flag.truncate(n2);
    let mf_a = seal_raw(&missing_flag, SlotId::SlotA, 1, bind, dup_ring.as_ref());
    unsigned_pipe
        .raw_store()
        .write_confined_slot_atomic(slot_a, &mf_a)
        .unwrap();
    assert_eq!(
        unsigned_pipe.load_state(rel, exp).unwrap_err(),
        StateStoreError::VerificationFailed(StateVerificationFailure::MissingLocalSnapshotFlags)
    );

    // 6. InvalidSectionPayload: truncated 0x0100 section inside inner container.
    let bad_sec_a = seal_raw(&no_hash, SlotId::SlotA, 1, bind, dup_ring.as_ref());
    unsigned_pipe
        .raw_store()
        .write_confined_slot_atomic(slot_a, &bad_sec_a)
        .unwrap();
    assert_eq!(
        unsigned_pipe.load_state(rel, exp).unwrap_err(),
        StateStoreError::VerificationFailed(StateVerificationFailure::InvalidSectionPayload)
    );

    // 7. UnsupportedSchema & ReservedBitsNonZero via valid inner container with mutated meta.
    let mut bad_schema = make_state(0x5151, 1, true);
    bad_schema.meta.schema_version = LMNKL_SCHEMA_VERSION + 7;
    let bad_schema_inner =
        encode_lmnkl_with_port(&bad_schema, &TestAuthCipher, None).expect("encode bad schema");
    let bs_a = seal_raw(&bad_schema_inner, SlotId::SlotA, 1, bind, dup_ring.as_ref());
    unsigned_pipe
        .raw_store()
        .write_confined_slot_atomic(slot_a, &bs_a)
        .unwrap();
    assert_eq!(
        unsigned_pipe.load_state(rel, exp).unwrap_err(),
        StateStoreError::VerificationFailed(StateVerificationFailure::UnsupportedSchema)
    );

    // Non-zero unused parent-epoch slot (expect.parent_count == 0) fails closed; the encoder
    // itself rejects reserved origin_flags, so exercise the load-side check.
    let mut bad_res = make_state(0x5151, 1, true);
    bad_res.meta.last_seen_parent_epochs[3] = LogicalEpoch::new(9);
    let bad_res_inner =
        encode_lmnkl_with_port(&bad_res, &TestAuthCipher, None).expect("encode bad reserved");
    let br_a = seal_raw(&bad_res_inner, SlotId::SlotA, 1, bind, dup_ring.as_ref());
    unsigned_pipe
        .raw_store()
        .write_confined_slot_atomic(slot_a, &br_a)
        .unwrap();
    assert_eq!(
        unsigned_pipe.load_state(rel, exp).unwrap_err(),
        StateStoreError::VerificationFailed(StateVerificationFailure::ReservedBitsNonZero)
    );

    // 8. TopologyCrcMismatch, SpaceBindingMismatch, ConfidentialDowngradeDenied, KeyUnwrapFailed.
    let good_a = seal_raw(&valid_inner, SlotId::SlotA, 1, bind, dup_ring.as_ref());
    pipe.raw_store()
        .write_confined_slot_atomic(slot_a, &good_a)
        .unwrap();
    assert_eq!(
        pipe.load_state(rel, mk_exp(0x9999, bind)).unwrap_err(),
        StateStoreError::VerificationFailed(StateVerificationFailure::TopologyCrcMismatch)
    );
    assert_eq!(
        pipe.load_state(rel, mk_exp(0x5151, [0xCCu8; 32]))
            .unwrap_err(),
        StateStoreError::VerificationFailed(StateVerificationFailure::SpaceBindingMismatch)
    );
    let mut non_local_exp = exp;
    non_local_exp.is_local_only = false;
    assert_eq!(
        pipe.load_state(rel, non_local_exp).unwrap_err(),
        StateStoreError::VerificationFailed(StateVerificationFailure::ConfidentialDowngradeDenied)
    );

    let wrong_kek_pipe = mk_pipe(FaultStore::default(), 0x5300, make_ring(0x77, None));
    wrong_kek_pipe
        .raw_store()
        .write_confined_slot_atomic(slot_a, &good_a)
        .unwrap();
    assert_eq!(
        wrong_kek_pipe.load_state(rel, exp).unwrap_err(),
        StateStoreError::VerificationFailed(StateVerificationFailure::KeyUnwrapFailed)
    );

    // 9. RollbackDetected: save seq 1 & 2, then replace active slot with stale seq 1 bytes.
    let rb_pipe = mk_pipe(FaultStore::default(), 0x5400, make_ring(0x54, None));
    sv(&rb_pipe, rel, bind, &make_state(0x5151, 1, true));
    let stale_a = rb_pipe
        .raw_store()
        .read_confined_slot(slot_a, 1_048_576)
        .unwrap()
        .unwrap();
    sv(&rb_pipe, rel, bind, &make_state(0x5151, 2, true));
    let _ = rb_pipe.load_state(rel, exp).expect("prime watermark=2");
    rb_pipe.raw_store().delete_slot(slot_b).unwrap();
    rb_pipe
        .raw_store()
        .write_confined_slot_atomic(slot_a, &stale_a)
        .unwrap();
    assert_eq!(
        rb_pipe.load_state(rel, exp).unwrap_err(),
        StateStoreError::VerificationFailed(StateVerificationFailure::RollbackDetected)
    );

    // 10. IntegrityError::RngFailed via SigningKeyPort returning CryptoError::RngFailed.
    struct RngFailSigner;
    impl SigningKeyPort for RngFailSigner {
        fn scheme(&self) -> SigScheme {
            SigScheme::Ed25519
        }
        fn verifying_key_bytes(&self) -> &[u8] {
            &[0x33u8; 32]
        }
        fn sign_message(&self, _msg: &[u8]) -> Result<Vec<u8>, CryptoError> {
            Err(CryptoError::RngFailed)
        }
    }
    assert_eq!(
        seal_container_sections_with_port(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT,
            0x5151,
            0,
            &raw_secs,
            &TestAuthCipher,
            Some(&RngFailSigner),
        )
        .unwrap_err(),
        IntegrityError::RngFailed
    );

    // 11. CryptoError::{InvalidNonce, AeadAuthFailed, MalformedPayload} via real wrap_dek_xchacha20.
    let kek = make_kek(0x61);
    let dek = SealDek::generate(&nonces).expect("dek");
    assert_eq!(
        wrap_dek_xchacha20(&kek, &TestAuthCipher, &[0u8; 24], b"aad", &dek).unwrap_err(),
        SealCryptoReject::Crypto(CryptoError::InvalidNonce)
    );
    struct AuthFailAead;
    impl AeadCipherPort for AuthFailAead {
        fn seal_in_place(
            &self,
            _: AeadScheme,
            _: &[u8],
            _: &[u8],
            _: &[u8],
            _: &mut [u8],
            _: &mut [u8],
        ) -> Result<usize, CoreCryptoError> {
            Err(CoreCryptoError::AuthenticationFailed)
        }
        fn open_in_place(
            &self,
            _: AeadScheme,
            _: &[u8],
            _: &[u8],
            _: &[u8],
            _: &mut [u8],
            _: &[u8],
        ) -> Result<(), CoreCryptoError> {
            Err(CoreCryptoError::AuthenticationFailed)
        }
    }
    assert_eq!(
        wrap_dek_xchacha20(&kek, &AuthFailAead, &[0x11u8; 24], b"aad", &dek).unwrap_err(),
        SealCryptoReject::Crypto(CryptoError::AeadAuthFailed)
    );
    struct ShortTagAead;
    impl AeadCipherPort for ShortTagAead {
        fn seal_in_place(
            &self,
            _: AeadScheme,
            _: &[u8],
            _: &[u8],
            _: &[u8],
            _: &mut [u8],
            _: &mut [u8],
        ) -> Result<usize, CoreCryptoError> {
            Ok(8)
        }
        fn open_in_place(
            &self,
            _: AeadScheme,
            _: &[u8],
            _: &[u8],
            _: &[u8],
            _: &mut [u8],
            _: &[u8],
        ) -> Result<(), CoreCryptoError> {
            Ok(())
        }
    }
    assert_eq!(
        wrap_dek_xchacha20(&kek, &ShortTagAead, &[0x11u8; 24], b"aad", &dek).unwrap_err(),
        SealCryptoReject::Crypto(CryptoError::MalformedPayload)
    );
}
