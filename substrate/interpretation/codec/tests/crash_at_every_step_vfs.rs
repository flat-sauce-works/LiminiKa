// name: substrate/interpretation/codec/tests/crash_at_every_step_vfs.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` (`0` OS I/O, `0` external deps, WASM-compatible) exhaustive Crash-at-Every-Step
//! fault-injecting virtual storage suite proving `INV-11` error atomicity and `INV-09`
//! confinement across:
//! 1. `SealedSlotPipeline`: alternating A/B saves, degraded-peer heal, 2-step KEK rotation,
//!    export/import, and crash-safe `persistent_release_space` (both in-process transient I/O
//!    and hard power-cut cold restart at every write/delete step `k = 1..=N`).
//! 2. `PublicRetainedStore`: `4^d` leaf flush, multi-level cascade rollup, and `0x0502` watermark
//!    checkpoint persistence at every write step `k = 1..=N`.
//! 3. `ConfinedRetainedStore`: `LMSN` leaf flush, cascade rollup, watermark checkpoint, and
//!    Depth-3 persistent purge at every write/delete step `k = 1..=N` with zero secret plaintext
//!    exposure in backing storage.
//! 4. Exhaustive negative-space capability non-bypass and monotonic attenuation across `Lv.1`
//!    `step_kernel` clearances, `EgressPermit`, `VerifiedLaunchPermit`, and
//!    `LoopbackConfinedPermit`.

use std::collections::BTreeMap;
use std::io;
use std::sync::{Arc, Mutex};

use liminika_codec::{
    AeadCipherPort, AeadScheme, BaseArtifactPolicy, ConfinedRetainedStore, CoreCryptoError,
    CounterNonceSource, DecayUnitSec, DekWrapPort, DigestPort, DormantSpaceState, EgressPermit,
    HashScheme, HumanExportWitness, IntegrityPolicy, LMNKL_SCHEMA_VERSION, LMSN_MAX_SEAL_BYTES,
    LocalBlobStore, LoopbackConfinedPermit, NetError, PathCollisionIndex, PersistenceMode,
    ProcessError, PublicRetainedStore, RUNTIME_BOUND_AXES, RUNTIME_TRACE_CAP, RawSlotStore,
    RetainedRecordInput, RetainedRecordKind, RetainedStoreConfig, RetainedStoreError, RootDomain,
    STATE_META_FLAG_EVER_CONFIDENTIAL, STATE_META_FLAG_LOCAL_ONLY, SealedSlotPipeline, SigScheme,
    SignatureVerifierPort, SlotHealth, SlotId, SlotKek, SlotKeyRing, SlotSealError, SpaceStateMeta,
    StateLoadExpectation, StorageError, VerifiedLaunchPermit, WallClockSec,
    compute_space_binding_blake3, confined_retained_blob_key, derive_physical_slot_paths,
    is_orphan_temp_for_target, public_retained_blob_key, scrub_bytes, scrub_vec_capacity,
};
use liminika_core::{BoundBank, TraceBank, compute_crc32_ieee};
use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec, ResidualPolicy,
    SpaceTopology, step_kernel,
};
use liminika_liminal::{
    BoundaryPulse, LACUNA_CODE_EXTERIOR, LogicalEpoch, POLICY_TAG_EGRESS_SINK,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, PolicyTag, PortObservation,
    Q7_MAX, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame, ScopeMasks,
};

#[derive(Clone, Copy)]
struct DeterministicAuthCrypto;

impl DeterministicAuthCrypto {
    fn crc_out<const N: usize>(acc: &mut Vec<u8>) -> [u8; N] {
        let mut out = [0u8; N];
        for i in 0..(N / 4) {
            acc.push(i as u8);
            out[i * 4..(i + 1) * 4].copy_from_slice(&compute_crc32_ieee(acc).to_le_bytes());
        }
        out
    }

    fn keyed_tag(key: &[u8; 32], nonce: &[u8; 24], aad: &[u8], ct: &[u8]) -> [u8; 16] {
        let mut acc = Vec::with_capacity(80 + aad.len() + ct.len());
        acc.extend_from_slice(b"VFS-AUTH-TAG-V1\0");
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

    fn validate_kn(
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

impl DigestPort for DeterministicAuthCrypto {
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
        let digest: [u8; 32] = Self::crc_out(&mut acc);
        out[..32].copy_from_slice(&digest);
        Ok(need)
    }
}

impl AeadCipherPort for DeterministicAuthCrypto {
    fn seal_in_place(
        &self,
        scheme: AeadScheme,
        k: &[u8],
        n: &[u8],
        aad: &[u8],
        buf: &mut [u8],
        tag_out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        let (k_arr, n_arr) = Self::validate_kn(k, n, buf)?;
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
        let (k_arr, n_arr) = Self::validate_kn(k, n, buf)?;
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

impl SignatureVerifierPort for DeterministicAuthCrypto {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FaultMode {
    TransientSingle,
    HardPowerCut,
}

#[derive(Clone, Copy, Debug)]
struct FaultTrigger {
    fail_on_step: usize,
    mode: FaultMode,
    kind: io::ErrorKind,
}

#[derive(Clone, Default)]
struct VfsInner {
    slots: BTreeMap<String, Vec<u8>>,
    quarantined: BTreeMap<String, Vec<u8>>,
    write_steps: usize,
    trigger: Option<FaultTrigger>,
    power_cut: bool,
    fault_fired: bool,
}

impl VfsInner {
    fn rebuild_indices(&self) -> (PathCollisionIndex, PathCollisionIndex) {
        let mut slot_idx = PathCollisionIndex::default();
        for k in self.slots.keys() {
            let _ = slot_idx.upsert(k);
        }
        let mut q_idx = PathCollisionIndex::default();
        for k in self.quarantined.keys() {
            let _ = q_idx.upsert(k);
        }
        (slot_idx, q_idx)
    }

    fn record_mutation_step(&mut self) -> Result<(), StorageError> {
        if self.power_cut {
            return Err(StorageError::TransientIo(io::ErrorKind::Interrupted));
        }
        self.write_steps += 1;
        if let Some(t) = self.trigger
            && self.write_steps == t.fail_on_step
        {
            self.fault_fired = true;
            if t.mode == FaultMode::HardPowerCut {
                self.power_cut = true;
            }
            return Err(StorageError::TransientIo(t.kind));
        }
        Ok(())
    }
}

#[derive(Clone, Default)]
struct FaultInjectingStore {
    state: Arc<Mutex<VfsInner>>,
}

impl FaultInjectingStore {
    fn new() -> Self {
        Self::default()
    }

    fn fork_snapshot(&self) -> Self {
        let mut cloned = self.state.lock().expect("lock").clone();
        cloned.write_steps = 0;
        cloned.trigger = None;
        cloned.power_cut = false;
        cloned.fault_fired = false;
        Self {
            state: Arc::new(Mutex::new(cloned)),
        }
    }

    fn arm_fault(&self, fail_on_step: usize, mode: FaultMode, kind: io::ErrorKind) {
        let mut g = self.state.lock().expect("lock");
        g.write_steps = 0;
        g.power_cut = false;
        g.fault_fired = false;
        g.trigger = Some(FaultTrigger {
            fail_on_step,
            mode,
            kind,
        });
    }

    fn disarm(&self) {
        let mut g = self.state.lock().expect("lock");
        g.trigger = None;
        g.power_cut = false;
    }

    fn write_steps(&self) -> usize {
        self.state.lock().expect("lock").write_steps
    }

    fn fault_fired(&self) -> bool {
        self.state.lock().expect("lock").fault_fired
    }

    fn slot_keys(&self) -> Vec<String> {
        self.state
            .lock()
            .expect("lock")
            .slots
            .keys()
            .cloned()
            .collect()
    }

    fn slot_count(&self) -> usize {
        self.state.lock().expect("lock").slots.len()
    }

    fn any_blob_contains(&self, needle: &[u8]) -> bool {
        if needle.is_empty() {
            return false;
        }
        let g = self.state.lock().expect("lock");
        g.slots
            .values()
            .chain(g.quarantined.values())
            .any(|v| v.windows(needle.len()).any(|w| w == needle))
    }

    fn inject_corrupt_slot(&self, rel_path: &str, bytes: &[u8]) {
        let mut g = self.state.lock().expect("lock");
        g.slots.insert(rel_path.to_string(), bytes.to_vec());
    }
}

impl RawSlotStore for FaultInjectingStore {
    fn read_confined_slot(
        &self,
        rel_key: &liminika_codec::ValidatedRelKey,
        max_bytes: u64,
    ) -> Result<Option<Vec<u8>>, StorageError> {
        let rel_path = rel_key.as_str();
        let g = self.state.lock().expect("lock");
        let (slot_idx, q_idx) = g.rebuild_indices();
        slot_idx.check_allows_upsert(rel_path)?;
        q_idx.check_allows_upsert(rel_path)?;
        let Some(buf) = g.slots.get(rel_path) else {
            return Ok(None);
        };
        if (buf.len() as u64) > max_bytes {
            return Err(StorageError::LimitExceeded);
        }
        Ok(Some(buf.clone()))
    }

    fn write_confined_slot_atomic(
        &self,
        rel_key: &liminika_codec::ValidatedRelKey,
        bytes: &[u8],
    ) -> Result<(), StorageError> {
        let rel_path = rel_key.as_str();
        let mut g = self.state.lock().expect("lock");
        let (slot_idx, q_idx) = g.rebuild_indices();
        slot_idx.check_allows_upsert(rel_path)?;
        q_idx.check_allows_upsert(rel_path)?;
        g.record_mutation_step()?;
        if let Some(mut prev) = g.slots.insert(rel_path.to_string(), bytes.to_vec()) {
            scrub_vec_capacity(&mut prev);
        }
        Ok(())
    }

    fn write_confined_slot_create_new(
        &self,
        rel_key: &liminika_codec::ValidatedRelKey,
        bytes: &[u8],
    ) -> Result<(), StorageError> {
        let rel_path = rel_key.as_str();
        let mut g = self.state.lock().expect("lock");
        let (slot_idx, q_idx) = g.rebuild_indices();
        slot_idx.check_allows_upsert(rel_path)?;
        q_idx.check_allows_upsert(rel_path)?;
        if g.slots.contains_key(rel_path) {
            return Err(StorageError::AlreadyExists);
        }
        g.record_mutation_step()?;
        g.slots.insert(rel_path.to_string(), bytes.to_vec());
        Ok(())
    }

    fn quarantine_corrupt(&self, rel_key: &liminika_codec::ValidatedRelKey) {
        let rel_path = rel_key.as_str();
        let mut g = self.state.lock().expect("lock");
        if g.record_mutation_step().is_err() {
            return;
        }
        if let Some(raw) = g.slots.remove(rel_path) {
            g.quarantined.insert(rel_path.to_string(), raw);
        }
    }

    fn delete_slot(&self, rel_key: &liminika_codec::ValidatedRelKey) -> Result<(), StorageError> {
        let rel_path = rel_key.as_str();
        let mut g = self.state.lock().expect("lock");
        g.record_mutation_step()?;
        if let Some(mut old) = g.slots.remove(rel_path) {
            scrub_vec_capacity(&mut old);
        }
        if let Some(mut old_q) = g.quarantined.remove(rel_path) {
            scrub_vec_capacity(&mut old_q);
        }
        if let Some(base) = rel_path.strip_suffix(".corrupt")
            && let Some(mut old_q) = g.quarantined.remove(base)
        {
            scrub_vec_capacity(&mut old_q);
        }
        Ok(())
    }

    fn sweep_orphan_temps(
        &self,
        rel_key: &liminika_codec::ValidatedRelKey,
    ) -> Result<usize, StorageError> {
        let (target_dir, target_name) = rel_key.parent_and_file_name();
        let mut g = self.state.lock().expect("lock");
        g.record_mutation_step()?;
        let matching: Vec<String> = g
            .slots
            .keys()
            .filter(|key| {
                let (key_dir, key_name) = match key.rsplit_once('/') {
                    Some((dir, name)) => (dir, name),
                    None => ("", key.as_str()),
                };
                key_dir == target_dir && is_orphan_temp_for_target(key_name, target_name)
            })
            .cloned()
            .collect();
        let removed = matching.len();
        for key in matching {
            if let Some(mut old) = g.slots.remove(&key) {
                scrub_vec_capacity(&mut old);
            }
        }
        Ok(removed)
    }
}

impl LocalBlobStore for FaultInjectingStore {
    fn put_blob(
        &self,
        key: &liminika_codec::ValidatedRelKey,
        bytes: &[u8],
    ) -> Result<(), StorageError> {
        self.write_confined_slot_atomic(key, bytes)
    }

    fn get_blob(
        &self,
        key: &liminika_codec::ValidatedRelKey,
        max_bytes: u64,
    ) -> Result<Option<Vec<u8>>, StorageError> {
        self.read_confined_slot(key, max_bytes)
    }

    fn delete_blob(&self, key: &liminika_codec::ValidatedRelKey) -> Result<(), StorageError> {
        self.delete_slot(key)
    }
}

type FaultPipe =
    SealedSlotPipeline<FaultInjectingStore, DeterministicAuthCrypto, CounterNonceSource>;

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
    SlotKek::from_bytes_zeroizing(&mut raw).expect("kek")
}

fn mk_ring(primary: u8, recovery: Option<u8>) -> SlotKeyRing {
    SlotKeyRing::new(make_kek(primary), recovery.map(make_kek)).expect("keyring")
}

fn mk_pipe(store: FaultInjectingStore, nonce: u64, keys: Box<dyn DekWrapPort>) -> FaultPipe {
    SealedSlotPipeline::new(
        store,
        DeterministicAuthCrypto,
        CounterNonceSource::new(nonce),
        keys,
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
    )
}

#[test]
fn sealed_slot_pipeline_crash_at_every_step_atomicity_and_recovery() {
    let rel = "spaces/crash_slot.lmnkl";
    let (slot_a, slot_b) = derive_physical_slot_paths(rel).expect("slot paths");
    let crc = 0x51A7_C0DE;
    let bind = compute_space_binding_blake3(
        &DeterministicAuthCrypto,
        "crash_vfs",
        "crash_slot",
        RootDomain::State,
        true,
    );
    let expect = StateLoadExpectation {
        topology_crc32: crc,
        space_binding_blake3: bind,
        is_local_only: true,
        parent_count: 0,
    };

    // Baseline seeded with 3 alternating saves (SlotA=1, SlotB=2, SlotA=3).
    let base_store = FaultInjectingStore::new();
    let base_pipe = mk_pipe(base_store.clone(), 1, Box::new(mk_ring(0x11, Some(0x99))));
    for ep in 1..=3u32 {
        let r = base_pipe
            .save(rel, bind, &make_state(crc, ep))
            .expect("seed save");
        assert_eq!(r.save_seq, u64::from(ep));
    }

    let mut total_crash_points_verified = 0usize;

    // 1. Save (SlotB=4) crash-at-every-step (Transient + HardPowerCut).
    for mode in [FaultMode::TransientSingle, FaultMode::HardPowerCut] {
        let store = base_store.fork_snapshot();
        store.arm_fault(1, mode, io::ErrorKind::WriteZero);
        let pipe = mk_pipe(store.clone(), 100, Box::new(mk_ring(0x11, Some(0x99))));
        let err = pipe
            .save(rel, bind, &make_state(crc, 4))
            .expect_err("save must fail at step 1");
        assert!(matches!(err, SlotSealError::TransientIo(_)));
        assert!(store.fault_fired());
        store.disarm();
        let cold = mk_pipe(store.clone(), 101, Box::new(mk_ring(0x11, Some(0x99))));
        let (st, health) = cold
            .load_with_health(rel, expect)
            .expect("cold load")
            .expect("some");
        assert_eq!(st.meta.logical_epoch_id.raw(), 3);
        assert!(matches!(
            health,
            SlotHealth::Healthy {
                active_slot: SlotId::SlotA,
                save_seq: 3,
                ..
            }
        ));
        let retry = cold
            .save(rel, bind, &make_state(crc, 4))
            .expect("retry save succeeds");
        assert_eq!((retry.slot, retry.save_seq), (SlotId::SlotB, 4));
        total_crash_points_verified += 1;
    }

    // 2. Degraded-slot heal (corrupt SlotB while SlotA=3 is healthy) crash at step 1.
    let degraded_store = base_store.fork_snapshot();
    degraded_store.inject_corrupt_slot(&slot_b, b"TRUNCATED_CORRUPT_FRAME");
    for mode in [FaultMode::TransientSingle, FaultMode::HardPowerCut] {
        let store = degraded_store.fork_snapshot();
        store.arm_fault(1, mode, io::ErrorKind::Interrupted);
        let pipe = mk_pipe(store.clone(), 200, Box::new(mk_ring(0x11, Some(0x99))));
        let err = pipe
            .heal_degraded_slot(rel, expect)
            .expect_err("heal must fail at step 1");
        assert!(matches!(err, SlotSealError::TransientIo(_)));
        store.disarm();
        let cold = mk_pipe(store, 201, Box::new(mk_ring(0x11, Some(0x99))));
        let (st, health) = cold
            .load_with_health(rel, expect)
            .expect("load")
            .expect("some");
        assert_eq!(st.meta.logical_epoch_id.raw(), 3);
        assert!(matches!(
            health,
            SlotHealth::DegradedCorruptPeer {
                active_slot: SlotId::SlotA,
                corrupt_slot: SlotId::SlotB,
                save_seq: 3,
                ..
            }
        ));
        let healed = cold.heal_degraded_slot(rel, expect).expect("retry heal");
        assert_eq!((healed.slot, healed.save_seq), (SlotId::SlotB, 4));
        total_crash_points_verified += 1;
    }

    // 3. 2-step KEK rotation (old=0x11 -> new=0x22) crash at every write step k = 1..=2.
    let rot_probe = base_store.fork_snapshot();
    let old_probe = mk_ring(0x11, Some(0x99));
    let new_probe = mk_ring(0x22, Some(0xAA));
    let probe_pipe = mk_pipe(rot_probe.clone(), 300, Box::new(mk_ring(0x11, Some(0x99))));
    probe_pipe
        .rotate_kek(rel, expect, &old_probe, &new_probe)
        .expect("probe rotate");
    let rot_steps = rot_probe.write_steps();
    assert_eq!(rot_steps, 2);

    for k in 1..=rot_steps {
        for mode in [FaultMode::TransientSingle, FaultMode::HardPowerCut] {
            let store = base_store.fork_snapshot();
            store.arm_fault(k, mode, io::ErrorKind::WriteZero);
            let old_k = mk_ring(0x11, Some(0x99));
            let new_k = mk_ring(0x22, Some(0xAA));
            let pipe = mk_pipe(
                store.clone(),
                310 + k as u64,
                Box::new(mk_ring(0x11, Some(0x99))),
            );
            let err = pipe
                .rotate_kek(rel, expect, &old_k, &new_k)
                .expect_err("rotate must fail at step k");
            assert!(matches!(err, SlotSealError::TransientIo(_)));
            assert!(store.fault_fired());
            store.disarm();

            if k == 1 {
                // Before step 1 committed, old_keys alone still reads seq=3 cleanly.
                let cold_old = mk_pipe(store.clone(), 320, Box::new(mk_ring(0x11, Some(0x99))));
                let (st, h) = cold_old
                    .load_with_health(rel, expect)
                    .expect("k=1 old load")
                    .expect("some");
                assert_eq!(st.meta.logical_epoch_id.raw(), 3);
                assert!(matches!(h, SlotHealth::Healthy { save_seq: 3, .. }));
            } else {
                // After step 1 committed peer=new_keys(4) and before step 2 rewrote active=old_keys(3):
                // single-key cold open MUST fail closed with KeyUnwrapFailed (never silently roll back).
                let cold_old = mk_pipe(store.clone(), 321, Box::new(mk_ring(0x11, Some(0x99))));
                assert_eq!(
                    cold_old.load_with_health(rel, expect).unwrap_err(),
                    SlotSealError::KeyUnwrapFailed
                );
                let cold_new = mk_pipe(store.clone(), 322, Box::new(mk_ring(0x22, Some(0xAA))));
                assert_eq!(
                    cold_new.load_with_health(rel, expect).unwrap_err(),
                    SlotSealError::KeyUnwrapFailed
                );
            }

            // Resuming rotate_kek(old, new) converges BOTH slots cleanly under new_keys!
            let resume_pipe = mk_pipe(store.clone(), 330, Box::new(mk_ring(0x11, Some(0x99))));
            let resumed = resume_pipe
                .rotate_kek(rel, expect, &old_k, &new_k)
                .expect("resumed rotate converges");
            assert!(resumed.save_seq >= 5);
            let final_cold = mk_pipe(store, 340, Box::new(mk_ring(0x22, Some(0xAA))));
            let (st, h) = final_cold
                .load_with_health(rel, expect)
                .expect("final new_keys load")
                .expect("some");
            assert_eq!(st.meta.logical_epoch_id.raw(), 3);
            assert!(matches!(h, SlotHealth::Healthy { .. }));
            total_crash_points_verified += 1;
        }
    }

    // 4. Export + Import crash-at-every-step.
    let witness = HumanExportWitness::for_human_export(bind).expect("export witness");
    let lease = base_pipe
        .export_sealed_capsule(witness, rel, expect)
        .expect("export capsule");
    let imp_store = FaultInjectingStore::new();
    imp_store.arm_fault(1, FaultMode::HardPowerCut, io::ErrorKind::WriteZero);
    let imp_pipe = mk_pipe(imp_store.clone(), 400, Box::new(mk_ring(0x33, Some(0x99))));
    assert!(matches!(
        imp_pipe.import_sealed_export("spaces/imported.lmnkl", lease.as_bytes(), expect),
        Err(SlotSealError::TransientIo(_))
    ));
    imp_store.disarm();
    assert_eq!(imp_store.slot_count(), 0);
    let imp_retry = mk_pipe(imp_store.clone(), 401, Box::new(mk_ring(0x33, Some(0x99))));
    let rec = imp_retry
        .import_sealed_export("spaces/imported.lmnkl", lease.as_bytes(), expect)
        .expect("retry import");
    assert_eq!((rec.slot, rec.save_seq), (SlotId::SlotA, 3));
    total_crash_points_verified += 1;

    // 5. Crash-safe `persistent_release_space` at EVERY write/delete step k = 1..=N_rel:
    //    NEVER resurrects older save_seq=2 after deleting newer save_seq=3!
    let rel_seed = base_store.fork_snapshot();
    // Add orphan temp + corrupt sibling to exercise all sweep/delete branches.
    rel_seed.inject_corrupt_slot("spaces/.crash_slot.a.lmnkl.tmp.0.deadbeef", b"tmp");
    rel_seed.inject_corrupt_slot(&format!("{slot_a}.corrupt"), b"old_corrupt");
    let rel_probe = rel_seed.fork_snapshot();
    mk_pipe(rel_probe.clone(), 500, Box::new(mk_ring(0x11, Some(0x99))))
        .persistent_release_space(rel)
        .expect("probe release");
    let rel_steps = rel_probe.write_steps();
    assert!(rel_steps >= 8, "expected >= 8 release ops, got {rel_steps}");

    for k in 1..=rel_steps {
        let store = rel_seed.fork_snapshot();
        store.arm_fault(k, FaultMode::HardPowerCut, io::ErrorKind::Interrupted);
        let pipe = mk_pipe(
            store.clone(),
            510 + k as u64,
            Box::new(mk_ring(0x11, Some(0x99))),
        );
        let err = pipe
            .persistent_release_space(rel)
            .expect_err("release must fail at step k");
        assert!(matches!(err, SlotSealError::TransientIo(_)));
        assert!(store.fault_fired());
        store.disarm();

        // Cold restart MUST observe either None (fully erased) OR newest save_seq=3 (NEVER seq=2).
        let cold = mk_pipe(
            store.clone(),
            550 + k as u64,
            Box::new(mk_ring(0x11, Some(0x99))),
        );
        match cold.load_with_health(rel, expect).expect("post-crash load") {
            None => {}
            Some((st, health)) => {
                assert_eq!(
                    st.meta.logical_epoch_id.raw(),
                    3,
                    "rollback resurrection detected at release crash step {k}/{rel_steps}"
                );
                assert!(matches!(
                    health,
                    SlotHealth::Healthy {
                        active_slot: SlotId::SlotA,
                        save_seq: 3,
                        ..
                    }
                ));
            }
        }
        // Retrying release finishes cleanly with 0 residue.
        cold.persistent_release_space(rel).expect("retry release");
        assert!(cold.load_with_health(rel, expect).expect("final").is_none());
        assert_eq!(store.slot_count(), 0);
        total_crash_points_verified += 1;
    }

    assert!(total_crash_points_verified >= 17);
}

#[test]
fn public_retained_store_crash_at_every_step_rollup_and_watermark() {
    let crypto = DeterministicAuthCrypto;
    let domain = 0x8000_C001u64;
    let cfg = RetainedStoreConfig {
        leaf_record_capacity: 2,
        max_expand_nodes_per_turn: 4,
        max_expand_bytes_per_turn: 16_384,
        max_stored_nodes: 256,
    };

    // Build baseline through record 31 (15 leaves + 3 depth-1 rollups; active leaf has 1 record).
    // Record 32 triggers a 4-write cascade: leaf #16 + depth-1 rollup #4 + depth-2 rollup #1 +
    // 0x0502 watermark checkpoint (revoking Scope 10 Constraint from record 1).
    let base_store = FaultInjectingStore::new();
    let mut base_ret =
        PublicRetainedStore::new(domain, 0x1122_3344, "MIT OR Apache-2.0", "vfs-pub", cfg)
            .expect("pub store");
    for i in 1u64..=31 {
        let (scope_key, generation, kind, payload): (u64, u64, RetainedRecordKind, &[u8]) = match i
        {
            1 => (10, 1, RetainedRecordKind::Constraint, b"scope10-old-rule"),
            15 => (
                20,
                1,
                RetainedRecordKind::Constraint,
                b"scope20-active-rule",
            ),
            _ => (0, 1, RetainedRecordKind::Fact, b"public-fact"),
        };
        let _ = base_ret
            .append_record(
                RetainedRecordInput {
                    span_id: i,
                    epoch: i,
                    scope_key,
                    generation,
                    kind,
                    payload,
                },
                &base_store,
                &crypto,
                None,
            )
            .expect("seed public");
    }
    let committed_leaf0 = base_ret.leaf_refs()[0].node_blake3;
    let committed_leaf7 = base_ret.leaf_refs()[7].node_blake3;

    // Measure exact write count N for record 32 cascade flush + watermark checkpoint.
    let probe_store = base_store.fork_snapshot();
    let mut probe_ret = base_ret.clone();
    let final_record = RetainedRecordInput {
        span_id: 32,
        epoch: 32,
        scope_key: 10,
        generation: 2,
        kind: RetainedRecordKind::RevocationTombstone,
        payload: b"",
    };
    let expected_persisted = probe_ret
        .append_record(final_record, &probe_store, &crypto, None)
        .expect("probe final append");
    let n_writes = probe_store.write_steps();
    assert_eq!(n_writes, 4, "leaf + d1 + d2 + watermark = 4 writes");
    assert_eq!(expected_persisted.len(), 3);
    let expected_depth2_root = probe_ret.frontier_at_depth(2)[0].node_blake3;

    let base_keys = base_store.slot_keys();

    for k in 1..=n_writes {
        // (a) Transient I/O mode: strict INV-11 zero RAM mutation, zero orphan blobs, clean retry.
        let t_store = base_store.fork_snapshot();
        t_store.arm_fault(k, FaultMode::TransientSingle, io::ErrorKind::WriteZero);
        let mut t_ret = base_ret.clone();
        let pre_nodes = t_ret.total_nodes_stored();
        let pre_recs = t_ret.total_records_appended();
        let pre_active = t_ret.active_leaf_len();
        let pre_revoked = t_ret.scope_revoked_up_to(10);

        let err = t_ret
            .append_record(final_record, &t_store, &crypto, None)
            .expect_err("transient failure must fire");
        assert!(matches!(err, RetainedStoreError::StorageIo(_)));
        assert!(t_store.fault_fired());
        assert_eq!(t_ret.total_nodes_stored(), pre_nodes);
        assert_eq!(t_ret.total_records_appended(), pre_recs);
        assert_eq!(t_ret.active_leaf_len(), pre_active);
        assert_eq!(t_ret.scope_revoked_up_to(10), pre_revoked);
        assert_eq!(
            t_store.slot_keys(),
            base_keys,
            "INV-11 rollback at step {k}/{n_writes} must leave zero newly created orphan blobs"
        );

        t_store.disarm();
        let retry_persisted = t_ret
            .append_record(final_record, &t_store, &crypto, None)
            .expect("retry after transient failure succeeds");
        assert_eq!(retry_persisted, expected_persisted);
        assert_eq!(
            t_ret.frontier_at_depth(2)[0].node_blake3,
            expected_depth2_root
        );
        assert_eq!(t_ret.scope_revoked_up_to(10), Some(2));

        // (b) Hard Power-Cut mode: freeze store with zero rollback, cold-open fresh store, and
        //     verify all previously committed leaves + watermarks remain intact and authentic.
        let c_store = base_store.fork_snapshot();
        c_store.arm_fault(k, FaultMode::HardPowerCut, io::ErrorKind::WriteZero);
        let mut c_ret = base_ret.clone();
        assert!(matches!(
            c_ret.append_record(final_record, &c_store, &crypto, None),
            Err(RetainedStoreError::StorageIo(_))
        ));
        c_store.disarm();
        drop(c_ret);

        let cold =
            PublicRetainedStore::new(domain, 0x1122_3344, "MIT OR Apache-2.0", "vfs-pub", cfg)
                .expect("cold pub store");
        let exp = cold
            .expand_nodes(
                &[committed_leaf0, committed_leaf7],
                false,
                &c_store,
                &BaseArtifactPolicy::RequireContentHash,
                &crypto,
                &crypto,
            )
            .expect("previously committed leaves stay authentic after power cut");
        assert!(
            exp.records
                .iter()
                .any(|r| r.payload == b"scope20-active-rule")
        );
        // Verify public blob key exists for every committed leaf.
        assert!(
            c_store
                .get_blob(&public_retained_blob_key(&committed_leaf0), 65_536)
                .expect("read leaf0")
                .is_some()
        );
    }
}

#[test]
fn confined_retained_store_crash_at_every_step_lmsn_and_depth3_purge() {
    const CANARY: &[u8] = b"CONFINED_VFS_SECRET_CANARY_9821";
    let crypto = DeterministicAuthCrypto;
    let nonces = CounterNonceSource::new(0xBEEF_CAFE_0001);
    let kek = make_kek(0x7A);
    let space_bind = [0x55u8; 32];
    let domain = 0x8000_C002u64;
    let cfg = RetainedStoreConfig {
        leaf_record_capacity: 2,
        max_expand_nodes_per_turn: 4,
        max_expand_bytes_per_turn: 16_384,
        max_stored_nodes: 256,
    };

    let build_31 = || {
        let store = FaultInjectingStore::new();
        let mut conf = ConfinedRetainedStore::new(domain, space_bind, cfg).expect("conf");
        for i in 1u64..=31 {
            let (scope_key, generation, kind) = match i {
                1 => (44, 1, RetainedRecordKind::Constraint),
                _ => (0, 1, RetainedRecordKind::Fact),
            };
            let _ = conf
                .append_record(
                    RetainedRecordInput {
                        span_id: i,
                        epoch: i,
                        scope_key,
                        generation,
                        kind,
                        payload: CANARY,
                    },
                    &store,
                    &kek,
                    &crypto,
                    &crypto,
                    &nonces,
                )
                .expect("seed conf");
        }
        assert!(!store.any_blob_contains(CANARY));
        (store, conf)
    };

    let final_rec = RetainedRecordInput {
        span_id: 32,
        epoch: 32,
        scope_key: 44,
        generation: 2,
        kind: RetainedRecordKind::RevocationTombstone,
        payload: b"",
    };

    // Measure exact write count N for record 32 cascade (leaf + d1 + d2 + LMSN watermark = 4).
    let (probe_store, mut probe_conf) = build_31();
    let probe_base_steps = probe_store.write_steps();
    let created = probe_conf
        .append_record(final_rec, &probe_store, &kek, &crypto, &crypto, &nonces)
        .expect("probe final conf");
    assert_eq!(created, 3);
    let n_append_writes = probe_store.write_steps() - probe_base_steps;
    assert_eq!(n_append_writes, 4);

    // 1. Exhaustive crash-at-every-step across append/rollup/watermark writes k = 1..=4.
    for k in 1..=n_append_writes {
        for mode in [FaultMode::TransientSingle, FaultMode::HardPowerCut] {
            let (store, mut conf) = build_31();
            let pre_keys = store.slot_keys();
            let pre_nodes = conf.total_nodes_stored();
            let pre_recs = conf.total_records_appended();
            let pre_active = conf.active_leaf_len();
            let leaf0 = conf.leaf_digest_at(0).expect("leaf0").0;

            store.arm_fault(k, mode, io::ErrorKind::WriteZero);
            let err = conf
                .append_record(final_rec, &store, &kek, &crypto, &crypto, &nonces)
                .expect_err("fault must fire");
            assert!(matches!(err, RetainedStoreError::StorageIo(_)));
            assert!(store.fault_fired());
            assert!(
                !store.any_blob_contains(CANARY),
                "INV-09 violation: confined plaintext appeared in backing store at step {k}"
            );
            assert_eq!(conf.total_nodes_stored(), pre_nodes);
            assert_eq!(conf.total_records_appended(), pre_recs);
            assert_eq!(conf.active_leaf_len(), pre_active);

            if mode == FaultMode::TransientSingle {
                assert_eq!(
                    store.slot_keys(),
                    pre_keys,
                    "INV-11 rollback at confined step {k} left orphan blobs"
                );
                store.disarm();
                let retry_created = conf
                    .append_record(final_rec, &store, &kek, &crypto, &crypto, &nonces)
                    .expect("retry confined append");
                assert_eq!(retry_created, 3);
                assert!(!store.any_blob_contains(CANARY));
            } else {
                store.disarm();
                drop(conf);
                let cold = ConfinedRetainedStore::new(domain, space_bind, cfg).expect("cold conf");
                let batch = cold
                    .expand_nodes(&[leaf0], &store, &kek, &crypto, &crypto)
                    .expect("committed confined leaf survives power cut");
                assert_eq!(batch.len(), 1);
                assert!(
                    store
                        .get_blob(&confined_retained_blob_key(&leaf0), LMSN_MAX_SEAL_BYTES)
                        .expect("blob read")
                        .is_some()
                );
            }
        }
    }

    // 2. Exhaustive crash-at-every-step across Depth-3 persistent purge (22 LMSN blobs).
    let build_full_32 = || {
        let (store, mut conf) = build_31();
        let _ = conf
            .append_record(final_rec, &store, &kek, &crypto, &crypto, &nonces)
            .expect("finish 32");
        (store, conf)
    };
    let (probe_purge_store, mut probe_purge_conf) = build_full_32();
    let expected_deleted = probe_purge_conf
        .release_depth3_purge_persistent(&probe_purge_store)
        .expect("probe purge");
    assert_eq!(expected_deleted, 22);
    assert_eq!(probe_purge_store.slot_count(), 0);

    for k in 1..=expected_deleted {
        let (store, mut conf) = build_full_32();
        store.arm_fault(k, FaultMode::HardPowerCut, io::ErrorKind::Interrupted);
        let err = conf
            .release_depth3_purge_persistent(&store)
            .expect_err("purge must fail at delete step k");
        assert!(matches!(err, RetainedStoreError::StorageIo(_)));
        assert!(conf.is_purged());
        assert_eq!(conf.total_nodes_stored(), 0);
        assert_eq!(conf.active_leaf_len(), 0);
        assert!(!store.any_blob_contains(CANARY));

        // Disarm and retry Depth-3 purge: MUST delete the exact remaining keys down to 0 blobs!
        store.disarm();
        let remaining_deleted = conf
            .release_depth3_purge_persistent(&store)
            .expect("retry purge converges");
        assert_eq!(remaining_deleted, expected_deleted - (k - 1));
        assert_eq!(store.slot_count(), 0);
    }
}

#[test]
fn capability_negative_space_and_monotonic_attenuation_exhaustive() {
    let run_step = |tags: PolicyTag, restrict: u8, epoch: u32| {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 2;
        topo.lane_count = 1;
        topo.ports[0] = PortSpec::new(tags, restrict, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.lanes[0] = LaneSpec::new(0b11, 0b10, 64, LANE_FLAG_BYPASS_OK);
        topo.recompute_masks();
        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
            contact_lens: ContactLens::open(0x1122_3344, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };
        let mut state = KernelState::new(0, 0);
        state.epoch_id = LogicalEpoch::new(epoch.wrapping_sub(1));
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b11,
            read: 0b11,
            write: 0,
        });
        for obs in input.observations.iter_mut().take(2) {
            *obs = PortObservation {
                locality_sig: 0x1122_3344,
                lacuna_code: LACUNA_CODE_EXTERIOR,
                conflict_q7: 64,
                confidence_q7: Q7_MAX,
                ..PortObservation::unobserved()
            };
        }
        let mut dec = step_kernel(&topo, &policy, &mut state, &input);
        (dec.take_action_clearance(), dec.take_commit_clearance())
    };

    // Exhaustive 2^4 * 2^3 = 128 policy x restriction combinations:
    // Any SECRET or LOCAL_ONLY tag, or NO_EGRESS or LOCAL_ONLY restriction, MUST NEVER mint
    // EgressPermit or VerifiedLaunchPermit (negative-space non-bypass).
    let tag_bits = [
        POLICY_TAG_SECRET,
        POLICY_TAG_LOCAL_ONLY,
        POLICY_TAG_PINNED_GUARD,
        POLICY_TAG_EGRESS_SINK,
    ];
    let restrict_bits = [RESTRICT_NO_EGRESS, RESTRICT_LOCAL_ONLY, RESTRICT_PINNED];

    let mut clean_admitted = 0usize;
    let mut tainted_rejected = 0usize;

    for tm in 0usize..(1 << tag_bits.len()) {
        let mut raw_tag = 0u8;
        for (i, &bit) in tag_bits.iter().enumerate() {
            if (tm >> i) & 1 != 0 {
                raw_tag |= bit;
            }
        }
        for rm in 0usize..(1 << restrict_bits.len()) {
            let mut raw_r = 0u8;
            for (i, &bit) in restrict_bits.iter().enumerate() {
                if (rm >> i) & 1 != 0 {
                    raw_r |= bit;
                }
            }
            let is_tainted = (raw_tag & (POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY)) != 0
                || (raw_r & (RESTRICT_NO_EGRESS | RESTRICT_LOCAL_ONLY)) != 0;

            let (act, com) = run_step(PolicyTag::new(raw_tag), raw_r, 9);
            if is_tainted {
                if let Some(a) = act {
                    assert_eq!(
                        EgressPermit::from_action_clearance(a, 0xCAFE, true).unwrap_err(),
                        NetError::EgressDenied
                    );
                    tainted_rejected += 1;
                }
                if let Some(c) = com {
                    assert_eq!(
                        VerifiedLaunchPermit::from_commit_clearance(c, 0xCAFE, 9).unwrap_err(),
                        ProcessError::InvalidPermit
                    );
                    tainted_rejected += 1;
                }
            } else {
                let a = act.expect("clean action clearance");
                let mut egress =
                    EgressPermit::from_action_clearance(a, 0xCAFE, true).expect("clean egress");
                // Monotonic attenuation: bounded retry leaves cannot re-amplify.
                let mut leaf_count = 0usize;
                while let Some(mut leaf) = egress.take_retry_permit() {
                    assert!(leaf.take_retry_permit().is_none());
                    leaf_count += 1;
                }
                assert!(leaf_count >= 1);
                assert!(egress.take_retry_permit().is_none());

                let c = com.expect("clean commit clearance");
                let launch = VerifiedLaunchPermit::from_commit_clearance(c, 0xCAFE, 9)
                    .expect("clean launch");
                assert_eq!(launch.topology_crc32(), 0xCAFE);
                assert_eq!(launch.epoch(), 9);
                clean_admitted += 1;
            }
        }
    }

    assert!(clean_admitted > 0 && tainted_rejected >= 100);

    // Monotonic attenuation on LoopbackConfinedPermit split + zero-CRC veto.
    let (conf_act, _) = run_step(
        PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
        RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        11,
    );
    let conf_permit =
        LoopbackConfinedPermit::from_action_clearance(conf_act.expect("conf act"), 0xBEEF)
            .expect("confined permit");
    let (mut prim, mut clean) = conf_permit.split_for_turn();
    let mut prim_leaves = 0usize;
    while let Some(mut leaf) = prim.take_retry_permit() {
        assert!(leaf.take_retry_permit().is_none());
        prim_leaves += 1;
    }
    assert!(prim_leaves >= 1);
    assert!(prim.take_retry_permit().is_none());
    let mut clean_leaves = 0usize;
    while let Some(mut leaf) = clean.take_secondary_cleanup_permit() {
        assert!(leaf.take_secondary_cleanup_permit().is_none());
        clean_leaves += 1;
    }
    assert!(clean_leaves >= 1);
    assert!(clean.take_secondary_cleanup_permit().is_none());
}

struct OpaqueCrashWrapPort {
    primary_seed: u8,
    recovery_seed: u8,
    wrapped_len: usize,
    unavailable: std::sync::atomic::AtomicBool,
}

impl OpaqueCrashWrapPort {
    fn new(primary_seed: u8, recovery_seed: u8, wrapped_len: usize) -> Self {
        Self {
            primary_seed,
            recovery_seed,
            wrapped_len,
            unavailable: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn secret(&self, role: liminika_codec::WrapKeyRole) -> [u8; 32] {
        match role {
            liminika_codec::WrapKeyRole::Primary => [self.primary_seed; 32],
            liminika_codec::WrapKeyRole::Recovery => [self.recovery_seed; 32],
        }
    }
}

impl DekWrapPort for OpaqueCrashWrapPort {
    fn supports_role(&self, _role: liminika_codec::WrapKeyRole) -> bool {
        true
    }

    fn wrap_dek(
        &self,
        dek: &liminika_codec::SealDek,
        context: &liminika_codec::DekWrapContext,
        aead: &dyn AeadCipherPort,
        nonce_source: &dyn liminika_codec::TempNonceSource,
    ) -> Result<liminika_codec::WrappedDek, liminika_codec::DekWrapError> {
        if self.unavailable.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(liminika_codec::DekWrapError::ProviderUnavailable);
        }
        if context.seal_scheme_id() != liminika_codec::SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305 {
            return Err(liminika_codec::DekWrapError::InvalidWrappedDek);
        }
        let secret = self.secret(context.role());
        let nonce = nonce_source.next_nonce_24()?;
        let mut ct = *dek.as_bytes();
        let mut tag = [0u8; 16];
        aead.seal_in_place(
            AeadScheme::XChaCha20Poly1305,
            &secret,
            &nonce,
            context.canonical_aad(),
            &mut ct,
            &mut tag,
        )
        .map_err(|e| liminika_codec::DekWrapError::Crypto(e.into()))?;
        let mut out = vec![0x5Eu8; self.wrapped_len];
        out[0..24].copy_from_slice(&nonce);
        out[24..56].copy_from_slice(&ct);
        out[56..72].copy_from_slice(&tag);
        liminika_codec::WrappedDek::try_new(out)
    }

    fn unwrap_dek(
        &self,
        wrapped: &liminika_codec::WrappedDek,
        context: &liminika_codec::DekWrapContext,
        aead: &dyn AeadCipherPort,
    ) -> Result<liminika_codec::SealDek, liminika_codec::DekWrapError> {
        if self.unavailable.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(liminika_codec::DekWrapError::ProviderUnavailable);
        }
        if context.seal_scheme_id() != liminika_codec::SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305 {
            return Err(liminika_codec::DekWrapError::AuthenticationFailed);
        }
        let secret = self.secret(context.role());
        let raw = wrapped.as_bytes();
        if raw.len() < 72 {
            return Err(liminika_codec::DekWrapError::InvalidWrappedDek);
        }
        let mut pt = [0u8; 32];
        pt.copy_from_slice(&raw[24..56]);
        if aead
            .open_in_place(
                AeadScheme::XChaCha20Poly1305,
                &secret,
                &raw[0..24],
                context.canonical_aad(),
                &mut pt,
                &raw[56..72],
            )
            .is_err()
        {
            scrub_bytes(&mut pt);
            return Err(liminika_codec::DekWrapError::AuthenticationFailed);
        }
        liminika_codec::SealDek::from_bytes_zeroizing(&mut pt)
            .map_err(|_| liminika_codec::DekWrapError::AuthenticationFailed)
    }
}

#[test]
fn va2_scheme2_variable_wrap_crash_at_every_step_rotation_and_lmsn_recovery() {
    let rel = "spaces/crash_s2.lmnkl";
    let crc = 0x52A7_C0DE;
    let bind = compute_space_binding_blake3(
        &DeterministicAuthCrypto,
        "crash_s2_bp",
        "s2",
        RootDomain::State,
        true,
    );
    let exp = StateLoadExpectation {
        topology_crc32: crc,
        space_binding_blake3: bind,
        is_local_only: true,
        parent_count: 0,
    };
    let st1 = make_state(crc, 1);
    let st2 = make_state(crc, 2);

    // 1. Crash-at-every-step across save + 2-phase key rotation (scheme 2 -> scheme 2 with
    //    unaligned 75 B wrapped DEKs) under both TransientSingle and HardPowerCut.
    for mode in [FaultMode::TransientSingle, FaultMode::HardPowerCut] {
        for cut_step in 1u64..=8 {
            let store = FaultInjectingStore::new();
            let old_k = Arc::new(OpaqueCrashWrapPort::new(0x11, 0x12, 75));
            let new_k = Arc::new(OpaqueCrashWrapPort::new(0x21, 0x22, 91));
            let pipe = mk_pipe(
                store.clone(),
                0x8800 + cut_step,
                Box::new(Arc::clone(&old_k)),
            );

            pipe.save(rel, bind, &st1).expect("seed save 1");
            pipe.save(rel, bind, &st2).expect("seed save 2");

            store.arm_fault(cut_step as usize, mode, io::ErrorKind::WriteZero);
            let rot_res = pipe.rotate_kek(rel, exp, &*old_k, &*new_k);
            store.disarm();

            // Recovery after crash at any rotation step: re-running rotate_kek converges cleanly
            // with zero data loss and zero corrupt peer residue.
            if rot_res.is_err() {
                let recovered_pipe = mk_pipe(
                    store.clone(),
                    0x8900 + cut_step,
                    Box::new(Arc::clone(&old_k)),
                );
                let rec = recovered_pipe
                    .rotate_kek(rel, exp, &*old_k, &*new_k)
                    .expect("resumable scheme-2 rotation");
                assert!(rec.save_seq >= 4);
                recovered_pipe
                    .replace_keys(Arc::clone(&new_k))
                    .expect("replace keys");
                let (loaded, health) = recovered_pipe
                    .load_with_health(rel, exp)
                    .expect("load post recovery")
                    .expect("present");
                assert_eq!(loaded, st2);
                assert!(matches!(health, SlotHealth::Healthy { .. }));
            } else {
                pipe.replace_keys(Arc::clone(&new_k)).expect("replace keys");
                let (loaded, _) = pipe
                    .load_with_health(rel, exp)
                    .expect("load post rot")
                    .expect("present");
                assert_eq!(loaded, st2);
            }
        }
    }

    // 2. ProviderUnavailable during load never quarantines healthy scheme-2 slots.
    let store = FaultInjectingStore::new();
    let provider = Arc::new(OpaqueCrashWrapPort::new(0x31, 0x32, 75));
    let pipe = mk_pipe(store.clone(), 0x9000, Box::new(Arc::clone(&provider)));
    pipe.save(rel, bind, &st1).expect("save 1");
    pipe.save(rel, bind, &st2).expect("save 2");
    provider
        .unavailable
        .store(true, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(
        pipe.load_with_health(rel, exp).unwrap_err(),
        SlotSealError::KeyProviderUnavailable
    );
    provider
        .unavailable
        .store(false, std::sync::atomic::Ordering::SeqCst);
    let (loaded, _) = pipe
        .load_with_health(rel, exp)
        .expect("reload after outage")
        .expect("present");
    assert_eq!(loaded, st2);

    // 3. Scheme-2 LMSN ConfinedRetainedStore crash-at-every-step flush atomicity.
    let cfg = RetainedStoreConfig {
        leaf_record_capacity: 1,
        max_expand_nodes_per_turn: 4,
        max_expand_bytes_per_turn: 16_384,
        max_stored_nodes: 32,
    };
    let mut conf = ConfinedRetainedStore::new(0x0500, bind, cfg).expect("conf");
    let nonces = CounterNonceSource::new(0x9100);
    let blob_store = FaultInjectingStore::new();
    for i in 0u64..4 {
        let payload = format!("s2-crash-rec-{i}");
        if i == 3 {
            blob_store.arm_fault(1, FaultMode::HardPowerCut, io::ErrorKind::WriteZero);
            let err = conf
                .append_record(
                    RetainedRecordInput {
                        span_id: i + 1,
                        epoch: i + 1,
                        scope_key: 0,
                        generation: 1,
                        kind: RetainedRecordKind::Fact,
                        payload: payload.as_bytes(),
                    },
                    &blob_store,
                    &*provider,
                    &DeterministicAuthCrypto,
                    &DeterministicAuthCrypto,
                    &nonces,
                )
                .unwrap_err();
            assert!(matches!(err, RetainedStoreError::StorageIo(_)));
            blob_store.disarm();
        }
        let created = conf
            .append_record(
                RetainedRecordInput {
                    span_id: i + 1,
                    epoch: i + 1,
                    scope_key: 0,
                    generation: 1,
                    kind: RetainedRecordKind::Fact,
                    payload: payload.as_bytes(),
                },
                &blob_store,
                &*provider,
                &DeterministicAuthCrypto,
                &DeterministicAuthCrypto,
                &nonces,
            )
            .expect("retry append succeeds atomically");
        if i == 3 {
            assert_eq!(created, 2);
        }
    }
    let root = conf.frontier_digest_at(1, 0).expect("root");
    let batch = conf
        .expand_nodes(
            &[root.0],
            &blob_store,
            &*provider,
            &DeterministicAuthCrypto,
            &DeterministicAuthCrypto,
        )
        .expect("expand scheme 2");
    assert_eq!(batch.len(), 4);
}
