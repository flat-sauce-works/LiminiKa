// name: substrate/interpretation/codec/tests/dek_wrap_port_contract.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Polymorphic `VA-1..VA-5` port-contract verification suite for [`DekWrapPort`] and
//! variable-length scheme-`2` (`LMSL` / `LMSR` / `LMSN`) self-framed envelope encryption.

use std::sync::atomic::{AtomicBool, Ordering};

use liminika_codec::{
    AeadCipherPort, AeadScheme, ConfinedRetainedSealInput, ConfinedRetainedStore, CoreCryptoError,
    CounterNonceSource, DecayUnitSec, DekWrapContext, DekWrapError, DekWrapPort, DigestPort,
    DormantSpaceState, HashScheme, HumanExportWitness, IntegrityPolicy, LMNKL_SCHEMA_VERSION,
    LMSL_HEADER_BYTES, LMSL_MAGIC, LMSN_HEADER_BYTES, LMSN_MAGIC, LMSR_HEADER_BYTES, LMSR_MAGIC,
    Level2ReplayPayload, LmslHeader, LmsnHeader, LmsrHeader, MAX_WRAPPED_DEK_BYTES,
    MemoryBlobStore, MemorySlotStore, PersistenceMode, RUNTIME_BOUND_AXES, RUNTIME_TRACE_CAP,
    RawSlotStore, RetainedRecordInput, RetainedRecordKind, RetainedRecordMeta, RetainedStoreConfig,
    RetainedStoreError, RootDomain, SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305,
    SEAL_SCHEME_XCHACHA20_POLY1305, STATE_META_FLAG_EVER_CONFIDENTIAL, STATE_META_FLAG_LOCAL_ONLY,
    SealDek, SealedSlotPipeline, ShadowTraceRecord, SigScheme, SignatureVerifierPort, SlotHealth,
    SlotId, SlotKek, SlotKeyRing, SlotQuarantineEligibility, SlotRecoveryAction, SlotSealError,
    SpaceStateMeta, StateLoadExpectation, TempNonceSource, TraceCodecError, ValidatedRelKey,
    WallClockSec, WrapKeyRole, WrappedDek, compute_opaque_payload_digest,
    compute_space_binding_blake3, derive_physical_slot_paths, load_level2_replay_blob, scrub_bytes,
    seal_confined_retained_node, seal_level2_replay_snapshot, seal_slot_bytes,
    store_level2_replay_blob, unseal_confined_retained_node, unseal_level2_replay_snapshot,
    unseal_slot_bytes,
};
use liminika_core::{BoundBank, TraceBank, compute_crc32_ieee};
use liminika_kernel::{KernelState, PhysicalBoundSpec};
use liminika_liminal::{BoundaryPulse, Lacuna, LogicalEpoch};

#[derive(Clone, Copy)]
struct DeterministicCrypto;

impl DeterministicCrypto {
    fn mix_out<const N: usize>(buf: &mut Vec<u8>) -> [u8; N] {
        let mut out = [0u8; N];
        for i in 0..(N / 4) {
            buf.push(i as u8);
            out[i * 4..(i + 1) * 4].copy_from_slice(&compute_crc32_ieee(buf).to_le_bytes());
        }
        out
    }

    fn keyed_tag(key: &[u8; 32], nonce: &[u8; 24], aad: &[u8], ct: &[u8]) -> [u8; 16] {
        let mut acc = Vec::with_capacity(80 + aad.len() + ct.len());
        acc.extend_from_slice(b"CONTRACT-AEAD-TAG\0");
        acc.extend_from_slice(key);
        acc.extend_from_slice(nonce);
        acc.extend_from_slice(&(aad.len() as u64).to_le_bytes());
        acc.extend_from_slice(aad);
        acc.extend_from_slice(&(ct.len() as u64).to_le_bytes());
        acc.extend_from_slice(ct);
        Self::mix_out(&mut acc)
    }

    fn keystream(key: &[u8; 32], nonce: &[u8; 24], data: &mut [u8]) {
        let mut seed = [0u8; 60];
        seed[0..32].copy_from_slice(key);
        seed[32..56].copy_from_slice(nonce);
        for (idx, chunk) in data.chunks_mut(4).enumerate() {
            seed[56..60].copy_from_slice(&(idx as u32).to_le_bytes());
            let mask = compute_crc32_ieee(&seed).to_le_bytes();
            for (b, m) in chunk.iter_mut().zip(mask.iter()) {
                *b ^= *m;
            }
        }
    }
}

impl DigestPort for DeterministicCrypto {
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
        let d: [u8; 32] = Self::mix_out(&mut acc);
        out[..32].copy_from_slice(&d);
        Ok(need)
    }
}

impl AeadCipherPort for DeterministicCrypto {
    fn seal_in_place(
        &self,
        scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buf: &mut [u8],
        tag_out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        let k: [u8; 32] = key.try_into().map_err(|_| CoreCryptoError::InvalidKey)?;
        let n: [u8; 24] = nonce
            .try_into()
            .map_err(|_| CoreCryptoError::InvalidNonce)?;
        if k == [0u8; 32] {
            return Err(CoreCryptoError::InvalidKey);
        }
        if n == [0u8; 24] {
            return Err(CoreCryptoError::InvalidNonce);
        }
        if tag_out.len() < scheme.tag_len() {
            return Err(CoreCryptoError::BufferTooSmall);
        }
        Self::keystream(&k, &n, buf);
        let tag = Self::keyed_tag(&k, &n, aad, buf);
        tag_out[..16].copy_from_slice(&tag);
        Ok(16)
    }

    fn open_in_place(
        &self,
        scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buf: &mut [u8],
        tag: &[u8],
    ) -> Result<(), CoreCryptoError> {
        let k: [u8; 32] = key.try_into().map_err(|_| CoreCryptoError::InvalidKey)?;
        let n: [u8; 24] = nonce
            .try_into()
            .map_err(|_| CoreCryptoError::InvalidNonce)?;
        if k == [0u8; 32] {
            return Err(CoreCryptoError::InvalidKey);
        }
        if n == [0u8; 24] {
            return Err(CoreCryptoError::InvalidNonce);
        }
        if tag.len() != scheme.tag_len() {
            return Err(CoreCryptoError::InvalidLength);
        }
        if Self::keyed_tag(&k, &n, aad, buf).as_slice() != tag {
            scrub_bytes(buf);
            return Err(CoreCryptoError::AuthenticationFailed);
        }
        Self::keystream(&k, &n, buf);
        Ok(())
    }
}

impl SignatureVerifierPort for DeterministicCrypto {
    fn validate_public_key(&self, scheme: SigScheme, pk: &[u8]) -> Result<(), CoreCryptoError> {
        if pk.len() != scheme.public_key_len() || pk.iter().all(|&b| b == 0) {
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

/// Non-exposed opaque envelope key-wrap provider producing arbitrary caller-configured wrapped
/// DEK byte lengths (`>= 52 B` up to `MAX_WRAPPED_DEK_BYTES = 4,048 B`), never exposing any raw
/// KEK material outside the port boundary.
struct OpaqueEnvelopeWrapPort {
    primary_secret: Option<[u8; 32]>,
    recovery_secret: Option<[u8; 32]>,
    wrapped_len: usize,
    unavailable: AtomicBool,
}

impl OpaqueEnvelopeWrapPort {
    fn new(primary: Option<u8>, recovery: Option<u8>, wrapped_len: usize) -> Self {
        assert!(
            (52..=MAX_WRAPPED_DEK_BYTES).contains(&wrapped_len),
            "test wrapped_len must fit 4 B header + 32 B ct + 16 B tag"
        );
        Self {
            primary_secret: primary.map(|b| [b; 32]),
            recovery_secret: recovery.map(|b| [b; 32]),
            wrapped_len,
            unavailable: AtomicBool::new(false),
        }
    }

    fn set_unavailable(&self, unavailable: bool) {
        self.unavailable.store(unavailable, Ordering::SeqCst);
    }

    fn role_secret(&self, role: WrapKeyRole) -> Option<&[u8; 32]> {
        match role {
            WrapKeyRole::Primary => self.primary_secret.as_ref(),
            WrapKeyRole::Recovery => self.recovery_secret.as_ref(),
        }
    }
}

impl DekWrapPort for OpaqueEnvelopeWrapPort {
    fn supports_role(&self, role: WrapKeyRole) -> bool {
        self.role_secret(role).is_some()
    }

    fn wrap_dek(
        &self,
        dek: &SealDek,
        context: &DekWrapContext,
        aead: &dyn AeadCipherPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<WrappedDek, DekWrapError> {
        if self.unavailable.load(Ordering::SeqCst) {
            return Err(DekWrapError::ProviderUnavailable);
        }
        if context.seal_scheme_id() != SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305 {
            return Err(DekWrapError::InvalidWrappedDek);
        }
        let secret = self
            .role_secret(context.role())
            .ok_or(DekWrapError::RoleUnavailable(context.role()))?;
        let nonce = nonce_source.next_nonce_24()?;
        if nonce == [0u8; 24] {
            return Err(DekWrapError::Crypto(liminika_codec::CryptoError::RngFailed));
        }
        // Wire inside opaque blob: [role: u8, tag_marker: u8, pad_len: u16, nonce: 24 B,
        // ct: 32 B, tag: 16 B, opaque_meta_bytes...]. Minimum 76 B? Keep compact:
        // [nonce_seed: 4 B (expanded to 24 B), ct: 32 B, tag: 16 B, opaque_filler...] -> min 52 B!
        let mut full_nonce = [0u8; 24];
        for i in 0..24 {
            full_nonce[i] = nonce[i % 4].wrapping_add(i as u8).max(1);
        }
        let mut ct = *dek.as_bytes();
        let mut tag = [0u8; 16];
        aead.seal_in_place(
            AeadScheme::XChaCha20Poly1305,
            secret,
            &full_nonce,
            context.canonical_aad(),
            &mut ct,
            &mut tag,
        )
        .map_err(|e| DekWrapError::Crypto(e.into()))?;
        let mut out = vec![0xA7u8; self.wrapped_len];
        out[0..4].copy_from_slice(&nonce[0..4]);
        out[4..36].copy_from_slice(&ct);
        out[36..52].copy_from_slice(&tag);
        WrappedDek::try_new(out)
    }

    fn unwrap_dek(
        &self,
        wrapped: &WrappedDek,
        context: &DekWrapContext,
        aead: &dyn AeadCipherPort,
    ) -> Result<SealDek, DekWrapError> {
        if self.unavailable.load(Ordering::SeqCst) {
            return Err(DekWrapError::ProviderUnavailable);
        }
        if context.seal_scheme_id() != SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305 {
            return Err(DekWrapError::AuthenticationFailed);
        }
        let secret = self
            .role_secret(context.role())
            .ok_or(DekWrapError::RoleUnavailable(context.role()))?;
        let raw = wrapped.as_bytes();
        if raw.len() < 52 {
            return Err(DekWrapError::InvalidWrappedDek);
        }
        let mut full_nonce = [0u8; 24];
        for i in 0..24 {
            full_nonce[i] = raw[i % 4].wrapping_add(i as u8).max(1);
        }
        let mut pt = [0u8; 32];
        pt.copy_from_slice(&raw[4..36]);
        let tag = &raw[36..52];
        if aead
            .open_in_place(
                AeadScheme::XChaCha20Poly1305,
                secret,
                &full_nonce,
                context.canonical_aad(),
                &mut pt,
                tag,
            )
            .is_err()
        {
            scrub_bytes(&mut pt);
            return Err(DekWrapError::AuthenticationFailed);
        }
        SealDek::from_bytes_zeroizing(&mut pt).map_err(|_| DekWrapError::AuthenticationFailed)
    }
}

fn make_kek(byte: u8) -> SlotKek {
    let mut raw = [byte; 32];
    SlotKek::from_bytes_zeroizing(&mut raw).expect("kek")
}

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
        bound_bank: BoundBank::new(bounds, [4_000, 4_000]).expect("bounds"),
    }
}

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
    let crypto = DeterministicCrypto;
    let nonces = CounterNonceSource::new(0x55AA_1000);
    let bind = compute_space_binding_blake3(&crypto, "contract_bp", "s0", RootDomain::State, true);
    let expect = StateLoadExpectation {
        topology_crc32: 0xC0DE_1234,
        space_binding_blake3: bind,
        is_local_only: true,
        parent_count: 0,
    };
    let rel = "spaces/contract.lmnkl";
    let (path_a, path_b) = derive_physical_slot_paths(rel).expect("slot paths");
    let key_a = ValidatedRelKey::parse(&path_a).expect("key a");
    let key_b = ValidatedRelKey::parse(&path_b).expect("key b");

    // 1. LMSL full lifecycle: save, load, heal, rotate, replace_keys, export/import, release.
    let pipe = SealedSlotPipeline::new(
        MemorySlotStore::new(),
        crypto,
        CounterNonceSource::new(0x55AA_2000),
        Box::new(make_initial()),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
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
        || SlotKeyRing::new(make_kek(0x11), Some(make_kek(0x12))).expect("ring 1"),
        || SlotKeyRing::new(make_kek(0x21), Some(make_kek(0x22))).expect("ring 2"),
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
        || SlotKeyRing::new(make_kek(0x51), Some(make_kek(0x52))).expect("s1"),
        || OpaqueEnvelopeWrapPort::new(Some(0x61), Some(0x62), 65),
        SEAL_SCHEME_XCHACHA20_POLY1305,
        SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305,
    );
    verify_dek_wrap_port_contract(
        || OpaqueEnvelopeWrapPort::new(Some(0x71), Some(0x72), 97),
        || SlotKeyRing::new(make_kek(0x81), Some(make_kek(0x82))).expect("s1"),
        SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305,
        SEAL_SCHEME_XCHACHA20_POLY1305,
    );
}

#[test]
fn va2_provider_outage_non_quarantine_future_pq_non_rollback_and_recovery_save_guard() {
    let crypto = DeterministicCrypto;
    let nonces = CounterNonceSource::new(0x7700);
    let bind = compute_space_binding_blake3(&crypto, "bp_outage", "s0", RootDomain::State, true);
    let expect = StateLoadExpectation {
        topology_crc32: 0x0000_7711,
        space_binding_blake3: bind,
        is_local_only: true,
        parent_count: 0,
    };
    let rel = "spaces/outage.lmnkl";
    let (path_a, path_b) = derive_physical_slot_paths(rel).expect("paths");
    let key_b = ValidatedRelKey::parse(&path_b).expect("key b");

    let provider = std::sync::Arc::new(OpaqueEnvelopeWrapPort::new(Some(0xA1), Some(0xA2), 65));
    let pipe = SealedSlotPipeline::new(
        MemorySlotStore::new(),
        crypto,
        CounterNonceSource::new(0x7710),
        Box::new(std::sync::Arc::clone(&provider)),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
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
    let orig = SlotKeyRing::new(make_kek(0xB1), Some(make_kek(0xB2))).expect("orig");
    pipe.replace_keys(orig).expect("install orig");
    pipe.save(rel, bind, &st1).expect("save orig");
    let mismatched_primary = SlotKeyRing::new(make_kek(0xB9), Some(make_kek(0xB2))).expect("mis");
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
    let crypto = DeterministicCrypto;
    let nonces = CounterNonceSource::new(0x9900);
    let bind = [0x6Bu8; 32];
    // 65 B opaque wrapped DEK -> non-zero padding bytes exist in header tail (7 B on single wrap,
    // 6 B on dual wrap).
    let port_s2 = OpaqueEnvelopeWrapPort::new(Some(0xC1), Some(0xC2), 65);
    let ring_s1 = SlotKeyRing::new(make_kek(0xC1), Some(make_kek(0xC2))).expect("s1");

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
