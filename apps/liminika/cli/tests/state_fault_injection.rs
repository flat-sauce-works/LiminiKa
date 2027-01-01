// name: apps/liminika/cli/tests/state_fault_injection.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! SQLite-style real-byte fault injection (Torn-Write, Silent Bitrot, 0-Byte Truncation, and
//! orphaned atomic-save `.tmp` power-loss recovery) for `.lmnkl` (`TestSealedStore`) and
//! `.lmnkp` (`pack_lmnk_to_lmnkp` / `verify_lmnkp_bytes_with_port`), plus full error-variant
//! boundary matrices for `IntegrityError`, `LmnkPackageError`, `SpecCompileError`, `StateIoError`,
//! and `PathGuardError::InvalidUtf8`.

#![forbid(unsafe_code)]

mod common;

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use liminika_core::{
    BoundBank, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_SNAPSHOT, CONTAINER_PROFILE_CACHE,
    CONTAINER_PROFILE_STATE, ContainerError, SECTION_KIND_KERNEL_STATE, SectionInput, TraceBank,
    encode_container, required_container_len,
};
use liminika_kernel::{
    KernelMode, KernelState, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_TEMPORAL,
    PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{
    BoundaryPulse, LogicalEpoch, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, PolicyTag,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, TagClause,
};
use liminika_platform_crypto::{
    AuditedCryptoProvider, OsNonceSource, SigningKeyPair, compute_blake3_bytes,
};
use liminika_platform_fs::validate_local_output_path;
use liminika_runtime::{
    DecayUnitSec, DormantSpaceState, HashScheme, IntegrityError, IntegrityPolicy,
    LMNKL_SCHEMA_VERSION, LmnkPackageBuilder, LmnkPackageError, LmnkPackageOwned, PathGuardError,
    PersistenceMode, RUNTIME_BOUND_AXES, RUNTIME_TRACE_CAP, RootDomain, STATE_META_FLAG_LOCAL_ONLY,
    SealedSlotPipeline, SlotId, SlotKek, SlotKeyRing, SlotSealError, SpaceStateMeta,
    SpaceStateStore, SpecCompileError, StateIoError, StateLoadExpectation, StateStoreError,
    Unclassified, WallClockSec, compile_lmnk_source_to_graph, compile_spec_to_blueprint,
    compute_space_binding_blake3, compute_topology_crc32, decode_lmnkl_for_space_with_port,
    default_runtime_bounds, default_runtime_residual, digest_to_hex, encode_lmnkl_with_port,
    unseal_slot_bytes, verify_container_integrity_with_port, verify_lmnkp_with_port,
};
use liminika_spec::parse_and_validate_lmnk;

use common::{
    TestSealedStore, load_lmnkp_from_path, load_verifying_key_raw_file, pack_lmnk_to_lmnkp,
    seal_container_sections,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(label: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "liminika_fault_{label}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn sample_topology() -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 2;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
        RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        PORT_ROLE_TEMPORAL,
    );
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn sample_dormant_state(topo_crc: u32, epoch: u32) -> DormantSpaceState {
    let mut kernel_state = KernelState::new(8_000, 0);
    kernel_state.epoch_id = LogicalEpoch::new(epoch);
    let bounds: [PhysicalBoundSpec; RUNTIME_BOUND_AXES] = default_runtime_bounds();
    let bound_bank = BoundBank::new(bounds, [8_000, 8_000]).unwrap();
    let mut pulse = BoundaryPulse::zeroed();
    pulse.epoch_id = LogicalEpoch::new(epoch);
    DormantSpaceState {
        meta: SpaceStateMeta {
            schema_version: LMNKL_SCHEMA_VERSION,
            origin_flags: STATE_META_FLAG_LOCAL_ONLY,
            logical_epoch_id: LogicalEpoch::new(epoch),
            last_active_unix_sec: WallClockSec::new(1_760_000_000 + u64::from(epoch)),
            decay_unit_sec: DecayUnitSec::new(60),
            topology_crc32: topo_crc,
            last_seen_parent_epochs: [
                LogicalEpoch::new(epoch),
                LogicalEpoch::ZERO,
                LogicalEpoch::ZERO,
                LogicalEpoch::ZERO,
            ],
            bound_axis_count: liminika_runtime::RUNTIME_BOUND_AXES as u8,
            phase_window_bits: 0,
            last_pulse: pulse,
        },
        kernel_state,
        trace_bank: TraceBank::<RUNTIME_TRACE_CAP>::empty(),
        bound_bank,
    }
}

#[derive(Debug, Default)]
struct StoreFaultHits {
    lmnkl_zero_trunc: usize,
    lmnkl_torn_write: usize,
    lmnkl_bitrot_all_bytes: usize,
    lmnkl_atomic_tmp_recovery: usize,
    lmnkp_zero_trunc: usize,
    lmnkp_torn_write: usize,
    lmnkp_bitrot_all_regions: usize,
}

impl StoreFaultHits {
    fn assert_lmnkl_all_hit(&self) -> Result<(), String> {
        for (name, count) in [
            ("lmnkl_zero_trunc", self.lmnkl_zero_trunc),
            ("lmnkl_torn_write", self.lmnkl_torn_write),
            ("lmnkl_bitrot_all_bytes", self.lmnkl_bitrot_all_bytes),
            ("lmnkl_atomic_tmp_recovery", self.lmnkl_atomic_tmp_recovery),
        ] {
            if count == 0 {
                return Err(format!("lmnkl Hit-Count Guard failed: `{name}` == 0"));
            }
        }
        Ok(())
    }

    fn assert_lmnkp_all_hit(&self) -> Result<(), String> {
        for (name, count) in [
            ("lmnkp_zero_trunc", self.lmnkp_zero_trunc),
            ("lmnkp_torn_write", self.lmnkp_torn_write),
            ("lmnkp_bitrot_all_regions", self.lmnkp_bitrot_all_regions),
        ] {
            if count == 0 {
                return Err(format!("lmnkp Hit-Count Guard failed: `{name}` == 0"));
            }
        }
        Ok(())
    }
}

#[test]
fn lmnkl_state_store_torn_write_bitrot_and_atomic_rollback_recovery() {
    let dir = fresh_temp_dir("lmnkl");
    let mut seed_31 = [0x31u8; 32];
    let kp = SigningKeyPair::from_seed_zeroizing(&mut seed_31).expect("non-zero seed");
    let vk = kp.verifying_key();
    let policy = IntegrityPolicy::RequireSignature(vk);
    let topo = sample_topology();
    let topo_crc = compute_topology_crc32(&topo);
    let state = sample_dormant_state(topo_crc, 42);

    let bind = compute_space_binding_blake3(
        &AuditedCryptoProvider::new(),
        "fault.lmnk",
        "space_a",
        RootDomain::State,
        true,
    );
    let expect = StateLoadExpectation {
        topology_crc32: topo_crc,
        space_binding_blake3: bind,
        is_local_only: true,
        parent_count: 1,
    };
    let store = TestSealedStore::new(dir.clone(), PersistenceMode::Persistent, policy.clone())
        .with_signing_key(kp);
    let rel = "state/space_a.lmnkl";
    store
        .save_state(rel, bind, &state)
        .expect("save healthy epoch 42");
    let loaded = store
        .load_state(rel, expect)
        .expect("reload healthy epoch 42")
        .expect("state present");
    assert_eq!(loaded.meta.logical_epoch_id, LogicalEpoch::new(42));

    let mut hits = StoreFaultHits::default();

    // 1. Simulated power loss mid-atomic-save: orphaned partial `.tmp.*` sibling must NOT corrupt
    //    the already-committed healthy `.a.lmnkl` state.
    let target_file = dir.join("state").join("space_a.a.lmnkl");
    let orphan_tmp = dir.join("state").join("space_a.a.lmnkl.tmp.99999");
    fs::write(&orphan_tmp, b"PARTIAL_TORN_WRITE_BYTES").expect("write orphan tmp");
    let recovered = store
        .load_state(rel, expect)
        .expect("healthy target must survive sibling orphan tmp")
        .expect("state present");
    assert_eq!(recovered.meta.logical_epoch_id, LogicalEpoch::new(42));
    hits.lmnkl_atomic_tmp_recovery += 1;

    // Read raw sealed XChaCha20-Poly1305 `.a.lmnkl` bytes for exhaustive byte-level fault injection.
    let valid_frame = fs::read(&target_file).expect("read committed .a.lmnkl");
    let mut p_raw = [0xA1u8; 32];
    let mut r_raw = [0xB2u8; 32];
    let ring = SlotKeyRing::new(
        SlotKek::from_bytes_zeroizing(&mut p_raw).unwrap(),
        Some(SlotKek::from_bytes_zeroizing(&mut r_raw).unwrap()),
    )
    .unwrap();
    let unsealed = unseal_slot_bytes(
        &valid_frame,
        SlotId::SlotA,
        bind,
        1,
        &ring,
        &AuditedCryptoProvider::new(),
    )
    .expect("unseal valid LMSL frame");
    let valid_inner = unsealed.inner_lmnk.clone();
    assert!(
        decode_lmnkl_for_space_with_port(
            &valid_inner,
            expect,
            &policy,
            &AuditedCryptoProvider,
            &AuditedCryptoProvider,
        )
        .is_ok()
    );

    // 2. 0-byte truncation (both outer LMSL and inner LMNK).
    assert_eq!(
        unseal_slot_bytes(
            &[],
            SlotId::SlotA,
            bind,
            1,
            &ring,
            &AuditedCryptoProvider::new()
        )
        .err()
        .unwrap(),
        SlotSealError::MalformedFrame
    );
    assert!(matches!(
        decode_lmnkl_for_space_with_port(
            &[],
            expect,
            &policy,
            &AuditedCryptoProvider,
            &AuditedCryptoProvider,
        ),
        Err(StateIoError::Integrity(IntegrityError::Container(
            ContainerError::BufferTooSmall
        )))
    ));
    assert!(matches!(
        StateIoError::from(ContainerError::BufferTooSmall),
        StateIoError::Container(ContainerError::BufferTooSmall)
    ));
    hits.lmnkl_zero_trunc += 1;

    // 3. Torn-Write across outer LMSL (header, KeyWrap[2], bucket, tag) and inner LMNK.
    let step = (valid_frame.len() / 64).max(1);
    let mut cut = 1usize;
    while cut < valid_frame.len() {
        assert!(
            unseal_slot_bytes(
                &valid_frame[..cut],
                SlotId::SlotA,
                bind,
                1,
                &ring,
                &AuditedCryptoProvider::new()
            )
            .is_err(),
            "LMSL torn-write cut at {cut}/{} must fail closed",
            valid_frame.len()
        );
        hits.lmnkl_torn_write += 1;
        cut += step;
    }

    // 4. Silent Bitrot across EVERY byte position of the outer XChaCha20-Poly1305 LMSL frame
    //    (all 224B header + KeyWrap[2] + 4096B ciphertext + 16B Poly1305 tag) AND every byte of
    //    the inner LMNK container.
    for off in 0..valid_frame.len() {
        let mut flipped = valid_frame.clone();
        flipped[off] ^= 1u8 << ((off % 8) as u8);
        assert!(
            unseal_slot_bytes(
                &flipped,
                SlotId::SlotA,
                bind,
                1,
                &ring,
                &AuditedCryptoProvider::new()
            )
            .is_err(),
            "1-bit bitrot at LMSL offset {off}/{} must be rejected",
            valid_frame.len()
        );
        hits.lmnkl_bitrot_all_bytes += 1;
    }
    for off in 0..valid_inner.len() {
        let mut flipped = valid_inner.clone();
        flipped[off] ^= 1u8 << ((off % 8) as u8);
        assert!(
            decode_lmnkl_for_space_with_port(
                &flipped,
                expect,
                &policy,
                &AuditedCryptoProvider,
                &AuditedCryptoProvider,
            )
            .is_err(),
            "1-bit bitrot at inner LMNK offset {off}/{} must be rejected",
            valid_inner.len()
        );
        hits.lmnkl_bitrot_all_bytes += 1;
    }

    // 5. Non-zero outer `domain_tag` and wrong `profile_kind` on inner `.lmnkl` fail closed.
    let bad_ts_lmnkl = seal_container_sections(
        CONTAINER_PROFILE_STATE,
        CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT,
        topo_crc,
        1_760_000_000,
        &[],
        None,
    )
    .expect("seal non-zero domain_tag .lmnkl");
    assert_eq!(
        decode_lmnkl_for_space_with_port(
            &bad_ts_lmnkl,
            expect,
            &IntegrityPolicy::RequireContentHash,
            &AuditedCryptoProvider,
            &AuditedCryptoProvider,
        ),
        Err(StateIoError::Container(ContainerError::Corrupted))
    );
    let bad_prof_lmnkl = seal_container_sections(
        CONTAINER_PROFILE_CACHE,
        CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT,
        topo_crc,
        0,
        &[],
        None,
    )
    .expect("seal wrong-profile .lmnkl");
    assert_eq!(
        decode_lmnkl_for_space_with_port(
            &bad_prof_lmnkl,
            expect,
            &IntegrityPolicy::RequireContentHash,
            &AuditedCryptoProvider,
            &AuditedCryptoProvider,
        ),
        Err(StateIoError::Container(ContainerError::Corrupted))
    );

    // 6. Disk-level corrupt write into `.a.lmnkl` fails closed through `TestSealedStore::load_state`.
    let mut disk_corrupt = valid_frame;
    disk_corrupt[240] ^= 0x01; // ciphertext byte inside 4 KiB bucket
    fs::write(&target_file, &disk_corrupt).expect("write corrupt disk state");
    let err = store
        .load_state(rel, expect)
        .expect_err("corrupt .a.lmnkl on disk must fail closed");
    assert!(matches!(err, StateStoreError::VerificationFailed(_)));

    hits.assert_lmnkl_all_hit()
        .expect("lmnkl fault Hit-Count Guard");
    assert!(StoreFaultHits::default().assert_lmnkl_all_hit().is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn lmnkp_package_torn_write_bitrot_and_truncation_fail_closed() {
    let dir = fresh_temp_dir("lmnkp");
    let res_payload = b"immutable-calibration-blob-v1";
    let res_path = dir.join("calib.bin");
    fs::write(&res_path, res_payload).expect("write resource");
    let res_hex = digest_to_hex(&compute_blake3_bytes(res_payload));

    let spec_src = format!(
        "lmnk 1.0\n\
         resource calib {{\n    path = \"calib.bin\"\n    blake3 = \"{res_hex}\"\n}}\n\
         space root {{\n    role = anchor\n    sig_hint = 0x10203040\n    uses = calib\n}}\n"
    );
    let mut seed_55 = [0x55u8; 32];
    let kp = SigningKeyPair::from_seed_zeroizing(&mut seed_55).expect("non-zero seed");
    let vk = kp.verifying_key();
    let policy = IntegrityPolicy::RequireSignature(vk);

    let pkg = pack_lmnk_to_lmnkp(&spec_src, Some(&dir), true, HashScheme::Blake3, Some(&kp))
        .expect("pack signed .lmnkp");
    assert!(
        verify_lmnkp_with_port(
            pkg.clone(),
            &policy,
            &AuditedCryptoProvider,
            &AuditedCryptoProvider,
        )
        .is_ok()
    );

    let mut hits = StoreFaultHits::default();

    // 1. 0-byte truncation.
    assert!(
        verify_lmnkp_with_port(
            Vec::new(),
            &policy,
            &AuditedCryptoProvider,
            &AuditedCryptoProvider,
        )
        .is_err()
    );
    hits.lmnkp_zero_trunc += 1;

    // 2. Torn-Write across LFH, payloads, CDH, and EOCD.
    let step = (pkg.len() / 64).max(1);
    let mut cut = 1usize;
    while cut < pkg.len() {
        assert!(
            verify_lmnkp_with_port(
                pkg[..cut].to_vec(),
                &policy,
                &AuditedCryptoProvider,
                &AuditedCryptoProvider,
            )
            .is_err(),
            ".lmnkp torn-write cut at {cut}/{} must fail closed",
            pkg.len()
        );
        hits.lmnkp_torn_write += 1;
        cut += step;
    }

    // 3. Silent Bitrot across EVERY SINGLE BYTE of the signed `.lmnkp` package (LFH, extra TLV,
    //    payloads, CDH including `version_made_by`, EOCD, and Ed25519 signature).
    for off in 0..pkg.len() {
        let mut flipped = pkg.clone();
        flipped[off] ^= 1u8 << ((off % 8) as u8);
        assert!(
            verify_lmnkp_with_port(
                flipped,
                &policy,
                &AuditedCryptoProvider,
                &AuditedCryptoProvider,
            )
            .is_err(),
            ".lmnkp 1-bit flip at offset {off}/{} must fail closed",
            pkg.len()
        );
        hits.lmnkp_bitrot_all_regions += 1;
    }

    hits.assert_lmnkp_all_hit()
        .expect("lmnkp fault Hit-Count Guard");
    assert!(StoreFaultHits::default().assert_lmnkp_all_hit().is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn store_error_boundary_matrix_covers_all_variants() {
    let dir = fresh_temp_dir("err_matrix");
    let mut seed_77 = [0x77u8; 32];
    let kp = SigningKeyPair::from_seed_zeroizing(&mut seed_77).expect("non-zero seed");
    let vk = kp.verifying_key();

    // 1. PathGuardError::InvalidUtf8 (portable unpaired UTF-16 surrogate on Windows / 0xFF on Unix).
    #[cfg(windows)]
    let bad_os: OsString = {
        use std::os::windows::ffi::OsStringExt;
        OsString::from_wide(&[0x0061, 0xD800, 0x0062])
    };
    #[cfg(unix)]
    let bad_os: OsString = {
        use std::os::unix::ffi::OsStringExt;
        OsString::from_vec(vec![b'a', 0xFF, b'b'])
    };
    let bad_utf8_path = PathBuf::from(bad_os);
    assert_eq!(
        validate_local_output_path(&bad_utf8_path),
        Err(PathGuardError::InvalidUtf8)
    );

    // 2. IntegrityError::{Io, PolicyRequirementUnmet}
    let missing_key = dir.join("does_not_exist.pub");
    assert!(matches!(
        load_verifying_key_raw_file(&missing_key),
        Err(IntegrityError::Io(_))
    ));
    let unsigned_sec = [SectionInput {
        kind: SECTION_KIND_KERNEL_STATE,
        flags: 0,
        payload: &[1u8; 20],
    }];
    let unsigned_hash = seal_container_sections(
        CONTAINER_PROFILE_STATE,
        CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT,
        0,
        0,
        &unsigned_sec,
        None,
    )
    .expect("seal hash-only container");
    assert!(matches!(
        verify_container_integrity_with_port(
            Unclassified::new(unsigned_hash.as_slice()),
            &IntegrityPolicy::RequireSignature(vk.clone()),
            &AuditedCryptoProvider,
            &AuditedCryptoProvider,
        ),
        Err(IntegrityError::PolicyRequirementUnmet)
    ));

    // 3. StateIoError::{MissingLocalSnapshotFlags, Integrity, Io}
    let missing_flags_len = required_container_len(&unsigned_sec).unwrap();
    let mut missing_flags_buf = vec![0u8; missing_flags_len];
    let n = encode_container(
        CONTAINER_PROFILE_STATE,
        CONTAINER_FLAG_SNAPSHOT, // missing CONTAINER_FLAG_LOCAL
        0,
        0,
        &unsigned_sec,
        &mut missing_flags_buf,
    )
    .unwrap();
    missing_flags_buf.truncate(n);
    assert_eq!(
        decode_lmnkl_for_space_with_port(
            &missing_flags_buf,
            StateLoadExpectation {
                topology_crc32: 0,
                space_binding_blake3: [0u8; 32],
                is_local_only: true,
                parent_count: 0,
            },
            &IntegrityPolicy::AllowUnsigned,
            &AuditedCryptoProvider,
            &AuditedCryptoProvider,
        ),
        Err(StateIoError::MissingLocalSnapshotFlags)
    );
    let topo = sample_topology();
    let topo_crc = compute_topology_crc32(&topo);
    let state = sample_dormant_state(topo_crc, 7);
    let expect_local = StateLoadExpectation {
        topology_crc32: topo_crc,
        space_binding_blake3: [0x11u8; 32],
        is_local_only: true,
        parent_count: 1,
    };
    let unsigned_lmnkl = encode_lmnkl_with_port(&state, &AuditedCryptoProvider, None)
        .expect("encode unsigned lmnkl");
    assert!(matches!(
        decode_lmnkl_for_space_with_port(
            &unsigned_lmnkl,
            expect_local,
            &IntegrityPolicy::RequireSignature(vk.clone()),
            &AuditedCryptoProvider,
            &AuditedCryptoProvider,
        ),
        Err(StateIoError::Integrity(
            IntegrityError::PolicyRequirementUnmet
        ))
    ));
    let dir_as_state = dir.join("dir_as_state.a.lmnkl");
    fs::create_dir_all(&dir_as_state).expect("create directory at slot A path");
    let state_store = TestSealedStore::new(
        dir.clone(),
        PersistenceMode::Persistent,
        IntegrityPolicy::AllowUnsigned,
    );
    let dir_collision_err = state_store
        .load_state_file_for_space("dir_as_state.lmnkl", expect_local)
        .expect_err("loading a directory as a .a.lmnkl slot must fail closed");
    assert!(matches!(
        dir_collision_err,
        SlotSealError::PathGuard(liminika_runtime::PathGuardError::DisallowedPathSyntax(
            liminika_runtime::PathSyntaxReason::FileDirectoryCollision
        ))
    ));

    struct FaultIoSlotStore;
    impl liminika_runtime::RawSlotStore for FaultIoSlotStore {
        fn read_confined_slot(
            &self,
            _rel_key: &liminika_runtime::ValidatedRelKey,
            _max_bytes: u64,
        ) -> Result<Option<Vec<u8>>, liminika_runtime::StorageError> {
            Err(liminika_runtime::StorageError::TransientIo(
                std::io::ErrorKind::Interrupted,
            ))
        }
        fn write_confined_slot_atomic(
            &self,
            _rel_key: &liminika_runtime::ValidatedRelKey,
            _bytes: &[u8],
        ) -> Result<(), liminika_runtime::StorageError> {
            Err(liminika_runtime::StorageError::TransientIo(
                std::io::ErrorKind::Interrupted,
            ))
        }
        fn write_confined_slot_create_new(
            &self,
            _rel_key: &liminika_runtime::ValidatedRelKey,
            _bytes: &[u8],
        ) -> Result<(), liminika_runtime::StorageError> {
            Err(liminika_runtime::StorageError::TransientIo(
                std::io::ErrorKind::Interrupted,
            ))
        }
        fn quarantine_corrupt(&self, _rel_key: &liminika_runtime::ValidatedRelKey) {}
        fn delete_slot(
            &self,
            _rel_key: &liminika_runtime::ValidatedRelKey,
        ) -> Result<(), liminika_runtime::StorageError> {
            Err(liminika_runtime::StorageError::TransientIo(
                std::io::ErrorKind::Interrupted,
            ))
        }
        fn sweep_orphan_temps(
            &self,
            _rel_key: &liminika_runtime::ValidatedRelKey,
        ) -> Result<usize, liminika_runtime::StorageError> {
            Err(liminika_runtime::StorageError::TransientIo(
                std::io::ErrorKind::Interrupted,
            ))
        }
    }
    let mut fault_kek_raw = [0x55u8; 32];
    let fault_store = SealedSlotPipeline::new(
        FaultIoSlotStore,
        AuditedCryptoProvider,
        OsNonceSource::new(),
        Box::new(
            SlotKeyRing::new(
                SlotKek::from_bytes_zeroizing(&mut fault_kek_raw).unwrap(),
                None,
            )
            .unwrap(),
        ),
        PersistenceMode::Persistent,
        IntegrityPolicy::AllowUnsigned,
    );
    let io_err_check = fault_store
        .load_with_health("spaces/fault.lmnkl", expect_local)
        .expect_err("transient slot I/O fault must map to SlotSealError::TransientIo");
    assert!(matches!(
        io_err_check,
        SlotSealError::TransientIo(std::io::ErrorKind::Interrupted)
    ));

    // 4. SpecCompileError::{Spec, Graph, InvalidParentPortBinding, TopologyLimit}
    let bad_spec_err = compile_lmnk_source_to_graph(
        "lmnk 1.0\nspace bad { role = anchor",
        "bad.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect_err("syntax error maps to SpecCompileError::Spec");
    assert!(matches!(bad_spec_err, SpecCompileError::Spec(_)));

    let bad_res = ResidualPolicy::new(KernelMode::Strict, 0, 8, 0);
    let graph_err = compile_lmnk_source_to_graph(
        "lmnk 1.0\nspace root { role = anchor }\n",
        "bad_pol.lmnk",
        default_runtime_bounds(),
        bad_res,
    )
    .expect_err("invalid residual policy maps to SpecCompileError::Graph");
    assert!(matches!(graph_err, SpecCompileError::Graph(_)));

    let mut bad_parent_doc = parse_and_validate_lmnk(
        "lmnk 1.0\nspace root {\n    role = anchor\n    port p0 { slot = 0 role = anchor }\n}\n\
         space child { parents = root:p0 role = subspace }\n",
    )
    .unwrap();
    bad_parent_doc.spaces[1].parents = vec![liminika_spec::ParentDecl {
        space: "ghost_parent".to_string(),
        port: None,
    }];
    let pp_err = compile_spec_to_blueprint(
        &bad_parent_doc,
        "pp.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect_err("unknown parent maps to InvalidParentPortBinding");
    assert!(matches!(
        pp_err,
        SpecCompileError::InvalidParentPortBinding { .. }
    ));

    // Trigger SpecCompileError::TopologyLimit when compiled space exceeds `MAX_PORTS` (16).
    let mut full_ports_src = String::from("lmnk 1.0\nspace root {\n    role = anchor\n");
    for i in 0..16 {
        full_ports_src.push_str(&format!("    port p{i} {{ slot = {i} role = temporal }}\n"));
    }
    full_ports_src.push_str("}\n");
    let mut full_doc = parse_and_validate_lmnk(&full_ports_src).expect("parse 16-port doc");
    let extra_port = full_doc.spaces[0].ports[0].clone();
    full_doc.spaces[0].ports.push(extra_port);
    let lim_err = compile_spec_to_blueprint(
        &full_doc,
        "limit.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect_err("17 ports must trigger SpecCompileError::TopologyLimit");
    assert!(matches!(lim_err, SpecCompileError::TopologyLimit { .. }));

    // 5. LmnkPackageError::{ChecksumMismatch, SpanViolation, Compile, Io}
    let mut b = LmnkPackageBuilder::new();
    b.add_entry("hello.txt", b"payload-bytes".to_vec(), false)
        .unwrap();
    let good_zip = b.build().unwrap();

    // ChecksumMismatch: flip 1 byte inside entry payload without touching CRC32 in headers.
    let mut bad_crc = good_zip.clone();
    let payload_off = bad_crc
        .windows(b"payload-bytes".len())
        .position(|w| w == b"payload-bytes")
        .expect("find payload");
    bad_crc[payload_off] ^= 0xFF;
    assert!(matches!(
        LmnkPackageOwned::from_bytes(bad_crc),
        Err(LmnkPackageError::ChecksumMismatch { .. })
    ));

    // SpanViolation: corrupt CD local_header_offset so entry span collides / leaves gap.
    let cd_sig = 0x0201_4B50u32.to_le_bytes();
    let cd_pos = good_zip.windows(4).position(|w| w == cd_sig).expect("cd");
    let mut bad_span = good_zip;
    bad_span[cd_pos + 42..cd_pos + 46].copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(
        LmnkPackageOwned::from_bytes(bad_span).unwrap_err(),
        LmnkPackageError::SpanViolation
    );
    let mut b2 = LmnkPackageBuilder::new();
    b2.add_entry("a.bin", vec![1u8; 8], false).unwrap();
    b2.add_entry("b.bin", vec![2u8; 8], false).unwrap();
    let mut two_zip = b2.build().unwrap();
    // Make second entry's CD local_header_offset point to entry 0's offset (0) -> exact overlap SpanViolation.
    let first_cd = two_zip.windows(4).position(|w| w == cd_sig).unwrap();
    let second_cd = first_cd + 46 + "a.bin".len();
    assert_eq!(&two_zip[second_cd..second_cd + 4], &cd_sig);
    two_zip[second_cd + 42..second_cd + 46].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        LmnkPackageOwned::from_bytes(two_zip).unwrap_err(),
        LmnkPackageError::SpanViolation
    );

    // 6. IntegrityError::PathGuard via real verifying-key loader on empty host path.
    assert!(matches!(
        load_verifying_key_raw_file(Path::new("")),
        Err(IntegrityError::PathGuard(_))
    ));

    // 7. CliError::{Storage, PolicyRejected, Runtime} + error_code/exit_code alignment.
    let huge_bearer = dir.join("oversized.bearer");
    fs::write(
        &huge_bearer,
        vec![b'a'; (liminika_kit::MAX_BEARER_FILE_BYTES as usize) + 1],
    )
    .expect("write oversized bearer");
    let mut cli_out = Vec::new();
    let serve_cmd = liminika_cli::parse_cli_args([
        "serve",
        "--bind",
        "127.0.0.1:0",
        "--bearer-file",
        huge_bearer.to_str().expect("utf8"),
    ])
    .expect("parse serve");
    let storage_err = liminika_cli::execute_command(&serve_cmd, &mut cli_out)
        .expect_err("oversized bearer file must fail with CliError::Storage");
    assert!(matches!(storage_err, liminika_cli::CliError::Storage(_)));
    assert_eq!(storage_err.exit_code(), 3);

    let mut bad_env =
        liminika_kit::EnvironmentSnapshot::empty(liminika_kit::HostPlatform::current());
    bad_env
        .lmnk_vars
        .push(("LMNK_BEARER_TOKEN".to_string(), "forbidden".to_string()));
    let policy_err = liminika_cli::run_cli_args_with_env(["env"], &bad_env, None, &mut cli_out)
        .expect_err("forbidden secret env var must fail with CliError::PolicyRejected");
    assert!(matches!(
        policy_err,
        liminika_cli::CliError::PolicyRejected(_)
    ));
    assert_eq!(policy_err.exit_code(), 3);
    assert_eq!(policy_err.error_code(), "policy_rejected");

    let bp_file = dir.join("rt_err.lmnk");
    fs::write(&bp_file, "lmnk 1.0\nspace root { role = anchor }\n").expect("write bp");
    let mut rt_kek_raw = [0x66u8; 32];
    let rt_ring = SlotKeyRing::new(
        SlotKek::from_bytes_zeroizing(&mut rt_kek_raw).expect("rt kek"),
        None,
    )
    .expect("rt ring");
    let (_checked, mut rt_sess, _pipe) = liminika_kit::open_persistent_runtime_session(
        &bp_file,
        &dir.join("slots"),
        rt_ring,
        4,
        liminika_runtime::DecayUnitSec::DISABLED,
        liminika_runtime::WallClockSec::new(100),
    )
    .expect("open persistent runtime session");
    let rt_err = rt_sess
        .release_residency(liminika_runtime::SpaceId(999))
        .map_err(liminika_kit::KitError::from)
        .map_err(liminika_cli::CliError::from)
        .expect_err("unknown space release_residency must fail with CliError::Runtime");
    assert!(matches!(
        rt_err,
        liminika_cli::CliError::Runtime(liminika_runtime::RuntimeError::Pager(
            liminika_runtime::PagerError::UnknownSpace(_)
        ))
    ));
    assert_eq!(rt_err.exit_code(), 3);
    assert_eq!(rt_err.error_code(), "runtime_integrity_error");

    // Verify aligned error_code/exit_code for transient I/O sub-variants.
    let hook_io_err = liminika_cli::CliError::Runtime(liminika_runtime::RuntimeError::Pager(
        liminika_runtime::PagerError::SlotHook(liminika_runtime::SlotHookError::new(
            liminika_runtime::SlotHookErrorKind::Io,
            liminika_runtime::SpaceId(0),
            liminika_runtime::ExecutorSlotId(0),
            Some(std::io::ErrorKind::BrokenPipe),
        )),
    ));
    assert_eq!(hook_io_err.exit_code(), 1);
    assert_eq!(hook_io_err.error_code(), "runtime_io_error");

    let retained_io = liminika_cli::CliError::from(liminika_kit::KitError::Retained(
        liminika_runtime::RetainedStoreError::StorageIo(std::io::ErrorKind::BrokenPipe),
    ));
    assert_eq!(retained_io.exit_code(), 1);
    assert_eq!(retained_io.error_code(), "io_error");

    // Compile: invalid `.lmnk 1.0` passed to `pack_lmnk_to_lmnkp`.
    assert!(matches!(
        pack_lmnk_to_lmnkp(
            "lmnk 1.0\nspace broken {",
            None,
            true,
            HashScheme::Blake3,
            None
        ),
        Err(LmnkPackageError::Compile(_))
    ));

    // Io: loading a non-existent `.lmnkp` path.
    assert_eq!(
        load_lmnkp_from_path(Path::new(&dir.join("missing.lmnkp"))).unwrap_err(),
        LmnkPackageError::Io
    );

    let _ = fs::remove_dir_all(&dir);
}
