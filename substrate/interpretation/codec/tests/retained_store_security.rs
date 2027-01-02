// name: substrate/interpretation/codec/tests/retained_store_security.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Adversarial security, determinism, and lifecycle integration tests for `PublicRetainedStore`
//! and `ConfinedRetainedStore`:
//! - Type-enforced signature verification on watermark checkpoint merges (rejects unsigned forgery,
//!   foreign-key checkpoints, and unsigned signature downgrades fail-closed).
//! - Single-SSOT `scope_revoked_up_to` and `scope_allows_constraint` watermark queries across live
//!   updates and restart reloads.
//! - Duplicate leaf and duplicate rollup frontier rejection preserving `INV-11` atomicity without
//!   permanently wedging 4-way rollups.
//! - Two-layer Depth-3 purge retirement preventing zero-binding `LMSN` sealing after RAM erasure.

mod crypto_common;

use std::sync::atomic::{AtomicUsize, Ordering};

use crypto_common::{TestAuthCrypto, make_kek};
use liminika_codec::retained_checkpoint::public_retained_watermark_key;
use liminika_codec::{
    AeadCipherPort, BaseArtifactError, BaseArtifactPolicy, ConfinedRetainedSealInput,
    ConfinedRetainedStore, CounterNonceSource, CryptoError, DigestPort, IntegrityError,
    LMSN_MAX_SEAL_BYTES, LMSR_MAX_FRAME_BYTES, Level2ReplayPayload, LocalBlobStore,
    MemoryBlobStore, PUBLIC_KEY_BYTES, PUBLIC_RETAINED_LEAF_MAX_BYTES, PublicRetainedSigner,
    PublicRetainedStore, RetainedRecordInput, RetainedRecordKind, RetainedRecordMeta,
    RetainedStoreConfig, RetainedStoreError, RootDomain, SIGNATURE_BYTES, SigningKeyPort, SlotId,
    SlotKeyRing, StorageError, TempNonceSource, TraceCodecError, VerifyingPublicKey,
    compute_opaque_payload_digest, compute_space_binding_blake3, load_level2_replay_blob,
    pack_lmnk_bytes_to_lmnkp_with_port, public_retained_blob_key, seal_confined_retained_node,
    seal_container_sections_with_port, seal_level2_replay_snapshot, seal_slot_bytes,
    unseal_confined_retained_node, unseal_level2_replay_snapshot, unseal_slot_bytes,
    verify_container_integrity_with_port, verify_lmnkb_with_port,
};
use liminika_core::{
    AeadScheme, CONTAINER_PROFILE_STATE, CoreCryptoError, HashScheme, SectionInput, SigScheme,
};
use liminika_liminal::Unclassified;

struct StubSigner([u8; PUBLIC_KEY_BYTES]);

impl SigningKeyPort for StubSigner {
    fn scheme(&self) -> SigScheme {
        SigScheme::Ed25519
    }

    fn verifying_key_bytes(&self) -> &[u8] {
        &self.0
    }

    fn sign_message(&self, message: &[u8]) -> Result<Vec<u8>, CryptoError> {
        let crypto = TestAuthCrypto;
        let mut digest = [0u8; 32];
        let _ = crypto
            .digest_chunks(HashScheme::Blake3, &[&self.0, message], &mut digest)
            .map_err(|_| CryptoError::MalformedPayload)?;
        let mut sig = vec![0u8; SIGNATURE_BYTES];
        sig[..32].copy_from_slice(&digest);
        sig[32..64].copy_from_slice(&digest);
        Ok(sig)
    }
}

fn test_cfg(leaf_cap: usize) -> RetainedStoreConfig {
    RetainedStoreConfig {
        leaf_record_capacity: leaf_cap,
        max_expand_nodes_per_turn: 4,
        max_expand_bytes_per_turn: 8 * 1024,
        max_stored_nodes: 256,
    }
}

#[test]
fn signed_watermark_merge_rejects_unsigned_forgery_foreign_signer_and_unsigned_downgrade() {
    let crypto = TestAuthCrypto;
    let domain = 0x8000_0777u64;
    let trusted_key = StubSigner([0xA1u8; PUBLIC_KEY_BYTES]);
    let foreign_key = StubSigner([0xB2u8; PUBLIC_KEY_BYTES]);
    let trusted_signer = PublicRetainedSigner::new(&trusted_key, &crypto);
    let foreign_signer = PublicRetainedSigner::new(&foreign_key, &crypto);
    let trusted_vk = VerifyingPublicKey::from_bytes_with_port(trusted_key.0, &crypto).expect("vk");

    // 1. Forged unsigned watermark checkpoint on disk MUST be rejected by signed flush & persist
    //    (blocks signature laundering of forged revocations).
    let store_unsigned_forge = MemoryBlobStore::new();
    let mut attacker_unsigned =
        PublicRetainedStore::new(domain, 0x1111, "MIT", "forge-unsigned", test_cfg(2))
            .expect("attacker unsigned");
    attacker_unsigned.mask_scope_depth1(900, 99);
    attacker_unsigned
        .persist_watermarks_checkpoint(&store_unsigned_forge, &crypto, None)
        .expect("seed forged unsigned checkpoint");

    let mut victim =
        PublicRetainedStore::new(domain, 0x1111, "MIT", "victim", test_cfg(1)).expect("victim");
    let flush_err = victim
        .append_record(
            RetainedRecordInput {
                span_id: 1,
                epoch: 1,
                scope_key: 10,
                generation: 1,
                kind: RetainedRecordKind::Constraint,
                payload: b"rule-10",
            },
            &store_unsigned_forge,
            &crypto,
            Some(trusted_signer),
        )
        .expect_err("signed flush must reject unsigned forged checkpoint");
    assert_eq!(
        flush_err,
        RetainedStoreError::BaseArtifact(BaseArtifactError::Integrity(
            IntegrityError::PolicyRequirementUnmet
        ))
    );
    assert_eq!(victim.total_records_appended(), 0);
    assert_eq!(victim.total_nodes_stored(), 0);

    victim.mask_scope_depth1(10, 1);
    let persist_err = victim
        .persist_watermarks_checkpoint(&store_unsigned_forge, &crypto, Some(trusted_signer))
        .expect_err("signed persist must reject unsigned forged checkpoint");
    assert_eq!(
        persist_err,
        RetainedStoreError::BaseArtifact(BaseArtifactError::Integrity(
            IntegrityError::PolicyRequirementUnmet
        ))
    );
    assert_eq!(victim.scope_revoked_up_to(900), None);

    // 2. Foreign-key signed watermark checkpoint MUST also be rejected fail-closed.
    let store_foreign = MemoryBlobStore::new();
    let mut attacker_signed =
        PublicRetainedStore::new(domain, 0x1111, "MIT", "forge-foreign", test_cfg(2))
            .expect("attacker signed");
    attacker_signed.mask_scope_depth1(901, 55);
    attacker_signed
        .persist_watermarks_checkpoint(&store_foreign, &crypto, Some(foreign_signer))
        .expect("seed foreign-signed checkpoint");

    let mut victim2 =
        PublicRetainedStore::new(domain, 0x1111, "MIT", "victim2", test_cfg(1)).expect("victim2");
    let foreign_err = victim2
        .append_record(
            RetainedRecordInput {
                span_id: 2,
                epoch: 2,
                scope_key: 11,
                generation: 1,
                kind: RetainedRecordKind::Constraint,
                payload: b"rule-11",
            },
            &store_foreign,
            &crypto,
            Some(trusted_signer),
        )
        .expect_err("signed flush must reject foreign-signed checkpoint");
    assert_eq!(
        foreign_err,
        RetainedStoreError::BaseArtifact(BaseArtifactError::Integrity(
            IntegrityError::SignatureVerificationFailed
        ))
    );
    assert_eq!(victim2.total_records_appended(), 0);

    // 3. Valid same-key signed checkpoint merges monotonically, while an unsigned writer MUST NOT
    //    downgrade the signed checkpoint on disk.
    let store_valid = MemoryBlobStore::new();
    let mut writer_a =
        PublicRetainedStore::new(domain, 0x1111, "MIT", "writer-a", test_cfg(1)).expect("a");
    writer_a.mask_scope_depth1(77, 3);
    writer_a
        .persist_watermarks_checkpoint(&store_valid, &crypto, Some(trusted_signer))
        .expect("persist signed wm");

    let mut writer_b =
        PublicRetainedStore::new(domain, 0x1111, "MIT", "writer-b", test_cfg(1)).expect("b");
    let _ = writer_b
        .append_record(
            RetainedRecordInput {
                span_id: 3,
                epoch: 3,
                scope_key: 88,
                generation: 2,
                kind: RetainedRecordKind::Constraint,
                payload: b"rule-88",
            },
            &store_valid,
            &crypto,
            Some(trusted_signer),
        )
        .expect("same-key signed merge must succeed");
    assert_eq!(writer_b.scope_revoked_up_to(77), Some(3));
    assert!(!writer_b.scope_allows_constraint(77, 3));
    assert!(writer_b.scope_allows_constraint(77, 4));
    assert_eq!(writer_b.scope_revoked_up_to(88), None);
    assert!(writer_b.scope_allows_constraint(88, 2));

    // Unsigned downgrade attempt against existing signed checkpoint fails closed.
    let mut unsigned_writer =
        PublicRetainedStore::new(domain, 0x1111, "MIT", "unsigned", test_cfg(1)).expect("u");
    unsigned_writer.mask_scope_depth1(99, 1);
    let downgrade_err = unsigned_writer
        .persist_watermarks_checkpoint(&store_valid, &crypto, None)
        .expect_err("unsigned writer must not strip signature from signed checkpoint");
    assert_eq!(
        downgrade_err,
        RetainedStoreError::BaseArtifact(BaseArtifactError::Integrity(
            IntegrityError::PolicyRequirementUnmet
        ))
    );

    // Restarted reader verifies the untouched signed checkpoint under RequireTrustedSigner.
    let mut reader =
        PublicRetainedStore::new(domain, 0x1111, "MIT", "reader", test_cfg(1)).expect("reader");
    let loaded = reader
        .load_watermarks_checkpoint(
            &store_valid,
            &BaseArtifactPolicy::RequireTrustedSigner(trusted_vk),
            &crypto,
            &crypto,
        )
        .expect("load verified signed checkpoint");
    assert_eq!(loaded, 2);
    assert_eq!(reader.scope_revoked_up_to(77), Some(3));
    assert_eq!(reader.scope_revoked_up_to(0), None);
    assert!(reader.scope_allows_constraint(0, 0));
    assert!(!reader.scope_allows_constraint(88, 1));
    assert!(reader.scope_allows_constraint(88, 2));
    assert!(
        store_valid
            .get_blob(&public_retained_watermark_key(domain), 65_536)
            .expect("get wm")
            .is_some()
    );
}

#[test]
fn duplicate_leaf_and_rollup_digests_fail_closed_before_wedging_frontier() {
    let crypto = TestAuthCrypto;
    let store = MemoryBlobStore::new();
    let domain = 0x8000_0888u64;
    let mut pub_store =
        PublicRetainedStore::new(domain, 0x2222, "MIT", "dedup-test", test_cfg(1)).expect("store");

    let rec = |span: u64| RetainedRecordInput {
        span_id: span,
        epoch: span,
        scope_key: 0,
        generation: 1,
        kind: RetainedRecordKind::Fact,
        payload: b"leaf-data",
    };

    // Leaf 1 commits cleanly.
    let first = pub_store
        .append_record(rec(1), &store, &crypto, None)
        .expect("leaf 1");
    assert_eq!(first.len(), 1);
    assert_eq!(pub_store.frontier_at_depth(0).len(), 1);

    // Exact duplicate leaf MUST be rejected before entering frontier[0] (INV-11).
    let dup_err = pub_store
        .append_record(rec(1), &store, &crypto, None)
        .expect_err("duplicate leaf digest in frontier[0] must fail closed");
    assert_eq!(dup_err, RetainedStoreError::MalformedPayload);
    assert_eq!(pub_store.frontier_at_depth(0).len(), 1);
    assert_eq!(pub_store.total_records_appended(), 1);

    // Three more distinct leaves MUST roll up cleanly into depth 1 (store is NOT wedged).
    for span in 2u64..=4 {
        let _ = pub_store
            .append_record(rec(span), &store, &crypto, None)
            .expect("distinct leaf succeeds");
    }
    assert_eq!(pub_store.frontier_at_depth(0).len(), 0);
    assert_eq!(pub_store.frontier_at_depth(1).len(), 1);
    assert_eq!(pub_store.max_active_depth(), 1);

    // Repeating the same 4-leaf sequence (1, 2, 3, 4) produces a duplicate depth-1 parent digest:
    // leaves 1..3 sit in frontier[0], and leaf 4 MUST fail closed BEFORE mutating frontier[1].
    for span in 1u64..=3 {
        let _ = pub_store
            .append_record(rec(span), &store, &crypto, None)
            .expect("distinct within current depth-0 group");
    }
    assert_eq!(pub_store.frontier_at_depth(0).len(), 3);
    let dup_parent_err = pub_store
        .append_record(rec(4), &store, &crypto, None)
        .expect_err("duplicate depth-1 parent digest in frontier[1] must fail closed");
    assert_eq!(dup_parent_err, RetainedStoreError::MalformedPayload);
    assert_eq!(pub_store.frontier_at_depth(0).len(), 3);
    assert_eq!(pub_store.frontier_at_depth(1).len(), 1);

    // Replacing the 4th leaf with a distinct span completes the second depth-1 rollup cleanly.
    let _ = pub_store
        .append_record(rec(5), &store, &crypto, None)
        .expect("distinct 4th leaf rolls up cleanly");
    assert_eq!(pub_store.frontier_at_depth(0).len(), 0);
    assert_eq!(pub_store.frontier_at_depth(1).len(), 2);
    assert!(
        store
            .get_blob(
                &public_retained_blob_key(&pub_store.frontier_at_depth(1)[1].node_blake3),
                65_536
            )
            .expect("get parent 2")
            .is_some()
    );
}

struct FailFirstDeleteStore {
    inner: MemoryBlobStore,
    deletes: AtomicUsize,
}

impl LocalBlobStore for FailFirstDeleteStore {
    fn put_blob(
        &self,
        key: &liminika_codec::ValidatedRelKey,
        bytes: &[u8],
    ) -> Result<(), StorageError> {
        self.inner.put_blob(key, bytes)
    }

    fn get_blob(
        &self,
        key: &liminika_codec::ValidatedRelKey,
        max_bytes: u64,
    ) -> Result<Option<Vec<u8>>, StorageError> {
        self.inner.get_blob(key, max_bytes)
    }

    fn delete_blob(&self, key: &liminika_codec::ValidatedRelKey) -> Result<(), StorageError> {
        if self.deletes.fetch_add(1, Ordering::SeqCst) == 0 {
            return Err(StorageError::TransientIo(std::io::ErrorKind::Interrupted));
        }
        self.inner.delete_blob(key)
    }
}

#[test]
fn confined_depth3_purge_erases_binding_and_blocks_zero_binding_sealing_and_reuse() {
    let crypto = TestAuthCrypto;
    let nonces = CounterNonceSource::new(0x5544_3322);
    let kek = make_kek(0x6B);
    let cfg = test_cfg(1);

    // 1. Zero space_binding_blake3 is rejected at both store construction and raw LMSN seal entry.
    assert_eq!(
        ConfinedRetainedStore::new(0x7001, [0u8; 32], cfg).unwrap_err(),
        RetainedStoreError::SpaceBindingMismatch
    );
    let payload = b"secret-record";
    let payload_digest = compute_opaque_payload_digest(&crypto, payload).expect("digest");
    let meta = RetainedRecordMeta {
        span_id: 1,
        epoch: 1,
        scope_key: 0,
        generation: 1,
        kind: RetainedRecordKind::Fact,
        payload_digest,
    };
    let zero_recs = [(meta, payload.as_slice())];
    let zero_seal_in =
        ConfinedRetainedSealInput::new(0x7001, [0u8; 32], 0, (1, 1), &[], &zero_recs);
    assert_eq!(
        seal_confined_retained_node(&zero_seal_in, &kek, &crypto, &nonces).unwrap_err(),
        RetainedStoreError::SpaceBindingMismatch
    );

    // 2. After Depth-3 purge, RAM state is erased and every operational call fails closed without
    //    writing any zero-bound LMSN blobs, while retry of partial cold delete remains callable.
    let store = FailFirstDeleteStore {
        inner: MemoryBlobStore::new(),
        deletes: AtomicUsize::new(0),
    };
    let mut conf = ConfinedRetainedStore::new(0x7001, [0x9Au8; 32], cfg).expect("conf");
    assert!(!conf.is_purged());
    let created = conf
        .append_record(
            RetainedRecordInput {
                span_id: 1,
                epoch: 1,
                scope_key: 5,
                generation: 1,
                kind: RetainedRecordKind::Constraint,
                payload,
            },
            &store,
            &kek,
            &crypto,
            &crypto,
            &nonces,
        )
        .expect("append confined");
    assert_eq!(created, 1);
    let leaf_digest = conf.leaf_digest_at(0).expect("leaf digest").0;

    // First purge attempt hits transient delete error, still latches purged & scrubs RAM.
    let first_purge = conf.release_depth3_purge_persistent(&store);
    assert!(first_purge.is_err());
    assert!(conf.is_purged());
    assert_eq!(conf.leaf_count(), 0);
    assert_eq!(conf.max_active_depth(), 0);
    assert!(conf.frontier_digest_at(0, 0).is_none());

    // Retrying Depth-3 purge remains allowed and finishes deleting the remaining cold blob.
    let retry_deleted = conf
        .release_depth3_purge_persistent(&store)
        .expect("retry depth-3 purge");
    assert!(retry_deleted >= 1);

    // Every subsequent operational API MUST fail closed with SpaceBindingMismatch.
    assert_eq!(
        conf.append_record(
            RetainedRecordInput {
                span_id: 2,
                epoch: 2,
                scope_key: 0,
                generation: 1,
                kind: RetainedRecordKind::Fact,
                payload: b"post-purge",
            },
            &store,
            &kek,
            &crypto,
            &crypto,
            &nonces,
        )
        .unwrap_err(),
        RetainedStoreError::SpaceBindingMismatch
    );
    assert_eq!(
        conf.flush_active_leaf(&store, &kek, &crypto, &crypto, &nonces)
            .unwrap_err(),
        RetainedStoreError::SpaceBindingMismatch
    );
    assert_eq!(
        conf.expand_nodes(&[leaf_digest], &store, &kek, &crypto, &crypto)
            .unwrap_err(),
        RetainedStoreError::SpaceBindingMismatch
    );
    assert_eq!(
        conf.inspect_node_children(&leaf_digest, &store, &kek, &crypto, &crypto)
            .unwrap_err(),
        RetainedStoreError::SpaceBindingMismatch
    );
    assert_eq!(
        conf.release_depth1_mask_scope(5, 2).unwrap_err(),
        RetainedStoreError::SpaceBindingMismatch
    );
    assert_eq!(
        conf.persist_watermarks_checkpoint(&store, &kek, &crypto, &nonces)
            .unwrap_err(),
        RetainedStoreError::SpaceBindingMismatch
    );
    assert_eq!(
        conf.load_watermarks_checkpoint(&store, &kek, &crypto)
            .unwrap_err(),
        RetainedStoreError::SpaceBindingMismatch
    );
}

#[test]
fn confined_retained_store_rejects_tampered_blob_digest_with_digest_mismatch() {
    let store = MemoryBlobStore::new();
    let crypto = TestAuthCrypto;
    let nonces = CounterNonceSource::new(0xD16E_5700);
    let kek = make_kek(0xD1);
    let mut conf = ConfinedRetainedStore::new(0x8000_0000_0000_D16E, [0xD1u8; 32], test_cfg(1))
        .expect("confined store");
    let _ = conf
        .append_record(
            RetainedRecordInput {
                span_id: 1,
                epoch: 1,
                scope_key: 0,
                generation: 1,
                kind: RetainedRecordKind::Fact,
                payload: b"digest-mismatch-probe",
            },
            &store,
            &kek,
            &crypto,
            &crypto,
            &nonces,
        )
        .expect("append");
    let leaf_digest = conf.leaf_digest_at(0).expect("flushed leaf").0;

    let key = liminika_codec::confined_retained_blob_key(&leaf_digest);
    let mut tampered = store
        .get_blob(&key, 1_048_576)
        .expect("read blob")
        .expect("blob present");
    let last = tampered.len() - 1;
    tampered[last] ^= 0x01;
    store.put_blob(&key, &tampered).expect("tamper");

    assert_eq!(
        conf.expand_nodes(&[leaf_digest], &store, &kek, &crypto, &crypto)
            .unwrap_err(),
        RetainedStoreError::DigestMismatch
    );
}

#[test]
fn storage_blob_port_oversized_return_fails_closed_across_retained_and_replay() {
    struct OversizedBlobStore {
        extra_bytes: usize,
        reads: AtomicUsize,
    }

    impl LocalBlobStore for OversizedBlobStore {
        fn put_blob(
            &self,
            _key: &liminika_codec::ValidatedRelKey,
            _bytes: &[u8],
        ) -> Result<(), StorageError> {
            Ok(())
        }

        fn get_blob(
            &self,
            _key: &liminika_codec::ValidatedRelKey,
            max_bytes: u64,
        ) -> Result<Option<Vec<u8>>, StorageError> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            let len = (max_bytes as usize).saturating_add(self.extra_bytes);
            Ok(Some(vec![0xABu8; len]))
        }

        fn delete_blob(&self, _key: &liminika_codec::ValidatedRelKey) -> Result<(), StorageError> {
            Ok(())
        }
    }

    struct CountingDigest {
        calls: AtomicUsize,
    }

    impl DigestPort for CountingDigest {
        fn digest_chunks(
            &self,
            scheme: HashScheme,
            chunks: &[&[u8]],
            out: &mut [u8],
        ) -> Result<usize, CoreCryptoError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            TestAuthCrypto.digest_chunks(scheme, chunks, out)
        }
    }

    let crypto = TestAuthCrypto;
    let kek = make_kek(0x71);
    let oversized = OversizedBlobStore {
        extra_bytes: 64,
        reads: AtomicUsize::new(0),
    };
    const {
        assert!(PUBLIC_RETAINED_LEAF_MAX_BYTES < LMSN_MAX_SEAL_BYTES as usize);
        assert!(LMSR_MAX_FRAME_BYTES >= LMSN_MAX_SEAL_BYTES);
    }

    // 1. PublicRetainedStore expand & watermark checkpoint fail closed on oversized LocalBlobStore.
    let mut pub_store =
        PublicRetainedStore::new(0x8000_9911, 0x1234, "MIT", "oversized-pub", test_cfg(1))
            .expect("pub store");
    let fake_digest = [0x44u8; 32];
    assert_eq!(
        pub_store
            .expand_nodes(
                &[fake_digest],
                false,
                &oversized,
                &BaseArtifactPolicy::RequireContentHash,
                &crypto,
                &crypto,
            )
            .unwrap_err(),
        RetainedStoreError::LimitExceeded
    );
    assert_eq!(
        pub_store
            .load_watermarks_checkpoint(
                &oversized,
                &BaseArtifactPolicy::RequireContentHash,
                &crypto,
                &crypto,
            )
            .unwrap_err(),
        RetainedStoreError::LimitExceeded
    );

    // 2. ConfinedRetainedStore expand_nodes & inspect_node_children MUST reject oversized blobs
    //    with LimitExceeded BEFORE invoking DigestPort (0 wasted hashing).
    let conf = ConfinedRetainedStore::new(0x8000_9912, [0x55u8; 32], test_cfg(1)).expect("conf");
    let counting_digest = CountingDigest {
        calls: AtomicUsize::new(0),
    };
    assert_eq!(
        conf.inspect_node_children(&fake_digest, &oversized, &kek, &crypto, &counting_digest)
            .unwrap_err(),
        RetainedStoreError::LimitExceeded
    );
    assert_eq!(
        conf.expand_nodes(&[fake_digest], &oversized, &kek, &crypto, &counting_digest)
            .unwrap_err(),
        RetainedStoreError::LimitExceeded
    );
    assert_eq!(
        counting_digest.calls.load(Ordering::SeqCst),
        0,
        "oversized LMSN blobs must fail closed before hashing"
    );

    // 3. Level-2 LMSR replay loader fails closed with TraceCodecError::LimitExceeded.
    assert_eq!(
        load_level2_replay_blob(
            &oversized,
            "replay/oversized.lmsr",
            0x1234,
            [0x66u8; 32],
            &kek,
            &crypto,
        )
        .unwrap_err(),
        TraceCodecError::LimitExceeded
    );
    assert!(oversized.reads.load(Ordering::SeqCst) >= 5);
}

#[test]
fn crypto_ports_dishonest_lengths_aead_error_scrub_and_zero_nonce_contracts() {
    struct DishonestDigest {
        reported_len: usize,
        scribble_byte: u8,
        fail: bool,
        calls: AtomicUsize,
    }

    impl DigestPort for DishonestDigest {
        fn digest_chunks(
            &self,
            _scheme: HashScheme,
            _chunks: &[&[u8]],
            out: &mut [u8],
        ) -> Result<usize, CoreCryptoError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            out.fill(self.scribble_byte);
            if self.fail {
                return Err(CoreCryptoError::UnsupportedScheme);
            }
            Ok(self.reported_len)
        }
    }

    struct DishonestSigner {
        pk: Vec<u8>,
        sig: Vec<u8>,
        calls: AtomicUsize,
    }

    impl SigningKeyPort for DishonestSigner {
        fn scheme(&self) -> SigScheme {
            SigScheme::Ed25519
        }

        fn verifying_key_bytes(&self) -> &[u8] {
            &self.pk
        }

        fn sign_message(&self, _message: &[u8]) -> Result<Vec<u8>, CryptoError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(self.sig.clone())
        }
    }

    struct DishonestAead {
        tag_len_override: Option<usize>,
        fail_seal: bool,
        fail_open: bool,
        calls: AtomicUsize,
    }

    impl AeadCipherPort for DishonestAead {
        fn seal_in_place(
            &self,
            _scheme: AeadScheme,
            _key: &[u8],
            _nonce: &[u8],
            _aad: &[u8],
            buffer: &mut [u8],
            tag_out: &mut [u8],
        ) -> Result<usize, CoreCryptoError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            for (i, b) in buffer.iter_mut().enumerate() {
                *b = b"CANARY_AEAD_LEAK"[i % 16];
            }
            tag_out.fill(0xEE);
            if self.fail_seal {
                return Err(CoreCryptoError::AuthenticationFailed);
            }
            Ok(self.tag_len_override.unwrap_or(16))
        }

        fn open_in_place(
            &self,
            _scheme: AeadScheme,
            _key: &[u8],
            _nonce: &[u8],
            _aad: &[u8],
            buffer: &mut [u8],
            _tag: &[u8],
        ) -> Result<(), CoreCryptoError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            for (i, b) in buffer.iter_mut().enumerate() {
                *b = b"CANARY_AEAD_LEAK"[i % 16];
            }
            if self.fail_open {
                return Err(CoreCryptoError::AuthenticationFailed);
            }
            Ok(())
        }
    }

    struct FaultyNonceSource {
        mode: u8, // 0 = Err, 1 = zero_32, 2 = zero_24_first, 3 = zero_24_second
        nonce24_calls: AtomicUsize,
    }

    impl TempNonceSource for FaultyNonceSource {
        fn next_nonce_16(&self) -> Result<[u8; 16], CryptoError> {
            if self.mode == 0 {
                Err(CryptoError::RngFailed)
            } else {
                Ok([0x11u8; 16])
            }
        }

        fn next_nonce_24(&self) -> Result<[u8; 24], CryptoError> {
            let n = self.nonce24_calls.fetch_add(1, Ordering::SeqCst);
            match self.mode {
                0 => Err(CryptoError::RngFailed),
                2 => Ok([0u8; 24]),
                3 if n >= 1 => Ok([0u8; 24]),
                _ => Ok([(n as u8).wrapping_add(1); 24]),
            }
        }

        fn next_random_32(&self) -> Result<[u8; 32], CryptoError> {
            match self.mode {
                0 => Err(CryptoError::RngFailed),
                1 => Ok([0u8; 32]),
                _ => Ok([0x42u8; 32]),
            }
        }
    }

    let crypto = TestAuthCrypto;
    let nonces = CounterNonceSource::new(0x7000);
    let ring = SlotKeyRing::new(make_kek(0x31), Some(make_kek(0x32))).expect("ring");
    let bind = [0x77u8; 32];
    let starter = "lmnk 1.0\nspace root { cadence = 1h }\n";

    // 1. Dishonest DigestPort returning 0, 16, usize::MAX, or Err -> 0 panics, fail-closed,
    //    and compute_space_binding_blake3 scrubs partial bytes to [0u8; 32].
    let valid_sec = [SectionInput {
        kind: 0x0101,
        flags: 0,
        payload: b"hello-sec",
    }];
    let good_container = seal_container_sections_with_port(
        CONTAINER_PROFILE_STATE,
        0,
        0,
        0,
        &valid_sec,
        &crypto,
        None,
    )
    .expect("valid container");
    for &(reported_len, fail) in &[
        (0usize, false),
        (16, false),
        (usize::MAX, false),
        (32, true),
    ] {
        let bad_dig = DishonestDigest {
            reported_len,
            scribble_byte: 0xCC,
            fail,
            calls: AtomicUsize::new(0),
        };
        assert!(compute_opaque_payload_digest(&bad_dig, b"abc").is_err());
        assert!(
            seal_container_sections_with_port(
                CONTAINER_PROFILE_STATE,
                0,
                0,
                0,
                &valid_sec,
                &bad_dig,
                None,
            )
            .is_err()
        );
        assert!(
            verify_container_integrity_with_port(
                Unclassified::new(good_container.as_slice()),
                &liminika_codec::IntegrityPolicy::RequireContentHash,
                &bad_dig,
                &crypto,
            )
            .is_err()
        );
        assert!(
            pack_lmnk_bytes_to_lmnkp_with_port(
                starter,
                &[],
                false,
                HashScheme::Blake3,
                &bad_dig,
                None,
            )
            .is_err()
        );
        assert_eq!(
            compute_space_binding_blake3(&bad_dig, "bp", "sp", RootDomain::State, true),
            [0u8; 32],
            "dishonest DigestPort must not leave partial scribbled bytes in space_binding_blake3"
        );
        assert!(bad_dig.calls.load(Ordering::SeqCst) >= 5);
    }
    let bad_dig_lmnkb = DishonestDigest {
        reported_len: usize::MAX,
        scribble_byte: 0xDD,
        fail: false,
        calls: AtomicUsize::new(0),
    };
    let pub_store_tmp = MemoryBlobStore::new();
    let mut ps = PublicRetainedStore::new(0x8000_7777, 1, "MIT", "dig-test", test_cfg(1)).unwrap();
    ps.append_record(
        RetainedRecordInput {
            span_id: 1,
            epoch: 1,
            scope_key: 0,
            generation: 1,
            kind: RetainedRecordKind::Fact,
            payload: b"v",
        },
        &pub_store_tmp,
        &crypto,
        None,
    )
    .expect("append");
    let leaf0 = ps.frontier_at_depth(0)[0].node_blake3;
    let lmnkb_bytes = pub_store_tmp
        .get_blob(&public_retained_blob_key(&leaf0), 65_536)
        .unwrap()
        .unwrap();
    assert!(
        verify_lmnkb_with_port(
            Unclassified::new(lmnkb_bytes.as_slice()),
            &BaseArtifactPolicy::RequireContentHash,
            None,
            &bad_dig_lmnkb,
            &crypto,
        )
        .is_err()
    );
    assert!(bad_dig_lmnkb.calls.load(Ordering::SeqCst) >= 1);

    // 2. Dishonest SigningKeyPort returning invalid sig_len or pk_len -> 0 panics, fail-closed.
    for (pk_len, sig_len) in [
        (32usize, 0usize),
        (32, 32),
        (32, 65),
        (32, 10_000),
        (16, 64),
        (64, 64),
    ] {
        let bad_signer = DishonestSigner {
            pk: vec![0x55u8; pk_len],
            sig: vec![0x66u8; sig_len],
            calls: AtomicUsize::new(0),
        };
        assert!(
            seal_container_sections_with_port(
                CONTAINER_PROFILE_STATE,
                0,
                0,
                0,
                &valid_sec,
                &crypto,
                Some(&bad_signer as &dyn SigningKeyPort),
            )
            .is_err()
        );
        assert!(
            pack_lmnk_bytes_to_lmnkp_with_port(
                starter,
                &[],
                false,
                HashScheme::Blake3,
                &crypto,
                Some(&bad_signer as &dyn SigningKeyPort),
            )
            .is_err()
        );
    }

    // 3. Dishonest AeadCipherPort: bad tag_len (0, 8, 17, usize::MAX) AND sentinel-scribble Err
    //    on seal_in_place & open_in_place across LMSL, LMSR, LMSN (0 panics, 0 canary leaks).
    let l2_payload = Level2ReplayPayload {
        public_base_crc32: 0x11,
        level1_blake3: [0x22u8; 32],
        confined_records: &[],
        opaque_payload: b"replay-secret",
    };
    let rec_dig = compute_opaque_payload_digest(&crypto, b"secret-rec").expect("dig");
    let rec_meta = RetainedRecordMeta {
        span_id: 1,
        epoch: 1,
        scope_key: 0,
        generation: 1,
        kind: RetainedRecordKind::Fact,
        payload_digest: rec_dig,
    };
    let lmsn_recs = [(rec_meta, b"secret-rec".as_slice())];
    let lmsn_in = ConfinedRetainedSealInput::new(0x0500, bind, 0, (1, 1), &[], &lmsn_recs);

    for bad_tag in [0usize, 8, 17, usize::MAX] {
        let aead = DishonestAead {
            tag_len_override: Some(bad_tag),
            fail_seal: false,
            fail_open: false,
            calls: AtomicUsize::new(0),
        };
        assert!(seal_slot_bytes(b"LMNK", SlotId::SlotA, 1, bind, &ring, &aead, &nonces).is_err());
        assert!(seal_level2_replay_snapshot(&l2_payload, &ring, &aead, &nonces).is_err());
        assert!(seal_confined_retained_node(&lmsn_in, &ring, &aead, &nonces).is_err());
        assert!(aead.calls.load(Ordering::SeqCst) >= 3);
    }

    let valid_lmsl =
        seal_slot_bytes(b"LMNK", SlotId::SlotA, 1, bind, &ring, &crypto, &nonces).expect("lmsl");
    let valid_lmsr =
        seal_level2_replay_snapshot(&l2_payload, &ring, &crypto, &nonces).expect("lmsr");
    let valid_lmsn = seal_confined_retained_node(&lmsn_in, &ring, &crypto, &nonces).expect("lmsn");

    let scribble_err_aead = DishonestAead {
        tag_len_override: None,
        fail_seal: true,
        fail_open: true,
        calls: AtomicUsize::new(0),
    };
    let e1 = seal_slot_bytes(
        b"LMNK",
        SlotId::SlotA,
        1,
        bind,
        &ring,
        &scribble_err_aead,
        &nonces,
    )
    .unwrap_err();
    let e2 = unseal_slot_bytes(
        &valid_lmsl,
        SlotId::SlotA,
        bind,
        1,
        &ring,
        &scribble_err_aead,
    )
    .err()
    .expect("open lmsl must fail");
    let e3 = unseal_level2_replay_snapshot(&valid_lmsr, 1, &ring, &scribble_err_aead).unwrap_err();
    let e4 = unseal_confined_retained_node(
        &valid_lmsn,
        1,
        0x0500,
        &bind,
        &ring,
        &scribble_err_aead,
        &crypto,
    )
    .unwrap_err();
    for msg in [
        format!("{e1} {e1:?}"),
        format!("{e2} {e2:?}"),
        format!("{e3} {e3:?}"),
        format!("{e4} {e4:?}"),
    ] {
        assert!(!msg.contains("CANARY_AEAD_LEAK"));
    }
    assert!(scribble_err_aead.calls.load(Ordering::SeqCst) >= 4);

    // 4. TempNonceSource returning Err, all-zero 32 B DEK, or all-zero 24 B wrap/payload nonce
    //    fails closed across LMSL, LMSR, and LMSN.
    for mode in [0u8, 1, 2, 3] {
        let bad_n1 = FaultyNonceSource {
            mode,
            nonce24_calls: AtomicUsize::new(0),
        };
        let bad_n2 = FaultyNonceSource {
            mode,
            nonce24_calls: AtomicUsize::new(0),
        };
        let bad_n3 = FaultyNonceSource {
            mode,
            nonce24_calls: AtomicUsize::new(0),
        };
        assert!(seal_slot_bytes(b"LMNK", SlotId::SlotA, 1, bind, &ring, &crypto, &bad_n1).is_err());
        assert!(seal_level2_replay_snapshot(&l2_payload, &ring, &crypto, &bad_n2).is_err());
        assert!(seal_confined_retained_node(&lmsn_in, &ring, &crypto, &bad_n3).is_err());
    }
}
