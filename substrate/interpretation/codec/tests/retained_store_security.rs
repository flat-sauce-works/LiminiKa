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

use std::sync::atomic::{AtomicUsize, Ordering};

use liminika_codec::retained_checkpoint::public_retained_watermark_key;
use liminika_codec::{
    AeadCipherPort, BaseArtifactError, BaseArtifactPolicy, ConfinedRetainedSealInput,
    ConfinedRetainedStore, CounterNonceSource, CryptoError, DigestPort, IntegrityError,
    LocalBlobStore, MemoryBlobStore, PUBLIC_KEY_BYTES, PublicRetainedSigner, PublicRetainedStore,
    RetainedRecordInput, RetainedRecordKind, RetainedRecordMeta, RetainedStoreConfig,
    RetainedStoreError, SIGNATURE_BYTES, SignatureVerifierPort, SigningKeyPort, SlotKek,
    StorageError, VerifyingPublicKey, compute_opaque_payload_digest, public_retained_blob_key,
    seal_confined_retained_node,
};
use liminika_core::{AeadScheme, CoreCryptoError, HashScheme, SigScheme, compute_crc32_ieee};

struct StubCrypto;

impl DigestPort for StubCrypto {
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
        out[..need].fill(0);
        let mut h0 = 0x1122_3344u32;
        let mut h1 = 0x5566_7788u32;
        let mut h2 = 0x99AA_BBCCu32;
        let mut h3 = 0xDDEE_FF01u32;
        for (ci, &chunk) in chunks.iter().enumerate() {
            let c = compute_crc32_ieee(chunk);
            h0 = h0.rotate_left(5) ^ c ^ (ci as u32);
            h1 = h1
                .wrapping_add(c.rotate_right(3))
                .wrapping_add(chunk.len() as u32);
            for (bi, &b) in chunk.iter().enumerate() {
                h2 = h2.wrapping_mul(31).wrapping_add(u32::from(b) ^ (bi as u32));
                h3 = h3.rotate_left(7) ^ u32::from(b);
            }
        }
        let words = [
            h0,
            h1,
            h2,
            h3,
            h0 ^ h2,
            h1 ^ h3,
            h0.wrapping_add(h1),
            h2 ^ h3,
        ];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        Ok(need)
    }
}

impl SignatureVerifierPort for StubCrypto {
    fn validate_public_key(
        &self,
        scheme: SigScheme,
        public_key: &[u8],
    ) -> Result<(), CoreCryptoError> {
        if public_key.len() != scheme.public_key_len() || public_key.iter().all(|&b| b == 0) {
            return Err(CoreCryptoError::InvalidKey);
        }
        Ok(())
    }

    fn verify_strict(
        &self,
        scheme: SigScheme,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), CoreCryptoError> {
        self.validate_public_key(scheme, public_key)?;
        if signature.len() != scheme.signature_len() {
            return Err(CoreCryptoError::InvalidLength);
        }
        let mut digest = [0u8; 32];
        let _ = self.digest_chunks(HashScheme::Blake3, &[public_key, message], &mut digest)?;
        if signature[..32] != digest || signature[32..64] != digest {
            return Err(CoreCryptoError::SignatureVerificationFailed);
        }
        Ok(())
    }
}

impl AeadCipherPort for StubCrypto {
    fn seal_in_place(
        &self,
        scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buffer: &mut [u8],
        tag_out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        if key.len() != scheme.key_len() {
            return Err(CoreCryptoError::InvalidKey);
        }
        if nonce.len() != scheme.nonce_len() {
            return Err(CoreCryptoError::InvalidNonce);
        }
        if tag_out.len() < scheme.tag_len() {
            return Err(CoreCryptoError::BufferTooSmall);
        }
        let mut ks = [0u8; 32];
        let _ = self.digest_chunks(HashScheme::Blake3, &[b"KS", key, nonce], &mut ks)?;
        for (i, b) in buffer.iter_mut().enumerate() {
            *b ^= ks[i % 32] ^ (i as u8);
        }
        let mut tag_full = [0u8; 32];
        let _ = self.digest_chunks(
            HashScheme::Blake3,
            &[b"MAC", key, nonce, aad, buffer],
            &mut tag_full,
        )?;
        tag_out[..16].copy_from_slice(&tag_full[..16]);
        Ok(16)
    }

    fn open_in_place(
        &self,
        scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buffer: &mut [u8],
        tag: &[u8],
    ) -> Result<(), CoreCryptoError> {
        if key.len() != scheme.key_len() {
            return Err(CoreCryptoError::InvalidKey);
        }
        if nonce.len() != scheme.nonce_len() {
            return Err(CoreCryptoError::InvalidNonce);
        }
        if tag.len() != scheme.tag_len() {
            return Err(CoreCryptoError::InvalidLength);
        }
        let mut tag_full = [0u8; 32];
        let _ = self.digest_chunks(
            HashScheme::Blake3,
            &[b"MAC", key, nonce, aad, buffer],
            &mut tag_full,
        )?;
        if tag_full[..16] != *tag {
            return Err(CoreCryptoError::AuthenticationFailed);
        }
        let mut ks = [0u8; 32];
        let _ = self.digest_chunks(HashScheme::Blake3, &[b"KS", key, nonce], &mut ks)?;
        for (i, b) in buffer.iter_mut().enumerate() {
            *b ^= ks[i % 32] ^ (i as u8);
        }
        Ok(())
    }
}

struct StubSigner([u8; PUBLIC_KEY_BYTES]);

impl SigningKeyPort for StubSigner {
    fn scheme(&self) -> SigScheme {
        SigScheme::Ed25519
    }

    fn verifying_key_bytes(&self) -> &[u8] {
        &self.0
    }

    fn sign_message(&self, message: &[u8]) -> Result<Vec<u8>, CryptoError> {
        let crypto = StubCrypto;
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
    let crypto = StubCrypto;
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
    let crypto = StubCrypto;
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
    let crypto = StubCrypto;
    let nonces = CounterNonceSource::new(0x5544_3322);
    let mut raw_kek = [0x6Bu8; 32];
    let kek = SlotKek::from_bytes_zeroizing(&mut raw_kek).expect("kek");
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
    let crypto = StubCrypto;
    let nonces = CounterNonceSource::new(0xD16E_5700);
    let mut raw_kek = [0xD1u8; 32];
    let kek = SlotKek::from_bytes_zeroizing(&mut raw_kek).expect("kek");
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
