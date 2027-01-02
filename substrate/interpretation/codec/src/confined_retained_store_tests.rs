// name: substrate/interpretation/codec/src/confined_retained_store_tests.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unit tests for `ConfinedRetainedStore` write-path `min_seal_scheme` enforcement, ensuring
//! scheme-2 floors reject scheme-1 keys fail-closed across `append_record`, `flush_active_leaf`,
//! and `persist_watermarks_checkpoint` with zero cold blob persistence or RAM mutation.

#![cfg(test)]

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::aead_seal::SealDek;
use crate::confined_retained_store::ConfinedRetainedStore;
use crate::framing::{AeadCipherPort, AeadScheme, CoreCryptoError, DigestPort, HashScheme};
use crate::key_wrap::{
    DekWrapContext, DekWrapError, DekWrapPort, SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305,
    WrapKeyRole, WrappedDek,
};
use crate::path_policy::ValidatedRelKey;
use crate::ports::{
    CounterNonceSource, LocalBlobStore, MemoryBlobStore, SlotKek, StorageError, TempNonceSource,
};
use crate::retained_seal::{
    LMSN_SEAL_SCHEME_XCHACHA20_POLY1305, RetainedRecordKind, RetainedStoreError,
};
use crate::retained_store::{RetainedRecordInput, RetainedStoreConfig};
use crate::state_store::scrub_bytes;

struct DeterministicTestCrypto;

fn fnv_mix(seed: u64, data: &[u8]) -> u64 {
    let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

impl DeterministicTestCrypto {
    fn digest_32(&self, chunks: &[&[u8]]) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (lane, dst) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let mut h = 0x517c_c1b7_2722_0a95u64.wrapping_add((lane as u64).wrapping_mul(0x9e37));
            for c in chunks {
                h = fnv_mix(h, c);
                h = fnv_mix(h, &(c.len() as u64).to_le_bytes());
            }
            dst.copy_from_slice(&h.to_le_bytes());
        }
        out
    }

    fn keystream_xor(&self, key: &[u8], nonce: &[u8], buf: &mut [u8]) {
        for (idx, b) in buf.iter_mut().enumerate() {
            let mask = self.digest_32(&[key, nonce, &(idx as u64).to_le_bytes()]);
            *b ^= mask[idx % 32];
        }
    }

    fn compute_tag(&self, key: &[u8], nonce: &[u8], aad: &[u8], ct: &[u8]) -> [u8; 16] {
        let full = self.digest_32(&[b"tag", key, nonce, aad, ct]);
        let mut tag = [0u8; 16];
        tag.copy_from_slice(&full[..16]);
        tag
    }
}

impl DigestPort for DeterministicTestCrypto {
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
        out[..32].copy_from_slice(&self.digest_32(chunks));
        Ok(need)
    }
}

impl AeadCipherPort for DeterministicTestCrypto {
    fn seal_in_place(
        &self,
        scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        in_out: &mut [u8],
        tag_out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        if key.len() != scheme.key_len()
            || nonce.len() != scheme.nonce_len()
            || tag_out.len() < scheme.tag_len()
        {
            return Err(CoreCryptoError::InvalidLength);
        }
        self.keystream_xor(key, nonce, in_out);
        let tag = self.compute_tag(key, nonce, aad, in_out);
        tag_out[..16].copy_from_slice(&tag);
        Ok(16)
    }

    fn open_in_place(
        &self,
        scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        in_out: &mut [u8],
        tag: &[u8],
    ) -> Result<(), CoreCryptoError> {
        if key.len() != scheme.key_len()
            || nonce.len() != scheme.nonce_len()
            || tag.len() != scheme.tag_len()
        {
            return Err(CoreCryptoError::InvalidLength);
        }
        let expected = self.compute_tag(key, nonce, aad, in_out);
        if expected != tag {
            return Err(CoreCryptoError::AuthenticationFailed);
        }
        self.keystream_xor(key, nonce, in_out);
        Ok(())
    }
}

struct Scheme2TestWrap([u8; 32]);

impl DekWrapPort for Scheme2TestWrap {
    fn seal_scheme_id(&self) -> u16 {
        SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305
    }

    fn supports_role(&self, role: WrapKeyRole) -> bool {
        role == WrapKeyRole::Primary
    }

    fn wrap_dek(
        &self,
        dek: &SealDek,
        ctx: &DekWrapContext,
        aead: &dyn AeadCipherPort,
        nonces: &dyn TempNonceSource,
    ) -> Result<WrappedDek, DekWrapError> {
        let n = nonces.next_nonce_24()?;
        let mut ct = *dek.as_bytes();
        let mut tag = [0u8; 16];
        aead.seal_in_place(
            AeadScheme::XChaCha20Poly1305,
            &self.0,
            &n,
            ctx.canonical_aad(),
            &mut ct,
            &mut tag,
        )
        .map_err(|e| DekWrapError::Crypto(e.into()))?;
        let mut raw = Vec::with_capacity(72);
        raw.extend_from_slice(&n);
        raw.extend_from_slice(&ct);
        raw.extend_from_slice(&tag);
        WrappedDek::try_new(raw)
    }

    fn unwrap_dek(
        &self,
        wrapped: &WrappedDek,
        ctx: &DekWrapContext,
        aead: &dyn AeadCipherPort,
    ) -> Result<SealDek, DekWrapError> {
        let b = wrapped.as_bytes();
        if b.len() != 72 {
            return Err(DekWrapError::InvalidWrappedDek);
        }
        let mut n = [0u8; 24];
        n.copy_from_slice(&b[0..24]);
        let mut pt = [0u8; 32];
        pt.copy_from_slice(&b[24..56]);
        if aead
            .open_in_place(
                AeadScheme::XChaCha20Poly1305,
                &self.0,
                &n,
                ctx.canonical_aad(),
                &mut pt,
                &b[56..72],
            )
            .is_err()
        {
            scrub_bytes(&mut pt);
            return Err(DekWrapError::AuthenticationFailed);
        }
        SealDek::from_bytes_zeroizing(&mut pt).map_err(|_| DekWrapError::AuthenticationFailed)
    }
}

struct CountingBlobStore {
    inner: MemoryBlobStore,
    puts: AtomicUsize,
}

impl CountingBlobStore {
    fn new() -> Self {
        Self {
            inner: MemoryBlobStore::new(),
            puts: AtomicUsize::new(0),
        }
    }

    fn put_count(&self) -> usize {
        self.puts.load(Ordering::SeqCst)
    }
}

impl LocalBlobStore for CountingBlobStore {
    fn put_blob(&self, key: &ValidatedRelKey, bytes: &[u8]) -> Result<(), StorageError> {
        self.puts.fetch_add(1, Ordering::SeqCst);
        self.inner.put_blob(key, bytes)
    }

    fn get_blob(
        &self,
        key: &ValidatedRelKey,
        max_bytes: u64,
    ) -> Result<Option<Vec<u8>>, StorageError> {
        self.inner.get_blob(key, max_bytes)
    }

    fn delete_blob(&self, key: &ValidatedRelKey) -> Result<(), StorageError> {
        self.inner.delete_blob(key)
    }
}

#[test]
fn write_paths_enforce_min_seal_scheme_floor_and_prevent_scheme1_downgrade_writes() {
    let crypto = DeterministicTestCrypto;
    let nonces = CounterNonceSource::new(711);
    let mut raw_k1 = [0x44u8; 32];
    let kek1 = SlotKek::from_bytes_zeroizing(&mut raw_k1).expect("kek1");
    let wrap2 = Scheme2TestWrap([0x66u8; 32]);
    let space_bind = [0xA2u8; 32];
    let cfg = RetainedStoreConfig {
        leaf_record_capacity: 2,
        max_expand_nodes_per_turn: 4,
        max_expand_bytes_per_turn: 4096,
        max_stored_nodes: 16,
    };

    let blobs = CountingBlobStore::new();
    let mut store = ConfinedRetainedStore::new(0x9901, space_bind, cfg)
        .expect("init")
        .with_min_seal_scheme(SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305)
        .expect("raise floor to scheme 2");

    let expected_err = RetainedStoreError::SealSchemeDowngrade {
        min_required: SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305,
        found: LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
    };

    // 1. `append_record` rejects Scheme-1 key even before leaf flush, with zero state mutation.
    assert_eq!(
        store
            .append_record(
                RetainedRecordInput {
                    span_id: 1,
                    epoch: 1,
                    scope_key: 7,
                    generation: 1,
                    kind: RetainedRecordKind::Fact,
                    payload: b"must-not-write-s1",
                },
                &blobs,
                &kek1,
                &crypto,
                &crypto,
                &nonces,
            )
            .unwrap_err(),
        expected_err
    );
    assert_eq!(store.total_records_appended(), 0);
    assert_eq!(store.total_nodes_stored(), 0);
    assert_eq!(blobs.put_count(), 0);

    // 2. `flush_active_leaf` rejects Scheme-1 key even on empty active leaf and after buffering.
    assert_eq!(
        store
            .flush_active_leaf(&blobs, &kek1, &crypto, &crypto, &nonces)
            .unwrap_err(),
        expected_err
    );
    assert_eq!(
        store
            .append_record(
                RetainedRecordInput {
                    span_id: 2,
                    epoch: 2,
                    scope_key: 7,
                    generation: 2,
                    kind: RetainedRecordKind::Fact,
                    payload: b"buffered-under-s2",
                },
                &blobs,
                &wrap2,
                &crypto,
                &crypto,
                &nonces,
            )
            .expect("buffer under scheme 2"),
        0
    );
    assert_eq!(
        store
            .flush_active_leaf(&blobs, &kek1, &crypto, &crypto, &nonces)
            .unwrap_err(),
        expected_err
    );
    assert_eq!(blobs.put_count(), 0);

    // 3. `persist_watermarks_checkpoint` rejects Scheme-1 key fail-closed with zero blobs written.
    store.release_depth1_mask_scope(7, 3).expect("mask scope");
    assert_eq!(
        store
            .persist_watermarks_checkpoint(&blobs, &kek1, &crypto, &nonces)
            .unwrap_err(),
        expected_err
    );
    assert_eq!(blobs.put_count(), 0);

    // 4. Switching to Scheme-2 key flushes and persists cleanly, and round-trips under scheme 2.
    assert_eq!(
        store
            .flush_active_leaf(&blobs, &wrap2, &crypto, &crypto, &nonces)
            .expect("flush under scheme 2"),
        1
    );
    store
        .persist_watermarks_checkpoint(&blobs, &wrap2, &crypto, &nonces)
        .expect("persist watermarks under scheme 2");
    assert!(blobs.put_count() >= 2);
}
