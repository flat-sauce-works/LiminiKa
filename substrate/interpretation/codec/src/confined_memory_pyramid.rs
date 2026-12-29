// name: substrate/interpretation/codec/src/confined_memory_pyramid.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Confined-zone `4^d` folded long-term memory pyramid backed strictly by orthogonal `LMM2` AEAD
//! envelopes in [`LocalBlobStore`] (`0 unsafe`, `0 float`, `0 std::fs`, `0` external deps,
//! WASM-compatible).
//!
//! Enforces `EA-04` move-only full-capacity `Drop` scrubbing, 3-depth `Release` (Depth 1 scope
//! mask, Depth 2 RAM scrub, Depth 3 cold `delete_blob` before RAM scrub), and irreversible
//! `BroadcastProfile` lockout.
//!
//! ```compile_fail,E0599
//! use liminika_codec::ConfinedMemoryPyramid;
//!
//! fn cannot_clone(p: ConfinedMemoryPyramid) {
//!     let _ = p.clone();
//! }
//! ```

use core::hint::black_box;
use core::sync::atomic::{Ordering, compiler_fence};
use std::collections::BTreeMap;
use std::fmt;

use crate::framing::{AeadCipherPort, DigestPort};
use crate::memory_pyramid::{
    ConfinedExpansionSummary, MEMORY_PYRAMID_WIDTH, MemoryNodeRef, MemoryPyramidConfig,
    MemoryRecordInput, ScopeWatermark, confined_memory_blob_key, update_watermarks_from_meta,
};
use crate::memory_seal::{
    ConfinedMemoryNode, ConfinedMemorySealInput, ConfinedRecordSlot, LMM2_MAX_ENVELOPE_BYTES,
    LMM2_SEAL_SCHEME_XCHACHA20_POLY1305, MAX_MEMORY_PYRAMID_DEPTH, MemoryNodeDigest,
    MemoryPyramidError, MemoryRecordKind, MemoryRecordMeta, compute_opaque_payload_digest,
    seal_confined_memory_node, unseal_confined_memory_node,
};
use crate::ports::{LocalBlobStore, SlotKek, TempNonceSource, ct_eq_32};
use crate::state_store::{ScrubVecGuard, scrub_bytes, scrub_vec_capacity};

struct ConfinedExpandState<'a> {
    store: &'a dyn LocalBlobStore,
    kek: &'a SlotKek,
    aead: &'a dyn AeadCipherPort,
    digest_port: &'a dyn DigestPort,
    cumulative_bytes: usize,
    opened_leaves: Vec<ConfinedMemoryNode>,
}

/// Move-only, redacted, `EA-04` full-capacity `Drop`-scrubbing batch of decrypted
/// [`ConfinedMemoryNode`] leaves returned by [`ConfinedMemoryPyramid::expand_nodes`].
pub struct ConfinedExpansionBatch {
    nodes: Vec<ConfinedMemoryNode>,
    summary: ConfinedExpansionSummary,
}

impl ConfinedExpansionBatch {
    /// Returns the number of decrypted leaf nodes in this batch.
    #[inline(always)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` when zero leaf nodes were opened.
    #[inline(always)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Borrows the decrypted [`ConfinedMemoryNode`] at `index`, if present.
    #[inline(always)]
    #[must_use]
    pub fn node_at(&self, index: usize) -> Option<&ConfinedMemoryNode> {
        self.nodes.get(index)
    }

    /// Returns the scalar expansion summary counts.
    #[inline(always)]
    #[must_use]
    pub const fn summary(&self) -> ConfinedExpansionSummary {
        self.summary
    }

    /// Deterministically zeroes every owned [`ConfinedMemoryNode`] in place.
    pub fn zero_scrub(&mut self) {
        for node in &mut self.nodes {
            node.zero_scrub();
        }
        self.nodes.clear();
        compiler_fence(Ordering::SeqCst);
    }
}

impl fmt::Debug for ConfinedExpansionBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedExpansionBatch([REDACTED])")
    }
}

impl Drop for ConfinedExpansionBatch {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

/// Move-only, redacted, `EA-04` full-capacity `Drop`-scrubbing confined `4^d` folded memory
/// pyramid backed strictly by orthogonal `LMM2` AEAD envelopes in [`LocalBlobStore`].
pub struct ConfinedMemoryPyramid {
    domain_tag: u64,
    space_binding_blake3: [u8; 32],
    config: MemoryPyramidConfig,
    active_leaf: Vec<ConfinedRecordSlot>,
    frontier: Vec<Vec<MemoryNodeRef>>,
    leaf_index: Vec<MemoryNodeRef>,
    persisted_blob_keys: Vec<String>,
    scope_watermarks: BTreeMap<u64, ScopeWatermark>,
    total_nodes_stored: usize,
    total_records_appended: u64,
    broadcast_locked: bool,
}

impl ConfinedMemoryPyramid {
    /// Creates an empty confined `4^d` memory pyramid bound to `(domain_tag,
    /// space_binding_blake3)`.
    ///
    /// # Errors
    /// Returns [`MemoryPyramidError::LimitExceeded`] if `config` fails validation.
    pub fn new(
        domain_tag: u64,
        space_binding_blake3: [u8; 32],
        config: MemoryPyramidConfig,
    ) -> Result<Self, MemoryPyramidError> {
        config.validate()?;
        Ok(Self {
            domain_tag,
            space_binding_blake3,
            config,
            active_leaf: Vec::with_capacity(config.leaf_record_capacity),
            frontier: vec![Vec::new(); usize::from(MAX_MEMORY_PYRAMID_DEPTH) + 1],
            leaf_index: Vec::new(),
            persisted_blob_keys: Vec::new(),
            scope_watermarks: BTreeMap::new(),
            total_nodes_stored: 0,
            total_records_appended: 0,
            broadcast_locked: false,
        })
    }

    /// Returns `true` when irreversible `BroadcastProfile` lockout has been latched.
    #[inline(always)]
    #[must_use]
    pub const fn is_broadcast_locked(&self) -> bool {
        self.broadcast_locked
    }

    /// Returns total persisted confined `LMM2` nodes currently tracked.
    #[inline(always)]
    #[must_use]
    pub const fn total_nodes_stored(&self) -> usize {
        self.total_nodes_stored
    }

    /// Returns count of currently buffered confined active-leaf records.
    #[inline(always)]
    #[must_use]
    pub fn active_leaf_len(&self) -> usize {
        self.active_leaf.len()
    }

    /// Returns the total active frontier node reference count across all depths.
    #[must_use]
    pub fn frontier_ref_count(&self) -> usize {
        self.frontier.iter().map(Vec::len).sum()
    }

    /// Returns the count of tracked cold leaf nodes (`0` when broadcast-locked).
    #[inline(always)]
    #[must_use]
    pub fn leaf_count(&self) -> usize {
        if self.broadcast_locked {
            0
        } else {
            self.leaf_index.len()
        }
    }

    /// Returns the `index`-th tracked cold leaf BLAKE3 digest (`None` when broadcast-locked or out
    /// of bounds).
    #[inline(always)]
    #[must_use]
    pub fn leaf_digest_at(&self, index: usize) -> Option<MemoryNodeDigest> {
        if self.broadcast_locked {
            return None;
        }
        self.leaf_index
            .get(index)
            .map(|r| MemoryNodeDigest(r.node_blake3))
    }

    /// Appends one confined opaque record, automatically sealing full leaves and `4^d` rollups
    /// as orthogonal `LMM2` envelopes in `store`.
    ///
    /// # Errors
    /// Returns [`MemoryPyramidError::BroadcastLockoutActive`] if broadcast-locked, or any seal /
    /// limit / storage error.
    pub fn append_record(
        &mut self,
        input: MemoryRecordInput<'_>,
        store: &dyn LocalBlobStore,
        kek: &SlotKek,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<usize, MemoryPyramidError> {
        if self.broadcast_locked {
            return Err(MemoryPyramidError::BroadcastLockoutActive);
        }
        if input.payload.len() > self.config.max_expand_bytes_per_turn {
            return Err(MemoryPyramidError::LimitExceeded);
        }
        let payload_digest = compute_opaque_payload_digest(digest_port, input.payload)?;
        let meta = MemoryRecordMeta {
            span_id: input.span_id,
            epoch: input.epoch,
            scope_key: input.scope_key,
            generation: input.generation,
            kind: input.kind,
            payload_digest,
        };
        update_watermarks_from_meta(&mut self.scope_watermarks, &meta);
        self.active_leaf.push(ConfinedRecordSlot {
            meta,
            payload: input.payload.to_vec(),
        });
        self.total_records_appended = self.total_records_appended.saturating_add(1);

        if self.active_leaf.len() >= self.config.leaf_record_capacity {
            self.flush_active_leaf(store, kek, aead, digest_port, nonce_source)
        } else {
            Ok(0)
        }
    }

    /// Flushes any buffered confined records into a sealed `LMM2` cold blob and performs
    /// deterministic `4^d` rollups, returning the count of newly sealed nodes.
    ///
    /// # Errors
    /// Returns [`MemoryPyramidError`] on broadcast lockout, ceiling, sealing, or storage failure.
    pub fn flush_active_leaf(
        &mut self,
        store: &dyn LocalBlobStore,
        kek: &SlotKek,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<usize, MemoryPyramidError> {
        if self.broadcast_locked {
            return Err(MemoryPyramidError::BroadcastLockoutActive);
        }
        if self.active_leaf.is_empty() {
            return Ok(0);
        }
        if self.total_nodes_stored >= self.config.max_stored_nodes {
            return Err(MemoryPyramidError::LimitExceeded);
        }
        let min_epoch = self
            .active_leaf
            .iter()
            .map(|r| r.meta.epoch)
            .min()
            .unwrap_or(0);
        let max_epoch = self
            .active_leaf
            .iter()
            .map(|r| r.meta.epoch)
            .max()
            .unwrap_or(0);
        let borrowed: Vec<(MemoryRecordMeta, &[u8])> = self
            .active_leaf
            .iter()
            .map(|r| (r.meta, r.payload.as_slice()))
            .collect();
        let seal_in = ConfinedMemorySealInput {
            domain_tag: self.domain_tag,
            space_binding_blake3: self.space_binding_blake3,
            depth: 0,
            min_epoch,
            max_epoch,
            child_digests: &[],
            records: &borrowed,
        };
        let sealed = seal_confined_memory_node(&seal_in, kek, aead, nonce_source)?;
        let node_blake3 = compute_opaque_payload_digest(digest_port, &sealed)?;
        let key = confined_memory_blob_key(&node_blake3);
        store.put_blob(&key, &sealed)?;

        let rec_count = self.active_leaf.len() as u32;
        self.scrub_active_leaf_only();
        self.persisted_blob_keys.push(key);
        let leaf_ref = MemoryNodeRef {
            depth: 0,
            min_epoch,
            max_epoch,
            domain_tag: self.domain_tag,
            node_blake3,
            record_count: rec_count,
        };
        self.leaf_index.push(leaf_ref);
        self.frontier[0].push(leaf_ref);
        self.total_nodes_stored = self.total_nodes_stored.saturating_add(1);

        let mut created = 1usize;
        self.fold_confined_levels(store, kek, aead, digest_port, nonce_source, &mut created)?;
        Ok(created)
    }

    fn fold_confined_levels(
        &mut self,
        store: &dyn LocalBlobStore,
        kek: &SlotKek,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
        nonce_source: &dyn TempNonceSource,
        created: &mut usize,
    ) -> Result<(), MemoryPyramidError> {
        let mut depth = 0usize;
        while depth < usize::from(MAX_MEMORY_PYRAMID_DEPTH)
            && self.frontier[depth].len() >= MEMORY_PYRAMID_WIDTH
        {
            if self.total_nodes_stored >= self.config.max_stored_nodes {
                return Err(MemoryPyramidError::LimitExceeded);
            }
            let children: [MemoryNodeRef; MEMORY_PYRAMID_WIDTH] = [
                self.frontier[depth][0],
                self.frontier[depth][1],
                self.frontier[depth][2],
                self.frontier[depth][3],
            ];
            let child_digests: [[u8; 32]; MEMORY_PYRAMID_WIDTH] = [
                children[0].node_blake3,
                children[1].node_blake3,
                children[2].node_blake3,
                children[3].node_blake3,
            ];
            let min_epoch = children.iter().map(|c| c.min_epoch).min().unwrap_or(0);
            let max_epoch = children.iter().map(|c| c.max_epoch).max().unwrap_or(0);
            let total_records: u32 = children
                .iter()
                .fold(0u32, |acc, c| acc.saturating_add(c.record_count));
            let next_depth = (depth + 1) as u8;
            let seal_in = ConfinedMemorySealInput {
                domain_tag: self.domain_tag,
                space_binding_blake3: self.space_binding_blake3,
                depth: next_depth,
                min_epoch,
                max_epoch,
                child_digests: &child_digests,
                records: &[],
            };
            let sealed = seal_confined_memory_node(&seal_in, kek, aead, nonce_source)?;
            let node_blake3 = compute_opaque_payload_digest(digest_port, &sealed)?;
            let key = confined_memory_blob_key(&node_blake3);
            store.put_blob(&key, &sealed)?;

            let parent_ref = MemoryNodeRef {
                depth: next_depth,
                min_epoch,
                max_epoch,
                domain_tag: self.domain_tag,
                node_blake3,
                record_count: total_records,
            };
            self.persisted_blob_keys.push(key);
            self.frontier[depth].drain(0..MEMORY_PYRAMID_WIDTH);
            self.frontier[depth + 1].push(parent_ref);
            self.total_nodes_stored = self.total_nodes_stored.saturating_add(1);
            *created = created.saturating_add(1);
            depth += 1;
        }
        Ok(())
    }

    /// Atomically verifies and decrypts `1..=max_expand_nodes_per_turn` confined `LMM2` node
    /// digests from `store`, enforcing strict descending depth, dual `(domain_tag,
    /// space_binding_blake3)` AAD binding, cumulative byte caps, and structural scope revocation.
    ///
    /// # Errors
    /// Returns [`MemoryPyramidError`] on broadcast lockout, missing/I/O, tamper, scheme downgrade,
    /// cross-domain/cross-space mismatch, cycle, or cap violation.
    pub fn expand_nodes(
        &self,
        target_digests: &[[u8; 32]],
        store: &dyn LocalBlobStore,
        kek: &SlotKek,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
    ) -> Result<ConfinedExpansionBatch, MemoryPyramidError> {
        if self.broadcast_locked {
            return Err(MemoryPyramidError::BroadcastLockoutActive);
        }
        if target_digests.len() > self.config.max_expand_nodes_per_turn {
            return Err(MemoryPyramidError::LimitExceeded);
        }

        let mut state = ConfinedExpandState {
            store,
            kek,
            aead,
            digest_port,
            cumulative_bytes: 0,
            opened_leaves: Vec::new(),
        };
        for &digest in target_digests {
            self.expand_confined_recursive(digest, None, &mut state)?;
        }

        let mut active_records = 0usize;
        let mut filtered_out_count = 0usize;
        for node in &state.opened_leaves {
            for idx in 0..node.record_count() {
                if let Some(meta) = node.record_meta_at(idx) {
                    match meta.kind {
                        MemoryRecordKind::RevocationTombstone => {
                            filtered_out_count = filtered_out_count.saturating_add(1);
                        }
                        MemoryRecordKind::Constraint if meta.scope_key != 0 => {
                            let keep = self
                                .scope_watermarks
                                .get(&meta.scope_key)
                                .is_none_or(|wm| wm.allows_constraint(meta.generation));
                            if keep {
                                active_records = active_records.saturating_add(1);
                            } else {
                                filtered_out_count = filtered_out_count.saturating_add(1);
                            }
                        }
                        MemoryRecordKind::Fact | MemoryRecordKind::Constraint => {
                            active_records = active_records.saturating_add(1);
                        }
                    }
                }
            }
        }

        let summary = ConfinedExpansionSummary {
            leaf_nodes_opened: state.opened_leaves.len(),
            active_records,
            filtered_out_count,
            total_payload_bytes: state.cumulative_bytes,
        };
        Ok(ConfinedExpansionBatch {
            nodes: state.opened_leaves,
            summary,
        })
    }

    fn expand_confined_recursive(
        &self,
        expected_digest: [u8; 32],
        parent_depth: Option<u8>,
        state: &mut ConfinedExpandState<'_>,
    ) -> Result<(), MemoryPyramidError> {
        let key = confined_memory_blob_key(&expected_digest);
        let Some(raw_bytes) = state.store.get_blob(&key, LMM2_MAX_ENVELOPE_BYTES)? else {
            return Err(MemoryPyramidError::MissingNode);
        };
        let raw = ScrubVecGuard::new(raw_bytes);
        let actual_digest = compute_opaque_payload_digest(state.digest_port, &raw)?;
        if !ct_eq_32(&actual_digest, &expected_digest) {
            return Err(MemoryPyramidError::DigestMismatch);
        }
        let node = unseal_confined_memory_node(
            &raw,
            LMM2_SEAL_SCHEME_XCHACHA20_POLY1305,
            self.domain_tag,
            &self.space_binding_blake3,
            state.kek,
            state.aead,
            state.digest_port,
        )?;
        drop(raw);

        if let Some(p_depth) = parent_depth
            && node.depth() >= p_depth
        {
            return Err(MemoryPyramidError::CycleOrDepthViolation);
        }

        if node.depth() == 0 {
            if state.opened_leaves.len() >= self.config.max_expand_nodes_per_turn {
                return Err(MemoryPyramidError::LimitExceeded);
            }
            state.cumulative_bytes = state
                .cumulative_bytes
                .checked_add(node.total_payload_bytes())
                .ok_or(MemoryPyramidError::LimitExceeded)?;
            if state.cumulative_bytes > self.config.max_expand_bytes_per_turn {
                return Err(MemoryPyramidError::LimitExceeded);
            }
            state.opened_leaves.push(node);
            return Ok(());
        }

        let child_count = usize::from(node.child_count());
        let parent_d = node.depth();
        for idx in 0..child_count {
            if let Some(child_digest) = node.child_digest_at(idx) {
                self.expand_confined_recursive(child_digest.0, Some(parent_d), state)?;
            }
        }
        Ok(())
    }

    /// **Depth 1 Release (Cognitive Mask)**: marks `scope_key` revoked up to `generation` without
    /// erasing persisted encrypted cold blobs.
    ///
    /// # Errors
    /// Returns [`MemoryPyramidError::BroadcastLockoutActive`] if broadcast-locked.
    pub fn release_depth1_mask_scope(
        &mut self,
        scope_key: u64,
        generation: u64,
    ) -> Result<(), MemoryPyramidError> {
        if self.broadcast_locked {
            return Err(MemoryPyramidError::BroadcastLockoutActive);
        }
        if scope_key != 0 {
            self.scope_watermarks
                .entry(scope_key)
                .and_modify(|wm| wm.observe(generation, MemoryRecordKind::RevocationTombstone))
                .or_insert(ScopeWatermark {
                    latest_generation: generation,
                    revoked: true,
                });
        }
        Ok(())
    }

    /// **Depth 2 Release (RAM Scrub)**: deterministically scrubs all active RAM confined record
    /// buffers in place while keeping encrypted cold blobs untouched.
    pub fn release_depth2_scrub_ram(&mut self) {
        self.scrub_active_leaf_only();
    }

    /// **Depth 3 Release (Persistent Purge)**: deletes every tracked cold `LMM2` blob from
    /// `store` **before** irreversibly scrubbing all RAM state, frontiers, and watermarks.
    ///
    /// # Errors
    /// Returns the first [`MemoryPyramidError`] encountered while deleting cold blobs (RAM is
    /// still unconditionally scrubbed).
    pub fn release_depth3_purge_persistent(
        &mut self,
        store: &dyn LocalBlobStore,
    ) -> Result<usize, MemoryPyramidError> {
        let mut deleted = 0usize;
        let mut first_err: Option<MemoryPyramidError> = None;
        for key in &self.persisted_blob_keys {
            match store.delete_blob(key) {
                Ok(()) => deleted = deleted.saturating_add(1),
                Err(err) if first_err.is_none() => first_err = Some(MemoryPyramidError::from(err)),
                Err(_) => {}
            }
        }
        self.zero_scrub();
        match first_err {
            Some(err) => Err(err),
            None => Ok(deleted),
        }
    }

    /// Latches irreversible `BroadcastProfile` lockout and immediately scrubs all confined RAM
    /// buffers, frontiers, and scope watermarks (`0` unlock path).
    pub fn lock_broadcast_irreversible(&mut self) {
        self.broadcast_locked = true;
        self.zero_scrub();
    }

    fn scrub_active_leaf_only(&mut self) {
        for slot in &mut self.active_leaf {
            slot.zero_scrub();
        }
        self.active_leaf.clear();
        compiler_fence(Ordering::SeqCst);
    }

    /// Deterministically zeroes all confined RAM buffers, node references, keys, and scalar state
    /// (`black_box` + `SeqCst` compiler fence).
    pub fn zero_scrub(&mut self) {
        self.scrub_active_leaf_only();
        for level in &mut self.frontier {
            for r in level.iter_mut() {
                scrub_bytes(&mut r.node_blake3);
                r.min_epoch = black_box(0u64);
                r.max_epoch = black_box(0u64);
            }
            level.clear();
        }
        for r in &mut self.leaf_index {
            scrub_bytes(&mut r.node_blake3);
        }
        self.leaf_index.clear();
        for key in &mut self.persisted_blob_keys {
            let mut bytes = core::mem::take(key).into_bytes();
            scrub_vec_capacity(&mut bytes);
        }
        self.persisted_blob_keys.clear();
        self.scope_watermarks.clear();
        self.total_nodes_stored = black_box(0usize);
        self.total_records_appended = black_box(0u64);
        compiler_fence(Ordering::SeqCst);
    }
}

impl fmt::Debug for ConfinedMemoryPyramid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedMemoryPyramid([REDACTED])")
    }
}

impl Drop for ConfinedMemoryPyramid {
    fn drop(&mut self) {
        scrub_bytes(&mut self.space_binding_blake3);
        self.zero_scrub();
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ConfinedExpansionBatch>();
    assert_send_sync::<ConfinedMemoryPyramid>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_artifact::BaseArtifactError;
    use crate::framing::{AeadScheme, CoreCryptoError, HashScheme};
    use crate::ports::{CounterNonceSource, CryptoError, MemoryBlobStore, StorageError};

    struct TestConfinedCrypto;

    fn fnv_mix(seed: u64, data: &[u8]) -> u64 {
        let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
        for &b in data {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h
    }

    impl TestConfinedCrypto {
        fn digest_32(&self, chunks: &[&[u8]]) -> [u8; 32] {
            let mut out = [0u8; 32];
            for (lane, dst) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let mut h =
                    0x517c_c1b7_2722_0a95u64.wrapping_add((lane as u64).wrapping_mul(0x9e37));
                for c in chunks {
                    h = fnv_mix(h, c);
                    h = fnv_mix(h, &(c.len() as u64).to_le_bytes());
                }
                dst.copy_from_slice(&h.to_le_bytes());
            }
            out
        }
    }

    impl DigestPort for TestConfinedCrypto {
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

    impl AeadCipherPort for TestConfinedCrypto {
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
            let ks = self.digest_32(&[b"KS", key, nonce]);
            for (i, b) in buffer.iter_mut().enumerate() {
                *b ^= ks[i % 32] ^ ((i.wrapping_mul(29)) as u8);
            }
            let mac = self.digest_32(&[b"MAC", key, nonce, aad, buffer]);
            tag_out[..16].copy_from_slice(&mac[..16]);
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
            let mac = self.digest_32(&[b"MAC", key, nonce, aad, buffer]);
            if mac[..16] != *tag {
                scrub_bytes(buffer);
                return Err(CoreCryptoError::AuthenticationFailed);
            }
            let ks = self.digest_32(&[b"KS", key, nonce]);
            for (i, b) in buffer.iter_mut().enumerate() {
                *b ^= ks[i % 32] ^ ((i.wrapping_mul(29)) as u8);
            }
            Ok(())
        }
    }

    struct FailingDeleteStore;
    impl LocalBlobStore for FailingDeleteStore {
        fn put_blob(&self, _: &str, _: &[u8]) -> Result<(), StorageError> {
            Err(StorageError::TransientIo(std::io::ErrorKind::Interrupted))
        }
        fn get_blob(&self, _: &str, _: u64) -> Result<Option<Vec<u8>>, StorageError> {
            Err(StorageError::TransientIo(std::io::ErrorKind::NotFound))
        }
        fn delete_blob(&self, _: &str) -> Result<(), StorageError> {
            Err(StorageError::PathGuard(
                crate::path_policy::PathGuardError::EmptyPath,
            ))
        }
    }

    #[test]
    fn confined_pyramid_three_depth_release_and_broadcast_lockout_and_all_error_variants() {
        let crypto = TestConfinedCrypto;
        let nonces = CounterNonceSource::new(101);
        let store = MemoryBlobStore::new();
        let mut raw_kek = [0x6Bu8; 32];
        let kek = SlotKek::from_bytes_zeroizing(&mut raw_kek).expect("kek");
        let space_bind = [0x33u8; 32];
        let cfg = MemoryPyramidConfig {
            leaf_record_capacity: 2,
            max_expand_nodes_per_turn: 4,
            max_expand_bytes_per_turn: 4_096,
            max_stored_nodes: 64,
        };
        let mut conf = ConfinedMemoryPyramid::new(0x7001, space_bind, cfg).expect("conf pyr");
        assert_eq!(format!("{conf:?}"), "ConfinedMemoryPyramid([REDACTED])");

        for i in 0u64..3 {
            let _ = conf
                .append_record(
                    MemoryRecordInput {
                        span_id: i + 1,
                        epoch: i + 1,
                        scope_key: 55,
                        generation: 1,
                        kind: MemoryRecordKind::Constraint,
                        payload: b"secret-confined-constraint",
                    },
                    &store,
                    &kek,
                    &crypto,
                    &crypto,
                    &nonces,
                )
                .expect("append confined");
        }
        assert_eq!(conf.total_nodes_stored(), 1);
        assert_eq!(conf.active_leaf_len(), 1);
        assert_eq!(conf.leaf_count(), 1);
        let leaf0 = conf.leaf_digest_at(0).expect("leaf 0").0;

        // Depth 1 Release: mask scope 55 -> cold LMM2 still opens, active_records == 0, filtered == 2.
        conf.release_depth1_mask_scope(55, 1).expect("depth 1");
        let batch = conf
            .expand_nodes(&[leaf0], &store, &kek, &crypto, &crypto)
            .expect("expand after depth 1");
        assert_eq!(batch.len(), 1);
        assert_eq!(batch.summary().active_records, 0);
        assert_eq!(batch.summary().filtered_out_count, 2);

        // Depth 2 Release: RAM scrub clears active leaf while cold blob remains in store.
        conf.release_depth2_scrub_ram();
        assert_eq!(conf.active_leaf_len(), 0);
        assert!(
            store
                .get_blob(&confined_memory_blob_key(&leaf0), LMM2_MAX_ENVELOPE_BYTES)
                .unwrap()
                .is_some()
        );

        // Depth 3 Release: deletes cold blob BEFORE RAM scrub.
        let purged = conf
            .release_depth3_purge_persistent(&store)
            .expect("depth 3 purge");
        assert_eq!(purged, 1);
        assert_eq!(conf.total_nodes_stored(), 0);
        assert!(
            store
                .get_blob(&confined_memory_blob_key(&leaf0), LMM2_MAX_ENVELOPE_BYTES)
                .unwrap()
                .is_none()
        );

        // BroadcastProfile irreversible lockout blocks subsequent confined ops.
        conf.lock_broadcast_irreversible();
        assert!(conf.is_broadcast_locked());
        assert_eq!(
            conf.append_record(
                MemoryRecordInput {
                    span_id: 99,
                    epoch: 99,
                    scope_key: 0,
                    generation: 0,
                    kind: MemoryRecordKind::Fact,
                    payload: b"denied",
                },
                &store,
                &kek,
                &crypto,
                &crypto,
                &nonces,
            )
            .unwrap_err(),
            MemoryPyramidError::BroadcastLockoutActive
        );
        assert_eq!(
            conf.release_depth1_mask_scope(1, 1).unwrap_err(),
            MemoryPyramidError::BroadcastLockoutActive
        );

        // Trigger all Display arms of MemoryPyramidError cleanly.
        let errs = [
            MemoryPyramidError::StorageIo(std::io::ErrorKind::NotFound),
            MemoryPyramidError::MissingNode,
            MemoryPyramidError::UnsupportedSealScheme(2),
            MemoryPyramidError::BaseArtifact(BaseArtifactError::MissingProvenance),
            MemoryPyramidError::SealSchemeDowngrade {
                min_required: 2,
                found: 1,
            },
            MemoryPyramidError::UnsupportedFormatVersion(2),
            MemoryPyramidError::MalformedEnvelope,
            MemoryPyramidError::KeyUnwrapFailed,
            MemoryPyramidError::AuthenticationFailed,
            MemoryPyramidError::DomainTagMismatch,
            MemoryPyramidError::SpaceBindingMismatch,
            MemoryPyramidError::DigestMismatch,
            MemoryPyramidError::CycleOrDepthViolation,
            MemoryPyramidError::MalformedPayload,
            MemoryPyramidError::LimitExceeded,
            MemoryPyramidError::Crypto(CryptoError::InvalidKey),
            MemoryPyramidError::PathGuard(crate::path_policy::PathGuardError::EmptyPath),
            MemoryPyramidError::BroadcastLockoutActive,
        ];
        for e in errs {
            assert!(!e.to_string().is_empty());
        }

        // Trigger PathGuard error through FailingDeleteStore::delete_blob path.
        let mut conf2 = ConfinedMemoryPyramid::new(0x7002, space_bind, cfg).expect("conf2");
        for i in 1u64..=2 {
            let _ = conf2
                .append_record(
                    MemoryRecordInput {
                        span_id: i,
                        epoch: i,
                        scope_key: 0,
                        generation: 0,
                        kind: MemoryRecordKind::Fact,
                        payload: b"a",
                    },
                    &store,
                    &kek,
                    &crypto,
                    &crypto,
                    &nonces,
                )
                .expect("append");
        }
        assert!(matches!(
            conf2.release_depth3_purge_persistent(&FailingDeleteStore),
            Err(MemoryPyramidError::PathGuard(_))
        ));
        assert_eq!(conf2.total_nodes_stored(), 0);
    }
}
