// name: substrate/interpretation/codec/src/confined_retained_store.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Confined-zone `4^d` folded retained store backed strictly by orthogonal `LMSN` AEAD frames in
//! [`LocalBlobStore`] (`0 unsafe`, `0 float`, `0 std::fs`, `0` external deps, WASM-compatible).
//!
//! Enforces `EA-04` move-only full-capacity `Drop` scrubbing, 3-depth `Release` (Depth 1 Scope
//! Mask, Depth 2 RAM scrub, Depth 3 cold `delete_blob` before RAM scrub), and irreversible
//! `BroadcastProfile` lockout.
//!
//! ```compile_fail,E0599
//! use liminika_codec::ConfinedRetainedStore;
//!
//! fn cannot_clone(s: ConfinedRetainedStore) {
//!     let _ = s.clone();
//! }
//! ```

use std::collections::BTreeMap;
use std::fmt;

use crate::framing::{AeadCipherPort, DigestPort};
use crate::key_wrap::DekWrapPort;
use crate::path_policy::ValidatedRelKey;
use crate::ports::{LocalBlobStore, TempNonceSource, ct_eq_32};
use crate::retained_checkpoint::{
    confined_retained_watermark_key, is_blob_absent, merge_watermarks_monotonic,
    scrub_watermark_map, seal_confined_watermark_checkpoint, unseal_confined_watermark_checkpoint,
};
use crate::retained_seal::{
    ConfinedRecordSlot, ConfinedRetainedNode, ConfinedRetainedSealInput, LMSN_INNER_HEADER_BYTES,
    LMSN_MAX_BUCKET_BYTES, LMSN_MAX_SEAL_BYTES, LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
    MAX_RETAINED_STORE_DEPTH, RecordFilterAction, RetainedNodeDigest, RetainedRecordKind,
    RetainedRecordMeta, RetainedStoreError, compute_opaque_payload_digest,
    seal_confined_retained_node, unseal_confined_retained_node, validate_distinct_nonzero_digests,
};
use crate::retained_store::{
    ConfinedExpansionSummary, MAX_EXPAND_INTERNAL_NODES_PER_TURN, RETAINED_STORE_WIDTH,
    RetainedNodeRef, RetainedRecordInput, RetainedStoreConfig, ScopeWatermark,
    confined_retained_blob_key, encoded_record_frame_bytes, update_watermarks_from_meta,
};
use crate::state_store::{
    ScrubVecGuard, scrub_bytes, scrub_slot_in_place, scrub_vec_capacity, scrub_vec_full_capacity,
};

struct ScrubWatermarkMapGuard(BTreeMap<u64, ScopeWatermark>);

impl Drop for ScrubWatermarkMapGuard {
    fn drop(&mut self) {
        scrub_watermark_map(&mut self.0);
    }
}

struct ExpandWalkState<'a> {
    store: &'a dyn LocalBlobStore,
    keys: &'a dyn DekWrapPort,
    aead: &'a dyn AeadCipherPort,
    digest_port: &'a dyn DigestPort,
    epoch_filter: Option<(u64, u64)>,
    visited: BTreeMap<[u8; 32], (u8, u64, u64)>,
    internal_nodes_visited: usize,
    cumulative_bytes: usize,
    opened_leaves: Vec<ConfinedRetainedNode>,
}

impl Drop for ExpandWalkState<'_> {
    fn drop(&mut self) {
        for bounds in self.visited.values_mut() {
            scrub_slot_in_place(bounds, (0, 0, 0));
        }
        self.visited.clear();
        for leaf in &mut self.opened_leaves {
            leaf.zero_scrub();
        }
        self.opened_leaves.clear();
        scrub_slot_in_place(&mut self.internal_nodes_visited, 0);
        scrub_slot_in_place(&mut self.cumulative_bytes, 0);
    }
}

/// One-hop verified inspection of an internal confined `LMSN` rollup node (`depth >= 1`) enabling
/// bounded `O(d)` drill-down without exposing any confined plaintext payloads (non-`Copy`,
/// zero-scrubbed on `Drop`).
pub struct ConfinedRollupInspection {
    /// Hierarchy depth (`1..=8`).
    pub depth: u8,
    /// Inclusive minimum epoch covered by this rollup node.
    pub min_epoch: u64,
    /// Inclusive maximum epoch covered by this rollup node.
    pub max_epoch: u64,
    /// Number of valid child digests (`1..=4`).
    pub child_count: u8,
    child_digests: [[u8; 32]; RETAINED_STORE_WIDTH],
}

impl ConfinedRollupInspection {
    /// Returns the `index`-th child digest (`0..child_count`).
    #[inline]
    #[must_use]
    pub fn child_digest_at(&self, index: usize) -> Option<RetainedNodeDigest> {
        if index < usize::from(self.child_count) {
            Some(RetainedNodeDigest(self.child_digests[index]))
        } else {
            None
        }
    }

    /// Zero-scrubs all child digests and scalar headers in place (`black_box(&mut ...)` +
    /// `SeqCst`).
    pub fn zero_scrub(&mut self) {
        scrub_slot_in_place(&mut self.depth, 0);
        scrub_slot_in_place(&mut self.min_epoch, 0);
        scrub_slot_in_place(&mut self.max_epoch, 0);
        scrub_slot_in_place(&mut self.child_count, 0);
        for d in &mut self.child_digests {
            scrub_bytes(d);
        }
    }
}

impl fmt::Debug for ConfinedRollupInspection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedRollupInspection([REDACTED])")
    }
}

impl Drop for ConfinedRollupInspection {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

/// Move-only, redacted, `EA-04` full-capacity `Drop`-scrubbing batch of decrypted
/// [`ConfinedRetainedNode`] leaves returned by [`ConfinedRetainedStore::expand_nodes`].
pub struct ConfinedExpansionBatch {
    nodes: Vec<ConfinedRetainedNode>,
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

    /// Borrows the decrypted [`ConfinedRetainedNode`] at `index`, if present.
    #[inline(always)]
    #[must_use]
    pub fn node_at(&self, index: usize) -> Option<&ConfinedRetainedNode> {
        self.nodes.get(index)
    }

    /// Borrows the scalar expansion summary counts.
    #[inline(always)]
    #[must_use]
    pub const fn summary(&self) -> &ConfinedExpansionSummary {
        &self.summary
    }

    /// Deterministically zeroes every owned [`ConfinedRetainedNode`] and summary scalar in place.
    pub fn zero_scrub(&mut self) {
        for node in &mut self.nodes {
            node.zero_scrub();
        }
        self.nodes.clear();
        self.summary.zero_scrub();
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

/// Move-only, redacted, `EA-04` full-capacity `Drop`-scrubbing confined `4^d` folded retained
/// store backed strictly by orthogonal `LMSN` AEAD frames in [`LocalBlobStore`].
pub struct ConfinedRetainedStore {
    domain_tag: u64,
    space_binding_blake3: [u8; 32],
    config: RetainedStoreConfig,
    min_seal_scheme: u16,
    active_leaf: Vec<ConfinedRecordSlot>,
    frontier: Vec<Vec<RetainedNodeRef>>,
    leaf_index: Vec<RetainedNodeRef>,
    persisted_blob_keys: Vec<ValidatedRelKey>,
    scope_watermarks: BTreeMap<u64, ScopeWatermark>,
    watermarks_dirty: bool,
    total_nodes_stored: usize,
    total_records_appended: u64,
    broadcast_locked: bool,
    purged: bool,
}

impl ConfinedRetainedStore {
    /// Creates an empty confined `4^d` retained store bound to `(domain_tag,
    /// space_binding_blake3)`.
    ///
    /// # Errors
    /// Returns [`RetainedStoreError::SpaceBindingMismatch`] if `space_binding_blake3` is all-zero,
    /// or [`RetainedStoreError::LimitExceeded`] if `config` fails validation.
    pub fn new(
        domain_tag: u64,
        space_binding_blake3: [u8; 32],
        config: RetainedStoreConfig,
    ) -> Result<Self, RetainedStoreError> {
        if space_binding_blake3 == [0u8; 32] {
            return Err(RetainedStoreError::SpaceBindingMismatch);
        }
        config.validate()?;
        Ok(Self {
            domain_tag,
            space_binding_blake3,
            config,
            min_seal_scheme: LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
            active_leaf: Vec::with_capacity(config.leaf_record_capacity),
            frontier: vec![Vec::new(); usize::from(MAX_RETAINED_STORE_DEPTH) + 1],
            leaf_index: Vec::new(),
            persisted_blob_keys: Vec::new(),
            scope_watermarks: BTreeMap::new(),
            watermarks_dirty: false,
            total_nodes_stored: 0,
            total_records_appended: 0,
            broadcast_locked: false,
            purged: false,
        })
    }

    /// Monotonically raises the minimum accepted `LMSN` seal scheme floor enforced across all
    /// confined node and watermark checkpoint reads (rejecting `0` and any downgrade below the
    /// currently active floor fail-closed).
    ///
    /// # Errors
    /// Returns [`RetainedStoreError::BroadcastLockoutActive`] if locked/purged,
    /// [`RetainedStoreError::UnsupportedSealScheme`] when `min_seal_scheme == 0`, or
    /// [`RetainedStoreError::SealSchemeDowngrade`] when `min_seal_scheme` would lower the active
    /// floor.
    pub fn with_min_seal_scheme(
        mut self,
        min_seal_scheme: u16,
    ) -> Result<Self, RetainedStoreError> {
        self.ensure_operational()?;
        if min_seal_scheme == 0 {
            return Err(RetainedStoreError::UnsupportedSealScheme(0));
        }
        if min_seal_scheme < self.min_seal_scheme {
            return Err(RetainedStoreError::SealSchemeDowngrade {
                min_required: self.min_seal_scheme,
                found: min_seal_scheme,
            });
        }
        self.min_seal_scheme = min_seal_scheme;
        Ok(self)
    }

    /// Returns the minimum accepted `LMSN` seal scheme floor enforced on all reads.
    #[inline(always)]
    #[must_use]
    pub const fn min_seal_scheme(&self) -> u16 {
        self.min_seal_scheme
    }

    /// Returns `true` when irreversible `BroadcastProfile` lockout has been latched.
    #[inline(always)]
    #[must_use]
    pub const fn is_broadcast_locked(&self) -> bool {
        self.broadcast_locked
    }

    /// Returns `true` after Depth-3 persistent purge has erased RAM key-binding material and
    /// retired this store instance from further sealing or expansion.
    #[inline(always)]
    #[must_use]
    pub const fn is_purged(&self) -> bool {
        self.purged
    }

    #[inline]
    fn ensure_operational_write(&self, keys: &dyn DekWrapPort) -> Result<(), RetainedStoreError> {
        self.ensure_operational()?;
        let found = keys.seal_scheme_id();
        if found < self.min_seal_scheme {
            return Err(RetainedStoreError::SealSchemeDowngrade {
                min_required: self.min_seal_scheme,
                found,
            });
        }
        Ok(())
    }

    #[inline]
    fn ensure_operational(&self) -> Result<(), RetainedStoreError> {
        if self.broadcast_locked {
            return Err(RetainedStoreError::BroadcastLockoutActive);
        }
        if self.purged || self.space_binding_blake3 == [0u8; 32] {
            return Err(RetainedStoreError::SpaceBindingMismatch);
        }
        Ok(())
    }

    /// Returns total persisted confined `LMSN` nodes currently tracked.
    #[inline(always)]
    #[must_use]
    pub const fn total_nodes_stored(&self) -> usize {
        self.total_nodes_stored
    }

    /// Returns the number of tracked cold `LMSN` blob keys currently eligible for Depth-3 purge.
    #[inline(always)]
    #[must_use]
    pub fn persisted_blob_count(&self) -> usize {
        self.persisted_blob_keys.len()
    }

    /// Returns count of currently buffered confined active-leaf records.
    #[inline(always)]
    #[must_use]
    pub fn active_leaf_len(&self) -> usize {
        self.active_leaf.len()
    }

    /// Returns total confined records appended across this store's lifetime.
    #[inline(always)]
    #[must_use]
    pub const fn total_records_appended(&self) -> u64 {
        self.total_records_appended
    }

    /// Returns the total active frontier node reference count across all depths.
    #[must_use]
    pub fn frontier_ref_count(&self) -> usize {
        self.frontier.iter().map(Vec::len).sum()
    }

    /// Returns the highest active hierarchy depth containing at least one frontier node (`0` when
    /// broadcast-locked).
    #[must_use]
    pub fn max_active_depth(&self) -> u8 {
        if self.broadcast_locked || self.purged {
            return 0;
        }
        for d in (0..self.frontier.len()).rev() {
            if !self.frontier[d].is_empty() {
                return d as u8;
            }
        }
        0
    }

    /// Returns the `index`-th tracked frontier node digest at `depth` (`None` when
    /// broadcast-locked, purged, or out of bounds).
    #[inline]
    #[must_use]
    pub fn frontier_digest_at(&self, depth: u8, index: usize) -> Option<RetainedNodeDigest> {
        if self.broadcast_locked || self.purged {
            return None;
        }
        self.frontier
            .get(usize::from(depth))
            .and_then(|lvl| lvl.get(index))
            .map(|r| RetainedNodeDigest(r.node_blake3))
    }

    /// Returns the count of tracked cold leaf nodes (`0` when broadcast-locked or purged).
    #[inline(always)]
    #[must_use]
    pub fn leaf_count(&self) -> usize {
        if self.broadcast_locked || self.purged {
            0
        } else {
            self.leaf_index.len()
        }
    }

    /// Returns the `index`-th tracked cold leaf BLAKE3 digest (`None` when broadcast-locked,
    /// purged, or out of bounds).
    #[inline(always)]
    #[must_use]
    pub fn leaf_digest_at(&self, index: usize) -> Option<RetainedNodeDigest> {
        if self.broadcast_locked || self.purged {
            return None;
        }
        self.leaf_index
            .get(index)
            .map(|r| RetainedNodeDigest(r.node_blake3))
    }

    /// Atomically appends one confined opaque record, sealing full leaves and `4^d` rollups as
    /// orthogonal `LMSN` frames in `store` (`INV-11`: zero in-memory mutation on any sealing,
    /// ceiling, or storage failure).
    ///
    /// # Errors
    /// Returns [`RetainedStoreError::BroadcastLockoutActive`] if broadcast-locked, or any seal /
    /// limit / storage error.
    pub fn append_record(
        &mut self,
        input: RetainedRecordInput<'_>,
        store: &dyn LocalBlobStore,
        keys: &dyn DekWrapPort,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<usize, RetainedStoreError> {
        self.ensure_operational_write(keys)?;
        let max_stream_bytes = LMSN_MAX_BUCKET_BYTES.saturating_sub(4 + LMSN_INNER_HEADER_BYTES);
        let next_frame_bytes = encoded_record_frame_bytes(input.payload.len())
            .ok_or(RetainedStoreError::LimitExceeded)?;
        if input.payload.len() > self.config.max_expand_bytes_per_turn
            || next_frame_bytes > max_stream_bytes
        {
            return Err(RetainedStoreError::LimitExceeded);
        }
        let payload_digest = compute_opaque_payload_digest(digest_port, input.payload)?;
        let meta = RetainedRecordMeta {
            span_id: input.span_id,
            epoch: input.epoch,
            scope_key: input.scope_key,
            generation: input.generation,
            kind: input.kind,
            payload_digest,
        };
        let next_slot = ConfinedRecordSlot {
            meta,
            payload: input.payload.to_vec(),
        };

        let mut created_pre = 0usize;
        if !self.active_leaf.is_empty() {
            let active_payload_bytes: usize =
                self.active_leaf.iter().map(|r| r.payload.len()).sum();
            let active_stream_bytes: usize = self
                .active_leaf
                .iter()
                .try_fold(0usize, |acc, r| {
                    acc.checked_add(encoded_record_frame_bytes(r.payload.len())?)
                })
                .ok_or(RetainedStoreError::LimitExceeded)?;
            let overflows_turn_cap = active_payload_bytes
                .checked_add(next_slot.payload.len())
                .is_none_or(|sum| sum > self.config.max_expand_bytes_per_turn);
            let overflows_leaf_cap = active_stream_bytes
                .checked_add(next_frame_bytes)
                .is_none_or(|sum| sum > max_stream_bytes);
            if overflows_turn_cap || overflows_leaf_cap {
                created_pre = self.stage_and_commit_flush(
                    None,
                    store,
                    keys,
                    aead,
                    digest_port,
                    nonce_source,
                )?;
            }
        }

        if self.active_leaf.len() + 1 < self.config.leaf_record_capacity {
            if update_watermarks_from_meta(&mut self.scope_watermarks, &next_slot.meta) {
                self.watermarks_dirty = true;
            }
            self.active_leaf.push(next_slot);
            self.total_records_appended = self.total_records_appended.saturating_add(1);
            return Ok(created_pre);
        }

        let created = self.stage_and_commit_flush(
            Some(&next_slot),
            store,
            keys,
            aead,
            digest_port,
            nonce_source,
        )?;
        self.total_records_appended = self.total_records_appended.saturating_add(1);
        Ok(created_pre.saturating_add(created))
    }

    /// Atomically flushes any buffered confined records into a sealed `LMSN` cold blob and
    /// performs deterministic `4^d` rollups (`INV-11`), returning the count of newly sealed nodes.
    ///
    /// # Errors
    /// Returns [`RetainedStoreError`] on broadcast lockout, ceiling, sealing, or storage failure.
    pub fn flush_active_leaf(
        &mut self,
        store: &dyn LocalBlobStore,
        keys: &dyn DekWrapPort,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<usize, RetainedStoreError> {
        self.ensure_operational_write(keys)?;
        if self.active_leaf.is_empty() {
            return Ok(0);
        }
        self.stage_and_commit_flush(None, store, keys, aead, digest_port, nonce_source)
    }

    fn stage_and_commit_flush(
        &mut self,
        extra_slot: Option<&ConfinedRecordSlot>,
        store: &dyn LocalBlobStore,
        keys: &dyn DekWrapPort,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<usize, RetainedStoreError> {
        self.ensure_operational_write(keys)?;
        struct BorrowedMetaGuard<'a>(Vec<(RetainedRecordMeta, &'a [u8])>);
        impl Drop for BorrowedMetaGuard<'_> {
            fn drop(&mut self) {
                for (meta, slice) in &mut self.0 {
                    scrub_slot_in_place(meta, RetainedRecordMeta::ZEROED);
                    *slice = &[];
                }
                self.0.clear();
            }
        }
        let mut borrowed = BorrowedMetaGuard(Vec::with_capacity(
            self.active_leaf.len() + usize::from(extra_slot.is_some()),
        ));
        let mut min_epoch = u64::MAX;
        let mut max_epoch = 0u64;
        for rec in self.active_leaf.iter().chain(extra_slot) {
            min_epoch = min_epoch.min(rec.meta.epoch);
            max_epoch = max_epoch.max(rec.meta.epoch);
            borrowed.0.push((rec.meta, rec.payload.as_slice()));
        }
        if borrowed.0.is_empty() {
            return Ok(0);
        }

        struct FlushStagingGuard {
            frontier: Vec<Vec<RetainedNodeRef>>,
            blobs: Vec<(ValidatedRelKey, Vec<u8>, RetainedNodeRef)>,
            watermarks: BTreeMap<u64, ScopeWatermark>,
            wm_blob: Option<(ValidatedRelKey, Vec<u8>)>,
        }
        impl Drop for FlushStagingGuard {
            fn drop(&mut self) {
                for level in &mut self.frontier {
                    scrub_vec_full_capacity(level, RetainedNodeRef::ZEROED);
                }
                for (key, bytes, node_ref) in &mut self.blobs {
                    key.zero_scrub();
                    scrub_vec_capacity(bytes);
                    scrub_slot_in_place(node_ref, RetainedNodeRef::ZEROED);
                }
                self.blobs.clear();
                scrub_watermark_map(&mut self.watermarks);
                if let Some((mut k, mut b)) = self.wm_blob.take() {
                    k.zero_scrub();
                    scrub_vec_capacity(&mut b);
                }
            }
        }

        let mut staging = FlushStagingGuard {
            frontier: self.frontier.clone(),
            blobs: Vec::new(),
            watermarks: self.scope_watermarks.clone(),
            wm_blob: None,
        };
        let mut next_total_nodes = self.total_nodes_stored;

        if next_total_nodes >= self.config.max_stored_nodes {
            return Err(RetainedStoreError::LimitExceeded);
        }
        let leaf_seal_in = ConfinedRetainedSealInput::new(
            self.domain_tag,
            self.space_binding_blake3,
            0,
            (min_epoch, max_epoch),
            &[],
            &borrowed.0,
        );
        let leaf_sealed = seal_confined_retained_node(&leaf_seal_in, keys, aead, nonce_source)?;
        drop(leaf_seal_in);
        let leaf_record_count = borrowed.0.len() as u32;
        drop(borrowed);
        let leaf_digest = compute_opaque_payload_digest(digest_port, &leaf_sealed)?;
        if staging.frontier[0]
            .iter()
            .any(|existing| existing.node_blake3 == leaf_digest)
        {
            return Err(RetainedStoreError::MalformedPayload);
        }
        let leaf_ref = RetainedNodeRef {
            depth: 0,
            min_epoch,
            max_epoch,
            domain_tag: self.domain_tag,
            node_blake3: leaf_digest,
            record_count: leaf_record_count,
        };
        staging.blobs.push((
            confined_retained_blob_key(&leaf_digest),
            leaf_sealed,
            leaf_ref,
        ));
        staging.frontier[0].push(leaf_ref);
        next_total_nodes = next_total_nodes.saturating_add(1);

        let mut depth = 0usize;
        while depth < usize::from(MAX_RETAINED_STORE_DEPTH)
            && staging.frontier[depth].len() >= RETAINED_STORE_WIDTH
        {
            if next_total_nodes >= self.config.max_stored_nodes {
                return Err(RetainedStoreError::LimitExceeded);
            }
            let children = &staging.frontier[depth][..RETAINED_STORE_WIDTH];
            let child_digests =
                core::array::from_fn::<_, RETAINED_STORE_WIDTH, _>(|i| children[i].node_blake3);
            let p_min_epoch = children.iter().map(|c| c.min_epoch).min().unwrap_or(0);
            let p_max_epoch = children.iter().map(|c| c.max_epoch).max().unwrap_or(0);
            let total_records: u32 = children
                .iter()
                .fold(0u32, |acc, c| acc.saturating_add(c.record_count));
            let next_depth = (depth + 1) as u8;
            let seal_in = ConfinedRetainedSealInput::new(
                self.domain_tag,
                self.space_binding_blake3,
                next_depth,
                (p_min_epoch, p_max_epoch),
                &child_digests,
                &[],
            );
            let sealed = seal_confined_retained_node(&seal_in, keys, aead, nonce_source)?;
            let node_blake3 = compute_opaque_payload_digest(digest_port, &sealed)?;
            if staging.frontier[depth + 1]
                .iter()
                .any(|existing| existing.node_blake3 == node_blake3)
            {
                return Err(RetainedStoreError::MalformedPayload);
            }
            let parent_ref = RetainedNodeRef {
                depth: next_depth,
                min_epoch: p_min_epoch,
                max_epoch: p_max_epoch,
                domain_tag: self.domain_tag,
                node_blake3,
                record_count: total_records,
            };
            staging
                .blobs
                .push((confined_retained_blob_key(&node_blake3), sealed, parent_ref));
            staging.frontier[depth].drain(0..RETAINED_STORE_WIDTH);
            staging.frontier[depth + 1].push(parent_ref);
            next_total_nodes = next_total_nodes.saturating_add(1);
            depth += 1;
        }

        let extra_changed_wm = extra_slot
            .is_some_and(|slot| update_watermarks_from_meta(&mut staging.watermarks, &slot.meta));
        if (self.watermarks_dirty || extra_changed_wm) && !staging.watermarks.is_empty() {
            let wm_key =
                confined_retained_watermark_key(self.domain_tag, &self.space_binding_blake3);
            if let Some(existing_wm) = self.load_persisted_watermarks(&wm_key, store, keys, aead)? {
                merge_watermarks_monotonic(&mut staging.watermarks, &existing_wm.0);
                drop(existing_wm);
            }
            let wm_bytes = seal_confined_watermark_checkpoint(
                self.domain_tag,
                &self.space_binding_blake3,
                &staging.watermarks,
                keys,
                aead,
                nonce_source,
            )?;
            staging.wm_blob = Some((wm_key, wm_bytes));
        }

        let mut newly_created_keys: Vec<&ValidatedRelKey> = Vec::with_capacity(staging.blobs.len());
        let all_writes = staging
            .blobs
            .iter()
            .map(|(k, b, _)| (k, b.as_slice(), true))
            .chain(
                staging
                    .wm_blob
                    .iter()
                    .map(|(k, b)| (k, b.as_slice(), false)),
            );
        for (key, bytes, track_rollback) in all_writes {
            let absent_before = track_rollback && is_blob_absent(store, key);
            if let Err(err) = store.put_blob(key, bytes) {
                for created in newly_created_keys.iter().rev() {
                    let _ = store.delete_blob(created);
                }
                return Err(RetainedStoreError::from(err));
            }
            if absent_before {
                newly_created_keys.push(key);
            }
        }

        let created = staging.blobs.len();
        self.scrub_active_leaf_only();
        let next_frontier = core::mem::take(&mut staging.frontier);
        let committed_blobs = core::mem::take(&mut staging.blobs);
        let next_watermarks = core::mem::take(&mut staging.watermarks);
        let committed_wm = staging.wm_blob.take();
        for (key, mut bytes, mut node_ref) in committed_blobs {
            scrub_vec_capacity(&mut bytes);
            scrub_slot_in_place(&mut node_ref, RetainedNodeRef::ZEROED);
            self.track_persisted_blob_key(key);
        }
        if let Some((wm_key, mut wm_bytes)) = committed_wm {
            scrub_vec_capacity(&mut wm_bytes);
            self.track_persisted_blob_key(wm_key);
        }
        for level in &mut self.frontier {
            scrub_vec_full_capacity(level, RetainedNodeRef::ZEROED);
        }
        scrub_watermark_map(&mut self.scope_watermarks);
        self.frontier = next_frontier;
        self.leaf_index.push(leaf_ref);
        self.scope_watermarks = next_watermarks;
        self.watermarks_dirty = false;
        self.total_nodes_stored = next_total_nodes;
        Ok(created)
    }

    #[inline]
    fn track_persisted_blob_key(&mut self, key: ValidatedRelKey) {
        if !self.persisted_blob_keys.iter().any(|k| k == &key) {
            self.persisted_blob_keys.push(key);
        }
    }

    fn fetch_and_unseal_node(
        &self,
        expected_digest: &[u8; 32],
        store: &dyn LocalBlobStore,
        keys: &dyn DekWrapPort,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
    ) -> Result<ConfinedRetainedNode, RetainedStoreError> {
        let key = confined_retained_blob_key(expected_digest);
        let Some(raw_bytes) = store.get_blob(&key, LMSN_MAX_SEAL_BYTES)? else {
            return Err(RetainedStoreError::MissingNode);
        };
        let raw = ScrubVecGuard::new(raw_bytes);
        if (raw.len() as u64) > LMSN_MAX_SEAL_BYTES {
            return Err(RetainedStoreError::LimitExceeded);
        }
        let actual_digest = compute_opaque_payload_digest(digest_port, &raw)?;
        if !ct_eq_32(&actual_digest, expected_digest) {
            return Err(RetainedStoreError::DigestMismatch);
        }
        unseal_confined_retained_node(
            &raw,
            self.min_seal_scheme,
            self.domain_tag,
            &self.space_binding_blake3,
            keys,
            aead,
            digest_port,
        )
    }

    fn load_persisted_watermarks(
        &self,
        wm_key: &ValidatedRelKey,
        store: &dyn LocalBlobStore,
        keys: &dyn DekWrapPort,
        aead: &dyn AeadCipherPort,
    ) -> Result<Option<ScrubWatermarkMapGuard>, RetainedStoreError> {
        let Some(raw_bytes) = store.get_blob(wm_key, LMSN_MAX_SEAL_BYTES)? else {
            return Ok(None);
        };
        let raw_guard = ScrubVecGuard::new(raw_bytes);
        let loaded = unseal_confined_watermark_checkpoint(
            &raw_guard,
            self.min_seal_scheme,
            self.domain_tag,
            &self.space_binding_blake3,
            keys,
            aead,
        )?;
        Ok(Some(ScrubWatermarkMapGuard(loaded)))
    }

    /// Verifies and decrypts one internal confined `LMSN` rollup node (`depth >= 1`) and returns
    /// its redacted child digest listing for bounded `O(d)` drill-down.
    ///
    /// # Errors
    /// Returns [`RetainedStoreError`] on broadcast lockout, missing blob, tamper, scheme
    /// downgrade, domain/space mismatch, or leaf node input (`depth == 0`).
    pub fn inspect_node_children(
        &self,
        node_digest: &[u8; 32],
        store: &dyn LocalBlobStore,
        keys: &dyn DekWrapPort,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
    ) -> Result<ConfinedRollupInspection, RetainedStoreError> {
        self.ensure_operational()?;
        let node = self.fetch_and_unseal_node(node_digest, store, keys, aead, digest_port)?;
        if node.depth() == 0 {
            return Err(RetainedStoreError::MalformedPayload);
        }
        let (min_epoch, max_epoch) = node.epoch_bounds();
        let child_count = node.child_count();
        let child_digests =
            core::array::from_fn(|i| node.child_digest_at(i).map_or([0u8; 32], |d| d.0));
        Ok(ConfinedRollupInspection {
            depth: node.depth(),
            min_epoch,
            max_epoch,
            child_count,
            child_digests,
        })
    }

    /// Atomically verifies and decrypts `1..=max_expand_nodes_per_turn` distinct confined `LMSN`
    /// node digests from `store`, enforcing strict descending depth, epoch containment, dual
    /// `(domain_tag, space_binding_blake3)` AAD binding, cumulative byte caps, and structural
    /// scope revocation (merging both in-RAM and in-batch decoded watermarks).
    ///
    /// # Errors
    /// Returns [`RetainedStoreError`] on broadcast lockout, duplicate target, missing/I/O, tamper,
    /// scheme downgrade, cross-domain/cross-space mismatch, cycle, or cap violation.
    pub fn expand_nodes(
        &self,
        target_digests: &[[u8; 32]],
        store: &dyn LocalBlobStore,
        keys: &dyn DekWrapPort,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
    ) -> Result<ConfinedExpansionBatch, RetainedStoreError> {
        self.expand_internal(target_digests, None, store, keys, aead, digest_port)
    }

    /// Atomically drills through arbitrary `depth >= 2` confined `LMSN` rollup roots, pruning
    /// subtrees disjoint from `[epoch_range.0, epoch_range.1]` while enforcing strict descending
    /// depth, epoch containment, internal-node visit ceilings (`<= 32`), and leaf/byte caps.
    ///
    /// # Errors
    /// Returns [`RetainedStoreError`] on broadcast lockout, inverted range, duplicate target,
    /// missing blob, tamper, cycle/epoch containment violation, or cap overflow.
    pub fn expand_subtree_in_epoch_range(
        &self,
        root_digests: &[[u8; 32]],
        epoch_range: (u64, u64),
        store: &dyn LocalBlobStore,
        keys: &dyn DekWrapPort,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
    ) -> Result<ConfinedExpansionBatch, RetainedStoreError> {
        if epoch_range.0 > epoch_range.1 {
            return Err(RetainedStoreError::CycleOrDepthViolation);
        }
        self.expand_internal(
            root_digests,
            Some(epoch_range),
            store,
            keys,
            aead,
            digest_port,
        )
    }

    fn expand_internal(
        &self,
        target_digests: &[[u8; 32]],
        epoch_filter: Option<(u64, u64)>,
        store: &dyn LocalBlobStore,
        keys: &dyn DekWrapPort,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
    ) -> Result<ConfinedExpansionBatch, RetainedStoreError> {
        self.ensure_operational()?;
        if target_digests.len() > self.config.max_expand_nodes_per_turn {
            return Err(RetainedStoreError::LimitExceeded);
        }
        validate_distinct_nonzero_digests(target_digests)?;

        let mut state = ExpandWalkState {
            store,
            keys,
            aead,
            digest_port,
            epoch_filter,
            visited: BTreeMap::new(),
            internal_nodes_visited: 0,
            cumulative_bytes: 0,
            opened_leaves: Vec::with_capacity(self.config.max_expand_nodes_per_turn),
        };
        for &digest in target_digests {
            self.expand_confined_recursive(digest, None, &mut state)?;
        }

        // Merge in-RAM watermarks, persisted authenticated LMSN watermark checkpoint (if any), and
        // any Constraint/RevocationTombstone decoded from opened cold leaves so restart or
        // epoch-pruned expansion can never resurrect revoked constraints. RAII guard guarantees
        // EA-04 scrubbing on any early `?` error path.
        let mut merged_watermarks = ScrubWatermarkMapGuard(self.scope_watermarks.clone());
        let wm_key = confined_retained_watermark_key(self.domain_tag, &self.space_binding_blake3);
        if let Some(persisted_wm) = self.load_persisted_watermarks(&wm_key, store, keys, aead)? {
            merge_watermarks_monotonic(&mut merged_watermarks.0, &persisted_wm.0);
        }
        for node in &state.opened_leaves {
            for idx in 0..node.record_count() {
                if let Some(meta) = node.record_meta_at(idx) {
                    let _ = update_watermarks_from_meta(&mut merged_watermarks.0, &meta);
                }
            }
        }

        let mut active_records = 0usize;
        let mut filtered_out_count = 0usize;
        let mut surviving_payload_bytes = 0usize;
        for node in &mut state.opened_leaves {
            let (node_active, node_filtered, node_bytes) = node.filter_and_scrub_records(|meta| {
                if let Some((min_e, max_e)) = epoch_filter
                    && (meta.epoch < min_e || meta.epoch > max_e)
                {
                    return RecordFilterAction::OutOfEpoch;
                }
                match meta.kind {
                    RetainedRecordKind::RevocationTombstone => RecordFilterAction::FilteredOut,
                    RetainedRecordKind::Constraint if meta.scope_key != 0 => {
                        let keep = merged_watermarks
                            .0
                            .get(&meta.scope_key)
                            .is_none_or(|wm| wm.allows_constraint(meta.generation));
                        if keep {
                            RecordFilterAction::Keep
                        } else {
                            RecordFilterAction::FilteredOut
                        }
                    }
                    RetainedRecordKind::Fact | RetainedRecordKind::Constraint => {
                        RecordFilterAction::Keep
                    }
                }
            });
            active_records = active_records.saturating_add(node_active);
            filtered_out_count = filtered_out_count.saturating_add(node_filtered);
            surviving_payload_bytes = surviving_payload_bytes.saturating_add(node_bytes);
        }
        drop(merged_watermarks);

        let nodes = core::mem::take(&mut state.opened_leaves);
        let summary = ConfinedExpansionSummary {
            leaf_nodes_opened: nodes.len(),
            active_records,
            filtered_out_count,
            total_payload_bytes: surviving_payload_bytes,
        };
        Ok(ConfinedExpansionBatch { nodes, summary })
    }

    fn expand_confined_recursive(
        &self,
        expected_digest: [u8; 32],
        parent_bounds: Option<(u8, u64, u64)>,
        state: &mut ExpandWalkState<'_>,
    ) -> Result<(), RetainedStoreError> {
        if let Some(&(v_depth, v_min, v_max)) = state.visited.get(&expected_digest) {
            if let Some((p_depth, p_min, p_max)) = parent_bounds
                && (v_depth >= p_depth || v_min < p_min || v_max > p_max)
            {
                return Err(RetainedStoreError::CycleOrDepthViolation);
            }
            return Ok(());
        }
        let node = self.fetch_and_unseal_node(
            &expected_digest,
            state.store,
            state.keys,
            state.aead,
            state.digest_port,
        )?;

        let (n_min, n_max) = node.epoch_bounds();
        if let Some((p_depth, p_min, p_max)) = parent_bounds
            && (node.depth() >= p_depth || n_min < p_min || n_max > p_max)
        {
            return Err(RetainedStoreError::CycleOrDepthViolation);
        }
        state
            .visited
            .insert(expected_digest, (node.depth(), n_min, n_max));
        if let Some((req_min, req_max)) = state.epoch_filter
            && (n_max < req_min || n_min > req_max)
        {
            return Ok(());
        }

        if node.depth() == 0 {
            if state.opened_leaves.len() >= self.config.max_expand_nodes_per_turn {
                return Err(RetainedStoreError::LimitExceeded);
            }
            state.cumulative_bytes = state
                .cumulative_bytes
                .checked_add(node.total_payload_bytes())
                .ok_or(RetainedStoreError::LimitExceeded)?;
            if state.cumulative_bytes > self.config.max_expand_bytes_per_turn {
                return Err(RetainedStoreError::LimitExceeded);
            }
            state.opened_leaves.push(node);
            return Ok(());
        }

        state.internal_nodes_visited = state.internal_nodes_visited.saturating_add(1);
        if state.internal_nodes_visited > MAX_EXPAND_INTERNAL_NODES_PER_TURN {
            return Err(RetainedStoreError::LimitExceeded);
        }
        let child_count = usize::from(node.child_count());
        let bounds = (node.depth(), n_min, n_max);
        for idx in 0..child_count {
            if let Some(child_digest) = node.child_digest_at(idx) {
                if state.epoch_filter.is_none()
                    && state.opened_leaves.len() >= self.config.max_expand_nodes_per_turn
                {
                    return Err(RetainedStoreError::LimitExceeded);
                }
                self.expand_confined_recursive(child_digest.0, Some(bounds), state)?;
            }
        }
        Ok(())
    }

    /// **Depth 1 Release (Scope Mask)**: marks `scope_key` revoked up to `generation` without
    /// erasing persisted encrypted cold blobs. Call [`Self::persist_watermarks_checkpoint`] to
    /// seal standalone revocations into `store` across restarts.
    ///
    /// # Errors
    /// Returns [`RetainedStoreError::BroadcastLockoutActive`] if broadcast-locked.
    pub fn release_depth1_mask_scope(
        &mut self,
        scope_key: u64,
        generation: u64,
    ) -> Result<(), RetainedStoreError> {
        self.ensure_operational()?;
        if scope_key != 0 {
            let before = self.scope_watermarks.get(&scope_key).copied();
            self.scope_watermarks
                .entry(scope_key)
                .and_modify(|wm| wm.observe(generation, RetainedRecordKind::RevocationTombstone))
                .or_insert(ScopeWatermark {
                    latest_generation: generation,
                    revoked: true,
                });
            if self.scope_watermarks.get(&scope_key).copied() != before {
                self.watermarks_dirty = true;
            }
        }
        Ok(())
    }

    /// Monotonically merges any existing `LMSN` (`inner_kind = 1`) watermark checkpoint in `store`
    /// with in-RAM watermarks and seals the updated checkpoint into `store` (tracked in
    /// `persisted_blob_keys` so Depth 3 purge removes it with zero orphans).
    ///
    /// # Errors
    /// Returns [`RetainedStoreError`] on broadcast lockout, tamper, sealing, or storage failure.
    pub fn persist_watermarks_checkpoint(
        &mut self,
        store: &dyn LocalBlobStore,
        keys: &dyn DekWrapPort,
        aead: &dyn AeadCipherPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<(), RetainedStoreError> {
        self.ensure_operational_write(keys)?;
        let wm_key = confined_retained_watermark_key(self.domain_tag, &self.space_binding_blake3);
        let mut merged = ScrubWatermarkMapGuard(self.scope_watermarks.clone());
        if let Some(existing_wm) = self.load_persisted_watermarks(&wm_key, store, keys, aead)? {
            merge_watermarks_monotonic(&mut merged.0, &existing_wm.0);
        }
        if merged.0.is_empty() {
            self.watermarks_dirty = false;
            return Ok(());
        }
        let mut sealed = seal_confined_watermark_checkpoint(
            self.domain_tag,
            &self.space_binding_blake3,
            &merged.0,
            keys,
            aead,
            nonce_source,
        )?;
        let put_res = store.put_blob(&wm_key, &sealed);
        scrub_vec_capacity(&mut sealed);
        put_res?;
        self.track_persisted_blob_key(wm_key);
        let committed = core::mem::take(&mut merged.0);
        scrub_watermark_map(&mut self.scope_watermarks);
        self.scope_watermarks = committed;
        self.watermarks_dirty = false;
        Ok(())
    }

    /// Verifies and loads any persisted `LMSN` watermark checkpoint from `store`, monotonically
    /// merging it into in-RAM watermarks (returns `Ok(0)` when absent).
    ///
    /// # Errors
    /// Returns [`RetainedStoreError`] on broadcast lockout, tamper, downgrade, or binding mismatch.
    pub fn load_watermarks_checkpoint(
        &mut self,
        store: &dyn LocalBlobStore,
        keys: &dyn DekWrapPort,
        aead: &dyn AeadCipherPort,
    ) -> Result<usize, RetainedStoreError> {
        self.ensure_operational()?;
        let wm_key = confined_retained_watermark_key(self.domain_tag, &self.space_binding_blake3);
        let Some(loaded) = self.load_persisted_watermarks(&wm_key, store, keys, aead)? else {
            return Ok(0);
        };
        merge_watermarks_monotonic(&mut self.scope_watermarks, &loaded.0);
        self.track_persisted_blob_key(wm_key);
        Ok(self.scope_watermarks.len())
    }

    /// **Depth 2 Release (RAM Scrub)**: deterministically scrubs all active RAM confined record
    /// buffers in place while keeping encrypted cold blobs untouched.
    pub fn release_depth2_scrub_ram(&mut self) {
        self.scrub_active_leaf_only();
    }

    /// **Depth 3 Release (Persistent Purge)**: deletes every tracked cold `LMSN` blob (including
    /// any persisted watermark checkpoint) from `store` **before** scrubbing all RAM state.
    ///
    /// Remains callable even after [`Self::lock_broadcast_irreversible`] so cold `LMSN` blobs are
    /// never orphaned, and preserves only un-deleted keys on partial storage failure so callers can
    /// retry deletion deterministically.
    ///
    /// # Errors
    /// Returns the first [`RetainedStoreError`] encountered while deleting cold blobs (RAM is
    /// still unconditionally scrubbed).
    pub fn release_depth3_purge_persistent(
        &mut self,
        store: &dyn LocalBlobStore,
    ) -> Result<usize, RetainedStoreError> {
        let mut deleted = 0usize;
        let mut first_err: Option<RetainedStoreError> = None;
        let keys = core::mem::take(&mut self.persisted_blob_keys);
        let mut remaining_keys = Vec::new();
        for mut key in keys {
            match store.delete_blob(&key) {
                Ok(()) => {
                    deleted = deleted.saturating_add(1);
                    key.zero_scrub();
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(RetainedStoreError::from(err));
                    }
                    remaining_keys.push(key);
                }
            }
        }
        self.persisted_blob_keys = remaining_keys;
        self.purged = true;
        self.zero_scrub_ram_only();
        match first_err {
            Some(err) => Err(err),
            None => Ok(deleted),
        }
    }

    /// Latches irreversible `BroadcastProfile` lockout and immediately scrubs all confined RAM
    /// buffers, frontiers, and scope watermarks (`0` unlock path) while retaining cold purge key
    /// paths so a subsequent [`Self::release_depth3_purge_persistent`] deletes every cold `LMSN`
    /// blob cleanly (keys themselves are scrubbed on `Drop` or purge completion).
    pub fn lock_broadcast_irreversible(&mut self) {
        self.broadcast_locked = true;
        self.zero_scrub_ram_only();
    }

    fn scrub_active_leaf_only(&mut self) {
        for slot in &mut self.active_leaf {
            slot.zero_scrub();
        }
        self.active_leaf.clear();
    }

    fn zero_scrub_ram_only(&mut self) {
        self.scrub_active_leaf_only();
        scrub_slot_in_place(&mut self.domain_tag, 0);
        scrub_bytes(&mut self.space_binding_blake3);
        for level in &mut self.frontier {
            scrub_vec_full_capacity(level, RetainedNodeRef::ZEROED);
        }
        scrub_vec_full_capacity(&mut self.leaf_index, RetainedNodeRef::ZEROED);
        scrub_watermark_map(&mut self.scope_watermarks);
        scrub_slot_in_place(&mut self.watermarks_dirty, false);
        scrub_slot_in_place(&mut self.total_nodes_stored, 0);
        scrub_slot_in_place(&mut self.total_records_appended, 0);
        scrub_slot_in_place(&mut self.min_seal_scheme, 0);
    }

    /// Deterministically zeroes all confined RAM buffers, node references, keys, watermarks,
    /// binding metadata, and scalar state across full capacity (`black_box(&mut ...)` + `SeqCst`).
    pub fn zero_scrub(&mut self) {
        self.zero_scrub_ram_only();
        for key in &mut self.persisted_blob_keys {
            key.zero_scrub();
        }
        self.persisted_blob_keys.clear();
    }
}

impl fmt::Debug for ConfinedRetainedStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedRetainedStore([REDACTED])")
    }
}

impl Drop for ConfinedRetainedStore {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ConfinedRollupInspection>();
    assert_send_sync::<ConfinedExpansionBatch>();
    assert_send_sync::<ConfinedRetainedStore>();
};

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::base_artifact::BaseArtifactError;
    use crate::framing::{AeadScheme, CoreCryptoError, HashScheme};
    use crate::ports::{CounterNonceSource, CryptoError, MemoryBlobStore, SlotKek, StorageError};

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
        fn put_blob(&self, _: &ValidatedRelKey, _: &[u8]) -> Result<(), StorageError> {
            Err(StorageError::TransientIo(std::io::ErrorKind::Interrupted))
        }
        fn get_blob(&self, _: &ValidatedRelKey, _: u64) -> Result<Option<Vec<u8>>, StorageError> {
            Err(StorageError::TransientIo(std::io::ErrorKind::NotFound))
        }
        fn delete_blob(&self, _: &ValidatedRelKey) -> Result<(), StorageError> {
            Err(StorageError::PathGuard(
                crate::path_policy::PathGuardError::EmptyPath,
            ))
        }
    }

    struct FailOnNthPutStore {
        inner: MemoryBlobStore,
        fail_on: usize,
        puts: AtomicUsize,
    }
    impl LocalBlobStore for FailOnNthPutStore {
        fn put_blob(&self, key: &ValidatedRelKey, bytes: &[u8]) -> Result<(), StorageError> {
            let n = self.puts.fetch_add(1, Ordering::SeqCst) + 1;
            if n == self.fail_on {
                return Err(StorageError::TransientIo(std::io::ErrorKind::WriteZero));
            }
            self.inner.put_blob(key, bytes)
        }
        fn get_blob(
            &self,
            key: &ValidatedRelKey,
            max: u64,
        ) -> Result<Option<Vec<u8>>, StorageError> {
            self.inner.get_blob(key, max)
        }
        fn delete_blob(&self, key: &ValidatedRelKey) -> Result<(), StorageError> {
            self.inner.delete_blob(key)
        }
    }

    #[test]
    fn confined_store_cold_watermark_merge_depth2_atomicity_release_and_error_variants() {
        let crypto = TestConfinedCrypto;
        let nonces = CounterNonceSource::new(101);
        let store = MemoryBlobStore::new();
        let mut raw_kek = [0x6Bu8; 32];
        let kek = SlotKek::from_bytes_zeroizing(&mut raw_kek).expect("kek");
        let space_bind = [0x33u8; 32];
        let cfg = RetainedStoreConfig {
            leaf_record_capacity: 2,
            max_expand_nodes_per_turn: 4,
            max_expand_bytes_per_turn: 8_192,
            max_stored_nodes: 256,
        };
        let mut conf = ConfinedRetainedStore::new(0x7001, space_bind, cfg).expect("conf store");
        assert_eq!(format!("{conf:?}"), "ConfinedRetainedStore([REDACTED])");

        // Build 16 confined leaves -> depth-2 rollup, with scope 55 gen=1 revoked at record 4.
        for i in 0u64..32 {
            let (scope_key, generation, kind) = match i {
                0 => (55, 1, RetainedRecordKind::Constraint),
                3 => (55, 2, RetainedRecordKind::RevocationTombstone),
                _ => (0, 1, RetainedRecordKind::Fact),
            };
            let _ = conf
                .append_record(
                    RetainedRecordInput {
                        span_id: i + 1,
                        epoch: i + 1,
                        scope_key,
                        generation,
                        kind,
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
        assert_eq!(conf.leaf_count(), 16);
        assert_eq!(conf.max_active_depth(), 2);
        let depth2_root = conf.frontier_digest_at(2, 0).expect("depth2").0;
        let leaf0 = conf.leaf_digest_at(0).expect("leaf 0").0;
        let leaf1 = conf.leaf_digest_at(1).expect("leaf 1").0;

        // Cold-restart test: a fresh ConfinedRetainedStore with empty RAM watermarks expands
        // leaf0 (Constraint scope=55 gen=1) + leaf1 (RevocationTombstone scope=55 gen=2) and
        // MUST merge in-batch watermarks so the revoked constraint is filtered out.
        let cold_restarted =
            ConfinedRetainedStore::new(0x7001, space_bind, cfg).expect("cold restart");
        let cold_batch = cold_restarted
            .expand_nodes(&[leaf0, leaf1], &store, &kek, &crypto, &crypto)
            .expect("cold expand");
        assert_eq!(cold_batch.len(), 2);
        assert_eq!(cold_batch.summary().filtered_out_count, 2);
        assert_eq!(cold_batch.summary().active_records, 2);

        // Depth-2 inspection + epoch-range expansion on confined store.
        let insp = conf
            .inspect_node_children(&depth2_root, &store, &kek, &crypto, &crypto)
            .expect("inspect depth2");
        assert_eq!(format!("{insp:?}"), "ConfinedRollupInspection([REDACTED])");
        assert_eq!(insp.depth, 2);
        assert_eq!(insp.child_count, 4);
        assert!(insp.child_digest_at(0).is_some());

        let ranged = conf
            .expand_subtree_in_epoch_range(&[depth2_root], (1, 4), &store, &kek, &crypto, &crypto)
            .expect("depth2 range expand");
        assert_eq!(ranged.len(), 2);
        assert_eq!(ranged.summary().filtered_out_count, 2);

        // INV-11 atomicity on storage failure during flush.
        let fail_store = FailOnNthPutStore {
            inner: MemoryBlobStore::new(),
            fail_on: 1,
            puts: AtomicUsize::new(0),
        };
        let mut atomic_conf =
            ConfinedRetainedStore::new(0x7001, space_bind, cfg).expect("atomic conf");
        let _ = atomic_conf
            .append_record(
                RetainedRecordInput {
                    span_id: 1,
                    epoch: 1,
                    scope_key: 1,
                    generation: 1,
                    kind: RetainedRecordKind::Fact,
                    payload: b"buffered",
                },
                &fail_store,
                &kek,
                &crypto,
                &crypto,
                &nonces,
            )
            .expect("first buffered");
        let err = atomic_conf
            .append_record(
                RetainedRecordInput {
                    span_id: 2,
                    epoch: 2,
                    scope_key: 1,
                    generation: 2,
                    kind: RetainedRecordKind::Constraint,
                    payload: b"triggers-flush-fail",
                },
                &fail_store,
                &kek,
                &crypto,
                &crypto,
                &nonces,
            )
            .unwrap_err();
        assert!(matches!(err, RetainedStoreError::StorageIo(_)));
        assert_eq!(atomic_conf.active_leaf_len(), 1);
        assert_eq!(atomic_conf.total_records_appended(), 1);
        assert_eq!(atomic_conf.total_nodes_stored(), 0);

        // Depth 1, 2, 3 Release + Broadcast lockout.
        conf.release_depth1_mask_scope(55, 10).expect("depth 1");
        conf.release_depth2_scrub_ram();
        assert_eq!(conf.active_leaf_len(), 0);
        let deleted = conf
            .release_depth3_purge_persistent(&store)
            .expect("depth 3");
        // 16 leaves + 4 depth-1 rollups + 1 depth-2 rollup + 1 LMSN watermark checkpoint = 22.
        assert_eq!(deleted, 22);
        assert_eq!(
            store
                .get_blob(&confined_retained_blob_key(&leaf0), LMSN_MAX_SEAL_BYTES)
                .expect("probe deleted"),
            None
        );
        assert_eq!(
            store
                .get_blob(
                    &confined_retained_watermark_key(0x7001, &space_bind),
                    LMSN_MAX_SEAL_BYTES
                )
                .expect("probe deleted wm"),
            None
        );

        let mut fail_del =
            ConfinedRetainedStore::new(0x7001, space_bind, cfg).expect("fail del store");
        let _ = fail_del
            .append_record(
                RetainedRecordInput {
                    span_id: 1,
                    epoch: 1,
                    scope_key: 0,
                    generation: 1,
                    kind: RetainedRecordKind::Fact,
                    payload: b"a",
                },
                &store,
                &kek,
                &crypto,
                &crypto,
                &nonces,
            )
            .expect("a");
        let _ = fail_del
            .flush_active_leaf(&store, &kek, &crypto, &crypto, &nonces)
            .expect("flush");
        assert!(matches!(
            fail_del.release_depth3_purge_persistent(&FailingDeleteStore),
            Err(RetainedStoreError::PathGuard(_))
        ));
        assert_eq!(fail_del.total_nodes_stored(), 0);

        conf.lock_broadcast_irreversible();
        assert!(conf.is_broadcast_locked());
        assert_eq!(conf.leaf_count(), 0);
        assert!(conf.leaf_digest_at(0).is_none());
        assert_eq!(
            conf.expand_nodes(&[leaf0], &store, &kek, &crypto, &crypto)
                .unwrap_err(),
            RetainedStoreError::BroadcastLockoutActive
        );

        // Fire Display across all RetainedStoreError variants.
        for e in [
            RetainedStoreError::StorageIo(std::io::ErrorKind::Interrupted),
            RetainedStoreError::MissingNode,
            RetainedStoreError::UnsupportedSealScheme(2),
            RetainedStoreError::BaseArtifact(BaseArtifactError::MissingProvenance),
            RetainedStoreError::SealSchemeDowngrade {
                min_required: 2,
                found: 1,
            },
            RetainedStoreError::UnsupportedFormatVersion(2),
            RetainedStoreError::MalformedFrame,
            RetainedStoreError::KeyUnwrapFailed,
            RetainedStoreError::AuthenticationFailed,
            RetainedStoreError::DomainTagMismatch,
            RetainedStoreError::SpaceBindingMismatch,
            RetainedStoreError::DigestMismatch,
            RetainedStoreError::CycleOrDepthViolation,
            RetainedStoreError::MalformedPayload,
            RetainedStoreError::LimitExceeded,
            RetainedStoreError::Crypto(CryptoError::RngFailed),
            RetainedStoreError::PathGuard(crate::path_policy::PathGuardError::EmptyPath),
            RetainedStoreError::BroadcastLockoutActive,
        ] {
            assert!(!e.to_string().is_empty());
        }
    }

    #[test]
    fn confined_diamond_dedup_batch_filtering_restart_watermark_and_post_lockout_depth3_purge() {
        let crypto = TestConfinedCrypto;
        let nonces = CounterNonceSource::new(777);
        let store = MemoryBlobStore::new();
        let mut raw_kek = [0x8Cu8; 32];
        let kek = SlotKek::from_bytes_zeroizing(&mut raw_kek).expect("kek");
        let space_bind = [0x44u8; 32];
        let cfg = RetainedStoreConfig {
            leaf_record_capacity: 4,
            max_expand_nodes_per_turn: 4,
            max_expand_bytes_per_turn: 160,
            max_stored_nodes: 256,
        };
        let mut conf = ConfinedRetainedStore::new(0x7099, space_bind, cfg).expect("conf");

        // Turn 5 constraint, Turn 60 revocation tombstone across 16 leaves.
        for turn in 1u64..=64 {
            let (scope_key, generation, kind) = match turn {
                5 => (88, 1, RetainedRecordKind::Constraint),
                60 => (88, 2, RetainedRecordKind::RevocationTombstone),
                _ => (0, 1, RetainedRecordKind::Fact),
            };
            let _ = conf
                .append_record(
                    RetainedRecordInput {
                        span_id: turn,
                        epoch: turn,
                        scope_key,
                        generation,
                        kind,
                        payload: b"secret_val",
                    },
                    &store,
                    &kek,
                    &crypto,
                    &crypto,
                    &nonces,
                )
                .expect("append");
        }
        let leaf0 = conf.leaf_digest_at(0).expect("l0").0;
        let leaf1 = conf.leaf_digest_at(1).expect("l1").0;
        let depth2_root = conf.frontier_digest_at(2, 0).expect("d2").0;
        let depth1_first = conf
            .inspect_node_children(&depth2_root, &store, &kek, &crypto, &crypto)
            .expect("d2 insp")
            .child_digest_at(0)
            .expect("d1")
            .0;

        // 1. Diamond [rollup_d1, leaf0]: leaf0 decrypted strictly once (4 leaves total, not 5).
        let diamond = conf
            .expand_nodes(&[depth1_first, leaf0], &store, &kek, &crypto, &crypto)
            .expect("diamond expand");
        assert_eq!(diamond.len(), 4);

        // 2. Restart with fresh ConfinedRetainedStore over same LocalBlobStore: expanding ONLY
        //    leaf1 (turn 5..8) MUST physically exclude & scrub the revoked turn-5 constraint!
        let restarted = ConfinedRetainedStore::new(0x7099, space_bind, cfg).expect("restarted");
        let batch = restarted
            .expand_nodes(&[leaf1], &store, &kek, &crypto, &crypto)
            .expect("restart expand");
        assert_eq!(batch.len(), 1);
        assert_eq!(batch.summary().active_records, 3);
        assert_eq!(batch.summary().filtered_out_count, 1);
        let opened = batch.node_at(0).expect("leaf1");
        assert_eq!(opened.record_count(), 3);
        for idx in 0..opened.record_count() {
            let meta = opened.record_meta_at(idx).expect("meta");
            assert_ne!(
                meta.span_id, 5,
                "revoked turn-5 record must be physically excluded from ConfinedExpansionBatch"
            );
        }

        // Epoch range filtering must also physically exclude out-of-epoch records from nodes.
        let ranged = restarted
            .expand_subtree_in_epoch_range(&[depth1_first], (6, 7), &store, &kek, &crypto, &crypto)
            .expect("ranged expand");
        assert_eq!(ranged.summary().active_records, 2);
        let total_node_recs: usize = (0..ranged.len())
            .map(|i| ranged.node_at(i).expect("n").record_count())
            .sum();
        assert_eq!(total_node_recs, 2);

        // 3. Post-lockout Depth 3 purge: lock_broadcast_irreversible MUST keep purge key ledger so
        //    release_depth3_purge_persistent deletes every cold LMSN blob (including checkpoint).
        conf.lock_broadcast_irreversible();
        assert!(conf.is_broadcast_locked());
        let purged = conf
            .release_depth3_purge_persistent(&store)
            .expect("post-lockout depth 3 purge");
        assert_eq!(purged, 22);
        assert_eq!(
            store
                .get_blob(&confined_retained_blob_key(&leaf0), LMSN_MAX_SEAL_BYTES)
                .expect("probe leaf0"),
            None
        );
        assert_eq!(
            store
                .get_blob(
                    &confined_retained_watermark_key(0x7099, &space_bind),
                    LMSN_MAX_SEAL_BYTES
                )
                .expect("probe wm"),
            None
        );

        // 4. Partial delete failure retains failed keys for clean retry.
        let mut retry_conf = ConfinedRetainedStore::new(0x709A, space_bind, cfg).expect("retry");
        let _ = retry_conf
            .append_record(
                RetainedRecordInput {
                    span_id: 1,
                    epoch: 1,
                    scope_key: 0,
                    generation: 1,
                    kind: RetainedRecordKind::Fact,
                    payload: b"persist",
                },
                &store,
                &kek,
                &crypto,
                &crypto,
                &nonces,
            )
            .expect("append");
        let _ = retry_conf
            .flush_active_leaf(&store, &kek, &crypto, &crypto, &nonces)
            .expect("flush");
        let l_key = confined_retained_blob_key(&retry_conf.leaf_digest_at(0).expect("l").0);
        assert!(
            retry_conf
                .release_depth3_purge_persistent(&FailingDeleteStore)
                .is_err()
        );
        assert_eq!(
            retry_conf
                .release_depth3_purge_persistent(&store)
                .expect("retry purge succeeds"),
            1
        );
        assert_eq!(
            store.get_blob(&l_key, LMSN_MAX_SEAL_BYTES).expect("probe"),
            None
        );
    }

    #[test]
    fn min_seal_scheme_rejects_zero_downgrade_and_scheme1_reads_while_accepting_scheme2() {
        use crate::aead_seal::SealDek;
        use crate::key_wrap::{
            DekWrapContext, DekWrapError, SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305, WrapKeyRole,
            WrappedDek,
        };

        struct Scheme2TestWrap([u8; 32]);
        impl DekWrapPort for Scheme2TestWrap {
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
                SealDek::from_bytes_zeroizing(&mut pt)
                    .map_err(|_| DekWrapError::AuthenticationFailed)
            }
        }

        let crypto = TestConfinedCrypto;
        let nonces = CounterNonceSource::new(601);
        let mut raw_k1 = [0x31u8; 32];
        let kek1 = SlotKek::from_bytes_zeroizing(&mut raw_k1).expect("kek1");
        let wrap2 = Scheme2TestWrap([0x52u8; 32]);
        let space_bind = [0x91u8; 32];
        let cfg = RetainedStoreConfig {
            leaf_record_capacity: 1,
            max_expand_nodes_per_turn: 4,
            max_expand_bytes_per_turn: 4096,
            max_stored_nodes: 32,
        };

        // 1. Reject zero and monotonic floor downgrade fail-closed.
        assert_eq!(
            ConfinedRetainedStore::new(0x8801, space_bind, cfg)
                .expect("init")
                .with_min_seal_scheme(0)
                .unwrap_err(),
            RetainedStoreError::UnsupportedSealScheme(0)
        );
        let raised = ConfinedRetainedStore::new(0x8801, space_bind, cfg)
            .expect("init")
            .with_min_seal_scheme(SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305)
            .expect("raise to scheme 2");
        assert_eq!(
            raised.min_seal_scheme(),
            SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305
        );
        assert_eq!(
            raised
                .with_min_seal_scheme(LMSN_SEAL_SCHEME_XCHACHA20_POLY1305)
                .unwrap_err(),
            RetainedStoreError::SealSchemeDowngrade {
                min_required: SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305,
                found: LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
            }
        );

        // 2. Persist 4 leaves + rollup + watermark checkpoint using scheme 1.
        let store1 = MemoryBlobStore::new();
        let mut s1 = ConfinedRetainedStore::new(0x8801, space_bind, cfg).expect("s1");
        for i in 1u64..=4 {
            let _ = s1
                .append_record(
                    RetainedRecordInput {
                        span_id: i,
                        epoch: i,
                        scope_key: 11,
                        generation: i,
                        kind: RetainedRecordKind::Constraint,
                        payload: b"scheme1-rec",
                    },
                    &store1,
                    &kek1,
                    &crypto,
                    &crypto,
                    &nonces,
                )
                .expect("append s1");
        }
        let leaf1_digest = s1.leaf_digest_at(0).expect("leaf1").0;
        let rollup1_digest = s1.frontier_digest_at(1, 0).expect("rollup1").0;

        // 3. Scheme-2-enforcing reader rejects scheme-1 leaf, rollup, watermark load, and flush merge.
        let mut strict_reader = ConfinedRetainedStore::new(0x8801, space_bind, cfg)
            .expect("strict")
            .with_min_seal_scheme(SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305)
            .expect("min 2");
        let expected_downgrade = RetainedStoreError::SealSchemeDowngrade {
            min_required: SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305,
            found: LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
        };
        assert_eq!(
            strict_reader
                .expand_nodes(&[leaf1_digest], &store1, &kek1, &crypto, &crypto)
                .unwrap_err(),
            expected_downgrade
        );
        assert_eq!(
            strict_reader
                .inspect_node_children(&rollup1_digest, &store1, &kek1, &crypto, &crypto)
                .unwrap_err(),
            expected_downgrade
        );
        assert_eq!(
            strict_reader
                .load_watermarks_checkpoint(&store1, &kek1, &crypto)
                .unwrap_err(),
            expected_downgrade
        );
        strict_reader
            .release_depth1_mask_scope(11, 9)
            .expect("mask");
        assert_eq!(
            strict_reader
                .persist_watermarks_checkpoint(&store1, &wrap2, &crypto, &nonces)
                .unwrap_err(),
            expected_downgrade
        );

        // 4. Scheme-2 persisted leaves, rollup, and watermark checkpoint succeed under min_seal_scheme = 2.
        let store2 = MemoryBlobStore::new();
        let mut s2 = ConfinedRetainedStore::new(0x8802, space_bind, cfg)
            .expect("s2")
            .with_min_seal_scheme(SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305)
            .expect("min 2");
        for i in 1u64..=4 {
            let _ = s2
                .append_record(
                    RetainedRecordInput {
                        span_id: i,
                        epoch: i,
                        scope_key: 22,
                        generation: i,
                        kind: RetainedRecordKind::Constraint,
                        payload: b"scheme2-rec",
                    },
                    &store2,
                    &wrap2,
                    &crypto,
                    &crypto,
                    &nonces,
                )
                .expect("append s2");
        }
        let leaf2_digest = s2.leaf_digest_at(0).expect("leaf2").0;
        let rollup2_digest = s2.frontier_digest_at(1, 0).expect("rollup2").0;
        let insp = s2
            .inspect_node_children(&rollup2_digest, &store2, &wrap2, &crypto, &crypto)
            .expect("inspect scheme2 rollup");
        assert_eq!(insp.depth, 1);
        assert_eq!(insp.child_count, 4);
        let batch = s2
            .expand_nodes(&[leaf2_digest], &store2, &wrap2, &crypto, &crypto)
            .expect("expand scheme2 leaf");
        assert_eq!(batch.len(), 1);
        let mut cold2 = ConfinedRetainedStore::new(0x8802, space_bind, cfg)
            .expect("cold2")
            .with_min_seal_scheme(SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305)
            .expect("min 2");
        assert_eq!(
            cold2
                .load_watermarks_checkpoint(&store2, &wrap2, &crypto)
                .expect("load scheme2 watermark"),
            1
        );
    }
}
