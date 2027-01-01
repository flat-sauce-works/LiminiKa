// name: apps/liminika/kit/src/shadow/control/retained_session.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! WASM-compatible (`--no-default-features`) dual-zone `Shadow` folded retained session
//! (`0 unsafe`, `0 float`, `0` direct OS I/O, `0` external deps, `0` LLM dependency, `0` new
//! `declassify`).
//!
//! Composes [`ShadowCompositeBoard`], [`PublicRetainedStore`] (`.lmnkb` `0x0500`/`0x0501`),
//! [`ConfinedRetainedZone`] (`LMSN` [`ConfinedRetainedStore`] + [`ConfinedSectorTree`] +
//! [`ConfinedFoldLog`]), Level-1 `0x0405` retained-reference tracing, bounded
//! [`PublicMediationIr`] retained context slot expansion, 3-depth `Release`, and irreversible
//! [`BroadcastProfile`] lockout.
//!
//! # `INV-09` Compile-Time Confinement
//! [`ConfinedRetainedZone`] is strictly Move-only and cannot be cloned:
//!
//! ```compile_fail,E0599
//! use liminika_kit::ConfinedRetainedZone;
//!
//! fn reject_clone(z: ConfinedRetainedZone) {
//!     let _ = z.clone();
//! }
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use liminika_runtime::{
    AeadCipherPort, BaseArtifactPolicy, BroadcastProfile, ConfinedExpansionBatch,
    ConfinedRetainedStore, DigestPort, LocalBlobStore, MAX_RETAINED_STORE_DEPTH,
    OpaqueRetainedRecord, PublicRetainedExpansion, PublicRetainedSigner, PublicRetainedStore,
    RETAINED_STORE_WIDTH, RetainedNodeDigest, RetainedNodeRef, RetainedRecordInput,
    RetainedRecordKind, RetainedStoreError, SignatureVerifierPort, SpaceId, TempNonceSource,
};
use liminika_shadow::{
    ConfinedContinuationPlan, ConfinedFoldLog, ConfinedSectorTree, ContextProvider, LocalFrameSpec,
};

use crate::error::KitError;
use crate::shadow::control::ablation::{
    CompositeTurnOutcome, CompositeTurnRequest, ShadowAblationStage,
};
use crate::shadow::control::board::ShadowCompositeBoard;
use crate::shadow::control::mediation_ir::{
    MAX_IR_RETAINED_BYTES, MAX_IR_RETAINED_SLOTS, PublicIrText, PublicMediationInput,
    PublicMediationIr, RetainedContextSlot, sanitize_retained_slot_text,
};

/// Three-depth `Release` hierarchy governing confined folded retained nodes and scratch buffers.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RetainedReleaseDepth {
    /// Depth 1 (Scope Mask): structurally revokes `scope_key` up to `generation` while keeping
    /// encrypted cold `LMSN` blobs untouched.
    ScopeMask = 1,
    /// Depth 2 (RAM Scrub): Depth 1 + deterministic in-place scrubbing of active confined RAM
    /// buffers, [`ConfinedSectorTree`], and [`ConfinedFoldLog`] (cold `LMSN` blobs retained).
    RamScrub = 2,
    /// Depth 3 (Persistent Purge): deletes every tracked cold `LMSN` blob from [`LocalBlobStore`]
    /// **before** irreversibly scrubbing all confined RAM state, [`ConfinedSectorTree`], and
    /// [`ConfinedFoldLog`].
    ColdBlobDeleteAndScrub = 3,
}

/// Move-only, redacted, `EA-04`-monitored confined retained store and scratch bundle owning
/// [`ConfinedRetainedStore`], [`ConfinedSectorTree`], and [`ConfinedFoldLog`].
///
/// Deterministically scrubs all three owned confined structures in place on [`Self::zero_scrub`]
/// and `Drop`.
pub struct ConfinedRetainedZone {
    store: ConfinedRetainedStore,
    sectors: ConfinedSectorTree,
    folds: ConfinedFoldLog,
}

impl ConfinedRetainedZone {
    /// Wraps a freshly initialized [`ConfinedRetainedStore`] alongside empty confined
    /// [`ConfinedSectorTree`] and [`ConfinedFoldLog`] scratch structures.
    #[must_use]
    pub fn new(store: ConfinedRetainedStore) -> Self {
        Self {
            store,
            sectors: ConfinedSectorTree::new(),
            folds: ConfinedFoldLog::new(),
        }
    }

    /// Returns `true` when the underlying confined store has latched irreversible broadcast
    /// lockout.
    #[inline]
    #[must_use]
    pub const fn is_broadcast_locked(&self) -> bool {
        self.store.is_broadcast_locked()
    }

    /// Returns the total count of persisted confined `LMSN` nodes tracked by this zone.
    #[inline]
    #[must_use]
    pub const fn total_nodes_stored(&self) -> usize {
        self.store.total_nodes_stored()
    }

    /// Returns the active-leaf buffered confined record count.
    #[inline]
    #[must_use]
    pub fn active_leaf_len(&self) -> usize {
        self.store.active_leaf_len()
    }

    /// Returns the count of tracked confined cold leaves (`0` once broadcast-locked).
    #[inline]
    #[must_use]
    pub fn leaf_count(&self) -> usize {
        self.store.leaf_count()
    }

    /// Returns the `index`-th tracked confined cold leaf BLAKE3 digest (`None` once
    /// broadcast-locked or out of bounds).
    #[inline]
    #[must_use]
    pub fn leaf_digest_at(&self, index: usize) -> Option<RetainedNodeDigest> {
        self.store.leaf_digest_at(index)
    }

    /// Returns the count of buffered confined `FoldRecord` entries in scratch RAM.
    #[inline]
    #[must_use]
    pub const fn fold_log_len(&self) -> u8 {
        self.folds.len()
    }

    /// Deterministically zeroes all confined retained RAM buffers, [`ConfinedSectorTree`], and
    /// [`ConfinedFoldLog`] in place (`EA-04` full-capacity `black_box(&mut ...)` + `SeqCst`).
    pub fn zero_scrub(&mut self) {
        self.store.zero_scrub();
        self.sectors.zero_scrub();
        self.folds.zero_scrub();
    }
}

impl fmt::Debug for ConfinedRetainedZone {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedRetainedZone([REDACTED])")
    }
}

impl Drop for ConfinedRetainedZone {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

/// Public-only expansion output carrying validated [`RetainedContextSlot`] entries ready for
/// [`PublicMediationIr`] alongside the underlying [`PublicRetainedExpansion`] metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicRetainedIrExpansion {
    /// Bounded UTF-8 public retained slots admitted for `DynamicTail` lowering.
    pub slots: Vec<RetainedContextSlot>,
    /// Underlying verified `.lmnkb` expansion summary and node references.
    pub expansion: PublicRetainedExpansion,
    /// Number of verified cold node references recorded into the attached runtime's `0x0405`
    /// `PublicRetainedRefRing`.
    pub trace_refs_recorded: usize,
    /// Number of non-UTF-8, tombstone, control/BiDi-tainted, or over-budget opaque records
    /// skipped during text slot projection.
    pub skipped_records: usize,
}

/// Strictly public, fixed-width (`Copy`, `0 alloc`, `0 float`, `INV-09`) snapshot of `4^d`
/// folded retained store state and optional per-turn public expansion counts.
///
/// Captures exclusively [`PublicRetainedStore`] and public autonomous constraint index counters
/// (`0` confined node counts, `0` confined expansion telemetry, `0` payload bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct PublicRetainedStatsSnapshot {
    /// Total persisted public `.lmnkb` cold nodes across all depths (`leaves + rollups`).
    pub total_nodes_stored: u64,
    /// Total persisted public depth-0 cold leaf nodes tracked in the store.
    pub cold_leaf_count: u64,
    /// Total persisted public folded internal rollup nodes (`depth >= 1`).
    pub folded_rollup_nodes: u64,
    /// Currently buffered records inside the public active leaf (`0..leaf_record_capacity`).
    pub active_leaf_records: u32,
    /// Cumulative public opaque records appended across this store's lifetime.
    pub total_records_appended: u64,
    /// Current active `O(log_4 T)` frontier node references across depths `0..=8`.
    pub frontier_ref_count: u16,
    /// Highest active `4^d` hierarchy depth containing at least one frontier node (`0..=8`).
    pub max_active_depth: u8,
    /// Active non-revoked public constraint scopes tracked in the autonomous index.
    pub active_constraint_scopes: u32,
    /// Cold public `.lmnkb` nodes expanded for this turn (`0` when no expansion ran).
    pub turn_expanded_nodes: u16,
    /// Bounded public [`RetainedContextSlot`] entries admitted into this turn.
    pub turn_admitted_slots: u16,
    /// Public records structurally filtered out by revocation or superseding on this turn.
    pub turn_filtered_out_records: u32,
}

impl PublicRetainedStatsSnapshot {
    /// Stamps per-turn public expansion counts onto this snapshot (`0 alloc`, `Copy`).
    #[inline]
    #[must_use]
    pub const fn with_turn_expansion(
        mut self,
        expanded_nodes: u16,
        admitted_slots: u16,
        filtered_out_records: u32,
    ) -> Self {
        self.turn_expanded_nodes = expanded_nodes;
        self.turn_admitted_slots = admitted_slots;
        self.turn_filtered_out_records = filtered_out_records;
        self
    }

    /// Derives per-turn expansion counts from a strictly public [`PublicRetainedIrExpansion`].
    #[inline]
    #[must_use]
    pub fn with_public_expansion(
        self,
        expansion: &PublicRetainedIrExpansion,
        total_admitted_slots: usize,
    ) -> Self {
        let expanded =
            u16::try_from(expansion.expansion.expanded_node_refs.len()).unwrap_or(u16::MAX);
        let admitted = u16::try_from(total_admitted_slots).unwrap_or(u16::MAX);
        let filtered = u32::try_from(expansion.expansion.filtered_out_count).unwrap_or(u32::MAX);
        self.with_turn_expansion(expanded, admitted, filtered)
    }
}

/// Deterministic index entry tracking the latest surviving public `Constraint` for one non-zero
/// `scope_key` and the cold leaf `.lmnkb` digest holding it (`None` while buffered in active leaf).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ActiveScopeConstraint {
    generation: u64,
    epoch: u64,
    leaf_digest: Option<[u8; 32]>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ReopenedPublicStats {
    cold_leaves: u64,
    rollup_nodes: u64,
    records: u64,
    frontier_refs: u16,
    max_depth: u8,
}

/// WASM-compatible dual-zone session orchestrating [`ShadowCompositeBoard`],
/// [`PublicRetainedStore`], optional [`ConfinedRetainedZone`], Level-1 `0x0405` retained-reference
/// tracing, 3-depth `Release`, and irreversible [`BroadcastProfile`] lockout.
pub struct ShadowRetainedSession {
    board: ShadowCompositeBoard,
    public_retained: PublicRetainedStore,
    active_scope_constraints: BTreeMap<u64, ActiveScopeConstraint>,
    reopened_cold_leaves: Vec<RetainedNodeRef>,
    reopened_frontier_roots: Vec<[u8; 32]>,
    reopened_stats: ReopenedPublicStats,
    confined_zone: Option<ConfinedRetainedZone>,
    broadcast_locked: bool,
}

impl ShadowRetainedSession {
    /// Creates a new dual-zone session from an initialized [`ShadowCompositeBoard`],
    /// [`PublicRetainedStore`], and optional [`ConfinedRetainedStore`].
    ///
    /// If the attached `Runtime` is already broadcast-locked, any supplied confined store is
    /// immediately locked, scrubbed, and dropped. When reopening a pre-populated store, call
    /// [`Self::sync_public_retained_index`] or [`Self::reopen_public_retained_from_digests`] to
    /// rebuild the deterministic active-constraint leaf index.
    #[must_use]
    pub fn new(
        board: ShadowCompositeBoard,
        public_retained: PublicRetainedStore,
        confined_retained: Option<ConfinedRetainedStore>,
    ) -> Self {
        let already_locked = board.is_runtime_broadcast_locked();
        let confined_zone = if already_locked {
            if let Some(mut s) = confined_retained {
                s.lock_broadcast_irreversible();
            }
            None
        } else {
            confined_retained.map(ConfinedRetainedZone::new)
        };
        Self {
            board,
            public_retained,
            active_scope_constraints: BTreeMap::new(),
            reopened_cold_leaves: Vec::new(),
            reopened_frontier_roots: Vec::new(),
            reopened_stats: ReopenedPublicStats::default(),
            confined_zone,
            broadcast_locked: already_locked,
        }
    }

    /// Borrows the underlying [`ShadowCompositeBoard`].
    #[inline]
    #[must_use]
    pub const fn board(&self) -> &ShadowCompositeBoard {
        &self.board
    }

    /// Executes one public-zone composite turn on the underlying [`ShadowCompositeBoard`].
    ///
    /// # Errors
    /// Returns [`KitError`] on validation, mediation, runtime, or cold telemetry sink failure.
    pub fn step_public(
        &mut self,
        req: &CompositeTurnRequest,
        provider: &dyn ContextProvider,
    ) -> Result<CompositeTurnOutcome, KitError> {
        self.board.step_public(req, provider)
    }

    /// Updates the default ablation stage on the underlying [`ShadowCompositeBoard`].
    pub fn set_ablation_stage(&mut self, stage: ShadowAblationStage) {
        self.board.set_ablation_stage(stage);
    }

    /// Resets per-session public search history on the underlying [`ShadowCompositeBoard`].
    pub fn reset_public_session(&mut self) {
        self.board.reset_session();
    }

    /// Replaces the attached `Runtime` on the underlying [`ShadowCompositeBoard`] while
    /// monotonically preserving any active irreversible `BroadcastProfile` lockout latch.
    pub fn replace_runtime(&mut self, runtime: Option<(liminika_runtime::Runtime, SpaceId)>) {
        let _ = self.board.replace_runtime(runtime);
        if self.board.is_runtime_broadcast_locked() {
            self.broadcast_locked = true;
            if let Some(mut zone) = self.confined_zone.take() {
                zone.store.lock_broadcast_irreversible();
                zone.zero_scrub();
            }
        }
    }

    /// Crate-internal mutable access strictly for `llama_bridge` public-zone execution helpers
    /// (never exposed publicly so external callers cannot bypass `ShadowRetainedSession` lockout).
    #[cfg(feature = "llm")]
    #[inline]
    pub(crate) fn board_mut_for_public_bridge(&mut self) -> &mut ShadowCompositeBoard {
        &mut self.board
    }

    /// Borrows the public `.lmnkb` `4^d` [`PublicRetainedStore`].
    #[inline]
    #[must_use]
    pub const fn public_retained(&self) -> &PublicRetainedStore {
        &self.public_retained
    }

    /// Persists the active public revocation watermark checkpoint (`0x0502`) to `store` without
    /// exposing `&mut PublicRetainedStore` publicly (preventing active-constraint index drift).
    ///
    /// # Errors
    /// Returns [`KitError::Retained`] on tamper in existing checkpoint, encoding, signing, or
    /// storage failure.
    pub fn persist_public_retained_watermarks_checkpoint(
        &mut self,
        store: &dyn LocalBlobStore,
        digest_port: &dyn DigestPort,
        signer: Option<PublicRetainedSigner<'_>>,
    ) -> Result<(), KitError> {
        Ok(self
            .public_retained
            .persist_watermarks_checkpoint(store, digest_port, signer)?)
    }

    #[cfg(feature = "llm")]
    pub(crate) fn enforce_not_broadcast_locked(&mut self) -> Result<(), KitError> {
        let _ = self.enforce_confined_mutable()?;
        Ok(())
    }

    /// Returns `true` when irreversible `PublicOnly` broadcast lockout is active on either this
    /// session or the underlying [`ShadowCompositeBoard`] runtime.
    #[inline]
    #[must_use]
    pub fn is_broadcast_locked(&self) -> bool {
        self.broadcast_locked || self.board.is_runtime_broadcast_locked()
    }

    /// Returns `true` iff a live [`ConfinedRetainedZone`] is currently attached and broadcast
    /// lockout is inactive.
    #[inline]
    #[must_use]
    pub fn has_confined_zone(&self) -> bool {
        !self.is_broadcast_locked() && self.confined_zone.is_some()
    }

    /// Borrows the live [`ConfinedRetainedZone`], if attached and not broadcast-locked.
    #[inline]
    #[must_use]
    pub fn confined_zone(&self) -> Option<&ConfinedRetainedZone> {
        if self.is_broadcast_locked() {
            None
        } else {
            self.confined_zone.as_ref()
        }
    }

    fn latch_broadcast_lockout(&mut self) {
        self.broadcast_locked = true;
        if let Some(zone) = self.confined_zone.as_mut() {
            zone.store.lock_broadcast_irreversible();
            zone.sectors.zero_scrub();
            zone.folds.zero_scrub();
            if zone.store.persisted_blob_count() == 0
                && let Some(mut dropped) = self.confined_zone.take()
            {
                dropped.zero_scrub();
            }
        }
    }

    fn enforce_confined_mutable(&mut self) -> Result<&mut ConfinedRetainedZone, KitError> {
        if self.is_broadcast_locked() {
            self.latch_broadcast_lockout();
            return Err(KitError::Retained(
                RetainedStoreError::BroadcastLockoutActive,
            ));
        }
        self.confined_zone.as_mut().ok_or(KitError::Retained(
            RetainedStoreError::BroadcastLockoutActive,
        ))
    }

    /// Irreversibly locks this session and any attached `Runtime` into `PublicOnly` broadcast
    /// lockout (`0` unlock path): scrubs confined RAM/sector/fold state immediately, latches
    /// `broadcast_locked = true`, preserves cold purge key paths when cold `LMSN` blobs remain so
    /// a follow-up Depth-3 `release_confined_retained` can erase them without orphans, and returns
    /// the affine [`BroadcastProfile`] witness when a `Runtime` is attached.
    #[must_use]
    pub fn lock_broadcast_irreversible(&mut self) -> Option<BroadcastProfile> {
        let profile = self.board.lock_runtime_broadcast_profile();
        self.latch_broadcast_lockout();
        profile
    }

    /// Appends one strictly public opaque record into [`PublicRetainedStore`], recording any
    /// newly persisted cold `.lmnkb` node digests into the attached runtime's `0x0405`
    /// `PublicRetainedRefRing` and updating the deterministic active-constraint index (`INV-09`:
    /// zero access to confined state).
    ///
    /// # Errors
    /// Returns [`KitError::Retained`] on store cap, digest, encoding, or storage error.
    pub fn append_public_retained_record(
        &mut self,
        input: RetainedRecordInput<'_>,
        store: &dyn LocalBlobStore,
        digest_port: &dyn DigestPort,
        signer: Option<PublicRetainedSigner<'_>>,
    ) -> Result<Vec<RetainedNodeRef>, KitError> {
        let persisted = self
            .public_retained
            .append_record(input, store, digest_port, signer)?;
        for node_ref in &persisted {
            let _ = self
                .board
                .record_public_retained_ref(node_ref.domain_tag, node_ref.node_blake3);
        }
        let flushed_leaves: Vec<[u8; 32]> = persisted
            .iter()
            .filter(|r| r.depth == 0)
            .map(|r| r.node_blake3)
            .collect();
        match flushed_leaves.as_slice() {
            [] => {
                self.observe_public_index_record(
                    input.scope_key,
                    input.generation,
                    input.epoch,
                    input.kind,
                    None,
                );
            }
            [only_leaf] => {
                self.bind_active_leaf_constraints(*only_leaf);
                let input_leaf = if self.public_retained.active_leaf_len() == 0 {
                    Some(*only_leaf)
                } else {
                    None
                };
                self.observe_public_index_record(
                    input.scope_key,
                    input.generation,
                    input.epoch,
                    input.kind,
                    input_leaf,
                );
            }
            [pre_leaf, now_leaf, ..] => {
                self.bind_active_leaf_constraints(*pre_leaf);
                self.observe_public_index_record(
                    input.scope_key,
                    input.generation,
                    input.epoch,
                    input.kind,
                    Some(*now_leaf),
                );
            }
        }
        Ok(persisted)
    }

    /// Explicitly flushes the active public retained leaf, binds buffered active-leaf constraint
    /// index entries to the persisted `.lmnkb` digest, and records persisted nodes into `0x0405`.
    ///
    /// # Errors
    /// Returns [`KitError::Retained`] on ceiling, encoding, or storage error.
    pub fn flush_public_retained_leaf(
        &mut self,
        store: &dyn LocalBlobStore,
        digest_port: &dyn DigestPort,
        signer: Option<PublicRetainedSigner<'_>>,
    ) -> Result<Vec<RetainedNodeRef>, KitError> {
        let persisted = self
            .public_retained
            .flush_active_leaf(store, digest_port, signer)?;
        for node_ref in &persisted {
            let _ = self
                .board
                .record_public_retained_ref(node_ref.domain_tag, node_ref.node_blake3);
        }
        if let Some(leaf) = persisted.iter().find(|r| r.depth == 0) {
            self.bind_active_leaf_constraints(leaf.node_blake3);
        }
        Ok(persisted)
    }

    /// Structurally revokes public `scope_key` up to `generation` at Depth 1 (Scope Mask),
    /// pruning superseded entries from the deterministic active-constraint index immediately.
    pub fn mask_public_retained_scope(&mut self, scope_key: u64, generation: u64) {
        self.public_retained
            .mask_scope_depth1(scope_key, generation);
        self.observe_public_index_record(
            scope_key,
            generation,
            0,
            RetainedRecordKind::RevocationTombstone,
            None,
        );
    }

    /// Replaces the public retained store cleanly and clears all tracked active-constraint and
    /// reopened cold-leaf indexes.
    pub fn reset_public_retained(&mut self, fresh: PublicRetainedStore) {
        self.public_retained = fresh;
        self.active_scope_constraints.clear();
        self.reopened_cold_leaves.clear();
        self.reopened_frontier_roots.clear();
        self.reopened_stats = ReopenedPublicStats::default();
    }

    /// Rebuilds the deterministic active-constraint leaf index from the currently attached
    /// [`PublicRetainedStore`]'s active frontier, any previously reopened cold roots, active
    /// leaf, and any persisted `0x0502` watermark checkpoint in `store` without mutating `0x0405`
    /// trace state.
    ///
    /// Returns the number of active non-revoked constraint scopes indexed.
    ///
    /// # Errors
    /// Returns [`KitError::Retained`] fail-closed on tamper, signature, or storage failure.
    pub fn sync_public_retained_index(
        &mut self,
        store: &dyn LocalBlobStore,
        policy: &BaseArtifactPolicy,
        digest_port: &dyn DigestPort,
        sig_port: &dyn SignatureVerifierPort,
    ) -> Result<usize, KitError> {
        let mut root_digests: Vec<[u8; 32]> = Vec::new();
        for depth in 0..=MAX_RETAINED_STORE_DEPTH {
            for node in self.public_retained.frontier_at_depth(depth) {
                root_digests.push(node.node_blake3);
            }
        }
        root_digests.extend_from_slice(&self.reopened_frontier_roots);
        self.reopen_public_retained_from_digests(
            &root_digests,
            store,
            policy,
            digest_port,
            sig_port,
        )
    }

    /// Reopens and rebuilds the deterministic active-constraint and cold-leaf indexes from
    /// persisted public `.lmnkb` root or leaf digests (plus any `0x0502` watermark checkpoint and
    /// buffered active leaf) without mutating `0x0405` trace state.
    ///
    /// Uses exact digest set differences (never scalar cardinality subtraction) so reopened
    /// frontier, rollup, leaf, and record statistics remain 1:1 equivalent to live session
    /// statistics across rollups, duplicate/overlapping root inputs, and mixed live+cold trees.
    ///
    /// Returns the number of active non-revoked constraint scopes indexed.
    ///
    /// # Errors
    /// Returns [`KitError::Retained`] fail-closed on tamper, cycle, signature, or storage failure.
    pub fn reopen_public_retained_from_digests(
        &mut self,
        root_or_leaf_digests: &[[u8; 32]],
        store: &dyn LocalBlobStore,
        policy: &BaseArtifactPolicy,
        digest_port: &dyn DigestPort,
        sig_port: &dyn SignatureVerifierPort,
    ) -> Result<usize, KitError> {
        let _ = self.public_retained.load_watermarks_checkpoint(
            store,
            policy,
            digest_port,
            sig_port,
        )?;

        let mut discovered_leaves: BTreeMap<[u8; 32], RetainedNodeRef> = BTreeMap::new();
        let mut live_leaf_digests: BTreeSet<[u8; 32]> = BTreeSet::new();
        for leaf in self.public_retained.leaf_refs() {
            discovered_leaves.insert(leaf.node_blake3, *leaf);
            live_leaf_digests.insert(leaf.node_blake3);
        }

        let mut live_frontier_roots: BTreeSet<[u8; 32]> = BTreeSet::new();
        let mut live_rollup_stack: Vec<[u8; 32]> = Vec::new();
        for depth in 0..=MAX_RETAINED_STORE_DEPTH {
            for node in self.public_retained.frontier_at_depth(depth) {
                live_frontier_roots.insert(node.node_blake3);
                if depth > 0 {
                    live_rollup_stack.push(node.node_blake3);
                }
            }
        }
        let mut live_rollup_digests: BTreeSet<[u8; 32]> = BTreeSet::new();
        let mut child_digests_seen: BTreeSet<[u8; 32]> = BTreeSet::new();
        while let Some(digest) = live_rollup_stack.pop() {
            if !live_rollup_digests.insert(digest) {
                continue;
            }
            let insp = self.public_retained.inspect_node_children(
                &digest,
                store,
                policy,
                digest_port,
                sig_port,
            )?;
            for child in insp.child_digests {
                child_digests_seen.insert(child);
                if insp.node_ref.depth > 1 {
                    live_rollup_stack.push(child);
                }
            }
        }

        let mut unique_roots: BTreeSet<[u8; 32]> = BTreeSet::new();
        for digest in root_or_leaf_digests {
            unique_roots.insert(*digest);
        }

        let mut visited_rollups: BTreeMap<[u8; 32], u8> = BTreeMap::new();
        let mut cached_leaf_expansions: BTreeMap<[u8; 32], PublicRetainedExpansion> =
            BTreeMap::new();
        let mut stack: Vec<[u8; 32]> = unique_roots.iter().copied().collect();
        while let Some(digest) = stack.pop() {
            if discovered_leaves.contains_key(&digest)
                || visited_rollups.contains_key(&digest)
                || live_rollup_digests.contains(&digest)
            {
                continue;
            }
            match self.public_retained.inspect_node_children(
                &digest,
                store,
                policy,
                digest_port,
                sig_port,
            ) {
                Ok(insp) => {
                    visited_rollups.insert(digest, insp.node_ref.depth);
                    for child in insp.child_digests {
                        child_digests_seen.insert(child);
                        stack.push(child);
                    }
                }
                Err(RetainedStoreError::MalformedPayload) => {
                    // `inspect_node_children` returns `MalformedPayload` when `depth == 0` (leaf);
                    // verify, index, and cache the expansion once to avoid double decoding.
                    let exp = self.public_retained.expand_nodes(
                        &[digest],
                        false,
                        store,
                        policy,
                        digest_port,
                        sig_port,
                    )?;
                    if let Some(leaf_ref) = exp
                        .expanded_node_refs
                        .iter()
                        .copied()
                        .find(|r| r.depth == 0 && r.node_blake3 == digest)
                    {
                        discovered_leaves.insert(digest, leaf_ref);
                        cached_leaf_expansions.insert(digest, exp);
                    } else {
                        return Err(KitError::Retained(RetainedStoreError::MalformedPayload));
                    }
                }
                Err(err) => return Err(KitError::Retained(err)),
            }
        }

        let mut ordered_leaves: Vec<RetainedNodeRef> = discovered_leaves.into_values().collect();
        ordered_leaves.sort_by_key(|r| (r.min_epoch, r.max_epoch, r.node_blake3));

        let mut rebuilt_constraints: BTreeMap<u64, ActiveScopeConstraint> = BTreeMap::new();
        let mut reopened_records: u64 = 0;
        let mut reopened_only_leaves: u64 = 0;
        for leaf in &ordered_leaves {
            let exp = match cached_leaf_expansions.remove(&leaf.node_blake3) {
                Some(cached) => cached,
                None => self.public_retained.expand_nodes(
                    &[leaf.node_blake3],
                    false,
                    store,
                    policy,
                    digest_port,
                    sig_port,
                )?,
            };
            if !live_leaf_digests.contains(&leaf.node_blake3) {
                reopened_only_leaves = reopened_only_leaves.saturating_add(1);
                let leaf_total = exp.records.len().saturating_add(exp.filtered_out_count) as u64;
                reopened_records = reopened_records.saturating_add(leaf_total);
            }
            for rec in &exp.records {
                if rec.meta.kind == RetainedRecordKind::Constraint && rec.meta.scope_key != 0 {
                    record_rebuilt_constraint(
                        &mut rebuilt_constraints,
                        rec.meta.scope_key,
                        rec.meta.generation,
                        rec.meta.epoch,
                        Some(leaf.node_blake3),
                    );
                }
            }
        }

        if self.public_retained.active_leaf_len() > 0 {
            let exp = self.public_retained.expand_nodes(
                &[],
                true,
                store,
                policy,
                digest_port,
                sig_port,
            )?;
            for rec in &exp.records {
                if rec.meta.kind == RetainedRecordKind::Constraint && rec.meta.scope_key != 0 {
                    record_rebuilt_constraint(
                        &mut rebuilt_constraints,
                        rec.meta.scope_key,
                        rec.meta.generation,
                        rec.meta.epoch,
                        None,
                    );
                }
            }
        }

        let reopened_rollups = visited_rollups
            .keys()
            .filter(|d| !live_rollup_digests.contains(*d))
            .count() as u64;
        let reopened_max_depth = visited_rollups
            .iter()
            .filter(|(d, _)| !live_rollup_digests.contains(*d))
            .map(|(_, &depth)| depth)
            .max()
            .unwrap_or(0);
        let minimal_reopened_roots: Vec<[u8; 32]> = unique_roots
            .iter()
            .copied()
            .filter(|d| {
                !child_digests_seen.contains(d)
                    && !live_frontier_roots.contains(d)
                    && !live_leaf_digests.contains(d)
                    && !live_rollup_digests.contains(d)
            })
            .collect();
        let reopened_frontier = u16::try_from(minimal_reopened_roots.len()).unwrap_or(u16::MAX);
        self.active_scope_constraints = rebuilt_constraints;
        self.reopened_cold_leaves = ordered_leaves;
        self.reopened_frontier_roots = minimal_reopened_roots;
        self.reopened_stats = ReopenedPublicStats {
            cold_leaves: reopened_only_leaves,
            rollup_nodes: reopened_rollups,
            records: reopened_records,
            frontier_refs: reopened_frontier,
            max_depth: reopened_max_depth,
        };
        Ok(self.active_scope_constraints.len())
    }

    /// Returns the count of active non-revoked constraint scopes currently tracked in the
    /// deterministic autonomous index.
    #[inline]
    #[must_use]
    pub fn active_constraint_scope_count(&self) -> usize {
        self.active_scope_constraints.len()
    }

    /// Captures an `O(1)`, zero-allocation [`PublicRetainedStatsSnapshot`] from the strictly
    /// public `4^d` retained store, reopened cold-tree summary, and public autonomous constraint
    /// index (`INV-09`: zero access to confined state).
    #[inline]
    #[must_use]
    pub fn public_retained_stats(&self) -> PublicRetainedStatsSnapshot {
        let live_total = self.public_retained.total_nodes_stored() as u64;
        let live_leaves = self.public_retained.leaf_refs().len() as u64;
        let live_rollups = live_total.saturating_sub(live_leaves);
        let cold_leaf_count = live_leaves.saturating_add(self.reopened_stats.cold_leaves);
        let folded_rollup_nodes = live_rollups.saturating_add(self.reopened_stats.rollup_nodes);
        let total_nodes_stored = cold_leaf_count.saturating_add(folded_rollup_nodes);
        let live_frontier =
            u16::try_from(self.public_retained.frontier_ref_count()).unwrap_or(u16::MAX);
        PublicRetainedStatsSnapshot {
            total_nodes_stored,
            cold_leaf_count,
            folded_rollup_nodes,
            active_leaf_records: u32::try_from(self.public_retained.active_leaf_len())
                .unwrap_or(u32::MAX),
            total_records_appended: self
                .public_retained
                .total_records_appended()
                .saturating_add(self.reopened_stats.records),
            frontier_ref_count: live_frontier.saturating_add(self.reopened_stats.frontier_refs),
            max_active_depth: self
                .public_retained
                .max_active_depth()
                .max(self.reopened_stats.max_depth),
            active_constraint_scopes: u32::try_from(self.active_scope_constraints.len())
                .unwrap_or(u32::MAX),
            turn_expanded_nodes: 0,
            turn_admitted_slots: 0,
            turn_filtered_out_records: 0,
        }
    }

    /// Deterministically selects and expands up to `max_leaves` (`<= 4`) cold public `.lmnkb`
    /// leaves without any external answer key:
    /// 1. Prioritizes distinct cold leaves holding the latest surviving `Constraint` per active
    ///    `scope_key` (newest update first, deterministic digest tie-break),
    /// 2. Fills any remaining leaf slots with the most recent cold leaves,
    /// 3. Optionally includes the buffered active leaf,
    /// 4. Expands, verifies BLAKE3/signatures, records every cold ref into `0x0405`, and applies
    ///    the unified bounded slot admission rule (all surviving `Constraint`s prioritized before
    ///    newest `Fact`s within `MAX_IR_RETAINED_SLOTS` / `MAX_IR_RETAINED_BYTES`, emitted in
    ///    chronological order).
    ///
    /// # Errors
    /// Returns [`KitError::Retained`] fail-closed on tamper, missing node, signature, or cap error.
    pub fn expand_public_retained_autonomous(
        &mut self,
        max_leaves: usize,
        include_active_leaf: bool,
        store: &dyn LocalBlobStore,
        policy: &BaseArtifactPolicy,
        digest_port: &dyn DigestPort,
        sig_port: &dyn SignatureVerifierPort,
    ) -> Result<PublicRetainedIrExpansion, KitError> {
        let leaf_cap = max_leaves.min(RETAINED_STORE_WIDTH);
        let cold_leaves = self.merged_cold_leaf_refs();
        let leaf_order: BTreeMap<[u8; 32], (u64, u64)> = cold_leaves
            .iter()
            .map(|r| (r.node_blake3, (r.min_epoch, r.max_epoch)))
            .collect();

        // 1. Aggregate latest `(epoch, generation)` per cold leaf holding surviving constraints.
        let mut constraint_leaves: BTreeMap<[u8; 32], (u64, u64)> = BTreeMap::new();
        for entry in self.active_scope_constraints.values() {
            if let Some(digest) = entry.leaf_digest {
                let rank = (entry.epoch, entry.generation);
                constraint_leaves
                    .entry(digest)
                    .and_modify(|cur| {
                        if rank > *cur {
                            *cur = rank;
                        }
                    })
                    .or_insert(rank);
            }
        }
        let mut ranked_constraint_leaves: Vec<([u8; 32], (u64, u64))> =
            constraint_leaves.into_iter().collect();
        ranked_constraint_leaves.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut selected: Vec<[u8; 32]> = Vec::with_capacity(leaf_cap);
        for (digest, _) in ranked_constraint_leaves {
            if selected.len() >= leaf_cap {
                break;
            }
            selected.push(digest);
        }

        // 2. Fill remaining leaf budget with the most recent cold leaves.
        for leaf in cold_leaves.iter().rev() {
            if selected.len() >= leaf_cap {
                break;
            }
            if !selected.contains(&leaf.node_blake3) {
                selected.push(leaf.node_blake3);
            }
        }

        // Canonical chronological ordering so `0x0405` trace recording is 100% deterministic.
        selected.sort_by_key(|d| {
            let bounds = leaf_order.get(d).copied().unwrap_or((u64::MAX, u64::MAX));
            (bounds.0, bounds.1, *d)
        });

        self.expand_public_retained_for_ir(
            &selected,
            include_active_leaf,
            store,
            policy,
            digest_port,
            sig_port,
        )
    }

    /// Atomically verifies and expands public `.lmnkb` retained nodes into bounded, sanitized
    /// UTF-8 [`RetainedContextSlot`] entries ready for [`PublicMediationIr`] while recording every
    /// expanded cold node digest into the attached runtime's `0x0405` `PublicRetainedRefRing`.
    ///
    /// When surviving records exceed `MAX_IR_RETAINED_SLOTS` (`16`) or `MAX_IR_RETAINED_BYTES`
    /// (`4 KiB`), surviving `Constraint` entries (newest first) are admitted ahead of remaining
    /// `Fact` entries (newest first) and emitted in chronological order.
    ///
    /// # Errors
    /// Returns [`KitError::Retained`] fail-closed on tamper, cycle, `domain_tag` mismatch, missing
    /// node, or per-turn cap overflow (zero `0x0405` writes on error, preserving `INV-11`).
    pub fn expand_public_retained_for_ir(
        &mut self,
        target_digests: &[[u8; 32]],
        include_active_leaf: bool,
        store: &dyn LocalBlobStore,
        policy: &BaseArtifactPolicy,
        digest_port: &dyn DigestPort,
        sig_port: &dyn SignatureVerifierPort,
    ) -> Result<PublicRetainedIrExpansion, KitError> {
        let expansion = self.public_retained.expand_nodes(
            target_digests,
            include_active_leaf,
            store,
            policy,
            digest_port,
            sig_port,
        )?;

        let mut trace_refs_recorded = 0usize;
        for node_ref in &expansion.expanded_node_refs {
            if self
                .board
                .record_public_retained_ref(node_ref.domain_tag, node_ref.node_blake3)
            {
                trace_refs_recorded = trace_refs_recorded.saturating_add(1);
            }
        }

        let (slots, skipped_records) = select_bounded_ir_slots(&expansion.records);

        Ok(PublicRetainedIrExpansion {
            slots,
            expansion,
            trace_refs_recorded,
            skipped_records,
        })
    }

    fn bind_active_leaf_constraints(&mut self, leaf_digest: [u8; 32]) {
        for entry in self.active_scope_constraints.values_mut() {
            if entry.leaf_digest.is_none() {
                entry.leaf_digest = Some(leaf_digest);
            }
        }
    }

    fn observe_public_index_record(
        &mut self,
        scope_key: u64,
        generation: u64,
        epoch: u64,
        kind: RetainedRecordKind,
        leaf_digest: Option<[u8; 32]>,
    ) {
        if scope_key == 0 {
            return;
        }
        match kind {
            RetainedRecordKind::Fact => {}
            RetainedRecordKind::RevocationTombstone => {
                let cut = self
                    .public_retained
                    .scope_revoked_up_to(scope_key)
                    .map_or(generation, |rev| rev.max(generation));
                if self
                    .active_scope_constraints
                    .get(&scope_key)
                    .is_some_and(|e| e.generation <= cut)
                {
                    self.active_scope_constraints.remove(&scope_key);
                }
            }
            RetainedRecordKind::Constraint => {
                if !self
                    .public_retained
                    .scope_allows_constraint(scope_key, generation)
                {
                    return;
                }
                let replace = self
                    .active_scope_constraints
                    .get(&scope_key)
                    .is_none_or(|cur| {
                        generation > cur.generation
                            || (generation == cur.generation && epoch >= cur.epoch)
                    });
                if replace {
                    self.active_scope_constraints.insert(
                        scope_key,
                        ActiveScopeConstraint {
                            generation,
                            epoch,
                            leaf_digest,
                        },
                    );
                }
            }
        }
    }

    fn merged_cold_leaf_refs(&self) -> Vec<RetainedNodeRef> {
        let mut by_digest: BTreeMap<[u8; 32], RetainedNodeRef> = BTreeMap::new();
        for leaf in &self.reopened_cold_leaves {
            by_digest.insert(leaf.node_blake3, *leaf);
        }
        for leaf in self.public_retained.leaf_refs() {
            by_digest.insert(leaf.node_blake3, *leaf);
        }
        let mut ordered: Vec<RetainedNodeRef> = by_digest.into_values().collect();
        ordered.sort_by_key(|r| (r.min_epoch, r.max_epoch, r.node_blake3));
        ordered
    }

    /// Builds a modality-agnostic [`PublicMediationIr`] combining `input` and `outcome`.
    #[must_use]
    pub fn build_public_mediation_ir(
        &self,
        input: &PublicMediationInput<'_>,
        outcome: &CompositeTurnOutcome,
    ) -> PublicMediationIr {
        PublicMediationIr::build(input, outcome)
    }

    /// Appends one confined opaque record into [`ConfinedRetainedZone`] (`LMSN` AEAD in `store`),
    /// strictly isolated from public retained state, public telemetry, and `0x0405` (`INV-09`).
    ///
    /// # Errors
    /// Returns [`KitError::Retained`] (`BroadcastLockoutActive`) when locked or detached, or any
    /// seal/limit/storage failure.
    pub fn append_confined_retained_record(
        &mut self,
        input: RetainedRecordInput<'_>,
        store: &dyn LocalBlobStore,
        keys: &dyn liminika_runtime::DekWrapPort,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<usize, KitError> {
        let zone = self.enforce_confined_mutable()?;
        Ok(zone
            .store
            .append_record(input, store, keys, aead, digest_port, nonce_source)?)
    }

    /// Explicitly flushes buffered confined records into an orthogonal `LMSN` cold blob.
    ///
    /// # Errors
    /// Returns [`KitError::Retained`] on broadcast lockout, sealing, ceiling, or storage failure.
    pub fn flush_confined_retained_leaf(
        &mut self,
        store: &dyn LocalBlobStore,
        keys: &dyn liminika_runtime::DekWrapPort,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<usize, KitError> {
        let zone = self.enforce_confined_mutable()?;
        Ok(zone
            .store
            .flush_active_leaf(store, keys, aead, digest_port, nonce_source)?)
    }

    /// Atomically verifies and decrypts confined `LMSN` retained nodes inside a move-only
    /// [`ConfinedExpansionBatch`] wrapper (strictly 0-bit non-interferent with public state).
    ///
    /// # Errors
    /// Returns [`KitError::Retained`] on broadcast lockout, tamper, downgrade, cycle, or cap
    /// error.
    pub fn expand_confined_retained_nodes(
        &self,
        target_digests: &[[u8; 32]],
        store: &dyn LocalBlobStore,
        keys: &dyn liminika_runtime::DekWrapPort,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
    ) -> Result<ConfinedExpansionBatch, KitError> {
        if self.is_broadcast_locked() {
            return Err(KitError::Retained(
                RetainedStoreError::BroadcastLockoutActive,
            ));
        }
        let zone = self.confined_zone.as_ref().ok_or(KitError::Retained(
            RetainedStoreError::BroadcastLockoutActive,
        ))?;
        Ok(zone
            .store
            .expand_nodes(target_digests, store, keys, aead, digest_port)?)
    }

    /// Executes 3-depth `Release` over [`ConfinedRetainedZone`] (`ScopeMask`, `RamScrub`, or
    /// `ColdBlobDeleteAndScrub`).
    ///
    /// For [`RetainedReleaseDepth::ColdBlobDeleteAndScrub`], cold `LMSN` blobs are deleted via
    /// `LocalBlobStore::delete_blob` **before** RAM buffers, [`ConfinedSectorTree`], and
    /// [`ConfinedFoldLog`] are scrubbed in place. Remains callable after broadcast lockout so
    /// cold `LMSN` blobs are never orphaned; on partial storage failure, remaining purge keys are
    /// retained for retry.
    ///
    /// # Errors
    /// Returns [`KitError::Retained`] on broadcast lockout, missing `store` for Depth 3, or
    /// storage deletion failure.
    pub fn release_confined_retained(
        &mut self,
        scope_key: u64,
        generation: u64,
        depth: RetainedReleaseDepth,
        store: Option<&dyn LocalBlobStore>,
    ) -> Result<usize, KitError> {
        if depth == RetainedReleaseDepth::ColdBlobDeleteAndScrub {
            let Some(blob_store) = store else {
                return Err(KitError::Retained(RetainedStoreError::MissingNode));
            };
            let was_locked = self.is_broadcast_locked();
            let Some(zone) = self.confined_zone.as_mut() else {
                return Err(KitError::Retained(
                    RetainedStoreError::BroadcastLockoutActive,
                ));
            };
            let purge_res = zone.store.release_depth3_purge_persistent(blob_store);
            zone.sectors.zero_scrub();
            zone.folds.zero_scrub();
            if was_locked {
                self.latch_broadcast_lockout();
            }
            return Ok(purge_res?);
        }
        let zone = self.enforce_confined_mutable()?;
        zone.store
            .release_depth1_mask_scope(scope_key, generation)?;
        if depth == RetainedReleaseDepth::RamScrub {
            zone.store.release_depth2_scrub_ram();
            zone.sectors.zero_scrub();
            zone.folds.zero_scrub();
        }
        Ok(0)
    }

    /// Executes an isolated confined shadow turn on the board while updating the session's
    /// [`ConfinedRetainedZone`] scratch sector/fold structures directly in one pass (fail-closed
    /// under broadcast lockout; 0-bit non-interferent with public state).
    ///
    /// # Errors
    /// Returns [`KitError::Retained`] (`BroadcastLockoutActive`), [`KitError::Shadow`], or
    /// [`KitError::ShadowBridge`].
    pub fn step_confined_isolated(
        &mut self,
        root_spec: &LocalFrameSpec,
        children: &[LocalFrameSpec],
        provider: &dyn ContextProvider,
        commit_target: Option<SpaceId>,
        now_unix_sec: u64,
    ) -> Result<ConfinedContinuationPlan, KitError> {
        if self.is_broadcast_locked() {
            self.latch_broadcast_lockout();
            return Err(KitError::Retained(
                RetainedStoreError::BroadcastLockoutActive,
            ));
        }
        let Some(zone) = self.confined_zone.as_mut() else {
            return Err(KitError::Retained(
                RetainedStoreError::BroadcastLockoutActive,
            ));
        };
        self.board.step_confined_isolated_with_scratch(
            root_spec,
            children,
            provider,
            commit_target,
            now_unix_sec,
            (&mut zone.sectors, &mut zone.folds),
        )
    }
}

fn record_rebuilt_constraint(
    map: &mut BTreeMap<u64, ActiveScopeConstraint>,
    scope_key: u64,
    generation: u64,
    epoch: u64,
    leaf_digest: Option<[u8; 32]>,
) {
    let replace = map.get(&scope_key).is_none_or(|cur| {
        generation > cur.generation || (generation == cur.generation && epoch >= cur.epoch)
    });
    if replace {
        map.insert(
            scope_key,
            ActiveScopeConstraint {
                generation,
                epoch,
                leaf_digest,
            },
        );
    }
}

/// Unified bounded IR slot selector fixing oldest-first truncation:
/// admits surviving `Constraint` entries (newest first) ahead of remaining `Fact` entries (newest
/// first) within `MAX_IR_RETAINED_SLOTS` (`16`) and `MAX_IR_RETAINED_BYTES` (`4 KiB`), then
/// returns the admitted slots sorted in chronological order.
fn select_bounded_ir_slots(records: &[OpaqueRetainedRecord]) -> (Vec<RetainedContextSlot>, usize) {
    struct CandidateSlot {
        orig_idx: usize,
        epoch: u64,
        span_id: u64,
        generation: u64,
        slot: RetainedContextSlot,
    }

    let mut constraints: Vec<CandidateSlot> = Vec::new();
    let mut facts: Vec<CandidateSlot> = Vec::new();
    let mut skipped_records = 0usize;

    for (orig_idx, rec) in records.iter().enumerate() {
        if rec.meta.kind == RetainedRecordKind::RevocationTombstone {
            skipped_records = skipped_records.saturating_add(1);
            continue;
        }
        let Ok(text) = core::str::from_utf8(&rec.payload) else {
            skipped_records = skipped_records.saturating_add(1);
            continue;
        };
        let Some(clean) = sanitize_retained_slot_text(text) else {
            skipped_records = skipped_records.saturating_add(1);
            continue;
        };
        let cand = CandidateSlot {
            orig_idx,
            epoch: rec.meta.epoch,
            span_id: rec.meta.span_id,
            generation: rec.meta.generation,
            slot: RetainedContextSlot {
                scope_key: rec.meta.scope_key,
                generation: rec.meta.generation,
                depth: 0,
                record_kind: rec.meta.kind,
                content: PublicIrText::new(clean),
            },
        };
        match rec.meta.kind {
            RetainedRecordKind::Constraint => constraints.push(cand),
            RetainedRecordKind::Fact => facts.push(cand),
            RetainedRecordKind::RevocationTombstone => {}
        }
    }

    constraints.sort_by(|a, b| {
        b.epoch
            .cmp(&a.epoch)
            .then_with(|| b.span_id.cmp(&a.span_id))
            .then_with(|| b.generation.cmp(&a.generation))
    });
    facts.sort_by(|a, b| {
        b.epoch
            .cmp(&a.epoch)
            .then_with(|| b.span_id.cmp(&a.span_id))
    });

    let mut admitted: Vec<(u64, u64, usize, RetainedContextSlot)> =
        Vec::with_capacity(MAX_IR_RETAINED_SLOTS);
    let mut used_bytes = 0usize;

    for cand in constraints.into_iter().chain(facts) {
        let len = cand.slot.content.as_str().len();
        let next_bytes = used_bytes.saturating_add(len);
        if admitted.len() >= MAX_IR_RETAINED_SLOTS || next_bytes > MAX_IR_RETAINED_BYTES {
            skipped_records = skipped_records.saturating_add(1);
            continue;
        }
        used_bytes = next_bytes;
        admitted.push((cand.epoch, cand.span_id, cand.orig_idx, cand.slot));
    }

    admitted.sort_by_key(|(epoch, span_id, orig_idx, _)| (*epoch, *span_id, *orig_idx));
    let slots = admitted.into_iter().map(|(_, _, _, s)| s).collect();
    (slots, skipped_records)
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<RetainedReleaseDepth>();
    assert_send_sync::<ConfinedRetainedZone>();
    assert_send_sync::<PublicRetainedIrExpansion>();
    assert_send_sync::<PublicRetainedStatsSnapshot>();
    assert_send_sync::<ShadowRetainedSession>();
};

#[cfg(test)]
mod tests {
    use liminika_runtime::{
        CounterNonceSource, DecayUnitSec, MemoryBlobStore, NoopStateStore, RetainedRecordKind,
        RetainedStoreConfig, Runtime, SlotKek, WallClockSec, compile_spec_to_blueprint,
        default_runtime_bounds, default_runtime_residual,
    };
    use liminika_shadow::{ExpansionPolicy, NullContextProvider, ObservationSignal};
    use liminika_spec::parse_and_validate_lmnk;

    use super::*;
    use crate::shadow::control::{CompositeTurnRequest, ShadowAblationStage};
    use crate::shadow::verify::WasmDeterministicCryptoBackend;

    #[test]
    fn wasm_dual_zone_retained_session_exercises_expansion_3_depth_release_and_board_lockout() {
        let backend = WasmDeterministicCryptoBackend;
        let store = MemoryBlobStore::new();
        let nonces = CounterNonceSource::new(0x1122_3344_5566_7788);
        let mut raw_kek = [0x5Au8; 32];
        let kek = SlotKek::from_bytes_zeroizing(&mut raw_kek).expect("kek");

        let cfg = RetainedStoreConfig {
            leaf_record_capacity: 4,
            max_expand_nodes_per_turn: 4,
            max_expand_bytes_per_turn: 64 * 1024,
            max_stored_nodes: 256,
        };
        let pub_ret = PublicRetainedStore::new(
            0x0101,
            0xAABB_CCDD,
            "MIT OR Apache-2.0",
            "kit-retained-session-test",
            cfg,
        )
        .expect("pub retained");
        let conf_ret = ConfinedRetainedStore::new(0x0202, [0x77u8; 32], cfg).expect("conf ret");
        let ast = parse_and_validate_lmnk("lmnk 1.0\nspace root {}\n").expect("ast");
        let bp = compile_spec_to_blueprint(
            &ast,
            "retained_session_test.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("bp");
        let rt = Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            8,
            DecayUnitSec::DISABLED,
            WallClockSec::new(1_000),
        )
        .expect("rt");
        let board = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FramePartition,
        )
        .expect("board")
        .with_runtime(rt, SpaceId(0));

        let mut session = ShadowRetainedSession::new(board, pub_ret, Some(conf_ret));
        assert!(session.has_confined_zone());
        assert!(!session.is_broadcast_locked());

        for i in 0..4u64 {
            let (kind, payload): (RetainedRecordKind, &[u8]) = match i {
                0 => (RetainedRecordKind::Constraint, b"old_rule_v1"),
                1 => (RetainedRecordKind::Fact, b"stable_fact\r\nalpha"),
                2 => (RetainedRecordKind::RevocationTombstone, b""),
                _ => (
                    RetainedRecordKind::Fact,
                    "bidi_\u{202E}_rejected".as_bytes(),
                ),
            };
            let _ = session
                .append_public_retained_record(
                    RetainedRecordInput {
                        span_id: i + 1,
                        epoch: i + 1,
                        scope_key: if i == 0 || i == 2 { 9 } else { 0 },
                        generation: i + 1,
                        kind,
                        payload,
                    },
                    &store,
                    &backend,
                    None,
                )
                .expect("append public");
        }
        let leaf_digest = session.public_retained().leaf_refs()[0].node_blake3;
        let expanded = session
            .expand_public_retained_for_ir(
                &[leaf_digest],
                false,
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &backend,
                &backend,
            )
            .expect("expand public for IR");
        // CRLF normalized to LF; BiDi override record skipped.
        assert_eq!(expanded.slots.len(), 1);
        assert_eq!(expanded.slots[0].content.as_str(), "stable_fact\nalpha");
        assert_eq!(expanded.skipped_records, 1);

        let outcome = session
            .step_public(&CompositeTurnRequest::default(), &NullContextProvider)
            .expect("step public");
        let ir_in = PublicMediationInput {
            retained_slots: &expanded.slots,
            ..PublicMediationInput::default()
        };
        let ir = session.build_public_mediation_ir(&ir_in, &outcome);
        assert_eq!(ir.retained_slots().len(), 1);

        // Trigger KitError::Retained explicitly (covers MONITORED_ERROR_ENUMS variant).
        let missing_err = session
            .expand_public_retained_for_ir(
                &[[0xEEu8; 32]],
                false,
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &backend,
                &backend,
            )
            .expect_err("missing node must fail closed");
        assert_eq!(
            missing_err,
            KitError::Retained(RetainedStoreError::MissingNode)
        );
        assert!(!format!("{missing_err}").is_empty());

        for i in 0..4u64 {
            let _ = session
                .append_confined_retained_record(
                    RetainedRecordInput {
                        span_id: 100 + i,
                        epoch: 100 + i,
                        scope_key: 44,
                        generation: i + 1,
                        kind: RetainedRecordKind::Constraint,
                        payload: b"confined_secret_constraint",
                    },
                    &store,
                    &kek,
                    &backend,
                    &backend,
                    &nonces,
                )
                .expect("append confined");
        }

        // Run > 8 confined steps to verify ConfinedSectorTree handles rebalance/evict cleanly.
        for s in 0..12u32 {
            let conf_spec = LocalFrameSpec {
                scope_masks: liminika_runtime::ScopeMasks {
                    focal: 1,
                    read: 1,
                    write: 0,
                },
                signal: ObservationSignal::unobserved(77 + s),
                base_cost: 10 + s,
                is_required_guard: false,
                is_vetoed: false,
                is_masked: false,
                weak_evidence: false,
            };
            let _ = session
                .step_confined_isolated(
                    &conf_spec,
                    &[],
                    &NullContextProvider,
                    None,
                    1_000 + u64::from(s),
                )
                .expect("confined step");
        }
        assert!(session.confined_zone().expect("zone").fold_log_len() >= 12);

        assert_eq!(
            session
                .release_confined_retained(44, 10, RetainedReleaseDepth::ScopeMask, None)
                .expect("depth 1"),
            0
        );
        assert_eq!(
            session
                .release_confined_retained(44, 10, RetainedReleaseDepth::RamScrub, None)
                .expect("depth 2"),
            0
        );
        assert_eq!(session.confined_zone().expect("zone").fold_log_len(), 0);
        let deleted = session
            .release_confined_retained(
                44,
                10,
                RetainedReleaseDepth::ColdBlobDeleteAndScrub,
                Some(&store),
            )
            .expect("depth 3");
        // 1 confined leaf + 1 persisted LMSN watermark checkpoint = 2 cold blobs purged.
        assert_eq!(deleted, 2);

        // Regression: locking BroadcastProfile on the board MUST remain irreversible even across
        // replace_runtime(None) / replace_runtime(Some(fresh_rt)), immediately lock out all
        // confined operations, and scrub/drop ConfinedRetainedZone (zero bypass).
        let _board_lock = session
            .board
            .lock_runtime_broadcast_profile()
            .expect("board lock");
        let _detached = session.board.replace_runtime(None);
        assert!(session.board.is_runtime_broadcast_locked());
        assert!(session.is_broadcast_locked());
        assert!(!session.has_confined_zone());
        assert!(session.confined_zone().is_none());

        let fresh_rt = Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            8,
            DecayUnitSec::DISABLED,
            WallClockSec::new(2_000),
        )
        .expect("fresh rt");
        assert!(!fresh_rt.is_public_only_locked());
        let _ = session.board.replace_runtime(Some((fresh_rt, SpaceId(0))));
        assert!(
            session
                .board
                .runtime()
                .expect("fresh rt attached")
                .is_public_only_locked()
        );
        assert!(session.is_broadcast_locked());
        assert_eq!(
            session
                .board
                .step_confined_isolated(
                    &LocalFrameSpec {
                        scope_masks: liminika_runtime::ScopeMasks {
                            focal: 1,
                            read: 1,
                            write: 0,
                        },
                        signal: ObservationSignal::unobserved(99),
                        base_cost: 5,
                        is_required_guard: false,
                        is_vetoed: false,
                        is_masked: false,
                        weak_evidence: false,
                    },
                    &[],
                    &NullContextProvider,
                    None,
                    2_000,
                )
                .unwrap_err(),
            KitError::Retained(RetainedStoreError::BroadcastLockoutActive)
        );
        assert_eq!(
            session.append_confined_retained_record(
                RetainedRecordInput {
                    span_id: 200,
                    epoch: 200,
                    scope_key: 0,
                    generation: 1,
                    kind: RetainedRecordKind::Fact,
                    payload: b"blocked",
                },
                &store,
                &kek,
                &backend,
                &backend,
                &nonces,
            ),
            Err(KitError::Retained(
                RetainedStoreError::BroadcastLockoutActive
            ))
        );
        assert!(session.confined_zone.is_none());

        // Regression: INV-11 error atomicity on step_confined_isolated_with_scratch — failed
        // commit_confined_frontier (unknown commit_target) must leave caller sectors & folds
        // completely unchanged.
        let rt_atomic = Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            8,
            DecayUnitSec::DISABLED,
            WallClockSec::new(3_000),
        )
        .expect("rt atomic");
        let mut atomic_board = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FramePartition,
        )
        .expect("atomic board")
        .with_runtime(rt_atomic, SpaceId(0));
        let mut scratch_sectors = ConfinedSectorTree::new();
        let mut scratch_folds = ConfinedFoldLog::new();
        let initial_leaves = scratch_sectors.in_execution_view().active_leaves();
        let initial_entries = scratch_sectors
            .in_execution_view()
            .lookup_leaf_coord_and_count(liminika_shadow::SectorCoord::ROOT)
            .1;
        let commit_err = atomic_board.step_confined_isolated_with_scratch(
            &LocalFrameSpec {
                scope_masks: liminika_runtime::ScopeMasks {
                    focal: 1,
                    read: 1,
                    write: 0,
                },
                signal: ObservationSignal::unobserved(123),
                base_cost: 4,
                is_required_guard: false,
                is_vetoed: false,
                is_masked: false,
                weak_evidence: false,
            },
            &[],
            &NullContextProvider,
            Some(SpaceId(999)),
            3_000,
            (&mut scratch_sectors, &mut scratch_folds),
        );
        assert!(
            matches!(commit_err, Err(KitError::ShadowBridge(_))),
            "unknown SpaceId(999) must fail closed with KitError::ShadowBridge"
        );
        assert_eq!(scratch_folds.len(), 0);
        assert_eq!(
            scratch_sectors.in_execution_view().active_leaves(),
            initial_leaves
        );
        assert_eq!(
            scratch_sectors
                .in_execution_view()
                .lookup_leaf_coord_and_count(liminika_shadow::SectorCoord::ROOT)
                .1,
            initial_entries
        );
    }

    #[test]
    fn autonomous_expansion_prioritizes_surviving_constraints_survives_reopen_and_matches_replay() {
        let backend = WasmDeterministicCryptoBackend;
        let store = MemoryBlobStore::new();
        let cfg = RetainedStoreConfig {
            leaf_record_capacity: 4,
            max_expand_nodes_per_turn: 4,
            max_expand_bytes_per_turn: 64 * 1024,
            max_stored_nodes: 256,
        };
        let ast = parse_and_validate_lmnk("lmnk 1.0\nspace root {}\n").expect("ast");
        let bp = compile_spec_to_blueprint(
            &ast,
            "autonomous_retained_test.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("bp");
        let rt = Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            8,
            DecayUnitSec::DISABLED,
            WallClockSec::new(1_000),
        )
        .expect("rt");
        let board = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FramePartition,
        )
        .expect("board")
        .with_runtime(rt, SpaceId(0));
        let pub_ret = PublicRetainedStore::new(
            0x0303,
            0x1234_5678,
            "MIT OR Apache-2.0",
            "kit-autonomous-test",
            cfg,
        )
        .expect("pub retained");
        let mut session = ShadowRetainedSession::new(board, pub_ret, None);

        // Append 24 records (6 cold leaves -> 1 depth-1 rollup + 2 depth-0 leaves):
        // - Leaf 0 holds surviving Constraint scope 10 gen 1 and superseded Constraint scope 20 gen 1.
        // - Leaves 1..=4 hold 16 old Fact records (exceeding MAX_IR_RETAINED_SLOTS = 16).
        // - Leaf 5 holds RevocationTombstone for scope 20 gen 2 + newest Constraint scope 30 gen 1.
        let mut seq = 0u64;
        for (scope_key, generation, kind, payload) in [
            (10, 1, RetainedRecordKind::Constraint, "constraint_s10_keep"),
            (20, 1, RetainedRecordKind::Constraint, "constraint_s20_old"),
            (0, 0, RetainedRecordKind::Fact, "fact_old_01"),
            (0, 0, RetainedRecordKind::Fact, "fact_old_02"),
        ] {
            seq += 1;
            let _ = session
                .append_public_retained_record(
                    RetainedRecordInput {
                        span_id: seq,
                        epoch: seq,
                        scope_key,
                        generation,
                        kind,
                        payload: payload.as_bytes(),
                    },
                    &store,
                    &backend,
                    None,
                )
                .expect("append leaf 0");
        }
        for i in 0..16u64 {
            seq += 1;
            let body = format!("filler_fact_{i:02}");
            let _ = session
                .append_public_retained_record(
                    RetainedRecordInput {
                        span_id: seq,
                        epoch: seq,
                        scope_key: 0,
                        generation: 0,
                        kind: RetainedRecordKind::Fact,
                        payload: body.as_bytes(),
                    },
                    &store,
                    &backend,
                    None,
                )
                .expect("append filler fact");
        }
        for (scope_key, generation, kind, payload) in [
            (20, 2, RetainedRecordKind::RevocationTombstone, ""),
            (30, 1, RetainedRecordKind::Constraint, "constraint_s30_new"),
            (0, 0, RetainedRecordKind::Fact, "fact_recent_23"),
            (0, 0, RetainedRecordKind::Fact, "fact_recent_24"),
        ] {
            seq += 1;
            let _ = session
                .append_public_retained_record(
                    RetainedRecordInput {
                        span_id: seq,
                        epoch: seq,
                        scope_key,
                        generation,
                        kind,
                        payload: payload.as_bytes(),
                    },
                    &store,
                    &backend,
                    None,
                )
                .expect("append leaf 5");
        }
        // Active-leaf newest constraint (17th+ record overall) must NEVER be truncated!
        seq += 1;
        let _ = session
            .append_public_retained_record(
                RetainedRecordInput {
                    span_id: seq,
                    epoch: seq,
                    scope_key: 40,
                    generation: 1,
                    kind: RetainedRecordKind::Constraint,
                    payload: b"constraint_s40_active_newest",
                },
                &store,
                &backend,
                None,
            )
            .expect("append active constraint");

        assert_eq!(session.active_constraint_scope_count(), 3);

        // Autonomous expansion picks Leaf 0 (scope 10) + Leaf 5 (scope 30) + 2 recent leaves
        // + active leaf (scope 40) without any answer-key digest input.
        let exp = session
            .expand_public_retained_autonomous(
                4,
                true,
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &backend,
                &backend,
            )
            .expect("autonomous expand");
        let texts: Vec<&str> = exp.slots.iter().map(|s| s.content.as_str()).collect();
        assert!(texts.contains(&"constraint_s10_keep"));
        assert!(texts.contains(&"constraint_s30_new"));
        assert!(texts.contains(&"constraint_s40_active_newest"));
        assert!(!texts.contains(&"constraint_s20_old"));
        assert!(exp.slots.len() <= MAX_IR_RETAINED_SLOTS);
        assert_eq!(exp.trace_refs_recorded, 4);

        // Step and verify Level-1 0x0405 deterministic replay match.
        let _ = session
            .step_public(
                &CompositeTurnRequest {
                    commit_runtime: true,
                    now_unix_sec: 1_500,
                    ..CompositeTurnRequest::default()
                },
                &NullContextProvider,
            )
            .expect("commit step");
        #[cfg(feature = "crypto")]
        {
            let rep = crate::verify_board_level1_replay(&bp, session.board()).expect("replay");
            assert!(rep.deterministic_match);
        }

        // Mask scope 10 via Depth-1 mask and verify autonomous index drops it immediately.
        session.mask_public_retained_scope(10, 2);
        assert_eq!(session.active_constraint_scope_count(), 2);

        // Capture live statistics BEFORE sync/reopen (active leaf has 1 buffered record).
        let live_stats_before_sync = session.public_retained_stats();
        assert!(live_stats_before_sync.folded_rollup_nodes >= 1);

        // Reopen from cold persisted rollup/leaf digests on a brand-new session & verify index.
        session
            .persist_public_retained_watermarks_checkpoint(&store, &backend, None)
            .expect("persist watermark");
        let persisted_roots: Vec<[u8; 32]> = session
            .public_retained()
            .frontier_at_depth(1)
            .iter()
            .chain(session.public_retained().frontier_at_depth(0).iter())
            .map(|r| r.node_blake3)
            .collect();
        // Also test duplicate + ancestor/descendant overlap (passing both rollup and child leaf).
        let mut overlapping_roots = persisted_roots.clone();
        overlapping_roots.extend_from_slice(&persisted_roots);
        if let Some(first_leaf) = session.public_retained().leaf_refs().first() {
            overlapping_roots.push(first_leaf.node_blake3);
        }

        let fresh_board = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FramePartition,
        )
        .expect("fresh board");
        let fresh_store = PublicRetainedStore::new(
            0x0303,
            0x1234_5678,
            "MIT OR Apache-2.0",
            "kit-autonomous-reopen",
            cfg,
        )
        .expect("fresh store");
        let mut reopened = ShadowRetainedSession::new(fresh_board, fresh_store, None);
        let indexed = reopened
            .reopen_public_retained_from_digests(
                &overlapping_roots,
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &backend,
                &backend,
            )
            .expect("reopen from persisted rollup + leaf digests");
        // Scope 10 & 20 were revoked; only cold scope 30 survives in cold storage.
        assert_eq!(indexed, 1);
        let reopened_stats = reopened.public_retained_stats();
        assert_eq!(
            reopened_stats.cold_leaf_count,
            live_stats_before_sync.cold_leaf_count
        );
        assert_eq!(
            reopened_stats.folded_rollup_nodes,
            live_stats_before_sync.folded_rollup_nodes
        );
        assert_eq!(
            reopened_stats.total_nodes_stored,
            live_stats_before_sync.total_nodes_stored
        );
        assert_eq!(
            reopened_stats.frontier_ref_count,
            live_stats_before_sync.frontier_ref_count
        );
        assert_eq!(
            reopened_stats.max_active_depth,
            live_stats_before_sync.max_active_depth
        );
        assert_eq!(
            reopened_stats.total_records_appended,
            live_stats_before_sync
                .total_records_appended
                .saturating_sub(u64::from(live_stats_before_sync.active_leaf_records))
        );
        // Subsequent sync_public_retained_index on the reopened session preserves cold roots & stats.
        let reopened_synced = reopened
            .sync_public_retained_index(
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &backend,
                &backend,
            )
            .expect("reopened sync index");
        assert_eq!(reopened_synced, 1);
        assert_eq!(reopened.public_retained_stats(), reopened_stats);

        let reopened_exp = reopened
            .expand_public_retained_autonomous(
                4,
                false,
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &backend,
                &backend,
            )
            .expect("reopened autonomous expand");
        let reopened_texts: Vec<&str> = reopened_exp
            .slots
            .iter()
            .map(|s| s.content.as_str())
            .collect();
        assert!(reopened_texts.contains(&"constraint_s30_new"));
        assert!(!reopened_texts.contains(&"constraint_s10_keep"));
        assert!(!reopened_texts.contains(&"constraint_s20_old"));

        // sync_public_retained_index on live rolled-up session must preserve exact 1:1 stats.
        let synced = session
            .sync_public_retained_index(
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &backend,
                &backend,
            )
            .expect("sync index");
        assert_eq!(synced, 2); // cold scope 30 + active scope 40
        assert_eq!(session.public_retained_stats(), live_stats_before_sync);
        let empty_store =
            PublicRetainedStore::new(0x0303, 0x1234_5678, "MIT OR Apache-2.0", "kit-reset", cfg)
                .expect("empty store");
        session.reset_public_retained(empty_store);
        assert_eq!(session.active_constraint_scope_count(), 0);
    }
}
