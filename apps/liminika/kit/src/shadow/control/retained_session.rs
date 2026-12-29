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

use std::fmt;

use liminika_runtime::{
    AeadCipherPort, BaseArtifactPolicy, BroadcastProfile, ConfinedExpansionBatch,
    ConfinedRetainedStore, DigestPort, LocalBlobStore, PublicRetainedExpansion,
    PublicRetainedStore, RetainedNodeDigest, RetainedNodeRef, RetainedRecordInput,
    RetainedRecordKind, RetainedStoreError, SignatureVerifierPort, SigningKeyPort, SlotKek,
    SpaceId, TempNonceSource,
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

/// WASM-compatible dual-zone session orchestrating [`ShadowCompositeBoard`],
/// [`PublicRetainedStore`], optional [`ConfinedRetainedZone`], Level-1 `0x0405` retained-reference
/// tracing, 3-depth `Release`, and irreversible [`BroadcastProfile`] lockout.
pub struct ShadowRetainedSession {
    board: ShadowCompositeBoard,
    public_retained: PublicRetainedStore,
    confined_zone: Option<ConfinedRetainedZone>,
    broadcast_locked: bool,
}

impl ShadowRetainedSession {
    /// Creates a new dual-zone session from an initialized [`ShadowCompositeBoard`],
    /// [`PublicRetainedStore`], and optional [`ConfinedRetainedStore`].
    ///
    /// If the attached `Runtime` is already broadcast-locked, any supplied confined store is
    /// immediately locked, scrubbed, and dropped.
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
    #[cfg(feature = "llama")]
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

    /// Mutably borrows the public `.lmnkb` `4^d` [`PublicRetainedStore`].
    #[inline]
    pub const fn public_retained_mut(&mut self) -> &mut PublicRetainedStore {
        &mut self.public_retained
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

    fn enforce_confined_mutable(&mut self) -> Result<&mut ConfinedRetainedZone, KitError> {
        if self.is_broadcast_locked() {
            if let Some(mut zone) = self.confined_zone.take() {
                zone.store.lock_broadcast_irreversible();
                zone.zero_scrub();
            }
            self.broadcast_locked = true;
            return Err(KitError::Retained(
                RetainedStoreError::BroadcastLockoutActive,
            ));
        }
        self.confined_zone.as_mut().ok_or(KitError::Retained(
            RetainedStoreError::BroadcastLockoutActive,
        ))
    }

    /// Irreversibly locks this session and any attached `Runtime` into `PublicOnly` broadcast
    /// lockout (`0` unlock path): scrubs and drops [`ConfinedRetainedZone`], latches
    /// `broadcast_locked = true`, and returns the affine [`BroadcastProfile`] witness when a
    /// `Runtime` is attached.
    #[must_use]
    pub fn lock_broadcast_irreversible(&mut self) -> Option<BroadcastProfile> {
        let profile = self.board.lock_runtime_broadcast_profile();
        if let Some(mut zone) = self.confined_zone.take() {
            zone.store.lock_broadcast_irreversible();
            zone.zero_scrub();
        }
        self.broadcast_locked = true;
        profile
    }

    /// Appends one strictly public opaque record into [`PublicRetainedStore`], recording any
    /// newly persisted cold `.lmnkb` node digests into the attached runtime's `0x0405`
    /// `PublicRetainedRefRing` (`INV-09`: zero access to confined state).
    ///
    /// # Errors
    /// Returns [`KitError::Retained`] on store cap, digest, encoding, or storage error.
    pub fn append_public_retained_record(
        &mut self,
        input: RetainedRecordInput<'_>,
        store: &dyn LocalBlobStore,
        digest_port: &dyn DigestPort,
        signing_key: Option<&dyn SigningKeyPort>,
    ) -> Result<Vec<RetainedNodeRef>, KitError> {
        let persisted =
            self.public_retained
                .append_record(input, store, digest_port, signing_key)?;
        for node_ref in &persisted {
            let _ = self
                .board
                .record_public_retained_ref(node_ref.domain_tag, node_ref.node_blake3);
        }
        Ok(persisted)
    }

    /// Explicitly flushes the active public retained leaf and records any persisted `.lmnkb` nodes
    /// into the attached runtime's `0x0405` `PublicRetainedRefRing`.
    ///
    /// # Errors
    /// Returns [`KitError::Retained`] on ceiling, encoding, or storage error.
    pub fn flush_public_retained_leaf(
        &mut self,
        store: &dyn LocalBlobStore,
        digest_port: &dyn DigestPort,
        signing_key: Option<&dyn SigningKeyPort>,
    ) -> Result<Vec<RetainedNodeRef>, KitError> {
        let persisted = self
            .public_retained
            .flush_active_leaf(store, digest_port, signing_key)?;
        for node_ref in &persisted {
            let _ = self
                .board
                .record_public_retained_ref(node_ref.domain_tag, node_ref.node_blake3);
        }
        Ok(persisted)
    }

    /// Atomically verifies and expands public `.lmnkb` retained nodes into bounded, sanitized
    /// UTF-8 [`RetainedContextSlot`] entries ready for [`PublicMediationIr`] while recording every
    /// expanded cold node digest into the attached runtime's `0x0405` `PublicRetainedRefRing`.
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

        let mut slots = Vec::new();
        let mut used_bytes = 0usize;
        let mut skipped_records = 0usize;
        for rec in &expansion.records {
            if rec.meta.kind == RetainedRecordKind::RevocationTombstone
                || slots.len() >= MAX_IR_RETAINED_SLOTS
            {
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
            let next_bytes = used_bytes.saturating_add(clean.len());
            if next_bytes > MAX_IR_RETAINED_BYTES {
                skipped_records = skipped_records.saturating_add(1);
                continue;
            }
            used_bytes = next_bytes;
            slots.push(RetainedContextSlot {
                scope_key: rec.meta.scope_key,
                generation: rec.meta.generation,
                depth: 0,
                record_kind: rec.meta.kind,
                content: PublicIrText::new(clean),
            });
        }

        Ok(PublicRetainedIrExpansion {
            slots,
            expansion,
            trace_refs_recorded,
            skipped_records,
        })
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
        kek: &SlotKek,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<usize, KitError> {
        let zone = self.enforce_confined_mutable()?;
        Ok(zone
            .store
            .append_record(input, store, kek, aead, digest_port, nonce_source)?)
    }

    /// Explicitly flushes buffered confined records into an orthogonal `LMSN` cold blob.
    ///
    /// # Errors
    /// Returns [`KitError::Retained`] on broadcast lockout, sealing, ceiling, or storage failure.
    pub fn flush_confined_retained_leaf(
        &mut self,
        store: &dyn LocalBlobStore,
        kek: &SlotKek,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<usize, KitError> {
        let zone = self.enforce_confined_mutable()?;
        Ok(zone
            .store
            .flush_active_leaf(store, kek, aead, digest_port, nonce_source)?)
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
        kek: &SlotKek,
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
            .expand_nodes(target_digests, store, kek, aead, digest_port)?)
    }

    /// Executes 3-depth `Release` over [`ConfinedRetainedZone`] (`ScopeMask`, `RamScrub`, or
    /// `ColdBlobDeleteAndScrub`).
    ///
    /// For [`RetainedReleaseDepth::ColdBlobDeleteAndScrub`], cold `LMSN` blobs are deleted via
    /// `LocalBlobStore::delete_blob` **before** RAM buffers, [`ConfinedSectorTree`], and
    /// [`ConfinedFoldLog`] are scrubbed in place.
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
                if let Some(mut dropped_zone) = self.confined_zone.take() {
                    dropped_zone.store.lock_broadcast_irreversible();
                    dropped_zone.zero_scrub();
                }
                self.broadcast_locked = true;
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
            if let Some(mut zone) = self.confined_zone.take() {
                zone.store.lock_broadcast_irreversible();
                zone.zero_scrub();
            }
            self.broadcast_locked = true;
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

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<RetainedReleaseDepth>();
    assert_send_sync::<ConfinedRetainedZone>();
    assert_send_sync::<PublicRetainedIrExpansion>();
    assert_send_sync::<ShadowRetainedSession>();
};

#[cfg(test)]
mod tests {
    use liminika_runtime::{
        CounterNonceSource, DecayUnitSec, MemoryBlobStore, NoopStateStore, RetainedRecordKind,
        RetainedStoreConfig, Runtime, WallClockSec, compile_spec_to_blueprint,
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
        assert!(commit_err.is_err(), "unknown SpaceId(999) must fail closed");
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
}
