// name: apps/liminika/kit/src/shadow/control/memory_session.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! WASM-compatible (`--no-default-features`) dual-zone `Shadow` long-term memory session
//! (`0 unsafe`, `0 float`, `0` direct OS I/O, `0` external deps, `0` LLM dependency, `0` new
//! `declassify`).
//!
//! Composes [`ShadowCompositeBoard`], [`PublicMemoryPyramid`] (`.lmnkb` `0x0500`/`0x0501`),
//! [`ConfinedMemoryZone`] (`LMM2` [`ConfinedMemoryPyramid`] + [`ConfinedSectorTree`] +
//! [`ConfinedFoldLog`]), Level-1 `0x0405` memory-reference tracing, bounded
//! [`PublicMediationIr`] memory slot expansion, 3-depth `Release`, and irreversible
//! [`BroadcastProfile`] lockout.
//!
//! # `INV-09` Compile-Time Confinement
//! [`ConfinedMemoryZone`] is strictly Move-only and cannot be cloned:
//!
//! ```compile_fail,E0599
//! use liminika_kit::ConfinedMemoryZone;
//!
//! fn reject_clone(z: ConfinedMemoryZone) {
//!     let _ = z.clone();
//! }
//! ```

use std::fmt;

use liminika_runtime::{
    AeadCipherPort, BaseArtifactPolicy, BroadcastProfile, ConfinedExpansionBatch,
    ConfinedMemoryPyramid, DigestPort, LocalBlobStore, MemoryNodeDigest, MemoryNodeRef,
    MemoryPyramidError, MemoryRecordInput, PublicMemoryExpansion, PublicMemoryPyramid,
    SignatureVerifierPort, SigningKeyPort, SlotKek, SpaceId, TempNonceSource,
};
use liminika_shadow::{
    ConfinedContinuationPlan, ConfinedFoldLog, ConfinedSectorTree, ContextProvider, FoldRecord,
    LocalFrameSpec, SectorCoord, SectorEntry,
};

use crate::error::KitError;
use crate::shadow::control::ablation::CompositeTurnOutcome;
use crate::shadow::control::board::ShadowCompositeBoard;
use crate::shadow::control::mediation_ir::{
    MAX_IR_MEMORY_BYTES, MAX_IR_MEMORY_SLOTS, MemoryContextSlot, PublicIrText,
    PublicMediationInput, PublicMediationIr,
};

/// Three-depth `Release` hierarchy governing confined long-term memory and scratch buffers.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryReleaseDepth {
    /// Depth 1 (Cognitive Mask): structurally revokes `scope_key` up to `generation` while
    /// keeping encrypted cold `LMM2` blobs untouched.
    ScopeMask = 1,
    /// Depth 2 (RAM Scrub): Depth 1 + deterministic in-place scrubbing of active confined RAM
    /// buffers, [`ConfinedSectorTree`], and [`ConfinedFoldLog`] (cold `LMM2` blobs retained).
    RamScrub = 2,
    /// Depth 3 (Persistent Purge): deletes every tracked cold `LMM2` blob from
    /// [`LocalBlobStore`] **before** irreversibly scrubbing all confined RAM state,
    /// [`ConfinedSectorTree`], and [`ConfinedFoldLog`].
    ColdBlobDeleteAndScrub = 3,
}

/// Move-only, redacted, `EA-04`-monitored confined memory and scratch bundle owning
/// [`ConfinedMemoryPyramid`], [`ConfinedSectorTree`], and [`ConfinedFoldLog`].
///
/// Deterministically scrubs all three owned confined structures in place on [`Self::zero_scrub`]
/// and `Drop`.
pub struct ConfinedMemoryZone {
    pyramid: ConfinedMemoryPyramid,
    sectors: ConfinedSectorTree,
    folds: ConfinedFoldLog,
}

impl ConfinedMemoryZone {
    /// Wraps a freshly initialized [`ConfinedMemoryPyramid`] alongside empty confined
    /// [`ConfinedSectorTree`] and [`ConfinedFoldLog`] scratch structures.
    #[must_use]
    pub fn new(pyramid: ConfinedMemoryPyramid) -> Self {
        Self {
            pyramid,
            sectors: ConfinedSectorTree::new(),
            folds: ConfinedFoldLog::new(),
        }
    }

    /// Returns `true` when the underlying confined pyramid has latched irreversible broadcast
    /// lockout.
    #[inline]
    #[must_use]
    pub const fn is_broadcast_locked(&self) -> bool {
        self.pyramid.is_broadcast_locked()
    }

    /// Returns the total count of persisted confined `LMM2` nodes tracked by this zone.
    #[inline]
    #[must_use]
    pub const fn total_nodes_stored(&self) -> usize {
        self.pyramid.total_nodes_stored()
    }

    /// Returns the active-leaf buffered confined record count.
    #[inline]
    #[must_use]
    pub fn active_leaf_len(&self) -> usize {
        self.pyramid.active_leaf_len()
    }

    /// Returns the count of tracked confined cold leaves (`0` once broadcast-locked).
    #[inline]
    #[must_use]
    pub fn leaf_count(&self) -> usize {
        self.pyramid.leaf_count()
    }

    /// Returns the `index`-th tracked confined cold leaf BLAKE3 digest (`None` once
    /// broadcast-locked or out of bounds).
    #[inline]
    #[must_use]
    pub fn leaf_digest_at(&self, index: usize) -> Option<MemoryNodeDigest> {
        self.pyramid.leaf_digest_at(index)
    }

    /// Returns the count of buffered confined `FoldRecord` entries in scratch RAM.
    #[inline]
    #[must_use]
    pub const fn fold_log_len(&self) -> u8 {
        self.folds.len()
    }

    /// Deterministically zeroes all confined memory RAM buffers, [`ConfinedSectorTree`], and
    /// [`ConfinedFoldLog`] in place (`EA-04` full-capacity `black_box` + `SeqCst` fence).
    pub fn zero_scrub(&mut self) {
        self.pyramid.zero_scrub();
        self.sectors.zero_scrub();
        self.folds.zero_scrub();
    }
}

impl fmt::Debug for ConfinedMemoryZone {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedMemoryZone([REDACTED])")
    }
}

impl Drop for ConfinedMemoryZone {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

/// Public-only expansion output carrying validated [`MemoryContextSlot`] entries ready for
/// [`PublicMediationIr`] alongside the underlying [`PublicMemoryExpansion`] metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicMemoryIrExpansion {
    /// Bounded UTF-8 public memory slots admitted for `DynamicTail` lowering.
    pub slots: Vec<MemoryContextSlot>,
    /// Underlying verified `.lmnkb` expansion summary and node references.
    pub expansion: PublicMemoryExpansion,
    /// Number of verified cold node references recorded into the attached runtime's `0x0405`
    /// `PublicMemoryRefRing`.
    pub trace_refs_recorded: usize,
    /// Number of non-UTF-8 or over-budget opaque records skipped during text slot projection.
    pub skipped_records: usize,
}

/// WASM-compatible dual-zone session orchestrating [`ShadowCompositeBoard`],
/// [`PublicMemoryPyramid`], optional [`ConfinedMemoryZone`], Level-1 `0x0405` memory reference
/// tracing, 3-depth `Release`, and irreversible [`BroadcastProfile`] lockout.
pub struct ShadowMemorySession {
    board: ShadowCompositeBoard,
    public_memory: PublicMemoryPyramid,
    confined_zone: Option<ConfinedMemoryZone>,
    broadcast_locked: bool,
}

impl ShadowMemorySession {
    /// Creates a new dual-zone session from an initialized [`ShadowCompositeBoard`],
    /// [`PublicMemoryPyramid`], and optional [`ConfinedMemoryPyramid`].
    ///
    /// If the attached `Runtime` is already broadcast-locked, any supplied confined pyramid is
    /// immediately locked, scrubbed, and dropped.
    #[must_use]
    pub fn new(
        board: ShadowCompositeBoard,
        public_memory: PublicMemoryPyramid,
        confined_memory: Option<ConfinedMemoryPyramid>,
    ) -> Self {
        let already_locked = board.is_runtime_broadcast_locked();
        let confined_zone = if already_locked {
            if let Some(mut p) = confined_memory {
                p.lock_broadcast_irreversible();
            }
            None
        } else {
            confined_memory.map(ConfinedMemoryZone::new)
        };
        Self {
            board,
            public_memory,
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

    /// Mutably borrows the underlying [`ShadowCompositeBoard`].
    #[inline]
    pub const fn board_mut(&mut self) -> &mut ShadowCompositeBoard {
        &mut self.board
    }

    /// Borrows the public `.lmnkb` `4^d` [`PublicMemoryPyramid`].
    #[inline]
    #[must_use]
    pub const fn public_memory(&self) -> &PublicMemoryPyramid {
        &self.public_memory
    }

    /// Mutably borrows the public `.lmnkb` `4^d` [`PublicMemoryPyramid`].
    #[inline]
    pub const fn public_memory_mut(&mut self) -> &mut PublicMemoryPyramid {
        &mut self.public_memory
    }

    /// Returns `true` when irreversible `PublicOnly` broadcast lockout is active.
    #[inline]
    #[must_use]
    pub const fn is_broadcast_locked(&self) -> bool {
        self.broadcast_locked
    }

    /// Returns `true` iff a live [`ConfinedMemoryZone`] is currently attached (always `false`
    /// after irreversible broadcast lockout).
    #[inline]
    #[must_use]
    pub const fn has_confined_zone(&self) -> bool {
        self.confined_zone.is_some()
    }

    /// Borrows the live [`ConfinedMemoryZone`], if attached and not broadcast-locked.
    #[inline]
    #[must_use]
    pub const fn confined_zone(&self) -> Option<&ConfinedMemoryZone> {
        self.confined_zone.as_ref()
    }

    /// Irreversibly locks this session and any attached `Runtime` into `PublicOnly` broadcast
    /// lockout (`0` unlock path): scrubs and drops [`ConfinedMemoryZone`], latches
    /// `broadcast_locked = true`, and returns the affine [`BroadcastProfile`] witness when a
    /// `Runtime` is attached.
    #[must_use]
    pub fn lock_broadcast_irreversible(&mut self) -> Option<BroadcastProfile> {
        let profile = self.board.lock_runtime_broadcast_profile();
        if let Some(mut zone) = self.confined_zone.take() {
            zone.pyramid.lock_broadcast_irreversible();
            zone.zero_scrub();
        }
        self.broadcast_locked = true;
        profile
    }

    /// Appends one strictly public opaque record into [`PublicMemoryPyramid`], recording any
    /// newly persisted cold `.lmnkb` node digests into the attached runtime's `0x0405`
    /// `PublicMemoryRefRing` (`INV-09`: zero access to confined state).
    ///
    /// # Errors
    /// Returns [`KitError::Memory`] on pyramid cap, digest, encoding, or storage error.
    pub fn append_public_memory_record(
        &mut self,
        input: MemoryRecordInput<'_>,
        store: &dyn LocalBlobStore,
        digest_port: &dyn DigestPort,
        signing_key: Option<&dyn SigningKeyPort>,
    ) -> Result<Vec<MemoryNodeRef>, KitError> {
        let persisted = self
            .public_memory
            .append_record(input, store, digest_port, signing_key)?;
        for node_ref in &persisted {
            let _ = self
                .board
                .record_public_memory_ref(node_ref.domain_tag, node_ref.node_blake3);
        }
        Ok(persisted)
    }

    /// Explicitly flushes the active public memory leaf and records any persisted `.lmnkb` nodes
    /// into the attached runtime's `0x0405` `PublicMemoryRefRing`.
    ///
    /// # Errors
    /// Returns [`KitError::Memory`] on ceiling, encoding, or storage error.
    pub fn flush_public_memory_leaf(
        &mut self,
        store: &dyn LocalBlobStore,
        digest_port: &dyn DigestPort,
        signing_key: Option<&dyn SigningKeyPort>,
    ) -> Result<Vec<MemoryNodeRef>, KitError> {
        let persisted = self
            .public_memory
            .flush_active_leaf(store, digest_port, signing_key)?;
        for node_ref in &persisted {
            let _ = self
                .board
                .record_public_memory_ref(node_ref.domain_tag, node_ref.node_blake3);
        }
        Ok(persisted)
    }

    /// Atomically verifies and expands public `.lmnkb` memory nodes into bounded UTF-8
    /// [`MemoryContextSlot`] entries ready for [`PublicMediationIr`] while recording every
    /// expanded cold node digest into the attached runtime's `0x0405` `PublicMemoryRefRing`.
    ///
    /// # Errors
    /// Returns [`KitError::Memory`] fail-closed on tamper, cycle, `domain_tag` mismatch, missing
    /// node, or per-turn cap overflow (zero `0x0405` writes on error, preserving `INV-11`).
    pub fn expand_public_memory_for_ir(
        &mut self,
        target_digests: &[[u8; 32]],
        include_active_leaf: bool,
        store: &dyn LocalBlobStore,
        policy: &BaseArtifactPolicy,
        digest_port: &dyn DigestPort,
        sig_port: &dyn SignatureVerifierPort,
    ) -> Result<PublicMemoryIrExpansion, KitError> {
        let expansion = self.public_memory.expand_nodes(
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
                .record_public_memory_ref(node_ref.domain_tag, node_ref.node_blake3)
            {
                trace_refs_recorded = trace_refs_recorded.saturating_add(1);
            }
        }

        let mut slots = Vec::new();
        let mut used_bytes = 0usize;
        let mut skipped_records = 0usize;
        for rec in &expansion.records {
            if slots.len() >= MAX_IR_MEMORY_SLOTS {
                skipped_records = skipped_records.saturating_add(1);
                continue;
            }
            let Ok(text) = core::str::from_utf8(&rec.payload) else {
                skipped_records = skipped_records.saturating_add(1);
                continue;
            };
            let trimmed = text.trim();
            if trimmed.is_empty() || trimmed.as_bytes().contains(&0) {
                skipped_records = skipped_records.saturating_add(1);
                continue;
            }
            let next_bytes = used_bytes.saturating_add(trimmed.len());
            if next_bytes > MAX_IR_MEMORY_BYTES {
                skipped_records = skipped_records.saturating_add(1);
                continue;
            }
            used_bytes = next_bytes;
            slots.push(MemoryContextSlot {
                scope_key: rec.meta.scope_key,
                generation: rec.meta.generation,
                depth: 0,
                record_kind: rec.meta.kind,
                content: PublicIrText::new(trimmed.to_string()),
            });
        }

        Ok(PublicMemoryIrExpansion {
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

    /// Appends one confined opaque record into [`ConfinedMemoryZone`] (`LMM2` AEAD in `store`),
    /// strictly isolated from public memory, public telemetry, and `0x0405` (`INV-09`).
    ///
    /// # Errors
    /// Returns [`KitError::Memory`] (`BroadcastLockoutActive`) when locked or detached, or any
    /// seal/limit/storage failure.
    pub fn append_confined_memory_record(
        &mut self,
        input: MemoryRecordInput<'_>,
        store: &dyn LocalBlobStore,
        kek: &SlotKek,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<usize, KitError> {
        if self.broadcast_locked {
            return Err(KitError::Memory(MemoryPyramidError::BroadcastLockoutActive));
        }
        let zone = self
            .confined_zone
            .as_mut()
            .ok_or(KitError::Memory(MemoryPyramidError::BroadcastLockoutActive))?;
        Ok(zone
            .pyramid
            .append_record(input, store, kek, aead, digest_port, nonce_source)?)
    }

    /// Explicitly flushes buffered confined records into an orthogonal `LMM2` cold blob.
    ///
    /// # Errors
    /// Returns [`KitError::Memory`] on broadcast lockout, sealing, ceiling, or storage failure.
    pub fn flush_confined_memory_leaf(
        &mut self,
        store: &dyn LocalBlobStore,
        kek: &SlotKek,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
        nonce_source: &dyn TempNonceSource,
    ) -> Result<usize, KitError> {
        if self.broadcast_locked {
            return Err(KitError::Memory(MemoryPyramidError::BroadcastLockoutActive));
        }
        let zone = self
            .confined_zone
            .as_mut()
            .ok_or(KitError::Memory(MemoryPyramidError::BroadcastLockoutActive))?;
        Ok(zone
            .pyramid
            .flush_active_leaf(store, kek, aead, digest_port, nonce_source)?)
    }

    /// Atomically verifies and decrypts confined `LMM2` memory nodes inside a move-only
    /// [`ConfinedExpansionBatch`] wrapper (strictly 0-bit non-interferent with public state).
    ///
    /// # Errors
    /// Returns [`KitError::Memory`] on broadcast lockout, tamper, downgrade, cycle, or cap error.
    pub fn expand_confined_memory_nodes(
        &self,
        target_digests: &[[u8; 32]],
        store: &dyn LocalBlobStore,
        kek: &SlotKek,
        aead: &dyn AeadCipherPort,
        digest_port: &dyn DigestPort,
    ) -> Result<ConfinedExpansionBatch, KitError> {
        if self.broadcast_locked {
            return Err(KitError::Memory(MemoryPyramidError::BroadcastLockoutActive));
        }
        let zone = self
            .confined_zone
            .as_ref()
            .ok_or(KitError::Memory(MemoryPyramidError::BroadcastLockoutActive))?;
        Ok(zone
            .pyramid
            .expand_nodes(target_digests, store, kek, aead, digest_port)?)
    }

    /// Executes 3-depth `Release` over [`ConfinedMemoryZone`] (`ScopeMask`, `RamScrub`, or
    /// `ColdBlobDeleteAndScrub`).
    ///
    /// For [`MemoryReleaseDepth::ColdBlobDeleteAndScrub`], cold `LMM2` blobs are deleted via
    /// `LocalBlobStore::delete_blob` **before** RAM buffers, [`ConfinedSectorTree`], and
    /// [`ConfinedFoldLog`] are scrubbed in place.
    ///
    /// # Errors
    /// Returns [`KitError::Memory`] on broadcast lockout, missing `store` for Depth 3, or storage
    /// deletion failure.
    pub fn release_confined_memory(
        &mut self,
        scope_key: u64,
        generation: u64,
        depth: MemoryReleaseDepth,
        store: Option<&dyn LocalBlobStore>,
    ) -> Result<usize, KitError> {
        if self.broadcast_locked {
            return Err(KitError::Memory(MemoryPyramidError::BroadcastLockoutActive));
        }
        let zone = self
            .confined_zone
            .as_mut()
            .ok_or(KitError::Memory(MemoryPyramidError::BroadcastLockoutActive))?;
        match depth {
            MemoryReleaseDepth::ScopeMask => {
                zone.pyramid
                    .release_depth1_mask_scope(scope_key, generation)?;
                Ok(0)
            }
            MemoryReleaseDepth::RamScrub => {
                zone.pyramid
                    .release_depth1_mask_scope(scope_key, generation)?;
                zone.pyramid.release_depth2_scrub_ram();
                zone.sectors.zero_scrub();
                zone.folds.zero_scrub();
                Ok(0)
            }
            MemoryReleaseDepth::ColdBlobDeleteAndScrub => {
                let Some(blob_store) = store else {
                    return Err(KitError::Memory(MemoryPyramidError::MissingNode));
                };
                let purge_res = zone.pyramid.release_depth3_purge_persistent(blob_store);
                zone.sectors.zero_scrub();
                zone.folds.zero_scrub();
                Ok(purge_res?)
            }
        }
    }

    /// Executes an isolated confined shadow turn on the board while updating the session's
    /// [`ConfinedMemoryZone`] scratch sector/fold structures (fail-closed under broadcast lockout;
    /// 0-bit non-interferent with public state).
    ///
    /// # Errors
    /// Returns [`KitError::Memory`] (`BroadcastLockoutActive`), [`KitError::Shadow`], or
    /// [`KitError::ShadowBridge`].
    pub fn step_confined_isolated(
        &mut self,
        root_spec: &LocalFrameSpec,
        children: &[LocalFrameSpec],
        provider: &dyn ContextProvider,
        commit_target: Option<SpaceId>,
        now_unix_sec: u64,
    ) -> Result<ConfinedContinuationPlan, KitError> {
        if self.broadcast_locked {
            return Err(KitError::Memory(MemoryPyramidError::BroadcastLockoutActive));
        }
        let zone = self
            .confined_zone
            .as_mut()
            .ok_or(KitError::Memory(MemoryPyramidError::BroadcastLockoutActive))?;
        let plan = self.board.step_confined_isolated(
            root_spec,
            children,
            provider,
            commit_target,
            now_unix_sec,
        )?;
        let coord =
            SectorCoord::from_digest(root_spec.signal.locality_sig, 2).unwrap_or(SectorCoord::ROOT);
        let entry = SectorEntry::new(
            root_spec.signal.locality_sig,
            coord.routing_bits(),
            root_spec.base_cost,
            plan.verdict().outcome_lacuna(),
            0,
        );
        let _ = zone.sectors.insert_entry(&entry);
        let fold = FoldRecord::new(
            0,
            coord,
            root_spec.signal.locality_sig,
            plan.verdict().outcome_lacuna(),
            root_spec.base_cost,
            [
                root_spec.signal.conflict_q7,
                root_spec.signal.confidence_q7,
                0,
            ],
        );
        zone.folds.push(&fold);
        Ok(plan)
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MemoryReleaseDepth>();
    assert_send_sync::<ConfinedMemoryZone>();
    assert_send_sync::<PublicMemoryIrExpansion>();
    assert_send_sync::<ShadowMemorySession>();
};

#[cfg(test)]
mod tests {
    use liminika_runtime::{
        CounterNonceSource, MemoryBlobStore, MemoryPyramidConfig, MemoryRecordKind,
    };
    use liminika_shadow::{ExpansionPolicy, NullContextProvider, ObservationSignal};

    use super::*;
    use crate::shadow::control::{CompositeTurnRequest, ShadowAblationStage};
    use crate::shadow::verify::WasmDeterministicCryptoBackend;

    #[test]
    fn wasm_dual_zone_memory_session_exercises_expansion_3_depth_release_broadcast_and_kit_error() {
        let backend = WasmDeterministicCryptoBackend;
        let store = MemoryBlobStore::new();
        let nonces = CounterNonceSource::new(0x1122_3344_5566_7788);
        let mut raw_kek = [0x5Au8; 32];
        let kek = SlotKek::from_bytes_zeroizing(&mut raw_kek).expect("kek");

        let cfg = MemoryPyramidConfig {
            leaf_record_capacity: 4,
            max_expand_nodes_per_turn: 4,
            max_expand_bytes_per_turn: 64 * 1024,
            max_stored_nodes: 256,
        };
        let pub_mem = PublicMemoryPyramid::new(
            0x0101,
            0xAABB_CCDD,
            "MIT OR Apache-2.0",
            "kit-memory-session-test",
            cfg,
        )
        .expect("pub mem");
        let conf_mem = ConfinedMemoryPyramid::new(0x0202, [0x77u8; 32], cfg).expect("conf mem");
        let board = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FramePartition,
        )
        .expect("board");

        let mut session = ShadowMemorySession::new(board, pub_mem, Some(conf_mem));
        assert!(session.has_confined_zone());
        assert!(!session.is_broadcast_locked());

        for i in 0..4u64 {
            let (kind, payload): (MemoryRecordKind, &[u8]) = match i {
                0 => (MemoryRecordKind::Constraint, b"old_rule_v1"),
                1 => (MemoryRecordKind::Fact, b"stable_fact_alpha"),
                2 => (MemoryRecordKind::RevocationTombstone, b""),
                _ => (MemoryRecordKind::Fact, b"stable_fact_beta"),
            };
            let _ = session
                .append_public_memory_record(
                    MemoryRecordInput {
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
        let leaf_digest = session.public_memory().leaf_refs()[0].node_blake3;
        let expanded = session
            .expand_public_memory_for_ir(
                &[leaf_digest],
                false,
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &backend,
                &backend,
            )
            .expect("expand public for IR");
        assert_eq!(expanded.slots.len(), 2);
        assert!(
            expanded
                .slots
                .iter()
                .all(|s| s.content.as_str() != "old_rule_v1")
        );

        let outcome = session
            .board_mut()
            .step_public(&CompositeTurnRequest::default(), &NullContextProvider)
            .expect("step public");
        let ir_in = PublicMediationInput {
            memory_slots: &expanded.slots,
            ..PublicMediationInput::default()
        };
        let ir = session.build_public_mediation_ir(&ir_in, &outcome);
        assert_eq!(ir.memory_slots().len(), 2);

        // Trigger KitError::Memory explicitly (covers MONITORED_ERROR_ENUMS variant).
        let missing_err = session
            .expand_public_memory_for_ir(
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
            KitError::Memory(MemoryPyramidError::MissingNode)
        );
        assert!(!format!("{missing_err}").is_empty());

        for i in 0..4u64 {
            let _ = session
                .append_confined_memory_record(
                    MemoryRecordInput {
                        span_id: 100 + i,
                        epoch: 100 + i,
                        scope_key: 44,
                        generation: i + 1,
                        kind: MemoryRecordKind::Constraint,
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
        let conf_spec = LocalFrameSpec {
            scope_masks: liminika_runtime::ScopeMasks {
                focal: 1,
                read: 1,
                write: 0,
            },
            signal: ObservationSignal::unobserved(77),
            base_cost: 10,
            is_required_guard: false,
            is_vetoed: false,
            is_masked: false,
            weak_evidence: false,
        };
        let _ = session
            .step_confined_isolated(&conf_spec, &[], &NullContextProvider, None, 1_000)
            .expect("confined step");
        assert!(session.confined_zone().expect("zone").fold_log_len() >= 1);

        assert_eq!(
            session
                .release_confined_memory(44, 10, MemoryReleaseDepth::ScopeMask, None)
                .expect("depth 1"),
            0
        );
        assert_eq!(
            session
                .release_confined_memory(44, 10, MemoryReleaseDepth::RamScrub, None)
                .expect("depth 2"),
            0
        );
        assert_eq!(session.confined_zone().expect("zone").fold_log_len(), 0);
        let deleted = session
            .release_confined_memory(
                44,
                10,
                MemoryReleaseDepth::ColdBlobDeleteAndScrub,
                Some(&store),
            )
            .expect("depth 3");
        assert_eq!(deleted, 1);

        assert!(session.lock_broadcast_irreversible().is_none());
        assert!(session.is_broadcast_locked());
        assert!(!session.has_confined_zone());
        assert_eq!(
            session.append_confined_memory_record(
                MemoryRecordInput {
                    span_id: 200,
                    epoch: 200,
                    scope_key: 0,
                    generation: 1,
                    kind: MemoryRecordKind::Fact,
                    payload: b"blocked",
                },
                &store,
                &kek,
                &backend,
                &backend,
                &nonces,
            ),
            Err(KitError::Memory(MemoryPyramidError::BroadcastLockoutActive))
        );
    }
}
