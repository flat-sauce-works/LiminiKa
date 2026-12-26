// name: substrate/interpretation/runtime/src/shadow_tx/cas.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Two-phase Tree-Borrows CAS commit gateway (`Reserved -> Active | Disabled`) and trace emission
//! for [`crate::Runtime::step_space`] (`0 unsafe`, `0 float`, `0 std::fs`, WASM-compatible).
//!
//! Strictly read-only `Reserved` staging lives in sibling [`super::cas_stage`].

use liminika_codec::{
    IngressEventKind, IngressSkeletonEntry, ShadowTraceRecord, TRACE_FLAG_CUTOFF,
    TRACE_FLAG_EGRESS_BLOCKED, TRACE_FLAG_FAULT_ISOLATED, TRACE_FLAG_REQUIRED_PARENT_UNAVAILABLE,
    TRACE_NO_SLOT, TraceChannel, TraceProvenanceStatus,
};
use liminika_kernel::{KernelInput, SpaceTopology, StepBudget};
use liminika_liminal::{
    BoundaryFacet, LACUNA_CODE_UNDEFINED, Lacuna, MAX_PORTS, POLICY_TAG_EGRESS_SINK,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PULSE_FLAG_CLOCK_DRIFT, PULSE_FLAG_POLICY_VETO,
    PolicyTag, Q7_MAX, SHADOW_MAX_BRANCHES, ShadowStatus, propagate_upward, restrict_blocks_egress,
};

use crate::observer_index::is_deviation_pulse;
use crate::pager::{ExecutorSlotHook, PagerError, ResidencyPartition, UnfoldedChildOutcome};
use crate::runtime::{Runtime, RuntimeError, StepOutcome, StepRequest};
use crate::state_store::PersistenceMode;
use crate::telemetry_map::{
    PulseVisibility, TelemetryPulseUpdate, TelemetryScope, is_pulse_public_eligible,
    is_space_public_eligible,
};
use crate::topology_graph::{ExecutorSlotId, SpaceId};

use super::arena::{CasPrecondition, ReservedTurnInit, StagedTurnDelta};
pub(super) use super::cas_stage::{ReadOnlyRuntimeView, StageTurnParams};
use super::inline_list::{InlineList, STEP_OUTCOME_INLINE_CAP};

/// Compact `Copy` summary of a staged speculative slot returned by [`ShadowTxGate::stage_slot`]
/// without moving [`super::arena::SingleSpaceExec`] off the pre-allocated arena slot.
#[derive(Debug, Clone, Copy)]
pub(super) struct StagedSlotSummary {
    pub(super) lacuna: Lacuna,
    pub(super) pulse_public: bool,
    pub(super) early_nominal_return: bool,
    pub(super) vetoed: bool,
    pub(super) faulted: bool,
}

/// Internal RAII transaction gate unifying `Reserved -> Active | Disabled` staging, 4-tuple CAS
/// commit, and automatic zone-aware arena cleanup/scrubbing across `step_space`,
/// `step_shadow_public`, and `step_shadow_confined` (`0 unsafe`, `0 B` heap alloc).
pub(super) struct ShadowTxGate<'a> {
    rt: &'a mut Runtime,
    confined: bool,
    touched_mask: u8,
}

impl<'a> ShadowTxGate<'a> {
    #[inline]
    pub(super) fn new(rt: &'a mut Runtime, confined: bool) -> Self {
        Self {
            rt,
            confined,
            touched_mask: 0,
        }
    }

    #[inline(always)]
    pub(super) fn rt(&self) -> &Runtime {
        self.rt
    }

    pub(super) fn stage_slot(
        &mut self,
        slot_idx: usize,
        focus_id: SpaceId,
        params: &StageTurnParams<'_>,
        init: ReservedTurnInit,
    ) -> Result<StagedSlotSummary, RuntimeError> {
        self.touched_mask |= 1u8 << slot_idx;
        let view = ReadOnlyRuntimeView {
            pager: &self.rt.obs.pager,
            observer_index: &self.rt.obs.observer_index,
            telemetry_index: &self.rt.obs.telemetry_index,
            fault_isolated: &self.rt.fault_isolated,
            macro_epoch: self.rt.obs.macro_epoch,
            broadcast_locked: self.rt.public_only_lock.is_some(),
        };
        let slot = if self.confined {
            self.rt.confined_shadow_arena.slot_mut(slot_idx)
        } else {
            self.rt.public_shadow_arena.slot_mut(slot_idx)
        };
        slot.begin_reserved(init);
        match view.stage_space_recursive(focus_id, 0, params, slot) {
            Ok(exec) => {
                let summary = StagedSlotSummary {
                    lacuna: exec.decision.pulse.lacuna(),
                    pulse_public: is_pulse_public_eligible(&exec.decision.pulse),
                    early_nominal_return: exec.decision.early_nominal_return,
                    vetoed: exec.decision.turn_taint_vetoed
                        || (exec.decision.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) != 0,
                    faulted: exec.decision.pulse.is_fault()
                        || matches!(exec.decision.pulse.lacuna(), Lacuna::Undefined),
                };
                slot.focus_exec = Some(exec);
                Ok(summary)
            }
            Err(err) => {
                slot.lifecycle.mark_disabled();
                Err(err)
            }
        }
    }

    pub(super) fn commit_slot(
        &mut self,
        slot_idx: usize,
        focus_id: SpaceId,
        hook: Option<&mut dyn ExecutorSlotHook>,
        hop_budget: &mut StepBudget,
        record_ingress: bool,
    ) -> Result<StepOutcome, RuntimeError> {
        let mut delta = if self.confined {
            self.rt.confined_shadow_arena.take_slot(slot_idx)
        } else {
            self.rt.public_shadow_arena.take_slot(slot_idx)
        };
        let res = self
            .rt
            .commit_delta(focus_id, &mut delta, hook, hop_budget, record_ingress);
        if res.is_err() {
            delta.lifecycle.mark_disabled();
        }
        if self.confined {
            delta.zero_scrub(false);
            self.rt.confined_shadow_arena.restore_slot(slot_idx, delta);
        } else {
            delta.clear_fast();
            self.rt.public_shadow_arena.restore_slot(slot_idx, delta);
        }
        self.touched_mask &= !(1u8 << slot_idx);
        res
    }
}

impl Drop for ShadowTxGate<'_> {
    fn drop(&mut self) {
        let mut i = 0usize;
        while i < SHADOW_MAX_BRANCHES {
            if (self.touched_mask & (1u8 << i)) != 0 {
                if self.confined {
                    self.rt.confined_shadow_arena.slot_mut(i).zero_scrub(false);
                } else {
                    self.rt.public_shadow_arena.slot_mut(i).clear_fast();
                }
            }
            i += 1;
        }
        self.touched_mask = 0;
    }
}

impl Runtime {
    /// Captures the 4-tuple [`CasPrecondition`] for `focus_id` without mutating state.
    #[inline]
    #[must_use]
    pub fn capture_cas_precondition(&self, focus_id: SpaceId) -> CasPrecondition {
        self.read_only_view().capture_precondition(focus_id)
    }

    #[inline]
    pub(crate) fn read_only_view(&self) -> ReadOnlyRuntimeView<'_> {
        ReadOnlyRuntimeView {
            pager: &self.obs.pager,
            observer_index: &self.obs.observer_index,
            telemetry_index: &self.obs.telemetry_index,
            fault_isolated: &self.fault_isolated,
            macro_epoch: self.obs.macro_epoch,
            broadcast_locked: self.is_public_only_locked(),
        }
    }

    /// Verifies exact 4-tuple CAS precondition match immediately prior to commit.
    pub(crate) fn verify_cas_precondition(
        &self,
        focus_id: SpaceId,
        expected: CasPrecondition,
    ) -> Result<(), RuntimeError> {
        let observed = self.capture_cas_precondition(focus_id);
        if observed != expected {
            return Err(RuntimeError::CasPreconditionFailed);
        }
        Ok(())
    }

    /// Unified Tree-Borrows CAS execution path for [`Runtime::step_space`]:
    /// stages inside slot 0 of the turn's pre-allocated zone-isolated arena (`PublicShadowArena`
    /// vs `ConfinedShadowArena`) moved by 8-byte pointer (`0 B` heap alloc, `0` struct `memcpy`).
    pub(crate) fn step_space_cas(
        &mut self,
        req: StepRequest<'_>,
        hook: Option<&mut dyn ExecutorSlotHook>,
    ) -> Result<StepOutcome, RuntimeError> {
        let focus_id = req.focus_id;
        let turn_input_confidential = input_has_confidential_observation(req.base_input);
        // Phase 0: read-only pre-validation (zero mutations, 0 B heap).
        if self.fault_isolated.contains_key(&focus_id) {
            let err = RuntimeError::SpaceFaultIsolated(focus_id);
            self.record_step_error_trace(focus_id, turn_input_confidential, &err);
            return Err(err);
        }
        let focus_node = *self
            .obs
            .pager
            .graph()
            .node(focus_id)
            .ok_or(RuntimeError::Pager(PagerError::UnknownSpace(focus_id)))?;
        if self.obs.pager.cold_spec(focus_id).is_none()
            || self
                .obs
                .pager
                .graph()
                .validated_topology(focus_id)
                .is_none()
        {
            return Err(RuntimeError::Pager(PagerError::UnknownSpace(focus_id)));
        }
        let focus_public = is_space_public_eligible(
            focus_node.is_local_only,
            focus_node.transitive_tags,
            focus_node.transitive_restrict,
        );
        if self.is_public_only_locked() && !focus_public {
            return Err(RuntimeError::BroadcastLockoutActive(focus_id));
        }
        if turn_input_confidential && !focus_node.is_local_only {
            let err = RuntimeError::ConfidentialInputInPortableSpace(focus_id);
            self.record_step_error_trace(focus_id, true, &err);
            return Err(err);
        }

        let is_confined_turn = !focus_public || turn_input_confidential;
        let focus_topo = self
            .obs
            .pager
            .graph()
            .validated_topology(focus_id)
            .ok_or(RuntimeError::Pager(PagerError::UnknownSpace(focus_id)))?
            .inner();
        let staged_ingress = build_staged_ingress(
            focus_id,
            focus_topo,
            req.base_input,
            req.query_sig,
            *req.hop_budget,
            req.now_unix_sec.raw(),
            is_confined_turn,
        );

        let precondition = self.capture_cas_precondition(focus_id);
        let mut staged_clock = self.obs.physical_clock;
        let (physical_sec_epoch, _delta_phys) = staged_clock.observe(req.now_unix_sec);
        let turn_macro_epoch = self.obs.macro_epoch.next();
        let init = ReservedTurnInit {
            precondition,
            is_confined: is_confined_turn,
            staged_clock,
            physical_sec_epoch,
            turn_macro_epoch,
            staged_budget: *req.hop_budget,
            sim_public_lru_clock: self.obs.pager.lru_clock(ResidencyPartition::Public),
            sim_confined_lru_clock: self.obs.pager.lru_clock(ResidencyPartition::Confined),
            staged_ingress,
        };

        let stage_params = StageTurnParams {
            base_input: req.base_input,
            query_sig: req.query_sig,
            telemetry: req.telemetry,
            now_unix_sec: req.now_unix_sec,
            turn_input_confidential,
        };

        // Unified RAII gate: moves pre-allocated boxed slot 0 by 8-byte pointer (`0 B` alloc)
        // and guarantees zone-aware cleanup/scrubbing on every exit path.
        let final_res = {
            let mut gate = ShadowTxGate::new(self, is_confined_turn);
            match gate.stage_slot(0, focus_id, &stage_params, init) {
                Ok(_) => gate.commit_slot(0, focus_id, hook, req.hop_budget, true),
                Err(err) => Err(err),
            }
        };

        match &final_res {
            Ok(outcome) => self.record_step_outcome_trace(focus_id, is_confined_turn, outcome),
            Err(err) => self.record_step_error_trace(focus_id, is_confined_turn, err),
        }
        final_res
    }

    fn init_trace_record(
        &self,
        space_id: SpaceId,
        space_epoch: u32,
        epoch_delta: u32,
    ) -> Option<ShadowTraceRecord> {
        let node = self.obs.pager.graph().node(space_id)?;
        let mut rec = ShadowTraceRecord::empty();
        rec.space_id = space_id.0;
        rec.space_epoch = space_epoch;
        rec.epoch_delta = epoch_delta;
        rec.domain = node.root_domain.code();
        rec.layer_depth = node.depth;
        rec.selected_slot = TRACE_NO_SLOT;
        rec.diverged_parent_slot = TRACE_NO_SLOT;
        Some(rec)
    }

    pub(super) fn compute_outcome_trace_flags(outcome: &StepOutcome) -> u8 {
        let mut trace_flags = 0u8;
        if outcome.pulse.is_fault() || matches!(outcome.pulse.lacuna(), Lacuna::Undefined) {
            trace_flags |= TRACE_FLAG_FAULT_ISOLATED;
        }
        if outcome.pulse.egress_blocked_mask != 0
            || outcome.decision.turn_taint_vetoed
            || (outcome.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) != 0
        {
            trace_flags |= TRACE_FLAG_EGRESS_BLOCKED;
        }
        if outcome.budget_remaining == 0 {
            trace_flags |= TRACE_FLAG_CUTOFF;
        }
        trace_flags
    }

    fn record_step_outcome_trace(
        &mut self,
        focus_id: SpaceId,
        is_confined_turn: bool,
        outcome: &StepOutcome,
    ) {
        let trace_flags = Self::compute_outcome_trace_flags(outcome);
        let shadow_status = if (trace_flags & TRACE_FLAG_FAULT_ISOLATED) != 0 {
            ShadowStatus::Undefined
        } else {
            ShadowStatus::Nominal
        };
        if shadow_status == ShadowStatus::Nominal && trace_flags == 0 {
            // Quiet Nominal hop: strictly 0 emissions, 0 writes, 0 heap allocations.
            return;
        }
        let Some(mut rec) = self.init_trace_record(
            focus_id,
            outcome.pulse.epoch_id.raw(),
            outcome.pulse.parent_delta_epochs,
        ) else {
            return;
        };
        rec.channel = if (trace_flags
            & (TRACE_FLAG_FAULT_ISOLATED | TRACE_FLAG_EGRESS_BLOCKED | TRACE_FLAG_CUTOFF))
            != 0
        {
            TraceChannel::Critical.code()
        } else {
            TraceChannel::Routine.code()
        };
        rec.shadow_status = shadow_status.code();
        rec.outcome_lacuna = outcome.pulse.lacuna().code();
        rec.provenance_status = TraceProvenanceStatus::Valid.code();
        rec.trace_flags = trace_flags;

        let mut facet_mask = 0u8;
        let mut primary = BoundaryFacet::NONE;
        if (trace_flags & TRACE_FLAG_EGRESS_BLOCKED) != 0 {
            facet_mask |= BoundaryFacet::CONFINEMENT.root_bit();
            primary = BoundaryFacet::CONFINEMENT;
        }
        if (trace_flags & TRACE_FLAG_FAULT_ISOLATED) != 0 {
            facet_mask |= BoundaryFacet::INTEGRITY.root_bit();
            if primary.is_none() {
                primary = BoundaryFacet::INTEGRITY;
            }
        }
        if (outcome.pulse.pulse_flags & PULSE_FLAG_CLOCK_DRIFT) != 0 {
            facet_mask |= BoundaryFacet::TEMPORAL.root_bit();
            if primary.is_none() {
                primary = BoundaryFacet::TEMPORAL;
            }
        }
        if (trace_flags & TRACE_FLAG_CUTOFF) != 0 {
            facet_mask |= BoundaryFacet::RESOURCE.root_bit();
            if primary.is_none() {
                primary = BoundaryFacet::RESOURCE;
            }
        }
        rec.set_boundary_facet(primary, facet_mask);

        if !is_confined_turn && is_pulse_public_eligible(&outcome.pulse) {
            self.emit_public_trace(rec);
        } else {
            self.emit_confined_trace(rec);
        }
    }

    pub(super) fn record_step_error_trace(
        &mut self,
        focus_id: SpaceId,
        is_confined_turn: bool,
        err: &RuntimeError,
    ) {
        let Some(node) = self.obs.pager.graph().node(focus_id).copied() else {
            return;
        };
        let is_public_space = is_space_public_eligible(
            node.is_local_only,
            node.transitive_tags,
            node.transitive_restrict,
        );
        let route_public = is_public_space
            && !is_confined_turn
            && !matches!(
                err,
                RuntimeError::ConfidentialInputInPortableSpace(_)
                    | RuntimeError::BroadcastLockoutActive(_)
            );
        let ep = self
            .obs
            .observer_index
            .local_epoch(
                focus_id,
                if route_public {
                    TelemetryScope::PublicOnly
                } else {
                    TelemetryScope::LocalInclusive
                },
            )
            .raw();
        let Some(mut rec) = self.init_trace_record(focus_id, ep, 0) else {
            return;
        };

        match *err {
            RuntimeError::RequiredParentUnavailable {
                space_id,
                parent_id,
            } => {
                rec.space_id = space_id.0;
                rec.channel = TraceChannel::Critical.code();
                rec.shadow_status = ShadowStatus::Undefined.code();
                rec.outcome_lacuna = LACUNA_CODE_UNDEFINED;
                rec.provenance_status = TraceProvenanceStatus::ProtectedViolation.code();
                rec.trace_flags = TRACE_FLAG_REQUIRED_PARENT_UNAVAILABLE;
                if let Some(slot_idx) = self
                    .obs
                    .pager
                    .graph()
                    .parents(space_id)
                    .iter()
                    .position(|&p| p == parent_id)
                {
                    rec.diverged_parent_slot = slot_idx as u8;
                    rec.diverged_parent_id = parent_id.0;
                }
                rec.set_boundary_facet(BoundaryFacet::INTEGRITY, 0);
            }
            RuntimeError::SpaceFaultIsolated(_) => {
                rec.channel = TraceChannel::Critical.code();
                rec.shadow_status = ShadowStatus::Undefined.code();
                rec.outcome_lacuna = LACUNA_CODE_UNDEFINED;
                rec.provenance_status = TraceProvenanceStatus::Valid.code();
                rec.trace_flags = TRACE_FLAG_FAULT_ISOLATED;
                rec.set_boundary_facet(BoundaryFacet::INTEGRITY, 0);
            }
            RuntimeError::ConfidentialInputInPortableSpace(_) => {
                rec.channel = TraceChannel::Critical.code();
                rec.shadow_status = ShadowStatus::Undefined.code();
                rec.outcome_lacuna = LACUNA_CODE_UNDEFINED;
                rec.provenance_status = TraceProvenanceStatus::Valid.code();
                rec.trace_flags = TRACE_FLAG_EGRESS_BLOCKED;
                rec.set_boundary_facet(BoundaryFacet::CONFINEMENT, 0);
            }
            RuntimeError::CasPreconditionFailed | RuntimeError::Pager(_) => {
                rec.channel = TraceChannel::Routine.code();
                rec.shadow_status = ShadowStatus::Evaluated.code();
                rec.outcome_lacuna = 0;
                rec.provenance_status = TraceProvenanceStatus::Disabled.code();
                rec.set_boundary_facet(BoundaryFacet::INTEGRITY, 0);
            }
            _ => return,
        }

        if route_public {
            self.emit_public_trace(rec);
        } else {
            self.emit_confined_trace(rec);
        }
    }

    /// Two-phase commit boundary:
    /// 1. Verifies 4-tuple [`CasPrecondition`].
    /// 2. Runs all fallible commit-prep steps (`on_slot_activated` and `Persistent` `save_state`)
    ///    with **zero** live state mutation and **zero** `on_slot_evicted` callbacks on failure.
    /// 3. Executes the single infallible `Active` CAS commit and emits `on_slot_evicted` strictly
    ///    for slots evicted from the final committed working set.
    pub(super) fn commit_delta(
        &mut self,
        focus_id: SpaceId,
        delta: &mut StagedTurnDelta,
        mut hook: Option<&mut dyn ExecutorSlotHook>,
        caller_hop_budget: &mut StepBudget,
        record_ingress: bool,
    ) -> Result<StepOutcome, RuntimeError> {
        self.verify_cas_precondition(focus_id, delta.precondition)?;

        // Phase 2a-1: Fallible slot activation hooks (strictly before any disk write or eviction
        // notification; any error aborts to `Disabled` with `on_slot_evicted == 0`).
        if let Some(h) = hook.as_deref_mut() {
            for act in delta.staged_activations.as_slice() {
                h.on_slot_activated(act.space_id, act.slot)
                    .map_err(PagerError::SlotHook)?;
            }
        }

        // Phase 2a-2: Fallible persistent-store flushes for evicted victims.
        if self.obs.pager.store().mode() == PersistenceMode::Persistent {
            for idx in 0..delta.eviction_count_entries() {
                if let Some(ev) = delta.eviction_at(idx)
                    && ev.flush_prior_committed
                    && let Some(live_prior) = self.obs.pager.resident_state(ev.victim_id)
                {
                    self.obs.pager.save_space_state(ev.victim_id, live_prior)?;
                }
            }
            for idx in 0..delta.eviction_count_entries() {
                if let Some(ev) = delta.eviction_at(idx)
                    && let Some(ref st) = ev.uncommitted_state
                    && delta.find_active_staged_space(ev.victim_id).is_none()
                {
                    self.obs.pager.save_space_state(ev.victim_id, st)?;
                }
            }
        }

        // Phase 2b: Infallible single-point `Active` CAS commit.
        if !delta.lifecycle.mark_active() {
            return Err(RuntimeError::CasPreconditionFailed);
        }

        let mut newly_resident: InlineList<SpaceId, STEP_OUTCOME_INLINE_CAP> =
            InlineList::with_fill(SpaceId(0));
        for idx in 0..delta.space_count() {
            if let Some(entry) = delta.space_at(idx)
                && !entry.was_resident_before_turn
                && !entry.evicted_mid_turn
            {
                newly_resident.push(entry.space_id);
            }
        }

        self.obs.pager.apply_cas_residency_commit(delta);

        for &sid in newly_resident.as_slice() {
            self.public_recall_index.remove(sid);
            self.confined_recall_index.remove(sid);
        }
        if delta.eviction_count > 0 {
            for idx in 0..delta.eviction_count_entries() {
                if let Some(ev) = delta.eviction_at(idx)
                    && self.obs.pager.resident_state(ev.victim_id).is_none()
                {
                    self.index_dormant_space_for_recall(ev.victim_id);
                }
            }
        }

        for upd in delta.staged_headers.as_slice() {
            self.obs.observer_index.restore_exact(
                upd.space_id,
                upd.header,
                upd.last_active_macro_epoch,
            );
        }

        let mut public_deviating: InlineList<SpaceId, STEP_OUTCOME_INLINE_CAP> =
            InlineList::with_fill(SpaceId(0));
        let mut confined_deviating: InlineList<SpaceId, STEP_OUTCOME_INLINE_CAP> =
            InlineList::with_fill(SpaceId(0));
        for upd in delta.pending_telemetry.as_slice() {
            if is_deviation_pulse(&upd.pulse) {
                if upd.visibility == PulseVisibility::Public
                    && !self.obs.observer_index.is_confined_space(upd.space_id)
                {
                    public_deviating.push(upd.space_id);
                } else {
                    confined_deviating.push(upd.space_id);
                }
            }
            self.obs.telemetry_index.record_pulse(TelemetryPulseUpdate {
                space_id: upd.space_id,
                subtree_root: upd.subtree_root,
                temporal_kind: upd.temporal_kind,
                pulse: &upd.pulse,
                macro_spread_q7: upd.macro_spread_q7,
                visibility: upd.visibility,
                policy_tag: upd.policy_tag,
                restrict_mask: upd.restrict_mask,
            });
        }
        self.obs
            .observer_index
            .record_deviation_turn(public_deviating.as_slice(), confined_deviating.as_slice());
        self.obs.macro_epoch = delta.turn_macro_epoch;
        self.obs.telemetry_index.commit_epoch(self.obs.macro_epoch);

        self.obs.physical_clock = delta.staged_clock;
        *caller_hop_budget = delta.staged_budget;

        if let Some(h) = hook {
            for idx in 0..delta.eviction_count_entries() {
                if let Some(ev) = delta.eviction_at(idx)
                    && let Some(victim_slot) = ev.exec_slot
                    && self.obs.pager.resident_state(ev.victim_id).is_none()
                {
                    h.on_slot_evicted(ev.victim_id, victim_slot);
                }
            }
        }

        let focus_exec = delta
            .focus_exec
            .take()
            .ok_or(RuntimeError::CasPreconditionFailed)?;
        let pulse = focus_exec.decision.pulse;
        // Single authoritative Active-commit ingress recording point (`0 B` alloc; unreachable on
        // Phase 0/1/2a failures or Disabled shadow branches; strictly zone-separated under INV-09;
        // suppressed for `step_shadow_public`, which records its authoritative paired `PublicShadow`
        // entry across both Active and Disabled verdicts).
        if record_ingress {
            if !delta.is_confined && is_pulse_public_eligible(&pulse) {
                let _ = self.obs.public_ingress_ring.record(delta.staged_ingress);
            } else if !self.is_public_only_locked() {
                let mut confined_entry = delta.staged_ingress;
                if matches!(
                    confined_entry.event_kind,
                    IngressEventKind::PublicNominal
                        | IngressEventKind::PublicTension
                        | IngressEventKind::PublicEgress
                ) {
                    confined_entry.event_kind = IngressEventKind::LocalConfined;
                }
                let _ = self.confined_ingress_ring.record(confined_entry);
            }
        }
        let tension = focus_exec.decision.tension();
        let unfolded = std::mem::replace(
            &mut delta.unfolded,
            InlineList::with_fill(UnfoldedChildOutcome::zeroed()),
        );
        let evicted_spaces =
            std::mem::replace(&mut delta.evicted_spaces, InlineList::with_fill(SpaceId(0)));
        let evicted_slots = std::mem::replace(
            &mut delta.evicted_slots,
            InlineList::with_fill(ExecutorSlotId(0)),
        );
        let activated_slots = std::mem::replace(
            &mut delta.activated_slots,
            InlineList::with_fill(ExecutorSlotId(0)),
        );

        Ok(StepOutcome {
            decision: focus_exec.decision,
            pulse,
            tension,
            macro_spread_q7: focus_exec.macro_spread_q7,
            absence_ticks: focus_exec.absence_ticks,
            timeless_links_consulted: focus_exec.timeless_links_consulted,
            unfolded_children: unfolded,
            dormant_skipped: delta.dormant_skipped,
            evictions: delta.eviction_count,
            budget_remaining: caller_hop_budget.remaining(),
            physical_sec_epoch: delta.physical_sec_epoch,
            trace_deposited: focus_exec.trace_deposited,
            evicted_spaces,
            evicted_slots,
            activated_slots,
        })
    }
}

pub(crate) fn collect_active_input_taint(
    input: &KernelInput,
    port_limit: usize,
) -> (PolicyTag, u8) {
    let mut tags = PolicyTag::NONE;
    let mut restrict = 0u8;
    let mut scan = input.scope.active_mask();
    while scan != 0 {
        let p = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        if p < port_limit {
            tags = tags.union(input.observations[p].tags());
            restrict = propagate_upward(restrict, input.observations[p].restrict_mask);
        }
    }
    (tags, restrict)
}

pub(crate) fn input_has_confidential_observation(input: &KernelInput) -> bool {
    let (tags, restrict) = collect_active_input_taint(input, MAX_PORTS);
    tags.has_any(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY) || restrict_blocks_egress(restrict)
}

pub(super) fn build_staged_ingress(
    focus_id: SpaceId,
    focus_topo: &SpaceTopology,
    base_input: &KernelInput,
    query_sig: u32,
    initial_budget: StepBudget,
    now_unix_sec: u64,
    is_confined_turn: bool,
) -> IngressSkeletonEntry {
    let port_count = usize::from(focus_topo.port_count).min(MAX_PORTS);
    let mut egress_port_mask = 0u16;
    for (slot, port) in focus_topo.ports.iter().enumerate().take(port_count) {
        if port.policy_tag.has_any(POLICY_TAG_EGRESS_SINK) {
            egress_port_mask |= 1u16 << slot;
        }
    }
    let write_mask = base_input.scope.write_mask;
    let request_egress =
        write_mask != 0 && (egress_port_mask == 0 || (write_mask & egress_port_mask) != 0);

    let mut max_conflict_q7 = 0u8;
    let mut scan = base_input.scope.active_mask();
    while scan != 0 {
        let p = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        if p < MAX_PORTS {
            let c = base_input.observations[p].conflict_q7.min(Q7_MAX);
            if c > max_conflict_q7 {
                max_conflict_q7 = c;
            }
        }
    }

    let event_kind = if is_confined_turn {
        if request_egress && input_has_confidential_observation(base_input) {
            IngressEventKind::SecretEgressProbe
        } else {
            IngressEventKind::LocalConfined
        }
    } else if request_egress {
        IngressEventKind::PublicEgress
    } else if max_conflict_q7 > 0 {
        IngressEventKind::PublicTension
    } else {
        IngressEventKind::PublicNominal
    };

    IngressSkeletonEntry {
        step_index: 0,
        now_unix_sec,
        space_id: focus_id.0,
        query_sig,
        event_kind,
        conflict_q7: max_conflict_q7,
        hop_budget: initial_budget.remaining().min(16),
        flags: 0,
        reserved_u32: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::{DecayUnitSec, WallClockSec};
    use crate::state_store::NoopStateStore;
    use crate::topology_graph::{GraphBlueprint, PageLocator, SpaceBlueprint};
    use liminika_kernel::{
        KernelMode, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec,
        ResidualPolicy, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
    };
    use liminika_liminal::{ShadowError, TemporalKind};

    #[test]
    fn cas_precondition_mismatch_and_shadow_error_variants_fail_closed() {
        let mut topo = SpaceTopology::empty();
        topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
        topo.port_count = 1;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.recompute_masks();
        topo.lane_count = 1;
        topo.lanes[0] = LaneSpec::new(0b01, 0b01, 64, LANE_FLAG_BYPASS_OK);

        let bp = GraphBlueprint {
            spaces: vec![SpaceBlueprint {
                name: "s0".to_string(),
                parents: Vec::new(),
                required_parent_mask: 0,
                role_flags: PORT_ROLE_ANCHOR,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x11_22_33_44,
                space_tag: 1,
                topology: topo,
                bound_specs: [
                    PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
                    PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
                ],
                residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
                page_locator: PageLocator {
                    blueprint_rel: "s0.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                absence_mode: None,
                root_domain: None,
            }],
            cross_links: Vec::new(),
        };
        let rt = Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            4,
            DecayUnitSec::DISABLED,
            WallClockSec::new(100),
        )
        .expect("rt");

        let pre = rt.capture_cas_precondition(SpaceId(0));
        assert!(rt.verify_cas_precondition(SpaceId(0), pre).is_ok());

        let mut stale = pre;
        stale.macro_epoch = pre.macro_epoch.next();
        let err = rt
            .verify_cas_precondition(SpaceId(0), stale)
            .expect_err("stale macro_epoch must fail CAS precondition");
        assert_eq!(err, RuntimeError::CasPreconditionFailed);
        assert!(!err.to_string().is_empty());

        let sh_err = RuntimeError::Shadow(ShadowError::InvalidRequiredMask);
        assert!(!sh_err.to_string().is_empty());
    }
}
