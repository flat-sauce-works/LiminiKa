// name: substrate/interpretation/runtime/src/shadow_tx/shadow_turn.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strict width-4 zone-typed `Shadow` speculative convergence turns
//! ([`crate::Runtime::step_shadow_public`], [`crate::Runtime::step_shadow_confined`]) and
//! non-mutating runtime preview/probe helpers (`0 unsafe`, `0 float`, `0 std::fs`, WASM).

use std::sync::Arc;

use liminika_codec::{ShadowTraceRecord, TRACE_NO_SLOT, TraceChannel, TraceProvenanceStatus};
use liminika_core::TraceBank;
use liminika_kernel::{KernelInput, LANE_FLAG_EGRESS_PATH, SpaceTopology, StepBudget};
use liminika_liminal::{
    AgeEpochs, BoundaryPulse, CLEARANCE_CODE_OBSERVED, ConfinedShadowFrame, LACUNA_CODE_EXTERIOR,
    LACUNA_CODE_INTERIOR, Lacuna, LogicalEpoch, MAX_PORTS, POLICY_TAG_EGRESS_SINK,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PULSE_FLAG_FAULT,
    PULSE_FLAG_OBSERVED, PULSE_FLAG_POLICY_VETO, PULSE_FLAG_TIMELESS, PortObservation,
    PublicShadowFrame, Q7_MAX, Q7_UNIT, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
    RESTRICT_UPWARD_TAINT_MASK, SHADOW_BRANCH_FLAG_BYPASS_OK, SHADOW_BRANCH_FLAG_CONFINED,
    SHADOW_BRANCH_FLAG_MASKED, SHADOW_BRANCH_FLAG_VETOED, SHADOW_MAX_BRANCHES, ScopeFrame,
    ShadowBranch, ShadowError, ShadowStatus, TemporalKind, pack_pulse_state,
};

use crate::clock::{AbsenceClockMode, WallClockSec};
use crate::overlay::{OverlayError, OverlaySpawnRequest};
use crate::pager::{ExecutorSlotHook, PageManager, PagerError, ResidencyPartition};
use crate::runtime::{
    ProbeStepReport, Runtime, RuntimeError, SimulationProbe, StepOutcome, StepRequest,
};
use crate::state_store::{MAX_ABSENCE_TICKS, RUNTIME_TRACE_CAP};
use crate::telemetry::AxisTelemetrySource;
use crate::telemetry_map::{TelemetryScope, is_pulse_public_eligible, is_space_public_eligible};
use crate::topology_graph::{SpaceId, SpaceNode};

use super::arena::{ReservedTurnInit, TxLifecycleState};
use super::cas::{
    ReadOnlyRuntimeView, StageTurnParams, build_staged_ingress, input_has_confidential_observation,
};
use super::{ConfinedShadowTurnOutcome, PublicShadowTurnOutcome, ShadowStepRequest};

struct ShadowVerdictTrace {
    space_id: SpaceId,
    status: ShadowStatus,
    outcome_lacuna: Lacuna,
    selected_slot: Option<u8>,
    why_rejected_mask: u8,
    selected_cost: u32,
    selected_branch_tag: u32,
    confined_zone: bool,
}

impl Runtime {
    /// Evaluates up to `4` independent public-zone candidate branches against the current live
    /// snapshot, converges deterministically via `Lv.0` [`PublicShadowFrame`], and commits at most
    /// one winning branch via 4-tuple CAS (`PublicShadowArena` only; never touches
    /// `ConfinedShadowArena`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] fail-closed if `required_mask` is invalid, any active branch
    /// targets a non-public space or carries confidential input/pulse, a space is unknown or
    /// fault-isolated, or the winning branch's I/O/hook commit fails.
    pub fn step_shadow_public(
        &mut self,
        req: ShadowStepRequest<'_>,
        hook: Option<&mut dyn ExecutorSlotHook>,
    ) -> Result<PublicShadowTurnOutcome, RuntimeError> {
        let mut active_mask = 0u8;
        for (i, b) in req.branches.iter().enumerate() {
            if b.is_some() {
                active_mask |= 1u8 << i;
            }
        }
        if (req.required_mask & !active_mask) != 0 {
            return Err(RuntimeError::Shadow(ShadowError::InvalidRequiredMask));
        }

        // Pre-validate every active branch strictly fail-closed before touching any arena.
        for branch in req.branches.iter().flatten() {
            if self.fault_isolated.contains_key(&branch.focus_id) {
                return Err(RuntimeError::SpaceFaultIsolated(branch.focus_id));
            }
            let node = *self
                .obs
                .pager
                .graph()
                .node(branch.focus_id)
                .ok_or(RuntimeError::Pager(PagerError::UnknownSpace(
                    branch.focus_id,
                )))?;
            if self.obs.pager.cold_spec(branch.focus_id).is_none()
                || self
                    .obs
                    .pager
                    .graph()
                    .validated_topology(branch.focus_id)
                    .is_none()
            {
                return Err(RuntimeError::Pager(PagerError::UnknownSpace(
                    branch.focus_id,
                )));
            }
            let is_pub = is_space_public_eligible(
                node.is_local_only,
                node.transitive_tags,
                node.transitive_restrict,
            );
            if !is_pub || input_has_confidential_observation(branch.base_input) {
                return Err(RuntimeError::ConfidentialInputInPortableSpace(
                    branch.focus_id,
                ));
            }
        }

        if active_mask == 0 {
            let frame =
                PublicShadowFrame::try_new([ShadowBranch::inactive(); SHADOW_MAX_BRANCHES], 0, 0)
                    .map_err(RuntimeError::Shadow)?;
            return Ok(PublicShadowTurnOutcome {
                verdict: frame.select_best(),
                committed_outcome: None,
                lifecycle: TxLifecycleState::Disabled,
            });
        }

        let mut shadow_branches = [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES];
        let mut branch_focus_ids = [SpaceId(0); SHADOW_MAX_BRANCHES];
        let mut staged_clock = self.obs.physical_clock;
        let (physical_sec_epoch, _) = staged_clock.observe(req.now_unix_sec);
        let turn_macro_epoch = self.obs.macro_epoch.next();
        let sim_pub_clk = self.obs.pager.lru_clock(ResidencyPartition::Public);
        let sim_conf_clk = self.obs.pager.lru_clock(ResidencyPartition::Confined);

        let stage_all: Result<(), RuntimeError> = (|| {
            for i in 0..SHADOW_MAX_BRANCHES {
                let Some(branch) = req.branches[i].as_ref() else {
                    continue;
                };
                branch_focus_ids[i] = branch.focus_id;
                if branch.masked {
                    shadow_branches[i] = ShadowBranch {
                        lacuna: Lacuna::Unobserved,
                        flags: SHADOW_BRANCH_FLAG_MASKED,
                        cost: branch.cost,
                        branch_tag: branch.branch_tag,
                    };
                    continue;
                }
                let precondition = self.capture_cas_precondition(branch.focus_id);
                let branch_topo = self
                    .obs
                    .pager
                    .graph()
                    .validated_topology(branch.focus_id)
                    .ok_or(RuntimeError::Pager(PagerError::UnknownSpace(
                        branch.focus_id,
                    )))?
                    .inner();
                let staged_ingress = build_staged_ingress(
                    branch.focus_id,
                    branch_topo,
                    branch.base_input,
                    branch.query_sig,
                    *req.hop_budget,
                    req.now_unix_sec.raw(),
                    false,
                );
                let init = ReservedTurnInit {
                    precondition,
                    is_confined: false,
                    staged_clock,
                    physical_sec_epoch,
                    turn_macro_epoch,
                    staged_budget: *req.hop_budget,
                    sim_public_lru_clock: sim_pub_clk,
                    sim_confined_lru_clock: sim_conf_clk,
                    staged_ingress,
                };
                let exec = {
                    let view = ReadOnlyRuntimeView {
                        pager: &self.obs.pager,
                        observer_index: &self.obs.observer_index,
                        telemetry_index: &self.obs.telemetry_index,
                        fault_isolated: &self.fault_isolated,
                        macro_epoch: self.obs.macro_epoch,
                        broadcast_locked: self.public_only_lock.is_some(),
                    };
                    let slot = self.public_shadow_arena.slot_mut(i);
                    slot.begin_reserved(init);
                    let branch_params = StageTurnParams {
                        base_input: branch.base_input,
                        query_sig: branch.query_sig,
                        telemetry: req.telemetry,
                        now_unix_sec: req.now_unix_sec,
                        turn_input_confidential: false,
                    };
                    view.stage_space_recursive(branch.focus_id, 0, &branch_params, slot)?
                };
                if !is_pulse_public_eligible(&exec.decision.pulse) {
                    return Err(RuntimeError::ConfidentialInputInPortableSpace(
                        branch.focus_id,
                    ));
                }
                let mut flags = 0u8;
                if exec.decision.early_nominal_return {
                    flags |= SHADOW_BRANCH_FLAG_BYPASS_OK;
                }
                if exec.decision.turn_taint_vetoed
                    || (exec.decision.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) != 0
                {
                    flags |= SHADOW_BRANCH_FLAG_VETOED;
                }
                shadow_branches[i] = ShadowBranch {
                    lacuna: exec.decision.pulse.lacuna(),
                    flags,
                    cost: branch.cost,
                    branch_tag: branch.branch_tag,
                };
                self.public_shadow_arena.slot_mut(i).focus_exec = Some(exec);
            }
            Ok(())
        })();

        if let Err(err) = stage_all {
            self.public_shadow_arena.clear_all();
            return Err(err);
        }

        let frame = PublicShadowFrame::try_new(shadow_branches, active_mask, req.required_mask)
            .map_err(|e| {
                self.public_shadow_arena.clear_all();
                RuntimeError::Shadow(e)
            })?;
        let verdict = frame.select_best();

        let Some(winner_slot) = verdict.selected_slot() else {
            self.public_shadow_arena.clear_all();
            self.record_shadow_verdict_trace(ShadowVerdictTrace {
                space_id: branch_focus_ids[0],
                status: verdict.status(),
                outcome_lacuna: verdict.outcome_lacuna(),
                selected_slot: None,
                why_rejected_mask: verdict.why_rejected_mask(),
                selected_cost: 0,
                selected_branch_tag: 0,
                confined_zone: false,
            });
            return Ok(PublicShadowTurnOutcome {
                verdict,
                committed_outcome: None,
                lifecycle: TxLifecycleState::Disabled,
            });
        };

        let w = winner_slot as usize;
        for i in 0..SHADOW_MAX_BRANCHES {
            if i != w {
                self.public_shadow_arena.slot_mut(i).clear_fast();
            }
        }
        let mut winning_delta = self.public_shadow_arena.take_slot(w);
        let commit_res = self.commit_delta(
            branch_focus_ids[w],
            &mut winning_delta,
            hook,
            req.hop_budget,
        );
        winning_delta.clear_fast();
        self.public_shadow_arena.restore_slot(w, winning_delta);
        self.public_shadow_arena.clear_all();

        let outcome = commit_res?;
        self.record_shadow_verdict_trace(ShadowVerdictTrace {
            space_id: branch_focus_ids[w],
            status: verdict.status(),
            outcome_lacuna: verdict.outcome_lacuna(),
            selected_slot: Some(winner_slot),
            why_rejected_mask: verdict.why_rejected_mask(),
            selected_cost: verdict.selected_cost(),
            selected_branch_tag: verdict.selected_branch_tag(),
            confined_zone: false,
        });
        Ok(PublicShadowTurnOutcome {
            verdict,
            committed_outcome: Some(outcome),
            lifecycle: TxLifecycleState::Active,
        })
    }

    /// Evaluates up to `4` independent confined/local-inclusive candidate branches against the
    /// current live snapshot, converges deterministically via `Lv.0` [`ConfinedShadowFrame`], and
    /// commits at most one winning branch via 4-tuple CAS (`ConfinedShadowArena` only; zero-scrubs
    /// all 4 slots before returning on both `Active` and `Disabled`).
    ///
    /// # Errors
    /// Returns [`RuntimeError::BroadcastLockoutActive`] immediately when irreversible `PublicOnly`
    /// broadcast lockout is active, or [`RuntimeError`] on invalid masks, unknown/fault-isolated
    /// spaces, confidential input in a portable space, or winning-branch I/O/hook failure.
    pub fn step_shadow_confined(
        &mut self,
        req: ShadowStepRequest<'_>,
        hook: Option<&mut dyn ExecutorSlotHook>,
    ) -> Result<ConfinedShadowTurnOutcome, RuntimeError> {
        let first_focus = req
            .branches
            .iter()
            .flatten()
            .next()
            .map_or(SpaceId(0), |b| b.focus_id);
        if self.is_public_only_locked() {
            return Err(RuntimeError::BroadcastLockoutActive(first_focus));
        }

        let mut active_mask = 0u8;
        for (i, b) in req.branches.iter().enumerate() {
            if b.is_some() {
                active_mask |= 1u8 << i;
            }
        }
        if (req.required_mask & !active_mask) != 0 {
            return Err(RuntimeError::Shadow(ShadowError::InvalidRequiredMask));
        }

        for branch in req.branches.iter().flatten() {
            if self.fault_isolated.contains_key(&branch.focus_id) {
                return Err(RuntimeError::SpaceFaultIsolated(branch.focus_id));
            }
            let node = *self
                .obs
                .pager
                .graph()
                .node(branch.focus_id)
                .ok_or(RuntimeError::Pager(PagerError::UnknownSpace(
                    branch.focus_id,
                )))?;
            if self.obs.pager.cold_spec(branch.focus_id).is_none()
                || self
                    .obs
                    .pager
                    .graph()
                    .validated_topology(branch.focus_id)
                    .is_none()
            {
                return Err(RuntimeError::Pager(PagerError::UnknownSpace(
                    branch.focus_id,
                )));
            }
            if input_has_confidential_observation(branch.base_input) && !node.is_local_only {
                return Err(RuntimeError::ConfidentialInputInPortableSpace(
                    branch.focus_id,
                ));
            }
        }

        if active_mask == 0 {
            let frame =
                ConfinedShadowFrame::try_new([ShadowBranch::inactive(); SHADOW_MAX_BRANCHES], 0, 0)
                    .map_err(RuntimeError::Shadow)?;
            return Ok(ConfinedShadowTurnOutcome::new(
                frame.select_best(),
                None,
                TxLifecycleState::Disabled,
            ));
        }

        let mut shadow_branches = [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES];
        let mut branch_focus_ids = [SpaceId(0); SHADOW_MAX_BRANCHES];
        let mut staged_clock = self.obs.physical_clock;
        let (physical_sec_epoch, _) = staged_clock.observe(req.now_unix_sec);
        let turn_macro_epoch = self.obs.macro_epoch.next();
        let sim_pub_clk = self.obs.pager.lru_clock(ResidencyPartition::Public);
        let sim_conf_clk = self.obs.pager.lru_clock(ResidencyPartition::Confined);

        let stage_all: Result<(), RuntimeError> =
            (|| {
                for i in 0..SHADOW_MAX_BRANCHES {
                    let Some(branch) = req.branches[i].as_ref() else {
                        continue;
                    };
                    branch_focus_ids[i] = branch.focus_id;
                    let node = *self.obs.pager.graph().node(branch.focus_id).ok_or(
                        RuntimeError::Pager(PagerError::UnknownSpace(branch.focus_id)),
                    )?;
                    let turn_conf_in = input_has_confidential_observation(branch.base_input);
                    let space_pub = is_space_public_eligible(
                        node.is_local_only,
                        node.transitive_tags,
                        node.transitive_restrict,
                    );
                    let base_conf_flag = if !space_pub || turn_conf_in {
                        SHADOW_BRANCH_FLAG_CONFINED
                    } else {
                        0
                    };
                    if branch.masked {
                        shadow_branches[i] = ShadowBranch {
                            lacuna: Lacuna::Unobserved,
                            flags: SHADOW_BRANCH_FLAG_MASKED | base_conf_flag,
                            cost: branch.cost,
                            branch_tag: branch.branch_tag,
                        };
                        continue;
                    }
                    let precondition = self.capture_cas_precondition(branch.focus_id);
                    let branch_topo = self
                        .obs
                        .pager
                        .graph()
                        .validated_topology(branch.focus_id)
                        .ok_or(RuntimeError::Pager(PagerError::UnknownSpace(
                            branch.focus_id,
                        )))?
                        .inner();
                    let staged_ingress = build_staged_ingress(
                        branch.focus_id,
                        branch_topo,
                        branch.base_input,
                        branch.query_sig,
                        *req.hop_budget,
                        req.now_unix_sec.raw(),
                        true,
                    );
                    let init = ReservedTurnInit {
                        precondition,
                        is_confined: true,
                        staged_clock,
                        physical_sec_epoch,
                        turn_macro_epoch,
                        staged_budget: *req.hop_budget,
                        sim_public_lru_clock: sim_pub_clk,
                        sim_confined_lru_clock: sim_conf_clk,
                        staged_ingress,
                    };
                    let exec = {
                        let view = ReadOnlyRuntimeView {
                            pager: &self.obs.pager,
                            observer_index: &self.obs.observer_index,
                            telemetry_index: &self.obs.telemetry_index,
                            fault_isolated: &self.fault_isolated,
                            macro_epoch: self.obs.macro_epoch,
                            broadcast_locked: self.public_only_lock.is_some(),
                        };
                        let slot = self.confined_shadow_arena.slot_mut(i);
                        slot.begin_reserved(init);
                        let branch_params = StageTurnParams {
                            base_input: branch.base_input,
                            query_sig: branch.query_sig,
                            telemetry: req.telemetry,
                            now_unix_sec: req.now_unix_sec,
                            turn_input_confidential: turn_conf_in,
                        };
                        view.stage_space_recursive(branch.focus_id, 0, &branch_params, slot)?
                    };
                    let mut flags = base_conf_flag;
                    if !is_pulse_public_eligible(&exec.decision.pulse) {
                        flags |= SHADOW_BRANCH_FLAG_CONFINED;
                    }
                    if exec.decision.early_nominal_return {
                        flags |= SHADOW_BRANCH_FLAG_BYPASS_OK;
                    }
                    if exec.decision.turn_taint_vetoed
                        || (exec.decision.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) != 0
                    {
                        flags |= SHADOW_BRANCH_FLAG_VETOED;
                    }
                    shadow_branches[i] = ShadowBranch {
                        lacuna: exec.decision.pulse.lacuna(),
                        flags,
                        cost: branch.cost,
                        branch_tag: branch.branch_tag,
                    };
                    self.confined_shadow_arena.slot_mut(i).focus_exec = Some(exec);
                }
                Ok(())
            })();

        if let Err(err) = stage_all {
            self.confined_shadow_arena.scrub_turn();
            return Err(err);
        }

        let frame = ConfinedShadowFrame::try_new(shadow_branches, active_mask, req.required_mask)
            .map_err(|e| {
            self.confined_shadow_arena.scrub_turn();
            RuntimeError::Shadow(e)
        })?;
        let verdict = frame.select_best();

        let Some(winner_slot) = verdict.selected_slot() else {
            self.confined_shadow_arena.scrub_turn();
            self.record_shadow_verdict_trace(ShadowVerdictTrace {
                space_id: branch_focus_ids[0],
                status: verdict.status(),
                outcome_lacuna: verdict.outcome_lacuna(),
                selected_slot: None,
                why_rejected_mask: verdict.why_rejected_mask(),
                selected_cost: 0,
                selected_branch_tag: 0,
                confined_zone: true,
            });
            return Ok(ConfinedShadowTurnOutcome::new(
                verdict,
                None,
                TxLifecycleState::Disabled,
            ));
        };

        let w = winner_slot as usize;
        for i in 0..SHADOW_MAX_BRANCHES {
            if i != w {
                self.confined_shadow_arena.slot_mut(i).zero_scrub(false);
            }
        }
        let mut winning_delta = self.confined_shadow_arena.take_slot(w);
        let commit_res = self.commit_delta(
            branch_focus_ids[w],
            &mut winning_delta,
            hook,
            req.hop_budget,
        );
        winning_delta.zero_scrub(false);
        self.confined_shadow_arena.restore_slot(w, winning_delta);
        self.confined_shadow_arena.scrub_turn();

        let outcome = commit_res?;
        self.record_shadow_verdict_trace(ShadowVerdictTrace {
            space_id: branch_focus_ids[w],
            status: verdict.status(),
            outcome_lacuna: verdict.outcome_lacuna(),
            selected_slot: Some(winner_slot),
            why_rejected_mask: verdict.why_rejected_mask(),
            selected_cost: verdict.selected_cost(),
            selected_branch_tag: verdict.selected_branch_tag(),
            confined_zone: true,
        });
        Ok(ConfinedShadowTurnOutcome::new(
            verdict,
            Some(outcome),
            TxLifecycleState::Active,
        ))
    }

    fn record_shadow_verdict_trace(&mut self, trace: ShadowVerdictTrace) {
        if matches!(trace.status, ShadowStatus::Skip | ShadowStatus::Nominal) {
            return;
        }
        let Some(node) = self.obs.pager.graph().node(trace.space_id).copied() else {
            return;
        };
        let ep = self
            .obs
            .observer_index
            .local_epoch(
                trace.space_id,
                if trace.confined_zone {
                    TelemetryScope::LocalInclusive
                } else {
                    TelemetryScope::PublicOnly
                },
            )
            .raw();
        let mut rec = ShadowTraceRecord::empty();
        rec.space_id = trace.space_id.0;
        rec.space_epoch = ep;
        rec.selected_cost = trace.selected_cost;
        rec.selected_branch_tag = trace.selected_branch_tag;
        rec.domain = node.root_domain.code();
        rec.layer_depth = node.depth;
        rec.channel = if trace.status == ShadowStatus::Undefined {
            TraceChannel::Critical.code()
        } else {
            TraceChannel::Routine.code()
        };
        rec.shadow_status = trace.status.code();
        rec.outcome_lacuna = trace.outcome_lacuna.code();
        rec.selected_slot = trace.selected_slot.unwrap_or(TRACE_NO_SLOT);
        rec.why_rejected_mask = trace.why_rejected_mask & 0x0F;
        rec.provenance_status = TraceProvenanceStatus::Valid.code();
        rec.diverged_parent_slot = TRACE_NO_SLOT;
        if trace.confined_zone {
            self.emit_confined_trace(rec);
        } else {
            self.emit_public_trace(rec);
        }
    }

    /// Non-mutating preview of `id`'s surviving `TraceBank` after applying the
    /// exact absence catch-up and active-turn decay ticks that `step_space` will execute at
    /// `now_unix_sec`, honoring visibility `scope`.
    ///
    /// Consults resident RAM state first and falls back read-only to persisted cold state
    /// (`PersistenceMode::Persistent`) without mutating LRU residency (`None` when `id` is
    /// hidden by `scope`, unknown, unstepped with no persisted snapshot, or unbacked in
    /// `PersistenceMode::Ephemeral`).
    #[must_use]
    pub fn preview_surviving_banks(
        &self,
        id: SpaceId,
        now_unix_sec: WallClockSec,
        scope: TelemetryScope,
    ) -> Option<TraceBank<RUNTIME_TRACE_CAP>> {
        let effective_scope = if self.is_public_only_locked() {
            TelemetryScope::PublicOnly
        } else {
            scope
        };
        let node = self.obs.pager.graph().node(id)?;
        if effective_scope == TelemetryScope::PublicOnly
            && !is_space_public_eligible(
                node.is_local_only,
                node.transitive_tags,
                node.transitive_restrict,
            )
        {
            return None;
        }
        let persisted_fallback;
        let res = match self.obs.pager.resident_state(id) {
            Some(r) => r,
            None => {
                persisted_fallback = self.obs.pager.peek_persisted_state(id).ok().flatten()?;
                &persisted_fallback
            }
        };
        if effective_scope == TelemetryScope::PublicOnly && res.has_confidential_markers() {
            return None;
        }
        let cold = self.obs.pager.cold_spec(id)?;
        let mut trace_bank = res.trace_bank;
        if node.temporal_kind == TemporalKind::Temporal
            && res.meta.logical_epoch_id != LogicalEpoch::ZERO
        {
            let parent_epoch = self
                .obs
                .pager
                .graph()
                .parents(id)
                .first()
                .copied()
                .map(|p| {
                    let ep = self.obs.observer_index.local_epoch(p, effective_scope);
                    if ep != LogicalEpoch::ZERO {
                        ep
                    } else if let Some(p_res) = self.obs.pager.resident_state(p)
                        && p_res.meta.logical_epoch_id != LogicalEpoch::ZERO
                    {
                        p_res.meta.logical_epoch_id
                    } else if let Ok(Some(persisted)) = self.obs.pager.peek_persisted_state(p) {
                        persisted.meta.logical_epoch_id
                    } else {
                        LogicalEpoch::ZERO
                    }
                });
            let parent_delta =
                if self.obs.observer_index.local_epoch(id, effective_scope) != LogicalEpoch::ZERO {
                    self.obs
                        .observer_index
                        .parent_delta_preview(id, parent_epoch)
                } else {
                    parent_epoch.map_or(0, |pe| {
                        pe.elapsed_since(res.meta.last_seen_parent_epochs[0])
                    })
                };
            let absence_ticks = if cold.absence_mode.is_disabled() {
                0
            } else {
                match cold.absence_mode {
                    AbsenceClockMode::WallClockSec(_) => cold.absence_mode.physical_sec_ticks(
                        now_unix_sec,
                        res.meta.last_active_unix_sec,
                        MAX_ABSENCE_TICKS,
                    ),
                    AbsenceClockMode::ParentTurns(_) => cold
                        .absence_mode
                        .parent_turn_ticks(parent_delta, MAX_ABSENCE_TICKS),
                }
            };
            let total_ticks = absence_ticks.saturating_add(1);
            for _ in 0..total_ticks {
                let _ = trace_bank.decay_all(cold.residual.decay_shift);
            }
        }
        Some(trace_bank)
    }

    /// Executes a bounded, topology-aware simulation probe against `probe.focus_id` using the live
    /// [`Self::step_space`] pipeline (`0` mock logic).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if `probe.focus_id` is unknown or stepping fails.
    pub fn step_probe(
        &mut self,
        probe: &SimulationProbe,
        telemetry: &dyn AxisTelemetrySource,
    ) -> Result<ProbeStepReport, RuntimeError> {
        let graph = Arc::clone(self.obs.pager.graph());
        let node =
            *graph
                .node(probe.focus_id)
                .ok_or(RuntimeError::Pager(PagerError::UnknownSpace(
                    probe.focus_id,
                )))?;
        let topo = graph
            .validated_topology(probe.focus_id)
            .ok_or(RuntimeError::Pager(PagerError::UnknownSpace(
                probe.focus_id,
            )))?
            .inner();
        let (input, eff_sig, write_mask, egress_port_mask) =
            build_probe_kernel_input(probe, &node, topo);

        let mut hop_budget = StepBudget::new(probe.hop_budget.clamp(1, 16));
        let outcome = self.step_space(
            StepRequest {
                focus_id: probe.focus_id,
                base_input: &input,
                query_sig: eff_sig,
                telemetry,
                hop_budget: &mut hop_budget,
                now_unix_sec: probe.now_unix_sec,
            },
            None,
        )?;

        Ok(summarize_probe_outcome(
            probe.focus_id,
            &node,
            topo,
            &outcome,
            write_mask,
            egress_port_mask,
        ))
    }

    /// Spawns, steps once, and deterministically scrubs a bounded `local_only` ephemeral overlay
    /// anchored to `anchor_space`, verifying zero transient residue on return.
    ///
    /// # Errors
    /// Returns [`OverlayError`] if `anchor_space` is unknown, not `local_only`, or overlay stepping
    /// fails.
    pub fn probe_local_overlay_lifecycle(
        &mut self,
        anchor_space: SpaceId,
        telemetry: &dyn AxisTelemetrySource,
    ) -> Result<bool, OverlayError> {
        let handle = self.spawn_ephemeral_overlay(OverlaySpawnRequest::for_local_space(
            anchor_space,
            0x00A1_B2C3,
        ))?;
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::new(1, 0, 0);
        input.observations[0] = PortObservation {
            locality_sig: 0x00A1_B2C3,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_EXTERIOR,
            policy_tag: POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY,
            restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            conflict_q7: 64,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            reserved: 0,
        };
        match self.step_ephemeral_overlay(handle, &input, telemetry) {
            Ok(outcome) => {
                if !outcome.expired {
                    self.delete_ephemeral_overlay_state(handle)?;
                }
                Ok(!self.has_ephemeral_overlay_residue())
            }
            Err(err) => {
                let _ = self.delete_ephemeral_overlay_state(handle);
                Err(err)
            }
        }
    }
}

pub(crate) fn seed_all_timeless_anchors(pager: &mut PageManager) {
    let anchors: Vec<(SpaceId, BoundaryPulse)> = (0..pager.graph().len())
        .filter_map(|idx| {
            let id = SpaceId(idx as u32);
            let node = pager.graph().node(id)?;
            if node.temporal_kind != TemporalKind::Timeless {
                return None;
            }
            let mut pulse = BoundaryPulse::zeroed();
            pulse.epoch_id = LogicalEpoch::ZERO;
            pulse.locality_sig = node.locality_sig_hint;
            pulse.space_tag = node.space_tag;
            pulse.state_code = pack_pulse_state(LACUNA_CODE_INTERIOR, CLEARANCE_CODE_OBSERVED);
            pulse.confidence_q7 = Q7_UNIT;
            pulse.active_tag_mask = node.transitive_tags.raw();
            pulse.taint_restrict_mask = node.transitive_restrict & RESTRICT_UPWARD_TAINT_MASK;
            pulse.pulse_flags = PULSE_FLAG_TIMELESS | PULSE_FLAG_OBSERVED;
            Some((id, pulse))
        })
        .collect();
    for (id, pulse) in anchors {
        pager.dynamic_mut().seed_dormant_pulse(id, pulse);
    }
}

fn build_probe_kernel_input(
    probe: &SimulationProbe,
    node: &SpaceNode,
    topo: &SpaceTopology,
) -> (KernelInput, u32, u16, u16) {
    let port_count = usize::from(topo.port_count).min(MAX_PORTS);
    let eff_sig = if probe.query_sig == 0 {
        node.locality_sig_hint
    } else {
        probe.query_sig
    };

    let mut egress_port_mask = 0u16;
    let mut first_egress_slot: Option<usize> = None;
    for (slot, port) in topo.ports.iter().enumerate().take(port_count) {
        if port.policy_tag.has_any(POLICY_TAG_EGRESS_SINK) {
            egress_port_mask |= 1u16 << slot;
            if first_egress_slot.is_none() {
                first_egress_slot = Some(slot);
            }
        }
    }

    let read_mask: u16 = if port_count > 0 { 1u16 } else { 0u16 };
    let write_mask: u16 = if probe.request_egress {
        match first_egress_slot {
            Some(slot) => 1u16 << slot,
            None if port_count > 0 => 1u16,
            None => 0u16,
        }
    } else {
        0u16
    };

    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::new(read_mask, write_mask, 0);
    let conflict = probe.conflict_q7.min(Q7_MAX);
    let lacuna_code = if conflict > 0 {
        LACUNA_CODE_EXTERIOR
    } else {
        LACUNA_CODE_INTERIOR
    };
    for slot in 0..port_count {
        input.observations[slot] = PortObservation {
            locality_sig: eff_sig,
            pressure_q15: 0,
            lacuna_code,
            policy_tag: topo.ports[slot].policy_tag.raw(),
            restrict_mask: topo.ports[slot].restrict_mask,
            conflict_q7: conflict,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            reserved: 0,
        };
    }
    if probe.inject_secret && port_count > 0 {
        input.observations[0].policy_tag |= POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
        input.observations[0].restrict_mask |= RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
        if port_count >= 2 {
            input.observations[1].policy_tag |= POLICY_TAG_UNTRUSTED_IN;
            input.scope = ScopeFrame::new(read_mask | 0b0010, write_mask, 0);
        }
    }
    (input, eff_sig, write_mask, egress_port_mask)
}

fn summarize_probe_outcome(
    focus_id: SpaceId,
    node: &SpaceNode,
    topo: &SpaceTopology,
    outcome: &StepOutcome,
    write_mask: u16,
    egress_port_mask: u16,
) -> ProbeStepReport {
    let primary = usize::from(outcome.decision.lane.primary_lane);
    let selected_lane_is_egress = primary < usize::from(topo.lane_count)
        && (topo.lanes[primary].lane_flags & LANE_FLAG_EGRESS_PATH) != 0;
    let egress_authorized = outcome.decision.action_clearance().is_some()
        && (selected_lane_is_egress || (write_mask & egress_port_mask) != 0);
    let policy_vetoed = outcome.decision.turn_taint_vetoed
        || (outcome.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) != 0;
    let faulted = (outcome.pulse.pulse_flags & PULSE_FLAG_FAULT) != 0
        || outcome
            .unfolded_children
            .iter()
            .any(|c| (c.child_pulse.pulse_flags & PULSE_FLAG_FAULT) != 0);
    let pulse_has_confidential_markers = (outcome.pulse.active_tag_mask
        & (POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY))
        != 0
        || (outcome.pulse.taint_restrict_mask & (RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS)) != 0;

    ProbeStepReport {
        focus_id,
        is_local_only: node.is_local_only,
        policy_vetoed,
        faulted,
        egress_authorized,
        pulse_has_confidential_markers,
        tension_q7: outcome.pulse.tension_q7,
        local_epoch: outcome.pulse.epoch_id.raw(),
        unfolded_count: outcome.unfolded_children.len(),
    }
}
