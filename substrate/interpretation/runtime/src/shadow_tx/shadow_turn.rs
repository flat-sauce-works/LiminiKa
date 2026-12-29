// name: substrate/interpretation/runtime/src/shadow_tx/shadow_turn.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strict width-4 zone-typed `Shadow` speculative convergence turns
//! ([`crate::Runtime::step_shadow_public`], [`crate::Runtime::step_shadow_confined`]) and
//! non-mutating runtime preview/probe helpers (`0 unsafe`, `0 float`, `0 std::fs`, WASM).

use std::sync::Arc;

use liminika_codec::{
    IngressEventKind, IngressSkeletonEntry, ShadowBranchSkeleton, ShadowIngressSkeletonEntry,
    ShadowTraceRecord, TRACE_FLAG_CUTOFF, TRACE_FLAG_EGRESS_BLOCKED, TRACE_FLAG_FAULT_ISOLATED,
    TRACE_NO_SLOT, TraceChannel, TraceProvenanceStatus,
};
use liminika_core::TraceBank;
use liminika_kernel::{KernelInput, LANE_FLAG_EGRESS_PATH, SpaceTopology, StepBudget};
use liminika_liminal::{
    AgeEpochs, BoundaryFacet, BoundaryPulse, CLEARANCE_CODE_OBSERVED, ConfinedShadowFrame,
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, Lacuna, LogicalEpoch, MAX_PORTS,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN,
    PULSE_FLAG_CLOCK_DRIFT, PULSE_FLAG_FAULT, PULSE_FLAG_OBSERVED, PULSE_FLAG_POLICY_VETO,
    PULSE_FLAG_TIMELESS, PortObservation, PublicShadowFrame, Q7_MAX, Q7_UNIT, Q15_UNIT,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_UPWARD_TAINT_MASK,
    SHADOW_BRANCH_FLAG_BYPASS_OK, SHADOW_BRANCH_FLAG_CONFINED, SHADOW_BRANCH_FLAG_MASKED,
    SHADOW_BRANCH_FLAG_VETOED, SHADOW_MAX_BRANCHES, ScopeFrame, ScopeMasks, ShadowBranch,
    ShadowError, ShadowStatus, TemporalKind, pack_pulse_state, restrict_blocks_egress,
    scrub_slice_in_place,
};

use crate::clock::WallClockSec;
use crate::overlay::{OverlayError, OverlaySpawnRequest};
use crate::pager::{ExecutorSlotHook, PageManager, PagerError, ResidencyPartition};
use crate::runtime::{
    ProbeStepReport, Runtime, RuntimeError, SimulationProbe, StepOutcome, StepRequest,
};
use crate::state_store::{MAX_ABSENCE_TICKS, RUNTIME_TRACE_CAP};
use crate::telemetry::{AxisTelemetrySource, StaticTelemetrySource};
use crate::telemetry_map::{TelemetryScope, is_space_public_eligible};
use crate::topology_graph::{SpaceId, SpaceNode};
use crate::trace::should_emit_trace_record;

use super::arena::{ReservedTurnInit, TxLifecycleState};
use super::cas::{
    ShadowTxGate, StageTurnParams, build_staged_ingress, input_has_confidential_observation,
};
use super::{
    ConfinedShadowTurnOutcome, PublicShadowTurnOutcome, ShadowBranchRequest, ShadowStepRequest,
};

struct ShadowVerdictTrace {
    space_id: SpaceId,
    epoch_delta: u32,
    status: ShadowStatus,
    outcome_lacuna: Lacuna,
    selected_slot: Option<u8>,
    why_rejected_mask: u8,
    selected_cost: u32,
    selected_branch_tag: u32,
    trace_flags: u8,
    clock_drift: bool,
    is_confined: bool,
}

struct StagedShadowBranches {
    branches: [ShadowBranch; SHADOW_MAX_BRANCHES],
    focus_ids: [SpaceId; SHADOW_MAX_BRANCHES],
    faulted: [bool; SHADOW_MAX_BRANCHES],
    confined: bool,
}

impl StagedShadowBranches {
    #[inline]
    const fn new(confined: bool) -> Self {
        Self {
            branches: [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES],
            focus_ids: [SpaceId(0); SHADOW_MAX_BRANCHES],
            faulted: [false; SHADOW_MAX_BRANCHES],
            confined,
        }
    }
}

impl Drop for StagedShadowBranches {
    fn drop(&mut self) {
        if self.confined {
            scrub_slice_in_place(&mut self.branches, ShadowBranch::inactive());
            scrub_slice_in_place(&mut self.focus_ids, SpaceId(0));
            scrub_slice_in_place(&mut self.faulted, false);
        }
    }
}

fn error_trace_focus_id(
    req: &ShadowStepRequest<'_>,
    fallback_focus: SpaceId,
    err: &RuntimeError,
) -> SpaceId {
    match *err {
        RuntimeError::RequiredParentUnavailable { space_id, .. }
        | RuntimeError::SpaceFaultIsolated(space_id)
        | RuntimeError::ConfidentialInputInPortableSpace(space_id)
        | RuntimeError::BroadcastLockoutActive(space_id) => space_id,
        _ => req
            .branches
            .iter()
            .flatten()
            .next()
            .map_or(fallback_focus, |b| b.focus_id),
    }
}

fn disabled_shadow_trace_flags(
    status: ShadowStatus,
    shadow_branches: &[ShadowBranch; SHADOW_MAX_BRANCHES],
    branch_faulted: &[bool; SHADOW_MAX_BRANCHES],
    active_mask: u8,
) -> u8 {
    let mut flags = 0u8;
    for i in 0..SHADOW_MAX_BRANCHES {
        if ((active_mask >> i) & 1) == 0 {
            continue;
        }
        if branch_faulted[i] || matches!(shadow_branches[i].lacuna, Lacuna::Undefined) {
            flags |= TRACE_FLAG_FAULT_ISOLATED;
        }
        if (shadow_branches[i].flags & SHADOW_BRANCH_FLAG_VETOED) != 0 {
            flags |= TRACE_FLAG_EGRESS_BLOCKED;
        }
    }
    if status == ShadowStatus::Undefined && flags == 0 {
        flags |= TRACE_FLAG_FAULT_ISOLATED;
    }
    flags
}

impl Runtime {
    fn validate_shadow_branches(
        &self,
        req: &ShadowStepRequest<'_>,
        confined: bool,
    ) -> Result<u8, RuntimeError> {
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
            let has_conf_in = input_has_confidential_observation(branch.base_input);
            if confined {
                if has_conf_in && !node.is_local_only {
                    return Err(RuntimeError::ConfidentialInputInPortableSpace(
                        branch.focus_id,
                    ));
                }
            } else {
                let any_conf_obs = branch.base_input.observations.iter().any(|obs| {
                    obs.tags()
                        .has_any(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY)
                        || restrict_blocks_egress(obs.restrict_mask)
                });
                let is_pub = is_space_public_eligible(
                    node.is_local_only,
                    node.transitive_tags,
                    node.transitive_restrict,
                );
                if !is_pub || has_conf_in || any_conf_obs {
                    return Err(RuntimeError::ConfidentialInputInPortableSpace(
                        branch.focus_id,
                    ));
                }
            }
        }
        Ok(active_mask)
    }

    fn stage_shadow_branches(
        gate: &mut ShadowTxGate<'_>,
        req: &ShadowStepRequest<'_>,
        staged: &mut StagedShadowBranches,
    ) -> Result<(), RuntimeError> {
        let confined = staged.confined;
        let mut staged_clock = gate.rt().obs.physical_clock;
        let (physical_sec_epoch, _) = staged_clock.observe(req.now_unix_sec);
        let turn_macro_epoch = gate.rt().obs.macro_epoch.next();
        let sim_pub_clk = gate.rt().obs.pager.lru_clock(ResidencyPartition::Public);
        let sim_conf_clk = gate.rt().obs.pager.lru_clock(ResidencyPartition::Confined);

        for i in 0..SHADOW_MAX_BRANCHES {
            let Some(branch) = req.branches[i].as_ref() else {
                continue;
            };
            staged.focus_ids[i] = branch.focus_id;
            let (turn_conf_in, base_conf_flag) = if confined {
                let node = *gate.rt().obs.pager.graph().node(branch.focus_id).ok_or(
                    RuntimeError::Pager(PagerError::UnknownSpace(branch.focus_id)),
                )?;
                let conf_in = input_has_confidential_observation(branch.base_input);
                let space_pub = is_space_public_eligible(
                    node.is_local_only,
                    node.transitive_tags,
                    node.transitive_restrict,
                );
                let flag = if !space_pub || conf_in {
                    SHADOW_BRANCH_FLAG_CONFINED
                } else {
                    0
                };
                (conf_in, flag)
            } else {
                (false, 0)
            };
            if branch.masked {
                staged.branches[i] = ShadowBranch {
                    lacuna: Lacuna::Unobserved,
                    flags: SHADOW_BRANCH_FLAG_MASKED | base_conf_flag,
                    cost: branch.cost,
                    branch_tag: branch.branch_tag,
                };
                continue;
            }
            let precondition = gate.rt().capture_cas_precondition(branch.focus_id);
            let branch_topo = gate
                .rt()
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
                confined,
            );
            let init = ReservedTurnInit {
                precondition,
                is_confined: confined,
                staged_clock,
                physical_sec_epoch,
                turn_macro_epoch,
                staged_budget: *req.hop_budget,
                sim_public_lru_clock: sim_pub_clk,
                sim_confined_lru_clock: sim_conf_clk,
                staged_ingress,
            };
            let branch_params = StageTurnParams {
                base_input: branch.base_input,
                query_sig: branch.query_sig,
                telemetry: req.telemetry,
                now_unix_sec: req.now_unix_sec,
                turn_input_confidential: turn_conf_in,
            };
            let summary = gate.stage_slot(i, branch.focus_id, &branch_params, init)?;
            if !confined && !summary.pulse_public {
                return Err(RuntimeError::ConfidentialInputInPortableSpace(
                    branch.focus_id,
                ));
            }
            let mut flags = base_conf_flag;
            if confined && !summary.pulse_public {
                flags |= SHADOW_BRANCH_FLAG_CONFINED;
            }
            if summary.early_nominal_return {
                flags |= SHADOW_BRANCH_FLAG_BYPASS_OK;
            }
            if summary.vetoed {
                flags |= SHADOW_BRANCH_FLAG_VETOED;
            }
            staged.faulted[i] = summary.faulted;
            staged.branches[i] = ShadowBranch {
                lacuna: summary.lacuna,
                flags,
                cost: branch.cost,
                branch_tag: branch.branch_tag,
            };
        }
        Ok(())
    }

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
        let active_mask = match self.validate_shadow_branches(&req, false) {
            Ok(mask) => mask,
            Err(err) => {
                let target = error_trace_focus_id(&req, SpaceId(0), &err);
                self.record_step_error_trace(target, false, &err);
                return Err(err);
            }
        };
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

        // Single-SSOT execution & recording: live `step_shadow_public` stages the exact canonical
        // `0x0403` inputs, telemetry, and bounded `StepBudget` that Level-1 replay will execute,
        // eliminating silent clamping drift between live runs and offline replay (0 B heap alloc).
        let initial_hop_budget = req.hop_budget.remaining().min(16);
        let (pub_ingress, shadow_ingress) =
            build_public_shadow_ingress_pair(&req, active_mask, initial_hop_budget);
        let mut canonical_inputs = [KernelInput::empty(); SHADOW_MAX_BRANCHES];
        for (i, dst) in canonical_inputs.iter_mut().enumerate() {
            if ((active_mask >> i) & 1) != 0 {
                *dst = shadow_ingress.branches[i].to_kernel_input();
            }
        }
        let mut canonical_branches: [Option<ShadowBranchRequest<'_>>; SHADOW_MAX_BRANCHES] =
            [None, None, None, None];
        for i in 0..SHADOW_MAX_BRANCHES {
            if let Some(orig) = req.branches[i].as_ref() {
                canonical_branches[i] = Some(ShadowBranchRequest {
                    focus_id: orig.focus_id,
                    base_input: &canonical_inputs[i],
                    query_sig: orig.query_sig,
                    cost: orig.cost,
                    branch_tag: orig.branch_tag,
                    masked: orig.masked,
                });
            }
        }
        let canonical_tel = StaticTelemetrySource::with_faults(
            shadow_ingress.telemetry_loads_q15,
            [
                (shadow_ingress.telemetry_fault_mask & 0b01) != 0,
                (shadow_ingress.telemetry_fault_mask & 0b10) != 0,
            ],
        );
        let mut canonical_budget = StepBudget::new(initial_hop_budget);
        let canonical_req = ShadowStepRequest {
            branches: canonical_branches,
            required_mask: req.required_mask,
            telemetry: &canonical_tel,
            hop_budget: &mut canonical_budget,
            now_unix_sec: req.now_unix_sec,
        };

        let eval_res = {
            let mut gate = ShadowTxGate::new(self, false);
            let mut staged = StagedShadowBranches::new(false);
            match Self::stage_shadow_branches(&mut gate, &canonical_req, &mut staged) {
                Ok(()) => {
                    let (shadow_branches, branch_focus_ids, branch_faulted) =
                        (staged.branches, staged.focus_ids, staged.faulted);
                    match PublicShadowFrame::try_new(
                        shadow_branches,
                        active_mask,
                        canonical_req.required_mask,
                    )
                    .map_err(RuntimeError::Shadow)
                    {
                        Ok(frame) => {
                            let verdict = frame.select_best();
                            if let Some(winner_slot) = verdict.selected_slot() {
                                let w = winner_slot as usize;
                                gate.commit_slot(
                                    w,
                                    branch_focus_ids[w],
                                    hook,
                                    canonical_req.hop_budget,
                                    false,
                                )
                                .map(|outcome| {
                                    (
                                        verdict,
                                        branch_focus_ids[w],
                                        Some(outcome),
                                        shadow_branches,
                                        branch_faulted,
                                    )
                                })
                                .map_err(|err| (branch_focus_ids[w], err))
                            } else {
                                let fallback_idx = active_mask.trailing_zeros() as usize;
                                Ok((
                                    verdict,
                                    branch_focus_ids[fallback_idx],
                                    None,
                                    shadow_branches,
                                    branch_faulted,
                                ))
                            }
                        }
                        Err(err) => Err((SpaceId(0), err)),
                    }
                }
                Err(err) => Err((SpaceId(0), err)),
            }
        };

        let (verdict, winner_focus, committed, shadow_branches, branch_faulted) = match eval_res {
            Ok(v) => v,
            Err((fallback, err)) => {
                let target = error_trace_focus_id(&req, fallback, &err);
                self.record_step_error_trace(target, false, &err);
                return Err(err);
            }
        };

        let consumed = initial_hop_budget.saturating_sub(canonical_budget.remaining());
        for _ in 0..consumed {
            let _ = req.hop_budget.try_consume();
        }

        let _ = self
            .obs
            .public_ingress_ring
            .record_shadow(pub_ingress, shadow_ingress);

        let (trace_flags, epoch_delta, clock_drift) = if let Some(out) = committed.as_ref() {
            (
                Self::compute_outcome_trace_flags(out),
                out.pulse.parent_delta_epochs,
                (out.pulse.pulse_flags & PULSE_FLAG_CLOCK_DRIFT) != 0,
            )
        } else {
            (
                disabled_shadow_trace_flags(
                    verdict.status(),
                    &shadow_branches,
                    &branch_faulted,
                    active_mask,
                ),
                0,
                false,
            )
        };

        self.record_shadow_verdict_trace(ShadowVerdictTrace {
            space_id: winner_focus,
            epoch_delta,
            status: verdict.status(),
            outcome_lacuna: verdict.outcome_lacuna(),
            selected_slot: verdict.selected_slot(),
            why_rejected_mask: verdict.why_rejected_mask(),
            selected_cost: if committed.is_some() {
                verdict.selected_cost()
            } else {
                0
            },
            selected_branch_tag: if committed.is_some() {
                verdict.selected_branch_tag()
            } else {
                0
            },
            trace_flags,
            clock_drift,
            is_confined: false,
        });
        let lifecycle = if committed.is_some() {
            TxLifecycleState::Active
        } else {
            TxLifecycleState::Disabled
        };
        Ok(PublicShadowTurnOutcome {
            verdict,
            committed_outcome: committed,
            lifecycle,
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

        let active_mask = match self.validate_shadow_branches(&req, true) {
            Ok(mask) => mask,
            Err(err) => {
                let target = error_trace_focus_id(&req, first_focus, &err);
                self.record_step_error_trace(target, true, &err);
                return Err(err);
            }
        };
        if active_mask == 0 {
            let empty_branches = [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES];
            let verdict = ConfinedShadowFrame::eval_ref(&empty_branches, 0, 0)
                .map_err(RuntimeError::Shadow)?;
            return Ok(ConfinedShadowTurnOutcome::new(
                verdict,
                None,
                TxLifecycleState::Disabled,
            ));
        }

        let eval_res = {
            let mut gate = ShadowTxGate::new(self, true);
            let mut staged = StagedShadowBranches::new(true);
            match Self::stage_shadow_branches(&mut gate, &req, &mut staged) {
                Ok(()) => {
                    let (branch_focus_ids, branch_faulted) = (staged.focus_ids, staged.faulted);
                    match ConfinedShadowFrame::eval_ref(
                        &staged.branches,
                        active_mask,
                        req.required_mask,
                    )
                    .map_err(RuntimeError::Shadow)
                    {
                        Ok(verdict) => {
                            if let Some(winner_slot) = verdict.selected_slot() {
                                let w = winner_slot as usize;
                                gate.commit_slot(w, branch_focus_ids[w], hook, req.hop_budget, true)
                                    .map(|outcome| {
                                        (verdict, branch_focus_ids[w], Some(outcome), 0u8)
                                    })
                                    .map_err(|err| (branch_focus_ids[w], err))
                            } else {
                                let fallback_idx = active_mask.trailing_zeros() as usize;
                                let disabled_flags = disabled_shadow_trace_flags(
                                    verdict.status(),
                                    &staged.branches,
                                    &branch_faulted,
                                    active_mask,
                                );
                                Ok((
                                    verdict,
                                    branch_focus_ids[fallback_idx],
                                    None,
                                    disabled_flags,
                                ))
                            }
                        }
                        Err(err) => Err((first_focus, err)),
                    }
                }
                Err(err) => Err((first_focus, err)),
            }
        };

        let (verdict, winner_focus, committed, disabled_trace_flags) = match eval_res {
            Ok(v) => v,
            Err((fallback, err)) => {
                let target = error_trace_focus_id(&req, fallback, &err);
                self.record_step_error_trace(target, true, &err);
                return Err(err);
            }
        };

        let (trace_flags, epoch_delta, clock_drift) = if let Some(out) = committed.as_ref() {
            (
                Self::compute_outcome_trace_flags(out),
                out.pulse.parent_delta_epochs,
                (out.pulse.pulse_flags & PULSE_FLAG_CLOCK_DRIFT) != 0,
            )
        } else {
            (disabled_trace_flags, 0, false)
        };

        self.record_shadow_verdict_trace(ShadowVerdictTrace {
            space_id: winner_focus,
            epoch_delta,
            status: verdict.status(),
            outcome_lacuna: verdict.outcome_lacuna(),
            selected_slot: verdict.selected_slot(),
            why_rejected_mask: verdict.why_rejected_mask(),
            selected_cost: if committed.is_some() {
                verdict.selected_cost()
            } else {
                0
            },
            selected_branch_tag: if committed.is_some() {
                verdict.selected_branch_tag()
            } else {
                0
            },
            trace_flags,
            clock_drift,
            is_confined: true,
        });
        let lifecycle = if committed.is_some() {
            TxLifecycleState::Active
        } else {
            TxLifecycleState::Disabled
        };
        Ok(ConfinedShadowTurnOutcome::new(
            verdict, committed, lifecycle,
        ))
    }

    fn record_shadow_verdict_trace(&mut self, trace: ShadowVerdictTrace) {
        if !should_emit_trace_record(
            trace.status,
            trace.trace_flags,
            TraceProvenanceStatus::Valid,
        ) {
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
                if trace.is_confined {
                    TelemetryScope::LocalInclusive
                } else {
                    TelemetryScope::PublicOnly
                },
            )
            .raw();
        let mut rec = ShadowTraceRecord::empty();
        rec.space_id = trace.space_id.0;
        rec.space_epoch = ep;
        rec.epoch_delta = trace.epoch_delta;
        rec.selected_cost = trace.selected_cost;
        rec.selected_branch_tag = trace.selected_branch_tag;
        rec.domain = node.root_domain.code();
        rec.layer_depth = node.depth;
        rec.channel = if trace.status == ShadowStatus::Undefined
            || (trace.trace_flags
                & (TRACE_FLAG_FAULT_ISOLATED | TRACE_FLAG_EGRESS_BLOCKED | TRACE_FLAG_CUTOFF))
                != 0
        {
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
        rec.trace_flags = trace.trace_flags;

        let mut facet_mask = if trace.is_confined {
            BoundaryFacet::CONFINEMENT.root_bit()
        } else {
            0
        };
        let mut primary = BoundaryFacet::NONE;
        if (trace.trace_flags & TRACE_FLAG_EGRESS_BLOCKED) != 0 {
            facet_mask |= BoundaryFacet::CONFINEMENT.root_bit();
            primary = BoundaryFacet::CONFINEMENT;
        }
        if (trace.trace_flags & TRACE_FLAG_FAULT_ISOLATED) != 0 {
            facet_mask |= BoundaryFacet::INTEGRITY.root_bit();
            if primary.is_none() {
                primary = BoundaryFacet::INTEGRITY;
            }
        }
        if trace.clock_drift {
            facet_mask |= BoundaryFacet::TEMPORAL.root_bit();
            if primary.is_none() {
                primary = BoundaryFacet::TEMPORAL;
            }
        }
        if (trace.trace_flags & TRACE_FLAG_CUTOFF) != 0 {
            facet_mask |= BoundaryFacet::RESOURCE.root_bit();
            if primary.is_none() {
                primary = BoundaryFacet::RESOURCE;
            }
        }
        if primary.is_none() {
            primary = BoundaryFacet::INTEGRITY;
        }
        rec.set_boundary_facet(primary, facet_mask);
        if trace.is_confined {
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
                cold.absence_mode.elapsed_ticks(
                    now_unix_sec,
                    res.meta.last_active_unix_sec,
                    parent_delta,
                    MAX_ABSENCE_TICKS,
                )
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

        let mut hop_budget = StepBudget::new(probe.hop_budget.min(16));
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
        input.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 1,
            read: 0,
            write: 0,
        });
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

fn build_public_shadow_ingress_pair(
    req: &ShadowStepRequest<'_>,
    active_mask: u8,
    initial_hop_budget: u8,
) -> (IngressSkeletonEntry, ShadowIngressSkeletonEntry) {
    let mut shadow = ShadowIngressSkeletonEntry::empty();
    shadow.now_unix_sec = req.now_unix_sec.raw();
    shadow.branch_count = active_mask.count_ones() as u8;
    shadow.active_mask = active_mask;
    shadow.required_mask = req.required_mask;
    shadow.hop_budget = initial_hop_budget;
    let raw_loads = req.telemetry.sample_q15();
    shadow.telemetry_loads_q15 = [raw_loads[0].min(Q15_UNIT), raw_loads[1].min(Q15_UNIT)];
    let raw_faults = req.telemetry.faults();
    shadow.telemetry_fault_mask = u8::from(raw_faults[0]) | (u8::from(raw_faults[1]) << 1);

    let mut first_focus = 0u32;
    let mut first_sig = 0u32;
    let mut first_seen = false;
    let mut max_conflict_q7 = 0u8;
    for i in 0..SHADOW_MAX_BRANCHES {
        let Some(branch) = req.branches[i].as_ref() else {
            continue;
        };
        if !first_seen {
            first_focus = branch.focus_id.0;
            first_sig = branch.query_sig;
            first_seen = true;
        }
        shadow.branches[i] = ShadowBranchSkeleton::from_public_branch_input(
            branch.focus_id.0,
            branch.query_sig,
            branch.cost,
            branch.branch_tag,
            branch.masked,
            branch.base_input,
        );
        let mut scan = branch.base_input.scope.active_mask();
        while scan != 0 {
            let p = scan.trailing_zeros() as usize;
            scan &= scan - 1;
            if p < MAX_PORTS {
                let c = branch.base_input.observations[p].conflict_q7.min(Q7_MAX);
                if c > max_conflict_q7 {
                    max_conflict_q7 = c;
                }
            }
        }
    }

    let ingress = IngressSkeletonEntry {
        step_index: 0,
        now_unix_sec: req.now_unix_sec.raw(),
        space_id: first_focus,
        query_sig: first_sig,
        event_kind: IngressEventKind::PublicShadow,
        conflict_q7: max_conflict_q7,
        hop_budget: initial_hop_budget,
        flags: 0,
        reserved_u32: 0,
    };
    (ingress, shadow)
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
    input.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: read_mask,
        read: read_mask,
        write: write_mask,
    });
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
            input.scope = ScopeFrame::from_masks(ScopeMasks {
                focal: read_mask,
                read: read_mask | 0b0010,
                write: write_mask,
            });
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::DecayUnitSec;
    use crate::shadow_tx::ShadowBranchRequest;
    use crate::state_store::NoopStateStore;
    use crate::telemetry::StaticTelemetrySource;
    use crate::topology_graph::{GraphBlueprint, PageLocator, SpaceBlueprint};
    use liminika_kernel::{
        KernelMode, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec,
        ResidualPolicy, TOPOLOGY_FLAG_ALLOW_BYPASS,
    };
    use liminika_liminal::PolicyTag;

    fn unit_bp() -> GraphBlueprint {
        let mut pub_topo = SpaceTopology::empty();
        pub_topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
        pub_topo.port_count = 2;
        pub_topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        pub_topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
        pub_topo.recompute_masks();
        pub_topo.lane_count = 1;
        pub_topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK);

        let mut sec_topo = SpaceTopology::empty();
        sec_topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
        sec_topo.port_count = 1;
        sec_topo.ports[0] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            PORT_ROLE_ANCHOR,
        );
        sec_topo.recompute_masks();
        sec_topo.lane_count = 1;
        sec_topo.lanes[0] = LaneSpec::new(0b01, 0b01, 64, LANE_FLAG_BYPASS_OK);

        let bounds = [
            PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
            PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        ];
        let residual = ResidualPolicy::new(KernelMode::Strict, 2, 8, 0);
        GraphBlueprint {
            spaces: vec![
                SpaceBlueprint {
                    name: "pub_a".to_string(),
                    parents: Vec::new(),
                    required_parent_mask: 0,
                    role_flags: PORT_ROLE_ANCHOR,
                    temporal_kind: TemporalKind::Temporal,
                    is_local_only: false,
                    locality_sig_hint: 0x11_11_11_11,
                    space_tag: 1,
                    topology: pub_topo,
                    bound_specs: bounds,
                    residual,
                    page_locator: PageLocator {
                        blueprint_rel: "pub_a.lmnk".to_string(),
                        state_rel: None,
                    },
                    executor_slot: None,
                    absence_mode: None,
                    root_domain: None,
                },
                SpaceBlueprint {
                    name: "pub_b".to_string(),
                    parents: Vec::new(),
                    required_parent_mask: 0,
                    role_flags: PORT_ROLE_ANCHOR,
                    temporal_kind: TemporalKind::Temporal,
                    is_local_only: false,
                    locality_sig_hint: 0x22_22_22_22,
                    space_tag: 2,
                    topology: pub_topo,
                    bound_specs: bounds,
                    residual,
                    page_locator: PageLocator {
                        blueprint_rel: "pub_b.lmnk".to_string(),
                        state_rel: None,
                    },
                    executor_slot: None,
                    absence_mode: None,
                    root_domain: None,
                },
                SpaceBlueprint {
                    name: "conf_c".to_string(),
                    parents: Vec::new(),
                    required_parent_mask: 0,
                    role_flags: PORT_ROLE_ANCHOR,
                    temporal_kind: TemporalKind::Temporal,
                    is_local_only: true,
                    locality_sig_hint: 0x33_33_33_33,
                    space_tag: 3,
                    topology: sec_topo,
                    bound_specs: bounds,
                    residual,
                    page_locator: PageLocator {
                        blueprint_rel: "conf_c.lmnk".to_string(),
                        state_rel: None,
                    },
                    executor_slot: None,
                    absence_mode: None,
                    root_domain: None,
                },
            ],
            cross_links: Vec::new(),
        }
    }

    #[test]
    fn step_shadow_public_active_disabled_err_skip_and_broadcast_lock_symmetry() {
        let bp = unit_bp();
        let origin = WallClockSec::new(1_770_000_000);
        let tel = StaticTelemetrySource::new([1_024, 1_024]);
        let mut rt = Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            8,
            DecayUnitSec::DISABLED,
            origin,
        )
        .expect("rt");

        let mut clean = KernelInput::empty();
        clean.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b01,
            read: 0,
            write: 0,
        });
        clean.observations[0].locality_sig = 0x11_11_11_11;
        clean.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
        clean.observations[0].confidence_q7 = 100;

        // 1. Skip (active_mask == 0) records 0 ingress entries.
        let mut b = StepBudget::new(4);
        let skip = rt
            .step_shadow_public(
                ShadowStepRequest {
                    branches: [None, None, None, None],
                    required_mask: 0,
                    telemetry: &tel,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(5),
                },
                None,
            )
            .expect("skip");
        assert_eq!(skip.verdict.status(), ShadowStatus::Skip);
        assert_eq!(rt.public_ingress_ring().total_recorded(), 0);
        assert_eq!(rt.public_ingress_ring().shadow_ring().total_recorded(), 0);

        // 2. Phase-0 Err (invalid required_mask and inactive-port secret) records 0 entries.
        let mut b_err = StepBudget::new(4);
        assert_eq!(
            rt.step_shadow_public(
                ShadowStepRequest {
                    branches: [
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(0),
                            base_input: &clean,
                            query_sig: 0x11_11_11_11,
                            cost: 10,
                            branch_tag: 1,
                            masked: false,
                        }),
                        None,
                        None,
                        None,
                    ],
                    required_mask: 0b0010,
                    telemetry: &tel,
                    hop_budget: &mut b_err,
                    now_unix_sec: origin.saturating_add_sec(6),
                },
                None,
            )
            .unwrap_err(),
            RuntimeError::Shadow(ShadowError::InvalidRequiredMask)
        );
        let mut inactive_secret = clean;
        inactive_secret.observations[1].policy_tag |= POLICY_TAG_SECRET;
        assert_eq!(
            rt.step_shadow_public(
                ShadowStepRequest {
                    branches: [
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(0),
                            base_input: &inactive_secret,
                            query_sig: 0x11_11_11_11,
                            cost: 10,
                            branch_tag: 1,
                            masked: false,
                        }),
                        None,
                        None,
                        None,
                    ],
                    required_mask: 0,
                    telemetry: &tel,
                    hop_budget: &mut b_err,
                    now_unix_sec: origin.saturating_add_sec(7),
                },
                None,
            )
            .unwrap_err(),
            RuntimeError::ConfidentialInputInPortableSpace(SpaceId(0))
        );
        assert_eq!(rt.public_ingress_ring().total_recorded(), 0);

        // 3. Active verdict records strictly 1 PublicShadow entry (no duplicate single-space).
        let mut b_act = StepBudget::new(5);
        let act = rt
            .step_shadow_public(
                ShadowStepRequest {
                    branches: [
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(0),
                            base_input: &clean,
                            query_sig: 0x11_11_11_11,
                            cost: 10,
                            branch_tag: 100,
                            masked: false,
                        }),
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(1),
                            base_input: &clean,
                            query_sig: 0x22_22_22_22,
                            cost: 20,
                            branch_tag: 101,
                            masked: false,
                        }),
                        None,
                        None,
                    ],
                    required_mask: 0b0001,
                    telemetry: &tel,
                    hop_budget: &mut b_act,
                    now_unix_sec: origin.saturating_add_sec(10),
                },
                None,
            )
            .expect("active");
        assert_eq!(act.lifecycle, TxLifecycleState::Active);
        assert_eq!(rt.public_ingress_ring().total_recorded(), 1);
        assert_eq!(rt.public_ingress_ring().shadow_ring().total_recorded(), 1);

        // 4. Disabled verdicts (all-masked Evaluated + required_mask fault Undefined) each record 1.
        let mut b_mask = StepBudget::new(5);
        let masked_out = rt
            .step_shadow_public(
                ShadowStepRequest {
                    branches: [
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(0),
                            base_input: &clean,
                            query_sig: 0x11_11_11_11,
                            cost: 10,
                            branch_tag: 200,
                            masked: true,
                        }),
                        None,
                        None,
                        None,
                    ],
                    required_mask: 0,
                    telemetry: &tel,
                    hop_budget: &mut b_mask,
                    now_unix_sec: origin.saturating_add_sec(15),
                },
                None,
            )
            .expect("all-masked");
        assert_eq!(masked_out.lifecycle, TxLifecycleState::Disabled);
        assert_eq!(rt.public_ingress_ring().total_recorded(), 2);

        let mut fault_in = clean;
        fault_in.external_fault = true;
        let mut b_req = StepBudget::new(5);
        let req_abort = rt
            .step_shadow_public(
                ShadowStepRequest {
                    branches: [
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(0),
                            base_input: &fault_in,
                            query_sig: 0x11_11_11_11,
                            cost: 10,
                            branch_tag: 300,
                            masked: false,
                        }),
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(1),
                            base_input: &clean,
                            query_sig: 0x22_22_22_22,
                            cost: 5,
                            branch_tag: 301,
                            masked: false,
                        }),
                        None,
                        None,
                    ],
                    required_mask: 0b0001,
                    telemetry: &tel,
                    hop_budget: &mut b_req,
                    now_unix_sec: origin.saturating_add_sec(20),
                },
                None,
            )
            .expect("required abort");
        assert_eq!(req_abort.lifecycle, TxLifecycleState::Disabled);
        assert_eq!(req_abort.verdict.status(), ShadowStatus::Undefined);
        assert_eq!(rt.public_ingress_ring().total_recorded(), 3);
        assert_eq!(rt.public_ingress_ring().shadow_ring().total_recorded(), 3);

        // 5. Under BroadcastProfile lock: public shadow continues recording cleanly; confined denied.
        let _profile = rt.lock_broadcast_profile();
        let mut b_lock = StepBudget::new(4);
        assert!(matches!(
            rt.step_shadow_confined(
                ShadowStepRequest {
                    branches: [
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(2),
                            base_input: &clean,
                            query_sig: 0x33_33_33_33,
                            cost: 10,
                            branch_tag: 400,
                            masked: false,
                        }),
                        None,
                        None,
                        None,
                    ],
                    required_mask: 0,
                    telemetry: &tel,
                    hop_budget: &mut b_lock,
                    now_unix_sec: origin.saturating_add_sec(25),
                },
                None,
            ),
            Err(RuntimeError::BroadcastLockoutActive(SpaceId(2)))
        ));
        assert_eq!(rt.public_ingress_ring().total_recorded(), 3);

        let after_lock = rt
            .step_shadow_public(
                ShadowStepRequest {
                    branches: [
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(0),
                            base_input: &clean,
                            query_sig: 0x11_11_11_11,
                            cost: 10,
                            branch_tag: 500,
                            masked: false,
                        }),
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(1),
                            base_input: &clean,
                            query_sig: 0x22_22_22_22,
                            cost: 5,
                            branch_tag: 501,
                            masked: false,
                        }),
                        None,
                        None,
                    ],
                    required_mask: 0,
                    telemetry: &tel,
                    hop_budget: &mut b_lock,
                    now_unix_sec: origin.saturating_add_sec(30),
                },
                None,
            )
            .expect("public shadow after broadcast lock");
        assert_eq!(after_lock.lifecycle, TxLifecycleState::Active);
        assert_eq!(rt.public_ingress_ring().total_recorded(), 4);
        assert_eq!(rt.public_ingress_ring().shadow_ring().total_recorded(), 4);
    }
}
