// name: substrate/interpretation/runtime/src/turn_tx.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Internal transactional state, rollback snapshots, and taint-collection helpers for
//! [`crate::DomainRuntime::step_domain`].

use liminika_core::{PendingMap, TraceBank};
use liminika_kernel::{
    KernelDecision, KernelInput, LANE_FLAG_EGRESS_PATH, SpaceTopology, StepBudget,
};
use liminika_liminal::{
    AgeEpochs, BoundaryPulse, CLEARANCE_CODE_OBSERVED, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR,
    LogicalEpoch, MAX_PORTS, POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET,
    POLICY_TAG_UNTRUSTED_IN, PULSE_FLAG_FAULT, PULSE_FLAG_OBSERVED, PULSE_FLAG_POLICY_VETO,
    PULSE_FLAG_TIMELESS_DOMAIN, PolicyTag, PortObservation, Q7_MAX, Q7_UNIT, RESTRICT_LOCAL_ONLY,
    RESTRICT_NO_EGRESS, RESTRICT_UPWARD_TAINT_MASK, ScopeFrame, TemporalKind, pack_pulse_state,
    propagate_upward, restrict_blocks_egress,
};

use crate::clock::{AbsenceClockMode, HostPhysicalClock, WallClockSec};
use crate::domain_map::{PulseVisibility, TelemetryScope, is_space_public_eligible};
use crate::observer_index::{ObserverIndex, SpaceEpochHeader};
use crate::overlay::{OverlayError, OverlaySpawnRequest};
use crate::pager::{
    ExecutorSlotHook, PageManager, PagerError, ResidencyTrace, SpaceRollbackRestore,
    UnfoldedChildOutcome,
};
use crate::runtime::{
    DomainRuntime, DomainRuntimeError, DomainStepOutcome, DomainStepRequest, ProbeStepReport,
    SimulationProbe,
};
use crate::state_store::{DormantSpaceState, HOST_PENDING_CAP, HOST_TRACE_CAP, MAX_ABSENCE_TICKS};
use crate::telemetry::HostTelemetrySource;
use crate::topology_graph::{SpaceId, SpaceNode};

pub(crate) struct PendingTelemetryUpdate {
    pub(crate) space_id: SpaceId,
    pub(crate) subtree_root: SpaceId,
    pub(crate) temporal_kind: TemporalKind,
    pub(crate) pulse: BoundaryPulse,
    pub(crate) macro_spread_q7: u8,
    pub(crate) visibility: PulseVisibility,
    pub(crate) policy_tag: PolicyTag,
    pub(crate) restrict_mask: u8,
}

pub(crate) struct SpaceRollbackSnapshot {
    pub(crate) space_id: SpaceId,
    pub(crate) prev_state: DormantSpaceState,
    pub(crate) prev_pulse: BoundaryPulse,
    pub(crate) prev_step_count: u32,
    pub(crate) prev_dirty: bool,
    pub(crate) prev_header: SpaceEpochHeader,
    pub(crate) prev_macro_epoch: LogicalEpoch,
    pub(crate) was_resident_before_turn: bool,
}

pub(crate) struct DomainStepCtx<'a, 'h> {
    pub(crate) base_input: &'a KernelInput,
    pub(crate) query_sig: u32,
    pub(crate) telemetry: &'a dyn HostTelemetrySource,
    pub(crate) hop_budget: &'a mut StepBudget,
    pub(crate) now_unix_sec: WallClockSec,
    pub(crate) turn_macro_epoch: LogicalEpoch,
    pub(crate) turn_input_confidential: bool,
    pub(crate) pending_parent_epochs: Vec<(SpaceId, LogicalEpoch)>,
    pub(crate) protected_spaces: Vec<SpaceId>,
    pub(crate) uncommitted_spaces: Vec<SpaceId>,
    pub(crate) newly_loaded_spaces: Vec<SpaceId>,
    pub(crate) unfolded: Vec<UnfoldedChildOutcome>,
    pub(crate) dormant_skipped: usize,
    pub(crate) trace: ResidencyTrace,
    pub(crate) pending_telemetry: Vec<PendingTelemetryUpdate>,
    pub(crate) rollback_log: Vec<SpaceRollbackSnapshot>,
    pub(crate) hydrated_headers: Vec<(SpaceId, SpaceEpochHeader, LogicalEpoch)>,
    pub(crate) hydrated_pulses: Vec<(SpaceId, BoundaryPulse, u32, bool)>,
    pub(crate) hook: Option<&'h mut dyn ExecutorSlotHook>,
}

pub(crate) struct SingleSpaceExec {
    pub(crate) decision: KernelDecision,
    pub(crate) macro_spread_q7: u8,
    pub(crate) absence_ticks: u32,
    pub(crate) timeless_links_consulted: usize,
    pub(crate) pending_matches: usize,
    pub(crate) trace_deposited: bool,
}

/// Atomically rolls back all partially executed child/sibling mutations and speculative epoch/pulse
/// hydrations after a failed [`crate::DomainRuntime::step_domain`] turn (`INV-11`).
pub(crate) fn rollback_domain_turn(
    physical_clock: &mut HostPhysicalClock,
    prev_clock: HostPhysicalClock,
    observer_index: &mut ObserverIndex,
    pager: &mut PageManager,
    ctx: DomainStepCtx<'_, '_>,
) {
    *physical_clock = prev_clock;
    for snap in ctx.rollback_log.into_iter().rev() {
        observer_index.restore_exact(snap.space_id, snap.prev_header, snap.prev_macro_epoch);
        pager.rollback_space_execution(
            SpaceRollbackRestore {
                id: snap.space_id,
                prev_state: snap.prev_state,
                prev_pulse: snap.prev_pulse,
                prev_step_count: snap.prev_step_count,
                prev_dirty: snap.prev_dirty,
                was_resident_before_turn: snap.was_resident_before_turn,
            },
            &ctx.newly_loaded_spaces,
        );
    }
    for (space_id, prev_pulse, prev_step_count, prev_dirty) in ctx.hydrated_pulses.into_iter().rev()
    {
        pager
            .dynamic_mut()
            .restore_entry(space_id, prev_pulse, prev_step_count, prev_dirty);
    }
    for (space_id, prev_header, prev_macro_epoch) in ctx.hydrated_headers.into_iter().rev() {
        observer_index.restore_exact(space_id, prev_header, prev_macro_epoch);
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
            pulse.domain_tag = node.domain_tag;
            pulse.state_code = pack_pulse_state(LACUNA_CODE_INTERIOR, CLEARANCE_CODE_OBSERVED);
            pulse.confidence_q7 = Q7_UNIT;
            pulse.active_tag_mask = node.transitive_tags.raw();
            pulse.taint_restrict_mask = node.transitive_restrict & RESTRICT_UPWARD_TAINT_MASK;
            pulse.pulse_flags = PULSE_FLAG_TIMELESS_DOMAIN | PULSE_FLAG_OBSERVED;
            Some((id, pulse))
        })
        .collect();
    for (id, pulse) in anchors {
        pager.dynamic_mut().seed_dormant_pulse(id, pulse);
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

pub(crate) fn build_probe_kernel_input(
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

pub(crate) fn summarize_probe_outcome(
    focus_id: SpaceId,
    node: &SpaceNode,
    topo: &SpaceTopology,
    outcome: &DomainStepOutcome,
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

impl DomainRuntime {
    /// Non-mutating preview of `id`'s surviving `TraceBank` and `PendingMap` after applying the
    /// exact absence catch-up and active-turn decay ticks that `step_domain` will execute at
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
    ) -> Option<(TraceBank<HOST_TRACE_CAP>, PendingMap<HOST_PENDING_CAP>)> {
        let node = self.pager.graph().node(id)?;
        if scope == TelemetryScope::PublicOnly
            && !is_space_public_eligible(
                node.is_local_only,
                node.transitive_tags,
                node.transitive_restrict,
            )
        {
            return None;
        }
        let persisted_fallback;
        let res = match self.pager.resident_state(id) {
            Some(r) => r,
            None => {
                persisted_fallback = self.pager.peek_persisted_state(id).ok().flatten()?;
                &persisted_fallback
            }
        };
        if scope == TelemetryScope::PublicOnly && res.has_confidential_markers() {
            return None;
        }
        let cold = self.pager.cold_spec(id)?;
        let mut trace_bank = res.trace_bank;
        let mut pending_map = res.pending_map;
        if node.temporal_kind == TemporalKind::Temporal
            && res.meta.logical_epoch_id != LogicalEpoch::ZERO
        {
            let parent_epoch = node.parent.map(|p| {
                let ep = self.observer_index.local_epoch(p, scope);
                if ep != LogicalEpoch::ZERO {
                    ep
                } else if let Some(p_res) = self.pager.resident_state(p)
                    && p_res.meta.logical_epoch_id != LogicalEpoch::ZERO
                {
                    p_res.meta.logical_epoch_id
                } else if let Ok(Some(persisted)) = self.pager.peek_persisted_state(p) {
                    persisted.meta.logical_epoch_id
                } else {
                    LogicalEpoch::ZERO
                }
            });
            let parent_delta = if self.observer_index.local_epoch(id, scope) != LogicalEpoch::ZERO {
                self.observer_index.parent_delta_preview(id, parent_epoch)
            } else {
                parent_epoch.map_or(0, |pe| pe.elapsed_since(res.meta.last_seen_parent_epoch))
            };
            let absence_ticks = if cold.absence_mode.is_disabled() {
                0
            } else {
                match cold.absence_mode {
                    AbsenceClockMode::HostPhysicalSec(_) => cold.absence_mode.physical_sec_ticks(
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
                let _ = pending_map.tick_decay(cold.residual.decay_shift);
            }
        }
        Some((trace_bank, pending_map))
    }

    /// Executes a bounded, topology-aware simulation probe against `probe.focus_id` using the live
    /// [`Self::step_domain`] pipeline (`0` mock logic).
    ///
    /// # Errors
    /// Returns [`DomainRuntimeError`] if `probe.focus_id` is unknown or stepping fails.
    pub fn step_probe(
        &mut self,
        probe: &SimulationProbe,
        telemetry: &dyn HostTelemetrySource,
    ) -> Result<ProbeStepReport, DomainRuntimeError> {
        let node = *self
            .pager
            .graph()
            .node(probe.focus_id)
            .ok_or(DomainRuntimeError::Pager(PagerError::UnknownSpace(
                probe.focus_id,
            )))?;
        let topo = *self
            .pager
            .graph()
            .validated_topology_owned(probe.focus_id)
            .ok_or(DomainRuntimeError::Pager(PagerError::UnknownSpace(
                probe.focus_id,
            )))?
            .inner();
        let (input, eff_sig, write_mask, egress_port_mask) =
            build_probe_kernel_input(probe, &node, &topo);

        let mut hop_budget = StepBudget::new(probe.hop_budget.clamp(1, 16));
        let outcome = self.step_domain(
            DomainStepRequest {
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
            &topo,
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
        telemetry: &dyn HostTelemetrySource,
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

    pub(crate) fn resolve_temporal_local_epoch(
        &mut self,
        id: SpaceId,
        ctx: &mut DomainStepCtx<'_, '_>,
    ) -> Result<LogicalEpoch, DomainRuntimeError> {
        let cur = self
            .observer_index
            .local_epoch(id, TelemetryScope::LocalInclusive);
        if cur != LogicalEpoch::ZERO {
            return Ok(cur);
        }
        if let Some(res) = self.pager.resident_state(id) {
            let meta = res.meta;
            if meta.logical_epoch_id != LogicalEpoch::ZERO {
                let prev_hdr = self
                    .observer_index
                    .header(id, TelemetryScope::LocalInclusive)
                    .copied()
                    .unwrap_or_default();
                let prev_macro = self
                    .observer_index
                    .last_active_macro_epoch(id, TelemetryScope::LocalInclusive);
                ctx.hydrated_headers.push((id, prev_hdr, prev_macro));
                let _ = self.observer_index.restore_epoch_header(
                    id,
                    meta.logical_epoch_id,
                    meta.last_seen_parent_epoch,
                    meta.phase_window_bits,
                );
                return Ok(meta.logical_epoch_id);
            }
        }
        if let Some(persisted) = self.pager.peek_persisted_state(id)? {
            let meta = persisted.meta;
            let prev_hdr = self
                .observer_index
                .header(id, TelemetryScope::LocalInclusive)
                .copied()
                .unwrap_or_default();
            let prev_macro = self
                .observer_index
                .last_active_macro_epoch(id, TelemetryScope::LocalInclusive);
            ctx.hydrated_headers.push((id, prev_hdr, prev_macro));
            let _ = self.observer_index.restore_epoch_header(
                id,
                meta.logical_epoch_id,
                meta.last_seen_parent_epoch,
                meta.phase_window_bits,
            );
            if meta.last_pulse.epoch_id != LogicalEpoch::ZERO {
                let prev_pulse = self
                    .pager
                    .dynamic()
                    .pulse(id)
                    .copied()
                    .unwrap_or_else(BoundaryPulse::zeroed);
                let prev_step = self.pager.dynamic().step_count(id);
                let prev_dirty = self.pager.dynamic().is_dirty(id);
                ctx.hydrated_pulses
                    .push((id, prev_pulse, prev_step, prev_dirty));
                self.pager
                    .dynamic_mut()
                    .seed_dormant_pulse(id, meta.last_pulse);
            }
            return Ok(meta.logical_epoch_id);
        }
        Ok(LogicalEpoch::ZERO)
    }
}
