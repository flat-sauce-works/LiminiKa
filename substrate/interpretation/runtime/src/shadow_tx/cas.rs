// name: substrate/interpretation/runtime/src/shadow_tx/cas.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Core two-phase Tree-Borrows CAS execution engine (`Reserved -> Active | Disabled`) for
//! [`crate::Runtime::step_space`] (`0 unsafe`, `0 float`, `0 std::fs`, WASM-compatible).

use std::collections::BTreeMap;

use liminika_codec::{
    ShadowTraceRecord, TRACE_FLAG_CUTOFF, TRACE_FLAG_EGRESS_BLOCKED, TRACE_FLAG_FAULT_ISOLATED,
    TRACE_FLAG_REQUIRED_PARENT_UNAVAILABLE, TRACE_NO_SLOT, TraceChannel, TraceProvenanceStatus,
};
use liminika_core::TraceDeposit;
use liminika_kernel::{
    ContactLens, CrossKindTension, JunctionPolicy, KernelInput, KernelPolicy, KernelState,
    StepBudget, step_kernel_validated,
};
use liminika_liminal::{
    AgeEpochs, BoundaryPulse, LACUNA_CODE_UNDEFINED, Lacuna, LogicalEpoch, MAX_PORTS,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PORT_OBS_FLAG_TIMELESS_SOURCE,
    PULSE_FLAG_CLOCK_DRIFT, PULSE_FLAG_CROSS_KIND_TENSION, PULSE_FLAG_EXTERIOR_ALERT,
    PULSE_FLAG_NOMINAL_RETURN, PULSE_FLAG_OBSERVED, PULSE_FLAG_POLICY_VETO, PolicyTag,
    PortObservation, Q7_MAX, Q15_UNIT, ShadowStatus, TENSION_KIND_CLOCK_DRIFT, TemporalKind,
    TensionKind, propagate_upward, restrict_blocks_egress,
};

use crate::clock::WallClockSec;
use crate::frame_boundary::FaultIsolationRecord;
use crate::observer_index::{
    ObserverIndex, PHASE_WINDOW_BITS, SpaceEpochHeader, is_deviation_pulse,
};
use crate::pager::{
    ExecutorSlotHook, MIN_SIG_BAND_MATCHES, PageManager, PagerError, ResidencyPartition,
    UnfoldedChildOutcome, count_matching_bands,
};
use crate::runtime::{Runtime, RuntimeError, StepOutcome, StepRequest};
use crate::state_store::{
    DormantSpaceState, MAX_ABSENCE_TICKS, PersistenceMode, STATE_META_FLAG_EVER_CONFIDENTIAL,
    STATE_META_FLAG_LOCAL_ONLY,
};
use crate::telemetry::AxisTelemetrySource;
use crate::telemetry_map::{
    MapTelemetryIndex, PulseVisibility, TelemetryPulseUpdate, TelemetryScope,
    is_pulse_public_eligible, is_space_public_eligible,
};
use crate::topology_graph::{ExecutorSlotId, SpaceId};

use super::arena::{
    CasPrecondition, PendingTelemetryUpdate, ReservedTurnInit, SingleSpaceExec, StagedActivation,
    StagedEviction, StagedPulseUpdate, StagedSpaceEntry, StagedTurnDelta,
};
use super::inline_list::{InlineList, STEP_OUTCOME_INLINE_CAP};

/// Borrowed immutable per-turn staging parameters keeping recursive helpers concise (`<= 5` args).
pub(super) struct StageTurnParams<'a> {
    pub(super) base_input: &'a KernelInput,
    pub(super) query_sig: u32,
    pub(super) telemetry: &'a dyn AxisTelemetrySource,
    pub(super) now_unix_sec: WallClockSec,
    pub(super) turn_input_confidential: bool,
}

/// Strictly read-only borrow of live [`Runtime`] state used throughout the `Reserved`
/// speculative staging phase (enforcing zero live mutation at compile time).
pub(crate) struct ReadOnlyRuntimeView<'a> {
    pub(crate) pager: &'a PageManager,
    pub(crate) observer_index: &'a ObserverIndex,
    pub(crate) telemetry_index: &'a MapTelemetryIndex,
    pub(crate) fault_isolated: &'a BTreeMap<SpaceId, FaultIsolationRecord>,
    pub(crate) macro_epoch: LogicalEpoch,
    pub(crate) broadcast_locked: bool,
}

impl ReadOnlyRuntimeView<'_> {
    #[inline]
    fn capture_precondition(&self, focus_id: SpaceId) -> CasPrecondition {
        CasPrecondition {
            public_base_crc32: self.pager.graph().public_base_crc32(),
            macro_epoch: self.macro_epoch,
            broadcast_locked: self.broadcast_locked,
            focus_space_epoch: self
                .observer_index
                .local_epoch(focus_id, TelemetryScope::LocalInclusive),
        }
    }

    #[inline]
    pub(super) fn check_required_parents(
        &self,
        space_id: SpaceId,
        delta: &StagedTurnDelta,
    ) -> Result<(), RuntimeError> {
        let req_mask = self.pager.graph().required_parent_mask(space_id);
        if req_mask == 0 {
            return Ok(());
        }
        let parents = self.pager.graph().parents(space_id);
        for (i, &parent_id) in parents.iter().enumerate() {
            if ((req_mask >> i) & 1) == 0 {
                continue;
            }
            if self.fault_isolated.contains_key(&parent_id) {
                return Err(RuntimeError::RequiredParentUnavailable {
                    space_id,
                    parent_id,
                });
            }
            let pulse = self.lookup_pulse(delta, parent_id);
            if pulse.is_fault() || matches!(pulse.lacuna(), liminika_liminal::Lacuna::Undefined) {
                return Err(RuntimeError::RequiredParentUnavailable {
                    space_id,
                    parent_id,
                });
            }
        }
        Ok(())
    }

    #[inline]
    fn lookup_pulse(&self, delta: &StagedTurnDelta, id: SpaceId) -> BoundaryPulse {
        if let Some(p) = delta.lookup_staged_pulse(id) {
            return p;
        }
        self.pager
            .dynamic()
            .pulse(id)
            .copied()
            .unwrap_or_else(BoundaryPulse::zeroed)
    }

    #[inline]
    fn lookup_header_and_macro(
        &self,
        delta: &StagedTurnDelta,
        id: SpaceId,
    ) -> (SpaceEpochHeader, LogicalEpoch) {
        if let Some(upd) = delta.lookup_staged_header(id) {
            return (upd.header, upd.last_active_macro_epoch);
        }
        let hdr = self
            .observer_index
            .header(id, TelemetryScope::LocalInclusive)
            .copied()
            .unwrap_or_default();
        let macro_ep = self
            .observer_index
            .last_active_macro_epoch(id, TelemetryScope::LocalInclusive);
        (hdr, macro_ep)
    }

    #[inline]
    fn parent_delta_preview_staged(
        &self,
        delta: &StagedTurnDelta,
        space_id: SpaceId,
        parent_epoch: Option<LogicalEpoch>,
    ) -> u32 {
        let Some(pe) = parent_epoch else {
            return 0;
        };
        let (hdr, _) = self.lookup_header_and_macro(delta, space_id);
        if hdr.is_unstepped() {
            0
        } else {
            pe.elapsed_since(hdr.last_seen_parent_epoch)
        }
    }

    fn resolve_temporal_local_epoch_staged(
        &self,
        id: SpaceId,
        delta: &mut StagedTurnDelta,
    ) -> Result<LogicalEpoch, RuntimeError> {
        let (cur_hdr, cur_macro) = self.lookup_header_and_macro(delta, id);
        if cur_hdr.local_epoch != LogicalEpoch::ZERO {
            return Ok(cur_hdr.local_epoch);
        }
        if let Some(staged_idx) = delta.find_active_staged_space(id)
            && let Some(entry) = delta.space_at(staged_idx)
            && entry.state.meta.logical_epoch_id != LogicalEpoch::ZERO
        {
            let meta = entry.state.meta;
            let mut next_hdr = cur_hdr;
            next_hdr.local_epoch = meta.logical_epoch_id;
            next_hdr.last_seen_parent_epoch = meta.last_seen_parent_epochs[0];
            next_hdr.phase_window_bits = meta.phase_window_bits;
            delta.upsert_staged_header(id, next_hdr, cur_macro);
            return Ok(meta.logical_epoch_id);
        }
        if let Some(res) = self.pager.resident_state(id) {
            let meta = res.meta;
            if meta.logical_epoch_id != LogicalEpoch::ZERO {
                let mut next_hdr = cur_hdr;
                next_hdr.local_epoch = meta.logical_epoch_id;
                next_hdr.last_seen_parent_epoch = meta.last_seen_parent_epochs[0];
                next_hdr.phase_window_bits = meta.phase_window_bits;
                delta.upsert_staged_header(id, next_hdr, cur_macro);
                return Ok(meta.logical_epoch_id);
            }
        }
        if let Some(persisted) = self.pager.peek_persisted_state(id)? {
            let meta = persisted.meta;
            let mut next_hdr = cur_hdr;
            next_hdr.local_epoch = meta.logical_epoch_id;
            next_hdr.last_seen_parent_epoch = meta.last_seen_parent_epochs[0];
            next_hdr.phase_window_bits = meta.phase_window_bits;
            delta.upsert_staged_header(id, next_hdr, cur_macro);
            if meta.last_pulse.epoch_id != LogicalEpoch::ZERO {
                delta.staged_pulses.push(StagedPulseUpdate {
                    space_id: id,
                    pulse: meta.last_pulse,
                    is_step_record: false,
                });
            }
            return Ok(meta.logical_epoch_id);
        }
        Ok(LogicalEpoch::ZERO)
    }

    /// Simulates LRU eviction & resident hydration purely inside `delta` with zero live mutation.
    fn stage_ensure_resident(
        &self,
        id: SpaceId,
        now_unix_sec: WallClockSec,
        delta: &mut StagedTurnDelta,
    ) -> Result<(usize, bool), RuntimeError> {
        let partition = self.pager.partition_for(id);
        let exec_slot = self.pager.graph().node(id).and_then(|n| n.executor_slot);

        // 1. Check whether `id` is already actively staged in this turn.
        if let Some(staged_idx) = delta.find_active_staged_space(id) {
            let next_tick = next_sim_clock(partition, delta);
            if let Some(entry) = delta.space_at_mut(staged_idx) {
                entry.lru_tick = next_tick;
            }
            if let Some(slot) = exec_slot {
                delta
                    .staged_activations
                    .push(StagedActivation { space_id: id, slot });
                delta.activated_slots.push(slot);
            }
            return Ok((staged_idx, false));
        }

        // 2. Check whether `id` is currently resident in live `PageManager` and NOT evicted earlier
        //    during this same turn.
        let evicted_from_live_earlier = is_evicted_in_delta(delta, id);
        if !evicted_from_live_earlier && let Some(live_state) = self.pager.resident_state(id) {
            let next_tick = next_sim_clock(partition, delta);
            let idx = delta.push_space(StagedSpaceEntry {
                space_id: id,
                partition,
                state: live_state.clone(),
                lru_tick: next_tick,
                was_resident_before_turn: true,
                evicted_mid_turn: false,
                executed_in_turn: false,
            });
            if let Some(slot) = exec_slot {
                delta
                    .staged_activations
                    .push(StagedActivation { space_id: id, slot });
                delta.activated_slots.push(slot);
            }
            return Ok((idx, false));
        }

        // 3. Cold miss (or re-load after same-turn eviction under tight `lru_capacity == 1`).
        let (state, dormant_seed_pulse, loaded_from_store) = if evicted_from_live_earlier
            && self.pager.store().mode() == PersistenceMode::Persistent
        {
            if let Some(reloaded) = lookup_same_turn_evicted_state(self.pager, delta, id) {
                let pulse = reloaded.meta.last_pulse;
                (reloaded, Some(pulse), true)
            } else {
                self.pager.load_or_init_space_readonly(id, now_unix_sec)?
            }
        } else {
            self.pager.load_or_init_space_readonly(id, now_unix_sec)?
        };

        // 4. Simulate LRU eviction if simulated partition occupancy >= `lru_capacity`.
        let sim_len = simulated_partition_count(self.pager, delta, partition);
        if sim_len >= self.pager.lru_capacity()
            && let Some((victim_id, victim_from_staged_idx)) =
                select_simulated_victim(self.pager, delta, partition)
        {
            let victim_is_uncommitted = delta.uncommitted_spaces.as_slice().contains(&victim_id);
            let victim_has_state_rel = self
                .pager
                .graph()
                .locator(victim_id)
                .is_some_and(|loc| loc.state_rel.is_some());
            let victim_exec_slot = self
                .pager
                .graph()
                .node(victim_id)
                .and_then(|n| n.executor_slot);

            let (flush_prior_committed, uncommitted_state) = if victim_is_uncommitted {
                let mut moved_state = None;
                if let Some(s_idx) = victim_from_staged_idx
                    && let Some(entry) = delta.space_at_mut(s_idx)
                {
                    entry.evicted_mid_turn = true;
                    moved_state = Some(entry.state.clone());
                }
                (false, moved_state)
            } else {
                if let Some(s_idx) = victim_from_staged_idx
                    && let Some(entry) = delta.space_at_mut(s_idx)
                {
                    entry.evicted_mid_turn = true;
                }
                let dirty_live = self.pager.dynamic().is_dirty(victim_id);
                let flush_prior = self.pager.store().mode() == PersistenceMode::Persistent
                    && dirty_live
                    && victim_has_state_rel;
                (flush_prior, None)
            };

            delta.push_eviction(StagedEviction {
                victim_id,
                partition,
                exec_slot: victim_exec_slot,
                flush_prior_committed,
                uncommitted_state,
            });
            delta.eviction_count += 1;
            delta.evicted_spaces.push(victim_id);
            if let Some(v_slot) = victim_exec_slot {
                delta.evicted_slots.push(v_slot);
            }
        }

        if let Some(pulse) = dormant_seed_pulse {
            delta.staged_pulses.push(StagedPulseUpdate {
                space_id: id,
                pulse,
                is_step_record: false,
            });
        }
        let next_tick = next_sim_clock(partition, delta);
        let new_idx = delta.push_space(StagedSpaceEntry {
            space_id: id,
            partition,
            state,
            lru_tick: next_tick,
            was_resident_before_turn: false,
            evicted_mid_turn: false,
            executed_in_turn: false,
        });
        if let Some(slot) = exec_slot {
            delta
                .staged_activations
                .push(StagedActivation { space_id: id, slot });
            delta.activated_slots.push(slot);
        }
        Ok((new_idx, loaded_from_store))
    }

    pub(super) fn stage_space_recursive(
        &self,
        space_id: SpaceId,
        depth: u8,
        params: &StageTurnParams<'_>,
        delta: &mut StagedTurnDelta,
    ) -> Result<SingleSpaceExec, RuntimeError> {
        if self.fault_isolated.contains_key(&space_id) {
            return Err(RuntimeError::SpaceFaultIsolated(space_id));
        }
        self.check_required_parents(space_id, delta)?;
        let (self_is_temporal, self_is_local_only) = self
            .pager
            .graph()
            .node(space_id)
            .map_or((false, false), |n| {
                (n.temporal_kind == TemporalKind::Temporal, n.is_local_only)
            });

        // Zero-copy CSR `(child_ids, parent_ports)` slices (0 heap allocs on nominal turns).
        let (children, child_ports) = self.pager.graph().children_with_ports(space_id);
        let mut resonant: InlineList<(SpaceId, u8, u8), STEP_OUTCOME_INLINE_CAP> =
            InlineList::with_fill((SpaceId(0), 0, 0));
        for (&child_id, &parent_port) in children.iter().zip(child_ports.iter()) {
            let Some(child_node) = self.pager.graph().node(child_id) else {
                continue;
            };
            if child_node.temporal_kind == TemporalKind::Timeless {
                delta.dormant_skipped += 1;
                continue;
            }
            if !self_is_local_only && child_node.is_local_only {
                delta.dormant_skipped += 1;
                continue;
            }
            let dormant_sig = self.lookup_pulse(delta, child_id).locality_sig;
            let bands_hint = count_matching_bands(params.query_sig, child_node.locality_sig_hint);
            let bands_pulse = if dormant_sig == 0 {
                0
            } else {
                count_matching_bands(params.query_sig, dormant_sig)
            };
            let best_bands = bands_hint.max(bands_pulse);
            if best_bands >= MIN_SIG_BAND_MATCHES {
                resonant.push((child_id, parent_port, best_bands));
            } else {
                delta.dormant_skipped += 1;
            }
        }

        if resonant.len() >= 2 {
            resonant
                .as_mut_slice()
                .sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        }

        let macro_spread_q7 = if resonant.len() >= 2 {
            let top = u16::from(resonant[0].2).max(1);
            let runner_up = u16::from(resonant[1].2);
            ((runner_up * u16::from(Q7_MAX)) / top).min(u16::from(Q7_MAX)) as u8
        } else {
            0
        };

        let mut parent_input = *params.base_input;
        let max_unfolds = self.pager.max_unfolds_per_parent();
        let mut unfolded_count = 0usize;

        let pushed_parent_epoch = if self_is_temporal && !resonant.is_empty() {
            let cur_parent_ep = self.resolve_temporal_local_epoch_staged(space_id, delta)?;
            delta
                .pending_parent_epochs
                .push((space_id, cur_parent_ep.next()));
            true
        } else {
            false
        };
        let protected_mark = delta.protected_spaces.len();
        delta.protected_spaces.push(space_id);

        let unfold_res: Result<(), RuntimeError> = (|| {
            for &(child_id, parent_port, _bands) in resonant.as_slice() {
                // Diamond DAG deduplication: if a shared multi-parent child already executed
                // during this turn under a sibling parent, reuse its staged pulse without
                // re-stepping or double-advancing its epoch.
                let already_stepped = delta
                    .find_active_staged_space(child_id)
                    .and_then(|idx| delta.space_at(idx))
                    .is_some_and(|e| e.executed_in_turn);
                if already_stepped {
                    let child_pulse = self.lookup_pulse(delta, child_id);
                    let emitted_tags = self
                        .pager
                        .graph()
                        .node(child_id)
                        .map_or(PolicyTag::NONE, |n| n.transitive_tags)
                        .union(PolicyTag::new(child_pulse.active_tag_mask));
                    let folded_obs = PortObservation::from_cross_space_pulse(
                        &child_pulse,
                        emitted_tags,
                        AgeEpochs::ZERO,
                    );
                    let port_idx = parent_port as usize;
                    if port_idx < MAX_PORTS {
                        parent_input.observations[port_idx] = folded_obs;
                        parent_input.scope.read_mask |= 1u16 << port_idx;
                    }
                    continue;
                }
                if unfolded_count >= max_unfolds || !delta.staged_budget.try_consume() {
                    delta.dormant_skipped += 1;
                    continue;
                }
                let next_depth = depth.saturating_add(1);
                let insert_pos = delta.unfolded.len();
                let child_exec = self.stage_space_recursive(child_id, next_depth, params, delta)?;
                delta.protected_spaces.push(child_id);
                unfolded_count += 1;

                let child_pulse = child_exec.decision.pulse;
                let child_internal_lacuna = child_pulse.lacuna();
                let emitted_tags = self
                    .pager
                    .graph()
                    .node(child_id)
                    .map_or(PolicyTag::NONE, |n| n.transitive_tags)
                    .union(PolicyTag::new(child_pulse.active_tag_mask));

                let folded_obs = PortObservation::from_cross_space_pulse(
                    &child_pulse,
                    emitted_tags,
                    AgeEpochs::ZERO,
                );
                let port_idx = parent_port as usize;
                if port_idx < MAX_PORTS {
                    parent_input.observations[port_idx] = folded_obs;
                    parent_input.scope.read_mask |= 1u16 << port_idx;
                }

                delta.unfolded.insert(
                    insert_pos,
                    UnfoldedChildOutcome {
                        child_id,
                        parent_port,
                        hop_depth: next_depth,
                        child_internal_lacuna,
                        folded_observation: folded_obs,
                        child_pulse,
                    },
                );
            }
            Ok(())
        })();

        delta.protected_spaces.truncate(protected_mark);
        if pushed_parent_epoch {
            let _ = delta.pending_parent_epochs.pop();
        }
        unfold_res?;

        self.stage_single_space(space_id, &parent_input, macro_spread_q7, params, delta)
    }

    fn stage_single_space(
        &self,
        id: SpaceId,
        input: &KernelInput,
        macro_spread_q7: u8,
        params: &StageTurnParams<'_>,
        delta: &mut StagedTurnDelta,
    ) -> Result<SingleSpaceExec, RuntimeError> {
        let (staged_idx, loaded_from_store) =
            self.stage_ensure_resident(id, params.now_unix_sec, delta)?;

        if loaded_from_store {
            let meta = delta
                .space_at(staged_idx)
                .ok_or(PagerError::UnknownSpace(id))?
                .state
                .meta;
            let (mut hdr, cur_macro) = self.lookup_header_and_macro(delta, id);
            hdr.local_epoch = meta.logical_epoch_id;
            hdr.last_seen_parent_epoch = meta.last_seen_parent_epochs[0];
            hdr.phase_window_bits = meta.phase_window_bits;
            delta.upsert_staged_header(id, hdr, cur_macro);
        }

        let node = *self
            .pager
            .graph()
            .node(id)
            .ok_or(PagerError::UnknownSpace(id))?;
        let validated_topology = self
            .pager
            .graph()
            .validated_topology_owned(id)
            .ok_or(PagerError::UnknownSpace(id))?;
        let topology = *validated_topology.inner();
        let cold = self
            .pager
            .cold_spec(id)
            .ok_or(PagerError::UnknownSpace(id))?;

        let (parent_epoch, parent_in_flight) = match self.pager.graph().parents(id).first().copied()
        {
            Some(p) => {
                if let Some(&(_, target_ep)) = delta
                    .pending_parent_epochs
                    .as_slice()
                    .iter()
                    .rev()
                    .find(|&&(pid, _)| pid == p)
                {
                    (Some(target_ep), true)
                } else {
                    (
                        Some(self.resolve_temporal_local_epoch_staged(p, delta)?),
                        false,
                    )
                }
            }
            None => (None, false),
        };
        let parent_delta_preview = self.parent_delta_preview_staged(delta, id, parent_epoch);
        let absent_parent_delta = if parent_in_flight {
            parent_delta_preview.saturating_sub(1)
        } else {
            parent_delta_preview
        };

        delta.uncommitted_spaces.push(id);

        let is_unstepped = delta
            .space_at(staged_idx)
            .ok_or(PagerError::UnknownSpace(id))?
            .state
            .meta
            .logical_epoch_id
            == LogicalEpoch::ZERO;

        let absence_ticks = if node.temporal_kind == TemporalKind::Timeless {
            0
        } else {
            delta
                .space_at_mut(staged_idx)
                .ok_or(PagerError::UnknownSpace(id))?
                .state
                .apply_absence_for_mode(
                    cold.absence_mode,
                    params.now_unix_sec,
                    absent_parent_delta,
                    cold.residual.decay_shift,
                    cold.residual.floor_q7,
                )
        };

        let wall_clock_drift = !is_unstepped
            && node.temporal_kind == TemporalKind::Temporal
            && (absence_ticks >= MAX_ABSENCE_TICKS || parent_delta_preview >= PHASE_WINDOW_BITS);

        let loads = params.telemetry.sample_q15();
        let faults = params.telemetry.faults();
        let summary = {
            let entry = delta
                .space_at_mut(staged_idx)
                .ok_or(PagerError::UnknownSpace(id))?;
            if node.temporal_kind == TemporalKind::Timeless {
                entry.state.bound_bank.summary()
            } else {
                entry.state.bound_bank.observe_all(&loads, &faults)
            }
        };
        let bn_idx = (summary.bottleneck_axis as usize).min(cold.bound_specs.len() - 1);
        let bn_load = loads[bn_idx].min(Q15_UNIT);

        let mut live_input = *input;
        live_input.load_sample_q15 = live_input.load_sample_q15.max(bn_load).min(Q15_UNIT);
        live_input.external_fault = live_input.external_fault || faults[0] || faults[1];

        let view_scope = if node.is_local_only {
            TelemetryScope::LocalInclusive
        } else {
            TelemetryScope::PublicOnly
        };
        let p_limit = (topology.port_count as usize).min(MAX_PORTS);
        for p in 0..p_limit {
            if topology.ports[p].is_topology_view() {
                let view_obs = self
                    .telemetry_index
                    .project_topology_view_observation(id, view_scope);
                live_input.observations[p] = view_obs;
                if view_obs.lacuna().observed() {
                    live_input.scope.read_mask |= 1u16 << p;
                }
            } else if wall_clock_drift
                && topology.ports[p].is_temporal()
                && ((live_input.scope.active_mask() >> p) & 1) != 0
                && live_input.observations[p].lacuna().observed()
            {
                let drift_age = absence_ticks
                    .max(parent_delta_preview)
                    .min(u32::from(u8::MAX)) as u8;
                let existing = live_input.observations[p].age_epochs.raw();
                live_input.observations[p].age_epochs = AgeEpochs::new(existing.max(drift_age));
            }
        }

        let policy = KernelPolicy {
            bound_spec: cold.bound_specs[bn_idx],
            residual: cold.residual,
            contact_lens: ContactLens::open(params.query_sig, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };

        let saved_kernel_state: KernelState = delta
            .space_at(staged_idx)
            .ok_or(PagerError::UnknownSpace(id))?
            .state
            .kernel_state;
        let mut decision = step_kernel_validated(
            validated_topology.as_ref(),
            &policy,
            &mut delta
                .space_at_mut(staged_idx)
                .ok_or(PagerError::UnknownSpace(id))?
                .state
                .kernel_state,
            &live_input,
        );

        let mut timeless_links_consulted = 0usize;
        let is_nominal = (decision.pulse.pulse_flags & PULSE_FLAG_NOMINAL_RETURN) != 0;
        let problem_triggered = !decision.pulse.is_fault()
            && ((!is_nominal
                && ((decision.pulse.pulse_flags
                    & (PULSE_FLAG_EXTERIOR_ALERT
                        | PULSE_FLAG_CROSS_KIND_TENSION
                        | PULSE_FLAG_CLOCK_DRIFT))
                    != 0
                    || decision.pulse.conflict_q7 > 0
                    || decision.tension().kind != TensionKind::None))
                || wall_clock_drift);

        if problem_triggered {
            // Zero-copy CSR cross-link slice (`0` heap allocs).
            let links = self.pager.graph().cross_links(id);
            if !links.is_empty() {
                let mut enriched_input = live_input;
                for &link in links {
                    let Some(target_node) = self.pager.graph().node(link.target).copied() else {
                        continue;
                    };
                    if !node.is_local_only && target_node.is_local_only {
                        continue;
                    }
                    if self.fault_isolated.contains_key(&link.target) {
                        return Err(RuntimeError::SpaceFaultIsolated(link.target));
                    }
                    if !delta.staged_budget.try_consume() {
                        break;
                    }
                    let mut target_pulse = self.lookup_pulse(delta, link.target);
                    if target_node.temporal_kind == TemporalKind::Temporal
                        && target_pulse.epoch_id == LogicalEpoch::ZERO
                        && (target_pulse.pulse_flags & PULSE_FLAG_OBSERVED) == 0
                    {
                        if let Some(persisted) = self.pager.peek_persisted_state(link.target)?
                            && persisted.meta.last_pulse.epoch_id != LogicalEpoch::ZERO
                        {
                            target_pulse = persisted.meta.last_pulse;
                            delta.staged_pulses.push(StagedPulseUpdate {
                                space_id: link.target,
                                pulse: target_pulse,
                                is_step_record: false,
                            });
                        } else {
                            continue;
                        }
                    }
                    let emitted_tags = target_node
                        .transitive_tags
                        .union(PolicyTag::new(target_pulse.active_tag_mask));
                    let mut obs = PortObservation::from_cross_space_pulse(
                        &target_pulse,
                        emitted_tags,
                        AgeEpochs::ZERO,
                    );
                    if target_node.temporal_kind == TemporalKind::Timeless {
                        obs.obs_flags |= PORT_OBS_FLAG_TIMELESS_SOURCE;
                    }
                    let lp = link.local_port as usize;
                    if lp < MAX_PORTS {
                        enriched_input.observations[lp] = obs;
                        enriched_input.scope.read_mask |= 1u16 << lp;
                        timeless_links_consulted += 1;
                    }
                }
                if timeless_links_consulted > 0 {
                    let ks = &mut delta
                        .space_at_mut(staged_idx)
                        .ok_or(PagerError::UnknownSpace(id))?
                        .state
                        .kernel_state;
                    *ks = saved_kernel_state;
                    decision = step_kernel_validated(
                        validated_topology.as_ref(),
                        &policy,
                        ks,
                        &enriched_input,
                    );
                }
            }
        }

        if node.temporal_kind == TemporalKind::Temporal && !decision.pulse.is_fault() {
            decision.pulse.headroom_q7 = decision.pulse.headroom_q7.min(summary.min_headroom_q7);
            decision.pulse.deficit_q7 = decision.pulse.deficit_q7.max(summary.max_deficit_q7);
            if summary.has_ceiling_or_fault() {
                decision.pulse.pulse_flags |= liminika_liminal::PULSE_FLAG_BOUND_CEILING;
                decision.pulse.pulse_flags &= !PULSE_FLAG_NOMINAL_RETURN;
                decision.early_nominal_return = false;
                if decision.pulse.trigger_code == liminika_liminal::PULSE_TRIGGER_NONE {
                    decision.pulse.trigger_code = liminika_liminal::PULSE_TRIGGER_BOUND_CONTRACTED;
                }
            }
        }

        let mut trace_deposited = false;
        if node.temporal_kind == TemporalKind::Temporal {
            let state = &mut delta
                .space_at_mut(staged_idx)
                .ok_or(PagerError::UnknownSpace(id))?
                .state;
            let _ = state.trace_bank.decay_all(cold.residual.decay_shift);

            if !decision.pulse.is_fault()
                && (decision.pulse.pulse_flags & PULSE_FLAG_OBSERVED) != 0
                && decision.pulse.locality_sig != 0
            {
                let dep_amount = decision
                    .pulse
                    .confidence_q7
                    .max(decision.emitted_residual_q7)
                    .min(Q7_MAX);
                if dep_amount > 0 {
                    let dep_req = TraceDeposit {
                        id: decision.pulse.locality_sig,
                        locality_sig: decision.pulse.locality_sig,
                        policy_tag: PolicyTag::new(decision.pulse.active_tag_mask),
                        restrict_mask: decision.pulse.taint_restrict_mask,
                        amount_q7: dep_amount,
                        floor_q7: 0,
                    };
                    if state.trace_bank.deposit(dep_req).is_some() {
                        trace_deposited = true;
                    }
                }
            }
        }

        // Purely stage ObserverIndex header & macro-activity updates.
        let (mut hdr, prev_macro) = self.lookup_header_and_macro(delta, id);
        let next_macro = max_epoch(prev_macro, delta.turn_macro_epoch);
        if node.temporal_kind == TemporalKind::Temporal {
            let parent_delta = advance_header_step(&mut hdr, parent_epoch);
            delta.upsert_staged_header(id, hdr, next_macro);
            decision.pulse.parent_delta_epochs = parent_delta;
            decision.pulse.space_tag = node.space_tag;
            if wall_clock_drift
                && !decision.pulse.is_fault()
                && (decision.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) == 0
            {
                decision.pulse.pulse_flags &= !PULSE_FLAG_NOMINAL_RETURN;
                decision.early_nominal_return = false;
                decision.pulse.pulse_flags |=
                    PULSE_FLAG_CLOCK_DRIFT | PULSE_FLAG_CROSS_KIND_TENSION;
                let drift_mag = absence_ticks
                    .max(parent_delta_preview)
                    .min(u32::from(Q7_MAX)) as u8;
                let cur_kind = decision
                    .pulse
                    .decoded_tension_kind()
                    .unwrap_or(TensionKind::None);
                let lower_than_drift = matches!(
                    cur_kind,
                    TensionKind::None | TensionKind::BranchDivergence | TensionKind::UnobservedGap
                );
                if lower_than_drift {
                    decision.pulse.tension_kind = TENSION_KIND_CLOCK_DRIFT;
                    decision.pulse.tension_q7 = decision.pulse.tension_q7.max(drift_mag.max(1));
                    decision.pulse.tension_port_mask |= decision.pulse.source_port_mask;
                    decision.junctions.cross_kind_tension = CrossKindTension {
                        kind: TensionKind::ClockDrift,
                        magnitude_q7: decision.pulse.tension_q7,
                        port_mask: decision.pulse.tension_port_mask,
                    };
                }
            }

            let mut parent_epochs_snapshot =
                [LogicalEpoch::ZERO; liminika_codec::MAX_LAYER_PARENTS];
            let parents_slice = self.pager.graph().parents(id);
            for (slot, &pid) in parents_slice
                .iter()
                .take(liminika_codec::MAX_LAYER_PARENTS)
                .enumerate()
            {
                parent_epochs_snapshot[slot] = if slot == 0 {
                    hdr.last_seen_parent_epoch
                } else {
                    self.resolve_temporal_local_epoch_staged(pid, delta)?
                };
            }

            let entry = delta
                .space_at_mut(staged_idx)
                .ok_or(PagerError::UnknownSpace(id))?;
            entry.executed_in_turn = true;
            let state = &mut entry.state;
            state.meta.logical_epoch_id = state.kernel_state.epoch_id;
            state.meta.last_active_unix_sec = state
                .meta
                .last_active_unix_sec
                .high_water(params.now_unix_sec);
            for slot in 0..liminika_codec::MAX_LAYER_PARENTS {
                if slot < parents_slice.len() {
                    state.meta.last_seen_parent_epochs[slot] = max_epoch(
                        state.meta.last_seen_parent_epochs[slot],
                        parent_epochs_snapshot[slot],
                    );
                } else {
                    state.meta.last_seen_parent_epochs[slot] = LogicalEpoch::ZERO;
                }
            }
            state.meta.phase_window_bits = hdr.phase_window_bits;
            state.meta.last_pulse = decision.pulse;
            if node.is_local_only {
                state.meta.origin_flags |= STATE_META_FLAG_LOCAL_ONLY;
            }
            if params.turn_input_confidential
                || !is_pulse_public_eligible(&decision.pulse)
                || state.has_confidential_markers()
            {
                state.meta.origin_flags |= STATE_META_FLAG_EVER_CONFIDENTIAL;
            }
        } else {
            delta.upsert_staged_header(id, hdr, next_macro);
            decision.pulse.parent_delta_epochs = 0;
            decision.pulse.space_tag = node.space_tag;
            let entry = delta
                .space_at_mut(staged_idx)
                .ok_or(PagerError::UnknownSpace(id))?;
            entry.executed_in_turn = true;
            let state = &mut entry.state;
            state.meta.last_pulse = decision.pulse;
            if node.is_local_only {
                state.meta.origin_flags |= STATE_META_FLAG_LOCAL_ONLY;
            }
            if params.turn_input_confidential
                || !is_pulse_public_eligible(&decision.pulse)
                || state.has_confidential_markers()
            {
                state.meta.origin_flags |= STATE_META_FLAG_EVER_CONFIDENTIAL;
            }
        }

        delta.staged_pulses.push(StagedPulseUpdate {
            space_id: id,
            pulse: decision.pulse,
            is_step_record: true,
        });
        let (obs_tags, obs_restrict) = collect_active_input_taint(&live_input, p_limit);
        let combined_tags = node.transitive_tags.union(obs_tags);
        let combined_restrict = propagate_upward(node.transitive_restrict, obs_restrict);
        let space_public =
            is_space_public_eligible(node.is_local_only, combined_tags, combined_restrict);
        let visibility = if !params.turn_input_confidential
            && space_public
            && is_pulse_public_eligible(&decision.pulse)
        {
            PulseVisibility::Public
        } else {
            PulseVisibility::LocalOnly
        };
        delta.pending_telemetry.push(PendingTelemetryUpdate {
            space_id: id,
            subtree_root: node.subtree_root,
            temporal_kind: node.temporal_kind,
            pulse: decision.pulse,
            macro_spread_q7,
            visibility,
            policy_tag: combined_tags,
            restrict_mask: combined_restrict,
        });

        Ok(SingleSpaceExec {
            decision,
            macro_spread_q7,
            absence_ticks,
            timeless_links_consulted,
            trace_deposited,
        })
    }
}

#[inline(always)]
const fn max_epoch(a: LogicalEpoch, b: LogicalEpoch) -> LogicalEpoch {
    if a.raw() >= b.raw() { a } else { b }
}

/// Pure staging replica of [`ObserverIndex::record_step`] (`0` live mutations).
#[inline]
fn advance_header_step(h: &mut SpaceEpochHeader, parent_epoch: Option<LogicalEpoch>) -> u32 {
    let Some(pe) = parent_epoch else {
        h.local_epoch = h.local_epoch.next();
        h.phase_window_bits = (h.phase_window_bits << 1) | 1;
        return 0;
    };
    if h.is_unstepped() {
        h.local_epoch = h.local_epoch.next();
        h.last_seen_parent_epoch = pe;
        h.phase_window_bits = 1;
        return 0;
    }
    let delta = pe.elapsed_since(h.last_seen_parent_epoch);
    h.phase_window_bits = if delta >= PHASE_WINDOW_BITS {
        1
    } else {
        (h.phase_window_bits << delta) | 1
    };
    h.last_seen_parent_epoch = max_epoch(h.last_seen_parent_epoch, pe);
    h.local_epoch = h.local_epoch.next();
    delta
}

#[inline(always)]
fn next_sim_clock(partition: ResidencyPartition, delta: &mut StagedTurnDelta) -> u64 {
    match partition {
        ResidencyPartition::Public => {
            delta.sim_public_lru_clock = delta.sim_public_lru_clock.saturating_add(1);
            delta.sim_public_lru_clock
        }
        ResidencyPartition::Confined => {
            delta.sim_confined_lru_clock = delta.sim_confined_lru_clock.saturating_add(1);
            delta.sim_confined_lru_clock
        }
    }
}

fn is_evicted_in_delta(delta: &StagedTurnDelta, id: SpaceId) -> bool {
    for idx in 0..delta.eviction_count_entries() {
        if let Some(ev) = delta.eviction_at(idx)
            && ev.victim_id == id
        {
            return true;
        }
    }
    false
}

fn lookup_same_turn_evicted_state(
    pager: &PageManager,
    delta: &StagedTurnDelta,
    id: SpaceId,
) -> Option<DormantSpaceState> {
    for idx in (0..delta.eviction_count_entries()).rev() {
        if let Some(ev) = delta.eviction_at(idx)
            && ev.victim_id == id
        {
            if let Some(ref st) = ev.uncommitted_state {
                return Some(st.clone());
            }
            return pager.resident_state(id).cloned();
        }
    }
    None
}

fn simulated_partition_count(
    pager: &PageManager,
    delta: &StagedTurnDelta,
    partition: ResidencyPartition,
) -> usize {
    let mut count = 0usize;
    for live in pager.resident_slice(partition) {
        if !is_evicted_in_delta(delta, live.id) {
            count += 1;
        }
    }
    for idx in 0..delta.space_count() {
        if let Some(entry) = delta.space_at(idx)
            && entry.partition == partition
            && !entry.was_resident_before_turn
            && !entry.evicted_mid_turn
        {
            count += 1;
        }
    }
    count
}

fn select_simulated_victim(
    pager: &PageManager,
    delta: &StagedTurnDelta,
    partition: ResidencyPartition,
) -> Option<(SpaceId, Option<usize>)> {
    let protected = delta.protected_spaces.as_slice();
    let mut best_unprotected: Option<(u64, SpaceId, Option<usize>)> = None;
    let mut best_any: Option<(u64, SpaceId, Option<usize>)> = None;

    // Live residents not yet evicted in this turn (using updated staged tick if touched).
    for live in pager.resident_slice(partition) {
        if is_evicted_in_delta(delta, live.id) {
            continue;
        }
        let staged_idx = delta.find_active_staged_space(live.id);
        let tick = staged_idx
            .and_then(|i| delta.space_at(i))
            .map_or(live.lru_tick, |e| e.lru_tick);
        if best_any.is_none_or(|(bt, _, _)| tick < bt) {
            best_any = Some((tick, live.id, staged_idx));
        }
        if !protected.contains(&live.id) && best_unprotected.is_none_or(|(bt, _, _)| tick < bt) {
            best_unprotected = Some((tick, live.id, staged_idx));
        }
    }

    // Newly staged spaces in this partition not evicted mid-turn.
    for idx in 0..delta.space_count() {
        if let Some(entry) = delta.space_at(idx)
            && entry.partition == partition
            && !entry.was_resident_before_turn
            && !entry.evicted_mid_turn
        {
            let tick = entry.lru_tick;
            if best_any.is_none_or(|(bt, _, _)| tick < bt) {
                best_any = Some((tick, entry.space_id, Some(idx)));
            }
            if !protected.contains(&entry.space_id)
                && best_unprotected.is_none_or(|(bt, _, _)| tick < bt)
            {
                best_unprotected = Some((tick, entry.space_id, Some(idx)));
            }
        }
    }

    best_unprotected
        .or(best_any)
        .map(|(_, id, s_idx)| (id, s_idx))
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
            pager: &self.pager,
            observer_index: &self.observer_index,
            telemetry_index: &self.telemetry_index,
            fault_isolated: &self.fault_isolated,
            macro_epoch: self.macro_epoch,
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
    /// - Nominal single-space turns stage on the stack (`0 B` heap allocation).
    /// - Multi-space unfolds stage inside the turn's zone-isolated arena (`PublicShadowArena` vs
    ///   `ConfinedShadowArena`).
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
            .pager
            .graph()
            .node(focus_id)
            .ok_or(RuntimeError::Pager(PagerError::UnknownSpace(focus_id)))?;
        if self.pager.cold_spec(focus_id).is_none()
            || self
                .pager
                .graph()
                .validated_topology_owned(focus_id)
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
        let has_children = !self.pager.graph().children(focus_id).is_empty();

        let precondition = self.capture_cas_precondition(focus_id);
        let mut staged_clock = self.physical_clock;
        let (physical_sec_epoch, _delta_phys) = staged_clock.observe(req.now_unix_sec);
        let turn_macro_epoch = self.macro_epoch.next();
        let init = ReservedTurnInit {
            precondition,
            is_confined: is_confined_turn,
            staged_clock,
            physical_sec_epoch,
            turn_macro_epoch,
            staged_budget: *req.hop_budget,
            sim_public_lru_clock: self.pager.lru_clock(ResidencyPartition::Public),
            sim_confined_lru_clock: self.pager.lru_clock(ResidencyPartition::Confined),
        };

        let stage_params = StageTurnParams {
            base_input: req.base_input,
            query_sig: req.query_sig,
            telemetry: req.telemetry,
            now_unix_sec: req.now_unix_sec,
            turn_input_confidential,
        };

        // Single-space leaf path (no children -> guaranteed <= 1 space): stack `InlineDelta` (`0 B`
        // heap allocation across the entire turn and `StepOutcome` drop).
        let final_res = if !has_children {
            let mut inline_delta = StagedTurnDelta::empty_stack();
            inline_delta.begin_reserved(init);
            let exec = {
                let view = self.read_only_view();
                view.stage_space_recursive(focus_id, 0, &stage_params, &mut inline_delta)
            };
            match exec {
                Ok(focus_exec) => {
                    inline_delta.focus_exec = Some(focus_exec);
                    let res = self.commit_delta(focus_id, &mut inline_delta, hook, req.hop_budget);
                    if res.is_err() {
                        inline_delta.lifecycle.mark_disabled();
                    }
                    res
                }
                Err(err) => {
                    inline_delta.lifecycle.mark_disabled();
                    if is_confined_turn {
                        inline_delta.zero_scrub(true);
                    }
                    Err(err)
                }
            }
        } else if is_confined_turn {
            // Multi-space confined turn: strictly isolated inside `ConfinedShadowArena` (`EA-04`).
            let stage_res = {
                let view = ReadOnlyRuntimeView {
                    pager: &self.pager,
                    observer_index: &self.observer_index,
                    telemetry_index: &self.telemetry_index,
                    fault_isolated: &self.fault_isolated,
                    macro_epoch: self.macro_epoch,
                    broadcast_locked: self.public_only_lock.is_some(),
                };
                let slot = self.confined_shadow_arena.slot_mut(0);
                slot.begin_reserved(init);
                view.stage_space_recursive(focus_id, 0, &stage_params, slot)
            };
            let result = match stage_res {
                Ok(focus_exec) => {
                    let mut stolen = StagedTurnDelta::empty_stack();
                    std::mem::swap(self.confined_shadow_arena.slot_mut(0), &mut stolen);
                    stolen.focus_exec = Some(focus_exec);
                    let res = self.commit_delta(focus_id, &mut stolen, hook, req.hop_budget);
                    if res.is_err() {
                        stolen.lifecycle.mark_disabled();
                    }
                    std::mem::swap(self.confined_shadow_arena.slot_mut(0), &mut stolen);
                    res
                }
                Err(err) => Err(err),
            };
            self.confined_shadow_arena.scrub_turn();
            result
        } else {
            // Multi-space public turn: strictly isolated inside `PublicShadowArena` (never touches
            // `ConfinedShadowArena`).
            let stage_res = {
                let view = ReadOnlyRuntimeView {
                    pager: &self.pager,
                    observer_index: &self.observer_index,
                    telemetry_index: &self.telemetry_index,
                    fault_isolated: &self.fault_isolated,
                    macro_epoch: self.macro_epoch,
                    broadcast_locked: self.public_only_lock.is_some(),
                };
                let slot = self.public_shadow_arena.slot_mut(0);
                slot.begin_reserved(init);
                view.stage_space_recursive(focus_id, 0, &stage_params, slot)
            };
            let result = match stage_res {
                Ok(focus_exec) => {
                    let mut stolen = StagedTurnDelta::empty_stack();
                    std::mem::swap(self.public_shadow_arena.slot_mut(0), &mut stolen);
                    stolen.focus_exec = Some(focus_exec);
                    let res = self.commit_delta(focus_id, &mut stolen, hook, req.hop_budget);
                    if res.is_err() {
                        stolen.lifecycle.mark_disabled();
                    }
                    std::mem::swap(self.public_shadow_arena.slot_mut(0), &mut stolen);
                    res
                }
                Err(err) => Err(err),
            };
            self.public_shadow_arena.clear_all();
            result
        };

        match &final_res {
            Ok(outcome) => self.record_step_outcome_trace(focus_id, is_confined_turn, outcome),
            Err(err) => self.record_step_error_trace(focus_id, is_confined_turn, err),
        }
        final_res
    }

    fn record_step_outcome_trace(
        &mut self,
        focus_id: SpaceId,
        is_confined_turn: bool,
        outcome: &StepOutcome,
    ) {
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
        let shadow_status = if (trace_flags & TRACE_FLAG_FAULT_ISOLATED) != 0 {
            ShadowStatus::Undefined
        } else {
            ShadowStatus::Nominal
        };
        if shadow_status == ShadowStatus::Nominal && trace_flags == 0 {
            // Quiet Nominal hop: strictly 0 emissions, 0 writes, 0 heap allocations.
            return;
        }
        let Some(node) = self.pager.graph().node(focus_id).copied() else {
            return;
        };
        let mut rec = ShadowTraceRecord::empty();
        rec.space_id = focus_id.0;
        rec.space_epoch = outcome.pulse.epoch_id.raw();
        rec.epoch_delta = outcome.pulse.parent_delta_epochs;
        rec.domain = node.root_domain.code();
        rec.layer_depth = node.depth;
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
        rec.selected_slot = TRACE_NO_SLOT;
        rec.provenance_status = TraceProvenanceStatus::Valid.code();
        rec.diverged_parent_slot = TRACE_NO_SLOT;
        rec.trace_flags = trace_flags;

        if !is_confined_turn && is_pulse_public_eligible(&outcome.pulse) {
            self.emit_public_trace(rec);
        } else {
            self.emit_confined_trace(rec);
        }
    }

    fn record_step_error_trace(
        &mut self,
        focus_id: SpaceId,
        is_confined_turn: bool,
        err: &RuntimeError,
    ) {
        let Some(node) = self.pager.graph().node(focus_id).copied() else {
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
        let mut rec = ShadowTraceRecord::empty();
        rec.space_id = focus_id.0;
        rec.space_epoch = ep;
        rec.domain = node.root_domain.code();
        rec.layer_depth = node.depth;
        rec.selected_slot = TRACE_NO_SLOT;
        rec.diverged_parent_slot = TRACE_NO_SLOT;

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
                    .pager
                    .graph()
                    .parents(space_id)
                    .iter()
                    .position(|&p| p == parent_id)
                {
                    rec.diverged_parent_slot = slot_idx as u8;
                    rec.diverged_parent_id = parent_id.0;
                }
            }
            RuntimeError::SpaceFaultIsolated(_) => {
                rec.channel = TraceChannel::Critical.code();
                rec.shadow_status = ShadowStatus::Undefined.code();
                rec.outcome_lacuna = LACUNA_CODE_UNDEFINED;
                rec.provenance_status = TraceProvenanceStatus::Valid.code();
                rec.trace_flags = TRACE_FLAG_FAULT_ISOLATED;
            }
            RuntimeError::ConfidentialInputInPortableSpace(_) => {
                rec.channel = TraceChannel::Critical.code();
                rec.shadow_status = ShadowStatus::Undefined.code();
                rec.outcome_lacuna = LACUNA_CODE_UNDEFINED;
                rec.provenance_status = TraceProvenanceStatus::Valid.code();
                rec.trace_flags = TRACE_FLAG_EGRESS_BLOCKED;
            }
            RuntimeError::CasPreconditionFailed | RuntimeError::Pager(_) => {
                rec.channel = TraceChannel::Routine.code();
                rec.shadow_status = ShadowStatus::Evaluated.code();
                rec.outcome_lacuna = 0;
                rec.provenance_status = TraceProvenanceStatus::Disabled.code();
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
        // Prior-turn committed victims flush first (strictly already-committed state); any
        // uncommitted mid-turn victim flushes only if it is not resident in the final working set.
        if self.pager.store().mode() == PersistenceMode::Persistent {
            for idx in 0..delta.eviction_count_entries() {
                if let Some(ev) = delta.eviction_at(idx)
                    && ev.flush_prior_committed
                    && let Some(live_prior) = self.pager.resident_state(ev.victim_id)
                {
                    self.pager.save_space_state(ev.victim_id, live_prior)?;
                }
            }
            for idx in 0..delta.eviction_count_entries() {
                if let Some(ev) = delta.eviction_at(idx)
                    && let Some(ref st) = ev.uncommitted_state
                    && delta.find_active_staged_space(ev.victim_id).is_none()
                {
                    self.pager.save_space_state(ev.victim_id, st)?;
                }
            }
        }

        // Phase 2b: Infallible single-point `Active` CAS commit.
        if !delta.lifecycle.mark_active() {
            return Err(RuntimeError::CasPreconditionFailed);
        }

        // 0. Capture newly resident space IDs on the stack before `apply_cas_residency_commit`
        //    drains `delta` (`0 B` heap on nominal resident single-space turns).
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

        // 1. Commit LRU residency and `DynamicSpaceTable` pulses atomically.
        self.pager.apply_cas_residency_commit(delta);

        // 1b. Keep zone-separated disposable recall indices synchronized with residency changes
        //     (`0` work and `0 B` heap on nominal resident turns where nothing paged in or out).
        for &sid in newly_resident.as_slice() {
            self.public_recall_index.remove(sid);
            self.confined_recall_index.remove(sid);
        }
        if delta.eviction_count > 0 {
            for idx in 0..delta.eviction_count_entries() {
                if let Some(ev) = delta.eviction_at(idx)
                    && self.pager.resident_state(ev.victim_id).is_none()
                {
                    self.index_dormant_space_for_recall(ev.victim_id);
                }
            }
        }

        // 2. Commit `ObserverIndex` epoch headers and macro activity.
        for upd in delta.staged_headers.as_slice() {
            self.observer_index.restore_exact(
                upd.space_id,
                upd.header,
                upd.last_active_macro_epoch,
            );
        }

        // 3. Commit telemetry, visibility-partitioned deviation windows, and macro epochs (`0 B`
        //    heap via stack `InlineList`).
        let mut public_deviating: InlineList<SpaceId, STEP_OUTCOME_INLINE_CAP> =
            InlineList::with_fill(SpaceId(0));
        let mut confined_deviating: InlineList<SpaceId, STEP_OUTCOME_INLINE_CAP> =
            InlineList::with_fill(SpaceId(0));
        for upd in delta.pending_telemetry.as_slice() {
            if is_deviation_pulse(&upd.pulse) {
                if upd.visibility == PulseVisibility::Public
                    && !self.observer_index.is_confined_space(upd.space_id)
                {
                    public_deviating.push(upd.space_id);
                } else {
                    confined_deviating.push(upd.space_id);
                }
            }
            self.telemetry_index.record_pulse(TelemetryPulseUpdate {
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
        self.observer_index
            .record_deviation_turn(public_deviating.as_slice(), confined_deviating.as_slice());
        self.macro_epoch = delta.turn_macro_epoch;
        self.telemetry_index.commit_epoch(self.macro_epoch);

        // 4. Commit depth-0 physical clock and caller hop budget.
        self.physical_clock = delta.staged_clock;
        *caller_hop_budget = delta.staged_budget;

        // 5. Notify external slot hook of committed evictions (strictly after `Active` commit, and
        //    never evicting a slot that was re-loaded back into the final resident working set).
        if let Some(h) = hook {
            for idx in 0..delta.eviction_count_entries() {
                if let Some(ev) = delta.eviction_at(idx)
                    && let Some(victim_slot) = ev.exec_slot
                    && self.pager.resident_state(ev.victim_id).is_none()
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::DecayUnitSec;
    use crate::state_store::NoopStateStore;
    use crate::topology_graph::{GraphBlueprint, PageLocator, SpaceBlueprint};
    use liminika_kernel::{
        KernelMode, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec,
        ResidualPolicy, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
    };
    use liminika_liminal::ShadowError;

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
