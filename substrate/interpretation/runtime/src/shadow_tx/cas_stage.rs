// name: substrate/interpretation/runtime/src/shadow_tx/cas_stage.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strictly read-only `Reserved` speculative staging phase for the Tree-Borrows CAS execution
//! engine (`0 unsafe`, `0 float`, `0 std::fs`, WASM-compatible).
//!
//! All live [`crate::Runtime`] state is borrowed strictly through [`ReadOnlyRuntimeView`],
//! preventing uncommitted live mutations at compile time.

use std::collections::BTreeMap;

use liminika_core::TraceDeposit;
use liminika_kernel::{
    ContactLens, CrossKindTension, JunctionPolicy, KernelInput, KernelPolicy, step_kernel_validated,
};
use liminika_liminal::{
    AgeEpochs, BoundaryPulse, Lacuna, LogicalEpoch, MAX_PORTS, PORT_OBS_FLAG_TIMELESS_SOURCE,
    PULSE_FLAG_CLOCK_DRIFT, PULSE_FLAG_CROSS_KIND_TENSION, PULSE_FLAG_EXTERIOR_ALERT,
    PULSE_FLAG_NOMINAL_RETURN, PULSE_FLAG_OBSERVED, PULSE_FLAG_POLICY_VETO, PolicyTag,
    PortObservation, Q7_MAX, Q15_UNIT, TENSION_KIND_CLOCK_DRIFT, TemporalKind, TensionKind,
    propagate_upward,
};

use crate::clock::WallClockSec;
use crate::frame_boundary::FaultIsolationRecord;
use crate::observer_index::{ObserverIndex, PHASE_WINDOW_BITS, SpaceEpochHeader};
use crate::pager::{
    MIN_SIG_BAND_MATCHES, PageManager, PagerError, ResidencyPartition, UnfoldedChildOutcome,
    count_matching_bands,
};
use crate::runtime::RuntimeError;
use crate::state_store::{
    DormantSpaceState, MAX_ABSENCE_TICKS, PersistenceMode, STATE_META_FLAG_EVER_CONFIDENTIAL,
    STATE_META_FLAG_LOCAL_ONLY, SpaceStateMeta,
};
use crate::telemetry::AxisTelemetrySource;
use crate::telemetry_map::{
    MapTelemetryIndex, PulseVisibility, TelemetryScope, is_pulse_public_eligible,
    is_space_public_eligible,
};
use crate::topology_graph::SpaceId;

use super::arena::{
    CasPrecondition, PendingTelemetryUpdate, SingleSpaceExec, StagedActivation, StagedEviction,
    StagedPulseUpdate, StagedSpaceEntry, StagedTurnDelta,
};
use super::cas::collect_active_input_taint;
use super::inline_list::{InlineList, STEP_OUTCOME_INLINE_CAP};

/// Borrowed immutable per-turn staging parameters keeping recursive helpers concise (`<= 5` args).
pub(super) struct StageTurnParams<'a> {
    pub(super) base_input: &'a KernelInput,
    pub(super) query_sig: u32,
    pub(super) telemetry: &'a dyn AxisTelemetrySource,
    pub(super) now_unix_sec: WallClockSec,
    pub(super) turn_input_confidential: bool,
}

/// Strictly read-only borrow of live [`crate::Runtime`] state used throughout the `Reserved`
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
    pub(super) fn capture_precondition(&self, focus_id: SpaceId) -> CasPrecondition {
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
            if pulse.is_fault() || matches!(pulse.lacuna(), Lacuna::Undefined) {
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
    fn stage_header_from_meta(
        &self,
        delta: &mut StagedTurnDelta,
        id: SpaceId,
        meta: SpaceStateMeta,
        cur_hdr: SpaceEpochHeader,
        cur_macro: LogicalEpoch,
    ) {
        let mut next_hdr = cur_hdr;
        next_hdr.local_epoch = meta.logical_epoch_id;
        next_hdr.last_seen_parent_epoch = meta.last_seen_parent_epochs[0];
        next_hdr.phase_window_bits = meta.phase_window_bits;
        delta.upsert_staged_header(id, next_hdr, cur_macro);
    }

    #[inline]
    fn fold_child_pulse_into_parent(
        &self,
        child_id: SpaceId,
        parent_port: u8,
        child_pulse: &BoundaryPulse,
        parent_input: &mut KernelInput,
    ) -> PortObservation {
        let emitted_tags = self
            .pager
            .graph()
            .node(child_id)
            .map_or(PolicyTag::NONE, |n| n.transitive_tags)
            .union(PolicyTag::new(child_pulse.active_tag_mask));
        let folded_obs =
            PortObservation::from_cross_space_pulse(child_pulse, emitted_tags, AgeEpochs::ZERO);
        let port_idx = parent_port as usize;
        if port_idx < MAX_PORTS {
            parent_input.observations[port_idx] = folded_obs;
            parent_input.scope.read_mask |= 1u16 << port_idx;
        }
        folded_obs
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
            self.stage_header_from_meta(delta, id, meta, cur_hdr, cur_macro);
            return Ok(meta.logical_epoch_id);
        }
        if let Some(res) = self.pager.resident_state(id)
            && res.meta.logical_epoch_id != LogicalEpoch::ZERO
        {
            self.stage_header_from_meta(delta, id, res.meta, cur_hdr, cur_macro);
            return Ok(res.meta.logical_epoch_id);
        }
        if let Some(persisted) = self.pager.peek_persisted_state(id)? {
            let meta = persisted.meta;
            self.stage_header_from_meta(delta, id, meta, cur_hdr, cur_macro);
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
            record_staged_activation(delta, id, exec_slot);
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
            record_staged_activation(delta, id, exec_slot);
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
            let graph = self.pager.graph();
            let victim_is_uncommitted = delta.uncommitted_spaces.as_slice().contains(&victim_id);
            let victim_has_state_rel = graph
                .locator(victim_id)
                .is_some_and(|loc| loc.state_rel.is_some());
            let victim_exec_slot = graph.node(victim_id).and_then(|n| n.executor_slot);

            let mut moved_state = None;
            if let Some(s_idx) = victim_from_staged_idx
                && let Some(entry) = delta.space_at_mut(s_idx)
            {
                entry.evicted_mid_turn = true;
                if victim_is_uncommitted {
                    moved_state = Some(entry.state.clone());
                }
            }
            let flush_prior_committed = !victim_is_uncommitted
                && self.pager.store().mode() == PersistenceMode::Persistent
                && self.pager.dynamic().is_dirty(victim_id)
                && victim_has_state_rel;

            delta.push_eviction(StagedEviction {
                victim_id,
                partition,
                exec_slot: victim_exec_slot,
                flush_prior_committed,
                uncommitted_state: moved_state,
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
        record_staged_activation(delta, id, exec_slot);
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
            if child_node.temporal_kind == TemporalKind::Timeless
                || (!self_is_local_only && child_node.is_local_only)
            {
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
                    let _ = self.fold_child_pulse_into_parent(
                        child_id,
                        parent_port,
                        &child_pulse,
                        &mut parent_input,
                    );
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
                let folded_obs = self.fold_child_pulse_into_parent(
                    child_id,
                    parent_port,
                    &child_pulse,
                    &mut parent_input,
                );
                delta.unfolded.insert(
                    insert_pos,
                    UnfoldedChildOutcome {
                        child_id,
                        parent_port,
                        hop_depth: next_depth,
                        child_internal_lacuna: child_pulse.lacuna(),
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
            let (cur_hdr, cur_macro) = self.lookup_header_and_macro(delta, id);
            self.stage_header_from_meta(delta, id, meta, cur_hdr, cur_macro);
        }

        let graph = self.pager.graph();
        let node = *graph.node(id).ok_or(PagerError::UnknownSpace(id))?;
        let validated_topology = graph
            .validated_topology(id)
            .ok_or(PagerError::UnknownSpace(id))?;
        let topology = validated_topology.inner();
        let cold = self
            .pager
            .cold_spec(id)
            .ok_or(PagerError::UnknownSpace(id))?;

        let (parent_epoch, parent_in_flight) = match graph.parents(id).first().copied() {
            Some(p) => match delta
                .pending_parent_epochs
                .as_slice()
                .iter()
                .rev()
                .find(|&&(pid, _)| pid == p)
            {
                Some(&(_, target_ep)) => (Some(target_ep), true),
                None => (
                    Some(self.resolve_temporal_local_epoch_staged(p, delta)?),
                    false,
                ),
            },
            None => (None, false),
        };
        let parent_delta_preview = self.parent_delta_preview_staged(delta, id, parent_epoch);
        let absent_parent_delta = if parent_in_flight {
            parent_delta_preview.saturating_sub(1)
        } else {
            parent_delta_preview
        };

        delta.uncommitted_spaces.push(id);

        let loads = params.telemetry.sample_q15();
        let faults = params.telemetry.faults();
        let (is_unstepped, absence_ticks, summary, saved_kernel_state) = {
            let entry = delta
                .space_at_mut(staged_idx)
                .ok_or(PagerError::UnknownSpace(id))?;
            let unstepped = entry.state.meta.logical_epoch_id == LogicalEpoch::ZERO;
            let ticks = if node.temporal_kind == TemporalKind::Timeless {
                0
            } else {
                entry.state.apply_absence_for_mode(
                    cold.absence_mode,
                    params.now_unix_sec,
                    absent_parent_delta,
                    cold.residual.decay_shift,
                    cold.residual.floor_q7,
                )
            };
            let sum = if node.temporal_kind == TemporalKind::Timeless {
                entry.state.bound_bank.summary()
            } else {
                entry.state.bound_bank.observe_all(&loads, &faults)
            };
            (unstepped, ticks, sum, entry.state.kernel_state)
        };

        let wall_clock_drift = !is_unstepped
            && node.temporal_kind == TemporalKind::Temporal
            && (absence_ticks >= MAX_ABSENCE_TICKS || parent_delta_preview >= PHASE_WINDOW_BITS);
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

        let mut decision = {
            let ks = &mut delta
                .space_at_mut(staged_idx)
                .ok_or(PagerError::UnknownSpace(id))?
                .state
                .kernel_state;
            step_kernel_validated(validated_topology, &policy, ks, &live_input)
        };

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
                    decision =
                        step_kernel_validated(validated_topology, &policy, ks, &enriched_input);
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

        // Purely stage ObserverIndex header, macro-activity, and post-step state metadata.
        let (mut hdr, prev_macro) = self.lookup_header_and_macro(delta, id);
        let next_macro = max_epoch(prev_macro, delta.turn_macro_epoch);
        decision.pulse.space_tag = node.space_tag;
        let mut parent_epochs_snapshot = [LogicalEpoch::ZERO; liminika_codec::MAX_LAYER_PARENTS];
        let parents_slice = graph.parents(id);
        if node.temporal_kind == TemporalKind::Temporal {
            let parent_delta = advance_header_step(&mut hdr, parent_epoch);
            delta.upsert_staged_header(id, hdr, next_macro);
            decision.pulse.parent_delta_epochs = parent_delta;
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
                if matches!(
                    cur_kind,
                    TensionKind::None | TensionKind::BranchDivergence | TensionKind::UnobservedGap
                ) {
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
        } else {
            delta.upsert_staged_header(id, hdr, next_macro);
            decision.pulse.parent_delta_epochs = 0;
        }

        let entry = delta
            .space_at_mut(staged_idx)
            .ok_or(PagerError::UnknownSpace(id))?;
        entry.executed_in_turn = true;
        let state = &mut entry.state;
        if node.temporal_kind == TemporalKind::Temporal {
            state.meta.logical_epoch_id = state.kernel_state.epoch_id;
            state.meta.last_active_unix_sec = state
                .meta
                .last_active_unix_sec
                .high_water(params.now_unix_sec);
            for slot in 0..liminika_codec::MAX_LAYER_PARENTS {
                state.meta.last_seen_parent_epochs[slot] = if slot < parents_slice.len() {
                    max_epoch(
                        state.meta.last_seen_parent_epochs[slot],
                        parent_epochs_snapshot[slot],
                    )
                } else {
                    LogicalEpoch::ZERO
                };
            }
            state.meta.phase_window_bits = hdr.phase_window_bits;
        }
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
fn record_staged_activation(
    delta: &mut StagedTurnDelta,
    space_id: SpaceId,
    exec_slot: Option<crate::topology_graph::ExecutorSlotId>,
) {
    if let Some(slot) = exec_slot {
        delta
            .staged_activations
            .push(StagedActivation { space_id, slot });
        delta.activated_slots.push(slot);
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
    let mut consider = |tick: u64, id: SpaceId, s_idx: Option<usize>| {
        if best_any.is_none_or(|(bt, _, _)| tick < bt) {
            best_any = Some((tick, id, s_idx));
        }
        if !protected.contains(&id) && best_unprotected.is_none_or(|(bt, _, _)| tick < bt) {
            best_unprotected = Some((tick, id, s_idx));
        }
    };

    for live in pager.resident_slice(partition) {
        if is_evicted_in_delta(delta, live.id) {
            continue;
        }
        let staged_idx = delta.find_active_staged_space(live.id);
        let tick = staged_idx
            .and_then(|i| delta.space_at(i))
            .map_or(live.lru_tick, |e| e.lru_tick);
        consider(tick, live.id, staged_idx);
    }

    for idx in 0..delta.space_count() {
        if let Some(entry) = delta.space_at(idx)
            && entry.partition == partition
            && !entry.was_resident_before_turn
            && !entry.evicted_mid_turn
        {
            consider(entry.lru_tick, entry.space_id, Some(idx));
        }
    }

    best_unprotected
        .or(best_any)
        .map(|(_, id, s_idx)| (id, s_idx))
}
