// name: apps/liminika/kit/src/shadow/control/board.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! WASM-compatible colorless [`ShadowCompositeBoard`] (`0` external deps, `0 std::fs/net/time`,
//! `0` direct `Rank 0` deps, `0` domain/workload vocabulary) assembling 6-stage ablation control,
//! 3+1 lane mounting, `StablePrefix`/`DynamicTail` partitioning, zone-monotonic width-4 x depth-4
//! tree search, `Sector` 4-Tree folding, 1-vs-Rest Box-Pareto ranking, hot-path telemetry ring,
//! cold-path NDJSON emission, and single-commit `Runtime` execution.

use liminika_runtime::{
    BroadcastProfile, LACUNA_CODE_EXTERIOR, RetainedStoreError, Runtime, ScopeMasks, SpaceId,
    StaticTelemetrySource, StepBudget, TelemetryScope, TxLifecycleState, WallClockSec,
    scrub_slot_in_place,
};
use liminika_shadow::pareto::evaluate_public_box_pareto_with_peers;
use liminika_shadow::{
    ConfinedContinuationPlan, ConfinedFoldLog, ConfinedSectorTree, ConfinedShadowTree,
    ContextProvider, ContinuationAction, EffectiveLaneKind, ExpansionPolicy, ExternalScoreSlot,
    FOLD_RING_CAPACITY, FoldRecord, LaneMountTable, LocalFrameSpec, MAX_MOUNT_FRAGMENTS_PER_LANE,
    MediationVerdict, MountLaneKind, NodeId, ObservationSignal, PartitionBudget, PartitionItem,
    PublicContinuationPlan, PublicFoldLog, PublicParetoCandidate, PublicParetoReport,
    PublicSectorTree, PublicShadowTelemetryEvent, PublicShadowTelemetryRing, PublicShadowTree,
    PublicTelemetrySink, PublicTelemetryTurnInput, SECTOR_MAX_DEPTH, SHADOW_TREE_MAX_WIDTH,
    SectorCoord, SectorEntry, SlotStrategy, TelemetryHeadroomInput, UndirectedFragment,
    commit_confined_frontier, commit_public_frontier, decide_confined_continuation,
    decide_public_continuation, derive_budget_from_whole_view, derive_expansion_budget,
    plan_partition,
};

use crate::error::KitError;
use crate::shadow::control::ablation::{
    BoardStateSnapshot, CompositeBranchInput, CompositeTurnOutcome, CompositeTurnRequest,
    DEFAULT_COMPOSITE_PARTITION_BUDGET, EffectiveTurnPlan, ShadowAblationProfile,
    ShadowAblationStage,
};
use crate::shadow::telemetry::{ColdTelemetrySink, format_telemetry_event_ndjson};

/// WASM-compatible colorless composite board assembling `adapters/shadow` subsystems, 6-stage
/// ablation profiles, hot-path `PublicShadowTelemetryRing`, optional cold-path
/// [`ColdTelemetrySink`], and optional single-commit [`Runtime`] execution.
pub struct ShadowCompositeBoard {
    policy: ExpansionPolicy,
    ablation_profile: ShadowAblationProfile,
    partition_budget: PartitionBudget,
    lanes: LaneMountTable,
    mounted_fragments: [[Option<UndirectedFragment>; MAX_MOUNT_FRAGMENTS_PER_LANE]; 3],
    sector_tree: PublicSectorTree,
    fold_log: PublicFoldLog,
    telemetry_ring: PublicShadowTelemetryRing,
    cold_sink: Option<Box<dyn ColdTelemetrySink>>,
    runtime: Option<(Runtime, SpaceId)>,
    broadcast_locked: bool,
    next_step_seq: u64,
    prev_effective_cost: Option<u32>,
    prev_prefix_digest: Option<u64>,
}

impl ShadowCompositeBoard {
    /// Creates a new colorless composite board configured with `policy` and `ablation_stage`.
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`] if `policy` fails validation.
    pub fn new(
        policy: ExpansionPolicy,
        ablation_stage: ShadowAblationStage,
    ) -> Result<Self, KitError> {
        policy.validate()?;
        Ok(Self {
            policy,
            ablation_profile: ShadowAblationProfile::from_stage(ablation_stage),
            partition_budget: PartitionBudget {
                total_budget: DEFAULT_COMPOSITE_PARTITION_BUDGET,
                deny_reserved: 64,
                pull_reserved: 64,
                mediate_reserved: 32,
                slot_strategy: SlotStrategy::SharedSingleSlot,
            },
            lanes: LaneMountTable::new(),
            mounted_fragments: [[None; MAX_MOUNT_FRAGMENTS_PER_LANE]; 3],
            sector_tree: PublicSectorTree::new(),
            fold_log: PublicFoldLog::new(),
            telemetry_ring: PublicShadowTelemetryRing::new(),
            cold_sink: None,
            runtime: None,
            broadcast_locked: false,
            next_step_seq: 0,
            prev_effective_cost: None,
            prev_prefix_digest: None,
        })
    }

    /// Attaches an optional [`Runtime`] and focus [`SpaceId`] for single-commit frontier execution.
    ///
    /// Monotonically propagates irreversible `BroadcastProfile` lockout between board and runtime.
    #[must_use]
    pub fn with_runtime(mut self, mut runtime: Runtime, focus_space: SpaceId) -> Self {
        if runtime.is_public_only_locked() {
            self.broadcast_locked = true;
        } else if self.broadcast_locked {
            let _ = runtime.lock_broadcast_profile();
        }
        self.runtime = Some((runtime, focus_space));
        self
    }

    /// Attaches a pluggable cold-path [`ColdTelemetrySink`] receiving 1-line NDJSON on every
    /// public turn.
    #[must_use]
    pub fn with_cold_sink(mut self, sink: Box<dyn ColdTelemetrySink>) -> Self {
        self.cold_sink = Some(sink);
        self
    }

    /// Updates the default ablation stage for subsequent turns.
    pub fn set_ablation_stage(&mut self, ablation_stage: ShadowAblationStage) {
        self.ablation_profile = ShadowAblationProfile::from_stage(ablation_stage);
    }

    /// Returns the currently configured [`ShadowAblationStage`].
    #[inline]
    #[must_use]
    pub const fn ablation_stage(&self) -> ShadowAblationStage {
        self.ablation_profile.stage
    }

    /// Returns the currently configured [`ShadowAblationProfile`].
    #[inline]
    #[must_use]
    pub const fn ablation_profile(&self) -> ShadowAblationProfile {
        self.ablation_profile
    }

    /// Mounts a validated directionless [`UndirectedFragment`] persistently onto `lane`.
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`] if `lane` reached its per-lane capacity (`8`).
    pub fn mount_fragment(
        &mut self,
        lane: MountLaneKind,
        fragment: UndirectedFragment,
    ) -> Result<(), KitError> {
        self.lanes.mount(lane, fragment)?;
        let lane_idx = mount_lane_index(lane);
        if let Some(slot) = self.mounted_fragments[lane_idx]
            .iter_mut()
            .find(|s| s.is_none())
        {
            *slot = Some(fragment);
        }
        Ok(())
    }

    /// Clears all persistently mounted lane fragments.
    pub fn clear_mounted_lanes(&mut self) {
        self.lanes = LaneMountTable::new();
        self.mounted_fragments = [[None; MAX_MOUNT_FRAGMENTS_PER_LANE]; 3];
    }

    /// Clears the tracked public `StablePrefix` digest (called strictly on public-zone transport
    /// failure; never called on confined turns to preserve `INV-09` 0-bit non-interference).
    pub fn invalidate_prefix_digest(&mut self) {
        self.prev_prefix_digest = None;
    }

    /// Resets per-session public search history (`Sector` 4-Tree, `FoldRecord` log, hot-path
    /// telemetry ring, sequence counter, cost baseline, and `StablePrefix` digest) between
    /// independent problems while preserving configured `policy`, `ablation_profile`, persistent
    /// mounted lanes, attached `cold_sink`, and attached `Runtime`.
    pub fn reset_session(&mut self) {
        self.sector_tree = PublicSectorTree::new();
        self.fold_log = PublicFoldLog::new();
        self.telemetry_ring.clear();
        self.next_step_seq = 0;
        self.prev_effective_cost = None;
        self.prev_prefix_digest = None;
    }

    /// Replaces or detaches the attached [`Runtime`] and focus [`SpaceId`], returning the prior
    /// binding if one was present.
    ///
    /// Irreversible `BroadcastProfile` lockout is monotonically latched on the board and cannot be
    /// cleared by detaching or swapping the runtime; any newly attached runtime inherits lockout.
    pub fn replace_runtime(
        &mut self,
        mut runtime: Option<(Runtime, SpaceId)>,
    ) -> Option<(Runtime, SpaceId)> {
        if self.is_runtime_broadcast_locked() {
            self.broadcast_locked = true;
        }
        if let Some((ref mut rt, _)) = runtime {
            if rt.is_public_only_locked() {
                self.broadcast_locked = true;
            } else if self.broadcast_locked {
                let _ = rt.lock_broadcast_profile();
            }
        }
        core::mem::replace(&mut self.runtime, runtime)
    }

    /// Borrows the zero-allocation hot-path public telemetry ring.
    #[inline]
    #[must_use]
    pub const fn telemetry_ring(&self) -> &PublicShadowTelemetryRing {
        &self.telemetry_ring
    }

    /// Borrows the public `Sector` 4-Tree.
    #[inline]
    #[must_use]
    pub const fn public_sector_tree(&self) -> &PublicSectorTree {
        &self.sector_tree
    }

    /// Borrows the public `FoldRecord` ring.
    #[inline]
    #[must_use]
    pub const fn public_fold_log(&self) -> &PublicFoldLog {
        &self.fold_log
    }

    /// Borrows the attached [`Runtime`], if any (for read-only `WholeView` or `0x0403` trace
    /// inspection).
    #[inline]
    #[must_use]
    pub fn runtime(&self) -> Option<&Runtime> {
        self.runtime.as_ref().map(|(rt, _)| rt)
    }

    /// Records one strictly public `0x0405` retained node reference into the attached
    /// [`Runtime`]'s pre-allocated `PublicRetainedRefRing` (`0 B` hot-path allocation; returns
    /// `false` when no runtime is attached or the ring is saturated).
    #[inline]
    pub fn record_public_retained_ref(&mut self, domain_tag: u64, node_blake3: [u8; 32]) -> bool {
        self.runtime
            .as_mut()
            .is_some_and(|(rt, _)| rt.record_public_retained_ref(domain_tag, node_blake3))
    }

    /// Irreversibly locks this board and any attached [`Runtime`] into `PublicOnly` broadcast
    /// lockout, scrubbing all confined transient runtime state and returning the affine
    /// [`BroadcastProfile`] witness (or `None` when no runtime is attached).
    #[must_use]
    pub fn lock_runtime_broadcast_profile(&mut self) -> Option<BroadcastProfile> {
        self.broadcast_locked = true;
        self.runtime
            .as_mut()
            .map(|(rt, _)| rt.lock_broadcast_profile())
    }

    /// Returns `true` when this board or an attached [`Runtime`] has latched irreversible
    /// `PublicOnly` broadcast lockout.
    #[inline]
    #[must_use]
    pub fn is_runtime_broadcast_locked(&self) -> bool {
        self.broadcast_locked
            || self
                .runtime
                .as_ref()
                .is_some_and(|(rt, _)| rt.is_public_only_locked())
    }

    /// Removes and returns the attached cold-path telemetry sink, if any.
    pub fn take_cold_sink(&mut self) -> Option<Box<dyn ColdTelemetrySink>> {
        self.cold_sink.take()
    }

    /// Returns a fixed-width public state snapshot (`0` secret or confined data).
    #[must_use]
    pub fn state_snapshot(&self) -> BoardStateSnapshot {
        BoardStateSnapshot {
            ablation_stage: self.ablation_profile.stage,
            mounted_counts: [
                self.lanes.mounted_count(MountLaneKind::Anchor),
                self.lanes.mounted_count(MountLaneKind::Pull),
                self.lanes.mounted_count(MountLaneKind::Deny),
            ],
            sector_active_leaves: self.sector_tree.in_execution_view().active_leaves(),
            fold_log_len: self.fold_log.len(),
            telemetry_total_recorded: self.telemetry_ring.total_recorded(),
            telemetry_buffered: self.telemetry_ring.len() as u32,
            telemetry_dropped: self.telemetry_ring.dropped_count(),
            latest_step_seq: self.telemetry_ring.latest().map(|ev| ev.step_seq),
            latest_prefix_digest: self.prev_prefix_digest.unwrap_or(0),
            runtime_attached: self.runtime.is_some(),
        }
    }

    /// Executes one public-zone composite turn governed by `req` and the active (or overridden)
    /// 6-stage ablation profile, recording strictly public telemetry and optional cold NDJSON.
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`], [`KitError::ShadowBridge`], or [`KitError::Io`] fail-closed
    /// without polluting public telemetry on validation or mediation failure.
    pub fn step_public(
        &mut self,
        req: &CompositeTurnRequest,
        provider: &dyn ContextProvider,
    ) -> Result<CompositeTurnOutcome, KitError> {
        let profile = req
            .ablation_stage
            .map_or(self.ablation_profile, ShadowAblationProfile::from_stage);

        let mut turn_lanes = self.lanes;
        if let Some(frag) = req.anchor_fragment {
            turn_lanes.mount(MountLaneKind::Anchor, frag)?;
        }
        if let Some(frag) = req.pull_fragment {
            turn_lanes.mount(MountLaneKind::Pull, frag)?;
        }
        if let Some(frag) = req.deny_fragment {
            turn_lanes.mount(MountLaneKind::Deny, frag)?;
        }

        let has_any_lane = turn_lanes.mounted_count(MountLaneKind::Anchor) > 0
            || turn_lanes.mounted_count(MountLaneKind::Pull) > 0
            || turn_lanes.mounted_count(MountLaneKind::Deny) > 0;

        let mediation = if profile.use_lane_mediation && has_any_lane {
            Some(turn_lanes.derive_mediation(0)?)
        } else {
            None
        };

        let raw_budget = derive_board_budget(&self.policy, self.runtime.as_ref(), req)?;
        let effective_plan = EffectiveTurnPlan::resolve(&self.policy, profile, raw_budget);
        let budget = effective_plan.budget();

        let partition = if profile.use_frame_partition {
            let items = build_partition_items(req, &self.mounted_fragments, mediation.as_ref());
            if items.is_empty() {
                None
            } else {
                let part_budget = PartitionBudget {
                    slot_strategy: budget.slot_strategy,
                    ..self.partition_budget
                };
                Some(plan_partition(&items, part_budget)?)
            }
        } else {
            None
        };

        let (sector_prior_hit, sector_prior_friction) = if profile.use_sector_folding {
            query_public_sector_prior(
                &self.sector_tree,
                &self.fold_log,
                req.locality_sig,
                mediation.as_ref(),
            )
        } else {
            (false, 0)
        };

        let mut root_spec = build_root_spec(req, mediation.as_ref(), profile.use_external_score);
        if sector_prior_friction > root_spec.signal.conflict_q7 {
            root_spec.signal.conflict_q7 = sector_prior_friction;
        }
        let mut tree = PublicShadowTree::try_new(budget, &root_spec, None)?;

        let mut d1_ids: [Option<NodeId>; SHADOW_TREE_MAX_WIDTH as usize] = [None; 4];
        let mut d2_ids: [Option<NodeId>; SHADOW_TREE_MAX_WIDTH as usize] = [None; 4];
        if effective_plan.allows_depth(1) {
            for (slot_idx, branch_opt) in req
                .depth1_branches
                .iter()
                .enumerate()
                .take(usize::from(effective_plan.expand_width_cap()))
            {
                if !effective_plan.can_add_node(usize::from(tree.len())) {
                    break;
                }
                if let Some(branch) = branch_opt {
                    let spec = build_branch_spec(
                        req.locality_sig ^ ((slot_idx as u32 + 1).wrapping_mul(0x9E37_79B9)),
                        branch,
                        profile.use_external_score,
                        req.untrusted_ingress,
                    );
                    let cid = tree.expand_child(NodeId::ROOT, slot_idx as u8, &spec, provider)?;
                    d1_ids[slot_idx] = Some(cid);
                }
            }
            if d1_ids.iter().any(Option::is_some) {
                let d1_verdict = tree.evaluate_children_lv0(NodeId::ROOT, false)?;
                if effective_plan.allows_depth(2)
                    && let Some(win_slot) = d1_verdict.selected_slot()
                    && let Some(parent_id) = d1_ids[usize::from(win_slot)]
                {
                    for (slot_idx, branch_opt) in req
                        .depth2_branches
                        .iter()
                        .enumerate()
                        .take(usize::from(effective_plan.expand_width_cap()))
                    {
                        if !effective_plan.can_add_node(usize::from(tree.len())) {
                            break;
                        }
                        if let Some(branch) = branch_opt {
                            let spec = build_branch_spec(
                                req.locality_sig
                                    ^ ((slot_idx as u32 + 17).wrapping_mul(0x85EB_CA6B)),
                                branch,
                                profile.use_external_score,
                                req.untrusted_ingress,
                            );
                            let cid =
                                tree.expand_child(parent_id, slot_idx as u8, &spec, provider)?;
                            d2_ids[slot_idx] = Some(cid);
                        }
                    }
                }
            }
        }

        let frontier = tree.extract_frontier();
        let pareto = if profile.use_box_pareto && frontier.count() > 0 {
            let mut cands = [PublicParetoCandidate::new_public(0, 0, [0; 4], true); 4];
            let mut frontier_node_ids = [None; 4];
            let mut count = 0usize;
            for (slot_idx, cand_opt) in frontier.slots().iter().enumerate() {
                if let Some(cand) = cand_opt {
                    cands[count] = PublicParetoCandidate::try_from_signal(
                        u32::from(cand.node_id.raw()) + 1,
                        slot_idx as u8,
                        cand.effective_cost,
                        &cand.signal,
                        cand.lacuna,
                        cand.is_vetoed,
                    )?;
                    frontier_node_ids[count] = Some(cand.node_id);
                    count += 1;
                }
            }
            let mut peer_cands = [PublicParetoCandidate::new_public(0, 0, [0; 4], true); 8];
            let mut peer_count = 0usize;
            for &id_opt in d1_ids.iter().chain(d2_ids.iter()) {
                let Some(nid) = id_opt else {
                    continue;
                };
                if frontier_node_ids
                    .iter()
                    .take(count)
                    .any(|&f| f == Some(nid))
                {
                    continue;
                }
                let Some(rec) = tree.node(nid) else {
                    continue;
                };
                if rec.child_count == 0
                    && rec.prune_reason.is_active()
                    && !rec.is_vetoed
                    && !rec.is_masked
                    && peer_count < peer_cands.len()
                {
                    peer_cands[peer_count] = PublicParetoCandidate::try_from_signal(
                        u32::from(rec.id.raw()) + 1,
                        0,
                        rec.effective_cost,
                        &rec.signal,
                        rec.lacuna,
                        rec.is_vetoed,
                    )?;
                    peer_count += 1;
                }
            }
            if count > 0 {
                Some(evaluate_public_box_pareto_with_peers(
                    &cands[..count],
                    &peer_cands[..peer_count],
                )?)
            } else {
                None
            }
        } else {
            None
        };

        let plan = decide_public_continuation(&frontier, &budget)?;
        let (selected_branch_depth, selected_branch_slot, ranked_branches, ranked_branch_count) =
            resolve_selected_branch_coords(&tree, &frontier, &plan, pareto.as_ref());

        let pending_fold = if profile.use_sector_folding
            && let Some(lead_slot) = pareto
                .and_then(|rep| rep.best().map(|b| b.slot_index))
                .or_else(|| plan.verdict.selected_slot())
            && let Some(cand) = frontier.slots()[usize::from(lead_slot)]
        {
            let (sector_key, coord) =
                derive_public_sector_key_and_coord(req.locality_sig, mediation.as_ref());
            let fold_epoch = self.next_step_seq.min(u64::from(u32::MAX)) as u32;
            let entry = SectorEntry::new(
                sector_key,
                coord.routing_bits(),
                cand.effective_cost,
                cand.lacuna,
                fold_epoch,
            );
            let dom_count = pareto
                .and_then(|rep| rep.best())
                .map_or(0, |best| best.dominates_count);
            let fold = FoldRecord::new(
                fold_epoch,
                coord,
                cand.branch_tag,
                cand.lacuna,
                cand.effective_cost,
                [
                    mediation.map_or(cand.signal.conflict_q7, |m| m.friction_q7),
                    cand.signal.confidence_q7,
                    dom_count,
                ],
            );
            Some((entry, fold))
        } else {
            None
        };

        let next_cost = if matches!(plan.action, ContinuationAction::HaltFailClosed { .. }) {
            0
        } else {
            pareto
                .and_then(|rep| rep.best().map(|b| b.slot_index))
                .or_else(|| plan.verdict.selected_slot())
                .and_then(|s| frontier.slots()[usize::from(s)])
                .map_or(0, |c| c.effective_cost)
        };
        let tukey_class = self.telemetry_ring.classify_next_cost_spike(next_cost);

        let build_event =
            |committed: bool, next_seq: u64, prev_cost: Option<u32>, prev_dig: Option<u64>| {
                PublicShadowTelemetryEvent::from_public_turn(&PublicTelemetryTurnInput {
                    step_seq: next_seq,
                    ablation_code: profile.stage.code(),
                    tree: &tree,
                    frontier: &frontier,
                    plan: &plan,
                    mediation: mediation.as_ref(),
                    pareto: pareto.as_ref(),
                    partition: partition.as_ref(),
                    prev_effective_cost: prev_cost,
                    prev_prefix_digest: prev_dig,
                    tukey_class,
                    runtime_committed: committed,
                })
            };

        // Preflight cold telemetry sink capacity BEFORE committing irreversible runtime state
        // (`INV-11` atomicity: `runtime_committed: false` is 1 byte longer than `true` in JSON,
        // so checking with `false` conservatively upper-bounds both committed and uncommitted).
        if let Some(ref sink) = self.cold_sink {
            let probe_event = build_event(
                false,
                self.next_step_seq,
                self.prev_effective_cost,
                self.prev_prefix_digest,
            );
            sink.check_capacity(format_telemetry_event_ndjson(&probe_event).len())?;
        }

        // Suppress Runtime commit on HaltFailClosed, pass live request telemetry instead of
        // hardcoded loads, and set `runtime_committed = true` strictly when `TxLifecycleState::Active`.
        let mut runtime_committed = false;
        let halt_fail_closed = matches!(plan.action, ContinuationAction::HaltFailClosed { .. });
        if req.commit_runtime
            && !halt_fail_closed
            && frontier.count() > 0
            && let Some((ref mut rt, focus_id)) = self.runtime
        {
            let deficit_q15 = u16::from(req.root_deficit_q7.min(128))
                .saturating_mul(256)
                .min(32_768);
            let telemetry_src =
                StaticTelemetrySource::new([req.root_pressure_q15.min(32_768), deficit_q15]);
            let mut hop_budget = StepBudget::new(8);
            let commit_out = commit_public_frontier(
                rt,
                &frontier,
                &[focus_id],
                &telemetry_src,
                &mut hop_budget,
                WallClockSec::new(req.now_unix_sec),
                None,
            )?;
            runtime_committed = matches!(commit_out.lifecycle, TxLifecycleState::Active);
        }

        let event = build_event(
            runtime_committed,
            self.next_step_seq,
            self.prev_effective_cost,
            self.prev_prefix_digest,
        );

        let sink_res = if let Some(ref mut sink) = self.cold_sink {
            let line = format_telemetry_event_ndjson(&event);
            sink.emit_ndjson_line(&line).and_then(|()| sink.flush())
        } else {
            Ok(())
        };

        // If runtime was NOT mutated and cold emission failed, abort atomically with zero board
        // state mutation. If runtime WAS already committed and an unexpected post-commit I/O
        // error occurred, complete board state synchronization before propagating the error so
        // board telemetry and attached runtime never desynchronize.
        if let Err(err) = sink_res
            && !runtime_committed
        {
            return Err(err);
        }

        if let Some((entry, fold)) = pending_fold {
            let _ = self.sector_tree.insert_or_evict_oldest(&entry);
            let _ = self.sector_tree.rebalance_out_of_execution();
            self.fold_log.push(&fold);
        }

        self.telemetry_ring.record_public_event(event);
        self.next_step_seq = self.next_step_seq.saturating_add(1);
        if event.decision_kind != liminika_shadow::TelemetryDecisionKind::HaltFailClosed {
            self.prev_effective_cost = Some(event.winner_effective_cost);
        }
        if let Some(ref part) = partition
            && part.allows_shared_prefix_cache()
        {
            self.prev_prefix_digest = Some(part.stable_prefix_digest);
        } else {
            self.prev_prefix_digest = None;
        }

        sink_res?;

        Ok(CompositeTurnOutcome {
            ablation_profile: profile,
            effective_plan,
            event,
            plan,
            mediation,
            pareto,
            partition,
            runtime_committed,
            sector_prior_hit,
            selected_branch_depth,
            selected_branch_slot,
            ranked_branches,
            ranked_branch_count,
        })
    }

    /// Executes an isolated `Confined`-zone shadow turn strictly inside `ConfinedShadowTree`,
    /// `ConfinedSectorTree`, and `ConfinedFoldLog` without touching public telemetry, cold NDJSON
    /// sinks, public sector state, or public sequence counters (`INV-09` 0-bit non-interference).
    ///
    /// When `commit_target` is `Some(space_id)` and a [`Runtime`] is attached, commits the final
    /// surviving confined frontier once onto `space_id` via `commit_confined_frontier`.
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`] or [`KitError::ShadowBridge`] fail-closed.
    pub fn step_confined_isolated(
        &mut self,
        root_spec: &LocalFrameSpec,
        children: &[LocalFrameSpec],
        provider: &dyn ContextProvider,
        commit_target: Option<SpaceId>,
        now_unix_sec: u64,
    ) -> Result<ConfinedContinuationPlan, KitError> {
        let mut confined_sectors = ConfinedSectorTree::new();
        let mut confined_folds = ConfinedFoldLog::new();
        let res = self.step_confined_isolated_with_scratch(
            root_spec,
            children,
            provider,
            commit_target,
            now_unix_sec,
            (&mut confined_sectors, &mut confined_folds),
        );
        confined_sectors.zero_scrub();
        confined_folds.zero_scrub();
        res
    }

    pub(crate) fn step_confined_isolated_with_scratch(
        &mut self,
        root_spec: &LocalFrameSpec,
        children: &[LocalFrameSpec],
        provider: &dyn ContextProvider,
        commit_target: Option<SpaceId>,
        now_unix_sec: u64,
        (confined_sectors, confined_folds): (&mut ConfinedSectorTree, &mut ConfinedFoldLog),
    ) -> Result<ConfinedContinuationPlan, KitError> {
        if self.is_runtime_broadcast_locked() {
            self.broadcast_locked = true;
            confined_sectors.zero_scrub();
            confined_folds.zero_scrub();
            return Err(KitError::Retained(
                RetainedStoreError::BroadcastLockoutActive,
            ));
        }

        let budget =
            derive_expansion_budget(&self.policy, TelemetryHeadroomInput::UNOBSERVED, true)?;
        let mut tree = ConfinedShadowTree::try_new(budget, root_spec, None)?;
        for (idx, child) in children
            .iter()
            .enumerate()
            .take(usize::from(tree.budget().width))
        {
            let _ = tree.expand_child(NodeId::ROOT, idx as u8, child, provider)?;
        }
        let frontier = tree.extract_frontier();
        let plan = decide_confined_continuation(&frontier, &tree.budget())?;

        struct PendingConfinedScratch {
            entry: SectorEntry,
            fold: FoldRecord,
            present: bool,
        }
        impl Drop for PendingConfinedScratch {
            fn drop(&mut self) {
                scrub_slot_in_place(&mut self.entry, SectorEntry::ZEROED);
                scrub_slot_in_place(&mut self.fold, FoldRecord::ZEROED);
                scrub_slot_in_place(&mut self.present, false);
            }
        }
        let mut pending = PendingConfinedScratch {
            entry: SectorEntry::ZEROED,
            fold: FoldRecord::ZEROED,
            present: false,
        };
        if let Some(slot) = plan.verdict().selected_slot()
            && let Some(cand) = frontier.slots()[usize::from(slot)]
        {
            let coord = SectorCoord::from_lineage(cand.lineage);
            pending.entry = SectorEntry::new(
                cand.branch_tag,
                coord.routing_bits(),
                cand.effective_cost,
                cand.lacuna,
                0,
            );
            pending.fold = FoldRecord::new(
                0,
                coord,
                cand.branch_tag,
                cand.lacuna,
                cand.effective_cost,
                [cand.signal.conflict_q7, cand.signal.confidence_q7, 0],
            );
            pending.present = true;
        }

        let halt_fail_closed = matches!(plan.action(), ContinuationAction::HaltFailClosed { .. });
        if let Some(target_space) = commit_target
            && !halt_fail_closed
            && frontier.count() > 0
            && let Some((ref mut rt, _)) = self.runtime
        {
            let telemetry_src = StaticTelemetrySource::new([1_024, 1_024]);
            let mut hop_budget = StepBudget::new(8);
            let _ = commit_confined_frontier(
                rt,
                &frontier,
                &[target_space],
                &telemetry_src,
                &mut hop_budget,
                WallClockSec::new(now_unix_sec),
                None,
            )?;
        }

        if pending.present {
            let _ = confined_sectors.insert_or_evict_oldest(&pending.entry);
            let _ = confined_sectors.rebalance_out_of_execution();
            confined_folds.push(&pending.fold);
        }

        Ok(plan)
    }
}

#[inline]
const fn mount_lane_index(lane: MountLaneKind) -> usize {
    match lane {
        MountLaneKind::Anchor => 0,
        MountLaneKind::Pull => 1,
        MountLaneKind::Deny => 2,
    }
}

fn merge_optional_headroom(a: Option<u8>, b: Option<u8>) -> Option<u8> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

fn derive_board_budget(
    policy: &ExpansionPolicy,
    runtime: Option<&(Runtime, SpaceId)>,
    req: &CompositeTurnRequest,
) -> Result<liminika_shadow::ExpansionBudget, KitError> {
    let host_axis = req.host_axis;
    if let Some(axis) = host_axis {
        axis.validate()?;
    }

    let req_observed = req.root_pressure_q15 > 0
        || req.root_deficit_q7 > 0
        || req.root_observed_pressure
        || req.root_ceiling_or_fault;
    let req_headroom = if req.root_ceiling_or_fault {
        Some(0)
    } else if req_observed {
        let p_q7 = (req.root_pressure_q15.min(32_768) >> 8) as u8;
        let worst_load = p_q7.max(req.root_deficit_q7.min(128));
        Some(128u8.saturating_sub(worst_load))
    } else {
        None
    };
    let host_headroom = host_axis.and_then(|a| a.effective_headroom_q7());
    let combined_req_headroom = merge_optional_headroom(req_headroom, host_headroom);
    let host_bound_summary = host_axis.and_then(|a| a.bound_summary);
    let host_observed = host_axis.is_some_and(|a| a.has_control_signal());
    let req_pressured = req.root_observed_pressure
        || req.root_ceiling_or_fault
        || req.root_pressure_q15 >= 22_000
        || host_axis.is_some_and(|a| a.any_observed_pressure || a.ceiling_or_fault)
        || combined_req_headroom.is_some_and(|h| h <= policy.tight_headroom_q7);

    if let Some((rt, _)) = runtime {
        let view = rt.whole_view(TelemetryScope::PublicOnly);
        if !req_observed && !host_observed {
            return Ok(derive_budget_from_whole_view(policy, &view, None, false)?);
        }
        let merged_headroom = merge_optional_headroom(
            view.axis_telemetry().observed_tightest_headroom_q7(),
            combined_req_headroom,
        );
        let tel = TelemetryHeadroomInput {
            observed_headroom_q7: merged_headroom,
            any_observed_pressure: view.axis_telemetry().any_observed_pressure() || req_pressured,
            bound_summary: host_bound_summary,
        };
        return Ok(derive_expansion_budget(policy, tel, false)?);
    }

    let tel = TelemetryHeadroomInput {
        observed_headroom_q7: combined_req_headroom,
        any_observed_pressure: req_pressured,
        bound_summary: host_bound_summary,
    };
    Ok(derive_expansion_budget(policy, tel, false)?)
}

/// Single-source-of-truth public `Sector` key and full depth-4 [`SectorCoord`] shared identically
/// by `Sector` 4-Tree writes and `InExecution` reads so routing stays invariant across splits.
#[inline]
fn derive_public_sector_key_and_coord(
    locality_sig: u32,
    mediation: Option<&MediationVerdict>,
) -> (u32, SectorCoord) {
    let raw_key = mediation.map_or(locality_sig, |m| locality_sig ^ m.locality_sig);
    let key = if raw_key == 0 { 1 } else { raw_key };
    let coord = SectorCoord::from_digest(key, SECTOR_MAX_DEPTH).unwrap_or(SectorCoord::ROOT);
    (key, coord)
}

fn query_public_sector_prior(
    sector_tree: &PublicSectorTree,
    fold_log: &PublicFoldLog,
    locality_sig: u32,
    mediation: Option<&MediationVerdict>,
) -> (bool, u8) {
    let (sector_key, coord) = derive_public_sector_key_and_coord(locality_sig, mediation);
    let leaf = sector_tree.in_execution_view().lookup_leaf(coord);
    let mut hit = false;
    let mut max_friction = 0u8;
    for entry in leaf.entries.iter().take(usize::from(leaf.entry_count)) {
        if entry.key_digest == sector_key {
            hit = true;
            if entry.lacuna.code() == LACUNA_CODE_EXTERIOR {
                max_friction = max_friction.max(24);
            }
        }
    }
    if hit {
        let mut ring_buf = [FoldRecord::ZEROED; FOLD_RING_CAPACITY];
        let n = fold_log.copy_chronological(&mut ring_buf);
        for rec in ring_buf.iter().take(n) {
            if rec.sector_coord == coord {
                max_friction = max_friction.max(rec.friction_q7);
            }
        }
    }
    (hit, max_friction)
}

fn resolve_selected_branch_coords(
    tree: &PublicShadowTree,
    frontier: &liminika_shadow::PublicFrontier,
    plan: &PublicContinuationPlan,
    pareto: Option<&PublicParetoReport>,
) -> (
    u8,
    Option<u8>,
    [(u8, u8); SHADOW_TREE_MAX_WIDTH as usize],
    u8,
) {
    let mut ranked = [(0u8, 0u8); SHADOW_TREE_MAX_WIDTH as usize];
    let mut ranked_count = 0u8;

    let slot_to_coord = |frontier_slot: u8| -> Option<(u8, u8)> {
        let cand = frontier.slots().get(usize::from(frontier_slot))?.as_ref()?;
        let rec = tree.node(cand.node_id)?;
        Some((rec.depth, rec.slot_index))
    };

    if matches!(plan.action, ContinuationAction::HaltFailClosed { .. }) {
        return (0, None, ranked, 0);
    }

    if let Some(rep) = pareto {
        for entry in rep.ranked() {
            if usize::from(ranked_count) >= ranked.len() {
                break;
            }
            if let Some(pair) = slot_to_coord(entry.slot_index) {
                ranked[usize::from(ranked_count)] = pair;
                ranked_count += 1;
            }
        }
        if ranked_count > 0 {
            let (d, s) = ranked[0];
            return (d, Some(s), ranked, ranked_count);
        }
    }

    match plan.action {
        ContinuationAction::SpeculativeContinue { winner_slot, .. } => {
            if let Some((d, s)) = slot_to_coord(winner_slot) {
                ranked[0] = (d, s);
                return (d, Some(s), ranked, 1);
            }
            (0, None, ranked, 0)
        }
        ContinuationAction::BoundedSynthesis {
            input_slots,
            input_count,
            ..
        } => {
            for slot_opt in input_slots.iter().take(usize::from(input_count)) {
                if let Some(fslot) = *slot_opt
                    && usize::from(ranked_count) < ranked.len()
                    && let Some(pair) = slot_to_coord(fslot)
                {
                    ranked[usize::from(ranked_count)] = pair;
                    ranked_count += 1;
                }
            }
            if ranked_count > 0 {
                let (d, s) = ranked[0];
                (d, Some(s), ranked, ranked_count)
            } else {
                (0, None, ranked, 0)
            }
        }
        ContinuationAction::HaltFailClosed { .. } => (0, None, ranked, 0),
    }
}

fn build_partition_items(
    req: &CompositeTurnRequest,
    mounted_fragments: &[[Option<UndirectedFragment>; MAX_MOUNT_FRAGMENTS_PER_LANE]; 3],
    mediation: Option<&MediationVerdict>,
) -> Vec<PartitionItem> {
    let mut items = Vec::with_capacity(12);
    let mut next_id = 1u32;

    // Include persistently mounted Deny/Anchor/Pull fragments alongside turn-scoped
    // fragments, and never fabricate a phantom Anchor when none exists.
    for frag in mounted_fragments[mount_lane_index(MountLaneKind::Deny)]
        .iter()
        .flatten()
        .chain(req.deny_fragment.iter())
    {
        items.push(PartitionItem {
            item_id: next_id,
            lane: EffectiveLaneKind::Deny,
            cost: u32::from(frag.unit_count()).clamp(1, 48),
            content_digest64: frag.content_digest64(),
            cache_stable: true,
            priority_rank: 0,
        });
        next_id += 1;
    }
    for frag in mounted_fragments[mount_lane_index(MountLaneKind::Anchor)]
        .iter()
        .flatten()
        .chain(req.anchor_fragment.iter())
    {
        items.push(PartitionItem {
            item_id: next_id,
            lane: EffectiveLaneKind::Anchor,
            cost: u32::from(frag.unit_count()).clamp(1, 128),
            content_digest64: frag.content_digest64(),
            cache_stable: true,
            priority_rank: 1,
        });
        next_id += 1;
    }
    for frag in mounted_fragments[mount_lane_index(MountLaneKind::Pull)]
        .iter()
        .flatten()
        .chain(req.pull_fragment.iter())
    {
        items.push(PartitionItem {
            item_id: next_id,
            lane: EffectiveLaneKind::Pull,
            cost: u32::from(frag.unit_count()).clamp(1, 64),
            content_digest64: frag.content_digest64(),
            cache_stable: false,
            priority_rank: 2,
        });
        next_id += 1;
    }
    if let Some(med) = mediation {
        items.push(PartitionItem {
            item_id: next_id,
            lane: EffectiveLaneKind::Mediate,
            cost: u32::from(med.friction_q7).clamp(1, 32),
            content_digest64: u64::from(med.locality_sig),
            cache_stable: false,
            priority_rank: 3,
        });
    }
    items
}

fn build_root_spec(
    req: &CompositeTurnRequest,
    mediation: Option<&MediationVerdict>,
    use_external_score: bool,
) -> LocalFrameSpec {
    let mut signal = match mediation {
        Some(med) => {
            let mut s = med.to_observation_signal(req.root_confidence_q7);
            if req.locality_sig != 0 {
                s.locality_sig = req.locality_sig ^ med.locality_sig;
            }
            if req.root_conflict_q7 > s.conflict_q7 {
                s.conflict_q7 = req.root_conflict_q7;
            }
            s.deficit_q7 = req.root_deficit_q7;
            s.pressure_q15 = req.root_pressure_q15;
            s
        }
        None => ObservationSignal {
            locality_sig: if req.locality_sig == 0 {
                1
            } else {
                req.locality_sig
            },
            pressure_q15: req.root_pressure_q15,
            conflict_q7: req.root_conflict_q7,
            deficit_q7: req.root_deficit_q7,
            confidence_q7: req.root_confidence_q7,
            observed: true,
            policy_tag: 0,
            restrict_mask: 0,
            external_fault: false,
            external_score: ExternalScoreSlot::NEUTRAL,
        },
    };
    if use_external_score {
        signal.external_score = req.root_external_score;
    }
    if req.untrusted_ingress {
        signal = signal.with_untrusted_in();
    }
    LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0001,
            read: 0b0001,
            write: 0,
        },
        signal,
        base_cost: req.root_base_cost,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    }
}

fn build_branch_spec(
    locality_sig: u32,
    branch: &CompositeBranchInput,
    use_external_score: bool,
    untrusted_ingress: bool,
) -> LocalFrameSpec {
    let mut signal = if branch.unobserved {
        ObservationSignal::unobserved(locality_sig)
    } else {
        ObservationSignal {
            locality_sig,
            pressure_q15: branch.pressure_q15,
            conflict_q7: branch.conflict_q7,
            deficit_q7: branch.deficit_q7,
            confidence_q7: branch.confidence_q7,
            observed: true,
            policy_tag: 0,
            restrict_mask: 0,
            external_fault: false,
            external_score: ExternalScoreSlot::NEUTRAL,
        }
    };
    if use_external_score {
        signal.external_score = branch.external_score;
    }
    if untrusted_ingress {
        signal = signal.with_untrusted_in();
    }
    LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0001,
            read: 0b0001,
            write: 0,
        },
        signal,
        base_cost: branch.base_cost,
        is_required_guard: false,
        is_vetoed: branch.is_vetoed,
        is_masked: branch.is_masked,
        weak_evidence: branch.weak_evidence,
    }
}
