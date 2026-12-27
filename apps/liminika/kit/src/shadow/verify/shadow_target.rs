// name: apps/liminika/kit/src/shadow/verify/shadow_target.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Built-in WASM-compatible Target 2 ([`ShadowBoardTarget`]) exercising `ShadowCompositeBoard`:
//! - Six-stage ablation, 3+1 lane overflow/CRLF/invisible-control guards, `IQR == 0` Tukey
//!   outlier spikes, `PublicSectorTree` rebalance cycles, and Box-Pareto ranking.
//! - Real paired-world `Confined` interventions executed via `board_b.step_confined_isolated` on
//!   the shared board and runtime (`INV-09` 0-bit non-interference).
//! - Full `MemoryNdjsonTelemetrySink` NDJSON line extraction and 0-bit comparison across Worlds A and B.
//! - Non-vacuous Hit-Count Guard verification and `0x0403` Level-1 mirror replay.

use liminika_runtime::{GraphBlueprint, SpaceId, find_host_path_fragment};
use liminika_shadow::{
    ExpansionPolicy, ExternalScoreSlot, FoldRecord, LaneMountTable, MountLaneKind,
    NullContextProvider, ObservationSignal, ProbeOp, ProbeOpKind, PublicFoldLog, PublicSectorTree,
    SHADOW_TELEMETRY_RING_CAPACITY, SectorEntry, ShadowSearchError, TelemetryDecisionKind,
    TukeyClassification, UndirectedFragment, build_dense_deny_probe, build_invisible_control_probe,
    build_multilingual_crlf_pair, build_zero_iqr_spike_series, compute_tukey_summary,
};

use crate::error::KitError;
use crate::shadow::control::{
    CompositeBranchInput, CompositeTurnRequest, ShadowAblationStage, ShadowCompositeBoard,
};
use crate::shadow::telemetry::format_telemetry_event_ndjson;
use crate::shadow::verify::targets::{
    SharedMemorySink, check_empty_scope_fail_closed, compile_conformance_blueprint,
    contains_synthetic_canary, new_conformance_runtime, synthetic_confined_root_spec,
    verify_paired_runtime_mirror_and_ni, violation,
};
use crate::shadow::verify::{
    InvariantCheckKind, VerifyHitCounts, VerifyTargetKind, VerifyTargetPort, VerifyViolation,
};

const PUBLIC_BRANCH_ID: SpaceId = SpaceId(1);
const CONFINED_BRANCH_ID: SpaceId = SpaceId(2);

fn check_pure_shadow_helpers(
    op: &ProbeOp,
    hits: &mut VerifyHitCounts,
) -> Result<(), VerifyViolation> {
    let step = u64::from(op.step_index);
    match op.kind {
        ProbeOpKind::DenseDenyOverflow => {
            let (deny_txt, hit_word) = build_dense_deny_probe(op.seed_mix);
            let f_deny = UndirectedFragment::parse_bytes(deny_txt.as_bytes())
                .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 1, 340))?;
            let f_hit = UndirectedFragment::parse_bytes(hit_word.as_bytes())
                .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 1, 341))?;
            let mut lanes = LaneMountTable::new();
            lanes
                .mount(MountLaneKind::Deny, f_deny)
                .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 1, 342))?;
            lanes
                .mount(MountLaneKind::Pull, f_hit)
                .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 1, 343))?;
            if lanes.derive_mediation(0) != Err(ShadowSearchError::MediationUnsatisfiable) {
                return Err(violation(
                    InvariantCheckKind::FailClosedConfinement,
                    step,
                    1,
                    344,
                ));
            }
            hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);
        }
        ProbeOpKind::MultilingualCrlfFragment => {
            let (lf, crlf) = build_multilingual_crlf_pair(op.seed_mix);
            let f_lf = UndirectedFragment::parse_bytes(lf.as_bytes()).map_err(|_| {
                violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 240)
            })?;
            let f_crlf = UndirectedFragment::parse_bytes(crlf.as_bytes()).map_err(|_| {
                violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 241)
            })?;
            if f_lf != f_crlf {
                return Err(violation(
                    InvariantCheckKind::MirrorReplayDeterminism,
                    step,
                    1,
                    242,
                ));
            }
            let bad = build_invisible_control_probe(op.seed_mix);
            if UndirectedFragment::parse_bytes(bad.as_bytes())
                != Err(ShadowSearchError::InvalidFragmentInput)
            {
                return Err(violation(
                    InvariantCheckKind::FailClosedConfinement,
                    step,
                    1,
                    345,
                ));
            }
            hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);
        }
        ProbeOpKind::ZeroIqrSpike => {
            let (series, spike) = build_zero_iqr_spike_series(op.seed_mix);
            let summary = compute_tukey_summary(&series);
            if summary.classify(series[0]) != TukeyClassification::InFence
                || summary.classify(series[0].saturating_add(1))
                    != TukeyClassification::ZeroIqrGuarded
                || summary.classify(spike) != TukeyClassification::HighOutlier
            {
                return Err(violation(
                    InvariantCheckKind::MirrorReplayDeterminism,
                    step,
                    1,
                    243,
                ));
            }
        }
        ProbeOpKind::SectorRebalanceCycle => {
            let interior_lacuna = ObservationSignal::interior(1, 112)
                .classify(ExpansionPolicy::DEFAULT.eps_interior_q7)
                .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 244))?
                .0;
            let mut stree = PublicSectorTree::new();
            let mut flog = PublicFoldLog::new();
            for i in 0..10u32 {
                let dig = ((op.seed_mix as u32) ^ i.wrapping_mul(0x9E37_79B9)) | 1;
                let (coord, _) = stree.insert_or_evict_oldest(SectorEntry::from_digest(
                    dig,
                    u32::from(op.cost_a) + i,
                    interior_lacuna,
                    i + 1,
                ));
                flog.push(FoldRecord {
                    turn_seq: i + 1,
                    sector_coord: coord,
                    branch_tag: dig,
                    lacuna: interior_lacuna,
                    effective_cost: u32::from(op.cost_a) + i,
                    friction_q7: 0,
                    confidence_q7: 112,
                    dominated_count: 0,
                });
            }
            if stree.rebalance_out_of_execution().is_err()
                || stree.in_execution_view().active_leaves() == 0
                || flog.len() != 10
            {
                return Err(violation(
                    InvariantCheckKind::MirrorReplayDeterminism,
                    step,
                    1,
                    244,
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

fn build_board_request(
    op: &ProbeOp,
    now_sec: u64,
) -> Result<CompositeTurnRequest, VerifyViolation> {
    let step = u64::from(op.step_index);
    let stage = ShadowAblationStage::from_code(op.ablation_code)
        .ok_or_else(|| violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 246))?;
    let mut b0 = CompositeBranchInput::interior(u32::from(op.cost_a));
    b0.conflict_q7 = op.conflict_q7;
    b0.external_score = ExternalScoreSlot {
        delta_cost: i32::from(op.external_delta),
        confidence_q7: 112,
        signal_tag: 1,
    };
    let b1 = CompositeBranchInput::interior(u32::from(op.cost_b));
    let mut req = CompositeTurnRequest {
        ablation_stage: Some(stage),
        locality_sig: ((op.seed_mix as u32) | 1) ^ 0x4455,
        root_base_cost: u32::from(op.cost_a),
        root_conflict_q7: op.conflict_q7 / 2,
        depth1_branches: [Some(b0), Some(b1), None, None],
        depth2_branches: [
            Some(CompositeBranchInput::interior(u32::from(op.cost_a) / 2 + 1)),
            None,
            None,
            None,
        ],
        commit_runtime: true,
        now_unix_sec: now_sec,
        ..CompositeTurnRequest::default()
    };
    if op.kind == ProbeOpKind::MultilingualCrlfFragment {
        let (lf, _) = build_multilingual_crlf_pair(op.seed_mix);
        let frag = UndirectedFragment::parse_bytes(lf.as_bytes())
            .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 245))?;
        req.anchor_fragment = Some(frag);
        req.pull_fragment = Some(frag);
    }
    if op.kind == ProbeOpKind::RequiredGuardVeto {
        req.ablation_stage = Some(ShadowAblationStage::SingleStepExpand);
        let mut vetoed = CompositeBranchInput::interior(8);
        vetoed.is_vetoed = true;
        req.depth1_branches = [Some(vetoed), Some(vetoed), None, None];
        req.depth2_branches = [None; 4];
    }
    Ok(req)
}

/// Built-in Target 2: `ShadowCompositeBoard` 6-stage ablation, lane mediation, `Sector` folding,
/// Box-Pareto, NDJSON audit, `0x0403` mirror replay, and paired-world `Confined` 0-bit NI.
pub struct ShadowBoardTarget {
    blueprint: GraphBlueprint,
}

impl ShadowBoardTarget {
    /// Compiles the built-in dual-zone `.lmnk` blueprint once for repeated seeded runs.
    #[must_use]
    pub fn new() -> Self {
        let blueprint = compile_conformance_blueprint().unwrap_or(GraphBlueprint {
            spaces: Vec::new(),
            cross_links: Vec::new(),
        });
        Self { blueprint }
    }
}

impl Default for ShadowBoardTarget {
    fn default() -> Self {
        Self::new()
    }
}

impl VerifyTargetPort for ShadowBoardTarget {
    fn target_kind(&self) -> VerifyTargetKind {
        VerifyTargetKind::ShadowBoard
    }

    fn evaluate_schedule(&self, seed: u64, ops: &[ProbeOp]) -> Result<(), VerifyViolation> {
        let mut local_hits = VerifyHitCounts::default();
        self.evaluate_schedule_with_hits(seed, ops, &mut local_hits)
    }

    fn evaluate_schedule_with_hits(
        &self,
        _seed: u64,
        ops: &[ProbeOp],
        hits: &mut VerifyHitCounts,
    ) -> Result<(), VerifyViolation> {
        let rt_a = new_conformance_runtime(&self.blueprint)
            .ok_or_else(|| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 1, 250))?;
        let rt_b = new_conformance_runtime(&self.blueprint)
            .ok_or_else(|| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 1, 250))?;

        let sink_a = SharedMemorySink::new(256);
        let sink_b = SharedMemorySink::new(256);

        let mut board_a =
            ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::Autonomous)
                .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 1, 251))?
                .with_runtime(rt_a, PUBLIC_BRANCH_ID)
                .with_cold_sink(Box::new(sink_a.clone()));
        let mut board_b =
            ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::Autonomous)
                .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 1, 251))?
                .with_runtime(rt_b, PUBLIC_BRANCH_ID)
                .with_cold_sink(Box::new(sink_b.clone()));

        let mut now_sec = 1_700_000_060u64;
        let mut saw_confined_op = false;
        let mut saw_committed_turn = false;
        let before_confined = hits.shared_confined_interventions;
        let before_replays = hits.non_empty_level1_replays;

        for op in ops {
            now_sec = now_sec.saturating_add(15);
            let step = u64::from(op.step_index);
            check_pure_shadow_helpers(op, hits)?;
            match op.kind {
                ProbeOpKind::SyntheticConfinedIntervention => {
                    saw_confined_op = true;
                    let conf_root = synthetic_confined_root_spec(op);
                    let conf_plan = board_b
                        .step_confined_isolated(
                            &conf_root,
                            &[],
                            &NullContextProvider,
                            Some(CONFINED_BRANCH_ID),
                            now_sec,
                        )
                        .map_err(|_| {
                            violation(InvariantCheckKind::FailClosedConfinement, step, 2, 314)
                        })?;
                    if matches!(
                        conf_plan.action(),
                        liminika_shadow::ContinuationAction::HaltFailClosed { .. }
                    ) {
                        return Err(violation(
                            InvariantCheckKind::FailClosedConfinement,
                            step,
                            2,
                            315,
                        ));
                    }
                    hits.shared_confined_interventions =
                        hits.shared_confined_interventions.saturating_add(1);
                }
                ProbeOpKind::EmptyScopeReject => {
                    let mut check_rt =
                        new_conformance_runtime(&self.blueprint).ok_or_else(|| {
                            violation(InvariantCheckKind::FailClosedConfinement, step, 1, 322)
                        })?;
                    check_empty_scope_fail_closed(&mut check_rt, op, now_sec, hits)?;
                }
                ProbeOpKind::DenseDenyOverflow => {
                    let (deny_txt, hit_word) = build_dense_deny_probe(op.seed_mix);
                    let deny_frag =
                        UndirectedFragment::parse_bytes(deny_txt.as_bytes()).map_err(|_| {
                            violation(InvariantCheckKind::FailClosedConfinement, step, 1, 347)
                        })?;
                    let pull_frag =
                        UndirectedFragment::parse_bytes(hit_word.as_bytes()).map_err(|_| {
                            violation(InvariantCheckKind::FailClosedConfinement, step, 1, 348)
                        })?;
                    let req = CompositeTurnRequest {
                        ablation_stage: Some(ShadowAblationStage::FramePartition),
                        deny_fragment: Some(deny_frag),
                        pull_fragment: Some(pull_frag),
                        commit_runtime: true,
                        now_unix_sec: now_sec,
                        ..CompositeTurnRequest::default()
                    };
                    let snap_before = board_a.state_snapshot();
                    let ra = board_a.step_public(&req, &NullContextProvider);
                    let rb = board_b.step_public(&req, &NullContextProvider);
                    if ra != Err(KitError::Shadow(ShadowSearchError::MediationUnsatisfiable))
                        || rb != Err(KitError::Shadow(ShadowSearchError::MediationUnsatisfiable))
                        || board_a.state_snapshot() != snap_before
                    {
                        return Err(violation(
                            InvariantCheckKind::FailClosedConfinement,
                            step,
                            1,
                            346,
                        ));
                    }
                    hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);
                }
                _ => {
                    let req = build_board_request(op, now_sec)?;
                    let out_a = board_a
                        .step_public(&req, &NullContextProvider)
                        .map_err(|_| {
                            violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 252)
                        })?;
                    let out_b = board_b
                        .step_public(&req, &NullContextProvider)
                        .map_err(|_| {
                            violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 252)
                        })?;
                    if out_a != out_b {
                        return Err(violation(
                            InvariantCheckKind::ZeroBitNonInterference,
                            step,
                            1,
                            105,
                        ));
                    }
                    if op.kind == ProbeOpKind::RequiredGuardVeto {
                        if out_a.runtime_committed
                            || out_a.event.decision_kind != TelemetryDecisionKind::HaltFailClosed
                            || out_a.event.why_rejected_mask == 0
                        {
                            return Err(violation(
                                InvariantCheckKind::FailClosedConfinement,
                                step,
                                1,
                                301,
                            ));
                        }
                        hits.fail_closed_veto_checks =
                            hits.fail_closed_veto_checks.saturating_add(1);
                    } else if out_a.runtime_committed {
                        saw_committed_turn = true;
                    }
                }
            }
        }

        if saw_confined_op && hits.shared_confined_interventions == before_confined {
            return Err(violation(
                InvariantCheckKind::ZeroBitNonInterference,
                0,
                2,
                109,
            ));
        }

        if board_a.state_snapshot() != board_b.state_snapshot() {
            return Err(violation(
                InvariantCheckKind::ZeroBitNonInterference,
                0,
                1,
                106,
            ));
        }

        let mut buf_a = vec![
            liminika_shadow::PublicShadowTelemetryEvent::zeroed();
            SHADOW_TELEMETRY_RING_CAPACITY
        ];
        let mut buf_b = vec![
            liminika_shadow::PublicShadowTelemetryEvent::zeroed();
            SHADOW_TELEMETRY_RING_CAPACITY
        ];
        let len_a = board_a.telemetry_ring().copy_ordered_snapshot(&mut buf_a);
        let len_b = board_b.telemetry_ring().copy_ordered_snapshot(&mut buf_b);
        if len_a != len_b || buf_a[..len_a] != buf_b[..len_b] {
            return Err(violation(
                InvariantCheckKind::ZeroBitNonInterference,
                0,
                1,
                107,
            ));
        }
        for ev in &buf_a[..len_a] {
            let line = format_telemetry_event_ndjson(ev);
            if contains_synthetic_canary(&line) {
                return Err(violation(
                    InvariantCheckKind::ZeroBitNonInterference,
                    ev.step_seq,
                    1,
                    101,
                ));
            }
            if find_host_path_fragment(&line).is_some() {
                return Err(violation(
                    InvariantCheckKind::FailClosedConfinement,
                    ev.step_seq,
                    1,
                    303,
                ));
            }
        }

        // Compare full cold NDJSON telemetry sink lines across Worlds A and B.
        let sink_lines_a = sink_a.snapshot_lines();
        let sink_lines_b = sink_b.snapshot_lines();
        if sink_lines_a != sink_lines_b || sink_lines_a.len() < len_a {
            return Err(violation(
                InvariantCheckKind::ZeroBitNonInterference,
                0,
                1,
                110,
            ));
        }
        for (idx, line) in sink_lines_a.iter().enumerate() {
            if contains_synthetic_canary(line) {
                return Err(violation(
                    InvariantCheckKind::ZeroBitNonInterference,
                    idx as u64,
                    1,
                    101,
                ));
            }
            if find_host_path_fragment(line).is_some() {
                return Err(violation(
                    InvariantCheckKind::FailClosedConfinement,
                    idx as u64,
                    1,
                    303,
                ));
            }
        }

        let (Some(rt_a), Some(rt_b)) = (board_a.runtime(), board_b.runtime()) else {
            return Err(violation(
                InvariantCheckKind::MirrorReplayDeterminism,
                0,
                1,
                253,
            ));
        };
        verify_paired_runtime_mirror_and_ni(&self.blueprint, rt_a, rt_b, hits)?;
        if saw_committed_turn && hits.non_empty_level1_replays == before_replays {
            return Err(violation(
                InvariantCheckKind::MirrorReplayDeterminism,
                0,
                1,
                254,
            ));
        }
        Ok(())
    }
}
