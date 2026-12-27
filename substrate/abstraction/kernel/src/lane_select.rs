// name: substrate/abstraction/kernel/src/lane_select.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-lane safe routing (`select_best_lane`) enforcing 3-Way Turn-Taint TCAM and
//! egress confinement (`0 alloc`, `0 float`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use liminika_liminal::{
    MAX_POLICY_CLAUSES, MAX_PORTS, MAX_TAG_CLAUSES, POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY,
    PolicyEvalReport, PolicyTag, Q7_MAX, ScopeFrame, eval_policy_masked, eval_tag_clauses_masked,
    restrict_blocks_egress,
};

use crate::invariants::{LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, MAX_LANES, NO_LANE_SELECTED};
use crate::topology::SpaceTopology;

/// Pre-scanned bitmasks of enabled (`watch_mask != 0`) policy clauses for sparse evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ActiveClauseMasks {
    /// 16-bit mask of enabled `PolicyClause` entries.
    pub policy_mask: u16,
    /// 8-bit mask of enabled `TagClause` entries.
    pub tag_mask: u8,
}

impl ActiveClauseMasks {
    /// Scans `topology` once to build enabled-clause bitmasks.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn scan(topology: &SpaceTopology) -> Self {
        let mut policy_mask = 0u16;
        let mut i = 0usize;
        while i < MAX_POLICY_CLAUSES {
            if topology.policy_clauses[i].watch_mask != 0 {
                policy_mask |= 1u16 << i;
            }
            i += 1;
        }
        let mut tag_mask = 0u8;
        let mut t = 0usize;
        while t < MAX_TAG_CLAUSES {
            if topology.tag_clauses[t].watch_mask != 0 {
                tag_mask |= 1u8 << t;
            }
            t += 1;
        }
        Self {
            policy_mask,
            tag_mask,
        }
    }

    /// Evaluates stage-1 member-mask clauses and stage-2 tag clauses over a concrete candidate
    /// `wiring` and `turn_taint_tags` (3-Way Turn-Taint TCAM).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn eval_with_turn_taint(
        self,
        topology: &SpaceTopology,
        wiring: u16,
        eff_tags: &[PolicyTag; MAX_PORTS],
        turn_taint_tags: PolicyTag,
    ) -> PolicyEvalReport {
        eval_policy_masked(
            wiring,
            eff_tags,
            turn_taint_tags,
            &topology.policy_clauses,
            &topology.tag_clauses,
            (self.policy_mask, self.tag_mask),
        )
    }

    /// Evaluates strictly stage-2 tag-union clauses sparsely over `turn_taint_tags` without
    /// fabricating a dummy candidate port wiring for stage-1 member-mask `policy_clauses`.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn eval_tag_clauses_for_turn_taint(
        self,
        topology: &SpaceTopology,
        turn_taint_tags: PolicyTag,
    ) -> PolicyEvalReport {
        eval_tag_clauses_masked(turn_taint_tags, &topology.tag_clauses, self.tag_mask)
    }
}

/// Safe wiring resolution outcome after policy and egress confinement checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DropResolution {
    /// Final legal port wiring mask.
    pub resolved_mask: u16,
    /// Ports dropped by policy or egress vetoes (disjoint from `resolved_mask`).
    pub dropped_mask: u16,
    /// Ports blocked specifically by egress confinement.
    pub egress_blocked_mask: u16,
    /// `true` when a legal lane survived safety checks.
    pub feasible: bool,
}

/// Output of single-lane safe routing (`k <= 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneSelection {
    /// Winning legal primary lane (`0..8`) or [`NO_LANE_SELECTED`].
    pub primary_lane: u8,
    /// 8-bit bitmask of the adopted lane (`0` or one-hot `1 << primary_lane`).
    pub active_lane_mask: u8,
    /// Candidate union wiring mask across evaluated eligible lanes before veto drops.
    pub candidate_mask: u16,
    /// Final safe port wiring and drop summary.
    pub drop_res: DropResolution,
    /// TCAM [`PolicyEvalReport`] for the winning lane (or last vetoed candidate).
    pub policy_report: PolicyEvalReport,
    /// `true` when a lane was adopted and carries `LANE_FLAG_BYPASS_OK`.
    pub bypass_ok: bool,
    /// `true` when any candidate lane or scope write triggered egress confinement veto.
    pub any_lane_egress_vetoed: bool,
    /// Union of `PolicyClause` bitmasks violated across any vetoed eligible lane.
    pub dropped_clause_mask: u16,
    /// Union of `TagClause` bitmasks violated across any vetoed eligible lane.
    pub dropped_tag_violation_mask: u8,
}

impl LaneSelection {
    /// Returns an empty fail-closed [`LaneSelection`].
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            primary_lane: NO_LANE_SELECTED,
            active_lane_mask: 0,
            candidate_mask: 0,
            drop_res: DropResolution {
                resolved_mask: 0,
                dropped_mask: 0,
                egress_blocked_mask: 0,
                feasible: false,
            },
            policy_report: PolicyEvalReport::unverified(),
            bypass_ok: false,
            any_lane_egress_vetoed: false,
            dropped_clause_mask: 0,
            dropped_tag_violation_mask: 0,
        }
    }

    /// Returns `true` when a single legal routing lane was adopted (`k == 1`).
    #[inline(always)]
    #[must_use]
    pub const fn is_selected(&self) -> bool {
        self.active_lane_mask != 0
    }
}

/// Precomputes loop-invariant directed write-egress violation for `scope` once per turn.
#[inline(always)]
#[must_use]
pub(crate) const fn scope_write_egress_violation(
    scope: ScopeFrame,
    eff_restricts: &[u8; MAX_PORTS],
    eff_tags: &[PolicyTag; MAX_PORTS],
) -> (bool, u16) {
    if !scope.blocks_write_egress(eff_restricts, eff_tags) {
        return (false, 0);
    }
    let mut egress_ports = 0u16;
    let mut sw = scope.write_mask;
    while sw != 0 {
        let i = sw.trailing_zeros() as usize;
        sw &= sw - 1;
        if eff_tags[i].has_any(POLICY_TAG_EGRESS_SINK) {
            egress_ports |= 1u16 << i;
        }
    }
    (true, egress_ports)
}

/// Checks whether a candidate wiring or `LANE_FLAG_EGRESS_PATH` lane violates egress confinement
/// given the hoisted scope check and accumulated turn taint.
#[inline(always)]
#[must_use]
pub(crate) const fn violates_egress_confinement(
    wiring: u16,
    lane_flags: u8,
    scope_blocks_egress: bool,
    scope_egress_mask: u16,
    eff_restricts: &[u8; MAX_PORTS],
    eff_tags: &[PolicyTag; MAX_PORTS],
    turn_read_taint_blocks_egress: bool,
) -> (bool, u16) {
    let mut wiring_blocks = turn_read_taint_blocks_egress;
    let mut egress_ports = scope_egress_mask;
    let mut w = wiring;
    while w != 0 {
        let i = w.trailing_zeros() as usize;
        w &= w - 1;
        if restrict_blocks_egress(eff_restricts[i]) || eff_tags[i].has_any(POLICY_TAG_LOCAL_ONLY) {
            wiring_blocks = true;
        }
        if eff_tags[i].has_any(POLICY_TAG_EGRESS_SINK) {
            egress_ports |= 1u16 << i;
        }
    }
    let lane_is_egress = (lane_flags & LANE_FLAG_EGRESS_PATH) != 0;
    if lane_is_egress && wiring_blocks && egress_ports == 0 {
        egress_ports = wiring;
    }
    let blocked = (wiring_blocks && (egress_ports != 0 || lane_is_egress)) || scope_blocks_egress;
    (blocked, if blocked { egress_ports } else { 0 })
}

/// Borrowed turn context supplied to [`select_best_lane`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct LaneSelectContext<'a> {
    /// Bitmask of active ports with observed [`liminika_liminal::Lacuna`] readings.
    pub observed_port_mask: u16,
    /// Merged per-port policy tags (`static | observed`).
    pub eff_tags: &'a [PolicyTag; MAX_PORTS],
    /// Merged per-port upward-taint restriction masks.
    pub eff_restricts: &'a [u8; MAX_PORTS],
    /// Optional external per-lane scores in Q0.7 (`0..=127`).
    pub lane_scores_q7: &'a [u8; MAX_LANES],
    /// Stage-4 verified junction support per lane in Q0.7 (`0..=127`).
    pub junction_lane_boost_q7: &'a [u8; MAX_LANES],
    /// Collapsed turn-level observed [`PolicyTag`] union (3-Way Turn-Taint TCAM).
    pub turn_taint_tags: PolicyTag,
    /// `true` when any read/observed turn input carries `LOCAL_ONLY | NO_EGRESS`.
    pub turn_read_taint_blocks_egress: bool,
    /// Precomputed `scope.blocks_write_egress` result hoisted once per turn.
    pub scope_blocks_egress: bool,
    /// Precomputed write-egress sink bitmask when `scope_blocks_egress` is `true`.
    pub scope_egress_mask: u16,
    /// `true` when any active port observation carries `PORT_OBS_FLAG_VETOED`.
    pub any_obs_vetoed: bool,
}

/// Selects at most one (`k <= 1`) highest-scoring legal lane satisfying BOTH 3-Way Turn-Taint
/// TCAM and egress confinement in a single O(L) pass (`0 alloc`, `0 float`).
///
/// Precedence rules:
/// 1. Every eligible lane is evaluated so policy or egress violations on lower-scoring lanes are
///    recorded deterministically and never masked by a higher-scoring bypass lane.
/// 2. All feasible non-vetoed lanes are scored symmetrically by
///    `clamped(lane_scores_q7) + clamped(junction_lane_boost_q7) + base_priority_q7`; on exact
///    score ties, non-bypass lanes strictly take precedence over `LANE_FLAG_BYPASS_OK` lanes
///    regardless of lane index order.
#[inline]
#[must_use]
pub(crate) const fn select_best_lane(
    topology: &SpaceTopology,
    ctx: &LaneSelectContext<'_>,
    clauses: ActiveClauseMasks,
) -> LaneSelection {
    let mut sel = LaneSelection::empty();
    let mut last_report = PolicyEvalReport::unverified_with_tags(ctx.turn_taint_tags);

    // Unconditionally enforce hoisted scope write-egress block even when `lane_count == 0`
    // or zero lanes satisfy `required_mask`.
    if ctx.scope_blocks_egress {
        sel.drop_res.egress_blocked_mask = ctx.scope_egress_mask;
        sel.drop_res.dropped_mask = ctx.scope_egress_mask;
        sel.any_lane_egress_vetoed = true;
        sel.policy_report = last_report;
        return sel;
    }

    // Fail-closed: any active observation veto prevents adopting any routing lane, matching
    // turn-level taint veto symmetry (`active_lane_mask == 0`, `selected_port_mask == 0`).
    if ctx.any_obs_vetoed {
        sel.policy_report = last_report;
        return sel;
    }

    let lane_cnt = if (topology.lane_count as usize) > MAX_LANES {
        MAX_LANES
    } else {
        topology.lane_count as usize
    };
    if lane_cnt == 0 {
        sel.policy_report = last_report;
        return sel;
    }

    let mut best_idx = MAX_LANES;
    let mut best_score = 0u16;
    let mut best_is_bypass = true;
    let mut best_report = last_report;

    let mut l = 0usize;
    while l < lane_cnt {
        let lane = topology.lanes[l];
        if lane.port_mask == 0
            || (lane.required_mask & ctx.observed_port_mask) != lane.required_mask
        {
            l += 1;
            continue;
        }

        let solo_rep = clauses.eval_with_turn_taint(
            topology,
            lane.port_mask,
            ctx.eff_tags,
            ctx.turn_taint_tags,
        );
        let (solo_egress_bad, solo_egress_mask) = violates_egress_confinement(
            lane.port_mask,
            lane.lane_flags,
            false,
            0,
            ctx.eff_restricts,
            ctx.eff_tags,
            ctx.turn_read_taint_blocks_egress,
        );
        sel.candidate_mask |= lane.port_mask;
        if solo_rep.is_vetoed() || solo_egress_bad {
            sel.drop_res.dropped_mask |= lane.port_mask;
            sel.drop_res.egress_blocked_mask |= solo_egress_mask;
            if solo_egress_bad {
                sel.any_lane_egress_vetoed = true;
            }
            sel.dropped_clause_mask |= solo_rep.clause_violation_mask();
            sel.dropped_tag_violation_mask |= solo_rep.tag_violation_mask();
            if best_idx == MAX_LANES {
                last_report = solo_rep;
            }
            l += 1;
            continue;
        }

        let ext = if ctx.lane_scores_q7[l] > Q7_MAX {
            Q7_MAX
        } else {
            ctx.lane_scores_q7[l]
        };
        let junction = if ctx.junction_lane_boost_q7[l] > Q7_MAX {
            Q7_MAX
        } else {
            ctx.junction_lane_boost_q7[l]
        };
        let score = (ext as u16) + (junction as u16) + (lane.base_priority_q7 as u16);
        let is_bypass = (lane.lane_flags & LANE_FLAG_BYPASS_OK) != 0;

        if best_idx == MAX_LANES
            || score > best_score
            || (score == best_score && best_is_bypass && !is_bypass)
        {
            best_idx = l;
            best_score = score;
            best_is_bypass = is_bypass;
            best_report = solo_rep;
        }
        l += 1;
    }

    if best_idx < lane_cnt {
        let winner = topology.lanes[best_idx];
        sel.primary_lane = best_idx as u8;
        sel.active_lane_mask = 1u8 << best_idx;
        sel.drop_res.resolved_mask = winner.port_mask;
        sel.drop_res.dropped_mask &= !winner.port_mask;
        sel.drop_res.egress_blocked_mask &= !winner.port_mask;
        sel.drop_res.feasible = true;
        sel.policy_report = best_report;
        sel.bypass_ok = best_is_bypass;
    } else {
        sel.policy_report = last_report;
    }

    sel
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::{LaneSpec, PortSpec};
    use liminika_liminal::{
        POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
        ScopeMasks, TagClause,
    };

    fn build_ctx<'a>(
        scope: ScopeFrame,
        observed_port_mask: u16,
        eff_tags: &'a [PolicyTag; MAX_PORTS],
        eff_restricts: &'a [u8; MAX_PORTS],
        lane_scores_q7: &'a [u8; MAX_LANES],
        junction_lane_boost_q7: &'a [u8; MAX_LANES],
        turn_taint: (PolicyTag, bool),
    ) -> LaneSelectContext<'a> {
        let (turn_taint_tags, turn_read_taint_blocks_egress) = turn_taint;
        let (scope_blocks_egress, scope_egress_mask) =
            scope_write_egress_violation(scope, eff_restricts, eff_tags);
        LaneSelectContext {
            observed_port_mask,
            eff_tags,
            eff_restricts,
            lane_scores_q7,
            junction_lane_boost_q7,
            turn_taint_tags,
            turn_read_taint_blocks_egress,
            scope_blocks_egress,
            scope_egress_mask,
            any_obs_vetoed: false,
        }
    }

    #[test]
    fn single_best_legal_lane_wins_and_vetoed_egress_lane_is_dropped() {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 3;
        topo.ports[0] = PortSpec::new(PolicyTag::new(POLICY_TAG_SECRET), 0, 0);
        topo.ports[1] = PortSpec::new(PolicyTag::new(POLICY_TAG_UNTRUSTED_IN), 0, 0);
        topo.ports[2] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
        topo.recompute_masks();
        topo.lane_count = 2;
        topo.lanes[0] = LaneSpec::new((1 << 0) | (1 << 1), 1 << 0, 80, 0);
        topo.lanes[1] = LaneSpec::new(1 << 2, 1 << 2, 60, LANE_FLAG_EGRESS_PATH);
        topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

        let mut tags = [PolicyTag::NONE; MAX_PORTS];
        tags[0] = topo.ports[0].policy_tag;
        tags[1] = topo.ports[1].policy_tag;
        tags[2] = topo.ports[2].policy_tag;
        let restricts = [0u8; MAX_PORTS];
        let scores = [40, 30, 0, 0, 0, 0, 0, 0];
        let zero_boost = [0u8; MAX_LANES];
        let clauses = ActiveClauseMasks::scan(&topo);
        let ctx = build_ctx(
            ScopeFrame::from_masks(ScopeMasks {
                focal: 1,
                read: 0b11,
                write: 0,
            }),
            0b111,
            &tags,
            &restricts,
            &scores,
            &zero_boost,
            (PolicyTag::NONE, false),
        );

        let sel = select_best_lane(&topo, &ctx, clauses);
        assert!(sel.is_selected());
        assert_eq!(sel.primary_lane, 0);
        assert_eq!(sel.active_lane_mask, 1 << 0);
        assert_eq!(sel.drop_res.resolved_mask, (1 << 0) | (1 << 1));
    }

    #[test]
    fn scope_write_egress_blocks_unconditionally_even_with_zero_lanes() {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 2;
        topo.ports[0] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            0,
        );
        topo.ports[1] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
        topo.recompute_masks();
        topo.lane_count = 0;

        let mut tags = [PolicyTag::NONE; MAX_PORTS];
        tags[0] = topo.ports[0].policy_tag;
        tags[1] = topo.ports[1].policy_tag;
        let mut restricts = [0u8; MAX_PORTS];
        restricts[0] = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
        let zero = [0u8; MAX_LANES];
        let clauses = ActiveClauseMasks::scan(&topo);
        let ctx = build_ctx(
            ScopeFrame::from_masks(ScopeMasks {
                focal: 1 << 0,
                read: 1 << 0,
                write: 1 << 1,
            }),
            0b11,
            &tags,
            &restricts,
            &zero,
            &zero,
            (tags[0], true),
        );
        let sel = select_best_lane(&topo, &ctx, clauses);
        assert!(!sel.is_selected());
        assert!(!sel.drop_res.feasible);
        assert_eq!(sel.drop_res.egress_blocked_mask, 1 << 1);
        assert_eq!(sel.drop_res.dropped_mask, 1 << 1);
    }

    #[test]
    fn lane_flag_egress_path_blocks_under_taint_even_without_egress_sink_tag() {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 2;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, RESTRICT_LOCAL_ONLY, 0);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.recompute_masks();
        topo.lane_count = 2;
        topo.lanes[0] = LaneSpec::new(1 << 1, 1 << 1, 90, LANE_FLAG_EGRESS_PATH);
        topo.lanes[1] = LaneSpec::new(1 << 0, 1 << 0, 40, 0);

        let tags = [PolicyTag::NONE; MAX_PORTS];
        let mut restricts = [0u8; MAX_PORTS];
        restricts[0] = RESTRICT_LOCAL_ONLY;
        let zero = [0u8; MAX_LANES];
        let clauses = ActiveClauseMasks::scan(&topo);
        let ctx = build_ctx(
            ScopeFrame::from_masks(ScopeMasks {
                focal: 1 << 0,
                read: 0b11,
                write: 0,
            }),
            0b11,
            &tags,
            &restricts,
            &zero,
            &zero,
            (PolicyTag::NONE, true),
        );
        let sel = select_best_lane(&topo, &ctx, clauses);
        assert!(sel.is_selected());
        assert_eq!(sel.primary_lane, 1);
        assert_eq!(sel.drop_res.resolved_mask, 1 << 0);
        assert_eq!(sel.drop_res.egress_blocked_mask, 1 << 1);
        assert_eq!(sel.drop_res.dropped_mask & sel.drop_res.resolved_mask, 0);
    }

    #[test]
    fn single_lane_tie_prefers_non_bypass_over_bypass_ok() {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 2;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.recompute_masks();
        topo.lane_count = 2;
        topo.lanes[0] = LaneSpec::new(1 << 0, 1 << 0, 8, LANE_FLAG_BYPASS_OK);
        topo.lanes[1] = LaneSpec::new(1 << 1, 1 << 1, 24, 0);

        let tags = [PolicyTag::NONE; MAX_PORTS];
        let restricts = [0u8; MAX_PORTS];
        let scores = [0u8; MAX_LANES];
        let clauses = ActiveClauseMasks::scan(&topo);

        let boost_bypass_wins = [127, 0, 0, 0, 0, 0, 0, 0];
        let ctx1 = build_ctx(
            ScopeFrame::from_masks(ScopeMasks {
                focal: 0b001,
                read: 0b011,
                write: 0,
            }),
            0b011,
            &tags,
            &restricts,
            &scores,
            &boost_bypass_wins,
            (PolicyTag::NONE, false),
        );
        let sel1 = select_best_lane(&topo, &ctx1, clauses);
        assert!(sel1.is_selected());
        assert_eq!(sel1.primary_lane, 0);
        assert!(sel1.bypass_ok);

        let boost_tie = [16, 0, 0, 0, 0, 0, 0, 0];
        let ctx2 = build_ctx(
            ScopeFrame::from_masks(ScopeMasks {
                focal: 0b001,
                read: 0b011,
                write: 0,
            }),
            0b011,
            &tags,
            &restricts,
            &scores,
            &boost_tie,
            (PolicyTag::NONE, false),
        );
        let sel2 = select_best_lane(&topo, &ctx2, clauses);
        assert!(sel2.is_selected());
        assert_eq!(sel2.primary_lane, 1);
        assert!(!sel2.bypass_ok);
    }
}
