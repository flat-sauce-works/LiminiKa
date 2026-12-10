// name: crates/kernel/src/ensemble.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Union-safe Top-K multi-lane routing ([`select_safe_ensemble`], [`normalize_lane_weights_q7`])
//! enforcing 3-Way Turn-Taint TCAM and cross-lane egress confinement (`0 alloc`, `0 float`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use liminika_liminal::{
    MAX_POLICY_CLAUSES, MAX_PORTS, MAX_TAG_CLAUSES, POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY,
    PolicyEvalReport, PolicyTag, Q7_MAX, Q7_UNIT, ScopeFrame, eval_policy_masked,
    restrict_blocks_egress,
};

use crate::invariants::{
    LANE_FLAG_BYPASS_OK, MAX_ENSEMBLE_K, MAX_LANES, MIN_SPLIT_LANES, NO_LANE_SELECTED,
};
use crate::topology::SpaceTopology;

/// Pre-scanned bitmasks of enabled (`watch_mask != 0`) policy clauses for sparse evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActiveClauseMasks {
    /// 16-bit mask of enabled `PolicyClause` entries.
    pub policy_mask: u16,
    /// 8-bit mask of enabled `TagClause` entries.
    pub tag_mask: u8,
}

impl ActiveClauseMasks {
    /// Scans `topology` once to build enabled-clause bitmasks.
    #[inline(always)]
    #[must_use]
    pub const fn scan(topology: &SpaceTopology) -> Self {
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

    /// Evaluates stage-1 member-mask clauses and stage-2 tag clauses over
    /// `turn_taint_tags` unioned with active port tags (3-Way Turn-Taint TCAM).
    #[inline(always)]
    #[must_use]
    pub const fn eval_with_turn_taint(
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
}

/// Safe wiring resolution outcome after policy and egress confinement checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DropResolution {
    /// Final legal port wiring mask.
    pub resolved_mask: u16,
    /// Ports dropped by policy or egress vetoes.
    pub dropped_mask: u16,
    /// Ports blocked specifically by egress confinement.
    pub egress_blocked_mask: u16,
    /// `true` when at least one legal lane survived safety checks.
    pub feasible: bool,
}

/// Output of union-safe Top-K lane selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnsembleSelection {
    /// Highest-scoring legal primary lane (`0..8`) or [`NO_LANE_SELECTED`].
    pub primary_lane: u8,
    /// 8-bit bitmask of all lanes adopted into the ensemble.
    pub active_lane_mask: u8,
    /// Number of adopted lanes (`0..=4`).
    pub ensemble_k: u8,
    /// Requested target `K` prior to union safety packing (`1..=4`).
    pub target_k: u8,
    /// Exact integer Q0.7 lane weights (sum == `128` whenever `ensemble_k >= 1`).
    pub lane_weights_q7: [u8; MAX_LANES],
    /// Candidate union wiring mask before veto drops.
    pub candidate_mask: u16,
    /// Final safe port wiring and drop summary.
    pub drop_res: DropResolution,
    /// TCAM [`PolicyEvalReport`] for the final union (or last vetoed candidate).
    pub policy_report: PolicyEvalReport,
    /// `true` when `ensemble_k == 1` and the winning lane carries `LANE_FLAG_BYPASS_OK`.
    pub bypass_ok: bool,
    /// `true` when an individually legal lane was rejected by union TCAM or cross-lane egress.
    pub union_vetoed: bool,
    /// Union of `PolicyClause` bitmasks violated across any solo-vetoed or union-vetoed lanes.
    pub dropped_clause_mask: u16,
    /// Union of `TagClause` bitmasks violated across any solo-vetoed or union-vetoed lanes.
    pub dropped_tag_violation_mask: u8,
    /// Multi-lane ensemble divergence spread in Q0.7 (`0` when `ensemble_k <= 1`, else
    /// `min(127, 128 - w_primary)`).
    pub ensemble_spread_q7: u8,
}

impl EnsembleSelection {
    /// Returns an empty fail-closed [`EnsembleSelection`].
    #[inline(always)]
    #[must_use]
    pub const fn empty(target_k: u8) -> Self {
        Self {
            primary_lane: NO_LANE_SELECTED,
            active_lane_mask: 0,
            ensemble_k: 0,
            target_k,
            lane_weights_q7: [0; MAX_LANES],
            candidate_mask: 0,
            drop_res: DropResolution {
                resolved_mask: 0,
                dropped_mask: 0,
                egress_blocked_mask: 0,
                feasible: false,
            },
            policy_report: PolicyEvalReport::unverified(),
            bypass_ok: false,
            union_vetoed: false,
            dropped_clause_mask: 0,
            dropped_tag_violation_mask: 0,
            ensemble_spread_q7: 0,
        }
    }
}

/// Checks whether a candidate wiring violates egress confinement given the turn's directed
/// [`ScopeFrame`] and accumulated taint across active ports.
#[inline(always)]
#[must_use]
pub const fn violates_egress_confinement(
    wiring: u16,
    scope: ScopeFrame,
    eff_restricts: &[u8; MAX_PORTS],
    eff_tags: &[PolicyTag; MAX_PORTS],
    turn_read_taint_blocks_egress: bool,
) -> (bool, u16) {
    let mut wiring_blocks = turn_read_taint_blocks_egress;
    let mut egress_ports = 0u16;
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
    let scope_blocks = scope.blocks_write_egress(eff_restricts, eff_tags);
    if scope_blocks {
        let mut sw = scope.write_mask;
        while sw != 0 {
            let i = sw.trailing_zeros() as usize;
            sw &= sw - 1;
            if eff_tags[i].has_any(POLICY_TAG_EGRESS_SINK) {
                egress_ports |= 1u16 << i;
            }
        }
    }
    let blocked = (wiring_blocks && egress_ports != 0) || scope_blocks;
    (blocked, if blocked { egress_ports } else { 0 })
}

/// Normalizes integer scores for lanes set in `active_lane_mask` into Q0.7 weights whose sum is
/// guaranteed identically equal to `Q7_UNIT` (`128`, `0 float`).
#[inline]
#[must_use]
pub const fn normalize_lane_weights_q7(
    active_lane_mask: u8,
    primary_lane: u8,
    scores_q7: &[u8; MAX_LANES],
) -> [u8; MAX_LANES] {
    let mut weights = [0u8; MAX_LANES];
    if active_lane_mask == 0 {
        return weights;
    }
    if (active_lane_mask & active_lane_mask.wrapping_sub(1)) == 0 {
        weights[active_lane_mask.trailing_zeros() as usize] = Q7_UNIT;
        return weights;
    }

    let mut total_score = 0u32;
    let mut l = 0usize;
    while l < MAX_LANES {
        if ((active_lane_mask >> l) & 1) != 0 {
            let s = if scores_q7[l] == 0 { 1 } else { scores_q7[l] };
            total_score += s as u32;
        }
        l += 1;
    }

    let mut assigned = 0u16;
    let mut l2 = 0usize;
    while l2 < MAX_LANES {
        if ((active_lane_mask >> l2) & 1) != 0 {
            let s = if scores_q7[l2] == 0 {
                1u32
            } else {
                scores_q7[l2] as u32
            };
            let raw_w = ((s * (Q7_UNIT as u32)) / total_score) as u8;
            let w = if raw_w == 0 { 1 } else { raw_w };
            weights[l2] = w;
            assigned += w as u16;
        }
        l2 += 1;
    }

    // Rebalance rounding residual deterministically on `primary_lane` so `sum == 128` while
    // guaranteeing every active lane keeps `weight >= 1`.
    let target_idx =
        if (primary_lane as usize) < MAX_LANES && ((active_lane_mask >> primary_lane) & 1) != 0 {
            primary_lane as usize
        } else {
            active_lane_mask.trailing_zeros() as usize
        };
    if assigned <= Q7_UNIT as u16 {
        let residual = ((Q7_UNIT as u16) - assigned) as u8;
        weights[target_idx] = weights[target_idx].saturating_add(residual);
    } else {
        let mut excess = (assigned - (Q7_UNIT as u16)) as u8;
        if weights[target_idx] > 1 {
            let avail = weights[target_idx] - 1;
            let take = if avail < excess { avail } else { excess };
            weights[target_idx] -= take;
            excess -= take;
        }
        let mut l3 = 0usize;
        while excess > 0 && l3 < MAX_LANES {
            if ((active_lane_mask >> l3) & 1) != 0 && weights[l3] > 1 {
                let avail = weights[l3] - 1;
                let take = if avail < excess { avail } else { excess };
                weights[l3] -= take;
                excess -= take;
            }
            l3 += 1;
        }
    }
    weights
}

#[inline]
const fn normalize_wide_scores_q7(
    active_lane_mask: u8,
    primary_lane: u8,
    scores_u16: &[u16; MAX_LANES],
) -> [u8; MAX_LANES] {
    let mut weights = [0u8; MAX_LANES];
    if active_lane_mask == 0 {
        return weights;
    }
    if (active_lane_mask & active_lane_mask.wrapping_sub(1)) == 0 {
        weights[active_lane_mask.trailing_zeros() as usize] = Q7_UNIT;
        return weights;
    }

    let mut total_score = 0u32;
    let mut l = 0usize;
    while l < MAX_LANES {
        if ((active_lane_mask >> l) & 1) != 0 {
            let s = if scores_u16[l] == 0 { 1 } else { scores_u16[l] };
            total_score += s as u32;
        }
        l += 1;
    }

    let mut assigned = 0u16;
    let mut l2 = 0usize;
    while l2 < MAX_LANES {
        if ((active_lane_mask >> l2) & 1) != 0 {
            let s = if scores_u16[l2] == 0 {
                1u32
            } else {
                scores_u16[l2] as u32
            };
            let raw_w = ((s * (Q7_UNIT as u32)) / total_score) as u8;
            let w = if raw_w == 0 { 1 } else { raw_w };
            weights[l2] = w;
            assigned += w as u16;
        }
        l2 += 1;
    }

    let target_idx =
        if (primary_lane as usize) < MAX_LANES && ((active_lane_mask >> primary_lane) & 1) != 0 {
            primary_lane as usize
        } else {
            active_lane_mask.trailing_zeros() as usize
        };
    if assigned <= Q7_UNIT as u16 {
        let residual = ((Q7_UNIT as u16) - assigned) as u8;
        weights[target_idx] = weights[target_idx].saturating_add(residual);
    } else {
        let mut excess = (assigned - (Q7_UNIT as u16)) as u8;
        if weights[target_idx] > 1 {
            let avail = weights[target_idx] - 1;
            let take = if avail < excess { avail } else { excess };
            weights[target_idx] -= take;
            excess -= take;
        }
        let mut l3 = 0usize;
        while excess > 0 && l3 < MAX_LANES {
            if ((active_lane_mask >> l3) & 1) != 0 && weights[l3] > 1 {
                let avail = weights[l3] - 1;
                let take = if avail < excess { avail } else { excess };
                weights[l3] -= take;
                excess -= take;
            }
            l3 += 1;
        }
    }
    weights
}

/// Borrowed turn context supplied to [`select_safe_ensemble`].
#[derive(Debug, Clone, Copy)]
pub struct EnsembleContext<'a> {
    /// Directed focal / read / write scope for the turn.
    pub scope: ScopeFrame,
    /// Bitmask of active ports with observed [`liminika_liminal::Lacuna`] readings.
    pub observed_port_mask: u16,
    /// Merged per-port policy tags (`static | observed`).
    pub eff_tags: &'a [PolicyTag; MAX_PORTS],
    /// Merged per-port upward-taint restriction masks.
    pub eff_restricts: &'a [u8; MAX_PORTS],
    /// Optional external per-lane scores in Q0.7 (`0..=127`).
    pub lane_scores_q7: &'a [u8; MAX_LANES],
    /// Stage-4 verified seam support per lane in Q0.7 (`0..=127`).
    pub seam_lane_boost_q7: &'a [u8; MAX_LANES],
    /// Requested target ensemble width (`1..=4`).
    pub target_k: u8,
    /// Collapsed turn-level observed [`PolicyTag`] union (3-Way Turn-Taint TCAM).
    pub turn_taint_tags: PolicyTag,
    /// `true` when any read/observed turn input carries `LOCAL_ONLY | NO_EGRESS`.
    pub turn_read_taint_blocks_egress: bool,
}

/// Selects up to `ctx.target_k` (`1..=4`) highest-scoring lanes whose union satisfies BOTH 3-Way
/// Turn-Taint TCAM and cross-lane egress confinement (`0 alloc`, `0 float`).
#[inline]
#[must_use]
pub const fn select_safe_ensemble(
    topology: &SpaceTopology,
    ctx: &EnsembleContext<'_>,
    clauses: ActiveClauseMasks,
) -> EnsembleSelection {
    let cap_k = if ctx.target_k == 0 {
        1
    } else if ctx.target_k > MAX_ENSEMBLE_K {
        MAX_ENSEMBLE_K
    } else {
        ctx.target_k
    };
    let mut sel = EnsembleSelection::empty(cap_k);
    let lane_cnt = if (topology.lane_count as usize) > MAX_LANES {
        MAX_LANES
    } else {
        topology.lane_count as usize
    };
    if lane_cnt == 0 {
        return sel;
    }

    // Combine Stage-4 verified seam boost, external lane scores, and static `base_priority_q7`
    // in wide `u16` so relative ranking never collapses on Q0.7 saturation.
    let mut combined_scores = [0u16; MAX_LANES];
    let mut i = 0usize;
    while i < lane_cnt {
        let ext = if ctx.lane_scores_q7[i] > Q7_MAX {
            Q7_MAX
        } else {
            ctx.lane_scores_q7[i]
        };
        let seam = if ctx.seam_lane_boost_q7[i] > Q7_MAX {
            Q7_MAX
        } else {
            ctx.seam_lane_boost_q7[i]
        };
        combined_scores[i] =
            (ext as u16) + (seam as u16) + (topology.lanes[i].base_priority_q7 as u16);
        i += 1;
    }

    // Greedy selection by descending score (fixed `<= 8` lanes; on equal score prefer active
    // non-bypass lanes over `LANE_FLAG_BYPASS_OK`, then lowest lane index).
    let mut visited_mask = 0u8;
    let mut union_wiring = 0u16;
    let mut last_report = PolicyEvalReport::unverified_with_tags(ctx.turn_taint_tags);

    let mut step = 0usize;
    while step < lane_cnt && sel.ensemble_k < cap_k {
        let mut best_idx = MAX_LANES;
        let mut best_score = 0u16;
        let mut best_is_bypass = true;
        let mut j = 0usize;
        while j < lane_cnt {
            if ((visited_mask >> j) & 1) == 0 {
                let score_j = combined_scores[j];
                let is_bypass_j = (topology.lanes[j].lane_flags & LANE_FLAG_BYPASS_OK) != 0;
                if best_idx == MAX_LANES
                    || score_j > best_score
                    || (score_j == best_score && best_is_bypass && !is_bypass_j)
                {
                    best_idx = j;
                    best_score = score_j;
                    best_is_bypass = is_bypass_j;
                }
            }
            j += 1;
        }
        if best_idx >= lane_cnt {
            break;
        }
        visited_mask |= 1u8 << best_idx;

        let lane = topology.lanes[best_idx];
        if lane.port_mask == 0
            || (lane.required_mask & ctx.observed_port_mask) != lane.required_mask
        {
            step += 1;
            continue;
        }
        // Evaluate solo legality first so policy/egress violations on lower-scoring lanes are
        // never masked by bypass-class exclusion.
        let solo_rep = clauses.eval_with_turn_taint(
            topology,
            lane.port_mask,
            ctx.eff_tags,
            ctx.turn_taint_tags,
        );
        let (solo_egress_bad, solo_egress_mask) = violates_egress_confinement(
            lane.port_mask,
            ctx.scope,
            ctx.eff_restricts,
            ctx.eff_tags,
            ctx.turn_read_taint_blocks_egress,
        );
        if solo_rep.is_vetoed() || solo_egress_bad {
            sel.candidate_mask |= lane.port_mask;
            sel.drop_res.dropped_mask |= lane.port_mask;
            sel.drop_res.egress_blocked_mask |= solo_egress_mask;
            sel.dropped_clause_mask |= solo_rep.clause_violation_mask();
            sel.dropped_tag_violation_mask |= solo_rep.tag_violation_mask();
            if sel.ensemble_k == 0 {
                last_report = solo_rep;
            }
            step += 1;
            continue;
        }
        // Symmetrically forbid mixing `LANE_FLAG_BYPASS_OK` passthrough lanes with active
        // non-bypass intervention lanes in either direction (prevents zero-vector dilution and
        // spurious `BranchDivergence`).
        if sel.ensemble_k > 0
            && ((lane.lane_flags & LANE_FLAG_BYPASS_OK) != 0)
                != ((topology.lanes[sel.primary_lane as usize].lane_flags & LANE_FLAG_BYPASS_OK)
                    != 0)
        {
            step += 1;
            continue;
        }
        sel.candidate_mask |= lane.port_mask;

        // Now verify union legality when combined with already-adopted lanes.
        let next_union = union_wiring | lane.port_mask;
        let union_rep =
            clauses.eval_with_turn_taint(topology, next_union, ctx.eff_tags, ctx.turn_taint_tags);
        let (union_egress_bad, union_egress_mask) = violates_egress_confinement(
            next_union,
            ctx.scope,
            ctx.eff_restricts,
            ctx.eff_tags,
            ctx.turn_read_taint_blocks_egress,
        );
        if union_rep.is_vetoed() || union_egress_bad {
            sel.union_vetoed = true;
            sel.drop_res.dropped_mask |= lane.port_mask;
            sel.drop_res.egress_blocked_mask |= union_egress_mask;
            sel.dropped_clause_mask |= union_rep.clause_violation_mask();
            sel.dropped_tag_violation_mask |= union_rep.tag_violation_mask();
            step += 1;
            continue;
        }

        // Adopt lane into the safe ensemble.
        union_wiring = next_union;
        last_report = union_rep;
        if sel.ensemble_k == 0 {
            sel.primary_lane = best_idx as u8;
        }
        sel.active_lane_mask |= 1u8 << best_idx;
        sel.ensemble_k += 1;
        step += 1;
    }

    sel.policy_report = last_report;
    if sel.ensemble_k > 0 {
        sel.drop_res.resolved_mask = union_wiring;
        sel.drop_res.feasible = true;
        sel.lane_weights_q7 =
            normalize_wide_scores_q7(sel.active_lane_mask, sel.primary_lane, &combined_scores);
        let prim_idx = sel.primary_lane as usize;
        let prim = topology.lanes[prim_idx];
        sel.bypass_ok = sel.ensemble_k == 1 && (prim.lane_flags & LANE_FLAG_BYPASS_OK) != 0;
        if sel.ensemble_k >= MIN_SPLIT_LANES {
            let primary_weight = sel.lane_weights_q7[prim_idx];
            let spread = Q7_UNIT.saturating_sub(primary_weight);
            sel.ensemble_spread_q7 = if spread > Q7_MAX { Q7_MAX } else { spread };
        }
    }

    sel
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::{LaneSpec, PortSpec};
    use liminika_liminal::{POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, TagClause};

    #[test]
    fn weights_sum_exactly_to_q7_unit_and_union_triad_is_vetoed() {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 3;
        topo.ports[0] = PortSpec::new(PolicyTag::new(POLICY_TAG_SECRET), 0, 0);
        topo.ports[1] = PortSpec::new(PolicyTag::new(POLICY_TAG_UNTRUSTED_IN), 0, 0);
        topo.ports[2] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
        topo.recompute_masks();
        topo.lane_count = 2;
        topo.lanes[0] = LaneSpec::new((1 << 0) | (1 << 1), 1 << 0, 80, 0);
        topo.lanes[1] = LaneSpec::new(1 << 2, 1 << 2, 60, 0);
        topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

        let mut tags = [PolicyTag::NONE; MAX_PORTS];
        tags[0] = topo.ports[0].policy_tag;
        tags[1] = topo.ports[1].policy_tag;
        tags[2] = topo.ports[2].policy_tag;
        let restricts = [0u8; MAX_PORTS];
        let scores = [40, 30, 0, 0, 0, 0, 0, 0];
        let zero_boost = [0u8; MAX_LANES];
        let clauses = ActiveClauseMasks::scan(&topo);
        let ctx = EnsembleContext {
            scope: ScopeFrame::new(1, 0b11, 1 << 2, 0),
            observed_port_mask: 0b111,
            eff_tags: &tags,
            eff_restricts: &restricts,
            lane_scores_q7: &scores,
            seam_lane_boost_q7: &zero_boost,
            target_k: 2,
            turn_taint_tags: PolicyTag::NONE,
            turn_read_taint_blocks_egress: false,
        };

        let sel = select_safe_ensemble(&topo, &ctx, clauses);
        // Lane 0 is legal solo; adding Lane 1 creates tainted egress triad -> union vetoed.
        assert_eq!(sel.ensemble_k, 1);
        assert_eq!(sel.primary_lane, 0);
        assert!(sel.union_vetoed);
        assert_eq!(
            sel.lane_weights_q7.iter().map(|&w| w as u16).sum::<u16>(),
            128
        );

        // Exact sum == 128 across 3 arbitrary scores.
        let w = normalize_lane_weights_q7(0b0111, 0, &[33, 27, 19, 0, 0, 0, 0, 0]);
        assert_eq!(w.iter().map(|&x| x as u16).sum::<u16>(), 128);
    }

    #[test]
    fn required_mask_excludes_lanes_with_inactive_or_unobserved_ports_even_at_max_k_4() {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 3;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.ports[2] = PortSpec::new(PolicyTag::new(POLICY_TAG_SECRET), 0, 0);
        topo.recompute_masks();
        topo.lane_count = 3;
        topo.lanes[0] = LaneSpec::new(1 << 0, 1 << 0, 40, 0);
        topo.lanes[1] = LaneSpec::new((1 << 0) | (1 << 1), (1 << 0) | (1 << 1), 80, 0);
        topo.lanes[2] = LaneSpec::new(1 << 2, 1 << 2, 90, 0);

        let tags = [PolicyTag::NONE; MAX_PORTS];
        let restricts = [0u8; MAX_PORTS];
        let scores = [0u8; MAX_LANES];
        let zero_boost = [0u8; MAX_LANES];
        let clauses = ActiveClauseMasks::scan(&topo);

        // Port 1 is active in scope but unobserved; port 2 is completely inactive.
        let ctx = EnsembleContext {
            scope: ScopeFrame::new(0b001, 0b011, 0, 0),
            observed_port_mask: 0b001,
            eff_tags: &tags,
            eff_restricts: &restricts,
            lane_scores_q7: &scores,
            seam_lane_boost_q7: &zero_boost,
            target_k: 4,
            turn_taint_tags: PolicyTag::NONE,
            turn_read_taint_blocks_egress: false,
        };

        let sel = select_safe_ensemble(&topo, &ctx, clauses);
        assert_eq!(sel.ensemble_k, 1);
        assert_eq!(sel.primary_lane, 0);
        assert_eq!(sel.active_lane_mask, 0b001);
        assert_eq!(sel.drop_res.dropped_mask, 0);
        assert_eq!(sel.lane_weights_q7[0], Q7_UNIT);
        assert_eq!(sel.lane_weights_q7[1], 0);
        assert_eq!(sel.lane_weights_q7[2], 0);
    }

    #[test]
    fn bypass_lane_is_excluded_when_active_non_bypass_lane_is_primary() {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 3;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.recompute_masks();
        topo.lane_count = 3;
        topo.lanes[0] = LaneSpec::new(1 << 0, 1 << 0, 8, LANE_FLAG_BYPASS_OK);
        topo.lanes[1] = LaneSpec::new(1 << 1, 1 << 1, 24, 0);
        topo.lanes[2] = LaneSpec::new(1 << 2, 1 << 2, 32, 0);

        let tags = [PolicyTag::NONE; MAX_PORTS];
        let restricts = [0u8; MAX_PORTS];
        let scores = [0u8; MAX_LANES];
        let boost = [100, 100, 100, 0, 0, 0, 0, 0];
        let clauses = ActiveClauseMasks::scan(&topo);

        // Single active lane (lane 1) + calm bypass lane (lane 0): bypass lane must not dilute.
        let ctx_single = EnsembleContext {
            scope: ScopeFrame::new(0b010, 0b011, 0, 0),
            observed_port_mask: 0b011,
            eff_tags: &tags,
            eff_restricts: &restricts,
            lane_scores_q7: &scores,
            seam_lane_boost_q7: &boost,
            target_k: 4,
            turn_taint_tags: PolicyTag::NONE,
            turn_read_taint_blocks_egress: false,
        };
        let sel_single = select_safe_ensemble(&topo, &ctx_single, clauses);
        assert_eq!(sel_single.ensemble_k, 1);
        assert_eq!(sel_single.primary_lane, 1);
        assert_eq!(sel_single.active_lane_mask, 1 << 1);
        assert_eq!(sel_single.lane_weights_q7[1], Q7_UNIT);
        assert_eq!(sel_single.ensemble_spread_q7, 0);

        // Two competing active non-bypass lanes (lane 2 + lane 1): both adopted, bypass excluded.
        let ctx_dual = EnsembleContext {
            scope: ScopeFrame::new(0b100, 0b111, 0, 0),
            observed_port_mask: 0b111,
            eff_tags: &tags,
            eff_restricts: &restricts,
            lane_scores_q7: &scores,
            seam_lane_boost_q7: &boost,
            target_k: 4,
            turn_taint_tags: PolicyTag::NONE,
            turn_read_taint_blocks_egress: false,
        };
        let sel_dual = select_safe_ensemble(&topo, &ctx_dual, clauses);
        assert_eq!(sel_dual.ensemble_k, 2);
        assert_eq!(sel_dual.primary_lane, 2);
        assert_eq!(sel_dual.active_lane_mask, (1 << 1) | (1 << 2));
        assert_eq!(sel_dual.lane_weights_q7[0], 0);
        assert!(sel_dual.ensemble_spread_q7 > 0);
    }

    #[test]
    fn bypass_primary_symmetrically_excludes_non_bypass_and_tie_prefers_non_bypass() {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 3;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.recompute_masks();
        topo.lane_count = 2;
        topo.lanes[0] = LaneSpec::new(1 << 0, 1 << 0, 8, LANE_FLAG_BYPASS_OK);
        topo.lanes[1] = LaneSpec::new(1 << 1, 1 << 1, 24, 0);

        let tags = [PolicyTag::NONE; MAX_PORTS];
        let restricts = [0u8; MAX_PORTS];
        let scores = [0u8; MAX_LANES];
        let clauses = ActiveClauseMasks::scan(&topo);

        // Case 1: Bypass lane wins primary via seam boost (8 + 127 = 135 > 24).
        // Non-bypass lane 1 must NOT be mixed into the ensemble.
        let boost_bypass_wins = [127, 0, 0, 0, 0, 0, 0, 0];
        let ctx1 = EnsembleContext {
            scope: ScopeFrame::new(0b001, 0b011, 0, 0),
            observed_port_mask: 0b011,
            eff_tags: &tags,
            eff_restricts: &restricts,
            lane_scores_q7: &scores,
            seam_lane_boost_q7: &boost_bypass_wins,
            target_k: 4,
            turn_taint_tags: PolicyTag::NONE,
            turn_read_taint_blocks_egress: false,
        };
        let sel1 = select_safe_ensemble(&topo, &ctx1, clauses);
        assert_eq!(sel1.ensemble_k, 1);
        assert_eq!(sel1.primary_lane, 0);
        assert_eq!(sel1.active_lane_mask, 1 << 0);
        assert_eq!(sel1.lane_weights_q7[0], Q7_UNIT);
        assert_eq!(sel1.lane_weights_q7[1], 0);
        assert_eq!(sel1.ensemble_spread_q7, 0);
        assert!(sel1.bypass_ok);

        // Case 2: Equal combined score (8 + 16 = 24 == 24 + 0) favors non-bypass lane 1.
        let boost_tie = [16, 0, 0, 0, 0, 0, 0, 0];
        let ctx2 = EnsembleContext {
            seam_lane_boost_q7: &boost_tie,
            ..ctx1
        };
        let sel2 = select_safe_ensemble(&topo, &ctx2, clauses);
        assert_eq!(sel2.ensemble_k, 1);
        assert_eq!(sel2.primary_lane, 1);
        assert_eq!(sel2.active_lane_mask, 1 << 1);
        assert_eq!(sel2.lane_weights_q7[1], Q7_UNIT);
        assert!(!sel2.bypass_ok);
    }

    #[test]
    fn extreme_score_ratio_guarantees_nonzero_secondary_weight_and_spread() {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 3;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.recompute_masks();
        topo.lane_count = 3;
        // Score 0: 127 + 127 + 127 = 381; Score 1: 1; Score 2: 1 -> ratio > 128:1.
        topo.lanes[0] = LaneSpec::new(1 << 0, 1 << 0, 127, 0);
        topo.lanes[1] = LaneSpec::new(1 << 1, 1 << 1, 1, 0);
        topo.lanes[2] = LaneSpec::new(1 << 2, 1 << 2, 1, 0);

        let tags = [PolicyTag::NONE; MAX_PORTS];
        let restricts = [0u8; MAX_PORTS];
        let scores = [127, 0, 0, 0, 0, 0, 0, 0];
        let boost = [127, 0, 0, 0, 0, 0, 0, 0];
        let clauses = ActiveClauseMasks::scan(&topo);
        let ctx = EnsembleContext {
            scope: ScopeFrame::new(0b001, 0b111, 0, 0),
            observed_port_mask: 0b111,
            eff_tags: &tags,
            eff_restricts: &restricts,
            lane_scores_q7: &scores,
            seam_lane_boost_q7: &boost,
            target_k: 3,
            turn_taint_tags: PolicyTag::NONE,
            turn_read_taint_blocks_egress: false,
        };
        let sel = select_safe_ensemble(&topo, &ctx, clauses);
        assert_eq!(sel.ensemble_k, 3);
        assert_eq!(sel.primary_lane, 0);
        assert_eq!(sel.lane_weights_q7[0], 126);
        assert_eq!(sel.lane_weights_q7[1], 1);
        assert_eq!(sel.lane_weights_q7[2], 1);
        assert_eq!(
            sel.lane_weights_q7.iter().map(|&w| w as u16).sum::<u16>(),
            Q7_UNIT as u16
        );
        assert_eq!(sel.ensemble_spread_q7, 2);

        // Direct check on 8-bit public helper with 128:1 ratio.
        let w = normalize_lane_weights_q7(0b0011, 0, &[127, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(w[0], 127);
        assert_eq!(w[1], 1);
        assert_eq!(w[0] as u16 + w[1] as u16, Q7_UNIT as u16);
    }
}
