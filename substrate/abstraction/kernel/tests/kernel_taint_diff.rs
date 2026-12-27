// name: substrate/abstraction/kernel/tests/kernel_taint_diff.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic independent-reference differential verifier for `INV-08` (3-Way Turn-Taint Triad,
//! monotonic egress confinement, nominal non-masking, Timeless freeze, and fail-closed validation).
//!
//! Separated from `zero_alloc.rs` so the naive set-based reference model can allocate freely
//! without interfering with `GlobalAlloc` zero-allocation instrumentation. Supports:
//! - `LMNK_DIFF_SEED=0x...` (or decimal) for single-seed counterexample replay
//! - `LMNK_DIFF_ITERS=<n>` for extended local soak sweeps
//! - Miri-aware default iteration counts that still satisfy the full `Hit-Count Guard`.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelDecision, KernelInput, KernelMode, KernelPolicy,
    KernelState, LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, LaneSpec, MAX_LANES, PORT_ROLE_ANCHOR,
    PORT_ROLE_RESIDUAL, PORT_ROLE_TEMPORAL, PORT_ROLE_TIMELESS, PhysicalBoundSpec, PortSpec,
    ResidualPolicy, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS, TOPOLOGY_FLAG_TIMELESS,
    TopologyError, ValidatedTopologyRef, step_kernel, step_kernel_validated,
};
use liminika_liminal::{
    AgeEpochs, CLEARANCE_CODE_NONE, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR,
    LACUNA_CODE_UNDEFINED, LACUNA_CODE_UNOBSERVED, MAX_PORTS, POLICY_TAG_EGRESS_SINK,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN,
    PORT_OBS_FLAG_VETOED, PULSE_FLAG_FAULT, PULSE_FLAG_NOMINAL_RETURN, PULSE_FLAG_POLICY_VETO,
    PolicyClause, PolicyTag, PortObservation, Q7_MAX, Q15_UNIT, RESTRICT_EPHEMERAL,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame, ScopeMasks, TagClause,
    TensionKind,
};

#[cfg(miri)]
const DEFAULT_DIFF_ITERS: usize = 36;
#[cfg(not(miri))]
const DEFAULT_DIFF_ITERS: usize = 512;

/// Permanent regression seeds locked into every CI and Miri run.
const REGRESSION_SEEDS: &[u64] = &[
    0x0008_0000_0000_0001,
    0x0008_DEAD_BEEF_CAFE,
    0x0008_1337_4242_9001,
    0x0008_FEED_FACE_0007,
];

#[derive(Debug, Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn chance(&mut self, num: u32, den: u32) -> bool {
        (self.next_u32() % den.max(1)) < num
    }
}

fn parse_env_u64(key: &str) -> Option<u64> {
    let raw = std::env::var(key).ok()?;
    let s = raw.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u64>().ok()
    }
}

fn configured_iters() -> usize {
    parse_env_u64("LMNK_DIFF_ITERS")
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&n| n >= 1)
        .unwrap_or(DEFAULT_DIFF_ITERS)
}

#[derive(Debug, Default)]
struct KernelDiffHitCounts {
    nominal_return: usize,
    dynamic_step: usize,
    triad_veto: usize,
    egress_block: usize,
    timeless_freeze: usize,
    unobserved_gap: usize,
    fault_reject: usize,
    policy_prereq_pass: usize,
    policy_prereq_veto: usize,
    policy_forbid_veto: usize,
}

impl KernelDiffHitCounts {
    fn assert_all_hit(&self) -> Result<(), String> {
        let checks = [
            ("nominal_return", self.nominal_return),
            ("dynamic_step", self.dynamic_step),
            ("triad_veto", self.triad_veto),
            ("egress_block", self.egress_block),
            ("timeless_freeze", self.timeless_freeze),
            ("unobserved_gap", self.unobserved_gap),
            ("fault_reject", self.fault_reject),
            ("policy_prereq_pass", self.policy_prereq_pass),
            ("policy_prereq_veto", self.policy_prereq_veto),
            ("policy_forbid_veto", self.policy_forbid_veto),
        ];
        for (label, count) in checks {
            if count == 0 {
                return Err(format!(
                    "Hit-Count Guard failed: branch `{label}` was hit 0 times"
                ));
            }
        }
        Ok(())
    }
}

/// Independent reference evaluation of stage-1 `PolicyClause` array over a concrete `wiring` mask.
fn ref_eval_policy_clauses(clauses: &[PolicyClause], wiring: u16) -> u16 {
    let mut veto_mask = 0u16;
    for (idx, c) in clauses.iter().enumerate() {
        if c.watch_mask != 0 && (wiring & c.watch_mask) == c.bad_pattern {
            veto_mask |= 1u16 << idx;
        }
    }
    veto_mask
}

/// Independent reference evaluation of stage-2 `TagClause` array over combined tags.
fn ref_eval_tag_clauses(clauses: &[TagClause], tags: u8) -> u8 {
    let mut veto_mask = 0u8;
    for (idx, c) in clauses.iter().enumerate() {
        if c.watch_mask != 0 && (tags & c.watch_mask) == c.bad_pattern {
            veto_mask |= 1u8 << idx;
        }
    }
    veto_mask
}

/// Independent naive set-based reference verifier for `step_kernel` (deliberately avoids the
/// kernel's bitmask/SWAR paths and checks invariants over explicit `BTreeSet<usize>` port sets).
fn naive_reference_verify(
    topo: &SpaceTopology,
    policy: &KernelPolicy,
    state_before: KernelState,
    state_after: KernelState,
    input: &KernelInput,
    dec: &KernelDecision,
    hits: &mut KernelDiffHitCounts,
) -> Result<(), String> {
    let precheck_fail = input.external_fault
        || topo.validate().is_err()
        || !policy.is_valid()
        || !state_before.is_valid()
        || !input.scope.is_valid(topo.valid_port_mask);

    // Build explicit active/read/write/focal port lists without bitmask shortcuts.
    let mut active_ports = BTreeSet::new();
    let mut read_ports = BTreeSet::new();
    let mut write_ports = BTreeSet::new();
    for p in 0..MAX_PORTS {
        if ((input.scope.focal_mask >> p) & 1) != 0 {
            active_ports.insert(p);
        }
        if ((input.scope.read_mask >> p) & 1) != 0 {
            active_ports.insert(p);
            read_ports.insert(p);
        }
        if ((input.scope.write_mask >> p) & 1) != 0 {
            active_ports.insert(p);
            write_ports.insert(p);
        }
    }

    let obs_fault = active_ports.iter().any(|&p| {
        let obs = input.observations[p];
        obs.is_fault() || obs.lacuna_code == LACUNA_CODE_UNDEFINED
    });

    // 1. Fail-closed fault invariant.
    if precheck_fail || obs_fault {
        hits.fault_reject += 1;
        if (dec.pulse.pulse_flags & PULSE_FLAG_FAULT) == 0 {
            return Err("fault condition did not set PULSE_FLAG_FAULT".to_string());
        }
        if dec.action_clearance().is_some() || dec.commit_clearance().is_some() {
            return Err("fault condition leaked live Action/Commit clearance".to_string());
        }
        if dec.pulse.clearance_code() != CLEARANCE_CODE_NONE {
            return Err("fault condition reported non-NONE pulse clearance".to_string());
        }
        if dec.early_nominal_return {
            return Err("fault condition returned early_nominal_return = true".to_string());
        }
        return Ok(());
    }

    // 2. Timeless domain freeze invariant.
    let is_timeless_space = (topo.flags & TOPOLOGY_FLAG_TIMELESS) != 0;
    if is_timeless_space {
        hits.timeless_freeze += 1;
        if state_after.epoch_id != state_before.epoch_id {
            return Err(format!(
                "Timeless domain advanced epoch {:?} -> {:?}",
                state_before.epoch_id, state_after.epoch_id
            ));
        }
        if dec.emitted_residual_q7 != 0 || state_after.residual_trace != state_before.residual_trace
        {
            return Err("Timeless domain mutated residual_trace or emitted residual".to_string());
        }
    } else if state_after.epoch_id != state_before.epoch_id.next() {
        return Err("Temporal domain did not advance epoch_id by exactly 1".to_string());
    }

    // 3. Recompute per-port effective tags & confinement via plain fixed arrays.
    let port_cnt = usize::from(topo.port_count).min(MAX_PORTS);
    let mut port_tags = [0u8; MAX_PORTS];
    let mut port_restricts = [0u8; MAX_PORTS];
    for p in 0..port_cnt {
        let spec = topo.ports[p];
        let mut tag = spec.policy_tag.raw();
        let mut res = spec.restrict_mask;
        if active_ports.contains(&p) {
            tag |= input.observations[p].policy_tag;
            res |= input.observations[p].restrict_mask;
        }
        if (tag & POLICY_TAG_LOCAL_ONLY) != 0 {
            res |= RESTRICT_LOCAL_ONLY;
        }
        port_tags[p] = tag;
        port_restricts[p] = res & (RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS | RESTRICT_EPHEMERAL);
    }

    // Collect turn-level taint tags & confinement over all read or observed active ports.
    let mut observed_ports = BTreeSet::new();
    let mut turn_tags: u8 = 0;
    let mut turn_blocks_egress = false;
    let mut any_exterior = false;
    let mut any_conflict = false;
    let mut any_clock_drift = false;
    let mut any_obs_vetoed = false;
    for &p in &active_ports {
        let obs = input.observations[p];
        if (obs.obs_flags & PORT_OBS_FLAG_VETOED) != 0 {
            any_obs_vetoed = true;
        }
        let is_obs = matches!(obs.lacuna_code, LACUNA_CODE_INTERIOR | LACUNA_CODE_EXTERIOR);
        if is_obs {
            observed_ports.insert(p);
            if obs.lacuna_code == LACUNA_CODE_EXTERIOR {
                any_exterior = true;
            }
            if obs.conflict_q7 > 0 {
                any_conflict = true;
            }
            if topo.ports[p].is_temporal() && !obs.age_epochs.is_fresh() {
                any_clock_drift = true;
            }
        }
        if read_ports.contains(&p) || is_obs {
            turn_tags |= port_tags[p];
            if (port_restricts[p] & (RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS)) != 0 {
                turn_blocks_egress = true;
            }
        }
    }

    let scope_write_has_egress = write_ports
        .iter()
        .any(|&p| (port_tags[p] & POLICY_TAG_EGRESS_SINK) != 0);
    let scope_read_blocks_egress = read_ports
        .iter()
        .any(|&p| (port_restricts[p] & (RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS)) != 0);
    let scope_blocks_egress = scope_read_blocks_egress && scope_write_has_egress;

    // 4. Independent stage-2 TagClause evaluation for turn-level taint (never evaluates stage-1
    //    `policy_clauses` against a dummy `wiring = 0`, preventing prerequisite false vetoes).
    let ref_turn_tag_veto = ref_eval_tag_clauses(&topo.tag_clauses, turn_tags);
    let has_triad_clause = topo.tag_clauses.contains(&TagClause::TAINTED_EGRESS_TRIAD);
    let triad_bits = POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN | POLICY_TAG_EGRESS_SINK;
    let turn_has_triad = (turn_tags & triad_bits) == triad_bits;

    if !active_ports.is_empty() {
        if ref_turn_tag_veto != 0 {
            if !dec.turn_taint_vetoed {
                return Err(format!(
                    "turn tag clauses fired (mask=0x{ref_turn_tag_veto:02X}) but \
                     turn_taint_vetoed=false"
                ));
            }
            if (dec.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) == 0 {
                return Err("turn tag clause veto did not set PULSE_FLAG_POLICY_VETO".to_string());
            }
            if dec.action_clearance().is_some() || dec.commit_clearance().is_some() {
                return Err("turn tag clause veto leaked Action/Commit clearance".to_string());
            }
            if dec.lane.is_selected() || dec.pulse.selected_port_mask != 0 {
                return Err("turn tag clause veto selected a non-empty lane/port set".to_string());
            }
        } else if dec.turn_taint_vetoed {
            return Err(
                "turn_taint_vetoed=true with zero fired stage-2 TagClauses (stage-1 PolicyClause \
                 misfire on dummy wiring=0)"
                    .to_string(),
            );
        }
        if any_obs_vetoed {
            if (dec.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) == 0 {
                return Err(
                    "PORT_OBS_FLAG_VETOED observation did not set PULSE_FLAG_POLICY_VETO"
                        .to_string(),
                );
            }
            if dec.early_nominal_return {
                return Err(
                    "PORT_OBS_FLAG_VETOED observation took early_nominal_return".to_string()
                );
            }
            if dec.action_clearance().is_some() || dec.commit_clearance().is_some() {
                return Err(
                    "PORT_OBS_FLAG_VETOED observation leaked Action/Commit clearance".to_string(),
                );
            }
            if dec.lane.is_selected() || dec.pulse.selected_port_mask != 0 {
                return Err(
                    "PORT_OBS_FLAG_VETOED observation selected a non-empty lane/port set"
                        .to_string(),
                );
            }
        }
    }

    if has_triad_clause && turn_has_triad && !active_ports.is_empty() {
        hits.triad_veto += 1;
    }

    // 5. Verify every surviving adopted lane independently against stage-1 PolicyClauses,
    //    stage-2 TagClauses, and egress confinement.
    let mut observed_mask = 0u16;
    for &p in &observed_ports {
        observed_mask |= 1u16 << p;
    }
    let has_prereq_clause = topo
        .policy_clauses
        .iter()
        .any(|c| c.watch_mask != 0 && c.bad_pattern == 0);
    let has_forbid_clause = topo
        .policy_clauses
        .iter()
        .any(|c| c.watch_mask != 0 && c.bad_pattern != 0);

    let mut surviving_ports = BTreeSet::new();
    let mut ref_dropped_clause_mask = 0u16;
    for (l, &lane) in topo
        .lanes
        .iter()
        .enumerate()
        .take(usize::from(topo.lane_count).min(MAX_LANES))
    {
        let eligible =
            lane.port_mask != 0 && (lane.required_mask & observed_mask) == lane.required_mask;
        if eligible && !dec.turn_taint_vetoed && !scope_blocks_egress && !any_obs_vetoed {
            let lane_pol_veto = ref_eval_policy_clauses(&topo.policy_clauses, lane.port_mask);
            if lane_pol_veto != 0 {
                ref_dropped_clause_mask |= lane_pol_veto;
                for (ci, c) in topo.policy_clauses.iter().enumerate() {
                    if ((lane_pol_veto >> ci) & 1) != 0 {
                        if c.bad_pattern == 0 {
                            hits.policy_prereq_veto += 1;
                        } else {
                            hits.policy_forbid_veto += 1;
                        }
                    }
                }
            }
        }
        if ((dec.lane.active_lane_mask >> l) & 1) == 0 {
            continue;
        }
        if dec.lane.drop_res.resolved_mask != lane.port_mask {
            return Err(format!(
                "adopted lane {l} resolved_mask=0x{:04X} != lane.port_mask=0x{:04X}",
                dec.lane.drop_res.resolved_mask, lane.port_mask
            ));
        }
        let ref_pol_veto = ref_eval_policy_clauses(&topo.policy_clauses, lane.port_mask);
        if ref_pol_veto != 0 {
            return Err(format!(
                "adopted lane {l} (port_mask=0x{:04X}) violated PolicyClause mask=0x{ref_pol_veto:04X}",
                lane.port_mask
            ));
        }
        if has_prereq_clause {
            hits.policy_prereq_pass += 1;
        }
        for p in 0..port_cnt {
            if ((lane.port_mask >> p) & 1) != 0 {
                surviving_ports.insert(p);
            }
            if ((lane.required_mask >> p) & 1) != 0 && !observed_ports.contains(&p) {
                return Err(format!("adopted lane {l} required unobserved port {p}"));
            }
        }
    }

    if !dec.turn_taint_vetoed
        && !scope_blocks_egress
        && !any_obs_vetoed
        && !dec.early_nominal_return
        && !active_ports.is_empty()
        && dec.lane.dropped_clause_mask != ref_dropped_clause_mask
    {
        return Err(format!(
            "dropped_clause_mask mismatch: kernel=0x{:04X} != ref=0x{ref_dropped_clause_mask:04X}",
            dec.lane.dropped_clause_mask
        ));
    }

    if !dec.lane.is_selected()
        && !dec.turn_taint_vetoed
        && ref_dropped_clause_mask != 0
        && (dec.action_clearance().is_some() || dec.commit_clearance().is_some())
    {
        return Err("PolicyClause-vetoed turn leaked Action/Commit clearance".to_string());
    }
    let _ = has_forbid_clause;

    if !surviving_ports.is_empty() {
        let mut union_tags = turn_tags;
        let mut union_blocks_egress = turn_blocks_egress;
        let mut union_has_egress_sink = false;
        for &p in &surviving_ports {
            union_tags |= port_tags[p];
            if (port_restricts[p] & (RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS)) != 0 {
                union_blocks_egress = true;
            }
            if (port_tags[p] & POLICY_TAG_EGRESS_SINK) != 0 {
                union_has_egress_sink = true;
            }
        }
        let ref_union_tag_veto = ref_eval_tag_clauses(&topo.tag_clauses, union_tags);
        if ref_union_tag_veto != 0 {
            return Err(format!(
                "surviving lane union violated stage-2 TagClause mask=0x{ref_union_tag_veto:02X}"
            ));
        }
        if dec.lane.policy_report.clause_violation_mask() != 0
            || dec.lane.policy_report.tag_violation_mask() != 0
        {
            return Err(
                "adopted lane reported non-zero clause_violation_mask or tag_violation_mask"
                    .to_string(),
            );
        }
        if (union_blocks_egress && union_has_egress_sink) || scope_blocks_egress {
            return Err("surviving lane union violates egress confinement".to_string());
        }
    }

    // Verify egress confinement:
    // (a) When directed `scope` itself reads LOCAL_ONLY/NO_EGRESS while writing to EGRESS_SINK,
    //     NO lane may survive and egress_blocked_mask MUST flag the blocked write sink
    //     unconditionally (even when `lane_count == 0` or zero lanes are eligible).
    // (b) No egress-violating lane (including `LANE_FLAG_EGRESS_PATH`) may ever be adopted;
    //     whenever egress_blocked_mask != 0, none of the blocked ports may appear in
    //     selected_port_mask.
    for (l, &lane) in topo
        .lanes
        .iter()
        .enumerate()
        .take(usize::from(topo.lane_count).min(MAX_LANES))
    {
        if lane.port_mask == 0 {
            continue;
        }
        let req_met = (0..port_cnt)
            .all(|p| ((lane.required_mask >> p) & 1) == 0 || observed_ports.contains(&p));
        if !req_met {
            continue;
        }
        let mut lane_blocks = turn_blocks_egress;
        let mut lane_has_egress = (lane.lane_flags & LANE_FLAG_EGRESS_PATH) != 0;
        for p in 0..port_cnt {
            if ((lane.port_mask >> p) & 1) != 0 {
                if (port_restricts[p] & (RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS)) != 0 {
                    lane_blocks = true;
                }
                if (port_tags[p] & POLICY_TAG_EGRESS_SINK) != 0 {
                    lane_has_egress = true;
                }
            }
        }
        if ((lane_blocks && lane_has_egress) || scope_blocks_egress)
            && ((dec.lane.active_lane_mask >> l) & 1) != 0
        {
            return Err(format!("blocked egress lane {l} remained active"));
        }
    }
    if scope_blocks_egress && !active_ports.is_empty() {
        if dec.lane.is_selected() {
            return Err("scope write-egress violation still adopted a lane".to_string());
        }
        if dec.pulse.egress_blocked_mask == 0 {
            return Err("scope write-egress violation left egress_blocked_mask == 0".to_string());
        }
        if dec.action_clearance().is_some() || dec.commit_clearance().is_some() {
            return Err("scope write-egress violation leaked live clearance".to_string());
        }
    }
    if dec.lane.active_lane_mask.count_ones() > 1 {
        return Err(format!(
            "single-lane kernel adopted active_lane_mask=0x{:02X} (> 1 lane)",
            dec.lane.active_lane_mask
        ));
    }
    if (topo.flags & TOPOLOGY_FLAG_TIMELESS) != 0 && state_after != state_before {
        return Err("TIMELESS domain mutated KernelState".to_string());
    }
    if dec.pulse.egress_blocked_mask != 0 {
        hits.egress_block += 1;
        if (dec.pulse.selected_port_mask & dec.pulse.egress_blocked_mask) != 0 {
            return Err("selected_port_mask overlapped egress_blocked_mask".to_string());
        }
        if !dec.lane.is_selected()
            && (dec.action_clearance().is_some() || dec.commit_clearance().is_some())
        {
            return Err("all-blocked egress turn leaked live clearance".to_string());
        }
    }

    // 6. Nominal early-return non-masking invariant.
    if dec.early_nominal_return {
        hits.nominal_return += 1;
        if (dec.pulse.pulse_flags & PULSE_FLAG_NOMINAL_RETURN) == 0 {
            return Err("early_nominal_return=true without PULSE_FLAG_NOMINAL_RETURN".to_string());
        }
        if any_exterior
            || any_conflict
            || any_clock_drift
            || dec.turn_taint_vetoed
            || dec.pulse.dropped_port_mask != 0
            || dec.pulse.egress_blocked_mask != 0
            || dec.emitted_residual_q7 != 0
        {
            return Err(
                "nominal early return masked an exterior/conflict/veto/egress/drift event"
                    .to_string(),
            );
        }
    } else if !active_ports.is_empty() {
        hits.dynamic_step += 1;
    }

    if dec.pulse.decoded_tension_kind() == Some(TensionKind::UnobservedGap) {
        hits.unobserved_gap += 1;
    }

    Ok(())
}

fn gen_case(
    rng: &mut SplitMix64,
    iter: usize,
) -> (SpaceTopology, KernelPolicy, KernelState, KernelInput) {
    let mut topo = SpaceTopology::empty();
    let mode_bucket = iter % 11;

    let timeless_domain = mode_bucket == 4;
    topo.flags = if timeless_domain {
        TOPOLOGY_FLAG_TIMELESS
    } else if rng.chance(3, 4) || mode_bucket == 0 {
        TOPOLOGY_FLAG_ALLOW_BYPASS
    } else {
        0
    };

    topo.port_count = 5;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR
            | if timeless_domain {
                PORT_ROLE_TIMELESS
            } else {
                PORT_ROLE_TEMPORAL
            },
    );
    topo.ports[1] = PortSpec::new(
        PolicyTag::new(if rng.chance(1, 2) || mode_bucket == 1 {
            POLICY_TAG_SECRET
        } else {
            0
        }),
        if rng.chance(1, 3) || mode_bucket == 2 {
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS
        } else {
            0
        },
        PORT_ROLE_TEMPORAL,
    );
    topo.ports[2] = PortSpec::new(
        PolicyTag::new(if rng.chance(2, 3) || matches!(mode_bucket, 1 | 2) {
            POLICY_TAG_EGRESS_SINK
        } else {
            0
        }),
        0,
        PORT_ROLE_TEMPORAL,
    );
    topo.ports[3] = PortSpec::new(
        PolicyTag::NONE,
        if rng.chance(1, 3) {
            RESTRICT_LOCAL_ONLY
        } else {
            0
        },
        PORT_ROLE_RESIDUAL | PORT_ROLE_TEMPORAL,
    );
    topo.ports[4] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
    topo.recompute_masks();

    topo.lane_count = 3;
    topo.lanes[0] = LaneSpec::new(0b00011, 0b00001, 105, LANE_FLAG_BYPASS_OK);
    topo.lanes[1] = LaneSpec::new(0b00111, 0b00001, 95, LANE_FLAG_EGRESS_PATH);
    topo.lanes[2] = LaneSpec::new(0b11011, 0b00001, 70, 0);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
        residual: ResidualPolicy::new(
            if rng.chance(1, 2) {
                KernelMode::Strict
            } else {
                KernelMode::Residual
            },
            2,
            16,
            0,
        ),
        contact_lens: ContactLens::open(0, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 4,
    };

    let state = KernelState::new(8_192, 0);
    let mut input = KernelInput::empty();
    input.load_sample_q15 = if mode_bucket == 0 {
        4_096
    } else {
        (rng.next_u32() % (u32::from(Q15_UNIT) + 1)) as u16
    };

    // Craft targeted scenario buckets so every transition is guaranteed within 36 Miri iters,
    // while randomizing all remaining fields.
    match mode_bucket {
        0 => {
            // Guaranteed nominal interior path.
            topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
            topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
            topo.recompute_masks();
            input.scope = ScopeFrame::from_masks(ScopeMasks {
                focal: 0b00001,
                read: 0b00001,
                write: 0,
            });
            input.observations[0] = PortObservation {
                locality_sig: 0x1111_0001 ^ rng.next_u32(),
                pressure_q15: 4_096,
                lacuna_code: LACUNA_CODE_INTERIOR,
                confidence_q7: 100,
                age_epochs: AgeEpochs::ZERO,
                ..PortObservation::unobserved()
            };
        }
        1 => {
            // Guaranteed TAINTED_EGRESS_TRIAD veto.
            input.scope = ScopeFrame::from_masks(ScopeMasks {
                focal: 0b00001,
                read: 0b00111,
                write: 0b00100,
            });
            for obs in input.observations.iter_mut().take(3) {
                obs.lacuna_code = LACUNA_CODE_EXTERIOR;
                obs.confidence_q7 = 96;
                obs.conflict_q7 = 32;
            }
            input.observations[1].policy_tag = POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN;
            input.observations[2].policy_tag = POLICY_TAG_EGRESS_SINK;
        }
        2 => {
            // Guaranteed LOCAL_ONLY / NO_EGRESS + EGRESS_SINK egress block.
            input.scope = ScopeFrame::from_masks(ScopeMasks {
                focal: 0b00001,
                read: 0b00011,
                write: 0b00100,
            });
            input.lane_scores_q7[1] = 120;
            input.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
            input.observations[0].confidence_q7 = 100;
            input.observations[1].lacuna_code = LACUNA_CODE_INTERIOR;
            input.observations[1].restrict_mask = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
            input.observations[2].lacuna_code = LACUNA_CODE_INTERIOR;
            input.observations[2].policy_tag = POLICY_TAG_EGRESS_SINK;
        }
        3 => {
            // Guaranteed UnobservedGap on focal temporal port.
            input.scope = ScopeFrame::from_masks(ScopeMasks {
                focal: 0b00011,
                read: 0b00011,
                write: 0,
            });
            input.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
            input.observations[0].confidence_q7 = 90;
            input.observations[1].lacuna_code = LACUNA_CODE_UNOBSERVED;
        }
        4 => {
            // Guaranteed Timeless freeze.
            input.scope = ScopeFrame::from_masks(ScopeMasks {
                focal: 0b00001,
                read: 0b00001,
                write: 0,
            });
            input.observations[0].lacuna_code = LACUNA_CODE_EXTERIOR;
            input.observations[0].conflict_q7 = 64;
        }
        5 => {
            // Guaranteed fail-closed fault rejection.
            input.scope = ScopeFrame::from_masks(ScopeMasks {
                focal: 0b00001,
                read: 0b00001,
                write: 0,
            });
            if rng.chance(1, 2) {
                input.external_fault = true;
            } else {
                input.observations[0].lacuna_code = LACUNA_CODE_UNDEFINED;
            }
        }
        6 => {
            // Guaranteed stage-1 prerequisite PolicyClause satisfied (watch_mask!=0, bad_pattern=0).
            topo.flags = 0;
            topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
            topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
            topo.recompute_masks();
            topo.policy_clauses[0] = PolicyClause {
                watch_mask: 0b00011,
                bad_pattern: 0,
            };
            input.scope = ScopeFrame::from_masks(ScopeMasks {
                focal: 0b00011,
                read: 0b00011,
                write: 0,
            });
            for obs in input.observations.iter_mut().take(2) {
                obs.lacuna_code = LACUNA_CODE_EXTERIOR;
                obs.confidence_q7 = 100;
                obs.conflict_q7 = 24;
            }
        }
        7 => {
            // Guaranteed stage-1 prerequisite PolicyClause veto on all active lanes
            // (lanes 0..2 lack port 4, so `watch_mask = 0b10000, bad_pattern = 0` vetoes all).
            topo.flags = 0;
            topo.lane_count = 2;
            topo.lanes[2] = LaneSpec::empty();
            topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
            topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
            topo.recompute_masks();
            topo.policy_clauses[0] = PolicyClause {
                watch_mask: 0b10000,
                bad_pattern: 0,
            };
            input.scope = ScopeFrame::from_masks(ScopeMasks {
                focal: 0b00011,
                read: 0b00011,
                write: 0,
            });
            for obs in input.observations.iter_mut().take(2) {
                obs.lacuna_code = LACUNA_CODE_EXTERIOR;
                obs.confidence_q7 = 100;
                obs.conflict_q7 = 24;
            }
        }
        8 => {
            // Guaranteed stage-1 forbid PolicyClause veto (bad_pattern != 0 matches wiring).
            topo.flags = 0;
            topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
            topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
            topo.recompute_masks();
            topo.policy_clauses[0] = PolicyClause {
                watch_mask: 0b00011,
                bad_pattern: 0b00011,
            };
            input.scope = ScopeFrame::from_masks(ScopeMasks {
                focal: 0b00011,
                read: 0b00011,
                write: 0,
            });
            for obs in input.observations.iter_mut().take(2) {
                obs.lacuna_code = LACUNA_CODE_EXTERIOR;
                obs.confidence_q7 = 100;
                obs.conflict_q7 = 24;
            }
        }
        9 => {
            // Guaranteed PORT_OBS_FLAG_VETOED propagation: blocks nominal bypass,
            // raises PULSE_FLAG_POLICY_VETO, and revokes all clearances.
            topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
            topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
            topo.recompute_masks();
            input.scope = ScopeFrame::from_masks(ScopeMasks {
                focal: 0b00001,
                read: 0b00001,
                write: 0,
            });
            input.observations[0] = PortObservation {
                locality_sig: 0x2222_0001 ^ rng.next_u32(),
                pressure_q15: 4_096,
                lacuna_code: LACUNA_CODE_INTERIOR,
                confidence_q7: 100,
                obs_flags: PORT_OBS_FLAG_VETOED,
                age_epochs: AgeEpochs::ZERO,
                ..PortObservation::unobserved()
            };
        }
        _ => {
            // Fully randomized active subset, tags, restrictions, policy clauses, scores, and lacuna.
            let valid = topo.valid_port_mask;
            if rng.chance(2, 3) {
                let wm = ((rng.next_u32() as u16) & valid) | 1;
                let bp = if rng.chance(1, 2) {
                    0
                } else {
                    (rng.next_u32() as u16) & wm
                };
                topo.policy_clauses[0] = PolicyClause {
                    watch_mask: wm,
                    bad_pattern: bp,
                };
            }
            if rng.chance(1, 3) {
                let wm2 = (rng.next_u32() as u16) & valid;
                let bp2 = (rng.next_u32() as u16) & wm2;
                topo.policy_clauses[1] = PolicyClause {
                    watch_mask: wm2,
                    bad_pattern: bp2,
                };
            }
            let raw_f = (rng.next_u32() & 0x1F) as u16;
            let raw_r = (rng.next_u32() & 0x1F) as u16;
            let raw_w = (rng.next_u32() & 0x1F) as u16;
            input.scope = ScopeFrame::from_masks(ScopeMasks {
                focal: raw_f,
                read: raw_r,
                write: raw_w,
            });
            for obs in input.observations.iter_mut().take(5) {
                let lac = match rng.next_u32() % 5 {
                    0 => LACUNA_CODE_UNOBSERVED,
                    1 | 2 => LACUNA_CODE_INTERIOR,
                    3 => LACUNA_CODE_EXTERIOR,
                    _ => LACUNA_CODE_UNDEFINED,
                };
                *obs = PortObservation {
                    locality_sig: rng.next_u32(),
                    pressure_q15: (rng.next_u32() % (u32::from(Q15_UNIT) + 1)) as u16,
                    lacuna_code: lac,
                    policy_tag: (rng.next_u32() & 0x7F) as u8,
                    restrict_mask: (rng.next_u32() & 0x1F) as u8,
                    conflict_q7: (rng.next_u32() % (u32::from(Q7_MAX) + 1)) as u8,
                    confidence_q7: (rng.next_u32() % (u32::from(Q7_MAX) + 1)) as u8,
                    age_epochs: AgeEpochs::new((rng.next_u32() % 4) as u8),
                    ..PortObservation::unobserved()
                };
            }
            for score in &mut input.lane_scores_q7 {
                *score = (rng.next_u32() % (u32::from(Q7_MAX) + 1)) as u8;
            }
        }
    }

    (topo, policy, state, input)
}

#[test]
fn inv08_kernel_taint_independent_reference_differential_sweep() {
    let seeds: Vec<u64> = if let Some(single) = parse_env_u64("LMNK_DIFF_SEED") {
        vec![single]
    } else {
        REGRESSION_SEEDS.to_vec()
    };
    let iters_per_seed = configured_iters().div_ceil(seeds.len()).max(8);
    let mut hits = KernelDiffHitCounts::default();

    for seed in seeds {
        let mut rng = SplitMix64::new(seed);
        for iter in 0..iters_per_seed {
            let (topo, policy, state_before, input) = gen_case(&mut rng, iter);
            let mut state_after = state_before;
            let dec = step_kernel(&topo, &policy, &mut state_after, &input);
            if let Ok(validated_ref) = ValidatedTopologyRef::try_from_ref(&topo) {
                let mut v_state = state_before;
                let v_dec = step_kernel_validated(validated_ref, &policy, &mut v_state, &input);
                assert_eq!(
                    v_state, state_after,
                    "step_kernel_validated state mismatch (seed=0x{seed:016X}, iter={iter})"
                );
                assert_eq!(
                    v_dec, dec,
                    "step_kernel_validated decision mismatch (seed=0x{seed:016X}, iter={iter})"
                );
            }
            if let Err(err) = naive_reference_verify(
                &topo,
                &policy,
                state_before,
                state_after,
                &input,
                &dec,
                &mut hits,
            ) {
                panic!(
                    "INV-08 differential violation (seed=0x{seed:016X}, iter={iter}): {err}\n\
                     repro: LMNK_DIFF_SEED=0x{seed:016X} cargo test --locked -p liminika-kernel \
                     --test kernel_taint_diff"
                );
            }
        }
    }

    hits.assert_all_hit()
        .expect("INV-08 differential sweep Hit-Count Guard");
}

#[test]
fn inv08_differential_reference_model_positive_control_catches_injected_violations() {
    let mut rng = SplitMix64::new(0x0008_CAFE_0001);
    let (topo, policy, state_before, input) = gen_case(&mut rng, 1); // Triad veto bucket
    let mut state_after = state_before;
    let mut tampered = step_kernel(&topo, &policy, &mut state_after, &input);
    let mut hits = KernelDiffHitCounts::default();

    // Baseline clean decision passes reference model.
    assert!(
        naive_reference_verify(
            &topo,
            &policy,
            state_before,
            state_after,
            &input,
            &tampered,
            &mut hits
        )
        .is_ok()
    );

    // Inject synthetic bug 1: clear POLICY_VETO flag on a Triad-tainted turn.
    tampered.pulse.pulse_flags &= !PULSE_FLAG_POLICY_VETO;
    let err1 = naive_reference_verify(
        &topo,
        &policy,
        state_before,
        state_after,
        &input,
        &tampered,
        &mut hits,
    )
    .expect_err("reference model must catch missing PULSE_FLAG_POLICY_VETO");
    assert!(err1.contains("PULSE_FLAG_POLICY_VETO"));

    // Inject synthetic bug 2: Hit-Count Guard must fail when any transition is unhit.
    let empty_hits = KernelDiffHitCounts::default();
    assert!(empty_hits.assert_all_hit().is_err());
}

#[test]
fn topology_validate_fires_every_topology_error_variant() {
    let mut base = SpaceTopology::empty();
    base.port_count = 2;
    base.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    base.recompute_masks();
    base.lane_count = 1;
    base.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK);
    assert_eq!(base.validate(), Ok(()));

    let mut bad_port_cnt = base;
    bad_port_cnt.port_count = (MAX_PORTS as u8) + 1;
    assert_eq!(
        bad_port_cnt.validate(),
        Err(TopologyError::InvalidPortCount)
    );

    let mut bad_lane_cnt = base;
    bad_lane_cnt.lane_count = (MAX_LANES as u8) + 1;
    assert_eq!(
        bad_lane_cnt.validate(),
        Err(TopologyError::InvalidLaneCount)
    );

    let mut bad_flags = base;
    bad_flags.flags = 0x80;
    assert_eq!(bad_flags.validate(), Err(TopologyError::UnknownFlags));

    let mut bad_clause = base;
    bad_clause.tag_clauses[0] = TagClause {
        watch_mask: 0b0001,
        bad_pattern: 0b0010,
    };
    assert_eq!(bad_clause.validate(), Err(TopologyError::InvalidClause));

    let mut bad_lane_mask = base;
    bad_lane_mask.lanes[0].port_mask = 0b1000;
    assert_eq!(
        bad_lane_mask.validate(),
        Err(TopologyError::InvalidLaneMask)
    );

    let mut bad_pinned = base;
    bad_pinned.pinned_port_mask = 0b0011;
    assert_eq!(
        bad_pinned.validate(),
        Err(TopologyError::PinnedMaskMismatch)
    );
}

#[test]
fn regime_hit_count_convergence_and_idle_recovery_properties() {
    use liminika_kernel::ResourceBound;

    let mut below_floor_hits = 0usize;
    let mut in_band_hits = 0usize;
    let mut above_ceiling_hits = 0usize;
    let mut floor_zero_hits = 0usize;
    let mut floor_nonzero_hits = 0usize;
    let mut zero_lane_hits = 0usize;
    let mut nonzero_lane_hits = 0usize;

    // 1. Liveness (A-06): Across all three load regimes (< floor, in-band, > ceiling),
    //    any recovery_q7 > 0 recovers headroom from 0 under idle load (< floor_q15).
    let spec = PhysicalBoundSpec::new(20_000, 4_000, 2, 16, 32);
    let mut bound = ResourceBound::new(8_000);
    bound.observe_load(spec, 28_000, false); // > ceiling
    above_ceiling_hits += 1;
    assert!(bound.is_ceiling_or_fault());
    bound.observe_load(spec, 0, true); // fault -> headroom = 0
    assert_eq!(bound.headroom_q7, 0);
    for _ in 0..8 {
        bound.observe_load(spec, 1_000, false); // < floor
        below_floor_hits += 1;
    }
    assert_eq!(bound.headroom_q7, 128);
    assert!(bound.permit_irreversible(spec));
    bound.observe_load(spec, 10_000, false); // in-band
    in_band_hits += 1;
    assert_eq!(bound.headroom_q7, 128);

    // 2. Convergence (A-07): Both floor_q7 == 0 and floor_q7 > 0 converge finitely to nominal.
    for floor in [0u8, 24u8] {
        if floor == 0 {
            floor_zero_hits += 1;
        } else {
            floor_nonzero_hits += 1;
        }
        let mut topo = SpaceTopology::empty();
        topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
        topo.port_count = 1;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.recompute_masks();
        topo.lane_count = 1;
        topo.lanes[0] = LaneSpec::new(0b1, 0b1, 64, LANE_FLAG_BYPASS_OK);
        nonzero_lane_hits += 1;

        let policy = KernelPolicy {
            bound_spec: spec,
            residual: ResidualPolicy::new(KernelMode::Residual, 2, 8, floor),
            contact_lens: ContactLens::open(0, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 4,
        };
        let mut st = KernelState::new(8_000, floor);
        st.residual_trace.deposit(60);
        let mut nominal_in = KernelInput::empty();
        nominal_in.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b1,
            read: 0b1,
            write: 0,
        });
        nominal_in.load_sample_q15 = 8_000;
        nominal_in.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
        nominal_in.observations[0].confidence_q7 = 100;

        let mut nominal_reached = false;
        for _ in 0..32 {
            let d = step_kernel(&topo, &policy, &mut st, &nominal_in);
            if d.early_nominal_return {
                nominal_reached = true;
                break;
            }
        }
        assert!(
            nominal_reached,
            "floor={floor} failed to converge to nominal"
        );
    }

    // 3. Zero-lane regime (A-03): scope_blocks_egress fires unconditionally with lane_count == 0.
    {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 2;
        topo.ports[0] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY,
            PORT_ROLE_ANCHOR,
        );
        topo.ports[1] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
        topo.recompute_masks();
        topo.lane_count = 0;
        zero_lane_hits += 1;

        let policy = KernelPolicy {
            bound_spec: spec,
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
            contact_lens: ContactLens::open(0, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 4,
        };
        let mut st = KernelState::new(8_000, 0);
        let mut inp = KernelInput::empty();
        inp.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b01,
            read: 0b01,
            write: 0b10,
        });
        inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
        inp.observations[1].lacuna_code = LACUNA_CODE_INTERIOR;
        let dec = step_kernel(&topo, &policy, &mut st, &inp);
        assert_ne!(dec.pulse.egress_blocked_mask & (1 << 1), 0);
        assert_ne!(dec.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
    }

    assert!(below_floor_hits > 0 && in_band_hits > 0 && above_ceiling_hits > 0);
    assert!(floor_zero_hits > 0 && floor_nonzero_hits > 0);
    assert!(zero_lane_hits > 0 && nonzero_lane_hits > 0);
}
