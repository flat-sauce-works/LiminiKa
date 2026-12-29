// name: fuzz/fuzz_targets/kernel_taint_diff.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Differential libFuzzer target verifying Turn-Taint TCAM, policy veto, and kernel determinism.

#![no_main]
#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use libfuzzer_sys::fuzz_target;
use liminika_core::{VECTOR_LEN, scale_authorized};
use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, LaneSpec, MAX_LANES, PORT_ROLE_ANCHOR,
    PORT_ROLE_RESIDUAL, PORT_ROLE_TEMPORAL, PORT_ROLE_TIMELESS, PhysicalBoundSpec, PortSpec,
    ResidualPolicy, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS, TOPOLOGY_FLAG_TIMELESS, step_kernel,
};
use liminika_liminal::{
    AgeEpochs, CLEARANCE_CODE_NONE, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR,
    LACUNA_CODE_UNDEFINED, MAX_PORTS, POLICY_TAG_EGRESS_SINK, POLICY_TAG_KNOWN_MASK,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN,
    PULSE_FLAG_FAULT, PULSE_FLAG_NOMINAL_RETURN, PULSE_FLAG_POLICY_VETO, PolicyClause, PolicyTag,
    PortObservation, Q7_MAX, Q15_UNIT, RESTRICT_EPHEMERAL, RESTRICT_KNOWN_MASK,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame, ScopeMasks, TagClause,
};

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn next_u8(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    fn next_u16(&mut self) -> u16 {
        u16::from_le_bytes([self.next_u8(), self.next_u8()])
    }

    fn next_u32(&mut self) -> u32 {
        u32::from_le_bytes([
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
        ])
    }
}

fuzz_target!(|data: &[u8]| {
    let mut cur = ByteCursor { data, pos: 0 };

    let mut topo = SpaceTopology::empty();
    let mode_byte = cur.next_u8();
    let is_timeless = (mode_byte & 0x01) != 0;
    topo.flags = if is_timeless {
        TOPOLOGY_FLAG_TIMELESS
    } else if (mode_byte & 0x02) != 0 {
        TOPOLOGY_FLAG_ALLOW_BYPASS
    } else {
        0
    };

    let port_count = ((cur.next_u8() % 6) + 1) as usize;
    topo.port_count = port_count as u8;
    for p in 0..port_count {
        let tag = cur.next_u8() & POLICY_TAG_KNOWN_MASK;
        let mut restrict = cur.next_u8() & RESTRICT_KNOWN_MASK;
        let role = if p == 0 {
            restrict |= RESTRICT_PINNED;
            PORT_ROLE_ANCHOR
                | if is_timeless {
                    PORT_ROLE_TIMELESS
                } else {
                    PORT_ROLE_TEMPORAL
                }
        } else {
            match cur.next_u8() % 3 {
                0 => PORT_ROLE_TEMPORAL,
                1 => PORT_ROLE_RESIDUAL | PORT_ROLE_TEMPORAL,
                _ => PORT_ROLE_TIMELESS,
            }
        };
        let eff_tag = tag | if p == 0 { POLICY_TAG_PINNED_GUARD } else { 0 };
        topo.ports[p] = PortSpec::new(PolicyTag::new(eff_tag), restrict, role);
    }
    topo.recompute_masks();

    let valid_mask = topo.valid_port_mask;
    let lane_count = ((cur.next_u8() % 4) + 1) as usize;
    topo.lane_count = lane_count as u8;
    for l in 0..lane_count {
        let raw_mask = (cur.next_u16() & valid_mask) | 1;
        let req_mask = cur.next_u16() & raw_mask;
        let prio = cur.next_u8() % (Q7_MAX + 1);
        let lflags = match cur.next_u8() % 3 {
            0 => LANE_FLAG_BYPASS_OK,
            1 => LANE_FLAG_EGRESS_PATH,
            _ => 0,
        };
        topo.lanes[l] = LaneSpec::new(raw_mask, req_mask, prio, lflags);
    }
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    if (mode_byte & 0x10) != 0 {
        let wm = (cur.next_u16() & valid_mask) | 1;
        let bp = if (mode_byte & 0x20) != 0 {
            0
        } else {
            cur.next_u16() & wm
        };
        topo.policy_clauses[0] = PolicyClause {
            watch_mask: wm,
            bad_pattern: bp,
        };
    }
    if (mode_byte & 0x40) != 0 {
        let wm = cur.next_u16() & valid_mask;
        let bp = cur.next_u16() & wm;
        topo.policy_clauses[1] = PolicyClause {
            watch_mask: wm,
            bad_pattern: bp,
        };
    }

    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
        residual: ResidualPolicy::new(
            if (mode_byte & 0x04) != 0 {
                KernelMode::Residual
            } else {
                KernelMode::Strict
            },
            2,
            16,
            0,
        ),
        contact_lens: ContactLens::open(0, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 4,
    };

    let state_before = KernelState::new(8_192, 0);
    let mut state_after = state_before;

    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: cur.next_u16() & valid_mask,
        read: cur.next_u16() & valid_mask,
        write: cur.next_u16() & valid_mask,
    });
    input.load_sample_q15 = cur.next_u16() % (Q15_UNIT + 1);
    input.external_fault = (mode_byte & 0x08) != 0;

    for p in 0..port_count {
        let lac = cur.next_u8() & 0x03;
        input.observations[p] = PortObservation {
            locality_sig: cur.next_u32(),
            pressure_q15: cur.next_u16() % (Q15_UNIT + 1),
            lacuna_code: lac,
            policy_tag: cur.next_u8() & POLICY_TAG_KNOWN_MASK,
            restrict_mask: cur.next_u8() & RESTRICT_KNOWN_MASK,
            conflict_q7: cur.next_u8() % (Q7_MAX + 1),
            confidence_q7: cur.next_u8() % (Q7_MAX + 1),
            age_epochs: AgeEpochs::new(cur.next_u8() % 4),
            ..PortObservation::unobserved()
        };
    }
    for s in &mut input.lane_scores_q7 {
        *s = cur.next_u8() % (Q7_MAX + 1);
    }

    let dec = step_kernel(&topo, &policy, &mut state_after, &input);

    // Independent naive set-based invariant verification.
    let active_ports: BTreeSet<usize> = (0..MAX_PORTS)
        .filter(|&p| ((input.scope.active_mask() >> p) & 1) != 0)
        .collect();
    let obs_fault = active_ports.iter().any(|&p| {
        input.observations[p].is_fault()
            || input.observations[p].lacuna_code == LACUNA_CODE_UNDEFINED
    });
    if input.external_fault || obs_fault || topo.validate().is_err() {
        assert_ne!(dec.pulse.pulse_flags & PULSE_FLAG_FAULT, 0);
        assert!(dec.action_clearance().is_none());
        assert!(dec.commit_clearance().is_none());
        assert_eq!(dec.pulse.clearance_code(), CLEARANCE_CODE_NONE);
        return;
    }

    assert!(dec.lane.active_lane_mask.count_ones() <= 1);
    if is_timeless {
        assert_eq!(state_after, state_before);
        assert_eq!(dec.emitted_residual_q7, 0);
    }

    let mut port_tags = [0u8; MAX_PORTS];
    let mut port_restricts = [0u8; MAX_PORTS];
    for p in 0..port_count {
        let mut t = topo.ports[p].policy_tag.raw();
        let mut r = topo.ports[p].restrict_mask;
        if active_ports.contains(&p) {
            t |= input.observations[p].policy_tag;
            r |= input.observations[p].restrict_mask;
        }
        if (t & POLICY_TAG_LOCAL_ONLY) != 0 {
            r |= RESTRICT_LOCAL_ONLY;
        }
        port_tags[p] = t;
        port_restricts[p] = r & (RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS | RESTRICT_EPHEMERAL);
    }

    let mut turn_tags = 0u8;
    let mut turn_blocks_egress = false;
    for &p in &active_ports {
        let is_obs = matches!(
            input.observations[p].lacuna_code,
            LACUNA_CODE_INTERIOR | LACUNA_CODE_EXTERIOR
        );
        if ((input.scope.read_mask >> p) & 1) != 0 || is_obs {
            turn_tags |= port_tags[p];
            if (port_restricts[p] & (RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS)) != 0 {
                turn_blocks_egress = true;
            }
        }
    }

    let triad = POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN | POLICY_TAG_EGRESS_SINK;
    if (turn_tags & triad) == triad && !active_ports.is_empty() {
        assert!(dec.turn_taint_vetoed);
        assert_ne!(dec.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
        assert!(dec.action_clearance().is_none());
        assert!(dec.commit_clearance().is_none());
        assert_eq!(dec.lane.active_lane_mask, 0);
    } else if !active_ports.is_empty() {
        // Prerequisite stage-1 PolicyClause (bad_pattern == 0) must never cause turn_taint_vetoed.
        assert!(!dec.turn_taint_vetoed);
    }

    if dec.early_nominal_return {
        assert_ne!(dec.pulse.pulse_flags & PULSE_FLAG_NOMINAL_RETURN, 0);
        assert!(!dec.turn_taint_vetoed);
        assert_eq!(dec.pulse.dropped_port_mask, 0);
        assert_eq!(dec.pulse.egress_blocked_mask, 0);
    }

    if dec.lane.active_lane_mask != 0 {
        let primary = usize::from(dec.lane.primary_lane);
        assert!(primary < lane_count);
        let resolved = dec.lane.drop_res.resolved_mask;
        for c in &topo.policy_clauses {
            if c.watch_mask != 0 {
                assert_ne!(resolved & c.watch_mask, c.bad_pattern);
            }
        }
        if turn_blocks_egress {
            assert_eq!(topo.lanes[primary].lane_flags & LANE_FLAG_EGRESS_PATH, 0);
        }
    }

    if let Some(clearance) = dec.action_clearance() {
        let lane_vecs = [[16i8; VECTOR_LEN]; MAX_LANES];
        let composed = scale_authorized(clearance, &dec, &lane_vecs);
        if dec.turn_taint_vetoed || dec.early_nominal_return || dec.lane.active_lane_mask == 0 {
            assert!(composed.is_none());
        }
        if turn_blocks_egress
            && (clearance.as_ref().combined_tags.raw() & POLICY_TAG_EGRESS_SINK) != 0
        {
            assert!(composed.is_none());
        }
    }
});
