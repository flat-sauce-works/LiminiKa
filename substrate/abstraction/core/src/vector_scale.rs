// name: substrate/abstraction/core/src/vector_scale.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic single-vector 64-element signed Q0.7/Q0.15 headroom scaler
//! ([`ScaledVector64`], [`scale_vector_64_q7`], [`scale_authorized`]).
//!
//! Scales the single adopted lane's 64-element signed vector by `headroom_q7` in one branchless
//! pass (`0 fdiv`, `0 idiv`, `0 float`, `0 alloc`, `0 unsafe`), auto-vectorizing cleanly under
//! `+avx2,+fma`.
//!
//! # Compile-Time Clearance Enforcement
//!
//! 1. An [`liminika_liminal::Observed`] clearance cannot authorize [`scale_authorized`] (`E0308`):
//!
//! ```compile_fail,E0308
//! use liminika_core::{VECTOR_LEN, scale_authorized};
//! use liminika_kernel::{KernelDecision, MAX_LANES, JunctionMatchInfo};
//! use liminika_liminal::{Clearance, Observed};
//!
//! fn deny_observed(
//!     obs: &Clearance<Observed, JunctionMatchInfo>,
//!     dec: &KernelDecision,
//!     vecs: &[[i8; VECTOR_LEN]; MAX_LANES],
//! ) {
//!     let _ = scale_authorized(obs, dec, vecs);
//! }
//! ```
//!
//! 2. A raw [`liminika_kernel::JunctionLink`] cannot bypass [`liminika_liminal::Clearance`] into
//! [`scale_authorized`] (`E0308`):
//!
//! ```compile_fail,E0308
//! use liminika_core::{VECTOR_LEN, scale_authorized};
//! use liminika_kernel::{KernelDecision, MAX_LANES, JunctionLink, VerifiedLink};
//!
//! fn deny_raw_link(
//!     link: &JunctionLink<VerifiedLink>,
//!     dec: &KernelDecision,
//!     vecs: &[[i8; VECTOR_LEN]; MAX_LANES],
//! ) {
//!     let _ = scale_authorized(link, dec, vecs);
//! }
//! ```

#![deny(missing_docs)]

use core::mem::{align_of, size_of};

use liminika_kernel::{JunctionMatchInfo, KernelDecision, MAX_LANES};
use liminika_liminal::{
    ATOMIC_FRAME_BYTES, Action, Clearance, MAX_PORTS, POLICY_TAG_EGRESS_SINK,
    POLICY_TAG_LOCAL_ONLY, Q7_SHIFT, Q7_UNIT, restrict_blocks_egress,
};

use crate::invariants::{I32_SIGN_SHIFT, POD_SIZE_SCALED_VECTOR64, Q7_SIGNED_MIN_I8, VECTOR_LEN};

/// Dual-precision 192-byte (`#[repr(C, align(64))]`, zero implicit padding) output of
/// [`scale_vector_64_q7`] and [`scale_authorized`].
///
/// Both arrays are derived in one branchless pass from the integer product:
/// - `q7`: symmetric signed Q0.7 elements in `[-127, 127]`.
/// - `q15`: sub-LSB signed Q0.15 elements in `[-32512, 32512]` (`256 = 1 Q0.7 LSB`), preventing
///   quantization-to-zero dead zones under physical headroom contraction.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScaledVector64 {
    /// Symmetric signed Q0.7 elements (`[-127, 127]`).
    pub q7: [i8; VECTOR_LEN],
    /// Sub-LSB symmetric signed Q0.15 elements (`[-32512, 32512]`).
    pub q15: [i16; VECTOR_LEN],
}

impl ScaledVector64 {
    /// Returns an all-zero fail-closed [`ScaledVector64`].
    #[inline(always)]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            q7: [0i8; VECTOR_LEN],
            q15: [0i16; VECTOR_LEN],
        }
    }

    /// Returns `true` when every `q7` and `q15` element is identically `0`.
    #[inline]
    #[must_use]
    pub const fn is_zero(&self) -> bool {
        let mut i = 0usize;
        while i < VECTOR_LEN {
            if self.q7[i] != 0 || self.q15[i] != 0 {
                return false;
            }
            i += 1;
        }
        true
    }
}

impl Default for ScaledVector64 {
    #[inline(always)]
    fn default() -> Self {
        Self::zeroed()
    }
}

#[inline(always)]
const fn select_i8(cond: bool, a: i8, b: i8) -> i8 {
    let mask = 0u8.wrapping_sub(cond as u8);
    (((a as u8) & mask) | ((b as u8) & !mask)) as i8
}

/// Branchless single-vector Q0.7/Q0.15 headroom scaler (`0 alloc`, `0 float`, `0 div`, `0 unsafe`).
///
/// Clamps asymmetric `i8::MIN` (`-128`) symmetrically to `-127` and caps `scale_q7` at `Q7_UNIT`
/// (`128`), emitting exact half-ULP symmetric-rounded `q7` and sub-LSB `q15` outputs.
#[inline]
#[must_use]
pub const fn scale_vector_64_q7(vec: &[i8; VECTOR_LEN], scale_q7: u8) -> ScaledVector64 {
    let mut out = ScaledVector64::zeroed();
    if scale_q7 == 0 {
        return out;
    }
    let scale = if scale_q7 > Q7_UNIT {
        Q7_UNIT as i32
    } else {
        scale_q7 as i32
    };
    let round_half = 1i32 << (Q7_SHIFT - 1);
    let mut elem = 0usize;
    while elem < VECTOR_LEN {
        let raw = vec[elem];
        let q = select_i8(raw == i8::MIN, Q7_SIGNED_MIN_I8, raw) as i32;
        let prod = q * scale;
        let sign = prod >> I32_SIGN_SHIFT;
        let abs_p = (prod ^ sign).wrapping_sub(sign);
        let mag_q7 = (abs_p + round_half) >> Q7_SHIFT;
        let rounded_q7 = (mag_q7 ^ sign).wrapping_sub(sign);
        out.q7[elem] = rounded_q7 as i8;
        out.q15[elem] = (prod << 1) as i16;
        elem += 1;
    }
    out
}

#[inline(always)]
const fn channel_touches_blocked(channel_id: u16, blocked: u16) -> bool {
    if blocked == 0 {
        return false;
    }
    if (channel_id as usize) < MAX_PORTS {
        ((blocked >> channel_id) & 1) != 0
    } else {
        false
    }
}

#[inline]
const fn scale_selected_lane_vector(
    decision: &KernelDecision,
    lane_vectors: &[[i8; VECTOR_LEN]; MAX_LANES],
) -> Option<ScaledVector64> {
    if decision.early_nominal_return
        || decision.turn_taint_vetoed
        || decision.pulse.is_fault()
        || decision.pulse.selected_port_mask == 0
        || !decision.lane.policy_report.is_clear()
        || !decision.lane.drop_res.feasible
        || !decision.lane.is_selected()
        || (decision.lane.primary_lane as usize) >= MAX_LANES
        || decision.lane.active_lane_mask != (1u8 << decision.lane.primary_lane)
    {
        return None;
    }
    let lane_idx = decision.lane.primary_lane as usize;
    Some(scale_vector_64_q7(
        &lane_vectors[lane_idx],
        decision.pulse.headroom_q7,
    ))
}

/// Clearance-gated `Lv.1 kernel -> Lv.2 core` bridge scaling the single adopted lane's 64-element
/// vector by `decision.pulse.headroom_q7` strictly when a live epoch-bound `Lv.1`-minted
/// [`Clearance<Action, JunctionMatchInfo>`] witness is presented against an eligible [`KernelDecision`].
///
/// Rejects fail-closed (`None`) if the witness carries zero energy, does not match
/// `decision.pulse.epoch_id`, touches a port blocked by egress confinement (across witness
/// endpoints or the adopted lane's resolved port mask), conflicts with turn-level local/no-egress
/// taint symmetrically across both witness and pulse tags, or if `decision` is nominal, faulted,
/// vetoed, infeasible, or lacks a valid single adopted lane.
#[inline]
#[must_use]
pub const fn scale_authorized(
    clearance: &Clearance<Action, JunctionMatchInfo>,
    decision: &KernelDecision,
    lane_vectors: &[[i8; VECTOR_LEN]; MAX_LANES],
) -> Option<ScaledVector64> {
    let info = clearance.as_ref();
    if info.link_energy_q7 == 0 {
        return None;
    }
    match clearance.bound_epoch() {
        Some(bound) if bound.raw() == decision.pulse.epoch_id.raw() => {}
        _ => return None,
    }
    let blocked = decision.pulse.egress_blocked_mask;
    if blocked != 0
        && (channel_touches_blocked(info.left_channel, blocked)
            || channel_touches_blocked(info.right_channel, blocked)
            || (decision.lane.drop_res.resolved_mask & blocked) != 0)
    {
        return None;
    }
    let combined_restrict = info.combined_restrict | decision.pulse.taint_restrict_mask;
    let has_local_only = info.combined_tags.has_any(POLICY_TAG_LOCAL_ONLY)
        || (decision.pulse.active_tag_mask & POLICY_TAG_LOCAL_ONLY) != 0;
    let has_egress_sink = info.combined_tags.has_any(POLICY_TAG_EGRESS_SINK)
        || (decision.pulse.active_tag_mask & POLICY_TAG_EGRESS_SINK) != 0;
    if has_egress_sink && (restrict_blocks_egress(combined_restrict) || has_local_only) {
        return None;
    }
    scale_selected_lane_vector(decision, lane_vectors)
}

const _: () = {
    assert!(size_of::<ScaledVector64>() == POD_SIZE_SCALED_VECTOR64);
    assert!(align_of::<ScaledVector64>() == ATOMIC_FRAME_BYTES);
};

#[cfg(test)]
mod tests {
    use core::mem::offset_of;

    use super::*;

    #[test]
    fn vector_scale_layout_symmetry_and_zero_scale() {
        assert_eq!(offset_of!(ScaledVector64, q7), 0);
        assert_eq!(offset_of!(ScaledVector64, q15), 64);

        let mut vec = [0i8; VECTOR_LEN];
        vec[0] = i8::MIN;
        vec[1] = 127;
        vec[2] = -64;
        vec[3] = 64;
        let full = scale_vector_64_q7(&vec, Q7_UNIT);
        assert_eq!(full.q7[0], -127);
        assert_eq!(full.q15[0], -127 * 256);
        assert_eq!(full.q7[1], 127);
        assert_eq!(full.q15[1], 127 * 256);
        assert_eq!(full.q7[2], -64);
        assert_eq!(full.q7[3], 64);

        let half = scale_vector_64_q7(&vec, 64);
        assert_eq!(half.q7[0], -64);
        assert_eq!(half.q7[1], 64);
        assert_eq!(half.q7[2], -32);
        assert_eq!(half.q7[3], 32);

        assert!(scale_vector_64_q7(&vec, 0).is_zero());
    }

    #[test]
    fn scale_authorized_rejects_vetoed_infeasible_and_egress_blocked_decisions() {
        use liminika_kernel::{
            ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
            LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology,
            step_kernel,
        };
        use liminika_liminal::{
            LACUNA_CODE_INTERIOR, PolicyEvalReport, PolicyTag, ScopeFrame, ScopeMasks,
        };

        let mut topo = SpaceTopology::empty();
        topo.port_count = 2;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.recompute_masks();
        topo.lane_count = 1;
        topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, 0);

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0x12_34_56_78, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };
        let mut state = KernelState::new(4_096, 0);
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b01,
            read: 0b11,
            write: 0,
        });
        input.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
        input.observations[0].confidence_q7 = 100;
        input.observations[0].locality_sig = 0x12_34_56_78;
        input.observations[1].lacuna_code = LACUNA_CODE_INTERIOR;
        input.observations[1].confidence_q7 = 100;
        input.observations[1].locality_sig = 0x12_34_56_78;

        let clean_dec = step_kernel(&topo, &policy, &mut state, &input);
        let witness = clean_dec
            .action_clearance()
            .expect("clean decision must mint action clearance");
        let lane_vecs = [[16i8; VECTOR_LEN]; MAX_LANES];
        let scaled = scale_authorized(witness, &clean_dec, &lane_vecs).unwrap();
        assert_eq!(scaled.q7[0], 16);
        assert_eq!(scaled.q15[0], 16 * 256);

        // 0. Cross-turn replay rejection: witness bound to epoch 1 fails against epoch 2.
        let next_dec = step_kernel(&topo, &policy, &mut state, &input);
        assert_ne!(next_dec.pulse.epoch_id, clean_dec.pulse.epoch_id);
        assert!(scale_authorized(witness, &next_dec, &lane_vecs).is_none());

        // 1. Unverified or vetoed lane policy report -> rejected even at matching epoch.
        let mut unverified_dec = step_kernel(&topo, &policy, &mut state, &input);
        unverified_dec.lane.policy_report = PolicyEvalReport::unverified_with_tags(PolicyTag::NONE);
        let unv_w = unverified_dec.action_clearance().unwrap();
        assert!(scale_authorized(unv_w, &unverified_dec, &lane_vecs).is_none());

        let mut vetoed_dec = step_kernel(&topo, &policy, &mut state, &input);
        let mut veto_clauses = [liminika_liminal::TagClause::disabled(); 8];
        veto_clauses[0] = liminika_liminal::TagClause::TAINTED_EGRESS_TRIAD;
        vetoed_dec.lane.policy_report = liminika_liminal::eval_tag_clauses(
            PolicyTag::new(liminika_liminal::POLICY_TAG_TAINTED_EGRESS_TRIAD_MASK),
            &veto_clauses,
        );
        assert!(vetoed_dec.lane.policy_report.is_vetoed());
        let veto_w = vetoed_dec.action_clearance().unwrap();
        assert!(scale_authorized(veto_w, &vetoed_dec, &lane_vecs).is_none());

        // 2. Infeasible drop result -> rejected at matching epoch.
        let mut infeasible_dec = step_kernel(&topo, &policy, &mut state, &input);
        infeasible_dec.lane.drop_res.feasible = false;
        let inf_w = infeasible_dec.action_clearance().unwrap();
        assert!(scale_authorized(inf_w, &infeasible_dec, &lane_vecs).is_none());

        // 3. Egress-blocked channel touching witness junction -> rejected at matching epoch.
        let mut blocked_dec = step_kernel(&topo, &policy, &mut state, &input);
        let blk_w = blocked_dec.action_clearance().unwrap();
        let blk_right = blk_w.as_ref().right_channel;
        blocked_dec.pulse.egress_blocked_mask = 1 << blk_right;
        assert!(
            scale_authorized(
                blocked_dec.action_clearance().unwrap(),
                &blocked_dec,
                &lane_vecs
            )
            .is_none()
        );

        // 4. Symmetric pulse EGRESS_SINK + LOCAL_ONLY taint -> rejected fail-closed.
        let mut egress_dec = step_kernel(&topo, &policy, &mut state, &input);
        egress_dec.pulse.active_tag_mask |= POLICY_TAG_EGRESS_SINK | POLICY_TAG_LOCAL_ONLY;
        assert!(
            scale_authorized(
                egress_dec.action_clearance().unwrap(),
                &egress_dec,
                &lane_vecs
            )
            .is_none()
        );

        // 5. Same-domain port-mask isolation: blocking an unrelated port (port 0) must NOT reject
        //    a disjoint winning lane over ports 1 & 2 even when `info.overlap_mask` has bit 0 set
        //    (channel feature bit `CHANNEL_BIT_OBSERVED`), whereas blocking a port inside the
        //    adopted lane's `resolved_mask` MUST reject fail-closed.
        let mut disjoint_topo = SpaceTopology::empty();
        disjoint_topo.port_count = 3;
        disjoint_topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        disjoint_topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
        disjoint_topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, 0);
        disjoint_topo.recompute_masks();
        disjoint_topo.lane_count = 1;
        disjoint_topo.lanes[0] = LaneSpec::new(0b110, 0b010, 64, 0);

        let mut disjoint_state = KernelState::new(4_096, 0);
        let mut disjoint_input = KernelInput::empty();
        disjoint_input.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b110,
            read: 0b110,
            write: 0,
        });
        disjoint_input.observations[1].lacuna_code = LACUNA_CODE_INTERIOR;
        disjoint_input.observations[1].confidence_q7 = 100;
        disjoint_input.observations[1].locality_sig = 0x12_34_56_78;
        disjoint_input.observations[2].lacuna_code = LACUNA_CODE_INTERIOR;
        disjoint_input.observations[2].confidence_q7 = 100;
        disjoint_input.observations[2].locality_sig = 0x12_34_56_78;

        let mut disjoint_dec = step_kernel(
            &disjoint_topo,
            &policy,
            &mut disjoint_state,
            &disjoint_input,
        );
        let disjoint_w = disjoint_dec
            .action_clearance()
            .expect("disjoint winning lane mints action clearance");
        assert_ne!(
            disjoint_w.as_ref().overlap_mask & 1,
            0,
            "channel feature bit 0 (OBSERVED) is set on overlap_mask"
        );
        // Port 0 blocked on an unrelated lane -> disjoint winning lane (ports 1..=2) still passes.
        disjoint_dec.pulse.egress_blocked_mask = 1u16 << 0;
        assert!(
            scale_authorized(
                disjoint_dec.action_clearance().unwrap(),
                &disjoint_dec,
                &lane_vecs
            )
            .is_some()
        );
        // Port 1 blocked on the adopted lane itself -> rejected fail-closed.
        disjoint_dec.pulse.egress_blocked_mask = 1u16 << 1;
        assert!(
            scale_authorized(
                disjoint_dec.action_clearance().unwrap(),
                &disjoint_dec,
                &lane_vecs
            )
            .is_none()
        );
    }

    #[test]
    fn scale_authorized_all_16_ports_disjoint_domain_and_overlap_mask_sweep() {
        use liminika_kernel::{
            ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
            LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology,
            step_kernel,
        };
        use liminika_liminal::{LACUNA_CODE_INTERIOR, PolicyTag, ScopeFrame, ScopeMasks};

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0xA55A_1234, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };
        let lane_vecs = [[20i8; VECTOR_LEN]; MAX_LANES];

        // Four disjoint lane port masks covering all 16 physical ports (`0..MAX_PORTS`).
        let all_lane_masks: &[(u16, u16)] = &[
            (0b0000_0000_0000_0011, 0b0000_0000_0000_0001), // ports 0..=1
            (0b0000_0000_0011_1100, 0b0000_0000_0000_0100), // ports 2..=5
            (0b0000_1111_1100_0000, 0b0000_0000_0100_0000), // ports 6..=11
            (0b1111_0000_0000_0000, 0b0001_0000_0000_0000), // ports 12..=15
        ];
        #[cfg(miri)]
        let selected_lanes: &[(u16, u16)] = &[all_lane_masks[1], all_lane_masks[3]];
        #[cfg(not(miri))]
        let selected_lanes: &[(u16, u16)] = all_lane_masks;

        let mut positive_hits = 0usize;
        let mut negative_hits = 0usize;

        for &(lane_mask, req_mask) in selected_lanes {
            let mut topo = SpaceTopology::empty();
            topo.port_count = MAX_PORTS as u8;
            for (p, port) in topo.ports.iter_mut().enumerate().take(MAX_PORTS) {
                let role = if p == 0 { PORT_ROLE_ANCHOR } else { 0 };
                *port = PortSpec::new(PolicyTag::NONE, 0, role);
            }
            topo.recompute_masks();
            topo.lane_count = 1;
            topo.lanes[0] = LaneSpec::new(lane_mask, req_mask, 80, 0);

            let mut state = KernelState::new(4_096, 0);
            let mut input = KernelInput::empty();
            input.scope = ScopeFrame::from_masks(ScopeMasks {
                focal: lane_mask,
                read: lane_mask,
                write: 0,
            });
            for (p, obs) in input.observations.iter_mut().enumerate().take(MAX_PORTS) {
                if ((lane_mask >> p) & 1) != 0 {
                    obs.lacuna_code = LACUNA_CODE_INTERIOR;
                    obs.confidence_q7 = 100;
                    obs.locality_sig = 0xA55A_1234;
                }
            }

            let mut dec = step_kernel(&topo, &policy, &mut state, &input);
            let info = *dec
                .action_clearance()
                .expect("clean disjoint 16-port lane must mint Action clearance")
                .as_ref();
            let resolved = dec.lane.drop_res.resolved_mask;
            assert_eq!(resolved, lane_mask);

            // Sweep every single port bit `0..16` independently as `egress_blocked_mask`.
            for blocked_port in 0..MAX_PORTS {
                dec.pulse.egress_blocked_mask = 1u16 << blocked_port;
                let touches_lane = ((resolved >> blocked_port) & 1) != 0;
                let touches_witness = usize::from(info.left_channel) == blocked_port
                    || usize::from(info.right_channel) == blocked_port;
                let res = scale_authorized(dec.action_clearance().unwrap(), &dec, &lane_vecs);
                if touches_lane || touches_witness {
                    assert!(
                        res.is_none(),
                        "blocked port {blocked_port} inside lane 0x{lane_mask:04X} must reject"
                    );
                    negative_hits += 1;
                } else {
                    let scaled = res.unwrap_or_else(|| {
                        panic!(
                            "unrelated blocked port {blocked_port} falsely rejected lane \
                             0x{lane_mask:04X} (overlap_mask=0x{:04X})",
                            info.overlap_mask
                        )
                    });
                    assert_eq!(scaled.q7[0], 20);
                    positive_hits += 1;
                }
            }
        }

        assert!(positive_hits > 0 && negative_hits > 0);
    }

    #[test]
    fn scale_authorized_rejects_obs_vetoed_turn_and_cross_decision_replay() {
        use liminika_kernel::{
            ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
            LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology,
            step_kernel,
        };
        use liminika_liminal::{
            LACUNA_CODE_INTERIOR, PORT_OBS_FLAG_VETOED, PULSE_FLAG_POLICY_VETO, PolicyTag,
            ScopeFrame, ScopeMasks,
        };

        let mut topo = SpaceTopology::empty();
        topo.port_count = 2;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.recompute_masks();
        topo.lane_count = 1;
        topo.lanes[0] = LaneSpec::new(0b0011, 0b0001, 80, 0);

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0x1234_5678, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };
        let mut state = KernelState::new(4_096, 0);
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b0011,
            read: 0b0011,
            write: 0,
        });
        input.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
        input.observations[0].confidence_q7 = 100;
        input.observations[0].locality_sig = 0x1234_5678;
        input.observations[1].lacuna_code = LACUNA_CODE_INTERIOR;
        input.observations[1].confidence_q7 = 100;
        input.observations[1].locality_sig = 0x1234_5678;

        let clean_dec = step_kernel(&topo, &policy, &mut state, &input);
        let lane_vecs = [[20i8; VECTOR_LEN]; MAX_LANES];
        let clean_clearance = clean_dec
            .action_clearance()
            .expect("clean action clearance");
        assert!(scale_authorized(clean_clearance, &clean_dec, &lane_vecs).is_some());

        // Real PORT_OBS_FLAG_VETOED turn: lane excluded (`!is_selected`, `selected_port_mask == 0`),
        // `PULSE_FLAG_POLICY_VETO` set, zero clearance minted, and cross-decision replay rejected.
        let mut veto_state = KernelState::new(4_096, 0);
        let mut veto_in = input;
        veto_in.observations[1].obs_flags = PORT_OBS_FLAG_VETOED;
        let veto_dec = step_kernel(&topo, &policy, &mut veto_state, &veto_in);
        assert_ne!(veto_dec.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
        assert!(!veto_dec.lane.is_selected());
        assert_eq!(veto_dec.pulse.selected_port_mask, 0);
        assert!(veto_dec.action_clearance().is_none());
        assert!(scale_authorized(clean_clearance, &veto_dec, &lane_vecs).is_none());
    }
}
