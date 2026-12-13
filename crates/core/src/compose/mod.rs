// name: crates/core/src/compose/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic non-saturating 16-slot x 64-element signed Q0.7/Q0.15 vector composer
//! ([`ComposedVector64`], [`compose_signed_slots_16x64`], [`compose_authorized`]).
//!
//! Normalizes by `max(W_source, W_active)` via loop-hoisted integer restoring division (`0 fdiv`,
//! `0 idiv`, `0 float`, `0 alloc`, `0 unsafe`), auto-vectorizing cleanly under `+avx2,+fma`.
//!
//! # Compile-Time Clearance Enforcement
//!
//! 1. An [`liminika_liminal::Observed`] clearance cannot authorize [`compose_authorized`] (`E0308`):
//!
//! ```compile_fail,E0308
//! use liminika_core::{VECTOR_LEN, compose_authorized};
//! use liminika_kernel::{KernelDecision, MAX_LANES, SeamMatchInfo};
//! use liminika_liminal::{Clearance, Observed};
//!
//! fn deny_observed(
//!     obs: &Clearance<Observed, SeamMatchInfo>,
//!     dec: &KernelDecision,
//!     vecs: &[[i8; VECTOR_LEN]; MAX_LANES],
//! ) {
//!     let _ = compose_authorized(obs, dec, vecs);
//! }
//! ```
//!
//! 2. A raw [`liminika_kernel::SeamLink`] cannot bypass [`liminika_liminal::Clearance`] into
//! [`compose_authorized`] (`E0308`):
//!
//! ```compile_fail,E0308
//! use liminika_core::{VECTOR_LEN, compose_authorized};
//! use liminika_kernel::{KernelDecision, MAX_LANES, SeamLink, VerifiedLink};
//!
//! fn deny_raw_link(
//!     link: &SeamLink<VerifiedLink>,
//!     dec: &KernelDecision,
//!     vecs: &[[i8; VECTOR_LEN]; MAX_LANES],
//! ) {
//!     let _ = compose_authorized(link, dec, vecs);
//! }
//! ```

#![deny(missing_docs)]

use core::mem::{align_of, size_of};

use liminika_kernel::{
    KernelDecision, MAX_LANES, SYNTH_CHANNEL_HIGHER_ORDER_BIT, SYNTH_CHANNEL_PAIR_SHIFT,
    SYNTH_CHANNEL_PORT_NIBBLE_MASK, SYNTH_DOMAIN_BIT, SeamMatchInfo,
};
use liminika_liminal::{
    ATOMIC_FRAME_BYTES, Action, Clearance, MAX_PORTS, POLICY_TAG_EGRESS_SINK,
    POLICY_TAG_LOCAL_ONLY, restrict_blocks_egress,
};

use crate::invariants::{ALL_SLOTS_MASK, POD_SIZE_COMPOSED_VECTOR64, SLOT_COUNT, VECTOR_LEN};

mod scalar;

/// Dual-precision 192-byte (`#[repr(C, align(64))]`, zero implicit padding) output of
/// [`compose_signed_slots_16x64`].
///
/// Both arrays are derived in one branchless pass from the wide `i32` Q22 accumulator:
/// - `q7`: symmetric signed Q0.7 elements in `[-127, 127]`.
/// - `q15`: sub-LSB signed Q0.15 elements in `[-32512, 32512]` (`256 = 1 Q0.7 LSB`), preventing
///   quantization-to-zero dead zones under fractional slot weights or bound contractions.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComposedVector64 {
    /// Symmetric signed Q0.7 elements (`[-127, 127]`).
    pub q7: [i8; VECTOR_LEN],
    /// Sub-LSB symmetric signed Q0.15 elements (`[-32512, 32512]`).
    pub q15: [i16; VECTOR_LEN],
}

impl ComposedVector64 {
    /// Returns an all-zero fail-closed [`ComposedVector64`].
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

impl Default for ComposedVector64 {
    #[inline(always)]
    fn default() -> Self {
        Self::zeroed()
    }
}

/// Request descriptor for [`compose_signed_slots_16x64`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComposeRequest {
    /// Per-slot unsigned weight magnitudes (`0..=255`).
    pub weights_q7: [u8; SLOT_COUNT],
    /// Number of valid populated slots (`0..=16`).
    pub slot_count: u8,
    /// Bitmask of source slots contributing to the baseline denominator `W_source`.
    pub source_mask: u16,
    /// Bitmask of positively weighted slots (`+w`).
    pub pull_mask: u16,
    /// Bitmask of negatively weighted slots (`-w`; overlaps with `pull_mask` cancel to `0`).
    pub reject_mask: u16,
    /// Global Q0.7 contraction scale (`0..=128`; `0` yields zero output).
    pub global_scale_q7: u8,
}

#[inline]
const fn prepare_weights_and_mult(req: &ComposeRequest) -> Option<([i32; SLOT_COUNT], i32)> {
    let max_slots = SLOT_COUNT as u8;
    let valid_mask: u16 = if req.slot_count >= max_slots {
        ALL_SLOTS_MASK
    } else if req.slot_count == 0 {
        0
    } else {
        (1u16 << req.slot_count) - 1
    };

    let eff_pull = (req.pull_mask & !req.reject_mask) & valid_mask;
    let eff_reject = (req.reject_mask & !req.pull_mask) & valid_mask;
    let active_mask = eff_pull | eff_reject;
    if active_mask == 0 || req.global_scale_q7 == 0 {
        return None;
    }

    let eff_source = req.source_mask & valid_mask;
    let mut w_source: u32 = 0;
    let mut w_active: u32 = 0;
    let mut signed_weights = [0i32; SLOT_COUNT];
    let mut k = 0usize;
    while k < SLOT_COUNT {
        let bit = 1u16 << k;
        let w = req.weights_q7[k] as u32;
        let in_source = (eff_source & bit) != 0;
        let is_pull = (eff_pull & bit) != 0;
        let is_reject = (eff_reject & bit) != 0;
        w_source += scalar::select_u32(in_source, w, 0);
        w_active += scalar::select_u32(is_pull | is_reject, w, 0);
        let w_i32 = w as i32;
        signed_weights[k] =
            scalar::select_i32(is_pull, w_i32, scalar::select_i32(is_reject, -w_i32, 0));
        k += 1;
    }

    let denom = scalar::select_u32(w_source >= w_active, w_source, w_active);
    if denom == 0 {
        return None;
    }
    let mult_q22 = scalar::restoring_div_round_q22(req.global_scale_q7, denom) as i32;
    Some((signed_weights, mult_q22))
}

/// Composes up to `16` signed Q0.7 vectors (`16 x 64`) without intermediate `i8` saturation
/// (`0 alloc`, `0 float`, `0 fdiv`, `0 idiv`, `0 unsafe`).
#[inline]
#[must_use]
pub const fn compose_signed_slots_16x64(
    slots: &[[i8; VECTOR_LEN]; SLOT_COUNT],
    req: &ComposeRequest,
) -> ComposedVector64 {
    let Some((signed_weights, mult_q22)) = prepare_weights_and_mult(req) else {
        return ComposedVector64::zeroed();
    };
    scalar::compose_signed_slots_16x64_scalar_core(slots, &signed_weights, mult_q22)
}

#[inline(always)]
const fn channel_touches_blocked(channel_id: u16, blocked: u16) -> bool {
    if blocked == 0 {
        return false;
    }
    if (channel_id as usize) < MAX_PORTS {
        ((blocked >> channel_id) & 1) != 0
    } else if (channel_id & SYNTH_DOMAIN_BIT) != 0 {
        if (channel_id & SYNTH_CHANNEL_HIGHER_ORDER_BIT) != 0 {
            // Higher-order synthesized channel cannot rule out blocked port lineage -> fail closed.
            true
        } else {
            let left_p = (channel_id >> SYNTH_CHANNEL_PAIR_SHIFT) & SYNTH_CHANNEL_PORT_NIBBLE_MASK;
            let right_p = channel_id & SYNTH_CHANNEL_PORT_NIBBLE_MASK;
            (((blocked >> left_p) & 1) != 0) || (((blocked >> right_p) & 1) != 0)
        }
    } else {
        false
    }
}

#[inline]
const fn scale_selected_lane_vector(
    decision: &KernelDecision,
    lane_vectors: &[[i8; VECTOR_LEN]; MAX_LANES],
) -> Option<ComposedVector64> {
    if decision.early_calm_return
        || decision.turn_taint_vetoed
        || decision.pulse.is_fault()
        || !decision.ensemble.policy_report.is_clear()
        || !decision.ensemble.drop_res.feasible
        || decision.ensemble.ensemble_k != 1
        || (decision.ensemble.primary_lane as usize) >= MAX_LANES
        || decision.ensemble.active_lane_mask != (1u8 << decision.ensemble.primary_lane)
    {
        return None;
    }
    let lane_idx = decision.ensemble.primary_lane as usize;
    Some(scalar::scale_single_vector_64_q7(
        &lane_vectors[lane_idx],
        decision.pulse.headroom_q7,
    ))
}

/// Clearance-gated `Lv.1 kernel -> Lv.2 core` bridge scaling the single adopted lane's 64-element
/// vector by `decision.pulse.headroom_q7` strictly when a live epoch-bound `Lv.1`-minted
/// [`Clearance<Action, SeamMatchInfo>`] witness is presented against an eligible [`KernelDecision`].
///
/// Rejects fail-closed (`None`) if the witness carries zero energy, does not match
/// `decision.pulse.epoch_id`, touches a port blocked by egress confinement (including
/// `SYNTH_DOMAIN_BIT` synthesized pairs and `overlap_mask`), conflicts with turn-level
/// local/no-egress taint symmetrically across both witness and pulse tags, or if `decision` is
/// calm, faulted, vetoed, infeasible, or lacks a valid single adopted lane.
#[inline]
#[must_use]
pub const fn compose_authorized(
    clearance: &Clearance<Action, SeamMatchInfo>,
    decision: &KernelDecision,
    lane_vectors: &[[i8; VECTOR_LEN]; MAX_LANES],
) -> Option<ComposedVector64> {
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
            || (info.overlap_mask & blocked) != 0)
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
    assert!(size_of::<ComposedVector64>() == POD_SIZE_COMPOSED_VECTOR64);
    assert!(align_of::<ComposedVector64>() == ATOMIC_FRAME_BYTES);
};

#[cfg(test)]
mod tests {
    use core::mem::offset_of;

    use super::*;

    #[test]
    fn composer_layout_symmetry_and_cancellation() {
        assert_eq!(offset_of!(ComposedVector64, q7), 0);
        assert_eq!(offset_of!(ComposedVector64, q15), 64);

        let mut slots = [[0i8; VECTOR_LEN]; SLOT_COUNT];
        for (s, row) in slots.iter_mut().enumerate() {
            for (e, cell) in row.iter_mut().enumerate() {
                let raw = ((s as i32) * 17 - (e as i32) * 5 + 31) % 256 - 128;
                *cell = raw as i8;
            }
        }
        // Extreme i8::MIN (-128) must sanitize symmetrically to -127.
        slots[0][0] = i8::MIN;
        slots[1][0] = 127;
        let sym_req = ComposeRequest {
            weights_q7: [64, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            slot_count: 2,
            source_mask: 0b11,
            pull_mask: 0b11,
            reject_mask: 0,
            global_scale_q7: 128,
        };
        let sym_out = compose_signed_slots_16x64(&slots, &sym_req);
        assert_eq!(sym_out.q7[0], 0);
        assert_eq!(sym_out.q15[0], 0);

        let req = ComposeRequest {
            weights_q7: [40, 35, 25, 28, 12, 0, 18, 9, 50, 11, 0, 7, 19, 23, 5, 3],
            slot_count: 16,
            source_mask: 0xFFFF,
            pull_mask: 0b0011_0101_1010_1111,
            reject_mask: 0b1100_1010_0101_0000,
            global_scale_q7: 96,
        };
        let out = compose_signed_slots_16x64(&slots, &req);
        assert!(!out.is_zero());

        // Overlapping pull & reject bits cancel identically to zero.
        let cancel_req = ComposeRequest {
            pull_mask: 0b0011,
            reject_mask: 0b0011,
            ..req
        };
        assert!(compose_signed_slots_16x64(&slots, &cancel_req).is_zero());
    }

    #[test]
    fn compose_authorized_rejects_vetoed_infeasible_and_egress_blocked_decisions() {
        use liminika_kernel::{
            ContactLens, KernelInput, KernelMode, KernelPolicy, KernelState, LaneSpec,
            PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec, ResonancePolicy, SeamPolicy,
            SpaceTopology, step_kernel,
        };
        use liminika_liminal::{LACUNA_CODE_INTERIOR, PolicyEvalReport, PolicyTag, ScopeFrame};

        let mut topo = SpaceTopology::empty();
        topo.port_count = 2;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.recompute_masks();
        topo.lane_count = 1;
        topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, 0);

        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
            resonance: ResonancePolicy::new(KernelMode::Strict, 2, 16, 0),
            contact_lens: ContactLens::open(0x12_34_56_78, 0),
            seam_policy: SeamPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };
        let mut state = KernelState::new(4_096, 0);
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::new(0b01, 0b11, 0, 0);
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
        let scaled = compose_authorized(witness, &clean_dec, &lane_vecs).unwrap();
        assert_eq!(scaled.q7[0], 16);
        assert_eq!(scaled.q15[0], 16 * 256);

        // 0. Cross-turn replay rejection (A-16): witness bound to epoch 1 fails against epoch 2.
        let next_dec = step_kernel(&topo, &policy, &mut state, &input);
        assert_ne!(next_dec.pulse.epoch_id, clean_dec.pulse.epoch_id);
        assert!(compose_authorized(witness, &next_dec, &lane_vecs).is_none());

        // 1. Unverified or vetoed ensemble policy report -> rejected even at matching epoch.
        let mut unverified_dec = step_kernel(&topo, &policy, &mut state, &input);
        unverified_dec.ensemble.policy_report =
            PolicyEvalReport::unverified_with_tags(PolicyTag::NONE);
        let unv_w = unverified_dec.action_clearance().unwrap();
        assert!(compose_authorized(unv_w, &unverified_dec, &lane_vecs).is_none());

        let mut vetoed_dec = step_kernel(&topo, &policy, &mut state, &input);
        let mut veto_clauses = [liminika_liminal::TagClause::disabled(); 8];
        veto_clauses[0] = liminika_liminal::TagClause::TAINTED_EGRESS_TRIAD;
        vetoed_dec.ensemble.policy_report = liminika_liminal::eval_tag_clauses(
            PolicyTag::new(liminika_liminal::POLICY_TAG_TAINTED_EGRESS_TRIAD_MASK),
            &veto_clauses,
        );
        assert!(vetoed_dec.ensemble.policy_report.is_vetoed());
        let veto_w = vetoed_dec.action_clearance().unwrap();
        assert!(compose_authorized(veto_w, &vetoed_dec, &lane_vecs).is_none());

        // 2. Infeasible drop result -> rejected at matching epoch.
        let mut infeasible_dec = step_kernel(&topo, &policy, &mut state, &input);
        infeasible_dec.ensemble.drop_res.feasible = false;
        let inf_w = infeasible_dec.action_clearance().unwrap();
        assert!(compose_authorized(inf_w, &infeasible_dec, &lane_vecs).is_none());

        // 3. Egress-blocked channel touching witness seam -> rejected at matching epoch.
        let mut blocked_dec = step_kernel(&topo, &policy, &mut state, &input);
        let blk_w = blocked_dec.action_clearance().unwrap();
        let blk_right = blk_w.as_ref().right_channel;
        blocked_dec.pulse.egress_blocked_mask = 1 << blk_right;
        assert!(
            compose_authorized(
                blocked_dec.action_clearance().unwrap(),
                &blocked_dec,
                &lane_vecs
            )
            .is_none()
        );

        // 4. Symmetric pulse EGRESS_SINK + LOCAL_ONLY taint -> rejected fail-closed (A-02).
        let mut egress_dec = step_kernel(&topo, &policy, &mut state, &input);
        egress_dec.pulse.active_tag_mask |= POLICY_TAG_EGRESS_SINK | POLICY_TAG_LOCAL_ONLY;
        assert!(
            compose_authorized(
                egress_dec.action_clearance().unwrap(),
                &egress_dec,
                &lane_vecs
            )
            .is_none()
        );
    }
}
