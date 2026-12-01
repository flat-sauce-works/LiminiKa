// name: src/core/src/runtime/space_board.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Level 4 universal `#![no_std]` shared stigmergic space board ([`CompositeSpaceBoard`], `1,152 B`)
//! uniting the `128 B` flattened [`LiminalSpaceMap`] terrain with `16 x 64 B` [`BoundaryPulse`]
//! slots, internal `cut.rs` typestate arbitration, two-pass upward taint propagation, and external
//! I/O aperture projection (`0 alloc`, `0 fdiv`).

#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::missing_safety_doc)]
#![warn(clippy::missing_errors_doc)]

use core::mem::{align_of, offset_of, size_of};

use crate::drivers::{
    DistortionTension, ENVELOPE_BREACH_UNDEFINED_FAULT, EgoSymmetryConfig, EnvelopeBounds,
    EnvelopeState, propose_symmetry_break,
};
use crate::foundation::{
    ComposedPhaseDeltas64, Pod, branchless_q7_compose_signed_slots_16x64, compute_crc32_ieee,
};
use crate::liminal::{
    ActiveMapDigestDomain, BoundaryPulse, DomainDigest, LiminalSpaceMap, MAX_ATTENTION_HEADS,
    MAX_COMPOSITE_SPACES, PULSE_FLAG_EXCESS_VETO, PULSE_FLAG_FAULT, PULSE_FLAG_OBSERVED, PhaseQ7,
    PublicBaseDigestDomain, RESTRICT_UPWARD_TAINT_MASK, ScopedCut, SpaceMapError, TaintRestrict,
    apply_envelope_clip, evaluate_spine_boundary, project_pulse_for_external_io,
    propose_ego_rescope,
};
use crate::runtime::space_map::{
    compute_delta_digest, compute_spine_state_digest, verify_space_map_crc32,
};

/// Parameter bundle for [`CompositeSpaceBoard::evaluate_composite_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompositeStepInput {
    /// Target composite slot receiving the resolved [`BoundaryPulse`] (`0..space_count`).
    pub parent_slot: usize,
    /// Bitmask of participating source slots across `0..16`.
    pub source_space_mask: u16,
    /// Whether the observation channel produced a valid reading (`false` = OOD `Unmarked`).
    pub observed: bool,
    /// Measured conflict delta across participating sources in Q0.7 (`0..=127`).
    pub conflict_delta_q7: u8,
    /// Self-referential alignment tolerance in Q0.7 (`0..=127`).
    pub eps_self_q7: u8,
    /// Instantaneous pressure reading in Q0.15 (`0..=32768`).
    pub pressure_q15: u16,
    /// Signed pressure delta in Q0.15.
    pub pressure_delta_q15: i16,
    /// Observed boundary chatter in Q0.7 (`0..=128`).
    pub chatter_q7: u8,
    /// Monotonic logical step or turn generation.
    pub epoch_id: u32,
}

/// Portable `1,152`-byte (`#[repr(C, align(64))]`, 18 cache lines, zero implicit padding)
/// shared stigmergic space board pairing the immutable `128 B` [`LiminalSpaceMap`] terrain with
/// `16` unified `64 B` [`BoundaryPulse`] slots.
///
/// All domains communicate strictly through this shared board without direct cross-domain calls.
/// All-zero memory fails closed on [`Self::verify_map`] while every pulse slot reports
/// [`BoundaryPulse::is_inert`].
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompositeSpaceBoard {
    /// Stamped 128-byte flattened composite space map (`offset 0..128`).
    pub map: LiminalSpaceMap,
    /// 16-slot unified 64-byte stigmergic boundary pulses (`offset 128..1152`).
    pub pulses: [BoundaryPulse; MAX_COMPOSITE_SPACES],
}

const _: () = {
    assert!(size_of::<CompositeSpaceBoard>() == 1_152);
    assert!(align_of::<CompositeSpaceBoard>() == 64);
    assert!(offset_of!(CompositeSpaceBoard, map) == 0);
    assert!(offset_of!(CompositeSpaceBoard, pulses) == 128);
};

// SAFETY: `CompositeSpaceBoard` is `#[repr(C, align(64))]`, exact size 1,152 bytes, composed
// exclusively of zero-padding `Pod` structs (`LiminalSpaceMap` 128 B + `[BoundaryPulse; 16]` 1,024 B).
unsafe impl Pod for CompositeSpaceBoard {}

impl Default for CompositeSpaceBoard {
    #[inline(always)]
    fn default() -> Self {
        Self::zeroed()
    }
}

impl CompositeSpaceBoard {
    /// Returns an all-zero fail-closed [`CompositeSpaceBoard`] (invalid map, all pulses inert).
    #[inline(always)]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            map: LiminalSpaceMap::zeroed(),
            pulses: [BoundaryPulse::zeroed(); MAX_COMPOSITE_SPACES],
        }
    }

    /// Constructs a [`CompositeSpaceBoard`] from a stamped [`LiminalSpaceMap`] after verifying
    /// structural invariants and both `public_base_crc32` and `active_map_crc32`.
    ///
    /// # Errors
    /// Returns [`SpaceMapError`] if `map` fails structural or CRC32 verification.
    #[inline]
    pub fn from_stamped_map(map: LiminalSpaceMap) -> Result<Self, SpaceMapError> {
        let _ = verify_space_map_crc32(&map)?;
        let mut board = Self {
            map,
            pulses: [BoundaryPulse::zeroed(); MAX_COMPOSITE_SPACES],
        };
        let count = usize::from(map.space_count).min(MAX_COMPOSITE_SPACES);
        let mut i = 0usize;
        while i < count {
            board.pulses[i].active_map_crc32 = map.active_map_crc32;
            i += 1;
        }
        Ok(board)
    }

    /// Verifies the embedded [`LiminalSpaceMap`] structure and CRC32 digests.
    ///
    /// # Errors
    /// Returns [`SpaceMapError`] on invalid magic, topology, unstamped digest, or CRC mismatch.
    #[inline]
    pub fn verify_map(
        &self,
    ) -> Result<
        (
            DomainDigest<PublicBaseDigestDomain>,
            DomainDigest<ActiveMapDigestDomain>,
        ),
        SpaceMapError,
    > {
        verify_space_map_crc32(&self.map)
    }

    /// Clears all 16 pulse slots back to inert zero-force state while preserving `active_map_crc32`
    /// bindings on active slots.
    #[inline]
    pub fn reset_pulses(&mut self) {
        self.pulses = [BoundaryPulse::zeroed(); MAX_COMPOSITE_SPACES];
        let count = usize::from(self.map.space_count).min(MAX_COMPOSITE_SPACES);
        let mut i = 0usize;
        while i < count {
            self.pulses[i].active_map_crc32 = self.map.active_map_crc32;
            i += 1;
        }
    }

    /// Records a single leaf or child slot observation onto the board and executes two-pass upward
    /// taint propagation across ancestors (`0 alloc`, `0 fdiv`).
    ///
    /// # Errors
    /// Returns [`SpaceMapError`] if the map fails verification or `slot_idx >= space_count`.
    #[inline]
    pub fn record_slot_observation(
        &mut self,
        slot_idx: usize,
        pressure_q15: u16,
        pressure_delta_q15: i16,
        chatter_q7: u8,
        observed: bool,
        epoch_id: u32,
    ) -> Result<BoundaryPulse, SpaceMapError> {
        let _ = self.verify_map()?;
        let Some(eff) = self.map.effective_restrict_at(slot_idx) else {
            return Err(SpaceMapError::InvalidSpaceCount);
        };

        let mut raw = BoundaryPulse::zeroed();
        raw.epoch_id = epoch_id;
        raw.active_map_crc32 = self.map.active_map_crc32;
        raw.source_space_mask = 1u16 << slot_idx;
        raw.pressure_q15 = pressure_q15;
        raw.pressure_delta_q15 = pressure_delta_q15;
        raw.chatter_q7 = chatter_q7;
        raw.taint_restrict_mask = if observed {
            TaintRestrict::from_effective(eff).raw()
        } else {
            0
        };

        let resolved = match evaluate_spine_boundary(raw, observed, 0, 127) {
            ScopedCut::Unmarked(u) => u.into_inner(),
            ScopedCut::SelfRef(a) => a.into_grounded().into_inner(),
            ScopedCut::Exterior(v) => v.into_active().into_inner(),
            ScopedCut::Bottom(mut p) => {
                p.pulse_flags |= PULSE_FLAG_FAULT;
                p
            }
        };
        self.pulses[slot_idx] = resolved;
        self.propagate_upward_taint_two_pass();
        Ok(self.pulses[slot_idx])
    }

    /// Executes one full Lv.4 arbitration step (`Spine` boundary cut -> optional Lv.3 `Ego`
    /// `rescope_from_delta()` symmetry breaking -> Lv.3 `Envelope` physical wall/pin clip ->
    /// optional [`DistortionTension`] stamping -> two-pass upward taint propagation) and writes
    /// the resulting [`BoundaryPulse`] onto `input.parent_slot` (`0 alloc`, `0 fdiv`).
    ///
    /// # Errors
    /// Returns [`SpaceMapError`] if the embedded map fails verification or `parent_slot` is out of bounds.
    #[inline]
    pub fn evaluate_composite_step(
        &mut self,
        input: &CompositeStepInput,
        ego_cfg: Option<&EgoSymmetryConfig>,
        envelope_bounds: &EnvelopeBounds,
        envelope_state: &mut EnvelopeState,
        mut tension: Option<&mut DistortionTension>,
    ) -> Result<BoundaryPulse, SpaceMapError> {
        let _ = self.verify_map()?;
        let count = usize::from(self.map.space_count).min(MAX_COMPOSITE_SPACES);
        if input.parent_slot >= count {
            return Err(SpaceMapError::InvalidSpaceCount);
        }

        let tension_before_q7 = match tension.as_deref() {
            Some(t) => t.tension_q7.min(127),
            None => self.pulses[input.parent_slot].tension_after_q7.min(127),
        };
        let exit_ent_q7 = (input.pressure_q15 >> 8).min(127) as u8;
        let chatter_clamped_q7 = input.chatter_q7.min(127);

        // Canonical pre-intervention Spine state digest for bit-exact replay.
        let mut spine_buf = [0u8; 24];
        spine_buf[0..4].copy_from_slice(&self.map.active_map_crc32.to_le_bytes());
        spine_buf[4..8].copy_from_slice(&input.epoch_id.to_le_bytes());
        spine_buf[8] = input.parent_slot as u8;
        spine_buf[9] = u8::from(input.observed);
        spine_buf[10..12].copy_from_slice(&input.source_space_mask.to_le_bytes());
        spine_buf[12] = input.conflict_delta_q7;
        spine_buf[13] = input.eps_self_q7;
        spine_buf[14..16].copy_from_slice(&input.pressure_q15.to_le_bytes());
        spine_buf[16..18].copy_from_slice(&input.pressure_delta_q15.to_le_bytes());
        spine_buf[18] = input.chatter_q7;
        spine_buf[19] = self.map.root_restrict_floor;
        spine_buf[20..24].copy_from_slice(&self.map.public_base_crc32.to_le_bytes());
        let spine_digest = compute_spine_state_digest(&spine_buf);

        let mut base = BoundaryPulse::zeroed();
        base.epoch_id = input.epoch_id;
        base.active_map_crc32 = self.map.active_map_crc32;
        base.spine_state_crc32 = spine_digest.raw();
        base.source_space_mask = input.source_space_mask;
        base.pressure_q15 = input.pressure_q15;
        base.pressure_delta_q15 = input.pressure_delta_q15;
        base.chatter_q7 = input.chatter_q7;
        base.tension_before_q7 = tension_before_q7;
        base.tension_after_q7 = tension_before_q7;
        if let Some(eff) = self.map.effective_restrict_at(input.parent_slot)
            && input.observed
        {
            base.taint_restrict_mask = TaintRestrict::from_effective(eff).raw();
        }
        // Carry existing parent slot taint forward only from participating observed children.
        let mut s = 0usize;
        while s < count {
            if (input.source_space_mask & (1u16 << s)) != 0
                && let Some(src_eff) = self.map.effective_restrict_at(s)
            {
                let src_taint = self.pulses[s].taint_restrict();
                base.propagate_child_taint(src_eff, src_taint);
            }
            s += 1;
        }

        let resolved = match evaluate_spine_boundary(
            base,
            input.observed,
            input.conflict_delta_q7,
            input.eps_self_q7,
        ) {
            ScopedCut::Unmarked(unmarked) => unmarked.into_inner(),
            ScopedCut::SelfRef(aligned) => {
                let mut p = aligned.into_grounded().into_inner();
                p.contraction_q7 = envelope_state.contraction_q7;
                p.tension_before_q7 = tension_before_q7;
                if let Some(t) = tension {
                    t.step_hot_path_branchless(0, chatter_clamped_q7, exit_ent_q7, 0, false);
                    p.tension_after_q7 = t.tension_q7.min(127);
                } else {
                    p.tension_after_q7 = (exit_ent_q7 >> 2)
                        .saturating_sub(chatter_clamped_q7 >> 3)
                        .min(127);
                }
                p
            }
            ScopedCut::Exterior(violation) => {
                let mut out_pulse = None;
                if let Some(cfg) = ego_cfg
                    && cfg.is_enabled()
                    && input.conflict_delta_q7 >= cfg.min_conflict_delta_q7
                {
                    let mut delta_seed = [0u8; 16];
                    delta_seed[0..4].copy_from_slice(&spine_digest.raw().to_le_bytes());
                    delta_seed[4..8].copy_from_slice(&cfg.ego_seed_hash.to_le_bytes());
                    delta_seed[8..10].copy_from_slice(&input.source_space_mask.to_le_bytes());
                    delta_seed[10] = cfg.requested_scale_q7;
                    delta_seed[11] = cfg.repulse_center_q7;
                    delta_seed[12] = cfg.config_flags;
                    delta_seed[13] = cfg.immutable_bonus_q7;
                    delta_seed[14] = cfg.external_io_penalty_q7;
                    delta_seed[15] = input.conflict_delta_q7;
                    let delta_digest = compute_delta_digest(&delta_seed);

                    if let Some(req) = propose_symmetry_break(
                        &self.map,
                        &self.pulses,
                        violation.as_ref(),
                        cfg,
                        delta_digest,
                    ) {
                        // Step Envelope strictly on physical wall conditions (pressure/chatter/fault)
                        // without treating intentional Ego `EXTERIOR` exploration as a wall breach.
                        let proposal = propose_ego_rescope(violation.into_active(), req);
                        let max_scale = envelope_state
                            .max_ego_scale_for_pulse(envelope_bounds, proposal.as_ref());
                        let env_pulse = BoundaryPulse {
                            pressure_q15: input.pressure_q15,
                            pressure_delta_q15: input.pressure_delta_q15,
                            contraction_q7: 128,
                            chatter_q7: input.chatter_q7,
                            pulse_flags: PULSE_FLAG_OBSERVED,
                            epoch_id: input.epoch_id,
                            ..BoundaryPulse::zeroed()
                        };
                        let env_fb = envelope_state.step(envelope_bounds, &env_pulse, false);
                        let mut active =
                            apply_envelope_clip(&self.map, proposal, max_scale).into_inner();
                        active.contraction_q7 = env_fb.contraction_q7;
                        active.tension_before_q7 = tension_before_q7;
                        let guard_prox_q7 = if active.envelope_vetoed_mask != 0 {
                            96
                        } else {
                            0
                        };
                        let active_overdrive = (active.pulse_flags & PULSE_FLAG_EXCESS_VETO) != 0;
                        if let Some(t) = tension.as_deref_mut() {
                            t.step_hot_path_branchless(
                                active.applied_scale_q7,
                                chatter_clamped_q7,
                                exit_ent_q7,
                                guard_prox_q7,
                                active_overdrive,
                            );
                            t.apply_envelope_anti_windup_branchless(
                                env_fb.contraction_q7,
                                env_fb.breach_mask,
                            );
                            active.tension_after_q7 = t.tension_q7.min(127);
                        } else {
                            let sens_relief = chatter_clamped_q7 >> 3;
                            active.tension_after_q7 = active
                                .applied_scale_q7
                                .saturating_add(guard_prox_q7 >> 1)
                                .saturating_add(exit_ent_q7 >> 2)
                                .saturating_sub(sens_relief)
                                .min(127);
                        }
                        out_pulse = Some(active);
                    }
                }
                match out_pulse {
                    Some(p) => p,
                    None => {
                        let mut p = violation.into_active().into_inner();
                        p.contraction_q7 = envelope_state.contraction_q7;
                        p.tension_before_q7 = tension_before_q7;
                        if let Some(t) = tension {
                            t.step_hot_path_branchless(
                                0,
                                chatter_clamped_q7,
                                exit_ent_q7,
                                0,
                                false,
                            );
                            p.tension_after_q7 = t.tension_q7.min(127);
                        } else {
                            p.tension_after_q7 = (exit_ent_q7 >> 2)
                                .saturating_sub(chatter_clamped_q7 >> 3)
                                .min(127);
                        }
                        p
                    }
                }
            }
            ScopedCut::Bottom(mut p) => {
                let fault_pulse = BoundaryPulse {
                    pulse_flags: PULSE_FLAG_FAULT | PULSE_FLAG_OBSERVED,
                    epoch_id: input.epoch_id,
                    ..BoundaryPulse::zeroed()
                };
                let _ = envelope_state.step(envelope_bounds, &fault_pulse, false);
                if let Some(t) = tension {
                    t.apply_envelope_anti_windup_branchless(0, ENVELOPE_BREACH_UNDEFINED_FAULT);
                    p.tension_after_q7 = t.tension_q7.min(127);
                } else {
                    p.tension_after_q7 = tension_before_q7;
                }
                p.tension_before_q7 = tension_before_q7;
                p.pulse_flags |= PULSE_FLAG_FAULT;
                p.contraction_q7 = 0;
                p
            }
        };

        self.pulses[input.parent_slot] = resolved;
        self.propagate_upward_taint_two_pass();
        Ok(self.pulses[input.parent_slot])
    }

    /// Executes deterministic two-pass upward taint propagation across the 16-slot board without
    /// mutating static [`LiminalSpaceMap`] descriptors (`0 alloc`, `0 fdiv`):
    ///
    /// - **Pass 1 (Reverse Topological Bottom-Up `space_count-1 ..= 1`)**: folds every active or
    ///   tainted child slot's upward-taintable restrictions (`LOCAL_ONLY | NO_EGRESS | EPHEMERAL`)
    ///   into its parent slot pulse. Because `parent_idx < self_idx`, one reverse sweep reaches
    ///   arbitrary tree depth in `O(16)`.
    /// - **Pass 2 (Root Floor & Active Consistency Sweep `0 .. space_count`)**: stamps root floor
    ///   taint (`root_restrict_floor & RESTRICT_UPWARD_TAINT_MASK`, e.g. `RESTRICT_EPHEMERAL`)
    ///   and ensures `overlay` children keep their parent's upward taint synchronized.
    #[inline]
    pub fn propagate_upward_taint_two_pass(&mut self) {
        let count = usize::from(self.map.space_count).min(MAX_COMPOSITE_SPACES);
        if count == 0 {
            return;
        }

        // Pass 1: reverse topological bottom-up taint fold (`parent_idx < slot`).
        let mut slot = count;
        while slot > 1 {
            slot -= 1;
            let child_pulse = self.pulses[slot];
            let child_active = (child_pulse.pulse_flags & PULSE_FLAG_OBSERVED) != 0
                || child_pulse.taint_restrict_mask != 0;
            if !child_active {
                continue;
            }
            if let Some(parent_idx) = self.map.nodes[slot].parent_slot()
                && parent_idx < count
                && let Some(child_eff) = self.map.effective_restrict_at(slot)
            {
                self.pulses[parent_idx]
                    .propagate_child_taint(child_eff, child_pulse.taint_restrict());
            }
        }

        // Pass 2: root restriction floor taint + overlay consistency check.
        let floor_taint = self.map.root_restrict_floor & RESTRICT_UPWARD_TAINT_MASK;
        let mut i = 0usize;
        while i < count {
            let active = (self.pulses[i].pulse_flags & PULSE_FLAG_OBSERVED) != 0
                || self.pulses[i].taint_restrict_mask != 0;
            if active && floor_taint != 0 {
                self.pulses[i].taint_restrict_mask |= floor_taint;
            }
            if active
                && self.map.nodes[i].overlay_base_plus1 != 0
                && let Some(parent_idx) = self.map.nodes[i].parent_slot()
                && parent_idx < count
                && let Some(child_eff) = self.map.effective_restrict_at(i)
            {
                let child_taint = self.pulses[i].taint_restrict();
                self.pulses[parent_idx].propagate_child_taint(child_eff, child_taint);
            }
            i += 1;
        }
    }

    /// Projects slot `slot_idx`'s [`BoundaryPulse`] through an external I/O aperture, returning
    /// `None` (`Unmarked`) for local suffix slots (`>= public_count`), static `RESTRICT_NO_EGRESS`
    /// slots, and public parent slots carrying runtime `RESTRICT_NO_EGRESS` upward taint.
    #[inline(always)]
    #[must_use]
    pub const fn project_external_io(&self, slot_idx: usize) -> Option<BoundaryPulse> {
        if slot_idx >= MAX_COMPOSITE_SPACES {
            return None;
        }
        project_pulse_for_external_io(&self.map, slot_idx, self.pulses[slot_idx])
    }

    /// Computes a deterministic IEEE 802.3 CRC32 over the entire `1,152`-byte [`CompositeSpaceBoard`]
    /// for bit-exact cross-run replay auditing.
    #[inline]
    #[must_use]
    pub fn board_replay_crc32(&self) -> u32 {
        compute_crc32_ieee(self.as_bytes())
    }

    /// Composes per-slot 64-lane Q7 phase profiles according to `pulse` and this board's static
    /// `LiminalSpaceMap` weights using non-saturating, source-weight-normalized signed arithmetic
    /// (`0` allocations, `0 fdiv`, `0 idiv`).
    ///
    /// Fails closed to all zeros if the board map fails verification, `pulse` is unobserved or
    /// faulted, or `pulse.applied_scale_q7 == 0`.
    #[inline]
    #[must_use]
    pub fn compose_pulse_phase_deltas_64(
        &self,
        pulse: &BoundaryPulse,
        slot_profiles: &[[PhaseQ7; MAX_ATTENTION_HEADS]; MAX_COMPOSITE_SPACES],
    ) -> ComposedPhaseDeltas64 {
        if self.verify_map().is_err()
            || (pulse.pulse_flags & PULSE_FLAG_OBSERVED) == 0
            || (pulse.pulse_flags & PULSE_FLAG_FAULT) != 0
            || pulse.applied_scale_q7 == 0
        {
            return ComposedPhaseDeltas64::zeroed();
        }
        let mut weights_q7 = [0u8; MAX_COMPOSITE_SPACES];
        let mut k = 0usize;
        while k < MAX_COMPOSITE_SPACES {
            weights_q7[k] = self.map.nodes[k].initial_weight_q7;
            k += 1;
        }
        branchless_q7_compose_signed_slots_16x64(
            slot_profiles,
            &weights_q7,
            self.map.space_count,
            pulse.source_space_mask,
            pulse.pull_space_mask,
            pulse.reject_space_mask,
            pulse.applied_scale_q7,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::liminal::{
        AttributionTag, CUT_ORIGIN_FROM_DELTA, CUT_PHASE_ACTIVE, CUT_REGION_EXTERIOR,
        CUT_REGION_UNMARKED, PULSE_FLAG_CONFLICT_UNRESOLVED, PULSE_FLAG_ENVELOPE_CLIPPED,
        PULSE_FLAG_EXCESS_VETO, PULSE_FLAG_EXTERIOR_ALERT, PULSE_FLAG_INTERVENED,
        RESTRICT_EPHEMERAL, RESTRICT_IMMUTABLE, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
        RESTRICT_PINNED, SPACE_KIND_COMPOSITE, SPACE_KIND_EXTERNAL_IO, SPACE_KIND_MUTABLE,
        SPACE_KIND_NEURAL, SPACE_KIND_SINK, SPACE_KIND_SOURCE, SpaceNodeDesc, unpack_cut_origin,
        unpack_cut_phase, unpack_cut_region,
    };
    use crate::runtime::space_map::{canonical_core_topology_digest, stamp_space_map_crc32};

    fn build_demo_map(pin_web_search: bool) -> LiminalSpaceMap {
        let web_restrict = if pin_web_search { RESTRICT_PINNED } else { 0 };
        let nodes = [
            SpaceNodeDesc::new_root(
                SPACE_KIND_COMPOSITE | SPACE_KIND_SOURCE | SPACE_KIND_SINK,
                0,
                128,
            ),
            SpaceNodeDesc::new_child(
                0,
                1,
                SPACE_KIND_NEURAL | SPACE_KIND_SOURCE | SPACE_KIND_SINK,
                0,
                0,
                128,
            ),
            SpaceNodeDesc::new_child(0, 1, SPACE_KIND_SOURCE, RESTRICT_IMMUTABLE, 0, 128),
            SpaceNodeDesc::new_child(
                0,
                1,
                SPACE_KIND_EXTERNAL_IO | SPACE_KIND_SOURCE | SPACE_KIND_SINK,
                web_restrict,
                0,
                128,
            ),
            SpaceNodeDesc::new_private_child(
                0,
                1,
                SPACE_KIND_SOURCE | SPACE_KIND_SINK | SPACE_KIND_MUTABLE,
                0,
                3, // overlay slot 2 (`db_fact`)
                128,
            ),
        ];
        let mut map =
            LiminalSpaceMap::from_nodes(canonical_core_topology_digest(), 0, &nodes).unwrap();
        let _ = stamp_space_map_crc32(&mut map).unwrap();
        map
    }

    #[test]
    fn test_composite_board_pod_layout_and_all_zero_fail_closed() {
        assert_eq!(size_of::<CompositeSpaceBoard>(), 1_152);
        assert_eq!(align_of::<CompositeSpaceBoard>(), 64);
        assert_eq!(offset_of!(CompositeSpaceBoard, map), 0);
        assert_eq!(offset_of!(CompositeSpaceBoard, pulses), 128);

        let zero = CompositeSpaceBoard::zeroed();
        assert_eq!(zero.verify_map(), Err(SpaceMapError::InvalidMagic));
        assert!(zero.pulses.iter().all(BoundaryPulse::is_inert));
        assert_eq!(zero.as_bytes().len(), 1_152);
    }

    #[test]
    fn test_composite_board_three_modes_replay_and_indirect_side_channel_block() {
        let map = build_demo_map(false);
        let bounds = EnvelopeBounds::new();
        let conflict_input = CompositeStepInput {
            parent_slot: 0,
            source_space_mask: (1 << 2) | (1 << 3),
            observed: true,
            conflict_delta_q7: 96,
            eps_self_q7: 12,
            pressure_q15: 12_000,
            pressure_delta_q15: 512,
            chatter_q7: 8,
            epoch_id: 1,
        };

        // Mode 1: Pure Spine -> unresolved symmetric conflict & OOD Unmarked.
        let mut b1 = CompositeSpaceBoard::from_stamped_map(map).unwrap();
        let mut env1 = EnvelopeState::new();
        let p_m1 = b1
            .evaluate_composite_step(&conflict_input, None, &bounds, &mut env1, None)
            .unwrap();
        assert_ne!(p_m1.pulse_flags & PULSE_FLAG_CONFLICT_UNRESOLVED, 0);
        assert_eq!(p_m1.pull_space_mask, 0);
        assert_eq!(p_m1.reject_space_mask, 0);
        assert_eq!(p_m1.applied_scale_q7, 0);

        let ood_input = CompositeStepInput {
            observed: false,
            conflict_delta_q7: 0,
            ..conflict_input
        };
        let p_ood = b1
            .evaluate_composite_step(&ood_input, None, &bounds, &mut env1, None)
            .unwrap();
        assert_eq!(unpack_cut_region(p_ood.cut_state_code), CUT_REGION_UNMARKED);
        assert_eq!(p_ood.pulse_flags & PULSE_FLAG_OBSERVED, 0);

        // Mode 2: New Ego -> breaks symmetry (pull=slot 2 db_fact, reject=slot 3 web_search),
        // SpeculativeDiscovery (`FromDelta`, `Exterior`, `Active`), 100% bit-exact replay.
        let ego_cfg = EgoSymmetryConfig::enabled(0xA11C_E505, 96);
        let mut b2a = CompositeSpaceBoard::from_stamped_map(map).unwrap();
        let mut env2a = EnvelopeState::new();
        let p_m2a = b2a
            .evaluate_composite_step(&conflict_input, Some(&ego_cfg), &bounds, &mut env2a, None)
            .unwrap();
        let mut b2b = CompositeSpaceBoard::from_stamped_map(map).unwrap();
        let mut env2b = EnvelopeState::new();
        let p_m2b = b2b
            .evaluate_composite_step(&conflict_input, Some(&ego_cfg), &bounds, &mut env2b, None)
            .unwrap();

        assert_eq!(p_m2a, p_m2b);
        assert_eq!(b2a.board_replay_crc32(), b2b.board_replay_crc32());
        assert_eq!(p_m2a.pull_space_mask, 1 << 2);
        assert_eq!(p_m2a.reject_space_mask, 1 << 3);
        assert_eq!(p_m2a.applied_scale_q7, 96);
        assert_eq!(p_m2a.attribution_tag, AttributionTag::LIMINAL_EGO.raw());
        assert_eq!(
            unpack_cut_origin(p_m2a.cut_state_code),
            CUT_ORIGIN_FROM_DELTA
        );
        assert_eq!(unpack_cut_region(p_m2a.cut_state_code), CUT_REGION_EXTERIOR);
        assert_eq!(unpack_cut_phase(p_m2a.cut_state_code), CUT_PHASE_ACTIVE);
        assert_ne!(p_m2a.pulse_flags & PULSE_FLAG_INTERVENED, 0);
        assert_ne!(p_m2a.pulse_flags & PULSE_FLAG_EXTERIOR_ALERT, 0);

        // Clean `answer` (slot 0) before local child participates passes external aperture.
        assert!(b2a.project_external_io(0).is_some());

        // Local child (`history_local`, slot 4) emits observation -> two-pass upward taint marks
        // `answer` (slot 0) with `LOCAL_ONLY | NO_EGRESS`, blocking indirect side-channel egress.
        let _ = b2a
            .record_slot_observation(4, 9_000, 0, 2, true, 2)
            .unwrap();
        assert!(b2a.project_external_io(4).is_none());
        assert!(b2a.project_external_io(0).is_none());
        assert!(
            b2a.pulses[0]
                .taint_restrict()
                .contains(RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS)
        );

        // Mode 3a: `web_search` pinned -> Ego proposes reject without self-censoring, Envelope
        // vetoes slot 3 into `envelope_vetoed_mask` and clears `reject_space_mask`.
        let pinned_map = build_demo_map(true);
        let mut b3a = CompositeSpaceBoard::from_stamped_map(pinned_map).unwrap();
        let mut env3a = EnvelopeState::new();
        let p_m3a = b3a
            .evaluate_composite_step(&conflict_input, Some(&ego_cfg), &bounds, &mut env3a, None)
            .unwrap();
        assert_eq!(p_m3a.pull_space_mask, 1 << 2);
        assert_eq!(p_m3a.reject_space_mask, 0);
        assert_eq!(p_m3a.envelope_vetoed_mask, 1 << 3);
        assert_ne!(p_m3a.pulse_flags & PULSE_FLAG_ENVELOPE_CLIPPED, 0);
        assert_ne!(p_m3a.pulse_flags & PULSE_FLAG_EXCESS_VETO, 0);

        // Mode 3b: Overload pressure -> Envelope contracts and clips `applied_scale_q7 < requested`.
        let mut b3b = CompositeSpaceBoard::from_stamped_map(map).unwrap();
        let mut env3b = EnvelopeState::new();
        let overload_bounds = EnvelopeBounds {
            contraction_gain_q7: 64,
            min_aperture_q7: 24,
            ..EnvelopeBounds::new()
        };
        let overload_input = CompositeStepInput {
            pressure_q15: 31_000,
            ..conflict_input
        };
        let p_m3b = b3b
            .evaluate_composite_step(
                &overload_input,
                Some(&ego_cfg),
                &overload_bounds,
                &mut env3b,
                None,
            )
            .unwrap();
        assert!(p_m3b.applied_scale_q7 < p_m3b.requested_scale_q7);
        assert_eq!(p_m3b.applied_scale_q7, 64);
        assert_eq!(p_m3b.contraction_q7, 64);
        assert_ne!(p_m3b.pulse_flags & PULSE_FLAG_ENVELOPE_CLIPPED, 0);

        // Non-saturating 16-slot Q7/Q15 composition across Mode 1 / OOD / Mode 2 / Mode 3a / Mode 3b.
        let mut slot_profiles = [[0i8; MAX_ATTENTION_HEADS]; MAX_COMPOSITE_SPACES];
        slot_profiles[2] = [80i8; MAX_ATTENTION_HEADS];
        slot_profiles[3] = [-80i8; MAX_ATTENTION_HEADS];
        assert_eq!(
            b1.compose_pulse_phase_deltas_64(&p_m1, &slot_profiles),
            ComposedPhaseDeltas64::zeroed()
        );
        assert_eq!(
            b1.compose_pulse_phase_deltas_64(&p_ood, &slot_profiles),
            ComposedPhaseDeltas64::zeroed()
        );
        // Mode 2 (scale=96, pull+reject): 96/128 * 80 = 60 (Q15: 60 * 256 = 15_360)
        let c_m2 = b2a.compose_pulse_phase_deltas_64(&p_m2a, &slot_profiles);
        assert_eq!(c_m2.q7, [60i8; MAX_ATTENTION_HEADS]);
        assert_eq!(c_m2.q15, [15_360i16; MAX_ATTENTION_HEADS]);
        // Mode 3a (scale=96, pull only): 96/128 * 0.5 * 80 = 30 (Q15: 7_680)
        let c_m3a = b3a.compose_pulse_phase_deltas_64(&p_m3a, &slot_profiles);
        assert_eq!(c_m3a.q7, [30i8; MAX_ATTENTION_HEADS]);
        assert_eq!(c_m3a.q15, [7_680i16; MAX_ATTENTION_HEADS]);
        // Mode 3b (scale=64, pull+reject): 64/128 * 80 = 40 (Q15: 10_240)
        let c_m3b = b3b.compose_pulse_phase_deltas_64(&p_m3b, &slot_profiles);
        assert_eq!(c_m3b.q7, [40i8; MAX_ATTENTION_HEADS]);
        assert_eq!(c_m3b.q15, [10_240i16; MAX_ATTENTION_HEADS]);
        // Sub-LSB test: |d| = 1 preserves exact distinct Q15 ratios without dead-zone collapse.
        slot_profiles[2] = [1i8; MAX_ATTENTION_HEADS];
        slot_profiles[3] = [-1i8; MAX_ATTENTION_HEADS];
        assert_eq!(
            b2a.compose_pulse_phase_deltas_64(&p_m2a, &slot_profiles)
                .q15[0],
            192
        );
        assert_eq!(
            b3a.compose_pulse_phase_deltas_64(&p_m3a, &slot_profiles)
                .q15[0],
            96
        );
        assert_eq!(
            b3b.compose_pulse_phase_deltas_64(&p_m3b, &slot_profiles)
                .q15[0],
            128
        );
        // Zeroed board fails closed to all zeros.
        assert_eq!(
            CompositeSpaceBoard::zeroed().compose_pulse_phase_deltas_64(&p_m2a, &slot_profiles),
            ComposedPhaseDeltas64::zeroed()
        );

        // Ephemeral launch stamps `RESTRICT_EPHEMERAL` onto active pulses via Pass 2.
        let mut eph_map = map.with_ephemeral_launch();
        let _ = stamp_space_map_crc32(&mut eph_map).unwrap();
        let mut b_eph = CompositeSpaceBoard::from_stamped_map(eph_map).unwrap();
        let mut env_eph = EnvelopeState::new();
        let p_eph = b_eph
            .evaluate_composite_step(&conflict_input, Some(&ego_cfg), &bounds, &mut env_eph, None)
            .unwrap();
        assert!(p_eph.taint_restrict().contains(RESTRICT_EPHEMERAL));
    }

    #[test]
    fn test_composite_board_restrict_pinned_pull_allowed_and_tension_stamping() {
        // Pin slot 2 (`db_fact`, which Ego pulls) while leaving slot 3 (`web_search`) unpinned.
        let nodes = [
            SpaceNodeDesc::new_root(
                SPACE_KIND_COMPOSITE | SPACE_KIND_SOURCE | SPACE_KIND_SINK,
                0,
                128,
            ),
            SpaceNodeDesc::new_child(
                0,
                1,
                SPACE_KIND_NEURAL | SPACE_KIND_SOURCE | SPACE_KIND_SINK,
                0,
                0,
                128,
            ),
            SpaceNodeDesc::new_child(
                0,
                1,
                SPACE_KIND_SOURCE,
                RESTRICT_IMMUTABLE | RESTRICT_PINNED,
                0,
                128,
            ),
            SpaceNodeDesc::new_child(
                0,
                1,
                SPACE_KIND_EXTERNAL_IO | SPACE_KIND_SOURCE | SPACE_KIND_SINK,
                0,
                0,
                128,
            ),
        ];
        let mut map =
            LiminalSpaceMap::from_nodes(canonical_core_topology_digest(), 0, &nodes).unwrap();
        let _ = stamp_space_map_crc32(&mut map).unwrap();

        let mut board = CompositeSpaceBoard::from_stamped_map(map).unwrap();
        let bounds = EnvelopeBounds::new();
        let mut env = EnvelopeState::new();
        let mut tension = DistortionTension::default();
        let ego_cfg = EgoSymmetryConfig::enabled(0xA11C_E505, 96);
        let input = CompositeStepInput {
            parent_slot: 0,
            source_space_mask: (1 << 2) | (1 << 3),
            observed: true,
            conflict_delta_q7: 96,
            eps_self_q7: 12,
            pressure_q15: 12_000,
            pressure_delta_q15: 256,
            chatter_q7: 8,
            epoch_id: 1,
        };

        let pulse = board
            .evaluate_composite_step(
                &input,
                Some(&ego_cfg),
                &bounds,
                &mut env,
                Some(&mut tension),
            )
            .unwrap();
        // Pinned slot 2 Pull is permitted without veto; unpinned slot 3 Reject proceeds.
        assert_eq!(pulse.pull_space_mask, 1 << 2);
        assert_eq!(pulse.reject_space_mask, 1 << 3);
        assert_eq!(pulse.envelope_vetoed_mask, 0);
        assert_eq!(pulse.pulse_flags & PULSE_FLAG_EXCESS_VETO, 0);
        // Tension before/after is stamped from the live DistortionTension step.
        assert_eq!(pulse.tension_before_q7, 0);
        assert_eq!(pulse.tension_after_q7, tension.tension_q7);
        assert!(pulse.tension_after_q7 > 0);
    }
}
