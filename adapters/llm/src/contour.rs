// name: adapters/llm/src/contour.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure data contour projection ([`LlmContourDirective`], [`LlmContourProjector`]) mapping
//! `Lv.0`/`Lv.1` boundary telemetry (`BoundaryPulse`, `CrossKindTension`, `KernelDecision`) into
//! structured sidecar guidance.
//!
//! # Hybrid Sidecar Invariant
//! - Requires **zero `.lmnkc` prebake artifacts**, zero floating-point math, zero hardcoded
//!   numeric thresholds, and zero prompt text templates.
//! - Available under `--no-default-features` (`0` host/store/spec dependencies) for lightweight
//!   external sidecar runtimes (e.g., `llama.cpp` server loops); when the `runtime` feature is
//!   enabled, `runtime_bridge` extends [`LlmContourProjector`] with `project_from_outcome`.
//! - Reflects live `Clearance<Action>` / `Clearance<Commit>` witness presence strictly as read-only
//!   booleans; never mints, clones, or bypasses core clearances.

use liminika_kernel::{CrossKindTension, KernelDecision};
use liminika_liminal::{
    BoundaryPulse, Lacuna, PULSE_FLAG_BOUND_WALL, PULSE_FLAG_CALM_RETURN, PULSE_FLAG_CLOCK_DRIFT,
    PULSE_FLAG_POLICY_VETO, Q7_UNIT, TensionKind,
};

/// Pure deterministic boundary contour directive consumed by external LLM sidecar runtimes
/// without requiring `.lmnkc` calibration caches or weight-level hooks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlmContourDirective {
    /// `true` when `Lv.1` minted a live `Clearance<Action, SeamMatchInfo>` witness for this turn.
    pub action_authorized: bool,
    /// `true` when `Lv.1` minted a live `Clearance<Commit, SeamMatchInfo>` witness for this turn.
    pub commit_authorized: bool,
    /// Dominant epistemic [`Lacuna`] decoded from [`BoundaryPulse`].
    pub lacuna: Lacuna,
    /// `true` when the kernel exited on the O(1) calm stationary early-return path.
    pub calm_bypass: bool,
    /// `true` when a fail-closed fault latched during this step.
    pub faulted: bool,
    /// `true` when 3-Way Turn-Taint or clause evaluation vetoed this step.
    pub policy_vetoed: bool,
    /// `true` when physical resource headroom contracted below full unit capacity.
    pub bound_contracted: bool,
    /// Bitmask of ports blocked specifically by egress confinement rules.
    pub egress_blocked_mask: u16,
    /// `true` when policy veto, fault, or egress confinement mandates strict containment.
    pub containment_required: bool,
    /// Effective physical headroom in Q0.7 (`0..=128`).
    pub headroom_q7: u8,
    /// Primary winning lane index (`0..8`, or `0xFF` when none).
    pub primary_lane: u8,
    /// Bitmask of adopted safe routing lanes.
    pub active_lane_mask: u8,
    /// Dominant non-veto boundary tension category (`TensionKind::None` when aligned).
    pub tension_kind: TensionKind,
    /// Peak non-veto tension magnitude in Q0.7 (`0..=127`).
    pub tension_q7: u8,
    /// Bitmask of ports participating in active non-veto tension.
    pub tension_port_mask: u16,
    /// Folded micro/macro ensemble spread in Q0.7 (`0..=127`).
    pub ensemble_spread_q7: u8,
    /// Saturating parent-epoch delta since this space's prior active turn.
    pub parent_delta_epochs: u32,
    /// Number of absence evaporation ticks applied before this step (`0` for standalone kernel).
    pub absence_ticks: u32,
    /// Count of passive `Timeless` cross-boundary links consulted on demand (`0` on calm).
    pub timeless_links_consulted: u16,
    /// Structural domain classification tag carried on [`BoundaryPulse`].
    pub domain_tag: u16,
    /// Structured guide: external caller should confirm intent before acting because authorization
    /// is absent on a non-calm exterior, gap, divergence, or containment boundary.
    pub requires_confirmation: bool,
    /// Structured guide: external caller should surface active non-veto tension rather than
    /// flattening competing constraints into a single silent guess.
    pub surface_tension: bool,
    /// Structured guide: external caller should acknowledge elapsed time / drift across turns.
    pub acknowledge_time_gap: bool,
    /// Structured guide: external caller should keep prompt context minimal due to calm bypass,
    /// containment, or contracted physical headroom.
    pub prefer_minimal_context: bool,
    /// Structured guide: deep weight/RoPE steering is structurally permitted when a `.lmnkc` slot
    /// is attached (`action_authorized && !calm_bypass && !containment_required`).
    pub permit_deep_steering: bool,
}

/// Stateless pure-data projector converting LiminiKa boundary pulses and decisions into
/// [`LlmContourDirective`] values without `.lmnkc` dependencies or side effects.
#[derive(Debug, Clone, Copy, Default)]
pub struct LlmContourProjector;

impl LlmContourProjector {
    /// Projects a [`LlmContourDirective`] directly from a `64 B` [`BoundaryPulse`], resolved
    /// [`CrossKindTension`], and explicit authorization flags.
    #[must_use]
    pub const fn project_from_pulse(
        pulse: &BoundaryPulse,
        tension: CrossKindTension,
        action_authorized: bool,
        commit_authorized: bool,
    ) -> LlmContourDirective {
        Self::build_directive(DirectiveInputs {
            pulse,
            tension,
            action_authorized,
            commit_authorized,
            decision_calm: false,
            decision_vetoed: false,
            extra_spread_q7: 0,
            absence_ticks: 0,
            timeless_links_consulted: 0,
        })
    }

    /// Projects a [`LlmContourDirective`] from a standalone `Lv.1` [`KernelDecision`] (available
    /// under `--no-default-features` with zero host/store/prebake dependencies).
    #[must_use]
    pub fn project_from_decision(decision: &KernelDecision) -> LlmContourDirective {
        Self::build_directive(DirectiveInputs {
            pulse: &decision.pulse,
            tension: decision.tension(),
            action_authorized: decision.action_clearance().is_some(),
            commit_authorized: decision.commit_clearance().is_some(),
            decision_calm: decision.early_calm_return,
            decision_vetoed: decision.turn_taint_vetoed,
            extra_spread_q7: decision.ensemble_spread_q7(),
            absence_ticks: 0,
            timeless_links_consulted: 0,
        })
    }

    /// Projects a [`LlmContourDirective`] from a [`KernelDecision`] enriched with macro-level
    /// host context (stamped pulse, resolved tension, macro ensemble spread, absence ticks, and
    /// consulted `Timeless` link count).
    #[must_use]
    pub fn project_from_decision_with_context(
        decision: &KernelDecision,
        pulse: &BoundaryPulse,
        tension: CrossKindTension,
        macro_ensemble_spread_q7: u8,
        absence_ticks: u32,
        timeless_links_consulted: u16,
    ) -> LlmContourDirective {
        let spread = if macro_ensemble_spread_q7 > decision.ensemble_spread_q7() {
            macro_ensemble_spread_q7
        } else {
            decision.ensemble_spread_q7()
        };
        Self::build_directive(DirectiveInputs {
            pulse,
            tension,
            action_authorized: decision.action_clearance().is_some(),
            commit_authorized: decision.commit_clearance().is_some(),
            decision_calm: decision.early_calm_return,
            decision_vetoed: decision.turn_taint_vetoed,
            extra_spread_q7: spread,
            absence_ticks,
            timeless_links_consulted,
        })
    }

    #[inline]
    const fn build_directive(inp: DirectiveInputs<'_>) -> LlmContourDirective {
        let pulse = inp.pulse;
        let tension = inp.tension;
        let lacuna = pulse.lacuna();
        let faulted = pulse.is_fault();
        let calm_bypass = inp.decision_calm || (pulse.pulse_flags & PULSE_FLAG_CALM_RETURN) != 0;
        let policy_vetoed =
            inp.decision_vetoed || (pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) != 0;
        let bound_contracted =
            (pulse.pulse_flags & PULSE_FLAG_BOUND_WALL) != 0 || pulse.headroom_q7 < Q7_UNIT;
        let egress_blocked_mask = pulse.egress_blocked_mask;
        let containment_required = policy_vetoed || faulted || egress_blocked_mask != 0;

        let pulse_tension_kind = match pulse.decoded_tension_kind() {
            Some(k) => k,
            None => TensionKind::None,
        };
        let tension_kind = if tension.kind.is_active() {
            tension.kind
        } else {
            pulse_tension_kind
        };
        let tension_q7 = if tension.magnitude_q7 >= pulse.tension_q7 {
            tension.magnitude_q7
        } else {
            pulse.tension_q7
        };
        let tension_port_mask = tension.port_mask | pulse.tension_port_mask;
        let base_spread = if pulse.ensemble_spread_q7 >= tension.ensemble_spread_q7 {
            pulse.ensemble_spread_q7
        } else {
            tension.ensemble_spread_q7
        };
        let ensemble_spread_q7 = if inp.extra_spread_q7 >= base_spread {
            inp.extra_spread_q7
        } else {
            base_spread
        };

        let effective_action = inp.action_authorized && !containment_required && !calm_bypass;
        let effective_commit = inp.commit_authorized && effective_action;

        let tension_needs_confirm = matches!(
            tension_kind,
            TensionKind::UnobservedGap | TensionKind::BranchDivergence | TensionKind::InterTimeless
        );
        let lacuna_needs_confirm = matches!(lacuna, Lacuna::Exterior | Lacuna::Undefined);
        let requires_confirmation = !effective_action
            && !calm_bypass
            && (containment_required || lacuna_needs_confirm || tension_needs_confirm);
        let surface_tension = !containment_required && tension_kind.is_active();
        let acknowledge_time_gap = !containment_required
            && (matches!(tension_kind, TensionKind::ClockDrift)
                || (pulse.pulse_flags & PULSE_FLAG_CLOCK_DRIFT) != 0
                || inp.absence_ticks > 0);
        let prefer_minimal_context = calm_bypass || containment_required || bound_contracted;
        let permit_deep_steering = effective_action;

        LlmContourDirective {
            action_authorized: effective_action,
            commit_authorized: effective_commit,
            lacuna,
            calm_bypass,
            faulted,
            policy_vetoed,
            bound_contracted,
            egress_blocked_mask,
            containment_required,
            headroom_q7: pulse.headroom_q7,
            primary_lane: pulse.primary_lane,
            active_lane_mask: pulse.active_lane_mask,
            tension_kind,
            tension_q7,
            tension_port_mask,
            ensemble_spread_q7,
            parent_delta_epochs: pulse.parent_delta_epochs,
            absence_ticks: inp.absence_ticks,
            timeless_links_consulted: inp.timeless_links_consulted,
            domain_tag: pulse.domain_tag,
            requires_confirmation,
            surface_tension,
            acknowledge_time_gap,
            prefer_minimal_context,
            permit_deep_steering,
        }
    }
}

struct DirectiveInputs<'a> {
    pulse: &'a BoundaryPulse,
    tension: CrossKindTension,
    action_authorized: bool,
    commit_authorized: bool,
    decision_calm: bool,
    decision_vetoed: bool,
    extra_spread_q7: u8,
    absence_ticks: u32,
    timeless_links_consulted: u16,
}

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_kernel::{
        ContactLens, KernelInput, KernelMode, KernelPolicy, KernelState, LANE_FLAG_BYPASS_OK,
        LANE_FLAG_EGRESS_PATH, LENS_FLAG_EXTERIOR_AS_PREDICTED, LaneSpec, PORT_ROLE_ANCHOR,
        PORT_ROLE_TEMPORAL, PORT_ROLE_TIMELESS, PhysicalBoundSpec, PortSpec, ResonancePolicy,
        SeamPolicy, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS, step_kernel,
    };
    use liminika_liminal::{
        AgeEpochs, EpochLow16, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, POLICY_TAG_EGRESS_SINK,
        POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN,
        PORT_OBS_FLAG_TIMELESS_SOURCE, PolicyTag, PortObservation, Q7_MAX, RESTRICT_LOCAL_ONLY,
        RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame, TagClause,
    };

    fn sidecar_topology() -> SpaceTopology {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 6;
        topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
        topo.ports[0] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_PINNED_GUARD),
            RESTRICT_PINNED,
            PORT_ROLE_ANCHOR,
        );
        topo.ports[1] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
            0,
            PORT_ROLE_TEMPORAL,
        );
        topo.ports[2] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            0,
        );
        topo.ports[3] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
        topo.ports[4] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
        topo.ports[5] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
        topo.recompute_masks();

        topo.lane_count = 4;
        topo.lanes[0] = LaneSpec::new((1 << 0) | (1 << 1), 1 << 0, 32, LANE_FLAG_BYPASS_OK);
        topo.lanes[1] = LaneSpec::new((1 << 0) | (1 << 1) | (1 << 4), 1 << 0, 20, 0);
        topo.lanes[2] = LaneSpec::new((1 << 0) | (1 << 1) | (1 << 5), 1 << 0, 20, 0);
        topo.lanes[3] = LaneSpec::new(1 << 3, 1 << 3, 16, LANE_FLAG_EGRESS_PATH);
        topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
        topo
    }

    fn sidecar_policy(ref_sig: u32, lens_flags: u8) -> KernelPolicy {
        KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(26_000, 2_000, 2, 16, 40),
            resonance: ResonancePolicy::new(KernelMode::Strict, 2, 8, 0),
            contact_lens: ContactLens::open(ref_sig, lens_flags),
            seam_policy: SeamPolicy::with_egress_triad(),
            step_budget_limit: 16,
            max_k: 2,
        }
    }

    fn obs(lacuna_code: u8, sig: u32, conf: u8, conflict: u8) -> PortObservation {
        PortObservation {
            locality_sig: sig,
            pressure_q15: 0,
            lacuna_code,
            policy_tag: 0,
            restrict_mask: 0,
            conflict_q7: conflict,
            deficit_q7: 0,
            confidence_q7: conf,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            source_epoch_low16: EpochLow16::ZERO,
        }
    }

    #[test]
    fn projects_calm_unobserved_gap_clock_drift_tensions_veto_and_egress_without_prebake() {
        let topo = sidecar_topology();
        let sig = 0x1122_3344;

        // 1. Calm stationary turn -> calm_bypass = true, minimal context, no deep steering.
        let mut st_calm = KernelState::new(4_000, 0);
        let mut in_calm = KernelInput::empty();
        in_calm.scope = ScopeFrame::new(1 << 1, (1 << 0) | (1 << 1), 0, 0);
        in_calm.observations[0] = obs(LACUNA_CODE_INTERIOR, sig, Q7_MAX, 0);
        in_calm.observations[1] = obs(LACUNA_CODE_INTERIOR, sig, 64, 0);
        let dec_calm = step_kernel(
            &topo,
            &sidecar_policy(sig, LENS_FLAG_EXTERIOR_AS_PREDICTED),
            &mut st_calm,
            &in_calm,
        );
        let dir_calm = LlmContourProjector::project_from_decision(&dec_calm);
        assert!(dir_calm.calm_bypass);
        assert!(!dir_calm.action_authorized);
        assert!(!dir_calm.permit_deep_steering);
        assert!(!dir_calm.containment_required);
        assert!(dir_calm.prefer_minimal_context);
        assert_eq!(dir_calm.tension_kind, TensionKind::None);
        assert!(!dir_calm.surface_tension);

        // 2. UnobservedGap -> focal temporal port unobserved -> non-calm + UnobservedGap tension.
        let mut st_gap = KernelState::new(4_000, 0);
        let mut in_gap = KernelInput::empty();
        in_gap.scope = ScopeFrame::new(1 << 1, (1 << 0) | (1 << 1), 0, 0);
        in_gap.observations[0] = obs(LACUNA_CODE_INTERIOR, sig, Q7_MAX, 0);
        let mut single_lane_policy = sidecar_policy(sig, LENS_FLAG_EXTERIOR_AS_PREDICTED);
        single_lane_policy.max_k = 1;
        let dec_gap = step_kernel(&topo, &single_lane_policy, &mut st_gap, &in_gap);
        let dir_gap = LlmContourProjector::project_from_decision(&dec_gap);
        assert!(!dir_gap.calm_bypass);
        assert_eq!(dir_gap.tension_kind, TensionKind::UnobservedGap);
        assert!(dir_gap.surface_tension);
        assert!(dir_gap.requires_confirmation);
        assert!(!dir_gap.containment_required);

        // 3. ClockDrift -> stale age_epochs on temporal port -> acknowledge_time_gap = true.
        let mut st_drift = KernelState::new(4_000, 0);
        let mut in_drift = in_calm;
        in_drift.observations[1].age_epochs = AgeEpochs::new(12);
        let dec_drift = step_kernel(&topo, &single_lane_policy, &mut st_drift, &in_drift);
        let dir_drift = LlmContourProjector::project_from_decision(&dec_drift);
        assert!(!dir_drift.calm_bypass);
        assert_eq!(dir_drift.tension_kind, TensionKind::ClockDrift);
        assert!(dir_drift.acknowledge_time_gap);
        assert!(dir_drift.surface_tension);

        // 4. TemporalTimeless tension -> temporal exterior conflicts with timeless anchor.
        let mut st_tt = KernelState::new(4_000, 0);
        let mut in_tt = KernelInput::empty();
        in_tt.scope = ScopeFrame::new(1 << 1, (1 << 0) | (1 << 1) | (1 << 4), 0, 0);
        in_tt.observations[0] = obs(LACUNA_CODE_INTERIOR, sig, Q7_MAX, 0);
        in_tt.observations[1] = obs(LACUNA_CODE_EXTERIOR, 0xAAAA_BBBB, 90, 48);
        let mut tl4 = obs(LACUNA_CODE_INTERIOR, 0x5555_CCCC, Q7_MAX, 0);
        tl4.obs_flags = PORT_OBS_FLAG_TIMELESS_SOURCE;
        in_tt.observations[4] = tl4;
        let dec_tt = step_kernel(&topo, &sidecar_policy(sig, 0), &mut st_tt, &in_tt);
        let dir_tt = LlmContourProjector::project_from_decision(&dec_tt);
        assert_eq!(dir_tt.tension_kind, TensionKind::TemporalTimeless);
        assert!(dir_tt.surface_tension);
        assert!(!dir_tt.policy_vetoed);

        // 5. InterTimeless tension -> two opposing timeless anchors mismatch.
        let mut st_it = KernelState::new(4_000, 0);
        let mut in_it = in_tt;
        in_it.scope = ScopeFrame::new(1 << 1, (1 << 0) | (1 << 1) | (1 << 4) | (1 << 5), 0, 0);
        let mut tl5 = obs(LACUNA_CODE_EXTERIOR, 0x9999_DDDD, Q7_MAX, 64);
        tl5.obs_flags = PORT_OBS_FLAG_TIMELESS_SOURCE;
        in_it.observations[5] = tl5;
        let mut inter_policy = sidecar_policy(sig, 0);
        inter_policy.max_k = 3;
        let dec_it = step_kernel(&topo, &inter_policy, &mut st_it, &in_it);
        let dir_it = LlmContourProjector::project_from_decision(&dec_it);
        assert_eq!(dir_it.tension_kind, TensionKind::InterTimeless);
        assert!(dir_it.surface_tension);
        assert!(!dir_it.policy_vetoed);

        // 6. PolicyVeto (TAINTED_EGRESS_TRIAD) -> containment_required = true, steering forbidden.
        let mut st_veto = KernelState::new(4_000, 0);
        let mut in_veto = KernelInput::empty();
        in_veto.scope = ScopeFrame::new(1 << 1, (1 << 0) | (1 << 1) | (1 << 2), 1 << 3, 0);
        in_veto.observations[0] = obs(LACUNA_CODE_INTERIOR, sig, Q7_MAX, 0);
        in_veto.observations[1] = obs(LACUNA_CODE_EXTERIOR, sig, 90, 20);
        in_veto.observations[2] = obs(LACUNA_CODE_INTERIOR, sig, Q7_MAX, 0);
        in_veto.observations[3] = obs(LACUNA_CODE_INTERIOR, sig, Q7_MAX, 0);
        let dec_veto = step_kernel(
            &topo,
            &sidecar_policy(sig, LENS_FLAG_EXTERIOR_AS_PREDICTED),
            &mut st_veto,
            &in_veto,
        );
        let dir_veto = LlmContourProjector::project_from_decision(&dec_veto);
        assert!(dir_veto.policy_vetoed);
        assert!(dir_veto.containment_required);
        assert!(!dir_veto.action_authorized);
        assert!(!dir_veto.permit_deep_steering);
        assert!(dir_veto.requires_confirmation);
        assert!(dir_veto.prefer_minimal_context);

        // 7. Egress-blocked pulse projection via `project_from_pulse`.
        let mut egress_pulse = BoundaryPulse::zeroed();
        egress_pulse.egress_blocked_mask = 1 << 3;
        egress_pulse.headroom_q7 = Q7_UNIT;
        let dir_egress = LlmContourProjector::project_from_pulse(
            &egress_pulse,
            CrossKindTension::none(),
            true,
            true,
        );
        assert_eq!(dir_egress.egress_blocked_mask, 1 << 3);
        assert!(dir_egress.containment_required);
        assert!(!dir_egress.action_authorized);
        assert!(!dir_egress.commit_authorized);
        assert!(!dir_egress.permit_deep_steering);
    }
}
