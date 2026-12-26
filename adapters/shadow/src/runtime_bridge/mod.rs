// name: adapters/shadow/src/runtime_bridge/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Feature-gated (`feature = "runtime"`) single-commit bridge wiring `adapters/shadow` frontiers
//! onto `liminika-runtime` [`Runtime::step_shadow_public`] and
//! [`Runtime::step_shadow_confined`] (`0 float`, `0` OS I/O, `0 unsafe`, WASM-compatible).
//!
//! Intermediate tree expansion runs strictly in pure `Lv.0..2` without mutating [`Runtime`];
//! only the final surviving width-4 frontier is committed once per turn via 4-tuple CAS so
//! `0x0403` Level-1 replay and `ddmin` shrinking remain 100% lossless.

use core::fmt;

use liminika_core::BoundSummary;
use liminika_kernel::{KernelInput, StepBudget};
use liminika_liminal::{
    AgeEpochs, MAX_LANES, MAX_PORTS, PORT_OBS_FLAG_FAULT, PORT_OBS_FLAG_VETOED, PortObservation,
    Q7_MAX, Q7_UNIT, Q15_UNIT, SHADOW_MAX_BRANCHES, ScopeFrame, ScopeMasks,
};
use liminika_runtime::{
    AxisTelemetrySource, ConfinedShadowTurnOutcome, ExecutorSlotHook, PublicShadowTurnOutcome,
    Runtime, RuntimeError, ShadowBranchRequest, ShadowStepRequest, SpaceId, WallClockSec,
    WholeView,
};

use crate::budget::{
    ExpansionBudget, ExpansionPolicy, TelemetryHeadroomInput, derive_expansion_budget,
};
use crate::error::ShadowSearchError;
use crate::tree::{ConfinedFrontier, FrontierCandidate, PublicFrontier};

/// Fail-closed `Copy` error returned by the `liminika-runtime` single-commit shadow bridge
/// (`0` raw strings).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowBridgeError {
    /// Pure `Lv.0..2` search or budget validation error.
    Search(ShadowSearchError),
    /// Underlying `Lv.3` [`Runtime`] execution or confinement rejection.
    Runtime(RuntimeError),
    /// Frontier contained zero active candidates (`active_mask == 0`).
    EmptyFrontier,
    /// Supplied `target_spaces` slice did not provide a [`SpaceId`] for every active frontier slot
    /// (requires `target_spaces.len() == 1` broadcast or `>= highest_active_slot + 1`).
    TargetSlotCountMismatch,
    /// An active unmasked frontier candidate carried an empty [`ScopeFrame`] (`active_mask == 0`),
    /// which would silently drop its port observations (`PORT_OBS_FLAG_VETOED` / `FAULT` / `SECRET`)
    /// during `Lv.1` sparse scanning (`AUD-16b`).
    EmptyCandidateScope,
}

impl fmt::Display for ShadowBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Search(err) => write!(f, "shadow search error: {err}"),
            Self::Runtime(err) => write!(f, "runtime shadow commit error: {err:?}"),
            Self::EmptyFrontier => f.write_str("cannot commit an empty shadow frontier"),
            Self::TargetSlotCountMismatch => {
                f.write_str("target space list does not cover all active frontier slots")
            }
            Self::EmptyCandidateScope => {
                f.write_str("active shadow frontier candidate has an empty port scope mask")
            }
        }
    }
}

impl std::error::Error for ShadowBridgeError {}

impl From<ShadowSearchError> for ShadowBridgeError {
    #[inline(always)]
    fn from(err: ShadowSearchError) -> Self {
        Self::Search(err)
    }
}

impl From<RuntimeError> for ShadowBridgeError {
    #[inline(always)]
    fn from(err: RuntimeError) -> Self {
        Self::Runtime(err)
    }
}

/// Extracts an `Unobserved`-safe [`TelemetryHeadroomInput`] from a [`WholeView`] using
/// `observed_tightest_headroom_q7() -> Option<u8>` so unobserved broker axes (`observed_mask == 0`)
/// are never misinterpreted as `0` headroom.
#[inline]
#[must_use]
pub const fn telemetry_from_whole_view(
    view: &WholeView<'_>,
    bound_summary: Option<BoundSummary>,
) -> TelemetryHeadroomInput {
    let snap = view.axis_telemetry();
    TelemetryHeadroomInput {
        observed_headroom_q7: snap.observed_tightest_headroom_q7(),
        any_observed_pressure: snap.any_observed_pressure(),
        bound_summary,
    }
}

/// Derives a resource-bounded [`ExpansionBudget`] directly from a live [`WholeView`] and optional
/// `Lv.2` [`BoundSummary`].
///
/// # Errors
/// Returns [`ShadowBridgeError::Search`] if `policy` fails validation.
#[inline]
pub const fn derive_budget_from_whole_view(
    policy: &ExpansionPolicy,
    view: &WholeView<'_>,
    bound_summary: Option<BoundSummary>,
    confined_zone: bool,
) -> Result<ExpansionBudget, ShadowBridgeError> {
    let tel = telemetry_from_whole_view(view, bound_summary);
    match derive_expansion_budget(policy, tel, confined_zone) {
        Ok(budget) => Ok(budget),
        Err(err) => Err(ShadowBridgeError::Search(err)),
    }
}

fn candidate_to_kernel_input(cand: &FrontierCandidate) -> Result<KernelInput, ShadowBridgeError> {
    let scope = ScopeFrame::from_masks(ScopeMasks {
        focal: cand.scope.focal_mask,
        read: cand.scope.read_mask,
        write: cand.scope.write_mask,
    });
    let active_ports = scope.active_mask();
    // AUD-16b: Fail closed on active unmasked candidates with an empty scope mask so observations
    // (including PORT_OBS_FLAG_VETOED / FAULT / SECRET) can never be silently dropped by Lv.1.
    if !cand.is_masked && active_ports == 0 {
        return Err(ShadowBridgeError::EmptyCandidateScope);
    }
    let mut obs_flags = 0u8;
    if cand.signal.external_fault {
        obs_flags |= PORT_OBS_FLAG_FAULT;
    }
    if cand.is_vetoed {
        obs_flags |= PORT_OBS_FLAG_VETOED;
    }
    let port_obs = PortObservation {
        locality_sig: cand.signal.locality_sig,
        pressure_q15: cand.signal.pressure_q15.min(Q15_UNIT),
        reserved: 0,
        lacuna_code: cand.lacuna.code(),
        policy_tag: cand.signal.policy_tag,
        restrict_mask: cand.signal.restrict_mask,
        conflict_q7: cand.signal.conflict_q7.min(Q7_MAX),
        deficit_q7: cand.signal.deficit_q7.min(Q7_UNIT),
        confidence_q7: cand.signal.confidence_q7.min(Q7_UNIT),
        obs_flags,
        age_epochs: AgeEpochs::ZERO,
    };
    let mut observations = [PortObservation::unobserved(); MAX_PORTS];
    let mut p = 0usize;
    while p < MAX_PORTS {
        if ((active_ports >> p) & 1) != 0 {
            observations[p] = port_obs;
        }
        p += 1;
    }
    // `ObservationSignal` is lane-neutral; supply a uniform base score so `Lv.1` lane selection
    // differentiates strictly via `LaneSpec::priority_q7`, policy/egress guards, and junctions.
    let lane_score = cand.signal.confidence_q7.min(Q7_MAX);
    Ok(KernelInput {
        scope,
        observations,
        load_sample_q15: cand.signal.pressure_q15.min(Q15_UNIT),
        lane_scores_q7: [lane_score; MAX_LANES],
        external_fault: cand.signal.external_fault,
    })
}

fn resolve_target_spaces(
    slots: &[Option<FrontierCandidate>; SHADOW_MAX_BRANCHES],
    target_spaces: &[SpaceId],
) -> Result<[SpaceId; SHADOW_MAX_BRANCHES], ShadowBridgeError> {
    if target_spaces.is_empty() {
        return Err(ShadowBridgeError::TargetSlotCountMismatch);
    }
    let mut out = [SpaceId(0); SHADOW_MAX_BRANCHES];
    let mut active_count = 0usize;
    for (i, slot) in slots.iter().enumerate() {
        if slot.is_none() {
            continue;
        }
        active_count += 1;
        if target_spaces.len() == 1 {
            out[i] = target_spaces[0];
        } else if let Some(&sid) = target_spaces.get(i) {
            out[i] = sid;
        } else {
            return Err(ShadowBridgeError::TargetSlotCountMismatch);
        }
    }
    if active_count == 0 {
        return Err(ShadowBridgeError::EmptyFrontier);
    }
    Ok(out)
}

/// Commits a surviving public-zone [`PublicFrontier`] (`1..=4` candidates) into [`Runtime`] in
/// **strictly one** [`Runtime::step_shadow_public`] CAS turn, packing each candidate's fixed-width
/// `Pathless` [`crate::RouteLineage`] into `ShadowBranchRequest::branch_tag`.
///
/// # Errors
/// Returns [`ShadowBridgeError::EmptyFrontier`] if `frontier` has zero active slots,
/// [`ShadowBridgeError::TargetSlotCountMismatch`] if `target_spaces` does not cover active slots,
/// or [`ShadowBridgeError::Runtime`] if `Runtime::step_shadow_public` fails closed.
pub fn commit_public_frontier(
    runtime: &mut Runtime,
    frontier: &PublicFrontier,
    target_spaces: &[SpaceId],
    telemetry: &dyn AxisTelemetrySource,
    hop_budget: &mut StepBudget,
    now_unix_sec: WallClockSec,
    hook: Option<&mut dyn ExecutorSlotHook>,
) -> Result<PublicShadowTurnOutcome, ShadowBridgeError> {
    let slots = frontier.slots();
    let targets = resolve_target_spaces(slots, target_spaces)?;

    let mut inputs = [KernelInput::empty(); SHADOW_MAX_BRANCHES];
    for (i, slot) in slots.iter().enumerate() {
        if let Some(cand) = slot {
            inputs[i] = candidate_to_kernel_input(cand)?;
        }
    }
    let mut branches: [Option<ShadowBranchRequest<'_>>; SHADOW_MAX_BRANCHES] =
        [None, None, None, None];
    for i in 0..SHADOW_MAX_BRANCHES {
        if let Some(cand) = slots[i].as_ref() {
            branches[i] = Some(ShadowBranchRequest {
                focus_id: targets[i],
                base_input: &inputs[i],
                query_sig: cand.signal.locality_sig,
                cost: cand.effective_cost,
                branch_tag: cand.branch_tag,
                masked: cand.is_masked,
            });
        }
    }
    let req = ShadowStepRequest {
        branches,
        required_mask: frontier.required_mask(),
        telemetry,
        hop_budget,
        now_unix_sec,
    };
    runtime
        .step_shadow_public(req, hook)
        .map_err(ShadowBridgeError::Runtime)
}

/// Commits a surviving confined-zone [`ConfinedFrontier`] (`1..=4` candidates) into [`Runtime`] in
/// **strictly one** [`Runtime::step_shadow_confined`] CAS turn, preserving zero-touch public
/// non-interference (`INV-09`).
///
/// # Errors
/// Returns [`ShadowBridgeError::EmptyFrontier`] if `frontier` has zero active slots,
/// [`ShadowBridgeError::TargetSlotCountMismatch`] if `target_spaces` does not cover active slots,
/// or [`ShadowBridgeError::Runtime`] if `Runtime::step_shadow_confined` fails closed.
pub fn commit_confined_frontier(
    runtime: &mut Runtime,
    frontier: &ConfinedFrontier,
    target_spaces: &[SpaceId],
    telemetry: &dyn AxisTelemetrySource,
    hop_budget: &mut StepBudget,
    now_unix_sec: WallClockSec,
    hook: Option<&mut dyn ExecutorSlotHook>,
) -> Result<ConfinedShadowTurnOutcome, ShadowBridgeError> {
    let slots = frontier.slots();
    let targets = resolve_target_spaces(slots, target_spaces)?;

    let mut inputs = [KernelInput::empty(); SHADOW_MAX_BRANCHES];
    for (i, slot) in slots.iter().enumerate() {
        if let Some(cand) = slot {
            inputs[i] = candidate_to_kernel_input(cand)?;
        }
    }
    let mut branches: [Option<ShadowBranchRequest<'_>>; SHADOW_MAX_BRANCHES] =
        [None, None, None, None];
    for i in 0..SHADOW_MAX_BRANCHES {
        if let Some(cand) = slots[i].as_ref() {
            branches[i] = Some(ShadowBranchRequest {
                focus_id: targets[i],
                base_input: &inputs[i],
                query_sig: cand.signal.locality_sig,
                cost: cand.effective_cost,
                branch_tag: cand.branch_tag,
                masked: cand.is_masked,
            });
        }
    }
    let req = ShadowStepRequest {
        branches,
        required_mask: frontier.required_mask(),
        telemetry,
        hop_budget,
        now_unix_sec,
    };
    runtime
        .step_shadow_confined(req, hook)
        .map_err(ShadowBridgeError::Runtime)
}
