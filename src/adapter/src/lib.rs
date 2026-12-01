// name: src/adapter/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Model connection, RoPE geometry mapping, and composite orchestration adapter over
//! [`liminika_core`].
//!
//! Organized into three strictly unidirectional tiers (`host -> llm -> composite`):
//! - [`host`]: Domain-agnostic host substrate (zero LLM vocabulary).
//! - [`llm`]: Language-model steering, pooling, corpus recall, and recall strata.
//! - [`composite`]: Top-level turn orchestration, timeline persistence, and trajectory critique.

pub mod composite;
pub mod host;
pub mod llm;

pub use composite::*;
pub use host::*;
pub use liminika_core::drivers::{
    AnonymousComputePool, ComputeDispatchMask, ComputePoolConfig, ComputePressureRegime,
    DistortionDelta, DistortionTension, DistortionTensionStateCode, EGO_SYMMETRY_FLAG_ENABLED,
    EGO_SYMMETRY_FLAG_IGNORE_STRUCTURAL_PRIOR, EgoDifferentialNet, EgoIntentAxes,
    EgoSymmetryConfig, EnvelopeBounds, HOST_IMMUTABLE_PINNED_COMPUTE_MASK,
    SPINE_BYPASS_VETO_GUARD_ACTIVE, SPINE_BYPASS_VETO_KNOWN_MASK, SPINE_BYPASS_VETO_NONE,
    SPINE_BYPASS_VETO_PINNED_LOCK, SPINE_BYPASS_VETO_REPULSION_ACTIVE,
    SPINE_CONTROL_FLAG_PRE_BYPASS_ENABLED, SPINE_CONTROL_FLAG_PREV_RESIDENCY_VALID,
    SPINE_CONTROL_FLAG_PREV_WAS_ABSTRACT, SPINE_CONTROL_FLAG_TRANSIENT_GUARD_RELAXED,
    SPINE_CONTROL_FLAG_TURN_GUARD_ACTIVE, SPINE_CONTROL_KNOWN_FLAGS,
    SPINE_DECODE_INPUT_FLAG_GREEDY_SAMPLING, SPINE_DECODE_INPUT_FLAG_PRE_BYPASS_ENABLED,
    SPINE_DECODE_INPUT_FLAG_REPULSION_ACTIVE, SPINE_MIN_DYNAMIC_OBSERVE_STRIDE,
    SPINE_SENTINEL_AUTO_U8, SPINE_STEP_EVENT_BOUNDARY_CHURN, SPINE_STEP_EVENT_GUARD_REESCALATED,
    SPINE_STEP_EVENT_INSTABILITY_RECOVERY, SPINE_STEP_EVENT_LOGITS_OBSERVE_SKIPPED,
    SPINE_STEP_EVENT_NONE, SPINE_STEP_EVENT_TRANSIENT_GUARD_RELAXED, SpineDecodeInput,
    SpineDecodeSignal, SpineLogitsObserveMode, SpineStepPlan, SystemPressureReading,
    SystemSpineState, TokenBypassObservation,
};
pub use liminika_core::liminal::{
    AttributionTag, BoundaryPulse, CUT_ORIGIN_FROM_BOUNDARY, CUT_ORIGIN_FROM_DELTA,
    CUT_PHASE_ACTIVE, CUT_PHASE_GROUNDED, CUT_REGION_EXTERIOR, CUT_REGION_UNMARKED, DriverKind,
    Lacuna, LacunaPartition8, LiminalSpaceMap, MAX_COMPOSITE_SPACES,
    PULSE_FLAG_CONFLICT_UNRESOLVED, PULSE_FLAG_ENVELOPE_CLIPPED, PULSE_FLAG_EXCESS_VETO,
    PULSE_FLAG_EXTERIOR_ALERT, PULSE_FLAG_FAULT, PULSE_FLAG_INTERVENED, PULSE_FLAG_OBSERVED,
    PrimitiveKind, RESTRICT_EPHEMERAL, RESTRICT_IMMUTABLE, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
    RESTRICT_PINNED, SCOPE_REGION_EXTERIOR, SCOPE_REGION_INTERIOR, SCOPE_REGION_SELF_REF,
    evaluate_lacuna_partition_branchless, unpack_cut_origin, unpack_cut_phase, unpack_cut_region,
};
pub use liminika_core::runtime::CompositeStepInput;
pub use liminika_core::stigmergy::{
    CorePrimitiveState, WorkbenchLanePlacement, WorkbenchPreset, WorkbenchSlotSpec,
};
pub use llm::*;

#[cfg(test)]
mod tests;
