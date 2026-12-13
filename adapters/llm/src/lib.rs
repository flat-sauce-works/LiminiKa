// name: adapters/llm/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Official LLM domain adapter (`liminika-llm`, `#![forbid(unsafe_code)]`, `0` direct external
//! dependencies) riding cleanly above the domain-agnostic LiminiKa core runtime (`crates/`).
//!
//! Supports a clean two-layer hybrid boundary:
//! - **Surface contour layer ([`contour`])**: `.lmnkc`-free deterministic projection
//!   ([`LlmContourProjector`] -> [`LlmContourDirective`]) suitable for external sidecar runtimes
//!   (e.g., `llama.cpp`) with zero model-weight hooks.
//! - **Deep RoPE steering layer ([`steerer`])**: Clearance-gated [`DeepRopeSteerer`] requiring a
//!   borrowed `Lv.1` `Clearance<Action, SeamMatchInfo>` witness into `Lv.2`
//!   [`liminika_core::compose_authorized`] over a verified `.lmnkc` [`PrebakeArtifact`].
//!
//! # Feature Flags
//! - `runtime` *(enabled by default)*: Enables `runtime_bridge` (`LlmSlotCache`,
//!   `LlmBrokerDomain`, single-SSOT `PagedLlmRuntime` over `liminika_host::DomainRuntime`) and
//!   re-exports `host`, `store`, and `spec`.
//! - `--no-default-features`: Builds the pure zero-host, zero-store contour/steerer/math/prebake
//!   core strictly over `Lv.0 liminika-liminal`, `Lv.1 liminika-kernel`, and `Lv.2 liminika-core`.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// End-to-end `Lv.0 -> Lv.1 -> Lv.2 -> adapter` standalone LLM bridge and lightweight text memory.
pub mod bridge;
/// Pure `.lmnkc`-free contour projection (`LlmContourProjector`, `LlmContourDirective`).
pub mod contour;
/// Grounded corpus routing and Guard anti-phase steering over `Lv.0 -> Lv.2`.
pub mod corpus;
/// Pure safe `f32` geometry, Procrustes phase deltas, and norm-preserving RoPE steering.
pub mod math;
/// Model-side deterministic CKA layer selection.
pub mod model_adapter;
/// Neutral base-prior centering and robust OOD null-calibration envelopes.
pub mod pooling;
/// Disposable compiled calibration cache codec (`.lmnkc`) and deterministic bake routine.
pub mod prebake;
/// Upper-layer `ExecutorSlotId <-> LlmSlot` lifecycle bridge (`LlmSlotCache`, `LlmBrokerDomain`,
/// `PagedLlmRuntime` over single-SSOT `DomainRuntime`) at `0 B` GPU VRAM delta.
#[cfg(feature = "runtime")]
pub mod runtime_bridge;
/// Deterministic 4x8-bit Rademacher SimHash encoder for `PortObservation::locality_sig`.
pub mod simhash;
/// Clearance-gated deep RoPE phase steering (`DeepRopeSteerer`, `SteeredPhaseOutcome`).
pub mod steerer;

#[cfg(feature = "runtime")]
pub use liminika_host as host;
pub use liminika_projection as projection;
#[cfg(feature = "runtime")]
pub use liminika_spec as spec;
#[cfg(feature = "runtime")]
pub use liminika_store as store;

pub use self::bridge::*;
pub use self::contour::*;
pub use self::corpus::*;
pub use self::math::*;
pub use self::model_adapter::*;
pub use self::pooling::*;
pub use self::prebake::*;
#[cfg(feature = "runtime")]
pub use self::runtime_bridge::{
    DEFAULT_MAX_QUARANTINED_RESTORE_SLOTS, GPU_VRAM_DELTA_BYTES, LlmBrokerDomain, LlmSlot,
    LlmSlotCache, LlmSlotStats, MAX_FOCUS_FLOOR_SLOTS, MAX_QUARANTINED_RESTORE_SLOTS,
    MAX_RESTORE_RETRIES, PagedLlmRuntime, PagedLlmSidecarOutcome, PagedLlmStepOutcome,
    PagedLlmTurnOutcome, RuntimeBridgeError, SidecarTurnInput, SlotMatchConfig,
    sidecar_text_locality_sig,
};
pub use self::simhash::*;
pub use self::steerer::*;

/// Ergonomic single-import facade for external LLM applications built over LiminiKa.
///
/// External applications may import `use liminika_llm::prelude::*;` for common runtime and
/// adapter types, or import individual modules (`liminika_llm::contour`, `liminika_llm::steerer`,
/// `liminika_llm::bridge`, `liminika_llm::host`, `liminika_llm::store`, `liminika_llm::spec`)
/// directly.
pub mod prelude {
    pub use crate::bridge::{
        LlmBridgeConfig, LlmKernelBridge, LlmTurnInput, LlmTurnOutcome, ShortTextEntry,
        ShortTextMemory,
    };
    pub use crate::contour::{LlmContourDirective, LlmContourProjector};
    pub use crate::corpus::{
        CorpusAnchor, CorpusAnchorInput, CorpusQueryOutcome, CorpusRegime, CorpusRole,
        GroundedCorpus,
    };
    pub use crate::math::{
        RopeGeometry, RopeLayout, apply_rope_phase_deltas_f32, composed_vector_phase_deltas_rad,
    };
    pub use crate::pooling::{
        BasePriorProfile, CalibrationSample, GeometricDeviation, NullCalibrationEnvelope,
        default_startup_prior_probes, fit_null_envelope_from_probes,
    };
    pub use crate::prebake::{
        BakeConfig, PrebakeArtifact, PrebakeError, PrebakeFingerprint, bake_from_probes,
        bake_from_probes_with_layer_mask,
    };
    #[cfg(feature = "runtime")]
    pub use crate::runtime_bridge::{
        DEFAULT_MAX_QUARANTINED_RESTORE_SLOTS, GPU_VRAM_DELTA_BYTES, LlmBrokerDomain, LlmSlot,
        LlmSlotCache, LlmSlotStats, MAX_FOCUS_FLOOR_SLOTS, MAX_QUARANTINED_RESTORE_SLOTS,
        MAX_RESTORE_RETRIES, PagedLlmRuntime, PagedLlmSidecarOutcome, PagedLlmStepOutcome,
        PagedLlmTurnOutcome, RuntimeBridgeError, SidecarTurnInput, SlotMatchConfig,
        sidecar_text_locality_sig,
    };
    pub use crate::simhash::{SigMatchPolicy, SimHashEncoder, SimHashMode};
    pub use crate::steerer::{DeepRopeSteerer, SteeredPhaseOutcome};
    #[cfg(feature = "runtime")]
    pub use liminika_host::{
        AbsenceClockMode, AtlasBlueprint, AxisId, AxisReading, AxisTelemetryEntry,
        AxisTelemetrySnapshot, BrokerDomain, BrokerPolicy, BrokerRecencyView, DomainId,
        DomainMapFilter, DomainRuntime, DomainRuntimeError, DomainStepOutcome, DomainStepRequest,
        DomainWholeView, EvaporationUnitSec, ExecutorSlotHook, ExecutorSlotId, HoldTicks,
        HostTelemetrySource, MapTelemetrySnapshot, NoopStateStore, ObserverIndex, PageLocator,
        PageManager, PersistenceMode, PulseVisibility, ResourceBroker, SlotHookError,
        SlotHookErrorKind, SpaceBlueprint, SpaceId, SpaceStateStore, TelemetryScope, TopologyAtlas,
        WallClockSec, WarmPoolViewStats,
    };
    pub use liminika_kernel::StepBudget;
    pub use liminika_liminal::LogicalEpoch;
    #[cfg(feature = "runtime")]
    pub use liminika_spec::{SpecDocument, parse_and_validate_lmnk};
    #[cfg(feature = "runtime")]
    pub use liminika_store::{
        IntegrityPolicy, LocalStateStore, compile_lmnk_source_to_atlas, compile_spec_to_blueprint,
        default_host_bounds, default_host_resonance,
    };
}
