// name: adapters/llm/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Official LLM domain adapter (`liminika-llm`, `#![forbid(unsafe_code)]`, `0` direct external
//! dependencies, `0` `std::fs`, `0` `std::net`, WASM-compatible) riding cleanly above the
//! domain-agnostic LiminiKa core runtime (`substrate/`).
//!
//! Supports a clean two-layer hybrid boundary:
//! - **Surface contour layer ([`contour`])**: `.lmnkc`-free deterministic projection
//!   ([`LlmContourProjector`] -> [`LlmContourDirective`]) suitable for external sidecar runtimes
//!   (e.g., `llama.cpp`) with zero model-weight hooks.
//! - **Deep RoPE steering layer ([`steerer`])**: Clearance-gated [`DeepRopeSteerer`] requiring a
//!   borrowed `Lv.1` `Clearance<Action, JunctionMatchInfo>` witness into `Lv.2`
//!   [`liminika_core::scale_authorized`] over a verified `.lmnkc` [`CalibrationProfile`].
//!
//! # Feature Flags
//! - `runtime` *(enabled by default)*: Enables `runtime_adapter` (`LlmSlotCache`,
//!   `LlmBrokerClient`, single-SSOT `PagedLlmRuntime` over `liminika_runtime::Runtime`) and
//!   re-exports `runtime` and `spec`.
//! - `--no-default-features`: Builds the pure zero-runtime contour, steerer, math, calibration,
//!   confinement, sketcher, packer, pure `R1` wire/HTTP/SSE framing, and 3-stage
//!   `PublicStreamArbiter` / `ConfinedStreamArbiter`
//!   core strictly over `Lv.0 liminika-liminal`, `Lv.1 liminika-kernel`, `Lv.2 liminika-core`,
//!   and `liminika-projection`.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Disposable compiled calibration cache codec (`.lmnkc`) and deterministic calibrate routine.
pub mod calibration;
mod calibration_io;
/// Type-level secret text confinement (`PublicText`, `ConfinedText`, `BoundaryTextItem`, `PackScope`).
pub mod confinement;
/// Pure `.lmnkc`-free contour projection (`LlmContourProjector`, `LlmContourDirective`).
pub mod contour;
/// Grounded corpus routing and Guard anti-phase steering over `Lv.0 -> Lv.2`.
pub mod corpus;
/// Pure I/O-less string-free diagnostic events (`EventSink`, `CoalescingEventRing`) and latency
/// pressure hysteresis filtering (`LatencyPressureFilter`).
pub mod diagnostics;
/// Zero-external-dependency HTTP/1.1 (`Connection: close`) + Chunked + SSE framing engine.
pub mod http;
mod json_event;
/// Zero-DOM RFC 8259 streaming JSON extractor for `/completion` and `/v1/chat/completions`.
pub mod json_stream;
/// End-to-end `Lv.0 -> Lv.1 -> Lv.2 -> adapter` standalone LLM kernel adapter and lightweight
/// text memory.
pub mod kernel_adapter;
/// Pure safe `f32` RoPE geometry, norm-preserving RoPE steering, and RoPE Procrustes helper.
pub mod math;
/// Deterministic budget-bounded context packer with 0-bit secret non-interference.
pub mod packer;
/// Multilingual startup prior probes and script-family stratification over `liminika-projection`.
pub mod pooling;
/// Upper-layer `ExecutorSlotId <-> LlmSlot` lifecycle adapter (`LlmSlotCache`, `LlmBrokerClient`,
/// `PagedLlmRuntime` over single-SSOT `Runtime`) at `0 B` device-memory delta.
#[cfg(feature = "runtime")]
pub mod runtime_adapter;
/// Calibrated multi-scale `Text / Stream Sketcher` with stratified OOD null rejection.
pub mod sketcher;
/// Clearance-gated deep RoPE phase steering (`DeepRopeSteerer`, `SteeredPhaseOutcome`).
pub mod steerer;
/// Model-agnostic 3-stage stream arbiter (`PublicStreamArbiter` / `ConfinedStreamArbiter`) with
/// zero-allocation repetition/deny-guard windows and bounded guard-priority repacking.
pub mod stream_arbiter;
mod stream_arbiter_confined;
mod stream_arbiter_signals;
mod stream_arbiter_windows;
/// Type-safe request boundaries (`PublicCompletionRequest`, `LoopbackConfinedRequest`,
/// `ConfinedWireBody`, `ConfinedOutboundBearerToken`) and RFC 8259 JSON request encoder.
pub mod wire;
mod wire_controls;
/// Pure `R1` zero-secret protocol errors, wire dialects, and numeric loopback target validation.
pub mod wire_error;

pub use liminika_projection as projection;
#[cfg(feature = "runtime")]
pub use liminika_runtime as runtime;
#[cfg(feature = "runtime")]
pub use liminika_spec as spec;

pub use self::calibration::*;
pub use self::confinement::*;
pub use self::contour::*;
pub use self::corpus::*;
pub use self::diagnostics::*;
pub use self::http::*;
pub use self::json_stream::*;
pub use self::kernel_adapter::*;
pub use self::math::*;
pub use self::packer::*;
pub use self::pooling::*;
#[cfg(feature = "runtime")]
pub use self::runtime_adapter::{
    DEFAULT_MAX_QUARANTINED_RESTORE_SLOTS, DEVICE_MEM_DELTA_BYTES, LlmBrokerClient,
    LlmRuntimeError, LlmSlot, LlmSlotCache, LlmSlotStats, MAX_FOCUS_FLOOR_SLOTS,
    MAX_QUARANTINED_RESTORE_SLOTS, MAX_RESTORE_RETRIES, PagedLlmRuntime, PagedLlmSidecarOutcome,
    PagedLlmStepOutcome, PagedLlmTurnOutcome, SidecarTurnInput, SlotMatchConfig,
    sidecar_text_locality_sig,
};
pub use self::sketcher::*;
pub use self::steerer::*;
pub use self::stream_arbiter::*;
pub use self::wire::*;
pub use self::wire_error::*;

/// Ergonomic single-import facade for external LLM applications built over LiminiKa.
///
/// External applications may import `use liminika_llm::prelude::*;` for common runtime and
/// adapter types, or import individual modules (`liminika_llm::contour`, `liminika_llm::steerer`,
/// `liminika_llm::kernel_adapter`, `liminika_llm::runtime`, `liminika_llm::spec`) directly.
pub mod prelude {
    pub use crate::calibration::{
        CalibrationConfig, CalibrationError, CalibrationFingerprint, CalibrationProfile,
        calibrate_from_probes, calibrate_from_probes_with_layer_mask,
    };
    pub use crate::confinement::{
        BoundaryTextItem, ConfinedText, PackScope, PublicText, REDACTED_LABEL, TextSensitivity,
    };
    pub use crate::contour::{LlmContourDirective, LlmContourProjector};
    pub use crate::corpus::{
        CorpusAnchor, CorpusAnchorInput, CorpusQueryOutcome, CorpusRegime, CorpusRole,
        GroundedCorpus,
    };
    pub use crate::diagnostics::{
        CoalescedEvent, CoalescingEventRing, DiagnosticEventCode, EventSink, LatencyPressureConfig,
        LatencyPressureFilter, LatencyPressureSample, SanitizedEvent,
    };
    pub use crate::kernel_adapter::{
        LlmAdapterConfig, LlmKernelAdapter, LlmTurnInput, LlmTurnOutcome, ShortTextEntry,
        ShortTextMemory,
    };
    pub use crate::math::{
        RopeGeometry, RopeLayout, apply_rope_phase_deltas_f32, scaled_vector_phase_deltas_rad,
    };
    pub use crate::packer::{
        BudgetHint, LocalPackAudit, PackCandidate, PackPriority, PackedItemRef,
        PublicPackedContext, ScopedPackOutcome, pack_for_scope, pack_public_context,
        slice_deterministic_chunks, truncate_to_budget,
    };
    pub use crate::pooling::{default_startup_prior_probes, fit_null_envelope_from_probes};
    #[cfg(feature = "runtime")]
    pub use crate::runtime_adapter::{
        DEFAULT_MAX_QUARANTINED_RESTORE_SLOTS, DEVICE_MEM_DELTA_BYTES, LlmBrokerClient,
        LlmRuntimeError, LlmSlot, LlmSlotCache, LlmSlotStats, MAX_FOCUS_FLOOR_SLOTS,
        MAX_QUARANTINED_RESTORE_SLOTS, MAX_RESTORE_RETRIES, PagedLlmRuntime,
        PagedLlmSidecarOutcome, PagedLlmStepOutcome, PagedLlmTurnOutcome, SidecarTurnInput,
        SlotMatchConfig, sidecar_text_locality_sig,
    };
    pub use crate::sketcher::{
        CalibratedSketchIndex, STRATUM_LATIN, STRATUM_NON_ASCII, SketchAnchorRole,
        SketchCalibrationConfig, SketchMatch, SketchQueryOutcome, StreamSketcher, TextSketch,
    };
    pub use crate::steerer::{DeepRopeSteerer, SteeredPhaseOutcome};
    pub use liminika_kernel::StepBudget;
    pub use liminika_liminal::LogicalEpoch;
    pub use liminika_projection::{
        BasePriorProfile, CalibrationSample, GeometricDeviation, NullCalibrationEnvelope,
        SigMatchPolicy, SimHashEncoder, SimHashMode,
    };
    #[cfg(feature = "runtime")]
    pub use liminika_runtime::{
        AbsenceClockMode, AxisId, AxisReading, AxisTelemetryEntry, AxisTelemetrySnapshot,
        AxisTelemetrySource, BrokerClient, BrokerPolicy, BrokerRecencyView, ClientId, DecayUnitSec,
        ExecutorSlotHook, ExecutorSlotId, GraphBlueprint, HoldTicks, IntegrityPolicy, MapFilter,
        MapTelemetrySnapshot, MemorySlotStore, NoopStateStore, ObserverIndex, PageLocator,
        PageManager, PersistenceMode, PulseVisibility, RawSlotStore, ResourceBroker,
        SealedSlotPipeline, SlotHookError, SlotHookErrorKind, SlotKek, SlotKeyRing, SpaceBlueprint,
        SpaceId, SpaceStateStore, StepOutcome, StepRequest, TelemetryScope, TopologyGraph,
        WallClockSec, WarmPoolViewStats, WholeView, compile_lmnk_source_to_graph,
        compile_spec_to_blueprint, default_runtime_bounds, default_runtime_residual,
    };
    #[cfg(feature = "runtime")]
    pub use liminika_spec::{SpecDocument, parse_and_validate_lmnk};
}
