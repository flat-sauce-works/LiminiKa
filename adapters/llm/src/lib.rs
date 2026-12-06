// name: adapters/llm/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Official LLM domain adapter (`liminika-llm`, `#![forbid(unsafe_code)]`, `0` direct external
//! dependencies) riding cleanly above the domain-agnostic LiminiKa core runtime (`crates/`).
//!
//! All LLM-specific floating-point math, OOD null calibration, 4x8-bit Rademacher SimHash
//! encoding, `.lmnkc` prebake codec, and norm-preserving RoPE steering live here—leaving
//! `crates/` 100% domain-agnostic with `0` lines of LLM code.
//!
//! # Feature Flags
//! - `runtime` *(enabled by default)*: Enables the `runtime_bridge` module (`LlmSlotCache`,
//!   `LlmBrokerDomain`, `PagedLlmRuntime`) and re-exports `host`, `store`, and `spec`.
//! - `--no-default-features`: Builds the pure zero-host, zero-store math/prebake/bridge core
//!   strictly over `Lv.0 liminika-liminal`, `Lv.1 liminika-kernel`, and `Lv.2 liminika-core`.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// End-to-end `Lv.0 -> Lv.1 -> Lv.2 -> adapter` LLM bridge and lightweight text memory.
pub mod bridge;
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
/// `PagedLlmRuntime`) synchronizing CPU RAM LRU <-> SSD `.lmnkc` at `0 B` GPU VRAM delta.
#[cfg(feature = "runtime")]
pub mod runtime_bridge;
/// Deterministic 4x8-bit Rademacher SimHash encoder for `PortObservation::locality_sig`.
pub mod simhash;

#[cfg(feature = "runtime")]
pub use liminika_host as host;
#[cfg(feature = "runtime")]
pub use liminika_spec as spec;
#[cfg(feature = "runtime")]
pub use liminika_store as store;

pub use self::bridge::*;
pub use self::corpus::*;
pub use self::math::*;
pub use self::model_adapter::*;
pub use self::pooling::*;
pub use self::prebake::*;
#[cfg(feature = "runtime")]
pub use self::runtime_bridge::{
    GPU_VRAM_DELTA_BYTES, LlmBrokerDomain, LlmSlot, LlmSlotCache, LlmSlotStats,
    MAX_FOCUS_FLOOR_SLOTS, PagedLlmRuntime, PagedLlmStepOutcome, RuntimeBridgeError,
};
pub use self::simhash::*;

/// Ergonomic single-import facade for external LLM applications built over LiminiKa.
///
/// External applications may import `use liminika_llm::prelude::*;` for common runtime and
/// adapter types, or import individual modules (`liminika_llm::bridge`, `liminika_llm::host`,
/// `liminika_llm::store`, `liminika_llm::spec`) directly.
pub mod prelude {
    pub use crate::bridge::{
        LlmBridgeConfig, LlmKernelBridge, LlmTurnInput, LlmTurnOutcome, ShortTextEntry,
        ShortTextMemory,
    };
    pub use crate::corpus::{
        CorpusAnchor, CorpusAnchorInput, CorpusQueryOutcome, CorpusRegime, CorpusRole,
        GroundedCorpus,
    };
    pub use crate::math::{
        RopeGeometry, RopeLayout, apply_rope_phase_deltas_f32, composed_vector_phase_deltas_rad,
    };
    pub use crate::pooling::{
        BasePriorProfile, NullCalibrationEnvelope, default_startup_prior_probes,
    };
    pub use crate::prebake::{
        BakeConfig, PrebakeArtifact, PrebakeError, PrebakeFingerprint, bake_from_probes,
    };
    #[cfg(feature = "runtime")]
    pub use crate::runtime_bridge::{
        GPU_VRAM_DELTA_BYTES, LlmBrokerDomain, LlmSlot, LlmSlotCache, LlmSlotStats,
        MAX_FOCUS_FLOOR_SLOTS, PagedLlmRuntime, PagedLlmStepOutcome, RuntimeBridgeError,
    };
    pub use crate::simhash::{SigMatchPolicy, SimHashEncoder, SimHashMode};
    #[cfg(feature = "runtime")]
    pub use liminika_host::{
        AtlasBlueprint, AxisId, AxisReading, BrokerDomain, BrokerPolicy, DomainId,
        EvaporationUnitSec, ExecutorSlotHook, ExecutorSlotId, HoldTicks, HostTelemetrySource,
        NoopStateStore, ObserverIndex, PageLocator, PageManager, PagedStepRequest, PersistenceMode,
        ResourceBroker, SlotHookError, SlotHookErrorKind, SpaceBlueprint, SpaceId, SpaceStateStore,
        TopologyAtlas, WallClockSec,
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
