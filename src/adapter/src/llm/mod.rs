// name: src/adapter/src/llm/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-specific LLM adapter module (`Lv.3`, `0` external deps, `0` `unsafe`).
//!
//! Strictly isolated from any future host-monitoring modules (`crate::host` is forbidden here):
//! - [`crate::llm::math`]: Pure safe `f32` vector geometry, 2D Procrustes phase synthesis, and
//!   norm-preserving RoPE steering (`HalfSplit` and `Interleaved`).
//! - [`crate::llm::pooling`]: Neutral startup prior centering ([`crate::llm::BasePriorProfile`])
//!   and robust out-of-sample null calibration ([`crate::llm::NullCalibrationEnvelope`]).
//! - [`crate::llm::model_adapter`]: Deterministic CKA layer selection (`select_layers_by_cka`).
//! - [`crate::llm::simhash`]: Deterministic 4x8-bit Rademacher SimHash (`locality_sig` encoder).
//! - [`crate::llm::v07_bridge`]: End-to-end `Lv.0 -> Lv.1 -> Lv.2 -> Lv.3` single-turn bridge
//!   ([`crate::llm::LlmKernelBridge`]) and lightweight [`crate::llm::ShortTextMemory`].

/// Grounded corpus routing and Guard anti-phase steering over `Lv.0 -> Lv.2`.
pub mod corpus;
/// Pure safe `f32` geometry, Procrustes phase deltas, and norm-preserving RoPE steering.
pub mod math;
/// Model-side deterministic CKA layer selection.
pub mod model_adapter;
/// Neutral base-prior centering and robust OOD null-calibration envelopes.
pub mod pooling;
/// Shader-cache style prebake codec (`.lmnkc`) and deterministic bake routine.
pub mod prebake;
/// Deterministic 4x8-bit Rademacher SimHash encoder for `PortObservation::locality_sig`.
pub mod simhash;
/// End-to-end `Lv.0 -> Lv.1 -> Lv.2 -> Lv.3` LLM bridge and lightweight text memory.
pub mod v07_bridge;

pub use self::corpus::*;
pub use self::math::*;
pub use self::model_adapter::*;
pub use self::pooling::*;
pub use self::prebake::*;
pub use self::simhash::*;
pub use self::v07_bridge::*;
