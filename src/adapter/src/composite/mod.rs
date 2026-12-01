// name: src/adapter/src/composite/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Tier 3 composite orchestration modules (`turn_orchestrator`, `timeline`, `reflection`) built
//! strictly over [`crate::host`], [`crate::llm`], and [`liminika_core`].

pub mod reflection;
pub mod timeline;
pub mod turn_orchestrator;

pub use reflection::*;
pub use timeline::*;
pub use turn_orchestrator::*;
