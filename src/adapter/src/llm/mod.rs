// name: src/adapter/src/llm/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Tier 2 language-model attachment modules (`model_adapter`, `pooling`, `corpus_recall`,
//! `stratum`) built strictly over [`crate::host`] and [`liminika_core`].

pub mod corpus_recall;
pub mod model_adapter;
pub mod pooling;
pub mod stratum;

pub use corpus_recall::*;
pub use model_adapter::*;
pub use pooling::*;
pub use stratum::*;
