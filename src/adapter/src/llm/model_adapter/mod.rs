// name: src/adapter/src/llm/model_adapter/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Model-agnostic layer selection helpers for `Lv.3 adapter/llm` (`0` external deps, `0` `unsafe`).

/// Layer bitmasks and CKA-based adaptive steering/probe layer selection.
pub mod layer_selection;

pub use self::layer_selection::*;
