// name: src/adapter/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain adapter layer (`liminika-adapter`, `Lv.3`) connecting external modalities to the pure
//! `#![no_std]` `Lv.0 liminal -> Lv.1 kernel -> Lv.2 core` stack with zero external dependencies
//! and `#![forbid(unsafe_code)]`.
//!
//! All domain-specific floating-point math, OOD tare calibration, 4x8-bit Rademacher SimHash
//! encoding, and RoPE actuation live strictly here—keeping `Lv.0`–`Lv.2` 100% domain-agnostic.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Pure-Rust LLM grounding, OOD null calibration, Rademacher SimHash, and RoPE steering adapter.
pub mod llm;
