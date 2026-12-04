// name: src/cli/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thin `v0.7.0` CLI dispatcher and upper-layer runtime bridge (`liminika-cli`,
//! `#![forbid(unsafe_code)]`, `0` direct external dependencies).
//!
//! This crate is the sole composition layer permitted to bind the mutually orthogonal
//! `liminika-host` (domain-agnostic topology, `.lmnkp` packaging, cryptographic integrity, and
//! on-demand [`liminika_host::PageManager`]) and `liminika-adapter` (`.lmnkc` prebake codec,
//! `AlignedRademacher` SimHash, and [`liminika_adapter::llm::LlmKernelBridge`]):
//! - [`commands`]: Zero-external-dependency argument parser and thin command dispatcher
//!   (`check`, `pack`, `verify`, `inspect`, `keygen`).
//! - [`runtime_bridge`]: [`PagedLlmRuntime`] and [`LlmSlotCache`] synchronizing
//!   [`liminika_host::ExecutorSlotId`] page-in/eviction with CPU RAM LRU <-> SSD `.lmnkc`
//!   loading at strictly `0 B` GPU VRAM delta per space.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Command-line argument parser and thin subcommand dispatcher (`check`, `pack`, `verify`,
/// `inspect`, `keygen`).
pub mod commands;

/// Upper-layer `ExecutorSlotId <-> LlmSlot` lifecycle bridge (CPU RAM LRU <-> SSD `.lmnkc`,
/// `0 B` GPU VRAM growth).
pub mod runtime_bridge;

pub use self::commands::{CliCommand, CliError, execute_command, parse_cli_args, run_cli_args};
pub use self::runtime_bridge::{
    GPU_VRAM_DELTA_BYTES, LlmBrokerDomain, LlmSlot, LlmSlotCache, LlmSlotStats,
    MAX_FOCUS_FLOOR_SLOTS, PagedLlmRuntime, PagedLlmStepOutcome, RuntimeBridgeError,
};
