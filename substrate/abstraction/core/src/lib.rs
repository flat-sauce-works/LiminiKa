// name: substrate/abstraction/core/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic `#![no_std]` data-plane kernels and fixed-capacity state banks
//! (`liminika-core`, `Lv.2`).
//!
//! Depends strictly on `liminika-liminal` (`Lv.0`) and `liminika-kernel` (`Lv.1`) with zero
//! external dependencies, zero floats, zero heap allocations, and `#![forbid(unsafe_code)]`:
//! - [`invariants`]: Single ledger of irreducible `Lv.2` constants.
//! - [`aligned`]: 64-byte atomic-frame alignment wrapper [`Aligned64`].
//! - [`crc32`]: Pure integrity-only 16 KB Slice-by-16 IEEE 802.3 CRC32 (separated from locality).
//! - [`vector_scale`]: Single-vector 64-element signed Q0.7/Q0.15 headroom scaler and
//!   clearance-gated `KernelDecision` bridge (`scale_authorized`).
//! - [`container`]: Fail-closed 64B-aligned generic binary container codec.
//! - [`crypto_port`]: Zero-dependency `#![no_std]` slice-based verification ports and canonical
//!   `LMNK-V1-*` container transcript feeders.
//! - [`trace_bank`]: Fixed-capacity (16-slot, 256 B) consumptive decay trace bank [`TraceBank`].
//! - [`bound_bank`]: Multi-axis turn-cadence physical bound bank [`BoundBank`].

#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// 64-byte cache-line alignment wrapper.
pub mod aligned;
/// Multi-axis turn-cadence physical resource bound bank.
pub mod bound_bank;
/// Fail-closed 64B-aligned generic binary container codec.
pub mod container;
/// Integrity-only IEEE 802.3 CRC32 verification.
pub mod crc32;
/// Pure mathematical 16 KB Slice-by-16 CRC32 lookup table (zero executable functions).
mod crc32_lut;
/// Zero-dependency `#![no_std]` slice-based verification ports and canonical transcript feeders.
pub mod crypto_port;
/// Single ledger of irreducible `Lv.2` mathematical, structural, and framing invariants.
pub mod invariants;
/// Fixed-capacity (16-slot, 256 B) consumptive decay trace bank.
pub mod trace_bank;
/// Single-vector 64-element signed Q0.7/Q0.15 headroom scaler and `KernelDecision` bridge.
pub mod vector_scale;

pub use self::aligned::*;
pub use self::bound_bank::*;
pub use self::container::*;
pub use self::crc32::*;
pub use self::crypto_port::*;
pub use self::invariants::*;
pub use self::trace_bank::*;
pub use self::vector_scale::*;
