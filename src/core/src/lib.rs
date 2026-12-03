// name: src/core/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic `#![no_std]` data-plane kernels and macro organs (`liminika-core`, `Lv.2`).
//!
//! Depends strictly on `liminika-liminal` (`Lv.0`) and `liminika-kernel` (`Lv.1`) with zero
//! external dependencies, zero floats, zero heap allocations, and `#![deny(unsafe_code)]` (with
//! `unsafe` confined solely to the isolated compile-time AVX2 SIMD leaf `compose/avx2.rs`):
//! - [`invariants`]: Single ledger of irreducible `Lv.2` constants.
//! - [`aligned`]: 64-byte cache-line alignment wrapper [`Aligned64`].
//! - [`crc32`]: Pure integrity-only 16 KB Slice-by-16 IEEE 802.3 CRC32 (separated from locality).
//! - [`compose`]: Non-saturating 16x64 signed Q0.7/Q0.15 vector composer and direct
//!   `KernelDecision` bridge (`compose_from_decision`).
//! - [`container`]: Fail-closed 64B-aligned generic binary container codec.
//! - [`trace_bank`]: Long-term consumptive decay memory organ [`TraceBank`].
//! - [`bound_bank`]: Multi-axis turn-cadence physical bound organ [`BoundBank`].
//! - [`horizon_map`]: Cross-turn unresolved seam discovery organ [`HorizonMap`].

#![no_std]
#![deny(unsafe_code)]
#![deny(missing_docs)]

/// 64-byte cache-line alignment wrapper.
pub mod aligned;
/// Multi-axis turn-cadence physical resource bound organ.
pub mod bound_bank;
/// Non-saturating 16x64 signed Q0.7/Q0.15 vector composer and `KernelDecision` bridge.
pub mod compose;
/// Fail-closed 64B-aligned generic binary container codec.
pub mod container;
/// Integrity-only IEEE 802.3 CRC32 verification.
pub mod crc32;
/// Pure mathematical 16 KB Slice-by-16 CRC32 lookup table (zero executable functions).
mod crc32_lut;
/// Cross-turn unresolved `Predicted` seam discovery organ.
pub mod horizon_map;
/// Single ledger of irreducible `Lv.2` mathematical, structural, and framing invariants.
pub mod invariants;
/// Long-term consumptive decay memory organ.
pub mod trace_bank;

pub use self::aligned::*;
pub use self::bound_bank::*;
pub use self::compose::*;
pub use self::container::*;
pub use self::crc32::*;
pub use self::horizon_map::*;
pub use self::invariants::*;
pub use self::trace_bank::*;
