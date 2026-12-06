// name: crates/kernel/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-path domain-agnostic `#![no_std]` boundary arbitration kernel (`liminika-kernel`, `Lv.1`).
//!
//! Depends exclusively on `liminika-liminal` (`Lv.0`) with zero external crates, zero floats,
//! zero heap allocations, and `#![forbid(unsafe_code)]`:
//! - [`invariants`]: Single ledger of irreducible kernel capacities and safety invariants.
//! - [`topology`]: Flat 16-port / 8-lane [`SpaceTopology`] and minimal [`ResonancePolicy`].
//! - [`bound`]: Two-clock separation of turn-cadence [`ResourceBound`] vs chain-cadence [`StepBudget`].
//! - [`trace`]: Energy-conserving [`EnergyTrace`] and half-life [`attenuate_by_age`].
//! - [`imprint`]: Parameter-free [`ContactLens`] ephemeral channel projection over
//!   [`UnmarkedResident`].
//! - [`seam`]: 3-mode seam resolution (`VerifiedLink` / `BridgedLink` / `LatentEcho`) and clearances.
//! - [`ensemble`]: Union-safe Top-K lane selection with 3-Way Turn-Taint TCAM and exact Q0.7 sum.
//! - [`step`]: Single-path [`step_kernel`] pipeline with O(1) calm early return.

#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Two-clock finiteness: turn-cadence `ResourceBound` and chain-cadence `StepBudget`.
pub mod bound;
/// Union-safe Top-K lane selection, 3-Way Turn-Taint TCAM, and exact Q0.7 normalization.
pub mod ensemble;
/// Parameter-free ephemeral channel projection (`ContactLens` over `UnmarkedResident`).
pub mod imprint;
/// Single ledger of irreducible kernel invariants.
pub mod invariants;
/// Three-mode dynamic seam resolution (`VerifiedLink`, `BridgedLink`, `LatentEcho`).
pub mod seam;
/// Single-path `step_kernel` arbitration pipeline.
pub mod step;
/// Flat 16-port / 8-lane spatial topology and minimal resonance policy.
pub mod topology;
/// Consumptive `EnergyTrace` and integer half-life attenuation.
pub mod trace;

pub use self::bound::*;
pub use self::ensemble::*;
pub use self::imprint::*;
pub use self::invariants::*;
pub use self::seam::*;
pub use self::step::*;
pub use self::topology::*;
pub use self::trace::*;
