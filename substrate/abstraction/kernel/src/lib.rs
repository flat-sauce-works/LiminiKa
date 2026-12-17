// name: substrate/abstraction/kernel/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-path domain-agnostic `#![no_std]` boundary arbitration kernel (`liminika-kernel`, `Lv.1`).
//!
//! Depends exclusively on `liminika-liminal` (`Lv.0`) with zero external crates, zero floats,
//! zero heap allocations, and `#![forbid(unsafe_code)]`:
//! - [`invariants`]: Single ledger of irreducible kernel capacities and safety invariants.
//! - [`topology`]: Flat 16-port / 8-lane [`SpaceTopology`], type-level [`ValidatedTopology`] /
//!   [`ValidatedTopologyRef`], and minimal [`ResidualPolicy`].
//! - [`bound`]: Two-clock separation of turn-cadence [`ResourceBound`] vs chain-cadence [`StepBudget`].
//! - [`trace`]: Energy-conserving [`EnergyTrace`] and half-life [`attenuate_by_age`].
//! - [`contact`]: Parameter-free [`ContactLens`] ephemeral channel projection over
//!   [`UnclassifiedInput`].
//! - [`junction`]: 3-mode junction resolution (`VerifiedLink` / `ProvisionalLink` / `SyntheticPair`)
//!   and clearances.
//! - [`lane_select`]: Single-lane safe routing with 3-Way Turn-Taint TCAM and egress confinement.
//! - [`step`]: Single-path [`step_kernel`] / [`step_kernel_validated`] pipeline with O(1) nominal
//!   early return.

#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Two-clock finiteness: turn-cadence `ResourceBound` and chain-cadence `StepBudget`.
pub mod bound;
/// Parameter-free ephemeral channel projection (`ContactLens` over `UnclassifiedInput`).
pub mod contact;
/// Single ledger of irreducible kernel invariants.
pub mod invariants;
/// Three-mode dynamic junction resolution (`VerifiedLink`, `ProvisionalLink`, `SyntheticPair`).
pub mod junction;
/// Single-lane safe routing, 3-Way Turn-Taint TCAM, and egress confinement.
pub mod lane_select;
/// Single-path `step_kernel` arbitration pipeline.
pub mod step;
/// Flat 16-port / 8-lane spatial topology and minimal residual policy.
pub mod topology;
/// Consumptive `EnergyTrace` and integer half-life attenuation.
pub mod trace;

pub use self::bound::*;
pub use self::contact::*;
pub use self::invariants::*;
pub use self::junction::*;
pub use self::lane_select::*;
pub use self::step::*;
pub use self::topology::*;
pub use self::trace::*;
