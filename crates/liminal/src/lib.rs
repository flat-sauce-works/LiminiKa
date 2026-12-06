// name: crates/liminal/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic `#![no_std]` boundary axiom layer (`liminika-liminal`, `Lv.0`).
//!
//! Zero allocation, zero dependency, zero float, zero `unsafe`. Built from four axioms plus the
//! common wire types shared upward by `liminika-kernel`:
//! - [`invariants`]: Single ledger of bit-width, fixed-point, wire-layout, and safety invariants,
//!   including the atomic brick nesting `16 B -> 64 B -> 256 B -> 1 KiB -> 4 KiB`.
//! - [`axiom`]: [`Polarity`] (`Actual` / `Predicted`), four-state [`Lacuna`], pre-contact
//!   [`Indivisible`], and graded [`Clearance`] (`Observed` <= `Action` <= `Commit`).
//! - [`policy`]: 8-bit [`PolicyTag`], clause tables, and the upward-restriction contract.
//! - [`scope`]: Directed [`ScopeFrame`] (8 B) and 16-byte [`PortObservation`] (`locality_sig`).
//! - [`pulse`]: Unified 64-byte [`BoundaryPulse`] frame.
//! - [`epoch`]: Clockless logical epoch ([`LogicalEpoch`], [`EpochLow16`]) and saturating age
//!   ([`AgeEpochs`]).

#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Cut polarity, four-state `Lacuna`, pre-contact `Indivisible`, and graded `Clearance`.
pub mod axiom;
/// Clockless zero-overhead logical epoch and saturating age primitives.
pub mod epoch;
/// Single ledger of irreducible mathematical, structural, and safety invariants.
pub mod invariants;
/// Policy tags, clause tables, and the monotonic upward-restriction contract.
pub mod policy;
/// Unified 64-byte `BoundaryPulse` frame.
pub mod pulse;
/// Directed scope coordinates and compact 16-byte port observations.
pub mod scope;

pub use self::axiom::*;
pub use self::epoch::*;
pub use self::invariants::*;
pub use self::policy::*;
pub use self::pulse::*;
pub use self::scope::*;
