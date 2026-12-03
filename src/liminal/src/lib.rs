// name: src/liminal/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic `#![no_std]` boundary axiom layer (`liminika-liminal`, `Lv.0`).
//!
//! Provides zero-allocation, zero-dependency, zero-float boundary primitives shared upward by
//! `liminika-kernel`:
//! - [`invariants`]: Single ledger of irreducible bit-width, fixed-point, and safety invariants.
//! - [`axiom`]: Two-axis `Cuttable` x `Definite` algebra, `Actual` / `Predicted` polarity markers,
//!   type-level separation of [`Observed`], [`ActionPermit`], and [`GroundPermit`], and pure
//!   integer 4-state [`Lacuna`].
//! - [`bitcut`]: Branchless 8-, 16-, 32-, and 64-bit atomic set-partition utilities.
//! - [`policy`]: 8-bit [`PolicyTag`], 5-bit monotonic [`TaintRestrict`], and branchless TCAM
//!   policy clauses (`PolicyClause`, `TagClause`, `PolicyEvalReport`).
//! - [`partition`]: 16-byte 8-granule 4-state [`LacunaPartition8`] and [`EpistemicRegime`].
//! - [`scope`]: Dynamic directed [`ScopeFrame`] (8 B), compact [`PortObservation`] (16 B, carrying
//!   `locality_sig: u32` strictly separated from integrity digests), and 4x4 [`WorkloadMatrix`].
//! - [`pulse`]: Unified 64-byte [`BoundaryPulse`] cache-line POD.
//! - [`select`]: Constant-time branchless primitive selectors.

#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Boundary axiom kernel (`cut` and `lacuna`).
pub mod axiom;
/// Branchless 8-, 16-, 32-, and 64-bit atomic bit-partition utilities.
pub mod bitcut;
/// Single ledger of irreducible mathematical, structural, and safety invariants.
pub mod invariants;
/// `EpistemicRegime` and branchless 16-byte 8-granule `LacunaPartition8`.
pub mod partition;
/// 8-bit member policy tags, 5-bit monotonic taint restrictions, and branchless TCAM clauses.
pub mod policy;
/// Unified 64-byte `BoundaryPulse` cache-line POD.
pub mod pulse;
/// Dynamic directed scope coordinates, compact 16-byte port observations, and 4x4 workload matrix.
pub mod scope;
/// Constant-time branchless primitive selectors.
pub mod select;

pub use self::axiom::*;
pub use self::bitcut::*;
pub use self::invariants::*;
pub use self::partition::*;
pub use self::policy::*;
pub use self::pulse::*;
pub use self::scope::*;
pub use self::select::*;
