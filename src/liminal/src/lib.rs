// name: src/liminal/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic `#![no_std]` boundary axiom kernel (`liminika-liminal`).
//!
//! Provides the zero-allocation, zero-dependency Level 0 primitives shared by `liminika-core`:
//! - [`axiom`]: Two-axis `Cuttable` x `Definite` scope typestate algebra (`Scoped<O, T>`,
//!   `Indivisible<C, T>` over `Unmarked` / `Active` / `Grounded`) and orthogonal 4-state
//!   observation gap readings (`Lacuna`).
//! - [`bitcut`]: Branchless 8-, 16-, 32-, and 64-bit atomic set-partition utilities (`BitCut<T>`).
//! - [`composite`]: 128-byte flat composite-space topology descriptor (`LiminalSpaceMap`),
//!   monotonic 5-bit restriction algebra, and domain-typed CRC32 digest wrappers.
//! - [`constants`]: ABI version/capability constants, status codes (`LmnkStatus`), Q7 fixed-point
//!   scales, domain-agnostic threshold masks, and `2 Primitives x 3 Drivers` attribution tags.
//! - [`partition`]: 16-byte 8-granule 4-state `LacunaPartition8` and `EpistemicRegime`.
//! - [`policy`]: 3-bit `DriverCaps`, 8-bit `PolicyTag`, and branchless 16-bit/8-bit TCAM
//!   policy clauses (`PolicyClause`, `TagClause`, `PolicyEvalReport`).
//! - [`pulse`]: Unified 64-byte `BoundaryPulse` POD, upward taint propagation, external aperture
//!   projection, and `axiom::cut` bridge transitions.
//! - [`scope`]: Dynamic directed `ScopeFrame` (8 B), compact `PortObservation` (16 B) with
//!   conservative cross-space pulse folding, and 4x4 `WorkloadMatrix` (2 B).
//! - [`select`]: Branchless primitive selectors shared upward.
//! - [`threshold`]: $4p(1-p)$ sensitivity gates and 32-byte `LiminalThresholdState`.

#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Boundary axiom kernel (`cut` and `lacuna`).
pub mod axiom;
/// Branchless 8-, 16-, 32-, and 64-bit atomic bit-partition utilities.
pub mod bitcut;
/// Flat composite-space descriptors, monotonic restriction algebra, and domain digests.
pub mod composite;
/// Domain-agnostic ABI constants, status codes, Q7 scales, threshold masks, and attribution tags.
pub mod constants;
/// `EpistemicRegime` and branchless 16-byte 8-granule `LacunaPartition8`.
pub mod partition;
/// Branchless 3-bit driver capabilities, 8-bit member policy tags, and TCAM policy clauses.
pub mod policy;
/// Unified 64-byte `BoundaryPulse`, taint propagation, and axiom bridge transitions.
pub mod pulse;
/// Dynamic directed scope coordinates, compact 16-byte port observations, and 4x4 workload matrix.
pub mod scope;
/// Constant-time branchless primitive selectors.
pub mod select;
/// $4p(1-p)$ threshold sensitivity functions and `LiminalThresholdState`.
pub mod threshold;

pub use self::axiom::*;
pub use self::bitcut::*;
pub use self::composite::*;
pub use self::constants::*;
pub use self::partition::*;
pub use self::policy::*;
pub use self::pulse::*;
pub use self::scope::*;
pub use self::select::*;
pub use self::threshold::*;

const _: () = {
    assert!(NUM_STIGMERGIC_GRANULES == 8);
    assert!(NUM_LIMINAL_THRESHOLD_CHANNELS == 8);
    assert!(core::mem::size_of::<LiminalThresholdState>() == 32);
    assert!(core::mem::size_of::<LacunaPartition8>() == 16);
    assert!(core::mem::size_of::<LiminalSpaceMap>() == 128);
    assert!(core::mem::size_of::<BoundaryPulse>() == 64);
    assert!(core::mem::size_of::<DriverCaps>() == 1);
    assert!(core::mem::size_of::<PolicyTag>() == 1);
    assert!(core::mem::size_of::<PolicyClause>() == 4);
    assert!(core::mem::size_of::<TagClause>() == 2);
    assert!(core::mem::size_of::<PolicyEvalReport>() == 8);
    assert!(core::mem::size_of::<ScopeFrame>() == 8);
    assert!(core::mem::size_of::<PortObservation>() == 16);
    assert!(core::mem::size_of::<WorkloadMatrix>() == 2);
};
