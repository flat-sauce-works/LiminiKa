// name: substrate/abstraction/liminal/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic `#![no_std]` boundary axiom layer (`liminika-liminal`, `Lv.0`).
//!
//! Zero allocation, zero dependency, zero float, zero `unsafe`. Every module forms one linear
//! boundary-control pipeline shared upward by `liminika-kernel`:
//! 1. **Unvalidated input** ([`Unclassified`]): holds raw values while blocking direct reads until
//!    classified.
//! 2. **Boundary classification** ([`Lacuna`], [`TemporalKind`]): separates unobserved inputs,
//!    in-band/out-of-band observations, and faults.
//! 3. **Clockless logical epoch** ([`epoch`]): monotonic [`LogicalEpoch`] and saturating
//!    [`AgeEpochs`] with zero wall-clock dependency.
//! 4. **Policy, scope & graded authority** ([`policy`], [`scope`], [`Clearance`]): 8-bit
//!    [`PolicyTag`], monotonic upward restrictions, directed [`ScopeFrame`], 16-byte
//!    [`PortObservation`], and downward-only [`Clearance`] witnesses (`Observed` <= `Action` <=
//!    `Commit`).
//! 5. **Boundary summary, facets & width-4 framing** ([`pulse`], [`facet`], [`frame`],
//!    [`shadow`]): fixed 64-byte [`BoundaryPulse`] frame, prefix-ordered [`BoundaryFacet`],
//!    `64 B` [`LacunaRuleTable`] / [`Lanes4`], and width-4 zone-typed `Shadow`, backed by the
//!    power-of-four wire-layout hierarchy (`16 B -> 64 B -> 256 B -> 1 KiB -> 4 KiB`) in
//!    [`invariants`].

#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Four-state `Lacuna`, unvalidated `Unclassified`, `TemporalKind`, and graded `Clearance`.
pub mod axiom;
/// Clockless zero-overhead logical epoch and saturating age primitives.
pub mod epoch;
/// Prefix-ordered 1-byte forward-compatible boundary facet taxonomy (`BoundaryFacet`).
pub mod facet;
/// Universal width-4 frame primitives (`Lanes4`, `LacunaRuleTable`, `RejectFilter`,
/// `BoundaryPath`, `PathBound`, and `Pathless`).
pub mod frame;
/// Single ledger of irreducible mathematical, structural, and safety invariants.
pub mod invariants;
/// Policy tags, clause tables, and the monotonic upward-restriction contract.
pub mod policy;
/// Unified 64-byte `BoundaryPulse` frame.
pub mod pulse;
/// Directed scope coordinates and compact 16-byte port observations.
pub mod scope;
/// Strict width-4 zone-typed `Shadow` selector and 256-state `StateMask256` bitset.
pub mod shadow;

pub use self::axiom::*;
pub use self::epoch::*;
pub use self::facet::*;
pub use self::frame::*;
pub use self::invariants::*;
pub use self::policy::*;
pub use self::pulse::*;
pub use self::scope::*;
pub use self::shadow::*;
