// name: src/core/src/drivers/ego/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Ego driver axis (`Ego`): domain-agnostic composite-space symmetry breaking and anti-mean
//! center repulsion over [`crate::liminal::LiminalSpaceMap`] and [`crate::liminal::BoundaryPulse`].

#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::missing_safety_doc)]
#![warn(clippy::missing_errors_doc)]

pub mod symmetry;

pub use self::symmetry::*;
