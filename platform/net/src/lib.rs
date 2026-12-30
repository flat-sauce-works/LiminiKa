// name: platform/net/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Frozen physical loopback-only network capability layer (`liminika-platform-net`, `Rank 2`).
//!
//! Confines numeric loopback endpoint validation (`127.0.0.0/8` / `[::1]`), physical
//! `std::net::TcpStream` connections, and zero-dependency `TcpLoopbackListener` servers into one
//! zero-dependency crate strictly over `R1 liminika-codec`:
//! - `0` external dependencies.
//! - `0` `std::fs`, `0` `std::process`, `0` `std::env`.
//! - `0` `Rank 0` imports (`Law R2 = 0`).
//! - `0` domain or application-protocol vocabulary (pure byte-stream loopback realization).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Strict numeric loopback-only endpoint validator (`127.0.0.0/8` / `[::1]`, non-zero port).
pub mod endpoint;
/// Physical loopback TCP stream, deadline reader, and monotonic stopwatch (`std::net` confined).
pub mod transport;

pub use self::endpoint::*;
pub use self::transport::*;
