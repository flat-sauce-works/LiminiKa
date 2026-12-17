// name: substrate/interpretation/runtime/src/telemetry.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic host physical telemetry source trait ([`HostTelemetrySource`]) feeding
//! `Lv.2` [`liminika_core::BoundBank`] axes without coupling to any specific hardware backend.

/// Number of default turn-cadence physical bound axes tracked by `liminika-runtime` (`2`, e.g.,
/// memory/capacity utilization and latency/compute utilization).
pub const HOST_BOUND_AXES: usize = 2;

/// Supplies normalized Q0.15 (`0..=32768`) host load samples and an optional external fault flag.
pub trait HostTelemetrySource {
    /// Returns live Q0.15 load samples across [`HOST_BOUND_AXES`] physical telemetry axes.
    fn sample_q15(&self) -> [u16; HOST_BOUND_AXES];

    /// Returns per-axis external fault latches (`false` when healthy).
    fn faults(&self) -> [bool; HOST_BOUND_AXES] {
        [false; HOST_BOUND_AXES]
    }
}

/// Deterministic constant telemetry source for headless operation and integration testing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticTelemetrySource {
    /// Fixed Q0.15 load readings across [`HOST_BOUND_AXES`].
    pub loads_q15: [u16; HOST_BOUND_AXES],
    /// Fixed external fault flags across [`HOST_BOUND_AXES`].
    pub fault_flags: [bool; HOST_BOUND_AXES],
}

impl StaticTelemetrySource {
    /// Creates a healthy [`StaticTelemetrySource`] with fixed Q0.15 loads.
    #[must_use]
    pub const fn new(loads_q15: [u16; HOST_BOUND_AXES]) -> Self {
        Self {
            loads_q15,
            fault_flags: [false; HOST_BOUND_AXES],
        }
    }

    /// Creates a [`StaticTelemetrySource`] with explicit fault flags.
    #[must_use]
    pub const fn with_faults(
        loads_q15: [u16; HOST_BOUND_AXES],
        fault_flags: [bool; HOST_BOUND_AXES],
    ) -> Self {
        Self {
            loads_q15,
            fault_flags,
        }
    }
}

impl HostTelemetrySource for StaticTelemetrySource {
    fn sample_q15(&self) -> [u16; HOST_BOUND_AXES] {
        self.loads_q15
    }

    fn faults(&self) -> [bool; HOST_BOUND_AXES] {
        self.fault_flags
    }
}
