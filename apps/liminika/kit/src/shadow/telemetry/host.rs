// name: apps/liminika/kit/src/shadow/telemetry/host.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Portable, WASM-compatible (`--no-default-features`) host physical resource telemetry samples,
//! pluggable [`HostTelemetryPort`], and external override composition (`0 unsafe`, `0 float`,
//! `0` direct OS I/O, `0` PII).
//!
//! Preserves `Lacuna::Unobserved` (`None`) on every unobserved axis (never collapsing missing
//! metrics to `0`) and delegates Q0.7 device-memory headroom projection directly to the single
//! SSOT [`derive_device_mem_headroom_q7`].

use liminika_shadow::ShadowSearchError;

use crate::error::KitError;
use crate::shadow::control::{PublicHostAxisSnapshot, derive_device_mem_headroom_q7};

/// Anonymous, pure-integer host system memory sample in MiB (`Copy`, `0` float, `0` PII).
///
/// `total_mib` and `available_mib` are independent `Option<u64>` members so partial observations
/// (such as total-only macOS `sysctl` readings) and fully unobserved hosts (such as zero-`unsafe`
/// Windows without an external override) stay explicit `None` (`Lacuna::Unobserved`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct HostMemorySample {
    /// Total physical host memory in MiB (`Some(v)` strictly when `v > 0`), or `None`.
    pub total_mib: Option<u64>,
    /// Available physical host memory in MiB (`<= total_mib` when both are present), or `None`.
    pub available_mib: Option<u64>,
}

impl HostMemorySample {
    /// Fully unobserved host system memory sample.
    pub const UNOBSERVED: Self = Self {
        total_mib: None,
        available_mib: None,
    };

    /// Constructs and validates a [`HostMemorySample`] fail-closed.
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`] (`InvalidBudget`) when `total_mib == Some(0)` or when both
    /// `total_mib` and `available_mib` are present with `available_mib > total_mib`.
    #[inline]
    pub const fn new(total_mib: Option<u64>, available_mib: Option<u64>) -> Result<Self, KitError> {
        let sample = Self {
            total_mib,
            available_mib,
        };
        if let Err(err) = sample.validate() {
            return Err(err);
        }
        Ok(sample)
    }

    /// Validates member consistency fail-closed (`total_mib != Some(0)` and `available <= total`).
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`] (`InvalidBudget`) on zero total or `available_mib > total_mib`.
    #[inline]
    pub const fn validate(&self) -> Result<(), KitError> {
        if let Some(total) = self.total_mib {
            if total == 0 {
                return Err(KitError::Shadow(ShadowSearchError::InvalidBudget));
            }
            if let Some(avail) = self.available_mib
                && avail > total
            {
                return Err(KitError::Shadow(ShadowSearchError::InvalidBudget));
            }
        }
        Ok(())
    }

    /// Returns a normalized sample, failing closed to [`Self::UNOBSERVED`] on zero total or
    /// `available_mib > total_mib`.
    #[inline]
    #[must_use]
    pub const fn normalize(self) -> Self {
        match self.validate() {
            Ok(()) => self,
            Err(_) => Self::UNOBSERVED,
        }
    }

    /// Returns `true` iff both `total_mib` and `available_mib` are `None`.
    #[inline]
    #[must_use]
    pub const fn is_unobserved(&self) -> bool {
        self.total_mib.is_none() && self.available_mib.is_none()
    }

    /// Derives used host memory in MiB strictly when both `total_mib` and `available_mib` are
    /// valid and observed (`None` otherwise — never collapses partial/unobserved to `0`).
    #[inline]
    #[must_use]
    pub const fn used_mib(&self) -> Option<u64> {
        if let (Some(total), Some(avail)) = (self.total_mib, self.available_mib)
            && total > 0
            && avail <= total
        {
            return Some(total - avail);
        }
        None
    }

    /// Merges non-`None` members of `overrides` over `self` and normalizes fail-closed.
    #[inline]
    #[must_use]
    pub const fn merge_override(self, overrides: Self) -> Self {
        let total_mib = match overrides.total_mib {
            Some(v) => Some(v),
            None => self.total_mib,
        };
        let available_mib = match overrides.available_mib {
            Some(v) => Some(v),
            None => self.available_mib,
        };
        Self {
            total_mib,
            available_mib,
        }
        .normalize()
    }
}

/// Anonymous, pure-integer device memory sample in MiB (`Copy`, `0` float, `0` PII).
///
/// `free_mib` and `total_mib` are independent `Option<u64>` members so hosts without a supported
/// device probe or with partial driver metrics remain `None` (`Lacuna::Unobserved`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct DeviceMemorySample {
    /// Free device memory in MiB (`<= total_mib` when both are present), or `None`.
    pub free_mib: Option<u64>,
    /// Total device memory in MiB (`Some(v)` strictly when `v > 0`), or `None`.
    pub total_mib: Option<u64>,
}

impl DeviceMemorySample {
    /// Fully unobserved device memory sample.
    pub const UNOBSERVED: Self = Self {
        free_mib: None,
        total_mib: None,
    };

    /// Constructs and validates a [`DeviceMemorySample`] fail-closed.
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`] (`InvalidBudget`) when `total_mib == Some(0)` or when both
    /// `free_mib` and `total_mib` are present with `free_mib > total_mib`.
    #[inline]
    pub const fn new(free_mib: Option<u64>, total_mib: Option<u64>) -> Result<Self, KitError> {
        let sample = Self {
            free_mib,
            total_mib,
        };
        if let Err(err) = sample.validate() {
            return Err(err);
        }
        Ok(sample)
    }

    /// Validates member consistency fail-closed (`total_mib != Some(0)` and `free <= total`).
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`] (`InvalidBudget`) on zero total or `free_mib > total_mib`.
    #[inline]
    pub const fn validate(&self) -> Result<(), KitError> {
        if let Some(total) = self.total_mib {
            if total == 0 {
                return Err(KitError::Shadow(ShadowSearchError::InvalidBudget));
            }
            if let Some(free) = self.free_mib
                && free > total
            {
                return Err(KitError::Shadow(ShadowSearchError::InvalidBudget));
            }
        }
        Ok(())
    }

    /// Returns a normalized sample, failing closed to [`Self::UNOBSERVED`] on zero total or
    /// `free_mib > total_mib`.
    #[inline]
    #[must_use]
    pub const fn normalize(self) -> Self {
        match self.validate() {
            Ok(()) => self,
            Err(_) => Self::UNOBSERVED,
        }
    }

    /// Returns `true` iff both `free_mib` and `total_mib` are `None`.
    #[inline]
    #[must_use]
    pub const fn is_unobserved(&self) -> bool {
        self.free_mib.is_none() && self.total_mib.is_none()
    }

    /// Derives used device memory in MiB strictly when both `free_mib` and `total_mib` are valid
    /// and observed (`None` otherwise — never collapses unobserved to `0`).
    #[inline]
    #[must_use]
    pub const fn used_mib(&self) -> Option<u64> {
        if let (Some(free), Some(total)) = (self.free_mib, self.total_mib)
            && total > 0
            && free <= total
        {
            return Some(total - free);
        }
        None
    }

    /// Projects observed `(free_mib, total_mib)` onto Q0.7 headroom (`0..=128`) via the single
    /// SSOT [`derive_device_mem_headroom_q7`], preserving `None` (`Lacuna::Unobserved`) whenever
    /// either axis is unobserved or inconsistent.
    #[inline]
    #[must_use]
    pub const fn headroom_q7(&self) -> Option<u8> {
        if let (Some(free), Some(total)) = (self.free_mib, self.total_mib)
            && total > 0
            && free <= total
        {
            let total_u32 = if total > u32::MAX as u64 {
                u32::MAX
            } else {
                total as u32
            };
            let free_u32 = if free > u32::MAX as u64 {
                u32::MAX
            } else {
                free as u32
            };
            return Some(derive_device_mem_headroom_q7(free_u32, total_u32));
        }
        None
    }

    /// Merges non-`None` members of `overrides` over `self` and normalizes fail-closed.
    #[inline]
    #[must_use]
    pub const fn merge_override(self, overrides: Self) -> Self {
        let free_mib = match overrides.free_mib {
            Some(v) => Some(v),
            None => self.free_mib,
        };
        let total_mib = match overrides.total_mib {
            Some(v) => Some(v),
            None => self.total_mib,
        };
        Self {
            free_mib,
            total_mib,
        }
        .normalize()
    }
}

/// Combined anonymous host physical resource sample (`Copy`, `0` float, `0` PII, WASM-compatible).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct HostResourceSample {
    /// Host system memory sample in MiB.
    pub host_memory: HostMemorySample,
    /// Primary compute device memory sample in MiB.
    pub device_memory: DeviceMemorySample,
    /// Optional anonymous thermal reading in degrees Celsius (supplied by external hosts if any).
    pub host_temp_c: Option<u16>,
}

#[inline]
const fn opt_u64_to_u32_checked(val: Option<u64>) -> Option<u32> {
    match val {
        Some(v) if v <= u32::MAX as u64 => Some(v as u32),
        _ => None,
    }
}

impl HostResourceSample {
    /// Fully unobserved host resource sample (`None` on all axes).
    pub const UNOBSERVED: Self = Self {
        host_memory: HostMemorySample::UNOBSERVED,
        device_memory: DeviceMemorySample::UNOBSERVED,
        host_temp_c: None,
    };

    /// Validates all nested memory samples fail-closed.
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`] (`InvalidBudget`) on any inconsistent member pair.
    #[inline]
    pub const fn validate(&self) -> Result<(), KitError> {
        if let Err(err) = self.host_memory.validate() {
            return Err(err);
        }
        if let Err(err) = self.device_memory.validate() {
            return Err(err);
        }
        Ok(())
    }

    /// Normalizes all nested memory samples fail-closed.
    #[inline]
    #[must_use]
    pub const fn normalize(self) -> Self {
        Self {
            host_memory: self.host_memory.normalize(),
            device_memory: self.device_memory.normalize(),
            host_temp_c: self.host_temp_c,
        }
    }

    /// Returns `true` iff every axis in this sample is unobserved (`None`).
    #[inline]
    #[must_use]
    pub const fn is_unobserved(&self) -> bool {
        self.host_memory.is_unobserved()
            && self.device_memory.is_unobserved()
            && self.host_temp_c.is_none()
    }

    /// Delegates Q0.7 device memory headroom calculation directly to
    /// [`DeviceMemorySample::headroom_q7`].
    #[inline]
    #[must_use]
    pub const fn device_mem_headroom_q7(&self) -> Option<u8> {
        self.device_memory.headroom_q7()
    }

    /// Merges externally injected `overrides` over `self` and normalizes fail-closed.
    #[inline]
    #[must_use]
    pub const fn merge_override(self, overrides: Self) -> Self {
        let host_temp_c = match overrides.host_temp_c {
            Some(v) => Some(v),
            None => self.host_temp_c,
        };
        Self {
            host_memory: self.host_memory.merge_override(overrides.host_memory),
            device_memory: self.device_memory.merge_override(overrides.device_memory),
            host_temp_c,
        }
    }

    /// Projects this sample onto the existing SSOT [`PublicHostAxisSnapshot`] (`0` float,
    /// preserving `Lacuna::Unobserved` as `None` across every missing axis).
    #[inline]
    #[must_use]
    pub const fn to_public_host_axis_snapshot(&self) -> PublicHostAxisSnapshot {
        let norm = self.normalize();
        let dev_total = opt_u64_to_u32_checked(norm.device_memory.total_mib);
        let dev_used = if dev_total.is_some() {
            opt_u64_to_u32_checked(norm.device_memory.used_mib())
        } else {
            None
        };
        let ram_total = opt_u64_to_u32_checked(norm.host_memory.total_mib);
        let ram_used = if ram_total.is_some() {
            opt_u64_to_u32_checked(norm.host_memory.used_mib())
        } else {
            None
        };
        PublicHostAxisSnapshot {
            observed_headroom_q7: norm.device_memory.headroom_q7(),
            any_observed_pressure: false,
            ceiling_or_fault: false,
            bound_summary: None,
            device_mem_used_mib: dev_used,
            device_mem_total_mib: dev_total,
            host_temp_c: norm.host_temp_c,
            ram_used_mib: ram_used,
            ram_total_mib: ram_total,
        }
    }
}

/// Pluggable, environment-independent host physical resource telemetry port (`Send + Sync`,
/// `0` PII, `0` float, `0` direct OS I/O in portable callers, WASM-compatible).
pub trait HostTelemetryPort: Send + Sync {
    /// Samples anonymous host physical memory and primary device memory in MiB, keeping
    /// unobserved axes strictly `None` (`Lacuna::Unobserved`).
    fn sample_host_resources(&self) -> HostResourceSample;

    /// Samples current host physical resources and projects them directly onto
    /// [`PublicHostAxisSnapshot`].
    fn sample_public_host_axis(&self) -> PublicHostAxisSnapshot {
        self.sample_host_resources().to_public_host_axis_snapshot()
    }
}

/// Portable zero-sized [`HostTelemetryPort`] returning [`HostResourceSample::UNOBSERVED`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct UnobservedHostTelemetry;

impl UnobservedHostTelemetry {
    /// Constructs an [`UnobservedHostTelemetry`] port.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl HostTelemetryPort for UnobservedHostTelemetry {
    #[inline]
    fn sample_host_resources(&self) -> HostResourceSample {
        HostResourceSample::UNOBSERVED
    }
}

/// Portable static [`HostTelemetryPort`] serving a caller-supplied [`HostResourceSample`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct StaticHostTelemetry {
    sample: HostResourceSample,
}

impl StaticHostTelemetry {
    /// Constructs a validated [`StaticHostTelemetry`] port fail-closed.
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`] (`InvalidBudget`) when `sample` fails consistency validation.
    #[inline]
    pub const fn new(sample: HostResourceSample) -> Result<Self, KitError> {
        if let Err(err) = sample.validate() {
            return Err(err);
        }
        Ok(Self { sample })
    }

    /// Constructs a [`StaticHostTelemetry`] port after normalizing `sample` fail-closed.
    #[inline]
    #[must_use]
    pub const fn from_normalized(sample: HostResourceSample) -> Self {
        Self {
            sample: sample.normalize(),
        }
    }
}

impl HostTelemetryPort for StaticHostTelemetry {
    #[inline]
    fn sample_host_resources(&self) -> HostResourceSample {
        self.sample
    }
}

/// Composable [`HostTelemetryPort`] wrapper overlaying externally injected readings onto any
/// base [`HostTelemetryPort`] (allowing external host wrappers to supply OS metrics without
/// weakening `#![forbid(unsafe_code)]` inside `platform/*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverrideHostTelemetry<P> {
    base: P,
    overrides: HostResourceSample,
}

impl<P: HostTelemetryPort> OverrideHostTelemetry<P> {
    /// Wraps `base` with externally injected `overrides` (validated fail-closed).
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`] (`InvalidBudget`) when `overrides` fails validation.
    #[inline]
    pub fn new(base: P, overrides: HostResourceSample) -> Result<Self, KitError> {
        overrides.validate()?;
        Ok(Self { base, overrides })
    }

    /// Wraps `base` with empty overrides ready for chained builder methods.
    #[inline]
    #[must_use]
    pub const fn wrap(base: P) -> Self {
        Self {
            base,
            overrides: HostResourceSample::UNOBSERVED,
        }
    }

    /// Injects an external [`HostMemorySample`] override (normalized fail-closed).
    #[inline]
    #[must_use]
    pub const fn with_host_memory(mut self, host_memory: HostMemorySample) -> Self {
        self.overrides.host_memory = host_memory.normalize();
        self
    }

    /// Injects an external [`DeviceMemorySample`] override (normalized fail-closed).
    #[inline]
    #[must_use]
    pub const fn with_device_memory(mut self, device_memory: DeviceMemorySample) -> Self {
        self.overrides.device_memory = device_memory.normalize();
        self
    }

    /// Injects an optional anonymous thermal reading in degrees Celsius.
    #[inline]
    #[must_use]
    pub const fn with_host_temp_c(mut self, host_temp_c: Option<u16>) -> Self {
        self.overrides.host_temp_c = host_temp_c;
        self
    }

    /// Returns a reference to the wrapped base port.
    #[inline]
    #[must_use]
    pub const fn base(&self) -> &P {
        &self.base
    }
}

impl<P: HostTelemetryPort> HostTelemetryPort for OverrideHostTelemetry<P> {
    #[inline]
    fn sample_host_resources(&self) -> HostResourceSample {
        self.base
            .sample_host_resources()
            .merge_override(self.overrides)
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<HostMemorySample>();
    assert_send_sync::<DeviceMemorySample>();
    assert_send_sync::<HostResourceSample>();
    assert_send_sync::<UnobservedHostTelemetry>();
    assert_send_sync::<StaticHostTelemetry>();
    assert_send_sync::<OverrideHostTelemetry<UnobservedHostTelemetry>>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shadow::control::{CompositeTurnRequest, ShadowAblationStage, ShadowCompositeBoard};
    use liminika_shadow::{ExpansionPolicy, NullContextProvider};

    #[test]
    fn unobserved_and_partial_samples_preserve_lacuna_without_collapsing_to_zero() {
        let port = UnobservedHostTelemetry::new();
        let snap = port.sample_public_host_axis();
        assert_eq!(snap.observed_headroom_q7, None);
        assert_eq!(snap.effective_headroom_q7(), None);
        assert!(!snap.has_control_signal());
        assert_eq!(snap.device_mem_used_mib, None);
        assert_eq!(snap.device_mem_total_mib, None);
        assert_eq!(snap.ram_used_mib, None);
        assert_eq!(snap.ram_total_mib, None);

        // Partial host memory (macOS total-only) and partial device memory (total-only) keep
        // derived used/headroom strictly None.
        let partial = HostResourceSample {
            host_memory: HostMemorySample::new(Some(32_768), None).expect("partial host mem"),
            device_memory: DeviceMemorySample::new(None, Some(12_282)).expect("partial dev mem"),
            host_temp_c: None,
        };
        let p_snap = partial.to_public_host_axis_snapshot();
        assert_eq!(p_snap.ram_total_mib, Some(32_768));
        assert_eq!(p_snap.ram_used_mib, None);
        assert_eq!(p_snap.device_mem_total_mib, Some(12_282));
        assert_eq!(p_snap.device_mem_used_mib, None);
        assert_eq!(p_snap.observed_headroom_q7, None);
        assert_eq!(p_snap.effective_headroom_q7(), None);
        assert!(!p_snap.has_control_signal());

        // Board treats unobserved/partial host snapshot as Lacuna::Unobserved (4x4 nominal).
        let mut board = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FullTreeSearch,
        )
        .expect("board");
        let out = board
            .step_public(
                &CompositeTurnRequest {
                    ablation_stage: Some(ShadowAblationStage::FullTreeSearch),
                    host_axis: Some(p_snap),
                    ..CompositeTurnRequest::default()
                },
                &NullContextProvider,
            )
            .expect("step");
        assert!(!out.pressure_contracted());
        assert!(!out.budget_contracted());
        assert_eq!(out.effective_plan.expand_width_cap(), 4);
    }

    #[test]
    fn validation_normalization_and_override_composition_enforce_ssot_headroom() {
        // Reject zero total and available/free > total fail-closed.
        assert!(HostMemorySample::new(Some(0), Some(0)).is_err());
        assert!(HostMemorySample::new(Some(1024), Some(1025)).is_err());
        assert!(DeviceMemorySample::new(Some(0), Some(0)).is_err());
        assert!(DeviceMemorySample::new(Some(8193), Some(8192)).is_err());
        assert_eq!(
            DeviceMemorySample {
                free_mib: Some(9_000),
                total_mib: Some(8_192),
            }
            .normalize(),
            DeviceMemorySample::UNOBSERVED
        );

        // Observed 0 MiB free on 12,282 MiB device is genuine headroom 0 (distinct from None).
        let saturated = DeviceMemorySample::new(Some(0), Some(12_282)).expect("saturated");
        assert_eq!(saturated.headroom_q7(), Some(0));
        assert_eq!(saturated.used_mib(), Some(12_282));

        // 64-bit > u32::MAX device memory preserves exact SSOT headroom without overflow.
        let huge = DeviceMemorySample::new(Some(1_024), Some(u64::from(u32::MAX) + 4_096))
            .expect("huge dev mem");
        assert_eq!(
            huge.headroom_q7(),
            Some(derive_device_mem_headroom_q7(1_024, u32::MAX))
        );

        // External override overlays host RAM onto a base port that only observed device memory.
        let base = StaticHostTelemetry::new(HostResourceSample {
            host_memory: HostMemorySample::UNOBSERVED,
            device_memory: DeviceMemorySample::new(Some(9_711), Some(12_282)).expect("dev"),
            host_temp_c: None,
        })
        .expect("static base");
        let combined = OverrideHostTelemetry::wrap(base)
            .with_host_memory(HostMemorySample::new(Some(32_768), Some(20_000)).expect("ram"))
            .with_host_temp_c(Some(42));
        let axis = combined.sample_public_host_axis();
        assert_eq!(
            axis.observed_headroom_q7,
            Some(derive_device_mem_headroom_q7(9_711, 12_282))
        );
        assert_eq!(axis.device_mem_used_mib, Some(2_571));
        assert_eq!(axis.device_mem_total_mib, Some(12_282));
        assert_eq!(axis.ram_total_mib, Some(32_768));
        assert_eq!(axis.ram_used_mib, Some(12_768));
        assert_eq!(axis.host_temp_c, Some(42));

        // Conflicting partial override (new total < base available) fails closed to UNOBSERVED.
        let bad_merge = HostMemorySample {
            total_mib: Some(16_384),
            available_mib: Some(10_000),
        }
        .merge_override(HostMemorySample {
            total_mib: Some(8_192),
            available_mib: None,
        });
        assert_eq!(bad_merge, HostMemorySample::UNOBSERVED);
    }
}
