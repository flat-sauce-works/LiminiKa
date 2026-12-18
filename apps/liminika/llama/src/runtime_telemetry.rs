// name: apps/liminika/llama/src/runtime_telemetry.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thin interpretation helpers adapting `liminika-runtime` telemetry types with `--no-default-features`
//! `liminika-llm` pure adapter types (`0 std::net`, `0 unsafe`, `0` external deps).

use liminika_liminal::Q7_UNIT;
use liminika_llm::confinement::PackScope;
use liminika_llm::diagnostics::LatencyPressureSample;
use liminika_llm::packer::BudgetHint;
use liminika_runtime::{AxisId, AxisReading, AxisTelemetrySnapshot, TelemetryScope};

/// Maps `liminika-runtime` [`TelemetryScope`] onto pure-adapter [`PackScope`].
#[inline]
#[must_use]
pub const fn telemetry_scope_to_pack_scope(scope: TelemetryScope) -> PackScope {
    match scope {
        TelemetryScope::PublicOnly => PackScope::PublicOnly,
        TelemetryScope::LocalInclusive => PackScope::LocalInclusive,
    }
}

/// Tightens a pure-adapter [`BudgetHint`] from an observed runtime [`AxisTelemetrySnapshot`].
#[inline]
#[must_use]
pub const fn tighten_budget_with_axis_telemetry(
    mut hint: BudgetHint,
    snapshot: &AxisTelemetrySnapshot,
) -> BudgetHint {
    if snapshot.tightest_headroom_q7 < hint.headroom_q7 {
        hint.headroom_q7 = snapshot.tightest_headroom_q7;
    }
    if snapshot.pressured_mask != 0 || snapshot.tightest_headroom_q7 < Q7_UNIT {
        hint.minimal_context = true;
    }
    hint
}

/// Converts a normalized [`LatencyPressureSample`] into an anonymous `BoundBank`-compatible
/// [`AxisReading`] for [`liminika_runtime::ResourceBroker`] ingestion.
#[inline]
#[must_use]
pub const fn latency_sample_to_axis_reading(
    axis: AxisId,
    sample: LatencyPressureSample,
) -> AxisReading {
    AxisReading::new(axis, sample.headroom_q7, sample.ceiling_or_fault)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapts_runtime_telemetry_and_latency_samples_without_store_deps() {
        assert_eq!(
            telemetry_scope_to_pack_scope(TelemetryScope::PublicOnly),
            PackScope::PublicOnly
        );
        assert_eq!(
            telemetry_scope_to_pack_scope(TelemetryScope::LocalInclusive),
            PackScope::LocalInclusive
        );

        let axis = AxisId::new(2).expect("axis 2");
        let sample = LatencyPressureSample {
            pressure_q15: 24_576,
            headroom_q7: 32,
            pressured: true,
            ceiling_or_fault: false,
        };
        let reading = latency_sample_to_axis_reading(axis, sample);
        assert_eq!(reading.axis, axis);
        assert_eq!(reading.headroom_q7, 32);
        assert!(!reading.ceiling_or_fault);

        let mut snap = AxisTelemetrySnapshot::empty();
        snap.tightest_headroom_q7 = 48;
        snap.pressured_mask = axis.bit();
        let tightened =
            tighten_budget_with_axis_telemetry(BudgetHint::nominal(512, 256, 96), &snap);
        assert_eq!(tightened.headroom_q7, 48);
        assert!(tightened.minimal_context);
    }
}
