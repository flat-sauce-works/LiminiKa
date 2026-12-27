// name: adapters/llm/src/diagnostics.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure I/O-less diagnostic event primitives (`SanitizedEvent`, `EventSink`,
//! `CoalescingEventRing`) and integer latency-to-pressure filtering (`LatencyPressureFilter`).
//!
//! Strictly `--no-default-features` compatible (`0` external deps, `0` `unsafe`, `0 std::fs`,
//! `0 std::net`, `0` OS clock calls):
//! - [`SanitizedEvent`] carries strictly fixed-width numeric identifiers and boundary codes with
//!   zero `String` members, excluding confined text at compile time.
//! - [`CoalescingEventRing`] maintains physically partitioned `PublicOnly` and `LocalInclusive`
//!   rings so confined events achieve 0-bit non-interference with public telemetry.
//! - [`LatencyPressureFilter`] maps observed TTFT and inter-token latency (ITL) milliseconds into
//!   hysteresis-smoothed `Q0.15` pressure and `Q0.7` physical headroom using pure integer math.

use liminika_liminal::{Lacuna, LogicalEpoch, Q7_UNIT, Q15_UNIT, TensionKind};

use crate::confinement::PackScope;

/// Compact domain-level diagnostic event code emitted without raw text payloads.
#[non_exhaustive]
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiagnosticEventCode {
    /// Routine nominal step with zero active alerts.
    NominalTurn = 0,
    /// Query fell below the stratified OOD null floor (`Lacuna::Unobserved`).
    OodRejected = 1,
    /// Guard candidates were prioritized during budget packing.
    GuardPrioritized = 2,
    /// Non-veto cross-kind boundary tension surfaced to caller.
    TensionSurfaced = 3,
    /// Policy veto or 3-Way Turn-Taint blocked action/commit clearance.
    PolicyVetoed = 4,
    /// Egress confinement blocked external sink dispatch.
    EgressBlocked = 5,
    /// External transport, parser, or runtime fault latched fail-closed.
    ExternalFaultLatched = 6,
    /// Stream arbiter downward interpretation triggered early socket abort during streaming.
    ArbiterEarlyAbort = 7,
    /// Stream arbiter controller triggered bounded guard-priority context repack.
    ArbiterRepackTriggered = 8,
    /// Stream arbiter controller reached its bounded rewind ceiling (`max_rewinds`).
    ArbiterRewindBudgetExhausted = 9,
    /// Latency pressure filter entered the hysteresis-confirmed pressured state.
    LatencyPressureElevated = 10,
    /// Latency pressure filter recovered below the exit deadband.
    LatencyPressureRecovered = 11,
    /// Confined turn latched KV cache taint until explicit slot erasure succeeds.
    KvTaintLatched = 12,
    /// Server confirmed KV slot erasure after a confined turn.
    KvSlotErased = 13,
    /// Server returned `404`/`405` or failed slot erasure; safe fallback remains latched.
    KvSlotEraseUnavailable = 14,
}

/// Strictly string-free structured diagnostic event (`Copy`, fixed-size numeric payload only).
///
/// Confined text cannot be placed into [`SanitizedEvent`] or emitted through [`EventSink`] at
/// compile time:
///
/// ```compile_fail,E0308
/// use liminika_liminal::{Lacuna, LogicalEpoch, TensionKind};
/// use liminika_llm::confinement::{ConfinedText, PackScope};
/// use liminika_llm::diagnostics::{DiagnosticEventCode, SanitizedEvent};
///
/// let secret = ConfinedText::new("confined-secret");
/// let _ev = SanitizedEvent {
///     space_id_raw: secret,
///     epoch: LogicalEpoch::ZERO,
///     lacuna: Lacuna::Interior,
///     tension_kind: TensionKind::None,
///     scope: PackScope::PublicOnly,
///     code: DiagnosticEventCode::NominalTurn,
///     metric_q7: 128,
///     metric_aux_u16: 0,
///     metric_aux_u32: 0,
/// };
/// ```
///
/// ```
/// use liminika_liminal::{Lacuna, LogicalEpoch, TensionKind};
/// use liminika_llm::confinement::PackScope;
/// use liminika_llm::diagnostics::{
///     CoalescingEventRing, DiagnosticEventCode, EventSink, SanitizedEvent,
/// };
///
/// let mut ring = CoalescingEventRing::<8>::new();
/// ring.record(
///     SanitizedEvent::new(
///         1,
///         LogicalEpoch::new(2),
///         Lacuna::Interior,
///         TensionKind::None,
///         PackScope::PublicOnly,
///         DiagnosticEventCode::NominalTurn,
///     )
///     .with_metrics(128, 0, 0),
/// );
/// assert_eq!(ring.public_events().len(), 1);
/// assert_eq!(ring.public_events()[0].count, 1);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SanitizedEvent {
    /// Raw space identifier (`0` when emitted outside a host space).
    pub space_id_raw: u32,
    /// Logical epoch at emission time.
    pub epoch: LogicalEpoch,
    /// Dominant epistemic [`Lacuna`] classification.
    pub lacuna: Lacuna,
    /// Dominant boundary tension category.
    pub tension_kind: TensionKind,
    /// Visibility partition (`PublicOnly` vs `LocalInclusive`).
    pub scope: PackScope,
    /// Structured event code.
    pub code: DiagnosticEventCode,
    /// Normalized Q0.7 scalar metric (`0..=128`, e.g., headroom or tension magnitude).
    pub metric_q7: u8,
    /// Auxiliary 16-bit numeric code (e.g., HTTP status code or rewind index).
    pub metric_aux_u16: u16,
    /// Auxiliary 32-bit numeric scalar (e.g., bounded latency ms; never secret text or length).
    pub metric_aux_u32: u32,
}

impl SanitizedEvent {
    /// Constructs a [`SanitizedEvent`] from core boundary coordinates with zeroed auxiliary metrics.
    #[inline]
    #[must_use]
    pub const fn new(
        space_id_raw: u32,
        epoch: LogicalEpoch,
        lacuna: Lacuna,
        tension_kind: TensionKind,
        scope: PackScope,
        code: DiagnosticEventCode,
    ) -> Self {
        Self {
            space_id_raw,
            epoch,
            lacuna,
            tension_kind,
            scope,
            code,
            metric_q7: 0,
            metric_aux_u16: 0,
            metric_aux_u32: 0,
        }
    }

    /// Attaches fixed-width numeric telemetry metrics to this event (never secret payloads).
    #[inline]
    #[must_use]
    pub const fn with_metrics(
        mut self,
        metric_q7: u8,
        metric_aux_u16: u16,
        metric_aux_u32: u32,
    ) -> Self {
        self.metric_q7 = metric_q7;
        self.metric_aux_u16 = metric_aux_u16;
        self.metric_aux_u32 = metric_aux_u32;
        self
    }

    #[inline]
    const fn coalescing_key(self) -> (PackScope, DiagnosticEventCode, u32) {
        (self.scope, self.code, self.space_id_raw)
    }
}

/// Coalesced entry stored inside [`CoalescingEventRing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoalescedEvent {
    /// Most recent event snapshot for this consecutive `(scope, code, space_id_raw)` run.
    pub event: SanitizedEvent,
    /// Saturating count of consecutive identical-key events merged into this entry (`>= 1`).
    pub count: u32,
}

/// Pure I/O-less sink interface accepting strictly string-free [`SanitizedEvent`] records.
pub trait EventSink: Send {
    /// Records one sanitized diagnostic event.
    fn record(&mut self, event: SanitizedEvent);
}

/// Deterministic fixed-capacity coalescing ring with physically partitioned `PublicOnly` and
/// `LocalInclusive` lanes.
///
/// Recording any number of [`PackScope::LocalInclusive`] events leaves both
/// [`Self::public_events`] and [`Self::public_dropped`] bit-identical (0-bit non-interference).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoalescingEventRing<const N: usize> {
    public_ring: Vec<CoalescedEvent>,
    local_ring: Vec<CoalescedEvent>,
    public_dropped: u64,
    local_dropped: u64,
}

impl<const N: usize> Default for CoalescingEventRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> CoalescingEventRing<N> {
    /// Creates an empty partitioned ring with per-scope capacity `N`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            public_ring: Vec::with_capacity(N.min(64)),
            local_ring: Vec::with_capacity(N.min(64)),
            public_dropped: 0,
            local_dropped: 0,
        }
    }

    /// Records `event` into its matching visibility partition, coalescing consecutive runs with
    /// identical `(scope, code, space_id_raw)` and evicting the oldest entry on overflow.
    pub fn record_event(&mut self, event: SanitizedEvent) {
        let (ring, dropped) = match event.scope {
            PackScope::PublicOnly => (&mut self.public_ring, &mut self.public_dropped),
            PackScope::LocalInclusive => (&mut self.local_ring, &mut self.local_dropped),
        };
        if N == 0 {
            *dropped = dropped.saturating_add(1);
            return;
        }
        if let Some(last) = ring.last_mut()
            && last.event.coalescing_key() == event.coalescing_key()
        {
            last.event = event;
            last.count = last.count.saturating_add(1);
            return;
        }
        if ring.len() >= N {
            ring.remove(0);
            *dropped = dropped.saturating_add(1);
        }
        ring.push(CoalescedEvent { event, count: 1 });
    }

    /// Returns the strictly public event slice (`PackScope::PublicOnly` only).
    #[inline]
    #[must_use]
    pub fn public_events(&self) -> &[CoalescedEvent] {
        &self.public_ring
    }

    /// Returns the local-inclusive diagnostic event slice (`PackScope::LocalInclusive` only).
    #[inline]
    #[must_use]
    pub fn local_events(&self) -> &[CoalescedEvent] {
        &self.local_ring
    }

    /// Returns the number of evicted public entries due to ring capacity `N`.
    #[inline]
    #[must_use]
    pub const fn public_dropped(&self) -> u64 {
        self.public_dropped
    }

    /// Returns the number of evicted local-inclusive entries due to ring capacity `N`.
    #[inline]
    #[must_use]
    pub const fn local_dropped(&self) -> u64 {
        self.local_dropped
    }

    /// Clears only the selected visibility lane without touching the peer lane.
    pub fn clear_scope(&mut self, scope: PackScope) {
        match scope {
            PackScope::PublicOnly => {
                self.public_ring.clear();
                self.public_dropped = 0;
            }
            PackScope::LocalInclusive => {
                self.local_ring.clear();
                self.local_dropped = 0;
            }
        }
    }
}

impl<const N: usize> EventSink for CoalescingEventRing<N> {
    #[inline]
    fn record(&mut self, event: SanitizedEvent) {
        self.record_event(event);
    }
}

/// Pure integer configuration for [`LatencyPressureFilter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LatencyPressureConfig {
    /// Nominal TTFT in milliseconds at or below which TTFT pressure is zero.
    pub ttft_nominal_ms: u32,
    /// Ceiling TTFT in milliseconds at or above which TTFT pressure saturates at `Q15_UNIT`.
    pub ttft_ceiling_ms: u32,
    /// Nominal inter-token latency (ITL) in milliseconds at or below which ITL pressure is zero.
    pub itl_nominal_ms: u32,
    /// Ceiling inter-token latency (ITL) in milliseconds at or above which ITL pressure saturates.
    pub itl_ceiling_ms: u32,
    /// Integer EMA smoothing numerator (`1..=alpha_den`).
    pub alpha_num: u16,
    /// Integer EMA smoothing denominator (`>= 1`).
    pub alpha_den: u16,
    /// Upper hysteresis threshold in Q0.15 to enter `pressured = true`.
    pub enter_pressure_q15: u16,
    /// Lower hysteresis threshold in Q0.15 to exit `pressured = true` (`<= enter_pressure_q15`).
    pub exit_pressure_q15: u16,
    /// Consecutive ticks required above/below hysteresis thresholds before switching state.
    pub hold_ticks: u8,
}

impl Default for LatencyPressureConfig {
    fn default() -> Self {
        Self::consumer_floor()
    }
}

impl LatencyPressureConfig {
    /// Conservative consumer-hardware default targeting local 1.5B-4B quantized inference.
    #[inline]
    #[must_use]
    pub const fn consumer_floor() -> Self {
        Self {
            ttft_nominal_ms: 400,
            ttft_ceiling_ms: 4000,
            itl_nominal_ms: 35,
            itl_ceiling_ms: 350,
            alpha_num: 1,
            alpha_den: 2,
            enter_pressure_q15: 19_660,
            exit_pressure_q15: 11_468,
            hold_ticks: 2,
        }
    }
}

/// Normalized output emitted by [`LatencyPressureFilter::observe_ms`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LatencyPressureSample {
    /// Smoothed normalized pressure in Q0.15 (`0..=32768`).
    pub pressure_q15: u16,
    /// Remaining normalized headroom in Q0.7 (`0..=128`).
    pub headroom_q7: u8,
    /// Hysteresis-confirmed pressured state.
    pub pressured: bool,
    /// `true` when latency breached its ceiling or an external fault was reported.
    pub ceiling_or_fault: bool,
}

/// Pure integer, OS-clock-free latency pressure and hysteresis filter.
///
/// Maps externally measured TTFT and inter-token latency (ITL) milliseconds into `Q0.15` pressure
/// and `Q0.7` headroom suitable for anonymous physical-axis telemetry (`BoundBank` / `AxisReading`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LatencyPressureFilter {
    config: LatencyPressureConfig,
    ema_pressure_q15: u16,
    pressured: bool,
    streak: u8,
    last_ceiling_or_fault: bool,
}

impl LatencyPressureFilter {
    /// Constructs a fresh nominal-headroom [`LatencyPressureFilter`].
    #[inline]
    #[must_use]
    pub const fn new(config: LatencyPressureConfig) -> Self {
        Self {
            config,
            ema_pressure_q15: 0,
            pressured: false,
            streak: 0,
            last_ceiling_or_fault: false,
        }
    }

    /// Resets dynamic EMA, hysteresis streak, pressured state, and ceiling/fault latch back to
    /// nominal headroom while preserving the configured [`LatencyPressureConfig`].
    #[inline]
    pub fn reset(&mut self) {
        self.ema_pressure_q15 = 0;
        self.pressured = false;
        self.streak = 0;
        self.last_ceiling_or_fault = false;
    }

    /// Returns the latest normalized sample without mutating filter state.
    #[inline]
    #[must_use]
    pub const fn current_sample(&self) -> LatencyPressureSample {
        LatencyPressureSample {
            pressure_q15: self.ema_pressure_q15,
            headroom_q7: pressure_q15_to_headroom_q7(self.ema_pressure_q15),
            pressured: self.pressured,
            ceiling_or_fault: self.last_ceiling_or_fault,
        }
    }

    /// Updates the filter with one observed turn/chunk sample (`ttft_ms`, `itl_ms`, `faulted`).
    #[must_use]
    pub fn observe_ms(
        &mut self,
        ttft_ms: Option<u32>,
        itl_ms: Option<u32>,
        faulted: bool,
    ) -> LatencyPressureSample {
        let ttft_q15 = ttft_ms.map_or(0, |ms| {
            normalize_ms_to_q15(ms, self.config.ttft_nominal_ms, self.config.ttft_ceiling_ms)
        });
        let itl_q15 = itl_ms.map_or(0, |ms| {
            normalize_ms_to_q15(ms, self.config.itl_nominal_ms, self.config.itl_ceiling_ms)
        });
        let instant_q15 = if faulted {
            Q15_UNIT
        } else {
            ttft_q15.max(itl_q15)
        };
        let ceiling_hit = faulted
            || ttft_ms.is_some_and(|ms| ms >= self.config.ttft_ceiling_ms)
            || itl_ms.is_some_and(|ms| ms >= self.config.itl_ceiling_ms);

        let den = u64::from(self.config.alpha_den.max(1));
        let num = u64::from(
            self.config
                .alpha_num
                .min(self.config.alpha_den.max(1))
                .max(1),
        );
        let prev = u64::from(self.ema_pressure_q15);
        let cur = u64::from(instant_q15);
        // Round directionally toward `cur` so integer EMA converges monotonically to exact target
        // endpoints (`0` on sustained recovery and `Q15_UNIT` on sustained saturation) for every
        // valid `1 <= alpha_num <= alpha_den` without stalling at a non-zero fixed-point residue.
        let weighted = (cur * num) + (prev * (den - num));
        let next = if cur < prev {
            weighted / den
        } else if cur > prev {
            weighted.div_ceil(den)
        } else {
            prev
        };
        self.ema_pressure_q15 = (next as u16).min(Q15_UNIT);

        let hold = self.config.hold_ticks.max(1);
        let enter_thr = self.config.enter_pressure_q15.min(Q15_UNIT);
        let exit_thr = self.config.exit_pressure_q15.min(enter_thr);

        if faulted {
            self.ema_pressure_q15 = Q15_UNIT;
            self.pressured = true;
            self.streak = 0;
        } else if !self.pressured {
            if self.ema_pressure_q15 >= enter_thr {
                self.streak = self.streak.saturating_add(1);
                if self.streak >= hold {
                    self.pressured = true;
                    self.streak = 0;
                }
            } else {
                self.streak = 0;
            }
        } else if self.ema_pressure_q15 <= exit_thr {
            self.streak = self.streak.saturating_add(1);
            if self.streak >= hold {
                self.pressured = false;
                self.streak = 0;
            }
        } else {
            self.streak = 0;
        }

        self.last_ceiling_or_fault = ceiling_hit;
        self.current_sample()
    }
}

#[inline]
const fn normalize_ms_to_q15(ms: u32, nominal_ms: u32, ceiling_ms: u32) -> u16 {
    if ms <= nominal_ms {
        return 0;
    }
    if ceiling_ms <= nominal_ms || ms >= ceiling_ms {
        return Q15_UNIT;
    }
    let span = (ceiling_ms - nominal_ms) as u64;
    let excess = (ms - nominal_ms) as u64;
    let scaled = (excess * (Q15_UNIT as u64)) / span;
    if scaled >= Q15_UNIT as u64 {
        Q15_UNIT
    } else {
        scaled as u16
    }
}

#[inline]
const fn pressure_q15_to_headroom_q7(pressure_q15: u16) -> u8 {
    let clamped = if pressure_q15 > Q15_UNIT {
        Q15_UNIT
    } else {
        pressure_q15
    };
    let remaining_q15 = (Q15_UNIT - clamped) as u32;
    let q7 = (remaining_q15 + 128) >> 8;
    if q7 > Q7_UNIT as u32 {
        Q7_UNIT
    } else {
        q7 as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalescing_event_ring_enforces_zero_bit_non_interference_and_bounded_dedup() {
        let mut ring_a = CoalescingEventRing::<4>::new();
        let mut ring_b = CoalescingEventRing::<4>::new();

        for step in 0..3u32 {
            let ev = SanitizedEvent::new(
                7,
                LogicalEpoch::new(step),
                Lacuna::Interior,
                TensionKind::None,
                PackScope::PublicOnly,
                DiagnosticEventCode::NominalTurn,
            )
            .with_metrics(128, 0, step);
            ring_a.record(ev);
            ring_b.record(ev);
        }

        // Flood ring_b with confined/local-inclusive events across overflow boundaries.
        for step in 0..25u32 {
            ring_b.record(
                SanitizedEvent::new(
                    99 + step,
                    LogicalEpoch::new(step),
                    Lacuna::Exterior,
                    TensionKind::TemporalTimeless,
                    PackScope::LocalInclusive,
                    DiagnosticEventCode::EgressBlocked,
                )
                .with_metrics(0, 403, step),
            );
        }

        assert_eq!(ring_a.public_events(), ring_b.public_events());
        assert_eq!(ring_a.public_dropped(), ring_b.public_dropped());
        assert_eq!(ring_a.public_events().len(), 1);
        assert_eq!(ring_a.public_events()[0].count, 3);
        assert_eq!(ring_b.local_events().len(), 4);
        assert_eq!(ring_b.local_dropped(), 21);

        // Zero-capacity ring never panics and tracks drops strictly per scope.
        let mut zero_ring = CoalescingEventRing::<0>::new();
        zero_ring.record(
            SanitizedEvent::new(
                1,
                LogicalEpoch::ZERO,
                Lacuna::Interior,
                TensionKind::None,
                PackScope::LocalInclusive,
                DiagnosticEventCode::KvTaintLatched,
            )
            .with_metrics(128, 0, 0),
        );
        assert_eq!(zero_ring.public_dropped(), 0);
        assert_eq!(zero_ring.local_dropped(), 1);
    }

    #[test]
    fn latency_pressure_filter_applies_hysteresis_and_fault_latch_deterministically() {
        let mut filter = LatencyPressureFilter::new(LatencyPressureConfig::consumer_floor());
        let s0 = filter.observe_ms(Some(200), Some(20), false);
        assert_eq!(s0.pressure_q15, 0);
        assert_eq!(s0.headroom_q7, Q7_UNIT);
        assert!(!s0.pressured);
        assert!(!s0.ceiling_or_fault);

        // Single spike enters EMA elevation but hold_ticks=2 prevents single-tick chatter.
        let s1 = filter.observe_ms(Some(4000), Some(350), false);
        assert!(s1.ceiling_or_fault);
        assert!(s1.pressure_q15 >= 16_384);
        assert!(!s1.pressured);

        // Sustained high latency confirms pressured state.
        let s2 = filter.observe_ms(Some(4000), Some(350), false);
        assert!(s2.pressure_q15 > s1.pressure_q15);
        assert!(s2.headroom_q7 < Q7_UNIT / 2);

        let s3 = filter.observe_ms(Some(4000), Some(350), false);
        assert!(s3.pressured);

        // Recovery requires crossing exit_pressure_q15 for hold_ticks consecutive samples.
        let mut recovered = false;
        for _ in 0..8 {
            let s = filter.observe_ms(Some(100), Some(10), false);
            if !s.pressured {
                recovered = true;
                break;
            }
        }
        assert!(recovered, "filter must recover once latency stays nominal");

        // Fault immediately forces ceiling pressure and zero headroom fail-closed.
        let sf = filter.observe_ms(None, None, true);
        assert_eq!(sf.pressure_q15, Q15_UNIT);
        assert_eq!(sf.headroom_q7, 0);
        assert!(sf.pressured);
        assert!(sf.ceiling_or_fault);

        // Reset restores clean nominal baseline while keeping configuration intact.
        filter.reset();
        let sr = filter.current_sample();
        assert_eq!(sr.pressure_q15, 0);
        assert_eq!(sr.headroom_q7, Q7_UNIT);
        assert!(!sr.pressured);
        assert!(!sr.ceiling_or_fault);
    }

    #[test]
    fn latency_pressure_filter_converges_to_exact_zero_and_q15_unit_across_ema_denominators() {
        // Every valid EMA denominator must converge monotonically down to exact 0 (never stalling
        // at a non-zero rounding residue) and up to exact Q15_UNIT.
        for den in [1u16, 2, 4, 8] {
            let cfg = LatencyPressureConfig {
                ttft_nominal_ms: 100,
                ttft_ceiling_ms: 500,
                itl_nominal_ms: 20,
                itl_ceiling_ms: 200,
                alpha_num: 1,
                alpha_den: den,
                enter_pressure_q15: 10_000,
                exit_pressure_q15: 0,
                hold_ticks: 1,
            };
            let mut filter = LatencyPressureFilter::new(cfg);

            // Sustained ceiling pressure must reach exact Q15_UNIT.
            let mut hit_max = false;
            for _ in 0..256 {
                let s = filter.observe_ms(Some(500), Some(200), false);
                if s.pressure_q15 == Q15_UNIT && s.pressured {
                    hit_max = true;
                    break;
                }
            }
            assert!(hit_max, "EMA den={den} failed to converge to Q15_UNIT");

            // Sustained nominal latency must converge to exact 0 and clear `pressured` even when
            // `exit_pressure_q15 == 0`.
            let mut reached_zero = false;
            for _ in 0..256 {
                let s = filter.observe_ms(Some(50), Some(10), false);
                if s.pressure_q15 == 0 && !s.pressured && !s.ceiling_or_fault {
                    reached_zero = true;
                    assert_eq!(s.headroom_q7, Q7_UNIT);
                    break;
                }
            }
            assert!(
                reached_zero,
                "EMA den={den} stalled before reaching exact 0 pressure"
            );
        }

        // Exact recovery step-count check for `consumer_floor()` after a fault latch:
        // Tick 1: 32768 -> 16384 (> exit 11468, streak 0, pressured=true)
        // Tick 2: 16384 -> 8192 (<= exit 11468, streak 1, pressured=true)
        // Tick 3: 8192 -> 4096 (<= exit 11468, streak 2 >= hold 2 -> pressured=false)
        let mut cf = LatencyPressureFilter::new(LatencyPressureConfig::consumer_floor());
        let sf = cf.observe_ms(None, None, true);
        assert!(sf.pressured && sf.ceiling_or_fault && sf.pressure_q15 == Q15_UNIT);

        let r1 = cf.observe_ms(Some(100), Some(10), false);
        assert_eq!(r1.pressure_q15, 16_384);
        assert!(r1.pressured && !r1.ceiling_or_fault);

        let r2 = cf.observe_ms(Some(100), Some(10), false);
        assert_eq!(r2.pressure_q15, 8_192);
        assert!(r2.pressured && !r2.ceiling_or_fault);

        let r3 = cf.observe_ms(Some(100), Some(10), false);
        assert_eq!(r3.pressure_q15, 4_096);
        assert!(!r3.pressured && !r3.ceiling_or_fault);

        // Exact single-step boundary math for `alpha=1/1, hold_ticks=1`:
        let tight = LatencyPressureConfig {
            ttft_nominal_ms: 4,
            ttft_ceiling_ms: 45,
            itl_nominal_ms: 2,
            itl_ceiling_ms: 25,
            alpha_num: 1,
            alpha_den: 1,
            enter_pressure_q15: 10_000,
            exit_pressure_q15: 4_000,
            hold_ticks: 1,
        };
        let mut tf = LatencyPressureFilter::new(tight);
        let spike = tf.observe_ms(Some(70), Some(0), false);
        assert!(spike.ceiling_or_fault && spike.pressured);
        // 10 ms TTFT yields (10 - 4) * 32768 / 41 = 4795 > 4000 -> remains pressured.
        let still_hot = tf.observe_ms(Some(10), Some(0), false);
        assert_eq!(still_hot.pressure_q15, 4_795);
        assert!(still_hot.pressured);
        // 9 ms TTFT yields (9 - 4) * 32768 / 41 = 3996 <= 4000 -> exits pressured in 1 tick.
        let cooled = tf.observe_ms(Some(9), Some(0), false);
        assert_eq!(cooled.pressure_q15, 3_996);
        assert!(!cooled.pressured);
    }
}
