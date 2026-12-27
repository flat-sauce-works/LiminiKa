// name: adapters/shadow/src/telemetry.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-allocation hot-path public `Shadow` telemetry (`<= 64 B` fixed-width `Copy` POD, `0`
//! strings, `0` `usize` members, `0 float`, `0` OS I/O, `Send + Sync`, WASM-compatible).
//!
//! Strictly enforces `INV-09` (`Public` / `Confined` non-interference) at the Rust type boundary:
//! [`PublicTelemetryTurnInput`] accepts exclusively [`PublicShadowTree`], [`PublicFrontier`], and
//! [`PublicContinuationPlan`], making it a compile-time error to feed any `Confined*` structure
//! into public telemetry:
//!
//! 1. [`crate::ConfinedShadowTree`] cannot be passed into [`PublicTelemetryTurnInput`] (`E0308`):
//!
//! ```compile_fail,E0308
//! use liminika_liminal::ScopeMasks;
//! use liminika_shadow::{
//!     ConfinedShadowTree, ExpansionPolicy, LocalFrameSpec, ObservationSignal,
//!     PublicShadowTelemetryEvent, PublicShadowTree, PublicTelemetryTurnInput,
//!     TelemetryHeadroomInput, TukeyClassification, decide_public_continuation,
//!     derive_expansion_budget,
//! };
//!
//! let pub_budget = derive_expansion_budget(
//!     &ExpansionPolicy::DEFAULT,
//!     TelemetryHeadroomInput::UNOBSERVED,
//!     false,
//! )
//! .unwrap();
//! let root = LocalFrameSpec {
//!     scope_masks: ScopeMasks { focal: 1, read: 1, write: 0 },
//!     signal: ObservationSignal::interior(0x1020_3040, 96),
//!     base_cost: 10,
//!     is_required_guard: false,
//!     is_vetoed: false,
//!     is_masked: false,
//!     weak_evidence: false,
//! };
//! let pub_tree = PublicShadowTree::try_new(pub_budget, &root, None).unwrap();
//! let pub_frontier = pub_tree.extract_frontier();
//! let pub_plan = decide_public_continuation(&pub_frontier, &pub_budget).unwrap();
//! let confined_tree = ConfinedShadowTree::try_new(pub_budget, &root, None).unwrap();
//! let _ev = PublicShadowTelemetryEvent::from_public_turn(&PublicTelemetryTurnInput {
//!     step_seq: 0,
//!     ablation_code: 0,
//!     tree: &confined_tree,
//!     frontier: &pub_frontier,
//!     plan: &pub_plan,
//!     mediation: None,
//!     pareto: None,
//!     partition: None,
//!     prev_effective_cost: None,
//!     prev_prefix_digest: None,
//!     tukey_class: TukeyClassification::Warmup,
//!     runtime_committed: false,
//! });
//! ```
//!
//! 2. [`crate::ConfinedContinuationPlan`] cannot be passed into [`PublicTelemetryTurnInput`] (`E0308`):
//!
//! ```compile_fail,E0308
//! use liminika_liminal::ScopeMasks;
//! use liminika_shadow::{
//!     ConfinedShadowTree, ExpansionPolicy, LocalFrameSpec, ObservationSignal,
//!     PublicShadowTelemetryEvent, PublicShadowTree, PublicTelemetryTurnInput,
//!     TelemetryHeadroomInput, TukeyClassification, decide_confined_continuation,
//!     derive_expansion_budget,
//! };
//!
//! let pub_budget = derive_expansion_budget(
//!     &ExpansionPolicy::DEFAULT,
//!     TelemetryHeadroomInput::UNOBSERVED,
//!     false,
//! )
//! .unwrap();
//! let root = LocalFrameSpec {
//!     scope_masks: ScopeMasks { focal: 1, read: 1, write: 0 },
//!     signal: ObservationSignal::interior(0x1020_3040, 96),
//!     base_cost: 10,
//!     is_required_guard: false,
//!     is_vetoed: false,
//!     is_masked: false,
//!     weak_evidence: false,
//! };
//! let pub_tree = PublicShadowTree::try_new(pub_budget, &root, None).unwrap();
//! let pub_frontier = pub_tree.extract_frontier();
//! let confined_tree = ConfinedShadowTree::try_new(pub_budget, &root, None).unwrap();
//! let conf_frontier = confined_tree.extract_frontier();
//! let conf_plan = decide_confined_continuation(&conf_frontier, &confined_tree.budget()).unwrap();
//! let _ev = PublicShadowTelemetryEvent::from_public_turn(&PublicTelemetryTurnInput {
//!     step_seq: 0,
//!     ablation_code: 0,
//!     tree: &pub_tree,
//!     frontier: &pub_frontier,
//!     plan: &conf_plan,
//!     mediation: None,
//!     pareto: None,
//!     partition: None,
//!     prev_effective_cost: None,
//!     prev_prefix_digest: None,
//!     tukey_class: TukeyClassification::Warmup,
//!     runtime_committed: false,
//! });
//! ```

use core::mem::{align_of, size_of};

use liminika_liminal::Lacuna;

use crate::decision::{ContinuationAction, PublicContinuationPlan};
use crate::lanes_mount::MediationVerdict;
use crate::lineage::RouteLineage;
use crate::pareto::{
    PublicParetoReport, TUKEY_MAX_SAMPLES, TukeyClassification, compute_tukey_summary,
};
use crate::partition::PartitionPlan;
use crate::tree::{PublicFrontier, PublicShadowTree};

/// Hard single-cache-line ceiling (`64 B`) for [`PublicShadowTelemetryEvent`].
pub const SHADOW_TELEMETRY_EVENT_MAX_BYTES: usize = 64;

/// Fixed slot capacity of [`PublicShadowTelemetryRing`] (`64` events, `0` heap allocations).
pub const SHADOW_TELEMETRY_RING_CAPACITY: usize = 64;

/// Bitflag: automatic 4th lane (`Mediate`) registered non-zero friction or `Exterior` state.
pub const TELEMETRY_FLAG_MEDIATE_FIRED: u16 = 1 << 0;

/// Bitflag: hard `Deny` overlap or `SecurityVeto` pruning occurred during this turn.
pub const TELEMETRY_FLAG_DENY_PRUNED: u16 = 1 << 1;

/// Bitflag: at least one `Lacuna::Unobserved` node resolved via external context injection.
pub const TELEMETRY_FLAG_CONTEXT_INJECTED: u16 = 1 << 2;

/// Bitflag: 1-vs-Rest Box-Pareto evaluation ran on surviving candidates.
pub const TELEMETRY_FLAG_PARETO_ACTIVE: u16 = 1 << 3;

/// Bitflag: winning candidate carried a non-neutral external integer score adjustment.
pub const TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE: u16 = 1 << 4;

/// Bitflag: `StablePrefix` digest matched the prior public turn (single-slot prefix reuse).
pub const TELEMETRY_FLAG_PREFIX_REUSED: u16 = 1 << 5;

/// Bitflag: Tukey classification flagged this turn's cost trajectory as an outlier spike.
pub const TELEMETRY_FLAG_SPIKE_OUTLIER: u16 = 1 << 6;

/// Bitflag: final surviving frontier was committed once into `Runtime::step_shadow_public`.
pub const TELEMETRY_FLAG_RUNTIME_COMMITTED: u16 = 1 << 7;

/// Bitflag: winning signal originated from an `UNTRUSTED_IN` external boundary.
pub const TELEMETRY_FLAG_UNTRUSTED_INGRESS: u16 = 1 << 8;

/// Colorless continuation decision kind recorded in [`PublicShadowTelemetryEvent`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TelemetryDecisionKind {
    /// Speculative single-branch continuation.
    SpeculativeContinue = 1,
    /// Bounded single-pass synthesis across `2..=4` legal surviving candidates.
    BoundedSynthesis = 2,
    /// Fail-closed halt with zero execution.
    HaltFailClosed = 3,
}

impl TelemetryDecisionKind {
    /// Returns the fixed static lowercase ASCII label for cold-path formatting.
    #[inline(always)]
    #[must_use]
    pub const fn as_ascii_label(self) -> &'static str {
        match self {
            Self::SpeculativeContinue => "speculative_continue",
            Self::BoundedSynthesis => "bounded_synthesis",
            Self::HaltFailClosed => "halt_fail_closed",
        }
    }
}

/// Fixed-width (`56 B <= 64 B`, `align = 8 B`) zero-allocation `Copy` POD capturing one
/// public-zone `Shadow` turn (`0` strings, `0` `usize`, `0 float`, 32/64-bit invariant).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PublicShadowTelemetryEvent {
    /// Monotonic public-zone step counter (`0, 1, 2, ...`; strictly unaffected by `Confined` turns).
    pub step_seq: u64,
    /// 64-bit `StablePrefix` digest (`0` when budget partitioning was bypassed).
    pub stable_prefix_digest: u64,
    /// Packed 32-bit `Pathless` `RouteLineage::pack_branch_tag()` of the selected branch (`0` on halt).
    pub winner_branch_tag: u32,
    /// Pure-integer effective cost of the selected branch (`0` on halt).
    pub winner_effective_cost: u32,
    /// Runner-up minus winner integer cost advantage (`u32::MAX` when lone, `0` on synthesis/halt).
    pub cost_margin: u32,
    /// Signed external integer score delta applied to the selected branch (`0` when neutral).
    pub external_score_delta: i32,
    /// Signed step-over-step effective cost delta relative to the prior public step (`curr - prev`).
    pub score_spike_delta: i32,
    /// Count of hard-denied feature units pruned in `Pull ∩ Deny`.
    pub denied_overlap_units: u16,
    /// Total nodes expanded in the public search tree (`1..=85`).
    pub expanded_nodes: u16,
    /// Total nodes pruned or masked in the public search tree.
    pub pruned_nodes: u16,
    /// Opaque caller-supplied colorless ablation/stage code (`0` = default).
    pub ablation_code: u8,
    /// Winning `Lv.0` `Lacuna::code()` (`0=Unobserved, 1=Interior, 2=Exterior, 3=Undefined`).
    pub lacuna_code: u8,
    /// Active width-4 frontier slot count (`0..=4`).
    pub active_width: u8,
    /// Deepest tree depth reached during expansion (`0..=4`).
    pub max_depth_reached: u8,
    /// 4-bit `Lv.0` `PublicShadowVerdict::why_rejected_mask()`.
    pub why_rejected_mask: u8,
    /// Automatic 4th-lane (`Mediate`) Q0.7 friction (`0..=127`).
    pub mediate_friction_q7: u8,
    /// Raw 8-bit `Lv.0` `Lanes4::raw()` (`0` when lane mounting was bypassed).
    pub lanes4_raw: u8,
    /// Selected continuation or halt kind.
    pub decision_kind: TelemetryDecisionKind,
    /// Detail discriminator: winner slot (`0..=3`), `SynthesisReason as u8`, or `HaltReason as u8`.
    pub decision_detail: u8,
    /// Tukey spike classification code (`TukeyClassification as u8`).
    pub tukey_class: u8,
    /// Bitmask of `TELEMETRY_FLAG_*` indicators.
    pub flags: u16,
    /// Count of surviving candidates on the Box-Pareto frontier (`0..=16`).
    pub pareto_frontier_count: u8,
    /// Explicit zero padding preserving natural 8-byte alignment (`size_of == 56`).
    pub reserved: u8,
}

impl PublicShadowTelemetryEvent {
    /// Returns a strictly zeroed inert placeholder event for fixed-capacity ring buffers.
    #[inline(always)]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            step_seq: 0,
            stable_prefix_digest: 0,
            winner_branch_tag: 0,
            winner_effective_cost: 0,
            cost_margin: 0,
            external_score_delta: 0,
            score_spike_delta: 0,
            denied_overlap_units: 0,
            expanded_nodes: 0,
            pruned_nodes: 0,
            ablation_code: 0,
            lacuna_code: 0,
            active_width: 0,
            max_depth_reached: 0,
            why_rejected_mask: 0,
            mediate_friction_q7: 0,
            lanes4_raw: 0,
            decision_kind: TelemetryDecisionKind::HaltFailClosed,
            decision_detail: 0,
            tukey_class: 0,
            flags: 0,
            pareto_frontier_count: 0,
            reserved: 0,
        }
    }

    /// Builds a fixed-width public telemetry event strictly from public-zone search structures
    /// (`0` heap allocations, `0` floats, `INV-09` type-isolated).
    #[must_use]
    pub fn from_public_turn(input: &PublicTelemetryTurnInput<'_>) -> Self {
        let (expanded_nodes, pruned_nodes, max_depth_reached, any_ctx, any_veto) =
            input.tree.scan_public_telemetry_stats();
        let active_width = input.frontier.count();
        let why_rejected_mask = input.plan.verdict.why_rejected_mask();

        let (
            decision_kind,
            mut decision_detail,
            mut winner_slot_opt,
            mut winner_branch_tag,
            mut cost_margin,
        ) = match input.plan.action {
            ContinuationAction::SpeculativeContinue {
                winner_slot,
                branch_tag,
                cost_margin,
                ..
            } => (
                TelemetryDecisionKind::SpeculativeContinue,
                winner_slot,
                Some(winner_slot),
                branch_tag,
                cost_margin,
            ),
            ContinuationAction::BoundedSynthesis {
                input_slots,
                reason,
                ..
            } => {
                let lead = input_slots[0];
                let tag = lead
                    .and_then(|s| {
                        input
                            .frontier
                            .slots()
                            .get(usize::from(s))
                            .copied()
                            .flatten()
                    })
                    .map_or(0, |c| c.branch_tag);
                (
                    TelemetryDecisionKind::BoundedSynthesis,
                    reason as u8,
                    lead,
                    tag,
                    0,
                )
            }
            ContinuationAction::HaltFailClosed { reason } => (
                TelemetryDecisionKind::HaltFailClosed,
                reason as u8,
                None,
                0,
                0,
            ),
        };

        // Keep `winner_branch_tag` and effective winner metrics aligned with Box-Pareto when
        // multi-axis ranking is active on a non-halted turn.
        if decision_kind != TelemetryDecisionKind::HaltFailClosed
            && let Some(pareto_best) = input.pareto.and_then(|rep| rep.best())
            && let Some(pareto_cand) = input
                .frontier
                .slots()
                .get(usize::from(pareto_best.slot_index))
                .copied()
                .flatten()
        {
            if decision_kind == TelemetryDecisionKind::SpeculativeContinue
                && winner_slot_opt != Some(pareto_best.slot_index)
            {
                decision_detail = pareto_best.slot_index;
                cost_margin = 0;
            }
            winner_slot_opt = Some(pareto_best.slot_index);
            winner_branch_tag = pareto_cand.branch_tag;
        }

        let winner_cand = winner_slot_opt.and_then(|s| {
            input
                .frontier
                .slots()
                .get(usize::from(s))
                .copied()
                .flatten()
        });
        let (
            winner_effective_cost,
            lacuna_code,
            external_score_delta,
            ext_active,
            untrusted_ingress,
        ) = match winner_cand {
            Some(cand) => (
                cand.effective_cost,
                cand.lacuna.code(),
                cand.signal.external_score.delta_cost,
                cand.signal.external_score.confidence_q7 > 0
                    && cand.signal.external_score.delta_cost != 0,
                cand.signal.is_untrusted_in(),
            ),
            None => (
                0,
                input.plan.verdict.outcome_lacuna().code(),
                0,
                false,
                false,
            ),
        };

        let score_spike_delta = match (winner_cand, input.prev_effective_cost) {
            (Some(_), Some(prev)) => {
                let diff = i64::from(winner_effective_cost) - i64::from(prev);
                diff.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
            }
            _ => 0,
        };

        let (lanes4_raw, mediate_friction_q7, denied_overlap_units, mediate_fired, deny_overlap) =
            match input.mediation {
                Some(m) => (
                    m.lanes4.raw(),
                    m.friction_q7,
                    m.denied_overlap_units,
                    m.friction_q7 > 0 || m.mediate_lacuna == Lacuna::Exterior,
                    m.denied_overlap_units > 0,
                ),
                None => (0, 0, 0, false, false),
            };

        let (pareto_frontier_count, pareto_active) = match input.pareto {
            Some(rep) => (rep.frontier_count, true),
            None => (0, false),
        };

        let (stable_prefix_digest, prefix_reused) = match input.partition {
            Some(part) => (
                part.stable_prefix_digest,
                part.allows_shared_prefix_cache()
                    && input.prev_prefix_digest == Some(part.stable_prefix_digest),
            ),
            None => (0, false),
        };

        let mut flags = 0u16;
        if mediate_fired {
            flags |= TELEMETRY_FLAG_MEDIATE_FIRED;
        }
        if any_veto || deny_overlap {
            flags |= TELEMETRY_FLAG_DENY_PRUNED;
        }
        if any_ctx {
            flags |= TELEMETRY_FLAG_CONTEXT_INJECTED;
        }
        if pareto_active {
            flags |= TELEMETRY_FLAG_PARETO_ACTIVE;
        }
        if ext_active {
            flags |= TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE;
        }
        if prefix_reused {
            flags |= TELEMETRY_FLAG_PREFIX_REUSED;
        }
        if input.tukey_class.is_outlier() {
            flags |= TELEMETRY_FLAG_SPIKE_OUTLIER;
        }
        if input.runtime_committed {
            flags |= TELEMETRY_FLAG_RUNTIME_COMMITTED;
        }
        if untrusted_ingress {
            flags |= TELEMETRY_FLAG_UNTRUSTED_INGRESS;
        }

        Self {
            step_seq: input.step_seq,
            stable_prefix_digest,
            winner_branch_tag,
            winner_effective_cost,
            cost_margin,
            external_score_delta,
            score_spike_delta,
            denied_overlap_units,
            expanded_nodes,
            pruned_nodes,
            ablation_code: input.ablation_code,
            lacuna_code,
            active_width,
            max_depth_reached,
            why_rejected_mask,
            mediate_friction_q7,
            lanes4_raw,
            decision_kind,
            decision_detail,
            tukey_class: input.tukey_class as u8,
            flags,
            pareto_frontier_count,
            reserved: 0,
        }
    }

    /// Returns `true` iff every bit in `mask` is set in `self.flags`.
    #[inline(always)]
    #[must_use]
    pub const fn has_flag(self, mask: u16) -> bool {
        (self.flags & mask) == mask
    }

    /// Returns the fixed static lowercase ASCII label for `self.lacuna_code`.
    #[inline(always)]
    #[must_use]
    pub const fn lacuna_label(self) -> &'static str {
        match self.lacuna_code {
            0 => "unobserved",
            1 => "interior",
            2 => "exterior",
            _ => "undefined",
        }
    }

    /// Returns the fixed static lowercase ASCII label for `self.tukey_class`.
    #[inline(always)]
    #[must_use]
    pub const fn tukey_label(self) -> &'static str {
        match self.tukey_class {
            0 => "warmup",
            1 => "in_fence",
            2 => "zero_iqr_guarded",
            3 => "low_outlier",
            4 => "high_outlier",
            _ => "unknown",
        }
    }

    /// Unpacks `winner_branch_tag` into its [`RouteLineage`] for non-halted turns (`None` strictly
    /// on `HaltFailClosed` or structurally invalid tag bits; preserves valid depth-0 tags that
    /// pack to `0`).
    #[inline(always)]
    #[must_use]
    pub const fn route_lineage(self) -> Option<RouteLineage> {
        if matches!(self.decision_kind, TelemetryDecisionKind::HaltFailClosed) {
            return None;
        }
        RouteLineage::unpack_branch_tag(self.winner_branch_tag)
    }
}

/// Strictly public-zone borrowed inputs used to build one [`PublicShadowTelemetryEvent`].
///
/// Accepts zero `Confined*` types by construction (`INV-09`).
#[derive(Debug, Clone, Copy)]
pub struct PublicTelemetryTurnInput<'a> {
    /// Monotonic public step sequence number.
    pub step_seq: u64,
    /// Opaque colorless ablation/stage code (`0` = default).
    pub ablation_code: u8,
    /// Public search tree after expansion and pruning.
    pub tree: &'a PublicShadowTree,
    /// Public surviving width-4 frontier.
    pub frontier: &'a PublicFrontier,
    /// Public continuation or synthesis plan.
    pub plan: &'a PublicContinuationPlan,
    /// Optional 3+1 lane mediation verdict.
    pub mediation: Option<&'a MediationVerdict>,
    /// Optional Box-Pareto evaluation summary.
    pub pareto: Option<&'a PublicParetoReport>,
    /// Optional `StablePrefix`/`DynamicTail` partition plan.
    pub partition: Option<&'a PartitionPlan>,
    /// Previous public turn's `winner_effective_cost` for step-over-step spike delta calculation.
    pub prev_effective_cost: Option<u32>,
    /// Previous public turn's `stable_prefix_digest` for prefix-reuse detection.
    pub prev_prefix_digest: Option<u64>,
    /// Pre-classified Tukey outlier state for this turn's cost trajectory.
    pub tukey_class: TukeyClassification,
    /// `true` iff the final surviving frontier committed once into `Runtime::step_shadow_public`.
    pub runtime_committed: bool,
}

/// Zero-allocation hot-path sink accepting strictly [`PublicShadowTelemetryEvent`] records
/// (`Send + Sync`, WASM-compatible).
pub trait PublicTelemetrySink: Send + Sync {
    /// Records one public-zone telemetry event without heap allocation.
    fn record_public_event(&mut self, event: PublicShadowTelemetryEvent);
}

/// Zero-cost no-op [`PublicTelemetrySink`] discarding all events.
#[derive(Debug, Clone, Copy, Default)]
pub struct NullPublicTelemetrySink;

impl PublicTelemetrySink for NullPublicTelemetrySink {
    #[inline(always)]
    fn record_public_event(&mut self, _event: PublicShadowTelemetryEvent) {}
}

/// Zero-allocation fixed-capacity (`64`-slot) public telemetry ring buffer (`Send + Sync`,
/// WASM-compatible, `0` heap allocations on construction or push).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicShadowTelemetryRing {
    events: [PublicShadowTelemetryEvent; SHADOW_TELEMETRY_RING_CAPACITY],
    write_cursor: u32,
    len: u32,
    total_recorded: u64,
}

impl PublicShadowTelemetryRing {
    /// Creates an empty zero-allocation telemetry ring.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            events: [PublicShadowTelemetryEvent::zeroed(); SHADOW_TELEMETRY_RING_CAPACITY],
            write_cursor: 0,
            len: 0,
            total_recorded: 0,
        }
    }

    /// Returns the number of currently buffered events (`0..=64`).
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` iff zero events are currently buffered.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the monotonic count of all public events recorded since creation or [`Self::clear`].
    #[inline(always)]
    #[must_use]
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    /// Returns the count of older events overwritten due to ring wraparound.
    #[inline(always)]
    #[must_use]
    pub const fn dropped_count(&self) -> u64 {
        self.total_recorded.saturating_sub(self.len as u64)
    }

    /// Returns the most recently recorded public telemetry event, if any.
    #[inline]
    #[must_use]
    pub const fn latest(&self) -> Option<PublicShadowTelemetryEvent> {
        if self.len == 0 {
            return None;
        }
        let cap = SHADOW_TELEMETRY_RING_CAPACITY as u32;
        let idx = if self.write_cursor == 0 {
            cap - 1
        } else {
            self.write_cursor - 1
        };
        Some(self.events[idx as usize])
    }

    /// Returns the `index`-th buffered event in chronological order (`0` = oldest, `len - 1` = newest).
    #[inline]
    #[must_use]
    pub const fn get_ordered(&self, index: usize) -> Option<PublicShadowTelemetryEvent> {
        if index >= (self.len as usize) {
            return None;
        }
        let cap = SHADOW_TELEMETRY_RING_CAPACITY;
        let start = if (self.len as usize) < cap {
            0
        } else {
            self.write_cursor as usize
        };
        let slot = (start + index) % cap;
        Some(self.events[slot])
    }

    /// Copies up to `out.len()` oldest-to-newest buffered events into `out` without allocation,
    /// returning the exact count written.
    pub fn copy_ordered_snapshot(&self, out: &mut [PublicShadowTelemetryEvent]) -> usize {
        let count = (self.len as usize).min(out.len());
        let mut i = 0usize;
        while i < count {
            if let Some(ev) = self.get_ordered(i) {
                out[i] = ev;
            }
            i += 1;
        }
        count
    }

    /// Classifies `next_cost` against the trailing `<= 32` non-halted public events in this ring
    /// using zero-allocation widened-integer Tukey fences.
    #[must_use]
    pub fn classify_next_cost_spike(&self, next_cost: u32) -> TukeyClassification {
        let mut samples = [0i64; TUKEY_MAX_SAMPLES];
        let total = self.len as usize;
        let mut collected = 0usize;
        let mut idx = total;
        while idx > 0 && collected < TUKEY_MAX_SAMPLES {
            idx -= 1;
            if let Some(ev) = self.get_ordered(idx)
                && ev.decision_kind != TelemetryDecisionKind::HaltFailClosed
            {
                samples[collected] = i64::from(ev.winner_effective_cost);
                collected += 1;
            }
        }
        compute_tukey_summary(&samples[..collected]).classify(i64::from(next_cost))
    }

    /// Resets the ring to an empty zeroed state without allocation.
    pub fn clear(&mut self) {
        self.events = [PublicShadowTelemetryEvent::zeroed(); SHADOW_TELEMETRY_RING_CAPACITY];
        self.write_cursor = 0;
        self.len = 0;
        self.total_recorded = 0;
    }
}

impl Default for PublicShadowTelemetryRing {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl PublicTelemetrySink for PublicShadowTelemetryRing {
    #[inline]
    fn record_public_event(&mut self, event: PublicShadowTelemetryEvent) {
        let idx = self.write_cursor as usize;
        self.events[idx] = event;
        let cap = SHADOW_TELEMETRY_RING_CAPACITY as u32;
        self.write_cursor = (self.write_cursor + 1) % cap;
        if self.len < cap {
            self.len += 1;
        }
        self.total_recorded = self.total_recorded.saturating_add(1);
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    const fn assert_copy<T: Copy>() {}
    assert_send_sync::<PublicShadowTelemetryEvent>();
    assert_send_sync::<PublicShadowTelemetryRing>();
    assert_send_sync::<NullPublicTelemetrySink>();
    assert_copy::<PublicShadowTelemetryEvent>();
    assert!(size_of::<PublicShadowTelemetryEvent>() <= SHADOW_TELEMETRY_EVENT_MAX_BYTES);
    assert!(size_of::<PublicShadowTelemetryEvent>() == 56);
    assert!(align_of::<PublicShadowTelemetryEvent>() <= 8);
};

#[cfg(test)]
mod tests {
    use liminika_liminal::ScopeMasks;

    use super::*;
    use crate::{
        ExpansionPolicy, ExternalScoreSlot, LaneMountTable, LocalFrameSpec, MountLaneKind,
        NullContextProvider, ObservationSignal, PartitionBudget, PartitionItem,
        PublicParetoCandidate, SlotStrategy, TelemetryHeadroomInput, UndirectedFragment,
        decide_public_continuation, derive_expansion_budget, evaluate_public_box_pareto,
        plan_partition,
    };

    fn sample_public_spec(cost: u32, conflict_q7: u8) -> LocalFrameSpec {
        LocalFrameSpec {
            scope_masks: ScopeMasks {
                focal: 1,
                read: 1,
                write: 0,
            },
            signal: ObservationSignal {
                conflict_q7,
                ..ObservationSignal::interior(0xAABB_CCDD, 110)
            }
            .with_untrusted_in(),
            base_cost: cost,
            is_required_guard: false,
            is_vetoed: false,
            is_masked: false,
            weak_evidence: false,
        }
    }

    #[test]
    fn event_pod_size_flags_spike_and_ring_wraparound() {
        assert!(size_of::<PublicShadowTelemetryEvent>() <= 64);
        assert_eq!(size_of::<PublicShadowTelemetryEvent>(), 56);

        let budget = derive_expansion_budget(
            &ExpansionPolicy::DEFAULT,
            TelemetryHeadroomInput::UNOBSERVED,
            false,
        )
        .expect("public budget");
        let mut root = sample_public_spec(20, 0);
        root.signal.external_score = ExternalScoreSlot {
            delta_cost: -4,
            confidence_q7: 64,
            signal_tag: 7,
        };
        let mut tree = PublicShadowTree::try_new(budget, &root, None).expect("public tree");
        let _ = tree
            .expand_child(
                crate::NodeId::ROOT,
                0,
                &sample_public_spec(16, 0),
                &NullContextProvider,
            )
            .expect("expand child 0");
        let mut veto_child = sample_public_spec(90, 0);
        veto_child.is_vetoed = true;
        let _ = tree
            .expand_child(crate::NodeId::ROOT, 1, &veto_child, &NullContextProvider)
            .expect("expand veto child");

        let frontier = tree.extract_frontier();
        let plan = decide_public_continuation(&frontier, &budget).expect("public plan");

        let mut table = LaneMountTable::new();
        table
            .mount(
                MountLaneKind::Anchor,
                UndirectedFragment::parse_bytes(b"alpha beta gamma").expect("anchor"),
            )
            .expect("mount anchor");
        table
            .mount(
                MountLaneKind::Pull,
                UndirectedFragment::parse_bytes(b"alpha blocked_term").expect("pull"),
            )
            .expect("mount pull");
        table
            .mount(
                MountLaneKind::Deny,
                UndirectedFragment::parse_bytes(b"blocked_term").expect("deny"),
            )
            .expect("mount deny");
        let mediation = table.derive_mediation(0).expect("mediation");

        let pareto_candidates = [PublicParetoCandidate::new_public(
            1,
            0,
            [16, 0, 0, 18],
            false,
        )];
        let pareto = evaluate_public_box_pareto(&pareto_candidates).expect("pareto");

        let part_budget = PartitionBudget {
            total_budget: 256,
            deny_reserved: 32,
            pull_reserved: 32,
            mediate_reserved: 16,
            slot_strategy: SlotStrategy::SharedSingleSlot,
        };
        let items = [PartitionItem {
            item_id: 1,
            lane: crate::EffectiveLaneKind::Anchor,
            cost: 16,
            content_digest64: 0x1122_3344,
            cache_stable: true,
            priority_rank: 0,
        }];
        let partition = plan_partition(&items, part_budget).expect("partition");

        let mut ring = PublicShadowTelemetryRing::new();
        let mut null_sink = NullPublicTelemetrySink;
        for step in 0..(SHADOW_TELEMETRY_RING_CAPACITY as u64 + 6) {
            let next_cost = if step == 10 { 500 } else { 16 };
            let tukey = ring.classify_next_cost_spike(next_cost);
            let mut ev = PublicShadowTelemetryEvent::from_public_turn(&PublicTelemetryTurnInput {
                step_seq: step,
                ablation_code: 5,
                tree: &tree,
                frontier: &frontier,
                plan: &plan,
                mediation: Some(&mediation),
                pareto: Some(&pareto),
                partition: Some(&partition),
                prev_effective_cost: ring.latest().map(|e| e.winner_effective_cost),
                prev_prefix_digest: ring.latest().map(|e| e.stable_prefix_digest),
                tukey_class: tukey,
                runtime_committed: true,
            });
            ev.winner_effective_cost = next_cost;
            ring.record_public_event(ev);
            null_sink.record_public_event(ev);
        }

        assert_eq!(ring.len(), SHADOW_TELEMETRY_RING_CAPACITY);
        assert_eq!(
            ring.total_recorded(),
            (SHADOW_TELEMETRY_RING_CAPACITY + 6) as u64
        );
        assert_eq!(ring.dropped_count(), 6);
        assert_eq!(ring.get_ordered(0).expect("oldest").step_seq, 6);
        let latest = ring.latest().expect("latest");
        assert_eq!(latest.step_seq, (SHADOW_TELEMETRY_RING_CAPACITY + 5) as u64);
        assert!(latest.has_flag(TELEMETRY_FLAG_MEDIATE_FIRED));
        assert!(latest.has_flag(TELEMETRY_FLAG_DENY_PRUNED));
        assert!(latest.has_flag(TELEMETRY_FLAG_PARETO_ACTIVE));
        assert!(latest.has_flag(TELEMETRY_FLAG_PREFIX_REUSED));
        assert!(latest.has_flag(TELEMETRY_FLAG_RUNTIME_COMMITTED));
        assert!(latest.has_flag(TELEMETRY_FLAG_UNTRUSTED_INGRESS));
        assert_eq!(latest.lacuna_label(), "interior");
        assert_eq!(
            latest.decision_kind.as_ascii_label(),
            "speculative_continue"
        );
        assert!(latest.route_lineage().is_some());

        let mut snap = [PublicShadowTelemetryEvent::zeroed(); 8];
        assert_eq!(ring.copy_ordered_snapshot(&mut snap), 8);
        assert_eq!(snap[0].step_seq, 6);
        assert_eq!(snap[7].step_seq, 13);

        // Step 10 spiked to 500 against a flat baseline of 16 -> HighOutlier + SPIKE_OUTLIER.
        let step10 = snap[4];
        assert_eq!(step10.step_seq, 10);
        assert_eq!(step10.tukey_label(), "high_outlier");
        assert!(step10.has_flag(TELEMETRY_FLAG_SPIKE_OUTLIER));

        ring.clear();
        assert!(ring.is_empty());
        assert_eq!(ring.total_recorded(), 0);
    }
}
