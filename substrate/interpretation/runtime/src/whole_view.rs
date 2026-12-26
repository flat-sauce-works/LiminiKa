// name: substrate/interpretation/runtime/src/whole_view.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Visibility-scoped, zero-copy read-only whole-view projection ([`WholeView`]) unifying
//! structural topology, temporal/tension telemetry, space epoch headers, and physical resource axis
//! headroom under one single source of truth owned by [`crate::Runtime`].
//!
//! Security boundary:
//! - Inner runtime references remain strictly private so callers holding a
//!   [`TelemetryScope::PublicOnly`] view have zero escape hatch to read raw
//!   [`crate::ObserverIndex`], [`crate::TopologyGraph`], [`crate::DynamicSpaceTable`], or
//!   local-plane telemetry for confined spaces.
//! - Shared physical resource headroom ([`AxisTelemetrySnapshot`]) carries only anonymous
//!   `AxisId(0..8)` headroom and hysteresis counters (never space names, focus flags, or eviction
//!   identities), so both visibility scopes may inspect physical axis headroom safely.

use std::fmt;

use liminika_codec::{
    Level1ShadowTraceBundle, Level1TraceBundle, TRACE_HEADER_FLAG_INGRESS_WRAPPED,
};
use liminika_liminal::{BoundaryPulse, Lacuna, LogicalEpoch, Q7_UNIT};

use crate::broker::{AxisId, AxisTelemetrySnapshot, MAX_BROKER_AXES};
use crate::clock::MonotonicWallClock;
use crate::observer_index::SpaceEpochHeader;
use crate::overlay::{
    OverlayHandle, OverlayPool, OverlayPoolSummary, OverlaySnapshot, PromotedOverlayRecord,
};
use crate::runtime::RuntimeObservableState;
use crate::telemetry_map::{
    BoundaryStrain, MapFilter, MapTelemetrySnapshot, TelemetryScope, is_pulse_public_eligible,
    is_space_public_eligible, render_live_telemetry_map_mermaid_scoped,
    render_static_telemetry_map_mermaid_scoped,
};
use crate::topology_graph::{ExecutorSlotId, SpaceId, SpaceNode};
use crate::trace::{PublicIngressRing, PublicTraceStore};

/// Visibility-scoped Tier-2 warm-pool occupancy and eviction summary (`Copy`).
///
/// Under [`TelemetryScope::PublicOnly`], every counter reflects strictly the isolated public
/// warm-pool partition (`[0..public_warm_cap]`), guaranteeing invariance under confined churn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmPoolViewStats {
    /// Available Tier-2 warm-pool slots visible in this scope.
    pub capacity: usize,
    /// Currently occupied Tier-2 warm-pool slots visible in this scope.
    pub occupied: usize,
    /// Cumulative Tier-2 warm-pool reuse evictions visible in this scope.
    pub evictions: u64,
}

/// Zero-copy, visibility-enforced read-only whole-view projection over [`crate::Runtime`].
///
/// Composes structural topology, prior/live domain telemetry, space epoch headers, residency state,
/// and anonymous physical axis headroom without allocating or exposing unfiltered references.
/// Under [`TelemetryScope::PublicOnly`], `overlay_pool` is strictly `None` (zero pointer to
/// confined overlay state, `INV-09` type-level physical separation), keeping the handle `16 B`
/// (`<= 24 B`). Custom [`fmt::Debug`] formatting emits strictly scope-safe summary members so
/// formatting a [`TelemetryScope::PublicOnly`] view never prints private local-plane internals.
#[derive(Clone, Copy)]
pub struct WholeView<'a> {
    obs: &'a RuntimeObservableState,
    overlay_pool: Option<&'a OverlayPool>,
}

const _: () = assert!(core::mem::size_of::<WholeView<'_>>() <= 24);

impl fmt::Debug for WholeView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "WholeView {{ scope: {:?}, effective_macro_epoch: {:?}, \
             visible_space_count: {}, tightest_axis: {:?} }}",
            self.scope(),
            self.effective_macro_epoch(),
            self.visible_space_count(),
            self.tightest_axis()
        )
    }
}

impl<'a> WholeView<'a> {
    #[inline(always)]
    #[must_use]
    pub(crate) const fn new(
        obs: &'a RuntimeObservableState,
        overlay_pool: Option<&'a OverlayPool>,
    ) -> Self {
        Self { obs, overlay_pool }
    }

    /// Borrows the public-zone [`PublicTraceStore`] (`0` confined entries; safe in both scopes).
    #[inline(always)]
    #[must_use]
    pub const fn public_trace_store(&self) -> &'a PublicTraceStore {
        &self.obs.public_trace_store
    }

    /// Borrows the public-zone [`PublicIngressRing`] (`0` confined entries; safe in both scopes).
    #[inline(always)]
    #[must_use]
    pub const fn public_ingress_ring(&self) -> &'a PublicIngressRing {
        &self.obs.public_ingress_ring
    }

    /// Packages the public trace store and recorded public ingress skeleton into a deterministic
    /// [`Level1TraceBundle`] (`0` confined entries in both scopes).
    #[must_use]
    pub fn to_level1_trace_bundle(&self) -> Level1TraceBundle {
        self.obs.public_trace_store.to_level1_bundle(
            self.obs.pager.graph().public_base_crc32(),
            self.obs.public_ingress_ring.snapshot_entries(),
        )
    }

    /// Packages the public trace store, `0x0402` ingress skeleton, and paired `0x0403` width-4
    /// public shadow ingress into a complete [`Level1ShadowTraceBundle`] (`0` confined entries in
    /// both scopes).
    #[must_use]
    pub fn to_level1_shadow_trace_bundle(&self) -> Level1ShadowTraceBundle {
        let header_flags = if self.obs.public_ingress_ring.is_complete_from_genesis() {
            0
        } else {
            TRACE_HEADER_FLAG_INGRESS_WRAPPED
        };
        self.obs.public_trace_store.to_level1_shadow_bundle(
            self.obs.pager.graph().public_base_crc32(),
            self.obs.public_ingress_ring.snapshot_entries(),
            self.obs.public_ingress_ring.snapshot_shadow_entries(),
            self.obs.pager.decay_unit_sec().raw(),
            header_flags,
        )
    }

    /// Returns the visibility partition enforced by this projection.
    #[inline(always)]
    #[must_use]
    pub const fn scope(&self) -> TelemetryScope {
        match self.overlay_pool {
            None => TelemetryScope::PublicOnly,
            Some(_) => TelemetryScope::LocalInclusive,
        }
    }

    /// Returns the completed macro epoch visible in this scope (`public_macro_epoch` under
    /// [`TelemetryScope::PublicOnly`]; global `macro_epoch` under
    /// [`TelemetryScope::LocalInclusive`]).
    #[inline(always)]
    #[must_use]
    pub const fn effective_macro_epoch(&self) -> LogicalEpoch {
        match self.scope() {
            TelemetryScope::PublicOnly => self.obs.telemetry_index.public_macro_epoch(),
            TelemetryScope::LocalInclusive => self.obs.macro_epoch,
        }
    }

    /// Returns the host-global [`MonotonicWallClock`] strictly under
    /// [`TelemetryScope::LocalInclusive`] (`None` under [`TelemetryScope::PublicOnly`] so
    /// confidential wall-clock high-water advances cannot leak to portable observers).
    #[inline(always)]
    #[must_use]
    pub const fn physical_clock(&self) -> Option<MonotonicWallClock> {
        match self.scope() {
            TelemetryScope::PublicOnly => None,
            TelemetryScope::LocalInclusive => Some(self.obs.physical_clock),
        }
    }

    /// Returns the committed cold-path [`BoundaryStrain`] for [`Self::scope`] (`public_strain`
    /// under [`TelemetryScope::PublicOnly`]; `local_strain` under
    /// [`TelemetryScope::LocalInclusive`]).
    #[inline(always)]
    #[must_use]
    pub fn boundary_strain(&self) -> BoundaryStrain {
        self.obs.telemetry_index.live_strain(self.scope())
    }

    /// Returns the prior-epoch (`t - 1`) latched [`BoundaryStrain`] for [`Self::scope`].
    #[inline(always)]
    #[must_use]
    pub fn prior_boundary_strain(&self) -> BoundaryStrain {
        self.obs.telemetry_index.prior_strain(self.scope())
    }

    /// Returns the heartbeat-resistant 32-deviation-turn window of `id` when both `id` and its
    /// latest pulse satisfy [`Self::scope`] (`None` for confined or dynamically confidential
    /// spaces under [`TelemetryScope::PublicOnly`]).
    #[inline]
    #[must_use]
    pub fn space_deviation_window(&self, id: SpaceId) -> Option<u32> {
        if !self.is_space_visible(id) || self.is_dynamic_pulse_public_redacted(id) {
            return None;
        }
        Some(
            self.obs
                .observer_index
                .effective_deviation_window(id, self.scope()),
        )
    }

    /// Returns pure-integer deviation co-activity `(popcnt(A & B), popcnt(A | B))` between `a` and
    /// `b` when both spaces satisfy [`Self::scope`] (`None` if either is hidden/redacted).
    #[inline]
    #[must_use]
    pub fn deviation_coactivity(&self, a: SpaceId, b: SpaceId) -> Option<(u32, u32)> {
        if !self.is_space_visible(a)
            || !self.is_space_visible(b)
            || self.is_dynamic_pulse_public_redacted(a)
            || self.is_dynamic_pulse_public_redacted(b)
        {
            return None;
        }
        Some(
            self.obs
                .observer_index
                .deviation_coactivity(a, b, self.scope()),
        )
    }

    /// Returns bounded [`OverlayPoolSummary`] strictly under [`TelemetryScope::LocalInclusive`]
    /// (`None` under [`TelemetryScope::PublicOnly`] for 0-bit overlay non-interference).
    #[inline]
    #[must_use]
    pub fn overlay_summary(&self) -> Option<OverlayPoolSummary> {
        self.overlay_pool.map(OverlayPool::summary)
    }

    /// Returns a read-only [`OverlaySnapshot`] for `handle` strictly under
    /// [`TelemetryScope::LocalInclusive`] (`None` under [`TelemetryScope::PublicOnly`] or for
    /// stale handles).
    #[inline]
    #[must_use]
    pub fn overlay_snapshot(&self, handle: OverlayHandle) -> Option<OverlaySnapshot> {
        self.overlay_pool.and_then(|pool| pool.snapshot(handle))
    }

    /// Borrows the `local_only` promoted overlay ledger strictly under
    /// [`TelemetryScope::LocalInclusive`] (`None` under [`TelemetryScope::PublicOnly`]).
    #[inline]
    #[must_use]
    pub fn promoted_overlays(&self) -> Option<&'a [PromotedOverlayRecord]> {
        self.overlay_pool.map(OverlayPool::promoted_records)
    }

    /// Returns whether any `local_only` ephemeral overlay slot currently retains live transient
    /// state in RAM strictly under [`TelemetryScope::LocalInclusive`] (`None` under
    /// [`TelemetryScope::PublicOnly`]).
    #[inline]
    #[must_use]
    pub fn has_overlay_residue(&self) -> Option<bool> {
        self.overlay_pool.map(OverlayPool::has_transient_residue)
    }

    /// Borrows the live (in-progress) typed [`MapTelemetrySnapshot`] for [`Self::scope`].
    #[inline(always)]
    #[must_use]
    pub fn live_telemetry(&self) -> &'a MapTelemetrySnapshot {
        self.obs.telemetry_index.live_snapshot(self.scope())
    }

    /// Borrows the committed prior-epoch (`t - 1`) typed [`MapTelemetrySnapshot`] for
    /// [`Self::scope`].
    #[inline(always)]
    #[must_use]
    pub fn prior_telemetry(&self) -> &'a MapTelemetrySnapshot {
        self.obs.telemetry_index.prior_epoch_snapshot(self.scope())
    }

    /// Borrows the shared anonymous physical axis headroom snapshot (`AxisId(0..8)`).
    #[inline(always)]
    #[must_use]
    pub const fn axis_telemetry(&self) -> &'a AxisTelemetrySnapshot {
        self.obs.broker.telemetry_snapshot()
    }

    /// Returns the globally tightest observed anonymous [`AxisId`] (`None` before first broker
    /// arbitration tick).
    #[inline(always)]
    #[must_use]
    pub const fn tightest_axis(&self) -> Option<AxisId> {
        self.axis_telemetry().tightest_axis
    }

    /// Returns the tightest observed anonymous [`AxisId`] among the axes selected by `axis_mask`
    /// in `O(1)` (`None` when no axis in `axis_mask` has been observed yet).
    #[inline(always)]
    #[must_use]
    pub const fn tightest_axis_for_mask(&self, axis_mask: u8) -> Option<AxisId> {
        self.axis_telemetry().tightest_axis_for_mask(axis_mask)
    }

    /// Returns visibility-partitioned Tier-2 warm-pool statistics (`PublicOnly` exposes strictly
    /// the public partition, invariant under confined multi-observer churn).
    #[must_use]
    pub fn warm_pool_stats(&self) -> WarmPoolViewStats {
        self.obs.observer_index.warm_pool_stats(self.scope())
    }

    /// Returns `true` when `id` exists in the graph and is authorized for [`Self::scope`].
    #[inline]
    #[must_use]
    pub fn is_space_visible(&self, id: SpaceId) -> bool {
        let Some(node) = self.obs.pager.graph().node(id) else {
            return false;
        };
        match self.scope() {
            TelemetryScope::LocalInclusive => true,
            TelemetryScope::PublicOnly => is_space_public_eligible(
                node.is_local_only,
                node.transitive_tags,
                node.transitive_restrict,
            ),
        }
    }

    /// Returns the count of spaces visible under [`Self::scope`] in `O(1)` (reads strictly from
    /// the precomputed public space index under [`TelemetryScope::PublicOnly`], performing zero
    /// touches of `local_only` or secret-tainted spaces).
    #[must_use]
    pub fn visible_space_count(&self) -> usize {
        match self.scope() {
            TelemetryScope::LocalInclusive => self.obs.pager.graph().len(),
            TelemetryScope::PublicOnly => self.obs.pager.graph().public_spaces().len(),
        }
    }

    /// Selects space identifiers matching `filter` strictly within [`Self::scope`] (`O(K)`).
    #[must_use]
    pub fn filter_spaces(&self, filter: MapFilter) -> Vec<SpaceId> {
        self.obs
            .pager
            .graph()
            .filter_spaces_scoped(filter, self.scope())
    }

    /// Selects space identifiers matching `filter` strictly within [`Self::scope`] together with
    /// the exact deterministic count of graph nodes scanned during selection.
    #[must_use]
    pub fn filter_spaces_with_scan_count(&self, filter: MapFilter) -> (Vec<SpaceId>, usize) {
        self.obs
            .pager
            .graph()
            .filter_spaces_scoped_counted(filter, self.scope())
    }

    /// Returns the cumulative deterministic internal scan iteration counter of [`Self::scope`]'s
    /// isolated telemetry plane (`PublicOnly` never scans `local_only` slots).
    #[inline(always)]
    #[must_use]
    pub fn telemetry_scan_iterations(&self) -> u64 {
        self.obs.telemetry_index.plane_scan_iterations(self.scope())
    }

    /// Borrows the registered name of `id` when visible in [`Self::scope`] (`None` for confined
    /// spaces under [`TelemetryScope::PublicOnly`]).
    #[inline]
    #[must_use]
    pub fn space_name(&self, id: SpaceId) -> Option<&'a str> {
        if self.is_space_visible(id) {
            self.obs.pager.graph().name(id)
        } else {
            None
        }
    }

    /// Borrows the immutable [`SpaceNode`] metadata of `id` when visible in [`Self::scope`]
    /// (`None` for confined spaces under [`TelemetryScope::PublicOnly`]).
    #[inline]
    #[must_use]
    pub fn space_node(&self, id: SpaceId) -> Option<&'a SpaceNode> {
        if self.is_space_visible(id) {
            self.obs.pager.graph().node(id)
        } else {
            None
        }
    }

    /// Borrows the latest [`BoundaryPulse`] of `id` when both the space and pulse satisfy
    /// [`Self::scope`] (`None` for confined spaces or dynamically confidential pulses under
    /// [`TelemetryScope::PublicOnly`]).
    #[inline]
    #[must_use]
    pub fn space_pulse(&self, id: SpaceId) -> Option<&'a BoundaryPulse> {
        if !self.is_space_visible(id) {
            return None;
        }
        self.obs.pager.dynamic().pulse(id).filter(|p| {
            self.scope() == TelemetryScope::LocalInclusive || is_pulse_public_eligible(p)
        })
    }

    #[inline]
    fn is_dynamic_pulse_public_redacted(&self, id: SpaceId) -> bool {
        self.scope() == TelemetryScope::PublicOnly
            && self
                .obs
                .pager
                .dynamic()
                .pulse(id)
                .is_some_and(|p| !is_pulse_public_eligible(p))
    }

    /// Returns the recorded [`Lacuna`] classification of `id` when both the space and its latest
    /// pulse satisfy [`Self::scope`] (`None` for confined spaces or dynamically confidential
    /// pulses under [`TelemetryScope::PublicOnly`]).
    #[inline]
    #[must_use]
    pub fn space_lacuna(&self, id: SpaceId) -> Option<Lacuna> {
        if !self.is_space_visible(id) || self.is_dynamic_pulse_public_redacted(id) {
            return None;
        }
        Some(self.obs.pager.dynamic().space_lacuna(id))
    }

    /// Returns the cumulative step count of `id` when both the space and its latest pulse satisfy
    /// [`Self::scope`] (`None` for confined spaces or dynamically confidential pulses under
    /// [`TelemetryScope::PublicOnly`]).
    #[inline]
    #[must_use]
    pub fn space_step_count(&self, id: SpaceId) -> Option<u32> {
        if !self.is_space_visible(id) || self.is_dynamic_pulse_public_redacted(id) {
            return None;
        }
        Some(self.obs.pager.dynamic().step_count(id))
    }

    /// Returns whether `id` has unflushed dirty resident state strictly under
    /// [`TelemetryScope::LocalInclusive`] (`None` under [`TelemetryScope::PublicOnly`] or for
    /// unknown spaces).
    #[inline]
    #[must_use]
    pub fn space_is_dirty(&self, id: SpaceId) -> Option<bool> {
        if self.scope() != TelemetryScope::LocalInclusive || !self.is_space_visible(id) {
            return None;
        }
        Some(self.obs.pager.dynamic().is_dirty(id))
    }

    /// Returns the total count of spaces currently resident in the LRU pager strictly under
    /// [`TelemetryScope::LocalInclusive`] (`None` under [`TelemetryScope::PublicOnly`] so confined
    /// paging occupancy cannot leak).
    #[inline]
    #[must_use]
    pub fn resident_space_count(&self) -> Option<usize> {
        match self.scope() {
            TelemetryScope::PublicOnly => None,
            TelemetryScope::LocalInclusive => Some(self.obs.pager.resident_count()),
        }
    }

    /// Returns the count of strictly public-eligible spaces currently resident in the isolated
    /// public LRU partition in `O(1)` (`0` touches of confined spaces; invariant under confined
    /// churn).
    #[inline]
    #[must_use]
    pub fn public_resident_space_count(&self) -> usize {
        self.obs.pager.public_resident_count()
    }

    /// Returns the count of confined spaces currently resident in the confined LRU partition
    /// strictly under [`TelemetryScope::LocalInclusive`] (`None` under
    /// [`TelemetryScope::PublicOnly`]).
    #[inline]
    #[must_use]
    pub fn confined_resident_space_count(&self) -> Option<usize> {
        match self.scope() {
            TelemetryScope::PublicOnly => None,
            TelemetryScope::LocalInclusive => Some(self.obs.pager.confined_resident_count()),
        }
    }

    /// Returns the executor slot handles currently resident in the LRU pager strictly under
    /// [`TelemetryScope::LocalInclusive`] (`None` under [`TelemetryScope::PublicOnly`]).
    #[must_use]
    pub fn resident_executor_slots(&self) -> Option<Vec<ExecutorSlotId>> {
        match self.scope() {
            TelemetryScope::PublicOnly => None,
            TelemetryScope::LocalInclusive => Some(self.obs.pager.resident_executor_slots()),
        }
    }

    /// Returns the combined estimated RAM bytes of the immutable graph and dynamic pulse table
    /// strictly under [`TelemetryScope::LocalInclusive`] (`None` under
    /// [`TelemetryScope::PublicOnly`]).
    #[must_use]
    pub fn estimated_index_ram_bytes(&self) -> Option<usize> {
        match self.scope() {
            TelemetryScope::PublicOnly => None,
            TelemetryScope::LocalInclusive => Some(
                self.obs.pager.graph().estimated_ram_bytes()
                    + self.obs.pager.dynamic().estimated_ram_bytes(),
            ),
        }
    }

    /// Returns a copy of the Tier-1 [`SpaceEpochHeader`] for `id` when both `id` and its
    /// latest pulse satisfy [`Self::scope`] (`None` for confined spaces or dynamically
    /// confidential pulses under [`TelemetryScope::PublicOnly`]).
    ///
    /// Contract note: a portable space executing a dynamic `POLICY_TAG_SECRET` turn has its
    /// epoch header redacted while that pulse is latest, but still increments its own cumulative
    /// [`SpaceEpochHeader::local_epoch`] (observable once superseded by a subsequent public
    /// turn). Confidential workloads requiring strict 0-bit non-interference must reside in
    /// `local_only` spaces.
    #[inline]
    #[must_use]
    pub fn space_epoch_header(&self, id: SpaceId) -> Option<SpaceEpochHeader> {
        if !self.is_space_visible(id) || self.is_dynamic_pulse_public_redacted(id) {
            return None;
        }
        self.obs.observer_index.header(id, self.scope()).copied()
    }

    /// Returns the global last-active macro epoch for `id` strictly under
    /// [`TelemetryScope::LocalInclusive`] (`None` under [`TelemetryScope::PublicOnly`] so global
    /// epoch advances from confidential turns never leak).
    #[inline]
    #[must_use]
    pub fn space_last_active_macro_epoch(&self, id: SpaceId) -> Option<LogicalEpoch> {
        if self.scope() != TelemetryScope::LocalInclusive || !self.is_space_visible(id) {
            return None;
        }
        Some(
            self.obs
                .observer_index
                .last_active_macro_epoch(id, self.scope()),
        )
    }

    /// Renders a Mode-1 static blueprint Mermaid diagram over `filter` honoring [`Self::scope`].
    #[must_use]
    pub fn render_static_mermaid(&self, filter: MapFilter) -> String {
        render_static_telemetry_map_mermaid_scoped(self.obs.pager.graph(), filter, self.scope())
    }

    /// Renders a Mode-2 live runtime telemetry Mermaid diagram over `filter` honoring
    /// [`Self::scope`].
    #[must_use]
    pub fn render_live_mermaid(&self, filter: MapFilter) -> String {
        render_live_telemetry_map_mermaid_scoped(
            self.obs.pager.graph(),
            self.obs.pager.dynamic(),
            &self.obs.observer_index,
            filter,
            self.scope(),
        )
    }

    /// Renders a Mode-2 live runtime telemetry Mermaid diagram over `filter` honoring
    /// [`Self::scope`], appending a non-secret anonymous physical-axis headroom subgraph whenever
    /// at least one broker axis has been observed.
    #[must_use]
    pub fn render_live_mermaid_with_axes(&self, filter: MapFilter) -> String {
        let mut out = self.render_live_mermaid(filter);
        let axis_telemetry = self.axis_telemetry();
        if axis_telemetry.observed_mask == 0 {
            return out;
        }
        out.push_str("  subgraph PhysicalAxes[\"Physical Resource Axes\"]\n");
        for idx in 0..MAX_BROKER_AXES {
            if ((axis_telemetry.observed_mask >> idx) & 1) == 0 {
                continue;
            }
            let entry = axis_telemetry.axes[idx];
            let status = if entry.ceiling_or_fault {
                "CEILING_OR_FAULT"
            } else if entry.under_pressure {
                "PRESSURE"
            } else {
                "NOMINAL"
            };
            let hold = if entry.under_pressure {
                format!("p_hold={}", entry.pressure_hold.raw())
            } else {
                format!("n_hold={}", entry.nominal_hold.raw())
            };
            let tight = if axis_telemetry.tightest_axis.map(AxisId::index) == Some(idx) {
                " TIGHTEST"
            } else {
                ""
            };
            out.push_str(&format!(
                "    AX{idx}[\"Axis {idx} [{status}{tight}, hr={}/{Q7_UNIT}, {hold}]\"]\n",
                entry.headroom_q7
            ));
        }
        out.push_str("  end\n");
        out
    }
}
