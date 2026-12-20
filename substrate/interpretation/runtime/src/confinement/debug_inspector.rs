// name: substrate/interpretation/runtime/src/confinement/debug_inspector.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Opt-in debug-only structural runtime inspector (`feature = "debug-inspector"`).
//!
//! Strictly OFF by default, confined to this single file, zero `std::env` / `.lmnk` overrides,
//! WASM-compatible (`0 unsafe`, `0 float`, `0 std::fs`), and hard-blocked at compile time in
//! release builds (`not(debug_assertions)`).

#[cfg(all(not(debug_assertions), feature = "debug-inspector"))]
compile_error!(
    "feature `debug-inspector` is strictly forbidden in release builds; disable it before building with --release"
);

/// Read-only structural diagnostic snapshot emitted strictly in debug builds when
/// `feature = "debug-inspector"` is explicitly enabled (`Copy`, zero secret payloads).
#[cfg(all(debug_assertions, feature = "debug-inspector"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DebugInspectorSnapshot {
    /// Immutable `public_base_crc32` of the active runtime topology graph.
    pub public_base_crc32: u32,
    /// Global logical macro epoch counter.
    pub macro_epoch: u32,
    /// Public-plane (`PublicOnly`) logical macro epoch counter.
    pub public_macro_epoch: u32,
    /// Whether irreversible `PublicOnly` broadcast lockout is currently latched.
    pub public_only_locked: bool,
    /// Total spaces in the active [`crate::TopologyGraph`].
    pub space_count: usize,
    /// Count of public-eligible spaces in the active [`crate::TopologyGraph`].
    pub public_space_count: usize,
    /// Currently live unpromoted ephemeral overlays in RAM.
    pub active_overlay_count: usize,
    /// Currently fault-isolated (`Suspended(FaultIsolated)`) spaces.
    pub fault_isolated_count: usize,
}

/// Captures a read-only [`DebugInspectorSnapshot`] of `rt` strictly in debug builds with
/// `feature = "debug-inspector"` enabled.
#[cfg(all(debug_assertions, feature = "debug-inspector"))]
#[must_use]
pub fn inspect_runtime_debug(rt: &crate::Runtime) -> DebugInspectorSnapshot {
    DebugInspectorSnapshot {
        public_base_crc32: rt.obs.pager.graph().public_base_crc32(),
        macro_epoch: rt.obs.macro_epoch.raw(),
        public_macro_epoch: rt.obs.telemetry_index.public_macro_epoch().raw(),
        public_only_locked: rt.is_public_only_locked(),
        space_count: rt.obs.pager.graph().len(),
        public_space_count: rt.obs.pager.graph().public_spaces().len(),
        active_overlay_count: rt.overlay_pool.summary().active_count,
        fault_isolated_count: rt.fault_isolated.len(),
    }
}

#[cfg(all(debug_assertions, feature = "debug-inspector"))]
impl crate::Runtime {
    /// Captures a read-only [`DebugInspectorSnapshot`] of this runtime (available strictly in
    /// debug builds with `feature = "debug-inspector"` enabled).
    #[must_use]
    pub fn debug_inspector_snapshot(&self) -> DebugInspectorSnapshot {
        inspect_runtime_debug(self)
    }
}

#[cfg(test)]
mod tests {
    #[cfg(all(debug_assertions, feature = "debug-inspector"))]
    #[test]
    fn debug_inspector_captures_structural_snapshot_without_mutating_runtime() {
        use liminika_kernel::{
            KernelMode, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec,
            PortSpec, ResidualPolicy, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
        };
        use liminika_liminal::{PolicyTag, TemporalKind};

        use super::inspect_runtime_debug;
        use crate::{
            AbsenceClockMode, DecayUnitSec, GraphBlueprint, PageLocator, RootDomain, Runtime,
            SpaceBlueprint,
        };

        let mut topo = SpaceTopology::empty();
        topo.port_count = 1;
        topo.lane_count = 1;
        topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.lanes[0] = LaneSpec::new(0b01, 0b01, 64, LANE_FLAG_BYPASS_OK);
        topo.recompute_masks();
        let bp = GraphBlueprint {
            spaces: vec![SpaceBlueprint {
                name: "pub_root".to_string(),
                parents: Vec::new(),
                required_parent_mask: 0,
                role_flags: PORT_ROLE_ANCHOR,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x1122_3344,
                space_tag: 1,
                topology: topo,
                bound_specs: [PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40); 2],
                residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
                page_locator: PageLocator {
                    blueprint_rel: "pub_root.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::DISABLED)),
                root_domain: Some(RootDomain::State),
            }],
            cross_links: Vec::new(),
        };
        let rt = Runtime::new_public_in_memory(&bp).expect("public runtime");
        let snap = rt.debug_inspector_snapshot();
        assert_eq!(snap, inspect_runtime_debug(&rt));
        assert_eq!(snap.public_base_crc32, rt.graph().public_base_crc32());
        assert_eq!(snap.macro_epoch, 0);
        assert_eq!(snap.public_macro_epoch, 0);
        assert!(snap.public_only_locked);
        assert_eq!(snap.space_count, 1);
        assert_eq!(snap.public_space_count, 1);
        assert_eq!(snap.active_overlay_count, 0);
        assert_eq!(snap.fault_isolated_count, 0);
    }
}
