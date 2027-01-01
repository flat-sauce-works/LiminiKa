// name: apps/liminika/kit/tests/llama_common/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared `feature = "llama"` blueprint compilation, runtime construction, and authentic `Lv.1`
//! `Clearance` minter reused across `app_sandbox_runtime_e2e`, `shadow_llama_composite_e2e`, and
//! `shadow_llama_retained_e2e` (`0 #[allow]`, `0` synthetic clearance forging).

use liminika_runtime::{
    Action, AgeEpochs, Clearance, DecayUnitSec, GraphBlueprint, JunctionMatchInfo, KernelInput,
    LACUNA_CODE_EXTERIOR, NoopStateStore, PortObservation, Q7_MAX, Runtime, ScopeFrame, ScopeMasks,
    SpaceId, StaticTelemetrySource, StepBudget, StepRequest, WallClockSec,
    compile_spec_to_blueprint, default_runtime_bounds, default_runtime_residual,
};
use liminika_spec::parse_and_validate_lmnk;

const BRIDGE_BLUEPRINT: &str = r#"// name: shadow_llama_bridge.lmnk
// SPDX-License-Identifier: MIT OR Apache-2.0

lmnk 1.0

space root_public {
    cadence = 1h

    port anchor_port {
        slot = 0
        role = anchor
        tags = pinned_guard
        restrict = pinned
    }

    port pub_port {
        slot = 1
        role = subspace
        restrict = pinned
    }

    port egress_port {
        slot = 2
        role = subspace
        tags = egress_sink
    }

    port local_port {
        slot = 3
        role = subspace
    }

    lane public_egress_lane {
        ports = anchor_port | pub_port | egress_port
        required = anchor_port | egress_port
        bypass_ok = true
        egress_path = true
    }

    lane public_lane {
        ports = anchor_port | pub_port
        required = anchor_port
        bypass_ok = true
    }

    lane local_lane {
        ports = anchor_port | local_port
        required = anchor_port | local_port
        bypass_ok = true
    }
}

space public_branch {
    parents = root_public:pub_port
    cadence = 1h

    port anchor_port {
        slot = 0
        role = anchor
        tags = pinned_guard
        restrict = pinned
    }

    port pub_port {
        slot = 1
        role = subspace
        restrict = pinned
    }

    port egress_port {
        slot = 2
        role = subspace
        tags = egress_sink
    }

    lane public_egress_lane {
        ports = anchor_port | pub_port | egress_port
        required = anchor_port | egress_port
        bypass_ok = true
        egress_path = true
    }

    lane public_lane {
        ports = anchor_port | pub_port
        required = anchor_port
        bypass_ok = true
    }
}

space confined_branch {
    parents = root_public:local_port
    zone = confined
    tags = secret
    cadence = 10m
}
"#;

/// Public branch `SpaceId` in [`compile_bridge_blueprint`].
pub const PUBLIC_SPACE: SpaceId = SpaceId(1);
/// Confined branch `SpaceId` in [`compile_bridge_blueprint`].
pub const CONFINED_SPACE: SpaceId = SpaceId(2);

/// Compiles the canonical 3-space dual-zone Shadow x Llama integration blueprint.
pub fn compile_bridge_blueprint() -> GraphBlueprint {
    let spec = parse_and_validate_lmnk(BRIDGE_BLUEPRINT).expect("valid bridge blueprint");
    compile_spec_to_blueprint(
        &spec,
        "shadow_llama_bridge.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compiled bridge blueprint")
}

/// Builds a fresh default-LRU [`Runtime`] over `bp`.
pub fn build_bridge_runtime(bp: &GraphBlueprint) -> Runtime {
    Runtime::with_default_lru(
        bp,
        Box::new(NoopStateStore::new()),
        DecayUnitSec::DISABLED,
        WallClockSec::new(1_000),
    )
    .expect("bridge runtime")
}

/// Authentic `Lv.1` [`Clearance`] minter driving [`Runtime::step_space`] for public and confined
/// bridge spaces.
pub struct ClearanceMinter {
    rt: Runtime,
    tick: u64,
}

impl ClearanceMinter {
    /// Creates a new [`ClearanceMinter`] initialized from `bp`.
    pub fn new(bp: &GraphBlueprint) -> Self {
        Self {
            rt: build_bridge_runtime(bp),
            tick: 1_000,
        }
    }

    /// Returns the compiled `topology_crc32` bound to `space`.
    pub fn crc32_for(&self, space: SpaceId) -> u32 {
        self.rt
            .graph()
            .node(space)
            .expect("space node")
            .topology_crc32
    }

    fn step_for_action(&mut self, focus_id: SpaceId) -> Clearance<Action, JunctionMatchInfo> {
        self.tick += 1;
        let node = *self.rt.graph().node(focus_id).expect("space node");
        let sig = node.locality_sig_hint;
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b0111,
            read: 0b0111,
            write: 0b0111,
        });
        for obs in input.observations.iter_mut().take(3) {
            *obs = PortObservation {
                locality_sig: sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_EXTERIOR,
                policy_tag: 0,
                restrict_mask: 0,
                conflict_q7: 64,
                deficit_q7: 0,
                confidence_q7: Q7_MAX,
                obs_flags: 0,
                age_epochs: AgeEpochs::ZERO,
                reserved: 0,
            };
        }
        let telemetry = StaticTelemetrySource::new([1_024, 1_024]);
        let mut budget = StepBudget::new(8);
        let mut outcome = self
            .rt
            .step_space(
                StepRequest {
                    focus_id,
                    base_input: &input,
                    query_sig: sig,
                    telemetry: &telemetry,
                    hop_budget: &mut budget,
                    now_unix_sec: WallClockSec::new(self.tick),
                },
                None,
            )
            .expect("step_space must succeed");
        outcome
            .decision
            .junctions
            .primary_action_clearance
            .take()
            .expect("action clearance")
    }

    /// Mints an authentic `Action` clearance on [`PUBLIC_SPACE`].
    pub fn mint_public(&mut self) -> Clearance<Action, JunctionMatchInfo> {
        self.step_for_action(PUBLIC_SPACE)
    }

    /// Mints an authentic `Action` clearance on [`CONFINED_SPACE`].
    pub fn mint_confined(&mut self) -> Clearance<Action, JunctionMatchInfo> {
        self.step_for_action(CONFINED_SPACE)
    }
}
