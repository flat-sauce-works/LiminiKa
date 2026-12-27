// name: apps/liminika/llama/tests/common/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared real-`Lv.1` kernel clearance helpers for `liminika-llama` integration tests (`0` permit
//! backdoors; every permit is minted through authentic `step_kernel_validated`).

use liminika_kernel::{
    ContactLens, JunctionMatchInfo, JunctionPolicy, KernelInput, KernelMode, KernelPolicy,
    KernelState, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec,
    ResidualPolicy, SpaceTopology, ValidatedTopology, step_kernel_validated,
};
use liminika_liminal::{
    Action, Clearance, LACUNA_CODE_EXTERIOR, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PolicyTag,
    PortObservation, Q7_MAX, RESTRICT_LOCAL_ONLY, ScopeFrame, ScopeMasks,
};
use liminika_runtime::{EgressPermit, LoopbackConfinedPermit};

/// Synthetic non-zero topology CRC32 bound to test permits.
pub const TEST_TOPOLOGY_CRC32: u32 = 0xCAFE_BABE;

/// Executes a real `Lv.1` [`step_kernel_validated`] step to mint an authentic
/// [`Clearance<Action, JunctionMatchInfo>`] with the given port policy tags and restrictions.
pub fn step_for_action_clearance(
    port_tags: PolicyTag,
    port_restrict: u8,
) -> Option<Clearance<Action, JunctionMatchInfo>> {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 2;
    topo.lane_count = 1;
    topo.ports[0] = PortSpec::new(port_tags, port_restrict, PORT_ROLE_ANCHOR);
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
    topo.lanes[0] = LaneSpec::new(0b11, 0b10, 64, LANE_FLAG_BYPASS_OK);
    topo.recompute_masks();
    let validated = ValidatedTopology::try_new(topo).expect("valid topology");
    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
        contact_lens: ContactLens::open(0x5566_7788, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 8,
    };
    let mut state = KernelState::new(0, 0);
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b11,
        read: 0b11,
        write: 0,
    });
    input.observations[0] = PortObservation {
        locality_sig: 0x5566_7788,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        conflict_q7: 64,
        confidence_q7: Q7_MAX,
        ..PortObservation::unobserved()
    };
    input.observations[1] = PortObservation {
        locality_sig: 0x5566_7788,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        conflict_q7: 64,
        confidence_q7: Q7_MAX,
        ..PortObservation::unobserved()
    };
    let decision = step_kernel_validated(validated.as_ref(), &policy, &mut state, &input);
    decision.junctions.primary_action_clearance
}

/// Mints a real public [`EgressPermit`] via `step_kernel_validated`.
pub fn mint_test_public_permit() -> EgressPermit {
    let action = step_for_action_clearance(PolicyTag::NONE, 0).expect("clean action clearance");
    EgressPermit::from_action_clearance(action, TEST_TOPOLOGY_CRC32, true)
        .expect("clean action mints EgressPermit")
}

/// Mints a real [`LoopbackConfinedPermit`] via `step_kernel_validated`.
pub fn mint_test_confined_permit() -> LoopbackConfinedPermit {
    let action = step_for_action_clearance(
        PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
        RESTRICT_LOCAL_ONLY,
    )
    .expect("confined space mints local Action clearance");
    LoopbackConfinedPermit::from_action_clearance(action, TEST_TOPOLOGY_CRC32)
        .expect("confined action mints LoopbackConfinedPermit")
}
