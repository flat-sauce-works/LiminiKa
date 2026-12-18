// name: substrate/interpretation/runtime/tests/side_channel_non_interference.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Adversarial non-interference and taint-propagation tests for `MapTelemetryIndex`,
//! `DomainRuntime`, and `ObserverIndex` Tier-2 warm-pool partitioning.

use liminika_kernel::{
    KernelInput, KernelMode, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_TEMPORAL,
    PORT_ROLE_TOPOLOGY_VIEW, PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology,
    StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{
    AgeEpochs, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LogicalEpoch, POLICY_TAG_EGRESS_SINK,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN,
    PolicyTag, PortObservation, Q7_MAX, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED,
    ScopeFrame, TagClause, TemporalKind,
};
use liminika_runtime::{
    AxisId, AxisReading, AxisTelemetrySource, BrokerDomain, DecayUnitSec, DomainId,
    DomainMapFilter, DomainRuntime, DomainStepRequest, ExecutorSlotHook, ExecutorSlotId,
    GraphBlueprint, MapTelemetryIndex, NoopStateStore, ObserverChannel, ObserverIndex, OffloadTier,
    PageLocator, PulseVisibility, ReclaimResult, SlotHookError, SlotHookErrorKind, SpaceBlueprint,
    SpaceId, TelemetryPulseUpdate, TelemetryScope, WallClockSec,
};

struct StaticTelemetrySource([u16; 2]);

impl AxisTelemetrySource for StaticTelemetrySource {
    fn sample_q15(&self) -> [u16; 2] {
        self.0
    }

    fn faults(&self) -> [bool; 2] {
        [false, false]
    }
}

fn default_bounds() -> [PhysicalBoundSpec; 2] {
    [
        PhysicalBoundSpec::new(28_000, 2_048, 2, 16, 40),
        PhysicalBoundSpec::new(28_000, 2_048, 2, 16, 40),
    ]
}

fn default_residual() -> ResidualPolicy {
    ResidualPolicy::new(KernelMode::Strict, 2, 8, 0)
}

fn make_portable_egress_view_topo() -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 4;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_TEMPORAL,
    );
    topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TOPOLOGY_VIEW);
    topo.ports[3] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
    topo.recompute_masks();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.lane_count = 4;
    topo.lanes[0] = LaneSpec::new(0b0011, 0b0011, 16, LANE_FLAG_BYPASS_OK);
    topo.lanes[1] = LaneSpec::new(0b0111, 0b0010, 32, 0);
    topo.lanes[2] = LaneSpec::new(0b0111, 0b0001, 30, 0);
    topo.lanes[3] = LaneSpec::new(0b1111, 0b0010, 28, 0);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn make_secret_vault_topo() -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 2;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
        RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        PORT_ROLE_TEMPORAL,
    );
    topo.ports[1] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_TEMPORAL,
    );
    topo.recompute_masks();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.lane_count = 2;
    topo.lanes[0] = LaneSpec::new(0b0011, 0b0001, 28, 0);
    topo.lanes[1] = LaneSpec::new(0b0011, 0b0010, 24, 0);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn make_space(
    name: &str,
    is_local_only: bool,
    topology: SpaceTopology,
    sig_hint: u32,
) -> SpaceBlueprint {
    SpaceBlueprint {
        name: name.to_string(),
        parent: None,
        parent_port: 0,
        role_flags: 0,
        temporal_kind: TemporalKind::Temporal,
        is_local_only,
        locality_sig_hint: sig_hint,
        domain_tag: 0,
        topology,
        bound_specs: default_bounds(),
        residual: default_residual(),
        page_locator: PageLocator {
            blueprint_rel: format!("{name}.lmnk"),
            state_rel: None,
        },
        executor_slot: None,
        absence_mode: None,
        root_domain: None,
    }
}

fn calm_portable_input(sig: u32) -> KernelInput {
    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::new(0b0010, 0b0011, 0);
    inp.observations[0] = PortObservation {
        locality_sig: sig,
        pressure_q15: 0,
        lacuna_code: LACUNA_CODE_INTERIOR,
        policy_tag: POLICY_TAG_PINNED_GUARD,
        restrict_mask: 0,
        conflict_q7: 0,
        deficit_q7: 0,
        confidence_q7: Q7_MAX,
        obs_flags: 0,
        age_epochs: AgeEpochs::ZERO,
        reserved: 0,
    };
    inp.observations[1] = PortObservation {
        locality_sig: sig,
        pressure_q15: 0,
        lacuna_code: LACUNA_CODE_INTERIOR,
        policy_tag: POLICY_TAG_UNTRUSTED_IN,
        restrict_mask: 0,
        conflict_q7: 0,
        deficit_q7: 0,
        confidence_q7: 100,
        obs_flags: 0,
        age_epochs: AgeEpochs::ZERO,
        reserved: 0,
    };
    inp
}

fn secret_tension_input(sig: u32) -> KernelInput {
    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::new(0b0001, 0b0011, 0);
    inp.observations[0] = PortObservation {
        locality_sig: sig,
        pressure_q15: 0,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        policy_tag: POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY,
        restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        conflict_q7: 110,
        deficit_q7: 0,
        confidence_q7: 120,
        obs_flags: 0,
        age_epochs: AgeEpochs::new(2),
        reserved: 0,
    };
    inp.observations[1] = PortObservation {
        locality_sig: sig,
        pressure_q15: 0,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        policy_tag: POLICY_TAG_UNTRUSTED_IN,
        restrict_mask: 0,
        conflict_q7: 110,
        deficit_q7: 0,
        confidence_q7: 120,
        obs_flags: 0,
        age_epochs: AgeEpochs::new(2),
        reserved: 0,
    };
    inp
}

#[test]
fn static_secret_and_local_only_space_must_not_leak_to_portable_topology_view() {
    let origin = WallClockSec::new(1_760_000_000);
    let bp = GraphBlueprint {
        spaces: vec![
            make_space(
                "portable_egress_observer",
                false,
                make_portable_egress_view_topo(),
                0x1122_3344,
            ),
            make_space(
                "secret_local_vault",
                true,
                make_secret_vault_topo(),
                0xDEAD_BEEF,
            ),
        ],
        cross_links: Vec::new(),
    };
    let telemetry = StaticTelemetrySource([1_024, 1_024]);

    // World A (control): step portable observer without ever touching secret_local_vault.
    let mut rt_control = DomainRuntime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("control runtime");
    let mut b_ctrl = StepBudget::new(8);
    let out_control = rt_control
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(0),
                base_input: &calm_portable_input(0x1122_3344),
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b_ctrl,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("control step");

    // World B (adversarial): aggressively step secret_local_vault with high tension first, then
    // step portable observer calmly. Every bit of portable observer's pulse must stay identical.
    let mut rt_adv = DomainRuntime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("adversarial runtime");
    let mut b_sec = StepBudget::new(8);
    let sec_out = rt_adv
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(1),
                base_input: &secret_tension_input(0xDEAD_BEEF),
                query_sig: 0xDEAD_BEEF,
                telemetry: &telemetry,
                hop_budget: &mut b_sec,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("secret vault step");
    assert!(
        sec_out.pulse.tension_q7 > 0 || sec_out.macro_spread_q7 > 0,
        "positive control: secret vault must emit active tension/spread signal"
    );

    let mut b_obs = StepBudget::new(8);
    let out_adv = rt_adv
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(0),
                base_input: &calm_portable_input(0x1122_3344),
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b_obs,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("portable observer step");

    assert_eq!(
        out_adv.pulse, out_control.pulse,
        "secret/local_only space activity leaked into portable PORT_ROLE_TOPOLOGY_VIEW pulse"
    );
    let pub_adv = rt_adv.public_whole_view();
    let pub_ctrl = rt_control.public_whole_view();
    assert_eq!(
        pub_adv.effective_macro_epoch(),
        pub_ctrl.effective_macro_epoch(),
        "secret/local_only space step must never advance public_macro_epoch"
    );
    assert_eq!(
        pub_adv.live_telemetry(),
        pub_ctrl.live_telemetry(),
        "public live telemetry snapshot must remain bit-exact under secret activity"
    );
    assert_eq!(
        pub_adv.prior_telemetry(),
        pub_ctrl.prior_telemetry(),
        "public prior-epoch latch must remain bit-exact under secret activity"
    );
}

#[test]
fn dynamic_secret_turn_on_portable_space_must_not_leak_to_peer_topology_view() {
    let origin = WallClockSec::new(1_760_000_000);
    let mut peer_a_topo = make_portable_egress_view_topo();
    peer_a_topo.lanes[3] = LaneSpec::default();
    peer_a_topo.lane_count = 3;
    let bp = GraphBlueprint {
        spaces: vec![
            make_space("portable_peer_a", false, peer_a_topo, 0x1111_2222),
            make_space(
                "portable_peer_b",
                false,
                make_portable_egress_view_topo(),
                0x3333_4444,
            ),
        ],
        cross_links: Vec::new(),
    };
    let telemetry = StaticTelemetrySource([1_024, 1_024]);

    let mut rt_control = DomainRuntime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("control runtime");
    let mut b_ctrl = StepBudget::new(8);
    let out_control = rt_control
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(1),
                base_input: &calm_portable_input(0x3333_4444),
                query_sig: 0x3333_4444,
                telemetry: &telemetry,
                hop_budget: &mut b_ctrl,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("control step");

    // World B: portable_peer_a attempts a turn carrying dynamic POLICY_TAG_SECRET + RESTRICT_NO_EGRESS.
    // Under the two-zone confinement axiom, DomainRuntime rejects confidential input targeting a
    // portable space fail-closed BEFORE touching clocks, telemetry, or residency.
    let mut rt_adv = DomainRuntime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("adversarial runtime");
    let mut dyn_secret = calm_portable_input(0xCAFE_BABE);
    dyn_secret.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
    dyn_secret.observations[1].conflict_q7 = 100;
    dyn_secret.observations[1].age_epochs = AgeEpochs::new(2);
    dyn_secret.observations[1].policy_tag |= POLICY_TAG_SECRET;
    dyn_secret.observations[1].restrict_mask |= RESTRICT_NO_EGRESS;

    let mut b_dyn = StepBudget::new(8);
    let dyn_err = rt_adv
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(0),
                base_input: &dyn_secret,
                query_sig: 0xCAFE_BABE,
                telemetry: &telemetry,
                hop_budget: &mut b_dyn,
                now_unix_sec: origin,
            },
            None,
        )
        .expect_err("portable space must reject dynamic secret input fail-closed");
    assert_eq!(
        dyn_err,
        liminika_runtime::DomainRuntimeError::ConfidentialInputInPortableSpace(SpaceId(0))
    );

    let mut b_obs = StepBudget::new(8);
    let out_adv = rt_adv
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(1),
                base_input: &calm_portable_input(0x3333_4444),
                query_sig: 0x3333_4444,
                telemetry: &telemetry,
                hop_budget: &mut b_obs,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("portable peer_b step");

    assert_eq!(
        out_adv.pulse, out_control.pulse,
        "dynamic SECRET/NO_EGRESS turn leaked into peer portable PORT_ROLE_TOPOLOGY_VIEW pulse"
    );
    assert_eq!(
        rt_adv.public_whole_view().effective_macro_epoch(),
        rt_control.public_whole_view().effective_macro_epoch(),
        "dynamic secret turn must not advance public_macro_epoch"
    );
}

#[test]
fn local_topology_view_must_propagate_secret_taint_into_egress_veto() {
    let origin = WallClockSec::new(1_760_000_000);
    let bp = GraphBlueprint {
        spaces: vec![
            make_space(
                "local_observer_with_egress",
                true,
                make_portable_egress_view_topo(),
                0x1122_3344,
            ),
            make_space(
                "secret_local_vault",
                true,
                make_secret_vault_topo(),
                0xDEAD_BEEF,
            ),
        ],
        cross_links: Vec::new(),
    };
    let telemetry = StaticTelemetrySource([1_024, 1_024]);
    let mut rt = DomainRuntime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("runtime");

    // Turn 1: secret_local_vault emits active tension.
    let mut b1 = StepBudget::new(8);
    let sec_out = rt
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(1),
                base_input: &secret_tension_input(0xDEAD_BEEF),
                query_sig: 0xDEAD_BEEF,
                telemetry: &telemetry,
                hop_budget: &mut b1,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("secret step");
    assert!(
        sec_out.pulse.tension_q7 > 0 || sec_out.macro_spread_q7 > 0,
        "positive control: secret vault must emit active tension/spread signal"
    );

    // Turn 2: local_observer_with_egress reads PORT_ROLE_TOPOLOGY_VIEW (port 2) + UNTRUSTED_IN
    // (port 1) while requesting write to EGRESS_SINK (port 3). Because port 2 receives secret
    // telemetry from local_latch, TAINTED_EGRESS_TRIAD and RESTRICT_NO_EGRESS must veto egress.
    let mut egress_inp = calm_portable_input(0x1122_3344);
    egress_inp.scope = ScopeFrame::new(0b0010, 0b0011, 0b1000);
    egress_inp.observations[3] = PortObservation {
        locality_sig: 0x1122_3344,
        pressure_q15: 0,
        lacuna_code: LACUNA_CODE_INTERIOR,
        policy_tag: POLICY_TAG_EGRESS_SINK,
        restrict_mask: 0,
        conflict_q7: 0,
        deficit_q7: 0,
        confidence_q7: Q7_MAX,
        obs_flags: 0,
        age_epochs: AgeEpochs::ZERO,
        reserved: 0,
    };

    let mut b2 = StepBudget::new(8);
    let out = rt
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(0),
                base_input: &egress_inp,
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b2,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("local observer egress step");

    assert!(
        out.decision.turn_taint_vetoed,
        "SECRET taint carried via local PORT_ROLE_TOPOLOGY_VIEW must trigger TAINTED_EGRESS_TRIAD"
    );
    assert_ne!(
        out.pulse.egress_blocked_mask, 0,
        "RESTRICT_NO_EGRESS carried via local PORT_ROLE_TOPOLOGY_VIEW must block write egress"
    );
}

#[test]
fn observer_index_partitioned_tier2_blocks_confined_eviction_and_bounds_ram() {
    // 1. Minimum warm_capacity = 2 with confined spaces: [0..1] public, [1..2] confined.
    let mut idx = ObserverIndex::with_confined_spaces(8, 2, &[SpaceId(1), SpaceId(2)]);
    let pub_stats_init = idx.warm_pool_stats(TelemetryScope::PublicOnly);
    let loc_stats_init = idx.warm_pool_stats(TelemetryScope::LocalInclusive);
    assert_eq!(pub_stats_init.capacity, 1);
    assert_eq!(loc_stats_init.capacity, 2);
    assert!(!idx.is_confined_space(SpaceId(0)));
    assert!(idx.is_confined_space(SpaceId(1)));
    assert!(idx.is_confined_space(SpaceId(2)));

    let ch0 = ObserverChannel::new(0).unwrap();
    let ch1 = ObserverChannel::new(1).unwrap();
    let pub_space = SpaceId(0);
    let sec_a = SpaceId(1);
    let sec_b = SpaceId(2);

    idx.record_observation(pub_space, ch0, LogicalEpoch::new(10));
    idx.record_observation(pub_space, ch1, LogicalEpoch::new(20));
    assert_eq!(
        idx.channel_epoch(pub_space, ch0, TelemetryScope::PublicOnly),
        Some(LogicalEpoch::new(10))
    );
    assert_eq!(idx.warm_pool_stats(TelemetryScope::PublicOnly).occupied, 1);

    // Flood confined partition so confined evictions happen repeatedly.
    idx.record_observation(sec_a, ch0, LogicalEpoch::new(30));
    idx.record_observation(sec_a, ch1, LogicalEpoch::new(40));
    idx.record_observation(sec_b, ch0, LogicalEpoch::new(50));
    idx.record_observation(sec_b, ch1, LogicalEpoch::new(60));
    assert_eq!(
        idx.warm_pool_stats(TelemetryScope::LocalInclusive)
            .evictions,
        1
    );
    assert_eq!(idx.warm_pool_stats(TelemetryScope::PublicOnly).evictions, 0);
    assert_eq!(idx.warm_pool_stats(TelemetryScope::PublicOnly).occupied, 1);
    // Confined space queries under PublicOnly fail closed to None.
    assert_eq!(
        idx.channel_epoch(sec_a, ch0, TelemetryScope::PublicOnly),
        None
    );

    // Public space's Tier-2 slot & exact per-channel epoch remain 100% intact.
    assert_eq!(
        idx.channel_epoch(pub_space, ch0, TelemetryScope::PublicOnly),
        Some(LogicalEpoch::new(10)),
        "confined multi-observer churn must never evict a public space's Tier-2 warm slot"
    );
    assert_eq!(
        idx.channel_epoch(pub_space, ch1, TelemetryScope::PublicOnly),
        Some(LogicalEpoch::new(20))
    );

    // 2. Boundary warm_capacity = 1: public keeps 1 slot, confined degrades cleanly to Tier-1.
    let mut tiny = ObserverIndex::with_confined_spaces(4, 1, &[SpaceId(1)]);
    assert_eq!(tiny.warm_pool_stats(TelemetryScope::PublicOnly).capacity, 1);
    assert_eq!(
        tiny.warm_pool_stats(TelemetryScope::LocalInclusive)
            .capacity,
        1
    );
    tiny.record_observation(SpaceId(0), ch0, LogicalEpoch::new(10));
    tiny.record_observation(SpaceId(0), ch1, LogicalEpoch::new(20));
    tiny.record_observation(SpaceId(1), ch0, LogicalEpoch::new(90));
    tiny.record_observation(SpaceId(1), ch1, LogicalEpoch::new(95));
    assert_eq!(
        tiny.channel_epoch(SpaceId(0), ch0, TelemetryScope::PublicOnly),
        Some(LogicalEpoch::new(10))
    );
    assert_eq!(
        tiny.channel_epoch(SpaceId(1), ch0, TelemetryScope::LocalInclusive),
        Some(LogicalEpoch::new(95))
    );
    assert_eq!(
        tiny.warm_pool_stats(TelemetryScope::PublicOnly).evictions,
        0
    );

    // 3. 4,096-space partitioned RAM footprint includes Tier-1 headers (64 KiB), macro epochs
    //    (16 KiB), heartbeat-resistant deviation window entries (32 KiB), warm pool, and +512 B
    //    confined bitmap.
    let big_256 = ObserverIndex::with_confined_spaces(4_096, 256, &[SpaceId(4_095)]);
    assert_eq!(
        big_256.warm_pool_stats(TelemetryScope::PublicOnly).capacity,
        192
    );
    assert_eq!(
        big_256
            .warm_pool_stats(TelemetryScope::LocalInclusive)
            .capacity,
        256
    );
    assert_eq!(big_256.estimated_ram_bytes(), 132_096 + 512);

    let big_512 = ObserverIndex::with_confined_spaces(4_096, 512, &[SpaceId(4_095)]);
    assert_eq!(
        big_512.warm_pool_stats(TelemetryScope::PublicOnly).capacity,
        384
    );
    assert_eq!(
        big_512
            .warm_pool_stats(TelemetryScope::LocalInclusive)
            .capacity,
        512
    );
    assert_eq!(big_512.estimated_ram_bytes(), 149_504 + 512);
}

#[test]
fn public_mermaid_and_rollback_preserve_visibility_and_epoch_invariants() {
    struct FailSlotHook(ExecutorSlotId);
    impl ExecutorSlotHook for FailSlotHook {
        fn on_slot_activated(
            &mut self,
            space_id: SpaceId,
            slot: ExecutorSlotId,
        ) -> Result<(), SlotHookError> {
            if slot == self.0 {
                return Err(SlotHookError::new(
                    SlotHookErrorKind::Unavailable,
                    space_id,
                    slot,
                    None,
                ));
            }
            Ok(())
        }
        fn on_slot_evicted(&mut self, _space_id: SpaceId, _slot: ExecutorSlotId) {}
    }

    let origin = WallClockSec::new(1_760_000_000);
    let mut pub_space = make_space(
        "portable_hub",
        false,
        make_portable_egress_view_topo(),
        0x1122_3344,
    );
    pub_space.executor_slot = Some(ExecutorSlotId(1));

    let sec_space = make_space("secret_vault", true, make_secret_vault_topo(), 0xDEAD_BEEF);

    let bp = GraphBlueprint {
        spaces: vec![pub_space, sec_space],
        cross_links: Vec::new(),
    };
    let telemetry = StaticTelemetrySource([1_024, 1_024]);
    let mut rt = DomainRuntime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("runtime");

    // Verify DomainRuntime wired ObserverIndex::for_graph partitioning through DomainWholeView.
    let pub_init = rt.public_whole_view();
    let loc_init = rt.whole_view(TelemetryScope::LocalInclusive);
    assert!(pub_init.is_space_visible(SpaceId(0)));
    assert!(!pub_init.is_space_visible(SpaceId(1)));
    assert_eq!(pub_init.warm_pool_stats().capacity, 192);
    assert_eq!(loc_init.warm_pool_stats().capacity, 256);

    // PublicOnly Mermaid hides secret_vault while LocalInclusive includes it.
    let m_pub_static = pub_init.render_static_mermaid(DomainMapFilter::All);
    let m_loc_static = loc_init.render_static_mermaid(DomainMapFilter::All);
    assert!(m_pub_static.contains("portable_hub"));
    assert!(!m_pub_static.contains("secret_vault"));
    assert!(m_loc_static.contains("secret_vault"));

    // Step public once, then fail on second turn -> public_macro_epoch & latches roll back cleanly.
    let mut b1 = StepBudget::new(8);
    let _ = rt
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(0),
                base_input: &calm_portable_input(0x1122_3344),
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b1,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("turn 1");
    let pub_before = rt.public_whole_view();
    let pub_ep_before = pub_before.effective_macro_epoch();
    let pub_snap_before = *pub_before.live_telemetry();
    let pub_prior_before = *pub_before.prior_telemetry();
    assert_eq!(pub_ep_before, LogicalEpoch::new(1));

    let mut fail_hook = FailSlotHook(ExecutorSlotId(1));
    let mut b2 = StepBudget::new(8);
    let err = rt
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(0),
                base_input: &calm_portable_input(0x1122_3344),
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b2,
                now_unix_sec: origin.saturating_add_sec(10),
            },
            Some(&mut fail_hook),
        )
        .expect_err("injected hook error must fail turn");
    let _ = err;

    let pub_after = rt.public_whole_view();
    assert_eq!(pub_after.effective_macro_epoch(), pub_ep_before);
    assert_eq!(*pub_after.live_telemetry(), pub_snap_before);
    assert_eq!(*pub_after.prior_telemetry(), pub_prior_before);

    // Under the two-zone confinement axiom, dynamic confidential input targeting a portable space
    // is rejected fail-closed before touching clocks, epochs, pulses, or live Mermaid output.
    let m_pub_before_secret = rt
        .public_whole_view()
        .render_live_mermaid(DomainMapFilter::All);
    let mut dyn_secret = calm_portable_input(0x1122_3344);
    dyn_secret.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
    dyn_secret.observations[1].conflict_q7 = 100;
    dyn_secret.observations[1].policy_tag |= POLICY_TAG_SECRET;
    dyn_secret.observations[1].restrict_mask |= RESTRICT_NO_EGRESS;
    let mut b3 = StepBudget::new(8);
    let secret_err = rt
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(0),
                base_input: &dyn_secret,
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b3,
                now_unix_sec: origin.saturating_add_sec(20),
            },
            None,
        )
        .expect_err("portable space must reject dynamic secret input fail-closed");
    assert_eq!(
        secret_err,
        liminika_runtime::DomainRuntimeError::ConfidentialInputInPortableSpace(SpaceId(0))
    );
    let m_pub_live = rt
        .public_whole_view()
        .render_live_mermaid(DomainMapFilter::All);
    assert_eq!(m_pub_live, m_pub_before_secret);
    assert!(!m_pub_live.contains("secret_vault"));
    assert!(
        !m_pub_live.contains("T:"),
        "PublicOnly live Mermaid must not display tension badges from rejected secret probes"
    );
    assert_eq!(
        rt.public_whole_view().effective_macro_epoch(),
        pub_ep_before
    );
}

#[test]
fn frozen_peak_secret_peer_propagates_taint_into_local_topology_view() {
    let mut idx = MapTelemetryIndex::new(4);
    let root = SpaceId(0);
    let non_secret_peer = SpaceId(1);
    let secret_frozen_peer = SpaceId(2);
    let local_observer = SpaceId(3);

    // Non-secret peer emits tension only (frozen_delta = 0).
    let mut p_pub = liminika_liminal::BoundaryPulse::zeroed();
    p_pub.epoch_id = LogicalEpoch::new(1);
    p_pub.tension_q7 = 32;
    p_pub.tension_kind = liminika_liminal::TENSION_KIND_TEMPORAL_TIMELESS;
    idx.record_pulse(TelemetryPulseUpdate {
        space_id: non_secret_peer,
        subtree_root: root,
        temporal_kind: TemporalKind::Temporal,
        pulse: &p_pub,
        macro_spread_q7: 0,
        visibility: PulseVisibility::Public,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
    });

    // Secret peer emits zero tension but huge parent_delta_epochs (contributes to pressure_q15).
    let mut p_sec = liminika_liminal::BoundaryPulse::zeroed();
    p_sec.epoch_id = LogicalEpoch::new(1);
    p_sec.parent_delta_epochs = 40;
    p_sec.active_tag_mask = POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
    p_sec.taint_restrict_mask = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
    idx.record_pulse(TelemetryPulseUpdate {
        space_id: secret_frozen_peer,
        subtree_root: root,
        temporal_kind: TemporalKind::Temporal,
        pulse: &p_sec,
        macro_spread_q7: 0,
        visibility: PulseVisibility::LocalOnly,
        policy_tag: PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
        restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
    });
    idx.commit_epoch(LogicalEpoch::new(1));

    // Public view sees only non_secret_peer (pressure from tension=32*256=8192, zero secret taint).
    let pub_obs = idx.project_topology_view_observation(local_observer, TelemetryScope::PublicOnly);
    assert_eq!(pub_obs.pressure_q15, 32 * 256);
    assert_eq!(pub_obs.policy_tag & POLICY_TAG_SECRET, 0);
    assert_eq!(pub_obs.restrict_mask & RESTRICT_NO_EGRESS, 0);

    // Local view incorporates secret_frozen_peer's delta into pressure_q15 AND inherits its taint.
    let loc_obs =
        idx.project_topology_view_observation(local_observer, TelemetryScope::LocalInclusive);
    assert_eq!(loc_obs.pressure_q15, 40 * 512);
    assert_ne!(loc_obs.policy_tag & POLICY_TAG_SECRET, 0);
    assert_ne!(loc_obs.restrict_mask & RESTRICT_NO_EGRESS, 0);
}

#[test]
fn public_whole_view_blocks_secret_space_inspection_and_shares_physical_axis_headroom() {
    struct InertDomain {
        id: DomainId,
        space: SpaceId,
        mask: u8,
    }
    impl BrokerDomain for InertDomain {
        fn domain_id(&self) -> DomainId {
            self.id
        }
        fn space_id(&self) -> SpaceId {
            self.space
        }
        fn axis_mask(&self) -> u8 {
            self.mask
        }
        fn current_tier(&self) -> OffloadTier {
            OffloadTier::Tier0
        }
        fn is_focused(&self) -> bool {
            true
        }
        fn is_suspended(&self) -> bool {
            false
        }
        fn reclaim_one(
            &mut self,
            _axis: AxisId,
            _recency: liminika_runtime::BrokerRecencyView<'_>,
        ) -> ReclaimResult {
            ReclaimResult::AlreadyAtFloor
        }
        fn suspend_domain(&mut self) -> bool {
            false
        }
        fn restore_one(&mut self, _axis: AxisId) -> bool {
            false
        }
    }

    let origin = WallClockSec::new(1_760_000_000);
    let bp = GraphBlueprint {
        spaces: vec![
            make_space(
                "portable_hub",
                false,
                make_portable_egress_view_topo(),
                0x1122_3344,
            ),
            make_space(
                "portable_peer",
                false,
                make_portable_egress_view_topo(),
                0x5566_7788,
            ),
            make_space(
                "secret_local_vault",
                true,
                make_secret_vault_topo(),
                0xDEAD_BEEF,
            ),
        ],
        cross_links: Vec::new(),
    };
    let telemetry = StaticTelemetrySource([1_024, 1_024]);
    let axis0 = AxisId::new(0).unwrap();
    let axis1 = AxisId::new(1).unwrap();
    let axis2 = AxisId::new(2).unwrap();
    let axis_readings = [
        AxisReading::new(axis0, 16, false),
        AxisReading::new(axis1, 96, false),
        AxisReading::new(axis2, 120, false),
    ];

    // World A (control): portable hub step + broker axis tick only.
    let mut rt_control = DomainRuntime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("control runtime");
    assert_eq!(rt_control.public_whole_view().tightest_axis(), None);
    let mut b_ctrl = StepBudget::new(8);
    let _ = rt_control
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(0),
                base_input: &calm_portable_input(0x1122_3344),
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b_ctrl,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("control public step");
    let mut dom_ctrl = [InertDomain {
        id: DomainId(1),
        space: SpaceId(0),
        mask: axis0.bit() | axis1.bit(),
    }];
    let _ = rt_control.arbitrate_resources(&axis_readings, &mut dom_ctrl);

    // World B (adversarial): identical public hub step + identical broker tick, PLUS aggressive
    // secret vault activity at a later wall clock AND a dynamic-secret turn on portable_peer.
    let mut rt_adv = DomainRuntime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("adversarial runtime");
    let mut b_sec = StepBudget::new(8);
    let sec_out = rt_adv
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(2),
                base_input: &secret_tension_input(0xDEAD_BEEF),
                query_sig: 0xDEAD_BEEF,
                telemetry: &telemetry,
                hop_budget: &mut b_sec,
                now_unix_sec: origin.saturating_add_sec(500),
            },
            None,
        )
        .expect("secret vault step");
    assert!(sec_out.pulse.tension_q7 > 0 || sec_out.macro_spread_q7 > 0);

    let mut dyn_secret = calm_portable_input(0x5566_7788);
    dyn_secret.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
    dyn_secret.observations[1].conflict_q7 = 100;
    dyn_secret.observations[1].age_epochs = AgeEpochs::new(2);
    dyn_secret.observations[1].policy_tag |= POLICY_TAG_SECRET;
    dyn_secret.observations[1].restrict_mask |= RESTRICT_NO_EGRESS;
    let mut b_dyn = StepBudget::new(8);
    let dyn_err = rt_adv
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(1),
                base_input: &dyn_secret,
                query_sig: 0x5566_7788,
                telemetry: &telemetry,
                hop_budget: &mut b_dyn,
                now_unix_sec: origin.saturating_add_sec(510),
            },
            None,
        )
        .expect_err("portable peer must reject dynamic secret input fail-closed");
    assert_eq!(
        dyn_err,
        liminika_runtime::DomainRuntimeError::ConfidentialInputInPortableSpace(SpaceId(1))
    );

    let mut b_pub = StepBudget::new(8);
    let _ = rt_adv
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(0),
                base_input: &calm_portable_input(0x1122_3344),
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b_pub,
                now_unix_sec: origin.saturating_add_sec(520),
            },
            None,
        )
        .expect("adversarial public step");
    let mut dom_adv = [InertDomain {
        id: DomainId(1),
        space: SpaceId(0),
        mask: axis0.bit() | axis1.bit(),
    }];
    let _ = rt_adv.arbitrate_resources(&axis_readings, &mut dom_adv);

    // Positive control: LocalInclusive whole view sees secret_local_vault, local epoch, clock,
    // and physical axis headroom.
    let loc_adv = rt_adv.whole_view(TelemetryScope::LocalInclusive);
    assert_eq!(loc_adv.visible_space_count(), 3);
    assert_eq!(loc_adv.space_name(SpaceId(2)), Some("secret_local_vault"));
    assert_eq!(
        loc_adv.space_epoch_header(SpaceId(2)).unwrap().local_epoch,
        LogicalEpoch::new(1)
    );
    assert!(loc_adv.space_pulse(SpaceId(2)).is_some());
    assert!(loc_adv.physical_clock().is_some());
    assert_eq!(loc_adv.effective_macro_epoch(), LogicalEpoch::new(2));
    assert_eq!(
        loc_adv.space_last_active_macro_epoch(SpaceId(0)),
        Some(LogicalEpoch::new(2))
    );
    let loc_mermaid = loc_adv.render_live_mermaid_with_axes(DomainMapFilter::All);
    assert!(loc_mermaid.contains("secret_local_vault"));
    assert!(loc_mermaid.contains("PhysicalAxes"));
    assert!(loc_mermaid.contains("Axis 0"));

    // PublicOnly whole view must have ZERO leakage of secret_local_vault, global macro_epoch,
    // wall-clock high-water, or rejected dynamic-secret probes, while surfacing shared physical headroom.
    let pub_ctrl = rt_control.public_whole_view();
    let pub_adv = rt_adv.public_whole_view();
    assert_eq!(pub_adv.scope(), TelemetryScope::PublicOnly);
    assert_eq!(
        pub_adv.effective_macro_epoch(),
        pub_ctrl.effective_macro_epoch()
    );
    assert_eq!(pub_adv.physical_clock(), None);
    assert_eq!(pub_adv.live_telemetry(), pub_ctrl.live_telemetry());
    assert_eq!(pub_adv.prior_telemetry(), pub_ctrl.prior_telemetry());
    assert_eq!(pub_adv.warm_pool_stats(), pub_ctrl.warm_pool_stats());
    assert_eq!(pub_adv.visible_space_count(), 2);
    assert_eq!(
        pub_adv.filter_spaces(DomainMapFilter::All),
        vec![SpaceId(0), SpaceId(1)]
    );
    assert_eq!(pub_adv.space_name(SpaceId(2)), None);
    assert_eq!(pub_adv.space_node(SpaceId(2)), None);
    assert_eq!(pub_adv.space_pulse(SpaceId(2)), None);
    assert_eq!(pub_adv.space_epoch_header(SpaceId(2)), None);
    assert_eq!(pub_adv.space_last_active_macro_epoch(SpaceId(0)), None);
    assert_eq!(pub_adv.space_last_active_macro_epoch(SpaceId(2)), None);
    // Rejected dynamic secret probe on portable_peer (SpaceId(1)) must leave SpaceId(1) bit-identical
    // to the clean control world (never stepped or mutated).
    assert_eq!(
        pub_adv.space_pulse(SpaceId(1)),
        pub_ctrl.space_pulse(SpaceId(1))
    );
    assert_eq!(
        pub_adv.space_epoch_header(SpaceId(1)),
        pub_ctrl.space_epoch_header(SpaceId(1))
    );
    assert_eq!(
        pub_adv.space_pulse(SpaceId(0)),
        pub_ctrl.space_pulse(SpaceId(0))
    );
    assert_eq!(
        pub_adv.space_epoch_header(SpaceId(0)),
        pub_ctrl.space_epoch_header(SpaceId(0))
    );

    // Shared anonymous physical axis telemetry is identical and surfaces tightest axis per mask.
    assert_eq!(pub_adv.axis_telemetry(), pub_ctrl.axis_telemetry());
    assert_eq!(pub_adv.tightest_axis(), Some(axis0));
    assert_eq!(
        pub_adv.tightest_axis_for_mask(axis0.bit() | axis1.bit()),
        Some(axis0)
    );
    assert_eq!(
        pub_adv.tightest_axis_for_mask(axis1.bit() | axis2.bit()),
        Some(axis1)
    );

    let pub_mermaid_root_ctrl =
        pub_ctrl.render_live_mermaid_with_axes(DomainMapFilter::Subtree(SpaceId(0)));
    let pub_mermaid_root_adv =
        pub_adv.render_live_mermaid_with_axes(DomainMapFilter::Subtree(SpaceId(0)));
    assert_eq!(
        pub_mermaid_root_adv, pub_mermaid_root_ctrl,
        "PublicOnly live Mermaid + PhysicalAxes for portable_hub must stay byte-exact under secret activity"
    );

    let pub_mermaid = pub_adv.render_live_mermaid_with_axes(DomainMapFilter::All);
    assert!(pub_mermaid.contains("portable_hub"));
    assert!(pub_mermaid.contains("PhysicalAxes"));
    assert!(pub_mermaid.contains("Axis 0 [PRESSURE TIGHTEST, hr=16/128"));
    assert!(!pub_mermaid.contains("secret_local_vault"));
    let peer_line = pub_mermaid
        .lines()
        .find(|line| line.contains("S1[\"portable_peer"))
        .expect("portable_peer node present in PublicOnly Mermaid");
    assert!(
        !peer_line.contains("T:")
            && !peer_line.contains("spr=")
            && !peer_line.contains("e=")
            && !peer_line.contains("w=0x"),
        "PublicOnly live Mermaid must redact tension/spread/epoch badges from dynamic secret pulse: {peer_line}"
    );
}

#[test]
fn public_path_zero_touch_deterministic_iteration_invariance_0_vs_256_local_only() {
    const PUBLIC_COUNT: usize = 4;
    const LOCAL_EXTRA: usize = 256;

    let origin = WallClockSec::new(1_770_000_000);
    let telemetry = StaticTelemetrySource([1_024, 1_024]);

    let build_world = |local_count: usize| -> DomainRuntime {
        let mut spaces = Vec::with_capacity(PUBLIC_COUNT + local_count);
        for i in 0..PUBLIC_COUNT {
            let mut sp = make_space(
                &format!("pub_room_{i}"),
                false,
                make_portable_egress_view_topo(),
                0x1000_0000u32.wrapping_add(i as u32),
            );
            if i > 0 {
                sp.parent = Some(0);
                sp.parent_port = (i - 1) as u8;
            }
            spaces.push(sp);
        }
        for i in 0..local_count {
            spaces.push(make_space(
                &format!("local_vault_{i}"),
                true,
                make_secret_vault_topo(),
                0xDEAD_0000u32.wrapping_add(i as u32),
            ));
        }
        let bp = GraphBlueprint {
            spaces,
            cross_links: Vec::new(),
        };
        DomainRuntime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            16,
            DecayUnitSec::DISABLED,
            origin,
        )
        .expect("build runtime")
    };

    let mut world_0 = build_world(0);
    let mut world_256 = build_world(LOCAL_EXTRA);

    // Step all 256 local_only spaces in World B with high tension so local_plane populates all 256
    // records and advances local_plane state, then lower local_vault_0 so local_plane triggers
    // top-tension recomputation over its recorded set (positive control).
    let sec_high = secret_tension_input(0xDEAD_BEEF);
    let mut sec_low = secret_tension_input(0xDEAD_BEEF);
    sec_low.observations[0].conflict_q7 = 40;
    sec_low.observations[1].conflict_q7 = 40;
    for idx in 0..LOCAL_EXTRA {
        let sid = SpaceId((PUBLIC_COUNT + idx) as u32);
        let mut b = StepBudget::new(8);
        let _ = world_256
            .step_domain(
                DomainStepRequest {
                    focus_id: sid,
                    base_input: &sec_high,
                    query_sig: 0xDEAD_0000u32.wrapping_add(idx as u32),
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin,
                },
                None,
            )
            .expect("confined turn");
    }
    {
        let sid = SpaceId(PUBLIC_COUNT as u32);
        let mut b = StepBudget::new(8);
        let _ = world_256
            .step_domain(
                DomainStepRequest {
                    focus_id: sid,
                    base_input: &sec_low,
                    query_sig: 0xDEAD_0000,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin,
                },
                None,
            )
            .expect("confined tension drop turn");
    }

    // Run identical public turn sequence across World A (0 local) and World B (256 local):
    // First raise tension on public spaces under shared subtree root pub_room_0, then drop
    // tension on pub_room_0 so `update_subtree_summary` triggers a deterministic recompute scan
    // on `public_plane` while `pub_room_1` still holds tension.
    let mut high_pub = calm_portable_input(0x1000_0000);
    high_pub.observations[0].conflict_q7 = 110;
    high_pub.observations[0].lacuna_code = LACUNA_CODE_EXTERIOR;
    high_pub.observations[0].age_epochs = AgeEpochs::new(2);
    high_pub.observations[1].conflict_q7 = 110;
    high_pub.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
    high_pub.observations[1].age_epochs = AgeEpochs::new(2);
    let mut low_pub = calm_portable_input(0x1000_0000);
    low_pub.observations[0].conflict_q7 = 48;
    low_pub.observations[0].lacuna_code = LACUNA_CODE_EXTERIOR;
    low_pub.observations[1].conflict_q7 = 48;
    low_pub.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;

    let mut outcomes_0 = Vec::new();
    let mut outcomes_256 = Vec::new();
    for (step_idx, (space_idx, input)) in [
        (0usize, &high_pub),
        (1usize, &low_pub),
        (2usize, &low_pub),
        (0usize, &low_pub),
        (3usize, &calm_portable_input(0x1000_0003)),
    ]
    .into_iter()
    .enumerate()
    {
        let sid = SpaceId(space_idx as u32);
        let sig = 0x1000_0000u32.wrapping_add(space_idx as u32);
        let mut b0 = StepBudget::new(8);
        let mut b1 = StepBudget::new(8);
        let out_0 = world_0
            .step_domain(
                DomainStepRequest {
                    focus_id: sid,
                    base_input: input,
                    query_sig: sig,
                    telemetry: &telemetry,
                    hop_budget: &mut b0,
                    now_unix_sec: origin,
                },
                None,
            )
            .expect("world_0 public turn");
        let out_256 = world_256
            .step_domain(
                DomainStepRequest {
                    focus_id: sid,
                    base_input: input,
                    query_sig: sig,
                    telemetry: &telemetry,
                    hop_budget: &mut b1,
                    now_unix_sec: origin,
                },
                None,
            )
            .expect("world_256 public turn");
        assert_eq!(
            out_0.pulse, out_256.pulse,
            "public pulse diverged at step {step_idx}"
        );
        assert_eq!(out_0.dormant_skipped, out_256.dormant_skipped);
        assert_eq!(
            out_0.unfolded_children.len(),
            out_256.unfolded_children.len()
        );
        outcomes_0.push(out_0.pulse);
        outcomes_256.push(out_256.pulse);
    }
    assert_eq!(outcomes_0, outcomes_256);

    let pub_v0 = world_0.public_whole_view();
    let pub_v256 = world_256.public_whole_view();
    let loc_v0 = world_0.whole_view(TelemetryScope::LocalInclusive);
    let loc_v256 = world_256.whole_view(TelemetryScope::LocalInclusive);

    // 1. PublicOnly graph selection & visible_space_count: strictly identical 0-touch scan count
    //    across All, Subtree, AND BoundedSubtree, plus O(1) public_resident_space_count invariance.
    assert_eq!(pub_v0.visible_space_count(), PUBLIC_COUNT);
    assert_eq!(pub_v256.visible_space_count(), PUBLIC_COUNT);
    assert_eq!(
        pub_v0.public_resident_space_count(),
        pub_v256.public_resident_space_count()
    );
    for filter in [
        DomainMapFilter::All,
        DomainMapFilter::Subtree(SpaceId(0)),
        DomainMapFilter::BoundedSubtree {
            root: SpaceId(0),
            max_depth: 1,
        },
    ] {
        let (pub_ids_0, pub_nodes_scanned_0) = pub_v0.filter_spaces_with_scan_count(filter);
        let (pub_ids_256, pub_nodes_scanned_256) = pub_v256.filter_spaces_with_scan_count(filter);
        assert_eq!(pub_ids_0, pub_ids_256);
        assert_eq!(pub_nodes_scanned_0, pub_ids_0.len());
        assert_eq!(
            pub_nodes_scanned_0, pub_nodes_scanned_256,
            "PublicOnly graph scan ({filter:?}) must not touch any of the 256 local_only spaces"
        );
    }

    // Positive control: LocalInclusive graph scan visits all 256 extra local_only spaces.
    let (_, loc_nodes_scanned_0) = loc_v0.filter_spaces_with_scan_count(DomainMapFilter::All);
    let (_, loc_nodes_scanned_256) = loc_v256.filter_spaces_with_scan_count(DomainMapFilter::All);
    assert_eq!(loc_nodes_scanned_0, PUBLIC_COUNT);
    assert_eq!(loc_nodes_scanned_256, PUBLIC_COUNT + LOCAL_EXTRA);

    // 2. PublicOnly telemetry recompute scan iterations: Hit-Count Guard > 0 AND 0-touch invariance.
    let pub_tel_scans_0 = pub_v0.telemetry_scan_iterations();
    let pub_tel_scans_256 = pub_v256.telemetry_scan_iterations();
    assert!(
        pub_tel_scans_0 > 0,
        "Hit-Count Guard: public telemetry recompute loop must actually fire"
    );
    assert_eq!(
        pub_tel_scans_0, pub_tel_scans_256,
        "PublicOnly telemetry recompute iterations must be invariant under 256 local_only spaces"
    );
    assert_eq!(pub_v0.live_telemetry(), pub_v256.live_telemetry());
    assert_eq!(pub_v0.prior_telemetry(), pub_v256.prior_telemetry());
    assert_eq!(pub_v0.boundary_strain(), pub_v256.boundary_strain());
    assert_eq!(
        pub_v0.render_live_mermaid(DomainMapFilter::All),
        pub_v256.render_live_mermaid(DomainMapFilter::All)
    );

    // Positive control: LocalInclusive telemetry scan count grows strictly when 256 local spaces
    // trigger recomputation.
    let loc_tel_scans_0 = loc_v0.telemetry_scan_iterations();
    let loc_tel_scans_256 = loc_v256.telemetry_scan_iterations();
    assert!(
        loc_tel_scans_256 > loc_tel_scans_0,
        "Positive control: LocalInclusive telemetry scan count ({loc_tel_scans_256}) must exceed \
         0-local baseline ({loc_tel_scans_0})"
    );
}
