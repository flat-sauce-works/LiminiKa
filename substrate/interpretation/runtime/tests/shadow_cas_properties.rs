// name: substrate/interpretation/runtime/tests/shadow_cas_properties.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Permanent deterministic property and adversarial regression tests for Tree-Borrows CAS and Shadow:
//! 1. Tree-Borrows `Reserved -> Active | Disabled` 4-tuple CAS atomicity & `BibaIntegrityPin`
//!    invariance on aborted turns.
//! 2. `pager.rs` deferred `on_slot_evicted` atomicity (`on_slot_evicted == 0` on cold-miss hook
//!    failure, sibling hook failure, and cross-link fault-isolation abort).
//! 3. Strict width-4 independent-speculation `Shadow` (`step_shadow_public` &
//!    `step_shadow_confined`): independent snapshot isolation, 4-tier tie-breaks, `required_mask`
//!    non-fallback abort, masked exclusion, `BroadcastProfile` lockout, and 0-bit paired-world
//!    non-interference (`INV-09`).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use liminika_kernel::{
    KernelInput, KernelMode, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE,
    PORT_ROLE_TOPOLOGY_VIEW, PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology,
    StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS, TOPOLOGY_FLAG_TIMELESS,
};
use liminika_liminal::{
    BoundaryPath, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LACUNA_CODE_UNDEFINED, LogicalEpoch,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PathBound, PolicyTag, RESTRICT_LOCAL_ONLY,
    RESTRICT_NO_EGRESS, ScopeFrame, ScopeMasks, ShadowError, ShadowStatus, TemporalKind,
};
use liminika_runtime::{
    AbsenceClockMode, ChildFrame, CrossBoundaryLinkBlueprint, DecayUnitSec, DormantSpaceState,
    ExecutorSlotHook, ExecutorSlotId, FrameBoundary, GraphBlueprint, MapFilter, NoopStateStore,
    OverlaySpawnRequest, PageLocator, PagerError, ParentFrame, PersistenceMode, Runtime,
    RuntimeError, ShadowBranchRequest, ShadowStepRequest, SlotHookError, SlotHookErrorKind,
    SpaceBindingSpec, SpaceBlueprint, SpaceId, SpaceStateStore, StateLoadExpectation,
    StateStoreError, StaticTelemetrySource, StepRequest, TelemetryScope, TxLifecycleState,
    WallClockSec,
};

#[derive(Clone, Default)]
struct MemStore {
    slots: Arc<Mutex<BTreeMap<String, DormantSpaceState>>>,
    saves: Arc<Mutex<usize>>,
}

impl SpaceStateStore for MemStore {
    fn mode(&self) -> PersistenceMode {
        PersistenceMode::Persistent
    }
    fn compute_space_binding(&self, spec: SpaceBindingSpec<'_>) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, b) in spec.space_name.bytes().take(32).enumerate() {
            out[i] = b;
        }
        out
    }
    fn load_state(
        &self,
        rel_path: &str,
        _expect: StateLoadExpectation,
    ) -> Result<Option<DormantSpaceState>, StateStoreError> {
        Ok(self
            .slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(rel_path)
            .cloned())
    }
    fn save_state(
        &self,
        rel_path: &str,
        _binding: [u8; 32],
        state: &DormantSpaceState,
    ) -> Result<(), StateStoreError> {
        *self.saves.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        self.slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(rel_path.to_string(), state.clone());
        Ok(())
    }
}

struct RecordingFailHook {
    fail_slot: Option<ExecutorSlotId>,
    activated: Vec<(SpaceId, ExecutorSlotId)>,
    evicted: Vec<(SpaceId, ExecutorSlotId)>,
}

impl RecordingFailHook {
    fn new(fail_slot: Option<ExecutorSlotId>) -> Self {
        Self {
            fail_slot,
            activated: Vec::new(),
            evicted: Vec::new(),
        }
    }
}

impl ExecutorSlotHook for RecordingFailHook {
    fn on_slot_activated(
        &mut self,
        space_id: SpaceId,
        slot: ExecutorSlotId,
    ) -> Result<(), SlotHookError> {
        if self.fail_slot == Some(slot) {
            return Err(SlotHookError::new(
                SlotHookErrorKind::Unavailable,
                space_id,
                slot,
                None,
            ));
        }
        self.activated.push((space_id, slot));
        Ok(())
    }

    fn on_slot_evicted(&mut self, space_id: SpaceId, slot: ExecutorSlotId) {
        self.evicted.push((space_id, slot));
    }
}

fn make_topo(ports: u8, local_only: bool, timeless: bool, allow_bypass: bool) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.flags = if timeless {
        TOPOLOGY_FLAG_TIMELESS
    } else if allow_bypass {
        TOPOLOGY_FLAG_ALLOW_BYPASS
    } else {
        0
    };
    topo.port_count = ports;
    for (i, slot) in topo.ports.iter_mut().enumerate().take(usize::from(ports)) {
        let tag = if local_only {
            PolicyTag::new(POLICY_TAG_LOCAL_ONLY)
        } else {
            PolicyTag::NONE
        };
        let restrict = if local_only {
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS
        } else {
            0
        };
        let role = if i == 0 {
            PORT_ROLE_ANCHOR
        } else if i + 1 == usize::from(ports) && ports >= 4 {
            PORT_ROLE_TOPOLOGY_VIEW
        } else {
            PORT_ROLE_SUBSPACE
        };
        *slot = PortSpec::new(tag, restrict, role);
    }
    topo.recompute_masks();
    topo.lane_count = 1;
    let mask = (1u16 << ports) - 1;
    let lane_flags = if allow_bypass { LANE_FLAG_BYPASS_OK } else { 0 };
    topo.lanes[0] = LaneSpec::new(mask, 0b01, 64, lane_flags);
    topo
}

fn build_test_blueprint() -> GraphBlueprint {
    let bounds = [
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
    ];
    let res = ResidualPolicy::new(KernelMode::Strict, 2, 8, 0);
    let mk = |name: &str,
              parent: Option<usize>,
              pport: u8,
              local: bool,
              tl: bool,
              bypass: bool,
              sig: u32,
              slot: u32,
              ports: u8| SpaceBlueprint {
        name: name.to_string(),
        parents: parent
            .map(|p| {
                vec![liminika_runtime::ParentBinding {
                    parent: p,
                    port: pport,
                }]
            })
            .unwrap_or_default(),
        required_parent_mask: 0,
        role_flags: PORT_ROLE_ANCHOR,
        temporal_kind: if tl {
            TemporalKind::Timeless
        } else {
            TemporalKind::Temporal
        },
        is_local_only: local,
        locality_sig_hint: sig,
        space_tag: slot as u16,
        topology: make_topo(ports, local, tl, bypass),
        bound_specs: bounds,
        residual: res,
        page_locator: PageLocator {
            blueprint_rel: format!("{name}.lmnk"),
            state_rel: Some(format!("{name}.lmnkl")),
        },
        executor_slot: Some(ExecutorSlotId(slot)),
        absence_mode: if tl {
            None
        } else if parent.is_none() {
            Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60)))
        } else {
            Some(AbsenceClockMode::ParentTurns(1))
        },
        root_domain: None,
    };

    GraphBlueprint {
        spaces: vec![
            mk("root", None, 0, false, false, true, 0x11_22_33_44, 0, 5),
            mk(
                "child_a",
                Some(0),
                1,
                false,
                false,
                true,
                0xAA_BB_CC_01,
                1,
                2,
            ),
            mk(
                "child_b",
                Some(0),
                2,
                false,
                false,
                false,
                0xAA_BB_CC_02,
                2,
                2,
            ),
            mk("timeless", None, 0, false, true, false, 0x55_66_77_88, 3, 2),
            mk(
                "confined_a",
                None,
                0,
                true,
                false,
                true,
                0xCC_DD_EE_01,
                4,
                4,
            ),
            mk(
                "confined_b",
                Some(4),
                1,
                true,
                false,
                false,
                0xCC_DD_EE_02,
                5,
                2,
            ),
        ],
        cross_links: vec![CrossBoundaryLinkBlueprint {
            observer: 0,
            local_port: 3,
            target: 3,
        }],
    }
}

fn input_with(lacuna: u8, sig: u32, conflict_q7: u8, secret: bool) -> KernelInput {
    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b01,
        read: 0b01,
        write: 0,
    });
    inp.observations[0].locality_sig = sig;
    inp.observations[0].lacuna_code = lacuna;
    inp.observations[0].conflict_q7 = conflict_q7;
    inp.observations[0].confidence_q7 = 100;
    if secret {
        inp.observations[0].policy_tag |= POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
        inp.observations[0].restrict_mask |= RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
    }
    inp
}

#[test]
fn deferred_eviction_hook_never_fires_on_hook_sibling_or_cross_link_failure() {
    let bp = build_test_blueprint();
    let store = MemStore::default();
    let origin = WallClockSec::new(1_700_000_000);
    // `lru_capacity == 1`: any cold miss forces eviction of the sole resident space.
    let mut rt = Runtime::new(
        &bp,
        Box::new(store.clone()),
        1,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt");
    let tel = StaticTelemetrySource::new([2_000, 2_000]);

    // 1. Warm up `child_a` (SpaceId(1), slot 1) so it is resident & dirty.
    let inp_ok = input_with(LACUNA_CODE_INTERIOR, 0xAA_BB_CC_01, 0, false);
    let mut b1 = StepBudget::new(4);
    rt.step_space(
        StepRequest {
            focus_id: SpaceId(1),
            base_input: &inp_ok,
            query_sig: 0xAA_BB_CC_01,
            telemetry: &tel,
            hop_budget: &mut b1,
            now_unix_sec: origin,
        },
        None,
    )
    .expect("warm child_a");

    // Also spawn a confined overlay to anchor a BibaIntegrityPin.
    let mut overlay_req = OverlaySpawnRequest::for_local_space(SpaceId(4), 0xCC_DD_EE_01);
    overlay_req.min_strain_threshold = 0;
    let ov_handle = rt.spawn_ephemeral_overlay(overlay_req).expect("overlay");
    let pin_before = ov_handle.biba_pin();
    let pre_cas = rt.capture_cas_precondition(SpaceId(1));

    // 2. Cold miss on `child_b` (SpaceId(2), slot 2) whose `on_slot_activated` fails:
    //    `on_slot_evicted` MUST fire 0 times, `save_state` MUST fire 0 times, and `child_a` MUST
    //    remain resident & dirty with identical BibaIntegrityPin and CasPrecondition.
    let mut fail_b = RecordingFailHook::new(Some(ExecutorSlotId(2)));
    let mut b2 = StepBudget::new(4);
    let err = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(2),
                base_input: &inp_ok,
                query_sig: 0xAA_BB_CC_02,
                telemetry: &tel,
                hop_budget: &mut b2,
                now_unix_sec: origin.saturating_add_sec(10),
            },
            Some(&mut fail_b),
        )
        .expect_err("slot 2 failure must abort");
    assert!(matches!(err, RuntimeError::Pager(PagerError::SlotHook(_))));
    assert!(
        fail_b.evicted.is_empty(),
        "on_slot_evicted must fire 0 times when incoming on_slot_activated fails"
    );
    assert_eq!(
        *store.saves.lock().unwrap_or_else(|e| e.into_inner()),
        0,
        "0 disk writes on failed hook"
    );
    assert_eq!(
        b2.remaining(),
        4,
        "hop_budget must not be mutated on Disabled"
    );
    assert_eq!(rt.capture_cas_precondition(SpaceId(1)), pre_cas);
    assert!(
        rt.resident_state(SpaceId(1), TelemetryScope::LocalInclusive)
            .is_some()
    );
    // Overlay BibaIntegrityPin must remain valid (public_macro_epoch did not advance on Disabled).
    assert!(
        rt.step_ephemeral_overlay(
            ov_handle,
            &input_with(LACUNA_CODE_INTERIOR, 0xCC_DD_EE_01, 0, true),
            &tel
        )
        .is_ok(),
        "Disabled abort must not invalidate BibaIntegrityPin"
    );
    assert_eq!(ov_handle.biba_pin(), pin_before);

    // 3. Sibling failure during `root` unfold (`child_a` succeeds, `child_b` fails hook):
    //    `on_slot_evicted` MUST still be 0 and `child_a` must stay intact at epoch 1.
    let mut fail_sib = RecordingFailHook::new(Some(ExecutorSlotId(2)));
    let mut b3 = StepBudget::new(6);
    let err_sib = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &inp_ok,
                query_sig: 0xAA_BB_00_00, // matches both child_a and child_b on 2 bands!
                telemetry: &tel,
                hop_budget: &mut b3,
                now_unix_sec: origin.saturating_add_sec(20),
            },
            Some(&mut fail_sib),
        )
        .expect_err("sibling hook failure must abort turn");
    assert!(matches!(
        err_sib,
        RuntimeError::Pager(PagerError::SlotHook(_))
    ));
    assert!(
        fail_sib.evicted.is_empty(),
        "on_slot_evicted must fire 0 times on sibling failure"
    );
    assert_eq!(b3.remaining(), 6);
    assert_eq!(rt.capture_cas_precondition(SpaceId(1)), pre_cas);

    // 4. Cross-link fault-isolation abort on cold-miss eviction (`lru_capacity == 1`):
    //    Latch `timeless` (SpaceId(3)) as fault-isolated, then trigger `root` (SpaceId(0)) with
    //    conflict so it consults cross-link -> SpaceId(3). CAS `Disabled` MUST keep `child_a`
    //    resident (closing the legacy `rollback_space_turn` victim-loss bug) with 0 evictions.
    let mut fault_pulse = liminika_liminal::BoundaryPulse::zeroed();
    fault_pulse.state_code = liminika_liminal::pack_pulse_state(LACUNA_CODE_UNDEFINED, 0);
    fault_pulse.pulse_flags = liminika_liminal::PULSE_FLAG_FAULT;
    let boundary: FrameBoundary<ChildFrame, ParentFrame> = FrameBoundary::new();
    let _gap = boundary
        .adapter_undefined_fault(
            &mut rt,
            PathBound::new(BoundaryPath::root(), fault_pulse),
            SpaceId(3),
            SpaceId(0),
        )
        .expect("latch timeless");

    let mut rec_cross = RecordingFailHook::new(None);
    let mut b4 = StepBudget::new(4);
    let err_cross = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &input_with(LACUNA_CODE_EXTERIOR, 0x99_88_77_66, 32, false),
                query_sig: 0x99_88_77_66,
                telemetry: &tel,
                hop_budget: &mut b4,
                now_unix_sec: origin.saturating_add_sec(30),
            },
            Some(&mut rec_cross),
        )
        .expect_err("cross-link to fault-isolated timeless must fail");
    assert_eq!(err_cross, RuntimeError::SpaceFaultIsolated(SpaceId(3)));
    assert!(rec_cross.evicted.is_empty());
    assert!(
        rt.resident_state(SpaceId(1), TelemetryScope::LocalInclusive)
            .is_some(),
        "CAS Disabled must preserve prior resident child_a when incoming root fails on cross-link"
    );
}

#[test]
fn width4_shadow_independent_speculation_required_guard_and_zone_isolation() {
    let bp = build_test_blueprint();
    let origin = WallClockSec::new(1_700_000_000);
    let tel = StaticTelemetrySource::new([2_000, 2_000]);

    // Paired worlds for 0-bit non-interference verification: World A runs only public shadow turns;
    // World B interleaves 12 confined width-4 shadow turns (Active & Disabled) between them.
    let mut rt_a = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_a");
    let mut rt_b = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_b");

    let inp_int = input_with(LACUNA_CODE_INTERIOR, 0xAA_BB_CC_01, 0, false);
    let inp_ext = input_with(LACUNA_CODE_EXTERIOR, 0xAA_BB_CC_02, 20, false);
    let inp_undef = input_with(LACUNA_CODE_UNDEFINED, 0xAA_BB_CC_01, 0, false);
    let inp_secret = input_with(LACUNA_CODE_INTERIOR, 0xCC_DD_EE_01, 0, true);

    // 1. Interleave 12 confined width-4 shadow turns (Active winners + Disabled required_mask
    //    aborts + multi-space unfolds) strictly on `rt_b`.
    let mut ov_req = OverlaySpawnRequest::for_local_space(SpaceId(4), 0xCC_DD_EE_01);
    ov_req.min_strain_threshold = 0;
    let ov_b = rt_b.spawn_ephemeral_overlay(ov_req).expect("overlay b");

    for round in 0..12u64 {
        let mut bc = StepBudget::new(8);
        let conf_out = rt_b
            .step_shadow_confined(
                ShadowStepRequest {
                    branches: [
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(4),
                            base_input: &inp_secret,
                            query_sig: 0xCC_DD_EE_02, // unfolds confined_b
                            cost: 20,
                            branch_tag: 100 + round as u32,
                            masked: false,
                        }),
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(5),
                            base_input: if round % 3 == 0 {
                                &inp_undef
                            } else {
                                &inp_secret
                            },
                            query_sig: 0xCC_DD_EE_02,
                            cost: 10,
                            branch_tag: 200 + round as u32,
                            masked: false,
                        }),
                        None,
                        None,
                    ],
                    required_mask: if round % 3 == 0 { 0b0010 } else { 0 },
                    telemetry: &tel,
                    hop_budget: &mut bc,
                    now_unix_sec: origin.saturating_add_sec(round),
                },
                None,
            )
            .expect("confined shadow");
        assert_eq!(
            format!("{conf_out:?}"),
            "ConfinedShadowTurnOutcome([REDACTED])"
        );
        if round % 3 == 0 {
            assert_eq!(conf_out.lifecycle(), TxLifecycleState::Disabled);
            assert_eq!(conf_out.verdict().status(), ShadowStatus::Undefined);
            assert!(conf_out.committed_outcome().is_none());
        } else {
            assert_eq!(conf_out.lifecycle(), TxLifecycleState::Active);
            assert_eq!(conf_out.verdict().selected_slot(), Some(1));
            assert!(conf_out.committed_outcome().is_some());
        }
    }
    // Confined shadow turns must NOT drift `public_macro_epoch` or break `BibaIntegrityPin`!
    assert_eq!(
        rt_b.public_whole_view().effective_macro_epoch(),
        LogicalEpoch::ZERO
    );
    assert!(rt_b.step_ephemeral_overlay(ov_b, &inp_secret, &tel).is_ok());

    // 2. Public width-4 Shadow: slot 0 (`Exterior`, cost 5), slot 1 (`Interior`, cost 50, bypass),
    //    slot 2 (`Interior`, cost 50, non-bypass -> `child_b` has `allow_bypass = false`), slot 3
    //    masked. Slot 2 MUST win (Interior > Exterior, tied cost 50 -> non-bypass beats bypass),
    //    and ONLY `child_b` (SpaceId(2)) commits (`child_a` stays unstepped epoch 0).
    for (rt, label) in [(&mut rt_a, "world_a"), (&mut rt_b, "world_b")] {
        let mut hook = RecordingFailHook::new(None);
        let mut b_pub = StepBudget::new(6);
        let out = rt
            .step_shadow_public(
                ShadowStepRequest {
                    branches: [
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(1),
                            base_input: &inp_ext,
                            query_sig: 0xAA_BB_CC_01,
                            cost: 5,
                            branch_tag: 10,
                            masked: false,
                        }),
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(1),
                            base_input: &inp_int,
                            query_sig: 0xAA_BB_CC_01,
                            cost: 50,
                            branch_tag: 20,
                            masked: false,
                        }),
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(2),
                            base_input: &inp_int,
                            query_sig: 0xAA_BB_CC_02,
                            cost: 50,
                            branch_tag: 30,
                            masked: false,
                        }),
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(0),
                            base_input: &inp_int,
                            query_sig: 0x11_22_33_44,
                            cost: 1,
                            branch_tag: 40,
                            masked: true,
                        }),
                    ],
                    required_mask: 0b1000, // masked required branch excluded without forcing Undefined
                    telemetry: &tel,
                    hop_budget: &mut b_pub,
                    now_unix_sec: origin.saturating_add_sec(100),
                },
                Some(&mut hook),
            )
            .expect(label);
        assert_eq!(out.lifecycle, TxLifecycleState::Active);
        assert_eq!(out.verdict.status(), ShadowStatus::Evaluated);
        assert_eq!(out.verdict.selected_slot(), Some(2));
        assert_eq!(out.verdict.why_rejected_mask(), 0b1000);
        assert_eq!(out.verdict.selected_branch_tag(), 30);
        // Only winning branch slot 2 (SpaceId(2), ExecutorSlotId(2)) activated its hook.
        assert_eq!(hook.activated, vec![(SpaceId(2), ExecutorSlotId(2))]);
        assert!(hook.evicted.is_empty());
        // Loser branch SpaceId(1) must remain completely untouched (epoch 0).
        let pv = rt.public_whole_view();
        assert_eq!(
            pv.space_epoch_header(SpaceId(1)).unwrap().local_epoch,
            LogicalEpoch::ZERO
        );
        assert_eq!(
            pv.space_epoch_header(SpaceId(2)).unwrap().local_epoch,
            LogicalEpoch::new(1)
        );
    }

    // Paired-world 0-bit non-interference assertion across PublicOnly views.
    let va = rt_a.public_whole_view();
    let vb = rt_b.public_whole_view();
    assert_eq!(va.effective_macro_epoch(), vb.effective_macro_epoch());
    assert_eq!(va.live_telemetry(), vb.live_telemetry());
    assert_eq!(va.prior_telemetry(), vb.prior_telemetry());
    assert_eq!(va.boundary_strain(), vb.boundary_strain());
    assert_eq!(
        va.public_resident_space_count(),
        vb.public_resident_space_count()
    );
    assert_eq!(
        va.render_live_mermaid(MapFilter::All),
        vb.render_live_mermaid(MapFilter::All)
    );

    // 3. `required_mask` non-fallback abort on public shadow: slot 0 is `Interior`, slot 1 is
    //    required and hits `Undefined` -> MUST abort to `Disabled`, 0 hook calls, live state and
    //    `public_macro_epoch` completely untouched.
    let pre_pub_epoch = rt_a.public_whole_view().effective_macro_epoch();
    let pre_cas_a = rt_a.capture_cas_precondition(SpaceId(1));
    let mut hook_req = RecordingFailHook::new(None);
    let mut b_req = StepBudget::new(4);
    let req_abort = rt_a
        .step_shadow_public(
            ShadowStepRequest {
                branches: [
                    Some(ShadowBranchRequest {
                        focus_id: SpaceId(1),
                        base_input: &inp_int,
                        query_sig: 0xAA_BB_CC_01,
                        cost: 1,
                        branch_tag: 1,
                        masked: false,
                    }),
                    Some(ShadowBranchRequest {
                        focus_id: SpaceId(2),
                        base_input: &inp_undef,
                        query_sig: 0xAA_BB_CC_02,
                        cost: 1,
                        branch_tag: 2,
                        masked: false,
                    }),
                    None,
                    None,
                ],
                required_mask: 0b0010,
                telemetry: &tel,
                hop_budget: &mut b_req,
                now_unix_sec: origin.saturating_add_sec(110),
            },
            Some(&mut hook_req),
        )
        .expect("required_mask abort returns Ok(Disabled)");
    assert_eq!(req_abort.lifecycle, TxLifecycleState::Disabled);
    assert_eq!(req_abort.verdict.status(), ShadowStatus::Undefined);
    assert_eq!(req_abort.verdict.selected_slot(), None);
    assert!(req_abort.committed_outcome.is_none());
    assert!(hook_req.activated.is_empty());
    assert!(hook_req.evicted.is_empty());
    assert_eq!(
        rt_a.public_whole_view().effective_macro_epoch(),
        pre_pub_epoch
    );
    assert_eq!(rt_a.capture_cas_precondition(SpaceId(1)), pre_cas_a);

    // 4. Fail-closed errors: public shadow rejects confined space; invalid required_mask rejects
    //    with RuntimeError::Shadow(InvalidRequiredMask); BroadcastProfile lockout rejects
    //    step_shadow_confined with BroadcastLockoutActive.
    let mut b_bad = StepBudget::new(4);
    assert_eq!(
        rt_a.step_shadow_public(
            ShadowStepRequest {
                branches: [
                    Some(ShadowBranchRequest {
                        focus_id: SpaceId(4),
                        base_input: &inp_int,
                        query_sig: 0xCC_DD_EE_01,
                        cost: 1,
                        branch_tag: 1,
                        masked: false,
                    }),
                    None,
                    None,
                    None,
                ],
                required_mask: 0,
                telemetry: &tel,
                hop_budget: &mut b_bad,
                now_unix_sec: origin.saturating_add_sec(120),
            },
            None,
        )
        .err(),
        Some(RuntimeError::ConfidentialInputInPortableSpace(SpaceId(4)))
    );
    assert_eq!(
        rt_a.step_shadow_public(
            ShadowStepRequest {
                branches: [None, None, None, None],
                required_mask: 0b0001,
                telemetry: &tel,
                hop_budget: &mut b_bad,
                now_unix_sec: origin.saturating_add_sec(120),
            },
            None,
        )
        .err(),
        Some(RuntimeError::Shadow(ShadowError::InvalidRequiredMask))
    );

    // Empty active_mask returns Skip + Disabled cleanly.
    let skip_out = rt_a
        .step_shadow_public(
            ShadowStepRequest {
                branches: [None, None, None, None],
                required_mask: 0,
                telemetry: &tel,
                hop_budget: &mut b_bad,
                now_unix_sec: origin.saturating_add_sec(120),
            },
            None,
        )
        .expect("empty shadow skip");
    assert_eq!(skip_out.verdict.status(), ShadowStatus::Skip);
    assert_eq!(skip_out.lifecycle, TxLifecycleState::Disabled);

    // BroadcastProfile lockout scrubs confined arena and denies step_shadow_confined fail-closed.
    let profile_a = rt_a.lock_broadcast_profile();
    let profile_b = rt_b.lock_broadcast_profile();
    let frame_a = profile_a
        .emit_frame(&profile_a.view(&rt_a).expect("va"), MapFilter::All)
        .expect("fa");
    let frame_b = profile_b
        .emit_frame(&profile_b.view(&rt_b).expect("vb"), MapFilter::All)
        .expect("fb");
    assert_eq!(
        frame_a, frame_b,
        "BroadcastFrames must remain bit-identical"
    );

    let mut b_lock = StepBudget::new(4);
    assert_eq!(
        rt_b.step_shadow_confined(
            ShadowStepRequest {
                branches: [
                    Some(ShadowBranchRequest {
                        focus_id: SpaceId(4),
                        base_input: &inp_secret,
                        query_sig: 0xCC_DD_EE_01,
                        cost: 1,
                        branch_tag: 1,
                        masked: false,
                    }),
                    None,
                    None,
                    None,
                ],
                required_mask: 0,
                telemetry: &tel,
                hop_budget: &mut b_lock,
                now_unix_sec: origin.saturating_add_sec(130),
            },
            None,
        )
        .err(),
        Some(RuntimeError::BroadcastLockoutActive(SpaceId(4)))
    );
}

#[test]
fn cas_atomicity_deterministic_property_sweep_across_lru_capacities() {
    let bp = build_test_blueprint();
    let origin = WallClockSec::new(1_700_000_000);
    let sigs = [
        0x11_22_33_44u32,
        0xAA_BB_CC_01,
        0xAA_BB_CC_02,
        0xCC_DD_EE_01,
    ];

    let mut rng = 0xCA50_54AD_0000_0001u64;
    let next_u64 = |s: &mut u64| -> u64 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    for &lru_cap in &[1usize, 2, 4, 8] {
        let store = MemStore::default();
        let mut rt = Runtime::new(
            &bp,
            Box::new(store.clone()),
            lru_cap,
            DecayUnitSec::new(60),
            origin,
        )
        .expect("rt");
        let mut now_sec = 1_700_000_000u64;

        for _ in 0..125usize {
            let r = next_u64(&mut rng);
            now_sec += r % 90;
            let focus = SpaceId(((r >> 8) as usize % bp.spaces.len()) as u32);
            let sig = sigs[(r >> 16) as usize % sigs.len()];
            let secret = (r & 7) == 0;
            let inp = input_with(
                if (r >> 24) & 3 == 0 {
                    LACUNA_CODE_EXTERIOR
                } else {
                    LACUNA_CODE_INTERIOR
                },
                sig,
                ((r >> 28) & 0x1F) as u8,
                secret,
            );
            let tel = StaticTelemetrySource::new([2_000, 2_000]);
            let fail_slot = if (r >> 36) & 3 == 0 {
                Some(ExecutorSlotId(((r >> 40) % 6) as u32))
            } else {
                None
            };
            let mut hook = RecordingFailHook::new(fail_slot);
            let mut budget = StepBudget::new(4);

            // Snapshot full pre-turn observables before running turn.
            let pre_cas = rt.capture_cas_precondition(focus);
            let pre_pub_ep = rt.public_whole_view().effective_macro_epoch();
            let pre_loc_ep = rt
                .whole_view(TelemetryScope::LocalInclusive)
                .effective_macro_epoch();
            let pre_res_cnt = rt
                .whole_view(TelemetryScope::LocalInclusive)
                .resident_space_count();
            let pre_live = *rt
                .whole_view(TelemetryScope::LocalInclusive)
                .live_telemetry();

            let res = rt.step_space(
                StepRequest {
                    focus_id: focus,
                    base_input: &inp,
                    query_sig: sig,
                    telemetry: &tel,
                    hop_budget: &mut budget,
                    now_unix_sec: WallClockSec::new(now_sec),
                },
                Some(&mut hook),
            );

            if res.is_err() {
                assert!(
                    hook.evicted.is_empty(),
                    "Disabled/Err turn must never invoke on_slot_evicted"
                );
                assert_eq!(budget.remaining(), 4, "hop_budget must be restored on Err");
                assert_eq!(rt.capture_cas_precondition(focus), pre_cas);
                assert_eq!(rt.public_whole_view().effective_macro_epoch(), pre_pub_ep);
                assert_eq!(
                    rt.whole_view(TelemetryScope::LocalInclusive)
                        .effective_macro_epoch(),
                    pre_loc_ep
                );
                assert_eq!(
                    rt.whole_view(TelemetryScope::LocalInclusive)
                        .resident_space_count(),
                    pre_res_cnt
                );
                assert_eq!(
                    *rt.whole_view(TelemetryScope::LocalInclusive)
                        .live_telemetry(),
                    pre_live
                );
            }
        }
    }
}
