// name: substrate/interpretation/runtime/tests/zero_alloc.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strict zero-heap-allocation proof (`C_alloc == 0`, `alloc_bytes == 0`) for resident nominal
//! single-space [`Runtime::step_space`] round-trips (including [`StepOutcome`] drop) and
//! `Disabled` fail-closed aborts, using a `const`-initialized thread-local RAII guard (safe under
//! parallel `libtest` execution).

#[cfg(not(all(miri, windows)))]
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use liminika_kernel::{
    KernelInput, KernelMode, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE,
    PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology, StepBudget,
    TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{
    LACUNA_CODE_INTERIOR, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PolicyTag, RESTRICT_LOCAL_ONLY,
    RESTRICT_NO_EGRESS, ScopeFrame, ScopeMasks, TemporalKind,
};
use liminika_runtime::{
    DecayUnitSec, ExecutorSlotHook, ExecutorSlotId, GraphBlueprint, NoopStateStore, PageLocator,
    PagerError, Runtime, RuntimeError, ShadowBranchRequest, ShadowStepRequest, SlotHookError,
    SlotHookErrorKind, SpaceBlueprint, SpaceId, StaticTelemetrySource, StepRequest,
    TxLifecycleState, WallClockSec,
};

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

struct AllocGuard;

impl AllocGuard {
    fn start() -> Self {
        THREAD_ALLOC_CALLS.with(|c| c.set(0));
        THREAD_ALLOC_BYTES.with(|b| b.set(0));
        COUNTING.with(|c| c.set(true));
        Self
    }

    fn snapshot(&self) -> (usize, usize) {
        (
            THREAD_ALLOC_CALLS.with(Cell::get),
            THREAD_ALLOC_BYTES.with(Cell::get),
        )
    }
}

impl Drop for AllocGuard {
    fn drop(&mut self) {
        COUNTING.with(|c| c.set(false));
    }
}

#[cfg(not(all(miri, windows)))]
struct CountingAlloc;

#[cfg(not(all(miri, windows)))]
#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[cfg(not(all(miri, windows)))]
// SAFETY: Delegates directly to `std::alloc::System` while counting allocations strictly on the
// thread currently holding an active `AllocGuard` via `const`-initialized zero-alloc TLS.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.try_with(Cell::get).unwrap_or(false) {
            let _ = THREAD_ALLOC_CALLS.try_with(|c| c.set(c.get().saturating_add(1)));
            let _ = THREAD_ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
        }
        // SAFETY: Forwarding unchanged `layout` to the standard system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarding a pointer and layout previously obtained from `System::alloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn make_topology(ports: u8, local_only: bool) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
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
        } else {
            PORT_ROLE_SUBSPACE
        };
        *slot = PortSpec::new(tag, restrict, role);
    }
    topo.recompute_masks();
    topo.lane_count = 1;
    let mask = (1u16 << ports) - 1;
    topo.lanes[0] = LaneSpec::new(mask, 0b01, 64, LANE_FLAG_BYPASS_OK);
    topo
}

fn build_zero_alloc_blueprint() -> GraphBlueprint {
    let bounds = [
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
    ];
    let res = ResidualPolicy::new(KernelMode::Strict, 2, 8, 0);
    GraphBlueprint {
        spaces: vec![
            SpaceBlueprint {
                name: "hub".to_string(),
                parents: Vec::new(),
                required_parent_mask: 0,
                role_flags: PORT_ROLE_ANCHOR,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x11_22_33_44,
                space_tag: 1,
                topology: make_topology(3, false),
                bound_specs: bounds,
                residual: res,
                page_locator: PageLocator {
                    blueprint_rel: "hub.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: Some(ExecutorSlotId(1)),
                absence_mode: None,
                root_domain: None,
            },
            SpaceBlueprint {
                name: "child_leaf".to_string(),
                parents: vec![liminika_runtime::ParentBinding { parent: 0, port: 1 }],
                required_parent_mask: 0,
                role_flags: PORT_ROLE_SUBSPACE,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0xAA_BB_CC_DD,
                space_tag: 2,
                topology: make_topology(2, false),
                bound_specs: bounds,
                residual: res,
                page_locator: PageLocator {
                    blueprint_rel: "child_leaf.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: Some(ExecutorSlotId(2)),
                absence_mode: None,
                root_domain: None,
            },
            SpaceBlueprint {
                name: "confined_leaf".to_string(),
                parents: Vec::new(),
                required_parent_mask: 0,
                role_flags: PORT_ROLE_ANCHOR,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: true,
                locality_sig_hint: 0x55_66_77_88,
                space_tag: 3,
                topology: make_topology(2, true),
                bound_specs: bounds,
                residual: res,
                page_locator: PageLocator {
                    blueprint_rel: "confined_leaf.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: Some(ExecutorSlotId(3)),
                absence_mode: None,
                root_domain: None,
            },
        ],
        cross_links: Vec::new(),
    }
}

struct AlwaysFailHook;

impl ExecutorSlotHook for AlwaysFailHook {
    fn on_slot_activated(
        &mut self,
        space_id: SpaceId,
        slot: ExecutorSlotId,
    ) -> Result<(), SlotHookError> {
        Err(SlotHookError::new(
            SlotHookErrorKind::Unavailable,
            space_id,
            slot,
            None,
        ))
    }

    fn on_slot_evicted(&mut self, _space_id: SpaceId, _slot: ExecutorSlotId) {}
}

#[test]
fn nominal_single_space_resident_turn_and_disabled_abort_allocate_zero_bytes() {
    let bp = build_zero_alloc_blueprint();
    let origin = WallClockSec::new(1_700_000_000);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("runtime");
    let tel = StaticTelemetrySource::new([4_000, 4_000]);

    let mut nominal = KernelInput::empty();
    nominal.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b01,
        read: 0b01,
        write: 0,
    });
    nominal.observations[0].locality_sig = 0x11_22_33_44;
    nominal.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    nominal.observations[0].confidence_q7 = 100;

    let mut nominal_child = nominal;
    nominal_child.observations[0].locality_sig = 0xAA_BB_CC_DD;

    let mut secret_input = nominal;
    secret_input.observations[0].locality_sig = 0x55_66_77_88;
    secret_input.observations[0].policy_tag |= POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
    secret_input.observations[0].restrict_mask |= RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;

    // Warm up residency & first-record telemetry IDs for hub, child_leaf, and confined_leaf.
    for (sid, sig, inp) in [
        (SpaceId(0), 0x11_22_33_44, &nominal),
        (SpaceId(1), 0xAA_BB_CC_DD, &nominal_child),
        (SpaceId(2), 0x55_66_77_88, &secret_input),
    ] {
        let mut b = StepBudget::new(4);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: sid,
                    base_input: inp,
                    query_sig: sig,
                    telemetry: &tel,
                    hop_budget: &mut b,
                    now_unix_sec: origin,
                },
                None,
            )
            .expect("warmup");
    }

    let mut fail_hook = AlwaysFailHook;
    let guard = AllocGuard::start();

    // 1. 16 resident nominal leaf turns (public + confined) — full StepOutcome round-trip + drop.
    for tick in 1..=16u64 {
        let mut b_leaf = StepBudget::new(4);
        let out_leaf = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(1),
                    base_input: &nominal_child,
                    query_sig: 0xAA_BB_CC_DD,
                    telemetry: &tel,
                    hop_budget: &mut b_leaf,
                    now_unix_sec: origin.saturating_add_sec(tick),
                },
                None,
            )
            .expect("leaf nominal");
        let _ep = out_leaf.pulse.epoch_id;
        let _act = out_leaf.activated_slots.len();
        drop(out_leaf);

        let (c1, b1) = guard.snapshot();
        assert_eq!((c1, b1), (0, 0), "leaf nominal tick={tick}");

        // Hub with children but non-resonant sig (0 unfolded children, 0 children.to_vec() allocs).
        let mut b_hub = StepBudget::new(4);
        let out_hub = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &nominal,
                    query_sig: 0x11_22_33_44,
                    telemetry: &tel,
                    hop_budget: &mut b_hub,
                    now_unix_sec: origin.saturating_add_sec(tick),
                },
                None,
            )
            .expect("hub nominal");
        let skip = out_hub.dormant_skipped;
        let unfolded = out_hub.unfolded_children.len();
        drop(out_hub);
        assert_eq!(skip, 1);
        assert_eq!(unfolded, 0);
        let (c2, b2) = guard.snapshot();
        assert_eq!((c2, b2), (0, 0), "hub nominal tick={tick}");

        // Confined leaf nominal turn (stack InlineDelta + Drop zero-scrub, 0 B heap).
        let mut b_conf = StepBudget::new(4);
        let out_conf = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(2),
                    base_input: &secret_input,
                    query_sig: 0x55_66_77_88,
                    telemetry: &tel,
                    hop_budget: &mut b_conf,
                    now_unix_sec: origin.saturating_add_sec(tick),
                },
                None,
            )
            .expect("confined leaf nominal");
        let _c_ep = out_conf.pulse.epoch_id;
        drop(out_conf);
        let (c3, b3) = guard.snapshot();
        assert_eq!((c3, b3), (0, 0), "confined leaf nominal tick={tick}");
    }
    assert_eq!(
        rt.public_trace_store().total_emitted(),
        0,
        "48 resident nominal turns must emit strictly 0 public trace records"
    );
    assert_eq!(
        rt.confined_trace_total_emitted(),
        0,
        "resident nominal confined turns must emit strictly 0 confined trace records"
    );

    // 2. Fail-closed `Disabled` aborts must also allocate strictly 0 B.
    let mut b_err1 = StepBudget::new(4);
    let e_unknown = rt.step_space(
        StepRequest {
            focus_id: SpaceId(99),
            base_input: &nominal,
            query_sig: 0x11_22_33_44,
            telemetry: &tel,
            hop_budget: &mut b_err1,
            now_unix_sec: origin.saturating_add_sec(20),
        },
        None,
    );
    let mut b_err2 = StepBudget::new(4);
    let e_conf_port = rt.step_space(
        StepRequest {
            focus_id: SpaceId(1),
            base_input: &secret_input,
            query_sig: 0xAA_BB_CC_DD,
            telemetry: &tel,
            hop_budget: &mut b_err2,
            now_unix_sec: origin.saturating_add_sec(21),
        },
        None,
    );
    let mut b_err3 = StepBudget::new(4);
    let e_hook = rt.step_space(
        StepRequest {
            focus_id: SpaceId(1),
            base_input: &nominal,
            query_sig: 0xAA_BB_CC_DD,
            telemetry: &tel,
            hop_budget: &mut b_err3,
            now_unix_sec: origin.saturating_add_sec(22),
        },
        Some(&mut fail_hook),
    );

    // 3. `step_shadow_public` (Active + Disabled all-masked + Disabled required_mask abort)
    //    recording into pre-allocated `PublicIngressRing` + `PublicShadowIngressRing` +
    //    `PublicTraceStore` MUST allocate strictly 0 B heap.
    let mut b_sh_act = StepBudget::new(4);
    let sh_act = rt.step_shadow_public(
        ShadowStepRequest {
            branches: [
                Some(ShadowBranchRequest {
                    focus_id: SpaceId(0),
                    base_input: &nominal,
                    query_sig: 0x11_22_33_44,
                    cost: 10,
                    branch_tag: 1,
                    masked: false,
                }),
                Some(ShadowBranchRequest {
                    focus_id: SpaceId(1),
                    base_input: &nominal_child,
                    query_sig: 0xAA_BB_CC_DD,
                    cost: 20,
                    branch_tag: 2,
                    masked: false,
                }),
                None,
                None,
            ],
            required_mask: 0b0001,
            telemetry: &tel,
            hop_budget: &mut b_sh_act,
            now_unix_sec: origin.saturating_add_sec(23),
        },
        None,
    );
    let mut fault_in = nominal;
    fault_in.external_fault = true;
    let mut b_sh_dis = StepBudget::new(4);
    let sh_dis = rt.step_shadow_public(
        ShadowStepRequest {
            branches: [
                Some(ShadowBranchRequest {
                    focus_id: SpaceId(0),
                    base_input: &fault_in,
                    query_sig: 0x11_22_33_44,
                    cost: 10,
                    branch_tag: 3,
                    masked: false,
                }),
                Some(ShadowBranchRequest {
                    focus_id: SpaceId(1),
                    base_input: &nominal_child,
                    query_sig: 0xAA_BB_CC_DD,
                    cost: 20,
                    branch_tag: 4,
                    masked: true,
                }),
                None,
                None,
            ],
            required_mask: 0b0001,
            telemetry: &tel,
            hop_budget: &mut b_sh_dis,
            now_unix_sec: origin.saturating_add_sec(24),
        },
        None,
    );

    let (calls, bytes) = guard.snapshot();
    drop(guard);

    assert_eq!(sh_act.expect("sh_act").lifecycle, TxLifecycleState::Active);
    assert_eq!(
        sh_dis.expect("sh_dis").lifecycle,
        TxLifecycleState::Disabled
    );
    assert_eq!(
        rt.public_ingress_ring().shadow_ring().total_recorded(),
        2,
        "both Active and Disabled step_shadow_public turns must record at 0 B heap"
    );

    assert_eq!(
        e_unknown.err(),
        Some(RuntimeError::Pager(PagerError::UnknownSpace(SpaceId(99))))
    );
    assert_eq!(
        e_conf_port.err(),
        Some(RuntimeError::ConfidentialInputInPortableSpace(SpaceId(1)))
    );
    assert!(matches!(
        e_hook.err(),
        Some(RuntimeError::Pager(PagerError::SlotHook(_)))
    ));
    assert!(
        rt.public_trace_store().total_emitted() >= 1,
        "Disabled slot-hook abort must record into fixed-capacity PublicTraceStore at 0 B heap"
    );
    assert!(
        rt.confined_trace_total_emitted() >= 1,
        "ConfidentialInputInPortableSpace must route strictly to ConfinedTraceStore at 0 B heap"
    );
    assert_eq!(
        calls, 0,
        "expected 0 heap allocations across resident nominal turns and Disabled aborts"
    );
    assert_eq!(
        bytes, 0,
        "expected 0 heap bytes across resident nominal turns and Disabled aborts"
    );
}

#[test]
fn multi_parent_diamond_dag_resident_nominal_turn_allocates_zero_bytes() {
    let bounds = [
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
    ];
    let res = ResidualPolicy::new(KernelMode::Strict, 2, 8, 0);
    let mk = |name: &str,
              parents: Vec<liminika_runtime::ParentBinding>,
              req_mask: u8,
              sig: u32,
              ports: u8| SpaceBlueprint {
        name: name.to_string(),
        parents,
        required_parent_mask: req_mask,
        role_flags: PORT_ROLE_ANCHOR,
        temporal_kind: TemporalKind::Temporal,
        is_local_only: false,
        locality_sig_hint: sig,
        space_tag: 1,
        topology: make_topology(ports, false),
        bound_specs: bounds,
        residual: res,
        page_locator: PageLocator {
            blueprint_rel: format!("{name}.lmnk"),
            state_rel: None,
        },
        executor_slot: None,
        absence_mode: None,
        root_domain: None,
    };
    // Diamond DAG: A(0) -> B(1), A(0) -> C(2), B(1) | C(2) -> D(3) with B required (mask = 0b01).
    let bp = GraphBlueprint {
        spaces: vec![
            mk("root_a", Vec::new(), 0, 0x10_10_10_10, 4),
            mk(
                "branch_b",
                vec![liminika_runtime::ParentBinding { parent: 0, port: 1 }],
                0,
                0x20_20_20_20,
                3,
            ),
            mk(
                "branch_c",
                vec![liminika_runtime::ParentBinding { parent: 0, port: 2 }],
                0,
                0x30_30_30_30,
                3,
            ),
            mk(
                "diamond_join_d",
                vec![
                    liminika_runtime::ParentBinding { parent: 1, port: 1 },
                    liminika_runtime::ParentBinding { parent: 2, port: 1 },
                ],
                0b01,
                0x40_40_40_40,
                2,
            ),
        ],
        cross_links: Vec::new(),
    };
    let origin = WallClockSec::new(1_700_000_000);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("diamond runtime");
    assert_eq!(rt.graph().parents(SpaceId(3)), &[SpaceId(1), SpaceId(2)]);
    assert_eq!(rt.graph().required_parent_mask(SpaceId(3)), 0b01);
    let tel = StaticTelemetrySource::new([4_000, 4_000]);

    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b01,
        read: 0b01,
        write: 0,
    });
    inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    inp.observations[0].confidence_q7 = 100;

    // Warm up B, C, and D so D's parents and D itself are resident and recorded.
    for (sid, sig) in [
        (SpaceId(1), 0x20_20_20_20),
        (SpaceId(2), 0x30_30_30_30),
        (SpaceId(3), 0x40_40_40_40),
    ] {
        inp.observations[0].locality_sig = sig;
        let mut b = StepBudget::new(4);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: sid,
                    base_input: &inp,
                    query_sig: sig,
                    telemetry: &tel,
                    hop_budget: &mut b,
                    now_unix_sec: origin,
                },
                None,
            )
            .expect("warmup");
    }

    inp.observations[0].locality_sig = 0x40_40_40_40;
    let guard = AllocGuard::start();
    for tick in 1..=16u64 {
        let mut b = StepBudget::new(4);
        let out = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(3),
                    base_input: &inp,
                    query_sig: 0x40_40_40_40,
                    telemetry: &tel,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(tick),
                },
                None,
            )
            .expect("diamond join nominal");
        let _ep = out.pulse.epoch_id;
        drop(out);
        let (calls, bytes) = guard.snapshot();
        assert_eq!(
            (calls, bytes),
            (0, 0),
            "diamond join nominal tick={tick} must allocate strictly 0 B"
        );
    }
    drop(guard);
    assert_eq!(
        rt.public_trace_store().total_emitted(),
        0,
        "16 resident multi-parent diamond nominal turns must emit strictly 0 trace records"
    );
    assert!(
        rt.public_ingress_ring().total_recorded() >= 19,
        "automatic PublicIngressRing must record warmup + 16 diamond nominal turns with 0 B alloc"
    );
}

#[cfg(not(all(miri, windows)))]
#[test]
fn counting_alloc_positive_control() {
    let guard = AllocGuard::start();
    let boxed = std::hint::black_box(Box::new(1u64));
    let (calls, bytes) = guard.snapshot();
    drop(guard);
    drop(boxed);
    assert!(
        calls >= 1 && bytes >= std::mem::size_of::<u64>(),
        "CountingAlloc failed to intercept heap allocation: calls={calls}, bytes={bytes}"
    );
}
