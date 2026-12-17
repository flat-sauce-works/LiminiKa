// name: substrate/abstraction/core/tests/zero_alloc_and_bench.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strict zero-heap-allocation proof (`C_alloc == 0`, `alloc_bytes == 0`) across the full
//! `Lv.1 kernel -> Lv.2 core` data-plane + 3-bank pipeline using a thread-local RAII guard
//! (immune to parallel `libtest` harness threads), plus reproducible Release latency probe
//! (run with `--release -- --ignored --nocapture`).

#[cfg(not(all(miri, windows)))]
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use liminika_core::{
    BoundBank, PendingMap, TraceBank, TraceDeposit, VECTOR_LEN, scale_authorized,
    scale_vector_64_q7,
};
use liminika_kernel::{
    ChannelFace, ChannelMaskSpec, ContactLens, FULL_SIG_MASK, JunctionPolicy, KernelInput,
    KernelMode, KernelPolicy, KernelState, LANE_FLAG_BYPASS_OK, LENS_FLAG_EXTERIOR_AS_PREDICTED,
    LaneSpec, MAX_LANES, MIN_OVERLAP_BITS, PORT_ROLE_ANCHOR, PORT_ROLE_TEMPORAL, PhysicalBoundSpec,
    PortSpec, ResidualPolicy, SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS,
    ValidatedTopology, step_kernel, step_kernel_validated,
};
use liminika_liminal::{
    Lacuna, POLICY_TAG_PINNED_GUARD, POLICY_TAG_UNTRUSTED_IN, PolicyTag, RESTRICT_PINNED,
    ScopeFrame, TagClause,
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

// On Windows Miri, wrapping `std::alloc::System` triggers an upstream Stacked Borrows mismatch
// inside `std::sys::alloc::windows::dealloc` for over-aligned test harness allocations.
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

fn build_pipeline_fixture() -> (
    SpaceTopology,
    KernelPolicy,
    KernelInput,
    [[i8; VECTOR_LEN]; MAX_LANES],
) {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 4;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
    topo.ports[2] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_TEMPORAL,
    );
    topo.ports[3] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_TEMPORAL,
    );
    topo.recompute_masks();
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo.lane_count = 3;
    topo.lanes[0] = LaneSpec::new(0b0011, 0b0001, 80, LANE_FLAG_BYPASS_OK);
    topo.lanes[1] = LaneSpec::new(0b0101, 0b0001, 60, 0);
    topo.lanes[2] = LaneSpec::new(0b1010, 0b0010, 50, 0);

    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
        residual: ResidualPolicy::new(KernelMode::Residual, 2, 16, 0),
        contact_lens: ContactLens::open(0x12_34_56_78, LENS_FLAG_EXTERIOR_AS_PREDICTED),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 4,
    };

    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::new(1, 0b1111, 0b1111);
    input.load_sample_q15 = 8_192;
    input.observations[0].lacuna_code = Lacuna::Interior.code();
    input.observations[0].confidence_q7 = 100;
    input.observations[0].locality_sig = 0x12_34_56_78;
    input.observations[1].lacuna_code = Lacuna::Interior.code();
    input.observations[1].confidence_q7 = 96;
    input.observations[1].locality_sig = 0x12_34_56_78;
    input.observations[2].lacuna_code = Lacuna::Exterior.code();
    input.observations[2].confidence_q7 = 80;
    input.observations[2].conflict_q7 = 48;
    input.observations[2].locality_sig = 0x12_34_00_00;
    input.observations[3].lacuna_code = Lacuna::Exterior.code();
    input.observations[3].confidence_q7 = 76;
    input.observations[3].deficit_q7 = 32;
    input.observations[3].locality_sig = 0x12_34_56_00;

    let mut lane_vecs = [[0i8; VECTOR_LEN]; MAX_LANES];
    for (l, row) in lane_vecs.iter_mut().enumerate().take(3) {
        for (e, cell) in row.iter_mut().enumerate() {
            *cell = (((l as i32) * 23 - (e as i32) * 3) % 120) as i8;
        }
    }

    (topo, policy, input, lane_vecs)
}

#[test]
fn test4_lv1_to_lv2_pipeline_and_three_state_banks_perform_zero_heap_allocations() {
    let (topo, policy, input, lane_vecs) = build_pipeline_fixture();
    let mut kstate = KernelState::new(8_192, 0);
    let mut bbank = BoundBank::new(
        [
            PhysicalBoundSpec::new(24_000, 2_000, 2, 12, 32),
            PhysicalBoundSpec::new(22_000, 1_500, 2, 12, 32),
            PhysicalBoundSpec::new(20_000, 1_000, 2, 10, 32),
        ],
        [8_000, 6_000, 5_000],
    )
    .unwrap();
    let mut tbank: TraceBank<8> = TraceBank::empty();
    let mut hmap: PendingMap<8> = PendingMap::empty();

    let shape = ChannelMaskSpec::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
    let actual_a = ChannelFace::actual(1, shape, PolicyTag::NONE, 0, 80, 0x12_34_56_78).unwrap();
    let actual_b = ChannelFace::actual(2, shape, PolicyTag::NONE, 0, 80, 0x12_34_56_78).unwrap();

    let iters = if cfg!(miri) { 4 } else { 128 };
    let guard = AllocGuard::start();

    for step in 0..iters {
        let dec = step_kernel(&topo, &policy, &mut kstate, &input);
        let clearance = dec
            .action_clearance()
            .expect("verified anchor junction must mint Action clearance");
        let scaled = scale_authorized(clearance, &dec, &lane_vecs).unwrap();
        assert!(!scaled.is_zero());

        let summary = bbank.observe_all(&[10_000, 9_000, 8_000], &[false, false, false]);
        assert!(summary.allows_irreversible());

        let _ = tbank.deposit(TraceDeposit {
            id: (step as u32) % 4,
            locality_sig: 0x12_34_56_78,
            policy_tag: PolicyTag::NONE,
            restrict_mask: 0,
            amount_q7: 40,
            floor_q7: 0,
        });
        let _ = tbank.decay_all(2);
        let _ = tbank.recall_and_consume(0x12_34_00_00, FULL_SIG_MASK, 1, 10, 0, 0);

        let mut budget = StepBudget::new(2);
        if let Some(pred) = actual_a.abstract_upward(&mut budget, 2) {
            let _ = hmap.retain_predicted(pred, liminika_liminal::LogicalEpoch::new(step as u32));
        }
        let _ = hmap.tick_decay(2);
        let _ = hmap.probe_actual(&actual_b, &policy.junction_policy);
    }

    assert_eq!(
        guard.snapshot(),
        (0, 0),
        "Lv.1 -> Lv.2 pipeline allocated on heap"
    );
}

#[cfg(not(all(miri, windows)))]
#[test]
fn counting_alloc_positive_control_canary() {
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

#[test]
#[ignore = "manual release latency probe"]
fn release_lv2_core_latency_probe() {
    let (topo, policy, input, lane_vecs) = build_pipeline_fixture();
    let vtopo = ValidatedTopology::try_new(topo).expect("fixture topology must be valid");
    let mut kstate = KernelState::new(8_192, 0);
    let mut vkstate = KernelState::new(8_192, 0);

    let iters: u64 = 500_000;
    let mut sink: i64 = 0;

    // 1. Standalone 64B Q0.7 headroom scaler.
    let sample_vec = lane_vecs[0];
    let t_scale = Instant::now();
    for _ in 0..iters {
        let out = scale_vector_64_q7(std::hint::black_box(&sample_vec), std::hint::black_box(96));
        sink = sink.wrapping_add(i64::from(out.q15[0]));
    }
    let scale_ns = (t_scale.elapsed().as_nanos() as f64) / (iters as f64);

    // 1B. Standalone single-lane scale_authorized (64B headroom scaler).
    let ref_dec = step_kernel(&topo, &policy, &mut kstate, &input);
    let ref_clearance = ref_dec
        .action_clearance()
        .expect("fixture must mint Action clearance");
    let t_auth = Instant::now();
    for _ in 0..iters {
        if let Some(v) = scale_authorized(
            std::hint::black_box(ref_clearance),
            std::hint::black_box(&ref_dec),
            std::hint::black_box(&lane_vecs),
        ) {
            sink = sink.wrapping_add(i64::from(v.q15[0]));
        }
    }
    let auth_ns = (t_auth.elapsed().as_nanos() as f64) / (iters as f64);

    // 2. End-to-end step_kernel (dynamic) -> scale_authorized.
    let t_e2e = Instant::now();
    for _ in 0..iters {
        let dec = step_kernel(
            std::hint::black_box(&topo),
            std::hint::black_box(&policy),
            &mut kstate,
            std::hint::black_box(&input),
        );
        if let Some(clearance) = dec.action_clearance()
            && let Some(v) = scale_authorized(clearance, &dec, std::hint::black_box(&lane_vecs))
        {
            sink = sink.wrapping_add(i64::from(v.q15[0]));
        }
    }
    let e2e_ns = (t_e2e.elapsed().as_nanos() as f64) / (iters as f64);

    // 2B. End-to-end step_kernel_validated (dynamic) -> scale_authorized.
    let t_ve2e = Instant::now();
    for _ in 0..iters {
        let dec = step_kernel_validated(
            std::hint::black_box(vtopo.as_ref()),
            std::hint::black_box(&policy),
            &mut vkstate,
            std::hint::black_box(&input),
        );
        if let Some(clearance) = dec.action_clearance()
            && let Some(v) = scale_authorized(clearance, &dec, std::hint::black_box(&lane_vecs))
        {
            sink = sink.wrapping_add(i64::from(v.q15[0]));
        }
    }
    let ve2e_ns = (t_ve2e.elapsed().as_nanos() as f64) / (iters as f64);

    // 3. Three fixed-capacity state banks step (BoundBank<3> + TraceBank<8> + PendingMap<8>).
    let mut bbank = BoundBank::new(
        [
            PhysicalBoundSpec::new(24_000, 2_000, 2, 12, 32),
            PhysicalBoundSpec::new(22_000, 1_500, 2, 12, 32),
            PhysicalBoundSpec::new(20_000, 1_000, 2, 10, 32),
        ],
        [8_000, 6_000, 5_000],
    )
    .unwrap();
    let mut tbank: TraceBank<8> = TraceBank::empty();
    let mut hmap: PendingMap<8> = PendingMap::empty();
    let shape = ChannelMaskSpec::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
    let actual_a = ChannelFace::actual(1, shape, PolicyTag::NONE, 0, 80, 0x12_34_56_78).unwrap();
    let actual_b = ChannelFace::actual(2, shape, PolicyTag::NONE, 0, 80, 0x12_34_56_78).unwrap();

    let t_org = Instant::now();
    for step in 0..iters {
        let s = bbank.observe_all(&[10_000, 9_000, 8_000], &[false, false, false]);
        let _ = tbank.deposit(TraceDeposit {
            id: (step as u32) & 7,
            locality_sig: 0x12_34_56_78,
            policy_tag: PolicyTag::NONE,
            restrict_mask: 0,
            amount_q7: 40,
            floor_q7: 0,
        });
        let _ = tbank.decay_all(2);
        let _ = tbank.recall_and_consume(0x12_34_00_00, FULL_SIG_MASK, 1, 10, 0, 0);
        let mut budget = StepBudget::new(2);
        if let Some(pred) = actual_a.abstract_upward(&mut budget, 2) {
            let _ = hmap.retain_predicted(pred, liminika_liminal::LogicalEpoch::new(step as u32));
        }
        let _ = hmap.tick_decay(2);
        if let Some(hit) = hmap.probe_actual(&actual_b, &policy.junction_policy) {
            sink = sink.wrapping_add(i64::from(hit.remaining_energy_q7));
        }
        sink = sink.wrapping_add(i64::from(s.min_headroom_q7));
    }
    let org_ns = (t_org.elapsed().as_nanos() as f64) / (iters as f64);

    let target_tag = if cfg!(all(target_arch = "x86_64", target_feature = "avx2")) {
        "safe+avx2_autovec"
    } else {
        "safe+sse2"
    };
    std::hint::black_box(sink);
    println!(
        "LV2_RELEASE_LATENCY ({target_tag}): scale_vector_64_q7={scale_ns:.2} ns, \
         scale_authorized_64={auth_ns:.2} ns, kernel_to_scale={e2e_ns:.2} ns, \
         validated_kernel_to_scale={ve2e_ns:.2} ns, \
         three_state_banks_step={org_ns:.2} ns (iters={iters})"
    );
}
