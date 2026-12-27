// name: substrate/abstraction/kernel/tests/zero_alloc.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strict zero-heap-allocation proof (`C_alloc == 0`) for single-path [`step_kernel`] using a
//! thread-local RAII counting guard (immune to parallel `libtest` harness threads), plus a
//! reproducible release latency probe (run with `--release -- --ignored --nocapture`).

#[cfg(not(all(miri, windows)))]
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_TEMPORAL, PhysicalBoundSpec,
    PortSpec, ResidualPolicy, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS, ValidatedTopology,
    step_kernel, step_kernel_validated,
};
use liminika_liminal::{
    Lacuna, POLICY_TAG_PINNED_GUARD, POLICY_TAG_UNTRUSTED_IN, PolicyTag, RESTRICT_PINNED,
    ScopeFrame, ScopeMasks, TagClause,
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
// inside `std::sys::alloc::windows::dealloc` for over-aligned test harness allocations. On all
// native targets and Linux Miri, `CountingAlloc` enforces strict per-thread zero allocation.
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

fn build_fixture() -> (SpaceTopology, KernelPolicy) {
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
        contact_lens: ContactLens::open(0x12_34_56_78, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 4,
    };
    (topo, policy)
}

#[test]
fn scenario_d_step_kernel_performs_strictly_zero_heap_allocations() {
    let (topo, policy) = build_fixture();
    let mut state = KernelState::new(8_192, 0);

    let mut nominal_in = KernelInput::empty();
    nominal_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 1,
        read: 0b0011,
        write: 0b0011,
    });
    nominal_in.load_sample_q15 = 8_192;
    nominal_in.observations[0].lacuna_code = Lacuna::Interior.code();
    nominal_in.observations[0].confidence_q7 = 100;
    nominal_in.observations[0].locality_sig = 0x12_34_56_78;

    let mut dynamic_in = nominal_in;
    dynamic_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 1,
        read: 0b1111,
        write: 0b1111,
    });
    dynamic_in.observations[1].lacuna_code = Lacuna::Interior.code();
    dynamic_in.observations[1].confidence_q7 = 96;
    dynamic_in.observations[1].locality_sig = 0x12_34_56_78;
    dynamic_in.observations[2].lacuna_code = Lacuna::Exterior.code();
    dynamic_in.observations[2].confidence_q7 = 80;
    dynamic_in.observations[2].conflict_q7 = 48;
    dynamic_in.observations[2].locality_sig = 0x12_34_00_00;
    dynamic_in.observations[3].lacuna_code = Lacuna::Exterior.code();
    dynamic_in.observations[3].confidence_q7 = 76;
    dynamic_in.observations[3].deficit_q7 = 32;
    dynamic_in.observations[3].locality_sig = 0x12_34_56_00;

    let iters = if cfg!(miri) { 4 } else { 256 };

    {
        let guard = AllocGuard::start();
        for _ in 0..iters {
            let d_nom = step_kernel(&topo, &policy, &mut state, &nominal_in);
            assert!(d_nom.pulse.validate_invariants());
        }
        assert_eq!(
            guard.snapshot(),
            (0, 0),
            "nominal step_kernel allocated on heap"
        );
    }

    {
        let guard = AllocGuard::start();
        for _ in 0..iters {
            let d_dyn = step_kernel(&topo, &policy, &mut state, &dynamic_in);
            assert!(!d_dyn.early_nominal_return);
            assert!(d_dyn.junctions.link_count > 0);
            assert!(d_dyn.pulse.validate_invariants());
        }
        assert_eq!(
            guard.snapshot(),
            (0, 0),
            "dynamic step_kernel allocated on heap"
        );
    }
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

#[test]
#[ignore = "manual release latency probe"]
fn release_single_path_latency_probe() {
    let (topo, policy) = build_fixture();
    let strict_policy = KernelPolicy {
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
        ..policy
    };
    let mut nominal_state = KernelState::new(8_192, 0);
    let mut dyn_state = KernelState::new(8_192, 0);

    let mut nominal_in = KernelInput::empty();
    nominal_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 1,
        read: 0b0011,
        write: 0b0011,
    });
    nominal_in.load_sample_q15 = 8_192;
    nominal_in.observations[0].lacuna_code = Lacuna::Interior.code();
    nominal_in.observations[0].confidence_q7 = 100;
    nominal_in.observations[0].locality_sig = 0x12_34_56_78;

    let mut dyn_in = nominal_in;
    dyn_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 1,
        read: 0b1111,
        write: 0b1111,
    });
    dyn_in.observations[1].lacuna_code = Lacuna::Interior.code();
    dyn_in.observations[1].confidence_q7 = 96;
    dyn_in.observations[1].locality_sig = 0x12_34_56_78;
    dyn_in.observations[2].lacuna_code = Lacuna::Exterior.code();
    dyn_in.observations[2].confidence_q7 = 80;
    dyn_in.observations[2].conflict_q7 = 48;
    dyn_in.observations[2].locality_sig = 0x12_34_00_00;
    dyn_in.observations[3].lacuna_code = Lacuna::Exterior.code();
    dyn_in.observations[3].confidence_q7 = 76;
    dyn_in.observations[3].deficit_q7 = 32;
    dyn_in.observations[3].locality_sig = 0x12_34_56_00;

    let warmup_iters: u64 = 10_000;
    let iters: u64 = 1_000_000;
    let mut sink: u64 = 0;

    // 0-alloc internal warmup before timing to reduce cold-process / branch-predictor jitter.
    {
        let mut warm_nom = KernelState::new(8_192, 0);
        let mut warm_dyn = KernelState::new(8_192, 0);
        for _ in 0..warmup_iters {
            let d0 = step_kernel(
                std::hint::black_box(&topo),
                std::hint::black_box(&strict_policy),
                &mut warm_nom,
                std::hint::black_box(&nominal_in),
            );
            let d1 = step_kernel(
                std::hint::black_box(&topo),
                std::hint::black_box(&policy),
                &mut warm_dyn,
                std::hint::black_box(&dyn_in),
            );
            sink = sink
                .wrapping_add(u64::from(d0.pulse.selected_port_mask))
                .wrapping_add(u64::from(d1.junctions.link_count));
        }
    }

    let t0 = Instant::now();
    for _ in 0..iters {
        let d = step_kernel(
            std::hint::black_box(&topo),
            std::hint::black_box(&strict_policy),
            &mut nominal_state,
            std::hint::black_box(&nominal_in),
        );
        sink = sink.wrapping_add(u64::from(d.pulse.selected_port_mask));
    }
    let nominal_ns = (t0.elapsed().as_nanos() as f64) / (iters as f64);

    let t1 = Instant::now();
    for _ in 0..iters {
        let d = step_kernel(
            std::hint::black_box(&topo),
            std::hint::black_box(&policy),
            &mut dyn_state,
            std::hint::black_box(&dyn_in),
        );
        sink = sink.wrapping_add(u64::from(d.junctions.link_count));
    }
    let dyn_ns = (t1.elapsed().as_nanos() as f64) / (iters as f64);

    let vtopo = ValidatedTopology::try_new(topo).expect("fixture topology must be valid");
    let mut vnominal_state = KernelState::new(8_192, 0);
    let mut vdyn_state = KernelState::new(8_192, 0);

    let t2 = Instant::now();
    for _ in 0..iters {
        let d = step_kernel_validated(
            std::hint::black_box(vtopo.as_ref()),
            std::hint::black_box(&strict_policy),
            &mut vnominal_state,
            std::hint::black_box(&nominal_in),
        );
        sink = sink.wrapping_add(u64::from(d.pulse.selected_port_mask));
    }
    let vnominal_ns = (t2.elapsed().as_nanos() as f64) / (iters as f64);

    let t3 = Instant::now();
    for _ in 0..iters {
        let d = step_kernel_validated(
            std::hint::black_box(vtopo.as_ref()),
            std::hint::black_box(&policy),
            &mut vdyn_state,
            std::hint::black_box(&dyn_in),
        );
        sink = sink.wrapping_add(u64::from(d.junctions.link_count));
    }
    let vdyn_ns = (t3.elapsed().as_nanos() as f64) / (iters as f64);

    std::hint::black_box(sink);
    println!(
        "RELEASE_LATENCY_PROBE: nominal_early_return={nominal_ns:.2} ns/step, \
         dynamic_step={dyn_ns:.2} ns/step, validated_nominal={vnominal_ns:.2} ns/step, \
         validated_dynamic={vdyn_ns:.2} ns/step (iters={iters})"
    );
}
