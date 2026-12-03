// name: src/kernel/tests/zero_alloc.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strict zero-heap-allocation proof (`C_alloc == 0`) for single-path [`step_kernel`] and
//! companion release latency probe (run with `--release -- --ignored --nocapture`).

#[cfg(not(all(miri, windows)))]
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use liminika_kernel::{
    ContactLens, KernelInput, KernelMode, KernelPolicy, KernelState, LANE_FLAG_BYPASS_OK,
    LENS_FLAG_EXTERIOR_AS_PREDICTED, LENS_FLAG_STAMP_RESIDUAL, LaneSpec, PORT_ROLE_ANCHOR,
    PORT_ROLE_HYPOTHESIS, PhysicalBoundSpec, PortSpec, ResonancePolicy, SeamPolicy, SpaceTopology,
    TOPOLOGY_FLAG_ALLOW_BYPASS, step_kernel,
};
use liminika_liminal::{
    Lacuna, POLICY_TAG_PINNED_GUARD, POLICY_TAG_UNTRUSTED_IN, PolicyTag, RESTRICT_PINNED,
    ScopeFrame, TagClause,
};

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// On Windows Miri, wrapping `std::alloc::System` triggers an upstream Stacked Borrows mismatch
// inside `std::sys::alloc::windows::dealloc` for over-aligned test harness allocations. On all
// native targets and Linux Miri, `CountingAlloc` enforces strict zero-allocation directly.
#[cfg(not(all(miri, windows)))]
struct CountingAlloc;

#[cfg(not(all(miri, windows)))]
#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[cfg(not(all(miri, windows)))]
// SAFETY: Delegates allocation and deallocation directly to `std::alloc::System` while
// atomically counting allocation calls.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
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
        0,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0, PORT_ROLE_ANCHOR);
    topo.ports[2] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        0,
        PORT_ROLE_HYPOTHESIS,
    );
    topo.ports[3] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        0,
        PORT_ROLE_HYPOTHESIS,
    );
    topo.recompute_masks();
    topo.tag_clauses[0] = TagClause::LETHAL_TRIFECTA;
    topo.lane_count = 3;
    topo.lanes[0] = LaneSpec::new(0b0011, 0b0001, 80, LANE_FLAG_BYPASS_OK);
    topo.lanes[1] = LaneSpec::new(0b0101, 0b0001, 60, 0);
    topo.lanes[2] = LaneSpec::new(0b1010, 0b0010, 50, 0);

    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
        resonance: ResonancePolicy::new(KernelMode::Echo, 2, 16, 0),
        contact_lens: ContactLens::open(
            0x12_34_56_78,
            LENS_FLAG_STAMP_RESIDUAL | LENS_FLAG_EXTERIOR_AS_PREDICTED,
        ),
        seam_policy: SeamPolicy::with_trifecta(),
        step_budget_limit: 4,
        max_k: 3,
    };
    (topo, policy)
}

#[test]
fn scenario_d_step_kernel_performs_strictly_zero_heap_allocations() {
    let (topo, policy) = build_fixture();
    let mut state = KernelState::new(8_192, 0);

    let mut calm_in = KernelInput::empty();
    calm_in.scope = ScopeFrame::new(1, 0b0011, 0b0011, 0);
    calm_in.load_sample_q15 = 8_192;
    calm_in.observations[0].lacuna_code = Lacuna::SelfRef.code();
    calm_in.observations[0].confidence_q7 = 100;
    calm_in.observations[0].locality_sig = 0x12_34_56_78;

    let mut dynamic_in = calm_in;
    dynamic_in.scope = ScopeFrame::new(1, 0b1111, 0b1111, 0);
    dynamic_in.observations[1].lacuna_code = Lacuna::SelfRef.code();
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

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    for _ in 0..iters {
        let d_calm = step_kernel(&topo, &policy, &mut state, &calm_in);
        assert!(d_calm.pulse.validate_invariants());
    }
    let calm_allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(calm_allocs, 0, "calm step_kernel allocated on heap");

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    for _ in 0..iters {
        let d_dyn = step_kernel(&topo, &policy, &mut state, &dynamic_in);
        assert!(!d_dyn.early_calm_return);
        assert!(d_dyn.seams.link_count > 0);
        assert!(d_dyn.pulse.validate_invariants());
    }
    let dyn_allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(dyn_allocs, 0, "dynamic step_kernel allocated on heap");
}

#[test]
#[ignore = "manual release latency probe"]
fn release_single_path_latency_probe() {
    let (topo, policy) = build_fixture();
    let strict_policy = KernelPolicy {
        resonance: ResonancePolicy::new(KernelMode::Strict, 2, 16, 0),
        ..policy
    };
    let mut calm_state = KernelState::new(8_192, 0);
    let mut dyn_state = KernelState::new(8_192, 0);

    let mut calm_in = KernelInput::empty();
    calm_in.scope = ScopeFrame::new(1, 0b0011, 0b0011, 0);
    calm_in.load_sample_q15 = 8_192;
    calm_in.observations[0].lacuna_code = Lacuna::SelfRef.code();
    calm_in.observations[0].confidence_q7 = 100;
    calm_in.observations[0].locality_sig = 0x12_34_56_78;

    let mut dyn_in = calm_in;
    dyn_in.scope = ScopeFrame::new(1, 0b1111, 0b1111, 0);
    dyn_in.observations[1].lacuna_code = Lacuna::SelfRef.code();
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

    let iters: u64 = 1_000_000;
    let mut sink: u64 = 0;

    let t0 = Instant::now();
    for _ in 0..iters {
        let d = step_kernel(
            std::hint::black_box(&topo),
            std::hint::black_box(&strict_policy),
            &mut calm_state,
            std::hint::black_box(&calm_in),
        );
        sink = sink.wrapping_add(u64::from(d.pulse.selected_port_mask));
    }
    let calm_ns = (t0.elapsed().as_nanos() as f64) / (iters as f64);

    let t1 = Instant::now();
    for _ in 0..iters {
        let d = step_kernel(
            std::hint::black_box(&topo),
            std::hint::black_box(&policy),
            &mut dyn_state,
            std::hint::black_box(&dyn_in),
        );
        sink = sink.wrapping_add(u64::from(d.seams.link_count));
    }
    let dyn_ns = (t1.elapsed().as_nanos() as f64) / (iters as f64);

    std::hint::black_box(sink);
    println!(
        "RELEASE_LATENCY_PROBE: calm_early_return={calm_ns:.2} ns/step, \
         dynamic_imprint_seam_ensemble={dyn_ns:.2} ns/step (iters={iters})"
    );
}
