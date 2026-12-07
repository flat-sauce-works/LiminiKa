// name: crates/ffi/tests/zero_alloc.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strict zero-heap-allocation proof (`C_alloc == 0`, `alloc_bytes == 0`) across ALL 14 C-ABI
//! `extern "C"` exports on both happy paths and fail-closed adversarial error paths, using a
//! `const`-initialized thread-local RAII guard (safe under parallel `libtest` execution).

#[cfg(not(all(miri, windows)))]
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::mem::size_of;
use std::ptr;

use liminika_core::{
    BoundSummary, CONTAINER_FLAG_IMMUTABLE, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE,
    CONTAINER_FLAG_SNAPSHOT, ComposedVector64, SECTION_KIND_BLAKE3_DIGEST,
    SECTION_KIND_KERNEL_STATE, SECTION_KIND_TRACE_BANK, SLOT_COUNT, VECTOR_LEN,
};
use liminika_ffi::*;
use liminika_kernel::{
    ContactLens, FULL_SIG_MASK, KERNEL_MODE_STRICT, KernelState, LANE_FLAG_BYPASS_OK, LaneSpec,
    MIN_OVERLAP_BITS, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec, SEAM_POLARITY_ACTUAL,
    SEAM_POLARITY_PREDICTED, SeamPolicy, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{
    BoundaryPulse, LACUNA_CODE_INTERIOR, POLICY_TAG_PINNED_GUARD, POLICY_TAG_UNTRUSTED_IN,
    PolicyTag, PortObservation, RESTRICT_EPHEMERAL, RESTRICT_PINNED, ScopeFrame, TagClause,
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

#[test]
fn all_14_c_abi_exports_allocate_zero_bytes_on_happy_and_error_paths() {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 2;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    let policy = LmnkKernelPolicy {
        struct_size: size_of::<LmnkKernelPolicy>() as u32,
        bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
        resonance: LmnkResonancePolicy {
            mode: KERNEL_MODE_STRICT,
            decay_shift: 2,
            emit_cost_q7: 16,
            floor_q7: 0,
        },
        contact_lens: ContactLens::open(0, 0),
        seam_policy: SeamPolicy::with_egress_triad(),
        step_budget_limit: 4,
        max_k: 4,
        reserved: [0; 2],
    };

    let mut obs = [PortObservation::unobserved(); 16];
    obs[0].lacuna_code = LACUNA_CODE_INTERIOR;
    obs[0].confidence_q7 = 100;
    let step_params = LmnkKernelStepParams {
        struct_size: size_of::<LmnkKernelStepParams>() as u32,
        scope: ScopeFrame::new(0b01, 0b01, 0b10, 0),
        observations: obs,
        load_sample_q15: 8_192,
        external_fault: 0,
        reserved: 0,
        lane_scores_q7: [0; 8],
    };

    let mut info = LmnkAbiInfo {
        struct_size: size_of::<LmnkAbiInfo>() as u32,
        ..Default::default()
    };
    let mut state = KernelState::default();
    let mut pulse = BoundaryPulse::zeroed();
    let mut decision = LmnkKernelStepDecision {
        struct_size: size_of::<LmnkKernelStepDecision>() as u32,
        ..Default::default()
    };

    let slots = [12i8; SLOT_COUNT * VECTOR_LEN];
    let compose_params = LmnkComposeSlotsParams {
        struct_size: size_of::<LmnkComposeSlotsParams>() as u32,
        weights_q7: [64; SLOT_COUNT],
        source_mask: 0x000F,
        pull_mask: 0x000F,
        reject_mask: 0,
        slot_count: 4,
        global_scale_q7: 128,
        reserved: [0; 4],
    };
    let mut composed = ComposedVector64::zeroed();

    let mut tbank = LmnkTraceBank::default();
    let mut tp = LmnkTraceBankStepParams {
        struct_size: size_of::<LmnkTraceBankStepParams>() as u32,
        op: LMNK_TRACE_OP_INIT,
        ..Default::default()
    };
    let mut tr = LmnkTraceBankStepResult {
        struct_size: size_of::<LmnkTraceBankStepResult>() as u32,
        ..Default::default()
    };

    let mut bbank = LmnkBoundBank {
        axis_count: 0,
        reserved: [0; 3],
        specs: [PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40); LMNK_BOUND_BANK_MAX_AXES],
        bounds: [liminika_kernel::ResourceBound::default(); LMNK_BOUND_BANK_MAX_AXES],
    };
    let mut bp = LmnkBoundBankObserveParams {
        struct_size: size_of::<LmnkBoundBankObserveParams>() as u32,
        op: LMNK_BOUND_OP_INIT,
        axis_count: 2,
        reserved: [0; 3],
        specs: [PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40); LMNK_BOUND_BANK_MAX_AXES],
        samples_q15: [8_000; LMNK_BOUND_BANK_MAX_AXES],
        fault_mask: 0,
        reserved_tail: [0; 3],
    };
    let mut bsum = BoundSummary::default();

    let mut hmap = LmnkHorizonMap::default();
    let shape = liminika_kernel::CutShape::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
    let mut hp = LmnkHorizonMapStepParams {
        struct_size: size_of::<LmnkHorizonMapStepParams>() as u32,
        op: LMNK_HORIZON_OP_INIT,
        epoch_id: 1,
        face: liminika_kernel::CutFaceRaw {
            channel_id: 1,
            polarity: SEAM_POLARITY_PREDICTED,
            depth: 1,
            shape,
            policy_tag: PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
            restrict_mask: RESTRICT_EPHEMERAL,
            energy_q7: 40,
            temporal_kind: 0,
            source_sig: 0xAA_BB_CC_DD,
        },
        seam_policy: SeamPolicy::with_egress_triad(),
        decay_shift: 2,
        reserved: [0; 3],
    };
    let mut hr = LmnkHorizonMapStepResult {
        struct_size: size_of::<LmnkHorizonMapStepResult>() as u32,
        ..Default::default()
    };

    let p_state = [1u8; 20];
    let p_b3 = [2u8; 32];
    let sec_inputs = [
        LmnkSectionInput {
            payload: p_state.as_ptr(),
            payload_len: p_state.len(),
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            reserved: 0,
        },
        LmnkSectionInput {
            payload: p_b3.as_ptr(),
            payload_len: p_b3.len(),
            kind: SECTION_KIND_BLAKE3_DIGEST,
            flags: 0,
            reserved: 0,
        },
    ];
    let mut wp = LmnkContainerWriteParams {
        struct_size: size_of::<LmnkContainerWriteParams>() as u32,
        container_flags: CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_IMMUTABLE,
        topology_crc32: 0x1234_5678,
        reserved: 0,
        timestamp_epoch_sec: 1_700_000_000,
    };
    let mut cbuf = [0u8; 512];
    let mut written = 0usize;
    let mut vrep = LmnkContainerVerifyReport {
        struct_size: size_of::<LmnkContainerVerifyReport>() as u32,
        ..Default::default()
    };
    let mut sview = LmnkContainerSectionView {
        struct_size: size_of::<LmnkContainerSectionView>() as u32,
        kind: 0,
        flags: 0,
        offset: 0,
        length: 0,
        payload_crc32: 0,
        reserved: 0,
        payload_ptr: ptr::null(),
        payload_len: 0,
    };
    let mut unalign_backing = [0u64; 16];
    let unaligned_info = unalign_backing
        .as_mut_ptr()
        .cast::<u8>()
        .wrapping_add(1)
        .cast::<LmnkAbiInfo>();

    let guard = AllocGuard::start();
    // Happy paths across all 14 exports.
    let v_hex = lmnk_abi_version_hex();
    let v_str = lmnk_abi_version_string();
    let s_str = lmnk_status_to_string(LMNK_OK);
    // SAFETY: All pointers are valid, aligned, and initialized above.
    let s_info = unsafe { lmnk_abi_info(&mut info) };
    // SAFETY: Valid aligned topology.
    let s_topo = unsafe { lmnk_topology_validate(&topo) };
    // SAFETY: Valid aligned kernel state.
    let s_init = unsafe { lmnk_kernel_state_init(8_192, 0, &mut state) };
    // SAFETY: Valid aligned kernel step arguments.
    let s_step = unsafe {
        lmnk_kernel_step(
            &topo,
            &policy,
            &mut state,
            &step_params,
            &mut pulse,
            &mut decision,
        )
    };
    // SAFETY: Valid aligned composer arguments.
    let s_comp = unsafe {
        lmnk_compose_signed_slots_16x64(slots.as_ptr(), slots.len(), &compose_params, &mut composed)
    };
    // SAFETY: Valid aligned TraceBank arguments.
    let s_t0 = unsafe { lmnk_trace_bank_step(&mut tbank, &tp, &mut tr) };
    tp.op = LMNK_TRACE_OP_DEPOSIT;
    tp.id = 1;
    tp.locality_sig = 0xAA_BB_CC_DD;
    tp.amount_q7 = 40;
    // SAFETY: Valid aligned TraceBank arguments.
    let s_t1 = unsafe { lmnk_trace_bank_step(&mut tbank, &tp, &mut tr) };
    tp.op = LMNK_TRACE_OP_RECALL;
    tp.sig_band_mask = FULL_SIG_MASK;
    tp.threshold_q7 = 1;
    tp.emit_cost_q7 = 10;
    // SAFETY: Valid aligned TraceBank arguments.
    let s_t2 = unsafe { lmnk_trace_bank_step(&mut tbank, &tp, &mut tr) };
    tp.op = LMNK_TRACE_OP_EVAPORATE;
    tp.decay_shift = 2;
    // SAFETY: Valid aligned TraceBank arguments.
    let s_t3 = unsafe { lmnk_trace_bank_step(&mut tbank, &tp, &mut tr) };

    // SAFETY: Valid aligned BoundBank arguments.
    let s_b0 = unsafe { lmnk_bound_bank_observe(&mut bbank, &bp, &mut bsum) };
    bp.op = LMNK_BOUND_OP_OBSERVE;
    // SAFETY: Valid aligned BoundBank arguments.
    let s_b1 = unsafe { lmnk_bound_bank_observe(&mut bbank, &bp, &mut bsum) };

    // SAFETY: Valid aligned HorizonMap arguments.
    let s_h0 = unsafe { lmnk_horizon_map_step(&mut hmap, &hp, &mut hr) };
    hp.op = LMNK_HORIZON_OP_RETAIN;
    // SAFETY: Valid aligned HorizonMap arguments.
    let s_h1 = unsafe { lmnk_horizon_map_step(&mut hmap, &hp, &mut hr) };
    hp.op = LMNK_HORIZON_OP_DECAY;
    // SAFETY: Valid aligned HorizonMap arguments.
    let s_h2 = unsafe { lmnk_horizon_map_step(&mut hmap, &hp, &mut hr) };
    hp.op = LMNK_HORIZON_OP_PROBE;
    hp.face.polarity = SEAM_POLARITY_ACTUAL;
    hp.face.depth = 0;
    hp.face.policy_tag = PolicyTag::new(POLICY_TAG_PINNED_GUARD);
    hp.face.restrict_mask = 0;
    // SAFETY: Valid aligned HorizonMap arguments.
    let s_h3 = unsafe { lmnk_horizon_map_step(&mut hmap, &hp, &mut hr) };

    // SAFETY: Valid aligned container arguments.
    let s_cw = unsafe {
        lmnk_container_write(
            &wp,
            sec_inputs.as_ptr(),
            sec_inputs.len(),
            cbuf.as_mut_ptr(),
            cbuf.len(),
            &mut written,
        )
    };
    // SAFETY: Valid aligned container buffer.
    let s_cv = unsafe { lmnk_container_verify(cbuf.as_ptr(), written, &mut vrep) };
    // SAFETY: Valid aligned container buffer.
    let s_cf = unsafe {
        lmnk_container_find_section(
            cbuf.as_ptr(),
            written,
            SECTION_KIND_BLAKE3_DIGEST,
            &mut sview,
        )
    };

    // Fail-closed error paths (NULL, unaligned, bad struct_size, invalid op, not found, corrupt, local contamination).
    // SAFETY: Testing fail-closed NULL handling.
    let e_null = unsafe { lmnk_abi_info(ptr::null_mut()) };
    // SAFETY: Testing fail-closed alignment handling.
    let e_align = unsafe { lmnk_abi_info(unaligned_info) };
    info.struct_size = 1;
    // SAFETY: Testing fail-closed struct_size handling.
    let e_size = unsafe { lmnk_abi_info(&mut info) };
    tp.op = 999;
    // SAFETY: Testing fail-closed op tag handling.
    let e_op = unsafe { lmnk_trace_bank_step(&mut tbank, &tp, &mut tr) };
    // SAFETY: Testing fail-closed missing section handling.
    let e_nf = unsafe {
        lmnk_container_find_section(cbuf.as_ptr(), written, SECTION_KIND_TRACE_BANK, &mut sview)
    };
    cbuf[128] ^= 0x01;
    // SAFETY: Testing fail-closed CRC32 tamper detection.
    let e_crc = unsafe { lmnk_container_verify(cbuf.as_ptr(), written, &mut vrep) };
    wp.container_flags = CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_PORTABLE_PACKAGE;
    // SAFETY: Testing fail-closed local contamination detection.
    let e_loc = unsafe {
        lmnk_container_write(
            &wp,
            sec_inputs.as_ptr(),
            1,
            cbuf.as_mut_ptr(),
            cbuf.len(),
            &mut written,
        )
    };

    let (calls, bytes) = guard.snapshot();
    drop(guard);

    assert_eq!(v_hex, LMNK_ABI_VERSION_HEX);
    assert!(!v_str.is_null() && !s_str.is_null());
    for st in [
        s_info, s_topo, s_init, s_step, s_comp, s_t0, s_t1, s_t2, s_t3, s_b0, s_b1, s_h0, s_h1,
        s_h2, s_h3, s_cw, s_cv, s_cf,
    ] {
        assert_eq!(st, LMNK_OK);
    }
    assert_eq!(e_null, LMNK_ERR_NULL_POINTER);
    assert_eq!(e_align, LMNK_ERR_ALIGNMENT);
    assert_eq!(e_size, LMNK_ERR_STRUCT_SIZE);
    assert_eq!(e_op, LMNK_ERR_INVALID_ARGUMENT);
    assert_eq!(e_nf, LMNK_ERR_NOT_FOUND);
    assert_eq!(e_crc, LMNK_ERR_CONTAINER_CORRUPTED);
    assert_eq!(e_loc, LMNK_ERR_LOCAL_CONTAMINATION);
    assert_eq!(
        calls, 0,
        "expected 0 heap allocations across all 14 FFI exports"
    );
    assert_eq!(bytes, 0, "expected 0 heap bytes across all 14 FFI exports");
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
