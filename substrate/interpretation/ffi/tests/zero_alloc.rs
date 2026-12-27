// name: substrate/interpretation/ffi/tests/zero_alloc.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strict zero-heap-allocation proof (`C_alloc == 0`, `alloc_bytes == 0`) across ALL 18 C-ABI
//! `extern "C"` exports on both happy paths and fail-closed adversarial error paths, using a
//! `const`-initialized thread-local RAII guard (safe under parallel `libtest` execution).

#[cfg(not(all(miri, windows)))]
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::mem::size_of;
use std::ptr;

use liminika_core::{
    BoundSummary, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE, CONTAINER_FLAG_SNAPSHOT,
    CONTAINER_PROFILE_STATE, SECTION_KIND_CONTENT_HASH, SECTION_KIND_KERNEL_STATE,
    SECTION_KIND_TRACE_BANK,
};
use liminika_ffi::*;
use liminika_kernel::{
    ContactLens, FULL_SIG_MASK, JunctionPolicy, KERNEL_MODE_STRICT, KernelState,
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec, SpaceTopology,
    TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LacunaRuleTable, POLICY_TAG_PINNED_GUARD,
    PolicyTag, PortObservation, RESTRICT_PINNED, SHADOW_BRANCH_FLAG_CONFINED,
    SHADOW_ZONE_PUBLIC_ONLY, ScopeFrame, ScopeMasks, TagClause,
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
fn all_c_abi_exports_allocate_zero_bytes_on_happy_and_error_paths() {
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
        residual: LmnkResidualPolicy {
            mode: KERNEL_MODE_STRICT,
            decay_shift: 2,
            emit_cost_q7: 16,
            floor_q7: 0,
        },
        contact_lens: ContactLens::open(0, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 4,
        reserved: [0; 7],
        reserved_tail: 0,
    };

    let mut obs = [PortObservation::unobserved(); 16];
    obs[0].lacuna_code = LACUNA_CODE_INTERIOR;
    obs[0].confidence_q7 = 100;
    let step_params = LmnkKernelStepParams {
        struct_size: size_of::<LmnkKernelStepParams>() as u32,
        scope: ScopeFrame::from_masks(ScopeMasks {
            focal: 0b01,
            read: 0b01,
            write: 0b10,
        }),
        observations: obs,
        load_sample_q15: 8_192,
        external_fault: 0,
        reserved: 0,
        lane_scores_q7: [0; 8],
        reserved_tail: 0,
    };

    let mut info = LmnkAbiInfo {
        struct_size: size_of::<LmnkAbiInfo>() as u32,
        ..Default::default()
    };
    let mut state = KernelState::default();
    let mut pulse = LmnkBoundaryPulse::zeroed();
    let mut decision = LmnkKernelStepDecision {
        struct_size: size_of::<LmnkKernelStepDecision>() as u32,
        ..Default::default()
    };
    let pub_eval = LmnkPublicEvalParams {
        struct_size: size_of::<LmnkPublicEvalParams>() as u32,
        locality_sig: 0x0102_0304,
        pressure_q15: 4_096,
        load_sample_q15: 4_096,
        raw_lanes4: LACUNA_CODE_INTERIOR,
        policy_tag: 0,
        restrict_mask: 0,
        conflict_q7: 0,
        deficit_q7: 0,
        confidence_q7: 100,
        external_fault: 0,
        active_mask: 0x01,
        reserved: [0; 4],
        reserved_tail: 0,
    };
    let mut pub_pulse = LmnkBoundaryPulse::zeroed();
    let rule_table = LmnkLacunaRuleTable {
        packed: *LacunaRuleTable::lossless_join().as_bytes(),
    };
    let reject_filter = LmnkRejectFilter::default();
    let mut out_table = LmnkLacunaRuleTable::default();
    let mut out_lacuna = 0u8;
    let mut shadow_params = LmnkShadowSelectParams {
        struct_size: size_of::<LmnkShadowSelectParams>() as u32,
        zone_mode: SHADOW_ZONE_PUBLIC_ONLY,
        active_mask: 0x03,
        required_mask: 0x01,
        flags: 0,
        branches: [LmnkShadowBranch::default(); 4],
        reserved_tail: 0,
    };
    shadow_params.branches[0] = LmnkShadowBranch {
        lacuna: LACUNA_CODE_EXTERIOR,
        flags: 0,
        reserved: 0,
        cost: 10,
        branch_tag: 1,
        reserved_tail: 0,
    };
    shadow_params.branches[1] = LmnkShadowBranch {
        lacuna: LACUNA_CODE_INTERIOR,
        flags: 0,
        reserved: 0,
        cost: 20,
        branch_tag: 2,
        reserved_tail: 0,
    };
    let mut shadow_verdict = LmnkShadowVerdict {
        struct_size: size_of::<LmnkShadowVerdict>() as u32,
        ..Default::default()
    };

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

    let zero_spec = PhysicalBoundSpec {
        ceiling_q15: 0,
        floor_q15: 0,
        ema_shift: 0,
        recovery_q7: 0,
        min_headroom_q7: 0,
        reserved: 0,
    };
    let mut bbank = LmnkBoundBank {
        axis_count: 0,
        reserved: [0; 3],
        specs: [zero_spec; LMNK_BOUND_BANK_MAX_AXES],
        bounds: [liminika_kernel::ResourceBound::default(); LMNK_BOUND_BANK_MAX_AXES],
    };
    let mut bp_specs = [zero_spec; LMNK_BOUND_BANK_MAX_AXES];
    bp_specs[0] = PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40);
    bp_specs[1] = PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40);
    let mut bp_samples = [0u16; LMNK_BOUND_BANK_MAX_AXES];
    bp_samples[0] = 8_000;
    bp_samples[1] = 8_000;
    let mut bp = LmnkBoundBankObserveParams {
        struct_size: size_of::<LmnkBoundBankObserveParams>() as u32,
        op: LMNK_BOUND_OP_INIT,
        axis_count: 2,
        reserved: [0; 3],
        specs: bp_specs,
        samples_q15: bp_samples,
        fault_mask: 0,
        reserved_pad: [0; 3],
        reserved_tail: 0,
    };
    let mut bsum = BoundSummary::default();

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
            kind: SECTION_KIND_CONTENT_HASH,
            flags: 0,
            reserved: 0,
        },
    ];
    let mut wp = LmnkContainerWriteParams {
        struct_size: size_of::<LmnkContainerWriteParams>() as u32,
        container_flags: CONTAINER_FLAG_SNAPSHOT,
        topology_crc32: 0x1234_5678,
        profile_kind: CONTAINER_PROFILE_STATE,
        format_minor: 0,
        domain_tag: 1_700_000_000,
        reserved_tail: 0,
    };
    let mut cbuf = [0u8; 512];
    let mut written = 0usize;
    let mut vrep = LmnkContainerVerifyReport {
        struct_size: size_of::<LmnkContainerVerifyReport>() as u32,
        ..Default::default()
    };
    let mut sview = LmnkContainerSectionView {
        struct_size: size_of::<LmnkContainerSectionView>() as u32,
        ..Default::default()
    };
    let mut unalign_backing = [0u64; 16];
    let unaligned_info = unalign_backing
        .as_mut_ptr()
        .cast::<u8>()
        .wrapping_add(1)
        .cast::<LmnkAbiInfo>();

    let mut topo_to_finalize = topo;
    topo_to_finalize.valid_port_mask = 0;
    topo_to_finalize.pinned_port_mask = 0;

    let guard = AllocGuard::start();
    // Happy paths across all 18 exports.
    let v_hex = lmnk_abi_version_hex();
    let v_str = lmnk_abi_version_string();
    let s_str = lmnk_status_to_string(LMNK_OK);
    // SAFETY: All pointers are valid, aligned, and initialized above.
    let s_info = unsafe { lmnk_abi_info(&mut info) };
    // SAFETY: Valid aligned topology finalized in place.
    let s_fin = unsafe { lmnk_topology_finalize(&mut topo_to_finalize) };
    // SAFETY: Valid aligned topology.
    let s_topo = unsafe { lmnk_topology_validate(&topo_to_finalize) };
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
    // SAFETY: Valid aligned public eval arguments.
    let s_pub = unsafe { lmnk_eval_public_default(&pub_eval, &mut pub_pulse) };
    // SAFETY: Valid Lacuna rule-table arguments.
    let s_tv = unsafe { lmnk_lacuna_table_validate(&rule_table) };
    // SAFETY: Valid disjoint Lacuna rule-table eval arguments.
    let s_te =
        unsafe { lmnk_lacuna_table_eval(&rule_table, LACUNA_CODE_INTERIOR, 0x01, &mut out_lacuna) };
    // SAFETY: Valid disjoint Lacuna rule-table reject arguments.
    let s_tr =
        unsafe { lmnk_lacuna_table_apply_reject(&rule_table, &reject_filter, &mut out_table) };
    // SAFETY: Valid disjoint width-4 Shadow arguments.
    let s_sh = unsafe { lmnk_shadow_select_best(&shadow_params, &mut shadow_verdict) };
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
    tp.op = LMNK_TRACE_OP_DECAY;
    tp.decay_shift = 2;
    // SAFETY: Valid aligned TraceBank arguments.
    let s_t3 = unsafe { lmnk_trace_bank_step(&mut tbank, &tp, &mut tr) };

    // SAFETY: Valid aligned BoundBank arguments.
    let s_b0 = unsafe { lmnk_bound_bank_observe(&mut bbank, &bp, &mut bsum) };
    bp.op = LMNK_BOUND_OP_OBSERVE;
    // SAFETY: Valid aligned BoundBank arguments.
    let s_b1 = unsafe { lmnk_bound_bank_observe(&mut bbank, &bp, &mut bsum) };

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
            SECTION_KIND_CONTENT_HASH,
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
    // SAFETY: Testing fail-closed NULL on `0x0000_0B00` exports.
    let e_pub = unsafe { lmnk_eval_public_default(ptr::null(), &mut pub_pulse) };
    // SAFETY: Testing fail-closed inactive-lane rejection.
    let e_te = unsafe {
        lmnk_lacuna_table_eval(
            &rule_table,
            LACUNA_CODE_INTERIOR << 2,
            0x01,
            &mut out_lacuna,
        )
    };
    // SAFETY: Testing fail-closed NULL on `lmnk_topology_finalize`.
    let e_fin = unsafe { lmnk_topology_finalize(ptr::null_mut()) };
    shadow_params.branches[0].flags = SHADOW_BRANCH_FLAG_CONFINED;
    // SAFETY: Testing fail-closed public zone violation on `lmnk_shadow_select_best`.
    let e_sh = unsafe { lmnk_shadow_select_best(&shadow_params, &mut shadow_verdict) };

    let (calls, bytes) = guard.snapshot();
    drop(guard);

    assert_eq!(v_hex, LMNK_ABI_VERSION_HEX);
    assert!(!v_str.is_null() && !s_str.is_null());
    for st in [
        s_info, s_fin, s_topo, s_init, s_step, s_pub, s_tv, s_te, s_tr, s_sh, s_t0, s_t1, s_t2,
        s_t3, s_b0, s_b1, s_cw, s_cv, s_cf,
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
    assert_eq!(e_pub, LMNK_ERR_NULL_POINTER);
    assert_eq!(e_te, LMNK_ERR_INVALID_ARGUMENT);
    assert_eq!(e_fin, LMNK_ERR_NULL_POINTER);
    assert_eq!(e_sh, LMNK_ERR_LOCAL_CONTAMINATION);
    assert_eq!(
        calls, 0,
        "expected 0 heap allocations across all 18 FFI exports"
    );
    assert_eq!(bytes, 0, "expected 0 heap bytes across all 18 FFI exports");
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
