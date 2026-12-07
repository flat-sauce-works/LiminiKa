// name: crates/ffi/tests/ffi_error_matrix.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exhaustive fail-closed error-path matrix covering all 14 `0x0000_0800` C-ABI exports under
//! Strict Provenance Miri (`-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance`):
//! - Individual `NULL` rejection on every required pointer + optional `decision_out == NULL` pass
//! - Provenance-preserving `+1` / sub-aligned raw byte-buffer misalignment (`LMNK_ERR_ALIGNMENT`)
//! - Aligned partial byte-range overlap across every mutable/input pair (`ranges_overlap`)
//! - `struct_size` rejection (`0`, `size - 1`, `size + 1`) across all 13 versioned POD structs
//! - Non-zero `reserved` bytes, unknown flags, invalid discriminants, and zero-length buffers.

use core::ffi::CStr;
use core::mem::{align_of, size_of};
use core::ptr;

use liminika_core::{
    Aligned64, BoundSummary, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE,
    CONTAINER_FLAG_SNAPSHOT, ComposedVector64, SECTION_KIND_KERNEL_STATE, SLOT_COUNT, VECTOR_LEN,
};
use liminika_ffi::*;
use liminika_kernel::{
    ContactLens, CutFaceRaw, CutShape, KERNEL_MODE_STRICT, KernelState, LANE_FLAG_BYPASS_OK,
    LaneSpec, MIN_OVERLAP_BITS, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec,
    SEAM_POLARITY_ACTUAL, SEAM_POLARITY_PREDICTED, SeamPolicy, SpaceTopology,
    TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{
    BoundaryPulse, CLEARANCE_CODE_OBSERVED, LACUNA_CODE_INTERIOR, POLICY_TAG_EGRESS_SINK,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, PolicyTag, PortObservation,
    RESTRICT_LOCAL_ONLY, RESTRICT_PINNED, ScopeFrame, TagClause,
};

fn build_valid_topology() -> SpaceTopology {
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
    topo
}

fn build_valid_policy() -> LmnkKernelPolicy {
    LmnkKernelPolicy {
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
    }
}

fn build_valid_step_params() -> LmnkKernelStepParams {
    let mut obs = [PortObservation::unobserved(); 16];
    obs[0].lacuna_code = LACUNA_CODE_INTERIOR;
    obs[0].confidence_q7 = 100;
    LmnkKernelStepParams {
        struct_size: size_of::<LmnkKernelStepParams>() as u32,
        scope: ScopeFrame::new(0b01, 0b01, 0b10, 0),
        observations: obs,
        load_sample_q15: 8_192,
        external_fault: 0,
        reserved: 0,
        lane_scores_q7: [0; 8],
    }
}

fn bad_sizes<T>() -> [u32; 3] {
    let sz = size_of::<T>() as u32;
    [0, sz - 1, sz + 1]
}

#[test]
fn category1_handshake_and_abi_info_error_matrix() {
    assert_eq!(lmnk_abi_version_hex(), LMNK_ABI_VERSION_HEX);
    // SAFETY: Static NUL-terminated ASCII version string.
    let ver = unsafe { CStr::from_ptr(lmnk_abi_version_string()) };
    assert_eq!(ver.to_str().unwrap(), "0.8.0");

    for unknown in [1, -2, -999, i32::MIN, i32::MAX] {
        // SAFETY: `lmnk_status_to_string` always returns a static NUL-terminated string.
        let s = unsafe { CStr::from_ptr(lmnk_status_to_string(unknown)) };
        assert_eq!(s.to_str().unwrap(), "LMNK_ERR_UNKNOWN");
    }

    // NULL
    assert_eq!(
        // SAFETY: Testing fail-closed NULL rejection.
        unsafe { lmnk_abi_info(ptr::null_mut()) },
        LMNK_ERR_NULL_POINTER
    );

    // Misaligned (+1 on an 8B-aligned backing buffer, preserving provenance).
    let mut backing = Aligned64([0u8; 128]);
    // SAFETY: Offset `1` stays strictly inside `backing.0`.
    let mis = unsafe { backing.0.as_mut_ptr().add(1).cast::<LmnkAbiInfo>() };
    // SAFETY: Testing fail-closed alignment check before any dereference.
    assert_eq!(unsafe { lmnk_abi_info(mis) }, LMNK_ERR_ALIGNMENT);

    // struct_size mismatch (0, size - 1, size + 1).
    for bad in bad_sizes::<LmnkAbiInfo>() {
        let mut info = LmnkAbiInfo {
            struct_size: bad,
            ..Default::default()
        };
        // SAFETY: Valid aligned storage with mismatched `struct_size`.
        assert_eq!(unsafe { lmnk_abi_info(&mut info) }, LMNK_ERR_STRUCT_SIZE);
    }
}

#[test]
fn category2_topology_init_and_kernel_step_error_matrix() {
    let topo = build_valid_topology();
    let policy = build_valid_policy();
    let mut state = KernelState::new(8_192, 0);
    let params = build_valid_step_params();
    let mut pulse = BoundaryPulse::zeroed();
    let mut decision = LmnkKernelStepDecision {
        struct_size: size_of::<LmnkKernelStepDecision>() as u32,
        ..Default::default()
    };

    // 1. lmnk_topology_validate: NULL, +1 misaligned (align 2), invalid topology.
    assert_eq!(
        // SAFETY: Testing NULL rejection.
        unsafe { lmnk_topology_validate(ptr::null()) },
        LMNK_ERR_NULL_POINTER
    );
    let topo_buf = Aligned64([0u8; 256]);
    // SAFETY: Offset `1` stays inside `topo_buf.0`.
    let mis_topo = unsafe { topo_buf.0.as_ptr().add(1).cast::<SpaceTopology>() };
    assert!(align_of::<SpaceTopology>() >= 2);
    assert_eq!(
        // SAFETY: Testing alignment check before dereference.
        unsafe { lmnk_topology_validate(mis_topo) },
        LMNK_ERR_ALIGNMENT
    );
    let mut bad_topo = topo;
    bad_topo.reserved = 1;
    assert_eq!(
        // SAFETY: Valid aligned storage with non-zero reserved byte.
        unsafe { lmnk_topology_validate(&bad_topo) },
        LMNK_ERR_TOPOLOGY_INVALID
    );

    // 2. lmnk_kernel_state_init: NULL, +1 misaligned (align 4), invalid args.
    assert_eq!(
        // SAFETY: Testing NULL rejection.
        unsafe { lmnk_kernel_state_init(8_192, 0, ptr::null_mut()) },
        LMNK_ERR_NULL_POINTER
    );
    let mut state_buf = Aligned64([0u8; 64]);
    // SAFETY: Offset `1` stays inside `state_buf.0`.
    let mis_state = unsafe { state_buf.0.as_mut_ptr().add(1).cast::<KernelState>() };
    assert_eq!(
        // SAFETY: Testing alignment check before write.
        unsafe { lmnk_kernel_state_init(8_192, 0, mis_state) },
        LMNK_ERR_ALIGNMENT
    );
    assert_eq!(
        // SAFETY: Valid aligned storage with out-of-range load and floor.
        unsafe { lmnk_kernel_state_init(32_769, 0, &mut state) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    assert_eq!(
        // SAFETY: Valid aligned storage with out-of-range floor.
        unsafe { lmnk_kernel_state_init(8_192, 128, &mut state) },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // 3. lmnk_kernel_step: optional decision_out == NULL succeeds cleanly.
    assert_eq!(
        // SAFETY: All required pointers valid & disjoint; optional `decision_out` is NULL.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &policy,
                &mut state,
                &params,
                &mut pulse,
                ptr::null_mut(),
            )
        },
        LMNK_OK
    );

    // 4. Individual NULL checks on all 5 required pointers.
    // SAFETY: Testing individual NULL rejections.
    unsafe {
        assert_eq!(
            lmnk_kernel_step(
                ptr::null(),
                &policy,
                &mut state,
                &params,
                &mut pulse,
                &mut decision
            ),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_kernel_step(
                &topo,
                ptr::null(),
                &mut state,
                &params,
                &mut pulse,
                &mut decision
            ),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_kernel_step(
                &topo,
                &policy,
                ptr::null_mut(),
                &params,
                &mut pulse,
                &mut decision
            ),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_kernel_step(
                &topo,
                &policy,
                &mut state,
                ptr::null(),
                &mut pulse,
                &mut decision
            ),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_kernel_step(
                &topo,
                &policy,
                &mut state,
                &params,
                ptr::null_mut(),
                &mut decision
            ),
            LMNK_ERR_NULL_POINTER
        );
    }

    // 5. Provenance-preserving misalignment checks on all 6 pointers (incl. align(64) pulse).
    let mut raw = Aligned64([0u8; 512]);
    // SAFETY: Offsets stay strictly in-bounds of `raw.0`.
    unsafe {
        let mis_t = raw.0.as_ptr().add(1).cast::<SpaceTopology>();
        let mis_pol = raw.0.as_ptr().add(1).cast::<LmnkKernelPolicy>();
        let mis_st = raw.0.as_mut_ptr().add(1).cast::<KernelState>();
        let mis_par = raw.0.as_ptr().add(1).cast::<LmnkKernelStepParams>();
        let mis_dec = raw.0.as_mut_ptr().add(1).cast::<LmnkKernelStepDecision>();

        assert_eq!(
            lmnk_kernel_step(
                mis_t,
                &policy,
                &mut state,
                &params,
                &mut pulse,
                &mut decision
            ),
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(
            lmnk_kernel_step(
                &topo,
                mis_pol,
                &mut state,
                &params,
                &mut pulse,
                &mut decision
            ),
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(
            lmnk_kernel_step(&topo, &policy, mis_st, &params, &mut pulse, &mut decision),
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(
            lmnk_kernel_step(
                &topo,
                &policy,
                &mut state,
                mis_par,
                &mut pulse,
                &mut decision
            ),
            LMNK_ERR_ALIGNMENT
        );
        for off in [1usize, 4, 8, 32] {
            let mis_pulse = raw.0.as_mut_ptr().add(off).cast::<BoundaryPulse>();
            assert_eq!(
                lmnk_kernel_step(
                    &topo,
                    &policy,
                    &mut state,
                    &params,
                    mis_pulse,
                    &mut decision
                ),
                LMNK_ERR_ALIGNMENT
            );
        }
        assert_eq!(
            lmnk_kernel_step(&topo, &policy, &mut state, &params, &mut pulse, mis_dec),
            LMNK_ERR_ALIGNMENT
        );
    }

    // 6. Aligned partial overlaps across ALL 12 mutable/input pairs (never same base address).
    let mut arena = Aligned64([0u8; 512]);
    // SAFETY: All derived pointers satisfy their type alignment and stay inside `arena.0`;
    // `lmnk_kernel_step` rejects overlap before forming any references.
    unsafe {
        let base = arena.0.as_mut_ptr();
        let t0 = base.cast::<SpaceTopology>();
        let pol0 = base.cast::<LmnkKernelPolicy>();
        let par0 = base.cast::<LmnkKernelStepParams>();
        let p0 = base.cast::<BoundaryPulse>();
        let p64 = base.add(64).cast::<BoundaryPulse>();
        let s4 = base.add(4).cast::<KernelState>();
        let d4 = base.add(4).cast::<LmnkKernelStepDecision>();
        let pol4 = base.add(4).cast::<LmnkKernelPolicy>();

        // state_inout vs {topology, policy, params, pulse_out, decision_out}
        assert_eq!(
            lmnk_kernel_step(t0, &policy, s4, &params, &mut pulse, &mut decision),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_kernel_step(&topo, pol0, s4, &params, &mut pulse, &mut decision),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_kernel_step(&topo, &policy, s4, par0, &mut pulse, &mut decision),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_kernel_step(&topo, &policy, s4, &params, p0, &mut decision),
            LMNK_ERR_INVALID_ARGUMENT
        );
        let d0 = base.cast::<LmnkKernelStepDecision>();
        assert_eq!(
            lmnk_kernel_step(&topo, &policy, s4, &params, &mut pulse, d0),
            LMNK_ERR_INVALID_ARGUMENT
        );

        // pulse_out vs {topology, policy, params, decision_out}
        assert_eq!(
            lmnk_kernel_step(t0, &policy, &mut state, &params, p64, &mut decision),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_kernel_step(&topo, pol4, &mut state, &params, p0, &mut decision),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_kernel_step(&topo, &policy, &mut state, par0, p64, &mut decision),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_kernel_step(&topo, &policy, &mut state, &params, p0, d4),
            LMNK_ERR_INVALID_ARGUMENT
        );

        // decision_out vs {topology, policy, params}
        assert_eq!(
            lmnk_kernel_step(t0, &policy, &mut state, &params, &mut pulse, d4),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_kernel_step(&topo, pol0, &mut state, &params, &mut pulse, d4),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_kernel_step(&topo, &policy, &mut state, par0, &mut pulse, d4),
            LMNK_ERR_INVALID_ARGUMENT
        );
    }

    // 7. struct_size mismatches (0, size - 1, size + 1) on policy, params, decision.
    for bad in bad_sizes::<LmnkKernelPolicy>() {
        let mut p = policy;
        p.struct_size = bad;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_kernel_step(&topo, &p, &mut state, &params, &mut pulse, &mut decision) },
            LMNK_ERR_STRUCT_SIZE
        );
    }
    for bad in bad_sizes::<LmnkKernelStepParams>() {
        let mut sp = params;
        sp.struct_size = bad;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_kernel_step(&topo, &policy, &mut state, &sp, &mut pulse, &mut decision) },
            LMNK_ERR_STRUCT_SIZE
        );
    }
    for bad in bad_sizes::<LmnkKernelStepDecision>() {
        let mut dec = decision;
        dec.struct_size = bad;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_kernel_step(&topo, &policy, &mut state, &params, &mut pulse, &mut dec) },
            LMNK_ERR_STRUCT_SIZE
        );
    }

    // 8. Non-zero reserved bytes, unknown mode/flags, and invalid state.
    for idx in 0..2 {
        let mut p = policy;
        p.reserved[idx] = 1;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_kernel_step(&topo, &p, &mut state, &params, &mut pulse, &mut decision) },
            LMNK_ERR_INVALID_ARGUMENT
        );
    }
    let mut bad_mode_pol = policy;
    bad_mode_pol.resonance.mode = 2;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &bad_mode_pol,
                &mut state,
                &params,
                &mut pulse,
                &mut decision,
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_k_pol = policy;
    bad_k_pol.max_k = 0;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &bad_k_pol,
                &mut state,
                &params,
                &mut pulse,
                &mut decision,
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_sp = params;
    bad_sp.reserved = 1;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &policy,
                &mut state,
                &bad_sp,
                &mut pulse,
                &mut decision,
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_fault_sp = params;
    bad_fault_sp.external_fault = 2;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &policy,
                &mut state,
                &bad_fault_sp,
                &mut pulse,
                &mut decision,
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_state = state;
    bad_state.reserved = 1;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &policy,
                &mut bad_state,
                &params,
                &mut pulse,
                &mut decision,
            )
        },
        LMNK_ERR_INVALID_STATE
    );
}

#[test]
fn category3_compose_slots_error_matrix() {
    let slots = [10i8; SLOT_COUNT * VECTOR_LEN];
    let params = LmnkComposeSlotsParams {
        struct_size: size_of::<LmnkComposeSlotsParams>() as u32,
        weights_q7: [64; SLOT_COUNT],
        source_mask: 0x0003,
        pull_mask: 0x0003,
        reject_mask: 0,
        slot_count: 2,
        global_scale_q7: 128,
        reserved: [0; 4],
    };
    let mut out = ComposedVector64::zeroed();

    // NULL checks for all 3 pointers.
    // SAFETY: Testing NULL rejections.
    unsafe {
        assert_eq!(
            lmnk_compose_signed_slots_16x64(ptr::null(), slots.len(), &params, &mut out),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_compose_signed_slots_16x64(slots.as_ptr(), slots.len(), ptr::null(), &mut out),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_compose_signed_slots_16x64(slots.as_ptr(), slots.len(), &params, ptr::null_mut()),
            LMNK_ERR_NULL_POINTER
        );
    }

    // Misalignment (+1 for align(4) params; +1/+8/+32 for align(64) out).
    let mut raw = Aligned64([0u8; 320]);
    // SAFETY: Offsets stay in-bounds of `raw.0`.
    unsafe {
        let mis_params = raw.0.as_ptr().add(1).cast::<LmnkComposeSlotsParams>();
        assert_eq!(
            lmnk_compose_signed_slots_16x64(slots.as_ptr(), slots.len(), mis_params, &mut out),
            LMNK_ERR_ALIGNMENT
        );
        for off in [1usize, 8, 32] {
            let mis_out = raw.0.as_mut_ptr().add(off).cast::<ComposedVector64>();
            assert_eq!(
                lmnk_compose_signed_slots_16x64(slots.as_ptr(), slots.len(), &params, mis_out),
                LMNK_ERR_ALIGNMENT
            );
        }
    }

    // Aligned partial overlaps + exact slots == out aliasing.
    let mut arena = Aligned64([0u8; 512]);
    // SAFETY: Pointers satisfy alignment; function rejects overlap before forming references.
    unsafe {
        let base = arena.0.as_mut_ptr();
        let out_ptr = base.cast::<ComposedVector64>();
        let params_overlap = base.add(4).cast::<LmnkComposeSlotsParams>();
        let slots_partial = base.add(128).cast::<i8>();
        let slots_exact = base.cast::<i8>();
        assert_eq!(
            lmnk_compose_signed_slots_16x64(slots.as_ptr(), slots.len(), params_overlap, out_ptr),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_compose_signed_slots_16x64(slots_partial, 128, &params, out_ptr),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_compose_signed_slots_16x64(slots_exact, 128, &params, out_ptr),
            LMNK_ERR_INVALID_ARGUMENT
        );
    }

    // struct_size mismatch (0, size - 1, size + 1).
    for bad in bad_sizes::<LmnkComposeSlotsParams>() {
        let mut p = params;
        p.struct_size = bad;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_compose_signed_slots_16x64(slots.as_ptr(), slots.len(), &p, &mut out) },
            LMNK_ERR_STRUCT_SIZE
        );
    }

    // Non-zero reserved bytes, out-of-range slot_count/global_scale_q7, zero-len slots.
    for idx in 0..4 {
        let mut p = params;
        p.reserved[idx] = 1;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_compose_signed_slots_16x64(slots.as_ptr(), slots.len(), &p, &mut out) },
            LMNK_ERR_INVALID_ARGUMENT
        );
    }
    let mut bad_sc = params;
    bad_sc.slot_count = (SLOT_COUNT as u8) + 1;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_compose_signed_slots_16x64(slots.as_ptr(), slots.len(), &bad_sc, &mut out) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_scale = params;
    bad_scale.global_scale_q7 = 129;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe {
            lmnk_compose_signed_slots_16x64(slots.as_ptr(), slots.len(), &bad_scale, &mut out)
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
    // slots_len == 0 with slot_count > 0 -> BUFFER_TOO_SMALL; with slot_count == 0 -> OK.
    assert_eq!(
        // SAFETY: Valid aligned storage; zero-length slice is valid for non-null aligned pointer.
        unsafe { lmnk_compose_signed_slots_16x64(slots.as_ptr(), 0, &params, &mut out) },
        LMNK_ERR_BUFFER_TOO_SMALL
    );
    let mut zero_slots_p = params;
    zero_slots_p.slot_count = 0;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_compose_signed_slots_16x64(slots.as_ptr(), 0, &zero_slots_p, &mut out) },
        LMNK_OK
    );
}

#[test]
fn category4_state_banks_error_matrix() {
    // ---- 1. TraceBank ----
    let mut tbank = LmnkTraceBank::default();
    let tparams = LmnkTraceBankStepParams {
        struct_size: size_of::<LmnkTraceBankStepParams>() as u32,
        op: LMNK_TRACE_OP_INIT,
        ..Default::default()
    };
    let mut tres = LmnkTraceBankStepResult {
        struct_size: size_of::<LmnkTraceBankStepResult>() as u32,
        ..Default::default()
    };
    // SAFETY: Testing NULL rejections.
    unsafe {
        assert_eq!(
            lmnk_trace_bank_step(ptr::null_mut(), &tparams, &mut tres),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_trace_bank_step(&mut tbank, ptr::null(), &mut tres),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_trace_bank_step(&mut tbank, &tparams, ptr::null_mut()),
            LMNK_ERR_NULL_POINTER
        );
    }
    let mut raw = Aligned64([0u8; 640]);
    // SAFETY: Provenance-preserving +1 misalignment and aligned partial overlaps.
    unsafe {
        let base = raw.0.as_mut_ptr();
        assert_eq!(
            lmnk_trace_bank_step(base.add(1).cast(), &tparams, &mut tres),
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(
            lmnk_trace_bank_step(&mut tbank, base.add(1).cast(), &mut tres),
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(
            lmnk_trace_bank_step(&mut tbank, &tparams, base.add(1).cast()),
            LMNK_ERR_ALIGNMENT
        );
        // Partial overlaps (all 3 pairs, all 4B-aligned, distinct offsets).
        assert_eq!(
            lmnk_trace_bank_step(base.cast(), base.add(4).cast(), &mut tres),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_trace_bank_step(base.cast(), &tparams, base.add(4).cast()),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_trace_bank_step(&mut tbank, base.cast(), base.add(4).cast()),
            LMNK_ERR_INVALID_ARGUMENT
        );
    }
    for bad in bad_sizes::<LmnkTraceBankStepParams>() {
        let mut p = tparams;
        p.struct_size = bad;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_trace_bank_step(&mut tbank, &p, &mut tres) },
            LMNK_ERR_STRUCT_SIZE
        );
    }
    for bad in bad_sizes::<LmnkTraceBankStepResult>() {
        let mut r = tres;
        r.struct_size = bad;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_trace_bank_step(&mut tbank, &tparams, &mut r) },
            LMNK_ERR_STRUCT_SIZE
        );
    }
    for idx in 0..5 {
        let mut p = tparams;
        p.reserved[idx] = 1;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_trace_bank_step(&mut tbank, &p, &mut tres) },
            LMNK_ERR_INVALID_ARGUMENT
        );
    }
    let mut bad_tdep = tparams;
    bad_tdep.op = LMNK_TRACE_OP_DEPOSIT;
    bad_tdep.restrict_mask = 0x80;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_trace_bank_step(&mut tbank, &bad_tdep, &mut tres) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_tevap = tparams;
    bad_tevap.op = LMNK_TRACE_OP_EVAPORATE;
    bad_tevap.decay_shift = 0;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_trace_bank_step(&mut tbank, &bad_tevap, &mut tres) },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // ---- 2. BoundBank ----
    let mut bbank = LmnkBoundBank {
        axis_count: 0,
        reserved: [0; 3],
        specs: [PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40); LMNK_BOUND_BANK_MAX_AXES],
        bounds: [liminika_kernel::ResourceBound::default(); LMNK_BOUND_BANK_MAX_AXES],
    };
    let bparams = LmnkBoundBankObserveParams {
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
    // SAFETY: Testing NULL rejections.
    unsafe {
        assert_eq!(
            lmnk_bound_bank_observe(ptr::null_mut(), &bparams, &mut bsum),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_bound_bank_observe(&mut bbank, ptr::null(), &mut bsum),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_bound_bank_observe(&mut bbank, &bparams, ptr::null_mut()),
            LMNK_ERR_NULL_POINTER
        );
    }
    // SAFETY: Provenance-preserving +1 misalignment (bank & params align 4) and all 3 overlaps.
    unsafe {
        let base = raw.0.as_mut_ptr();
        assert_eq!(
            lmnk_bound_bank_observe(base.add(1).cast(), &bparams, &mut bsum),
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(
            lmnk_bound_bank_observe(&mut bbank, base.add(1).cast(), &mut bsum),
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(
            lmnk_bound_bank_observe(base.cast(), base.add(4).cast(), &mut bsum),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_bound_bank_observe(base.cast(), &bparams, base.add(4).cast()),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_bound_bank_observe(&mut bbank, base.cast(), base.add(4).cast()),
            LMNK_ERR_INVALID_ARGUMENT
        );
    }
    for bad in bad_sizes::<LmnkBoundBankObserveParams>() {
        let mut p = bparams;
        p.struct_size = bad;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_bound_bank_observe(&mut bbank, &p, &mut bsum) },
            LMNK_ERR_STRUCT_SIZE
        );
    }
    for idx in 0..3 {
        let mut p1 = bparams;
        p1.reserved[idx] = 1;
        let mut p2 = bparams;
        p2.reserved_tail[idx] = 1;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_bound_bank_observe(&mut bbank, &p1, &mut bsum) },
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_bound_bank_observe(&mut bbank, &p2, &mut bsum) },
            LMNK_ERR_INVALID_ARGUMENT
        );
    }
    // Initialize cleanly, then reject out-of-range fault_mask and corrupt bank state.
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_bound_bank_observe(&mut bbank, &bparams, &mut bsum) },
        LMNK_OK
    );
    let mut bad_fault = bparams;
    bad_fault.op = LMNK_BOUND_OP_OBSERVE;
    bad_fault.fault_mask = 0b0100;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_bound_bank_observe(&mut bbank, &bad_fault, &mut bsum) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_bbank = bbank;
    bad_bbank.reserved[0] = 1;
    let mut ok_obs = bparams;
    ok_obs.op = LMNK_BOUND_OP_OBSERVE;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_bound_bank_observe(&mut bad_bbank, &ok_obs, &mut bsum) },
        LMNK_ERR_INVALID_STATE
    );

    // ---- 3. HorizonMap ----
    let mut hmap = LmnkHorizonMap::default();
    let shape = CutShape::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
    let hparams = LmnkHorizonMapStepParams {
        struct_size: size_of::<LmnkHorizonMapStepParams>() as u32,
        op: LMNK_HORIZON_OP_INIT,
        epoch_id: 1,
        face: CutFaceRaw {
            channel_id: 1,
            polarity: SEAM_POLARITY_PREDICTED,
            depth: 1,
            shape,
            policy_tag: PolicyTag::NONE,
            restrict_mask: 0,
            energy_q7: 40,
            temporal_kind: 0,
            source_sig: 0xAA_BB_CC_DD,
        },
        seam_policy: SeamPolicy::with_egress_triad(),
        decay_shift: 2,
        reserved: [0; 3],
    };
    let mut hres = LmnkHorizonMapStepResult {
        struct_size: size_of::<LmnkHorizonMapStepResult>() as u32,
        ..Default::default()
    };
    // SAFETY: Testing NULL rejections.
    unsafe {
        assert_eq!(
            lmnk_horizon_map_step(ptr::null_mut(), &hparams, &mut hres),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_horizon_map_step(&mut hmap, ptr::null(), &mut hres),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_horizon_map_step(&mut hmap, &hparams, ptr::null_mut()),
            LMNK_ERR_NULL_POINTER
        );
    }
    // SAFETY: Provenance-preserving +1 misalignment and all 3 aligned partial overlaps.
    unsafe {
        let base = raw.0.as_mut_ptr();
        assert_eq!(
            lmnk_horizon_map_step(base.add(1).cast(), &hparams, &mut hres),
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(
            lmnk_horizon_map_step(&mut hmap, base.add(1).cast(), &mut hres),
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(
            lmnk_horizon_map_step(&mut hmap, &hparams, base.add(1).cast()),
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(
            lmnk_horizon_map_step(base.cast(), base.add(4).cast(), &mut hres),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_horizon_map_step(base.cast(), &hparams, base.add(4).cast()),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_horizon_map_step(&mut hmap, base.cast(), base.add(4).cast()),
            LMNK_ERR_INVALID_ARGUMENT
        );
    }
    for bad in bad_sizes::<LmnkHorizonMapStepParams>() {
        let mut p = hparams;
        p.struct_size = bad;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_horizon_map_step(&mut hmap, &p, &mut hres) },
            LMNK_ERR_STRUCT_SIZE
        );
    }
    for bad in bad_sizes::<LmnkHorizonMapStepResult>() {
        let mut r = hres;
        r.struct_size = bad;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_horizon_map_step(&mut hmap, &hparams, &mut r) },
            LMNK_ERR_STRUCT_SIZE
        );
    }
    for idx in 0..3 {
        let mut p = hparams;
        p.reserved[idx] = 1;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_horizon_map_step(&mut hmap, &p, &mut hres) },
            LMNK_ERR_INVALID_ARGUMENT
        );
    }
    let mut bad_hprobe = hparams;
    bad_hprobe.op = LMNK_HORIZON_OP_PROBE;
    bad_hprobe.face.polarity = SEAM_POLARITY_ACTUAL;
    bad_hprobe.face.depth = 0;
    bad_hprobe.face.temporal_kind = 99;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_horizon_map_step(&mut hmap, &bad_hprobe, &mut hres) },
        LMNK_ERR_INVALID_ARGUMENT
    );
}

#[test]
fn category5_container_exports_error_matrix() {
    let payload = [0xABu8; 20];
    let sec = LmnkSectionInput {
        payload: payload.as_ptr(),
        payload_len: payload.len(),
        kind: SECTION_KIND_KERNEL_STATE,
        flags: 0,
        reserved: 0,
    };
    let wp = LmnkContainerWriteParams {
        struct_size: size_of::<LmnkContainerWriteParams>() as u32,
        container_flags: CONTAINER_FLAG_SNAPSHOT,
        topology_crc32: 0x1122_3344,
        reserved: 0,
        timestamp_epoch_sec: 1_700_000_000,
    };
    let mut out_buf = Aligned64([0u8; 512]);
    let mut written = 0usize;

    // 1. lmnk_container_write: NULL checks + zero-capacity exact-size query contract.
    // SAFETY: Testing NULL rejections and capacity-0 contract.
    unsafe {
        assert_eq!(
            lmnk_container_write(
                ptr::null(),
                &sec,
                1,
                out_buf.0.as_mut_ptr(),
                512,
                &mut written
            ),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_container_write(
                &wp,
                ptr::null(),
                1,
                out_buf.0.as_mut_ptr(),
                512,
                &mut written
            ),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_container_write(&wp, &sec, 1, ptr::null_mut(), 0, &mut written),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_container_write(&wp, &sec, 1, out_buf.0.as_mut_ptr(), 512, ptr::null_mut()),
            LMNK_ERR_NULL_POINTER
        );
        let null_payload_sec = LmnkSectionInput {
            payload: ptr::null(),
            ..sec
        };
        assert_eq!(
            lmnk_container_write(
                &wp,
                &null_payload_sec,
                1,
                out_buf.0.as_mut_ptr(),
                512,
                &mut written
            ),
            LMNK_ERR_NULL_POINTER
        );

        // Non-NULL out_buf with out_capacity == 0 returns BUFFER_TOO_SMALL + exact required size.
        written = 0;
        assert_eq!(
            lmnk_container_write(&wp, &sec, 1, out_buf.0.as_mut_ptr(), 0, &mut written),
            LMNK_ERR_BUFFER_TOO_SMALL
        );
        assert!(written >= 64);

        // section_count == 0 with sections == NULL is accepted cleanly.
        let mut empty_written = 0usize;
        assert_eq!(
            lmnk_container_write(
                &wp,
                ptr::null(),
                0,
                out_buf.0.as_mut_ptr(),
                512,
                &mut empty_written
            ),
            LMNK_OK
        );
        assert_eq!(empty_written, 64);
    }

    // 2. lmnk_container_write: provenance-preserving +1 misalignments & aligned partial overlaps.
    let mut arena = Aligned64([0u8; 512]);
    // SAFETY: Offsets stay strictly in-bounds; alignment & overlap checked before any dereference.
    unsafe {
        let base = arena.0.as_mut_ptr();
        assert_eq!(
            lmnk_container_write(
                base.add(1).cast(),
                &sec,
                1,
                out_buf.0.as_mut_ptr(),
                512,
                &mut written
            ),
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(
            lmnk_container_write(
                &wp,
                &sec,
                1,
                out_buf.0.as_mut_ptr(),
                512,
                base.add(1).cast()
            ),
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(
            lmnk_container_write(
                &wp,
                base.add(1).cast(),
                1,
                out_buf.0.as_mut_ptr(),
                512,
                &mut written
            ),
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(
            lmnk_container_write(
                &wp,
                base.add(1).cast(),
                0,
                out_buf.0.as_mut_ptr(),
                512,
                &mut written
            ),
            LMNK_ERR_ALIGNMENT
        );

        // Aligned partial overlaps: out_buf vs out_written, out_buf vs params, out_written vs params.
        assert_eq!(
            lmnk_container_write(&wp, &sec, 1, base, 256, base.add(8).cast()),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_container_write(base.add(8).cast(), &sec, 1, base, 256, &mut written),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_container_write(
                base.cast(),
                &sec,
                1,
                out_buf.0.as_mut_ptr(),
                512,
                base.add(8).cast()
            ),
            LMNK_ERR_INVALID_ARGUMENT
        );
        // out_buf vs sections, out_written vs sections.
        assert_eq!(
            lmnk_container_write(&wp, base.add(16).cast(), 1, base, 256, &mut written),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_container_write(
                &wp,
                base.cast(),
                1,
                out_buf.0.as_mut_ptr(),
                512,
                base.add(8).cast()
            ),
            LMNK_ERR_INVALID_ARGUMENT
        );
        // out_buf vs section payload, out_written vs section payload.
        let overlap_out_sec = LmnkSectionInput {
            payload: base.add(32),
            ..sec
        };
        assert_eq!(
            lmnk_container_write(&wp, &overlap_out_sec, 1, base, 256, &mut written),
            LMNK_ERR_INVALID_ARGUMENT
        );
        let overlap_written_sec = LmnkSectionInput {
            payload: base,
            payload_len: 16,
            ..sec
        };
        assert_eq!(
            lmnk_container_write(
                &wp,
                &overlap_written_sec,
                1,
                out_buf.0.as_mut_ptr(),
                512,
                base.add(8).cast()
            ),
            LMNK_ERR_INVALID_ARGUMENT
        );
    }

    // 3. lmnk_container_write: struct_size, reserved, unknown flags, local contamination, empty payload.
    for bad in bad_sizes::<LmnkContainerWriteParams>() {
        let mut p = wp;
        p.struct_size = bad;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_container_write(&p, &sec, 1, out_buf.0.as_mut_ptr(), 512, &mut written) },
            LMNK_ERR_STRUCT_SIZE
        );
    }
    let mut bad_wp = wp;
    bad_wp.reserved = 1;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe {
            lmnk_container_write(&bad_wp, &sec, 1, out_buf.0.as_mut_ptr(), 512, &mut written)
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_flags_wp = wp;
    bad_flags_wp.container_flags = 1u32 << 31;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe {
            lmnk_container_write(
                &bad_flags_wp,
                &sec,
                1,
                out_buf.0.as_mut_ptr(),
                512,
                &mut written,
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut contam_wp = wp;
    contam_wp.container_flags = CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_PORTABLE_PACKAGE;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe {
            lmnk_container_write(
                &contam_wp,
                &sec,
                1,
                out_buf.0.as_mut_ptr(),
                512,
                &mut written,
            )
        },
        LMNK_ERR_LOCAL_CONTAMINATION
    );
    let bad_sec_res = LmnkSectionInput { reserved: 1, ..sec };
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe {
            lmnk_container_write(
                &wp,
                &bad_sec_res,
                1,
                out_buf.0.as_mut_ptr(),
                512,
                &mut written,
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let empty_payload_sec = LmnkSectionInput {
        payload_len: 0,
        ..sec
    };
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe {
            lmnk_container_write(
                &wp,
                &empty_payload_sec,
                1,
                out_buf.0.as_mut_ptr(),
                512,
                &mut written,
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // Produce one valid container for verify & find_section tests.
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_container_write(&wp, &sec, 1, out_buf.0.as_mut_ptr(), 512, &mut written) },
        LMNK_OK
    );

    // 4. lmnk_container_verify: NULL, +1 misaligned, partial overlap, struct_size, byte_len == 0.
    let mut rep = LmnkContainerVerifyReport {
        struct_size: size_of::<LmnkContainerVerifyReport>() as u32,
        ..Default::default()
    };
    // SAFETY: Testing fail-closed checks on `lmnk_container_verify`.
    unsafe {
        assert_eq!(
            lmnk_container_verify(ptr::null(), written, &mut rep),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_container_verify(out_buf.0.as_ptr(), written, ptr::null_mut()),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_container_verify(
                out_buf.0.as_ptr(),
                written,
                arena.0.as_mut_ptr().add(1).cast()
            ),
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(
            lmnk_container_verify(arena.0.as_ptr(), 128, arena.0.as_mut_ptr().add(8).cast()),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_container_verify(out_buf.0.as_ptr(), 0, &mut rep),
            LMNK_ERR_BUFFER_TOO_SMALL
        );
    }
    for bad in bad_sizes::<LmnkContainerVerifyReport>() {
        let mut r = rep;
        r.struct_size = bad;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_container_verify(out_buf.0.as_ptr(), written, &mut r) },
            LMNK_ERR_STRUCT_SIZE
        );
    }

    // 5. lmnk_container_find_section: NULL, +1 misaligned, partial overlap, struct_size, byte_len == 0.
    let mut view = LmnkContainerSectionView {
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
    // SAFETY: Testing fail-closed checks on `lmnk_container_find_section`.
    unsafe {
        assert_eq!(
            lmnk_container_find_section(ptr::null(), written, SECTION_KIND_KERNEL_STATE, &mut view),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_container_find_section(
                out_buf.0.as_ptr(),
                written,
                SECTION_KIND_KERNEL_STATE,
                ptr::null_mut()
            ),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_container_find_section(
                out_buf.0.as_ptr(),
                written,
                SECTION_KIND_KERNEL_STATE,
                arena.0.as_mut_ptr().add(1).cast()
            ),
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(
            lmnk_container_find_section(
                arena.0.as_ptr(),
                128,
                SECTION_KIND_KERNEL_STATE,
                arena.0.as_mut_ptr().add(8).cast()
            ),
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            lmnk_container_find_section(
                out_buf.0.as_ptr(),
                0,
                SECTION_KIND_KERNEL_STATE,
                &mut view
            ),
            LMNK_ERR_BUFFER_TOO_SMALL
        );
    }
    for bad in bad_sizes::<LmnkContainerSectionView>() {
        let mut v = view;
        v.struct_size = bad;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe {
                lmnk_container_find_section(
                    out_buf.0.as_ptr(),
                    written,
                    SECTION_KIND_KERNEL_STATE,
                    &mut v,
                )
            },
            LMNK_ERR_STRUCT_SIZE
        );
    }
}

#[test]
fn category7_egress_blocked_clearance_counts_stay_zero_in_ffi_decision() {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 3;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
        RESTRICT_LOCAL_ONLY,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
    topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, 0);
    topo.recompute_masks();
    topo.lane_count = 2;
    topo.lanes[0] = LaneSpec::new(1 << 0, 1 << 0, 24, 0);
    topo.lanes[1] = LaneSpec::new((1 << 0) | (1 << 1), 1 << 0, 64, 0);

    let mut policy = build_valid_policy();
    policy.contact_lens = ContactLens::open(0x11_22_33_44, 0);
    policy.step_budget_limit = 8;

    let mut state = KernelState::new(4_096, 0);
    let mut params = build_valid_step_params();
    params.scope = ScopeFrame::new(1 << 0, (1 << 0) | (1 << 1), 1 << 1, 0);
    params.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    params.observations[0].confidence_q7 = 100;
    params.observations[0].locality_sig = 0x11_22_33_44;
    params.observations[1].lacuna_code = LACUNA_CODE_INTERIOR;
    params.observations[1].confidence_q7 = 100;
    params.observations[1].locality_sig = 0x11_22_33_44;

    let mut pulse = BoundaryPulse::zeroed();
    let mut decision = LmnkKernelStepDecision {
        struct_size: size_of::<LmnkKernelStepDecision>() as u32,
        ..Default::default()
    };

    // SAFETY: All pointers are non-null, properly aligned, and mutually disjoint.
    let rc = unsafe {
        lmnk_kernel_step(
            &topo,
            &policy,
            &mut state,
            &params,
            &mut pulse,
            &mut decision,
        )
    };
    assert_eq!(rc, LMNK_OK);
    assert_eq!(
        decision.decision_flags & LMNK_DECISION_FLAG_TURN_TAINT_VETOED,
        0
    );
    assert_ne!(decision.egress_blocked_mask & (1 << 1), 0);
    assert_eq!(decision.action_clearance_count, 0);
    assert_eq!(decision.commit_clearance_count, 0);
    assert_eq!(pulse.clearance_code(), CLEARANCE_CODE_OBSERVED);
}
