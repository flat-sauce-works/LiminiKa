// name: substrate/interpretation/ffi/tests/ffi_error_matrix.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exhaustive fail-closed error-path matrix covering all 18 `0x0000_0A00` C-ABI exports under
//! Strict Provenance Miri (`-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance`):
//! - Individual `NULL` rejection on every required pointer + optional `decision_out == NULL` pass
//! - Provenance-preserving `+1` / sub-aligned raw byte-buffer misalignment (`LMNK_ERR_ALIGNMENT`)
//! - Aligned partial byte-range overlap across every mutable/input pair (`ranges_overlap`)
//! - `struct_size` rejection (`0`, `size - 1`, `size + 257`) across all 13 versioned POD structs
//!   plus Case B Prefix-Compat zero/non-zero tail checks
//! - Strict `reserved != 0`, Q15/Q7 bounds, `BoundBank` tail zeroing, oversized container caps,
//!   and byte-exact FFI error atomicity preserving caller outputs/inouts on every error path.

use core::ffi::CStr;
use core::mem::{align_of, size_of};
use core::ptr;

use liminika_core::{
    Aligned64, BoundSummary, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE,
    CONTAINER_FLAG_SNAPSHOT, CONTAINER_PROFILE_STATE, MAX_CONTAINER_BYTES,
    SECTION_KIND_KERNEL_STATE,
};
use liminika_ffi::*;
use liminika_kernel::{
    ContactLens, JunctionPolicy, KERNEL_MODE_STRICT, KernelState, LANE_FLAG_BYPASS_OK, LaneSpec,
    PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{
    CLEARANCE_CODE_OBSERVED, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LacunaRuleTable,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET,
    PolicyTag, PortObservation, Q7_MAX, Q7_UNIT, Q15_UNIT, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
    RESTRICT_PINNED, SHADOW_BRANCH_FLAG_CONFINED, SHADOW_BRANCH_FLAG_MASKED,
    SHADOW_BRANCH_FLAG_VETOED, SHADOW_ZONE_CONFINED, SHADOW_ZONE_PUBLIC_ONLY, ScopeFrame,
    TagClause,
};

const ZERO_BOUND_SPEC: PhysicalBoundSpec = PhysicalBoundSpec {
    ceiling_q15: 0,
    floor_q15: 0,
    ema_shift: 0,
    recovery_q7: 0,
    min_headroom_q7: 0,
    reserved: 0,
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
    }
}

fn build_valid_step_params() -> LmnkKernelStepParams {
    let mut obs = [PortObservation::unobserved(); 16];
    obs[0].lacuna_code = LACUNA_CODE_INTERIOR;
    obs[0].confidence_q7 = 100;
    LmnkKernelStepParams {
        struct_size: size_of::<LmnkKernelStepParams>() as u32,
        scope: ScopeFrame::new(0b01, 0b01, 0b10),
        observations: obs,
        load_sample_q15: 8_192,
        external_fault: 0,
        reserved: 0,
        lane_scores_q7: [0; 8],
        reserved_tail: 0,
    }
}

fn bad_sizes<T>() -> [u32; 3] {
    let sz = size_of::<T>() as u32;
    [0, sz - 1, sz + 257]
}

#[test]
fn category1_handshake_and_abi_info_error_matrix() {
    assert_eq!(lmnk_abi_version_hex(), LMNK_ABI_VERSION_HEX);
    // SAFETY: Static NUL-terminated ASCII version string.
    let ver = unsafe { CStr::from_ptr(lmnk_abi_version_string()) };
    assert_eq!(ver.to_str().unwrap(), "0.10.0");

    for (code, expected_name) in [
        (LMNK_OK, "LMNK_OK"),
        (LMNK_ERR_INVALID_ARGUMENT, "LMNK_ERR_INVALID_ARGUMENT"),
        (LMNK_ERR_NULL_POINTER, "LMNK_ERR_NULL_POINTER"),
        (LMNK_ERR_ALIGNMENT, "LMNK_ERR_ALIGNMENT"),
        (LMNK_ERR_STRUCT_SIZE, "LMNK_ERR_STRUCT_SIZE"),
        (LMNK_ERR_BUFFER_TOO_SMALL, "LMNK_ERR_BUFFER_TOO_SMALL"),
        (LMNK_ERR_PANIC_CAUGHT, "LMNK_ERR_PANIC_CAUGHT"),
        (LMNK_ERR_POINTER_OVERLAP, "LMNK_ERR_POINTER_OVERLAP"),
        (LMNK_ERR_INVALID_STATE, "LMNK_ERR_INVALID_STATE"),
        (LMNK_ERR_TOPOLOGY_INVALID, "LMNK_ERR_TOPOLOGY_INVALID"),
        (LMNK_ERR_CAPACITY_EXHAUSTED, "LMNK_ERR_CAPACITY_EXHAUSTED"),
        (LMNK_ERR_NOT_FOUND, "LMNK_ERR_NOT_FOUND"),
        (LMNK_ERR_POLICY_INVALID, "LMNK_ERR_POLICY_INVALID"),
        (LMNK_ERR_VERSION_MISMATCH, "LMNK_ERR_VERSION_MISMATCH"),
        (LMNK_ERR_CONTAINER_CORRUPTED, "LMNK_ERR_CONTAINER_CORRUPTED"),
        (LMNK_ERR_LOCAL_CONTAMINATION, "LMNK_ERR_LOCAL_CONTAMINATION"),
    ] {
        // SAFETY: `lmnk_status_to_string` always returns a static NUL-terminated string.
        let s = unsafe { CStr::from_ptr(lmnk_status_to_string(code)) };
        assert_eq!(s.to_str().unwrap(), expected_name);
    }

    for unknown in [1, -8, -15, -22, -31, -999, i32::MIN, i32::MAX] {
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
    let mut pulse = LmnkBoundaryPulse::zeroed();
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

    // 5. Provenance-preserving misalignment checks on all 6 pointers (natural align(4) pulse).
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
        for off in [1usize, 2, 3] {
            let mis_pulse = raw.0.as_mut_ptr().add(off).cast::<LmnkBoundaryPulse>();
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
        let p0 = base.cast::<LmnkBoundaryPulse>();
        let p64 = base.add(64).cast::<LmnkBoundaryPulse>();
        let s4 = base.add(4).cast::<KernelState>();
        let d8 = base.add(8).cast::<LmnkKernelStepDecision>();
        let pol8 = base.add(8).cast::<LmnkKernelPolicy>();

        // state_inout vs {topology, policy, params, pulse_out, decision_out}
        assert_eq!(
            lmnk_kernel_step(t0, &policy, s4, &params, &mut pulse, &mut decision),
            LMNK_ERR_POINTER_OVERLAP
        );
        // Compound priority: struct_size == 0 + overlap -> LMNK_ERR_STRUCT_SIZE (-4),
        // valid struct_size + overlap -> LMNK_ERR_POINTER_OVERLAP (-7).
        assert_eq!(
            lmnk_kernel_step(&topo, pol0, s4, &params, &mut pulse, &mut decision),
            LMNK_ERR_STRUCT_SIZE
        );
        ptr::addr_of_mut!((*pol0).struct_size).write(size_of::<LmnkKernelPolicy>() as u32);
        assert_eq!(
            lmnk_kernel_step(&topo, pol0, s4, &params, &mut pulse, &mut decision),
            LMNK_ERR_POINTER_OVERLAP
        );
        ptr::addr_of_mut!((*par0).struct_size).write(size_of::<LmnkKernelStepParams>() as u32);
        assert_eq!(
            lmnk_kernel_step(&topo, &policy, s4, par0, &mut pulse, &mut decision),
            LMNK_ERR_POINTER_OVERLAP
        );
        ptr::addr_of_mut!((*pol0).struct_size).write(0);
        assert_eq!(
            lmnk_kernel_step(&topo, &policy, s4, &params, p0, &mut decision),
            LMNK_ERR_POINTER_OVERLAP
        );
        // Priority check: simultaneous overlap + invalid policy MUST return LMNK_ERR_POINTER_OVERLAP (-7).
        let mut invalid_pol_priority = policy;
        invalid_pol_priority.bound_spec.ema_shift = 0;
        assert_eq!(
            lmnk_kernel_step(&topo, &invalid_pol_priority, s4, &params, p0, &mut decision),
            LMNK_ERR_POINTER_OVERLAP
        );
        let d0 = base.cast::<LmnkKernelStepDecision>();
        ptr::addr_of_mut!((*d0).struct_size).write(size_of::<LmnkKernelStepDecision>() as u32);
        assert_eq!(
            lmnk_kernel_step(&topo, &policy, s4, &params, &mut pulse, d0),
            LMNK_ERR_POINTER_OVERLAP
        );
        ptr::addr_of_mut!((*d0).struct_size).write(0);

        // pulse_out vs {topology, policy, params, decision_out}
        assert_eq!(
            lmnk_kernel_step(t0, &policy, &mut state, &params, p64, &mut decision),
            LMNK_ERR_POINTER_OVERLAP
        );
        ptr::addr_of_mut!((*pol8).struct_size).write(size_of::<LmnkKernelPolicy>() as u32);
        assert_eq!(
            lmnk_kernel_step(&topo, pol8, &mut state, &params, p0, &mut decision),
            LMNK_ERR_POINTER_OVERLAP
        );
        ptr::addr_of_mut!((*pol8).struct_size).write(0);
        ptr::addr_of_mut!((*par0).struct_size).write(size_of::<LmnkKernelStepParams>() as u32);
        assert_eq!(
            lmnk_kernel_step(&topo, &policy, &mut state, par0, p64, &mut decision),
            LMNK_ERR_POINTER_OVERLAP
        );
        ptr::addr_of_mut!((*par0).struct_size).write(0);
        ptr::addr_of_mut!((*d8).struct_size).write(size_of::<LmnkKernelStepDecision>() as u32);
        assert_eq!(
            lmnk_kernel_step(&topo, &policy, &mut state, &params, p0, d8),
            LMNK_ERR_POINTER_OVERLAP
        );

        // decision_out vs {topology, policy, params}
        assert_eq!(
            lmnk_kernel_step(t0, &policy, &mut state, &params, &mut pulse, d8),
            LMNK_ERR_POINTER_OVERLAP
        );
        ptr::addr_of_mut!((*pol0).struct_size).write(size_of::<LmnkKernelPolicy>() as u32);
        assert_eq!(
            lmnk_kernel_step(&topo, pol0, &mut state, &params, &mut pulse, d8),
            LMNK_ERR_POINTER_OVERLAP
        );
        ptr::addr_of_mut!((*par0).struct_size).write(size_of::<LmnkKernelStepParams>() as u32);
        assert_eq!(
            lmnk_kernel_step(&topo, &policy, &mut state, par0, &mut pulse, d8),
            LMNK_ERR_POINTER_OVERLAP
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

    // 8. Non-zero reserved bytes, Q15/Q7 bounds, unknown mode/flags, and invalid state.
    for idx in 0..3 {
        let mut p = policy;
        p.reserved[idx] = 1;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_kernel_step(&topo, &p, &mut state, &params, &mut pulse, &mut decision) },
            LMNK_ERR_INVALID_ARGUMENT
        );
    }
    let mut bad_mode_pol = policy;
    bad_mode_pol.residual.mode = 2;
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
        LMNK_ERR_POLICY_INVALID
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
    let mut bad_scope_res = params;
    bad_scope_res.scope.reserved = 1;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &policy,
                &mut state,
                &bad_scope_res,
                &mut pulse,
                &mut decision,
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
    // F-06: malformed wire encodings on `observations[p]` are rejected atomically without
    // mutating `state_inout`, while legitimate fault reports (`lacuna_code == 3` or
    // `PORT_OBS_FLAG_FAULT`) pass through to `step_kernel`.
    type ObsMutator = fn(&mut PortObservation);
    let malformed_cases: [(&str, ObsMutator); 8] = [
        ("lacuna_code=4", |o| o.lacuna_code = 4),
        ("policy_tag_unknown", |o| o.policy_tag = 0x10),
        ("restrict_mask_unknown", |o| o.restrict_mask = 0x80),
        ("obs_flags_unknown", |o| o.obs_flags = 0x80),
        ("pressure_q15_oob", |o| o.pressure_q15 = Q15_UNIT + 1),
        ("conflict_q7_oob", |o| o.conflict_q7 = Q7_MAX + 1),
        ("deficit_q7_oob", |o| o.deficit_q7 = Q7_UNIT + 1),
        ("confidence_q7_oob", |o| o.confidence_q7 = Q7_UNIT + 1),
    ];
    for (label, mutate) in malformed_cases {
        for port_idx in [0usize, 15] {
            let mut bad_obs = params;
            mutate(&mut bad_obs.observations[port_idx]);
            let before_state = state;
            let before_pulse = pulse;
            let before_dec = decision;
            assert_eq!(
                // SAFETY: Valid aligned storage; verifying atomic rejection of malformed wire obs.
                unsafe {
                    lmnk_kernel_step(
                        &topo,
                        &policy,
                        &mut state,
                        &bad_obs,
                        &mut pulse,
                        &mut decision,
                    )
                },
                LMNK_ERR_INVALID_ARGUMENT,
                "expected LMNK_ERR_INVALID_ARGUMENT for {label} at port {port_idx}"
            );
            assert_eq!(
                state, before_state,
                "state_inout mutated on {label} at port {port_idx}"
            );
            assert_eq!(pulse, before_pulse);
            assert_eq!(decision, before_dec);
        }
    }
    // Positive control: legitimate `Undefined` / `PORT_OBS_FLAG_FAULT` reports pass entry validation.
    for (lac, flags) in [(3u8, 0u8), (1u8, liminika_liminal::PORT_OBS_FLAG_FAULT)] {
        let mut fault_obs = params;
        fault_obs.observations[0].lacuna_code = lac;
        fault_obs.observations[0].obs_flags = flags;
        let mut fault_state = KernelState::new(8_192, 0);
        let mut fault_pulse = LmnkBoundaryPulse::zeroed();
        let mut fault_dec = LmnkKernelStepDecision {
            struct_size: size_of::<LmnkKernelStepDecision>() as u32,
            ..Default::default()
        };
        assert_eq!(
            // SAFETY: Valid aligned storage with legitimate wire-valid fault report.
            unsafe {
                lmnk_kernel_step(
                    &topo,
                    &policy,
                    &mut fault_state,
                    &fault_obs,
                    &mut fault_pulse,
                    &mut fault_dec,
                )
            },
            LMNK_OK
        );
        assert_ne!(
            fault_pulse.pulse_flags & liminika_liminal::PULSE_FLAG_FAULT,
            0
        );
    }
    for port_idx in [0usize, 15] {
        for bad_val in [0x0001u16, 0x0100u16] {
            let mut bad_obs_res = params;
            bad_obs_res.observations[port_idx].reserved = bad_val;
            assert_eq!(
                // SAFETY: Valid aligned storage.
                unsafe {
                    lmnk_kernel_step(
                        &topo,
                        &policy,
                        &mut state,
                        &bad_obs_res,
                        &mut pulse,
                        &mut decision,
                    )
                },
                LMNK_ERR_INVALID_ARGUMENT
            );
        }
    }
    let mut bad_load_sp = params;
    bad_load_sp.load_sample_q15 = Q15_UNIT + 1;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &policy,
                &mut state,
                &bad_load_sp,
                &mut pulse,
                &mut decision,
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_score_sp = params;
    bad_score_sp.lane_scores_q7[0] = Q7_MAX + 1;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &policy,
                &mut state,
                &bad_score_sp,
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
    for idx in 0..4 {
        let mut bad_state = state;
        bad_state.reserved[idx] = 1;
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
        // Partial overlaps (all 3 pairs, all 8B-aligned, distinct offsets).
        let tp8 = base.add(8).cast::<LmnkTraceBankStepParams>();
        ptr::addr_of_mut!((*tp8).struct_size).write(size_of::<LmnkTraceBankStepParams>() as u32);
        assert_eq!(
            lmnk_trace_bank_step(base.cast(), tp8, &mut tres),
            LMNK_ERR_POINTER_OVERLAP
        );
        let tr8 = base.add(8).cast::<LmnkTraceBankStepResult>();
        ptr::addr_of_mut!((*tr8).struct_size).write(size_of::<LmnkTraceBankStepResult>() as u32);
        assert_eq!(
            lmnk_trace_bank_step(base.cast(), &tparams, tr8),
            LMNK_ERR_POINTER_OVERLAP
        );
        let tp0 = base.cast::<LmnkTraceBankStepParams>();
        ptr::addr_of_mut!((*tp0).struct_size).write(size_of::<LmnkTraceBankStepParams>() as u32);
        assert_eq!(
            lmnk_trace_bank_step(&mut tbank, tp0, tr8),
            LMNK_ERR_POINTER_OVERLAP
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
    for idx in 0..3 {
        let mut p = tparams;
        p.reserved[idx] = 1;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_trace_bank_step(&mut tbank, &p, &mut tres) },
            LMNK_ERR_INVALID_ARGUMENT
        );
    }
    let mut bad_trecall = tparams;
    bad_trecall.op = LMNK_TRACE_OP_RECALL;
    bad_trecall.forbid_restrict = 0x80;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_trace_bank_step(&mut tbank, &bad_trecall, &mut tres) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_tdep = tparams;
    bad_tdep.op = LMNK_TRACE_OP_DEPOSIT;
    bad_tdep.restrict_mask = 0x80;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_trace_bank_step(&mut tbank, &bad_tdep, &mut tres) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_decay_unit = tparams;
    bad_decay_unit.op = LMNK_TRACE_OP_DECAY;
    bad_decay_unit.decay_shift = 0;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_trace_bank_step(&mut tbank, &bad_decay_unit, &mut tres) },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // ---- 2. BoundBank ----
    let mut bspecs = [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES];
    bspecs[0] = PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40);
    bspecs[1] = PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40);
    let mut bbank = LmnkBoundBank {
        axis_count: 0,
        reserved: [0; 3],
        specs: [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES],
        bounds: [liminika_kernel::ResourceBound::default(); LMNK_BOUND_BANK_MAX_AXES],
    };
    let bparams = LmnkBoundBankObserveParams {
        struct_size: size_of::<LmnkBoundBankObserveParams>() as u32,
        op: LMNK_BOUND_OP_INIT,
        axis_count: 2,
        reserved: [0; 3],
        specs: bspecs,
        samples_q15: [8_000, 8_000, 0, 0, 0, 0, 0, 0],
        fault_mask: 0,
        reserved_pad: [0; 3],
        reserved_tail: 0,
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
        let bp8 = base.add(8).cast::<LmnkBoundBankObserveParams>();
        ptr::addr_of_mut!((*bp8).struct_size).write(size_of::<LmnkBoundBankObserveParams>() as u32);
        assert_eq!(
            lmnk_bound_bank_observe(base.cast(), bp8, &mut bsum),
            LMNK_ERR_POINTER_OVERLAP
        );
        assert_eq!(
            lmnk_bound_bank_observe(base.cast(), &bparams, base.add(4).cast()),
            LMNK_ERR_POINTER_OVERLAP
        );
        let bp0 = base.cast::<LmnkBoundBankObserveParams>();
        ptr::addr_of_mut!((*bp0).struct_size).write(size_of::<LmnkBoundBankObserveParams>() as u32);
        assert_eq!(
            lmnk_bound_bank_observe(&mut bbank, bp0, base.add(4).cast()),
            LMNK_ERR_POINTER_OVERLAP
        );
    }
    // Invalid PhysicalBoundSpec policy (ema_shift == 0) fails with LMNK_ERR_POLICY_INVALID (-14).
    let mut bad_bound_pol = bparams;
    bad_bound_pol.specs[0].ema_shift = 0;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_bound_bank_observe(&mut bbank, &bad_bound_pol, &mut bsum) },
        LMNK_ERR_POLICY_INVALID
    );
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
        p2.reserved_pad[idx] = 1;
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
    let mut p_tail = bparams;
    p_tail.reserved_tail = 1;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_bound_bank_observe(&mut bbank, &p_tail, &mut bsum) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    // Non-zero unused tails on INIT must be rejected fail-closed.
    let mut bad_tail_spec = bparams;
    bad_tail_spec.specs[2] = PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40);
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_bound_bank_observe(&mut bbank, &bad_tail_spec, &mut bsum) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_tail_sample = bparams;
    bad_tail_sample.samples_q15[2] = 1;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_bound_bank_observe(&mut bbank, &bad_tail_sample, &mut bsum) },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // Initialize cleanly, then reject out-of-range fault_mask, axis_count mismatch, non-zero tail,
    // and corrupt bank state.
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_bound_bank_observe(&mut bbank, &bparams, &mut bsum) },
        LMNK_OK
    );
    let mut bad_obs_axis = bparams;
    bad_obs_axis.op = LMNK_BOUND_OP_OBSERVE;
    bad_obs_axis.axis_count = 3;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_bound_bank_observe(&mut bbank, &bad_obs_axis, &mut bsum) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_obs_tail = bparams;
    bad_obs_tail.op = LMNK_BOUND_OP_OBSERVE;
    bad_obs_tail.samples_q15[2] = 1;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_bound_bank_observe(&mut bbank, &bad_obs_tail, &mut bsum) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_fault = bparams;
    bad_fault.op = LMNK_BOUND_OP_OBSERVE;
    bad_fault.fault_mask = 0b0100;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_bound_bank_observe(&mut bbank, &bad_fault, &mut bsum) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    for idx in 0..3 {
        let mut bad_bbank = bbank;
        bad_bbank.reserved[idx] = 1;
        let mut ok_obs = bparams;
        ok_obs.op = LMNK_BOUND_OP_OBSERVE;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_bound_bank_observe(&mut bad_bbank, &ok_obs, &mut bsum) },
            LMNK_ERR_INVALID_STATE
        );
    }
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
        profile_kind: CONTAINER_PROFILE_STATE,
        format_minor: 0,
        timestamp_epoch_sec: 1_700_000_000,
        reserved_tail: 0,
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
        // NULL out_buf with out_capacity > 0 is rejected with LMNK_ERR_NULL_POINTER.
        assert_eq!(
            lmnk_container_write(&wp, &sec, 1, ptr::null_mut(), 64, &mut written),
            LMNK_ERR_NULL_POINTER
        );
        // NULL out_buf with out_capacity == 0 is a documented exact-size query returning LMNK_OK.
        written = 0;
        assert_eq!(
            lmnk_container_write(&wp, &sec, 1, ptr::null_mut(), 0, &mut written),
            LMNK_OK
        );
        assert_eq!(written, 192);
        // Size-query abnormal edge cases: NULL out_written, NULL sections w/ 0 vs > 0, > isize::MAX.
        assert_eq!(
            lmnk_container_write(&wp, &sec, 1, ptr::null_mut(), 0, ptr::null_mut()),
            LMNK_ERR_NULL_POINTER
        );
        written = 0;
        assert_eq!(
            lmnk_container_write(&wp, ptr::null(), 0, ptr::null_mut(), 0, &mut written),
            LMNK_OK
        );
        assert_eq!(written, 64);
        assert_eq!(
            lmnk_container_write(&wp, ptr::null(), 1, ptr::null_mut(), 0, &mut written),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_container_write(
                &wp,
                &sec,
                1,
                out_buf.0.as_mut_ptr(),
                (isize::MAX as usize).saturating_add(1),
                &mut written
            ),
            LMNK_ERR_INVALID_ARGUMENT
        );
        // Cumulative multi-section payloads exceeding MAX_CONTAINER_BYTES fail closed before slicing.
        let half_plus = [
            LmnkSectionInput {
                payload_len: (MAX_CONTAINER_BYTES / 2) + 1,
                ..sec
            },
            LmnkSectionInput {
                payload_len: (MAX_CONTAINER_BYTES / 2) + 1,
                kind: 0x0101,
                ..sec
            },
        ];
        assert_eq!(
            lmnk_container_write(
                &wp,
                half_plus.as_ptr(),
                half_plus.len(),
                out_buf.0.as_mut_ptr(),
                512,
                &mut written
            ),
            LMNK_ERR_INVALID_ARGUMENT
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
        // Oversized section payload (> MAX_CONTAINER_BYTES) rejected before forming slice.
        let huge_sec = LmnkSectionInput {
            payload_len: MAX_CONTAINER_BYTES + 1,
            ..sec
        };
        assert_eq!(
            lmnk_container_write(&wp, &huge_sec, 1, out_buf.0.as_mut_ptr(), 512, &mut written),
            LMNK_ERR_INVALID_ARGUMENT
        );

        // Non-NULL out_buf with out_capacity == 0 returns BUFFER_TOO_SMALL leaving *out_written untouched.
        written = 0x7777;
        assert_eq!(
            lmnk_container_write(&wp, &sec, 1, out_buf.0.as_mut_ptr(), 0, &mut written),
            LMNK_ERR_BUFFER_TOO_SMALL
        );
        assert_eq!(written, 0x7777);

        // section_count == 0 with sections == NULL round-trips through lmnk_container_verify.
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
        let mut empty_rep = LmnkContainerVerifyReport {
            struct_size: size_of::<LmnkContainerVerifyReport>() as u32,
            ..Default::default()
        };
        assert_eq!(
            lmnk_container_verify(out_buf.0.as_ptr(), empty_written, &mut empty_rep),
            LMNK_OK
        );
        assert_eq!(empty_rep.section_count, 0);
        assert_eq!(empty_rep.section_table_crc32, 0);
        assert_eq!(empty_rep.reserved, [0; 2]);
        assert_eq!(empty_rep.reserved_tail, 0);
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

        // Aligned partial overlaps: buf_out vs written_out, buf_out vs params, written_out vs params.
        assert_eq!(
            lmnk_container_write(&wp, &sec, 1, base, 256, base.add(8).cast()),
            LMNK_ERR_POINTER_OVERLAP
        );
        let wp8 = base.add(8).cast::<LmnkContainerWriteParams>();
        ptr::addr_of_mut!((*wp8).struct_size).write(size_of::<LmnkContainerWriteParams>() as u32);
        assert_eq!(
            lmnk_container_write(wp8, &sec, 1, base, 256, &mut written),
            LMNK_ERR_POINTER_OVERLAP
        );
        let wp0 = base.cast::<LmnkContainerWriteParams>();
        ptr::addr_of_mut!((*wp0).struct_size).write(size_of::<LmnkContainerWriteParams>() as u32);
        assert_eq!(
            lmnk_container_write(
                wp0,
                &sec,
                1,
                out_buf.0.as_mut_ptr(),
                512,
                base.add(8).cast()
            ),
            LMNK_ERR_POINTER_OVERLAP
        );
        // buf_out vs sections, written_out vs sections.
        assert_eq!(
            lmnk_container_write(&wp, base.add(16).cast(), 1, base, 256, &mut written),
            LMNK_ERR_POINTER_OVERLAP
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
            LMNK_ERR_POINTER_OVERLAP
        );
        // buf_out vs section payload, written_out vs section payload.
        let overlap_out_sec = LmnkSectionInput {
            payload: base.add(32),
            ..sec
        };
        assert_eq!(
            lmnk_container_write(&wp, &overlap_out_sec, 1, base, 256, &mut written),
            LMNK_ERR_POINTER_OVERLAP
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
            LMNK_ERR_POINTER_OVERLAP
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
    for (bad_profile, bad_minor, expected) in [
        (0u16, 0u16, LMNK_ERR_INVALID_ARGUMENT),
        (4u16, 0u16, LMNK_ERR_INVALID_ARGUMENT),
        (CONTAINER_PROFILE_STATE, 1u16, LMNK_ERR_VERSION_MISMATCH),
    ] {
        let mut bad_wp = wp;
        bad_wp.profile_kind = bad_profile;
        bad_wp.format_minor = bad_minor;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe {
                lmnk_container_write(&bad_wp, &sec, 1, out_buf.0.as_mut_ptr(), 512, &mut written)
            },
            expected
        );
    }
    let mut bad_tail_wp = wp;
    bad_tail_wp.reserved_tail = 1;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe {
            lmnk_container_write(
                &bad_tail_wp,
                &sec,
                1,
                out_buf.0.as_mut_ptr(),
                512,
                &mut written,
            )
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
    for shift in [0u32, 8, 16, 24] {
        let secs_bad_second = [
            sec,
            LmnkSectionInput {
                kind: 0x0101,
                reserved: 1u32 << shift,
                ..sec
            },
        ];
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe {
                lmnk_container_write(
                    &wp,
                    secs_bad_second.as_ptr(),
                    secs_bad_second.len(),
                    out_buf.0.as_mut_ptr(),
                    512,
                    &mut written,
                )
            },
            LMNK_ERR_INVALID_ARGUMENT
        );
    }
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
        let rep8 = arena
            .0
            .as_mut_ptr()
            .add(8)
            .cast::<LmnkContainerVerifyReport>();
        ptr::addr_of_mut!((*rep8).struct_size).write(size_of::<LmnkContainerVerifyReport>() as u32);
        assert_eq!(
            lmnk_container_verify(arena.0.as_ptr(), 128, rep8),
            LMNK_ERR_POINTER_OVERLAP
        );
        assert_eq!(
            lmnk_container_verify(ptr::null(), 0, &mut rep),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_container_verify(out_buf.0.as_ptr(), MAX_CONTAINER_BYTES + 1, &mut rep),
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

    // 5. lmnk_container_find_section: NULL, (NULL, 0), oversized cap, +1 misaligned, overlap.
    let mut view = LmnkContainerSectionView {
        struct_size: size_of::<LmnkContainerSectionView>() as u32,
        ..Default::default()
    };
    // SAFETY: Testing fail-closed checks on `lmnk_container_find_section`.
    unsafe {
        assert_eq!(
            lmnk_container_find_section(ptr::null(), written, SECTION_KIND_KERNEL_STATE, &mut view),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_container_find_section(ptr::null(), 0, SECTION_KIND_KERNEL_STATE, &mut view),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_container_find_section(
                out_buf.0.as_ptr(),
                MAX_CONTAINER_BYTES + 1,
                SECTION_KIND_KERNEL_STATE,
                &mut view
            ),
            LMNK_ERR_INVALID_ARGUMENT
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
        let view8 = arena
            .0
            .as_mut_ptr()
            .add(8)
            .cast::<LmnkContainerSectionView>();
        ptr::addr_of_mut!((*view8).struct_size).write(size_of::<LmnkContainerSectionView>() as u32);
        assert_eq!(
            lmnk_container_find_section(arena.0.as_ptr(), 128, SECTION_KIND_KERNEL_STATE, view8),
            LMNK_ERR_POINTER_OVERLAP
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
fn category6_ffi_error_atomicity_preserves_caller_outputs_byte_exact() {
    // Helper reading raw bytes of a zero-padding initialized `Copy` POD (strictly Miri-sound).
    fn pod_bytes<T: Copy>(val: &T) -> &[u8] {
        // SAFETY: All tested C-ABI PODs have zero implicit padding and are fully initialized.
        unsafe { core::slice::from_raw_parts(ptr::from_ref(val).cast::<u8>(), size_of::<T>()) }
    }

    // 1. lmnk_kernel_step: invalid `scope` (A-10) must NOT mutate `state_inout`, `pulse_out`,
    //    or `decision_out` (all pre-filled with deterministic non-zero sentinel values).
    let topo = build_valid_topology();
    let policy = build_valid_policy();
    let mut state = KernelState::new(12_345, 7);
    let state_before = state;
    let mut pulse = LmnkBoundaryPulse::zeroed();
    pulse.locality_sig = 0xDEAD_BEEF;
    let pulse_before = pulse;
    let mut decision = LmnkKernelStepDecision {
        struct_size: size_of::<LmnkKernelStepDecision>() as u32,
        resolved_port_mask: 0x1234,
        primary_lane: 5,
        ..Default::default()
    };
    let decision_before = decision;
    let mut bad_scope_params = build_valid_step_params();
    bad_scope_params.scope = ScopeFrame::new(0x0001, 0x0000, 0x8000); // bit 15 > port_count
    assert_eq!(
        // SAFETY: All pointers are valid, aligned, and disjoint.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &policy,
                &mut state,
                &bad_scope_params,
                &mut pulse,
                &mut decision,
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
    assert_eq!(pod_bytes(&state), pod_bytes(&state_before));
    assert_eq!(pod_bytes(&pulse), pod_bytes(&pulse_before));
    assert_eq!(pod_bytes(&decision), pod_bytes(&decision_before));

    // 2. lmnk_trace_bank_step: error leaves `bank_inout` and `result_out` byte-exact unchanged.
    let mut tbank = LmnkTraceBank::default();
    tbank.slots[0].id = 0x55AA_1234;
    let tbank_before = tbank;
    let mut tres = LmnkTraceBankStepResult {
        struct_size: size_of::<LmnkTraceBankStepResult>() as u32,
        id: 0x7777_8888,
        found: 1,
        ..Default::default()
    };
    let tres_before = tres;
    let bad_tp = LmnkTraceBankStepParams {
        struct_size: size_of::<LmnkTraceBankStepParams>() as u32,
        op: LMNK_TRACE_OP_RECALL,
        forbid_restrict: 0x80,
        ..Default::default()
    };
    assert_eq!(
        // SAFETY: Valid aligned disjoint pointers.
        unsafe { lmnk_trace_bank_step(&mut tbank, &bad_tp, &mut tres) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    assert_eq!(pod_bytes(&tbank), pod_bytes(&tbank_before));
    assert_eq!(pod_bytes(&tres), pod_bytes(&tres_before));

    // 3. lmnk_bound_bank_observe: error leaves `bank_inout` and `summary_out` byte-exact unchanged.
    let mut bspecs = [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES];
    bspecs[0] = PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40);
    let mut bbank = LmnkBoundBank {
        axis_count: 1,
        reserved: [0; 3],
        specs: bspecs,
        bounds: [liminika_kernel::ResourceBound::default(); LMNK_BOUND_BANK_MAX_AXES],
    };
    let bbank_before = bbank;
    let mut bsum = BoundSummary {
        min_headroom_q7: 99,
        max_deficit_q7: 11,
        bottleneck_axis: 0,
        any_ceiling_or_fault: 1,
        permit_irreversible: 0,
        reserved: [0; 3],
    };
    let bsum_before = bsum;
    let bad_bp = LmnkBoundBankObserveParams {
        struct_size: size_of::<LmnkBoundBankObserveParams>() as u32,
        op: LMNK_BOUND_OP_OBSERVE,
        axis_count: 1,
        reserved: [0; 3],
        specs: bspecs,
        samples_q15: [Q15_UNIT + 1, 0, 0, 0, 0, 0, 0, 0],
        fault_mask: 0,
        reserved_pad: [0; 3],
        reserved_tail: 0,
    };
    assert_eq!(
        // SAFETY: Valid aligned disjoint pointers.
        unsafe { lmnk_bound_bank_observe(&mut bbank, &bad_bp, &mut bsum) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    assert_eq!(pod_bytes(&bbank), pod_bytes(&bbank_before));
    assert_eq!(pod_bytes(&bsum), pod_bytes(&bsum_before));

    // 4. lmnk_container_write: error leaves `out_buf` and `out_written` byte-exact unchanged.
    let payload = [0x11u8; 16];
    let sec = LmnkSectionInput {
        payload: payload.as_ptr(),
        payload_len: payload.len(),
        kind: SECTION_KIND_KERNEL_STATE,
        flags: 0,
        reserved: 0,
    };
    let bad_wp = LmnkContainerWriteParams {
        struct_size: size_of::<LmnkContainerWriteParams>() as u32,
        container_flags: CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_PORTABLE_PACKAGE,
        topology_crc32: 0x1234_5678,
        profile_kind: CONTAINER_PROFILE_STATE,
        format_minor: 0,
        timestamp_epoch_sec: 1,
        reserved_tail: 0,
    };
    let mut out_buf = [0xA5u8; 256];
    let out_buf_before = out_buf;
    let mut written = 0x5555usize;
    assert_eq!(
        // SAFETY: Valid aligned disjoint pointers.
        unsafe {
            lmnk_container_write(
                &bad_wp,
                &sec,
                1,
                out_buf.as_mut_ptr(),
                out_buf.len(),
                &mut written,
            )
        },
        LMNK_ERR_LOCAL_CONTAMINATION
    );
    assert_eq!(out_buf, out_buf_before);
    assert_eq!(written, 0x5555usize);

    // 5B. lmnk_container_write BUFFER_TOO_SMALL (required - 1) leaves BOTH `out_buf` AND
    //     `*out_written` byte-exact intact (zero exceptions to Error Atomicity).
    let valid_wp = LmnkContainerWriteParams {
        struct_size: size_of::<LmnkContainerWriteParams>() as u32,
        container_flags: CONTAINER_FLAG_SNAPSHOT,
        topology_crc32: 0x1234_5678,
        profile_kind: CONTAINER_PROFILE_STATE,
        format_minor: 0,
        timestamp_epoch_sec: 1,
        reserved_tail: 0,
    };
    let mut small_written = 0x9999usize;
    assert_eq!(
        // SAFETY: Valid aligned disjoint pointers with capacity `191 == required - 1`.
        unsafe {
            lmnk_container_write(
                &valid_wp,
                &sec,
                1,
                out_buf.as_mut_ptr(),
                191,
                &mut small_written,
            )
        },
        LMNK_ERR_BUFFER_TOO_SMALL
    );
    assert_eq!(small_written, 0x9999usize);
    assert_eq!(out_buf, out_buf_before);

    // 6. lmnk_container_verify & lmnk_container_find_section: corrupted bytes leave outputs untouched.
    let garbage = [0xFFu8; 64];
    let mut rep = LmnkContainerVerifyReport {
        struct_size: size_of::<LmnkContainerVerifyReport>() as u32,
        topology_crc32: 0xCAFE_BABE,
        ..Default::default()
    };
    let rep_before = rep;
    assert_eq!(
        // SAFETY: Valid aligned disjoint pointers.
        unsafe { lmnk_container_verify(garbage.as_ptr(), garbage.len(), &mut rep) },
        LMNK_ERR_CONTAINER_CORRUPTED
    );
    assert_eq!(pod_bytes(&rep), pod_bytes(&rep_before));

    let mut view = LmnkContainerSectionView {
        struct_size: size_of::<LmnkContainerSectionView>() as u32,
        kind: 0x1234,
        flags: 0,
        offset: 64,
        payload_len: 16,
        reserved_tail: 0,
    };
    let view_before = view;
    assert_eq!(
        // SAFETY: Valid aligned disjoint pointers.
        unsafe {
            lmnk_container_find_section(
                garbage.as_ptr(),
                garbage.len(),
                SECTION_KIND_KERNEL_STATE,
                &mut view,
            )
        },
        LMNK_ERR_CONTAINER_CORRUPTED
    );
    assert_eq!(pod_bytes(&view), pod_bytes(&view_before));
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
    params.scope = ScopeFrame::new(1 << 0, (1 << 0) | (1 << 1), 1 << 1);
    params.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    params.observations[0].confidence_q7 = 100;
    params.observations[0].locality_sig = 0x11_22_33_44;
    params.observations[1].lacuna_code = LACUNA_CODE_INTERIOR;
    params.observations[1].confidence_q7 = 100;
    params.observations[1].locality_sig = 0x11_22_33_44;

    let mut pulse = LmnkBoundaryPulse::zeroed();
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
    assert_eq!(
        pulse.into_liminal().clearance_code(),
        CLEARANCE_CODE_OBSERVED
    );
}

#[test]
fn category8_pre10_zero_debt_reserved_role_deposit_and_size_bound_summary_checks() {
    // 1. LmnkAbiInfo reports size_bound_summary == sizeof(BoundSummary) (8) with zeroed reserved.
    let mut info = LmnkAbiInfo {
        struct_size: size_of::<LmnkAbiInfo>() as u32,
        ..Default::default()
    };
    // SAFETY: Valid aligned storage with exact `struct_size`.
    assert_eq!(unsafe { lmnk_abi_info(&mut info) }, LMNK_OK);
    assert_eq!(info.size_bound_summary, size_of::<BoundSummary>() as u32);
    assert_eq!(info.reserved_tail, 0);

    // 2. ContactLens reserved role bits and LmnkKernelStepParams.reserved_tail rejected fail-closed.
    let topo = build_valid_topology();
    let mut state = KernelState::new(8_192, 0);
    let mut pulse = LmnkBoundaryPulse::zeroed();
    let mut bad_lens_policy = build_valid_policy();
    bad_lens_policy.contact_lens.accept_roles = 0x40; // reserved bit 6
    let valid_params = build_valid_step_params();
    assert_eq!(
        // SAFETY: Valid aligned disjoint pointers.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &bad_lens_policy,
                &mut state,
                &valid_params,
                &mut pulse,
                ptr::null_mut(),
            )
        },
        LMNK_ERR_POLICY_INVALID
    );
    bad_lens_policy = build_valid_policy();
    bad_lens_policy.contact_lens.forbid_roles = 0x80; // reserved bit 7
    assert_eq!(
        // SAFETY: Valid aligned disjoint pointers.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &bad_lens_policy,
                &mut state,
                &valid_params,
                &mut pulse,
                ptr::null_mut(),
            )
        },
        LMNK_ERR_POLICY_INVALID
    );

    let mut bad_tail_params = valid_params;
    bad_tail_params.reserved_tail = 1;
    let valid_policy = build_valid_policy();
    assert_eq!(
        // SAFETY: Valid aligned disjoint pointers.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &valid_policy,
                &mut state,
                &bad_tail_params,
                &mut pulse,
                ptr::null_mut(),
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_tail_policy = valid_policy;
    bad_tail_policy.reserved_tail = 1;
    assert_eq!(
        // SAFETY: Valid aligned disjoint pointers.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &bad_tail_policy,
                &mut state,
                &valid_params,
                &mut pulse,
                ptr::null_mut(),
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_res_policy = valid_policy;
    bad_res_policy.reserved[6] = 1;
    assert_eq!(
        // SAFETY: Valid aligned disjoint pointers.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &bad_res_policy,
                &mut state,
                &valid_params,
                &mut pulse,
                ptr::null_mut(),
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // 2b. lmnk_topology_finalize: NULL, alignment, idempotency, unused tail & port_count error atomicity.
    // SAFETY: Testing fail-closed NULL and alignment on `lmnk_topology_finalize`.
    unsafe {
        assert_eq!(
            lmnk_topology_finalize(ptr::null_mut()),
            LMNK_ERR_NULL_POINTER
        );
        let mut align_raw = Aligned64([0u8; 256]);
        assert_eq!(
            lmnk_topology_finalize(align_raw.0.as_mut_ptr().add(1).cast()),
            LMNK_ERR_ALIGNMENT
        );
    }
    let mut fin_topo = build_valid_topology();
    fin_topo.valid_port_mask = 0;
    fin_topo.pinned_port_mask = 0;
    // SAFETY: Valid aligned topology finalized in place.
    assert_eq!(unsafe { lmnk_topology_finalize(&mut fin_topo) }, LMNK_OK);
    assert_eq!(fin_topo.valid_port_mask, 0b11);
    assert_eq!(fin_topo.pinned_port_mask, 0b01);
    let fin_once = fin_topo;
    // SAFETY: Idempotency check.
    assert_eq!(unsafe { lmnk_topology_finalize(&mut fin_topo) }, LMNK_OK);
    assert_eq!(fin_topo, fin_once);
    // Dirty unused port tail & dirty unused lane tail & out-of-range port_count leave input unchanged.
    let mut dirty_port_topo = fin_topo;
    dirty_port_topo.valid_port_mask = 0xFFFF;
    dirty_port_topo.ports[2].role_flags = 1;
    let dirty_port_before = dirty_port_topo;
    assert_eq!(
        // SAFETY: Valid aligned topology with dirty unused port tail.
        unsafe { lmnk_topology_finalize(&mut dirty_port_topo) },
        LMNK_ERR_TOPOLOGY_INVALID
    );
    assert_eq!(dirty_port_topo, dirty_port_before);
    let mut dirty_lane_topo = fin_topo;
    dirty_lane_topo.lanes[1].port_mask = 1;
    let dirty_lane_before = dirty_lane_topo;
    assert_eq!(
        // SAFETY: Valid aligned topology with dirty unused lane tail.
        unsafe { lmnk_topology_finalize(&mut dirty_lane_topo) },
        LMNK_ERR_TOPOLOGY_INVALID
    );
    assert_eq!(dirty_lane_topo, dirty_lane_before);
    let mut bad_pc_topo = fin_topo;
    bad_pc_topo.port_count = 17;
    let bad_pc_before = bad_pc_topo;
    assert_eq!(
        // SAFETY: Valid aligned topology with port_count > MAX_PORTS.
        unsafe { lmnk_topology_finalize(&mut bad_pc_topo) },
        LMNK_ERR_TOPOLOGY_INVALID
    );
    assert_eq!(bad_pc_topo, bad_pc_before);

    // 3. TraceBank::DEPOSIT(0, 0) on a fresh ID returns INVALID_ARGUMENT (-1), not CAPACITY_EXHAUSTED.
    let mut tbank = LmnkTraceBank::default();
    let mut tres = LmnkTraceBankStepResult {
        struct_size: size_of::<LmnkTraceBankStepResult>() as u32,
        ..Default::default()
    };
    let zero_deposit = LmnkTraceBankStepParams {
        struct_size: size_of::<LmnkTraceBankStepParams>() as u32,
        op: LMNK_TRACE_OP_DEPOSIT,
        id: 77,
        amount_q7: 0,
        floor_q7: 0,
        ..Default::default()
    };
    assert_eq!(
        // SAFETY: Valid aligned disjoint pointers.
        unsafe { lmnk_trace_bank_step(&mut tbank, &zero_deposit, &mut tres) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_tp_tail = zero_deposit;
    bad_tp_tail.op = LMNK_TRACE_OP_INIT;
    bad_tp_tail.reserved_tail = 1;
    assert_eq!(
        // SAFETY: Valid aligned disjoint pointers.
        unsafe { lmnk_trace_bank_step(&mut tbank, &bad_tp_tail, &mut tres) },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // 4. BoundBank::OBSERVE rejects non-zero `p.specs[i].reserved`.
    let mut bbank = LmnkBoundBank {
        axis_count: 1,
        reserved: [0; 3],
        specs: [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES],
        bounds: [liminika_kernel::ResourceBound::default(); LMNK_BOUND_BANK_MAX_AXES],
    };
    let mut bspecs = [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES];
    bspecs[0] = PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40);
    let mut bsum = BoundSummary::default();
    let mut bp = LmnkBoundBankObserveParams {
        struct_size: size_of::<LmnkBoundBankObserveParams>() as u32,
        op: LMNK_BOUND_OP_INIT,
        axis_count: 1,
        reserved: [0; 3],
        specs: bspecs,
        samples_q15: [4_000, 0, 0, 0, 0, 0, 0, 0],
        fault_mask: 0,
        reserved_pad: [0; 3],
        reserved_tail: 0,
    };
    // SAFETY: Valid aligned disjoint pointers.
    let init_st = unsafe { lmnk_bound_bank_observe(&mut bbank, &bp, &mut bsum) };
    assert_eq!(init_st, LMNK_OK);
    bp.op = LMNK_BOUND_OP_OBSERVE;
    bp.specs[3].reserved = 1;
    assert_eq!(
        // SAFETY: Valid aligned disjoint pointers; nested reserved byte must fail closed.
        unsafe { lmnk_bound_bank_observe(&mut bbank, &bp, &mut bsum) },
        LMNK_ERR_INVALID_ARGUMENT
    );
}

#[test]
fn category9_public_eval_lacuna_table_and_prefix_compat_error_matrix() {
    fn pod_bytes<T: Copy>(val: &T) -> &[u8] {
        // SAFETY: Tested PODs have zero implicit padding and are fully initialized.
        unsafe { core::slice::from_raw_parts(ptr::from_ref(val).cast::<u8>(), size_of::<T>()) }
    }

    let valid_eval = LmnkPublicEvalParams {
        struct_size: size_of::<LmnkPublicEvalParams>() as u32,
        locality_sig: 0x2233_4455,
        pressure_q15: 4_096,
        load_sample_q15: 4_096,
        raw_lanes4: LACUNA_CODE_INTERIOR,
        policy_tag: 0,
        restrict_mask: 0,
        conflict_q7: 4,
        deficit_q7: 2,
        confidence_q7: 96,
        external_fault: 0,
        active_mask: 0x01,
        reserved: [0; 4],
        reserved_tail: 0,
    };
    let mut pulse = LmnkBoundaryPulse::zeroed();
    pulse.locality_sig = 0xCAFE_1234;
    let pulse_before = pulse;

    // 1. lmnk_eval_public_default: NULL, misalignment, overlap, struct_size, bounds, reserved.
    // SAFETY: Testing fail-closed checks on `lmnk_eval_public_default`.
    unsafe {
        assert_eq!(
            lmnk_eval_public_default(ptr::null(), &mut pulse),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_eval_public_default(&valid_eval, ptr::null_mut()),
            LMNK_ERR_NULL_POINTER
        );
        let mut raw = Aligned64([0u8; 128]);
        let base = raw.0.as_mut_ptr();
        assert_eq!(
            lmnk_eval_public_default(base.add(1).cast(), &mut pulse),
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(
            lmnk_eval_public_default(&valid_eval, base.add(1).cast()),
            LMNK_ERR_ALIGNMENT
        );
        let ep0 = base.cast::<LmnkPublicEvalParams>();
        ptr::addr_of_mut!((*ep0).struct_size).write(size_of::<LmnkPublicEvalParams>() as u32);
        assert_eq!(
            lmnk_eval_public_default(ep0, base.add(4).cast()),
            LMNK_ERR_POINTER_OVERLAP
        );
    }
    for bad in bad_sizes::<LmnkPublicEvalParams>() {
        let mut p = valid_eval;
        p.struct_size = bad;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_eval_public_default(&p, &mut pulse) },
            LMNK_ERR_STRUCT_SIZE
        );
    }
    for idx in 0..4 {
        let mut p = valid_eval;
        p.reserved[idx] = 1;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_eval_public_default(&p, &mut pulse) },
            LMNK_ERR_INVALID_ARGUMENT
        );
    }
    let mut bad_eval_tail = valid_eval;
    bad_eval_tail.reserved_tail = 1;
    assert_eq!(
        // SAFETY: Valid aligned storage.
        unsafe { lmnk_eval_public_default(&bad_eval_tail, &mut pulse) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    for mut bad_p in [
        LmnkPublicEvalParams {
            pressure_q15: Q15_UNIT + 1,
            ..valid_eval
        },
        LmnkPublicEvalParams {
            load_sample_q15: Q15_UNIT + 1,
            ..valid_eval
        },
        LmnkPublicEvalParams {
            conflict_q7: Q7_MAX + 1,
            ..valid_eval
        },
        LmnkPublicEvalParams {
            deficit_q7: Q7_UNIT + 1,
            ..valid_eval
        },
        LmnkPublicEvalParams {
            confidence_q7: Q7_UNIT + 1,
            ..valid_eval
        },
        LmnkPublicEvalParams {
            policy_tag: 0x10,
            ..valid_eval
        },
        LmnkPublicEvalParams {
            restrict_mask: 0x80,
            ..valid_eval
        },
        LmnkPublicEvalParams {
            external_fault: 2,
            ..valid_eval
        },
        LmnkPublicEvalParams {
            active_mask: 0x00,
            ..valid_eval
        },
        LmnkPublicEvalParams {
            active_mask: 0x11,
            ..valid_eval
        },
        LmnkPublicEvalParams {
            raw_lanes4: LACUNA_CODE_EXTERIOR << 2,
            active_mask: 0x01,
            ..valid_eval
        },
    ] {
        bad_p.struct_size = size_of::<LmnkPublicEvalParams>() as u32;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_eval_public_default(&bad_p, &mut pulse) },
            LMNK_ERR_INVALID_ARGUMENT
        );
    }
    // Confidential/local/egress-blocking bits on public default surface return LOCAL_CONTAMINATION.
    for mut contam_p in [
        LmnkPublicEvalParams {
            policy_tag: POLICY_TAG_SECRET,
            ..valid_eval
        },
        LmnkPublicEvalParams {
            policy_tag: POLICY_TAG_LOCAL_ONLY,
            ..valid_eval
        },
        LmnkPublicEvalParams {
            restrict_mask: RESTRICT_LOCAL_ONLY,
            ..valid_eval
        },
        LmnkPublicEvalParams {
            restrict_mask: RESTRICT_NO_EGRESS,
            ..valid_eval
        },
    ] {
        contam_p.struct_size = size_of::<LmnkPublicEvalParams>() as u32;
        assert_eq!(
            // SAFETY: Valid aligned storage.
            unsafe { lmnk_eval_public_default(&contam_p, &mut pulse) },
            LMNK_ERR_LOCAL_CONTAMINATION
        );
    }
    // Error Atomicity: caller `pulse` must remain byte-exact untouched across all errors above.
    assert_eq!(pod_bytes(&pulse), pod_bytes(&pulse_before));

    // Caller-size-width overlap check under Case B Prefix-Compat (`caller_size = size + 32`).
    let mut ov_arena = Aligned64([0u8; 256]);
    // SAFETY: `p_ptr` claims `size_of::<LmnkPublicEvalParams>() + 32 = 56 B`, overlapping `pulse` at `+40`.
    unsafe {
        let base = ov_arena.0.as_mut_ptr();
        ptr::write(
            base.cast::<LmnkPublicEvalParams>(),
            LmnkPublicEvalParams {
                struct_size: (size_of::<LmnkPublicEvalParams>() + 32) as u32,
                ..valid_eval
            },
        );
        assert_eq!(
            lmnk_eval_public_default(base.cast(), base.add(40).cast()),
            LMNK_ERR_POINTER_OVERLAP
        );
    }

    // 2. Lacuna rule-table exports: NULL, overlap, corrupt table/filter, error atomicity.
    let valid_table = LmnkLacunaRuleTable {
        packed: *LacunaRuleTable::lossless_join().as_bytes(),
    };
    let valid_filter = LmnkRejectFilter::default();
    let mut out_code = 0xEEu8;
    let mut out_table = LmnkLacunaRuleTable { packed: [0x5A; 64] };
    let out_table_before = out_table;

    // SAFETY: Testing fail-closed NULL, overlap, and invalid code rejections.
    unsafe {
        assert_eq!(
            lmnk_lacuna_table_validate(ptr::null()),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_lacuna_table_eval(ptr::null(), 0, 0, &mut out_code),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_lacuna_table_eval(&valid_table, 0, 0, ptr::null_mut()),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_lacuna_table_apply_reject(ptr::null(), &valid_filter, &mut out_table),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_lacuna_table_apply_reject(&valid_table, ptr::null(), &mut out_table),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_lacuna_table_apply_reject(&valid_table, &valid_filter, ptr::null_mut()),
            LMNK_ERR_NULL_POINTER
        );

        let mut tbl_arena = Aligned64([0u8; 256]);
        let base = tbl_arena.0.as_mut_ptr();
        assert_eq!(
            lmnk_lacuna_table_eval(base.cast(), 0, 0, base.add(4)),
            LMNK_ERR_POINTER_OVERLAP
        );
        assert_eq!(
            lmnk_lacuna_table_apply_reject(base.cast(), &valid_filter, base.add(4).cast()),
            LMNK_ERR_POINTER_OVERLAP
        );
        assert_eq!(
            lmnk_lacuna_table_apply_reject(&valid_table, base.cast(), base.add(4).cast()),
            LMNK_ERR_POINTER_OVERLAP
        );
    }

    // Invalid reject code `3` and non-left-packed `raw_lanes4` preserve outputs byte-exact.
    let mut bad_code_filter = valid_filter;
    bad_code_filter.packed[1] = 0b00_00_00_11;
    assert_eq!(
        // SAFETY: Valid disjoint pointers.
        unsafe { lmnk_lacuna_table_apply_reject(&valid_table, &bad_code_filter, &mut out_table) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    assert_eq!(out_table, out_table_before);
    assert_eq!(
        // SAFETY: Valid disjoint pointers; inactive lane 1 non-zero under mask 0b0001 rejected.
        unsafe {
            lmnk_lacuna_table_eval(&valid_table, LACUNA_CODE_EXTERIOR << 2, 0x01, &mut out_code)
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
    assert_eq!(
        // SAFETY: Valid disjoint pointers; upper active_mask bits rejected fail-closed.
        unsafe { lmnk_lacuna_table_eval(&valid_table, 0, 0x10, &mut out_code) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    assert_eq!(
        // SAFETY: Valid disjoint pointers; active_mask=0 with non-zero lanes rejected fail-closed.
        unsafe { lmnk_lacuna_table_eval(&valid_table, LACUNA_CODE_INTERIOR, 0, &mut out_code) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    assert_eq!(out_code, 0xEE);
}

#[test]
fn category10_shadow_select_best_error_matrix_and_atomicity() {
    let mut valid = LmnkShadowSelectParams {
        struct_size: size_of::<LmnkShadowSelectParams>() as u32,
        zone_mode: SHADOW_ZONE_PUBLIC_ONLY,
        active_mask: 0x01,
        required_mask: 0x01,
        flags: 0,
        branches: [LmnkShadowBranch::default(); 4],
        reserved_tail: 0,
    };
    valid.branches[0] = LmnkShadowBranch {
        lacuna: LACUNA_CODE_INTERIOR,
        flags: 0,
        reserved: 0,
        cost: 12,
        branch_tag: 0x1020_3040,
        reserved_tail: 0,
    };

    let mut out = LmnkShadowVerdict {
        struct_size: size_of::<LmnkShadowVerdict>() as u32,
        status: 0xAA,
        outcome_lacuna: 0xBB,
        selected_slot: 0xCC,
        why_rejected_mask: 0xDD,
        selected_cost: 0x1122_3344,
        selected_branch_tag: 0x5566_7788,
        reserved_tail: 0x9999_9999_9999_9999,
    };
    let out_before = out;

    // 1. NULL pointers and alignment checks.
    // SAFETY: Testing fail-closed NULL and alignment rejection.
    unsafe {
        assert_eq!(
            lmnk_shadow_select_best(ptr::null(), &mut out),
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            lmnk_shadow_select_best(&valid, ptr::null_mut()),
            LMNK_ERR_NULL_POINTER
        );
        let mut raw = Aligned64([0u8; 192]);
        let mis_in = raw.0.as_ptr().add(1).cast::<LmnkShadowSelectParams>();
        let mis_out = raw.0.as_mut_ptr().add(1).cast::<LmnkShadowVerdict>();
        assert_eq!(
            lmnk_shadow_select_best(mis_in, &mut out),
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(lmnk_shadow_select_best(&valid, mis_out), LMNK_ERR_ALIGNMENT);
    }

    // 2. Mid-array truncation (`struct_size < 80` / `< 24`) and oversized (`> size + 256`).
    let mut bad_sz = valid;
    bad_sz.struct_size = 76;
    assert_eq!(
        // SAFETY: Testing mid-array truncation rejection.
        unsafe { lmnk_shadow_select_best(&bad_sz, &mut out) },
        LMNK_ERR_STRUCT_SIZE
    );
    bad_sz.struct_size = (size_of::<LmnkShadowSelectParams>() + 257) as u32;
    assert_eq!(
        // SAFETY: Testing oversized params `struct_size` rejection.
        unsafe { lmnk_shadow_select_best(&bad_sz, &mut out) },
        LMNK_ERR_STRUCT_SIZE
    );
    let mut bad_out_sz = out;
    bad_out_sz.struct_size = 20;
    assert_eq!(
        // SAFETY: Testing undersized output `struct_size` rejection.
        unsafe { lmnk_shadow_select_best(&valid, &mut bad_out_sz) },
        LMNK_ERR_STRUCT_SIZE
    );
    bad_out_sz.struct_size = (size_of::<LmnkShadowVerdict>() + 257) as u32;
    assert_eq!(
        // SAFETY: Testing oversized output `struct_size` rejection.
        unsafe { lmnk_shadow_select_best(&valid, &mut bad_out_sz) },
        LMNK_ERR_STRUCT_SIZE
    );

    // 3. Semantic, zone, flag, mask, and reserved-byte rejections.
    let mut arg_cases = [valid; 9];
    arg_cases[0].zone_mode = 2;
    arg_cases[1].flags = 1;
    arg_cases[2].reserved_tail = 1;
    arg_cases[3].branches[0].reserved = 1;
    arg_cases[4].branches[0].reserved_tail = 1;
    arg_cases[5].branches[3].reserved = 1;
    arg_cases[6].branches[3].reserved_tail = 1;
    arg_cases[7].active_mask = 0x11;
    arg_cases[8].branches[0].lacuna = 4;
    for bad in &arg_cases {
        assert_eq!(
            // SAFETY: Valid aligned disjoint buffers; testing fail-closed argument rejection.
            unsafe { lmnk_shadow_select_best(bad, &mut out) },
            LMNK_ERR_INVALID_ARGUMENT
        );
    }
    let mut policy_cases = [valid; 2];
    policy_cases[0].required_mask = 0x02;
    policy_cases[1].branches[0].flags = SHADOW_BRANCH_FLAG_VETOED | SHADOW_BRANCH_FLAG_MASKED;
    for bad in &policy_cases {
        assert_eq!(
            // SAFETY: Valid aligned disjoint buffers; testing fail-closed policy rejection.
            unsafe { lmnk_shadow_select_best(bad, &mut out) },
            LMNK_ERR_POLICY_INVALID
        );
    }
    let mut confined_in_public = valid;
    confined_in_public.branches[0].flags = SHADOW_BRANCH_FLAG_CONFINED;
    assert_eq!(
        // SAFETY: Valid aligned disjoint buffers; CONFINED in PublicOnly -> LOCAL_CONTAMINATION.
        unsafe { lmnk_shadow_select_best(&confined_in_public, &mut out) },
        LMNK_ERR_LOCAL_CONTAMINATION
    );

    let mut bad_inactive = valid;
    bad_inactive.branches[2].cost = 1;
    assert_eq!(
        // SAFETY: Valid aligned disjoint buffers.
        unsafe { lmnk_shadow_select_best(&bad_inactive, &mut out) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_upper_flag = valid;
    bad_upper_flag.zone_mode = SHADOW_ZONE_CONFINED;
    bad_upper_flag.branches[0].flags = 0x10;
    assert_eq!(
        // SAFETY: Valid aligned disjoint buffers.
        unsafe { lmnk_shadow_select_best(&bad_upper_flag, &mut out) },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // Error Atomicity: `out` must remain byte-exact untouched across every error above.
    assert_eq!(out, out_before);

    // 4. Case B tail overlap rejection.
    let mut ov_arena = Aligned64([0u8; 256]);
    // SAFETY: `params` claims `80 + 32 = 112 B` overlapping `out_verdict` at offset `+96`.
    unsafe {
        let base = ov_arena.0.as_mut_ptr();
        ptr::write(
            base.cast::<LmnkShadowSelectParams>(),
            LmnkShadowSelectParams {
                struct_size: (size_of::<LmnkShadowSelectParams>() + 32) as u32,
                ..valid
            },
        );
        base.add(96)
            .cast::<u32>()
            .write(size_of::<LmnkShadowVerdict>() as u32);
        assert_eq!(
            lmnk_shadow_select_best(base.cast(), base.add(96).cast()),
            LMNK_ERR_POINTER_OVERLAP
        );
    }

    // 5. Canonical 7-stage validation priority across exports with 0xA5 Error Atomicity.
    let mut sentinel_verdict = LmnkShadowVerdict {
        struct_size: 0,
        status: 0xA5,
        outcome_lacuna: 0xA5,
        selected_slot: 0xA5,
        why_rejected_mask: 0xA5,
        selected_cost: 0xA5A5_A5A5,
        selected_branch_tag: 0xA5A5_A5A5,
        reserved_tail: 0xA5A5_A5A5_A5A5_A5A5,
    };
    let sentinel_verdict_before = sentinel_verdict;
    // Stage 1 (-2) precedes Stage 3 (-4): params == NULL with verdict_out->struct_size == 0 -> -2.
    assert_eq!(
        // SAFETY: Testing Stage 1 NULL precedence over Stage 3 struct_size.
        unsafe { lmnk_shadow_select_best(ptr::null(), &mut sentinel_verdict) },
        LMNK_ERR_NULL_POINTER
    );
    assert_eq!(sentinel_verdict, sentinel_verdict_before);

    // Stage 1 (-2) precedes Stage 6 (-20) on lmnk_container_write:
    // sections == NULL (section_count == 1) + format_minor != 0 -> -2.
    let mut bad_minor_wp = LmnkContainerWriteParams {
        struct_size: size_of::<LmnkContainerWriteParams>() as u32,
        profile_kind: CONTAINER_PROFILE_STATE,
        format_minor: 1,
        ..Default::default()
    };
    let mut written_sentinel = 0xA5A5_usize;
    let mut buf_sentinel = Aligned64([0xA5u8; 128]);
    assert_eq!(
        // SAFETY: Testing Stage 1 NULL precedence over Stage 6 format_minor.
        unsafe {
            lmnk_container_write(
                &bad_minor_wp,
                ptr::null(),
                1,
                buf_sentinel.0.as_mut_ptr(),
                buf_sentinel.0.len(),
                &mut written_sentinel,
            )
        },
        LMNK_ERR_NULL_POINTER
    );
    assert_eq!(written_sentinel, 0xA5A5_usize);
    assert!(buf_sentinel.0.iter().all(|&b| b == 0xA5));

    // Stage 5 (-1) precedes Stage 6 (-20) on lmnk_container_write:
    // invalid profile_kind (0) + format_minor != 0 -> -1.
    bad_minor_wp.profile_kind = 0;
    assert_eq!(
        // SAFETY: Testing Stage 5 profile_kind precedence over Stage 6 format_minor.
        unsafe {
            lmnk_container_write(
                &bad_minor_wp,
                ptr::null(),
                0,
                buf_sentinel.0.as_mut_ptr(),
                buf_sentinel.0.len(),
                &mut written_sentinel,
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
    assert_eq!(written_sentinel, 0xA5A5_usize);
    assert!(buf_sentinel.0.iter().all(|&b| b == 0xA5));

    // Stage 1 (-2) precedes Stage 4 (-7) on lmnk_lacuna_table_apply_reject:
    // filter == NULL + base/table_out overlap -> -2.
    let mut tbl_sentinel = LmnkLacunaRuleTable { packed: [0xA5; 64] };
    let tbl_sentinel_before = tbl_sentinel;
    assert_eq!(
        // SAFETY: Testing Stage 1 NULL precedence over Stage 4 overlap.
        unsafe { lmnk_lacuna_table_apply_reject(&tbl_sentinel, ptr::null(), &mut tbl_sentinel) },
        LMNK_ERR_NULL_POINTER
    );
    assert_eq!(tbl_sentinel, tbl_sentinel_before);

    // Stage 1 (-2) precedes Stage 2 (-3), and Stage 5 (-1) precedes Stage 7 (-30) on
    // lmnk_eval_public_default.
    let mut align_arena = Aligned64([0xA5u8; 128]);
    assert_eq!(
        // SAFETY: Testing Stage 1 NULL precedence over Stage 2 misaligned pulse_out.
        unsafe { lmnk_eval_public_default(ptr::null(), align_arena.0.as_mut_ptr().add(1).cast()) },
        LMNK_ERR_NULL_POINTER
    );
    assert!(align_arena.0.iter().all(|&b| b == 0xA5));
    let bad_lanes_and_secret = LmnkPublicEvalParams {
        struct_size: size_of::<LmnkPublicEvalParams>() as u32,
        raw_lanes4: 0x05,
        active_mask: 0x01,
        policy_tag: POLICY_TAG_SECRET,
        ..Default::default()
    };
    let mut pulse_sentinel = LmnkBoundaryPulse::zeroed();
    pulse_sentinel.locality_sig = 0xA5A5_A5A5;
    let pulse_sentinel_before = pulse_sentinel;
    assert_eq!(
        // SAFETY: Testing Stage 5 Lanes4 precedence over Stage 7 confinement.
        unsafe { lmnk_eval_public_default(&bad_lanes_and_secret, &mut pulse_sentinel) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    assert_eq!(pulse_sentinel, pulse_sentinel_before);

    // Stage 5 (-1) precedes Stage 6 (-14 -> -11) on lmnk_kernel_step.
    let bad_topo = SpaceTopology::empty();
    let mut bad_pol = build_valid_policy();
    let mut bad_step = build_valid_step_params();
    bad_step.load_sample_q15 = liminika_liminal::Q15_UNIT + 1;
    let mut st_sentinel = KernelState::new(0x1234, 5);
    let st_sentinel_before = st_sentinel;
    assert_eq!(
        // SAFETY: Testing Stage 5 step_params scalar precedence over Stage 6 policy/topology.
        unsafe {
            lmnk_kernel_step(
                &bad_topo,
                &bad_pol,
                &mut st_sentinel,
                &bad_step,
                &mut pulse_sentinel,
                ptr::null_mut(),
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
    assert_eq!(st_sentinel, st_sentinel_before);
    assert_eq!(pulse_sentinel, pulse_sentinel_before);

    // Once Stage 5 is clean, Stage 6 policy (-14) precedes topology (-11).
    bad_step.load_sample_q15 = 0;
    bad_pol.bound_spec.ema_shift = 0;
    assert_eq!(
        // SAFETY: Testing Stage 6 policy precedence over topology.
        unsafe {
            lmnk_kernel_step(
                &bad_topo,
                &bad_pol,
                &mut st_sentinel,
                &bad_step,
                &mut pulse_sentinel,
                ptr::null_mut(),
            )
        },
        LMNK_ERR_POLICY_INVALID
    );
    assert_eq!(st_sentinel, st_sentinel_before);
    assert_eq!(pulse_sentinel, pulse_sentinel_before);
}

/// Mechanical 7-stage canonical validation-precedence matrix covering ALL 18 C-ABI exports with
/// `0xA5` sentinel atomicity verification and Miri Strict-Provenance-sound `+1` raw pointer
/// misalignment (never constructing `&T` or `&mut T` to misaligned storage).
#[test]
fn category12_all_18_exports_7stage_canonical_precedence_matrix() {
    let mut tested_exports = [false; 18];

    // Exports 0..3: Pure scalar / static CStr handshakes (infallible, non-null static CStr).
    assert_eq!(lmnk_abi_version_hex(), LMNK_ABI_VERSION_HEX);
    tested_exports[0] = true;
    // SAFETY: Static NUL-terminated version string.
    let ver_cstr = unsafe { CStr::from_ptr(lmnk_abi_version_string()) };
    assert!(!ver_cstr.to_bytes().is_empty());
    tested_exports[1] = true;
    assert_eq!(
        // SAFETY: Static NUL-terminated status string.
        unsafe { CStr::from_ptr(lmnk_status_to_string(LMNK_ERR_POINTER_OVERLAP)) }
            .to_str()
            .unwrap(),
        "LMNK_ERR_POINTER_OVERLAP"
    );
    tested_exports[2] = true;

    let mut mis_buf = Aligned64([0xA5u8; 512]);
    let mut sentinel_bytes = [0xA5u8; 512];
    let mis_mut_u8 = |b: &mut Aligned64<[u8; 512]>| -> *mut u8 {
        // SAFETY: Offset `1` stays strictly inside `b.0` with preserved provenance.
        unsafe { b.0.as_mut_ptr().add(1) }
    };

    // Export 3: lmnk_abi_info --Stage 1 (-2) > Stage 2 (-3) > Stage 3 (-4) > Stage 5 Case B (-1).
    {
        assert_eq!(
            // SAFETY: Testing NULL rejection.
            unsafe { lmnk_abi_info(ptr::null_mut()) },
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            // SAFETY: Testing misaligned +1 pointer with sentinel atomicity.
            unsafe { lmnk_abi_info(mis_mut_u8(&mut mis_buf).cast()) },
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(mis_buf.0, sentinel_bytes);

        let mut bad_sz = Aligned64([0xA5u8; 128]);
        bad_sz.0[..4].copy_from_slice(&0u32.to_le_bytes());
        let before = bad_sz.0;
        assert_eq!(
            // SAFETY: Aligned 128B buffer with struct_size == 0 -> -4, untouched.
            unsafe { lmnk_abi_info(bad_sz.0.as_mut_ptr().cast()) },
            LMNK_ERR_STRUCT_SIZE
        );
        assert_eq!(bad_sz.0, before);

        // Stage 3 upper-bound slack overflow (64 + 257 = 321) -> -4, untouched.
        let mut over_sz = Aligned64([0xA5u8; 128]);
        over_sz.0[..4].copy_from_slice(&((size_of::<LmnkAbiInfo>() + 257) as u32).to_le_bytes());
        let before_over = over_sz.0;
        assert_eq!(
            // SAFETY: Aligned 128B buffer with struct_size == 321 -> -4, untouched.
            unsafe { lmnk_abi_info(over_sz.0.as_mut_ptr().cast()) },
            LMNK_ERR_STRUCT_SIZE
        );
        assert_eq!(over_sz.0, before_over);

        // Output POD Case B (64 + 8 = 72): succeeds without reading uninit tail and zero-fills 64..72.
        let mut case_b_out = Aligned64([0xA5u8; 128]);
        case_b_out.0[..4].copy_from_slice(&((size_of::<LmnkAbiInfo>() + 8) as u32).to_le_bytes());
        assert_eq!(
            // SAFETY: Aligned 128B buffer carrying valid 72-byte Case B output slot.
            unsafe { lmnk_abi_info(case_b_out.0.as_mut_ptr().cast()) },
            LMNK_OK
        );
        assert!(
            case_b_out.0[size_of::<LmnkAbiInfo>()..size_of::<LmnkAbiInfo>() + 8]
                .iter()
                .all(|&b| b == 0)
        );
        tested_exports[3] = true;
    }

    // Export 4: lmnk_topology_validate --Stage 1 (-2) > Stage 2 (-3) > Stage 6 (-11).
    {
        assert_eq!(
            // SAFETY: Testing NULL rejection.
            unsafe { lmnk_topology_validate(ptr::null()) },
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            // SAFETY: Misaligned +1 pointer -> -3 before reading invalid topology bytes.
            unsafe { lmnk_topology_validate(mis_mut_u8(&mut mis_buf).cast()) },
            LMNK_ERR_ALIGNMENT
        );
        let mut invalid_topo = SpaceTopology::empty();
        invalid_topo.reserved = 1;
        assert_eq!(
            // SAFETY: Aligned invalid topology (non-zero reserved byte) -> -11.
            unsafe { lmnk_topology_validate(&invalid_topo) },
            LMNK_ERR_TOPOLOGY_INVALID
        );
        tested_exports[4] = true;
    }

    // Export 5: lmnk_topology_finalize --Stage 1 (-2) > Stage 2 (-3) > Stage 6 (-11) + atomicity.
    {
        assert_eq!(
            // SAFETY: Testing NULL rejection.
            unsafe { lmnk_topology_finalize(ptr::null_mut()) },
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            // SAFETY: Misaligned +1 pointer -> -3, sentinel untouched.
            unsafe { lmnk_topology_finalize(mis_mut_u8(&mut mis_buf).cast()) },
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(mis_buf.0, sentinel_bytes);
        let mut bad_topo = build_valid_topology();
        bad_topo.valid_port_mask = 0xA5A5;
        bad_topo.reserved = 0x5A;
        let before = bad_topo;
        assert_eq!(
            // SAFETY: Aligned invalid topology -> -11 with 0-byte mutation (valid_port_mask preserved).
            unsafe { lmnk_topology_finalize(&mut bad_topo) },
            LMNK_ERR_TOPOLOGY_INVALID
        );
        assert_eq!(bad_topo, before);
        tested_exports[5] = true;
    }

    // Export 6: lmnk_kernel_state_init --Stage 1 (-2) > Stage 2 (-3) > Stage 5 (-1) + atomicity.
    {
        // Invalid scalars + NULL -> Stage 1 (-2).
        assert_eq!(
            // SAFETY: Testing NULL precedence over invalid load/floor scalars.
            unsafe { lmnk_kernel_state_init(u16::MAX, u8::MAX, ptr::null_mut()) },
            LMNK_ERR_NULL_POINTER
        );
        // Invalid scalars + misaligned -> Stage 2 (-3).
        assert_eq!(
            // SAFETY: Testing alignment precedence over invalid load/floor scalars.
            unsafe { lmnk_kernel_state_init(u16::MAX, u8::MAX, mis_mut_u8(&mut mis_buf).cast()) },
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(mis_buf.0, sentinel_bytes);
        let mut st_sent = Aligned64([0xA5u8; size_of::<KernelState>()]);
        let before = st_sent.0;
        assert_eq!(
            // SAFETY: Aligned storage with invalid load -> Stage 5 (-1), sentinel untouched.
            unsafe { lmnk_kernel_state_init(Q15_UNIT + 1, 0, st_sent.0.as_mut_ptr().cast()) },
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(st_sent.0, before);
        tested_exports[6] = true;
    }

    // Export 7: lmnk_kernel_step --Stage 1 (-2) > 2 (-3) > 3 (-4) > 4 (-7) > 5 (-1) > 6 (-14 > -11 > -10).
    {
        let valid_topo = build_valid_topology();
        let valid_pol = build_valid_policy();
        let valid_params = build_valid_step_params();
        let mut st_sent = KernelState::new(0x1234, 7);
        let st_before = st_sent;
        let mut pulse_sent = Aligned64([0xA5u8; size_of::<LmnkBoundaryPulse>()]);
        let pulse_before = pulse_sent.0;
        let mut dec_sent = Aligned64([0xA5u8; size_of::<LmnkKernelStepDecision>()]);
        dec_sent.0[..4]
            .copy_from_slice(&(size_of::<LmnkKernelStepDecision>() as u32).to_le_bytes());
        let dec_before = dec_sent.0;

        // Stage 1 (-2) > Stage 2 (-3): topology == NULL + misaligned pulse_out -> -2.
        assert_eq!(
            // SAFETY: Testing Stage 1 precedence over Stage 2.
            unsafe {
                lmnk_kernel_step(
                    ptr::null(),
                    &valid_pol,
                    &mut st_sent,
                    &valid_params,
                    mis_mut_u8(&mut mis_buf).cast(),
                    ptr::null_mut(),
                )
            },
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(st_sent, st_before);
        assert_eq!(mis_buf.0, sentinel_bytes);

        // Stage 2 (-3) > Stage 3 (-4): misaligned optional decision_out + bad policy struct_size -> -3.
        let mut bad_pol_sz = valid_pol;
        bad_pol_sz.struct_size = 0;
        assert_eq!(
            // SAFETY: Testing Stage 2 alignment precedence over Stage 3 struct_size.
            unsafe {
                lmnk_kernel_step(
                    &valid_topo,
                    &bad_pol_sz,
                    &mut st_sent,
                    &valid_params,
                    pulse_sent.0.as_mut_ptr().cast(),
                    mis_mut_u8(&mut mis_buf).cast(),
                )
            },
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(st_sent, st_before);
        assert_eq!(pulse_sent.0, pulse_before);
        assert_eq!(mis_buf.0, sentinel_bytes);

        // Stage 3 (-4) > Stage 4 (-7): bad policy struct_size + pulse_out/decision_out overlap -> -4.
        let mut ov_arena = Aligned64([0xA5u8; 256]);
        ov_arena.0[..4]
            .copy_from_slice(&(size_of::<LmnkKernelStepDecision>() as u32).to_le_bytes());
        let ov_before = ov_arena.0;
        let ov_base = ov_arena.0.as_mut_ptr();
        assert_eq!(
            // SAFETY: Testing Stage 3 struct_size precedence over Stage 4 overlap (shared base).
            unsafe {
                lmnk_kernel_step(
                    &valid_topo,
                    &bad_pol_sz,
                    &mut st_sent,
                    &valid_params,
                    ov_base.cast(),
                    ov_base.cast(),
                )
            },
            LMNK_ERR_STRUCT_SIZE
        );
        assert_eq!(ov_arena.0, ov_before);

        // Stage 4 (-7) > Stage 5 (-1): valid struct_sizes + overlap + invalid load_sample_q15 -> -7.
        let mut bad_load_params = valid_params;
        bad_load_params.load_sample_q15 = Q15_UNIT + 1;
        let ov_base = ov_arena.0.as_mut_ptr();
        assert_eq!(
            // SAFETY: Testing Stage 4 overlap precedence over Stage 5 scalar error (shared base).
            unsafe {
                lmnk_kernel_step(
                    &valid_topo,
                    &valid_pol,
                    &mut st_sent,
                    &bad_load_params,
                    ov_base.cast(),
                    ov_base.cast(),
                )
            },
            LMNK_ERR_POINTER_OVERLAP
        );
        assert_eq!(ov_arena.0, ov_before);

        // Stage 6 internal order: topology (-11) > state (-10).
        let mut bad_topo = SpaceTopology::empty();
        bad_topo.reserved = 1;
        let mut bad_state = KernelState::new(0x1234, 0);
        bad_state.reserved = [1; 4];
        let bad_state_before = bad_state;
        assert_eq!(
            // SAFETY: Testing Stage 6 topology precedence over state validity.
            unsafe {
                lmnk_kernel_step(
                    &bad_topo,
                    &valid_pol,
                    &mut bad_state,
                    &valid_params,
                    pulse_sent.0.as_mut_ptr().cast(),
                    dec_sent.0.as_mut_ptr().cast(),
                )
            },
            LMNK_ERR_TOPOLOGY_INVALID
        );
        assert_eq!(bad_state, bad_state_before);
        assert_eq!(pulse_sent.0, pulse_before);
        assert_eq!(dec_sent.0, dec_before);

        // Stage 6 state (-10) once policy & topology are valid.
        assert_eq!(
            // SAFETY: Testing Stage 6 invalid state with sentinel atomicity.
            unsafe {
                lmnk_kernel_step(
                    &valid_topo,
                    &valid_pol,
                    &mut bad_state,
                    &valid_params,
                    pulse_sent.0.as_mut_ptr().cast(),
                    dec_sent.0.as_mut_ptr().cast(),
                )
            },
            LMNK_ERR_INVALID_STATE
        );
        assert_eq!(bad_state, bad_state_before);
        assert_eq!(pulse_sent.0, pulse_before);
        assert_eq!(dec_sent.0, dec_before);
        tested_exports[7] = true;
    }

    // Export 8: lmnk_eval_public_default --Stage 1 (-2) > 2 (-3) > 3 (-4) > 4 (-7) > 5 (-1) > 7 (-30).
    {
        let mut ov = Aligned64([0xA5u8; 128]);
        ov.0[..4].copy_from_slice(&0u32.to_le_bytes());
        let ov_before = ov.0;
        let ov_base = ov.0.as_mut_ptr();
        // Stage 3 (-4) > Stage 4 (-7).
        assert_eq!(
            // SAFETY: Overlapping aligned storage (shared base provenance) with struct_size == 0 -> -4.
            unsafe { lmnk_eval_public_default(ov_base.cast_const().cast(), ov_base.cast()) },
            LMNK_ERR_STRUCT_SIZE
        );
        assert_eq!(ov.0, ov_before);
        // Stage 4 (-7) > Stage 5 (-1) > Stage 7 (-30).
        ov.0[..4].copy_from_slice(&(size_of::<LmnkPublicEvalParams>() as u32).to_le_bytes());
        let ov_before2 = ov.0;
        let ov_base2 = ov.0.as_mut_ptr();
        assert_eq!(
            // SAFETY: Overlapping aligned storage (shared base provenance) with valid struct_size -> -7.
            unsafe { lmnk_eval_public_default(ov_base2.cast_const().cast(), ov_base2.cast()) },
            LMNK_ERR_POINTER_OVERLAP
        );
        assert_eq!(ov.0, ov_before2);
        // Input POD Case B non-zero tail (-1) precedes Stage 7 confinement (-30).
        let mut bad_in = Aligned64([0u8; 64]);
        let sz = size_of::<LmnkPublicEvalParams>();
        bad_in.0[..4].copy_from_slice(&((sz + 8) as u32).to_le_bytes());
        bad_in.0[13] = POLICY_TAG_SECRET; // Stage 7 confinement violation
        bad_in.0[sz] = 0x01; // Stage 5 non-zero Case B unknown tail
        let mut pulse_out = Aligned64([0xA5u8; size_of::<LmnkBoundaryPulse>()]);
        let pulse_before = pulse_out.0;
        assert_eq!(
            // SAFETY: Disjoint aligned Case B input with non-zero tail -> Stage 5 (-1), untouched.
            unsafe {
                lmnk_eval_public_default(bad_in.0.as_ptr().cast(), pulse_out.0.as_mut_ptr().cast())
            },
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(pulse_out.0, pulse_before);
        tested_exports[8] = true;
    }

    // Exports 9..11: lmnk_lacuna_table_{validate, eval, apply_reject}.
    {
        let valid_tbl = LmnkLacunaRuleTable {
            packed: *LacunaRuleTable::lossless_join().as_bytes(),
        };
        let bad_tbl = LmnkLacunaRuleTable { packed: [0xFF; 64] };
        let valid_flt = LmnkRejectFilter { packed: [0u8; 64] };
        let mut out_u8 = 0xA5u8;

        // Export 9: lmnk_lacuna_table_validate: Stage 1 (-2) > Stage 6 (-10).
        assert_eq!(
            // SAFETY: Testing NULL and invalid table.
            unsafe { lmnk_lacuna_table_validate(ptr::null()) },
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(
            // SAFETY: Invalid 0xFF rule table -> Stage 6 (-10).
            unsafe { lmnk_lacuna_table_validate(&bad_tbl) },
            LMNK_ERR_INVALID_STATE
        );
        tested_exports[9] = true;

        // Export 10: lmnk_lacuna_table_eval: Stage 1 (-2) > Stage 4 (-7) > Stage 5 (-1) + atomicity.
        assert_eq!(
            // SAFETY: NULL lacuna_out + invalid active_mask -> Stage 1 (-2).
            unsafe { lmnk_lacuna_table_eval(&valid_tbl, 0xFF, 0xFF, ptr::null_mut()) },
            LMNK_ERR_NULL_POINTER
        );
        let mut tbl_ov = valid_tbl;
        let tbl_ov_before = tbl_ov;
        let tbl_ptr = &raw mut tbl_ov;
        // Stage 4 (-7) > Stage 5 (-1): lacuna_out overlaps table + invalid active_mask -> -7.
        assert_eq!(
            // SAFETY: Overlapping table and lacuna_out byte (shared provenance) -> -7, table untouched.
            unsafe { lmnk_lacuna_table_eval(tbl_ptr.cast_const(), 0xFF, 0xFF, tbl_ptr.cast()) },
            LMNK_ERR_POINTER_OVERLAP
        );
        assert_eq!(tbl_ov, tbl_ov_before);
        // Stage 5 (-1) precedes Stage 6 (-10) and leaves out_u8 == 0xA5.
        assert_eq!(
            // SAFETY: Disjoint valid pointers, bad table + invalid active_mask -> -1, untouched.
            unsafe { lmnk_lacuna_table_eval(&bad_tbl, 0, 0x10, &mut out_u8) },
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(out_u8, 0xA5);
        // Stage 6 (-10) once Stage 5 active_mask is valid.
        assert_eq!(
            // SAFETY: Disjoint valid pointers, bad table + valid active_mask -> -10, untouched.
            unsafe { lmnk_lacuna_table_eval(&bad_tbl, 0, 0x01, &mut out_u8) },
            LMNK_ERR_INVALID_STATE
        );
        assert_eq!(out_u8, 0xA5);
        tested_exports[10] = true;

        // Export 11: lmnk_lacuna_table_apply_reject: Stage 1 (-2) > Stage 4 (-7) > Stage 6 (-10).
        let mut out_tbl = LmnkLacunaRuleTable { packed: [0xA5; 64] };
        let out_before = out_tbl;
        let out_tbl_ptr = &raw mut out_tbl;
        assert_eq!(
            // SAFETY: Overlap (shared provenance) + bad table -> Stage 4 (-7), untouched.
            unsafe {
                lmnk_lacuna_table_apply_reject(out_tbl_ptr.cast_const(), &valid_flt, out_tbl_ptr)
            },
            LMNK_ERR_POINTER_OVERLAP
        );
        assert_eq!(out_tbl, out_before);
        assert_eq!(
            // SAFETY: Disjoint bad table -> Stage 6 (-10), out_tbl untouched.
            unsafe { lmnk_lacuna_table_apply_reject(&bad_tbl, &valid_flt, &mut out_tbl) },
            LMNK_ERR_INVALID_STATE
        );
        assert_eq!(out_tbl, out_before);
        tested_exports[11] = true;
    }

    // Export 12: lmnk_shadow_select_best --Stage 1 (-2) > 2 (-3) > 3 (-4) > 4 (-7) > 5 (-1) > 7 (-30).
    {
        let mut ov = Aligned64([0xA5u8; 128]);
        ov.0[..4].copy_from_slice(&(size_of::<LmnkShadowSelectParams>() as u32).to_le_bytes());
        let ov_before = ov.0;
        // Stage 2 (-3) > Stage 3 (-4).
        assert_eq!(
            // SAFETY: Misaligned verdict_out + struct_size mismatch -> -3.
            unsafe {
                lmnk_shadow_select_best(ov.0.as_ptr().cast(), mis_mut_u8(&mut mis_buf).cast())
            },
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(mis_buf.0, sentinel_bytes);
        // Stage 4 (-7) > Stage 5 (-1) > Stage 7 (-30): both pointers alias `ov` (with 80B valid for
        // params and 80B valid Case B for verdict_out [24..=280]).
        let sh_base = ov.0.as_mut_ptr();
        assert_eq!(
            // SAFETY: Overlapping aligned storage (shared base provenance) -> Stage 4 (-7), untouched.
            unsafe { lmnk_shadow_select_best(sh_base.cast_const().cast(), sh_base.cast()) },
            LMNK_ERR_POINTER_OVERLAP
        );
        assert_eq!(ov.0, ov_before);
        // Stage 5 (-1) > Stage 7 (-30): unknown zone_mode/reserved + CONFINED branch in public.
        let mut bad_p = LmnkShadowSelectParams {
            struct_size: size_of::<LmnkShadowSelectParams>() as u32,
            active_mask: 0x01,
            zone_mode: SHADOW_ZONE_PUBLIC_ONLY,
            flags: 1,
            ..Default::default()
        };
        bad_p.branches[0].flags = SHADOW_BRANCH_FLAG_CONFINED;
        let mut verd = Aligned64([0xA5u8; size_of::<LmnkShadowVerdict>()]);
        verd.0[..4].copy_from_slice(&(size_of::<LmnkShadowVerdict>() as u32).to_le_bytes());
        let verd_before = verd.0;
        assert_eq!(
            // SAFETY: Stage 5 flags != 0 precedes Stage 7 zone contamination (-30).
            unsafe { lmnk_shadow_select_best(&bad_p, verd.0.as_mut_ptr().cast()) },
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(verd.0, verd_before);
        bad_p.flags = 0;
        assert_eq!(
            // SAFETY: Stage 7 zone contamination (-30) leaves verdict sentinel untouched.
            unsafe { lmnk_shadow_select_best(&bad_p, verd.0.as_mut_ptr().cast()) },
            LMNK_ERR_LOCAL_CONTAMINATION
        );
        assert_eq!(verd.0, verd_before);
        tested_exports[12] = true;
    }

    // Export 13: lmnk_trace_bank_step --Stage 1 (-2) > 2 (-3) > 3 (-4) > 4 (-7) > 5 (-1) > 6 (-10).
    {
        let mut bank = Aligned64([0xA5u8; size_of::<LmnkTraceBank>()]);
        let bank_before = bank.0;
        let mut p = LmnkTraceBankStepParams {
            struct_size: size_of::<LmnkTraceBankStepParams>() as u32,
            op: 99, // invalid op (Stage 5)
            ..Default::default()
        };
        let mut res = Aligned64([0xA5u8; size_of::<LmnkTraceBankStepResult>()]);
        res.0[..4].copy_from_slice(&(size_of::<LmnkTraceBankStepResult>() as u32).to_le_bytes());
        let res_before = res.0;

        // Stage 1 (-2) > Stage 2 (-3).
        assert_eq!(
            // SAFETY: NULL bank + misaligned result_out -> -2.
            unsafe { lmnk_trace_bank_step(ptr::null_mut(), &p, mis_mut_u8(&mut mis_buf).cast()) },
            LMNK_ERR_NULL_POINTER
        );
        // Stage 2 (-3) > Stage 3 (-4).
        let mut bad_p = p;
        bad_p.struct_size = 0;
        assert_eq!(
            // SAFETY: Misaligned result_out + struct_size == 0 -> -3.
            unsafe {
                lmnk_trace_bank_step(
                    bank.0.as_mut_ptr().cast(),
                    &bad_p,
                    mis_mut_u8(&mut mis_buf).cast(),
                )
            },
            LMNK_ERR_ALIGNMENT
        );
        assert_eq!(bank.0, bank_before);
        // Stage 4 (-7) > Stage 5 (-1).
        let mut ov = Aligned64([0xA5u8; 512]);
        ov.0[..4].copy_from_slice(&(size_of::<LmnkTraceBankStepResult>() as u32).to_le_bytes());
        let ov_before = ov.0;
        let tb_base = ov.0.as_mut_ptr();
        assert_eq!(
            // SAFETY: bank_inout aliases result_out (shared base) + invalid op -> Stage 4 (-7).
            unsafe { lmnk_trace_bank_step(tb_base.cast(), &p, tb_base.cast()) },
            LMNK_ERR_POINTER_OVERLAP
        );
        assert_eq!(ov.0, ov_before);
        // Stage 5 (-1) > Stage 6 (-10): invalid op + corrupted bank -> -1.
        assert_eq!(
            // SAFETY: Disjoint pointers, invalid op + garbage bank -> -1, sentinels untouched.
            unsafe {
                lmnk_trace_bank_step(bank.0.as_mut_ptr().cast(), &p, res.0.as_mut_ptr().cast())
            },
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(bank.0, bank_before);
        assert_eq!(res.0, res_before);
        // Stage 6 (-10): valid RECALL op on corrupted bank -> -10, sentinels untouched.
        p.op = LMNK_TRACE_OP_RECALL;
        assert_eq!(
            // SAFETY: Valid op on 0xA5 corrupted bank -> -10.
            unsafe {
                lmnk_trace_bank_step(bank.0.as_mut_ptr().cast(), &p, res.0.as_mut_ptr().cast())
            },
            LMNK_ERR_INVALID_STATE
        );
        assert_eq!(bank.0, bank_before);
        assert_eq!(res.0, res_before);
        tested_exports[13] = true;
    }

    // Export 14: lmnk_bound_bank_observe --Stage 1 (-2) > 2 (-3) > 3 (-4) > 4 (-7) > 5 (-1) > 6 (-10).
    {
        let mut bank = Aligned64([0xA5u8; size_of::<LmnkBoundBank>()]);
        let bank_before = bank.0;
        let mut p = LmnkBoundBankObserveParams {
            struct_size: size_of::<LmnkBoundBankObserveParams>() as u32,
            op: 99,
            axis_count: 1,
            reserved: [0; 3],
            specs: [ZERO_BOUND_SPEC; 8],
            samples_q15: [0; 8],
            fault_mask: 0,
            reserved_pad: [0; 3],
            reserved_tail: 0,
        };
        let mut sum = Aligned64([0xA5u8; size_of::<BoundSummary>()]);
        let sum_before = sum.0;

        // Stage 1 (-2) > Stage 2 (-3).
        assert_eq!(
            // SAFETY: NULL summary_out + misaligned bank_inout -> -2.
            unsafe {
                lmnk_bound_bank_observe(mis_mut_u8(&mut mis_buf).cast(), &p, ptr::null_mut())
            },
            LMNK_ERR_NULL_POINTER
        );
        // Stage 4 (-7) > Stage 5 (-1): bank_inout aliases summary_out + bad op -> -7.
        let bb_base = bank.0.as_mut_ptr();
        assert_eq!(
            // SAFETY: Overlapping bank and summary (shared base) + bad op -> -7.
            unsafe { lmnk_bound_bank_observe(bb_base.cast(), &p, bb_base.cast()) },
            LMNK_ERR_POINTER_OVERLAP
        );
        assert_eq!(bank.0, bank_before);
        // Stage 5 (-1) > Stage 6 (-10).
        assert_eq!(
            // SAFETY: Disjoint bad op + corrupted bank -> -1.
            unsafe {
                lmnk_bound_bank_observe(bank.0.as_mut_ptr().cast(), &p, sum.0.as_mut_ptr().cast())
            },
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(bank.0, bank_before);
        assert_eq!(sum.0, sum_before);
        // Stage 6 (-10): valid OBSERVE op on corrupted bank -> -10.
        p.op = LMNK_BOUND_OP_OBSERVE;
        p.axis_count = 0;
        assert_eq!(
            // SAFETY: Valid op on 0xA5 corrupted bank -> -10.
            unsafe {
                lmnk_bound_bank_observe(bank.0.as_mut_ptr().cast(), &p, sum.0.as_mut_ptr().cast())
            },
            LMNK_ERR_INVALID_STATE
        );
        assert_eq!(bank.0, bank_before);
        assert_eq!(sum.0, sum_before);
        tested_exports[14] = true;
    }

    // Export 15: lmnk_container_write --Stage 1..7 + nested section-payload sub-stage (-2 -> -1 -> -7).
    {
        let mut wp = LmnkContainerWriteParams {
            struct_size: size_of::<LmnkContainerWriteParams>() as u32,
            profile_kind: CONTAINER_PROFILE_STATE,
            ..Default::default()
        };
        let mut out_buf = Aligned64([0xA5u8; 256]);
        let out_before = out_buf.0;
        let mut written = 0xA5A5_usize;

        // Nested Stage 4 sub-stage: NULL payload (payload_len > 0) precedes huge payload_len
        // and precedes Stage 6 format_minor != 0.
        wp.format_minor = 1;
        let bad_null_sec = LmnkSectionInput {
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            reserved: 0,
            payload: ptr::null(),
            payload_len: MAX_CONTAINER_BYTES + 1,
        };
        assert_eq!(
            // SAFETY: Nested payload == NULL (len > 0) -> -2 before span cap and before -20.
            unsafe {
                lmnk_container_write(
                    &wp,
                    &bad_null_sec,
                    1,
                    out_buf.0.as_mut_ptr(),
                    out_buf.0.len(),
                    &mut written,
                )
            },
            LMNK_ERR_NULL_POINTER
        );
        assert_eq!(out_buf.0, out_before);
        assert_eq!(written, 0xA5A5_usize);

        // Nested payload_len > MAX_CONTAINER_BYTES precedes payload overlap & Stage 6 (-20).
        let out_base = out_buf.0.as_mut_ptr();
        let huge_sec = LmnkSectionInput {
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            reserved: 0,
            payload: out_base.cast_const(),
            payload_len: MAX_CONTAINER_BYTES + 1,
        };
        assert_eq!(
            // SAFETY: Nested span cap (shared base provenance) -> -1 before overlap and before -20.
            unsafe {
                lmnk_container_write(&wp, &huge_sec, 1, out_base, out_buf.0.len(), &mut written)
            },
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(out_buf.0, out_before);
        assert_eq!(written, 0xA5A5_usize);

        // Nested payload overlap with buf_out precedes Stage 6 (-20) and Stage 7 (-30 / -5).
        let out_base2 = out_buf.0.as_mut_ptr();
        let ov_sec = LmnkSectionInput {
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            reserved: 0,
            payload: out_base2.cast_const(),
            payload_len: 16,
        };
        assert_eq!(
            // SAFETY: Nested payload aliases buf_out (shared base provenance) -> -7 before -20.
            unsafe {
                lmnk_container_write(&wp, &ov_sec, 1, out_base2, out_buf.0.len(), &mut written)
            },
            LMNK_ERR_POINTER_OVERLAP
        );
        assert_eq!(out_buf.0, out_before);
        assert_eq!(written, 0xA5A5_usize);

        // Stage 6 (-20) precedes Stage 7 (-30 LOCAL_CONTAMINATION and -5 BUFFER_TOO_SMALL).
        let ok_payload = [7u8; 16];
        let ok_sec = LmnkSectionInput {
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            reserved: 0,
            payload: ok_payload.as_ptr(),
            payload_len: ok_payload.len(),
        };
        wp.container_flags = CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_PORTABLE_PACKAGE;
        assert_eq!(
            // SAFETY: format_minor == 1 (-20) precedes LOCAL+PORTABLE (-30) and small buffer (-5).
            unsafe {
                lmnk_container_write(&wp, &ok_sec, 1, out_buf.0.as_mut_ptr(), 16, &mut written)
            },
            LMNK_ERR_VERSION_MISMATCH
        );
        assert_eq!(out_buf.0, out_before);
        assert_eq!(written, 0xA5A5_usize);
        tested_exports[15] = true;
    }

    // Export 16: lmnk_container_verify --Stage 1 (-2) > 2 (-3) > 3 (-1 / -4) > 4 (-7) > 7 (-21).
    {
        let mut rep = Aligned64([0xA5u8; 128]);
        rep.0[..4].copy_from_slice(&(size_of::<LmnkContainerVerifyReport>() as u32).to_le_bytes());
        let rep_before = rep.0;

        // Stage 1 (-2) > Stage 2 (-3).
        assert_eq!(
            // SAFETY: NULL bytes + misaligned report_out -> -2.
            unsafe { lmnk_container_verify(ptr::null(), 64, mis_mut_u8(&mut mis_buf).cast()) },
            LMNK_ERR_NULL_POINTER
        );
        // Stage 3 (-1 span cap) precedes Stage 4 (-7 overlap).
        let rep_base = rep.0.as_mut_ptr();
        assert_eq!(
            // SAFETY: Oversized byte_len + overlapping report_out (shared base) -> -1.
            unsafe {
                lmnk_container_verify(
                    rep_base.cast_const(),
                    MAX_CONTAINER_BYTES + 1,
                    rep_base.cast(),
                )
            },
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(rep.0, rep_before);
        // Stage 4 (-7 overlap) precedes Stage 7 (-21 corrupted bytes).
        let rep_base2 = rep.0.as_mut_ptr();
        assert_eq!(
            // SAFETY: Valid span + overlapping report_out (shared base) + garbage bytes -> -7.
            unsafe { lmnk_container_verify(rep_base2.cast_const(), 64, rep_base2.cast()) },
            LMNK_ERR_POINTER_OVERLAP
        );
        assert_eq!(rep.0, rep_before);
        // Stage 7 (-21) leaves report sentinel untouched.
        let garbage = [0xFFu8; 64];
        assert_eq!(
            // SAFETY: Disjoint garbage bytes -> -21, sentinel untouched.
            unsafe {
                lmnk_container_verify(garbage.as_ptr(), garbage.len(), rep.0.as_mut_ptr().cast())
            },
            LMNK_ERR_CONTAINER_CORRUPTED
        );
        assert_eq!(rep.0, rep_before);
        tested_exports[16] = true;
    }

    // Export 17: lmnk_container_find_section --Stage 1 (-2) > 2 (-3) > 3 (-1 / -4) > 4 (-7) > 7 (-21).
    {
        let mut view = Aligned64([0xA5u8; 128]);
        view.0[..4].copy_from_slice(&(size_of::<LmnkContainerSectionView>() as u32).to_le_bytes());
        let view_before = view.0;

        // Stage 1 (-2) > Stage 2 (-3).
        assert_eq!(
            // SAFETY: NULL bytes + misaligned view_out -> -2.
            unsafe {
                lmnk_container_find_section(
                    ptr::null(),
                    64,
                    SECTION_KIND_KERNEL_STATE,
                    mis_mut_u8(&mut mis_buf).cast(),
                )
            },
            LMNK_ERR_NULL_POINTER
        );
        // Stage 3 (-1 span cap) precedes Stage 4 (-7 overlap).
        let view_base = view.0.as_mut_ptr();
        assert_eq!(
            // SAFETY: Oversized byte_len + overlapping view_out (shared base) -> -1.
            unsafe {
                lmnk_container_find_section(
                    view_base.cast_const(),
                    MAX_CONTAINER_BYTES + 1,
                    SECTION_KIND_KERNEL_STATE,
                    view_base.cast(),
                )
            },
            LMNK_ERR_INVALID_ARGUMENT
        );
        assert_eq!(view.0, view_before);
        // Stage 4 (-7 overlap) precedes Stage 7 (-21).
        let view_base2 = view.0.as_mut_ptr();
        assert_eq!(
            // SAFETY: Overlapping bytes and view_out (shared base) -> -7.
            unsafe {
                lmnk_container_find_section(
                    view_base2.cast_const(),
                    64,
                    SECTION_KIND_KERNEL_STATE,
                    view_base2.cast(),
                )
            },
            LMNK_ERR_POINTER_OVERLAP
        );
        assert_eq!(view.0, view_before);
        // Stage 7 (-21) leaves view sentinel untouched.
        let garbage = [0xEEu8; 64];
        assert_eq!(
            // SAFETY: Disjoint garbage bytes -> -21, sentinel untouched.
            unsafe {
                lmnk_container_find_section(
                    garbage.as_ptr(),
                    garbage.len(),
                    SECTION_KIND_KERNEL_STATE,
                    view.0.as_mut_ptr().cast(),
                )
            },
            LMNK_ERR_CONTAINER_CORRUPTED
        );
        assert_eq!(view.0, view_before);
        tested_exports[17] = true;
    }

    // Confirm all 18 exports were exercised with zero skipped slots.
    assert!(
        tested_exports.iter().all(|&b| b),
        "expected all 18 C-ABI exports to be covered: {tested_exports:?}"
    );
    let _ = &mut sentinel_bytes;
}
