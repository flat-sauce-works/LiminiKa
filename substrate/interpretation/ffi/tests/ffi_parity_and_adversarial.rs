// name: substrate/interpretation/ffi/tests/ffi_parity_and_adversarial.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bit-exact Rust-vs-FFI parity and adversarial input tests covering all 17 `0x0000_0A00` C-ABI
//! exports (`NULL`, unaligned raw byte-array `+1` pointers without creating invalid references,
//! bad `struct_size`, bidirectional Prefix-Compat, invalid discriminants, corrupt states, small
//! buffers, and 1-bit tamper).

use core::ffi::CStr;
use core::mem::{MaybeUninit, align_of, size_of};
use core::ptr;

use liminika_core::{
    BoundBank, BoundSummary, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE,
    CONTAINER_FLAG_SNAPSHOT, CONTAINER_FORMAT_VERSION, CONTAINER_PROFILE_STATE,
    CONTAINER_SIGNATURE, SECTION_KIND_CONTENT_HASH, SECTION_KIND_KERNEL_STATE,
    SECTION_KIND_SIGNATURE, SECTION_KIND_TRACE_BANK, TraceBank, TraceDeposit,
};
use liminika_ffi::*;
use liminika_kernel::{
    ContactLens, JunctionPolicy, KERNEL_MODE_STRICT, KernelInput, KernelMode, KernelPolicy,
    KernelState, LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, LaneSpec, PORT_ROLE_ANCHOR,
    PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
    step_kernel,
};
use liminika_liminal::{
    BoundaryPulse, ConfinedShadowFrame, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR,
    LACUNA_CODE_UNDEFINED, LACUNA_CODE_UNOBSERVED, Lacuna, LacunaRuleTable, POLICY_TAG_EGRESS_SINK,
    POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PULSE_FLAG_FAULT,
    PULSE_FLAG_NOMINAL_RETURN, PULSE_TRIGGER_FAULT, PolicyTag, PublicShadowFrame,
    REJECT_CODE_VETO_UNDEFINED, RESTRICT_LOCAL_ONLY, RESTRICT_PINNED, RejectFilter,
    SHADOW_BRANCH_FLAG_BYPASS_OK, SHADOW_BRANCH_FLAG_CONFINED, SHADOW_BRANCH_FLAG_MASKED,
    SHADOW_BRANCH_FLAG_VETOED, SHADOW_NO_SELECTION, SHADOW_STATUS_EVALUATED, SHADOW_STATUS_NOMINAL,
    SHADOW_STATUS_SKIP, SHADOW_STATUS_UNDEFINED, SHADOW_ZONE_CONFINED, SHADOW_ZONE_PUBLIC_ONLY,
    ScopeFrame, ShadowBranch, TagClause,
};

const ZERO_BOUND_SPEC: PhysicalBoundSpec = PhysicalBoundSpec {
    ceiling_q15: 0,
    floor_q15: 0,
    ema_shift: 0,
    recovery_q7: 0,
    min_headroom_q7: 0,
    reserved: 0,
};

fn build_test_topology() -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 3;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = PortSpec::new(PolicyTag::new(POLICY_TAG_SECRET), 0, 0);
    topo.ports[2] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
    topo.recompute_masks();
    topo.lane_count = 2;
    topo.lanes[0] = LaneSpec::new(0b0011, 0b0001, 95, LANE_FLAG_BYPASS_OK);
    topo.lanes[1] = LaneSpec::new(0b0111, 0b0001, 80, LANE_FLAG_EGRESS_PATH);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn build_test_policy() -> (LmnkKernelPolicy, KernelPolicy) {
    let bound_spec = PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32);
    let contact_lens = ContactLens::open(0, 0);
    let junction_policy = JunctionPolicy::with_egress_triad();
    let ffi_policy = LmnkKernelPolicy {
        struct_size: size_of::<LmnkKernelPolicy>() as u32,
        bound_spec,
        residual: LmnkResidualPolicy {
            mode: KERNEL_MODE_STRICT,
            decay_shift: 2,
            emit_cost_q7: 16,
            floor_q7: 0,
        },
        contact_lens,
        junction_policy,
        step_budget_limit: 4,
        reserved: [0; 7],
        reserved_tail: 0,
    };
    let rust_policy = KernelPolicy {
        bound_spec,
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
        contact_lens,
        junction_policy,
        step_budget_limit: 4,
    };
    (ffi_policy, rust_policy)
}

#[test]
fn handshake_exports_and_adversarial_checks() {
    assert_eq!(lmnk_abi_version_hex(), LMNK_ABI_VERSION_HEX);
    // SAFETY: `lmnk_abi_version_string` returns a static NUL-terminated ASCII C string.
    let ver = unsafe { CStr::from_ptr(lmnk_abi_version_string()) };
    assert_eq!(ver.to_str().unwrap(), "0.10.0");

    for (code, expected) in [
        (LMNK_OK, "LMNK_OK"),
        (LMNK_ERR_INVALID_ARGUMENT, "LMNK_ERR_INVALID_ARGUMENT"),
        (LMNK_ERR_BUFFER_TOO_SMALL, "LMNK_ERR_BUFFER_TOO_SMALL"),
        (LMNK_ERR_PANIC_CAUGHT, "LMNK_ERR_PANIC_CAUGHT"),
        (LMNK_ERR_NULL_POINTER, "LMNK_ERR_NULL_POINTER"),
        (LMNK_ERR_INVALID_STATE, "LMNK_ERR_INVALID_STATE"),
        (LMNK_ERR_VERSION_MISMATCH, "LMNK_ERR_VERSION_MISMATCH"),
        (LMNK_ERR_ALIGNMENT, "LMNK_ERR_ALIGNMENT"),
        (LMNK_ERR_CAPACITY_EXHAUSTED, "LMNK_ERR_CAPACITY_EXHAUSTED"),
        (LMNK_ERR_NOT_FOUND, "LMNK_ERR_NOT_FOUND"),
        (LMNK_ERR_CONTAINER_CORRUPTED, "LMNK_ERR_CONTAINER_CORRUPTED"),
        (LMNK_ERR_TOPOLOGY_INVALID, "LMNK_ERR_TOPOLOGY_INVALID"),
        (LMNK_ERR_LOCAL_CONTAMINATION, "LMNK_ERR_LOCAL_CONTAMINATION"),
        (LMNK_ERR_STRUCT_SIZE, "LMNK_ERR_STRUCT_SIZE"),
        (-9999, "LMNK_ERR_UNKNOWN"),
    ] {
        // SAFETY: `lmnk_status_to_string` always returns a static NUL-terminated C string.
        let s = unsafe { CStr::from_ptr(lmnk_status_to_string(code)) };
        assert_eq!(s.to_str().unwrap(), expected);
    }

    let mut info = LmnkAbiInfo {
        struct_size: size_of::<LmnkAbiInfo>() as u32,
        ..Default::default()
    };
    // SAFETY: `info` is valid, aligned, and has `struct_size` initialized.
    assert_eq!(unsafe { lmnk_abi_info(&mut info) }, LMNK_OK);
    assert_eq!(info.abi_version_hex, LMNK_ABI_VERSION_HEX);
    assert_eq!(info.container_signature, CONTAINER_SIGNATURE);
    assert_eq!(info.container_version_hex, CONTAINER_FORMAT_VERSION);
    assert_eq!(info.size_port_observation, 16);
    assert_eq!(info.size_boundary_pulse, 64);
    assert_eq!(info.size_space_topology, 216);
    assert_eq!(info.size_kernel_state, 20);
    assert_eq!(info.size_trace_bank, 256);
    assert_eq!(info.size_bound_bank, 132);
    assert_eq!(info.size_rule_table, 64);
    assert_eq!(info.size_bound_summary, 8);
    assert_eq!(info.reserved_tail, 0);
    assert_ne!(info.capability_flags & LMNK_CAP_ZERO_ALLOC_CORE, 0);
    assert_ne!(info.capability_flags & LMNK_CAP_ZERO_FLOAT_KERNEL, 0);
    assert_ne!(info.capability_flags & LMNK_CAP_CONTAINER_CRC32, 0);
    assert_ne!(info.capability_flags & LMNK_CAP_LACUNA_TABLE_64B, 0);

    // Adversarial: NULL, wrong struct_size, unaligned raw byte pointer (+1).
    assert_eq!(
        // SAFETY: Testing explicit fail-closed NULL check.
        unsafe { lmnk_abi_info(ptr::null_mut()) },
        LMNK_ERR_NULL_POINTER
    );
    info.struct_size = 8;
    // SAFETY: Testing explicit fail-closed `struct_size` validation.
    assert_eq!(unsafe { lmnk_abi_info(&mut info) }, LMNK_ERR_STRUCT_SIZE);

    let mut raw_bytes = [0u64; 16];
    let unaligned = raw_bytes
        .as_mut_ptr()
        .cast::<u8>()
        .wrapping_add(1)
        .cast::<LmnkAbiInfo>();
    // SAFETY: Testing explicit fail-closed alignment check before any dereference.
    assert_eq!(unsafe { lmnk_abi_info(unaligned) }, LMNK_ERR_ALIGNMENT);
}

#[test]
fn kernel_exports_match_rust_bit_exact_and_reject_adversarial_inputs() {
    let topo = build_test_topology();
    let (ffi_policy, rust_policy) = build_test_policy();

    // SAFETY: `topo` is valid and aligned.
    assert_eq!(unsafe { lmnk_topology_validate(&topo) }, LMNK_OK);
    assert_eq!(
        // SAFETY: Testing fail-closed NULL check.
        unsafe { lmnk_topology_validate(ptr::null()) },
        LMNK_ERR_NULL_POINTER
    );
    let mut bad_topo = topo;
    bad_topo.lanes[0].port_mask = 0b1000;
    assert_eq!(
        // SAFETY: `bad_topo` is valid storage with invalid lane mask.
        unsafe { lmnk_topology_validate(&bad_topo) },
        LMNK_ERR_TOPOLOGY_INVALID
    );

    let mut ffi_state = KernelState::default();
    let mut rust_state = KernelState::new(8_192, 0);
    assert_eq!(
        // SAFETY: `ffi_state` is valid aligned writable storage.
        unsafe { lmnk_kernel_state_init(8_192, 0, &mut ffi_state) },
        LMNK_OK
    );
    assert_eq!(ffi_state, rust_state);
    assert_eq!(
        // SAFETY: Testing invalid load & floor bounds.
        unsafe { lmnk_kernel_state_init(40_000, 0, &mut ffi_state) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    assert_eq!(
        // SAFETY: Testing invalid floor bound.
        unsafe { lmnk_kernel_state_init(8_192, 128, &mut ffi_state) },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // Step 1: nominal interior early return — bit-exact parity with Rust `step_kernel`.
    let mut rust_input = KernelInput::empty();
    rust_input.scope = ScopeFrame::new(0b0001, 0b0001, 0b0010);
    rust_input.load_sample_q15 = 8_192;
    rust_input.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    rust_input.observations[0].confidence_q7 = 100;

    let ffi_params = LmnkKernelStepParams {
        struct_size: size_of::<LmnkKernelStepParams>() as u32,
        scope: rust_input.scope,
        observations: rust_input.observations,
        load_sample_q15: rust_input.load_sample_q15,
        external_fault: 0,
        reserved: 0,
        lane_scores_q7: rust_input.lane_scores_q7,
        reserved_tail: 0,
    };
    let mut ffi_pulse = LmnkBoundaryPulse::zeroed();
    let mut ffi_dec = LmnkKernelStepDecision {
        struct_size: size_of::<LmnkKernelStepDecision>() as u32,
        ..Default::default()
    };

    let rust_dec = step_kernel(&topo, &rust_policy, &mut rust_state, &rust_input);
    assert_eq!(
        // SAFETY: All pointers are valid, aligned, and non-overlapping.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &ffi_policy,
                &mut ffi_state,
                &ffi_params,
                &mut ffi_pulse,
                &mut ffi_dec,
            )
        },
        LMNK_OK
    );
    assert_eq!(ffi_pulse.into_liminal(), rust_dec.pulse);
    assert_eq!(ffi_state, rust_state);
    assert_ne!(
        ffi_dec.decision_flags & LMNK_DECISION_FLAG_EARLY_NOMINAL_RETURN,
        0
    );
    assert_ne!(ffi_dec.decision_flags & LMNK_DECISION_FLAG_BYPASS_OK, 0);
    assert_eq!(ffi_dec.reserved, [0; 3]);
    assert_ne!(ffi_pulse.pulse_flags & PULSE_FLAG_NOMINAL_RETURN, 0);

    // Step 2: TAINTED_EGRESS_TRIAD veto parity (even when lane 1 has higher dynamic score).
    rust_input.scope = ScopeFrame::new(0b0001, 0b0011, 0b0100);
    rust_input.lane_scores_q7[1] = 120;
    rust_input.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
    rust_input.observations[1].policy_tag = POLICY_TAG_UNTRUSTED_IN;
    rust_input.observations[1].confidence_q7 = 96;
    let ffi_params_taint = LmnkKernelStepParams {
        scope: rust_input.scope,
        observations: rust_input.observations,
        lane_scores_q7: rust_input.lane_scores_q7,
        ..ffi_params
    };
    let rust_dec2 = step_kernel(&topo, &rust_policy, &mut rust_state, &rust_input);
    assert_eq!(
        // SAFETY: All pointers are valid, aligned, and non-overlapping.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &ffi_policy,
                &mut ffi_state,
                &ffi_params_taint,
                &mut ffi_pulse,
                &mut ffi_dec,
            )
        },
        LMNK_OK
    );
    assert_eq!(ffi_pulse.into_liminal(), rust_dec2.pulse);
    assert_eq!(ffi_pulse.selected_port_mask & 0b0100, 0);

    // Step 3: external_fault = 1 with NULL optional decision_out.
    let ffi_params_fault = LmnkKernelStepParams {
        external_fault: 1,
        ..ffi_params_taint
    };
    assert_eq!(
        // SAFETY: `decision_out` is intentionally NULL (optional); other pointers are valid.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &ffi_policy,
                &mut ffi_state,
                &ffi_params_fault,
                &mut ffi_pulse,
                ptr::null_mut(),
            )
        },
        LMNK_OK
    );
    assert_ne!(ffi_pulse.pulse_flags & PULSE_FLAG_FAULT, 0);
    assert_eq!(ffi_pulse.trigger_code, PULSE_TRIGGER_FAULT);

    // Adversarial: invalid mode enum discriminant (99 -> LMNK_ERR_POLICY_INVALID), invalid
    // external_fault (2), unaligned pulse.
    let mut bad_policy = ffi_policy;
    bad_policy.residual.mode = 99;
    assert_eq!(
        // SAFETY: Testing invalid mode code rejection without creating an invalid Rust enum.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &bad_policy,
                &mut ffi_state,
                &ffi_params,
                &mut ffi_pulse,
                ptr::null_mut(),
            )
        },
        LMNK_ERR_POLICY_INVALID
    );

    let bad_fault_params = LmnkKernelStepParams {
        external_fault: 2,
        ..ffi_params
    };
    assert_eq!(
        // SAFETY: Testing invalid boolean sentinel value (> 1).
        unsafe {
            lmnk_kernel_step(
                &topo,
                &ffi_policy,
                &mut ffi_state,
                &bad_fault_params,
                &mut ffi_pulse,
                ptr::null_mut(),
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );

    let mut pulse_backing = [LmnkBoundaryPulse::zeroed(); 2];
    let unaligned_pulse = pulse_backing
        .as_mut_ptr()
        .cast::<u8>()
        .wrapping_add(1)
        .cast::<LmnkBoundaryPulse>();
    assert_eq!(
        // SAFETY: Testing natural 4-byte alignment rejection before dereference.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &ffi_policy,
                &mut ffi_state,
                &ffi_params,
                unaligned_pulse,
                ptr::null_mut(),
            )
        },
        LMNK_ERR_ALIGNMENT
    );
}

#[test]
fn state_banks_exports_match_rust_and_reject_invalid_ops_and_corrupt_state() {
    // 1. TraceBank<16>
    let mut tbank = LmnkTraceBank::default();
    let mut rust_tbank = TraceBank::<16>::empty();
    let mut tp = LmnkTraceBankStepParams {
        struct_size: size_of::<LmnkTraceBankStepParams>() as u32,
        op: LMNK_TRACE_OP_INIT,
        ..Default::default()
    };
    let mut tr = LmnkTraceBankStepResult {
        struct_size: size_of::<LmnkTraceBankStepResult>() as u32,
        ..Default::default()
    };
    assert_eq!(
        // SAFETY: All pointers are valid and aligned.
        unsafe { lmnk_trace_bank_step(&mut tbank, &tp, &mut tr) },
        LMNK_OK
    );

    // Fill all 16 slots with pinned entries, then confirm 17th fails with CAPACITY_EXHAUSTED.
    tp.op = LMNK_TRACE_OP_DEPOSIT;
    tp.restrict_mask = RESTRICT_PINNED;
    tp.amount_q7 = 50;
    tp.floor_q7 = 20;
    for idx in 0..16u32 {
        tp.id = idx + 1;
        tp.locality_sig = 0xAA_BB_00_00 | idx;
        assert_eq!(
            // SAFETY: All pointers are valid and aligned.
            unsafe { lmnk_trace_bank_step(&mut tbank, &tp, &mut tr) },
            LMNK_OK
        );
        let _ = rust_tbank.deposit(TraceDeposit {
            id: tp.id,
            locality_sig: tp.locality_sig,
            policy_tag: PolicyTag::NONE,
            restrict_mask: tp.restrict_mask,
            amount_q7: tp.amount_q7,
            floor_q7: tp.floor_q7,
        });
    }
    assert_eq!(tr.pinned_count, 16);
    tp.id = 999;
    assert_eq!(
        // SAFETY: Testing capacity exhaustion when all 16 slots are pinned.
        unsafe { lmnk_trace_bank_step(&mut tbank, &tp, &mut tr) },
        LMNK_ERR_CAPACITY_EXHAUSTED
    );
    for (i, slot) in tbank.slots.iter().enumerate() {
        assert_eq!(*slot, *rust_tbank.get(i).unwrap());
    }

    // Invalid op tag and dirty state rejection.
    tp.op = 99;
    assert_eq!(
        // SAFETY: Testing fail-closed unknown op tag.
        unsafe { lmnk_trace_bank_step(&mut tbank, &tp, &mut tr) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    tbank.slots[0].flags = 0x80;
    tp.op = LMNK_TRACE_OP_DECAY;
    tp.decay_shift = 2;
    assert_eq!(
        // SAFETY: Testing fail-closed corrupt state validation.
        unsafe { lmnk_trace_bank_step(&mut tbank, &tp, &mut tr) },
        LMNK_ERR_INVALID_STATE
    );

    // Filtered RECALL (`forbid_tags` / `forbid_restrict`) parity on a fresh TraceBank.
    let mut ftbank = LmnkTraceBank::default();
    let secret_dep = LmnkTraceBankStepParams {
        struct_size: size_of::<LmnkTraceBankStepParams>() as u32,
        op: LMNK_TRACE_OP_DEPOSIT,
        id: 10,
        locality_sig: 0x1122_3344,
        policy_tag: POLICY_TAG_SECRET,
        restrict_mask: RESTRICT_LOCAL_ONLY,
        amount_q7: 96,
        floor_q7: 0,
        ..Default::default()
    };
    let pub_dep = LmnkTraceBankStepParams {
        id: 11,
        policy_tag: 0,
        restrict_mask: 0,
        amount_q7: 48,
        ..secret_dep
    };
    // SAFETY: All pointers are valid and aligned.
    unsafe {
        assert_eq!(
            lmnk_trace_bank_step(&mut ftbank, &secret_dep, &mut tr),
            LMNK_OK
        );
        assert_eq!(
            lmnk_trace_bank_step(&mut ftbank, &pub_dep, &mut tr),
            LMNK_OK
        );
    }
    let filtered_recall = LmnkTraceBankStepParams {
        struct_size: size_of::<LmnkTraceBankStepParams>() as u32,
        op: LMNK_TRACE_OP_RECALL,
        locality_sig: 0x1122_3344,
        sig_band_mask: 0xFFFF_FFFF,
        threshold_q7: 16,
        emit_cost_q7: 8,
        forbid_tags: POLICY_TAG_SECRET,
        forbid_restrict: RESTRICT_LOCAL_ONLY,
        ..Default::default()
    };
    assert_eq!(
        // SAFETY: All pointers are valid and aligned.
        unsafe { lmnk_trace_bank_step(&mut ftbank, &filtered_recall, &mut tr) },
        LMNK_OK
    );
    assert_eq!(tr.found, 1);
    assert_eq!(tr.id, 11);

    // 2. BoundBank<1..=8>
    let mut bspecs = [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES];
    bspecs[0] = PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40);
    bspecs[1] = PhysicalBoundSpec::new(20_000, 1_000, 2, 16, 40);
    let mut bbank = LmnkBoundBank {
        axis_count: 0,
        reserved: [0; 3],
        specs: [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES],
        bounds: [liminika_kernel::ResourceBound::default(); LMNK_BOUND_BANK_MAX_AXES],
    };
    let mut bp = LmnkBoundBankObserveParams {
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
    let mut rust_bbank = BoundBank::new([bp.specs[0], bp.specs[1]], [8_000, 8_000]).unwrap();
    let mut bsum = BoundSummary::default();
    assert_eq!(
        // SAFETY: Valid aligned pointers.
        unsafe { lmnk_bound_bank_observe(&mut bbank, &bp, &mut bsum) },
        LMNK_OK
    );
    assert_eq!(bsum, rust_bbank.summary());

    bp.op = LMNK_BOUND_OP_OBSERVE;
    bp.samples_q15[0] = 30_000;
    bp.samples_q15[1] = 10_000;
    bp.fault_mask = 0b10;
    assert_eq!(
        // SAFETY: Valid aligned pointers.
        unsafe { lmnk_bound_bank_observe(&mut bbank, &bp, &mut bsum) },
        LMNK_OK
    );
    assert_eq!(
        bsum,
        rust_bbank.observe_all(&[30_000, 10_000], &[false, true])
    );

    // Out-of-range fault bit for 2-axis bank rejected fail-closed.
    bp.fault_mask = 0b100;
    assert_eq!(
        // SAFETY: Testing invalid fault_mask bit beyond `axis_count`.
        unsafe { lmnk_bound_bank_observe(&mut bbank, &bp, &mut bsum) },
        LMNK_ERR_INVALID_ARGUMENT
    );
}

#[test]
fn container_exports_enforce_crc_namespaces_local_isolation_and_provenance() {
    let sec_state = [0x11u8; 20];
    let sec_b3 = [0x33u8; 32];
    let sec_sig = [0x55u8; 64];
    let sec_custom = b"custom-runtime-ext";

    let inputs = [
        LmnkSectionInput {
            payload: sec_state.as_ptr(),
            payload_len: sec_state.len(),
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            reserved: 0,
        },
        LmnkSectionInput {
            payload: sec_b3.as_ptr(),
            payload_len: sec_b3.len(),
            kind: SECTION_KIND_CONTENT_HASH,
            flags: 0,
            reserved: 0,
        },
        LmnkSectionInput {
            payload: sec_sig.as_ptr(),
            payload_len: sec_sig.len(),
            kind: SECTION_KIND_SIGNATURE,
            flags: 0,
            reserved: 0,
        },
        LmnkSectionInput {
            payload: sec_custom.as_ptr(),
            payload_len: sec_custom.len(),
            kind: 0x0400,
            flags: 0,
            reserved: 0,
        },
    ];

    let mut wp = LmnkContainerWriteParams {
        struct_size: size_of::<LmnkContainerWriteParams>() as u32,
        container_flags: CONTAINER_FLAG_SNAPSHOT,
        topology_crc32: 0xCAFE_BABE,
        profile_kind: CONTAINER_PROFILE_STATE,
        format_minor: 0,
        timestamp_epoch_sec: 1_700_000_000,
        reserved_tail: 0,
    };

    // Exact size-query returns LMNK_OK with required size; undersized non-NULL buffer returns
    // BUFFER_TOO_SMALL while leaving BOTH `tiny` and `small_written` completely unchanged.
    let mut required = 0usize;
    assert_eq!(
        // SAFETY: Testing exact required-size query (`NULL`, `0`) -> `LMNK_OK`.
        unsafe {
            lmnk_container_write(
                &wp,
                inputs.as_ptr(),
                inputs.len(),
                ptr::null_mut(),
                0,
                &mut required,
            )
        },
        LMNK_OK
    );
    assert_eq!(required % 64, 0);
    let mut tiny = [0xA5u8; 64];
    let tiny_before = tiny;
    let mut small_written = 0x1234usize;
    assert_eq!(
        // SAFETY: Testing undersized non-NULL buffer -> `BUFFER_TOO_SMALL`, 0 bytes modified.
        unsafe {
            lmnk_container_write(
                &wp,
                inputs.as_ptr(),
                inputs.len(),
                tiny.as_mut_ptr(),
                tiny.len(),
                &mut small_written,
            )
        },
        LMNK_ERR_BUFFER_TOO_SMALL
    );
    assert_eq!(tiny, tiny_before);
    assert_eq!(small_written, 0x1234usize);

    let mut buf = [0u8; 1024];
    let mut written = 0usize;
    assert_eq!(
        // SAFETY: All pointers are valid and `buf.len() >= required`.
        unsafe {
            lmnk_container_write(
                &wp,
                inputs.as_ptr(),
                inputs.len(),
                buf.as_mut_ptr(),
                buf.len(),
                &mut written,
            )
        },
        LMNK_OK
    );
    assert_eq!(written, required);

    let mut rep = LmnkContainerVerifyReport {
        struct_size: size_of::<LmnkContainerVerifyReport>() as u32,
        ..Default::default()
    };
    assert_eq!(
        // SAFETY: `buf[..written]` is a valid encoded container.
        unsafe { lmnk_container_verify(buf.as_ptr(), written, &mut rep) },
        LMNK_OK
    );
    assert_eq!(rep.signature, CONTAINER_SIGNATURE);
    assert_eq!(rep.version, CONTAINER_FORMAT_VERSION);
    assert_eq!(rep.section_count, 4);
    assert_eq!(rep.profile_kind, CONTAINER_PROFILE_STATE);
    assert_eq!(rep.format_minor, 0);
    assert_eq!(rep.header_reserved, 0);
    assert_eq!(rep.topology_crc32, 0xCAFE_BABE);
    assert_ne!(rep.section_table_crc32, 0);

    // Pointer-free 24 B section lookup verifies `(offset, payload_len)` postconditions.
    let mut view = LmnkContainerSectionView {
        struct_size: size_of::<LmnkContainerSectionView>() as u32,
        ..Default::default()
    };
    assert_eq!(
        // SAFETY: Valid container and view output.
        unsafe {
            lmnk_container_find_section(buf.as_ptr(), written, SECTION_KIND_CONTENT_HASH, &mut view)
        },
        LMNK_OK
    );
    assert_eq!(view.offset % 64, 0);
    assert_eq!(view.payload_len, 32);
    assert_eq!(view.reserved_tail, 0);
    let found_slice = &buf[view.offset as usize..(view.offset + view.payload_len) as usize];
    assert_eq!(found_slice, &sec_b3);

    // Absent section returns LMNK_ERR_NOT_FOUND and leaves `view` completely unchanged.
    let prev_view = view;
    assert_eq!(
        // SAFETY: Valid container and view output.
        unsafe {
            lmnk_container_find_section(buf.as_ptr(), written, SECTION_KIND_TRACE_BANK, &mut view)
        },
        LMNK_ERR_NOT_FOUND
    );
    assert_eq!(view, prev_view);

    // 0-section empty container accepts NULL `sections` pointer.
    let mut empty_buf = [0u8; 64];
    let mut empty_written = 0usize;
    assert_eq!(
        // SAFETY: `section_count == 0` allows NULL `sections`.
        unsafe {
            lmnk_container_write(
                &wp,
                ptr::null(),
                0,
                empty_buf.as_mut_ptr(),
                empty_buf.len(),
                &mut empty_written,
            )
        },
        LMNK_OK
    );
    assert_eq!(empty_written, 64);

    // 1-bit tamper -> LMNK_ERR_CONTAINER_CORRUPTED.
    let mut tampered = buf;
    tampered[256] ^= 0x01;
    assert_eq!(
        // SAFETY: Valid slice with 1-bit flip.
        unsafe { lmnk_container_verify(tampered.as_ptr(), written, &mut rep) },
        LMNK_ERR_CONTAINER_CORRUPTED
    );

    // Legacy v0.7/v0.8 version mismatch -> LMNK_ERR_VERSION_MISMATCH.
    let mut old_ver = buf;
    old_ver[4..8].copy_from_slice(&0x0000_0700u32.to_le_bytes());
    assert_eq!(
        // SAFETY: Valid slice with legacy v0.7/v0.8 version.
        unsafe { lmnk_container_verify(old_ver.as_ptr(), written, &mut rep) },
        LMNK_ERR_VERSION_MISMATCH
    );

    // LOCAL | PORTABLE_PACKAGE -> LMNK_ERR_LOCAL_CONTAMINATION (even with small output buffer).
    wp.container_flags = CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_PORTABLE_PACKAGE;
    assert_eq!(
        // SAFETY: Testing local/portable double hard-reject before buffer-size check.
        unsafe {
            lmnk_container_write(
                &wp,
                inputs.as_ptr(),
                1,
                tiny.as_mut_ptr(),
                tiny.len(),
                &mut written,
            )
        },
        LMNK_ERR_LOCAL_CONTAMINATION
    );
    assert_eq!(
        // SAFETY: Testing local/portable double hard-reject with ample output buffer.
        unsafe {
            lmnk_container_write(
                &wp,
                inputs.as_ptr(),
                1,
                buf.as_mut_ptr(),
                buf.len(),
                &mut written,
            )
        },
        LMNK_ERR_LOCAL_CONTAMINATION
    );

    // Unknown container_flags bit -> LMNK_ERR_INVALID_ARGUMENT (even with small output buffer).
    wp.container_flags = 1u32 << 31;
    assert_eq!(
        // SAFETY: Testing unknown container flag rejection before buffer-size check.
        unsafe {
            lmnk_container_write(
                &wp,
                inputs.as_ptr(),
                1,
                tiny.as_mut_ptr(),
                tiny.len(),
                &mut written,
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // Overlapping `buf_out` and section payload -> LMNK_ERR_POINTER_OVERLAP without aliasing UB.
    wp.container_flags = CONTAINER_FLAG_SNAPSHOT;
    let mut alias_buf = [0xABu8; 256];
    let alias_base = alias_buf.as_mut_ptr();
    let alias_input = LmnkSectionInput {
        payload: alias_base.wrapping_add(16).cast_const(),
        payload_len: 32,
        kind: SECTION_KIND_KERNEL_STATE,
        flags: 0,
        reserved: 0,
    };
    assert_eq!(
        // SAFETY: `alias_input.payload` intentionally aliases `alias_buf`; FFI rejects before
        // forming `&mut` references.
        unsafe {
            lmnk_container_write(
                &wp,
                &alias_input,
                1,
                alias_base,
                alias_buf.len(),
                &mut written,
            )
        },
        LMNK_ERR_POINTER_OVERLAP
    );

    // Overlapping `bytes` and `report_out`/`view_out` -> LMNK_ERR_POINTER_OVERLAP without UB.
    let mut rep_alias = LmnkContainerVerifyReport {
        struct_size: size_of::<LmnkContainerVerifyReport>() as u32,
        ..Default::default()
    };
    let rep_mut = ptr::from_mut(&mut rep_alias);
    let rep_bytes_ptr = rep_mut.cast::<u8>().cast_const();
    assert_eq!(
        // SAFETY: Testing fail-closed overlap rejection before forming `&mut`.
        unsafe {
            lmnk_container_verify(
                rep_bytes_ptr,
                size_of::<LmnkContainerVerifyReport>(),
                rep_mut,
            )
        },
        LMNK_ERR_POINTER_OVERLAP
    );
    let mut view_alias = LmnkContainerSectionView {
        struct_size: size_of::<LmnkContainerSectionView>() as u32,
        ..Default::default()
    };
    let view_mut = ptr::from_mut(&mut view_alias);
    let view_bytes_ptr = view_mut.cast::<u8>().cast_const();
    assert_eq!(
        // SAFETY: Testing fail-closed overlap rejection before forming `&mut`.
        unsafe {
            lmnk_container_find_section(
                view_bytes_ptr,
                size_of::<LmnkContainerSectionView>(),
                SECTION_KIND_KERNEL_STATE,
                view_mut,
            )
        },
        LMNK_ERR_POINTER_OVERLAP
    );

    // Verify natural C-ABI alignment invariants (all C-ABI PODs align <= 8 B).
    assert!(align_of::<LmnkAbiInfo>().is_power_of_two());
    assert_eq!(align_of::<BoundaryPulse>(), 64);
    assert_eq!(align_of::<LmnkBoundaryPulse>(), 4);
    assert_eq!(align_of::<LmnkBoundBank>(), 2);
    assert_eq!(align_of::<LmnkLacunaRuleTable>(), 1);
    assert_eq!(align_of::<LmnkRejectFilter>(), 1);
    assert_eq!(align_of::<LmnkPublicEvalParams>(), align_of::<u64>());
    assert_eq!(size_of::<LmnkPublicEvalParams>(), 32);
}

#[test]
fn uninit_outputs_and_overlapping_pointers_are_sound_under_miri() {
    // 1. lmnk_abi_info with uninitialized output except leading `struct_size`.
    let mut abi_uninit = MaybeUninit::<LmnkAbiInfo>::uninit();
    // SAFETY: Writing `struct_size` to the leading field of `LmnkAbiInfo` initializes the field
    // read by `lmnk_abi_info` before it writes the full struct.
    unsafe {
        ptr::addr_of_mut!((*abi_uninit.as_mut_ptr()).struct_size)
            .write(size_of::<LmnkAbiInfo>() as u32);
    }
    assert_eq!(
        // SAFETY: `abi_uninit` is valid, aligned, and has `struct_size` initialized.
        unsafe { lmnk_abi_info(abi_uninit.as_mut_ptr()) },
        LMNK_OK
    );
    // SAFETY: `lmnk_abi_info` succeeded and initialized the entire `LmnkAbiInfo` struct.
    let abi_info = unsafe { abi_uninit.assume_init() };
    assert_eq!(abi_info.abi_version_hex, LMNK_ABI_VERSION_HEX);

    // 2. Kernel init + step into completely uninitialized outputs, plus overlap rejection.
    let topo = build_test_topology();
    let (ffi_policy, _rust_policy) = build_test_policy();
    let mut kstate_uninit = MaybeUninit::<KernelState>::uninit();
    assert_eq!(
        // SAFETY: `kstate_uninit` is valid and aligned for `KernelState`.
        unsafe { lmnk_kernel_state_init(8_192, 0, kstate_uninit.as_mut_ptr()) },
        LMNK_OK
    );
    // SAFETY: `lmnk_kernel_state_init` initialized `kstate_uninit`.
    let mut kstate = unsafe { kstate_uninit.assume_init() };

    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::new(0b0011, 0b0001, 0);
    input.load_sample_q15 = 6_000;
    input.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    input.observations[0].confidence_q7 = 100;
    let params = LmnkKernelStepParams {
        struct_size: size_of::<LmnkKernelStepParams>() as u32,
        scope: input.scope,
        observations: input.observations,
        load_sample_q15: input.load_sample_q15,
        external_fault: 0,
        reserved: 0,
        lane_scores_q7: input.lane_scores_q7,
        reserved_tail: 0,
    };
    let mut pulse_uninit = MaybeUninit::<LmnkBoundaryPulse>::uninit();
    let mut dec_uninit = MaybeUninit::<LmnkKernelStepDecision>::uninit();
    // SAFETY: Initialize only the leading `struct_size` field of `dec_uninit`.
    unsafe {
        ptr::addr_of_mut!((*dec_uninit.as_mut_ptr()).struct_size)
            .write(size_of::<LmnkKernelStepDecision>() as u32);
    }
    assert_eq!(
        // SAFETY: All pointers are valid, aligned, and non-overlapping.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &ffi_policy,
                &mut kstate,
                &params,
                pulse_uninit.as_mut_ptr(),
                dec_uninit.as_mut_ptr(),
            )
        },
        LMNK_OK
    );
    // SAFETY: `lmnk_kernel_step` initialized both `pulse_uninit` and `dec_uninit`.
    let pulse = unsafe { pulse_uninit.assume_init() };
    // SAFETY: `lmnk_kernel_step` initialized `dec_uninit`.
    let dec = unsafe { dec_uninit.assume_init() };
    assert_eq!(pulse.epoch_id.raw(), 1);
    assert_eq!(dec.struct_size, size_of::<LmnkKernelStepDecision>() as u32);

    // Overlapping `pulse_out` and `state_inout` (aliasing via union-like byte buffer).
    #[repr(C, align(64))]
    struct OverlapBuf([u8; 512]);
    let mut ov = OverlapBuf([0u8; 512]);
    let ov_base = ov.0.as_mut_ptr();
    assert_eq!(
        // SAFETY: Testing fail-closed overlap rejection before any reference is formed.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &ffi_policy,
                ov_base.cast::<KernelState>(),
                &params,
                ov_base.cast::<LmnkBoundaryPulse>(),
                ptr::null_mut(),
            )
        },
        LMNK_ERR_POINTER_OVERLAP
    );

    // Invalid params on uninitialized bank_inout must fail BEFORE forming `&mut` (Miri UB=0).
    let mut uninit_tbank = MaybeUninit::<LmnkTraceBank>::uninit();
    let mut bad_tp = LmnkTraceBankStepParams {
        struct_size: size_of::<LmnkTraceBankStepParams>() as u32,
        op: LMNK_TRACE_OP_DECAY,
        decay_shift: 0,
        ..Default::default()
    };
    let mut tr_m04 = LmnkTraceBankStepResult {
        struct_size: size_of::<LmnkTraceBankStepResult>() as u32,
        ..Default::default()
    };
    assert_eq!(
        // SAFETY: Invalid `decay_shift = 0` must be rejected before borrowing `uninit_tbank`.
        unsafe { lmnk_trace_bank_step(uninit_tbank.as_mut_ptr(), &bad_tp, &mut tr_m04) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    bad_tp.op = LMNK_TRACE_OP_DEPOSIT;
    bad_tp.amount_q7 = 200;
    assert_eq!(
        // SAFETY: Invalid `amount_q7 > 127` must be rejected before borrowing `uninit_tbank`.
        unsafe { lmnk_trace_bank_step(uninit_tbank.as_mut_ptr(), &bad_tp, &mut tr_m04) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut uninit_bbank = MaybeUninit::<LmnkBoundBank>::uninit();
    let bad_bp = LmnkBoundBankObserveParams {
        struct_size: size_of::<LmnkBoundBankObserveParams>() as u32,
        op: LMNK_BOUND_OP_OBSERVE,
        axis_count: 1,
        reserved: [1, 0, 0],
        specs: [PhysicalBoundSpec::new(0, 0, 0, 0, 0); LMNK_BOUND_BANK_MAX_AXES],
        samples_q15: [0; LMNK_BOUND_BANK_MAX_AXES],
        fault_mask: 0,
        reserved_pad: [0; 3],
        reserved_tail: 0,
    };
    let mut sum_m04 = BoundSummary::default();
    assert_eq!(
        // SAFETY: Invalid `reserved != 0` must be rejected before borrowing `uninit_bbank`.
        unsafe { lmnk_bound_bank_observe(uninit_bbank.as_mut_ptr(), &bad_bp, &mut sum_m04) },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // 3. TraceBank INIT into uninit bank + uninit result, plus overlap rejection.
    let mut tbank_uninit = MaybeUninit::<LmnkTraceBank>::uninit();
    let tp_init = LmnkTraceBankStepParams {
        struct_size: size_of::<LmnkTraceBankStepParams>() as u32,
        op: LMNK_TRACE_OP_INIT,
        ..Default::default()
    };
    let mut tr_uninit = MaybeUninit::<LmnkTraceBankStepResult>::uninit();
    // SAFETY: Initialize only the leading `struct_size` field of `tr_uninit`.
    unsafe {
        ptr::addr_of_mut!((*tr_uninit.as_mut_ptr()).struct_size)
            .write(size_of::<LmnkTraceBankStepResult>() as u32);
    }
    assert_eq!(
        // SAFETY: All pointers are valid, aligned, and non-overlapping.
        unsafe {
            lmnk_trace_bank_step(tbank_uninit.as_mut_ptr(), &tp_init, tr_uninit.as_mut_ptr())
        },
        LMNK_OK
    );
    // SAFETY: `lmnk_trace_bank_step(INIT)` initialized both `tbank_uninit` and `tr_uninit`.
    let tbank = unsafe { tbank_uninit.assume_init() };
    // SAFETY: `tr_uninit` was initialized by `lmnk_trace_bank_step`.
    let tr = unsafe { tr_uninit.assume_init() };
    assert_eq!(tr.active_count, 0);
    let mut tbank_aligned = liminika_core::Aligned64(tbank);
    let tbank_ptr = ptr::from_mut(&mut tbank_aligned.0);
    // SAFETY: Stamp a valid leading `struct_size` so Stage 3 passes and Stage 4 rejects overlap
    // between `bank_inout` and `result_out` before forming any `&mut` references.
    unsafe {
        ptr::addr_of_mut!((*tbank_ptr.cast::<LmnkTraceBankStepResult>()).struct_size)
            .write(size_of::<LmnkTraceBankStepResult>() as u32);
        assert_eq!(
            lmnk_trace_bank_step(
                tbank_ptr,
                &tp_init,
                tbank_ptr.cast::<LmnkTraceBankStepResult>(),
            ),
            LMNK_ERR_POINTER_OVERLAP
        );
    }

    // 4. BoundBank INIT into uninit bank + uninit summary, plus overlap rejection.
    let mut bbank_uninit = MaybeUninit::<LmnkBoundBank>::uninit();
    let mut bspecs_init = [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES];
    bspecs_init[0] = PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40);
    let bp_init = LmnkBoundBankObserveParams {
        struct_size: size_of::<LmnkBoundBankObserveParams>() as u32,
        op: LMNK_BOUND_OP_INIT,
        axis_count: 1,
        reserved: [0; 3],
        specs: bspecs_init,
        samples_q15: [8_000, 0, 0, 0, 0, 0, 0, 0],
        fault_mask: 0,
        reserved_pad: [0; 3],
        reserved_tail: 0,
    };
    let mut bsum_uninit = MaybeUninit::<BoundSummary>::uninit();
    assert_eq!(
        // SAFETY: All pointers are valid, aligned, and non-overlapping.
        unsafe {
            lmnk_bound_bank_observe(
                bbank_uninit.as_mut_ptr(),
                &bp_init,
                bsum_uninit.as_mut_ptr(),
            )
        },
        LMNK_OK
    );
    // SAFETY: `lmnk_bound_bank_observe(INIT)` initialized both outputs.
    let mut bbank = unsafe { bbank_uninit.assume_init() };
    // SAFETY: `bsum_uninit` was initialized by `lmnk_bound_bank_observe`.
    let _bsum = unsafe { bsum_uninit.assume_init() };
    let bbank_ptr = ptr::from_mut(&mut bbank);
    assert_eq!(
        // SAFETY: Testing fail-closed overlap rejection between `bank_inout` and `summary_out`.
        unsafe { lmnk_bound_bank_observe(bbank_ptr, &bp_init, bbank_ptr.cast::<BoundSummary>()) },
        LMNK_ERR_POINTER_OVERLAP
    );

    // 5. Container write/verify/find into completely uninitialized buffers and output structs.
    let payload = [0x5Au8; 17];
    let sec_in = LmnkSectionInput {
        payload: payload.as_ptr(),
        payload_len: payload.len(),
        kind: SECTION_KIND_KERNEL_STATE,
        flags: 0,
        reserved: 0,
    };
    let wp = LmnkContainerWriteParams {
        struct_size: size_of::<LmnkContainerWriteParams>() as u32,
        container_flags: CONTAINER_FLAG_SNAPSHOT,
        topology_crc32: 0xDEAD_BEEF,
        profile_kind: CONTAINER_PROFILE_STATE,
        format_minor: 0,
        timestamp_epoch_sec: 1_700_000_000,
        reserved_tail: 0,
    };
    let mut raw_uninit = [MaybeUninit::<u8>::uninit(); 256];
    let mut written_uninit = MaybeUninit::<usize>::uninit();
    assert_eq!(
        // SAFETY: Uninitialized `out_buf` and `out_written` are initialized by `lmnk_container_write`.
        unsafe {
            lmnk_container_write(
                &wp,
                &sec_in,
                1,
                raw_uninit.as_mut_ptr().cast::<u8>(),
                raw_uninit.len(),
                written_uninit.as_mut_ptr(),
            )
        },
        LMNK_OK
    );
    // SAFETY: `lmnk_container_write` wrote `written_uninit` and `raw_uninit[..written]`.
    let written = unsafe { written_uninit.assume_init() };
    let mut rep_uninit = MaybeUninit::<LmnkContainerVerifyReport>::uninit();
    // SAFETY: Initialize only the leading `struct_size` field of `rep_uninit`.
    unsafe {
        ptr::addr_of_mut!((*rep_uninit.as_mut_ptr()).struct_size)
            .write(size_of::<LmnkContainerVerifyReport>() as u32);
    }
    assert_eq!(
        // SAFETY: `raw_uninit[..written]` was initialized by `lmnk_container_write`.
        unsafe {
            lmnk_container_verify(
                raw_uninit.as_ptr().cast::<u8>(),
                written,
                rep_uninit.as_mut_ptr(),
            )
        },
        LMNK_OK
    );
    // SAFETY: `lmnk_container_verify` initialized `rep_uninit`.
    let rep = unsafe { rep_uninit.assume_init() };
    assert_eq!(rep.total_size as usize, written);

    let mut view_uninit = MaybeUninit::<LmnkContainerSectionView>::uninit();
    // SAFETY: Initialize only the leading `struct_size` field of `view_uninit`.
    unsafe {
        ptr::addr_of_mut!((*view_uninit.as_mut_ptr()).struct_size)
            .write(size_of::<LmnkContainerSectionView>() as u32);
    }
    assert_eq!(
        // SAFETY: `raw_uninit[..written]` is initialized and `view_uninit` has `struct_size`.
        unsafe {
            lmnk_container_find_section(
                raw_uninit.as_ptr().cast::<u8>(),
                written,
                SECTION_KIND_KERNEL_STATE,
                view_uninit.as_mut_ptr(),
            )
        },
        LMNK_OK
    );
    // SAFETY: `lmnk_container_find_section` initialized `view_uninit`.
    let view = unsafe { view_uninit.assume_init() };
    assert_eq!(view.payload_len, payload.len() as u32);
    assert_eq!(view.offset % 64, 0);
    assert_eq!(view.reserved_tail, 0);
}

#[test]
fn undersized_legacy_inputs_uninit_banks_and_full_bound_axes_are_miri_sound() {
    use liminika_kernel::MAX_LANES;
    use liminika_liminal::{MAX_PORTS, PortObservation};

    // FFI-P1-1: Genuinely undersized 8-byte legacy struct header (smaller than every versioned
    // input struct) must fail with `LMNK_ERR_STRUCT_SIZE` without any OOB read under Strict
    // Provenance Miri.
    #[repr(C, align(8))]
    struct LegacyUndersizedHeader {
        struct_size: u32,
        _pad: u32,
    }
    // Heap-allocate the 8-byte legacy header so its allocation size is strictly 8 bytes under Miri
    // and its address is disjoint from stack locals (preventing phantom overlap with full-sized
    // `size_of::<T>()` range checks).
    let tiny = Box::new(LegacyUndersizedHeader {
        struct_size: size_of::<LegacyUndersizedHeader>() as u32,
        _pad: 0,
    });
    let tiny_ptr = ptr::from_ref(tiny.as_ref());

    let topo = build_test_topology();
    let (ffi_policy, _) = build_test_policy();
    let mut kstate = KernelState::new(8_192, 0);
    let mut pulse = LmnkBoundaryPulse::zeroed();
    let mut dec = LmnkKernelStepDecision {
        struct_size: size_of::<LmnkKernelStepDecision>() as u32,
        ..Default::default()
    };
    let valid_step_params = LmnkKernelStepParams {
        struct_size: size_of::<LmnkKernelStepParams>() as u32,
        scope: ScopeFrame::new(1, 1, 0),
        observations: [PortObservation::unobserved(); MAX_PORTS],
        load_sample_q15: 0,
        external_fault: 0,
        reserved: 0,
        lane_scores_q7: [0; MAX_LANES],
        reserved_tail: 0,
    };

    // 1a. Undersized LmnkKernelPolicy.
    assert_eq!(
        // SAFETY: `tiny_ptr` is 8-byte aligned and readable for 4-byte leading `struct_size`.
        unsafe {
            lmnk_kernel_step(
                &topo,
                tiny_ptr.cast::<LmnkKernelPolicy>(),
                &mut kstate,
                &valid_step_params,
                &mut pulse,
                &mut dec,
            )
        },
        LMNK_ERR_STRUCT_SIZE
    );
    // 1b. Undersized LmnkKernelStepParams.
    assert_eq!(
        // SAFETY: `tiny_ptr` is 8-byte aligned and readable for 4-byte leading `struct_size`.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &ffi_policy,
                &mut kstate,
                tiny_ptr.cast::<LmnkKernelStepParams>(),
                &mut pulse,
                &mut dec,
            )
        },
        LMNK_ERR_STRUCT_SIZE
    );
    // 2. Undersized LmnkBoundBankObserveParams.
    let mut bbank_uninit = MaybeUninit::<LmnkBoundBank>::uninit();
    let mut bsum = BoundSummary::default();
    assert_eq!(
        // SAFETY: `tiny_ptr` is 8-byte aligned and readable for 4-byte leading `struct_size`.
        unsafe {
            lmnk_bound_bank_observe(
                bbank_uninit.as_mut_ptr(),
                tiny_ptr.cast::<LmnkBoundBankObserveParams>(),
                &mut bsum,
            )
        },
        LMNK_ERR_STRUCT_SIZE
    );
    // 4. Undersized LmnkTraceBankStepParams.
    let mut tbank_uninit = MaybeUninit::<LmnkTraceBank>::uninit();
    let mut tres = LmnkTraceBankStepResult {
        struct_size: size_of::<LmnkTraceBankStepResult>() as u32,
        ..Default::default()
    };
    assert_eq!(
        // SAFETY: `tiny_ptr` is 8-byte aligned and readable for 4-byte leading `struct_size`.
        unsafe {
            lmnk_trace_bank_step(
                tbank_uninit.as_mut_ptr(),
                tiny_ptr.cast::<LmnkTraceBankStepParams>(),
                &mut tres,
            )
        },
        LMNK_ERR_STRUCT_SIZE
    );
    // 5. Undersized LmnkContainerWriteParams.
    let mut cbuf = [0u8; 128];
    let mut written = 0usize;
    assert_eq!(
        // SAFETY: `tiny_ptr` is 8-byte aligned and readable for 4-byte leading `struct_size`.
        unsafe {
            lmnk_container_write(
                tiny_ptr.cast::<LmnkContainerWriteParams>(),
                ptr::null(),
                0,
                cbuf.as_mut_ptr(),
                cbuf.len(),
                &mut written,
            )
        },
        LMNK_ERR_STRUCT_SIZE
    );

    // FFI-P1-2: Uninitialized `LmnkTraceBank` passed with invalid op or invalid op-specific
    // arguments must fail before creating `&mut` references (zero Miri UB).
    let bad_trace_op = LmnkTraceBankStepParams {
        struct_size: size_of::<LmnkTraceBankStepParams>() as u32,
        op: 99,
        ..Default::default()
    };
    assert_eq!(
        // SAFETY: Testing fail-closed rejection on invalid op before dereferencing `tbank_uninit`.
        unsafe { lmnk_trace_bank_step(tbank_uninit.as_mut_ptr(), &bad_trace_op, &mut tres) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let bad_trace_arg = LmnkTraceBankStepParams {
        struct_size: size_of::<LmnkTraceBankStepParams>() as u32,
        op: LMNK_TRACE_OP_DEPOSIT,
        amount_q7: 200, // > Q7_UNIT
        ..Default::default()
    };
    assert_eq!(
        // SAFETY: Testing fail-closed rejection on invalid deposit amount before deref.
        unsafe { lmnk_trace_bank_step(tbank_uninit.as_mut_ptr(), &bad_trace_arg, &mut tres) },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // Full 8-axis `lmnk_bound_bank_observe` sweep verifying `LMNK_BOUND_BANK_MAX_AXES == 8`.
    let mut bbank8 = MaybeUninit::<LmnkBoundBank>::uninit();
    let mut bp8 = LmnkBoundBankObserveParams {
        struct_size: size_of::<LmnkBoundBankObserveParams>() as u32,
        op: LMNK_BOUND_OP_INIT,
        axis_count: LMNK_BOUND_BANK_MAX_AXES as u8,
        reserved: [0; 3],
        specs: [PhysicalBoundSpec::new(24_576, 2_048, 2, 8, 32); LMNK_BOUND_BANK_MAX_AXES],
        samples_q15: [0; LMNK_BOUND_BANK_MAX_AXES],
        fault_mask: 0,
        reserved_pad: [0; 3],
        reserved_tail: 0,
    };
    for (i, sample) in bp8.samples_q15.iter_mut().enumerate() {
        *sample = (i as u16) * 2_000;
    }
    bp8.samples_q15[7] = 28_000;
    assert_eq!(
        // SAFETY: Valid uninit `bbank8` initialized by `LMNK_BOUND_OP_INIT` with 8 axes.
        unsafe { lmnk_bound_bank_observe(bbank8.as_mut_ptr(), &bp8, &mut bsum) },
        LMNK_OK
    );
    bp8.op = LMNK_BOUND_OP_OBSERVE;
    assert_eq!(
        // SAFETY: `bbank8` was initialized above.
        unsafe { lmnk_bound_bank_observe(bbank8.as_mut_ptr(), &bp8, &mut bsum) },
        LMNK_OK
    );
    assert_eq!(bsum.bottleneck_axis, 7);
}

#[test]
fn public_default_lacuna_table_and_prefix_compat_parity() {
    // 1. lmnk_eval_public_default nominal interior, exterior, and fault paths.
    let mut pulse = LmnkBoundaryPulse::zeroed();
    let params = LmnkPublicEvalParams {
        struct_size: size_of::<LmnkPublicEvalParams>() as u32,
        locality_sig: 0x0102_0304,
        pressure_q15: 6_000,
        load_sample_q15: 4_096,
        raw_lanes4: LACUNA_CODE_INTERIOR | (LACUNA_CODE_INTERIOR << 2),
        policy_tag: 0,
        restrict_mask: 0,
        conflict_q7: 0,
        deficit_q7: 0,
        confidence_q7: 112,
        external_fault: 0,
        active_mask: 0x03,
        reserved: [0; 4],
        reserved_tail: 0,
    };
    assert_eq!(
        // SAFETY: Valid aligned disjoint buffers.
        unsafe { lmnk_eval_public_default(&params, &mut pulse) },
        LMNK_OK
    );
    assert_eq!(pulse.epoch_id.raw(), 1);
    assert_eq!(pulse.locality_sig, 0x0102_0304);
    assert_eq!(pulse.pulse_flags & PULSE_FLAG_FAULT, 0);

    let fault_params = LmnkPublicEvalParams {
        external_fault: 1,
        ..params
    };
    assert_eq!(
        // SAFETY: Valid aligned disjoint buffers.
        unsafe { lmnk_eval_public_default(&fault_params, &mut pulse) },
        LMNK_OK
    );
    assert_ne!(pulse.pulse_flags & PULSE_FLAG_FAULT, 0);
    assert_eq!(pulse.trigger_code, PULSE_TRIGGER_FAULT);

    // 2. lmnk_lacuna_table_validate / eval / apply_reject bit-exact parity with Rust `Lv.0`.
    let rust_table = LacunaRuleTable::lossless_join();
    let ffi_table = LmnkLacunaRuleTable {
        packed: *rust_table.as_bytes(),
    };
    assert_eq!(
        // SAFETY: Valid aligned pointer.
        unsafe { lmnk_lacuna_table_validate(&ffi_table) },
        LMNK_OK
    );

    let mut out_code = 0xFFu8;
    let lanes_int_ext = LACUNA_CODE_INTERIOR | (LACUNA_CODE_EXTERIOR << 2);
    assert_eq!(
        // SAFETY: Valid disjoint pointers.
        unsafe { lmnk_lacuna_table_eval(&ffi_table, lanes_int_ext, 0x03, &mut out_code) },
        LMNK_OK
    );
    assert_eq!(out_code, LACUNA_CODE_EXTERIOR);

    // Position-preserving gapped lane `(U, I, U, U)`: legal for 0b0010, rejected for 0b0001.
    let gapped_lane1 = LACUNA_CODE_INTERIOR << 2;
    assert_eq!(
        // SAFETY: Valid disjoint pointers.
        unsafe { lmnk_lacuna_table_eval(&ffi_table, gapped_lane1, 0x02, &mut out_code) },
        LMNK_OK
    );
    assert_eq!(out_code, LACUNA_CODE_INTERIOR);
    assert_eq!(
        // SAFETY: Valid disjoint pointers.
        unsafe { lmnk_lacuna_table_eval(&ffi_table, gapped_lane1, 0x01, &mut out_code) },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // Unvalidated corrupt table caught in O(1) inside `lmnk_lacuna_table_eval` via ALLOWED[max_in].
    let mut corrupt_table = ffi_table;
    // State index for (Exterior, U, U, U) is `0b00_00_00_10 = 2` (byte 0, bits 4..6).
    // Overwriting its output to `Interior (1)` violates Exterior Dominance.
    corrupt_table.packed[0] =
        (corrupt_table.packed[0] & !(0b11 << 4)) | (LACUNA_CODE_INTERIOR << 4);
    assert_eq!(
        // SAFETY: Valid disjoint pointers; corrupt table fails validate & eval.
        unsafe { lmnk_lacuna_table_validate(&corrupt_table) },
        LMNK_ERR_INVALID_STATE
    );
    assert_eq!(
        // SAFETY: Valid disjoint pointers; O(1) constitutional guard rejects unvalidated corrupt table.
        unsafe {
            lmnk_lacuna_table_eval(&corrupt_table, LACUNA_CODE_EXTERIOR, 0x01, &mut out_code)
        },
        LMNK_ERR_INVALID_STATE
    );

    // RejectFilter apply parity with Rust `RejectFilter::apply_to`.
    let rust_filter = RejectFilter::allow_all()
        .with_entry(lanes_int_ext, REJECT_CODE_VETO_UNDEFINED)
        .unwrap();
    let ffi_filter = LmnkRejectFilter {
        packed: *rust_filter.as_bytes(),
    };
    let mut out_table = LmnkLacunaRuleTable::default();
    assert_eq!(
        // SAFETY: Valid disjoint pointers.
        unsafe { lmnk_lacuna_table_apply_reject(&ffi_table, &ffi_filter, &mut out_table) },
        LMNK_OK
    );
    let expected_table = rust_filter.apply_to(&rust_table).unwrap();
    assert_eq!(out_table.packed, *expected_table.as_bytes());
    assert_eq!(
        // SAFETY: Valid disjoint pointers.
        unsafe { lmnk_lacuna_table_eval(&out_table, lanes_int_ext, 0x03, &mut out_code) },
        LMNK_OK
    );
    assert_eq!(out_code, LACUNA_CODE_UNDEFINED);
    assert_eq!(
        LacunaRuleTable::eval_raw_checked(expected_table.as_bytes(), lanes_int_ext, 0x03),
        Ok(Lacuna::Undefined)
    );

    // Arity-0 veto on state `0` fails closed (ALLOWED[0] permits only Unobserved).
    let mut bad_filter = LmnkRejectFilter::default();
    bad_filter.packed[0] = REJECT_CODE_VETO_UNDEFINED;
    assert_eq!(
        // SAFETY: Valid disjoint pointers.
        unsafe { lmnk_lacuna_table_apply_reject(&ffi_table, &bad_filter, &mut out_table) },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // 3. Case B Prefix-Compat (newer caller `caller_size = size_of::<T>() + 8`).
    #[repr(C)]
    struct OversizedEvalParams {
        base: LmnkPublicEvalParams,
        extra: [u8; 8],
    }
    let mut ext_params = OversizedEvalParams {
        base: LmnkPublicEvalParams {
            struct_size: size_of::<OversizedEvalParams>() as u32,
            ..params
        },
        extra: [0; 8],
    };
    assert_eq!(
        // SAFETY: Zero extra tail is accepted under Case B Prefix-Compat.
        unsafe {
            lmnk_eval_public_default(
                ptr::from_ref(&ext_params).cast::<LmnkPublicEvalParams>(),
                &mut pulse,
            )
        },
        LMNK_OK
    );
    ext_params.extra[7] = 1;
    assert_eq!(
        // SAFETY: Non-zero extra tail is rejected fail-closed under Case B Prefix-Compat.
        unsafe {
            lmnk_eval_public_default(
                ptr::from_ref(&ext_params).cast::<LmnkPublicEvalParams>(),
                &mut pulse,
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );

    #[repr(C)]
    struct OversizedAbiInfo {
        base: LmnkAbiInfo,
        extra: [u8; 8],
    }
    let mut ext_info = OversizedAbiInfo {
        base: LmnkAbiInfo {
            struct_size: size_of::<OversizedAbiInfo>() as u32,
            ..Default::default()
        },
        extra: [0xCC; 8],
    };
    assert_eq!(
        // SAFETY: Oversized output buffer (`+8 B`) receives zero-filled extra tail.
        unsafe { lmnk_abi_info(ptr::from_mut(&mut ext_info).cast::<LmnkAbiInfo>()) },
        LMNK_OK
    );
    assert_eq!(ext_info.base.struct_size, size_of::<LmnkAbiInfo>() as u32);
    assert_eq!(ext_info.extra, [0u8; 8]);
    assert_ne!(ext_info.base.capability_flags & LMNK_CAP_SHADOW_SELECT, 0);
    assert_eq!(LACUNA_CODE_UNOBSERVED, 0);
}

#[test]
fn shadow_select_best_rust_ffi_parity_and_zone_isolation() {
    // 1. Skip (active_mask == 0) vs All-Masked Evaluated parity.
    let skip_params = LmnkShadowSelectParams {
        struct_size: size_of::<LmnkShadowSelectParams>() as u32,
        zone_mode: SHADOW_ZONE_PUBLIC_ONLY,
        active_mask: 0,
        required_mask: 0,
        flags: 0,
        branches: [LmnkShadowBranch::default(); 4],
        reserved_tail: 0,
    };
    let mut verdict = LmnkShadowVerdict {
        struct_size: size_of::<LmnkShadowVerdict>() as u32,
        ..Default::default()
    };
    assert_eq!(
        // SAFETY: Valid aligned disjoint buffers.
        unsafe { lmnk_shadow_select_best(&skip_params, &mut verdict) },
        LMNK_OK
    );
    assert_eq!(verdict.status, SHADOW_STATUS_SKIP);
    assert_eq!(verdict.outcome_lacuna, LACUNA_CODE_UNOBSERVED);
    assert_eq!(verdict.selected_slot, SHADOW_NO_SELECTION);
    assert_eq!(verdict.why_rejected_mask, 0);

    let mut all_masked = skip_params;
    all_masked.active_mask = 0b0101;
    all_masked.required_mask = 0b0001;
    all_masked.branches[0] = LmnkShadowBranch {
        lacuna: LACUNA_CODE_INTERIOR,
        flags: SHADOW_BRANCH_FLAG_MASKED,
        reserved: 0,
        cost: 5,
        branch_tag: 10,
        reserved_tail: 0,
    };
    all_masked.branches[2] = LmnkShadowBranch {
        lacuna: LACUNA_CODE_EXTERIOR,
        flags: SHADOW_BRANCH_FLAG_MASKED,
        reserved: 0,
        cost: 8,
        branch_tag: 20,
        reserved_tail: 0,
    };
    assert_eq!(
        // SAFETY: Valid aligned disjoint buffers.
        unsafe { lmnk_shadow_select_best(&all_masked, &mut verdict) },
        LMNK_OK
    );
    assert_eq!(verdict.status, SHADOW_STATUS_EVALUATED);
    assert_eq!(verdict.outcome_lacuna, LACUNA_CODE_UNOBSERVED);
    assert_eq!(verdict.selected_slot, SHADOW_NO_SELECTION);
    assert_eq!(verdict.why_rejected_mask, 0b0101);

    // 2. 4-tier tie-break parity against `PublicShadowFrame`.
    let mut tie_params = skip_params;
    tie_params.active_mask = 0x0F;
    tie_params.required_mask = 0x01;
    tie_params.branches[0] = LmnkShadowBranch {
        lacuna: LACUNA_CODE_INTERIOR,
        flags: SHADOW_BRANCH_FLAG_BYPASS_OK,
        reserved: 0,
        cost: 25,
        branch_tag: 101,
        reserved_tail: 0,
    };
    tie_params.branches[1] = LmnkShadowBranch {
        lacuna: LACUNA_CODE_INTERIOR,
        flags: 0,
        reserved: 0,
        cost: 25,
        branch_tag: 202,
        reserved_tail: 0,
    };
    tie_params.branches[2] = LmnkShadowBranch {
        lacuna: LACUNA_CODE_EXTERIOR,
        flags: 0,
        reserved: 0,
        cost: 1,
        branch_tag: 303,
        reserved_tail: 0,
    };
    tie_params.branches[3] = LmnkShadowBranch {
        lacuna: LACUNA_CODE_INTERIOR,
        flags: SHADOW_BRANCH_FLAG_VETOED,
        reserved: 0,
        cost: 0,
        branch_tag: 404,
        reserved_tail: 0,
    };
    assert_eq!(
        // SAFETY: Valid aligned disjoint buffers.
        unsafe { lmnk_shadow_select_best(&tie_params, &mut verdict) },
        LMNK_OK
    );
    let rust_pub = PublicShadowFrame::try_new(
        [
            ShadowBranch::try_from_raw(LACUNA_CODE_INTERIOR, SHADOW_BRANCH_FLAG_BYPASS_OK, 25, 101)
                .unwrap(),
            ShadowBranch::try_from_raw(LACUNA_CODE_INTERIOR, 0, 25, 202).unwrap(),
            ShadowBranch::try_from_raw(LACUNA_CODE_EXTERIOR, 0, 1, 303).unwrap(),
            ShadowBranch::try_from_raw(LACUNA_CODE_INTERIOR, SHADOW_BRANCH_FLAG_VETOED, 0, 404)
                .unwrap(),
        ],
        0x0F,
        0x01,
    )
    .unwrap()
    .select_best();
    assert_eq!(verdict.status, rust_pub.status().code());
    assert_eq!(verdict.outcome_lacuna, rust_pub.outcome_lacuna().code());
    assert_eq!(verdict.selected_slot, 1);
    assert_eq!(verdict.why_rejected_mask, 0x08);
    assert_eq!(verdict.selected_cost, 25);
    assert_eq!(verdict.selected_branch_tag, 202);

    // 3. Required guard fault fails closed to Undefined even with legal Interior siblings.
    tie_params.branches[0].lacuna = LACUNA_CODE_UNDEFINED;
    assert_eq!(
        // SAFETY: Valid aligned disjoint buffers.
        unsafe { lmnk_shadow_select_best(&tie_params, &mut verdict) },
        LMNK_OK
    );
    assert_eq!(verdict.status, SHADOW_STATUS_UNDEFINED);
    assert_eq!(verdict.outcome_lacuna, LACUNA_CODE_UNDEFINED);
    assert_eq!(verdict.selected_slot, SHADOW_NO_SELECTION);
    assert_eq!(verdict.why_rejected_mask, 0x09);

    // 4. Confined zone parity + Case B `v1.x` forward-extension (`+8 B` zero-tail in & out).
    #[repr(C)]
    struct ExtShadowParams {
        base: LmnkShadowSelectParams,
        extra: [u8; 8],
    }
    #[repr(C)]
    struct ExtShadowVerdict {
        base: LmnkShadowVerdict,
        extra: [u8; 8],
    }
    let mut conf_params = skip_params;
    conf_params.zone_mode = SHADOW_ZONE_CONFINED;
    conf_params.active_mask = 0b0010;
    conf_params.branches[1] = LmnkShadowBranch {
        lacuna: LACUNA_CODE_INTERIOR,
        flags: SHADOW_BRANCH_FLAG_CONFINED,
        reserved: 0,
        cost: 9,
        branch_tag: 0xDEAD_BEEF,
        reserved_tail: 0,
    };
    let mut ext_in = ExtShadowParams {
        base: LmnkShadowSelectParams {
            struct_size: size_of::<ExtShadowParams>() as u32,
            ..conf_params
        },
        extra: [0; 8],
    };
    let mut ext_out = ExtShadowVerdict {
        base: LmnkShadowVerdict {
            struct_size: size_of::<ExtShadowVerdict>() as u32,
            ..Default::default()
        },
        extra: [0xEE; 8],
    };
    assert_eq!(
        // SAFETY: Case B forward-extension buffers with zero extra input tail.
        unsafe {
            lmnk_shadow_select_best(
                ptr::from_ref(&ext_in).cast::<LmnkShadowSelectParams>(),
                ptr::from_mut(&mut ext_out).cast::<LmnkShadowVerdict>(),
            )
        },
        LMNK_OK
    );
    let rust_conf = ConfinedShadowFrame::try_new(
        [
            ShadowBranch::inactive(),
            ShadowBranch::try_from_raw(
                LACUNA_CODE_INTERIOR,
                SHADOW_BRANCH_FLAG_CONFINED,
                9,
                0xDEAD_BEEF,
            )
            .unwrap(),
            ShadowBranch::inactive(),
            ShadowBranch::inactive(),
        ],
        0b0010,
        0,
    )
    .unwrap()
    .select_best();
    assert_eq!(
        ext_out.base.struct_size,
        size_of::<LmnkShadowVerdict>() as u32
    );
    assert_eq!(ext_out.base.status, SHADOW_STATUS_NOMINAL);
    assert_eq!(ext_out.base.status, rust_conf.status().code());
    assert_eq!(ext_out.base.selected_slot, 1);
    assert_eq!(ext_out.base.selected_branch_tag, 0xDEAD_BEEF);
    assert_eq!(ext_out.extra, [0u8; 8]);

    // Non-zero Case B input tail rejected fail-closed.
    ext_in.extra[0] = 1;
    assert_eq!(
        // SAFETY: Testing non-zero Case B input tail rejection.
        unsafe {
            lmnk_shadow_select_best(
                ptr::from_ref(&ext_in).cast::<LmnkShadowSelectParams>(),
                ptr::from_mut(&mut ext_out).cast::<LmnkShadowVerdict>(),
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
}
