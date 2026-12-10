// name: crates/ffi/tests/ffi_parity_and_adversarial.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bit-exact Rust-vs-FFI parity and adversarial input tests covering all 14 `0x0000_0800` C-ABI
//! exports (`NULL`, unaligned raw byte-array `+1` pointers without creating invalid references,
//! bad `struct_size`, invalid discriminants, corrupt states, small buffers, and 1-bit tamper).

use core::ffi::CStr;
use core::mem::{MaybeUninit, align_of, size_of};
use core::ptr;

use liminika_core::{
    BoundBank, BoundSummary, CONTAINER_FLAG_IMMUTABLE, CONTAINER_FLAG_LOCAL,
    CONTAINER_FLAG_PORTABLE_PACKAGE, CONTAINER_FLAG_SNAPSHOT, CONTAINER_MAGIC,
    CONTAINER_VERSION_V07, ComposeRequest, ComposedVector64, HorizonMap,
    SECTION_KIND_BLAKE3_DIGEST, SECTION_KIND_CONTENT_HASH, SECTION_KIND_KERNEL_STATE,
    SECTION_KIND_SIGNATURE, SECTION_KIND_TRACE_BANK, SLOT_COUNT, TraceBank, TraceDeposit,
    VECTOR_LEN, compose_signed_slots_16x64,
};
use liminika_ffi::*;
use liminika_kernel::{
    ContactLens, CutFace, CutFaceRaw, CutShape, KERNEL_MODE_STRICT, KernelInput, KernelMode,
    KernelPolicy, KernelState, LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, LaneSpec,
    MIN_OVERLAP_BITS, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec, ResonancePolicy,
    SEAM_POLARITY_ACTUAL, SEAM_POLARITY_PREDICTED, SeamPolicy, SpaceTopology,
    TOPOLOGY_FLAG_ALLOW_BYPASS, step_kernel,
};
use liminika_liminal::{
    BoundaryPulse, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LogicalEpoch,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN,
    PULSE_FLAG_CALM_RETURN, PULSE_FLAG_FAULT, PULSE_TRIGGER_FAULT, PolicyTag, Predicted,
    RESTRICT_EPHEMERAL, RESTRICT_PINNED, ScopeFrame, TagClause,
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
    let seam_policy = SeamPolicy::with_egress_triad();
    let ffi_policy = LmnkKernelPolicy {
        struct_size: size_of::<LmnkKernelPolicy>() as u32,
        bound_spec,
        resonance: LmnkResonancePolicy {
            mode: KERNEL_MODE_STRICT,
            decay_shift: 2,
            emit_cost_q7: 16,
            floor_q7: 0,
        },
        contact_lens,
        seam_policy,
        step_budget_limit: 4,
        max_k: 4,
        reserved: [0; 2],
    };
    let rust_policy = KernelPolicy {
        bound_spec,
        resonance: ResonancePolicy::new(KernelMode::Strict, 2, 16, 0),
        contact_lens,
        seam_policy,
        step_budget_limit: 4,
        max_k: 4,
    };
    (ffi_policy, rust_policy)
}

#[test]
fn handshake_exports_and_adversarial_checks() {
    assert_eq!(lmnk_abi_version_hex(), LMNK_ABI_VERSION_HEX);
    // SAFETY: `lmnk_abi_version_string` returns a static NUL-terminated ASCII C string.
    let ver = unsafe { CStr::from_ptr(lmnk_abi_version_string()) };
    assert_eq!(ver.to_str().unwrap(), "0.8.0");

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
        (LMNK_ERR_EGRESS_BLOCKED, "LMNK_ERR_EGRESS_BLOCKED"),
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
    assert_eq!(info.container_magic, CONTAINER_MAGIC);
    assert_eq!(info.container_version_hex, CONTAINER_VERSION_V07);
    assert_eq!(info.size_port_observation, 16);
    assert_eq!(info.size_boundary_pulse, 64);
    assert_eq!(info.size_space_topology, 216);
    assert_eq!(info.size_kernel_state, 20);
    assert_eq!(info.size_composed_vector64, 192);
    assert_eq!(info.size_trace_bank, 256);
    assert_eq!(info.size_bound_bank, 132);
    assert_eq!(info.size_horizon_map, 512);
    assert_ne!(info.capability_flags & LMNK_CAP_ZERO_ALLOC_CORE, 0);
    assert_ne!(info.capability_flags & LMNK_CAP_ZERO_FLOAT_KERNEL, 0);
    assert_ne!(info.capability_flags & LMNK_CAP_CONTAINER_V07_BLAKE3, 0);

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

    // Step 1: calm interior early return — bit-exact parity with Rust `step_kernel`.
    let mut rust_input = KernelInput::empty();
    rust_input.scope = ScopeFrame::new(0b0001, 0b0001, 0b0010, 0);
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
    };
    let mut ffi_pulse = BoundaryPulse::zeroed();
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
    assert_eq!(ffi_pulse, rust_dec.pulse);
    assert_eq!(ffi_state, rust_state);
    assert_ne!(
        ffi_dec.decision_flags & LMNK_DECISION_FLAG_EARLY_CALM_RETURN,
        0
    );
    assert_ne!(ffi_dec.decision_flags & LMNK_DECISION_FLAG_BYPASS_OK, 0);
    assert_eq!(ffi_dec.reserved, 0);
    assert_ne!(ffi_pulse.pulse_flags & PULSE_FLAG_CALM_RETURN, 0);

    // Step 2: TAINTED_EGRESS_TRIAD veto parity (even when lane 1 has higher dynamic score).
    rust_input.scope = ScopeFrame::new(0b0001, 0b0011, 0b0100, 0);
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
    assert_eq!(ffi_pulse, rust_dec2.pulse);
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

    // Adversarial: invalid mode enum discriminant (99), invalid external_fault (2), unaligned pulse.
    let mut bad_policy = ffi_policy;
    bad_policy.resonance.mode = 99;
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
        LMNK_ERR_INVALID_ARGUMENT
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

    let mut pulse_backing = [BoundaryPulse::zeroed(); 2];
    let unaligned_pulse = pulse_backing
        .as_mut_ptr()
        .cast::<u8>()
        .wrapping_add(1)
        .cast::<BoundaryPulse>();
    assert_eq!(
        // SAFETY: Testing 64-byte alignment rejection before dereference.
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
fn composer_export_matches_rust_bit_exact_and_rejects_adversarial_inputs() {
    let mut slots = [[0i8; VECTOR_LEN]; SLOT_COUNT];
    for (s, row) in slots.iter_mut().enumerate() {
        for (e, cell) in row.iter_mut().enumerate() {
            *cell = (((s as i32) * 19 - (e as i32) * 7 + 13) % 256 - 128) as i8;
        }
    }
    slots[0][0] = i8::MIN;
    slots[1][0] = 127;

    let mut flat = [0i8; SLOT_COUNT * VECTOR_LEN];
    for s in 0..SLOT_COUNT {
        flat[s * VECTOR_LEN..(s + 1) * VECTOR_LEN].copy_from_slice(&slots[s]);
    }

    let weights = [40, 35, 25, 28, 12, 0, 18, 9, 50, 11, 0, 7, 19, 23, 5, 3];
    let rust_req = ComposeRequest {
        weights_q7: weights,
        slot_count: 16,
        source_mask: 0xFFFF,
        pull_mask: 0b0011_0101_1010_1111,
        reject_mask: 0b1100_1010_0101_0000,
        global_scale_q7: 96,
    };
    let expected = compose_signed_slots_16x64(&slots, &rust_req);

    let mut ffi_params = LmnkComposeSlotsParams {
        struct_size: size_of::<LmnkComposeSlotsParams>() as u32,
        weights_q7: weights,
        source_mask: rust_req.source_mask,
        pull_mask: rust_req.pull_mask,
        reject_mask: rust_req.reject_mask,
        slot_count: rust_req.slot_count,
        global_scale_q7: rust_req.global_scale_q7,
        reserved: [0; 4],
    };
    let mut ffi_out = ComposedVector64::zeroed();
    assert_eq!(
        // SAFETY: All pointers are valid, aligned, and `flat` has `16 * 64` bytes.
        unsafe {
            lmnk_compose_signed_slots_16x64(flat.as_ptr(), flat.len(), &ffi_params, &mut ffi_out)
        },
        LMNK_OK
    );
    assert_eq!(ffi_out, expected);

    // Adversarial: short slice, invalid global_scale_q7, unaligned output.
    assert_eq!(
        // SAFETY: Testing buffer-too-small check (`flat.len() - 1 < 1024`).
        unsafe {
            lmnk_compose_signed_slots_16x64(
                flat.as_ptr(),
                flat.len() - 1,
                &ffi_params,
                &mut ffi_out,
            )
        },
        LMNK_ERR_BUFFER_TOO_SMALL
    );
    ffi_params.global_scale_q7 = 129;
    assert_eq!(
        // SAFETY: Testing invalid scale rejection.
        unsafe {
            lmnk_compose_signed_slots_16x64(flat.as_ptr(), flat.len(), &ffi_params, &mut ffi_out)
        },
        LMNK_ERR_INVALID_ARGUMENT
    );
    ffi_params.global_scale_q7 = 96;
    let mut out_backing = [ComposedVector64::zeroed(); 2];
    let unaligned_out = out_backing
        .as_mut_ptr()
        .cast::<u8>()
        .wrapping_add(1)
        .cast::<ComposedVector64>();
    assert_eq!(
        // SAFETY: Testing 64-byte alignment rejection.
        unsafe {
            lmnk_compose_signed_slots_16x64(flat.as_ptr(), flat.len(), &ffi_params, unaligned_out)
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
    tp.op = LMNK_TRACE_OP_EVAPORATE;
    tp.decay_shift = 2;
    assert_eq!(
        // SAFETY: Testing fail-closed corrupt state validation.
        unsafe { lmnk_trace_bank_step(&mut tbank, &tp, &mut tr) },
        LMNK_ERR_INVALID_STATE
    );

    // 2. BoundBank<1..=8>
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
    bp.specs[1] = PhysicalBoundSpec::new(20_000, 1_000, 2, 16, 40);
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

    // 3. HorizonMap<16>
    let mut hmap = LmnkHorizonMap::default();
    let mut rust_hmap = HorizonMap::<16>::empty();
    let shape = CutShape::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
    let pred_raw = CutFaceRaw {
        channel_id: 7,
        polarity: SEAM_POLARITY_PREDICTED,
        depth: 1,
        shape,
        policy_tag: PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        restrict_mask: RESTRICT_EPHEMERAL,
        energy_q7: 48,
        temporal_kind: 0,
        source_sig: 0xAABB_CCDD,
    };
    let pred_face = CutFace::<Predicted>::from_raw_verified(pred_raw).unwrap();
    let mut hp = LmnkHorizonMapStepParams {
        struct_size: size_of::<LmnkHorizonMapStepParams>() as u32,
        op: LMNK_HORIZON_OP_RETAIN,
        epoch_id: 77,
        face: pred_raw,
        seam_policy: SeamPolicy::with_egress_triad(),
        decay_shift: 2,
        reserved: [0; 3],
    };
    let mut hr = LmnkHorizonMapStepResult {
        struct_size: size_of::<LmnkHorizonMapStepResult>() as u32,
        ..Default::default()
    };
    assert_eq!(
        // SAFETY: Valid aligned pointers.
        unsafe { lmnk_horizon_map_step(&mut hmap, &hp, &mut hr) },
        LMNK_OK
    );
    assert!(rust_hmap.retain_predicted(pred_face, LogicalEpoch::new(77)));
    assert_eq!(hr.active_count as usize, rust_hmap.len());

    // Corrupt slot occupancy (2 > 1) rejected fail-closed.
    hmap.slots[0].occupied = 2;
    hp.op = LMNK_HORIZON_OP_DECAY;
    assert_eq!(
        // SAFETY: Testing corrupt occupied flag detection.
        unsafe { lmnk_horizon_map_step(&mut hmap, &hp, &mut hr) },
        LMNK_ERR_INVALID_STATE
    );
    hmap.slots[0].occupied = 1;

    hp.op = LMNK_HORIZON_OP_PROBE;
    hp.face = CutFaceRaw {
        channel_id: 9,
        polarity: SEAM_POLARITY_ACTUAL,
        depth: 0,
        shape,
        policy_tag: PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        restrict_mask: 0,
        energy_q7: 100,
        temporal_kind: 0,
        source_sig: 0xAABB_CCDD,
    };
    assert_eq!(
        // SAFETY: Valid aligned pointers.
        unsafe { lmnk_horizon_map_step(&mut hmap, &hp, &mut hr) },
        LMNK_OK
    );
    let actual = CutFace::actual(
        9,
        shape,
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        0,
        100,
        0xAABB_CCDD,
    )
    .unwrap();
    let rust_hit = rust_hmap.probe_actual(&actual, &hp.seam_policy).unwrap();
    assert_eq!(hr.found, 1);
    assert_eq!(hr.match_info, *rust_hit.link.info());
    assert_eq!(hr.born_epoch, rust_hit.born_epoch.raw());
}

#[test]
fn container_exports_enforce_crc_namespaces_local_isolation_and_provenance() {
    let sec_state = [0x11u8; 20];
    let sec_b3 = [0x33u8; 32];
    let sec_sha = [0x44u8; 32];
    let sec_sig = [0x55u8; 64];
    let sec_custom = b"custom-host-ext";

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
            kind: SECTION_KIND_BLAKE3_DIGEST,
            flags: 0,
            reserved: 0,
        },
        LmnkSectionInput {
            payload: sec_sha.as_ptr(),
            payload_len: sec_sha.len(),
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
            kind: 0x0200,
            flags: 1,
            reserved: 0,
        },
    ];

    let mut wp = LmnkContainerWriteParams {
        struct_size: size_of::<LmnkContainerWriteParams>() as u32,
        container_flags: CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_IMMUTABLE,
        topology_crc32: 0xCAFE_BABE,
        reserved: 0,
        timestamp_epoch_sec: 1_700_000_000,
    };

    let mut tiny = [0u8; 64];
    let mut required = 0usize;
    assert_eq!(
        // SAFETY: Testing exact required-size reporting on `LMNK_ERR_BUFFER_TOO_SMALL`.
        unsafe {
            lmnk_container_write(
                &wp,
                inputs.as_ptr(),
                inputs.len(),
                tiny.as_mut_ptr(),
                tiny.len(),
                &mut required,
            )
        },
        LMNK_ERR_BUFFER_TOO_SMALL
    );
    assert_eq!(required % 64, 0);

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
    assert_eq!(rep.version, CONTAINER_VERSION_V07);
    assert_eq!(rep.section_count, 5);
    assert_eq!(rep.topology_crc32, 0xCAFE_BABE);

    // Zero-copy section lookup preserves provenance and bytes under Miri Strict Provenance.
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
    assert_eq!(
        // SAFETY: Valid container and view output.
        unsafe {
            lmnk_container_find_section(
                buf.as_ptr(),
                written,
                SECTION_KIND_BLAKE3_DIGEST,
                &mut view,
            )
        },
        LMNK_OK
    );
    assert_eq!(view.payload_len, 32);
    // SAFETY: `payload_ptr` points inside `buf` for `payload_len` bytes.
    let found_slice = unsafe { core::slice::from_raw_parts(view.payload_ptr, view.payload_len) };
    assert_eq!(found_slice, &sec_b3);

    // Absent section returns LMNK_ERR_NOT_FOUND.
    assert_eq!(
        // SAFETY: Valid container and view output.
        unsafe {
            lmnk_container_find_section(buf.as_ptr(), written, SECTION_KIND_TRACE_BANK, &mut view)
        },
        LMNK_ERR_NOT_FOUND
    );
    assert!(view.payload_ptr.is_null());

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

    // Version mismatch -> LMNK_ERR_VERSION_MISMATCH.
    let mut old_ver = buf;
    old_ver[4..8].copy_from_slice(&0x0000_0600u32.to_le_bytes());
    assert_eq!(
        // SAFETY: Valid slice with legacy v0.6.0 version.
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

    // Overlapping `out_buf` and section payload -> LMNK_ERR_INVALID_ARGUMENT without aliasing UB.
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
        LMNK_ERR_INVALID_ARGUMENT
    );

    // Overlapping `bytes` and `report_out`/`view_out` -> LMNK_ERR_INVALID_ARGUMENT without UB.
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
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut view_alias = LmnkContainerSectionView {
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
        LMNK_ERR_INVALID_ARGUMENT
    );

    // Overlapping `slots_16x64` and `out` in composer -> LMNK_ERR_INVALID_ARGUMENT without UB.
    let mut comp_alias = ComposedVector64::zeroed();
    let comp_mut = ptr::from_mut(&mut comp_alias);
    let comp_slots_ptr = comp_mut.cast::<i8>().cast_const();
    let comp_params = LmnkComposeSlotsParams {
        struct_size: size_of::<LmnkComposeSlotsParams>() as u32,
        weights_q7: [1; SLOT_COUNT],
        source_mask: 1,
        pull_mask: 1,
        reject_mask: 0,
        slot_count: 1,
        global_scale_q7: 64,
        reserved: [0; 4],
    };
    assert_eq!(
        // SAFETY: Testing fail-closed overlap rejection before forming `&mut`.
        unsafe {
            lmnk_compose_signed_slots_16x64(
                comp_slots_ptr,
                size_of::<ComposedVector64>(),
                &comp_params,
                comp_mut,
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // Verify alignment constants are powers of two.
    assert!(align_of::<LmnkAbiInfo>().is_power_of_two());
    assert!(align_of::<BoundaryPulse>() == 64);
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
    input.scope = ScopeFrame::new(0b0011, 0b0001, 0, 0);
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
    };
    let mut pulse_uninit = MaybeUninit::<BoundaryPulse>::uninit();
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
                ov_base.cast::<BoundaryPulse>(),
                ptr::null_mut(),
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // 3. Composer into completely uninitialized `ComposedVector64`.
    let flat = [1i8; SLOT_COUNT * VECTOR_LEN];
    let comp_params = LmnkComposeSlotsParams {
        struct_size: size_of::<LmnkComposeSlotsParams>() as u32,
        weights_q7: [64; SLOT_COUNT],
        source_mask: 1,
        pull_mask: 1,
        reject_mask: 0,
        slot_count: 1,
        global_scale_q7: 64,
        reserved: [0; 4],
    };
    let mut comp_uninit = MaybeUninit::<ComposedVector64>::uninit();
    assert_eq!(
        // SAFETY: All pointers are valid, aligned, and non-overlapping.
        unsafe {
            lmnk_compose_signed_slots_16x64(
                flat.as_ptr(),
                flat.len(),
                &comp_params,
                comp_uninit.as_mut_ptr(),
            )
        },
        LMNK_OK
    );
    // SAFETY: `lmnk_compose_signed_slots_16x64` initialized `comp_uninit`.
    let _comp_out = unsafe { comp_uninit.assume_init() };

    // 4. TraceBank INIT into uninit bank + uninit result, plus overlap rejection.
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
    let mut tbank = unsafe { tbank_uninit.assume_init() };
    // SAFETY: `tr_uninit` was initialized by `lmnk_trace_bank_step`.
    let tr = unsafe { tr_uninit.assume_init() };
    assert_eq!(tr.active_count, 0);
    let tbank_ptr = ptr::from_mut(&mut tbank);
    assert_eq!(
        // SAFETY: Testing fail-closed overlap rejection between `bank_inout` and `result_out`.
        unsafe {
            lmnk_trace_bank_step(
                tbank_ptr,
                &tp_init,
                tbank_ptr.cast::<LmnkTraceBankStepResult>(),
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // 5. BoundBank INIT into uninit bank + uninit summary, plus overlap rejection.
    let mut bbank_uninit = MaybeUninit::<LmnkBoundBank>::uninit();
    let bp_init = LmnkBoundBankObserveParams {
        struct_size: size_of::<LmnkBoundBankObserveParams>() as u32,
        op: LMNK_BOUND_OP_INIT,
        axis_count: 1,
        reserved: [0; 3],
        specs: [PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40); LMNK_BOUND_BANK_MAX_AXES],
        samples_q15: [8_000; LMNK_BOUND_BANK_MAX_AXES],
        fault_mask: 0,
        reserved_tail: [0; 3],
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
        LMNK_ERR_INVALID_ARGUMENT
    );

    // 6. HorizonMap INIT into uninit map + uninit result, plus overlap rejection.
    let mut hmap_uninit = MaybeUninit::<LmnkHorizonMap>::uninit();
    let hp_init = LmnkHorizonMapStepParams {
        struct_size: size_of::<LmnkHorizonMapStepParams>() as u32,
        op: LMNK_HORIZON_OP_INIT,
        epoch_id: 0,
        face: CutFaceRaw::empty(),
        seam_policy: SeamPolicy::with_egress_triad(),
        decay_shift: 1,
        reserved: [0; 3],
    };
    let mut hr_uninit = MaybeUninit::<LmnkHorizonMapStepResult>::uninit();
    // SAFETY: Initialize only the leading `struct_size` field of `hr_uninit`.
    unsafe {
        ptr::addr_of_mut!((*hr_uninit.as_mut_ptr()).struct_size)
            .write(size_of::<LmnkHorizonMapStepResult>() as u32);
    }
    assert_eq!(
        // SAFETY: All pointers are valid, aligned, and non-overlapping.
        unsafe {
            lmnk_horizon_map_step(hmap_uninit.as_mut_ptr(), &hp_init, hr_uninit.as_mut_ptr())
        },
        LMNK_OK
    );
    // SAFETY: `lmnk_horizon_map_step(INIT)` initialized both outputs.
    let mut hmap = unsafe { hmap_uninit.assume_init() };
    // SAFETY: `hr_uninit` was initialized by `lmnk_horizon_map_step`.
    let hr = unsafe { hr_uninit.assume_init() };
    assert_eq!(hr.active_count, 0);
    let hmap_ptr = ptr::from_mut(&mut hmap);
    assert_eq!(
        // SAFETY: Testing fail-closed overlap rejection between `map_inout` and `result_out`.
        unsafe {
            lmnk_horizon_map_step(
                hmap_ptr,
                &hp_init,
                hmap_ptr.cast::<LmnkHorizonMapStepResult>(),
            )
        },
        LMNK_ERR_INVALID_ARGUMENT
    );

    // 7. Container write/verify/find into completely uninitialized buffers and output structs.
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
        reserved: 0,
        timestamp_epoch_sec: 1_700_000_000,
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
    assert_eq!(view.payload_len, payload.len());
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
    let mut pulse = BoundaryPulse::zeroed();
    let mut dec = LmnkKernelStepDecision {
        struct_size: size_of::<LmnkKernelStepDecision>() as u32,
        ..Default::default()
    };
    let valid_step_params = LmnkKernelStepParams {
        struct_size: size_of::<LmnkKernelStepParams>() as u32,
        scope: ScopeFrame::new(1, 1, 0, 0),
        observations: [PortObservation::unobserved(); MAX_PORTS],
        load_sample_q15: 0,
        external_fault: 0,
        reserved: 0,
        lane_scores_q7: [0; MAX_LANES],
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
    // 2. Undersized LmnkComposeSlotsParams.
    let slots = [[0i8; VECTOR_LEN]; SLOT_COUNT];
    let mut composed = ComposedVector64::zeroed();
    assert_eq!(
        // SAFETY: `tiny_ptr` is 8-byte aligned and readable for 4-byte leading `struct_size`.
        unsafe {
            lmnk_compose_signed_slots_16x64(
                slots.as_ptr().cast::<i8>(),
                SLOT_COUNT * VECTOR_LEN,
                tiny_ptr.cast::<LmnkComposeSlotsParams>(),
                &mut composed,
            )
        },
        LMNK_ERR_STRUCT_SIZE
    );
    // 3. Undersized LmnkBoundBankObserveParams.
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
    // 5. Undersized LmnkHorizonMapStepParams.
    let mut hmap_uninit = MaybeUninit::<LmnkHorizonMap>::uninit();
    let mut hres = LmnkHorizonMapStepResult {
        struct_size: size_of::<LmnkHorizonMapStepResult>() as u32,
        ..Default::default()
    };
    assert_eq!(
        // SAFETY: `tiny_ptr` is 8-byte aligned and readable for 4-byte leading `struct_size`.
        unsafe {
            lmnk_horizon_map_step(
                hmap_uninit.as_mut_ptr(),
                tiny_ptr.cast::<LmnkHorizonMapStepParams>(),
                &mut hres,
            )
        },
        LMNK_ERR_STRUCT_SIZE
    );
    // 6. Undersized LmnkContainerWriteParams.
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

    // FFI-P1-2: Uninitialized `LmnkTraceBank` and `LmnkHorizonMap` passed with invalid op or
    // invalid op-specific arguments must fail before creating `&mut` references (zero Miri UB).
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

    let bad_horizon_op = LmnkHorizonMapStepParams {
        struct_size: size_of::<LmnkHorizonMapStepParams>() as u32,
        op: 99,
        epoch_id: 0,
        face: CutFaceRaw::empty(),
        seam_policy: SeamPolicy::with_egress_triad(),
        decay_shift: 1,
        reserved: [0; 3],
    };
    assert_eq!(
        // SAFETY: Testing fail-closed rejection on invalid op before dereferencing `hmap_uninit`.
        unsafe { lmnk_horizon_map_step(hmap_uninit.as_mut_ptr(), &bad_horizon_op, &mut hres) },
        LMNK_ERR_INVALID_ARGUMENT
    );
    let mut bad_face = CutFaceRaw::empty();
    bad_face.polarity = 0xFF; // invalid polarity discriminant
    let bad_horizon_arg = LmnkHorizonMapStepParams {
        struct_size: size_of::<LmnkHorizonMapStepParams>() as u32,
        op: LMNK_HORIZON_OP_RETAIN,
        epoch_id: 1,
        face: bad_face,
        seam_policy: SeamPolicy::with_egress_triad(),
        decay_shift: 1,
        reserved: [0; 3],
    };
    assert_eq!(
        // SAFETY: Testing fail-closed rejection on invalid CutFaceRaw polarity before deref.
        unsafe { lmnk_horizon_map_step(hmap_uninit.as_mut_ptr(), &bad_horizon_arg, &mut hres) },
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
        reserved_tail: [0; 3],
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
