// name: fuzz/fuzz_targets/ffi_abi_diff.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]

use core::mem::size_of;
use core::ptr;

use libfuzzer_sys::fuzz_target;
use liminika_core::{
    Aligned64, BoundBank, BoundSummary, CONTAINER_FLAG_IMMUTABLE, CONTAINER_FLAG_SNAPSHOT,
    ComposeRequest, ComposedVector64, ContainerView, HorizonMap, SECTION_KIND_KERNEL_STATE,
    SLOT_COUNT, SectionInput, TraceBank, TraceDeposit, VECTOR_LEN, compose_signed_slots_16x64,
    encode_container, required_container_len,
};
use liminika_ffi::*;
use liminika_kernel::{
    ContactLens, CutFace, CutFaceRaw, CutShape, KERNEL_MODE_STRICT, KernelInput, KernelMode,
    KernelPolicy, KernelState, LANE_FLAG_BYPASS_OK, LaneSpec, MIN_OVERLAP_BITS, PORT_ROLE_ANCHOR,
    PORT_ROLE_HYPOTHESIS, PORT_ROLE_TEMPORAL, PhysicalBoundSpec, PortSpec, ResonancePolicy,
    SEAM_POLARITY_ACTUAL, SEAM_POLARITY_PREDICTED, SeamPolicy, SpaceTopology,
    TOPOLOGY_FLAG_ALLOW_BYPASS, step_kernel,
};
use liminika_liminal::{
    AgeEpochs, BoundaryPulse, LACUNA_CODE_INTERIOR, LogicalEpoch, POLICY_TAG_PINNED_GUARD,
    PolicyTag, PortObservation, Predicted, Q7_MAX, Q15_UNIT, RESTRICT_EPHEMERAL, RESTRICT_PINNED,
    ScopeFrame, TagClause,
};

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn next_u8(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    fn next_u16(&mut self) -> u16 {
        u16::from_le_bytes([self.next_u8(), self.next_u8()])
    }

    fn next_u32(&mut self) -> u32 {
        u32::from_le_bytes([
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
        ])
    }
}

fuzz_target!(|data: &[u8]| {
    let mut cur = ByteCursor { data, pos: 0 };

    // 1. Handshake & ABI info exports.
    assert_eq!(lmnk_abi_version_hex(), LMNK_ABI_VERSION_HEX);
    let _ = lmnk_abi_version_string();
    let _ = lmnk_status_to_string(cur.next_u32() as i32);

    let mut info = LmnkAbiInfo {
        struct_size: size_of::<LmnkAbiInfo>() as u32,
        ..Default::default()
    };
    // SAFETY: `info` is valid, aligned, and has exact `struct_size`.
    assert_eq!(unsafe { lmnk_abi_info(&mut info) }, LMNK_OK);

    // 2. Kernel exports: Rust vs FFI bit-exact parity.
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 2;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR | PORT_ROLE_TEMPORAL,
    );
    topo.ports[1] = PortSpec::new(
        PolicyTag::new(cur.next_u8() & 0x1F),
        cur.next_u8() & 0x07,
        PORT_ROLE_HYPOTHESIS | PORT_ROLE_TEMPORAL,
    );
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b11, 0b01, 96, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    // SAFETY: `topo` is valid and aligned.
    assert_eq!(unsafe { lmnk_topology_validate(&topo) }, LMNK_OK);

    let load0 = cur.next_u16() % (Q15_UNIT + 1);
    let floor0 = cur.next_u8() % (Q7_MAX + 1);
    let mut ffi_state = KernelState::default();
    let mut rust_state = KernelState::new(load0, floor0);
    let init_st = {
        // SAFETY: `ffi_state` is valid aligned writable storage.
        unsafe { lmnk_kernel_state_init(load0, floor0, &mut ffi_state) }
    };
    assert_eq!(init_st, LMNK_OK);
    assert_eq!(ffi_state, rust_state);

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
            floor_q7: floor0,
        },
        contact_lens,
        seam_policy,
        step_budget_limit: 4,
        max_k: 4,
        reserved: [0; 2],
    };
    let rust_policy = KernelPolicy {
        bound_spec,
        resonance: ResonancePolicy::new(KernelMode::Strict, 2, 16, floor0),
        contact_lens,
        seam_policy,
        step_budget_limit: 4,
        max_k: 4,
    };

    let mut rust_input = KernelInput::empty();
    rust_input.scope = ScopeFrame::new(
        (cur.next_u8() & 0x03) as u16,
        (cur.next_u8() & 0x03) as u16,
        (cur.next_u8() & 0x03) as u16,
        0,
    );
    rust_input.load_sample_q15 = cur.next_u16() % (Q15_UNIT + 1);
    rust_input.external_fault = (cur.next_u8() & 1) != 0;
    for p in 0..2 {
        rust_input.observations[p] = PortObservation {
            locality_sig: cur.next_u32(),
            pressure_q15: cur.next_u16() % (Q15_UNIT + 1),
            lacuna_code: cur.next_u8() & 0x03,
            policy_tag: cur.next_u8() & 0x1F,
            restrict_mask: cur.next_u8() & 0x1F,
            conflict_q7: cur.next_u8() % (Q7_MAX + 1),
            confidence_q7: cur.next_u8() % (Q7_MAX + 1),
            age_epochs: AgeEpochs::new(cur.next_u8() % 4),
            ..PortObservation::unobserved()
        };
    }

    let ffi_params = LmnkKernelStepParams {
        struct_size: size_of::<LmnkKernelStepParams>() as u32,
        scope: rust_input.scope,
        observations: rust_input.observations,
        load_sample_q15: rust_input.load_sample_q15,
        external_fault: u8::from(rust_input.external_fault),
        reserved: 0,
        lane_scores_q7: rust_input.lane_scores_q7,
    };
    let mut ffi_pulse = BoundaryPulse::zeroed();
    let mut ffi_dec = LmnkKernelStepDecision {
        struct_size: size_of::<LmnkKernelStepDecision>() as u32,
        ..Default::default()
    };
    let rust_dec = step_kernel(&topo, &rust_policy, &mut rust_state, &rust_input);
    let step_st = {
        // SAFETY: All pointers are aligned, valid, and strictly disjoint.
        unsafe {
            lmnk_kernel_step(
                &topo,
                &ffi_policy,
                &mut ffi_state,
                &ffi_params,
                &mut ffi_pulse,
                &mut ffi_dec,
            )
        }
    };
    assert_eq!(step_st, LMNK_OK);
    assert_eq!(ffi_pulse, rust_dec.pulse);
    assert_eq!(ffi_state, rust_state);

    // 3. Composer export parity.
    let mut slots = [[0i8; VECTOR_LEN]; SLOT_COUNT];
    let mut flat = [0i8; SLOT_COUNT * VECTOR_LEN];
    let seed_b = cur.next_u8() as i8;
    for e in 0..VECTOR_LEN {
        let v = seed_b.wrapping_add(e as i8);
        slots[0][e] = v;
        flat[e] = v;
    }
    let mut weights = [0u8; SLOT_COUNT];
    weights[0] = cur.next_u8();
    let req = ComposeRequest {
        weights_q7: weights,
        slot_count: 1,
        source_mask: 1,
        pull_mask: 1,
        reject_mask: 0,
        global_scale_q7: cur.next_u8() % 129,
    };
    let ffi_cparams = LmnkComposeSlotsParams {
        struct_size: size_of::<LmnkComposeSlotsParams>() as u32,
        weights_q7: weights,
        source_mask: 1,
        pull_mask: 1,
        reject_mask: 0,
        slot_count: 1,
        global_scale_q7: req.global_scale_q7,
        reserved: [0; 4],
    };
    let mut ffi_vec = ComposedVector64::zeroed();
    let comp_st = {
        // SAFETY: Aligned disjoint buffers with exact length `flat.len()`.
        unsafe {
            lmnk_compose_signed_slots_16x64(flat.as_ptr(), flat.len(), &ffi_cparams, &mut ffi_vec)
        }
    };
    assert_eq!(comp_st, LMNK_OK);
    assert_eq!(ffi_vec, compose_signed_slots_16x64(&slots, &req));

    // 4. State bank exports parity (TraceBank, BoundBank, HorizonMap).
    let mut tbank = LmnkTraceBank::default();
    let mut rust_tbank = TraceBank::<16>::empty();
    let sig = cur.next_u32();
    let tp = LmnkTraceBankStepParams {
        struct_size: size_of::<LmnkTraceBankStepParams>() as u32,
        op: LMNK_TRACE_OP_DEPOSIT,
        id: 1,
        locality_sig: sig,
        policy_tag: POLICY_TAG_PINNED_GUARD,
        restrict_mask: RESTRICT_PINNED,
        amount_q7: 48,
        floor_q7: 16,
        ..Default::default()
    };
    let mut tr = LmnkTraceBankStepResult {
        struct_size: size_of::<LmnkTraceBankStepResult>() as u32,
        ..Default::default()
    };
    let trace_st = {
        // SAFETY: Valid aligned disjoint buffers.
        unsafe { lmnk_trace_bank_step(&mut tbank, &tp, &mut tr) }
    };
    assert_eq!(trace_st, LMNK_OK);
    let _ = rust_tbank.deposit(TraceDeposit {
        id: 1,
        locality_sig: sig,
        policy_tag: PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        restrict_mask: RESTRICT_PINNED,
        amount_q7: 48,
        floor_q7: 16,
    });
    assert_eq!(tbank.slots[0], *rust_tbank.get(0).unwrap());

    let mut bbank = LmnkBoundBank {
        axis_count: 0,
        reserved: [0; 3],
        specs: [PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40); LMNK_BOUND_BANK_MAX_AXES],
        bounds: [liminika_kernel::ResourceBound::default(); LMNK_BOUND_BANK_MAX_AXES],
    };
    let bp = LmnkBoundBankObserveParams {
        struct_size: size_of::<LmnkBoundBankObserveParams>() as u32,
        op: LMNK_BOUND_OP_INIT,
        axis_count: 1,
        reserved: [0; 3],
        specs: bbank.specs,
        samples_q15: [load0, 0, 0, 0, 0, 0, 0, 0],
        fault_mask: 0,
        reserved_tail: [0; 3],
    };
    let mut bsum = BoundSummary::default();
    let bound_st = {
        // SAFETY: Valid aligned disjoint buffers.
        unsafe { lmnk_bound_bank_observe(&mut bbank, &bp, &mut bsum) }
    };
    assert_eq!(bound_st, LMNK_OK);
    let rust_bb = BoundBank::new([bp.specs[0]], [load0]).unwrap();
    assert_eq!(bsum, rust_bb.summary());

    let mut hmap = LmnkHorizonMap::default();
    let mut rust_hmap = HorizonMap::<16>::empty();
    let shape = CutShape::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
    let pred_raw = CutFaceRaw {
        channel_id: 1,
        polarity: SEAM_POLARITY_PREDICTED,
        depth: 1,
        shape,
        policy_tag: PolicyTag::NONE,
        restrict_mask: RESTRICT_EPHEMERAL,
        energy_q7: 40,
        temporal_kind: 0,
        source_sig: sig,
    };
    let mut hp = LmnkHorizonMapStepParams {
        struct_size: size_of::<LmnkHorizonMapStepParams>() as u32,
        op: LMNK_HORIZON_OP_RETAIN,
        epoch_id: 1,
        face: pred_raw,
        seam_policy,
        decay_shift: 2,
        reserved: [0; 3],
    };
    let mut hr = LmnkHorizonMapStepResult {
        struct_size: size_of::<LmnkHorizonMapStepResult>() as u32,
        ..Default::default()
    };
    let ret_st = {
        // SAFETY: Valid aligned disjoint buffers.
        unsafe { lmnk_horizon_map_step(&mut hmap, &hp, &mut hr) }
    };
    assert_eq!(ret_st, LMNK_OK);
    let pred_face = CutFace::<Predicted>::from_raw_verified(pred_raw).unwrap();
    assert!(rust_hmap.retain_predicted(pred_face, LogicalEpoch::new(1)));
    hp.op = LMNK_HORIZON_OP_PROBE;
    hp.face = CutFaceRaw {
        channel_id: 2,
        polarity: SEAM_POLARITY_ACTUAL,
        depth: 0,
        shape,
        policy_tag: PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        restrict_mask: 0,
        energy_q7: 80,
        temporal_kind: 0,
        source_sig: sig,
    };
    let ret_st = {
        // SAFETY: Valid aligned disjoint buffers.
        unsafe { lmnk_horizon_map_step(&mut hmap, &hp, &mut hr) }
    };
    assert_eq!(ret_st, LMNK_OK);
    let actual = CutFace::actual(
        2,
        shape,
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        0,
        80,
        sig,
    )
    .unwrap();
    assert_eq!(
        hr.found,
        u8::from(rust_hmap.probe_actual(&actual, &seam_policy).is_some())
    );

    // 5. Container exports: raw fuzz bytes fail-closed + valid write/verify/find parity.
    let mut rep = LmnkContainerVerifyReport {
        struct_size: size_of::<LmnkContainerVerifyReport>() as u32,
        ..Default::default()
    };
    // SAFETY: Passing raw fuzz slice with exact length `data.len()`.
    let raw_st = unsafe { lmnk_container_verify(data.as_ptr(), data.len(), &mut rep) };
    assert_eq!(raw_st == LMNK_OK, ContainerView::parse(data).is_ok());

    let payload = [LACUNA_CODE_INTERIOR; 16];
    let ffi_sec = [LmnkSectionInput {
        payload: payload.as_ptr(),
        payload_len: payload.len(),
        kind: SECTION_KIND_KERNEL_STATE,
        flags: 0,
        reserved: 0,
    }];
    let rust_sec = [SectionInput {
        kind: SECTION_KIND_KERNEL_STATE,
        flags: 0,
        payload: &payload,
    }];
    let req_len = required_container_len(&rust_sec).unwrap();
    let wp = LmnkContainerWriteParams {
        struct_size: size_of::<LmnkContainerWriteParams>() as u32,
        container_flags: CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_IMMUTABLE,
        topology_crc32: sig,
        reserved: 0,
        timestamp_epoch_sec: 1,
    };
    let mut ffi_buf = vec![0u8; req_len];
    let mut rust_buf = vec![0u8; req_len];
    let mut written = 0usize;
    let rust_written =
        encode_container(wp.container_flags, sig, 1, &rust_sec, &mut rust_buf).unwrap();
    let write_st = {
        // SAFETY: Aligned disjoint buffers with exact capacity `req_len`.
        unsafe {
            lmnk_container_write(
                &wp,
                ffi_sec.as_ptr(),
                1,
                ffi_buf.as_mut_ptr(),
                ffi_buf.len(),
                &mut written,
            )
        }
    };
    assert_eq!(write_st, LMNK_OK);
    assert_eq!(written, rust_written);
    assert_eq!(ffi_buf, rust_buf);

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
    let find_st = {
        // SAFETY: Valid encoded container and writable `view`.
        unsafe {
            lmnk_container_find_section(
                ffi_buf.as_ptr(),
                written,
                SECTION_KIND_KERNEL_STATE,
                &mut view,
            )
        }
    };
    assert_eq!(find_st, LMNK_OK);

    // 6. Adversarial misaligned pointer check (provenance-preserving).
    let mut raw_align = Aligned64([0u8; 128]);
    // SAFETY: Offset `+1` stays strictly in-bounds of `raw_align.0`.
    let mis = unsafe { raw_align.0.as_mut_ptr().add(1).cast::<LmnkAbiInfo>() };
    // SAFETY: Alignment guard rejects before any dereference.
    assert_eq!(unsafe { lmnk_abi_info(mis) }, LMNK_ERR_ALIGNMENT);
});
