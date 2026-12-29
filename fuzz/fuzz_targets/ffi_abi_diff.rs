// name: fuzz/fuzz_targets/ffi_abi_diff.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Differential libFuzzer target checking 1:1 parity between C-ABI exports and Rust `Lv.0..=Lv.2`.

#![no_main]

use core::mem::size_of;

use libfuzzer_sys::fuzz_target;
use liminika_core::{
    Aligned64, BoundBank, BoundSummary, CONTAINER_FLAG_SNAPSHOT, CONTAINER_FORMAT_VERSION,
    CONTAINER_PROFILE_STATE, ContainerView, SECTION_KIND_KERNEL_STATE, SectionInput, TraceBank,
    TraceDeposit, encode_container, required_container_len,
};
use liminika_ffi::*;
use liminika_kernel::{
    ContactLens, JunctionPolicy, KERNEL_MODE_STRICT, KernelInput, KernelMode, KernelPolicy,
    KernelState, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_TEMPORAL,
    PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
    step_kernel,
};
use liminika_liminal::{
    AgeEpochs, ConfinedShadowFrame, LACUNA_CODE_INTERIOR, LANES4_ACTIVE_MASK_ALL, Lacuna,
    LacunaRuleTable, Lanes4, POLICY_TAG_KNOWN_MASK, POLICY_TAG_PINNED_GUARD, PolicyTag,
    PortObservation, PublicShadowFrame, Q7_MAX, Q15_UNIT, RESTRICT_KNOWN_MASK, RESTRICT_PINNED,
    SHADOW_BRANCH_FLAG_CONFINED, SHADOW_BRANCH_FLAG_MASKED, SHADOW_BRANCH_FLAG_VETOED,
    SHADOW_BRANCH_KNOWN_FLAGS, SHADOW_NO_SELECTION, SHADOW_ZONE_CONFINED, SHADOW_ZONE_PUBLIC_ONLY,
    ScopeFrame, ScopeMasks, ShadowBranch, TagClause,
};

const ZERO_BOUND_SPEC: PhysicalBoundSpec = PhysicalBoundSpec {
    ceiling_q15: 0,
    floor_q15: 0,
    ema_shift: 0,
    recovery_q7: 0,
    min_headroom_q7: 0,
    reserved: 0,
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
    assert_eq!(info.container_version_hex, CONTAINER_FORMAT_VERSION);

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
        PolicyTag::new(cur.next_u8() & POLICY_TAG_KNOWN_MASK),
        cur.next_u8() & 0x07,
        PORT_ROLE_TEMPORAL,
    );
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b11, 0b01, 96, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo.valid_port_mask = 0;
    topo.pinned_port_mask = 0;

    // SAFETY: `topo` is valid and aligned.
    assert_eq!(unsafe { lmnk_topology_finalize(&mut topo) }, LMNK_OK);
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
    let junction_policy = JunctionPolicy::with_egress_triad();
    let ffi_policy = LmnkKernelPolicy {
        struct_size: size_of::<LmnkKernelPolicy>() as u32,
        bound_spec,
        residual: LmnkResidualPolicy {
            mode: KERNEL_MODE_STRICT,
            decay_shift: 2,
            emit_cost_q7: 16,
            floor_q7: floor0,
        },
        contact_lens,
        junction_policy,
        step_budget_limit: 4,
        reserved: [0; 7],
        reserved_tail: 0,
    };
    let rust_policy = KernelPolicy {
        bound_spec,
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, floor0),
        contact_lens,
        junction_policy,
        step_budget_limit: 4,
    };

    let mut rust_input = KernelInput::empty();
    rust_input.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: (cur.next_u8() & 0x03) as u16,
        read: (cur.next_u8() & 0x03) as u16,
        write: (cur.next_u8() & 0x03) as u16,
    });
    rust_input.load_sample_q15 = cur.next_u16() % (Q15_UNIT + 1);
    rust_input.external_fault = (cur.next_u8() & 1) != 0;
    for p in 0..2 {
        rust_input.observations[p] = PortObservation {
            locality_sig: cur.next_u32(),
            pressure_q15: cur.next_u16() % (Q15_UNIT + 1),
            lacuna_code: cur.next_u8() & 0x03,
            policy_tag: cur.next_u8() & POLICY_TAG_KNOWN_MASK,
            restrict_mask: cur.next_u8() & RESTRICT_KNOWN_MASK,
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
        reserved_tail: 0,
    };
    let mut ffi_pulse = LmnkBoundaryPulse::zeroed();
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
    assert_eq!(ffi_pulse.into_liminal(), rust_dec.pulse);
    assert_eq!(ffi_state, rust_state);

    // 2b. Public default eval & 64B Lacuna rule-table exports.
    let active_mask = cur.next_u8() & LANES4_ACTIVE_MASK_ALL;
    let lanes = [
        if (active_mask & 0x01) != 0 {
            Lacuna::from_code(cur.next_u8() & 3)
        } else {
            Lacuna::Unobserved
        },
        if (active_mask & 0x02) != 0 {
            Lacuna::from_code(cur.next_u8() & 3)
        } else {
            Lacuna::Unobserved
        },
        if (active_mask & 0x04) != 0 {
            Lacuna::from_code(cur.next_u8() & 3)
        } else {
            Lacuna::Unobserved
        },
        if (active_mask & 0x08) != 0 {
            Lacuna::from_code(cur.next_u8() & 3)
        } else {
            Lacuna::Unobserved
        },
    ];
    let lanes4_raw = Lanes4::from_all_lanes(lanes).raw();
    let pub_params = LmnkPublicEvalParams {
        struct_size: size_of::<LmnkPublicEvalParams>() as u32,
        locality_sig: cur.next_u32(),
        pressure_q15: cur.next_u16() % (Q15_UNIT + 1),
        load_sample_q15: cur.next_u16() % (Q15_UNIT + 1),
        raw_lanes4: lanes4_raw,
        policy_tag: 0,
        restrict_mask: 0,
        conflict_q7: cur.next_u8() % (Q7_MAX + 1),
        deficit_q7: cur.next_u8() % (Q7_MAX + 1),
        confidence_q7: cur.next_u8() % (Q7_MAX + 1),
        external_fault: cur.next_u8() & 1,
        active_mask,
        reserved: [0; 4],
        reserved_tail: 0,
    };
    let mut pub_pulse = LmnkBoundaryPulse::zeroed();
    // SAFETY: Valid aligned disjoint buffers.
    let pub_st = unsafe { lmnk_eval_public_default(&pub_params, &mut pub_pulse) };
    assert_eq!(pub_st, LMNK_OK);

    let mut raw_tbl = [0u8; 64];
    for b in &mut raw_tbl {
        *b = cur.next_u8();
    }
    let fuzzed_tbl = LmnkLacunaRuleTable { packed: raw_tbl };
    // SAFETY: Valid aligned pointer.
    let tv_st = unsafe { lmnk_lacuna_table_validate(&fuzzed_tbl) };
    assert_eq!(
        tv_st == LMNK_OK,
        LacunaRuleTable::validate_raw_bytes(&raw_tbl).is_ok()
    );
    let mut eval_out = 0u8;
    // SAFETY: Valid disjoint pointers.
    let te_st =
        unsafe { lmnk_lacuna_table_eval(&fuzzed_tbl, cur.next_u8(), cur.next_u8(), &mut eval_out) };
    if tv_st == LMNK_OK {
        assert!(te_st == LMNK_OK || te_st == LMNK_ERR_INVALID_ARGUMENT);
    }

    // 2c. Strict width-4 Shadow selector Rust vs FFI parity.
    let sh_zone = cur.next_u8() & 1;
    let sh_active = cur.next_u8() & 0x0F;
    let sh_required = cur.next_u8() & sh_active;
    let mut ffi_branches = [LmnkShadowBranch::default(); 4];
    let mut rust_branches = [ShadowBranch::inactive(); 4];
    for i in 0..4usize {
        if (sh_active & (1u8 << i)) != 0 {
            let lac = cur.next_u8() & 3;
            let mut fl = cur.next_u8() & SHADOW_BRANCH_KNOWN_FLAGS;
            if sh_zone == SHADOW_ZONE_PUBLIC_ONLY {
                fl &= !SHADOW_BRANCH_FLAG_CONFINED;
            }
            if (fl & SHADOW_BRANCH_FLAG_VETOED) != 0 && (fl & SHADOW_BRANCH_FLAG_MASKED) != 0 {
                fl &= !SHADOW_BRANCH_FLAG_MASKED;
            }
            let cost = cur.next_u32();
            let tag = cur.next_u32();
            ffi_branches[i] = LmnkShadowBranch {
                lacuna: lac,
                flags: fl,
                reserved: 0,
                cost,
                branch_tag: tag,
                reserved_tail: 0,
            };
            rust_branches[i] = ShadowBranch::try_from_raw(lac, fl, cost, tag).unwrap();
        }
    }
    let sh_params = LmnkShadowSelectParams {
        struct_size: size_of::<LmnkShadowSelectParams>() as u32,
        zone_mode: sh_zone,
        active_mask: sh_active,
        required_mask: sh_required,
        flags: 0,
        branches: ffi_branches,
        reserved_tail: 0,
    };
    let mut sh_out = LmnkShadowVerdict {
        struct_size: size_of::<LmnkShadowVerdict>() as u32,
        ..Default::default()
    };
    // SAFETY: Valid aligned disjoint buffers.
    let sh_st = unsafe { lmnk_shadow_select_best(&sh_params, &mut sh_out) };
    assert_eq!(sh_st, LMNK_OK);
    if sh_zone == SHADOW_ZONE_PUBLIC_ONLY {
        let rv = PublicShadowFrame::try_new(rust_branches, sh_active, sh_required)
            .unwrap()
            .select_best();
        assert_eq!(sh_out.status, rv.status().code());
        assert_eq!(sh_out.outcome_lacuna, rv.outcome_lacuna().code());
        assert_eq!(
            sh_out.selected_slot,
            rv.selected_slot().unwrap_or(SHADOW_NO_SELECTION)
        );
        assert_eq!(sh_out.why_rejected_mask, rv.why_rejected_mask());
    } else {
        assert_eq!(sh_zone, SHADOW_ZONE_CONFINED);
        let rv = ConfinedShadowFrame::try_new(rust_branches, sh_active, sh_required)
            .unwrap()
            .select_best();
        assert_eq!(sh_out.status, rv.status().code());
        assert_eq!(sh_out.outcome_lacuna, rv.outcome_lacuna().code());
        assert_eq!(
            sh_out.selected_slot,
            rv.selected_slot().unwrap_or(SHADOW_NO_SELECTION)
        );
        assert_eq!(sh_out.why_rejected_mask, rv.why_rejected_mask());
    }

    // 3. State bank exports parity (TraceBank, BoundBank).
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
        specs: [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES],
        bounds: [liminika_kernel::ResourceBound::default(); LMNK_BOUND_BANK_MAX_AXES],
    };
    let mut bspecs = [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES];
    bspecs[0] = PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40);
    let bp = LmnkBoundBankObserveParams {
        struct_size: size_of::<LmnkBoundBankObserveParams>() as u32,
        op: LMNK_BOUND_OP_INIT,
        axis_count: 1,
        reserved: [0; 3],
        specs: bspecs,
        samples_q15: [load0, 0, 0, 0, 0, 0, 0, 0],
        fault_mask: 0,
        reserved_pad: [0; 3],
        reserved_tail: 0,
    };
    let mut bsum = BoundSummary::default();
    let bound_st = {
        // SAFETY: Valid aligned disjoint buffers.
        unsafe { lmnk_bound_bank_observe(&mut bbank, &bp, &mut bsum) }
    };
    assert_eq!(bound_st, LMNK_OK);
    let rust_bb = BoundBank::new([bp.specs[0]], [load0]).unwrap();
    assert_eq!(bsum, rust_bb.summary());

    // 4. Container exports: raw fuzz bytes fail-closed + valid write/verify/find parity.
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
        container_flags: CONTAINER_FLAG_SNAPSHOT,
        topology_crc32: sig,
        profile_kind: CONTAINER_PROFILE_STATE,
        format_minor: 0,
        domain_tag: 1,
        reserved_tail: 0,
    };
    let mut ffi_buf = vec![0u8; req_len];
    let mut rust_buf = vec![0u8; req_len];
    let mut written = 0usize;
    let rust_written = encode_container(
        CONTAINER_PROFILE_STATE,
        wp.container_flags,
        sig,
        1,
        &rust_sec,
        &mut rust_buf,
    )
    .unwrap();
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
        ..Default::default()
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

    // 5. Adversarial misaligned pointer check (provenance-preserving).
    let mut raw_align = Aligned64([0u8; 128]);
    // SAFETY: Offset `+1` stays strictly in-bounds of `raw_align.0`.
    let mis = unsafe { raw_align.0.as_mut_ptr().add(1).cast::<LmnkAbiInfo>() };
    // SAFETY: Alignment guard rejects before any dereference.
    assert_eq!(unsafe { lmnk_abi_info(mis) }, LMNK_ERR_ALIGNMENT);
});
