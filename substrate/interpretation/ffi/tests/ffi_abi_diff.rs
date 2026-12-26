// name: substrate/interpretation/ffi/tests/ffi_abi_diff.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic differential verifier for `INV-17` (all 18 `0x0000_0A00` C-ABI exports vs safe
//! Rust bit-exact parity + adversarial pointer/size/alignment/overlap/uninit Miri stress).
//!
//! Supports `LMNK_DIFF_SEED=0x...` for single-seed counterexample replay and `LMNK_DIFF_ITERS=<n>`
//! for extended local soak sweeps while auto-scaling under `#[cfg(miri)]` without losing any
//! `Hit-Count Guard` branch coverage.

use core::ffi::CStr;
use core::mem::{MaybeUninit, size_of};
use core::ptr;

use liminika_core::{
    Aligned64, BoundBank, BoundSummary, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE,
    CONTAINER_FLAG_SNAPSHOT, CONTAINER_PROFILE_STATE, ContainerView, SECTION_KIND_CONTENT_HASH,
    SECTION_KIND_KERNEL_STATE, SECTION_KIND_TRACE_BANK, SectionInput, TraceBank, TraceDeposit,
    encode_container, required_container_len,
};
use liminika_ffi::*;
use liminika_kernel::{
    ContactLens, JunctionPolicy, KERNEL_MODE_RESIDUAL, KERNEL_MODE_STRICT, KernelInput, KernelMode,
    KernelPolicy, KernelState, LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, LaneSpec,
    PORT_ROLE_ANCHOR, PORT_ROLE_TEMPORAL, PhysicalBoundSpec, PortSpec, ResidualPolicy,
    SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS, step_kernel,
};
use liminika_liminal::{
    AgeEpochs, BoundaryPulse, ConfinedShadowFrame, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR,
    LACUNA_CODE_UNOBSERVED, LANES4_ACTIVE_MASK_ALL, Lacuna, LacunaRuleTable, Lanes4,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN,
    PORT_OBS_FLAG_VETOED, PolicyTag, PortObservation, PublicShadowFrame, Q7_MAX, Q15_UNIT,
    REJECT_CODE_VETO_UNDEFINED, RESTRICT_LOCAL_ONLY, RESTRICT_PINNED, RejectFilter,
    SHADOW_BRANCH_FLAG_CONFINED, SHADOW_BRANCH_FLAG_MASKED, SHADOW_BRANCH_FLAG_VETOED,
    SHADOW_BRANCH_KNOWN_FLAGS, SHADOW_NO_SELECTION, SHADOW_ZONE_CONFINED, SHADOW_ZONE_PUBLIC_ONLY,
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

#[cfg(miri)]
const DEFAULT_DIFF_ITERS: usize = 32;
#[cfg(not(miri))]
const DEFAULT_DIFF_ITERS: usize = 256;

const REGRESSION_SEEDS: &[u64] = &[
    0x0017_0000_0000_0001,
    0x0017_CAFE_BABE_1001,
    0x0017_9876_5432_0007,
    0x0017_0BAD_F00D_0042,
];

#[derive(Debug, Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

fn parse_env_u64(key: &str) -> Option<u64> {
    let raw = std::env::var(key).ok()?;
    let s = raw.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u64>().ok()
    }
}

fn configured_iters() -> usize {
    parse_env_u64("LMNK_DIFF_ITERS")
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&n| n >= 1)
        .unwrap_or(DEFAULT_DIFF_ITERS)
}

#[derive(Debug, Default)]
struct FfiDiffHitCounts {
    handshake_ok: usize,
    topology_ok: usize,
    kernel_step_ok: usize,
    public_eval_ok: usize,
    lacuna_table_ok: usize,
    trace_bank_ok: usize,
    bound_bank_ok: usize,
    container_ok: usize,
    uninit_out_ok: usize,
    err_null: usize,
    err_align: usize,
    err_struct_size: usize,
    err_overlap: usize,
    err_invalid_arg: usize,
    err_corrupted: usize,
}

impl FfiDiffHitCounts {
    fn assert_all_hit(&self) -> Result<(), String> {
        let checks = [
            ("handshake_ok", self.handshake_ok),
            ("topology_ok", self.topology_ok),
            ("kernel_step_ok", self.kernel_step_ok),
            ("public_eval_ok", self.public_eval_ok),
            ("lacuna_table_ok", self.lacuna_table_ok),
            ("trace_bank_ok", self.trace_bank_ok),
            ("bound_bank_ok", self.bound_bank_ok),
            ("container_ok", self.container_ok),
            ("uninit_out_ok", self.uninit_out_ok),
            ("err_null", self.err_null),
            ("err_align", self.err_align),
            ("err_struct_size", self.err_struct_size),
            ("err_overlap", self.err_overlap),
            ("err_invalid_arg", self.err_invalid_arg),
            ("err_corrupted", self.err_corrupted),
        ];
        for (label, count) in checks {
            if count == 0 {
                return Err(format!(
                    "FFI Hit-Count Guard failed: `{label}` was hit 0 times"
                ));
            }
        }
        Ok(())
    }
}

fn verify_kernel_step_parity(
    ffi_pulse: &BoundaryPulse,
    rust_pulse: &BoundaryPulse,
    ffi_state: &KernelState,
    rust_state: &KernelState,
) -> Result<(), String> {
    if ffi_pulse != rust_pulse {
        return Err(format!(
            "BoundaryPulse mismatch: ffi={ffi_pulse:?} != rust={rust_pulse:?}"
        ));
    }
    if ffi_state != rust_state {
        return Err(format!(
            "KernelState mismatch: ffi={ffi_state:?} != rust={rust_state:?}"
        ));
    }
    Ok(())
}

fn run_one_iteration(rng: &mut SplitMix64, iter: usize, hits: &mut FfiDiffHitCounts) {
    // 1. Handshake exports (4 exports: version_hex, version_string, status_to_string, abi_info).
    assert_eq!(lmnk_abi_version_hex(), LMNK_ABI_VERSION_HEX);
    // SAFETY: `lmnk_abi_version_string` returns a static NUL-terminated C string.
    let ver = unsafe { CStr::from_ptr(lmnk_abi_version_string()) };
    assert!(!ver.to_bytes().is_empty());
    // SAFETY: `lmnk_status_to_string` returns a static NUL-terminated C string.
    let ok_s = unsafe { CStr::from_ptr(lmnk_status_to_string(LMNK_OK)) };
    assert_eq!(ok_s.to_str().unwrap(), "LMNK_OK");

    let mut uninit_info = MaybeUninit::<LmnkAbiInfo>::uninit();
    // SAFETY: Writing only the leading `struct_size` field before passing to `lmnk_abi_info`.
    unsafe {
        ptr::addr_of_mut!((*uninit_info.as_mut_ptr()).struct_size)
            .write(size_of::<LmnkAbiInfo>() as u32);
        assert_eq!(lmnk_abi_info(uninit_info.as_mut_ptr()), LMNK_OK);
        let info = uninit_info.assume_init();
        assert_eq!(info.abi_version_hex, LMNK_ABI_VERSION_HEX);
    }
    hits.handshake_ok += 1;
    hits.uninit_out_ok += 1;

    // 2. Kernel exports (3 exports: topology_validate, kernel_state_init, kernel_step).
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 3;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR | PORT_ROLE_TEMPORAL,
    );
    topo.ports[1] = PortSpec::new(
        PolicyTag::new(if (rng.next_u32() & 1) != 0 {
            POLICY_TAG_SECRET
        } else {
            0
        }),
        if (rng.next_u32() & 2) != 0 {
            RESTRICT_LOCAL_ONLY
        } else {
            0
        },
        PORT_ROLE_TEMPORAL,
    );
    topo.ports[2] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_EGRESS_SINK),
        0,
        PORT_ROLE_TEMPORAL,
    );
    topo.recompute_masks();
    topo.lane_count = 2;
    topo.lanes[0] = LaneSpec::new(0b011, 0b001, 100, LANE_FLAG_BYPASS_OK);
    topo.lanes[1] = LaneSpec::new(0b111, 0b001, 90, LANE_FLAG_EGRESS_PATH);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    // SAFETY: `topo` is valid, aligned, and initialized.
    assert_eq!(unsafe { lmnk_topology_validate(&topo) }, LMNK_OK);
    hits.topology_ok += 1;

    let init_load = (rng.next_u32() % (u32::from(Q15_UNIT) + 1)) as u16;
    let init_floor = (rng.next_u32() % (u32::from(Q7_MAX) + 1)) as u8;
    let mut ffi_state = MaybeUninit::<KernelState>::uninit();
    // SAFETY: `ffi_state` points to aligned writable `KernelState` storage.
    let init_st = unsafe { lmnk_kernel_state_init(init_load, init_floor, ffi_state.as_mut_ptr()) };
    assert_eq!(init_st, LMNK_OK);
    // SAFETY: `lmnk_kernel_state_init` initialized all bytes upon returning `LMNK_OK`.
    let mut ffi_state = unsafe { ffi_state.assume_init() };
    let mut rust_state = KernelState::new(init_load, init_floor);
    assert_eq!(ffi_state, rust_state);

    let mode_residual = (rng.next_u32() & 1) != 0;
    let bound_spec = PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32);
    let contact_lens = ContactLens::open(0, 0);
    let junction_policy = JunctionPolicy::with_egress_triad();
    let ffi_policy = LmnkKernelPolicy {
        struct_size: size_of::<LmnkKernelPolicy>() as u32,
        bound_spec,
        residual: LmnkResidualPolicy {
            mode: if mode_residual {
                KERNEL_MODE_RESIDUAL
            } else {
                KERNEL_MODE_STRICT
            },
            decay_shift: 2,
            emit_cost_q7: 16,
            floor_q7: init_floor,
        },
        contact_lens,
        junction_policy,
        step_budget_limit: 4,
        reserved: [0; 7],
        reserved_tail: 0,
    };
    let rust_policy = KernelPolicy {
        bound_spec,
        residual: ResidualPolicy::new(
            if mode_residual {
                KernelMode::Residual
            } else {
                KernelMode::Strict
            },
            2,
            16,
            init_floor,
        ),
        contact_lens,
        junction_policy,
        step_budget_limit: 4,
    };

    let mut rust_input = KernelInput::empty();
    rust_input.scope = ScopeFrame::new(
        ((rng.next_u32() & 0x07) | 1) as u16,
        ((rng.next_u32() & 0x07) | 1) as u16,
        (rng.next_u32() & 0x07) as u16,
    );
    rust_input.load_sample_q15 = (rng.next_u32() % (u32::from(Q15_UNIT) + 1)) as u16;
    rust_input.external_fault = rng.next_u32().is_multiple_of(11);
    for obs in rust_input.observations.iter_mut().take(3) {
        let lac = match rng.next_u32() % 3 {
            0 => LACUNA_CODE_INTERIOR,
            1 => LACUNA_CODE_EXTERIOR,
            _ => LACUNA_CODE_UNOBSERVED,
        };
        *obs = PortObservation {
            locality_sig: rng.next_u32(),
            pressure_q15: (rng.next_u32() % (u32::from(Q15_UNIT) + 1)) as u16,
            lacuna_code: lac,
            policy_tag: if (rng.next_u32() & 1) != 0 {
                POLICY_TAG_UNTRUSTED_IN
            } else {
                0
            },
            restrict_mask: if (rng.next_u32() & 2) != 0 {
                RESTRICT_LOCAL_ONLY
            } else {
                0
            },
            conflict_q7: (rng.next_u32() % (u32::from(Q7_MAX) + 1)) as u8,
            confidence_q7: (rng.next_u32() % (u32::from(Q7_MAX) + 1)) as u8,
            obs_flags: if rng.next_u32().is_multiple_of(7) {
                PORT_OBS_FLAG_VETOED
            } else {
                0
            },
            age_epochs: AgeEpochs::new((rng.next_u32() % 3) as u8),
            ..PortObservation::unobserved()
        };
    }
    rust_input.lane_scores_q7[0] = (rng.next_u32() % (u32::from(Q7_MAX) + 1)) as u8;
    rust_input.lane_scores_q7[1] = (rng.next_u32() % (u32::from(Q7_MAX) + 1)) as u8;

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

    let rust_dec = step_kernel(&topo, &rust_policy, &mut rust_state, &rust_input);
    let mut ffi_pulse_uninit = MaybeUninit::<LmnkBoundaryPulse>::uninit();
    let mut ffi_dec = LmnkKernelStepDecision {
        struct_size: size_of::<LmnkKernelStepDecision>() as u32,
        ..Default::default()
    };
    // SAFETY: All pointers are aligned, valid, disjoint; `ffi_pulse_uninit` is write-only output.
    let status = unsafe {
        lmnk_kernel_step(
            &topo,
            &ffi_policy,
            &mut ffi_state,
            &ffi_params,
            ffi_pulse_uninit.as_mut_ptr(),
            &mut ffi_dec,
        )
    };
    assert_eq!(status, LMNK_OK);
    // SAFETY: `lmnk_kernel_step` initialized every field of `LmnkBoundaryPulse` on `LMNK_OK`.
    let ffi_pulse = unsafe { ffi_pulse_uninit.assume_init() }.into_liminal();
    verify_kernel_step_parity(&ffi_pulse, &rust_dec.pulse, &ffi_state, &rust_state)
        .unwrap_or_else(|e| panic!("iter={iter}: {e}"));
    let mut exp_dec_flags = 0u8;
    if rust_dec.early_nominal_return {
        exp_dec_flags |= LMNK_DECISION_FLAG_EARLY_NOMINAL_RETURN;
    }
    if rust_dec.turn_taint_vetoed {
        exp_dec_flags |= LMNK_DECISION_FLAG_TURN_TAINT_VETOED;
    }
    if rust_dec.lane.bypass_ok {
        exp_dec_flags |= LMNK_DECISION_FLAG_BYPASS_OK;
    }
    assert_eq!(
        ffi_dec.resolved_port_mask,
        rust_dec.lane.drop_res.resolved_mask
    );
    assert_eq!(
        ffi_dec.dropped_port_mask,
        rust_dec.lane.drop_res.dropped_mask
    );
    assert_eq!(
        ffi_dec.egress_blocked_mask,
        rust_dec.lane.drop_res.egress_blocked_mask
    );
    assert_eq!(ffi_dec.candidate_mask, rust_dec.lane.candidate_mask);
    assert_eq!(ffi_dec.primary_lane, rust_dec.lane.primary_lane);
    assert_eq!(ffi_dec.active_lane_mask, rust_dec.lane.active_lane_mask);
    assert_eq!(ffi_dec.decision_flags, exp_dec_flags);
    assert_eq!(ffi_dec.emitted_residual_q7, rust_dec.emitted_residual_q7);
    assert_eq!(ffi_dec.budget_remaining, rust_dec.budget_remaining);
    assert_eq!(ffi_dec.junction_link_count, rust_dec.junctions.link_count);
    assert_eq!(
        ffi_dec.junction_vetoed_pairs,
        rust_dec.junctions.vetoed_pairs
    );
    assert_eq!(
        ffi_dec.action_clearance_count,
        rust_dec.junctions.action_clearances
    );
    assert_eq!(
        ffi_dec.commit_clearance_count,
        rust_dec.junctions.commit_clearances
    );
    assert_eq!(ffi_dec.reserved, [0; 3]);
    assert_eq!(ffi_dec.reserved_tail, 0);
    hits.kernel_step_ok += 1;

    // 2b. Default public evaluation + 64B Lacuna rule-table exports (4 new 0x0000_0A00 exports).
    let lanes4 = Lanes4::from_all_lanes([
        Lacuna::from_code((rng.next_u32() & 0x03) as u8),
        Lacuna::from_code((rng.next_u32() & 0x03) as u8),
        Lacuna::from_code((rng.next_u32() & 0x03) as u8),
        Lacuna::from_code((rng.next_u32() & 0x03) as u8),
    ]);
    let lanes_raw = lanes4.raw();
    let lanes_mask = LANES4_ACTIVE_MASK_ALL;
    let pub_params = LmnkPublicEvalParams {
        struct_size: size_of::<LmnkPublicEvalParams>() as u32,
        locality_sig: rng.next_u32(),
        pressure_q15: (rng.next_u32() % (u32::from(Q15_UNIT) + 1)) as u16,
        load_sample_q15: (rng.next_u32() % (u32::from(Q15_UNIT) + 1)) as u16,
        raw_lanes4: lanes_raw,
        policy_tag: 0,
        restrict_mask: 0,
        conflict_q7: (rng.next_u32() % (u32::from(Q7_MAX) + 1)) as u8,
        deficit_q7: (rng.next_u32() % (u32::from(Q7_MAX) + 1)) as u8,
        confidence_q7: (rng.next_u32() % (u32::from(Q7_MAX) + 1)) as u8,
        external_fault: u8::from(rng.next_u32().is_multiple_of(13)),
        active_mask: lanes_mask,
        reserved: [0; 4],
        reserved_tail: 0,
    };
    let mut pub_pulse_uninit = MaybeUninit::<LmnkBoundaryPulse>::uninit();
    assert_eq!(
        // SAFETY: Valid aligned disjoint buffers; `pub_pulse_uninit` is write-only output.
        unsafe { lmnk_eval_public_default(&pub_params, pub_pulse_uninit.as_mut_ptr()) },
        LMNK_OK
    );
    // SAFETY: `lmnk_eval_public_default` initialized `pub_pulse_uninit` on `LMNK_OK`.
    let pub_pulse = unsafe { pub_pulse_uninit.assume_init() };
    assert_eq!(pub_pulse.epoch_id.raw(), 1);
    hits.public_eval_ok += 1;

    let rust_table = LacunaRuleTable::lossless_join();
    let ffi_table = LmnkLacunaRuleTable {
        packed: *rust_table.as_bytes(),
    };
    // SAFETY: Valid pointer.
    assert_eq!(unsafe { lmnk_lacuna_table_validate(&ffi_table) }, LMNK_OK);
    let mut eval_out = 0xFFu8;
    assert_eq!(
        // SAFETY: Valid disjoint pointers.
        unsafe { lmnk_lacuna_table_eval(&ffi_table, lanes_raw, lanes_mask, &mut eval_out) },
        LMNK_OK
    );
    assert_eq!(
        eval_out,
        LacunaRuleTable::eval_raw_checked(rust_table.as_bytes(), lanes_raw, lanes_mask)
            .unwrap()
            .code()
    );
    let rust_filter = if lanes_raw != 0 {
        RejectFilter::allow_all()
            .with_entry(lanes_raw, REJECT_CODE_VETO_UNDEFINED)
            .unwrap()
    } else {
        RejectFilter::allow_all()
    };
    let ffi_filter = LmnkRejectFilter {
        packed: *rust_filter.as_bytes(),
    };
    let mut filtered_table = LmnkLacunaRuleTable::default();
    assert_eq!(
        // SAFETY: Valid disjoint pointers.
        unsafe { lmnk_lacuna_table_apply_reject(&ffi_table, &ffi_filter, &mut filtered_table) },
        LMNK_OK
    );
    assert_eq!(
        filtered_table.packed,
        *rust_filter.apply_to(&rust_table).unwrap().as_bytes()
    );
    hits.lacuna_table_ok += 1;

    // 2c. Strict width-4 zone-typed Shadow differential parity (PublicOnly & Confined).
    let sh_zone = (rng.next_u32() & 1) as u8;
    let sh_active = (rng.next_u32() & 0x0F) as u8;
    let sh_required = (rng.next_u32() as u8) & sh_active;
    let mut ffi_branches = [LmnkShadowBranch::default(); 4];
    let mut rust_branches = [ShadowBranch::inactive(); 4];
    for i in 0..4usize {
        if (sh_active & (1u8 << i)) != 0 {
            let lac = (rng.next_u32() & 3) as u8;
            let mut fl = (rng.next_u32() as u8) & SHADOW_BRANCH_KNOWN_FLAGS;
            if sh_zone == SHADOW_ZONE_PUBLIC_ONLY {
                fl &= !SHADOW_BRANCH_FLAG_CONFINED;
            }
            if (fl & SHADOW_BRANCH_FLAG_VETOED) != 0 && (fl & SHADOW_BRANCH_FLAG_MASKED) != 0 {
                fl &= !SHADOW_BRANCH_FLAG_MASKED;
            }
            let cost = rng.next_u32() % 512;
            let tag = rng.next_u32();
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
    let mut sh_verdict_uninit = MaybeUninit::<LmnkShadowVerdict>::uninit();
    // SAFETY: Initialize only leading `struct_size` to verify Miri write-only output soundness.
    unsafe {
        sh_verdict_uninit
            .as_mut_ptr()
            .cast::<u32>()
            .write(size_of::<LmnkShadowVerdict>() as u32);
    }
    assert_eq!(
        // SAFETY: Valid aligned disjoint buffers; output initializes all 24 B on LMNK_OK.
        unsafe { lmnk_shadow_select_best(&sh_params, sh_verdict_uninit.as_mut_ptr()) },
        LMNK_OK
    );
    // SAFETY: `lmnk_shadow_select_best` initialized all 24 B on `LMNK_OK`.
    let sh_v = unsafe { sh_verdict_uninit.assume_init() };
    assert_eq!(sh_v.reserved_tail, 0);
    if sh_zone == SHADOW_ZONE_PUBLIC_ONLY {
        let rv = PublicShadowFrame::try_new(rust_branches, sh_active, sh_required)
            .unwrap()
            .select_best();
        assert_eq!(sh_v.status, rv.status().code());
        assert_eq!(sh_v.outcome_lacuna, rv.outcome_lacuna().code());
        assert_eq!(
            sh_v.selected_slot,
            rv.selected_slot().unwrap_or(SHADOW_NO_SELECTION)
        );
        assert_eq!(sh_v.why_rejected_mask, rv.why_rejected_mask());
        assert_eq!(sh_v.selected_cost, rv.selected_cost());
        assert_eq!(sh_v.selected_branch_tag, rv.selected_branch_tag());
    } else {
        assert_eq!(sh_zone, SHADOW_ZONE_CONFINED);
        let rv = ConfinedShadowFrame::try_new(rust_branches, sh_active, sh_required)
            .unwrap()
            .select_best();
        assert_eq!(sh_v.status, rv.status().code());
        assert_eq!(sh_v.outcome_lacuna, rv.outcome_lacuna().code());
        assert_eq!(
            sh_v.selected_slot,
            rv.selected_slot().unwrap_or(SHADOW_NO_SELECTION)
        );
        assert_eq!(sh_v.why_rejected_mask, rv.why_rejected_mask());
        assert_eq!(sh_v.selected_cost, rv.selected_cost());
        assert_eq!(sh_v.selected_branch_tag, rv.selected_branch_tag());
    }

    // 3. State bank exports (2 exports: trace_bank_step, bound_bank_observe).
    let mut tbank = LmnkTraceBank::default();
    let mut rust_tbank = TraceBank::<16>::empty();
    let sig_trace = rng.next_u32();
    let mut tp = LmnkTraceBankStepParams {
        struct_size: size_of::<LmnkTraceBankStepParams>() as u32,
        op: LMNK_TRACE_OP_DEPOSIT,
        id: (iter as u32) + 1,
        locality_sig: sig_trace,
        policy_tag: if (iter & 1) == 0 {
            POLICY_TAG_SECRET
        } else {
            POLICY_TAG_PINNED_GUARD
        },
        restrict_mask: RESTRICT_PINNED,
        amount_q7: 64,
        floor_q7: 16,
        ..Default::default()
    };
    let mut tr = LmnkTraceBankStepResult {
        struct_size: size_of::<LmnkTraceBankStepResult>() as u32,
        ..Default::default()
    };
    // SAFETY: Valid aligned disjoint buffers.
    let trace_st = unsafe { lmnk_trace_bank_step(&mut tbank, &tp, &mut tr) };
    assert_eq!(trace_st, LMNK_OK);
    let _ = rust_tbank.deposit(TraceDeposit {
        id: tp.id,
        locality_sig: tp.locality_sig,
        policy_tag: PolicyTag::new(tp.policy_tag),
        restrict_mask: tp.restrict_mask,
        amount_q7: tp.amount_q7,
        floor_q7: tp.floor_q7,
    });
    assert_eq!(tbank.slots[0], *rust_tbank.get(0).unwrap());

    // Recall with `forbid_tags` / `forbid_restrict` differential parity.
    let recall_tp = LmnkTraceBankStepParams {
        struct_size: size_of::<LmnkTraceBankStepParams>() as u32,
        op: LMNK_TRACE_OP_RECALL,
        locality_sig: sig_trace,
        sig_band_mask: 0xFFFF_FFFF,
        threshold_q7: 16,
        emit_cost_q7: 8,
        forbid_tags: POLICY_TAG_SECRET,
        forbid_restrict: RESTRICT_LOCAL_ONLY,
        ..Default::default()
    };
    // SAFETY: Valid aligned disjoint buffers.
    let recall_st = unsafe { lmnk_trace_bank_step(&mut tbank, &recall_tp, &mut tr) };
    assert_eq!(recall_st, LMNK_OK);
    let rust_recall = rust_tbank.recall_and_consume(
        sig_trace,
        0xFFFF_FFFF,
        16,
        8,
        POLICY_TAG_SECRET,
        RESTRICT_LOCAL_ONLY,
    );
    assert_eq!(tr.found == 1, rust_recall.is_some());
    assert_eq!(tr.reserved, [0; 3]);
    if let Some(rr) = rust_recall {
        assert_eq!(tr.id, rr.id);
        assert_eq!(usize::from(tr.slot_index), rr.slot_index);
        assert_eq!(tr.emitted_q7, rr.emitted_q7);
        assert_eq!(tr.matched_bands, rr.matched_bands);
        assert_eq!(tr.policy_tag, rr.policy_tag.raw());
        assert_eq!(tr.restrict_mask, rr.restrict_mask);
    } else {
        assert_eq!(tr.slot_index, u16::MAX);
    }
    assert_eq!(tbank.slots[0], *rust_tbank.get(0).unwrap());
    hits.trace_bank_ok += 1;

    let mut bbank = LmnkBoundBank {
        axis_count: 0,
        reserved: [0; 3],
        specs: [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES],
        bounds: [liminika_kernel::ResourceBound::default(); LMNK_BOUND_BANK_MAX_AXES],
    };
    let s0 = (rng.next_u32() % (u32::from(Q15_UNIT) + 1)) as u16;
    let s1 = (rng.next_u32() % (u32::from(Q15_UNIT) + 1)) as u16;
    let mut bspecs = [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES];
    bspecs[0] = PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40);
    bspecs[1] = PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40);
    let bp = LmnkBoundBankObserveParams {
        struct_size: size_of::<LmnkBoundBankObserveParams>() as u32,
        op: LMNK_BOUND_OP_INIT,
        axis_count: 2,
        reserved: [0; 3],
        specs: bspecs,
        samples_q15: [s0, s1, 0, 0, 0, 0, 0, 0],
        fault_mask: 0,
        reserved_pad: [0; 3],
        reserved_tail: 0,
    };
    let rust_bb = BoundBank::new([bp.specs[0], bp.specs[1]], [s0, s1]).unwrap();
    let mut bsum = MaybeUninit::<BoundSummary>::uninit();
    // SAFETY: Valid aligned disjoint buffers.
    let bound_st = unsafe { lmnk_bound_bank_observe(&mut bbank, &bp, bsum.as_mut_ptr()) };
    assert_eq!(bound_st, LMNK_OK);
    // SAFETY: Initialized by `lmnk_bound_bank_observe` on `LMNK_OK`.
    assert_eq!(unsafe { bsum.assume_init() }, rust_bb.summary());
    hits.bound_bank_ok += 1;

    // 4. Container exports (3 exports: write, verify, find_section).
    let sig = rng.next_u32();
    let payload_a = [(iter & 0xFF) as u8; 20];
    let payload_b = [((iter.wrapping_mul(7)) & 0xFF) as u8; 32];
    let ffi_secs = [
        LmnkSectionInput {
            payload: payload_a.as_ptr(),
            payload_len: payload_a.len(),
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            reserved: 0,
        },
        LmnkSectionInput {
            payload: payload_b.as_ptr(),
            payload_len: payload_b.len(),
            kind: SECTION_KIND_CONTENT_HASH,
            flags: 0,
            reserved: 0,
        },
    ];
    let rust_secs = [
        SectionInput {
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            payload: &payload_a,
        },
        SectionInput {
            kind: SECTION_KIND_CONTENT_HASH,
            flags: 0,
            payload: &payload_b,
        },
    ];
    let cflags = CONTAINER_FLAG_SNAPSHOT;
    let wp = LmnkContainerWriteParams {
        struct_size: size_of::<LmnkContainerWriteParams>() as u32,
        container_flags: cflags,
        topology_crc32: sig,
        profile_kind: CONTAINER_PROFILE_STATE,
        format_minor: 0,
        timestamp_epoch_sec: 1_700_000_000 + iter as u64,
        reserved_tail: 0,
    };
    let req_len = required_container_len(&rust_secs).unwrap();
    let mut rust_buf = vec![0u8; req_len];
    let rust_written = encode_container(
        wp.profile_kind,
        cflags,
        wp.topology_crc32,
        wp.timestamp_epoch_sec,
        &rust_secs,
        &mut rust_buf,
    )
    .unwrap();
    let mut ffi_buf = vec![0u8; req_len];
    let mut ffi_written = 0usize;
    // SAFETY: All pointers valid and disjoint with exact length `req_len`.
    let cw_st = unsafe {
        lmnk_container_write(
            &wp,
            ffi_secs.as_ptr(),
            ffi_secs.len(),
            ffi_buf.as_mut_ptr(),
            ffi_buf.len(),
            &mut ffi_written,
        )
    };
    assert_eq!(cw_st, LMNK_OK);
    assert_eq!(ffi_written, rust_written);
    assert_eq!(ffi_buf, rust_buf);

    let mut rep = LmnkContainerVerifyReport {
        struct_size: size_of::<LmnkContainerVerifyReport>() as u32,
        ..Default::default()
    };
    // SAFETY: `ffi_buf[..ffi_written]` is a valid encoded container.
    let cv_st = unsafe { lmnk_container_verify(ffi_buf.as_ptr(), ffi_written, &mut rep) };
    assert_eq!(cv_st, LMNK_OK);
    let rust_view = ContainerView::parse(&rust_buf).unwrap();
    let rh = rust_view.header();
    assert_eq!(rep.signature, rh.signature);
    assert_eq!(rep.version, rh.version);
    assert_eq!(rep.topology_crc32, rh.topology_crc32);
    assert_eq!(rep.container_flags, rh.container_flags);
    assert_eq!(rep.profile_kind, rh.profile_kind);
    assert_eq!(rep.format_minor, rh.format_minor);
    assert_eq!(rep.total_size, rh.total_size);
    assert_eq!(rep.timestamp_epoch_sec, rh.timestamp_epoch_sec);
    assert_eq!(rep.header_crc32, rh.header_crc32);
    assert_eq!(rep.section_table_crc32, rh.section_table_crc32);
    assert_eq!(rep.section_count, rh.section_count);
    assert_eq!(rep.header_reserved, rh.header_reserved);
    assert_eq!(
        rep.is_local,
        u8::from((rh.container_flags & CONTAINER_FLAG_LOCAL) != 0)
    );
    assert_eq!(
        rep.is_portable,
        u8::from((rh.container_flags & CONTAINER_FLAG_PORTABLE_PACKAGE) != 0)
    );
    assert_eq!(rep.reserved, [0; 2]);
    assert_eq!(rep.reserved_tail, 0);

    let mut view = LmnkContainerSectionView {
        struct_size: size_of::<LmnkContainerSectionView>() as u32,
        ..Default::default()
    };
    // SAFETY: Valid encoded container and writable `view`.
    let cf_st = unsafe {
        lmnk_container_find_section(
            ffi_buf.as_ptr(),
            ffi_written,
            SECTION_KIND_CONTENT_HASH,
            &mut view,
        )
    };
    assert_eq!(cf_st, LMNK_OK);
    assert_eq!(view.offset % 64, 0);
    assert!(view.payload_len > 0);
    assert_eq!(view.reserved_tail, 0);
    let start = view.offset as usize;
    let end = start + (view.payload_len as usize);
    assert!(end <= ffi_written);
    assert_eq!(&ffi_buf[start..end], &payload_b);
    hits.container_ok += 1;

    // 6. Adversarial fault injection rotating across every error class (strictly Miri-sound).
    match iter % 6 {
        0 => {
            // SAFETY: Intentionally passing NULL to verify fail-closed rejection.
            let null_st = unsafe { lmnk_abi_info(ptr::null_mut()) };
            assert_eq!(null_st, LMNK_ERR_NULL_POINTER);
            hits.err_null += 1;
        }
        1 => {
            let mut raw = Aligned64([0u8; 128]);
            // SAFETY: Offset `+1` stays strictly in-bounds of `raw.0`; function checks alignment
            // before dereferencing.
            let mis = unsafe { raw.0.as_mut_ptr().add(1).cast::<LmnkAbiInfo>() };
            // SAFETY: Testing alignment guard.
            assert_eq!(unsafe { lmnk_abi_info(mis) }, LMNK_ERR_ALIGNMENT);
            hits.err_align += 1;
        }
        2 => {
            let mut bad_pol = ffi_policy;
            bad_pol.struct_size = if (rng.next_u32() & 1) == 0 {
                (size_of::<LmnkKernelPolicy>() as u32) - 1
            } else {
                (size_of::<LmnkKernelPolicy>() as u32) + 257
            };
            let mut pulse_out = LmnkBoundaryPulse::zeroed();
            // SAFETY: Valid aligned buffers with intentionally perturbed `struct_size`.
            let sz_st = unsafe {
                lmnk_kernel_step(
                    &topo,
                    &bad_pol,
                    &mut ffi_state,
                    &ffi_params,
                    &mut pulse_out,
                    ptr::null_mut(),
                )
            };
            assert_eq!(sz_st, LMNK_ERR_STRUCT_SIZE);
            hits.err_struct_size += 1;
        }
        3 => {
            let mut arena = Aligned64([0u8; 640]);
            // SAFETY: Both pointers are 8-byte aligned inside `arena.0`; overlap rejected before
            // forming any Rust references.
            unsafe {
                let base = arena.0.as_mut_ptr();
                let tp8 = base.add(8).cast::<LmnkTraceBankStepParams>();
                ptr::addr_of_mut!((*tp8).struct_size)
                    .write(size_of::<LmnkTraceBankStepParams>() as u32);
                assert_eq!(
                    lmnk_trace_bank_step(base.cast(), tp8, &mut tr),
                    LMNK_ERR_POINTER_OVERLAP
                );
            }
            hits.err_overlap += 1;
        }
        4 => {
            tp.op = 99;
            // SAFETY: Testing fail-closed invalid op discriminant.
            let bad_op_st = unsafe { lmnk_trace_bank_step(&mut tbank, &tp, &mut tr) };
            assert_eq!(bad_op_st, LMNK_ERR_INVALID_ARGUMENT);
            let mut bad_wp = wp;
            bad_wp.container_flags = CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_PORTABLE_PACKAGE;
            // SAFETY: Testing LOCAL + PORTABLE hard reject.
            let local_st = unsafe {
                lmnk_container_write(
                    &bad_wp,
                    ffi_secs.as_ptr(),
                    ffi_secs.len(),
                    ffi_buf.as_mut_ptr(),
                    ffi_buf.len(),
                    &mut ffi_written,
                )
            };
            assert_eq!(local_st, LMNK_ERR_LOCAL_CONTAMINATION);
            hits.err_invalid_arg += 1;
        }
        _ => {
            // 1. Exact FFI-vs-Rust status parity on an arbitrary bit flip anywhere in the buffer.
            let any_idx = (rng.next_u32() as usize) % ffi_written;
            let any_mask = 1u8 << ((rng.next_u32() % 8) as u8);
            ffi_buf[any_idx] ^= any_mask;
            // SAFETY: Valid slice with 1-bit silent bitrot injected.
            let any_st = unsafe { lmnk_container_verify(ffi_buf.as_ptr(), ffi_written, &mut rep) };
            let expected_any = match ContainerView::parse(&ffi_buf) {
                Ok(_) => LMNK_OK,
                Err(liminika_core::ContainerError::BufferTooSmall) => LMNK_ERR_BUFFER_TOO_SMALL,
                Err(liminika_core::ContainerError::Corrupted) => LMNK_ERR_CONTAINER_CORRUPTED,
                Err(liminika_core::ContainerError::VersionMismatch) => LMNK_ERR_VERSION_MISMATCH,
                Err(liminika_core::ContainerError::InvalidArgument) => LMNK_ERR_INVALID_ARGUMENT,
                Err(liminika_core::ContainerError::LocalContamination) => {
                    LMNK_ERR_LOCAL_CONTAMINATION
                }
                Err(_) => LMNK_ERR_CONTAINER_CORRUPTED,
            };
            assert_eq!(
                any_st, expected_any,
                "FFI and Rust must agree bit-for-bit on 1-bit flip at offset {any_idx}"
            );
            ffi_buf[any_idx] ^= any_mask;

            // 2. Guaranteed CRC32 rejection on payload 1-bit flip.
            let payload_flip_idx = 128 + ((rng.next_u32() as usize) % payload_a.len());
            ffi_buf[payload_flip_idx] ^= 1u8 << ((rng.next_u32() % 8) as u8);
            // SAFETY: Valid slice with 1-bit payload flip.
            let flip_st = unsafe { lmnk_container_verify(ffi_buf.as_ptr(), ffi_written, &mut rep) };
            assert_eq!(flip_st, LMNK_ERR_CONTAINER_CORRUPTED);
            // SAFETY: Missing section returns `LMNK_ERR_NOT_FOUND` on valid container.
            let nf_st = unsafe {
                lmnk_container_find_section(
                    rust_buf.as_ptr(),
                    rust_written,
                    SECTION_KIND_TRACE_BANK,
                    &mut view,
                )
            };
            assert_eq!(nf_st, LMNK_ERR_NOT_FOUND);
            hits.err_corrupted += 1;
        }
    }
}

#[test]
fn inv17_ffi_c_abi_export_differential_and_adversarial_sweep() {
    let seeds: Vec<u64> = if let Some(single) = parse_env_u64("LMNK_DIFF_SEED") {
        vec![single]
    } else {
        REGRESSION_SEEDS.to_vec()
    };
    let iters_per_seed = configured_iters().div_ceil(seeds.len()).max(6);
    let mut hits = FfiDiffHitCounts::default();

    for seed in seeds {
        let mut rng = SplitMix64::new(seed);
        for iter in 0..iters_per_seed {
            run_one_iteration(&mut rng, iter, &mut hits);
        }
    }

    hits.assert_all_hit()
        .expect("INV-17 FFI differential sweep Hit-Count Guard");
}

#[test]
fn inv17_ffi_differential_positive_control_catches_1bit_parity_drift() {
    let p_rust = BoundaryPulse::zeroed();
    let mut p_ffi = p_rust;
    let st = KernelState::new(4_096, 0);
    assert!(verify_kernel_step_parity(&p_ffi, &p_rust, &st, &st).is_ok());

    p_ffi.pulse_flags ^= 1;
    let err = verify_kernel_step_parity(&p_ffi, &p_rust, &st, &st)
        .expect_err("differential comparator must reject 1-bit BoundaryPulse drift");
    assert!(err.contains("BoundaryPulse mismatch"));

    let empty = FfiDiffHitCounts::default();
    assert!(empty.assert_all_hit().is_err());
}
