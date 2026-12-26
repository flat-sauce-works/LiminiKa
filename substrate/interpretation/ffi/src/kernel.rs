// name: substrate/interpretation/ffi/src/kernel.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Category 2: Single-path spatial kernel, topology finalization, and public-default C-ABI exports
//! (`lmnk_topology_validate`, `lmnk_topology_finalize`, `lmnk_kernel_state_init`,
//! `lmnk_kernel_step`, `lmnk_eval_public_default`).

use core::mem::size_of;

use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LaneSpec, MAX_LANES, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec,
    ResidualPolicy, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS, ValidatedTopologyRef,
    step_kernel_validated,
};
use liminika_liminal::{
    Lanes4, MAX_PORTS, MAX_RULES_PER_CELL, POLICY_TAG_KNOWN_MASK, POLICY_TAG_LOCAL_ONLY,
    POLICY_TAG_SECRET, PolicyTag, PortObservation, Q7_MAX, Q7_UNIT, Q15_UNIT, RESTRICT_KNOWN_MASK,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, ScopeFrame, ScopeMasks, TagClause,
};

use crate::types::{
    LMNK_DECISION_FLAG_BYPASS_OK, LMNK_DECISION_FLAG_EARLY_NOMINAL_RETURN,
    LMNK_DECISION_FLAG_TURN_TAINT_VETOED, LMNK_ERR_INVALID_ARGUMENT, LMNK_ERR_INVALID_STATE,
    LMNK_ERR_LOCAL_CONTAMINATION, LMNK_ERR_STRUCT_SIZE, LMNK_ERR_TOPOLOGY_INVALID, LMNK_OK,
    LmnkBoundaryPulse, LmnkKernelPolicy, LmnkKernelStepDecision, LmnkKernelStepParams,
    LmnkPublicEvalParams, LmnkStatus,
};
use crate::{ffi_guard, ffi_ptr};

const fn build_default_public_topology() -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = MAX_RULES_PER_CELL as u8;
    topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
    topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, 0);
    topo.ports[3] = PortSpec::new(PolicyTag::NONE, 0, 0);
    topo.valid_port_mask = 0x000F;
    topo.pinned_port_mask = 0;
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0x000F, 0x0000, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

const DEFAULT_PUBLIC_TOPOLOGY: SpaceTopology = build_default_public_topology();

const DEFAULT_PUBLIC_POLICY: KernelPolicy = KernelPolicy {
    bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
    residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
    contact_lens: ContactLens::open(0, 0),
    junction_policy: JunctionPolicy::with_egress_triad(),
    step_budget_limit: 4,
};

/// Validates a 216-byte [`SpaceTopology`] fail-closed across port counts, masks, flags, lanes,
/// and TCAM clauses.
///
/// # Safety
/// `topology` must either be `NULL` (rejected fail-closed) or point to valid, aligned
/// [`SpaceTopology`] storage.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_topology_validate(topology: *const SpaceTopology) -> LmnkStatus {
    ffi_guard(|| {
        let topo_bytes = size_of::<SpaceTopology>();
        // SAFETY: Delegates strictly to audited `ffi_ptr::read_slice_bounded` for one topology.
        let topo_slice = match unsafe {
            ffi_ptr::read_slice_bounded(topology, 1, topo_bytes, LMNK_ERR_INVALID_ARGUMENT, &[])
        } {
            Ok(v) => v,
            Err(code) => return code,
        };
        match topo_slice[0].validate() {
            Ok(()) => LMNK_OK,
            Err(_) => LMNK_ERR_TOPOLOGY_INVALID,
        }
    })
}

/// Deterministically derives `valid_port_mask` and `pinned_port_mask` on a 216-byte
/// [`SpaceTopology`] in place, then validates all counts, unused tail slots, reserved bytes,
/// flags, lanes, and TCAM clauses fail-closed (`0 alloc`, idempotent).
///
/// Copies into a stack temporary before calling `recompute_masks()` and `validate()`, writing back
/// to `*topology_inout` ONLY on success. On any error (`LMNK_ERR_NULL_POINTER`,
/// `LMNK_ERR_ALIGNMENT`, `LMNK_ERR_TOPOLOGY_INVALID`), `*topology_inout` remains byte-for-byte
/// unchanged (strict Error Atomicity).
///
/// # Safety
/// `topology_inout` must either be `NULL` (rejected fail-closed) or point to valid, aligned,
/// initialized writable [`SpaceTopology`] storage.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_topology_finalize(topology_inout: *mut SpaceTopology) -> LmnkStatus {
    ffi_guard(|| {
        // SAFETY: Delegates strictly to audited `ffi_ptr::MutRef::from_raw_disjoint`, which checks
        // non-null and alignment before forming `&mut SpaceTopology`.
        let mut topo_ref = match unsafe { ffi_ptr::MutRef::from_raw_disjoint(topology_inout, &[]) }
        {
            Ok(v) => v,
            Err(code) => return code,
        };
        let mut candidate = *topo_ref.get_mut();
        if (candidate.port_count as usize) > MAX_PORTS {
            return LMNK_ERR_TOPOLOGY_INVALID;
        }
        candidate.recompute_masks();
        if candidate.validate().is_err() {
            return LMNK_ERR_TOPOLOGY_INVALID;
        }
        *topo_ref.get_mut() = candidate;
        LMNK_OK
    })
}

/// Initializes a clean full-headroom 20-byte [`KernelState`] seeded at `initial_load_q15`
/// (`0..=32768`) and `residual_floor_q7` (`0..=127`). On any error, `*state_out` is left unchanged.
///
/// # Safety
/// `state_out` must either be `NULL` (rejected fail-closed) or point to valid, aligned writable
/// [`KernelState`] storage.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_kernel_state_init(
    initial_load_q15: u16,
    residual_floor_q7: u8,
    state_out: *mut KernelState,
) -> LmnkStatus {
    ffi_guard(|| {
        // SAFETY: Delegates strictly to audited `ffi_ptr::raw_mut_uninit_bytes`, which validates
        // non-null and alignment without reading uninitialized storage.
        let out_slot = match unsafe {
            (|| -> Result<_, LmnkStatus> {
                let (p, len) = ffi_ptr::check_out_unversioned_ptr(state_out, &[])?;
                let raw = ffi_ptr::raw_mut_uninit_bytes(p, len, len, &[])?;
                let slot: ffi_ptr::OutPrefixSlot<'_, KernelState> =
                    ffi_ptr::out_slot_unversioned(raw);
                Ok(slot)
            })()
        } {
            Ok(slot) => slot,
            Err(code) => return code,
        };
        if initial_load_q15 > Q15_UNIT || residual_floor_q7 > Q7_MAX {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        out_slot.write(KernelState::new(initial_load_q15, residual_floor_q7));
        LMNK_OK
    })
}

/// Executes one single-path `Lv.1` arbitration step (`step_kernel_validated`), mutating
/// `state_inout` in place and emitting a natural-aligned 64-byte (`align(4)`)
/// [`LmnkBoundaryPulse`] into `pulse_out`.
///
/// `policy`, `params`, and optional `decision_out` (`NULL` permitted) support bidirectional
/// Prefix-Compat. On any error, `*state_inout`, `*pulse_out`, and `*decision_out` are left
/// completely unchanged.
///
/// # Safety
/// Every non-null pointer must satisfy its natural alignment (`<= 8 B`) and point to valid
/// non-overlapping storage for its full `caller_size` (or fixed POD size) for the duration of the
/// call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_kernel_step(
    topology: *const SpaceTopology,
    policy: *const LmnkKernelPolicy,
    state_inout: *mut KernelState,
    params: *const LmnkKernelStepParams,
    pulse_out: *mut LmnkBoundaryPulse,
    decision_out: *mut LmnkKernelStepDecision,
) -> LmnkStatus {
    ffi_guard(|| {
        // Stage 1: all required top-level pointers non-null (-2).
        if let Err(code) = ffi_ptr::check_non_null(topology) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_non_null(policy) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_non_null(state_inout) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_non_null(params) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_non_null(pulse_out) {
            return code;
        }
        // Stage 2: all non-null top-level pointers naturally aligned (-3).
        if let Err(code) = ffi_ptr::check_aligned(topology) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_aligned(policy) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_aligned(state_inout) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_aligned(params) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_aligned(pulse_out) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_optional_aligned(decision_out) {
            return code;
        }

        let state_r = (state_inout.addr(), size_of::<KernelState>());
        let pulse_r = (pulse_out.addr(), size_of::<LmnkBoundaryPulse>());
        let topo_bytes = size_of::<SpaceTopology>();
        let topo_r = (topology.addr(), topo_bytes);

        // SAFETY: Stages 1-2 verified above; reads immutable `struct_size` heads (Stage 3, -4),
        // verifies full caller_size-width pairwise disjointness across all mut/in ranges BEFORE
        // forming any `&mut` borrow (Stage 4, -7), decodes versioned inputs, and validates Stage 5
        // (-1) and Stage 6 (-14 -> -11) strictly BEFORE borrowing `&mut KernelState`.
        let (validated_topo, decoded_policy, mut state_ref, step_params, pulse_slot, dec_slot) =
            match unsafe {
                (|| -> Result<_, LmnkStatus> {
                    // Stage 3: immutable leading `struct_size` (-4) for all versioned PODs.
                    let pol_head = ffi_ptr::read_slice_bounded(
                        ffi_ptr::prefix_head_u32_ptr(policy),
                        1,
                        ffi_ptr::PREFIX_HEAD_BYTES,
                        LMNK_ERR_STRUCT_SIZE,
                        &[],
                    )?;
                    let pol_sz = ffi_ptr::validate_prefix_head::<LmnkKernelPolicy>(
                        ffi_ptr::const_ptr_addr(policy),
                        pol_head,
                    )?;
                    let par_head = ffi_ptr::read_slice_bounded(
                        ffi_ptr::prefix_head_u32_ptr(params),
                        1,
                        ffi_ptr::PREFIX_HEAD_BYTES,
                        LMNK_ERR_STRUCT_SIZE,
                        &[],
                    )?;
                    let par_sz = ffi_ptr::validate_prefix_head::<LmnkKernelStepParams>(
                        ffi_ptr::const_ptr_addr(params),
                        par_head,
                    )?;
                    let dec_sz = if decision_out.is_null() {
                        0usize
                    } else {
                        let dec_head = ffi_ptr::read_slice_bounded(
                            ffi_ptr::prefix_mut_head_u32_ptr(decision_out),
                            1,
                            ffi_ptr::PREFIX_HEAD_BYTES,
                            LMNK_ERR_STRUCT_SIZE,
                            &[],
                        )?;
                        ffi_ptr::validate_prefix_head::<LmnkKernelStepDecision>(
                            ffi_ptr::mut_ptr_addr(decision_out),
                            dec_head,
                        )?
                    };

                    // Stage 4: full caller_size-width pairwise overlap (-7) strictly pre-`&mut`.
                    let dec_r = if dec_sz == 0 {
                        (0usize, 0usize)
                    } else {
                        (ffi_ptr::mut_ptr_addr(decision_out), dec_sz)
                    };
                    let pol_r = (ffi_ptr::const_ptr_addr(policy), pol_sz);
                    let par_r = (ffi_ptr::const_ptr_addr(params), par_sz);
                    ffi_ptr::check_disjoint(state_r, &[pulse_r, dec_r])?;
                    ffi_ptr::check_disjoint(pulse_r, &[dec_r])?;
                    let mut_ranges = [state_r, pulse_r, dec_r];
                    ffi_ptr::check_disjoint(topo_r, &mut_ranges)?;
                    ffi_ptr::check_disjoint(pol_r, &mut_ranges)?;
                    ffi_ptr::check_disjoint(par_r, &mut_ranges)?;

                    let topo_slice = ffi_ptr::read_slice_bounded(
                        topology,
                        1,
                        topo_bytes,
                        LMNK_ERR_INVALID_ARGUMENT,
                        &[],
                    )?;
                    let pol_raw = ffi_ptr::read_slice_bounded(
                        ffi_ptr::prefix_const_bytes_ptr(policy),
                        pol_sz,
                        ffi_ptr::max_prefix_size::<LmnkKernelPolicy>(),
                        LMNK_ERR_STRUCT_SIZE,
                        &[],
                    )?;
                    let policy_val = ffi_ptr::decode_prefix_input::<LmnkKernelPolicy>(pol_raw)?;
                    let par_raw = ffi_ptr::read_slice_bounded(
                        ffi_ptr::prefix_const_bytes_ptr(params),
                        par_sz,
                        ffi_ptr::max_prefix_size::<LmnkKernelStepParams>(),
                        LMNK_ERR_STRUCT_SIZE,
                        &[],
                    )?;
                    let step_params =
                        ffi_ptr::decode_prefix_input::<LmnkKernelStepParams>(par_raw)?;
                    let (validated_topo, decoded_policy) =
                        ffi_ptr::validate_kernel_step_pre_borrow(
                            &topo_slice[0],
                            &policy_val,
                            &step_params,
                        )?;

                    let (pp, plen) = ffi_ptr::check_out_unversioned_ptr(pulse_out, &[])?;
                    let pulse_raw = ffi_ptr::raw_mut_uninit_bytes(pp, plen, plen, &[])?;
                    let pulse_slot: ffi_ptr::OutPrefixSlot<'_, LmnkBoundaryPulse> =
                        ffi_ptr::out_slot_unversioned(pulse_raw);
                    let dec_slot = if dec_sz == 0 {
                        None
                    } else {
                        let dec_raw = ffi_ptr::raw_mut_uninit_bytes(
                            ffi_ptr::out_bytes_ptr(decision_out),
                            dec_sz,
                            ffi_ptr::max_prefix_size::<LmnkKernelStepDecision>(),
                            &[],
                        )?;
                        let slot: ffi_ptr::OutPrefixSlot<'_, LmnkKernelStepDecision> =
                            ffi_ptr::out_slot_versioned(dec_raw);
                        Some(slot)
                    };
                    let state_ref = ffi_ptr::MutRef::from_raw_disjoint(state_inout, &[])?;
                    Ok((
                        validated_topo,
                        decoded_policy,
                        state_ref,
                        step_params,
                        pulse_slot,
                        dec_slot,
                    ))
                })()
            } {
                Ok(v) => v,
                Err(code) => return code,
            };

        let state = state_ref.get_mut();
        if !state.is_valid() {
            return LMNK_ERR_INVALID_STATE;
        }

        let input = KernelInput {
            scope: step_params.scope,
            observations: step_params.observations,
            load_sample_q15: step_params.load_sample_q15,
            external_fault: step_params.external_fault != 0,
            lane_scores_q7: step_params.lane_scores_q7,
        };
        let decision = step_kernel_validated(validated_topo, &decoded_policy, state, &input);
        pulse_slot.write(LmnkBoundaryPulse::from_liminal(decision.pulse));

        if let Some(slot) = dec_slot {
            let mut decision_flags = 0u8;
            if decision.early_nominal_return {
                decision_flags |= LMNK_DECISION_FLAG_EARLY_NOMINAL_RETURN;
            }
            if decision.turn_taint_vetoed {
                decision_flags |= LMNK_DECISION_FLAG_TURN_TAINT_VETOED;
            }
            if decision.lane.bypass_ok {
                decision_flags |= LMNK_DECISION_FLAG_BYPASS_OK;
            }
            slot.write(LmnkKernelStepDecision {
                struct_size: size_of::<LmnkKernelStepDecision>() as u32,
                resolved_port_mask: decision.lane.drop_res.resolved_mask,
                dropped_port_mask: decision.lane.drop_res.dropped_mask,
                egress_blocked_mask: decision.lane.drop_res.egress_blocked_mask,
                candidate_mask: decision.lane.candidate_mask,
                primary_lane: decision.lane.primary_lane,
                active_lane_mask: decision.lane.active_lane_mask,
                decision_flags,
                emitted_residual_q7: decision.emitted_residual_q7,
                budget_remaining: decision.budget_remaining,
                junction_link_count: decision.junctions.link_count,
                junction_vetoed_pairs: decision.junctions.vetoed_pairs,
                action_clearance_count: decision.junctions.action_clearances,
                commit_clearance_count: decision.junctions.commit_clearances,
                reserved: [0; 3],
                reserved_tail: 0,
            });
        }
        LMNK_OK
    })
}

/// Evaluates a minimal 32-byte Prefix-Compat [`LmnkPublicEvalParams`] packet over the built-in
/// 4-port public default topology (mapping position-preserving `raw_lanes4` lanes `0..=3` validated
/// by `active_mask` 1:1 onto public ports `0..=3`) and writes a natural-aligned 64-byte
/// [`LmnkBoundaryPulse`] into `pulse_out` (`0 alloc`, `0 float`, `0 liminika-runtime` dependency).
///
/// Rejects unknown/reserved bits, invalid `active_mask` or inactive non-zero lanes in `raw_lanes4`,
/// `external_fault >= 2`, out-of-range Q15/Q7 inputs, and non-zero reserved bytes with
/// [`LMNK_ERR_INVALID_ARGUMENT`]. Rejects confidential/local/no-egress tags or restrictions
/// (`SECRET`, `LOCAL_ONLY`, `RESTRICT_LOCAL_ONLY`, `RESTRICT_NO_EGRESS`) with
/// [`LMNK_ERR_LOCAL_CONTAMINATION`]. On any error, `*pulse_out` is left unchanged.
///
/// # Safety
/// `params` and `pulse_out` must either be `NULL` (rejected fail-closed) or point to valid
/// non-overlapping naturally aligned storage.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_eval_public_default(
    params: *const LmnkPublicEvalParams,
    pulse_out: *mut LmnkBoundaryPulse,
) -> LmnkStatus {
    ffi_guard(|| {
        // Stage 1: all required top-level pointers non-null (-2).
        if let Err(code) = ffi_ptr::check_non_null(params) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_non_null(pulse_out) {
            return code;
        }
        // Stage 2: all non-null top-level pointers naturally aligned (-3).
        if let Err(code) = ffi_ptr::check_aligned(params) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_aligned(pulse_out) {
            return code;
        }

        let pulse_r = (pulse_out.addr(), size_of::<LmnkBoundaryPulse>());

        // SAFETY: Stages 1-2 verified above; reads `params->struct_size` (Stage 3, -4), checks
        // full caller_size-width disjointness BEFORE forming `&mut` (Stage 4, -7), and decodes
        // via bidirectional Prefix-Compat.
        let (p, pulse_slot) = match unsafe {
            (|| -> Result<_, LmnkStatus> {
                let par_head = ffi_ptr::read_slice_bounded(
                    ffi_ptr::prefix_head_u32_ptr(params),
                    1,
                    ffi_ptr::PREFIX_HEAD_BYTES,
                    LMNK_ERR_STRUCT_SIZE,
                    &[],
                )?;
                let par_sz = ffi_ptr::validate_prefix_head::<LmnkPublicEvalParams>(
                    ffi_ptr::const_ptr_addr(params),
                    par_head,
                )?;
                let par_r = (ffi_ptr::const_ptr_addr(params), par_sz);
                ffi_ptr::check_disjoint(pulse_r, &[par_r])?;

                let par_raw = ffi_ptr::read_slice_bounded(
                    ffi_ptr::prefix_const_bytes_ptr(params),
                    par_sz,
                    ffi_ptr::max_prefix_size::<LmnkPublicEvalParams>(),
                    LMNK_ERR_STRUCT_SIZE,
                    &[],
                )?;
                let p = ffi_ptr::decode_prefix_input::<LmnkPublicEvalParams>(par_raw)?;
                let (pp, plen) = ffi_ptr::check_out_unversioned_ptr(pulse_out, &[])?;
                let pulse_raw = ffi_ptr::raw_mut_uninit_bytes(pp, plen, plen, &[])?;
                let pulse_slot: ffi_ptr::OutPrefixSlot<'_, LmnkBoundaryPulse> =
                    ffi_ptr::out_slot_unversioned(pulse_raw);
                Ok((p, pulse_slot))
            })()
        } {
            Ok(v) => v,
            Err(code) => return code,
        };

        // Stage 5: reserved, scalars, known bits, and Lanes4 wire encoding (-1).
        if p.reserved != [0; 4]
            || p.reserved_tail != 0
            || p.external_fault >= 2
            || p.pressure_q15 > Q15_UNIT
            || p.load_sample_q15 > Q15_UNIT
            || p.conflict_q7 > Q7_MAX
            || p.deficit_q7 > Q7_UNIT
            || p.confidence_q7 > Q7_UNIT
            || (p.policy_tag & !POLICY_TAG_KNOWN_MASK) != 0
            || (p.restrict_mask & !RESTRICT_KNOWN_MASK) != 0
        {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        let Ok(lanes4) = Lanes4::try_from_raw(p.raw_lanes4, p.active_mask) else {
            return LMNK_ERR_INVALID_ARGUMENT;
        };
        // Stage 7: public-only confinement (-30).
        if (p.policy_tag & (POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY)) != 0
            || (p.restrict_mask & (RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS)) != 0
        {
            return LMNK_ERR_LOCAL_CONTAMINATION;
        }
        let Ok(validated_topo) = ValidatedTopologyRef::try_from_ref(&DEFAULT_PUBLIC_TOPOLOGY)
        else {
            return LMNK_ERR_TOPOLOGY_INVALID;
        };

        let lanes = lanes4.lanes();
        let mut observations = [PortObservation::unobserved(); MAX_PORTS];
        let mut active_mask = 0u16;
        let mut i = 0usize;
        while i < MAX_RULES_PER_CELL {
            let code = lanes[i].code();
            if code != 0 {
                active_mask |= 1u16 << i;
                observations[i].locality_sig = p.locality_sig;
                observations[i].pressure_q15 = p.pressure_q15;
                observations[i].lacuna_code = code;
                observations[i].policy_tag = p.policy_tag;
                observations[i].restrict_mask = p.restrict_mask;
                observations[i].conflict_q7 = p.conflict_q7;
                observations[i].deficit_q7 = p.deficit_q7;
                observations[i].confidence_q7 = p.confidence_q7;
            }
            i += 1;
        }

        let input = KernelInput {
            scope: ScopeFrame::from_masks(ScopeMasks {
                focal: active_mask,
                read: active_mask,
                write: 0,
            }),
            observations,
            load_sample_q15: p.load_sample_q15,
            external_fault: p.external_fault != 0,
            lane_scores_q7: [0; MAX_LANES],
        };
        let mut state = KernelState::new(p.load_sample_q15, 0);
        let decision =
            step_kernel_validated(validated_topo, &DEFAULT_PUBLIC_POLICY, &mut state, &input);
        pulse_slot.write(LmnkBoundaryPulse::from_liminal(decision.pulse));
        LMNK_OK
    })
}
