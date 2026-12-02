// name: src/core/src/runtime/abi/space.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Flattened composite-space (`LiminalSpaceMap`, `CompositeSpaceBoard`, `BoundaryPulse`)
//! C-ABI entry points (`v0.6.0`, `0x0000_0600`, Strict Provenance `.addr()` compliant).

use super::*;
use crate::drivers::{EGO_SYMMETRY_KNOWN_FLAGS, EnvelopeBounds};
use crate::liminal::{
    BoundaryPulse, LMNK_ERR_EGRESS_BLOCKED, LMNK_ERR_SPACE_MAP_INVALID, LMNK_ERR_VERSION_MISMATCH,
    SpaceMapError,
};
use crate::runtime::space_board::{CompositeSpaceBoard, CompositeStepInput};
use crate::runtime::space_map::verify_space_map_crc32;

/// Maps internal Lv.0/Lv.4 [`SpaceMapError`] into a canonical C-ABI [`LmnkStatus`].
#[inline(always)]
const fn map_space_error(err: SpaceMapError) -> LmnkStatus {
    match err {
        SpaceMapError::InvalidAbiVersion => LMNK_ERR_VERSION_MISMATCH,
        _ => LMNK_ERR_SPACE_MAP_INVALID,
    }
}

// ===================================================================
// 5. Composite Space Map & Shared Stigmergic Board (5 functions)
// ===================================================================

/// Verifies structural invariants, monotonic restrictions, topology binding, and both
/// `public_base_crc32` and `active_map_crc32` on a 128-byte [`lmnk_space_map_t`] (`0 alloc`, `0 fdiv`).
///
/// # Safety
/// `map` must be a non-null, 64-byte aligned readable [`lmnk_space_map_t`] pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_space_map_verify(map: *const lmnk_space_map_t) -> LmnkStatus {
    ffi_boundary!({
        validate_ptr(map)?;
        // SAFETY: `map` is validated non-null and 64-byte aligned.
        let m = unsafe { FfiHandleRef::from_raw(map)? };
        verify_space_map_crc32(&m).map_err(map_space_error)?;
        Ok(LMNK_OK)
    })
}

/// Validates a stamped 128-byte [`lmnk_space_map_t`] and initializes a 1,152-byte
/// [`lmnk_composite_space_board_t`] with inert `BoundaryPulse` slots bound to `active_map_crc32`
/// (`0 alloc`, `0 fdiv`).
///
/// # Safety
/// `map` (64B aligned) and `board_out` (64B aligned) must be non-null, naturally aligned, and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_space_board_init(
    map: *const lmnk_space_map_t,
    board_out: *mut lmnk_composite_space_board_t,
) -> LmnkStatus {
    ffi_boundary!({
        validate_ptr(map)?;
        validate_ptr(board_out)?;
        check_disjoint_rw(
            &[(board_out.addr(), size_of::<lmnk_composite_space_board_t>())],
            &[(map.addr(), size_of::<lmnk_space_map_t>())],
        )?;
        // SAFETY: `map` and `board_out` are validated non-null, 64B aligned, and disjoint.
        let (m, mut out) = unsafe {
            (
                FfiHandleRef::from_raw(map)?,
                FfiHandleMut::from_raw(board_out)?,
            )
        };
        let board = CompositeSpaceBoard::from_stamped_map(*m).map_err(map_space_error)?;
        *out = board;
        Ok(LMNK_OK)
    })
}

/// Records one slot observation onto `board_inout` and executes two-pass upward taint propagation
/// across ancestor slots (`0 alloc`, `0 fdiv`).
///
/// Caller must initialize `params->struct_size = sizeof(lmnk_space_observation_params_t)` (`32`)
/// and zero-fill `params->reserved`.
///
/// # Safety
/// `board_inout` (64B aligned) and `params` (4B aligned) must be non-null, naturally aligned,
/// and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_space_board_record_observation(
    board_inout: *mut lmnk_composite_space_board_t,
    params: *const lmnk_space_observation_params_t,
) -> LmnkStatus {
    ffi_boundary!({
        validate_ptr(board_inout)?;
        validate_ptr(params)?;
        check_disjoint_rw(
            &[(
                board_inout.addr(),
                size_of::<lmnk_composite_space_board_t>(),
            )],
            &[(params.addr(), size_of::<lmnk_space_observation_params_t>())],
        )?;
        // SAFETY: `board_inout` and `params` are validated non-null, aligned, and disjoint.
        let (mut board, p) = unsafe {
            (
                FfiHandleMut::from_raw(board_inout)?,
                FfiHandleRef::from_raw(params)?,
            )
        };
        validate_param_struct_size::<lmnk_space_observation_params_t>(p.struct_size)?;
        if (p.flags & !LMNK_SPACE_OBS_KNOWN_FLAGS) != 0
            || p.reserved != [0; 13]
            || p.pressure_q15 > SPINE_ENTROPY_Q15_ONE
            || p.chatter_q7 > 128
        {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }

        board.verify_map().map_err(map_space_error)?;
        let slot_idx = usize::from(p.slot_idx);
        if slot_idx >= usize::from(board.map.space_count) {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }

        let observed = (p.flags & LMNK_SPACE_OBS_FLAG_OBSERVED) != 0;
        let _ = board
            .record_slot_observation(
                slot_idx,
                p.pressure_q15,
                p.pressure_delta_q15,
                p.chatter_q7,
                observed,
                p.epoch_id,
            )
            .map_err(map_space_error)?;
        Ok(LMNK_OK)
    })
}

/// Evaluates one composite-space arbitration step directly via
/// [`CompositeSpaceBoard::evaluate_composite_step`] (`Spine` -> optional `Ego` -> `Envelope` ->
/// two-pass upward taint propagation) and writes the resolved 64-byte [`lmnk_boundary_pulse_t`]
/// to `pulse_out` (`0 alloc`, `0 fdiv`).
///
/// Caller must initialize `params->struct_size = sizeof(lmnk_space_board_step_params_t)` (`96`)
/// and zero-fill `params->reserved` / `params->reserved2`.
///
/// # Safety
/// `board_inout` (64B aligned), `envelope_inout` (64B aligned), `params` (32B aligned), and
/// `pulse_out` (64B aligned) must be non-null, naturally aligned, and pairwise disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_space_board_step(
    board_inout: *mut lmnk_composite_space_board_t,
    envelope_inout: *mut lmnk_envelope_state_t,
    params: *const lmnk_space_board_step_params_t,
    pulse_out: *mut lmnk_boundary_pulse_t,
) -> LmnkStatus {
    ffi_boundary!({
        validate_ptr(board_inout)?;
        validate_ptr(envelope_inout)?;
        validate_ptr(params)?;
        validate_ptr(pulse_out)?;
        check_disjoint_rw(
            &[
                (
                    board_inout.addr(),
                    size_of::<lmnk_composite_space_board_t>(),
                ),
                (envelope_inout.addr(), size_of::<lmnk_envelope_state_t>()),
                (pulse_out.addr(), size_of::<lmnk_boundary_pulse_t>()),
            ],
            &[(params.addr(), size_of::<lmnk_space_board_step_params_t>())],
        )?;
        // SAFETY: All four pointers are validated non-null, aligned, and pairwise disjoint.
        let (mut board, mut env, p, mut out) = unsafe {
            (
                FfiHandleMut::from_raw(board_inout)?,
                FfiHandleMut::from_raw(envelope_inout)?,
                FfiHandleRef::from_raw(params)?,
                FfiHandleMut::from_raw(pulse_out)?,
            )
        };
        validate_param_struct_size::<lmnk_space_board_step_params_t>(p.struct_size)?;
        if (p.flags & !LMNK_SPACE_STEP_KNOWN_FLAGS) != 0
            || p.reserved != [0; 9]
            || p.reserved2 != [0; 16]
            || p.pressure_q15 > SPINE_ENTROPY_Q15_ONE
            || p.conflict_delta_q7 > 127
            || p.eps_self_q7 > 127
            || p.chatter_q7 > 128
            || !env.validate_invariants()
        {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }

        let eff_bounds = if (p.flags & LMNK_SPACE_STEP_FLAG_DEFAULT_BOUNDS) != 0 {
            EnvelopeBounds::new()
        } else {
            if !p.bounds.validate_invariants() || p.bounds.reserved != [0; 7] {
                return Err(LMNK_ERR_INVALID_ARGUMENT);
            }
            p.bounds
        };

        let ego_opt = if (p.flags & LMNK_SPACE_STEP_FLAG_ENABLE_EGO) != 0 {
            if (p.ego_config.config_flags & !EGO_SYMMETRY_KNOWN_FLAGS) != 0
                || p.ego_config.requested_scale_q7 > 127
                || p.ego_config.repulse_center_q7 > 127
                || p.ego_config.min_conflict_delta_q7 > 127
                || p.ego_config.reserved != [0; 6]
            {
                return Err(LMNK_ERR_INVALID_ARGUMENT);
            }
            Some(&p.ego_config)
        } else {
            None
        };

        board.verify_map().map_err(map_space_error)?;
        let parent_slot = usize::from(p.parent_slot);
        if parent_slot >= usize::from(board.map.space_count) {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }

        let input = CompositeStepInput {
            parent_slot,
            source_space_mask: p.source_space_mask,
            observed: (p.flags & LMNK_SPACE_STEP_FLAG_OBSERVED) != 0,
            conflict_delta_q7: p.conflict_delta_q7,
            eps_self_q7: p.eps_self_q7,
            pressure_q15: p.pressure_q15,
            pressure_delta_q15: p.pressure_delta_q15,
            chatter_q7: p.chatter_q7,
            epoch_id: p.epoch_id,
        };
        let resolved = board
            .evaluate_composite_step(&input, ego_opt, &eff_bounds, &mut env, None)
            .map_err(map_space_error)?;
        *out = resolved;
        Ok(LMNK_OK)
    })
}

/// Projects `slot_idx`'s [`lmnk_boundary_pulse_t`] through an external I/O aperture (`0 alloc`,
/// `0 fdiv`).
///
/// Always zero-clears `*pulse_out` and returns [`LMNK_ERR_EGRESS_BLOCKED`] whenever `slot_idx`
/// lies in the local suffix (`>= public_count`), carries static `RESTRICT_NO_EGRESS`, or carries
/// runtime `RESTRICT_NO_EGRESS` upward taint.
///
/// # Safety
/// `board` (64B aligned) and `pulse_out` (64B aligned) must be non-null, naturally aligned,
/// and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_space_board_project_external_io(
    board: *const lmnk_composite_space_board_t,
    slot_idx: u16,
    pulse_out: *mut lmnk_boundary_pulse_t,
) -> LmnkStatus {
    ffi_boundary!({
        validate_ptr(board)?;
        validate_ptr(pulse_out)?;
        check_disjoint_rw(
            &[(pulse_out.addr(), size_of::<lmnk_boundary_pulse_t>())],
            &[(board.addr(), size_of::<lmnk_composite_space_board_t>())],
        )?;
        // SAFETY: `board` and `pulse_out` are validated non-null, 64B aligned, and disjoint.
        let (b, mut out) = unsafe {
            (
                FfiHandleRef::from_raw(board)?,
                FfiHandleMut::from_raw(pulse_out)?,
            )
        };
        if let Err(err) = b.verify_map() {
            *out = BoundaryPulse::zeroed();
            return Err(map_space_error(err));
        }
        let idx = usize::from(slot_idx);
        if idx >= usize::from(b.map.space_count) {
            *out = BoundaryPulse::zeroed();
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }
        match b.project_external_io(idx) {
            Some(projected) => {
                *out = projected;
                Ok(LMNK_OK)
            }
            None => {
                *out = BoundaryPulse::zeroed();
                Err(LMNK_ERR_EGRESS_BLOCKED)
            }
        }
    })
}

/// Composes up to `16` per-slot 64-lane Q0.7 phase profiles using non-saturating,
/// source-weight-normalized signed $\mathfrak{so}(2)$ arithmetic (`0 alloc`, `0 fdiv`, `0 idiv`),
/// emitting both `Q7` (`[-127, 127]`) and sub-LSB `Q15` (`[-32_512, 32_512]`, `256 = 1 Q7 LSB`)
/// phase deltas into `out`.
///
/// Caller must initialize `params->struct_size = sizeof(lmnk_compose_slots_params_t)`, set
/// `params->flags = 0`, pass `space_count <= 16` and `global_scale_q7 <= 128`, and supply a
/// non-null `params->slot_profiles` buffer holding `16 * 64 = 1,024` `lmnk_q7_t` elements.
///
/// # Safety
/// `params`, `params->slot_profiles` (`1,024` readable bytes), and `out` (`192` writable bytes,
/// 64B aligned) must be non-null, naturally aligned, and disjoint from `out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_compose_signed_slots_16x64(
    params: *const lmnk_compose_slots_params_t,
    out: *mut lmnk_composed_phase_deltas_t,
) -> LmnkStatus {
    ffi_boundary!({
        validate_ptr(params)?;
        validate_ptr(out)?;
        check_disjoint_rw(
            &[(out.addr(), size_of::<lmnk_composed_phase_deltas_t>())],
            &[(params.addr(), size_of::<lmnk_compose_slots_params_t>())],
        )?;
        // SAFETY: `params` and `out` are verified non-null, aligned, and disjoint above.
        let (p, mut dst) = unsafe {
            (
                FfiHandleRef::from_raw(params)?,
                FfiHandleMut::from_raw(out)?,
            )
        };
        validate_param_struct_size::<lmnk_compose_slots_params_t>(p.struct_size)?;
        if p.flags != 0
            || usize::from(p.space_count) > MAX_COMPOSITE_SPACES
            || p.global_scale_q7 > 128
        {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }
        const TOTAL_ELEMS: usize = MAX_COMPOSITE_SPACES * MAX_ATTENTION_HEADS;
        validate_raw_slice_bounds(p.slot_profiles, TOTAL_ELEMS)?;
        check_disjoint_rw(
            &[(out.addr(), size_of::<lmnk_composed_phase_deltas_t>())],
            &[(p.slot_profiles.addr(), TOTAL_ELEMS)],
        )?;
        // SAFETY: `p.slot_profiles` is verified non-null, disjoint from `out`, and bounds-checked
        // for `TOTAL_ELEMS` (`1,024`) `i8` elements (1-byte alignment).
        let flat = unsafe { slice::from_raw_parts(p.slot_profiles, TOTAL_ELEMS) };
        let mut profiles = [[0 as PhaseQ7; MAX_ATTENTION_HEADS]; MAX_COMPOSITE_SPACES];
        let mut k = 0usize;
        while k < MAX_COMPOSITE_SPACES {
            let base = k * MAX_ATTENTION_HEADS;
            profiles[k].copy_from_slice(&flat[base..base + MAX_ATTENTION_HEADS]);
            k += 1;
        }
        *dst = crate::foundation::branchless_q7_compose_signed_slots_16x64(
            &profiles,
            &p.weights_q7,
            p.space_count,
            p.source_space_mask,
            p.pull_space_mask,
            p.reject_space_mask,
            p.global_scale_q7,
        );
        Ok(LMNK_OK)
    })
}
