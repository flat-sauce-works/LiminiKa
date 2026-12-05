// name: crates/ffi/src/compose.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Category 3: Non-saturating 16-slot x 64-element signed vector composer FFI export.

use core::mem::size_of;

use liminika_core::{
    ComposeRequest, ComposedVector64, SLOT_COUNT, VECTOR_LEN, compose_signed_slots_16x64,
};
use liminika_liminal::Q7_UNIT;

use crate::types::{
    LMNK_ERR_BUFFER_TOO_SMALL, LMNK_ERR_INVALID_ARGUMENT, LMNK_OK, LmnkComposeSlotsParams,
    LmnkStatus,
};
use crate::{ffi_guard, ptr_util, validate_struct_size};

/// Composes up to `16` signed Q0.7 vectors (`64` elements per slot) without intermediate `i8`
/// saturation into a 192-byte (`align(64)`) [`ComposedVector64`] (`0 alloc`, `0 float`).
///
/// `slots_16x64` must contain at least `params->slot_count * 64` signed `int8_t` elements in
/// row-major order.
///
/// # Safety
/// `slots_16x64`, `params`, and `out` must either be `NULL` (rejected fail-closed) or satisfy
/// their type alignment and validity requirements (`slots_len` readable `i8` elements).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_compose_signed_slots_16x64(
    slots_16x64: *const i8,
    slots_len: usize,
    params: *const LmnkComposeSlotsParams,
    out: *mut ComposedVector64,
) -> LmnkStatus {
    ffi_guard(|| {
        if let Err(code) = ptr_util::check_ptr_align(params) {
            return code;
        }
        if let Err(code) = ptr_util::check_ptr_align(out) {
            return code;
        }
        if let Err(code) = ptr_util::check_ptr_align(slots_16x64) {
            return code;
        }
        if ptr_util::ranges_overlap(
            out.addr(),
            size_of::<ComposedVector64>(),
            params.addr(),
            size_of::<LmnkComposeSlotsParams>(),
        ) || ptr_util::ranges_overlap(
            out.addr(),
            size_of::<ComposedVector64>(),
            slots_16x64.addr(),
            slots_len,
        ) {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        // SAFETY: `read_ref` validates non-null and alignment; caller guarantees valid storage.
        let p = match unsafe { ptr_util::read_ref(params) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if let Err(code) = validate_struct_size::<LmnkComposeSlotsParams>(p.struct_size) {
            return code;
        }
        if (p.slot_count as usize) > SLOT_COUNT
            || p.global_scale_q7 > Q7_UNIT
            || p.reserved != [0; 4]
        {
            return LMNK_ERR_INVALID_ARGUMENT;
        }

        // SAFETY: `read_slice` validates non-null, alignment, and length bounds; caller guarantees
        // `slots_len` readable `i8` elements.
        let raw_slots = match unsafe { ptr_util::read_slice(slots_16x64, slots_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let required = (p.slot_count as usize) * VECTOR_LEN;
        if raw_slots.len() < required {
            return LMNK_ERR_BUFFER_TOO_SMALL;
        }

        let mut stack_slots = [[0i8; VECTOR_LEN]; SLOT_COUNT];
        let mut s = 0usize;
        while s < (p.slot_count as usize) {
            let start = s * VECTOR_LEN;
            stack_slots[s].copy_from_slice(&raw_slots[start..start + VECTOR_LEN]);
            s += 1;
        }

        let req = ComposeRequest {
            weights_q7: p.weights_q7,
            slot_count: p.slot_count,
            source_mask: p.source_mask,
            pull_mask: p.pull_mask,
            reject_mask: p.reject_mask,
            global_scale_q7: p.global_scale_q7,
        };
        let composed = compose_signed_slots_16x64(&stack_slots, &req);
        // SAFETY: Non-null, alignment, and disjointness from inputs verified above; `write_out`
        // does not require prior initialization of `out`.
        match unsafe { ptr_util::write_out(out, composed) } {
            Ok(()) => LMNK_OK,
            Err(code) => code,
        }
    })
}
