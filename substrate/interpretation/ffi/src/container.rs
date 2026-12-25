// name: substrate/interpretation/ffi/src/container.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Category 5: Generic `LMNK` (`0x0000_0A00`) 64B-aligned binary container C-ABI
//! exports (`lmnk_container_write`, `lmnk_container_verify`, `lmnk_container_find_section`).

use core::mem::size_of;

use liminika_core::{
    CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE, CONTAINER_KNOWN_FLAGS, ContainerError,
    ContainerView, MAX_CONTAINER_BYTES, MAX_CONTAINER_SECTIONS, SectionInput,
    encode_container_into_uninit, is_valid_container_profile_kind, required_container_len,
};

use crate::types::{
    LMNK_ERR_BUFFER_TOO_SMALL, LMNK_ERR_CONTAINER_CORRUPTED, LMNK_ERR_INVALID_ARGUMENT,
    LMNK_ERR_LOCAL_CONTAMINATION, LMNK_ERR_NOT_FOUND, LMNK_ERR_STRUCT_SIZE,
    LMNK_ERR_VERSION_MISMATCH, LMNK_OK, LmnkContainerSectionView, LmnkContainerVerifyReport,
    LmnkContainerWriteParams, LmnkSectionInput, LmnkStatus,
};
use crate::{ffi_guard, ffi_ptr};

fn map_container_err(err: ContainerError) -> LmnkStatus {
    match err {
        ContainerError::BufferTooSmall => LMNK_ERR_BUFFER_TOO_SMALL,
        ContainerError::Corrupted => LMNK_ERR_CONTAINER_CORRUPTED,
        ContainerError::VersionMismatch => LMNK_ERR_VERSION_MISMATCH,
        ContainerError::InvalidArgument => LMNK_ERR_INVALID_ARGUMENT,
        ContainerError::LocalContamination => LMNK_ERR_LOCAL_CONTAMINATION,
        _ => LMNK_ERR_CONTAINER_CORRUPTED,
    }
}

/// Encodes `section_count` typed payload slices into a 64B-aligned `LMNK` (`0x0000_0A00`) binary
/// container inside caller-owned `buf_out` (`0 alloc`, `0 void*`). `params` supports bidirectional
/// Prefix-Compat.
///
/// Size-query mode (zero exceptions to Error Atomicity):
/// - `buf_out == NULL && out_capacity == 0`: validates all inputs, writes the exact required
///   container byte length into `*written_out`, and returns [`LMNK_OK`].
/// - `buf_out == NULL && out_capacity != 0`: returns [`crate::types::LMNK_ERR_NULL_POINTER`]
///   without touching `*written_out`.
/// - `buf_out != NULL && out_capacity < required`: returns [`LMNK_ERR_BUFFER_TOO_SMALL`] while
///   leaving BOTH `buf_out` AND `*written_out` completely unchanged.
/// - `format_minor != 0`: returns [`LMNK_ERR_VERSION_MISMATCH`].
/// - `byte_len` / payload exceeding `MAX_CONTAINER_BYTES` (`64 MiB`): returns
///   [`LMNK_ERR_INVALID_ARGUMENT`].
///
/// # Safety
/// Every non-null pointer must satisfy alignment and validity requirements. When `section_count`
/// is non-zero, `sections` must point to `section_count` valid [`LmnkSectionInput`] entries whose
/// `payload` pointers each reference `payload_len` readable bytes.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_container_write(
    params: *const LmnkContainerWriteParams,
    sections: *const LmnkSectionInput,
    section_count: usize,
    buf_out: *mut u8,
    out_capacity: usize,
    written_out: *mut usize,
) -> LmnkStatus {
    ffi_guard(|| {
        // Stage 1: all required top-level pointers non-null (-2).
        if let Err(code) = ffi_ptr::check_non_null(params) {
            return code;
        }
        if section_count > 0
            && let Err(code) = ffi_ptr::check_non_null(sections)
        {
            return code;
        }
        let is_size_query = buf_out.is_null() && out_capacity == 0;
        if !is_size_query && let Err(code) = ffi_ptr::check_non_null(buf_out) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_non_null(written_out) {
            return code;
        }

        // Stage 2: all non-null top-level pointers naturally aligned (-3).
        if let Err(code) = ffi_ptr::check_aligned(params) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_optional_aligned(sections) {
            return code;
        }
        if !is_size_query && let Err(code) = ffi_ptr::check_aligned(buf_out) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_aligned(written_out) {
            return code;
        }

        // Stage 3a: hard span caps (-1).
        if out_capacity > (isize::MAX as usize) || section_count > (MAX_CONTAINER_SECTIONS as usize)
        {
            return LMNK_ERR_INVALID_ARGUMENT;
        }

        let out_range = if is_size_query {
            (0usize, 0usize)
        } else {
            (buf_out.addr(), out_capacity)
        };
        let written_range = (written_out.addr(), size_of::<usize>());

        let mut stack_sections = [SectionInput {
            kind: 0,
            flags: 0,
            payload: &[],
        }; MAX_CONTAINER_SECTIONS as usize];
        let max_desc_bytes = (MAX_CONTAINER_SECTIONS as usize) * size_of::<LmnkSectionInput>();
        let sec_bytes = section_count * size_of::<LmnkSectionInput>();

        // SAFETY: Stages 1-3a verified above; delegates strictly to audited `ffi_ptr::*` helpers
        // reading `params->struct_size` (Stage 3b, -4), checking full top-level overlaps
        // (Stage 4, -7), running the nested section-payload sub-stage (-2 -> -1 -> -7), and
        // acquiring write-only output slots strictly after all overlap checks pass.
        let (p, written_slot, out_buf_guard) = match unsafe {
            (|| -> Result<_, LmnkStatus> {
                // Stage 3b: immutable leading `struct_size` (-4).
                let in_head = ffi_ptr::read_slice_bounded(
                    ffi_ptr::prefix_head_u32_ptr(params),
                    1,
                    ffi_ptr::PREFIX_HEAD_BYTES,
                    LMNK_ERR_STRUCT_SIZE,
                    &[],
                )?;
                let in_sz = ffi_ptr::validate_prefix_head::<LmnkContainerWriteParams>(
                    ffi_ptr::const_ptr_addr(params),
                    in_head,
                )?;

                // Stage 4: full caller_size-width top-level overlap checks (-7) before any `&mut`.
                ffi_ptr::check_disjoint(out_range, &[written_range])?;
                let params_r = (ffi_ptr::const_ptr_addr(params), in_sz);
                ffi_ptr::check_disjoint(params_r, &[out_range, written_range])?;
                if section_count > 0 {
                    let sec_r = (ffi_ptr::const_ptr_addr(sections), sec_bytes);
                    ffi_ptr::check_disjoint(sec_r, &[out_range, written_range])?;
                }

                // Nested pointer sub-stage (section_count > 0): -2 -> -1 -> -7.
                if section_count > 0 {
                    let raw_sections = ffi_ptr::read_slice_bounded(
                        sections,
                        section_count,
                        max_desc_bytes,
                        LMNK_ERR_INVALID_ARGUMENT,
                        &[],
                    )?;
                    ffi_ptr::validate_section_entries_staged(
                        raw_sections,
                        out_range,
                        written_range,
                    )?;
                    let mut i = 0usize;
                    while i < section_count {
                        let entry = raw_sections[i];
                        let payload = ffi_ptr::read_slice_bounded(
                            entry.payload,
                            entry.payload_len,
                            MAX_CONTAINER_BYTES,
                            LMNK_ERR_INVALID_ARGUMENT,
                            &[],
                        )?;
                        stack_sections[i] = SectionInput {
                            kind: entry.kind,
                            flags: entry.flags,
                            payload,
                        };
                        i += 1;
                    }
                }

                // Stage 5a: Prefix-Compat decode & Case B tail-zero check (-1).
                let in_raw = ffi_ptr::read_slice_bounded(
                    ffi_ptr::prefix_const_bytes_ptr(params),
                    in_sz,
                    ffi_ptr::max_prefix_size::<LmnkContainerWriteParams>(),
                    LMNK_ERR_STRUCT_SIZE,
                    &[],
                )?;
                let p = ffi_ptr::decode_prefix_input::<LmnkContainerWriteParams>(in_raw)?;

                let (wp, wlen) = ffi_ptr::check_out_unversioned_ptr(written_out, &[])?;
                let wraw = ffi_ptr::raw_mut_uninit_bytes(wp, wlen, wlen, &[])?;
                let written_slot: ffi_ptr::OutPrefixSlot<'_, usize> =
                    ffi_ptr::out_slot_unversioned(wraw);
                let out_buf_guard = if is_size_query {
                    None
                } else {
                    let braw = ffi_ptr::raw_mut_uninit_bytes(
                        buf_out,
                        out_capacity,
                        isize::MAX as usize,
                        &[],
                    )?;
                    Some(ffi_ptr::out_buf_from_uninit(braw))
                };
                Ok((p, written_slot, out_buf_guard))
            })()
        } {
            Ok(v) => v,
            Err(code) => return code,
        };

        // Stage 5b: reserved, flags, and profile_kind (-1).
        if p.reserved_tail != 0
            || (p.container_flags & !CONTAINER_KNOWN_FLAGS) != 0
            || !is_valid_container_profile_kind(p.profile_kind)
        {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        // Stage 6: format version (-20).
        if p.format_minor != 0 {
            return LMNK_ERR_VERSION_MISMATCH;
        }
        // Stage 7: confinement (-30), section structural validation, and capacity (-5).
        if (p.container_flags & CONTAINER_FLAG_LOCAL) != 0
            && (p.container_flags & CONTAINER_FLAG_PORTABLE_PACKAGE) != 0
        {
            return LMNK_ERR_LOCAL_CONTAMINATION;
        }
        let active = &stack_sections[..section_count];
        let required = match required_container_len(active) {
            Ok(len) => len,
            Err(e) => return map_container_err(e),
        };
        let Some(buf_guard) = out_buf_guard else {
            written_slot.write(required);
            return LMNK_OK;
        };
        if out_capacity < required {
            return LMNK_ERR_BUFFER_TOO_SMALL;
        }
        let out_slice = match buf_guard.take_uninit(required, MAX_CONTAINER_BYTES) {
            Ok(s) => s,
            Err(code) => return code,
        };

        match encode_container_into_uninit(
            p.profile_kind,
            p.container_flags,
            p.topology_crc32,
            p.timestamp_epoch_sec,
            active,
            required,
            out_slice,
        ) {
            Ok(written) => {
                written_slot.write(written);
                LMNK_OK
            }
            Err(e) => map_container_err(e),
        }
    })
}

/// Exhaustively verifies a `LMNK` (`0x0000_0A00`) binary container buffer (format signature,
/// version, `format_minor == 0`, flags, `LOCAL`/`PORTABLE` isolation, 64B alignment, namespaces,
/// and all header, section-table, and payload CRC32s) and populates `report_out` (`0 alloc`,
/// `0 void*`). `report_out` supports bidirectional Prefix-Compat. On any error, `*report_out` is
/// unchanged.
///
/// Passing `byte_len > MAX_CONTAINER_BYTES` (`64 MiB`) returns [`LMNK_ERR_INVALID_ARGUMENT`].
///
/// # Safety
/// `bytes` must reference `byte_len` readable bytes and `report_out` must be aligned, writable
/// [`LmnkContainerVerifyReport`] storage with `struct_size` initialized (or `NULL`, rejected).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_container_verify(
    bytes: *const u8,
    byte_len: usize,
    report_out: *mut LmnkContainerVerifyReport,
) -> LmnkStatus {
    ffi_guard(|| {
        // Stage 1: all required top-level pointers non-null (-2).
        if let Err(code) = ffi_ptr::check_non_null(bytes) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_non_null(report_out) {
            return code;
        }
        // Stage 2: all non-null top-level pointers naturally aligned (-3).
        if let Err(code) = ffi_ptr::check_aligned(bytes) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_aligned(report_out) {
            return code;
        }
        // Stage 3a: hard span cap (-1).
        if byte_len > MAX_CONTAINER_BYTES {
            return LMNK_ERR_INVALID_ARGUMENT;
        }

        // SAFETY: Stages 1-3a verified above; reads `report_out->struct_size` (Stage 3b, -4),
        // enforces full caller_size-width disjointness BEFORE forming `&mut` (Stage 4, -7).
        let (report_slot, slice) = match unsafe {
            (|| -> Result<_, LmnkStatus> {
                let rep_head = ffi_ptr::read_slice_bounded(
                    ffi_ptr::prefix_mut_head_u32_ptr(report_out),
                    1,
                    ffi_ptr::PREFIX_HEAD_BYTES,
                    LMNK_ERR_STRUCT_SIZE,
                    &[],
                )?;
                let rep_sz = ffi_ptr::validate_prefix_head::<LmnkContainerVerifyReport>(
                    ffi_ptr::mut_ptr_addr(report_out),
                    rep_head,
                )?;
                let report_r = (ffi_ptr::mut_ptr_addr(report_out), rep_sz);
                let slice_r = (ffi_ptr::const_ptr_addr(bytes), byte_len);
                ffi_ptr::check_disjoint(report_r, &[slice_r])?;

                let slice = ffi_ptr::read_slice_bounded(
                    bytes,
                    byte_len,
                    MAX_CONTAINER_BYTES,
                    LMNK_ERR_INVALID_ARGUMENT,
                    &[],
                )?;
                let rep_raw = ffi_ptr::raw_mut_uninit_bytes(
                    ffi_ptr::out_bytes_ptr(report_out),
                    rep_sz,
                    ffi_ptr::max_prefix_size::<LmnkContainerVerifyReport>(),
                    &[],
                )?;
                let report_slot: ffi_ptr::OutPrefixSlot<'_, LmnkContainerVerifyReport> =
                    ffi_ptr::out_slot_versioned(rep_raw);
                Ok((report_slot, slice))
            })()
        } {
            Ok(v) => v,
            Err(code) => return code,
        };

        let view = match ContainerView::parse(slice) {
            Ok(v) => v,
            Err(e) => return map_container_err(e),
        };
        let hdr = view.header();
        report_slot.write(LmnkContainerVerifyReport {
            struct_size: size_of::<LmnkContainerVerifyReport>() as u32,
            signature: hdr.signature,
            version: hdr.version,
            topology_crc32: hdr.topology_crc32,
            container_flags: hdr.container_flags,
            profile_kind: hdr.profile_kind,
            format_minor: hdr.format_minor,
            total_size: hdr.total_size,
            timestamp_epoch_sec: hdr.timestamp_epoch_sec,
            header_crc32: hdr.header_crc32,
            section_table_crc32: hdr.section_table_crc32,
            section_count: hdr.section_count,
            header_reserved: hdr.header_reserved,
            is_local: u8::from((hdr.container_flags & CONTAINER_FLAG_LOCAL) != 0),
            is_portable: u8::from((hdr.container_flags & CONTAINER_FLAG_PORTABLE_PACKAGE) != 0),
            reserved: [0; 2],
            reserved_tail: 0,
        });
        LMNK_OK
    })
}

/// Verifies a `LMNK` (`0x0000_0A00`) binary container buffer and writes a pointer-free 24-byte
/// [`LmnkContainerSectionView`] (`offset`, `payload_len`) for section `kind` (`0 alloc`, `0 void*`).
/// `view_out` supports bidirectional Prefix-Compat; every language slices `bytes` via
/// `(offset, payload_len)` with guaranteed postconditions `offset % 64 == 0`, `payload_len > 0`,
/// and `offset + payload_len <= byte_len`.
///
/// Returns [`LMNK_ERR_NOT_FOUND`] when the container is valid but `kind` is absent. Passing
/// `byte_len > MAX_CONTAINER_BYTES` returns [`LMNK_ERR_INVALID_ARGUMENT`]. On ANY error
/// (including [`LMNK_ERR_NOT_FOUND`]), `*view_out` is left completely unchanged.
///
/// # Safety
/// `bytes` must reference `byte_len` readable bytes and `view_out` must be aligned, writable
/// [`LmnkContainerSectionView`] storage with `struct_size` initialized (or `NULL`, rejected).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_container_find_section(
    bytes: *const u8,
    byte_len: usize,
    kind: u16,
    view_out: *mut LmnkContainerSectionView,
) -> LmnkStatus {
    ffi_guard(|| {
        // Stage 1: all required top-level pointers non-null (-2).
        if let Err(code) = ffi_ptr::check_non_null(bytes) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_non_null(view_out) {
            return code;
        }
        // Stage 2: all non-null top-level pointers naturally aligned (-3).
        if let Err(code) = ffi_ptr::check_aligned(bytes) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_aligned(view_out) {
            return code;
        }
        // Stage 3a: hard span cap (-1).
        if byte_len > MAX_CONTAINER_BYTES {
            return LMNK_ERR_INVALID_ARGUMENT;
        }

        // SAFETY: Stages 1-3a verified above; reads `view_out->struct_size` (Stage 3b, -4),
        // enforces full caller_size-width disjointness BEFORE forming `&mut` (Stage 4, -7).
        let (view_slot, slice) = match unsafe {
            (|| -> Result<_, LmnkStatus> {
                let view_head = ffi_ptr::read_slice_bounded(
                    ffi_ptr::prefix_mut_head_u32_ptr(view_out),
                    1,
                    ffi_ptr::PREFIX_HEAD_BYTES,
                    LMNK_ERR_STRUCT_SIZE,
                    &[],
                )?;
                let view_sz = ffi_ptr::validate_prefix_head::<LmnkContainerSectionView>(
                    ffi_ptr::mut_ptr_addr(view_out),
                    view_head,
                )?;
                let view_r = (ffi_ptr::mut_ptr_addr(view_out), view_sz);
                let slice_r = (ffi_ptr::const_ptr_addr(bytes), byte_len);
                ffi_ptr::check_disjoint(view_r, &[slice_r])?;

                let slice = ffi_ptr::read_slice_bounded(
                    bytes,
                    byte_len,
                    MAX_CONTAINER_BYTES,
                    LMNK_ERR_INVALID_ARGUMENT,
                    &[],
                )?;
                let view_raw = ffi_ptr::raw_mut_uninit_bytes(
                    ffi_ptr::out_bytes_ptr(view_out),
                    view_sz,
                    ffi_ptr::max_prefix_size::<LmnkContainerSectionView>(),
                    &[],
                )?;
                let view_slot: ffi_ptr::OutPrefixSlot<'_, LmnkContainerSectionView> =
                    ffi_ptr::out_slot_versioned(view_raw);
                Ok((view_slot, slice))
            })()
        } {
            Ok(v) => v,
            Err(code) => return code,
        };

        let view = match ContainerView::parse(slice) {
            Ok(v) => v,
            Err(e) => return map_container_err(e),
        };
        let Some((entry, payload)) = view.find_section(kind) else {
            return LMNK_ERR_NOT_FOUND;
        };
        let Ok(payload_len) = u32::try_from(payload.len()) else {
            return LMNK_ERR_CONTAINER_CORRUPTED;
        };
        let Some(end) = (entry.offset as usize).checked_add(payload_len as usize) else {
            return LMNK_ERR_CONTAINER_CORRUPTED;
        };
        if (entry.offset & 63) != 0 || payload_len == 0 || end > slice.len() {
            return LMNK_ERR_CONTAINER_CORRUPTED;
        }
        view_slot.write(LmnkContainerSectionView {
            struct_size: size_of::<LmnkContainerSectionView>() as u32,
            kind: entry.kind,
            flags: entry.flags,
            offset: entry.offset,
            payload_len,
            reserved_tail: 0,
        });
        LMNK_OK
    })
}
