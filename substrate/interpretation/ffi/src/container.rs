// name: substrate/interpretation/ffi/src/container.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Category 5: Generic `LMNK` (`0x0000_0A00`) 64B-aligned binary container C-ABI
//! exports (`lmnk_container_write`, `lmnk_container_verify`, `lmnk_container_find_section`).

use core::mem::size_of;

use liminika_core::{
    CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE, CONTAINER_KNOWN_FLAGS, ContainerError,
    ContainerView, MAX_CONTAINER_BYTES, MAX_CONTAINER_SECTIONS, SectionInput,
    encode_container_with_len, is_valid_container_profile_kind, required_container_len,
};

use crate::types::{
    LMNK_ERR_BUFFER_TOO_SMALL, LMNK_ERR_CONTAINER_CORRUPTED, LMNK_ERR_INVALID_ARGUMENT,
    LMNK_ERR_LOCAL_CONTAMINATION, LMNK_ERR_NOT_FOUND, LMNK_ERR_VERSION_MISMATCH, LMNK_OK,
    LmnkContainerSectionView, LmnkContainerVerifyReport, LmnkContainerWriteParams,
    LmnkSectionInput, LmnkStatus,
};
use crate::{ffi_guard, ffi_ptr};

fn map_container_err(err: ContainerError) -> LmnkStatus {
    match err {
        ContainerError::BufferTooSmall => LMNK_ERR_BUFFER_TOO_SMALL,
        ContainerError::Corrupted => LMNK_ERR_CONTAINER_CORRUPTED,
        ContainerError::VersionMismatch => LMNK_ERR_VERSION_MISMATCH,
        ContainerError::InvalidArgument => LMNK_ERR_INVALID_ARGUMENT,
        ContainerError::LocalContamination => LMNK_ERR_LOCAL_CONTAMINATION,
    }
}

/// Encodes `section_count` typed payload slices into a 64B-aligned `LMNK` Container v3
/// (`0x0000_0A00`) binary container inside caller-owned `out_buf` (`0 alloc`, `0 void*`).
/// `params` supports bidirectional Prefix-Compat.
///
/// Size-query mode: passing `out_buf == NULL` with `out_capacity == 0` validates all inputs,
/// writes the exact required container byte length into `*out_written`, and returns
/// [`LMNK_ERR_BUFFER_TOO_SMALL`]. Passing `out_buf == NULL` with `out_capacity > 0` returns
/// [`crate::types::LMNK_ERR_NULL_POINTER`]. If `out_capacity` is smaller than required, writes
/// the required byte length into `*out_written` without touching `out_buf` and returns
/// [`LMNK_ERR_BUFFER_TOO_SMALL`]. On all other errors, both `out_buf` and `*out_written` remain
/// completely unchanged.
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
    out_buf: *mut u8,
    out_capacity: usize,
    out_written: *mut usize,
) -> LmnkStatus {
    ffi_guard(|| {
        if let Err(code) = ffi_ptr::check_ptr_align(params) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_ptr_align(out_written) {
            return code;
        }
        let is_size_query = out_buf.is_null() && out_capacity == 0;
        if !is_size_query && let Err(code) = ffi_ptr::check_ptr_align(out_buf) {
            return code;
        }
        if out_capacity > (isize::MAX as usize) {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        let out_range = if is_size_query {
            (0usize, 0usize)
        } else {
            (out_buf.addr(), out_capacity)
        };
        let written_range = (out_written.addr(), size_of::<usize>());
        if let Err(code) = ffi_ptr::check_disjoint(out_range, &[written_range]) {
            return code;
        }
        if section_count == 0 && !sections.is_null() && !sections.is_aligned() {
            return crate::types::LMNK_ERR_ALIGNMENT;
        }

        let mut stack_sections = [SectionInput {
            kind: 0,
            flags: 0,
            payload: &[],
        }; MAX_CONTAINER_SECTIONS as usize];
        let max_desc_bytes = (MAX_CONTAINER_SECTIONS as usize) * size_of::<LmnkSectionInput>();

        // SAFETY: Alignment, capacity cap, and output disjointness verified above; delegates
        // strictly to audited `ffi_ptr::*` constructors without touching `out_buf`.
        let (p_copy, written_slot, out_buf_guard) = match unsafe {
            (|| -> Result<_, LmnkStatus> {
                let p_copy =
                    ffi_ptr::InPrefixCopy::from_raw_disjoint(params, &[out_range, written_range])?;
                let p = p_copy.get();
                if p.format_minor != 0
                    || section_count > (MAX_CONTAINER_SECTIONS as usize)
                    || (p.container_flags & !CONTAINER_KNOWN_FLAGS) != 0
                {
                    return Err(LMNK_ERR_INVALID_ARGUMENT);
                }
                if (p.container_flags & CONTAINER_FLAG_LOCAL) != 0
                    && (p.container_flags & CONTAINER_FLAG_PORTABLE_PACKAGE) != 0
                {
                    return Err(LMNK_ERR_LOCAL_CONTAMINATION);
                }
                if section_count > 0 {
                    let raw_sections = ffi_ptr::read_slice_bounded(
                        sections,
                        section_count,
                        max_desc_bytes,
                        LMNK_ERR_INVALID_ARGUMENT,
                        &[out_range, written_range],
                    )?;
                    let mut total_payload_bytes = 0usize;
                    let mut i = 0usize;
                    while i < section_count {
                        let entry = raw_sections[i];
                        ffi_ptr::validate_section_entry(
                            entry,
                            &mut total_payload_bytes,
                            out_range,
                            written_range,
                        )?;
                        let payload = ffi_ptr::read_slice_bounded(
                            entry.payload,
                            entry.payload_len,
                            MAX_CONTAINER_BYTES,
                            LMNK_ERR_INVALID_ARGUMENT,
                            &[out_range, written_range],
                        )?;
                        stack_sections[i] = SectionInput {
                            kind: entry.kind,
                            flags: entry.flags,
                            payload,
                        };
                        i += 1;
                    }
                }
                let written_slot = ffi_ptr::OutPrefixSlot::from_raw_unversioned(out_written, &[])?;
                let out_buf_guard = if is_size_query {
                    None
                } else {
                    Some(ffi_ptr::OutBuf::from_raw(out_buf, out_capacity)?)
                };
                Ok((p_copy, written_slot, out_buf_guard))
            })()
        } {
            Ok(v) => v,
            Err(code) => return code,
        };

        let p = p_copy.get();
        if !is_valid_container_profile_kind(p.profile_kind) {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        let active = &stack_sections[..section_count];
        let required = match required_container_len(active) {
            Ok(len) => len,
            Err(e) => return map_container_err(e),
        };
        if out_capacity < required {
            written_slot.write(required);
            return LMNK_ERR_BUFFER_TOO_SMALL;
        }
        let Some(buf_guard) = out_buf_guard else {
            written_slot.write(required);
            return LMNK_ERR_BUFFER_TOO_SMALL;
        };
        let out_slice = match buf_guard.zero_and_take(required, MAX_CONTAINER_BYTES) {
            Ok(s) => s,
            Err(code) => return code,
        };

        match encode_container_with_len(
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

/// Exhaustively verifies a `LMNK` Container v3 (`0x0000_0A00`) binary container buffer (format
/// signature, version, flags, `LOCAL`/`PORTABLE` isolation, 64B alignment, namespaces, and all
/// header, section-table, and payload CRC32s) and populates `report_out` (`0 alloc`, `0 void*`).
/// `report_out` supports bidirectional Prefix-Compat. On any error, `*report_out` is unchanged.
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
        if let Err(code) = ffi_ptr::check_ptr_align(bytes) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_ptr_align(report_out) {
            return code;
        }
        if byte_len > MAX_CONTAINER_BYTES {
            return LMNK_ERR_CONTAINER_CORRUPTED;
        }

        // SAFETY: Alignment and byte_len cap verified above; `OutPrefixSlot` validates
        // `caller_size` FIRST so `read_slice_bounded` enforces full caller_size-width disjointness.
        let (report_slot, slice) = match unsafe {
            (|| -> Result<_, LmnkStatus> {
                let rep_head_ptr = ffi_ptr::prefix_head_ptr(report_out, &[])?;
                let rep_head = ffi_ptr::read_slice_bounded(
                    rep_head_ptr,
                    1,
                    ffi_ptr::PREFIX_HEAD_BYTES,
                    crate::types::LMNK_ERR_STRUCT_SIZE,
                    &[],
                )?;
                let report_slot =
                    ffi_ptr::OutPrefixSlot::from_raw_versioned_head(report_out, rep_head, &[])?;
                let report_r = ffi_ptr::out_slot_range(&report_slot);
                let slice = ffi_ptr::read_slice_bounded(
                    bytes,
                    byte_len,
                    MAX_CONTAINER_BYTES,
                    LMNK_ERR_CONTAINER_CORRUPTED,
                    &[report_r],
                )?;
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
            reserved: [0; 10],
        });
        LMNK_OK
    })
}

/// Verifies a `LMNK` Container v3 (`0x0000_0A00`) binary container buffer and returns a zero-copy
/// typed view of section `kind` pointing directly inside `bytes` (`0 alloc`, `0 void*`).
/// `view_out` supports bidirectional Prefix-Compat; GC-managed wrappers may slice `bytes` via
/// `(offset, payload_len)` without pinning `payload_ptr`.
///
/// Returns [`LMNK_ERR_NOT_FOUND`] when the container is valid but `kind` is absent. On ANY error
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
        if let Err(code) = ffi_ptr::check_ptr_align(bytes) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_ptr_align(view_out) {
            return code;
        }
        if byte_len > MAX_CONTAINER_BYTES {
            return LMNK_ERR_CONTAINER_CORRUPTED;
        }

        // SAFETY: Alignment and byte_len cap verified above; `OutPrefixSlot` validates
        // `caller_size` FIRST so `read_slice_bounded` enforces full caller_size-width disjointness.
        let (view_slot, slice) = match unsafe {
            (|| -> Result<_, LmnkStatus> {
                let view_head_ptr = ffi_ptr::prefix_head_ptr(view_out, &[])?;
                let view_head = ffi_ptr::read_slice_bounded(
                    view_head_ptr,
                    1,
                    ffi_ptr::PREFIX_HEAD_BYTES,
                    crate::types::LMNK_ERR_STRUCT_SIZE,
                    &[],
                )?;
                let view_slot =
                    ffi_ptr::OutPrefixSlot::from_raw_versioned_head(view_out, view_head, &[])?;
                let view_r = ffi_ptr::out_slot_range(&view_slot);
                let slice = ffi_ptr::read_slice_bounded(
                    bytes,
                    byte_len,
                    MAX_CONTAINER_BYTES,
                    LMNK_ERR_CONTAINER_CORRUPTED,
                    &[view_r],
                )?;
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
        let payload_ptr = match ffi_ptr::subslice_ptr(slice, entry.offset as usize, payload.len()) {
            Ok(p) => p,
            Err(code) => return code,
        };
        view_slot.write(LmnkContainerSectionView {
            struct_size: size_of::<LmnkContainerSectionView>() as u32,
            kind: entry.kind,
            flags: entry.flags,
            offset: entry.offset,
            payload_crc32: entry.payload_crc32,
            payload_ptr,
            payload_len: payload.len(),
        });
        LMNK_OK
    })
}
