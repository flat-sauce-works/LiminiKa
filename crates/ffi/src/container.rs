// name: crates/ffi/src/container.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Category 5: Generic `LMNK` Container v3 (`0x0000_0900`) 64B-aligned binary container C-ABI
//! exports (`lmnk_container_write`, `lmnk_container_verify`, `lmnk_container_find_section`).

use core::mem::size_of;
use core::ptr;

use liminika_core::{
    CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE, CONTAINER_KNOWN_FLAGS, ContainerError,
    ContainerView, MAX_CONTAINER_BYTES, MAX_CONTAINER_SECTIONS, SectionInput,
    encode_container_with_len, required_container_len,
};

use crate::types::{
    LMNK_ERR_BUFFER_TOO_SMALL, LMNK_ERR_CONTAINER_CORRUPTED, LMNK_ERR_INVALID_ARGUMENT,
    LMNK_ERR_LOCAL_CONTAMINATION, LMNK_ERR_NOT_FOUND, LMNK_ERR_VERSION_MISMATCH, LMNK_OK,
    LmnkContainerSectionView, LmnkContainerVerifyReport, LmnkContainerWriteParams,
    LmnkSectionInput, LmnkStatus,
};
use crate::{ffi_guard, ptr_util, validate_struct_size};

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
/// (`0x0000_0900`) binary container inside caller-owned `out_buf` (`0 alloc`, `0 void*`).
///
/// Size-query mode: passing `out_buf == NULL` with `out_capacity == 0` validates inputs, writes
/// the exact required container byte length into `*out_written`, and returns
/// [`LMNK_ERR_BUFFER_TOO_SMALL`]. Passing `out_buf == NULL` with `out_capacity > 0` returns
/// [`crate::types::LMNK_ERR_NULL_POINTER`]. If `out_capacity` is smaller than required, writes the required byte
/// length into `*out_written` without touching `out_buf` and returns [`LMNK_ERR_BUFFER_TOO_SMALL`].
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
        // Validate output pointers before forming any `&mut` reference so aliasing checks run
        // without creating overlapping mutable borrows.
        if let Err(code) = ptr_util::check_ptr_align(params) {
            return code;
        }
        if let Err(code) = ptr_util::check_ptr_align(out_written) {
            return code;
        }
        let is_size_query = out_buf.is_null() && out_capacity == 0;
        if !is_size_query && let Err(code) = ptr_util::check_ptr_align(out_buf) {
            return code;
        }
        if out_capacity > (isize::MAX as usize) {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        let out_addr = out_buf.addr();
        let written_addr = out_written.addr();
        let written_size = size_of::<usize>();
        let params_addr = params.addr();
        let params_size_full = size_of::<LmnkContainerWriteParams>();
        if (!is_size_query
            && (ptr_util::ranges_overlap(out_addr, out_capacity, written_addr, written_size)
                || ptr_util::ranges_overlap(out_addr, out_capacity, params_addr, params_size_full)))
            || ptr_util::ranges_overlap(written_addr, written_size, params_addr, params_size_full)
        {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        // SAFETY: Non-null, alignment, and disjointness verified above; reads only leading
        // `struct_size` before forming `&LmnkContainerWriteParams` so undersized caller structs
        // fail closed without out-of-bounds dereference.
        let params_size = match unsafe { ptr_util::read_leading_struct_size(params) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if let Err(code) = validate_struct_size::<LmnkContainerWriteParams>(params_size) {
            return code;
        }

        // SAFETY: Non-null, alignment, exact `struct_size`, and disjointness from mutable outputs
        // verified above.
        let p = match unsafe { ptr_util::read_ref(params) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if p.reserved != 0 || section_count > (MAX_CONTAINER_SECTIONS as usize) {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        if (p.container_flags & !CONTAINER_KNOWN_FLAGS) != 0 {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        if (p.container_flags & CONTAINER_FLAG_LOCAL) != 0
            && (p.container_flags & CONTAINER_FLAG_PORTABLE_PACKAGE) != 0
        {
            return LMNK_ERR_LOCAL_CONTAMINATION;
        }

        let raw_sections: &[LmnkSectionInput] = if section_count == 0 {
            if !sections.is_null() && !sections.is_aligned() {
                return crate::types::LMNK_ERR_ALIGNMENT;
            }
            &[]
        } else {
            if let Err(code) = ptr_util::check_ptr_align(sections) {
                return code;
            }
            let sections_bytes = section_count.saturating_mul(size_of::<LmnkSectionInput>());
            if (!is_size_query
                && ptr_util::ranges_overlap(
                    out_addr,
                    out_capacity,
                    sections.addr(),
                    sections_bytes,
                ))
                || ptr_util::ranges_overlap(
                    written_addr,
                    written_size,
                    sections.addr(),
                    sections_bytes,
                )
            {
                return LMNK_ERR_INVALID_ARGUMENT;
            }
            // SAFETY: Non-zero `section_count` validated `<= MAX_CONTAINER_SECTIONS`; `read_slice`
            // validates non-null and alignment.
            match unsafe { ptr_util::read_slice(sections, section_count) } {
                Ok(s) => s,
                Err(code) => return code,
            }
        };

        let mut stack_sections = [SectionInput {
            kind: 0,
            flags: 0,
            payload: &[],
        }; MAX_CONTAINER_SECTIONS as usize];

        let mut total_payload_bytes = 0usize;
        let mut i = 0usize;
        while i < section_count {
            let entry = raw_sections[i];
            if entry.reserved != 0 || entry.payload_len == 0 {
                return LMNK_ERR_INVALID_ARGUMENT;
            }
            // Enforce `MAX_CONTAINER_BYTES` BEFORE calling `read_slice` so oversized lengths
            // never form an out-of-bounds Rust slice over caller memory.
            if entry.payload_len > MAX_CONTAINER_BYTES {
                return LMNK_ERR_INVALID_ARGUMENT;
            }
            total_payload_bytes = total_payload_bytes.saturating_add(entry.payload_len);
            if total_payload_bytes > MAX_CONTAINER_BYTES {
                return LMNK_ERR_INVALID_ARGUMENT;
            }
            if let Err(code) = ptr_util::check_ptr_align(entry.payload) {
                return code;
            }
            if (!is_size_query
                && ptr_util::ranges_overlap(
                    out_addr,
                    out_capacity,
                    entry.payload.addr(),
                    entry.payload_len,
                ))
                || ptr_util::ranges_overlap(
                    written_addr,
                    written_size,
                    entry.payload.addr(),
                    entry.payload_len,
                )
            {
                return LMNK_ERR_INVALID_ARGUMENT;
            }
            // SAFETY: `read_slice` validates non-null, alignment, and bounds; `entry.payload_len`
            // was verified `<= MAX_CONTAINER_BYTES`; caller guarantees `entry.payload_len`
            // readable bytes at `entry.payload`.
            let payload = match unsafe { ptr_util::read_slice(entry.payload, entry.payload_len) } {
                Ok(s) => s,
                Err(code) => return code,
            };
            stack_sections[i] = SectionInput {
                kind: entry.kind,
                flags: entry.flags,
                payload,
            };
            i += 1;
        }

        let active = &stack_sections[..section_count];
        let required = match required_container_len(active) {
            Ok(len) => len,
            Err(e) => return map_container_err(e),
        };
        if out_capacity < required {
            // SAFETY: Non-null, alignment, and disjointness of `out_written` verified above;
            // `write_out` avoids forming `&mut usize` over uninitialized storage.
            if let Err(code) = unsafe { ptr_util::write_out(out_written, required) } {
                return code;
            }
            return LMNK_ERR_BUFFER_TOO_SMALL;
        }
        // SAFETY: Non-null, alignment, `out_capacity >= required`, and disjointness from `params`,
        // `out_written`, `sections`, and every section payload were verified above. Zeroing
        // `[..required]` once initializes potentially uninitialized caller memory for `&mut [u8]`,
        // while `encode_container_with_len` writes header/table/payloads without a second memset.
        let out_slice = match unsafe { ptr_util::zero_and_slice_mut(out_buf, required) } {
            Ok(s) => s,
            Err(code) => return code,
        };

        match encode_container_with_len(
            p.container_flags,
            p.topology_crc32,
            p.timestamp_epoch_sec,
            active,
            required,
            out_slice,
        ) {
            Ok(written) => {
                // SAFETY: Non-null, alignment, and disjointness of `out_written` verified above.
                match unsafe { ptr_util::write_out(out_written, written) } {
                    Ok(()) => LMNK_OK,
                    Err(code) => code,
                }
            }
            Err(e) => map_container_err(e),
        }
    })
}

/// Exhaustively verifies a `LMNK` Container v3 (`0x0000_0900`) binary container buffer (format
/// signature, version, flags, `LOCAL`/`PORTABLE` isolation, 64B alignment, namespaces, and all
/// header, section-table, and payload CRC32s) and populates `report_out` (`0 alloc`, `0 void*`).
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
        if let Err(code) = ptr_util::check_ptr_align(bytes) {
            return code;
        }
        if let Err(code) = ptr_util::check_ptr_align(report_out) {
            return code;
        }
        if ptr_util::ranges_overlap(
            bytes.addr(),
            byte_len,
            report_out.addr(),
            size_of::<LmnkContainerVerifyReport>(),
        ) {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        // SAFETY: Non-null, alignment, and disjointness verified above; reads only leading
        // `struct_size` initialized by caller.
        let report_size = match unsafe { ptr_util::read_leading_struct_size(report_out) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if let Err(code) = validate_struct_size::<LmnkContainerVerifyReport>(report_size) {
            return code;
        }
        // SAFETY: Non-null, alignment, disjointness, and length bounds verified above.
        let slice = match unsafe { ptr_util::read_slice(bytes, byte_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };

        let view = match ContainerView::parse(slice) {
            Ok(v) => v,
            Err(e) => return map_container_err(e),
        };
        let hdr = view.header();
        let report = LmnkContainerVerifyReport {
            struct_size: size_of::<LmnkContainerVerifyReport>() as u32,
            signature: hdr.signature,
            version: hdr.version,
            topology_crc32: hdr.topology_crc32,
            container_flags: hdr.container_flags,
            section_table_offset: hdr.section_table_offset,
            total_size: hdr.total_size,
            timestamp_epoch_sec: hdr.timestamp_epoch_sec,
            header_crc32: hdr.header_crc32,
            section_table_crc32: hdr.section_table_crc32,
            section_count: hdr.section_count,
            header_size: hdr.header_size,
            is_local: u8::from((hdr.container_flags & CONTAINER_FLAG_LOCAL) != 0),
            is_portable: u8::from((hdr.container_flags & CONTAINER_FLAG_PORTABLE_PACKAGE) != 0),
            reserved: [0; 10],
        };
        // SAFETY: Non-null, alignment, and disjointness verified above; `write_out` avoids forming
        // `&mut` over uninitialized tail members.
        match unsafe { ptr_util::write_out(report_out, report) } {
            Ok(()) => LMNK_OK,
            Err(code) => code,
        }
    })
}

/// Verifies a `LMNK` Container v3 (`0x0000_0900`) binary container buffer and returns a zero-copy
/// typed view of section `kind` pointing directly inside `bytes` (`0 alloc`, `0 void*`).
///
/// Returns [`LMNK_ERR_NOT_FOUND`] when the container is valid but `kind` is absent.
///
/// # Safety
/// `bytes` must reference `byte_len` readable bytes and `view_out` must be aligned, writable
/// [`LmnkContainerSectionView`] storage with `struct_size` initialized (or `NULL`, rejected).
/// The returned `payload_ptr` borrows from `bytes` and remains valid only while `bytes` is live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_container_find_section(
    bytes: *const u8,
    byte_len: usize,
    kind: u16,
    view_out: *mut LmnkContainerSectionView,
) -> LmnkStatus {
    ffi_guard(|| {
        if let Err(code) = ptr_util::check_ptr_align(bytes) {
            return code;
        }
        if let Err(code) = ptr_util::check_ptr_align(view_out) {
            return code;
        }
        if ptr_util::ranges_overlap(
            bytes.addr(),
            byte_len,
            view_out.addr(),
            size_of::<LmnkContainerSectionView>(),
        ) {
            return LMNK_ERR_INVALID_ARGUMENT;
        }
        // SAFETY: Non-null, alignment, and disjointness verified above; reads only leading
        // `struct_size` initialized by caller.
        let view_size = match unsafe { ptr_util::read_leading_struct_size(view_out) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if let Err(code) = validate_struct_size::<LmnkContainerSectionView>(view_size) {
            return code;
        }
        // SAFETY: Non-null, alignment, disjointness, and length bounds verified above.
        let slice = match unsafe { ptr_util::read_slice(bytes, byte_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };

        let view = match ContainerView::parse(slice) {
            Ok(v) => v,
            Err(e) => return map_container_err(e),
        };
        let Some((entry, payload)) = view.find_section(kind) else {
            let empty_view = LmnkContainerSectionView {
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
            // SAFETY: Non-null, alignment, and disjointness verified above.
            if let Err(code) = unsafe { ptr_util::write_out(view_out, empty_view) } {
                return code;
            }
            return LMNK_ERR_NOT_FOUND;
        };

        // SAFETY: `ContainerView::parse` verified `entry.offset + entry.length <= total_size ==
        // byte_len`, so `bytes.add(entry.offset as usize)` stays strictly in-bounds of the
        // original allocation and preserves caller provenance.
        let payload_ptr = unsafe { bytes.add(entry.offset as usize) };
        let found_view = LmnkContainerSectionView {
            struct_size: size_of::<LmnkContainerSectionView>() as u32,
            kind: entry.kind,
            flags: entry.flags,
            offset: entry.offset,
            length: entry.length,
            payload_crc32: entry.payload_crc32,
            reserved: 0,
            payload_ptr,
            payload_len: payload.len(),
        };
        // SAFETY: Non-null, alignment, and disjointness verified above; `write_out` avoids forming
        // `&mut` over uninitialized tail members.
        match unsafe { ptr_util::write_out(view_out, found_view) } {
            Ok(()) => LMNK_OK,
            Err(code) => code,
        }
    })
}
