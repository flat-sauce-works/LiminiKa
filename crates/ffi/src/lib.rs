// name: crates/ffi/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Minimal zero-allocation, zero-external-dependency C-ABI (`0x0000_0800`) over the pure LiminiKa
//! kernel stack (`liminika-liminal` -> `liminika-kernel` -> `liminika-core`).
//!
//! Design guarantees:
//! - **14 `extern "C"` exports** covering handshake, single-path spatial kernel, 16x64 signed
//!   vector composition, three in-place fixed-capacity state banks, and `LMNK` `0x0000_0700` binary
//!   containers.
//! - **Zero heap allocation** and **zero opaque handles** (caller owns all fixed-size POD storage).
//! - **Zero `void*` / `c_void`**: every pointer parameter is strongly typed.
//! - **Isolated FFI boundary**: `crates/ffi` is the sole workspace crate permitted minimal audited
//!   `unsafe` strictly for raw pointer checks (`is_null` + `is_aligned`) and `#[unsafe(no_mangle)]`
//!   exports, wrapped in `std::panic::catch_unwind`.

#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![deny(missing_docs)]

use core::ffi::{CStr, c_char};
use core::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind};

use liminika_core::ComposedVector64;
use liminika_kernel::{KernelState, SpaceTopology};
use liminika_liminal::{
    BoundaryPulse, CONTAINER_SIGNATURE, CONTAINER_VERSION_V07, PortObservation,
};

/// 16-slot x 64-element signed vector composer FFI export.
pub mod compose;
/// Generic `LMNK` `0x0000_0700` 64B-aligned binary container FFI exports.
pub mod container;
/// Single-path spatial kernel FFI exports.
pub mod kernel;
/// In-place fixed-capacity state-bank FFI exports (`TraceBank`, `BoundBank`, `HorizonMap`).
pub mod state_banks;
/// Canonical `0x0000_0800` C-ABI constants, status codes, and zero-padding POD layouts.
pub mod types;

pub use self::compose::lmnk_compose_signed_slots_16x64;
pub use self::container::{
    lmnk_container_find_section, lmnk_container_verify, lmnk_container_write,
};
pub use self::kernel::{lmnk_kernel_state_init, lmnk_kernel_step, lmnk_topology_validate};
pub use self::state_banks::{lmnk_bound_bank_observe, lmnk_horizon_map_step, lmnk_trace_bank_step};
pub use self::types::*;

const ABI_VERSION_CSTR: &CStr = c"0.8.0";

/// Wraps an FFI body in `std::panic::catch_unwind`, converting any panic into
/// [`LMNK_ERR_PANIC_CAUGHT`] without unwinding across the `extern "C"` boundary.
#[inline]
pub(crate) fn ffi_guard<F: FnOnce() -> LmnkStatus>(f: F) -> LmnkStatus {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(status) => status,
        Err(_) => LMNK_ERR_PANIC_CAUGHT,
    }
}

/// Validates that a versioned parameter or report struct carries the exact expected `struct_size`.
#[inline]
pub(crate) fn validate_struct_size<T>(actual: u32) -> Result<(), LmnkStatus> {
    if (actual as usize) == size_of::<T>() {
        Ok(())
    } else {
        Err(LMNK_ERR_STRUCT_SIZE)
    }
}

/// Audited raw-pointer validation helpers using strict-provenance `pointer::is_aligned()`.
pub(crate) mod ptr_util {
    use core::mem::size_of;

    use crate::types::{
        LMNK_ERR_ALIGNMENT, LMNK_ERR_INVALID_ARGUMENT, LMNK_ERR_NULL_POINTER, LmnkStatus,
    };

    /// Checks that `ptr` is non-null and properly aligned for `T` without forming a reference.
    #[inline]
    pub(crate) fn check_ptr_align<T>(ptr: *const T) -> Result<(), LmnkStatus> {
        if ptr.is_null() {
            return Err(LMNK_ERR_NULL_POINTER);
        }
        if !ptr.is_aligned() {
            return Err(LMNK_ERR_ALIGNMENT);
        }
        Ok(())
    }

    /// Returns `true` when byte ranges `[a_addr, a_addr + a_bytes)` and
    /// `[b_addr, b_addr + b_bytes)` overlap or overflow `usize`.
    #[inline]
    pub(crate) fn ranges_overlap(
        a_addr: usize,
        a_bytes: usize,
        b_addr: usize,
        b_bytes: usize,
    ) -> bool {
        if a_bytes == 0 || b_bytes == 0 {
            return false;
        }
        let (Some(a_end), Some(b_end)) = (a_addr.checked_add(a_bytes), b_addr.checked_add(b_bytes))
        else {
            return true;
        };
        a_addr < b_end && b_addr < a_end
    }

    /// Validates non-null and alignment on `ptr` before returning a shared reference.
    ///
    /// # Safety
    /// When `ptr` is non-null and properly aligned, caller must ensure it points to an
    /// initialized `T` that remains valid and unaliased for reads during `'a`.
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn read_ref<'a, T>(ptr: *const T) -> Result<&'a T, LmnkStatus> {
        if ptr.is_null() {
            return Err(LMNK_ERR_NULL_POINTER);
        }
        if !ptr.is_aligned() {
            return Err(LMNK_ERR_ALIGNMENT);
        }
        // SAFETY: Non-null and alignment were checked above; caller guarantees valid initialized
        // storage for `'a`.
        Ok(unsafe { &*ptr })
    }

    /// Validates non-null and alignment on `ptr` before returning an exclusive reference.
    ///
    /// # Safety
    /// When `ptr` is non-null and properly aligned, caller must ensure it points to an
    /// initialized `T` with exclusive access for `'a`.
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn read_mut<'a, T>(ptr: *mut T) -> Result<&'a mut T, LmnkStatus> {
        if ptr.is_null() {
            return Err(LMNK_ERR_NULL_POINTER);
        }
        if !ptr.is_aligned() {
            return Err(LMNK_ERR_ALIGNMENT);
        }
        // SAFETY: Non-null and alignment were checked above; caller guarantees valid exclusive
        // storage for `'a`.
        Ok(unsafe { &mut *ptr })
    }

    /// Validates non-null, alignment, and `isize::MAX` byte ceiling before forming an immutable
    /// slice.
    ///
    /// # Safety
    /// When `ptr` is non-null and aligned, caller must ensure `len` initialized `T` elements are
    /// readable at `ptr` for `'a`.
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn read_slice<'a, T>(
        ptr: *const T,
        len: usize,
    ) -> Result<&'a [T], LmnkStatus> {
        if ptr.is_null() {
            return Err(LMNK_ERR_NULL_POINTER);
        }
        if !ptr.is_aligned() {
            return Err(LMNK_ERR_ALIGNMENT);
        }
        let elem_size = size_of::<T>().max(1);
        if len > (isize::MAX as usize) / elem_size {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }
        // SAFETY: Non-null, alignment, and byte-length bounds were checked above; caller
        // guarantees `len` readable initialized elements for `'a`.
        Ok(unsafe { core::slice::from_raw_parts(ptr, len) })
    }

    /// Validates non-null and alignment on `ptr` and reads ONLY the leading `struct_size: u32`
    /// member at offset `0` without forming `&T`/`&mut T` over potentially undersized or
    /// uninitialized tail bytes.
    ///
    /// # Safety
    /// When `ptr` is non-null and aligned for `T`, `T` must be `#[repr(C)]` with a leading
    /// `struct_size: u32` member at offset `0` that the caller has initialized.
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn read_leading_struct_size<T>(ptr: *const T) -> Result<u32, LmnkStatus> {
        check_ptr_align(ptr)?;
        debug_assert!(size_of::<T>() >= size_of::<u32>());
        debug_assert!(core::mem::align_of::<T>() >= core::mem::align_of::<u32>());
        // SAFETY: Non-null and alignment for `T` (with `struct_size: u32` at offset 0) were
        // verified above; caller guarantees the leading `u32` is initialized.
        Ok(unsafe { ptr.cast::<u32>().read() })
    }

    /// Validates non-null and alignment on `ptr` and writes `val` directly via `ptr::write`
    /// without forming `&mut T` over potentially uninitialized output memory.
    ///
    /// # Safety
    /// When `ptr` is non-null and aligned, caller must ensure exclusive writable storage for
    /// `size_of::<T>()` bytes at `ptr`.
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn write_out<T>(ptr: *mut T, val: T) -> Result<(), LmnkStatus> {
        check_ptr_align(ptr)?;
        // SAFETY: Non-null and alignment were verified above; caller guarantees exclusive writable
        // storage at `ptr`. `ptr::write` does not read prior bytes.
        unsafe { ptr.write(val) };
        Ok(())
    }

    /// Validates non-null, alignment, and `isize::MAX` byte ceiling, zero-initializes `len` bytes
    /// at `ptr`, and returns an exclusive byte slice over those `len` initialized bytes.
    ///
    /// # Safety
    /// When `ptr` is non-null and aligned, caller must ensure `len` writable bytes are exclusively
    /// accessible at `ptr` for `'a`.
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn zero_and_slice_mut<'a>(
        ptr: *mut u8,
        len: usize,
    ) -> Result<&'a mut [u8], LmnkStatus> {
        check_ptr_align(ptr)?;
        if len > (isize::MAX as usize) {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }
        // SAFETY: Non-null, alignment, and `isize::MAX` bounds were verified above; caller
        // guarantees `len` exclusively writable bytes at `ptr`. Zeroing first guarantees every
        // byte in the resulting `&mut [u8]` is initialized.
        unsafe {
            ptr.write_bytes(0, len);
            Ok(core::slice::from_raw_parts_mut(ptr, len))
        }
    }
}

const fn compiled_capability_flags() -> u64 {
    let mut caps = LMNK_CAP_SWAR_BASELINE
        | LMNK_CAP_ZERO_ALLOC_CORE
        | LMNK_CAP_ZERO_FLOAT_KERNEL
        | LMNK_CAP_CONTAINER_V07_BLAKE3;
    if cfg!(target_feature = "avx2") {
        caps |= LMNK_CAP_SIMD_AVX2;
    }
    if cfg!(target_feature = "neon") {
        caps |= LMNK_CAP_SIMD_NEON;
    }
    if cfg!(target_feature = "simd128") {
        caps |= LMNK_CAP_SIMD_WASM128;
    }
    caps
}

// ===================================================================
// Category 1: Version Handshake & Diagnostics (4 exports)
// ===================================================================

/// Returns the packed hexadecimal ABI version (`0x0000_0800`).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn lmnk_abi_version_hex() -> u32 {
    LMNK_ABI_VERSION_HEX
}

/// Returns a static NUL-terminated UTF-8 version string (`"0.8.0"`).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn lmnk_abi_version_string() -> *const c_char {
    ABI_VERSION_CSTR.as_ptr()
}

/// Returns a static NUL-terminated symbolic name for `status`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn lmnk_status_to_string(status: LmnkStatus) -> *const c_char {
    let label: &'static CStr = match status {
        LMNK_OK => c"LMNK_OK",
        LMNK_ERR_INVALID_ARGUMENT => c"LMNK_ERR_INVALID_ARGUMENT",
        LMNK_ERR_BUFFER_TOO_SMALL => c"LMNK_ERR_BUFFER_TOO_SMALL",
        LMNK_ERR_PANIC_CAUGHT => c"LMNK_ERR_PANIC_CAUGHT",
        LMNK_ERR_NULL_POINTER => c"LMNK_ERR_NULL_POINTER",
        LMNK_ERR_INVALID_STATE => c"LMNK_ERR_INVALID_STATE",
        LMNK_ERR_VERSION_MISMATCH => c"LMNK_ERR_VERSION_MISMATCH",
        LMNK_ERR_ALIGNMENT => c"LMNK_ERR_ALIGNMENT",
        LMNK_ERR_CAPACITY_EXHAUSTED => c"LMNK_ERR_CAPACITY_EXHAUSTED",
        LMNK_ERR_NOT_FOUND => c"LMNK_ERR_NOT_FOUND",
        LMNK_ERR_CONTAINER_CORRUPTED => c"LMNK_ERR_CONTAINER_CORRUPTED",
        LMNK_ERR_TOPOLOGY_INVALID => c"LMNK_ERR_TOPOLOGY_INVALID",
        LMNK_ERR_EGRESS_BLOCKED => c"LMNK_ERR_EGRESS_BLOCKED",
        LMNK_ERR_LOCAL_CONTAMINATION => c"LMNK_ERR_LOCAL_CONTAMINATION",
        LMNK_ERR_STRUCT_SIZE => c"LMNK_ERR_STRUCT_SIZE",
        _ => c"LMNK_ERR_UNKNOWN",
    };
    label.as_ptr()
}

/// Populates a versioned [`LmnkAbiInfo`] handshake descriptor with ABI version, capability bits,
/// and exact POD byte sizes.
///
/// Caller must set `info_out->struct_size = sizeof(lmnk_abi_info_t)` (`64`) prior to calling.
///
/// # Safety
/// `info_out` must either be `NULL` (rejected with [`LMNK_ERR_NULL_POINTER`]) or point to valid,
/// 8-byte aligned writable storage for [`LmnkAbiInfo`] with `struct_size` initialized.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_abi_info(info_out: *mut LmnkAbiInfo) -> LmnkStatus {
    ffi_guard(|| {
        // SAFETY: `read_leading_struct_size` checks non-null and alignment and reads only the
        // leading `struct_size` member initialized by caller.
        let actual_size = match unsafe { ptr_util::read_leading_struct_size(info_out) } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if let Err(code) = validate_struct_size::<LmnkAbiInfo>(actual_size) {
            return code;
        }
        let info = LmnkAbiInfo {
            struct_size: size_of::<LmnkAbiInfo>() as u32,
            abi_version_hex: LMNK_ABI_VERSION_HEX,
            capability_flags: compiled_capability_flags(),
            container_magic: CONTAINER_SIGNATURE,
            container_version_hex: CONTAINER_VERSION_V07,
            size_port_observation: size_of::<PortObservation>() as u32,
            size_boundary_pulse: size_of::<BoundaryPulse>() as u32,
            size_space_topology: size_of::<SpaceTopology>() as u32,
            size_kernel_state: size_of::<KernelState>() as u32,
            size_composed_vector64: size_of::<ComposedVector64>() as u32,
            size_trace_bank: size_of::<LmnkTraceBank>() as u32,
            size_bound_bank: size_of::<LmnkBoundBank>() as u32,
            size_horizon_map: size_of::<LmnkHorizonMap>() as u32,
            reserved: [0; 2],
        };
        // SAFETY: Non-null and alignment validated above; caller guarantees exclusive writable
        // storage for `LmnkAbiInfo`.
        match unsafe { ptr_util::write_out(info_out, info) } {
            Ok(()) => LMNK_OK,
            Err(code) => code,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{LMNK_ERR_PANIC_CAUGHT, LMNK_OK, LmnkStatus, ffi_guard};

    #[test]
    fn ffi_guard_converts_unwind_panic_into_panic_caught_status() {
        assert_eq!(ffi_guard(|| LMNK_OK), LMNK_OK);
        let status = ffi_guard(|| -> LmnkStatus {
            panic!("intentional ffi_guard unwind boundary test");
        });
        assert_eq!(status, LMNK_ERR_PANIC_CAUGHT);
    }
}
