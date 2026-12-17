// name: substrate/interpretation/ffi/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Minimal zero-allocation, zero-external-dependency C-ABI (`0x0000_0900`) over the pure LiminiKa
//! kernel stack (`liminika-liminal` -> `liminika-kernel` -> `liminika-core`).
//!
//! Design guarantees:
//! - **13 `extern "C"` exports** covering handshake, single-path spatial kernel, three in-place
//!   fixed-capacity state banks, and `LMNK` Container v3 (`0x0000_0900`) binary containers.
//! - **Zero heap allocation** and **zero opaque handles** (caller owns all fixed-size POD storage).
//! - **Zero `void*` / `c_void`**: every pointer parameter is strongly typed.
//! - **Isolated FFI pointer shell**: all raw pointer operations are confined to
//!   `substrate/interpretation/ffi/src/ffi_ptr.rs` (`EA-03`), and every `extern "C"` export is
//!   wrapped in `std::panic::catch_unwind`.

#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![deny(missing_docs)]

use core::ffi::{CStr, c_char};
use core::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind};

use liminika_core::BoundSummary;
use liminika_kernel::{KernelState, SpaceTopology};
use liminika_liminal::{
    BoundaryPulse, CONTAINER_SIGNATURE, CONTAINER_VERSION_V09, PortObservation,
};

/// Generic `LMNK` Container v3 (`0x0000_0900`) 64B-aligned binary container FFI exports.
pub mod container;
/// Audited raw-pointer thin shell confining all pointer dereferences and slice reconstruction.
pub(crate) mod ffi_ptr;
/// Single-path spatial kernel FFI exports.
pub mod kernel;
/// In-place fixed-capacity state-bank FFI exports (`TraceBank`, `BoundBank`, `PendingMap`).
pub mod state_banks;
/// Canonical `0x0000_0900` C-ABI constants, status codes, and zero-padding POD layouts.
pub mod types;

pub use self::container::{
    lmnk_container_find_section, lmnk_container_verify, lmnk_container_write,
};
pub use self::kernel::{lmnk_kernel_state_init, lmnk_kernel_step, lmnk_topology_validate};
pub use self::state_banks::{lmnk_bound_bank_observe, lmnk_pending_map_step, lmnk_trace_bank_step};
pub use self::types::*;

const ABI_VERSION_CSTR: &CStr = c"0.9.0";

/// Wraps an FFI body returning [`LmnkStatus`] in `std::panic::catch_unwind`, converting any panic
/// into [`LMNK_ERR_PANIC_CAUGHT`] without unwinding across the `extern "C"` boundary.
#[inline]
pub(crate) fn ffi_guard<F: FnOnce() -> LmnkStatus>(f: F) -> LmnkStatus {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(status) => status,
        Err(_) => LMNK_ERR_PANIC_CAUGHT,
    }
}

/// Wraps a value-returning `extern "C"` diagnostic export in `std::panic::catch_unwind`, returning
/// `fallback` if a panic ever occurs.
#[inline]
pub(crate) fn ffi_guard_val<T, F: FnOnce() -> T>(fallback: T, f: F) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(val) => val,
        Err(_) => fallback,
    }
}

/// Evaluates SemVer compatibility between a caller-compiled packed ABI version (`caller_abi_hex`)
/// and a runtime packed ABI version (`runtime_abi_hex`):
/// - Pre-1.0 (`runtime_major == 0`): requires exact `(major, minor)` match (patch ignored).
/// - `1.0+` (`runtime_major >= 1`): requires `caller_major == runtime_major` and
///   `caller_minor <= runtime_minor` (patch ignored).
#[inline]
#[must_use]
pub const fn is_abi_version_compatible_against(caller_abi_hex: u32, runtime_abi_hex: u32) -> bool {
    let caller_major = (caller_abi_hex & LMNK_ABI_COMPAT_MASK) >> 16;
    let runtime_major = (runtime_abi_hex & LMNK_ABI_COMPAT_MASK) >> 16;
    if caller_major != runtime_major {
        return false;
    }
    let caller_minor = (caller_abi_hex >> 8) & 0xFF;
    let runtime_minor = (runtime_abi_hex >> 8) & 0xFF;
    if runtime_major == 0 {
        caller_minor == runtime_minor
    } else {
        caller_minor <= runtime_minor
    }
}

/// Evaluates SemVer compatibility of `caller_abi_hex` against this binary's compiled
/// [`LMNK_ABI_VERSION_HEX`].
///
/// # Examples
///
/// ```
/// use liminika_ffi::{LMNK_ABI_VERSION_HEX, validate_abi_version};
///
/// assert!(validate_abi_version(LMNK_ABI_VERSION_HEX));
/// assert!(!validate_abi_version(0x0000_0800));
/// ```
#[inline]
#[must_use]
pub const fn validate_abi_version(caller_abi_hex: u32) -> bool {
    is_abi_version_compatible_against(caller_abi_hex, LMNK_ABI_VERSION_HEX)
}

const fn compiled_capability_flags() -> u64 {
    let mut caps = LMNK_CAP_SWAR_BASELINE
        | LMNK_CAP_ZERO_ALLOC_CORE
        | LMNK_CAP_ZERO_FLOAT_KERNEL
        | LMNK_CAP_CONTAINER_V3_CRC32;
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

/// Returns the packed hexadecimal ABI version (`0x0000_0900`).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn lmnk_abi_version_hex() -> u32 {
    ffi_guard_val(LMNK_ABI_VERSION_HEX, || LMNK_ABI_VERSION_HEX)
}

/// Returns a static NUL-terminated UTF-8 version string (`"0.9.0"`).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn lmnk_abi_version_string() -> *const c_char {
    ffi_guard_val(ABI_VERSION_CSTR.as_ptr(), || ABI_VERSION_CSTR.as_ptr())
}

/// Returns a static NUL-terminated symbolic name for `status`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn lmnk_status_to_string(status: LmnkStatus) -> *const c_char {
    ffi_guard_val(c"LMNK_ERR_UNKNOWN".as_ptr(), || {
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
            LMNK_ERR_LOCAL_CONTAMINATION => c"LMNK_ERR_LOCAL_CONTAMINATION",
            LMNK_ERR_STRUCT_SIZE => c"LMNK_ERR_STRUCT_SIZE",
            _ => c"LMNK_ERR_UNKNOWN",
        };
        label.as_ptr()
    })
}

/// Populates a versioned [`LmnkAbiInfo`] handshake descriptor with ABI version, capability bits,
/// and exact POD byte sizes.
///
/// Caller must set `info_out->struct_size = sizeof(lmnk_abi_info_t)` (`64`) prior to calling.
/// On any error, `*info_out` is left unchanged.
///
/// # Safety
/// `info_out` must either be `NULL` (rejected with [`LMNK_ERR_NULL_POINTER`]) or point to valid,
/// 8-byte aligned writable storage for [`LmnkAbiInfo`] with `struct_size` initialized.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_abi_info(info_out: *mut LmnkAbiInfo) -> LmnkStatus {
    ffi_guard(|| {
        // SAFETY: Delegates exclusively to audited `ffi_ptr::OutSlot::from_raw_checked`, which
        // validates non-null, alignment, and leading `struct_size` before returning a write slot.
        let out_slot = match unsafe { ffi_ptr::OutSlot::from_raw_checked(info_out, true) } {
            Ok(slot) => slot,
            Err(code) => return code,
        };
        let info = LmnkAbiInfo {
            struct_size: size_of::<LmnkAbiInfo>() as u32,
            abi_version_hex: LMNK_ABI_VERSION_HEX,
            capability_flags: compiled_capability_flags(),
            container_signature: CONTAINER_SIGNATURE,
            container_version_hex: CONTAINER_VERSION_V09,
            size_port_observation: size_of::<PortObservation>() as u32,
            size_boundary_pulse: size_of::<BoundaryPulse>() as u32,
            size_space_topology: size_of::<SpaceTopology>() as u32,
            size_kernel_state: size_of::<KernelState>() as u32,
            size_trace_bank: size_of::<LmnkTraceBank>() as u32,
            size_bound_bank: size_of::<LmnkBoundBank>() as u32,
            size_pending_map: size_of::<LmnkPendingMap>() as u32,
            size_bound_summary: size_of::<BoundSummary>() as u32,
            reserved: [0; 2],
        };
        out_slot.write(info);
        LMNK_OK
    })
}

#[cfg(test)]
mod tests {
    use super::{
        LMNK_ABI_VERSION_HEX, LMNK_ERR_PANIC_CAUGHT, LMNK_OK, LmnkStatus, ffi_guard, ffi_guard_val,
        is_abi_version_compatible_against, validate_abi_version,
    };

    #[test]
    fn ffi_guard_converts_unwind_panic_into_panic_caught_status() {
        assert_eq!(ffi_guard(|| LMNK_OK), LMNK_OK);
        let status = ffi_guard(|| -> LmnkStatus {
            panic!("intentional ffi_guard unwind boundary test");
        });
        assert_eq!(status, LMNK_ERR_PANIC_CAUGHT);
        assert_eq!(
            ffi_guard_val(42u32, || -> u32 { panic!("intentional guard_val") }),
            42u32
        );
    }

    #[test]
    fn semver_abi_compatibility_is_exact_pre_1_0_and_minor_backward_compatible_post_1_0() {
        // Pre-1.0 (0.9.x): exact (major, minor) required; patch ignored.
        assert!(validate_abi_version(LMNK_ABI_VERSION_HEX));
        assert!(validate_abi_version(0x0000_0905));
        assert!(!validate_abi_version(0x0000_0800));
        assert!(!validate_abi_version(0x0000_0A00));
        assert!(!validate_abi_version(0x0001_0000));

        // 1.x (e.g., runtime 1.3.2): accepts caller 1.0.x ..= 1.3.x; rejects 1.4.0 and 0.9.0 / 2.0.0.
        let rt_1_3_2 = 0x0001_0302;
        assert!(is_abi_version_compatible_against(0x0001_0000, rt_1_3_2));
        assert!(is_abi_version_compatible_against(0x0001_0209, rt_1_3_2));
        assert!(is_abi_version_compatible_against(0x0001_03FF, rt_1_3_2));
        assert!(!is_abi_version_compatible_against(0x0001_0400, rt_1_3_2));
        assert!(!is_abi_version_compatible_against(0x0000_0900, rt_1_3_2));
        assert!(!is_abi_version_compatible_against(0x0002_0000, rt_1_3_2));
    }
}
