// name: substrate/interpretation/ffi/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Minimal zero-allocation, zero-external-dependency C-ABI (`0x0000_0A00`) over the pure LiminiKa
//! kernel stack (`liminika-liminal` -> `liminika-kernel` -> `liminika-core`).
//!
//! Design guarantees:
//! - **18 `extern "C"` exports** covering handshake, single-path spatial kernel + topology
//!   finalization + minimal public default evaluation, 64-byte universal `LacunaRuleTable` /
//!   `RejectFilter` frame evaluation + strict width-4 zone-typed `Shadow` selection, two in-place
//!   fixed-capacity state banks, and `LMNK` (`0x0000_0A00`) binary container I/O.
//! - **Zero heap allocation**, **zero opaque handles**, **100% reentrant / thread-safe** (zero
//!   global mutable state), and **natural alignment (`<= 8 B`) across all 36 PODs** (with all 13
//!   versioned PODs unified to `size % 8 == 0`, `align_of::<u64>()`, and an 8-byte `reserved_tail`).
//! - **Zero `void*` / `c_void`**: every pointer parameter is strongly typed.
//! - **Bidirectional Prefix-Compat**: all `struct_size`-prefixed PODs safely support both smaller
//!   and larger `caller_size` prefixes under Strict Provenance Miri (`0 UB`) and zero-exception
//!   Error Atomicity.
//! - **Isolated FFI pointer shell**: all raw pointer operations are confined to
//!   `substrate/interpretation/ffi/src/ffi_ptr.rs` (`EA-03`, `3` shell `unsafe` blocks), and every
//!   `extern "C"` export is wrapped in `std::panic::catch_unwind`.

#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![deny(missing_docs)]

use core::ffi::{CStr, c_char};
use core::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind};

use liminika_core::BoundSummary;
use liminika_kernel::{KernelState, SpaceTopology};
use liminika_liminal::{CONTAINER_FORMAT_VERSION, CONTAINER_SIGNATURE, PortObservation};

/// Generic `LMNK` (`0x0000_0A00`) 64B-aligned binary container FFI exports.
pub mod container;
/// Audited raw-pointer thin shell confining all pointer dereferences and Prefix-Compat byte copies.
pub(crate) mod ffi_ptr;
/// Single-path spatial kernel and public-default FFI exports.
pub mod kernel;
/// Universal 64-byte `LacunaRuleTable` & `RejectFilter` FFI exports.
pub mod lacuna_table;
/// Strict width-4 zone-typed `Shadow` selector FFI export.
pub mod shadow;
/// In-place fixed-capacity state-bank FFI exports (`TraceBank`, `BoundBank`).
pub mod state_banks;
/// Canonical `0x0000_0A00` C-ABI constants, status codes, and natural-aligned zero-padding PODs.
pub mod types;

pub use self::container::{
    lmnk_container_find_section, lmnk_container_verify, lmnk_container_write,
};
pub use self::kernel::{
    lmnk_eval_public_default, lmnk_kernel_state_init, lmnk_kernel_step, lmnk_topology_finalize,
    lmnk_topology_validate,
};
pub use self::lacuna_table::{
    lmnk_lacuna_table_apply_reject, lmnk_lacuna_table_eval, lmnk_lacuna_table_validate,
};
pub use self::shadow::lmnk_shadow_select_best;
pub use self::state_banks::{lmnk_bound_bank_observe, lmnk_trace_bank_step};
pub use self::types::*;

const ABI_VERSION_CSTR: &CStr = c"0.10.0";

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

/// Evaluates SemVer compatibility between a runtime packed ABI version (`runtime_abi_hex`) and a
/// caller-compiled packed ABI version (`caller_abi_hex`), matching the C helper
/// `lmnk_abi_is_compatible(runtime_hex, caller_hex)` parameter order 1:1:
/// - Pre-1.0 (`runtime_major == 0`): requires exact `(major, minor)` match (patch ignored).
/// - `1.0+` (`runtime_major >= 1`): requires `caller_major == runtime_major` and
///   `caller_minor <= runtime_minor` (patch ignored).
#[inline]
#[must_use]
pub const fn is_abi_version_compatible_against(runtime_abi_hex: u32, caller_abi_hex: u32) -> bool {
    let runtime_major = (runtime_abi_hex & LMNK_ABI_COMPAT_MASK) >> 16;
    let caller_major = (caller_abi_hex & LMNK_ABI_COMPAT_MASK) >> 16;
    if caller_major != runtime_major {
        return false;
    }
    let runtime_minor = (runtime_abi_hex >> 8) & 0xFF;
    let caller_minor = (caller_abi_hex >> 8) & 0xFF;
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
/// assert!(!validate_abi_version(0x0000_0900));
/// ```
#[inline]
#[must_use]
pub const fn validate_abi_version(caller_abi_hex: u32) -> bool {
    is_abi_version_compatible_against(LMNK_ABI_VERSION_HEX, caller_abi_hex)
}

const fn compiled_capability_flags() -> u64 {
    let mut caps = LMNK_CAP_SWAR_BASELINE
        | LMNK_CAP_ZERO_ALLOC_CORE
        | LMNK_CAP_ZERO_FLOAT_KERNEL
        | LMNK_CAP_CONTAINER_CRC32
        | LMNK_CAP_LACUNA_TABLE_64B
        | LMNK_CAP_SHADOW_SELECT;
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

/// Returns the packed hexadecimal ABI version (`0x0000_0A00`).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn lmnk_abi_version_hex() -> u32 {
    ffi_guard_val(LMNK_ABI_VERSION_HEX, || LMNK_ABI_VERSION_HEX)
}

/// Returns a static NUL-terminated UTF-8 version string (`"0.10.0"`).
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
            LMNK_ERR_POINTER_OVERLAP => c"LMNK_ERR_POINTER_OVERLAP",
            LMNK_ERR_NULL_POINTER => c"LMNK_ERR_NULL_POINTER",
            LMNK_ERR_INVALID_STATE => c"LMNK_ERR_INVALID_STATE",
            LMNK_ERR_VERSION_MISMATCH => c"LMNK_ERR_VERSION_MISMATCH",
            LMNK_ERR_ALIGNMENT => c"LMNK_ERR_ALIGNMENT",
            LMNK_ERR_CAPACITY_EXHAUSTED => c"LMNK_ERR_CAPACITY_EXHAUSTED",
            LMNK_ERR_NOT_FOUND => c"LMNK_ERR_NOT_FOUND",
            LMNK_ERR_POLICY_INVALID => c"LMNK_ERR_POLICY_INVALID",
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
/// and exact POD byte sizes (supports bidirectional Prefix-Compat).
///
/// Caller must set `info_out->struct_size = sizeof(lmnk_abi_info_t)` (`64`) prior to calling.
/// On any error, `*info_out` is left unchanged.
///
/// # Safety
/// `info_out` must either be `NULL` (rejected with [`LMNK_ERR_NULL_POINTER`]) or point to valid,
/// 8-byte aligned writable storage for `info_out->struct_size` bytes with `struct_size`
/// initialized.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lmnk_abi_info(info_out: *mut LmnkAbiInfo) -> LmnkStatus {
    ffi_guard(|| {
        if let Err(code) = ffi_ptr::check_non_null(info_out) {
            return code;
        }
        if let Err(code) = ffi_ptr::check_aligned(info_out) {
            return code;
        }
        // SAFETY: Non-null and alignment verified above; delegates strictly to audited
        // `ffi_ptr::*` helpers verifying Prefix-Compat `struct_size` bounds before writing.
        let out_slot = match unsafe {
            (|| -> Result<_, LmnkStatus> {
                let head = ffi_ptr::read_slice_bounded(
                    ffi_ptr::prefix_mut_head_u32_ptr(info_out),
                    1,
                    ffi_ptr::PREFIX_HEAD_BYTES,
                    LMNK_ERR_STRUCT_SIZE,
                    &[],
                )?;
                let caller_size = ffi_ptr::validate_prefix_head::<LmnkAbiInfo>(
                    ffi_ptr::mut_ptr_addr(info_out),
                    head,
                )?;
                let raw = ffi_ptr::raw_mut_uninit_bytes(
                    ffi_ptr::out_bytes_ptr(info_out),
                    caller_size,
                    ffi_ptr::max_prefix_size::<LmnkAbiInfo>(),
                    &[],
                )?;
                Ok(ffi_ptr::out_slot_versioned(raw))
            })()
        } {
            Ok(slot) => slot,
            Err(code) => return code,
        };
        let info = LmnkAbiInfo {
            struct_size: size_of::<LmnkAbiInfo>() as u32,
            abi_version_hex: LMNK_ABI_VERSION_HEX,
            capability_flags: compiled_capability_flags(),
            container_signature: CONTAINER_SIGNATURE,
            container_version_hex: CONTAINER_FORMAT_VERSION,
            size_port_observation: size_of::<PortObservation>() as u32,
            size_boundary_pulse: size_of::<LmnkBoundaryPulse>() as u32,
            size_space_topology: size_of::<SpaceTopology>() as u32,
            size_kernel_state: size_of::<KernelState>() as u32,
            size_trace_bank: size_of::<LmnkTraceBank>() as u32,
            size_bound_bank: size_of::<LmnkBoundBank>() as u32,
            size_rule_table: size_of::<LmnkLacunaRuleTable>() as u32,
            size_bound_summary: size_of::<BoundSummary>() as u32,
            reserved_tail: 0,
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
        // Pre-1.0 (0.10.x): exact (major, minor) required; patch ignored.
        assert!(validate_abi_version(LMNK_ABI_VERSION_HEX));
        assert!(validate_abi_version(0x0000_0A05));
        assert!(!validate_abi_version(0x0000_0900));
        assert!(!validate_abi_version(0x0000_0B00));
        assert!(!validate_abi_version(0x0001_0000));

        // 1.x asymmetric check matching C `lmnk_abi_is_compatible(runtime_hex, caller_hex)`:
        // runtime 1.1 accepts caller 1.0, whereas runtime 1.0 rejects caller 1.1; major 2 vs 1 fails.
        assert!(is_abi_version_compatible_against(0x0001_0100, 0x0001_0000));
        assert!(!is_abi_version_compatible_against(0x0001_0000, 0x0001_0100));
        assert!(!is_abi_version_compatible_against(0x0002_0000, 0x0001_0000));
        assert!(!is_abi_version_compatible_against(0x0001_0000, 0x0002_0000));

        // 1.x (e.g., runtime 1.3.2): accepts caller 1.0.x ..= 1.3.x; rejects 1.4.0 and 0.10.0 / 2.0.0.
        let rt_1_3_2 = 0x0001_0302;
        assert!(is_abi_version_compatible_against(rt_1_3_2, 0x0001_0000));
        assert!(is_abi_version_compatible_against(rt_1_3_2, 0x0001_0209));
        assert!(is_abi_version_compatible_against(rt_1_3_2, 0x0001_03FF));
        assert!(!is_abi_version_compatible_against(rt_1_3_2, 0x0001_0400));
        assert!(!is_abi_version_compatible_against(rt_1_3_2, 0x0000_0A00));
        assert!(!is_abi_version_compatible_against(rt_1_3_2, 0x0002_0000));
    }
}
