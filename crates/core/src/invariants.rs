// name: crates/core/src/invariants.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single ledger of irreducible mathematical, structural, fixed-point, integrity, and container
//! framing invariants for `liminika-core` (`Lv.2`).
//!
//! Zero empirical tuning thresholds, zero floating-point constants, and zero domain-specific
//! vocabulary appear anywhere in this ledger.

#![deny(missing_docs)]

use liminika_liminal::{ATOMIC_FRAME_BYTES, FULL_CHANNEL_MASK, MAX_PORTS};
pub use liminika_liminal::{
    CONTAINER_ALIGN, CONTAINER_ALIGN_MASK, CONTAINER_FLAG_COMPILED_CACHE, CONTAINER_FLAG_IMMUTABLE,
    CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE, CONTAINER_FLAG_SNAPSHOT,
    CONTAINER_HEADER_BYTES, CONTAINER_HEADER_CRC_SPAN, CONTAINER_KNOWN_FLAGS,
    CONTAINER_RESERVED_LEN, CONTAINER_SIGNATURE, CONTAINER_SIGNATURE_BYTES, CONTAINER_VERSION_V07,
    MAX_CONTAINER_BYTES, MAX_CONTAINER_SECTIONS, SECTION_ENTRY_BYTES, SECTION_KIND_BLAKE3_DIGEST,
    SECTION_KIND_BOUND_BANK, SECTION_KIND_CONTENT_HASH, SECTION_KIND_HORIZON_MAP,
    SECTION_KIND_KERNEL_STATE, SECTION_KIND_SIGNATURE, SECTION_KIND_TOPOLOGY,
    SECTION_KIND_TRACE_BANK, SECTION_KIND_VECTOR_BANK, SECTION_NS_SECURITY_MIN,
    SECTION_NS_STRICT_MAX, U16_BYTES, U32_BYTES, U64_BYTES, VECTOR_LEN,
};

// ===================================================================
// 1. Non-Saturating 16x64 Signed Vector Composer Scales & Widths
// ===================================================================

/// Maximum number of signed input slots composed in one batch (`MAX_PORTS = 16`).
pub const SLOT_COUNT: usize = MAX_PORTS;

/// Symmetric signed Q0.7 lower bound (`-127`, excluding asymmetric `i8::MIN = -128`).
pub const Q7_SIGNED_MIN_I8: i8 = -127;

/// Symmetric signed Q0.7 lower bound widened to `i32` (`-127`).
pub const Q7_SIGNED_MIN_I32: i32 = -127;

/// Symmetric signed Q0.7 upper bound widened to `i32` (`127`).
pub const Q7_SIGNED_MAX_I32: i32 = 127;

/// Symmetric sub-LSB signed Q0.15 upper bound (`127 * 256 = 32512`).
pub const Q15_SIGNED_MAX_I32: i32 = 32_512;

/// Symmetric sub-LSB signed Q0.15 lower bound (`-127 * 256 = -32512`).
pub const Q15_SIGNED_MIN_I32: i32 = -32_512;

/// Fractional bit width of the intermediate Q22 reciprocal multiplier (`22`).
pub const Q22_SHIFT: i32 = 22;

/// Half-ULP symmetric rounding bias for Q22 -> Q0.7 extraction (`1 << 21`).
pub const Q22_ROUND_HALF: i32 = 1 << 21;

/// Right shift converting Q22 product into sub-LSB Q0.15 (`22 - 8 = 14`).
pub const Q14_SHIFT: i32 = 14;

/// Half-ULP symmetric rounding bias for Q22 -> Q0.15 extraction (`1 << 13`).
pub const Q14_ROUND_HALF: i32 = 1 << 13;

/// Numerator shift inside restoring binary division (`2^15 = 32768`, yielding Q22 with `/ 128`).
pub const RESTORING_DIV_NUM_SHIFT: u32 = 15;

/// Exact bit-iteration count of branchless restoring division (`128 * 2^15 + 2040 < 2^23`).
pub const RESTORING_DIV_BITS: u32 = 23;

/// Arithmetic right shift extracting the all-ones/all-zeros sign mask of an `i32` (`31`).
pub const I32_SIGN_SHIFT: i32 = 31;

/// Full 16-slot active mask (`FULL_CHANNEL_MASK = 0xFFFF`).
pub const ALL_SLOTS_MASK: u16 = FULL_CHANNEL_MASK;

// ===================================================================
// 2. IEEE 802.3 CRC32 Integrity Constants (Strictly Integrity-Only)
// ===================================================================

/// Standard reflected IEEE 802.3 CRC32 generator polynomial (`0xEDB8_8320`).
pub const CRC32_POLY_REFLECTED: u32 = 0xEDB8_8320;

/// Number of parallel Slice-by-16 tables (`16` bytes folded per step = 16 KB LUT).
pub const CRC32_SLICE_COUNT: usize = 16;

/// Number of entries per byte-indexed CRC32 lookup table (`2^8 = 256`).
pub const CRC32_TABLE_LEN: usize = 256;

/// Bit width of one byte in CRC32 byte-folding shifts (`8`).
pub const CRC32_BYTE_BITS: u32 = 8;

/// Bit shift for byte 1 inside a 32-bit word (`8`).
pub const BYTE_SHIFT_1: u32 = 8;

/// Bit shift for byte 2 inside a 32-bit word (`16`).
pub const BYTE_SHIFT_2: u32 = 16;

/// Bit shift for byte 3 inside a 32-bit word (`24`).
pub const BYTE_SHIFT_3: u32 = 24;

/// Bitmask extracting a single byte (`0xFF`).
pub const BYTE_MASK_U32: u32 = 0xFF;

/// Number of bytes folded in a single Slice-by-16 step (`16`).
pub const CRC32_STEP_16: usize = 16;

/// Number of bytes folded in a single Slice-by-4 step (`4`).
pub const CRC32_STEP_4: usize = 4;

/// Slice index offsets inside a 16-byte Slice-by-16 chunk (reverse order `15..=0`).
pub const CRC32_SLICE16_IDX: [usize; CRC32_SLICE_COUNT] =
    [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];

/// Slice index offsets inside a 4-byte Slice-by-4 chunk (`3, 2, 1, 0`).
pub const CRC32_SLICE4_IDX: [usize; CRC32_STEP_4] = [3, 2, 1, 0];

// ===================================================================
// 3. Generic 64B-Aligned Binary Container Framing & Offsets
// ===================================================================

/// Backward-compatible alias for [`CONTAINER_SIGNATURE`] (`0x4B4E_4D4C` = ASCII `"LMNK"` LE).
pub const CONTAINER_MAGIC: u32 = CONTAINER_SIGNATURE;

/// Header byte offset of `version` (`4`).
pub const HDR_OFF_VERSION: usize = 4;

/// Header byte offset of `topology_crc32` (`8`).
pub const HDR_OFF_TOPOLOGY_CRC32: usize = 8;

/// Header byte offset of `container_flags` (`12`).
pub const HDR_OFF_FLAGS: usize = 12;

/// Header byte offset of `total_size` (`16`).
pub const HDR_OFF_TOTAL_SIZE: usize = 16;

/// Header byte offset of `timestamp_epoch_sec` (`24`).
pub const HDR_OFF_TIMESTAMP: usize = 24;

/// Header byte offset of `section_table_offset` (`32`).
pub const HDR_OFF_TABLE_OFFSET: usize = 32;

/// Header byte offset of `section_count` (`36`).
pub const HDR_OFF_SECTION_COUNT: usize = 36;

/// Header byte offset of `header_size` (`38`).
pub const HDR_OFF_HEADER_SIZE: usize = 38;

/// Header byte offset of `reserved_future` (`40`).
pub const HDR_OFF_RESERVED: usize = 40;

/// Header byte offset of `header_crc32` (`60`).
pub const HDR_OFF_HEADER_CRC32: usize = 60;

/// Section entry byte offset of `flags` (`2`).
pub const SEC_OFF_FLAGS: usize = 2;

/// Section entry byte offset of `offset` (`4`).
pub const SEC_OFF_OFFSET: usize = 4;

/// Section entry byte offset of `length` (`8`).
pub const SEC_OFF_LENGTH: usize = 8;

/// Section entry byte offset of `payload_crc32` (`12`).
pub const SEC_OFF_CRC32: usize = 12;

/// Container error code `1`: destination or input buffer too small.
pub const CONTAINER_ERR_BUFFER_TOO_SMALL: u8 = 1;

/// Container error code `2`: invalid format signature, alignment, span, or CRC32 corruption.
pub const CONTAINER_ERR_CORRUPTED: u8 = 2;

/// Container error code `3`: unsupported container format version.
pub const CONTAINER_ERR_VERSION_MISMATCH: u8 = 3;

/// Container error code `4`: invalid flags, empty payload, duplicate kind, or bad namespace.
pub const CONTAINER_ERR_INVALID_ARGUMENT: u8 = 4;

/// Container error code `5`: `CONTAINER_FLAG_LOCAL` contaminated a portable package container.
pub const CONTAINER_ERR_LOCAL_CONTAMINATION: u8 = 5;

// ===================================================================
// 4. Fixed-Capacity Bank Flags & Compile-Time POD Byte Sizes
// ===================================================================

/// Trace slot flag bit `0`: slot is occupied by a live or pinned entry (`0x01`).
pub const TRACE_SLOT_FLAG_OCCUPIED: u8 = 1 << 0;

/// Bitmask of all defined `TRACE_SLOT_FLAG_*` bits (`0x01`).
pub const TRACE_SLOT_KNOWN_FLAGS: u8 = TRACE_SLOT_FLAG_OCCUPIED;

/// Reserved tail byte count inside 8-byte `BoundSummary` (`3` bytes).
pub const BOUND_SUMMARY_RESERVED_LEN: usize = 3;

/// Exact byte size of `Aligned64<u8>` (`ATOMIC_FRAME_BYTES = 64` bytes).
pub const POD_SIZE_ALIGNED64: usize = ATOMIC_FRAME_BYTES;

/// Exact byte size of `ComposedVector64` (`192` bytes, `align(64)`).
pub const POD_SIZE_COMPOSED_VECTOR64: usize = 192;

/// Exact byte size of `TraceSlot` (`16` bytes, `align(4)`).
pub const POD_SIZE_TRACE_SLOT: usize = 16;

/// Exact byte size of `BoundSummary` (`8` bytes, `align(1)`).
pub const POD_SIZE_BOUND_SUMMARY: usize = 8;

/// Exact byte size of `RetentionVessel` (`8` bytes, `align(4)`).
pub const POD_SIZE_RETENTION_VESSEL: usize = 8;

/// Exact byte size of `HorizonEntry` (`28` bytes, `align(4)`).
pub const POD_SIZE_HORIZON_ENTRY: usize = 28;
