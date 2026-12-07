// name: crates/core/src/invariants.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single ledger of irreducible mathematical, structural, fixed-point, integrity, and container
//! framing invariants for `liminika-core` (`Lv.2`).
//!
//! Zero empirical tuning thresholds, zero floating-point constants, and zero domain-specific
//! vocabulary appear anywhere in this ledger.

#![deny(missing_docs)]

use liminika_liminal::{ATOMIC_FRAME_BYTES, MAX_PORTS};

// ===================================================================
// 1. Non-Saturating 16x64 Signed Vector Composer Scales & Widths
// ===================================================================

/// Maximum number of signed input slots composed in one batch (`MAX_PORTS = 16`).
pub const SLOT_COUNT: usize = MAX_PORTS;

/// Fixed element count per composed vector (`ATOMIC_FRAME_BYTES = 64` bytes of `i8`).
pub const VECTOR_LEN: usize = ATOMIC_FRAME_BYTES;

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

/// Full 16-slot active mask (`0xFFFF`).
pub const ALL_SLOTS_MASK: u16 = 0xFFFF;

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
// 3. Generic 64B-Aligned Binary Container Framing & Namespaces
// ===================================================================

/// Binary container magic constant (`0x4B4E4D4C` = ASCII `"LMNK"` in little-endian).
pub const CONTAINER_MAGIC: u32 = 0x4B4E_4D4C;

/// Clean-slate `v0.7` generic container format version (`0x0000_0700`).
pub const CONTAINER_VERSION_V07: u32 = 0x0000_0700;

/// Fixed byte size of [`crate::container::ContainerHeader`] (`64` bytes = 1 cache line).
pub const CONTAINER_HEADER_BYTES: usize = 64;

/// Byte span covered by `header_crc32` (`bytes 0..60` before trailing 4-byte CRC32).
pub const CONTAINER_HEADER_CRC_SPAN: usize = 60;

/// Fixed byte size of each [`crate::container::SectionEntry`] (`16` bytes = 4 entries per 64 B).
pub const SECTION_ENTRY_BYTES: usize = 16;

/// Hard alignment boundary for container headers, section tables, and payloads (`64` bytes).
pub const CONTAINER_ALIGN: usize = 64;

/// Bitmask for 64-byte alignment rounding (`CONTAINER_ALIGN - 1 = 63`).
pub const CONTAINER_ALIGN_MASK: usize = 63;

/// Maximum number of sections permitted in one container (`32`).
pub const MAX_CONTAINER_SECTIONS: u16 = 32;

/// Hard upper byte ceiling enforced fail-closed by container parsing (`64 MiB`).
pub const MAX_CONTAINER_BYTES: usize = 64 * 1024 * 1024;

/// Reserved tail bytes inside [`crate::container::ContainerHeader`] (`20` bytes).
pub const CONTAINER_RESERVED_LEN: usize = 20;

/// Container flag bit `0`: generic runtime state snapshot (`0x01`).
pub const CONTAINER_FLAG_SNAPSHOT: u32 = 1 << 0;

/// Container flag bit `1`: compiled cache container (`0x02`).
pub const CONTAINER_FLAG_COMPILED_CACHE: u32 = 1 << 1;

/// Container flag bit `2`: portable package container (`0x04`).
pub const CONTAINER_FLAG_PORTABLE_PACKAGE: u32 = 1 << 2;

/// Container flag bit `3`: immutable base data container (`0x08`).
pub const CONTAINER_FLAG_IMMUTABLE: u32 = 1 << 3;

/// Container flag bit `4`: strictly local/private differential container (`0x10`).
pub const CONTAINER_FLAG_LOCAL: u32 = 1 << 4;

/// Bitmask of all defined `CONTAINER_FLAG_*` bits (`0x1F`).
pub const CONTAINER_KNOWN_FLAGS: u32 = CONTAINER_FLAG_SNAPSHOT
    | CONTAINER_FLAG_COMPILED_CACHE
    | CONTAINER_FLAG_PORTABLE_PACKAGE
    | CONTAINER_FLAG_IMMUTABLE
    | CONTAINER_FLAG_LOCAL;

/// Strict core section namespace upper bound (`0x0000..=0x00FF`).
pub const SECTION_NS_STRICT_MAX: u16 = 0x00FF;

/// Security section namespace lower bound (`0xFF00..=0xFFFF`).
pub const SECTION_NS_SECURITY_MIN: u16 = 0xFF00;

/// Canonical `v0.7` section ID `1`: serialized `TraceBank` state.
pub const SECTION_KIND_TRACE_BANK: u16 = 1;

/// Canonical `v0.7` section ID `2`: serialized `BoundBank` state.
pub const SECTION_KIND_BOUND_BANK: u16 = 2;

/// Canonical `v0.7` section ID `3`: serialized `HorizonMap` state.
pub const SECTION_KIND_HORIZON_MAP: u16 = 3;

/// Canonical `v0.7` section ID `4`: serialized `SpaceTopology` descriptor.
pub const SECTION_KIND_TOPOLOGY: u16 = 4;

/// Canonical `v0.7` section ID `5`: serialized 16x64 signed vector bank.
pub const SECTION_KIND_VECTOR_BANK: u16 = 5;

/// Canonical `v0.7` section ID `6`: serialized `Lv.1` `KernelState` (`20` bytes LE).
pub const SECTION_KIND_KERNEL_STATE: u16 = 6;

/// Reserved security section ID `0xFF01`: cryptographic content hash.
pub const SECTION_KIND_CONTENT_HASH: u16 = 0xFF01;

/// Reserved security section ID `0xFF02`: detached container signature.
pub const SECTION_KIND_SIGNATURE: u16 = 0xFF02;

/// Reserved security section ID `0xFF03`: cryptographic BLAKE3 content hash (`32` bytes).
pub const SECTION_KIND_BLAKE3_DIGEST: u16 = 0xFF03;

/// Byte width of a little-endian `u16` (`2`).
pub const U16_BYTES: usize = 2;

/// Byte width of a little-endian `u32` (`4`).
pub const U32_BYTES: usize = 4;

/// Byte width of a little-endian `u64` (`8`).
pub const U64_BYTES: usize = 8;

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

/// Container error code `2`: invalid magic, alignment, span, or CRC32 corruption.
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
