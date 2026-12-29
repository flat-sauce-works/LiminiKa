// name: substrate/abstraction/core/src/invariants.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single ledger of irreducible mathematical, structural, fixed-point, integrity, and container
//! framing invariants for `liminika-core` (`Lv.2`).
//!
//! Zero empirical tuning thresholds, zero floating-point constants, and zero domain-specific
//! vocabulary appear anywhere in this ledger.

#![deny(missing_docs)]

use liminika_liminal::ATOMIC_FRAME_BYTES;
pub use liminika_liminal::{
    CONTAINER_ALIGN, CONTAINER_ALIGN_MASK, CONTAINER_DOMAIN_TAG_CORE,
    CONTAINER_DOMAIN_TAG_FORK_MIN, CONTAINER_FLAG_COMPILED_CACHE, CONTAINER_FLAG_LOCAL,
    CONTAINER_FLAG_PORTABLE_PACKAGE, CONTAINER_FLAG_SNAPSHOT, CONTAINER_FORMAT_VERSION,
    CONTAINER_FORMAT_VERSION_MAJOR, CONTAINER_FORMAT_VERSION_MINOR, CONTAINER_HEADER_BYTES,
    CONTAINER_HEADER_CRC_SPAN, CONTAINER_KNOWN_FLAGS, CONTAINER_PROFILE_BASE,
    CONTAINER_PROFILE_CACHE, CONTAINER_PROFILE_FORK_MIN, CONTAINER_PROFILE_STATE,
    CONTAINER_PROFILE_TRACE, CONTAINER_RESERVED_LEN, CONTAINER_SIGNATURE,
    CONTAINER_SIGNATURE_BYTES, MAX_CONTAINER_BYTES, MAX_CONTAINER_SECTIONS, SECTION_ENTRY_BYTES,
    SECTION_KIND_BOUND_BANK, SECTION_KIND_CONTENT_HASH, SECTION_KIND_KERNEL_STATE,
    SECTION_KIND_PROVENANCE, SECTION_KIND_SIGNATURE, SECTION_KIND_TRACE_BANK,
    SECTION_NS_SECURITY_MIN, SECTION_NS_STRICT_MAX, U16_BYTES, U32_BYTES, U64_BYTES, VECTOR_LEN,
};

// ===================================================================
// 1. Single-Vector Q0.7/Q0.15 Headroom Scaler Bounds & Shifts
// ===================================================================

/// Symmetric signed Q0.7 lower bound (`-127`, excluding asymmetric `i8::MIN = -128`).
pub const Q7_SIGNED_MIN_I8: i8 = -127;

/// Arithmetic right shift extracting the all-ones/all-zeros sign mask of an `i32` (`31`).
pub const I32_SIGN_SHIFT: i32 = 31;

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

/// Header byte offset of `version` (`4`).
pub const HDR_OFF_VERSION: usize = 4;

/// Header byte offset of `topology_crc32` (`8`).
pub const HDR_OFF_TOPOLOGY_CRC32: usize = 8;

/// Header byte offset of `container_flags` (`12`).
pub const HDR_OFF_FLAGS: usize = 12;

/// Header byte offset of `total_size` (`16`).
pub const HDR_OFF_TOTAL_SIZE: usize = 16;

/// Header byte offset of `domain_tag` (`24`).
pub const HDR_OFF_DOMAIN_TAG: usize = 24;

/// Header byte offset of `profile_kind` (`32`).
pub const HDR_OFF_PROFILE_KIND: usize = 32;

/// Header byte offset of `format_minor` (`34`).
pub const HDR_OFF_FORMAT_MINOR: usize = 34;

/// Header byte offset of `section_count` (`36`).
pub const HDR_OFF_SECTION_COUNT: usize = 36;

/// Header byte offset of `header_reserved` (`38`).
pub const HDR_OFF_HEADER_RESERVED: usize = 38;

/// Header byte offset of `section_table_crc32` (`40`).
pub const HDR_OFF_SECTION_TABLE_CRC32: usize = 40;

/// Header byte offset of `reserved_future` (`44`).
pub const HDR_OFF_RESERVED: usize = 44;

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

/// Exact byte size of `ScaledVector64` (`192` bytes, `align(64)`).
pub const POD_SIZE_SCALED_VECTOR64: usize = 192;

/// Exact byte size of `TraceSlot` (`16` bytes, `align(4)`).
pub const POD_SIZE_TRACE_SLOT: usize = 16;

/// Exact byte size of `BoundSummary` (`8` bytes, `align(1)`).
pub const POD_SIZE_BOUND_SUMMARY: usize = 8;

/// Sentinel slot index indicating no trace slot matched (`0xFFFF`).
pub const NO_SLOT_INDEX: u16 = u16::MAX;

// ===================================================================
// 5. PQ-Bounded Verification Port & Canonical Transcript Invariants
// ===================================================================

/// Canonical wire scheme code for BLAKE3 (`1`; `2..=0x7F` future official, `0x80..=0xFF` fork).
pub const HASH_SCHEME_BLAKE3: u8 = 1;

/// Canonical wire scheme code for Ed25519 (`1`; `2..=0x7F` future official, `0x80..=0xFF` fork).
pub const SIG_SCHEME_ED25519: u8 = 1;

/// Canonical wire scheme code for XChaCha20-Poly1305 (`1`; `2..=0x7FFF` future official,
/// `0x8000..=0xFFFF` fork).
pub const AEAD_SCHEME_XCHACHA20_POLY1305: u16 = 1;

/// Exact raw digest payload byte length for BLAKE3 (`32`).
pub const BLAKE3_DIGEST_BYTES: usize = 32;

/// Exact verifying public key byte length for Ed25519 (`32`).
pub const ED25519_PUBLIC_KEY_BYTES: usize = 32;

/// Exact detached signature byte length for Ed25519 (`64`).
pub const ED25519_SIGNATURE_BYTES: usize = 64;

/// Exact symmetric key byte length for XChaCha20-Poly1305 (`32`).
pub const XCHACHA20_KEY_BYTES: usize = 32;

/// Exact nonce byte length for XChaCha20-Poly1305 (`24`).
pub const XCHACHA20_NONCE_BYTES: usize = 24;

/// Exact detached authentication tag byte length for XChaCha20-Poly1305 (`16`).
pub const XCHACHA20_TAG_BYTES: usize = 16;

/// Hard upper bound on any hash digest payload (`128 B`, post-quantum ready).
pub const MAX_HASH_BYTES: usize = 128;

/// Hard upper bound on any verifying public key payload (`2,592 B`, post-quantum ML-DSA-87 ready).
pub const MAX_PUBLIC_KEY_BYTES: usize = 2_592;

/// Hard upper bound on any detached signature payload (`4,691 B`, post-quantum ML-DSA-87 ready).
pub const MAX_SIGNATURE_BYTES: usize = 4_691;

/// Hard upper bound on any symmetric AEAD key payload (`64 B`).
pub const MAX_AEAD_KEY_BYTES: usize = 64;

/// Hard upper bound on any symmetric AEAD nonce payload (`32 B`).
pub const MAX_AEAD_NONCE_BYTES: usize = 32;

/// Hard upper bound on any symmetric AEAD authentication tag payload (`64 B`).
pub const MAX_AEAD_TAG_BYTES: usize = 64;

/// Domain separation prefix for canonical `LMNK-V1` container content hashes (`13 B`).
pub const CANONICAL_CONTAINER_HASH_DOMAIN: &[u8] = b"LMNK-V1-HASH\0";

/// Domain separation prefix for canonical `LMNK-V1` container signature transcripts (`12 B`).
pub const CANONICAL_CONTAINER_SIG_DOMAIN: &[u8] = b"LMNK-V1-SIG\0";

/// Byte width of one canonical per-section transcript header `(kind: u16, flags: u16, len: u64)`.
pub const CANONICAL_SEC_HDR_BYTES: usize = U16_BYTES + U16_BYTES + U64_BYTES;

/// Byte width of the canonical container hash transcript prefix (`domain || scheme_u16 || hdr[0..60]`).
pub const CANONICAL_HASH_PREFIX_BYTES: usize =
    CANONICAL_CONTAINER_HASH_DOMAIN.len() + U16_BYTES + CONTAINER_HEADER_CRC_SPAN;

/// Number of chunks emitted per non-security section (`header + payload = 2`).
pub const CANONICAL_CHUNKS_PER_SECTION: usize = 2;

/// Maximum stack-allocated chunk slice length for canonical container hashing (`1 + 32 * 2 = 65`).
pub const CANONICAL_MAX_NON_SECURITY_CHUNKS: usize =
    1 + (MAX_CONTAINER_SECTIONS as usize) * CANONICAL_CHUNKS_PER_SECTION;

/// Fixed prefix byte length of a canonical `LMNK-V1` signature transcript before `digest`.
pub const CANONICAL_SIG_TRANSCRIPT_FIXED_BYTES: usize = CANONICAL_CONTAINER_SIG_DOMAIN.len()
    + U32_BYTES
    + U64_BYTES
    + U16_BYTES
    + U32_BYTES
    + U16_BYTES
    + U16_BYTES
    + U32_BYTES;

/// Maximum encoded byte length of a canonical `LMNK-V1` signature transcript (`192 B`, sized for
/// up to [`MAX_HASH_BYTES`] = `128 B` digests with zero heap allocation).
pub const CANONICAL_SIG_TRANSCRIPT_MAX_BYTES: usize = 192;

const _: () = {
    assert!(
        CANONICAL_SIG_TRANSCRIPT_FIXED_BYTES + MAX_HASH_BYTES <= CANONICAL_SIG_TRANSCRIPT_MAX_BYTES
    );
    assert!(MAX_HASH_BYTES >= BLAKE3_DIGEST_BYTES);
    assert!(MAX_PUBLIC_KEY_BYTES >= ED25519_PUBLIC_KEY_BYTES);
    assert!(MAX_SIGNATURE_BYTES >= ED25519_SIGNATURE_BYTES);
    assert!(MAX_AEAD_KEY_BYTES >= XCHACHA20_KEY_BYTES);
    assert!(MAX_AEAD_NONCE_BYTES >= XCHACHA20_NONCE_BYTES);
    assert!(MAX_AEAD_TAG_BYTES >= XCHACHA20_TAG_BYTES);
};
