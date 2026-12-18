// name: substrate/abstraction/core/src/crc32_lut.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure mathematical 16 KB Slice-by-16 IEEE 802.3 CRC32 lookup table (`0xEDB8_8320` reflected
//! polynomial).
//!
//! Designated pure LUT file: strictly contains constant table definitions with zero `fn`
//! declarations, zero floats, and zero `unsafe`.

#![deny(missing_docs)]

use crate::aligned::Aligned64;
use crate::invariants::{
    BYTE_MASK_U32, CRC32_BYTE_BITS, CRC32_POLY_REFLECTED, CRC32_SLICE_COUNT, CRC32_TABLE_LEN,
};

/// 64-byte aligned 16 KB Slice-by-16 IEEE 802.3 CRC32 lookup table generated deterministically at
/// compile time from the reflected polynomial `0xEDB8_8320`.
pub(crate) const CRC32_IEEE_SLICE16_LUT: Aligned64<[[u32; CRC32_TABLE_LEN]; CRC32_SLICE_COUNT]> = {
    let mut lut = [[0u32; CRC32_TABLE_LEN]; CRC32_SLICE_COUNT];
    let mut i = 0usize;
    while i < CRC32_TABLE_LEN {
        let mut c = i as u32;
        let mut bit = 0u32;
        while bit < CRC32_BYTE_BITS {
            let mask = (c & 1).wrapping_neg();
            c = (c >> 1) ^ (CRC32_POLY_REFLECTED & mask);
            bit += 1;
        }
        lut[0][i] = c;
        i += 1;
    }
    let mut s = 1usize;
    while s < CRC32_SLICE_COUNT {
        let mut idx = 0usize;
        while idx < CRC32_TABLE_LEN {
            let prev = lut[s - 1][idx];
            lut[s][idx] = (prev >> CRC32_BYTE_BITS) ^ lut[0][(prev & BYTE_MASK_U32) as usize];
            idx += 1;
        }
        s += 1;
    }
    Aligned64(lut)
};
