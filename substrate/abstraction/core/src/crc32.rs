// name: substrate/abstraction/core/src/crc32.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure integrity-only IEEE 802.3 CRC32 verification (`0xEDB8_8320`, 16 KB Slice-by-16 table).
//!
//! Strictly separated from `liminika_liminal::PortObservation::locality_sig`: CRC32 exhibits full
//! bit-avalanche for tamper/corruption detection and must never be used for locality matching.

#![deny(missing_docs)]

use crate::crc32_lut::CRC32_IEEE_SLICE16_LUT;
use crate::invariants::{
    BYTE_MASK_U32, CRC32_BYTE_BITS, CRC32_SLICE4_IDX, CRC32_SLICE16_IDX, CRC32_STEP_4,
    CRC32_STEP_16, U32_BYTES,
};

#[inline(always)]
const fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    let mut tmp = [0u8; U32_BYTES];
    let mut k = 0usize;
    while k < U32_BYTES {
        tmp[k] = bytes[offset + k];
        k += 1;
    }
    u32::from_le_bytes(tmp)
}

/// Incrementally updates an IEEE 802.3 CRC32 checksum over `bytes` starting from a previously
/// finalized checksum `crc_seed` (`0` for the first chunk) using 16-byte Slice-by-16 folding.
#[inline]
#[must_use]
pub const fn update_crc32_ieee(crc_seed: u32, bytes: &[u8]) -> u32 {
    let lut = &CRC32_IEEE_SLICE16_LUT.0;
    let mut crc = !crc_seed;
    let len = bytes.len();
    let mut i = 0usize;

    while i + CRC32_STEP_16 <= len {
        let head = (read_u32_le(bytes, i) ^ crc).to_le_bytes();
        let mut next = 0u32;
        let mut k = 0usize;
        while k < U32_BYTES {
            next ^= lut[CRC32_SLICE16_IDX[k]][head[k] as usize];
            k += 1;
        }
        while k < CRC32_STEP_16 {
            next ^= lut[CRC32_SLICE16_IDX[k]][bytes[i + k] as usize];
            k += 1;
        }
        crc = next;
        i += CRC32_STEP_16;
    }

    while i + CRC32_STEP_4 <= len {
        let head = (read_u32_le(bytes, i) ^ crc).to_le_bytes();
        let mut next = 0u32;
        let mut k = 0usize;
        while k < CRC32_STEP_4 {
            next ^= lut[CRC32_SLICE4_IDX[k]][head[k] as usize];
            k += 1;
        }
        crc = next;
        i += CRC32_STEP_4;
    }

    while i < len {
        let idx = ((crc ^ (bytes[i] as u32)) & BYTE_MASK_U32) as usize;
        crc = (crc >> CRC32_BYTE_BITS) ^ lut[0][idx];
        i += 1;
    }

    !crc
}

/// Computes the standard IEEE 802.3 CRC32 integrity checksum over `bytes` (`0 alloc`, `0 unsafe`).
#[inline(always)]
#[must_use]
pub const fn compute_crc32_ieee(bytes: &[u8]) -> u32 {
    update_crc32_ieee(0, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_ieee_802_3_standard_test_vector_and_streaming() {
        assert_eq!(compute_crc32_ieee(b""), 0x0000_0000);
        assert_eq!(compute_crc32_ieee(b"123456789"), 0xCBF4_3926);

        let mut payload = [0u8; 73];
        for (idx, b) in payload.iter_mut().enumerate() {
            *b = (idx as u8).wrapping_mul(31).wrapping_add(7);
        }
        let whole = compute_crc32_ieee(&payload);
        let part1 = update_crc32_ieee(0, &payload[..29]);
        let part2 = update_crc32_ieee(part1, &payload[29..]);
        assert_eq!(whole, part2);
    }
}
