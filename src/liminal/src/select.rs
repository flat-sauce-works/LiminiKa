// name: src/liminal/src/select.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Constant-time branchless integer primitive selectors shared across `Lv.0` and `Lv.1`.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Constant-time branchless `if cond { a } else { b }` for `u8`.
#[inline(always)]
#[must_use]
pub const fn branchless_select_u8(cond: bool, a: u8, b: u8) -> u8 {
    let mask = 0u8.wrapping_sub(cond as u8);
    (a & mask) | (b & !mask)
}

/// Constant-time branchless `if cond { a } else { b }` for `u16`.
#[inline(always)]
#[must_use]
pub const fn branchless_select_u16(cond: bool, a: u16, b: u16) -> u16 {
    let mask = 0u16.wrapping_sub(cond as u16);
    (a & mask) | (b & !mask)
}

/// Constant-time branchless `if cond { a } else { b }` for `u32`.
#[inline(always)]
#[must_use]
pub const fn branchless_select_u32(cond: bool, a: u32, b: u32) -> u32 {
    let mask = 0u32.wrapping_sub(cond as u32);
    (a & mask) | (b & !mask)
}

/// Constant-time branchless minimum of two `u8` values.
#[inline(always)]
#[must_use]
pub const fn branchless_min_u8(a: u8, b: u8) -> u8 {
    branchless_select_u8(a < b, a, b)
}

/// Constant-time branchless maximum of two `u8` values.
#[inline(always)]
#[must_use]
pub const fn branchless_max_u8(a: u8, b: u8) -> u8 {
    branchless_select_u8(a > b, a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selectors_match_scalar_semantics() {
        assert_eq!(branchless_select_u8(true, 11, 22), 11);
        assert_eq!(branchless_select_u8(false, 11, 22), 22);
        assert_eq!(branchless_select_u16(true, 0x1234, 0xABCD), 0x1234);
        assert_eq!(branchless_select_u16(false, 0x1234, 0xABCD), 0xABCD);
        assert_eq!(branchless_select_u32(true, 7, 9), 7);
        assert_eq!(branchless_select_u32(false, 7, 9), 9);
        assert_eq!(branchless_min_u8(10, 20), 10);
        assert_eq!(branchless_max_u8(10, 20), 20);
    }
}
