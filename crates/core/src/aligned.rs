// name: crates/core/src/aligned.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Minimal 64-byte cache-line alignment wrapper (`Aligned64<T>`).

#![deny(missing_docs)]

use core::mem::{align_of, size_of};

use liminika_liminal::ATOMIC_FRAME_BYTES;

use crate::invariants::POD_SIZE_ALIGNED64;

/// Generic 64-byte cache-line aligned wrapper (`#[repr(C, align(64))]`, zero `unsafe`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Aligned64<T>(pub T);

impl<T> Aligned64<T> {
    /// Wraps `value` in a 64-byte aligned container.
    #[inline(always)]
    #[must_use]
    pub const fn new(value: T) -> Self {
        Self(value)
    }

    /// Borrows the inner value immutably.
    #[inline(always)]
    #[must_use]
    pub const fn get(&self) -> &T {
        &self.0
    }

    /// Borrows the inner value mutably.
    #[inline(always)]
    #[must_use]
    pub fn get_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

const _: () = {
    assert!(POD_SIZE_ALIGNED64 == ATOMIC_FRAME_BYTES);
    assert!(size_of::<Aligned64<u8>>() == ATOMIC_FRAME_BYTES);
    assert!(align_of::<Aligned64<u8>>() == ATOMIC_FRAME_BYTES);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned64_guarantees_cache_line_alignment() {
        let mut a = Aligned64::new([0u8; 64]);
        let ptr = a.get_mut().as_ptr() as usize;
        assert_eq!(ptr % 64, 0);
    }
}
