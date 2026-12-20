// name: substrate/interpretation/runtime/src/shadow_tx/inline_list.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Safe (`0 unsafe`, `0 float`), zero-allocation small-capacity inline list
//! ([`InlineList`]) backing [`crate::StepOutcome`] and staging records.
//!
//! Stores up to `N` elements inline on the stack (`0 B` heap allocation on nominal and
//! bounded multi-hop turns) and spills transparently to `Vec<T>` only when length exceeds `N`.

use std::fmt;
use std::ops::{Deref, Index};

/// Default inline capacity for [`crate::StepOutcome`] collections (`4`, matching the universal
/// width-4 boundary cell width with `0 B` heap allocation on nominal and bounded turns).
pub const STEP_OUTCOME_INLINE_CAP: usize = 4;

/// Fixed-inline-capacity list with transparent heap spill (`0 unsafe`, no `MaybeUninit`).
///
/// Elements up to `N` remain inline on the stack (`spill == None`, strictly `0 B` heap
/// allocation). Derefs directly to `&[T]` so callers use standard slice indexing, `.len()`,
/// `.is_empty()`, and `.iter()`.
#[derive(Clone)]
pub struct InlineList<T: Copy, const N: usize> {
    inline: [T; N],
    len: usize,
    spill: Option<Vec<T>>,
}

impl<T: Copy, const N: usize> InlineList<T, N> {
    /// Creates an empty [`InlineList`] pre-filled with inert sentinel value `fill` (`0 B` heap).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn with_fill(fill: T) -> Self {
        Self {
            inline: [fill; N],
            len: 0,
            spill: None,
        }
    }

    /// Appends `item` inline while `len < N`, spilling to heap only on overflow.
    #[inline]
    pub(crate) fn push(&mut self, item: T) {
        if let Some(vec) = &mut self.spill {
            vec.push(item);
            return;
        }
        if self.len < N {
            self.inline[self.len] = item;
            self.len += 1;
        } else {
            let mut vec = Vec::with_capacity(N.saturating_mul(2).max(1));
            vec.extend_from_slice(&self.inline[..self.len]);
            vec.push(item);
            self.spill = Some(vec);
        }
    }

    /// Inserts `item` at `index` (`<= len`), preserving order (`0 B` heap while `len < N`).
    #[inline]
    pub(crate) fn insert(&mut self, index: usize, item: T) {
        if let Some(vec) = &mut self.spill {
            vec.insert(index, item);
            return;
        }
        if self.len < N {
            let clamped = index.min(self.len);
            self.inline.copy_within(clamped..self.len, clamped + 1);
            self.inline[clamped] = item;
            self.len += 1;
        } else {
            let mut vec = Vec::with_capacity(N.saturating_mul(2).max(1));
            vec.extend_from_slice(&self.inline[..self.len]);
            vec.insert(index.min(vec.len()), item);
            self.spill = Some(vec);
        }
    }

    /// Truncates length to `new_len` without reallocating.
    #[inline]
    pub(crate) fn truncate(&mut self, new_len: usize) {
        if let Some(vec) = &mut self.spill {
            vec.truncate(new_len);
        } else if new_len < self.len {
            self.len = new_len;
        }
    }

    /// Removes and returns the last element if present.
    #[inline]
    pub(crate) fn pop(&mut self) -> Option<T> {
        if let Some(vec) = &mut self.spill {
            return vec.pop();
        }
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        Some(self.inline[self.len])
    }

    /// Clears all active elements without releasing spill capacity.
    #[inline]
    pub(crate) fn clear(&mut self) {
        if let Some(vec) = &mut self.spill {
            vec.clear();
        }
        self.len = 0;
    }

    /// Overwrites every inline slot and every spill slot (including spare `Vec` capacity) with
    /// `zero_fill`, passing through [`core::hint::black_box`] to discourage dead-store
    /// elimination. When `release_spill` is `true`, drops any heap spill buffer completely.
    pub(crate) fn zero_scrub_with(&mut self, zero_fill: T, release_spill: bool) {
        self.inline = [zero_fill; N];
        self.len = 0;
        let _ = core::hint::black_box(&mut self.inline);
        if let Some(vec) = &mut self.spill {
            let cap = vec.capacity();
            vec.clear();
            vec.resize(cap, zero_fill);
            let _ = core::hint::black_box(vec.as_mut_slice());
            vec.clear();
            if release_spill {
                vec.shrink_to_fit();
            }
        }
        if release_spill {
            self.spill = None;
        }
    }

    /// Borrows the active elements as a contiguous slice.
    #[inline(always)]
    #[must_use]
    pub(crate) fn as_slice(&self) -> &[T] {
        match &self.spill {
            Some(vec) => vec.as_slice(),
            None => &self.inline[..self.len],
        }
    }

    /// Mutably borrows the active elements as a contiguous slice.
    #[inline(always)]
    #[must_use]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        match &mut self.spill {
            Some(vec) => vec.as_mut_slice(),
            None => &mut self.inline[..self.len],
        }
    }
}

impl<T: Copy, const N: usize> Deref for InlineList<T, N> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy, const N: usize> AsRef<[T]> for InlineList<T, N> {
    #[inline(always)]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy, const N: usize> Index<usize> for InlineList<T, N> {
    type Output = T;

    #[inline(always)]
    fn index(&self, index: usize) -> &Self::Output {
        &self.as_slice()[index]
    }
}

impl<T: Copy + fmt::Debug, const N: usize> fmt::Debug for InlineList<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

impl<T: Copy + PartialEq, const N: usize> PartialEq for InlineList<T, N> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + Eq, const N: usize> Eq for InlineList<T, N> {}

impl<T: Copy + PartialEq, const N: usize> PartialEq<[T]> for InlineList<T, N> {
    #[inline]
    fn eq(&self, other: &[T]) -> bool {
        self.as_slice() == other
    }
}

impl<T: Copy + PartialEq, const N: usize> PartialEq<&[T]> for InlineList<T, N> {
    #[inline]
    fn eq(&self, other: &&[T]) -> bool {
        self.as_slice() == *other
    }
}

impl<T: Copy + PartialEq, const N: usize> PartialEq<Vec<T>> for InlineList<T, N> {
    #[inline]
    fn eq(&self, other: &Vec<T>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<'a, T: Copy, const N: usize> IntoIterator for &'a InlineList<T, N> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_list_stays_inline_up_to_cap_spills_cleanly_and_scrubs() {
        let mut list: InlineList<u32, 4> = InlineList::with_fill(0);
        assert!(list.is_empty());
        assert_eq!(list.len(), 0);
        list.push(10);
        list.push(30);
        list.insert(1, 20);
        list.push(40);
        assert!(list.spill.is_none());
        assert_eq!(&*list, &[10, 20, 30, 40]);
        assert_eq!(list, vec![10, 20, 30, 40]);

        // 5th item spills transparently.
        list.push(50);
        assert!(list.spill.is_some());
        assert_eq!(&*list, &[10, 20, 30, 40, 50]);
        assert_eq!(list.pop(), Some(50));
        list.insert(0, 5);
        assert_eq!(&*list, &[5, 10, 20, 30, 40]);

        list.zero_scrub_with(0, true);
        assert!(list.is_empty());
        assert!(list.spill.is_none());
    }
}
