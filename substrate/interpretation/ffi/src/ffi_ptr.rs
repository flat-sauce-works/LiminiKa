// name: substrate/interpretation/ffi/src/ffi_ptr.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sole thin-shell module in `substrate/interpretation/ffi/src/` permitted to perform raw pointer
//! dereferencing, slice reconstruction, and bidirectional Prefix-Compat byte copies (`EA-03`).
//!
//! Confines ALL raw pointer operations to exactly `5` audited `unsafe` blocks using strict
//! provenance (`pointer::is_aligned()`, `pointer::addr()`, zero `c_void`, zero `transmute`, zero
//! `assume_init`, zero heap allocation):
//! 1. [`read_slice_bounded`] (immutable slice, unversioned POD, and versioned `struct_size` head reads)
//! 2. [`MutRef::from_raw_disjoint`] (initialized in-out POD borrow)
//! 3. [`InPrefixCopy::from_raw_disjoint`] (bidirectional Prefix-Compat input copy)
//! 4. [`OutPrefixSlot::write`] (unversioned write or bidirectional Prefix-Compat copy-out + zeroing)
//! 5. [`OutBuf::zero_and_take`] (zero-initialized mutable byte output buffer)

use core::marker::PhantomData;
use core::mem::{align_of, size_of};

use liminika_core::MAX_CONTAINER_BYTES;

use crate::types::{
    LMNK_ERR_ALIGNMENT, LMNK_ERR_INVALID_ARGUMENT, LMNK_ERR_NULL_POINTER, LMNK_ERR_STRUCT_SIZE,
    LmnkSectionInput, LmnkStatus, OutSlotWrite, PrefixPod,
};

/// Maximum forward-extension byte slack accepted above `size_of::<T>()` in bidirectional
/// Prefix-Compat (`256` bytes per versioned POD).
pub(crate) const MAX_PREFIX_TAIL_SLACK: usize = 256;

/// Exact byte width of the leading `struct_size: u32` prefix header (`4` bytes).
pub(crate) const PREFIX_HEAD_BYTES: usize = size_of::<u32>();

/// Validates non-null, alignment, and `MIN_PREFIX_SIZE` disjointness for a versioned output POD
/// and returns its leading `u32` `struct_size` pointer for audited reading via
/// [`read_slice_bounded`].
#[inline]
pub(crate) fn prefix_head_ptr<T: PrefixPod>(
    ptr: *mut T,
    disjoint_ranges: &[(usize, usize)],
) -> Result<*const u32, LmnkStatus> {
    check_ptr_align(ptr)?;
    check_disjoint((ptr.addr(), T::MIN_PREFIX_SIZE), disjoint_ranges)?;
    debug_assert!(size_of::<T>() >= PREFIX_HEAD_BYTES);
    debug_assert!(align_of::<T>() >= align_of::<u32>());
    Ok(ptr.cast::<u32>())
}

/// Returns the inclusive upper byte cap accepted for versioned POD `T` (`size_of::<T>() + 256`).
#[inline(always)]
pub(crate) const fn max_prefix_size<T>() -> usize {
    size_of::<T>().saturating_add(MAX_PREFIX_TAIL_SLACK)
}

/// Checks that `ptr` is non-null and properly aligned for `T` without forming a reference.
#[inline]
pub(crate) fn check_ptr_align<T>(ptr: *const T) -> Result<(), LmnkStatus> {
    if ptr.is_null() {
        return Err(LMNK_ERR_NULL_POINTER);
    }
    if !ptr.is_aligned() {
        return Err(LMNK_ERR_ALIGNMENT);
    }
    Ok(())
}

/// Returns `true` when byte ranges `[a_addr, a_addr + a_bytes)` and
/// `[b_addr, b_addr + b_bytes)` overlap or overflow `usize`.
#[inline]
pub(crate) fn ranges_overlap(a_addr: usize, a_bytes: usize, b_addr: usize, b_bytes: usize) -> bool {
    if a_bytes == 0 || b_bytes == 0 {
        return false;
    }
    let (Some(a_end), Some(b_end)) = (a_addr.checked_add(a_bytes), b_addr.checked_add(b_bytes))
    else {
        return true;
    };
    a_addr < b_end && b_addr < a_end
}

/// Checks that `candidate` does not overlap any range in `others`, returning
/// [`LMNK_ERR_INVALID_ARGUMENT`] on any overlap.
#[inline]
pub(crate) fn check_disjoint(
    candidate: (usize, usize),
    others: &[(usize, usize)],
) -> Result<(), LmnkStatus> {
    for &(oa, ob) in others {
        if ranges_overlap(candidate.0, candidate.1, oa, ob) {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }
    }
    Ok(())
}

/// Returns the `(addr, caller_size)` byte span of an acquired [`OutPrefixSlot`].
#[inline(always)]
pub(crate) fn out_slot_range<T>(slot: &OutPrefixSlot<'_, T>) -> (usize, usize) {
    (slot.ptr.addr(), slot.caller_size)
}

/// Returns the `(addr, caller_size)` byte span of an optional [`OutPrefixSlot`] (`(0, 0)` when
/// `None`).
#[inline(always)]
pub(crate) fn opt_out_slot_range<T>(slot: &Option<OutPrefixSlot<'_, T>>) -> (usize, usize) {
    match slot {
        Some(s) => out_slot_range(s),
        None => (0, 0),
    }
}

/// Validates a single [`LmnkSectionInput`] entry's reserved member, non-zero payload length,
/// cumulative `MAX_CONTAINER_BYTES` cap, alignment, and disjointness against output buffers.
#[inline]
pub(crate) fn validate_section_entry(
    entry: LmnkSectionInput,
    total_payload_bytes: &mut usize,
    out_range: (usize, usize),
    written_range: (usize, usize),
) -> Result<(), LmnkStatus> {
    if entry.reserved != 0 || entry.payload_len == 0 || entry.payload_len > MAX_CONTAINER_BYTES {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    *total_payload_bytes = total_payload_bytes.saturating_add(entry.payload_len);
    if *total_payload_bytes > MAX_CONTAINER_BYTES {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    check_ptr_align(entry.payload)?;
    check_disjoint(
        (entry.payload.addr(), entry.payload_len),
        &[out_range, written_range],
    )
}

/// Owned stack copy of a caller's `struct_size`-prefixed input POD decoded via bidirectional
/// Prefix-Compat without ever forming `&T` over the caller's raw storage.
pub(crate) struct InPrefixCopy<T> {
    value: T,
}

impl<T> InPrefixCopy<T> {
    /// Borrows the validated owned copy.
    #[inline(always)]
    pub(crate) fn get(&self) -> &T {
        &self.value
    }
}

impl<T: PrefixPod> InPrefixCopy<T> {
    /// Validates alignment, leading `struct_size`, disjointness against `disjoint_ranges` at full
    /// `caller_size` width, and bidirectional Prefix-Compat byte rules before copying into stack
    /// `T`:
    /// - **Case A (`caller_size < size_of::<T>()`)**: copies `caller_size` bytes; missing tail
    ///   defaults to zero (`Zero-Is-Safest`).
    /// - **Case B (`caller_size > size_of::<T>()`)**: copies `size_of::<T>()` bytes and rejects
    ///   any non-zero byte in `size_of::<T>()..caller_size` with [`LMNK_ERR_INVALID_ARGUMENT`].
    ///
    /// # Safety
    /// When `ptr` is non-null and aligned, caller must guarantee readable initialized bytes at
    /// `ptr` for at least `4` bytes (and full `caller_size` bytes once `struct_size` is valid and
    /// disjoint from mutable outputs).
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn from_raw_disjoint(
        ptr: *const T,
        disjoint_ranges: &[(usize, usize)],
    ) -> Result<Self, LmnkStatus> {
        check_ptr_align(ptr)?;
        check_disjoint((ptr.addr(), T::MIN_PREFIX_SIZE), disjoint_ranges)?;
        debug_assert!(size_of::<T>() >= size_of::<u32>());
        debug_assert!(align_of::<T>() >= align_of::<u32>());
        let dll_size = size_of::<T>();
        let max_size = max_prefix_size::<T>();
        let mut copy = T::zeroed_pod();
        // SAFETY: Non-null, alignment, and `MIN_PREFIX_SIZE` disjointness for `T` (with
        // `struct_size: u32` at offset 0) were verified above. Only the leading `u32` is read
        // first; full `caller_size` disjointness and `[MIN_PREFIX_SIZE, dll_size + 256]` bounds
        // are verified BEFORE reading bytes `0..caller_size`, and `&T` is never formed over caller
        // memory.
        let _caller_size = unsafe {
            let actual = ptr.cast::<u32>().read() as usize;
            if actual < T::MIN_PREFIX_SIZE || actual > max_size {
                return Err(LMNK_ERR_STRUCT_SIZE);
            }
            check_disjoint((ptr.addr(), actual), disjoint_ranges)?;
            let copy_len = actual.min(dll_size);
            core::ptr::copy_nonoverlapping(
                ptr.cast::<u8>(),
                (&raw mut copy).cast::<u8>(),
                copy_len,
            );
            if actual > dll_size {
                let tail =
                    core::slice::from_raw_parts(ptr.cast::<u8>().add(dll_size), actual - dll_size);
                if tail.iter().any(|&b| b != 0) {
                    return Err(LMNK_ERR_INVALID_ARGUMENT);
                }
            }
            actual
        };
        Ok(Self { value: copy })
    }
}

/// Validated exclusive reference acquired from a caller-owned initialized in-out POD pointer.
pub(crate) struct MutRef<'a, T>(&'a mut T);

impl<'a, T> MutRef<'a, T> {
    /// Validates non-null, alignment, and disjointness before forming `&'a mut T`.
    ///
    /// # Safety
    /// When `ptr` is non-null, aligned, and disjoint, caller must ensure exclusive initialized
    /// storage for `T` valid for `'a`.
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn from_raw_disjoint(
        ptr: *mut T,
        disjoint_ranges: &[(usize, usize)],
    ) -> Result<Self, LmnkStatus> {
        check_ptr_align(ptr)?;
        check_disjoint((ptr.addr(), size_of::<T>()), disjoint_ranges)?;
        // SAFETY: Non-null, alignment, and disjointness were verified above; caller guarantees
        // exclusive initialized storage valid for `'a`.
        Ok(Self(unsafe { &mut *ptr }))
    }

    /// Returns the validated exclusive reference.
    #[inline(always)]
    pub(crate) fn get_mut(&mut self) -> &mut T {
        self.0
    }
}

/// Validated exclusive write-only output slot supporting both fixed-size unversioned PODs and
/// bidirectional Prefix-Compat `struct_size` PODs without ever forming `&mut T` over caller
/// storage (`0` reads of uninitialized tail bytes, strict Error Atomicity).
pub(crate) struct OutPrefixSlot<'a, T> {
    ptr: *mut T,
    caller_size: usize,
    versioned: bool,
    _marker: PhantomData<&'a mut T>,
}

impl<'a, T> OutPrefixSlot<'a, T> {
    /// Validates non-null, alignment, and disjointness for an unversioned fixed-size output POD
    /// without touching caller memory (`0` reads/writes).
    ///
    /// # Safety
    /// When `ptr` is non-null and aligned, caller must guarantee exclusive writable storage for
    /// `size_of::<T>()` bytes valid for `'a`.
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn from_raw_unversioned(
        ptr: *mut T,
        disjoint_ranges: &[(usize, usize)],
    ) -> Result<Self, LmnkStatus> {
        check_ptr_align(ptr)?;
        let sz = size_of::<T>();
        check_disjoint((ptr.addr(), sz), disjoint_ranges)?;
        Ok(Self {
            ptr,
            caller_size: sz,
            versioned: false,
            _marker: PhantomData,
        })
    }
}

impl<'a, T: PrefixPod> OutPrefixSlot<'a, T> {
    /// Validates `caller_size` from the single-element `head` slice previously read at `ptr` via
    /// [`read_slice_bounded`] (`MIN_PREFIX_SIZE..=size_of + 256`) and disjointness at full
    /// `caller_size` width without forming `&mut T` or reading bytes beyond offset `4`.
    ///
    /// # Safety
    /// When `ptr` is non-null and aligned, caller must guarantee exclusive writable storage for
    /// `caller_size` bytes valid for `'a`.
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn from_raw_versioned_head(
        ptr: *mut T,
        head: &[u32],
        disjoint_ranges: &[(usize, usize)],
    ) -> Result<Self, LmnkStatus> {
        check_ptr_align(ptr)?;
        if head.len() != 1 || head.as_ptr().addr() != ptr.addr() {
            return Err(LMNK_ERR_STRUCT_SIZE);
        }
        let caller_size = head[0] as usize;
        let max_size = max_prefix_size::<T>();
        if caller_size < T::MIN_PREFIX_SIZE || caller_size > max_size {
            return Err(LMNK_ERR_STRUCT_SIZE);
        }
        check_disjoint((ptr.addr(), caller_size), disjoint_ranges)?;
        Ok(Self {
            ptr,
            caller_size,
            versioned: true,
            _marker: PhantomData,
        })
    }
}

impl<T: OutSlotWrite> OutPrefixSlot<'_, T> {
    /// Writes `val` into the validated output slot:
    /// - Unversioned: single `ptr::write(val)`.
    /// - Versioned Case A (`caller_size <= size_of::<T>()`): stamps `struct_size = caller_size`
    ///   and copies strictly `caller_size` bytes (never writing past the caller's allocation).
    /// - Versioned Case B (`caller_size > size_of::<T>()`): stamps `struct_size = size_of::<T>()`,
    ///   copies `size_of::<T>()` bytes, and zero-fills `size_of::<T>()..caller_size`.
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) fn write(self, mut val: T) {
        // SAFETY: Construction verified non-null, alignment, disjointness, and caller-guaranteed
        // exclusive writable storage for `self.caller_size` bytes. No prior uninitialized bytes
        // are read, and Case A/B bounds ensure zero out-of-bounds writes.
        unsafe {
            if !self.versioned {
                self.ptr.write(val);
            } else {
                let dll_size = size_of::<T>();
                let write_len = self.caller_size.min(dll_size);
                val.stamp_prefix_size(write_len as u32);
                core::ptr::copy_nonoverlapping(
                    (&raw const val).cast::<u8>(),
                    self.ptr.cast::<u8>(),
                    write_len,
                );
                if self.caller_size > dll_size {
                    self.ptr
                        .cast::<u8>()
                        .add(dll_size)
                        .write_bytes(0, self.caller_size - dll_size);
                }
            }
        }
    }
}

/// Validated caller-owned byte output buffer that remains completely untouched until
/// [`Self::zero_and_take`] is explicitly invoked after all input checks succeed.
pub(crate) struct OutBuf<'a> {
    ptr: *mut u8,
    capacity: usize,
    _marker: PhantomData<&'a mut [u8]>,
}

impl<'a> OutBuf<'a> {
    /// Validates non-null, alignment, and `isize::MAX` capacity cap without writing a single byte.
    ///
    /// # Safety
    /// Caller must guarantee `capacity` exclusively writable bytes at `ptr` valid for `'a` and
    /// disjoint from all other active borrows.
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn from_raw(ptr: *mut u8, capacity: usize) -> Result<Self, LmnkStatus> {
        check_ptr_align(ptr)?;
        if capacity > (isize::MAX as usize) {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }
        Ok(Self {
            ptr,
            capacity,
            _marker: PhantomData,
        })
    }

    /// Zero-initializes exactly `len` bytes (`len <= capacity && len <= max_bytes`) and returns
    /// an exclusive initialized byte slice.
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) fn zero_and_take(
        self,
        len: usize,
        max_bytes: usize,
    ) -> Result<&'a mut [u8], LmnkStatus> {
        if len > self.capacity || len > max_bytes || len > (isize::MAX as usize) {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }
        // SAFETY: `from_raw` verified non-null, alignment, and exclusive writability for
        // `capacity >= len` bytes; zeroing first guarantees every byte in `&mut [u8]` is
        // initialized.
        unsafe {
            self.ptr.write_bytes(0, len);
            Ok(core::slice::from_raw_parts_mut(self.ptr, len))
        }
    }
}

/// Dispatched state-bank target separating uninitialized `INIT` slots from initialized `Live`
/// state banks.
pub(crate) enum BankTarget<'a, B> {
    /// `INIT` target: may point to uninitialized caller memory (write-only via [`OutPrefixSlot`]).
    Init(OutPrefixSlot<'a, B>),
    /// Live target: verified initialized caller state mutated in place via [`MutRef`].
    Live(MutRef<'a, B>),
}

/// Validates non-null, alignment, `max_bytes` / `isize::MAX` bounds, and optional disjointness
/// BEFORE forming `&'a [T]`.
///
/// # Safety
/// When `ptr` is non-null, aligned, and within bounds, caller must guarantee `len` readable
/// initialized `T` elements at `ptr` valid for `'a`.
#[inline]
#[allow(unsafe_code)]
pub(crate) unsafe fn read_slice_bounded<'a, T>(
    ptr: *const T,
    len: usize,
    max_bytes: usize,
    overflow_err: LmnkStatus,
    disjoint_ranges: &[(usize, usize)],
) -> Result<&'a [T], LmnkStatus> {
    check_ptr_align(ptr)?;
    let elem_size = size_of::<T>().max(1);
    let Some(byte_len) = len.checked_mul(elem_size) else {
        return Err(overflow_err);
    };
    if byte_len > max_bytes {
        return Err(overflow_err);
    }
    if byte_len > (isize::MAX as usize) {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    check_disjoint((ptr.addr(), byte_len), disjoint_ranges)?;
    // SAFETY: Non-null, alignment, `max_bytes`, `isize::MAX`, and disjointness were verified
    // above before constructing the slice; caller guarantees `len` readable initialized elements.
    Ok(unsafe { core::slice::from_raw_parts(ptr, len) })
}

/// Returns a provenance-preserving pointer to `&base[offset..offset + len]` using strictly safe
/// slice indexing (zero raw pointer arithmetic).
#[inline]
pub(crate) fn subslice_ptr(
    base: &[u8],
    offset: usize,
    len: usize,
) -> Result<*const u8, LmnkStatus> {
    let Some(end) = offset.checked_add(len) else {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    };
    if end > base.len() {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    Ok(base[offset..end].as_ptr())
}

#[cfg(test)]
mod tests {
    use core::mem::MaybeUninit;

    use super::*;

    /// Synthetic `v1.0` (16 B) caller layout.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct SynthV10Pod {
        struct_size: u32,
        a: u32,
        b: u64,
    }

    /// Synthetic `v1.1` (24 B) DLL layout accepting `MIN_PREFIX_SIZE = 16` (Case A) and up to
    /// `24 + 256` (Case B).
    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    struct SynthV11Pod {
        struct_size: u32,
        a: u32,
        b: u64,
        c_v11_tail: u64,
    }

    impl PrefixPod for SynthV11Pod {
        const MIN_PREFIX_SIZE: usize = size_of::<SynthV10Pod>();

        fn zeroed_pod() -> Self {
            Self::default()
        }
    }

    impl OutSlotWrite for SynthV11Pod {
        fn stamp_prefix_size(&mut self, size: u32) {
            self.struct_size = size;
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SynthV12OversizedPod {
        head: SynthV11Pod,
        future_tail: [u8; 8],
    }

    #[test]
    #[allow(unsafe_code)]
    fn synthetic_v10_to_v11_prefix_compat_case_a_and_case_b_are_sound_under_miri() {
        assert_eq!(size_of::<SynthV10Pod>(), 16);
        assert_eq!(size_of::<SynthV11Pod>(), 24);
        assert_eq!(size_of::<SynthV12OversizedPod>(), 32);

        // Case A Input (old v1.0 16 B app -> new v1.1 24 B DLL): missing tail zero-filled.
        let old_in = SynthV10Pod {
            struct_size: 16,
            a: 0x1122_3344,
            b: 0x5566_7788_99AA_BBCC,
        };
        // SAFETY: `old_in` is a valid initialized 16 B allocation; `InPrefixCopy` reads strictly 16 B.
        let decoded_a = unsafe {
            InPrefixCopy::<SynthV11Pod>::from_raw_disjoint(
                (&raw const old_in).cast::<SynthV11Pod>(),
                &[],
            )
        }
        .expect("Case A 16 B input must succeed");
        assert_eq!(decoded_a.get().a, 0x1122_3344);
        assert_eq!(decoded_a.get().b, 0x5566_7788_99AA_BBCC);
        assert_eq!(decoded_a.get().c_v11_tail, 0);

        // Case A Output (old v1.0 16 B uninitialized output buffer -> new v1.1 24 B DLL):
        // only leading `struct_size = 16` is initialized; DLL writes strictly 16 B without UB.
        let mut old_out = MaybeUninit::<SynthV10Pod>::uninit();
        // SAFETY: Writing only the leading 4-byte `struct_size` inside `old_out`.
        unsafe {
            old_out.as_mut_ptr().cast::<u32>().write(16u32);
        }
        // SAFETY: `old_out` has 16 exclusive writable bytes with `struct_size = 16` initialized.
        let slot_a = unsafe {
            let p = old_out.as_mut_ptr().cast::<SynthV11Pod>();
            let hp = prefix_head_ptr(p, &[]).expect("head ptr");
            let head = read_slice_bounded(hp, 1, PREFIX_HEAD_BYTES, LMNK_ERR_STRUCT_SIZE, &[])
                .expect("read head");
            OutPrefixSlot::<SynthV11Pod>::from_raw_versioned_head(p, head, &[])
        }
        .expect("Case A 16 B output slot must succeed");
        slot_a.write(SynthV11Pod {
            struct_size: 24,
            a: 0xCAFE_BABE,
            b: 0x0102_0304_0506_0708,
            c_v11_tail: 0xDEAD_BEEF_DEAD_BEEF,
        });
        // SAFETY: All 16 bytes of `old_out` were initialized by `slot_a.write`.
        let written_a = unsafe { old_out.assume_init() };
        assert_eq!(written_a.struct_size, 16);
        assert_eq!(written_a.a, 0xCAFE_BABE);
        assert_eq!(written_a.b, 0x0102_0304_0506_0708);

        // Case B Input (new v1.2 32 B app -> older v1.1 24 B DLL): zero tail accepted, non-zero rejected.
        let mut new_in = SynthV12OversizedPod {
            head: SynthV11Pod {
                struct_size: 32,
                a: 7,
                b: 9,
                c_v11_tail: 11,
            },
            future_tail: [0u8; 8],
        };
        // SAFETY: `new_in` is an initialized 32 B allocation.
        let decoded_b = unsafe {
            InPrefixCopy::<SynthV11Pod>::from_raw_disjoint(
                (&raw const new_in).cast::<SynthV11Pod>(),
                &[],
            )
        }
        .expect("Case B zero-tail 32 B input must succeed");
        assert_eq!(decoded_b.get().c_v11_tail, 11);

        new_in.future_tail[7] = 1;
        // SAFETY: `new_in` is initialized; non-zero tail byte must fail closed.
        let err_b = unsafe {
            InPrefixCopy::<SynthV11Pod>::from_raw_disjoint(
                (&raw const new_in).cast::<SynthV11Pod>(),
                &[],
            )
        };
        assert_eq!(err_b.err(), Some(LMNK_ERR_INVALID_ARGUMENT));

        // Case B Output (new v1.2 32 B uninitialized output buffer -> older v1.1 24 B DLL):
        // stamps `struct_size = 24`, writes 24 B, and zero-fills tail bytes 24..32.
        let mut new_out = MaybeUninit::<SynthV12OversizedPod>::uninit();
        // SAFETY: Initialize only leading 4-byte `struct_size = 32`.
        unsafe {
            new_out.as_mut_ptr().cast::<u32>().write(32u32);
        }
        // SAFETY: `new_out` has 32 writable bytes with leading `struct_size = 32`.
        let slot_b = unsafe {
            let p = new_out.as_mut_ptr().cast::<SynthV11Pod>();
            let hp = prefix_head_ptr(p, &[]).expect("head ptr");
            let head = read_slice_bounded(hp, 1, PREFIX_HEAD_BYTES, LMNK_ERR_STRUCT_SIZE, &[])
                .expect("read head");
            OutPrefixSlot::<SynthV11Pod>::from_raw_versioned_head(p, head, &[])
        }
        .expect("Case B 32 B output slot must succeed");
        slot_b.write(SynthV11Pod {
            struct_size: 0,
            a: 42,
            b: 99,
            c_v11_tail: 777,
        });
        // SAFETY: All 32 bytes were initialized (24 B copy + 8 B zero tail).
        let written_b = unsafe { new_out.assume_init() };
        assert_eq!(written_b.head.struct_size, 24);
        assert_eq!(written_b.head.a, 42);
        assert_eq!(written_b.head.b, 99);
        assert_eq!(written_b.head.c_v11_tail, 777);
        assert_eq!(written_b.future_tail, [0u8; 8]);

        // Bounds checks (< MIN_PREFIX_SIZE and > size_of + 256) and Error Atomicity.
        let mut sentinel_out = SynthV11Pod {
            struct_size: 15,
            a: 0xAA,
            b: 0xBB,
            c_v11_tail: 0xCC,
        };
        assert_eq!(
            // SAFETY: Testing undersized `struct_size = 15 < 16`.
            unsafe {
                let p: *mut SynthV11Pod = &mut sentinel_out;
                let hp = prefix_head_ptr(p, &[]).expect("head ptr");
                let head = read_slice_bounded(hp, 1, PREFIX_HEAD_BYTES, LMNK_ERR_STRUCT_SIZE, &[])
                    .expect("read head");
                OutPrefixSlot::<SynthV11Pod>::from_raw_versioned_head(p, head, &[])
            }
            .err(),
            Some(LMNK_ERR_STRUCT_SIZE)
        );
        assert_eq!(sentinel_out.a, 0xAA);
        assert_eq!(sentinel_out.b, 0xBB);
        assert_eq!(sentinel_out.c_v11_tail, 0xCC);

        sentinel_out.struct_size = (size_of::<SynthV11Pod>() + MAX_PREFIX_TAIL_SLACK + 1) as u32;
        assert_eq!(
            // SAFETY: Testing oversized `struct_size > size_of + 256`.
            unsafe {
                let p: *mut SynthV11Pod = &mut sentinel_out;
                let hp = prefix_head_ptr(p, &[]).expect("head ptr");
                let head = read_slice_bounded(hp, 1, PREFIX_HEAD_BYTES, LMNK_ERR_STRUCT_SIZE, &[])
                    .expect("read head");
                OutPrefixSlot::<SynthV11Pod>::from_raw_versioned_head(p, head, &[])
            }
            .err(),
            Some(LMNK_ERR_STRUCT_SIZE)
        );
        assert_eq!(sentinel_out.a, 0xAA);

        // Overlap detected across full `caller_size` (32 B), even at offset 28 (> dll_size 24 B).
        let base_addr = (&raw const new_in).addr();
        let tail_overlap = (base_addr + 28, 4);
        new_in.future_tail = [0u8; 8];
        // SAFETY: Testing caller_size-width overlap rejection before reading tail bytes.
        let overlap_res = unsafe {
            InPrefixCopy::<SynthV11Pod>::from_raw_disjoint(
                (&raw const new_in).cast::<SynthV11Pod>(),
                &[tail_overlap],
            )
        };
        assert_eq!(overlap_res.err(), Some(LMNK_ERR_INVALID_ARGUMENT));
    }
}
