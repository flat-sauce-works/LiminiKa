// name: substrate/interpretation/ffi/src/ffi_ptr.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sole thin-shell module in `substrate/interpretation/ffi/src/` permitted to perform raw pointer
//! dereferencing, slice reconstruction, and uninitialized-output writes (`EA-03`).
//!
//! Every pointer validation uses strict-provenance `pointer::is_aligned()` and `pointer::addr()`
//! (zero integer-to-pointer casts, zero `c_void`, zero `transmute`, zero heap allocation).

use core::marker::PhantomData;
use core::mem::{align_of, size_of};

use liminika_core::{MAX_CONTAINER_BYTES, MAX_CONTAINER_SECTIONS, SectionInput};

use crate::types::{
    LMNK_ERR_ALIGNMENT, LMNK_ERR_INVALID_ARGUMENT, LMNK_ERR_NULL_POINTER, LMNK_ERR_STRUCT_SIZE,
    LmnkSectionInput, LmnkStatus,
};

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

/// Validated shared reference acquired from a caller-owned C-ABI input pointer.
pub(crate) struct InRef<'a, T>(&'a T);

impl<'a, T> InRef<'a, T> {
    /// Validates non-null and alignment (and optional leading `struct_size: u32`) before forming
    /// `&'a T` so undersized caller structs fail closed without OOB reads.
    ///
    /// # Safety
    /// When `ptr` is non-null and aligned, caller must ensure it points to readable initialized
    /// storage valid for `'a` (or at least the leading `struct_size: u32` when `versioned` is
    /// `true`, and full `size_of::<T>()` bytes once `struct_size == size_of::<T>()`).
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn from_raw_checked(
        ptr: *const T,
        versioned: bool,
    ) -> Result<Self, LmnkStatus> {
        check_ptr_align(ptr)?;
        if versioned {
            debug_assert!(size_of::<T>() >= size_of::<u32>());
            debug_assert!(align_of::<T>() >= align_of::<u32>());
        }
        // SAFETY: Non-null and alignment were verified above. When `versioned` is `true`, only
        // the leading `struct_size: u32` is read first and matched against `size_of::<T>()`
        // before forming `&T`.
        let r: &'a T = unsafe {
            if versioned {
                let actual = ptr.cast::<u32>().read();
                if (actual as usize) != size_of::<T>() {
                    return Err(LMNK_ERR_STRUCT_SIZE);
                }
            }
            &*ptr
        };
        Ok(Self(r))
    }

    /// Validates non-null and alignment on an unversioned input POD pointer.
    ///
    /// # Safety
    /// Same preconditions as [`Self::from_raw_checked`] with `versioned = false`.
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn from_raw(ptr: *const T) -> Result<Self, LmnkStatus> {
        // SAFETY: Caller upholds `from_raw_checked(ptr, false)` preconditions.
        unsafe { Self::from_raw_checked(ptr, false) }
    }

    /// Returns the validated shared reference.
    #[inline]
    pub(crate) fn get(&self) -> &'a T {
        self.0
    }
}

/// Validated exclusive reference acquired from a caller-owned initialized in-out POD pointer.
pub(crate) struct MutRef<'a, T>(&'a mut T);

impl<'a, T> MutRef<'a, T> {
    /// Validates non-null and alignment before forming `&'a mut T`.
    ///
    /// # Safety
    /// When `ptr` is non-null and aligned, caller must ensure exclusive initialized storage for `T`
    /// valid for `'a` and disjoint from all other active borrows.
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn from_raw(ptr: *mut T) -> Result<Self, LmnkStatus> {
        check_ptr_align(ptr)?;
        // SAFETY: Non-null and alignment were verified above; caller guarantees exclusive
        // initialized storage valid for `'a`.
        Ok(Self(unsafe { &mut *ptr }))
    }

    /// Returns the validated exclusive reference.
    #[inline]
    pub(crate) fn get_mut(&mut self) -> &mut T {
        self.0
    }
}

/// Validated exclusive write-only output slot (`ptr::write` without reading uninitialized tail
/// bytes).
pub(crate) struct OutSlot<'a, T> {
    ptr: *mut T,
    _marker: PhantomData<&'a mut T>,
}

impl<'a, T> OutSlot<'a, T> {
    /// Validates non-null and alignment (and optional leading `struct_size: u32`) for an output
    /// POD pointer without forming `&mut T` over potentially uninitialized tail bytes.
    ///
    /// # Safety
    /// When `ptr` is non-null and aligned, caller must guarantee exclusive writable storage for
    /// `size_of::<T>()` bytes valid for `'a` (and initialized leading `struct_size: u32` when
    /// `versioned` is `true`).
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn from_raw_checked(
        ptr: *mut T,
        versioned: bool,
    ) -> Result<Self, LmnkStatus> {
        check_ptr_align(ptr)?;
        if versioned {
            debug_assert!(size_of::<T>() >= size_of::<u32>());
            debug_assert!(align_of::<T>() >= align_of::<u32>());
            // SAFETY: Non-null and alignment for `T` (with `struct_size: u32` at offset 0) were
            // verified above; caller guarantees the leading `u32` is initialized.
            let actual = unsafe { ptr.cast::<u32>().read() };
            if (actual as usize) != size_of::<T>() {
                return Err(LMNK_ERR_STRUCT_SIZE);
            }
        }
        Ok(Self {
            ptr,
            _marker: PhantomData,
        })
    }

    /// Writes `val` directly into the validated output slot without reading prior bytes.
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) fn write(self, val: T) {
        // SAFETY: Construction verified non-null, alignment, and caller-guaranteed exclusive
        // writable storage for `T`; `ptr::write` does not read prior uninitialized bytes.
        unsafe { self.ptr.write(val) };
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

/// Dispatched state-bank target acquired by [`acquire_bank_io`].
pub(crate) enum BankTarget<'a, B> {
    /// `INIT` target: may point to uninitialized caller memory (write-only via [`OutSlot`]).
    Init(OutSlot<'a, B>),
    /// Live target: verified initialized caller state mutated in place via [`MutRef`].
    Live(MutRef<'a, B>),
}

/// Validates non-null, alignment, and `max_bytes` / `isize::MAX` bounds BEFORE forming `&'a [T]`.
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
    // SAFETY: Non-null, alignment, `max_bytes`, and `isize::MAX` bounds were verified above
    // before constructing the slice; caller guarantees `len` readable initialized elements.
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

/// Borrowed `(params, bank_target, result_out)` tuple returned by [`acquire_bank_io`].
pub(crate) type BankIo<'a, B, P, R> = (InRef<'a, P>, BankTarget<'a, B>, OutSlot<'a, R>);

/// Unified boundary acquisition for all 3 in-place state-bank C-ABI exports (`TraceBank`,
/// `BoundBank`, `PendingMap`): checks null/align/pairwise disjointness, reads versioned `params`,
/// validates `result_out` (`versioned_out`), invokes caller's `validate_op_is_init` BEFORE ever
/// touching `bank_inout`, and yields `BankTarget::Init` or `BankTarget::Live`.
///
/// # Safety
/// Caller upholds the C-ABI non-aliasing and storage-validity contract for `bank_inout`,
/// `params`, and `result_out` (`bank_inout` need only be writable when `validate_op_is_init`
/// returns `Ok(true)`, and initialized when it returns `Ok(false)`).
#[allow(unsafe_code)]
pub(crate) unsafe fn acquire_bank_io<'a, B, P, R>(
    bank_inout: *mut B,
    params: *const P,
    result_out: *mut R,
    versioned_out: bool,
    validate_op_is_init: impl FnOnce(&P) -> Result<bool, LmnkStatus>,
) -> Result<BankIo<'a, B, P, R>, LmnkStatus> {
    check_ptr_align(bank_inout)?;
    check_ptr_align(params)?;
    check_ptr_align(result_out)?;
    if ranges_overlap(
        bank_inout.addr(),
        size_of::<B>(),
        params.addr(),
        size_of::<P>(),
    ) || ranges_overlap(
        bank_inout.addr(),
        size_of::<B>(),
        result_out.addr(),
        size_of::<R>(),
    ) || ranges_overlap(
        result_out.addr(),
        size_of::<R>(),
        params.addr(),
        size_of::<P>(),
    ) {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    // SAFETY: Non-null, alignment, and pairwise disjointness verified above; `from_raw_checked`
    // checks leading `struct_size` before dereferencing full structs, and `bank_inout` is only
    // converted to `MutRef` after `validate_op_is_init` confirms a valid non-INIT operation.
    unsafe {
        let p_ref = InRef::from_raw_checked(params, true)?;
        let out_slot = OutSlot::from_raw_checked(result_out, versioned_out)?;
        let is_init = validate_op_is_init(p_ref.get())?;
        let target = if is_init {
            BankTarget::Init(OutSlot::from_raw_checked(bank_inout, false)?)
        } else {
            BankTarget::Live(MutRef::from_raw(bank_inout)?)
        };
        Ok((p_ref, target, out_slot))
    }
}

/// Validates and borrows `section_count` [`LmnkSectionInput`] descriptors and their bounded byte
/// payloads into `stack_sections`, enforcing `MAX_CONTAINER_SECTIONS`, `MAX_CONTAINER_BYTES`,
/// alignment, and pairwise disjointness from `out_range` / `written_range` BEFORE forming slices.
///
/// # Safety
/// When `section_count > 0`, caller guarantees `sections` references `section_count` valid
/// [`LmnkSectionInput`] descriptors whose `payload` pointers reference `payload_len` readable
/// bytes valid for `'a`.
#[allow(unsafe_code)]
pub(crate) unsafe fn read_section_inputs<'a>(
    sections: *const LmnkSectionInput,
    section_count: usize,
    out_range: Option<(usize, usize)>,
    written_range: (usize, usize),
    stack_sections: &mut [SectionInput<'a>; MAX_CONTAINER_SECTIONS as usize],
) -> Result<(), LmnkStatus> {
    if section_count > (MAX_CONTAINER_SECTIONS as usize) {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    if section_count == 0 {
        if !sections.is_null() && !sections.is_aligned() {
            return Err(LMNK_ERR_ALIGNMENT);
        }
        return Ok(());
    }
    check_ptr_align(sections)?;
    let sections_bytes = section_count.saturating_mul(size_of::<LmnkSectionInput>());
    if out_range.is_some_and(|(oa, oc)| ranges_overlap(oa, oc, sections.addr(), sections_bytes))
        || ranges_overlap(
            written_range.0,
            written_range.1,
            sections.addr(),
            sections_bytes,
        )
    {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    let max_desc_bytes = (MAX_CONTAINER_SECTIONS as usize) * size_of::<LmnkSectionInput>();
    // SAFETY: Non-null, alignment, count <= MAX_CONTAINER_SECTIONS, and disjointness verified
    // above; each payload is bounded by `MAX_CONTAINER_BYTES` before `read_slice_bounded`.
    unsafe {
        let raw_sections = read_slice_bounded(
            sections,
            section_count,
            max_desc_bytes,
            LMNK_ERR_INVALID_ARGUMENT,
        )?;
        let mut total_payload_bytes = 0usize;
        let mut i = 0usize;
        while i < section_count {
            let entry = raw_sections[i];
            if entry.reserved != 0 || entry.payload_len == 0 {
                return Err(LMNK_ERR_INVALID_ARGUMENT);
            }
            if entry.payload_len > MAX_CONTAINER_BYTES {
                return Err(LMNK_ERR_INVALID_ARGUMENT);
            }
            total_payload_bytes = total_payload_bytes.saturating_add(entry.payload_len);
            if total_payload_bytes > MAX_CONTAINER_BYTES {
                return Err(LMNK_ERR_INVALID_ARGUMENT);
            }
            check_ptr_align(entry.payload)?;
            if out_range.is_some_and(|(oa, oc)| {
                ranges_overlap(oa, oc, entry.payload.addr(), entry.payload_len)
            }) || ranges_overlap(
                written_range.0,
                written_range.1,
                entry.payload.addr(),
                entry.payload_len,
            ) {
                return Err(LMNK_ERR_INVALID_ARGUMENT);
            }
            let payload = read_slice_bounded(
                entry.payload,
                entry.payload_len,
                MAX_CONTAINER_BYTES,
                LMNK_ERR_INVALID_ARGUMENT,
            )?;
            stack_sections[i] = SectionInput {
                kind: entry.kind,
                flags: entry.flags,
                payload,
            };
            i += 1;
        }
    }
    Ok(())
}
