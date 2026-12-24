// name: substrate/interpretation/ffi/src/ffi_ptr.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sole thin-shell module in `substrate/interpretation/ffi/src/` permitted to perform raw pointer
//! dereferencing, slice reconstruction, and bidirectional Prefix-Compat byte access (`EA-03`).
//!
//! Confines ALL raw pointer operations to strictly `3` audited `unsafe` blocks using strict
//! provenance (`pointer::is_aligned()`, `pointer::addr()`, zero `c_void`, zero `transmute`, zero
//! `assume_init`, zero `copy_nonoverlapping`, zero `write_bytes`, zero heap allocation):
//! 1. [`read_slice_bounded`] (immutable slice, unversioned POD, versioned `struct_size` head, and
//!    Prefix-Compat raw input byte reads)
//! 2. [`raw_mut_uninit_bytes`] (write-only `&mut [MaybeUninit<u8>]` backing both [`OutPrefixSlot`]
//!    and [`OutBuf`] without ever reading uninitialized caller memory)
//! 3. [`MutRef::from_raw_disjoint`] (initialized in-out POD borrow for zero-copy in-place state
//!    banks and kernel state)

use core::marker::PhantomData;
use core::mem::{MaybeUninit, align_of, size_of};

use liminika_core::MAX_CONTAINER_BYTES;
use liminika_kernel::{
    DECAY_SHIFT_MAX, KERNEL_MODE_RESIDUAL, KERNEL_MODE_STRICT, KernelMode, KernelPolicy, MAX_LANES,
    PhysicalBoundSpec, ResidualPolicy, SpaceTopology, ValidatedTopologyRef,
};
use liminika_liminal::{MAX_PORTS, POLICY_TAG_KNOWN_MASK, Q7_MAX, Q15_UNIT, RESTRICT_KNOWN_MASK};

use crate::types::{
    LMNK_BOUND_BANK_MAX_AXES, LMNK_BOUND_OP_INIT, LMNK_BOUND_OP_OBSERVE, LMNK_ERR_ALIGNMENT,
    LMNK_ERR_INVALID_ARGUMENT, LMNK_ERR_NULL_POINTER, LMNK_ERR_POINTER_OVERLAP,
    LMNK_ERR_POLICY_INVALID, LMNK_ERR_STRUCT_SIZE, LMNK_ERR_TOPOLOGY_INVALID, LMNK_TRACE_OP_DECAY,
    LMNK_TRACE_OP_DEPOSIT, LMNK_TRACE_OP_INIT, LMNK_TRACE_OP_RECALL, LmnkBoundBankObserveParams,
    LmnkKernelPolicy, LmnkKernelStepParams, LmnkSectionInput, LmnkShadowSelectParams, LmnkStatus,
    LmnkTraceBankStepParams, MAX_VERSIONED_POD_BYTES, OutSlotWrite, PrefixPod,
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

/// Validates non-null, alignment, and `MIN_PREFIX_SIZE` disjointness for a versioned input POD
/// and returns its leading `u32` `struct_size` pointer for audited reading via
/// [`read_slice_bounded`].
#[inline]
pub(crate) fn prefix_const_head_ptr<T: PrefixPod>(
    ptr: *const T,
    disjoint_ranges: &[(usize, usize)],
) -> Result<*const u32, LmnkStatus> {
    check_ptr_align(ptr)?;
    check_disjoint((ptr.addr(), T::MIN_PREFIX_SIZE), disjoint_ranges)?;
    debug_assert!(size_of::<T>() >= PREFIX_HEAD_BYTES);
    debug_assert!(align_of::<T>() >= align_of::<u32>());
    Ok(ptr.cast::<u32>())
}

/// Casts an already-validated const POD pointer to `*const u8` (provenance-preserving).
#[inline(always)]
pub(crate) fn prefix_const_bytes_ptr<T>(ptr: *const T) -> *const u8 {
    ptr.cast::<u8>()
}

/// Returns the integer address of a const pointer (provenance-aware, for `EA-03` call sites).
#[inline(always)]
pub(crate) fn const_ptr_addr<T>(ptr: *const T) -> usize {
    ptr.addr()
}

/// Returns the integer address of a mutable pointer (provenance-aware, for `EA-03` call sites).
#[inline(always)]
pub(crate) fn mut_ptr_addr<T>(ptr: *mut T) -> usize {
    ptr.addr()
}

/// Casts an already-validated mutable POD pointer to `*mut u8` (provenance-preserving).
#[inline(always)]
pub(crate) fn out_bytes_ptr<T>(ptr: *mut T) -> *mut u8 {
    ptr.cast::<u8>()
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
/// [`LMNK_ERR_POINTER_OVERLAP`] on any overlap.
#[inline]
pub(crate) fn check_disjoint(
    candidate: (usize, usize),
    others: &[(usize, usize)],
) -> Result<(), LmnkStatus> {
    for &(oa, ob) in others {
        if ranges_overlap(candidate.0, candidate.1, oa, ob) {
            return Err(LMNK_ERR_POINTER_OVERLAP);
        }
    }
    Ok(())
}

/// Validates the single-element `struct_size` head read at `ptr` against Prefix-Compat bounds
/// `[MIN_PREFIX_SIZE, size_of::<T>() + 256]` and full `caller_size`-width disjointness.
#[inline]
pub(crate) fn validate_prefix_size<T: PrefixPod>(
    ptr_addr: usize,
    head: &[u32],
    disjoint_ranges: &[(usize, usize)],
) -> Result<usize, LmnkStatus> {
    if head.len() != 1 || head.as_ptr().addr() != ptr_addr {
        return Err(LMNK_ERR_STRUCT_SIZE);
    }
    let caller_size = head[0] as usize;
    if caller_size < T::MIN_PREFIX_SIZE || caller_size > max_prefix_size::<T>() {
        return Err(LMNK_ERR_STRUCT_SIZE);
    }
    check_disjoint((ptr_addr, caller_size), disjoint_ranges)?;
    Ok(caller_size)
}

/// Returns the `(addr, byte_len)` span of an acquired [`OutPrefixSlot`].
#[inline(always)]
pub(crate) fn out_slot_range<T>(slot: &OutPrefixSlot<'_, T>) -> (usize, usize) {
    (slot.raw.as_ptr().addr(), slot.raw.len())
}

/// Returns the `(addr, byte_len)` span of an optional [`OutPrefixSlot`] (`(0, 0)` when `None`).
#[inline(always)]
pub(crate) fn opt_out_slot_range<T>(slot: &Option<OutPrefixSlot<'_, T>>) -> (usize, usize) {
    match slot {
        Some(s) => out_slot_range(s),
        None => (0, 0),
    }
}

/// Validates reserved bytes, non-zero per-section lengths, cumulative `MAX_CONTAINER_BYTES` cap,
/// and payload pointer non-null/alignment across all `raw_sections` BEFORE checking disjointness
/// so cumulative oversized requests fail deterministically with [`LMNK_ERR_INVALID_ARGUMENT`]
/// regardless of stack address layout.
#[inline]
pub(crate) fn validate_section_entries_bounds(
    raw_sections: &[LmnkSectionInput],
) -> Result<(), LmnkStatus> {
    let mut total_payload_bytes = 0usize;
    let mut i = 0usize;
    while i < raw_sections.len() {
        let entry = raw_sections[i];
        if entry.reserved != 0 || entry.payload_len == 0 || entry.payload_len > MAX_CONTAINER_BYTES
        {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }
        total_payload_bytes = total_payload_bytes.saturating_add(entry.payload_len);
        if total_payload_bytes > MAX_CONTAINER_BYTES {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }
        check_ptr_align(entry.payload)?;
        i += 1;
    }
    Ok(())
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

/// Safely decodes a `struct_size`-prefixed input byte slice via bidirectional Prefix-Compat (`0 unsafe`):
/// - **Case A (`caller_size < size_of::<T>()`)**: missing tail bytes default to zero (`Zero-Is-Safest`).
/// - **Case B (`caller_size > size_of::<T>()`)**: rejects any non-zero byte in `size_of::<T>()..caller_size`
///   with [`LMNK_ERR_INVALID_ARGUMENT`].
#[inline]
pub(crate) fn decode_prefix_input<T: PrefixPod>(raw: &[u8]) -> Result<T, LmnkStatus> {
    let dll_size = size_of::<T>();
    debug_assert!(dll_size <= MAX_VERSIONED_POD_BYTES);
    let actual = raw.len();
    if actual < T::MIN_PREFIX_SIZE || actual > max_prefix_size::<T>() {
        return Err(LMNK_ERR_STRUCT_SIZE);
    }
    if actual > dll_size && raw[dll_size..].iter().any(|&b| b != 0) {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    let mut padded = [0u8; MAX_VERSIONED_POD_BYTES];
    let copy_len = actual.min(dll_size);
    padded[..copy_len].copy_from_slice(&raw[..copy_len]);
    Ok(T::decode_le_bytes(&padded[..dll_size]))
}

/// Exact byte size of `LmnkShadowSelectParams` (`80 B`).
pub(crate) const SHADOW_SELECT_PARAMS_BYTES: usize = size_of::<LmnkShadowSelectParams>();

/// Safely validates and copies a `struct_size`-prefixed [`LmnkShadowSelectParams`] byte slice into
/// caller-owned 80-byte RAII scratch storage `dst` (`0 unsafe`, `0` by-value struct return copies).
///
/// Enforces bidirectional Prefix-Compat (`MIN_PREFIX_SIZE..=80 + 256`) and rejects any non-zero
/// unknown tail byte beyond `80 B` with [`LMNK_ERR_INVALID_ARGUMENT`].
#[inline]
pub(crate) fn copy_shadow_select_bytes_into(
    raw: &[u8],
    dst: &mut [u8; SHADOW_SELECT_PARAMS_BYTES],
) -> Result<(), LmnkStatus> {
    let dll_size = SHADOW_SELECT_PARAMS_BYTES;
    let actual = raw.len();
    if actual < LmnkShadowSelectParams::MIN_PREFIX_SIZE
        || actual > max_prefix_size::<LmnkShadowSelectParams>()
    {
        return Err(LMNK_ERR_STRUCT_SIZE);
    }
    if actual > dll_size && raw[dll_size..].iter().any(|&b| b != 0) {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    let copy_len = actual.min(dll_size);
    dst[..copy_len].copy_from_slice(&raw[..copy_len]);
    if copy_len < dll_size {
        dst[copy_len..].fill(0);
    }
    Ok(())
}

/// Safe zero-`unsafe` `TraceBank` parameter validation invoked strictly BEFORE acquiring a live
/// `MutRef` over `bank_inout`.
pub(crate) fn validate_trace_params(p: &LmnkTraceBankStepParams) -> Result<(), LmnkStatus> {
    if p.reserved != [0; 3] || p.reserved_tail != 0 {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    match p.op {
        LMNK_TRACE_OP_INIT => Ok(()),
        LMNK_TRACE_OP_DEPOSIT => {
            if (p.policy_tag & !POLICY_TAG_KNOWN_MASK) != 0
                || (p.restrict_mask & !RESTRICT_KNOWN_MASK) != 0
                || p.amount_q7 > Q7_MAX
                || p.floor_q7 > Q7_MAX
            {
                return Err(LMNK_ERR_INVALID_ARGUMENT);
            }
            Ok(())
        }
        LMNK_TRACE_OP_RECALL => {
            if p.threshold_q7 > Q7_MAX
                || p.emit_cost_q7 > Q7_MAX
                || (p.forbid_tags & !POLICY_TAG_KNOWN_MASK) != 0
                || (p.forbid_restrict & !RESTRICT_KNOWN_MASK) != 0
            {
                return Err(LMNK_ERR_INVALID_ARGUMENT);
            }
            Ok(())
        }
        LMNK_TRACE_OP_DECAY => {
            if p.decay_shift == 0 || p.decay_shift > DECAY_SHIFT_MAX {
                return Err(LMNK_ERR_INVALID_ARGUMENT);
            }
            Ok(())
        }
        _ => Err(LMNK_ERR_INVALID_ARGUMENT),
    }
}

const ZERO_BOUND_SPEC_FFI: PhysicalBoundSpec = PhysicalBoundSpec {
    ceiling_q15: 0,
    floor_q15: 0,
    ema_shift: 0,
    recovery_q7: 0,
    min_headroom_q7: 0,
    reserved: 0,
};

/// Safe zero-`unsafe` `BoundBank` parameter validation invoked strictly BEFORE acquiring a live
/// `MutRef` over `bank_inout`, separating reserved/argument errors (`-1`) from policy
/// range/combination errors (`LMNK_ERR_POLICY_INVALID = -14`).
pub(crate) fn validate_bound_params(p: &LmnkBoundBankObserveParams) -> Result<(), LmnkStatus> {
    if p.reserved != [0; 3] || p.reserved_pad != [0; 3] || p.reserved_tail != 0 {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    let mut s = 0usize;
    while s < LMNK_BOUND_BANK_MAX_AXES {
        if p.specs[s].reserved != 0 {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }
        s += 1;
    }
    match p.op {
        LMNK_BOUND_OP_INIT => {
            let n = p.axis_count as usize;
            if n == 0 || n > LMNK_BOUND_BANK_MAX_AXES || p.fault_mask != 0 {
                return Err(LMNK_ERR_INVALID_ARGUMENT);
            }
            let mut i = 0usize;
            while i < n {
                if !p.specs[i].is_valid() {
                    return Err(LMNK_ERR_POLICY_INVALID);
                }
                if p.samples_q15[i] > Q15_UNIT {
                    return Err(LMNK_ERR_INVALID_ARGUMENT);
                }
                i += 1;
            }
            while i < LMNK_BOUND_BANK_MAX_AXES {
                if p.specs[i] != ZERO_BOUND_SPEC_FFI || p.samples_q15[i] != 0 {
                    return Err(LMNK_ERR_INVALID_ARGUMENT);
                }
                i += 1;
            }
            Ok(())
        }
        LMNK_BOUND_OP_OBSERVE => Ok(()),
        _ => Err(LMNK_ERR_INVALID_ARGUMENT),
    }
}

/// Safe zero-`unsafe` `LmnkKernelPolicy` decoder separating reserved-byte violations (`-1`) from
/// domain policy range/mode/clause violations (`LMNK_ERR_POLICY_INVALID = -14`).
pub(crate) fn decode_kernel_policy(raw: &LmnkKernelPolicy) -> Result<KernelPolicy, LmnkStatus> {
    if raw.reserved != [0; 7]
        || raw.reserved_tail != 0
        || raw.bound_spec.reserved != 0
        || raw.contact_lens.reserved != 0
    {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    let mode = match raw.residual.mode {
        KERNEL_MODE_STRICT => KernelMode::Strict,
        KERNEL_MODE_RESIDUAL => KernelMode::Residual,
        _ => return Err(LMNK_ERR_POLICY_INVALID),
    };
    let residual = ResidualPolicy::new(
        mode,
        raw.residual.decay_shift,
        raw.residual.emit_cost_q7,
        raw.residual.floor_q7,
    );
    let mut c = 0usize;
    while c < raw.junction_policy.tag_clauses.len() {
        if !raw.junction_policy.tag_clauses[c].is_valid() {
            return Err(LMNK_ERR_POLICY_INVALID);
        }
        c += 1;
    }
    let policy = KernelPolicy {
        bound_spec: raw.bound_spec,
        residual,
        contact_lens: raw.contact_lens,
        junction_policy: raw.junction_policy,
        step_budget_limit: raw.step_budget_limit,
    };
    if !policy.is_valid() {
        return Err(LMNK_ERR_POLICY_INVALID);
    }
    Ok(policy)
}

/// Safe zero-`unsafe` `lmnk_kernel_step` pre-borrow validator enforcing the unified priority order
/// (policy `-14` -> topology `-11` -> step args / wire observations / scope `-1`) strictly BEFORE
/// forming `&mut KernelState`.
pub(crate) fn validate_kernel_step_pre_borrow<'a>(
    topo: &'a SpaceTopology,
    policy_val: &LmnkKernelPolicy,
    step_params: &LmnkKernelStepParams,
) -> Result<(ValidatedTopologyRef<'a>, KernelPolicy), LmnkStatus> {
    let decoded_policy = decode_kernel_policy(policy_val)?;
    if step_params.reserved != 0
        || step_params.reserved_tail != 0
        || step_params.external_fault > 1
        || step_params.load_sample_q15 > Q15_UNIT
    {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    let mut l = 0usize;
    while l < MAX_LANES {
        if step_params.lane_scores_q7[l] > Q7_MAX {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }
        l += 1;
    }
    let mut p = 0usize;
    while p < MAX_PORTS {
        if !step_params.observations[p].is_wire_valid() {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }
        p += 1;
    }
    let Ok(validated_topo) = ValidatedTopologyRef::try_from_ref(topo) else {
        return Err(LMNK_ERR_TOPOLOGY_INVALID);
    };
    if !step_params
        .scope
        .is_valid(validated_topo.inner().valid_port_mask)
    {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    Ok((validated_topo, decoded_policy))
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

/// Validated exclusive write-only output slot over `&'a mut [MaybeUninit<u8>]` supporting both
/// fixed-size unversioned PODs and bidirectional Prefix-Compat `struct_size` PODs (`0 unsafe` on
/// write, `0` reads of uninitialized tail bytes, strict Error Atomicity).
pub(crate) struct OutPrefixSlot<'a, T> {
    raw: &'a mut [MaybeUninit<u8>],
    versioned: bool,
    _marker: PhantomData<&'a mut T>,
}

impl<'a, T> OutPrefixSlot<'a, T> {
    /// Wraps a previously validated unversioned mutable uninit byte slice of length `size_of::<T>()`.
    #[inline(always)]
    pub(crate) fn from_unversioned_bytes(raw: &'a mut [MaybeUninit<u8>]) -> Self {
        debug_assert_eq!(raw.len(), size_of::<T>());
        Self {
            raw,
            versioned: false,
            _marker: PhantomData,
        }
    }

    /// Wraps a previously validated versioned mutable uninit byte slice of length `caller_size`.
    #[inline(always)]
    pub(crate) fn from_versioned_bytes(raw: &'a mut [MaybeUninit<u8>]) -> Self {
        Self {
            raw,
            versioned: true,
            _marker: PhantomData,
        }
    }

    /// Writes a pre-encoded little-endian versioned byte buffer (`buf.len() == size_of::<T>()`)
    /// directly into the validated output slot (`0 unsafe`, `0` by-value POD struct move),
    /// stamping `struct_size` at `buf[0..4]` and zero-filling any forward-extension tail.
    #[inline]
    pub(crate) fn write_versioned_le_bytes(self, buf: &mut [u8]) {
        let dll_size = size_of::<T>();
        debug_assert!(self.versioned);
        debug_assert_eq!(buf.len(), dll_size);
        let caller_size = self.raw.len();
        let write_len = caller_size.min(dll_size);
        buf[0..4].copy_from_slice(&(write_len as u32).to_le_bytes());
        self.raw[..write_len].write_copy_of_slice(&buf[..write_len]);
        if caller_size > dll_size {
            self.raw[dll_size..].fill(MaybeUninit::new(0));
        }
    }
}

impl<T: OutSlotWrite> OutPrefixSlot<'_, T> {
    /// Writes `val` into the validated uninitialized byte slot (`0 unsafe`):
    /// - Unversioned: encodes exact `size_of::<T>()` little-endian bytes.
    /// - Versioned Case A (`caller_size <= size_of::<T>()`): stamps `struct_size = caller_size`
    ///   and writes strictly `caller_size` bytes.
    /// - Versioned Case B (`caller_size > size_of::<T>()`): stamps `struct_size = size_of::<T>()`,
    ///   writes `size_of::<T>()` bytes, and zero-fills `size_of::<T>()..caller_size`.
    #[inline]
    pub(crate) fn write(self, mut val: T) {
        let dll_size = size_of::<T>();
        let caller_size = self.raw.len();
        let write_len = caller_size.min(dll_size);
        if self.versioned {
            val.stamp_prefix_size(write_len as u32);
        }
        val.encode_le_prefix(&mut self.raw[..write_len]);
        if caller_size > dll_size {
            self.raw[dll_size..].fill(MaybeUninit::new(0));
        }
    }
}

/// Validated caller-owned uninitialized byte output buffer that remains completely untouched until
/// [`Self::take_uninit`] is explicitly invoked after all input checks succeed (`0 unsafe`).
pub(crate) struct OutBuf<'a> {
    raw: &'a mut [MaybeUninit<u8>],
}

impl<'a> OutBuf<'a> {
    /// Wraps a validated mutable uninitialized byte slice from [`raw_mut_uninit_bytes`].
    #[inline(always)]
    pub(crate) fn from_uninit_bytes(raw: &'a mut [MaybeUninit<u8>]) -> Self {
        Self { raw }
    }

    /// Slices out the exact `len` uninitialized output bytes (`len <= capacity && len <= max_bytes`).
    #[inline]
    pub(crate) fn take_uninit(
        self,
        len: usize,
        max_bytes: usize,
    ) -> Result<&'a mut [MaybeUninit<u8>], LmnkStatus> {
        if len > self.raw.len() || len > max_bytes || len > (isize::MAX as usize) {
            return Err(LMNK_ERR_INVALID_ARGUMENT);
        }
        Ok(&mut self.raw[..len])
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

/// Validates non-null, byte-length cap (`max_bytes` and `isize::MAX`), and disjointness BEFORE
/// forming `&'a mut [MaybeUninit<u8>]` (never reads or assumes initialization of caller storage).
///
/// # Safety
/// Caller must guarantee `len` exclusively writable bytes at `ptr` valid for `'a` and disjoint
/// from all other active borrows.
#[inline]
#[allow(unsafe_code)]
pub(crate) unsafe fn raw_mut_uninit_bytes<'a>(
    ptr: *mut u8,
    len: usize,
    max_bytes: usize,
    disjoint_ranges: &[(usize, usize)],
) -> Result<&'a mut [MaybeUninit<u8>], LmnkStatus> {
    check_ptr_align(ptr)?;
    if len > max_bytes || len > (isize::MAX as usize) {
        return Err(LMNK_ERR_INVALID_ARGUMENT);
    }
    check_disjoint((ptr.addr(), len), disjoint_ranges)?;
    // SAFETY: Non-null, `max_bytes`, `isize::MAX`, and disjointness were verified above;
    // `MaybeUninit<u8>` imposes no initialization precondition on caller storage.
    Ok(unsafe { core::slice::from_raw_parts_mut(ptr.cast::<MaybeUninit<u8>>(), len) })
}

/// Validates alignment for `T` and returns `&'a mut [MaybeUninit<u8>]` for an unversioned output
/// slot (`size_of::<T>()` bytes) via [`raw_mut_uninit_bytes`].
#[inline]
pub(crate) fn check_out_unversioned_ptr<T>(
    ptr: *mut T,
    disjoint_ranges: &[(usize, usize)],
) -> Result<(*mut u8, usize), LmnkStatus> {
    check_ptr_align(ptr)?;
    let len = size_of::<T>();
    check_disjoint((ptr.addr(), len), disjoint_ranges)?;
    Ok((ptr.cast::<u8>(), len))
}

/// Safe free-function wrapper constructing a versioned [`OutPrefixSlot`] (for `EA-03` call-site clarity).
#[inline]
pub(crate) fn out_slot_versioned<'a, T>(bytes: &'a mut [MaybeUninit<u8>]) -> OutPrefixSlot<'a, T> {
    OutPrefixSlot::from_versioned_bytes(bytes)
}

/// Safe free-function wrapper constructing an unversioned [`OutPrefixSlot`] (for `EA-03` call-site clarity).
#[inline]
pub(crate) fn out_slot_unversioned<'a, T>(
    bytes: &'a mut [MaybeUninit<u8>],
) -> OutPrefixSlot<'a, T> {
    OutPrefixSlot::from_unversioned_bytes(bytes)
}

/// Safe free-function wrapper constructing an [`OutBuf`] (for `EA-03` call-site clarity).
#[inline]
pub(crate) fn out_buf_from_uninit<'a>(bytes: &'a mut [MaybeUninit<u8>]) -> OutBuf<'a> {
    OutBuf::from_uninit_bytes(bytes)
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

        fn decode_le_bytes(b: &[u8]) -> Self {
            Self {
                struct_size: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                a: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
                b: u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
                c_v11_tail: u64::from_le_bytes([
                    b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23],
                ]),
            }
        }
    }

    impl OutSlotWrite for SynthV11Pod {
        fn stamp_prefix_size(&mut self, size: u32) {
            self.struct_size = size;
        }

        fn encode_le_prefix(&self, dst: &mut [MaybeUninit<u8>]) {
            let mut buf = [0u8; size_of::<Self>()];
            buf[0..4].copy_from_slice(&self.struct_size.to_le_bytes());
            buf[4..8].copy_from_slice(&self.a.to_le_bytes());
            buf[8..16].copy_from_slice(&self.b.to_le_bytes());
            buf[16..24].copy_from_slice(&self.c_v11_tail.to_le_bytes());
            dst.write_copy_of_slice(&buf[..dst.len()]);
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SynthV12OversizedPod {
        head: SynthV11Pod,
        future_tail: [u8; 8],
    }

    #[allow(unsafe_code)]
    unsafe fn test_read_prefix<T: PrefixPod>(
        ptr: *const T,
        disjoint: &[(usize, usize)],
    ) -> Result<T, LmnkStatus> {
        let hp = prefix_const_head_ptr(ptr, disjoint)?;
        // SAFETY: Test helper delegates to audited `read_slice_bounded`.
        let head = unsafe {
            read_slice_bounded(hp, 1, PREFIX_HEAD_BYTES, LMNK_ERR_STRUCT_SIZE, disjoint)
        }?;
        let caller_size = validate_prefix_size::<T>(ptr.addr(), head, disjoint)?;
        // SAFETY: `caller_size` bounds and disjointness verified above.
        let raw = unsafe {
            read_slice_bounded(
                prefix_const_bytes_ptr(ptr),
                caller_size,
                max_prefix_size::<T>(),
                LMNK_ERR_STRUCT_SIZE,
                disjoint,
            )
        }?;
        decode_prefix_input::<T>(raw)
    }

    #[allow(unsafe_code)]
    unsafe fn test_out_slot<'a, T: PrefixPod>(
        ptr: *mut T,
        disjoint: &[(usize, usize)],
    ) -> Result<OutPrefixSlot<'a, T>, LmnkStatus> {
        let hp = prefix_head_ptr(ptr, disjoint)?;
        // SAFETY: Test helper delegates to audited `read_slice_bounded` and `raw_mut_uninit_bytes`.
        let head = unsafe {
            read_slice_bounded(hp, 1, PREFIX_HEAD_BYTES, LMNK_ERR_STRUCT_SIZE, disjoint)
        }?;
        let caller_size = validate_prefix_size::<T>(ptr.addr(), head, disjoint)?;
        // SAFETY: `caller_size` bounds and disjointness verified above.
        let raw = unsafe {
            raw_mut_uninit_bytes(
                out_bytes_ptr(ptr),
                caller_size,
                max_prefix_size::<T>(),
                disjoint,
            )
        }?;
        Ok(OutPrefixSlot::from_versioned_bytes(raw))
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
        // SAFETY: `old_in` is a valid initialized 16 B allocation; reader reads strictly 16 B.
        let decoded_a = unsafe { test_read_prefix((&raw const old_in).cast::<SynthV11Pod>(), &[]) }
            .expect("Case A 16 B input must succeed");
        assert_eq!(decoded_a.a, 0x1122_3344);
        assert_eq!(decoded_a.b, 0x5566_7788_99AA_BBCC);
        assert_eq!(decoded_a.c_v11_tail, 0);

        // Case A Output (old v1.0 16 B uninitialized output buffer -> new v1.1 24 B DLL):
        // only leading `struct_size = 16` is initialized; DLL writes strictly 16 B without UB.
        let mut old_out = MaybeUninit::<SynthV10Pod>::uninit();
        // SAFETY: Writing only the leading 4-byte `struct_size` inside `old_out`.
        unsafe {
            old_out.as_mut_ptr().cast::<u32>().write(16u32);
        }
        // SAFETY: `old_out` has 16 exclusive writable bytes with `struct_size = 16` initialized.
        let slot_a = unsafe { test_out_slot(old_out.as_mut_ptr().cast::<SynthV11Pod>(), &[]) }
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
        let decoded_b = unsafe { test_read_prefix((&raw const new_in).cast::<SynthV11Pod>(), &[]) }
            .expect("Case B zero-tail 32 B input must succeed");
        assert_eq!(decoded_b.c_v11_tail, 11);

        new_in.future_tail[7] = 1;
        // SAFETY: `new_in` is initialized; non-zero tail byte must fail closed.
        let err_b = unsafe { test_read_prefix((&raw const new_in).cast::<SynthV11Pod>(), &[]) };
        assert_eq!(err_b.err(), Some(LMNK_ERR_INVALID_ARGUMENT));

        // Case B Output (new v1.2 32 B uninitialized output buffer -> older v1.1 24 B DLL):
        // stamps `struct_size = 24`, writes 24 B, and zero-fills tail bytes 24..32.
        let mut new_out = MaybeUninit::<SynthV12OversizedPod>::uninit();
        // SAFETY: Initialize only leading 4-byte `struct_size = 32`.
        unsafe {
            new_out.as_mut_ptr().cast::<u32>().write(32u32);
        }
        // SAFETY: `new_out` has 32 writable bytes with leading `struct_size = 32`.
        let slot_b = unsafe { test_out_slot(new_out.as_mut_ptr().cast::<SynthV11Pod>(), &[]) }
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
            unsafe { test_out_slot(&mut sentinel_out, &[]) }.err(),
            Some(LMNK_ERR_STRUCT_SIZE)
        );
        assert_eq!(sentinel_out.a, 0xAA);
        assert_eq!(sentinel_out.b, 0xBB);
        assert_eq!(sentinel_out.c_v11_tail, 0xCC);

        sentinel_out.struct_size = (size_of::<SynthV11Pod>() + MAX_PREFIX_TAIL_SLACK + 1) as u32;
        assert_eq!(
            // SAFETY: Testing oversized `struct_size > size_of + 256`.
            unsafe { test_out_slot(&mut sentinel_out, &[]) }.err(),
            Some(LMNK_ERR_STRUCT_SIZE)
        );
        assert_eq!(sentinel_out.a, 0xAA);

        // Overlap detected across full `caller_size` (32 B), even at offset 28 (> dll_size 24 B).
        let base_addr = (&raw const new_in).addr();
        let tail_overlap = (base_addr + 28, 4);
        new_in.future_tail = [0u8; 8];
        // SAFETY: Testing caller_size-width overlap rejection before reading tail bytes.
        let overlap_res =
            unsafe { test_read_prefix((&raw const new_in).cast::<SynthV11Pod>(), &[tail_overlap]) };
        assert_eq!(overlap_res.err(), Some(LMNK_ERR_POINTER_OVERLAP));
    }
}
