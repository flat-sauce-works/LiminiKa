// name: substrate/interpretation/ffi/tests/ffi_error_matrix.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exhaustive fail-closed error-path matrix covering all 18 `0x0000_0B00` C-ABI exports under
//! Strict Provenance Miri (`-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance`):
//! - Individual `NULL` rejection on every required pointer + optional `decision_out == NULL` pass
//! - Provenance-preserving `+1` / sub-aligned raw byte-buffer misalignment (`LMNK_ERR_ALIGNMENT`)
//! - Aligned partial byte-range overlap across every mutable/input pair (`ranges_overlap`)
//! - `struct_size` rejection (`0`, `size - 1`, `size + 257`) across all 13 versioned POD structs
//!   plus Case B Prefix-Compat zero/non-zero tail checks
//! - Strict `reserved != 0`, Q15/Q7 bounds, `BoundBank` tail zeroing, oversized container caps,
//!   and byte-exact FFI error atomicity preserving caller outputs/inouts on every error path.

use core::ffi::CStr;
use core::mem::{align_of, size_of};
use core::ptr;

use liminika_core::{
    Aligned64, BoundSummary, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE,
    CONTAINER_FLAG_SNAPSHOT, CONTAINER_PROFILE_STATE, MAX_CONTAINER_BYTES,
    SECTION_KIND_KERNEL_STATE,
};
use liminika_ffi::*;
use liminika_kernel::{
    ContactLens, JunctionPolicy, KERNEL_MODE_STRICT, KernelState, LANE_FLAG_BYPASS_OK, LaneSpec,
    PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LacunaRuleTable, POLICY_TAG_LOCAL_ONLY,
    POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, PolicyTag, PortObservation, Q7_MAX, Q7_UNIT,
    Q15_UNIT, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED,
    SHADOW_BRANCH_FLAG_CONFINED, SHADOW_BRANCH_FLAG_MASKED, SHADOW_BRANCH_FLAG_VETOED,
    SHADOW_ZONE_CONFINED, SHADOW_ZONE_PUBLIC_ONLY, ScopeFrame, ScopeMasks, TagClause,
};

type MutFn<T> = fn(&mut T);

const E_OK: i32 = LMNK_OK;
const E_ARG: i32 = LMNK_ERR_INVALID_ARGUMENT;
const E_NULL: i32 = LMNK_ERR_NULL_POINTER;
const E_ALIGN: i32 = LMNK_ERR_ALIGNMENT;
const E_SIZE: i32 = LMNK_ERR_STRUCT_SIZE;
const E_OV: i32 = LMNK_ERR_POINTER_OVERLAP;
const E_STATE: i32 = LMNK_ERR_INVALID_STATE;
const E_TOPO: i32 = LMNK_ERR_TOPOLOGY_INVALID;
const E_POL: i32 = LMNK_ERR_POLICY_INVALID;
const E_VER: i32 = LMNK_ERR_VERSION_MISMATCH;
const E_LOC: i32 = LMNK_ERR_LOCAL_CONTAMINATION;

const ZERO_BOUND_SPEC: PhysicalBoundSpec = PhysicalBoundSpec {
    ceiling_q15: 0,
    floor_q15: 0,
    ema_shift: 0,
    recovery_q7: 0,
    min_headroom_q7: 0,
    reserved: 0,
};

fn pod_bytes<T: Copy>(val: &T) -> &[u8] {
    // SAFETY: Tested C-ABI PODs have zero implicit padding and are fully initialized.
    unsafe { core::slice::from_raw_parts(ptr::from_ref(val).cast::<u8>(), size_of::<T>()) }
}

fn check_bad_sizes<T: Copy>(base: T, set: fn(&mut T, u32), mut call: impl FnMut(&mut T) -> i32) {
    let sz = size_of::<T>() as u32;
    for bad in [0, sz - 1, sz + 257] {
        let mut item = base;
        set(&mut item, bad);
        assert_eq!(call(&mut item), LMNK_ERR_STRUCT_SIZE);
    }
}

fn check_mut_cases<T: Copy>(
    base: T,
    cases: &[(MutFn<T>, i32)],
    mut call: impl FnMut(&mut T) -> i32,
) {
    for &(mutate, expected) in cases {
        let mut item = base;
        mutate(&mut item);
        assert_eq!(call(&mut item), expected);
    }
}

fn sentinel_sized<T, const N: usize>() -> Aligned64<[u8; N]> {
    let mut buf = Aligned64([0xA5u8; N]);
    buf.0[..4].copy_from_slice(&(size_of::<T>() as u32).to_le_bytes());
    buf
}

fn pm<T, const N: usize>(b: &mut Aligned64<[u8; N]>) -> *mut T {
    b.0.as_mut_ptr().cast()
}

fn pc<T, const N: usize>(b: &Aligned64<[u8; N]>) -> *const T {
    b.0.as_ptr().cast()
}

fn mis_ptr<const N: usize>(buf: &mut Aligned64<[u8; N]>) -> *mut u8 {
    // SAFETY: Offset `1` stays strictly in-bounds of `buf.0` with preserved provenance.
    unsafe { buf.0.as_mut_ptr().add(1) }
}

unsafe fn sz_at<T>(base: *mut u8, off: usize) -> *mut T {
    // SAFETY: Caller ensures `off + 4 <= alloc_len` and `base.add(off)` is aligned for `T`.
    unsafe {
        let p = base.add(off);
        p.cast::<u32>().write(size_of::<T>() as u32);
        p.cast::<T>()
    }
}

macro_rules! ov_atomic {
    ($buf:expr, $expected:expr, |$b:ident| $call:expr) => {{
        let before = $buf.0;
        let $b = $buf.0.as_mut_ptr();
        // SAFETY: Single-base provenance overlap check before forming any references.
        assert_eq!(unsafe { $call }, $expected);
        assert_eq!($buf.0, before);
    }};
}

macro_rules! mis {
    ($b:expr) => {
        mis_ptr(&mut $b).cast()
    };
}

macro_rules! sized_def {
    ($ty:ident) => {
        $ty {
            struct_size: size_of::<$ty>() as u32,
            ..Default::default()
        }
    };
}

fn all_eq(codes: &[i32], expected: i32) {
    for &c in codes {
        assert_eq!(c, expected);
    }
}

fn check_same_err<T: Copy>(
    base: T,
    expected: i32,
    muts: &[MutFn<T>],
    mut call: impl FnMut(&mut T) -> i32,
) {
    for &mutate in muts {
        let mut item = base;
        mutate(&mut item);
        assert_eq!(call(&mut item), expected);
    }
}

fn check_container_read_stages<T>(
    mis_buf: &mut Aligned64<[u8; 512]>,
    garbage_byte: u8,
    call: impl Fn(*const u8, usize, *mut T) -> i32,
) {
    let mut out = sentinel_sized::<T, 128>();
    assert_eq!(
        call(ptr::null(), 64, mis_ptr(mis_buf).cast()),
        LMNK_ERR_NULL_POINTER
    );
    let before = out.0;
    let b = out.0.as_mut_ptr();
    assert_eq!(
        call(b.cast_const(), MAX_CONTAINER_BYTES + 1, b.cast()),
        LMNK_ERR_INVALID_ARGUMENT
    );
    assert_eq!(out.0, before);
    let b = out.0.as_mut_ptr();
    assert_eq!(call(b.cast_const(), 64, b.cast()), LMNK_ERR_POINTER_OVERLAP);
    assert_eq!(out.0, before);
    let g = [garbage_byte; 64];
    assert_eq!(
        call(g.as_ptr(), g.len(), pm(&mut out)),
        LMNK_ERR_CONTAINER_CORRUPTED
    );
    assert_eq!(out.0, before);
}

macro_rules! wrap_ffi {
    ($( $short:ident => $full:ident ( $($arg:ident : $ty:ty),* ) );* $(;)?) => {
        $(
            unsafe fn $short($($arg: $ty),*) -> i32 {
                // SAFETY: Forwarded from FFI error-matrix call site.
                unsafe { $full($($arg),*) }
            }
        )*
    };
}

wrap_ffi! {
    kstep => lmnk_kernel_step(
        t: *const SpaceTopology, pol: *const LmnkKernelPolicy, st: *mut KernelState,
        par: *const LmnkKernelStepParams, pu: *mut LmnkBoundaryPulse, dec: *mut LmnkKernelStepDecision
    );
    cwrite => lmnk_container_write(
        p: *const LmnkContainerWriteParams, secs: *const LmnkSectionInput, n: usize,
        out: *mut u8, cap: usize, w: *mut usize
    );
    cverify => lmnk_container_verify(bytes: *const u8, len: usize, rep: *mut LmnkContainerVerifyReport);
    cfind => lmnk_container_find_section(bytes: *const u8, len: usize, kind: u16, view: *mut LmnkContainerSectionView);
    tstep => lmnk_trace_bank_step(
        b: *mut LmnkTraceBank, p: *const LmnkTraceBankStepParams, r: *mut LmnkTraceBankStepResult
    );
    bobs => lmnk_bound_bank_observe(b: *mut LmnkBoundBank, p: *const LmnkBoundBankObserveParams, s: *mut BoundSummary);
    peval => lmnk_eval_public_default(p: *const LmnkPublicEvalParams, out: *mut LmnkBoundaryPulse);
    ssel => lmnk_shadow_select_best(p: *const LmnkShadowSelectParams, out: *mut LmnkShadowVerdict);
}

fn sec_in(payload: *const u8, payload_len: usize) -> LmnkSectionInput {
    LmnkSectionInput {
        payload,
        payload_len,
        kind: SECTION_KIND_KERNEL_STATE,
        flags: 0,
        reserved: 0,
    }
}

fn valid_topo() -> SpaceTopology {
    let mut t = SpaceTopology::empty();
    t.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    t.port_count = 2;
    t.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    t.recompute_masks();
    t.lane_count = 1;
    t.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK);
    t.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    t
}

fn valid_pol() -> LmnkKernelPolicy {
    LmnkKernelPolicy {
        struct_size: size_of::<LmnkKernelPolicy>() as u32,
        bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
        residual: LmnkResidualPolicy {
            mode: KERNEL_MODE_STRICT,
            decay_shift: 2,
            emit_cost_q7: 16,
            floor_q7: 0,
        },
        contact_lens: ContactLens::open(0, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 4,
        reserved: [0; 7],
        reserved_tail: 0,
    }
}

fn valid_step_params() -> LmnkKernelStepParams {
    let mut obs = [PortObservation::unobserved(); 16];
    obs[0].lacuna_code = LACUNA_CODE_INTERIOR;
    obs[0].confidence_q7 = 100;
    LmnkKernelStepParams {
        struct_size: size_of::<LmnkKernelStepParams>() as u32,
        scope: ScopeFrame::from_masks(ScopeMasks {
            focal: 0b01,
            read: 0b01,
            write: 0b10,
        }),
        observations: obs,
        load_sample_q15: 8_192,
        external_fault: 0,
        reserved: 0,
        lane_scores_q7: [0; 8],
        reserved_tail: 0,
    }
}

fn bound_params(op: u32, axis_count: u8) -> LmnkBoundBankObserveParams {
    let mut specs = [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES];
    for slot in specs.iter_mut().take(axis_count as usize) {
        *slot = PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40);
    }
    let mut samples_q15 = [0u16; LMNK_BOUND_BANK_MAX_AXES];
    for slot in samples_q15.iter_mut().take(axis_count as usize) {
        *slot = 8_000;
    }
    LmnkBoundBankObserveParams {
        struct_size: size_of::<LmnkBoundBankObserveParams>() as u32,
        op,
        axis_count,
        reserved: [0; 3],
        specs,
        samples_q15,
        fault_mask: 0,
        reserved_pad: [0; 3],
        reserved_tail: 0,
    }
}

fn empty_bbank() -> LmnkBoundBank {
    LmnkBoundBank {
        axis_count: 0,
        reserved: [0; 3],
        specs: [ZERO_BOUND_SPEC; LMNK_BOUND_BANK_MAX_AXES],
        bounds: [liminika_kernel::ResourceBound::default(); LMNK_BOUND_BANK_MAX_AXES],
    }
}

fn write_params() -> LmnkContainerWriteParams {
    LmnkContainerWriteParams {
        struct_size: size_of::<LmnkContainerWriteParams>() as u32,
        container_flags: CONTAINER_FLAG_SNAPSHOT,
        topology_crc32: 0x1122_3344,
        profile_kind: CONTAINER_PROFILE_STATE,
        format_minor: 0,
        domain_tag: 1_700_000_000,
        reserved_tail: 0,
    }
}

macro_rules! rc {
    ($call:expr, $expected:expr) => {{
        // SAFETY: Call site upholds FFI error-matrix preconditions for this fail-closed test.
        assert_eq!(unsafe { $call }, $expected);
    }};
    ($call:expr, $expected:expr, $($guard:expr),+ $(,)?) => {{
        let before = ($($guard,)+);
        // SAFETY: Call site upholds FFI error-matrix preconditions and atomicity check.
        assert_eq!(unsafe { $call }, $expected);
        assert_eq!(($($guard,)+), before);
    }};
}

#[test]
fn category1_handshake_and_abi_info_error_matrix() {
    assert_eq!(lmnk_abi_version_hex(), LMNK_ABI_VERSION_HEX);
    // SAFETY: Static NUL-terminated ASCII version string.
    let ver = unsafe { CStr::from_ptr(lmnk_abi_version_string()) };
    assert_eq!(ver.to_str().unwrap(), "0.11.0");

    for (code, expected_name) in [
        (LMNK_OK, "LMNK_OK"),
        (LMNK_ERR_INVALID_ARGUMENT, "LMNK_ERR_INVALID_ARGUMENT"),
        (LMNK_ERR_NULL_POINTER, "LMNK_ERR_NULL_POINTER"),
        (LMNK_ERR_ALIGNMENT, "LMNK_ERR_ALIGNMENT"),
        (LMNK_ERR_STRUCT_SIZE, "LMNK_ERR_STRUCT_SIZE"),
        (LMNK_ERR_BUFFER_TOO_SMALL, "LMNK_ERR_BUFFER_TOO_SMALL"),
        (LMNK_ERR_PANIC_CAUGHT, "LMNK_ERR_PANIC_CAUGHT"),
        (LMNK_ERR_POINTER_OVERLAP, "LMNK_ERR_POINTER_OVERLAP"),
        (LMNK_ERR_INVALID_STATE, "LMNK_ERR_INVALID_STATE"),
        (LMNK_ERR_TOPOLOGY_INVALID, "LMNK_ERR_TOPOLOGY_INVALID"),
        (LMNK_ERR_CAPACITY_EXHAUSTED, "LMNK_ERR_CAPACITY_EXHAUSTED"),
        (LMNK_ERR_NOT_FOUND, "LMNK_ERR_NOT_FOUND"),
        (LMNK_ERR_POLICY_INVALID, "LMNK_ERR_POLICY_INVALID"),
        (LMNK_ERR_VERSION_MISMATCH, "LMNK_ERR_VERSION_MISMATCH"),
        (LMNK_ERR_CONTAINER_CORRUPTED, "LMNK_ERR_CONTAINER_CORRUPTED"),
        (LMNK_ERR_LOCAL_CONTAMINATION, "LMNK_ERR_LOCAL_CONTAMINATION"),
    ] {
        // SAFETY: `lmnk_status_to_string` always returns a static NUL-terminated string.
        let s = unsafe { CStr::from_ptr(lmnk_status_to_string(code)) };
        assert_eq!(s.to_str().unwrap(), expected_name);
    }
    for unknown in [1, -8, -15, -22, -31, -999, i32::MIN, i32::MAX] {
        // SAFETY: `lmnk_status_to_string` always returns a static NUL-terminated string.
        let s = unsafe { CStr::from_ptr(lmnk_status_to_string(unknown)) };
        assert_eq!(s.to_str().unwrap(), "LMNK_ERR_UNKNOWN");
    }

    // SAFETY: Valid aligned storage with mismatched `struct_size`.
    check_bad_sizes(
        LmnkAbiInfo::default(),
        |v, sz| v.struct_size = sz,
        |v| unsafe { lmnk_abi_info(v) },
    );
}

#[test]
fn category2_topology_init_and_kernel_step_error_matrix() {
    let (t, pol, par) = (valid_topo(), valid_pol(), valid_step_params());
    let (mut st, mut pu, mut dec) = (
        KernelState::new(8_192, 0),
        LmnkBoundaryPulse::zeroed(),
        sized_def!(LmnkKernelStepDecision),
    );

    // 1. lmnk_topology_validate / finalize & 2. lmnk_kernel_state_init value bounds.
    let mut raw = Aligned64([0u8; 512]);
    assert!(align_of::<SpaceTopology>() >= 2);
    let mut bad_t = t;
    bad_t.reserved = 1;
    rc!(lmnk_topology_validate(&bad_t), LMNK_ERR_TOPOLOGY_INVALID);
    let mut fin = valid_topo();
    (fin.valid_port_mask, fin.pinned_port_mask) = (0, 0);
    rc!(lmnk_topology_finalize(&mut fin), LMNK_OK);
    assert_eq!((fin.valid_port_mask, fin.pinned_port_mask), (0b11, 0b01));
    let fin_once = fin;
    rc!(lmnk_topology_finalize(&mut fin), LMNK_OK);
    assert_eq!(fin, fin_once);
    for mutate in [
        (|x: &mut SpaceTopology| {
            x.valid_port_mask = 0xFFFF;
            x.ports[2].role_flags = 1;
        }) as MutFn<SpaceTopology>,
        |x| x.lanes[1].port_mask = 1,
        |x| x.port_count = 17,
    ] {
        let mut x = fin;
        mutate(&mut x);
        rc!(lmnk_topology_finalize(&mut x), LMNK_ERR_TOPOLOGY_INVALID, x);
    }
    for (load, floor) in [(32_769u16, 0u8), (8_192, 128)] {
        rc!(
            lmnk_kernel_state_init(load, floor, &mut st),
            LMNK_ERR_INVALID_ARGUMENT
        );
    }

    // 3. Optional decision_out == NULL; 4. NULLs; 5. Misalignments; 6. All 12 partial overlaps.
    rc!(
        kstep(&t, &pol, &mut st, &par, &mut pu, ptr::null_mut()),
        LMNK_OK
    );
    // SAFETY: Testing NULL, misalignment, and all 12 aligned partial overlaps.
    unsafe {
        let (pt, ppol, pst, ppar, ppu, pdec) = (
            ptr::from_ref(&t),
            ptr::from_ref(&pol),
            ptr::from_mut(&mut st),
            ptr::from_ref(&par),
            ptr::from_mut(&mut pu),
            ptr::from_mut(&mut dec),
        );
        all_eq(
            &[
                kstep(ptr::null(), ppol, pst, ppar, ppu, pdec),
                kstep(pt, ptr::null(), pst, ppar, ppu, pdec),
                kstep(pt, ppol, ptr::null_mut(), ppar, ppu, pdec),
                kstep(pt, ppol, pst, ptr::null(), ppu, pdec),
                kstep(pt, ppol, pst, ppar, ptr::null_mut(), pdec),
            ],
            LMNK_ERR_NULL_POINTER,
        );
        let m1 = raw.0.as_mut_ptr().add(1);
        all_eq(
            &[
                kstep(m1.cast(), ppol, pst, ppar, ppu, pdec),
                kstep(pt, m1.cast(), pst, ppar, ppu, pdec),
                kstep(pt, ppol, m1.cast(), ppar, ppu, pdec),
                kstep(pt, ppol, pst, m1.cast(), ppu, pdec),
                kstep(pt, ppol, pst, ppar, ppu, m1.cast()),
            ],
            LMNK_ERR_ALIGNMENT,
        );
        for off in [1usize, 2, 3] {
            assert_eq!(
                kstep(
                    pt,
                    ppol,
                    pst,
                    ppar,
                    raw.0.as_mut_ptr().add(off).cast(),
                    pdec
                ),
                LMNK_ERR_ALIGNMENT
            );
        }

        let base = raw.0.as_mut_ptr();
        let (t0, p0, p64, s4) = (
            base.cast(),
            base.cast(),
            base.add(64).cast(),
            base.add(4).cast(),
        );
        // state_inout vs {topology, policy(0 -> -4, valid -> -7), params, pulse, decision};
        // pulse_out vs {topology, policy, params, decision_out}; decision_out vs {topo, pol, par}.
        base.cast::<u32>().write(0);
        assert_eq!(
            kstep(&t, base.cast(), s4, &par, &mut pu, &mut dec),
            LMNK_ERR_STRUCT_SIZE
        );
        let mut invalid_pol = pol;
        invalid_pol.bound_spec.ema_shift = 0;
        let pol8 = sz_at::<LmnkKernelPolicy>(base, 8);
        assert_eq!(
            kstep(&t, pol8, &mut st, &par, p0, &mut dec),
            LMNK_ERR_POINTER_OVERLAP
        );
        let d8 = sz_at::<LmnkKernelStepDecision>(base, 8);
        let pol0 = sz_at::<LmnkKernelPolicy>(base, 0);
        all_eq(
            &[
                kstep(t0, &pol, s4, &par, &mut pu, &mut dec),
                kstep(&t, pol0, s4, &par, &mut pu, &mut dec),
                kstep(&t, &pol, s4, &par, p0, &mut dec),
                kstep(&t, &invalid_pol, s4, &par, p0, &mut dec),
                kstep(t0, &pol, &mut st, &par, p64, &mut dec),
                kstep(&t, pol0, &mut st, &par, &mut pu, d8),
            ],
            LMNK_ERR_POINTER_OVERLAP,
        );
        let par0 = sz_at::<LmnkKernelStepParams>(base, 0);
        all_eq(
            &[
                kstep(&t, &pol, s4, par0, &mut pu, &mut dec),
                kstep(&t, &pol, &mut st, par0, p64, &mut dec),
                kstep(&t, &pol, &mut st, par0, &mut pu, d8),
            ],
            LMNK_ERR_POINTER_OVERLAP,
        );
        let d0 = sz_at::<LmnkKernelStepDecision>(base, 0);
        all_eq(
            &[
                kstep(&t, &pol, s4, &par, &mut pu, d0),
                kstep(&t, &pol, &mut st, &par, p0, d8),
                kstep(t0, &pol, &mut st, &par, &mut pu, d8),
            ],
            LMNK_ERR_POINTER_OVERLAP,
        );
    }

    // 7. struct_size mismatches & 8. reserved, bounds, mode, wire checks, invalid state.
    // SAFETY: Valid aligned disjoint buffers.
    check_bad_sizes(
        pol,
        |p, s| p.struct_size = s,
        |p| unsafe { kstep(&t, p, &mut st, &par, &mut pu, &mut dec) },
    );
    // SAFETY: Valid aligned disjoint buffers.
    check_bad_sizes(
        par,
        |p, s| p.struct_size = s,
        |p| unsafe { kstep(&t, &pol, &mut st, p, &mut pu, &mut dec) },
    );
    // SAFETY: Valid aligned disjoint buffers.
    check_bad_sizes(
        dec,
        |d, s| d.struct_size = s,
        |d| unsafe { kstep(&t, &pol, &mut st, &par, &mut pu, d) },
    );

    let pol_muts: [(MutFn<LmnkKernelPolicy>, i32); 8] = [
        (|p| p.reserved[0] = 1, E_ARG),
        (|p| p.reserved[1] = 1, E_ARG),
        (|p| p.reserved[2] = 1, E_ARG),
        (|p| p.reserved[6] = 1, E_ARG),
        (|p| p.reserved_tail = 1, E_ARG),
        (|p| p.residual.mode = 2, E_POL),
        (|p| p.contact_lens.accept_roles = 0x40, E_POL),
        (|p| p.contact_lens.forbid_roles = 0x80, E_POL),
    ];
    // SAFETY: Valid aligned disjoint buffers.
    check_mut_cases(pol, &pol_muts, |p| unsafe {
        kstep(&t, p, &mut st, &par, &mut pu, &mut dec)
    });

    // SAFETY: Valid aligned disjoint buffers.
    check_same_err(
        par,
        E_ARG,
        &[
            |p| p.reserved = 1,
            |p| p.reserved_tail = 1,
            |p| p.scope.reserved = 1,
            |p| p.load_sample_q15 = Q15_UNIT + 1,
            |p| p.lane_scores_q7[0] = Q7_MAX + 1,
            |p| p.external_fault = 2,
        ],
        |p| unsafe { kstep(&t, &pol, &mut st, p, &mut pu, &mut dec) },
    );

    // Malformed wire encodings & reserved bytes on observations[0|15] rejected atomically.
    let malformed_obs: [(&str, MutFn<PortObservation>); 10] = [
        ("lacuna_code=4", |o| o.lacuna_code = 4),
        ("policy_tag_unknown", |o| o.policy_tag = 0x40),
        ("restrict_mask_unknown", |o| o.restrict_mask = 0x80),
        ("obs_flags_unknown", |o| o.obs_flags = 0x80),
        ("pressure_q15_oob", |o| o.pressure_q15 = Q15_UNIT + 1),
        ("conflict_q7_oob", |o| o.conflict_q7 = Q7_MAX + 1),
        ("deficit_q7_oob", |o| o.deficit_q7 = Q7_UNIT + 1),
        ("confidence_q7_oob", |o| o.confidence_q7 = Q7_UNIT + 1),
        ("reserved_lo", |o| o.reserved = 0x0001),
        ("reserved_hi", |o| o.reserved = 0x0100),
    ];
    for (label, mutate) in malformed_obs {
        for port_idx in [0usize, 15] {
            let mut bad_obs = par;
            mutate(&mut bad_obs.observations[port_idx]);
            rc!(
                kstep(&t, &pol, &mut st, &bad_obs, &mut pu, &mut dec),
                E_ARG,
                st,
                pu,
                dec
            );
            let _ = (label, port_idx);
        }
    }
    // Positive control: legitimate `Undefined` / `PORT_OBS_FLAG_FAULT` pass entry validation.
    for (lac, flags) in [(3u8, 0u8), (1u8, liminika_liminal::PORT_OBS_FLAG_FAULT)] {
        let mut fobs = par;
        (
            fobs.observations[0].lacuna_code,
            fobs.observations[0].obs_flags,
        ) = (lac, flags);
        let (mut fs, mut fp, mut fd) = (
            KernelState::new(8_192, 0),
            LmnkBoundaryPulse::zeroed(),
            sized_def!(LmnkKernelStepDecision),
        );
        rc!(kstep(&t, &pol, &mut fs, &fobs, &mut fp, &mut fd), E_OK);
        assert_ne!(fp.pulse_flags & liminika_liminal::PULSE_FLAG_FAULT, 0);
    }
    for idx in 0..4 {
        let mut bad_st = st;
        bad_st.reserved[idx] = 1;
        rc!(
            kstep(&t, &pol, &mut bad_st, &par, &mut pu, &mut dec),
            E_STATE
        );
    }
}

#[test]
fn category4_state_banks_error_matrix() {
    let mut raw = Aligned64([0u8; 640]);

    // ---- 1. TraceBank ----
    let mut tb = LmnkTraceBank::default();
    let tp = LmnkTraceBankStepParams {
        struct_size: size_of::<LmnkTraceBankStepParams>() as u32,
        op: LMNK_TRACE_OP_INIT,
        ..Default::default()
    };
    let mut tr = sized_def!(LmnkTraceBankStepResult);
    // SAFETY: Testing NULL, +1 misalignment, and all 3 aligned partial overlaps.
    unsafe {
        all_eq(
            &[
                tstep(ptr::null_mut(), &tp, &mut tr),
                tstep(&mut tb, ptr::null(), &mut tr),
                tstep(&mut tb, &tp, ptr::null_mut()),
            ],
            LMNK_ERR_NULL_POINTER,
        );
        let base = raw.0.as_mut_ptr();
        let m1 = base.add(1);
        all_eq(
            &[
                tstep(m1.cast(), &tp, &mut tr),
                tstep(&mut tb, m1.cast(), &mut tr),
                tstep(&mut tb, &tp, m1.cast()),
            ],
            LMNK_ERR_ALIGNMENT,
        );
        let tp8 = sz_at::<LmnkTraceBankStepParams>(base, 8);
        assert_eq!(tstep(base.cast(), tp8, &mut tr), LMNK_ERR_POINTER_OVERLAP);
        let tr8 = sz_at::<LmnkTraceBankStepResult>(base, 8);
        assert_eq!(tstep(base.cast(), &tp, tr8), LMNK_ERR_POINTER_OVERLAP);
        let tp0 = sz_at::<LmnkTraceBankStepParams>(base, 0);
        assert_eq!(tstep(&mut tb, tp0, tr8), LMNK_ERR_POINTER_OVERLAP);
    }
    // SAFETY: Valid aligned disjoint buffers.
    check_bad_sizes(
        tp,
        |p, s| p.struct_size = s,
        |p| unsafe { tstep(&mut tb, p, &mut tr) },
    );
    // SAFETY: Valid aligned disjoint buffers.
    check_bad_sizes(
        tr,
        |r, s| r.struct_size = s,
        |r| unsafe { tstep(&mut tb, &tp, r) },
    );
    // SAFETY: Valid aligned disjoint buffers.
    check_same_err(
        tp,
        LMNK_ERR_INVALID_ARGUMENT,
        &[
            |p| p.reserved[0] = 1,
            |p| p.reserved[1] = 1,
            |p| p.reserved[2] = 1,
            |p| {
                p.op = LMNK_TRACE_OP_RECALL;
                p.forbid_restrict = 0x80;
            },
            |p| {
                p.op = LMNK_TRACE_OP_DEPOSIT;
                p.restrict_mask = 0x80;
            },
            |p| {
                p.op = LMNK_TRACE_OP_DECAY;
                p.decay_shift = 0;
            },
        ],
        |p| unsafe { tstep(&mut tb, p, &mut tr) },
    );

    // ---- 2. BoundBank ----
    let mut bb = empty_bbank();
    let bp = bound_params(LMNK_BOUND_OP_INIT, 2);
    let mut bs = BoundSummary::default();
    // SAFETY: Testing NULL, +1 misalignment, and all 3 aligned partial overlaps.
    unsafe {
        all_eq(
            &[
                bobs(ptr::null_mut(), &bp, &mut bs),
                bobs(&mut bb, ptr::null(), &mut bs),
                bobs(&mut bb, &bp, ptr::null_mut()),
            ],
            LMNK_ERR_NULL_POINTER,
        );
        let base = raw.0.as_mut_ptr();
        let m1 = base.add(1);
        assert_eq!(bobs(m1.cast(), &bp, &mut bs), LMNK_ERR_ALIGNMENT);
        assert_eq!(bobs(&mut bb, m1.cast(), &mut bs), LMNK_ERR_ALIGNMENT);
        let bp8 = sz_at::<LmnkBoundBankObserveParams>(base, 8);
        assert_eq!(bobs(base.cast(), bp8, &mut bs), LMNK_ERR_POINTER_OVERLAP);
        assert_eq!(
            bobs(base.cast(), &bp, base.add(4).cast()),
            LMNK_ERR_POINTER_OVERLAP
        );
        let bp0 = sz_at::<LmnkBoundBankObserveParams>(base, 0);
        assert_eq!(
            bobs(&mut bb, bp0, base.add(4).cast()),
            LMNK_ERR_POINTER_OVERLAP
        );
    }
    // SAFETY: Valid aligned disjoint buffers.
    check_bad_sizes(
        bp,
        |p, s| p.struct_size = s,
        |p| unsafe { bobs(&mut bb, p, &mut bs) },
    );
    let init_cases: [(MutFn<LmnkBoundBankObserveParams>, i32); 10] = [
        (|p| p.specs[0].ema_shift = 0, E_POL),
        (|p| p.reserved[0] = 1, E_ARG),
        (|p| p.reserved[1] = 1, E_ARG),
        (|p| p.reserved[2] = 1, E_ARG),
        (|p| p.reserved_pad[0] = 1, E_ARG),
        (|p| p.reserved_pad[1] = 1, E_ARG),
        (|p| p.reserved_pad[2] = 1, E_ARG),
        (|p| p.reserved_tail = 1, E_ARG),
        (
            |p| p.specs[2] = PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
            E_ARG,
        ),
        (|p| p.samples_q15[2] = 1, E_ARG),
    ];
    // SAFETY: Valid aligned disjoint buffers.
    check_mut_cases(bp, &init_cases, |p| unsafe { bobs(&mut bb, p, &mut bs) });

    rc!(bobs(&mut bb, &bp, &mut bs), E_OK);
    let mut obs_bp = bp;
    obs_bp.op = LMNK_BOUND_OP_OBSERVE;
    // SAFETY: Valid aligned disjoint buffers.
    check_same_err(
        obs_bp,
        E_ARG,
        &[
            |p| p.axis_count = 3,
            |p| p.samples_q15[2] = 1,
            |p| p.fault_mask = 0b0100,
        ],
        |p| unsafe { bobs(&mut bb, p, &mut bs) },
    );
    for idx in 0..3 {
        let mut bad_bb = bb;
        bad_bb.reserved[idx] = 1;
        rc!(bobs(&mut bad_bb, &obs_bp, &mut bs), E_STATE);
    }
}

#[test]
fn category5_container_exports_error_matrix() {
    let payload = [0xABu8; 20];
    let sec = sec_in(payload.as_ptr(), payload.len());
    let wp = write_params();
    let mut out = Aligned64([0u8; 512]);
    let mut w = 0usize;

    // 1. lmnk_container_write: NULLs, exact-size queries, span caps, 0-section roundtrip.
    // SAFETY: Testing NULL, exact-size query, cap overflow, and 0-section roundtrip.
    unsafe {
        let bp = out.0.as_mut_ptr();
        let null_sec = sec_in(ptr::null(), payload.len());
        all_eq(
            &[
                cwrite(ptr::null(), &sec, 1, bp, 512, &mut w),
                cwrite(&wp, ptr::null(), 1, bp, 512, &mut w),
                cwrite(&wp, &sec, 1, ptr::null_mut(), 64, &mut w),
                cwrite(&wp, &sec, 1, ptr::null_mut(), 0, ptr::null_mut()),
                cwrite(&wp, ptr::null(), 1, ptr::null_mut(), 0, &mut w),
                cwrite(&wp, &sec, 1, bp, 512, ptr::null_mut()),
                cwrite(&wp, &null_sec, 1, bp, 512, &mut w),
            ],
            LMNK_ERR_NULL_POINTER,
        );

        w = 0;
        assert_eq!(cwrite(&wp, &sec, 1, ptr::null_mut(), 0, &mut w), LMNK_OK);
        assert_eq!(w, 192);
        w = 0;
        assert_eq!(
            cwrite(&wp, ptr::null(), 0, ptr::null_mut(), 0, &mut w),
            LMNK_OK
        );
        assert_eq!(w, 64);

        let half = (MAX_CONTAINER_BYTES / 2) + 1;
        let half_plus = [
            sec_in(payload.as_ptr(), half),
            LmnkSectionInput {
                kind: 0x0101,
                ..sec_in(payload.as_ptr(), half)
            },
        ];
        let huge = sec_in(payload.as_ptr(), MAX_CONTAINER_BYTES + 1);
        for c in [
            cwrite(
                &wp,
                &sec,
                1,
                bp,
                (isize::MAX as usize).saturating_add(1),
                &mut w,
            ),
            cwrite(&wp, half_plus.as_ptr(), half_plus.len(), bp, 512, &mut w),
            cwrite(&wp, &huge, 1, bp, 512, &mut w),
        ] {
            assert_eq!(c, LMNK_ERR_INVALID_ARGUMENT);
        }

        w = 0x7777;
        assert_eq!(
            cwrite(&wp, &sec, 1, bp, 0, &mut w),
            LMNK_ERR_BUFFER_TOO_SMALL
        );
        assert_eq!(w, 0x7777);
    }

    // 2. Provenance-preserving +1 misalignments & all 7 aligned partial overlaps.
    let mut arena = Aligned64([0u8; 512]);
    // SAFETY: Offsets stay strictly in-bounds; alignment & overlap checked before dereference.
    unsafe {
        let base = arena.0.as_mut_ptr();
        let m1 = base.add(1);
        let bp = out.0.as_mut_ptr();
        all_eq(
            &[
                cwrite(m1.cast(), &sec, 1, bp, 512, &mut w),
                cwrite(&wp, &sec, 1, bp, 512, m1.cast()),
                cwrite(&wp, m1.cast(), 1, bp, 512, &mut w),
                cwrite(&wp, m1.cast(), 0, bp, 512, &mut w),
            ],
            LMNK_ERR_ALIGNMENT,
        );
        let wp8 = sz_at::<LmnkContainerWriteParams>(base, 8);
        let wp0 = sz_at::<LmnkContainerWriteParams>(base, 0);
        let ov_out = sec_in(base.add(32), payload.len());
        let ov_w = sec_in(base, 16);
        all_eq(
            &[
                cwrite(&wp, &sec, 1, base, 256, base.add(8).cast()),
                cwrite(wp8, &sec, 1, base, 256, &mut w),
                cwrite(wp0, &sec, 1, bp, 512, base.add(8).cast()),
                cwrite(&wp, base.add(16).cast(), 1, base, 256, &mut w),
                cwrite(&wp, base.cast(), 1, bp, 512, base.add(8).cast()),
                cwrite(&wp, &ov_out, 1, base, 256, &mut w),
                cwrite(&wp, &ov_w, 1, bp, 512, base.add(8).cast()),
            ],
            LMNK_ERR_POINTER_OVERLAP,
        );
    }

    // 3. struct_size, profile/minor/reserved/flags/contamination, section reserved & empty payload.
    // SAFETY: Valid aligned disjoint buffers.
    check_bad_sizes(
        wp,
        |p, s| p.struct_size = s,
        |p| unsafe { cwrite(p, &sec, 1, out.0.as_mut_ptr(), 512, &mut w) },
    );
    let wp_cases: [(MutFn<LmnkContainerWriteParams>, i32); 6] = [
        (|p| p.profile_kind = 0, E_ARG),
        (|p| p.profile_kind = 5, E_ARG),
        (|p| p.format_minor = 1, E_VER),
        (|p| p.reserved_tail = 1, E_ARG),
        (|p| p.container_flags = 1u32 << 31, E_ARG),
        (
            |p| p.container_flags = CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_PORTABLE_PACKAGE,
            E_LOC,
        ),
    ];
    // SAFETY: Valid aligned disjoint buffers.
    check_mut_cases(wp, &wp_cases, |p| unsafe {
        cwrite(p, &sec, 1, out.0.as_mut_ptr(), 512, &mut w)
    });
    for shift in [0u32, 8, 16, 24] {
        let secs = [
            sec,
            LmnkSectionInput {
                kind: 0x0101,
                reserved: 1u32 << shift,
                ..sec
            },
        ];
        rc!(
            cwrite(
                &wp,
                secs.as_ptr(),
                secs.len(),
                out.0.as_mut_ptr(),
                512,
                &mut w
            ),
            E_ARG
        );
    }
    let empty_sec = sec_in(payload.as_ptr(), 0);
    rc!(
        cwrite(&wp, &empty_sec, 1, out.0.as_mut_ptr(), 512, &mut w),
        E_ARG
    );
    rc!(cwrite(&wp, &sec, 1, out.0.as_mut_ptr(), 512, &mut w), E_OK);

    // 4. lmnk_container_verify & 5. lmnk_container_find_section size/empty-buffer matrices.
    let (mut rep, mut view) = (
        sized_def!(LmnkContainerVerifyReport),
        sized_def!(LmnkContainerSectionView),
    );
    // SAFETY: Testing NULL output, NULL len=0, +8 overlap, and empty-buffer rejections.
    unsafe {
        let (base, src, k) = (
            arena.0.as_mut_ptr(),
            out.0.as_ptr(),
            SECTION_KIND_KERNEL_STATE,
        );
        all_eq(
            &[
                cverify(src, w, ptr::null_mut()),
                cverify(ptr::null(), 0, &mut rep),
                cfind(ptr::null(), 0, k, &mut view),
                cfind(src, w, k, ptr::null_mut()),
            ],
            E_NULL,
        );
        assert_eq!(cverify(src, w, base.add(1).cast()), E_ALIGN);
        assert_eq!(cfind(src, w, k, base.add(1).cast()), E_ALIGN);
        assert_eq!(
            cverify(
                base.cast_const(),
                128,
                sz_at::<LmnkContainerVerifyReport>(base, 8)
            ),
            E_OV
        );
        assert_eq!(
            cfind(
                base.cast_const(),
                128,
                k,
                sz_at::<LmnkContainerSectionView>(base, 8)
            ),
            E_OV
        );
        assert_eq!(cverify(src, 0, &mut rep), LMNK_ERR_BUFFER_TOO_SMALL);
        assert_eq!(cfind(src, 0, k, &mut view), LMNK_ERR_BUFFER_TOO_SMALL);
    }
    // SAFETY: Valid aligned disjoint buffers.
    check_bad_sizes(
        rep,
        |r, s| r.struct_size = s,
        |r| unsafe { cverify(out.0.as_ptr(), w, r) },
    );
    // SAFETY: Valid aligned disjoint buffers.
    check_bad_sizes(
        view,
        |v, s| v.struct_size = s,
        |v| unsafe { cfind(out.0.as_ptr(), w, SECTION_KIND_KERNEL_STATE, v) },
    );
}

#[test]
fn category6_ffi_error_atomicity_preserves_caller_outputs_byte_exact() {
    // 1. lmnk_kernel_step: invalid scope preserves state_inout, pulse_out, and decision_out.
    let (t, pol) = (valid_topo(), valid_pol());
    let mut st = KernelState::new(12_345, 7);
    let mut pu = LmnkBoundaryPulse::zeroed();
    pu.locality_sig = 0xDEAD_BEEF;
    let mut dec = LmnkKernelStepDecision {
        resolved_port_mask: 0x1234,
        primary_lane: 5,
        ..sized_def!(LmnkKernelStepDecision)
    };
    let mut bad_par = valid_step_params();
    bad_par.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0x0001,
        read: 0x0000,
        write: 0x8000,
    });
    rc!(
        kstep(&t, &pol, &mut st, &bad_par, &mut pu, &mut dec),
        LMNK_ERR_INVALID_ARGUMENT,
        st,
        pu,
        dec
    );

    // 2. lmnk_trace_bank_step: error leaves bank_inout & result_out byte-exact unchanged.
    let mut tb = LmnkTraceBank::default();
    tb.slots[0].id = 0x55AA_1234;
    let mut tr = LmnkTraceBankStepResult {
        id: 0x7777_8888,
        found: 1,
        ..sized_def!(LmnkTraceBankStepResult)
    };
    let tb0 = tb;
    let bad_tp = LmnkTraceBankStepParams {
        struct_size: size_of::<LmnkTraceBankStepParams>() as u32,
        op: LMNK_TRACE_OP_RECALL,
        forbid_restrict: 0x80,
        ..Default::default()
    };
    rc!(
        tstep(&mut tb, &bad_tp, &mut tr),
        LMNK_ERR_INVALID_ARGUMENT,
        tr
    );
    assert_eq!(pod_bytes(&tb), pod_bytes(&tb0));

    // 3. lmnk_bound_bank_observe: error leaves bank_inout & summary_out byte-exact unchanged.
    let mut bad_bp = bound_params(LMNK_BOUND_OP_OBSERVE, 1);
    bad_bp.samples_q15[0] = Q15_UNIT + 1;
    let mut bb = LmnkBoundBank {
        axis_count: 1,
        specs: bad_bp.specs,
        ..empty_bbank()
    };
    let mut bs = BoundSummary {
        min_headroom_q7: 99,
        max_deficit_q7: 11,
        bottleneck_axis: 0,
        any_ceiling_or_fault: 1,
        permit_irreversible: 0,
        reserved: [0; 3],
    };
    let bb0 = bb;
    rc!(
        bobs(&mut bb, &bad_bp, &mut bs),
        LMNK_ERR_INVALID_ARGUMENT,
        bs
    );
    assert_eq!(pod_bytes(&bb), pod_bytes(&bb0));

    // 4 & 5B. lmnk_container_write: contamination & BUFFER_TOO_SMALL (required - 1) atomicity.
    let payload = [0x11u8; 16];
    let sec = sec_in(payload.as_ptr(), payload.len());
    let mut bad_wp = write_params();
    bad_wp.container_flags = CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_PORTABLE_PACKAGE;
    let mut out = [0xA5u8; 256];
    let mut w = 0x5555usize;
    rc!(
        cwrite(&bad_wp, &sec, 1, out.as_mut_ptr(), out.len(), &mut w),
        LMNK_ERR_LOCAL_CONTAMINATION,
        out,
        w
    );
    let valid_wp = write_params();
    let mut sw = 0x9999usize;
    rc!(
        cwrite(&valid_wp, &sec, 1, out.as_mut_ptr(), 191, &mut sw),
        LMNK_ERR_BUFFER_TOO_SMALL,
        out,
        sw
    );

    // 6. lmnk_container_verify & lmnk_container_find_section: corrupted bytes leave outputs intact.
    let garbage = [0xFFu8; 64];
    let mut rep = LmnkContainerVerifyReport {
        topology_crc32: 0xCAFE_BABE,
        ..sized_def!(LmnkContainerVerifyReport)
    };
    rc!(
        cverify(garbage.as_ptr(), garbage.len(), &mut rep),
        LMNK_ERR_CONTAINER_CORRUPTED,
        rep
    );
    let mut view = LmnkContainerSectionView {
        kind: 0x1234,
        offset: 64,
        payload_len: 16,
        ..sized_def!(LmnkContainerSectionView)
    };
    rc!(
        cfind(
            garbage.as_ptr(),
            garbage.len(),
            SECTION_KIND_KERNEL_STATE,
            &mut view
        ),
        LMNK_ERR_CONTAINER_CORRUPTED,
        view
    );
}

#[test]
fn category9_public_eval_lacuna_table_and_prefix_compat_error_matrix() {
    let ev = LmnkPublicEvalParams {
        struct_size: size_of::<LmnkPublicEvalParams>() as u32,
        locality_sig: 0x2233_4455,
        pressure_q15: 4_096,
        load_sample_q15: 4_096,
        raw_lanes4: LACUNA_CODE_INTERIOR,
        conflict_q7: 4,
        deficit_q7: 2,
        confidence_q7: 96,
        active_mask: 0x01,
        ..Default::default()
    };
    let mut pu = LmnkBoundaryPulse::zeroed();
    pu.locality_sig = 0xCAFE_1234;
    let pu0 = pu;

    let mut raw = Aligned64([0u8; 256]);
    // SAFETY: Testing NULL output, +1 align, overlap, and Case B +32 overlap at +40.
    unsafe {
        let base = raw.0.as_mut_ptr();
        assert_eq!(peval(&ev, ptr::null_mut()), LMNK_ERR_NULL_POINTER);
        assert_eq!(peval(base.add(1).cast(), &mut pu), LMNK_ERR_ALIGNMENT);
        assert_eq!(peval(&ev, base.add(1).cast()), LMNK_ERR_ALIGNMENT);
        let ep0 = sz_at::<LmnkPublicEvalParams>(base, 0);
        assert_eq!(peval(ep0, base.add(4).cast()), LMNK_ERR_POINTER_OVERLAP);
        ptr::write(
            base.cast::<LmnkPublicEvalParams>(),
            LmnkPublicEvalParams {
                struct_size: (size_of::<LmnkPublicEvalParams>() + 32) as u32,
                ..ev
            },
        );
        assert_eq!(
            peval(base.cast(), base.add(40).cast()),
            LMNK_ERR_POINTER_OVERLAP
        );
    }
    // SAFETY: Valid aligned disjoint buffers.
    check_bad_sizes(
        ev,
        |p, s| p.struct_size = s,
        |p| unsafe { peval(p, &mut pu) },
    );
    // SAFETY: Valid aligned disjoint buffers.
    check_same_err(
        ev,
        LMNK_ERR_INVALID_ARGUMENT,
        &[
            |p| p.reserved[0] = 1,
            |p| p.reserved[1] = 1,
            |p| p.reserved[2] = 1,
            |p| p.reserved[3] = 1,
            |p| p.reserved_tail = 1,
            |p| p.pressure_q15 = Q15_UNIT + 1,
            |p| p.load_sample_q15 = Q15_UNIT + 1,
            |p| p.conflict_q7 = Q7_MAX + 1,
            |p| p.deficit_q7 = Q7_UNIT + 1,
            |p| p.confidence_q7 = Q7_UNIT + 1,
            |p| p.policy_tag = 0x40,
            |p| p.restrict_mask = 0x80,
            |p| p.external_fault = 2,
            |p| p.active_mask = 0x00,
            |p| p.active_mask = 0x11,
            |p| {
                p.raw_lanes4 = LACUNA_CODE_EXTERIOR << 2;
                p.active_mask = 0x01;
            },
        ],
        |p| unsafe { peval(p, &mut pu) },
    );
    // SAFETY: Valid aligned disjoint buffers.
    check_same_err(
        ev,
        LMNK_ERR_LOCAL_CONTAMINATION,
        &[
            |p| p.policy_tag = POLICY_TAG_SECRET,
            |p| p.policy_tag = POLICY_TAG_LOCAL_ONLY,
            |p| p.restrict_mask = RESTRICT_LOCAL_ONLY,
            |p| p.restrict_mask = RESTRICT_NO_EGRESS,
        ],
        |p| unsafe { peval(p, &mut pu) },
    );
    assert_eq!(pod_bytes(&pu), pod_bytes(&pu0));

    // Lacuna rule-table exports: NULL, overlap, corrupt filter/lanes, error atomicity.
    let vtbl = LmnkLacunaRuleTable {
        packed: *LacunaRuleTable::lossless_join().as_bytes(),
    };
    let vflt = LmnkRejectFilter::default();
    let (mut out_code, mut out_tbl) = (0xEEu8, LmnkLacunaRuleTable { packed: [0x5A; 64] });
    // SAFETY: Testing NULL and aligned overlap rejections on Lacuna rule-table exports.
    unsafe {
        let base = raw.0.as_mut_ptr();
        all_eq(
            &[
                lmnk_lacuna_table_eval(ptr::null(), 0, 0, &mut out_code),
                lmnk_lacuna_table_apply_reject(ptr::null(), &vflt, &mut out_tbl),
                lmnk_lacuna_table_apply_reject(&vtbl, ptr::null(), &mut out_tbl),
                lmnk_lacuna_table_apply_reject(&vtbl, &vflt, ptr::null_mut()),
            ],
            LMNK_ERR_NULL_POINTER,
        );
        all_eq(
            &[
                lmnk_lacuna_table_eval(base.cast(), 0, 0, base.add(4)),
                lmnk_lacuna_table_apply_reject(base.cast(), &vflt, base.add(4).cast()),
                lmnk_lacuna_table_apply_reject(&vtbl, base.cast(), base.add(4).cast()),
            ],
            LMNK_ERR_POINTER_OVERLAP,
        );
    }
    let bad_flt = LmnkRejectFilter {
        packed: {
            let mut a = vflt.packed;
            a[1] = 0b11;
            a
        },
    };
    rc!(
        lmnk_lacuna_table_apply_reject(&vtbl, &bad_flt, &mut out_tbl),
        E_ARG,
        out_tbl
    );
    for (lanes, mask) in [
        (LACUNA_CODE_EXTERIOR << 2, 0x01u8),
        (0, 0x10),
        (LACUNA_CODE_INTERIOR, 0),
    ] {
        rc!(
            lmnk_lacuna_table_eval(&vtbl, lanes, mask, &mut out_code),
            E_ARG,
            out_code
        );
    }
}

#[test]
fn category10_shadow_select_best_error_matrix_and_atomicity() {
    let mut valid = LmnkShadowSelectParams {
        struct_size: size_of::<LmnkShadowSelectParams>() as u32,
        zone_mode: SHADOW_ZONE_PUBLIC_ONLY,
        active_mask: 0x01,
        required_mask: 0x01,
        ..Default::default()
    };
    valid.branches[0] = LmnkShadowBranch {
        lacuna: LACUNA_CODE_INTERIOR,
        cost: 12,
        branch_tag: 0x1020_3040,
        ..Default::default()
    };
    let mut out = LmnkShadowVerdict {
        struct_size: size_of::<LmnkShadowVerdict>() as u32,
        status: 0xAA,
        outcome_lacuna: 0xBB,
        selected_slot: 0xCC,
        why_rejected_mask: 0xDD,
        selected_cost: 0x1122_3344,
        selected_branch_tag: 0x5566_7788,
        reserved_tail: 0x9999_9999_9999_9999,
    };
    let out0 = out;

    let mut raw = Aligned64([0u8; 256]);
    // SAFETY: Testing NULL output, +1 alignment, and Case B tail overlap.
    unsafe {
        let base = raw.0.as_mut_ptr();
        assert_eq!(ssel(&valid, ptr::null_mut()), E_NULL);
        assert_eq!(ssel(base.add(1).cast(), &mut out), E_ALIGN);
        ptr::write(
            base.cast::<LmnkShadowSelectParams>(),
            LmnkShadowSelectParams {
                struct_size: (size_of::<LmnkShadowSelectParams>() + 32) as u32,
                ..valid
            },
        );
        assert_eq!(
            ssel(base.cast(), sz_at::<LmnkShadowVerdict>(base, 96)),
            E_OV
        );
    }
    // SAFETY: Valid aligned disjoint buffers.
    check_bad_sizes(
        valid,
        |p, s| p.struct_size = s,
        |p| unsafe { ssel(p, &mut out) },
    );
    // SAFETY: Valid aligned disjoint buffers.
    check_bad_sizes(
        out,
        |o, s| o.struct_size = s,
        |o| unsafe { ssel(&valid, o) },
    );
    // SAFETY: Valid aligned disjoint buffers.
    check_same_err(
        valid,
        E_ARG,
        &[
            |p| p.zone_mode = 2,
            |p| p.flags = 1,
            |p| p.reserved_tail = 1,
            |p| p.branches[0].reserved = 1,
            |p| p.branches[0].reserved_tail = 1,
            |p| p.branches[3].reserved = 1,
            |p| p.branches[3].reserved_tail = 1,
            |p| p.active_mask = 0x11,
            |p| p.branches[0].lacuna = 4,
            |p| p.branches[2].cost = 1,
            |p| {
                p.zone_mode = SHADOW_ZONE_CONFINED;
                p.branches[0].flags = 0x10;
            },
        ],
        |p| unsafe { ssel(p, &mut out) },
    );
    // SAFETY: Valid aligned disjoint buffers.
    check_mut_cases(
        valid,
        &[
            (|p| p.required_mask = 0x02, E_POL),
            (
                |p| p.branches[0].flags = SHADOW_BRANCH_FLAG_VETOED | SHADOW_BRANCH_FLAG_MASKED,
                E_POL,
            ),
            (|p| p.branches[0].flags = SHADOW_BRANCH_FLAG_CONFINED, E_LOC),
        ],
        |p| unsafe { ssel(p, &mut out) },
    );
    assert_eq!(out, out0);
}

/// Mechanical 7-stage canonical validation-precedence matrix covering ALL 18 C-ABI exports with
/// `0xA5` sentinel atomicity verification and Miri Strict-Provenance-sound `+1` raw pointer
/// misalignment (never constructing `&T` or `&mut T` to misaligned storage).
#[test]
fn category12_all_18_exports_7stage_canonical_precedence_matrix() {
    let mut tested = [false; 18];
    let mut mis_buf = Aligned64([0xA5u8; 512]);
    let sentinel_512 = [0xA5u8; 512];

    // Exports 0..3: Pure scalar / static CStr handshakes.
    assert_eq!(lmnk_abi_version_hex(), LMNK_ABI_VERSION_HEX);
    // SAFETY: Static NUL-terminated ASCII version & status strings.
    unsafe {
        assert!(
            !CStr::from_ptr(lmnk_abi_version_string())
                .to_bytes()
                .is_empty()
        );
        assert_eq!(
            CStr::from_ptr(lmnk_status_to_string(LMNK_ERR_POINTER_OVERLAP))
                .to_str()
                .unwrap(),
            "LMNK_ERR_POINTER_OVERLAP"
        );
    }
    tested[0..3].fill(true);

    // Export 3: lmnk_abi_info --Stage 1 > 2 > 3 > Case B output zero-fill.
    rc!(lmnk_abi_info(ptr::null_mut()), LMNK_ERR_NULL_POINTER);
    rc!(lmnk_abi_info(mis!(mis_buf)), LMNK_ERR_ALIGNMENT, mis_buf.0);
    let sz_info = size_of::<LmnkAbiInfo>();
    for bad_len in [0u32, (sz_info + 257) as u32] {
        let mut b = Aligned64([0xA5u8; 128]);
        b.0[..4].copy_from_slice(&bad_len.to_le_bytes());
        rc!(lmnk_abi_info(pm(&mut b)), LMNK_ERR_STRUCT_SIZE, b.0);
    }
    let mut case_b = Aligned64([0xA5u8; 128]);
    case_b.0[..4].copy_from_slice(&((sz_info + 8) as u32).to_le_bytes());
    rc!(lmnk_abi_info(pm(&mut case_b)), LMNK_OK);
    assert!(case_b.0[sz_info..sz_info + 8].iter().all(|&b| b == 0));
    tested[3] = true;

    // Exports 4..6: topology_validate, topology_finalize, kernel_state_init.
    let mut bad_t = SpaceTopology::empty();
    bad_t.reserved = 1;
    rc!(lmnk_topology_validate(ptr::null()), E_NULL);
    rc!(lmnk_topology_validate(mis!(mis_buf)), E_ALIGN);
    rc!(lmnk_topology_validate(&bad_t), E_TOPO);
    rc!(lmnk_topology_finalize(ptr::null_mut()), E_NULL);
    rc!(lmnk_topology_finalize(mis!(mis_buf)), E_ALIGN, mis_buf.0);
    let mut bad_fin = valid_topo();
    (bad_fin.valid_port_mask, bad_fin.reserved) = (0xA5A5, 0x5A);
    rc!(lmnk_topology_finalize(&mut bad_fin), E_TOPO, bad_fin);
    rc!(
        lmnk_kernel_state_init(u16::MAX, u8::MAX, ptr::null_mut()),
        E_NULL
    );
    rc!(
        lmnk_kernel_state_init(u16::MAX, u8::MAX, mis!(mis_buf)),
        E_ALIGN,
        mis_buf.0
    );
    let mut st_raw = Aligned64([0xA5u8; size_of::<KernelState>()]);
    rc!(
        lmnk_kernel_state_init(Q15_UNIT + 1, 0, pm(&mut st_raw)),
        E_ARG,
        st_raw.0
    );
    tested[4..7].fill(true);

    // Export 7: lmnk_kernel_step --Stage 1 > 2 > 3 > 4 > 5 > 6 (-14 > -11 > -10).
    let (t, pol, par) = (valid_topo(), valid_pol(), valid_step_params());
    let mut st = KernelState::new(0x1234, 7);
    let mut pu = Aligned64([0xA5u8; size_of::<LmnkBoundaryPulse>()]);
    let mut dec =
        sentinel_sized::<LmnkKernelStepDecision, { size_of::<LmnkKernelStepDecision>() }>();
    let (mut bad_pol, mut bad_load, mut bad_ema, mut bad_st) =
        (pol, par, pol, KernelState::new(0x1234, 0));
    (
        bad_pol.struct_size,
        bad_load.load_sample_q15,
        bad_ema.bound_spec.ema_shift,
    ) = (0, Q15_UNIT + 1, 0);
    bad_st.reserved = [1; 4];

    rc!(
        kstep(
            ptr::null(),
            &pol,
            &mut st,
            &par,
            mis!(mis_buf),
            ptr::null_mut()
        ),
        E_NULL,
        st,
        mis_buf.0
    );
    rc!(
        kstep(&t, &bad_pol, &mut st, &par, pm(&mut pu), mis!(mis_buf)),
        E_ALIGN,
        st,
        pu.0,
        mis_buf.0
    );
    let mut ov = sentinel_sized::<LmnkKernelStepDecision, 256>();
    ov_atomic!(ov, E_SIZE, |b| kstep(
        &t,
        &bad_pol,
        &mut st,
        &par,
        b.cast(),
        b.cast()
    ));
    ov_atomic!(ov, E_OV, |b| kstep(
        &t,
        &pol,
        &mut st,
        &bad_load,
        b.cast(),
        b.cast()
    ));
    let mut ks = |tp: &SpaceTopology,
                  pl: &LmnkKernelPolicy,
                  s: &mut KernelState,
                  pr: &LmnkKernelStepParams,
                  want: i32| {
        rc!(
            kstep(tp, pl, s, pr, pm(&mut pu), pm(&mut dec)),
            want,
            *s,
            pu.0,
            dec.0
        );
    };
    ks(&bad_t, &bad_ema, &mut st, &bad_load, E_ARG);
    ks(&bad_t, &bad_ema, &mut st, &par, E_POL);
    ks(&bad_t, &pol, &mut bad_st, &par, E_TOPO);
    ks(&t, &pol, &mut bad_st, &par, E_STATE);
    tested[7] = true;

    // Export 8: lmnk_eval_public_default --Stage 1 > 2 > 3 > 4 > 5 (-1 > -30) > 7 (-30).
    rc!(peval(ptr::null(), mis!(mis_buf)), E_NULL, mis_buf.0);
    let sz_ev = size_of::<LmnkPublicEvalParams>();
    let mut ov_ev = Aligned64([0xA5u8; 128]);
    ov_ev.0[..4].copy_from_slice(&0u32.to_le_bytes());
    ov_atomic!(ov_ev, E_SIZE, |b| peval(b.cast_const().cast(), b.cast()));
    ov_ev.0[..4].copy_from_slice(&(sz_ev as u32).to_le_bytes());
    ov_atomic!(ov_ev, E_OV, |b| peval(b.cast_const().cast(), b.cast()));
    let mut bad_in = Aligned64([0u8; 64]);
    bad_in.0[..4].copy_from_slice(&((sz_ev + 8) as u32).to_le_bytes());
    (bad_in.0[13], bad_in.0[sz_ev]) = (POLICY_TAG_SECRET, 0x01);
    rc!(peval(pc(&bad_in), pm(&mut pu)), E_ARG, pu.0);
    let bad_ev = LmnkPublicEvalParams {
        struct_size: sz_ev as u32,
        raw_lanes4: 0x05,
        active_mask: 0x01,
        policy_tag: POLICY_TAG_SECRET,
        ..Default::default()
    };
    rc!(peval(&bad_ev, pm(&mut pu)), E_ARG, pu.0);
    tested[8] = true;

    // Exports 9..11: lmnk_lacuna_table_{validate, eval, apply_reject}.
    use liminika_ffi::{
        lmnk_lacuna_table_apply_reject as lt_rej, lmnk_lacuna_table_eval as lt_ev,
        lmnk_lacuna_table_validate as lt_val,
    };
    let vtbl = LmnkLacunaRuleTable {
        packed: *LacunaRuleTable::lossless_join().as_bytes(),
    };
    let btbl = LmnkLacunaRuleTable { packed: [0xFF; 64] };
    let vflt = LmnkRejectFilter { packed: [0u8; 64] };
    let mut out_u8 = 0xA5u8;
    rc!(lt_val(ptr::null()), E_NULL);
    rc!(lt_val(&btbl), E_STATE);
    rc!(lt_ev(&vtbl, 0xFF, 0xFF, ptr::null_mut()), E_NULL);
    let mut tov = vtbl;
    let tp = &raw mut tov;
    rc!(lt_ev(tp.cast_const(), 0xFF, 0xFF, tp.cast()), E_OV, tov);
    rc!(lt_ev(&btbl, 0, 0x10, &mut out_u8), E_ARG, out_u8);
    rc!(lt_ev(&btbl, 0, 0x01, &mut out_u8), E_STATE, out_u8);
    let mut otbl = LmnkLacunaRuleTable { packed: [0xA5; 64] };
    let otp = &raw mut otbl;
    rc!(lt_rej(otp.cast_const(), ptr::null(), otp), E_NULL, otbl);
    rc!(lt_rej(otp.cast_const(), &vflt, otp), E_OV, otbl);
    rc!(lt_rej(&btbl, &vflt, &mut otbl), E_STATE, otbl);
    tested[9..12].fill(true);

    // Export 12: lmnk_shadow_select_best --Stage 1 > 2 > 4 > 5 > 7 (-30).
    let mut sv0 = LmnkShadowVerdict {
        struct_size: 0,
        status: 0xA5,
        ..Default::default()
    };
    rc!(ssel(ptr::null(), &mut sv0), E_NULL, sv0);
    let mut ov_sh = sentinel_sized::<LmnkShadowSelectParams, 128>();
    rc!(ssel(pc(&ov_sh), mis!(mis_buf)), E_ALIGN, mis_buf.0);
    ov_atomic!(ov_sh, E_OV, |b| ssel(b.cast_const().cast(), b.cast()));
    let mut bad_sp = LmnkShadowSelectParams {
        struct_size: size_of::<LmnkShadowSelectParams>() as u32,
        active_mask: 0x01,
        zone_mode: SHADOW_ZONE_PUBLIC_ONLY,
        flags: 1,
        ..Default::default()
    };
    bad_sp.branches[0].flags = SHADOW_BRANCH_FLAG_CONFINED;
    let mut verd = sentinel_sized::<LmnkShadowVerdict, { size_of::<LmnkShadowVerdict>() }>();
    rc!(ssel(&bad_sp, pm(&mut verd)), E_ARG, verd.0);
    bad_sp.flags = 0;
    rc!(ssel(&bad_sp, pm(&mut verd)), E_LOC, verd.0);
    tested[12] = true;

    // Export 13: lmnk_trace_bank_step --Stage 1 > 2 > 4 > 5 > 6 (-10), DEPOSIT(0,0) & tail.
    let mut tbank = Aligned64([0xA5u8; size_of::<LmnkTraceBank>()]);
    let mut tp_s = LmnkTraceBankStepParams {
        op: 99,
        ..sized_def!(LmnkTraceBankStepParams)
    };
    let mut tres =
        sentinel_sized::<LmnkTraceBankStepResult, { size_of::<LmnkTraceBankStepResult>() }>();
    rc!(tstep(ptr::null_mut(), &tp_s, mis!(mis_buf)), E_NULL);
    let bad_tp = LmnkTraceBankStepParams {
        struct_size: 0,
        ..tp_s
    };
    rc!(
        tstep(pm(&mut tbank), &bad_tp, mis!(mis_buf)),
        E_ALIGN,
        tbank.0
    );
    let mut ov_tr = sentinel_sized::<LmnkTraceBankStepResult, 512>();
    ov_atomic!(ov_tr, E_OV, |b| tstep(b.cast(), &tp_s, b.cast()));
    let mut ts = |p: &LmnkTraceBankStepParams, want: i32| {
        rc!(
            tstep(pm(&mut tbank), p, pm(&mut tres)),
            want,
            tbank.0,
            tres.0
        );
    };
    ts(&tp_s, E_ARG);
    tp_s.op = LMNK_TRACE_OP_RECALL;
    ts(&tp_s, E_STATE);
    let (mut tb_ok, mut tr_ok) = (
        LmnkTraceBank::default(),
        sized_def!(LmnkTraceBankStepResult),
    );
    for mut_tp in [
        LmnkTraceBankStepParams {
            op: LMNK_TRACE_OP_DEPOSIT,
            id: 77,
            ..tp_s
        },
        LmnkTraceBankStepParams {
            op: LMNK_TRACE_OP_INIT,
            reserved_tail: 1,
            ..tp_s
        },
    ] {
        rc!(tstep(&mut tb_ok, &mut_tp, &mut tr_ok), E_ARG);
    }
    tested[13] = true;

    // Export 14: lmnk_bound_bank_observe --Stage 1 > 4 > 5 > 6 (-10) & nested specs[3].reserved.
    let mut bbank = Aligned64([0xA5u8; size_of::<LmnkBoundBank>()]);
    let mut bp_s = bound_params(99, 1);
    (bp_s.specs, bp_s.samples_q15) = ([ZERO_BOUND_SPEC; 8], [0; 8]);
    let mut bsum = Aligned64([0xA5u8; size_of::<BoundSummary>()]);
    rc!(bobs(mis!(mis_buf), &bp_s, ptr::null_mut()), E_NULL);
    ov_atomic!(bbank, E_OV, |b| bobs(b.cast(), &bp_s, b.cast()));
    let mut bo = |p: &LmnkBoundBankObserveParams, want: i32| {
        rc!(
            bobs(pm(&mut bbank), p, pm(&mut bsum)),
            want,
            bbank.0,
            bsum.0
        );
    };
    bo(&bp_s, E_ARG);
    (bp_s.op, bp_s.axis_count) = (LMNK_BOUND_OP_OBSERVE, 0);
    bo(&bp_s, E_STATE);
    let (mut bb_ok, mut bs_ok, mut bp_ok) = (
        empty_bbank(),
        BoundSummary::default(),
        bound_params(LMNK_BOUND_OP_INIT, 1),
    );
    bp_ok.samples_q15[0] = 4_000;
    rc!(bobs(&mut bb_ok, &bp_ok, &mut bs_ok), E_OK);
    (bp_ok.op, bp_ok.specs[3].reserved) = (LMNK_BOUND_OP_OBSERVE, 1);
    rc!(bobs(&mut bb_ok, &bp_ok, &mut bs_ok), E_ARG);
    tested[14] = true;

    // Export 15: lmnk_container_write --nested section-payload sub-stage (-2 > -1 > -7) & Stage 6.
    let mut wp = LmnkContainerWriteParams {
        profile_kind: CONTAINER_PROFILE_STATE,
        format_minor: 1,
        ..sized_def!(LmnkContainerWriteParams)
    };
    let (mut out_c, mut w_c) = (Aligned64([0xA5u8; 256]), 0xA5A5_usize);
    let mut cw = |p: &LmnkContainerWriteParams, s: *const LmnkSectionInput, n, cap, want| {
        rc!(
            cwrite(p, s, n, pm(&mut out_c), cap, &mut w_c),
            want,
            out_c.0,
            w_c
        );
    };
    cw(&wp, ptr::null(), 1, 256, E_NULL);
    let wp_zp = LmnkContainerWriteParams {
        profile_kind: 0,
        ..wp
    };
    cw(&wp_zp, ptr::null(), 0, 256, E_ARG);
    let null_sec = sec_in(ptr::null(), MAX_CONTAINER_BYTES + 1);
    cw(&wp, &null_sec, 1, 256, E_NULL);
    drop(cw);
    ov_atomic!(out_c, E_ARG, |b| {
        let s = sec_in(b.cast_const(), MAX_CONTAINER_BYTES + 1);
        cwrite(&wp, &s, 1, b, 256, &mut w_c)
    });
    assert_eq!(w_c, 0xA5A5_usize);
    ov_atomic!(out_c, E_OV, |b| {
        let s = sec_in(b.cast_const(), 16);
        cwrite(&wp, &s, 1, b, 256, &mut w_c)
    });
    assert_eq!(w_c, 0xA5A5_usize);
    let ok_p = [7u8; 16];
    let ok_sec = sec_in(ok_p.as_ptr(), ok_p.len());
    wp.container_flags = CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_PORTABLE_PACKAGE;
    rc!(
        cwrite(&wp, &ok_sec, 1, pm(&mut out_c), 16, &mut w_c),
        E_VER,
        out_c.0,
        w_c
    );
    tested[15] = true;

    // Exports 16..17: lmnk_container_verify & lmnk_container_find_section.
    // SAFETY: Single-base provenance & sentinel atomicity verified inside helper.
    check_container_read_stages::<LmnkContainerVerifyReport>(
        &mut mis_buf,
        0xFF,
        |b, n, o| unsafe { cverify(b, n, o) },
    );
    // SAFETY: Single-base provenance & sentinel atomicity verified inside helper.
    check_container_read_stages::<LmnkContainerSectionView>(&mut mis_buf, 0xEE, |b, n, o| unsafe {
        cfind(b, n, SECTION_KIND_KERNEL_STATE, o)
    });
    tested[16..18].fill(true);

    assert_eq!(mis_buf.0, sentinel_512);
    assert!(
        tested.iter().all(|&b| b),
        "expected all 18 C-ABI exports: {tested:?}"
    );
}
