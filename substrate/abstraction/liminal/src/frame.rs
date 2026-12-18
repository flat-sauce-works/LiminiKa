// name: substrate/abstraction/liminal/src/frame.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Universal width-4 boundary frame primitives (`Lv.0`, `#![no_std]`, `0 alloc`, `0 float`,
//! `0 unsafe`):
//! - [`CanonicalLacuna4`]: left-packed canonical 4-lane [`Lacuna`] input rejecting gapped raw bytes
//!   at ingress so hot-path table lookup executes branchlessly.
//! - [`LacunaRuleTable`]: 64-byte flat 256-state × 2-bit evaluation table obeying the 4-partition
//!   constitution (`1` Arity-0, `15` pure `Interior`, `65` `Exterior` contact, `175` `Undefined`),
//!   with O(1) point-wise verification ([`check_entry_constitution`]) and `0 float` structural diff.
//! - [`RejectFilter`]: 64-byte monotone filter (`VetoToUndefined > MaskToUnobserved > Allow`)
//!   supporting commutative-associative composition and fail-closed table application.
//! - [`BoundaryPath`], [`PathBound`], and [`Pathless`]: zero-alloc window-relative macro path
//!   tracking (`MAX_PATH_DEPTH <= 4`) and irreversible path stripping at micro/physical boundaries.
//!
//! 1. Downstream code cannot forge [`CanonicalLacuna4`] bypassing left-packed validation (`E0451`):
//!
//! ```compile_fail,E0451
//! use liminika_liminal::CanonicalLacuna4;
//! let _forged = CanonicalLacuna4(0b00_00_01_00);
//! ```
//!
//! 2. [`Pathless`] strips [`BoundaryPath`] irreversibly and exposes no `.path()` accessor (`E0599`):
//!
//! ```compile_fail,E0599
//! use liminika_liminal::{BoundaryPath, PathBound};
//! let stripped = PathBound::new(BoundaryPath::root(), 7u32).strip_path();
//! let _ = stripped.path();
//! ```

use core::fmt;
use core::mem::{align_of, size_of};

use crate::axiom::Lacuna;
use crate::invariants::{
    ATOMIC_FRAME_BYTES, BOUNDARY_PATH_ALIGN, BOUNDARY_PATH_BYTES, LACUNA_CODE_UNDEFINED,
    LACUNA_CODE_UNOBSERVED, LACUNA_CONSTITUTION_ALLOWED_MASKS, LACUNA_LANE_BITS, LACUNA_LANE_MASK,
    LACUNA_LANE1_SHIFT, LACUNA_LANE2_SHIFT, LACUNA_LANE3_SHIFT, LACUNA_PAIR_DIFF_MASK,
    LACUNA_TABLE_STATES, MAX_PATH_DEPTH, MAX_RULES_PER_CELL, REJECT_CODE_ALLOW,
    REJECT_CODE_MASK_UNOBSERVED, REJECT_CODE_VETO_UNDEFINED,
};

/// Fail-closed error returned by [`LacunaRuleTable`] and [`RejectFilter`] validation/evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LacunaTableError {
    /// Entry at `state_index` produced an output [`Lacuna`] violating the 4-partition constitution.
    ConstitutionViolation {
        /// Packed 8-bit state index (`0..=255`).
        state_index: u8,
        /// Rejected output [`Lacuna`] value.
        output: Lacuna,
    },
    /// [`RejectFilter`] entry carried the invalid 2-bit code `3`.
    InvalidFilterCode {
        /// Packed 8-bit state index (`0..=255`).
        state_index: u8,
        /// Invalid 2-bit code (`3`).
        code: u8,
    },
    /// Raw 4-lane byte violated left-packed canonical ordering (contained an `Unobserved` gap).
    NonCanonicalInput {
        /// Rejected packed 8-bit lane byte.
        raw_lanes4: u8,
    },
}

impl fmt::Display for LacunaTableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ConstitutionViolation {
                state_index,
                output,
            } => write!(
                f,
                "lacuna rule table constitution violation at state {state_index}: {output:?}"
            ),
            Self::InvalidFilterCode { state_index, code } => write!(
                f,
                "reject filter carries invalid 2-bit code {code} at state {state_index}"
            ),
            Self::NonCanonicalInput { raw_lanes4 } => write!(
                f,
                "non-canonical gapped 4-lane lacuna input: 0x{raw_lanes4:02X}"
            ),
        }
    }
}

/// Computes the dominant (`max`) 2-bit [`Lacuna`] code across all 4 packed lanes of `raw_lanes4`.
#[inline(always)]
#[must_use]
pub const fn max_lane_code4(raw_lanes4: u8) -> u8 {
    let l0 = raw_lanes4 & LACUNA_LANE_MASK;
    let l1 = (raw_lanes4 >> LACUNA_LANE1_SHIFT) & LACUNA_LANE_MASK;
    let l2 = (raw_lanes4 >> LACUNA_LANE2_SHIFT) & LACUNA_LANE_MASK;
    let l3 = (raw_lanes4 >> LACUNA_LANE3_SHIFT) & LACUNA_LANE_MASK;
    let m01 = if l0 >= l1 { l0 } else { l1 };
    let m23 = if l2 >= l3 { l2 } else { l3 };
    if m01 >= m23 { m01 } else { m23 }
}

/// Returns `true` iff `raw_lanes4` is left-packed canonical (no non-`Unobserved` lane appears
/// after an `Unobserved` lane).
#[inline(always)]
#[must_use]
pub const fn is_canonical_raw_lanes4(raw_lanes4: u8) -> bool {
    let nz0 = (raw_lanes4 & LACUNA_LANE_MASK) != LACUNA_CODE_UNOBSERVED;
    let nz1 = ((raw_lanes4 >> LACUNA_LANE1_SHIFT) & LACUNA_LANE_MASK) != LACUNA_CODE_UNOBSERVED;
    let nz2 = ((raw_lanes4 >> LACUNA_LANE2_SHIFT) & LACUNA_LANE_MASK) != LACUNA_CODE_UNOBSERVED;
    let nz3 = ((raw_lanes4 >> LACUNA_LANE3_SHIFT) & LACUNA_LANE_MASK) != LACUNA_CODE_UNOBSERVED;
    (!nz1 | nz0) & (!nz2 | nz1) & (!nz3 | nz2)
}

/// O(1) point-wise constitutional verification for a single `(raw_lanes4, output)` table entry.
#[inline(always)]
#[must_use]
pub const fn check_entry_constitution(raw_lanes4: u8, output: Lacuna) -> bool {
    let max_in = max_lane_code4(raw_lanes4);
    let allowed = LACUNA_CONSTITUTION_ALLOWED_MASKS[(max_in & LACUNA_LANE_MASK) as usize];
    (allowed & (1u8 << output.code())) != 0
}

#[inline(always)]
const fn read_packed_2bit(packed: &[u8; ATOMIC_FRAME_BYTES], state_index: u8) -> u8 {
    (packed[(state_index >> LACUNA_LANE_BITS) as usize] >> ((state_index & LACUNA_LANE_MASK) << 1))
        & LACUNA_LANE_MASK
}

#[inline(always)]
const fn write_packed_2bit(packed: &mut [u8; ATOMIC_FRAME_BYTES], state_index: u8, code: u8) {
    let byte_idx = (state_index >> LACUNA_LANE_BITS) as usize;
    let shift = (state_index & LACUNA_LANE_MASK) << 1;
    packed[byte_idx] =
        (packed[byte_idx] & !(LACUNA_LANE_MASK << shift)) | ((code & LACUNA_LANE_MASK) << shift);
}

/// Left-packed canonical 4-lane [`Lacuna`] input validated at ingress (`#[repr(transparent)]`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CanonicalLacuna4(u8);

impl CanonicalLacuna4 {
    /// Empty Arity-0 canonical input (`[Unobserved; 4]`).
    pub const EMPTY: Self = Self(0);

    /// Validates that `raw_lanes4` is left-packed canonical, returning `None` on any gap.
    #[inline(always)]
    #[must_use]
    pub const fn try_from_raw(raw_lanes4: u8) -> Option<Self> {
        if is_canonical_raw_lanes4(raw_lanes4) {
            Some(Self(raw_lanes4))
        } else {
            None
        }
    }

    /// Packs 4 [`Lacuna`] readings into a left-packed [`CanonicalLacuna4`], returning `None` if an
    /// `Unobserved` gap precedes an active lane.
    #[inline(always)]
    #[must_use]
    pub const fn try_from_lanes(lanes: [Lacuna; MAX_RULES_PER_CELL]) -> Option<Self> {
        let [l0, l1, l2, l3] = lanes;
        let raw = l0.code()
            | (l1.code() << LACUNA_LANE1_SHIFT)
            | (l2.code() << LACUNA_LANE2_SHIFT)
            | (l3.code() << LACUNA_LANE3_SHIFT);
        Self::try_from_raw(raw)
    }

    /// Compacts 4 [`Lacuna`] readings into left-packed canonical order while preserving active
    /// lane order.
    #[inline(always)]
    #[must_use]
    pub const fn pack_left(lanes: [Lacuna; MAX_RULES_PER_CELL]) -> Self {
        let mut raw = 0u8;
        let mut shift = 0u8;
        let mut i = 0usize;
        while i < MAX_RULES_PER_CELL {
            let code = lanes[i].code();
            if code != LACUNA_CODE_UNOBSERVED {
                raw |= code << shift;
                shift += LACUNA_LANE_BITS;
            }
            i += 1;
        }
        Self(raw)
    }

    /// Returns the packed canonical 8-bit representation.
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u8 {
        self.0
    }

    /// Unpacks the 4 lanes in canonical order (`lanes[0..arity]` are non-`Unobserved`).
    #[inline(always)]
    #[must_use]
    pub const fn lanes(self) -> [Lacuna; MAX_RULES_PER_CELL] {
        [
            Lacuna::from_code(self.0 & LACUNA_LANE_MASK),
            Lacuna::from_code((self.0 >> LACUNA_LANE1_SHIFT) & LACUNA_LANE_MASK),
            Lacuna::from_code((self.0 >> LACUNA_LANE2_SHIFT) & LACUNA_LANE_MASK),
            Lacuna::from_code((self.0 >> LACUNA_LANE3_SHIFT) & LACUNA_LANE_MASK),
        ]
    }

    /// Returns the number of active (non-`Unobserved`) lanes (`0..=4`).
    #[inline(always)]
    #[must_use]
    pub const fn arity(self) -> u8 {
        let n0 = ((self.0 & LACUNA_LANE_MASK) != 0) as u8;
        let n1 = (((self.0 >> LACUNA_LANE1_SHIFT) & LACUNA_LANE_MASK) != 0) as u8;
        let n2 = (((self.0 >> LACUNA_LANE2_SHIFT) & LACUNA_LANE_MASK) != 0) as u8;
        let n3 = (((self.0 >> LACUNA_LANE3_SHIFT) & LACUNA_LANE_MASK) != 0) as u8;
        n0 + n1 + n2 + n3
    }

    /// Returns the lossless dominant [`Lacuna`] across all 4 lanes.
    #[inline(always)]
    #[must_use]
    pub const fn max_lacuna(self) -> Lacuna {
        Lacuna::from_code(max_lane_code4(self.0))
    }
}

/// 64-byte flat 256-state × 2-bit [`Lacuna`] evaluation table (`#[repr(C, align(64))]`, `0 alloc`,
/// `0 float`, branchless `O(1)` lookup).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LacunaRuleTable {
    packed: [u8; ATOMIC_FRAME_BYTES],
}

impl LacunaRuleTable {
    /// Constructs the canonical lossless join table where every 4-lane state maps to its dominant
    /// [`Lacuna`] (`max_lane_code4`).
    #[must_use]
    pub const fn lossless_join() -> Self {
        let mut packed = [0u8; ATOMIC_FRAME_BYTES];
        let mut s = 0usize;
        while s < LACUNA_TABLE_STATES {
            let state = s as u8;
            write_packed_2bit(&mut packed, state, max_lane_code4(state));
            s += 1;
        }
        Self { packed }
    }

    /// Exhaustively validates all 256 entries of a raw 64-byte table against the 4-partition
    /// constitution.
    ///
    /// # Errors
    /// Returns [`LacunaTableError::ConstitutionViolation`] on the lowest-indexed illegal state.
    pub const fn validate_raw_bytes(
        packed: &[u8; ATOMIC_FRAME_BYTES],
    ) -> Result<(), LacunaTableError> {
        let mut s = 0usize;
        while s < LACUNA_TABLE_STATES {
            let state = s as u8;
            let output = Lacuna::from_code(read_packed_2bit(packed, state));
            if !check_entry_constitution(state, output) {
                return Err(LacunaTableError::ConstitutionViolation {
                    state_index: state,
                    output,
                });
            }
            s += 1;
        }
        Ok(())
    }

    /// Validates and wraps a raw 64-byte packed table.
    ///
    /// # Errors
    /// Returns [`LacunaTableError::ConstitutionViolation`] if any of the 256 states violates the
    /// 4-partition constitution.
    pub const fn try_from_bytes(
        packed: [u8; ATOMIC_FRAME_BYTES],
    ) -> Result<Self, LacunaTableError> {
        match Self::validate_raw_bytes(&packed) {
            Ok(()) => Ok(Self { packed }),
            Err(e) => Err(e),
        }
    }

    /// Validates all 256 entries of `self`.
    ///
    /// # Errors
    /// Returns [`LacunaTableError::ConstitutionViolation`] if any entry is invalid.
    #[inline]
    pub const fn validate(&self) -> Result<(), LacunaTableError> {
        Self::validate_raw_bytes(&self.packed)
    }

    /// Borrows the canonical 64-byte little-endian packed representation.
    #[inline(always)]
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; ATOMIC_FRAME_BYTES] {
        &self.packed
    }

    /// Branchless `O(1)` evaluation of a validated [`CanonicalLacuna4`] input.
    #[inline(always)]
    #[must_use]
    pub const fn eval(&self, input: CanonicalLacuna4) -> Lacuna {
        Lacuna::from_code(read_packed_2bit(&self.packed, input.raw()))
    }

    /// `O(1)` point-wise checked evaluation over raw untrusted table bytes and raw `raw_lanes4`,
    /// rejecting gapped inputs and constitutional violations without scanning all 256 entries.
    ///
    /// # Errors
    /// Returns [`LacunaTableError::NonCanonicalInput`] if `raw_lanes4` has an `Unobserved` gap, or
    /// [`LacunaTableError::ConstitutionViolation`] if the indexed entry violates the 4-partition
    /// constitution.
    #[inline]
    pub const fn eval_raw_checked(
        packed: &[u8; ATOMIC_FRAME_BYTES],
        raw_lanes4: u8,
    ) -> Result<Lacuna, LacunaTableError> {
        if !is_canonical_raw_lanes4(raw_lanes4) {
            return Err(LacunaTableError::NonCanonicalInput { raw_lanes4 });
        }
        let output = Lacuna::from_code(read_packed_2bit(packed, raw_lanes4));
        if !check_entry_constitution(raw_lanes4, output) {
            return Err(LacunaTableError::ConstitutionViolation {
                state_index: raw_lanes4,
                output,
            });
        }
        Ok(output)
    }

    /// Returns the exact count (`0..=256`) of states whose 2-bit verdict differs between `self`
    /// and `other` using pure integer XOR + popcount (`0 float`).
    #[inline]
    #[must_use]
    pub const fn structural_diff(&self, other: &Self) -> u32 {
        let mut diff = 0u32;
        let mut i = 0usize;
        while i < ATOMIC_FRAME_BYTES {
            let x = self.packed[i] ^ other.packed[i];
            let pair_diff = (x | (x >> 1)) & LACUNA_PAIR_DIFF_MASK;
            diff += pair_diff.count_ones();
            i += 1;
        }
        diff
    }
}

/// 64-byte monotone rejection filter (`#[repr(C, align(64))]`) over 256 states (`0 = Allow`,
/// `1 = MaskToUnobserved`, `2 = VetoToUndefined`, `3 = Invalid`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RejectFilter {
    packed: [u8; ATOMIC_FRAME_BYTES],
}

impl RejectFilter {
    /// Returns an identity filter that allows every base rule verdict unchanged.
    #[must_use]
    pub const fn allow_all() -> Self {
        Self {
            packed: [REJECT_CODE_ALLOW; ATOMIC_FRAME_BYTES],
        }
    }

    /// Exhaustively validates that all 256 filter entries are in `{0, 1, 2}` (rejecting code `3`).
    ///
    /// # Errors
    /// Returns [`LacunaTableError::InvalidFilterCode`] on the first entry carrying code `3`.
    pub const fn validate_raw_bytes(
        packed: &[u8; ATOMIC_FRAME_BYTES],
    ) -> Result<(), LacunaTableError> {
        let mut s = 0usize;
        while s < LACUNA_TABLE_STATES {
            let state = s as u8;
            let code = read_packed_2bit(packed, state);
            if code > REJECT_CODE_VETO_UNDEFINED {
                return Err(LacunaTableError::InvalidFilterCode {
                    state_index: state,
                    code,
                });
            }
            s += 1;
        }
        Ok(())
    }

    /// Validates and wraps a raw 64-byte packed filter.
    ///
    /// # Errors
    /// Returns [`LacunaTableError::InvalidFilterCode`] if any 2-bit entry equals `3`.
    pub const fn try_from_bytes(
        packed: [u8; ATOMIC_FRAME_BYTES],
    ) -> Result<Self, LacunaTableError> {
        match Self::validate_raw_bytes(&packed) {
            Ok(()) => Ok(Self { packed }),
            Err(e) => Err(e),
        }
    }

    /// Returns a copy of `self` with `state_index` updated to `code` (`0..=2`).
    ///
    /// # Errors
    /// Returns [`LacunaTableError::InvalidFilterCode`] when `code > 2`.
    pub const fn with_entry(mut self, state_index: u8, code: u8) -> Result<Self, LacunaTableError> {
        if code > REJECT_CODE_VETO_UNDEFINED {
            return Err(LacunaTableError::InvalidFilterCode { state_index, code });
        }
        write_packed_2bit(&mut self.packed, state_index, code);
        Ok(self)
    }

    /// Borrows the canonical 64-byte packed representation.
    #[inline(always)]
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; ATOMIC_FRAME_BYTES] {
        &self.packed
    }

    /// Monotone commutative-associative composition (`VetoToUndefined > MaskToUnobserved > Allow`).
    #[must_use]
    pub const fn compose(&self, other: &Self) -> Self {
        let mut out = [0u8; ATOMIC_FRAME_BYTES];
        let mut s = 0usize;
        while s < LACUNA_TABLE_STATES {
            let state = s as u8;
            let a = read_packed_2bit(&self.packed, state);
            let b = read_packed_2bit(&other.packed, state);
            let m = if a >= b { a } else { b };
            write_packed_2bit(&mut out, state, m);
            s += 1;
        }
        Self { packed: out }
    }

    /// Applies `self` to `base` (`Base o RejectFilter`), validating `base` and `self` across all
    /// 256 states, never demoting `Undefined`, and rejecting any constitutional violation.
    ///
    /// # Errors
    /// Returns [`LacunaTableError`] if `base` violates the 4-partition constitution, `self`
    /// contains an invalid code `3`, or `self` attempts `VetoToUndefined` on Arity-0 state `0`.
    pub const fn apply_to(
        &self,
        base: &LacunaRuleTable,
    ) -> Result<LacunaRuleTable, LacunaTableError> {
        if let Err(e) = base.validate() {
            return Err(e);
        }
        if let Err(e) = Self::validate_raw_bytes(&self.packed) {
            return Err(e);
        }
        let mut out = [0u8; ATOMIC_FRAME_BYTES];
        let mut s = 0usize;
        while s < LACUNA_TABLE_STATES {
            let state = s as u8;
            let b = read_packed_2bit(&base.packed, state);
            let f = read_packed_2bit(&self.packed, state);
            let res_code = if b == LACUNA_CODE_UNDEFINED || f == REJECT_CODE_VETO_UNDEFINED {
                LACUNA_CODE_UNDEFINED
            } else if f == REJECT_CODE_MASK_UNOBSERVED {
                LACUNA_CODE_UNOBSERVED
            } else if f == REJECT_CODE_ALLOW {
                b
            } else {
                LACUNA_CODE_UNDEFINED
            };
            let res_lacuna = Lacuna::from_code(res_code);
            if !check_entry_constitution(state, res_lacuna) {
                return Err(LacunaTableError::ConstitutionViolation {
                    state_index: state,
                    output: res_lacuna,
                });
            }
            write_packed_2bit(&mut out, state, res_code);
            s += 1;
        }
        Ok(LacunaRuleTable { packed: out })
    }
}

/// Zero-allocation window-relative macro boundary path (`depth <= MAX_PATH_DEPTH = 4`, independent
/// of `BoundaryPulse::reserved[16]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BoundaryPath {
    segments: [u16; MAX_PATH_DEPTH],
    depth: u8,
    dominant_lacuna: u8,
    scope_summary: u16,
}

impl BoundaryPath {
    /// Returns the empty depth-0 root boundary path.
    #[inline(always)]
    #[must_use]
    pub const fn root() -> Self {
        Self {
            segments: [0; MAX_PATH_DEPTH],
            depth: 0,
            dominant_lacuna: LACUNA_CODE_UNOBSERVED,
            scope_summary: 0,
        }
    }

    /// Appends one relative path segment, monotonically folding `lacuna` and accumulating
    /// `scope_bits`. Returns `None` fail-closed when `depth >= MAX_PATH_DEPTH`.
    #[inline]
    #[must_use]
    pub const fn push(mut self, segment: u16, lacuna: Lacuna, scope_bits: u16) -> Option<Self> {
        if (self.depth as usize) >= MAX_PATH_DEPTH {
            return None;
        }
        self.segments[self.depth as usize] = segment;
        self.depth += 1;
        self.dominant_lacuna = Lacuna::from_code(self.dominant_lacuna)
            .fold_lossless(lacuna)
            .code();
        self.scope_summary |= scope_bits;
        Some(self)
    }

    /// Returns the number of recorded relative path segments (`0..=4`).
    #[inline(always)]
    #[must_use]
    pub const fn depth(&self) -> u8 {
        self.depth
    }

    /// Returns the active relative path segments slice (`len == depth`).
    #[inline(always)]
    #[must_use]
    pub fn segments(&self) -> &[u16] {
        let len = (self.depth as usize).min(MAX_PATH_DEPTH);
        &self.segments[..len]
    }

    /// Returns the monotonically folded [`Lacuna`] along this path.
    #[inline(always)]
    #[must_use]
    pub const fn dominant_lacuna(&self) -> Lacuna {
        Lacuna::from_code(self.dominant_lacuna)
    }

    /// Returns the accumulated scope bit summary along this path.
    #[inline(always)]
    #[must_use]
    pub const fn scope_summary(&self) -> u16 {
        self.scope_summary
    }
}

/// Macro-layer (`R1`) value paired with its window-relative [`BoundaryPath`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PathBound<T> {
    path: BoundaryPath,
    value: T,
}

impl<T> PathBound<T> {
    /// Attaches a window-relative [`BoundaryPath`] to `value` for macro-layer decisioning.
    #[inline(always)]
    #[must_use]
    pub const fn new(path: BoundaryPath, value: T) -> Self {
        Self { path, value }
    }

    /// Returns the recorded macro [`BoundaryPath`].
    #[inline(always)]
    #[must_use]
    pub const fn path(&self) -> BoundaryPath {
        self.path
    }

    /// Borrows the carried value.
    #[inline(always)]
    #[must_use]
    pub const fn value(&self) -> &T {
        &self.value
    }

    /// Irreversibly strips [`BoundaryPath`] at the interpretation-to-physical/external boundary,
    /// yielding a path-free [`Pathless<T>`].
    #[inline(always)]
    #[must_use]
    pub fn strip_path(self) -> Pathless<T> {
        Pathless { value: self.value }
    }
}

/// Micro/physical/external-boundary value whose macro [`BoundaryPath`] has been irreversibly
/// stripped (`#[repr(transparent)]`, zero runtime overhead).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pathless<T> {
    value: T,
}

impl<T> Pathless<T> {
    /// Borrows the path-stripped value.
    #[inline(always)]
    #[must_use]
    pub const fn as_ref(&self) -> &T {
        &self.value
    }

    /// Consumes the wrapper and yields the path-stripped value.
    #[inline(always)]
    #[must_use]
    pub fn into_inner(self) -> T {
        self.value
    }
}

const _: () = {
    assert!(size_of::<CanonicalLacuna4>() == 1);
    assert!(align_of::<CanonicalLacuna4>() == 1);
    assert!(size_of::<LacunaRuleTable>() == ATOMIC_FRAME_BYTES);
    assert!(align_of::<LacunaRuleTable>() == ATOMIC_FRAME_BYTES);
    assert!(size_of::<RejectFilter>() == ATOMIC_FRAME_BYTES);
    assert!(align_of::<RejectFilter>() == ATOMIC_FRAME_BYTES);
    assert!(size_of::<BoundaryPath>() == BOUNDARY_PATH_BYTES);
    assert!(align_of::<BoundaryPath>() == BOUNDARY_PATH_ALIGN);
    assert!(LacunaRuleTable::lossless_join().validate().is_ok());
    assert!(
        RejectFilter::allow_all()
            .apply_to(&LacunaRuleTable::lossless_join())
            .is_ok()
    );
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_lacuna4_rejects_gaps_and_preserves_left_packed_states() {
        assert_eq!(CanonicalLacuna4::EMPTY.raw(), 0);
        assert_eq!(CanonicalLacuna4::EMPTY.arity(), 0);
        assert_eq!(CanonicalLacuna4::EMPTY.max_lacuna(), Lacuna::Unobserved);

        let mut canonical_count = 0usize;
        for raw in 0u8..=255 {
            let opt = CanonicalLacuna4::try_from_raw(raw);
            if is_canonical_raw_lanes4(raw) {
                let c = opt.expect("canonical byte accepted");
                assert_eq!(c.raw(), raw);
                let lanes = c.lanes();
                assert_eq!(CanonicalLacuna4::try_from_lanes(lanes), Some(c));
                canonical_count += 1;
            } else {
                assert!(opt.is_none(), "gapped byte 0x{raw:02X} must fail closed");
            }
        }
        // Valid left-packed states over 4 lanes with 3 non-zero codes: 1 + 3 + 9 + 27 + 81 = 121.
        assert_eq!(canonical_count, 121);

        let compacted = CanonicalLacuna4::pack_left([
            Lacuna::Unobserved,
            Lacuna::Interior,
            Lacuna::Unobserved,
            Lacuna::Exterior,
        ]);
        assert_eq!(
            compacted.lanes(),
            [
                Lacuna::Interior,
                Lacuna::Exterior,
                Lacuna::Unobserved,
                Lacuna::Unobserved
            ]
        );
        assert_eq!(compacted.arity(), 2);
        assert_eq!(compacted.max_lacuna(), Lacuna::Exterior);
    }

    #[test]
    fn lacuna_rule_table_enforces_four_partition_constitution_across_all_256_states() {
        let mut counts = [0usize; 4];
        for s in 0u8..=255 {
            counts[max_lane_code4(s) as usize] += 1;
        }
        assert_eq!(counts, [1, 15, 65, 175]);

        let join = LacunaRuleTable::lossless_join();
        assert!(join.validate().is_ok());

        for s in 0u8..=255 {
            if let Some(c) = CanonicalLacuna4::try_from_raw(s) {
                assert_eq!(join.eval(c), c.max_lacuna());
                assert_eq!(
                    LacunaRuleTable::eval_raw_checked(join.as_bytes(), s),
                    Ok(c.max_lacuna())
                );
            } else {
                assert_eq!(
                    LacunaRuleTable::eval_raw_checked(join.as_bytes(), s),
                    Err(LacunaTableError::NonCanonicalInput { raw_lanes4: s })
                );
            }
        }

        // Mutating one entry in each partition to an illegal output fails both validate and O(1) eval.
        let illegal_cases = [
            (0x00u8, Lacuna::Interior),
            (0x01u8, Lacuna::Exterior),
            (0x02u8, Lacuna::Interior),
            (0x03u8, Lacuna::Exterior),
        ];
        for (state, bad_out) in illegal_cases {
            let mut raw = *join.as_bytes();
            write_packed_2bit(&mut raw, state, bad_out.code());
            assert_eq!(
                LacunaRuleTable::try_from_bytes(raw),
                Err(LacunaTableError::ConstitutionViolation {
                    state_index: state,
                    output: bad_out,
                })
            );
            assert_eq!(
                LacunaRuleTable::eval_raw_checked(&raw, state),
                Err(LacunaTableError::ConstitutionViolation {
                    state_index: state,
                    output: bad_out,
                })
            );
        }
    }

    #[test]
    fn reject_filter_laws_and_structural_diff_hold() {
        let join = LacunaRuleTable::lossless_join();
        let f_mask = RejectFilter::allow_all()
            .with_entry(0x01, REJECT_CODE_MASK_UNOBSERVED)
            .expect("mask interior");
        let f_veto = RejectFilter::allow_all()
            .with_entry(0x01, REJECT_CODE_VETO_UNDEFINED)
            .expect("veto interior")
            .with_entry(0x02, REJECT_CODE_MASK_UNOBSERVED)
            .expect("mask exterior");
        let f_extra = RejectFilter::allow_all()
            .with_entry(0x02, REJECT_CODE_VETO_UNDEFINED)
            .expect("veto exterior");

        // Commutativity and associativity of monotone composition (`Veto > Mask > Allow`).
        assert_eq!(f_mask.compose(&f_veto), f_veto.compose(&f_mask));
        assert_eq!(
            f_mask.compose(&f_veto).compose(&f_extra),
            f_mask.compose(&f_veto.compose(&f_extra))
        );

        let composed = f_mask.compose(&f_veto);
        let filtered = composed.apply_to(&join).expect("valid filtered table");
        assert_eq!(
            filtered.eval(CanonicalLacuna4::try_from_raw(0x01).unwrap()),
            Lacuna::Undefined
        );
        assert_eq!(
            filtered.eval(CanonicalLacuna4::try_from_raw(0x02).unwrap()),
            Lacuna::Unobserved
        );
        // Undefined state 0x03 is never demoted even under MaskToUnobserved.
        let mask_undef = RejectFilter::allow_all()
            .with_entry(0x03, REJECT_CODE_MASK_UNOBSERVED)
            .unwrap();
        let kept_undef = mask_undef.apply_to(&join).expect("undef stays undef");
        assert_eq!(
            kept_undef.eval(CanonicalLacuna4::try_from_raw(0x03).unwrap()),
            Lacuna::Undefined
        );
        assert_eq!(join.structural_diff(&filtered), 2);
        assert_eq!(join.structural_diff(&join), 0);

        // Invalid filter code `3` and Arity-0 VetoToUndefined both fail closed.
        assert_eq!(
            RejectFilter::allow_all().with_entry(0x05, 3),
            Err(LacunaTableError::InvalidFilterCode {
                state_index: 0x05,
                code: 3
            })
        );
        let mut bad_filter_bytes = [0u8; ATOMIC_FRAME_BYTES];
        write_packed_2bit(&mut bad_filter_bytes, 0x09, 3);
        assert_eq!(
            RejectFilter::try_from_bytes(bad_filter_bytes),
            Err(LacunaTableError::InvalidFilterCode {
                state_index: 0x09,
                code: 3
            })
        );
        let veto_zero = RejectFilter::allow_all()
            .with_entry(0x00, REJECT_CODE_VETO_UNDEFINED)
            .unwrap();
        assert_eq!(
            veto_zero.apply_to(&join),
            Err(LacunaTableError::ConstitutionViolation {
                state_index: 0x00,
                output: Lacuna::Undefined
            })
        );

        // Exercise Display formatting for all LacunaTableError variants (`#![no_std]` stack sink).
        struct CountSink(usize);
        impl fmt::Write for CountSink {
            fn write_str(&mut self, s: &str) -> fmt::Result {
                self.0 += s.len();
                Ok(())
            }
        }
        let errs = [
            LacunaTableError::ConstitutionViolation {
                state_index: 0,
                output: Lacuna::Undefined,
            },
            LacunaTableError::InvalidFilterCode {
                state_index: 1,
                code: 3,
            },
            LacunaTableError::NonCanonicalInput { raw_lanes4: 0x04 },
        ];
        for err in errs {
            let mut sink = CountSink(0);
            core::fmt::write(&mut sink, core::format_args!("{err}")).expect("fmt");
            assert!(sink.0 > 0);
        }
    }

    #[test]
    fn boundary_path_and_path_stripping_enforce_depth_cap() {
        let p0 = BoundaryPath::root();
        assert_eq!(p0.depth(), 0);
        assert!(p0.segments().is_empty());

        let p1 = p0.push(10, Lacuna::Interior, 0b0001).unwrap();
        let p2 = p1.push(20, Lacuna::Exterior, 0b0010).unwrap();
        let p3 = p2.push(30, Lacuna::Interior, 0b0100).unwrap();
        let p4 = p3.push(40, Lacuna::Unobserved, 0b1000).unwrap();
        assert_eq!(p4.depth(), 4);
        assert_eq!(p4.segments(), &[10, 20, 30, 40]);
        assert_eq!(p4.dominant_lacuna(), Lacuna::Exterior);
        assert_eq!(p4.scope_summary(), 0b1111);
        assert!(p4.push(50, Lacuna::Interior, 0).is_none());

        let bound = PathBound::new(p4, 0xCAFEu32);
        assert_eq!(bound.path(), p4);
        assert_eq!(*bound.value(), 0xCAFEu32);
        let stripped: Pathless<u32> = bound.strip_path();
        assert_eq!(*stripped.as_ref(), 0xCAFEu32);
        assert_eq!(stripped.into_inner(), 0xCAFEu32);
    }
}
