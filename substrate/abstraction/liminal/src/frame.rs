// name: substrate/abstraction/liminal/src/frame.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Universal width-4 boundary frame primitives (`Lv.0`, `#![no_std]`, `0 alloc`, `0 float`,
//! `0 unsafe`):
//! - [`Lanes4`]: position-preserving 4-lane [`Lacuna`] input (all `256` states) validated against
//!   an explicit 4-bit `active_mask` at ingress so inactive lanes cannot carry stray bits and
//!   hot-path table lookup executes branchlessly.
//! - [`LacunaRuleTable`]: 64-byte flat 256-state × 2-bit evaluation table obeying the 4-partition
//!   constitution (`1` Arity-0, `15` pure `Interior`, `65` `Exterior` contact, `175` `Undefined`),
//!   with O(1) point-wise verification ([`check_entry_constitution`]) and `0 float` structural diff.
//! - [`RejectFilter`]: 64-byte monotone filter (`VetoToUndefined > MaskToUnobserved > Allow`)
//!   supporting commutative-associative composition and fail-closed table application.
//! - [`BoundaryPath`], [`PathBound`], and [`Pathless`]: zero-alloc window-relative macro path
//!   tracking (`MAX_PATH_DEPTH <= 4`) and irreversible path stripping at micro/physical boundaries.
//!
//! 1. Downstream code cannot forge [`Lanes4`] bypassing `active_mask` validation (`E0451`):
//!
//! ```compile_fail,E0451
//! use liminika_liminal::Lanes4;
//! let _forged = Lanes4(0b00_00_01_00);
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
    ATOMIC_FRAME_BYTES, BOUNDARY_PATH_ALIGN, BOUNDARY_PATH_BYTES, LACUNA_CODE_EXTERIOR,
    LACUNA_CODE_INTERIOR, LACUNA_CODE_UNDEFINED, LACUNA_CODE_UNOBSERVED,
    LACUNA_CONSTITUTION_ALLOWED_MASKS, LACUNA_LANE_BITS, LACUNA_LANE_MASK, LACUNA_LANE1_SHIFT,
    LACUNA_LANE2_SHIFT, LACUNA_LANE3_SHIFT, LACUNA_PAIR_DIFF_MASK, LACUNA_TABLE_STATES,
    LANES4_ACTIVE_MASK_ALL, MAX_PATH_DEPTH, MAX_RULES_PER_CELL, REJECT_CODE_ALLOW,
    REJECT_CODE_MASK_UNOBSERVED, REJECT_CODE_VETO_UNDEFINED, STATE_MASK256_BIT_MASK,
    STATE_MASK256_WORD_SHIFT, STATE_MASK256_WORDS,
};
use crate::shadow::StateMask256;

/// Exact 256-state counterfactual mirror verification report over a 64-byte [`LacunaRuleTable`]
/// (`0 alloc`, `0 float`, `#![no_std]`):
/// - `lane_mirror_diff`: states where reversing lane positions `[l0, l1, l2, l3] -> [l3, l2, l1, l0]`
///   changes the verdict (`EMPTY` for lane-symmetric tables such as `lossless_join`).
/// - `undefined_absorption_violations`: any of the 175 `Undefined`-containing states failing to
///   absorb to [`Lacuna::Undefined`] (always `EMPTY` for constitutional tables).
/// - `exterior_monotonicity_violations`: any state where degrading an `Interior` lane to `Exterior`
///   improperly retains [`Lacuna::Interior`] (always `EMPTY` for constitutional tables).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CounterfactualMirrorReport {
    /// States whose verdict differs under lane reversal `[l0, l1, l2, l3] -> [l3, l2, l1, l0]`.
    pub lane_mirror_diff: StateMask256,
    /// `Undefined`-containing states violating strict absorption to [`Lacuna::Undefined`].
    pub undefined_absorption_violations: StateMask256,
    /// States where degrading an `Interior` input lane to `Exterior` yields [`Lacuna::Interior`].
    pub exterior_monotonicity_violations: StateMask256,
}

impl CounterfactualMirrorReport {
    /// Returns `true` iff both constitutional absorption and exterior-degradation monotonicity
    /// hold across all 256 states (`0` violations).
    #[inline(always)]
    #[must_use]
    pub const fn is_constitutionally_clean(&self) -> bool {
        self.undefined_absorption_violations.is_empty()
            && self.exterior_monotonicity_violations.is_empty()
    }
}

#[inline(always)]
const fn mirror_raw_lanes4(raw: u8) -> u8 {
    let l0 = raw & LACUNA_LANE_MASK;
    let l1 = (raw >> LACUNA_LANE1_SHIFT) & LACUNA_LANE_MASK;
    let l2 = (raw >> LACUNA_LANE2_SHIFT) & LACUNA_LANE_MASK;
    let l3 = (raw >> LACUNA_LANE3_SHIFT) & LACUNA_LANE_MASK;
    l3 | (l2 << LACUNA_LANE1_SHIFT) | (l1 << LACUNA_LANE2_SHIFT) | (l0 << LACUNA_LANE3_SHIFT)
}

/// Fail-closed error returned by [`LacunaRuleTable`] and [`RejectFilter`] validation/evaluation.
#[non_exhaustive]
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
    /// Raw 4-lane byte or `active_mask` violated lane-mask bounds (`(active_mask & !0x0F) != 0` or
    /// an inactive lane carried a non-`Unobserved` 2-bit code).
    InvalidLaneInput {
        /// Rejected packed 8-bit lane byte.
        raw_lanes4: u8,
        /// Rejected 4-bit active parent/lane mask.
        active_mask: u8,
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
            Self::InvalidLaneInput {
                raw_lanes4,
                active_mask,
            } => write!(
                f,
                "invalid 4-lane lacuna input 0x{raw_lanes4:02X} for active_mask 0x{active_mask:02X}"
            ),
        }
    }
}

impl core::error::Error for LacunaTableError {}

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

/// Returns `true` iff `active_mask` uses only the low 4 bits (`0x00..=0x0F`) and every inactive
/// lane (`(active_mask & (1 << i)) == 0`) carries `LACUNA_CODE_UNOBSERVED` (`0`).
#[inline(always)]
#[must_use]
pub const fn is_valid_raw_lanes4(raw_lanes4: u8, active_mask: u8) -> bool {
    if (active_mask & !LANES4_ACTIVE_MASK_ALL) != 0 {
        return false;
    }
    let mut i = 0u8;
    while (i as usize) < MAX_RULES_PER_CELL {
        let code = (raw_lanes4 >> (i * LACUNA_LANE1_SHIFT)) & LACUNA_LANE_MASK;
        if (active_mask & (1u8 << i)) == 0 && code != LACUNA_CODE_UNOBSERVED {
            return false;
        }
        i += 1;
    }
    true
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

/// Position-preserving 4-lane [`Lacuna`] input validated at ingress (`#[repr(transparent)]`,
/// covering all `256` 4-lane slot states without collapsing parent identity).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Lanes4(u8);

impl Lanes4 {
    /// Empty Arity-0 input (`[Unobserved; 4]`).
    pub const EMPTY: Self = Self(0);

    /// Validates `raw_lanes4` against `active_mask` (`0x00..=0x0F`), rejecting upper mask bits
    /// (`(active_mask & !0x0F) != 0`) and any non-`Unobserved` value in an inactive lane.
    ///
    /// # Errors
    /// Returns [`LacunaTableError::InvalidLaneInput`] on invalid `active_mask` or inactive-lane
    /// garbage bits.
    #[inline(always)]
    pub const fn try_from_raw(raw_lanes4: u8, active_mask: u8) -> Result<Self, LacunaTableError> {
        if is_valid_raw_lanes4(raw_lanes4, active_mask) {
            Ok(Self(raw_lanes4))
        } else {
            Err(LacunaTableError::InvalidLaneInput {
                raw_lanes4,
                active_mask,
            })
        }
    }

    /// Packs 4 position-preserving [`Lacuna`] readings into [`Lanes4`] validated against
    /// `active_mask` (`0x00..=0x0F`).
    ///
    /// # Errors
    /// Returns [`LacunaTableError::InvalidLaneInput`] if `active_mask` has upper bits set or any
    /// inactive slot carries a non-`Unobserved` reading.
    #[inline(always)]
    pub const fn try_from_lanes(
        lanes: [Lacuna; MAX_RULES_PER_CELL],
        active_mask: u8,
    ) -> Result<Self, LacunaTableError> {
        let [l0, l1, l2, l3] = lanes;
        let raw = l0.code()
            | (l1.code() << LACUNA_LANE1_SHIFT)
            | (l2.code() << LACUNA_LANE2_SHIFT)
            | (l3.code() << LACUNA_LANE3_SHIFT);
        Self::try_from_raw(raw, active_mask)
    }

    /// Packs 4 [`Lacuna`] readings where all 4 lane positions are wired (`active_mask = 0x0F`).
    #[inline(always)]
    #[must_use]
    pub const fn from_all_lanes(lanes: [Lacuna; MAX_RULES_PER_CELL]) -> Self {
        let [l0, l1, l2, l3] = lanes;
        Self(
            l0.code()
                | (l1.code() << LACUNA_LANE1_SHIFT)
                | (l2.code() << LACUNA_LANE2_SHIFT)
                | (l3.code() << LACUNA_LANE3_SHIFT),
        )
    }

    /// Returns the packed 8-bit position-preserving representation.
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u8 {
        self.0
    }

    /// Unpacks the 4 lanes in exact slot position order (`0..4`).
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

    /// Returns the 4-bit bitmask of observed (non-`Unobserved`) lanes (`0x00..=0x0F`).
    #[inline(always)]
    #[must_use]
    pub const fn observed_mask(self) -> u8 {
        let mut mask = 0u8;
        let mut i = 0u8;
        while (i as usize) < MAX_RULES_PER_CELL {
            let code = (self.0 >> (i * LACUNA_LANE1_SHIFT)) & LACUNA_LANE_MASK;
            if code != LACUNA_CODE_UNOBSERVED {
                mask |= 1u8 << i;
            }
            i += 1;
        }
        mask
    }

    /// Returns the number of observed (non-`Unobserved`) lanes (`0..=4`).
    #[inline(always)]
    #[must_use]
    pub const fn arity(self) -> u8 {
        self.observed_mask().count_ones() as u8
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

    /// Branchless `O(1)` evaluation of a validated position-preserving [`Lanes4`] input.
    #[inline(always)]
    #[must_use]
    pub const fn eval(&self, input: Lanes4) -> Lacuna {
        Lacuna::from_code(read_packed_2bit(&self.packed, input.raw()))
    }

    /// `O(1)` point-wise checked evaluation over raw untrusted table bytes, `raw_lanes4`, and
    /// `active_mask`, rejecting invalid masks, inactive-lane garbage bits, and constitutional
    /// violations without scanning all 256 entries.
    ///
    /// # Errors
    /// Returns [`LacunaTableError::InvalidLaneInput`] if `active_mask` has upper bits set or any
    /// inactive lane is non-`Unobserved`, or [`LacunaTableError::ConstitutionViolation`] if the
    /// indexed entry violates the 4-partition constitution.
    #[inline]
    pub const fn eval_raw_checked(
        packed: &[u8; ATOMIC_FRAME_BYTES],
        raw_lanes4: u8,
        active_mask: u8,
    ) -> Result<Lacuna, LacunaTableError> {
        if !is_valid_raw_lanes4(raw_lanes4, active_mask) {
            return Err(LacunaTableError::InvalidLaneInput {
                raw_lanes4,
                active_mask,
            });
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

    /// Returns the exact 256-state preimage `f^{-1}(target)` as a [`StateMask256`] bitset
    /// (`0 alloc`, `0 float`).
    #[must_use]
    pub const fn explain_mask(&self, target: Lacuna) -> StateMask256 {
        let target_code = target.code();
        let mut words = [0u64; STATE_MASK256_WORDS];
        let mut s = 0usize;
        while s < LACUNA_TABLE_STATES {
            let state = s as u8;
            if read_packed_2bit(&self.packed, state) == target_code {
                words[s >> STATE_MASK256_WORD_SHIFT] |= 1u64 << (s & STATE_MASK256_BIT_MASK);
            }
            s += 1;
        }
        StateMask256::from_words(words)
    }

    /// Returns the exact 256-state [`StateMask256`] of inputs whose 2-bit verdict differs between
    /// `self` and `other` (`0 alloc`, `0 float`).
    #[must_use]
    pub const fn diff_mask(&self, other: &Self) -> StateMask256 {
        let mut words = [0u64; STATE_MASK256_WORDS];
        let mut s = 0usize;
        while s < LACUNA_TABLE_STATES {
            let state = s as u8;
            if read_packed_2bit(&self.packed, state) != read_packed_2bit(&other.packed, state) {
                words[s >> STATE_MASK256_WORD_SHIFT] |= 1u64 << (s & STATE_MASK256_BIT_MASK);
            }
            s += 1;
        }
        StateMask256::from_words(words)
    }

    /// Executes an exhaustive 256-state `OutOfExecution` counterfactual mirror audit (`0 alloc`,
    /// `0 float`, `#![no_std]`):
    /// 1. Lane mirror symmetry (`[l0, l1, l2, l3] -> [l3, l2, l1, l0]`),
    /// 2. Strict absorption of all `175` `Undefined`-containing states to [`Lacuna::Undefined`],
    /// 3. Exterior-degradation monotonicity: replacing any `Interior` lane with `Exterior` never
    ///    retains [`Lacuna::Interior`].
    #[must_use]
    pub const fn counterfactual_mirror(&self) -> CounterfactualMirrorReport {
        let mut mirror_diff = [0u64; STATE_MASK256_WORDS];
        let mut undef_viol = [0u64; STATE_MASK256_WORDS];
        let mut ext_viol = [0u64; STATE_MASK256_WORDS];
        let mut s = 0usize;
        while s < LACUNA_TABLE_STATES {
            let state = s as u8;
            let out = read_packed_2bit(&self.packed, state);
            let mirrored_out = read_packed_2bit(&self.packed, mirror_raw_lanes4(state));
            let word = s >> STATE_MASK256_WORD_SHIFT;
            let bit = 1u64 << (s & STATE_MASK256_BIT_MASK);
            if out != mirrored_out {
                mirror_diff[word] |= bit;
            }
            if max_lane_code4(state) == LACUNA_CODE_UNDEFINED && out != LACUNA_CODE_UNDEFINED {
                undef_viol[word] |= bit;
            }
            let mut lane = 0u8;
            while (lane as usize) < MAX_RULES_PER_CELL {
                let shift = lane * LACUNA_LANE1_SHIFT;
                let code = (state >> shift) & LACUNA_LANE_MASK;
                if code == LACUNA_CODE_INTERIOR {
                    let degraded =
                        (state & !(LACUNA_LANE_MASK << shift)) | (LACUNA_CODE_EXTERIOR << shift);
                    if read_packed_2bit(&self.packed, degraded) == LACUNA_CODE_INTERIOR {
                        ext_viol[word] |= bit;
                    }
                }
                lane += 1;
            }
            s += 1;
        }
        CounterfactualMirrorReport {
            lane_mirror_diff: StateMask256::from_words(mirror_diff),
            undefined_absorption_violations: StateMask256::from_words(undef_viol),
            exterior_monotonicity_violations: StateMask256::from_words(ext_viol),
        }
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
    assert!(size_of::<Lanes4>() == 1);
    assert!(align_of::<Lanes4>() == 1);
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
    fn lanes4_enforces_active_mask_boundary_cases_and_preserves_all_256_positions() {
        assert_eq!(Lanes4::EMPTY.raw(), 0);
        assert_eq!(Lanes4::EMPTY.arity(), 0);
        assert_eq!(Lanes4::EMPTY.observed_mask(), 0);
        assert_eq!(Lanes4::EMPTY.max_lacuna(), Lacuna::Unobserved);

        // Case 1: active_mask == 0 && raw_lanes4 == 0 -> valid Arity-0 Unobserved.
        assert_eq!(Lanes4::try_from_raw(0x00, 0x00), Ok(Lanes4::EMPTY));

        // Case 2: active_mask == 0 && raw_lanes4 != 0 -> Fail-Closed InvalidLaneInput.
        for raw in 1u8..=255 {
            assert_eq!(
                Lanes4::try_from_raw(raw, 0x00),
                Err(LacunaTableError::InvalidLaneInput {
                    raw_lanes4: raw,
                    active_mask: 0x00,
                })
            );
        }

        // Case 3: upper 4 bits of active_mask non-zero -> Fail-Closed InvalidLaneInput.
        for bad_mask in [0x10u8, 0x20, 0x40, 0x80, 0x1F, 0xFF] {
            assert_eq!(
                Lanes4::try_from_raw(0x00, bad_mask),
                Err(LacunaTableError::InvalidLaneInput {
                    raw_lanes4: 0x00,
                    active_mask: bad_mask,
                })
            );
        }

        // Case 4: gapped position-preserving (U, I, U, U) = 0x04 valid for 0b0010, rejected for 0b0001.
        let gapped = Lanes4::try_from_lanes(
            [
                Lacuna::Unobserved,
                Lacuna::Interior,
                Lacuna::Unobserved,
                Lacuna::Unobserved,
            ],
            0b0010,
        )
        .expect("gapped position-preserving lane 1 accepted");
        assert_eq!(gapped.raw(), 0x04);
        assert_eq!(gapped.observed_mask(), 0b0010);
        assert_eq!(gapped.arity(), 1);
        assert_eq!(
            Lanes4::try_from_raw(0x04, 0b0001),
            Err(LacunaTableError::InvalidLaneInput {
                raw_lanes4: 0x04,
                active_mask: 0b0001,
            })
        );

        // Full 256-state roundtrip under active_mask = 0x0F.
        for raw in 0u8..=255 {
            let l4 = Lanes4::try_from_raw(raw, LANES4_ACTIVE_MASK_ALL).expect("all 256 valid");
            assert_eq!(l4.raw(), raw);
            let lanes = l4.lanes();
            assert_eq!(Lanes4::from_all_lanes(lanes), l4);
            assert_eq!(Lanes4::try_from_lanes(lanes, l4.observed_mask()), Ok(l4));
        }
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
            let l4 = Lanes4::try_from_raw(s, LANES4_ACTIVE_MASK_ALL).expect("valid state");
            assert_eq!(join.eval(l4), l4.max_lacuna());
            assert_eq!(
                LacunaRuleTable::eval_raw_checked(join.as_bytes(), s, LANES4_ACTIVE_MASK_ALL),
                Ok(l4.max_lacuna())
            );
        }
        assert_eq!(
            LacunaRuleTable::eval_raw_checked(join.as_bytes(), 0x04, 0b0010),
            Ok(Lacuna::Interior)
        );
        assert_eq!(
            LacunaRuleTable::eval_raw_checked(join.as_bytes(), 0x04, 0b0001),
            Err(LacunaTableError::InvalidLaneInput {
                raw_lanes4: 0x04,
                active_mask: 0b0001,
            })
        );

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
                LacunaRuleTable::eval_raw_checked(&raw, state, LANES4_ACTIVE_MASK_ALL),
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
            filtered.eval(Lanes4::try_from_raw(0x01, 0b0001).unwrap()),
            Lacuna::Undefined
        );
        assert_eq!(
            filtered.eval(Lanes4::try_from_raw(0x02, 0b0001).unwrap()),
            Lacuna::Unobserved
        );
        // Undefined state 0x03 is never demoted even under MaskToUnobserved.
        let mask_undef = RejectFilter::allow_all()
            .with_entry(0x03, REJECT_CODE_MASK_UNOBSERVED)
            .unwrap();
        let kept_undef = mask_undef.apply_to(&join).expect("undef stays undef");
        assert_eq!(
            kept_undef.eval(Lanes4::try_from_raw(0x03, 0b0001).unwrap()),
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
            LacunaTableError::InvalidLaneInput {
                raw_lanes4: 0x04,
                active_mask: 0b0001,
            },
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

    #[test]
    fn state_mask256_relative_complement_and_counterfactual_mirror_invariants() {
        assert!(StateMask256::admitted_universe(0x10).is_none());
        let u0 = StateMask256::admitted_universe(0b0000).expect("k=0");
        let u1 = StateMask256::admitted_universe(0b0001).expect("k=1");
        let u2 = StateMask256::admitted_universe(0b0101).expect("k=2");
        let u4 = StateMask256::admitted_universe(0b1111).expect("k=4");
        assert_eq!(u0.count(), 1);
        assert_eq!(u1.count(), 4);
        assert_eq!(u2.count(), 16);
        assert_eq!(u4.count(), 256);

        let join = LacunaRuleTable::lossless_join();
        let undef = join.explain_mask(Lacuna::Undefined);
        let non_undef = undef.relative_complement(u4);
        assert_eq!(undef.count(), 175);
        assert_eq!(non_undef.count(), 81);
        assert_eq!(undef.relative_complement(u1).count(), 3);

        let report = join.counterfactual_mirror();
        assert!(report.is_constitutionally_clean());
        assert!(report.lane_mirror_diff.is_empty());

        // Asymmetric constitutional filter: veto lane-0 Interior-only state (0x01) while leaving
        // mirrored lane-3 state (0x40) untouched -> clean constitution, non-empty lane_mirror_diff.
        let filter = RejectFilter::allow_all()
            .with_entry(0x01, REJECT_CODE_VETO_UNDEFINED)
            .expect("valid filter entry");
        let asym = filter.apply_to(&join).expect("constitutional filter");
        let asym_rep = asym.counterfactual_mirror();
        assert!(asym_rep.is_constitutionally_clean());
        assert_eq!(asym_rep.lane_mirror_diff.count(), 2);
        assert!(
            asym_rep
                .lane_mirror_diff
                .contains(Lanes4::try_from_raw(0x01, 0x0F).unwrap())
        );
        assert!(
            asym_rep
                .lane_mirror_diff
                .contains(Lanes4::try_from_raw(0x40, 0x0F).unwrap())
        );
    }
}
