// name: substrate/abstraction/liminal/src/shadow.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strict width-4 zone-typed `Shadow` selection algebra and 256-state [`StateMask256`] bitset
//! (`Lv.0`, `#![no_std]`, `0 alloc`, `0 float`, `0 unsafe`).
//!
//! - [`StateMask256`]: `Copy` 256-bit set (`[u64; 4]`) representing subsets of the 256
//!   position-preserving [`Lanes4`] states produced by [`crate::LacunaRuleTable::explain_mask`] and
//!   [`crate::LacunaRuleTable::diff_mask`]. Not exposed over C-ABI.
//! - [`PublicShadowFrame`] / [`PublicShadowVerdict`] and [`ConfinedShadowFrame`] /
//!   [`ConfinedShadowVerdict`]: compile-time zone-separated strict width-4 branch selectors
//!   enforcing fail-closed input validation, `required_mask` non-fallback guards, strict
//!   `why_rejected_mask` disqualification accounting, and pure integer 4-tier total-order
//!   selection.
//!
//! 1. [`ConfinedShadowFrame`] cannot be passed where a [`PublicShadowFrame`] is required
//!    (`E0308`):
//!
//! ```compile_fail,E0308
//! use liminika_liminal::{ConfinedShadowFrame, PublicShadowFrame, ShadowBranch};
//!
//! fn accept_public(_frame: PublicShadowFrame) {}
//!
//! let confined = ConfinedShadowFrame::try_new([ShadowBranch::inactive(); 4], 0, 0).unwrap();
//! accept_public(confined);
//! ```
//!
//! 2. [`ConfinedShadowVerdict`] exposes no implicit conversion into [`PublicShadowVerdict`]
//!    (`E0277`):
//!
//! ```compile_fail,E0277
//! use liminika_liminal::{ConfinedShadowFrame, PublicShadowVerdict, ShadowBranch};
//!
//! let confined = ConfinedShadowFrame::try_new([ShadowBranch::inactive(); 4], 0, 0).unwrap();
//! let verdict = confined.select_best();
//! let _leaked: PublicShadowVerdict = verdict.into();
//! ```

use core::fmt;
use core::mem::{align_of, size_of};

use crate::axiom::{Lacuna, scrub_slice_in_place, scrub_slot_in_place};
use crate::frame::{Lanes4, is_valid_raw_lanes4};
use crate::invariants::{
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LACUNA_CODE_UNDEFINED, LACUNA_CODE_UNOBSERVED,
    LACUNA_TABLE_STATES, LANES4_ACTIVE_MASK_ALL, NESTING_FANOUT, SHADOW_BRANCH_FLAG_BYPASS_OK,
    SHADOW_BRANCH_FLAG_CONFINED, SHADOW_BRANCH_FLAG_MASKED, SHADOW_BRANCH_FLAG_VETOED,
    SHADOW_BRANCH_KNOWN_FLAGS, SHADOW_MAX_BRANCHES, SHADOW_PREF_RANK_INTERIOR,
    SHADOW_STATUS_EVALUATED, SHADOW_STATUS_NOMINAL, SHADOW_STATUS_SKIP, SHADOW_STATUS_UNDEFINED,
    STATE_MASK256_ALIGN, STATE_MASK256_BIT_MASK, STATE_MASK256_BYTES, STATE_MASK256_WORD_SHIFT,
    STATE_MASK256_WORDS,
};

/// Immutable 256-bit set over all 256 position-preserving [`Lanes4`] states (`[u64; 4]`, `32 B`,
/// `0 alloc`, `0 float`, not exposed over C-ABI).
///
/// Intentionally does **not** implement [`core::ops::Not`] so callers cannot perform an unguarded
/// whole-256-bit inversion outside an admitted lane universe; use
/// [`Self::relative_complement`] against [`Self::admitted_universe`] instead (`E0600`):
///
/// ```compile_fail,E0600
/// use liminika_liminal::StateMask256;
/// let _inverted = !StateMask256::EMPTY;
/// ```
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct StateMask256([u64; STATE_MASK256_WORDS]);

impl StateMask256 {
    /// Empty 256-state bitset (`0` states set).
    pub const EMPTY: Self = Self([0; STATE_MASK256_WORDS]);

    /// Constructs a [`StateMask256`] directly from four little-endian 64-bit state words.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn from_words(words: [u64; STATE_MASK256_WORDS]) -> Self {
        Self(words)
    }

    /// Returns the exact admitted universe of [`Lanes4`] states legal under `active_mask`
    /// (`0x00..=0x0F`, exact cardinality `4^k` where `k = active_mask.count_ones()`), or `None`
    /// when reserved upper bits of `active_mask` are set.
    #[must_use]
    pub const fn admitted_universe(active_mask: u8) -> Option<Self> {
        if (active_mask & !LANES4_ACTIVE_MASK_ALL) != 0 {
            return None;
        }
        let mut words = [0u64; STATE_MASK256_WORDS];
        let mut s = 0usize;
        while s < LACUNA_TABLE_STATES {
            if is_valid_raw_lanes4(s as u8, active_mask) {
                words[s >> STATE_MASK256_WORD_SHIFT] |= 1u64 << (s & STATE_MASK256_BIT_MASK);
            }
            s += 1;
        }
        Some(Self(words))
    }

    /// Computes the exact relative complement `universe \ self` (`(!self) & universe`), ensuring
    /// excluded or inactive lanes outside `universe` never enter the complemented set.
    #[inline(always)]
    #[must_use]
    pub const fn relative_complement(self, universe: Self) -> Self {
        let mut words = [0u64; STATE_MASK256_WORDS];
        let mut w = 0usize;
        while w < STATE_MASK256_WORDS {
            words[w] = (!self.0[w]) & universe.0[w];
            w += 1;
        }
        Self(words)
    }

    /// Returns `true` iff `state` (`0..=255`) is present in this mask.
    #[inline(always)]
    #[must_use]
    pub const fn contains(self, state: Lanes4) -> bool {
        let raw = state.raw() as usize;
        let word = raw >> STATE_MASK256_WORD_SHIFT;
        let bit = raw & STATE_MASK256_BIT_MASK;
        (self.0[word] & (1u64 << bit)) != 0
    }

    /// Returns the exact cardinality (`0..=256`) of states present in this mask.
    #[inline(always)]
    #[must_use]
    pub const fn count(self) -> u16 {
        let mut total = 0u32;
        let mut w = 0usize;
        while w < STATE_MASK256_WORDS {
            total += self.0[w].count_ones();
            w += 1;
        }
        total as u16
    }

    /// Returns `true` iff zero states are set.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        let mut w = 0usize;
        while w < STATE_MASK256_WORDS {
            if self.0[w] != 0 {
                return false;
            }
            w += 1;
        }
        true
    }

    /// Returns the raw four 64-bit little-endian words backing this bitset.
    #[inline(always)]
    #[must_use]
    pub const fn raw_words(self) -> [u64; STATE_MASK256_WORDS] {
        self.0
    }
}

/// Fail-closed validation error returned when constructing a [`ShadowBranch`],
/// [`PublicShadowFrame`], or [`ConfinedShadowFrame`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShadowError {
    /// `active_mask` set reserved upper bits (`(active_mask & !0x0F) != 0`).
    InvalidActiveMask,
    /// `required_mask` referenced an inactive slot (`(required_mask & !active_mask) != 0`).
    InvalidRequiredMask,
    /// An inactive slot (`(active_mask & (1 << i)) == 0`) carried non-zero members.
    InactiveSlotNonZero,
    /// An active branch set reserved flag bits (`(flags & !0x0F) != 0`).
    ReservedBitsNonZero,
    /// An active branch set both `SHADOW_BRANCH_FLAG_VETOED` and `SHADOW_BRANCH_FLAG_MASKED`.
    ConflictingBranchFlags,
    /// Raw `lacuna` discriminant exceeded `3`.
    InvalidLacuna,
    /// A public shadow frame contained a branch marked `SHADOW_BRANCH_FLAG_CONFINED`.
    ZoneViolation,
}

impl fmt::Display for ShadowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match *self {
            Self::InvalidActiveMask => "shadow active_mask sets reserved upper bits",
            Self::InvalidRequiredMask => "shadow required_mask references an inactive slot",
            Self::InactiveSlotNonZero => "inactive shadow branch slot contains non-zero members",
            Self::ReservedBitsNonZero => "shadow branch flags set reserved upper bits",
            Self::ConflictingBranchFlags => {
                "shadow branch simultaneously sets VETOED and MASKED flags"
            }
            Self::InvalidLacuna => "shadow branch carries an invalid lacuna code",
            Self::ZoneViolation => "public shadow frame cannot carry a confined branch",
        };
        f.write_str(msg)
    }
}

impl core::error::Error for ShadowError {}

/// Outcome status of a strict width-4 `Shadow` convergence step.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShadowStatus {
    /// No active branches (`active_mask == 0`).
    Skip = SHADOW_STATUS_SKIP,
    /// Exactly one active branch (`active_mask.count_ones() == 1`) produced a legal winner.
    Nominal = SHADOW_STATUS_NOMINAL,
    /// Multiple active branches converged to a legal winner, or all active branches were masked.
    Evaluated = SHADOW_STATUS_EVALUATED,
    /// Fail-closed fault (`Undefined`/`VETOED` required guard or zero legal non-masked winners).
    Undefined = SHADOW_STATUS_UNDEFINED,
}

impl ShadowStatus {
    /// Returns the canonical wire discriminant (`0..=3`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }
}

/// One `Pathless` candidate branch inside a strict width-4 `Shadow` frame (`0 float`, `0 alloc`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShadowBranch {
    /// Boundary classification of this candidate (`Unobserved`, `Interior`, `Exterior`, `Undefined`).
    pub lacuna: Lacuna,
    /// Bitwise OR of `SHADOW_BRANCH_FLAG_*` (`0x00..=0x0F`; bits `4..=7` reserved).
    pub flags: u8,
    /// Pure integer evaluation cost (lower wins; `0 float`).
    pub cost: u32,
    /// `Pathless` opaque branch identifier.
    pub branch_tag: u32,
}

impl Default for ShadowBranch {
    #[inline(always)]
    fn default() -> Self {
        Self::inactive()
    }
}

impl ShadowBranch {
    /// Returns the strictly zeroed inactive branch slot.
    #[inline(always)]
    #[must_use]
    pub const fn inactive() -> Self {
        Self {
            lacuna: Lacuna::Unobserved,
            flags: 0,
            cost: 0,
            branch_tag: 0,
        }
    }

    /// Constructs a [`ShadowBranch`] from raw wire integers, rejecting `lacuna_code > 3`
    /// fail-closed with [`ShadowError::InvalidLacuna`].
    ///
    /// # Errors
    /// Returns [`ShadowError::InvalidLacuna`] when `lacuna_code > 3`.
    #[inline(always)]
    pub const fn try_from_raw(
        lacuna_code: u8,
        flags: u8,
        cost: u32,
        branch_tag: u32,
    ) -> Result<Self, ShadowError> {
        let lacuna = match lacuna_code {
            LACUNA_CODE_UNOBSERVED => Lacuna::Unobserved,
            LACUNA_CODE_INTERIOR => Lacuna::Interior,
            LACUNA_CODE_EXTERIOR => Lacuna::Exterior,
            LACUNA_CODE_UNDEFINED => Lacuna::Undefined,
            _ => return Err(ShadowError::InvalidLacuna),
        };
        Ok(Self {
            lacuna,
            flags,
            cost,
            branch_tag,
        })
    }

    /// Returns `true` iff every member equals the canonical zeroed inactive representation.
    #[inline(always)]
    const fn is_strictly_zero(&self) -> bool {
        self.lacuna.code() == LACUNA_CODE_UNOBSERVED
            && self.flags == 0
            && self.cost == 0
            && self.branch_tag == 0
    }
}

/// Internal zone-neutral verdict core shared identically by [`PublicShadowVerdict`] and
/// [`ConfinedShadowVerdict`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct RawShadowVerdict {
    status: ShadowStatus,
    outcome_lacuna: Lacuna,
    selected_slot: Option<u8>,
    why_rejected_mask: u8,
    selected_cost: u32,
    selected_branch_tag: u32,
}

#[inline(always)]
const fn lacuna_preference_rank(lacuna: Lacuna) -> u8 {
    match lacuna {
        Lacuna::Interior => SHADOW_PREF_RANK_INTERIOR,
        Lacuna::Exterior => 1,
        Lacuna::Unobserved => 0,
        Lacuna::Undefined => 0,
    }
}

/// Strict total-order comparison (`Interior > Exterior > Unobserved`, lower `cost`, non-bypass
/// before `SHADOW_BRANCH_FLAG_BYPASS_OK`; caller iterates `0..4` so ties keep lowest slot index).
#[inline(always)]
const fn is_strictly_better_candidate(candidate: &ShadowBranch, incumbent: &ShadowBranch) -> bool {
    let cand_rank = lacuna_preference_rank(candidate.lacuna);
    let inc_rank = lacuna_preference_rank(incumbent.lacuna);
    if cand_rank != inc_rank {
        return cand_rank > inc_rank;
    }
    if candidate.cost != incumbent.cost {
        return candidate.cost < incumbent.cost;
    }
    let cand_bypass = (candidate.flags & SHADOW_BRANCH_FLAG_BYPASS_OK) != 0;
    let inc_bypass = (incumbent.flags & SHADOW_BRANCH_FLAG_BYPASS_OK) != 0;
    !cand_bypass && inc_bypass
}

const fn validate_shadow_frame(
    branches: &[ShadowBranch; SHADOW_MAX_BRANCHES],
    active_mask: u8,
    required_mask: u8,
    public_zone: bool,
) -> Result<(), ShadowError> {
    if (active_mask & !LANES4_ACTIVE_MASK_ALL) != 0 {
        return Err(ShadowError::InvalidActiveMask);
    }
    // Stage 5: structural slot invariants (inactive non-zero, reserved bits) precede policy/zone.
    let mut i = 0usize;
    while i < SHADOW_MAX_BRANCHES {
        let bit = 1u8 << i;
        let b = &branches[i];
        if (active_mask & bit) == 0 {
            if !b.is_strictly_zero() {
                return Err(ShadowError::InactiveSlotNonZero);
            }
        } else if (b.flags & !SHADOW_BRANCH_KNOWN_FLAGS) != 0 {
            return Err(ShadowError::ReservedBitsNonZero);
        }
        i += 1;
    }
    // Stage 6: policy mask and conflicting branch-flag combinations (`LMNK_ERR_POLICY_INVALID`).
    if (required_mask & !active_mask) != 0 {
        return Err(ShadowError::InvalidRequiredMask);
    }
    let mut i = 0usize;
    while i < SHADOW_MAX_BRANCHES {
        let bit = 1u8 << i;
        if (active_mask & bit) != 0 {
            let b = &branches[i];
            if (b.flags & SHADOW_BRANCH_FLAG_VETOED) != 0
                && (b.flags & SHADOW_BRANCH_FLAG_MASKED) != 0
            {
                return Err(ShadowError::ConflictingBranchFlags);
            }
        }
        i += 1;
    }
    // Stage 7: zone confinement (`LMNK_ERR_LOCAL_CONTAMINATION`).
    if public_zone {
        let mut i = 0usize;
        while i < SHADOW_MAX_BRANCHES {
            let bit = 1u8 << i;
            if (active_mask & bit) != 0 && (branches[i].flags & SHADOW_BRANCH_FLAG_CONFINED) != 0 {
                return Err(ShadowError::ZoneViolation);
            }
            i += 1;
        }
    }
    Ok(())
}

/// Evaluates `branches` strictly by shared reference and delivers scalar verdict members directly
/// to `emit` without constructing or returning a by-value `ShadowBranch` or verdict struct copy.
#[inline(always)]
fn evaluate_shadow_frame_into<F>(
    branches: &[ShadowBranch; SHADOW_MAX_BRANCHES],
    active_mask: u8,
    required_mask: u8,
    emit: F,
) where
    F: FnOnce(ShadowStatus, Lacuna, Option<u8>, u8, u32, u32),
{
    if active_mask == 0 {
        emit(ShadowStatus::Skip, Lacuna::Unobserved, None, 0, 0, 0);
        return;
    }

    let mut why_rejected_mask = 0u8;
    let mut any_fault_or_veto = false;
    let mut required_fault_or_veto = false;
    let mut best_slot: Option<u8> = None;

    let mut i = 0usize;
    while i < SHADOW_MAX_BRANCHES {
        let bit = 1u8 << i;
        if (active_mask & bit) != 0 {
            let b = &branches[i];
            let is_required = (required_mask & bit) != 0;
            let is_vetoed = (b.flags & SHADOW_BRANCH_FLAG_VETOED) != 0;
            let is_masked = (b.flags & SHADOW_BRANCH_FLAG_MASKED) != 0;
            if b.lacuna.code() == LACUNA_CODE_UNDEFINED || is_vetoed {
                why_rejected_mask |= bit;
                any_fault_or_veto = true;
                if is_required {
                    required_fault_or_veto = true;
                }
            } else if is_masked {
                // Masked branches (including required ones) are excluded as Unobserved without
                // forcing Undefined.
                why_rejected_mask |= bit;
            } else {
                match best_slot {
                    None => {
                        best_slot = Some(i as u8);
                    }
                    Some(prev) => {
                        if is_strictly_better_candidate(b, &branches[prev as usize]) {
                            best_slot = Some(i as u8);
                        }
                    }
                }
            }
        }
        i += 1;
    }

    if required_fault_or_veto {
        emit(
            ShadowStatus::Undefined,
            Lacuna::Undefined,
            None,
            why_rejected_mask,
            0,
            0,
        );
        return;
    }

    if let Some(slot) = best_slot {
        let winner = &branches[slot as usize];
        let status = if active_mask.count_ones() == 1 {
            ShadowStatus::Nominal
        } else {
            ShadowStatus::Evaluated
        };
        emit(
            status,
            winner.lacuna,
            Some(slot),
            why_rejected_mask,
            winner.cost,
            winner.branch_tag,
        );
        return;
    }

    if any_fault_or_veto {
        emit(
            ShadowStatus::Undefined,
            Lacuna::Undefined,
            None,
            why_rejected_mask,
            0,
            0,
        );
    } else {
        // Active mask was non-zero, zero faults/vetoes occurred, and every active slot was MASKED.
        emit(
            ShadowStatus::Evaluated,
            Lacuna::Unobserved,
            None,
            why_rejected_mask,
            0,
            0,
        );
    }
}

const fn evaluate_shadow_frame(
    branches: &[ShadowBranch; SHADOW_MAX_BRANCHES],
    active_mask: u8,
    required_mask: u8,
) -> RawShadowVerdict {
    if active_mask == 0 {
        return RawShadowVerdict {
            status: ShadowStatus::Skip,
            outcome_lacuna: Lacuna::Unobserved,
            selected_slot: None,
            why_rejected_mask: 0,
            selected_cost: 0,
            selected_branch_tag: 0,
        };
    }

    let mut why_rejected_mask = 0u8;
    let mut any_fault_or_veto = false;
    let mut required_fault_or_veto = false;
    let mut best_slot: Option<u8> = None;

    let mut i = 0usize;
    while i < SHADOW_MAX_BRANCHES {
        let bit = 1u8 << i;
        if (active_mask & bit) != 0 {
            let b = &branches[i];
            let is_required = (required_mask & bit) != 0;
            let is_vetoed = (b.flags & SHADOW_BRANCH_FLAG_VETOED) != 0;
            let is_masked = (b.flags & SHADOW_BRANCH_FLAG_MASKED) != 0;
            if b.lacuna.code() == LACUNA_CODE_UNDEFINED || is_vetoed {
                why_rejected_mask |= bit;
                any_fault_or_veto = true;
                if is_required {
                    required_fault_or_veto = true;
                }
            } else if is_masked {
                // Masked branches (including required ones) are excluded as Unobserved without
                // forcing Undefined.
                why_rejected_mask |= bit;
            } else {
                match best_slot {
                    None => {
                        best_slot = Some(i as u8);
                    }
                    Some(prev) => {
                        if is_strictly_better_candidate(b, &branches[prev as usize]) {
                            best_slot = Some(i as u8);
                        }
                    }
                }
            }
        }
        i += 1;
    }

    if required_fault_or_veto {
        return RawShadowVerdict {
            status: ShadowStatus::Undefined,
            outcome_lacuna: Lacuna::Undefined,
            selected_slot: None,
            why_rejected_mask,
            selected_cost: 0,
            selected_branch_tag: 0,
        };
    }

    if let Some(slot) = best_slot {
        let winner = &branches[slot as usize];
        let status = if active_mask.count_ones() == 1 {
            ShadowStatus::Nominal
        } else {
            ShadowStatus::Evaluated
        };
        return RawShadowVerdict {
            status,
            outcome_lacuna: winner.lacuna,
            selected_slot: Some(slot),
            why_rejected_mask,
            selected_cost: winner.cost,
            selected_branch_tag: winner.branch_tag,
        };
    }

    if any_fault_or_veto {
        RawShadowVerdict {
            status: ShadowStatus::Undefined,
            outcome_lacuna: Lacuna::Undefined,
            selected_slot: None,
            why_rejected_mask,
            selected_cost: 0,
            selected_branch_tag: 0,
        }
    } else {
        // Active mask was non-zero, zero faults/vetoes occurred, and every active slot was MASKED.
        RawShadowVerdict {
            status: ShadowStatus::Evaluated,
            outcome_lacuna: Lacuna::Unobserved,
            selected_slot: None,
            why_rejected_mask,
            selected_cost: 0,
            selected_branch_tag: 0,
        }
    }
}

/// Validated strict width-4 public-zone `Shadow` frame (`SHADOW_BRANCH_FLAG_CONFINED` forbidden).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PublicShadowFrame {
    branches: [ShadowBranch; SHADOW_MAX_BRANCHES],
    active_mask: u8,
    required_mask: u8,
}

impl PublicShadowFrame {
    /// Validates and constructs a strict width-4 public-zone shadow frame.
    ///
    /// # Errors
    /// Returns [`ShadowError`] fail-closed if masks are out of bounds, inactive slots carry
    /// non-zero data, flags set reserved or conflicting bits, or any active branch carries
    /// `SHADOW_BRANCH_FLAG_CONFINED`.
    pub const fn try_new(
        branches: [ShadowBranch; SHADOW_MAX_BRANCHES],
        active_mask: u8,
        required_mask: u8,
    ) -> Result<Self, ShadowError> {
        match validate_shadow_frame(&branches, active_mask, required_mask, true) {
            Ok(()) => Ok(Self {
                branches,
                active_mask,
                required_mask,
            }),
            Err(e) => Err(e),
        }
    }

    /// Deterministically selects the best legal branch under the strict 4-tier total order and
    /// `required_mask` fail-closed guard contract.
    #[inline]
    #[must_use]
    pub const fn select_best(&self) -> PublicShadowVerdict {
        PublicShadowVerdict {
            raw: evaluate_shadow_frame(&self.branches, self.active_mask, self.required_mask),
        }
    }

    /// Validates and evaluates `branches` strictly by shared reference and delivers scalar verdict
    /// members directly to `emit` without copying the 4-branch array or returning a verdict struct
    /// copy (`0 alloc`, `0 float`).
    ///
    /// # Errors
    /// Returns [`ShadowError`] under the exact same rules as [`Self::try_new`].
    #[inline]
    pub fn eval_branches_into<F>(
        branches: &[ShadowBranch; SHADOW_MAX_BRANCHES],
        active_mask: u8,
        required_mask: u8,
        emit: F,
    ) -> Result<(), ShadowError>
    where
        F: FnOnce(ShadowStatus, Lacuna, Option<u8>, u8, u32, u32),
    {
        validate_shadow_frame(branches, active_mask, required_mask, true)?;
        evaluate_shadow_frame_into(branches, active_mask, required_mask, emit);
        Ok(())
    }
}

/// Public-zone convergence verdict produced exclusively by [`PublicShadowFrame::select_best`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PublicShadowVerdict {
    raw: RawShadowVerdict,
}

impl PublicShadowVerdict {
    /// Returns the convergence [`ShadowStatus`].
    #[inline(always)]
    #[must_use]
    pub const fn status(self) -> ShadowStatus {
        self.raw.status
    }

    /// Returns the resulting [`Lacuna`] classification.
    #[inline(always)]
    #[must_use]
    pub const fn outcome_lacuna(self) -> Lacuna {
        self.raw.outcome_lacuna
    }

    /// Returns the winning slot index (`0..=3`), or `None` if no branch was selected.
    #[inline(always)]
    #[must_use]
    pub const fn selected_slot(self) -> Option<u8> {
        self.raw.selected_slot
    }

    /// Returns the 4-bit mask of active slots disqualified by `Undefined`, `VETOED`, or `MASKED`
    /// (never sets legal runner-up slots that merely lost tie-breaks).
    #[inline(always)]
    #[must_use]
    pub const fn why_rejected_mask(self) -> u8 {
        self.raw.why_rejected_mask
    }

    /// Returns the winning branch's integer `cost` (`0` when `selected_slot()` is `None`).
    #[inline(always)]
    #[must_use]
    pub const fn selected_cost(self) -> u32 {
        self.raw.selected_cost
    }

    /// Returns the winning branch's `Pathless` `branch_tag` (`0` when `selected_slot()` is `None`).
    #[inline(always)]
    #[must_use]
    pub const fn selected_branch_tag(self) -> u32 {
        self.raw.selected_branch_tag
    }
}

/// Validated strict width-4 confined-zone `Shadow` frame (move-only, non-`Copy`, zero-scrubbed
/// on `Drop`, constant-length redacted `Debug`/`Display`; cannot be converted into
/// [`PublicShadowFrame`]).
pub struct ConfinedShadowFrame {
    branches: [ShadowBranch; SHADOW_MAX_BRANCHES],
    active_mask: u8,
    required_mask: u8,
}

impl ConfinedShadowFrame {
    /// Validates and constructs a strict width-4 confined-zone shadow frame.
    ///
    /// # Errors
    /// Returns [`ShadowError`] fail-closed if masks are out of bounds, inactive slots carry
    /// non-zero data, or active branch flags set reserved or conflicting bits.
    pub const fn try_new(
        branches: [ShadowBranch; SHADOW_MAX_BRANCHES],
        active_mask: u8,
        required_mask: u8,
    ) -> Result<Self, ShadowError> {
        match validate_shadow_frame(&branches, active_mask, required_mask, false) {
            Ok(()) => Ok(Self {
                branches,
                active_mask,
                required_mask,
            }),
            Err(e) => Err(e),
        }
    }

    /// Validates and evaluates `branches` strictly by shared reference and returns a move-only
    /// [`ConfinedShadowVerdict`] without staging a by-value [`ConfinedShadowFrame`] copy on the
    /// caller's stack (`0 alloc`, `0 float`).
    ///
    /// # Errors
    /// Returns [`ShadowError`] under the exact same rules as [`Self::try_new`].
    #[inline]
    pub const fn eval_ref(
        branches: &[ShadowBranch; SHADOW_MAX_BRANCHES],
        active_mask: u8,
        required_mask: u8,
    ) -> Result<ConfinedShadowVerdict, ShadowError> {
        match validate_shadow_frame(branches, active_mask, required_mask, false) {
            Ok(()) => Ok(ConfinedShadowVerdict {
                raw: evaluate_shadow_frame(branches, active_mask, required_mask),
            }),
            Err(e) => Err(e),
        }
    }

    /// Deterministically selects the best legal branch under the strict 4-tier total order and
    /// `required_mask` fail-closed guard contract, returning a confined-zone verdict.
    #[inline]
    #[must_use]
    pub const fn select_best(&self) -> ConfinedShadowVerdict {
        ConfinedShadowVerdict {
            raw: evaluate_shadow_frame(&self.branches, self.active_mask, self.required_mask),
        }
    }

    /// Validates and evaluates `branches` strictly by shared reference and delivers scalar verdict
    /// members directly to `emit` without copying the 4-branch array or returning a by-value
    /// [`ConfinedShadowVerdict`] copy onto the caller's stack (`0 alloc`, `0 float`).
    ///
    /// # Errors
    /// Returns [`ShadowError`] under the exact same rules as [`Self::try_new`].
    #[inline]
    pub fn eval_branches_into<F>(
        branches: &[ShadowBranch; SHADOW_MAX_BRANCHES],
        active_mask: u8,
        required_mask: u8,
        emit: F,
    ) -> Result<(), ShadowError>
    where
        F: FnOnce(ShadowStatus, Lacuna, Option<u8>, u8, u32, u32),
    {
        validate_shadow_frame(branches, active_mask, required_mask, false)?;
        evaluate_shadow_frame_into(branches, active_mask, required_mask, emit);
        Ok(())
    }

    /// Overwrites all branch slots and masks in place with zeroed defaults (`0 unsafe`, `0 alloc`).
    #[inline]
    pub fn zero_scrub(&mut self) {
        scrub_slice_in_place(&mut self.branches, ShadowBranch::inactive());
        scrub_slot_in_place(&mut self.active_mask, 0);
        scrub_slot_in_place(&mut self.required_mask, 0);
    }
}

impl Drop for ConfinedShadowFrame {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

impl fmt::Debug for ConfinedShadowFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedShadowFrame([REDACTED])")
    }
}

impl fmt::Display for ConfinedShadowFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedShadowFrame([REDACTED])")
    }
}

/// Confined-zone convergence verdict produced exclusively by [`ConfinedShadowFrame::select_best`]
/// or [`ConfinedShadowFrame::eval_ref`] (move-only, non-`Copy`, zero-scrubbed on `Drop`,
/// constant-length redacted `Debug`/`Display`; exposes no conversion to [`PublicShadowVerdict`]).
pub struct ConfinedShadowVerdict {
    raw: RawShadowVerdict,
}

impl ConfinedShadowVerdict {
    /// Returns the convergence [`ShadowStatus`].
    #[inline(always)]
    #[must_use]
    pub const fn status(&self) -> ShadowStatus {
        self.raw.status
    }

    /// Returns the resulting [`Lacuna`] classification.
    #[inline(always)]
    #[must_use]
    pub const fn outcome_lacuna(&self) -> Lacuna {
        self.raw.outcome_lacuna
    }

    /// Returns the winning slot index (`0..=3`), or `None` if no branch was selected.
    #[inline(always)]
    #[must_use]
    pub const fn selected_slot(&self) -> Option<u8> {
        self.raw.selected_slot
    }

    /// Returns the 4-bit mask of active slots disqualified by `Undefined`, `VETOED`, or `MASKED`
    /// (never sets legal runner-up slots that merely lost tie-breaks).
    #[inline(always)]
    #[must_use]
    pub const fn why_rejected_mask(&self) -> u8 {
        self.raw.why_rejected_mask
    }

    /// Returns the winning branch's integer `cost` (`0` when `selected_slot()` is `None`).
    #[inline(always)]
    #[must_use]
    pub const fn selected_cost(&self) -> u32 {
        self.raw.selected_cost
    }

    /// Returns the winning branch's `Pathless` `branch_tag` (`0` when `selected_slot()` is `None`).
    #[inline(always)]
    #[must_use]
    pub const fn selected_branch_tag(&self) -> u32 {
        self.raw.selected_branch_tag
    }

    /// Overwrites all verdict members in place with zeroed defaults (`0 unsafe`, `0 alloc`).
    #[inline]
    pub fn zero_scrub(&mut self) {
        scrub_slot_in_place(
            &mut self.raw,
            RawShadowVerdict {
                status: ShadowStatus::Skip,
                outcome_lacuna: Lacuna::Unobserved,
                selected_slot: None,
                why_rejected_mask: 0,
                selected_cost: 0,
                selected_branch_tag: 0,
            },
        );
    }
}

impl Drop for ConfinedShadowVerdict {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

impl fmt::Debug for ConfinedShadowVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedShadowVerdict([REDACTED])")
    }
}

impl fmt::Display for ConfinedShadowVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedShadowVerdict([REDACTED])")
    }
}

const _: () = {
    assert!(size_of::<StateMask256>() == STATE_MASK256_BYTES);
    assert!(align_of::<StateMask256>() == STATE_MASK256_ALIGN);
    assert!(size_of::<ShadowStatus>() == 1);
    assert!(SHADOW_MAX_BRANCHES == NESTING_FANOUT);
};

#[cfg(test)]
mod tests {
    extern crate alloc;
    use alloc::format;

    use super::*;
    use crate::frame::{LacunaRuleTable, RejectFilter};
    use crate::invariants::{REJECT_CODE_MASK_UNOBSERVED, REJECT_CODE_VETO_UNDEFINED};

    fn mk_branch(lacuna: Lacuna, flags: u8, cost: u32, tag: u32) -> ShadowBranch {
        ShadowBranch {
            lacuna,
            flags,
            cost,
            branch_tag: tag,
        }
    }

    #[test]
    fn state_mask_256_partitions_all_256_states_and_matches_structural_diff() {
        let join = LacunaRuleTable::lossless_join();
        let m_unobs = join.explain_mask(Lacuna::Unobserved);
        let m_int = join.explain_mask(Lacuna::Interior);
        let m_ext = join.explain_mask(Lacuna::Exterior);
        let m_undef = join.explain_mask(Lacuna::Undefined);

        assert_eq!(m_unobs.count(), 1);
        assert_eq!(m_int.count(), 15);
        assert_eq!(m_ext.count(), 65);
        assert_eq!(m_undef.count(), 175);
        assert_eq!(
            m_unobs.count() + m_int.count() + m_ext.count() + m_undef.count(),
            256
        );
        assert!(!m_unobs.is_empty());
        assert!(StateMask256::EMPTY.is_empty());
        assert_eq!(StateMask256::EMPTY.count(), 0);

        // Pairwise disjointness and exhaustive union across all 256 words.
        let mut union_words = [0u64; 4];
        for (w, out_word) in union_words.iter_mut().enumerate() {
            let a = m_unobs.raw_words()[w];
            let b = m_int.raw_words()[w];
            let c = m_ext.raw_words()[w];
            let d = m_undef.raw_words()[w];
            assert_eq!(a & b, 0);
            assert_eq!((a | b) & c, 0);
            assert_eq!((a | b | c) & d, 0);
            *out_word = a | b | c | d;
        }
        assert_eq!(union_words, [u64::MAX; 4]);

        for raw in 0u8..=255 {
            let state = Lanes4::try_from_raw(raw, LANES4_ACTIVE_MASK_ALL).expect("valid state");
            let verdict = join.eval(state);
            assert_eq!(m_unobs.contains(state), verdict == Lacuna::Unobserved);
            assert_eq!(m_int.contains(state), verdict == Lacuna::Interior);
            assert_eq!(m_ext.contains(state), verdict == Lacuna::Exterior);
            assert_eq!(m_undef.contains(state), verdict == Lacuna::Undefined);
        }

        // diff_mask parity with structural_diff.
        assert!(join.diff_mask(&join).is_empty());
        let filter = RejectFilter::allow_all()
            .with_entry(0x01, REJECT_CODE_MASK_UNOBSERVED)
            .expect("mask interior")
            .with_entry(0x02, REJECT_CODE_VETO_UNDEFINED)
            .expect("veto exterior");
        let modified = filter.apply_to(&join).expect("apply valid filter");
        let diff = join.diff_mask(&modified);
        assert_eq!(u32::from(diff.count()), join.structural_diff(&modified));
        assert_eq!(diff.count(), 2);
        assert!(diff.contains(Lanes4::try_from_raw(0x01, 0x0F).expect("s1")));
        assert!(diff.contains(Lanes4::try_from_raw(0x02, 0x0F).expect("s2")));
        assert!(!diff.contains(Lanes4::EMPTY));
    }

    #[test]
    fn shadow_validates_all_seven_fail_closed_error_variants() {
        let zero = [ShadowBranch::inactive(); 4];

        // 1. InvalidActiveMask
        assert_eq!(
            PublicShadowFrame::try_new(zero, 0x10, 0),
            Err(ShadowError::InvalidActiveMask)
        );
        assert_eq!(
            ConfinedShadowFrame::try_new(zero, 0x81, 0).err(),
            Some(ShadowError::InvalidActiveMask)
        );

        // 2. InvalidRequiredMask
        assert_eq!(
            PublicShadowFrame::try_new(zero, 0b0001, 0b0010),
            Err(ShadowError::InvalidRequiredMask)
        );
        assert_eq!(
            PublicShadowFrame::try_new(zero, 0b0000, 0b0001),
            Err(ShadowError::InvalidRequiredMask)
        );

        // 3. InactiveSlotNonZero (every single field checked on an inactive slot)
        let mut dirty_lacuna = zero;
        dirty_lacuna[2].lacuna = Lacuna::Interior;
        assert_eq!(
            PublicShadowFrame::try_new(dirty_lacuna, 0b0001, 0),
            Err(ShadowError::InactiveSlotNonZero)
        );
        let mut dirty_flags = zero;
        dirty_flags[3].flags = SHADOW_BRANCH_FLAG_BYPASS_OK;
        assert_eq!(
            PublicShadowFrame::try_new(dirty_flags, 0b0001, 0),
            Err(ShadowError::InactiveSlotNonZero)
        );
        let mut dirty_cost = zero;
        dirty_cost[1].cost = 1;
        assert_eq!(
            PublicShadowFrame::try_new(dirty_cost, 0b0001, 0),
            Err(ShadowError::InactiveSlotNonZero)
        );
        let mut dirty_tag = zero;
        dirty_tag[1].branch_tag = 99;
        assert_eq!(
            PublicShadowFrame::try_new(dirty_tag, 0b0001, 0),
            Err(ShadowError::InactiveSlotNonZero)
        );

        // 4. ReservedBitsNonZero
        let mut bad_flags = zero;
        bad_flags[0] = mk_branch(Lacuna::Interior, 0x10, 10, 1);
        assert_eq!(
            PublicShadowFrame::try_new(bad_flags, 0b0001, 0),
            Err(ShadowError::ReservedBitsNonZero)
        );

        // 5. ConflictingBranchFlags (VETOED + MASKED simultaneously)
        let mut conflicting = zero;
        conflicting[0] = mk_branch(
            Lacuna::Interior,
            SHADOW_BRANCH_FLAG_VETOED | SHADOW_BRANCH_FLAG_MASKED,
            10,
            1,
        );
        assert_eq!(
            PublicShadowFrame::try_new(conflicting, 0b0001, 0),
            Err(ShadowError::ConflictingBranchFlags)
        );
        assert_eq!(
            ConfinedShadowFrame::try_new(conflicting, 0b0001, 0).err(),
            Some(ShadowError::ConflictingBranchFlags)
        );

        // 6. InvalidLacuna
        assert_eq!(
            ShadowBranch::try_from_raw(4, 0, 0, 0),
            Err(ShadowError::InvalidLacuna)
        );
        assert_eq!(
            ShadowBranch::try_from_raw(0xFF, 0, 0, 0),
            Err(ShadowError::InvalidLacuna)
        );

        // 7. ZoneViolation (Public rejects CONFINED; Confined accepts CONFINED)
        let mut confined_branch = zero;
        confined_branch[0] = mk_branch(Lacuna::Interior, SHADOW_BRANCH_FLAG_CONFINED, 5, 77);
        assert_eq!(
            PublicShadowFrame::try_new(confined_branch, 0b0001, 0),
            Err(ShadowError::ZoneViolation)
        );
        let cf = ConfinedShadowFrame::try_new(confined_branch, 0b0001, 0)
            .expect("confined zone accepts CONFINED branch");
        let cv = cf.select_best();
        assert_eq!(cv.status(), ShadowStatus::Nominal);
        assert_eq!(cv.selected_slot(), Some(0));
        assert_eq!(cv.selected_branch_tag(), 77);
    }

    #[test]
    fn shadow_selection_enforces_skip_vs_all_masked_required_guards_and_four_tier_order() {
        // 1. active_mask == 0 -> Skip (distinct from all-masked Evaluated).
        let skip_v = PublicShadowFrame::try_new([ShadowBranch::inactive(); 4], 0, 0)
            .expect("empty frame")
            .select_best();
        assert_eq!(skip_v.status(), ShadowStatus::Skip);
        assert_eq!(skip_v.outcome_lacuna(), Lacuna::Unobserved);
        assert_eq!(skip_v.selected_slot(), None);
        assert_eq!(skip_v.why_rejected_mask(), 0);
        assert_eq!(skip_v.selected_cost(), 0);
        assert_eq!(skip_v.selected_branch_tag(), 0);

        // 2. All active slots MASKED -> Evaluated + Unobserved + None + why_rejected_mask = active_mask.
        let masked_branches = [
            mk_branch(Lacuna::Interior, SHADOW_BRANCH_FLAG_MASKED, 10, 100),
            ShadowBranch::inactive(),
            mk_branch(Lacuna::Exterior, SHADOW_BRANCH_FLAG_MASKED, 20, 200),
            ShadowBranch::inactive(),
        ];
        let masked_v = PublicShadowFrame::try_new(masked_branches, 0b0101, 0b0001)
            .expect("masked required branch is legal")
            .select_best();
        assert_eq!(masked_v.status(), ShadowStatus::Evaluated);
        assert_eq!(masked_v.outcome_lacuna(), Lacuna::Unobserved);
        assert_eq!(masked_v.selected_slot(), None);
        assert_eq!(masked_v.why_rejected_mask(), 0b0101);

        // 3. Required branch MASKED with another legal Interior branch -> excludes masked, picks Interior.
        let masked_req_plus_legal = [
            mk_branch(Lacuna::Interior, SHADOW_BRANCH_FLAG_MASKED, 1, 10),
            mk_branch(Lacuna::Interior, 0, 50, 20),
            ShadowBranch::inactive(),
            ShadowBranch::inactive(),
        ];
        let v3 = PublicShadowFrame::try_new(masked_req_plus_legal, 0b0011, 0b0001)
            .expect("valid")
            .select_best();
        assert_eq!(v3.status(), ShadowStatus::Evaluated);
        assert_eq!(v3.outcome_lacuna(), Lacuna::Interior);
        assert_eq!(v3.selected_slot(), Some(1));
        assert_eq!(v3.why_rejected_mask(), 0b0001);
        assert_eq!(v3.selected_cost(), 50);
        assert_eq!(v3.selected_branch_tag(), 20);

        // 4. Required branch Undefined or VETOED -> immediate fail-closed Undefined (no fallback).
        let req_undef = [
            mk_branch(Lacuna::Interior, 0, 1, 11),
            mk_branch(Lacuna::Undefined, 0, 999, 22),
            mk_branch(Lacuna::Exterior, SHADOW_BRANCH_FLAG_VETOED, 5, 33),
            ShadowBranch::inactive(),
        ];
        let v4 = PublicShadowFrame::try_new(req_undef, 0b0111, 0b0010)
            .expect("valid")
            .select_best();
        assert_eq!(v4.status(), ShadowStatus::Undefined);
        assert_eq!(v4.outcome_lacuna(), Lacuna::Undefined);
        assert_eq!(v4.selected_slot(), None);
        // Both disqualified slots (1 and 2) appear in why_rejected_mask, legal slot 0 does NOT.
        assert_eq!(v4.why_rejected_mask(), 0b0110);

        let req_vetoed = [
            mk_branch(Lacuna::Interior, SHADOW_BRANCH_FLAG_VETOED, 1, 11),
            mk_branch(Lacuna::Interior, 0, 2, 22),
            ShadowBranch::inactive(),
            ShadowBranch::inactive(),
        ];
        let v4b = PublicShadowFrame::try_new(req_vetoed, 0b0011, 0b0001)
            .expect("valid")
            .select_best();
        assert_eq!(v4b.status(), ShadowStatus::Undefined);
        assert_eq!(v4b.outcome_lacuna(), Lacuna::Undefined);
        assert_eq!(v4b.selected_slot(), None);
        assert_eq!(v4b.why_rejected_mask(), 0b0001);

        // 5. All legal candidates -> why_rejected_mask == 0 (runners-up never flagged).
        // Tier 1: Interior > Exterior > Unobserved (even with higher cost).
        let tier1 = [
            mk_branch(Lacuna::Unobserved, 0, 0, 1),
            mk_branch(Lacuna::Exterior, 0, 1, 2),
            mk_branch(Lacuna::Interior, SHADOW_BRANCH_FLAG_BYPASS_OK, 9999, 3),
            mk_branch(Lacuna::Exterior, 0, 0, 4),
        ];
        let v_t1 = PublicShadowFrame::try_new(tier1, 0x0F, 0)
            .expect("valid")
            .select_best();
        assert_eq!(v_t1.status(), ShadowStatus::Evaluated);
        assert_eq!(v_t1.outcome_lacuna(), Lacuna::Interior);
        assert_eq!(v_t1.selected_slot(), Some(2));
        assert_eq!(v_t1.why_rejected_mask(), 0);
        assert_eq!(v_t1.selected_cost(), 9999);
        assert_eq!(v_t1.selected_branch_tag(), 3);

        // Tier 2: lower cost wins on same Lacuna.
        let tier2 = [
            mk_branch(Lacuna::Interior, 0, 100, 1),
            mk_branch(Lacuna::Interior, SHADOW_BRANCH_FLAG_BYPASS_OK, 50, 2),
            ShadowBranch::inactive(),
            ShadowBranch::inactive(),
        ];
        let v_t2 = PublicShadowFrame::try_new(tier2, 0b0011, 0)
            .expect("valid")
            .select_best();
        assert_eq!(v_t2.selected_slot(), Some(1));
        assert_eq!(v_t2.why_rejected_mask(), 0);

        // Tier 3: non-bypass beats BYPASS_OK on same Lacuna and same cost.
        let tier3 = [
            mk_branch(Lacuna::Interior, SHADOW_BRANCH_FLAG_BYPASS_OK, 50, 1),
            mk_branch(Lacuna::Interior, 0, 50, 2),
            ShadowBranch::inactive(),
            ShadowBranch::inactive(),
        ];
        let v_t3 = PublicShadowFrame::try_new(tier3, 0b0011, 0)
            .expect("valid")
            .select_best();
        assert_eq!(v_t3.selected_slot(), Some(1));
        assert_eq!(v_t3.why_rejected_mask(), 0);

        // Tier 4: lowest slot index wins on full tie.
        let tier4 = [
            ShadowBranch::inactive(),
            mk_branch(Lacuna::Exterior, 0, 50, 10),
            mk_branch(Lacuna::Exterior, 0, 50, 20),
            ShadowBranch::inactive(),
        ];
        let v_t4 = PublicShadowFrame::try_new(tier4, 0b0110, 0)
            .expect("valid")
            .select_best();
        assert_eq!(v_t4.selected_slot(), Some(1));
        assert_eq!(v_t4.selected_branch_tag(), 10);

        // Nominal when active_mask.count_ones() == 1 (even on gapped slot 3).
        let nominal = [
            ShadowBranch::inactive(),
            ShadowBranch::inactive(),
            ShadowBranch::inactive(),
            mk_branch(Lacuna::Exterior, 0, 7, 777),
        ];
        let v_nom = PublicShadowFrame::try_new(nominal, 0b1000, 0b1000)
            .expect("valid")
            .select_best();
        assert_eq!(v_nom.status(), ShadowStatus::Nominal);
        assert_eq!(v_nom.selected_slot(), Some(3));
        assert_eq!(v_nom.selected_branch_tag(), 777);

        // Zero legal candidates with at least one VETOED/Undefined -> Undefined.
        let all_bad = [
            mk_branch(Lacuna::Interior, SHADOW_BRANCH_FLAG_MASKED, 1, 1),
            mk_branch(Lacuna::Interior, SHADOW_BRANCH_FLAG_VETOED, 2, 2),
            ShadowBranch::inactive(),
            ShadowBranch::inactive(),
        ];
        let v_bad = PublicShadowFrame::try_new(all_bad, 0b0011, 0)
            .expect("valid")
            .select_best();
        assert_eq!(v_bad.status(), ShadowStatus::Undefined);
        assert_eq!(v_bad.outcome_lacuna(), Lacuna::Undefined);
        assert_eq!(v_bad.selected_slot(), None);
        assert_eq!(v_bad.why_rejected_mask(), 0b0011);
    }

    #[test]
    fn confined_shadow_frame_and_verdict_redact_debug_and_display_to_constant_length() {
        let f1 = ConfinedShadowFrame::try_new(
            [
                mk_branch(
                    Lacuna::Interior,
                    SHADOW_BRANCH_FLAG_CONFINED,
                    1,
                    0xCAFE_BABE,
                ),
                ShadowBranch::inactive(),
                ShadowBranch::inactive(),
                ShadowBranch::inactive(),
            ],
            0b0001,
            0,
        )
        .expect("f1");
        let f2 = ConfinedShadowFrame::try_new(
            [
                mk_branch(Lacuna::Undefined, SHADOW_BRANCH_FLAG_VETOED, 999_999, 42),
                mk_branch(Lacuna::Exterior, SHADOW_BRANCH_FLAG_CONFINED, 123, 456),
                ShadowBranch::inactive(),
                ShadowBranch::inactive(),
            ],
            0b0011,
            0b0001,
        )
        .expect("f2");

        let d_f1 = format!("{f1:?}");
        let d_f2 = format!("{f2:?}");
        let s_f1 = format!("{f1}");
        let s_f2 = format!("{f2}");
        assert_eq!(d_f1, "ConfinedShadowFrame([REDACTED])");
        assert_eq!(d_f1, d_f2);
        assert_eq!(s_f1, d_f1);
        assert_eq!(s_f1, s_f2);

        let v1 = f1.select_best();
        let v2 = f2.select_best();
        let d_v1 = format!("{v1:?}");
        let d_v2 = format!("{v2:?}");
        let s_v1 = format!("{v1}");
        let s_v2 = format!("{v2}");
        assert_eq!(d_v1, "ConfinedShadowVerdict([REDACTED])");
        assert_eq!(d_v1, d_v2);
        assert_eq!(s_v1, d_v1);
        assert_eq!(s_v1, s_v2);
        assert!(!d_v1.contains("CAFE"));
        assert!(!d_v1.contains("456"));
    }
}
