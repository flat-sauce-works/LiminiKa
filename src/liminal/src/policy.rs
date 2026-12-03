// name: src/liminal/src/policy.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Level 0 branchless TCAM policy clauses ([`PolicyClause`], [`TagClause`]), 8-bit member policy
//! tags ([`PolicyTag`]), and 5-bit monotonic upward taint restrictions ([`TaintRestrict`]).
//!
//! Strictly `#![no_std]` and `#![forbid(unsafe_code)]`, `0 alloc`, `0` float arithmetic,
//! constant-time bitwise evaluation.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::mem::{align_of, size_of};

use crate::invariants::{
    MAX_POLICY_CLAUSES, MAX_PORTS, MAX_TAG_CLAUSES, POD_SIZE_POLICY_CLAUSE,
    POD_SIZE_POLICY_EVAL_REPORT, POD_SIZE_TAG_CLAUSE, POLICY_TAG_GUARD_MASK,
    POLICY_TAG_HAZARD_MASK, POLICY_TAG_LETHAL_TRIFECTA_MASK, RESTRICT_LOCAL_ONLY,
    RESTRICT_NO_EGRESS, RESTRICT_UPWARD_TAINT_MASK,
};

// ===================================================================
// 1. Monotonic Upward Taint Restriction (`TaintRestrict`, 1 B)
// ===================================================================

/// Compact 1-byte (`#[repr(transparent)]`) monotonic upward-taint restriction mask covering
/// `LOCAL_ONLY | NO_EGRESS | EPHEMERAL`.
///
/// Only upward-taintable confinement bits propagate across boundaries; static properties such as
/// `IMMUTABLE` or `PINNED` never leak upward.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TaintRestrict(u8);

impl TaintRestrict {
    /// Empty restriction taint (`0`).
    pub const NONE: Self = Self(0);

    /// Wraps a raw restriction byte, retaining strictly upward-taintable bits.
    #[inline(always)]
    #[must_use]
    pub const fn from_raw_masked(raw: u8) -> Self {
        Self(raw & RESTRICT_UPWARD_TAINT_MASK)
    }

    /// Returns the raw upward-taintable restriction bits.
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u8 {
        self.0
    }

    /// Returns `true` when every bit in `mask` is set in `self`.
    #[inline(always)]
    #[must_use]
    pub const fn contains(self, mask: u8) -> bool {
        (self.0 & mask) == mask
    }

    /// Returns `true` when external egress is prohibited (`NO_EGRESS` or `LOCAL_ONLY`).
    #[inline(always)]
    #[must_use]
    pub const fn blocks_external_egress(self) -> bool {
        (self.0 & (RESTRICT_NO_EGRESS | RESTRICT_LOCAL_ONLY)) != 0
    }

    /// Monotonically unions `other` into `self` (`self | other`), preserving only taintable bits.
    #[inline(always)]
    #[must_use]
    pub const fn propagate_upward(self, other: Self) -> Self {
        Self((self.0 | other.0) & RESTRICT_UPWARD_TAINT_MASK)
    }
}

// ===================================================================
// 2. 8-Bit Member Policy Tags (`PolicyTag`, 1 B)
// ===================================================================

/// Compact 1-byte (`#[repr(transparent)]`) policy tag bitset attached to each member in a
/// 16-port composite space.
///
/// Bits `0..4` classify dataflow/mutation hazards (`SECRET`, `UNTRUSTED_IN`, `EGRESS_SINK`,
/// `DESTRUCTIVE`), while bits `4..8` classify protective qualifiers (`APPROVAL_GATE`,
/// `SANDBOX_ISOLATED`, `PINNED_GUARD`, `LOCAL_ONLY`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PolicyTag(u8);

impl PolicyTag {
    /// Empty policy tag set (`0`).
    pub const NONE: Self = Self(0);

    /// Wraps a raw 8-bit policy tag bitset.
    #[inline(always)]
    #[must_use]
    pub const fn new(raw: u8) -> Self {
        Self(raw)
    }

    /// Returns the raw 8-bit policy tag mask.
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u8 {
        self.0
    }

    /// Returns only the lower 4 hazard/dataflow tag bits.
    #[inline(always)]
    #[must_use]
    pub const fn hazard_bits(self) -> u8 {
        self.0 & POLICY_TAG_HAZARD_MASK
    }

    /// Returns only the upper 4 guard/confinement tag bits.
    #[inline(always)]
    #[must_use]
    pub const fn guard_bits(self) -> u8 {
        self.0 & POLICY_TAG_GUARD_MASK
    }

    /// Returns `true` when every bit in `mask` is set in `self`.
    #[inline(always)]
    #[must_use]
    pub const fn has_all(self, mask: u8) -> bool {
        (self.0 & mask) == mask
    }

    /// Returns `true` when at least one bit in `mask` is set in `self`.
    #[inline(always)]
    #[must_use]
    pub const fn has_any(self, mask: u8) -> bool {
        (self.0 & mask) != 0
    }

    /// Returns the bitwise union (`self | other`) of two tag bitsets.
    #[inline(always)]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

// ===================================================================
// 3. Branchless TCAM Policy Clauses (`PolicyClause` & `TagClause`)
// ===================================================================

/// Portable 4-byte (`#[repr(C)]`, zero implicit padding) TCAM policy clause over a 16-member
/// wiring bitmask.
///
/// Fires branchlessly iff `(watch_mask != 0) & ((wiring & watch_mask) == bad_pattern)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PolicyClause {
    /// Bitmask of member positions inspected by this clause (`0` disables the clause).
    pub watch_mask: u16,
    /// Masked pattern that triggers a violation.
    pub bad_pattern: u16,
}

impl PolicyClause {
    /// Returns an inert disabled clause (`watch_mask = 0`, never matches).
    #[inline(always)]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            watch_mask: 0,
            bad_pattern: 0,
        }
    }

    /// Constructs a raw TCAM clause, masking `bad_pattern` to `watch_mask`.
    #[inline(always)]
    #[must_use]
    pub const fn new_masked(watch_mask: u16, bad_pattern: u16) -> Self {
        Self {
            watch_mask,
            bad_pattern: bad_pattern & watch_mask,
        }
    }

    /// Constructs a forbidden conjunction clause firing when all bits in `member_mask` are `1`.
    #[inline(always)]
    #[must_use]
    pub const fn forbid_all(member_mask: u16) -> Self {
        Self {
            watch_mask: member_mask,
            bad_pattern: member_mask,
        }
    }

    /// Constructs an OR-prerequisite clause firing when all `trigger_mask` bits are `1` while
    /// none of `required_any_mask` are `1`.
    #[inline(always)]
    #[must_use]
    pub const fn require_any_of(trigger_mask: u16, required_any_mask: u16) -> Self {
        let pure_req = required_any_mask & !trigger_mask;
        if trigger_mask == 0 || pure_req == 0 {
            return Self::disabled();
        }
        Self {
            watch_mask: trigger_mask | pure_req,
            bad_pattern: trigger_mask,
        }
    }

    /// Constructs a minimum-guarantee clause firing when none of `guard_mask` are active.
    #[inline(always)]
    #[must_use]
    pub const fn require_minimum_any(guard_mask: u16) -> Self {
        Self {
            watch_mask: guard_mask,
            bad_pattern: 0,
        }
    }

    /// Returns `true` when `bad_pattern` has no stray `1` bits outside `watch_mask`.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        (self.bad_pattern & !self.watch_mask) == 0
    }

    /// Returns `true` when this clause is enabled (`watch_mask != 0`).
    #[inline(always)]
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        self.watch_mask != 0
    }

    /// Evaluates this clause against a 16-member `wiring` bitmask branchlessly.
    #[inline(always)]
    #[must_use]
    pub const fn matches(self, wiring: u16) -> bool {
        (self.watch_mask != 0) & ((wiring & self.watch_mask) == self.bad_pattern)
    }
}

/// Portable 2-byte (`#[repr(C)]`, zero implicit padding) TCAM policy clause over the collapsed
/// 8-bit active [`PolicyTag`] union of a composite wiring.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TagClause {
    /// Bitmask of policy tags inspected by this clause (`0` disables the clause).
    pub watch_mask: u8,
    /// Masked tag pattern triggering a violation.
    pub bad_pattern: u8,
}

impl TagClause {
    /// Canonical single-clause guard blocking any wiring simultaneously combining `SECRET`,
    /// `UNTRUSTED_IN`, and `EGRESS_SINK`.
    pub const LETHAL_TRIFECTA: Self = Self::forbid_all(POLICY_TAG_LETHAL_TRIFECTA_MASK);

    /// Returns an inert disabled tag clause (`watch_mask = 0`, never matches).
    #[inline(always)]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            watch_mask: 0,
            bad_pattern: 0,
        }
    }

    /// Constructs a raw tag TCAM clause, masking `bad_pattern` to `watch_mask`.
    #[inline(always)]
    #[must_use]
    pub const fn new_masked(watch_mask: u8, bad_pattern: u8) -> Self {
        Self {
            watch_mask,
            bad_pattern: bad_pattern & watch_mask,
        }
    }

    /// Constructs a forbidden tag conjunction clause.
    #[inline(always)]
    #[must_use]
    pub const fn forbid_all(tag_mask: u8) -> Self {
        Self {
            watch_mask: tag_mask,
            bad_pattern: tag_mask,
        }
    }

    /// Constructs an OR-prerequisite tag clause firing when all `trigger_tags` are active while
    /// none of `required_any_tags` are active.
    #[inline(always)]
    #[must_use]
    pub const fn require_any_of(trigger_tags: u8, required_any_tags: u8) -> Self {
        let pure_req = required_any_tags & !trigger_tags;
        if trigger_tags == 0 || pure_req == 0 {
            return Self::disabled();
        }
        Self {
            watch_mask: trigger_tags | pure_req,
            bad_pattern: trigger_tags,
        }
    }

    /// Constructs a minimum-guarantee tag clause firing when none of `guard_tags` are active.
    #[inline(always)]
    #[must_use]
    pub const fn require_minimum_any(guard_tags: u8) -> Self {
        Self {
            watch_mask: guard_tags,
            bad_pattern: 0,
        }
    }

    /// Returns `true` when `bad_pattern` has no stray `1` bits outside `watch_mask`.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        (self.bad_pattern & !self.watch_mask) == 0
    }

    /// Returns `true` when this clause is enabled (`watch_mask != 0`).
    #[inline(always)]
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        self.watch_mask != 0
    }

    /// Evaluates this clause against a collapsed 8-bit `active_tags` mask branchlessly.
    #[inline(always)]
    #[must_use]
    pub const fn matches(self, active_tags: u8) -> bool {
        (self.watch_mask != 0) & ((active_tags & self.watch_mask) == self.bad_pattern)
    }
}

// ===================================================================
// 4. Branchless Batch Policy Evaluation
// ===================================================================

/// Portable 8-byte (`#[repr(C)]`, zero implicit padding) outcome packet returned by
/// [`eval_policy`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PolicyEvalReport {
    /// Bitmask of violated member-mask clauses.
    pub clause_violation_mask: u16,
    /// Union of active members participating in violated member-mask clauses.
    pub violated_member_mask: u16,
    /// Bitmask of violated tag clauses.
    pub tag_violation_mask: u8,
    /// Collapsed active [`PolicyTag`] union observed across `wiring`.
    pub active_tag_mask: u8,
    /// Total number of fired clauses.
    pub violation_count: u8,
    /// `1` if any member-mask or tag clause fired (`vetoed`), `0` otherwise.
    pub vetoed: u8,
}

impl PolicyEvalReport {
    /// Returns `true` when at least one policy clause vetoed the candidate wiring.
    #[inline(always)]
    #[must_use]
    pub const fn is_vetoed(self) -> bool {
        self.vetoed != 0
    }
}

/// Branchlessly collapses the [`PolicyTag`] bits of all members active in `wiring` into an 8-bit
/// union (`0 alloc`, `0` data-dependent branches).
#[inline(always)]
#[must_use]
pub const fn collapse_active_tags(wiring: u16, member_tags: &[PolicyTag; MAX_PORTS]) -> PolicyTag {
    let mut active = 0u8;
    let mut i = 0usize;
    while i < MAX_PORTS {
        let bit = ((wiring >> i) & 1) as u8;
        let lane_mask = 0u8.wrapping_sub(bit);
        active |= member_tags[i].raw() & lane_mask;
        i += 1;
    }
    PolicyTag::new(active)
}

/// Branchlessly evaluates all member-mask [`PolicyClause`] entries against `wiring`, returning
/// `(clause_violation_mask, violated_member_mask)`.
#[inline(always)]
#[must_use]
pub const fn eval_policy_clauses(
    wiring: u16,
    clauses: &[PolicyClause; MAX_POLICY_CLAUSES],
) -> (u16, u16) {
    let mut violation_mask = 0u16;
    let mut member_union = 0u16;
    let mut i = 0usize;
    while i < MAX_POLICY_CLAUSES {
        let hit = clauses[i].matches(wiring) as u16;
        violation_mask |= hit << i;
        let hit_all = 0u16.wrapping_sub(hit);
        member_union |= (clauses[i].watch_mask & wiring) & hit_all;
        i += 1;
    }
    (violation_mask, member_union)
}

/// Branchlessly evaluates all tag-level [`TagClause`] entries against `active_tags`, returning
/// an 8-bit violation mask.
#[inline(always)]
#[must_use]
pub const fn eval_tag_clauses(
    active_tags: PolicyTag,
    clauses: &[TagClause; MAX_TAG_CLAUSES],
) -> u8 {
    let raw = active_tags.raw();
    let mut violation_mask = 0u8;
    let mut i = 0usize;
    while i < MAX_TAG_CLAUSES {
        let hit = clauses[i].matches(raw) as u8;
        violation_mask |= hit << i;
        i += 1;
    }
    violation_mask
}

/// Atomically and branchlessly evaluates both member-mask and collapsed tag-level TCAM tables.
#[inline(always)]
#[must_use]
pub const fn eval_policy(
    wiring: u16,
    member_tags: &[PolicyTag; MAX_PORTS],
    clauses: &[PolicyClause; MAX_POLICY_CLAUSES],
    tag_clauses: &[TagClause; MAX_TAG_CLAUSES],
) -> PolicyEvalReport {
    let active_tags = collapse_active_tags(wiring, member_tags);
    let (clause_violation_mask, violated_member_mask) = eval_policy_clauses(wiring, clauses);
    let tag_violation_mask = eval_tag_clauses(active_tags, tag_clauses);
    let violation_count =
        (clause_violation_mask.count_ones() + tag_violation_mask.count_ones()) as u8;
    let vetoed = ((clause_violation_mask != 0) | (tag_violation_mask != 0)) as u8;

    PolicyEvalReport {
        clause_violation_mask,
        violated_member_mask,
        tag_violation_mask,
        active_tag_mask: active_tags.raw(),
        violation_count,
        vetoed,
    }
}

const _: () = {
    assert!(size_of::<TaintRestrict>() == 1);
    assert!(align_of::<TaintRestrict>() == 1);
    assert!(size_of::<PolicyTag>() == 1);
    assert!(align_of::<PolicyTag>() == 1);
    assert!(size_of::<PolicyClause>() == POD_SIZE_POLICY_CLAUSE);
    assert!(size_of::<TagClause>() == POD_SIZE_TAG_CLAUSE);
    assert!(align_of::<TagClause>() == 1);
    assert!(size_of::<PolicyEvalReport>() == POD_SIZE_POLICY_EVAL_REPORT);
};

#[cfg(test)]
mod tests {
    use core::mem::offset_of;

    use super::*;
    use crate::invariants::{
        POLICY_TAG_APPROVAL_GATE, POLICY_TAG_DESTRUCTIVE, POLICY_TAG_EGRESS_SINK,
        POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SANDBOX_ISOLATED,
        POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, RESTRICT_EPHEMERAL, RESTRICT_IMMUTABLE,
        RESTRICT_PINNED,
    };

    #[test]
    fn pod_layout_offsets_have_zero_implicit_padding() {
        assert_eq!(offset_of!(PolicyClause, watch_mask), 0);
        assert_eq!(offset_of!(PolicyClause, bad_pattern), 2);
        assert_eq!(offset_of!(TagClause, watch_mask), 0);
        assert_eq!(offset_of!(TagClause, bad_pattern), 1);
        assert_eq!(offset_of!(PolicyEvalReport, clause_violation_mask), 0);
        assert_eq!(offset_of!(PolicyEvalReport, violated_member_mask), 2);
        assert_eq!(offset_of!(PolicyEvalReport, tag_violation_mask), 4);
        assert_eq!(offset_of!(PolicyEvalReport, active_tag_mask), 5);
        assert_eq!(offset_of!(PolicyEvalReport, violation_count), 6);
        assert_eq!(offset_of!(PolicyEvalReport, vetoed), 7);
    }

    #[test]
    fn taint_restrict_masks_static_bits_and_blocks_egress() {
        let t = TaintRestrict::from_raw_masked(
            RESTRICT_LOCAL_ONLY | RESTRICT_EPHEMERAL | RESTRICT_IMMUTABLE | RESTRICT_PINNED,
        );
        assert_eq!(t.raw(), RESTRICT_LOCAL_ONLY | RESTRICT_EPHEMERAL);
        assert!(t.blocks_external_egress());
        assert!(!TaintRestrict::from_raw_masked(RESTRICT_EPHEMERAL).blocks_external_egress());
    }

    #[test]
    fn tag_clause_trifecta_and_permutation_invariance() {
        let mut tags = [PolicyTag::NONE; MAX_PORTS];
        tags[0] = PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY);
        tags[1] = PolicyTag::new(POLICY_TAG_UNTRUSTED_IN);
        tags[2] = PolicyTag::new(POLICY_TAG_EGRESS_SINK);
        tags[3] = PolicyTag::new(POLICY_TAG_DESTRUCTIVE);
        tags[4] = PolicyTag::new(POLICY_TAG_APPROVAL_GATE | POLICY_TAG_SANDBOX_ISOLATED);
        tags[5] = PolicyTag::new(POLICY_TAG_PINNED_GUARD);

        let clauses = [PolicyClause::disabled(); MAX_POLICY_CLAUSES];
        let mut tag_clauses = [TagClause::disabled(); MAX_TAG_CLAUSES];
        tag_clauses[0] = TagClause::LETHAL_TRIFECTA;
        tag_clauses[1] =
            TagClause::require_any_of(POLICY_TAG_DESTRUCTIVE, POLICY_TAG_APPROVAL_GATE);

        // Secret + untrusted without egress -> legal.
        let ok = eval_policy(
            (1 << 0) | (1 << 1) | (1 << 5),
            &tags,
            &clauses,
            &tag_clauses,
        );
        assert!(!ok.is_vetoed());

        // Secret + untrusted + egress -> vetoed by LETHAL_TRIFECTA.
        let bad = eval_policy(
            (1 << 0) | (1 << 1) | (1 << 2),
            &tags,
            &clauses,
            &tag_clauses,
        );
        assert!(bad.is_vetoed());
        assert_eq!(bad.tag_violation_mask, 1);

        // Destructive without approval -> vetoed; with approval -> legal.
        let bad_d = eval_policy(1 << 3, &tags, &clauses, &tag_clauses);
        assert!(bad_d.is_vetoed());
        let ok_d = eval_policy((1 << 3) | (1 << 4), &tags, &clauses, &tag_clauses);
        assert!(!ok_d.is_vetoed());
    }
}
