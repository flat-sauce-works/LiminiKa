// name: src/liminal/src/policy.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Level 0 policy vocabulary: 8-bit member tags ([`PolicyTag`]), clause tables ([`PolicyClause`],
//! [`TagClause`]), and the monotonic upward-restriction contract ([`propagate_upward`]).

use core::mem::size_of;

use crate::invariants::{
    MAX_TAG_CLAUSES, POD_SIZE_POLICY_CLAUSE, POD_SIZE_POLICY_EVAL_REPORT, POD_SIZE_TAG_CLAUSE,
    POLICY_TAG_TAINTED_EGRESS_TRIAD_MASK, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
    RESTRICT_UPWARD_TAINT_MASK,
};

/// Monotonically unions `child_restrict` into `parent_restrict`, retaining only upward-taintable
/// bits (`LOCAL_ONLY | NO_EGRESS | EPHEMERAL`). Static bits such as `PINNED` never leak upward.
#[inline(always)]
#[must_use]
pub const fn propagate_upward(parent_restrict: u8, child_restrict: u8) -> u8 {
    (parent_restrict | child_restrict) & RESTRICT_UPWARD_TAINT_MASK
}

/// Returns `true` when `restrict_mask` forbids external egress (`NO_EGRESS` or `LOCAL_ONLY`).
#[inline(always)]
#[must_use]
pub const fn restrict_blocks_egress(restrict_mask: u8) -> bool {
    (restrict_mask & (RESTRICT_NO_EGRESS | RESTRICT_LOCAL_ONLY)) != 0
}

/// Compact 1-byte (`#[repr(transparent)]`) policy tag bitset attached to each port.
///
/// Bits `0..4` classify dataflow and mutation hazards (`SECRET`, `UNTRUSTED_IN`, `EGRESS_SINK`,
/// `DESTRUCTIVE`); bits `4..8` classify protective qualifiers (`APPROVAL_GATE`,
/// `SANDBOX_ISOLATED`, `PINNED_GUARD`, `LOCAL_ONLY`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PolicyTag(u8);

impl PolicyTag {
    /// Empty policy tag set.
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

    /// Returns `true` when at least one bit in `mask` is set in `self`.
    #[inline(always)]
    #[must_use]
    pub const fn has_any(self, mask: u8) -> bool {
        (self.0 & mask) != 0
    }

    /// Returns the bitwise union of two tag bitsets.
    #[inline(always)]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Portable 4-byte (`#[repr(C)]`) clause over a 16-port wiring mask.
///
/// Fires iff `(watch_mask != 0) & ((wiring & watch_mask) == bad_pattern)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PolicyClause {
    /// Bitmask of ports inspected by this clause (`0` disables the clause).
    pub watch_mask: u16,
    /// Masked pattern that triggers a violation.
    pub bad_pattern: u16,
}

impl PolicyClause {
    /// Returns an inert disabled clause.
    #[inline(always)]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            watch_mask: 0,
            bad_pattern: 0,
        }
    }

    /// Constructs a forbidden-conjunction clause firing when all bits in `member_mask` are `1`.
    #[inline(always)]
    #[must_use]
    pub const fn forbid_all(member_mask: u16) -> Self {
        Self {
            watch_mask: member_mask,
            bad_pattern: member_mask,
        }
    }

    /// Returns `true` when `bad_pattern` has no stray `1` bits outside `watch_mask`.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        (self.bad_pattern & !self.watch_mask) == 0
    }

    /// Evaluates this clause against a 16-port `wiring` mask.
    #[inline(always)]
    #[must_use]
    pub const fn matches(self, wiring: u16) -> bool {
        (self.watch_mask != 0) & ((wiring & self.watch_mask) == self.bad_pattern)
    }
}

/// Portable 2-byte (`#[repr(C)]`) clause over the collapsed 8-bit active [`PolicyTag`] union.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TagClause {
    /// Bitmask of policy tags inspected by this clause (`0` disables the clause).
    pub watch_mask: u8,
    /// Masked tag pattern triggering a violation.
    pub bad_pattern: u8,
}

impl TagClause {
    /// Single clause blocking any wiring that combines `SECRET`, `UNTRUSTED_IN`, and `EGRESS_SINK`.
    pub const TAINTED_EGRESS_TRIAD: Self = Self::forbid_all(POLICY_TAG_TAINTED_EGRESS_TRIAD_MASK);

    /// Returns an inert disabled clause.
    #[inline(always)]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            watch_mask: 0,
            bad_pattern: 0,
        }
    }

    /// Constructs a forbidden tag-conjunction clause.
    #[inline(always)]
    #[must_use]
    pub const fn forbid_all(tag_mask: u8) -> Self {
        Self {
            watch_mask: tag_mask,
            bad_pattern: tag_mask,
        }
    }

    /// Constructs an OR-prerequisite clause firing when all `trigger_tags` are active while none
    /// of `required_any_tags` are active.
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

    /// Returns `true` when `bad_pattern` has no stray `1` bits outside `watch_mask`.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        (self.bad_pattern & !self.watch_mask) == 0
    }

    /// Evaluates this clause against a collapsed 8-bit `active_tags` mask.
    #[inline(always)]
    #[must_use]
    pub const fn matches(self, active_tags: u8) -> bool {
        (self.watch_mask != 0) & ((active_tags & self.watch_mask) == self.bad_pattern)
    }
}

/// Portable 8-byte (`#[repr(C)]`) clause evaluation outcome.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PolicyEvalReport {
    /// Bitmask of violated member-mask clauses.
    pub clause_violation_mask: u16,
    /// Union of active members participating in violated member-mask clauses.
    pub violated_member_mask: u16,
    /// Bitmask of violated tag clauses.
    pub tag_violation_mask: u8,
    /// Collapsed active [`PolicyTag`] union observed across the wiring.
    pub active_tag_mask: u8,
    /// Total number of fired clauses.
    pub violation_count: u8,
    /// `1` if any member-mask or tag clause fired, `0` otherwise.
    pub vetoed: u8,
}

impl PolicyEvalReport {
    /// Returns `true` when at least one clause vetoed the candidate wiring.
    #[inline(always)]
    #[must_use]
    pub const fn is_vetoed(self) -> bool {
        self.vetoed != 0
    }
}

/// Evaluates all tag-union [`TagClause`] entries against `active_tags`, returning a violation mask.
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
        violation_mask |= (clauses[i].matches(raw) as u8) << i;
        i += 1;
    }
    violation_mask
}

const _: () = {
    assert!(size_of::<PolicyTag>() == size_of::<u8>());
    assert!(size_of::<PolicyClause>() == POD_SIZE_POLICY_CLAUSE);
    assert!(size_of::<TagClause>() == POD_SIZE_TAG_CLAUSE);
    assert!(size_of::<PolicyEvalReport>() == POD_SIZE_POLICY_EVAL_REPORT);
};

#[cfg(test)]
mod tests {
    use core::mem::offset_of;

    use super::*;
    use crate::invariants::{
        POLICY_TAG_APPROVAL_GATE, POLICY_TAG_DESTRUCTIVE, POLICY_TAG_EGRESS_SINK,
        POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, RESTRICT_EPHEMERAL, RESTRICT_PINNED,
    };

    #[test]
    fn pod_layout_offsets_have_zero_implicit_padding() {
        assert_eq!(offset_of!(PolicyClause, bad_pattern), 2);
        assert_eq!(offset_of!(TagClause, bad_pattern), 1);
        assert_eq!(offset_of!(PolicyEvalReport, violated_member_mask), 2);
        assert_eq!(offset_of!(PolicyEvalReport, tag_violation_mask), 4);
        assert_eq!(offset_of!(PolicyEvalReport, vetoed), 7);
    }

    #[test]
    fn upward_restrictions_are_monotonic_and_drop_static_bits() {
        let up = propagate_upward(RESTRICT_LOCAL_ONLY, RESTRICT_EPHEMERAL | RESTRICT_PINNED);
        assert_eq!(up, RESTRICT_LOCAL_ONLY | RESTRICT_EPHEMERAL);
        assert!(restrict_blocks_egress(up));
        assert!(!restrict_blocks_egress(RESTRICT_EPHEMERAL));
    }

    #[test]
    fn tainted_egress_triad_and_prerequisite_clauses_are_order_invariant() {
        let mut clauses = [TagClause::disabled(); MAX_TAG_CLAUSES];
        clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
        clauses[1] = TagClause::require_any_of(POLICY_TAG_DESTRUCTIVE, POLICY_TAG_APPROVAL_GATE);
        let ok = PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN);
        assert_eq!(eval_tag_clauses(ok, &clauses), 0);
        let triad = ok.union(PolicyTag::new(POLICY_TAG_EGRESS_SINK));
        assert_eq!(eval_tag_clauses(triad, &clauses), 1);
        let destructive = PolicyTag::new(POLICY_TAG_DESTRUCTIVE);
        assert_eq!(eval_tag_clauses(destructive, &clauses), 2);
        let approved = destructive.union(PolicyTag::new(POLICY_TAG_APPROVAL_GATE));
        assert_eq!(eval_tag_clauses(approved, &clauses), 0);
        assert!(PolicyClause::forbid_all(0b101).matches(0b111));
        assert!(!PolicyClause::disabled().matches(u16::MAX));
        assert!(PolicyClause::forbid_all(0b101).is_valid());
    }
}
