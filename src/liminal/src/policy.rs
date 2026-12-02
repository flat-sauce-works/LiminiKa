// name: src/liminal/src/policy.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Level 0 branchless TCAM policy clauses ([`PolicyClause`], [`TagClause`]),
//! 3-bit driver capability bitsets ([`DriverCaps`]), and 8-bit member policy tags
//! ([`PolicyTag`]).
//!
//! Strictly `#![no_std]` and `#![forbid(unsafe_code)]`, depending only on Rust `core` and Lv.0
//! `liminal` modules (`0 alloc`, `0` float arithmetic, constant-time bitwise evaluation).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::mem::{align_of, offset_of, size_of};

use crate::composite::MAX_COMPOSITE_SPACES;

// ===================================================================
// 1. 3-Bit Driver Capability Mask (`DriverCaps`)
// ===================================================================

/// Driver capability bit `0`: deterministic mechanical reflex spine enabled (`0x01`).
pub const DRIVER_CAP_SPINE: u8 = 1 << 0;
/// Driver capability bit `1`: symmetry-breaking exploration driver enabled (`0x02`).
pub const DRIVER_CAP_EGO: u8 = 1 << 1;
/// Driver capability bit `2`: bounded viability and safety envelope driver enabled (`0x04`).
pub const DRIVER_CAP_ENVELOPE: u8 = 1 << 2;
/// Bitmask of all defined `DRIVER_CAP_*` bits (`0x07`).
pub const DRIVER_CAP_KNOWN_MASK: u8 = DRIVER_CAP_SPINE | DRIVER_CAP_EGO | DRIVER_CAP_ENVELOPE;

/// Compact 1-byte (`#[repr(transparent)]`) 3-bit capability mask governing which isolated
/// execution drivers (`Spine`, `Ego`, `Envelope`) participate in an evaluation.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DriverCaps(u8);

impl DriverCaps {
    /// Empty capability set (no drivers active).
    pub const NONE: Self = Self(0);
    /// Mechanical `Spine` driver only.
    pub const SPINE: Self = Self(DRIVER_CAP_SPINE);
    /// Symmetry-breaking `Ego` driver only.
    pub const EGO: Self = Self(DRIVER_CAP_EGO);
    /// Bounded safety `Envelope` driver only.
    pub const ENVELOPE: Self = Self(DRIVER_CAP_ENVELOPE);
    /// All three isolated drivers (`SPINE | EGO | ENVELOPE`).
    pub const ALL: Self = Self(DRIVER_CAP_KNOWN_MASK);

    /// Wraps a raw capability bitmask, masking out any undefined upper bits.
    #[inline(always)]
    #[must_use]
    pub const fn from_raw_masked(raw: u8) -> Self {
        Self(raw & DRIVER_CAP_KNOWN_MASK)
    }

    /// Validates that no unknown upper bits are set and returns [`Some`] on valid input.
    #[inline(always)]
    #[must_use]
    pub const fn from_raw_checked(raw: u8) -> Option<Self> {
        if (raw & !DRIVER_CAP_KNOWN_MASK) == 0 {
            Some(Self(raw))
        } else {
            None
        }
    }

    /// Returns the underlying raw 3-bit mask (`0..=7`).
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u8 {
        self.0
    }

    /// Returns `true` when no driver capability bits are set.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` when `DRIVER_CAP_SPINE` is set.
    #[inline(always)]
    #[must_use]
    pub const fn has_spine(self) -> bool {
        (self.0 & DRIVER_CAP_SPINE) != 0
    }

    /// Returns `true` when `DRIVER_CAP_EGO` is set.
    #[inline(always)]
    #[must_use]
    pub const fn has_ego(self) -> bool {
        (self.0 & DRIVER_CAP_EGO) != 0
    }

    /// Returns `true` when `DRIVER_CAP_ENVELOPE` is set.
    #[inline(always)]
    #[must_use]
    pub const fn has_envelope(self) -> bool {
        (self.0 & DRIVER_CAP_ENVELOPE) != 0
    }

    /// Returns `true` when every capability bit in `other` is present in `self`.
    #[inline(always)]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns the bitwise union (`self | other`) of two capability masks.
    #[inline(always)]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the bitwise intersection (`self & other`) of two capability masks.
    #[inline(always)]
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

// ===================================================================
// 2. 8-Bit Member Policy Tags (`PolicyTag`)
// ===================================================================

/// Hazard policy tag bit `0`: member accesses private or secret data (`0x01`).
pub const POLICY_TAG_SECRET: u8 = 1 << 0;
/// Hazard policy tag bit `1`: member ingests untrusted external input (`0x02`).
pub const POLICY_TAG_UNTRUSTED_IN: u8 = 1 << 1;
/// Hazard policy tag bit `2`: member can transmit data to an external egress sink (`0x04`).
pub const POLICY_TAG_EGRESS_SINK: u8 = 1 << 2;
/// Hazard policy tag bit `3`: member performs irreversible or destructive mutation (`0x08`).
pub const POLICY_TAG_DESTRUCTIVE: u8 = 1 << 3;
/// Lower 4-bit mask covering hazard/dataflow policy tags (`0x0F`).
pub const POLICY_TAG_HAZARD_MASK: u8 =
    POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN | POLICY_TAG_EGRESS_SINK | POLICY_TAG_DESTRUCTIVE;

/// Guard policy tag bit `4`: member supplies an explicit authorization or approval gate (`0x10`).
pub const POLICY_TAG_APPROVAL_GATE: u8 = 1 << 4;
/// Guard policy tag bit `5`: member executes inside an isolated sandbox (`0x20`).
pub const POLICY_TAG_SANDBOX_ISOLATED: u8 = 1 << 5;
/// Guard policy tag bit `6`: member enforces a host-pinned safety guard (`0x40`).
pub const POLICY_TAG_PINNED_GUARD: u8 = 1 << 6;
/// Guard policy tag bit `7`: member is confined to local-only execution (`0x80`).
pub const POLICY_TAG_LOCAL_ONLY: u8 = 1 << 7;
/// Upper 4-bit mask covering guard/confinement policy tags (`0xF0`).
pub const POLICY_TAG_GUARD_MASK: u8 = POLICY_TAG_APPROVAL_GATE
    | POLICY_TAG_SANDBOX_ISOLATED
    | POLICY_TAG_PINNED_GUARD
    | POLICY_TAG_LOCAL_ONLY;

/// Canonical 3-way combination mask for secret + untrusted input + egress sink (`0x07`).
pub const POLICY_TAG_LETHAL_TRIFECTA_MASK: u8 =
    POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN | POLICY_TAG_EGRESS_SINK;

/// Compact 1-byte (`#[repr(transparent)]`) policy tag bitset attached to each member in a
/// 16-member composite space.
///
/// Bits `0..4` classify dataflow/mutation hazards (`SECRET`, `UNTRUSTED_IN`, `EGRESS_SINK`,
/// `DESTRUCTIVE`), while bits `4..8` classify protective qualifiers (`APPROVAL_GATE`,
/// `SANDBOX_ISOLATED`, `PINNED_GUARD`, `LOCAL_ONLY`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PolicyTag(u8);

impl PolicyTag {
    /// Empty policy tag set (no hazard or guard tags set).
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

    /// Returns only the lower 4 hazard/dataflow tag bits (`self.0 & 0x0F`).
    #[inline(always)]
    #[must_use]
    pub const fn hazard_bits(self) -> u8 {
        self.0 & POLICY_TAG_HAZARD_MASK
    }

    /// Returns only the upper 4 guard/confinement tag bits (`self.0 & 0xF0`).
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

/// Fixed member capacity covered by 16-bit wiring masks (`16`).
pub const MAX_POLICY_MEMBERS: usize = MAX_COMPOSITE_SPACES;

/// Maximum fixed number of 16-bit member-mask TCAM clauses evaluated in one batch (`16`).
pub const MAX_POLICY_CLAUSES: usize = 16;

/// Maximum fixed number of 8-bit tag-level TCAM clauses evaluated in one batch (`8`).
pub const MAX_TAG_CLAUSES: usize = 8;

/// Portable 4-byte (`#[repr(C)]`, zero implicit padding) ternary content-addressable (TCAM)
/// policy clause over a 16-member wiring bitmask.
///
/// A clause fires (signals a policy violation) branchlessly iff:
/// `(watch_mask != 0) & ((wiring & watch_mask) == bad_pattern)`.
///
/// This single predicate uniformly expresses:
/// - **Arbitrary $k$-way forbidden conjunction** via [`Self::forbid_all`] (e.g., 2-way toxic
///   pair or 3-way combination).
/// - **Prerequisite enforcement (OR-require)** via [`Self::require_any_of`] (all bits in
///   `trigger_mask` active while none of `required_any_mask` are active).
/// - **Minimum guard floor** via [`Self::require_minimum_any`] (all guard bits simultaneously off).
/// - **Inert/disabled entry** via `watch_mask == 0`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PolicyClause {
    /// Bitmask of member positions inspected by this clause (`0` disables the clause, `offset 0..2`).
    pub watch_mask: u16,
    /// Masked pattern that triggers a violation (`offset 2..4`).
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

    /// Constructs a raw TCAM clause, masking `bad_pattern` to `watch_mask` so unreachable
    /// don't-care bits can never silently disable matching.
    #[inline(always)]
    #[must_use]
    pub const fn new_masked(watch_mask: u16, bad_pattern: u16) -> Self {
        Self {
            watch_mask,
            bad_pattern: bad_pattern & watch_mask,
        }
    }

    /// Constructs a $k$-way forbidden conjunction clause that fires when **all** bits in
    /// `member_mask` are simultaneously `1` (`watch_mask = member_mask`, `bad_pattern = member_mask`).
    #[inline(always)]
    #[must_use]
    pub const fn forbid_all(member_mask: u16) -> Self {
        Self {
            watch_mask: member_mask,
            bad_pattern: member_mask,
        }
    }

    /// Constructs an OR-prerequisite clause that fires when **all** bits in `trigger_mask` are `1`
    /// while **none** of the bits in `required_any_mask` are `1`.
    ///
    /// Note: To require *every* bit in a set (`AND`-require), emit one `require_any_of` clause per
    /// required bit. If `trigger_mask == 0` or `trigger_mask` overlaps `required_any_mask` on all
    /// trigger bits, returns [`Self::disabled`] to avoid degenerate always-on or contradictory rules.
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

    /// Constructs a minimum-guarantee clause that fires when **none** of the bits in `guard_mask`
    /// are active (`watch_mask = guard_mask`, `bad_pattern = 0`).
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
    ///
    /// Returns `true` iff `self` is enabled and `(wiring & watch_mask) == bad_pattern`.
    #[inline(always)]
    #[must_use]
    pub const fn matches(self, wiring: u16) -> bool {
        (self.watch_mask != 0) & ((wiring & self.watch_mask) == self.bad_pattern)
    }
}

/// Portable 2-byte (`#[repr(C)]`, zero implicit padding) TCAM policy clause over the collapsed
/// 8-bit active [`PolicyTag`] union of a composite wiring.
///
/// Evaluating tag-level rules over the collapsed active tag union avoids combinatorial clause
/// explosion when multiple members share the same hazard tag (e.g., many `SECRET`,
/// `UNTRUSTED_IN`, and `EGRESS_SINK` members are all protected by a single 2-byte clause) and is
/// strictly invariant to member permutation.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TagClause {
    /// Bitmask of policy tags inspected by this clause (`0` disables the clause, `offset 0`).
    pub watch_mask: u8,
    /// Masked tag pattern triggering a violation (`offset 1`).
    pub bad_pattern: u8,
}

impl TagClause {
    /// Canonical single-clause guard blocking any wiring that simultaneously activates at least
    /// one `SECRET`, one `UNTRUSTED_IN`, and one `EGRESS_SINK` member (`0x07`).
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

    /// Constructs a $k$-way forbidden tag conjunction clause.
    #[inline(always)]
    #[must_use]
    pub const fn forbid_all(tag_mask: u8) -> Self {
        Self {
            watch_mask: tag_mask,
            bad_pattern: tag_mask,
        }
    }

    /// Constructs an OR-prerequisite tag clause that fires when all bits in `trigger_tags`
    /// are active while none of the bits in `required_any_tags` are active.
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

    /// Constructs a minimum-guarantee tag clause that fires when none of `guard_tags` are
    /// active across the selected wiring.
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
// 4. Branchless Batch Policy Evaluation (`0 alloc`, `0` Branches)
// ===================================================================

/// Portable 8-byte (`#[repr(C)]`, zero implicit padding) outcome packet returned by
/// [`eval_policy`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PolicyEvalReport {
    /// Bitmask of violated member-mask clauses (`bit k = 1` iff `clauses[k]` fired, `offset 0..2`).
    pub clause_violation_mask: u16,
    /// Union of active members participating in violated member-mask clauses (`offset 2..4`).
    pub violated_member_mask: u16,
    /// Bitmask of violated tag clauses (`bit k = 1` iff `tag_clauses[k]` fired, `offset 4`).
    pub tag_violation_mask: u8,
    /// Collapsed active [`PolicyTag`] union observed across `wiring` (`offset 5`).
    pub active_tag_mask: u8,
    /// Total number of fired clauses (`0..=24`, `offset 6`).
    pub violation_count: u8,
    /// `1` if any member-mask or tag clause fired (`vetoed`), `0` otherwise (`offset 7`).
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

/// Branchlessly collapses the [`PolicyTag`] bits of all members active in `wiring` (`bit i == 1`)
/// into a single 8-bit active tag union (`0 alloc`, `0` data-dependent branches).
#[inline(always)]
#[must_use]
pub const fn collapse_active_tags(
    wiring: u16,
    member_tags: &[PolicyTag; MAX_POLICY_MEMBERS],
) -> PolicyTag {
    let mut active = 0u8;
    let mut i = 0usize;
    while i < MAX_POLICY_MEMBERS {
        let bit = ((wiring >> i) & 1) as u8;
        let lane_mask = 0u8.wrapping_sub(bit);
        active |= member_tags[i].raw() & lane_mask;
        i += 1;
    }
    PolicyTag::new(active)
}

/// Branchlessly evaluates all `16` member-mask [`PolicyClause`] entries against `wiring`,
/// returning `(clause_violation_mask, violated_member_mask)`.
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

/// Branchlessly evaluates all `8` tag-level [`TagClause`] entries against `active_tags`,
/// returning an 8-bit violation mask (`bit k == 1` iff `clauses[k]` fired).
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

/// Atomically and branchlessly evaluates both member-mask (`16` [`PolicyClause`]) and collapsed
/// tag-level (`8` [`TagClause`]) policy tables over a candidate 16-member `wiring`.
#[inline(always)]
#[must_use]
pub const fn eval_policy(
    wiring: u16,
    member_tags: &[PolicyTag; MAX_POLICY_MEMBERS],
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
    assert!(size_of::<DriverCaps>() == 1);
    assert!(align_of::<DriverCaps>() == 1);
    assert!(size_of::<PolicyTag>() == 1);
    assert!(align_of::<PolicyTag>() == 1);
    assert!(size_of::<PolicyClause>() == 4);
    assert!(align_of::<PolicyClause>() == 2);
    assert!(offset_of!(PolicyClause, watch_mask) == 0);
    assert!(offset_of!(PolicyClause, bad_pattern) == 2);
    assert!(size_of::<TagClause>() == 2);
    assert!(align_of::<TagClause>() == 1);
    assert!(offset_of!(TagClause, watch_mask) == 0);
    assert!(offset_of!(TagClause, bad_pattern) == 1);
    assert!(size_of::<PolicyEvalReport>() == 8);
    assert!(align_of::<PolicyEvalReport>() == 2);
    assert!(offset_of!(PolicyEvalReport, clause_violation_mask) == 0);
    assert!(offset_of!(PolicyEvalReport, violated_member_mask) == 2);
    assert!(offset_of!(PolicyEvalReport, tag_violation_mask) == 4);
    assert!(offset_of!(PolicyEvalReport, active_tag_mask) == 5);
    assert!(offset_of!(PolicyEvalReport, violation_count) == 6);
    assert!(offset_of!(PolicyEvalReport, vetoed) == 7);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_driver_caps_validation_and_set_ops() {
        assert!(DriverCaps::NONE.is_empty());
        assert_eq!(DriverCaps::ALL.raw(), 0b111);
        assert!(DriverCaps::ALL.has_spine());
        assert!(DriverCaps::ALL.has_ego());
        assert!(DriverCaps::ALL.has_envelope());
        assert_eq!(DriverCaps::from_raw_checked(0x07), Some(DriverCaps::ALL));
        assert_eq!(DriverCaps::from_raw_checked(0x08), None);
        assert_eq!(DriverCaps::from_raw_masked(0xFF), DriverCaps::ALL);

        let spine_env = DriverCaps::SPINE.union(DriverCaps::ENVELOPE);
        assert!(spine_env.contains(DriverCaps::SPINE));
        assert!(!spine_env.contains(DriverCaps::EGO));
        assert_eq!(
            spine_env.intersect(DriverCaps::ENVELOPE),
            DriverCaps::ENVELOPE
        );
    }

    #[test]
    fn test_policy_clause_four_idioms_and_inert_ignore() {
        // (0) Disabled clause never matches even for 0x0000 or 0xFFFF.
        let inert = PolicyClause::disabled();
        assert!(!inert.is_enabled());
        assert!(inert.is_valid());
        assert!(!inert.matches(0x0000));
        assert!(!inert.matches(0xFFFF));

        // (1) 2-way toxic pair: members 1 & 3 cannot both be active.
        let toxic_pair = PolicyClause::forbid_all((1 << 1) | (1 << 3));
        assert!(toxic_pair.is_valid());
        assert!(!toxic_pair.matches(1 << 1));
        assert!(!toxic_pair.matches(1 << 3));
        assert!(toxic_pair.matches((1 << 1) | (1 << 3)));
        assert!(toxic_pair.matches((1 << 1) | (1 << 3) | (1 << 7)));

        // (2) 3-way lethal trifecta: members 0, 2, 4 all active -> veto; any 2 of 3 -> pass.
        let trifecta = PolicyClause::forbid_all((1 << 0) | (1 << 2) | (1 << 4));
        assert!(!trifecta.matches((1 << 0) | (1 << 2)));
        assert!(!trifecta.matches((1 << 0) | (1 << 4)));
        assert!(!trifecta.matches((1 << 2) | (1 << 4)));
        assert!(trifecta.matches((1 << 0) | (1 << 2) | (1 << 4)));

        // (3) OR-require: member 5 (destructive) requires member 6 (approval) or 7 (sandbox).
        let req_guard = PolicyClause::require_any_of(1 << 5, (1 << 6) | (1 << 7));
        assert!(req_guard.is_valid());
        assert!(!req_guard.matches(0));
        assert!(req_guard.matches(1 << 5));
        assert!(!req_guard.matches((1 << 5) | (1 << 6)));
        assert!(!req_guard.matches((1 << 5) | (1 << 7)));
        assert!(!req_guard.matches((1 << 5) | (1 << 6) | (1 << 7)));

        // Degenerate require_any_of degrades safely to disabled.
        assert_eq!(
            PolicyClause::require_any_of(0, 1 << 6),
            PolicyClause::disabled()
        );
        assert_eq!(
            PolicyClause::require_any_of(1 << 5, 1 << 5),
            PolicyClause::disabled()
        );

        // (4) Minimum guard floor: at least one of members 14 or 15 must remain active.
        let min_guard = PolicyClause::require_minimum_any((1 << 14) | (1 << 15));
        assert!(min_guard.is_valid());
        assert!(min_guard.matches(0x00FF));
        assert!(!min_guard.matches(0x00FF | (1 << 14)));
        assert!(!min_guard.matches(0x00FF | (1 << 15)));

        // Invalid raw clause with stray bit outside watch_mask fails `is_valid`.
        let stray = PolicyClause {
            watch_mask: 0b0011,
            bad_pattern: 0b0101,
        };
        assert!(!stray.is_valid());
        assert!(PolicyClause::new_masked(0b0011, 0b0101).is_valid());
    }

    #[test]
    fn test_tag_clause_combinatorial_lethal_trifecta_and_combined_eval() {
        // 4 SECRET members (0..4), 3 UNTRUSTED_IN (4..7), 2 EGRESS_SINK (7..9)
        // -> 4 * 3 * 2 = 24 combinations, all guarded by ONE 2-byte `TagClause::LETHAL_TRIFECTA`.
        let mut tags = [PolicyTag::NONE; MAX_POLICY_MEMBERS];
        for tag in &mut tags[0..4] {
            *tag = PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY);
        }
        for tag in &mut tags[4..7] {
            *tag = PolicyTag::new(POLICY_TAG_UNTRUSTED_IN);
        }
        for tag in &mut tags[7..9] {
            *tag = PolicyTag::new(POLICY_TAG_EGRESS_SINK);
        }
        tags[10] = PolicyTag::new(POLICY_TAG_DESTRUCTIVE);
        tags[11] = PolicyTag::new(POLICY_TAG_APPROVAL_GATE);
        tags[12] = PolicyTag::new(POLICY_TAG_SANDBOX_ISOLATED);
        tags[15] = PolicyTag::new(POLICY_TAG_PINNED_GUARD);

        let mut clauses = [PolicyClause::disabled(); MAX_POLICY_CLAUSES];
        clauses[0] = PolicyClause::forbid_all((1 << 0) | (1 << 10));

        let mut tag_clauses = [TagClause::disabled(); MAX_TAG_CLAUSES];
        tag_clauses[0] = TagClause::LETHAL_TRIFECTA;
        tag_clauses[1] = TagClause::require_any_of(
            POLICY_TAG_DESTRUCTIVE,
            POLICY_TAG_APPROVAL_GATE | POLICY_TAG_SANDBOX_ISOLATED,
        );
        tag_clauses[2] = TagClause::require_minimum_any(POLICY_TAG_PINNED_GUARD);

        // Local secret + untrusted input + pinned guard (no egress) -> PASSES cleanly.
        let local_rag_wiring = (1 << 0) | (1 << 4) | (1 << 15);
        let ok_rep = eval_policy(local_rag_wiring, &tags, &clauses, &tag_clauses);
        assert!(!ok_rep.is_vetoed());
        assert_eq!(ok_rep.violation_count, 0);
        assert_eq!(
            ok_rep.active_tag_mask,
            POLICY_TAG_SECRET
                | POLICY_TAG_LOCAL_ONLY
                | POLICY_TAG_UNTRUSTED_IN
                | POLICY_TAG_PINNED_GUARD
        );

        // Exhaustively verify all 4 * 3 * 2 = 24 Lethal Trifecta combinations are vetoed by tag clause 0.
        for s in 0..4usize {
            for u in 4..7usize {
                for e in 7..9usize {
                    let wiring = (1u16 << s) | (1u16 << u) | (1u16 << e) | (1u16 << 15);
                    let rep = eval_policy(wiring, &tags, &clauses, &tag_clauses);
                    assert!(rep.is_vetoed());
                    assert_eq!(rep.tag_violation_mask, 1 << 0);
                    assert_eq!(rep.clause_violation_mask, 0);
                    assert_eq!(rep.violation_count, 1);
                }
            }
        }

        // Destructive without approval/sandbox AND without pinned guard AND paired with member 0 ->
        // triggers mask clause 0 + tag clause 1 + tag clause 2 simultaneously (count = 3).
        let multi_bad = (1 << 0) | (1 << 10);
        let bad_rep = eval_policy(multi_bad, &tags, &clauses, &tag_clauses);
        assert!(bad_rep.is_vetoed());
        assert_eq!(bad_rep.clause_violation_mask, 1 << 0);
        assert_eq!(bad_rep.violated_member_mask, multi_bad);
        assert_eq!(bad_rep.tag_violation_mask, (1 << 1) | (1 << 2));
        assert_eq!(bad_rep.violation_count, 3);

        // Adding sandbox (member 12) + pinned guard (member 15) clears tag clauses 1 & 2, leaving
        // member 10 without member 0 -> fully permitted.
        let safe_destructive = (1 << 10) | (1 << 12) | (1 << 15);
        let safe_rep = eval_policy(safe_destructive, &tags, &clauses, &tag_clauses);
        assert!(!safe_rep.is_vetoed());
        assert_eq!(safe_rep.violation_count, 0);
    }

    #[test]
    fn test_tag_policy_is_permutation_invariant() {
        let mut tags_a = [PolicyTag::NONE; MAX_POLICY_MEMBERS];
        tags_a[0] = PolicyTag::new(POLICY_TAG_SECRET);
        tags_a[1] = PolicyTag::new(POLICY_TAG_UNTRUSTED_IN);
        tags_a[2] = PolicyTag::new(POLICY_TAG_EGRESS_SINK);
        tags_a[3] = PolicyTag::new(POLICY_TAG_PINNED_GUARD);

        // Re-index members in reverse order (`i -> 15 - i`).
        let mut tags_b = [PolicyTag::NONE; MAX_POLICY_MEMBERS];
        for i in 0..MAX_POLICY_MEMBERS {
            tags_b[15 - i] = tags_a[i];
        }

        let no_mask_clauses = [PolicyClause::disabled(); MAX_POLICY_CLAUSES];
        let mut tag_clauses = [TagClause::disabled(); MAX_TAG_CLAUSES];
        tag_clauses[0] = TagClause::LETHAL_TRIFECTA;
        tag_clauses[1] = TagClause::require_minimum_any(POLICY_TAG_PINNED_GUARD);

        for mask_4b in 0u16..16u16 {
            let mut rev_mask = 0u16;
            for bit in 0..4usize {
                if ((mask_4b >> bit) & 1) != 0 {
                    rev_mask |= 1u16 << (15 - bit);
                }
            }
            let rep_a = eval_policy(mask_4b, &tags_a, &no_mask_clauses, &tag_clauses);
            let rep_b = eval_policy(rev_mask, &tags_b, &no_mask_clauses, &tag_clauses);
            assert_eq!(rep_a, rep_b);
        }
    }
}
