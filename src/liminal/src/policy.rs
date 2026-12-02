// name: src/liminal/src/policy.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Level 0 branchless 16-bit TCAM policy clauses ([`PolicyClause`], [`AttrPolicyClause`]),
//! 3-bit driver capability bitsets ([`DriverCaps`]), and 8-bit slot attribute classes
//! ([`SlotAttrClass`]).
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
/// execution drivers (`Spine`, `Ego`, `Envelope`) participate in a composite evaluation.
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
// 2. 8-Bit Slot Attribute Classes (`SlotAttrClass`)
// ===================================================================

/// Security attribute class bit `0`: slot accesses private or secret data (`0x01`).
pub const ATTR_CLASS_SECRET: u8 = 1 << 0;
/// Security attribute class bit `1`: slot ingests untrusted external input (`0x02`).
pub const ATTR_CLASS_UNTRUSTED_IN: u8 = 1 << 1;
/// Security attribute class bit `2`: slot can transmit data to an external egress sink (`0x04`).
pub const ATTR_CLASS_EGRESS_SINK: u8 = 1 << 2;
/// Security attribute class bit `3`: slot performs irreversible or destructive mutation (`0x08`).
pub const ATTR_CLASS_DESTRUCTIVE: u8 = 1 << 3;
/// Lower 4-bit mask covering security/hazard attribute classes (`0x0F`).
pub const ATTR_CLASS_SECURITY_MASK: u8 =
    ATTR_CLASS_SECRET | ATTR_CLASS_UNTRUSTED_IN | ATTR_CLASS_EGRESS_SINK | ATTR_CLASS_DESTRUCTIVE;

/// Control qualifier bit `4`: slot supplies an explicit authorization or approval gate (`0x10`).
pub const ATTR_CLASS_APPROVAL_GATE: u8 = 1 << 4;
/// Control qualifier bit `5`: slot executes inside an isolated sandbox (`0x20`).
pub const ATTR_CLASS_SANDBOX_ISOLATED: u8 = 1 << 5;
/// Control qualifier bit `6`: slot enforces a host-pinned safety guard (`0x40`).
pub const ATTR_CLASS_PINNED_GUARD: u8 = 1 << 6;
/// Control qualifier bit `7`: slot is confined to local-only execution (`0x80`).
pub const ATTR_CLASS_LOCAL_ONLY: u8 = 1 << 7;
/// Upper 4-bit mask covering control/guard qualifier classes (`0xF0`).
pub const ATTR_CLASS_CONTROL_MASK: u8 = ATTR_CLASS_APPROVAL_GATE
    | ATTR_CLASS_SANDBOX_ISOLATED
    | ATTR_CLASS_PINNED_GUARD
    | ATTR_CLASS_LOCAL_ONLY;

/// Canonical 3-way combination mask for secret + untrusted input + egress sink (`0x07`).
pub const ATTR_CLASS_LETHAL_TRIFECTA_MASK: u8 =
    ATTR_CLASS_SECRET | ATTR_CLASS_UNTRUSTED_IN | ATTR_CLASS_EGRESS_SINK;

/// Compact 1-byte (`#[repr(transparent)]`) attribute classification attached to each slot in a
/// 16-slot composite space.
///
/// Bits `0..4` classify dataflow/mutation hazards (`SECRET`, `UNTRUSTED_IN`, `EGRESS_SINK`,
/// `DESTRUCTIVE`), while bits `4..8` classify protective qualifiers (`APPROVAL_GATE`,
/// `SANDBOX_ISOLATED`, `PINNED_GUARD`, `LOCAL_ONLY`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SlotAttrClass(u8);

impl SlotAttrClass {
    /// Empty attribute class (no hazard or control qualifiers set).
    pub const NONE: Self = Self(0);

    /// Wraps a raw 8-bit attribute class mask.
    #[inline(always)]
    #[must_use]
    pub const fn new(raw: u8) -> Self {
        Self(raw)
    }

    /// Returns the raw 8-bit attribute mask.
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u8 {
        self.0
    }

    /// Returns only the lower 4 security/hazard class bits (`self.0 & 0x0F`).
    #[inline(always)]
    #[must_use]
    pub const fn security_bits(self) -> u8 {
        self.0 & ATTR_CLASS_SECURITY_MASK
    }

    /// Returns only the upper 4 control/guard qualifier bits (`self.0 & 0xF0`).
    #[inline(always)]
    #[must_use]
    pub const fn control_bits(self) -> u8 {
        self.0 & ATTR_CLASS_CONTROL_MASK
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

    /// Returns the bitwise union (`self | other`) of two attribute sets.
    #[inline(always)]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

// ===================================================================
// 3. Branchless TCAM Policy Clauses (`PolicyClause` & `AttrPolicyClause`)
// ===================================================================

/// Maximum fixed number of 16-bit slot-level TCAM clauses evaluated in one batch (`16`).
pub const MAX_SLOT_POLICY_CLAUSES: usize = 16;

/// Maximum fixed number of 8-bit attribute-class TCAM clauses evaluated in one batch (`8`).
pub const MAX_ATTR_POLICY_CLAUSES: usize = 8;

/// Portable 4-byte (`#[repr(C)]`, zero implicit padding) ternary content-addressable (TCAM)
/// policy clause over a 16-slot wiring bitmask.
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
/// - **Inert/disabled slot** via `watch_mask == 0`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PolicyClause {
    /// Bitmask of slot indices inspected by this clause (`0` disables the clause, `offset 0..2`).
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
    /// `slot_mask` are simultaneously `1` (`watch_mask = slot_mask`, `bad_pattern = slot_mask`).
    #[inline(always)]
    #[must_use]
    pub const fn forbid_all(slot_mask: u16) -> Self {
        Self {
            watch_mask: slot_mask,
            bad_pattern: slot_mask,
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

    /// Evaluates this clause against a 16-slot `wiring` bitmask branchlessly.
    ///
    /// Returns `true` iff `self` is enabled and `(wiring & watch_mask) == bad_pattern`.
    #[inline(always)]
    #[must_use]
    pub const fn matches(self, wiring: u16) -> bool {
        (self.watch_mask != 0) & ((wiring & self.watch_mask) == self.bad_pattern)
    }
}

/// Portable 2-byte (`#[repr(C)]`, zero implicit padding) TCAM policy clause over the collapsed
/// 8-bit active [`SlotAttrClass`] union of a composite wiring.
///
/// Evaluating class-level rules over the collapsed active attribute union avoids combinatorial
/// clause explosion when multiple slots share the same security class (e.g., many `SECRET`,
/// `UNTRUSTED_IN`, and `EGRESS_SINK` slots are all protected by a single 2-byte clause).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct AttrPolicyClause {
    /// Bitmask of attribute classes inspected by this clause (`0` disables the clause, `offset 0`).
    pub watch_mask: u8,
    /// Masked attribute pattern triggering a violation (`offset 1`).
    pub bad_pattern: u8,
}

impl AttrPolicyClause {
    /// Canonical single-clause guard blocking any wiring that simultaneously activates at least
    /// one `SECRET`, one `UNTRUSTED_IN`, and one `EGRESS_SINK` slot (`0x07`).
    pub const LETHAL_TRIFECTA: Self = Self::forbid_all(ATTR_CLASS_LETHAL_TRIFECTA_MASK);

    /// Returns an inert disabled attribute clause (`watch_mask = 0`, never matches).
    #[inline(always)]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            watch_mask: 0,
            bad_pattern: 0,
        }
    }

    /// Constructs a raw attribute TCAM clause, masking `bad_pattern` to `watch_mask`.
    #[inline(always)]
    #[must_use]
    pub const fn new_masked(watch_mask: u8, bad_pattern: u8) -> Self {
        Self {
            watch_mask,
            bad_pattern: bad_pattern & watch_mask,
        }
    }

    /// Constructs a $k$-way forbidden attribute conjunction clause.
    #[inline(always)]
    #[must_use]
    pub const fn forbid_all(attr_mask: u8) -> Self {
        Self {
            watch_mask: attr_mask,
            bad_pattern: attr_mask,
        }
    }

    /// Constructs an OR-prerequisite attribute clause that fires when all bits in `trigger_attrs`
    /// are active while none of the bits in `required_any_attrs` are active.
    #[inline(always)]
    #[must_use]
    pub const fn require_any_of(trigger_attrs: u8, required_any_attrs: u8) -> Self {
        let pure_req = required_any_attrs & !trigger_attrs;
        if trigger_attrs == 0 || pure_req == 0 {
            return Self::disabled();
        }
        Self {
            watch_mask: trigger_attrs | pure_req,
            bad_pattern: trigger_attrs,
        }
    }

    /// Constructs a minimum-guarantee attribute clause that fires when none of `guard_attrs` are
    /// active across the selected wiring.
    #[inline(always)]
    #[must_use]
    pub const fn require_minimum_any(guard_attrs: u8) -> Self {
        Self {
            watch_mask: guard_attrs,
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

    /// Evaluates this clause against a collapsed 8-bit `active_attrs` mask branchlessly.
    #[inline(always)]
    #[must_use]
    pub const fn matches(self, active_attrs: u8) -> bool {
        (self.watch_mask != 0) & ((active_attrs & self.watch_mask) == self.bad_pattern)
    }
}

// ===================================================================
// 4. Branchless Batch Policy Evaluation (`0 alloc`, `0` Branches)
// ===================================================================

/// Portable 8-byte (`#[repr(C)]`, zero implicit padding) outcome packet returned by
/// [`eval_combined_policy`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PolicyEvalReport {
    /// Bitmask of violated slot-level clauses (`bit k = 1` iff `slot_clauses[k]` fired, `offset 0..2`).
    pub slot_violation_mask: u16,
    /// Union of active slots participating in violated slot clauses (`offset 2..4`).
    pub violated_slot_union: u16,
    /// Bitmask of violated attribute-class clauses (`bit k = 1` iff `attr_clauses[k]` fired, `offset 4`).
    pub attr_violation_mask: u8,
    /// Collapsed active [`SlotAttrClass`] union observed across `wiring` (`offset 5`).
    pub active_attr_mask: u8,
    /// Total number of fired clauses (`0..=24`, `offset 6`).
    pub violation_count: u8,
    /// `1` if any slot or attribute policy clause fired (`vetoed`), `0` otherwise (`offset 7`).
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

/// Branchlessly collapses the [`SlotAttrClass`] bits of all slots active in `wiring` (`bit i == 1`)
/// into a single 8-bit active attribute union (`0 alloc`, `0` data-dependent branches).
#[inline(always)]
#[must_use]
pub const fn collapse_active_attr_mask(
    wiring: u16,
    slot_attrs: &[SlotAttrClass; MAX_COMPOSITE_SPACES],
) -> SlotAttrClass {
    let mut active = 0u8;
    let mut i = 0usize;
    while i < MAX_COMPOSITE_SPACES {
        let bit = ((wiring >> i) & 1) as u8;
        let lane_mask = 0u8.wrapping_sub(bit);
        active |= slot_attrs[i].raw() & lane_mask;
        i += 1;
    }
    SlotAttrClass::new(active)
}

/// Branchlessly evaluates all `16` slot-level [`PolicyClause`] entries against `wiring`,
/// returning `(slot_violation_mask, violated_slot_union)`.
#[inline(always)]
#[must_use]
pub const fn eval_slot_policy_clauses(
    wiring: u16,
    clauses: &[PolicyClause; MAX_SLOT_POLICY_CLAUSES],
) -> (u16, u16) {
    let mut violation_mask = 0u16;
    let mut slot_union = 0u16;
    let mut i = 0usize;
    while i < MAX_SLOT_POLICY_CLAUSES {
        let hit = clauses[i].matches(wiring) as u16;
        violation_mask |= hit << i;
        let hit_all = 0u16.wrapping_sub(hit);
        slot_union |= (clauses[i].watch_mask & wiring) & hit_all;
        i += 1;
    }
    (violation_mask, slot_union)
}

/// Branchlessly evaluates all `8` attribute-class [`AttrPolicyClause`] entries against
/// `active_attrs`, returning an 8-bit violation mask (`bit k == 1` iff `clauses[k]` fired).
#[inline(always)]
#[must_use]
pub const fn eval_attr_policy_clauses(
    active_attrs: SlotAttrClass,
    clauses: &[AttrPolicyClause; MAX_ATTR_POLICY_CLAUSES],
) -> u8 {
    let raw = active_attrs.raw();
    let mut violation_mask = 0u8;
    let mut i = 0usize;
    while i < MAX_ATTR_POLICY_CLAUSES {
        let hit = clauses[i].matches(raw) as u8;
        violation_mask |= hit << i;
        i += 1;
    }
    violation_mask
}

/// Atomically and branchlessly evaluates both slot-level (`16` [`PolicyClause`]) and collapsed
/// attribute-class (`8` [`AttrPolicyClause`]) policy tables over a candidate 16-slot `wiring`.
#[inline(always)]
#[must_use]
pub const fn eval_combined_policy(
    wiring: u16,
    slot_attrs: &[SlotAttrClass; MAX_COMPOSITE_SPACES],
    slot_clauses: &[PolicyClause; MAX_SLOT_POLICY_CLAUSES],
    attr_clauses: &[AttrPolicyClause; MAX_ATTR_POLICY_CLAUSES],
) -> PolicyEvalReport {
    let active_attrs = collapse_active_attr_mask(wiring, slot_attrs);
    let (slot_violation_mask, violated_slot_union) = eval_slot_policy_clauses(wiring, slot_clauses);
    let attr_violation_mask = eval_attr_policy_clauses(active_attrs, attr_clauses);
    let violation_count =
        (slot_violation_mask.count_ones() + attr_violation_mask.count_ones()) as u8;
    let vetoed = ((slot_violation_mask != 0) | (attr_violation_mask != 0)) as u8;

    PolicyEvalReport {
        slot_violation_mask,
        violated_slot_union,
        attr_violation_mask,
        active_attr_mask: active_attrs.raw(),
        violation_count,
        vetoed,
    }
}

const _: () = {
    assert!(size_of::<DriverCaps>() == 1);
    assert!(align_of::<DriverCaps>() == 1);
    assert!(size_of::<SlotAttrClass>() == 1);
    assert!(align_of::<SlotAttrClass>() == 1);
    assert!(size_of::<PolicyClause>() == 4);
    assert!(align_of::<PolicyClause>() == 2);
    assert!(offset_of!(PolicyClause, watch_mask) == 0);
    assert!(offset_of!(PolicyClause, bad_pattern) == 2);
    assert!(size_of::<AttrPolicyClause>() == 2);
    assert!(align_of::<AttrPolicyClause>() == 1);
    assert!(offset_of!(AttrPolicyClause, watch_mask) == 0);
    assert!(offset_of!(AttrPolicyClause, bad_pattern) == 1);
    assert!(size_of::<PolicyEvalReport>() == 8);
    assert!(align_of::<PolicyEvalReport>() == 2);
    assert!(offset_of!(PolicyEvalReport, slot_violation_mask) == 0);
    assert!(offset_of!(PolicyEvalReport, violated_slot_union) == 2);
    assert!(offset_of!(PolicyEvalReport, attr_violation_mask) == 4);
    assert!(offset_of!(PolicyEvalReport, active_attr_mask) == 5);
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
    fn test_slot_policy_clause_four_idioms_and_inert_ignore() {
        // (0) Disabled clause never matches even for 0x0000 or 0xFFFF.
        let inert = PolicyClause::disabled();
        assert!(!inert.is_enabled());
        assert!(inert.is_valid());
        assert!(!inert.matches(0x0000));
        assert!(!inert.matches(0xFFFF));

        // (1) 2-way toxic pair: slots 1 & 3 cannot both be active.
        let toxic_pair = PolicyClause::forbid_all((1 << 1) | (1 << 3));
        assert!(toxic_pair.is_valid());
        assert!(!toxic_pair.matches(1 << 1));
        assert!(!toxic_pair.matches(1 << 3));
        assert!(toxic_pair.matches((1 << 1) | (1 << 3)));
        assert!(toxic_pair.matches((1 << 1) | (1 << 3) | (1 << 7)));

        // (2) 3-way lethal trifecta: slots 0, 2, 4 all active -> veto; any 2 of 3 -> pass.
        let trifecta = PolicyClause::forbid_all((1 << 0) | (1 << 2) | (1 << 4));
        assert!(!trifecta.matches((1 << 0) | (1 << 2)));
        assert!(!trifecta.matches((1 << 0) | (1 << 4)));
        assert!(!trifecta.matches((1 << 2) | (1 << 4)));
        assert!(trifecta.matches((1 << 0) | (1 << 2) | (1 << 4)));

        // (3) OR-require: slot 5 (destructive) requires at least one of slot 6 (approval) or 7 (sandbox).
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

        // (4) Minimum guard floor: at least one of slots 14 or 15 must remain active.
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
    fn test_attr_policy_combinatorial_lethal_trifecta_and_combined_eval() {
        // 4 SECRET slots (0..4), 3 UNTRUSTED_IN slots (4..7), 2 EGRESS_SINK slots (7..9)
        // -> 4 * 3 * 2 = 24 combinations, all guarded by ONE 2-byte `AttrPolicyClause::LETHAL_TRIFECTA`.
        let mut attrs = [SlotAttrClass::NONE; MAX_COMPOSITE_SPACES];
        for slot in &mut attrs[0..4] {
            *slot = SlotAttrClass::new(ATTR_CLASS_SECRET | ATTR_CLASS_LOCAL_ONLY);
        }
        for slot in &mut attrs[4..7] {
            *slot = SlotAttrClass::new(ATTR_CLASS_UNTRUSTED_IN);
        }
        for slot in &mut attrs[7..9] {
            *slot = SlotAttrClass::new(ATTR_CLASS_EGRESS_SINK);
        }
        attrs[10] = SlotAttrClass::new(ATTR_CLASS_DESTRUCTIVE);
        attrs[11] = SlotAttrClass::new(ATTR_CLASS_APPROVAL_GATE);
        attrs[12] = SlotAttrClass::new(ATTR_CLASS_SANDBOX_ISOLATED);
        attrs[15] = SlotAttrClass::new(ATTR_CLASS_PINNED_GUARD);

        let mut slot_clauses = [PolicyClause::disabled(); MAX_SLOT_POLICY_CLAUSES];
        slot_clauses[0] = PolicyClause::forbid_all((1 << 0) | (1 << 10));

        let mut attr_clauses = [AttrPolicyClause::disabled(); MAX_ATTR_POLICY_CLAUSES];
        attr_clauses[0] = AttrPolicyClause::LETHAL_TRIFECTA;
        attr_clauses[1] = AttrPolicyClause::require_any_of(
            ATTR_CLASS_DESTRUCTIVE,
            ATTR_CLASS_APPROVAL_GATE | ATTR_CLASS_SANDBOX_ISOLATED,
        );
        attr_clauses[2] = AttrPolicyClause::require_minimum_any(ATTR_CLASS_PINNED_GUARD);

        // Local secret + untrusted input + pinned guard (no egress) -> PASSES cleanly!
        let local_rag_wiring = (1 << 0) | (1 << 4) | (1 << 15);
        let ok_rep = eval_combined_policy(local_rag_wiring, &attrs, &slot_clauses, &attr_clauses);
        assert!(!ok_rep.is_vetoed());
        assert_eq!(ok_rep.violation_count, 0);
        assert_eq!(
            ok_rep.active_attr_mask,
            ATTR_CLASS_SECRET
                | ATTR_CLASS_LOCAL_ONLY
                | ATTR_CLASS_UNTRUSTED_IN
                | ATTR_CLASS_PINNED_GUARD
        );

        // Exhaustively verify all 4 * 3 * 2 = 24 Lethal Trifecta combinations are vetoed by clause 0.
        for s in 0..4usize {
            for u in 4..7usize {
                for e in 7..9usize {
                    let wiring = (1u16 << s) | (1u16 << u) | (1u16 << e) | (1u16 << 15);
                    let rep = eval_combined_policy(wiring, &attrs, &slot_clauses, &attr_clauses);
                    assert!(rep.is_vetoed());
                    assert_eq!(rep.attr_violation_mask, 1 << 0);
                    assert_eq!(rep.slot_violation_mask, 0);
                    assert_eq!(rep.violation_count, 1);
                }
            }
        }

        // Destructive without approval/sandbox AND without pinned guard AND paired with slot 0 ->
        // triggers slot clause 0 + attr clause 1 + attr clause 2 simultaneously (count = 3).
        let multi_bad = (1 << 0) | (1 << 10);
        let bad_rep = eval_combined_policy(multi_bad, &attrs, &slot_clauses, &attr_clauses);
        assert!(bad_rep.is_vetoed());
        assert_eq!(bad_rep.slot_violation_mask, 1 << 0);
        assert_eq!(bad_rep.violated_slot_union, multi_bad);
        assert_eq!(bad_rep.attr_violation_mask, (1 << 1) | (1 << 2));
        assert_eq!(bad_rep.violation_count, 3);

        // Adding sandbox (slot 12) + pinned guard (slot 15) clears attr clauses 1 & 2, leaving only
        // slot 10 without slot 0 -> fully permitted!
        let safe_destructive = (1 << 10) | (1 << 12) | (1 << 15);
        let safe_rep = eval_combined_policy(safe_destructive, &attrs, &slot_clauses, &attr_clauses);
        assert!(!safe_rep.is_vetoed());
        assert_eq!(safe_rep.violation_count, 0);
    }
}
