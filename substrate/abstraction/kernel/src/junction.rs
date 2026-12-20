// name: substrate/abstraction/kernel/src/junction.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Verified dynamic junction resolution ([`ChannelFace`], [`JunctionLink`], [`JunctionPolicy`])
//! unifying confirmed physical port observations under one overlap rule (`>= MIN_OVERLAP_BITS`).
//!
//! # Compile-Time Capability Soundness
//!
//! [`JunctionLink<VerifiedLink>`] is strictly affine (neither `Copy` nor `Clone`), and its
//! constructors are crate-private so downstream crates can obtain
//! [`liminika_liminal::Action`] and [`liminika_liminal::Commit`] [`liminika_liminal::Clearance`]
//! witnesses exclusively through [`crate::step_kernel`] / [`crate::step_kernel_validated`].
//!
//! 1. Downstream crates cannot implement [`JunctionMode`] (`E0277`):
//!
//! ```compile_fail,E0277
//! use liminika_kernel::junction::JunctionMode;
//! struct RogueMode;
//! impl JunctionMode for RogueMode {}
//! ```
//!
//! 2. Downstream crates cannot call `match_verified` to forge a [`JunctionLink`] outside
//! [`crate::step_kernel`] (`E0603`):
//!
//! ```compile_fail,E0603
//! use liminika_kernel::junction::match_verified;
//! let _ = match_verified;
//! ```
//!
//! 3. [`JunctionLink<VerifiedLink>`] is non-`Copy` and non-`Clone` (`E0277`):
//!
//! ```compile_fail,E0277
//! use liminika_kernel::junction::{JunctionLink, VerifiedLink};
//! fn require_copy<T: Copy>() {}
//! fn deny_copy() {
//!     require_copy::<JunctionLink<VerifiedLink>>();
//! }
//! ```
//!
//! 4. Minting a clearance consumes [`JunctionLink<VerifiedLink>`] by value (`E0382`):
//!
//! ```compile_fail,E0382
//! use liminika_kernel::junction::{JunctionLink, JunctionPolicy, VerifiedLink};
//! fn deny_double_mint(link: JunctionLink<VerifiedLink>, policy: &JunctionPolicy) {
//!     let _ = link.mint_action_clearance(policy);
//!     let _ = link.mint_commit_clearance(policy);
//! }
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::marker::PhantomData;
use core::mem::size_of;

use liminika_liminal::{
    Action, Clearance, Commit, LogicalEpoch, MAX_PORTS, MAX_TAG_CLAUSES, POLICY_TAG_EGRESS_SINK,
    POLICY_TAG_KNOWN_MASK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_UNTRUSTED_IN, PolicyEvalReport,
    PolicyTag, Q7_MAX, RESTRICT_EPHEMERAL, RESTRICT_KNOWN_MASK, RESTRICT_LOCAL_ONLY,
    RESTRICT_UPWARD_TAINT_MASK, TEMPORAL_KIND_TEMPORAL, TEMPORAL_KIND_TIMELESS, TagClause,
    TemporalKind, TensionKind, eval_tag_clauses, propagate_upward, restrict_blocks_egress,
};

use crate::invariants::{
    CHANNEL_BIT_CONFLICT, CHANNEL_BIT_EXTERIOR, CHANNEL_MASK_SPEC_RESERVED_LEN,
    JUNCTION_MATCH_FLAG_TIMELESS_LEFT, JUNCTION_MATCH_FLAG_TIMELESS_RIGHT, MAX_JUNCTIONS,
    MIN_OVERLAP_BITS, POD_SIZE_CHANNEL_FACE_RAW, POD_SIZE_CHANNEL_MASK_SPEC,
    POD_SIZE_JUNCTION_MATCH_INFO, POD_SIZE_JUNCTION_POLICY,
};
use crate::lane_select::ActiveClauseMasks;
use crate::topology::SpaceTopology;

mod sealed {
    pub trait Sealed {}
}

#[inline(always)]
const fn clamp_energy_q7(energy_q7: u8) -> u8 {
    if energy_q7 > Q7_MAX {
        Q7_MAX
    } else {
        energy_q7
    }
}

#[inline(always)]
const fn has_egress_conflict(info: JunctionMatchInfo) -> bool {
    (restrict_blocks_egress(info.combined_restrict)
        || info.combined_tags.has_any(POLICY_TAG_LOCAL_ONLY))
        && info.combined_tags.has_any(POLICY_TAG_EGRESS_SINK)
}

// ===================================================================
// 1. Channel Shape & Descriptor (`0 alloc`, `0 float`)
// ===================================================================

/// Compact 8-byte (`#[repr(C)]`, zero implicit padding) bitmask geometry of a local [`ChannelFace`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ChannelMaskSpec {
    /// Active 16-bit local contact channel bitmask.
    pub channel_mask: u16,
    /// Optional subset of `channel_mask` strictly required on a matching partner.
    pub required_mask: u16,
    /// Minimum overlapping bit count required (`>= MIN_OVERLAP_BITS`).
    pub min_overlap_bits: u8,
    /// Explicit zero-initialized alignment padding.
    pub reserved: [u8; CHANNEL_MASK_SPEC_RESERVED_LEN],
}

impl ChannelMaskSpec {
    /// Constructs a validated [`ChannelMaskSpec`], returning `None` if `channel_mask == 0`,
    /// `required_mask` lies outside `channel_mask`, or `min_overlap_bits < MIN_OVERLAP_BITS`.
    #[inline(always)]
    #[must_use]
    pub const fn new(channel_mask: u16, required_mask: u16, min_overlap_bits: u8) -> Option<Self> {
        if channel_mask == 0
            || (required_mask & !channel_mask) != 0
            || min_overlap_bits < MIN_OVERLAP_BITS
            || (channel_mask.count_ones() as u8) < min_overlap_bits
        {
            return None;
        }
        Some(Self {
            channel_mask,
            required_mask,
            min_overlap_bits,
            reserved: [0; CHANNEL_MASK_SPEC_RESERVED_LEN],
        })
    }

    /// Returns `true` iff this [`ChannelMaskSpec`] satisfies non-empty mask, subset, minimum
    /// overlap, and zero-reserved invariants.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        let mut i = 0usize;
        while i < CHANNEL_MASK_SPEC_RESERVED_LEN {
            if self.reserved[i] != 0 {
                return false;
            }
            i += 1;
        }
        self.channel_mask != 0
            && (self.required_mask & !self.channel_mask) == 0
            && self.min_overlap_bits >= MIN_OVERLAP_BITS
            && (self.channel_mask.count_ones() as u8) >= self.min_overlap_bits
    }

    /// Evaluates symmetric overlap between `self` and `other`, returning `Some(overlap_mask)` when
    /// both required masks are satisfied and `popcnt(overlap) >= max(min_overlap_bits)`.
    #[inline(always)]
    #[must_use]
    pub const fn overlap(self, other: Self) -> Option<u16> {
        let shared = self.channel_mask & other.channel_mask;
        if (shared & self.required_mask) != self.required_mask
            || (shared & other.required_mask) != other.required_mask
        {
            return None;
        }
        let need = if self.min_overlap_bits > other.min_overlap_bits {
            self.min_overlap_bits
        } else {
            other.min_overlap_bits
        };
        let floor = if need < MIN_OVERLAP_BITS {
            MIN_OVERLAP_BITS
        } else {
            need
        };
        if (shared.count_ones() as u8) >= floor {
            Some(shared)
        } else {
            None
        }
    }
}

/// Compact 20-byte (`#[repr(C)]`, zero implicit padding) channel descriptor stored in
/// stack-allocated [`ChannelPool`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ChannelFaceRaw {
    /// Source port identifier.
    pub channel_id: u16,
    /// Occupancy flag (`0 = empty`, `1 = active`).
    pub active: u8,
    /// Explicit zero-initialized reserved byte.
    pub reserved: u8,
    /// Local 16-channel bitmask geometry.
    pub shape: ChannelMaskSpec,
    /// Effective 8-bit [`PolicyTag`] carried by this descriptor.
    pub policy_tag: PolicyTag,
    /// Upward-taintable restriction mask (`RESTRICT_UPWARD_TAINT_MASK`).
    pub restrict_mask: u8,
    /// Signal energy in Q0.7 (`1..=127`).
    pub energy_q7: u8,
    /// Orthogonal temporal kind (`0 = Temporal`, `1 = Timeless`, offset `15`).
    pub temporal_kind: u8,
    /// 4x8-bit locality signature of the originating observation.
    pub source_sig: u32,
}

impl ChannelFaceRaw {
    /// Returns an empty inert channel slot (`active = 0`).
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            channel_id: 0,
            active: 0,
            reserved: 0,
            shape: ChannelMaskSpec {
                channel_mask: 0,
                required_mask: 0,
                min_overlap_bits: 0,
                reserved: [0; CHANNEL_MASK_SPEC_RESERVED_LEN],
            },
            policy_tag: PolicyTag::NONE,
            restrict_mask: 0,
            energy_q7: 0,
            temporal_kind: TEMPORAL_KIND_TEMPORAL,
            source_sig: 0,
        }
    }

    /// Returns `true` iff this raw descriptor satisfies active, shape, energy, restriction, and
    /// temporal-kind invariants fail-closed.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.active == 1
            && self.reserved == 0
            && self.shape.is_valid()
            && (self.policy_tag.raw() & !POLICY_TAG_KNOWN_MASK) == 0
            && (self.restrict_mask & !RESTRICT_UPWARD_TAINT_MASK) == 0
            && self.energy_q7 > 0
            && self.energy_q7 <= Q7_MAX
            && TemporalKind::from_code(self.temporal_kind).is_some()
    }
}

/// Validated zero-overhead channel descriptor (`#[repr(transparent)]` over [`ChannelFaceRaw`]).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChannelFace {
    raw: ChannelFaceRaw,
}

impl ChannelFace {
    /// Borrows the underlying raw descriptor immutably.
    #[inline(always)]
    #[must_use]
    pub const fn raw(&self) -> &ChannelFaceRaw {
        &self.raw
    }

    /// Consumes `self` into a [`ChannelFaceRaw`] for stack pooling.
    #[inline(always)]
    #[must_use]
    pub const fn into_raw(self) -> ChannelFaceRaw {
        self.raw
    }

    /// Constructs a validated [`ChannelFace`] with default [`TemporalKind::Temporal`]
    /// (`1 <= energy_q7 <= Q7_MAX`).
    #[inline(always)]
    #[must_use]
    pub const fn new(
        channel_id: u16,
        shape: ChannelMaskSpec,
        policy_tag: PolicyTag,
        restrict_mask: u8,
        energy_q7: u8,
        source_sig: u32,
    ) -> Option<Self> {
        Self::with_kind(
            channel_id,
            shape,
            policy_tag,
            restrict_mask,
            energy_q7,
            TemporalKind::Temporal,
            source_sig,
        )
    }

    /// Constructs a validated [`ChannelFace`] with an explicit orthogonal [`TemporalKind`]
    /// (`1 <= energy_q7 <= Q7_MAX`, valid [`ChannelMaskSpec`], known upward-taint restriction bits).
    #[inline(always)]
    #[must_use]
    pub const fn with_kind(
        channel_id: u16,
        shape: ChannelMaskSpec,
        policy_tag: PolicyTag,
        restrict_mask: u8,
        energy_q7: u8,
        temporal_kind: TemporalKind,
        source_sig: u32,
    ) -> Option<Self> {
        if !shape.is_valid()
            || energy_q7 == 0
            || energy_q7 > Q7_MAX
            || (policy_tag.raw() & !POLICY_TAG_KNOWN_MASK) != 0
            || (restrict_mask & !RESTRICT_KNOWN_MASK) != 0
        {
            return None;
        }
        let local_res = if policy_tag.has_any(POLICY_TAG_LOCAL_ONLY) {
            RESTRICT_LOCAL_ONLY
        } else {
            0
        };
        let upward_restrict = (restrict_mask | local_res) & RESTRICT_UPWARD_TAINT_MASK;
        Some(Self {
            raw: ChannelFaceRaw {
                channel_id,
                active: 1,
                reserved: 0,
                shape,
                policy_tag,
                restrict_mask: upward_restrict,
                energy_q7,
                temporal_kind: temporal_kind.code(),
                source_sig,
            },
        })
    }
}

// ===================================================================
// 2. Coupling Mode & Type-Level Clearance Gates
// ===================================================================

/// Coupling mode marker: verified physical observation link (`ActionAuthorized + CommitAuthorized`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VerifiedLink {
    _private: (),
}

impl sealed::Sealed for VerifiedLink {}

/// Sealed trait classifying junction coupling modes.
pub trait JunctionMode: sealed::Sealed {}
impl JunctionMode for VerifiedLink {}

/// Sealed marker trait authorizing external [`Action`] clearance (ONLY [`VerifiedLink`]).
pub trait ActionAuthorized: JunctionMode {}
impl ActionAuthorized for VerifiedLink {}

/// Sealed marker trait authorizing persistent [`Commit`] clearance (ONLY [`VerifiedLink`]).
pub trait CommitAuthorized: JunctionMode {}
impl CommitAuthorized for VerifiedLink {}

/// Minimal TCAM junction policy (no empirical cutoff thresholds).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct JunctionPolicy {
    /// Stage-2 tag-level policy clauses enforced on every junction pair union.
    pub tag_clauses: [TagClause; MAX_TAG_CLAUSES],
}

impl JunctionPolicy {
    /// Returns a [`JunctionPolicy`] armed with [`TagClause::TAINTED_EGRESS_TRIAD`] in slot `0`.
    #[inline(always)]
    #[must_use]
    pub const fn with_egress_triad() -> Self {
        let mut clauses = [TagClause::disabled(); MAX_TAG_CLAUSES];
        clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
        Self {
            tag_clauses: clauses,
        }
    }

    /// Evaluates tag clauses over `combined_tags`, returning an unforgeable [`PolicyEvalReport`].
    #[inline(always)]
    #[must_use]
    pub const fn eval(&self, combined_tags: PolicyTag) -> PolicyEvalReport {
        eval_tag_clauses(combined_tags, &self.tag_clauses)
    }

    /// Evaluates tag clauses over the combined tag union of two descriptors.
    #[inline(always)]
    #[must_use]
    pub const fn is_vetoed(&self, combined_tags: PolicyTag) -> bool {
        self.eval(combined_tags).is_vetoed()
    }
}

/// Compact 16-byte (`#[repr(C)]`, zero implicit padding) match metadata carried by [`JunctionLink`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct JunctionMatchInfo {
    /// Channel identifier of the left descriptor.
    pub left_channel: u16,
    /// Channel identifier of the right descriptor.
    pub right_channel: u16,
    /// Overlapping 16-bit channel mask (`popcnt >= MIN_OVERLAP_BITS`).
    pub overlap_mask: u16,
    /// Combined effective [`PolicyTag`] union of both descriptors.
    pub combined_tags: PolicyTag,
    /// Combined upward-taintable restriction bits of both descriptors.
    pub combined_restrict: u8,
    /// Number of overlapping channel bits.
    pub overlap_bits: u8,
    /// Minimum Q0.7 energy across the coupled pair (`1..=127`).
    pub link_energy_q7: u8,
    /// Explicit zero-initialized reserved byte (offset `10`).
    pub reserved: u8,
    /// Bitwise OR of `JUNCTION_MATCH_FLAG_*` temporal-kind indicators (offset `11`).
    pub match_flags: u8,
    /// Bitwise intersection of both descriptors' locality signatures.
    pub shared_sig: u32,
}

impl JunctionMatchInfo {
    /// Returns an all-zero inert [`JunctionMatchInfo`].
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            left_channel: 0,
            right_channel: 0,
            overlap_mask: 0,
            combined_tags: PolicyTag::NONE,
            combined_restrict: 0,
            overlap_bits: 0,
            link_energy_q7: 0,
            reserved: 0,
            match_flags: 0,
            shared_sig: 0,
        }
    }
}

/// Single-pass `(Action, Commit)` clearance pair minted inside [`resolve_junctions_in_step`].
type StepClearancePair = (
    Option<Clearance<Action, JunctionMatchInfo>>,
    Option<Clearance<Commit, JunctionMatchInfo>>,
);

/// Affine mode-typed dynamic junction link (`#[repr(transparent)]` over [`JunctionMatchInfo`]).
///
/// Intentionally non-`Copy` and non-`Clone` so a verified pair cannot be duplicated to mint
/// multiple clearances.
#[repr(transparent)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct JunctionLink<M: JunctionMode> {
    info: JunctionMatchInfo,
    _mode: PhantomData<M>,
}

impl<M: JunctionMode> JunctionLink<M> {
    #[inline(always)]
    #[must_use]
    const fn from_info(info: JunctionMatchInfo) -> Self {
        Self {
            info,
            _mode: PhantomData,
        }
    }

    /// Returns the immutable match descriptor.
    #[inline(always)]
    #[must_use]
    pub const fn info(&self) -> &JunctionMatchInfo {
        &self.info
    }
}

impl JunctionLink<VerifiedLink> {
    #[inline(always)]
    fn mint_action_with_report(
        self,
        report: &PolicyEvalReport,
        epoch: Option<LogicalEpoch>,
    ) -> Option<Clearance<Action, JunctionMatchInfo>> {
        let gate_open = report.active_tag_mask() == self.info.combined_tags.raw()
            && !has_egress_conflict(self.info);
        match epoch {
            Some(ep) => Clearance::<Action, _>::mint_verified_at(report, gate_open, ep, self.info),
            None => Clearance::<Action, _>::mint_verified(report, gate_open, self.info),
        }
    }

    #[inline(always)]
    fn mint_commit_with_report(
        self,
        report: &PolicyEvalReport,
        epoch: Option<LogicalEpoch>,
    ) -> Option<Clearance<Commit, JunctionMatchInfo>> {
        let gate_open = report.active_tag_mask() == self.info.combined_tags.raw()
            && !self.info.combined_tags.has_any(POLICY_TAG_UNTRUSTED_IN)
            && (self.info.combined_restrict & RESTRICT_EPHEMERAL) == 0
            && !has_egress_conflict(self.info);
        match epoch {
            Some(ep) => Clearance::<Commit, _>::mint_verified_at(report, gate_open, ep, self.info),
            None => Clearance::<Commit, _>::mint_verified(report, gate_open, self.info),
        }
    }

    #[inline(always)]
    fn mint_step_clearances(
        self,
        report: &PolicyEvalReport,
        epoch: LogicalEpoch,
        allow_commit: bool,
    ) -> StepClearancePair {
        let info = self.info;
        let base_ok =
            report.active_tag_mask() == info.combined_tags.raw() && !has_egress_conflict(info);
        let action = Clearance::<Action, _>::mint_verified_at(report, base_ok, epoch, info);
        let commit_ok = allow_commit
            && base_ok
            && !info.combined_tags.has_any(POLICY_TAG_UNTRUSTED_IN)
            && (info.combined_restrict & RESTRICT_EPHEMERAL) == 0;
        let commit = if commit_ok {
            Clearance::<Commit, _>::mint_verified_at(report, true, epoch, info)
        } else {
            None
        };
        (action, commit)
    }

    /// Consumes this affine link and grants ephemeral [`Clearance<Action, JunctionMatchInfo>`]
    /// after evaluating `policy` into a [`PolicyEvalReport`] witness and verifying confinement.
    #[inline]
    #[must_use]
    pub fn mint_action_clearance(
        self,
        policy: &JunctionPolicy,
    ) -> Option<Clearance<Action, JunctionMatchInfo>> {
        let report = policy.eval(self.info.combined_tags);
        self.mint_action_with_report(&report, None)
    }

    /// Consumes this affine link and grants epoch-bound [`Clearance<Action, JunctionMatchInfo>`]
    /// locked to `epoch` so the witness cannot be replayed against another turn's decision.
    #[inline]
    #[must_use]
    pub fn mint_action_clearance_at(
        self,
        policy: &JunctionPolicy,
        epoch: LogicalEpoch,
    ) -> Option<Clearance<Action, JunctionMatchInfo>> {
        let report = policy.eval(self.info.combined_tags);
        self.mint_action_with_report(&report, Some(epoch))
    }

    /// Consumes this affine link and grants persistent [`Clearance<Commit, JunctionMatchInfo>`]
    /// ONLY when `policy` clears `combined_tags`, `UNTRUSTED_IN` and `EPHEMERAL` are absent, and
    /// no egress conflict exists.
    #[inline]
    #[must_use]
    pub fn mint_commit_clearance(
        self,
        policy: &JunctionPolicy,
    ) -> Option<Clearance<Commit, JunctionMatchInfo>> {
        let report = policy.eval(self.info.combined_tags);
        self.mint_commit_with_report(&report, None)
    }

    /// Consumes this affine link and grants epoch-bound persistent
    /// [`Clearance<Commit, JunctionMatchInfo>`] locked to `epoch`.
    #[inline]
    #[must_use]
    pub fn mint_commit_clearance_at(
        self,
        policy: &JunctionPolicy,
        epoch: LogicalEpoch,
    ) -> Option<Clearance<Commit, JunctionMatchInfo>> {
        let report = policy.eval(self.info.combined_tags);
        self.mint_commit_with_report(&report, Some(epoch))
    }
}

#[inline(always)]
const fn build_match_info(
    a: &ChannelFaceRaw,
    b: &ChannelFaceRaw,
    overlap_mask: u16,
    combined_tags: PolicyTag,
) -> JunctionMatchInfo {
    let combined_restrict = propagate_upward(a.restrict_mask, b.restrict_mask);
    let link_energy_q7 = if a.energy_q7 < b.energy_q7 {
        a.energy_q7
    } else {
        b.energy_q7
    };
    let a_timeless = a.temporal_kind == TEMPORAL_KIND_TIMELESS;
    let b_timeless = b.temporal_kind == TEMPORAL_KIND_TIMELESS;
    let mut match_flags = 0u8;
    if a_timeless {
        match_flags |= JUNCTION_MATCH_FLAG_TIMELESS_LEFT;
    }
    if b_timeless {
        match_flags |= JUNCTION_MATCH_FLAG_TIMELESS_RIGHT;
    }
    JunctionMatchInfo {
        left_channel: a.channel_id,
        right_channel: b.channel_id,
        overlap_mask,
        combined_tags,
        combined_restrict,
        overlap_bits: overlap_mask.count_ones() as u8,
        link_energy_q7,
        reserved: 0,
        match_flags,
        shared_sig: a.source_sig & b.source_sig,
    }
}

#[cfg(test)]
#[inline(always)]
const fn match_raw_pair(
    a: &ChannelFaceRaw,
    b: &ChannelFaceRaw,
    policy: &JunctionPolicy,
) -> Option<JunctionMatchInfo> {
    if a.channel_id == b.channel_id || a.energy_q7 == 0 || b.energy_q7 == 0 {
        return None;
    }
    let Some(overlap_mask) = a.shape.overlap(b.shape) else {
        return None;
    };
    let combined_tags = a.policy_tag.union(b.policy_tag);
    if policy.is_vetoed(combined_tags) {
        return None;
    }
    Some(build_match_info(a, b, overlap_mask, combined_tags))
}

/// Crate-private verified pair evaluator; external callers must traverse [`crate::step_kernel`].
#[inline]
#[must_use]
#[cfg(test)]
pub(crate) const fn match_verified(
    a: &ChannelFace,
    b: &ChannelFace,
    policy: &JunctionPolicy,
) -> Option<JunctionLink<VerifiedLink>> {
    match match_raw_pair(&a.raw, &b.raw, policy) {
        Some(info) => Some(JunctionLink::from_info(info)),
        None => None,
    }
}

// ===================================================================
// 3. Stack-Allocated Ephemeral Channel Pool & Single-Pass Resolution
// ===================================================================

/// Fixed-capacity stack pool of ephemeral [`ChannelFaceRaw`] descriptors (`0 alloc`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelPool {
    /// Stored raw descriptors (`0..len` are populated).
    pub entries: [ChannelFaceRaw; MAX_JUNCTIONS],
    /// Number of populated entries (`0..=MAX_JUNCTIONS`).
    pub len: u8,
}

impl ChannelPool {
    /// Returns an empty stack [`ChannelPool`].
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            entries: [ChannelFaceRaw::empty(); MAX_JUNCTIONS],
            len: 0,
        }
    }

    /// Appends one validated [`ChannelFaceRaw`] if capacity permits, returning `true` on success.
    #[inline(always)]
    #[must_use]
    pub const fn push(&mut self, face: ChannelFaceRaw) -> bool {
        let idx = self.len as usize;
        if idx >= MAX_JUNCTIONS || !face.is_valid() {
            return false;
        }
        self.entries[idx] = face;
        self.len += 1;
        true
    }
}

/// Non-veto boundary tension summary emitted orthogonal to policy/egress vetoes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CrossKindTension {
    /// Dominant non-veto tension category (`TensionKind::None` when aligned).
    pub kind: TensionKind,
    /// Peak tension magnitude in Q0.7 (`0..=127`).
    pub magnitude_q7: u8,
    /// Bitmask of physical ports participating in the detected tension.
    pub port_mask: u16,
}

impl CrossKindTension {
    /// Returns an inert zero-tension descriptor.
    #[inline(always)]
    #[must_use]
    pub const fn none() -> Self {
        Self {
            kind: TensionKind::None,
            magnitude_q7: 0,
            port_mask: 0,
        }
    }

    /// Returns `true` when any non-veto tension category is active.
    #[inline(always)]
    #[must_use]
    pub const fn is_active(self) -> bool {
        self.kind.is_active()
    }
}

#[inline(always)]
const fn channel_port_bit(channel_id: u16) -> u16 {
    if (channel_id as usize) < MAX_PORTS {
        1u16 << channel_id
    } else {
        0
    }
}

#[inline(always)]
const fn is_better_link(cand: &JunctionMatchInfo, cur: &JunctionMatchInfo) -> bool {
    cand.link_energy_q7 > cur.link_energy_q7
        || (cand.link_energy_q7 == cur.link_energy_q7 && cand.overlap_bits > cur.overlap_bits)
}

/// Step-level policy context supplied by `step_kernel` so junction resolution rejects
/// topology-clause, turn-taint, and egress violations BEFORE boosting lane scores or minting
/// primary clearances.
pub(crate) struct JunctionStepContext<'a> {
    pub topology: &'a SpaceTopology,
    pub clauses: ActiveClauseMasks,
    pub eff_tags: &'a [PolicyTag; MAX_PORTS],
    pub turn_taint_tags: PolicyTag,
    pub turn_blocks_egress: bool,
    pub scope_blocks_egress: bool,
    pub turn_blocks_commit: bool,
    pub step_epoch: LogicalEpoch,
}

/// Summary of single-pass pairwise junction resolution over a [`ChannelPool`].
///
/// Retains live affine [`Clearance`] witnesses (neither `Copy` nor `Clone`), per-port verified
/// junction support energies for Stage-5 lane selection, and non-veto [`CrossKindTension`].
#[derive(Debug, PartialEq, Eq)]
pub struct JunctionResolution {
    /// Total resolved verified links.
    pub link_count: u8,
    /// Count of verified links.
    pub verified_count: u8,
    /// Count of candidate pairs vetoed by tag, topology, or egress clauses.
    pub vetoed_pairs: u8,
    /// Count of `VerifiedLink` entries that legally granted `Action` clearance.
    pub action_clearances: u8,
    /// Count of `VerifiedLink` entries that legally granted `Commit` clearance.
    pub commit_clearances: u8,
    /// Strongest live `Action` clearance witness minted during this step.
    pub primary_action_clearance: Option<Clearance<Action, JunctionMatchInfo>>,
    /// Strongest live `Commit` clearance witness minted during this step.
    pub primary_commit_clearance: Option<Clearance<Commit, JunctionMatchInfo>>,
    /// Per-port maximum verified `Action`-authorized junction energy in Q0.7 (`0..=127`).
    pub port_verified_energy_q7: [u8; MAX_PORTS],
    /// Non-veto cross-kind / inter-timeless tension observed during junction resolution.
    pub cross_kind_tension: CrossKindTension,
}

impl JunctionResolution {
    /// Returns an empty zero-link [`JunctionResolution`].
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            link_count: 0,
            verified_count: 0,
            vetoed_pairs: 0,
            action_clearances: 0,
            commit_clearances: 0,
            primary_action_clearance: None,
            primary_commit_clearance: None,
            port_verified_energy_q7: [0; MAX_PORTS],
            cross_kind_tension: CrossKindTension::none(),
        }
    }
}

/// Single-pass pairwise resolution across all [`ChannelFaceRaw`] descriptors in `pool` (`0 alloc`,
/// `0 float`) executed inside `step_kernel`.
#[inline(never)]
#[must_use]
pub(crate) fn resolve_junctions_in_step(
    pool: &ChannelPool,
    policy: &JunctionPolicy,
    step_ctx: &JunctionStepContext<'_>,
) -> JunctionResolution {
    let mut res = JunctionResolution::empty();
    let count = (pool.len as usize).min(MAX_JUNCTIONS);

    let mut has_temporal_cut = false;
    let mut temporal_entry_mask = 0u32;
    let mut idx = 0usize;
    while idx < count {
        let e = pool.entries[idx];
        if e.temporal_kind == TEMPORAL_KIND_TEMPORAL {
            has_temporal_cut = true;
            temporal_entry_mask |= 1u32 << idx;
        }
        idx += 1;
    }

    let mut timeless_on_temporal_mask = 0u32;
    if has_temporal_cut {
        let mut ti = 0usize;
        while ti < count {
            let e = pool.entries[ti];
            if e.temporal_kind == TEMPORAL_KIND_TIMELESS {
                let mut tm = temporal_entry_mask;
                while tm != 0 {
                    let tj = tm.trailing_zeros() as usize;
                    tm &= tm - 1;
                    let te = pool.entries[tj];
                    if e.channel_id != te.channel_id && e.shape.overlap(te.shape).is_some() {
                        timeless_on_temporal_mask |= 1u32 << ti;
                        break;
                    }
                }
            }
            ti += 1;
        }
    }

    let mut inter_tl_mag = 0u8;
    let mut inter_tl_mask = 0u16;
    let mut temp_tl_mag = 0u8;
    let mut temp_tl_mask = 0u16;

    let mut i = 0usize;
    while i < count {
        let a = pool.entries[i];
        let mut j = i + 1;
        while j < count {
            let b = pool.entries[j];
            if a.channel_id != b.channel_id {
                let a_tl = a.temporal_kind == TEMPORAL_KIND_TIMELESS;
                let b_tl = b.temporal_kind == TEMPORAL_KIND_TIMELESS;
                let a_disturbed =
                    (a.shape.channel_mask & (CHANNEL_BIT_EXTERIOR | CHANNEL_BIT_CONFLICT)) != 0;
                let b_disturbed =
                    (b.shape.channel_mask & (CHANNEL_BIT_EXTERIOR | CHANNEL_BIT_CONFLICT)) != 0;
                let pair_ports = channel_port_bit(a.channel_id) | channel_port_bit(b.channel_id);
                let pair_energy = if a.energy_q7 < b.energy_q7 {
                    a.energy_q7
                } else {
                    b.energy_q7
                };

                if let Some(overlap_mask) = a.shape.overlap(b.shape) {
                    let combined_tags = a.policy_tag.union(b.policy_tag);
                    let report = policy.eval(combined_tags);
                    let topo_vetoed = if step_ctx.clauses.policy_mask != 0 {
                        step_ctx
                            .clauses
                            .eval_with_turn_taint(
                                step_ctx.topology,
                                pair_ports,
                                step_ctx.eff_tags,
                                step_ctx.turn_taint_tags,
                            )
                            .is_vetoed()
                    } else if step_ctx.clauses.tag_mask != 0 {
                        eval_tag_clauses(
                            step_ctx.turn_taint_tags.union(combined_tags),
                            &step_ctx.topology.tag_clauses,
                        )
                        .is_vetoed()
                    } else {
                        false
                    };
                    let pair_blocks = step_ctx.turn_blocks_egress
                        || restrict_blocks_egress(a.restrict_mask)
                        || restrict_blocks_egress(b.restrict_mask)
                        || combined_tags.has_any(POLICY_TAG_LOCAL_ONLY);
                    let egress_bad = step_ctx.scope_blocks_egress
                        || (pair_blocks && combined_tags.has_any(POLICY_TAG_EGRESS_SINK));
                    let step_vetoed = topo_vetoed || egress_bad;
                    if report.is_vetoed() || step_vetoed {
                        res.vetoed_pairs = res.vetoed_pairs.saturating_add(1);
                    } else {
                        let info = build_match_info(&a, &b, overlap_mask, combined_tags);
                        let allow_commit = !step_ctx.turn_blocks_commit;
                        res.verified_count = res.verified_count.saturating_add(1);
                        let link = JunctionLink::<VerifiedLink>::from_info(info);
                        let (act_opt, com_opt) =
                            link.mint_step_clearances(&report, step_ctx.step_epoch, allow_commit);
                        if let Some(act_c) = act_opt {
                            res.action_clearances = res.action_clearances.saturating_add(1);
                            let ld = a.channel_id as usize;
                            if ld < MAX_PORTS
                                && info.link_energy_q7 > res.port_verified_energy_q7[ld]
                            {
                                res.port_verified_energy_q7[ld] = info.link_energy_q7;
                            }
                            let rd = b.channel_id as usize;
                            if rd < MAX_PORTS
                                && info.link_energy_q7 > res.port_verified_energy_q7[rd]
                            {
                                res.port_verified_energy_q7[rd] = info.link_energy_q7;
                            }
                            let replace = match &res.primary_action_clearance {
                                None => true,
                                Some(cur) => is_better_link(act_c.as_ref(), cur.as_ref()),
                            };
                            if replace {
                                res.primary_action_clearance = Some(act_c);
                            }
                        }
                        if let Some(com_c) = com_opt {
                            res.commit_clearances = res.commit_clearances.saturating_add(1);
                            let replace = match &res.primary_commit_clearance {
                                None => true,
                                Some(cur) => is_better_link(com_c.as_ref(), cur.as_ref()),
                            };
                            if replace {
                                res.primary_commit_clearance = Some(com_c);
                            }
                        }

                        res.link_count = res.link_count.saturating_add(1);

                        let aligned = !a_disturbed && !b_disturbed;
                        if !aligned {
                            let mag = clamp_energy_q7(info.link_energy_q7);
                            if a_tl && b_tl {
                                if has_temporal_cut || a_disturbed || b_disturbed {
                                    if mag > inter_tl_mag {
                                        inter_tl_mag = mag;
                                    }
                                    inter_tl_mask |= pair_ports;
                                }
                            } else if a_tl != b_tl {
                                if mag > temp_tl_mag {
                                    temp_tl_mag = mag;
                                }
                                temp_tl_mask |= pair_ports;
                            }
                        }
                    }
                } else if a_tl || b_tl {
                    let combined_tags = a.policy_tag.union(b.policy_tag);
                    if !policy.is_vetoed(combined_tags) {
                        let mag = clamp_energy_q7(pair_energy);
                        if a_tl && b_tl && has_temporal_cut {
                            let both_on_temporal = (((timeless_on_temporal_mask >> i) & 1) != 0)
                                && (((timeless_on_temporal_mask >> j) & 1) != 0);
                            if both_on_temporal || a_disturbed || b_disturbed {
                                if mag > inter_tl_mag {
                                    inter_tl_mag = mag;
                                }
                                inter_tl_mask |= pair_ports;
                            }
                        } else if a_tl != b_tl && (a_disturbed || b_disturbed) {
                            if mag > temp_tl_mag {
                                temp_tl_mag = mag;
                            }
                            temp_tl_mask |= pair_ports;
                        }
                    }
                }
            }
            j += 1;
        }
        i += 1;
    }

    if inter_tl_mag > 0 {
        res.cross_kind_tension = CrossKindTension {
            kind: TensionKind::InterTimeless,
            magnitude_q7: inter_tl_mag,
            port_mask: inter_tl_mask,
        };
    } else if temp_tl_mag > 0 {
        res.cross_kind_tension = CrossKindTension {
            kind: TensionKind::TemporalTimeless,
            magnitude_q7: temp_tl_mag,
            port_mask: temp_tl_mask,
        };
    }

    res
}

const _: () = {
    assert!(size_of::<ChannelMaskSpec>() == POD_SIZE_CHANNEL_MASK_SPEC);
    assert!(size_of::<ChannelFaceRaw>() == POD_SIZE_CHANNEL_FACE_RAW);
    assert!(size_of::<ChannelFace>() == POD_SIZE_CHANNEL_FACE_RAW);
    assert!(size_of::<JunctionPolicy>() == POD_SIZE_JUNCTION_POLICY);
    assert!(size_of::<JunctionMatchInfo>() == POD_SIZE_JUNCTION_MATCH_INFO);
    assert!(size_of::<JunctionLink<VerifiedLink>>() == POD_SIZE_JUNCTION_MATCH_INFO);
};

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_liminal::POLICY_TAG_SECRET;

    #[test]
    fn tcam_vetoes_triad_junction_pair() {
        let policy = JunctionPolicy::with_egress_triad();
        let shape = ChannelMaskSpec::new(0b1111, 0, MIN_OVERLAP_BITS).unwrap();
        let secret_untrusted = ChannelFace::new(
            1,
            shape,
            PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN),
            0,
            100,
            0,
        )
        .unwrap();
        let egress =
            ChannelFace::new(2, shape, PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 100, 0).unwrap();
        assert!(match_verified(&secret_untrusted, &egress, &policy).is_none());
    }

    #[test]
    fn affine_verified_link_mints_action_and_commit_clearances_by_value() {
        let policy = JunctionPolicy::with_egress_triad();
        let shape = ChannelMaskSpec::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
        let a = ChannelFace::new(1, shape, PolicyTag::NONE, 0, 120, 0xAA).unwrap();
        let b = ChannelFace::new(2, shape, PolicyTag::NONE, 0, 120, 0xAA).unwrap();

        let act = match_verified(&a, &b, &policy)
            .unwrap()
            .mint_action_clearance(&policy)
            .unwrap();
        assert_eq!(act.as_ref().left_channel, 1);
        assert_eq!(act.bound_epoch(), None);

        let ep = LogicalEpoch::new(9);
        let act_ep = match_verified(&a, &b, &policy)
            .unwrap()
            .mint_action_clearance_at(&policy, ep)
            .unwrap();
        assert_eq!(act_ep.bound_epoch(), Some(ep));

        let com = match_verified(&a, &b, &policy)
            .unwrap()
            .mint_commit_clearance(&policy)
            .unwrap();
        assert_eq!(com.bound_epoch(), None);

        let com_ep = match_verified(&a, &b, &policy)
            .unwrap()
            .mint_commit_clearance_at(&policy, ep)
            .unwrap();
        assert_eq!(com_ep.bound_epoch(), Some(ep));
    }

    #[test]
    fn channel_face_raw_and_junction_match_info_layout_offsets_are_zero_padded() {
        use core::mem::offset_of;
        assert_eq!(offset_of!(ChannelFaceRaw, channel_id), 0);
        assert_eq!(offset_of!(ChannelFaceRaw, shape), 4);
        assert_eq!(offset_of!(ChannelFaceRaw, energy_q7), 14);
        assert_eq!(offset_of!(ChannelFaceRaw, temporal_kind), 15);
        assert_eq!(offset_of!(ChannelFaceRaw, source_sig), 16);
        assert_eq!(offset_of!(JunctionMatchInfo, left_channel), 0);
        assert_eq!(offset_of!(JunctionMatchInfo, right_channel), 2);
        assert_eq!(offset_of!(JunctionMatchInfo, link_energy_q7), 9);
        assert_eq!(offset_of!(JunctionMatchInfo, match_flags), 11);
        assert_eq!(offset_of!(JunctionMatchInfo, shared_sig), 12);
    }
}
