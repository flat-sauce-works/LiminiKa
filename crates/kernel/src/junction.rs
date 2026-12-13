// name: crates/kernel/src/junction.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Three-mode dynamic seam resolution ([`ChannelFace`], [`JunctionLink`], [`resolve_junctions`])
//! unifying confirmed physical observations ([`liminika_liminal::Actual`]) and virtual projections
//! ([`liminika_liminal::Predicted`]) under one overlap rule (`>= MIN_OVERLAP_BITS`):
//!
//! 1. `Actual x Actual` -> [`JunctionLink<VerifiedLink>`] (`ActionAuthorized + CommitAuthorized`)
//! 2. `Actual x Predicted` -> [`JunctionLink<ProvisionalLink>`] (pending explicit [`JunctionLink::verify`])
//! 3. `Predicted x Predicted` -> [`JunctionLink<SyntheticPair>`] (internal synthesis only; zero external
//!    action authority and zero persistent commit authority)
//!
//! # Compile-Time Capability Soundness
//!
//! Valid `Actual x Actual` links grant action and commit clearances cleanly, while `Predicted x
//! Predicted` echoes synthesize refined `Predicted` descriptors that must bridge against an
//! `Actual` anchor and pass explicit verification before granting a [`liminika_liminal::Clearance`]:
//!
//! ```
//! use liminika_kernel::bound::StepBudget;
//! use liminika_kernel::junction::{
//!     ActionAuthorized, ChannelFace, ChannelMaskSpec, JunctionLink, JunctionPolicy, VerifiedLink,
//!     match_provisional, match_synthetic_pair, match_verified,
//! };
//! use liminika_liminal::{POLICY_TAG_PINNED_GUARD, PolicyTag};
//!
//! fn take_action<M: ActionAuthorized>(link: &JunctionLink<M>) -> u16 {
//!     link.info().overlap_mask
//! }
//!
//! let policy = JunctionPolicy::with_egress_triad();
//! let mut budget = StepBudget::new(4);
//! let a = ChannelFace::actual(
//!     1,
//!     ChannelMaskSpec::new(0b0011_1100, 0, 2).unwrap(),
//!     PolicyTag::new(POLICY_TAG_PINNED_GUARD),
//!     0,
//!     120,
//!     0,
//! )
//! .unwrap();
//! let b = ChannelFace::actual(
//!     2,
//!     ChannelMaskSpec::new(0b0000_1111, 0, 2).unwrap(),
//!     PolicyTag::NONE,
//!     0,
//!     120,
//!     0,
//! )
//! .unwrap();
//! let verified: JunctionLink<VerifiedLink> = match_verified(&a, &b, &policy).unwrap();
//! assert_eq!(take_action(&verified), 0b0000_1100);
//! assert!(verified.mint_action_clearance(&policy).is_some());
//! assert!(verified.mint_commit_clearance(&policy).is_some());
//!
//! let p1 = a.abstract_upward(&mut budget, 1).unwrap();
//! let p2 = b.abstract_upward(&mut budget, 1).unwrap();
//! let echo = match_synthetic_pair(&p1, &p2, &policy).unwrap();
//! let synth = echo.synthesize_predicted(&mut budget, 1).unwrap();
//! let bridged = match_provisional(&a, &synth, &policy).unwrap();
//! let promoted = bridged.verify(64, &policy).unwrap();
//! assert!(promoted.mint_action_clearance(&policy).is_some());
//! // Synthesized Predicted cuts carry UNTRUSTED_IN and EPHEMERAL -> Commit stays refused.
//! assert!(promoted.mint_commit_clearance(&policy).is_none());
//! ```
//!
//! 1. `Predicted x Predicted` ([`SyntheticPair`]) cannot grant action clearance (`E0599`):
//!
//! ```compile_fail,E0599
//! use liminika_kernel::bound::StepBudget;
//! use liminika_kernel::junction::{ChannelFace, ChannelMaskSpec, JunctionPolicy, match_synthetic_pair};
//! use liminika_liminal::PolicyTag;
//!
//! let mut budget = StepBudget::new(4);
//! let shape = ChannelMaskSpec::new(0b1111, 0, 2).unwrap();
//! let p1 = ChannelFace::actual(1, shape, PolicyTag::NONE, 0, 120, 0)
//!     .unwrap()
//!     .abstract_upward(&mut budget, 1)
//!     .unwrap();
//! let p2 = ChannelFace::actual(2, shape, PolicyTag::NONE, 0, 120, 0)
//!     .unwrap()
//!     .abstract_upward(&mut budget, 1)
//!     .unwrap();
//! let policy = JunctionPolicy::with_egress_triad();
//! let echo = match_synthetic_pair(&p1, &p2, &policy).unwrap();
//! let _ = echo.mint_action_clearance(&policy);
//! ```
//!
//! 2. `Predicted x Predicted` ([`SyntheticPair`]) cannot satisfy [`ActionAuthorized`] (`E0277`):
//!
//! ```compile_fail,E0277
//! use liminika_kernel::junction::{ActionAuthorized, SyntheticPair, JunctionLink};
//! fn require_action<M: ActionAuthorized>(_: &JunctionLink<M>) {}
//! fn deny_echo(link: &JunctionLink<SyntheticPair>) {
//!     require_action(link);
//! }
//! ```
//!
//! 3. `Predicted x Predicted` ([`SyntheticPair`]) cannot satisfy [`CommitAuthorized`] (`E0277`):
//!
//! ```compile_fail,E0277
//! use liminika_kernel::junction::{CommitAuthorized, SyntheticPair, JunctionLink};
//! fn require_commit<M: CommitAuthorized>(_: &JunctionLink<M>) {}
//! fn deny_echo_commit(link: &JunctionLink<SyntheticPair>) {
//!     require_commit(link);
//! }
//! ```
//!
//! 4. Unverified `Actual x Predicted` ([`ProvisionalLink`]) cannot satisfy [`ActionAuthorized`] (`E0277`):
//!
//! ```compile_fail,E0277
//! use liminika_kernel::junction::{ActionAuthorized, ProvisionalLink, JunctionLink};
//! fn require_action<M: ActionAuthorized>(_: &JunctionLink<M>) {}
//! fn deny_unverified(link: &JunctionLink<ProvisionalLink>) {
//!     require_action(link);
//! }
//! ```
//!
//! 5. A [`liminika_liminal::Predicted`] [`ChannelFace`] cannot enter [`match_verified`] (`E0308`):
//!
//! ```compile_fail,E0308
//! use liminika_kernel::junction::{ChannelFace, JunctionPolicy, match_verified};
//! use liminika_liminal::Predicted;
//! fn deny_predicted(a: &ChannelFace<Predicted>, b: &ChannelFace<Predicted>) {
//!     let _ = match_verified(a, b, &JunctionPolicy::with_egress_triad());
//! }
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::marker::PhantomData;
use core::mem::size_of;

use liminika_liminal::{
    Action, Actual, Clearance, Commit, LogicalEpoch, MAX_PORTS, MAX_TAG_CLAUSES, Observed,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_KNOWN_MASK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_UNTRUSTED_IN,
    Polarity, PolicyEvalReport, PolicyTag, Predicted, Q7_MAX, RESTRICT_EPHEMERAL,
    RESTRICT_KNOWN_MASK, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_UPWARD_TAINT_MASK,
    TEMPORAL_KIND_TEMPORAL, TEMPORAL_KIND_TIMELESS, TagClause, TemporalKind, TensionKind,
    eval_tag_clauses, propagate_upward, restrict_blocks_egress,
};

use crate::bound::StepBudget;
use crate::invariants::{
    CHANNEL_BIT_CONFLICT, CHANNEL_BIT_EXTERIOR, CHANNEL_MASK_SPEC_RESERVED_LEN,
    JUNCTION_MATCH_FLAG_TIMELESS_LEFT, JUNCTION_MATCH_FLAG_TIMELESS_RIGHT,
    JUNCTION_POLARITY_ACTUAL, JUNCTION_POLARITY_EMPTY, JUNCTION_POLARITY_PREDICTED, MAX_JUNCTIONS,
    MIN_OVERLAP_BITS, POD_SIZE_CHANNEL_FACE_RAW, POD_SIZE_CHANNEL_MASK_SPEC,
    POD_SIZE_JUNCTION_MATCH_INFO, POD_SIZE_JUNCTION_POLICY, SYNTH_CHANNEL_HASH_MASK,
    SYNTH_CHANNEL_HASH_MUL_LEFT, SYNTH_CHANNEL_HASH_MUL_RIGHT, SYNTH_CHANNEL_HIGHER_ORDER_BIT,
    SYNTH_CHANNEL_PAIR_SHIFT, SYNTH_CHANNEL_PORT_NIBBLE_MASK, SYNTH_DOMAIN_BIT,
};
use crate::lane_select::ActiveClauseMasks;
use crate::topology::SpaceTopology;
use crate::trace::{EnergyTrace, decay_q7_step};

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
const fn confine_predicted(tags: PolicyTag, restrict_mask: u8) -> (PolicyTag, u8) {
    let confined_tags =
        PolicyTag::new(tags.raw() | POLICY_TAG_UNTRUSTED_IN | POLICY_TAG_LOCAL_ONLY);
    let confined_restrict = propagate_upward(
        restrict_mask,
        RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS | RESTRICT_EPHEMERAL,
    );
    (confined_tags, confined_restrict)
}

#[inline(always)]
const fn has_egress_conflict(info: JunctionMatchInfo) -> bool {
    (restrict_blocks_egress(info.combined_restrict)
        || info.combined_tags.has_any(POLICY_TAG_LOCAL_ONLY))
        && info.combined_tags.has_any(POLICY_TAG_EGRESS_SINK)
}

// ===================================================================
// 1. Channel Shape & Raw Descriptor (`0 alloc`, `0 float`)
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

    /// Returns `true` iff this [`ChannelMaskSpec`] satisfies non-empty mask, subset, minimum overlap, and
    /// zero-reserved invariants.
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

/// Compact 20-byte (`#[repr(C)]`, zero implicit padding) polarity-erased channel descriptor stored
/// in stack-allocated [`ChannelPool`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ChannelFaceRaw {
    /// Source port or synthetic residual channel identifier.
    pub channel_id: u16,
    /// `SEAM_POLARITY_*` discriminant (`1 = Actual`, `2 = Predicted`).
    pub polarity: u8,
    /// Upward abstraction / retreat depth (`0` for direct physical observations).
    pub depth: u8,
    /// Local 16-channel bitmask geometry.
    pub shape: ChannelMaskSpec,
    /// Effective 8-bit [`PolicyTag`] carried by this descriptor.
    pub policy_tag: PolicyTag,
    /// Upward-taintable restriction mask (`RESTRICT_UPWARD_TAINT_MASK`).
    pub restrict_mask: u8,
    /// Signal or residual energy in Q0.7 (`1..=127`).
    pub energy_q7: u8,
    /// Orthogonal temporal kind (`0 = Temporal`, `1 = Timeless`, offset `15`).
    pub temporal_kind: u8,
    /// 4x8-bit locality signature of the originating observation.
    pub source_sig: u32,
}

impl ChannelFaceRaw {
    /// Returns an empty inert cut slot (`polarity = 0`).
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            channel_id: 0,
            polarity: JUNCTION_POLARITY_EMPTY,
            depth: 0,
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

    /// Returns `true` iff this raw descriptor satisfies polarity, shape, energy, restriction,
    /// temporal-kind, and `Predicted` confinement invariants fail-closed.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        let polarity_ok = matches!(
            self.polarity,
            JUNCTION_POLARITY_ACTUAL | JUNCTION_POLARITY_PREDICTED
        );
        let pred_ok = if self.polarity == JUNCTION_POLARITY_PREDICTED {
            self.depth >= 1 && !self.policy_tag.has_any(POLICY_TAG_EGRESS_SINK)
        } else {
            true
        };
        polarity_ok
            && pred_ok
            && self.shape.is_valid()
            && (self.policy_tag.raw() & !POLICY_TAG_KNOWN_MASK) == 0
            && (self.restrict_mask & !RESTRICT_UPWARD_TAINT_MASK) == 0
            && self.energy_q7 > 0
            && self.energy_q7 <= Q7_MAX
            && TemporalKind::from_code(self.temporal_kind).is_some()
    }
}

/// Polarity-typed zero-overhead wrapper (`#[repr(transparent)]`) binding a [`ChannelFaceRaw`] to
/// [`Actual`] or [`Predicted`].
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChannelFace<P: Polarity> {
    raw: ChannelFaceRaw,
    _polarity: PhantomData<P>,
}

impl<P: Polarity> ChannelFace<P> {
    /// Borrows the underlying raw descriptor immutably.
    #[inline(always)]
    #[must_use]
    pub const fn raw(&self) -> &ChannelFaceRaw {
        &self.raw
    }

    /// Consumes `self` into a polarity-erased [`ChannelFaceRaw`] for stack pooling.
    #[inline(always)]
    #[must_use]
    pub const fn into_raw(self) -> ChannelFaceRaw {
        self.raw
    }
}

impl ChannelFace<Actual> {
    /// Constructs a confirmed [`Actual`] [`ChannelFace`] with default [`TemporalKind::Temporal`]
    /// (`energy_q7 > 0`).
    #[inline(always)]
    #[must_use]
    pub const fn actual(
        channel_id: u16,
        shape: ChannelMaskSpec,
        policy_tag: PolicyTag,
        restrict_mask: u8,
        energy_q7: u8,
        source_sig: u32,
    ) -> Option<Self> {
        Self::actual_with_kind(
            channel_id,
            shape,
            policy_tag,
            restrict_mask,
            energy_q7,
            TemporalKind::Temporal,
            source_sig,
        )
    }

    /// Constructs a confirmed [`Actual`] [`ChannelFace`] with an explicit orthogonal [`TemporalKind`]
    /// (`1 <= energy_q7 <= Q7_MAX`, valid [`ChannelMaskSpec`], known upward-taint restriction bits).
    #[inline(always)]
    #[must_use]
    pub const fn actual_with_kind(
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
                polarity: JUNCTION_POLARITY_ACTUAL,
                depth: 0,
                shape,
                policy_tag,
                restrict_mask: upward_restrict,
                energy_q7,
                temporal_kind: temporal_kind.code(),
                source_sig,
            },
            _polarity: PhantomData,
        })
    }

    /// Projects an [`Actual`] [`ChannelFace`] upward into a confined [`Predicted`] descriptor,
    /// consuming `1` unit from `budget` and decaying energy by `-1 LSB` minimum.
    ///
    /// Live `POLICY_TAG_EGRESS_SINK` cuts are physical actuators and can never be projected into
    /// [`Predicted`] polarity (`returns None`).
    #[inline]
    #[must_use]
    pub const fn abstract_upward(
        &self,
        budget: &mut StepBudget,
        decay_shift: u8,
    ) -> Option<ChannelFace<Predicted>> {
        if self.raw.policy_tag.has_any(POLICY_TAG_EGRESS_SINK) || !budget.try_consume() {
            return None;
        }
        let next_energy = decay_q7_step(self.raw.energy_q7, 0, decay_shift);
        if next_energy == 0 {
            return None;
        }
        let (policy_tag, restrict_mask) =
            confine_predicted(self.raw.policy_tag, self.raw.restrict_mask);
        Some(ChannelFace {
            raw: ChannelFaceRaw {
                channel_id: self.raw.channel_id,
                polarity: JUNCTION_POLARITY_PREDICTED,
                depth: self.raw.depth.saturating_add(1),
                shape: self.raw.shape,
                policy_tag,
                restrict_mask,
                energy_q7: next_energy,
                temporal_kind: self.raw.temporal_kind,
                source_sig: self.raw.source_sig,
            },
            _polarity: PhantomData,
        })
    }
}

impl ChannelFace<Predicted> {
    /// Projects an observed [`Clearance<Observed, u16>`] channel mask into a confined
    /// [`Predicted`] [`ChannelFace`] with default [`TemporalKind::Temporal`], consuming `1` unit from
    /// `budget`.
    ///
    /// Explicitly refuses `POLICY_TAG_EGRESS_SINK` so an active egress actuator can never be
    /// converted into a `Predicted` descriptor.
    #[inline]
    #[must_use]
    pub fn from_observed_channels(
        observed_channels: Clearance<Observed, u16>,
        channel_id: u16,
        policy_tag: PolicyTag,
        restrict_mask: u8,
        energy_q7: u8,
        source_sig: u32,
        budget: &mut StepBudget,
    ) -> Option<Self> {
        Self::from_observed_channels_with_kind(
            observed_channels,
            channel_id,
            (policy_tag, restrict_mask),
            (TemporalKind::Temporal, energy_q7),
            source_sig,
            budget,
        )
    }

    /// Projects an observed [`Clearance<Observed, u16>`] channel mask into a confined
    /// [`Predicted`] [`ChannelFace`] carrying an explicit orthogonal [`TemporalKind`], consuming `1`
    /// unit from `budget`.
    #[inline]
    #[must_use]
    pub(crate) fn from_observed_channels_with_kind(
        observed_channels: Clearance<Observed, u16>,
        channel_id: u16,
        confinement: (PolicyTag, u8),
        kind_energy: (TemporalKind, u8),
        source_sig: u32,
        budget: &mut StepBudget,
    ) -> Option<Self> {
        let (policy_tag, restrict_mask) = confinement;
        let (temporal_kind, energy_q7) = kind_energy;
        if policy_tag.has_any(POLICY_TAG_EGRESS_SINK)
            || (policy_tag.raw() & !POLICY_TAG_KNOWN_MASK) != 0
            || energy_q7 == 0
            || energy_q7 > Q7_MAX
            || (restrict_mask & !RESTRICT_KNOWN_MASK) != 0
        {
            return None;
        }
        let shape = ChannelMaskSpec::new(observed_channels.into_inner(), 0, MIN_OVERLAP_BITS)?;
        if !budget.try_consume() {
            return None;
        }
        let (confined_tags, confined_restrict) = confine_predicted(policy_tag, restrict_mask);
        Some(Self {
            raw: ChannelFaceRaw {
                channel_id,
                polarity: JUNCTION_POLARITY_PREDICTED,
                depth: 1,
                shape,
                policy_tag: confined_tags,
                restrict_mask: confined_restrict,
                energy_q7,
                temporal_kind: temporal_kind.code(),
                source_sig,
            },
            _polarity: PhantomData,
        })
    }

    /// Builds a confined [`Predicted`] [`ChannelFace`] from an active validated [`EnergyTrace`].
    #[inline]
    #[must_use]
    pub const fn from_energy_trace(
        channel_id: u16,
        shape: ChannelMaskSpec,
        trace: EnergyTrace,
        source_sig: u32,
        budget: &mut StepBudget,
    ) -> Option<Self> {
        if !shape.is_valid() || !trace.is_valid() || trace.level_q7 == 0 || !budget.try_consume() {
            return None;
        }
        let (policy_tag, restrict_mask) = confine_predicted(PolicyTag::NONE, 0);
        Some(Self {
            raw: ChannelFaceRaw {
                channel_id,
                polarity: JUNCTION_POLARITY_PREDICTED,
                depth: 1,
                shape,
                policy_tag,
                restrict_mask,
                energy_q7: trace.level_q7,
                temporal_kind: TEMPORAL_KIND_TEMPORAL,
                source_sig,
            },
            _polarity: PhantomData,
        })
    }

    /// Reconstructs a confined [`ChannelFace<Predicted>`] from a persisted [`ChannelFaceRaw`] fail-closed.
    ///
    /// Rejects non-`Predicted` polarity, zero depth, invalid [`ChannelMaskSpec`], live
    /// `POLICY_TAG_EGRESS_SINK`, unknown restriction bits, out-of-range energy, or unknown
    /// `temporal_kind`, and re-applies `Predicted` confinement tags and restriction rules while
    /// preserving any additional taint bits carried in `raw`.
    #[inline]
    #[must_use]
    pub const fn from_raw_verified(raw: ChannelFaceRaw) -> Option<Self> {
        if raw.polarity != JUNCTION_POLARITY_PREDICTED
            || raw.depth == 0
            || !raw.shape.is_valid()
            || raw.policy_tag.has_any(POLICY_TAG_EGRESS_SINK)
            || (raw.policy_tag.raw() & !POLICY_TAG_KNOWN_MASK) != 0
            || (raw.restrict_mask & !RESTRICT_UPWARD_TAINT_MASK) != 0
            || raw.energy_q7 == 0
            || raw.energy_q7 > Q7_MAX
            || TemporalKind::from_code(raw.temporal_kind).is_none()
        {
            return None;
        }
        let (policy_tag, restrict_mask) = confine_predicted(raw.policy_tag, raw.restrict_mask);
        Some(Self {
            raw: ChannelFaceRaw {
                policy_tag,
                restrict_mask,
                ..raw
            },
            _polarity: PhantomData,
        })
    }
}

// ===================================================================
// 2. Three Coupling Modes & Type-Level Clearance Gates
// ===================================================================

/// Coupling mode marker: `Actual x Actual` verified link (`ActionAuthorized + CommitAuthorized`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct VerifiedLink;

/// Coupling mode marker: `Actual x Predicted` bridged discovery (requires [`JunctionLink::verify`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ProvisionalLink;

/// Coupling mode marker: `Predicted x Predicted` latent echo (internal synthesis only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SyntheticPair;

impl sealed::Sealed for VerifiedLink {}
impl sealed::Sealed for ProvisionalLink {}
impl sealed::Sealed for SyntheticPair {}

/// Sealed trait unifying the three seam coupling modes.
pub trait JunctionMode: sealed::Sealed {}
impl JunctionMode for VerifiedLink {}
impl JunctionMode for ProvisionalLink {}
impl JunctionMode for SyntheticPair {}

/// Sealed marker trait authorizing external [`Action`] clearance (ONLY [`VerifiedLink`]).
pub trait ActionAuthorized: JunctionMode {}
impl ActionAuthorized for VerifiedLink {}

/// Sealed marker trait authorizing persistent [`Commit`] clearance (ONLY [`VerifiedLink`]).
pub trait CommitAuthorized: JunctionMode {}
impl CommitAuthorized for VerifiedLink {}

/// Minimal TCAM seam policy (no empirical cutoff thresholds).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct JunctionPolicy {
    /// Stage-2 tag-level policy clauses enforced on every seam pair union.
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
    /// Maximum abstraction depth across the coupled pair.
    pub max_depth: u8,
    /// Bitwise OR of `SEAM_MATCH_FLAG_*` temporal-kind indicators (offset `11`).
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
            max_depth: 0,
            match_flags: 0,
            shared_sig: 0,
        }
    }
}

/// Mode-typed dynamic seam link (`#[repr(transparent)]` over [`JunctionMatchInfo`]).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
        &self,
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
        &self,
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

    /// Grants ephemeral [`Clearance<Action, JunctionMatchInfo>`] after evaluating `policy` into a
    /// [`PolicyEvalReport`] witness and verifying confinement rules.
    #[inline]
    #[must_use]
    pub fn mint_action_clearance(
        &self,
        policy: &JunctionPolicy,
    ) -> Option<Clearance<Action, JunctionMatchInfo>> {
        let report = policy.eval(self.info.combined_tags);
        self.mint_action_with_report(&report, None)
    }

    /// Grants epoch-bound [`Clearance<Action, JunctionMatchInfo>`] locked to `epoch` so the witness
    /// cannot be replayed against a different turn's decision.
    #[inline]
    #[must_use]
    pub fn mint_action_clearance_at(
        &self,
        policy: &JunctionPolicy,
        epoch: LogicalEpoch,
    ) -> Option<Clearance<Action, JunctionMatchInfo>> {
        let report = policy.eval(self.info.combined_tags);
        self.mint_action_with_report(&report, Some(epoch))
    }

    /// Grants persistent [`Clearance<Commit, JunctionMatchInfo>`] ONLY when `policy` clears
    /// `combined_tags`, `UNTRUSTED_IN` and `EPHEMERAL` are absent, and no egress conflict exists.
    #[inline]
    #[must_use]
    pub fn mint_commit_clearance(
        &self,
        policy: &JunctionPolicy,
    ) -> Option<Clearance<Commit, JunctionMatchInfo>> {
        let report = policy.eval(self.info.combined_tags);
        self.mint_commit_with_report(&report, None)
    }

    /// Grants epoch-bound persistent [`Clearance<Commit, JunctionMatchInfo>`] locked to `epoch`.
    #[inline]
    #[must_use]
    pub fn mint_commit_clearance_at(
        &self,
        policy: &JunctionPolicy,
        epoch: LogicalEpoch,
    ) -> Option<Clearance<Commit, JunctionMatchInfo>> {
        let report = policy.eval(self.info.combined_tags);
        self.mint_commit_with_report(&report, Some(epoch))
    }
}

impl JunctionLink<ProvisionalLink> {
    /// Promotes a bridged `Actual x Predicted` link to [`JunctionLink<VerifiedLink>`] upon positive
    /// external corroboration (`corroboration_q7 > 0`) and clean clause evaluation.
    ///
    /// Preserves all confinement tags (`UNTRUSTED_IN`, `LOCAL_ONLY`, `EPHEMERAL`) so downstream
    /// `mint_commit_clearance()` continues to reject untrusted origins.
    #[inline]
    #[must_use]
    pub const fn verify(
        self,
        corroboration_q7: u8,
        policy: &JunctionPolicy,
    ) -> Option<JunctionLink<VerifiedLink>> {
        if corroboration_q7 == 0 || policy.is_vetoed(self.info.combined_tags) {
            return None;
        }
        let eff_energy = if corroboration_q7 < self.info.link_energy_q7 {
            corroboration_q7
        } else {
            self.info.link_energy_q7
        };
        let mut info = self.info;
        info.link_energy_q7 = clamp_energy_q7(eff_energy);
        Some(JunctionLink::from_info(info))
    }
}

impl JunctionLink<SyntheticPair> {
    /// Synthesizes a refined [`ChannelFace<Predicted>`] concentrated strictly on `overlap_mask`,
    /// bounded by `budget` and `-1 LSB` decay. Never escalates to `Actual` or grants clearances.
    #[inline]
    #[must_use]
    pub const fn synthesize_predicted(
        &self,
        budget: &mut StepBudget,
        decay_shift: u8,
    ) -> Option<ChannelFace<Predicted>> {
        if !budget.try_consume() {
            return None;
        }
        let next_energy = decay_q7_step(self.info.link_energy_q7, 0, decay_shift);
        if next_energy == 0 {
            return None;
        }
        let Some(shape) = ChannelMaskSpec::new(self.info.overlap_mask, 0, MIN_OVERLAP_BITS) else {
            return None;
        };
        let (policy_tag, restrict_mask) =
            confine_predicted(self.info.combined_tags, self.info.combined_restrict);
        let both_timeless = (self.info.match_flags
            & (JUNCTION_MATCH_FLAG_TIMELESS_LEFT | JUNCTION_MATCH_FLAG_TIMELESS_RIGHT))
            == (JUNCTION_MATCH_FLAG_TIMELESS_LEFT | JUNCTION_MATCH_FLAG_TIMELESS_RIGHT);
        let temporal_kind = if both_timeless {
            TEMPORAL_KIND_TIMELESS
        } else {
            TEMPORAL_KIND_TEMPORAL
        };
        let synth_channel_id = if (self.info.left_channel as usize) < MAX_PORTS
            && (self.info.right_channel as usize) < MAX_PORTS
        {
            SYNTH_DOMAIN_BIT
                | ((self.info.left_channel & SYNTH_CHANNEL_PORT_NIBBLE_MASK)
                    << SYNTH_CHANNEL_PAIR_SHIFT)
                | (self.info.right_channel & SYNTH_CHANNEL_PORT_NIBBLE_MASK)
        } else {
            let mixed = self
                .info
                .left_channel
                .wrapping_mul(SYNTH_CHANNEL_HASH_MUL_LEFT)
                ^ self
                    .info
                    .right_channel
                    .wrapping_mul(SYNTH_CHANNEL_HASH_MUL_RIGHT)
                ^ self.info.overlap_mask;
            SYNTH_DOMAIN_BIT | SYNTH_CHANNEL_HIGHER_ORDER_BIT | (mixed & SYNTH_CHANNEL_HASH_MASK)
        };
        Some(ChannelFace {
            raw: ChannelFaceRaw {
                channel_id: synth_channel_id,
                polarity: JUNCTION_POLARITY_PREDICTED,
                depth: self.info.max_depth.saturating_add(1),
                shape,
                policy_tag,
                restrict_mask,
                energy_q7: next_energy,
                temporal_kind,
                source_sig: self.info.shared_sig,
            },
            _polarity: PhantomData,
        })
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
    let max_depth = if a.depth > b.depth { a.depth } else { b.depth };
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
        max_depth,
        match_flags,
        shared_sig: a.source_sig & b.source_sig,
    }
}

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

/// Evaluates an `Actual x Actual` pair under `policy`, yielding [`JunctionLink<VerifiedLink>`].
#[inline]
#[must_use]
pub const fn match_verified(
    a: &ChannelFace<Actual>,
    b: &ChannelFace<Actual>,
    policy: &JunctionPolicy,
) -> Option<JunctionLink<VerifiedLink>> {
    match match_raw_pair(&a.raw, &b.raw, policy) {
        Some(info) => Some(JunctionLink::from_info(info)),
        None => None,
    }
}

/// Evaluates an `Actual x Predicted` pair under `policy`, yielding [`JunctionLink<ProvisionalLink>`].
#[inline]
#[must_use]
pub const fn match_provisional(
    a: &ChannelFace<Actual>,
    p: &ChannelFace<Predicted>,
    policy: &JunctionPolicy,
) -> Option<JunctionLink<ProvisionalLink>> {
    match match_raw_pair(&a.raw, &p.raw, policy) {
        Some(info) => Some(JunctionLink::from_info(info)),
        None => None,
    }
}

/// Evaluates an `Actual x Predicted` pair using a decayed external energy cap (`effective_p_q7`)
/// from a retention vessel so the resulting [`JunctionMatchInfo::link_energy_q7`] reflects the live
/// decayed level rather than the initial `Predicted` cut energy.
#[inline]
#[must_use]
pub const fn match_provisional_with_energy(
    a: &ChannelFace<Actual>,
    p: &ChannelFace<Predicted>,
    effective_p_q7: u8,
    policy: &JunctionPolicy,
) -> Option<JunctionLink<ProvisionalLink>> {
    let capped_p = clamp_energy_q7(effective_p_q7);
    if capped_p == 0 {
        return None;
    }
    let mut p_eff = p.raw;
    if capped_p < p_eff.energy_q7 {
        p_eff.energy_q7 = capped_p;
    }
    match match_raw_pair(&a.raw, &p_eff, policy) {
        Some(info) => Some(JunctionLink::from_info(info)),
        None => None,
    }
}

/// Evaluates a `Predicted x Predicted` pair under `policy`, yielding [`JunctionLink<SyntheticPair>`].
#[inline]
#[must_use]
pub const fn match_synthetic_pair(
    p1: &ChannelFace<Predicted>,
    p2: &ChannelFace<Predicted>,
    policy: &JunctionPolicy,
) -> Option<JunctionLink<SyntheticPair>> {
    match match_raw_pair(&p1.raw, &p2.raw, policy) {
        Some(info) => Some(JunctionLink::from_info(info)),
        None => None,
    }
}

// ===================================================================
// 3. Stack-Allocated Ephemeral Cut Pool & Single-Pass Resolution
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

/// Optional step-level policy context supplied by `step_kernel` so seam resolution rejects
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

/// Summary of single-pass pairwise seam resolution over a [`ChannelPool`].
///
/// Retains live affine [`Clearance`] witnesses (neither `Copy` nor `Clone`), the strongest
/// synthesized [`ChannelFace<Predicted>`] descriptor, per-port verified seam support energies for
/// Stage-5 lane selection, and non-veto [`CrossKindTension`].
#[derive(Debug, PartialEq, Eq)]
pub struct JunctionResolution {
    /// Total resolved links across all three modes.
    pub link_count: u8,
    /// Count of `Actual x Actual` verified links.
    pub verified_count: u8,
    /// Count of `Actual x Predicted` bridged links.
    pub provisional_count: u8,
    /// Count of `Predicted x Predicted` latent echoes.
    pub synthetic_count: u8,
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
    /// Strongest refined `Predicted` cut synthesized from a `SyntheticPair` pair.
    pub top_synthesized: Option<ChannelFace<Predicted>>,
    /// Per-port maximum verified `Action`-authorized seam energy in Q0.7 (`0..=127`).
    pub port_verified_energy_q7: [u8; MAX_PORTS],
    /// Non-veto cross-kind / inter-timeless tension observed during seam resolution.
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
            provisional_count: 0,
            synthetic_count: 0,
            vetoed_pairs: 0,
            action_clearances: 0,
            commit_clearances: 0,
            primary_action_clearance: None,
            primary_commit_clearance: None,
            top_synthesized: None,
            port_verified_energy_q7: [0; MAX_PORTS],
            cross_kind_tension: CrossKindTension::none(),
        }
    }
}

/// Single-pass pairwise resolution across all [`ChannelFaceRaw`] descriptors in `pool` (`0 alloc`,
/// `0 float`).
///
/// Enforces policy clauses on every pair in a single overlap/veto pass, counts `VerifiedLink` /
/// `ProvisionalLink` / `SyntheticPair`, retains live `Action` / `Commit` [`Clearance`] witnesses and
/// per-port verified seam support energies, preserves the strongest synthesized `Predicted` echo,
/// and detects non-veto `TemporalTimeless` / `InterTimeless` mismatches strictly when actual
/// non-alignment occurs.
#[inline]
#[must_use]
pub fn resolve_junctions(
    pool: &ChannelPool,
    policy: &JunctionPolicy,
    budget: &mut StepBudget,
    decay_shift: u8,
) -> JunctionResolution {
    resolve_junctions_inner(pool, policy, None, budget, decay_shift)
}

#[inline]
#[must_use]
pub(crate) fn resolve_junctions_in_step(
    pool: &ChannelPool,
    policy: &JunctionPolicy,
    step_ctx: &JunctionStepContext<'_>,
    budget: &mut StepBudget,
    decay_shift: u8,
) -> JunctionResolution {
    resolve_junctions_inner(pool, policy, Some(step_ctx), budget, decay_shift)
}

#[inline(never)]
fn resolve_junctions_inner(
    pool: &ChannelPool,
    policy: &JunctionPolicy,
    step_ctx: Option<&JunctionStepContext<'_>>,
    budget: &mut StepBudget,
    decay_shift: u8,
) -> JunctionResolution {
    let mut res = JunctionResolution::empty();
    let count = (pool.len as usize).min(MAX_JUNCTIONS);

    // Pre-pass: record valid entries, `Temporal` entries, and `Timeless` entries co-projecting
    // onto at least one `Temporal` cut in this step. Internal `step_kernel` pools are already
    // validated on insertion by `ChannelPool::push`; public `resolve_junctions` re-validates fail-closed.
    let mut valid_entry_mask = 0u32;
    let mut has_temporal_cut = false;
    let mut temporal_entry_mask = 0u32;
    let prevalidated = step_ctx.is_some();
    let mut idx = 0usize;
    while idx < count {
        let e = pool.entries[idx];
        if prevalidated || e.is_valid() {
            valid_entry_mask |= 1u32 << idx;
            if e.temporal_kind == TEMPORAL_KIND_TEMPORAL {
                has_temporal_cut = true;
                temporal_entry_mask |= 1u32 << idx;
            }
        }
        idx += 1;
    }

    let mut timeless_on_temporal_mask = 0u32;
    if has_temporal_cut {
        let mut ti = 0usize;
        while ti < count {
            if ((valid_entry_mask >> ti) & 1) != 0 {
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
        if ((valid_entry_mask >> i) & 1) == 0 {
            i += 1;
            continue;
        }
        let a = pool.entries[i];
        let mut j = i + 1;
        while j < count {
            if ((valid_entry_mask >> j) & 1) == 0 {
                j += 1;
                continue;
            }
            let b = pool.entries[j];
            if a.channel_id != b.channel_id {
                let a_tl = a.temporal_kind == TEMPORAL_KIND_TIMELESS;
                let b_tl = b.temporal_kind == TEMPORAL_KIND_TIMELESS;
                let a_act = a.polarity == JUNCTION_POLARITY_ACTUAL;
                let b_act = b.polarity == JUNCTION_POLARITY_ACTUAL;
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
                    let step_vetoed = if let Some(ctx) = step_ctx {
                        let topo_vetoed = if ctx.clauses.policy_mask != 0 {
                            ctx.clauses
                                .eval_with_turn_taint(
                                    ctx.topology,
                                    pair_ports,
                                    ctx.eff_tags,
                                    ctx.turn_taint_tags,
                                )
                                .is_vetoed()
                        } else if ctx.clauses.tag_mask != 0 {
                            eval_tag_clauses(
                                ctx.turn_taint_tags.union(combined_tags),
                                &ctx.topology.tag_clauses,
                            )
                            .is_vetoed()
                        } else {
                            false
                        };
                        let pair_blocks = ctx.turn_blocks_egress
                            || restrict_blocks_egress(a.restrict_mask)
                            || restrict_blocks_egress(b.restrict_mask)
                            || combined_tags.has_any(POLICY_TAG_LOCAL_ONLY);
                        let egress_bad = ctx.scope_blocks_egress
                            || (pair_blocks && combined_tags.has_any(POLICY_TAG_EGRESS_SINK));
                        topo_vetoed || egress_bad
                    } else {
                        false
                    };
                    if report.is_vetoed() || step_vetoed {
                        res.vetoed_pairs = res.vetoed_pairs.saturating_add(1);
                    } else {
                        let info = build_match_info(&a, &b, overlap_mask, combined_tags);
                        let step_epoch = step_ctx.map(|ctx| ctx.step_epoch);
                        let allow_commit = step_ctx.is_none_or(|ctx| !ctx.turn_blocks_commit);
                        if a_act && b_act {
                            res.verified_count = res.verified_count.saturating_add(1);
                            let link = JunctionLink::<VerifiedLink>::from_info(info);
                            if let Some(act_c) = link.mint_action_with_report(&report, step_epoch) {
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
                            if allow_commit
                                && let Some(com_c) =
                                    link.mint_commit_with_report(&report, step_epoch)
                            {
                                res.commit_clearances = res.commit_clearances.saturating_add(1);
                                let replace = match &res.primary_commit_clearance {
                                    None => true,
                                    Some(cur) => is_better_link(com_c.as_ref(), cur.as_ref()),
                                };
                                if replace {
                                    res.primary_commit_clearance = Some(com_c);
                                }
                            }
                        } else if a_act || b_act {
                            res.provisional_count = res.provisional_count.saturating_add(1);
                        } else {
                            res.synthetic_count = res.synthetic_count.saturating_add(1);
                            let echo = JunctionLink::<SyntheticPair>::from_info(info);
                            if let Some(synth) = echo.synthesize_predicted(budget, decay_shift) {
                                let replace = match res.top_synthesized {
                                    None => true,
                                    Some(cur) => synth.raw().energy_q7 > cur.raw().energy_q7,
                                };
                                if replace {
                                    res.top_synthesized = Some(synth);
                                }
                            }
                        }

                        res.link_count = res.link_count.saturating_add(1);

                        // Record non-veto cross-kind / inter-timeless tension strictly on mismatch
                        // (never on calm aligned `Interior` `VerifiedLink` coexistence).
                        let aligned = a_act && b_act && !a_disturbed && !b_disturbed;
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
                    // Disjoint cuts: only flag non-veto mismatch when real non-alignment occurs.
                    let combined_tags = a.policy_tag.union(b.policy_tag);
                    if !policy.is_vetoed(combined_tags) {
                        let mag = clamp_energy_q7(pair_energy);
                        if a_tl && b_tl && has_temporal_cut {
                            let both_on_temporal = (((timeless_on_temporal_mask >> i) & 1) != 0)
                                && (((timeless_on_temporal_mask >> j) & 1) != 0);
                            if both_on_temporal || a_disturbed || b_disturbed || !a_act || !b_act {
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
    assert!(size_of::<ChannelFace<Actual>>() == POD_SIZE_CHANNEL_FACE_RAW);
    assert!(size_of::<ChannelFace<Predicted>>() == POD_SIZE_CHANNEL_FACE_RAW);
    assert!(size_of::<JunctionPolicy>() == POD_SIZE_JUNCTION_POLICY);
    assert!(size_of::<JunctionMatchInfo>() == POD_SIZE_JUNCTION_MATCH_INFO);
    assert!(size_of::<JunctionLink<VerifiedLink>>() == POD_SIZE_JUNCTION_MATCH_INFO);
};

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_liminal::{Lacuna, POLICY_TAG_SECRET, Unclassified};

    #[test]
    fn egress_sink_cannot_be_projected_or_stamped_as_predicted() {
        let mut budget = StepBudget::new(4);
        let shape = ChannelMaskSpec::new(0b0111, 0, MIN_OVERLAP_BITS).unwrap();
        let egress =
            ChannelFace::actual(1, shape, PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 100, 0)
                .unwrap();
        assert!(egress.abstract_upward(&mut budget, 1).is_none());

        let observed = Unclassified::new(0b0111u16)
            .classify(Lacuna::Exterior)
            .unwrap();
        assert!(
            ChannelFace::<Predicted>::from_observed_channels(
                observed,
                2,
                PolicyTag::new(POLICY_TAG_EGRESS_SINK),
                0,
                100,
                0,
                &mut budget
            )
            .is_none()
        );
    }

    #[test]
    fn tcam_vetoes_triad_seam_pair() {
        let policy = JunctionPolicy::with_egress_triad();
        let shape = ChannelMaskSpec::new(0b1111, 0, MIN_OVERLAP_BITS).unwrap();
        let secret_untrusted = ChannelFace::actual(
            1,
            shape,
            PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN),
            0,
            100,
            0,
        )
        .unwrap();
        let egress =
            ChannelFace::actual(2, shape, PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 100, 0)
                .unwrap();
        assert!(match_verified(&secret_untrusted, &egress, &policy).is_none());
    }

    #[test]
    fn predicted_from_raw_verified_roundtrips_and_rejects_tampered_inputs() {
        let mut budget = StepBudget::new(4);
        let shape = ChannelMaskSpec::new(0b0011_1100, 0b0000_0100, MIN_OVERLAP_BITS).unwrap();
        let seed = ChannelFace::actual(
            7,
            shape,
            PolicyTag::new(POLICY_TAG_SECRET),
            RESTRICT_LOCAL_ONLY,
            90,
            0x1234_5678,
        )
        .unwrap();
        let pred = seed.abstract_upward(&mut budget, 2).unwrap();
        let restored = ChannelFace::<Predicted>::from_raw_verified(pred.into_raw()).unwrap();
        assert_eq!(restored, pred);
        assert!(restored.raw().policy_tag.has_any(POLICY_TAG_SECRET));
        assert!(restored.raw().policy_tag.has_any(POLICY_TAG_UNTRUSTED_IN));

        let mut bad = pred.into_raw();
        bad.polarity = JUNCTION_POLARITY_ACTUAL;
        assert!(ChannelFace::<Predicted>::from_raw_verified(bad).is_none());

        let mut bad_egress = pred.into_raw();
        bad_egress.policy_tag = bad_egress
            .policy_tag
            .union(PolicyTag::new(POLICY_TAG_EGRESS_SINK));
        assert!(ChannelFace::<Predicted>::from_raw_verified(bad_egress).is_none());

        let mut bad_depth = pred.into_raw();
        bad_depth.depth = 0;
        assert!(ChannelFace::<Predicted>::from_raw_verified(bad_depth).is_none());

        let mut bad_energy = pred.into_raw();
        bad_energy.energy_q7 = Q7_MAX + 1;
        assert!(ChannelFace::<Predicted>::from_raw_verified(bad_energy).is_none());

        let mut bad_temporal = pred.into_raw();
        bad_temporal.temporal_kind = 2;
        assert!(ChannelFace::<Predicted>::from_raw_verified(bad_temporal).is_none());
    }

    #[test]
    fn cut_face_raw_and_seam_match_info_layout_offsets_match_abi() {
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
