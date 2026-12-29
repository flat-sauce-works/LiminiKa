// name: adapters/shadow/src/signal.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Colorless `Lacuna` 4-way observation classification, neutral external score hook, synchronous
//! WASM-compatible external context injection port, and named-mask local frame composition
//! (`0 float`, `0` OS I/O, `0 unsafe`).

use liminika_liminal::{
    Lacuna, POLICY_TAG_KNOWN_MASK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET,
    POLICY_TAG_UNTRUSTED_IN, Q7_FAULT_BIT, Q7_MAX, Q7_UNIT, Q15_UNIT, RESTRICT_KNOWN_MASK,
    RESTRICT_PINNED, ScopeFrame, ScopeMasks, Unclassified, propagate_upward,
    restrict_blocks_egress,
};

use crate::error::ShadowSearchError;
use crate::lineage::{RouteLineage, SealedConstraintHandle};

/// Colorless integer external scoring slot attached to an [`ObservationSignal`] (defaults to
/// neutral `0`, leaving search ranking unaffected unless an upper layer supplies a pure-integer
/// preference delta).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ExternalScoreSlot {
    /// Signed integer cost adjustment added saturatingly to candidate cost (`0` = neutral).
    pub delta_cost: i32,
    /// Confidence weight in Q0.7 (`0..=128`; `0` = absent/neutral).
    pub confidence_q7: u8,
    /// Opaque fixed-width tag reserved for future statistical/Pareto evaluators (`0` = default).
    pub signal_tag: u16,
}

impl ExternalScoreSlot {
    /// Neutral zero-effect external score slot.
    pub const NEUTRAL: Self = Self {
        delta_cost: 0,
        confidence_q7: 0,
        signal_tag: 0,
    };

    /// Validates fixed-point bounds (`confidence_q7 <= Q7_UNIT`).
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.confidence_q7 <= Q7_UNIT
    }

    /// Applies `delta_cost` to `base_cost` with saturating integer arithmetic when
    /// `confidence_q7 > 0`, returning `base_cost` unchanged when neutral.
    #[inline(always)]
    #[must_use]
    pub const fn apply_to_cost(self, base_cost: u32) -> u32 {
        if self.confidence_q7 == 0 || self.delta_cost == 0 {
            return base_cost;
        }
        if self.delta_cost >= 0 {
            base_cost.saturating_add(self.delta_cost as u32)
        } else {
            base_cost.saturating_sub(self.delta_cost.unsigned_abs())
        }
    }
}

/// Deterministic four-way routing directive in exact 1:1 bijection with `Lv.0` [`Lacuna`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RouteDirective {
    /// `Lacuna::Interior`: confirmed low-friction shared anchor.
    ConfirmSharedAnchor = 1,
    /// `Lacuna::Exterior`: non-zero boundary friction warranting width-bounded branch expansion.
    ExpandBranches = 2,
    /// `Lacuna::Unobserved`: missing observation triggering optional external context injection.
    RequestExternalContext = 0,
    /// `Lacuna::Undefined`: invariant fault requiring immediate fail-closed pruning.
    PruneViolation = 3,
}

impl RouteDirective {
    /// Projects a [`Lacuna`] classification into its exact [`RouteDirective`].
    #[inline(always)]
    #[must_use]
    pub const fn from_lacuna(lacuna: Lacuna) -> Self {
        match lacuna {
            Lacuna::Unobserved => Self::RequestExternalContext,
            Lacuna::Interior => Self::ConfirmSharedAnchor,
            Lacuna::Exterior => Self::ExpandBranches,
            Lacuna::Undefined => Self::PruneViolation,
        }
    }

    /// Returns the governing [`Lacuna`] value for this directive.
    #[inline(always)]
    #[must_use]
    pub const fn lacuna(self) -> Lacuna {
        match self {
            Self::RequestExternalContext => Lacuna::Unobserved,
            Self::ConfirmSharedAnchor => Lacuna::Interior,
            Self::ExpandBranches => Lacuna::Exterior,
            Self::PruneViolation => Lacuna::Undefined,
        }
    }
}

/// Domain-agnostic pure-integer observation signal evaluated against a boundary deadband.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ObservationSignal {
    /// 4x8-bit locality-preserving neighborhood signature.
    pub locality_sig: u32,
    /// Instantaneous pressure excess in Q0.15 (`0..=32768`).
    pub pressure_q15: u16,
    /// Conflict intensity in Q0.7 (`0..=127`; bit 7 set triggers fail-closed `Undefined`).
    pub conflict_q7: u8,
    /// Scarcity deficit in Q0.7 (`0..=128`).
    pub deficit_q7: u8,
    /// Signal confidence in Q0.7 (`0..=128`).
    pub confidence_q7: u8,
    /// `true` when an observation was actually captured; `false` yields `Lacuna::Unobserved`.
    pub observed: bool,
    /// Effective 8-bit `PolicyTag` bitmask.
    pub policy_tag: u8,
    /// Upward-taintable restriction bits (`RESTRICT_*`).
    pub restrict_mask: u8,
    /// Explicit external fault latch (`true` => immediate `Lacuna::Undefined`).
    pub external_fault: bool,
    /// Colorless optional external integer score adjustment (default [`ExternalScoreSlot::NEUTRAL`]).
    pub external_score: ExternalScoreSlot,
}

impl ObservationSignal {
    /// Returns an inert [`Lacuna::Unobserved`] signal with neutral external score.
    #[inline(always)]
    #[must_use]
    pub const fn unobserved(locality_sig: u32) -> Self {
        Self {
            locality_sig,
            pressure_q15: 0,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7: 0,
            observed: false,
            policy_tag: 0,
            restrict_mask: 0,
            external_fault: false,
            external_score: ExternalScoreSlot::NEUTRAL,
        }
    }

    /// Returns a clean observed public signal with zero friction and neutral external score.
    #[inline(always)]
    #[must_use]
    pub const fn interior(locality_sig: u32, confidence_q7: u8) -> Self {
        Self {
            locality_sig,
            pressure_q15: 0,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7,
            observed: true,
            policy_tag: 0,
            restrict_mask: 0,
            external_fault: false,
            external_score: ExternalScoreSlot::NEUTRAL,
        }
    }

    /// Returns `true` iff every fixed-point bound and known flag mask is structurally legal.
    ///
    /// Note that `external_fault == true` remains structurally valid as a reported fault (it
    /// classifies as [`Lacuna::Undefined`]), whereas out-of-range fixed-point numbers or unknown
    /// tag bits fail validation.
    #[inline(always)]
    #[must_use]
    pub const fn is_structurally_valid(&self) -> bool {
        self.pressure_q15 <= Q15_UNIT
            && self.conflict_q7 <= Q7_MAX
            && self.deficit_q7 <= Q7_UNIT
            && self.confidence_q7 <= Q7_UNIT
            && (self.policy_tag & !POLICY_TAG_KNOWN_MASK) == 0
            && (self.restrict_mask & !RESTRICT_KNOWN_MASK) == 0
            && self.external_score.is_valid()
    }

    /// Returns `true` when this signal carries `SECRET`, `LOCAL_ONLY`, or egress-blocking
    /// restrictions (`NO_EGRESS` / `LOCAL_ONLY`), disqualifying it from [`crate::PublicShadowTree`].
    #[inline(always)]
    #[must_use]
    pub const fn is_confidential(&self) -> bool {
        (self.policy_tag & (POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY)) != 0
            || restrict_blocks_egress(self.restrict_mask)
    }

    /// Stamps `POLICY_TAG_UNTRUSTED_IN` onto this public signal so downstream `Lv.1` junctions and
    /// `SealedConstraintHandle` guards treat external ingress as untrusted fail-closed.
    #[inline(always)]
    #[must_use]
    pub const fn with_untrusted_in(mut self) -> Self {
        self.policy_tag |= POLICY_TAG_UNTRUSTED_IN;
        self
    }

    /// Returns `true` when `POLICY_TAG_UNTRUSTED_IN` is set on this signal.
    #[inline(always)]
    #[must_use]
    pub const fn is_untrusted_in(&self) -> bool {
        (self.policy_tag & POLICY_TAG_UNTRUSTED_IN) != 0
    }

    /// Classifies this signal through `Lv.0` [`Unclassified`] into `(Lacuna, RouteDirective)`.
    ///
    /// Pressure in Q0.15 is mapped into Q0.7 (`pressure_q15 >> 8`, in `0..=128`) and combined via
    /// `max` with `conflict_q7` and `deficit_q7` so any elevated friction axis promotes cleanly
    /// to [`Lacuna::Exterior`] without floating-point arithmetic.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::InvalidSignal`] when structural fixed-point or reserved-bit
    /// invariants fail (for callers needing strict wire admission; `external_fault` returns
    /// `Ok((Lacuna::Undefined, RouteDirective::PruneViolation))`).
    #[inline]
    pub fn classify(
        &self,
        eps_interior_q7: u8,
    ) -> Result<(Lacuna, RouteDirective), ShadowSearchError> {
        if !self.is_structurally_valid() || (eps_interior_q7 & Q7_FAULT_BIT) != 0 {
            return Err(ShadowSearchError::InvalidSignal);
        }
        let carrier = Unclassified::new(*self);
        let pressure_q7 = (self.pressure_q15 >> 8) as u8;
        let max_friction_q7 = {
            let m0 = if self.conflict_q7 >= self.deficit_q7 {
                self.conflict_q7
            } else {
                self.deficit_q7
            };
            if m0 >= pressure_q7 { m0 } else { pressure_q7 }
        };
        let lacuna = if self.external_fault {
            Lacuna::Undefined
        } else if !self.observed {
            Lacuna::Unobserved
        } else {
            let delta = max_friction_q7.min(Q7_MAX);
            Lacuna::from_q7(true, delta, eps_interior_q7)
        };
        // Exercise the Lv.0 Unclassified -> Clearance<Observed> boundary gate cleanly.
        let final_lacuna = match carrier.classify(lacuna) {
            Ok(_cleared) => lacuna,
            Err(_) => lacuna,
        };
        Ok((final_lacuna, RouteDirective::from_lacuna(final_lacuna)))
    }
}

/// Read-only synchronous query delivered to [`ContextProvider`] whenever a candidate branch
/// classifies as [`Lacuna::Unobserved`] (information gap).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContextInjectionQuery {
    /// Current parent route lineage.
    pub parent_lineage: RouteLineage,
    /// Target child slot index (`0..=3`).
    pub slot_index: u8,
    /// Candidate locality signature.
    pub locality_sig: u32,
    /// Base directed port masks of the candidate.
    pub scope_masks: ScopeMasks,
    /// Remaining node slots available in the active search budget.
    pub remaining_nodes: u16,
    /// Opaque initial constraint handle ID (`0` when no handle is attached).
    pub constraint_handle_id: u64,
    /// `true` iff the query originates from a [`crate::ConfinedShadowTree`].
    pub confined_zone: bool,
}

/// Colorless context frame returned synchronously by [`ContextProvider::provide_context`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InjectedContextFrame {
    /// Opaque 32-bit `Pathless` provenance digest folded into [`RouteLineage`].
    pub frame_digest: u32,
    /// Updated observation signal after injecting external state or context.
    pub resolved_signal: ObservationSignal,
    /// Additional pure-integer evaluation cost incurred by this injection.
    pub added_cost: u32,
    /// Additional named port masks OR-composed onto the candidate's local [`ScopeFrame`].
    pub scope_overlay: ScopeMasks,
}

/// Synchronous, WASM-compatible, zero-OS-I/O port allowing external context or retained-state
/// providers to resolve [`Lacuna::Unobserved`] gaps on demand during tree expansion.
pub trait ContextProvider: Send + Sync {
    /// Resolves an [`Lacuna::Unobserved`] information gap, returning `Some(InjectedContextFrame)`
    /// when external context is available or `None` to leave the candidate `Unobserved`.
    fn provide_context(&self, query: &ContextInjectionQuery) -> Option<InjectedContextFrame>;
}

/// Default no-op [`ContextProvider`] that injects zero external frames.
#[derive(Debug, Clone, Copy, Default)]
pub struct NullContextProvider;

impl ContextProvider for NullContextProvider {
    #[inline(always)]
    fn provide_context(&self, _query: &ContextInjectionQuery) -> Option<InjectedContextFrame> {
        None
    }
}

/// Input specification describing one candidate frame prior to local-frame composition and
/// zone-monotonic tree admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LocalFrameSpec {
    /// Named directed port masks (`ScopeFrame::from_masks` is used internally).
    pub scope_masks: ScopeMasks,
    /// Pure-integer observation signal.
    pub signal: ObservationSignal,
    /// Base pure-integer evaluation cost before external score and injection adjustments.
    pub base_cost: u32,
    /// Marks this candidate as a mandatory security guard slot (`required_mask` in `Lv.0`
    /// `Shadow`). Must be reserved strictly for real security constraints, never weak avoidance.
    pub is_required_guard: bool,
    /// Marks a real security rejection (`SHADOW_BRANCH_FLAG_VETOED`).
    pub is_vetoed: bool,
    /// Marks an explicitly masked/excluded slot (`SHADOW_BRANCH_FLAG_MASKED`).
    pub is_masked: bool,
    /// Marks a candidate with weak/ungrounded evidence; demotes cleanly to `Lacuna::Unobserved`
    /// so `Interior > Exterior > Unobserved` outranks it without setting `VETOED`.
    pub weak_evidence: bool,
}

impl LocalFrameSpec {
    /// Composes `self` with an optional [`InjectedContextFrame`], returning the composed
    /// [`ScopeFrame`], effective [`ObservationSignal`], effective cost, and optional injection
    /// provenance digest.
    #[inline]
    #[must_use]
    pub(crate) fn compose_with(
        &self,
        injected: Option<InjectedContextFrame>,
    ) -> (ScopeFrame, ObservationSignal, u32, Option<u32>) {
        match injected {
            Some(ctx) => {
                let merged_masks = ScopeMasks {
                    focal: self.scope_masks.focal | ctx.scope_overlay.focal,
                    read: self.scope_masks.read | ctx.scope_overlay.read,
                    write: self.scope_masks.write | ctx.scope_overlay.write,
                };
                let scope = ScopeFrame::from_masks(merged_masks);
                // Monotonic upward taint propagation: ContextProvider injection can
                // never strip base UNTRUSTED_IN, SECRET, LOCAL_ONLY, NO_EGRESS, EPHEMERAL, or
                // external_fault markers from `self.signal`.
                let mut merged_signal = ctx.resolved_signal;
                merged_signal.policy_tag |= self.signal.policy_tag;
                let pinned =
                    (self.signal.restrict_mask | merged_signal.restrict_mask) & RESTRICT_PINNED;
                merged_signal.restrict_mask =
                    propagate_upward(self.signal.restrict_mask, merged_signal.restrict_mask)
                        | pinned;
                merged_signal.external_fault |= self.signal.external_fault;
                let cost = merged_signal
                    .external_score
                    .apply_to_cost(self.base_cost.saturating_add(ctx.added_cost));
                (scope, merged_signal, cost, Some(ctx.frame_digest))
            }
            None => {
                let scope = ScopeFrame::from_masks(self.scope_masks);
                let cost = self.signal.external_score.apply_to_cost(self.base_cost);
                (scope, self.signal, cost, None)
            }
        }
    }
}

/// Composed local frame combining root/parent [`RouteLineage`], validated [`ScopeFrame`], and
/// optional [`SealedConstraintHandle`] activation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ComposedLocalFrame {
    /// Fixed-width `Pathless` route lineage for this local frame.
    pub lineage: RouteLineage,
    /// Composed 8-byte `Lv.0` [`ScopeFrame`] constructed strictly via `ScopeFrame::from_masks`.
    pub scope: ScopeFrame,
    /// Effective [`ObservationSignal`] after any external context injection.
    pub signal: ObservationSignal,
    /// Resulting [`Lacuna`] classification.
    pub lacuna: Lacuna,
    /// Resulting [`RouteDirective`] in 1:1 bijection with `lacuna`.
    pub directive: RouteDirective,
    /// Pure-integer effective cost after external score and injection adjustments.
    pub effective_cost: u32,
}

impl ComposedLocalFrame {
    /// Builds a root [`ComposedLocalFrame`] from `spec`, `constraint`, and `eps_interior_q7`.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::InvalidSignal`] if `spec.signal` or `eps_interior_q7` is
    /// invalid.
    #[inline]
    pub fn compose_root(
        spec: &LocalFrameSpec,
        constraint: Option<SealedConstraintHandle>,
        eps_interior_q7: u8,
    ) -> Result<Self, ShadowSearchError> {
        let (mut lacuna, _) = spec.signal.classify(eps_interior_q7)?;
        if spec.weak_evidence && lacuna.observed() {
            lacuna = Lacuna::Unobserved;
        }
        let directive = RouteDirective::from_lacuna(lacuna);
        let (scope, signal, effective_cost, _) = spec.compose_with(None);
        let lineage = RouteLineage::root(signal.locality_sig, constraint);
        Ok(Self {
            lineage,
            scope,
            signal,
            lacuna,
            directive,
            effective_cost,
        })
    }
}
