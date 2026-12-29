// name: adapters/shadow/src/decision.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-integer speculative single-branch continuation vs. bounded single-pass synthesis
//! arbitration (`0 float`, `0` OS I/O, strict exclusion of rejected/aborted branches).
//!
//! [`ConfinedContinuationPlan`] exposes no conversion into [`PublicContinuationPlan`] (`E0277`):
//!
//! ```compile_fail,E0277
//! use liminika_shadow::{ConfinedContinuationPlan, PublicContinuationPlan};
//!
//! fn leak(plan: ConfinedContinuationPlan) -> PublicContinuationPlan {
//!     plan.into()
//! }
//! ```

use core::fmt;

use liminika_liminal::{
    ConfinedShadowVerdict, Lacuna, PublicShadowVerdict, SHADOW_MAX_BRANCHES, ShadowStatus,
    scrub_slot_in_place,
};

use crate::budget::ExpansionBudget;
use crate::error::ShadowSearchError;
use crate::tree::{ConfinedFrontier, FrontierCandidate, NodeId, PublicFrontier};

/// Cause for selecting bounded single-pass synthesis over speculative single-branch continuation.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SynthesisReason {
    /// Two or more surviving legal candidates fell within `budget.early_stop_margin`.
    CloseCompetition = 1,
    /// Leading surviving candidate remained in `Lacuna::Exterior` friction with surviving peers.
    ExteriorFriction = 2,
}

/// Fail-closed halt cause when zero legal candidates can proceed.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HaltReason {
    /// Frontier contained zero active slots (`ShadowStatus::Skip`).
    NoSurvivingCandidates = 1,
    /// A required security guard or every active candidate faulted/vetoed (`Undefined`).
    RequiredGuardRejected = 2,
    /// Every active candidate was explicitly masked (`Evaluated(Unobserved)` with no winner).
    AllMasked = 3,
}

/// Pure-integer continuation directive over a validated width-4 frontier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContinuationAction {
    /// Zero-synthesis-overhead continuation on the clear winning candidate.
    SpeculativeContinue {
        /// Winning frontier slot (`0..=3`).
        winner_slot: u8,
        /// Winning tree [`NodeId`].
        winner_node: NodeId,
        /// Packed 32-bit `Pathless` `branch_tag`.
        branch_tag: u32,
        /// Integer cost advantage over the closest surviving legal runner-up (`u32::MAX` when lone).
        cost_margin: u32,
    },
    /// Bounded single-pass synthesis strictly over surviving legal candidates (`2..=4`).
    /// Pruned, undefined, vetoed, and masked branches are excluded by construction.
    BoundedSynthesis {
        /// Surviving legal frontier slot indices in ranked order (`Some` for `0..input_count`).
        input_slots: [Option<u8>; SHADOW_MAX_BRANCHES],
        /// Exact number of surviving legal candidates fed to synthesis (`2..=4`).
        input_count: u8,
        /// Cause for requesting bounded synthesis.
        reason: SynthesisReason,
    },
    /// Fail-closed halt with zero execution.
    HaltFailClosed {
        /// Deterministic halt cause.
        reason: HaltReason,
    },
}

/// Public-zone continuation plan paired with its `Lv.0` [`PublicShadowVerdict`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PublicContinuationPlan {
    /// Underlying `Lv.0` width-4 convergence verdict.
    pub verdict: PublicShadowVerdict,
    /// Selected continuation or bounded synthesis action.
    pub action: ContinuationAction,
}

/// Confined-zone continuation plan (Move-only, redacted `Debug`, zero conversion into
/// [`PublicContinuationPlan`]).
pub struct ConfinedContinuationPlan {
    verdict: ConfinedShadowVerdict,
    action: ContinuationAction,
}

impl ConfinedContinuationPlan {
    /// Borrows the redacted `Lv.0` [`ConfinedShadowVerdict`].
    #[inline(always)]
    #[must_use]
    pub const fn verdict(&self) -> &ConfinedShadowVerdict {
        &self.verdict
    }

    /// Returns the selected [`ContinuationAction`].
    #[inline(always)]
    #[must_use]
    pub const fn action(&self) -> ContinuationAction {
        self.action
    }
}

impl Drop for ConfinedContinuationPlan {
    fn drop(&mut self) {
        self.verdict.zero_scrub();
        // Overwrite every enum variant payload explicitly so switching to the smaller
        // `HaltFailClosed` variant cannot leave residual `SpeculativeContinue` or
        // `BoundedSynthesis` payload bytes behind the discriminant.
        scrub_slot_in_place(
            &mut self.action,
            ContinuationAction::SpeculativeContinue {
                winner_slot: 0,
                winner_node: NodeId::ROOT,
                branch_tag: 0,
                cost_margin: 0,
            },
        );
        scrub_slot_in_place(
            &mut self.action,
            ContinuationAction::BoundedSynthesis {
                input_slots: [Some(0); SHADOW_MAX_BRANCHES],
                input_count: 0,
                reason: SynthesisReason::CloseCompetition,
            },
        );
        scrub_slot_in_place(
            &mut self.action,
            ContinuationAction::HaltFailClosed {
                reason: HaltReason::NoSurvivingCandidates,
            },
        );
    }
}

impl fmt::Debug for ConfinedContinuationPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedContinuationPlan([REDACTED])")
    }
}

#[inline(always)]
const fn lacuna_pref(lacuna: Lacuna) -> u8 {
    match lacuna {
        Lacuna::Interior => 3,
        Lacuna::Exterior => 2,
        Lacuna::Unobserved => 1,
        Lacuna::Undefined => 0,
    }
}

#[inline(always)]
const fn is_stronger_runner_up(cand: &FrontierCandidate, prev: &FrontierCandidate) -> bool {
    let rc = lacuna_pref(cand.lacuna);
    let rp = lacuna_pref(prev.lacuna);
    if rc != rp {
        return rc > rp;
    }
    cand.effective_cost < prev.effective_cost
}

fn decide_action_from_verdict(
    slots: &[Option<FrontierCandidate>; SHADOW_MAX_BRANCHES],
    status: ShadowStatus,
    selected_slot: Option<u8>,
    why_rejected_mask: u8,
    budget: &ExpansionBudget,
) -> ContinuationAction {
    if status == ShadowStatus::Skip {
        return ContinuationAction::HaltFailClosed {
            reason: HaltReason::NoSurvivingCandidates,
        };
    }
    if status == ShadowStatus::Undefined {
        return ContinuationAction::HaltFailClosed {
            reason: HaltReason::RequiredGuardRejected,
        };
    }
    let Some(winner_slot) = selected_slot else {
        return ContinuationAction::HaltFailClosed {
            reason: HaltReason::AllMasked,
        };
    };
    let Some(winner) = slots[winner_slot as usize] else {
        return ContinuationAction::HaltFailClosed {
            reason: HaltReason::NoSurvivingCandidates,
        };
    };

    // Collect strictly surviving legal candidates (never rejected by why_rejected_mask, never
    // Undefined, never vetoed, never masked).
    let mut legal_slots = [None; SHADOW_MAX_BRANCHES];
    let mut legal_count = 0usize;
    legal_slots[0] = Some(winner_slot);
    legal_count += 1;

    let mut closest_runner_up: Option<FrontierCandidate> = None;
    for (s, slot_opt) in slots.iter().enumerate() {
        if s as u8 == winner_slot || ((why_rejected_mask >> s) & 1) != 0 {
            continue;
        }
        let Some(cand) = *slot_opt else {
            continue;
        };
        if cand.lacuna == Lacuna::Undefined || cand.is_vetoed || cand.is_masked {
            continue;
        }
        legal_slots[legal_count] = Some(s as u8);
        legal_count += 1;
        closest_runner_up = match closest_runner_up {
            None => Some(cand),
            Some(prev) => {
                if is_stronger_runner_up(&cand, &prev) {
                    Some(cand)
                } else {
                    Some(prev)
                }
            }
        };
    }

    // Sort surviving runner-up slots `1..legal_count` in ranked order so
    // `BoundedSynthesis::input_slots` matches its documented total-order contract.
    let mut a = 2usize;
    while a < legal_count {
        let key_slot = legal_slots[a];
        let mut b = a;
        while b > 1 {
            let (Some(prev_s), Some(curr_s)) = (legal_slots[b - 1], key_slot) else {
                break;
            };
            let (Some(prev_c), Some(curr_c)) = (
                slots[prev_s as usize].as_ref(),
                slots[curr_s as usize].as_ref(),
            ) else {
                break;
            };
            let curr_before = is_stronger_runner_up(curr_c, prev_c)
                || (!is_stronger_runner_up(prev_c, curr_c) && curr_s < prev_s);
            if curr_before {
                legal_slots[b] = legal_slots[b - 1];
                b -= 1;
            } else {
                break;
            }
        }
        legal_slots[b] = key_slot;
        a += 1;
    }

    let synthesis_allowed = budget.width >= 2 && budget.max_chunks >= 2 && legal_count >= 2;
    let Some(runner_up) = closest_runner_up else {
        return ContinuationAction::SpeculativeContinue {
            winner_slot,
            winner_node: winner.node_id,
            branch_tag: winner.branch_tag,
            cost_margin: u32::MAX,
        };
    };

    let cost_margin = runner_up
        .effective_cost
        .saturating_sub(winner.effective_cost);
    if !synthesis_allowed {
        return ContinuationAction::SpeculativeContinue {
            winner_slot,
            winner_node: winner.node_id,
            branch_tag: winner.branch_tag,
            cost_margin,
        };
    }

    if winner.lacuna == Lacuna::Exterior {
        return ContinuationAction::BoundedSynthesis {
            input_slots: legal_slots,
            input_count: legal_count as u8,
            reason: SynthesisReason::ExteriorFriction,
        };
    }
    // Both tied/close Interior and tied/close Unobserved candidates enter bounded
    // synthesis instead of silently guessing slot 0 via SpeculativeContinue.
    if ((winner.lacuna == Lacuna::Interior && runner_up.lacuna == Lacuna::Interior)
        || (winner.lacuna == Lacuna::Unobserved && runner_up.lacuna == Lacuna::Unobserved))
        && cost_margin < budget.early_stop_margin
    {
        return ContinuationAction::BoundedSynthesis {
            input_slots: legal_slots,
            input_count: legal_count as u8,
            reason: SynthesisReason::CloseCompetition,
        };
    }

    ContinuationAction::SpeculativeContinue {
        winner_slot,
        winner_node: winner.node_id,
        branch_tag: winner.branch_tag,
        cost_margin,
    }
}

/// Evaluates `frontier` via `Lv.0` [`liminika_liminal::PublicShadowFrame`] and decides between
/// speculative single-branch continuation and bounded single-pass synthesis.
///
/// # Errors
/// Returns [`ShadowSearchError::InvalidBudget`] or [`ShadowSearchError::ShadowFrame`] on invalid
/// inputs.
pub fn decide_public_continuation(
    frontier: &PublicFrontier,
    budget: &ExpansionBudget,
) -> Result<PublicContinuationPlan, ShadowSearchError> {
    budget.validate()?;
    let verdict = frontier.evaluate_lv0()?;
    let action = decide_action_from_verdict(
        frontier.slots(),
        verdict.status(),
        verdict.selected_slot(),
        verdict.why_rejected_mask(),
        budget,
    );
    Ok(PublicContinuationPlan { verdict, action })
}

/// Evaluates `frontier` via `Lv.0` [`liminika_liminal::ConfinedShadowFrame`] and decides between
/// speculative single-branch continuation and bounded single-pass synthesis inside the confined
/// zone.
///
/// # Errors
/// Returns [`ShadowSearchError::InvalidBudget`] or [`ShadowSearchError::ShadowFrame`] on invalid
/// inputs.
pub fn decide_confined_continuation(
    frontier: &ConfinedFrontier,
    budget: &ExpansionBudget,
) -> Result<ConfinedContinuationPlan, ShadowSearchError> {
    budget.validate()?;
    let verdict = frontier.evaluate_lv0()?;
    let action = decide_action_from_verdict(
        frontier.slots(),
        verdict.status(),
        verdict.selected_slot(),
        verdict.why_rejected_mask(),
        budget,
    );
    Ok(ConfinedContinuationPlan { verdict, action })
}
