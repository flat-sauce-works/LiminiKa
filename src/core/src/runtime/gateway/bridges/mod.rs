// name: src/core/src/runtime/gateway/bridges/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Distributed `impl` blocks integrating Lv.1-Lv.3 types (`ResidualAdapterEngine`,
//! `EnvelopeState`, `StigmergicSubstrate`, `PhaseAnchorRecord`, `CognitiveTrajectoryLedger`,
//! `CognitiveCircuitBank`, `PointerTrail`, and `EntropyController`) with Lv.4 Gateway/Signal
//! contracts.

use super::*;
use crate::drivers::EnvelopeState;
use crate::foundation::{
    ATTRACTOR_SLOT_ID_MASK, AlignedSlice32, AlignedSliceMut32, TaggedPtr, pack_action_slot_tag,
};
use crate::liminal::LmnkResult;
use crate::stigmergy::{PointerTrail, ResidualAdapterEngine, SubstrateStepReport};

mod anchor_bridge;
mod ledger_bridge;
mod substrate_bridge;

pub use substrate_bridge::SandboxLifecycleInput;

impl ResidualAdapterEngine {
    /// Applies norm-adaptive fused Rank-1 residual injection driven by `frame`.
    ///
    /// # Errors
    /// Propagates any validation or numerical singularity error from [`apply_gateway_frame_rank1_hidden_fused`].
    #[inline]
    pub fn apply_gateway_frame_rank1_hidden_fused(
        &self,
        frame: &GatewayFrame,
        y_out: &mut AlignedSliceMut32<'_, f32>,
        x_in: &AlignedSlice32<'_, f32>,
        u_vec: &AlignedSlice32<'_, f32>,
        v_vec: &AlignedSlice32<'_, f32>,
    ) -> LmnkResult<f32> {
        apply_gateway_frame_rank1_hidden_fused(frame, y_out, x_in, u_vec, v_vec)
    }
}

impl EnvelopeState {
    /// Physical `pinned` isolation barrier executed without branching after modulation of `ego_frame`.
    ///
    /// - Under `unobserved_locked != 0` or `irreversible_step_lock != 0`, returns `*baseline_frame`.
    /// - Always preserves every `pinned_action_mode_mask` bit from `baseline_frame` and blocks
    ///   slot overrides away from any `pinned_slot_mask` slot.
    #[inline]
    pub fn enforce_pinned_isolation_branchless(
        &self,
        baseline_frame: &GatewayFrame,
        ego_frame: &mut GatewayFrame,
    ) {
        let (full_lock, eff_slot, eff_modes) = self.isolate_slot_and_modes_branchless(
            baseline_frame.dominant_slot,
            baseline_frame.action_mode_flags,
            ego_frame.dominant_slot,
            ego_frame.action_mode_flags,
        );
        if full_lock {
            *ego_frame = *baseline_frame;
            return;
        }

        ego_frame.dominant_slot = eff_slot;
        ego_frame.action_mode_flags = eff_modes;

        let ptr_tag = pack_action_slot_tag(
            ego_frame.dominant_slot & ATTRACTOR_SLOT_ID_MASK,
            ego_frame.action_mode_flags,
        );
        ego_frame.frame_flags = u16::from(ptr_tag);
        ego_frame.tagged_ptr = TaggedPtr::pack(
            ego_frame.mapped_section_offset48,
            ptr_tag,
            ego_frame.mean_phase_tag_q7,
        )
        .raw();
    }
}

/// Composable receptor trait invoked by [`crate::stigmergy::StigmergicSubstrate`] when Swarm consensus and
/// mapped-storage attractor pull elevate a pointer trail's stigmergic pheromone density across an action regime.
///
/// Instead of writing ad-hoc `if/else` semantic branches, external or Cold-Path capabilities (such as
/// asynchronous retrieval, mapped-storage prefetch, or macro-basin consolidation) implement
/// [`StigmergicReceptor`] and are composed into tuples `(ReceptorA, ReceptorB)` that react when
/// `report.target_slot`, `report.dominant_anchor_id`, and `report.action_decision()` cross the
/// physical stigmergic threshold.
pub trait StigmergicReceptor {
    /// Invoked when a [`SubstrateStepReport`] emerges from [`crate::stigmergy::StigmergicSubstrate`] with a
    /// non-passive [`crate::stigmergy::StigmergicActionDecision`].
    ///
    /// # Errors
    /// Returns a [`LmnkResult`] if the downstream receptor encounters an execution or capacity error.
    fn on_stigmergic_emergence(
        &mut self,
        frame: &GatewayFrame,
        report: &SubstrateStepReport,
        trail: &PointerTrail,
    ) -> LmnkResult<()>;
}

impl StigmergicReceptor for () {
    #[inline(always)]
    fn on_stigmergic_emergence(
        &mut self,
        _frame: &GatewayFrame,
        _report: &SubstrateStepReport,
        _trail: &PointerTrail,
    ) -> LmnkResult<()> {
        Ok(())
    }
}

impl<A: StigmergicReceptor, B: StigmergicReceptor> StigmergicReceptor for (A, B) {
    #[inline(always)]
    fn on_stigmergic_emergence(
        &mut self,
        frame: &GatewayFrame,
        report: &SubstrateStepReport,
        trail: &PointerTrail,
    ) -> LmnkResult<()> {
        self.0.on_stigmergic_emergence(frame, report, trail)?;
        self.1.on_stigmergic_emergence(frame, report, trail)
    }
}
