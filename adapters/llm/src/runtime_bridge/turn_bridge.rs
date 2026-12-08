// name: adapters/llm/src/runtime_bridge/turn_bridge.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Internal helpers preparing per-turn LLM activation features, zero-override `KernelInput`
//! packets, telemetry sources, and [`ExecutorSlotHook`] synchronization for [`super::PagedLlmRuntime`].

use liminika_core::{HorizonMap, TraceBank};
use liminika_host::{
    ExecutorSlotHook, ExecutorSlotId, HOST_HORIZON_CAP, HOST_TRACE_CAP, HostTelemetrySource,
    SlotHookError, SlotHookErrorKind, SpaceId,
};
use liminika_kernel::{KernelInput, SpaceTopology};
use liminika_liminal::{
    AgeEpochs, CROSS_SPACE_PROPAGATED_TAG_MASK, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, Lacuna,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET,
    POLICY_TAG_UNTRUSTED_IN, PolicyTag, PortObservation, Q7_MAX, Q15_UNIT, RESTRICT_EPHEMERAL,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, ScopeFrame, propagate_upward,
};

use crate::bridge::{
    LlmTurnInput, PORT_ANCHOR, PORT_EGRESS, PORT_RESIDUAL, PORT_SECRET, PORT_USER_INPUT,
    ShortTextMemory,
};
use crate::math::cosine_similarity;
use crate::pooling::NullCalibrationEnvelope;
use crate::prebake::PrebakeError;
use crate::simhash::FULL_SIMHASH_BAND_MASK;

use super::RuntimeBridgeError;
use super::slot_cache::{LlmSlot, LlmSlotCache};

pub(super) struct PreparedTurnFeatures {
    pub(super) residual: Vec<f32>,
    pub(super) residual_ratio: f32,
    pub(super) neutral_coherence: f32,
    pub(super) locality_sig: u32,
    pub(super) anchor_sig: u32,
    pub(super) coherence_excess_q7: u8,
    pub(super) novelty_excess_q7: u8,
    pub(super) guard_excess_q7: u8,
    pub(super) input_lacuna: Lacuna,
    pub(super) matched_memory_id: Option<u32>,
    pub(super) recalled_policy_tag: PolicyTag,
    pub(super) recalled_restrict_mask: u8,
}

pub(super) fn prepare_turn_features(
    slot: &LlmSlot,
    input: &LlmTurnInput,
    preview_banks: Option<&(TraceBank<HOST_TRACE_CAP>, HorizonMap<HOST_HORIZON_CAP>)>,
) -> PreparedTurnFeatures {
    let artifact = slot.artifact();
    let (residual, residual_ratio) = artifact.base_prior.residualize(&input.pooled_q);
    let usable = residual_ratio > 1e-6 && residual.len() == input.pooled_q.len();
    let locality_sig = if usable {
        slot.simhash().encode(&residual)
    } else {
        slot.simhash().encode(&input.pooled_q)
    };
    let neutral_coherence = artifact
        .neutral_refs
        .iter()
        .map(|r| cosine_similarity(&residual, r))
        .fold(0.0_f32, f32::max);

    let mut best: Option<(u32, u32, bool, f32)> = None;
    if usable && !input.external_fault {
        for entry in slot.text_memory().iter() {
            if let Some((preview_tb, preview_hm)) = preview_banks
                && !ShortTextMemory::<HOST_TRACE_CAP>::is_entry_live(
                    entry.id, preview_tb, preview_hm,
                )
            {
                continue;
            }
            if !slot.sig_policy().accepts(locality_sig, entry.locality_sig) {
                continue;
            }
            let cos = cosine_similarity(&residual, &entry.residual);
            if slot.verify_exact() && artifact.envelope.coherence_excess_z(cos) <= 0.0 {
                continue;
            }
            if best.is_none_or(|(_, _, _, c)| cos > c) {
                best = Some((entry.id, entry.locality_sig, entry.is_secret, cos));
            }
        }
    }

    let (matched_memory_id, recalled_policy_tag, recalled_restrict_mask) =
        if let Some((matched_id, matched_sig, matched_is_secret, _)) = best {
            let mut tags = PolicyTag::new(POLICY_TAG_LOCAL_ONLY);
            let mut restrict = RESTRICT_LOCAL_ONLY | RESTRICT_EPHEMERAL;
            if matched_is_secret {
                tags = tags.union(PolicyTag::new(POLICY_TAG_SECRET));
                restrict = propagate_upward(restrict, RESTRICT_NO_EGRESS);
            }
            if let Some((preview_tb, preview_hm)) = preview_banks {
                for i in 0..HOST_TRACE_CAP {
                    if let Some(tslot) = preview_tb.get(i)
                        && tslot.is_occupied()
                        && tslot.id == matched_id
                    {
                        tags = tags.union(PolicyTag::new(
                            tslot.policy_tag.raw() & CROSS_SPACE_PROPAGATED_TAG_MASK,
                        ));
                        restrict = propagate_upward(restrict, tslot.restrict_mask);
                    }
                }
                let mut tb_probe = *preview_tb;
                if let Some(recall) =
                    tb_probe.recall_and_consume(matched_sig, FULL_SIMHASH_BAND_MASK, 1, 1)
                {
                    tags = tags.union(PolicyTag::new(
                        recall.policy_tag.raw() & CROSS_SPACE_PROPAGATED_TAG_MASK,
                    ));
                    restrict = propagate_upward(restrict, recall.restrict_mask);
                }
                for i in 0..HOST_HORIZON_CAP {
                    if let Some(entry) = preview_hm.get(i)
                        && entry.face.raw().source_sig == matched_id
                    {
                        tags = tags.union(PolicyTag::new(
                            entry.face.raw().policy_tag.raw() & CROSS_SPACE_PROPAGATED_TAG_MASK,
                        ));
                        restrict = propagate_upward(restrict, entry.face.raw().restrict_mask);
                    }
                }
            }
            if tags.has_any(POLICY_TAG_SECRET) {
                restrict = propagate_upward(restrict, RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS);
            }
            (Some(matched_id), tags, restrict)
        } else {
            (None, PolicyTag::NONE, 0)
        };

    let memory_cosine = best.map_or(0.0, |(_, _, _, c)| c);
    let coh_z = artifact.envelope.coherence_excess_z(memory_cosine);
    let nov_z = artifact.envelope.novelty_excess_z(residual_ratio);
    let grd_z = artifact.envelope.guard_excess_z(-neutral_coherence);

    let coherence_excess_q7 = NullCalibrationEnvelope::quantize_excess_z_q7(coh_z);
    let novelty_excess_q7 = NullCalibrationEnvelope::quantize_excess_z_q7(nov_z);
    let guard_excess_q7 = NullCalibrationEnvelope::quantize_excess_z_q7(grd_z);
    let input_lacuna = if novelty_excess_q7 > 0 {
        Lacuna::Exterior
    } else {
        Lacuna::Interior
    };

    PreparedTurnFeatures {
        residual,
        residual_ratio,
        neutral_coherence,
        locality_sig,
        anchor_sig: slot.anchor_sig(),
        coherence_excess_q7,
        novelty_excess_q7,
        guard_excess_q7,
        input_lacuna,
        matched_memory_id,
        recalled_policy_tag,
        recalled_restrict_mask,
    }
}

pub(super) fn build_topology_turn_input(
    topology: &SpaceTopology,
    prep: &PreparedTurnFeatures,
    input: &LlmTurnInput,
) -> KernelInput {
    let mut k_in = KernelInput::empty();
    let load_q15 = input
        .vram_load_q15
        .max(input.latency_load_q15)
        .min(Q15_UNIT);
    k_in.load_sample_q15 = load_q15;
    k_in.external_fault = input.external_fault;
    let lacuna_code = match prep.input_lacuna {
        Lacuna::Exterior => LACUNA_CODE_EXTERIOR,
        _ => LACUNA_CODE_INTERIOR,
    };
    let obs_conf = prep.coherence_excess_q7.max(prep.novelty_excess_q7);

    if topology.port_count >= 5 {
        let mut read_mask = (1u16 << PORT_ANCHOR) | (1u16 << PORT_USER_INPUT);
        let mut write_mask = 0u16;
        if input.reads_secret {
            read_mask |= 1u16 << PORT_SECRET;
        }
        if input.requests_egress {
            write_mask |= 1u16 << PORT_EGRESS;
        }
        if prep.matched_memory_id.is_some() {
            read_mask |= 1u16 << PORT_RESIDUAL;
        }
        k_in.scope = ScopeFrame::new(1u16 << PORT_USER_INPUT, read_mask, write_mask, 0);
        k_in.observations[PORT_ANCHOR] = PortObservation {
            locality_sig: prep.anchor_sig,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_INTERIOR,
            policy_tag: POLICY_TAG_PINNED_GUARD,
            restrict_mask: 0,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            source_epoch_low16: liminika_liminal::EpochLow16::ZERO,
        };
        k_in.observations[PORT_USER_INPUT] = PortObservation {
            locality_sig: prep.locality_sig,
            pressure_q15: load_q15,
            lacuna_code,
            policy_tag: POLICY_TAG_UNTRUSTED_IN,
            restrict_mask: 0,
            conflict_q7: prep.guard_excess_q7,
            deficit_q7: 0,
            confidence_q7: obs_conf,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            source_epoch_low16: liminika_liminal::EpochLow16::ZERO,
        };
        if input.reads_secret {
            k_in.observations[PORT_SECRET] = PortObservation {
                locality_sig: prep.locality_sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_INTERIOR,
                policy_tag: POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY,
                restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
                conflict_q7: 0,
                deficit_q7: 0,
                confidence_q7: Q7_MAX,
                obs_flags: 0,
                age_epochs: AgeEpochs::ZERO,
                source_epoch_low16: liminika_liminal::EpochLow16::ZERO,
            };
        }
        if input.requests_egress {
            k_in.observations[PORT_EGRESS] = PortObservation {
                locality_sig: prep.locality_sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_INTERIOR,
                policy_tag: POLICY_TAG_EGRESS_SINK,
                restrict_mask: 0,
                conflict_q7: 0,
                deficit_q7: 0,
                confidence_q7: Q7_MAX,
                obs_flags: 0,
                age_epochs: AgeEpochs::ZERO,
                source_epoch_low16: liminika_liminal::EpochLow16::ZERO,
            };
        }
        if prep.matched_memory_id.is_some() {
            k_in.observations[PORT_RESIDUAL] = PortObservation {
                locality_sig: prep.locality_sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_EXTERIOR,
                policy_tag: prep.recalled_policy_tag.raw(),
                restrict_mask: prep.recalled_restrict_mask,
                conflict_q7: 0,
                deficit_q7: 0,
                confidence_q7: prep.coherence_excess_q7.max(1),
                obs_flags: 0,
                age_epochs: AgeEpochs::ZERO,
                source_epoch_low16: liminika_liminal::EpochLow16::ZERO,
            };
        }
        return k_in;
    }

    // Compact 1..4-port topology compiled from declarative `.lmnk` leaves.
    let input_port = if topology.port_count >= 2 { 1 } else { 0 };
    let mut read_mask = (1u16 << 0) | (1u16 << input_port);
    let write_mask = if input.requests_egress {
        1u16 << input_port
    } else {
        0
    };
    read_mask &= topology.valid_port_mask;
    let focal_mask = (1u16 << input_port) & topology.valid_port_mask;
    k_in.scope = ScopeFrame::new(
        focal_mask,
        read_mask,
        write_mask & topology.valid_port_mask,
        0,
    );

    if topology.port_count >= 2 {
        k_in.observations[0] = PortObservation {
            locality_sig: prep.anchor_sig,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_INTERIOR,
            policy_tag: POLICY_TAG_PINNED_GUARD,
            restrict_mask: 0,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            source_epoch_low16: liminika_liminal::EpochLow16::ZERO,
        };
    }

    let mut dyn_tags = POLICY_TAG_UNTRUSTED_IN;
    let mut dyn_restrict = 0u8;
    if input.reads_secret {
        dyn_tags |= POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
        dyn_restrict |= RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
    }
    if prep.matched_memory_id.is_some() {
        dyn_tags |= prep.recalled_policy_tag.raw();
        dyn_restrict = propagate_upward(dyn_restrict, prep.recalled_restrict_mask);
    }
    if input.requests_egress {
        dyn_tags |= POLICY_TAG_EGRESS_SINK;
    }
    k_in.observations[input_port] = PortObservation {
        locality_sig: prep.locality_sig,
        pressure_q15: load_q15,
        lacuna_code,
        policy_tag: dyn_tags,
        restrict_mask: dyn_restrict,
        conflict_q7: prep.guard_excess_q7,
        deficit_q7: 0,
        confidence_q7: obs_conf.max(1),
        obs_flags: 0,
        age_epochs: AgeEpochs::ZERO,
        source_epoch_low16: liminika_liminal::EpochLow16::ZERO,
    };
    k_in
}

pub(super) struct TurnTelemetrySource {
    pub(super) loads: [u16; 2],
    pub(super) faults: [bool; 2],
}

impl HostTelemetrySource for TurnTelemetrySource {
    fn sample_q15(&self) -> [u16; 2] {
        self.loads
    }

    fn faults(&self) -> [bool; 2] {
        self.faults
    }
}

pub(super) struct SlotSyncHook<'a> {
    pub(super) cache: &'a mut LlmSlotCache,
    pub(super) preloaded_slot: Option<ExecutorSlotId>,
    pub(super) first_error: Option<RuntimeBridgeError>,
}

fn classify_bridge_error(err: &RuntimeBridgeError) -> SlotHookErrorKind {
    match err {
        RuntimeBridgeError::UnregisteredSlot { .. } => SlotHookErrorKind::Unavailable,
        RuntimeBridgeError::Prebake {
            error: PrebakeError::FingerprintMismatch,
            ..
        }
        | RuntimeBridgeError::SharedPrebake {
            error: PrebakeError::FingerprintMismatch,
            ..
        }
        | RuntimeBridgeError::PathGuard(_)
        | RuntimeBridgeError::InvalidCacheExtension(_) => SlotHookErrorKind::Incompatible,
        RuntimeBridgeError::Prebake { .. }
        | RuntimeBridgeError::SharedPrebake { .. }
        | RuntimeBridgeError::SlotConstructionFailed(_) => SlotHookErrorKind::Corrupted,
        RuntimeBridgeError::Io(_) => SlotHookErrorKind::Io,
        RuntimeBridgeError::DomainRuntime(_) => SlotHookErrorKind::Other,
    }
}

impl ExecutorSlotHook for SlotSyncHook<'_> {
    fn on_slot_activated(
        &mut self,
        space_id: SpaceId,
        slot: ExecutorSlotId,
    ) -> Result<(), SlotHookError> {
        if self.preloaded_slot == Some(slot) && self.cache.is_resident(slot) {
            self.preloaded_slot = None;
            self.cache.touch_lru(space_id, slot);
            return Ok(());
        }
        if let Err(err) = self.cache.ensure_loaded(space_id, slot) {
            let hook_err =
                SlotHookError::new(classify_bridge_error(&err), space_id, slot, err.to_string());
            if self.first_error.is_none() {
                self.first_error = Some(err);
            }
            return Err(hook_err);
        }
        Ok(())
    }

    fn on_slot_evicted(&mut self, _space_id: SpaceId, slot: ExecutorSlotId) {
        let _ = self.cache.evict_slot(slot);
    }
}
