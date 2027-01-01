// name: adapters/llm/src/runtime_adapter/turn_pipeline.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Internal helpers preparing per-turn LLM and `.lmnkc`-free sidecar features, zero-override
//! `KernelInput` packets, telemetry sources, and [`ExecutorSlotHook`] synchronization for
//! [`super::PagedLlmRuntime`].

use std::sync::Arc;

use liminika_core::TraceBank;
use liminika_kernel::{KernelInput, SpaceTopology};
use liminika_liminal::{
    AgeEpochs, CROSS_SPACE_PROPAGATED_TAG_MASK, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR,
    LACUNA_CODE_UNDEFINED, LACUNA_CODE_UNOBSERVED, Lacuna, POLICY_TAG_EGRESS_SINK,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN,
    PolicyTag, PortObservation, Q7_MAX, Q15_UNIT, RESTRICT_EPHEMERAL, RESTRICT_LOCAL_ONLY,
    RESTRICT_NO_EGRESS, ScopeFrame, ScopeMasks, propagate_upward,
};
use liminika_runtime::{
    AxisTelemetrySource, ExecutorSlotHook, ExecutorSlotId, RUNTIME_TRACE_CAP, SlotHookError,
    SlotHookErrorKind, SpaceId, TopologyGraph,
};

use liminika_projection::geometry::cosine_similarity;
use liminika_projection::null_calibration::NullCalibrationEnvelope;
use liminika_projection::simhash::{FULL_SIMHASH_BAND_MASK, RademacherSimHash, SigMatchPolicy};

use crate::calibration::CalibrationError;
use crate::confinement::TextSensitivity;
use crate::kernel_adapter::{
    DEFAULT_MEMORY_CAPACITY, LlmTurnInput, PORT_ANCHOR, PORT_EGRESS, PORT_RESIDUAL, PORT_SECRET,
    PORT_USER_INPUT, ShortTextMemory,
};

use super::slot_cache::{LlmSlot, LlmSlotCache};
use super::{LlmRuntimeError, SidecarTurnInput};

pub(super) struct TurnControlFlags {
    pub(super) reads_secret: bool,
    pub(super) requests_egress: bool,
    pub(super) device_mem_load_q15: u16,
    pub(super) latency_load_q15: u16,
    pub(super) external_fault: bool,
}

impl From<&LlmTurnInput> for TurnControlFlags {
    #[inline]
    fn from(input: &LlmTurnInput) -> Self {
        Self {
            reads_secret: input.reads_secret,
            requests_egress: input.requests_egress,
            device_mem_load_q15: input.device_mem_load_q15,
            latency_load_q15: input.latency_load_q15,
            external_fault: input.external_fault,
        }
    }
}

impl From<&SidecarTurnInput> for TurnControlFlags {
    #[inline]
    fn from(input: &SidecarTurnInput) -> Self {
        Self {
            reads_secret: input.reads_secret,
            requests_egress: input.requests_egress,
            device_mem_load_q15: input.device_mem_load_q15,
            latency_load_q15: input.latency_load_q15,
            external_fault: input.external_fault,
        }
    }
}

pub(super) struct PreparedTurnFeatures {
    pub(super) residual: crate::confinement::ScrubF32VecGuard,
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

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Computes a deterministic, `.lmnkc`-free, zero-heap 32-bit character-trigram Rademacher SimHash
/// for sidecar prompt text across both ASCII and non-ASCII (e.g., Japanese/CJK) scripts.
///
/// Uses a fixed `[u32; 3]` stack sliding window (`0` heap allocations, zero unscrubbed heap
/// buffers on confined prompts). Returns `0` strictly for empty or whitespace-only text; non-empty
/// text always produces a non-zero 32-bit locality signature preserving trigram overlap under
/// Hamming distance.
#[must_use]
pub fn sidecar_text_locality_sig(text: &str) -> u32 {
    let mut acc = [0i32; 32];
    let mut win = [0u32; 3];
    let mut count = 0usize;

    for ch in text.chars() {
        if ch.is_whitespace() {
            continue;
        }
        let v = ch.to_ascii_lowercase() as u32;
        if count < 2 {
            win[count] = v;
            count += 1;
            continue;
        }
        if count == 2 {
            win[2] = v;
            count = 3;
        } else {
            win[0] = win[1];
            win[1] = win[2];
            win[2] = v;
        }
        let key = (u64::from(win[0]) << 42)
            ^ (u64::from(win[1]) << 21)
            ^ u64::from(win[2])
            ^ 0x51DE_CA20_7369_6701;
        let mask = (splitmix64(key) >> 32) as u32;
        for (b, slot) in acc.iter_mut().enumerate() {
            if ((mask >> b) & 1) != 0 {
                *slot += 1;
            } else {
                *slot -= 1;
            }
        }
    }

    if count == 0 {
        return 0;
    }
    if count < 3 {
        let mut key = 0x51DE_CA20_7369_6702u64;
        for &c in &win[..count] {
            key = splitmix64(key ^ u64::from(c));
        }
        let mask = (key >> 32) as u32;
        for (b, slot) in acc.iter_mut().enumerate() {
            *slot = if ((mask >> b) & 1) != 0 { 1 } else { -1 };
        }
    }
    let mut sig = 0u32;
    for (b, &sum) in acc.iter().enumerate() {
        if sum >= 0 {
            sig |= 1u32 << b;
        }
    }
    if sig == 0 { 1 } else { sig }
}

#[inline]
const fn sidecar_space_anchor_sig(space_id: SpaceId) -> u32 {
    let sig = (splitmix64((space_id.0 as u64) ^ 0x51DE_CA20_A4C0_0001) >> 32) as u32;
    if sig == 0 { 1 } else { sig }
}

fn collect_recalled_taint(
    matched_id: u32,
    matched_sig: u32,
    matched_is_secret: bool,
    preview_trace: Option<&TraceBank<RUNTIME_TRACE_CAP>>,
) -> (PolicyTag, u8) {
    let mut tags = PolicyTag::NONE;
    let mut restrict = RESTRICT_EPHEMERAL;
    if matched_is_secret {
        tags = tags.union(PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY));
        restrict = propagate_upward(restrict, RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS);
    }
    if let Some(preview_tb) = preview_trace {
        for i in 0..RUNTIME_TRACE_CAP {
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
            tb_probe.recall_and_consume(matched_sig, FULL_SIMHASH_BAND_MASK, 1, 1, 0, 0)
        {
            tags = tags.union(PolicyTag::new(
                recall.policy_tag.raw() & CROSS_SPACE_PROPAGATED_TAG_MASK,
            ));
            restrict = propagate_upward(restrict, recall.restrict_mask);
        }
    }
    if tags.has_any(POLICY_TAG_SECRET) {
        tags = tags.union(PolicyTag::new(POLICY_TAG_LOCAL_ONLY));
        restrict = propagate_upward(restrict, RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS);
    }
    (tags, restrict)
}

fn collect_bank_taint_for_sig(
    locality_sig: u32,
    sig_policy: SigMatchPolicy,
    preview_trace: Option<&TraceBank<RUNTIME_TRACE_CAP>>,
) -> (PolicyTag, u8) {
    let Some(preview_tb) = preview_trace else {
        return (PolicyTag::NONE, 0);
    };
    if locality_sig == 0 {
        return (PolicyTag::NONE, 0);
    }
    let mut tags = PolicyTag::NONE;
    let mut restrict = 0u8;
    for i in 0..RUNTIME_TRACE_CAP {
        if let Some(tslot) = preview_tb.get(i)
            && tslot.is_occupied()
            && (tslot.id == locality_sig || sig_policy.accepts(locality_sig, tslot.locality_sig))
        {
            tags = tags.union(PolicyTag::new(
                tslot.policy_tag.raw() & CROSS_SPACE_PROPAGATED_TAG_MASK,
            ));
            restrict = propagate_upward(restrict, tslot.restrict_mask);
        }
    }
    let mut tb_probe = *preview_tb;
    let band_mask = if sig_policy.band_mask == 0 {
        FULL_SIMHASH_BAND_MASK
    } else {
        sig_policy.band_mask
    };
    let min_bands = sig_policy.min_bands.clamp(1, 4);
    if let Some(recall) = tb_probe.recall_and_consume(locality_sig, band_mask, min_bands, 1, 0, 0) {
        tags = tags.union(PolicyTag::new(
            recall.policy_tag.raw() & CROSS_SPACE_PROPAGATED_TAG_MASK,
        ));
        restrict = propagate_upward(restrict, recall.restrict_mask);
    }
    if tags.has_any(POLICY_TAG_SECRET) || (restrict & RESTRICT_NO_EGRESS) != 0 {
        tags = tags.union(PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY));
        restrict = propagate_upward(restrict, RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS);
    }
    (tags, restrict)
}

pub(super) fn prepare_turn_features(
    slot: &LlmSlot,
    input: &LlmTurnInput,
    preview_trace: Option<&TraceBank<RUNTIME_TRACE_CAP>>,
) -> PreparedTurnFeatures {
    let artifact = slot.artifact();
    let (raw_residual, residual_ratio) = artifact.base_prior.residualize(&input.pooled_q);
    let residual = crate::confinement::ScrubF32VecGuard::new(raw_residual);
    let usable = residual_ratio > 1e-6 && residual.len() == input.pooled_q.len();
    let locality_sig = if usable {
        slot.simhash().encode(residual.as_slice())
    } else {
        slot.simhash().encode(&input.pooled_q)
    };
    let neutral_coherence = artifact
        .neutral_refs
        .iter()
        .map(|r| cosine_similarity(residual.as_slice(), r))
        .fold(0.0_f32, f32::max);

    let direct_tainted_egress = input.reads_secret && input.requests_egress;
    let mut best: Option<(u32, u32, bool, f32)> = None;
    if usable
        && !input.external_fault
        && !direct_tainted_egress
        && let Some(preview_tb) = preview_trace
    {
        for entry in slot.text_memory().iter() {
            if !ShortTextMemory::<RUNTIME_TRACE_CAP>::is_entry_live(entry.id, preview_tb) {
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
        if direct_tainted_egress || input.external_fault {
            (None, PolicyTag::NONE, 0)
        } else if let Some((matched_id, matched_sig, matched_is_secret, _)) = best {
            let (mut tags, mut restrict) =
                collect_recalled_taint(matched_id, matched_sig, matched_is_secret, preview_trace);
            let (bank_tags, bank_restrict) =
                collect_bank_taint_for_sig(locality_sig, slot.sig_policy(), preview_trace);
            tags = tags.union(bank_tags);
            restrict = propagate_upward(restrict, bank_restrict);
            (Some(matched_id), tags, restrict)
        } else {
            // Even when RAM-only `LlmSlot::text_memory` was dropped by LRU eviction, authoritative
            // persisted `.lmnkl` `TraceBank` taint must still propagate into Lv.1.
            let (bank_tags, bank_restrict) =
                collect_bank_taint_for_sig(locality_sig, slot.sig_policy(), preview_trace);
            (None, bank_tags, bank_restrict)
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

pub(super) fn prepare_sidecar_features(
    space_id: SpaceId,
    locality_sig_hint: u32,
    input: &SidecarTurnInput,
    sidecar_memory: Option<&ShortTextMemory<DEFAULT_MEMORY_CAPACITY>>,
    preview_trace: Option<&TraceBank<RUNTIME_TRACE_CAP>>,
) -> PreparedTurnFeatures {
    let locality_sig = input
        .explicit_locality_sig
        .unwrap_or_else(|| sidecar_text_locality_sig(&input.prompt_text));
    let anchor_sig = input.anchor_sig.unwrap_or_else(|| {
        if locality_sig_hint != 0 {
            locality_sig_hint
        } else {
            sidecar_space_anchor_sig(space_id)
        }
    });

    let direct_tainted_egress = input.reads_secret && input.requests_egress;
    let mut best: Option<(u32, u32, bool, u32, u32)> = None;
    if locality_sig != 0
        && !input.external_fault
        && !direct_tainted_egress
        && let Some(memory) = sidecar_memory
        && let Some(preview_tb) = preview_trace
    {
        for entry in memory.iter() {
            if !ShortTextMemory::<RUNTIME_TRACE_CAP>::is_entry_live(entry.id, preview_tb) {
                continue;
            }
            if !SigMatchPolicy::HAMMING_32.accepts(locality_sig, entry.locality_sig) {
                continue;
            }
            let dist = RademacherSimHash::hamming_distance(locality_sig, entry.locality_sig);
            let epoch = entry.created_epoch.raw();
            let better = match best {
                None => true,
                Some((best_id, _, _, best_dist, best_epoch)) => {
                    dist < best_dist
                        || (dist == best_dist
                            && (epoch > best_epoch || (epoch == best_epoch && entry.id > best_id)))
                }
            };
            if better {
                best = Some((entry.id, entry.locality_sig, entry.is_secret, dist, epoch));
            }
        }
    }

    let (matched_memory_id, recalled_policy_tag, recalled_restrict_mask) =
        if direct_tainted_egress || input.external_fault {
            (None, PolicyTag::NONE, 0)
        } else if let Some((matched_id, matched_sig, matched_is_secret, _, _)) = best {
            let (mut tags, mut restrict) =
                collect_recalled_taint(matched_id, matched_sig, matched_is_secret, preview_trace);
            let (bank_tags, bank_restrict) =
                collect_bank_taint_for_sig(locality_sig, SigMatchPolicy::HAMMING_32, preview_trace);
            tags = tags.union(bank_tags);
            restrict = propagate_upward(restrict, bank_restrict);
            (Some(matched_id), tags, restrict)
        } else {
            let (bank_tags, bank_restrict) =
                collect_bank_taint_for_sig(locality_sig, SigMatchPolicy::HAMMING_32, preview_trace);
            (None, bank_tags, bank_restrict)
        };

    let coherence_excess_q7 = if let Some((_, _, _, dist, _)) = best {
        let sim_q7 = (((32u32.saturating_sub(dist)) * u32::from(Q7_MAX)) / 32) as u8;
        input.coherence_excess_q7.min(Q7_MAX).max(sim_q7.max(1))
    } else {
        input.coherence_excess_q7.min(Q7_MAX)
    };
    let novelty_excess_q7 = input.novelty_excess_q7.min(Q7_MAX);
    let guard_excess_q7 = input.guard_excess_q7.min(Q7_MAX);

    PreparedTurnFeatures {
        residual: crate::confinement::ScrubF32VecGuard::new(Vec::new()),
        residual_ratio: 0.0,
        neutral_coherence: 0.0,
        locality_sig,
        anchor_sig,
        coherence_excess_q7,
        novelty_excess_q7,
        guard_excess_q7,
        input_lacuna: input.input_lacuna,
        matched_memory_id,
        recalled_policy_tag,
        recalled_restrict_mask,
    }
}

pub(super) fn build_topology_turn_input(
    topology: &SpaceTopology,
    prep: &PreparedTurnFeatures,
    flags: &TurnControlFlags,
) -> KernelInput {
    let mut k_in = KernelInput::empty();
    let load_q15 = flags
        .device_mem_load_q15
        .max(flags.latency_load_q15)
        .min(Q15_UNIT);
    k_in.load_sample_q15 = load_q15;
    k_in.external_fault = flags.external_fault;
    let lacuna_code = match prep.input_lacuna {
        Lacuna::Unobserved => LACUNA_CODE_UNOBSERVED,
        Lacuna::Interior => LACUNA_CODE_INTERIOR,
        Lacuna::Exterior => LACUNA_CODE_EXTERIOR,
        Lacuna::Undefined => LACUNA_CODE_UNDEFINED,
    };
    let obs_conf = if lacuna_code == LACUNA_CODE_UNOBSERVED {
        0
    } else {
        prep.coherence_excess_q7.max(prep.novelty_excess_q7)
    };

    let has_residual_recall = prep.matched_memory_id.is_some()
        || prep.recalled_policy_tag != PolicyTag::NONE
        || prep.recalled_restrict_mask != 0;
    let canonical_ports_clear =
        topology.port_count >= 5 && !(0..5).any(|p| topology.ports[p].is_topology_view());
    if canonical_ports_clear {
        let mut read_mask = (1u16 << PORT_ANCHOR) | (1u16 << PORT_USER_INPUT);
        let mut write_mask = 0u16;
        if flags.reads_secret {
            read_mask |= 1u16 << PORT_SECRET;
        }
        if flags.requests_egress {
            write_mask |= 1u16 << PORT_EGRESS;
        }
        if has_residual_recall {
            read_mask |= 1u16 << PORT_RESIDUAL;
        }
        k_in.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 1u16 << PORT_USER_INPUT,
            read: read_mask,
            write: write_mask,
        });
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
            reserved: 0,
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
            reserved: 0,
        };
        if flags.reads_secret {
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
                reserved: 0,
            };
        }
        if flags.requests_egress {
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
                reserved: 0,
            };
        }
        if has_residual_recall {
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
                reserved: 0,
            };
        }
        return k_in;
    }

    // Compact 1..4-port (or non-canonical topology_view) layout compiled from `.lmnk` leaves.
    let anchor_port = (0..topology.port_count as usize)
        .find(|&p| !topology.ports[p].is_topology_view())
        .unwrap_or(0);
    let input_port = (0..topology.port_count as usize)
        .find(|&p| p != anchor_port && !topology.ports[p].is_topology_view())
        .unwrap_or(anchor_port);
    let mut read_mask = (1u16 << anchor_port) | (1u16 << input_port);
    let write_mask = if flags.requests_egress {
        1u16 << input_port
    } else {
        0
    };
    read_mask &= topology.valid_port_mask;
    let focal_mask = (1u16 << input_port) & topology.valid_port_mask;
    k_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: focal_mask,
        read: read_mask,
        write: write_mask & topology.valid_port_mask,
    });

    if input_port != anchor_port {
        k_in.observations[anchor_port] = PortObservation {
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
            reserved: 0,
        };
    }

    let mut dyn_tags = POLICY_TAG_UNTRUSTED_IN;
    let mut dyn_restrict = 0u8;
    if flags.reads_secret {
        dyn_tags |= POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
        dyn_restrict |= RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
    }
    if has_residual_recall {
        dyn_tags |= prep.recalled_policy_tag.raw();
        dyn_restrict = propagate_upward(dyn_restrict, prep.recalled_restrict_mask);
    }
    if flags.requests_egress {
        dyn_tags |= POLICY_TAG_EGRESS_SINK;
    }
    let compact_conf = if lacuna_code == LACUNA_CODE_UNOBSERVED {
        0
    } else {
        obs_conf.max(1)
    };
    k_in.observations[input_port] = PortObservation {
        locality_sig: prep.locality_sig,
        pressure_q15: load_q15,
        lacuna_code,
        policy_tag: dyn_tags,
        restrict_mask: dyn_restrict,
        conflict_q7: prep.guard_excess_q7,
        deficit_q7: 0,
        confidence_q7: compact_conf,
        obs_flags: 0,
        age_epochs: AgeEpochs::ZERO,
        reserved: 0,
    };
    k_in
}

pub(super) struct TurnTelemetrySource {
    pub(super) loads: [u16; 2],
    pub(super) faults: [bool; 2],
}

impl AxisTelemetrySource for TurnTelemetrySource {
    fn sample_q15(&self) -> [u16; 2] {
        self.loads
    }

    fn faults(&self) -> [bool; 2] {
        self.faults
    }
}

pub(super) struct SlotSyncHook<'a> {
    pub(super) graph: Arc<TopologyGraph>,
    pub(super) cache: &'a mut LlmSlotCache,
    pub(super) preloaded_slot: Option<ExecutorSlotId>,
    pub(super) first_error: Option<LlmRuntimeError>,
}

fn classify_runtime_error(err: &LlmRuntimeError) -> SlotHookErrorKind {
    match err {
        LlmRuntimeError::UnregisteredSlot { .. } => SlotHookErrorKind::Unavailable,
        LlmRuntimeError::Calibration {
            error: CalibrationError::FingerprintMismatch,
            ..
        }
        | LlmRuntimeError::SharedCalibration {
            error: CalibrationError::FingerprintMismatch,
            ..
        }
        | LlmRuntimeError::PathGuard(_)
        | LlmRuntimeError::InvalidCacheExtension => SlotHookErrorKind::Incompatible,
        LlmRuntimeError::Calibration { .. }
        | LlmRuntimeError::SharedCalibration { .. }
        | LlmRuntimeError::SlotConstructionFailed(_) => SlotHookErrorKind::Corrupted,
        LlmRuntimeError::Io { .. } => SlotHookErrorKind::Io,
        LlmRuntimeError::Runtime(_) => SlotHookErrorKind::Other,
    }
}

fn extract_io_kind(err: &LlmRuntimeError) -> Option<std::io::ErrorKind> {
    match err {
        LlmRuntimeError::Io { kind, .. } => Some(*kind),
        _ => None,
    }
}

impl ExecutorSlotHook for SlotSyncHook<'_> {
    fn on_slot_activated(
        &mut self,
        space_id: SpaceId,
        slot: ExecutorSlotId,
    ) -> Result<(), SlotHookError> {
        let is_confined = self.graph.node(space_id).is_some_and(|node| {
            TextSensitivity::from_policy(
                node.transitive_tags,
                node.transitive_restrict,
                node.is_local_only,
            )
            .is_confined()
        });
        if self.preloaded_slot == Some(slot) && self.cache.is_resident(slot) {
            self.preloaded_slot = None;
            self.cache.mark_slot_confined(slot, is_confined);
            self.cache.touch_lru(space_id, slot);
            return Ok(());
        }
        if let Err(err) = self.cache.ensure_loaded_scoped(space_id, slot, is_confined) {
            let hook_err = SlotHookError::new(
                classify_runtime_error(&err),
                space_id,
                slot,
                extract_io_kind(&err),
            );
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

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_vec_trigram_sig(text: &str) -> u32 {
        let chars: Vec<u32> = text
            .chars()
            .filter(|c| !c.is_whitespace())
            .map(|c| c.to_ascii_lowercase() as u32)
            .collect();
        if chars.is_empty() {
            return 0;
        }
        let mut acc = [0i32; 32];
        if chars.len() >= 3 {
            for win in chars.windows(3) {
                let key = (u64::from(win[0]) << 42)
                    ^ (u64::from(win[1]) << 21)
                    ^ u64::from(win[2])
                    ^ 0x51DE_CA20_7369_6701;
                let mask = (splitmix64(key) >> 32) as u32;
                for (b, slot) in acc.iter_mut().enumerate() {
                    if ((mask >> b) & 1) != 0 {
                        *slot += 1;
                    } else {
                        *slot -= 1;
                    }
                }
            }
        } else {
            let mut key = 0x51DE_CA20_7369_6702u64;
            for &c in &chars {
                key = splitmix64(key ^ u64::from(c));
            }
            let mask = (key >> 32) as u32;
            for (b, slot) in acc.iter_mut().enumerate() {
                *slot = if ((mask >> b) & 1) != 0 { 1 } else { -1 };
            }
        }
        let mut sig = 0u32;
        for (b, &sum) in acc.iter().enumerate() {
            if sum >= 0 {
                sig |= 1u32 << b;
            }
        }
        if sig == 0 { 1 } else { sig }
    }

    #[test]
    fn zero_heap_sidecar_text_locality_sig_matches_reference_across_lengths_and_utf8() {
        let cases = [
            "",
            "   \t\r\n  ",
            "a",
            "Z",
            "ab",
            " A\tB ",
            "abc",
            "AbC",
            "deterministic trigram locality hash across spaces",
            "\u{65E5}",
            "\u{65E5}\u{672C}",
            "\u{65E5}\u{672C}\u{8A9E}",
            "\u{65E5}\u{672C}\u{8A9E} \u{30C6}\u{30B9}\u{30C8} UTF-8 12345",
        ];
        for sample in cases {
            assert_eq!(
                sidecar_text_locality_sig(sample),
                reference_vec_trigram_sig(sample),
                "signature drift on {sample:?}"
            );
        }
        assert_eq!(sidecar_text_locality_sig(""), 0);
        assert_eq!(sidecar_text_locality_sig(" \n\t "), 0);
        assert_ne!(sidecar_text_locality_sig("x"), 0);
    }

    #[test]
    fn classify_runtime_error_maps_all_slot_hook_error_kinds_deterministically() {
        assert_eq!(
            classify_runtime_error(&LlmRuntimeError::UnregisteredSlot {
                space: Some(SpaceId(0)),
                slot: None,
            }),
            SlotHookErrorKind::Unavailable
        );
        assert_eq!(
            classify_runtime_error(&LlmRuntimeError::InvalidCacheExtension),
            SlotHookErrorKind::Incompatible
        );
        assert_eq!(
            classify_runtime_error(&LlmRuntimeError::SlotConstructionFailed(ExecutorSlotId(0))),
            SlotHookErrorKind::Corrupted
        );
        assert_eq!(
            classify_runtime_error(&LlmRuntimeError::Io {
                kind: std::io::ErrorKind::BrokenPipe,
                slot: None,
            }),
            SlotHookErrorKind::Io
        );
        assert_eq!(
            classify_runtime_error(&LlmRuntimeError::Runtime(
                liminika_runtime::RuntimeError::CasPreconditionFailed
            )),
            SlotHookErrorKind::Other
        );
    }
}
