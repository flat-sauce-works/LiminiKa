// name: src/adapter/src/llm/corpus_recall/owned.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Owned, lifetime-free recall records ([`RecalledAnchorRecord`], [`OwnedAttractorRecall`]) and
//! abstract recall source trait ([`AttractorRecallSource`]).

use liminika_core::abi::lmnk_q7_t;
use liminika_core::liminal::{LacunaPartition8, MAX_ATTENTION_HEADS};
use liminika_core::runtime::GatewayFrame;
use liminika_core::stigmergy::{CognitiveTrajectoryLedger, StigmergicActionDecision};

use super::projection::{AttractorRecallProjection, RecalledAnchorRef};
use super::{AttractorRole, DynamicAttractorRecall, LacunaBoundaryState, TextAttractorEntry};
use crate::llm::model_adapter::ModelSteeringAdapter;
use crate::llm::pooling::{CompiledTokenCorpus, validate_token_include_mask};
use crate::llm::stratum::{StratumPipeline, StratumProbeTelemetry};

/// Owned, lifetime-free attractor anchor record returned by an [`AttractorRecallSource`].
///
/// Drops full-resolution retrieval signatures (`residual_sig`) and retains only the compact
/// per-layer Q7 phase geometry, text, and score required by turn orchestration.
#[derive(Debug, Clone)]
pub struct RecalledAnchorRecord {
    /// Stable anchor identifier (`1..`).
    pub anchor_id: u32,
    /// Origin role (`Fact`, `Persona`, or `Guard`).
    pub role: AttractorRole,
    /// Natural-language source text corresponding to this anchor.
    pub text: String,
    /// Per-layer 64-head Q7 phase signatures (`num_layers` entries).
    pub per_layer_q7: Vec<[lmnk_q7_t; MAX_ATTENTION_HEADS]>,
    /// Base gravitational pull energy for gateway composition.
    pub energy: f32,
    /// Query-relative resonance score observed during recall.
    pub score: f32,
}

impl RecalledAnchorRecord {
    /// Constructs an owned [`RecalledAnchorRecord`] from a borrowed [`TextAttractorEntry`].
    #[must_use]
    pub fn from_entry(entry: &TextAttractorEntry, score: f32) -> Self {
        Self {
            anchor_id: entry.anchor_id,
            role: entry.role,
            text: entry.text.clone(),
            per_layer_q7: entry.per_layer_q7.clone(),
            energy: entry.energy,
            score,
        }
    }

    #[inline]
    fn as_ref_view(&self) -> RecalledAnchorRef<'_> {
        RecalledAnchorRef {
            anchor_id: self.anchor_id,
            text: self.text.as_str(),
            per_layer_q7: &self.per_layer_q7,
            energy: self.energy,
            score: self.score,
        }
    }
}

/// Owned, lifetime-free recall outcome returned by an abstract [`AttractorRecallSource`].
#[derive(Debug, Clone)]
pub struct OwnedAttractorRecall {
    /// Classified boundary state (`InsideBasin`, `LiminalBoundary`, or `LiminalExterior`).
    pub lacuna_state: LacunaBoundaryState,
    /// Highest geometric resonance score among Fact attractors.
    pub top1_fact_score: f32,
    /// Second-highest geometric resonance score among Fact attractors.
    pub top2_fact_score: f32,
    /// Highest geometric resonance score among Persona attractors.
    pub top1_persona_score: f32,
    /// Smallest per-attractor local `Liminal` depth observed across all attractors.
    pub min_local_lacuna_depth: f32,
    /// Highest Guard resonance minus highest Fact/Persona resonance (`> 0` = guard-dominant).
    pub guard_conflict_margin: f32,
    /// Substrate regime selected by the upper boundary stratum.
    pub action_decision: StigmergicActionDecision,
    /// Authoritative 128-byte core [`GatewayFrame`] synthesized for this query.
    pub gateway_frame: GatewayFrame,
    /// Cross-channel probe telemetry and core causal provenance report.
    pub telemetry: StratumProbeTelemetry,
    /// Top-K recalled $S \cap O$ (`SelfRef`) Fact anchors.
    pub recalled_facts: Vec<RecalledAnchorRecord>,
    /// Top-K recalled Persona anchors (suppressed only on Guard repulsion).
    pub recalled_personas: Vec<RecalledAnchorRecord>,
    /// Strongest observed Guard attractor, if any (`None` keeps Guard repulsion zero-aperture).
    pub top_guard: Option<RecalledAnchorRecord>,
    /// Branchless 4-region lacuna partition (`S & O`, `S \ O`, `O \ S`, Unobserved) for this query.
    pub lacuna_partition: LacunaPartition8,
    /// Isolated $O \setminus S$ (`Exterior`) known-unknown sandbox pointers.
    pub exterior_sandbox_facts: Vec<RecalledAnchorRecord>,
    /// True when a validated $O \setminus S$ exterior pointer was staged via the $S \cap O$ bridge.
    pub is_known_unknown_exterior: bool,
}

impl From<&DynamicAttractorRecall<'_>> for OwnedAttractorRecall {
    fn from(recall: &DynamicAttractorRecall<'_>) -> Self {
        recall.to_owned_recall()
    }
}

impl AttractorRecallProjection for OwnedAttractorRecall {
    #[inline]
    fn lacuna_state(&self) -> LacunaBoundaryState {
        self.lacuna_state
    }
    #[inline]
    fn top1_fact_score(&self) -> f32 {
        self.top1_fact_score
    }
    #[inline]
    fn top2_fact_score(&self) -> f32 {
        self.top2_fact_score
    }
    #[inline]
    fn top1_persona_score(&self) -> f32 {
        self.top1_persona_score
    }
    #[inline]
    fn guard_conflict_margin(&self) -> f32 {
        self.guard_conflict_margin
    }
    #[inline]
    fn action_decision(&self) -> StigmergicActionDecision {
        self.action_decision
    }
    #[inline]
    fn gateway_frame(&self) -> &GatewayFrame {
        &self.gateway_frame
    }
    #[inline]
    fn telemetry(&self) -> &StratumProbeTelemetry {
        &self.telemetry
    }
    #[inline]
    fn lacuna_partition(&self) -> LacunaPartition8 {
        self.lacuna_partition
    }
    #[inline]
    fn is_known_unknown_exterior(&self) -> bool {
        self.is_known_unknown_exterior
    }
    #[inline]
    fn recalled_fact_len(&self) -> usize {
        self.recalled_facts.len()
    }
    #[inline]
    fn recalled_fact_at(&self, idx: usize) -> Option<RecalledAnchorRef<'_>> {
        self.recalled_facts
            .get(idx)
            .map(RecalledAnchorRecord::as_ref_view)
    }
    #[inline]
    fn recalled_persona_len(&self) -> usize {
        self.recalled_personas.len()
    }
    #[inline]
    fn recalled_persona_at(&self, idx: usize) -> Option<RecalledAnchorRef<'_>> {
        self.recalled_personas
            .get(idx)
            .map(RecalledAnchorRecord::as_ref_view)
    }
    #[inline]
    fn exterior_sandbox_len(&self) -> usize {
        self.exterior_sandbox_facts.len()
    }
    #[inline]
    fn exterior_sandbox_at(&self, idx: usize) -> Option<RecalledAnchorRef<'_>> {
        self.exterior_sandbox_facts
            .get(idx)
            .map(RecalledAnchorRecord::as_ref_view)
    }
    #[inline]
    fn top_guard_ref(&self) -> Option<RecalledAnchorRef<'_>> {
        self.top_guard
            .as_ref()
            .map(RecalledAnchorRecord::as_ref_view)
    }
}

/// Abstract recall observation source supplying an [`OwnedAttractorRecall`] for a query token
/// sequence capture.
///
/// Decouples composite turn orchestration from concrete corpus storage (in-memory
/// [`CompiledTokenCorpus`], paged `.lmnkc` containers, or mock unit-test sources).
pub trait AttractorRecallSource {
    /// Evaluates `query_token_qs` (`query_seq_len` tokens) against this source under `adapter`'s
    /// active geometry and optional `prior_circuit`.
    ///
    /// # Errors
    /// Returns an error if query shapes disagree with `adapter` or recall fails.
    fn recall_query(
        &self,
        adapter: &ModelSteeringAdapter,
        query_token_qs: &[Vec<f32>],
        query_seq_len: usize,
        prior_circuit: Option<CognitiveTrajectoryLedger>,
    ) -> Result<OwnedAttractorRecall, String>;

    /// Evaluates `query_token_qs` while optionally excluding tokens where
    /// `token_include_mask[t] == false` (`None` includes every token).
    ///
    /// # Errors
    /// Returns an error if `token_include_mask` length mismatches `query_seq_len`, query shapes
    /// disagree with `adapter`, or recall fails.
    fn recall_query_with_mask(
        &self,
        adapter: &ModelSteeringAdapter,
        query_token_qs: &[Vec<f32>],
        query_seq_len: usize,
        token_include_mask: Option<&[bool]>,
        prior_circuit: Option<CognitiveTrajectoryLedger>,
    ) -> Result<OwnedAttractorRecall, String> {
        let _ = validate_token_include_mask(query_seq_len, token_include_mask)?;
        self.recall_query(adapter, query_token_qs, query_seq_len, prior_circuit)
    }
}

impl AttractorRecallSource for CompiledTokenCorpus {
    fn recall_query(
        &self,
        adapter: &ModelSteeringAdapter,
        query_token_qs: &[Vec<f32>],
        query_seq_len: usize,
        prior_circuit: Option<CognitiveTrajectoryLedger>,
    ) -> Result<OwnedAttractorRecall, String> {
        self.recall_token_sequence_with_circuit(
            adapter,
            query_token_qs,
            query_seq_len,
            prior_circuit,
        )
        .map(|recall| recall.to_owned_recall())
    }

    fn recall_query_with_mask(
        &self,
        adapter: &ModelSteeringAdapter,
        query_token_qs: &[Vec<f32>],
        query_seq_len: usize,
        token_include_mask: Option<&[bool]>,
        prior_circuit: Option<CognitiveTrajectoryLedger>,
    ) -> Result<OwnedAttractorRecall, String> {
        self.recall_token_sequence_with_mask_strata_and_circuit(
            adapter,
            query_token_qs,
            query_seq_len,
            token_include_mask,
            &StratumPipeline::default(),
            prior_circuit,
        )
        .map(|recall| recall.to_owned_recall())
    }
}
