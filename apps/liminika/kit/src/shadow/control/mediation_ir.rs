// name: apps/liminika/kit/src/shadow/control/mediation_ir.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Modality-agnostic, WASM-compatible (`--no-default-features`) in-memory four-lane mediation
//! projection IR (`0` float, `0` direct OS I/O, `0` external deps, `0` LLM dependency, `0` new
//! `declassify`, `0` model-name or topic hardcoding).
//!
//! Separates spatially isolated four-lane pressure and mediation state (`Anchor`, `Deny`, `Pull`,
//! auto-derived `Mediate` synthesis regime, compressed [`ExclusionBoundaryProfile`], first-class
//! bounded [`MemoryContextSlot`] long-term memory entries, and ranked `Stage 3..=5` branch slots)
//! from optional target-modality lowering.
//!
//! # `INV-09` Compile-Time Confinement
//! Confined turn plans and confined long-term memory nodes cannot construct or populate
//! [`PublicMediationIr`]:
//!
//! ```compile_fail,E0308
//! use liminika_kit::{PublicMediationInput, PublicMediationIr};
//! use liminika_shadow::ConfinedContinuationPlan;
//!
//! fn reject_confined_outcome(input: &PublicMediationInput<'_>, plan: &ConfinedContinuationPlan) {
//!     let _ = PublicMediationIr::build(input, plan);
//! }
//! ```
//!
//! ```compile_fail,E0308
//! use liminika_kit::MemoryContextSlot;
//! use liminika_runtime::{ConfinedMemoryNode, MemoryRecordKind};
//!
//! fn reject_confined_memory_slot(node: ConfinedMemoryNode) {
//!     let _ = MemoryContextSlot {
//!         scope_key: 1,
//!         generation: 1,
//!         depth: 0,
//!         record_kind: MemoryRecordKind::Fact,
//!         content: node,
//!     };
//! }
//! ```

use liminika_runtime::{LACUNA_CODE_EXTERIOR, MemoryRecordKind};
use liminika_shadow::{
    ContinuationAction, EffectiveLaneKind, MAX_MOUNT_FRAGMENTS_PER_LANE, MediationVerdict,
    SHADOW_TREE_MAX_WIDTH, UndirectedFragment,
};

use crate::error::KitError;
use crate::shadow::control::ablation::CompositeTurnOutcome;
pub use crate::shadow::control::exclusion_profile::ExclusionBoundaryProfile;

const MAX_EXCISION_PASSES: usize = 4;
const MAX_SOURCE_FRAGS_PER_LANE: usize = MAX_MOUNT_FRAGMENTS_PER_LANE + 1;

/// Maximum number of bounded public long-term memory slots admitted into one
/// [`PublicMediationIr`] turn.
pub const MAX_IR_MEMORY_SLOTS: usize = 16;

/// Maximum cumulative UTF-8 byte budget for admitted [`MemoryContextSlot`] entries inside one
/// [`PublicMediationIr`] turn (`4 KiB`).
pub const MAX_IR_MEMORY_BYTES: usize = 4_096;

/// Modality-agnostic validated public UTF-8 text wrapper carried by [`ShadowLaneFragment`],
/// [`EmergentBranchSlot`], and [`MemoryContextSlot`] (`0` LLM crate dependency, WASM-clean).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PublicIrText(String);

impl PublicIrText {
    /// Wraps public UTF-8 text inside [`PublicIrText`].
    #[inline]
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self(text.into())
    }

    /// Borrows the underlying public UTF-8 slice.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Unwraps the owned public UTF-8 string.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> String {
        self.0
    }

    /// Returns the UTF-8 byte length.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` when the text is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Validated directionless UTF-8 public text fragment paired with its raw-byte-free
/// [`UndirectedFragment`] projection (`0` inherent lane bias until mounted onto `Anchor`, `Pull`,
/// or `Deny`; WASM-compatible with zero LLM crate dependency).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShadowLaneFragment {
    text: PublicIrText,
    projected: UndirectedFragment,
}

impl ShadowLaneFragment {
    /// Validates raw public UTF-8 text fail-closed through [`UndirectedFragment::parse_bytes`]
    /// (rejecting empty/whitespace-only inputs, `> 4,096 B`, NUL, disallowed control bytes,
    /// BiDi overrides, and BOM) and normalizes CRLF (`\r\n`) and lone CR (`\r`) line endings to
    /// LF (`\n`) so Windows and Unix inputs yield identical text, digests, `Deny` excision, and
    /// downstream lowering.
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`] (`InvalidFragmentInput`) on any validation failure.
    pub fn parse_public(raw: impl Into<String>) -> Result<Self, KitError> {
        let s = raw.into();
        let projected = UndirectedFragment::parse_bytes(s.as_bytes())?;
        let normalized = normalize_crlf_to_lf(s);
        Ok(Self {
            text: PublicIrText::new(normalized),
            projected,
        })
    }

    /// Borrows the validated public UTF-8 text.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.text.as_str()
    }

    /// Returns the raw-byte-free [`UndirectedFragment`] projection for lane mounting.
    #[inline]
    #[must_use]
    pub const fn fragment(&self) -> UndirectedFragment {
        self.projected
    }

    /// Returns the canonical 64-bit content digest of the normalized fragment.
    #[inline]
    #[must_use]
    pub const fn content_digest64(&self) -> u64 {
        self.projected.content_digest64()
    }
}

/// Deterministic fourth-lane (`Mediate`) structural regime derived from the mounted three-lane
/// pressure geometry (`Anchor`, `Pull`, `Deny`) and [`MediationVerdict`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MediationRegime {
    /// `Pull` is aligned within admissible `Anchor` with zero `Deny` collision (`0` overhead).
    Aligned = 0,
    /// Orthogonal or boundary-constrained pressures opening the emergent `Anchor x Pull \ Deny`
    /// synthesis space.
    ConstrainedSynthesis = 1,
    /// Direct collision detected (`denied_overlap_units > 0` or spans excised from `Pull`),
    /// enforcing strict boundary separation while preserving `Anchor x Pull` synthesis.
    DirectTension = 2,
}

/// Typed fourth-lane (`Mediate`) emergence descriptor carried on [`PublicMediationIr`].
///
/// Retains machine-readable discrete friction metrics on the IR struct for inspection and
/// structured telemetry while downstream lowerings emit clean structural directives without
/// opaque numeric tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MediateEmergenceSlot {
    /// Derived mediation regime governing fourth-lane lowering.
    pub regime: MediationRegime,
    /// `true` iff an `Anchor` pressure fragment is active in `StablePrefix`.
    pub has_anchor: bool,
    /// `true` iff a `Pull` focus fragment is active in `DynamicTail`.
    pub has_pull: bool,
    /// `true` iff a `Deny` exclusion boundary is active in `StablePrefix`.
    pub has_deny: bool,
    /// Discrete Q0.7 mediation friction from [`MediationVerdict`] (`0..=127`).
    pub friction_q7: u8,
    /// Count of overlapping discrete feature units in `Pull ∩ Deny`.
    pub denied_overlap_units: u16,
    /// Count of surviving `Pull` units orthogonal to admissible `Anchor`.
    pub outside_anchor_units: u16,
    /// Count of spans excised from `Pull`, branch contexts, and memory slots against `Deny`.
    pub excised_span_count: u16,
    /// `true` iff `Stage 4..=5` `PublicSectorTree` / `PublicFoldLog` supplied a locality prior.
    pub sector_prior_hit: bool,
}

/// Public surviving candidate branch slot lowered inside `DynamicTail` for `Stage 3..=5`
/// multi-branch synthesis and iterative refinement cycles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmergentBranchSlot {
    /// One-based tree depth (`1` or `2`).
    pub depth: u8,
    /// Zero-based sibling slot index (`0..=3`).
    pub slot: u8,
    /// Validated public branch context text (safely excised against `Deny`).
    pub context: PublicIrText,
}

/// First-class bounded public long-term memory entry carried on [`PublicMediationIr`] and lowered
/// exclusively into `DynamicTail` (preserving `StablePrefix` KV invariance across turns).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryContextSlot {
    /// Logical scope key identifying the memory lineage.
    pub scope_key: u64,
    /// Monotonic generation at which this record was emitted.
    pub generation: u64,
    /// Pyramid depth from which this record was expanded (`0 = leaf`).
    pub depth: u8,
    /// Structural record kind (`Fact`, `Constraint`, or `RevocationTombstone`).
    pub record_kind: MemoryRecordKind,
    /// Validated public UTF-8 content (safely excised against active `Deny` boundaries).
    pub content: PublicIrText,
}

/// Modality-agnostic borrowed input bundle for constructing [`PublicMediationIr`] without any
/// LLM crate dependency (`--no-default-features` WASM-clean).
#[derive(Debug, Clone, Default)]
pub struct PublicMediationInput<'a> {
    /// Optional base system framing text.
    pub base_system: Option<&'a str>,
    /// Optional persistently mounted `Anchor` fragments registered on `ShadowCompositeBoard`.
    pub mounted_anchors: &'a [ShadowLaneFragment],
    /// Optional persistently mounted `Pull` fragments registered on `ShadowCompositeBoard`.
    pub mounted_pulls: &'a [ShadowLaneFragment],
    /// Optional persistently mounted `Deny` fragments registered on `ShadowCompositeBoard`.
    pub mounted_denies: &'a [ShadowLaneFragment],
    /// Optional turn-scoped `Anchor` fragment.
    pub anchor: Option<&'a ShadowLaneFragment>,
    /// Optional turn-scoped `Pull` fragment.
    pub pull: Option<&'a ShadowLaneFragment>,
    /// Optional turn-scoped `Deny` fragment.
    pub deny: Option<&'a ShadowLaneFragment>,
    /// Optional depth-1 branch context texts (`0..=3`).
    pub depth1_branch_contexts: [Option<&'a ShadowLaneFragment>; SHADOW_TREE_MAX_WIDTH as usize],
    /// Optional depth-2 branch context texts (`0..=3`).
    pub depth2_branch_contexts: [Option<&'a ShadowLaneFragment>; SHADOW_TREE_MAX_WIDTH as usize],
    /// Optional expanded public long-term memory slots admitted into `DynamicTail`.
    pub memory_slots: &'a [MemoryContextSlot],
}

/// Deterministic public-only in-memory mediation IR capturing spatially separated four-lane
/// pressure state (`Anchor`, `Deny` + compressed [`ExclusionBoundaryProfile`], excised `Pull`,
/// `Mediate` regime, bounded [`MemoryContextSlot`] entries, and ranked `Stage 3..=5` branches)
/// independently of target-modality lowering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicMediationIr {
    base_system: Option<String>,
    anchor_pressure: Option<String>,
    deny_boundary: Option<String>,
    exclusion_profile: Option<ExclusionBoundaryProfile>,
    pull_pressure: Option<String>,
    mediate_slot: Option<MediateEmergenceSlot>,
    memory_slots: Vec<MemoryContextSlot>,
    selected_branches: Vec<EmergentBranchSlot>,
    excised_span_count: usize,
    dropped_over_budget: usize,
}

impl PublicMediationIr {
    /// Builds a deterministic [`PublicMediationIr`] from modality-agnostic validated public inputs
    /// and the autonomous `ShadowCompositeBoard` turn outcome (`0` LLM calls, `0` I/O, `0` float).
    ///
    /// Admitted `PartitionItem` entries are matched 1:1 against source fragments by
    /// `content_digest64` (consuming each source fragment at most once), preventing duplicate
    /// concatenation when persistent mounted fragments coexist with turn-scoped fragments.
    #[must_use]
    pub fn build(input: &PublicMediationInput<'_>, shadow: &CompositeTurnOutcome) -> Self {
        let base_system = input
            .base_system
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);

        let anchor_pool = LaneSourcePool::new(input.mounted_anchors, input.anchor);
        let deny_pool = LaneSourcePool::new(input.mounted_denies, input.deny);
        let pull_pool = LaneSourcePool::new(input.mounted_pulls, input.pull);

        let mut anchor_used = [false; MAX_SOURCE_FRAGS_PER_LANE];
        let mut deny_used = [false; MAX_SOURCE_FRAGS_PER_LANE];
        let mut pull_used = [false; MAX_SOURCE_FRAGS_PER_LANE];

        let mut anchor_pressure: Option<String> = None;
        let mut deny_boundary: Option<String> = None;
        let mut pull_pressure: Option<String> = None;
        let mut mediate_admitted = false;
        let mut excised_span_count = 0usize;
        let mut dropped_over_budget = 0usize;

        if let Some(ref plan) = shadow.partition {
            dropped_over_budget = usize::from(plan.dropped_count);
            for placed in plan.stable_prefix() {
                match placed.lane {
                    EffectiveLaneKind::Anchor => {
                        if let Some(frag) =
                            anchor_pool.take_matching(placed.content_digest64, &mut anchor_used)
                        {
                            append_section_opt(&mut anchor_pressure, frag.as_str());
                        }
                    }
                    EffectiveLaneKind::Deny => {
                        if let Some(frag) =
                            deny_pool.take_matching(placed.content_digest64, &mut deny_used)
                        {
                            append_section_opt(&mut deny_boundary, frag.as_str());
                        }
                    }
                    EffectiveLaneKind::Pull | EffectiveLaneKind::Mediate => {}
                }
            }
            for placed in plan.dynamic_tail() {
                match placed.lane {
                    EffectiveLaneKind::Pull => {
                        if let Some(frag) =
                            pull_pool.take_matching(placed.content_digest64, &mut pull_used)
                        {
                            let body = if let Some(deny) = deny_boundary.as_deref() {
                                let (cleaned, excised) = excise_denied_spans(frag.as_str(), deny);
                                excised_span_count = excised_span_count.saturating_add(excised);
                                cleaned
                            } else {
                                frag.as_str().to_string()
                            };
                            append_section_opt(&mut pull_pressure, &body);
                        }
                    }
                    EffectiveLaneKind::Mediate => {
                        mediate_admitted = true;
                    }
                    EffectiveLaneKind::Deny | EffectiveLaneKind::Anchor => {}
                }
            }
        }

        // Active Deny boundary for branch and memory excision: prefer admitted partition Deny
        // boundary, falling back to turn-scoped Deny when partition is inactive (Stages 3..=5).
        let active_deny = deny_boundary
            .as_deref()
            .or_else(|| input.deny.map(ShadowLaneFragment::as_str));

        // Admit bounded first-class long-term memory slots into DynamicTail while excising any
        // active Deny spans and enforcing strict count and byte ceilings.
        let mut memory_slots = Vec::new();
        let mut memory_bytes_used = 0usize;
        for slot in input.memory_slots {
            if memory_slots.len() >= MAX_IR_MEMORY_SLOTS {
                dropped_over_budget = dropped_over_budget.saturating_add(1);
                continue;
            }
            let cleaned = if let Some(deny) = active_deny {
                let (c, excised) = excise_denied_spans(slot.content.as_str(), deny);
                excised_span_count = excised_span_count.saturating_add(excised);
                c
            } else {
                slot.content.as_str().to_string()
            };
            if cleaned.is_empty() {
                continue;
            }
            let next_bytes = memory_bytes_used.saturating_add(cleaned.len());
            if next_bytes > MAX_IR_MEMORY_BYTES {
                dropped_over_budget = dropped_over_budget.saturating_add(1);
                continue;
            }
            memory_bytes_used = next_bytes;
            memory_slots.push(MemoryContextSlot {
                scope_key: slot.scope_key,
                generation: slot.generation,
                depth: slot.depth,
                record_kind: slot.record_kind,
                content: PublicIrText::new(cleaned),
            });
        }

        let mut selected_branches = Vec::new();
        if shadow.effective_plan.allows_depth(1) {
            let mut push_branch = |depth: u8, slot: u8| {
                if let Some(frag) = lookup_branch_context(input, depth, slot) {
                    let text = if let Some(deny) = active_deny {
                        let (cleaned, excised) = excise_denied_spans(frag.as_str(), deny);
                        excised_span_count = excised_span_count.saturating_add(excised);
                        cleaned
                    } else {
                        frag.as_str().to_string()
                    };
                    if !text.is_empty() {
                        selected_branches.push(EmergentBranchSlot {
                            depth,
                            slot,
                            context: PublicIrText::new(text),
                        });
                    }
                }
            };

            match shadow.plan.action {
                ContinuationAction::BoundedSynthesis { .. } if shadow.ranked_branch_count > 0 => {
                    let count =
                        usize::from(shadow.ranked_branch_count).min(shadow.ranked_branches.len());
                    for &(depth, slot) in shadow.ranked_branches.iter().take(count) {
                        push_branch(depth, slot);
                    }
                }
                ContinuationAction::SpeculativeContinue { .. } => {
                    if let Some(slot) = shadow.selected_branch_slot {
                        push_branch(shadow.selected_branch_depth, slot);
                    }
                }
                ContinuationAction::BoundedSynthesis { .. }
                | ContinuationAction::HaltFailClosed { .. } => {}
            }
        }

        let mediate_slot = derive_mediate_slot(
            shadow.mediation,
            mediate_admitted,
            anchor_pressure.is_some(),
            pull_pressure.is_some(),
            deny_boundary.is_some(),
            excised_span_count,
            shadow.sector_prior_hit,
        );

        let exclusion_profile = deny_boundary
            .as_deref()
            .map(ExclusionBoundaryProfile::from_deny_text);

        Self {
            base_system,
            anchor_pressure,
            deny_boundary,
            exclusion_profile,
            pull_pressure,
            mediate_slot,
            memory_slots,
            selected_branches,
            excised_span_count,
            dropped_over_budget,
        }
    }

    /// Borrows the caller's base system prompt, if present.
    #[inline]
    #[must_use]
    pub fn base_system(&self) -> Option<&str> {
        self.base_system.as_deref()
    }

    /// Returns `true` when the IR carries at least one `StablePrefix` lane (`Anchor` or `Deny`).
    #[inline]
    #[must_use]
    pub const fn has_stable_lanes(&self) -> bool {
        self.anchor_pressure.is_some() || self.deny_boundary.is_some()
    }

    /// Borrows the `Anchor` lane text if admitted into `StablePrefix`.
    #[inline]
    #[must_use]
    pub fn anchor_pressure(&self) -> Option<&str> {
        self.anchor_pressure.as_deref()
    }

    /// Borrows the raw validated `Deny` boundary text if admitted into `StablePrefix`.
    #[inline]
    #[must_use]
    pub fn deny_boundary(&self) -> Option<&str> {
        self.deny_boundary.as_deref()
    }

    /// Borrows the deterministic compressed [`ExclusionBoundaryProfile`] derived from `Deny`.
    #[inline]
    #[must_use]
    pub const fn exclusion_profile(&self) -> Option<&ExclusionBoundaryProfile> {
        self.exclusion_profile.as_ref()
    }

    /// Borrows the safely excised `Pull` lane text if admitted into `DynamicTail`.
    #[inline]
    #[must_use]
    pub fn pull_pressure(&self) -> Option<&str> {
        self.pull_pressure.as_deref()
    }

    /// Returns the derived fourth-lane [`MediateEmergenceSlot`], or `None` on aligned clean turns.
    #[inline]
    #[must_use]
    pub const fn mediate_slot(&self) -> Option<MediateEmergenceSlot> {
        self.mediate_slot
    }

    /// Borrows the admitted bounded public long-term memory slots (lowered strictly into
    /// `DynamicTail` so `StablePrefix` KV reuse stays invariant).
    #[inline]
    #[must_use]
    pub fn memory_slots(&self) -> &[MemoryContextSlot] {
        &self.memory_slots
    }

    /// Borrows the projected `Stage 3..=5` surviving branch slots in rank order.
    #[inline]
    #[must_use]
    pub fn selected_branches(&self) -> &[EmergentBranchSlot] {
        &self.selected_branches
    }

    /// Returns total denied spans safely excised from `Pull`, memory slots, and branch contexts.
    #[inline]
    #[must_use]
    pub const fn excised_span_count(&self) -> usize {
        self.excised_span_count
    }

    /// Returns count of partition or memory items dropped due to budget ceilings.
    #[inline]
    #[must_use]
    pub const fn dropped_over_budget(&self) -> usize {
        self.dropped_over_budget
    }
}

struct LaneSourcePool<'a> {
    mounted: &'a [ShadowLaneFragment],
    turn: Option<&'a ShadowLaneFragment>,
}

impl<'a> LaneSourcePool<'a> {
    #[inline]
    const fn new(mounted: &'a [ShadowLaneFragment], turn: Option<&'a ShadowLaneFragment>) -> Self {
        Self { mounted, turn }
    }

    fn take_matching(
        &self,
        digest64: u64,
        used: &mut [bool; MAX_SOURCE_FRAGS_PER_LANE],
    ) -> Option<&'a ShadowLaneFragment> {
        let mounted_cap = self.mounted.len().min(MAX_MOUNT_FRAGMENTS_PER_LANE);
        for (idx, frag) in self.mounted.iter().take(mounted_cap).enumerate() {
            if !used[idx] && frag.content_digest64() == digest64 {
                used[idx] = true;
                return Some(frag);
            }
        }
        let turn_slot = MAX_MOUNT_FRAGMENTS_PER_LANE;
        if let Some(frag) = self.turn
            && !used[turn_slot]
            && frag.content_digest64() == digest64
        {
            used[turn_slot] = true;
            return Some(frag);
        }
        None
    }
}

fn derive_mediate_slot(
    mediation: Option<MediationVerdict>,
    mediate_admitted: bool,
    has_anchor: bool,
    has_pull: bool,
    has_deny: bool,
    excised_span_count: usize,
    sector_prior_hit: bool,
) -> Option<MediateEmergenceSlot> {
    if !mediate_admitted {
        return None;
    }
    let med = mediation?;
    if (med.active_mask & 0b1000) == 0 {
        return None;
    }
    let direct_collision = med.denied_overlap_units > 0 || excised_span_count > 0;
    let tension_active = direct_collision
        || med.friction_q7 > 0
        || med.outside_anchor_units > 0
        || med.mediate_lacuna.code() == LACUNA_CODE_EXTERIOR;
    if !tension_active {
        return None;
    }
    let regime = if direct_collision {
        MediationRegime::DirectTension
    } else {
        MediationRegime::ConstrainedSynthesis
    };
    Some(MediateEmergenceSlot {
        regime,
        has_anchor,
        has_pull,
        has_deny,
        friction_q7: med.friction_q7,
        denied_overlap_units: med.denied_overlap_units,
        outside_anchor_units: med.outside_anchor_units,
        excised_span_count: excised_span_count.min(usize::from(u16::MAX)) as u16,
        sector_prior_hit,
    })
}

fn lookup_branch_context<'a>(
    input: &PublicMediationInput<'a>,
    depth: u8,
    slot: u8,
) -> Option<&'a ShadowLaneFragment> {
    let idx = usize::from(slot);
    match depth {
        1 => input.depth1_branch_contexts.get(idx).copied().flatten(),
        2 => input.depth2_branch_contexts.get(idx).copied().flatten(),
        _ => None,
    }
}

fn append_section_opt(dst: &mut Option<String>, part: &str) {
    if part.is_empty() {
        return;
    }
    match dst {
        Some(existing) => {
            existing.push('\n');
            existing.push_str(part);
        }
        None => *dst = Some(part.to_string()),
    }
}

fn normalize_crlf_to_lf(raw: String) -> String {
    if !raw.as_bytes().contains(&b'\r') {
        return raw;
    }
    let mut out = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let mut seg_start = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\r' {
            out.push_str(&raw[seg_start..i]);
            out.push('\n');
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 2;
            } else {
                i += 1;
            }
            seg_start = i;
        } else {
            i += 1;
        }
    }
    if seg_start < bytes.len() {
        out.push_str(&raw[seg_start..]);
    }
    out
}

#[inline]
const fn is_clause_delimiter(ch: char) -> bool {
    matches!(
        ch,
        '\n' | '\r'
            | '\t'
            | ','
            | ';'
            | ':'
            | '('
            | ')'
            | '['
            | ']'
            | '{'
            | '}'
            | '!'
            | '?'
            | '"'
            | '\''
            | '/'
            | '\\'
            | '|'
            | '='
            | '+'
            | '*'
            | '<'
            | '>'
            | '~'
            | '^'
            | '`'
            | '#'
            | '@'
            | '&'
            | '%'
            | '$'
            | '\u{3000}'
            | '\u{3001}'
            | '\u{3002}'
            | '\u{3008}'..='\u{3011}'
            | '\u{3014}'..='\u{301B}'
            | '\u{301C}'
            | '\u{30FB}'
            | '\u{2026}'
            | '\u{FF01}'
            | '\u{FF08}'
            | '\u{FF09}'
            | '\u{FF0C}'
            | '\u{FF0E}'
            | '\u{FF1A}'
            | '\u{FF1B}'
            | '\u{FF1F}'
    )
}

#[inline]
const fn is_ascii_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric()
}

pub(crate) fn split_structural_clauses(text: &str) -> Vec<&str> {
    let mut clauses = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0usize;
    for (idx, ch) in text.char_indices() {
        let is_period_break = ch == '.' && {
            let prev_alnum = idx > 0 && bytes[idx - 1].is_ascii_alphanumeric();
            let next_alnum = idx + 1 < bytes.len() && bytes[idx + 1].is_ascii_alphanumeric();
            !(prev_alnum && next_alnum)
        };
        if is_clause_delimiter(ch) || is_period_break {
            let seg = text[start..idx].trim();
            if !seg.is_empty() {
                clauses.push(seg);
            }
            start = idx + ch.len_utf8();
        }
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        clauses.push(tail);
    }
    clauses
}

fn push_unique_term<'a>(terms: &mut Vec<&'a str>, term: &'a str) {
    let trimmed = term.trim();
    if !trimmed.is_empty() && !terms.contains(&trimmed) {
        terms.push(trimmed);
    }
}

fn is_identifier_or_non_prose_token(tok: &str) -> bool {
    if !tok.is_ascii() {
        return true;
    }
    let bytes = tok.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let has_underscore = bytes.contains(&b'_');
    let has_hyphen = bytes.contains(&b'-') && bytes.len() >= 4;
    let has_dot = bytes.contains(&b'.') && bytes.len() >= 4;
    let has_digit = bytes.iter().any(u8::is_ascii_digit) && bytes.len() >= 2;
    let has_internal_upper = bytes[1..].iter().any(u8::is_ascii_uppercase);
    let all_caps_acronym = bytes.len() >= 2 && bytes.iter().all(u8::is_ascii_uppercase);
    has_underscore || has_hyphen || has_dot || has_digit || has_internal_upper || all_caps_acronym
}

fn is_titlecase_word(tok: &str) -> bool {
    let bytes = tok.as_bytes();
    bytes.len() >= 2
        && bytes[0].is_ascii_uppercase()
        && bytes[1..].iter().any(u8::is_ascii_lowercase)
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'-')
}

/// Extracts phrase- and identifier-safe `Deny` spans without decomposing natural-language prose
/// into bare function words (`is`, `a`, `in`, `the`, `and`), Japanese particles, or single
/// homographs (`apple`, `Java`, `Python`, `Amazon`).
fn collect_deny_terms(deny_text: &str) -> Vec<&str> {
    let clauses = split_structural_clauses(deny_text);
    let multi_clause = clauses.len() > 1;
    let mut terms: Vec<&str> = Vec::new();

    for clause in clauses {
        if !clause.contains(' ') {
            let tiny_lower_ascii = clause.is_ascii()
                && clause.len() <= 2
                && clause.bytes().all(|b| b.is_ascii_lowercase());
            if !(multi_clause && tiny_lower_ascii) {
                push_unique_term(&mut terms, clause);
            }
            continue;
        }

        let mut word_spans: Vec<(usize, usize, &str)> = Vec::new();
        let mut pos = 0usize;
        for part in clause.split(' ') {
            let start = pos;
            let end = pos + part.len();
            pos = end + 1;
            if !part.is_empty() {
                word_spans.push((start, end, part));
            }
        }

        if word_spans.len() <= 3
            && word_spans
                .iter()
                .all(|(_, _, w)| is_identifier_or_non_prose_token(w))
        {
            for &(_, _, w) in &word_spans {
                push_unique_term(&mut terms, w);
            }
            continue;
        }

        push_unique_term(&mut terms, clause);
        let mut idx = 0usize;
        while idx < word_spans.len() {
            let (run_start, _, word) = word_spans[idx];
            if is_identifier_or_non_prose_token(word) {
                push_unique_term(&mut terms, word);
            }
            if is_titlecase_word(word) {
                let mut end_idx = idx;
                while end_idx + 1 < word_spans.len() && is_titlecase_word(word_spans[end_idx + 1].2)
                {
                    end_idx += 1;
                }
                if end_idx > idx {
                    let run_end = word_spans[end_idx].1;
                    push_unique_term(&mut terms, &clause[run_start..run_end]);
                    idx = end_idx + 1;
                    continue;
                }
            }
            idx += 1;
        }
    }

    terms.sort_by_key(|t| core::cmp::Reverse(t.len()));
    terms
}

fn starts_with_case_folded(rem: &str, term: &str) -> Option<usize> {
    let mut rem_chars = rem.char_indices();
    let mut end_byte = 0usize;
    for tc in term.chars() {
        let (idx, rc) = rem_chars.next()?;
        if !rc.to_lowercase().eq(tc.to_lowercase()) {
            return None;
        }
        end_byte = idx + rc.len_utf8();
    }
    Some(end_byte)
}

fn excise_single_pass(src: &str, deny_terms: &[&str]) -> (String, usize) {
    let mut out = String::with_capacity(src.len());
    let mut excised = 0usize;
    let bytes = src.as_bytes();
    let mut pos = 0usize;

    while pos < src.len() {
        let rem = &src[pos..];
        let mut matched_len: Option<usize> = None;

        for &term in deny_terms {
            if term.is_ascii() {
                if rem.len() < term.len() {
                    continue;
                }
                let prev_ok = pos == 0 || !is_ascii_word_byte(bytes[pos - 1]);
                let next_pos = pos + term.len();
                let next_ok = next_pos == bytes.len() || !is_ascii_word_byte(bytes[next_pos]);
                if prev_ok
                    && next_ok
                    && rem.as_bytes()[..term.len()].eq_ignore_ascii_case(term.as_bytes())
                {
                    matched_len = Some(term.len());
                    break;
                }
            } else if let Some(mlen) = starts_with_case_folded(rem, term) {
                matched_len = Some(mlen);
                break;
            }
        }

        if let Some(mlen) = matched_len {
            excised = excised.saturating_add(1);
            pos += mlen;
            if pos < bytes.len()
                && bytes[pos] == b' '
                && (out.is_empty() || out.ends_with(' ') || out.ends_with('\n'))
            {
                pos += 1;
            }
            continue;
        }

        let Some(ch) = rem.chars().next() else {
            break;
        };
        if !(ch == ' ' && (out.is_empty() || out.ends_with(' ') || out.ends_with('\n'))) {
            out.push(ch);
        }
        pos += ch.len_utf8();
    }

    (out.trim().to_string(), excised)
}

/// UTF-8 char-boundary-safe `Deny` excision over `pull_text` targeting phrase- and
/// identifier-safe `Deny` spans with bounded fixed-point iteration (`<= 4` passes) without
/// shredding English function words, Japanese particles, or shared homographs.
pub(crate) fn excise_denied_spans(pull_text: &str, deny_text: &str) -> (String, usize) {
    if pull_text.is_empty() || deny_text.is_empty() {
        return (pull_text.to_string(), 0);
    }

    let deny_terms = collect_deny_terms(deny_text);
    if deny_terms.is_empty() {
        return (pull_text.to_string(), 0);
    }

    let mut current = pull_text.to_string();
    let mut total_excised = 0usize;
    for _ in 0..MAX_EXCISION_PASSES {
        let (next, pass_excised) = excise_single_pass(&current, &deny_terms);
        total_excised = total_excised.saturating_add(pass_excised);
        current = next;
        if pass_excised == 0 || current.is_empty() {
            break;
        }
    }
    (current, total_excised)
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PublicIrText>();
    assert_send_sync::<ShadowLaneFragment>();
    assert_send_sync::<MediationRegime>();
    assert_send_sync::<MediateEmergenceSlot>();
    assert_send_sync::<EmergentBranchSlot>();
    assert_send_sync::<MemoryContextSlot>();
    assert_send_sync::<PublicMediationIr>();
};

#[cfg(test)]
mod tests {
    use liminika_shadow::{ExpansionPolicy, MountLaneKind, NullContextProvider};

    use super::*;
    use crate::shadow::control::{CompositeTurnRequest, ShadowAblationStage, ShadowCompositeBoard};

    #[test]
    fn prose_deny_excision_protects_english_function_words_homographs_and_domains() {
        let corp_deny = concat!(
            "Apple Inc. is a consumer electronics corporation headquartered in Cupertino, ",
            "California. Its hardware and software ecosystem includes iPhone, MacBook, ",
            "iPad, Apple Watch, iOS, macOS, iCloud, and the App Store."
        );
        let fruit_pull = concat!(
            "Orchard apples are deciduous pome fruits grown on temperate agricultural farms. ",
            "An apple harvest in a cold-chain workflow is sold as fresh produce."
        );
        let (cleaned_fruit, n_fruit) = excise_denied_spans(fruit_pull, corp_deny);
        assert_eq!(n_fruit, 0);
        assert_eq!(cleaned_fruit, fruit_pull);

        let contaminated_pull =
            "Orchard apple logistics using Apple Inc. and iPhone tools in a farm.";
        let (cleaned_mix, n_mix) = excise_denied_spans(contaminated_pull, corp_deny);
        assert!(n_mix >= 2);
        assert!(!cleaned_mix.contains("Apple Inc"));
        assert!(!cleaned_mix.contains("iPhone"));
        assert!(cleaned_mix.contains("Orchard apple logistics"));
        assert!(cleaned_mix.contains("in a farm."));

        let amazon_deny = concat!(
            "Amazon.com is a retail and cloud computing corporation headquartered in Seattle, ",
            "Washington. Its platforms include AWS, EC2, S3, and Kindle."
        );
        let river_pull = concat!(
            "The Amazon River basin and Amazon rainforest form a large tropical river ",
            "ecosystem in South America."
        );
        let (cleaned_river, n_river) = excise_denied_spans(river_pull, amazon_deny);
        assert_eq!(n_river, 0);
        assert_eq!(cleaned_river, river_pull);
    }

    #[test]
    fn persistent_mounted_and_turn_fragments_match_one_to_one_without_k_plus_one_duplication() {
        let mounted_a1 =
            ShadowLaneFragment::parse_public("mounted_anchor_alpha policy").expect("m1");
        let mounted_a2 =
            ShadowLaneFragment::parse_public("mounted_anchor_beta policy").expect("m2");
        let turn_a = ShadowLaneFragment::parse_public("turn_anchor_gamma").expect("ta");
        let mounted_d = ShadowLaneFragment::parse_public("forbidden_token").expect("md");
        let turn_p =
            ShadowLaneFragment::parse_public("turn_pull_delta forbidden_token ok").expect("tp");

        let mut board = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FramePartition,
        )
        .expect("board");
        board
            .mount_fragment(MountLaneKind::Anchor, mounted_a1.fragment())
            .expect("mount a1");
        board
            .mount_fragment(MountLaneKind::Anchor, mounted_a2.fragment())
            .expect("mount a2");
        board
            .mount_fragment(MountLaneKind::Deny, mounted_d.fragment())
            .expect("mount d");

        let comp_req = CompositeTurnRequest {
            ablation_stage: Some(ShadowAblationStage::FramePartition),
            anchor_fragment: Some(turn_a.fragment()),
            pull_fragment: Some(turn_p.fragment()),
            ..CompositeTurnRequest::default()
        };
        let outcome = board
            .step_public(&comp_req, &NullContextProvider)
            .expect("step");

        // Case 1: Only turn fragment text provided (persistent texts omitted) -> turn fragment
        // must appear at most ONCE (never 3x / k+1 duplication).
        let turn_only_in = PublicMediationInput {
            anchor: Some(&turn_a),
            pull: Some(&turn_p),
            ..PublicMediationInput::default()
        };
        let ir_turn_only = PublicMediationIr::build(&turn_only_in, &outcome);
        assert_eq!(ir_turn_only.anchor_pressure(), Some("turn_anchor_gamma"));

        // Case 2: Both persistent and turn fragments supplied -> each admitted digest maps 1:1.
        let mounted_anchors = [mounted_a1.clone(), mounted_a2.clone()];
        let mounted_denies = [mounted_d.clone()];
        let mem_slots = [
            MemoryContextSlot {
                scope_key: 7,
                generation: 42,
                depth: 1,
                record_kind: MemoryRecordKind::Fact,
                content: PublicIrText::new("retained_fact forbidden_token clean"),
            },
            MemoryContextSlot {
                scope_key: 7,
                generation: 43,
                depth: 0,
                record_kind: MemoryRecordKind::Constraint,
                content: PublicIrText::new("constraint_alpha"),
            },
        ];
        let full_in = PublicMediationInput {
            base_system: Some("Base framing."),
            mounted_anchors: &mounted_anchors,
            mounted_denies: &mounted_denies,
            anchor: Some(&turn_a),
            pull: Some(&turn_p),
            memory_slots: &mem_slots,
            ..PublicMediationInput::default()
        };
        let ir_full = PublicMediationIr::build(&full_in, &outcome);
        let anchor_txt = ir_full.anchor_pressure().expect("anchor");
        assert_eq!(anchor_txt.matches("mounted_anchor_alpha policy").count(), 1);
        assert_eq!(anchor_txt.matches("mounted_anchor_beta policy").count(), 1);
        assert_eq!(anchor_txt.matches("turn_anchor_gamma").count(), 1);
        assert_eq!(ir_full.deny_boundary(), Some("forbidden_token"));
        let pull_txt = ir_full.pull_pressure().expect("pull");
        assert!(!pull_txt.contains("forbidden_token"));
        assert!(pull_txt.contains("turn_pull_delta"));

        // Memory slots are first-class, bounded, and Deny-excised.
        assert_eq!(ir_full.memory_slots().len(), 2);
        assert!(
            !ir_full.memory_slots()[0]
                .content
                .as_str()
                .contains("forbidden_token")
        );
        assert!(
            ir_full.memory_slots()[0]
                .content
                .as_str()
                .contains("retained_fact")
        );
        assert_eq!(
            ir_full.memory_slots()[1].content.as_str(),
            "constraint_alpha"
        );
        assert!(ir_full.excised_span_count() >= 2);
    }

    #[test]
    fn wasm_non_llm_mediation_ir_enforces_memory_slot_count_and_byte_caps() {
        let mut board = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FramePartition,
        )
        .expect("board");
        let outcome = board
            .step_public(&CompositeTurnRequest::default(), &NullContextProvider)
            .expect("step");

        let huge_slots: Vec<MemoryContextSlot> = (0..24u64)
            .map(|i| MemoryContextSlot {
                scope_key: 1,
                generation: i + 1,
                depth: 0,
                record_kind: MemoryRecordKind::Fact,
                content: PublicIrText::new(format!("slot_{i:02}_{}", "x".repeat(400))),
            })
            .collect();

        let input = PublicMediationInput {
            memory_slots: &huge_slots,
            ..PublicMediationInput::default()
        };
        let ir = PublicMediationIr::build(&input, &outcome);
        let total_bytes: usize = ir.memory_slots().iter().map(|s| s.content.len()).sum();
        assert!(ir.memory_slots().len() <= MAX_IR_MEMORY_SLOTS);
        assert!(total_bytes <= MAX_IR_MEMORY_BYTES);
        assert!(ir.dropped_over_budget() > 0);
    }
}
