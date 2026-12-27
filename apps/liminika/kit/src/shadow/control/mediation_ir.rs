// name: apps/liminika/kit/src/shadow/control/mediation_ir.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lightweight in-memory four-lane emergent mediation projection IR (`feature = "llama"`,
//! `0` float, `0` direct OS I/O, `0` external deps, `0` new `declassify`, `0` model-name or
//! topic hardcoding).
//!
//! Separates deterministic four-lane pressure structuring (`Anchor`, `Deny`, `Pull`, and
//! auto-derived `Mediate` synthesis space plus ranked `Stage 3..=5` branch slots) from wire
//! lowering so invariant `StablePrefix` boundaries preserve KV cache reuse while `DynamicTail`
//! emits clean domain-neutral mediation framing instead of raw numeric markers.
//!
//! # `INV-09` Compile-Time Confinement
//! Confined turn types cannot construct or populate [`PublicMediationIr`]:
//!
//! ```compile_fail,E0308
//! use liminika_kit::{PublicMediationIr, ShadowLlamaTurnInput};
//! use liminika_shadow::ConfinedContinuationPlan;
//!
//! fn reject_confined_outcome(input: &ShadowLlamaTurnInput, plan: &ConfinedContinuationPlan) {
//!     let _ = PublicMediationIr::build(input, plan);
//! }
//! ```
//!
//! ```compile_fail,E0308
//! use liminika_kit::EmergentBranchSlot;
//! use liminika_llm::confinement::ConfinedText;
//!
//! fn reject_confined_branch(secret: ConfinedText) {
//!     let _ = EmergentBranchSlot {
//!         depth: 1,
//!         slot: 0,
//!         context: secret,
//!     };
//! }
//! ```

use liminika_llm::confinement::PublicText;
use liminika_runtime::LACUNA_CODE_EXTERIOR;
use liminika_shadow::{ContinuationAction, EffectiveLaneKind, MediationVerdict};

use crate::shadow::control::ablation::CompositeTurnOutcome;
use crate::shadow::control::llama_bridge::{ShadowLaneFragment, ShadowLlamaTurnInput};

const MAX_EXCISION_PASSES: usize = 4;

const HEADER_ANCHOR: &str = "[ANCHOR - Structural Foundation]";
const HEADER_EXCLUSION: &str = "[EXCLUSION BOUNDARY - Strictly Off-Limits]";
const EXCLUSION_RULE: &str = concat!(
    "The following reference describes an excluded domain and its associated entities, ",
    "products, tools, and terminology. Do not use, blend, mention, or negate anything from ",
    "this excluded domain; omit it completely and silently:"
);
const HEADER_PULL: &str = "[PULL - Active Domain Focus]";
const HEADER_MEDIATE_SYNTHESIS: &str = "[MEDIATE - Emergent Domain Synthesis]";
const HEADER_MEDIATE_TENSION: &str = "[MEDIATE - Emergent Domain Synthesis (Boundary Active)]";
const HEADER_MEDIATE_BOUNDARY: &str = "[MEDIATE - Boundary Synthesis]";
const MEDIATE_SYNTHESIS_BODY: &str = concat!(
    "Synthesize a coherent solution strictly at the intersection of [ANCHOR] and [PULL]. ",
    "Interpret any ambiguous terms exclusively through [PULL] grounded in [ANCHOR], while ",
    "silently omitting every concept, brand, product, or tool from [EXCLUSION BOUNDARY]. ",
    "Respond in the same language as the request."
);
const MEDIATE_TENSION_BODY: &str = concat!(
    "Resolve conflicting pressures strictly at the intersection of [ANCHOR] and [PULL]. ",
    "Conflicting spans were excised; interpret all ambiguous terms exclusively through [PULL] ",
    "grounded in [ANCHOR], while silently omitting every concept, brand, product, or tool ",
    "from [EXCLUSION BOUNDARY]. Respond in the same language as the request."
);
const MEDIATE_PULL_ONLY_BODY: &str = concat!(
    "Ground the response strictly in [PULL], while silently omitting every concept, brand, ",
    "product, or tool from [EXCLUSION BOUNDARY]. Respond in the same language as the request."
);
const MEDIATE_ANCHOR_ONLY_BODY: &str = concat!(
    "Ground the response strictly in [ANCHOR], while silently omitting every concept, brand, ",
    "product, or tool from [EXCLUSION BOUNDARY]. Respond in the same language as the request."
);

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
/// structured telemetry while lowering exclusively to clean, model-agnostic structural directives
/// (never emitting opaque numeric markers into model prompts).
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
    /// Count of spans excised from `Pull` and selected branch contexts against `Deny`.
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
    pub context: PublicText,
}

/// Deterministic public-only in-memory projection IR mediating `ShadowCompositeBoard` outcomes
/// onto wire-level `StablePrefix` (`system_prompt`) and `DynamicTail` (`packed_context`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicMediationIr {
    base_system: Option<String>,
    anchor_pressure: Option<String>,
    deny_boundary: Option<String>,
    pull_pressure: Option<String>,
    mediate_slot: Option<MediateEmergenceSlot>,
    selected_branches: Vec<EmergentBranchSlot>,
    excised_span_count: usize,
    dropped_over_budget: usize,
}

impl PublicMediationIr {
    /// Builds a deterministic [`PublicMediationIr`] from validated public turn inputs and the
    /// autonomous `ShadowCompositeBoard` turn outcome (`0` LLM calls, `0` I/O, `0` float).
    #[must_use]
    pub fn build(input: &ShadowLlamaTurnInput, shadow: &CompositeTurnOutcome) -> Self {
        let base_system = input
            .request
            .system_prompt
            .as_ref()
            .map(PublicText::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);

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
                        if let Some(ref frag) = input.anchor {
                            append_section_opt(&mut anchor_pressure, frag.as_str());
                        }
                    }
                    EffectiveLaneKind::Deny => {
                        if let Some(ref frag) = input.deny {
                            append_section_opt(&mut deny_boundary, frag.as_str());
                        }
                    }
                    EffectiveLaneKind::Pull | EffectiveLaneKind::Mediate => {}
                }
            }
            for placed in plan.dynamic_tail() {
                match placed.lane {
                    EffectiveLaneKind::Pull => {
                        if let Some(ref frag) = input.pull {
                            let body = if let Some(ref deny) = input.deny {
                                let (cleaned, excised) =
                                    excise_denied_spans(frag.as_str(), deny.as_str());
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

        let mut selected_branches = Vec::new();
        if shadow.effective_plan.allows_depth(1) {
            let deny_str = input.deny.as_ref().map(ShadowLaneFragment::as_str);
            let mut push_branch = |depth: u8, slot: u8| {
                if let Some(frag) = lookup_branch_context(input, depth, slot) {
                    let text = if let Some(deny) = deny_str {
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
                            context: PublicText::new(text),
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

        Self {
            base_system,
            anchor_pressure,
            deny_boundary,
            pull_pressure,
            mediate_slot,
            selected_branches,
            excised_span_count,
            dropped_over_budget,
        }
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

    /// Borrows the `Deny` exclusion boundary text if admitted into `StablePrefix`.
    #[inline]
    #[must_use]
    pub fn deny_boundary(&self) -> Option<&str> {
        self.deny_boundary.as_deref()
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

    /// Borrows the projected `Stage 3..=5` surviving branch slots in rank order.
    #[inline]
    #[must_use]
    pub fn selected_branches(&self) -> &[EmergentBranchSlot] {
        &self.selected_branches
    }

    /// Returns total denied spans safely excised from `Pull` and branch contexts.
    #[inline]
    #[must_use]
    pub const fn excised_span_count(&self) -> usize {
        self.excised_span_count
    }

    /// Returns count of partition items dropped due to budget ceilings.
    #[inline]
    #[must_use]
    pub const fn dropped_over_budget(&self) -> usize {
        self.dropped_over_budget
    }

    /// Lowers the invariant `StablePrefix` (`base_system` + `[ANCHOR]` + `[EXCLUSION BOUNDARY]`)
    /// into a deterministic, KV-cache-stable string.
    ///
    /// Places `[ANCHOR]` before `[EXCLUSION BOUNDARY]` with explicit silent-omission framing so
    /// undirected `Deny` reference prose never acts as positive persona priming while preserving
    /// 100% byte-identity across unchanged turns and immediate invalidation on lane flips.
    #[must_use]
    pub fn lower_stable_prefix(&self) -> String {
        let mut out = String::new();
        if let Some(ref base) = self.base_system {
            append_block(&mut out, base);
        }
        if let Some(ref anchor) = self.anchor_pressure {
            let block = format!("{HEADER_ANCHOR}\n{anchor}");
            append_block(&mut out, &block);
        }
        if let Some(ref deny) = self.deny_boundary {
            let block = format!("{HEADER_EXCLUSION}\n{EXCLUSION_RULE}\n{deny}");
            append_block(&mut out, &block);
        }
        out
    }

    /// Lowers the per-turn `DynamicTail` (`[PULL]` + structured `[MEDIATE]` emergence slot +
    /// ranked `Stage 3..=5` `[BRANCH]` slots) without injecting opaque internal numeric tags.
    #[must_use]
    pub fn lower_dynamic_tail(&self) -> String {
        let mut out = String::new();
        if let Some(ref pull) = self.pull_pressure {
            let block = format!("{HEADER_PULL}\n{pull}");
            append_block(&mut out, &block);
        }
        if let Some(slot) = self.mediate_slot {
            let (header, body) = match (slot.regime, slot.has_anchor, slot.has_pull) {
                (MediationRegime::DirectTension, true, true) => {
                    (HEADER_MEDIATE_TENSION, MEDIATE_TENSION_BODY)
                }
                (MediationRegime::ConstrainedSynthesis, true, true) => {
                    (HEADER_MEDIATE_SYNTHESIS, MEDIATE_SYNTHESIS_BODY)
                }
                (_, false, true) => (HEADER_MEDIATE_BOUNDARY, MEDIATE_PULL_ONLY_BODY),
                (_, true, false) => (HEADER_MEDIATE_BOUNDARY, MEDIATE_ANCHOR_ONLY_BODY),
                (_, false, false) => (HEADER_MEDIATE_BOUNDARY, MEDIATE_SYNTHESIS_BODY),
                (MediationRegime::Aligned, true, true) => {
                    (HEADER_MEDIATE_SYNTHESIS, MEDIATE_SYNTHESIS_BODY)
                }
            };
            let block = format!("{header}\n{body}");
            append_block(&mut out, &block);
        }
        for br in &self.selected_branches {
            let block = format!(
                "[BRANCH d{}:s{}]\n{}",
                br.depth,
                br.slot,
                br.context.as_str()
            );
            append_block(&mut out, &block);
        }
        out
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

fn lookup_branch_context(
    input: &ShadowLlamaTurnInput,
    depth: u8,
    slot: u8,
) -> Option<&ShadowLaneFragment> {
    let idx = usize::from(slot);
    match depth {
        1 => input.depth1_branch_contexts.get(idx)?.as_ref(),
        2 => input.depth2_branch_contexts.get(idx)?.as_ref(),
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

fn append_block(dst: &mut String, part: &str) {
    if part.is_empty() {
        return;
    }
    if !dst.is_empty() {
        dst.push_str("\n\n");
    }
    dst.push_str(part);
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

fn split_structural_clauses(text: &str) -> Vec<&str> {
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

        // Collect (start_byte, end_byte, slice) for space-separated tokens inside this clause.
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

        // Short identifier/non-prose token lists (e.g., `forbidden_secret leaked_key` or
        // `forbidden_secret <CJK>`) split cleanly into exact identifier tokens.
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

        // Natural-language multi-word clause: retain full phrase, distinctive technical
        // identifiers/CamelCase/acronyms/domains, and multi-word TitleCase proper-noun runs.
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
    assert_send_sync::<MediationRegime>();
    assert_send_sync::<MediateEmergenceSlot>();
    assert_send_sync::<EmergentBranchSlot>();
    assert_send_sync::<PublicMediationIr>();
};

#[cfg(test)]
mod tests {
    use super::*;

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

        let java_deny = concat!(
            "Java is an object-oriented programming language running on the JVM with bytecode ",
            "execution. Its toolchain includes the JDK compiler, Maven, Gradle, and Spring Boot."
        );
        let coffee_pull = concat!(
            "Java Island in Indonesia is a historic agricultural region known for Java coffee ",
            "production and highland Arabica cultivation."
        );
        let (cleaned_coffee, n_coffee) = excise_denied_spans(coffee_pull, java_deny);
        assert_eq!(n_coffee, 0);
        assert_eq!(cleaned_coffee, coffee_pull);
    }

    #[test]
    fn ir_lowers_four_lanes_cleanly_without_raw_friction_tags() {
        use liminika_llm::wire_error::{LoopbackTarget, WireDialect};
        use liminika_shadow::{ExpansionPolicy, NullContextProvider};

        use crate::shadow::control::{
            CompositeTurnRequest, ShadowAblationStage, ShadowCompositeBoard,
        };

        let target = LoopbackTarget::ipv4_loopback(8080).expect("target");
        let mut req = liminika_llm::wire::PublicCompletionRequest::new(
            target,
            WireDialect::OpenAiChatCompletions,
            PublicText::new("local"),
            PublicText::new("Propose one solution."),
        );
        req.system_prompt = Some(PublicText::new("Respond concisely."));

        let anchor = ShadowLaneFragment::parse_public(
            "Commercial software planning and automated inventory pricing workflows.",
        )
        .expect("anchor");
        let pull = ShadowLaneFragment::parse_public(
            "Orchard produce harvest grading, cold-chain storage, and fresh cider pressing.",
        )
        .expect("pull");
        let deny = ShadowLaneFragment::parse_public(
            "Consumer electronics hardware ecosystem including smartphones and cloud apps.",
        )
        .expect("deny");

        let mut input = ShadowLlamaTurnInput::new(req);
        input.anchor = Some(anchor.clone());
        input.pull = Some(pull.clone());
        input.deny = Some(deny.clone());

        let mut board = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FramePartition,
        )
        .expect("board");
        let comp_req = CompositeTurnRequest {
            ablation_stage: Some(ShadowAblationStage::FramePartition),
            anchor_fragment: Some(anchor.fragment()),
            pull_fragment: Some(pull.fragment()),
            deny_fragment: Some(deny.fragment()),
            ..CompositeTurnRequest::default()
        };
        let outcome = board
            .step_public(&comp_req, &NullContextProvider)
            .expect("step");
        let ir = PublicMediationIr::build(&input, &outcome);
        assert!(ir.has_stable_lanes());
        let slot = ir.mediate_slot().expect("mediate slot active");
        assert!(slot.has_anchor && slot.has_pull && slot.has_deny);
        assert_eq!(slot.regime, MediationRegime::ConstrainedSynthesis);

        let prefix = ir.lower_stable_prefix();
        let tail = ir.lower_dynamic_tail();
        assert!(prefix.contains(HEADER_ANCHOR));
        assert!(prefix.contains(HEADER_EXCLUSION));
        let anchor_pos = prefix.find(HEADER_ANCHOR).expect("anchor pos");
        let excl_pos = prefix.find(HEADER_EXCLUSION).expect("excl pos");
        assert!(anchor_pos < excl_pos);
        assert!(tail.contains(HEADER_PULL));
        assert!(tail.contains(HEADER_MEDIATE_SYNTHESIS));
        assert!(!tail.contains("friction_q7="));
        assert!(!tail.contains("denied_overlap="));
    }
}
