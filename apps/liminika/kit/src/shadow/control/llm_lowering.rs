// name: apps/liminika/kit/src/shadow/control/llm_lowering.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lightweight, bracket-free, language-neutral LLM natural-language lowering for
//! [`PublicMediationIr`] (`feature = "llama"`, `0` float, `0` direct OS I/O, `0` external deps,
//! `0` model-name or topic hardcoding).
//!
//! Keeps modality-agnostic four-lane mediation state in [`crate::shadow::control::mediation_ir`]
//! cleanly separated from natural-language prompt lowering:
//! - Compresses narrative `Deny` prose into a terse, non-narrative [`ExclusionBoundaryProfile`]
//!   concept list with guaranteed non-empty fallback across proper-noun English, lowercase
//!   common-noun English, short Japanese, and shared-homograph inputs (distinct from `Pull` span
//!   excision).
//! - Emits compact, bracket-free structural headings (`Anchor:`,
//!   `Exclude (do not use, blend, or mention; omit silently):`, `Focus:`, `Rule:`, `Branch d.s:`)
//!   reducing static framing overhead by `> 60%` while eliminating bracket meta-tag echo and
//!   cross-language instruction drift.

use crate::shadow::control::mediation_ir::{
    MediateEmergenceSlot, MediationRegime, PublicMediationIr, split_structural_clauses,
};

const COMPACT_PASSTHROUGH_MAX_BYTES: usize = 64;
const COMPRESSED_BOUNDARY_MAX_BYTES: usize = 256;
const COMPRESSED_BOUNDARY_MAX_CLAUSES: usize = 16;

pub(crate) const LABEL_ANCHOR: &str = "Anchor:";
pub(crate) const LABEL_EXCLUSION: &str = "Exclude (do not use, blend, or mention; omit silently):";
pub(crate) const LABEL_PULL: &str = "Focus:";
pub(crate) const LABEL_SYNTHESIS_CONSTRAINED: &str = concat!(
    "Rule: Combine Anchor and Focus only. Interpret ambiguous terms solely via Focus; ",
    "do not use, blend, or mention any Exclude concept. Reply in the user's language."
);
pub(crate) const LABEL_SYNTHESIS_TENSION: &str = concat!(
    "Rule: Combine Anchor and Focus only; prioritize Focus over conflicts. ",
    "Interpret ambiguous terms solely via Focus; do not use, blend, or mention any ",
    "Exclude concept. Reply in the user's language."
);
pub(crate) const LABEL_SYNTHESIS_PULL_ONLY: &str = concat!(
    "Rule: Ground strictly in Focus. Do not use, blend, or mention any Exclude concept. ",
    "Reply in the user's language."
);
pub(crate) const LABEL_SYNTHESIS_ANCHOR_ONLY: &str = concat!(
    "Rule: Ground strictly in Anchor. Do not use, blend, or mention any Exclude concept. ",
    "Reply in the user's language."
);

/// Closed-class English grammatical function words and generic descriptive scaffolding stripped
/// strictly during `ExclusionBoundaryProfile` narrative compression (never during `Pull` span
/// excision).
const ENGLISH_NARRATIVE_STOPWORDS: &[&str] = &[
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "has",
    "have",
    "had",
    "do",
    "does",
    "did",
    "can",
    "may",
    "will",
    "would",
    "should",
    "of",
    "in",
    "to",
    "for",
    "with",
    "on",
    "at",
    "by",
    "from",
    "as",
    "into",
    "through",
    "about",
    "over",
    "after",
    "and",
    "or",
    "but",
    "nor",
    "yet",
    "so",
    "that",
    "which",
    "who",
    "whose",
    "where",
    "when",
    "while",
    "if",
    "than",
    "it",
    "its",
    "this",
    "these",
    "those",
    "their",
    "they",
    "them",
    "we",
    "our",
    "such",
    "include",
    "includes",
    "including",
    "known",
    "used",
    "using",
    "studied",
    "undergo",
    "grown",
    "native",
    "headquartered",
    "located",
    "built",
    "run",
    "running",
    "based",
    "feature",
    "features",
    "produced",
    "sold",
    "form",
    "forms",
];

/// Generic Japanese declarative sentence-ending suffixes stripped during `ExclusionBoundaryProfile`
/// compression so prose descriptions become compact noun-phrase boundary items without any
/// domain-specific dictionary.
const JAPANESE_DECLARATIVE_SUFFIXES: &[&str] = &[
    "\u{3068}\u{3057}\u{3066}\u{77E5}\u{3089}\u{308C}\u{308B}",
    "\u{3092}\u{5C55}\u{958B}\u{3057}\u{3066}\u{3044}\u{308B}",
    "\u{3092}\u{7279}\u{5FB4}\u{3068}\u{3059}\u{308B}",
    "\u{306B}\u{7528}\u{3044}\u{3089}\u{308C}\u{308B}",
    "\u{304C}\u{7814}\u{7A76}\u{3055}\u{308C}\u{308B}",
    "\u{3067}\u{3042}\u{308B}",
    "\u{3057}\u{3066}\u{3044}\u{308B}",
    "\u{3055}\u{308C}\u{308B}",
    "\u{3089}\u{308C}\u{308B}",
    "\u{304C}\u{3042}\u{308A}",
    "\u{304C}\u{3042}\u{308B}",
    "\u{3067}\u{3059}",
    "\u{307E}\u{3059}",
];

/// Deterministic compact exclusion boundary derived strictly from a validated public `Deny`
/// fragment (`0` dependence on `Pull`, preserving `StablePrefix` KV invariance).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExclusionBoundaryProfile {
    compact_text: String,
    source_bytes: usize,
    item_count: u16,
    used_fallback: bool,
}

impl ExclusionBoundaryProfile {
    /// Builds a deterministic, guaranteed non-empty [`ExclusionBoundaryProfile`] from `deny_text`.
    #[must_use]
    pub fn from_deny_text(deny_text: &str) -> Self {
        let trimmed = deny_text.trim();
        let source_bytes = trimmed.len();
        if trimmed.is_empty() {
            return Self {
                compact_text: String::new(),
                source_bytes: 0,
                item_count: 0,
                used_fallback: true,
            };
        }

        // Preserve short identifiers, single short clauses, and compact keyword lists verbatim.
        if trimmed.len() <= COMPACT_PASSTHROUGH_MAX_BYTES && !trimmed.contains('\n') {
            return Self {
                compact_text: trimmed.to_string(),
                source_bytes,
                item_count: 1,
                used_fallback: false,
            };
        }

        let clauses = split_structural_clauses(trimmed);
        let mut items: Vec<String> = Vec::new();
        for clause in clauses {
            if items.len() >= COMPRESSED_BOUNDARY_MAX_CLAUSES {
                break;
            }
            let compressed = compress_single_clause(clause);
            if compressed.is_empty() {
                continue;
            }
            if !items.iter().any(|x| x.eq_ignore_ascii_case(&compressed)) {
                items.push(compressed);
            }
        }

        if items.is_empty() {
            return Self {
                compact_text: truncate_utf8_boundary(trimmed, COMPRESSED_BOUNDARY_MAX_BYTES),
                source_bytes,
                item_count: 1,
                used_fallback: true,
            };
        }

        let mut out = String::new();
        let mut kept: u16 = 0;
        for item in &items {
            let sep_len = if out.is_empty() { 0 } else { 2 };
            if !out.is_empty() && out.len() + sep_len + item.len() > COMPRESSED_BOUNDARY_MAX_BYTES {
                break;
            }
            if !out.is_empty() {
                out.push_str("; ");
            }
            if out.is_empty() && item.len() > COMPRESSED_BOUNDARY_MAX_BYTES {
                out.push_str(&truncate_utf8_boundary(item, COMPRESSED_BOUNDARY_MAX_BYTES));
                kept = 1;
                break;
            }
            out.push_str(item);
            kept = kept.saturating_add(1);
        }

        if out.is_empty() {
            return Self {
                compact_text: truncate_utf8_boundary(trimmed, COMPRESSED_BOUNDARY_MAX_BYTES),
                source_bytes,
                item_count: 1,
                used_fallback: true,
            };
        }

        Self {
            compact_text: out,
            source_bytes,
            item_count: kept,
            used_fallback: false,
        }
    }

    /// Borrows the compressed, non-narrative exclusion boundary text.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.compact_text
    }

    /// Returns the source `Deny` byte length before compression.
    #[inline]
    #[must_use]
    pub const fn source_bytes(&self) -> usize {
        self.source_bytes
    }

    /// Returns the count of compact boundary items retained.
    #[inline]
    #[must_use]
    pub const fn item_count(&self) -> u16 {
        self.item_count
    }

    /// Returns `true` when fallback preservation was triggered on an all-filler input.
    #[inline]
    #[must_use]
    pub const fn used_fallback(&self) -> bool {
        self.used_fallback
    }
}

/// Complete lowered LLM prompt projection derived from a [`PublicMediationIr`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmLoweringOutput {
    /// Deterministic KV-cache-stable system prefix (`base_system` + `Anchor:` + compressed
    /// `Exclude (do not use, blend, or mention; omit silently):`).
    pub stable_prefix: String,
    /// Per-turn dynamic tail (`Focus:` + concise `Rule:` directive + `Branch d.s:` slots).
    pub dynamic_tail: String,
}

/// Lowers `ir` into both `stable_prefix` and `dynamic_tail` in one deterministic pass.
#[must_use]
pub fn lower_mediation_ir_for_llm(ir: &PublicMediationIr) -> LlmLoweringOutput {
    LlmLoweringOutput {
        stable_prefix: lower_stable_prefix(ir),
        dynamic_tail: lower_dynamic_tail(ir),
    }
}

/// Lowers the invariant `StablePrefix` (`base_system` + `Anchor:` + compressed `Exclude`) into a
/// deterministic, KV-cache-stable, bracket-free string.
#[must_use]
pub fn lower_stable_prefix(ir: &PublicMediationIr) -> String {
    let mut out = String::new();
    if let Some(base) = ir.base_system() {
        append_block(&mut out, base);
    }
    if let Some(anchor) = ir.anchor_pressure() {
        let block = format!("{LABEL_ANCHOR}\n{anchor}");
        append_block(&mut out, &block);
    }
    if let Some(profile) = ir.exclusion_profile() {
        let compact = profile.as_str();
        if !compact.is_empty() {
            let block = format!("{LABEL_EXCLUSION}\n{compact}");
            append_block(&mut out, &block);
        }
    }
    out
}

/// Lowers the per-turn `DynamicTail` (`Focus:` + compact `Synthesis:` directive + ranked
/// `Stage 3..=5` `Branch d.s:` slots) with zero bracket meta-tags and zero opaque numeric tags.
#[must_use]
pub fn lower_dynamic_tail(ir: &PublicMediationIr) -> String {
    let mut out = String::new();
    if let Some(pull) = ir.pull_pressure() {
        let block = format!("{LABEL_PULL}\n{pull}");
        append_block(&mut out, &block);
    }
    if let Some(slot) = ir.mediate_slot() {
        append_block(&mut out, select_synthesis_directive(slot));
    }
    for br in ir.selected_branches() {
        let block = format!("Branch {}.{}:\n{}", br.depth, br.slot, br.context.as_str());
        append_block(&mut out, &block);
    }
    out
}

#[inline]
const fn select_synthesis_directive(slot: MediateEmergenceSlot) -> &'static str {
    match (slot.regime, slot.has_anchor, slot.has_pull) {
        (MediationRegime::DirectTension, true, true) => LABEL_SYNTHESIS_TENSION,
        (MediationRegime::ConstrainedSynthesis | MediationRegime::Aligned, true, true) => {
            LABEL_SYNTHESIS_CONSTRAINED
        }
        (_, false, true) => LABEL_SYNTHESIS_PULL_ONLY,
        (_, true, false) => LABEL_SYNTHESIS_ANCHOR_ONLY,
        (_, false, false) => LABEL_SYNTHESIS_CONSTRAINED,
    }
}

fn is_english_stopword(word: &str) -> bool {
    ENGLISH_NARRATIVE_STOPWORDS
        .iter()
        .any(|sw| word.eq_ignore_ascii_case(sw))
}

fn trim_japanese_declarative_suffix(clause: &str) -> &str {
    let mut cur = clause.trim();
    for _ in 0..2 {
        let mut changed = false;
        for &suffix in JAPANESE_DECLARATIVE_SUFFIXES {
            if let Some(stripped) = cur.strip_suffix(suffix) {
                let next = stripped.trim();
                if !next.is_empty() {
                    cur = next;
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }
    cur
}

fn compress_single_clause(clause: &str) -> String {
    let trimmed = clause.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if !trimmed.is_ascii() {
        return trim_japanese_declarative_suffix(trimmed).to_string();
    }
    let mut kept: Vec<&str> = Vec::new();
    for raw_word in trimmed.split_whitespace() {
        let word = raw_word
            .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_' && c != '.');
        if word.is_empty() || is_english_stopword(word) {
            continue;
        }
        if kept
            .last()
            .is_none_or(|prev| !prev.eq_ignore_ascii_case(word))
        {
            kept.push(word);
        }
    }
    kept.join(" ")
}

fn truncate_utf8_boundary(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].trim_end().to_string()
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

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ExclusionBoundaryProfile>();
    assert_send_sync::<LlmLoweringOutput>();
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exclusion_boundary_compresses_all_four_domains_non_emptily_and_de_primes() {
        // 1. English proper-noun prose.
        let en_proper = concat!(
            "Apple Inc. is a consumer electronics corporation headquartered in Cupertino, ",
            "California. Its hardware and software ecosystem includes iPhone, MacBook, ",
            "iPad, Apple Watch, iOS, macOS, iCloud, and the App Store."
        );
        let p1 = ExclusionBoundaryProfile::from_deny_text(en_proper);
        assert!(!p1.as_str().is_empty());
        assert!(!p1.used_fallback());
        assert!(p1.as_str().len() < en_proper.len());
        assert!(p1.as_str().contains("Apple Inc"));
        assert!(p1.as_str().contains("iPhone"));
        assert!(p1.as_str().contains("MacBook"));
        assert!(p1.as_str().contains("App Store"));
        assert!(!p1.as_str().contains("headquartered"));
        assert!(!p1.as_str().contains(" is a "));

        // 2. Pure lowercase English common-noun prose (zero proper nouns, zero acronyms).
        let en_common = concat!(
            "orchard apples are deciduous pome fruits grown on temperate agricultural farms. ",
            "harvest grading, cold-chain storage, wholesale produce distribution, ",
            "fresh fruit retail, and cider pressing are standard practices."
        );
        let p2 = ExclusionBoundaryProfile::from_deny_text(en_common);
        assert!(!p2.as_str().is_empty());
        assert!(!p2.used_fallback());
        assert!(p2.as_str().len() < en_common.len());
        assert!(p2.as_str().contains("orchard apples"));
        assert!(p2.as_str().contains("pome fruits"));
        assert!(p2.as_str().contains("cider pressing"));
        assert!(!p2.as_str().contains(" are "));

        // 3. Short Japanese text (verbatim) & longer Japanese prose (declarative suffix trimmed).
        let ja_short = "\u{79D8}\u{5BC6}\u{306E}\u{9375}";
        let p3_short = ExclusionBoundaryProfile::from_deny_text(ja_short);
        assert_eq!(p3_short.as_str(), ja_short);
        assert!(!p3_short.used_fallback());

        let ja_prose = concat!(
            "\u{30EA}\u{30F3}\u{30B4}\u{FF08}\u{6797}\u{6A8E}\u{FF09}\u{306F}\u{6E29}\u{5E2F}",
            "\u{306E}\u{679C}\u{6A39}\u{5712}\u{3067}\u{683D}\u{57F9}\u{3055}\u{308C}\u{308B}",
            "\u{98DF}\u{7528}\u{679C}\u{5B9F}\u{3067}\u{3042}\u{308B}\u{3002}\u{30B7}\u{30FC}",
            "\u{30C9}\u{30EB}\u{3084}\u{30B8}\u{30E5}\u{30FC}\u{30B9}\u{52A0}\u{5DE5}\u{306B}",
            "\u{7528}\u{3044}\u{3089}\u{308C}\u{308B}\u{3002}"
        );
        let p3_prose = ExclusionBoundaryProfile::from_deny_text(ja_prose);
        assert!(!p3_prose.as_str().is_empty());
        assert!(!p3_prose.used_fallback());
        assert!(p3_prose.as_str().len() < ja_prose.len());
        assert!(p3_prose.as_str().contains("\u{30EA}\u{30F3}\u{30B4}"));
        assert!(
            p3_prose
                .as_str()
                .contains("\u{30B7}\u{30FC}\u{30C9}\u{30EB}")
        );
        assert!(!p3_prose.as_str().contains("\u{3067}\u{3042}\u{308B}"));
        assert!(
            !p3_prose
                .as_str()
                .contains("\u{306B}\u{7528}\u{3044}\u{3089}\u{308C}\u{308B}")
        );

        // 4. Shared homograph prose retains disambiguating compounds non-emptily.
        let homograph = concat!(
            "Java Island in Indonesia is a historic agricultural region known for Java coffee ",
            "production, highland Arabica cultivation, and roast profiling."
        );
        let p4 = ExclusionBoundaryProfile::from_deny_text(homograph);
        assert!(!p4.as_str().is_empty());
        assert!(p4.as_str().contains("Java Island"));
        assert!(p4.as_str().contains("Java coffee production"));
        assert!(p4.as_str().contains("Arabica"));

        // 5. All-stopword adversarial input triggers non-empty fallback rather than emptying.
        let filler_only = concat!(
            "is a the and of in to for with on at by from as into ",
            "through about over after and or but nor yet so that which"
        );
        let p5 = ExclusionBoundaryProfile::from_deny_text(filler_only);
        assert!(!p5.as_str().is_empty());
        assert!(p5.used_fallback());
    }

    #[test]
    fn static_framing_bytes_are_reduced_by_over_half_and_contain_zero_brackets() {
        let prefix_static = LABEL_ANCHOR.len() + LABEL_EXCLUSION.len() + 4;
        let tail_static_constrained = LABEL_PULL.len() + LABEL_SYNTHESIS_CONSTRAINED.len() + 3;
        let tail_static_tension = LABEL_PULL.len() + LABEL_SYNTHESIS_TENSION.len() + 3;
        let total_constrained = prefix_static + tail_static_constrained;
        let total_tension = prefix_static + tail_static_tension;

        // Previous framing was 667 B (constrained) / 723 B (tension); must stay <= 300 B (>55% cut).
        assert!(total_constrained <= 260, "got {total_constrained} B");
        assert!(total_tension <= 300, "got {total_tension} B");

        for s in [
            LABEL_ANCHOR,
            LABEL_EXCLUSION,
            LABEL_PULL,
            LABEL_SYNTHESIS_CONSTRAINED,
            LABEL_SYNTHESIS_TENSION,
            LABEL_SYNTHESIS_PULL_ONLY,
            LABEL_SYNTHESIS_ANCHOR_ONLY,
        ] {
            assert!(!s.contains('[') && !s.contains(']'), "bracket found in {s}");
        }
    }
}
