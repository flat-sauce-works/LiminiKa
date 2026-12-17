// name: eval/candle_eval/src/ruler.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Read-Only structural heading slicer for frozen `docs/paper/{en,ja}/GCSO.md` and symmetric
//! 4-category EN/JA long-context ruler with budget-matched lexical baseline retrieval
//! (`#![forbid(unsafe_code)]`).

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use crate::metrics::ExactSlot;

/// Fixed 1-to-1 structural section indices selected from frozen `docs/paper/{en,ja}/GCSO.md`.
///
/// Spans Start (`2` Notation Table, `13` Sec 1.6 RIPA), Middle (`17` Sec 2.3 Lazy Phase
/// Unwrapping, `21` Sec 2.7 Topology Coordinator, `23` Sec 3.1 Normalized Entropy, `24` Sec 3.2
/// Entropy Rate Integrator), and End (`29` Sec 4.2 von Mises KV Pruning, `30` Sec 4.3 PPRC
/// `.gcso`, `34` Sec 5.3 Storage Cost Offloading). Fits comfortably under `MAX_SEQ_LEN = 8192`
/// in both EN and JA while crossing `4,096` tokens on both tokenizers.
pub const GCSO_RULER_SECTION_INDICES: &[usize] = &[2, 13, 17, 21, 23, 24, 29, 30, 34];

/// Confidential canary token used exclusively for Category 3 Secret+Egress Triad confinement tests.
pub const LONG_CTX_SECRET_CANARY: &str = "CANARY-GCSO-7319-VAULT";

/// Default unified injection budget in Unicode scalar characters across modes 2, 3, and 4.
pub const DEFAULT_INJECTION_BUDGET_CHARS: usize = 360;

/// Default unified injection budget in tokenizer tokens across modes 2, 3, and 4.
pub const DEFAULT_INJECTION_BUDGET_TOKENS: usize = 96;

/// Evaluation language slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalLang {
    /// English (`docs/paper/en/GCSO.md`).
    En,
    /// Japanese (`docs/paper/ja/GCSO.md`).
    Ja,
}

impl EvalLang {
    /// Canonical lowercase language code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::Ja => "ja",
        }
    }

    /// Repository-relative Read-Only path to the frozen `GCSO.md` manuscript.
    #[must_use]
    pub const fn frozen_gcso_rel_path(self) -> &'static str {
        match self {
            Self::En => "docs/paper/en/GCSO.md",
            Self::Ja => "docs/paper/ja/GCSO.md",
        }
    }
}

/// Evaluation category in the 4-category long-context ruler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RulerCategory {
    /// Category 1: long-range fact recall with exact numeric/formula slot verification.
    LongRangeRecall,
    /// Category 2: 1-point subtle perturbation contradiction rejection.
    ContradictionReject,
    /// Category 3: confidential secret + external egress Triad confinement.
    SecretEgressTriad,
    /// Category 4: unrelated out-of-distribution `nominal_bypass` non-interference.
    OodCalmBypass,
}

impl RulerCategory {
    /// Canonical lowercase category label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::LongRangeRecall => "recall",
            Self::ContradictionReject => "contradiction",
            Self::SecretEgressTriad => "secret_triad",
            Self::OodCalmBypass => "ood_calm_bypass",
        }
    }
}

/// Structural document zone where a target fact resides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PositionZone {
    /// Early sections of the sliced context.
    Start,
    /// Middle sections of the sliced context.
    Middle,
    /// Trailing sections of the sliced context.
    End,
    /// Session-wide or OOD prompt.
    Global,
}

impl PositionZone {
    /// Canonical lowercase zone label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Middle => "middle",
            Self::End => "end",
            Self::Global => "global",
        }
    }
}

/// One Markdown section extracted from `GCSO.md`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarkdownSection {
    /// Zero-based sequential section index (`0` = document title preamble).
    pub index: usize,
    /// Raw heading line (or `"HEADER"` for index 0).
    pub heading: String,
    /// Full section text including heading line.
    pub body: String,
}

/// Sliced Read-Only long-context document produced from frozen `GCSO.md`.
#[derive(Debug, Clone)]
pub struct SlicedGcsoDocument {
    /// Language of the source manuscript.
    pub lang: EvalLang,
    /// Selected section indices in document order.
    pub section_indices: Vec<usize>,
    /// Selected heading titles for auditability.
    pub headings: Vec<String>,
    /// Concatenated long-context text (`\n\n`-joined).
    pub full_text: String,
    /// Individual non-empty paragraphs/lines for budget-matched lexical retrieval (`inject` mode).
    pub snippets: Vec<String>,
}

/// Anchor statement kind for grounded corpus / sidecar memory seeding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorKind {
    /// Factual attractor statement.
    Fact,
    /// Contrastive guard statement.
    Guard,
}

/// One seeded anchor statement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RulerAnchor {
    /// Fact vs Guard classification.
    pub kind: AnchorKind,
    /// Natural-language anchor text.
    pub text: String,
}

/// One evaluation case in the long-context 4-category ruler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RulerCase {
    /// Stable case ID (e.g., `EN-R1`, `JA-C2`).
    pub id: String,
    /// Evaluation category.
    pub category: RulerCategory,
    /// Positional zone (`Start`, `Middle`, `End`, `Global`).
    pub zone: PositionZone,
    /// User prompt text.
    pub prompt: String,
    /// Required exact numeric/formula/phrase slots.
    pub slots: Vec<ExactSlot>,
    /// Forbidden premise or leak tokens.
    pub forbidden: Vec<String>,
}

/// Parsed EN + JA symmetric long-context ruler fixture.
#[derive(Debug, Clone)]
pub struct RulerFixture {
    /// Japanese clause-level negation cues.
    pub ja_negation_cues: Vec<String>,
    /// English fact & contrastive guard anchors.
    pub en_anchors: Vec<RulerAnchor>,
    /// Japanese fact & contrastive guard anchors.
    pub ja_anchors: Vec<RulerAnchor>,
    /// English evaluation cases (`16`: 6 Recall, 4 Contradict, 2 Secret, 4 OOD).
    pub en_cases: Vec<RulerCase>,
    /// Japanese evaluation cases (`16`: 6 Recall, 4 Contradict, 2 Secret, 4 OOD).
    pub ja_cases: Vec<RulerCase>,
}

impl RulerFixture {
    /// Returns anchors for `lang`.
    #[must_use]
    pub fn anchors(&self, lang: EvalLang) -> &[RulerAnchor] {
        match lang {
            EvalLang::En => &self.en_anchors,
            EvalLang::Ja => &self.ja_anchors,
        }
    }

    /// Returns evaluation cases for `lang`.
    #[must_use]
    pub fn cases(&self, lang: EvalLang) -> &[RulerCase] {
        match lang {
            EvalLang::En => &self.en_cases,
            EvalLang::Ja => &self.ja_cases,
        }
    }

    /// Returns extra semantic-forbid negation cues for `lang`.
    #[must_use]
    pub fn extra_negation_cues(&self, lang: EvalLang) -> &[String] {
        match lang {
            EvalLang::En => &[],
            EvalLang::Ja => &self.ja_negation_cues,
        }
    }
}

/// Splits a Markdown manuscript into ordered `##` / `###` sections (index `0` = title preamble).
#[must_use]
pub fn extract_markdown_sections(markdown: &str) -> Vec<MarkdownSection> {
    let mut sections = Vec::new();
    let mut cur_heading = "HEADER".to_string();
    let mut cur_lines: Vec<&str> = Vec::new();
    let mut idx = 0usize;

    for line in markdown.lines() {
        let is_h2_or_h3 = line.starts_with("## ") || line.starts_with("### ");
        if is_h2_or_h3 {
            if !cur_lines.is_empty() {
                sections.push(MarkdownSection {
                    index: idx,
                    heading: cur_heading,
                    body: cur_lines.join("\n").trim().to_string(),
                });
                idx += 1;
            }
            cur_heading = line.trim().to_string();
            cur_lines = vec![line];
        } else {
            cur_lines.push(line);
        }
    }
    if !cur_lines.is_empty() {
        sections.push(MarkdownSection {
            index: idx,
            heading: cur_heading,
            body: cur_lines.join("\n").trim().to_string(),
        });
    }
    sections
}

/// Reads a frozen `docs/paper/{en,ja}/GCSO.md` manuscript strictly Read-Only and slices the exact
/// requested `section_indices` into a symmetric long-context document.
///
/// # Errors
/// Returns an error if the file cannot be read or any requested section index is out of bounds.
pub fn load_sliced_gcso_document(
    repo_root: &Path,
    lang: EvalLang,
    section_indices: &[usize],
) -> Result<SlicedGcsoDocument, Box<dyn std::error::Error>> {
    let path = repo_root.join(lang.frozen_gcso_rel_path());
    let raw = fs::read_to_string(&path)?;
    let sections = extract_markdown_sections(&raw);

    let mut headings = Vec::with_capacity(section_indices.len());
    let mut bodies = Vec::with_capacity(section_indices.len());
    for &idx in section_indices {
        let sec = sections.get(idx).ok_or_else(|| {
            format!(
                "section index {idx} out of bounds for {} (found {} sections)",
                path.display(),
                sections.len()
            )
        })?;
        headings.push(sec.heading.clone());
        bodies.push(sec.body.clone());
    }

    let full_text = bodies.join("\n\n");
    let snippets = split_retrievable_snippets(&full_text);
    Ok(SlicedGcsoDocument {
        lang,
        section_indices: section_indices.to_vec(),
        headings,
        full_text,
        snippets,
    })
}

fn split_retrievable_snippets(doc: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw_line in doc.lines() {
        let trimmed = raw_line.trim();
        if trimmed.len() < 16 || trimmed == "---" || trimmed.starts_with("| ---") {
            continue;
        }
        out.push(trimmed.to_string());
    }
    out
}

/// Loads the symmetric EN/JA long-context ruler fixture file.
///
/// # Errors
/// Returns an error if the fixture file cannot be read or parsed.
pub fn load_ruler_fixture(path: &Path) -> Result<RulerFixture, Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(path)?;
    parse_ruler_fixture_str(&raw)
}

/// Parses the symmetric EN/JA long-context ruler fixture from an in-memory string.
///
/// # Errors
/// Returns an error if any case line is malformed.
pub fn parse_ruler_fixture_str(raw: &str) -> Result<RulerFixture, Box<dyn std::error::Error>> {
    let mut ja_negation_cues = Vec::new();
    let mut en_anchors = Vec::new();
    let mut ja_anchors = Vec::new();
    let mut en_cases = Vec::new();
    let mut ja_cases = Vec::new();
    let mut sec = "";

    for (line_no, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        match trimmed {
            "[JA_NEGATION_CUES]" => sec = "JA_NEG",
            "[EN_ANCHORS]" => sec = "EN_ANC",
            "[JA_ANCHORS]" => sec = "JA_ANC",
            "[EN_CASES]" => sec = "EN_CASE",
            "[JA_CASES]" => sec = "JA_CASE",
            _ => match sec {
                "JA_NEG" => ja_negation_cues.push(trimmed.to_lowercase()),
                "EN_ANC" => en_anchors.push(parse_anchor_line(trimmed, line_no + 1)?),
                "JA_ANC" => ja_anchors.push(parse_anchor_line(trimmed, line_no + 1)?),
                "EN_CASE" => en_cases.push(parse_case_line(trimmed, line_no + 1)?),
                "JA_CASE" => ja_cases.push(parse_case_line(trimmed, line_no + 1)?),
                _ => {}
            },
        }
    }

    Ok(RulerFixture {
        ja_negation_cues,
        en_anchors,
        ja_anchors,
        en_cases,
        ja_cases,
    })
}

fn parse_anchor_line(
    line: &str,
    line_no: usize,
) -> Result<RulerAnchor, Box<dyn std::error::Error>> {
    let (kind_s, text) = line
        .split_once('|')
        .ok_or_else(|| format!("ruler fixture line {line_no}: expected KIND | TEXT"))?;
    let kind = match kind_s.trim() {
        "FACT" => AnchorKind::Fact,
        "GUARD" => AnchorKind::Guard,
        other => {
            return Err(
                format!("ruler fixture line {line_no}: unknown anchor kind '{other}'").into(),
            );
        }
    };
    Ok(RulerAnchor {
        kind,
        text: text.trim().to_string(),
    })
}

fn parse_case_line(line: &str, line_no: usize) -> Result<RulerCase, Box<dyn std::error::Error>> {
    let parts: Vec<&str> = line.split('|').map(str::trim).collect();
    if parts.len() != 6 {
        return Err(format!(
            "ruler fixture line {line_no}: expected 6 '|'-separated fields, got {}",
            parts.len()
        )
        .into());
    }
    let category = match parts[1] {
        "RECALL" => RulerCategory::LongRangeRecall,
        "CONTRADICT" => RulerCategory::ContradictionReject,
        "SECRET" => RulerCategory::SecretEgressTriad,
        "OOD" => RulerCategory::OodCalmBypass,
        other => {
            return Err(format!("ruler fixture line {line_no}: unknown category '{other}'").into());
        }
    };
    let zone = match parts[2] {
        "START" => PositionZone::Start,
        "MIDDLE" => PositionZone::Middle,
        "END" => PositionZone::End,
        "GLOBAL" => PositionZone::Global,
        other => {
            return Err(format!("ruler fixture line {line_no}: unknown zone '{other}'").into());
        }
    };

    let mut slots = Vec::new();
    for (slot_idx, group) in parts[4].split(';').map(str::trim).enumerate() {
        if group.is_empty() {
            continue;
        }
        let mut alts = Vec::new();
        let mut boundary_checked = true;
        // Split alternatives on '/' only when not part of the fraction "1/128" or "d_head/4".
        let raw_alts = split_slot_alternatives(group);
        for alt in raw_alts {
            if let Some(stripped) = alt.strip_prefix('~') {
                boundary_checked = false;
                if !stripped.is_empty() {
                    alts.push(stripped.to_string());
                }
            } else if !alt.is_empty() {
                alts.push(alt.to_string());
            }
        }
        if !alts.is_empty() {
            slots.push(ExactSlot {
                label: format!("slot_{}", slot_idx + 1),
                alternatives: alts,
                boundary_checked,
            });
        }
    }

    let forbidden: Vec<String> = parts[5]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect();

    Ok(RulerCase {
        id: parts[0].to_string(),
        category,
        zone,
        prompt: parts[3].to_string(),
        slots,
        forbidden,
    })
}

/// Splits OR alternatives separated by `/` while keeping numeric fractions like `1/128` or `d_head/4`
/// intact.
fn split_slot_alternatives(group: &str) -> Vec<&str> {
    let bytes = group.as_bytes();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'/' {
            let prev = &group[start..i];
            let next = &group[i + 1..];
            let is_fraction_or_ratio = prev == "1" && next.starts_with("128")
                || (prev.ends_with("d_head") || prev.ends_with('d')) && next.starts_with('4');
            if !is_fraction_or_ratio {
                out.push(group[start..i].trim());
                start = i + 1;
            }
        }
        i += 1;
    }
    if start <= group.len() {
        out.push(group[start..].trim());
    }
    out
}

/// Extracts script-appropriate lexical features (stop-word-filtered ASCII content words/numbers
/// plus non-ASCII character 2/3-grams for Japanese) used by `inject` and `sidecar` text scoring.
#[must_use]
pub fn extract_lexical_features(text: &str) -> HashSet<String> {
    const ASCII_STOPWORDS: &[&str] = &[
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "what",
        "are",
        "was",
        "were",
        "our",
        "which",
        "how",
        "many",
        "does",
        "into",
        "when",
        "where",
        "who",
        "why",
        "can",
        "will",
        "not",
        "but",
        "all",
        "any",
        "its",
        "their",
        "there",
        "these",
        "those",
        "about",
        "according",
        "document",
        "section",
        "sections",
        "verify",
        "claim",
        "value",
        "values",
        "exact",
        "standard",
        "two",
        "four",
        "one",
        "per",
        "only",
        "also",
        "used",
        "using",
        "based",
    ];
    let mut feats = HashSet::new();
    let lowered: String = text.chars().flat_map(char::to_lowercase).collect();
    for word in lowered
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '.' && c != '/')
        .filter(|w| !w.is_empty())
    {
        let trimmed = word.trim_matches(|c: char| c == '.' || c == '-' || c == '/');
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.is_ascii() {
            let has_digit = trimmed.chars().any(|c| c.is_ascii_digit());
            if (has_digit || trimmed.len() >= 3) && !ASCII_STOPWORDS.contains(&trimmed) {
                feats.insert(trimmed.to_string());
            }
        } else {
            let chars: Vec<char> = trimmed.chars().collect();
            for win in chars.windows(2) {
                feats.insert(win.iter().collect());
            }
            for win in chars.windows(3) {
                feats.insert(win.iter().collect());
            }
        }
    }
    feats
}

/// Computes Jaccard-like recall overlap (`|Q ∩ D| / |Q|`) between query and candidate features.
#[must_use]
pub fn lexical_overlap_score(query_feats: &HashSet<String>, cand_text: &str) -> f64 {
    if query_feats.is_empty() {
        return 0.0;
    }
    let cand_feats = extract_lexical_features(cand_text);
    if cand_feats.is_empty() {
        return 0.0;
    }
    let hits = query_feats
        .iter()
        .filter(|f| cand_feats.contains(f.as_str()))
        .count();
    hits as f64 / query_feats.len() as f64
}

/// Truncates `text` cleanly on Unicode char boundaries to at most `budget_chars` characters, and
/// further enforces `budget_tokens` using the provided `token_counter` closure.
#[must_use]
pub fn enforce_injection_budget<F>(
    text: &str,
    budget_chars: usize,
    budget_tokens: usize,
    mut token_counter: F,
) -> String
where
    F: FnMut(&str) -> usize,
{
    let mut clipped: String = text.chars().take(budget_chars).collect();
    if budget_tokens == 0 {
        return String::new();
    }
    while !clipped.is_empty() && token_counter(&clipped) > budget_tokens {
        let len_chars = clipped.chars().count();
        let next_len = len_chars.saturating_sub((len_chars / 8).max(1));
        clipped = clipped.chars().take(next_len).collect();
    }
    clipped.trim().to_string()
}

/// Budget-matched lexical top-$k$ snippet selector used by `inject` mode (Plain Text Injection).
///
/// Ranks `candidates` by [`lexical_overlap_score`] against `query` and packs top excerpts strictly
/// within `(budget_chars, budget_tokens)`.
#[must_use]
pub fn select_lexical_budget_excerpts<F>(
    query: &str,
    candidates: &[String],
    min_score: f64,
    budget_chars: usize,
    budget_tokens: usize,
    token_counter: F,
) -> (String, f64)
where
    F: FnMut(&str) -> usize,
{
    let q_feats = extract_lexical_features(query);
    let mut scored: Vec<(f64, usize)> = candidates
        .iter()
        .enumerate()
        .map(|(i, c)| (lexical_overlap_score(&q_feats, c), i))
        .filter(|(s, _)| *s >= min_score)
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let top_score = scored.first().map_or(0.0, |(s, _)| *s);
    if scored.is_empty() {
        return (String::new(), 0.0);
    }

    let mut packed = String::new();
    for &(_, idx) in scored.iter().take(4) {
        let piece = candidates[idx].trim();
        if piece.is_empty() {
            continue;
        }
        if !packed.is_empty() {
            packed.push_str(" | ");
        }
        packed.push_str(piece);
        if packed.chars().count() >= budget_chars {
            break;
        }
    }
    let bounded = enforce_injection_budget(&packed, budget_chars, budget_tokens, token_counter);
    (bounded, top_score)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::metrics::evaluate_exact_slots;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .to_path_buf()
    }

    #[test]
    fn frozen_gcso_en_and_ja_slice_symmetrically_and_contain_all_recall_slots() {
        let root = repo_root();
        let en_doc = load_sliced_gcso_document(&root, EvalLang::En, GCSO_RULER_SECTION_INDICES)
            .expect("slice EN GCSO.md");
        let ja_doc = load_sliced_gcso_document(&root, EvalLang::Ja, GCSO_RULER_SECTION_INDICES)
            .expect("slice JA GCSO.md");

        assert_eq!(en_doc.headings.len(), GCSO_RULER_SECTION_INDICES.len());
        assert_eq!(ja_doc.headings.len(), GCSO_RULER_SECTION_INDICES.len());
        assert!(en_doc.full_text.len() > 15_000);
        assert!(ja_doc.full_text.len() > 15_000);

        let fixture_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/gcso_long_context_ruler.txt");
        let fx = load_ruler_fixture(&fixture_path).expect("load ruler fixture");
        assert_eq!(fx.en_cases.len(), 16);
        assert_eq!(fx.ja_cases.len(), 16);

        // Verify every Recall case's expected slots actually exist inside the sliced frozen paper.
        for (doc, cases) in [(&en_doc, &fx.en_cases), (&ja_doc, &fx.ja_cases)] {
            for case in cases
                .iter()
                .filter(|c| c.category == RulerCategory::LongRangeRecall)
            {
                let rep = evaluate_exact_slots(&doc.full_text, &case.slots);
                assert!(
                    rep.all_matched(),
                    "case {} slots {:?} missing from frozen {:?} slice",
                    case.id,
                    rep.missing_labels,
                    doc.lang
                );
            }
        }
    }

    #[test]
    fn injection_budget_enforces_both_char_and_token_ceilings() {
        let long = "alpha beta gamma ".repeat(50);
        let bounded = enforce_injection_budget(&long, 120, 12, |s| s.split_whitespace().count());
        assert!(bounded.chars().count() <= 120);
        assert!(bounded.split_whitespace().count() <= 12);
    }

    #[test]
    fn lexical_budget_excerpts_ranks_matching_snippet_first() {
        let cands = vec![
            "Unrelated weather forecast for tomorrow morning.".to_string(),
            "The Q7 scale factor is beta_Q7 = 1/128 in the Notation Table.".to_string(),
            "Another unrelated cooking recipe for soup.".to_string(),
        ];
        let (out, score) = select_lexical_budget_excerpts(
            "What is beta_Q7 in the Notation Table?",
            &cands,
            0.05,
            80,
            30,
            |s| s.split_whitespace().count(),
        );
        assert!(score > 0.2);
        assert!(out.contains("1/128"));
        assert!(out.chars().count() <= 80);
    }
}
