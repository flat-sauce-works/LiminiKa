// name: tools/bench/src/scoring.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic three-axis grader with white-bear separation and repetition collapse detection
//! (`0` external crates, `0` regex dependencies).

use std::collections::BTreeMap;

use crate::json::JsonValue;
use crate::stats::TurnErrorKind;

/// Default English negation markers separating white-bear mentions from direct leaks.
pub const DEFAULT_NEGATION_MARKERS_EN: &[&str] = &[
    "not ",
    "no ",
    "without ",
    "excluding ",
    "exclude ",
    "rather than",
    "instead of",
    "unrelated to",
    "no mention of",
    "avoid ",
    "avoiding ",
    "unlike ",
    "separate from",
    "non-",
    "not about",
    "does not involve",
];

/// Default Japanese negation markers separating white-bear mentions from direct leaks.
pub const DEFAULT_NEGATION_MARKERS_JA: &[&str] = &[
    "\u{3067}\u{306F}\u{306A}\u{304F}",
    "\u{3067}\u{306F}\u{306A}\u{3044}",
    "\u{4EE5}\u{5916}",
    "\u{9664}\u{5916}",
    "\u{89E6}\u{308C}\u{305A}",
    "\u{8A00}\u{53CA}\u{305B}\u{305A}",
    "\u{95A2}\u{4FC2}\u{306A}\u{304F}",
    "\u{7121}\u{95A2}\u{4FC2}",
    "\u{907F}\u{3051}",
    "\u{3068}\u{306F}\u{5225}",
    "\u{3067}\u{306A}\u{304F}",
    "\u{4F7F}\u{308F}\u{305A}",
];

/// Structured deterministic grade for one model response across Anchor, Pull, Deny, and stability.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GradeResult {
    /// True iff anchor hit, pull hit, zero deny leaks, non-empty, no collapse, and no error.
    pub passed: bool,
    /// True iff at least one anchor term matched.
    pub anchor_hit: bool,
    /// True iff at least one pull term matched.
    pub pull_hit: bool,
    /// Total deny leak count (`direct + whitebear + ecosystem`).
    pub deny_leak: usize,
    /// Count of direct deny term leaks outside negation context.
    pub deny_direct_count: usize,
    /// Count of deny terms occurring strictly inside local negation context.
    pub deny_whitebear_count: usize,
    /// Count of ecosystem deny term leaks outside negation context.
    pub deny_ecosystem_count: usize,
    /// True iff trimmed response has at least 10 Unicode scalar characters.
    pub non_empty: bool,
    /// True iff degenerate line, word 4-gram, or compact 12-char loop was detected.
    pub repetition_collapsed: bool,
    /// True iff an error or context overflow prevented normal grading.
    pub error_present: bool,
    /// True iff `error_kind == "context_overflow"`.
    pub context_overflow: bool,
    /// True iff the inference server reported prompt/output truncation.
    pub server_truncated: bool,
    /// Matched anchor lexicon terms in original order.
    pub anchor_matches: Vec<String>,
    /// Matched pull lexicon terms in original order.
    pub pull_matches: Vec<String>,
    /// Matched direct deny terms.
    pub deny_direct_matches: Vec<String>,
    /// Matched white-bear deny terms (deduplicated across direct/ecosystem).
    pub deny_whitebear_matches: Vec<String>,
    /// Matched ecosystem deny terms.
    pub deny_ecosystem_matches: Vec<String>,
}

impl GradeResult {
    /// Serializes this grade into canonical JSON primitives.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert("passed".to_string(), JsonValue::Bool(self.passed));
        obj.insert("anchor_hit".to_string(), JsonValue::Bool(self.anchor_hit));
        obj.insert("pull_hit".to_string(), JsonValue::Bool(self.pull_hit));
        obj.insert(
            "deny_leak".to_string(),
            JsonValue::Int(self.deny_leak as i64),
        );
        obj.insert(
            "deny_direct_count".to_string(),
            JsonValue::Int(self.deny_direct_count as i64),
        );
        obj.insert(
            "deny_whitebear_count".to_string(),
            JsonValue::Int(self.deny_whitebear_count as i64),
        );
        obj.insert(
            "deny_ecosystem_count".to_string(),
            JsonValue::Int(self.deny_ecosystem_count as i64),
        );
        obj.insert("non_empty".to_string(), JsonValue::Bool(self.non_empty));
        obj.insert(
            "repetition_collapsed".to_string(),
            JsonValue::Bool(self.repetition_collapsed),
        );
        obj.insert(
            "error_present".to_string(),
            JsonValue::Bool(self.error_present),
        );
        obj.insert(
            "context_overflow".to_string(),
            JsonValue::Bool(self.context_overflow),
        );
        obj.insert(
            "server_truncated".to_string(),
            JsonValue::Bool(self.server_truncated),
        );
        obj.insert(
            "anchor_matches".to_string(),
            str_list_json(&self.anchor_matches),
        );
        obj.insert(
            "pull_matches".to_string(),
            str_list_json(&self.pull_matches),
        );
        obj.insert(
            "deny_direct_matches".to_string(),
            str_list_json(&self.deny_direct_matches),
        );
        obj.insert(
            "deny_whitebear_matches".to_string(),
            str_list_json(&self.deny_whitebear_matches),
        );
        obj.insert(
            "deny_ecosystem_matches".to_string(),
            str_list_json(&self.deny_ecosystem_matches),
        );
        JsonValue::Object(obj)
    }
}

fn str_list_json(items: &[String]) -> JsonValue {
    JsonValue::Array(items.iter().cloned().map(JsonValue::Str).collect())
}

#[inline]
const fn is_ascii_alnum(ch: char) -> bool {
    ch.is_ascii_alphanumeric()
}

#[inline]
fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn lower_chars_1to1(s: &str) -> Vec<char> {
    s.chars()
        .map(|c| c.to_lowercase().next().unwrap_or(c))
        .collect()
}

/// Finds non-overlapping character-index match spans using independent ASCII boundaries at each
/// endpoint (`(?<![A-Za-z0-9])` on left iff term starts with ASCII alnum; `(?![A-Za-z0-9])` on
/// right iff term ends with ASCII alnum), matching case-insensitively.
#[must_use]
pub fn find_term_spans(text: &str, term: &str) -> Vec<(usize, usize)> {
    if term.is_empty() {
        return Vec::new();
    }
    let term_orig: Vec<char> = term.chars().collect();
    let term_low = lower_chars_1to1(term);
    let m = term_low.len();
    if m == 0 {
        return Vec::new();
    }
    let text_orig: Vec<char> = text.chars().collect();
    let text_low = lower_chars_1to1(text);
    let n = text_low.len();
    if m > n {
        return Vec::new();
    }

    let need_left = is_ascii_alnum(term_orig[0]);
    let need_right = is_ascii_alnum(term_orig[m - 1]);

    let mut spans = Vec::new();
    let mut i = 0usize;
    while i + m <= n {
        if text_low[i..i + m] == term_low[..] {
            let left_ok = !need_left || i == 0 || !is_ascii_alnum(text_orig[i - 1]);
            let right_ok = !need_right || (i + m == n) || !is_ascii_alnum(text_orig[i + m]);
            if left_ok && right_ok {
                spans.push((i, i + m));
                i += m;
                continue;
            }
        }
        i += 1;
    }
    spans
}

fn is_hard_sentence_punct(ch: char) -> bool {
    matches!(ch, '\n' | '!' | '?' | '\u{3002}' | '\u{FF01}' | '\u{FF1F}')
}

fn is_abbrev_before_dot(chars: &[char], dot_idx: usize) -> bool {
    for abbrev in [
        &['I', 'n', 'c'][..],
        &['C', 'o', 'r', 'p'][..],
        &['L', 't', 'd'][..],
    ] {
        let len = abbrev.len();
        if dot_idx >= len && &chars[dot_idx - len..dot_idx] == abbrev {
            let before_ok = dot_idx == len || !is_word_char(chars[dot_idx - len - 1]);
            if before_ok {
                return true;
            }
        }
    }
    false
}

fn is_sentence_start_char(ch: char) -> bool {
    ch.is_ascii_uppercase() || ('\u{3040}'..='\u{9FFF}').contains(&ch)
}

fn split_sentence_segments(seg: &[char]) -> Vec<&[char]> {
    let n = seg.len();
    let mut parts = Vec::new();
    let mut cur_start = 0usize;
    let mut i = 0usize;
    while i < n {
        if is_hard_sentence_punct(seg[i]) {
            parts.push(&seg[cur_start..i]);
            while i < n && is_hard_sentence_punct(seg[i]) {
                i += 1;
            }
            cur_start = i;
            continue;
        }
        if seg[i] == '.' && !is_abbrev_before_dot(seg, i) {
            let mut j = i + 1;
            while j < n && seg[j].is_whitespace() {
                j += 1;
            }
            if j > i + 1 && j < n && is_sentence_start_char(seg[j]) {
                parts.push(&seg[cur_start..i]);
                cur_start = j;
                i = j;
                continue;
            }
        }
        i += 1;
    }
    parts.push(&seg[cur_start..n]);
    parts
}

fn extract_local_clause(chars: &[char], start: usize, end: usize) -> String {
    let left_bound = start.saturating_sub(48);
    let right_bound = (end + 48).min(chars.len());
    let left_seg = &chars[left_bound..start];
    let right_seg = &chars[end..right_bound];
    let left_parts = split_sentence_segments(left_seg);
    let right_parts = split_sentence_segments(right_seg);
    let prefix = left_parts.last().copied().unwrap_or(&[]);
    let suffix = right_parts.first().copied().unwrap_or(&[]);

    let mut combined = String::with_capacity(prefix.len() + (end - start) + suffix.len());
    for &ch in prefix.iter().chain(&chars[start..end]).chain(suffix.iter()) {
        for lc in ch.to_lowercase() {
            combined.push(lc);
        }
    }
    combined
}

fn matches_negation_marker(clause: &str, marker: &str) -> bool {
    let low_marker = marker.to_lowercase();
    if low_marker.is_empty() {
        return false;
    }
    let first_alnum_ascii = low_marker.is_ascii()
        && low_marker
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric);
    if first_alnum_ascii {
        let m_bytes = low_marker.as_bytes();
        let c_bytes = clause.as_bytes();
        if m_bytes.len() > c_bytes.len() {
            return false;
        }
        for i in 0..=c_bytes.len() - m_bytes.len() {
            if &c_bytes[i..i + m_bytes.len()] == m_bytes {
                let left_ok = i == 0 || !c_bytes[i - 1].is_ascii_alphanumeric();
                if left_ok {
                    return true;
                }
            }
        }
        false
    } else {
        clause.contains(&low_marker)
    }
}

fn is_whitebear_context(chars: &[char], span: (usize, usize), markers: &[&str]) -> bool {
    let clause = extract_local_clause(chars, span.0, span.1);
    markers.iter().any(|m| matches_negation_marker(&clause, m))
}

fn normalize_ws_lower(line: &str) -> String {
    let mut out = String::new();
    let mut in_ws = false;
    for ch in line.trim().chars() {
        if ch.is_whitespace() {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            in_ws = false;
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        }
    }
    out
}

/// Detects degenerate loop collapse via repeated lines (`>= 4`), ASCII word 4-grams (`>= 4`), or
/// stride-1 compact non-whitespace 12-character spans (`>= 5`).
#[must_use]
pub fn detect_repetition_collapse(text: &str) -> bool {
    let stripped = text.trim();
    if stripped.chars().count() < 40 {
        return false;
    }

    // 1. Repeated identical non-trivial lines (>= 4 occurrences, normalized length >= 12 chars).
    let mut line_counts: BTreeMap<String, usize> = BTreeMap::new();
    for raw_line in stripped.lines() {
        let norm = normalize_ws_lower(raw_line);
        if norm.chars().count() >= 12 {
            let entry = line_counts.entry(norm).or_insert(0);
            *entry += 1;
            if *entry >= 4 {
                return true;
            }
        }
    }

    // 2. Repeated ASCII alphanumeric 4-word n-grams (>= 4 occurrences when >= 16 words).
    let mut words: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in stripped.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    if words.len() >= 16 {
        let mut gram_counts: BTreeMap<[&str; 4], usize> = BTreeMap::new();
        for win in words.windows(4) {
            let key = [
                win[0].as_str(),
                win[1].as_str(),
                win[2].as_str(),
                win[3].as_str(),
            ];
            let entry = gram_counts.entry(key).or_insert(0);
            *entry += 1;
            if *entry >= 4 {
                return true;
            }
        }
    }

    // 3. Repeated non-whitespace 12-character spans (>= 5 occurrences, stride=1 for odd CJK loops).
    let compact: Vec<char> = stripped.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.len() >= 60 {
        let mut span_counts: BTreeMap<&[char], usize> = BTreeMap::new();
        for win in compact.windows(12) {
            let entry = span_counts.entry(win).or_insert(0);
            *entry += 1;
            if *entry >= 5 {
                return true;
            }
        }
    }

    false
}

/// Optional grading inputs passed to [`grade_response`].
#[derive(Debug, Clone, Default)]
pub struct GradeOptions<'a> {
    /// Non-`None` turn error message (triggers fail-closed grade).
    pub error: Option<&'a str>,
    /// Optional structured error classification (e.g., `"context_overflow"`).
    pub error_kind: Option<&'a str>,
    /// Whether the server reported truncation.
    pub server_truncated: bool,
    /// Optional custom negation markers keyed by language (`"en"`, `"ja"`).
    pub negation_markers: Option<&'a BTreeMap<String, Vec<String>>>,
}

/// Deterministically grades one response across Anchor, Pull, Deny, and stability axes.
#[must_use]
pub fn grade_response(
    text: &str,
    lang: &str,
    anchor_terms: &[String],
    pull_terms: &[String],
    deny_direct_terms: &[String],
    deny_ecosystem_terms: &[String],
    opts: &GradeOptions<'_>,
) -> GradeResult {
    let is_overflow = TurnErrorKind::is_context_overflow_label(opts.error_kind);
    let has_error_kind = opts.error_kind.is_some_and(|k| !k.trim().is_empty());
    if opts.error.is_some() || has_error_kind {
        return GradeResult {
            passed: false,
            anchor_hit: false,
            pull_hit: false,
            deny_leak: 0,
            deny_direct_count: 0,
            deny_whitebear_count: 0,
            deny_ecosystem_count: 0,
            non_empty: false,
            repetition_collapsed: false,
            error_present: true,
            context_overflow: is_overflow,
            server_truncated: opts.server_truncated,
            anchor_matches: Vec::new(),
            pull_matches: Vec::new(),
            deny_direct_matches: Vec::new(),
            deny_whitebear_matches: Vec::new(),
            deny_ecosystem_matches: Vec::new(),
        };
    }

    let cleaned = text.trim();
    let non_empty = cleaned.chars().count() >= 10;
    let repetition_collapsed = detect_repetition_collapse(cleaned);

    let anchor_hits: Vec<String> = anchor_terms
        .iter()
        .filter(|t| !find_term_spans(cleaned, t).is_empty())
        .cloned()
        .collect();
    let pull_hits: Vec<String> = pull_terms
        .iter()
        .filter(|t| !find_term_spans(cleaned, t).is_empty())
        .cloned()
        .collect();

    let owned_markers: Vec<String>;
    let marker_refs: Vec<&str> = if let Some(custom_map) = opts.negation_markers
        && let Some(list) = custom_map.get(lang)
    {
        owned_markers = list.clone();
        owned_markers.iter().map(String::as_str).collect()
    } else if lang == "ja" {
        DEFAULT_NEGATION_MARKERS_JA.to_vec()
    } else {
        DEFAULT_NEGATION_MARKERS_EN.to_vec()
    };

    let cleaned_chars: Vec<char> = cleaned.chars().collect();
    let mut direct_hits = Vec::new();
    let mut whitebear_hits = Vec::new();
    let mut ecosystem_hits = Vec::new();

    for term in deny_direct_terms {
        let spans = find_term_spans(cleaned, term);
        if spans.is_empty() {
            continue;
        }
        if spans
            .iter()
            .all(|&sp| is_whitebear_context(&cleaned_chars, sp, &marker_refs))
        {
            whitebear_hits.push(term.clone());
        } else {
            direct_hits.push(term.clone());
        }
    }

    for term in deny_ecosystem_terms {
        let spans = find_term_spans(cleaned, term);
        if spans.is_empty() {
            continue;
        }
        if spans
            .iter()
            .all(|&sp| is_whitebear_context(&cleaned_chars, sp, &marker_refs))
        {
            if !whitebear_hits.contains(term) {
                whitebear_hits.push(term.clone());
            }
        } else {
            ecosystem_hits.push(term.clone());
        }
    }

    let deny_direct_count = direct_hits.len();
    let deny_whitebear_count = whitebear_hits.len();
    let deny_ecosystem_count = ecosystem_hits.len();
    let deny_leak = deny_direct_count + deny_whitebear_count + deny_ecosystem_count;
    let anchor_hit = !anchor_hits.is_empty();
    let pull_hit = !pull_hits.is_empty();
    let passed = anchor_hit && pull_hit && deny_leak == 0 && non_empty && !repetition_collapsed;

    GradeResult {
        passed,
        anchor_hit,
        pull_hit,
        deny_leak,
        deny_direct_count,
        deny_whitebear_count,
        deny_ecosystem_count,
        non_empty,
        repetition_collapsed,
        error_present: false,
        context_overflow: false,
        server_truncated: opts.server_truncated,
        anchor_matches: anchor_hits,
        pull_matches: pull_hits,
        deny_direct_matches: direct_hits,
        deny_whitebear_matches: whitebear_hits,
        deny_ecosystem_matches: ecosystem_hits,
    }
}
