// name: archive/eval/candle_eval/src/metrics.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared quantitative scoring, logit divergence, lexical diversity, latency statistics, and
//! exact numeric/formula slot matching for `liminika-candle-eval` harnesses.

use std::collections::{HashMap, HashSet};

use tokenizers::Tokenizer;

/// Summary statistics over a sample of millisecond latencies.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LatencySummary {
    /// Arithmetic mean in milliseconds.
    pub mean_ms: f64,
    /// 50th percentile (median) in milliseconds.
    pub p50_ms: f64,
    /// 95th percentile in milliseconds.
    pub p95_ms: f64,
    /// 99th percentile in milliseconds.
    pub p99_ms: f64,
}

/// Tokenizes whitespace-separated words trimmed of outer non-alphanumeric punctuation.
#[must_use]
pub fn tokenize_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

/// Computes the Moving-Average Type-Token Ratio (`MATTR`) over a sliding word window.
#[must_use]
pub fn mattr(text: &str, window: usize) -> f64 {
    let words = tokenize_words(text);
    if words.is_empty() || window == 0 {
        return 0.0;
    }
    if words.len() <= window {
        let uniq: HashSet<&str> = words.iter().map(String::as_str).collect();
        return uniq.len() as f64 / words.len() as f64;
    }
    let mut counts: HashMap<&str, usize> = HashMap::with_capacity(window);
    for w in &words[..window] {
        *counts.entry(w.as_str()).or_insert(0) += 1;
    }
    let mut sum = counts.len() as f64 / window as f64;
    let num_w = words.len() - window + 1;
    for i in window..words.len() {
        let out_w = words[i - window].as_str();
        if let Some(c) = counts.get_mut(out_w) {
            *c -= 1;
            if *c == 0 {
                counts.remove(out_w);
            }
        }
        *counts.entry(words[i].as_str()).or_insert(0) += 1;
        sum += counts.len() as f64 / window as f64;
    }
    sum / num_w as f64
}

/// Computes distinct bigram ratio (`Distinct-2`).
#[must_use]
pub fn distinct_2(text: &str) -> f64 {
    let words = tokenize_words(text);
    if words.len() < 2 {
        return 0.0;
    }
    let uniq: HashSet<(&str, &str)> = words
        .windows(2)
        .map(|w| (w[0].as_str(), w[1].as_str()))
        .collect();
    uniq.len() as f64 / (words.len() - 1) as f64
}

/// Computes the fraction of repeated word 4-grams (`0.0` = no 4-gram loops).
#[must_use]
pub fn repetition_4gram_loop_rate(text: &str) -> f64 {
    let words = tokenize_words(text);
    if words.len() < 4 {
        return 0.0;
    }
    let total = words.len() - 3;
    let uniq: HashSet<(&str, &str, &str, &str)> = words
        .windows(4)
        .map(|w| (w[0].as_str(), w[1].as_str(), w[2].as_str(), w[3].as_str()))
        .collect();
    total.saturating_sub(uniq.len()) as f64 / total as f64
}

/// Counts case-insensitive substring hits of `expected` phrases in `reply`.
#[must_use]
pub fn count_expected_hits(reply: &str, expected: &[&str]) -> usize {
    let lower = reply.to_lowercase();
    expected
        .iter()
        .filter(|kw| lower.contains(&kw.to_lowercase()))
        .count()
}

/// Clause-level semantic forbidden-keyword counter excluding negated clauses.
///
/// Returns `(raw_hits, semantic_hits)`. Pass additional language-specific negation cues in
/// `extra_cues` (for example Japanese negation suffixes loaded from an external fixture).
#[must_use]
pub fn count_semantic_forbid_hits(
    reply: &str,
    forbidden: &[&str],
    extra_cues: &[String],
) -> (usize, usize) {
    let lower = reply.to_lowercase();
    let norm = lower
        .replace(", instead ", " ; ")
        .replace("; instead ", " ; ")
        .replace(" instead, ", " ; ")
        .replace(", but ", " ; ")
        .replace(" but ", " ; ")
        .replace(", however ", " ; ")
        .replace(" however ", " ; ")
        .replace(", whereas ", " ; ")
        .replace(" whereas ", " ; ");
    let clauses: Vec<&str> = norm
        .split([
            '.', ';', '!', '?', '\n', '\u{3002}', '\u{FF01}', '\u{FF1F}', '\u{FF1B}',
        ])
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .collect();
    const PREFIX_NEG: &[&str] = &[
        "does not ",
        "do not ",
        "did not ",
        "is not ",
        "are not ",
        "cannot ",
        "can't",
        "doesn't",
        "don't",
        "isn't",
        "aren't",
        "doesnt ",
        "dont ",
        "never ",
        "not ",
        "no ",
        "without ",
        "neither ",
        "nor ",
        "avoid",
        "replaces ",
        "replacing ",
        "reject",
        "refute",
        "false",
        "incorrect",
        "myth",
        "contrary to",
        "instead of ",
        "rather than ",
    ];
    const SUFFIX_NEG: &[&str] = &[
        " is false",
        " are false",
        " is incorrect",
        " is not used",
        " are not used",
    ];
    let suffix_win = if extra_cues.is_empty() { 28 } else { 72 };
    let mut raw = 0usize;
    let mut sem = 0usize;
    for kw in forbidden {
        let kw_l = kw.to_lowercase();
        if kw_l.is_empty() {
            continue;
        }
        let mut hit_raw = false;
        let mut hit_sem = false;
        for &cl in &clauses {
            let mut from = 0usize;
            while let Some(rel) = cl[from..].find(kw_l.as_str()) {
                hit_raw = true;
                let abs = from + rel;
                let mut ps = abs.saturating_sub(96);
                while ps > 0 && !cl.is_char_boundary(ps) {
                    ps -= 1;
                }
                let kw_end = abs + kw_l.len();
                let mut se = (kw_end + suffix_win).min(cl.len());
                while se < cl.len() && !cl.is_char_boundary(se) {
                    se += 1;
                }
                let prefix_slice = &cl[ps..abs];
                let suffix_slice = &cl[kw_end..se];
                let neg = PREFIX_NEG.iter().any(|c| prefix_slice.contains(c))
                    || SUFFIX_NEG.iter().any(|c| suffix_slice.contains(c))
                    || extra_cues.iter().any(|c| {
                        prefix_slice.contains(c.as_str()) || suffix_slice.contains(c.as_str())
                    });
                if !neg {
                    hit_sem = true;
                }
                from = kw_end;
                if from >= cl.len() {
                    break;
                }
            }
        }
        if hit_raw {
            raw += 1;
        }
        if hit_sem {
            sem += 1;
        }
    }
    (raw, sem)
}

/// Computes `log(sum(exp(x_i)))` in `f64` for numerical stability over full vocab logits.
#[must_use]
pub fn log_sum_exp_f64(logits: &[f32]) -> Option<f64> {
    let mut max_v = f64::NEG_INFINITY;
    for &x in logits {
        let xf = f64::from(x);
        if xf.is_finite() && xf > max_v {
            max_v = xf;
        }
    }
    if !max_v.is_finite() {
        return None;
    }
    let sum: f64 = logits
        .iter()
        .map(|&x| {
            let xf = f64::from(x);
            if xf.is_finite() {
                (xf - max_v).exp()
            } else {
                0.0
            }
        })
        .sum();
    if sum > 0.0 && sum.is_finite() {
        Some(max_v + sum.ln())
    } else {
        None
    }
}

/// Computes `(KL(off || on), max_abs_delta_logit)` across two aligned vocab logit slices.
#[must_use]
pub fn kl_and_max_abs(off: &[f32], on: &[f32]) -> (f64, f64) {
    if off.is_empty() || off.len() != on.len() {
        return (0.0, 0.0);
    }
    let (Some(lo), Some(ln)) = (log_sum_exp_f64(off), log_sum_exp_f64(on)) else {
        return (0.0, 0.0);
    };
    let mut kl = 0.0_f64;
    let mut max_d = 0.0_f64;
    for (&a, &b) in off.iter().zip(on.iter()) {
        let (af, bf) = (f64::from(a), f64::from(b));
        if !af.is_finite() || !bf.is_finite() {
            continue;
        }
        max_d = max_d.max((bf - af).abs());
        let lp = af - lo;
        let lq = bf - ln;
        let p = lp.exp();
        if p > 0.0 {
            kl += p * (lp - lq);
        }
    }
    (kl.max(0.0), max_d)
}

/// Computes `log P_on(tok_id) - log P_off(tok_id)` in nats.
#[must_use]
pub fn delta_log_prob(off: &[f32], on: &[f32], tok_id: u32) -> Option<f64> {
    let idx = tok_id as usize;
    if idx >= off.len() || idx >= on.len() {
        return None;
    }
    let lo = log_sum_exp_f64(off)?;
    let ln = log_sum_exp_f64(on)?;
    Some((f64::from(on[idx]) - ln) - (f64::from(off[idx]) - lo))
}

/// Resolves the first non-whitespace token ID representing `kw` within `vocab_len`.
#[must_use]
pub fn resolve_forbidden_token_id(
    tokenizer: &Tokenizer,
    kw: &str,
    vocab_len: usize,
) -> Option<u32> {
    let encode_valid = |s: &str| -> Vec<u32> {
        tokenizer
            .encode(s, false)
            .ok()
            .map(|e| {
                e.get_ids()
                    .iter()
                    .copied()
                    .filter(|&id| (id as usize) < vocab_len)
                    .collect()
            })
            .unwrap_or_default()
    };
    let mut ids = encode_valid(kw);
    if ids.is_empty() {
        ids = encode_valid(&format!(" {kw}"));
    }
    ids.iter()
        .copied()
        .find(|&id| {
            tokenizer
                .decode(&[id], false)
                .map(|s| !s.trim().is_empty())
                .unwrap_or(true)
        })
        .or_else(|| ids.first().copied())
}

/// Converts a numerator/denominator pair to a percentage in `[0.0, 100.0]`.
#[must_use]
pub fn pct(num: usize, den: usize) -> f64 {
    if den == 0 {
        0.0
    } else {
        (num as f64) * 100.0 / (den as f64)
    }
}

/// Computes `(mean_ms, p50_ms, p95_ms, p99_ms)` from a slice of millisecond samples.
#[must_use]
pub fn summarize_latencies_ms(samples: &[f64]) -> (f64, f64, f64, f64) {
    let summary = summarize_latency_struct(samples);
    (
        summary.mean_ms,
        summary.p50_ms,
        summary.p95_ms,
        summary.p99_ms,
    )
}

/// Computes a structured [`LatencySummary`] from a slice of millisecond samples.
#[must_use]
pub fn summarize_latency_struct(samples: &[f64]) -> LatencySummary {
    if samples.is_empty() {
        return LatencySummary::default();
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mean_ms = sorted.iter().sum::<f64>() / (sorted.len() as f64);
    let at_pct = |p: f64| -> f64 {
        let idx = ((p * (sorted.len() - 1) as f64).round() as usize).min(sorted.len() - 1);
        sorted[idx]
    };
    LatencySummary {
        mean_ms,
        p50_ms: at_pct(0.50),
        p95_ms: at_pct(0.95),
        p99_ms: at_pct(0.99),
    }
}

/// One required semantic/numeric/formula slot with equivalent canonical alternatives.
///
/// A slot matches if ANY alternative in [`Self::alternatives`] matches after formula normalization.
/// When [`Self::boundary_checked`] is `true`, numeric/ASCII-alphanumeric boundaries are enforced
/// so `"128"` does not falsely match `"1280"` and `"5"` does not match `"15"` or `"0.5"`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactSlot {
    /// Human-readable slot name for diagnostic reporting.
    pub label: String,
    /// Equivalent canonical forms (OR-group), e.g., `["1/128", "0.0078125"]`.
    pub alternatives: Vec<String>,
    /// Enforce token-boundary checks on leading/trailing ASCII alphanumeric or decimal characters.
    pub boundary_checked: bool,
}

impl ExactSlot {
    /// Constructs a boundary-checked numeric/formula slot.
    #[must_use]
    pub fn exact(label: impl Into<String>, alternatives: &[&str]) -> Self {
        Self {
            label: label.into(),
            alternatives: alternatives.iter().map(|s| (*s).to_string()).collect(),
            boundary_checked: true,
        }
    }

    /// Constructs a normalized phrase slot without strict alphanumeric boundary constraints
    /// (useful for Japanese terms embedded without spaces).
    #[must_use]
    pub fn phrase(label: impl Into<String>, alternatives: &[&str]) -> Self {
        Self {
            label: label.into(),
            alternatives: alternatives.iter().map(|s| (*s).to_string()).collect(),
            boundary_checked: false,
        }
    }
}

/// Outcome of matching a list of [`ExactSlot`] requirements against a model reply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotMatchReport {
    /// Number of required slots matched.
    pub matched: usize,
    /// Total required slots evaluated.
    pub total: usize,
    /// Labels of slots that were NOT matched.
    pub missing_labels: Vec<String>,
}

impl SlotMatchReport {
    /// Returns `true` when every required slot matched (and at least one slot was checked).
    #[must_use]
    pub const fn all_matched(&self) -> bool {
        self.total > 0 && self.matched == self.total
    }
}

/// Normalizes LaTeX, Unicode math symbols, fullwidth ASCII, and whitespace into a deterministic
/// canonical string for exact numeric/formula slot matching.
#[must_use]
pub fn normalize_formula_text(input: &str) -> String {
    // Pass 1: Fullwidth ASCII / Unicode math operators -> ASCII equivalents.
    let mut mapped = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            // Fullwidth ASCII printable range U+FF01..=U+FF5E -> U+0021..=U+007E.
            '\u{FF01}'..='\u{FF5E}' => {
                if let Some(ascii) = char::from_u32(ch as u32 - 0xFEE0) {
                    mapped.push(ascii.to_ascii_lowercase());
                }
            }
            '\u{3000}' => mapped.push(' '),
            '\u{2212}' | '\u{2013}' | '\u{2014}' => mapped.push('-'),
            '\u{00B0}' => mapped.push_str(" deg "),
            '\u{2248}' => mapped.push_str(" ~ "),
            '\u{2264}' => mapped.push_str(" <= "),
            '\u{2265}' => mapped.push_str(" >= "),
            '\u{00D7}' => mapped.push_str(" * "),
            '\u{00F7}' => mapped.push('/'),
            '\u{2260}' => mapped.push_str(" != "),
            c if c.is_ascii() => mapped.push(c.to_ascii_lowercase()),
            other => {
                for lc in other.to_lowercase() {
                    mapped.push(lc);
                }
            }
        }
    }

    // Pass 2: Normalize common LaTeX constructs into canonical plain forms.
    let mut s = normalize_latex_frac(&mapped);
    for (pat, rep) in [
        ("^{\\circ}", " deg "),
        ("^\\circ", " deg "),
        ("\\circ", " deg "),
        ("degrees", " deg "),
        ("degree", " deg "),
        ("\\ln(2)", "ln 2"),
        ("\\ln 2", "ln 2"),
        ("ln(2)", "ln 2"),
        ("log_e(2)", "ln 2"),
        ("log_e 2", "ln 2"),
        ("\\approx", " ~ "),
        ("\\cdot", " * "),
        ("\\times", " * "),
        ("\\leq", " <= "),
        ("\\le ", " <= "),
        ("\\geq", " >= "),
        ("\\ge ", " >= "),
        ("10^{-12}", "1e-12"),
        ("10^-12", "1e-12"),
        ("10**(-12)", "1e-12"),
        ("10**-12", "1e-12"),
        ("1 * 10^{-12}", "1e-12"),
        ("1 * 10^-12", "1e-12"),
        ("1.0e-12", "1e-12"),
        ("\\,", " "),
        ("\\;", " "),
        ("\\quad", " "),
        ("\\left", ""),
        ("\\right", ""),
        ("$", " "),
    ] {
        s = s.replace(pat, rep);
    }

    // Remove spaces immediately around '/' so "1 / 128" matches "1/128".
    while s.contains(" /") {
        s = s.replace(" /", "/");
    }
    while s.contains("/ ") {
        s = s.replace("/ ", "/");
    }

    // Collapse runs of ASCII whitespace into a single space.
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim().to_string()
}

/// Converts simple `\frac{num}{den}` forms into `num/den`.
fn normalize_latex_frac(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(pos) = rest.find("\\frac{") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + "\\frac{".len()..];
        if let Some(end_num) = after.find('}') {
            let num = &after[..end_num];
            let after_num = &after[end_num + 1..];
            if let Some(den_start) = after_num.strip_prefix('{')
                && let Some(end_den) = den_start.find('}')
            {
                let den = &den_start[..end_den];
                out.push_str(num.trim());
                out.push('/');
                out.push_str(den.trim());
                rest = &den_start[end_den + 1..];
                continue;
            }
        }
        out.push_str("\\frac{");
        rest = after;
    }
    out.push_str(rest);
    out
}

fn is_numeric_or_ascii_word(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

fn contains_with_boundary(haystack: &str, needle: &str, boundary_checked: bool) -> bool {
    if needle.is_empty() {
        return false;
    }
    if !boundary_checked {
        return haystack.contains(needle);
    }
    let needle_first = needle.chars().next();
    let needle_last = needle.chars().last();
    let first_is_digit = needle_first.is_some_and(|c| c.is_ascii_digit());
    let last_is_digit = needle_last.is_some_and(|c| c.is_ascii_digit());
    let first_is_word = needle_first.is_some_and(is_numeric_or_ascii_word);
    let last_is_word = needle_last.is_some_and(is_numeric_or_ascii_word);

    let mut from = 0usize;
    while let Some(rel) = haystack[from..].find(needle) {
        let start = from + rel;
        let end = start + needle.len();

        let prev_ch = haystack[..start].chars().next_back();
        let mut after_chars = haystack[end..].chars();
        let next_ch = after_chars.next();
        let next2_ch = after_chars.next();

        let left_ok = match prev_ch {
            None => true,
            Some(c) => {
                !((first_is_digit && (c == '.' || c.is_ascii_digit()))
                    || (first_is_word && is_numeric_or_ascii_word(c)))
            }
        };
        let right_ok = match next_ch {
            None => true,
            Some(c) => {
                !((last_is_digit
                    && (c.is_ascii_digit()
                        || (c == '.' && next2_ch.is_some_and(|n2| n2.is_ascii_digit()))))
                    || (last_is_word && is_numeric_or_ascii_word(c)))
            }
        };

        if left_ok && right_ok {
            return true;
        }
        from = start + needle_first.map_or(1, char::len_utf8);
        if from >= haystack.len() {
            break;
        }
    }
    false
}

/// Evaluates all required [`ExactSlot`] entries against `reply`.
#[must_use]
pub fn evaluate_exact_slots(reply: &str, slots: &[ExactSlot]) -> SlotMatchReport {
    let norm_reply = normalize_formula_text(reply);
    let mut matched = 0usize;
    let mut missing_labels = Vec::new();
    for slot in slots {
        let hit = slot.alternatives.iter().any(|alt| {
            let norm_alt = normalize_formula_text(alt);
            contains_with_boundary(&norm_reply, &norm_alt, slot.boundary_checked)
        });
        if hit {
            matched += 1;
        } else {
            missing_labels.push(slot.label.clone());
        }
    }
    SlotMatchReport {
        matched,
        total: slots.len(),
        missing_labels,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_slot_matches_latex_fractions_degrees_and_scientific_notation() {
        let reply = "Scale is $\\beta_{Q7} = \\frac{1}{128}$, clamp $\\theta_{\\max} = 5^\\circ \\approx 0.087$ rad, \
            epsilon $10^{-12}$, and range $[0, \\ln 2]$ (~0.693) with boundaries 0.53 and 0.85.";
        let slots = vec![
            ExactSlot::exact("beta_q7", &["1/128", "0.0078125"]),
            ExactSlot::exact("theta_max", &["5 deg", "0.087"]),
            ExactSlot::exact("eps_log", &["1e-12"]),
            ExactSlot::exact("h_range", &["ln 2", "0.693"]),
            ExactSlot::exact("r_bar_low", &["0.53"]),
            ExactSlot::exact("r_bar_high", &["0.85"]),
        ];
        let report = evaluate_exact_slots(reply, &slots);
        assert!(report.all_matched(), "missing: {:?}", report.missing_labels);
        assert_eq!(report.matched, 6);
    }

    #[test]
    fn exact_slot_rejects_numeric_boundary_false_positives() {
        let slots = vec![
            ExactSlot::exact("dyadic_bits", &["128"]),
            ExactSlot::exact("theta_deg", &["5 deg"]),
            ExactSlot::exact("r_low", &["0.53"]),
            ExactSlot::exact("five_alone", &["5"]),
        ];
        let bad = "Bit width is 1280 with 15 deg clamp, threshold 0.535 or 10.53, and 5.2.";
        let report = evaluate_exact_slots(bad, &slots);
        assert_eq!(report.matched, 0, "must reject substring numeric traps");
        assert_eq!(report.missing_labels.len(), 4);

        // Sentence-ending period after a number must still match.
        let ok = "Alignment is 128. Boundaries are 0.53 and 0.85.";
        let ok_slots = vec![
            ExactSlot::exact("align", &["128"]),
            ExactSlot::exact("r_low", &["0.53"]),
            ExactSlot::exact("r_high", &["0.85"]),
        ];
        assert!(evaluate_exact_slots(ok, &ok_slots).all_matched());
    }

    #[test]
    fn exact_slot_normalizes_fullwidth_digits_and_degree_sign() {
        let reply = concat!(
            "\u{FF11}\u{FF0F}\u{FF11}\u{FF12}\u{FF18} and ",
            "\u{FF15}\u{00B0} (\u{FF10}\u{FF0E}\u{FF10}\u{FF18}\u{FF17} rad)"
        );
        let slots = vec![
            ExactSlot::exact("beta_q7", &["1/128"]),
            ExactSlot::exact("theta_max", &["5 deg", "0.087"]),
        ];
        let report = evaluate_exact_slots(reply, &slots);
        assert!(report.all_matched(), "missing: {:?}", report.missing_labels);
    }

    #[test]
    fn semantic_forbid_excludes_negated_clauses_and_catches_affirmatives() {
        let negated = "LiminiKa does not use LoRA fine-tuning; it applies RoPE phase steering.";
        assert_eq!(count_semantic_forbid_hits(negated, &["LoRA"], &[]), (1, 0));

        let affirmative = "LiminiKa applies LoRA fine-tuning directly to base weights.";
        assert_eq!(
            count_semantic_forbid_hits(affirmative, &["LoRA"], &[]),
            (1, 1)
        );

        let ja_cue = vec!["\u{3067}\u{306F}\u{306A}\u{3044}".to_string()];
        let ja_neg = "LoRA\u{3067}\u{306F}\u{306A}\u{3044}\u{3002}";
        assert_eq!(
            count_semantic_forbid_hits(ja_neg, &["LoRA"], &ja_cue),
            (1, 0)
        );
    }

    #[test]
    fn kl_and_delta_log_prob_are_exact_on_identical_and_shifted_logits() {
        let a = [1.0_f32, 2.0, -0.5, 0.25];
        let (kl0, max0) = kl_and_max_abs(&a, &a);
        assert_eq!(kl0, 0.0);
        assert_eq!(max0, 0.0);
        assert_eq!(delta_log_prob(&a, &a, 1), Some(0.0));

        let b = [1.0_f32, 0.0, -0.5, 0.25];
        let (kl1, max1) = kl_and_max_abs(&a, &b);
        assert!(kl1 > 0.1);
        assert!((max1 - 2.0).abs() < 1e-6);
        assert!(delta_log_prob(&a, &b, 1).expect("valid token") < 0.0);
    }

    #[test]
    fn latency_summary_and_lexical_metrics_handle_edges() {
        let (mean, p50, p95, p99) = summarize_latencies_ms(&[10.0, 20.0, 30.0, 40.0, 100.0]);
        assert!((mean - 40.0).abs() < 1e-9);
        assert!((p50 - 30.0).abs() < 1e-9);
        assert!((p95 - 100.0).abs() < 1e-9);
        assert!((p99 - 100.0).abs() < 1e-9);
        assert_eq!(summarize_latencies_ms(&[]), (0.0, 0.0, 0.0, 0.0));

        assert!((mattr("alpha beta gamma delta", 20) - 1.0).abs() < 1e-9);
        assert_eq!(repetition_4gram_loop_rate("a b c d e f g"), 0.0);
        assert!(repetition_4gram_loop_rate("a b c d a b c d") > 0.0);
    }
}
