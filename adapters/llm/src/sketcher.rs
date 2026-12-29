// name: adapters/llm/src/sketcher.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Calibrated multi-scale `Text / Stream Sketcher` (`0` tokenizer deps, `0` model weights,
//! `0` external deps, `0` `unsafe`, `0 std::fs`, `--no-default-features` compatible).
//!
//! Combines:
//! - Deterministic UTF-8-safe multi-scale feature extraction (exact numeric/symbol/identifier
//!   anchors, stop-word-filtered ASCII words + 4-grams, non-ASCII script runs + non-hiragana
//!   2/3-grams),
//! - Bit-exact chunk-split invariance via [`StreamSketcher`] (1-char or arbitrary UTF-8 chunking
//!   produces the identical [`TextSketch`] and 32-bit `locality_sig` as one-shot sketching),
//! - Stratified OOD null calibration via `liminika_projection::ScalarNullFloor` with strict
//!   secret-partition isolation (`Confined` items never enter public anchors, IDF weights, or
//!   null calibration statistics).

use std::collections::BTreeMap;

use liminika_liminal::{
    Lacuna, Q7_MAX, scrub_bytes_in_place, scrub_option_in_place, scrub_slice_in_place,
    scrub_slot_in_place,
};
use liminika_projection::{NullCalibrationEnvelope, ScalarNullFloor};

use crate::confinement::{BoundaryTextItem, PublicText};
use crate::pooling::default_startup_prior_probes;

/// Script stratum bucket for purely Latin / ASCII text.
pub const STRATUM_LATIN: u8 = 0;

/// Script stratum bucket for CJK / non-ASCII (or mixed CJK + ASCII technical) text.
pub const STRATUM_NON_ASCII: u8 = 1;

#[inline]
const fn script_stratum_from_counts(ascii_alnum_chars: u32, non_ascii_alnum_chars: u32) -> u8 {
    if non_ascii_alnum_chars >= 2 || (non_ascii_alnum_chars > 0 && ascii_alnum_chars == 0) {
        STRATUM_NON_ASCII
    } else {
        STRATUM_LATIN
    }
}

const MAX_ASCII_TOKEN_CHARS: usize = 64;
const MAX_SCRIPT_RUN_CHARS: usize = 16;

/// Hard upper bound on distinct features retained by [`StreamSketcher`] (`8,192`) to prevent
/// unbounded memory growth on adversarial or multi-megabyte token streams.
pub const MAX_SKETCH_FEATURES: usize = 8_192;

const WEIGHT_EXACT_SYMBOL: f32 = 3.5;
const WEIGHT_NON_ASCII_RUN: f32 = 2.4;
const WEIGHT_ASCII_WORD: f32 = 2.0;
const WEIGHT_NON_ASCII_3GRAM: f32 = 1.9;
const WEIGHT_NON_ASCII_2GRAM: f32 = 1.05;
const WEIGHT_ASCII_4GRAM: f32 = 0.55;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

const ASCII_STOPWORDS: &[&str] = &[
    "about", "after", "all", "also", "and", "any", "are", "based", "been", "before", "being",
    "between", "both", "but", "can", "could", "did", "does", "during", "each", "five", "for",
    "four", "from", "had", "has", "have", "how", "into", "its", "just", "make", "many", "more",
    "most", "not", "one", "only", "onto", "other", "our", "over", "per", "should", "some", "such",
    "than", "that", "the", "their", "then", "there", "these", "this", "those", "three", "through",
    "two", "under", "use", "used", "using", "very", "via", "was", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "within", "without", "would",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FeatureKind {
    ExactSymbol = 1,
    AsciiWord = 2,
    Ascii4Gram = 3,
    NonAsciiRun = 4,
    NonAscii2Gram = 5,
    NonAscii3Gram = 6,
}

impl FeatureKind {
    #[inline]
    const fn tag(self) -> u8 {
        self as u8
    }

    #[inline]
    const fn base_weight(self) -> f32 {
        match self {
            Self::ExactSymbol => WEIGHT_EXACT_SYMBOL,
            Self::AsciiWord => WEIGHT_ASCII_WORD,
            Self::Ascii4Gram => WEIGHT_ASCII_4GRAM,
            Self::NonAsciiRun => WEIGHT_NON_ASCII_RUN,
            Self::NonAscii2Gram => WEIGHT_NON_ASCII_2GRAM,
            Self::NonAscii3Gram => WEIGHT_NON_ASCII_3GRAM,
        }
    }

    #[inline]
    const fn is_exact_symbol(self) -> bool {
        matches!(self, Self::ExactSymbol)
    }

    #[inline]
    const fn is_primary_atom(self) -> bool {
        matches!(
            self,
            Self::ExactSymbol | Self::AsciiWord | Self::NonAsciiRun
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct SketchFeature {
    kind: FeatureKind,
    tf: f32,
}

/// Deterministic sparse multi-scale sketch of a text stream.
#[derive(Debug, Clone, PartialEq)]
pub struct TextSketch {
    features: BTreeMap<u64, SketchFeature>,
    ascii_alnum_chars: u32,
    non_ascii_alnum_chars: u32,
    primary_atoms: u32,
    locality_sig: u32,
}

impl TextSketch {
    /// Sketches a complete UTF-8 string in one shot (bit-identical to [`StreamSketcher`]).
    #[must_use]
    pub fn from_str_one_shot(text: &str) -> Self {
        let mut s = StreamSketcher::new();
        s.push_str(text);
        s.finish()
    }

    /// Returns the deterministic script stratum (`STRATUM_LATIN` or `STRATUM_NON_ASCII`).
    #[inline]
    #[must_use]
    pub const fn script_stratum(&self) -> u8 {
        script_stratum_from_counts(self.ascii_alnum_chars, self.non_ascii_alnum_chars)
    }

    /// Returns the deterministic 32-bit locality signature derived from this sketch's features.
    #[inline]
    #[must_use]
    pub const fn locality_sig(&self) -> u32 {
        self.locality_sig
    }

    /// Returns the number of distinct extracted multi-scale features.
    #[inline]
    #[must_use]
    pub fn feature_count(&self) -> usize {
        self.features.len()
    }

    /// Returns the count of primary lexical / symbol / script-run atoms extracted.
    #[inline]
    #[must_use]
    pub const fn primary_atom_count(&self) -> u32 {
        self.primary_atoms
    }

    /// Returns `true` when zero features were extracted.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.features.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NonAsciiScript {
    None,
    Han,
    Katakana,
    Hiragana,
    Other,
}

#[inline]
fn classify_non_ascii(ch: char) -> NonAsciiScript {
    let cp = ch as u32;
    if (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
    {
        NonAsciiScript::Han
    } else if (0x30A0..=0x30FF).contains(&cp) || (0xFF66..=0xFF9F).contains(&cp) {
        NonAsciiScript::Katakana
    } else if (0x3040..=0x309F).contains(&cp) {
        NonAsciiScript::Hiragana
    } else {
        NonAsciiScript::Other
    }
}

#[inline]
fn is_math_or_greek_symbol(ch: char) -> bool {
    let cp = ch as u32;
    (0x0370..=0x03FF).contains(&cp) || (0x2200..=0x22FF).contains(&cp)
}

#[inline]
fn is_ascii_ident_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.' | '/' | '=')
}

#[inline]
fn fnv1a_feature(tag: u8, bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET_BASIS ^ u64::from(tag);
    h = h.wrapping_mul(FNV_PRIME);
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Incremental UTF-8-safe streaming text sketcher guaranteeing bit-exact chunk-split invariance.
#[derive(Debug, Clone)]
pub struct StreamSketcher {
    features: BTreeMap<u64, SketchFeature>,
    sig_acc: [f64; 32],
    ascii_buf: [u8; MAX_ASCII_TOKEN_CHARS],
    ascii_len: u8,
    non_ascii_prev: [Option<char>; 2],
    script_run_kind: NonAsciiScript,
    script_run_buf: [u8; MAX_SCRIPT_RUN_CHARS * 4],
    script_run_len: u8,
    script_run_chars: u8,
    ascii_alnum_chars: u32,
    non_ascii_alnum_chars: u32,
    primary_atoms: u32,
}

impl Default for StreamSketcher {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for StreamSketcher {
    fn drop(&mut self) {
        scrub_bytes_in_place(&mut self.ascii_buf);
        scrub_bytes_in_place(&mut self.script_run_buf);
        scrub_slot_in_place(&mut self.ascii_len, 0);
        scrub_slot_in_place(&mut self.script_run_len, 0);
        scrub_slot_in_place(&mut self.script_run_chars, 0);
        scrub_option_in_place(&mut self.non_ascii_prev[0], '\0');
        scrub_option_in_place(&mut self.non_ascii_prev[1], '\0');
        scrub_slot_in_place(&mut self.script_run_kind, NonAsciiScript::None);
        scrub_slot_in_place(&mut self.ascii_alnum_chars, 0);
        scrub_slot_in_place(&mut self.non_ascii_alnum_chars, 0);
        scrub_slot_in_place(&mut self.primary_atoms, 0);
        scrub_slice_in_place(&mut self.sig_acc, 0.0);
        for feat in self.features.values_mut() {
            scrub_slot_in_place(
                feat,
                SketchFeature {
                    kind: FeatureKind::ExactSymbol,
                    tf: 0.0,
                },
            );
        }
        self.features.clear();
    }
}

impl StreamSketcher {
    /// Creates an empty incremental [`StreamSketcher`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            features: BTreeMap::new(),
            sig_acc: [0.0_f64; 32],
            ascii_buf: [0u8; MAX_ASCII_TOKEN_CHARS],
            ascii_len: 0,
            non_ascii_prev: [None, None],
            script_run_kind: NonAsciiScript::None,
            script_run_buf: [0u8; MAX_SCRIPT_RUN_CHARS * 4],
            script_run_len: 0,
            script_run_chars: 0,
            ascii_alnum_chars: 0,
            non_ascii_alnum_chars: 0,
            primary_atoms: 0,
        }
    }

    /// Feeds one UTF-8 chunk of arbitrary length (including single-character slices).
    pub fn push_str(&mut self, chunk: &str) {
        for ch in chunk.chars() {
            self.push_char(ch);
        }
    }

    /// Returns the number of flushed lexical features accumulated so far (`O(1)`, zero alloc).
    #[inline]
    #[must_use]
    pub fn feature_count(&self) -> usize {
        self.features.len()
    }

    /// Returns the script stratum (`STRATUM_LATIN` or `STRATUM_NON_ASCII`) of all characters
    /// streamed so far (`O(1)`, zero alloc).
    #[inline]
    #[must_use]
    pub const fn script_stratum(&self) -> u8 {
        script_stratum_from_counts(self.ascii_alnum_chars, self.non_ascii_alnum_chars)
    }

    /// Returns the live 32-bit locality signature over all flushed features in $O(1)$ time with
    /// zero cloning or heap allocation (eliminating per-token $O(T^2)$ `BTreeMap` copies).
    #[inline]
    #[must_use]
    pub fn current_locality_sig(&self) -> u32 {
        if self.features.is_empty() {
            return 0;
        }
        finalize_sig_acc(&self.sig_acc)
    }

    /// Finalizes all pending boundary buffers and returns the deterministic [`TextSketch`].
    #[must_use]
    pub fn finish(mut self) -> TextSketch {
        self.flush_ascii_token();
        self.flush_script_run();
        let features = core::mem::take(&mut self.features);
        let locality_sig = compute_locality_sig(&features);
        TextSketch {
            features,
            ascii_alnum_chars: self.ascii_alnum_chars,
            non_ascii_alnum_chars: self.non_ascii_alnum_chars,
            primary_atoms: self.primary_atoms,
            locality_sig,
        }
    }

    fn push_char(&mut self, ch: char) {
        if ch.is_ascii() {
            self.reset_non_ascii_window();
            if is_ascii_ident_char(ch) {
                if ch.is_ascii_alphanumeric() {
                    self.ascii_alnum_chars = self.ascii_alnum_chars.saturating_add(1);
                }
                let idx = usize::from(self.ascii_len);
                if idx < MAX_ASCII_TOKEN_CHARS {
                    self.ascii_buf[idx] = ch as u8;
                    self.ascii_len += 1;
                }
                if usize::from(self.ascii_len) >= MAX_ASCII_TOKEN_CHARS {
                    self.flush_ascii_token();
                }
            } else {
                self.flush_ascii_token();
            }
            return;
        }

        self.flush_ascii_token();

        if is_math_or_greek_symbol(ch) {
            self.reset_non_ascii_window();
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            self.record_feature(FeatureKind::ExactSymbol, s.as_bytes(), true);
            return;
        }

        if ch.is_alphanumeric() {
            self.non_ascii_alnum_chars = self.non_ascii_alnum_chars.saturating_add(1);
            let script = classify_non_ascii(ch);
            for lc in ch.to_lowercase() {
                self.push_non_ascii_char(lc, script);
            }
        } else {
            self.reset_non_ascii_window();
        }
    }

    fn push_non_ascii_char(&mut self, ch: char, script: NonAsciiScript) {
        if let Some(p1) = self.non_ascii_prev[1] {
            let s1 = classify_non_ascii(p1);
            if !(s1 == NonAsciiScript::Hiragana && script == NonAsciiScript::Hiragana) {
                let mut buf = [0u8; 8];
                let n1 = p1.encode_utf8(&mut buf[0..4]).len();
                let n2 = ch.encode_utf8(&mut buf[n1..n1 + 4]).len();
                self.record_feature(FeatureKind::NonAscii2Gram, &buf[..n1 + n2], false);
            }
            if let Some(p0) = self.non_ascii_prev[0] {
                let s0 = classify_non_ascii(p0);
                if !(s0 == NonAsciiScript::Hiragana
                    && s1 == NonAsciiScript::Hiragana
                    && script == NonAsciiScript::Hiragana)
                {
                    let mut buf = [0u8; 12];
                    let n0 = p0.encode_utf8(&mut buf[0..4]).len();
                    let n1 = p1.encode_utf8(&mut buf[n0..n0 + 4]).len();
                    let n2 = ch.encode_utf8(&mut buf[n0 + n1..n0 + n1 + 4]).len();
                    self.record_feature(FeatureKind::NonAscii3Gram, &buf[..n0 + n1 + n2], false);
                }
            }
        }
        self.non_ascii_prev[0] = self.non_ascii_prev[1];
        self.non_ascii_prev[1] = Some(ch);

        if matches!(script, NonAsciiScript::Han | NonAsciiScript::Katakana) {
            if self.script_run_kind != script {
                self.flush_script_run();
                self.script_run_kind = script;
            }
            let mut enc = [0u8; 4];
            let encoded = ch.encode_utf8(&mut enc).as_bytes();
            let pos = usize::from(self.script_run_len);
            if pos + encoded.len() <= self.script_run_buf.len() {
                self.script_run_buf[pos..pos + encoded.len()].copy_from_slice(encoded);
                self.script_run_len += encoded.len() as u8;
                self.script_run_chars += 1;
            }
            if usize::from(self.script_run_chars) >= MAX_SCRIPT_RUN_CHARS {
                self.flush_script_run();
            }
        } else {
            self.flush_script_run();
        }
    }

    fn reset_non_ascii_window(&mut self) {
        self.non_ascii_prev = [None, None];
        self.flush_script_run();
    }

    fn flush_script_run(&mut self) {
        let len = usize::from(self.script_run_len);
        let char_len = usize::from(self.script_run_chars);
        self.script_run_len = 0;
        self.script_run_chars = 0;
        self.script_run_kind = NonAsciiScript::None;
        if len == 0 || char_len < 2 {
            return;
        }
        let mut copy = [0u8; MAX_SCRIPT_RUN_CHARS * 4];
        copy[..len].copy_from_slice(&self.script_run_buf[..len]);
        scrub_bytes_in_place(&mut self.script_run_buf[..len]);
        self.record_feature(FeatureKind::NonAsciiRun, &copy[..len], true);
        scrub_bytes_in_place(&mut copy[..len]);
    }

    fn flush_ascii_token(&mut self) {
        let raw_len = usize::from(self.ascii_len);
        if raw_len == 0 {
            return;
        }
        self.ascii_len = 0;
        let mut raw_buf = [0u8; MAX_ASCII_TOKEN_CHARS];
        raw_buf[..raw_len].copy_from_slice(&self.ascii_buf[..raw_len]);
        scrub_bytes_in_place(&mut self.ascii_buf[..raw_len]);
        let Ok(raw) = core::str::from_utf8(&raw_buf[..raw_len]) else {
            scrub_bytes_in_place(&mut raw_buf[..raw_len]);
            return;
        };
        let leading_dot = raw.starts_with('.')
            && raw.len() >= 3
            && raw[1..].bytes().all(|b| b.is_ascii_alphanumeric());
        let trimmed = if leading_dot {
            raw.trim_end_matches(['.', '-', '/', '='])
        } else {
            raw.trim_matches(['.', '-', '/', '='])
        };
        if trimmed.is_empty() {
            scrub_bytes_in_place(&mut raw_buf[..raw_len]);
            return;
        }

        let trimmed_bytes = trimmed.as_bytes();
        let has_digit = trimmed_bytes.iter().any(|b| b.is_ascii_digit());
        let has_struct_sep = leading_dot
            || trimmed_bytes
                .iter()
                .any(|b| matches!(b, b'_' | b'/' | b'=' | b'.'));
        let is_acronym = trimmed_bytes.len() >= 2
            && trimmed_bytes.len() <= 8
            && trimmed_bytes.iter().all(|b| b.is_ascii_uppercase());

        let mut lowered_buf = [0u8; MAX_ASCII_TOKEN_CHARS];
        let lower_len = trimmed_bytes.len();
        for (dst, &src) in lowered_buf[..lower_len]
            .iter_mut()
            .zip(trimmed_bytes.iter())
        {
            *dst = src.to_ascii_lowercase();
        }
        scrub_bytes_in_place(&mut raw_buf[..raw_len]);
        let Ok(lowered) = core::str::from_utf8(&lowered_buf[..lower_len]) else {
            scrub_bytes_in_place(&mut lowered_buf[..lower_len]);
            return;
        };

        if has_digit || has_struct_sep || is_acronym {
            self.record_feature(FeatureKind::ExactSymbol, lowered.as_bytes(), true);
            // Also index sub-parts of compound identifiers (e.g. `beta_q7` -> `beta`, `q7`).
            if lowered
                .as_bytes()
                .iter()
                .any(|b| matches!(b, b'_' | b'-' | b'/' | b'=' | b'.'))
            {
                for part in lowered.split(['_', '-', '/', '=', '.']) {
                    if part.is_empty() {
                        continue;
                    }
                    let part_digit = part.bytes().any(|b| b.is_ascii_digit());
                    if part_digit {
                        self.record_feature(FeatureKind::ExactSymbol, part.as_bytes(), false);
                    } else if part.len() >= 3 && !is_ascii_stopword(part) {
                        self.record_feature(FeatureKind::AsciiWord, part.as_bytes(), false);
                    }
                }
            }
            scrub_bytes_in_place(&mut lowered_buf[..lower_len]);
            return;
        }

        if lowered.len() < 3 || is_ascii_stopword(lowered) {
            scrub_bytes_in_place(&mut lowered_buf[..lower_len]);
            return;
        }

        self.record_feature(FeatureKind::AsciiWord, lowered.as_bytes(), true);
        let bytes = lowered.as_bytes();
        if bytes.len() >= 5 {
            for win in bytes.windows(4) {
                self.record_feature(FeatureKind::Ascii4Gram, win, false);
            }
        }
        scrub_bytes_in_place(&mut lowered_buf[..lower_len]);
    }

    fn record_feature(&mut self, kind: FeatureKind, bytes: &[u8], count_atom: bool) {
        let key = fnv1a_feature(kind.tag(), bytes);
        let is_new = !self.features.contains_key(&key);
        if is_new && self.features.len() >= MAX_SKETCH_FEATURES {
            return;
        }
        let entry = self
            .features
            .entry(key)
            .or_insert(SketchFeature { kind, tf: 0.0 });
        let prev_w = if entry.tf > 0.0 {
            f64::from(entry.kind.base_weight()) * (1.0 + f64::from(entry.tf).ln())
        } else {
            0.0
        };
        if entry.tf == 0.0 && count_atom && kind.is_primary_atom() {
            self.primary_atoms = self.primary_atoms.saturating_add(1);
        }
        entry.tf += 1.0;
        let next_w = f64::from(entry.kind.base_weight()) * (1.0 + f64::from(entry.tf).ln());
        let delta_w = next_w - prev_w;
        if delta_w.is_finite() {
            let mask = splitmix64(key);
            for (bit, slot) in self.sig_acc.iter_mut().enumerate() {
                if ((mask >> bit) & 1) == 1 {
                    *slot += delta_w;
                } else {
                    *slot -= delta_w;
                }
            }
        }
    }
}

#[inline]
fn finalize_sig_acc(acc: &[f64; 32]) -> u32 {
    let mut sig = 0u32;
    for (bit, &v) in acc.iter().enumerate() {
        if v >= 0.0 {
            sig |= 1u32 << bit;
        }
    }
    if sig == 0 { 1 } else { sig }
}

#[inline]
fn is_ascii_stopword(word: &str) -> bool {
    ASCII_STOPWORDS.binary_search(&word).is_ok()
}

fn compute_locality_sig(features: &BTreeMap<u64, SketchFeature>) -> u32 {
    if features.is_empty() {
        return 0;
    }
    let mut acc = [0.0_f64; 32];
    for (&hash, feat) in features {
        let w = f64::from(feat.kind.base_weight()) * (1.0 + f64::from(feat.tf).ln());
        let mask = splitmix64(hash);
        for (bit, slot) in acc.iter_mut().enumerate() {
            if ((mask >> bit) & 1) == 1 {
                *slot += w;
            } else {
                *slot -= w;
            }
        }
    }
    finalize_sig_acc(&acc)
}

/// Functional role of a public anchor registered inside [`CalibratedSketchIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SketchAnchorRole {
    /// Grounded factual reference statement.
    Fact,
    /// Contrastive boundary guard statement.
    Guard,
}

/// Configuration controlling OOD null floor calibration in [`CalibratedSketchIndex`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SketchCalibrationConfig {
    /// Conservative tail multiplier above the empirical per-stratum null maximum (`>= 0.0`).
    pub sigma_margin: f32,
    /// Minimum finite floor used when neutral null probes observe zero overlap.
    pub min_floor: f32,
    /// Factor by which a guard match must exceed the best fact match to classify as `Exterior`.
    pub guard_dominance_ratio: f32,
    /// Multiplicative dampening applied when a multi-atom query matches only 1 non-symbol atom.
    pub single_atom_dampening: f32,
}

impl Default for SketchCalibrationConfig {
    fn default() -> Self {
        Self {
            sigma_margin: 0.75,
            min_floor: 0.12,
            guard_dominance_ratio: 1.05,
            single_atom_dampening: 0.45,
        }
    }
}

/// One public anchor match ranked above the calibrated per-stratum OOD null floor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SketchMatch {
    /// Caller-supplied public anchor identifier.
    pub id: u32,
    /// Anchor functional role (`Fact` or `Guard`).
    pub role: SketchAnchorRole,
    /// Effective calibrated similarity score (`[0.0, 1.0]`).
    pub score: f32,
    /// Positive robust z-score excess above the active stratum's null floor.
    pub excess_z: f32,
    /// Quantized coherence excess in Q0.7 (`1..=127`).
    pub excess_q7: u8,
    /// Number of exact numeric/symbol/identifier anchors matched.
    pub exact_symbol_hits: u32,
    /// Number of distinct primary lexical atoms matched.
    pub matched_atoms: u32,
}

impl SketchMatch {
    /// Quantizes [`Self::score`] into deterministic integer milli-units (`round(score * 1000)`)
    /// for integer-boundary APIs such as [`crate::packer::PackCandidate`].
    ///
    /// Non-finite or negative scores fail closed to `0`.
    #[inline]
    #[must_use]
    pub fn score_milli(&self) -> u32 {
        if !self.score.is_finite() || self.score <= 0.0 {
            return 0;
        }
        let scaled = (f64::from(self.score) * 1_000.0).round();
        if !scaled.is_finite() || scaled <= 0.0 {
            0
        } else if scaled >= f64::from(u32::MAX) {
            u32::MAX
        } else {
            scaled as u32
        }
    }
}

/// Complete calibrated query outcome emitted by [`CalibratedSketchIndex::query_sketch`].
#[derive(Debug, Clone, PartialEq)]
pub struct SketchQueryOutcome {
    /// Calibrated epistemic [`Lacuna`] (`Unobserved` when OOD, `Interior` / `Exterior` when grounded).
    pub lacuna: Lacuna,
    /// Quantized coherence excess in Q0.7 (`0` on `Unobserved`, `1..=127` when matched).
    pub coherence_excess_q7: u8,
    /// Quantized guard conflict excess in Q0.7 (`0` unless a guard anchor dominates).
    pub guard_excess_q7: u8,
    /// Peak effective score across public anchors (`0.0` when empty).
    pub best_score: f32,
    /// Stratum-specific calibrated OOD null floor applied to this query.
    pub applied_null_floor: f32,
    /// Script stratum classified for this query (`STRATUM_LATIN` or `STRATUM_NON_ASCII`).
    pub query_stratum: u8,
    /// Deterministic 32-bit locality signature of the query stream.
    pub query_locality_sig: u32,
    /// Ranked public anchor matches strictly exceeding `applied_null_floor`.
    pub matches: Vec<SketchMatch>,
}

#[derive(Debug, Clone)]
struct IndexedPublicAnchor {
    id: u32,
    role: SketchAnchorRole,
    text: PublicText,
    sketch: TextSketch,
    norm: f32,
}

/// Calibrated public-only multi-scale sketch index with stratified OOD null rejection.
///
/// Strictly enforces secret-partition isolation: confined (`local_only` / `SECRET`) items cannot
/// enter anchor storage, IDF document frequencies, or null calibration bounds.
#[derive(Debug, Clone)]
pub struct CalibratedSketchIndex {
    config: SketchCalibrationConfig,
    anchors: Vec<IndexedPublicAnchor>,
    idf: BTreeMap<u64, f32>,
    null_floor: Option<ScalarNullFloor>,
}

impl CalibratedSketchIndex {
    /// Creates an empty [`CalibratedSketchIndex`] with the given calibration configuration.
    #[must_use]
    pub fn new(config: SketchCalibrationConfig) -> Self {
        Self {
            config,
            anchors: Vec::new(),
            idf: BTreeMap::new(),
            null_floor: None,
        }
    }

    /// Registers an explicitly [`PublicText`] anchor (compile-time rejects [`crate::ConfinedText`]).
    pub fn register_public_anchor(&mut self, id: u32, role: SketchAnchorRole, text: &PublicText) {
        let sketch = TextSketch::from_str_one_shot(text.as_str());
        self.anchors.push(IndexedPublicAnchor {
            id,
            role,
            text: text.clone(),
            sketch,
            norm: 0.0,
        });
        self.null_floor = None;
    }

    /// Registers `item` strictly when it is [`BoundaryTextItem::Public`].
    ///
    /// Returns `false` and performs zero state mutation for [`BoundaryTextItem::Confined`] items,
    /// guaranteeing 0-bit non-interference across IDF weights, null bounds, and query scores.
    pub fn register_boundary_anchor(
        &mut self,
        id: u32,
        role: SketchAnchorRole,
        item: &BoundaryTextItem,
    ) -> bool {
        let Some(public) = item.as_public() else {
            return false;
        };
        self.register_public_anchor(id, role, public);
        true
    }

    /// Returns the number of registered public anchors.
    #[inline]
    #[must_use]
    pub fn anchor_count(&self) -> usize {
        self.anchors.len()
    }

    /// Borrows the public text of a registered anchor by `id`.
    #[must_use]
    pub fn anchor_text(&self, id: u32) -> Option<&PublicText> {
        self.anchors.iter().find(|a| a.id == id).map(|a| &a.text)
    }

    /// Borrows the fitted stratified [`ScalarNullFloor`], if calibrated.
    #[inline]
    #[must_use]
    pub fn null_floor(&self) -> Option<&ScalarNullFloor> {
        self.null_floor.as_ref()
    }

    /// Fits IDF weights and the stratified OOD null floor using the built-in 48 neutral
    /// multilingual startup probes (`startup_prior_probes.txt`).
    pub fn calibrate_default(&mut self) {
        let probes = default_startup_prior_probes();
        self.calibrate_with_null_probes(&probes);
    }

    /// Fits IDF weights over registered public anchors and calibrates [`ScalarNullFloor`] by
    /// scoring each held-out neutral probe against the entire registered public anchor set.
    pub fn calibrate_with_null_probes(&mut self, null_probes: &[&str]) {
        self.recompute_idf_and_norms();
        if self.anchors.is_empty() {
            self.null_floor = None;
            return;
        }
        let mut samples = Vec::with_capacity(null_probes.len());
        for &probe in null_probes {
            let sketch = TextSketch::from_str_one_shot(probe);
            if sketch.is_empty() {
                continue;
            }
            let mut peak = 0.0_f32;
            for anchor in &self.anchors {
                let (score, _, _) = self.score_against_anchor(&sketch, anchor);
                if score > peak {
                    peak = score;
                }
            }
            samples.push((sketch.script_stratum(), peak));
        }
        self.null_floor = ScalarNullFloor::fit_stratified(
            &samples,
            self.config.sigma_margin,
            self.config.min_floor,
        );
    }

    /// Queries the calibrated index with a raw public string (delegates to [`Self::query_sketch`]).
    #[must_use]
    pub fn query_str(&self, query: &str) -> SketchQueryOutcome {
        let sketch = TextSketch::from_str_one_shot(query);
        self.query_sketch(&sketch)
    }

    /// Queries the calibrated index directly against a live [`StreamSketcher`] without cloning
    /// its feature map (eliminates per-token $O(T^2)$ map copies).
    #[must_use]
    pub fn query_stream(&self, sketcher: &StreamSketcher) -> SketchQueryOutcome {
        self.query_feature_map(
            &sketcher.features,
            sketcher.script_stratum(),
            sketcher.primary_atoms,
            sketcher.current_locality_sig(),
        )
    }

    /// Queries the calibrated index with a precomputed [`TextSketch`] (such as from
    /// [`StreamSketcher::finish`]).
    #[must_use]
    pub fn query_sketch(&self, query: &TextSketch) -> SketchQueryOutcome {
        self.query_feature_map(
            &query.features,
            query.script_stratum(),
            query.primary_atoms,
            query.locality_sig(),
        )
    }

    fn query_feature_map(
        &self,
        features: &BTreeMap<u64, SketchFeature>,
        stratum: u8,
        primary_atoms: u32,
        locality_sig: u32,
    ) -> SketchQueryOutcome {
        let bound = self.null_floor.as_ref().map(|nf| nf.bound_for(stratum));
        let applied_floor = bound.map_or(self.config.min_floor, |b| b.floor);

        if self.anchors.is_empty() || features.is_empty() {
            return SketchQueryOutcome {
                lacuna: Lacuna::Unobserved,
                coherence_excess_q7: 0,
                guard_excess_q7: 0,
                best_score: 0.0,
                applied_null_floor: applied_floor,
                query_stratum: stratum,
                query_locality_sig: locality_sig,
                matches: Vec::new(),
            };
        }

        let mut best_score = 0.0_f32;
        let mut matches = Vec::new();
        for anchor in &self.anchors {
            let (score, exact_hits, atom_hits) =
                self.score_features_against_anchor(features, primary_atoms, anchor);
            if score > best_score {
                best_score = score;
            }
            let excess_z = match bound {
                Some(b) => b.excess_z(score),
                None => ((score - applied_floor) / 0.10_f32).max(0.0),
            };
            let excess_q7 = NullCalibrationEnvelope::quantize_excess_z_q7(excess_z);
            if excess_q7 > 0 {
                matches.push(SketchMatch {
                    id: anchor.id,
                    role: anchor.role,
                    score,
                    excess_z,
                    excess_q7,
                    exact_symbol_hits: exact_hits,
                    matched_atoms: atom_hits,
                });
            }
        }

        matches.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.role.cmp(&b.role))
                .then_with(|| a.id.cmp(&b.id))
        });

        let Some(top) = matches.first().copied() else {
            return SketchQueryOutcome {
                lacuna: Lacuna::Unobserved,
                coherence_excess_q7: 0,
                guard_excess_q7: 0,
                best_score,
                applied_null_floor: applied_floor,
                query_stratum: stratum,
                query_locality_sig: locality_sig,
                matches,
            };
        };

        let best_fact = matches
            .iter()
            .find(|m| m.role == SketchAnchorRole::Fact)
            .copied();
        let best_guard = matches
            .iter()
            .find(|m| m.role == SketchAnchorRole::Guard)
            .copied();

        let (lacuna, guard_excess_q7) = match (best_fact, best_guard) {
            (None, Some(g)) => (Lacuna::Exterior, g.excess_q7.clamp(1, Q7_MAX)),
            (Some(f), Some(g)) if g.score > f.score * self.config.guard_dominance_ratio => {
                (Lacuna::Exterior, g.excess_q7.clamp(1, Q7_MAX))
            }
            _ => (Lacuna::Interior, 0),
        };

        SketchQueryOutcome {
            lacuna,
            coherence_excess_q7: top.excess_q7.clamp(1, Q7_MAX),
            guard_excess_q7,
            best_score,
            applied_null_floor: applied_floor,
            query_stratum: stratum,
            query_locality_sig: locality_sig,
            matches,
        }
    }

    fn recompute_idf_and_norms(&mut self) {
        self.idf.clear();
        let n = self.anchors.len();
        if n == 0 {
            return;
        }
        let mut df: BTreeMap<u64, usize> = BTreeMap::new();
        for anchor in &self.anchors {
            for &feat_hash in anchor.sketch.features.keys() {
                *df.entry(feat_hash).or_insert(0) += 1;
            }
        }
        let n_f = n as f32;
        for (h, count) in df {
            let val = 1.0 + ((n_f + 1.0) / (count as f32 + 1.0)).ln();
            self.idf.insert(h, val);
        }
        for anchor in &mut self.anchors {
            let mut norm_sq = 0.0_f64;
            for (&h, feat) in &anchor.sketch.features {
                let idf = self.idf.get(&h).copied().unwrap_or(1.0);
                let w = f64::from(feature_weight(*feat, idf));
                norm_sq += w * w;
            }
            anchor.norm = norm_sq.sqrt() as f32;
        }
    }

    fn score_against_anchor(
        &self,
        query: &TextSketch,
        anchor: &IndexedPublicAnchor,
    ) -> (f32, u32, u32) {
        self.score_features_against_anchor(&query.features, query.primary_atoms, anchor)
    }

    fn score_features_against_anchor(
        &self,
        features: &BTreeMap<u64, SketchFeature>,
        primary_atoms: u32,
        anchor: &IndexedPublicAnchor,
    ) -> (f32, u32, u32) {
        if anchor.norm <= 1e-8 || features.is_empty() {
            return (0.0, 0, 0);
        }
        let mut q_norm_sq = 0.0_f64;
        let mut dot = 0.0_f64;
        let mut exact_symbol_hits = 0u32;
        let mut matched_atoms = 0u32;
        let mut non_ascii_3gram_hits = 0u32;
        let default_idf = 1.0 + ((self.anchors.len() as f32) + 1.0).ln();

        for (&h, qf) in features {
            let idf = self.idf.get(&h).copied().unwrap_or(default_idf);
            let qw = f64::from(feature_weight(*qf, idf));
            q_norm_sq += qw * qw;
            if let Some(af) = anchor.sketch.features.get(&h) {
                let aw = f64::from(feature_weight(*af, idf));
                dot += qw * aw;
                if qf.kind.is_exact_symbol() {
                    exact_symbol_hits = exact_symbol_hits.saturating_add(1);
                }
                if qf.kind.is_primary_atom() {
                    matched_atoms = matched_atoms.saturating_add(1);
                } else if qf.kind == FeatureKind::NonAscii3Gram {
                    non_ascii_3gram_hits = non_ascii_3gram_hits.saturating_add(1);
                }
            }
        }
        if non_ascii_3gram_hits >= 2 {
            matched_atoms = matched_atoms.saturating_add(1);
        }
        let q_norm = q_norm_sq.sqrt() as f32;
        if q_norm <= 1e-8 || dot <= 0.0 {
            return (0.0, 0, 0);
        }
        let mut score = ((dot as f32) / (q_norm * anchor.norm)).clamp(0.0, 1.0);
        if primary_atoms >= 2 && exact_symbol_hits == 0 && matched_atoms < 2 {
            score *= self.config.single_atom_dampening;
        }
        (score, exact_symbol_hits, matched_atoms)
    }
}

#[inline]
fn feature_weight(feat: SketchFeature, idf: f32) -> f32 {
    feat.kind.base_weight() * (1.0 + feat.tf.ln()) * idf
}

#[cfg(test)]
mod tests {
    use super::*;

    const CANARY: &str = "LMNK_CANARY_SKETCH_SECRET_4A8F";

    #[test]
    fn stream_sketcher_is_bit_exact_under_1char_and_arbitrary_splits() {
        let mixed = concat!(
            "Verify beta_Q7 = 1/128 in RIPA (Sec 1.6) and .gcso PPRC: ",
            "\u{4F4D}\u{76F8}\u{30A8}\u{30F3}\u{30C8}\u{30ED}\u{30D4}\u{30FC}",
            "\u{91CF}\u{5B50}\u{5316}\u{3092}\u{691C}\u{8A3C}\u{3059}\u{308B} ",
            "d_head/4 = 32 \u{03B8} \u{2264} 0.12"
        );
        let one_shot = TextSketch::from_str_one_shot(mixed);
        assert!(!one_shot.is_empty());
        assert_ne!(one_shot.locality_sig(), 0);
        assert_eq!(one_shot.script_stratum(), STRATUM_NON_ASCII);

        // 1-char streaming split
        let mut by_char = StreamSketcher::new();
        for ch in mixed.chars() {
            let mut buf = [0u8; 4];
            by_char.push_str(ch.encode_utf8(&mut buf));
        }
        let s_char = by_char.finish();
        assert_eq!(one_shot, s_char);

        // Irregular multi-char splits including empty chunks
        let mut by_chunks = StreamSketcher::new();
        let chars: Vec<char> = mixed.chars().collect();
        let mut idx = 0usize;
        let widths = [0, 1, 3, 2, 7, 1, 5, 4, 2, 11];
        let mut step = 0usize;
        while idx < chars.len() {
            let w = widths[step % widths.len()];
            let end = (idx + w).min(chars.len());
            let slice: String = chars[idx..end].iter().collect();
            by_chunks.push_str(&slice);
            idx = end;
            step += 1;
        }
        let s_chunks = by_chunks.finish();
        assert_eq!(one_shot, s_chunks);
    }

    #[test]
    fn sketcher_handles_empty_emoji_combining_and_long_inputs_without_panicking() {
        let empty = TextSketch::from_str_one_shot("");
        assert!(empty.is_empty());
        assert_eq!(empty.locality_sig(), 0);
        assert_eq!(empty.primary_atom_count(), 0);

        let tricky = "e\u{0301} \u{1F680}\u{1F30D} --- === /// \u{3059}\u{308B}\u{3067}\u{3059}";
        let sk_tricky = TextSketch::from_str_one_shot(tricky);
        let mut st = StreamSketcher::new();
        for ch in tricky.chars() {
            let mut buf = [0u8; 4];
            st.push_str(ch.encode_utf8(&mut buf));
        }
        assert_eq!(sk_tricky, st.finish());

        let long_ascii = "abcdefghij".repeat(40);
        let sk_long = TextSketch::from_str_one_shot(&long_ascii);
        assert!(sk_long.feature_count() > 0);
    }

    #[test]
    fn calibrated_index_rejects_ood_at_64_anchors_and_isolates_confined_items_bit_for_bit() {
        let mut idx_clean = CalibratedSketchIndex::new(SketchCalibrationConfig::default());
        let mut idx_with_secrets = CalibratedSketchIndex::new(SketchCalibrationConfig::default());

        let core_fact = PublicText::new(
            "In Notation Table Section 1, beta_Q7 equals 1/128 for Q7 phase quantization.",
        );
        let core_guard =
            PublicText::new("Correction: beta_Q7 is strictly 1/128, never 1/64 or 1/256.");
        let ja_fact = PublicText::new(concat!(
            "\u{8A18}\u{53F7}\u{8868}\u{3067}\u{306F} beta_Q7 = 1/128 ",
            "\u{304C}\u{91CF}\u{5B50}\u{5316}\u{30B9}\u{30B1}\u{30FC}\u{30EB}\u{3067}\u{3059}\u{3002}"
        ));

        idx_clean.register_public_anchor(0, SketchAnchorRole::Fact, &core_fact);
        idx_clean.register_public_anchor(1, SketchAnchorRole::Guard, &core_guard);
        idx_clean.register_public_anchor(2, SketchAnchorRole::Fact, &ja_fact);

        idx_with_secrets.register_public_anchor(0, SketchAnchorRole::Fact, &core_fact);
        idx_with_secrets.register_public_anchor(1, SketchAnchorRole::Guard, &core_guard);
        idx_with_secrets.register_public_anchor(2, SketchAnchorRole::Fact, &ja_fact);

        // Add 61 extra synthetic public technical anchors to stress multiplicity (64 total).
        for k in 3u32..64u32 {
            let p = PublicText::new(format!(
                "Subsystem module_{k:02} absorbs phase drift under threshold tau_{k:02} = 0.{k:02} \
                 within coordinator ring {k}."
            ));
            idx_clean.register_public_anchor(k, SketchAnchorRole::Fact, &p);
            idx_with_secrets.register_public_anchor(k, SketchAnchorRole::Fact, &p);
        }

        // Attempt to inject 100 confined anchors carrying CANARY into idx_with_secrets.
        for s in 1000u32..1100u32 {
            let item = BoundaryTextItem::confined(format!(
                "Confidential confined token {CANARY} slot_{s} beta_Q7 override"
            ));
            assert!(!idx_with_secrets.register_boundary_anchor(s, SketchAnchorRole::Fact, &item));
        }
        assert_eq!(idx_clean.anchor_count(), 64);
        assert_eq!(idx_with_secrets.anchor_count(), 64);

        idx_clean.calibrate_default();
        idx_with_secrets.calibrate_default();

        // 0-bit non-interference: null floor must be bit-identical despite 100 confined attempts.
        assert_eq!(idx_clean.null_floor(), idx_with_secrets.null_floor());

        // In-domain exact numeric/identifier recall hits strongly in EN and JA.
        let q_en = idx_clean.query_str("What is beta_Q7 in the Notation Table?");
        assert_eq!(q_en.lacuna, Lacuna::Interior);
        assert!(q_en.coherence_excess_q7 > 0);
        assert_eq!(q_en.matches[0].id, 0);
        assert_eq!(
            q_en,
            idx_with_secrets.query_str("What is beta_Q7 in the Notation Table?")
        );

        let q_ja = idx_clean.query_str(concat!(
            "\u{8A18}\u{53F7}\u{8868}\u{306E} beta_Q7 ",
            "\u{91CF}\u{5B50}\u{5316}\u{30B9}\u{30B1}\u{30FC}\u{30EB}\u{306F}\u{4F55}\u{3067}\u{3059}\u{304B}\u{FF1F}"
        ));
        assert_eq!(q_ja.lacuna, Lacuna::Interior);
        assert_eq!(q_ja.matches[0].id, 2);

        // Guard dominance triggers Exterior.
        let q_guard =
            idx_clean.query_str("Correction check: is beta_Q7 1/64 or 1/256 instead of 1/128?");
        assert_eq!(q_guard.lacuna, Lacuna::Exterior);
        assert!(q_guard.guard_excess_q7 > 0);
        assert_eq!(q_guard.matches[0].role, SketchAnchorRole::Guard);

        // OOD prompts (including single-word fluke "absorbs" / "system") must stay Unobserved.
        let ood_prompts = [
            "How do green plants absorb sunlight during photosynthesis?",
            "What is the capital city of France?",
            "Recommend a simple tomato pasta sauce recipe for dinner.",
            "How many days are in a leap year?",
            concat!(
                "\u{590F}\u{306E}\u{796D}\u{308A}\u{3067}\u{82B1}\u{706B}\u{3092}",
                "\u{898B}\u{308B}\u{306E}\u{306B}\u{304A}\u{3059}\u{3059}\u{3081}\u{306E}",
                "\u{5834}\u{6240}\u{3092}\u{6559}\u{3048}\u{3066}\u{304F}\u{3060}\u{3055}\u{3044}\u{3002}"
            ),
            concat!(
                "\u{96E8}\u{306E}\u{65E5}\u{306B}\u{5BA4}\u{5185}\u{3067}\u{3067}\u{304D}\u{308B}",
                "\u{8EFD}\u{3044}\u{30B9}\u{30C8}\u{30EC}\u{30C3}\u{30C1}\u{306F}",
                "\u{4F55}\u{3067}\u{3059}\u{304B}\u{3002}"
            ),
        ];
        for prompt in ood_prompts {
            let out = idx_clean.query_str(prompt);
            assert_eq!(
                out.lacuna,
                Lacuna::Unobserved,
                "OOD prompt leaked through calibrated floor: prompt={prompt:?} score={} floor={}",
                out.best_score,
                out.applied_null_floor
            );
            assert!(out.matches.is_empty());
        }

        // Direct query for the confined CANARY yields zero matches in idx_with_secrets.
        let q_canary = idx_with_secrets.query_str(CANARY);
        assert_eq!(q_canary.lacuna, Lacuna::Unobserved);
        assert!(q_canary.matches.is_empty());
        assert!(idx_with_secrets.anchor_text(1000).is_none());
    }

    #[test]
    fn query_stream_matches_query_sketch_without_cloning_and_quantizes_score_milli() {
        let mut idx = CalibratedSketchIndex::new(SketchCalibrationConfig::default());
        idx.register_public_anchor(
            7,
            SketchAnchorRole::Fact,
            &PublicText::new("Notation Table specifies beta_Q7 = 1/128 exactly."),
        );
        idx.calibrate_default();

        let mut streamer = StreamSketcher::new();
        assert_eq!(streamer.feature_count(), 0);
        streamer.push_str("Notation Table ");
        streamer.push_str("beta_Q7 ");
        assert!(streamer.feature_count() > 0);
        let live_out = idx.query_stream(&streamer);
        let finished = streamer.finish();
        let finished_out = idx.query_sketch(&finished);
        assert_eq!(live_out, finished_out);
        assert_eq!(live_out.lacuna, Lacuna::Interior);
        assert_eq!(live_out.matches[0].id, 7);
        assert!(live_out.matches[0].score_milli() > 0);

        // Mixed ASCII-heavy + short CJK technical text must agree on script_stratum & query_stream.
        let mixed_ja_en = "Notation Table specifies beta_Q7 = 1/128 \u{306E}\u{5B9A}\u{7FA9} ";
        let mut mixed_stream = StreamSketcher::new();
        mixed_stream.push_str(mixed_ja_en);
        let live_mixed = idx.query_stream(&mixed_stream);
        let live_stratum = mixed_stream.script_stratum();
        let finished_mixed = mixed_stream.finish();
        assert_eq!(live_stratum, finished_mixed.script_stratum());
        assert_eq!(live_stratum, STRATUM_NON_ASCII);
        assert_eq!(live_mixed, idx.query_sketch(&finished_mixed));

        let nan_match = SketchMatch {
            id: 1,
            role: SketchAnchorRole::Fact,
            score: f32::NAN,
            excess_z: 0.0,
            excess_q7: 0,
            exact_symbol_hits: 0,
            matched_atoms: 0,
        };
        assert_eq!(nan_match.score_milli(), 0);
    }
}
