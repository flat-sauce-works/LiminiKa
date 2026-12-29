// name: adapters/shadow/src/lanes_mount.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Undirected in-memory UTF-8 text fragment ingestion (`&[u8]`, `zero_fs`, `0` custom extensions,
//! `0` raw byte retention in public records), 3-lane directional mounting (`Anchor` / `Pull` /
//! `Deny`), automatic derivation of the 4th lane (`Mediate`), bounded recursion (`<= 1`),
//! `Unsatisfiable` circuit breaker, and lossless projection onto `Lv.0` [`Lanes4`].

use liminika_liminal::{Lacuna, Lanes4, Q7_MAX, Q7_UNIT};

use crate::error::ShadowSearchError;
use crate::signal::ObservationSignal;

/// Hard maximum byte length for a single undirected UTF-8 fragment (`4,096 B`).
pub const MAX_FRAGMENT_BYTES: usize = 4_096;

/// Maximum undirected fragments mountable onto each of the three mountable lanes (`8`).
pub const MAX_MOUNT_FRAGMENTS_PER_LANE: usize = 8;

/// Maximum exact 64-bit unit digests retained per undirected fragment (`32`).
pub const FRAGMENT_EXACT_UNIT_CAP: usize = 32;

/// Maximum exact 64-bit unit digests aggregated per lane on a [`LaneMountTable`] (`64`).
pub const LANE_EXACT_UNIT_CAP: usize = 64;

/// Hard recursion ceiling for automatic lane mediation (`<= 1`).
pub const MAX_MEDIATION_RECURSION: u8 = 1;

const FNV_OFFSET_64: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME_64: u64 = 0x0000_0100_0000_01B3;
const OVERFLOW_WORDS: usize = 8;
const OVERFLOW_BIT_MASK: usize = (OVERFLOW_WORDS * 64) - 1;
const MAX_HAN_BIGRAMS_PER_RUN: usize = 16;
const MAX_KATAKANA_BIGRAMS_PER_RUN: usize = 12;

#[inline]
fn fnv1a_64_bytes(seed: u64, bytes: &[u8]) -> u64 {
    let mut h = seed;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME_64);
    }
    h
}

#[inline]
fn fnv1a_64_casefold_unicode(text: &str) -> u64 {
    let mut h = FNV_OFFSET_64;
    let mut utf8_buf = [0u8; 4];
    for ch in text.chars() {
        if ch.is_ascii() {
            h ^= u64::from((ch as u8).to_ascii_lowercase());
            h = h.wrapping_mul(FNV_PRIME_64);
        } else {
            for lower in ch.to_lowercase() {
                let encoded = lower.encode_utf8(&mut utf8_buf);
                for &b in encoded.as_bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(FNV_PRIME_64);
                }
            }
        }
    }
    h
}

#[inline(always)]
const fn is_forbidden_control_or_invisible(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0080..=0x009F
            | 0x00AD
            | 0x061C
            | 0x200B..=0x200F
            | 0x2028..=0x202E
            | 0x2060
            | 0x2066..=0x2069
            | 0xFEFF
    )
}

#[inline(always)]
const fn is_ascii_del_or_disallowed_ctrl(b: u8) -> bool {
    (b < 0x20 && b != b'\n' && b != b'\r' && b != b'\t') || b == 0x7F
}

#[inline(always)]
const fn is_unit_delimiter(ch: char) -> bool {
    ch.is_whitespace()
        || matches!(
            ch,
            ',' | ';'
                | ':'
                | '.'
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
                | '-'
                | '_'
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScriptClass {
    AsciiAlnum,
    Hiragana,
    Katakana,
    Han,
    Other,
}

#[inline(always)]
const fn classify_script(ch: char) -> ScriptClass {
    let cp = ch as u32;
    if ch.is_ascii_alphanumeric() {
        ScriptClass::AsciiAlnum
    } else if matches!(cp, 0x3040..=0x309F) {
        ScriptClass::Hiragana
    } else if matches!(cp, 0x30A0..=0x30FF | 0xFF66..=0xFF9F) {
        ScriptClass::Katakana
    } else if matches!(cp, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2FA1F)
    {
        ScriptClass::Han
    } else {
        ScriptClass::Other
    }
}

#[inline(always)]
fn set_overflow_bit(bits: &mut [u64; OVERFLOW_WORDS], digest: u64) {
    let idx = (digest as usize) & OVERFLOW_BIT_MASK;
    bits[idx >> 6] |= 1u64 << (idx & 63);
}

#[inline(always)]
const fn has_overflow_bit(bits: [u64; OVERFLOW_WORDS], digest: u64) -> bool {
    let idx = (digest as usize) & OVERFLOW_BIT_MASK;
    (bits[idx >> 6] & (1u64 << (idx & 63))) != 0
}

#[inline(always)]
const fn popcount_overflow(bits: [u64; OVERFLOW_WORDS]) -> u16 {
    let mut sum = 0u32;
    let mut i = 0usize;
    while i < OVERFLOW_WORDS {
        sum += bits[i].count_ones();
        i += 1;
    }
    sum as u16
}

#[inline(always)]
const fn bits_and(a: [u64; OVERFLOW_WORDS], b: [u64; OVERFLOW_WORDS]) -> [u64; OVERFLOW_WORDS] {
    let mut out = [0u64; OVERFLOW_WORDS];
    let mut i = 0usize;
    while i < OVERFLOW_WORDS {
        out[i] = a[i] & b[i];
        i += 1;
    }
    out
}

#[inline(always)]
const fn bits_and_not(a: [u64; OVERFLOW_WORDS], b: [u64; OVERFLOW_WORDS]) -> [u64; OVERFLOW_WORDS] {
    let mut out = [0u64; OVERFLOW_WORDS];
    let mut i = 0usize;
    while i < OVERFLOW_WORDS {
        out[i] = a[i] & !b[i];
        i += 1;
    }
    out
}

#[inline(always)]
const fn bits_or(a: [u64; OVERFLOW_WORDS], b: [u64; OVERFLOW_WORDS]) -> [u64; OVERFLOW_WORDS] {
    let mut out = [0u64; OVERFLOW_WORDS];
    let mut i = 0usize;
    while i < OVERFLOW_WORDS {
        out[i] = a[i] | b[i];
        i += 1;
    }
    out
}

#[inline]
fn project_exact_bits<const N: usize>(arr: &[u64; N], len: u8) -> [u64; OVERFLOW_WORDS] {
    let mut bits = [0u64; OVERFLOW_WORDS];
    for &h in arr.iter().take(len as usize) {
        set_overflow_bit(&mut bits, h);
    }
    bits
}

fn insert_sorted_unique<const N: usize>(
    arr: &mut [u64; N],
    len: &mut u8,
    overflow: &mut [u64; OVERFLOW_WORDS],
    val: u64,
) {
    let cur = *len as usize;
    let slice = &arr[..cur];
    match slice.binary_search(&val) {
        Ok(_) => {}
        Err(pos) => {
            if cur < N {
                let mut idx = cur;
                while idx > pos {
                    arr[idx] = arr[idx - 1];
                    idx -= 1;
                }
                arr[pos] = val;
                *len += 1;
            } else if pos < N {
                // Canonically retain the smallest `N` keys and evict the largest key to
                // `overflow` so exact sets and digests stay invariant under mount permutation.
                let evicted = arr[N - 1];
                set_overflow_bit(overflow, evicted);
                let mut idx = N - 1;
                while idx > pos {
                    arr[idx] = arr[idx - 1];
                    idx -= 1;
                }
                arr[pos] = val;
            } else {
                set_overflow_bit(overflow, val);
            }
        }
    }
}

fn emit_bounded_bigrams<const N: usize>(
    seg: &str,
    max_bigrams: usize,
    exact_units: &mut [u64; N],
    exact_len: &mut u8,
    overflow_bits: &mut [u64; OVERFLOW_WORDS],
) {
    let char_count = seg.chars().count();
    if char_count < 3 {
        return;
    }
    let total_pairs = char_count - 1;
    let stride = if total_pairs > max_bigrams {
        total_pairs.div_ceil(max_bigrams)
    } else {
        1
    };
    let mut iter = seg.char_indices();
    let Some((mut prev_start, _)) = iter.next() else {
        return;
    };
    let mut emitted = 0usize;
    for (pair_idx, (cur_start, cur_ch)) in iter.enumerate() {
        let pair_end = cur_start + cur_ch.len_utf8();
        if pair_idx.is_multiple_of(stride) && emitted < max_bigrams {
            let bigram = &seg[prev_start..pair_end];
            let h = fnv1a_64_casefold_unicode(bigram);
            insert_sorted_unique(exact_units, exact_len, overflow_bits, h);
            emitted += 1;
        }
        prev_start = cur_start;
    }
}

#[inline(always)]
fn is_substantive_unit(seg: &str, class: ScriptClass) -> bool {
    match class {
        ScriptClass::Hiragana => seg.chars().count() >= 4,
        ScriptClass::AsciiAlnum => seg.len() >= 4 || seg.bytes().any(|b| !b.is_ascii_lowercase()),
        ScriptClass::Han | ScriptClass::Katakana | ScriptClass::Other => true,
    }
}

fn for_each_script_segment(text: &str, mut f: impl FnMut(&str, ScriptClass)) {
    for span in text.split(is_unit_delimiter) {
        if span.is_empty() {
            continue;
        }
        let mut seg_start = 0usize;
        let mut cur_class: Option<ScriptClass> = None;
        for (byte_idx, ch) in span.char_indices() {
            let next_class = classify_script(ch);
            if let Some(prev_class) = cur_class
                && prev_class != next_class
            {
                f(&span[seg_start..byte_idx], prev_class);
                seg_start = byte_idx;
            }
            cur_class = Some(next_class);
        }
        if let Some(last_class) = cur_class {
            f(&span[seg_start..], last_class);
        }
    }
}

fn hash_normalized_lf(raw: &[u8]) -> (u64, u16) {
    let mut h = FNV_OFFSET_64;
    let mut norm_len = 0u16;
    let mut i = 0usize;
    while i < raw.len() {
        let b = if raw[i] == b'\r' {
            if i + 1 < raw.len() && raw[i + 1] == b'\n' {
                i += 1;
            }
            b'\n'
        } else {
            raw[i]
        };
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME_64);
        norm_len = norm_len.saturating_add(1);
        i += 1;
    }
    (h, norm_len)
}

/// Directionless, raw-byte-free projection of a validated UTF-8 fragment (`&[u8]`).
///
/// Carries zero inherent `Anchor`, `Pull`, or `Deny` label; its behavioral orientation is
/// determined strictly when mounted into a [`MountLaneKind`] slot on [`LaneMountTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UndirectedFragment {
    content_digest64: u64,
    locality_sig: u32,
    byte_len: u16,
    unit_count: u16,
    exact_len: u8,
    exact_units: [u64; FRAGMENT_EXACT_UNIT_CAP],
    overflow_bits: [u64; OVERFLOW_WORDS],
}

impl UndirectedFragment {
    /// Validates raw UTF-8 bytes fail-closed and projects them into a directionless fixed-width
    /// digest and unit-set fingerprint without retaining raw bytes.
    ///
    /// Rejects empty/whitespace-only inputs, inputs exceeding [`MAX_FRAGMENT_BYTES`] (`4,096 B`),
    /// invalid UTF-8, NUL bytes, disallowed ASCII/C1 control characters, zero-width/invisible
    /// format controls, Unicode BiDi override controls, and BOM codepoints. Normalizes CRLF/CR
    /// line endings to LF so Windows and Unix UTF-8 byte streams hash identically.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::InvalidFragmentInput`] on any ingress violation.
    pub fn parse_bytes(raw: &[u8]) -> Result<Self, ShadowSearchError> {
        if raw.is_empty() || raw.len() > MAX_FRAGMENT_BYTES {
            return Err(ShadowSearchError::InvalidFragmentInput);
        }
        for &b in raw {
            if b == 0 || is_ascii_del_or_disallowed_ctrl(b) {
                return Err(ShadowSearchError::InvalidFragmentInput);
            }
        }
        let Ok(text) = core::str::from_utf8(raw) else {
            return Err(ShadowSearchError::InvalidFragmentInput);
        };
        for ch in text.chars() {
            if is_forbidden_control_or_invisible(ch) {
                return Err(ShadowSearchError::InvalidFragmentInput);
            }
        }

        let mut exact_units = [0u64; FRAGMENT_EXACT_UNIT_CAP];
        let mut exact_len = 0u8;
        let mut overflow_bits = [0u64; OVERFLOW_WORDS];
        let mut unit_count = 0u16;

        // Pass 1: check whether the fragment carries substantive content units (Han/Katakana,
        // >=4-char Hiragana, or >=4-char / uppercase-or-digit ASCII). When present, skip short
        // lowercase ASCII / short Hiragana structural glue without any natural-language lexicon;
        // when absent (micro-fragments), retain all segments so `unit_count >= 1`.
        let mut has_substantive = false;
        for_each_script_segment(text, |seg, class| {
            if is_substantive_unit(seg, class) {
                has_substantive = true;
            }
        });

        for_each_script_segment(text, |seg, class| {
            if has_substantive && !is_substantive_unit(seg, class) {
                return;
            }
            unit_count = unit_count.saturating_add(1);
            let h = fnv1a_64_casefold_unicode(seg);
            insert_sorted_unique(&mut exact_units, &mut exact_len, &mut overflow_bits, h);
            match class {
                ScriptClass::Han => emit_bounded_bigrams(
                    seg,
                    MAX_HAN_BIGRAMS_PER_RUN,
                    &mut exact_units,
                    &mut exact_len,
                    &mut overflow_bits,
                ),
                ScriptClass::Katakana if seg.chars().count() >= 5 => emit_bounded_bigrams(
                    seg,
                    MAX_KATAKANA_BIGRAMS_PER_RUN,
                    &mut exact_units,
                    &mut exact_len,
                    &mut overflow_bits,
                ),
                _ => {}
            }
        });
        if unit_count == 0 {
            return Err(ShadowSearchError::InvalidFragmentInput);
        }

        let (content_digest64, byte_len) = hash_normalized_lf(raw);
        let locality_sig = ((content_digest64 >> 32) ^ (content_digest64 & 0xFFFF_FFFF)) as u32;
        Ok(Self {
            content_digest64,
            locality_sig,
            byte_len,
            unit_count,
            exact_len,
            exact_units,
            overflow_bits,
        })
    }

    /// Returns the deterministic 64-bit FNV-1a digest of the validated UTF-8 bytes.
    #[inline(always)]
    #[must_use]
    pub const fn content_digest64(self) -> u64 {
        self.content_digest64
    }

    /// Returns the folded 32-bit locality signature.
    #[inline(always)]
    #[must_use]
    pub const fn locality_sig(self) -> u32 {
        self.locality_sig
    }

    /// Returns the validated source byte length (`1..=4096`).
    #[inline(always)]
    #[must_use]
    pub const fn byte_len(self) -> u16 {
        self.byte_len
    }

    /// Returns the count of parsed non-whitespace units (`>= 1`).
    #[inline(always)]
    #[must_use]
    pub const fn unit_count(self) -> u16 {
        self.unit_count
    }
}

/// Externally mountable directional lanes (`Anchor` / `Pull` / `Deny`).
///
/// The fourth lane ([`EffectiveLaneKind::Mediate`]) is intentionally absent from this enum so it
/// can never be injected externally and is always derived automatically.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MountLaneKind {
    /// Immutable baseline anchor lane (slot `0`).
    Anchor = 0,
    /// Directional pull/intent lane (slot `1`).
    Pull = 1,
    /// Highest-priority hard pruning constraint lane (slot `2`; never softened).
    Deny = 2,
}

/// Complete 4-lane coordinate mapping 1:1 onto `Lv.0` [`Lanes4`] slots `0..=3`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EffectiveLaneKind {
    /// Mounted baseline anchor lane (slot `0`).
    Anchor = 0,
    /// Mounted directional pull lane (slot `1`).
    Pull = 1,
    /// Mounted hard deny constraint lane (slot `2`).
    Deny = 2,
    /// Automatically derived friction mediation lane (slot `3`).
    Mediate = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LaneFeatureSet {
    fragment_count: u8,
    exact_len: u8,
    exact_units: [u64; LANE_EXACT_UNIT_CAP],
    overflow_bits: [u64; OVERFLOW_WORDS],
}

impl LaneFeatureSet {
    const EMPTY: Self = Self {
        fragment_count: 0,
        exact_len: 0,
        exact_units: [0u64; LANE_EXACT_UNIT_CAP],
        overflow_bits: [0u64; OVERFLOW_WORDS],
    };

    fn is_mounted(&self) -> bool {
        self.fragment_count > 0
    }

    fn exact_projected_bits(&self) -> [u64; OVERFLOW_WORDS] {
        project_exact_bits(&self.exact_units, self.exact_len)
    }

    fn all_projected_bits(&self) -> [u64; OVERFLOW_WORDS] {
        bits_or(self.overflow_bits, self.exact_projected_bits())
    }

    fn total_feature_mass(&self) -> u16 {
        let dedup_overflow = bits_and_not(self.overflow_bits, self.exact_projected_bits());
        u16::from(self.exact_len) + popcount_overflow(dedup_overflow)
    }

    fn contains_exact(&self, h: u64) -> bool {
        self.exact_units[..(self.exact_len as usize)]
            .binary_search(&h)
            .is_ok()
    }

    fn contains_exact_or_overflow(&self, h: u64) -> bool {
        self.contains_exact(h) || has_overflow_bit(self.overflow_bits, h)
    }

    /// Commutative, mount-order-independent digest derived strictly from the canonical sorted
    /// feature set and overflow projection (never wiped by `difference()` / `refine_once()`).
    fn canonical_digest64(&self) -> u64 {
        let mut h = FNV_OFFSET_64;
        h = fnv1a_64_bytes(h, &[u8::from(self.is_mounted()), self.exact_len]);
        for &u in self.exact_units.iter().take(self.exact_len as usize) {
            h = fnv1a_64_bytes(h, &u.to_le_bytes());
        }
        let dedup_overflow = bits_and_not(self.overflow_bits, self.exact_projected_bits());
        for word in dedup_overflow {
            h = fnv1a_64_bytes(h, &word.to_le_bytes());
        }
        h
    }

    fn mount(&mut self, frag: UndirectedFragment) -> Result<(), ShadowSearchError> {
        if usize::from(self.fragment_count) >= MAX_MOUNT_FRAGMENTS_PER_LANE {
            return Err(ShadowSearchError::CapacityExceeded);
        }
        self.fragment_count += 1;
        for &h in frag.exact_units.iter().take(frag.exact_len as usize) {
            insert_sorted_unique(
                &mut self.exact_units,
                &mut self.exact_len,
                &mut self.overflow_bits,
                h,
            );
        }
        self.overflow_bits = bits_or(self.overflow_bits, frag.overflow_bits);
        Ok(())
    }

    fn difference(&self, sub: &Self) -> Self {
        let mut out = Self::EMPTY;
        out.fragment_count = self.fragment_count;
        for &h in self.exact_units.iter().take(self.exact_len as usize) {
            if !sub.contains_exact_or_overflow(h) {
                insert_sorted_unique(
                    &mut out.exact_units,
                    &mut out.exact_len,
                    &mut out.overflow_bits,
                    h,
                );
            }
        }
        let sub_all = sub.all_projected_bits();
        let rem_overflow = bits_and_not(self.overflow_bits, sub_all);
        out.overflow_bits = bits_and_not(
            bits_or(out.overflow_bits, rem_overflow),
            out.exact_projected_bits(),
        );
        out
    }

    fn intersection(&self, other: &Self) -> Self {
        let mut out = Self::EMPTY;
        for &h in self.exact_units.iter().take(self.exact_len as usize) {
            if other.contains_exact_or_overflow(h) {
                insert_sorted_unique(
                    &mut out.exact_units,
                    &mut out.exact_len,
                    &mut out.overflow_bits,
                    h,
                );
            }
        }
        let other_all = other.all_projected_bits();
        let ov_hit = bits_and(self.overflow_bits, other_all);
        out.overflow_bits = bits_and_not(
            bits_or(out.overflow_bits, ov_hit),
            out.exact_projected_bits(),
        );
        out
    }

    fn union(&self, other: &Self) -> Self {
        let mut out = *self;
        for &h in other.exact_units.iter().take(other.exact_len as usize) {
            insert_sorted_unique(
                &mut out.exact_units,
                &mut out.exact_len,
                &mut out.overflow_bits,
                h,
            );
        }
        out.overflow_bits = bits_and_not(
            bits_or(out.overflow_bits, other.overflow_bits),
            out.exact_projected_bits(),
        );
        out
    }
}

/// Deterministic output of automatic 4th-lane (`Mediate`) derivation projected onto `Lv.0`
/// [`Lanes4`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MediationVerdict {
    /// Lossless `Lv.0` width-4 lane state `[Anchor, Pull, Deny, Mediate]`.
    pub lanes4: Lanes4,
    /// Active 4-bit lane mask (`bit 0=Anchor, 1=Pull, 2=Deny, 3=Mediate`).
    pub active_mask: u8,
    /// Derived `Lacuna` state of slot 3 (`Mediate`).
    pub mediate_lacuna: Lacuna,
    /// Pure-integer Q0.7 friction ratio (`0..=127`) measuring misalignment against admissible
    /// `Anchor \ Deny`.
    pub friction_q7: u8,
    /// Feature units in `Pull ∩ Deny` pruned by hard constraints.
    pub denied_overlap_units: u16,
    /// Feature units in `(Pull \ Deny) \ (Anchor \ Deny)` drifting outside admissible anchor.
    pub outside_anchor_units: u16,
    /// Feature units remaining in admissible `Pull \ Deny`.
    pub surviving_pull_units: u16,
    /// Mediation recursion step at which this verdict was produced (`0` or `1`).
    pub recursion_depth: u8,
    /// Deterministic folded 32-bit locality signature across mounted lanes.
    pub locality_sig: u32,
}

impl MediationVerdict {
    /// Projects this 3+1 lane mediation verdict into a public [`ObservationSignal`] suitable for
    /// [`crate::PublicShadowTree`] admission and `0x0403` replay.
    ///
    /// Guarantees that any non-zero mediation friction or `Anchor ∩ Deny` partial overlap clears
    /// the default interior deadband (`ExpansionPolicy::DEFAULT.eps_interior_q7`) so hard-deny
    /// friction is never silently absorbed into `Lacuna::Interior`.
    #[inline]
    #[must_use]
    pub const fn to_observation_signal(self, confidence_q7: u8) -> ObservationSignal {
        let conf = if confidence_q7 > Q7_UNIT {
            Q7_UNIT
        } else {
            confidence_q7
        };
        let lanes = self.lanes4.lanes();
        let any_lane_exterior = matches!(lanes[0], Lacuna::Exterior)
            || matches!(lanes[1], Lacuna::Exterior)
            || matches!(lanes[2], Lacuna::Exterior)
            || matches!(lanes[3], Lacuna::Exterior);
        let observed = self.active_mask != 0
            && (!matches!(self.mediate_lacuna, Lacuna::Unobserved) || any_lane_exterior);
        let default_exterior_floor = crate::budget::ExpansionPolicy::DEFAULT.eps_interior_q7 + 1;
        let conflict_q7 = if self.friction_q7 > 0
            || matches!(self.mediate_lacuna, Lacuna::Exterior)
            || any_lane_exterior
        {
            let raised = if self.friction_q7 < default_exterior_floor {
                default_exterior_floor
            } else {
                self.friction_q7
            };
            if raised > Q7_MAX { Q7_MAX } else { raised }
        } else {
            0
        };
        ObservationSignal {
            locality_sig: self.locality_sig,
            pressure_q15: 0,
            conflict_q7,
            deficit_q7: 0,
            confidence_q7: conf,
            observed,
            policy_tag: 0,
            restrict_mask: 0,
            external_fault: matches!(self.mediate_lacuna, Lacuna::Undefined),
            external_score: crate::signal::ExternalScoreSlot::NEUTRAL,
        }
    }
}

/// Three-lane mounting board (`Anchor`, `Pull`, `Deny`) with automatic 4th-lane (`Mediate`)
/// derivation (`0` raw text, `0` OS I/O, `Send + Sync`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneMountTable {
    anchor: LaneFeatureSet,
    pull: LaneFeatureSet,
    deny: LaneFeatureSet,
}

impl LaneMountTable {
    /// Creates an empty mounting board with zero fragments across all three lanes.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            anchor: LaneFeatureSet::EMPTY,
            pull: LaneFeatureSet::EMPTY,
            deny: LaneFeatureSet::EMPTY,
        }
    }

    /// Mounts a validated directionless [`UndirectedFragment`] onto `lane` (`Anchor`, `Pull`, or
    /// `Deny`).
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::CapacityExceeded`] when `lane` already holds
    /// [`MAX_MOUNT_FRAGMENTS_PER_LANE`] (`8`) fragments.
    pub fn mount(
        &mut self,
        lane: MountLaneKind,
        fragment: UndirectedFragment,
    ) -> Result<(), ShadowSearchError> {
        match lane {
            MountLaneKind::Anchor => self.anchor.mount(fragment),
            MountLaneKind::Pull => self.pull.mount(fragment),
            MountLaneKind::Deny => self.deny.mount(fragment),
        }
    }

    /// Returns the number of fragments currently mounted on `lane` (`0..=8`).
    #[inline(always)]
    #[must_use]
    pub const fn mounted_count(&self, lane: MountLaneKind) -> u8 {
        match lane {
            MountLaneKind::Anchor => self.anchor.fragment_count,
            MountLaneKind::Pull => self.pull.fragment_count,
            MountLaneKind::Deny => self.deny.fragment_count,
        }
    }

    /// Automatically derives the 4th lane (`Mediate`) from the colorless intersection/difference
    /// of mounted `Anchor`, `Pull`, and `Deny` sets, projecting all 4 slots into `Lv.0`
    /// [`Lanes4`].
    ///
    /// - Enforces hard recursion cap (`recursion_depth <= 1`).
    /// - Enforces fail-closed [`ShadowSearchError::MediationUnsatisfiable`] when `Deny` leaves
    ///   zero admissible `Pull` or zero admissible `Anchor` features.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::MediationRecursionExceeded`] when `recursion_depth > 1`, or
    /// [`ShadowSearchError::MediationUnsatisfiable`] on hard contradiction.
    pub fn derive_mediation(
        &self,
        recursion_depth: u8,
    ) -> Result<MediationVerdict, ShadowSearchError> {
        if recursion_depth > MAX_MEDIATION_RECURSION {
            return Err(ShadowSearchError::MediationRecursionExceeded);
        }

        let admissible_anchor = self.anchor.difference(&self.deny);
        let anchor_denied_overlap = self.anchor.intersection(&self.deny);
        let surviving_pull = self.pull.difference(&self.deny);
        let pull_denied_overlap = self.pull.intersection(&self.deny);

        if self.anchor.is_mounted() && admissible_anchor.total_feature_mass() == 0 {
            return Err(ShadowSearchError::MediationUnsatisfiable);
        }
        if self.pull.is_mounted() && surviving_pull.total_feature_mass() == 0 {
            return Err(ShadowSearchError::MediationUnsatisfiable);
        }

        let pull_outside_anchor = if self.anchor.is_mounted() {
            surviving_pull.difference(&admissible_anchor)
        } else {
            LaneFeatureSet::EMPTY
        };
        let mediate_friction_set = pull_denied_overlap.union(&pull_outside_anchor);

        let anchor_denied_mass = anchor_denied_overlap.total_feature_mass();
        let denied_overlap_units = pull_denied_overlap.total_feature_mass();
        let outside_anchor_units = pull_outside_anchor.total_feature_mass();
        let surviving_pull_units = surviving_pull.total_feature_mass();
        let mediate_mass = mediate_friction_set.total_feature_mass();

        // Weight direct `Pull ∩ Deny` and `Anchor ∩ Deny` constraint collisions across the upper
        // Q0.7 band while bounding benign cross-domain orthogonality (`outside_anchor_units`) to
        // `<= 32` so orthogonal three-lane synthesis never saturates `friction_q7` at `127`.
        let friction_q7 = if self.pull.is_mounted() {
            let pull_total = self.pull.total_feature_mass();
            if pull_total == 0 {
                if anchor_denied_mass > 0 { 1 } else { 0 }
            } else {
                let deny_ratio =
                    (u32::from(denied_overlap_units) * u32::from(Q7_MAX)) / u32::from(pull_total);
                let outside_ratio = (u32::from(outside_anchor_units) * 32) / u32::from(pull_total);
                let anchor_deny_ratio = if anchor_denied_mass > 0 {
                    let anchor_total = self.anchor.total_feature_mass().max(1);
                    (u32::from(anchor_denied_mass) * 64) / u32::from(anchor_total)
                } else {
                    0
                };
                let clamped = deny_ratio
                    .saturating_add(outside_ratio)
                    .saturating_add(anchor_deny_ratio)
                    .min(u32::from(Q7_MAX));
                // Any non-zero misalignment or Anchor∩Deny overlap reports friction >= 1.
                if (mediate_mass > 0 || anchor_denied_mass > 0) && clamped == 0 {
                    1
                } else {
                    clamped as u8
                }
            }
        } else if anchor_denied_mass > 0 {
            let anchor_total = self.anchor.total_feature_mass().max(1);
            let scaled =
                (u32::from(anchor_denied_mass) * u32::from(Q7_MAX)) / u32::from(anchor_total);
            scaled.clamp(1, u32::from(Q7_MAX)) as u8
        } else {
            0
        };

        let anchor_lacuna = if !self.anchor.is_mounted() {
            Lacuna::Unobserved
        } else if anchor_denied_mass > 0 {
            Lacuna::Exterior
        } else {
            Lacuna::Interior
        };

        let pull_lacuna = if !self.pull.is_mounted() {
            Lacuna::Unobserved
        } else if mediate_mass > 0 {
            Lacuna::Exterior
        } else {
            Lacuna::Interior
        };

        let deny_lacuna = if !self.deny.is_mounted() {
            Lacuna::Unobserved
        } else if anchor_denied_mass > 0 || denied_overlap_units > 0 {
            Lacuna::Exterior
        } else {
            Lacuna::Interior
        };

        let mediate_lacuna = if !self.pull.is_mounted() {
            if anchor_denied_mass > 0 {
                Lacuna::Exterior
            } else {
                Lacuna::Unobserved
            }
        } else if mediate_mass > 0 || anchor_denied_mass > 0 {
            Lacuna::Exterior
        } else if self.anchor.is_mounted() || self.deny.is_mounted() {
            Lacuna::Interior
        } else {
            Lacuna::Unobserved
        };

        let mut active_mask = 0u8;
        if self.anchor.is_mounted() {
            active_mask |= 1u8 << (EffectiveLaneKind::Anchor as u8);
        }
        if self.pull.is_mounted() {
            active_mask |= 1u8 << (EffectiveLaneKind::Pull as u8);
        }
        if self.deny.is_mounted() {
            active_mask |= 1u8 << (EffectiveLaneKind::Deny as u8);
        }
        if mediate_lacuna != Lacuna::Unobserved {
            active_mask |= 1u8 << (EffectiveLaneKind::Mediate as u8);
        }

        let lanes4 = match Lanes4::try_from_lanes(
            [anchor_lacuna, pull_lacuna, deny_lacuna, mediate_lacuna],
            active_mask,
        ) {
            Ok(l) => l,
            Err(_) => return Err(ShadowSearchError::InvalidSignal),
        };

        let mut sig_h = FNV_OFFSET_64;
        sig_h = fnv1a_64_bytes(sig_h, &self.anchor.canonical_digest64().to_le_bytes());
        sig_h = fnv1a_64_bytes(sig_h, &self.pull.canonical_digest64().to_le_bytes());
        sig_h = fnv1a_64_bytes(sig_h, &self.deny.canonical_digest64().to_le_bytes());
        sig_h = fnv1a_64_bytes(sig_h, &[lanes4.raw(), recursion_depth]);
        let locality_sig = ((sig_h >> 32) ^ (sig_h & 0xFFFF_FFFF)) as u32;

        Ok(MediationVerdict {
            lanes4,
            active_mask,
            mediate_lacuna,
            friction_q7,
            denied_overlap_units,
            outside_anchor_units,
            surviving_pull_units,
            recursion_depth,
            locality_sig,
        })
    }

    /// Performs at most one bounded mediation refinement pass (`recursion_depth = 1`), trimming
    /// denied overlap out of `Pull` without ever softening `Deny`.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::MediationUnsatisfiable`] if trimming leaves zero surviving
    /// `Pull` or admissible `Anchor` features.
    pub fn refine_once(&self) -> Result<MediationVerdict, ShadowSearchError> {
        let mut refined = *self;
        refined.pull = self.pull.difference(&self.deny);
        refined.derive_mediation(MAX_MEDIATION_RECURSION)
    }
}

impl Default for LaneMountTable {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<UndirectedFragment>();
    assert_send_sync::<LaneMountTable>();
    assert_send_sync::<MediationVerdict>();
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mount_order_is_commutative_above_64_unit_exact_capacity() {
        let frags: [UndirectedFragment; 4] = core::array::from_fn(|g| {
            let mut s = String::new();
            for i in 0..24usize {
                if i > 0 {
                    s.push(' ');
                }
                s.push_str(&format!("u{g}x{i}"));
            }
            UndirectedFragment::parse_bytes(s.as_bytes()).expect("parse")
        });
        let build = |ord: [usize; 4]| {
            let mut b = LaneMountTable::new();
            for idx in ord {
                b.mount(MountLaneKind::Anchor, frags[idx]).expect("mount");
            }
            let pull = UndirectedFragment::parse_bytes(b"u0x0 u3x23").expect("pull");
            b.mount(MountLaneKind::Pull, pull).expect("mount pull");
            (b, b.derive_mediation(0).expect("mediate"))
        };
        let (b1, v1) = build([0, 1, 2, 3]);
        let (b2, v2) = build([3, 2, 1, 0]);
        let (b3, v3) = build([1, 3, 0, 2]);
        assert_eq!(b1, b2);
        assert_eq!(b1, b3);
        assert_eq!(v1, v2);
        assert_eq!(v1, v3);
    }

    #[test]
    fn friction_dynamic_range_separates_aligned_orthogonal_and_direct_collision() {
        // 1. Disjoint natural-language prose sharing only short lowercase ASCII glue
        //    (`is`, `a`, `in`, `the`, `and`, `of`, `on`) must not fabricate false Deny overlaps
        //    and must stay in the low-to-mid orthogonal synthesis band (< 48).
        let anchor_en = UndirectedFragment::parse_bytes(
            b"Commercial software planning in a cloud workflow and inventory pricing.",
        )
        .expect("anchor en");
        let pull_en = UndirectedFragment::parse_bytes(
            b"Orchard harvest grading is a fresh agricultural produce workflow in farms.",
        )
        .expect("pull en");
        let deny_en = UndirectedFragment::parse_bytes(
            b"Electronics hardware is a smartphone platform in a retail ecosystem.",
        )
        .expect("deny en");
        let mut t_ortho = LaneMountTable::new();
        t_ortho.mount(MountLaneKind::Anchor, anchor_en).expect("a");
        t_ortho.mount(MountLaneKind::Pull, pull_en).expect("p");
        t_ortho.mount(MountLaneKind::Deny, deny_en).expect("d");
        let v_ortho = t_ortho.derive_mediation(0).expect("ortho");
        assert_eq!(v_ortho.denied_overlap_units, 0);
        assert!(v_ortho.friction_q7 > 0 && v_ortho.friction_q7 <= 32);

        // 2. Direct Pull∩Deny heavy collision climbs clearly into the upper friction band (> 64).
        let pull_clash = UndirectedFragment::parse_bytes(
            b"Electronics hardware smartphone platform orchard harvest grading.",
        )
        .expect("pull clash");
        let mut t_clash = LaneMountTable::new();
        t_clash.mount(MountLaneKind::Anchor, anchor_en).expect("a");
        t_clash.mount(MountLaneKind::Pull, pull_clash).expect("p");
        t_clash.mount(MountLaneKind::Deny, deny_en).expect("d");
        let v_clash = t_clash.derive_mediation(0).expect("clash");
        assert!(v_clash.denied_overlap_units >= 4);
        assert!(v_clash.friction_q7 > v_ortho.friction_q7 + 32);
        assert!(v_clash.friction_q7 >= 64);

        // 3. Disjoint Japanese prose sharing only short Hiragana particles produces 0 false Deny
        //    overlap while still detecting genuine Han compound overlap.
        let jp_pull = UndirectedFragment::parse_bytes(
            concat!(
                "\u{679C}\u{6A39}\u{5712}\u{306E}\u{53CE}\u{7A6B}\u{306F}",
                "\u{51B7}\u{8535}\u{8CAF}\u{8535}\u{3067}\u{7BA1}\u{7406}",
                "\u{3055}\u{308C}\u{308B}\u{3002}"
            )
            .as_bytes(),
        )
        .expect("jp pull");
        let jp_deny = UndirectedFragment::parse_bytes(
            concat!(
                "\u{5BB6}\u{96FB}\u{4F01}\u{696D}\u{306E}\u{88FD}\u{54C1}",
                "\u{306F}\u{6A5F}\u{5668}\u{3067}\u{5C55}\u{958B}\u{3055}",
                "\u{308C}\u{308B}\u{3002}"
            )
            .as_bytes(),
        )
        .expect("jp deny");
        let mut t_jp = LaneMountTable::new();
        t_jp.mount(MountLaneKind::Pull, jp_pull).expect("jp p");
        t_jp.mount(MountLaneKind::Deny, jp_deny).expect("jp d");
        let v_jp = t_jp.derive_mediation(0).expect("jp clean");
        assert_eq!(v_jp.denied_overlap_units, 0);
        assert_eq!(v_jp.friction_q7, 0);
    }
}
