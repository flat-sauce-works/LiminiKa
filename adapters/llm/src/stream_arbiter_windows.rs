// name: adapters/llm/src/stream_arbiter_windows.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-allocation streaming repetition and trailing exclusion-guard windows shared by
//! [`crate::PublicStreamArbiter`] and [`crate::ConfinedStreamArbiter`] (`0 std::net`, `0 std::fs`,
//! `0 unsafe`, `0` float, WASM-compatible).

use liminika_liminal::{scrub_bytes_in_place, scrub_slice_in_place, scrub_slot_in_place};

/// Maximum public deny-guard terms retained in `TrailingDenyWindow` (`<= 32`).
pub const MAX_DENY_GUARD_TERMS: usize = 32;

/// Maximum UTF-8 byte length per deny-guard term (`<= 128 B`).
pub const MAX_DENY_TERM_BYTES: usize = 128;

const RECENT_HASH_RING_CAP: usize = 64;
const MAX_NGRAM_PERIOD: usize = 16;
const DENY_WINDOW_BYTES: usize = 512;
const DENY_SUBCHUNK_MAX_BYTES: usize = DENY_WINDOW_BYTES / 2;
const FNV64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV64_PRIME: u64 = 0x0000_0100_0000_01b3;
const TOKEN_TAG_CONTENT: u64 = 0x43_4f_4e_54_45_4e_54_01;
const TOKEN_TAG_WHITESPACE: u64 = 0x57_53_50_41_43_45_00_02;

/// Zero-allocation 64-slot hash ring detecting single-token repeats, whitespace floods, and
/// non-uniform `2..=16`-gram cycles without retaining raw token bytes on the heap.
pub(crate) struct TokenRepetitionRing {
    hashes: [u64; RECENT_HASH_RING_CAP],
    substantive: [bool; RECENT_HASH_RING_CAP],
    head: usize,
    len: usize,
    repeat_streak: u8,
    whitespace_streak: u8,
}

impl TokenRepetitionRing {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            hashes: [0u64; RECENT_HASH_RING_CAP],
            substantive: [false; RECENT_HASH_RING_CAP],
            head: 0,
            len: 0,
            repeat_streak: 0,
            whitespace_streak: 0,
        }
    }

    #[inline]
    pub(crate) const fn repeat_streak(&self) -> u8 {
        self.repeat_streak
    }

    #[inline]
    pub(crate) const fn whitespace_streak(&self) -> u8 {
        self.whitespace_streak
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    /// Feeds `piece` into the 64-slot hash ring and returns `true` iff a repetition loop or
    /// whitespace flood is currently active. Empty metadata chunks never latch stale repetition.
    pub(crate) fn observe(&mut self, piece: &str, repeat_limit: u8, ws_limit: u8) -> bool {
        if piece.is_empty() {
            return false;
        }
        let trimmed = piece.trim();
        let (is_ws, token_hash, is_substantive) = if trimmed.is_empty() {
            (
                true,
                fnv1a64_tagged(TOKEN_TAG_WHITESPACE, piece.as_bytes()),
                false,
            )
        } else {
            (
                false,
                fnv1a64_tagged(TOKEN_TAG_CONTENT, trimmed.as_bytes()),
                trimmed.chars().any(char::is_alphanumeric),
            )
        };

        if is_ws {
            self.whitespace_streak = self.whitespace_streak.saturating_add(1);
            self.repeat_streak = 0;
        } else {
            self.whitespace_streak = 0;
            if self.len > 0 && self.hash_at(self.len - 1) == token_hash {
                self.repeat_streak = self.repeat_streak.saturating_add(1);
            } else {
                self.repeat_streak = 1;
            }
        }

        let slot = if self.len < RECENT_HASH_RING_CAP {
            let s = (self.head + self.len) % RECENT_HASH_RING_CAP;
            self.len += 1;
            s
        } else {
            let s = self.head;
            self.head = (self.head + 1) % RECENT_HASH_RING_CAP;
            s
        };
        self.hashes[slot] = token_hash;
        self.substantive[slot] = is_substantive;

        self.repeat_streak >= repeat_limit.max(2)
            || self.whitespace_streak >= ws_limit.max(2)
            || self.has_ngram_loop()
    }

    #[inline]
    fn hash_at(&self, logical_idx: usize) -> u64 {
        self.hashes[(self.head + logical_idx) % RECENT_HASH_RING_CAP]
    }

    #[inline]
    fn substantive_at(&self, logical_idx: usize) -> bool {
        self.substantive[(self.head + logical_idx) % RECENT_HASH_RING_CAP]
    }

    /// Detects non-uniform `2..=16`-gram repetition cycles while excluding:
    /// - Uniform single-token runs (governed solely by `repeat_token_limit` /
    ///   `whitespace_token_limit`), and
    /// - Pure structural punctuation/whitespace alternations at `period == 2` (e.g., Markdown
    ///   bullets `["\n", "-"]` or table separators `["|", "---"]`).
    fn has_ngram_loop(&self) -> bool {
        let n = self.len;
        let mut period = 2usize;
        while period <= MAX_NGRAM_PERIOD {
            let cycles = if period == 2 { 4usize } else { 3usize };
            let needed = period * cycles;
            if n < needed {
                period += 1;
                continue;
            }
            let mut matched = true;
            let mut has_distinct = false;
            let mut has_substantive = false;
            let anchor_hash = self.hash_at(n - 1);
            let mut offset = 0usize;
            while offset < period {
                let first = self.hash_at(n - 1 - offset);
                if first != anchor_hash {
                    has_distinct = true;
                }
                if self.substantive_at(n - 1 - offset) {
                    has_substantive = true;
                }
                let mut cycle = 1usize;
                while cycle < cycles {
                    if self.hash_at(n - 1 - (cycle * period) - offset) != first {
                        matched = false;
                        break;
                    }
                    cycle += 1;
                }
                if !matched {
                    break;
                }
                offset += 1;
            }
            if matched && has_distinct && has_substantive {
                return true;
            }
            period += 1;
        }
        false
    }

    pub(crate) fn zero_scrub(&mut self) {
        scrub_slice_in_place(&mut self.hashes, 0);
        scrub_slice_in_place(&mut self.substantive, false);
        scrub_slot_in_place(&mut self.head, 0);
        scrub_slot_in_place(&mut self.len, 0);
        scrub_slot_in_place(&mut self.repeat_streak, 0);
        scrub_slot_in_place(&mut self.whitespace_streak, 0);
    }
}

impl Drop for TokenRepetitionRing {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

#[derive(Clone, Copy)]
struct DenyTermEntry {
    bytes: [u8; MAX_DENY_TERM_BYTES],
    len: u8,
    left_ascii_alnum: bool,
    right_ascii_alnum: bool,
}

impl DenyTermEntry {
    const fn empty() -> Self {
        Self {
            bytes: [0u8; MAX_DENY_TERM_BYTES],
            len: 0,
            left_ascii_alnum: false,
            right_ascii_alnum: false,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }
}

/// Evaluation result returned by [`TrailingDenyWindow::push_and_check`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DenyWindowCheck {
    /// `true` when any registered exclusion term matched in the current trailing window.
    pub(crate) matched: bool,
    /// Maximum UTF-8 suffix byte length that may still complete a registered exclusion term and
    /// must therefore remain uncommitted in `pending_text`.
    pub(crate) holdback_bytes: usize,
}

/// Zero-allocation UTF-8-safe rolling trailing window guarding up to `32` registered exclusion
/// terms (`<= 128 B` each) across arbitrary chunk sizes, BPE subtoken splits, and rewind
/// boundaries.
pub(crate) struct TrailingDenyWindow {
    terms: [DenyTermEntry; MAX_DENY_GUARD_TERMS],
    term_count: usize,
    max_term_len: usize,
    window: [u8; DENY_WINDOW_BYTES],
    window_len: usize,
    prev_before_window_ascii_alnum: bool,
}

impl TrailingDenyWindow {
    pub(crate) const fn new() -> Self {
        Self {
            terms: [DenyTermEntry::empty(); MAX_DENY_GUARD_TERMS],
            term_count: 0,
            max_term_len: 0,
            window: [0u8; DENY_WINDOW_BYTES],
            window_len: 0,
            prev_before_window_ascii_alnum: false,
        }
    }

    #[inline]
    pub(crate) const fn term_count(&self) -> usize {
        self.term_count
    }

    /// Registers one exclusion term (`<= MAX_DENY_TERM_BYTES`). Returns `true` when accepted or
    /// already present (deduplicating before enforcing the `MAX_DENY_GUARD_TERMS` ceiling).
    ///
    /// ASCII bytes are unconditionally lowercased (UTF-8-preserving, including mixed non-ASCII +
    /// ASCII terms), and ASCII word-boundary guards are applied per-edge strictly where the
    /// term begins or ends on an ASCII alphanumeric byte.
    pub(crate) fn add_term(&mut self, raw: &str) -> bool {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.len() > MAX_DENY_TERM_BYTES {
            return false;
        }
        let raw_bytes = trimmed.as_bytes();
        let mut entry = DenyTermEntry::empty();
        entry.len = raw_bytes.len() as u8;
        entry.left_ascii_alnum = raw_bytes[0].is_ascii_alphanumeric();
        entry.right_ascii_alnum = raw_bytes[raw_bytes.len() - 1].is_ascii_alphanumeric();
        for (i, &b) in raw_bytes.iter().enumerate() {
            entry.bytes[i] = b.to_ascii_lowercase();
        }
        for existing in &self.terms[..self.term_count] {
            if existing.as_slice() == entry.as_slice() {
                return true;
            }
        }
        if self.term_count >= MAX_DENY_GUARD_TERMS {
            return false;
        }
        self.terms[self.term_count] = entry;
        self.term_count += 1;
        if raw_bytes.len() > self.max_term_len {
            self.max_term_len = raw_bytes.len();
        }
        true
    }

    pub(crate) fn clear_terms(&mut self) {
        for term in &mut self.terms {
            scrub_bytes_in_place(&mut term.bytes);
            scrub_slot_in_place(&mut term.len, 0);
            scrub_slot_in_place(&mut term.left_ascii_alnum, false);
            scrub_slot_in_place(&mut term.right_ascii_alnum, false);
        }
        scrub_slot_in_place(&mut self.term_count, 0);
        scrub_slot_in_place(&mut self.max_term_len, 0);
    }

    pub(crate) fn clear_window(&mut self) {
        scrub_bytes_in_place(&mut self.window);
        scrub_slot_in_place(&mut self.window_len, 0);
        scrub_slot_in_place(&mut self.prev_before_window_ascii_alnum, false);
    }

    /// Reseeds the rolling window with a UTF-8 tail (used across `AppendPartialPrefix` rewinds).
    pub(crate) fn reseed_bytes(&mut self, tail: &[u8]) {
        self.clear_window();
        if tail.is_empty() {
            return;
        }
        let keep_cap = DENY_WINDOW_BYTES / 2;
        let mut start = tail.len().saturating_sub(keep_cap);
        while start < tail.len() && is_utf8_continuation(tail[start]) {
            start += 1;
        }
        if start > 0 {
            self.prev_before_window_ascii_alnum = tail[start - 1].is_ascii_alphanumeric();
        }
        let slice = &tail[start..];
        let copy_len = slice.len().min(DENY_WINDOW_BYTES);
        self.window[..copy_len].copy_from_slice(&slice[..copy_len]);
        self.window_len = copy_len;
    }

    /// Streams `piece` through the UTF-8-safe rolling window in `<= 256 B` UTF-8-aligned
    /// subchunks, scanning every boundary and returning immediately on the first exclusion match
    /// (zero heap allocation, `O(N)`).
    pub(crate) fn push_and_check(&mut self, piece: &str, at_eof: bool) -> DenyWindowCheck {
        if self.term_count == 0 {
            return DenyWindowCheck {
                matched: false,
                holdback_bytes: 0,
            };
        }
        if piece.is_empty() {
            if self.check_window_matches(at_eof) {
                return DenyWindowCheck {
                    matched: true,
                    holdback_bytes: 0,
                };
            }
            return DenyWindowCheck {
                matched: false,
                holdback_bytes: if at_eof {
                    0
                } else {
                    self.compute_holdback_bytes()
                },
            };
        }

        let mut offset = 0usize;
        while offset < piece.len() {
            let mut next = (offset + DENY_SUBCHUNK_MAX_BYTES).min(piece.len());
            while next > offset && !piece.is_char_boundary(next) {
                next -= 1;
            }
            if next == offset {
                next = piece.len();
            }
            let is_last = next == piece.len();
            self.append_utf8_bytes(&piece.as_bytes()[offset..next]);
            if self.check_window_matches(is_last && at_eof) {
                return DenyWindowCheck {
                    matched: true,
                    holdback_bytes: 0,
                };
            }
            offset = next;
        }

        DenyWindowCheck {
            matched: false,
            holdback_bytes: if at_eof {
                0
            } else {
                self.compute_holdback_bytes()
            },
        }
    }

    /// Runs a final boundary-closed check at stream EOF / `[DONE]` / `stop: true`.
    #[must_use]
    pub(crate) fn check_eof(&self) -> bool {
        self.term_count > 0 && self.check_window_matches(true)
    }

    fn append_utf8_bytes(&mut self, src: &[u8]) {
        if src.len() >= DENY_WINDOW_BYTES {
            let mut start = src.len() - DENY_WINDOW_BYTES;
            while start < src.len() && is_utf8_continuation(src[start]) {
                start += 1;
            }
            self.prev_before_window_ascii_alnum =
                start > 0 && src[start - 1].is_ascii_alphanumeric();
            let slice = &src[start..];
            self.window[..slice.len()].copy_from_slice(slice);
            self.window_len = slice.len();
            return;
        }
        if self.window_len + src.len() > DENY_WINDOW_BYTES {
            let preserve_target = (self.max_term_len.saturating_add(16))
                .min(DENY_WINDOW_BYTES.saturating_sub(src.len()));
            let mut drop_len = self.window_len.saturating_sub(preserve_target);
            while drop_len < self.window_len && is_utf8_continuation(self.window[drop_len]) {
                drop_len += 1;
            }
            if drop_len > 0 {
                self.prev_before_window_ascii_alnum =
                    self.window[drop_len - 1].is_ascii_alphanumeric();
                let remain = self.window_len - drop_len;
                self.window.copy_within(drop_len..self.window_len, 0);
                self.window_len = remain;
            }
        }
        let end = self.window_len + src.len();
        self.window[self.window_len..end].copy_from_slice(src);
        self.window_len = end;
    }

    fn check_window_matches(&self, at_eof: bool) -> bool {
        let win = &self.window[..self.window_len];
        for term in &self.terms[..self.term_count] {
            let needle = term.as_slice();
            let nlen = needle.len();
            if nlen == 0 || nlen > win.len() {
                continue;
            }
            let last_start = win.len() - nlen;
            let mut pos = 0usize;
            while pos <= last_start {
                if !is_utf8_continuation(win[pos]) {
                    let left_ok = !term.left_ascii_alnum
                        || if pos == 0 {
                            !self.prev_before_window_ascii_alnum
                        } else {
                            !win[pos - 1].is_ascii_alphanumeric()
                        };
                    let right_pos = pos + nlen;
                    let right_ok = !term.right_ascii_alnum
                        || if right_pos < win.len() {
                            !win[right_pos].is_ascii_alphanumeric()
                        } else {
                            at_eof
                        };
                    if left_ok && right_ok && eq_ascii_lower(&win[pos..right_pos], needle) {
                        return true;
                    }
                }
                pos += 1;
            }
        }
        false
    }

    fn compute_holdback_bytes(&self) -> usize {
        let win = &self.window[..self.window_len];
        let mut holdback = 0usize;
        for term in &self.terms[..self.term_count] {
            let needle = term.as_slice();
            let nlen = needle.len();
            if nlen == 0 || win.is_empty() {
                continue;
            }
            let max_suffix = if term.right_ascii_alnum {
                nlen.min(win.len())
            } else {
                nlen.saturating_sub(1).min(win.len())
            };
            let mut k = max_suffix;
            while k > holdback {
                let start = win.len() - k;
                if !is_utf8_continuation(win[start]) {
                    let left_ok = !term.left_ascii_alnum
                        || if start == 0 {
                            !self.prev_before_window_ascii_alnum
                        } else {
                            !win[start - 1].is_ascii_alphanumeric()
                        };
                    if left_ok && eq_ascii_lower(&win[start..], &needle[..k]) {
                        holdback = k;
                        break;
                    }
                }
                k -= 1;
            }
        }
        holdback
    }

    pub(crate) fn zero_scrub(&mut self) {
        self.clear_terms();
        self.clear_window();
    }
}

impl Drop for TrailingDenyWindow {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

#[inline]
const fn is_utf8_continuation(b: u8) -> bool {
    (b & 0b1100_0000) == 0b1000_0000
}

#[inline]
fn eq_ascii_lower(raw: &[u8], lower_needle: &[u8]) -> bool {
    if raw.len() != lower_needle.len() {
        return false;
    }
    let mut i = 0usize;
    while i < raw.len() {
        if raw[i].to_ascii_lowercase() != lower_needle[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[inline]
fn fnv1a64_tagged(tag: u64, bytes: &[u8]) -> u64 {
    let mut h = FNV64_OFFSET ^ tag;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV64_PRIME);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deny_window_scans_large_chunks_across_boundaries_dedups_at_cap_and_folds_mixed_case() {
        // 1. >= 512 B chunk spanning prior window boundary + earlier-in-chunk hit.
        let mut win = TrailingDenyWindow::new();
        assert!(win.add_term("FORBIDDEN_TOKEN"));
        let first = win.push_and_check("safe prefix FORBID", false);
        assert!(!first.matched);
        assert!(first.holdback_bytes >= 6);
        let huge_tail = format!("DEN_TOKEN {}", "x".repeat(600));
        let second = win.push_and_check(&huge_tail, false);
        assert!(
            second.matched,
            "term crossing prior window into >= 512 B chunk must match"
        );

        win.clear_window();
        let huge_early = format!("intro FORBIDDEN_TOKEN {}", "y".repeat(600));
        assert!(
            win.push_and_check(&huge_early, false).matched,
            "term appearing early inside a >= 512 B chunk must match"
        );

        // Multi-byte UTF-8 >= 512 B chunk without char-boundary panic.
        win.clear_window();
        let jp_pad = "\u{3042}".repeat(200); // 600 B
        let huge_utf8 = format!("{jp_pad}FORBIDDEN_TOKEN{jp_pad}");
        assert!(win.push_and_check(&huge_utf8, false).matched);

        // 2. Deduplication runs BEFORE 32-term cap check.
        let mut full = TrailingDenyWindow::new();
        for i in 0..MAX_DENY_GUARD_TERMS {
            assert!(full.add_term(&format!("term_{i:02}")));
        }
        assert_eq!(full.term_count(), MAX_DENY_GUARD_TERMS);
        assert!(
            full.add_term("TERM_00"),
            "re-registering existing term at 32-term cap must return true"
        );
        assert!(
            !full.add_term("brand_new_33rd"),
            "distinct 33rd term must be rejected at cap"
        );

        // 3. Mixed non-ASCII + ASCII case folding and per-edge ASCII word boundary.
        let mut mixed = TrailingDenyWindow::new();
        assert!(mixed.add_term("AWS\u{30AF}\u{30E9}\u{30A6}\u{30C9}"));
        assert!(mixed.add_term("\u{30AF}\u{30E9}\u{30A6}\u{30C9}AWS"));
        assert!(
            mixed
                .push_and_check("aws\u{30AF}\u{30E9}\u{30A6}\u{30C9}", false)
                .matched
        );
        mixed.clear_window();
        assert!(
            !mixed
                .push_and_check("myAWS\u{30AF}\u{30E9}\u{30A6}\u{30C9}", false)
                .matched,
            "left ASCII word boundary must block embedded prefix"
        );
        mixed.clear_window();
        assert!(
            mixed
                .push_and_check("\u{65B0}Aws\u{30AF}\u{30E9}\u{30A6}\u{30C9}\u{3067}", false)
                .matched,
            "CJK char on left of ASCII start is a valid boundary"
        );
        mixed.clear_window();
        assert!(
            !mixed
                .push_and_check("\u{30AF}\u{30E9}\u{30A6}\u{30C9}aws2", true)
                .matched,
            "right ASCII word boundary must block trailing alnum"
        );
        mixed.clear_window();
        assert!(
            mixed
                .push_and_check("\u{30AF}\u{30E9}\u{30A6}\u{30C9}aws\u{3067}\u{3059}", false)
                .matched
        );
    }

    #[test]
    fn repetition_ring_excludes_uniform_runs_and_markdown_punctuation_from_ngram_loop() {
        // 1. Uniform single-token run must obey repeat_token_limit = 8 (never early-fire at 6).
        let mut ring = TokenRepetitionRing::new();
        for i in 0..7 {
            assert!(
                !ring.observe("echo", 8, 8),
                "uniform single-token run fired prematurely at step {}",
                i + 1
            );
        }
        assert!(
            ring.observe("echo", 8, 8),
            "uniform single-token run must fire at repeat_token_limit=8"
        );

        // 2. Uniform whitespace run must obey whitespace_token_limit = 8.
        ring.zero_scrub();
        for i in 0..7 {
            assert!(
                !ring.observe("\n", 8, 8),
                "uniform whitespace run fired prematurely at step {}",
                i + 1
            );
        }
        assert!(ring.observe("\n", 8, 8));

        // 3. Markdown bullets & table separators must NOT false-positive at period == 2.
        ring.zero_scrub();
        for _ in 0..6 {
            assert!(!ring.observe("\n", 4, 4));
            assert!(!ring.observe("-", 4, 4));
        }
        ring.zero_scrub();
        for _ in 0..8 {
            assert!(!ring.observe("|", 4, 4));
            assert!(!ring.observe("---", 4, 4));
        }

        // 4. Genuine substantive 2-token loop MUST trigger at 4 cycles (8 tokens).
        ring.zero_scrub();
        let mut tripped = false;
        for _ in 0..4 {
            tripped |= ring.observe("alpha", 4, 4);
            tripped |= ring.observe("beta", 4, 4);
        }
        assert!(tripped, "real 2-token substantive loop must trigger");
    }
}
