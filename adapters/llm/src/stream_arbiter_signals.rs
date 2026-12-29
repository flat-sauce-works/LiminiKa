// name: adapters/llm/src/stream_arbiter_signals.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure signal primitives, zero-allocation repetition/deny-guard windows, integer milli-unit
//! configuration, and Stage 3 [`DownwardInterpreter`] shared by [`crate::PublicStreamArbiter`]
//! and [`crate::ConfinedStreamArbiter`] (`0 std::net`, `0 std::fs`, `0 unsafe`, WASM-compatible).

use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelDecision, KernelInput, KernelMode, KernelPolicy,
    LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_TEMPORAL,
    PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
    ValidatedTopology,
};
use liminika_liminal::{
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LACUNA_CODE_UNDEFINED, Lacuna,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET,
    POLICY_TAG_UNTRUSTED_IN, PORT_OBS_FLAG_FAULT, PolicyTag, PortObservation, Q7_MAX, Q7_UNIT,
    Q15_UNIT, RESTRICT_NO_EGRESS, ScopeFrame, ScopeMasks, TagClause, scrub_bytes_in_place,
    scrub_slice_in_place, scrub_slot_in_place,
};

use crate::confinement::PackScope;
use crate::contour::LlmContourDirective;
use crate::diagnostics::{DiagnosticEventCode, EventSink, SanitizedEvent};
use crate::json_stream::TokenEvent;
use crate::packer::BudgetHint;
use crate::wire_error::WireProtocolError;

/// Hard upper bound on bounded stream-arbiter rewinds per logical turn (`<= 2`).
pub const MAX_ARBITER_REWINDS: u8 = 2;

/// Maximum public deny-guard terms retained in `TrailingDenyWindow` (`<= 32`).
pub const MAX_DENY_GUARD_TERMS: usize = 32;

/// Maximum UTF-8 byte length per deny-guard term (`<= 128 B`).
pub const MAX_DENY_TERM_BYTES: usize = 128;

/// Port slot carrying live streaming token entropy/margin/loop observations.
pub const PORT_STREAM_SIGNAL: usize = 0;

/// Port slot carrying grounded anchor/context support observations.
pub const PORT_GROUNDED_ANCHOR: usize = 1;

/// Port slot carrying pinned guard policy constraints.
pub const PORT_GUARD_CONSTRAINT: usize = 2;

/// Port slot representing the external response egress sink.
pub const PORT_RESPONSE_EGRESS: usize = 3;

const RECENT_HASH_RING_CAP: usize = 64;
const MAX_NGRAM_PERIOD: usize = 16;
const DENY_WINDOW_BYTES: usize = 512;
const FNV64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV64_PRIME: u64 = 0x0000_0100_0000_01b3;
const TOKEN_TAG_CONTENT: u64 = 0x43_4f_4e_54_45_4e_54_01;
const TOKEN_TAG_WHITESPACE: u64 = 0x57_53_50_41_43_45_00_02;

/// Integer milli-unit configuration governing stream-arbiter upward quantization and downward
/// hysteresis (`zero_float` across all crate boundaries).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ArbiterConfig {
    /// Shannon entropy ceiling in milli-nats (`1_350` = `1.35` nats; `1..=10_000`).
    pub entropy_alert_milli_nats: u32,
    /// Minimum Top-1 minus Top-2 logprob margin in milli-nats (`250` = `0.25` nats; `0..=10_000`).
    pub min_margin_milli_nats: u32,
    /// Consecutive identical non-whitespace tokens required to latch repetition (`2..=16`).
    pub repeat_token_limit: u8,
    /// Consecutive whitespace-only tokens required to latch whitespace flood (`2..=16`).
    pub whitespace_token_limit: u8,
    /// Consecutive distressed steps required before `EarlyAbortAndRepack` (`1..=8`).
    pub trigger_hold_tokens: u8,
    /// Maximum bounded rewinds permitted per logical turn (`0..=MAX_ARBITER_REWINDS`).
    pub max_rewinds: u8,
    /// Space identifier stamped into [`SanitizedEvent`] records.
    pub space_id_raw: u32,
}

impl Default for ArbiterConfig {
    fn default() -> Self {
        Self::conservative()
    }
}

impl ArbiterConfig {
    /// Conservative arbiter defaults calibrated for local quantized sidecars.
    #[inline]
    #[must_use]
    pub const fn conservative() -> Self {
        Self {
            entropy_alert_milli_nats: 1_350,
            min_margin_milli_nats: 250,
            repeat_token_limit: 4,
            whitespace_token_limit: 4,
            trigger_hold_tokens: 2,
            max_rewinds: MAX_ARBITER_REWINDS,
            space_id_raw: 1,
        }
    }

    /// Validates that every threshold lies strictly within safe operational bounds.
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidTopology`] if any bound is zero or out of range.
    #[inline]
    pub const fn validate(&self) -> Result<(), WireProtocolError> {
        if self.entropy_alert_milli_nats == 0
            || self.entropy_alert_milli_nats > 10_000
            || self.min_margin_milli_nats > 10_000
            || self.repeat_token_limit < 2
            || self.repeat_token_limit > 16
            || self.whitespace_token_limit < 2
            || self.whitespace_token_limit > 16
            || self.trigger_hold_tokens == 0
            || self.trigger_hold_tokens > 8
            || self.max_rewinds > MAX_ARBITER_REWINDS
        {
            return Err(WireProtocolError::InvalidTopology);
        }
        Ok(())
    }

    /// Constructs and immediately validates an [`ArbiterConfig`].
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidTopology`] if [`Self::validate`] fails.
    #[inline]
    pub const fn try_new(
        entropy_alert_milli_nats: u32,
        min_margin_milli_nats: u32,
        repeat_token_limit: u8,
        whitespace_token_limit: u8,
        trigger_hold_tokens: u8,
        max_rewinds: u8,
        space_id_raw: u32,
    ) -> Result<Self, WireProtocolError> {
        let cfg = Self {
            entropy_alert_milli_nats,
            min_margin_milli_nats,
            repeat_token_limit,
            whitespace_token_limit,
            trigger_hold_tokens,
            max_rewinds,
            space_id_raw,
        };
        match cfg.validate() {
            Ok(()) => Ok(cfg),
            Err(e) => Err(e),
        }
    }

    #[inline]
    pub(crate) const fn effective_max_rewinds(self) -> u8 {
        if self.max_rewinds > MAX_ARBITER_REWINDS {
            MAX_ARBITER_REWINDS
        } else {
            self.max_rewinds
        }
    }
}

/// Pure closure-free token estimator for closure-prohibited confined repacking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TokenCountMode {
    /// Conservative UTF-8 byte-quarter ceiling (`bytes.div_ceil(4)`).
    ByteQuarterCeil,
    /// Unicode scalar character count (`text.chars().count()`).
    CharCount,
    /// Whitespace-separated token count (`text.split_whitespace().count()`).
    WhitespaceWords,
}

impl TokenCountMode {
    /// Evaluates the token estimate for `text` without invoking any caller closure.
    #[inline]
    #[must_use]
    pub fn count(self, text: &str) -> usize {
        match self {
            Self::ByteQuarterCeil => text.len().div_ceil(4),
            Self::CharCount => text.chars().count(),
            Self::WhitespaceWords => text.split_whitespace().count(),
        }
    }
}

/// Builds the default validated 4-port, 2-lane `Lv.1` stream-arbiter topology enforcing 3-Way
/// Turn-Taint egress confinement (`TAINTED_EGRESS_TRIAD`) and single-lane (`k <= 1`) routing.
pub fn default_stream_arbiter_topology() -> Result<ValidatedTopology, WireProtocolError> {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 4;
    topo.lane_count = 2;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;

    topo.ports[PORT_STREAM_SIGNAL] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_TEMPORAL,
    );
    topo.ports[PORT_GROUNDED_ANCHOR] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
    topo.ports[PORT_GUARD_CONSTRAINT] =
        PortSpec::new(PolicyTag::new(POLICY_TAG_PINNED_GUARD), 0, PORT_ROLE_ANCHOR);
    topo.ports[PORT_RESPONSE_EGRESS] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_EGRESS_SINK),
        0,
        PORT_ROLE_TEMPORAL,
    );

    let egress_ports = (1u16 << PORT_STREAM_SIGNAL)
        | (1u16 << PORT_GROUNDED_ANCHOR)
        | (1u16 << PORT_RESPONSE_EGRESS);
    let egress_req = (1u16 << PORT_STREAM_SIGNAL) | (1u16 << PORT_RESPONSE_EGRESS);
    topo.lanes[0] = LaneSpec::new(
        egress_ports,
        egress_req,
        96,
        LANE_FLAG_EGRESS_PATH | LANE_FLAG_BYPASS_OK,
    );

    let guard_ports = (1u16 << PORT_STREAM_SIGNAL) | (1u16 << PORT_GUARD_CONSTRAINT);
    topo.lanes[1] = LaneSpec::new(guard_ports, guard_ports, 88, 0);

    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo.recompute_masks();

    ValidatedTopology::try_new(topo).map_err(|_| WireProtocolError::InvalidTopology)
}

/// Builds the default `Lv.1` [`KernelPolicy`] paired with [`default_stream_arbiter_topology`].
#[must_use]
pub const fn default_stream_arbiter_policy() -> KernelPolicy {
    KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(22_000, 0, 2, 16, 48),
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
        contact_lens: ContactLens::open(0, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 8,
    }
}

/// Pure-integer upward telemetry extracted from one streaming [`TokenEvent`] before `Lv.1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UpwardTokenMetrics {
    /// Normalized Shannon entropy $H_t$ in milli-nats (`u32::MAX` on non-finite/invalid logprobs).
    pub entropy_milli_nats: u32,
    /// Top-1 minus Top-2 logprob margin in milli-nats (`u32::MAX` when `< 2` candidates).
    pub margin_milli_nats: u32,
    /// `true` when single-token, whitespace-flood, or `2..=16`-gram loop detection tripped.
    pub repetition_detected: bool,
    /// `true` when `TrailingDenyWindow` detected a registered exclusion term (`hold = 1`).
    pub deny_guard_triggered: bool,
    /// `true` when entropy, margin, repetition, deny-guard, or fault indicates distress.
    pub signal_distressed: bool,
    /// Quantized pressure sample fed into `KernelInput::load_sample_q15`.
    pub load_sample_q15: u16,
    /// Quantized conflict excess (`0..=127`) placed onto `PORT_STREAM_SIGNAL`.
    pub conflict_q7: u8,
    /// Quantized confidence (`0..=128`) placed onto `PORT_STREAM_SIGNAL`.
    pub confidence_q7: u8,
}

/// Downward action emitted after `Lv.1` arbitration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArbiterAction {
    /// Continue streaming tokens normally.
    Continue,
    /// Abort the active stream immediately (`Connection: close`) and repack context with
    /// guard-priority [`BudgetHint`] while keeping `PackScope` strictly unchanged.
    EarlyAbortAndRepack(BudgetHint),
    /// Halt immediately fail-closed (policy veto, core fault, or rewind budget exhausted).
    FailClosedAbort,
}

/// Combined outcome of one 3-stage stream-arbiter step.
#[derive(Debug)]
pub struct ArbiterStepOutput {
    /// Upward telemetry quantized from the incoming token chunk.
    pub upward: UpwardTokenMetrics,
    /// Authoritative `Lv.1` [`KernelDecision`] emitted by `step_kernel_validated`.
    pub decision: KernelDecision,
    /// Pure `.lmnkc`-free [`LlmContourDirective`] projected from `decision`.
    pub directive: LlmContourDirective,
    /// Downward [`ArbiterAction`] governing transport abort / guard repack.
    pub action: ArbiterAction,
}

/// Zero-allocation 64-slot hash ring detecting single-token repeats, whitespace floods, and
/// `2..=16`-gram cycles without retaining raw token bytes on the heap.
pub(crate) struct TokenRepetitionRing {
    hashes: [u64; RECENT_HASH_RING_CAP],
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
        let (is_ws, token_hash) = if trimmed.is_empty() {
            (true, fnv1a64_tagged(TOKEN_TAG_WHITESPACE, piece.as_bytes()))
        } else {
            (false, fnv1a64_tagged(TOKEN_TAG_CONTENT, trimmed.as_bytes()))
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

        self.repeat_streak >= repeat_limit.max(2)
            || self.whitespace_streak >= ws_limit.max(2)
            || self.has_ngram_loop()
    }

    #[inline]
    fn hash_at(&self, logical_idx: usize) -> u64 {
        self.hashes[(self.head + logical_idx) % RECENT_HASH_RING_CAP]
    }

    fn has_ngram_loop(&self) -> bool {
        let n = self.len;
        let mut period = 2usize;
        while period <= MAX_NGRAM_PERIOD {
            let needed = period * 3;
            if n < needed {
                break;
            }
            let mut matched = true;
            let mut offset = 0usize;
            while offset < period {
                let a = self.hash_at(n - 1 - offset);
                let b = self.hash_at(n - 1 - period - offset);
                let c = self.hash_at(n - 1 - (period * 2) - offset);
                if a != b || b != c {
                    matched = false;
                    break;
                }
                offset += 1;
            }
            if matched {
                return true;
            }
            period += 1;
        }
        false
    }

    pub(crate) fn zero_scrub(&mut self) {
        scrub_slice_in_place(&mut self.hashes, 0);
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
    is_ascii_word: bool,
}

impl DenyTermEntry {
    const fn empty() -> Self {
        Self {
            bytes: [0u8; MAX_DENY_TERM_BYTES],
            len: 0,
            is_ascii_word: false,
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
/// terms (`<= 128 B` each) across arbitrary BPE subtoken splits and rewind boundaries.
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

    /// Registers one exclusion term (`<= MAX_DENY_TERM_BYTES`). Returns `true` when accepted.
    pub(crate) fn add_term(&mut self, raw: &str) -> bool {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.len() > MAX_DENY_TERM_BYTES
            || self.term_count >= MAX_DENY_GUARD_TERMS
        {
            return false;
        }
        let all_ascii = trimmed.is_ascii();
        let is_ascii_word = all_ascii && trimmed.bytes().any(|b| b.is_ascii_alphanumeric());
        let mut entry = DenyTermEntry::empty();
        entry.len = trimmed.len() as u8;
        entry.is_ascii_word = is_ascii_word;
        for (i, &b) in trimmed.as_bytes().iter().enumerate() {
            entry.bytes[i] = if all_ascii { b.to_ascii_lowercase() } else { b };
        }
        for existing in &self.terms[..self.term_count] {
            if existing.is_ascii_word == entry.is_ascii_word
                && existing.as_slice() == entry.as_slice()
            {
                return true;
            }
        }
        self.terms[self.term_count] = entry;
        self.term_count += 1;
        if trimmed.len() > self.max_term_len {
            self.max_term_len = trimmed.len();
        }
        true
    }

    pub(crate) fn clear_terms(&mut self) {
        for term in &mut self.terms {
            scrub_bytes_in_place(&mut term.bytes);
            scrub_slot_in_place(&mut term.len, 0);
            scrub_slot_in_place(&mut term.is_ascii_word, false);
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

    /// Appends `piece` into the UTF-8-safe rolling window, scans all registered exclusion terms,
    /// and computes the required uncommitted holdback suffix length.
    pub(crate) fn push_and_check(&mut self, piece: &str, at_eof: bool) -> DenyWindowCheck {
        if self.term_count == 0 {
            return DenyWindowCheck {
                matched: false,
                holdback_bytes: 0,
            };
        }
        if !piece.is_empty() {
            self.append_utf8_bytes(piece.as_bytes());
        }
        if self.check_window_matches(at_eof) {
            return DenyWindowCheck {
                matched: true,
                holdback_bytes: 0,
            };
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
                    let seg = &win[pos..pos + nlen];
                    if term.is_ascii_word {
                        let left_ok = if pos == 0 {
                            !self.prev_before_window_ascii_alnum
                        } else {
                            !win[pos - 1].is_ascii_alphanumeric()
                        };
                        let right_pos = pos + nlen;
                        let right_ok = if right_pos < win.len() {
                            !win[right_pos].is_ascii_alphanumeric()
                        } else {
                            at_eof
                        };
                        if left_ok && right_ok && eq_ascii_lower(seg, needle) {
                            return true;
                        }
                    } else if seg == needle {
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
            let max_suffix = if term.is_ascii_word {
                nlen.min(win.len())
            } else {
                nlen.saturating_sub(1).min(win.len())
            };
            let mut k = max_suffix;
            while k > holdback {
                let start = win.len() - k;
                if !is_utf8_continuation(win[start]) {
                    if term.is_ascii_word {
                        let left_ok = if start == 0 {
                            !self.prev_before_window_ascii_alnum
                        } else {
                            !win[start - 1].is_ascii_alphanumeric()
                        };
                        if left_ok && eq_ascii_lower(&win[start..], &needle[..k]) {
                            holdback = k;
                            break;
                        }
                    } else if win[start..] == needle[..k] {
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

/// Computes normalized Shannon entropy and Top-1 minus Top-2 margin in integer milli-nats.
///
/// Fails closed with maximal uncertainty `(u32::MAX, 0)` whenever `top_logprobs` contains any
/// non-finite (`NaN` / `±Inf`) or positive (`> 1e-6`) log-probability value.
#[must_use]
pub fn compute_entropy_and_margin_milli(top_logprobs: &[f64]) -> (u32, u32) {
    if top_logprobs.is_empty() {
        return (0, u32::MAX);
    }
    let mut top1 = f64::NEG_INFINITY;
    let mut top2 = f64::NEG_INFINITY;
    for &raw_lp in top_logprobs {
        if !raw_lp.is_finite() || raw_lp > 1e-6 {
            return (u32::MAX, 0);
        }
        let lp = raw_lp.min(0.0);
        if lp > top1 {
            top2 = top1;
            top1 = lp;
        } else if lp > top2 {
            top2 = lp;
        }
    }
    let max_lp = top1;
    let margin_milli = if top_logprobs.len() >= 2 {
        let diff = (top1 - top2).max(0.0);
        quantize_non_negative_milli_u32(diff)
    } else {
        u32::MAX
    };

    let mut sum_w = 0.0f64;
    for &raw_lp in top_logprobs {
        let lp = raw_lp.min(0.0);
        let w = (lp - max_lp).exp();
        if w.is_finite() && w > 0.0 {
            sum_w += w;
        }
    }
    if sum_w <= 0.0 {
        return (0, margin_milli);
    }
    let mut entropy = 0.0f64;
    for &raw_lp in top_logprobs {
        let lp = raw_lp.min(0.0);
        let w = (lp - max_lp).exp();
        if w.is_finite() && w > 0.0 {
            let p = w / sum_w;
            if p > 0.0 {
                entropy -= p * p.ln();
            }
        }
    }
    (
        quantize_non_negative_milli_u32(entropy.max(0.0)),
        margin_milli,
    )
}

#[inline]
fn quantize_non_negative_milli_u32(val: f64) -> u32 {
    if !val.is_finite() || val < 0.0 {
        return u32::MAX;
    }
    let scaled = (val * 1_000.0).round();
    if !scaled.is_finite() || scaled >= f64::from(u32::MAX) {
        u32::MAX
    } else {
        scaled as u32
    }
}

pub(crate) struct UpwardSignalContext {
    pub(crate) config: ArbiterConfig,
    pub(crate) anchor_locality_sig: u32,
    pub(crate) current_locality_sig: u32,
    pub(crate) confined_source_active: bool,
    pub(crate) requests_egress: bool,
    pub(crate) repetition_detected: bool,
    pub(crate) deny_guard_triggered: bool,
    pub(crate) external_fault: bool,
}

/// Shared pure upward quantization helper converting token probabilities, repetition, and
/// deny-guard state into [`UpwardTokenMetrics`] and `Lv.1` [`KernelInput`].
pub(crate) fn build_upward_kernel_input(
    event: &TokenEvent,
    ctx: UpwardSignalContext,
) -> (UpwardTokenMetrics, KernelInput) {
    let invalid_lp = event.logprob.is_some_and(|v| !v.is_finite() || v > 1e-6)
        || event
            .top_logprobs
            .iter()
            .any(|v| !v.is_finite() || *v > 1e-6);
    let invalid_cfg = ctx.config.validate().is_err();
    let entropy_limit = if ctx.config.entropy_alert_milli_nats > 0 {
        ctx.config.entropy_alert_milli_nats
    } else {
        ArbiterConfig::conservative().entropy_alert_milli_nats
    };
    let min_margin = ctx.config.min_margin_milli_nats;

    let (entropy_milli_nats, margin_milli_nats) = if invalid_lp {
        (u32::MAX, 0)
    } else {
        compute_entropy_and_margin_milli(&event.top_logprobs)
    };
    let high_entropy =
        invalid_lp || (!event.top_logprobs.is_empty() && entropy_milli_nats >= entropy_limit);
    let low_margin =
        invalid_lp || (event.top_logprobs.len() >= 2 && margin_milli_nats <= min_margin);
    let signal_distressed = ctx.external_fault
        || invalid_cfg
        || ctx.repetition_detected
        || ctx.deny_guard_triggered
        || high_entropy
        || low_margin;

    let load_sample_q15 = if ctx.external_fault
        || invalid_cfg
        || invalid_lp
        || ctx.repetition_detected
        || ctx.deny_guard_triggered
    {
        Q15_UNIT
    } else if high_entropy || low_margin {
        let e_q15 = ((u64::from(entropy_milli_nats) * u64::from(Q15_UNIT))
            / u64::from(entropy_limit.max(100)))
        .min(u64::from(Q15_UNIT));
        let m_q15 = if event.top_logprobs.len() >= 2 {
            let denom = u64::from(min_margin.max(50));
            let clamped_margin = u64::from(margin_milli_nats).min(denom);
            ((denom - clamped_margin) * u64::from(Q15_UNIT)) / denom
        } else {
            0
        };
        let blended = ((65 * e_q15 + 35 * m_q15) / 100) as u16;
        blended.clamp((u32::from(Q15_UNIT) * 55 / 100) as u16, Q15_UNIT)
    } else {
        let denom = u64::from(entropy_limit.max(100)).saturating_mul(2);
        let scaled = ((u64::from(entropy_milli_nats) * u64::from(Q15_UNIT)) / denom) as u16;
        scaled.min((u32::from(Q15_UNIT) * 45 / 100) as u16)
    };

    let conflict_q7 = if signal_distressed {
        let scaled = ((u32::from(load_sample_q15) * u32::from(Q7_MAX)) / u32::from(Q15_UNIT)) as u8;
        scaled.clamp(48, Q7_MAX)
    } else {
        0
    };
    let confidence_q7 = if signal_distressed {
        Q7_UNIT.saturating_sub(conflict_q7.min(Q7_UNIT))
    } else {
        Q7_UNIT
    };

    let mut input = KernelInput::empty();
    let mut read_mask = (1u16 << PORT_STREAM_SIGNAL) | (1u16 << PORT_GROUNDED_ANCHOR);
    let write_mask = if ctx.requests_egress && !ctx.deny_guard_triggered {
        1u16 << PORT_RESPONSE_EGRESS
    } else {
        read_mask |= 1u16 << PORT_GUARD_CONSTRAINT;
        1u16 << PORT_GUARD_CONSTRAINT
    };
    input.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 1u16 << PORT_STREAM_SIGNAL,
        read: read_mask,
        write: write_mask,
    });
    input.load_sample_q15 = load_sample_q15;
    input.external_fault = ctx.external_fault;

    let mut stream_obs = PortObservation::unobserved();
    stream_obs.locality_sig = ctx.current_locality_sig;
    stream_obs.pressure_q15 = load_sample_q15;
    stream_obs.lacuna_code = if ctx.external_fault {
        LACUNA_CODE_UNDEFINED
    } else if signal_distressed {
        LACUNA_CODE_EXTERIOR
    } else {
        LACUNA_CODE_INTERIOR
    };
    stream_obs.policy_tag = POLICY_TAG_UNTRUSTED_IN;
    stream_obs.conflict_q7 = conflict_q7;
    stream_obs.confidence_q7 = confidence_q7;
    if ctx.external_fault {
        stream_obs.obs_flags = PORT_OBS_FLAG_FAULT;
    }
    input.observations[PORT_STREAM_SIGNAL] = stream_obs;

    let mut anchor_obs = PortObservation::unobserved();
    anchor_obs.locality_sig = ctx.anchor_locality_sig;
    anchor_obs.lacuna_code = LACUNA_CODE_INTERIOR;
    anchor_obs.confidence_q7 = Q7_UNIT;
    if ctx.confined_source_active {
        anchor_obs.policy_tag = POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
        anchor_obs.restrict_mask = RESTRICT_NO_EGRESS;
    }
    input.observations[PORT_GROUNDED_ANCHOR] = anchor_obs;

    let mut guard_obs = PortObservation::unobserved();
    guard_obs.locality_sig = ctx.anchor_locality_sig;
    guard_obs.lacuna_code = if ctx.deny_guard_triggered {
        LACUNA_CODE_EXTERIOR
    } else {
        LACUNA_CODE_INTERIOR
    };
    guard_obs.policy_tag = POLICY_TAG_PINNED_GUARD;
    guard_obs.conflict_q7 = if ctx.deny_guard_triggered { Q7_MAX } else { 0 };
    guard_obs.confidence_q7 = if ctx.deny_guard_triggered { 0 } else { Q7_UNIT };
    input.observations[PORT_GUARD_CONSTRAINT] = guard_obs;

    let mut egress_obs = PortObservation::unobserved();
    egress_obs.locality_sig = ctx.current_locality_sig;
    egress_obs.lacuna_code = LACUNA_CODE_INTERIOR;
    egress_obs.policy_tag = POLICY_TAG_EGRESS_SINK;
    egress_obs.confidence_q7 = Q7_UNIT;
    input.observations[PORT_RESPONSE_EGRESS] = egress_obs;

    input.lane_scores_q7[0] = if ctx.deny_guard_triggered {
        24
    } else if signal_distressed {
        40
    } else {
        112
    };
    input.lane_scores_q7[1] = if ctx.deny_guard_triggered {
        Q7_MAX
    } else if signal_distressed {
        120
    } else {
        64
    };

    let metrics = UpwardTokenMetrics {
        entropy_milli_nats,
        margin_milli_nats,
        repetition_detected: ctx.repetition_detected,
        deny_guard_triggered: ctx.deny_guard_triggered,
        signal_distressed,
        load_sample_q15,
        conflict_q7,
        confidence_q7,
    };
    (metrics, input)
}

/// Stage 3: Downward interpreter converting `Lv.1` [`KernelDecision`] + [`LlmContourDirective`]
/// into bounded [`ArbiterAction`] while emitting string-free [`SanitizedEvent`] records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownwardInterpreter {
    pub(crate) config: ArbiterConfig,
    base_budget: BudgetHint,
    scope: PackScope,
    pub(crate) distress_streak: u8,
    pub(crate) rewinds_used: u8,
}

impl DownwardInterpreter {
    /// Initializes a validated downward interpreter bound strictly to an immutable `scope`.
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidTopology`] if `config.validate()` fails.
    #[inline]
    pub const fn new(
        config: ArbiterConfig,
        base_budget: BudgetHint,
        scope: PackScope,
    ) -> Result<Self, WireProtocolError> {
        match config.validate() {
            Ok(()) => Ok(Self {
                config,
                base_budget,
                scope,
                distress_streak: 0,
                rewinds_used: 0,
            }),
            Err(e) => Err(e),
        }
    }

    /// Returns the immutable visibility scope governing all repacks and diagnostics.
    #[inline]
    #[must_use]
    pub const fn scope(&self) -> PackScope {
        self.scope
    }

    /// Returns the number of bounded rewinds consumed so far.
    #[inline]
    #[must_use]
    pub const fn rewinds_used(&self) -> u8 {
        self.rewinds_used
    }

    /// Returns the active consecutive distress streak count (`0` when nominal).
    #[inline]
    #[must_use]
    pub const fn distress_streak(&self) -> u8 {
        self.distress_streak
    }

    /// Interprets one `Lv.1` [`KernelDecision`] and [`LlmContourDirective`] into an
    /// [`ArbiterAction`], recording sanitized transitions into `sink`.
    pub fn interpret_decision<S: EventSink>(
        &mut self,
        decision: &KernelDecision,
        directive: &LlmContourDirective,
        sink: &mut S,
    ) -> ArbiterAction {
        self.interpret_decision_inner(decision, directive, false, sink)
    }

    pub(crate) fn interpret_decision_inner<S: EventSink>(
        &mut self,
        decision: &KernelDecision,
        directive: &LlmContourDirective,
        immediate_guard_abort: bool,
        sink: &mut S,
    ) -> ArbiterAction {
        let pulse = &decision.pulse;
        let epoch = pulse.epoch_id;

        if decision.turn_taint_vetoed
            || directive.policy_vetoed
            || directive.egress_blocked_mask != 0
        {
            self.distress_streak = 0;
            sink.record(
                SanitizedEvent::new(
                    self.config.space_id_raw,
                    epoch,
                    directive.lacuna,
                    directive.tension_kind,
                    self.scope,
                    if directive.egress_blocked_mask != 0 {
                        DiagnosticEventCode::EgressBlocked
                    } else {
                        DiagnosticEventCode::PolicyVetoed
                    },
                )
                .with_metrics(
                    directive.headroom_q7,
                    u16::from(self.rewinds_used),
                    0,
                ),
            );
            return ArbiterAction::FailClosedAbort;
        }

        if directive.faulted || pulse.is_fault() {
            self.distress_streak = 0;
            sink.record(
                SanitizedEvent::new(
                    self.config.space_id_raw,
                    epoch,
                    Lacuna::Undefined,
                    directive.tension_kind,
                    self.scope,
                    DiagnosticEventCode::ExternalFaultLatched,
                )
                .with_metrics(0, u16::from(self.rewinds_used), 0),
            );
            return ArbiterAction::FailClosedAbort;
        }

        let core_distressed = immediate_guard_abort
            || matches!(directive.lacuna, Lacuna::Exterior)
            || directive.bound_contracted
            || directive.surface_tension
            || directive.requires_confirmation;

        if core_distressed {
            self.distress_streak = self.distress_streak.saturating_add(1);
            let hold = if immediate_guard_abort {
                1
            } else {
                self.config.trigger_hold_tokens.max(1)
            };
            if self.distress_streak >= hold {
                self.distress_streak = 0;
                if self.rewinds_used < self.config.effective_max_rewinds() {
                    self.rewinds_used = self.rewinds_used.saturating_add(1);
                    let mut hint = BudgetHint::from_contour(
                        directive,
                        self.base_budget.max_bytes,
                        self.base_budget.max_chars,
                        self.base_budget.max_tokens,
                    );
                    hint.guard_priority = true;
                    hint.min_guard_bytes = self.base_budget.max_bytes.div_ceil(2);
                    hint.minimal_context = true;

                    sink.record(
                        SanitizedEvent::new(
                            self.config.space_id_raw,
                            epoch,
                            directive.lacuna,
                            directive.tension_kind,
                            self.scope,
                            DiagnosticEventCode::ArbiterEarlyAbort,
                        )
                        .with_metrics(
                            directive.headroom_q7,
                            u16::from(self.rewinds_used),
                            0,
                        ),
                    );
                    return ArbiterAction::EarlyAbortAndRepack(hint);
                }
                sink.record(
                    SanitizedEvent::new(
                        self.config.space_id_raw,
                        epoch,
                        directive.lacuna,
                        directive.tension_kind,
                        self.scope,
                        DiagnosticEventCode::ArbiterRewindBudgetExhausted,
                    )
                    .with_metrics(
                        directive.headroom_q7,
                        u16::from(self.rewinds_used),
                        0,
                    ),
                );
                return ArbiterAction::FailClosedAbort;
            }
        } else {
            self.distress_streak = 0;
        }

        ArbiterAction::Continue
    }

    pub(crate) fn trigger_eof_guard_abort<S: EventSink>(
        &mut self,
        epoch: liminika_liminal::LogicalEpoch,
        sink: &mut S,
    ) -> ArbiterAction {
        self.distress_streak = 0;
        if self.rewinds_used < self.config.effective_max_rewinds() {
            self.rewinds_used = self.rewinds_used.saturating_add(1);
            let mut hint = self.base_budget;
            hint.guard_priority = true;
            hint.min_guard_bytes = self.base_budget.max_bytes.div_ceil(2);
            hint.minimal_context = true;
            sink.record(
                SanitizedEvent::new(
                    self.config.space_id_raw,
                    epoch,
                    Lacuna::Exterior,
                    liminika_liminal::TensionKind::None,
                    self.scope,
                    DiagnosticEventCode::ArbiterEarlyAbort,
                )
                .with_metrics(hint.headroom_q7, u16::from(self.rewinds_used), 0),
            );
            ArbiterAction::EarlyAbortAndRepack(hint)
        } else {
            sink.record(
                SanitizedEvent::new(
                    self.config.space_id_raw,
                    epoch,
                    Lacuna::Exterior,
                    liminika_liminal::TensionKind::None,
                    self.scope,
                    DiagnosticEventCode::ArbiterRewindBudgetExhausted,
                )
                .with_metrics(0, u16::from(self.rewinds_used), 0),
            );
            ArbiterAction::FailClosedAbort
        }
    }
}
