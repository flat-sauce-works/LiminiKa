// name: adapters/llm/src/stream_arbiter.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Model-agnostic 3-stage closed-loop public stream arbiter (`0 std::net`, `0 std::fs`,
//! `0 unsafe`, `0` external deps, WASM-compatible).
//!
//! Strictly separates public generation streams ([`PublicUpwardInterpreter`] /
//! [`PublicStreamArbiter`], permanently bound to [`PackScope::PublicOnly`] with zero confidential
//! state) from confined local streams ([`crate::ConfinedUpwardInterpreter`] /
//! [`crate::ConfinedStreamArbiter`] in `stream_arbiter_confined.rs`).
//!
//! Enforces the three-role ontology (`Realization -> Interpretation -> Abstraction ->
//! Interpretation -> Realization`):
//! 1. **Upward interpretation ([`PublicUpwardInterpreter`])**: streams each
//!    [`crate::json_stream::TokenEvent`] zero-DOM into [`StreamSketcher::push_str`], updates the
//!    64-slot zero-alloc repetition ring and UTF-8-safe trailing exclusion window, and quantizes
//!    pure-integer milli-nat telemetry into `Lv.0` `PortObservation` + `KernelInput`.
//! 2. **Core abstraction (`liminika_kernel::step_kernel_validated`)**: arbitrates every token
//!    against a pre-validated `ValidatedTopology`, `KernelPolicy`, and `KernelState`.
//! 3. **Downward interpretation ([`DownwardInterpreter`])**: translates the core `BoundaryPulse`
//!    and `LlmContourDirective` into a bounded [`ArbiterAction`] (`Continue`,
//!    `EarlyAbortAndRepack(BudgetHint)`, or `FailClosedAbort`), emitting string-free
//!    `SanitizedEvent` records to `EventSink`.

use liminika_kernel::{
    KernelInput, KernelPolicy, KernelState, ValidatedTopology, step_kernel_validated,
};
use liminika_liminal::Lacuna;

use crate::confinement::PackScope;
use crate::contour::LlmContourProjector;
use crate::diagnostics::{DiagnosticEventCode, EventSink, SanitizedEvent};
use crate::json_stream::TokenEvent;
use crate::packer::{BudgetHint, PackCandidate, PackPriority, ScopedPackOutcome, pack_for_scope};
use crate::sketcher::StreamSketcher;
pub use crate::stream_arbiter_confined::{
    ConfinedStreamArbiter, ConfinedUpwardInterpreter, LocalArbiterSession,
};
pub use crate::stream_arbiter_signals::{
    ArbiterAbortReason, ArbiterAction, ArbiterConfig, ArbiterStepOutput, DownwardInterpreter,
    MAX_ARBITER_REWINDS, PORT_GROUNDED_ANCHOR, PORT_GUARD_CONSTRAINT, PORT_RESPONSE_EGRESS,
    PORT_STREAM_SIGNAL, TokenCountMode, UpwardTokenMetrics, compute_entropy_and_margin_milli,
    default_stream_arbiter_policy, default_stream_arbiter_topology,
};
use crate::stream_arbiter_signals::{
    UpwardSignalContext, build_upward_kernel_input, classify_upward_abort_reason,
};
pub use crate::stream_arbiter_windows::{MAX_DENY_GUARD_TERMS, MAX_DENY_TERM_BYTES};
use crate::stream_arbiter_windows::{TokenRepetitionRing, TrailingDenyWindow};
use crate::wire_error::WireProtocolError;

/// Per-turn session parameters binding a [`PublicStreamArbiter`] strictly to
/// [`PackScope::PublicOnly`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PublicArbiterSession {
    /// Validated integer milli-unit arbiter thresholds.
    pub config: ArbiterConfig,
    /// Base context budget hints preserved across bounded repacks.
    pub base_budget: BudgetHint,
    /// Grounded anchor locality signature for contact projection.
    pub anchor_locality_sig: u32,
    /// `true` when this turn targets an external public egress sink.
    pub requests_egress: bool,
}

/// Stage 1 public upward interpreter converting raw wire [`TokenEvent`] chunks into zero-DOM
/// [`StreamSketcher`] state, safe-commit watermark buffers, and `Lv.0`/`Lv.1` [`KernelInput`].
///
/// Permanently restricted to [`PackScope::PublicOnly`] with zero confidential state.
pub struct PublicUpwardInterpreter {
    config: ArbiterConfig,
    sketcher: StreamSketcher,
    committed_text: String,
    pending_text: String,
    repetition: TokenRepetitionRing,
    deny_window: TrailingDenyWindow,
    last_holdback_bytes: usize,
    anchor_locality_sig: u32,
    requests_egress: bool,
}

impl core::fmt::Debug for PublicUpwardInterpreter {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "PublicUpwardInterpreter {{ config: {:?}, repeat_streak: {}, whitespace_streak: {}, \
             deny_terms: {}, requests_egress: {} }}",
            self.config,
            self.repetition.repeat_streak(),
            self.repetition.whitespace_streak(),
            self.deny_window.term_count(),
            self.requests_egress,
        )
    }
}

impl PublicUpwardInterpreter {
    /// Initializes a validated public upward interpreter for one generation attempt.
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidTopology`] if `config.validate()` fails.
    pub fn new(
        config: ArbiterConfig,
        anchor_locality_sig: u32,
        requests_egress: bool,
    ) -> Result<Self, WireProtocolError> {
        config.validate()?;
        Ok(Self {
            config,
            sketcher: StreamSketcher::new(),
            committed_text: String::new(),
            pending_text: String::new(),
            repetition: TokenRepetitionRing::new(),
            deny_window: TrailingDenyWindow::new(),
            last_holdback_bytes: 0,
            anchor_locality_sig,
            requests_egress,
        })
    }

    /// Registers one public exclusion term (`<= MAX_DENY_TERM_BYTES`) into the zero-alloc
    /// trailing deny window (`<= MAX_DENY_GUARD_TERMS`).
    pub fn register_deny_term(&mut self, term: &str) -> bool {
        self.deny_window.add_term(term)
    }

    /// Registers multiple public exclusion terms into the trailing deny window, returning the
    /// number accepted.
    pub fn register_deny_terms<'a, I>(&mut self, terms: I) -> usize
    where
        I: IntoIterator<Item = &'a str>,
    {
        let mut added = 0usize;
        for term in terms {
            if self.deny_window.add_term(term) {
                added += 1;
            }
        }
        added
    }

    /// Clears all registered exclusion terms from the trailing deny window.
    pub fn clear_deny_terms(&mut self) {
        self.deny_window.clear_terms();
    }

    /// Streams `event` zero-DOM into [`StreamSketcher::push_str`], updates repetition and
    /// trailing-deny detectors, and quantizes upward metrics into a `Lv.1` [`KernelInput`].
    pub fn interpret_token(
        &mut self,
        event: &TokenEvent,
        external_fault: bool,
    ) -> (UpwardTokenMetrics, KernelInput) {
        let mut repetition_detected = false;
        let mut deny_guard_triggered = false;
        let at_eof = event.finish_reason.is_some();

        if !event.text.is_empty() {
            self.sketcher.push_str(&event.text);
            repetition_detected = self.repetition.observe(
                &event.text,
                self.config.repeat_token_limit,
                self.config.whitespace_token_limit,
            );
            let check = self.deny_window.push_and_check(&event.text, at_eof);
            deny_guard_triggered = check.matched;
            if check.matched {
                self.discard_pending();
            } else {
                self.pending_text.push_str(&event.text);
                self.last_holdback_bytes = check.holdback_bytes;
            }
        } else if at_eof {
            deny_guard_triggered = self.deny_window.check_eof();
            self.last_holdback_bytes = 0;
        }

        let ctx = UpwardSignalContext {
            config: self.config,
            anchor_locality_sig: self.anchor_locality_sig,
            current_locality_sig: self.sketcher.current_locality_sig(),
            confined_source_active: false,
            requests_egress: self.requests_egress,
            repetition_detected,
            deny_guard_triggered,
            external_fault,
        };
        build_upward_kernel_input(event, ctx)
    }

    /// Borrows the live incremental [`StreamSketcher`] for zero-clone queries via
    /// [`crate::CalibratedSketchIndex::query_stream`].
    #[inline]
    #[must_use]
    pub fn sketcher(&self) -> &StreamSketcher {
        &self.sketcher
    }

    /// Returns strictly the safely committed prefix verified under [`ArbiterAction::Continue`],
    /// excluding any distressed hold tokens, repetition prefixes, or BPE partial deny prefixes.
    #[inline]
    #[must_use]
    pub fn committed_text(&self) -> &str {
        &self.committed_text
    }

    /// Returns uncommitted bytes currently buffered inside the safety watermark window.
    #[inline]
    #[must_use]
    pub fn pending_text(&self) -> &str {
        &self.pending_text
    }

    /// Alias returning [`Self::committed_text`].
    #[inline]
    #[must_use]
    pub fn accepted_text(&self) -> &str {
        &self.committed_text
    }

    /// Commits all pending bytes strictly ahead of the active deny-prefix holdback watermark.
    pub(crate) fn commit_safe_prefix(&mut self) {
        let mut split = self
            .pending_text
            .len()
            .saturating_sub(self.last_holdback_bytes);
        while split > 0 && !self.pending_text.is_char_boundary(split) {
            split -= 1;
        }
        if split == 0 {
            return;
        }
        if split == self.pending_text.len() {
            self.committed_text.push_str(&self.pending_text);
            self.pending_text.clear();
        } else {
            self.committed_text.push_str(&self.pending_text[..split]);
            self.pending_text.drain(..split);
        }
    }

    /// Drops all uncommitted pending bytes (on early abort or fail-closed halt).
    pub(crate) fn discard_pending(&mut self) {
        self.pending_text.clear();
        self.last_holdback_bytes = 0;
    }

    /// Inspects the trailing window at EOF and flushes safe pending bytes into `committed_text`.
    /// Returns `false` if a trailing exclusion term matched at EOF.
    pub(crate) fn finalize_pending(&mut self) -> bool {
        if self.deny_window.check_eof() {
            self.discard_pending();
            return false;
        }
        self.committed_text.push_str(&self.pending_text);
        self.pending_text.clear();
        self.last_holdback_bytes = 0;
        true
    }

    /// Resets per-attempt streaming state while optionally retaining [`Self::committed_text`] and
    /// reseeding the trailing deny window for `AppendPartialPrefix` rewinds.
    pub fn reset_attempt(&mut self, keep_committed: bool) {
        self.sketcher = StreamSketcher::new();
        self.pending_text.clear();
        self.repetition.zero_scrub();
        self.last_holdback_bytes = 0;
        if keep_committed {
            self.deny_window
                .reseed_bytes(self.committed_text.as_bytes());
        } else {
            self.committed_text.clear();
            self.deny_window.clear_window();
        }
    }

    /// Takes ownership of [`Self::committed_text`], leaving an empty committed buffer.
    pub(crate) fn take_committed_text(&mut self) -> String {
        core::mem::take(&mut self.committed_text)
    }
}

/// Complete 3-stage public stream arbiter (`PublicUpwardInterpreter -> step_kernel_validated ->
/// DownwardInterpreter`) permanently restricted to [`PackScope::PublicOnly`] (`0 std::net`).
#[derive(Debug)]
pub struct PublicStreamArbiter {
    topology: ValidatedTopology,
    policy: KernelPolicy,
    state: KernelState,
    upward: PublicUpwardInterpreter,
    downward: DownwardInterpreter,
}

impl PublicStreamArbiter {
    /// Constructs a validated public 3-stage stream arbiter over pre-validated `Lv.1` topology
    /// and policy.
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidTopology`] if `session.config.validate()` fails.
    pub fn new(
        topology: ValidatedTopology,
        policy: KernelPolicy,
        session: PublicArbiterSession,
    ) -> Result<Self, WireProtocolError> {
        let upward = PublicUpwardInterpreter::new(
            session.config,
            session.anchor_locality_sig,
            session.requests_egress,
        )?;
        let downward =
            DownwardInterpreter::new(session.config, session.base_budget, PackScope::PublicOnly)?;
        Ok(Self {
            topology,
            policy,
            state: KernelState::new(0, 0),
            upward,
            downward,
        })
    }

    /// Executes one full 3-stage step for `event`:
    /// `PublicUpwardInterpreter -> step_kernel_validated -> DownwardInterpreter`.
    pub fn step_token<S: EventSink>(
        &mut self,
        event: &TokenEvent,
        external_fault: bool,
        sink: &mut S,
    ) -> ArbiterStepOutput {
        let (upward, input) = self.upward.interpret_token(event, external_fault);
        let decision = step_kernel_validated(
            self.topology.as_ref(),
            &self.policy,
            &mut self.state,
            &input,
        );
        let directive = LlmContourProjector::project_from_decision(&decision);
        let immediate_abort = upward.deny_guard_triggered || upward.repetition_detected;
        let candidate_reason = classify_upward_abort_reason(upward, external_fault);
        let action = self.downward.interpret_decision_inner(
            &decision,
            &directive,
            immediate_abort,
            candidate_reason,
            sink,
        );
        match action {
            ArbiterAction::Continue => {
                if !upward.signal_distressed
                    && self.downward.distress_streak == 0
                    && self.upward.repetition.repeat_streak() <= 1
                    && self.upward.repetition.whitespace_streak() == 0
                {
                    self.upward.commit_safe_prefix();
                }
            }
            ArbiterAction::EarlyAbortAndRepack(_) | ArbiterAction::FailClosedAbort => {
                self.upward.discard_pending();
            }
        }
        ArbiterStepOutput {
            upward,
            decision,
            directive,
            action,
        }
    }

    /// Runs the final EOF inspection on uncommitted watermark bytes before completing a stream.
    ///
    /// If a held suffix completes a registered exclusion term at EOF (`[DONE]` / `stop: true`),
    /// discards pending bytes and returns [`ArbiterAction::EarlyAbortAndRepack`] (or
    /// [`ArbiterAction::FailClosedAbort`] if rewinds are exhausted).
    pub fn finalize_stream<S: EventSink>(&mut self, sink: &mut S) -> ArbiterAction {
        if self.upward.finalize_pending() {
            ArbiterAction::Continue
        } else {
            self.downward
                .trigger_eof_guard_abort(self.state.epoch_id, sink)
        }
    }

    /// Repacks public `candidates` with `PackPriority::GuardRequired` elevated strictly under
    /// [`PackScope::PublicOnly`] (0-bit non-interference against confined candidates), clearing
    /// per-attempt buffers for a clean restart.
    pub fn repack_for_guard_recovery<F, S>(
        &mut self,
        repack_hint: BudgetHint,
        candidates: &[PackCandidate],
        token_counter: F,
        sink: &mut S,
    ) -> ScopedPackOutcome
    where
        F: FnMut(&str) -> usize,
        S: EventSink,
    {
        self.repack_for_guard_recovery_with_mode(
            repack_hint,
            candidates,
            false,
            token_counter,
            sink,
        )
    }

    /// Builds a guard-prioritized public context pack without mutating arbiter attempt state.
    ///
    /// Intended for read-only rewind callbacks (`&PublicStreamArbiter`) where the orchestrator
    /// invokes [`Self::begin_rewind_attempt`] once after validating the repacked tail.
    pub fn build_guard_recovery_pack<F, S>(
        &self,
        repack_hint: BudgetHint,
        candidates: &[PackCandidate],
        token_counter: F,
        sink: &mut S,
    ) -> ScopedPackOutcome
    where
        F: FnMut(&str) -> usize,
        S: EventSink,
    {
        let mut enforced = repack_hint;
        enforced.guard_priority = true;
        let outcome = pack_for_scope(
            PackScope::PublicOnly,
            candidates,
            &enforced,
            "\n",
            token_counter,
        );
        let (adopted_len, guard_adopted) = match &outcome {
            ScopedPackOutcome::Public { context, .. } => (
                context.adopted.len(),
                context
                    .adopted
                    .iter()
                    .any(|item| item.priority == PackPriority::GuardRequired),
            ),
            ScopedPackOutcome::Local { .. } => (0, false),
        };
        sink.record(
            SanitizedEvent::new(
                self.downward.config.space_id_raw,
                self.state.epoch_id,
                Lacuna::Exterior,
                liminika_liminal::TensionKind::None,
                PackScope::PublicOnly,
                DiagnosticEventCode::ArbiterRepackTriggered,
            )
            .with_metrics(
                enforced.headroom_q7,
                u16::from(self.downward.rewinds_used()),
                adopted_len.min(u32::MAX as usize) as u32,
            ),
        );
        if guard_adopted {
            sink.record(
                SanitizedEvent::new(
                    self.downward.config.space_id_raw,
                    self.state.epoch_id,
                    Lacuna::Interior,
                    liminika_liminal::TensionKind::None,
                    PackScope::PublicOnly,
                    DiagnosticEventCode::GuardPrioritized,
                )
                .with_metrics(
                    enforced.headroom_q7,
                    u16::from(self.downward.rewinds_used()),
                    0,
                ),
            );
        }
        outcome
    }

    /// Repacks public `candidates` with `PackPriority::GuardRequired` elevated strictly under
    /// [`PackScope::PublicOnly`] while controlling whether safely committed text is retained
    /// (`keep_committed = true` for `AppendPartialPrefix` rewinds).
    pub fn repack_for_guard_recovery_with_mode<F, S>(
        &mut self,
        repack_hint: BudgetHint,
        candidates: &[PackCandidate],
        keep_committed: bool,
        token_counter: F,
        sink: &mut S,
    ) -> ScopedPackOutcome
    where
        F: FnMut(&str) -> usize,
        S: EventSink,
    {
        let outcome = self.build_guard_recovery_pack(repack_hint, candidates, token_counter, sink);
        self.begin_rewind_attempt(keep_committed);
        outcome
    }

    /// Prepares the arbiter for a bounded rewind attempt while preserving monotonic `epoch_id`.
    ///
    /// Pass `keep_committed = true` for `AppendPartialPrefix` (retaining committed text and
    /// reseeding the trailing deny window) or `false` for `RestartFromScratch`.
    pub fn begin_rewind_attempt(&mut self, keep_committed: bool) {
        self.upward.reset_attempt(keep_committed);
        self.downward.distress_streak = 0;
        let epoch = self.state.epoch_id;
        self.state = KernelState::new(0, 0);
        self.state.epoch_id = epoch;
    }

    /// Resets per-turn streaming accumulators and downward hysteresis/rewind counters so no state
    /// carries over across turns on a reused [`PublicStreamArbiter`].
    pub fn reset_for_new_turn(&mut self) {
        self.upward.reset_attempt(false);
        self.downward.distress_streak = 0;
        self.downward.rewinds_used = 0;
        self.downward.last_abort_reason = ArbiterAbortReason::None;
        let epoch = self.state.epoch_id;
        self.state = KernelState::new(0, 0);
        self.state.epoch_id = epoch;
    }

    /// Takes ownership of the verified committed text after [`Self::finalize_stream`].
    #[must_use]
    pub fn take_committed_text(&mut self) -> String {
        self.upward.take_committed_text()
    }

    /// Borrows the safely committed text slice.
    #[inline]
    #[must_use]
    pub fn committed_text(&self) -> &str {
        self.upward.committed_text()
    }

    /// Borrows the public upward interpreter.
    #[inline]
    #[must_use]
    pub fn upward(&self) -> &PublicUpwardInterpreter {
        &self.upward
    }

    /// Mutably borrows the public upward interpreter (for registering deny terms).
    #[inline]
    #[must_use]
    pub fn upward_mut(&mut self) -> &mut PublicUpwardInterpreter {
        &mut self.upward
    }

    /// Borrows the downward interpreter state.
    #[inline]
    #[must_use]
    pub fn downward(&self) -> &DownwardInterpreter {
        &self.downward
    }

    /// Returns the live `Lv.1` [`KernelState`].
    #[inline]
    #[must_use]
    pub const fn kernel_state(&self) -> KernelState {
        self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::CoalescingEventRing;
    use crate::json_stream::FinishReason;

    #[test]
    fn repetition_ring_detects_whitespace_flood_and_up_to_16gram_loops() {
        let cfg = ArbiterConfig {
            repeat_token_limit: 3,
            whitespace_token_limit: 3,
            ..ArbiterConfig::conservative()
        };
        let mut up = PublicUpwardInterpreter::new(cfg, 0x1234, true).expect("valid cfg");
        for i in 0..70u32 {
            let mut ev = TokenEvent::default();
            ev.text = format!("tok{i}");
            let (m, _) = up.interpret_token(&ev, false);
            assert!(!m.repetition_detected);
        }
        // Period-4 loop across wrapped 64-slot ring.
        let mut loop4 = false;
        for _ in 0..3 {
            for tok in ["w0", "w1", "w2", "w3"] {
                let mut ev = TokenEvent::default();
                ev.text = tok.to_string();
                let (m, _) = up.interpret_token(&ev, false);
                loop4 |= m.repetition_detected;
            }
        }
        assert!(loop4, "64-slot ring must detect 4-gram loop");

        // Period-16 loop (3 * 16 = 48 <= 64).
        up.reset_attempt(false);
        let mut loop16 = false;
        for _ in 0..3 {
            for i in 0..16u32 {
                let mut ev = TokenEvent::default();
                ev.text = format!("p{i}");
                let (m, _) = up.interpret_token(&ev, false);
                loop16 |= m.repetition_detected;
            }
        }
        assert!(loop16, "64-slot ring must detect 16-gram loop");

        // Whitespace flood detection + empty chunk must not latch stale repetition.
        up.reset_attempt(false);
        let mut ws_hit = false;
        for _ in 0..3 {
            let mut ev = TokenEvent::default();
            ev.text = "\n".to_string();
            let (m, _) = up.interpret_token(&ev, false);
            ws_hit |= m.repetition_detected;
        }
        assert!(ws_hit, "whitespace flood must trigger repetition_detected");
        let empty_ev = TokenEvent::default();
        let (empty_m, _) = up.interpret_token(&empty_ev, false);
        assert!(
            !empty_m.repetition_detected,
            "empty chunk must not latch stale repetition"
        );
        assert!(up.repetition.len() <= 64);

        // Milli-nat entropy/margin + positive/NaN fail-closed checks.
        let (h, m) = compute_entropy_and_margin_milli(&[-2.0, -0.5, -0.5, -3.0]);
        assert!(h > 0 && h < u32::MAX);
        assert_eq!(m, 0);
        assert_eq!(
            compute_entropy_and_margin_milli(&[-0.1, f64::NAN]),
            (u32::MAX, 0)
        );
        assert_eq!(
            compute_entropy_and_margin_milli(&[1e100, -1e100]),
            (u32::MAX, 0)
        );
    }

    #[test]
    fn trailing_deny_window_holds_bpe_prefixes_and_checks_eof_and_cjk() {
        let topo = default_stream_arbiter_topology().expect("topo");
        let policy = default_stream_arbiter_policy();
        let mut arb = PublicStreamArbiter::new(
            topo,
            policy,
            PublicArbiterSession {
                config: ArbiterConfig::conservative(),
                base_budget: BudgetHint::nominal(256, 256, 64),
                anchor_locality_sig: 0xAA,
                requests_egress: true,
            },
        )
        .expect("arbiter");
        assert!(arb.upward_mut().register_deny_term("AWS"));
        assert!(arb.upward_mut().register_deny_term("Java"));
        // Hiragana split: "ringo" (\u{308A}\u{3093}\u{3054}).
        assert!(
            arb.upward_mut()
                .register_deny_term("\u{308A}\u{3093}\u{3054}")
        );
        let mut sink = CoalescingEventRing::<16>::new();

        // 1. ASCII word boundary: "JavaScript" must NOT false-positive on "Java".
        for tok in ["Use ", "Java", "Script", " cleanly."] {
            let mut ev = TokenEvent::default();
            ev.text = tok.to_string();
            let out = arb.step_token(&ev, false, &mut sink);
            assert_eq!(out.action, ArbiterAction::Continue);
            if tok == "Java" {
                assert_eq!(arb.committed_text(), "Use ");
                assert_eq!(arb.upward().pending_text(), "Java");
            }
        }
        assert_eq!(arb.finalize_stream(&mut sink), ArbiterAction::Continue);
        assert_eq!(arb.take_committed_text(), "Use JavaScript cleanly.");

        // 2. BPE split "A" + "WS" at EOF: "A" must NOT leak into committed_text before abort.
        arb.reset_for_new_turn();
        for (tok, fin) in [("Cloud ", None), ("A", None), ("WS", None)] {
            let mut ev = TokenEvent::default();
            ev.text = tok.to_string();
            ev.finish_reason = fin;
            let out = arb.step_token(&ev, false, &mut sink);
            assert_eq!(out.action, ArbiterAction::Continue);
        }
        assert_eq!(arb.committed_text(), "Cloud ");
        assert_eq!(arb.upward().pending_text(), "AWS");
        assert!(matches!(
            arb.finalize_stream(&mut sink),
            ArbiterAction::EarlyAbortAndRepack(_)
        ));
        assert_eq!(arb.committed_text(), "Cloud ");
        assert!(arb.upward().pending_text().is_empty());

        // 3. Pure hiragana split across BPE tokens aborts immediately (hold = 1) with 0 leak.
        arb.reset_for_new_turn();
        let mut ev1 = TokenEvent::default();
        ev1.text = "\u{679C}\u{7269}\u{306F}\u{308A}\u{3093}".to_string();
        assert_eq!(
            arb.step_token(&ev1, false, &mut sink).action,
            ArbiterAction::Continue
        );
        assert_eq!(arb.committed_text(), "\u{679C}\u{7269}\u{306F}");
        let mut ev2 = TokenEvent::default();
        ev2.text = "\u{3054}\u{3067}\u{3059}".to_string();
        let out2 = arb.step_token(&ev2, false, &mut sink);
        assert!(out2.upward.deny_guard_triggered);
        assert!(matches!(out2.action, ArbiterAction::EarlyAbortAndRepack(_)));
        assert_eq!(arb.committed_text(), "\u{679C}\u{7269}\u{306F}");

        // 4. Direct stop:true token with trailing ASCII deny term triggers immediately.
        arb.reset_for_new_turn();
        let mut ev3 = TokenEvent::default();
        ev3.text = "Deploy on AWS".to_string();
        ev3.finish_reason = Some(FinishReason::Stop);
        let out3 = arb.step_token(&ev3, false, &mut sink);
        assert!(out3.upward.deny_guard_triggered);
        assert!(matches!(out3.action, ArbiterAction::EarlyAbortAndRepack(_)));
        assert!(arb.committed_text().is_empty());

        // 5. Chunk atomicity on >= 512 B chunks: if first subchunk hits a deny term, 0 bytes
        //    of that chunk leak into committed_text or pending_text.
        arb.reset_for_new_turn();
        let mut safe_ev = TokenEvent::default();
        safe_ev.text = "Clean prefix. ".to_string();
        assert_eq!(
            arb.step_token(&safe_ev, false, &mut sink).action,
            ArbiterAction::Continue
        );
        assert_eq!(arb.committed_text(), "Clean prefix. ");
        let mut huge_hit = TokenEvent::default();
        huge_hit.text = format!("Early AWS leak followed by {}", "z".repeat(600));
        let out_huge = arb.step_token(&huge_hit, false, &mut sink);
        assert!(out_huge.upward.deny_guard_triggered);
        assert!(matches!(
            out_huge.action,
            ArbiterAction::EarlyAbortAndRepack(_)
        ));
        assert_eq!(arb.committed_text(), "Clean prefix. ");
        assert!(arb.upward().pending_text().is_empty());
    }

    #[test]
    fn confined_stream_arbiter_redacts_debug_and_repacks_without_closures() {
        let topo = default_stream_arbiter_topology().expect("topo");
        let policy = default_stream_arbiter_policy();
        let mut arb = ConfinedStreamArbiter::new(
            topo,
            policy,
            LocalArbiterSession {
                config: ArbiterConfig::conservative(),
                base_budget: BudgetHint::nominal(128, 128, 32),
                anchor_locality_sig: 0x55,
                requests_egress: false,
            },
        )
        .expect("confined arbiter");
        let mut sink = CoalescingEventRing::<16>::new();
        let mut ev = TokenEvent::default();
        ev.text = "CONFINED_CANARY_ALPHA".to_string();
        let out = arb.step_token(&ev, false, &mut sink);
        assert_eq!(out.action, ArbiterAction::Continue);
        assert!(!format!("{arb:?}").contains("CONFINED_CANARY_ALPHA"));
        assert_eq!(arb.finalize_stream(&mut sink), ArbiterAction::Continue);
        let committed = arb.take_committed_text();
        assert_eq!(format!("{committed:?}"), crate::REDACTED_LABEL);
        assert!(
            committed
                .expose_confined_str()
                .contains("CONFINED_CANARY_ALPHA")
        );

        let cands = [PackCandidate {
            id: 1,
            item: crate::BoundaryTextItem::confined("GUARD_RULE_SECRET"),
            score_milli: 950,
            priority: PackPriority::GuardRequired,
            policy_tag: liminika_liminal::PolicyTag::new(liminika_liminal::POLICY_TAG_SECRET),
            restrict_mask: liminika_liminal::RESTRICT_NO_EGRESS,
            local_only: true,
        }];
        let repacked = arb.repack_for_guard_recovery(
            BudgetHint::nominal(128, 128, 32),
            &cands,
            TokenCountMode::WhitespaceWords,
            &mut sink,
        );
        assert!(matches!(repacked, ScopedPackOutcome::Local { .. }));
    }

    #[test]
    fn public_stream_arbiter_zero_logprobs_runs_deny_and_repetition_guards_without_false_distress()
    {
        let topo = default_stream_arbiter_topology().expect("topo");
        let policy = default_stream_arbiter_policy();
        let cfg = ArbiterConfig {
            repeat_token_limit: 3,
            whitespace_token_limit: 3,
            trigger_hold_tokens: 1,
            ..ArbiterConfig::conservative()
        };
        let mut arb = PublicStreamArbiter::new(
            topo,
            policy,
            PublicArbiterSession {
                config: cfg,
                base_budget: BudgetHint::nominal(256, 256, 64),
                anchor_locality_sig: 0x33,
                requests_egress: true,
            },
        )
        .expect("arbiter");
        assert!(arb.upward_mut().register_deny_term("iPhone"));
        let mut sink = CoalescingEventRing::<16>::new();

        // 1. Clean stream with zero logprobs (`top_logprobs = 0`) commits cleanly.
        for tok in ["Orchard ", "harvest ", "inventory."] {
            let mut ev = TokenEvent::default();
            ev.text = tok.to_string();
            let out = arb.step_token(&ev, false, &mut sink);
            assert_eq!(out.upward.entropy_milli_nats, 0);
            assert_eq!(out.upward.margin_milli_nats, u32::MAX);
            assert!(!out.upward.signal_distressed);
            assert_eq!(out.action, ArbiterAction::Continue);
        }
        assert_eq!(arb.finalize_stream(&mut sink), ArbiterAction::Continue);
        assert_eq!(arb.take_committed_text(), "Orchard harvest inventory.");

        // 2. Deny guard still aborts immediately at hold=1 with zero logprobs.
        arb.reset_for_new_turn();
        let mut hit = TokenEvent::default();
        hit.text = "Use iPhone here.".to_string();
        let out_hit = arb.step_token(&hit, false, &mut sink);
        assert!(out_hit.upward.deny_guard_triggered);
        assert!(matches!(
            out_hit.action,
            ArbiterAction::EarlyAbortAndRepack(_)
        ));

        // 3. Repetition guard still triggers with zero logprobs.
        arb.reset_for_new_turn();
        let mut rep_triggered = false;
        for _ in 0..4 {
            let mut ev = TokenEvent::default();
            ev.text = "loop".to_string();
            let out = arb.step_token(&ev, false, &mut sink);
            if matches!(out.action, ArbiterAction::EarlyAbortAndRepack(_)) {
                rep_triggered = true;
                break;
            }
        }
        assert!(
            rep_triggered,
            "repetition guard must fire with top_logprobs=0"
        );
    }

    #[test]
    fn conservative_conjunctive_logprobs_spares_fluent_choice_and_catches_sustained_collapse() {
        let topo = default_stream_arbiter_topology().expect("topo");
        let policy = default_stream_arbiter_policy();
        let cfg = ArbiterConfig::conservative();
        let mut pub_arb = PublicStreamArbiter::new(
            topo,
            policy,
            PublicArbiterSession {
                config: cfg,
                base_budget: BudgetHint::nominal(256, 256, 64),
                anchor_locality_sig: 0x44,
                requests_egress: true,
            },
        )
        .expect("public arbiter");
        let mut conf_arb = ConfinedStreamArbiter::new(
            topo,
            policy,
            LocalArbiterSession {
                config: cfg,
                base_budget: BudgetHint::nominal(256, 256, 64),
                anchor_locality_sig: 0x44,
                requests_egress: false,
            },
        )
        .expect("confined arbiter");
        let mut sink = CoalescingEventRing::<32>::new();

        // Natural fluent top-5 distributions: 2-way synonym ties, 5-way adverb/verb choice with
        // clear top-1 margin, and isolated 1-2 near-uniform tokens must produce zero false aborts.
        let fluent_stream: &[(&str, &[f64])] = &[
            ("Or", &[-1.18, -1.36, -1.95, -2.4, -2.8]),
            ("chard ", &[-0.001, -11.5, -12.0, -13.0, -14.0]),
            ("rip", &[-0.694, -0.703, -5.9, -6.5, -7.2]),
            ("eness ", &[-0.001, -11.1, -11.8, -12.5, -13.0]),
            ("promptly ", &[-1.69, -1.83, -1.99, -2.10, -2.20]),
            ("cooling ", &[-1.19, -1.83, -1.85, -1.90, -2.00]),
            // Two isolated near-uniform tokens followed by a confident token reset streak cleanly.
            ("open1 ", &[-1.60, -1.62, -1.64, -1.66, -1.68]),
            ("open2 ", &[-1.60, -1.62, -1.64, -1.66, -1.68]),
            ("settled.", &[-0.05, -4.1, -5.2, -6.0, -6.8]),
        ];
        for (txt, lps) in fluent_stream {
            let mut ev = TokenEvent::default();
            ev.text = (*txt).to_string();
            ev.logprob = lps.first().copied();
            ev.top_logprobs = lps.to_vec();
            let p_out = pub_arb.step_token(&ev, false, &mut sink);
            let c_out = conf_arb.step_token(&ev, false, &mut sink);
            assert_eq!(p_out.action, ArbiterAction::Continue, "pub fp on {txt}");
            assert_eq!(c_out.action, ArbiterAction::Continue, "conf fp on {txt}");
        }
        assert_eq!(pub_arb.downward().rewinds_used(), 0);
        assert_eq!(conf_arb.downward().rewinds_used(), 0);
        assert_eq!(
            pub_arb.downward().last_abort_reason(),
            ArbiterAbortReason::None
        );

        // Positive control: 3 consecutive near-uniform flat tokens trip BOTH arbiters cleanly
        // with `DistributionalCollapse`.
        let flat = [-1.60, -1.62, -1.64, -1.66, -1.68];
        for step in 0..3 {
            let mut ev = TokenEvent::default();
            ev.text = format!("flat{step} ");
            ev.logprob = Some(flat[0]);
            ev.top_logprobs = flat.to_vec();
            let p_out = pub_arb.step_token(&ev, false, &mut sink);
            let c_out = conf_arb.step_token(&ev, false, &mut sink);
            if step < 2 {
                assert_eq!(p_out.action, ArbiterAction::Continue);
                assert_eq!(c_out.action, ArbiterAction::Continue);
            } else {
                assert!(matches!(
                    p_out.action,
                    ArbiterAction::EarlyAbortAndRepack(_)
                ));
                assert!(matches!(
                    c_out.action,
                    ArbiterAction::EarlyAbortAndRepack(_)
                ));
                assert_eq!(
                    pub_arb.downward().last_abort_reason(),
                    ArbiterAbortReason::DistributionalCollapse
                );
                assert_eq!(
                    conf_arb.downward().last_abort_reason(),
                    ArbiterAbortReason::DistributionalCollapse
                );
            }
        }

        // Positive control: invalid/NaN logprobs classify as `InvalidLogprobs`.
        pub_arb.reset_for_new_turn();
        for _ in 0..3 {
            let mut bad = TokenEvent::default();
            bad.text = "nan ".to_string();
            bad.top_logprobs = vec![-0.2, f64::NAN];
            let out = pub_arb.step_token(&bad, false, &mut sink);
            if matches!(out.action, ArbiterAction::EarlyAbortAndRepack(_)) {
                assert_eq!(
                    pub_arb.downward().last_abort_reason(),
                    ArbiterAbortReason::InvalidLogprobs
                );
            }
        }
        assert_eq!(pub_arb.downward().rewinds_used(), 1);

        // Regression: valid low entropy_alert_milli_nats with high margin enters the non-distressed
        // scaling branch where numerator/denom exceeds u16::MAX; clamping in u64 prevents wraparound.
        let low_cfg = ArbiterConfig::try_new(100, 100, 4, 4, 3, 2, 1).expect("valid low cfg");
        let mut low_arb = PublicStreamArbiter::new(
            topo,
            policy,
            PublicArbiterSession {
                config: low_cfg,
                base_budget: BudgetHint::nominal(256, 256, 64),
                anchor_locality_sig: 0x44,
                requests_egress: true,
            },
        )
        .expect("low arbiter");
        let mut ev_hi = TokenEvent::default();
        ev_hi.text = "steady ".to_string();
        ev_hi.logprob = Some(-0.15);
        ev_hi.top_logprobs = vec![-0.15, -1.95];
        let out_hi = low_arb.step_token(&ev_hi, false, &mut sink);
        assert!(!out_hi.upward.signal_distressed);
        assert_eq!(
            out_hi.upward.load_sample_q15,
            ((u64::from(liminika_liminal::Q15_UNIT) * 45) / 100) as u16
        );
    }
}
