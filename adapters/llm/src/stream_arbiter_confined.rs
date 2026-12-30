// name: adapters/llm/src/stream_arbiter_confined.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strictly confined 3-stage stream arbiter (`ConfinedUpwardInterpreter` and
//! `ConfinedStreamArbiter`) with zero raw `&str` accessors, zero caller-closure repacking,
//! redacted [`core::fmt::Debug`], and full-capacity `Drop` scrubbing (`0 std::net`, `0 std::fs`,
//! `0 unsafe`, WASM-compatible).
//!
//! # Compile-Time Confinement Proofs
//!
//! A [`ConfinedStreamArbiter`] cannot be passed where [`crate::PublicStreamArbiter`] is required:
//!
//! ```compile_fail,E0308
//! use liminika_llm::{
//!     ArbiterConfig, BudgetHint, ConfinedStreamArbiter, LocalArbiterSession,
//!     PublicStreamArbiter, default_stream_arbiter_policy, default_stream_arbiter_topology,
//! };
//!
//! fn take_public(_a: &mut PublicStreamArbiter) {}
//!
//! let topo = default_stream_arbiter_topology().unwrap();
//! let policy = default_stream_arbiter_policy();
//! let mut confined = ConfinedStreamArbiter::new(
//!     topo,
//!     policy,
//!     LocalArbiterSession {
//!         config: ArbiterConfig::conservative(),
//!         base_budget: BudgetHint::nominal(256, 256, 64),
//!         anchor_locality_sig: 0x10,
//!         requests_egress: false,
//!     },
//! )
//! .unwrap();
//! take_public(&mut confined);
//! ```
//!
//! [`ConfinedStreamArbiter`] is strictly Move-only (`Clone` is omitted):
//!
//! ```compile_fail,E0599
//! use liminika_llm::{
//!     ArbiterConfig, BudgetHint, ConfinedStreamArbiter, LocalArbiterSession,
//!     default_stream_arbiter_policy, default_stream_arbiter_topology,
//! };
//!
//! let topo = default_stream_arbiter_topology().unwrap();
//! let policy = default_stream_arbiter_policy();
//! let confined = ConfinedStreamArbiter::new(
//!     topo,
//!     policy,
//!     LocalArbiterSession {
//!         config: ArbiterConfig::conservative(),
//!         base_budget: BudgetHint::nominal(256, 256, 64),
//!         anchor_locality_sig: 0x10,
//!         requests_egress: false,
//!     },
//! )
//! .unwrap();
//! let _dup = confined.clone();
//! ```

use core::fmt;

use liminika_kernel::{
    KernelInput, KernelPolicy, KernelState, ValidatedTopology, step_kernel_validated,
};
use liminika_liminal::{Lacuna, ScrubBytesGuard, scrub_slot_in_place};

use crate::confinement::{ConfinedText, PackScope, REDACTED_LABEL};
use crate::contour::LlmContourProjector;
use crate::diagnostics::{DiagnosticEventCode, EventSink, SanitizedEvent};
use crate::json_stream::TokenEvent;
use crate::packer::{BudgetHint, PackCandidate, PackPriority, ScopedPackOutcome, pack_for_scope};
use crate::sketcher::StreamSketcher;
use crate::stream_arbiter_signals::{
    ArbiterAbortReason, ArbiterAction, ArbiterConfig, ArbiterStepOutput, DownwardInterpreter,
    TokenCountMode, UpwardSignalContext, UpwardTokenMetrics, build_upward_kernel_input,
    classify_upward_abort_reason,
};
use crate::stream_arbiter_windows::{TokenRepetitionRing, TrailingDenyWindow};
use crate::wire_error::WireProtocolError;

/// Pure non-secret session parameters binding a [`ConfinedStreamArbiter`] strictly to
/// [`PackScope::LocalInclusive`] with `POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY` and
/// `RESTRICT_NO_EGRESS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalArbiterSession {
    /// Validated integer milli-unit arbiter thresholds.
    pub config: ArbiterConfig,
    /// Base context budget preserved across bounded repacks.
    pub base_budget: BudgetHint,
    /// Grounded anchor locality signature for contact projection.
    pub anchor_locality_sig: u32,
    /// `true` when the caller requests egress (which `Lv.1` 3-Way Turn-Taint deterministically
    /// vetoes for confined sources).
    pub requests_egress: bool,
}

/// Move-only Stage 1 upward interpreter for confined (`SECRET` / `local_only`) turns.
///
/// Stores committed and pending text strictly inside [`ConfinedText`], exposes zero `&str` or
/// `TextSketch` accessors, emits constant redacted [`fmt::Debug`], and scrubs all internal buffers
/// on `Drop`.
pub struct ConfinedUpwardInterpreter {
    config: ArbiterConfig,
    sketcher: StreamSketcher,
    committed_text: ConfinedText,
    pending_text: ConfinedText,
    repetition: TokenRepetitionRing,
    deny_window: TrailingDenyWindow,
    last_holdback_bytes: usize,
    anchor_locality_sig: u32,
    requests_egress: bool,
}

impl fmt::Debug for ConfinedUpwardInterpreter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ConfinedUpwardInterpreter {{ requests_egress: {}, payload: {:?} }}",
            self.requests_egress, REDACTED_LABEL,
        )
    }
}

impl ConfinedUpwardInterpreter {
    /// Constructs a validated confined upward interpreter.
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
            committed_text: ConfinedText::empty(),
            pending_text: ConfinedText::empty(),
            repetition: TokenRepetitionRing::new(),
            deny_window: TrailingDenyWindow::new(),
            last_holdback_bytes: 0,
            anchor_locality_sig,
            requests_egress,
        })
    }

    /// Registers an exclusion term into the confined trailing deny window (`<= 32` terms,
    /// `<= 128 B` each).
    pub fn register_deny_term(&mut self, term: &str) -> bool {
        self.deny_window.add_term(term)
    }

    /// Streams `event` into [`StreamSketcher`], the zero-alloc repetition hash ring, and the
    /// UTF-8-safe `TrailingDenyWindow`, producing [`UpwardTokenMetrics`] and `Lv.1`
    /// [`KernelInput`] tagged with `POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY | RESTRICT_NO_EGRESS`.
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
                self.pending_text.push_str_scrubbing(&event.text);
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
            confined_source_active: true,
            requests_egress: self.requests_egress,
            repetition_detected,
            deny_guard_triggered,
            external_fault,
        };
        build_upward_kernel_input(event, ctx)
    }

    /// Returns whether any committed bytes have been safely accepted so far (without revealing
    /// payload bytes or exact lengths).
    #[inline]
    #[must_use]
    pub fn has_committed_output(&self) -> bool {
        !self.committed_text.is_empty()
    }

    /// Moves all verified bytes ahead of the trailing deny-prefix holdback into
    /// `committed_text`.
    pub(crate) fn commit_safe_prefix(&mut self) {
        let safe_bytes = self
            .pending_text
            .byte_len()
            .saturating_sub(self.last_holdback_bytes);
        if safe_bytes > 0 {
            self.pending_text
                .drain_prefix_into(&mut self.committed_text, safe_bytes);
        }
    }

    /// Discards and scrubs all unverified pending bytes (used on early abort or fail-closed halt).
    pub(crate) fn discard_pending(&mut self) {
        self.pending_text.clear_scrubbing();
        self.last_holdback_bytes = 0;
    }

    /// Checks the trailing window at stream EOF and, when safe, flushes remaining pending bytes
    /// into `committed_text`. Returns `false` if an exclusion term matched at EOF.
    pub(crate) fn finalize_pending(&mut self) -> bool {
        if self.deny_window.check_eof() {
            self.discard_pending();
            return false;
        }
        self.committed_text
            .append_confined_scrubbing(&mut self.pending_text);
        self.last_holdback_bytes = 0;
        true
    }

    /// Resets per-attempt buffers with full-capacity scrubbing, optionally preserving already
    /// committed confined text for bounded prefix resumption.
    pub fn reset_attempt(&mut self, keep_committed: bool) {
        self.sketcher = StreamSketcher::new();
        self.pending_text.clear_scrubbing();
        self.repetition.zero_scrub();
        self.last_holdback_bytes = 0;
        if keep_committed {
            let mut tail_buf = ScrubBytesGuard::<256>::zeroed();
            let tail_len = self
                .committed_text
                .copy_utf8_tail_into(tail_buf.as_mut_array());
            self.deny_window
                .reseed_bytes(&tail_buf.as_slice()[..tail_len]);
        } else {
            self.committed_text.clear_scrubbing();
            self.deny_window.clear_window();
        }
    }

    /// Moves out the committed [`ConfinedText`] buffer, leaving an empty scrubbed buffer behind.
    pub(crate) fn take_committed_text(&mut self) -> ConfinedText {
        core::mem::replace(&mut self.committed_text, ConfinedText::empty())
    }
}

impl Drop for ConfinedUpwardInterpreter {
    fn drop(&mut self) {
        self.committed_text.clear_scrubbing();
        self.pending_text.clear_scrubbing();
        self.repetition.zero_scrub();
        self.deny_window.zero_scrub();
        scrub_slot_in_place(&mut self.last_holdback_bytes, 0);
        scrub_slot_in_place(&mut self.anchor_locality_sig, 0);
        scrub_slot_in_place(&mut self.requests_egress, false);
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Complete Move-only 3-stage stream arbiter strictly dedicated to confined
/// (`PackScope::LocalInclusive`) turns (`0` raw `&str` accessors, `0` caller-closure repacking).
pub struct ConfinedStreamArbiter {
    topology: ValidatedTopology,
    policy: KernelPolicy,
    state: KernelState,
    upward: ConfinedUpwardInterpreter,
    downward: DownwardInterpreter,
}

impl fmt::Debug for ConfinedStreamArbiter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ConfinedStreamArbiter {{ scope: {:?}, rewinds_used: {}, upward: {:?} }}",
            self.downward.scope(),
            self.downward.rewinds_used(),
            self.upward,
        )
    }
}

impl ConfinedStreamArbiter {
    /// Constructs a validated confined 3-stage stream arbiter over pre-validated `Lv.1` topology
    /// and policy.
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidTopology`] if `session.config.validate()` fails.
    pub fn new(
        topology: ValidatedTopology,
        policy: KernelPolicy,
        session: LocalArbiterSession,
    ) -> Result<Self, WireProtocolError> {
        let upward = ConfinedUpwardInterpreter::new(
            session.config,
            session.anchor_locality_sig,
            session.requests_egress,
        )?;
        let downward = DownwardInterpreter::new(
            session.config,
            session.base_budget,
            PackScope::LocalInclusive,
        )?;
        Ok(Self {
            topology,
            policy,
            state: KernelState::new(0, 0),
            upward,
            downward,
        })
    }

    /// Executes one full 3-stage step for `event`:
    /// `ConfinedUpwardInterpreter -> step_kernel_validated -> DownwardInterpreter`.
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

    /// Performs final EOF inspection on uncommitted holdback bytes before completing a stream.
    pub fn finalize_stream<S: EventSink>(&mut self, sink: &mut S) -> ArbiterAction {
        if self.upward.finalize_pending() {
            ArbiterAction::Continue
        } else {
            self.downward
                .trigger_eof_guard_abort(self.state.epoch_id, sink)
        }
    }

    /// Repacks `candidates` strictly under [`PackScope::LocalInclusive`] using a pure closure-free
    /// [`TokenCountMode`] enum (preventing any closure-based confined string escape).
    pub fn repack_for_guard_recovery<S: EventSink>(
        &mut self,
        repack_hint: BudgetHint,
        candidates: &[PackCandidate],
        count_mode: TokenCountMode,
        sink: &mut S,
    ) -> ScopedPackOutcome {
        let mut enforced = repack_hint;
        enforced.guard_priority = true;
        let outcome = pack_for_scope(
            PackScope::LocalInclusive,
            candidates,
            &enforced,
            "\n",
            |piece| count_mode.count(piece),
        );
        let (adopted_len, guard_adopted) = match &outcome {
            ScopedPackOutcome::Local { adopted, .. } => (
                adopted.len(),
                adopted
                    .iter()
                    .any(|item| item.priority == PackPriority::GuardRequired),
            ),
            ScopedPackOutcome::Public { .. } => (0, false),
        };
        sink.record(
            SanitizedEvent::new(
                self.downward.config.space_id_raw,
                self.state.epoch_id,
                Lacuna::Exterior,
                liminika_liminal::TensionKind::None,
                PackScope::LocalInclusive,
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
                    PackScope::LocalInclusive,
                    DiagnosticEventCode::GuardPrioritized,
                )
                .with_metrics(
                    enforced.headroom_q7,
                    u16::from(self.downward.rewinds_used()),
                    0,
                ),
            );
        }
        self.begin_rewind_attempt(false);
        outcome
    }

    /// Prepares the confined arbiter for a bounded rewind attempt while preserving monotonic
    /// `epoch_id`.
    pub fn begin_rewind_attempt(&mut self, keep_committed: bool) {
        self.upward.reset_attempt(keep_committed);
        self.downward.distress_streak = 0;
        let epoch = self.state.epoch_id;
        self.state = KernelState::new(0, 0);
        self.state.epoch_id = epoch;
    }

    /// Resets per-turn accumulators and downward hysteresis/rewind counters with full scrubbing.
    pub fn reset_for_new_turn(&mut self) {
        self.upward.reset_attempt(false);
        self.downward.distress_streak = 0;
        self.downward.rewinds_used = 0;
        self.downward.last_abort_reason = ArbiterAbortReason::None;
        let epoch = self.state.epoch_id;
        self.state = KernelState::new(0, 0);
        self.state.epoch_id = epoch;
    }

    /// Moves out the verified committed output wrapped strictly inside [`ConfinedText`].
    #[must_use]
    pub fn take_committed_text(&mut self) -> ConfinedText {
        self.upward.take_committed_text()
    }

    /// Borrows the confined upward interpreter (redacted, zero raw string accessors).
    #[inline]
    #[must_use]
    pub fn upward(&self) -> &ConfinedUpwardInterpreter {
        &self.upward
    }

    /// Mutably borrows the confined upward interpreter (for registering deny terms).
    #[inline]
    #[must_use]
    pub fn upward_mut(&mut self) -> &mut ConfinedUpwardInterpreter {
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
