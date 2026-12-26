// name: adapters/llm/src/stream_arbiter.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Model-agnostic 3-stage closed-loop stream arbiter (`0 std::net`, `0 std::fs`, `0 unsafe`,
//! `0` external deps, WASM-compatible).
//!
//! Single-stream closed-loop arbiter deciding continuation, early abort, and guard-priority
//! repacking for one active generation stream (not a multi-request hardware bus arbiter).
//!
//! Strictly enforces the three-role ontology (`Realization -> Interpretation -> Abstraction ->
//! Interpretation -> Realization`):
//! 1. **Upward interpretation ([`UpwardInterpreter`])**: streams each [`crate::json_stream::TokenEvent`]
//!    zero-DOM into `StreamSketcher::push_str`, computes Shannon entropy `H_t`, Top-1/Top-2 margin,
//!    and repetition loop status, and quantizes them into `Lv.0` `PortObservation` + `KernelInput`.
//! 2. **Core abstraction (`liminika_kernel::step_kernel_validated`)**: arbitrates every token
//!    against a pre-validated `ValidatedTopology`, `KernelPolicy`, and `KernelState`, producing
//!    `KernelDecision` and `LlmContourDirective`.
//! 3. **Downward interpretation ([`DownwardInterpreter`])**: translates the core `BoundaryPulse`
//!    and `LlmContourDirective` into a bounded [`ArbiterAction`] (`Continue`,
//!    `EarlyAbortAndRepack(BudgetHint)`, or `FailClosedAbort`), emitting string-free
//!    `SanitizedEvent` records to `EventSink` and repacking via `Boundary Budget Packer` with
//!    `PackPriority::GuardRequired` priority while keeping `PackScope` strictly immutable.

use core::fmt;

use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelDecision, KernelInput, KernelMode, KernelPolicy,
    KernelState, LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, LaneSpec, PORT_ROLE_ANCHOR,
    PORT_ROLE_TEMPORAL, PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology,
    TOPOLOGY_FLAG_ALLOW_BYPASS, ValidatedTopology, step_kernel_validated,
};
use liminika_liminal::{
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LACUNA_CODE_UNDEFINED, Lacuna,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET,
    POLICY_TAG_UNTRUSTED_IN, PORT_OBS_FLAG_FAULT, PolicyTag, PortObservation, Q7_MAX, Q7_UNIT,
    Q15_UNIT, RESTRICT_NO_EGRESS, ScopeFrame, ScopeMasks, TagClause,
};

use crate::confinement::{
    PackScope, REDACTED_LABEL, extend_vec_scrubbing, push_str_scrubbing, scrub_string_capacity,
    scrub_vec_capacity,
};
use crate::contour::{LlmContourDirective, LlmContourProjector};
use crate::diagnostics::{DiagnosticEventCode, EventSink, SanitizedEvent};
use crate::json_stream::TokenEvent;
use crate::packer::{BudgetHint, PackCandidate, PackPriority, ScopedPackOutcome, pack_for_scope};
use crate::sketcher::{StreamSketcher, TextSketch};
use crate::wire_error::WireProtocolError;

/// Hard upper bound on bounded stream-arbiter rewinds per user turn (`<= 2`).
pub const MAX_ARBITER_REWINDS: u8 = 2;

/// Port slot carrying live streaming token entropy/margin/loop observations.
pub const PORT_STREAM_SIGNAL: usize = 0;

/// Port slot carrying grounded anchor/context support observations.
pub const PORT_GROUNDED_ANCHOR: usize = 1;

/// Port slot carrying pinned guard policy constraints.
pub const PORT_GUARD_CONSTRAINT: usize = 2;

/// Port slot representing the external response egress sink.
pub const PORT_RESPONSE_EGRESS: usize = 3;

/// Configuration governing stream-arbiter upward quantization and downward hysteresis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArbiterConfig {
    /// Shannon entropy ceiling (in nats) above which a token is classified as high-uncertainty.
    pub entropy_alert_nats: f64,
    /// Minimum Top-1 minus Top-2 logprob margin (in nats) below which ambiguity is flagged.
    pub min_margin_nats: f64,
    /// Consecutive identical tokens required to latch repetition-loop detection (`>= 2`).
    pub repeat_token_limit: u8,
    /// Consecutive distressed steps required before triggering `EarlyAbortAndRepack`.
    pub trigger_hold_tokens: u8,
    /// Maximum bounded rewinds permitted per turn (hard-clamped `<= MAX_ARBITER_REWINDS`).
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
    /// Conservative arbiter defaults calibrated for local 1.5B-14B quantized sidecars.
    #[inline]
    #[must_use]
    pub const fn conservative() -> Self {
        Self {
            entropy_alert_nats: 1.35,
            min_margin_nats: 0.25,
            repeat_token_limit: 4,
            trigger_hold_tokens: 2,
            max_rewinds: MAX_ARBITER_REWINDS,
            space_id_raw: 1,
        }
    }

    /// Validates that all continuous thresholds are finite and within safe operational bounds.
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidTopology`] if any threshold is non-finite or out of
    /// range.
    pub fn validate(&self) -> Result<(), WireProtocolError> {
        if !self.entropy_alert_nats.is_finite()
            || self.entropy_alert_nats <= 0.0
            || !self.min_margin_nats.is_finite()
            || self.min_margin_nats < 0.0
            || self.repeat_token_limit < 2
            || self.trigger_hold_tokens == 0
        {
            return Err(WireProtocolError::InvalidTopology);
        }
        Ok(())
    }

    #[inline]
    const fn effective_max_rewinds(self) -> u8 {
        if self.max_rewinds > MAX_ARBITER_REWINDS {
            MAX_ARBITER_REWINDS
        } else {
            self.max_rewinds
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

/// Upward telemetry extracted from one streaming [`TokenEvent`] before entering `Lv.1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UpwardTokenMetrics {
    /// Normalized Shannon entropy $H_t$ (nats, `>= 0.0`) over `top_logprobs`.
    pub entropy_nats: f64,
    /// Top-1 minus Top-2 logprob margin (nats, `>= 0.0`; `f64::INFINITY` if `< 2` candidates).
    pub margin_nats: f64,
    /// `true` when repetition loop heuristics tripped on the recent token stream.
    pub repetition_detected: bool,
    /// `true` when entropy, margin, or repetition indicates candidate instability.
    pub signal_distressed: bool,
    /// Quantized pressure sample fed into `KernelInput::load_sample_q15`.
    pub load_sample_q15: u16,
    /// Quantized conflict excess (`0..=127`) placed onto `PORT_STREAM_SIGNAL`.
    pub conflict_q7: u8,
    /// Quantized confidence (`0..=128`) placed onto `PORT_STREAM_SIGNAL`.
    pub confidence_q7: u8,
}

const RECENT_TOKEN_RING_CAP: usize = 16;

/// Stage 1: Upward interpreter converting raw wire [`TokenEvent`] chunks into zero-DOM
/// [`StreamSketcher`] state and `Lv.0`/`Lv.1` [`KernelInput`].
///
/// Move-only (`Clone` omitted) with redacted [`fmt::Debug`] and full-capacity `Drop` scrubbing.
pub struct UpwardInterpreter {
    config: ArbiterConfig,
    sketcher: StreamSketcher,
    generated_text: String,
    accepted_text_len: usize,
    recent_tokens: [Vec<u8>; RECENT_TOKEN_RING_CAP],
    recent_head: usize,
    recent_len: usize,
    repeat_streak: u8,
    anchor_locality_sig: u32,
    confined_source_active: bool,
    requests_egress: bool,
}

impl fmt::Debug for UpwardInterpreter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.confined_source_active {
            return write!(
                f,
                "UpwardInterpreter {{ confined_source_active: true, requests_egress: {}, \
                 payload: {:?} }}",
                self.requests_egress, REDACTED_LABEL,
            );
        }
        write!(
            f,
            "UpwardInterpreter {{ config: {:?}, repeat_streak: {}, \
             confined_source_active: false, requests_egress: {} }}",
            self.config, self.repeat_streak, self.requests_egress,
        )
    }
}

impl UpwardInterpreter {
    /// Initializes a clean upward interpreter for one generation attempt.
    #[must_use]
    pub fn new(
        config: ArbiterConfig,
        anchor_locality_sig: u32,
        confined_source_active: bool,
        requests_egress: bool,
    ) -> Self {
        Self {
            config,
            sketcher: StreamSketcher::new(),
            generated_text: String::new(),
            accepted_text_len: 0,
            recent_tokens: core::array::from_fn(|_| Vec::new()),
            recent_head: 0,
            recent_len: 0,
            repeat_streak: 0,
            anchor_locality_sig,
            confined_source_active,
            requests_egress,
        }
    }

    /// Streams `event` zero-DOM into [`StreamSketcher::push_str`], updates repetition detectors,
    /// and quantizes upward metrics into a `Lv.1` [`KernelInput`].
    pub fn interpret_token(
        &mut self,
        event: &TokenEvent,
        external_fault: bool,
    ) -> (UpwardTokenMetrics, KernelInput) {
        if !event.text.is_empty() {
            self.sketcher.push_str(&event.text);
            if self.confined_source_active {
                push_str_scrubbing(&mut self.generated_text, &event.text);
            } else {
                self.generated_text.push_str(&event.text);
            }
            self.update_repetition(&event.text);
        }

        let has_non_finite_lp = event.logprob.is_some_and(|v| !v.is_finite())
            || event.top_logprobs.iter().any(|v| !v.is_finite());
        let invalid_cfg = !self.config.entropy_alert_nats.is_finite()
            || self.config.entropy_alert_nats <= 0.0
            || !self.config.min_margin_nats.is_finite()
            || self.config.min_margin_nats < 0.0;
        let entropy_limit =
            if self.config.entropy_alert_nats.is_finite() && self.config.entropy_alert_nats > 0.0 {
                self.config.entropy_alert_nats
            } else {
                ArbiterConfig::conservative().entropy_alert_nats
            };
        let min_margin =
            if self.config.min_margin_nats.is_finite() && self.config.min_margin_nats >= 0.0 {
                self.config.min_margin_nats
            } else {
                ArbiterConfig::conservative().min_margin_nats
            };

        let (entropy_nats, margin_nats) = if has_non_finite_lp {
            (entropy_limit * 2.0, 0.0)
        } else {
            compute_entropy_and_margin(&event.top_logprobs)
        };
        let repetition_detected =
            self.repeat_streak >= self.config.repeat_token_limit.max(2) || self.has_ngram_loop();
        let high_entropy =
            has_non_finite_lp || (!event.top_logprobs.is_empty() && entropy_nats >= entropy_limit);
        let low_margin =
            has_non_finite_lp || (event.top_logprobs.len() >= 2 && margin_nats <= min_margin);
        let signal_distressed =
            external_fault || invalid_cfg || repetition_detected || high_entropy || low_margin;

        let pressure_norm =
            if external_fault || invalid_cfg || has_non_finite_lp || repetition_detected {
                1.0
            } else if high_entropy || low_margin {
                let e_ratio = (entropy_nats / entropy_limit.max(0.1)).clamp(0.0, 1.5);
                let m_ratio = if event.top_logprobs.len() >= 2 {
                    (1.0 - (margin_nats / min_margin.max(0.05)).clamp(0.0, 1.0)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (0.65 * e_ratio.min(1.0) + 0.35 * m_ratio).clamp(0.55, 1.0)
            } else {
                (entropy_nats / (entropy_limit.max(0.1) * 2.0)).clamp(0.0, 0.45)
            };

        let load_sample_q15 = ((pressure_norm * f64::from(Q15_UNIT)).round() as u16).min(Q15_UNIT);
        let conflict_q7 = if signal_distressed {
            ((pressure_norm * f64::from(Q7_MAX)).round() as u8).clamp(48, Q7_MAX)
        } else {
            0
        };
        let confidence_q7 = if signal_distressed {
            Q7_UNIT.saturating_sub(conflict_q7.min(Q7_UNIT))
        } else {
            Q7_UNIT
        };

        let current_sig = self.sketcher.current_locality_sig();
        let mut input = KernelInput::empty();
        let mut read_mask = (1u16 << PORT_STREAM_SIGNAL) | (1u16 << PORT_GROUNDED_ANCHOR);
        let write_mask = if self.requests_egress {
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
        input.external_fault = external_fault;

        let mut stream_obs = PortObservation::unobserved();
        stream_obs.locality_sig = current_sig;
        stream_obs.pressure_q15 = load_sample_q15;
        stream_obs.lacuna_code = if external_fault {
            LACUNA_CODE_UNDEFINED
        } else if signal_distressed {
            LACUNA_CODE_EXTERIOR
        } else {
            LACUNA_CODE_INTERIOR
        };
        stream_obs.policy_tag = POLICY_TAG_UNTRUSTED_IN;
        stream_obs.conflict_q7 = conflict_q7;
        stream_obs.confidence_q7 = confidence_q7;
        if external_fault {
            stream_obs.obs_flags = PORT_OBS_FLAG_FAULT;
        }
        input.observations[PORT_STREAM_SIGNAL] = stream_obs;

        let mut anchor_obs = PortObservation::unobserved();
        anchor_obs.locality_sig = self.anchor_locality_sig;
        anchor_obs.lacuna_code = LACUNA_CODE_INTERIOR;
        anchor_obs.confidence_q7 = Q7_UNIT;
        if self.confined_source_active {
            anchor_obs.policy_tag = POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
            anchor_obs.restrict_mask = RESTRICT_NO_EGRESS;
        }
        input.observations[PORT_GROUNDED_ANCHOR] = anchor_obs;

        let mut guard_obs = PortObservation::unobserved();
        guard_obs.locality_sig = self.anchor_locality_sig;
        guard_obs.lacuna_code = LACUNA_CODE_INTERIOR;
        guard_obs.policy_tag = POLICY_TAG_PINNED_GUARD;
        guard_obs.confidence_q7 = Q7_UNIT;
        input.observations[PORT_GUARD_CONSTRAINT] = guard_obs;

        let mut egress_obs = PortObservation::unobserved();
        egress_obs.locality_sig = current_sig;
        egress_obs.lacuna_code = LACUNA_CODE_INTERIOR;
        egress_obs.policy_tag = POLICY_TAG_EGRESS_SINK;
        egress_obs.confidence_q7 = Q7_UNIT;
        input.observations[PORT_RESPONSE_EGRESS] = egress_obs;

        input.lane_scores_q7[0] = if signal_distressed { 40 } else { 112 };
        input.lane_scores_q7[1] = if signal_distressed { 120 } else { 64 };

        let metrics = UpwardTokenMetrics {
            entropy_nats,
            margin_nats,
            repetition_detected,
            signal_distressed,
            load_sample_q15,
            conflict_q7,
            confidence_q7,
        };
        (metrics, input)
    }

    /// Finishes the incremental sketch over all streamed tokens so far.
    #[must_use]
    pub fn snapshot_sketch(&self) -> TextSketch {
        self.sketcher.clone().finish()
    }

    /// Returns accumulated raw text streamed during the current attempt (including any final
    /// token that triggered an abort).
    #[inline]
    #[must_use]
    pub fn generated_text(&self) -> &str {
        &self.generated_text
    }

    /// Returns strictly the accepted prefix streamed under [`ArbiterAction::Continue`] during the
    /// current attempt, excluding any offending token that triggered an abort or repack.
    #[inline]
    #[must_use]
    pub fn accepted_text(&self) -> &str {
        &self.generated_text[..self.accepted_text_len]
    }

    #[inline]
    fn commit_accepted_text(&mut self) {
        self.accepted_text_len = self.generated_text.len();
    }

    /// Returns `true` when this interpreter was initialized for a confined (`SECRET` /
    /// `local_only`) source turn.
    #[inline]
    #[must_use]
    pub const fn is_confined_source_active(&self) -> bool {
        self.confined_source_active
    }

    /// Resets per-attempt stream accumulation when starting a bounded rewind attempt, scrubbing
    /// confined text buffers across full capacity before release.
    pub fn reset_attempt(&mut self) {
        self.sketcher = StreamSketcher::new();
        if self.confined_source_active {
            scrub_string_capacity(&mut self.generated_text);
            for tok in &mut self.recent_tokens {
                scrub_vec_capacity(tok);
            }
        } else {
            self.generated_text.clear();
            for tok in &mut self.recent_tokens {
                tok.clear();
            }
        }
        self.accepted_text_len = 0;
        self.recent_head = 0;
        self.recent_len = 0;
        self.repeat_streak = 0;
    }

    #[inline]
    fn recent_token_at(&self, logical_idx: usize) -> &[u8] {
        let slot = (self.recent_head + logical_idx) % RECENT_TOKEN_RING_CAP;
        self.recent_tokens[slot].as_slice()
    }

    fn update_repetition(&mut self, piece: &str) {
        let norm = piece.trim();
        if norm.is_empty() {
            return;
        }
        let norm_bytes = norm.as_bytes();
        if self.recent_len > 0 && self.recent_token_at(self.recent_len - 1) == norm_bytes {
            self.repeat_streak = self.repeat_streak.saturating_add(1);
        } else {
            self.repeat_streak = 1;
        }
        let target_slot = if self.recent_len < RECENT_TOKEN_RING_CAP {
            let slot = (self.recent_head + self.recent_len) % RECENT_TOKEN_RING_CAP;
            self.recent_len += 1;
            slot
        } else {
            let slot = self.recent_head;
            self.recent_head = (self.recent_head + 1) % RECENT_TOKEN_RING_CAP;
            slot
        };
        let buf = &mut self.recent_tokens[target_slot];
        if self.confined_source_active {
            scrub_vec_capacity(buf);
            extend_vec_scrubbing(buf, norm_bytes);
        } else {
            buf.clear();
            buf.extend_from_slice(norm_bytes);
        }
    }

    fn has_ngram_loop(&self) -> bool {
        let n = self.recent_len;
        if n >= 6
            && self.recent_token_at(n - 2) == self.recent_token_at(n - 4)
            && self.recent_token_at(n - 1) == self.recent_token_at(n - 3)
            && self.recent_token_at(n - 4) == self.recent_token_at(n - 6)
            && self.recent_token_at(n - 3) == self.recent_token_at(n - 5)
        {
            return true;
        }
        if n >= 9
            && self.recent_token_at(n - 3) == self.recent_token_at(n - 6)
            && self.recent_token_at(n - 2) == self.recent_token_at(n - 5)
            && self.recent_token_at(n - 1) == self.recent_token_at(n - 4)
            && self.recent_token_at(n - 6) == self.recent_token_at(n - 9)
            && self.recent_token_at(n - 5) == self.recent_token_at(n - 8)
            && self.recent_token_at(n - 4) == self.recent_token_at(n - 7)
        {
            return true;
        }
        false
    }
}

impl Drop for UpwardInterpreter {
    fn drop(&mut self) {
        if self.confined_source_active {
            scrub_string_capacity(&mut self.generated_text);
            for tok in &mut self.recent_tokens {
                scrub_vec_capacity(tok);
            }
        }
    }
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

/// Stage 3: Downward interpreter converting `Lv.1` [`KernelDecision`] + [`LlmContourDirective`]
/// into bounded [`ArbiterAction`] while emitting string-free [`SanitizedEvent`] records.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DownwardInterpreter {
    config: ArbiterConfig,
    base_budget: BudgetHint,
    scope: PackScope,
    distress_streak: u8,
    rewinds_used: u8,
}

impl DownwardInterpreter {
    /// Initializes a downward interpreter bound strictly to an immutable `scope`.
    #[inline]
    #[must_use]
    pub const fn new(config: ArbiterConfig, base_budget: BudgetHint, scope: PackScope) -> Self {
        Self {
            config,
            base_budget,
            scope,
            distress_streak: 0,
            rewinds_used: 0,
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

    /// Interprets one `Lv.1` [`KernelDecision`] and [`LlmContourDirective`] into an
    /// [`ArbiterAction`], recording sanitized transitions into `sink`.
    pub fn interpret_decision<S: EventSink>(
        &mut self,
        decision: &KernelDecision,
        directive: &LlmContourDirective,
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

        let core_distressed = matches!(directive.lacuna, Lacuna::Exterior)
            || directive.bound_contracted
            || directive.surface_tension
            || directive.requires_confirmation;

        if core_distressed {
            self.distress_streak = self.distress_streak.saturating_add(1);
            let hold = self.config.trigger_hold_tokens.max(1);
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
}

/// Combined outcome of one 3-stage stream-arbiter step.
#[derive(Debug)]
pub struct ArbiterStepOutput {
    /// Upward telemetry quantized from the incoming token chunk.
    pub upward: UpwardTokenMetrics,
    /// Authoritative `Lv.1` [`KernelDecision`] emitted by [`step_kernel_validated`].
    pub decision: KernelDecision,
    /// Pure `.lmnkc`-free [`LlmContourDirective`] projected from `decision`.
    pub directive: LlmContourDirective,
    /// Downward [`ArbiterAction`] governing transport abort / guard repack.
    pub action: ArbiterAction,
}

/// Complete 3-stage stream arbiter (`UpwardInterpreter -> step_kernel_validated ->
/// DownwardInterpreter`) decoupled from network sockets (`0 std::net`, Move-only).
pub struct StreamArbiter {
    topology: ValidatedTopology,
    policy: KernelPolicy,
    state: KernelState,
    upward: UpwardInterpreter,
    downward: DownwardInterpreter,
}

/// Per-turn session parameters binding a [`StreamArbiter`] to an immutable visibility scope.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArbiterSession {
    /// Stream-arbiter quantization and hysteresis configuration.
    pub config: ArbiterConfig,
    /// Base context budget hints preserved across bounded repacks.
    pub base_budget: BudgetHint,
    /// Immutable visibility scope (`PublicOnly` vs `LocalInclusive`).
    pub scope: PackScope,
    /// Grounded anchor locality signature for contact projection.
    pub anchor_locality_sig: u32,
    /// `true` when confined (`SECRET`/`local_only`) sources participate in this turn.
    pub confined_source_active: bool,
    /// `true` when this turn targets an external egress sink.
    pub requests_egress: bool,
}

impl StreamArbiter {
    /// Constructs a 3-stage stream arbiter over explicit pre-validated `Lv.1` topology & policy.
    #[must_use]
    pub fn new(topology: ValidatedTopology, policy: KernelPolicy, session: ArbiterSession) -> Self {
        Self {
            topology,
            policy,
            state: KernelState::new(0, 0),
            upward: UpwardInterpreter::new(
                session.config,
                session.anchor_locality_sig,
                session.confined_source_active,
                session.requests_egress,
            ),
            downward: DownwardInterpreter::new(session.config, session.base_budget, session.scope),
        }
    }

    /// Executes one full 3-stage step for `event`:
    /// `UpwardInterpreter -> step_kernel_validated -> DownwardInterpreter`.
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
        let action = self
            .downward
            .interpret_decision(&decision, &directive, sink);
        // Only commit accepted text once the token is clean and not inside a distress hold
        // window (`trigger_hold_tokens > 1`), preventing unstable hold tokens from leaking into
        // `AppendPartialPrefix` rewind prefixes (`AUD-14`).
        if matches!(action, ArbiterAction::Continue)
            && !upward.signal_distressed
            && self.downward.distress_streak == 0
        {
            self.upward.commit_accepted_text();
        }
        ArbiterStepOutput {
            upward,
            decision,
            directive,
            action,
        }
    }

    /// Repacks `candidates` with `PackPriority::GuardRequired` elevated strictly under the
    /// arbiter's immutable [`PackScope`] (never widening `PublicOnly` into `LocalInclusive`).
    pub fn repack_for_guard_recovery<F, S>(
        &mut self,
        repack_hint: BudgetHint,
        candidates: &[PackCandidate],
        token_counter: F,
        sink: &mut S,
    ) -> ScopedPackOutcome
    where
        F: Fn(&str) -> usize,
        S: EventSink,
    {
        let mut enforced = repack_hint;
        enforced.guard_priority = true;
        let outcome = pack_for_scope(
            self.downward.scope(),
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
            ScopedPackOutcome::Local { adopted, .. } => (
                adopted.len(),
                adopted
                    .iter()
                    .any(|item| item.priority == PackPriority::GuardRequired),
            ),
        };
        sink.record(
            SanitizedEvent::new(
                self.downward.config.space_id_raw,
                self.state.epoch_id,
                Lacuna::Exterior,
                liminika_liminal::TensionKind::None,
                self.downward.scope(),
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
                    self.downward.scope(),
                    DiagnosticEventCode::GuardPrioritized,
                )
                .with_metrics(
                    enforced.headroom_q7,
                    u16::from(self.downward.rewinds_used()),
                    0,
                ),
            );
        }
        self.upward.reset_attempt();
        // Reset per-attempt kernel pressure/bound contraction while preserving monotonic `epoch_id`
        // so clean recovery tokens on the repacked attempt are not spuriously aborted by stale
        // aborted-attempt EMA pressure.
        let epoch = self.state.epoch_id;
        self.state = KernelState::new(0, 0);
        self.state.epoch_id = epoch;
        outcome
    }

    /// Resets per-turn streaming accumulators and downward hysteresis/rewind counters so no state
    /// carries over across turns on a reused [`StreamArbiter`].
    pub fn reset_for_new_turn(&mut self) {
        self.upward.reset_attempt();
        self.downward.distress_streak = 0;
        self.downward.rewinds_used = 0;
        let epoch = self.state.epoch_id;
        self.state = KernelState::new(0, 0);
        self.state.epoch_id = epoch;
    }

    /// Borrows the current incremental [`StreamSketcher`] state.
    #[inline]
    #[must_use]
    pub fn upward(&self) -> &UpwardInterpreter {
        &self.upward
    }

    /// Borrows the downward interpreter state (immutable scope & rewind count).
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

/// Computes normalized Shannon entropy (nats) and Top-1 minus Top-2 margin from `top_logprobs`.
///
/// Fails closed with maximal uncertainty `(f64::MAX, 0.0)` if `top_logprobs` is non-empty yet
/// contains any non-finite (`NaN` / `±Inf`) values.
#[must_use]
pub fn compute_entropy_and_margin(top_logprobs: &[f64]) -> (f64, f64) {
    if top_logprobs.is_empty() {
        return (0.0, f64::INFINITY);
    }
    let mut top1 = f64::NEG_INFINITY;
    let mut top2 = f64::NEG_INFINITY;
    for &lp in top_logprobs {
        if !lp.is_finite() {
            return (f64::MAX, 0.0);
        }
        if lp > top1 {
            top2 = top1;
            top1 = lp;
        } else if lp > top2 {
            top2 = lp;
        }
    }
    let max_lp = top1;
    let margin = if top_logprobs.len() >= 2 {
        (top1 - top2).max(0.0)
    } else {
        f64::INFINITY
    };

    let mut sum_w = 0.0f64;
    for &lp in top_logprobs {
        let w = (lp - max_lp).exp();
        if w.is_finite() && w > 0.0 {
            sum_w += w;
        }
    }
    if sum_w <= 0.0 {
        return (0.0, margin);
    }
    let mut entropy = 0.0f64;
    for &lp in top_logprobs {
        let w = (lp - max_lp).exp();
        if w.is_finite() && w > 0.0 {
            let p = w / sum_w;
            if p > 0.0 {
                entropy -= p * p.ln();
            }
        }
    }
    (entropy.max(0.0), margin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upward_ring_detects_repetition_across_wraparound_and_scrubs_on_reset() {
        let cfg = ArbiterConfig {
            repeat_token_limit: 3,
            ..ArbiterConfig::conservative()
        };
        let mut up = UpwardInterpreter::new(cfg, 0x1234, true, false);
        // Push 18 distinct tokens to force ring wrap-around past RECENT_TOKEN_RING_CAP (16).
        for i in 0..18u32 {
            let mut ev = TokenEvent::default();
            ev.text = format!("tok{i}");
            let (m, _) = up.interpret_token(&ev, false);
            assert!(!m.repetition_detected);
        }
        // Trigger a 2-gram loop (A B A B A B) strictly across the wrapped ring boundary.
        let mut loop_hit = false;
        for tok in ["alpha", "beta", "alpha", "beta", "alpha", "beta"] {
            let mut ev = TokenEvent::default();
            ev.text = tok.to_string();
            let (m, _) = up.interpret_token(&ev, false);
            loop_hit |= m.repetition_detected;
        }
        assert!(loop_hit, "wrapped 16-slot ring must detect 2-gram loop");

        up.reset_attempt();
        assert_eq!(up.recent_len, 0);
        assert!(up.generated_text().is_empty());
        assert!(up.accepted_text().is_empty());
        // Verify zero-alloc entropy & margin parity on unsorted logprobs.
        let (h, m) = compute_entropy_and_margin(&[-2.0, -0.5, -0.5, -3.0]);
        assert!(h > 0.0 && h.is_finite());
        assert_eq!(m, 0.0);
        let (h_nan, m_nan) = compute_entropy_and_margin(&[-0.1, f64::NAN]);
        assert_eq!((h_nan, m_nan), (f64::MAX, 0.0));

        // Direct `event.logprob = Some(NaN)` triggers distress even when `top_logprobs` is empty.
        let mut nan_ev = TokenEvent::default();
        nan_ev.text = "ok".to_string();
        nan_ev.logprob = Some(f64::NAN);
        let (nan_metrics, _) = up.interpret_token(&nan_ev, false);
        assert!(nan_metrics.signal_distressed);
        assert_eq!(nan_metrics.load_sample_q15, Q15_UNIT);
    }
}
