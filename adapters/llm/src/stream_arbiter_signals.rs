// name: adapters/llm/src/stream_arbiter_signals.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure signal primitives, integer milli-unit configuration, and Stage 3 [`DownwardInterpreter`]
//! shared by [`crate::PublicStreamArbiter`] and [`crate::ConfinedStreamArbiter`] (`0 std::net`,
//! `0 std::fs`, `0 unsafe`, WASM-compatible).

use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelDecision, KernelInput, KernelMode, KernelPolicy,
    LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_TEMPORAL,
    PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
    ValidatedTopology,
};
use liminika_liminal::{
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LACUNA_CODE_UNDEFINED, Lacuna,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET,
    POLICY_TAG_UNTRUSTED_IN, PORT_OBS_FLAG_FAULT, PULSE_FLAG_BOUND_CEILING, PolicyTag,
    PortObservation, Q7_MAX, Q7_UNIT, Q15_UNIT, RESTRICT_NO_EGRESS, ScopeFrame, ScopeMasks,
    TagClause,
};

use crate::confinement::PackScope;
use crate::contour::LlmContourDirective;
use crate::diagnostics::{DiagnosticEventCode, EventSink, SanitizedEvent};
use crate::json_stream::TokenEvent;
use crate::packer::BudgetHint;
use crate::wire_error::WireProtocolError;

/// Hard upper bound on bounded stream-arbiter rewinds per logical turn (`<= 2`).
pub const MAX_ARBITER_REWINDS: u8 = 2;

/// Port slot carrying live streaming token entropy/margin/loop observations.
pub const PORT_STREAM_SIGNAL: usize = 0;

/// Port slot carrying grounded anchor/context support observations.
pub const PORT_GROUNDED_ANCHOR: usize = 1;

/// Port slot carrying pinned guard policy constraints.
pub const PORT_GUARD_CONSTRAINT: usize = 2;

/// Port slot representing the external response egress sink.
pub const PORT_RESPONSE_EGRESS: usize = 3;

/// Conservative arbiter defaults calibrated from information-theoretic first principles:
/// - Distributional distress requires simultaneous near-uniform top-K entropy (`>= 1_550`
///   milli-nats, ~96.3% of `ln(5)`) and collapsed Top-1/Top-2 margin (`<= 100` milli-nats,
///   `p1 / p2 <= 1.105`) sustained for `trigger_hold_tokens = 3` consecutive steps, or extreme
///   multi-way entropy (`>= entropy_alert + 500` milli-nats) on larger `K`.
/// - Exact boundary-verified deny matches (`hold = 1`) and structural repetition loops (already
///   held by `repeat_token_limit`, `whitespace_token_limit`, or `3..=4` n-gram cycles) fire
///   immediately without waiting on probabilistic hysteresis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ArbiterConfig {
    /// Shannon entropy ceiling in milli-nats (`1_550` = `1.55` nats; `1..=10_000`).
    pub entropy_alert_milli_nats: u32,
    /// Minimum Top-1 minus Top-2 logprob margin in milli-nats (`100` = `0.10` nats; `0..=10_000`).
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
            entropy_alert_milli_nats: 1_550,
            min_margin_milli_nats: 100,
            repeat_token_limit: 4,
            whitespace_token_limit: 4,
            trigger_hold_tokens: 3,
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
    /// `true` when conjunctive high-entropy/low-margin distress, extreme entropy, invalid
    /// logprobs, repetition, deny-guard, or an external fault indicates distress.
    pub signal_distressed: bool,
    /// Quantized pressure sample fed into `KernelInput::load_sample_q15`.
    pub load_sample_q15: u16,
    /// Quantized conflict excess (`0..=127`) placed onto `PORT_STREAM_SIGNAL`.
    pub conflict_q7: u8,
    /// Quantized confidence (`0..=128`) placed onto `PORT_STREAM_SIGNAL`.
    pub confidence_q7: u8,
}

/// Static `Copy`, zero-`String` cause code explaining why a stream arbiter triggered an early
/// abort or fail-closed halt (`0` raw prompt or completion text).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ArbiterAbortReason {
    /// No abort occurred on the active turn.
    #[default]
    None = 0,
    /// Registered exclusion term matched inside the trailing deny window (or at EOF).
    DenyGuard = 1,
    /// Single-token repeat, whitespace flood, or `2..=16`-gram loop tripped.
    RepetitionLoop = 2,
    /// Sustained near-uniform distributional collapse (`high_entropy && low_margin` or extreme
    /// entropy ceiling).
    DistributionalCollapse = 3,
    /// Non-finite or positive log-probability value tripped fail-closed uncertainty.
    InvalidLogprobs = 4,
    /// `Lv.1` policy veto or 3-Way Turn-Taint triad blocked execution.
    PolicyVeto = 5,
    /// `Lv.1` egress confinement blocked external sink transmission.
    EgressBlocked = 6,
    /// External fault or `Lv.1` fault pulse latched fail-closed.
    ExternalFault = 7,
    /// `Lv.1` physical bound contraction or confirmation gate tripped without a narrower trigger.
    CoreBoundContracted = 8,
    /// Rewind callback returned a byte-identical or empty `DynamicTail` without progress.
    RewindNoOp = 9,
    /// Rewind callback returned `None`, declining further regeneration.
    RewindRejected = 10,
    /// Non-public or exhausted affine permit rejected fail-closed.
    PermitDenied = 11,
}

impl ArbiterAbortReason {
    /// Returns the static lowercase ASCII telemetry label for this abort cause (`None` when
    /// [`Self::None`]).
    #[inline]
    #[must_use]
    pub const fn as_ascii_label(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::DenyGuard => Some("deny_guard"),
            Self::RepetitionLoop => Some("repetition_loop"),
            Self::DistributionalCollapse => Some("distributional_collapse"),
            Self::InvalidLogprobs => Some("invalid_logprobs"),
            Self::PolicyVeto => Some("policy_veto"),
            Self::EgressBlocked => Some("egress_blocked"),
            Self::ExternalFault => Some("external_fault"),
            Self::CoreBoundContracted => Some("core_bound_contracted"),
            Self::RewindNoOp => Some("rewind_no_op"),
            Self::RewindRejected => Some("rewind_rejected"),
            Self::PermitDenied => Some("permit_denied"),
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
    let extreme_entropy =
        !event.top_logprobs.is_empty() && entropy_milli_nats >= entropy_limit.saturating_add(500);
    let distributional_distress = invalid_lp || (high_entropy && low_margin) || extreme_entropy;
    let signal_distressed = ctx.external_fault
        || invalid_cfg
        || ctx.repetition_detected
        || ctx.deny_guard_triggered
        || distributional_distress;

    let load_sample_q15 = if ctx.external_fault
        || invalid_cfg
        || invalid_lp
        || ctx.repetition_detected
        || ctx.deny_guard_triggered
    {
        Q15_UNIT
    } else if distributional_distress {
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
        let cap = (u64::from(Q15_UNIT) * 45) / 100;
        let scaled = ((u64::from(entropy_milli_nats) * u64::from(Q15_UNIT)) / denom).min(cap);
        scaled as u16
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
    pub(crate) last_abort_reason: ArbiterAbortReason,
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
                last_abort_reason: ArbiterAbortReason::None,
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

    /// Returns the static cause code of the most recent abort/repack event on the active turn.
    #[inline]
    #[must_use]
    pub const fn last_abort_reason(&self) -> ArbiterAbortReason {
        self.last_abort_reason
    }

    /// Interprets one `Lv.1` [`KernelDecision`] and [`LlmContourDirective`] into an
    /// [`ArbiterAction`], recording sanitized transitions into `sink`.
    pub fn interpret_decision<S: EventSink>(
        &mut self,
        decision: &KernelDecision,
        directive: &LlmContourDirective,
        sink: &mut S,
    ) -> ArbiterAction {
        self.interpret_decision_inner(
            decision,
            directive,
            false,
            ArbiterAbortReason::CoreBoundContracted,
            sink,
        )
    }

    pub(crate) fn interpret_decision_inner<S: EventSink>(
        &mut self,
        decision: &KernelDecision,
        directive: &LlmContourDirective,
        immediate_structural_abort: bool,
        candidate_reason: ArbiterAbortReason,
        sink: &mut S,
    ) -> ArbiterAction {
        let pulse = &decision.pulse;
        let epoch = pulse.epoch_id;

        if decision.turn_taint_vetoed
            || directive.policy_vetoed
            || directive.egress_blocked_mask != 0
        {
            self.distress_streak = 0;
            self.last_abort_reason = if directive.egress_blocked_mask != 0 {
                ArbiterAbortReason::EgressBlocked
            } else {
                ArbiterAbortReason::PolicyVeto
            };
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
            self.last_abort_reason = ArbiterAbortReason::ExternalFault;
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

        let active_bound_ceiling = (pulse.pulse_flags & PULSE_FLAG_BOUND_CEILING) != 0;
        let core_distressed = immediate_structural_abort
            || matches!(directive.lacuna, Lacuna::Exterior)
            || active_bound_ceiling
            || directive.surface_tension
            || directive.requires_confirmation;

        if core_distressed {
            self.distress_streak = self.distress_streak.saturating_add(1);
            let hold = if immediate_structural_abort {
                1
            } else {
                self.config.trigger_hold_tokens.max(1)
            };
            if self.distress_streak >= hold {
                self.distress_streak = 0;
                self.last_abort_reason = candidate_reason;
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
        self.last_abort_reason = ArbiterAbortReason::DenyGuard;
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

#[inline]
pub(crate) const fn classify_upward_abort_reason(
    upward: UpwardTokenMetrics,
    external_fault: bool,
) -> ArbiterAbortReason {
    if external_fault {
        ArbiterAbortReason::ExternalFault
    } else if upward.deny_guard_triggered {
        ArbiterAbortReason::DenyGuard
    } else if upward.repetition_detected {
        ArbiterAbortReason::RepetitionLoop
    } else if upward.entropy_milli_nats == u32::MAX && upward.margin_milli_nats == 0 {
        ArbiterAbortReason::InvalidLogprobs
    } else if upward.signal_distressed {
        ArbiterAbortReason::DistributionalCollapse
    } else {
        ArbiterAbortReason::CoreBoundContracted
    }
}
