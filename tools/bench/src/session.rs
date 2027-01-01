// name: tools/bench/src/session.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! In-process `liminika-kit` session driver (`DirectBenchSession`, zero IPC, zero external deps).
//!
//! Drives `ShadowRetainedSession`, `PublicStreamArbiter`, `LlamaSidecarClient`, `DirtySlotLatch`,
//! `0x0403` replay verification, and `PublicRetainedStatsSnapshot` directly in-process over
//! numeric-loopback HTTP/SSE via official `liminika-kit` public APIs.

use std::collections::BTreeMap;

use liminika_codec::EgressPermit;
use liminika_kit::NativeAuditedCryptoBackend;
use liminika_kit::{
    EvaluationTier, HostResourceSample, HostTelemetryPort, KitError, PublicHostAxisSnapshot,
    PublicRetainedStatsSnapshot, SandboxContractConfig, ShadowAblationStage,
    ShadowBoardSandboxTarget, ShadowCompositeBoard, ShadowLaneFragment, ShadowLlamaCallContext,
    ShadowLlamaConfinedInput, ShadowLlamaTurnInput, ShadowRetainedSession,
    UnifiedLlamaTurnTelemetry, erase_shadow_llama_public_retained_kv_slot,
    execute_shadow_llama_confined_retained_turn, execute_shadow_llama_public_retained_turn,
    format_sandbox_contract_report_json, format_unified_llama_turn_ndjson,
    mint_verified_egress_permit, open_loopback_llama_client,
    reset_shadow_llama_public_retained_session, run_app_sandbox_contract,
    verify_board_level1_replay,
};
use liminika_llama::{
    ArbiterConfig, LlamaClientError, LlamaSidecarClient, LoopbackConfinedRequest, LoopbackTarget,
    PublicArbiterSession, PublicStreamArbiter, PublicTurnFailureTelemetry, SidecarClientConfig,
    TcpLoopbackTransport, WireDialect, default_stream_arbiter_policy,
    default_stream_arbiter_topology,
};
use liminika_llm::confinement::{ConfinedText, PublicText};
use liminika_llm::diagnostics::{CoalescingEventRing, LatencyPressureConfig};
use liminika_llm::packer::BudgetHint;
use liminika_platform_net::LoopbackTransportConfig;
use liminika_runtime::{
    AgeEpochs, AxisId, BaseArtifactPolicy, ConfinedRetainedStore, DecayUnitSec, DigestPort,
    GraphBlueprint, HashScheme, KernelInput, LACUNA_CODE_EXTERIOR, MemoryBlobStore, NoopStateStore,
    POLICY_TAG_SECRET, PortObservation, PublicRetainedStore, Q7_MAX, RetainedRecordInput,
    RetainedRecordKind, RetainedStoreConfig, Runtime, ScopeFrame, ScopeMasks, SpaceId,
    StaticTelemetrySource, StepBudget, StepOutcome, StepRequest, WallClockSec,
    compile_spec_to_blueprint, default_runtime_bounds, default_runtime_residual,
};
use liminika_shadow::{ExpansionPolicy, LocalFrameSpec, NullContextProvider, ObservationSignal};
use liminika_spec::parse_and_validate_lmnk;

use crate::json::{JsonValue, parse_json};
use crate::sidecar::LoopbackEndpoint;
use crate::stats::TurnErrorKind;

const SESSION_BLUEPRINT: &str = r#"// name: bench_session.lmnk
// SPDX-License-Identifier: MIT OR Apache-2.0

lmnk 1.0

space root_public {
    cadence = 1h

    port anchor_port {
        slot = 0
        role = anchor
        tags = pinned_guard
        restrict = pinned
    }

    port pub_port {
        slot = 1
        role = subspace
        restrict = pinned
    }

    port egress_port {
        slot = 2
        role = subspace
        tags = egress_sink
    }

    port local_port {
        slot = 3
        role = subspace
    }

    lane public_egress_lane {
        ports = anchor_port | pub_port | egress_port
        required = anchor_port | egress_port
        bypass_ok = true
        egress_path = true
    }

    lane public_lane {
        ports = anchor_port | pub_port
        required = anchor_port
        bypass_ok = true
    }

    lane local_lane {
        ports = anchor_port | local_port
        required = anchor_port | local_port
        bypass_ok = true
    }
}

space public_branch {
    parents = root_public:pub_port
    cadence = 1h

    port anchor_port {
        slot = 0
        role = anchor
        tags = pinned_guard
        restrict = pinned
    }

    port pub_port {
        slot = 1
        role = subspace
        restrict = pinned
    }

    port egress_port {
        slot = 2
        role = subspace
        tags = egress_sink
    }

    lane public_egress_lane {
        ports = anchor_port | pub_port | egress_port
        required = anchor_port | egress_port
        bypass_ok = true
        egress_path = true
    }

    lane public_lane {
        ports = anchor_port | pub_port
        required = anchor_port
        bypass_ok = true
    }
}

space confined_branch {
    parents = root_public:local_port
    zone = confined
    tags = secret
    cadence = 10m
}
"#;

const PUBLIC_SPACE: SpaceId = SpaceId(1);
const CONFINED_SPACE: SpaceId = SpaceId(2);
const SESSION_RETAINED_DOMAIN_TAG: u64 = 0x5348_4144_4F57_0001;
const RUST_READ_TIMEOUT_MARGIN_MS: u64 = 5_000;

/// Configuration for initializing an in-process [`DirectBenchSession`].
#[derive(Debug, Clone)]
pub struct DirectSessionConfig {
    /// Strict numeric loopback endpoint of the active inference server.
    pub endpoint: LoopbackEndpoint,
    /// Default 6-stage ablation stage configured on the composite board.
    pub ablation_stage: ShadowAblationStage,
    /// When `true`, attaches a live `Runtime` for single-commit execution and `0x0403` replay.
    pub attach_runtime: bool,
    /// Benchmark evaluation tier (`EvaluationTier::BaseVanilla` or `EvaluationTier::FullStack`).
    pub evaluation_tier: EvaluationTier,
    /// When `true`, initializes a calibrated [`PublicStreamArbiter`] for opt-in `2_arb` turns.
    pub enable_arbiter: bool,
    /// Loopback TCP connect timeout in milliseconds.
    pub connect_timeout_ms: u64,
    /// Loopback TCP read timeout in milliseconds (`> turn_deadline_ms`).
    pub read_timeout_ms: u64,
    /// Per-turn deadline budget in milliseconds.
    pub turn_deadline_ms: u64,
}

/// Maximum permitted per-turn timeout in seconds (`86,400 s` = 24 hours), ensuring exact
/// `u32` millisecond conversion and strict `turn_deadline_ms < read_timeout_ms`.
pub const MAX_TURN_TIMEOUT_SEC: f64 = 86_400.0;

/// Computes `(turn_deadline_ms, read_timeout_ms)` maintaining `turn_deadline_ms < read_timeout_ms`.
///
/// # Errors
/// Returns an error if `turn_timeout_sec` is non-positive, non-finite, or exceeds
/// [`MAX_TURN_TIMEOUT_SEC`].
pub fn compute_timeout_contract(turn_timeout_sec: f64) -> Result<(u64, u64), String> {
    if !turn_timeout_sec.is_finite()
        || turn_timeout_sec <= 0.0
        || turn_timeout_sec > MAX_TURN_TIMEOUT_SEC
    {
        return Err(format!(
            "turn_timeout_sec must be finite and in (0, {MAX_TURN_TIMEOUT_SEC}]"
        ));
    }
    let deadline_ms = ((turn_timeout_sec * 1_000.0).round() as u64).max(1_000);
    let read_ms = deadline_ms.saturating_add(RUST_READ_TIMEOUT_MARGIN_MS);
    Ok((deadline_ms, read_ms))
}

/// Typed request parameters for one direct public `Shadow` x `Llama` turn.
#[derive(Debug, Clone)]
pub struct PublicTurnParams {
    /// Logical model alias sent on the wire.
    pub model: String,
    /// Wire dialect (`OpenAiChatCompletions` or `NativeCompletion`).
    pub dialect: WireDialect,
    /// Per-turn ablation stage override (`None` uses session default).
    pub ablation_stage: Option<ShadowAblationStage>,
    /// Optional system prompt text.
    pub system_prompt: Option<String>,
    /// Public user prompt text.
    pub user_prompt: String,
    /// Maximum output tokens (`n_predict` / `max_tokens`).
    pub max_tokens: u32,
    /// Integer temperature in thousandths (`0` = deterministic greedy).
    pub temperature_milli: u32,
    /// Optional deterministic RNG seed.
    pub seed: Option<u32>,
    /// Shared public server KV slot identifier.
    pub shared_kv_slot_id: u32,
    /// When `true`, commits the surviving frontier once into the attached `Runtime`.
    pub commit_runtime: bool,
    /// Logical wall-clock seconds passed to the runtime step.
    pub now_unix_sec: u64,
    /// Optional `Anchor` fragment mounted in `Stage >= 2`.
    pub anchor: Option<String>,
    /// Optional `Pull` fragment mounted in `Stage >= 2`.
    pub pull: Option<String>,
    /// Optional `Deny` fragment mounted in `Stage >= 2`.
    pub deny: Option<String>,
    /// Explicit opt-in flag enabling [`PublicStreamArbiter`] (Default-Deny `false`).
    pub use_arbiter: bool,
    /// Explicit opt-in `top_logprobs` request (`0` = disabled Default-Deny; `<= 20`).
    pub top_logprobs: u8,
    /// Optional anonymous public host-axis snapshot (`None` = `Lacuna::Unobserved`).
    pub host_axis: Option<PublicHostAxisSnapshot>,
    /// When `true`, autonomously expands bounded public retained cold leaves into `DynamicTail`.
    pub retained_auto_expand: bool,
    /// When `true`, includes buffered active-leaf public records in autonomous expansion.
    pub include_active_retained_leaf: bool,
    /// Maximum public cold leaves expanded per turn (`<= 4`).
    pub retained_max_leaves: usize,
}

impl PublicTurnParams {
    /// Constructs a fail-closed default public turn (`top_logprobs = 0`, `use_arbiter = false`).
    #[must_use]
    pub fn new_chat(model: impl Into<String>, user_prompt: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            dialect: WireDialect::OpenAiChatCompletions,
            ablation_stage: None,
            system_prompt: None,
            user_prompt: user_prompt.into(),
            max_tokens: 160,
            temperature_milli: 0,
            seed: Some(42),
            shared_kv_slot_id: 0,
            commit_runtime: false,
            now_unix_sec: 1_000,
            anchor: None,
            pull: None,
            deny: None,
            use_arbiter: false,
            top_logprobs: 0,
            host_axis: None,
            retained_auto_expand: false,
            include_active_retained_leaf: false,
            retained_max_leaves: 4,
        }
    }
}

/// Non-crashing outcome of one direct public `Shadow` x `Llama` turn.
#[derive(Debug, Clone)]
pub struct PublicTurnOutcome {
    /// `true` when the turn completed without wire, arbiter, or transport error.
    pub ok: bool,
    /// Public response text (`""` on error).
    pub text: String,
    /// Parsed unified NDJSON telemetry JSON object (`None` on error).
    pub telemetry: Option<JsonValue>,
    /// Structured partial failure telemetry (`Some` on failed inference attempt).
    pub partial_telemetry: Option<JsonValue>,
    /// Strictly public `4^d` retained archive counters (`INV-09` safe).
    pub retained_stats: PublicRetainedStatsSnapshot,
    /// Structured error summary string (`None` on success).
    pub error: Option<String>,
    /// Structured error classification label (`None` on success).
    pub error_kind: Option<&'static str>,
    /// Structured arbiter abort reason label (`None` if not arbiter-aborted).
    pub abort_reason: Option<String>,
    /// Effective `top_logprobs` sent on the wire (`Some` once request validation succeeds).
    pub top_logprobs_effective: Option<u8>,
}

/// Strictly non-secret metadata returned by one isolated confined diagnostic turn (`INV-09`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConfinedDiagOutcome {
    /// Dedicated local slot identifier exercised by the confined turn.
    pub slot_id: u32,
    /// `true` iff the physical server KV slot was synchronously erased (`!kv_tainted_by_confined`).
    pub slot_erased: bool,
    /// Wall-clock duration in milliseconds reported by the sidecar client.
    pub elapsed_ms: u64,
}

/// Public record appended into the `4^d` `PublicRetainedStore` during Track C-Base schedules.
#[derive(Debug, Clone)]
pub struct RetainedAppendRecord {
    /// Public UTF-8 record text.
    pub text: String,
    /// Scope key (`0` for unscoped facts; non-zero for tracked constraints/revocations).
    pub scope_key: u64,
    /// Monotonic generation within `scope_key`.
    pub generation: u64,
    /// Record kind (`Fact`, `Constraint`, or `RevocationTombstone`).
    pub kind: RetainedRecordKind,
    /// Monotonic span identifier.
    pub span_id: u64,
    /// Logical epoch identifier.
    pub epoch: u64,
}

/// Parses an ASCII Track C record kind string into [`RetainedRecordKind`].
///
/// # Errors
/// Fails closed on any unrecognized kind label.
pub fn parse_retained_kind(raw: &str) -> Result<RetainedRecordKind, String> {
    match raw {
        "fact" => Ok(RetainedRecordKind::Fact),
        "constraint" => Ok(RetainedRecordKind::Constraint),
        "revocation_tombstone" => Ok(RetainedRecordKind::RevocationTombstone),
        other => Err(format!("invalid_retained_kind: {other}")),
    }
}

/// Runs the offline WASM-clean [`ShadowBoardSandboxTarget`] self-check contract directly in-process.
///
/// # Errors
/// Returns an error if constructing the sandbox target or parsing its JSON report fails.
pub fn run_sandbox_self_check() -> Result<(bool, JsonValue), String> {
    let mut target = ShadowBoardSandboxTarget::new(ShadowAblationStage::FullTreeSearch)
        .map_err(|e| format!("sandbox target init failed: {e:?}"))?;
    let report = run_app_sandbox_contract(&mut target, SandboxContractConfig::default());
    let rep_json = parse_json(&format_sandbox_contract_report_json(&report))?;
    Ok((report.passed, rep_json))
}

/// Serializes a strictly public [`PublicRetainedStatsSnapshot`] into JSON primitives (`INV-09`).
#[must_use]
pub fn retained_stats_to_json(stats: &PublicRetainedStatsSnapshot) -> JsonValue {
    let mut obj = BTreeMap::new();
    obj.insert(
        "total_nodes_stored".to_string(),
        JsonValue::from_u64(stats.total_nodes_stored),
    );
    obj.insert(
        "cold_leaf_count".to_string(),
        JsonValue::from_u64(stats.cold_leaf_count),
    );
    obj.insert(
        "folded_rollup_nodes".to_string(),
        JsonValue::from_u64(stats.folded_rollup_nodes),
    );
    obj.insert(
        "active_leaf_records".to_string(),
        JsonValue::Int(i64::from(stats.active_leaf_records)),
    );
    obj.insert(
        "total_records_appended".to_string(),
        JsonValue::from_u64(stats.total_records_appended),
    );
    obj.insert(
        "frontier_ref_count".to_string(),
        JsonValue::Int(i64::from(stats.frontier_ref_count)),
    );
    obj.insert(
        "max_active_depth".to_string(),
        JsonValue::Int(i64::from(stats.max_active_depth)),
    );
    obj.insert(
        "active_constraint_scopes".to_string(),
        JsonValue::Int(i64::from(stats.active_constraint_scopes)),
    );
    obj.insert(
        "turn_expanded_nodes".to_string(),
        JsonValue::Int(i64::from(stats.turn_expanded_nodes)),
    );
    obj.insert(
        "turn_admitted_slots".to_string(),
        JsonValue::Int(i64::from(stats.turn_admitted_slots)),
    );
    obj.insert(
        "turn_filtered_out_records".to_string(),
        JsonValue::Int(i64::from(stats.turn_filtered_out_records)),
    );
    JsonValue::Object(obj)
}

/// Serializes an optional [`PublicHostAxisSnapshot`] into JSON primitives preserving `None` as
/// `null` (`Lacuna::Unobserved`).
#[must_use]
pub fn host_axis_to_json(axis: Option<&PublicHostAxisSnapshot>) -> JsonValue {
    let Some(ax) = axis else {
        return JsonValue::Null;
    };
    let mut obj = BTreeMap::new();
    obj.insert(
        "host_headroom_q7".to_string(),
        ax.observed_headroom_q7
            .map_or(JsonValue::Null, |v| JsonValue::Int(i64::from(v))),
    );
    obj.insert(
        "host_pressured".to_string(),
        JsonValue::Bool(ax.any_observed_pressure),
    );
    obj.insert(
        "host_ceiling_or_fault".to_string(),
        JsonValue::Bool(ax.ceiling_or_fault),
    );
    obj.insert(
        "host_device_mem_used_mib".to_string(),
        ax.device_mem_used_mib
            .map_or(JsonValue::Null, |v| JsonValue::Int(i64::from(v))),
    );
    obj.insert(
        "host_device_mem_total_mib".to_string(),
        ax.device_mem_total_mib
            .map_or(JsonValue::Null, |v| JsonValue::Int(i64::from(v))),
    );
    obj.insert(
        "host_temp_c".to_string(),
        ax.host_temp_c
            .map_or(JsonValue::Null, |v| JsonValue::Int(i64::from(v))),
    );
    obj.insert(
        "host_ram_used_mib".to_string(),
        ax.ram_used_mib
            .map_or(JsonValue::Null, |v| JsonValue::Int(i64::from(v))),
    );
    obj.insert(
        "host_ram_total_mib".to_string(),
        ax.ram_total_mib
            .map_or(JsonValue::Null, |v| JsonValue::Int(i64::from(v))),
    );
    JsonValue::Object(obj)
}

/// Samples live host telemetry via a [`HostTelemetryPort`] and projects it onto an optional
/// [`PublicHostAxisSnapshot`], returning `None` when completely unobserved (`Lacuna::Unobserved`).
#[must_use]
pub fn sample_live_host_axis(
    port: &dyn HostTelemetryPort,
) -> (HostResourceSample, Option<PublicHostAxisSnapshot>) {
    let sample = port.sample_host_resources().normalize();
    if sample.is_unobserved() {
        return (sample, None);
    }
    (sample, Some(sample.to_public_host_axis_snapshot()))
}

fn classify_kit_error_kind(err: &KitError) -> TurnErrorKind {
    match err {
        KitError::Llama(LlamaClientError::ContextOverflow { .. }) => TurnErrorKind::ContextOverflow,
        KitError::Llama(LlamaClientError::FailClosedAborted) => TurnErrorKind::ArbiterAborted,
        KitError::Llama(LlamaClientError::TurnDeadlineExceeded) => {
            TurnErrorKind::TurnDeadlineExceeded
        }
        KitError::Llama(LlamaClientError::ReadTimeout) => TurnErrorKind::Timeout,
        KitError::Llama(LlamaClientError::RetryBudgetExhausted { .. }) => {
            TurnErrorKind::RetryBudgetExhausted
        }
        KitError::Llama(
            LlamaClientError::InvalidRequest
            | LlamaClientError::DisallowedEndpoint
            | LlamaClientError::ConfinedDialectUnsupported
            | LlamaClientError::InvalidTopology,
        ) => TurnErrorKind::InvalidRequest,
        KitError::Llama(LlamaClientError::Http(_)) => TurnErrorKind::HttpError,
        KitError::Llama(LlamaClientError::Io { .. } | LlamaClientError::Json(_)) => {
            TurnErrorKind::TransportError
        }
        _ => TurnErrorKind::TurnFailed,
    }
}

fn partial_telemetry_to_json(partial: Option<PublicTurnFailureTelemetry>) -> Option<JsonValue> {
    let p = partial?;
    let mut obj = BTreeMap::new();
    obj.insert(
        "attempts".to_string(),
        JsonValue::Int(i64::from(p.attempts)),
    );
    obj.insert(
        "rewinds_performed".to_string(),
        JsonValue::Int(i64::from(p.rewinds_performed)),
    );
    obj.insert(
        "aborted_attempts".to_string(),
        JsonValue::Int(i64::from(p.aborted_attempts)),
    );
    obj.insert(
        "aborted_elapsed_ms".to_string(),
        JsonValue::Int(p.aborted_elapsed_ms as i64),
    );
    obj.insert(
        "transient_retry_count".to_string(),
        JsonValue::Int(i64::from(p.transient_retry_count)),
    );
    obj.insert(
        "transient_retry_elapsed_ms".to_string(),
        JsonValue::Int(p.transient_retry_elapsed_ms as i64),
    );
    obj.insert(
        "total_elapsed_ms".to_string(),
        JsonValue::Int(p.total_elapsed_ms as i64),
    );
    obj.insert(
        "cache_prompt_forced_off".to_string(),
        JsonValue::Bool(p.cache_prompt_forced_off),
    );
    Some(JsonValue::Object(obj))
}

fn new_session_runtime(bp: &GraphBlueprint) -> Result<Runtime, String> {
    Runtime::with_default_lru(
        bp,
        Box::new(NoopStateStore::new()),
        DecayUnitSec::DISABLED,
        WallClockSec::new(1_000),
    )
    .map_err(|e| format!("runtime init failed: {e:?}"))
}

/// Mints a single-use public [`EgressPermit`] from an authentic `Lv.1` `Clearance` for loopback
/// control/diagnostic endpoints (`/health`, `/props`, `/completion`) via `platform/net`.
pub(crate) fn mint_one_public_egress_permit() -> Result<EgressPermit, String> {
    let ast = parse_and_validate_lmnk(SESSION_BLUEPRINT)
        .map_err(|e| format!("blueprint parse failed: {e:?}"))?;
    let blueprint = compile_spec_to_blueprint(
        &ast,
        "bench_session.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .map_err(|e| format!("blueprint compile failed: {e:?}"))?;
    let mut rt = new_session_runtime(&blueprint)?;
    let node = *rt
        .graph()
        .node(PUBLIC_SPACE)
        .ok_or_else(|| "missing_public_space".to_string())?;
    let sig = node.locality_sig_hint;
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b0111,
        read: 0b0111,
        write: 0b0111,
    });
    for obs in input.observations.iter_mut().take(3) {
        *obs = PortObservation {
            locality_sig: sig,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_EXTERIOR,
            policy_tag: 0,
            restrict_mask: 0,
            conflict_q7: 64,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            reserved: 0,
        };
    }
    let telemetry = StaticTelemetrySource::new([1_024, 1_024]);
    let mut budget = StepBudget::new(8);
    let mut out = rt
        .step_space(
            StepRequest {
                focus_id: PUBLIC_SPACE,
                base_input: &input,
                query_sig: sig,
                telemetry: &telemetry,
                hop_budget: &mut budget,
                now_unix_sec: WallClockSec::new(1_001),
            },
            None,
        )
        .map_err(|e| format!("permit clearance step failed: {e:?}"))?;
    let clearance = out
        .decision
        .junctions
        .primary_action_clearance
        .take()
        .ok_or_else(|| "clearance_denied".to_string())?;
    mint_verified_egress_permit(clearance, node.topology_crc32, true)
        .map_err(|e| format!("egress permit mint failed: {e:?}"))
}

/// Direct in-process `liminika-kit` benchmark session (zero IPC, zero external deps).
pub struct DirectBenchSession {
    blueprint: GraphBlueprint,
    mint_rt: Runtime,
    topology_crc32: u32,
    mint_tick: u64,
    default_attach_runtime: bool,
    evaluation_tier: EvaluationTier,
    target: LoopbackTarget,
    session: ShadowRetainedSession,
    blob_store: MemoryBlobStore,
    arbiter: Option<PublicStreamArbiter>,
    client: LlamaSidecarClient<TcpLoopbackTransport>,
    llm_sink: CoalescingEventRing<64>,
    confined_llm_sink: CoalescingEventRing<64>,
}

impl DirectBenchSession {
    /// Initializes a fresh in-process [`DirectBenchSession`] connected strictly to a numeric
    /// loopback endpoint.
    ///
    /// # Errors
    /// Returns an error if blueprint compilation, endpoint conversion, timeout validation, or
    /// store/arbiter setup fails.
    pub fn open(cfg: &DirectSessionConfig) -> Result<Self, String> {
        if cfg.connect_timeout_ms == 0
            || cfg.read_timeout_ms == 0
            || cfg.turn_deadline_ms == 0
            || cfg.connect_timeout_ms > u64::from(u32::MAX)
            || cfg.read_timeout_ms > u64::from(u32::MAX)
            || cfg.turn_deadline_ms > u64::from(u32::MAX)
            || cfg.read_timeout_ms <= cfg.turn_deadline_ms
        {
            return Err("invalid_transport_timeout".to_string());
        }
        if cfg.ablation_stage == ShadowAblationStage::Autonomous {
            return Err("unsupported_autonomous_ablation_stage".to_string());
        }
        let target = cfg.endpoint.to_loopback_target()?;
        let ast = parse_and_validate_lmnk(SESSION_BLUEPRINT)
            .map_err(|e| format!("blueprint parse failed: {e:?}"))?;
        let blueprint = compile_spec_to_blueprint(
            &ast,
            "bench_session.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .map_err(|e| format!("blueprint compile failed: {e:?}"))?;
        let mint_rt = new_session_runtime(&blueprint)?;
        let topology_crc32 = mint_rt
            .graph()
            .node(PUBLIC_SPACE)
            .ok_or_else(|| "missing_public_space".to_string())?
            .topology_crc32;

        let mut board = ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, cfg.ablation_stage)
            .map_err(|e| format!("board init failed: {e:?}"))?;
        if cfg.attach_runtime {
            board = board.with_runtime(new_session_runtime(&blueprint)?, PUBLIC_SPACE);
        }

        let transport_cfg = LoopbackTransportConfig {
            connect_timeout_ms: cfg.connect_timeout_ms,
            read_timeout_ms: cfg.read_timeout_ms,
            turn_deadline_ms: cfg.turn_deadline_ms,
        };
        let axis = AxisId::new(0).ok_or_else(|| "invalid_axis".to_string())?;
        let mut client_cfg = SidecarClientConfig::new(axis);
        client_cfg.latency_config = LatencyPressureConfig::consumer_floor();
        let client = open_loopback_llama_client(transport_cfg, client_cfg, None);

        let retained_store = PublicRetainedStore::new(
            SESSION_RETAINED_DOMAIN_TAG,
            topology_crc32,
            "MIT OR Apache-2.0",
            "liminika-bench",
            RetainedStoreConfig::default(),
        )
        .map_err(|e| format!("public retained store init failed: {e:?}"))?;

        let confined_crc = mint_rt
            .graph()
            .node(CONFINED_SPACE)
            .ok_or_else(|| "missing_confined_space".to_string())?
            .topology_crc32;
        let mut confined_binding = [0u8; 32];
        let _ = NativeAuditedCryptoBackend
            .digest_chunks(
                HashScheme::Blake3,
                &[&confined_crc.to_le_bytes()],
                &mut confined_binding,
            )
            .map_err(|e| format!("confined digest init failed: {e:?}"))?;
        let confined_store = ConfinedRetainedStore::new(
            SESSION_RETAINED_DOMAIN_TAG ^ 0x0000_0000_0000_00FF,
            confined_binding,
            RetainedStoreConfig::default(),
        )
        .map_err(|e| format!("confined retained store init failed: {e:?}"))?;

        let session = ShadowRetainedSession::new(board, retained_store, Some(confined_store));
        let arbiter = if cfg.enable_arbiter {
            let topo = default_stream_arbiter_topology()
                .map_err(|e| format!("arbiter topology init failed: {e:?}"))?;
            let arb = PublicStreamArbiter::new(
                topo,
                default_stream_arbiter_policy(),
                PublicArbiterSession {
                    config: ArbiterConfig::conservative(),
                    base_budget: BudgetHint::nominal(2_048, 2_048, 512),
                    anchor_locality_sig: 0,
                    requests_egress: true,
                },
            )
            .map_err(|e| format!("arbiter init failed: {e:?}"))?;
            Some(arb)
        } else {
            None
        };

        Ok(Self {
            blueprint,
            mint_rt,
            topology_crc32,
            mint_tick: 1_000,
            default_attach_runtime: cfg.attach_runtime,
            evaluation_tier: cfg.evaluation_tier,
            target,
            session,
            blob_store: MemoryBlobStore::new(),
            arbiter,
            client,
            llm_sink: CoalescingEventRing::new(),
            confined_llm_sink: CoalescingEventRing::new(),
        })
    }

    fn step_space_outcome(&mut self, focus_id: SpaceId) -> Result<StepOutcome, String> {
        self.mint_tick = self.mint_tick.saturating_add(1);
        let node = *self
            .mint_rt
            .graph()
            .node(focus_id)
            .ok_or_else(|| "missing_target_space_node".to_string())?;
        let sig = node.locality_sig_hint;
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b0111,
            read: 0b0111,
            write: 0b0111,
        });
        for obs in input.observations.iter_mut().take(3) {
            *obs = PortObservation {
                locality_sig: sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_EXTERIOR,
                policy_tag: 0,
                restrict_mask: 0,
                conflict_q7: 64,
                deficit_q7: 0,
                confidence_q7: Q7_MAX,
                obs_flags: 0,
                age_epochs: AgeEpochs::ZERO,
                reserved: 0,
            };
        }
        let telemetry = StaticTelemetrySource::new([1_024, 1_024]);
        let mut budget = StepBudget::new(8);
        self.mint_rt
            .step_space(
                StepRequest {
                    focus_id,
                    base_input: &input,
                    query_sig: sig,
                    telemetry: &telemetry,
                    hop_budget: &mut budget,
                    now_unix_sec: WallClockSec::new(self.mint_tick),
                },
                None,
            )
            .map_err(|e| format!("clearance step failed: {e:?}"))
    }

    /// Captures the current strictly public `4^d` retained archive statistics (`INV-09` safe).
    #[must_use]
    pub fn public_retained_stats(&self) -> PublicRetainedStatsSnapshot {
        self.session.public_retained_stats()
    }

    /// Resets the public session, board, runtime attachment, and optional arbiter cleanly.
    ///
    /// # Errors
    /// Returns an error if re-attaching a fresh `Runtime` fails.
    pub fn reset(&mut self, reattach_runtime: Option<bool>) -> Result<(), String> {
        let reattach = reattach_runtime.unwrap_or(self.default_attach_runtime);
        if reattach {
            let fresh = Some((new_session_runtime(&self.blueprint)?, PUBLIC_SPACE));
            reset_shadow_llama_public_retained_session(&mut self.session, &mut self.client, fresh);
        } else {
            reset_shadow_llama_public_retained_session(&mut self.session, &mut self.client, None);
            self.session.replace_runtime(None);
        }
        if let Some(arb) = self.arbiter.as_mut() {
            arb.reset_for_new_turn();
            arb.upward_mut().clear_deny_terms();
        }
        Ok(())
    }

    /// Erases a public server KV slot via authentic `Lv.1` `Clearance` -> `EgressPermit`.
    ///
    /// # Errors
    /// Returns an error on clearance denial or HTTP erase failure.
    pub fn erase_slot(&mut self, slot_id: u32) -> Result<u16, String> {
        let mut step_out = self.step_space_outcome(PUBLIC_SPACE)?;
        let clearance = step_out
            .decision
            .junctions
            .primary_action_clearance
            .take()
            .ok_or_else(|| "clearance_denied".to_string())?;
        erase_shadow_llama_public_retained_kv_slot(
            &mut self.session,
            &mut self.client,
            self.target,
            slot_id,
            clearance,
            self.topology_crc32,
            &mut self.llm_sink,
        )
        .map_err(|e| format!("erase_slot failed: {e:?}"))
    }

    /// Resets the session and synchronously erases public KV slot `0`.
    ///
    /// # Errors
    /// Propagates reset or slot-erase failure.
    pub fn reset_and_erase_slot0(&mut self) -> Result<(), String> {
        self.reset(Some(true))?;
        let _ = self.erase_slot(0)?;
        Ok(())
    }

    /// Appends one public record into `PublicRetainedStore` backed by in-memory `MemoryBlobStore`.
    ///
    /// # Errors
    /// Propagates retained store append errors.
    pub fn append_retained(&mut self, rec: &RetainedAppendRecord) -> Result<usize, String> {
        let refs = self
            .session
            .append_public_retained_record(
                RetainedRecordInput {
                    span_id: rec.span_id,
                    epoch: rec.epoch,
                    kind: rec.kind,
                    scope_key: rec.scope_key,
                    generation: rec.generation,
                    payload: rec.text.as_bytes(),
                },
                &self.blob_store,
                &NativeAuditedCryptoBackend,
                None,
            )
            .map_err(|e| format!("retained_append failed: {e:?}"))?;
        Ok(refs.len())
    }

    /// Flushes the active public retained leaf to `MemoryBlobStore`, triggering `4^d` cascade folds.
    ///
    /// # Errors
    /// Propagates retained store flush errors.
    pub fn flush_retained(&mut self) -> Result<usize, String> {
        let refs = self
            .session
            .flush_public_retained_leaf(&self.blob_store, &NativeAuditedCryptoBackend, None)
            .map_err(|e| format!("retained_flush failed: {e:?}"))?;
        Ok(refs.len())
    }

    /// Resets the in-memory `PublicRetainedStore` and `MemoryBlobStore` cleanly.
    ///
    /// # Errors
    /// Returns an error if constructing the fresh store fails.
    pub fn reset_retained(&mut self) -> Result<(), String> {
        let fresh = PublicRetainedStore::new(
            SESSION_RETAINED_DOMAIN_TAG,
            self.topology_crc32,
            "MIT OR Apache-2.0",
            "liminika-bench",
            RetainedStoreConfig::default(),
        )
        .map_err(|e| format!("reset_retained init failed: {e:?}"))?;
        self.session.reset_public_retained(fresh);
        self.blob_store = MemoryBlobStore::new();
        Ok(())
    }

    /// Executes one public `Shadow` x `Llama` turn without panicking, recording honest failure
    /// telemetry and strictly public `PublicRetainedStatsSnapshot` counters.
    pub fn execute_public_turn(&mut self, params: &PublicTurnParams) -> PublicTurnOutcome {
        let fail_plain = |msg: String, kind: TurnErrorKind, stats: PublicRetainedStatsSnapshot| {
            PublicTurnOutcome {
                ok: false,
                text: String::new(),
                telemetry: None,
                partial_telemetry: None,
                retained_stats: stats,
                error: Some(msg),
                error_kind: Some(kind.as_str()),
                abort_reason: None,
                top_logprobs_effective: None,
            }
        };

        let base_stats = self.session.public_retained_stats();
        if params.top_logprobs > 20 {
            return fail_plain(
                "invalid_top_logprobs".to_string(),
                TurnErrorKind::InvalidRequest,
                base_stats,
            );
        }
        if params.retained_max_leaves > 4 {
            return fail_plain(
                "invalid_retained_max_leaves".to_string(),
                TurnErrorKind::InvalidRequest,
                base_stats,
            );
        }
        if params.use_arbiter && self.arbiter.is_none() {
            return fail_plain(
                "arbiter_not_configured".to_string(),
                TurnErrorKind::InvalidRequest,
                base_stats,
            );
        }
        if let Err(e) = self.evaluation_tier.validate_turn_inputs(0, 0) {
            return fail_plain(format!("{e:?}"), TurnErrorKind::InvalidRequest, base_stats);
        }

        let mut input = ShadowLlamaTurnInput::new_chat(
            self.target,
            PublicText::new(params.model.as_str()),
            PublicText::new(params.user_prompt.as_str()),
        )
        .with_dialect(params.dialect);
        input.request.system_prompt = params.system_prompt.as_deref().map(PublicText::new);
        input.request.max_tokens = params.max_tokens;
        input.request.top_logprobs = params.top_logprobs;
        input.request.seed = params.seed;
        input = match input.with_temperature_milli(params.temperature_milli) {
            Ok(v) => v,
            Err(e) => {
                return fail_plain(format!("{e:?}"), TurnErrorKind::InvalidRequest, base_stats);
            }
        };
        input.ablation_stage = params.ablation_stage;
        input.shared_kv_slot_id = params.shared_kv_slot_id;
        input.commit_runtime = params.commit_runtime;
        input.now_unix_sec = params.now_unix_sec;
        if let Some(ax) = params.host_axis {
            if let Err(e) = ax.validate() {
                return fail_plain(format!("{e:?}"), TurnErrorKind::InvalidRequest, base_stats);
            }
            input.host_axis = Some(ax);
        }
        if let Some(raw) = params.anchor.as_deref() {
            match ShadowLaneFragment::parse_public(raw) {
                Ok(f) => input.anchor = Some(f),
                Err(e) => {
                    return fail_plain(format!("{e:?}"), TurnErrorKind::InvalidRequest, base_stats);
                }
            }
        }
        if let Some(raw) = params.pull.as_deref() {
            match ShadowLaneFragment::parse_public(raw) {
                Ok(f) => input.pull = Some(f),
                Err(e) => {
                    return fail_plain(format!("{e:?}"), TurnErrorKind::InvalidRequest, base_stats);
                }
            }
        }
        if let Some(raw) = params.deny.as_deref() {
            match ShadowLaneFragment::parse_public(raw) {
                Ok(f) => input.deny = Some(f),
                Err(e) => {
                    return fail_plain(format!("{e:?}"), TurnErrorKind::InvalidRequest, base_stats);
                }
            }
        }

        let mut turn_expanded_nodes = 0u16;
        let mut turn_filtered_out = 0u32;
        if params.retained_auto_expand {
            match self.session.expand_public_retained_autonomous(
                params.retained_max_leaves,
                params.include_active_retained_leaf,
                &self.blob_store,
                &BaseArtifactPolicy::RequireContentHash,
                &NativeAuditedCryptoBackend,
                &NativeAuditedCryptoBackend,
            ) {
                Ok(exp) => {
                    turn_expanded_nodes =
                        u16::try_from(exp.expansion.expanded_node_refs.len()).unwrap_or(u16::MAX);
                    turn_filtered_out =
                        u32::try_from(exp.expansion.filtered_out_count).unwrap_or(u32::MAX);
                    input.retained_slots.extend(exp.slots);
                }
                Err(e) => {
                    return fail_plain(format!("{e:?}"), TurnErrorKind::TurnFailed, base_stats);
                }
            }
        }

        let retained_stats = self.session.public_retained_stats().with_turn_expansion(
            turn_expanded_nodes,
            u16::try_from(input.retained_slots.len()).unwrap_or(u16::MAX),
            turn_filtered_out,
        );

        let mut step_out = match self.step_space_outcome(PUBLIC_SPACE) {
            Ok(s) => s,
            Err(e) => return fail_plain(e, TurnErrorKind::TurnFailed, retained_stats),
        };
        let Some(clearance) = step_out.decision.junctions.primary_action_clearance.take() else {
            return fail_plain(
                "clearance_denied".to_string(),
                TurnErrorKind::TurnFailed,
                retained_stats,
            );
        };
        let arb_opt = if params.use_arbiter {
            self.arbiter.as_mut()
        } else {
            None
        };
        self.client.clear_public_failure_telemetry();
        let outcome = match execute_shadow_llama_public_retained_turn(
            &mut self.session,
            &mut self.client,
            arb_opt,
            &input,
            ShadowLlamaCallContext {
                provider: &NullContextProvider,
                clearance,
                topology_crc32: self.topology_crc32,
            },
            &mut self.llm_sink,
        ) {
            Ok(o) => o,
            Err(err) => {
                let kind = classify_kit_error_kind(&err);
                let partial = if matches!(err, KitError::Llama(_)) {
                    self.client.last_public_failure_telemetry()
                } else {
                    None
                };
                let abort_reason = partial
                    .and_then(|p| p.abort_reason.as_ascii_label())
                    .map(str::to_string);
                return PublicTurnOutcome {
                    ok: false,
                    text: String::new(),
                    telemetry: None,
                    partial_telemetry: partial_telemetry_to_json(partial),
                    retained_stats,
                    error: Some(format!("{err:?}")),
                    error_kind: Some(kind.as_str()),
                    abort_reason,
                    top_logprobs_effective: Some(params.top_logprobs),
                };
            }
        };

        let mut tel = UnifiedLlamaTurnTelemetry::new(&outcome)
            .with_evaluation_tier(self.evaluation_tier)
            .with_retained_stats(&retained_stats);
        if let Some(ref ax) = params.host_axis {
            tel = tel.with_host_axis(ax);
        }
        let tel_str = format_unified_llama_turn_ndjson(&tel);
        let parsed_tel = match parse_json(&tel_str) {
            Ok(v) => v,
            Err(e) => {
                return fail_plain(
                    format!("telemetry_json_parse_failed: {e}"),
                    TurnErrorKind::TurnFailed,
                    retained_stats,
                );
            }
        };
        PublicTurnOutcome {
            ok: true,
            text: outcome.inference.text,
            telemetry: Some(parsed_tel),
            partial_telemetry: None,
            retained_stats,
            error: None,
            error_kind: None,
            abort_reason: None,
            top_logprobs_effective: Some(params.top_logprobs),
        }
    }

    /// Executes one isolated confined native `/completion` diagnostic turn with synchronous slot
    /// erase and returns strictly non-secret metadata (`INV-09`).
    ///
    /// # Errors
    /// Returns an error on empty canary, clearance denial, or sidecar/erase failure.
    pub fn execute_confined_diag_turn(
        &mut self,
        model: &str,
        canary_prompt: &str,
        slot_id: u32,
        max_tokens: u32,
        seed: Option<u32>,
        temperature_milli: u32,
    ) -> Result<ConfinedDiagOutcome, String> {
        if canary_prompt.is_empty() {
            return Err("empty_canary_prompt".to_string());
        }
        let mut req = LoopbackConfinedRequest::new(
            self.target,
            WireDialect::NativeCompletion,
            PublicText::new(model),
            ConfinedText::new(canary_prompt),
        )
        .with_temperature_milli(temperature_milli)
        .map_err(|e| format!("confined request init failed: {e:?}"))?;
        req.max_tokens = max_tokens;
        req.top_logprobs = 0;
        req.dedicated_slot_id = Some(slot_id);
        req.seed = seed;

        let mut step_out = self.step_space_outcome(CONFINED_SPACE)?;
        let clearance = step_out
            .decision
            .junctions
            .primary_action_clearance
            .take()
            .ok_or_else(|| "clearance_denied".to_string())?;
        let confined_crc32 = self
            .mint_rt
            .graph()
            .node(CONFINED_SPACE)
            .ok_or_else(|| "missing_confined_space".to_string())?
            .topology_crc32;
        let mut sig = ObservationSignal::unobserved(0xC0FF_EE01);
        sig.policy_tag = POLICY_TAG_SECRET;
        let root_spec = LocalFrameSpec {
            scope_masks: ScopeMasks {
                focal: 1,
                read: 1,
                write: 0,
            },
            signal: sig,
            base_cost: 8,
            is_required_guard: false,
            is_vetoed: false,
            is_masked: false,
            weak_evidence: false,
        };
        let now_unix_sec = self.mint_tick;
        let (_plan, turn_res) = execute_shadow_llama_confined_retained_turn(
            &mut self.session,
            &mut self.client,
            ShadowLlamaConfinedInput {
                root_spec: &root_spec,
                children: &[],
                request: &req,
                commit_target: None,
                now_unix_sec,
            },
            ShadowLlamaCallContext {
                provider: &NullContextProvider,
                clearance,
                topology_crc32: confined_crc32,
            },
            &mut self.confined_llm_sink,
        )
        .map_err(|e| format!("confined_diag_turn failed: {e:?}"))?;
        let outcome = ConfinedDiagOutcome {
            slot_id,
            slot_erased: !turn_res.kv_tainted_by_confined,
            elapsed_ms: u64::from(turn_res.elapsed_ms),
        };
        drop(turn_res);
        Ok(outcome)
    }

    /// Runs off-timer `0x0403` deterministic Level-1 replay verification over committed steps.
    ///
    /// # Errors
    /// Returns an error if replay verification itself fails.
    pub fn verify_replay(&self) -> Result<JsonValue, String> {
        let rep = verify_board_level1_replay(&self.blueprint, self.session.board())
            .map_err(|e| format!("verify_replay failed: {e:?}"))?;
        let mut obj = BTreeMap::new();
        obj.insert("ok".to_string(), JsonValue::Bool(true));
        obj.insert(
            "matched".to_string(),
            JsonValue::Bool(rep.deterministic_match),
        );
        obj.insert(
            "steps_checked".to_string(),
            JsonValue::Int(rep.steps_replayed as i64),
        );
        obj.insert(
            "first_divergence_step".to_string(),
            rep.first_divergence
                .map_or(JsonValue::Null, |c| JsonValue::Int(c.step_index as i64)),
        );
        Ok(JsonValue::Object(obj))
    }
}
