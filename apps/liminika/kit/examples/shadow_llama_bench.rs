// name: apps/liminika/kit/examples/shadow_llama_bench.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thin stdin/stdout JSON-Lines production driver calling official `liminika-kit` public APIs
//! (`0` float, `0` external crates, `0 std::net`, `0 std::fs`, `0 std::time`,
//! `0 std::process::Command`, `0` panics/unwraps).
//!
//! One-shot CLI entrypoint:
//! - `--resolve-env [--config <path>] [--home-dir <path>] [--data-dir <path>]`
//!   `[--state-dir <path>] [--models-dir <path>] [--model-path <path>] [--inference-bin <path>]`
//!   collects an [`EnvironmentSnapshot`] strictly at this CLI entrypoint, resolves Layer 1+2 via
//!   `liminika_kit::environment`, emits `{"ok":true,"resolved_paths":{...},"redacted_view":{...}}`
//!   on stdout, and exits. The stdin/stdout JSON-Lines loop uses `0 std::env` and `0 std::fs`.
//!
//! Supported stdin JSON-Lines commands:
//! - `{"cmd":"self_check"}` — runs the offline WASM-clean [`ShadowBoardSandboxTarget`] contract.
//! - `{"cmd":"configure", ...}` — initializes [`ShadowRetainedSession`], optional
//!   [`PublicStreamArbiter`], and loopback [`LlamaSidecarClient`] against a numeric loopback
//!   endpoint.
//! - `{"cmd":"turn", ...}` — runs one public `Shadow` x `Llama` turn via
//!   [`execute_shadow_llama_public_retained_turn`] (supporting `retained_slots`,
//!   `retained_auto_expand`, `expand_retained_digests`, `top_logprobs`, and optional
//!   [`PublicStreamArbiter`]) and emits response text + unified NDJSON telemetry.
//! - `{"cmd":"confined_diag_turn", ...}` — runs one isolated confined native `/completion` turn
//!   with synchronous `/slots/{id}?action=erase` and returns strictly non-secret metadata.
//! - `{"cmd":"retained_append", ...}` — appends one public record into `PublicRetainedStore`.
//! - `{"cmd":"retained_flush"}` — flushes the active public retained leaf to `MemoryBlobStore`.
//! - `{"cmd":"reset_retained"}` — resets the in-memory `PublicRetainedStore` and blob store.
//! - `{"cmd":"reset","reattach_runtime":true}` — resets public session state symmetrically.
//! - `{"cmd":"erase_slot","slot_id":0}` — erases a public server KV slot via `EgressPermit`.
//! - `{"cmd":"verify_replay"}` — runs off-timer `0x0403` [`verify_board_level1_replay`].
//! - `{"cmd":"quit"}` — exits cleanly with status `0`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::io::{self, BufRead, Write};
use std::process::ExitCode;

use liminika_kit::{
    CompositeBranchInput, EnvironmentCliOverrides, EnvironmentError, EnvironmentSlot,
    EnvironmentSnapshot, EvaluationTier, HostPlatform, KitError, MAX_IR_RETAINED_SLOTS,
    PublicHostAxisSnapshot, PublicIrText, RetainedContextSlot, SandboxContractConfig,
    ShadowAblationStage, ShadowBoardSandboxTarget, ShadowCompositeBoard, ShadowLaneFragment,
    ShadowLlamaCallContext, ShadowLlamaConfinedInput, ShadowLlamaTurnInput, ShadowRetainedSession,
    UnifiedLlamaTurnTelemetry, WasmDeterministicCryptoBackend, absolutize_cli_path,
    erase_shadow_llama_public_retained_kv_slot, execute_shadow_llama_confined_retained_turn,
    execute_shadow_llama_public_retained_turn, format_redacted_environment_json,
    format_sandbox_contract_report_json, format_unified_llama_turn_ndjson,
    open_loopback_llama_client, reset_shadow_llama_public_retained_session, resolve_environment,
    run_app_sandbox_contract, verify_board_level1_replay,
};
use liminika_llama::{
    ArbiterConfig, LlamaClientError, LlamaSidecarClient, LoopbackConfinedRequest, LoopbackTarget,
    MAX_DENY_GUARD_TERMS, MAX_DENY_TERM_BYTES, PublicArbiterSession, PublicStreamArbiter,
    PublicTurnFailureTelemetry, SidecarClientConfig, StopSequences, TcpLoopbackTransport,
    WireDialect, default_stream_arbiter_policy, default_stream_arbiter_topology,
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
    StaticTelemetrySource, StepBudget, StepRequest, WallClockSec, compile_spec_to_blueprint,
    default_runtime_bounds, default_runtime_residual, escape_json,
};
use liminika_shadow::{
    ExpansionPolicy, ExternalScoreSlot, LocalFrameSpec, NullContextProvider, ObservationSignal,
};
use liminika_spec::parse_and_validate_lmnk;

const DRIVER_BLUEPRINT: &str = r#"// name: bench_driver.lmnk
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
const DRIVER_RETAINED_DOMAIN_TAG: u64 = 0x5348_4144_4F57_0001;
const MAX_JSON_NESTING: usize = 8;
const MAX_INPUT_LINE_BYTES: usize = 1_048_576;
const MAX_TURN_DEADLINE_MS: u64 = u32::MAX as u64;

#[derive(Debug, Clone)]
enum JVal {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(BTreeMap<String, JVal>),
}

impl JVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Int(n) if *n >= 0 => Some(*n as u64),
            _ => None,
        }
    }

    fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[JVal]> {
        match self {
            Self::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn as_obj(&self) -> Option<&BTreeMap<String, JVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    raw: &'a str,
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(raw: &'a str) -> Self {
        Self {
            raw,
            src: raw.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len()
            && matches!(self.src[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn parse_root_object(&mut self) -> Result<BTreeMap<String, JVal>, &'static str> {
        self.skip_ws();
        let val = self.parse_value(0)?;
        self.skip_ws();
        if self.pos != self.src.len() {
            return Err("trailing_json_bytes");
        }
        match val {
            JVal::Obj(map) => Ok(map),
            _ => Err("root_must_be_object"),
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JVal, &'static str> {
        if depth > MAX_JSON_NESTING {
            return Err("json_depth_exceeded");
        }
        self.skip_ws();
        let b = *self.src.get(self.pos).ok_or("unexpected_eof")?;
        match b {
            b'{' => self.parse_object(depth + 1).map(JVal::Obj),
            b'[' => self.parse_array(depth + 1).map(JVal::Arr),
            b'"' => self.parse_string().map(JVal::Str),
            b't' => self.expect_lit(b"true").map(|()| JVal::Bool(true)),
            b'f' => self.expect_lit(b"false").map(|()| JVal::Bool(false)),
            b'n' => self.expect_lit(b"null").map(|()| JVal::Null),
            b'-' | b'0'..=b'9' => self.parse_int().map(JVal::Int),
            _ => Err("invalid_json_token"),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), &'static str> {
        let end = self.pos.checked_add(lit.len()).ok_or("unexpected_eof")?;
        if self.src.get(self.pos..end) == Some(lit) {
            self.pos = end;
            Ok(())
        } else {
            Err("invalid_json_literal")
        }
    }

    fn parse_int(&mut self) -> Result<i64, &'static str> {
        let start = self.pos;
        if self.src.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        let digit_start = self.pos;
        if self.src.get(self.pos) == Some(&b'0') {
            self.pos += 1;
            if self.src.get(self.pos).is_some_and(u8::is_ascii_digit) {
                return Err("leading_zero_integer");
            }
        } else {
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if self.pos == digit_start {
            return Err("invalid_json_integer");
        }
        if matches!(self.src.get(self.pos), Some(b'.' | b'e' | b'E')) {
            return Err("floats_not_supported");
        }
        let s = &self.raw[start..self.pos];
        s.parse::<i64>().map_err(|_| "integer_overflow")
    }

    fn parse_hex4(&mut self) -> Result<u16, &'static str> {
        let end = self.pos.checked_add(4).ok_or("invalid_unicode_escape")?;
        let slice = self
            .src
            .get(self.pos..end)
            .ok_or("invalid_unicode_escape")?;
        if !slice.iter().all(u8::is_ascii_hexdigit) {
            return Err("invalid_unicode_escape");
        }
        let s = core::str::from_utf8(slice).map_err(|_| "invalid_unicode_escape")?;
        let code = u16::from_str_radix(s, 16).map_err(|_| "invalid_unicode_escape")?;
        self.pos = end;
        Ok(code)
    }

    fn parse_string(&mut self) -> Result<String, &'static str> {
        if self.src.get(self.pos) != Some(&b'"') {
            return Err("expected_quote");
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err("unescaped_control_char");
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.src.get(self.pos).ok_or("unexpected_eof")?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&u1) {
                            if self.src.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err("unpaired_surrogate");
                            }
                            self.pos += 2;
                            let u2 = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return Err("invalid_low_surrogate");
                            }
                            let cp = 0x1_0000u32
                                + (u32::from(u1 - 0xD800) << 10)
                                + u32::from(u2 - 0xDC00);
                            let ch = char::from_u32(cp).ok_or("invalid_unicode_scalar")?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&u1) {
                            return Err("unpaired_low_surrogate");
                        } else {
                            let ch =
                                char::from_u32(u32::from(u1)).ok_or("invalid_unicode_scalar")?;
                            out.push(ch);
                        }
                    }
                    _ => return Err("invalid_escape"),
                }
                continue;
            }
            let ch = self.raw[self.pos..]
                .chars()
                .next()
                .ok_or("unexpected_eof")?;
            out.push(ch);
            self.pos += ch.len_utf8();
        }
        Err("unterminated_string")
    }

    fn parse_array(&mut self, depth: usize) -> Result<Vec<JVal>, &'static str> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.src.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(items);
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.src.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(items);
                }
                _ => return Err("expected_array_delim"),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<BTreeMap<String, JVal>, &'static str> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.src.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(map);
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.src.get(self.pos) != Some(&b':') {
                return Err("expected_colon");
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            if map.insert(key, val).is_some() {
                return Err("duplicate_json_key");
            }
            self.skip_ws();
            match self.src.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(map);
                }
                _ => return Err("expected_object_delim"),
            }
        }
    }
}

enum DriverErr {
    Plain(String),
    TurnFailed {
        error_kind: &'static str,
        http_status: Option<u16>,
        top_logprobs: Option<u8>,
        partial: Option<PublicTurnFailureTelemetry>,
        msg: String,
    },
}

impl From<String> for DriverErr {
    fn from(msg: String) -> Self {
        Self::Plain(msg)
    }
}

fn classify_kit_error_kind(err: &KitError) -> (&'static str, Option<u16>) {
    match err {
        KitError::Llama(LlamaClientError::ContextOverflow { status }) => {
            ("context_overflow", Some(*status))
        }
        KitError::Llama(LlamaClientError::FailClosedAborted) => ("arbiter_aborted", None),
        KitError::Llama(LlamaClientError::TurnDeadlineExceeded) => ("turn_deadline_exceeded", None),
        KitError::Llama(LlamaClientError::ReadTimeout) => ("timeout", None),
        KitError::Llama(LlamaClientError::RetryBudgetExhausted { last_status }) => {
            ("retry_budget_exhausted", Some(*last_status))
        }
        KitError::Llama(LlamaClientError::InvalidRequest) => ("invalid_request", None),
        KitError::Llama(LlamaClientError::Http(liminika_llama::HttpError::HttpStatus {
            status,
        })) => ("http_error", Some(*status)),
        KitError::Llama(LlamaClientError::Http(_)) => ("http_error", None),
        _ => ("turn_failed", None),
    }
}

fn format_partial_telemetry_json(partial: Option<PublicTurnFailureTelemetry>) -> String {
    let Some(p) = partial else {
        return "null".to_string();
    };
    format!(
        concat!(
            "{{\"attempts\":{},\"rewinds_performed\":{},\"aborted_attempts\":{},",
            "\"aborted_elapsed_ms\":{},\"transient_retry_count\":{},",
            "\"transient_retry_elapsed_ms\":{},\"total_elapsed_ms\":{},",
            "\"cache_prompt_forced_off\":{}}}"
        ),
        p.attempts,
        p.rewinds_performed,
        p.aborted_attempts,
        p.aborted_elapsed_ms,
        p.transient_retry_count,
        p.transient_retry_elapsed_ms,
        p.total_elapsed_ms,
        p.cache_prompt_forced_off,
    )
}

struct DriverSession {
    blueprint: GraphBlueprint,
    mint_rt: Runtime,
    topology_crc32: u32,
    mint_tick: u64,
    retained_seq: u64,
    default_attach_runtime: bool,
    evaluation_tier: EvaluationTier,
    target: LoopbackTarget,
    session: ShadowRetainedSession,
    blob_store: MemoryBlobStore,
    arbiter: Option<PublicStreamArbiter>,
    client: LlamaSidecarClient<TcpLoopbackTransport>,
    llm_sink: CoalescingEventRing<64>,
}

impl DriverSession {
    fn open(obj: &BTreeMap<String, JVal>) -> Result<Self, String> {
        let ast = parse_and_validate_lmnk(DRIVER_BLUEPRINT).map_err(|e| format!("{e:?}"))?;
        let blueprint = compile_spec_to_blueprint(
            &ast,
            "bench_driver.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .map_err(|e| format!("{e:?}"))?;
        let mint_rt = new_driver_runtime(&blueprint)?;
        let topology_crc32 = mint_rt
            .graph()
            .node(PUBLIC_SPACE)
            .ok_or_else(|| "missing_public_space".to_string())?
            .topology_crc32;

        let port_u64 = opt_u64(obj, "port")?.unwrap_or(8080);
        let port = u16::try_from(port_u64).map_err(|_| "invalid_port".to_string())?;
        let target = match opt_str(obj, "host")?.unwrap_or("127.0.0.1") {
            "127.0.0.1" => LoopbackTarget::ipv4_loopback(port),
            "::1" | "[::1]" => LoopbackTarget::ipv6_loopback(port),
            _ => return Err("non_loopback_host".to_string()),
        }
        .map_err(|e| format!("{e:?}"))?;

        let stage_code = opt_u64(obj, "ablation_stage")?.unwrap_or(2);
        let stage = u8::try_from(stage_code)
            .ok()
            .and_then(ShadowAblationStage::from_code)
            .filter(|s| *s != ShadowAblationStage::Autonomous)
            .ok_or_else(|| "invalid_ablation_stage".to_string())?;

        let attach_rt = opt_bool(obj, "attach_runtime")?.unwrap_or(true);
        let evaluation_tier = match opt_str(obj, "evaluation_tier")? {
            None => EvaluationTier::BaseVanilla,
            Some(raw) => EvaluationTier::parse_ascii_label(raw)
                .ok_or_else(|| "invalid_evaluation_tier".to_string())?,
        };
        let mut board = ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, stage)
            .map_err(|e| format!("{e:?}"))?;
        if attach_rt {
            board = board.with_runtime(new_driver_runtime(&blueprint)?, PUBLIC_SPACE);
        }

        let connect_timeout_ms = opt_u64(obj, "connect_timeout_ms")?.unwrap_or(2_000);
        let read_timeout_ms = opt_u64(obj, "read_timeout_ms")?.unwrap_or(30_000);
        let turn_deadline_ms = opt_u64(obj, "turn_deadline_ms")?.unwrap_or(60_000);
        if connect_timeout_ms == 0
            || read_timeout_ms == 0
            || turn_deadline_ms == 0
            || turn_deadline_ms > MAX_TURN_DEADLINE_MS
        {
            return Err("invalid_transport_timeout".to_string());
        }
        let transport_cfg = LoopbackTransportConfig {
            connect_timeout_ms,
            read_timeout_ms,
            turn_deadline_ms,
        };
        let axis = AxisId::new(0).ok_or_else(|| "invalid_axis".to_string())?;
        let mut client_cfg = SidecarClientConfig::new(axis);
        let mut lat = LatencyPressureConfig::consumer_floor();
        if let Some(v) = opt_u32(obj, "ttft_nominal_ms")? {
            lat.ttft_nominal_ms = v;
        }
        if let Some(v) = opt_u32(obj, "ttft_ceiling_ms")? {
            lat.ttft_ceiling_ms = v;
        }
        if let Some(v) = opt_u32(obj, "itl_nominal_ms")? {
            lat.itl_nominal_ms = v;
        }
        if let Some(v) = opt_u32(obj, "itl_ceiling_ms")? {
            lat.itl_ceiling_ms = v;
        }
        if lat.ttft_nominal_ms > lat.ttft_ceiling_ms || lat.itl_nominal_ms > lat.itl_ceiling_ms {
            return Err("invalid_latency_config".to_string());
        }
        client_cfg.latency_config = lat;
        let client = open_loopback_llama_client(transport_cfg, client_cfg, None);
        let retained_store = PublicRetainedStore::new(
            DRIVER_RETAINED_DOMAIN_TAG,
            topology_crc32,
            "MIT OR Apache-2.0",
            "shadow-llama-bench",
            RetainedStoreConfig::default(),
        )
        .map_err(|e| format!("{e:?}"))?;
        let confined_crc = mint_rt
            .graph()
            .node(CONFINED_SPACE)
            .ok_or_else(|| "missing_confined_space".to_string())?
            .topology_crc32;
        let mut confined_binding = [0u8; 32];
        let _ = WasmDeterministicCryptoBackend
            .digest_chunks(
                HashScheme::Blake3,
                &[&confined_crc.to_le_bytes()],
                &mut confined_binding,
            )
            .map_err(|e| format!("{e:?}"))?;
        let confined_store = ConfinedRetainedStore::new(
            DRIVER_RETAINED_DOMAIN_TAG ^ 0x0000_0000_0000_00FF,
            confined_binding,
            RetainedStoreConfig::default(),
        )
        .map_err(|e| format!("{e:?}"))?;
        let session = ShadowRetainedSession::new(board, retained_store, Some(confined_store));
        let arbiter = if opt_bool(obj, "enable_arbiter")?.unwrap_or(false) {
            let mut arb_cfg = ArbiterConfig::conservative();
            if let Some(v) = opt_u32(obj, "arbiter_entropy_alert_milli_nats")? {
                arb_cfg.entropy_alert_milli_nats = v;
            }
            if let Some(v) = opt_u32(obj, "arbiter_min_margin_milli_nats")? {
                arb_cfg.min_margin_milli_nats = v;
            }
            if let Some(v) = opt_u8(obj, "arbiter_repeat_token_limit")? {
                arb_cfg.repeat_token_limit = v;
            }
            if let Some(v) = opt_u8(obj, "arbiter_whitespace_token_limit")? {
                arb_cfg.whitespace_token_limit = v;
            }
            if let Some(v) = opt_u8(obj, "arbiter_trigger_hold_tokens")? {
                arb_cfg.trigger_hold_tokens = v;
            }
            if let Some(v) = opt_u8(obj, "arbiter_max_rewinds")? {
                arb_cfg.max_rewinds = v;
            }
            let topo = default_stream_arbiter_topology().map_err(|e| format!("{e:?}"))?;
            let arb = PublicStreamArbiter::new(
                topo,
                default_stream_arbiter_policy(),
                PublicArbiterSession {
                    config: arb_cfg,
                    base_budget: BudgetHint::nominal(2_048, 2_048, 512),
                    anchor_locality_sig: 0,
                    requests_egress: true,
                },
            )
            .map_err(|e| format!("{e:?}"))?;
            Some(arb)
        } else {
            None
        };

        Ok(Self {
            blueprint,
            mint_rt,
            topology_crc32,
            mint_tick: 1_000,
            retained_seq: 0,
            default_attach_runtime: attach_rt,
            evaluation_tier,
            target,
            session,
            blob_store: MemoryBlobStore::new(),
            arbiter,
            client,
            llm_sink: CoalescingEventRing::new(),
        })
    }

    fn step_space_outcome(
        &mut self,
        focus_id: SpaceId,
    ) -> Result<liminika_runtime::StepOutcome, String> {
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
            .map_err(|e| format!("{e:?}"))
    }

    fn step_public_outcome(&mut self) -> Result<liminika_runtime::StepOutcome, String> {
        self.step_space_outcome(PUBLIC_SPACE)
    }

    fn handle_turn(&mut self, obj: &BTreeMap<String, JVal>) -> Result<String, DriverErr> {
        let model = opt_str(obj, "model")?.unwrap_or("local");
        let user_prompt =
            opt_str(obj, "user_prompt")?.ok_or_else(|| "missing_user_prompt".to_string())?;
        let dialect = match opt_str(obj, "dialect")?.unwrap_or("openai_chat") {
            "openai_chat" => WireDialect::OpenAiChatCompletions,
            "native" => WireDialect::NativeCompletion,
            _ => return Err("invalid_dialect".to_string().into()),
        };

        let mut input = ShadowLlamaTurnInput::new_chat(
            self.target,
            PublicText::new(model),
            PublicText::new(user_prompt),
        )
        .with_dialect(dialect);

        if let Some(sys) = opt_str(obj, "system_prompt")? {
            input.request.system_prompt = Some(PublicText::new(sys));
        }
        if let Some(mt) = opt_u32(obj, "max_tokens")? {
            input.request.max_tokens = mt;
        }
        if let Some(temp_milli) = opt_u32(obj, "temperature_milli")? {
            input = input
                .with_temperature_milli(temp_milli)
                .map_err(|e| format!("{e:?}"))?;
        }
        let effective_top_logprobs = parse_turn_top_logprobs(obj)?;
        input.request.top_logprobs = effective_top_logprobs;
        if let Some(seed) = opt_u32(obj, "seed")? {
            input.request.seed = Some(seed);
        }
        if let Some(stops) = parse_stop_sequences(obj, "stop")? {
            input.request.stop = stops;
        }
        if let Some(code) = opt_u64(obj, "ablation_stage")? {
            let stage = u8::try_from(code)
                .ok()
                .and_then(ShadowAblationStage::from_code)
                .filter(|s| *s != ShadowAblationStage::Autonomous)
                .ok_or_else(|| "invalid_ablation_stage".to_string())?;
            input.ablation_stage = Some(stage);
        }
        if let Some(raw) = opt_str(obj, "anchor")? {
            input.anchor =
                Some(ShadowLaneFragment::parse_public(raw).map_err(|e| format!("{e:?}"))?);
        }
        if let Some(raw) = opt_str(obj, "pull")? {
            input.pull = Some(ShadowLaneFragment::parse_public(raw).map_err(|e| format!("{e:?}"))?);
        }
        if let Some(raw) = opt_str(obj, "deny")? {
            input.deny = Some(ShadowLaneFragment::parse_public(raw).map_err(|e| format!("{e:?}"))?);
        }
        if let Some(slot_id) = opt_u32(obj, "shared_kv_slot_id")? {
            input.shared_kv_slot_id = slot_id;
        }
        if let Some(commit) = opt_bool(obj, "commit_runtime")? {
            input.commit_runtime = commit;
        }
        if let Some(ts) = opt_u64(obj, "now_unix_sec")? {
            input.now_unix_sec = ts;
        }
        if let Some(score) = parse_external_score(obj, "root_external_score")? {
            input.root_external_score = score;
        }
        parse_branch_costs(obj, "depth1_costs", &mut input.depth1_branches)?;
        parse_branch_costs(obj, "depth2_costs", &mut input.depth2_branches)?;
        parse_branch_external_deltas(obj, "depth1_external_deltas", &mut input.depth1_branches)?;
        parse_branch_external_deltas(obj, "depth2_external_deltas", &mut input.depth2_branches)?;
        parse_branch_contexts(
            obj,
            "depth1_branch_contexts",
            &mut input.depth1_branch_contexts,
        )?;
        parse_branch_contexts(
            obj,
            "depth2_branch_contexts",
            &mut input.depth2_branch_contexts,
        )?;

        let host_axis = parse_host_axis(obj)?;
        input.host_axis = host_axis;

        // Pre-validate every turn member (`INV-11` atomicity) BEFORE mutating the `0x0405`
        // retained reference ring or stepping the mint runtime.
        let expand_digests = parse_hex_digests(obj, "expand_retained_digests")?;
        let retained_auto_expand = opt_bool(obj, "retained_auto_expand")?.unwrap_or(false);
        let retained_max_leaves = opt_u64(obj, "retained_max_leaves")?.unwrap_or(4);
        if retained_max_leaves > 4 {
            return Err("invalid_retained_max_leaves".to_string().into());
        }
        let include_active_leaf = opt_bool(obj, "include_active_retained_leaf")?.unwrap_or(false);
        let mut explicit_slots = Vec::new();
        parse_retained_slots(obj, "retained_slots", &mut explicit_slots)?;
        parse_deny_guard_terms(obj, "deny_guard_terms", &mut input.deny_guard_terms)?;

        self.evaluation_tier
            .validate_turn_inputs(input.deny_guard_terms.len(), expand_digests.len())
            .map_err(|_| "base_vanilla_forbids_manual_overrides".to_string())?;
        if retained_auto_expand && !expand_digests.is_empty() {
            return Err("conflicting_retained_expand_modes".to_string().into());
        }

        let verify_now = opt_bool(obj, "verify_replay")?.unwrap_or(false);
        if verify_now && (self.session.board().runtime().is_none() || !input.commit_runtime) {
            return Err("verify_replay_requires_attached_commit_runtime"
                .to_string()
                .into());
        }
        let use_arbiter = parse_turn_use_arbiter(obj)?;
        if use_arbiter && self.arbiter.is_none() {
            return Err("arbiter_not_configured".to_string().into());
        }

        let mut turn_expanded_nodes = 0u16;
        let mut turn_filtered_out_records = 0u32;
        if retained_auto_expand {
            let backend = WasmDeterministicCryptoBackend;
            let expansion = self
                .session
                .expand_public_retained_autonomous(
                    retained_max_leaves as usize,
                    include_active_leaf,
                    &self.blob_store,
                    &BaseArtifactPolicy::RequireContentHash,
                    &backend,
                    &backend,
                )
                .map_err(|e| format!("{e:?}"))?;
            turn_expanded_nodes =
                u16::try_from(expansion.expansion.expanded_node_refs.len()).unwrap_or(u16::MAX);
            turn_filtered_out_records =
                u32::try_from(expansion.expansion.filtered_out_count).unwrap_or(u32::MAX);
            input.retained_slots.extend(expansion.slots);
        } else if !expand_digests.is_empty() || include_active_leaf {
            let backend = WasmDeterministicCryptoBackend;
            let expansion = self
                .session
                .expand_public_retained_for_ir(
                    &expand_digests,
                    include_active_leaf,
                    &self.blob_store,
                    &BaseArtifactPolicy::RequireContentHash,
                    &backend,
                    &backend,
                )
                .map_err(|e| format!("{e:?}"))?;
            turn_expanded_nodes =
                u16::try_from(expansion.expansion.expanded_node_refs.len()).unwrap_or(u16::MAX);
            turn_filtered_out_records =
                u32::try_from(expansion.expansion.filtered_out_count).unwrap_or(u32::MAX);
            input.retained_slots.extend(expansion.slots);
        }
        input.retained_slots.extend(explicit_slots);
        let retained_stats = self.session.public_retained_stats().with_turn_expansion(
            turn_expanded_nodes,
            u16::try_from(input.retained_slots.len()).unwrap_or(u16::MAX),
            turn_filtered_out_records,
        );

        let mut step_out = self.step_public_outcome()?;
        let clearance = step_out
            .decision
            .junctions
            .primary_action_clearance
            .take()
            .ok_or_else(|| "clearance_denied".to_string())?;
        let arb_opt = if use_arbiter {
            self.arbiter.as_mut()
        } else {
            None
        };
        self.client.clear_public_failure_telemetry();
        let outcome = execute_shadow_llama_public_retained_turn(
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
        )
        .map_err(|e| {
            let (error_kind, http_status) = classify_kit_error_kind(&e);
            let partial = if matches!(e, KitError::Llama(_)) {
                self.client.last_public_failure_telemetry()
            } else {
                None
            };
            DriverErr::TurnFailed {
                error_kind,
                http_status,
                top_logprobs: Some(effective_top_logprobs),
                partial,
                msg: format!("{e:?}"),
            }
        })?;

        let replay_rep = if verify_now {
            Some(
                verify_board_level1_replay(&self.blueprint, self.session.board())
                    .map_err(|e| format!("{e:?}"))?,
            )
        } else {
            None
        };

        let mut tel = UnifiedLlamaTurnTelemetry::new(&outcome)
            .with_evaluation_tier(self.evaluation_tier)
            .with_retained_stats(&retained_stats);
        if let Some(ref rep) = replay_rep {
            tel = tel.with_replay_report(rep);
        }
        if let Some(ref ax) = host_axis {
            tel = tel.with_host_axis(ax);
        }
        let telemetry_json = format_unified_llama_turn_ndjson(&tel);
        let safe_text = escape_json(&outcome.inference.text);
        Ok(format!(
            "{{\"ok\":true,\"cmd\":\"turn\",\"top_logprobs\":{effective_top_logprobs},\
             \"text\":\"{safe_text}\",\"telemetry\":{telemetry_json}}}"
        ))
    }

    fn handle_confined_diag_turn(
        &mut self,
        obj: &BTreeMap<String, JVal>,
    ) -> Result<String, DriverErr> {
        let model = opt_str(obj, "model")?.unwrap_or("local");
        let canary_prompt =
            opt_str(obj, "canary_prompt")?.ok_or_else(|| "missing_canary_prompt".to_string())?;
        if canary_prompt.is_empty() {
            return Err("empty_canary_prompt".to_string().into());
        }
        let slot_id = opt_u32(obj, "slot_id")?.unwrap_or(0);
        let max_tokens = opt_u32(obj, "max_tokens")?.unwrap_or(16);
        let temp_milli = opt_u32(obj, "temperature_milli")?.unwrap_or(0);
        let seed = opt_u32(obj, "seed")?;
        let now_unix_sec = opt_u64(obj, "now_unix_sec")?.unwrap_or(self.mint_tick);

        let mut req = LoopbackConfinedRequest::new(
            self.target,
            WireDialect::NativeCompletion,
            PublicText::new(model),
            ConfinedText::new(canary_prompt),
        )
        .with_temperature_milli(temp_milli)
        .map_err(|e| format!("{e:?}"))?;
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
            &mut self.llm_sink,
        )
        .map_err(|e| {
            let (error_kind, http_status) = classify_kit_error_kind(&e);
            DriverErr::TurnFailed {
                error_kind,
                http_status,
                top_logprobs: None,
                partial: None,
                msg: format!("{e:?}"),
            }
        })?;
        let slot_erased = !turn_res.kv_tainted_by_confined;
        let elapsed_ms = turn_res.elapsed_ms;
        drop(turn_res);
        Ok(format!(
            "{{\"ok\":true,\"cmd\":\"confined_diag_turn\",\"slot_id\":{slot_id},\
             \"slot_erased\":{slot_erased},\"elapsed_ms\":{elapsed_ms}}}"
        ))
    }

    fn handle_retained_append(&mut self, obj: &BTreeMap<String, JVal>) -> Result<String, String> {
        let text = opt_str(obj, "text")?.ok_or_else(|| "missing_text".to_string())?;
        let scope_key = opt_u64(obj, "scope_key")?.unwrap_or(1);
        let generation = opt_u64(obj, "generation")?.unwrap_or(1);
        let kind = parse_retained_kind(opt_str(obj, "kind")?.unwrap_or("fact"))?;
        let next_seq = self.retained_seq.saturating_add(1);
        let span_id = opt_u64(obj, "span_id")?.unwrap_or(next_seq);
        let epoch = opt_u64(obj, "epoch")?.unwrap_or(next_seq);
        let backend = WasmDeterministicCryptoBackend;
        let refs = self
            .session
            .append_public_retained_record(
                RetainedRecordInput {
                    span_id,
                    epoch,
                    kind,
                    scope_key,
                    generation,
                    payload: text.as_bytes(),
                },
                &self.blob_store,
                &backend,
                None,
            )
            .map_err(|e| format!("{e:?}"))?;
        self.retained_seq = next_seq;
        Ok(format!(
            "{{\"ok\":true,\"cmd\":\"retained_append\",\"persisted_digests\":{}}}",
            format_digest_array(&refs)
        ))
    }

    fn handle_retained_flush(&mut self) -> Result<String, String> {
        let backend = WasmDeterministicCryptoBackend;
        let refs = self
            .session
            .flush_public_retained_leaf(&self.blob_store, &backend, None)
            .map_err(|e| format!("{e:?}"))?;
        Ok(format!(
            "{{\"ok\":true,\"cmd\":\"retained_flush\",\"persisted_digests\":{}}}",
            format_digest_array(&refs)
        ))
    }

    fn handle_reset_retained(&mut self) -> Result<String, String> {
        let fresh = PublicRetainedStore::new(
            DRIVER_RETAINED_DOMAIN_TAG,
            self.topology_crc32,
            "MIT OR Apache-2.0",
            "shadow-llama-bench",
            RetainedStoreConfig::default(),
        )
        .map_err(|e| format!("{e:?}"))?;
        self.session.reset_public_retained(fresh);
        self.blob_store = MemoryBlobStore::new();
        self.retained_seq = 0;
        Ok("{\"ok\":true,\"cmd\":\"reset_retained\"}".to_string())
    }

    fn handle_reset(&mut self, obj: &BTreeMap<String, JVal>) -> Result<String, String> {
        let reattach = opt_bool(obj, "reattach_runtime")?.unwrap_or(self.default_attach_runtime);
        if reattach {
            let fresh = Some((new_driver_runtime(&self.blueprint)?, PUBLIC_SPACE));
            reset_shadow_llama_public_retained_session(&mut self.session, &mut self.client, fresh);
        } else {
            reset_shadow_llama_public_retained_session(&mut self.session, &mut self.client, None);
            self.session.replace_runtime(None);
        }
        if let Some(arb) = self.arbiter.as_mut() {
            arb.reset_for_new_turn();
            arb.upward_mut().clear_deny_terms();
        }
        Ok("{\"ok\":true,\"cmd\":\"reset\"}".to_string())
    }

    fn handle_erase_slot(&mut self, obj: &BTreeMap<String, JVal>) -> Result<String, String> {
        let slot_id = opt_u32(obj, "slot_id")?.unwrap_or(0);
        let mut step_out = self.step_public_outcome()?;
        let clearance = step_out
            .decision
            .junctions
            .primary_action_clearance
            .take()
            .ok_or_else(|| "clearance_denied".to_string())?;
        let status = erase_shadow_llama_public_retained_kv_slot(
            &mut self.session,
            &mut self.client,
            self.target,
            slot_id,
            clearance,
            self.topology_crc32,
            &mut self.llm_sink,
        )
        .map_err(|e| format!("{e:?}"))?;
        Ok(format!(
            "{{\"ok\":true,\"cmd\":\"erase_slot\",\"slot_id\":{slot_id},\"http_status\":{status}}}"
        ))
    }

    fn handle_verify_replay(&self) -> Result<String, String> {
        let rep = verify_board_level1_replay(&self.blueprint, self.session.board())
            .map_err(|e| format!("{e:?}"))?;
        let div = match rep.first_divergence {
            Some(c) => c.step_index.to_string(),
            None => "null".to_string(),
        };
        Ok(format!(
            concat!(
                "{{\"ok\":true,\"cmd\":\"verify_replay\",\"matched\":{},",
                "\"steps_checked\":{},\"first_divergence_step\":{}}}"
            ),
            rep.deterministic_match, rep.steps_replayed, div
        ))
    }
}

fn new_driver_runtime(bp: &GraphBlueprint) -> Result<Runtime, String> {
    Runtime::with_default_lru(
        bp,
        Box::new(NoopStateStore::new()),
        DecayUnitSec::DISABLED,
        WallClockSec::new(1_000),
    )
    .map_err(|e| format!("{e:?}"))
}

fn opt_str<'a>(obj: &'a BTreeMap<String, JVal>, key: &str) -> Result<Option<&'a str>, String> {
    match obj.get(key) {
        None | Some(JVal::Null) => Ok(None),
        Some(v) => v.as_str().map(Some).ok_or_else(|| format!("invalid_{key}")),
    }
}

fn opt_bool(obj: &BTreeMap<String, JVal>, key: &str) -> Result<Option<bool>, String> {
    match obj.get(key) {
        None | Some(JVal::Null) => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| format!("invalid_{key}")),
    }
}

fn opt_u64(obj: &BTreeMap<String, JVal>, key: &str) -> Result<Option<u64>, String> {
    match obj.get(key) {
        None | Some(JVal::Null) => Ok(None),
        Some(v) => v.as_u64().map(Some).ok_or_else(|| format!("invalid_{key}")),
    }
}

fn opt_u32(obj: &BTreeMap<String, JVal>, key: &str) -> Result<Option<u32>, String> {
    match obj.get(key) {
        None | Some(JVal::Null) => Ok(None),
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| format!("invalid_{key}"))?;
            let val = u32::try_from(n).map_err(|_| format!("overflow_{key}"))?;
            Ok(Some(val))
        }
    }
}

fn opt_u16(obj: &BTreeMap<String, JVal>, key: &str) -> Result<Option<u16>, String> {
    match obj.get(key) {
        None | Some(JVal::Null) => Ok(None),
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| format!("invalid_{key}"))?;
            let val = u16::try_from(n).map_err(|_| format!("overflow_{key}"))?;
            Ok(Some(val))
        }
    }
}

fn opt_u8(obj: &BTreeMap<String, JVal>, key: &str) -> Result<Option<u8>, String> {
    match obj.get(key) {
        None | Some(JVal::Null) => Ok(None),
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| format!("invalid_{key}"))?;
            let val = u8::try_from(n).map_err(|_| format!("overflow_{key}"))?;
            Ok(Some(val))
        }
    }
}

fn parse_turn_use_arbiter(obj: &BTreeMap<String, JVal>) -> Result<bool, String> {
    Ok(opt_bool(obj, "use_arbiter")?.unwrap_or(false))
}

fn parse_turn_top_logprobs(obj: &BTreeMap<String, JVal>) -> Result<u8, String> {
    match opt_u8(obj, "top_logprobs")? {
        Some(top_lp) if top_lp <= 20 => Ok(top_lp),
        Some(_) => Err("invalid_top_logprobs".to_string()),
        None => Ok(0),
    }
}

fn parse_branch_costs(
    obj: &BTreeMap<String, JVal>,
    key: &str,
    dst: &mut [Option<CompositeBranchInput>; 4],
) -> Result<(), String> {
    let arr = match obj.get(key) {
        None | Some(JVal::Null) => return Ok(()),
        Some(v) => v.as_arr().ok_or_else(|| format!("invalid_{key}"))?,
    };
    if arr.len() > 4 {
        return Err(format!("too_many_{key}"));
    }
    for (idx, item) in arr.iter().enumerate() {
        if matches!(item, JVal::Null) {
            continue;
        }
        let n = item.as_u64().ok_or_else(|| format!("invalid_{key}"))?;
        let cost = u32::try_from(n).map_err(|_| format!("overflow_{key}"))?;
        dst[idx] = Some(CompositeBranchInput::interior(cost));
    }
    Ok(())
}

fn parse_branch_external_deltas(
    obj: &BTreeMap<String, JVal>,
    key: &str,
    dst: &mut [Option<CompositeBranchInput>; 4],
) -> Result<(), String> {
    let arr = match obj.get(key) {
        None | Some(JVal::Null) => return Ok(()),
        Some(v) => v.as_arr().ok_or_else(|| format!("invalid_{key}"))?,
    };
    if arr.len() > 4 {
        return Err(format!("too_many_{key}"));
    }
    for (idx, item) in arr.iter().enumerate() {
        if matches!(item, JVal::Null) {
            continue;
        }
        let delta_i64 = item.as_i64().ok_or_else(|| format!("invalid_{key}"))?;
        let delta = i32::try_from(delta_i64).map_err(|_| format!("overflow_{key}"))?;
        let branch = dst[idx]
            .as_mut()
            .ok_or_else(|| format!("missing_branch_for_{key}"))?;
        branch.external_score = ExternalScoreSlot {
            delta_cost: delta,
            confidence_q7: 128,
            signal_tag: (idx as u16) + 1,
        };
    }
    Ok(())
}

fn parse_branch_contexts(
    obj: &BTreeMap<String, JVal>,
    key: &str,
    dst: &mut [Option<ShadowLaneFragment>; 4],
) -> Result<(), String> {
    let arr = match obj.get(key) {
        None | Some(JVal::Null) => return Ok(()),
        Some(v) => v.as_arr().ok_or_else(|| format!("invalid_{key}"))?,
    };
    if arr.len() > 4 {
        return Err(format!("too_many_{key}"));
    }
    for (idx, item) in arr.iter().enumerate() {
        if matches!(item, JVal::Null) {
            continue;
        }
        let raw = item.as_str().ok_or_else(|| format!("invalid_{key}"))?;
        dst[idx] = Some(ShadowLaneFragment::parse_public(raw).map_err(|e| format!("{e:?}"))?);
    }
    Ok(())
}

fn parse_external_score(
    obj: &BTreeMap<String, JVal>,
    key: &str,
) -> Result<Option<ExternalScoreSlot>, String> {
    let map = match obj.get(key) {
        None | Some(JVal::Null) => return Ok(None),
        Some(v) => v.as_obj().ok_or_else(|| format!("invalid_{key}"))?,
    };
    let delta_i64 = match map.get("delta_cost") {
        None | Some(JVal::Null) => 0i64,
        Some(v) => v.as_i64().ok_or_else(|| format!("invalid_{key}"))?,
    };
    let delta_cost = i32::try_from(delta_i64).map_err(|_| format!("overflow_{key}"))?;
    let confidence_q7 = opt_u8(map, "confidence_q7")?.unwrap_or(128);
    if confidence_q7 > 128 {
        return Err(format!("overflow_{key}_confidence"));
    }
    let signal_tag = opt_u16(map, "signal_tag")?.unwrap_or(1);
    Ok(Some(ExternalScoreSlot {
        delta_cost,
        confidence_q7,
        signal_tag,
    }))
}

fn parse_stop_sequences(
    obj: &BTreeMap<String, JVal>,
    key: &str,
) -> Result<Option<StopSequences>, String> {
    let arr = match obj.get(key) {
        None | Some(JVal::Null) => return Ok(None),
        Some(v) => v.as_arr().ok_or_else(|| format!("invalid_{key}"))?,
    };
    let mut seqs = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item.as_str().ok_or_else(|| format!("invalid_{key}"))?;
        seqs.push(s.to_string());
    }
    StopSequences::try_new(seqs)
        .map(Some)
        .map_err(|e| format!("{e:?}"))
}

fn parse_retained_kind(raw: &str) -> Result<RetainedRecordKind, String> {
    match raw {
        "fact" => Ok(RetainedRecordKind::Fact),
        "constraint" => Ok(RetainedRecordKind::Constraint),
        "revocation_tombstone" => Ok(RetainedRecordKind::RevocationTombstone),
        _ => Err("invalid_retained_kind".to_string()),
    }
}

fn parse_hex_32(raw: &str) -> Result<[u8; 32], String> {
    let bytes = raw.as_bytes();
    if bytes.len() != 64 {
        return Err("invalid_digest_hex_len".to_string());
    }
    let mut out = [0u8; 32];
    for (idx, chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
        let hi = decode_hex_nibble(chunk[0]).ok_or_else(|| "invalid_digest_hex".to_string())?;
        let lo = decode_hex_nibble(chunk[1]).ok_or_else(|| "invalid_digest_hex".to_string())?;
        out[idx] = (hi << 4) | lo;
    }
    Ok(out)
}

const fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn format_digest_array(refs: &[liminika_runtime::RetainedNodeRef]) -> String {
    let mut out = String::from("[");
    for (idx, item) in refs.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push('"');
        for byte in item.node_blake3 {
            let _ = std::fmt::Write::write_fmt(&mut out, format_args!("{byte:02x}"));
        }
        out.push('"');
    }
    out.push(']');
    out
}

fn parse_hex_digests(obj: &BTreeMap<String, JVal>, key: &str) -> Result<Vec<[u8; 32]>, String> {
    let arr = match obj.get(key) {
        None | Some(JVal::Null) => return Ok(Vec::new()),
        Some(v) => v.as_arr().ok_or_else(|| format!("invalid_{key}"))?,
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item.as_str().ok_or_else(|| format!("invalid_{key}"))?;
        out.push(parse_hex_32(s)?);
    }
    Ok(out)
}

fn parse_retained_slots(
    obj: &BTreeMap<String, JVal>,
    key: &str,
    dst: &mut Vec<RetainedContextSlot>,
) -> Result<(), String> {
    let arr = match obj.get(key) {
        None | Some(JVal::Null) => return Ok(()),
        Some(v) => v.as_arr().ok_or_else(|| format!("invalid_{key}"))?,
    };
    if arr.len() > MAX_IR_RETAINED_SLOTS {
        return Err(format!("too_many_{key}"));
    }
    for item in arr {
        let map = item.as_obj().ok_or_else(|| format!("invalid_{key}"))?;
        let text = opt_str(map, "text")?.ok_or_else(|| format!("missing_{key}_text"))?;
        let scope_key = opt_u64(map, "scope_key")?.unwrap_or(1);
        let generation = opt_u64(map, "generation")?.unwrap_or(1);
        let depth = opt_u8(map, "depth")?.unwrap_or(0);
        let record_kind = parse_retained_kind(opt_str(map, "kind")?.unwrap_or("fact"))?;
        dst.push(RetainedContextSlot {
            scope_key,
            generation,
            depth,
            record_kind,
            content: PublicIrText::new(text),
        });
    }
    Ok(())
}

fn parse_deny_guard_terms(
    obj: &BTreeMap<String, JVal>,
    key: &str,
    dst: &mut Vec<String>,
) -> Result<(), String> {
    let arr = match obj.get(key) {
        None | Some(JVal::Null) => return Ok(()),
        Some(v) => v.as_arr().ok_or_else(|| format!("invalid_{key}"))?,
    };
    if arr.len() > MAX_DENY_GUARD_TERMS {
        return Err(format!("too_many_{key}"));
    }
    for item in arr {
        let s = item
            .as_str()
            .ok_or_else(|| format!("invalid_{key}"))?
            .trim();
        if s.is_empty() || s.len() > MAX_DENY_TERM_BYTES {
            return Err(format!("invalid_{key}_term"));
        }
        dst.push(s.to_string());
    }
    Ok(())
}

fn parse_host_axis(obj: &BTreeMap<String, JVal>) -> Result<Option<PublicHostAxisSnapshot>, String> {
    let hr = opt_u8(obj, "host_headroom_q7")?;
    let pressured = opt_bool(obj, "host_pressured")?;
    let ceiling = opt_bool(obj, "host_ceiling_or_fault")?;
    let device_mem_used = opt_u32(obj, "host_device_mem_used_mib")?;
    let device_mem_total = opt_u32(obj, "host_device_mem_total_mib")?;
    let temp = opt_u16(obj, "host_temp_c")?;
    let ram_used = opt_u32(obj, "host_ram_used_mib")?;
    let ram_total = opt_u32(obj, "host_ram_total_mib")?;
    let any = hr.is_some()
        || pressured.is_some()
        || ceiling.is_some()
        || device_mem_used.is_some()
        || device_mem_total.is_some()
        || temp.is_some()
        || ram_used.is_some()
        || ram_total.is_some();
    if !any {
        return Ok(None);
    }
    let snap = PublicHostAxisSnapshot {
        observed_headroom_q7: hr,
        any_observed_pressure: pressured.unwrap_or(false),
        ceiling_or_fault: ceiling.unwrap_or(false),
        bound_summary: None,
        device_mem_used_mib: device_mem_used,
        device_mem_total_mib: device_mem_total,
        host_temp_c: temp,
        ram_used_mib: ram_used,
        ram_total_mib: ram_total,
    };
    snap.validate().map_err(|e| format!("{e:?}"))?;
    Ok(Some(snap))
}

fn handle_self_check() -> Result<String, String> {
    let mut target = ShadowBoardSandboxTarget::new(ShadowAblationStage::FullTreeSearch)
        .map_err(|e| format!("{e:?}"))?;
    let report = run_app_sandbox_contract(&mut target, SandboxContractConfig::default());
    let rep_json = format_sandbox_contract_report_json(&report);
    Ok(format!(
        "{{\"ok\":{},\"cmd\":\"self_check\",\"report\":{rep_json}}}",
        report.passed
    ))
}

fn dispatch_line(line: &str, session: &mut Option<DriverSession>) -> (String, bool) {
    if line.len() > MAX_INPUT_LINE_BYTES {
        return (
            "{\"ok\":false,\"error\":\"input_line_too_large\"}".to_string(),
            false,
        );
    }
    let parsed = match JsonParser::new(line).parse_root_object() {
        Ok(obj) => obj,
        Err(err) => {
            return (
                format!("{{\"ok\":false,\"error\":\"{}\"}}", escape_json(err)),
                false,
            );
        }
    };
    let cmd = match parsed.get("cmd").and_then(JVal::as_str) {
        Some(c) => c,
        None => {
            return (
                "{\"ok\":false,\"error\":\"missing_cmd\"}".to_string(),
                false,
            );
        }
    };
    let res: Result<String, DriverErr> = match cmd {
        "quit" => return ("{\"ok\":true,\"cmd\":\"quit\"}".to_string(), true),
        "self_check" => handle_self_check().map_err(DriverErr::from),
        "configure" => DriverSession::open(&parsed)
            .map(|s| {
                *session = Some(s);
                "{\"ok\":true,\"cmd\":\"configure\"}".to_string()
            })
            .map_err(DriverErr::from),
        "turn" => match session.as_mut() {
            Some(s) => s.handle_turn(&parsed),
            None => Err("not_configured".to_string().into()),
        },
        "confined_diag_turn" => match session.as_mut() {
            Some(s) => s.handle_confined_diag_turn(&parsed),
            None => Err("not_configured".to_string().into()),
        },
        "retained_append" => match session.as_mut() {
            Some(s) => s.handle_retained_append(&parsed).map_err(DriverErr::from),
            None => Err("not_configured".to_string().into()),
        },
        "retained_flush" => match session.as_mut() {
            Some(s) => s.handle_retained_flush().map_err(DriverErr::from),
            None => Err("not_configured".to_string().into()),
        },
        "reset_retained" => match session.as_mut() {
            Some(s) => s.handle_reset_retained().map_err(DriverErr::from),
            None => Err("not_configured".to_string().into()),
        },
        "reset" => match session.as_mut() {
            Some(s) => s.handle_reset(&parsed).map_err(DriverErr::from),
            None => Err("not_configured".to_string().into()),
        },
        "erase_slot" => match session.as_mut() {
            Some(s) => s.handle_erase_slot(&parsed).map_err(DriverErr::from),
            None => Err("not_configured".to_string().into()),
        },
        "verify_replay" => match session.as_ref() {
            Some(s) => s.handle_verify_replay().map_err(DriverErr::from),
            None => Err("not_configured".to_string().into()),
        },
        _ => Err("unknown_cmd".to_string().into()),
    };
    match res {
        Ok(out) => (out, false),
        Err(DriverErr::TurnFailed {
            error_kind,
            http_status,
            top_logprobs,
            partial,
            msg,
        }) => {
            let mut out = format!(
                "{{\"ok\":false,\"cmd\":\"{}\",\"error_kind\":\"{}\"",
                escape_json(cmd),
                error_kind,
            );
            if let Some(st) = http_status {
                let _ = std::fmt::Write::write_fmt(&mut out, format_args!(",\"http_status\":{st}"));
            }
            if let Some(lp) = top_logprobs {
                let _ =
                    std::fmt::Write::write_fmt(&mut out, format_args!(",\"top_logprobs\":{lp}"));
            }
            let reason_json = partial
                .and_then(|p| p.abort_reason.as_ascii_label())
                .map_or_else(|| "null".to_string(), |lbl| format!("\"{lbl}\""));
            let partial_json = format_partial_telemetry_json(partial);
            let _ = std::fmt::Write::write_fmt(
                &mut out,
                format_args!(
                    ",\"abort_reason\":{reason_json},\"partial_telemetry\":{partial_json},\
                     \"error\":\"{}\"}}",
                    escape_json(&msg)
                ),
            );
            (out, false)
        }
        Err(DriverErr::Plain(err)) => (
            format!(
                "{{\"ok\":false,\"cmd\":\"{}\",\"error\":\"{}\"}}",
                escape_json(cmd),
                escape_json(&err)
            ),
            false,
        ),
    }
}

fn collect_driver_env_snapshot() -> EnvironmentSnapshot {
    let mut snapshot = EnvironmentSnapshot::empty(HostPlatform::current());
    for (raw_k, raw_v) in std::env::vars_os() {
        let b = OsStr::as_encoded_bytes(&raw_k);
        if b.len() >= 5 && b[..4].eq_ignore_ascii_case(b"LMNK") && b[4] == b'_' {
            match (raw_k.to_str(), raw_v.to_str()) {
                (Some(k), Some(v)) => snapshot.lmnk_vars.push((k.to_string(), v.to_string())),
                _ => snapshot.has_invalid_utf8_lmnk_var = true,
            }
        }
    }
    let read_os = |k: &str| std::env::var_os(k).and_then(|v| v.to_str().map(str::to_string));
    snapshot.os_local_app_data = read_os("LOCALAPPDATA");
    snapshot.os_home = read_os("HOME");
    snapshot.os_xdg_config_home = read_os("XDG_CONFIG_HOME");
    snapshot.os_xdg_data_home = read_os("XDG_DATA_HOME");
    snapshot.os_xdg_state_home = read_os("XDG_STATE_HOME");
    snapshot
}

fn fmt_opt_json_str(opt: Option<&str>) -> String {
    opt.map_or_else(|| "null".to_string(), |s| format!("\"{}\"", escape_json(s)))
}

fn emit_cli_err(out: &mut impl Write, msg: &str, code: u8) -> ExitCode {
    let _ = writeln!(out, "{{\"ok\":false,\"error\":\"{}\"}}", escape_json(msg));
    ExitCode::from(code)
}

fn run_resolve_env_cli(args: &[String], out: &mut impl Write) -> ExitCode {
    if args.first().map(String::as_str) != Some("--resolve-env") {
        return emit_cli_err(out, "unsupported_cli_args", 2);
    }
    let mut raw = EnvironmentCliOverrides::default();
    let mut idx = 1usize;
    while idx < args.len() {
        let flag = args[idx].as_str();
        idx += 1;
        let slot: Option<&mut Option<String>> = match flag {
            "--config" => Some(&mut raw.config_path),
            "--home-dir" => Some(&mut raw.home_dir),
            "--data-dir" => Some(&mut raw.data_dir),
            "--state-dir" => Some(&mut raw.state_dir),
            "--models-dir" => Some(&mut raw.models_dir),
            "--model-path" => Some(&mut raw.model_path),
            "--inference-bin" => Some(&mut raw.inference_bin),
            _ => None,
        };
        let Some(target) = slot else {
            return emit_cli_err(out, &format!("unknown_flag:{flag}"), 2);
        };
        if target.is_some() {
            return emit_cli_err(out, &format!("duplicate_flag:{flag}"), 2);
        }
        let Some(val) = args.get(idx) else {
            return emit_cli_err(out, &format!("missing_value:{flag}"), 2);
        };
        idx += 1;
        *target = Some(val.clone());
    }

    let snapshot = collect_driver_env_snapshot();
    let cwd = std::env::current_dir()
        .ok()
        .and_then(|p| p.to_str().map(str::to_string));
    let abs =
        |opt: Option<String>, s: EnvironmentSlot| -> Result<Option<String>, EnvironmentError> {
            opt.map(|p| absolutize_cli_path(&p, cwd.as_deref(), snapshot.platform, s))
                .transpose()
        };
    let resolved_res = (|| -> Result<_, EnvironmentError> {
        let overrides = EnvironmentCliOverrides {
            config_path: abs(raw.config_path, EnvironmentSlot::ConfigPath)?,
            home_dir: abs(raw.home_dir, EnvironmentSlot::HomeDir)?,
            data_dir: abs(raw.data_dir, EnvironmentSlot::DataDir)?,
            state_dir: abs(raw.state_dir, EnvironmentSlot::StateDir)?,
            models_dir: abs(raw.models_dir, EnvironmentSlot::ModelsDir)?,
            model_path: abs(raw.model_path, EnvironmentSlot::ModelPath)?,
            inference_bin: abs(raw.inference_bin, EnvironmentSlot::InferenceBin)?,
        };
        resolve_environment(&snapshot, &overrides)
    })();

    match resolved_res {
        Ok(res) => {
            let redacted = format_redacted_environment_json(&res.redacted_view());
            let _ = writeln!(
                out,
                "{{\"ok\":true,\"resolved_paths\":{{\"config_path\":\"{}\",\"home_dir\":{},\
                 \"data_dir\":\"{}\",\"state_dir\":\"{}\",\"models_dir\":\"{}\",\
                 \"model_path\":{},\"inference_bin\":{}}},\"redacted_view\":{redacted}}}",
                escape_json(&res.base.config_path.path),
                fmt_opt_json_str(res.base.home_dir.as_ref().map(|e| e.path.as_str())),
                escape_json(&res.base.data_dir.path),
                escape_json(&res.base.state_dir.path),
                escape_json(&res.inference.models_dir.path),
                fmt_opt_json_str(res.inference.model_path.as_ref().map(|e| e.path.as_str())),
                fmt_opt_json_str(
                    res.inference
                        .inference_bin
                        .as_ref()
                        .map(|e| e.path.as_str())
                ),
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            let code = if matches!(err, EnvironmentError::ConfigIo(_)) {
                1
            } else {
                3
            };
            emit_cli_err(out, &err.to_string(), code)
        }
    }
}

fn main() -> ExitCode {
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let cli_args: Vec<String> = std::env::args().skip(1).collect();
    if !cli_args.is_empty() {
        return run_resolve_env_cli(&cli_args, &mut out);
    }

    let stdin = io::stdin();
    let mut session: Option<DriverSession> = None;

    for raw in stdin.lock().lines() {
        let line = match raw {
            Ok(l) => l,
            Err(_) => return ExitCode::SUCCESS,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (reply, should_quit) = dispatch_line(trimmed, &mut session);
        if writeln!(out, "{reply}").is_err() || out.flush().is_err() {
            return ExitCode::SUCCESS;
        }
        if should_quit {
            break;
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turn_top_logprobs_defaults_to_zero_and_validates_explicit_bounds() {
        let omitted = JsonParser::new(r#"{"cmd":"turn","user_prompt":"hi"}"#)
            .parse_root_object()
            .expect("parse omitted");
        assert_eq!(parse_turn_top_logprobs(&omitted), Ok(0));

        let null_val = JsonParser::new(r#"{"cmd":"turn","top_logprobs":null}"#)
            .parse_root_object()
            .expect("parse null");
        assert_eq!(parse_turn_top_logprobs(&null_val), Ok(0));

        let zero_val = JsonParser::new(r#"{"cmd":"turn","top_logprobs":0}"#)
            .parse_root_object()
            .expect("parse 0");
        assert_eq!(parse_turn_top_logprobs(&zero_val), Ok(0));

        let five_val = JsonParser::new(r#"{"cmd":"turn","top_logprobs":5}"#)
            .parse_root_object()
            .expect("parse 5");
        assert_eq!(parse_turn_top_logprobs(&five_val), Ok(5));

        let twenty_val = JsonParser::new(r#"{"cmd":"turn","top_logprobs":20}"#)
            .parse_root_object()
            .expect("parse 20");
        assert_eq!(parse_turn_top_logprobs(&twenty_val), Ok(20));

        let over_val = JsonParser::new(r#"{"cmd":"turn","top_logprobs":21}"#)
            .parse_root_object()
            .expect("parse 21");
        assert_eq!(
            parse_turn_top_logprobs(&over_val),
            Err("invalid_top_logprobs".to_string())
        );
    }

    #[test]
    fn turn_use_arbiter_defaults_to_false_opt_in() {
        let omitted = JsonParser::new(r#"{"cmd":"turn","user_prompt":"hi"}"#)
            .parse_root_object()
            .expect("parse omitted");
        assert_eq!(parse_turn_use_arbiter(&omitted), Ok(false));

        let null_val = JsonParser::new(r#"{"cmd":"turn","use_arbiter":null}"#)
            .parse_root_object()
            .expect("parse null");
        assert_eq!(parse_turn_use_arbiter(&null_val), Ok(false));

        let false_val = JsonParser::new(r#"{"cmd":"turn","use_arbiter":false}"#)
            .parse_root_object()
            .expect("parse false");
        assert_eq!(parse_turn_use_arbiter(&false_val), Ok(false));

        let true_val = JsonParser::new(r#"{"cmd":"turn","use_arbiter":true}"#)
            .parse_root_object()
            .expect("parse true");
        assert_eq!(parse_turn_use_arbiter(&true_val), Ok(true));

        let bad_val = JsonParser::new(r#"{"cmd":"turn","use_arbiter":"yes"}"#)
            .parse_root_object()
            .expect("parse bad");
        assert!(parse_turn_use_arbiter(&bad_val).is_err());
    }

    #[test]
    fn failure_telemetry_formatter_and_error_kind_classifier_emit_static_ascii() {
        assert_eq!(
            classify_kit_error_kind(&KitError::Llama(LlamaClientError::FailClosedAborted)),
            ("arbiter_aborted", None)
        );
        assert_eq!(
            classify_kit_error_kind(&KitError::Llama(LlamaClientError::ContextOverflow {
                status: 400
            })),
            ("context_overflow", Some(400))
        );
        assert_eq!(
            classify_kit_error_kind(&KitError::Llama(LlamaClientError::TurnDeadlineExceeded)),
            ("turn_deadline_exceeded", None)
        );
        assert_eq!(format_partial_telemetry_json(None), "null");
        let partial = PublicTurnFailureTelemetry {
            attempts: 3,
            rewinds_performed: 2,
            aborted_attempts: 3,
            aborted_elapsed_ms: 420,
            transient_retry_count: 1,
            transient_retry_elapsed_ms: 35,
            total_elapsed_ms: 455,
            abort_reason: liminika_llama::ArbiterAbortReason::DenyGuard,
            cache_prompt_forced_off: true,
        };
        let encoded = format_partial_telemetry_json(Some(partial));
        assert!(encoded.contains("\"rewinds_performed\":2"));
        assert!(encoded.contains("\"aborted_elapsed_ms\":420"));
        assert!(encoded.contains("\"total_elapsed_ms\":455"));
        assert!(encoded.contains("\"cache_prompt_forced_off\":true"));
    }
}
