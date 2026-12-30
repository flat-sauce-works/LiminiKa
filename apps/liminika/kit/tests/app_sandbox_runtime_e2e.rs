// name: apps/liminika/kit/tests/app_sandbox_runtime_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Standing real-machine application sandbox E2E suite (`feature = "llama"`):
//! - Applies the reusable WASM-compatible [`AppSandboxTarget`] contract onto production
//!   `liminika-kit` over real loopback TCP (`127.0.0.1:0`, bounded threads explicitly joined) and
//!   real OS filesystem ACL storage ([`FsNdjsonTelemetrySink`] in an isolated temp directory).
//! - Verifies full `Nominal -> Moderate -> Severe -> Recovered` latency transitions measured by
//!   real `TcpLoopbackTransport` (`platform/net` `Instant`) without `DepthLimitReached` crashes,
//!   using high-SNR 3-OS CI-resilient thresholds (zero prod test toggles) while tight millisecond
//!   and EMA boundaries live in deterministic simulated-clock tests.
//! - Verifies `reset_shadow_llama_public_session` clearing public latency & prefix carryover while
//!   preserving confined KV taint latches, `EgressPermit`-gated `erase_shadow_llama_public_kv_slot`
//!   (`200 OK` vs fail-closed `404`/`405`, never clearing confined taint), `OpenAiChatCompletions`
//!   and `NativeCompletion` edge cases (`id_slot` hit/omitted/`-1->0`, `null` + split `timings`
//!   merge, empty role/finish SSE chunks, split multi-byte UTF-8, `503` retry, mid-stream EOF,
//!   Japanese particle preservation & nested CJK `Deny`, `FinishReason::Stop` vs `Length`),
//!   off-timer `0x0403` `verify_board_level1_replay`, and unified PII-zero NDJSON telemetry.

#![cfg(feature = "llama")]

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use liminika_kit::{
    AppSandboxTarget, CompositeBranchInput, FsNdjsonTelemetrySink, KitError,
    MemoryNdjsonTelemetrySink, PublicHostAxisSnapshot, SandboxContractConfig, SandboxPhaseSnapshot,
    SandboxPressurePhase, ShadowAblationStage, ShadowCompositeBoard, ShadowLaneFragment,
    ShadowLlamaConfinedInput, ShadowLlamaTurnInput, UnifiedLlamaTurnTelemetry,
    emit_unified_llama_turn_ndjson, erase_shadow_llama_public_kv_slot,
    execute_shadow_llama_confined_turn, execute_shadow_llama_public_turn,
    format_sandbox_contract_report_json, format_unified_llama_turn_ndjson,
    open_loopback_llama_client, reset_shadow_llama_public_session, run_app_sandbox_contract,
    verify_board_level1_replay,
};
use liminika_llama::{
    FinishReason, GuidedPrefill, HttpError, LlamaClientError, LoopbackConfinedRequest,
    LoopbackTarget, PublicCompletionRequest, SidecarClientConfig, WireDialect,
};
use liminika_llm::confinement::{ConfinedText, PublicText};
use liminika_llm::diagnostics::{CoalescingEventRing, LatencyPressureConfig};
use liminika_platform_net::LoopbackTransportConfig;
use liminika_runtime::{
    Action, AgeEpochs, AxisId, Clearance, DecayUnitSec, GraphBlueprint, JunctionMatchInfo,
    KernelInput, LACUNA_CODE_EXTERIOR, NoopStateStore, POLICY_TAG_SECRET, PortObservation, Q7_MAX,
    Runtime, ScopeFrame, ScopeMasks, SpaceId, StaticTelemetrySource, StepBudget, StepRequest,
    WallClockSec, compile_spec_to_blueprint, default_runtime_bounds, default_runtime_residual,
};
use liminika_shadow::{ExpansionPolicy, LocalFrameSpec, NullContextProvider, ObservationSignal};
use liminika_spec::parse_and_validate_lmnk;

const SANDBOX_BLUEPRINT: &str = r#"// name: app_sandbox.lmnk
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

struct ScriptedTcpReply {
    pre_first_chunk_delay_ms: u64,
    inter_chunk_delay_ms: u64,
    chunks: Vec<Vec<u8>>,
}

impl ScriptedTcpReply {
    fn instant(raw: impl Into<Vec<u8>>) -> Self {
        Self {
            pre_first_chunk_delay_ms: 0,
            inter_chunk_delay_ms: 0,
            chunks: vec![raw.into()],
        }
    }

    fn delayed(pre_ms: u64, inter_ms: u64, chunks: Vec<Vec<u8>>) -> Self {
        Self {
            pre_first_chunk_delay_ms: pre_ms,
            inter_chunk_delay_ms: inter_ms,
            chunks,
        }
    }
}

struct CapturedHttpRequest {
    request_line: String,
    body: String,
}

struct ScriptedLoopbackServer {
    port: u16,
    stop: Arc<AtomicBool>,
    captured: Arc<Mutex<Vec<CapturedHttpRequest>>>,
    handle: Option<thread::JoinHandle<()>>,
}

impl ScriptedLoopbackServer {
    fn spawn(replies: Vec<ScriptedTcpReply>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
        let port = listener.local_addr().expect("local addr").port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let captured = Arc::new(Mutex::new(Vec::new()));
        let captured_bg = Arc::clone(&captured);
        let mut queue: VecDeque<ScriptedTcpReply> = replies.into();
        let expected = queue.len();

        let handle = thread::spawn(move || {
            let mut served = 0usize;
            while served < expected && !stop_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        if stop_bg.load(Ordering::Acquire) {
                            let _ = stream.shutdown(std::net::Shutdown::Both);
                            break;
                        }
                        let _ = stream.set_nodelay(true);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
                        let req = read_http_request(&mut stream);
                        if let Ok(mut guard) = captured_bg.lock() {
                            guard.push(req);
                        }
                        if let Some(reply) = queue.pop_front() {
                            if reply.pre_first_chunk_delay_ms > 0 {
                                thread::sleep(Duration::from_millis(
                                    reply.pre_first_chunk_delay_ms,
                                ));
                            }
                            for (idx, chunk) in reply.chunks.iter().enumerate() {
                                if idx > 0 && reply.inter_chunk_delay_ms > 0 {
                                    thread::sleep(Duration::from_millis(
                                        reply.inter_chunk_delay_ms,
                                    ));
                                }
                                if stream.write_all(chunk).is_err() {
                                    break;
                                }
                                let _ = stream.flush();
                            }
                        }
                        let _ = stream.shutdown(std::net::Shutdown::Both);
                        served += 1;
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        });

        Self {
            port,
            stop,
            captured,
            handle: Some(handle),
        }
    }

    fn finish(mut self) -> Vec<CapturedHttpRequest> {
        if let Some(h) = self.handle.take() {
            h.join().expect("server thread must join cleanly");
        }
        self.captured.lock().expect("lock").drain(..).collect()
    }
}

impl Drop for ScriptedLoopbackServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            // Unblock a waiting `accept()` only when the server thread is still running.
            let _ = TcpStream::connect(("127.0.0.1", self.port));
            let _ = h.join();
        }
    }
}

fn read_http_request(stream: &mut TcpStream) -> CapturedHttpRequest {
    let mut raw = Vec::new();
    let mut buf = [0u8; 1024];
    let mut header_end: Option<usize> = None;
    let mut content_len: usize = 0;

    while raw.len() < 131_072 {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&buf[..n]);
                if header_end.is_none()
                    && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let end = pos + 4;
                    header_end = Some(end);
                    let hdr_str = String::from_utf8_lossy(&raw[..pos]);
                    for line in hdr_str.lines() {
                        let lower = line.to_ascii_lowercase();
                        if let Some(val) = lower.strip_prefix("content-length:") {
                            content_len = val.trim().parse::<usize>().unwrap_or(0);
                        }
                    }
                }
                if let Some(end) = header_end
                    && raw.len() >= end + content_len
                {
                    break;
                }
            }
            Err(_) => break,
        }
    }

    let end = header_end.unwrap_or(raw.len());
    let hdr_str = String::from_utf8_lossy(&raw[..end]);
    let request_line = hdr_str.lines().next().unwrap_or("").to_string();
    let body = if end <= raw.len() {
        String::from_utf8_lossy(&raw[end..]).into_owned()
    } else {
        String::new()
    };
    CapturedHttpRequest { request_line, body }
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "lmnk_app_sandbox_{tag}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create isolated temp dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

struct ClearanceMint {
    rt: Runtime,
    topology_crc32: u32,
    tick: u64,
}

impl ClearanceMint {
    fn new(bp: &GraphBlueprint) -> Self {
        let rt = new_runtime(bp);
        let topology_crc32 = rt.graph().node(PUBLIC_SPACE).expect("pub").topology_crc32;
        Self {
            rt,
            topology_crc32,
            tick: 2_000,
        }
    }

    fn step_for_action(&mut self, focus_id: SpaceId) -> Clearance<Action, JunctionMatchInfo> {
        self.tick += 1;
        let node = *self.rt.graph().node(focus_id).expect("space node");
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
        let mut outcome = self
            .rt
            .step_space(
                StepRequest {
                    focus_id,
                    base_input: &input,
                    query_sig: sig,
                    telemetry: &telemetry,
                    hop_budget: &mut budget,
                    now_unix_sec: WallClockSec::new(self.tick),
                },
                None,
            )
            .expect("step_space");
        outcome
            .decision
            .junctions
            .primary_action_clearance
            .take()
            .expect("action clearance")
    }

    fn mint_public(&mut self) -> Clearance<Action, JunctionMatchInfo> {
        self.step_for_action(PUBLIC_SPACE)
    }

    fn mint_confined(&mut self) -> Clearance<Action, JunctionMatchInfo> {
        self.step_for_action(CONFINED_SPACE)
    }
}

fn compile_blueprint() -> GraphBlueprint {
    let spec = parse_and_validate_lmnk(SANDBOX_BLUEPRINT).expect("valid blueprint");
    compile_spec_to_blueprint(
        &spec,
        "app_sandbox.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compiled blueprint")
}

fn new_runtime(bp: &GraphBlueprint) -> Runtime {
    Runtime::with_default_lru(
        bp,
        Box::new(NoopStateStore::new()),
        DecayUnitSec::DISABLED,
        WallClockSec::new(1_000),
    )
    .expect("runtime")
}

fn openai_sse_body(
    id_slot: Option<i64>,
    tokens: &[&str],
    finish: &str,
    timings_json: Option<&str>,
) -> Vec<u8> {
    let mut body = String::from("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n");
    // Leading empty role-only metadata chunk (real llama-server OpenAI SSE shape).
    body.push_str("data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n");
    for tok in tokens {
        let slot_part = match id_slot {
            Some(s) => format!(",\"id_slot\":{s}"),
            None => String::new(),
        };
        body.push_str(&format!(
            "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{tok}\"}}}}]{slot_part}}}\n\n"
        ));
    }
    let timings_part = match timings_json {
        Some(t) => format!(",{t}"),
        None => String::new(),
    };
    let slot_part = match id_slot {
        Some(s) => format!(",\"id_slot\":{s}"),
        None => String::new(),
    };
    body.push_str(&format!(
        concat!(
            "data: {{\"choices\":[{{\"index\":0,\"delta\":{{}},",
            "\"finish_reason\":\"{finish}\"}}]{slot_part}{timings_part}}}\n\n"
        ),
        finish = finish,
        slot_part = slot_part,
        timings_part = timings_part,
    ));
    body.push_str("data: [DONE]\n\n");
    body.into_bytes()
}

fn native_sse_body(
    id_slot: Option<i64>,
    tokens: &[&str],
    stopped_limit: bool,
    timings_json: Option<&str>,
) -> Vec<u8> {
    let mut body = String::from("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n");
    for (idx, tok) in tokens.iter().enumerate() {
        let is_last = idx + 1 == tokens.len();
        let slot_part = match id_slot {
            Some(s) => format!(",\"id_slot\":{s}"),
            None => String::new(),
        };
        let extra = if is_last {
            let tpart = timings_json.map_or(String::new(), |t| format!(",{t}"));
            format!(",\"stopped_limit\":{stopped_limit}{tpart}")
        } else {
            String::new()
        };
        body.push_str(&format!(
            "data: {{\"content\":\"{tok}\",\"stop\":{is_last}{slot_part}{extra}}}\n\n"
        ));
    }
    body.into_bytes()
}

/// High-SNR latency thresholds for real-TCP 3-OS CI verification:
/// - Instant loopback replies stay comfortably below `ttft_nominal_ms = 150` and
///   `itl_nominal_ms = 100` even under 15-60 ms shared macOS/Windows runner scheduling spikes,
///   and recovery clears `exit_pressure_q15 = 4_000` up to `ttft_ms <= 168 ms` / `itl_ms <= 118 ms`.
/// - Intentional `360 ms` scripted severe delays breach `ttft_ceiling_ms = 300` reliably while
///   keeping total E2E wall time around `~0.8 s`.
///
/// Tight millisecond and multi-tick EMA boundaries are verified deterministically without
/// wall-clock sleeps in `adapters/llm/src/diagnostics.rs` and
/// `deterministic_simulated_clock_verifies_one_turn_lag_and_consumer_floor_recovery`.
const SCRIPTED_SEVERE_DELAY_MS: u64 = 360;

fn ci_resilient_client_config() -> SidecarClientConfig {
    let mut cfg = SidecarClientConfig::new(AxisId::new(0).expect("axis 0"));
    cfg.latency_config = LatencyPressureConfig {
        ttft_nominal_ms: 150,
        ttft_ceiling_ms: 300,
        itl_nominal_ms: 100,
        itl_ceiling_ms: 250,
        alpha_num: 1,
        alpha_den: 1,
        enter_pressure_q15: 10_000,
        exit_pressure_q15: 4_000,
        hold_ticks: 1,
    };
    cfg
}

struct LiveLlamaAppSandboxTarget {
    blueprint: GraphBlueprint,
    mint: ClearanceMint,
    server: Option<ScriptedLoopbackServer>,
    target: LoopbackTarget,
    board: ShadowCompositeBoard,
    client: liminika_llama::LlamaSidecarClient<liminika_llama::TcpLoopbackTransport>,
    llm_sink: CoalescingEventRing<32>,
    fs_sink: FsNdjsonTelemetrySink,
    log_path: PathBuf,
    _temp_dir: TempDirGuard,
    demo_lines: Vec<String>,
    tick: u64,
}

impl LiveLlamaAppSandboxTarget {
    fn new() -> Self {
        let blueprint = compile_blueprint();
        let mint = ClearanceMint::new(&blueprint);
        let temp_dir = TempDirGuard::new("live_contract");
        let log_path = temp_dir.path.join("unified_telemetry.ndjson");
        let fs_sink = FsNdjsonTelemetrySink::open(&log_path, 65_536).expect("open fs sink");

        // Scripted responses for the 4 lifecycle phases:
        // 1. Nominal (instant) -> primes moderate latency on turn 2 via next call
        // 2. Moderate: first primes client latency (~24ms delay), then turn 2 reads it -> moderate.
        //    Wait: `execute_shadow_llama_public_turn` reads `client.latest_latency_sample()` BEFORE
        //    the HTTP call, and records the new sample AFTER the HTTP call.
        //    So to observe Moderate on phase 2, phase 1 runs instant (nominal) and phase 2 runs
        //    with host_axis/measured pressure AND returns a 65ms delayed response so phase 3
        //    observes severe ceiling pressure from real `TcpLoopbackTransport` `Instant` timing.
        //    Then phase 3 returns an instant response, and phase 4 runs after clean recovery.
        let replies = vec![
            // Phase 0 (Nominal): fast response (0 ms), id_slot 0.
            ScriptedTcpReply::instant(openai_sse_body(
                Some(0),
                &["ok-", "nom"],
                "stop",
                Some(
                    "\"timings\":{\"prompt_ms\":3.5,\"predicted_ms\":5.2,\"cache_n\":0,\"predicted_n\":2}",
                ),
            )),
            // Phase 1 (Moderate): returns SCRIPTED_SEVERE_DELAY_MS (360 ms) delayed first chunk so
            // real `Instant` breaches `ttft_ceiling_ms = 300` -> latches `ceiling_or_fault = true`
            // for Phase 2 (Severe).
            ScriptedTcpReply::delayed(
                SCRIPTED_SEVERE_DELAY_MS,
                0,
                vec![openai_sse_body(
                    Some(0),
                    &["ok-", "mod"],
                    "stop",
                    Some(
                        "\"timings\":{\"prompt_ms\":12.0,\"predicted_ms\":18.0,\"cache_n\":8,\"predicted_n\":2}",
                    ),
                )],
            ),
            // Phase 2 (Severe): runs under real ceiling_or_fault -> severe_pressure (1x1).
            // Responds instantly (0 ms) so client filter immediately recovers (`alpha=1/1, hold=1`).
            ScriptedTcpReply::instant(openai_sse_body(
                Some(0),
                &["ok-", "sev"],
                "stop",
                Some(
                    "\"timings\":{\"prompt_ms\":2.0,\"predicted_ms\":3.0,\"cache_n\":8,\"predicted_n\":2}",
                ),
            )),
            // Phase 3 (Recovered): observes clean recovered filter -> uncontracted 4x4.
            ScriptedTcpReply::instant(openai_sse_body(
                Some(0),
                &["ok-", "rec"],
                "stop",
                Some(
                    "\"timings\":{\"prompt_ms\":2.0,\"predicted_ms\":3.0,\"cache_n\":8,\"predicted_n\":2}",
                ),
            )),
        ];

        let server = ScriptedLoopbackServer::spawn(replies);
        let target = LoopbackTarget::ipv4_loopback(server.port).expect("loopback target");
        let rt = new_runtime(&blueprint);
        let board = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FullTreeSearch,
        )
        .expect("board")
        .with_runtime(rt, PUBLIC_SPACE);
        let client = open_loopback_llama_client(
            LoopbackTransportConfig::conservative(),
            ci_resilient_client_config(),
            None,
        );

        Self {
            blueprint,
            mint,
            server: Some(server),
            target,
            board,
            client,
            llm_sink: CoalescingEventRing::new(),
            fs_sink,
            log_path,
            _temp_dir: temp_dir,
            demo_lines: Vec::new(),
            tick: 3_000,
        }
    }

    fn build_input(
        &mut self,
        prompt: &str,
        host_axis: Option<PublicHostAxisSnapshot>,
    ) -> ShadowLlamaTurnInput {
        self.tick += 10;
        let mut input = ShadowLlamaTurnInput::new_chat(
            self.target,
            PublicText::new("local"),
            PublicText::new(prompt),
        )
        .with_temperature_milli(0)
        .expect("zero temp");
        input.ablation_stage = Some(ShadowAblationStage::FullTreeSearch);
        input.anchor = Some(ShadowLaneFragment::parse_public("Anchor baseline policy").expect("a"));
        input.pull = Some(ShadowLaneFragment::parse_public("Helpful concise summary").expect("p"));
        input.deny = Some(ShadowLaneFragment::parse_public("FORBIDDEN_TOKEN").expect("d"));
        input.depth1_branches = [
            Some(CompositeBranchInput::interior(12)),
            Some(CompositeBranchInput::interior(30)),
            Some(CompositeBranchInput::interior(48)),
            None,
        ];
        input.depth2_branches = [
            Some(CompositeBranchInput::interior(6)),
            Some(CompositeBranchInput::interior(20)),
            None,
            None,
        ];
        input.host_axis = host_axis;
        input.commit_runtime = true;
        input.now_unix_sec = self.tick;
        input
    }
}

impl AppSandboxTarget for LiveLlamaAppSandboxTarget {
    fn run_pressure_phase(
        &mut self,
        phase: SandboxPressurePhase,
    ) -> Result<SandboxPhaseSnapshot, KitError> {
        let host_axis = match phase {
            SandboxPressurePhase::Nominal | SandboxPressurePhase::Recovered => {
                Some(PublicHostAxisSnapshot {
                    observed_headroom_q7: Some(112),
                    any_observed_pressure: false,
                    ceiling_or_fault: false,
                    device_mem_used_mib: Some(3_200),
                    device_mem_total_mib: Some(12_282),
                    host_temp_c: Some(46),
                    ram_used_mib: Some(18_000),
                    ram_total_mib: Some(64_590),
                    ..PublicHostAxisSnapshot::default()
                })
            }
            SandboxPressurePhase::Moderate => Some(PublicHostAxisSnapshot {
                observed_headroom_q7: Some(40),
                any_observed_pressure: true,
                ceiling_or_fault: false,
                device_mem_used_mib: Some(7_800),
                device_mem_total_mib: Some(12_282),
                host_temp_c: Some(72),
                ..PublicHostAxisSnapshot::default()
            }),
            // Severe phase relies on REAL measured TCP `ceiling_or_fault` latched by Phase 1.
            SandboxPressurePhase::Severe => {
                if !self.client.latest_latency_sample().ceiling_or_fault {
                    return Err(KitError::Llama(LlamaClientError::FailClosedAborted));
                }
                None
            }
        };

        let input = self.build_input(&format!("phase_{}", phase.as_ascii_label()), host_axis);
        let clearance = self.mint.mint_public();
        let outcome = execute_shadow_llama_public_turn(
            &mut self.board,
            &mut self.client,
            &input,
            &NullContextProvider,
            clearance,
            self.mint.topology_crc32,
            &mut self.llm_sink,
        )?;

        let replay = verify_board_level1_replay(&self.blueprint, &self.board)?;
        let tel_bundle = UnifiedLlamaTurnTelemetry::new(&outcome).with_replay_report(&replay);
        let tel_bundle = match host_axis.as_ref() {
            Some(ax) => tel_bundle.with_host_axis(ax),
            None => tel_bundle,
        };
        let line = format_unified_llama_turn_ndjson(&tel_bundle);
        emit_unified_llama_turn_ndjson(&mut self.fs_sink, &tel_bundle)?;
        self.demo_lines.push(line);

        Ok(SandboxPhaseSnapshot {
            phase,
            step_seq: outcome.shadow.event.step_seq,
            active_width: outcome.shadow.event.active_width,
            max_depth_reached: outcome.shadow.event.max_depth_reached,
            budget_contracted: outcome.shadow.budget_contracted(),
            pressure_contracted: outcome.shadow.pressure_contracted(),
            runtime_committed: outcome.shadow.runtime_committed,
        })
    }

    fn verify_session_reset(&mut self) -> Result<bool, KitError> {
        // Confirm real client reset clears latency + prefix while preserving permanent confined taint.
        let replies = vec![
            // Turn 1: slow (360 ms) public turn latches ceiling pressure & primes prefix.
            ScriptedTcpReply::delayed(
                SCRIPTED_SEVERE_DELAY_MS,
                0,
                vec![openai_sse_body(Some(0), &["slow"], "stop", None)],
            ),
            // Turn 2: confined OpenAI permanent-taint turn (reports id_slot 1).
            ScriptedTcpReply::instant(openai_sse_body(Some(1), &["conf"], "stop", None)),
            // Turn 2b: automatic best-effort confined erase of observed slot 1.
            ScriptedTcpReply::instant(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"),
            // Turn 3: public erase on slot 0 returns 200 OK (must NOT clear confined taint).
            ScriptedTcpReply::instant(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"),
        ];
        let srv = ScriptedLoopbackServer::spawn(replies);
        let tgt = LoopbackTarget::ipv4_loopback(srv.port).expect("tgt");
        let mut board = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FullTreeSearch,
        )?;
        let mut client = open_loopback_llama_client(
            LoopbackTransportConfig::conservative(),
            ci_resilient_client_config(),
            None,
        );
        let mut sink = CoalescingEventRing::<16>::new();

        let mut pub_in = ShadowLlamaTurnInput::new_chat(
            tgt,
            PublicText::new("local"),
            PublicText::new("reset-check"),
        );
        pub_in.anchor = Some(ShadowLaneFragment::parse_public("Anchor reset")?);
        let c1 = self.mint.mint_public();
        let _ = execute_shadow_llama_public_turn(
            &mut board,
            &mut client,
            &pub_in,
            &NullContextProvider,
            c1,
            self.mint.topology_crc32,
            &mut sink,
        )?;
        if !client.latest_latency_sample().ceiling_or_fault
            || client.active_public_prefix_digest().is_none()
        {
            let _ = srv.finish();
            return Ok(false);
        }

        // Run confined permanent-taint turn.
        let mut conf_req = LoopbackConfinedRequest::new(
            tgt,
            WireDialect::OpenAiChatCompletions,
            PublicText::new("local"),
            ConfinedText::new("CONFINED_SECRET_VALUE"),
        );
        conf_req.allow_unverified_openai_dialect = true;
        let conf_root = LocalFrameSpec {
            scope_masks: ScopeMasks {
                focal: 0b0011,
                read: 0b0011,
                write: 0b0011,
            },
            signal: ObservationSignal {
                locality_sig: 0x1122_3344,
                pressure_q15: 0,
                conflict_q7: 0,
                deficit_q7: 0,
                confidence_q7: 120,
                observed: true,
                policy_tag: POLICY_TAG_SECRET,
                restrict_mask: 0,
                external_fault: false,
                external_score: liminika_shadow::ExternalScoreSlot::NEUTRAL,
            },
            base_cost: 16,
            is_required_guard: false,
            is_vetoed: false,
            is_masked: false,
            weak_evidence: false,
        };
        let c_conf = self.mint.mint_confined();
        let _ = execute_shadow_llama_confined_turn(
            &mut board,
            &mut client,
            ShadowLlamaConfinedInput {
                root_spec: &conf_root,
                children: &[],
                request: &conf_req,
                commit_target: None,
                now_unix_sec: 4_000,
            },
            &NullContextProvider,
            c_conf,
            self.mint.topology_crc32,
            &mut sink,
        )?;

        // Public session reset MUST clear public latency + prefix, NEVER confined taint.
        reset_shadow_llama_public_session(&mut board, &mut client, None);
        let reset_clean = !client.latest_latency_sample().pressured
            && !client.latest_latency_sample().ceiling_or_fault
            && client.latest_latency_sample().pressure_q15 == 0
            && client.active_public_prefix_digest().is_none()
            && board.state_snapshot().telemetry_total_recorded == 0
            && client.is_kv_tainted()
            && client.is_kv_taint_permanent();

        // Public erase via EgressPermit succeeds with 200 OK but MUST NOT clear confined taint.
        let c_erase = self.mint.mint_public();
        let erase_status = erase_shadow_llama_public_kv_slot(
            &mut board,
            &mut client,
            tgt,
            0,
            c_erase,
            self.mint.topology_crc32,
            &mut sink,
        )?;
        let _ = srv.finish();
        Ok(reset_clean
            && erase_status == 200
            && client.is_kv_tainted()
            && client.is_kv_taint_permanent())
    }

    fn verify_paired_world_ni(&mut self) -> Result<bool, KitError> {
        let srv = ScriptedLoopbackServer::spawn(vec![
            ScriptedTcpReply::instant(openai_sse_body(Some(0), &["same"], "stop", None)),
            ScriptedTcpReply::instant(native_sse_body(Some(1), &["secret_out"], false, None)),
            ScriptedTcpReply::instant(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"),
            ScriptedTcpReply::instant(openai_sse_body(Some(0), &["same"], "stop", None)),
        ]);
        let tgt = LoopbackTarget::ipv4_loopback(srv.port).expect("tgt");

        let mut board_a = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FullTreeSearch,
        )?
        .with_runtime(new_runtime(&self.blueprint), PUBLIC_SPACE);
        let mut board_b = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FullTreeSearch,
        )?
        .with_runtime(new_runtime(&self.blueprint), PUBLIC_SPACE);
        let mut client_a = open_loopback_llama_client(
            LoopbackTransportConfig::conservative(),
            ci_resilient_client_config(),
            None,
        );
        let mut client_b = open_loopback_llama_client(
            LoopbackTransportConfig::conservative(),
            ci_resilient_client_config(),
            None,
        );
        let mut sink_a = CoalescingEventRing::<16>::new();
        let mut sink_b = CoalescingEventRing::<16>::new();

        let mut pub_in = ShadowLlamaTurnInput::new_chat(
            tgt,
            PublicText::new("local"),
            PublicText::new("ni-public-prompt"),
        );
        pub_in.commit_runtime = true;
        pub_in.now_unix_sec = 5_000;

        let ca = self.mint.mint_public();
        let out_a = execute_shadow_llama_public_turn(
            &mut board_a,
            &mut client_a,
            &pub_in,
            &NullContextProvider,
            ca,
            self.mint.topology_crc32,
            &mut sink_a,
        )?;

        // Interleave a confined native turn with verified slot 1 erase on world B before public turn.
        let mut conf_req = LoopbackConfinedRequest::new(
            tgt,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            ConfinedText::new("CONFINED_CANARY_5A3C91E7"),
        );
        conf_req.dedicated_slot_id = Some(1);
        let conf_root = LocalFrameSpec {
            scope_masks: ScopeMasks {
                focal: 0b0011,
                read: 0b0011,
                write: 0b0011,
            },
            signal: ObservationSignal {
                locality_sig: 0x5A3C_91E7,
                pressure_q15: 0,
                conflict_q7: 0,
                deficit_q7: 0,
                confidence_q7: 120,
                observed: true,
                policy_tag: POLICY_TAG_SECRET,
                restrict_mask: 0,
                external_fault: false,
                external_score: liminika_shadow::ExternalScoreSlot::NEUTRAL,
            },
            base_cost: 16,
            is_required_guard: false,
            is_vetoed: false,
            is_masked: false,
            weak_evidence: false,
        };
        let c_conf = self.mint.mint_confined();
        let _ = execute_shadow_llama_confined_turn(
            &mut board_b,
            &mut client_b,
            ShadowLlamaConfinedInput {
                root_spec: &conf_root,
                children: &[],
                request: &conf_req,
                commit_target: Some(CONFINED_SPACE),
                now_unix_sec: 4_990,
            },
            &NullContextProvider,
            c_conf,
            self.mint.topology_crc32,
            &mut sink_b,
        )?;

        let cb = self.mint.mint_public();
        let out_b = execute_shadow_llama_public_turn(
            &mut board_b,
            &mut client_b,
            &pub_in,
            &NullContextProvider,
            cb,
            self.mint.topology_crc32,
            &mut sink_b,
        )?;
        let _ = srv.finish();

        let l1_a = liminika_kit::seal_level1_trace_from_runtime(board_a.runtime().expect("ra"))?;
        let l1_b = liminika_kit::seal_level1_trace_from_runtime(board_b.runtime().expect("rb"))?;
        Ok(out_a.shadow == out_b.shadow
            && out_a.inference.text == out_b.inference.text
            && l1_a == l1_b)
    }

    fn verify_sink_atomicity(&mut self) -> Result<bool, KitError> {
        // Real OS file-backed `FsNdjsonTelemetrySink` with tiny 16-byte ceiling MUST reject before
        // committing Runtime state (`INV-11`).
        let tiny_path = self._temp_dir.path.join("tiny_ceiling.ndjson");
        let tiny_sink = FsNdjsonTelemetrySink::open(&tiny_path, 16)?;
        let mut board = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FullTreeSearch,
        )?
        .with_runtime(new_runtime(&self.blueprint), PUBLIC_SPACE)
        .with_cold_sink(Box::new(tiny_sink));

        let snap_before = board.state_snapshot();
        let req = liminika_kit::CompositeTurnRequest {
            commit_runtime: true,
            ..liminika_kit::CompositeTurnRequest::default()
        };
        let res = board.step_public(&req, &NullContextProvider);
        let snap_after = board.state_snapshot();
        let empty_trace = board
            .runtime()
            .is_some_and(|r| r.to_level1_shadow_trace_bundle().base.records.is_empty());
        Ok(matches!(res, Err(KitError::FileLimitExceeded))
            && snap_before == snap_after
            && empty_trace)
    }

    fn verify_level1_replay(&mut self) -> Result<bool, KitError> {
        let rep = verify_board_level1_replay(&self.blueprint, &self.board)?;
        Ok(rep.deterministic_match && rep.steps_replayed >= 4 && rep.first_divergence.is_none())
    }

    fn run_app_extension_checks(&mut self) -> Result<u32, KitError> {
        // Finish the lifecycle server and confirm real on-disk unified NDJSON records.
        if let Some(srv) = self.server.take() {
            let captured = srv.finish();
            if captured.len() != 4 {
                return Err(KitError::Llama(LlamaClientError::FailClosedAborted));
            }
        }
        let disk = std::fs::read_to_string(&self.log_path).map_err(|e| KitError::Io(e.kind()))?;
        let lines: Vec<&str> = disk.lines().collect();
        if lines.len() != 4 {
            return Err(KitError::Llama(LlamaClientError::FailClosedAborted));
        }
        for (idx, line) in lines.iter().enumerate() {
            assert!(line.contains("\"schema_version\":1"));
            assert!(line.contains("\"record_kind\":\"shadow_llama_turn\""));
            assert!(line.contains(&format!("\"step_seq\":{idx}")));
            assert!(line.contains("\"replay_verified\":true"));
            assert!(line.contains("\"finish_reason\":\"stop\""));
            assert!(!line.contains("phase_"));
            assert!(!line.contains("ok-"));
            assert!(!line.contains("Anchor baseline"));
        }
        assert!(lines[0].contains("\"budget_contracted\":false"));
        assert!(lines[2].contains("\"budget_contracted\":true"));
        assert!(lines[2].contains("\"pressure_contracted\":true"));
        assert!(lines[3].contains("\"budget_contracted\":false"));
        Ok(4)
    }

    fn drain_demo_ndjson(&mut self) -> Vec<String> {
        self.demo_lines.clone()
    }
}

#[test]
fn live_tcp_and_fs_app_sandbox_contract_passes_full_lifecycle_without_depth_crash() {
    let mut target = LiveLlamaAppSandboxTarget::new();
    let report = run_app_sandbox_contract(
        &mut target,
        SandboxContractConfig {
            ablation_stage: ShadowAblationStage::FullTreeSearch,
            ..SandboxContractConfig::default()
        },
    );
    assert!(
        report.passed,
        "live sandbox contract failed: code={:?}, phases={:?}, snapshots={:?}, \
         latest_latency={:?}, ndjson={:?}",
        report.failure_code,
        report.phases_verified,
        report.phase_snapshots,
        target.client.latest_latency_sample(),
        report.ndjson_lines,
    );
    assert_eq!(report.phases_verified, [true; 4]);
    assert!(report.pressure_contraction_observed);
    assert!(report.severe_depth_cap_respected);
    assert!(report.recovery_restored_nominal);
    assert!(report.reset_isolation_verified);
    assert!(report.paired_world_ni_verified);
    assert!(report.sink_atomicity_verified);
    assert!(report.level1_replay_verified);
    assert_eq!(report.extension_checks_passed, 4);
    assert_eq!(report.ndjson_lines.len(), 4);

    let summary_json = format_sandbox_contract_report_json(&report);
    assert!(summary_json.contains("\"ok\":true"));
    assert!(summary_json.contains("\"ndjson_line_count\":4"));
}

#[test]
fn live_tcp_llm_edge_matrix_covers_openai_native_cjk_erase_retry_and_split_utf8() {
    let blueprint = compile_blueprint();
    let mut mint = ClearanceMint::new(&blueprint);

    // Multi-byte Japanese UTF-8 split mid-codepoint across two TCP chunks (`\u{6771}\u{4EAC}`).
    let jp_sse = concat!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\u{6771}\u{4EAC}\"}}],",
        "\"id_slot\":-1,\"timings\":{\"cache_n\":12,\"prompt_n\":19}}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"!\"}},",
        "{\"index\":0,\"delta\":{}}],\"id_slot\":0}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],",
        "\"id_slot\":0,\"timings\":{\"prompt_ms\":null,\"predicted_ms\":9.5,\"predicted_n\":2}}\n\n",
        "data: [DONE]\n\n"
    )
    .as_bytes()
    .to_vec();
    let split_at = jp_sse
        .windows(3)
        .position(|w| w == "\u{6771}".as_bytes())
        .expect("utf8 bytes")
        + 1;
    let split_reply = ScriptedTcpReply::delayed(
        0,
        0,
        vec![jp_sse[..split_at].to_vec(), jp_sse[split_at..].to_vec()],
    );

    let replies = vec![
        // 1. OpenAI: -1 -> 0 slot convergence + null prompt_ms + split timings merge + split UTF-8.
        split_reply,
        // 2. OpenAI: repeat same prefix with omitted id_slot + positive cache_n -> kv_prefix_reused == true.
        ScriptedTcpReply::instant(openai_sse_body(
            None,
            &["hit"],
            "stop",
            Some("\"timings\":{\"cache_n\":24,\"prompt_n\":6,\"predicted_n\":1}"),
        )),
        // 3. OpenAI: omitted id_slot with zero cache evidence -> kv_prefix_reused == false (anti-false-positive).
        ScriptedTcpReply::instant(openai_sse_body(None, &["no-cache-ev"], "stop", None)),
        // 3b. OpenAI: prefix B switch without erase_slot -> client fires cache_prompt:false.
        ScriptedTcpReply::instant(openai_sse_body(
            None,
            &["prefix-b"],
            "stop",
            Some("\"timings\":{\"cache_n\":0,\"prompt_n\":21,\"predicted_n\":1}"),
        )),
        // 3c. OpenAI: unresolved id_slot:-1 -> fail-closed invalidates active prefix tracker.
        ScriptedTcpReply::instant(openai_sse_body(Some(-1), &["unres"], "stop", None)),
        // 4. OpenAI: HTTP 503 transient retry followed by 200 OK.
        ScriptedTcpReply::instant(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n"),
        ScriptedTcpReply::instant(openai_sse_body(Some(0), &["recovered"], "stop", None)),
        // 5. OpenAI: mid-stream EOF without finish_reason/[DONE] -> fail-closed error.
        ScriptedTcpReply::instant(concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"half\"}}]}\n\n"
        )),
        // 6. NativeCompletion: Japanese particle preservation + nested CJK Deny + GuidedPrefill + Length.
        ScriptedTcpReply::instant(native_sse_body(
            Some(0),
            &["nat-", "len"],
            true,
            Some(concat!(
                "\"timings\":{\"prompt_ms\":4.2,\"predicted_ms\":11.8,",
                "\"predicted_per_second\":84.7,\"cache_n\":16,\"prompt_n\":14,\"predicted_n\":2}"
            )),
        )),
        // 7. Public slot erase when `--slots` disabled -> HTTP 404 fail-closed.
        ScriptedTcpReply::instant(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"),
        // 8. Public slot erase when `--slots` enabled -> HTTP 200 OK.
        ScriptedTcpReply::instant(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"),
        // 9. NativeCompletion after physical slot erase -> clean prime with `"n_keep"` restored.
        ScriptedTcpReply::instant(native_sse_body(
            Some(0),
            &["post-erase"],
            false,
            Some("\"timings\":{\"cache_n\":0,\"prompt_n\":14,\"predicted_n\":1}"),
        )),
    ];

    let server = ScriptedLoopbackServer::spawn(replies);
    let target = LoopbackTarget::ipv4_loopback(server.port).expect("target");
    let mut board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("board")
    .with_runtime(new_runtime(&blueprint), PUBLIC_SPACE);
    let mut client = open_loopback_llama_client(
        LoopbackTransportConfig::conservative(),
        ci_resilient_client_config(),
        None,
    );
    let mut llm_sink = CoalescingEventRing::<32>::new();
    let mut mem_ndjson = MemoryNdjsonTelemetrySink::new(32);

    // 1. OpenAI split UTF-8 + `-1 -> 0` slot + `null` prompt_ms + split timings merge.
    let mut in1 = ShadowLlamaTurnInput::new_chat(
        target,
        PublicText::new("local"),
        PublicText::new("Tokyo check"),
    );
    in1.anchor = Some(ShadowLaneFragment::parse_public("Stable OpenAI Anchor").expect("a"));
    in1.commit_runtime = true;
    let out1 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in1,
        &NullContextProvider,
        mint.mint_public(),
        mint.topology_crc32,
        &mut llm_sink,
    )
    .expect("turn 1");
    assert_eq!(out1.inference.text, "\u{6771}\u{4EAC}!");
    assert_eq!(out1.inference.transport.status, 200);
    assert_eq!(out1.inference.transport.observed_id_slot, Some(0));
    assert!(out1.inference.transport.id_slot_consistent);
    assert_eq!(
        out1.inference.transport.finish_reason,
        Some(FinishReason::Stop)
    );
    assert!(out1.inference.transport.ttft_ms.is_some());
    assert!(out1.inference.transport.mean_itl_ms.is_some());
    let timings1 = out1.inference.server_timings.expect("merged timings");
    assert_eq!(timings1.tokens_cached, Some(12));
    assert_eq!(timings1.tokens_evaluated, Some(19));
    assert_eq!(timings1.tokens_predicted, Some(2));
    assert_eq!(timings1.prompt_us(), None);
    assert_eq!(timings1.predicted_us(), Some(9_500));
    assert_eq!(client.active_public_kv_slot(), Some(0));

    // 2. Same StablePrefix with SSE-omitted `id_slot` + `cache_n = 24` -> confirmed KV hit.
    let out2 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in1,
        &NullContextProvider,
        mint.mint_public(),
        mint.topology_crc32,
        &mut llm_sink,
    )
    .expect("turn 2");
    assert!(out2.inference.kv_prefix_reused);
    assert_eq!(
        out2.inference
            .server_timings
            .and_then(|t| t.tokens_evaluated),
        Some(6)
    );
    assert!(client.active_public_prefix_digest().is_some());

    // 3. Omitted `id_slot` without cache evidence -> suppresses false-positive reuse while
    //    keeping prefix tracking armed for cross-prefix switches.
    let out3 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in1,
        &NullContextProvider,
        mint.mint_public(),
        mint.topology_crc32,
        &mut llm_sink,
    )
    .expect("turn 3");
    assert!(!out3.inference.kv_prefix_reused);
    assert!(client.active_public_prefix_digest().is_some());

    // 3b. Different StablePrefix (Prefix B) without erase_slot -> fires `cache_prompt: false`.
    let mut in_b = in1.clone();
    in_b.anchor = Some(ShadowLaneFragment::parse_public("Different OpenAI Anchor B").expect("b"));
    let out3b = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in_b,
        &NullContextProvider,
        mint.mint_public(),
        mint.topology_crc32,
        &mut llm_sink,
    )
    .expect("turn 3b prefix switch");
    assert!(out3b.inference.cache_prompt_forced_off);
    assert!(!out3b.inference.kv_prefix_reused);
    assert!(client.active_public_prefix_digest().is_some());

    // 3c. Returning to Prefix A after Prefix B forces cache_prompt:false, and unresolved
    //     `id_slot: -1` fail-closed invalidates active prefix tracker and latches slot dirty.
    let out3c = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in1,
        &NullContextProvider,
        mint.mint_public(),
        mint.topology_crc32,
        &mut llm_sink,
    )
    .expect("turn 3c unresolved slot");
    assert!(out3c.inference.cache_prompt_forced_off);
    assert!(!out3c.inference.kv_prefix_reused);
    assert_eq!(client.active_public_prefix_digest(), None);

    // 4. HTTP 503 transient retry -> succeeds on attempt 2.
    let out4 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in1,
        &NullContextProvider,
        mint.mint_public(),
        mint.topology_crc32,
        &mut llm_sink,
    )
    .expect("turn 4 retry");
    assert_eq!(out4.inference.attempts, 2);
    assert_eq!(out4.inference.text, "recovered");

    // 5. Mid-stream EOF -> fail-closed error, records honest failure telemetry, and latches
    //    slot 0 dirty so the next turn forces `cache_prompt: false`.
    let err5 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in1,
        &NullContextProvider,
        mint.mint_public(),
        mint.topology_crc32,
        &mut llm_sink,
    )
    .expect_err("mid-stream EOF must fail closed");
    assert!(matches!(err5, KitError::Llama(_)));
    assert_eq!(client.active_public_prefix_digest(), None);
    let fail_tel = client
        .last_public_failure_telemetry()
        .expect("failed public turn must record partial failure telemetry");
    assert_eq!(fail_tel.attempts, 1);
    assert_eq!(
        fail_tel.abort_reason,
        liminika_llama::ArbiterAbortReason::None
    );

    // 6. NativeCompletion: Japanese particle preservation + nested CJK Deny + GuidedPrefill + Length.
    let jp_deny = "\u{79D8}\u{5BC6}\u{306E}\u{9375}";
    let jp_pull = concat!(
        "\u{4ECA}\u{65E5}\u{306E}\u{5929}\u{6C17} ",
        "\u{79D8}\u{5BC6}\u{79D8}\u{5BC6}\u{306E}\u{9375}\u{306E}\u{9375}"
    );
    let mut nat_req = PublicCompletionRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        PublicText::new("Summarize"),
    );
    nat_req.guided_prefill = Some(GuidedPrefill::from_static("Answer: ").expect("prefill"));
    let mut in6 = ShadowLlamaTurnInput::new(nat_req);
    in6.ablation_stage = Some(ShadowAblationStage::FramePartition);
    in6.anchor = Some(ShadowLaneFragment::parse_public("Native anchor policy").expect("a"));
    in6.deny = Some(ShadowLaneFragment::parse_public(jp_deny).expect("d"));
    in6.pull = Some(ShadowLaneFragment::parse_public(jp_pull).expect("p"));
    in6.commit_runtime = true;
    let out6 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in6,
        &NullContextProvider,
        mint.mint_public(),
        mint.topology_crc32,
        &mut llm_sink,
    )
    .expect("native turn 6");
    assert_eq!(
        out6.inference.transport.finish_reason,
        Some(FinishReason::Length)
    );
    let replay6 = verify_board_level1_replay(&blueprint, &board).expect("replay 6");
    assert!(replay6.deterministic_match);
    let unified6 = UnifiedLlamaTurnTelemetry::new(&out6).with_replay_report(&replay6);
    emit_unified_llama_turn_ndjson(&mut mem_ndjson, &unified6).expect("emit unified 6");
    let snap = mem_ndjson.snapshot_lines();
    assert_eq!(snap.len(), 1);
    assert!(snap[0].contains("\"finish_reason\":\"length\""));
    assert!(snap[0].contains("\"server_tokens_cached\":16"));
    assert!(snap[0].contains("\"server_tokens_evaluated\":14"));
    assert!(snap[0].contains("\"server_predicted_per_second_milli\":84700"));

    // 7. Public slot erase -> 404 fail-closed.
    let err7 = erase_shadow_llama_public_kv_slot(
        &mut board,
        &mut client,
        target,
        0,
        mint.mint_public(),
        mint.topology_crc32,
        &mut llm_sink,
    )
    .expect_err("404 erase must fail closed");
    assert!(matches!(
        err7,
        KitError::Llama(LlamaClientError::Http(HttpError::HttpStatus {
            status: 404
        }))
    ));

    // 8. Public slot erase -> 200 OK clears dirty-slot latch for slot 0.
    let status8 = erase_shadow_llama_public_kv_slot(
        &mut board,
        &mut client,
        target,
        0,
        mint.mint_public(),
        mint.topology_crc32,
        &mut llm_sink,
    )
    .expect("200 erase must succeed");
    assert_eq!(status8, 200);
    assert_eq!(client.active_public_prefix_digest(), None);

    // 9. NativeCompletion after physical slot erase primes cleanly with `"cache_prompt":true`
    //    and `"n_keep"`.
    let out9 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in6,
        &NullContextProvider,
        mint.mint_public(),
        mint.topology_crc32,
        &mut llm_sink,
    )
    .expect("native turn 9 after erase");
    assert!(!out9.inference.cache_prompt_forced_off);
    assert!(client.active_public_prefix_digest().is_some());

    let captured = server.finish();
    assert_eq!(captured.len(), 12);
    assert!(captured[3].body.contains("\"cache_prompt\":false"));
    assert!(captured[4].body.contains("\"cache_prompt\":false"));
    // Turn 6 ran immediately after Turn 5 mid-stream EOF -> dirty slot forced cache_prompt:false
    // and omitted `n_keep`, while preserving Japanese particle `\u{306E}` and excising nested CJK.
    let native_post_eof_body = &captured[8].body;
    assert!(native_post_eof_body.contains("\"cache_prompt\":false"));
    assert!(!native_post_eof_body.contains("\"n_keep\":"));
    assert!(native_post_eof_body.contains("\u{4ECA}\u{65E5}\u{306E}\u{5929}\u{6C17}"));
    assert!(!native_post_eof_body.contains("\u{79D8}\u{5BC6}\u{79D8}\u{5BC6}"));
    assert!(native_post_eof_body.contains("Answer: "));
    assert_eq!(
        captured[9].request_line,
        "POST /slots/0?action=erase HTTP/1.1"
    );
    assert_eq!(
        captured[10].request_line,
        "POST /slots/0?action=erase HTTP/1.1"
    );
    // Turn 9 ran after physical slot erase 200 OK -> clean prime emits `"cache_prompt":true`
    // and `"n_keep":`.
    let native_post_erase_body = &captured[11].body;
    assert!(native_post_erase_body.contains("\"cache_prompt\":true"));
    assert!(native_post_erase_body.contains("\"n_keep\":"));
    assert!(native_post_erase_body.contains("Answer: "));
}

#[test]
fn deterministic_simulated_clock_verifies_one_turn_lag_and_consumer_floor_recovery() {
    use liminika_llama::{LlamaSidecarClient, SsePostParams, StreamTransport, TransportTurnTiming};
    use liminika_llm::http::{StreamCompletionSummary, StreamControl};
    use liminika_llm::json_stream::TokenEvent;
    use liminika_platform_net::LoopbackEndpoint;
    use liminika_runtime::{EgressPermit, LoopbackCleanupPermit};

    struct SimulatedClockTransport {
        script: VecDeque<(Option<u32>, Option<u32>)>,
    }

    impl StreamTransport for SimulatedClockTransport {
        fn execute_sse_post(
            &mut self,
            _params: SsePostParams<'_>,
            on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
        ) -> Result<TransportTurnTiming, LlamaClientError> {
            let (ttft_ms, mean_itl_ms) = self.script.pop_front().unwrap_or((Some(10), Some(5)));
            let mut ev = TokenEvent::default();
            ev.text = "ok".to_string();
            ev.finish_reason = Some(FinishReason::Stop);
            ev.id_slot = Some(0);
            let _ = on_event(ev)?;
            Ok(TransportTurnTiming {
                stream: StreamCompletionSummary {
                    status: 200,
                    events_emitted: 1,
                    body_bytes: 16,
                    aborted_early: false,
                    saw_terminal_marker: true,
                    observed_id_slot: Some(0),
                    id_slot_consistent: true,
                },
                ttft_ms,
                mean_itl_ms,
                elapsed_ms: ttft_ms.unwrap_or(0),
            })
        }

        fn post_slot_erase(
            &mut self,
            _endpoint: LoopbackEndpoint,
            _slot_id: u32,
            _auth: Option<&liminika_llm::wire::ConfinedOutboundBearerToken>,
            _permit: LoopbackCleanupPermit,
        ) -> Result<u16, LlamaClientError> {
            Ok(200)
        }

        fn post_public_slot_erase(
            &mut self,
            _endpoint: LoopbackEndpoint,
            _slot_id: u32,
            _auth: Option<&liminika_llm::wire::ConfinedOutboundBearerToken>,
            _permit: EgressPermit,
        ) -> Result<u16, LlamaClientError> {
            Ok(200)
        }
    }

    let blueprint = compile_blueprint();
    let mut mint = ClearanceMint::new(&blueprint);
    let target = LoopbackTarget::ipv4_loopback(8080).expect("target");
    let mut board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FullTreeSearch,
    )
    .expect("board")
    .with_runtime(new_runtime(&blueprint), PUBLIC_SPACE);

    // Consumer-floor EMA (`alpha=1/2`, `hold_ticks=2`): 3 sustained ceiling spikes confirm
    // `pressured=true`, followed by 3 clean turns to clear `pressured` and 1 final turn to
    // observe the recovered 1-turn-lag budget as uncontracted.
    let mut cfg = SidecarClientConfig::new(AxisId::new(0).expect("axis 0"));
    cfg.latency_config = LatencyPressureConfig::consumer_floor();
    let transport = SimulatedClockTransport {
        script: VecDeque::from([
            (Some(4_000), Some(350)), // Turn 0: runs nominal, records spike 1 (ceiling=true)
            (Some(4_000), Some(350)), // Turn 1: runs severe (1-turn lag), records spike 2
            (Some(4_000), Some(350)), // Turn 2: runs severe, records spike 3 (pressured=true)
            (Some(100), Some(10)),    // Turn 3: runs severe, records recovery 1 (ema 14336->16384)
            (Some(100), Some(10)),    // Turn 4: runs moderate, records recovery 2 (streak=1)
            (Some(100), Some(10)),    // Turn 5: runs moderate, records recovery 3 (pressured=false)
            (Some(100), Some(10)),    // Turn 6: observes recovered nominal budget (uncontracted)
        ]),
    };
    let mut client = LlamaSidecarClient::new(transport, cfg);
    let mut llm_sink = CoalescingEventRing::<32>::new();

    let mut run_turn = |idx: u64| {
        let mut inp = ShadowLlamaTurnInput::new_chat(
            target,
            PublicText::new("local"),
            PublicText::new(format!("sim_{idx}")),
        );
        inp.depth1_branches = [
            Some(CompositeBranchInput::interior(12)),
            Some(CompositeBranchInput::interior(30)),
            None,
            None,
        ];
        inp.depth2_branches = [
            Some(CompositeBranchInput::interior(6)),
            Some(CompositeBranchInput::interior(20)),
            None,
            None,
        ];
        inp.commit_runtime = true;
        inp.now_unix_sec = 6_000 + idx * 10;
        execute_shadow_llama_public_turn(
            &mut board,
            &mut client,
            &inp,
            &NullContextProvider,
            mint.mint_public(),
            mint.topology_crc32,
            &mut llm_sink,
        )
        .expect("simulated turn")
    };

    let t0 = run_turn(0);
    assert!(!t0.shadow.pressure_contracted());
    assert!(!t0.shadow.budget_contracted());

    let t1 = run_turn(1);
    assert!(t1.shadow.pressure_contracted());
    assert_eq!(t1.shadow.effective_plan.expand_width_cap(), 1);
    assert_eq!(t1.shadow.effective_plan.expand_depth_cap(), 1);

    let t2 = run_turn(2);
    assert!(t2.shadow.pressure_contracted());
    assert!(t2.inference.latency_sample.pressured);

    let t3 = run_turn(3);
    assert!(t3.shadow.pressure_contracted());
    assert!(t3.inference.latency_sample.pressured);
    assert!(!t3.inference.latency_sample.ceiling_or_fault);

    let t4 = run_turn(4);
    assert!(t4.shadow.pressure_contracted());
    assert_eq!(t4.shadow.effective_plan.expand_width_cap(), 2);
    assert!(t4.inference.latency_sample.pressured);

    let t5 = run_turn(5);
    assert!(t5.shadow.pressure_contracted());
    assert!(!t5.inference.latency_sample.pressured);

    let t6 = run_turn(6);
    assert!(!t6.shadow.pressure_contracted());
    assert!(!t6.shadow.budget_contracted());
    assert_eq!(t6.shadow.effective_plan.expand_width_cap(), 4);
    assert_eq!(t6.shadow.effective_plan.expand_depth_cap(), 4);
}
