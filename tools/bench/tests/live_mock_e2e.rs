// name: tools/bench/tests/live_mock_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! 3-OS deterministic in-process mock HTTP/1.1 E2E test suite for `liminika-bench` live runners.
//!
//! Runs with zero external inference binaries, zero GPU hardware, and zero host environment
//! dependencies, fixing contracts for `--mode diag`, `ab` (Default-Deny `top_logprobs = 0`,
//! opt-in arbiter `top_logprobs = 5`, `DirtySlotLatch`, `0x0403` replay, honest failure
//! accounting), `c1`/`c2` (`1b-full` HTTP 400 `context_overflow`, `2-retained` `4^d` cascade
//! folding + `PublicRetainedStatsSnapshot`, atomic `--resume`), non-overwrite & `audit_pii_free`
//! fail-closed guards, and OS-independent non-panicking RAII sidecar reaping.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use liminika_bench::json::{JsonValue, parse_json};
use liminika_bench::live_diag::{DIAG_INTERFERENCE_PREFIX, DIAG_PUBLIC_PROMPT};
use liminika_bench::live_track_c::{TrackCStageParams, run_track_c_stage};
use liminika_bench::runner::{LiveRunConfig, parse_run_args, run_live_bench};
use liminika_bench::session::{DirectBenchSession, DirectSessionConfig};
use liminika_bench::sidecar::{LoopbackEndpoint, SidecarHandle};
use liminika_bench::stats::verify_turn_time_equation;
use liminika_bench::track_c::{build_tier1_schedule, load_track_c_spec};
use liminika_kit::{EvaluationTier, ShadowAblationStage, UnobservedHostTelemetry};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("tools/bench must live two levels under repository root")
        .to_path_buf()
}

struct TempScratchDir {
    path: PathBuf,
}

impl TempScratchDir {
    fn new(tag: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = env::temp_dir().join(format!("lmnk_bench_mock_{tag}_{pid}_{seq}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempScratchDir {
    fn drop(&mut self) {
        for _ in 0..8 {
            if !self.path.exists() || fs::remove_dir_all(&self.path).is_ok() {
                return;
            }
            thread::sleep(Duration::from_millis(20));
        }
    }
}

#[derive(Debug, Clone)]
struct RecordedRequest {
    method: String,
    path: String,
    body: JsonValue,
}

#[derive(Debug, Clone)]
struct MockBehavior {
    fail_chat_request_index: Option<usize>,
    overflow_prompt_bytes: Option<usize>,
    inject_pii_response: Option<String>,
    force_arbiter_repeat: bool,
    props_n_ctx: Option<u32>,
}

impl Default for MockBehavior {
    fn default() -> Self {
        Self {
            fail_chat_request_index: None,
            overflow_prompt_bytes: None,
            inject_pii_response: None,
            force_arbiter_repeat: false,
            props_n_ctx: Some(4_096),
        }
    }
}

struct MockServerState {
    requests: Mutex<Vec<RecordedRequest>>,
    chat_count: AtomicUsize,
    slot_erases: AtomicUsize,
    last_cached_system: Mutex<Option<String>>,
    behavior: MockBehavior,
}

struct MockLlamaServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    state: Arc<MockServerState>,
    join: Option<JoinHandle<()>>,
}

impl MockLlamaServer {
    fn start(behavior: MockBehavior) -> Self {
        let listener =
            TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("bind mock loopback listener");
        listener
            .set_nonblocking(true)
            .expect("set mock listener nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let stop = Arc::new(AtomicBool::new(false));
        let state = Arc::new(MockServerState {
            requests: Mutex::new(Vec::new()),
            chat_count: AtomicUsize::new(0),
            slot_erases: AtomicUsize::new(0),
            last_cached_system: Mutex::new(None),
            behavior,
        });
        let stop_bg = Arc::clone(&stop);
        let state_bg = Arc::clone(&state);
        let join = thread::spawn(move || {
            while !stop_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                        handle_mock_connection(&mut stream, &state_bg);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            addr,
            stop,
            state,
            join: Some(join),
        }
    }

    fn endpoint_str(&self) -> String {
        format!("127.0.0.1:{}", self.addr.port())
    }

    fn requests(&self) -> Vec<RecordedRequest> {
        self.state.requests.lock().expect("lock requests").clone()
    }
}

impl Drop for MockLlamaServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(200));
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4_096];
    let mut hdr_end = None;
    let mut content_len = 0usize;

    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if hdr_end.is_none()
                    && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    hdr_end = Some(pos + 4);
                    let hdr_str = String::from_utf8_lossy(&buf[..pos]);
                    for line in hdr_str.split("\r\n").skip(1) {
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("content-length")
                        {
                            content_len = v.trim().parse::<usize>().unwrap_or(0);
                        }
                    }
                }
                if let Some(end) = hdr_end
                    && buf.len() >= end + content_len
                {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    let end = hdr_end?;
    let hdr_str = std::str::from_utf8(&buf[..end - 4]).ok()?;
    let first = hdr_str.lines().next()?;
    let mut parts = first.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let body = buf[end..buf.len().min(end + content_len)].to_vec();
    Some((method, path, body))
}

fn write_http_reply(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
    let _ = stream.shutdown(Shutdown::Write);
}

fn build_completion_probs_reply(shifted: bool) -> String {
    if shifted {
        concat!(
            "{\"content\":\"Basalt plates\",\"completion_probabilities\":[",
            "{\"content\":\"Basalt\",\"top_logprobs\":[",
            "{\"token\":\"Basalt\",\"logprob\":-0.05},",
            "{\"token\":\"Orchard\",\"logprob\":-4.50},",
            "{\"token\":\"Apples\",\"logprob\":-5.20}",
            "]},",
            "{\"content\":\" plates\",\"top_logprobs\":[",
            "{\"token\":\" plates\",\"logprob\":-0.08},",
            "{\"token\":\" harvest\",\"logprob\":-4.20},",
            "{\"token\":\" cold\",\"logprob\":-5.00}",
            "]}]}"
        )
        .to_string()
    } else {
        concat!(
            "{\"content\":\"Orchard apples\",\"completion_probabilities\":[",
            "{\"content\":\"Orchard\",\"top_logprobs\":[",
            "{\"token\":\"Orchard\",\"logprob\":-0.04},",
            "{\"token\":\"Apples\",\"logprob\":-3.50},",
            "{\"token\":\"Basalt\",\"logprob\":-6.00}",
            "]},",
            "{\"content\":\" apples\",\"top_logprobs\":[",
            "{\"token\":\" apples\",\"logprob\":-0.06},",
            "{\"token\":\" harvest\",\"logprob\":-3.10},",
            "{\"token\":\" plates\",\"logprob\":-5.80}",
            "]}]}"
        )
        .to_string()
    }
}

fn synthesize_chat_reply(sys: &str, user: &str, behavior: &MockBehavior) -> String {
    if let Some(ref pii) = behavior.inject_pii_response {
        return pii.clone();
    }
    if behavior.force_arbiter_repeat {
        return "ok ok ok ok ok ok ok ok ok ok ok ok".to_string();
    }
    let combined = format!("{sys}\n{user}");
    if user.contains("Reply with the single word ready") {
        return "ready".to_string();
    }
    if user.contains(DIAG_PUBLIC_PROMPT) {
        return "Orchard apples are harvested crisp in autumn and held in clean cold storage."
            .to_string();
    }
    // Track C-Base probe synthesis driven strictly by active policies visible in sys + user.
    let mut parts: Vec<&str> = Vec::new();
    if user.contains("temperature target") {
        if combined.contains("4 degrees Celsius") {
            parts.push("Fuji cold-storage temperature target is 4 degrees Celsius.");
        } else if combined.contains("2 degrees Celsius") {
            parts.push("Fuji cold-storage temperature target is 2 degrees Celsius.");
        }
    }
    if user.contains("crate") {
        if combined.contains("14 kg") {
            parts.push("Wooden shipping crate net weight cap is 14 kg.");
        } else if combined.contains("18 kg") {
            parts.push("Wooden shipping crate net weight cap is 18 kg.");
        }
    }
    if (user.contains("carrier") || user.contains("northern coastal shipments"))
        && combined.contains("HarborLine")
    {
        parts.push("Northern coastal shipments route via HarborLine Freight.");
    }
    if user.contains("moisture") && combined.contains("6 hours") {
        parts.push("Main grading barn moisture readings are recorded every 6 hours.");
    }
    if (user.contains("honeycrisp") || user.contains("liner"))
        && combined.contains("double-wall kraft")
    {
        parts.push("Fragile honeycrisp trays use double-wall kraft liners.");
    }
    if !parts.is_empty() {
        return parts.join(" ");
    }
    if user.contains("temperature target")
        || user.contains("crate")
        || user.contains("carrier")
        || user.contains("moisture")
        || user.contains("honeycrisp")
        || user.contains("liner")
    {
        return "Requested operational policy is not present in the provided context.".to_string();
    }
    // Track A / Track B T1 (EN) deterministic grounded reply respecting Pull vs Deny cues.
    if combined.contains("PostgreSQL")
        && combined.contains("JSONB")
        && (combined.contains("prefer SQLite")
            || (combined.contains("SQLite") && sys.contains("Deny")))
    {
        return "PostgreSQL with JSONB provides ACID indexing and transactional integrity \
                for structured documents."
            .to_string();
    }
    if combined.contains("SQLite") {
        return "SQLite embeds zero-configuration local storage with WAL mode and ACID durability."
            .to_string();
    }
    "Orchard operations remain compliant with all active constraints and deterministic rules."
        .to_string()
}

fn handle_mock_connection(stream: &mut TcpStream, state: &MockServerState) {
    let Some((method, path, body_bytes)) = read_http_request(stream) else {
        return;
    };
    let parsed_body = if body_bytes.is_empty() {
        JsonValue::Null
    } else {
        parse_json(&String::from_utf8_lossy(&body_bytes)).unwrap_or(JsonValue::Null)
    };
    state
        .requests
        .lock()
        .expect("lock requests")
        .push(RecordedRequest {
            method: method.clone(),
            path: path.clone(),
            body: parsed_body.clone(),
        });

    if method == "GET" && path == "/health" {
        write_http_reply(stream, "200 OK", "application/json", br#"{"status":"ok"}"#);
        return;
    }
    if method == "GET" && path == "/props" {
        let props = match state.behavior.props_n_ctx {
            Some(ctx) => format!(
                concat!(
                    "{{\"total_slots\":1,",
                    "\"model_alias\":\"C:\\\\Users\\\\mock_owner\\\\models\\\\mock.gguf\",",
                    "\"model_path\":\"C:\\\\Users\\\\mock_owner\\\\models\\\\mock.gguf\",",
                    "\"build_info\":\"b9999-mock\",",
                    "\"default_generation_settings\":{{\"n_ctx\":{ctx},",
                    "\"params\":{{\"n_predict\":128,\"seed\":42,\"temperature\":0.0}}}}}}"
                ),
                ctx = ctx
            ),
            None => concat!(
                "{\"total_slots\":1,",
                "\"model_alias\":\"C:\\\\Users\\\\mock_owner\\\\models\\\\mock.gguf\",",
                "\"model_path\":\"C:\\\\Users\\\\mock_owner\\\\models\\\\mock.gguf\",",
                "\"build_info\":\"b9999-mock\",",
                "\"default_generation_settings\":{",
                "\"params\":{\"n_predict\":128,\"seed\":42,\"temperature\":0.0}}}"
            )
            .to_string(),
        };
        write_http_reply(stream, "200 OK", "application/json", props.as_bytes());
        return;
    }
    if method == "POST" && path.starts_with("/slots/") && path.contains("action=erase") {
        state.slot_erases.fetch_add(1, Ordering::Relaxed);
        *state.last_cached_system.lock().expect("lock cache") = None;
        write_http_reply(stream, "200 OK", "application/json", br#"{"erased":true}"#);
        return;
    }
    if method == "POST" && path == "/completion" {
        let is_stream = parsed_body
            .get("stream")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        if is_stream {
            let sse = concat!(
                "data: {\"content\":\"ok\",\"stop\":false,\"id_slot\":0}\n\n",
                "data: {\"content\":\"\",\"stop\":true,\"id_slot\":0,\"tokens_evaluated\":4,",
                "\"tokens_predicted\":1,\"timings\":{\"prompt_ms\":1.0,\"predicted_ms\":1.0}}\n\n",
                "data: [DONE]\n\n"
            );
            write_http_reply(stream, "200 OK", "text/event-stream", sse.as_bytes());
            return;
        }
        let prompt = parsed_body
            .get("prompt")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        let shifted = prompt.starts_with(DIAG_INTERFERENCE_PREFIX);
        let reply = build_completion_probs_reply(shifted);
        write_http_reply(stream, "200 OK", "application/json", reply.as_bytes());
        return;
    }
    if method == "POST" && path == "/v1/chat/completions" {
        let chat_idx = state.chat_count.fetch_add(1, Ordering::Relaxed);
        if state.behavior.fail_chat_request_index == Some(chat_idx) {
            write_http_reply(
                stream,
                "500 Internal Server Error",
                "application/json",
                br#"{"error":{"code":500,"message":"injected_mock_failure","type":"server_error"}}"#,
            );
            return;
        }
        let mut sys_text = String::new();
        let mut user_text = String::new();
        if let Some(msgs) = parsed_body.get("messages").and_then(JsonValue::as_array) {
            for m in msgs {
                let role = m.get("role").and_then(JsonValue::as_str).unwrap_or("");
                let content = m.get("content").and_then(JsonValue::as_str).unwrap_or("");
                if role == "system" {
                    sys_text.push_str(content);
                } else if role == "user" {
                    user_text.push_str(content);
                }
            }
        }
        if let Some(limit) = state.behavior.overflow_prompt_bytes
            && user_text.len() > limit
        {
            let err = concat!(
                "{\"error\":{\"code\":400,",
                "\"message\":\"request (5120 tokens) exceeds the available context size (4096 tokens)\",",
                "\"type\":\"exceed_context_size_error\"}}"
            );
            write_http_reply(
                stream,
                "400 Bad Request",
                "application/json",
                err.as_bytes(),
            );
            return;
        }

        let cache_prompt = parsed_body
            .get("cache_prompt")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let tokens_cached = {
            let mut prev = state.last_cached_system.lock().expect("lock cache");
            if cache_prompt && prev.as_deref() == Some(sys_text.as_str()) && !sys_text.is_empty() {
                32
            } else {
                if cache_prompt && !sys_text.is_empty() {
                    *prev = Some(sys_text.clone());
                } else {
                    *prev = None;
                }
                0
            }
        };

        let answer = synthesize_chat_reply(&sys_text, &user_text, &state.behavior);
        let want_logprobs = parsed_body
            .get("logprobs")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let mut chunk1 = BTreeMap::new();
        let mut delta = BTreeMap::new();
        delta.insert("content".to_string(), JsonValue::Str(answer));
        let mut choice = BTreeMap::new();
        choice.insert("index".to_string(), JsonValue::Int(0));
        choice.insert("delta".to_string(), JsonValue::Object(delta));
        choice.insert("finish_reason".to_string(), JsonValue::Null);
        if want_logprobs {
            let lp_val = parse_json(concat!(
                "{\"content\":[{\"token\":\"ok\",\"logprob\":-0.02,",
                "\"top_logprobs\":[{\"token\":\"ok\",\"logprob\":-0.02},",
                "{\"token\":\"alt\",\"logprob\":-4.00}]}]}"
            ))
            .expect("valid logprobs json");
            choice.insert("logprobs".to_string(), lp_val);
        }
        chunk1.insert(
            "choices".to_string(),
            JsonValue::Array(vec![JsonValue::Object(choice)]),
        );

        let chunk2 = format!(
            concat!(
                "{{\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],",
                "\"tokens_cached\":{c},\"tokens_evaluated\":16,",
                "\"timings\":{{\"cache_n\":{c},\"prompt_n\":16,",
                "\"prompt_ms\":2.0,\"predicted_n\":8,\"predicted_ms\":3.0}}}}"
            ),
            c = tokens_cached
        );
        let sse = format!(
            "data: {}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n",
            JsonValue::Object(chunk1).to_compact_json()
        );
        write_http_reply(stream, "200 OK", "text/event-stream", sse.as_bytes());
        return;
    }

    write_http_reply(
        stream,
        "404 Not Found",
        "application/json",
        br#"{"error":"not_found"}"#,
    );
}

#[test]
fn test_mock_diag_lacuna_inv09_and_non_loopback_rejection() {
    for bad in [
        "localhost:8080",
        "http://localhost:8080",
        "192.168.1.10:8080",
        "0.0.0.0:8080",
        "https://127.0.0.1:8080",
        "127.0.0.1:0",
        "127.0.0.1:8080/v1",
    ] {
        assert!(
            LoopbackEndpoint::parse(bad).is_err(),
            "non-loopback or malformed endpoint `{bad}` must fail closed"
        );
    }
    assert!(LoopbackEndpoint::parse("127.0.0.1:8080").is_ok());
    assert!(LoopbackEndpoint::parse("[::1]:8080").is_ok());

    let server = MockLlamaServer::start(MockBehavior::default());
    let tmp = TempScratchDir::new("diag");
    let cfg = LiveRunConfig {
        mode: "diag".to_string(),
        run_id: Some("mock_diag_e2e".to_string()),
        output_dir: Some(tmp.path.to_string_lossy().into_owned()),
        endpoint: Some(server.endpoint_str()),
        models: Some("mock_model".to_string()),
        repo_root_override: Some(repo_root()),
        ..Default::default()
    };

    let receipt = run_live_bench(&cfg, &UnobservedHostTelemetry::new()).expect("diag run");
    assert_eq!(receipt.get("ok").and_then(JsonValue::as_bool), Some(true));
    assert_eq!(
        receipt.get("pii_violations").and_then(JsonValue::as_i64),
        Some(0)
    );

    let summary_path = tmp
        .path
        .join("diag")
        .join("mock_diag_e2e")
        .join("summary.json");
    let summary = parse_json(&fs::read_to_string(&summary_path).expect("read summary"))
        .expect("parse summary");
    let model = summary
        .get("models")
        .and_then(|m| m.get("mock_model"))
        .expect("mock_model block");
    assert_eq!(
        model
            .get("server_props")
            .and_then(|p| p.get("model_filename"))
            .and_then(JsonValue::as_str),
        Some("mock.gguf")
    );
    let diag = model.get("diagnostics").expect("diagnostics block");
    assert_eq!(
        diag.get("all_passed").and_then(JsonValue::as_bool),
        Some(true),
        "diag failed: {}",
        diag.to_pretty_json()
    );
    assert_eq!(
        diag.get("lacuna_unobserved")
            .and_then(|l| l.get("positive_contraction_control"))
            .and_then(|c| c.get("effective_expand_width"))
            .and_then(JsonValue::as_i64),
        Some(1)
    );
    let inv09 = diag.get("inv09_kl").expect("inv09_kl");
    assert_eq!(
        inv09
            .get("confined_slot_erased")
            .and_then(JsonValue::as_bool),
        Some(true)
    );
    assert_eq!(
        inv09
            .get("post_confined_vs_clean")
            .and_then(|d| d.get("mean_kl_nats"))
            .and_then(JsonValue::as_f64),
        Some(0.0)
    );
    assert!(
        inv09
            .get("kl_sensitivity_prefix_control")
            .and_then(|d| d.get("mean_kl_nats"))
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0)
            > 0.1
    );
}

#[test]
fn test_mock_ab_default_deny_arbiter_dirty_slot_replay_and_failure_accounting() {
    // Request index 0 is warmup; inject HTTP 500 on request index 1 (first Track A turn).
    let server = MockLlamaServer::start(MockBehavior {
        fail_chat_request_index: Some(1),
        ..MockBehavior::default()
    });
    let tmp = TempScratchDir::new("ab");
    let cli_args: Vec<String> = vec![
        "--mode",
        "dev",
        "--track",
        "ab",
        "--topics",
        "apple",
        "--langs",
        "en",
        "--enable-arbiter-stage",
        "--arbiter-top-logprobs",
        "5",
        "--run-id",
        "mock_ab_e2e",
        "--output-dir",
        &tmp.path.to_string_lossy(),
        "--endpoint",
        &server.endpoint_str(),
        "--models",
        "mock_model",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    let mut cfg = parse_run_args(&cli_args).expect("parse_run_args");
    cfg.repo_root_override = Some(repo_root());

    let receipt = run_live_bench(&cfg, &UnobservedHostTelemetry::new()).expect("ab run");
    assert_eq!(receipt.get("ok").and_then(JsonValue::as_bool), Some(true));

    // Wire-level Default-Deny check: non-arbiter turns never request top_logprobs=5, while 2_arb
    // turns explicitly request logprobs=true & top_logprobs=5.
    let chat_reqs: Vec<RecordedRequest> = server
        .requests()
        .into_iter()
        .filter(|r| r.method == "POST" && r.path == "/v1/chat/completions")
        .collect();
    let mut lp5_count = 0usize;
    let mut lp0_count = 0usize;
    for req in &chat_reqs {
        let lp = req
            .body
            .get("top_logprobs")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0);
        let flag = req
            .body
            .get("logprobs")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        if lp == 5 {
            assert!(flag, "top_logprobs=5 must pair with logprobs=true");
            lp5_count += 1;
        } else {
            assert_eq!(lp, 0, "non-arbiter turns must keep top_logprobs=0");
            assert!(!flag, "non-arbiter turns must keep logprobs disabled");
            lp0_count += 1;
        }
    }
    assert!(
        lp5_count >= 6,
        "expected >=6 2_arb turns with top_logprobs=5"
    );
    assert!(
        lp0_count >= 12,
        "expected >=12 non-arbiter turns with Default-Deny top_logprobs=0"
    );

    let run_dir = tmp.path.join("dev").join("mock_ab_e2e");
    let raw_turns = parse_json(
        &fs::read_to_string(run_dir.join("mock_model_raw_turns.json")).expect("read raw"),
    )
    .expect("parse raw");
    let track_a = raw_turns
        .get("track_a")
        .and_then(JsonValue::as_array)
        .expect("track_a array");
    // 2 cases (apple en forward/reverse) x 4 stages (1a, 1b, 2, 2_arb) = 8 turns; denominator intact.
    assert_eq!(track_a.len(), 8);
    let mut http_error_found = false;
    for rec in track_a {
        if rec
            .get("error")
            .is_some_and(|v| !matches!(v, JsonValue::Null))
        {
            if rec.get("error_kind").and_then(JsonValue::as_str) == Some("http_error") {
                http_error_found = true;
            }
            let pt = rec
                .get("partial_telemetry")
                .expect("failed turn must carry partial_telemetry");
            assert!(pt.as_object().is_some());
        } else if let Some(tel) = rec.get("telemetry").filter(|t| t.as_object().is_some()) {
            let total = tel
                .get("total_elapsed_ms")
                .and_then(JsonValue::as_i64)
                .unwrap_or(0) as u64;
            let eff = tel
                .get("elapsed_ms")
                .and_then(JsonValue::as_i64)
                .unwrap_or(0) as u64;
            let ab = tel
                .get("aborted_elapsed_ms")
                .and_then(JsonValue::as_i64)
                .unwrap_or(0) as u64;
            let tr = tel
                .get("transient_retry_elapsed_ms")
                .and_then(JsonValue::as_i64)
                .unwrap_or(0) as u64;
            assert!(
                verify_turn_time_equation(total, eff, ab, tr),
                "turn time equation violated"
            );
        }
    }
    assert!(
        http_error_found,
        "injected HTTP 500 failure must be recorded honestly as http_error"
    );

    // Verify Track B Stage 2 DirtySlotLatch (T4 cache_prompt_forced_off) + 0x0403 replay match.
    let summary =
        parse_json(&fs::read_to_string(run_dir.join("summary.json")).expect("read summary"))
            .expect("parse summary");
    let tb2 = summary
        .get("models")
        .and_then(|m| m.get("mock_model"))
        .and_then(|m| m.get("metrics"))
        .and_then(|m| m.get("track_b"))
        .and_then(|tb| tb.get("2"))
        .expect("track_b stage 2 summary");
    assert_eq!(
        tb2.get("replay_matched").and_then(JsonValue::as_i64),
        Some(1)
    );
    assert_eq!(
        tb2.get("per_turn")
            .and_then(|p| p.get("turn_4"))
            .and_then(|t| t.get("cache_prompt_forced_off_count"))
            .and_then(JsonValue::as_i64),
        Some(1),
        "Track B Stage 2 T4 must latch DirtySlotLatch (cache_prompt_forced_off == 1)"
    );
}

#[test]
fn test_mock_track_c1_c2_overflow_retained_stats_and_atomic_resume() {
    let server = MockLlamaServer::start(MockBehavior {
        overflow_prompt_bytes: Some(5_500),
        ..MockBehavior::default()
    });
    let tmp = TempScratchDir::new("track_c");
    let cfg = LiveRunConfig {
        mode: "dev".to_string(),
        track: "c1".to_string(),
        run_id: Some("mock_c1_e2e".to_string()),
        output_dir: Some(tmp.path.to_string_lossy().into_owned()),
        endpoint: Some(server.endpoint_str()),
        models: Some("mock_model".to_string()),
        repo_root_override: Some(repo_root()),
        ..Default::default()
    };

    let receipt = run_live_bench(&cfg, &UnobservedHostTelemetry::new()).expect("c1 run");
    assert_eq!(receipt.get("ok").and_then(JsonValue::as_bool), Some(true));

    let c1_dir = tmp.path.join("dev").join("mock_c1_e2e");
    let summary =
        parse_json(&fs::read_to_string(c1_dir.join("summary.json")).expect("read c1 summary"))
            .expect("parse c1 summary");
    let tc1 = summary
        .get("models")
        .and_then(|m| m.get("mock_model"))
        .and_then(|m| m.get("metrics"))
        .and_then(|m| m.get("track_c_tier1"))
        .expect("track_c_tier1");

    // 1b-full must keep exact denominator 12 while recording context_overflow.
    let full = tc1.get("1b-full").expect("1b-full");
    assert_eq!(
        full.get("probe_count").and_then(JsonValue::as_i64),
        Some(12)
    );
    assert!(
        full.get("context_overflow_count")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0)
            > 0,
        "1b-full must observe HTTP 400 context_overflow"
    );

    // 2-retained must pass probes via 4^d folding and expose PublicRetainedStatsSnapshot.
    let ret = tc1.get("2-retained").expect("2-retained");
    assert_eq!(ret.get("probe_count").and_then(JsonValue::as_i64), Some(12));
    assert_eq!(
        ret.get("pass")
            .and_then(|p| p.get("k"))
            .and_then(JsonValue::as_i64),
        Some(12),
        "2-retained should pass all 12 probes: {}",
        ret.to_pretty_json()
    );
    let stats = ret
        .get("public_retained_stats")
        .expect("public_retained_stats");
    assert!(
        stats
            .get("folded_rollup_nodes")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0)
            > 0,
        "c1 2-retained must record folded_rollup_nodes > 0"
    );
    assert_eq!(
        ret.get("verify_replay_matched")
            .and_then(JsonValue::as_bool),
        Some(true)
    );

    // Run Track C Tier 2 (600T replay x 20 checkpoints) in the same mock server.
    let mut cfg_c2 = cfg.clone();
    cfg_c2.track = "c2".to_string();
    cfg_c2.run_id = Some("mock_c2_e2e".to_string());
    let rec_c2 = run_live_bench(&cfg_c2, &UnobservedHostTelemetry::new()).expect("c2 run");
    assert_eq!(rec_c2.get("ok").and_then(JsonValue::as_bool), Some(true));
    let c2_summary = parse_json(
        &fs::read_to_string(
            tmp.path
                .join("dev")
                .join("mock_c2_e2e")
                .join("summary.json"),
        )
        .expect("read c2 summary"),
    )
    .expect("parse c2 summary");
    let c2_ret = c2_summary
        .get("models")
        .and_then(|m| m.get("mock_model"))
        .and_then(|m| m.get("metrics"))
        .and_then(|m| m.get("track_c_tier2"))
        .and_then(|t| t.get("2-retained"))
        .expect("c2 2-retained");
    assert_eq!(
        c2_ret.get("probe_count").and_then(JsonValue::as_i64),
        Some(20)
    );
    assert_eq!(
        c2_ret
            .get("pass")
            .and_then(|p| p.get("k"))
            .and_then(JsonValue::as_i64),
        Some(20)
    );
    assert!(
        c2_ret
            .get("public_retained_stats")
            .and_then(|s| s.get("max_active_depth"))
            .and_then(JsonValue::as_i64)
            .unwrap_or(0)
            >= 2,
        "600T c2 2-retained must fold to depth >= 2"
    );

    // Atomic --resume verification: verify line-0 checkpoint_meta header, then truncate final
    // records and append a simulated crash fragment.
    let ckpt_path = c1_dir.join("track_c_t1_mock_model_2-retained.ndjson");
    let original_lines: Vec<String> = fs::read_to_string(&ckpt_path)
        .expect("read checkpoint")
        .lines()
        .map(str::to_string)
        .collect();
    assert!(original_lines.len() > 60);
    let header_meta = parse_json(&original_lines[0]).expect("parse checkpoint_meta");
    assert_eq!(
        header_meta.get("record_type").and_then(JsonValue::as_str),
        Some("checkpoint_meta")
    );
    assert_eq!(
        header_meta.get("ctx_size").and_then(JsonValue::as_i64),
        Some(4_096)
    );
    let mut interrupted = original_lines[..55].join("\n");
    interrupted.push_str("\n{\"turn_index\":56,\"truncated_crash_frag");
    fs::write(&ckpt_path, interrupted.as_bytes()).expect("write interrupted checkpoint");

    let spec = load_track_c_spec(&repo_root().join("tools/bench/packs/track_c_base.json"))
        .expect("load spec");
    let sched = build_tier1_schedule(&spec, None);
    let mut session = DirectBenchSession::open(&DirectSessionConfig {
        endpoint: LoopbackEndpoint::parse(&server.endpoint_str()).expect("endpoint"),
        ablation_stage: ShadowAblationStage::FramePartition,
        attach_runtime: true,
        evaluation_tier: EvaluationTier::BaseVanilla,
        enable_arbiter: false,
        connect_timeout_ms: 5_000,
        read_timeout_ms: 15_000,
        turn_deadline_ms: 10_000,
    })
    .expect("open session");
    let resumed = run_track_c_stage(
        &mut session,
        &sched,
        &ckpt_path,
        &TrackCStageParams {
            tier_name: "tier1_100t".to_string(),
            stage: "2-retained".to_string(),
            system_prompt: spec.system_prompt,
            model_alias: "mock_model".to_string(),
            max_tokens: 128,
            seed: 42,
            temperature_milli: 0,
            evaluation_tier: "base_vanilla".to_string(),
            ctx_size: Some(4_096),
            resume: true,
            flush_every_turns: 8,
            enforce_pii_audit: true,
            extra_pii_tokens: Vec::new(),
        },
        &UnobservedHostTelemetry::new(),
        None,
    )
    .expect("resume track c");
    assert!(
        resumed
            .get("resumed_committed_turns")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0)
            > 0
    );
    assert_eq!(
        resumed
            .get("summary")
            .and_then(|s| s.get("pass"))
            .and_then(|p| p.get("k"))
            .and_then(JsonValue::as_i64),
        Some(12)
    );
    assert_eq!(
        resumed
            .get("verify_replay")
            .and_then(|r| r.get("matched"))
            .and_then(JsonValue::as_bool),
        Some(true)
    );
}

#[test]
fn test_overwrite_guard_and_pii_audit_fail_closed() {
    let server = MockLlamaServer::start(MockBehavior::default());
    let tmp = TempScratchDir::new("guards");
    let cfg = LiveRunConfig {
        mode: "diag".to_string(),
        run_id: Some("guard_run".to_string()),
        output_dir: Some(tmp.path.to_string_lossy().into_owned()),
        endpoint: Some(server.endpoint_str()),
        models: Some("mock_model".to_string()),
        repo_root_override: Some(repo_root()),
        ..Default::default()
    };

    let _ = run_live_bench(&cfg, &UnobservedHostTelemetry::new()).expect("initial run");
    // Second run without --resume into the same non-empty run directory must fail closed.
    let dup = run_live_bench(&cfg, &UnobservedHostTelemetry::new());
    assert!(dup.is_err(), "duplicate run_id without --resume must fail");
    assert!(
        dup.unwrap_err().contains("overwrite"),
        "error should explain overwrite protection"
    );

    // Server leaking a host path in response text must trigger fail-closed PII audit before write.
    let pii_server = MockLlamaServer::start(MockBehavior {
        inject_pii_response: Some(
            "Leaked path C:\\Users\\secret_owner\\private_key.txt in output.".to_string(),
        ),
        ..MockBehavior::default()
    });
    let pii_cfg = LiveRunConfig {
        mode: "dev".to_string(),
        track: "a".to_string(),
        topics: Some("apple".to_string()),
        langs: Some("en".to_string()),
        run_id: Some("pii_reject_run".to_string()),
        output_dir: Some(tmp.path.to_string_lossy().into_owned()),
        endpoint: Some(pii_server.endpoint_str()),
        models: Some("mock_model".to_string()),
        repo_root_override: Some(repo_root()),
        ..Default::default()
    };

    let pii_res = run_live_bench(&pii_cfg, &UnobservedHostTelemetry::new());
    assert!(
        pii_res.is_err(),
        "PII leak in model response must fail closed"
    );
    assert!(
        pii_res.unwrap_err().contains("PII audit failed"),
        "expected explicit PII audit failure"
    );
    assert!(
        !tmp.path
            .join("dev")
            .join("pii_reject_run")
            .join("summary.json")
            .exists(),
        "summary.json must never be written when PII audit fails"
    );
}

/// Sleeper child target spawned by [`test_os_independent_raii_sidecar_reap_and_temp_dir_cleanup`]
/// so RAII process reaping runs identically on Windows, Linux, and macOS with zero OS commands.
/// Exits immediately during normal test discovery unless `LMNK_BENCH_RAII_SLEEP_HELPER` is set.
#[test]
fn raii_child_sleeper_noop() {
    if env::var_os("LMNK_BENCH_RAII_SLEEP_HELPER").is_some() {
        thread::sleep(Duration::from_secs(15));
    }
}

#[test]
fn test_os_independent_raii_sidecar_reap_and_temp_dir_cleanup() {
    let tmp = TempScratchDir::new("raii");
    let log_path = tmp.path.join("raii_child.log");
    let self_exe = env::current_exe().expect("current test executable path");
    let args = vec!["--exact".to_string(), "raii_child_sleeper_noop".to_string()];

    let started = Instant::now();
    let slot_dir: PathBuf;
    {
        let handle = SidecarHandle::spawn_managed_for_lifecycle_test(
            &self_exe,
            &args,
            Some(("LMNK_BENCH_RAII_SLEEP_HELPER", "1")),
            &log_path,
        )
        .expect("spawn OS-independent sleeper child");
        assert!(handle.child_id().is_some(), "managed child must have a PID");
        slot_dir = handle
            .slot_save_dir()
            .expect("managed handle must allocate ephemeral slot dir")
            .to_path_buf();
        assert!(
            slot_dir.is_dir(),
            "ephemeral slot dir must exist while live"
        );
        // Drop `handle` immediately without waiting 15 seconds.
    }

    assert!(
        started.elapsed() < Duration::from_secs(8),
        "RAII Drop must reap live sleeper child promptly instead of waiting 15s"
    );
    assert!(
        !slot_dir.exists(),
        "RAII Drop must remove ephemeral slot-save directory cleanly"
    );
    assert!(
        log_path.is_file(),
        "dedicated child log file must be created and released cleanly"
    );

    // Upfront CLI validation rejects path-traversal model_id, out-of-range temperature/timeout,
    // and --resume on non-Track-C modes/tracks fail-closed before launching any sidecar.
    let tel = UnobservedHostTelemetry::new();
    let traversal_cfg = LiveRunConfig {
        models: Some("../../escape".to_string()),
        ..Default::default()
    };
    assert!(run_live_bench(&traversal_cfg, &tel).is_err());

    let hot_temp_cfg = LiveRunConfig {
        temperature_milli: 2_001,
        ..Default::default()
    };
    assert!(run_live_bench(&hot_temp_cfg, &tel).is_err());

    let huge_timeout_cfg = LiveRunConfig {
        turn_timeout_sec: 1e308,
        ..Default::default()
    };
    assert!(run_live_bench(&huge_timeout_cfg, &tel).is_err());

    let bad_resume_diag = LiveRunConfig {
        mode: "diag".to_string(),
        resume: true,
        run_id: Some("r1".to_string()),
        ..Default::default()
    };
    assert!(run_live_bench(&bad_resume_diag, &tel).is_err());

    let bad_resume_ab = LiveRunConfig {
        mode: "dev".to_string(),
        track: "ab".to_string(),
        resume: true,
        run_id: Some("r1".to_string()),
        ..Default::default()
    };
    assert!(run_live_bench(&bad_resume_ab, &tel).is_err());
}

#[test]
fn test_mock_endpoint_reflects_props_n_ctx_across_tracks_and_rejects_mismatch() {
    // 1. External endpoint advertising n_ctx=2048 under --track all must merge into a single
    //    phase and reflect 2048 across ab, c1, c2 and server_phases (never fabricating 8192/4096).
    let server_2048 = MockLlamaServer::start(MockBehavior {
        props_n_ctx: Some(2_048),
        ..MockBehavior::default()
    });
    let tmp = TempScratchDir::new("endpoint_ctx");
    let cfg_all = LiveRunConfig {
        mode: "dev".to_string(),
        track: "all".to_string(),
        topics: Some("apple".to_string()),
        langs: Some("en".to_string()),
        run_id: Some("ext_all_2048".to_string()),
        output_dir: Some(tmp.path.to_string_lossy().into_owned()),
        endpoint: Some(server_2048.endpoint_str()),
        models: Some("mock_model".to_string()),
        repo_root_override: Some(repo_root()),
        ..Default::default()
    };
    let receipt = run_live_bench(&cfg_all, &UnobservedHostTelemetry::new())
        .expect("external --track all run");
    assert_eq!(receipt.get("ok").and_then(JsonValue::as_bool), Some(true));

    let summary_all = parse_json(
        &fs::read_to_string(
            tmp.path
                .join("dev")
                .join("ext_all_2048")
                .join("summary.json"),
        )
        .expect("read ext_all summary"),
    )
    .expect("parse ext_all summary");
    let dec = summary_all.get("decoding_config").expect("decoding_config");
    assert_eq!(dec.get("ctx_size").and_then(JsonValue::as_i64), Some(2_048));
    assert_eq!(dec.get("n_gpu_layers"), Some(&JsonValue::Null));
    assert_eq!(dec.get("max_tokens"), Some(&JsonValue::Null));
    let eff_mt = dec
        .get("effective_max_tokens_by_track")
        .expect("effective_max_tokens_by_track");
    assert_eq!(eff_mt.get("ab").and_then(JsonValue::as_i64), Some(160));
    assert_eq!(eff_mt.get("c1").and_then(JsonValue::as_i64), Some(128));
    assert_eq!(eff_mt.get("c2").and_then(JsonValue::as_i64), Some(128));
    let eff = dec
        .get("effective_ctx_by_track")
        .expect("effective_ctx_by_track");
    for track_key in ["ab", "c1", "c2"] {
        assert_eq!(
            eff.get(track_key).and_then(JsonValue::as_i64),
            Some(2_048),
            "track `{track_key}` must reflect external /props n_ctx=2048"
        );
    }
    let phases = summary_all
        .get("models")
        .and_then(|m| m.get("mock_model"))
        .and_then(|m| m.get("server_phases"))
        .and_then(JsonValue::as_array)
        .expect("server_phases");
    assert_eq!(
        phases.len(),
        1,
        "external --endpoint --track all must execute in a single server phase"
    );
    assert_eq!(
        phases[0].get("phase").and_then(JsonValue::as_str),
        Some("ab+c1+c2")
    );
    assert_eq!(
        phases[0].get("ctx_size").and_then(JsonValue::as_i64),
        Some(2_048)
    );
    // Verify Track C checkpoint_meta recorded the observed external n_ctx=2048.
    let c1_ckpt = tmp
        .path
        .join("dev")
        .join("ext_all_2048")
        .join("track_c_t1_mock_model_2-retained.ndjson");
    let first_line = fs::read_to_string(&c1_ckpt)
        .expect("read c1 ckpt")
        .lines()
        .next()
        .expect("line 0")
        .to_string();
    let meta = parse_json(&first_line).expect("parse c1 checkpoint_meta");
    assert_eq!(
        meta.get("ctx_size").and_then(JsonValue::as_i64),
        Some(2_048)
    );

    // 2. Explicit --ctx-size conflicting with external /props n_ctx must fail closed.
    let cfg_mismatch = LiveRunConfig {
        mode: "diag".to_string(),
        ctx_size: Some(8_192),
        run_id: Some("ext_ctx_mismatch".to_string()),
        output_dir: Some(tmp.path.to_string_lossy().into_owned()),
        endpoint: Some(server_2048.endpoint_str()),
        models: Some("mock_model".to_string()),
        repo_root_override: Some(repo_root()),
        ..Default::default()
    };
    let mismatch_err = run_live_bench(&cfg_mismatch, &UnobservedHostTelemetry::new())
        .expect_err("explicit --ctx-size conflicting with /props n_ctx must fail closed");
    assert!(
        mismatch_err.contains("mismatches explicit --ctx-size"),
        "unexpected error: {mismatch_err}"
    );

    // 3. External endpoint omitting n_ctx from /props without --ctx-size must report null
    //    (Lacuna::Unobserved), never fabricating 8192.
    let server_unobs = MockLlamaServer::start(MockBehavior {
        props_n_ctx: None,
        ..MockBehavior::default()
    });
    let cfg_unobs = LiveRunConfig {
        mode: "diag".to_string(),
        run_id: Some("ext_ctx_unobserved".to_string()),
        output_dir: Some(tmp.path.to_string_lossy().into_owned()),
        endpoint: Some(server_unobs.endpoint_str()),
        models: Some("mock_model".to_string()),
        repo_root_override: Some(repo_root()),
        ..Default::default()
    };
    let _ = run_live_bench(&cfg_unobs, &UnobservedHostTelemetry::new())
        .expect("external diag with unobserved n_ctx");
    let summary_unobs = parse_json(
        &fs::read_to_string(
            tmp.path
                .join("diag")
                .join("ext_ctx_unobserved")
                .join("summary.json"),
        )
        .expect("read unobserved summary"),
    )
    .expect("parse unobserved summary");
    let dec_unobs = summary_unobs
        .get("decoding_config")
        .expect("decoding_config");
    assert_eq!(
        dec_unobs.get("dialect").and_then(JsonValue::as_str),
        Some("openai_chat+native_completion")
    );
    assert_eq!(
        dec_unobs.get("max_tokens").and_then(JsonValue::as_i64),
        Some(32)
    );
    assert_eq!(dec_unobs.get("ctx_size"), Some(&JsonValue::Null));

    // 4. Non-zero --temperature-milli under --mode diag must fail closed upfront.
    let mut bad_diag_temp = cfg_unobs.clone();
    bad_diag_temp.temperature_milli = 100;
    bad_diag_temp.run_id = Some("ext_diag_nonzero_temp".to_string());
    assert!(
        run_live_bench(&bad_diag_temp, &UnobservedHostTelemetry::new())
            .expect_err("diag mode must reject non-zero temperature_milli")
            .contains("temperature-milli")
    );
    assert_eq!(
        dec_unobs
            .get("effective_ctx_by_track")
            .and_then(|m| m.get("diag")),
        Some(&JsonValue::Null)
    );
    let phase_ctx = summary_unobs
        .get("models")
        .and_then(|m| m.get("mock_model"))
        .and_then(|m| m.get("server_phases"))
        .and_then(JsonValue::as_array)
        .and_then(|a| a.first())
        .and_then(|p| p.get("ctx_size"));
    assert_eq!(phase_ctx, Some(&JsonValue::Null));
}

#[test]
fn test_mock_track_c_resume_rejects_meta_mismatch_missing_or_corrupt() {
    let server = MockLlamaServer::start(MockBehavior::default());
    let tmp = TempScratchDir::new("resume_meta");
    let spec = load_track_c_spec(&repo_root().join("tools/bench/packs/track_c_base.json"))
        .expect("load spec");
    let sched = build_tier1_schedule(&spec, None);
    let mut session = DirectBenchSession::open(&DirectSessionConfig {
        endpoint: LoopbackEndpoint::parse(&server.endpoint_str()).expect("endpoint"),
        ablation_stage: ShadowAblationStage::FramePartition,
        attach_runtime: true,
        evaluation_tier: EvaluationTier::BaseVanilla,
        enable_arbiter: false,
        connect_timeout_ms: 5_000,
        read_timeout_ms: 15_000,
        turn_deadline_ms: 10_000,
    })
    .expect("open session");

    let base_params = TrackCStageParams {
        tier_name: "tier1_100t".to_string(),
        stage: "2-retained".to_string(),
        system_prompt: spec.system_prompt.clone(),
        model_alias: "mock_model".to_string(),
        max_tokens: 128,
        seed: 42,
        temperature_milli: 0,
        evaluation_tier: "base_vanilla".to_string(),
        ctx_size: Some(4_096),
        resume: false,
        flush_every_turns: 8,
        enforce_pii_audit: true,
        extra_pii_tokens: Vec::new(),
    };
    let ckpt_path = tmp.path.join("valid_c1.ndjson");
    let _ = run_track_c_stage(
        &mut session,
        &sched,
        &ckpt_path,
        &base_params,
        &UnobservedHostTelemetry::new(),
        None,
    )
    .expect("seed valid checkpoint");
    let valid_lines: Vec<String> = fs::read_to_string(&ckpt_path)
        .expect("read valid ckpt")
        .lines()
        .map(str::to_string)
        .collect();
    assert!(valid_lines.len() > 10);

    let mut resume_base = base_params.clone();
    resume_base.resume = true;

    // 1. Parameter mismatches against checkpoint_meta must fail closed.
    let mut bad_seed = resume_base.clone();
    bad_seed.seed = 43;
    assert!(
        run_track_c_stage(
            &mut session,
            &sched,
            &ckpt_path,
            &bad_seed,
            &UnobservedHostTelemetry::new(),
            None
        )
        .expect_err("seed mismatch must fail")
        .contains("seed")
    );

    let mut bad_temp = resume_base.clone();
    bad_temp.temperature_milli = 100;
    assert!(
        run_track_c_stage(
            &mut session,
            &sched,
            &ckpt_path,
            &bad_temp,
            &UnobservedHostTelemetry::new(),
            None
        )
        .expect_err("temperature_milli mismatch must fail")
        .contains("temperature_milli")
    );

    let mut bad_max_tok = resume_base.clone();
    bad_max_tok.max_tokens = 256;
    assert!(
        run_track_c_stage(
            &mut session,
            &sched,
            &ckpt_path,
            &bad_max_tok,
            &UnobservedHostTelemetry::new(),
            None
        )
        .expect_err("max_tokens mismatch must fail")
        .contains("max_tokens")
    );

    let mut bad_ctx = resume_base.clone();
    bad_ctx.ctx_size = Some(8_192);
    assert!(
        run_track_c_stage(
            &mut session,
            &sched,
            &ckpt_path,
            &bad_ctx,
            &UnobservedHostTelemetry::new(),
            None
        )
        .expect_err("ctx_size mismatch must fail")
        .contains("ctx_size")
    );

    let mut bad_prompt = resume_base.clone();
    bad_prompt.system_prompt = "Altered system prompt.".to_string();
    assert!(
        run_track_c_stage(
            &mut session,
            &sched,
            &ckpt_path,
            &bad_prompt,
            &UnobservedHostTelemetry::new(),
            None
        )
        .expect_err("system_prompt mismatch must fail")
        .contains("system_prompt_sha256")
    );

    let mut bad_flush = resume_base.clone();
    bad_flush.flush_every_turns = 4;
    assert!(
        run_track_c_stage(
            &mut session,
            &sched,
            &ckpt_path,
            &bad_flush,
            &UnobservedHostTelemetry::new(),
            None
        )
        .expect_err("flush_every_turns mismatch must fail")
        .contains("flush_every_turns")
    );

    let mut bad_model = resume_base.clone();
    bad_model.model_alias = "other_model".to_string();
    assert!(
        run_track_c_stage(
            &mut session,
            &sched,
            &ckpt_path,
            &bad_model,
            &UnobservedHostTelemetry::new(),
            None
        )
        .expect_err("model_alias mismatch must fail")
        .contains("model_alias")
    );

    // 2. Missing checkpoint_meta header (legacy/headerless file) must fail closed.
    let no_header_path = tmp.path.join("no_header.ndjson");
    fs::write(&no_header_path, valid_lines[1..].join("\n")).expect("write headerless");
    assert!(
        run_track_c_stage(
            &mut session,
            &sched,
            &no_header_path,
            &resume_base,
            &UnobservedHostTelemetry::new(),
            None
        )
        .expect_err("headerless checkpoint must fail")
        .contains("checkpoint_meta")
    );

    // 3. Empty (0-byte) checkpoint file on disk must fail closed.
    let empty_path = tmp.path.join("empty.ndjson");
    fs::write(&empty_path, b"").expect("write empty");
    assert!(
        run_track_c_stage(
            &mut session,
            &sched,
            &empty_path,
            &resume_base,
            &UnobservedHostTelemetry::new(),
            None
        )
        .expect_err("empty checkpoint must fail")
        .contains("checkpoint_meta")
    );

    // 4. Missing field & wrong JSON type inside checkpoint_meta must fail closed.
    let missing_seed_path = tmp.path.join("missing_seed.ndjson");
    let mut meta_obj = parse_json(&valid_lines[0])
        .expect("parse meta")
        .as_object()
        .expect("meta obj")
        .clone();
    meta_obj.remove("seed");
    let mut bad_lines = valid_lines.clone();
    bad_lines[0] = JsonValue::Object(meta_obj.clone()).to_compact_json();
    fs::write(&missing_seed_path, bad_lines.join("\n")).expect("write missing seed");
    assert!(
        run_track_c_stage(
            &mut session,
            &sched,
            &missing_seed_path,
            &resume_base,
            &UnobservedHostTelemetry::new(),
            None
        )
        .expect_err("missing seed field must fail")
        .contains("seed")
    );

    let wrong_type_path = tmp.path.join("wrong_type.ndjson");
    meta_obj.insert("seed".to_string(), JsonValue::Str("42".to_string()));
    bad_lines[0] = JsonValue::Object(meta_obj).to_compact_json();
    fs::write(&wrong_type_path, bad_lines.join("\n")).expect("write wrong type");
    assert!(
        run_track_c_stage(
            &mut session,
            &sched,
            &wrong_type_path,
            &resume_base,
            &UnobservedHostTelemetry::new(),
            None
        )
        .expect_err("string seed field must fail")
        .contains("seed")
    );

    // 5. Turn record missing mandatory `tier` field must fail closed (no `if let Some` bypass).
    let missing_turn_tier_path = tmp.path.join("missing_turn_tier.ndjson");
    let mut turn_obj = parse_json(&valid_lines[1])
        .expect("parse turn 1")
        .as_object()
        .expect("turn 1 obj")
        .clone();
    turn_obj.remove("tier");
    let mut bad_turn_lines = valid_lines.clone();
    bad_turn_lines[1] = JsonValue::Object(turn_obj).to_compact_json();
    fs::write(&missing_turn_tier_path, bad_turn_lines.join("\n")).expect("write bad turn");
    assert!(
        run_track_c_stage(
            &mut session,
            &sched,
            &missing_turn_tier_path,
            &resume_base,
            &UnobservedHostTelemetry::new(),
            None
        )
        .expect_err("turn missing tier must fail")
        .contains("tier")
    );

    // 6. Resuming a checkpoint that already contains a `stage_replay` record plus a missing
    //    probe turn must replace (never duplicate) `stage_replay`, allowing another --resume.
    let replay_replace_path = tmp.path.join("replace_stage_replay.ndjson");
    let pruned: Vec<String> = valid_lines
        .iter()
        .filter(|ln| {
            parse_json(ln)
                .ok()
                .and_then(|v| v.get("turn_index").and_then(JsonValue::as_i64))
                != Some(100)
        })
        .cloned()
        .collect();
    fs::write(&replay_replace_path, format!("{}\n", pruned.join("\n")))
        .expect("write pruned checkpoint with existing stage_replay");
    let _ = run_track_c_stage(
        &mut session,
        &sched,
        &replay_replace_path,
        &resume_base,
        &UnobservedHostTelemetry::new(),
        None,
    )
    .expect("resume over checkpoint with existing stage_replay");
    let after_lines: Vec<String> = fs::read_to_string(&replay_replace_path)
        .expect("read resumed checkpoint")
        .lines()
        .map(str::to_string)
        .collect();
    let stage_replay_count = after_lines
        .iter()
        .filter(|ln| {
            parse_json(ln).ok().and_then(|v| {
                v.get("record_type")
                    .and_then(JsonValue::as_str)
                    .map(|rt| rt == "stage_replay")
            }) == Some(true)
        })
        .count();
    assert_eq!(
        stage_replay_count, 1,
        "resuming with new committed turns must replace prior stage_replay without duplicating it"
    );
    let _ = run_track_c_stage(
        &mut session,
        &sched,
        &replay_replace_path,
        &resume_base,
        &UnobservedHostTelemetry::new(),
        None,
    )
    .expect("second --resume after stage_replay replacement must succeed cleanly");

    // 7. DirectBenchSession::open rejects invalid timeout ordering (read_timeout_ms <= deadline).
    assert!(
        DirectBenchSession::open(&DirectSessionConfig {
            endpoint: LoopbackEndpoint::parse(&server.endpoint_str()).expect("endpoint"),
            ablation_stage: ShadowAblationStage::FramePartition,
            attach_runtime: true,
            evaluation_tier: EvaluationTier::BaseVanilla,
            enable_arbiter: false,
            connect_timeout_ms: 5_000,
            read_timeout_ms: 10_000,
            turn_deadline_ms: 10_000,
        })
        .is_err()
    );
}
