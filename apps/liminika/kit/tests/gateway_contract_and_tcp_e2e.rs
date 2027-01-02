// name: apps/liminika/kit/tests/gateway_contract_and_tcp_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared contract parity tests (`MemoryGatewayPort` == `LoopbackGatewayPort`), pure WASM
//! `--no-default-features` gateway & broadcast verification, and non-LLM real loopback TCP
//! (`feature = "serve"`) positive + veto witnesses for `CELL-38`.

#[cfg(feature = "serve")]
use std::io::Write;
use std::io::{self, Read};
#[cfg(feature = "serve")]
use std::net::{Shutdown, TcpStream};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(feature = "serve")]
use std::thread;
#[cfg(feature = "serve")]
use std::time::{Duration, Instant};

#[cfg(not(target_arch = "wasm32"))]
use liminika_kit::serve_gateway_threaded;
use liminika_kit::{
    ConfinedByteBuffer, ConfinedInboundBearerToken, DEFAULT_MAX_BODY_BYTES, ExpectedLoopbackHost,
    GatewayError, GatewayHandler, GatewayRequest, GatewayResponder, HARD_MAX_BODY_BYTES,
    Http1Config, HttpMethod, InboundRequestMeta, InboundSecurityPolicy, InboundStream, KitError,
    MANDATORY_SECURITY_HEADERS, MemoryGatewayPort, MemoryInboundStream, SecurityReject,
    attach_locked_broadcast_profile, emit_broadcast_frame, enter_broadcast_mode,
    render_ddmin_map_json, render_ddmin_map_mermaid, serve_gateway_sequential,
    serve_http1_connection,
};
#[cfg(feature = "serve")]
use liminika_kit::{InboundGatewayPort, LoopbackGatewayPort};
#[cfg(feature = "serve")]
use liminika_platform_net::{
    LoopbackBindSpec, LoopbackEndpoint, LoopbackHost, LoopbackListenerConfig,
};
#[cfg(feature = "serve")]
use liminika_runtime::NetError;
use liminika_runtime::{
    MapFilter, Runtime, TelemetryScope, compile_spec_to_blueprint, default_runtime_bounds,
    default_runtime_residual, simulate_lmnk_source_with_graph,
};
use liminika_spec::parse_and_validate_lmnk;

const SHARED_BEARER: &str = "lmnk-gateway-contract-token-7741";

struct ContractGatewayHandler;

impl GatewayHandler for ContractGatewayHandler {
    fn handle<S: InboundStream>(
        &self,
        req: &GatewayRequest<'_>,
        responder: &mut GatewayResponder<'_, S>,
    ) -> Result<(), GatewayError> {
        let _guard = req.auth_guard();
        match (req.method(), req.target()) {
            (HttpMethod::Get, "/status") => responder.send_response(
                200,
                "OK",
                "application/json",
                &[("X-Contract", "shared")],
                br#"{"ok":true}"#,
            ),
            (HttpMethod::Head, "/status") => {
                responder.send_response(200, "OK", "application/json", &[], br#"{"ok":true}"#)
            }
            (HttpMethod::Post, "/echo") => {
                responder.send_response(200, "OK", "application/octet-stream", &[], req.body())
            }
            (HttpMethod::Get, "/stream") => {
                let mut sse = responder.begin_sse(&[("X-Stream", "sse-contract")])?;
                sse.send_event(Some("step"), Some("1"), "line-one\nline-two")?;
                sse.send_event(Some("final"), Some("2"), "complete")?;
                sse.finish()
            }
            _ => responder.send_response(404, "Not Found", "text/plain", &[], b"not-found"),
        }
    }
}

fn build_shared_keepalive_sequence(host_header: &str) -> Vec<u8> {
    format!(
        concat!(
            "GET /status HTTP/1.1\r\n",
            "Host: {h}\r\n",
            "Authorization: Bearer {t}\r\n",
            "Sec-Fetch-Site: none\r\n\r\n",
            "POST /echo HTTP/1.1\r\n",
            "Host: {h}\r\n",
            "Authorization: Bearer {t}\r\n",
            "Content-Length: 11\r\n\r\n",
            "hello-world",
            "HEAD /status HTTP/1.1\r\n",
            "Host: {h}\r\n",
            "Authorization: Bearer {t}\r\n",
            "Connection: close\r\n\r\n",
        ),
        h = host_header,
        t = SHARED_BEARER
    )
    .into_bytes()
}

fn assert_shared_keepalive_contract_response(resp: &str) {
    // 3 consecutive HTTP/1.1 200 OK responses over one Keep-Alive connection.
    assert_eq!(
        resp.matches("HTTP/1.1 200 OK\r\n").count(),
        3,
        "expected 3 Keep-Alive 200 responses, got:\n{resp}"
    );
    assert_eq!(
        resp.matches("X-Content-Type-Options: nosniff\r\n").count(),
        3
    );
    assert_eq!(resp.matches("Cache-Control: no-store\r\n").count(), 3);
    assert!(!resp.contains("Access-Control-"));
    assert!(resp.contains("X-Contract: shared\r\n"));
    assert!(resp.contains(r#"{"ok":true}"#));
    assert!(resp.contains("hello-world"));
    assert!(resp.contains("Connection: keep-alive\r\n"));
    assert!(resp.contains("Connection: close\r\n"));
}

fn assert_shared_sse_contract_response(resp: &str) {
    assert!(
        resp.starts_with("HTTP/1.1 200 OK\r\n"),
        "expected 200 SSE response, got:\n{resp}"
    );
    assert!(resp.contains("Content-Type: text/event-stream; charset=utf-8\r\n"));
    assert!(resp.contains("X-Content-Type-Options: nosniff\r\n"));
    assert!(resp.contains("Cache-Control: no-store\r\n"));
    assert!(resp.contains("Connection: close\r\n"));
    assert!(resp.contains("X-Stream: sse-contract\r\n"));
    assert!(resp.contains("event: step\nid: 1\ndata: line-one\ndata: line-two\n\n"));
    assert!(resp.contains("event: final\nid: 2\ndata: complete\n\n"));
}

struct FailingReader;

impl Read for FailingReader {
    fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
        Err(io::Error::new(
            io::ErrorKind::ConnectionReset,
            "simulated peer reset",
        ))
    }
}

#[test]
fn gateway_wasm_minimal_shared_contract_security_boundary_and_pure_facades() {
    let host = ExpectedLoopbackHost::ipv4_loopback(18_080).expect("valid host");
    let token = ConfinedInboundBearerToken::from_str_checked(SHARED_BEARER).expect("valid bearer");
    let policy = InboundSecurityPolicy::new(host, token, 64).expect("valid policy");
    assert_eq!(MANDATORY_SECURITY_HEADERS.len(), 2);
    assert_eq!(DEFAULT_MAX_BODY_BYTES, 64 * 1024);

    // 1. Shared Keep-Alive + SSE contract on MemoryGatewayPort (works on WASM --no-default-features).
    let port = MemoryGatewayPort::new(host);
    let ka_handle = port.push_raw_connection(build_shared_keepalive_sequence("127.0.0.1:18080"));
    let sse_req = format!(
        "GET /stream HTTP/1.1\r\nHost: 127.0.0.1:18080\r\nAuthorization: Bearer {SHARED_BEARER}\r\n\r\n"
    );
    let sse_handle = port.push_raw_connection(sse_req.into_bytes());
    let stats = serve_gateway_sequential(
        &port,
        &policy,
        Http1Config::conservative(),
        &ContractGatewayHandler,
    )
    .expect("memory sequential serve");
    assert_eq!(stats.accepted_connections, 2);
    assert_eq!(stats.requests_handled, 4);
    assert_eq!(stats.rejections_emitted, 0);
    assert_shared_keepalive_contract_response(&ka_handle.response_text());
    assert_shared_sse_contract_response(&sse_handle.response_text());

    // 2. Threaded serve over MemoryGatewayPort verifies worker joining with zero leaks.
    #[cfg(not(target_arch = "wasm32"))]
    {
        let t_port = MemoryGatewayPort::new(host);
        let t_handle =
            t_port.push_raw_connection(build_shared_keepalive_sequence("127.0.0.1:18080"));
        t_port.push_saturated();
        let t_tok = ConfinedInboundBearerToken::from_str_checked(SHARED_BEARER).expect("tok");
        let t_pol = Arc::new(InboundSecurityPolicy::new(host, t_tok, 64).expect("pol"));
        let t_stats = serve_gateway_threaded(
            &t_port,
            t_pol,
            Http1Config::conservative(),
            Arc::new(ContractGatewayHandler),
        )
        .expect("memory threaded serve");
        assert_eq!(t_stats.accepted_connections, 1);
        assert_eq!(t_stats.workers_joined, 1);
        assert_eq!(t_stats.saturated_rejections, 1);
        assert_eq!(t_stats.requests_handled, 3);
        assert_shared_keepalive_contract_response(&t_handle.response_text());
    }

    // 3. Genuine KitError::Gateway + GatewayError + SecurityReject error paths (0 manual faking).
    let err_ep: KitError = ExpectedLoopbackHost::ipv4_loopback(0).unwrap_err().into();
    assert_eq!(err_ep, KitError::Gateway(GatewayError::InvalidEndpoint));
    assert!(!err_ep.to_string().is_empty());

    let bad_tok: KitError = ConfinedInboundBearerToken::from_str_checked("has space")
        .unwrap_err()
        .into();
    assert_eq!(bad_tok, KitError::Gateway(GatewayError::InvalidBearerToken));

    let tok_cfg = ConfinedInboundBearerToken::from_str_checked("cfg-ok").expect("tok");
    let bad_cfg = InboundSecurityPolicy::new(host, tok_cfg, HARD_MAX_BODY_BYTES + 1).unwrap_err();
    assert_eq!(bad_cfg, GatewayError::InvalidConfig);

    let sec_rej = policy
        .authorize_request(&InboundRequestMeta {
            host: Some("evil.example:18080"),
            has_origin: false,
            sec_fetch_site: None,
            authorization: Some("Bearer lmnk-gateway-contract-token-7741"),
            content_length: 0,
        })
        .unwrap_err();
    let gw_sec: GatewayError = sec_rej.into();
    assert_eq!(
        gw_sec,
        GatewayError::Security(SecurityReject::ForbiddenHost)
    );
    assert_eq!(sec_rej.http_status_code(), 403);
    assert!(!gw_sec.to_string().is_empty());

    let mut cbuf = ConfinedByteBuffer::with_capacity(8);
    assert_eq!(
        cbuf.read_exact_from(&mut FailingReader, 4).unwrap_err(),
        GatewayError::Io(io::ErrorKind::ConnectionReset)
    );
    let (mut timeout_stream, _) = MemoryInboundStream::new(b"abcd".to_vec());
    timeout_stream = timeout_stream.with_timeout_after_bytes(1);
    assert_eq!(
        cbuf.read_exact_from(&mut timeout_stream, 4).unwrap_err(),
        GatewayError::TimedOut
    );

    // Real production path for GatewayError::Net via duplicate loopback bind (AddrInUse).
    #[cfg(feature = "serve")]
    {
        let bind0 =
            liminika_platform_net::LoopbackBindSpec::parse_numeric_loopback_allow_ephemeral(
                "127.0.0.1:0",
            )
            .expect("ephemeral bind spec");
        let listener_cfg = liminika_platform_net::LoopbackListenerConfig::conservative();
        let gw_port_a =
            liminika_kit::LoopbackGatewayPort::bind(bind0, listener_cfg).expect("bind A");
        let dup_spec =
            liminika_platform_net::LoopbackBindSpec::parse_numeric_loopback_allow_ephemeral(
                &gw_port_a.expected_host().canonical_host_header(),
            )
            .expect("dup bind spec");
        assert!(matches!(
            liminika_kit::LoopbackGatewayPort::bind(dup_spec, listener_cfg),
            Err(GatewayError::Net(NetError::Io(_)))
        ));
        drop(gw_port_a);
    }

    // Connection lifetime cap on MemoryInboundStream stops Keep-Alive cleanly after 1 turn.
    let (mut life_stream, life_handle) =
        MemoryInboundStream::new(build_shared_keepalive_sequence("127.0.0.1:18080"));
    life_stream = life_stream.with_connection_lifetime_requests(1);
    let life_sum = serve_http1_connection(
        &mut life_stream,
        &policy,
        Http1Config::conservative(),
        &ContractGatewayHandler,
    )
    .expect("lifetime capped");
    assert_eq!(life_sum.requests_handled, 1);
    assert_eq!(
        life_handle
            .response_text()
            .matches("HTTP/1.1 200 OK")
            .count(),
        1
    );

    // 4. Pure WASM-compatible broadcast & ddmin map renderers operate with zero OS I/O.
    let src = "lmnk 1.0\nspace root {\n  cadence = 1h\n  port p0 { slot = 0\n role = anchor }\n}\n";
    let doc = parse_and_validate_lmnk(src).expect("parse");
    let bp = compile_spec_to_blueprint(
        &doc,
        "wasm_min.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile");
    let mut rt = Runtime::new_public_in_memory(&bp).expect("public runtime");
    let prof_attached = attach_locked_broadcast_profile(&rt).expect("attached locked");
    let frame_a = emit_broadcast_frame(&prof_attached, &rt, MapFilter::All).expect("frame a");
    let prof_locked = enter_broadcast_mode(&mut rt);
    let frame_b = emit_broadcast_frame(&prof_locked, &rt, MapFilter::All).expect("frame b");
    assert_eq!(frame_a.mermaid_map, frame_b.mermaid_map);

    let (graph, sim_report) =
        simulate_lmnk_source_with_graph(src, "wasm_min.lmnk", 2).expect("sim");
    let ddmin_json = render_ddmin_map_json(
        "wasm_min.lmnk",
        &graph,
        &sim_report,
        TelemetryScope::PublicOnly,
    );
    assert!(ddmin_json.starts_with('{') && ddmin_json.trim_end().ends_with('}'));
    assert!(ddmin_json.contains("\"target\": \"wasm_min.lmnk\""));
    assert!(ddmin_json.contains("\"scope\": \"public_only\""));
    assert!(ddmin_json.contains("\"steps_executed\": 2"));
    assert!(ddmin_json.contains("\"passed\": true"));
    let ddmin_mermaid = render_ddmin_map_mermaid(&graph, &sim_report, TelemetryScope::PublicOnly);
    assert!(ddmin_mermaid.contains("flowchart") || ddmin_mermaid.contains("graph "));
    assert!(ddmin_mermaid.contains("root"));

    // Bodyless status codes (204/304) reject non-empty bodies fail-closed and omit
    // Content-Length on 204.
    struct BodylessCheckHandler(bool);
    impl GatewayHandler for BodylessCheckHandler {
        fn handle<S: liminika_kit::InboundStream>(
            &self,
            _req: &GatewayRequest<'_>,
            responder: &mut GatewayResponder<'_, S>,
        ) -> Result<(), GatewayError> {
            if self.0 {
                responder.send_response(204, "No Content", "", &[], b"forbidden-body")
            } else {
                responder.send_response(204, "No Content", "", &[], b"")
            }
        }
    }
    let raw_204 = format!(
        concat!(
            "GET /ping HTTP/1.1\r\n",
            "Host: 127.0.0.1:18080\r\n",
            "Authorization: Bearer {}\r\n",
            "Connection: close\r\n\r\n",
        ),
        SHARED_BEARER
    );
    let (mut ok_204_s, ok_204_h) = MemoryInboundStream::new(raw_204.as_bytes().to_vec());
    serve_http1_connection(
        &mut ok_204_s,
        &policy,
        Http1Config::conservative(),
        &BodylessCheckHandler(false),
    )
    .expect("204 empty body ok");
    let ok_204_resp = ok_204_h.response_text();
    assert!(ok_204_resp.starts_with("HTTP/1.1 204 No Content\r\n"));
    assert!(!ok_204_resp.contains("Content-Length:"));

    let (mut bad_204_s, _) = MemoryInboundStream::new(raw_204.as_bytes().to_vec());
    let err_204 = serve_http1_connection(
        &mut bad_204_s,
        &policy,
        Http1Config::conservative(),
        &BodylessCheckHandler(true),
    )
    .expect_err("204 with non-empty body must fail closed");
    assert_eq!(err_204, GatewayError::HeaderInjection);
}

#[cfg(feature = "serve")]
fn send_and_read_all(addr: &str, raw: &[u8]) -> String {
    let mut sock = TcpStream::connect(addr).expect("connect loopback tcp");
    sock.set_read_timeout(Some(Duration::from_secs(3)))
        .expect("set_read_timeout");
    sock.set_write_timeout(Some(Duration::from_secs(3)))
        .expect("set_write_timeout");
    sock.write_all(raw).expect("write request");
    let _ = sock.flush();
    let mut out = Vec::with_capacity(4_096);
    let mut chunk = [0u8; 4_096];
    loop {
        match sock.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&chunk[..n]),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `CELL-38` Positive Witness: real `127.0.0.1:0` loopback TCP server (`0` LLM) satisfying the
/// identical Keep-Alive + SSE contract as `MemoryGatewayPort`, zero differential interpretation
/// between `ExpectedLoopbackHost` and `LoopbackEndpoint`, and clean non-hanging shutdown with
/// explicit joining of every worker thread (`0` thread leaks).
#[cfg(feature = "serve")]
#[test]
fn gateway_real_loopback_tcp_keepalive_sse_parity_and_clean_shutdown_e2e() {
    // 1. Zero differential interpretation between ExpectedLoopbackHost and LoopbackEndpoint.
    let vectors = [
        "127.0.0.1:8080",
        "127.0.1.5:11434",
        "[::1]:8080",
        "[0:0:0:0:0:0:0:1]:443",
        "",
        "localhost:8080",
        "LOCALHOST:8080",
        "http://127.0.0.1:8080",
        "127.0.0.1:0",
        "[::1]:0",
        "0.0.0.0:8080",
        "[::]:8080",
        "192.168.1.10:8080",
        "8.8.8.8:8080",
        "[fe80::1]:8080",
        "127.0.0.1:08080",
        "127.0.0.01:8080",
        "127.0.0.1:99999",
        "127.0.0.1",
        "user@127.0.0.1:8080",
        "127.0.0.1:8080/path",
        "127.0.0.1:8080\r\nX: 1",
    ];
    for raw in vectors {
        let ep_res = LoopbackEndpoint::parse_numeric_loopback(raw);
        let gw_res = ExpectedLoopbackHost::parse_numeric_loopback(raw);
        assert_eq!(
            ep_res.is_ok(),
            gw_res.is_ok(),
            "differential interpretation detected for `{raw}`"
        );
        if let (Ok(ep), Ok(gw)) = (ep_res, gw_res) {
            assert_eq!(ep.authority_string(), gw.canonical_host_header());
            assert_eq!(ep.port(), gw.port());
            assert_eq!(ep.host().is_ipv6(), gw.is_ipv6());
            assert_eq!(ep.host().ipv4_octets(), gw.ipv4_octets());
            assert_eq!(ExpectedLoopbackHost::from_loopback_endpoint(ep), Ok(gw));
        }
    }

    // 2. Bind ephemeral real loopback TCP port (`127.0.0.1:0`) with zero LLM crates.
    let listener_cfg = LoopbackListenerConfig {
        read_timeout_ms: 1_500,
        write_timeout_ms: 1_500,
        idle_timeout_ms: 5_000,
        request_deadline_ms: 4_000,
        connection_lifetime_ms: 15_000,
        max_concurrent_connections: 4,
        accept_poll_ms: 5,
    };
    let port =
        LoopbackGatewayPort::bind(LoopbackBindSpec::ephemeral_ipv4_localhost(), listener_cfg)
            .expect("bind ephemeral loopback gateway");
    let ep = port.local_endpoint();
    assert_ne!(ep.port(), 0);
    assert_eq!(port.max_concurrent_connections(), 4);
    assert_eq!(port.active_connections(), 0);

    let host_str = ep.authority_string();
    let expected_host = port.expected_host();
    assert_eq!(expected_host.canonical_host_header(), host_str);

    let token = ConfinedInboundBearerToken::from_str_checked(SHARED_BEARER).expect("valid token");
    let policy = Arc::new(
        InboundSecurityPolicy::new(expected_host, token, DEFAULT_MAX_BODY_BYTES).expect("policy"),
    );
    let shutdown = port.shutdown_handle();

    // Run identical contract on MemoryGatewayPort first for side-by-side parity proof.
    let mem_port = MemoryGatewayPort::new(expected_host);
    let mem_ka = mem_port.push_raw_connection(build_shared_keepalive_sequence(&host_str));
    let mem_sse_req = format!(
        "GET /stream HTTP/1.1\r\nHost: {host_str}\r\nAuthorization: Bearer {SHARED_BEARER}\r\n\r\n"
    );
    let mem_sse = mem_port.push_raw_connection(mem_sse_req.as_bytes().to_vec());
    let _ = serve_gateway_sequential(
        &mem_port,
        policy.as_ref(),
        Http1Config::conservative(),
        &ContractGatewayHandler,
    )
    .expect("memory contract parity run");

    let srv_policy = Arc::clone(&policy);
    let server = thread::spawn(move || {
        serve_gateway_threaded(
            &port,
            srv_policy,
            Http1Config::conservative(),
            Arc::new(ContractGatewayHandler),
        )
        .expect("real loopback gateway serve")
    });

    // 3. Real TCP Keep-Alive 3-request sequence matches MemoryGatewayPort byte-for-byte.
    let tcp_ka_resp = send_and_read_all(&host_str, &build_shared_keepalive_sequence(&host_str));
    assert_shared_keepalive_contract_response(&tcp_ka_resp);
    assert_eq!(tcp_ka_resp, mem_ka.response_text());

    // 4. Real TCP SSE stream matches MemoryGatewayPort byte-for-byte.
    let tcp_sse_resp = send_and_read_all(&host_str, mem_sse_req.as_bytes());
    assert_shared_sse_contract_response(&tcp_sse_resp);
    assert_eq!(tcp_sse_resp, mem_sse.response_text());

    // 5. Open an idle Keep-Alive connection, then request shutdown -> worker MUST wake & exit cleanly.
    let mut idle_sock = TcpStream::connect(&host_str).expect("connect idle keepalive");
    idle_sock
        .set_read_timeout(Some(Duration::from_secs(3)))
        .expect("idle read timeout");
    let first_req = format!(
        "GET /status HTTP/1.1\r\nHost: {host_str}\r\nAuthorization: Bearer {SHARED_BEARER}\r\n\r\n"
    );
    idle_sock
        .write_all(first_req.as_bytes())
        .expect("write idle first req");
    let mut peek = [0u8; 256];
    let n = idle_sock
        .read(&mut peek)
        .expect("read first keepalive resp");
    assert!(String::from_utf8_lossy(&peek[..n]).contains("HTTP/1.1 200 OK"));

    shutdown.request_shutdown();
    let stats = server
        .join()
        .expect("server thread must join cleanly without hang");
    assert_eq!(stats.accepted_connections, 3);
    assert_eq!(stats.workers_joined, stats.accepted_connections);
    assert_eq!(stats.saturated_rejections, 0);
    assert_eq!(stats.requests_handled, 5);
    assert_eq!(stats.rejections_emitted, 0);
    let _ = idle_sock.shutdown(Shutdown::Both);
}

/// `CELL-38` Veto Witness: real loopback TCP fail-closed rejection of smuggling (`CL+TE`,
/// duplicate `CL`, non-`tchar`, `Expect`), DNS `Host`, `Origin`/`Sec-Fetch-Site` `403`, wrong
/// Bearer `401`, oversized body `413`, Slowloris `408`, zero-worker-spawn concurrency saturation
/// `503` + recovery, and non-loopback/wildcard bind rejection.
#[cfg(feature = "serve")]
#[test]
fn gateway_real_loopback_tcp_veto_smuggling_cross_site_auth_slowloris_and_saturation_e2e() {
    // 1. Non-loopback / wildcard / DNS bind specs and sealed LoopbackHost reject fail-closed.
    assert_eq!(
        LoopbackHost::from_ipv4_octets([8, 8, 8, 8]),
        Err(NetError::InvalidEndpoint)
    );
    for bad_bind in [
        "0.0.0.0:0",
        "0.0.0.0:8080",
        "[::]:0",
        "[::]:8080",
        "localhost:0",
        "localhost:8080",
        "192.168.0.5:8080",
    ] {
        assert_eq!(
            LoopbackBindSpec::parse_numeric_loopback_allow_ephemeral(bad_bind),
            Err(NetError::InvalidEndpoint),
            "bad bind spec `{bad_bind}` must be rejected"
        );
    }

    // 2. Bind real loopback gateway with tight Slowloris deadline and headroom for sequential
    //    worker teardown during the pre-body veto matrix and Slowloris checks.
    let listener_cfg = LoopbackListenerConfig {
        read_timeout_ms: 300,
        write_timeout_ms: 1_000,
        idle_timeout_ms: 2_000,
        request_deadline_ms: 450,
        connection_lifetime_ms: 15_000,
        max_concurrent_connections: 4,
        accept_poll_ms: 5,
    };
    let port =
        LoopbackGatewayPort::bind(LoopbackBindSpec::ephemeral_ipv4_localhost(), listener_cfg)
            .expect("bind veto gateway");
    let host_str = port.local_endpoint().authority_string();
    let expected_host = port.expected_host();
    let shutdown = port.shutdown_handle();

    let token = ConfinedInboundBearerToken::from_str_checked(SHARED_BEARER).expect("token");
    let policy = Arc::new(InboundSecurityPolicy::new(expected_host, token, 32).expect("policy"));
    let srv_pol = Arc::clone(&policy);
    let server = thread::spawn(move || {
        serve_gateway_threaded(
            &port,
            srv_pol,
            Http1Config::conservative(),
            Arc::new(ContractGatewayHandler),
        )
        .expect("veto server exit")
    });

    // 3. Real TCP pre-body smuggling, Host, Cross-Site, Bearer, and PayloadTooLarge veto matrix.
    let veto_cases: Vec<(String, &str)> = vec![
        (
            format!(
                concat!(
                    "POST /echo HTTP/1.1\r\nHost: {h}\r\n",
                    "Authorization: Bearer {t}\r\n",
                    "Transfer-Encoding: chunked\r\nContent-Length: 4\r\n\r\n0\r\n\r\n"
                ),
                h = host_str,
                t = SHARED_BEARER
            ),
            "HTTP/1.1 501 Not Implemented",
        ),
        (
            format!(
                concat!(
                    "GET /status HTTP/1.1\r\nHost: {h}\r\n",
                    "Bad Header: 1\r\nAuthorization: Bearer {t}\r\n\r\n"
                ),
                h = host_str,
                t = SHARED_BEARER
            ),
            "HTTP/1.1 400 Bad Request",
        ),
        (
            format!(
                concat!(
                    "POST /echo HTTP/1.1\r\nHost: {h}\r\n",
                    "Content-Length: 2\r\nContent-Length: 2\r\n",
                    "Authorization: Bearer {t}\r\n\r\nhi"
                ),
                h = host_str,
                t = SHARED_BEARER
            ),
            "HTTP/1.1 400 Bad Request",
        ),
        (
            format!(
                concat!(
                    "POST /echo HTTP/1.1\r\nHost: {h}\r\n",
                    "Expect: 100-continue\r\nAuthorization: Bearer {t}\r\n\r\n"
                ),
                h = host_str,
                t = SHARED_BEARER
            ),
            "HTTP/1.1 417 Expectation Failed",
        ),
        (
            format!(
                concat!(
                    "GET /status HTTP/1.1\r\nHost: localhost:{p}\r\n",
                    "Authorization: Bearer {t}\r\n\r\n"
                ),
                p = expected_host.port(),
                t = SHARED_BEARER
            ),
            "HTTP/1.1 403 Forbidden",
        ),
        (
            format!(
                concat!(
                    "GET /status HTTP/1.1\r\nHost: {h}\r\n",
                    "Origin: https://evil.example\r\n",
                    "Authorization: Bearer {t}\r\n\r\n"
                ),
                h = host_str,
                t = SHARED_BEARER
            ),
            "HTTP/1.1 403 Forbidden",
        ),
        (
            format!(
                concat!(
                    "GET /status HTTP/1.1\r\nHost: {h}\r\n",
                    "Sec-Fetch-Site: cross-site\r\n",
                    "Authorization: Bearer {t}\r\n\r\n"
                ),
                h = host_str,
                t = SHARED_BEARER
            ),
            "HTTP/1.1 403 Forbidden",
        ),
        (
            format!(
                "GET /status HTTP/1.1\r\nHost: {host_str}\r\nAuthorization: Bearer wrong-token\r\n\r\n"
            ),
            "HTTP/1.1 401 Unauthorized",
        ),
        (
            format!(
                concat!(
                    "POST /echo HTTP/1.1\r\nHost: {h}\r\n",
                    "Authorization: Bearer {t}\r\nContent-Length: 9999\r\n\r\n"
                ),
                h = host_str,
                t = SHARED_BEARER
            ),
            "HTTP/1.1 413 Payload Too Large",
        ),
    ];

    for (req, expected_status) in &veto_cases {
        let resp = send_and_read_all(&host_str, req.as_bytes());
        assert!(
            resp.starts_with(expected_status),
            "expected `{expected_status}` for `{req:?}`, got `{resp:?}`"
        );
        assert!(resp.contains("Connection: close\r\n"));
        assert!(resp.contains("X-Content-Type-Options: nosniff\r\n"));
        assert!(resp.contains("Cache-Control: no-store\r\n"));
        assert!(!resp.contains("Access-Control-"));
    }

    // 4. Real TCP Slowloris: send partial headers then stall -> server MUST close with 408.
    let mut slow = TcpStream::connect(&host_str).expect("connect slowloris");
    slow.set_read_timeout(Some(Duration::from_secs(3)))
        .expect("slow read timeout");
    slow.write_all(b"GET /status HTTP/1.1\r\nHost: ")
        .expect("write partial");
    let mut slow_resp = Vec::new();
    let _ = slow.read_to_end(&mut slow_resp);
    let slow_text = String::from_utf8_lossy(&slow_resp);
    assert!(
        slow_text.starts_with("HTTP/1.1 408 Request Timeout\r\n"),
        "expected 408 Slowloris timeout, got `{slow_text:?}`"
    );
    assert!(slow_text.contains("Connection: close\r\n"));
    drop(slow);

    shutdown.request_shutdown();
    let stats = server.join().expect("veto server must join cleanly");
    assert_eq!(stats.workers_joined, stats.accepted_connections);
    assert_eq!(stats.saturated_rejections, 0);
    assert_eq!(stats.rejections_emitted, veto_cases.len() + 1);
    assert_eq!(stats.requests_handled, 0);

    // 5. Concurrency saturation (cap = 1) on a fresh listener so zero prior teardown can race
    //    slot 1: hold slot 1 with an active Keep-Alive socket, then connect a 2nd peer -> MUST
    //    receive immediate 503 with zero worker thread spawned.
    let sat_cfg = LoopbackListenerConfig {
        read_timeout_ms: 500,
        write_timeout_ms: 1_000,
        idle_timeout_ms: 2_000,
        request_deadline_ms: 1_000,
        connection_lifetime_ms: 15_000,
        max_concurrent_connections: 1,
        accept_poll_ms: 5,
    };
    let sat_port = LoopbackGatewayPort::bind(LoopbackBindSpec::ephemeral_ipv4_localhost(), sat_cfg)
        .expect("bind saturation gateway");
    let sat_host = sat_port.local_endpoint().authority_string();
    let sat_expected = sat_port.expected_host();
    let sat_shutdown = sat_port.shutdown_handle();
    let sat_token = ConfinedInboundBearerToken::from_str_checked(SHARED_BEARER).expect("sat token");
    let sat_policy =
        Arc::new(InboundSecurityPolicy::new(sat_expected, sat_token, 32).expect("sat policy"));
    let sat_stats = thread::scope(|scope| {
        let sat_server = scope.spawn(|| {
            serve_gateway_threaded(
                &sat_port,
                sat_policy,
                Http1Config::conservative(),
                Arc::new(ContractGatewayHandler),
            )
            .expect("saturation server exit")
        });

        let mut holder = TcpStream::connect(&sat_host).expect("connect holder");
        holder
            .set_read_timeout(Some(Duration::from_secs(3)))
            .expect("holder timeout");
        let keepalive_req = format!(
            "GET /status HTTP/1.1\r\nHost: {sat_host}\r\nAuthorization: Bearer {SHARED_BEARER}\r\n\r\n"
        );
        holder
            .write_all(keepalive_req.as_bytes())
            .expect("holder write");
        let mut hold_buf = [0u8; 256];
        let hn = holder.read(&mut hold_buf).expect("holder read 200");
        assert!(String::from_utf8_lossy(&hold_buf[..hn]).contains("HTTP/1.1 200 OK"));
        assert_eq!(sat_port.active_connections(), 1);

        // While holder keeps the single slot open, a 2nd connection hits Saturated -> immediate 503
        // emitted on accept with zero worker thread spawned (read directly without sending unread
        // bytes into a closing socket so Windows Winsock delivers a clean FIN instead of RST).
        let mut sat_sock = TcpStream::connect(&sat_host).expect("connect saturated peer");
        sat_sock
            .set_read_timeout(Some(Duration::from_secs(3)))
            .expect("sat read timeout");
        let mut sat_buf = Vec::new();
        let _ = sat_sock.read_to_end(&mut sat_buf);
        let sat_resp = String::from_utf8_lossy(&sat_buf).into_owned();
        assert!(
            sat_resp.starts_with("HTTP/1.1 503 Service Unavailable\r\n"),
            "expected immediate 503 when saturated, got `{sat_resp:?}`"
        );
        assert!(sat_resp.contains("Connection: close\r\n"));
        assert!(sat_resp.contains("X-Content-Type-Options: nosniff\r\n"));
        drop(sat_sock);

        // Close holder and synchronize deterministically on `active_connections() == 0` (zero
        // fixed `thread::sleep`) before verifying immediate single-shot slot recovery.
        let _ = holder.shutdown(Shutdown::Both);
        drop(holder);
        let drain_deadline = Instant::now() + Duration::from_secs(3);
        while sat_port.active_connections() > 0 && Instant::now() < drain_deadline {
            thread::yield_now();
        }
        assert_eq!(
            sat_port.active_connections(),
            0,
            "holder worker must release RAII concurrency permit cleanly on EOF"
        );

        let req_close = format!(
            concat!(
                "GET /status HTTP/1.1\r\nHost: {h}\r\n",
                "Authorization: Bearer {t}\r\nConnection: close\r\n\r\n"
            ),
            h = sat_host,
            t = SHARED_BEARER
        );
        let resp = send_and_read_all(&sat_host, req_close.as_bytes());
        assert!(
            resp.starts_with("HTTP/1.1 200 OK\r\n"),
            "gateway must recover cleanly on first attempt after slot release, got `{resp:?}`"
        );

        sat_shutdown.request_shutdown();
        sat_server.join().expect("sat server must join cleanly")
    });
    assert_eq!(sat_stats.workers_joined, sat_stats.accepted_connections);
    assert!(sat_stats.saturated_rejections >= 1);
    assert_eq!(sat_stats.requests_handled, 2);
}

#[test]
fn gateway_port_accept_error_shutdown_join_and_inbound_stream_rare_edges() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use liminika_kit::{InboundAccept, InboundGatewayPort};

    struct RareEdgeStream {
        input: Vec<u8>,
        pos: usize,
        output: Vec<u8>,
        inject_read_interrupted_every: usize,
        read_calls: usize,
        read_interrupts: usize,
        inject_write_interrupted_every: usize,
        write_calls: usize,
        write_interrupts: usize,
        flush_interrupts_remaining: usize,
        flush_interrupts_fired: usize,
        max_read_chunk: usize,
        max_write_chunk: usize,
        return_write_zero_after: Option<usize>,
        return_write_zero_err: bool,
        dishonest_write_overshoot: bool,
        dishonest_read_overshoot: bool,
        begin_err_on_turn: Option<usize>,
        begin_turns: usize,
    }

    impl RareEdgeStream {
        fn new(input: Vec<u8>) -> Self {
            Self {
                input,
                pos: 0,
                output: Vec::new(),
                inject_read_interrupted_every: 0,
                read_calls: 0,
                read_interrupts: 0,
                inject_write_interrupted_every: 0,
                write_calls: 0,
                write_interrupts: 0,
                flush_interrupts_remaining: 0,
                flush_interrupts_fired: 0,
                max_read_chunk: usize::MAX,
                max_write_chunk: usize::MAX,
                return_write_zero_after: None,
                return_write_zero_err: false,
                dishonest_write_overshoot: false,
                dishonest_read_overshoot: false,
                begin_err_on_turn: None,
                begin_turns: 0,
            }
        }

        fn response_text(&self) -> String {
            String::from_utf8_lossy(&self.output).into_owned()
        }
    }

    impl Read for RareEdgeStream {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.read_calls += 1;
            if self.inject_read_interrupted_every > 0
                && self
                    .read_calls
                    .is_multiple_of(self.inject_read_interrupted_every)
            {
                self.read_interrupts += 1;
                return Err(io::Error::new(io::ErrorKind::Interrupted, "EINTR read"));
            }
            if self.dishonest_read_overshoot && buf.len() > 1 {
                return Ok(buf.len().saturating_add(1));
            }
            if self.pos >= self.input.len() {
                return Ok(0);
            }
            let n = (self.input.len() - self.pos)
                .min(buf.len())
                .min(self.max_read_chunk);
            buf[..n].copy_from_slice(&self.input[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    impl io::Write for RareEdgeStream {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.write_calls += 1;
            if self.inject_write_interrupted_every > 0
                && self
                    .write_calls
                    .is_multiple_of(self.inject_write_interrupted_every)
            {
                self.write_interrupts += 1;
                return Err(io::Error::new(io::ErrorKind::Interrupted, "EINTR write"));
            }
            if self.dishonest_write_overshoot {
                return Ok(buf.len().saturating_add(1));
            }
            if let Some(after) = self.return_write_zero_after
                && self.output.len() >= after
            {
                if self.return_write_zero_err {
                    return Err(io::Error::new(io::ErrorKind::WriteZero, "write zero err"));
                }
                return Ok(0);
            }
            let n = buf.len().min(self.max_write_chunk);
            self.output.extend_from_slice(&buf[..n]);
            Ok(n)
        }

        fn flush(&mut self) -> io::Result<()> {
            if self.flush_interrupts_remaining > 0 {
                self.flush_interrupts_remaining -= 1;
                self.flush_interrupts_fired += 1;
                return Err(io::Error::new(io::ErrorKind::Interrupted, "EINTR flush"));
            }
            Ok(())
        }
    }

    impl InboundStream for RareEdgeStream {
        fn begin_next_request(&mut self) -> Result<bool, GatewayError> {
            let turn = self.begin_turns;
            self.begin_turns += 1;
            if self.begin_err_on_turn == Some(turn) {
                return Err(GatewayError::TimedOut);
            }
            Ok(true)
        }

        fn enter_streaming_mode(&mut self) {}
    }

    let host = ExpectedLoopbackHost::ipv4_loopback(18_090).expect("host");
    let tok = ConfinedInboundBearerToken::from_str_checked(SHARED_BEARER).expect("tok");
    let policy = InboundSecurityPolicy::new(host, tok, 128).expect("policy");
    let cfg = Http1Config::conservative();

    // 1. ErrorKind::Interrupted on header read, body read, write, AND flush + 1-byte short
    //    reads and 1-byte short writes across both HTTP/1.1 Keep-Alive and SSE.
    let mut ka_stream = RareEdgeStream::new(build_shared_keepalive_sequence("127.0.0.1:18090"));
    ka_stream.inject_read_interrupted_every = 3;
    ka_stream.inject_write_interrupted_every = 5;
    ka_stream.flush_interrupts_remaining = 2;
    ka_stream.max_read_chunk = 1;
    ka_stream.max_write_chunk = 1;
    let ka_sum =
        serve_http1_connection(&mut ka_stream, &policy, cfg, &ContractGatewayHandler).expect("ka");
    assert_eq!(ka_sum.requests_handled, 3);
    assert!(ka_stream.read_interrupts >= 5);
    assert!(ka_stream.write_interrupts >= 5);
    assert_eq!(ka_stream.flush_interrupts_fired, 2);
    assert_eq!(
        ka_stream.write_calls - ka_stream.write_interrupts,
        ka_stream.output.len()
    );
    assert_shared_keepalive_contract_response(&ka_stream.response_text());

    let sse_req = format!(
        "GET /stream HTTP/1.1\r\nHost: 127.0.0.1:18090\r\nAuthorization: Bearer {SHARED_BEARER}\r\n\r\n"
    );
    let mut sse_stream = RareEdgeStream::new(sse_req.as_bytes().to_vec());
    sse_stream.max_write_chunk = 1;
    sse_stream.inject_write_interrupted_every = 7;
    sse_stream.flush_interrupts_remaining = 1;
    let sse_sum = serve_http1_connection(&mut sse_stream, &policy, cfg, &ContractGatewayHandler)
        .expect("sse");
    assert_eq!(sse_sum.requests_handled, 1);
    assert!(sse_stream.write_interrupts >= 2);
    assert_eq!(sse_stream.flush_interrupts_fired, 1);
    assert_shared_sse_contract_response(&sse_stream.response_text());

    // 2. WriteZero (both Ok(0) and Err(WriteZero)) fails closed on send_response and begin_sse.
    let single_get = format!(
        concat!(
            "GET /status HTTP/1.1\r\nHost: 127.0.0.1:18090\r\n",
            "Authorization: Bearer {t}\r\nConnection: close\r\n\r\n"
        ),
        t = SHARED_BEARER
    );
    for (raw_req, return_err) in [
        (single_get.as_bytes(), false),
        (single_get.as_bytes(), true),
        (sse_req.as_bytes(), false),
    ] {
        let mut wz = RareEdgeStream::new(raw_req.to_vec());
        wz.max_write_chunk = 8;
        wz.return_write_zero_after = Some(8);
        wz.return_write_zero_err = return_err;
        assert_eq!(
            serve_http1_connection(&mut wz, &policy, cfg, &ContractGatewayHandler).unwrap_err(),
            GatewayError::Io(io::ErrorKind::WriteZero)
        );
    }

    // 3. begin_next_request -> Err on turn 0 propagates directly; on turn 2 propagates in
    //    serve_http1_connection while preserving turn-1 stats in serve_gateway_sequential.
    let mut b0 = RareEdgeStream::new(single_get.as_bytes().to_vec());
    b0.begin_err_on_turn = Some(0);
    assert_eq!(
        serve_http1_connection(&mut b0, &policy, cfg, &ContractGatewayHandler).unwrap_err(),
        GatewayError::TimedOut
    );
    let mut b1 = RareEdgeStream::new(build_shared_keepalive_sequence("127.0.0.1:18090"));
    b1.begin_err_on_turn = Some(1);
    assert_eq!(
        serve_http1_connection(&mut b1, &policy, cfg, &ContractGatewayHandler).unwrap_err(),
        GatewayError::TimedOut
    );
    assert!(b1.response_text().starts_with("HTTP/1.1 200 OK\r\n"));

    // 4. Dishonest InboundStream::write / Read::read returning n > buf.len() fail closed with
    //    GatewayError::Io(InvalidData) and zero slice panics.
    let mut bad_w = RareEdgeStream::new(single_get.as_bytes().to_vec());
    bad_w.dishonest_write_overshoot = true;
    assert_eq!(
        serve_http1_connection(&mut bad_w, &policy, cfg, &ContractGatewayHandler).unwrap_err(),
        GatewayError::Io(io::ErrorKind::InvalidData)
    );
    let post_body = format!(
        concat!(
            "POST /echo HTTP/1.1\r\nHost: 127.0.0.1:18090\r\n",
            "Authorization: Bearer {t}\r\nContent-Length: 8\r\n\r\n12345678"
        ),
        t = SHARED_BEARER
    );
    let mut bad_r = RareEdgeStream::new(post_body.into_bytes());
    bad_r.dishonest_read_overshoot = true;
    assert_eq!(
        serve_http1_connection(&mut bad_r, &policy, cfg, &ContractGatewayHandler).unwrap_err(),
        GatewayError::Io(io::ErrorKind::InvalidData)
    );

    // 5. serve_gateway_sequential fires request_shutdown on accept_next() -> Err.
    struct SequentialAcceptErrPort {
        host: ExpectedLoopbackHost,
        shutdown_called: AtomicBool,
        step: AtomicUsize,
        first_req: Vec<u8>,
    }

    impl InboundGatewayPort for SequentialAcceptErrPort {
        type Stream = RareEdgeStream;

        fn expected_host(&self) -> ExpectedLoopbackHost {
            self.host
        }

        fn accept_next(&self) -> Result<InboundAccept<Self::Stream>, GatewayError> {
            let n = self.step.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                let mut s = RareEdgeStream::new(self.first_req.clone());
                s.begin_err_on_turn = Some(1);
                Ok(InboundAccept::Connection(s))
            } else {
                Err(GatewayError::Io(io::ErrorKind::BrokenPipe))
            }
        }

        fn request_shutdown(&self) {
            self.shutdown_called.store(true, Ordering::SeqCst);
        }

        fn is_shutdown(&self) -> bool {
            self.shutdown_called.load(Ordering::SeqCst)
        }
    }

    let seq_port = SequentialAcceptErrPort {
        host,
        shutdown_called: AtomicBool::new(false),
        step: AtomicUsize::new(0),
        first_req: build_shared_keepalive_sequence("127.0.0.1:18090"),
    };
    assert_eq!(
        serve_gateway_sequential(&seq_port, &policy, cfg, &ContractGatewayHandler).unwrap_err(),
        GatewayError::Io(io::ErrorKind::BrokenPipe)
    );
    assert!(seq_port.is_shutdown());

    // 6. serve_gateway_threaded: deterministic zero-sleep Barrier + Condvar synchronization proves
    //    that when accept_next() returns Err while a worker is actively mid-request,
    //    request_shutdown() fires BEFORE the worker is released and serve_gateway_threaded joins
    //    the worker cleanly (0 hangs, 0 thread leaks) before propagating the exact accept Err.
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::{Barrier, Condvar, Mutex};

        struct BarrierSync {
            worker_entered: Barrier,
            shutdown_pair: (Mutex<bool>, Condvar),
            worker_completed: AtomicBool,
        }

        struct ThreadedAcceptErrPort {
            host: ExpectedLoopbackHost,
            sync: Arc<BarrierSync>,
            step: AtomicUsize,
            req: Vec<u8>,
        }

        impl InboundGatewayPort for ThreadedAcceptErrPort {
            type Stream = RareEdgeStream;

            fn expected_host(&self) -> ExpectedLoopbackHost {
                self.host
            }

            fn accept_next(&self) -> Result<InboundAccept<Self::Stream>, GatewayError> {
                match self.step.fetch_add(1, Ordering::SeqCst) {
                    0 => Ok(InboundAccept::Connection(RareEdgeStream::new(
                        self.req.clone(),
                    ))),
                    1 => {
                        // Deterministically wait until worker 1 is executing inside handle().
                        self.sync.worker_entered.wait();
                        Err(GatewayError::Io(io::ErrorKind::BrokenPipe))
                    }
                    _ => Ok(InboundAccept::Shutdown),
                }
            }

            fn request_shutdown(&self) {
                let (lock, cv) = &self.sync.shutdown_pair;
                let mut flag = lock.lock().expect("lock");
                *flag = true;
                cv.notify_all();
            }

            fn is_shutdown(&self) -> bool {
                *self.sync.shutdown_pair.0.lock().expect("lock")
            }
        }

        struct BarrierHandler {
            sync: Arc<BarrierSync>,
        }

        impl GatewayHandler for BarrierHandler {
            fn handle<S: InboundStream>(
                &self,
                req: &GatewayRequest<'_>,
                responder: &mut GatewayResponder<'_, S>,
            ) -> Result<(), GatewayError> {
                let _g = req.auth_guard();
                // Signal accept thread that this worker is live mid-request.
                self.sync.worker_entered.wait();
                // Block deterministically until serve_gateway_threaded invokes request_shutdown().
                let (lock, cv) = &self.sync.shutdown_pair;
                let mut flag = lock.lock().expect("lock");
                while !*flag {
                    flag = cv.wait(flag).expect("cv wait");
                }
                drop(flag);
                self.sync.worker_completed.store(true, Ordering::SeqCst);
                responder.send_response_and_close(200, "OK", "text/plain", &[], b"drained")
            }
        }

        let sync = Arc::new(BarrierSync {
            worker_entered: Barrier::new(2),
            shutdown_pair: (Mutex::new(false), Condvar::new()),
            worker_completed: AtomicBool::new(false),
        });
        let t_port = ThreadedAcceptErrPort {
            host,
            sync: Arc::clone(&sync),
            step: AtomicUsize::new(0),
            req: single_get.into_bytes(),
        };
        let t_tok = ConfinedInboundBearerToken::from_str_checked(SHARED_BEARER).expect("tok");
        let t_pol = Arc::new(InboundSecurityPolicy::new(host, t_tok, 128).expect("pol"));
        let err = serve_gateway_threaded(
            &t_port,
            t_pol,
            cfg,
            Arc::new(BarrierHandler {
                sync: Arc::clone(&sync),
            }),
        )
        .expect_err("accept_next Err must propagate after shutdown and worker join");
        assert_eq!(err, GatewayError::Io(io::ErrorKind::BrokenPipe));
        assert!(t_port.is_shutdown());
        assert!(
            sync.worker_completed.load(Ordering::SeqCst),
            "serve_gateway_threaded must join active worker before returning accept Err"
        );
    }
}
