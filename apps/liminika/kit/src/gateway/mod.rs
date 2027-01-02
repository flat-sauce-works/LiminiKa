// name: apps/liminika/kit/src/gateway/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pluggable, domain-agnostic inbound gateway foundation (`0` external deps, `0 std::net` in
//! `kit/src/`, `0` LLM dependencies, `0 unsafe`, WASM-compatible under `--no-default-features`).
//!
//! Structured as three orthogonal layers:
//! 1. [`security`]: Reusable pre-body security boundary ([`InboundSecurityPolicy`],
//!    [`ExpectedLoopbackHost`], `EA-04` [`ConfinedInboundBearerToken`], [`ConfinedByteBuffer`]) usable
//!    with external HTTP frameworks or WASM hosts.
//! 2. [`port`]: Colorless [`InboundGatewayPort`] / [`InboundStream`] abstraction with in-memory
//!    [`MemoryGatewayPort`] (WASM) and physical `LoopbackGatewayPort` (`feature = "serve"`).
//! 3. [`http1`]: Pure `Read`/`Write` HTTP/1.1 Keep-Alive + SSE reference engine delegating all
//!    authorization strictly to [`InboundSecurityPolicy`].

/// Separated owner-only Bearer credential file load and OS-CSPRNG generation (`feature = "native"`).
#[cfg(feature = "native")]
pub mod bearer_file;
/// Pure `Read`/`Write` HTTP/1.1 Keep-Alive and SSE reference engine.
pub mod http1;
/// Physical loopback TCP [`InboundGatewayPort`] realization (`feature = "serve"`).
#[cfg(feature = "serve")]
pub mod loopback_port;
/// Colorless inbound gateway port traits and WASM-compatible [`MemoryGatewayPort`].
pub mod port;
/// Transport-agnostic reusable pre-body security boundary (`Host`, cross-site, Bearer, scrub).
pub mod security;

use core::fmt;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::thread;

use liminika_runtime::NetError;

#[cfg(feature = "native")]
pub use self::bearer_file::*;
pub use self::http1::*;
#[cfg(feature = "serve")]
pub use self::loopback_port::*;
pub use self::port::*;
pub use self::security::*;

/// Strictly `Copy`, zero-`String` error returned across the pluggable gateway layer (`EA-04`
/// monitored; never embeds secrets, raw headers, or host paths).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GatewayError {
    /// Loopback host or port failed strict numeric validation.
    InvalidEndpoint,
    /// Bearer credential was empty, oversized, or contained whitespace/control/non-ASCII bytes.
    InvalidBearerToken,
    /// Gateway configuration exceeded safety ceilings.
    InvalidConfig,
    /// HTTP/1.1 request line, headers, `Content-Length`, or body framing was malformed.
    MalformedRequest,
    /// Request line, header count, or total header block exceeded configured limits.
    HeaderLimitExceeded,
    /// Client sent an HTTP version other than `HTTP/1.1`.
    UnsupportedHttpVersion,
    /// Client requested an unsupported HTTP method.
    MethodNotAllowed,
    /// Client sent a `Transfer-Encoding` header (unconditionally rejected against smuggling).
    TransferEncodingUnsupported,
    /// Client sent an `Expect` header (unconditionally rejected).
    ExpectUnsupported,
    /// Pre-body security boundary rejected the request (`401` / `403` / `413`).
    Security(SecurityReject),
    /// Outbound header or SSE payload attempted CR/LF/NUL injection or reserved-header override.
    HeaderInjection,
    /// Handler attempted to commit a second response on the same request.
    ResponseAlreadyCommitted,
    /// Per-read, per-write, idle, or Slowloris deadline expired.
    TimedOut,
    /// Sanitized OS I/O error kind.
    Io(std::io::ErrorKind),
    /// Underlying physical loopback transport error.
    Net(NetError),
    /// A spawned gateway worker thread panicked while serving a connection.
    WorkerPanicked,
}

impl fmt::Display for GatewayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidEndpoint => f.write_str("invalid numeric loopback gateway endpoint"),
            Self::InvalidBearerToken => f.write_str("invalid gateway bearer token syntax or size"),
            Self::InvalidConfig => f.write_str("invalid gateway configuration"),
            Self::MalformedRequest => f.write_str("malformed HTTP/1.1 request"),
            Self::HeaderLimitExceeded => f.write_str("HTTP/1.1 header limit exceeded"),
            Self::UnsupportedHttpVersion => f.write_str("unsupported HTTP version (HTTP/1.1 only)"),
            Self::MethodNotAllowed => f.write_str("HTTP method not allowed"),
            Self::TransferEncodingUnsupported => {
                f.write_str("Transfer-Encoding is rejected to prevent request smuggling")
            }
            Self::ExpectUnsupported => f.write_str("Expect header is unsupported"),
            Self::Security(s) => write!(f, "gateway security boundary rejected request: {s}"),
            Self::HeaderInjection => {
                f.write_str("outbound header or SSE injection or reserved-header override rejected")
            }
            Self::ResponseAlreadyCommitted => {
                f.write_str("gateway response was already committed for this request")
            }
            Self::TimedOut => f.write_str("gateway request or transport deadline exceeded"),
            Self::Io(kind) => write!(f, "gateway I/O error ({kind:?})"),
            Self::Net(e) => write!(f, "{e}"),
            Self::WorkerPanicked => f.write_str("gateway worker thread panicked"),
        }
    }
}

impl std::error::Error for GatewayError {}

impl From<SecurityReject> for GatewayError {
    fn from(e: SecurityReject) -> Self {
        Self::Security(e)
    }
}

impl From<NetError> for GatewayError {
    fn from(e: NetError) -> Self {
        Self::Net(e)
    }
}

/// Deterministic counters emitted after a gateway serve loop exits cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GatewayServerStats {
    /// Total accepted connections served by workers or sequentially.
    pub accepted_connections: usize,
    /// Total connections rejected immediately due to concurrency saturation (0 workers spawned).
    pub saturated_rejections: usize,
    /// Total authenticated requests successfully handled.
    pub requests_handled: usize,
    /// Total pre-body syntax or security rejections emitted.
    pub rejections_emitted: usize,
    /// Total worker threads joined before exit (`0` for sequential serving).
    pub workers_joined: usize,
    /// Total worker threads that exited via panic (always `0` on `Ok` exit).
    pub worker_panics: usize,
}

/// Runs a deterministic, single-threaded gateway accept loop over any [`InboundGatewayPort`]
/// until [`InboundAccept::Shutdown`] (100% WASM-compatible, zero thread spawning).
///
/// # Errors
/// Returns [`GatewayError`] on unrecoverable port accept failure.
pub fn serve_gateway_sequential<P: InboundGatewayPort, H: GatewayHandler>(
    port: &P,
    policy: &InboundSecurityPolicy,
    config: Http1Config,
    handler: &H,
) -> Result<GatewayServerStats, GatewayError> {
    let mut stats = GatewayServerStats::default();
    loop {
        match port.accept_next() {
            Ok(InboundAccept::Connection(mut stream)) => {
                stats.accepted_connections += 1;
                let conn =
                    http1::serve_http1_connection_keep_stats(&mut stream, policy, config, handler);
                stats.requests_handled += conn.requests_handled;
                stats.rejections_emitted += conn.rejections_emitted;
            }
            Ok(InboundAccept::Idle) => continue,
            Ok(InboundAccept::Saturated) => {
                stats.saturated_rejections += 1;
            }
            Ok(InboundAccept::Shutdown) => break,
            Err(err) => {
                port.request_shutdown();
                return Err(err);
            }
        }
    }
    Ok(stats)
}

/// Runs a bounded multi-threaded gateway loop over any [`InboundGatewayPort`], spawning one worker
/// thread ONLY AFTER `port.accept_next()` has already admitted the connection under its RAII
/// concurrency ceiling, reaping finished workers incrementally, and explicitly `join()`ing every
/// remaining worker before returning (`0` leaked threads).
///
/// # Errors
/// Returns [`GatewayError`] on unrecoverable port accept failure.
#[cfg(not(target_arch = "wasm32"))]
pub fn serve_gateway_threaded<P, H>(
    port: &P,
    policy: Arc<InboundSecurityPolicy>,
    config: Http1Config,
    handler: Arc<H>,
) -> Result<GatewayServerStats, GatewayError>
where
    P: InboundGatewayPort,
    H: GatewayHandler + Send + 'static,
{
    let mut stats = GatewayServerStats::default();
    let mut workers: Vec<thread::JoinHandle<ConnectionSummary>> = Vec::new();

    let reap_finished = |workers: &mut Vec<thread::JoinHandle<ConnectionSummary>>,
                         stats: &mut GatewayServerStats| {
        let mut idx = 0usize;
        while idx < workers.len() {
            if workers[idx].is_finished() {
                let handle = workers.swap_remove(idx);
                match handle.join() {
                    Ok(conn) => {
                        stats.requests_handled += conn.requests_handled;
                        stats.rejections_emitted += conn.rejections_emitted;
                    }
                    Err(_) => {
                        stats.worker_panics += 1;
                    }
                }
                stats.workers_joined += 1;
            } else {
                idx += 1;
            }
        }
    };

    let mut accept_err: Option<GatewayError> = None;
    loop {
        reap_finished(&mut workers, &mut stats);
        if stats.worker_panics > 0 {
            port.request_shutdown();
            break;
        }
        match port.accept_next() {
            Ok(InboundAccept::Connection(mut stream)) => {
                let pol = Arc::clone(&policy);
                let h = Arc::clone(&handler);
                match thread::Builder::new()
                    .name("lmnk-gw-worker".to_string())
                    .spawn(move || {
                        http1::serve_http1_connection_keep_stats(
                            &mut stream,
                            &pol,
                            config,
                            h.as_ref(),
                        )
                    }) {
                    Ok(handle) => {
                        stats.accepted_connections += 1;
                        workers.push(handle);
                    }
                    Err(_) => {
                        // Fail-closed: `spawn` drops the closure (releasing stream & RAII permit).
                        stats.saturated_rejections += 1;
                    }
                }
            }
            Ok(InboundAccept::Idle) => continue,
            Ok(InboundAccept::Saturated) => {
                stats.saturated_rejections += 1;
            }
            Ok(InboundAccept::Shutdown) => break,
            Err(err) => {
                // Always request shutdown and join every live worker before returning Err.
                port.request_shutdown();
                accept_err = Some(err);
                break;
            }
        }
    }

    for handle in workers {
        match handle.join() {
            Ok(conn) => {
                stats.requests_handled += conn.requests_handled;
                stats.rejections_emitted += conn.rejections_emitted;
            }
            Err(_) => {
                stats.worker_panics += 1;
            }
        }
        stats.workers_joined += 1;
    }

    if let Some(err) = accept_err {
        return Err(err);
    }
    if stats.worker_panics > 0 {
        return Err(GatewayError::WorkerPanicked);
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct EchoAndSseHandler;

    impl GatewayHandler for EchoAndSseHandler {
        fn handle<S: InboundStream>(
            &self,
            req: &GatewayRequest<'_>,
            responder: &mut GatewayResponder<'_, S>,
        ) -> Result<(), GatewayError> {
            let _guard = req.auth_guard();
            match (req.method(), req.target()) {
                (HttpMethod::Get, "/ping") => responder.send_response(
                    200,
                    "OK",
                    "text/plain; charset=utf-8",
                    &[("X-Gateway-Mode", "reference")],
                    b"pong",
                ),
                (HttpMethod::Head, "/ping") => {
                    responder.send_response(200, "OK", "text/plain; charset=utf-8", &[], b"pong")
                }
                (HttpMethod::Post, "/echo") => {
                    responder.send_response(200, "OK", "application/octet-stream", &[], req.body())
                }
                (HttpMethod::Get, "/events") => {
                    let mut sse = responder.begin_sse(&[("X-Stream-Id", "s1")])?;
                    sse.send_event(Some("step"), Some("1"), "alpha\nbeta")?;
                    sse.send_event(None, None, "done")?;
                    sse.finish()
                }
                (HttpMethod::Get, "/bad-header") => responder.send_response(
                    200,
                    "OK",
                    "text/plain",
                    &[("X-Evil", "ok\r\nInjected: 1")],
                    b"",
                ),
                (HttpMethod::Get, "/bad-cors") => responder.send_response(
                    200,
                    "OK",
                    "text/plain",
                    &[("Access-Control-Allow-Origin", "*")],
                    b"",
                ),
                (HttpMethod::Get, "/bad-sse") => {
                    let mut sse = responder.begin_sse(&[])?;
                    sse.send_event(Some("bad\nevent"), None, "x")
                }
                (HttpMethod::Get, "/double-send") => {
                    responder.send_response(200, "OK", "text/plain", &[], b"first")?;
                    responder.send_response(200, "OK", "text/plain", &[], b"second")
                }
                _ => responder.send_response(404, "Not Found", "text/plain", &[], b"not-found"),
            }
        }
    }

    fn sample_policy(port: u16) -> InboundSecurityPolicy {
        let host = ExpectedLoopbackHost::ipv4_loopback(port).expect("valid host");
        let token =
            ConfinedInboundBearerToken::from_str_checked("tok-alpha-9911").expect("valid token");
        InboundSecurityPolicy::new(host, token, 64).expect("valid policy")
    }

    #[test]
    fn independent_security_boundary_works_standalone_for_external_adapters_and_ipv6() {
        let v6_host = ExpectedLoopbackHost::ipv6_loopback(9090).expect("v6 host");
        let tok = ConfinedInboundBearerToken::from_str_checked("secret-v6-token").expect("tok");
        assert_eq!(format!("{tok:?}"), "ConfinedInboundBearerToken([REDACTED])");
        let policy = InboundSecurityPolicy::new(v6_host, tok, 32).expect("policy");
        assert_eq!(policy.expected_host(), v6_host);
        assert_eq!(policy.max_body_bytes(), 32);

        // Standalone external HTTP framework / WASM host call without touching http1.rs.
        let ok_meta = InboundRequestMeta {
            host: Some("[::1]:9090"),
            has_origin: false,
            sec_fetch_site: Some("none"),
            authorization: Some("Bearer secret-v6-token"),
            content_length: 16,
        };
        assert!(policy.authorize_request(&ok_meta).is_ok());

        // Host mismatch / DNS rebinding rejected 403.
        let mut bad_host = ok_meta;
        bad_host.host = Some("localhost:9090");
        assert_eq!(
            policy.authorize_request(&bad_host),
            Err(SecurityReject::ForbiddenHost)
        );

        // Origin rejected 403 unconditionally.
        let mut with_origin = ok_meta;
        with_origin.has_origin = true;
        assert_eq!(
            policy.authorize_request(&with_origin),
            Err(SecurityReject::CrossSiteOrigin)
        );

        // Sec-Fetch-Site != none rejected 403.
        let mut bad_sfs = ok_meta;
        bad_sfs.sec_fetch_site = Some("same-origin");
        assert_eq!(
            policy.authorize_request(&bad_sfs),
            Err(SecurityReject::CrossSiteFetchMetadata)
        );

        // Wrong Bearer rejected 401 (both length-mismatch and same-length diff).
        let mut wrong_tok = ok_meta;
        wrong_tok.authorization = Some("Bearer short");
        assert_eq!(
            policy.authorize_request(&wrong_tok),
            Err(SecurityReject::Unauthorized)
        );
        wrong_tok.authorization = Some("Bearer secret-v6-tokeX");
        assert_eq!(
            policy.authorize_request(&wrong_tok),
            Err(SecurityReject::Unauthorized)
        );

        // Oversized payload rejected 413 before body read.
        let mut too_big = ok_meta;
        too_big.content_length = 33;
        assert_eq!(
            policy.authorize_request(&too_big),
            Err(SecurityReject::PayloadTooLarge)
        );

        // Token and policy constructors fail closed on invalid input.
        assert_eq!(
            ConfinedInboundBearerToken::from_str_checked("").unwrap_err(),
            GatewayError::InvalidBearerToken
        );
        assert_eq!(
            ConfinedInboundBearerToken::from_str_checked("bad\r\ntok").unwrap_err(),
            GatewayError::InvalidBearerToken
        );
        assert_eq!(
            ExpectedLoopbackHost::ipv4_loopback(0),
            Err(GatewayError::InvalidEndpoint)
        );
        let tok2 = ConfinedInboundBearerToken::from_str_checked("ok-tok").expect("ok");
        assert_eq!(
            InboundSecurityPolicy::new(v6_host, tok2, HARD_MAX_BODY_BYTES + 1).unwrap_err(),
            GatewayError::InvalidConfig
        );
    }

    #[test]
    fn memory_port_keepalive_sse_and_zero_body_read_on_prebody_rejections() {
        let policy = sample_policy(8080);
        let port = MemoryGatewayPort::new(policy.expected_host());

        // 1. Keep-Alive sequential authenticated GET + POST + HEAD on one connection.
        let ka_req = concat!(
            "GET /ping HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n",
            "Authorization: Bearer tok-alpha-9911\r\n\r\n",
            "POST /echo HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n",
            "Authorization: Bearer tok-alpha-9911\r\nContent-Length: 5\r\n\r\nhello",
            "HEAD /ping HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n",
            "Authorization: Bearer tok-alpha-9911\r\nConnection: close\r\n\r\n",
        );
        let ka_handle = port.push_raw_connection(ka_req.as_bytes().to_vec());

        // 2. SSE streaming with multi-line data safety.
        let sse_req = concat!(
            "GET /events HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n",
            "Authorization: Bearer tok-alpha-9911\r\n\r\n"
        );
        let sse_handle = port.push_raw_connection(sse_req.as_bytes().to_vec());

        // 3. Unauthenticated POST with body MUST NOT read a single byte of the body and MUST close.
        let unauth_head = concat!(
            "POST /echo HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n",
            "Authorization: Bearer wrong\r\nContent-Length: 12\r\n\r\n"
        );
        let mut unauth_full = unauth_head.as_bytes().to_vec();
        unauth_full.extend_from_slice(b"UNREAD_BODY!");
        let unauth_handle = port.push_raw_connection(unauth_full);

        // 4. Oversized Content-Length (413) MUST NOT read body and MUST close.
        let big_head = concat!(
            "POST /echo HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n",
            "Authorization: Bearer tok-alpha-9911\r\nContent-Length: 9999\r\n\r\n"
        );
        let mut big_full = big_head.as_bytes().to_vec();
        big_full.extend_from_slice(b"NEVER_TOUCHED");
        let big_handle = port.push_raw_connection(big_full);

        // 5. Simulated saturation event.
        port.push_saturated();

        let stats = serve_gateway_sequential(
            &port,
            &policy,
            Http1Config::conservative(),
            &EchoAndSseHandler,
        )
        .expect("sequential serve");
        assert_eq!(stats.accepted_connections, 4);
        assert_eq!(stats.saturated_rejections, 1);
        assert_eq!(stats.requests_handled, 4);
        assert_eq!(stats.rejections_emitted, 2);

        let ka_resp = ka_handle.response_text();
        assert!(ka_resp.contains("HTTP/1.1 200 OK\r\n"));
        assert!(ka_resp.contains("X-Content-Type-Options: nosniff\r\n"));
        assert!(ka_resp.contains("Cache-Control: no-store\r\n"));
        assert!(ka_resp.contains("Connection: keep-alive\r\n"));
        assert!(ka_resp.contains("pong"));
        assert!(ka_resp.contains("hello"));
        assert!(ka_resp.contains("Connection: close\r\n"));

        let sse_resp = sse_handle.response_text();
        assert!(sse_resp.contains("Content-Type: text/event-stream; charset=utf-8\r\n"));
        assert!(sse_resp.contains("event: step\nid: 1\ndata: alpha\ndata: beta\n\n"));
        assert!(sse_resp.contains("data: done\n\n"));

        // Strictly ZERO body bytes were read from stream on 401 and 413.
        assert_eq!(unauth_handle.client_bytes_consumed(), unauth_head.len());
        assert!(
            unauth_handle
                .response_text()
                .starts_with("HTTP/1.1 401 Unauthorized\r\n")
        );
        assert!(
            unauth_handle
                .response_text()
                .contains("Connection: close\r\n")
        );
        assert!(!unauth_handle.response_text().contains("Access-Control-"));

        assert_eq!(big_handle.client_bytes_consumed(), big_head.len());
        assert!(
            big_handle
                .response_text()
                .starts_with("HTTP/1.1 413 Payload Too Large\r\n")
        );
        assert!(big_handle.response_text().contains("Connection: close\r\n"));
    }

    #[test]
    fn http1_anti_smuggling_outbound_injection_and_confined_buffer_scrub_hold() {
        let policy = sample_policy(8080);

        // Anti-smuggling matrix: all rejected with Connection: close.
        let smuggling_cases: &[(&str, &str)] = &[
            (
                concat!(
                    "POST /echo HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n",
                    "Transfer-Encoding: chunked\r\nContent-Length: 0\r\n\r\n"
                ),
                "HTTP/1.1 501 Not Implemented",
            ),
            (
                "POST /echo HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nExpect: 100-continue\r\n\r\n",
                "HTTP/1.1 417 Expectation Failed",
            ),
            (
                concat!(
                    "POST /echo HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n",
                    "Content-Length: 4\r\nContent-Length: 4\r\n\r\n"
                ),
                "HTTP/1.1 400 Bad Request",
            ),
            (
                "GET /ping HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nHost: 127.0.0.1:8080\r\n\r\n",
                "HTTP/1.1 400 Bad Request",
            ),
            (
                "GET /ping HTTP/1.0\r\nHost: 127.0.0.1:8080\r\n\r\n",
                "HTTP/1.1 505 HTTP Version Not Supported",
            ),
            (
                "DELETE /ping HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n",
                "HTTP/1.1 405 Method Not Allowed",
            ),
            (
                "GET /ping HTTP/1.1\nHost: 127.0.0.1:8080\n\n",
                "HTTP/1.1 400 Bad Request",
            ),
            (
                "GET /ping HTTP/1.1\r\nBad Header: 1\r\nHost: 127.0.0.1:8080\r\n\r\n",
                "HTTP/1.1 400 Bad Request",
            ),
            (
                "GET /ping HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n folded: 1\r\n\r\n",
                "HTTP/1.1 400 Bad Request",
            ),
            (
                "GET /ping HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nContent-Length: +5\r\n\r\n",
                "HTTP/1.1 400 Bad Request",
            ),
        ];

        for &(raw, expected_status) in smuggling_cases {
            let (mut stream, handle) = MemoryInboundStream::new(raw.as_bytes().to_vec());
            let sum = serve_http1_connection(
                &mut stream,
                &policy,
                Http1Config::conservative(),
                &EchoAndSseHandler,
            )
            .expect("smuggling reject does not panic");
            assert_eq!(sum.requests_handled, 0);
            assert_eq!(sum.rejections_emitted, 1);
            let resp = handle.response_text();
            assert!(
                resp.starts_with(expected_status),
                "expected `{expected_status}` for `{raw:?}`, got `{resp:?}`"
            );
            assert!(resp.contains("Connection: close\r\n"));
        }

        // Keep-Alive cap forces Connection: close on the Nth turn.
        let two_gets = concat!(
            "GET /ping HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nAuthorization: Bearer tok-alpha-9911\r\n\r\n",
            "GET /ping HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nAuthorization: Bearer tok-alpha-9911\r\n\r\n",
        );
        let (mut capped_stream, capped_handle) =
            MemoryInboundStream::new(two_gets.as_bytes().to_vec());
        let capped_cfg = Http1Config {
            max_keepalive_requests: 1,
            ..Http1Config::conservative()
        };
        let sum =
            serve_http1_connection(&mut capped_stream, &policy, capped_cfg, &EchoAndSseHandler)
                .expect("capped keepalive");
        assert_eq!(sum.requests_handled, 1);
        assert!(
            capped_handle
                .response_text()
                .contains("Connection: close\r\n")
        );

        // Outbound header injection, CORS override, SSE CR/LF injection, and double commit rejected.
        for (path, expected_err) in [
            ("/bad-header", GatewayError::HeaderInjection),
            ("/bad-cors", GatewayError::HeaderInjection),
            ("/bad-sse", GatewayError::HeaderInjection),
            ("/double-send", GatewayError::ResponseAlreadyCommitted),
        ] {
            let raw = format!(
                "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nAuthorization: Bearer tok-alpha-9911\r\n\r\n"
            );
            let (mut stream, _) = MemoryInboundStream::new(raw.into_bytes());
            assert_eq!(
                serve_http1_connection(
                    &mut stream,
                    &policy,
                    Http1Config::conservative(),
                    &EchoAndSseHandler
                ),
                Err(expected_err)
            );
        }

        // Simulated read timeout triggers 408 Request Timeout on turn 0.
        let partial = b"GET /ping HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n".to_vec();
        let (mut slow_stream, slow_handle) = MemoryInboundStream::new(partial);
        slow_stream = slow_stream.with_timeout_after_bytes(4);
        let sum = serve_http1_connection(
            &mut slow_stream,
            &policy,
            Http1Config::conservative(),
            &EchoAndSseHandler,
        )
        .expect("timeout handled");
        assert_eq!(sum.rejections_emitted, 1);
        assert!(
            slow_handle
                .response_text()
                .starts_with("HTTP/1.1 408 Request Timeout\r\n")
        );

        // Idle Keep-Alive timeout on turn 2 (0 bytes read) closes cleanly with NO 408.
        let one_req = concat!(
            "GET /ping HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n",
            "Authorization: Bearer tok-alpha-9911\r\n\r\n",
        );
        let (mut idle_ka, idle_handle) = MemoryInboundStream::new(one_req.as_bytes().to_vec());
        idle_ka = idle_ka.with_timeout_after_bytes(one_req.len());
        let ka_sum = serve_http1_connection(
            &mut idle_ka,
            &policy,
            Http1Config::conservative(),
            &EchoAndSseHandler,
        )
        .expect("idle keepalive closes cleanly");
        assert_eq!(ka_sum.requests_handled, 1);
        assert_eq!(ka_sum.rejections_emitted, 0);
        assert!(!idle_handle.response_text().contains("408 Request Timeout"));

        // Keep-Alive error on turn 2 preserves turn 1 completed count.
        let good_then_bad = concat!(
            "GET /ping HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n",
            "Authorization: Bearer tok-alpha-9911\r\n\r\n",
            "GET /bad-header HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n",
            "Authorization: Bearer tok-alpha-9911\r\n\r\n"
        );
        let (mut ka_err_stream, _) = MemoryInboundStream::new(good_then_bad.as_bytes().to_vec());
        let kept = http1::serve_http1_connection_keep_stats(
            &mut ka_err_stream,
            &policy,
            Http1Config::conservative(),
            &EchoAndSseHandler,
        );
        assert_eq!(kept.requests_handled, 1);

        // ConfinedByteBuffer full-capacity reset leaves buffer empty and redacted in Debug.
        let mut cbuf = ConfinedByteBuffer::with_capacity(64);
        for &b in b"TOP_SECRET_CREDENTIAL_999" {
            cbuf.push_byte(b, 64).expect("push");
        }
        assert_eq!(cbuf.len(), 25);
        assert_eq!(format!("{cbuf:?}"), "ConfinedByteBuffer([REDACTED])");
        cbuf.scrub_and_reset();
        assert!(cbuf.is_empty());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn serve_gateway_threaded_fails_closed_on_worker_panic_and_joins_all_workers() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct PanicOnTriggerHandler {
            completed_normal: AtomicUsize,
        }

        impl GatewayHandler for PanicOnTriggerHandler {
            fn handle<S: InboundStream>(
                &self,
                req: &GatewayRequest<'_>,
                responder: &mut GatewayResponder<'_, S>,
            ) -> Result<(), GatewayError> {
                let _guard = req.auth_guard();
                if req.target() == "/panic" {
                    panic!("synthetic worker panic for fail-closed regression");
                }
                self.completed_normal.fetch_add(1, Ordering::SeqCst);
                responder.send_response(200, "OK", "text/plain", &[], b"ok")
            }
        }

        let host = ExpectedLoopbackHost::ipv4_loopback(18_081).expect("host");
        let tok = ConfinedInboundBearerToken::from_str_checked("tok-panic-99").expect("tok");
        let policy = Arc::new(InboundSecurityPolicy::new(host, tok, 256).expect("policy"));
        let port = MemoryGatewayPort::new(host);

        let panic_req = concat!(
            "GET /panic HTTP/1.1\r\nHost: 127.0.0.1:18081\r\n",
            "Authorization: Bearer tok-panic-99\r\nConnection: close\r\n\r\n",
        );
        let ok_req = concat!(
            "GET /ok HTTP/1.1\r\nHost: 127.0.0.1:18081\r\n",
            "Authorization: Bearer tok-panic-99\r\nConnection: close\r\n\r\n",
        );
        let _h1 = port.push_raw_connection(panic_req.as_bytes().to_vec());
        let _h2 = port.push_raw_connection(ok_req.as_bytes().to_vec());

        let handler = Arc::new(PanicOnTriggerHandler {
            completed_normal: AtomicUsize::new(0),
        });
        let err = serve_gateway_threaded(
            &port,
            policy,
            Http1Config::conservative(),
            Arc::clone(&handler),
        )
        .expect_err("worker thread panic must fail closed with WorkerPanicked");
        assert_eq!(err, GatewayError::WorkerPanicked);
        assert_eq!(err.to_string(), "gateway worker thread panicked");
    }
}
