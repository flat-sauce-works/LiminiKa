// name: apps/liminika/kit/src/shadow_board/serve_runner.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Physical loopback `PureShadow` serve runner facade (`feature = "serve"`, `0` LLM deps, `0`
//! direct `std::net`/`std::fs`/`std::time` in `liminika-kit`, `0 unsafe`).
//!
//! Wires [`LoopbackGatewayPort`], [`InboundSecurityPolicy`], [`ShadowCompositeBoard`],
//! [`PureShadowGatewayHandler`], an optional pluggable [`ColdTelemetrySink`], a post-bind ready
//! callback, and an optional bounded request ceiling (`max_requests`) for deterministic 3-OS
//! batch execution and E2E testing.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use liminika_platform_net::{
    LoopbackBindSpec, LoopbackListenerConfig, LoopbackShutdownHandle,
    MAX_LOOPBACK_CONCURRENT_CONNECTIONS,
};
use liminika_shadow::ExpansionPolicy;

use crate::error::KitError;
use crate::gateway::{
    ConfinedBearerToken, DEFAULT_MAX_BODY_BYTES, ExpectedLoopbackHost, GatewayError,
    GatewayHandler, GatewayRequest, GatewayResponder, GatewayServerStats, HARD_MAX_BODY_BYTES,
    Http1Config, InboundGatewayPort as _, InboundSecurityPolicy, InboundStream,
    LoopbackGatewayPort, serve_gateway_threaded,
};
use crate::shadow_board::handler::{PureShadowGatewayHandler, PureShadowHandlerConfig};
use crate::shadow_board::telemetry_format::ColdTelemetrySink;
use crate::shadow_board::{ShadowAblationStage, ShadowCompositeBoard};

/// Default numeric loopback bind address for `PureShadow` local serving.
pub const DEFAULT_PURE_SHADOW_BIND_ADDR: &str = "127.0.0.1:8787";

/// Maximum concurrent connections allowed on the `PureShadow` loopback server.
pub const MAX_PURE_SHADOW_CONCURRENT_CONNECTIONS: usize = MAX_LOOPBACK_CONCURRENT_CONNECTIONS;

/// Configuration for [`serve_pure_shadow_loopback`] expressed strictly in primitive and
/// `liminika-kit` types so CLI shells need zero direct `platform/net` or `adapters/shadow` deps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PureShadowServeConfig {
    /// Active colorless 6-stage ablation profile (`0..=5`, default `PureShadow`).
    pub ablation_stage: ShadowAblationStage,
    /// Maximum authenticated HTTP request body size (`<= HARD_MAX_BODY_BYTES`).
    pub max_body_bytes: usize,
    /// Optional bounded authenticated-request ceiling (`Some(n)` stops cleanly after `n` handled
    /// requests; `Some(0)` is rejected fail-closed; `None` serves until shutdown).
    pub max_requests: Option<u64>,
    /// Maximum simultaneous accepted loopback TCP connections (`1..=256`).
    pub max_concurrent_connections: usize,
    /// Per-read socket timeout in milliseconds.
    pub read_timeout_ms: u64,
    /// Per-write socket timeout in milliseconds.
    pub write_timeout_ms: u64,
    /// Maximum idle wait between keep-alive turns in milliseconds.
    pub idle_timeout_ms: u64,
    /// Hard cumulative Slowloris deadline per request in milliseconds.
    pub request_deadline_ms: u64,
    /// Hard wall-clock lifetime per TCP connection in milliseconds.
    pub connection_lifetime_ms: u64,
    /// HTTP/1.1 framing and Keep-Alive ceilings.
    pub http1_config: Http1Config,
    /// Finite telemetry snapshot limits for `/v1/telemetry/{ndjson,sse}`.
    pub handler_config: PureShadowHandlerConfig,
}

impl Default for PureShadowServeConfig {
    fn default() -> Self {
        Self::conservative()
    }
}

impl PureShadowServeConfig {
    /// Conservative local loopback serving defaults protecting against Slowloris and thread DoS.
    #[inline]
    #[must_use]
    pub const fn conservative() -> Self {
        let listener = LoopbackListenerConfig::conservative();
        Self {
            ablation_stage: ShadowAblationStage::PureShadow,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_requests: None,
            max_concurrent_connections: listener.max_concurrent_connections,
            read_timeout_ms: listener.read_timeout_ms,
            write_timeout_ms: listener.write_timeout_ms,
            idle_timeout_ms: listener.idle_timeout_ms,
            request_deadline_ms: listener.request_deadline_ms,
            connection_lifetime_ms: listener.connection_lifetime_ms,
            http1_config: Http1Config::conservative(),
            handler_config: PureShadowHandlerConfig::conservative(),
        }
    }

    fn validate(self) -> Result<(), GatewayError> {
        if self.max_body_bytes > HARD_MAX_BODY_BYTES
            || self.max_concurrent_connections == 0
            || self.max_concurrent_connections > MAX_PURE_SHADOW_CONCURRENT_CONNECTIONS
            || matches!(self.max_requests, Some(0))
        {
            return Err(GatewayError::InvalidConfig);
        }
        Ok(())
    }

    const fn to_listener_config(self) -> LoopbackListenerConfig {
        LoopbackListenerConfig {
            read_timeout_ms: self.read_timeout_ms,
            write_timeout_ms: self.write_timeout_ms,
            idle_timeout_ms: self.idle_timeout_ms,
            request_deadline_ms: self.request_deadline_ms,
            connection_lifetime_ms: self.connection_lifetime_ms,
            max_concurrent_connections: self.max_concurrent_connections,
            accept_poll_ms: 10,
        }
    }
}

/// Deterministic summary returned once [`serve_pure_shadow_loopback`] exits cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PureShadowServeOutcome {
    /// Resolved non-zero numeric loopback host bound by the listener.
    pub bound_host: ExpectedLoopbackHost,
    /// Aggregate accepted, handled, rejected, saturated, and joined-worker counters.
    pub stats: GatewayServerStats,
}

/// Validates a raw numeric loopback bind string (`127.x.y.z:<port>` or `[::1]:<port>`, allowing
/// `:0` for OS-assigned ephemeral ports) without binding a socket or performing filesystem I/O.
///
/// # Errors
/// Returns [`KitError::Gateway`] (`GatewayError::InvalidEndpoint`) on hostnames (`localhost`),
/// wildcards (`0.0.0.0`, `[::]`), LAN/public IPs, schemes, leading zeros, or control bytes.
pub fn validate_loopback_bind_addr(raw: &str) -> Result<(), KitError> {
    LoopbackBindSpec::parse_numeric_loopback_allow_ephemeral(raw)
        .map(|_| ())
        .map_err(|_| KitError::Gateway(GatewayError::InvalidEndpoint))
}

struct BoundedPureShadowHandler {
    inner: PureShadowGatewayHandler,
    max_requests: Option<u64>,
    handled_requests: AtomicU64,
    shutdown: LoopbackShutdownHandle,
}

impl GatewayHandler for BoundedPureShadowHandler {
    fn handle<S: InboundStream>(
        &self,
        req: &GatewayRequest<'_>,
        responder: &mut GatewayResponder<'_, S>,
    ) -> Result<(), GatewayError> {
        if let Some(limit) = self.max_requests {
            let slot = self.handled_requests.fetch_add(1, Ordering::AcqRel);
            if slot >= limit {
                self.shutdown.request_drain_shutdown();
                return responder.send_rejection_and_close(
                    503,
                    "Service Unavailable",
                    "application/json",
                    &[],
                    br#"{"error":"request_limit_reached"}"#,
                );
            }
            let is_final_turn = slot.saturating_add(1) >= limit;
            if is_final_turn {
                // Advertise `Connection: close` on the final permitted turn and use graceful
                // drain-shutdown so sibling already-authorized finite SSE responses finish
                // cleanly while new accepts and idle keep-alive sockets stop immediately.
                responder.force_connection_close();
            }
            let res = self.inner.handle(req, responder);
            if is_final_turn {
                self.shutdown.request_drain_shutdown();
            }
            return res;
        }
        self.inner.handle(req, responder)
    }
}

/// Binds a strict numeric loopback `PureShadow` HTTP/1.1 + finite SSE server, invokes `on_ready`
/// strictly AFTER the OS socket is bound and listening, serves requests until shutdown or
/// `config.max_requests` is reached, joins all worker threads, and flushes any attached
/// [`ColdTelemetrySink`] before returning.
///
/// # Errors
/// Returns [`KitError`] fail-closed on invalid config/bind address, OS bind failure, ready
/// callback failure, or sink flush failure.
pub fn serve_pure_shadow_loopback<F>(
    bind_addr: &str,
    bearer_token: ConfinedBearerToken,
    config: PureShadowServeConfig,
    cold_sink: Option<Box<dyn ColdTelemetrySink>>,
    on_ready: F,
) -> Result<PureShadowServeOutcome, KitError>
where
    F: FnOnce(ExpectedLoopbackHost) -> Result<(), KitError>,
{
    config.validate().map_err(KitError::Gateway)?;
    let bind_spec = LoopbackBindSpec::parse_numeric_loopback_allow_ephemeral(bind_addr)
        .map_err(|_| KitError::Gateway(GatewayError::InvalidEndpoint))?;

    let mut board = ShadowCompositeBoard::new(ExpansionPolicy::default(), config.ablation_stage)?;
    if let Some(sink) = cold_sink {
        board = board.with_cold_sink(sink);
    }

    let port = LoopbackGatewayPort::bind(bind_spec, config.to_listener_config())?;
    let bound_host = port.expected_host();
    let policy = Arc::new(InboundSecurityPolicy::new(
        bound_host,
        bearer_token,
        config.max_body_bytes,
    )?);
    let shutdown = port.shutdown_handle();

    if let Err(err) = on_ready(bound_host) {
        port.request_shutdown();
        return Err(err);
    }

    let handler = Arc::new(BoundedPureShadowHandler {
        inner: PureShadowGatewayHandler::new(board, config.handler_config),
        max_requests: config.max_requests,
        handled_requests: AtomicU64::new(0),
        shutdown,
    });

    let serve_res =
        serve_gateway_threaded(&port, policy, config.http1_config, Arc::clone(&handler));

    // AUD-12: Always flush any attached cold telemetry sink after all workers joined, even on
    // abnormal gateway loop exit.
    let flush_res = handler.inner.with_board(|b| {
        if let Some(mut sink) = b.take_cold_sink() {
            sink.flush()
        } else {
            Ok(())
        }
    });

    let stats = serve_res?;
    flush_res??;

    Ok(PureShadowServeOutcome { bound_host, stats })
}
