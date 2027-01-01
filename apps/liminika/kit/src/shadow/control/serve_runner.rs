// name: apps/liminika/kit/src/shadow/control/serve_runner.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pluggable [`InboundGatewayPort`] and physical loopback `Shadow` serve runner facades (`0` LLM
//! deps, `0` direct `std::net`/`std::fs`/`std::time` in `liminika-kit`, `0 unsafe`).
//!
//! - Transport-agnostic [`serve_shadow_on_port_sequential`] (WASM-compatible) and
//!   [`serve_shadow_on_port`] (native threaded) accept any [`InboundGatewayPort`] and pre-built
//!   [`ShadowCompositeBoard`], coordinating bounded request ceilings via
//!   [`InboundGatewayPort::request_drain_shutdown`].
//! - Physical loopback wrappers `serve_shadow_loopback_with_board` and `serve_shadow_loopback`
//!   (`feature = "serve"`) bind `LoopbackGatewayPort` and delegate directly to the generic port
//!   runner.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "serve")]
use liminika_platform_net::{LoopbackListenerConfig, MAX_LOOPBACK_CONCURRENT_CONNECTIONS};
use liminika_runtime::LoopbackBindSpec;
#[cfg(feature = "serve")]
use liminika_shadow::ExpansionPolicy;

use crate::error::KitError;
#[cfg(feature = "serve")]
use crate::gateway::LoopbackGatewayPort;
#[cfg(not(target_arch = "wasm32"))]
use crate::gateway::serve_gateway_threaded;
use crate::gateway::{
    ConfinedInboundBearerToken, DEFAULT_MAX_BODY_BYTES, ExpectedLoopbackHost, GatewayError,
    GatewayHandler, GatewayRequest, GatewayResponder, GatewayServerStats, HARD_MAX_BODY_BYTES,
    Http1Config, InboundGatewayPort, InboundSecurityPolicy, InboundStream,
    serve_gateway_sequential,
};
#[cfg(feature = "serve")]
use crate::shadow::control::ablation::ShadowAblationStage;
use crate::shadow::control::board::ShadowCompositeBoard;
use crate::shadow::control::handler::{ShadowGatewayHandler, ShadowHandlerConfig};
#[cfg(feature = "serve")]
use crate::shadow::telemetry::ColdTelemetrySink;

/// Default numeric loopback bind address for `Shadow` local serving.
pub const DEFAULT_SHADOW_BIND_ADDR: &str = "127.0.0.1:8787";

/// Maximum concurrent connections allowed on the `Shadow` loopback server (`feature = "serve"`).
#[cfg(feature = "serve")]
pub const MAX_SHADOW_CONCURRENT_CONNECTIONS: usize = MAX_LOOPBACK_CONCURRENT_CONNECTIONS;

/// Transport-agnostic serving configuration for [`serve_shadow_on_port`] and
/// [`serve_shadow_on_port_sequential`] (`0` `platform/net` dependency, WASM-compatible).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShadowPortServeConfig {
    /// Maximum authenticated HTTP request body size (`<= HARD_MAX_BODY_BYTES`).
    pub max_body_bytes: usize,
    /// Optional bounded authenticated-request ceiling (`Some(n)` stops cleanly after `n` handled
    /// requests via [`InboundGatewayPort::request_drain_shutdown`]; `Some(0)` fails closed).
    pub max_requests: Option<u64>,
    /// HTTP/1.1 framing and Keep-Alive ceilings.
    pub http1_config: Http1Config,
    /// Finite telemetry snapshot limits for `/v1/telemetry/{ndjson,sse}`.
    pub handler_config: ShadowHandlerConfig,
}

impl Default for ShadowPortServeConfig {
    fn default() -> Self {
        Self::conservative()
    }
}

impl ShadowPortServeConfig {
    /// Conservative transport-agnostic serving defaults.
    #[inline]
    #[must_use]
    pub const fn conservative() -> Self {
        Self {
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_requests: None,
            http1_config: Http1Config::conservative(),
            handler_config: ShadowHandlerConfig::conservative(),
        }
    }

    fn validate(self) -> Result<(), GatewayError> {
        if self.max_body_bytes > HARD_MAX_BODY_BYTES || matches!(self.max_requests, Some(0)) {
            return Err(GatewayError::InvalidConfig);
        }
        Ok(())
    }
}

/// Configuration for [`serve_shadow_loopback`] expressed strictly in primitive and
/// `liminika-kit` types so CLI shells need zero direct `platform/net` or `adapters/shadow` deps.
#[cfg(feature = "serve")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShadowServeConfig {
    /// Active colorless 6-stage ablation stage (`0..=5`, default `Autonomous`).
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
    pub handler_config: ShadowHandlerConfig,
}

#[cfg(feature = "serve")]
impl Default for ShadowServeConfig {
    fn default() -> Self {
        Self::conservative()
    }
}

#[cfg(feature = "serve")]
impl ShadowServeConfig {
    /// Conservative local loopback serving defaults protecting against Slowloris and thread DoS.
    #[inline]
    #[must_use]
    pub const fn conservative() -> Self {
        let listener = LoopbackListenerConfig::conservative();
        Self {
            ablation_stage: ShadowAblationStage::Autonomous,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_requests: None,
            max_concurrent_connections: listener.max_concurrent_connections,
            read_timeout_ms: listener.read_timeout_ms,
            write_timeout_ms: listener.write_timeout_ms,
            idle_timeout_ms: listener.idle_timeout_ms,
            request_deadline_ms: listener.request_deadline_ms,
            connection_lifetime_ms: listener.connection_lifetime_ms,
            http1_config: Http1Config::conservative(),
            handler_config: ShadowHandlerConfig::conservative(),
        }
    }

    fn validate(self) -> Result<(), GatewayError> {
        self.to_port_config().validate()?;
        if self.max_concurrent_connections == 0
            || self.max_concurrent_connections > MAX_SHADOW_CONCURRENT_CONNECTIONS
        {
            return Err(GatewayError::InvalidConfig);
        }
        Ok(())
    }

    const fn to_port_config(self) -> ShadowPortServeConfig {
        ShadowPortServeConfig {
            max_body_bytes: self.max_body_bytes,
            max_requests: self.max_requests,
            http1_config: self.http1_config,
            handler_config: self.handler_config,
        }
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

/// Deterministic summary returned once a `Shadow` gateway serve loop exits cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShadowServeOutcome {
    /// Resolved non-zero numeric loopback host bound by the port.
    pub bound_host: ExpectedLoopbackHost,
    /// Aggregate accepted, handled, rejected, saturated, and joined-worker counters.
    pub stats: GatewayServerStats,
}

/// Validates a raw numeric loopback bind string (`127.x.y.z:<port>` or `[::1]:<port>`, allowing
/// `:0` for OS-assigned ephemeral ports) without binding a socket or performing filesystem I/O
/// (WASM-compatible).
///
/// # Errors
/// Returns [`KitError::Gateway`] (`GatewayError::InvalidEndpoint`) on hostnames (`localhost`),
/// wildcards (`0.0.0.0`, `[::]`), LAN/public IPs, schemes, leading zeros, or control bytes.
pub fn validate_loopback_bind_addr(raw: &str) -> Result<(), KitError> {
    LoopbackBindSpec::parse_numeric_loopback_allow_ephemeral(raw)
        .map(|_| ())
        .map_err(|_| KitError::Gateway(GatewayError::InvalidEndpoint))
}

struct BoundedShadowHandler<P> {
    inner: ShadowGatewayHandler,
    max_requests: Option<u64>,
    handled_requests: AtomicU64,
    port: Arc<P>,
}

impl<P: InboundGatewayPort + Send + Sync> GatewayHandler for BoundedShadowHandler<P> {
    fn handle<S: InboundStream>(
        &self,
        req: &GatewayRequest<'_>,
        responder: &mut GatewayResponder<'_, S>,
    ) -> Result<(), GatewayError> {
        if let Some(limit) = self.max_requests {
            let slot = self.handled_requests.fetch_add(1, Ordering::AcqRel);
            if slot >= limit {
                self.port.request_drain_shutdown();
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
                // Advertise `Connection: close` on the final permitted turn and trigger graceful
                // drain-shutdown via `InboundGatewayPort` so sibling already-authorized finite SSE
                // responses finish cleanly while new accepts and idle keep-alives stop immediately.
                responder.force_connection_close();
            }
            let res = self.inner.handle(req, responder);
            if is_final_turn {
                self.port.request_drain_shutdown();
            }
            return res;
        }
        self.inner.handle(req, responder)
    }
}

/// Runs a deterministic single-threaded `Shadow` gateway loop over any [`InboundGatewayPort`] and
/// pre-built [`ShadowCompositeBoard`] (`0` threads, WASM-compatible), flushing any attached cold
/// telemetry sink before returning.
///
/// # Errors
/// Returns [`KitError`] on invalid config, ready-callback failure, accept failure, or sink flush
/// failure.
pub fn serve_shadow_on_port_sequential<P, F>(
    port: Arc<P>,
    board: ShadowCompositeBoard,
    bearer_token: ConfinedInboundBearerToken,
    config: ShadowPortServeConfig,
    on_ready: F,
) -> Result<ShadowServeOutcome, KitError>
where
    P: InboundGatewayPort + Send + Sync,
    F: FnOnce(ExpectedLoopbackHost) -> Result<(), KitError>,
{
    config.validate().map_err(KitError::Gateway)?;
    let bound_host = port.expected_host();
    let policy = InboundSecurityPolicy::new(bound_host, bearer_token, config.max_body_bytes)?;

    if let Err(err) = on_ready(bound_host) {
        port.request_shutdown();
        return Err(err);
    }

    let handler = BoundedShadowHandler {
        inner: ShadowGatewayHandler::new(board, config.handler_config),
        max_requests: config.max_requests,
        handled_requests: AtomicU64::new(0),
        port: Arc::clone(&port),
    };

    let serve_res = serve_gateway_sequential(port.as_ref(), &policy, config.http1_config, &handler);
    let flush_res = handler.inner.with_board(|b| {
        if let Some(mut sink) = b.take_cold_sink() {
            sink.flush()
        } else {
            Ok(())
        }
    });

    let stats = serve_res?;
    flush_res??;
    Ok(ShadowServeOutcome { bound_host, stats })
}

/// Runs a bounded multi-threaded `Shadow` gateway loop over any [`InboundGatewayPort`] and
/// pre-built [`ShadowCompositeBoard`], joining all worker threads and flushing any attached cold
/// telemetry sink before returning.
///
/// # Errors
/// Returns [`KitError`] on invalid config, ready-callback failure, accept/worker failure, or sink
/// flush failure.
#[cfg(not(target_arch = "wasm32"))]
pub fn serve_shadow_on_port<P, F>(
    port: Arc<P>,
    board: ShadowCompositeBoard,
    bearer_token: ConfinedInboundBearerToken,
    config: ShadowPortServeConfig,
    on_ready: F,
) -> Result<ShadowServeOutcome, KitError>
where
    P: InboundGatewayPort + Send + Sync + 'static,
    F: FnOnce(ExpectedLoopbackHost) -> Result<(), KitError>,
{
    config.validate().map_err(KitError::Gateway)?;
    let bound_host = port.expected_host();
    let policy = Arc::new(InboundSecurityPolicy::new(
        bound_host,
        bearer_token,
        config.max_body_bytes,
    )?);

    if let Err(err) = on_ready(bound_host) {
        port.request_shutdown();
        return Err(err);
    }

    let handler = Arc::new(BoundedShadowHandler {
        inner: ShadowGatewayHandler::new(board, config.handler_config),
        max_requests: config.max_requests,
        handled_requests: AtomicU64::new(0),
        port: Arc::clone(&port),
    });

    let serve_res = serve_gateway_threaded(
        port.as_ref(),
        policy,
        config.http1_config,
        Arc::clone(&handler),
    );

    // Always flush any attached cold telemetry sink after all workers joined, even on abnormal
    // gateway loop exit.
    let flush_res = handler.inner.with_board(|b| {
        if let Some(mut sink) = b.take_cold_sink() {
            sink.flush()
        } else {
            Ok(())
        }
    });

    let stats = serve_res?;
    flush_res??;
    Ok(ShadowServeOutcome { bound_host, stats })
}

/// Binds a strict numeric loopback `Shadow` HTTP/1.1 + finite SSE server over a caller-supplied
/// pre-built [`ShadowCompositeBoard`] (`feature = "serve"`).
///
/// # Errors
/// Returns [`KitError`] fail-closed on invalid config/bind address, OS bind failure, ready
/// callback failure, or sink flush failure.
#[cfg(feature = "serve")]
pub fn serve_shadow_loopback_with_board<F>(
    bind_addr: &str,
    board: ShadowCompositeBoard,
    bearer_token: ConfinedInboundBearerToken,
    config: ShadowServeConfig,
    on_ready: F,
) -> Result<ShadowServeOutcome, KitError>
where
    F: FnOnce(ExpectedLoopbackHost) -> Result<(), KitError>,
{
    config.validate().map_err(KitError::Gateway)?;
    let bind_spec = LoopbackBindSpec::parse_numeric_loopback_allow_ephemeral(bind_addr)
        .map_err(|_| KitError::Gateway(GatewayError::InvalidEndpoint))?;
    let port = Arc::new(LoopbackGatewayPort::bind(
        bind_spec,
        config.to_listener_config(),
    )?);
    serve_shadow_on_port(port, board, bearer_token, config.to_port_config(), on_ready)
}

/// Binds a strict numeric loopback `Shadow` HTTP/1.1 + finite SSE server, invokes `on_ready`
/// strictly AFTER the OS socket is bound and listening, serves requests until shutdown or
/// `config.max_requests` is reached, joins all worker threads, and flushes any attached
/// [`ColdTelemetrySink`] before returning.
///
/// # Errors
/// Returns [`KitError`] fail-closed on invalid config/bind address, OS bind failure, ready
/// callback failure, or sink flush failure.
#[cfg(feature = "serve")]
pub fn serve_shadow_loopback<F>(
    bind_addr: &str,
    bearer_token: ConfinedInboundBearerToken,
    config: ShadowServeConfig,
    cold_sink: Option<Box<dyn ColdTelemetrySink>>,
    on_ready: F,
) -> Result<ShadowServeOutcome, KitError>
where
    F: FnOnce(ExpectedLoopbackHost) -> Result<(), KitError>,
{
    config.validate().map_err(KitError::Gateway)?;
    let mut board = ShadowCompositeBoard::new(ExpansionPolicy::default(), config.ablation_stage)?;
    if let Some(sink) = cold_sink {
        board = board.with_cold_sink(sink);
    }
    serve_shadow_loopback_with_board(bind_addr, board, bearer_token, config, on_ready)
}
