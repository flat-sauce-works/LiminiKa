// name: bridges/llama/src/transport.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Physical loopback TCP transport realization (`std::net` confined exclusively to this module).
//!
//! Connects strictly to verified [`LoopbackEndpoint`] addresses, enforces both per-read socket
//! timeouts and cumulative turn wall-clock deadlines (`turn_deadline_ms`), measures live TTFT and
//! inter-token latency (ITL), and physically tears down the socket (`Shutdown::Both` + `Drop`) on
//! [`StreamControl::AbortEarly`] or any fail-closed error.

use std::io::Read;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use crate::client::{SsePostParams, StreamTransport, TransportTurnTiming};
use crate::endpoint::{LoopbackEndpoint, LoopbackHost};
use crate::error::BridgeError;
use crate::http::{
    StreamControl, read_http_control_status, stream_http_sse, write_http_post_empty_with_auth,
    write_http_post_request_with_auth,
};
use crate::json_stream::TokenEvent;
use crate::wire::{ConfinedAuthToken, InferenceDialect};

/// Configuration for [`TcpLoopbackTransport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopbackTransportConfig {
    /// TCP connection handshake timeout in milliseconds.
    pub connect_timeout_ms: u64,
    /// Per-read / per-write socket timeout in milliseconds.
    pub read_timeout_ms: u64,
    /// Hard cumulative turn deadline in milliseconds (slow-drip hang protection).
    pub turn_deadline_ms: u64,
}

impl Default for LoopbackTransportConfig {
    fn default() -> Self {
        Self::conservative()
    }
}

impl LoopbackTransportConfig {
    /// Conservative local loopback timeouts for consumer inference servers.
    #[inline]
    #[must_use]
    pub const fn conservative() -> Self {
        Self {
            connect_timeout_ms: 2_000,
            read_timeout_ms: 5_000,
            turn_deadline_ms: 30_000,
        }
    }
}

/// Physical loopback TCP realization implementing [`StreamTransport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TcpLoopbackTransport {
    config: LoopbackTransportConfig,
}

impl TcpLoopbackTransport {
    /// Constructs a loopback TCP transport with explicit timeout and turn-deadline limits.
    #[inline]
    #[must_use]
    pub const fn new(config: LoopbackTransportConfig) -> Self {
        Self { config }
    }

    fn connect(&self, endpoint: LoopbackEndpoint) -> Result<TcpStream, BridgeError> {
        let addr = endpoint_to_socket_addr(endpoint);
        let connect_to = Duration::from_millis(self.config.connect_timeout_ms.max(1));
        let stream = TcpStream::connect_timeout(&addr, connect_to)?;
        let io_to = Some(Duration::from_millis(self.config.read_timeout_ms.max(1)));
        stream.set_read_timeout(io_to)?;
        stream.set_write_timeout(io_to)?;
        let _ = stream.set_nodelay(true);
        Ok(stream)
    }
}

fn endpoint_to_socket_addr(endpoint: LoopbackEndpoint) -> SocketAddr {
    let ip = match endpoint.host() {
        LoopbackHost::V4([a, b, c, d]) => IpAddr::V4(Ipv4Addr::new(a, b, c, d)),
        LoopbackHost::V6(octets) => IpAddr::V6(Ipv6Addr::from(octets)),
    };
    SocketAddr::new(ip, endpoint.port())
}

struct DeadlineReader<'a> {
    stream: &'a mut TcpStream,
    deadline: Instant,
    per_read_timeout: Duration,
}

impl<'a> Read for DeadlineReader<'a> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let now = Instant::now();
        if now >= self.deadline {
            return Err(std::io::Error::other("turn deadline exceeded"));
        }
        let remaining = self.deadline.saturating_duration_since(now);
        let effective = remaining
            .min(self.per_read_timeout)
            .max(Duration::from_millis(1));
        self.stream.set_read_timeout(Some(effective))?;
        match self.stream.read(buf) {
            Ok(n) => Ok(n),
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) =>
            {
                if Instant::now() >= self.deadline {
                    Err(std::io::Error::other("turn deadline exceeded"))
                } else {
                    Err(err)
                }
            }
            Err(err) => Err(err),
        }
    }
}

impl StreamTransport for TcpLoopbackTransport {
    fn execute_sse_post(
        &mut self,
        endpoint: LoopbackEndpoint,
        path: &str,
        body: &[u8],
        dialect: InferenceDialect,
        max_response_bytes: usize,
        on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, BridgeError>,
    ) -> Result<TransportTurnTiming, BridgeError> {
        self.execute_sse_post_with_auth(
            SsePostParams {
                endpoint,
                path,
                body,
                auth: None,
                dialect,
                max_response_bytes,
            },
            on_event,
        )
    }

    fn execute_sse_post_with_auth(
        &mut self,
        params: SsePostParams<'_>,
        on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, BridgeError>,
    ) -> Result<TransportTurnTiming, BridgeError> {
        let start = Instant::now();
        let deadline = start + Duration::from_millis(self.config.turn_deadline_ms.max(1));
        let mut stream = self.connect(params.endpoint)?;
        write_http_post_request_with_auth(
            &mut stream,
            params.endpoint,
            params.path,
            "application/json",
            params.auth,
            params.body,
        )?;

        let mut ttft_ms: Option<u32> = None;
        let mut last_token_at: Option<Instant> = None;
        let mut itl_sum_ms: u64 = 0;
        let mut itl_count: u64 = 0;

        let mut deadline_reader = DeadlineReader {
            stream: &mut stream,
            deadline,
            per_read_timeout: Duration::from_millis(self.config.read_timeout_ms.max(1)),
        };

        let result = stream_http_sse(
            &mut deadline_reader,
            params.dialect,
            params.max_response_bytes,
            |ev| {
                let now = Instant::now();
                if now >= deadline {
                    return Err(BridgeError::TurnDeadlineExceeded);
                }
                if !ev.is_done_marker {
                    if ttft_ms.is_none() {
                        ttft_ms = Some(
                            now.saturating_duration_since(start)
                                .as_millis()
                                .min(u128::from(u32::MAX)) as u32,
                        );
                    } else if let Some(prev) = last_token_at {
                        itl_sum_ms = itl_sum_ms.saturating_add(
                            now.saturating_duration_since(prev)
                                .as_millis()
                                .min(u128::from(u64::MAX)) as u64,
                        );
                        itl_count = itl_count.saturating_add(1);
                    }
                    last_token_at = Some(now);
                }
                on_event(ev)
            },
        );

        let _ = stream.shutdown(Shutdown::Both);
        drop(stream);

        let summary = match result {
            Ok(s) => s,
            Err(BridgeError::Io {
                kind: std::io::ErrorKind::Other,
            }) if Instant::now() >= deadline => {
                return Err(BridgeError::TurnDeadlineExceeded);
            }
            Err(err) => return Err(err),
        };

        let mean_itl_ms = itl_sum_ms
            .checked_div(itl_count)
            .map(|v| v.min(u64::from(u32::MAX)) as u32);

        Ok(TransportTurnTiming {
            stream: summary,
            ttft_ms,
            mean_itl_ms,
        })
    }

    fn post_slot_erase(
        &mut self,
        endpoint: LoopbackEndpoint,
        slot_id: u32,
    ) -> Result<u16, BridgeError> {
        self.post_slot_erase_with_auth(endpoint, slot_id, None)
    }

    fn post_slot_erase_with_auth(
        &mut self,
        endpoint: LoopbackEndpoint,
        slot_id: u32,
        auth: Option<&ConfinedAuthToken>,
    ) -> Result<u16, BridgeError> {
        let mut stream = self.connect(endpoint)?;
        let path = format!("/slots/{slot_id}?action=erase");
        write_http_post_empty_with_auth(&mut stream, endpoint, &path, auth)?;
        let status = read_http_control_status(&mut stream);
        let _ = stream.shutdown(Shutdown::Both);
        status
    }
}
