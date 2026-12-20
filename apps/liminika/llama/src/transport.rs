// name: apps/liminika/llama/src/transport.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Loopback HTTP/SSE [`StreamTransport`] adapter wired over `liminika-platform-net` (`0 std::net`,
//! `0 std::time`, `0 std::fs`, `0 unsafe`).

use liminika_llm::http::{
    StreamControl, read_http_control_status, stream_http_sse, write_http_post_empty_with_auth,
    write_http_post_request_with_auth,
};
use liminika_llm::json_stream::TokenEvent;
use liminika_llm::wire::ConfinedAuthToken;
use liminika_llm::wire_error::WireDialect;
use liminika_platform_net::{
    LoopbackDeadlineReader, LoopbackEndpoint, LoopbackTransportConfig, MonotonicStopwatch,
    TcpLoopbackConnector,
};

use crate::client::{SsePostParams, StreamTransport, TransportTurnTiming};
use crate::error::LlamaClientError;
use crate::loopback_endpoint_to_target;

/// Physical loopback TCP realization implementing [`StreamTransport`] via `liminika-platform-net`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TcpLoopbackTransport {
    connector: TcpLoopbackConnector,
}

impl TcpLoopbackTransport {
    /// Constructs a loopback TCP transport with explicit timeout and turn-deadline limits.
    #[inline]
    #[must_use]
    pub const fn new(config: LoopbackTransportConfig) -> Self {
        Self {
            connector: TcpLoopbackConnector::new(config),
        }
    }
}

impl StreamTransport for TcpLoopbackTransport {
    fn execute_sse_post(
        &mut self,
        endpoint: LoopbackEndpoint,
        path: &str,
        body: &[u8],
        dialect: WireDialect,
        max_response_bytes: usize,
        on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
    ) -> Result<TransportTurnTiming, LlamaClientError> {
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
        on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
    ) -> Result<TransportTurnTiming, LlamaClientError> {
        let cfg = self.connector.config();
        let target = loopback_endpoint_to_target(params.endpoint)?;
        let mut stopwatch = MonotonicStopwatch::start_with_deadline_ms(cfg.turn_deadline_ms)?;
        let mut stream = self.connector.connect(params.endpoint)?;
        write_http_post_request_with_auth(
            &mut stream,
            target,
            params.path,
            "application/json",
            params.auth,
            params.body,
        )?;

        let mut ttft_ms: Option<u32> = None;
        let mut itl_sum_ms: u64 = 0;
        let mut itl_count: u64 = 0;

        let mut deadline_reader =
            LoopbackDeadlineReader::new(&mut stream, stopwatch, cfg.read_timeout_ms);

        let result = stream_http_sse(
            &mut deadline_reader,
            params.dialect,
            params.max_response_bytes,
            |ev| {
                if stopwatch.is_expired() {
                    return Err(LlamaClientError::TurnDeadlineExceeded);
                }
                if !ev.is_done_marker {
                    let (total_ms, delta_ms) = stopwatch.mark_tick_ms();
                    if ttft_ms.is_none() {
                        ttft_ms = Some(total_ms);
                    } else if let Some(delta) = delta_ms {
                        itl_sum_ms = itl_sum_ms.saturating_add(delta);
                        itl_count = itl_count.saturating_add(1);
                    }
                }
                on_event(ev)
            },
        );

        stream.shutdown_both();
        drop(stream);

        let summary = match result {
            Ok(s) => s,
            Err(LlamaClientError::Io {
                kind: std::io::ErrorKind::Other,
            }) if stopwatch.is_expired() => {
                return Err(LlamaClientError::TurnDeadlineExceeded);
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
    ) -> Result<u16, LlamaClientError> {
        self.post_slot_erase_with_auth(endpoint, slot_id, None)
    }

    fn post_slot_erase_with_auth(
        &mut self,
        endpoint: LoopbackEndpoint,
        slot_id: u32,
        auth: Option<&ConfinedAuthToken>,
    ) -> Result<u16, LlamaClientError> {
        let target = loopback_endpoint_to_target(endpoint)?;
        let mut stream = self.connector.connect(endpoint)?;
        let path = format!("/slots/{slot_id}?action=erase");
        write_http_post_empty_with_auth(&mut stream, target, &path, auth)?;
        let status = read_http_control_status(&mut stream).map_err(LlamaClientError::from);
        stream.shutdown_both();
        status
    }
}
