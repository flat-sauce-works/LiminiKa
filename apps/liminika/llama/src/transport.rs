// name: apps/liminika/llama/src/transport.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Loopback HTTP/SSE [`StreamTransport`] adapter wired over `liminika-platform-net` (`0 std::net`,
//! `0 std::time`, `0 std::fs`, `0 unsafe`).

use liminika_llm::http::{
    StreamControl, read_http_control_status, stream_http_sse, write_http_post_empty_with_auth,
    write_http_post_request_with_auth,
};
use liminika_llm::json_stream::TokenEvent;
use liminika_llm::wire::ConfinedOutboundBearerToken;
use liminika_platform_net::{
    LoopbackDeadlineReader, LoopbackEndpoint, LoopbackTransportConfig, MonotonicStopwatch,
    TcpLoopbackConnector, TcpLoopbackStream,
};
use liminika_runtime::{EgressPermit, LoopbackCleanupPermit};

use crate::client::{LoopbackAttemptPermit, SsePostParams, StreamTransport, TransportTurnTiming};
use crate::error::LlamaClientError;
use crate::loopback_endpoint_to_target;

/// Physical loopback TCP realization implementing [`StreamTransport`] via `liminika-platform-net`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TcpLoopbackTransport {
    connector: TcpLoopbackConnector,
    last_attempt_elapsed_ms: u32,
}

impl TcpLoopbackTransport {
    /// Constructs a loopback TCP transport with explicit timeout and turn-deadline limits.
    #[inline]
    #[must_use]
    pub const fn new(config: LoopbackTransportConfig) -> Self {
        Self {
            connector: TcpLoopbackConnector::new(config),
            last_attempt_elapsed_ms: 0,
        }
    }
}

impl StreamTransport for TcpLoopbackTransport {
    #[inline]
    fn turn_deadline_ms(&self) -> Option<u64> {
        Some(self.connector.config().turn_deadline_ms)
    }

    #[inline]
    fn last_attempt_elapsed_ms(&self) -> u32 {
        self.last_attempt_elapsed_ms
    }

    #[inline]
    fn clear_last_attempt_elapsed_ms(&mut self) {
        self.last_attempt_elapsed_ms = 0;
    }

    fn execute_sse_post(
        &mut self,
        params: SsePostParams<'_>,
        on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
    ) -> Result<TransportTurnTiming, LlamaClientError> {
        self.last_attempt_elapsed_ms = 0;
        let cfg = self.connector.config();
        let target = loopback_endpoint_to_target(params.endpoint)?;
        let effective_deadline_ms = match params.remaining_deadline_ms {
            Some(0) => return Err(LlamaClientError::TurnDeadlineExceeded),
            Some(rem) => rem.min(cfg.turn_deadline_ms),
            None => cfg.turn_deadline_ms,
        };
        if effective_deadline_ms == 0 {
            return Err(LlamaClientError::TurnDeadlineExceeded);
        }
        let mut stopwatch = MonotonicStopwatch::start_with_deadline_ms(effective_deadline_ms)?;
        let connect_res = match params.permit {
            LoopbackAttemptPermit::Public(p) => {
                if !p.is_public_only() {
                    return Err(LlamaClientError::FailClosedAborted);
                }
                self.connector.connect_with_permit_within(
                    params.endpoint,
                    p,
                    Some(effective_deadline_ms),
                )
            }
            LoopbackAttemptPermit::ConfinedInference(p) => self
                .connector
                .connect_confined_primary_within(params.endpoint, p, Some(effective_deadline_ms)),
        };
        let mut stream = match connect_res {
            Ok(s) => s,
            Err(err) => {
                self.last_attempt_elapsed_ms = stopwatch.elapsed_ms();
                if stopwatch.is_expired() {
                    return Err(LlamaClientError::TurnDeadlineExceeded);
                }
                return Err(LlamaClientError::from(err));
            }
        };
        if let Err(err) = write_http_post_request_with_auth(
            &mut stream,
            target,
            params.path,
            "application/json",
            params.auth,
            params.body,
        )
        .map_err(LlamaClientError::from)
        {
            self.last_attempt_elapsed_ms = stopwatch.elapsed_ms();
            stream.shutdown_both();
            if stopwatch.is_expired()
                && matches!(
                    err,
                    LlamaClientError::ReadTimeout
                        | LlamaClientError::Io {
                            kind: std::io::ErrorKind::Other,
                        }
                )
            {
                return Err(LlamaClientError::TurnDeadlineExceeded);
            }
            return Err(err);
        }

        let mut ttft_ms: Option<u32> = None;
        let mut itl_sum_ms: u64 = 0;
        let mut itl_count: u64 = 0;

        let effective_read_timeout = cfg.read_timeout_ms.min(effective_deadline_ms).max(1);
        let mut deadline_reader =
            LoopbackDeadlineReader::new(&mut stream, stopwatch, effective_read_timeout);

        let result = stream_http_sse(
            &mut deadline_reader,
            params.dialect,
            params.max_response_bytes,
            |mut ev| {
                if stopwatch.is_expired() {
                    ev.scrub();
                    return Err(LlamaClientError::TurnDeadlineExceeded);
                }
                if !ev.is_done_marker && !ev.text.is_empty() {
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

        let elapsed_ms = stopwatch.elapsed_ms();
        self.last_attempt_elapsed_ms = elapsed_ms;
        stream.shutdown_both();
        drop(stream);

        let summary = match result {
            Ok(s) => s,
            Err(
                LlamaClientError::ReadTimeout
                | LlamaClientError::Io {
                    kind: std::io::ErrorKind::Other,
                },
            ) if stopwatch.is_expired() => {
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
            elapsed_ms,
        })
    }

    fn post_slot_erase(
        &mut self,
        endpoint: LoopbackEndpoint,
        slot_id: u32,
        auth: Option<&ConfinedOutboundBearerToken>,
        permit: LoopbackCleanupPermit,
    ) -> Result<u16, LlamaClientError> {
        let cfg = self.connector.config();
        let stopwatch = MonotonicStopwatch::start_with_deadline_ms(cfg.turn_deadline_ms)?;
        let stream = self.connector.connect_confined_cleanup(endpoint, permit)?;
        send_slot_erase_http(
            stream,
            endpoint,
            slot_id,
            auth,
            stopwatch,
            cfg.read_timeout_ms,
        )
    }

    fn post_public_slot_erase(
        &mut self,
        endpoint: LoopbackEndpoint,
        slot_id: u32,
        auth: Option<&ConfinedOutboundBearerToken>,
        permit: EgressPermit,
    ) -> Result<u16, LlamaClientError> {
        if !permit.is_public_only() {
            return Err(LlamaClientError::FailClosedAborted);
        }
        let cfg = self.connector.config();
        let stopwatch = MonotonicStopwatch::start_with_deadline_ms(cfg.turn_deadline_ms)?;
        let stream = self.connector.connect_with_permit(endpoint, permit)?;
        send_slot_erase_http(
            stream,
            endpoint,
            slot_id,
            auth,
            stopwatch,
            cfg.read_timeout_ms,
        )
    }
}

fn send_slot_erase_http(
    mut stream: TcpLoopbackStream,
    endpoint: LoopbackEndpoint,
    slot_id: u32,
    auth: Option<&ConfinedOutboundBearerToken>,
    stopwatch: MonotonicStopwatch,
    read_timeout_ms: u64,
) -> Result<u16, LlamaClientError> {
    let target = loopback_endpoint_to_target(endpoint)?;
    let path = format!("/slots/{slot_id}?action=erase");
    if let Err(err) = write_http_post_empty_with_auth(&mut stream, target, &path, auth)
        .map_err(LlamaClientError::from)
    {
        stream.shutdown_both();
        if stopwatch.is_expired()
            && matches!(
                err,
                LlamaClientError::ReadTimeout
                    | LlamaClientError::Io {
                        kind: std::io::ErrorKind::Other,
                    }
            )
        {
            return Err(LlamaClientError::TurnDeadlineExceeded);
        }
        return Err(err);
    }
    let mut deadline_reader = LoopbackDeadlineReader::new(&mut stream, stopwatch, read_timeout_ms);
    let status =
        match read_http_control_status(&mut deadline_reader).map_err(LlamaClientError::from) {
            Ok(code) => Ok(code),
            Err(
                LlamaClientError::ReadTimeout
                | LlamaClientError::Io {
                    kind: std::io::ErrorKind::Other,
                },
            ) if stopwatch.is_expired() => Err(LlamaClientError::TurnDeadlineExceeded),
            Err(err) => Err(err),
        };
    stream.shutdown_both();
    status
}
