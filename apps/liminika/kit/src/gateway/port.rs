// name: apps/liminika/kit/src/gateway/port.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Colorless pluggable inbound connection port (`InboundStream` / `InboundGatewayPort`) and
//! WASM-compatible [`MemoryGatewayPort`] reference double (`0 std::net`, `0` external deps,
//! `0 unsafe`).
//!
//! Mirrors the `RawSlotStore` (`MemorySlotStore == FsSlotStore`) and `StreamTransport` port
//! convention so external transports, WASM hosts, and physical loopback sockets share one
//! verification contract and one independent security boundary.

use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::gateway::GatewayError;
use crate::gateway::security::ExpectedLoopbackHost;

/// Abstract byte-stream channel for one inbound connection (`Read + Write`), decoupling request
/// framing from OS sockets and monotonic wall-clock timers.
pub trait InboundStream: Read + Write {
    /// Signals the start of the next keep-alive request cycle on this connection.
    ///
    /// Returns `Ok(false)` when the transport requests clean shutdown or its connection wall-clock
    /// lifetime has elapsed.
    ///
    /// # Errors
    /// Returns [`GatewayError`] on transport deadline or I/O failure.
    fn begin_next_request(&mut self) -> Result<bool, GatewayError> {
        Ok(true)
    }

    /// Switches outbound writes to streaming mode (e.g., SSE) so transport-layer deadlines apply
    /// connection-lifetime rather than short request-read Slowloris bounds.
    fn enter_streaming_mode(&mut self) {}
}

/// Outcome of one poll step on [`InboundGatewayPort::accept_next`].
#[derive(Debug)]
pub enum InboundAccept<S> {
    /// Accepted inbound stream ready for request handling.
    Connection(S),
    /// No pending peer connection arrived during this step.
    Idle,
    /// Concurrency limit reached; transport already rejected the peer without spawning a worker.
    Saturated,
    /// Shutdown has been requested; server loop should exit cleanly.
    Shutdown,
}

/// Colorless pluggable inbound gateway port implemented by [`MemoryGatewayPort`] (WASM/in-memory)
/// and `LoopbackGatewayPort` (`feature = "serve"`, physical `platform/net` loopback TCP).
pub trait InboundGatewayPort {
    /// Concrete bidirectional stream type produced by accepted connections.
    type Stream: InboundStream + Send + 'static;

    /// Returns the expected numeric loopback host bound by this port.
    fn expected_host(&self) -> ExpectedLoopbackHost;

    /// Polls once for the next inbound connection, idle tick, saturation event, or shutdown.
    ///
    /// # Errors
    /// Returns [`GatewayError`] on unrecoverable listener failure.
    fn accept_next(&self) -> Result<InboundAccept<Self::Stream>, GatewayError>;

    /// Requests clean shutdown of the port.
    fn request_shutdown(&self);

    /// Requests graceful drain shutdown: stops accepting new connections and idle keep-alive
    /// turns while allowing already-authorized in-flight responses (including finite SSE
    /// snapshots) to finish writing cleanly.
    ///
    /// Defaults to [`Self::request_shutdown`] for transports without a separate drain latch.
    fn request_drain_shutdown(&self) {
        self.request_shutdown();
    }

    /// Returns `true` once shutdown has been requested.
    fn is_shutdown(&self) -> bool;
}

/// Shared inspection handle returned when scripting a connection on [`MemoryGatewayPort`].
#[derive(Debug, Clone)]
pub struct MemoryExchangeHandle {
    response: Arc<Mutex<Vec<u8>>>,
    bytes_read: Arc<AtomicUsize>,
}

impl MemoryExchangeHandle {
    /// Returns a snapshot of all bytes written by the server to this scripted connection.
    #[must_use]
    pub fn response_bytes(&self) -> Vec<u8> {
        self.response
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    /// Returns the response bytes decoded lossily as UTF-8 for assertion convenience.
    #[must_use]
    pub fn response_text(&self) -> String {
        String::from_utf8_lossy(&self.response_bytes()).into_owned()
    }

    /// Returns the exact count of client input bytes consumed by the server from this stream
    /// (allows proving strictly `0` body bytes were read on rejected requests).
    #[must_use]
    pub fn client_bytes_consumed(&self) -> usize {
        self.bytes_read.load(Ordering::Acquire)
    }
}

/// In-memory [`InboundStream`] backed by scripted client bytes and an observable server response
/// buffer (`0 std::net`, WASM-compatible).
#[derive(Debug)]
pub struct MemoryInboundStream {
    input: Vec<u8>,
    cursor: usize,
    response: Arc<Mutex<Vec<u8>>>,
    bytes_read: Arc<AtomicUsize>,
    fail_read_after: Option<usize>,
    max_requests_before_lifetime_end: Option<usize>,
    requests_started: usize,
}

impl MemoryInboundStream {
    /// Constructs a standalone in-memory stream from raw client bytes together with its inspection
    /// [`MemoryExchangeHandle`].
    #[must_use]
    pub fn new(input: Vec<u8>) -> (Self, MemoryExchangeHandle) {
        let response = Arc::new(Mutex::new(Vec::new()));
        let bytes_read = Arc::new(AtomicUsize::new(0));
        let handle = MemoryExchangeHandle {
            response: Arc::clone(&response),
            bytes_read: Arc::clone(&bytes_read),
        };
        let stream = Self {
            input,
            cursor: 0,
            response,
            bytes_read,
            fail_read_after: None,
            max_requests_before_lifetime_end: None,
            requests_started: 0,
        };
        (stream, handle)
    }

    /// Simulates a Slowloris / read timeout (`ErrorKind::TimedOut`) once `offset` bytes have been
    /// read from `input`.
    #[must_use]
    pub const fn with_timeout_after_bytes(mut self, offset: usize) -> Self {
        self.fail_read_after = Some(offset);
        self
    }

    /// Simulates connection wall-clock lifetime expiry after `count` keep-alive requests.
    #[must_use]
    pub const fn with_connection_lifetime_requests(mut self, count: usize) -> Self {
        self.max_requests_before_lifetime_end = Some(count);
        self
    }
}

impl InboundStream for MemoryInboundStream {
    fn begin_next_request(&mut self) -> Result<bool, GatewayError> {
        if let Some(max) = self.max_requests_before_lifetime_end
            && self.requests_started >= max
        {
            return Ok(false);
        }
        self.requests_started = self.requests_started.saturating_add(1);
        Ok(true)
    }
}

impl Read for MemoryInboundStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if let Some(limit) = self.fail_read_after
            && self.cursor >= limit
        {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "simulated inbound read timeout",
            ));
        }
        if self.cursor >= self.input.len() {
            return Ok(0);
        }
        let available = self.input.len() - self.cursor;
        let cap = if let Some(limit) = self.fail_read_after {
            available.min(limit.saturating_sub(self.cursor))
        } else {
            available
        };
        let n = buf.len().min(cap);
        buf[..n].copy_from_slice(&self.input[self.cursor..self.cursor + n]);
        self.cursor += n;
        self.bytes_read.fetch_add(n, Ordering::AcqRel);
        Ok(n)
    }
}

impl Write for MemoryInboundStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut guard = self
            .response
            .lock()
            .map_err(|_| io::Error::other("memory stream mutex poisoned"))?;
        guard.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[derive(Debug)]
enum QueuedMemoryEvent {
    Connection(MemoryInboundStream),
    Saturated,
}

/// Deterministic in-memory [`InboundGatewayPort`] for WASM hosts, unit testing, and shared
/// contract parity testing against `LoopbackGatewayPort`.
#[derive(Debug)]
pub struct MemoryGatewayPort {
    expected_host: ExpectedLoopbackHost,
    queue: Mutex<VecDeque<QueuedMemoryEvent>>,
    shutdown: AtomicBool,
    drain_shutdown: AtomicBool,
}

impl MemoryGatewayPort {
    /// Creates an empty in-memory gateway port bound logically to `expected_host`.
    #[must_use]
    pub fn new(expected_host: ExpectedLoopbackHost) -> Self {
        Self {
            expected_host,
            queue: Mutex::new(VecDeque::new()),
            shutdown: AtomicBool::new(false),
            drain_shutdown: AtomicBool::new(false),
        }
    }

    /// Returns `true` if [`InboundGatewayPort::request_drain_shutdown`] was invoked on this port.
    #[inline]
    #[must_use]
    pub fn is_drain_shutdown(&self) -> bool {
        self.drain_shutdown.load(Ordering::Acquire)
    }

    /// Enqueues one scripted client byte stream and returns its [`MemoryExchangeHandle`].
    pub fn push_raw_connection(&self, raw_bytes: Vec<u8>) -> MemoryExchangeHandle {
        let (stream, handle) = MemoryInboundStream::new(raw_bytes);
        self.push_stream(stream);
        handle
    }

    /// Enqueues a pre-configured [`MemoryInboundStream`].
    pub fn push_stream(&self, stream: MemoryInboundStream) {
        if let Ok(mut q) = self.queue.lock() {
            q.push_back(QueuedMemoryEvent::Connection(stream));
        }
    }

    /// Enqueues a simulated concurrency saturation event.
    pub fn push_saturated(&self) {
        if let Ok(mut q) = self.queue.lock() {
            q.push_back(QueuedMemoryEvent::Saturated);
        }
    }
}

impl InboundGatewayPort for MemoryGatewayPort {
    type Stream = MemoryInboundStream;

    fn expected_host(&self) -> ExpectedLoopbackHost {
        self.expected_host
    }

    fn accept_next(&self) -> Result<InboundAccept<Self::Stream>, GatewayError> {
        if self.is_shutdown() {
            return Ok(InboundAccept::Shutdown);
        }
        let next = self
            .queue
            .lock()
            .map_err(|_| GatewayError::Io(io::ErrorKind::Other))?
            .pop_front();
        match next {
            Some(QueuedMemoryEvent::Connection(stream)) => Ok(InboundAccept::Connection(stream)),
            Some(QueuedMemoryEvent::Saturated) => Ok(InboundAccept::Saturated),
            None => {
                self.request_shutdown();
                Ok(InboundAccept::Shutdown)
            }
        }
    }

    fn request_shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
    }

    fn request_drain_shutdown(&self) {
        self.drain_shutdown.store(true, Ordering::Release);
        self.shutdown.store(true, Ordering::Release);
    }

    fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }
}
