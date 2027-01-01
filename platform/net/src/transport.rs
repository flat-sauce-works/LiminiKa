// name: platform/net/src/transport.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Physical loopback TCP transport primitives (`std::net` and `std::time::Instant` confined).
//!
//! Connects and listens strictly on verified numeric loopback addresses (`127.0.0.0/8` / `[::1]`),
//! enforces per-read/per-write socket timeouts, idle timeouts, cumulative per-request and
//! connection-lifetime deadlines, pre-spawn RAII concurrency limits, and physical socket teardown
//! (`Shutdown::Both`) on drop.

use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use liminika_codec::{EgressPermit, LoopbackCleanupPermit, LoopbackPrimaryPermit, NetError};

use crate::endpoint::{LoopbackBindSpec, LoopbackEndpoint, LoopbackHost};

/// Maximum permitted concurrent loopback listener connections (hard ceiling against thread exhaustion).
pub const MAX_LOOPBACK_CONCURRENT_CONNECTIONS: usize = 256;

/// Upper bound on cumulative turn deadline milliseconds (`u32::MAX` ms, ~49.7 days), matching
/// [`MonotonicStopwatch::elapsed_ms`] saturation and preventing cross-OS `Instant` overflow.
pub const MAX_STOPWATCH_DEADLINE_MS: u64 = u32::MAX as u64;

/// Maximum idle poll slice when waiting for the first byte of a keep-alive request so shutdown
/// wakes idle worker threads promptly across all platforms.
const IDLE_SHUTDOWN_POLL_SLICE_MS: u64 = 50;

/// Maximum unread client bytes drained during graceful half-close on a server connection so
/// Windows Winsock emits a clean `FIN` instead of `TCP RST` on pre-body rejections.
const GRACEFUL_CLOSE_MAX_DRAIN_BYTES: usize = 65_536;

/// Hard wall-clock ceiling (ms) for bounded post-`Shutdown::Write` drain on server drop.
const GRACEFUL_CLOSE_DRAIN_WINDOW_MS: u64 = 25;

/// Maximum unread client bytes drained in non-blocking mode on synchronous saturation rejection
/// (zero blocking stall on the accept loop).
const NONBLOCKING_CLOSE_MAX_DRAIN_BYTES: usize = 8_192;

/// Configuration for [`TcpLoopbackConnector`].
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
    /// Conservative local loopback timeouts for local loopback service endpoints.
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

/// Configuration for [`TcpLoopbackListener`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopbackListenerConfig {
    /// Per-read socket timeout in milliseconds while receiving a request.
    pub read_timeout_ms: u64,
    /// Per-write socket timeout in milliseconds while sending a response or event stream.
    pub write_timeout_ms: u64,
    /// Maximum idle wait between keep-alive requests on one connection in milliseconds.
    pub idle_timeout_ms: u64,
    /// Hard cumulative deadline per request in milliseconds (Slowloris protection).
    pub request_deadline_ms: u64,
    /// Hard wall-clock lifetime for one TCP connection across keep-alive turns in milliseconds.
    pub connection_lifetime_ms: u64,
    /// Maximum simultaneous accepted connections (`1..=MAX_LOOPBACK_CONCURRENT_CONNECTIONS`).
    pub max_concurrent_connections: usize,
    /// Bounded non-blocking accept poll sleep interval in milliseconds (`1..=100`).
    pub accept_poll_ms: u64,
}

impl Default for LoopbackListenerConfig {
    fn default() -> Self {
        Self::conservative()
    }
}

impl LoopbackListenerConfig {
    /// Conservative local loopback listener limits protecting against Slowloris and thread DoS.
    #[inline]
    #[must_use]
    pub const fn conservative() -> Self {
        Self {
            read_timeout_ms: 2_000,
            write_timeout_ms: 2_000,
            idle_timeout_ms: 15_000,
            request_deadline_ms: 10_000,
            connection_lifetime_ms: 60_000,
            max_concurrent_connections: 16,
            accept_poll_ms: 10,
        }
    }

    #[inline]
    const fn clamped_concurrency(self) -> usize {
        if self.max_concurrent_connections == 0 {
            1
        } else if self.max_concurrent_connections > MAX_LOOPBACK_CONCURRENT_CONNECTIONS {
            MAX_LOOPBACK_CONCURRENT_CONNECTIONS
        } else {
            self.max_concurrent_connections
        }
    }

    #[inline]
    const fn clamped_accept_poll_ms(self) -> u64 {
        if self.accept_poll_ms == 0 {
            1
        } else if self.accept_poll_ms > 100 {
            100
        } else {
            self.accept_poll_ms
        }
    }
}

/// Physical loopback TCP stream that guarantees clean socket teardown on drop.
#[derive(Debug)]
pub struct TcpLoopbackStream {
    stream: TcpStream,
    graceful_write_closed: bool,
}

impl TcpLoopbackStream {
    /// Sets the per-read socket timeout.
    ///
    /// # Errors
    /// Propagates OS socket option errors.
    pub fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        self.stream.set_read_timeout(timeout)
    }

    /// Sets the per-write socket timeout.
    ///
    /// # Errors
    /// Propagates OS socket option errors.
    pub fn set_write_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        self.stream.set_write_timeout(timeout)
    }

    /// Sets `TCP_NODELAY` on the underlying loopback socket.
    ///
    /// # Errors
    /// Propagates OS socket option errors.
    pub fn set_nodelay(&self, nodelay: bool) -> io::Result<()> {
        self.stream.set_nodelay(nodelay)
    }

    /// Performs a bounded non-blocking write (without stalling the accept loop), sends TCP `FIN`
    /// via `Shutdown::Write`, and drains immediately-buffered unread peer bytes in non-blocking
    /// mode so small-buffer clients receive the full response without Winsock `TCP RST` truncation.
    pub fn try_write_nonblocking_and_close(mut self, bytes: &[u8]) {
        if self.stream.set_nonblocking(true).is_ok() {
            let mut offset = 0usize;
            while offset < bytes.len() {
                match self.stream.write(&bytes[offset..]) {
                    Ok(0) => break,
                    Ok(n) => offset += n,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
            let _ = self.stream.flush();
            let _ = self.stream.shutdown(Shutdown::Write);
            let mut drain_buf = [0u8; 512];
            let mut drained = 0usize;
            while drained < NONBLOCKING_CLOSE_MAX_DRAIN_BYTES {
                match self.stream.read(&mut drain_buf) {
                    Ok(0) => {
                        self.graceful_write_closed = true;
                        break;
                    }
                    Ok(n) => drained += n,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                        self.graceful_write_closed = true;
                        break;
                    }
                    Err(_) => break,
                }
            }
        }
        if !self.graceful_write_closed {
            self.shutdown_both();
        }
    }

    /// Flushes outbound bytes, sends TCP `FIN` via `Shutdown::Write`, and drains unread peer
    /// bytes up to `max_drain_bytes` / `max_wait_ms` so peers reading in small chunks receive
    /// the complete response before close without triggering Winsock `TCP RST`.
    fn graceful_close_write_and_drain(&mut self, max_drain_bytes: usize, max_wait_ms: u64) {
        let _ = self.stream.flush();
        let _ = self.stream.shutdown(Shutdown::Write);
        let Some(deadline) = Instant::now().checked_add(Duration::from_millis(max_wait_ms.max(1)))
        else {
            self.shutdown_both();
            return;
        };
        let mut drain_buf = [0u8; 512];
        let mut drained = 0usize;
        let mut peer_eof = false;
        while drained < max_drain_bytes {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let remaining = deadline.saturating_duration_since(now);
            let slice = remaining
                .min(Duration::from_millis(5))
                .max(Duration::from_millis(1));
            if self.stream.set_read_timeout(Some(slice)).is_err() {
                break;
            }
            match self.stream.read(&mut drain_buf) {
                Ok(0) => {
                    peer_eof = true;
                    break;
                }
                Ok(n) => drained += n,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                    ) =>
                {
                    if Instant::now() >= deadline {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        if peer_eof {
            self.graceful_write_closed = true;
        } else {
            self.shutdown_both();
        }
    }

    /// Explicitly shuts down both halves of the TCP socket.
    pub fn shutdown_both(&self) {
        let _ = self.stream.shutdown(Shutdown::Both);
    }
}

impl Read for TcpLoopbackStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.stream.read(buf)
    }
}

impl Write for TcpLoopbackStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.stream.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}

impl Drop for TcpLoopbackStream {
    fn drop(&mut self) {
        if !self.graceful_write_closed {
            let _ = self.stream.shutdown(Shutdown::Both);
        }
    }
}

/// Monotonic stopwatch encapsulating `std::time::Instant` for deadline and latency telemetry.
#[derive(Debug, Clone, Copy)]
pub struct MonotonicStopwatch {
    start: Instant,
    deadline: Instant,
    last_mark: Option<Instant>,
}

impl MonotonicStopwatch {
    /// Starts a stopwatch with a cumulative deadline of `deadline_ms` milliseconds.
    ///
    /// # Errors
    /// Returns [`NetError::DeadlineExceeded`] if `deadline_ms` exceeds [`MAX_STOPWATCH_DEADLINE_MS`]
    /// or adding `deadline_ms` to `Instant::now()` would overflow the OS monotonic clock
    /// representation (fail-closed, never panics).
    pub fn start_with_deadline_ms(deadline_ms: u64) -> Result<Self, NetError> {
        let start = Instant::now();
        let deadline = checked_deadline_from(start, deadline_ms)?;
        Ok(Self {
            start,
            deadline,
            last_mark: None,
        })
    }

    /// Returns `true` when the cumulative deadline has elapsed.
    #[inline]
    #[must_use]
    pub fn is_expired(&self) -> bool {
        Instant::now() >= self.deadline
    }

    /// Returns total elapsed milliseconds since start (saturating at `u32::MAX`).
    #[inline]
    #[must_use]
    pub fn elapsed_ms(&self) -> u32 {
        Instant::now()
            .saturating_duration_since(self.start)
            .as_millis()
            .min(u128::from(u32::MAX)) as u32
    }

    /// Records a stream-chunk arrival tick, returning `(elapsed_since_start_ms, delta_since_prev_mark_ms)`.
    pub fn mark_tick_ms(&mut self) -> (u32, Option<u64>) {
        let now = Instant::now();
        let total = now
            .saturating_duration_since(self.start)
            .as_millis()
            .min(u128::from(u32::MAX)) as u32;
        let delta = self.last_mark.map(|prev| {
            now.saturating_duration_since(prev)
                .as_millis()
                .min(u128::from(u64::MAX)) as u64
        });
        self.last_mark = Some(now);
        (total, delta)
    }
}

/// [`Read`] adapter clamping every socket read against both `per_read_timeout` and a cumulative
/// [`MonotonicStopwatch`] deadline.
pub struct LoopbackDeadlineReader<'a> {
    stream: &'a mut TcpLoopbackStream,
    deadline: Instant,
    per_read_timeout: Duration,
}

impl<'a> LoopbackDeadlineReader<'a> {
    /// Wraps `stream` with cumulative `stopwatch` deadline and `read_timeout_ms` per-read timeout.
    pub fn new(
        stream: &'a mut TcpLoopbackStream,
        stopwatch: MonotonicStopwatch,
        read_timeout_ms: u64,
    ) -> Self {
        Self {
            stream,
            deadline: stopwatch.deadline,
            per_read_timeout: Duration::from_millis(read_timeout_ms.max(1)),
        }
    }
}

impl Read for LoopbackDeadlineReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let read_start = Instant::now();
        loop {
            let now = Instant::now();
            if now >= self.deadline {
                return Err(io::Error::other("turn deadline exceeded"));
            }
            let remaining = self.deadline.saturating_duration_since(now);
            let clamped_by_deadline = remaining < self.per_read_timeout;
            let effective = remaining
                .min(self.per_read_timeout)
                .max(Duration::from_millis(1));
            self.stream.set_read_timeout(Some(effective))?;
            match self.stream.read(buf) {
                Ok(n) => return Ok(n),
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                    ) =>
                {
                    let after = Instant::now();
                    if after >= self.deadline {
                        return Err(io::Error::other("turn deadline exceeded"));
                    }
                    // Coarse OS socket timers (`SO_RCVTIMEO`) can wake slightly before the
                    // monotonic deadline when clamped by `remaining < per_read_timeout`; keep
                    // waiting until either bytes arrive, the deadline expires, or a full
                    // `per_read_timeout` elapses.
                    if clamped_by_deadline
                        && after.saturating_duration_since(read_start) < self.per_read_timeout
                    {
                        continue;
                    }
                    return Err(err);
                }
                Err(err) => return Err(err),
            }
        }
    }
}

/// Cloneable shutdown handle for cleanly stopping a [`TcpLoopbackListener`] and waking idle
/// keep-alive worker connections without hanging.
#[derive(Debug, Clone)]
pub struct LoopbackShutdownHandle {
    accept_stop: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
}

impl LoopbackShutdownHandle {
    /// Signals immediate shutdown across the listener, idle connections, and active streams.
    pub fn request_shutdown(&self) {
        self.accept_stop.store(true, Ordering::Release);
        self.shutdown.store(true, Ordering::Release);
    }

    /// Stops accepting new connections and wakes idle keep-alive connections while permitting
    /// already-authorized in-flight responses and finite streaming responses to finish within
    /// their configured write and connection deadlines.
    pub fn request_drain_shutdown(&self) {
        self.accept_stop.store(true, Ordering::Release);
    }

    /// Returns `true` once shutdown or drain-shutdown has been requested.
    #[inline]
    #[must_use]
    pub fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Acquire) || self.accept_stop.load(Ordering::Acquire)
    }
}

#[derive(Debug)]
struct ConnectionSlotPool {
    active: AtomicUsize,
    max: usize,
}

impl ConnectionSlotPool {
    fn new(max: usize) -> Self {
        Self {
            active: AtomicUsize::new(0),
            max,
        }
    }

    fn try_acquire(self: &Arc<Self>) -> Option<LoopbackConnectionPermit> {
        let mut current = self.active.load(Ordering::Acquire);
        while current < self.max {
            match self.active.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(LoopbackConnectionPermit {
                        pool: Arc::clone(self),
                    });
                }
                Err(observed) => current = observed,
            }
        }
        None
    }

    fn active_count(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }
}

/// RAII concurrency slot acquired before spawning a connection worker thread.
///
/// Releasing or dropping this permit deterministically decrements the listener's active slot count.
#[derive(Debug)]
pub struct LoopbackConnectionPermit {
    pool: Arc<ConnectionSlotPool>,
}

impl Drop for LoopbackConnectionPermit {
    fn drop(&mut self) {
        self.pool.active.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Accepted loopback TCP connection holding its RAII concurrency permit and monotonic wall-clock
/// budgets (idle timeout, per-request Slowloris deadline, and overall connection lifetime).
#[derive(Debug)]
pub struct LoopbackAcceptedConnection {
    stream: TcpLoopbackStream,
    _permit: LoopbackConnectionPermit,
    config: LoopbackListenerConfig,
    conn_deadline: Instant,
    idle_deadline: Instant,
    request_deadline: Instant,
    received_any_byte: bool,
    has_written: bool,
    streaming_mode: bool,
    accept_stop: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
}

impl LoopbackAcceptedConnection {
    /// Prepares the connection for the next keep-alive request cycle.
    ///
    /// Returns `Ok(false)` when shutdown has been requested or the connection lifetime expired.
    ///
    /// # Errors
    /// Returns [`NetError::DeadlineExceeded`] if configured millisecond bounds overflow the OS clock.
    pub fn begin_request(&mut self) -> Result<bool, NetError> {
        if self.shutdown.load(Ordering::Acquire) || self.accept_stop.load(Ordering::Acquire) {
            return Ok(false);
        }
        let now = Instant::now();
        if now >= self.conn_deadline {
            return Ok(false);
        }
        let idle = checked_deadline_from(now, self.config.idle_timeout_ms)?;
        let req = checked_deadline_from(now, self.config.request_deadline_ms)?;
        self.idle_deadline = idle.min(self.conn_deadline);
        self.request_deadline = req.min(self.conn_deadline);
        self.received_any_byte = false;
        self.streaming_mode = false;
        Ok(true)
    }

    /// Switches outbound writes to streaming mode bounded by `write_timeout_ms`, overall
    /// connection lifetime, and shutdown signals.
    pub fn enter_streaming_mode(&mut self) {
        self.streaming_mode = true;
    }

    /// Explicitly shuts down both halves of the underlying loopback socket.
    pub fn shutdown_both(&self) {
        self.stream.shutdown_both();
    }
}

impl Read for LoopbackAcceptedConnection {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let per_read = Duration::from_millis(self.config.read_timeout_ms.max(1));
        let poll_slice = Duration::from_millis(IDLE_SHUTDOWN_POLL_SLICE_MS);
        loop {
            let now = Instant::now();
            if !self.received_any_byte {
                if self.shutdown.load(Ordering::Acquire) || self.accept_stop.load(Ordering::Acquire)
                {
                    return Ok(0);
                }
                if now >= self.idle_deadline {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "loopback idle timeout exceeded",
                    ));
                }
                let remaining = self.idle_deadline.saturating_duration_since(now);
                let effective = remaining
                    .min(per_read)
                    .min(poll_slice)
                    .max(Duration::from_millis(1));
                self.stream.set_read_timeout(Some(effective))?;
                match self.stream.read(buf) {
                    Ok(0) => return Ok(0),
                    Ok(n) => {
                        self.received_any_byte = true;
                        let req_now = Instant::now();
                        if let Ok(req_dl) =
                            checked_deadline_from(req_now, self.config.request_deadline_ms)
                        {
                            self.request_deadline = req_dl.min(self.conn_deadline);
                        }
                        return Ok(n);
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err)
                        if matches!(
                            err.kind(),
                            io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                        ) =>
                    {
                        if self.shutdown.load(Ordering::Acquire)
                            || self.accept_stop.load(Ordering::Acquire)
                        {
                            return Ok(0);
                        }
                        if Instant::now() >= self.idle_deadline {
                            return Err(io::Error::new(
                                io::ErrorKind::TimedOut,
                                "loopback idle timeout exceeded",
                            ));
                        }
                        continue;
                    }
                    Err(err) => return Err(err),
                }
            }

            if now >= self.request_deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "loopback request deadline exceeded",
                ));
            }
            let remaining = self.request_deadline.saturating_duration_since(now);
            let effective = remaining.min(per_read).max(Duration::from_millis(1));
            self.stream.set_read_timeout(Some(effective))?;
            match self.stream.read(buf) {
                Ok(n) => return Ok(n),
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                    ) =>
                {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "loopback read timeout exceeded",
                    ));
                }
                Err(err) => return Err(err),
            }
        }
    }
}

impl Write for LoopbackAcceptedConnection {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let per_write = Duration::from_millis(self.config.write_timeout_ms.max(1));
        let deadline = if self.streaming_mode {
            self.conn_deadline
        } else {
            self.request_deadline
        };
        loop {
            if self.streaming_mode && self.shutdown.load(Ordering::Acquire) {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "loopback listener shutting down",
                ));
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "loopback write deadline exceeded",
                ));
            }
            let remaining = deadline.saturating_duration_since(now);
            let effective = remaining.min(per_write).max(Duration::from_millis(1));
            self.stream.set_write_timeout(Some(effective))?;
            match self.stream.write(buf) {
                Ok(n) => {
                    if n > 0 {
                        self.has_written = true;
                    }
                    return Ok(n);
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                    ) =>
                {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "loopback write timeout exceeded",
                    ));
                }
                Err(err) => return Err(err),
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        loop {
            match self.stream.flush() {
                Ok(()) => return Ok(()),
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        }
    }
}

impl Drop for LoopbackAcceptedConnection {
    fn drop(&mut self) {
        if self.has_written && !self.stream.graceful_write_closed {
            self.stream.graceful_close_write_and_drain(
                GRACEFUL_CLOSE_MAX_DRAIN_BYTES,
                GRACEFUL_CLOSE_DRAIN_WINDOW_MS,
            );
        }
    }
}

/// Outcome returned by one non-blocking bounded poll step of [`TcpLoopbackListener::accept_next`].
#[derive(Debug)]
pub enum LoopbackAcceptEvent {
    /// Accepted numeric-loopback connection carrying a pre-acquired RAII concurrency permit.
    Accepted(LoopbackAcceptedConnection),
    /// No pending peer connection arrived during this poll interval.
    Idle,
    /// Concurrency ceiling reached; caller must NOT spawn a worker thread for this stream.
    Saturated(TcpLoopbackStream),
    /// Shutdown has been requested; accept loop should exit and join active workers.
    Shutdown,
}

/// Zero-dependency strict numeric-loopback TCP listener (`127.0.0.0/8` / `[::1]` only).
///
/// Uses standard `TcpListener::bind` without address-reuse overrides (preventing Windows port
/// hijacking), resolves OS-assigned ephemeral `:0` ports into a validated non-zero
/// [`LoopbackEndpoint`], enforces pre-spawn RAII concurrency limits, and wakes cleanly on shutdown.
#[derive(Debug)]
pub struct TcpLoopbackListener {
    listener: TcpListener,
    local_endpoint: LoopbackEndpoint,
    config: LoopbackListenerConfig,
    slots: Arc<ConnectionSlotPool>,
    accept_stop: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
}

impl TcpLoopbackListener {
    /// Binds strictly to the numeric loopback address in `spec` with bounded timeouts and
    /// concurrency limits from `config`.
    ///
    /// # Errors
    /// Returns [`NetError::InvalidEndpoint`] if OS resolution yields a non-loopback or zero port,
    /// [`NetError::DeadlineExceeded`] if timeout config overflows the monotonic clock, or
    /// [`NetError::Io`] on OS bind/socket failure.
    pub fn bind(spec: LoopbackBindSpec, config: LoopbackListenerConfig) -> Result<Self, NetError> {
        let now = Instant::now();
        let _ = checked_deadline_from(now, config.read_timeout_ms)?;
        let _ = checked_deadline_from(now, config.write_timeout_ms)?;
        let _ = checked_deadline_from(now, config.idle_timeout_ms)?;
        let _ = checked_deadline_from(now, config.request_deadline_ms)?;
        let _ = checked_deadline_from(now, config.connection_lifetime_ms)?;

        let bind_addr = host_port_to_socket_addr(spec.host(), spec.port());
        let listener = TcpListener::bind(bind_addr).map_err(|e| NetError::Io(e.kind()))?;
        let bound_addr = listener.local_addr().map_err(|e| NetError::Io(e.kind()))?;
        let local_endpoint = socket_addr_to_loopback_endpoint(bound_addr)?;
        listener
            .set_nonblocking(true)
            .map_err(|e| NetError::Io(e.kind()))?;

        let max_conn = config.clamped_concurrency();
        Ok(Self {
            listener,
            local_endpoint,
            config,
            slots: Arc::new(ConnectionSlotPool::new(max_conn)),
            accept_stop: Arc::new(AtomicBool::new(false)),
            shutdown: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Returns the resolved non-zero numeric [`LoopbackEndpoint`] bound by this listener.
    #[inline]
    #[must_use]
    pub const fn local_endpoint(&self) -> LoopbackEndpoint {
        self.local_endpoint
    }

    /// Returns a cloneable [`LoopbackShutdownHandle`] that stops this listener and wakes idle
    /// accepted connections cleanly.
    #[must_use]
    pub fn shutdown_handle(&self) -> LoopbackShutdownHandle {
        LoopbackShutdownHandle {
            accept_stop: Arc::clone(&self.accept_stop),
            shutdown: Arc::clone(&self.shutdown),
        }
    }

    /// Requests immediate clean shutdown of this listener and its accepted connections.
    pub fn request_shutdown(&self) {
        self.accept_stop.store(true, Ordering::Release);
        self.shutdown.store(true, Ordering::Release);
    }

    /// Stops accepting new connections and wakes idle connections while allowing in-flight
    /// authorized responses to complete within configured deadlines.
    pub fn request_drain_shutdown(&self) {
        self.accept_stop.store(true, Ordering::Release);
    }

    /// Returns `true` when shutdown or drain-shutdown has been requested.
    #[inline]
    #[must_use]
    pub fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Acquire) || self.accept_stop.load(Ordering::Acquire)
    }

    /// Returns the current number of active accepted connections holding RAII permits.
    #[inline]
    #[must_use]
    pub fn active_connections(&self) -> usize {
        self.slots.active_count()
    }

    /// Returns the effective concurrency ceiling for this listener.
    #[inline]
    #[must_use]
    pub const fn max_concurrent_connections(&self) -> usize {
        self.config.clamped_concurrency()
    }

    /// Polls once for an incoming numeric-loopback connection without hanging past shutdown.
    ///
    /// Acquires a [`LoopbackConnectionPermit`] strictly BEFORE returning
    /// [`LoopbackAcceptEvent::Accepted`]; when saturated, returns
    /// [`LoopbackAcceptEvent::Saturated`] so callers reject immediately without spawning a thread.
    ///
    /// # Errors
    /// Returns [`NetError::Io`] on non-transient OS accept failure or [`NetError::DeadlineExceeded`]
    /// on clock overflow.
    pub fn accept_next(&self) -> Result<LoopbackAcceptEvent, NetError> {
        if self.is_shutdown() {
            return Ok(LoopbackAcceptEvent::Shutdown);
        }
        match self.listener.accept() {
            Ok((stream, peer_addr)) => {
                if !peer_addr.ip().is_loopback() {
                    let _ = stream.shutdown(Shutdown::Both);
                    return Ok(LoopbackAcceptEvent::Idle);
                }
                // Never ignore set_nonblocking(false) failure (inherited non-blocking
                // sockets on Win/macOS would otherwise busy-spin); discard the single socket
                // cleanly if peer already reset before options apply.
                if stream.set_nonblocking(false).is_err() {
                    let _ = stream.shutdown(Shutdown::Both);
                    return Ok(LoopbackAcceptEvent::Idle);
                }
                let _ = stream.set_nodelay(true);
                let wrapped = TcpLoopbackStream {
                    stream,
                    graceful_write_closed: false,
                };
                let Some(permit) = self.slots.try_acquire() else {
                    return Ok(LoopbackAcceptEvent::Saturated(wrapped));
                };
                let read_to = Some(Duration::from_millis(self.config.read_timeout_ms.max(1)));
                let write_to = Some(Duration::from_millis(self.config.write_timeout_ms.max(1)));
                if wrapped.set_read_timeout(read_to).is_err()
                    || wrapped.set_write_timeout(write_to).is_err()
                {
                    return Ok(LoopbackAcceptEvent::Idle);
                }
                let now = Instant::now();
                let conn_deadline = checked_deadline_from(now, self.config.connection_lifetime_ms)?;
                let idle_deadline =
                    checked_deadline_from(now, self.config.idle_timeout_ms)?.min(conn_deadline);
                let request_deadline =
                    checked_deadline_from(now, self.config.request_deadline_ms)?.min(conn_deadline);
                Ok(LoopbackAcceptEvent::Accepted(LoopbackAcceptedConnection {
                    stream: wrapped,
                    _permit: permit,
                    config: self.config,
                    conn_deadline,
                    idle_deadline,
                    request_deadline,
                    received_any_byte: false,
                    has_written: false,
                    streaming_mode: false,
                    accept_stop: Arc::clone(&self.accept_stop),
                    shutdown: Arc::clone(&self.shutdown),
                }))
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(self.config.clamped_accept_poll_ms()));
                if self.is_shutdown() {
                    Ok(LoopbackAcceptEvent::Shutdown)
                } else {
                    Ok(LoopbackAcceptEvent::Idle)
                }
            }
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::Interrupted
                        | io::ErrorKind::ConnectionAborted
                        | io::ErrorKind::ConnectionReset
                ) =>
            {
                Ok(LoopbackAcceptEvent::Idle)
            }
            Err(err) => Err(NetError::Io(err.kind())),
        }
    }
}

/// Physical loopback TCP connector enforcing [`LoopbackEndpoint`], [`LoopbackTransportConfig`],
/// and move-only `Lv.1` Clearance-minted permits ([`EgressPermit`], [`LoopbackPrimaryPermit`],
/// or [`LoopbackCleanupPermit`]).
///
/// 1. Unguarded `connect()` does not exist (`E0599`):
///
/// ```compile_fail,E0599
/// use liminika_platform_net::{LoopbackEndpoint, LoopbackTransportConfig, TcpLoopbackConnector};
///
/// let conn = TcpLoopbackConnector::new(LoopbackTransportConfig::conservative());
/// let ep = LoopbackEndpoint::ipv4_loopback(8080).unwrap();
/// let _ = conn.connect(ep);
/// ```
///
/// 2. [`LoopbackPrimaryPermit`] cannot be passed to [`Self::connect_with_permit`] (`E0308`):
///
/// ```compile_fail,E0308
/// use liminika_codec::LoopbackPrimaryPermit;
/// use liminika_platform_net::{LoopbackEndpoint, LoopbackTransportConfig, TcpLoopbackConnector};
///
/// fn reject_cross_zone(ep: LoopbackEndpoint, permit: LoopbackPrimaryPermit) {
///     let conn = TcpLoopbackConnector::new(LoopbackTransportConfig::conservative());
///     let _ = conn.connect_with_permit(ep, permit);
/// }
/// ```
///
/// 3. Consuming the same [`EgressPermit`] twice fails at compile time (`E0382`):
///
/// ```compile_fail,E0382
/// use liminika_codec::EgressPermit;
/// use liminika_platform_net::{LoopbackEndpoint, LoopbackTransportConfig, TcpLoopbackConnector};
///
/// fn reject_double_egress(ep: LoopbackEndpoint, permit: EgressPermit) {
///     let conn = TcpLoopbackConnector::new(LoopbackTransportConfig::conservative());
///     let _ = conn.connect_with_permit(ep, permit);
///     let _ = conn.connect_with_permit(ep, permit);
/// }
/// ```
///
/// 4. Consuming the same [`LoopbackPrimaryPermit`] twice fails at compile time (`E0382`):
///
/// ```compile_fail,E0382
/// use liminika_codec::LoopbackPrimaryPermit;
/// use liminika_platform_net::{LoopbackEndpoint, LoopbackTransportConfig, TcpLoopbackConnector};
///
/// fn reject_double_primary(ep: LoopbackEndpoint, permit: LoopbackPrimaryPermit) {
///     let conn = TcpLoopbackConnector::new(LoopbackTransportConfig::conservative());
///     let _ = conn.connect_confined_primary(ep, permit);
///     let _ = conn.connect_confined_primary(ep, permit);
/// }
/// ```
///
/// 5. Consuming the same [`LoopbackCleanupPermit`] twice fails at compile time (`E0382`):
///
/// ```compile_fail,E0382
/// use liminika_codec::LoopbackCleanupPermit;
/// use liminika_platform_net::{LoopbackEndpoint, LoopbackTransportConfig, TcpLoopbackConnector};
///
/// fn reject_double_cleanup(ep: LoopbackEndpoint, permit: LoopbackCleanupPermit) {
///     let conn = TcpLoopbackConnector::new(LoopbackTransportConfig::conservative());
///     let _ = conn.connect_confined_cleanup(ep, permit);
///     let _ = conn.connect_confined_cleanup(ep, permit);
/// }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TcpLoopbackConnector {
    config: LoopbackTransportConfig,
}

impl TcpLoopbackConnector {
    /// Constructs a loopback TCP connector with explicit timeout and deadline limits.
    #[inline]
    #[must_use]
    pub const fn new(config: LoopbackTransportConfig) -> Self {
        Self { config }
    }

    /// Returns the configured [`LoopbackTransportConfig`].
    #[inline]
    #[must_use]
    pub const fn config(self) -> LoopbackTransportConfig {
        self.config
    }

    fn connect_inner_within(
        &self,
        endpoint: LoopbackEndpoint,
        deadline_override_ms: Option<u64>,
    ) -> Result<TcpLoopbackStream, NetError> {
        let effective_deadline_ms = match deadline_override_ms {
            Some(0) => return Err(NetError::DeadlineExceeded),
            Some(rem) => rem.min(self.config.turn_deadline_ms),
            None => self.config.turn_deadline_ms,
        };
        if effective_deadline_ms == 0 {
            return Err(NetError::DeadlineExceeded);
        }
        let addr = endpoint_to_socket_addr(endpoint);
        let connect_to = Duration::from_millis(
            self.config
                .connect_timeout_ms
                .min(effective_deadline_ms)
                .max(1),
        );
        let stream = TcpStream::connect_timeout(&addr, connect_to)
            .map_err(|e| NetError::ConnectFailed(e.kind()))?;
        let io_to = Some(Duration::from_millis(
            self.config
                .read_timeout_ms
                .min(effective_deadline_ms)
                .max(1),
        ));
        stream
            .set_read_timeout(io_to)
            .map_err(|e| NetError::Io(e.kind()))?;
        stream
            .set_write_timeout(io_to)
            .map_err(|e| NetError::Io(e.kind()))?;
        let _ = stream.set_nodelay(true);
        Ok(TcpLoopbackStream {
            stream,
            graceful_write_closed: false,
        })
    }

    /// Opens one configured loopback TCP connection by consuming a Clearance-minted
    /// [`EgressPermit`] by value, clamping connect and I/O timeouts to `config.turn_deadline_ms`.
    ///
    /// # Errors
    /// Returns [`NetError::EgressDenied`] if the permit carries a zero `topology_crc32`,
    /// [`NetError::DeadlineExceeded`] if `turn_deadline_ms == 0`, or socket errors on connect
    /// failure.
    pub fn connect_with_permit(
        &self,
        endpoint: LoopbackEndpoint,
        permit: EgressPermit,
    ) -> Result<TcpLoopbackStream, NetError> {
        self.connect_with_permit_within(endpoint, permit, None)
    }

    /// Opens one configured loopback TCP connection by consuming an [`EgressPermit`] by value
    /// while clamping connect and socket I/O timeouts to `remaining_deadline_ms` (failing closed
    /// immediately with [`NetError::DeadlineExceeded`] on `Some(0)`).
    ///
    /// # Errors
    /// Returns [`NetError::EgressDenied`] if the permit carries a zero `topology_crc32`,
    /// [`NetError::DeadlineExceeded`] on `Some(0)` or zero configured deadline, or socket errors
    /// on connect failure.
    pub fn connect_with_permit_within(
        &self,
        endpoint: LoopbackEndpoint,
        permit: EgressPermit,
        remaining_deadline_ms: Option<u64>,
    ) -> Result<TcpLoopbackStream, NetError> {
        if permit.topology_crc32() == 0 {
            return Err(NetError::EgressDenied);
        }
        self.connect_inner_within(endpoint, remaining_deadline_ms)
    }

    /// Opens one configured numeric-loopback TCP connection for confined primary requests by
    /// consuming a [`LoopbackPrimaryPermit`] by value, clamping timeouts to `turn_deadline_ms`.
    ///
    /// # Errors
    /// Returns [`NetError::EgressDenied`] if the permit carries a zero `topology_crc32`,
    /// [`NetError::DeadlineExceeded`] if `turn_deadline_ms == 0`, or socket errors on connect
    /// failure.
    pub fn connect_confined_primary(
        &self,
        endpoint: LoopbackEndpoint,
        permit: LoopbackPrimaryPermit,
    ) -> Result<TcpLoopbackStream, NetError> {
        self.connect_confined_primary_within(endpoint, permit, None)
    }

    /// Opens one configured numeric-loopback TCP connection for confined primary requests by
    /// consuming a [`LoopbackPrimaryPermit`] by value while clamping connect and socket I/O
    /// timeouts to `remaining_deadline_ms` (failing closed immediately on `Some(0)`).
    ///
    /// # Errors
    /// Returns [`NetError::EgressDenied`] if the permit carries a zero `topology_crc32`,
    /// [`NetError::DeadlineExceeded`] on `Some(0)` or zero configured deadline, or socket errors
    /// on connect failure.
    pub fn connect_confined_primary_within(
        &self,
        endpoint: LoopbackEndpoint,
        permit: LoopbackPrimaryPermit,
        remaining_deadline_ms: Option<u64>,
    ) -> Result<TcpLoopbackStream, NetError> {
        if permit.topology_crc32() == 0 {
            return Err(NetError::EgressDenied);
        }
        self.connect_inner_within(endpoint, remaining_deadline_ms)
    }

    /// Opens one configured numeric-loopback TCP connection for post-turn confined local state
    /// cleanup by consuming a [`LoopbackCleanupPermit`] by value.
    ///
    /// Uses an independent bounded `config.turn_deadline_ms` ceiling (never inheriting an
    /// exhausted primary turn deadline) so post-turn local state erasure still runs even when
    /// the primary exchange timed out, while clamping `connect_timeout_ms` to `turn_deadline_ms`.
    ///
    /// # Errors
    /// Returns [`NetError::EgressDenied`] if the permit carries a zero `topology_crc32`,
    /// [`NetError::DeadlineExceeded`] if `turn_deadline_ms == 0`, or socket errors on connect
    /// failure.
    pub fn connect_confined_cleanup(
        &self,
        endpoint: LoopbackEndpoint,
        permit: LoopbackCleanupPermit,
    ) -> Result<TcpLoopbackStream, NetError> {
        if permit.topology_crc32() == 0 {
            return Err(NetError::EgressDenied);
        }
        self.connect_inner_within(endpoint, None)
    }
}

fn checked_deadline_from(start: Instant, deadline_ms: u64) -> Result<Instant, NetError> {
    if deadline_ms > MAX_STOPWATCH_DEADLINE_MS {
        return Err(NetError::DeadlineExceeded);
    }
    let dur = Duration::from_millis(deadline_ms.max(1));
    start.checked_add(dur).ok_or(NetError::DeadlineExceeded)
}

fn host_port_to_socket_addr(host: LoopbackHost, port: u16) -> SocketAddr {
    let ip = match host.ipv4_octets() {
        Some([a, b, c, d]) => IpAddr::V4(Ipv4Addr::new(a, b, c, d)),
        None => IpAddr::V6(Ipv6Addr::LOCALHOST),
    };
    SocketAddr::new(ip, port)
}

fn endpoint_to_socket_addr(endpoint: LoopbackEndpoint) -> SocketAddr {
    host_port_to_socket_addr(endpoint.host(), endpoint.port())
}

fn socket_addr_to_loopback_endpoint(addr: SocketAddr) -> Result<LoopbackEndpoint, NetError> {
    let host = match addr.ip() {
        IpAddr::V4(v4) => LoopbackHost::from_ipv4_octets(v4.octets())?,
        IpAddr::V6(v6) => LoopbackHost::from_ipv6_octets(v6.octets())?,
    };
    LoopbackEndpoint::from_host_and_port(host, addr.port())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn accept_until_event(listener: &TcpLoopbackListener) -> LoopbackAcceptEvent {
        for _ in 0..200 {
            match listener.accept_next().expect("accept_next") {
                LoopbackAcceptEvent::Idle => continue,
                ev => return ev,
            }
        }
        panic!("timed out waiting for loopback accept event");
    }

    #[test]
    fn monotonic_stopwatch_rejects_u64_max_deadline_without_panicking() {
        let ok = MonotonicStopwatch::start_with_deadline_ms(1_000).expect("normal deadline");
        assert!(!ok.is_expired());
        assert_eq!(
            MonotonicStopwatch::start_with_deadline_ms(u64::MAX).unwrap_err(),
            NetError::DeadlineExceeded
        );
    }

    #[test]
    fn tcp_loopback_listener_ephemeral_bind_concurrency_saturation_and_recovery() {
        let cfg = LoopbackListenerConfig {
            max_concurrent_connections: 1,
            accept_poll_ms: 5,
            ..LoopbackListenerConfig::conservative()
        };
        let listener = TcpLoopbackListener::bind(LoopbackBindSpec::ephemeral_ipv4_localhost(), cfg)
            .expect("bind ephemeral 127.0.0.1:0");
        let ep = listener.local_endpoint();
        assert_eq!(ep.host(), LoopbackHost::ipv4_localhost());
        assert_ne!(ep.port(), 0);
        assert_eq!(listener.max_concurrent_connections(), 1);
        assert_eq!(listener.active_connections(), 0);

        let addr = endpoint_to_socket_addr(ep);
        let _c1 = TcpStream::connect(addr).expect("connect c1");
        let accepted1 = match accept_until_event(&listener) {
            LoopbackAcceptEvent::Accepted(conn) => conn,
            other => panic!("expected Accepted, got {other:?}"),
        };
        assert_eq!(listener.active_connections(), 1);

        // Second concurrent connection MUST hit Saturated (no permit, no worker spawn).
        let mut c2 = TcpStream::connect(addr).expect("connect c2");
        let sat = match accept_until_event(&listener) {
            LoopbackAcceptEvent::Saturated(stream) => stream,
            other => panic!("expected Saturated, got {other:?}"),
        };
        assert_eq!(listener.active_connections(), 1);
        sat.try_write_nonblocking_and_close(b"BUSY");
        let mut reply = [0u8; 16];
        let n = c2.read(&mut reply).expect("read saturated reply");
        assert_eq!(&reply[..n], b"BUSY");

        // Dropping accepted1 releases its RAII slot so a third connection is admitted cleanly.
        drop(accepted1);
        assert_eq!(listener.active_connections(), 0);

        let _c3 = TcpStream::connect(addr).expect("connect c3");
        let accepted3 = match accept_until_event(&listener) {
            LoopbackAcceptEvent::Accepted(conn) => conn,
            other => panic!("expected Accepted after recovery, got {other:?}"),
        };
        assert_eq!(listener.active_connections(), 1);
        drop(accepted3);
        assert_eq!(listener.active_connections(), 0);

        listener.request_shutdown();
        assert!(listener.is_shutdown());
        assert!(matches!(
            listener.accept_next().expect("shutdown accept"),
            LoopbackAcceptEvent::Shutdown
        ));
    }

    #[test]
    fn tcp_loopback_listener_enforces_slowloris_deadline_write_timeout_and_idle_shutdown() {
        let cfg = LoopbackListenerConfig {
            read_timeout_ms: 80,
            write_timeout_ms: 100,
            idle_timeout_ms: 2_000,
            request_deadline_ms: 140,
            connection_lifetime_ms: 5_000,
            max_concurrent_connections: 2,
            accept_poll_ms: 5,
        };
        let listener = TcpLoopbackListener::bind(LoopbackBindSpec::ephemeral_ipv4_localhost(), cfg)
            .expect("bind");
        let addr = endpoint_to_socket_addr(listener.local_endpoint());

        // 1. Slowloris: send 1 byte then stall -> read MUST fail with TimedOut past request_deadline_ms.
        let mut slow_client = TcpStream::connect(addr).expect("slow client");
        let mut server_conn = match accept_until_event(&listener) {
            LoopbackAcceptEvent::Accepted(c) => c,
            other => panic!("expected Accepted, got {other:?}"),
        };
        assert!(server_conn.begin_request().expect("begin_request"));
        slow_client.write_all(b"G").expect("send partial byte");
        let mut one = [0u8; 1];
        assert_eq!(server_conn.read(&mut one).expect("read first byte"), 1);
        assert_eq!(one[0], b'G');
        let err = server_conn
            .read(&mut one)
            .expect_err("stalled second read must time out");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        server_conn.shutdown_both();
        drop(server_conn);
        drop(slow_client);

        // 2. Write timeout option works cleanly on TcpLoopbackStream + idle worker wakes on shutdown.
        let _idle_client = TcpStream::connect(addr).expect("idle client");
        let mut idle_conn = match accept_until_event(&listener) {
            LoopbackAcceptEvent::Accepted(c) => c,
            other => panic!("expected Accepted, got {other:?}"),
        };
        idle_conn
            .stream
            .set_write_timeout(Some(Duration::from_millis(120)))
            .expect("set_write_timeout");
        idle_conn.stream.set_nodelay(true).expect("set_nodelay");
        assert!(idle_conn.begin_request().expect("begin idle request"));

        let shutdown_handle = listener.shutdown_handle();
        let waker = thread::spawn(move || {
            thread::sleep(Duration::from_millis(40));
            shutdown_handle.request_shutdown();
        });
        let mut buf = [0u8; 8];
        let n = idle_conn
            .read(&mut buf)
            .expect("idle read must wake cleanly with Ok(0) on shutdown");
        assert_eq!(n, 0);
        waker.join().expect("join waker");
    }

    #[test]
    fn graceful_close_delivers_full_response_to_32b_reader_with_unread_post_body() {
        let cfg = LoopbackListenerConfig {
            max_concurrent_connections: 1,
            accept_poll_ms: 5,
            ..LoopbackListenerConfig::conservative()
        };
        let listener = TcpLoopbackListener::bind(LoopbackBindSpec::ephemeral_ipv4_localhost(), cfg)
            .expect("bind");
        let addr = endpoint_to_socket_addr(listener.local_endpoint());

        let expected_reject = concat!(
            "REJECT-FRAME-401\r\n",
            "Meta-Length: 0\r\n",
            "Close-Mode: immediate\r\n",
            "Boundary-Policy: strict-no-store\r\n",
            "Padding: 0123456789abcdef0123456789abcdef\r\n\r\n",
        );

        // 1. Pre-body rejection on an accepted connection with a 4 KiB unread payload sitting in
        //    the server receive buffer: a strict 32-byte chunked reader must receive every frame
        //    byte cleanly up to EOF without hitting Windows Winsock WSAECONNRESET truncation.
        let mut client = TcpStream::connect(addr).expect("connect client");
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("read timeout");
        let req_hdr = b"FRAME-REQ 0x0001\r\nBody-Bytes: 4096\r\n\r\n";
        let mut req = req_hdr.to_vec();
        req.extend_from_slice(&[b'X'; 4096]);
        client.write_all(&req).expect("write frame + unread body");
        client.flush().expect("flush client");

        let mut accepted = match accept_until_event(&listener) {
            LoopbackAcceptEvent::Accepted(c) => c,
            other => panic!("expected Accepted, got {other:?}"),
        };
        assert!(accepted.begin_request().expect("begin_request"));
        // Read strictly the header prefix (leaving all 4,096 body bytes unread in kernel buffer).
        let mut hdr = vec![0u8; req_hdr.len()];
        accepted.read_exact(&mut hdr).expect("read header prefix");
        accepted
            .write_all(expected_reject.as_bytes())
            .expect("write reject frame");
        accepted.flush().expect("flush reject frame");

        let closer = thread::spawn(move || {
            drop(accepted);
        });

        let mut received = Vec::new();
        let mut chunk = [0u8; 32];
        loop {
            match client.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => received.extend_from_slice(&chunk[..n]),
                Err(err) => panic!(
                    "32-byte reader hit unexpected I/O error before EOF after {} bytes: {err}",
                    received.len()
                ),
            }
        }
        drop(client);
        closer.join().expect("join closer");
        assert_eq!(received, expected_reject.as_bytes());

        // 2. Non-blocking saturation response with an unread client request body also delivers
        //    complete frame bytes cleanly to a 32-byte reader without blocking the accept loop.
        let _holder = TcpStream::connect(addr).expect("connect holder");
        let held = match accept_until_event(&listener) {
            LoopbackAcceptEvent::Accepted(c) => c,
            other => panic!("expected Accepted holder, got {other:?}"),
        };
        let mut sat_client = TcpStream::connect(addr).expect("connect saturated");
        sat_client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("sat read timeout");
        sat_client
            .write_all(b"FRAME-REQ 0x0002\r\nBody-Bytes: 256\r\n\r\n")
            .expect("write sat header");
        sat_client.write_all(&[b'B'; 256]).expect("write sat body");
        sat_client.flush().expect("flush sat");

        let sat_stream = match accept_until_event(&listener) {
            LoopbackAcceptEvent::Saturated(s) => s,
            other => panic!("expected Saturated, got {other:?}"),
        };
        let expected_503 = concat!(
            "SATURATED-FRAME-503\r\n",
            "Boundary-Policy: strict-no-store\r\n",
            "Meta-Length: 0\r\n",
            "Close-Mode: immediate\r\n\r\n",
        );
        sat_stream.try_write_nonblocking_and_close(expected_503.as_bytes());

        let mut sat_received = Vec::new();
        loop {
            match sat_client.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => sat_received.extend_from_slice(&chunk[..n]),
                Err(err) if err.kind() == io::ErrorKind::ConnectionReset => break,
                Err(err) => panic!("unexpected sat read error: {err}"),
            }
        }
        assert_eq!(sat_received, expected_503.as_bytes());

        drop(held);
        listener.request_shutdown();
    }

    #[test]
    fn listener_survives_immediate_client_disconnect_without_aborting_loop() {
        let cfg = LoopbackListenerConfig {
            max_concurrent_connections: 2,
            accept_poll_ms: 5,
            ..LoopbackListenerConfig::conservative()
        };
        let listener = TcpLoopbackListener::bind(LoopbackBindSpec::ephemeral_ipv4_localhost(), cfg)
            .expect("bind");
        let ep = listener.local_endpoint();
        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), ep.port());

        // Connect and immediately drop to trigger quick peer close/RST before follow-up healthy peer.
        let fleeting = TcpStream::connect(addr).expect("connect fleeting");
        drop(fleeting);
        let mut healthy = TcpStream::connect(addr).expect("connect healthy");
        healthy.write_all(b"PING").expect("write healthy");
        healthy.flush().expect("flush healthy");

        let mut saw_ping = false;
        for _ in 0..80 {
            match listener
                .accept_next()
                .expect("accept_next must stay healthy")
            {
                LoopbackAcceptEvent::Accepted(mut conn) => {
                    let mut buf = [0u8; 4];
                    if conn.begin_request().unwrap_or(false) && conn.read_exact(&mut buf).is_ok() {
                        assert_eq!(&buf, b"PING");
                        saw_ping = true;
                        break;
                    }
                }
                LoopbackAcceptEvent::Idle => continue,
                other => panic!("unexpected accept event: {other:?}"),
            }
        }
        assert!(saw_ping);
        listener.request_shutdown();
    }

    #[test]
    fn loopback_deadline_reader_classifies_clamped_deadline_as_other_never_spurious_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let server = thread::spawn(move || {
            if let Ok((_sock, _)) = listener.accept() {
                let _ = done_rx.recv_timeout(Duration::from_secs(2));
            }
        });

        let raw = TcpStream::connect(addr).expect("connect");
        let mut stream = TcpLoopbackStream {
            stream: raw,
            graceful_write_closed: false,
        };
        let stopwatch = MonotonicStopwatch::start_with_deadline_ms(40).expect("stopwatch");
        let mut reader = LoopbackDeadlineReader::new(&mut stream, stopwatch, 1_500);
        let mut buf = [0u8; 8];
        let err = reader
            .read(&mut buf)
            .expect_err("clamped deadline must trigger deadline error");
        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert!(stopwatch.is_expired());
        let _ = done_tx.send(());
        server.join().expect("join server");
    }

    #[test]
    fn connector_rejects_zero_deadline_and_clamps_timeouts_fail_closed() {
        let ep = LoopbackEndpoint::ipv4_loopback(8080).expect("ep");
        let conn = TcpLoopbackConnector::new(LoopbackTransportConfig {
            connect_timeout_ms: 5_000,
            read_timeout_ms: 5_000,
            turn_deadline_ms: 100,
        });
        assert_eq!(
            conn.connect_inner_within(ep, Some(0)).unwrap_err(),
            NetError::DeadlineExceeded
        );
        let zero_cfg = TcpLoopbackConnector::new(LoopbackTransportConfig {
            connect_timeout_ms: 2_000,
            read_timeout_ms: 2_000,
            turn_deadline_ms: 0,
        });
        assert_eq!(
            zero_cfg.connect_inner_within(ep, None).unwrap_err(),
            NetError::DeadlineExceeded
        );

        // Real production paths for NetError::{Io, ConnectFailed} via loopback socket lifecycle.
        let bind_spec =
            LoopbackBindSpec::parse_numeric_loopback_allow_ephemeral("127.0.0.1:0").expect("spec");
        let cfg = LoopbackListenerConfig::conservative();
        let listener = TcpLoopbackListener::bind(bind_spec, cfg).expect("bind ephemeral");
        let bound_ep = listener.local_endpoint();
        let dup_spec = LoopbackBindSpec::parse_numeric_loopback_allow_ephemeral(&format!(
            "127.0.0.1:{}",
            bound_ep.port()
        ))
        .expect("dup spec");
        assert!(matches!(
            TcpLoopbackListener::bind(dup_spec, cfg),
            Err(NetError::Io(_))
        ));
        drop(listener);
        assert!(matches!(
            conn.connect_inner_within(bound_ep, Some(500)),
            Err(NetError::ConnectFailed(_))
        ));
    }
}
