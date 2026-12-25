// name: platform/net/src/transport.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Physical loopback TCP transport primitives (`std::net` and `std::time::Instant` confined).
//!
//! Connects strictly to verified [`LoopbackEndpoint`] addresses, enforces both per-read socket
//! timeouts and cumulative deadlines (`turn_deadline_ms`), and physically tears down the socket
//! (`Shutdown::Both`) on drop.

use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use liminika_codec::{EgressPermit, LoopbackErasePermit, LoopbackInferencePermit, NetError};

use crate::endpoint::{LoopbackEndpoint, LoopbackHost};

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
    /// Conservative local loopback timeouts for local inference or service servers.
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

/// Physical loopback TCP stream that guarantees `Shutdown::Both` on drop.
#[derive(Debug)]
pub struct TcpLoopbackStream {
    stream: TcpStream,
}

impl TcpLoopbackStream {
    /// Sets the per-read socket timeout.
    ///
    /// # Errors
    /// Propagates OS socket option errors.
    pub fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        self.stream.set_read_timeout(timeout)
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
        let _ = self.stream.shutdown(Shutdown::Both);
    }
}

/// Monotonic stopwatch encapsulating `std::time::Instant` for deadline and latency telemetry.
#[derive(Debug, Clone, Copy)]
pub struct MonotonicStopwatch {
    start: Instant,
    deadline: Instant,
    last_mark: Option<Instant>,
}

/// Upper bound on cumulative turn deadline milliseconds (`u32::MAX` ms, ~49.7 days), matching
/// [`MonotonicStopwatch::elapsed_ms`] saturation and preventing cross-OS `Instant` overflow.
pub const MAX_STOPWATCH_DEADLINE_MS: u64 = u32::MAX as u64;

impl MonotonicStopwatch {
    /// Starts a stopwatch with a cumulative deadline of `deadline_ms` milliseconds.
    ///
    /// # Errors
    /// Returns [`NetError::DeadlineExceeded`] if `deadline_ms` exceeds [`MAX_STOPWATCH_DEADLINE_MS`]
    /// or adding `deadline_ms` to `Instant::now()` would overflow the OS monotonic clock
    /// representation (fail-closed, never panics).
    pub fn start_with_deadline_ms(deadline_ms: u64) -> Result<Self, NetError> {
        if deadline_ms > MAX_STOPWATCH_DEADLINE_MS {
            return Err(NetError::DeadlineExceeded);
        }
        let start = Instant::now();
        let dur = Duration::from_millis(deadline_ms.max(1));
        let deadline = start.checked_add(dur).ok_or(NetError::DeadlineExceeded)?;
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

    /// Records a token-arrival tick, returning `(elapsed_since_start_ms, delta_since_prev_mark_ms)`.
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
        loop {
            let now = Instant::now();
            if now >= self.deadline {
                return Err(io::Error::other("turn deadline exceeded"));
            }
            let remaining = self.deadline.saturating_duration_since(now);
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
                    if Instant::now() >= self.deadline {
                        return Err(io::Error::other("turn deadline exceeded"));
                    }
                    return Err(err);
                }
                Err(err) => return Err(err),
            }
        }
    }
}

/// Physical loopback TCP connector enforcing [`LoopbackEndpoint`], [`LoopbackTransportConfig`],
/// and move-only `Lv.1` Clearance-minted permits ([`EgressPermit`], [`LoopbackInferencePermit`],
/// or [`LoopbackErasePermit`]).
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
/// 2. [`LoopbackInferencePermit`] cannot be passed to [`Self::connect_with_permit`] (`E0308`):
///
/// ```compile_fail,E0308
/// use liminika_codec::LoopbackInferencePermit;
/// use liminika_platform_net::{LoopbackEndpoint, LoopbackTransportConfig, TcpLoopbackConnector};
///
/// fn reject_cross_zone(ep: LoopbackEndpoint, permit: LoopbackInferencePermit) {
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
/// 4. Consuming the same [`LoopbackInferencePermit`] twice fails at compile time (`E0382`):
///
/// ```compile_fail,E0382
/// use liminika_codec::LoopbackInferencePermit;
/// use liminika_platform_net::{LoopbackEndpoint, LoopbackTransportConfig, TcpLoopbackConnector};
///
/// fn reject_double_infer(ep: LoopbackEndpoint, permit: LoopbackInferencePermit) {
///     let conn = TcpLoopbackConnector::new(LoopbackTransportConfig::conservative());
///     let _ = conn.connect_confined_inference(ep, permit);
///     let _ = conn.connect_confined_inference(ep, permit);
/// }
/// ```
///
/// 5. Consuming the same [`LoopbackErasePermit`] twice fails at compile time (`E0382`):
///
/// ```compile_fail,E0382
/// use liminika_codec::LoopbackErasePermit;
/// use liminika_platform_net::{LoopbackEndpoint, LoopbackTransportConfig, TcpLoopbackConnector};
///
/// fn reject_double_erase(ep: LoopbackEndpoint, permit: LoopbackErasePermit) {
///     let conn = TcpLoopbackConnector::new(LoopbackTransportConfig::conservative());
///     let _ = conn.connect_confined_erase(ep, permit);
///     let _ = conn.connect_confined_erase(ep, permit);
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

    fn connect_inner(&self, endpoint: LoopbackEndpoint) -> Result<TcpLoopbackStream, NetError> {
        let addr = endpoint_to_socket_addr(endpoint);
        let connect_to = Duration::from_millis(self.config.connect_timeout_ms.max(1));
        let stream = TcpStream::connect_timeout(&addr, connect_to)
            .map_err(|e| NetError::ConnectFailed(e.kind()))?;
        let io_to = Some(Duration::from_millis(self.config.read_timeout_ms.max(1)));
        stream
            .set_read_timeout(io_to)
            .map_err(|e| NetError::Io(e.kind()))?;
        stream
            .set_write_timeout(io_to)
            .map_err(|e| NetError::Io(e.kind()))?;
        let _ = stream.set_nodelay(true);
        Ok(TcpLoopbackStream { stream })
    }

    /// Opens one configured loopback TCP connection by consuming a Clearance-minted
    /// [`EgressPermit`] by value.
    ///
    /// # Errors
    /// Returns [`NetError::EgressDenied`] if the permit carries a zero `topology_crc32`, or
    /// socket errors on connect failure.
    pub fn connect_with_permit(
        &self,
        endpoint: LoopbackEndpoint,
        permit: EgressPermit,
    ) -> Result<TcpLoopbackStream, NetError> {
        if permit.topology_crc32() == 0 {
            return Err(NetError::EgressDenied);
        }
        self.connect_inner(endpoint)
    }

    /// Opens one configured numeric-loopback TCP connection for confined inference by consuming a
    /// [`LoopbackInferencePermit`] by value.
    ///
    /// # Errors
    /// Returns [`NetError::EgressDenied`] if the permit carries a zero `topology_crc32`, or
    /// socket errors on connect failure.
    pub fn connect_confined_inference(
        &self,
        endpoint: LoopbackEndpoint,
        permit: LoopbackInferencePermit,
    ) -> Result<TcpLoopbackStream, NetError> {
        if permit.topology_crc32() == 0 {
            return Err(NetError::EgressDenied);
        }
        self.connect_inner(endpoint)
    }

    /// Opens one configured numeric-loopback TCP connection for post-turn confined KV slot erase
    /// by consuming a [`LoopbackErasePermit`] by value.
    ///
    /// # Errors
    /// Returns [`NetError::EgressDenied`] if the permit carries a zero `topology_crc32`, or
    /// socket errors on connect failure.
    pub fn connect_confined_erase(
        &self,
        endpoint: LoopbackEndpoint,
        permit: LoopbackErasePermit,
    ) -> Result<TcpLoopbackStream, NetError> {
        if permit.topology_crc32() == 0 {
            return Err(NetError::EgressDenied);
        }
        self.connect_inner(endpoint)
    }
}

fn endpoint_to_socket_addr(endpoint: LoopbackEndpoint) -> SocketAddr {
    let ip = match endpoint.host() {
        LoopbackHost::V4([a, b, c, d]) => IpAddr::V4(Ipv4Addr::new(a, b, c, d)),
        LoopbackHost::V6(octets) => IpAddr::V6(Ipv6Addr::from(octets)),
    };
    SocketAddr::new(ip, endpoint.port())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monotonic_stopwatch_rejects_u64_max_deadline_without_panicking() {
        let ok = MonotonicStopwatch::start_with_deadline_ms(1_000).expect("normal deadline");
        assert!(!ok.is_expired());
        assert_eq!(
            MonotonicStopwatch::start_with_deadline_ms(u64::MAX).unwrap_err(),
            NetError::DeadlineExceeded
        );
    }
}
