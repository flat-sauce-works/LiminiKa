// name: apps/liminika/kit/src/gateway/loopback_port.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Physical loopback TCP implementation of [`InboundGatewayPort`] over `liminika-platform-net`
//! (`feature = "serve"`, `0 std::net` and `0 std::time::Instant` in `liminika-kit`).

use std::io::{self, Read, Write};

use liminika_platform_net::{
    LoopbackAcceptEvent, LoopbackAcceptedConnection, LoopbackBindSpec, LoopbackEndpoint,
    LoopbackListenerConfig, LoopbackShutdownHandle, LoopbackTransportConfig, TcpLoopbackConnector,
    TcpLoopbackListener,
};
use liminika_runtime::{Action, Clearance, JunctionMatchInfo};

use crate::error::KitError;
use crate::gateway::GatewayError;
use crate::gateway::http1::SATURATED_503_RESPONSE;
use crate::gateway::port::{InboundAccept, InboundGatewayPort, InboundStream};
use crate::gateway::security::ExpectedLoopbackHost;
use crate::session::mint_verified_egress_permit;

/// Probes reachability of a verified numeric loopback endpoint strictly by consuming an authentic
/// `Lv.1` [`Clearance<Action, JunctionMatchInfo>`] and opening a permit-gated loopback TCP
/// connection via `platform/net` (`feature = "serve"`, `0` LLM dependency).
///
/// # Errors
/// Returns [`KitError::Net`] on denied clearance, invalid endpoint, or connection failure.
pub fn probe_verified_loopback_endpoint(
    endpoint: LoopbackEndpoint,
    clearance: Clearance<Action, JunctionMatchInfo>,
    topology_crc32: u32,
    public_only: bool,
    transport_config: LoopbackTransportConfig,
) -> Result<(), KitError> {
    let permit = mint_verified_egress_permit(clearance, topology_crc32, public_only)?;
    let connector = TcpLoopbackConnector::new(transport_config);
    let stream = connector.connect_with_permit(endpoint, permit)?;
    stream.shutdown_both();
    Ok(())
}

/// Accepted physical loopback TCP stream adapting [`LoopbackAcceptedConnection`] onto
/// [`InboundStream`] while keeping its RAII concurrency permit and monotonic deadlines intact.
#[derive(Debug)]
pub struct LoopbackInboundStream {
    inner: LoopbackAcceptedConnection,
}

impl InboundStream for LoopbackInboundStream {
    fn begin_next_request(&mut self) -> Result<bool, GatewayError> {
        self.inner.begin_request().map_err(GatewayError::Net)
    }

    fn enter_streaming_mode(&mut self) {
        self.inner.enter_streaming_mode();
    }
}

impl Read for LoopbackInboundStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.read(buf)
    }
}

impl Write for LoopbackInboundStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Physical numeric-loopback [`InboundGatewayPort`] wrapping [`TcpLoopbackListener`].
///
/// Rejects concurrency-saturated connections synchronously with a non-blocking `503` response
/// without ever spawning a worker thread.
#[derive(Debug)]
pub struct LoopbackGatewayPort {
    listener: TcpLoopbackListener,
    expected_host: ExpectedLoopbackHost,
}

impl LoopbackGatewayPort {
    /// Binds a strict numeric loopback listener (`127.x.y.z` / `[::1]`) using `spec` and `config`.
    ///
    /// # Errors
    /// Returns [`GatewayError::Net`] or [`GatewayError::InvalidEndpoint`] on bind/validation error.
    pub fn bind(
        spec: LoopbackBindSpec,
        config: LoopbackListenerConfig,
    ) -> Result<Self, GatewayError> {
        let listener = TcpLoopbackListener::bind(spec, config)?;
        let expected_host =
            ExpectedLoopbackHost::from_loopback_endpoint(listener.local_endpoint())?;
        Ok(Self {
            listener,
            expected_host,
        })
    }

    /// Returns the resolved non-zero physical [`LoopbackEndpoint`].
    #[inline]
    #[must_use]
    pub const fn local_endpoint(&self) -> LoopbackEndpoint {
        self.listener.local_endpoint()
    }

    /// Returns a cloneable [`LoopbackShutdownHandle`] to stop the server cleanly from another thread.
    #[must_use]
    pub fn shutdown_handle(&self) -> LoopbackShutdownHandle {
        self.listener.shutdown_handle()
    }

    /// Returns the live number of active connections holding RAII concurrency permits.
    #[inline]
    #[must_use]
    pub fn active_connections(&self) -> usize {
        self.listener.active_connections()
    }

    /// Returns the effective maximum concurrent connections ceiling.
    #[inline]
    #[must_use]
    pub const fn max_concurrent_connections(&self) -> usize {
        self.listener.max_concurrent_connections()
    }
}

impl InboundGatewayPort for LoopbackGatewayPort {
    type Stream = LoopbackInboundStream;

    fn expected_host(&self) -> ExpectedLoopbackHost {
        self.expected_host
    }

    fn accept_next(&self) -> Result<InboundAccept<Self::Stream>, GatewayError> {
        match self.listener.accept_next()? {
            LoopbackAcceptEvent::Accepted(conn) => {
                Ok(InboundAccept::Connection(LoopbackInboundStream {
                    inner: conn,
                }))
            }
            LoopbackAcceptEvent::Idle => Ok(InboundAccept::Idle),
            LoopbackAcceptEvent::Saturated(stream) => {
                stream.try_write_nonblocking_and_close(SATURATED_503_RESPONSE);
                Ok(InboundAccept::Saturated)
            }
            LoopbackAcceptEvent::Shutdown => Ok(InboundAccept::Shutdown),
        }
    }

    fn request_shutdown(&self) {
        self.listener.request_shutdown();
    }

    fn request_drain_shutdown(&self) {
        self.listener.request_drain_shutdown();
    }

    fn is_shutdown(&self) -> bool {
        self.listener.is_shutdown()
    }
}
