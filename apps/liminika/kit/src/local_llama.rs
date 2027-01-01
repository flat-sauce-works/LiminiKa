// name: apps/liminika/kit/src/local_llama.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generic (`feature = "llm"`, WASM-compatible) and physical loopback (`feature = "llama"`)
//! inference facades strictly gated by authentic caller-supplied `Lv.1` affine
//! [`liminika_runtime::Clearance`] witnesses (`0` synthetic clearance forging, `0 std::net`,
//! `0 std::process`, `0 std::fs`, `0 unsafe`).
//!
//! Generic client construction ([`open_llama_client_with_transport`]) and turn execution
//! ([`execute_public_loopback_turn`], [`execute_confined_loopback_turn`]) accept any
//! [`StreamTransport`]; `open_loopback_llama_client` (`feature = "llama"`) and
//! `probe_verified_loopback_target` (`feature = "serve"`) provide thin `platform/net` loopback
//! TCP convenience wrappers.

#[cfg(feature = "llama")]
use liminika_llama::TcpLoopbackTransport;
#[cfg(feature = "serve")]
use liminika_llama::loopback_target_to_endpoint;
use liminika_llama::{
    ConfinedTurnResult, LlamaSidecarClient, PublicTurnResult, SidecarClientConfig, StreamTransport,
};
use liminika_llm::diagnostics::EventSink;
use liminika_llm::wire::{
    ConfinedOutboundBearerToken, LoopbackConfinedRequest, PublicCompletionRequest,
};
#[cfg(feature = "serve")]
use liminika_llm::wire_error::LoopbackTarget;
#[cfg(any(feature = "serve", feature = "llama"))]
use liminika_platform_net::LoopbackTransportConfig;
use liminika_runtime::{Action, Clearance, JunctionMatchInfo};

use crate::error::KitError;
pub use crate::session::{mint_verified_confined_loopback_permit, mint_verified_egress_permit};

/// Probes reachability of a numeric loopback inference target strictly by consuming an authentic
/// `Lv.1` [`Clearance<Action, JunctionMatchInfo>`] and delegating to
/// [`crate::gateway::probe_verified_loopback_endpoint`] (`feature = "serve"`).
///
/// # Errors
/// Returns [`KitError::Net`] or [`KitError::Llama`] on invalid endpoint, denied clearance, or
/// connection failure.
#[cfg(feature = "serve")]
pub fn probe_verified_loopback_target(
    target: LoopbackTarget,
    clearance: Clearance<Action, JunctionMatchInfo>,
    topology_crc32: u32,
    public_only: bool,
    transport_config: LoopbackTransportConfig,
) -> Result<(), KitError> {
    let endpoint = loopback_target_to_endpoint(target)?;
    crate::gateway::probe_verified_loopback_endpoint(
        endpoint,
        clearance,
        topology_crc32,
        public_only,
        transport_config,
    )
}

/// Constructs a [`LlamaSidecarClient`] over any custom [`StreamTransport`], `client_config`, and
/// optional Move-only [`ConfinedOutboundBearerToken`] (`feature = "llm"`, WASM-compatible).
#[must_use]
pub fn open_llama_client_with_transport<T: StreamTransport>(
    transport: T,
    client_config: SidecarClientConfig,
    auth_token: Option<ConfinedOutboundBearerToken>,
) -> LlamaSidecarClient<T> {
    let client = LlamaSidecarClient::new(transport, client_config);
    match auth_token {
        Some(token) => client.with_auth_token(token),
        None => client,
    }
}

/// Constructs a loopback [`LlamaSidecarClient`] over [`TcpLoopbackTransport`] configured with
/// `transport_config`, `client_config`, and optional Move-only [`ConfinedOutboundBearerToken`]
/// (`feature = "llama"`).
#[cfg(feature = "llama")]
#[must_use]
pub fn open_loopback_llama_client(
    transport_config: LoopbackTransportConfig,
    client_config: SidecarClientConfig,
    auth_token: Option<ConfinedOutboundBearerToken>,
) -> LlamaSidecarClient<TcpLoopbackTransport> {
    open_llama_client_with_transport(
        TcpLoopbackTransport::new(transport_config),
        client_config,
        auth_token,
    )
}

/// Executes a strictly public completion turn over any [`StreamTransport`] after consuming and
/// validating an authentic caller-provided `Lv.1` [`Clearance<Action, JunctionMatchInfo>`]
/// (`public_only = true`, `feature = "llm"`, WASM-compatible).
///
/// Never synthesizes or forges a `Clearance`; internal-memory clearances carrying `SECRET`,
/// `LOCAL_ONLY`, or `NO_EGRESS` are rejected fail-closed before any transport I/O occurs.
///
/// # Errors
/// Returns [`KitError::Net`] (`EgressDenied`) on invalid clearance, or [`KitError::Llama`] on
/// wire/transport error.
pub fn execute_public_loopback_turn<T: StreamTransport, S: EventSink>(
    client: &mut LlamaSidecarClient<T>,
    request: &PublicCompletionRequest,
    clearance: Clearance<Action, JunctionMatchInfo>,
    topology_crc32: u32,
    sink: &mut S,
) -> Result<PublicTurnResult, KitError> {
    let permit = mint_verified_egress_permit(clearance, topology_crc32, true)?;
    Ok(client.run_public_turn(request, permit, sink)?)
}

/// Executes a loopback-only confined completion turn over any [`StreamTransport`] after consuming
/// and validating an authentic caller-provided `Lv.1` [`Clearance<Action, JunctionMatchInfo>`]
/// into a [`liminika_runtime::LoopbackConfinedPermit`], returning the Move-only redacted
/// [`ConfinedTurnResult`] (`feature = "llm"`, WASM-compatible).
///
/// # Errors
/// Returns [`KitError::Net`] (`EgressDenied`) on invalid clearance, or [`KitError::Llama`] on
/// dialect, wire, or transport failure.
pub fn execute_confined_loopback_turn<T: StreamTransport, S: EventSink>(
    client: &mut LlamaSidecarClient<T>,
    request: &LoopbackConfinedRequest,
    clearance: Clearance<Action, JunctionMatchInfo>,
    topology_crc32: u32,
    sink: &mut S,
) -> Result<ConfinedTurnResult, KitError> {
    let permit = mint_verified_confined_loopback_permit(clearance, topology_crc32)?;
    Ok(client.run_confined_turn(request, permit, sink)?)
}
