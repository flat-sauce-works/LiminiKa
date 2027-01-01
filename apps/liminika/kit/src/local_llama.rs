// name: apps/liminika/kit/src/local_llama.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Local loopback inference strictly gated by authentic caller-supplied `Lv.1` affine
//! [`liminika_runtime::Clearance`] witnesses (`0` synthetic clearance forging, `0 std::net`,
//! `0 std::process`, `0 std::fs`, `0 unsafe`).
//!
//! Generic client construction ([`open_llama_client_with_transport`]) and turn execution
//! ([`execute_public_loopback_turn`], [`execute_confined_loopback_turn`]) accept any
//! [`StreamTransport`]; [`open_loopback_llama_client`] and [`probe_verified_loopback_target`]
//! provide thin `platform/net` loopback TCP convenience wrappers.

use liminika_llama::{
    ConfinedTurnResult, LlamaSidecarClient, PublicTurnResult, SidecarClientConfig, StreamTransport,
    TcpLoopbackTransport, loopback_target_to_endpoint,
};
use liminika_llm::diagnostics::EventSink;
use liminika_llm::wire::{
    ConfinedOutboundBearerToken, LoopbackConfinedRequest, PublicCompletionRequest,
};
use liminika_llm::wire_error::LoopbackTarget;
use liminika_platform_net::{LoopbackTransportConfig, TcpLoopbackConnector};
use liminika_runtime::{
    Action, Clearance, EgressPermit, JunctionMatchInfo, LoopbackConfinedPermit,
};

use crate::error::KitError;

/// Mints a single-use [`EgressPermit`] strictly by consuming an authentic caller-provided `Lv.1`
/// [`Clearance<Action, JunctionMatchInfo>`] (rejecting `SECRET` / `LOCAL_ONLY` / `NO_EGRESS` /
/// zero `topology_crc32` fail-closed).
///
/// # Errors
/// Returns [`KitError::Net`] (`EgressDenied`) when clearance validation fails.
pub fn mint_verified_egress_permit(
    clearance: Clearance<Action, JunctionMatchInfo>,
    topology_crc32: u32,
    public_only: bool,
) -> Result<EgressPermit, KitError> {
    Ok(EgressPermit::from_action_clearance(
        clearance,
        topology_crc32,
        public_only,
    )?)
}

/// Mints a single-use [`LoopbackConfinedPermit`] strictly by consuming an authentic caller-provided
/// `Lv.1` [`Clearance<Action, JunctionMatchInfo>`] (admitting local confined clearances carrying
/// `SECRET`, `LOCAL_ONLY`, `RESTRICT_LOCAL_ONLY`, or `RESTRICT_NO_EGRESS` while rejecting
/// malformed junction info or zero `topology_crc32` fail-closed).
///
/// # Errors
/// Returns [`KitError::Net`] (`EgressDenied`) when clearance validation fails.
pub fn mint_verified_confined_loopback_permit(
    clearance: Clearance<Action, JunctionMatchInfo>,
    topology_crc32: u32,
) -> Result<LoopbackConfinedPermit, KitError> {
    Ok(LoopbackConfinedPermit::from_action_clearance(
        clearance,
        topology_crc32,
    )?)
}

/// Probes reachability of a numeric loopback inference endpoint strictly by consuming an
/// authentic `Lv.1` [`Clearance<Action, JunctionMatchInfo>`] and opening a permit-gated loopback
/// TCP connection via `platform/net`.
///
/// # Errors
/// Returns [`KitError::Net`] or [`KitError::Llama`] on invalid endpoint, denied clearance, or
/// connection failure.
pub fn probe_verified_loopback_target(
    target: LoopbackTarget,
    clearance: Clearance<Action, JunctionMatchInfo>,
    topology_crc32: u32,
    public_only: bool,
    transport_config: LoopbackTransportConfig,
) -> Result<(), KitError> {
    let permit = mint_verified_egress_permit(clearance, topology_crc32, public_only)?;
    let endpoint = loopback_target_to_endpoint(target)?;
    let connector = TcpLoopbackConnector::new(transport_config);
    let stream = connector.connect_with_permit(endpoint, permit)?;
    stream.shutdown_both();
    Ok(())
}

/// Constructs a [`LlamaSidecarClient`] over any custom [`StreamTransport`], `client_config`, and
/// optional Move-only [`ConfinedOutboundBearerToken`].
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
/// `transport_config`, `client_config`, and optional Move-only [`ConfinedOutboundBearerToken`].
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
/// (`public_only = true`).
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
/// into a [`LoopbackConfinedPermit`], returning the Move-only redacted [`ConfinedTurnResult`].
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
