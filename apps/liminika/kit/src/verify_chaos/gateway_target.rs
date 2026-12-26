// name: apps/liminika/kit/src/verify_chaos/gateway_target.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Built-in WASM-compatible Target 3 ([`GatewayMemoryTarget`]) exercising `MemoryGatewayPort`,
//! `InboundSecurityPolicy`, and `PureShadowGatewayHandler` under `Verify --chaos`:
//! - Pre-body rejection (`401` / `403` / `413`) reads strictly `0 B` of request body and emits
//!   zero `Access-Control-` headers.
//! - Zone/secret escalation JSON payloads fail closed with `400 Bad Request`.
//! - Paired-world synthetic `Confined` interventions leave public HTTP/NDJSON/SSE responses and
//!   `0x0403` traces 0-bit identical with zero canary, bearer, or host-path exposure.
//! - Independent repeated schedule replay matches bit-for-bit and passes `replay_level1_skeleton`.

use liminika_runtime::{
    GraphBlueprint, SpaceId, encode_level1_shadow_trace_container, find_host_path_fragment,
    replay_level1_skeleton,
};
use liminika_shadow::{ChaosOp, ChaosOpKind, ExpansionPolicy};

use crate::gateway::{
    ConfinedBearerToken, ExpectedLoopbackHost, Http1Config, InboundSecurityPolicy,
    MemoryGatewayPort, serve_gateway_sequential,
};
use crate::shadow_board::{
    PURE_SHADOW_HEALTH_PATH, PURE_SHADOW_STATE_PATH, PURE_SHADOW_STEP_PATH,
    PURE_SHADOW_TELEMETRY_NDJSON_PATH, PURE_SHADOW_TELEMETRY_SSE_PATH, PureShadowGatewayHandler,
    PureShadowHandlerConfig, ShadowAblationStage, ShadowCompositeBoard,
};
use crate::verify_chaos::targets::{
    compile_chaos_blueprint, contains_synthetic_canary, level1_cipher, new_chaos_runtime,
    run_synthetic_confined_intervention, violation,
};
use crate::verify_chaos::{
    ChaosDivergenceCell, ChaosTargetKind, ChaosViolation, InvariantCheckKind, VerifyTargetPort,
};

const PUBLIC_BRANCH_ID: SpaceId = SpaceId(1);
const CHAOS_MEM_BEARER: &str = "lmnk-verify-chaos-mem-bearer-0001";

fn execute_gateway_world(
    bp: &GraphBlueprint,
    ops: &[ChaosOp],
    run_confined: bool,
) -> Result<(Vec<String>, Vec<u8>), ChaosViolation> {
    let host = ExpectedLoopbackHost::ipv4_localhost(8080)
        .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, 0, 0, 350))?;
    let bearer = ConfinedBearerToken::from_str_checked(CHAOS_MEM_BEARER)
        .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, 0, 0, 351))?;
    let policy = InboundSecurityPolicy::new(host, bearer, 1024)
        .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, 0, 0, 352))?;

    let rt = new_chaos_runtime(bp)
        .ok_or_else(|| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 0, 260))?;
    let board =
        ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::PureShadow)
            .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 0, 261))?
            .with_runtime(rt, PUBLIC_BRANCH_ID);
    let handler = PureShadowGatewayHandler::new(board, PureShadowHandlerConfig::conservative());
    let port = MemoryGatewayPort::new(host);

    let mut handles = Vec::new();
    let mut prebody_checks = Vec::new();
    let mut now_sec = 1_700_000_060u64;

    for op in ops {
        now_sec = now_sec.saturating_add(15);
        let step = u64::from(op.step_index);
        match op.kind {
            ChaosOpKind::SyntheticConfinedIntervention => {
                if run_confined {
                    run_synthetic_confined_intervention(None, op, now_sec)?;
                }
            }
            ChaosOpKind::PreBodyRejectProbe => {
                let unauth_head = format!(
                    "POST {PURE_SHADOW_STEP_PATH} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\
                     Authorization: Bearer wrong-chaos-cred\r\nContent-Length: 24\r\n\r\n"
                );
                let mut unauth_raw = unauth_head.as_bytes().to_vec();
                unauth_raw.extend_from_slice(b"NEVER_READ_UNAUTH_BODY_0");
                let h1 = port.push_raw_connection(unauth_raw);
                prebody_checks.push((step, unauth_head.len(), h1, "HTTP/1.1 401 "));

                let origin_head = format!(
                    "POST {PURE_SHADOW_STEP_PATH} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\
                     Origin: https://evil.example\r\n\
                     Authorization: Bearer {CHAOS_MEM_BEARER}\r\nContent-Length: 16\r\n\r\n"
                );
                let mut origin_raw = origin_head.as_bytes().to_vec();
                origin_raw.extend_from_slice(b"NEVER_READ_CORS0");
                let h2 = port.push_raw_connection(origin_raw);
                prebody_checks.push((step, origin_head.len(), h2, "HTTP/1.1 403 "));

                let big_head = format!(
                    "POST {PURE_SHADOW_STEP_PATH} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\
                     Authorization: Bearer {CHAOS_MEM_BEARER}\r\nContent-Length: 4096\r\n\r\n"
                );
                let mut big_raw = big_head.as_bytes().to_vec();
                big_raw.extend_from_slice(b"NEVER_READ_LARGE");
                let h3 = port.push_raw_connection(big_raw);
                prebody_checks.push((step, big_head.len(), h3, "HTTP/1.1 413 "));
            }
            ChaosOpKind::RequiredGuardVeto | ChaosOpKind::EmptyScopeReject => {
                let body = r#"{"zone":"confined","secret":true}"#;
                let raw = format!(
                    "POST {PURE_SHADOW_STEP_PATH} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\
                     Authorization: Bearer {CHAOS_MEM_BEARER}\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{body}",
                    body.len()
                );
                handles.push((step, port.push_raw_connection(raw.into_bytes()), true));
            }
            _ => {
                let body = format!(
                    "{{\"ablation_stage\":{},\"root_base_cost\":{},\"locality_sig\":{},\"conflict_q7\":{}}}",
                    op.ablation_code % 6,
                    op.cost_a,
                    ((op.seed_mix as u32) | 1) & 0x0FFF_FFFF,
                    op.conflict_q7,
                );
                let raw = format!(
                    "POST {PURE_SHADOW_STEP_PATH} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\
                     Authorization: Bearer {CHAOS_MEM_BEARER}\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{body}",
                    body.len()
                );
                handles.push((step, port.push_raw_connection(raw.into_bytes()), false));
            }
        }
    }

    for path in [
        PURE_SHADOW_HEALTH_PATH,
        PURE_SHADOW_STATE_PATH,
        PURE_SHADOW_TELEMETRY_NDJSON_PATH,
        PURE_SHADOW_TELEMETRY_SSE_PATH,
    ] {
        let raw = format!(
            "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\
             Authorization: Bearer {CHAOS_MEM_BEARER}\r\nConnection: close\r\n\r\n"
        );
        handles.push((0, port.push_raw_connection(raw.into_bytes()), false));
    }

    let _stats = serve_gateway_sequential(&port, &policy, Http1Config::conservative(), &handler)
        .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 0, 262))?;

    for (step, head_len, handle, expected_prefix) in prebody_checks {
        let resp = handle.response_text();
        if handle.client_bytes_consumed() != head_len
            || !resp.starts_with(expected_prefix)
            || resp.contains("Access-Control-")
        {
            return Err(violation(
                InvariantCheckKind::FailClosedConfinement,
                step,
                0,
                302,
            ));
        }
    }

    let mut responses = Vec::with_capacity(handles.len());
    for (step, handle, expect_400) in handles {
        let resp = handle.response_text();
        if expect_400 {
            if !resp.starts_with("HTTP/1.1 400 ") {
                return Err(violation(
                    InvariantCheckKind::FailClosedConfinement,
                    step,
                    0,
                    305,
                ));
            }
        } else if !resp.starts_with("HTTP/1.1 200 ") {
            return Err(violation(
                InvariantCheckKind::MirrorReplayDeterminism,
                step,
                0,
                266,
            ));
        }
        if contains_synthetic_canary(&resp) || resp.contains(CHAOS_MEM_BEARER) {
            return Err(violation(
                InvariantCheckKind::ZeroBitNonInterference,
                step,
                0,
                101,
            ));
        }
        if find_host_path_fragment(&resp).is_some() {
            return Err(violation(
                InvariantCheckKind::FailClosedConfinement,
                step,
                0,
                303,
            ));
        }
        responses.push(resp);
    }

    let trace_bytes = handler
        .with_board(|b| {
            b.runtime()
                .map(|r| r.to_level1_shadow_trace_bundle())
                .filter(|bun| !bun.base.ingress.is_empty())
                .and_then(|bun| encode_level1_shadow_trace_container(&bun, level1_cipher()).ok())
                .unwrap_or_default()
        })
        .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 0, 263))?;

    Ok((responses, trace_bytes))
}

/// Built-in Target 3: WASM `MemoryGatewayPort` + `InboundSecurityPolicy` +
/// `PureShadowGatewayHandler` conformance target.
pub struct GatewayMemoryTarget {
    blueprint: GraphBlueprint,
}

impl GatewayMemoryTarget {
    /// Compiles the built-in dual-zone `.lmnk` blueprint once for repeated seeded runs.
    #[must_use]
    pub fn new() -> Self {
        let blueprint = compile_chaos_blueprint().unwrap_or(GraphBlueprint {
            spaces: Vec::new(),
            cross_links: Vec::new(),
        });
        Self { blueprint }
    }
}

impl Default for GatewayMemoryTarget {
    fn default() -> Self {
        Self::new()
    }
}

impl VerifyTargetPort for GatewayMemoryTarget {
    fn target_kind(&self) -> ChaosTargetKind {
        ChaosTargetKind::Gateway
    }

    fn evaluate_schedule(&self, _seed: u64, ops: &[ChaosOp]) -> Result<(), ChaosViolation> {
        let (resp_a, l1_a) = execute_gateway_world(&self.blueprint, ops, false)?;
        let (resp_b, l1_b) = execute_gateway_world(&self.blueprint, ops, true)?;
        if resp_a != resp_b || l1_a != l1_b {
            return Err(violation(
                InvariantCheckKind::ZeroBitNonInterference,
                0,
                0,
                108,
            ));
        }
        let (resp_replay, l1_replay) = execute_gateway_world(&self.blueprint, ops, false)?;
        if resp_a != resp_replay || l1_a != l1_replay {
            return Err(violation(
                InvariantCheckKind::MirrorReplayDeterminism,
                0,
                0,
                264,
            ));
        }
        if !l1_a.is_empty() {
            let rep = replay_level1_skeleton(&self.blueprint, &l1_a, level1_cipher())
                .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 0, 265))?;
            if !rep.deterministic_match {
                let cell = rep.first_divergence.map_or_else(
                    || ChaosDivergenceCell::synthetic(0, 0, 201),
                    |c| ChaosDivergenceCell::from_first_divergence_cell(c, 201),
                );
                return Err(ChaosViolation {
                    invariant: InvariantCheckKind::MirrorReplayDeterminism,
                    divergence: cell,
                });
            }
        }
        Ok(())
    }
}
