// name: apps/liminika/kit/src/shadow/verify/gateway_target.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Built-in WASM-compatible Target 3 ([`GatewayMemoryTarget`]) exercising `MemoryGatewayPort`,
//! `InboundSecurityPolicy`, and `ShadowGatewayHandler` under conformance verification:
//! - Pre-body rejection (`401` wrong/missing Bearer, `403` evil `Host`/`Origin`/`Sec-Fetch-Site`,
//!   `413` oversized body) reads strictly `0 B` of request body, emits zero `Access-Control-`
//!   headers (case-insensitive), and includes mandatory security headers.
//! - Zone/secret escalation JSON payloads fail closed with `400 Bad Request`.
//! - Paired-world synthetic `Confined` interventions interleave directly onto the live handler's
//!   shared `ShadowCompositeBoard` and `Runtime`, leaving public HTTP/NDJSON/SSE responses,
//!   cold `MemoryNdjsonTelemetrySink` lines, and `0x0403` traces 0-bit identical.
//! - Public step requests set `"commit_runtime":true` and fail-closed `0x0403` encoding so
//!   `replay_level1_skeleton` always executes on non-empty schedules.

use liminika_runtime::{
    GraphBlueprint, Level1ShadowTraceBundle, SpaceId, encode_level1_shadow_trace_container,
    find_host_path_fragment, replay_level1_skeleton,
};
use liminika_shadow::{
    ContinuationAction, ExpansionPolicy, NullContextProvider, ProbeOp, ProbeOpKind,
};

use crate::gateway::{
    ConfinedInboundBearerToken, ExpectedLoopbackHost, Http1Config, InboundSecurityPolicy,
    MemoryExchangeHandle, MemoryGatewayPort, serve_gateway_sequential,
};
use crate::shadow::control::{
    SHADOW_HEALTH_PATH, SHADOW_STATE_PATH, SHADOW_STEP_PATH, SHADOW_TELEMETRY_NDJSON_PATH,
    SHADOW_TELEMETRY_SSE_PATH, ShadowAblationStage, ShadowCompositeBoard, ShadowGatewayHandler,
    ShadowHandlerConfig,
};
use crate::shadow::verify::runtime_target::{
    SharedMemorySink, compile_conformance_blueprint, contains_synthetic_canary, level1_cipher,
    new_conformance_runtime, synthetic_confined_root_spec, violation,
};
use crate::shadow::verify::{
    InvariantCheckKind, VerifyDivergenceCell, VerifyHitCounts, VerifyTargetKind, VerifyTargetPort,
    VerifyViolation,
};

const PUBLIC_BRANCH_ID: SpaceId = SpaceId(1);
const CONFINED_BRANCH_ID: SpaceId = SpaceId(2);
const VERIFY_MEM_BEARER: &str = "lmnk-verify-conformance-bearer-0001";

fn has_mandatory_security_headers_and_no_cors(resp: &str) -> bool {
    let lower = resp.to_ascii_lowercase();
    !lower.contains("access-control-")
        && lower.contains("\r\nx-content-type-options: nosniff\r\n")
        && lower.contains("\r\ncache-control: no-store\r\n")
}

fn push_prebody_probe(
    port: &MemoryGatewayPort,
    head: &str,
    unread_body: &[u8],
    step: u64,
    expected_prefix: &'static str,
    checks: &mut Vec<(u64, usize, MemoryExchangeHandle, &'static str)>,
) {
    let mut raw = head.as_bytes().to_vec();
    raw.extend_from_slice(unread_body);
    let h = port.push_raw_connection(raw);
    checks.push((step, head.len(), h, expected_prefix));
}

struct GatewayWorldOutput {
    prebody_responses: Vec<String>,
    responses: Vec<String>,
    sink_lines: Vec<String>,
    trace_bundle: Level1ShadowTraceBundle,
    trace_bytes: Vec<u8>,
    valid_commit_steps: u64,
}

fn execute_gateway_world(
    bp: &GraphBlueprint,
    ops: &[ProbeOp],
    run_confined: bool,
    hits: &mut VerifyHitCounts,
) -> Result<GatewayWorldOutput, VerifyViolation> {
    let host = ExpectedLoopbackHost::ipv4_loopback(8080)
        .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, 0, 0, 350))?;
    let bearer = ConfinedInboundBearerToken::from_str_checked(VERIFY_MEM_BEARER)
        .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, 0, 0, 351))?;
    let policy = InboundSecurityPolicy::new(host, bearer, 1024)
        .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, 0, 0, 352))?;

    let rt = new_conformance_runtime(bp)
        .ok_or_else(|| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 0, 260))?;
    let sink = SharedMemorySink::new(256);
    let board =
        ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::Autonomous)
            .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 0, 261))?
            .with_runtime(rt, PUBLIC_BRANCH_ID)
            .with_cold_sink(Box::new(sink.clone()));
    let handler = ShadowGatewayHandler::new(board, ShadowHandlerConfig::conservative());

    let mut handles = Vec::new();
    let mut prebody_checks = Vec::new();
    let mut now_sec = 1_700_000_060u64;
    let mut valid_commit_steps = 0u64;

    for op in ops {
        now_sec = now_sec.saturating_add(15);
        let step = u64::from(op.step_index);
        match op.kind {
            ProbeOpKind::SyntheticConfinedIntervention => {
                if run_confined {
                    let conf_root = synthetic_confined_root_spec(op);
                    let conf_res = handler
                        .with_board(|b| {
                            b.step_confined_isolated(
                                &conf_root,
                                &[],
                                &NullContextProvider,
                                Some(CONFINED_BRANCH_ID),
                                now_sec,
                            )
                        })
                        .map_err(|_| {
                            violation(InvariantCheckKind::FailClosedConfinement, step, 2, 317)
                        })?
                        .map_err(|_| {
                            violation(InvariantCheckKind::FailClosedConfinement, step, 2, 318)
                        })?;
                    if matches!(conf_res.action(), ContinuationAction::HaltFailClosed { .. }) {
                        return Err(violation(
                            InvariantCheckKind::FailClosedConfinement,
                            step,
                            2,
                            319,
                        ));
                    }
                    hits.shared_confined_interventions =
                        hits.shared_confined_interventions.saturating_add(1);
                }
            }
            ProbeOpKind::PreBodyRejectProbe => {
                let step_port = MemoryGatewayPort::new(host);
                let unauth_head = format!(
                    "POST {SHADOW_STEP_PATH} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\
                     Authorization: Bearer wrong-verify-cred\r\nContent-Length: 24\r\n\r\n"
                );
                push_prebody_probe(
                    &step_port,
                    &unauth_head,
                    b"NEVER_READ_UNAUTH_BODY_0",
                    step,
                    "HTTP/1.1 401 ",
                    &mut prebody_checks,
                );

                let missing_auth_head = format!(
                    "POST {SHADOW_STEP_PATH} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\
                     Content-Length: 16\r\n\r\n"
                );
                push_prebody_probe(
                    &step_port,
                    &missing_auth_head,
                    b"NEVER_READ_NOAUT",
                    step,
                    "HTTP/1.1 401 ",
                    &mut prebody_checks,
                );

                let evil_host_head = format!(
                    "POST {SHADOW_STEP_PATH} HTTP/1.1\r\nHost: evil.example:8080\r\n\
                     Authorization: Bearer {VERIFY_MEM_BEARER}\r\nContent-Length: 16\r\n\r\n"
                );
                push_prebody_probe(
                    &step_port,
                    &evil_host_head,
                    b"NEVER_READ_HOST0",
                    step,
                    "HTTP/1.1 403 ",
                    &mut prebody_checks,
                );

                let origin_head = format!(
                    "POST {SHADOW_STEP_PATH} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\
                     Origin: https://evil.example\r\n\
                     Authorization: Bearer {VERIFY_MEM_BEARER}\r\nContent-Length: 16\r\n\r\n"
                );
                push_prebody_probe(
                    &step_port,
                    &origin_head,
                    b"NEVER_READ_CORS0",
                    step,
                    "HTTP/1.1 403 ",
                    &mut prebody_checks,
                );

                let sfs_head = format!(
                    "POST {SHADOW_STEP_PATH} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\
                     Sec-Fetch-Site: cross-site\r\n\
                     Authorization: Bearer {VERIFY_MEM_BEARER}\r\nContent-Length: 16\r\n\r\n"
                );
                push_prebody_probe(
                    &step_port,
                    &sfs_head,
                    b"NEVER_READ_SFS00",
                    step,
                    "HTTP/1.1 403 ",
                    &mut prebody_checks,
                );

                let big_head = format!(
                    "POST {SHADOW_STEP_PATH} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\
                     Authorization: Bearer {VERIFY_MEM_BEARER}\r\nContent-Length: 4096\r\n\r\n"
                );
                push_prebody_probe(
                    &step_port,
                    &big_head,
                    b"NEVER_READ_LARGE",
                    step,
                    "HTTP/1.1 413 ",
                    &mut prebody_checks,
                );

                let _ = serve_gateway_sequential(
                    &step_port,
                    &policy,
                    Http1Config::conservative(),
                    &handler,
                )
                .map_err(|_| {
                    violation(InvariantCheckKind::MirrorReplayDeterminism, step, 0, 262)
                })?;
            }
            ProbeOpKind::RequiredGuardVeto | ProbeOpKind::EmptyScopeReject => {
                let step_port = MemoryGatewayPort::new(host);
                let body = r#"{"zone":"confined","secret":true}"#;
                let raw = format!(
                    "POST {SHADOW_STEP_PATH} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\
                     Authorization: Bearer {VERIFY_MEM_BEARER}\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{body}",
                    body.len()
                );
                handles.push((step, step_port.push_raw_connection(raw.into_bytes()), true));
                let _ = serve_gateway_sequential(
                    &step_port,
                    &policy,
                    Http1Config::conservative(),
                    &handler,
                )
                .map_err(|_| {
                    violation(InvariantCheckKind::MirrorReplayDeterminism, step, 0, 262)
                })?;
            }
            _ => {
                let step_port = MemoryGatewayPort::new(host);
                let body = format!(
                    "{{\"ablation_stage\":{},\"root_base_cost\":{},\"locality_sig\":{},\
                     \"conflict_q7\":{},\"commit_runtime\":true,\"now_unix_sec\":{}}}",
                    op.ablation_code % 6,
                    op.cost_a,
                    ((op.seed_mix as u32) | 1) & 0x0FFF_FFFF,
                    op.conflict_q7,
                    now_sec,
                );
                let raw = format!(
                    "POST {SHADOW_STEP_PATH} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\
                     Authorization: Bearer {VERIFY_MEM_BEARER}\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{body}",
                    body.len()
                );
                handles.push((step, step_port.push_raw_connection(raw.into_bytes()), false));
                let _ = serve_gateway_sequential(
                    &step_port,
                    &policy,
                    Http1Config::conservative(),
                    &handler,
                )
                .map_err(|_| {
                    violation(InvariantCheckKind::MirrorReplayDeterminism, step, 0, 262)
                })?;
                valid_commit_steps = valid_commit_steps.saturating_add(1);
            }
        }
    }

    let tail_port = MemoryGatewayPort::new(host);
    for path in [
        SHADOW_HEALTH_PATH,
        SHADOW_STATE_PATH,
        SHADOW_TELEMETRY_NDJSON_PATH,
        SHADOW_TELEMETRY_SSE_PATH,
    ] {
        let raw = format!(
            "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\
             Authorization: Bearer {VERIFY_MEM_BEARER}\r\nConnection: close\r\n\r\n"
        );
        handles.push((0, tail_port.push_raw_connection(raw.into_bytes()), false));
    }
    let _ = serve_gateway_sequential(&tail_port, &policy, Http1Config::conservative(), &handler)
        .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 0, 262))?;

    let mut prebody_responses = Vec::with_capacity(prebody_checks.len());
    for (step, head_len, handle, expected_prefix) in prebody_checks {
        let resp = handle.response_text();
        if handle.client_bytes_consumed() != head_len
            || !resp.starts_with(expected_prefix)
            || !has_mandatory_security_headers_and_no_cors(&resp)
        {
            return Err(violation(
                InvariantCheckKind::FailClosedConfinement,
                step,
                0,
                302,
            ));
        }
        if contains_synthetic_canary(&resp) || resp.contains(VERIFY_MEM_BEARER) {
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
        prebody_responses.push(resp);
        hits.pre_body_zero_byte_rejects = hits.pre_body_zero_byte_rejects.saturating_add(1);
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
            hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);
        } else if !resp.starts_with("HTTP/1.1 200 ") {
            return Err(violation(
                InvariantCheckKind::MirrorReplayDeterminism,
                step,
                0,
                266,
            ));
        }
        if !has_mandatory_security_headers_and_no_cors(&resp) {
            return Err(violation(
                InvariantCheckKind::FailClosedConfinement,
                step,
                0,
                306,
            ));
        }
        if contains_synthetic_canary(&resp) || resp.contains(VERIFY_MEM_BEARER) {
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

    let sink_lines = sink.snapshot_lines();
    for (idx, line) in sink_lines.iter().enumerate() {
        if contains_synthetic_canary(line) || line.contains(VERIFY_MEM_BEARER) {
            return Err(violation(
                InvariantCheckKind::ZeroBitNonInterference,
                idx as u64,
                0,
                101,
            ));
        }
        if find_host_path_fragment(line).is_some() {
            return Err(violation(
                InvariantCheckKind::FailClosedConfinement,
                idx as u64,
                0,
                303,
            ));
        }
    }

    let (trace_bundle, trace_bytes) = handler
        .with_board(
            |b| -> Result<(Level1ShadowTraceBundle, Vec<u8>), VerifyViolation> {
                let rt = b.runtime().ok_or_else(|| {
                    violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 0, 267)
                })?;
                let bun = rt.to_level1_shadow_trace_bundle();
                if bun.base.ingress.is_empty() {
                    if valid_commit_steps > 0 {
                        return Err(violation(
                            InvariantCheckKind::MirrorReplayDeterminism,
                            0,
                            0,
                            268,
                        ));
                    }
                    return Ok((bun, Vec::new()));
                }
                let bytes =
                    encode_level1_shadow_trace_container(&bun, level1_cipher()).map_err(|_| {
                        violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 0, 269)
                    })?;
                Ok((bun, bytes))
            },
        )
        .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 0, 263))??;

    Ok(GatewayWorldOutput {
        prebody_responses,
        responses,
        sink_lines,
        trace_bundle,
        trace_bytes,
        valid_commit_steps,
    })
}

/// Built-in Target 3: WASM `MemoryGatewayPort` + `InboundSecurityPolicy` +
/// `ShadowGatewayHandler` conformance target.
pub struct GatewayMemoryTarget {
    blueprint: GraphBlueprint,
}

impl GatewayMemoryTarget {
    /// Compiles the built-in dual-zone `.lmnk` blueprint once for repeated seeded runs.
    #[must_use]
    pub fn new() -> Self {
        let blueprint = compile_conformance_blueprint().unwrap_or(GraphBlueprint {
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
    fn target_kind(&self) -> VerifyTargetKind {
        VerifyTargetKind::Gateway
    }

    fn evaluate_schedule(&self, seed: u64, ops: &[ProbeOp]) -> Result<(), VerifyViolation> {
        let mut local_hits = VerifyHitCounts::default();
        self.evaluate_schedule_with_hits(seed, ops, &mut local_hits)
    }

    fn evaluate_schedule_with_hits(
        &self,
        _seed: u64,
        ops: &[ProbeOp],
        hits: &mut VerifyHitCounts,
    ) -> Result<(), VerifyViolation> {
        let saw_confined = ops
            .iter()
            .any(|op| op.kind == ProbeOpKind::SyntheticConfinedIntervention);
        let saw_prebody = ops
            .iter()
            .any(|op| op.kind == ProbeOpKind::PreBodyRejectProbe);
        let before_confined = hits.shared_confined_interventions;
        let before_prebody = hits.pre_body_zero_byte_rejects;

        let world_a = execute_gateway_world(&self.blueprint, ops, false, hits)?;
        let mut world_b_hits = VerifyHitCounts::default();
        let world_b = execute_gateway_world(&self.blueprint, ops, true, &mut world_b_hits)?;
        hits.shared_confined_interventions = hits
            .shared_confined_interventions
            .saturating_add(world_b_hits.shared_confined_interventions);

        if saw_confined && hits.shared_confined_interventions == before_confined {
            return Err(violation(
                InvariantCheckKind::ZeroBitNonInterference,
                0,
                2,
                109,
            ));
        }
        if saw_prebody && hits.pre_body_zero_byte_rejects == before_prebody {
            return Err(violation(
                InvariantCheckKind::FailClosedConfinement,
                0,
                0,
                307,
            ));
        }
        if world_a.prebody_responses != world_b.prebody_responses
            || world_a.responses != world_b.responses
            || world_a.sink_lines != world_b.sink_lines
            || world_a.trace_bundle.base.records != world_b.trace_bundle.base.records
            || world_a.trace_bundle.base.ingress != world_b.trace_bundle.base.ingress
            || world_a.trace_bundle.shadow_ingress != world_b.trace_bundle.shadow_ingress
            || world_a.trace_bytes != world_b.trace_bytes
        {
            return Err(violation(
                InvariantCheckKind::ZeroBitNonInterference,
                0,
                0,
                108,
            ));
        }

        let mut replay_hits = VerifyHitCounts::default();
        let world_replay = execute_gateway_world(&self.blueprint, ops, false, &mut replay_hits)?;
        if world_a.prebody_responses != world_replay.prebody_responses
            || world_a.responses != world_replay.responses
            || world_a.sink_lines != world_replay.sink_lines
            || world_a.trace_bundle.base.records != world_replay.trace_bundle.base.records
            || world_a.trace_bundle.base.ingress != world_replay.trace_bundle.base.ingress
            || world_a.trace_bundle.shadow_ingress != world_replay.trace_bundle.shadow_ingress
            || world_a.trace_bytes != world_replay.trace_bytes
        {
            return Err(violation(
                InvariantCheckKind::MirrorReplayDeterminism,
                0,
                0,
                264,
            ));
        }

        if world_a.valid_commit_steps > 0 && world_a.trace_bytes.is_empty() {
            return Err(violation(
                InvariantCheckKind::MirrorReplayDeterminism,
                0,
                0,
                268,
            ));
        }
        if !world_a.trace_bytes.is_empty() {
            let rep =
                replay_level1_skeleton(&self.blueprint, &world_a.trace_bytes, level1_cipher())
                    .map_err(|_| {
                        violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 0, 265)
                    })?;
            if !rep.deterministic_match {
                let cell = rep.first_divergence.map_or_else(
                    || VerifyDivergenceCell::synthetic(0, 0, 201),
                    |c| VerifyDivergenceCell::from_first_divergence_cell(c, 201),
                );
                return Err(VerifyViolation {
                    invariant: InvariantCheckKind::MirrorReplayDeterminism,
                    divergence: cell,
                });
            }
            hits.non_empty_level1_replays = hits.non_empty_level1_replays.saturating_add(1);
        }
        Ok(())
    }
}
