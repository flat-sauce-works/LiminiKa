// name: apps/liminika/kit/tests/shadow_composite_and_pure_shadow_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! WASM-compatible (`--no-default-features`) composite board, 6-stage colorless ablation,
//! pure NDJSON telemetry sink, paired-world `Confined` 0-bit non-interference (`INV-09`), and
//! non-LLM real loopback TCP (`feature = "serve"`) `PureShadow` HTTP/SSE parity tests.

#[cfg(feature = "serve")]
use std::io::{Read, Write};
#[cfg(feature = "serve")]
use std::net::{Shutdown, TcpStream};
#[cfg(feature = "serve")]
use std::sync::Arc;
#[cfg(feature = "serve")]
use std::thread;
#[cfg(feature = "serve")]
use std::time::Duration;

use liminika_kit::{
    ColdTelemetrySink, CompositeBranchInput, CompositeTurnRequest, ConfinedBearerToken,
    DEFAULT_COMPOSITE_PARTITION_BUDGET, DEFAULT_MEMORY_TELEMETRY_SINK_CAP, ExpectedLoopbackHost,
    Http1Config, InboundSecurityPolicy, KitError, MAX_MEMORY_TELEMETRY_SINK_CAP, MemoryGatewayPort,
    MemoryTelemetrySink, PURE_SHADOW_HEALTH_PATH, PURE_SHADOW_STATE_PATH, PURE_SHADOW_STEP_PATH,
    PURE_SHADOW_TELEMETRY_NDJSON_PATH, PURE_SHADOW_TELEMETRY_SSE_PATH, PureShadowGatewayHandler,
    PureShadowHandlerConfig, ShadowAblationProfile, ShadowAblationStage, ShadowCompositeBoard,
    format_telemetry_event_ndjson, format_telemetry_event_summary, serve_gateway_sequential,
};
#[cfg(feature = "serve")]
use liminika_kit::{
    DEFAULT_PURE_SHADOW_BIND_ADDR, LoopbackGatewayPort, MAX_PURE_SHADOW_CONCURRENT_CONNECTIONS,
    PureShadowServeConfig, serve_gateway_threaded, serve_pure_shadow_loopback,
    validate_loopback_bind_addr,
};
#[cfg(feature = "serve")]
use liminika_platform_net::{LoopbackBindSpec, LoopbackListenerConfig};
use liminika_runtime::{
    DecayUnitSec, NoopStateStore, POLICY_TAG_SECRET, Runtime, ScopeMasks, SpaceId, WallClockSec,
    compile_spec_to_blueprint, default_runtime_bounds, default_runtime_residual,
};
use liminika_shadow::{
    ExpansionPolicy, ExternalScoreSlot, LocalFrameSpec, MountLaneKind, NullContextProvider,
    ObservationSignal, PublicShadowTelemetryEvent, SHADOW_TELEMETRY_EVENT_MAX_BYTES,
    SHADOW_TELEMETRY_RING_CAPACITY, ShadowBridgeError, ShadowSearchError,
    TELEMETRY_FLAG_DENY_PRUNED, TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE, TELEMETRY_FLAG_MEDIATE_FIRED,
    TELEMETRY_FLAG_PARETO_ACTIVE, TELEMETRY_FLAG_PREFIX_REUSED, TELEMETRY_FLAG_RUNTIME_COMMITTED,
    TELEMETRY_FLAG_UNTRUSTED_INGRESS, TelemetryDecisionKind, UndirectedFragment,
};
use liminika_spec::parse_and_validate_lmnk;

const STEP4_BEARER: &str = "lmnk-step4a-pureshadow-token-9021";

const COMPOSITE_TEST_BLUEPRINT: &str = r#"// name: composite_step4a.lmnk
// SPDX-License-Identifier: MIT OR Apache-2.0

lmnk 1.0

space root_public {
    cadence = 1h

    port p0 {
        slot = 0
        role = anchor
        tags = pinned_guard
        restrict = pinned
    }

    port p1 {
        slot = 1
        role = subspace
    }

    lane public_lane {
        ports = p0 | p1
        required = p0
        bypass_ok = true
    }
}
"#;

const DUAL_ZONE_TEST_BLUEPRINT: &str = r#"// name: dual_zone_step4a.lmnk
// SPDX-License-Identifier: MIT OR Apache-2.0

lmnk 1.0

space root_public {
    cadence = 1h

    port p0 {
        slot = 0
        role = anchor
        tags = pinned_guard
        restrict = pinned
    }

    port p1 {
        slot = 1
        role = subspace
    }

    lane public_lane {
        ports = p0 | p1
        required = p0
        bypass_ok = true
    }
}

space confined_branch {
    parents = root_public:p1
    zone = confined
    tags = secret
    cadence = 10m
}
"#;

fn make_dual_zone_runtime() -> (Runtime, SpaceId, SpaceId) {
    let ast = parse_and_validate_lmnk(DUAL_ZONE_TEST_BLUEPRINT).expect("parse dual blueprint");
    let bp = compile_spec_to_blueprint(
        &ast,
        "dual_zone_step4a.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile dual blueprint");
    let rt = Runtime::with_default_lru(
        &bp,
        Box::new(NoopStateStore::new()),
        DecayUnitSec::DISABLED,
        WallClockSec::new(0),
    )
    .expect("dual runtime");
    (rt, SpaceId(0), SpaceId(1))
}

fn make_test_runtime() -> (Runtime, SpaceId) {
    let ast = parse_and_validate_lmnk(COMPOSITE_TEST_BLUEPRINT).expect("parse blueprint");
    let bp = compile_spec_to_blueprint(
        &ast,
        "composite_step4a.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile blueprint");
    let rt = Runtime::new_public_in_memory(&bp).expect("public runtime");
    (rt, SpaceId(0))
}

fn rich_ablation_request(stage: ShadowAblationStage) -> CompositeTurnRequest {
    let mut b0 = CompositeBranchInput::interior(30);
    b0.external_score = ExternalScoreSlot {
        delta_cost: 40,
        confidence_q7: 128,
        signal_tag: 1,
    };
    let mut b1 = CompositeBranchInput::interior(45);
    b1.external_score = ExternalScoreSlot {
        delta_cost: -30,
        confidence_q7: 128,
        signal_tag: 2,
    };
    CompositeTurnRequest {
        ablation: Some(stage),
        locality_sig: 0x0A1B_2C3D,
        root_base_cost: 50,
        root_conflict_q7: 4,
        root_deficit_q7: 0,
        root_pressure_q15: 0,
        root_confidence_q7: 112,
        root_external_score: ExternalScoreSlot::NEUTRAL,
        anchor_fragment: Some(
            UndirectedFragment::parse_bytes(b"stable core anchor lane").expect("anchor"),
        ),
        pull_fragment: Some(
            UndirectedFragment::parse_bytes(b"stable core forbidden_word drift_word")
                .expect("pull"),
        ),
        deny_fragment: Some(UndirectedFragment::parse_bytes(b"forbidden_word").expect("deny")),
        depth1_branches: [Some(b0), Some(b1), None, None],
        depth2_branches: [
            Some(CompositeBranchInput::interior(24)),
            Some(CompositeBranchInput::interior(60)),
            None,
            None,
        ],
        untrusted_ingress: false,
        commit_runtime: false,
        now_unix_sec: 1_500,
    }
}

/// Validates that `line` is a strictly single-line RFC 8259 JSON object containing only
/// fixed-width integers, booleans, and lowercase ASCII enum labels (zero CR/LF/control bytes).
fn assert_strict_single_line_ndjson_object(line: &str) {
    assert!(!line.is_empty());
    assert!(
        !line.bytes().any(|b| b < 0x20 || b == 0x7F),
        "NDJSON line contained control byte: {line:?}"
    );
    assert!(line.starts_with('{') && line.ends_with('}'));
    let inner = &line[1..line.len() - 1];
    let mut pair_count = 0usize;
    for pair in inner.split(',') {
        let (k, v) = pair.split_once(':').expect("key:value pair");
        assert!(k.starts_with('"') && k.ends_with('"') && k.len() >= 3);
        let key_body = &k[1..k.len() - 1];
        assert!(
            key_body
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'),
            "unexpected NDJSON key: {k}"
        );
        if v.starts_with('"') && v.ends_with('"') {
            let val_body = &v[1..v.len() - 1];
            assert!(
                !val_body.is_empty()
                    && val_body
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'),
                "NDJSON string value must be static lowercase ASCII enum label: {v}"
            );
        } else if v == "true" || v == "false" {
            // boolean
        } else {
            let _: i128 = v
                .parse()
                .unwrap_or_else(|_| panic!("NDJSON value must be int/bool/enum, got {v}"));
        }
        pair_count += 1;
    }
    assert!(
        pair_count >= 30,
        "expected full telemetry object, got {pair_count} pairs"
    );
}

#[test]
fn composite_board_six_ablation_stages_and_ndjson_sink_contract() {
    assert_eq!(DEFAULT_COMPOSITE_PARTITION_BUDGET, 512);
    assert_eq!(DEFAULT_MEMORY_TELEMETRY_SINK_CAP, 256);
    assert_eq!(MAX_MEMORY_TELEMETRY_SINK_CAP, 4_096);
    assert!(core::mem::size_of::<PublicShadowTelemetryEvent>() <= SHADOW_TELEMETRY_EVENT_MAX_BYTES);
    assert_eq!(SHADOW_TELEMETRY_RING_CAPACITY, 64);

    // Exhaustive stage code/label round-trips.
    assert_eq!(ShadowAblationStage::ALL.len(), 6);
    for stage in ShadowAblationStage::ALL {
        assert_eq!(ShadowAblationStage::from_code(stage.code()), Some(stage));
        assert_eq!(
            ShadowAblationStage::from_ascii_label(stage.as_ascii_label()),
            Some(stage)
        );
        let prof = ShadowAblationProfile::from_stage(stage);
        assert_eq!(prof.stage, stage);
    }
    assert_eq!(ShadowAblationStage::from_code(6), None);
    assert_eq!(ShadowAblationStage::from_ascii_label("unknown"), None);
    assert_eq!(
        ShadowAblationProfile::default().stage,
        ShadowAblationStage::PureShadow
    );

    // Exercise KitError::Shadow and KitError::ShadowBridge Display + From conversions.
    let err_shadow: KitError = ShadowSearchError::InvalidBudget.into();
    assert!(matches!(
        err_shadow,
        KitError::Shadow(ShadowSearchError::InvalidBudget)
    ));
    assert!(!err_shadow.to_string().is_empty());
    let err_bridge: KitError = ShadowBridgeError::EmptyFrontier.into();
    assert!(matches!(
        err_bridge,
        KitError::ShadowBridge(ShadowBridgeError::EmptyFrontier)
    ));
    assert!(!err_bridge.to_string().is_empty());

    // Invalid policy fails closed cleanly.
    let bad_policy = ExpansionPolicy {
        max_width: 0,
        ..ExpansionPolicy::DEFAULT
    };
    assert!(matches!(
        ShadowCompositeBoard::new(bad_policy, ShadowAblationStage::PureShadow),
        Err(KitError::Shadow(ShadowSearchError::InvalidBudget))
    ));

    // Verify bounded MemoryTelemetrySink FIFO eviction + control-byte rejection.
    let mut small_sink = MemoryTelemetrySink::new(2);
    assert!(small_sink.is_empty());
    assert!(matches!(
        small_sink.emit_ndjson_line("bad\nline"),
        Err(KitError::Io(std::io::ErrorKind::InvalidInput))
    ));
    small_sink.emit_ndjson_line(r#"{"a":1}"#).expect("line 1");
    small_sink.emit_ndjson_line(r#"{"a":2}"#).expect("line 2");
    small_sink.emit_ndjson_line(r#"{"a":3}"#).expect("line 3");
    small_sink.flush().expect("flush");
    assert_eq!(small_sink.len(), 2);
    assert_eq!(small_sink.dropped_lines(), 1);
    assert_eq!(small_sink.flushed_count(), 1);
    assert_eq!(
        small_sink.snapshot_lines(),
        vec![r#"{"a":2}"#.to_string(), r#"{"a":3}"#.to_string()]
    );
    small_sink.clear();
    assert!(small_sink.is_empty());

    // Execute all 6 ablation stages on the same rich input and verify distinct behaviors.
    let (rt, focus_space) = make_test_runtime();
    let mut board =
        ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::PureShadow)
            .expect("board")
            .with_runtime(rt, focus_space)
            .with_cold_sink(Box::new(MemoryTelemetrySink::default()));
    board.set_ablation_stage(ShadowAblationStage::Passthrough);
    assert_eq!(
        board.ablation_profile().stage,
        ShadowAblationStage::Passthrough
    );

    // Stage 1: Passthrough (no mediation, no partition, root only).
    let out_pass = board
        .step_public(
            &rich_ablation_request(ShadowAblationStage::Passthrough),
            &NullContextProvider,
        )
        .expect("passthrough");
    assert_eq!(
        out_pass.event.ablation_code,
        ShadowAblationStage::Passthrough.code()
    );
    assert_eq!(out_pass.event.lanes4_raw, 0);
    assert_eq!(out_pass.event.stable_prefix_digest, 0);
    assert_eq!(out_pass.event.expanded_nodes, 1);
    assert_eq!(out_pass.event.max_depth_reached, 0);
    assert!(!out_pass.event.has_flag(TELEMETRY_FLAG_PARETO_ACTIVE));
    assert!(
        !out_pass
            .event
            .has_flag(TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE)
    );

    // Stage 2: FramePartition (mediation + partition active, root only).
    let out_part = board
        .step_public(
            &rich_ablation_request(ShadowAblationStage::FramePartition),
            &NullContextProvider,
        )
        .expect("frame_partition");
    assert_ne!(out_part.event.lanes4_raw, 0);
    assert!(out_part.event.has_flag(TELEMETRY_FLAG_MEDIATE_FIRED));
    assert!(out_part.event.has_flag(TELEMETRY_FLAG_DENY_PRUNED));
    assert_ne!(out_part.event.stable_prefix_digest, 0);
    assert_eq!(out_part.event.expanded_nodes, 1);
    assert_eq!(out_part.event.max_depth_reached, 0);
    assert!(!out_part.event.has_flag(TELEMETRY_FLAG_PARETO_ACTIVE));

    // Stage 3: SingleStepExpand (depth-1 expansion only, no depth-2, no Pareto).
    let out_s1 = board
        .step_public(
            &rich_ablation_request(ShadowAblationStage::SingleStepExpand),
            &NullContextProvider,
        )
        .expect("single_step_expand");
    assert_eq!(out_s1.event.max_depth_reached, 1);
    assert_eq!(out_s1.event.expanded_nodes, 3);
    assert!(!out_s1.event.has_flag(TELEMETRY_FLAG_PARETO_ACTIVE));
    assert!(out_s1.event.has_flag(TELEMETRY_FLAG_PREFIX_REUSED));

    // Stage 4: FullTreeSearch (depth-2 expansion + Sector + Box-Pareto, external score neutralized).
    let out_tree = board
        .step_public(
            &rich_ablation_request(ShadowAblationStage::FullTreeSearch),
            &NullContextProvider,
        )
        .expect("full_tree_search");
    assert_eq!(out_tree.event.max_depth_reached, 2);
    assert_eq!(out_tree.event.expanded_nodes, 5);
    assert!(out_tree.event.has_flag(TELEMETRY_FLAG_PARETO_ACTIVE));
    assert!(
        !out_tree
            .event
            .has_flag(TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE)
    );
    assert!(
        board
            .public_sector_tree()
            .in_execution_view()
            .active_leaves()
            >= 1
    );
    assert_eq!(board.public_fold_log().len(), 1);
    // Depth-1 branch 0 (base_cost=30) beat branch 1 (base_cost=45) because external score was
    // neutralized; depth-2 child 0 (cost=24) under slot 0 won.
    assert_eq!(out_tree.event.winner_effective_cost, 24);

    // Stage 5: ExternalScoreFusion (external score flips depth-1 winner to slot 1: 45-30=15 < 30+40=70!).
    let mut req_ext = rich_ablation_request(ShadowAblationStage::ExternalScoreFusion);
    // Keep depth2 empty so the flipped depth-1 slot 1 (effective_cost 15, delta -30) is the leaf winner!
    req_ext.depth2_branches = [None; 4];
    let out_ext = board
        .step_public(&req_ext, &NullContextProvider)
        .expect("external_score_fusion");
    assert!(out_ext.event.has_flag(TELEMETRY_FLAG_PARETO_ACTIVE));
    assert!(out_ext.event.has_flag(TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE));
    assert_eq!(out_ext.event.external_score_delta, -30);
    assert_eq!(out_ext.event.winner_effective_cost, 15);
    assert_eq!(
        out_ext.event.decision_kind,
        TelemetryDecisionKind::SpeculativeContinue
    );

    // Stage 0: PureShadow with persistent lane mounts + single-commit Runtime execution.
    board
        .mount_fragment(
            MountLaneKind::Anchor,
            UndirectedFragment::parse_bytes(b"persistent anchor").expect("anchor"),
        )
        .expect("mount");
    let mut req_pure = rich_ablation_request(ShadowAblationStage::PureShadow);
    req_pure.commit_runtime = true;
    req_pure.untrusted_ingress = true;
    let out_pure = board
        .step_public(&req_pure, &NullContextProvider)
        .expect("pure_shadow");
    assert!(out_pure.runtime_committed);
    assert!(out_pure.event.has_flag(TELEMETRY_FLAG_RUNTIME_COMMITTED));
    assert!(out_pure.event.has_flag(TELEMETRY_FLAG_UNTRUSTED_INGRESS));
    board.clear_mounted_lanes();
    assert_eq!(board.state_snapshot().mounted_counts, [0, 0, 0]);

    // Verify all 6 recorded events format to valid 1-line NDJSON and clean human summaries.
    assert_eq!(board.telemetry_ring().len(), 6);
    for idx in 0..6 {
        let ev = board.telemetry_ring().get_ordered(idx).expect("event");
        let ndjson = format_telemetry_event_ndjson(&ev);
        assert_strict_single_line_ndjson_object(&ndjson);
        let summary = format_telemetry_event_summary(&ev);
        assert!(!summary.contains('\n') && !summary.contains('\r'));
        assert!(summary.contains(&format!("step={idx} ")));
    }
    assert!(board.take_cold_sink().is_some());
}

fn build_pure_shadow_policy(port_num: u16) -> InboundSecurityPolicy {
    let host = ExpectedLoopbackHost::ipv4_localhost(port_num).expect("host");
    let token = ConfinedBearerToken::from_str_checked(STEP4_BEARER).expect("token");
    InboundSecurityPolicy::new(host, token, 16 * 1024).expect("policy")
}

fn http_get_req(path: &str, host_hdr: &str, close: bool) -> Vec<u8> {
    let conn = if close { "Connection: close\r\n" } else { "" };
    format!(
        "GET {path} HTTP/1.1\r\nHost: {host_hdr}\r\nAuthorization: Bearer {STEP4_BEARER}\r\n{conn}\r\n"
    )
    .into_bytes()
}

fn http_post_step_req(host_hdr: &str, body: &str, close: bool) -> Vec<u8> {
    let conn = if close { "Connection: close\r\n" } else { "" };
    format!(
        concat!(
            "POST {p} HTTP/1.1\r\nHost: {h}\r\nAuthorization: Bearer {t}\r\n",
            "Content-Length: {len}\r\n{conn}\r\n{b}"
        ),
        p = PURE_SHADOW_STEP_PATH,
        h = host_hdr,
        t = STEP4_BEARER,
        len = body.len(),
        conn = conn,
        b = body,
    )
    .into_bytes()
}

fn run_paired_world_sequence(interleave_confined: bool) -> (Vec<String>, String, String, String) {
    let (rt, public_space, confined_space) = make_dual_zone_runtime();
    let board =
        ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::PureShadow)
            .expect("board")
            .with_runtime(rt, public_space);
    let handler = PureShadowGatewayHandler::new(board, PureShadowHandlerConfig::default());

    let host_hdr = "127.0.0.1:19191";
    let policy = build_pure_shadow_policy(19_191);
    let port = MemoryGatewayPort::new(policy.expected_host());

    let step1_body = concat!(
        r#"{"ablation_stage":"full_tree_search","root_base_cost":40,"#,
        r#""anchor_fragment":"alpha beta","pull_fragment":"alpha gamma","deny_fragment":"delta","#,
        r#""branch_costs":[20,35],"depth2_costs":[14,28]}"#
    );
    let step2_body = concat!(
        r#"{"ablation_stage":"external_score_fusion","root_base_cost":40,"#,
        r#""anchor_fragment":"alpha beta","pull_fragment":"alpha gamma","deny_fragment":"delta","#,
        r#""branch_costs":[20,35],"branch_external_deltas":[30,-25],"commit_runtime":true}"#
    );

    let h1 = port.push_raw_connection(http_post_step_req(host_hdr, step1_body, true));
    let _ = serve_gateway_sequential(&port, &policy, Http1Config::default(), &handler).expect("w1");

    if interleave_confined {
        handler
            .with_board(|b| {
                let secret_root = LocalFrameSpec {
                    scope_masks: ScopeMasks {
                        focal: 0b0001,
                        read: 0b0001,
                        write: 0,
                    },
                    signal: ObservationSignal {
                        policy_tag: POLICY_TAG_SECRET,
                        conflict_q7: 60,
                        ..ObservationSignal::interior(0xDEAD_BEEF, 120)
                    },
                    base_cost: 999,
                    is_required_guard: false,
                    is_vetoed: false,
                    is_masked: false,
                    weak_evidence: false,
                };
                let secret_child = LocalFrameSpec {
                    base_cost: 777,
                    ..secret_root
                };
                let plan = b
                    .step_confined_isolated(
                        &secret_root,
                        &[secret_child],
                        &NullContextProvider,
                        Some(confined_space),
                        2_000,
                    )
                    .expect("confined turn");
                assert_eq!(format!("{plan:?}"), "ConfinedContinuationPlan([REDACTED])");
            })
            .expect("with_board");
    }

    let port2 = MemoryGatewayPort::new(policy.expected_host());
    let h2 = port2.push_raw_connection(http_post_step_req(host_hdr, step2_body, true));
    let h_state = port2.push_raw_connection(http_get_req(PURE_SHADOW_STATE_PATH, host_hdr, true));
    let h_ndjson = port2.push_raw_connection(http_get_req(
        PURE_SHADOW_TELEMETRY_NDJSON_PATH,
        host_hdr,
        true,
    ));
    let h_sse = port2.push_raw_connection(http_get_req(
        PURE_SHADOW_TELEMETRY_SSE_PATH,
        host_hdr,
        false,
    ));
    let _ =
        serve_gateway_sequential(&port2, &policy, Http1Config::default(), &handler).expect("w2");

    (
        vec![h1.response_text(), h2.response_text()],
        h_state.response_text(),
        h_ndjson.response_text(),
        h_sse.response_text(),
    )
}

#[test]
fn composite_board_confined_paired_world_zero_bit_non_interference() {
    let world_a = run_paired_world_sequence(false);
    let world_b = run_paired_world_sequence(true);
    assert_eq!(
        world_a, world_b,
        "INV-09 violation: confined turn leaked into public HTTP/NDJSON/SSE"
    );
}

#[test]
fn pure_shadow_handler_memory_gateway_wasm_security_and_untrusted_isolation() {
    let board =
        ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::PureShadow)
            .expect("board");
    let handler = PureShadowGatewayHandler::new(board, PureShadowHandlerConfig::default());
    let policy = build_pure_shadow_policy(19_200);
    let host_hdr = "127.0.0.1:19200";
    let port = MemoryGatewayPort::new(policy.expected_host());

    // 1. Pre-body security rejections (Origin 403, Auth 401 -> strictly 0 body bytes read).
    let bad_origin_body = r#"{"root_base_cost":10}"#;
    let bad_origin_raw = format!(
        concat!(
            "POST {p} HTTP/1.1\r\nHost: {h}\r\nOrigin: https://evil.example\r\n",
            "Authorization: Bearer {t}\r\nContent-Length: {len}\r\n\r\n{b}"
        ),
        p = PURE_SHADOW_STEP_PATH,
        h = host_hdr,
        t = STEP4_BEARER,
        len = bad_origin_body.len(),
        b = bad_origin_body,
    );
    let h_origin = port.push_raw_connection(bad_origin_raw.clone().into_bytes());

    let bad_auth_raw = format!(
        concat!(
            "POST {p} HTTP/1.1\r\nHost: {h}\r\nAuthorization: Bearer wrong-token\r\n",
            "Content-Length: {len}\r\n\r\n{b}"
        ),
        p = PURE_SHADOW_STEP_PATH,
        h = host_hdr,
        len = bad_origin_body.len(),
        b = bad_origin_body,
    );
    let h_auth = port.push_raw_connection(bad_auth_raw.into_bytes());

    // 2. Forbidden Confined escalation / unknown keys / malformed JSON -> 400 + Connection: close,
    //    with zero secret or payload echo.
    let escalation_payloads = [
        r#"{"zone":"confined","root_base_cost":10}"#,
        r#"{"policy_tag":1,"root_base_cost":10}"#,
        r#"{"constraint_handle":42,"root_base_cost":10}"#,
        r#"{"root_base_cost":10,"root_base_cost":20}"#,
        r#"{"root_base_cost":10.5}"#,
        r#"{"anchor_fragment":"\u202e"}"#,
        r#"{"root_base_cost":10} trailing"#,
        "not-json-at-all",
    ];
    let mut esc_handles = Vec::new();
    for payload in escalation_payloads {
        esc_handles.push(port.push_raw_connection(http_post_step_req(host_hdr, payload, false)));
    }

    // 3. Hard Deny contradiction -> 422 Unprocessable Entity + Connection: close.
    let unsat_body = r#"{"pull_fragment":"blocked","deny_fragment":"blocked"}"#;
    let h_unsat = port.push_raw_connection(http_post_step_req(host_hdr, unsat_body, false));

    // 4. Wrong method (405) and unknown path (404, zero path echo).
    let h_405 = port.push_raw_connection(http_get_req(PURE_SHADOW_STEP_PATH, host_hdr, false));
    let h_404 = port.push_raw_connection(http_get_req(
        "/v1/nonexistent-secret-path-8831",
        host_hdr,
        false,
    ));

    // 5. Valid authenticated health probe and step -> 200 OK with untrusted_ingress:true and
    //    strictly 1-line NDJSON.
    let h_health = port.push_raw_connection(http_get_req(PURE_SHADOW_HEALTH_PATH, host_hdr, true));
    let valid_body = concat!(
        r#"{"ablation_stage":"pure_shadow","root_base_cost":25,"#,
        r#""anchor_fragment":"clean alpha","pull_fragment":"clean alpha"}"#
    );
    let h_ok = port.push_raw_connection(http_post_step_req(host_hdr, valid_body, true));

    let stats =
        serve_gateway_sequential(&port, &policy, Http1Config::default(), &handler).expect("serve");
    assert_eq!(stats.rejections_emitted, 2);

    assert!(
        h_origin
            .response_text()
            .starts_with("HTTP/1.1 403 Forbidden\r\n")
    );
    assert_eq!(
        h_origin.client_bytes_consumed(),
        bad_origin_raw.len() - bad_origin_body.len()
    );
    assert!(
        h_auth
            .response_text()
            .starts_with("HTTP/1.1 401 Unauthorized\r\n")
    );

    for handle in esc_handles {
        let resp = handle.response_text();
        assert!(
            resp.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "expected 400, got: {resp}"
        );
        assert!(resp.contains("Connection: close\r\n"));
        assert!(resp.contains(r#"{"error":"invalid_request"}"#));
        assert!(!resp.contains("confined"));
        assert!(!resp.contains(STEP4_BEARER));
    }

    let unsat_resp = h_unsat.response_text();
    assert!(unsat_resp.starts_with("HTTP/1.1 422 Unprocessable Entity\r\n"));
    assert!(unsat_resp.contains("Connection: close\r\n"));
    assert!(unsat_resp.contains(r#"{"error":"mediation_unsatisfiable"}"#));
    assert!(!unsat_resp.contains("blocked"));

    assert!(
        h_405
            .response_text()
            .starts_with("HTTP/1.1 405 Method Not Allowed\r\n")
    );
    let resp_404 = h_404.response_text();
    assert!(resp_404.starts_with("HTTP/1.1 404 Not Found\r\n"));
    assert!(!resp_404.contains("nonexistent-secret-path-8831"));

    let health_resp = h_health.response_text();
    assert!(health_resp.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(health_resp.contains(r#""mode":"pure_shadow""#));

    let ok_resp = h_ok.response_text();
    assert!(ok_resp.starts_with("HTTP/1.1 200 OK\r\n"));
    let (_, ok_body) = ok_resp.split_once("\r\n\r\n").expect("split headers/body");
    assert_strict_single_line_ndjson_object(ok_body);
    assert!(ok_body.contains(r#""untrusted_ingress":true"#));
    assert!(!ok_body.contains("clean alpha"));
}

#[cfg(feature = "serve")]
fn send_tcp_and_read_all(port_num: u16, raw: &[u8]) -> String {
    let mut stream =
        TcpStream::connect(("127.0.0.1", port_num)).expect("connect loopback pure_shadow");
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .expect("set_read_timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(3)))
        .expect("set_write_timeout");
    stream.write_all(raw).expect("write request");
    stream.flush().expect("flush request");
    let _ = stream.shutdown(Shutdown::Write);
    let mut buf = Vec::with_capacity(4_096);
    let mut chunk = [0u8; 4_096];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    String::from_utf8(buf).expect("utf8 response")
}

#[cfg(feature = "serve")]
fn build_shared_pureshadow_keepalive(host_hdr: &str) -> Vec<u8> {
    let step1 = concat!(
        r#"{"ablation_stage":"frame_partition","root_base_cost":32,"#,
        r#""anchor_fragment":"alpha beta","pull_fragment":"alpha blocked","deny_fragment":"blocked"}"#
    );
    let step2 = concat!(
        r#"{"ablation_stage":"external_score_fusion","root_base_cost":40,"#,
        r#""branch_costs":[25,40],"branch_external_deltas":[20,-25],"depth2_costs":[12,30]}"#
    );
    format!(
        concat!(
            "GET {health} HTTP/1.1\r\nHost: {h}\r\nAuthorization: Bearer {t}\r\nSec-Fetch-Site: none\r\n\r\n",
            "POST {step} HTTP/1.1\r\nHost: {h}\r\nAuthorization: Bearer {t}\r\nContent-Length: {l1}\r\n\r\n{b1}",
            "POST {step} HTTP/1.1\r\nHost: {h}\r\nAuthorization: Bearer {t}\r\nContent-Length: {l2}\r\n\r\n{b2}",
            "GET {state} HTTP/1.1\r\nHost: {h}\r\nAuthorization: Bearer {t}\r\nConnection: close\r\n\r\n",
        ),
        health = PURE_SHADOW_HEALTH_PATH,
        step = PURE_SHADOW_STEP_PATH,
        state = PURE_SHADOW_STATE_PATH,
        h = host_hdr,
        t = STEP4_BEARER,
        l1 = step1.len(),
        b1 = step1,
        l2 = step2.len(),
        b2 = step2,
    )
    .into_bytes()
}

#[cfg(feature = "serve")]
#[test]
fn pure_shadow_real_loopback_tcp_parity_sse_and_clean_shutdown_e2e() {
    let cfg = LoopbackListenerConfig {
        max_concurrent_connections: 2,
        idle_timeout_ms: 1_500,
        read_timeout_ms: 1_500,
        request_deadline_ms: 1_500,
        write_timeout_ms: 1_500,
        connection_lifetime_ms: 10_000,
        accept_poll_ms: 10,
    };
    let tcp_port = LoopbackGatewayPort::bind(LoopbackBindSpec::ephemeral_ipv4_localhost(), cfg)
        .expect("bind 127.0.0.1:0");
    let bound_port = tcp_port.local_endpoint().port();
    let host_hdr = format!("127.0.0.1:{bound_port}");
    let policy = Arc::new(build_pure_shadow_policy(bound_port));

    let ka_bytes = build_shared_pureshadow_keepalive(&host_hdr);
    let ndjson_req = http_get_req(PURE_SHADOW_TELEMETRY_NDJSON_PATH, &host_hdr, true);
    let sse_req = http_get_req(PURE_SHADOW_TELEMETRY_SSE_PATH, &host_hdr, false);
    let bad_zone_req = http_post_step_req(&host_hdr, r#"{"zone":"confined"}"#, false);

    // 1. Run exact sequence on MemoryGatewayPort (WASM reference).
    let mem_board =
        ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::PureShadow)
            .expect("mem board");
    let mem_handler = PureShadowGatewayHandler::new(mem_board, PureShadowHandlerConfig::default());
    let mem_port = MemoryGatewayPort::new(policy.expected_host());
    let mem_ka = mem_port.push_raw_connection(ka_bytes.clone());
    let mem_ndjson = mem_port.push_raw_connection(ndjson_req.clone());
    let mem_sse = mem_port.push_raw_connection(sse_req.clone());
    let mem_bad = mem_port.push_raw_connection(bad_zone_req.clone());
    let mem_stats =
        serve_gateway_sequential(&mem_port, &policy, Http1Config::default(), &mem_handler)
            .expect("mem serve");
    assert_eq!(mem_stats.accepted_connections, 4);

    // 2. Run identical sequence over real OS Loopback TCP (0 LLM deps).
    let tcp_board =
        ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::PureShadow)
            .expect("tcp board");
    let tcp_handler = Arc::new(PureShadowGatewayHandler::new(
        tcp_board,
        PureShadowHandlerConfig::default(),
    ));
    let shutdown = tcp_port.shutdown_handle();
    let srv_policy = Arc::clone(&policy);
    let srv_handler = Arc::clone(&tcp_handler);
    let server = thread::spawn(move || {
        serve_gateway_threaded(&tcp_port, srv_policy, Http1Config::default(), srv_handler)
    });

    let tcp_ka_resp = send_tcp_and_read_all(bound_port, &ka_bytes);
    let tcp_ndjson_resp = send_tcp_and_read_all(bound_port, &ndjson_req);
    let tcp_sse_resp = send_tcp_and_read_all(bound_port, &sse_req);
    let tcp_bad_resp = send_tcp_and_read_all(bound_port, &bad_zone_req);

    // Verify finite SSE did not pin any concurrency slot: health check succeeds immediately after.
    let post_sse_health = send_tcp_and_read_all(
        bound_port,
        &http_get_req(PURE_SHADOW_HEALTH_PATH, &host_hdr, true),
    );
    assert!(post_sse_health.starts_with("HTTP/1.1 200 OK\r\n"));

    shutdown.request_shutdown();
    let tcp_stats = server
        .join()
        .expect("server thread joined")
        .expect("tcp serve clean exit");
    assert_eq!(tcp_stats.accepted_connections, 5);
    assert_eq!(tcp_stats.workers_joined, tcp_stats.accepted_connections);
    assert_eq!(tcp_stats.saturated_rejections, 0);

    // Exact byte-for-byte parity between MemoryGatewayPort (WASM) and LoopbackGatewayPort (TCP).
    assert_eq!(tcp_ka_resp, mem_ka.response_text());
    assert_eq!(tcp_ndjson_resp, mem_ndjson.response_text());
    assert_eq!(tcp_sse_resp, mem_sse.response_text());
    assert_eq!(tcp_bad_resp, mem_bad.response_text());

    // Validate finite SSE frame contents and clean termination.
    assert!(tcp_sse_resp.contains("Content-Type: text/event-stream; charset=utf-8\r\n"));
    assert!(tcp_sse_resp.contains("X-Telemetry-Mode: finite_snapshot\r\n"));
    assert_eq!(tcp_sse_resp.matches("event: shadow_telemetry\n").count(), 2);
    assert!(tcp_sse_resp.contains(
        "event: snapshot_end\ndata: {\"emitted\":2,\"total_recorded\":2,\"dropped\":0}\n\n"
    ));

    // Validate NDJSON snapshot contains exactly 2 strict 1-line JSON objects.
    let (_, ndjson_body) = tcp_ndjson_resp
        .split_once("\r\n\r\n")
        .expect("ndjson headers/body");
    let lines: Vec<&str> = ndjson_body.lines().collect();
    assert_eq!(lines.len(), 2);
    for line in lines {
        assert_strict_single_line_ndjson_object(line);
    }
}

#[cfg(feature = "serve")]
#[test]
fn pure_shadow_serve_runner_bounded_requests_and_bind_validation_e2e() {
    const {
        assert!(MAX_PURE_SHADOW_CONCURRENT_CONNECTIONS >= 16);
    }
    validate_loopback_bind_addr(DEFAULT_PURE_SHADOW_BIND_ADDR).expect("default bind valid");
    validate_loopback_bind_addr("127.0.0.1:0").expect("ephemeral v4 valid");
    validate_loopback_bind_addr("[::1]:0").expect("ephemeral v6 valid");
    for bad in ["0.0.0.0:8080", "localhost:8080", "192.168.1.1:8080"] {
        assert_eq!(
            validate_loopback_bind_addr(bad).unwrap_err(),
            KitError::Gateway(liminika_kit::GatewayError::InvalidEndpoint)
        );
    }

    // max_requests == Some(0) fails closed before binding.
    let zero_cfg = PureShadowServeConfig {
        max_requests: Some(0),
        ..PureShadowServeConfig::default()
    };
    let tok_zero = ConfinedBearerToken::from_str_checked(STEP4_BEARER).expect("tok");
    assert_eq!(
        serve_pure_shadow_loopback("127.0.0.1:0", tok_zero, zero_cfg, None, |_| Ok(()))
            .unwrap_err(),
        KitError::Gateway(liminika_kit::GatewayError::InvalidConfig)
    );

    // Bounded real-TCP serve run: bind :0 -> on_ready channel -> 2 requests -> automatic clean exit.
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<ExpectedLoopbackHost>();
    let tok = ConfinedBearerToken::from_str_checked(STEP4_BEARER).expect("tok");
    let cfg = PureShadowServeConfig {
        max_requests: Some(2),
        max_concurrent_connections: 2,
        ..PureShadowServeConfig::conservative()
    };
    let server = thread::spawn(move || {
        serve_pure_shadow_loopback("127.0.0.1:0", tok, cfg, None, |host| {
            ready_tx
                .send(host)
                .map_err(|_| KitError::Io(std::io::ErrorKind::BrokenPipe))
        })
    });

    let bound_host = ready_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("receive bound host from on_ready");
    let host_hdr = bound_host.canonical_host_header();

    let health_resp = send_tcp_and_read_all(
        bound_host.port(),
        &http_get_req(PURE_SHADOW_HEALTH_PATH, &host_hdr, true),
    );
    assert!(health_resp.starts_with("HTTP/1.1 200 OK\r\n"));

    let step_resp = send_tcp_and_read_all(
        bound_host.port(),
        &http_post_step_req(
            &host_hdr,
            r#"{"root_base_cost":20,"branch_costs":[10,30]}"#,
            true,
        ),
    );
    assert!(step_resp.starts_with("HTTP/1.1 200 OK\r\n"));

    let outcome = server
        .join()
        .expect("runner thread joined")
        .expect("serve_pure_shadow_loopback clean exit");
    assert_eq!(outcome.bound_host, bound_host);
    assert_eq!(outcome.stats.requests_handled, 2);
    assert_eq!(
        outcome.stats.workers_joined,
        outcome.stats.accepted_connections
    );
}

#[test]
fn unicode_escape_json_security_atomicity_halt_commit_and_no_phantom_anchor() {
    // 1. AUD-08: When anchor == None && deny == None (and no persistent mounts), no phantom Anchor
    // is fabricated (`stable_prefix_digest == 0`).
    let mut plain_board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("plain board");
    let empty_lane_req = CompositeTurnRequest {
        ablation: Some(ShadowAblationStage::FramePartition),
        ..CompositeTurnRequest::default()
    };
    let empty_out = plain_board
        .step_public(&empty_lane_req, &NullContextProvider)
        .expect("empty lane turn");
    assert_eq!(empty_out.event.stable_prefix_digest, 0);

    // 2. AUD-13: HaltFailClosed suppresses Runtime commit (`runtime_committed == false`).
    let (rt, focus_id) = make_test_runtime();
    let mut rt_board =
        ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::PureShadow)
            .expect("rt board")
            .with_runtime(rt, focus_id);
    let mut veto_branch = CompositeBranchInput::interior(10);
    veto_branch.is_vetoed = true;
    let halt_req = CompositeTurnRequest {
        depth1_branches: [Some(veto_branch), None, None, None],
        commit_runtime: true,
        ..CompositeTurnRequest::default()
    };
    let halt_out = rt_board
        .step_public(&halt_req, &NullContextProvider)
        .expect("halt turn");
    assert_eq!(
        halt_out.event.decision_kind,
        TelemetryDecisionKind::HaltFailClosed
    );
    assert!(!halt_out.runtime_committed);

    // 3. AUD-33a: Failing cold_sink leaves telemetry_ring and next_step_seq atomically unchanged.
    struct FailingColdSink;
    impl ColdTelemetrySink for FailingColdSink {
        fn emit_ndjson_line(&mut self, _line: &str) -> Result<(), KitError> {
            Err(KitError::FileLimitExceeded)
        }
        fn flush(&mut self) -> Result<(), KitError> {
            Ok(())
        }
    }
    let mut atomic_board =
        ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::PureShadow)
            .expect("atomic board")
            .with_cold_sink(Box::new(FailingColdSink));
    let err_sink = atomic_board
        .step_public(&CompositeTurnRequest::default(), &NullContextProvider)
        .expect_err("sink failure must fail closed");
    assert_eq!(err_sink, KitError::FileLimitExceeded);
    let snap_after = atomic_board.state_snapshot();
    assert_eq!(snap_after.telemetry_total_recorded, 0);
    assert_eq!(snap_after.latest_step_seq, None);
    assert_eq!(snap_after.fold_log_len, 0);

    // 4. AUD-19 & AUD-40: Python `json.dumps(..., ensure_ascii=True)` Japanese `\uXXXX` + UTF-16
    // surrogate pair succeeds over POST /v1/shadow/step, while decoded NUL/BiDi/ZWSP/BOM, lone
    // surrogates, and `"-0"` for unsigned fields fail closed with 400.
    let expected = ExpectedLoopbackHost::ipv4_localhost(18082).expect("host");
    let token = ConfinedBearerToken::from_str_checked(STEP4_BEARER).expect("token");
    let policy = InboundSecurityPolicy::new(expected, token, 64 * 1024).expect("policy");
    let board =
        ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::PureShadow)
            .expect("handler board");
    let handler = PureShadowGatewayHandler::new(board, PureShadowHandlerConfig::conservative());
    let host_hdr = expected.canonical_host_header();

    let post_json = |body: &str| -> String {
        let port = MemoryGatewayPort::new(expected);
        let req = format!(
            concat!(
                "POST {} HTTP/1.1\r\n",
                "Host: {}\r\n",
                "Authorization: Bearer {}\r\n",
                "Content-Length: {}\r\n",
                "Connection: close\r\n\r\n{}"
            ),
            PURE_SHADOW_STEP_PATH,
            host_hdr,
            STEP4_BEARER,
            body.len(),
            body
        );
        let h = port.push_raw_connection(req.into_bytes());
        let _ = serve_gateway_sequential(&port, &policy, Http1Config::conservative(), &handler)
            .expect("serve");
        h.response_text()
    };

    // Python ensure_ascii=True Japanese + surrogate-pair emoji succeeds with 200 OK.
    let py_ok = post_json(
        r#"{"anchor_fragment":"\u6771\u4eac\u306e\u5929\u6c17 \uD83D\uDE00","root_base_cost":20}"#,
    );
    assert!(
        py_ok.starts_with("HTTP/1.1 200 OK\r\n"),
        "expected 200 OK for Python ensure_ascii=True JSON, got: {py_ok}"
    );

    // Disallowed decoded scalars (\u0000, \u202E, \u200B, \uFEFF), lone surrogate, "-0" u32,
    // and excess `branch_external_deltas` without matching `branch_costs` entries.
    for bad_body in [
        r#"{"anchor_fragment":"ok\u0000bad"}"#,
        r#"{"anchor_fragment":"ok\u202Ebad"}"#,
        r#"{"anchor_fragment":"ok\u200Bbad"}"#,
        r#"{"anchor_fragment":"ok\uFEFFbad"}"#,
        r#"{"anchor_fragment":"ok\uD800bad"}"#,
        r#"{"anchor_fragment":"ok\uDC00bad"}"#,
        r#"{"root_base_cost":-0}"#,
        r#"{"branch_costs":[10],"branch_external_deltas":[5,-3]}"#,
        r#"{"branch_external_deltas":[5]}"#,
    ] {
        let resp = post_json(bad_body);
        assert!(
            resp.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "expected 400 Bad Request for `{bad_body}`, got: {resp}"
        );
    }

    // 5. Preflight cold-sink capacity check prevents irreversible Runtime commit split-brain.
    struct PreflightLimitSink;
    impl ColdTelemetrySink for PreflightLimitSink {
        fn check_capacity(&self, _line_bytes: usize) -> Result<(), KitError> {
            Err(KitError::FileLimitExceeded)
        }
        fn emit_ndjson_line(&mut self, _line: &str) -> Result<(), KitError> {
            Err(KitError::FileLimitExceeded)
        }
        fn flush(&mut self) -> Result<(), KitError> {
            Ok(())
        }
    }
    let (rt_preflight, root_id) = make_test_runtime();
    let mut preflight_board =
        ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::PureShadow)
            .expect("preflight board")
            .with_runtime(rt_preflight, root_id)
            .with_cold_sink(Box::new(PreflightLimitSink));
    let commit_req = CompositeTurnRequest {
        ablation: Some(ShadowAblationStage::PureShadow),
        commit_runtime: true,
        now_unix_sec: 1_700_000_060,
        ..CompositeTurnRequest::default()
    };
    let preflight_err = preflight_board
        .step_public(&commit_req, &NullContextProvider)
        .expect_err("preflight capacity rejection must fail closed");
    assert_eq!(preflight_err, KitError::FileLimitExceeded);
    let rt_after = preflight_board.runtime().expect("runtime still attached");
    assert!(
        rt_after
            .to_level1_shadow_trace_bundle()
            .base
            .ingress
            .is_empty(),
        "runtime must remain completely untouched when cold-sink capacity preflight fails"
    );
    assert_eq!(preflight_board.state_snapshot().telemetry_total_recorded, 0);
}

#[cfg(feature = "serve")]
#[test]
fn concurrent_max_requests_drain_shutdown_preserves_inflight_finite_sse_stream() {
    use std::sync::mpsc;

    let token = ConfinedBearerToken::from_str_checked(STEP4_BEARER).expect("token");
    let cfg = PureShadowServeConfig {
        max_requests: Some(3),
        ..PureShadowServeConfig::conservative()
    };
    let (tx, rx) = mpsc::channel();
    let server = thread::spawn(move || {
        serve_pure_shadow_loopback("127.0.0.1:0", token, cfg, None, move |bound| {
            let _ = tx.send(bound.canonical_host_header());
            Ok(())
        })
        .expect("serve drain")
    });
    let host_hdr = rx.recv_timeout(Duration::from_secs(5)).expect("ready host");

    // 1. Seed one telemetry event so SSE has real payload frames to emit.
    let step_body = r#"{"root_base_cost":15}"#;
    let step_req = format!(
        "POST {PURE_SHADOW_STEP_PATH} HTTP/1.1\r\nHost: {host_hdr}\r\n\
         Authorization: Bearer {STEP4_BEARER}\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n{step_body}",
        step_body.len()
    );
    let mut s1 = TcpStream::connect(&host_hdr).expect("connect step");
    s1.set_read_timeout(Some(Duration::from_secs(5)))
        .expect("to");
    s1.write_all(step_req.as_bytes()).expect("write step");
    let _ = s1.shutdown(Shutdown::Write);
    let mut r1 = String::new();
    s1.read_to_string(&mut r1).expect("read step");
    assert!(r1.starts_with("HTTP/1.1 200 OK\r\n"));

    // 2. Fire finite SSE and final-turn health concurrently so `max_requests == 3` triggers
    //    drain-shutdown while SSE is streaming; SSE MUST complete cleanly without BrokenPipe.
    let sse_host = host_hdr.clone();
    let health_host = host_hdr.clone();
    let t_sse = thread::spawn(move || {
        let mut s = TcpStream::connect(&sse_host).expect("connect sse");
        s.set_read_timeout(Some(Duration::from_secs(5)))
            .expect("to");
        let req = format!(
            "GET {PURE_SHADOW_TELEMETRY_SSE_PATH} HTTP/1.1\r\nHost: {sse_host}\r\n\
             Authorization: Bearer {STEP4_BEARER}\r\nConnection: close\r\n\r\n"
        );
        s.write_all(req.as_bytes()).expect("write sse");
        let _ = s.shutdown(Shutdown::Write);
        let mut out = String::new();
        s.read_to_string(&mut out).expect("read sse");
        out
    });
    let t_health = thread::spawn(move || {
        let mut s = TcpStream::connect(&health_host).expect("connect health");
        s.set_read_timeout(Some(Duration::from_secs(5)))
            .expect("to");
        let req = format!(
            "GET {PURE_SHADOW_HEALTH_PATH} HTTP/1.1\r\nHost: {health_host}\r\n\
             Authorization: Bearer {STEP4_BEARER}\r\nConnection: close\r\n\r\n"
        );
        s.write_all(req.as_bytes()).expect("write health");
        let _ = s.shutdown(Shutdown::Write);
        let mut out = String::new();
        s.read_to_string(&mut out).expect("read health");
        out
    });

    let sse_resp = t_sse.join().expect("join sse");
    let health_resp = t_health.join().expect("join health");
    assert!(
        sse_resp.starts_with("HTTP/1.1 200 OK\r\n"),
        "sse: {sse_resp}"
    );
    assert!(
        sse_resp.contains("event: shadow_telemetry\n")
            && sse_resp.contains("event: snapshot_end\n"),
        "finite SSE stream was truncated under concurrent max_requests: {sse_resp}"
    );
    assert!(
        health_resp.starts_with("HTTP/1.1 200 OK\r\n"),
        "health: {health_resp}"
    );

    let outcome = server.join().expect("join server");
    assert_eq!(outcome.stats.requests_handled, 3);
    assert_eq!(
        outcome.stats.workers_joined,
        outcome.stats.accepted_connections
    );
}
