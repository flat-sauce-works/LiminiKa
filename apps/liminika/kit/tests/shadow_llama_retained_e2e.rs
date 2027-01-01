// name: apps/liminika/kit/tests/shadow_llama_retained_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Flat E2E regression suite split from `shadow_llama_composite_e2e.rs` covering:
//! - Confined Shadow x Llama fail-closed `HaltFailClosed` gating (`0` client I/O),
//! - `INV-11` request pre-validation before `step_confined_isolated` state mutation,
//! - Unified `ShadowRetainedSession::step_confined_isolated` reuse and immediate confined-zone
//!   scrubbing on external runtime broadcast lockout,
//! - Single-SSOT `PublicRetainedStore` revocation persistence across reopen and subsequent appends,
//! - Strict chronological `(epoch, span_id, orig_idx)` slot sorting on out-of-order cold digests,
//! - Non-faulting latency recording on semantic arbiter aborts & pre-I/O `InvalidRequest`, and
//! - Unconditional `transport().last_attempt_elapsed_ms()` scrubbing on `run_confined_turn` exits.

#![cfg(feature = "llama")]

mod llama_common;
mod tcp_mock_common;

use std::collections::VecDeque;

use liminika_kit::{
    EvaluationTier, KitError, PublicIrText, RetainedContextSlot, ShadowAblationStage,
    ShadowCompositeBoard, ShadowLaneFragment, ShadowLlamaCallContext, ShadowLlamaConfinedInput,
    ShadowLlamaTurnInput, ShadowRetainedSession, UnifiedLlamaTurnTelemetry,
    WasmDeterministicCryptoBackend, erase_shadow_llama_public_retained_kv_slot,
    execute_shadow_llama_confined_retained_turn, execute_shadow_llama_confined_turn,
    execute_shadow_llama_public_retained_turn, format_unified_llama_turn_ndjson,
    open_loopback_llama_client, reset_shadow_llama_public_retained_session,
    verify_board_level1_replay,
};
use liminika_llama::{
    ArbiterConfig, CompletionResumeMode, LlamaClientError, LlamaSidecarClient,
    LoopbackConfinedRequest, LoopbackTarget, PublicArbiterSession, PublicCompletionRequest,
    PublicStreamArbiter, SidecarClientConfig, SsePostParams, StreamTransport, TransportTurnTiming,
    WireDialect, default_stream_arbiter_policy, default_stream_arbiter_topology,
};
use liminika_llm::confinement::{ConfinedText, PublicText};
use liminika_llm::diagnostics::{CoalescingEventRing, LatencyPressureConfig};
use liminika_llm::http::{StreamCompletionSummary, StreamControl};
use liminika_llm::json_stream::TokenEvent;
use liminika_llm::packer::BudgetHint;
use liminika_platform_net::{LoopbackEndpoint, LoopbackTransportConfig};
use liminika_runtime::{
    AxisId, BaseArtifactPolicy, ConfinedRetainedStore, EgressPermit, LoopbackCleanupPermit,
    MemoryBlobStore, POLICY_TAG_SECRET, PublicRetainedStore, RetainedRecordInput,
    RetainedRecordKind, RetainedStoreConfig, RetainedStoreError, ScopeMasks,
};
use liminika_shadow::{ExpansionPolicy, LocalFrameSpec, NullContextProvider, ObservationSignal};
use llama_common::{
    CONFINED_SPACE, ClearanceMinter, PUBLIC_SPACE, build_bridge_runtime, compile_bridge_blueprint,
};
use tcp_mock_common::spawn_scripted_loopback_server;

enum MockStep {
    Tokens {
        chunks: Vec<String>,
        elapsed_ms: u32,
        slot_id: Option<u32>,
    },
    Error {
        err: LlamaClientError,
        elapsed_ms: u32,
    },
}

struct RecordingMockTransport {
    steps: VecDeque<MockStep>,
    post_calls: usize,
    erase_calls: usize,
    last_attempt_elapsed_ms: u32,
}

impl RecordingMockTransport {
    fn new(steps: Vec<MockStep>) -> Self {
        Self {
            steps: steps.into(),
            post_calls: 0,
            erase_calls: 0,
            last_attempt_elapsed_ms: 0,
        }
    }
}

impl StreamTransport for RecordingMockTransport {
    fn last_attempt_elapsed_ms(&self) -> u32 {
        self.last_attempt_elapsed_ms
    }

    fn clear_last_attempt_elapsed_ms(&mut self) {
        self.last_attempt_elapsed_ms = 0;
    }

    fn execute_sse_post(
        &mut self,
        _params: SsePostParams<'_>,
        on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
    ) -> Result<TransportTurnTiming, LlamaClientError> {
        self.post_calls += 1;
        let step = self
            .steps
            .pop_front()
            .expect("mock transport step available");
        match step {
            MockStep::Error { err, elapsed_ms } => {
                self.last_attempt_elapsed_ms = elapsed_ms;
                Err(err)
            }
            MockStep::Tokens {
                chunks,
                elapsed_ms,
                slot_id,
            } => {
                self.last_attempt_elapsed_ms = elapsed_ms;
                let mut aborted = false;
                let mut emitted = 0u32;
                let mut body_bytes = 0usize;
                for chunk in chunks {
                    emitted = emitted.saturating_add(1);
                    body_bytes = body_bytes.saturating_add(chunk.len());
                    let mut ev = TokenEvent::default();
                    ev.text = chunk;
                    ev.id_slot = slot_id.map(i64::from);
                    if on_event(ev)? == StreamControl::AbortEarly {
                        aborted = true;
                        break;
                    }
                }
                if !aborted {
                    let mut done = TokenEvent::default();
                    done.is_done_marker = true;
                    done.id_slot = slot_id.map(i64::from);
                    let _ = on_event(done)?;
                }
                Ok(TransportTurnTiming {
                    stream: StreamCompletionSummary {
                        status: 200,
                        events_emitted: emitted,
                        body_bytes,
                        aborted_early: aborted,
                        saw_terminal_marker: !aborted,
                        observed_id_slot: slot_id,
                        id_slot_consistent: true,
                    },
                    ttft_ms: Some(15),
                    mean_itl_ms: Some(5),
                    elapsed_ms,
                })
            }
        }
    }

    fn post_slot_erase(
        &mut self,
        _endpoint: LoopbackEndpoint,
        _slot_id: u32,
        _auth: Option<&liminika_llm::wire::ConfinedOutboundBearerToken>,
        _permit: LoopbackCleanupPermit,
    ) -> Result<u16, LlamaClientError> {
        self.erase_calls += 1;
        Ok(200)
    }

    fn post_public_slot_erase(
        &mut self,
        _endpoint: LoopbackEndpoint,
        _slot_id: u32,
        _auth: Option<&liminika_llm::wire::ConfinedOutboundBearerToken>,
        _permit: EgressPermit,
    ) -> Result<u16, LlamaClientError> {
        self.erase_calls += 1;
        Ok(200)
    }
}

fn nominal_confined_spec() -> LocalFrameSpec {
    let mut sig = ObservationSignal::unobserved(0x7001);
    sig.policy_tag = POLICY_TAG_SECRET;
    LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 1,
            read: 1,
            write: 0,
        },
        signal: sig,
        base_cost: 10,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    }
}

fn vetoed_confined_spec() -> LocalFrameSpec {
    let mut spec = nominal_confined_spec();
    spec.is_required_guard = true;
    spec.is_vetoed = true;
    spec
}

#[test]
fn confined_bridge_enforces_inv11_halt_fail_closed_session_reuse_and_external_lockout_scrub() {
    let bp = compile_bridge_blueprint();
    let mut mint = ClearanceMinter::new(&bp);
    let target = LoopbackTarget::ipv4_loopback(18_081).expect("target");
    let mut llm_sink = CoalescingEventRing::<32>::new();

    // 1. Direct board path: invalid OpenAI confined dialect MUST fail before step_confined_isolated,
    //    and vetoed root MUST halt with FailClosedAborted without calling client transport.
    let mut board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("board");
    let mut client = LlamaSidecarClient::new(
        RecordingMockTransport::new(vec![]),
        SidecarClientConfig::new(AxisId::new(0).expect("axis")),
    );
    let bad_req = LoopbackConfinedRequest::new(
        target,
        WireDialect::OpenAiChatCompletions,
        PublicText::new("local"),
        ConfinedText::new("SECRET_PAYLOAD"),
    );
    let err_dialect = execute_shadow_llama_confined_turn(
        &mut board,
        &mut client,
        ShadowLlamaConfinedInput {
            root_spec: &nominal_confined_spec(),
            children: &[],
            request: &bad_req,
            commit_target: None,
            now_unix_sec: 1_000,
        },
        &NullContextProvider,
        mint.mint_confined(),
        mint.crc32_for(CONFINED_SPACE),
        &mut llm_sink,
    )
    .expect_err("disallowed confined OpenAI dialect must fail closed");
    assert_eq!(
        err_dialect,
        KitError::Llama(LlamaClientError::ConfinedDialectUnsupported)
    );
    assert_eq!(client.transport().post_calls, 0);

    let mut good_req = LoopbackConfinedRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        ConfinedText::new("SECRET_PAYLOAD"),
    );
    good_req.dedicated_slot_id = Some(0);
    let err_halt = execute_shadow_llama_confined_turn(
        &mut board,
        &mut client,
        ShadowLlamaConfinedInput {
            root_spec: &vetoed_confined_spec(),
            children: &[],
            request: &good_req,
            commit_target: None,
            now_unix_sec: 1_001,
        },
        &NullContextProvider,
        mint.mint_confined(),
        mint.crc32_for(CONFINED_SPACE),
        &mut llm_sink,
    )
    .expect_err("vetoed confined spec must halt before client I/O");
    assert_eq!(
        err_halt,
        KitError::Llama(LlamaClientError::FailClosedAborted)
    );
    assert_eq!(client.transport().post_calls, 0);

    // 2. ShadowRetainedSession path: INV-11 leaves confined fold_log untouched on bad request;
    //    valid turn updates owned ConfinedRetainedZone fold_log; vetoed turn halts before client;
    //    external lockout immediately scrubs/drops confined_zone.
    let rt = build_bridge_runtime(&bp);
    let sess_board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("sess board")
    .with_runtime(rt, PUBLIC_SPACE);
    let pub_store = PublicRetainedStore::new(
        0x5101,
        mint.crc32_for(PUBLIC_SPACE),
        "MIT OR Apache-2.0",
        "retained-e2e",
        RetainedStoreConfig::default(),
    )
    .expect("pub store");
    let conf_store =
        ConfinedRetainedStore::new(0x5102, [0x99u8; 32], RetainedStoreConfig::default())
            .expect("conf store");
    let mut session = ShadowRetainedSession::new(sess_board, pub_store, Some(conf_store));

    // INV-11: invalid request must fail BEFORE step_confined_isolated mutates zone.folds.
    let inv11_err = execute_shadow_llama_confined_retained_turn(
        &mut session,
        &mut client,
        ShadowLlamaConfinedInput {
            root_spec: &nominal_confined_spec(),
            children: &[],
            request: &bad_req,
            commit_target: None,
            now_unix_sec: 2_001,
        },
        ShadowLlamaCallContext {
            provider: &NullContextProvider,
            clearance: mint.mint_confined(),
            topology_crc32: mint.crc32_for(CONFINED_SPACE),
        },
        &mut llm_sink,
    )
    .expect_err("invalid confined request must fail before session mutation");
    assert_eq!(
        inv11_err,
        KitError::Llama(LlamaClientError::ConfinedDialectUnsupported)
    );
    assert_eq!(
        session.confined_zone().expect("zone alive").fold_log_len(),
        0
    );

    // HaltFailClosed stops before client I/O even through ShadowRetainedSession.
    let halt_sess_err = execute_shadow_llama_confined_retained_turn(
        &mut session,
        &mut client,
        ShadowLlamaConfinedInput {
            root_spec: &vetoed_confined_spec(),
            children: &[],
            request: &good_req,
            commit_target: None,
            now_unix_sec: 2_002,
        },
        ShadowLlamaCallContext {
            provider: &NullContextProvider,
            clearance: mint.mint_confined(),
            topology_crc32: mint.crc32_for(CONFINED_SPACE),
        },
        &mut llm_sink,
    )
    .expect_err("vetoed retained confined turn must halt before client");
    assert_eq!(
        halt_sess_err,
        KitError::Llama(LlamaClientError::FailClosedAborted)
    );
    assert_eq!(client.transport().post_calls, 0);

    // Valid confined retained turn executes via session.step_confined_isolated (updates fold_log)
    // and clears transport.last_attempt_elapsed_ms() on return while returning turn_res.elapsed_ms.
    let mut live_client = LlamaSidecarClient::new(
        RecordingMockTransport::new(vec![
            MockStep::Tokens {
                chunks: vec!["isolated_reply".to_string()],
                elapsed_ms: 47,
                slot_id: Some(0),
            },
            MockStep::Error {
                err: LlamaClientError::ReadTimeout,
                elapsed_ms: 91,
            },
        ]),
        SidecarClientConfig::new(AxisId::new(0).expect("axis")),
    );
    let (_plan, conf_res) = execute_shadow_llama_confined_retained_turn(
        &mut session,
        &mut live_client,
        ShadowLlamaConfinedInput {
            root_spec: &nominal_confined_spec(),
            children: &[],
            request: &good_req,
            commit_target: None,
            now_unix_sec: 2_003,
        },
        ShadowLlamaCallContext {
            provider: &NullContextProvider,
            clearance: mint.mint_confined(),
            topology_crc32: mint.crc32_for(CONFINED_SPACE),
        },
        &mut llm_sink,
    )
    .expect("valid confined retained turn");
    assert_eq!(conf_res.elapsed_ms, 47);
    assert_eq!(live_client.transport().last_attempt_elapsed_ms(), 0);
    assert_eq!(session.confined_zone().expect("zone").fold_log_len(), 1);
    drop(conf_res);

    // Error exit of run_confined_turn ALSO clears transport.last_attempt_elapsed_ms() to 0.
    let err_res = execute_shadow_llama_confined_retained_turn(
        &mut session,
        &mut live_client,
        ShadowLlamaConfinedInput {
            root_spec: &nominal_confined_spec(),
            children: &[],
            request: &good_req,
            commit_target: None,
            now_unix_sec: 2_004,
        },
        ShadowLlamaCallContext {
            provider: &NullContextProvider,
            clearance: mint.mint_confined(),
            topology_crc32: mint.crc32_for(CONFINED_SPACE),
        },
        &mut llm_sink,
    )
    .expect_err("simulated read timeout must fail");
    assert_eq!(err_res, KitError::Llama(LlamaClientError::ReadTimeout));
    assert_eq!(live_client.transport().last_attempt_elapsed_ms(), 0);

    // External lockout (swapping in a broadcast-locked Runtime via replace_runtime) immediately
    // drops/scrubs confined_zone and blocks subsequent confined retained turns.
    let mut locked_rt = build_bridge_runtime(&bp);
    let _ = locked_rt.lock_broadcast_profile();
    session.replace_runtime(Some((locked_rt, PUBLIC_SPACE)));
    assert!(session.is_broadcast_locked());
    assert!(!session.has_confined_zone());
    assert!(session.confined_zone().is_none());
    let locked_err = execute_shadow_llama_confined_retained_turn(
        &mut session,
        &mut live_client,
        ShadowLlamaConfinedInput {
            root_spec: &nominal_confined_spec(),
            children: &[],
            request: &good_req,
            commit_target: None,
            now_unix_sec: 3_001,
        },
        ShadowLlamaCallContext {
            provider: &NullContextProvider,
            clearance: mint.mint_confined(),
            topology_crc32: mint.crc32_for(CONFINED_SPACE),
        },
        &mut llm_sink,
    )
    .expect_err("external lockout must block confined retained turn");
    assert_eq!(
        locked_err,
        KitError::Retained(RetainedStoreError::BroadcastLockoutActive)
    );
}

#[test]
fn retained_session_keeps_revocation_ssot_after_reopen_and_sorts_out_of_order_digests_chronologically()
 {
    let backend = WasmDeterministicCryptoBackend;
    let store = MemoryBlobStore::new();
    let cfg = RetainedStoreConfig {
        leaf_record_capacity: 2,
        max_expand_nodes_per_turn: 4,
        max_expand_bytes_per_turn: 64 * 1024,
        max_stored_nodes: 64,
    };

    let board_a = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("board a");
    let pub_a =
        PublicRetainedStore::new(0x6101, 0xABCD, "MIT OR Apache-2.0", "ssot-a", cfg).expect("a");
    let mut sess_a = ShadowRetainedSession::new(board_a, pub_a, None);

    // Leaf 0 (epochs 1..=2) and Leaf 1 (epochs 10..=11).
    for (span_id, epoch, scope_key, generation, kind, payload) in [
        (
            1,
            1,
            77,
            1,
            RetainedRecordKind::Constraint,
            "early_rule_s77_g1",
        ),
        (2, 2, 0, 0, RetainedRecordKind::Fact, "early_fact_e2"),
        (3, 10, 77, 5, RetainedRecordKind::RevocationTombstone, ""),
        (
            4,
            11,
            88,
            1,
            RetainedRecordKind::Constraint,
            "late_rule_s88_g1",
        ),
    ] {
        let _ = sess_a
            .append_public_retained_record(
                RetainedRecordInput {
                    span_id,
                    epoch,
                    scope_key,
                    generation,
                    kind,
                    payload: payload.as_bytes(),
                },
                &store,
                &backend,
                None,
            )
            .expect("append");
    }
    sess_a
        .persist_public_retained_watermarks_checkpoint(&store, &backend, None)
        .expect("persist checkpoint");

    let leaf_old = sess_a.public_retained().leaf_refs()[0].node_blake3;
    let leaf_new = sess_a.public_retained().leaf_refs()[1].node_blake3;

    // Reopen into a fresh session and prove:
    // 1. Re-appending a revoked generation (scope 77 gen 3 <= watermark 5) is NOT resurrected in
    //    active_scope_constraints (PublicRetainedStore is the single SSOT).
    let board_b = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("board b");
    let pub_b =
        PublicRetainedStore::new(0x6101, 0xABCD, "MIT OR Apache-2.0", "ssot-b", cfg).expect("b");
    let mut sess_b = ShadowRetainedSession::new(board_b, pub_b, None);
    let indexed = sess_b
        .reopen_public_retained_from_digests(
            &[leaf_new, leaf_old],
            &store,
            &BaseArtifactPolicy::RequireContentHash,
            &backend,
            &backend,
        )
        .expect("reopen");
    assert_eq!(indexed, 1);

    let _ = sess_b
        .append_public_retained_record(
            RetainedRecordInput {
                span_id: 5,
                epoch: 20,
                scope_key: 77,
                generation: 3,
                kind: RetainedRecordKind::Constraint,
                payload: b"stale_revoked_s77_g3",
            },
            &store,
            &backend,
            None,
        )
        .expect("append stale gen");
    assert_eq!(
        sess_b.active_constraint_scope_count(),
        1,
        "revoked scope 77 gen 3 must never re-enter active constraint index after reopen"
    );

    // 2. Passing non-chronological cold digests ([leaf_new, leaf_old]) still emits slots in
    //    strict chronological `(epoch, span_id, orig_idx)` order (early_fact_e2 before late_rule).
    let exp = sess_b
        .expand_public_retained_for_ir(
            &[leaf_new, leaf_old],
            false,
            &store,
            &BaseArtifactPolicy::RequireContentHash,
            &backend,
            &backend,
        )
        .expect("expand out-of-order");
    let texts: Vec<&str> = exp.slots.iter().map(|s| s.content.as_str()).collect();
    assert_eq!(texts, vec!["early_fact_e2", "late_rule_s88_g1"]);
}

#[test]
fn arbitration_semantic_aborts_and_pre_io_invalid_request_do_not_latch_latency_fault() {
    let bp = compile_bridge_blueprint();
    let mut mint = ClearanceMinter::new(&bp);
    let target = LoopbackTarget::ipv4_loopback(18_082).expect("target");
    let mut llm_sink = CoalescingEventRing::<32>::new();

    let mut cfg = SidecarClientConfig::new(AxisId::new(0).expect("axis"));
    cfg.latency_config = LatencyPressureConfig {
        ttft_nominal_ms: 500,
        ttft_ceiling_ms: 2_000,
        itl_nominal_ms: 100,
        itl_ceiling_ms: 500,
        ..LatencyPressureConfig::consumer_floor()
    };
    cfg.resume_mode = CompletionResumeMode::RestartFromScratch;

    // 3 consecutive healthy-latency turns where on_rewind returns None (semantic FailClosedAborted)
    // plus 1 pre-I/O InvalidRequest must NEVER trigger ceiling_or_fault or pressure contraction.
    let mut client = LlamaSidecarClient::new(
        RecordingMockTransport::new(vec![
            MockStep::Tokens {
                chunks: vec!["forbidden_term".to_string()],
                elapsed_ms: 25,
                slot_id: Some(0),
            },
            MockStep::Tokens {
                chunks: vec!["forbidden_term".to_string()],
                elapsed_ms: 25,
                slot_id: Some(0),
            },
            MockStep::Tokens {
                chunks: vec!["forbidden_term".to_string()],
                elapsed_ms: 25,
                slot_id: Some(0),
            },
        ]),
        cfg,
    );
    let mut arbiter = PublicStreamArbiter::new(
        default_stream_arbiter_topology().expect("topo"),
        default_stream_arbiter_policy(),
        PublicArbiterSession {
            config: ArbiterConfig::conservative(),
            base_budget: BudgetHint::nominal(512, 512, 128),
            anchor_locality_sig: 0,
            requests_egress: true,
        },
    )
    .expect("arbiter");
    assert!(arbiter.upward_mut().register_deny_term("forbidden_term"));

    let req = PublicCompletionRequest::new(
        target,
        WireDialect::OpenAiChatCompletions,
        PublicText::new("local"),
        PublicText::new("Summarize cleanly."),
    );

    for _ in 0..3 {
        let permit = liminika_kit::mint_verified_egress_permit(
            mint.mint_public(),
            mint.crc32_for(PUBLIC_SPACE),
            true,
        )
        .expect("permit");
        let err = client
            .run_public_arbitrated_turn_with_rewind(
                &req,
                None,
                &mut arbiter,
                permit,
                |_ctx, _arb, _sink| None,
                &mut llm_sink,
            )
            .expect_err("semantic rewind refusal must fail closed");
        assert_eq!(err, LlamaClientError::FailClosedAborted);
    }

    let sample = client.latest_latency_sample();
    assert!(
        !sample.ceiling_or_fault && !sample.pressured,
        "healthy GPU semantic arbiter aborts must never trigger false contraction: {sample:?}"
    );

    // Pre-I/O InvalidRequest (`max_tokens = 0`) must fail before transport I/O and must not
    // latch latency pressure either.
    let mut invalid_req = req.clone();
    invalid_req.max_tokens = 0;
    let permit = liminika_kit::mint_verified_egress_permit(
        mint.mint_public(),
        mint.crc32_for(PUBLIC_SPACE),
        true,
    )
    .expect("permit");
    let pre_calls = client.transport().post_calls;
    let inv_err = client
        .run_public_arbitrated_turn_with_rewind(
            &invalid_req,
            None,
            &mut arbiter,
            permit,
            |_ctx, _arb, _sink| None,
            &mut llm_sink,
        )
        .expect_err("max_tokens=0 must fail before I/O");
    assert_eq!(inv_err, LlamaClientError::InvalidRequest);
    assert_eq!(client.transport().post_calls, pre_calls);
    assert!(!client.latest_latency_sample().ceiling_or_fault);
    assert!(!client.latest_latency_sample().pressured);
}

#[test]
fn real_tcp_retained_mediation_ir_and_public_stream_arbiter_greedy_rewind_e2e() {
    let (target, rx, server) = spawn_scripted_loopback_server(vec![
        // Attempt 1: emits denied exclusion term "AWS " -> hold=1 immediate early abort!
        concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            "data: {\"id_slot\":0,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Use \"}}]}\n\n",
            "data: {\"id_slot\":0,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"AWS \"}}]}\n\n",
            "data: {\"id_slot\":0,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"NEVER\"}}]}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string(),
        // Attempt 2 (after DynamicTail-only rewind): completes cleanly with KV cache hit.
        concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            "data: {\"id_slot\":0,\"choices\":[{\"index\":0,",
            "\"delta\":{\"content\":\"Orchard plan confirmed.\"},",
            "\"finish_reason\":\"stop\"}],",
            "\"timings\":{\"cache_n\":32,\"prompt_n\":8,\"predicted_n\":4}}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string(),
        // Positive-control broken-arbiter attempt: returns forbidden term when arbiter is disabled.
        concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            "data: {\"id_slot\":0,\"choices\":[{\"index\":0,",
            "\"delta\":{\"content\":\"Use AWS directly.\"},",
            "\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string(),
        // Erase response for `erase_shadow_llama_public_retained_kv_slot`.
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}".to_string(),
    ]);

    let mut client = open_loopback_llama_client(
        LoopbackTransportConfig::default(),
        SidecarClientConfig::new(AxisId::new(0).expect("a")),
        None,
    );
    let mut llm_sink = CoalescingEventRing::<32>::new();
    let bp = compile_bridge_blueprint();
    let mut minter = ClearanceMinter::new(&bp);
    let pub_crc = minter.crc32_for(PUBLIC_SPACE);

    let board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("board");
    let ret_store = PublicRetainedStore::new(
        0x5245_5401,
        pub_crc,
        "MIT OR Apache-2.0",
        "shadow-llama-e2e",
        RetainedStoreConfig::default(),
    )
    .expect("store");
    let conf_ret =
        ConfinedRetainedStore::new(0x5245_5403, [0x42u8; 32], RetainedStoreConfig::default())
            .expect("confined store");
    let mut session = ShadowRetainedSession::new(board, ret_store, Some(conf_ret));
    let mut arbiter = PublicStreamArbiter::new(
        default_stream_arbiter_topology().expect("topo"),
        default_stream_arbiter_policy(),
        PublicArbiterSession {
            config: ArbiterConfig::conservative(),
            base_budget: BudgetHint::nominal(1_024, 1_024, 256),
            anchor_locality_sig: 0x22,
            requests_egress: true,
        },
    )
    .expect("public arbiter");

    let mut input = ShadowLlamaTurnInput::new_chat(
        target,
        PublicText::new("local"),
        PublicText::new("Summarize the orchard plan."),
    )
    .with_temperature_milli(0)
    .expect("temp 0");
    input.anchor = Some(
        ShadowLaneFragment::parse_public("Orchard harvest planning and cider cold storage.")
            .expect("anchor"),
    );
    input.pull = Some(
        ShadowLaneFragment::parse_public("Focus on crate sorting and fresh harvest crates.")
            .expect("pull"),
    );
    input.deny = Some(ShadowLaneFragment::parse_public("AWS").expect("deny"));
    input.retained_slots.push(RetainedContextSlot {
        scope_key: 7,
        generation: 2,
        depth: 1,
        record_kind: RetainedRecordKind::Fact,
        content: PublicIrText::new("Prior orchard crate target is 300 crates."),
    });

    let outcome = execute_shadow_llama_public_retained_turn(
        &mut session,
        &mut client,
        Some(&mut arbiter),
        &input,
        ShadowLlamaCallContext {
            provider: &NullContextProvider,
            clearance: minter.mint_public(),
            topology_crc32: pub_crc,
        },
        &mut llm_sink,
    )
    .expect("arbitrated retained turn");
    assert_eq!(outcome.inference.text, "Orchard plan confirmed.");
    assert_eq!(outcome.inference.rewinds_performed, 1);
    assert_eq!(outcome.inference.aborted_attempts, 1);
    assert_eq!(outcome.inference.transient_retry_count, 0);
    assert_eq!(outcome.inference.transient_retry_elapsed_ms, 0);
    assert_eq!(
        outcome.inference.total_elapsed_ms,
        outcome
            .inference
            .transport
            .elapsed_ms
            .saturating_add(outcome.inference.aborted_elapsed_ms)
            .saturating_add(outcome.inference.transient_retry_elapsed_ms)
    );

    let ndjson = format_unified_llama_turn_ndjson(&UnifiedLlamaTurnTelemetry::new(&outcome));
    assert!(ndjson.contains("\"aborted_attempts\":1"));
    assert!(ndjson.contains("\"transient_retry_count\":0"));
    assert!(ndjson.contains("\"transient_retry_elapsed_ms\":0"));
    assert!(ndjson.contains("\"total_elapsed_ms\":"));
    assert!(ndjson.contains("\"host_device_mem_used_mib\":null"));
    assert!(!ndjson.contains("host_vram_"));

    let wire1 = rx.recv().expect("wire 1");
    let wire2 = rx.recv().expect("wire 2");
    // Both attempts retain the new non-colliding `Retained:` heading and identical StablePrefix.
    assert!(wire1.contains("Retained:\\nPrior orchard crate target is 300 crates."));
    assert!(wire2.contains("Retained:\\nPrior orchard crate target is 300 crates."));
    assert!(wire2.contains("Recovery:"));
    assert!(!wire2.contains("Context:\\nPrior orchard"));
    // Positive control without arbiter lets the forbidden token through (proving non-vacuous guard).
    let unguarded = execute_shadow_llama_public_retained_turn(
        &mut session,
        &mut client,
        None,
        &input,
        ShadowLlamaCallContext {
            provider: &NullContextProvider,
            clearance: minter.mint_public(),
            topology_crc32: pub_crc,
        },
        &mut llm_sink,
    )
    .expect("positive control unguarded turn");
    assert!(unguarded.inference.text.contains("AWS"));
    let _ = rx.recv().expect("wire 3");
    let erase_status = erase_shadow_llama_public_retained_kv_slot(
        &mut session,
        &mut client,
        target,
        0,
        minter.mint_public(),
        pub_crc,
        &mut llm_sink,
    )
    .expect("erase retained kv slot");
    assert_eq!(erase_status, 200);
    let wire4 = rx.recv().expect("wire 4");
    assert!(wire4.starts_with("POST /slots/0?action=erase HTTP/1.1\r\n"));
    reset_shadow_llama_public_retained_session(&mut session, &mut client, None);
    assert_eq!(client.active_public_prefix_digest(), None);
    server.join().expect("server join");
}

#[test]
fn retained_autonomous_eval_tier_zero_logprobs_and_confined_retained_turn_e2e() {
    let (target, rx, server) = spawn_scripted_loopback_server(vec![
        // 1. Public turn with `top_logprobs = 0` + autonomous retained constraint + arbiter enabled.
        concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            "data: {\"id_slot\":0,\"choices\":[{\"index\":0,",
            "\"delta\":{\"content\":\"Cold-chain crate rule applied.\"},",
            "\"finish_reason\":\"stop\"}],\"truncated\":false}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string(),
        // 2. Confined diagnostic turn on native `/completion` with matching `id_slot: 0`.
        concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            "data: {\"content\":\"secret-reply\",\"stop\":true,\"id_slot\":0}\n\n"
        )
        .to_string(),
        // 3. Synchronous `/slots/0?action=erase` for the confined diagnostic turn.
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"
            .to_string(),
    ]);

    let mut client = open_loopback_llama_client(
        LoopbackTransportConfig::default(),
        SidecarClientConfig::new(AxisId::new(0).expect("a")),
        None,
    );
    let mut llm_sink = CoalescingEventRing::<32>::new();
    let bp = compile_bridge_blueprint();
    let mut minter = ClearanceMinter::new(&bp);
    let pub_crc = minter.crc32_for(PUBLIC_SPACE);
    let confined_crc = minter.crc32_for(CONFINED_SPACE);
    let blob_store = MemoryBlobStore::new();
    let backend = WasmDeterministicCryptoBackend;

    let board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("board")
    .with_runtime(build_bridge_runtime(&bp), PUBLIC_SPACE);
    let ret_store = PublicRetainedStore::new(
        0x5245_5402,
        pub_crc,
        "MIT OR Apache-2.0",
        "shadow-llama-auto-e2e",
        RetainedStoreConfig {
            leaf_record_capacity: 2,
            ..RetainedStoreConfig::default()
        },
    )
    .expect("store");
    let conf_ret =
        ConfinedRetainedStore::new(0x5245_5403, [0x42u8; 32], RetainedStoreConfig::default())
            .expect("confined store");
    let mut session = ShadowRetainedSession::new(board, ret_store, Some(conf_ret));
    let _ = session
        .append_public_retained_record(
            RetainedRecordInput {
                span_id: 1,
                epoch: 1,
                scope_key: 7,
                generation: 1,
                kind: RetainedRecordKind::Constraint,
                payload: b"Cold-chain crate cap is 300.",
            },
            &blob_store,
            &backend,
            None,
        )
        .expect("append constraint");
    let _ = session
        .append_public_retained_record(
            RetainedRecordInput {
                span_id: 2,
                epoch: 2,
                scope_key: 0,
                generation: 0,
                kind: RetainedRecordKind::Fact,
                payload: b"Harvest lot B ready.",
            },
            &blob_store,
            &backend,
            None,
        )
        .expect("flush leaf");

    let exp = session
        .expand_public_retained_autonomous(
            4,
            false,
            &blob_store,
            &BaseArtifactPolicy::RequireContentHash,
            &backend,
            &backend,
        )
        .expect("autonomous expand");
    assert_eq!(exp.slots.len(), 2);

    // EvaluationTier BaseVanilla rejects manual overrides while allowing clean autonomous turns.
    assert!(
        EvaluationTier::BaseVanilla
            .validate_turn_inputs(0, 0)
            .is_ok()
    );
    assert_eq!(
        EvaluationTier::BaseVanilla.validate_turn_inputs(1, 0),
        Err(KitError::Llama(LlamaClientError::InvalidRequest))
    );
    assert_eq!(
        EvaluationTier::parse_ascii_label("full_stack"),
        Some(EvaluationTier::FullStack)
    );

    let mut arbiter = PublicStreamArbiter::new(
        default_stream_arbiter_topology().expect("topo"),
        default_stream_arbiter_policy(),
        PublicArbiterSession {
            config: ArbiterConfig::conservative(),
            base_budget: BudgetHint::nominal(1_024, 1_024, 256),
            anchor_locality_sig: 0,
            requests_egress: true,
        },
    )
    .expect("arbiter");
    let mut input = ShadowLlamaTurnInput::new_chat(
        target,
        PublicText::new("local"),
        PublicText::new("Confirm crate cap."),
    );
    input.request.top_logprobs = 0;
    input.commit_runtime = true;
    input.retained_slots = exp.slots;

    let outcome = execute_shadow_llama_public_retained_turn(
        &mut session,
        &mut client,
        Some(&mut arbiter),
        &input,
        ShadowLlamaCallContext {
            provider: &NullContextProvider,
            clearance: minter.mint_public(),
            topology_crc32: pub_crc,
        },
        &mut llm_sink,
    )
    .expect("top_logprobs=0 arbitrated turn");
    assert_eq!(outcome.inference.text, "Cold-chain crate rule applied.");
    assert_eq!(
        outcome.inference.server_timings.and_then(|t| t.truncated),
        Some(false)
    );
    let ndjson = format_unified_llama_turn_ndjson(
        &UnifiedLlamaTurnTelemetry::new(&outcome).with_evaluation_tier(EvaluationTier::BaseVanilla),
    );
    assert!(ndjson.contains("\"evaluation_tier\":\"base_vanilla\""));
    assert!(ndjson.contains("\"server_truncated\":false"));
    let wire1 = rx.recv().expect("wire1");
    assert!(!wire1.contains("\"logprobs\":true"));

    let rep = verify_board_level1_replay(&bp, session.board()).expect("verify replay");
    assert!(rep.deterministic_match);

    // Confined retained diagnostic turn succeeds with verified slot erasure, then fails closed
    // once broadcast lockout is latched.
    let mut conf_req = LoopbackConfinedRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        ConfinedText::new("CANARY_DIAG_SECRET"),
    );
    conf_req.dedicated_slot_id = Some(0);
    conf_req.top_logprobs = 0;
    let mut conf_sig = ObservationSignal::unobserved(0x7777);
    conf_sig.policy_tag = POLICY_TAG_SECRET;
    let conf_spec = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 1,
            read: 1,
            write: 0,
        },
        signal: conf_sig,
        base_cost: 8,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let (_plan, conf_res) = execute_shadow_llama_confined_retained_turn(
        &mut session,
        &mut client,
        ShadowLlamaConfinedInput {
            root_spec: &conf_spec,
            children: &[],
            request: &conf_req,
            commit_target: None,
            now_unix_sec: 1_500,
        },
        ShadowLlamaCallContext {
            provider: &NullContextProvider,
            clearance: minter.mint_confined(),
            topology_crc32: confined_crc,
        },
        &mut llm_sink,
    )
    .expect("confined retained diag turn");
    assert!(!conf_res.kv_tainted_by_confined);
    let _ = rx.recv().expect("wire2");
    let wire3 = rx.recv().expect("wire3");
    assert!(wire3.starts_with("POST /slots/0?action=erase HTTP/1.1\r\n"));

    let _lock = session.lock_broadcast_irreversible();
    let locked_err = execute_shadow_llama_confined_retained_turn(
        &mut session,
        &mut client,
        ShadowLlamaConfinedInput {
            root_spec: &conf_spec,
            children: &[],
            request: &conf_req,
            commit_target: None,
            now_unix_sec: 1_501,
        },
        ShadowLlamaCallContext {
            provider: &NullContextProvider,
            clearance: minter.mint_confined(),
            topology_crc32: confined_crc,
        },
        &mut llm_sink,
    )
    .expect_err("broadcast lockout must block confined retained turn");
    assert_eq!(
        locked_err,
        KitError::Retained(RetainedStoreError::BroadcastLockoutActive)
    );
    server.join().expect("server join");
}
