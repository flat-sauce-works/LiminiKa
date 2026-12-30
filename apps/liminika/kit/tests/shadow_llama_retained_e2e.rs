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

use std::collections::VecDeque;

use liminika_kit::{
    KitError, ShadowAblationStage, ShadowCompositeBoard, ShadowLlamaCallContext,
    ShadowLlamaConfinedInput, ShadowRetainedSession, WasmDeterministicCryptoBackend,
    execute_shadow_llama_confined_retained_turn, execute_shadow_llama_confined_turn,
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
use liminika_platform_net::LoopbackEndpoint;
use liminika_runtime::{
    Action, AgeEpochs, AxisId, BaseArtifactPolicy, Clearance, ConfinedRetainedStore, DecayUnitSec,
    EgressPermit, JunctionMatchInfo, KernelInput, LACUNA_CODE_EXTERIOR, LoopbackCleanupPermit,
    MemoryBlobStore, NoopStateStore, POLICY_TAG_SECRET, PortObservation, PublicRetainedStore,
    Q7_MAX, RetainedRecordInput, RetainedRecordKind, RetainedStoreConfig, RetainedStoreError,
    Runtime, ScopeFrame, ScopeMasks, SpaceId, StaticTelemetrySource, StepBudget, StepRequest,
    WallClockSec, compile_spec_to_blueprint, default_runtime_bounds, default_runtime_residual,
};
use liminika_shadow::{ExpansionPolicy, LocalFrameSpec, NullContextProvider, ObservationSignal};
use liminika_spec::parse_and_validate_lmnk;

const RETAINED_E2E_BLUEPRINT: &str = r#"// name: retained_e2e.lmnk
// SPDX-License-Identifier: MIT OR Apache-2.0

lmnk 1.0

space root_public {
    cadence = 1h

    port anchor_port {
        slot = 0
        role = anchor
        tags = pinned_guard
        restrict = pinned
    }

    port pub_port {
        slot = 1
        role = subspace
        restrict = pinned
    }

    port egress_port {
        slot = 2
        role = subspace
        tags = egress_sink
    }

    port local_port {
        slot = 3
        role = subspace
    }

    lane public_egress {
        ports = anchor_port | pub_port | egress_port
        required = anchor_port | egress_port
        bypass_ok = true
        egress_path = true
    }
}

space confined_local {
    parents = root_public:local_port
    zone = confined
    tags = secret
    cadence = 10m
}
"#;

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

struct TestMint {
    rt: Runtime,
    public_id: SpaceId,
    confined_id: SpaceId,
    public_crc: u32,
    confined_crc: u32,
    tick: u64,
}

impl TestMint {
    fn new() -> Self {
        let ast = parse_and_validate_lmnk(RETAINED_E2E_BLUEPRINT).expect("ast");
        let bp = compile_spec_to_blueprint(
            &ast,
            "retained_e2e.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("bp");
        let rt = Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            8,
            DecayUnitSec::DISABLED,
            WallClockSec::new(1_000),
        )
        .expect("rt");
        let public_id = SpaceId(0);
        let confined_id = SpaceId(1);
        let public_crc = rt.graph().node(public_id).expect("pub").topology_crc32;
        let confined_crc = rt.graph().node(confined_id).expect("conf").topology_crc32;
        Self {
            rt,
            public_id,
            confined_id,
            public_crc,
            confined_crc,
            tick: 1_000,
        }
    }

    fn mint_action(&mut self, space: SpaceId) -> Clearance<Action, JunctionMatchInfo> {
        self.tick += 1;
        let node = *self.rt.graph().node(space).expect("space node");
        let sig = node.locality_sig_hint;
        let mut ki = KernelInput::empty();
        ki.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b0111,
            read: 0b0111,
            write: 0b0111,
        });
        for obs in ki.observations.iter_mut().take(3) {
            *obs = PortObservation {
                locality_sig: sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_EXTERIOR,
                policy_tag: 0,
                restrict_mask: 0,
                conflict_q7: 64,
                deficit_q7: 0,
                confidence_q7: Q7_MAX,
                obs_flags: 0,
                age_epochs: AgeEpochs::ZERO,
                reserved: 0,
            };
        }
        let telemetry = StaticTelemetrySource::new([1_024, 1_024]);
        let mut budget = StepBudget::new(8);
        let mut out = self
            .rt
            .step_space(
                StepRequest {
                    focus_id: space,
                    base_input: &ki,
                    query_sig: sig,
                    telemetry: &telemetry,
                    hop_budget: &mut budget,
                    now_unix_sec: WallClockSec::new(self.tick),
                },
                None,
            )
            .expect("step");
        out.decision
            .junctions
            .primary_action_clearance
            .take()
            .expect("action clearance")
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
    let mut mint = TestMint::new();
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
        mint.mint_action(mint.confined_id),
        mint.confined_crc,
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
        mint.mint_action(mint.confined_id),
        mint.confined_crc,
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
    let ast = parse_and_validate_lmnk(RETAINED_E2E_BLUEPRINT).expect("ast");
    let bp = compile_spec_to_blueprint(
        &ast,
        "retained_e2e.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("bp");
    let rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        WallClockSec::new(2_000),
    )
    .expect("rt");
    let sess_board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("sess board")
    .with_runtime(rt, SpaceId(0));
    let pub_store = PublicRetainedStore::new(
        0x5101,
        mint.public_crc,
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
            clearance: mint.mint_action(mint.confined_id),
            topology_crc32: mint.confined_crc,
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
            clearance: mint.mint_action(mint.confined_id),
            topology_crc32: mint.confined_crc,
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
            clearance: mint.mint_action(mint.confined_id),
            topology_crc32: mint.confined_crc,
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
            clearance: mint.mint_action(mint.confined_id),
            topology_crc32: mint.confined_crc,
        },
        &mut llm_sink,
    )
    .expect_err("simulated read timeout must fail");
    assert_eq!(err_res, KitError::Llama(LlamaClientError::ReadTimeout));
    assert_eq!(live_client.transport().last_attempt_elapsed_ms(), 0);

    // External lockout (swapping in a broadcast-locked Runtime via replace_runtime) immediately
    // drops/scrubs confined_zone and blocks subsequent confined retained turns.
    let mut locked_rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        WallClockSec::new(3_000),
    )
    .expect("locked rt");
    let _ = locked_rt.lock_broadcast_profile();
    session.replace_runtime(Some((locked_rt, SpaceId(0))));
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
            clearance: mint.mint_action(mint.confined_id),
            topology_crc32: mint.confined_crc,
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
    let mut mint = TestMint::new();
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
            mint.mint_action(mint.public_id),
            mint.public_crc,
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
        mint.mint_action(mint.public_id),
        mint.public_crc,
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
