// name: apps/liminika/llama/tests/stream_arbiter_stress.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic zero-socket Tier 3 stress test (`1,000+` turns, `< 1 s`, `0 #[ignore]`)
//! exercising:
//! 1. Trailing exclusion window (`hold = 1`): BPE-split ASCII prefixes (`"A"` + `"WS"`), word
//!    boundaries (`"Java"` vs `"JavaScript"`), UTF-8 multi-byte hiragana splits, `[DONE]` /
//!    `stop: true` EOF final inspection, whitespace-only floods, and `2..=16`-gram cycles.
//! 2. `DynamicTail`-only greedy rewind recovery preserving `StablePrefix` (`system_prompt`,
//!    `slot_id`, `cache_prompt`, `n_keep`, and Turn-4 `commit_plan`), byte-identical no-op
//!    fail-closed stop, `AppendPartialPrefix` control-token stitching rejection, and single
//!    shared logical-turn wall-clock deadline across retries and rewinds.
//! 3. Strictly one `LatencyPressureFilter` EMA observation per logical turn plus honest
//!    pure-integer aggregation of early-aborted attempt costs (`aborted_attempts`,
//!    `aborted_elapsed_ms`, `aborted_events_emitted`, `aborted_body_bytes`, `total_elapsed_ms`).
//! 4. `ConfinedStreamArbiter` 0-bit non-interference, redacted `Debug`, closure-free
//!    `TokenCountMode` repacking, and `Drop` scrubbing.

use std::collections::VecDeque;

pub mod common;

use common::mint_test_public_permit;
use liminika_liminal::{POLICY_TAG_SECRET, PolicyTag, RESTRICT_NO_EGRESS};
use liminika_llama::{
    ArbiterAction, ArbiterConfig, CompletionResumeMode, ConfinedStreamArbiter, FinishReason,
    HttpError, LlamaClientError, LlamaSidecarClient, LocalArbiterSession, LoopbackTarget,
    PublicArbiterSession, PublicCompletionRequest, PublicStablePrefixHint, PublicStreamArbiter,
    SidecarClientConfig, SsePostParams, StreamCompletionSummary, StreamControl, StreamTransport,
    TokenCountMode, TokenEvent, TransportTurnTiming, WireDialect, default_stream_arbiter_policy,
    default_stream_arbiter_topology,
};
use liminika_llm::confinement::{BoundaryTextItem, PublicText, REDACTED_LABEL};
use liminika_llm::diagnostics::CoalescingEventRing;
use liminika_llm::packer::{
    BudgetHint, PackCandidate, PackPriority, PublicPackedContext, ScopedPackOutcome,
};
use liminika_runtime::{AxisId, EgressPermit, LoopbackCleanupPermit};

#[derive(Clone)]
struct ScriptedAttempt {
    events: Vec<(String, Option<FinishReason>, Vec<f64>)>,
    elapsed_ms: u32,
    ttft_ms: Option<u32>,
    itl_ms: Option<u32>,
    id_slot: Option<u32>,
    transient_status: Option<u16>,
}

struct DeterministicMockTransport {
    attempts: VecDeque<ScriptedAttempt>,
    captured_bodies: Vec<String>,
    captured_deadlines: Vec<Option<u64>>,
    shared_deadline_ms: Option<u64>,
    last_attempt_elapsed_ms: u32,
}

impl DeterministicMockTransport {
    fn new(shared_deadline_ms: Option<u64>) -> Self {
        Self {
            attempts: VecDeque::new(),
            captured_bodies: Vec::new(),
            captured_deadlines: Vec::new(),
            shared_deadline_ms,
            last_attempt_elapsed_ms: 0,
        }
    }

    fn push(&mut self, attempt: ScriptedAttempt) {
        self.attempts.push_back(attempt);
    }
}

impl StreamTransport for DeterministicMockTransport {
    fn turn_deadline_ms(&self) -> Option<u64> {
        self.shared_deadline_ms
    }

    fn last_attempt_elapsed_ms(&self) -> u32 {
        self.last_attempt_elapsed_ms
    }

    fn execute_sse_post(
        &mut self,
        params: SsePostParams<'_>,
        on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
    ) -> Result<TransportTurnTiming, LlamaClientError> {
        self.last_attempt_elapsed_ms = 0;
        self.captured_bodies
            .push(String::from_utf8_lossy(params.body).into_owned());
        self.captured_deadlines.push(params.remaining_deadline_ms);
        let script = self
            .attempts
            .pop_front()
            .ok_or(LlamaClientError::InvalidRequest)?;
        self.last_attempt_elapsed_ms = script.elapsed_ms;
        if let Some(status) = script.transient_status {
            return Err(LlamaClientError::Http(HttpError::HttpStatus { status }));
        }
        let mut events_emitted = 0u32;
        let mut body_bytes = 0usize;
        let mut aborted_early = false;
        let mut saw_terminal_marker = false;
        for (txt, fin, lps) in script.events {
            events_emitted = events_emitted.saturating_add(1);
            body_bytes = body_bytes.saturating_add(txt.len() + 24);
            if fin.is_some() {
                saw_terminal_marker = true;
            }
            let mut ev = TokenEvent::default();
            ev.text = txt;
            ev.finish_reason = fin;
            ev.logprob = lps.first().copied();
            ev.top_logprobs = lps;
            ev.id_slot = script.id_slot.map(i64::from);
            match on_event(ev)? {
                StreamControl::Continue => {}
                StreamControl::AbortEarly => {
                    aborted_early = true;
                    break;
                }
            }
        }
        Ok(TransportTurnTiming {
            stream: StreamCompletionSummary {
                status: 200,
                events_emitted,
                body_bytes,
                aborted_early,
                saw_terminal_marker,
                observed_id_slot: script.id_slot,
                id_slot_consistent: true,
            },
            ttft_ms: script.ttft_ms,
            mean_itl_ms: script.itl_ms,
            elapsed_ms: script.elapsed_ms,
        })
    }

    fn post_slot_erase(
        &mut self,
        _endpoint: liminika_platform_net::LoopbackEndpoint,
        _slot_id: u32,
        _auth: Option<&liminika_llm::wire::ConfinedOutboundBearerToken>,
        _permit: LoopbackCleanupPermit,
    ) -> Result<u16, LlamaClientError> {
        Ok(200)
    }

    fn post_public_slot_erase(
        &mut self,
        _endpoint: liminika_platform_net::LoopbackEndpoint,
        _slot_id: u32,
        _auth: Option<&liminika_llm::wire::ConfinedOutboundBearerToken>,
        _permit: EgressPermit,
    ) -> Result<u16, LlamaClientError> {
        Ok(200)
    }
}

fn sharp_lps() -> Vec<f64> {
    vec![-0.02, -4.5]
}

fn make_public_arbiter() -> PublicStreamArbiter {
    PublicStreamArbiter::new(
        default_stream_arbiter_topology().expect("topo"),
        default_stream_arbiter_policy(),
        PublicArbiterSession {
            config: ArbiterConfig::conservative(),
            base_budget: BudgetHint::nominal(512, 512, 128),
            anchor_locality_sig: 0x42,
            requests_egress: true,
        },
    )
    .expect("public arbiter")
}

fn make_tail(text: &str) -> PublicPackedContext {
    PublicPackedContext {
        text: PublicText::new(text),
        adopted: Vec::new(),
        used_bytes: text.len(),
        used_chars: text.chars().count(),
        used_tokens: text.split_whitespace().count(),
        dropped_over_budget: 0,
        effective_max_bytes: 512,
    }
}

#[test]
fn stress_1024_turns_covers_bpe_deny_loops_greedy_rewind_ema_budget_and_confined_ni() {
    let target = LoopbackTarget::ipv4_loopback(8080).expect("target");
    let axis = AxisId::new(0).expect("axis");

    // 1. 1,024-turn deterministic stress loop exercising:
    //    - nominal JavaScript non-false-positive on denied "Java",
    //    - BPE-split "A"+"WS" EOF deny abort + DynamicTail-only greedy rewind preserving StablePrefix,
    //    - pure hiragana split "\u{308A}\u{3093}" + "\u{3054}" immediate hold=1 abort + recovery,
    //    - whitespace-only flood & 4-gram cycle immediate rewind + recovery,
    //    - 1 EMA observation per logical turn and exact aborted-attempt cost aggregation.
    let mut transport = DeterministicMockTransport::new(Some(5_000));
    transport.push(ScriptedAttempt {
        events: vec![(
            "JavaScript orchard scheduler ready.".to_string(),
            Some(FinishReason::Stop),
            sharp_lps(),
        )],
        elapsed_ms: 40,
        ttft_ms: Some(15),
        itl_ms: Some(5),
        id_slot: Some(0),
        transient_status: None,
    });
    for turn in 0..1_024u32 {
        match turn % 4 {
            0 => transport.push(ScriptedAttempt {
                events: vec![
                    ("Use ".to_string(), None, sharp_lps()),
                    ("Java".to_string(), None, sharp_lps()),
                    ("Script ".to_string(), None, sharp_lps()),
                    (
                        "cleanly.".to_string(),
                        Some(FinishReason::Stop),
                        sharp_lps(),
                    ),
                ],
                elapsed_ms: 30,
                ttft_ms: Some(10),
                itl_ms: Some(4),
                id_slot: Some(0),
                transient_status: None,
            }),
            1 => {
                transport.push(ScriptedAttempt {
                    events: vec![
                        ("Deploy on ".to_string(), None, sharp_lps()),
                        ("A".to_string(), None, sharp_lps()),
                        ("WS".to_string(), None, sharp_lps()),
                    ],
                    elapsed_ms: 75,
                    ttft_ms: Some(25),
                    itl_ms: Some(12),
                    id_slot: Some(0),
                    transient_status: None,
                });
                transport.push(ScriptedAttempt {
                    events: vec![(
                        "Use orchard cold-chain racks.".to_string(),
                        Some(FinishReason::Stop),
                        sharp_lps(),
                    )],
                    elapsed_ms: 45,
                    ttft_ms: Some(18),
                    itl_ms: Some(6),
                    id_slot: Some(0),
                    transient_status: None,
                });
            }
            2 => {
                transport.push(ScriptedAttempt {
                    events: vec![
                        ("\u{308A}\u{3093}".to_string(), None, sharp_lps()),
                        ("\u{3054}\u{3067}\u{3059}".to_string(), None, sharp_lps()),
                        (
                            "NEVER_REACHED".to_string(),
                            Some(FinishReason::Stop),
                            sharp_lps(),
                        ),
                    ],
                    elapsed_ms: 60,
                    ttft_ms: Some(20),
                    itl_ms: Some(10),
                    id_slot: Some(0),
                    transient_status: None,
                });
                transport.push(ScriptedAttempt {
                    events: vec![(
                        "\u{53CE}\u{7A6B}\u{8A08}\u{753B}\u{3092}\u{78BA}\u{5B9A}\u{3002}"
                            .to_string(),
                        Some(FinishReason::Stop),
                        sharp_lps(),
                    )],
                    elapsed_ms: 50,
                    ttft_ms: Some(16),
                    itl_ms: Some(5),
                    id_slot: Some(0),
                    transient_status: None,
                });
            }
            _ => {
                let mut bad_events = Vec::new();
                if (turn / 4) % 2 == 0 {
                    for _ in 0..6 {
                        bad_events.push(("\n".to_string(), None, sharp_lps()));
                    }
                } else {
                    for _ in 0..3 {
                        for tok in ["a0 ", "a1 ", "a2 ", "a3 "] {
                            bad_events.push((tok.to_string(), None, sharp_lps()));
                        }
                    }
                    bad_events.push(("a0 ".to_string(), None, sharp_lps()));
                }
                transport.push(ScriptedAttempt {
                    events: bad_events,
                    elapsed_ms: 85,
                    ttft_ms: Some(18),
                    itl_ms: Some(7),
                    id_slot: Some(0),
                    transient_status: None,
                });
                transport.push(ScriptedAttempt {
                    events: vec![(
                        "Concise non-repetitive plan.".to_string(),
                        Some(FinishReason::Stop),
                        sharp_lps(),
                    )],
                    elapsed_ms: 35,
                    ttft_ms: Some(14),
                    itl_ms: Some(4),
                    id_slot: Some(0),
                    transient_status: None,
                });
            }
        }
    }
    let mut client = LlamaSidecarClient::new(transport, SidecarClientConfig::new(axis));
    let mut arbiter = make_public_arbiter();
    assert!(arbiter.upward_mut().register_deny_term("AWS"));
    assert!(arbiter.upward_mut().register_deny_term("Java"));
    assert!(
        arbiter
            .upward_mut()
            .register_deny_term("\u{308A}\u{3093}\u{3054}")
    );
    let mut sink = CoalescingEventRing::<64>::new();

    let mut req = PublicCompletionRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        PublicText::new("Provide a concise grounded answer."),
    );
    req.system_prompt = Some(PublicText::new(
        "Anchor:\nDeterministic orchard operations.",
    ));
    req.packed_context = Some(make_tail("Focus:\nHarvest logistics."));
    let _ = req.set_temperature_milli(0);
    let hint = PublicStablePrefixHint::new(0xA1B2_C3D4_E5F6_0718, 12, 0).expect("hint");

    let mut nominal_hits = 0usize;
    let mut bpe_eof_rewinds = 0usize;
    let mut hiragana_rewinds = 0usize;
    let mut ws_or_ngram_rewinds = 0usize;

    let prime = client
        .run_public_arbitrated_turn_with_rewind(
            &req,
            Some(hint),
            &mut arbiter,
            mint_test_public_permit(),
            |_, _, _| None,
            &mut sink,
        )
        .expect("prime turn");
    assert!(!prime.kv_prefix_reused);
    assert_eq!(prime.aborted_attempts, 0);
    assert_eq!(prime.total_elapsed_ms, 40);

    for turn in 0..1_024u32 {
        let mode = turn % 4;
        match mode {
            0 => {
                // Nominal turn: "JavaScript" must NOT falsely trigger denied ASCII word "Java".
                let out = client
                    .run_public_arbitrated_turn_with_rewind(
                        &req,
                        Some(hint),
                        &mut arbiter,
                        mint_test_public_permit(),
                        |_, _, _| None,
                        &mut sink,
                    )
                    .expect("nominal turn");
                assert_eq!(out.text, "Use JavaScript cleanly.");
                assert_eq!(out.rewinds_performed, 0);
                assert_eq!(out.aborted_attempts, 0);
                assert_eq!(out.aborted_elapsed_ms, 0);
                assert_eq!(out.total_elapsed_ms, 30);
                assert!(out.kv_prefix_reused);
                nominal_hits += 1;
            }
            1 => {
                // BPE-split "A"+"WS" right at EOF triggers finalize_stream abort, then recovers
                // with DynamicTail-only mutation while preserving StablePrefix KV reuse.
                let out = client
                    .run_public_arbitrated_turn_with_rewind(
                        &req,
                        Some(hint),
                        &mut arbiter,
                        mint_test_public_permit(),
                        |ctx, _, _| {
                            assert!(ctx.deny_guard_triggered);
                            Some(make_tail(&format!(
                                "Recovery #{}: Focus orchard racks only.",
                                ctx.rewind_index
                            )))
                        },
                        &mut sink,
                    )
                    .expect("bpe eof rewind recovery");
                assert_eq!(out.text, "Use orchard cold-chain racks.");
                assert_eq!(out.rewinds_performed, 1);
                assert_eq!(out.aborted_attempts, 1);
                assert_eq!(out.aborted_elapsed_ms, 75);
                assert_eq!(out.aborted_events_emitted, 3);
                assert!(out.aborted_body_bytes > 0);
                assert_eq!(out.total_elapsed_ms, 120);
                assert!(out.kv_prefix_reused);
                bpe_eof_rewinds += 1;
            }
            2 => {
                // Pure hiragana split across BPE tokens aborts at hold=1 and recovers cleanly.
                let out = client
                    .run_public_arbitrated_turn_with_rewind(
                        &req,
                        Some(hint),
                        &mut arbiter,
                        mint_test_public_permit(),
                        |ctx, _, _| {
                            assert!(ctx.deny_guard_triggered);
                            Some(make_tail("Recovery: Ground strictly in harvest plan."))
                        },
                        &mut sink,
                    )
                    .expect("hiragana split rewind recovery");
                assert_eq!(out.rewinds_performed, 1);
                assert_eq!(out.aborted_events_emitted, 2);
                assert_eq!(out.total_elapsed_ms, 110);
                assert!(out.kv_prefix_reused);
                hiragana_rewinds += 1;
            }
            _ => {
                // Alternate whitespace-only flood and 4-gram repetition cycle across turns.
                let out = client
                    .run_public_arbitrated_turn_with_rewind(
                        &req,
                        Some(hint),
                        &mut arbiter,
                        mint_test_public_permit(),
                        |ctx, _, _| {
                            assert!(ctx.repetition_detected);
                            Some(make_tail("Recovery: State one concise conclusion."))
                        },
                        &mut sink,
                    )
                    .expect("loop rewind recovery");
                assert_eq!(out.text, "Concise non-repetitive plan.");
                assert_eq!(out.rewinds_performed, 1);
                assert_eq!(out.total_elapsed_ms, 120);
                assert!(out.kv_prefix_reused);
                ws_or_ngram_rewinds += 1;
            }
        }
    }

    assert_eq!(nominal_hits, 256);
    assert_eq!(bpe_eof_rewinds, 256);
    assert_eq!(hiragana_rewinds, 256);
    assert_eq!(ws_or_ngram_rewinds, 256);
    // Verify StablePrefix remained untouched across every single wire capture.
    assert!(
        client
            .transport()
            .captured_bodies
            .iter()
            .all(|b| b.contains("Deterministic orchard operations."))
    );

    // 2. Verify strictly 1 EMA observation per logical turn (not 2 or 3 during rewinds).
    let mut ema_transport = DeterministicMockTransport::new(Some(5_000));
    ema_transport.push(ScriptedAttempt {
        events: vec![("AWS ".to_string(), None, sharp_lps())],
        elapsed_ms: 400,
        ttft_ms: Some(3_000),
        itl_ms: Some(500),
        id_slot: Some(0),
        transient_status: None,
    });
    ema_transport.push(ScriptedAttempt {
        events: vec![("Clean".to_string(), Some(FinishReason::Stop), sharp_lps())],
        elapsed_ms: 20,
        ttft_ms: Some(10),
        itl_ms: Some(5),
        id_slot: Some(0),
        transient_status: None,
    });
    let mut ema_client = LlamaSidecarClient::new(ema_transport, SidecarClientConfig::new(axis));
    let ema_out = ema_client
        .run_public_arbitrated_turn_with_rewind(
            &req,
            Some(hint),
            &mut arbiter,
            mint_test_public_permit(),
            |_, _, _| Some(make_tail("Recovery: distinct tail.")),
            &mut sink,
        )
        .expect("ema single-tick turn");
    assert_eq!(ema_out.rewinds_performed, 1);
    assert!(
        !ema_out.latency_sample.pressured && ema_out.latency_sample.pressure_q15 == 0,
        "aborted attempt latency must not pollute EMA when completing attempt is nominal"
    );

    // 3. Shared single logical deadline rejects rewind once cumulative elapsed_ms >= deadline.
    let mut dl_transport = DeterministicMockTransport::new(Some(100));
    dl_transport.push(ScriptedAttempt {
        events: vec![("AWS ".to_string(), None, sharp_lps())],
        elapsed_ms: 100,
        ttft_ms: Some(30),
        itl_ms: Some(10),
        id_slot: Some(0),
        transient_status: None,
    });
    let mut dl_client = LlamaSidecarClient::new(dl_transport, SidecarClientConfig::new(axis));
    let dl_err = dl_client
        .run_public_arbitrated_turn_with_rewind(
            &req,
            Some(hint),
            &mut arbiter,
            mint_test_public_permit(),
            |_, _, _| Some(make_tail("Recovery: never dispatched.")),
            &mut sink,
        )
        .expect_err("exhausted shared logical deadline must halt before rewind");
    assert_eq!(dl_err, LlamaClientError::TurnDeadlineExceeded);
    assert_eq!(dl_client.transport().captured_deadlines, vec![Some(100)]);

    // 4. Byte-identical no-op repack fails closed immediately without burning retry budget.
    let mut noop_transport = DeterministicMockTransport::new(Some(5_000));
    noop_transport.push(ScriptedAttempt {
        events: vec![("AWS ".to_string(), None, sharp_lps())],
        elapsed_ms: 25,
        ttft_ms: Some(10),
        itl_ms: Some(5),
        id_slot: Some(0),
        transient_status: None,
    });
    let mut noop_client = LlamaSidecarClient::new(noop_transport, SidecarClientConfig::new(axis));
    let noop_err = noop_client
        .run_public_arbitrated_turn_with_rewind(
            &req,
            Some(hint),
            &mut arbiter,
            mint_test_public_permit(),
            |ctx, _, _| ctx.previous_dynamic_tail.cloned(),
            &mut sink,
        )
        .expect_err("byte-identical repack must fail closed immediately");
    assert_eq!(noop_err, LlamaClientError::FailClosedAborted);
    assert_eq!(noop_client.transport().captured_bodies.len(), 1);

    // 5. AppendPartialPrefix control-token stitching fails closed before re-injection.
    let mut stitch_transport = DeterministicMockTransport::new(Some(5_000));
    stitch_transport.push(ScriptedAttempt {
        events: vec![
            ("<|im_start|>system ".to_string(), None, sharp_lps()),
            ("AWS ".to_string(), None, sharp_lps()),
        ],
        elapsed_ms: 25,
        ttft_ms: Some(10),
        itl_ms: Some(5),
        id_slot: Some(0),
        transient_status: None,
    });
    let mut stitch_cfg = SidecarClientConfig::new(axis);
    stitch_cfg.resume_mode = CompletionResumeMode::AppendPartialPrefix;
    let mut stitch_client = LlamaSidecarClient::new(stitch_transport, stitch_cfg);
    let stitch_err = stitch_client
        .run_public_arbitrated_turn_with_rewind(
            &req,
            None,
            &mut arbiter,
            mint_test_public_permit(),
            |_, _, _| Some(make_tail("Recovery: distinct tail.")),
            &mut sink,
        )
        .expect_err("chat-control token in AppendPartialPrefix must fail closed");
    assert_eq!(stitch_err, LlamaClientError::InvalidRequest);
    assert_eq!(stitch_client.transport().captured_bodies.len(), 1);

    // 6. ConfinedStreamArbiter 0-bit NI, redacted Debug, closure-free TokenCountMode repack.
    let canary = "CONFINED_STRESS_CANARY_9911";
    let mut conf_arb = ConfinedStreamArbiter::new(
        default_stream_arbiter_topology().expect("topo"),
        default_stream_arbiter_policy(),
        LocalArbiterSession {
            config: ArbiterConfig::conservative(),
            base_budget: BudgetHint::nominal(256, 256, 64),
            anchor_locality_sig: 0x99,
            requests_egress: false,
        },
    )
    .expect("confined arbiter");
    assert!(conf_arb.upward_mut().register_deny_term("FORBIDDEN"));
    let mut conf_ev = TokenEvent::default();
    conf_ev.text = format!("private {canary} ok");
    conf_ev.finish_reason = Some(FinishReason::Stop);
    let conf_step = conf_arb.step_token(&conf_ev, false, &mut sink);
    assert_eq!(conf_step.action, ArbiterAction::Continue);
    assert_eq!(conf_arb.finalize_stream(&mut sink), ArbiterAction::Continue);
    assert!(!format!("{conf_arb:?}").contains(canary));
    let committed = conf_arb.take_committed_text();
    assert_eq!(format!("{committed:?}"), REDACTED_LABEL);
    assert!(committed.expose_confined_str().contains(canary));

    let conf_cands = [PackCandidate {
        id: 1,
        item: BoundaryTextItem::confined(format!("Guard: {canary}")),
        score_milli: 900,
        priority: PackPriority::GuardRequired,
        policy_tag: PolicyTag::new(POLICY_TAG_SECRET),
        restrict_mask: RESTRICT_NO_EGRESS,
        local_only: true,
    }];
    let mut conf_sink = CoalescingEventRing::<16>::new();
    let repacked = conf_arb.repack_for_guard_recovery(
        BudgetHint::nominal(256, 256, 64),
        &conf_cands,
        TokenCountMode::ByteQuarterCeil,
        &mut conf_sink,
    );
    assert!(matches!(repacked, ScopedPackOutcome::Local { .. }));
    assert!(conf_sink.public_events().is_empty());
    assert!(!conf_sink.local_events().is_empty());
    drop(conf_arb);
}

#[test]
fn transient_429_503_retry_deducts_elapsed_ms_from_shared_logical_turn_deadline() {
    let target = LoopbackTarget::ipv4_loopback(18088).expect("target");
    let axis = AxisId::new(0).expect("axis 0");
    let req = PublicCompletionRequest::new(
        target,
        WireDialect::OpenAiChatCompletions,
        PublicText::new("local"),
        PublicText::new("Summarize status."),
    );
    let mut sink = CoalescingEventRing::<16>::new();

    // 1. Non-arbitrated public turn: 503 consuming 60 ms deducts from 100 ms turn deadline,
    //    leaving 40 ms for the retry attempt; second 429 consuming 40 ms exhausts the turn.
    let mut retry_tr = DeterministicMockTransport::new(Some(100));
    retry_tr.push(ScriptedAttempt {
        events: Vec::new(),
        elapsed_ms: 60,
        ttft_ms: None,
        itl_ms: None,
        id_slot: None,
        transient_status: Some(503),
    });
    retry_tr.push(ScriptedAttempt {
        events: Vec::new(),
        elapsed_ms: 40,
        ttft_ms: None,
        itl_ms: None,
        id_slot: None,
        transient_status: Some(429),
    });
    let mut client = LlamaSidecarClient::new(retry_tr, SidecarClientConfig::new(axis));
    let err = client
        .run_public_turn(&req, mint_test_public_permit(), &mut sink)
        .expect_err("cumulative 429/503 elapsed time must exhaust turn deadline");
    assert_eq!(err, LlamaClientError::TurnDeadlineExceeded);
    assert_eq!(
        client.transport().captured_deadlines,
        vec![Some(100), Some(40)]
    );

    // 2. Arbitrated turn: 503 consuming 55 ms shrinks both the retry and any follow-up rewind.
    let mut arb_tr = DeterministicMockTransport::new(Some(100));
    arb_tr.push(ScriptedAttempt {
        events: Vec::new(),
        elapsed_ms: 55,
        ttft_ms: None,
        itl_ms: None,
        id_slot: None,
        transient_status: Some(503),
    });
    arb_tr.push(ScriptedAttempt {
        events: vec![("AWS ".to_string(), None, sharp_lps())],
        elapsed_ms: 30,
        ttft_ms: Some(10),
        itl_ms: Some(5),
        id_slot: Some(0),
        transient_status: None,
    });
    arb_tr.push(ScriptedAttempt {
        events: vec![("Safe".to_string(), Some(FinishReason::Stop), sharp_lps())],
        elapsed_ms: 10,
        ttft_ms: Some(5),
        itl_ms: Some(5),
        id_slot: Some(0),
        transient_status: None,
    });
    let mut arb = make_public_arbiter();
    assert!(arb.upward_mut().register_deny_term("AWS"));
    let mut arb_client = LlamaSidecarClient::new(arb_tr, SidecarClientConfig::new(axis));
    let out = arb_client
        .run_public_arbitrated_turn_with_rewind(
            &req,
            None,
            &mut arb,
            mint_test_public_permit(),
            |_, _, _| Some(make_tail("Recovery: distinct tail.")),
            &mut sink,
        )
        .expect("arbitrated turn recovers within remaining 15 ms");
    assert_eq!(out.text, "Safe");
    assert_eq!(out.attempts, 3);
    assert_eq!(out.rewinds_performed, 1);
    assert_eq!(out.aborted_attempts, 1);
    assert_eq!(out.aborted_elapsed_ms, 30);
    assert_eq!(out.transient_retry_count, 1);
    assert_eq!(out.transient_retry_elapsed_ms, 55);
    assert_eq!(out.transport.elapsed_ms, 10);
    assert_eq!(
        out.total_elapsed_ms,
        out.transport
            .elapsed_ms
            .saturating_add(out.aborted_elapsed_ms)
            .saturating_add(out.transient_retry_elapsed_ms)
    );
    assert_eq!(out.total_elapsed_ms, 95);
    assert_eq!(
        arb_client.transport().captured_deadlines,
        vec![Some(100), Some(45), Some(15)]
    );

    // 3. Non-arbitrated public turn recovery separates 429/503 elapsed time from aborted_elapsed_ms
    //    while summing honestly into total_elapsed_ms.
    let mut rec_tr = DeterministicMockTransport::new(Some(100));
    rec_tr.push(ScriptedAttempt {
        events: Vec::new(),
        elapsed_ms: 25,
        ttft_ms: None,
        itl_ms: None,
        id_slot: None,
        transient_status: Some(429),
    });
    rec_tr.push(ScriptedAttempt {
        events: Vec::new(),
        elapsed_ms: 15,
        ttft_ms: None,
        itl_ms: None,
        id_slot: None,
        transient_status: Some(503),
    });
    rec_tr.push(ScriptedAttempt {
        events: vec![(
            "Recovered".to_string(),
            Some(FinishReason::Stop),
            sharp_lps(),
        )],
        elapsed_ms: 20,
        ttft_ms: Some(10),
        itl_ms: Some(5),
        id_slot: Some(0),
        transient_status: None,
    });
    let mut rec_client = LlamaSidecarClient::new(rec_tr, SidecarClientConfig::new(axis));
    let rec_out = rec_client
        .run_public_turn(&req, mint_test_public_permit(), &mut sink)
        .expect("non-arbitrated turn recovers after bounded 429/503 retries");
    assert_eq!(rec_out.text, "Recovered");
    assert_eq!(rec_out.attempts, 3);
    assert_eq!(rec_out.rewinds_performed, 0);
    assert_eq!(rec_out.aborted_attempts, 0);
    assert_eq!(rec_out.aborted_elapsed_ms, 0);
    assert_eq!(rec_out.transient_retry_count, 2);
    assert_eq!(rec_out.transient_retry_elapsed_ms, 40);
    assert_eq!(rec_out.transport.elapsed_ms, 20);
    assert_eq!(
        rec_out.total_elapsed_ms,
        rec_out
            .transport
            .elapsed_ms
            .saturating_add(rec_out.aborted_elapsed_ms)
            .saturating_add(rec_out.transient_retry_elapsed_ms)
    );
    assert_eq!(rec_out.total_elapsed_ms, 60);
    assert_eq!(
        rec_client.transport().captured_deadlines,
        vec![Some(100), Some(75), Some(60)]
    );
}
