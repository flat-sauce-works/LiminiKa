// name: apps/liminika/llama/tests/loopback_socket.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Real loopback TCP socket tests (`127.0.0.1:0`) verifying `TcpLoopbackTransport`:
//! - `Connection: close` enforcement and chunked multi-byte UTF-8 streaming,
//! - Immediate `302` redirect fail-closed rejection,
//! - Physical socket teardown on stream-arbiter `EarlyAbortAndRepack`,
//! - Post-confined `/slots/{id}?action=erase` (`200` clear vs `404` latch hold),
//! - Cumulative turn deadline (`LlamaClientError::TurnDeadlineExceeded`) against slow-drip servers.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

pub mod common;

use common::{mint_test_confined_permit, mint_test_public_permit};
use liminika_llama::{
    ArbiterConfig, CompletionResumeMode, GuidedPrefill, HttpError, LlamaClientError,
    LlamaSidecarClient, LoopbackConfinedRequest, LoopbackTarget, LoopbackTransportConfig,
    PublicArbiterSession, PublicArbitratedTurnInput, PublicCompletionRequest,
    PublicStablePrefixHint, PublicStreamArbiter, SidecarClientConfig, StreamTransport,
    TcpLoopbackTransport, WireDialect, default_stream_arbiter_policy,
    default_stream_arbiter_topology, loopback_target_to_endpoint,
};
use liminika_llm::confinement::{ConfinedText, PublicText};
use liminika_llm::diagnostics::CoalescingEventRing;
use liminika_llm::packer::{BudgetHint, PackCandidate, PackPriority};
use liminika_runtime::AxisId;

fn read_http_request(stream: &mut std::net::TcpStream) -> String {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let mut buf = Vec::new();
    let mut tmp = [0u8; 512];
    let mut header_end = None;
    let mut content_len = 0usize;
    while let Ok(n) = stream.read(&mut tmp) {
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if header_end.is_none()
            && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
        {
            header_end = Some(pos + 4);
            let head = String::from_utf8_lossy(&buf[..pos]);
            for line in head.lines() {
                if let Some((k, v)) = line.split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
        }
        if let Some(end) = header_end
            && buf.len() >= end + content_len
        {
            break;
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

#[test]
fn real_loopback_socket_enforces_connection_close_utf8_redirect_erase_abort_and_deadline() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0 loopback socket");
    let port = listener.local_addr().expect("local addr").port();
    let ep = LoopbackTarget::ipv4_loopback(port).expect("loopback target");

    let (tx, rx) = mpsc::channel::<String>();
    let server = thread::spawn(move || {
        // 1. Public chunked multi-byte UTF-8 SSE response.
        if let Ok((mut s, _)) = listener.accept() {
            let req = read_http_request(&mut s);
            let _ = tx.send(req);
            let payload = "data: {\"content\":\"\u{6771}\u{4EAC}\u{1F600}\",\"stop\":true}\n\n";
            let b = payload.as_bytes();
            let mid = b.len() / 2;
            let _ = s.write_all(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/event-stream\r\n\r\n",
            );
            let _ = s.write_all(format!("{:x}\r\n", mid).as_bytes());
            let _ = s.write_all(&b[..mid]);
            let _ = s.write_all(b"\r\n");
            let _ = s.flush();
            thread::sleep(Duration::from_millis(5));
            let _ = s.write_all(format!("{:x}\r\n", b.len() - mid).as_bytes());
            let _ = s.write_all(&b[mid..]);
            let _ = s.write_all(b"\r\n0\r\n\r\n");
            let _ = s.flush();
        }

        // 2. 302 redirect (must fail closed).
        if let Ok((mut s, _)) = listener.accept() {
            let req = read_http_request(&mut s);
            let _ = tx.send(req);
            let _ = s.write_all(
                b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/elsewhere\r\nContent-Length: 0\r\n\r\n",
            );
            let _ = s.flush();
        }

        // 3. Confined turn -> 200 OK, followed by /slots/2?action=erase -> 404 Not Found.
        if let Ok((mut s, _)) = listener.accept() {
            let req = read_http_request(&mut s);
            let _ = tx.send(req);
            let _ =
                s.write_all(b"HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"ok\",\"stop\":true}\n\n");
            let _ = s.flush();
        }
        if let Ok((mut s, _)) = listener.accept() {
            let req = read_http_request(&mut s);
            let _ = tx.send(req);
            let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
            let _ = s.flush();
        }

        // 4. Subsequent Public turn (must force cache_prompt:false because erase returned 404).
        if let Ok((mut s, _)) = listener.accept() {
            let req = read_http_request(&mut s);
            let _ = tx.send(req);
            let _ = s.write_all(
                b"HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"public-safe\",\"stop\":true}\n\n",
            );
            let _ = s.flush();
        }

        // 5. Stream-arbiter early abort attempt 1 + recovery attempt 2.
        if let Ok((mut s, _)) = listener.accept() {
            let req = read_http_request(&mut s);
            let _ = tx.send(req);
            let _ = s.write_all(b"HTTP/1.1 200 OK\r\n\r\n");
            let flat = concat!(
                "data: {\"content\":\"loop \",\"stop\":false,",
                "\"completion_probabilities\":[{\"probs\":[{\"logprob\":-1.6},{\"logprob\":-1.62},",
                "{\"logprob\":-1.64},{\"logprob\":-1.66},{\"logprob\":-1.68}]}]}\n\n",
            );
            let _ = s.write_all(flat.as_bytes());
            let _ = s.write_all(flat.as_bytes());
            let _ = s.write_all(flat.as_bytes());
            let _ = s.flush();
            thread::sleep(Duration::from_millis(20));
            let _ = s.write_all(b"data: {\"content\":\"late\",\"stop\":true}\n\n");
            let _ = s.flush();
        }
        if let Ok((mut s, _)) = listener.accept() {
            let req = read_http_request(&mut s);
            let _ = tx.send(req);
            let recovered = concat!(
                "HTTP/1.1 200 OK\r\n\r\n",
                "data: {\"content\":\"recovered-over-tcp\",\"stop\":true,",
                "\"completion_probabilities\":[{\"probs\":[",
                "{\"logprob\":-0.01},{\"logprob\":-4.0}]}]}\n\n",
            );
            let _ = s.write_all(recovered.as_bytes());
            let _ = s.flush();
        }

        // 6. Slow-drip server triggering cumulative turn_deadline_ms.
        if let Ok((mut s, _)) = listener.accept() {
            let req = read_http_request(&mut s);
            let _ = tx.send(req);
            let _ = s.write_all(b"HTTP/1.1 200 OK\r\n\r\n");
            let _ = s.flush();
            for _ in 0..8 {
                thread::sleep(Duration::from_millis(45));
                if s.write_all(b"data: {\"content\":\"drip\",\"stop\":false}\n\n")
                    .is_err()
                {
                    break;
                }
                let _ = s.flush();
            }
        }
    });

    let transport = TcpLoopbackTransport::new(LoopbackTransportConfig {
        connect_timeout_ms: 1_000,
        read_timeout_ms: 500,
        turn_deadline_ms: 2_000,
    });
    let axis = AxisId::new(0).expect("axis");
    let mut client = LlamaSidecarClient::new(transport, SidecarClientConfig::new(axis));
    let mut sink = CoalescingEventRing::<32>::new();

    // 1. Real loopback UTF-8 chunked streaming + Connection: close header verification.
    let pub_req = PublicCompletionRequest::new(
        ep,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        PublicText::new("hello"),
    );
    let r1 = client
        .run_public_turn(&pub_req, mint_test_public_permit(), &mut sink)
        .expect("turn 1");
    assert_eq!(r1.text, "\u{6771}\u{4EAC}\u{1F600}");
    let req1 = rx.recv().expect("req 1");
    assert!(req1.contains("Connection: close\r\n"));
    assert!(req1.contains("\"cache_prompt\":true"));

    // 2. 302 redirect rejected fail-closed.
    assert_eq!(
        client.run_public_turn(&pub_req, mint_test_public_permit(), &mut sink),
        Err(LlamaClientError::Http(HttpError::RedirectRejected {
            status: 302
        }))
    );
    let _ = rx.recv().expect("req 2");

    // 3. Confined turn + 404 erase holds latch.
    let mut confined = LoopbackConfinedRequest::new(
        ep,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        ConfinedText::new("private-loopback-payload"),
    );
    confined.dedicated_slot_id = Some(2);
    let r3 = client
        .run_confined_turn(&confined, mint_test_confined_permit(), &mut sink)
        .expect("confined turn");
    assert!(r3.kv_tainted_by_confined);
    let req3 = rx.recv().expect("req 3");
    assert!(req3.contains("\"cache_prompt\":false"));
    let req_erase = rx.recv().expect("erase req");
    assert!(req_erase.starts_with("POST /slots/2?action=erase HTTP/1.1\r\n"));

    // 4. Subsequent public turn over real TCP enforces cache_prompt:false.
    let r4 = client
        .run_public_turn(&pub_req, mint_test_public_permit(), &mut sink)
        .expect("public after 404");
    assert!(r4.cache_prompt_forced_off);
    let req4 = rx.recv().expect("req 4");
    assert!(req4.contains("\"cache_prompt\":false"));

    // 5. Real TCP stream-arbiter early abort + guard repack recovery.
    let mut arbiter = PublicStreamArbiter::new(
        default_stream_arbiter_topology().expect("topo"),
        default_stream_arbiter_policy(),
        PublicArbiterSession {
            config: ArbiterConfig::conservative(),
            base_budget: BudgetHint::nominal(256, 256, 64),
            anchor_locality_sig: 0,
            requests_egress: true,
        },
    )
    .expect("public arbiter");
    let cands = vec![PackCandidate::public(
        1,
        "Guard: enforce loopback boundary",
        500,
        PackPriority::GuardRequired,
    )];
    let r5 = client
        .run_public_arbitrated_turn(
            &pub_req,
            &cands,
            &mut arbiter,
            mint_test_public_permit(),
            |s| s.split_whitespace().count(),
            &mut sink,
        )
        .expect("stream arbiter over real tcp");
    assert_eq!(r5.text, "recovered-over-tcp");
    assert!(!r5.text.contains("late"));
    assert_eq!(r5.rewinds_performed, 1);
    let _ = rx.recv().expect("gb attempt 1");
    let gb_req2 = rx.recv().expect("gb attempt 2");
    assert!(gb_req2.contains("Guard: enforce loopback boundary"));

    // 6. Slow-drip turn deadline exceeded over real TCP.
    let fast_deadline_transport = TcpLoopbackTransport::new(LoopbackTransportConfig {
        connect_timeout_ms: 1_000,
        read_timeout_ms: 400,
        turn_deadline_ms: 120,
    });
    let mut deadline_client =
        LlamaSidecarClient::new(fast_deadline_transport, SidecarClientConfig::new(axis));
    assert_eq!(
        deadline_client.run_public_turn(&pub_req, mint_test_public_permit(), &mut sink),
        Err(LlamaClientError::TurnDeadlineExceeded)
    );
    let _ = rx.recv().expect("slow-drip req");

    server.join().expect("server thread join");
}

#[test]
fn real_loopback_post_slot_erase_uses_independent_bounded_deadline() {
    // Scenario 1: Confined slow-drip inference exceeds turn_deadline_ms -> post_slot_erase
    // still executes under its own fresh bounded deadline and reaches the server cleanly while
    // keeping kv_tainted_by_confined latched (since the inference stream did not succeed).
    // Scenario 2: Confined inference succeeds (id_slot = 4), then the erase response hangs ->
    // post_slot_erase terminates within its bounded deadline without hanging, keeping
    // kv_tainted_by_confined latched, and direct post_slot_erase returns TurnDeadlineExceeded.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0 loopback socket");
    let port = listener.local_addr().expect("local addr").port();
    let ep = LoopbackTarget::ipv4_loopback(port).expect("loopback target");

    let (req_tx, req_rx) = mpsc::channel::<String>();
    let (release_infer_tx, release_infer_rx) = mpsc::channel::<()>();
    let (release_erase_tx, release_erase_rx) = mpsc::channel::<()>();
    let (release_direct_tx, release_direct_rx) = mpsc::channel::<()>();

    let server = thread::spawn(move || {
        // 1a. Slow-drip confined inference: read request and spawn a dedicated drip worker so
        // the acceptor returns immediately to listener.accept() for 1b (no head-of-line stall).
        let drip_worker = if let Ok((mut s, _)) = listener.accept() {
            let req = read_http_request(&mut s);
            let _ = req_tx.send(req);
            let _ = s.write_all(b"HTTP/1.1 200 OK\r\n\r\n");
            let _ = s.flush();
            Some(thread::spawn(move || {
                // Bounded failsafe cap (~4 s) plus immediate exit on release signal or peer close.
                for _ in 0..80 {
                    match release_infer_rx.recv_timeout(Duration::from_millis(50)) {
                        Ok(()) | Err(RecvTimeoutError::Disconnected) => break,
                        Err(RecvTimeoutError::Timeout) => {}
                    }
                    if s.write_all(b"data: {\"content\":\"drip\",\"stop\":false}\n\n")
                        .is_err()
                    {
                        break;
                    }
                    let _ = s.flush();
                }
            }))
        } else {
            None
        };
        // 1b. Post-timeout erase: accepted immediately without waiting for 1a teardown.
        if let Ok((mut s, _)) = listener.accept() {
            let req = read_http_request(&mut s);
            let _ = req_tx.send(req);
            let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
            let _ = s.flush();
        }
        // 2a. Healthy confined inference returning id_slot=4.
        if let Ok((mut s, _)) = listener.accept() {
            let req = read_http_request(&mut s);
            let _ = req_tx.send(req);
            let _ = s.write_all(
                b"HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"ok\",\"stop\":true,\"id_slot\":4}\n\n",
            );
            let _ = s.flush();
        }
        // 2b. Hung erase response under run_confined_turn: hold socket open beyond the 4 s test
        // upper bound unless released by the test after the client deadline fires.
        if let Ok((mut s, _)) = listener.accept() {
            let req = read_http_request(&mut s);
            let _ = req_tx.send(req);
            let _ = release_erase_rx.recv_timeout(Duration::from_secs(6));
        }
        // 2c. Hung erase response for direct StreamTransport::post_slot_erase error assertion.
        if let Ok((mut s, _)) = listener.accept() {
            let req = read_http_request(&mut s);
            let _ = req_tx.send(req);
            let _ = release_direct_rx.recv_timeout(Duration::from_secs(6));
        }
        if let Some(worker) = drip_worker {
            worker.join().expect("1a drip worker join");
        }
    });

    // read_timeout_ms (1_500) > turn_deadline_ms (400) ensures:
    // - 1a (50 ms drip) never trips per-read timeout and reliably hits TurnDeadlineExceeded,
    // - 2a has ample margin under overloaded 3-OS CI runners,
    // - 2b/2c clamp SO_RCVTIMEO to remaining turn_deadline_ms via LoopbackDeadlineReader.
    let transport_cfg = LoopbackTransportConfig {
        connect_timeout_ms: 2_000,
        read_timeout_ms: 1_500,
        turn_deadline_ms: 400,
    };
    let transport = TcpLoopbackTransport::new(transport_cfg);
    let axis = AxisId::new(0).expect("axis");
    let mut client = LlamaSidecarClient::new(transport, SidecarClientConfig::new(axis));
    let mut sink = CoalescingEventRing::<32>::new();

    let mut confined = LoopbackConfinedRequest::new(
        ep,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        ConfinedText::new("private-deadline-payload"),
    );
    confined.dedicated_slot_id = Some(4);

    // Scenario 1: Inference hits TurnDeadlineExceeded, yet erase still runs under its own fresh
    // deadline and reaches /slots/4?action=erase; KV taint remains latched because inference failed.
    let err1 = client
        .run_confined_turn(&confined, mint_test_confined_permit(), &mut sink)
        .expect_err("slow-drip confined inference must hit TurnDeadlineExceeded");
    assert_eq!(err1, LlamaClientError::TurnDeadlineExceeded);
    assert!(client.is_kv_tainted());
    let _ = release_infer_tx.send(());
    let req_1a = req_rx.recv().expect("req 1a");
    assert!(req_1a.starts_with("POST /completion HTTP/1.1\r\n"));
    let req_1b = req_rx.recv().expect("req 1b (post-timeout erase)");
    assert!(req_1b.starts_with("POST /slots/4?action=erase HTTP/1.1\r\n"));

    // Scenario 2: Inference succeeds, then hung erase terminates within bounded deadline without
    // hanging and keeps kv_tainted_by_confined latched fail-closed.
    let started = Instant::now();
    let res2 = client
        .run_confined_turn(&confined, mint_test_confined_permit(), &mut sink)
        .expect("confined turn returns Ok while holding KV taint latch on erase timeout");
    let elapsed = started.elapsed();
    let _ = release_erase_tx.send(());
    assert!(
        elapsed < Duration::from_secs(4),
        "hung post_slot_erase must respect bounded deadline (took {elapsed:?})"
    );
    assert!(res2.kv_tainted_by_confined);
    assert!(client.is_kv_tainted());
    let req_2a = req_rx.recv().expect("req 2a");
    assert!(req_2a.starts_with("POST /completion HTTP/1.1\r\n"));
    let req_2b = req_rx.recv().expect("req 2b (hung erase)");
    assert!(req_2b.starts_with("POST /slots/4?action=erase HTTP/1.1\r\n"));

    // Scenario 2c: Direct post_slot_erase against a hung server returns TurnDeadlineExceeded
    // within the bounded deadline rather than hanging or surfacing a raw socket timeout.
    let mut direct_transport = TcpLoopbackTransport::new(transport_cfg);
    let direct_ep = loopback_target_to_endpoint(ep).expect("loopback endpoint");
    let (_, direct_erase_permit) = mint_test_confined_permit().split_for_turn();
    let direct_started = Instant::now();
    let direct_err = direct_transport
        .post_slot_erase(direct_ep, 4, None, direct_erase_permit)
        .expect_err("hung direct post_slot_erase must hit TurnDeadlineExceeded");
    let direct_elapsed = direct_started.elapsed();
    let _ = release_direct_tx.send(());
    assert_eq!(direct_err, LlamaClientError::TurnDeadlineExceeded);
    assert!(
        direct_elapsed < Duration::from_secs(4),
        "direct hung post_slot_erase must respect bounded deadline (took {direct_elapsed:?})"
    );
    let req_2c = req_rx.recv().expect("req 2c (direct hung erase)");
    assert!(req_2c.starts_with("POST /slots/4?action=erase HTTP/1.1\r\n"));

    server.join().expect("deadline server thread join");
}

#[test]
fn real_loopback_public_stable_prefix_kv_sharing_safe_rewind_and_confined_invalidation() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
    let port = listener.local_addr().expect("local addr").port();
    let ep = LoopbackTarget::ipv4_loopback(port).expect("loopback target");

    let (req_tx, req_rx) = mpsc::channel::<String>();
    let server = thread::spawn(move || {
        // 1. Public Turn 1 (cold prime digest A) with candidate tokens.
        // 2. Public Turn 2 (matching digest A -> KV hit).
        // 3. Public Turn 3 (mismatched digest B -> safe reset, cache_prompt:false).
        // 4. Public Turn 4 (cold prime digest B).
        // 5. Confined Turn (cache_prompt:false, slot 1) + 6. POST /slots/1?action=erase -> 200.
        // 7. Public Turn 5 (digest B after confined -> must NOT reuse pre-confined KV state).
        // 8. Arbitrated rewind attempt 1 (safe token + offending abort token) + 9. attempt 2 ok.
        let responses: &[&str] = &[
            concat!(
                "HTTP/1.1 200 OK\r\n\r\n",
                "data: {\"content\":\"prime-ok\",\"stop\":true,\"id_slot\":0,",
                "\"completion_probabilities\":[{\"probs\":[{\"tok_str\":\"prime\",\"logprob\":-0.1},",
                "{\"tok_str\":\"alt\",\"logprob\":-2.3}]}]}\n\n",
            ),
            "HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"hit-ok\",\"stop\":true,\"id_slot\":0}\n\n",
            "HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"reset-ok\",\"stop\":true,\"id_slot\":0}\n\n",
            "HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"reprime-b\",\"stop\":true,\"id_slot\":0}\n\n",
            "HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"confined-ok\",\"stop\":true,\"id_slot\":1}\n\n",
            "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n",
            "HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"post-confined\",\"stop\":true,\"id_slot\":0}\n\n",
            concat!(
                "HTTP/1.1 200 OK\r\n\r\n",
                "data: {\"content\":\"SAFE_HEAD \",\"stop\":false,\"id_slot\":0,",
                "\"completion_probabilities\":[{\"probs\":[{\"tok_str\":\"SAFE_HEAD\",\"logprob\":-0.05},",
                "{\"tok_str\":\"X\",\"logprob\":-4.5}]}]}\n\n",
                "data: {\"content\":\"HOLD_TOK \",\"stop\":false,\"id_slot\":0,",
                "\"completion_probabilities\":[{\"probs\":[{\"logprob\":-1.6},{\"logprob\":-1.62},",
                "{\"logprob\":-1.64},{\"logprob\":-1.66},{\"logprob\":-1.68}]}]}\n\n",
                "data: {\"content\":\"HOLD_TOK2 \",\"stop\":false,\"id_slot\":0,",
                "\"completion_probabilities\":[{\"probs\":[{\"logprob\":-1.6},{\"logprob\":-1.62},",
                "{\"logprob\":-1.64},{\"logprob\":-1.66},{\"logprob\":-1.68}]}]}\n\n",
                "data: {\"content\":\"OFFENDING_BAD\",\"stop\":false,\"id_slot\":0,",
                "\"completion_probabilities\":[{\"probs\":[{\"logprob\":-1.6},{\"logprob\":-1.62},",
                "{\"logprob\":-1.64},{\"logprob\":-1.66},{\"logprob\":-1.68}]}]}\n\n",
            ),
            "HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"REWIND_CLEAN\",\"stop\":true,\"id_slot\":0}\n\n",
        ];
        for body in responses {
            if let Ok((mut stream, _)) = listener.accept() {
                let raw_req = read_http_request(&mut stream);
                let _ = req_tx.send(raw_req);
                let _ = stream.write_all(body.as_bytes());
                let _ = stream.flush();
            }
        }
    });

    let axis = AxisId::new(0).expect("axis");
    let mut cfg = SidecarClientConfig::new(axis);
    cfg.resume_mode = CompletionResumeMode::AppendPartialPrefix;
    let mut client = LlamaSidecarClient::new(
        TcpLoopbackTransport::new(LoopbackTransportConfig::default()),
        cfg,
    );
    let mut sink = CoalescingEventRing::<32>::new();

    let hint_a = PublicStablePrefixHint::new(0x1111_AAAA_2222_BBBB, 40, 0).expect("hint a");
    let hint_b = PublicStablePrefixHint::new(0x3333_CCCC_4444_DDDD, 56, 0).expect("hint b");

    let mut req = PublicCompletionRequest::new(
        ep,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        PublicText::new("Question: status\n"),
    );
    req.guided_prefill = Some(GuidedPrefill::from_static("Answer: ").expect("prefill"));

    // 1. Cold prime digest A.
    let r1 = client
        .run_public_turn_with_prefix(&req, Some(hint_a), mint_test_public_permit(), &mut sink)
        .expect("turn 1");
    assert_eq!(r1.text, "prime-ok");
    assert!(!r1.kv_prefix_reused);
    assert!(!r1.cache_prompt_forced_off);
    assert_eq!(r1.top_candidates_observed, 2);
    assert_eq!(
        client.active_public_prefix_digest(),
        Some(hint_a.stable_prefix_digest)
    );
    assert_eq!(client.active_public_kv_slot(), Some(0));
    let wire1 = req_rx.recv().expect("wire 1");
    assert!(wire1.contains("\"cache_prompt\":true"));
    assert!(wire1.contains("\"id_slot\":0"));
    assert!(wire1.contains("\"n_keep\":40"));

    // 2. Matching digest A -> KV reuse HIT.
    let r2 = client
        .run_public_turn_with_prefix(&req, Some(hint_a), mint_test_public_permit(), &mut sink)
        .expect("turn 2");
    assert!(r2.kv_prefix_reused);
    assert!(!r2.cache_prompt_forced_off);
    let wire2 = req_rx.recv().expect("wire 2");
    assert!(wire2.contains("\"cache_prompt\":true"));
    assert!(wire2.contains("\"n_keep\":40"));

    // 3. Mismatched digest B -> safe reset (`cache_prompt:false`, no `n_keep`), then tracks B
    //    on clean completion so T+2 reuses B cleanly or forces a fresh reset on C != B.
    let r3 = client
        .run_public_turn_with_prefix(&req, Some(hint_b), mint_test_public_permit(), &mut sink)
        .expect("turn 3");
    assert!(!r3.kv_prefix_reused);
    assert!(r3.cache_prompt_forced_off);
    assert_eq!(
        client.active_public_prefix_digest(),
        Some(hint_b.stable_prefix_digest)
    );
    let wire3 = req_rx.recv().expect("wire 3");
    assert!(wire3.contains("\"cache_prompt\":false"));
    assert!(!wire3.contains("\"n_keep\""));

    // 4. Repeat digest B -> reuses B cleanly now that Turn 3 replaced slot 0 with B.
    let r4 = client
        .run_public_turn_with_prefix(&req, Some(hint_b), mint_test_public_permit(), &mut sink)
        .expect("turn 4");
    assert!(r4.kv_prefix_reused);
    assert_eq!(
        client.active_public_prefix_digest(),
        Some(hint_b.stable_prefix_digest)
    );
    let _wire4 = req_rx.recv().expect("wire 4");

    // 5-6. Confined turn on slot 1 + erase 200 OK: must invalidate Public prefix state immediately.
    let mut conf = LoopbackConfinedRequest::new(
        ep,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        ConfinedText::new("CONF_SECRET_CANARY_LOOPBACK"),
    );
    conf.dedicated_slot_id = Some(1);
    let rc = client
        .run_confined_turn(&conf, mint_test_confined_permit(), &mut sink)
        .expect("confined turn");
    assert!(!rc.kv_tainted_by_confined, "erase 200 clears taint latch");
    assert_eq!(
        client.active_public_prefix_digest(),
        None,
        "Confined intervention must immediately invalidate Public prefix tracking"
    );
    let wire5 = req_rx.recv().expect("wire 5");
    assert!(wire5.contains("\"cache_prompt\":false"));
    assert!(!wire5.contains("\"n_keep\""));
    let wire6 = req_rx.recv().expect("wire 6");
    assert!(wire6.starts_with("POST /slots/1?action=erase HTTP/1.1\r\n"));

    // 7. Public turn with digest B after Confined -> MUST force cache_prompt:false and NOT reuse
    //    pre-confined KV state.
    let r5 = client
        .run_public_turn_with_prefix(&req, Some(hint_b), mint_test_public_permit(), &mut sink)
        .expect("turn 5");
    assert!(!r5.kv_prefix_reused);
    assert!(r5.cache_prompt_forced_off);
    let wire7 = req_rx.recv().expect("wire 7");
    assert!(wire7.contains("\"cache_prompt\":false"));

    // 8-9. Arbitrated rewind with GuidedPrefill + StablePrefix: preserves approved prefix,
    // never re-injects OFFENDING_BAD, and does not duplicate GuidedPrefill.
    let mut arbiter = PublicStreamArbiter::new(
        default_stream_arbiter_topology().expect("topo"),
        default_stream_arbiter_policy(),
        PublicArbiterSession {
            config: ArbiterConfig::conservative(),
            base_budget: BudgetHint::nominal(256, 256, 64),
            anchor_locality_sig: 0,
            requests_egress: true,
        },
    )
    .expect("public arbiter");
    let cands = vec![PackCandidate::public(
        1,
        "Guard: safe continuation only.",
        900,
        PackPriority::GuardRequired,
    )];
    let r_arb = client
        .run_public_arbitrated_turn_with_prefix(
            PublicArbitratedTurnInput {
                request: &req,
                prefix_hint: Some(hint_b),
                candidates: &cands,
            },
            &mut arbiter,
            mint_test_public_permit(),
            |s| s.split_whitespace().count().max(usize::from(!s.is_empty())),
            &mut sink,
        )
        .expect("arbitrated rewind turn");
    assert_eq!(r_arb.rewinds_performed, 1);
    assert!(r_arb.kv_prefix_reused);
    assert_eq!(r_arb.text, "SAFE_HEAD REWIND_CLEAN");
    let wire8 = req_rx.recv().expect("wire 8");
    let wire9 = req_rx.recv().expect("wire 9");
    assert!(wire8.contains("Question: status\\nAnswer: "));
    assert!(wire9.contains("Question: status\\nAnswer: SAFE_HEAD "));
    assert!(!wire9.contains("HOLD_TOK"));
    assert!(!wire9.contains("OFFENDING_BAD"));
    assert_eq!(
        wire9.matches("Answer: ").count(),
        1,
        "GuidedPrefill must not duplicate across rewinds"
    );

    client.invalidate_public_prefix_cache();
    assert_eq!(client.active_public_prefix_digest(), None);
    server.join().expect("prefix server join");
}

#[test]
fn tcp_loopback_transport_direct_calls_reject_non_public_egress_permit() {
    use liminika_llama::{EgressPermit, LoopbackAttemptPermit, SsePostParams, StreamControl};

    let mint_non_public = || {
        let action = common::step_for_action_clearance(liminika_liminal::PolicyTag::NONE, 0)
            .expect("action clearance");
        EgressPermit::from_action_clearance(action, common::TEST_TOPOLOGY_CRC32, false)
            .expect("non-public egress permit")
    };

    let ep = loopback_target_to_endpoint(LoopbackTarget::ipv4_loopback(9).expect("target"))
        .expect("endpoint");
    let mut transport = TcpLoopbackTransport::new(LoopbackTransportConfig::conservative());

    assert_eq!(
        transport
            .post_public_slot_erase(ep, 0, None, mint_non_public())
            .unwrap_err(),
        LlamaClientError::FailClosedAborted
    );
    assert_eq!(
        transport
            .execute_sse_post(
                SsePostParams {
                    endpoint: ep,
                    path: "/completion",
                    body: b"{}",
                    auth: None,
                    permit: LoopbackAttemptPermit::Public(mint_non_public()),
                    dialect: WireDialect::NativeCompletion,
                    max_response_bytes: 4_096,
                    remaining_deadline_ms: Some(1_000),
                },
                &mut |_| Ok(StreamControl::Continue),
            )
            .unwrap_err(),
        LlamaClientError::FailClosedAborted
    );
}
