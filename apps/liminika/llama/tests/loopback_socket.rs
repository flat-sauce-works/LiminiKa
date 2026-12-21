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
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

pub mod common;

use common::{mint_test_confined_permit, mint_test_public_permit};
use liminika_llama::{
    ArbiterConfig, ArbiterSession, HttpError, LlamaClientError, LlamaSidecarClient,
    LoopbackConfinedRequest, LoopbackTarget, LoopbackTransportConfig, PublicCompletionRequest,
    SidecarClientConfig, StreamArbiter, TcpLoopbackTransport, WireDialect,
    default_stream_arbiter_policy, default_stream_arbiter_topology,
};
use liminika_llm::confinement::{ConfinedText, PackScope, PublicText};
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
    let mut arbiter = StreamArbiter::new(
        default_stream_arbiter_topology().expect("topo"),
        default_stream_arbiter_policy(),
        ArbiterSession {
            config: ArbiterConfig::conservative(),
            base_budget: BudgetHint::nominal(256, 256, 64),
            scope: PackScope::PublicOnly,
            anchor_locality_sig: 0,
            confined_source_active: false,
            requests_egress: true,
        },
    );
    let cands = vec![PackCandidate::public(
        1,
        "Guard: enforce loopback boundary",
        0.5,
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
