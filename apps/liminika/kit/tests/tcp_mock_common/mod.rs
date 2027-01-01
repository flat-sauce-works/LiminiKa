// name: apps/liminika/kit/tests/tcp_mock_common/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic zero-sleep scripted loopback HTTP/1.1 responder shared by
//! `shadow_llama_composite_e2e` and `shadow_llama_retained_e2e` (`0 #[allow]`).

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use liminika_llama::LoopbackTarget;

fn read_http_request(stream: &mut TcpStream) -> String {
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

/// Spawns a bounded ephemeral `127.0.0.1:0` loopback responder serving `responses` in order and
/// capturing every raw HTTP request onto the returned receiver (`0` fixed `sleep`).
pub fn spawn_scripted_loopback_server(
    responses: Vec<String>,
) -> (
    LoopbackTarget,
    mpsc::Receiver<String>,
    thread::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
    let port = listener.local_addr().expect("local addr").port();
    let target = LoopbackTarget::ipv4_loopback(port).expect("loopback target");
    let (tx, rx) = mpsc::channel::<String>();
    let handle = thread::spawn(move || {
        for body in responses {
            if let Ok((mut stream, _)) = listener.accept() {
                let raw = read_http_request(&mut stream);
                let _ = tx.send(raw);
                let _ = stream.write_all(body.as_bytes());
                let _ = stream.flush();
            }
        }
    });
    (target, rx, handle)
}
