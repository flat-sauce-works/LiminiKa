// name: apps/liminika/cli/tests/serve_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic 3-OS real-process E2E tests for `liminika serve` (`Shadow` non-LLM local
//! loopback gateway): zero fixed `sleep` waiting (synchronous ready-line handshake), RAII child
//! process cleanup guard on unwind/panic, real owner-only ACL verification, real TCP HTTP/SSE
//! exchange, bounded NDJSON log validation, and fail-closed veto matrix.

use std::collections::hash_map::RandomState;
use std::fs;
use std::hash::BuildHasher as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

#[cfg(windows)]
use liminika_platform_process::WindowsSystem32AclEnforcer;
#[cfg(windows)]
use liminika_runtime::FileAclEnforcer as _;

static SERVE_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_liminika")
}

fn fresh_temp_dir(label: &str) -> PathBuf {
    let seq = SERVE_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let salt = RandomState::new().hash_one((pid, seq, std::thread::current().id(), label));
    let dir = std::env::temp_dir().join(format!(
        "liminika_serve_e2e_{label}_{pid}_{seq}_{salt:016x}"
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp serve test dir");
    dir
}

/// RAII child process guard guaranteeing `kill()` + `wait()` even if a test assertion panics.
struct ChildProcessGuard {
    child: Option<Child>,
}

impl ChildProcessGuard {
    fn spawn(args: &[&str]) -> Self {
        let child = Command::new(bin_path())
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn liminika serve binary");
        Self { child: Some(child) }
    }

    fn take_stdout(&mut self) -> std::process::ChildStdout {
        self.child
            .as_mut()
            .expect("child present")
            .stdout
            .take()
            .expect("stdout piped")
    }

    fn take_stderr(&mut self) -> std::process::ChildStderr {
        self.child
            .as_mut()
            .expect("child present")
            .stderr
            .take()
            .expect("stderr piped")
    }

    fn wait(mut self) -> ExitStatus {
        let mut child = self.child.take().expect("child present");
        child.wait().expect("wait child process")
    }
}

impl Drop for ChildProcessGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn run_bin(args: &[&str]) -> Output {
    Command::new(bin_path())
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("run liminika binary")
}

fn assert_exit_code(label: &str, out: &Output, expected: i32) {
    assert_eq!(
        out.status.code(),
        Some(expected),
        "{label} expected exit {expected}, got {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

fn assert_owner_only_file(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = fs::metadata(path).expect("stat file").permissions().mode();
        assert_eq!(
            mode & 0o077,
            0,
            "expected owner-only 0o600 permissions on {}, got {mode:o}",
            path.display()
        );
    }
    #[cfg(windows)]
    {
        WindowsSystem32AclEnforcer::new()
            .verify_owner_only(path)
            .unwrap_or_else(|e| {
                panic!("expected owner-only NTFS ACL on {}: {e:?}", path.display())
            });
    }
}

fn extract_json_string_value<'a>(json: &'a str, key: &str) -> &'a str {
    let needle = format!("\"{key}\":\"");
    let start = json
        .find(&needle)
        .unwrap_or_else(|| panic!("missing key {key} in {json}"))
        + needle.len();
    let tail = &json[start..];
    let end = tail.find('"').expect("closing quote");
    &tail[..end]
}

fn extract_text_kv_value<'a>(line: &'a str, key: &str) -> &'a str {
    let prefix = format!("{key}=");
    line.split_whitespace()
        .find_map(|tok| tok.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("missing {key}= in {line}"))
}

fn send_http_request(addr: &str, raw_req: &[u8]) -> String {
    let mut stream = TcpStream::connect(addr).expect("connect to liminika serve");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .expect("write timeout");
    stream.write_all(raw_req).expect("write HTTP request");
    stream.flush().expect("flush HTTP request");
    let _ = stream.shutdown(Shutdown::Write);

    let mut out = Vec::new();
    let mut chunk = [0u8; 32];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&chunk[..n]),
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => panic!("unexpected TCP read error after {} bytes: {err}", out.len()),
        }
    }
    String::from_utf8(out).expect("utf8 HTTP response")
}

#[test]
fn serve_shadow_real_process_generate_token_http_sse_telemetry_and_reload_e2e() {
    let dir = fresh_temp_dir("positive");
    let tok_path = dir.join("gateway.token");
    let log_path = dir.join("telemetry.ndjson");
    let tok_str = tok_path.to_str().expect("utf8 tok path");
    let log_str = log_path.to_str().expect("utf8 log path");

    // 1. Spawn real binary in `--generate-bearer-file` + `--telemetry-log` + `--json` mode.
    let mut proc_guard = ChildProcessGuard::spawn(&[
        "serve",
        "--shadow",
        "--bind",
        "127.0.0.1:0",
        "--generate-bearer-file",
        tok_str,
        "--telemetry-log",
        log_str,
        "--telemetry-max-bytes",
        "65536",
        "--max-requests",
        "3",
        "--json",
    ]);

    let mut stdout_reader = BufReader::new(proc_guard.take_stdout());
    let mut stderr_pipe = proc_guard.take_stderr();

    // Synchronously wait on 1-line flushed ready event (0 fixed sleep).
    let mut ready_line = String::new();
    let read_n = stdout_reader
        .read_line(&mut ready_line)
        .expect("read ready line");
    assert!(read_n > 0, "expected flushed ready line on stdout");
    let ready_trimmed = ready_line.trim_end();
    assert!(
        ready_trimmed.contains("\"event\":\"ready\"")
            && ready_trimmed.contains("\"ok\":true")
            && ready_trimmed.contains("\"mode\":\"shadow\"")
            && ready_trimmed.contains("\"bearer_source\":\"generated\"")
            && ready_trimmed.contains("\"telemetry_log_enabled\":true"),
        "unexpected ready JSON: {ready_trimmed}"
    );
    let bound_addr = extract_json_string_value(ready_trimmed, "bind").to_string();
    assert!(bound_addr.starts_with("127.0.0.1:"));
    assert!(!bound_addr.ends_with(":0"));

    // Read generated token from owner-only file and assert zero host path / zero secret in stdout.
    assert_owner_only_file(&tok_path);
    let token = fs::read_to_string(&tok_path).expect("read generated token");
    assert_eq!(token.len(), 64);
    assert!(token.bytes().all(|b| b.is_ascii_hexdigit()));
    assert!(
        !ready_trimmed.contains(&token),
        "token leaked in ready line"
    );
    assert!(
        !ready_trimmed.contains(tok_str) && !ready_trimmed.contains(log_str),
        "host path leaked in ready line: {ready_trimmed}"
    );

    // 2. Request 1: GET /v1/health (also verify 32-byte chunked reader handles pre-body 401 first).
    let unauth_resp = send_http_request(
        &bound_addr,
        format!(
            "POST /v1/shadow/step HTTP/1.1\r\nHost: {bound_addr}\r\n\
             Authorization: Bearer wrong-token\r\nContent-Length: 32\r\n\r\n\
             0123456789abcdef0123456789abcdef"
        )
        .as_bytes(),
    );
    assert!(unauth_resp.starts_with("HTTP/1.1 401 Unauthorized\r\n"));
    assert!(unauth_resp.contains("X-Content-Type-Options: nosniff\r\n"));
    assert!(unauth_resp.contains("Cache-Control: no-store\r\n"));
    assert!(!unauth_resp.contains("Access-Control-"));

    let health_resp = send_http_request(
        &bound_addr,
        format!(
            "GET /v1/health HTTP/1.1\r\nHost: {bound_addr}\r\n\
             Authorization: Bearer {token}\r\nSec-Fetch-Site: none\r\nConnection: close\r\n\r\n"
        )
        .as_bytes(),
    );
    assert!(health_resp.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(health_resp.contains("\"mode\":\"shadow\""));
    assert!(health_resp.contains("\"ablation_stage\":\"autonomous\""));

    // 3. Request 2: POST /v1/shadow/step (authenticated, untrusted_ingress stamped true).
    let step_body = r#"{"root_base_cost":24,"branch_costs":[10,35],"depth2_costs":[8,18]}"#;
    let step_resp = send_http_request(
        &bound_addr,
        format!(
            "POST /v1/shadow/step HTTP/1.1\r\nHost: {bound_addr}\r\n\
             Authorization: Bearer {token}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n\
             {step_body}",
            step_body.len()
        )
        .as_bytes(),
    );
    assert!(step_resp.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(step_resp.contains("\"step_seq\":0"));
    assert!(step_resp.contains("\"untrusted_ingress\":true"));

    // 4. Request 3: GET /v1/telemetry/sse (finite snapshot -> triggers max_requests=3 clean exit).
    let sse_resp = send_http_request(
        &bound_addr,
        format!(
            "GET /v1/telemetry/sse HTTP/1.1\r\nHost: {bound_addr}\r\n\
             Authorization: Bearer {token}\r\nConnection: close\r\n\r\n"
        )
        .as_bytes(),
    );
    assert!(sse_resp.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(sse_resp.contains("Content-Type: text/event-stream; charset=utf-8\r\n"));
    assert!(sse_resp.contains("event: shadow_telemetry\nid: 0\ndata: "));
    assert!(sse_resp.contains(
        "event: snapshot_end\ndata: {\"emitted\":1,\"total_recorded\":1,\"dropped\":0}\n\n"
    ));

    // 5. Verify clean exit 0, stopped JSON line, zero secret/host-path leak, and valid NDJSON log.
    let mut stopped_line = String::new();
    let _ = stdout_reader
        .read_line(&mut stopped_line)
        .expect("read stopped line");
    let mut stderr_text = String::new();
    let _ = stderr_pipe.read_to_string(&mut stderr_text);
    let status = proc_guard.wait();
    assert_eq!(
        status.code(),
        Some(0),
        "expected exit 0, got {status:?}\nstderr:\n{stderr_text}"
    );
    let stopped_trimmed = stopped_line.trim_end();
    assert!(
        stopped_trimmed.contains("\"event\":\"stopped\"")
            && stopped_trimmed.contains("\"requests_handled\":3")
            && stopped_trimmed.contains("\"rejections_emitted\":1"),
        "unexpected stopped JSON: {stopped_trimmed}"
    );
    assert!(!stopped_trimmed.contains(&token));
    assert!(!stderr_text.contains(&token));

    assert_owner_only_file(&log_path);
    let ndjson_raw = fs::read_to_string(&log_path).expect("read telemetry log");
    let ndjson_lines: Vec<&str> = ndjson_raw.lines().collect();
    assert_eq!(ndjson_lines.len(), 1);
    assert!(ndjson_lines[0].starts_with('{') && ndjson_lines[0].ends_with('}'));
    assert!(ndjson_lines[0].contains("\"step_seq\":0"));
    assert!(ndjson_lines[0].contains("\"untrusted_ingress\":true"));
    assert!(
        !ndjson_raw.contains(&token),
        "secret token leaked into NDJSON log"
    );

    // 6. Restart using `--bearer-file` (load existing mode) + text ready line + `--ablation`.
    let mut reload_guard = ChildProcessGuard::spawn(&[
        "serve",
        "--bind",
        "127.0.0.1:0",
        "--bearer-file",
        tok_str,
        "--ablation",
        "frame_partition",
        "--max-requests",
        "1",
    ]);
    let mut reload_stdout = BufReader::new(reload_guard.take_stdout());
    let mut reload_ready = String::new();
    assert!(reload_stdout.read_line(&mut reload_ready).unwrap() > 0);
    assert!(reload_ready.starts_with("READY mode=shadow "));
    assert!(reload_ready.contains("ablation_stage=frame_partition"));
    assert!(reload_ready.contains("bearer_source=loaded"));
    assert!(reload_ready.contains("telemetry_log=disabled"));
    assert!(!reload_ready.contains(&token));
    assert!(!reload_ready.contains(tok_str));
    let reload_addr = extract_text_kv_value(&reload_ready, "bind").to_string();

    let reload_health = send_http_request(
        &reload_addr,
        format!(
            "GET /v1/health HTTP/1.1\r\nHost: {reload_addr}\r\n\
             Authorization: Bearer {token}\r\nConnection: close\r\n\r\n"
        )
        .as_bytes(),
    );
    assert!(reload_health.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(reload_health.contains("\"ablation_stage\":\"frame_partition\""));
    assert_eq!(reload_guard.wait().code(), Some(0));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn serve_shadow_real_process_veto_matrix_enforces_fail_closed_exit_codes() {
    let dir = fresh_temp_dir("veto");
    let tok_path = dir.join("existing.token");
    let fresh_tok = dir.join("never_created.token");
    let missing_tok = dir.join("does_not_exist.token");
    let log_path = dir.join("log.ndjson");

    // 1. Non-loopback `--bind` fails closed with exit 3 BEFORE creating any token file.
    for bad_bind in ["0.0.0.0:8080", "localhost:8080", "192.168.1.10:8080"] {
        let out = run_bin(&[
            "serve",
            "--bind",
            bad_bind,
            "--generate-bearer-file",
            fresh_tok.to_str().unwrap(),
            "--json",
        ]);
        assert_exit_code(&format!("non-loopback bind {bad_bind}"), &out, 3);
        let out_json = String::from_utf8(out.stdout.clone()).expect("utf8 stdout");
        let out_lines: Vec<&str> = out_json.lines().collect();
        assert_eq!(
            out_lines.len(),
            1,
            "serve --json failure must emit single-line NDJSON, got: {out_json:?}"
        );
        assert!(
            out_lines[0].contains("\"event\":\"error\"")
                && out_lines[0].contains("\"ok\":false")
                && out_lines[0].contains("\"command\":\"serve\"")
                && out_lines[0].contains("\"exit_code\":3"),
            "unexpected serve --json NDJSON error line: {}",
            out_lines[0]
        );
        assert!(
            !fresh_tok.exists(),
            "token file must not be created when --bind {bad_bind} is rejected"
        );
    }

    // 2. `--generate-bearer-file` without `--force` refuses existing target without modifying it.
    fs::write(&tok_path, b"preexisting-sentinel-bytes").expect("seed existing token");
    let out_no_force = run_bin(&[
        "serve",
        "--bind",
        "127.0.0.1:0",
        "--generate-bearer-file",
        tok_path.to_str().unwrap(),
        "--json",
    ]);
    assert_exit_code("generate existing without --force", &out_no_force, 1);
    assert_eq!(
        fs::read(&tok_path).unwrap(),
        b"preexisting-sentinel-bytes",
        "existing file must stay untouched when --force is omitted"
    );

    // 3. `--bearer-file` on missing file fails closed (exit 1).
    let out_missing = run_bin(&[
        "serve",
        "--bind",
        "127.0.0.1:0",
        "--bearer-file",
        missing_tok.to_str().unwrap(),
        "--json",
    ]);
    assert_exit_code("missing --bearer-file", &out_missing, 1);

    // 4. Cross-OS PathGuard syntax hazards (reserved device name / ADS colon) fail closed (exit 3).
    let out_bad_tok = run_bin(&[
        "serve",
        "--bind",
        "127.0.0.1:0",
        "--bearer-file",
        "tok.token:ads",
    ]);
    assert_exit_code("path-guard ADS --bearer-file", &out_bad_tok, 3);

    let out_bad_log = run_bin(&[
        "serve",
        "--bind",
        "127.0.0.1:0",
        "--generate-bearer-file",
        fresh_tok.to_str().unwrap(),
        "--telemetry-log",
        "CON",
    ]);
    assert_exit_code(
        "path-guard reserved device --telemetry-log",
        &out_bad_log,
        3,
    );
    assert!(!fresh_tok.exists());

    // 5. Real OS symlink/reparse-point and permissive-ACL veto controls on both Unix and Windows.
    #[cfg(windows)]
    {
        // Real NTFS directory junction (requires zero admin privilege on Windows) as ancestor
        // reparse point for both `--bearer-file` and `--telemetry-log` -> exit 3.
        let real_sub = dir.join("real_sub");
        fs::create_dir_all(&real_sub).expect("create real_sub");
        let junction_sub = dir.join("junction_sub");
        let mk = Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                junction_sub.to_str().unwrap(),
                real_sub.to_str().unwrap(),
            ])
            .output()
            .expect("invoke mklink /J");
        assert!(
            mk.status.success(),
            "mklink /J failed: {}",
            String::from_utf8_lossy(&mk.stderr)
        );

        let j_tok = junction_sub.join("j.token");
        let out_j_tok = run_bin(&[
            "serve",
            "--bind",
            "127.0.0.1:0",
            "--generate-bearer-file",
            j_tok.to_str().unwrap(),
        ]);
        assert_exit_code("windows junction --generate-bearer-file", &out_j_tok, 3);

        let j_log = junction_sub.join("j.ndjson");
        let out_j_log = run_bin(&[
            "serve",
            "--bind",
            "127.0.0.1:0",
            "--generate-bearer-file",
            fresh_tok.to_str().unwrap(),
            "--telemetry-log",
            j_log.to_str().unwrap(),
        ]);
        assert_exit_code("windows junction --telemetry-log", &out_j_log, 3);
        let _ = fs::remove_file(&fresh_tok);

        // Non-owner-only NTFS ACL (`tok_path` inherited default directory ACL) fails closed (exit 3).
        let out_perm_tok = run_bin(&[
            "serve",
            "--bind",
            "127.0.0.1:0",
            "--bearer-file",
            tok_path.to_str().unwrap(),
        ]);
        assert_exit_code("windows inherited-ACL --bearer-file", &out_perm_tok, 3);

        let _ = fs::remove_dir(&junction_sub);
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::{PermissionsExt as _, symlink};

        let real_tok = dir.join("real_perm.token");
        fs::write(&real_tok, b"0123456789abcdef0123456789abcdef").expect("write perm tok");
        fs::set_permissions(&real_tok, fs::Permissions::from_mode(0o644)).expect("chmod 644");
        let out_perm = run_bin(&[
            "serve",
            "--bind",
            "127.0.0.1:0",
            "--bearer-file",
            real_tok.to_str().unwrap(),
        ]);
        assert_exit_code("unix 0o644 --bearer-file", &out_perm, 3);

        let sym_tok = dir.join("sym.token");
        symlink(&real_tok, &sym_tok).expect("symlink token");
        let out_sym_tok = run_bin(&[
            "serve",
            "--bind",
            "127.0.0.1:0",
            "--bearer-file",
            sym_tok.to_str().unwrap(),
        ]);
        assert_exit_code("unix symlink --bearer-file", &out_sym_tok, 3);

        let real_log = dir.join("real.ndjson");
        fs::write(&real_log, b"").expect("seed log");
        let sym_log = dir.join("sym.ndjson");
        symlink(&real_log, &sym_log).expect("symlink log");
        let ok_tok = dir.join("ok_600.token");
        fs::write(&ok_tok, b"0123456789abcdef0123456789abcdef").expect("write ok tok");
        fs::set_permissions(&ok_tok, fs::Permissions::from_mode(0o600)).expect("chmod 600");
        let out_sym_log = run_bin(&[
            "serve",
            "--bind",
            "127.0.0.1:0",
            "--bearer-file",
            ok_tok.to_str().unwrap(),
            "--telemetry-log",
            sym_log.to_str().unwrap(),
        ]);
        assert_exit_code("unix symlink --telemetry-log", &out_sym_log, 3);
    }

    // 6. CLI argument misuse fails closed with exit 2.
    let tok_s = tok_path.to_str().unwrap();
    let log_s = log_path.to_str().unwrap();
    let usage_cases: &[(&str, &[&str])] = &[
        (
            "raw --bearer rejected",
            &["serve", "--bearer", "secret-val"],
        ),
        ("raw --token rejected", &["serve", "--token", "secret-val"]),
        ("missing token source", &["serve", "--bind", "127.0.0.1:0"]),
        (
            "conflicting token flags",
            &[
                "serve",
                "--bearer-file",
                tok_s,
                "--generate-bearer-file",
                log_s,
            ],
        ),
        (
            "--force with --bearer-file",
            &["serve", "--bearer-file", tok_s, "--force"],
        ),
        (
            "invalid --ablation",
            &[
                "serve",
                "--bearer-file",
                tok_s,
                "--ablation",
                "unknown_mode",
            ],
        ),
        (
            "--max-requests 0",
            &["serve", "--bearer-file", tok_s, "--max-requests", "0"],
        ),
        (
            "--max-connections 0",
            &["serve", "--bearer-file", tok_s, "--max-connections", "0"],
        ),
        (
            "token aliases telemetry-log",
            &["serve", "--bearer-file", tok_s, "--telemetry-log", tok_s],
        ),
    ];
    for (label, args) in usage_cases {
        let out = run_bin(args);
        assert_exit_code(label, &out, 2);
    }

    let _ = fs::remove_dir_all(&dir);
}
