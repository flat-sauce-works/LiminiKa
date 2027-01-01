// name: apps/liminika/cli/tests/env_resilience_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Non-standard host-environment resilience E2E tests (`0 unsafe`, `0` external deps, 3-OS
//! deterministic, RAII temp-dir and child-process cleanup on unwind/panic):
//! 1. Japanese + ASCII space root directory (`\u{4E00}\u{6642} \u{30C6}\u{30B9}\u{30C8}_\u{65E5}\u{672C}\u{8A9E}`)
//!    through `FsSlotStore`, `OwnerOnlyAppendFile` (`FsNdjsonTelemetrySink`), and real-process
//!    `liminika serve` with Windows NTFS ACL / Unix `0o600` verification.
//! 2. CRLF (`\r\n`) vs LF (`\n`) mixed `.lmnk` and `.txt` payload normalization determinism.
//! 3. Non-UTC child-process timezones (`TZ=UTC`, `TZ=Asia/Tokyo`, `TZ=America/New_York`) producing
//!    byte-identical `liminika verify --conformance` and deterministic `liminika serve` outputs.
//! 4. `#[cfg(unix)]` isolated `umask 0000` subprocess (`sh -c 'umask 0000 && exec "$@"'`) proving
//!    generated bearer and telemetry log files remain strictly `0o600` without mutating test-runner
//!    process umask.
//! 5. Real-process `liminika verify --conformance` CLI exit-code and host-path-free JSON verification.

use std::collections::hash_map::RandomState;
use std::fs;
use std::hash::BuildHasher as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use liminika_kit::{ColdTelemetrySink as _, FsNdjsonTelemetrySink, open_fs_slot_store};
#[cfg(windows)]
use liminika_platform_process::WindowsSystem32AclEnforcer;
#[cfg(windows)]
use liminika_runtime::FileAclEnforcer as _;
use liminika_runtime::{RawSlotStore as _, escape_json, find_host_path_fragment};

static ENV_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

// Unicode escapes for Japanese + space path segment (0 raw CJK bytes in source).
const JP_SPACE_SEGMENT: &str = "\u{4E00}\u{6642} \u{30C6}\u{30B9}\u{30C8}_\u{65E5}\u{672C}\u{8A9E}";

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_liminika")
}

/// RAII temporary directory guard cleaning up recursively even if a test assertion panics.
struct TempDirGuard {
    root: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let seq = ENV_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let salt = RandomState::new().hash_one((pid, seq, std::thread::current().id(), label));
        let root =
            std::env::temp_dir().join(format!("liminika_env_res_{label}_{pid}_{seq}_{salt:016x}"));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp root");
        Self { root }
    }

    fn path(&self) -> &Path {
        &self.root
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// RAII child process guard guaranteeing `kill()` + `wait()` on unwind/panic.
struct ChildProcessGuard {
    child: Option<Child>,
}

impl ChildProcessGuard {
    fn from_command(mut cmd: Command) -> Self {
        let child = cmd
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn child process");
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

    fn wait(mut self) -> ExitStatus {
        let mut child = self.child.take().expect("child present");
        child.wait().expect("wait child")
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

fn run_bin_with_env(args: &[&str], envs: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(bin_path());
    cmd.args(args).stdin(Stdio::null());
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    cmd.output().expect("run liminika binary")
}

fn assert_owner_only_file(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = fs::metadata(path).expect("stat file").permissions().mode() & 0o777;
        assert_eq!(
            mode,
            0o600,
            "expected strict 0o600 permissions on {}, got {mode:o}",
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
    let needle = format!("\"{key}\":");
    let start = json
        .find(&needle)
        .unwrap_or_else(|| panic!("missing key {key} in {json}"))
        + needle.len();
    let tail = json[start..].trim_start();
    let inner = tail
        .strip_prefix('"')
        .unwrap_or_else(|| panic!("expected string value for {key} in {json}"));
    let end = inner.find('"').expect("closing quote");
    &inner[..end]
}

fn send_http_request(addr: &str, raw_req: &[u8]) -> String {
    let mut stream = TcpStream::connect(addr).expect("connect loopback");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .expect("write timeout");
    stream.write_all(raw_req).expect("write request");
    stream.flush().expect("flush request");
    let _ = stream.shutdown(Shutdown::Write);

    let mut out = Vec::new();
    let mut chunk = [0u8; 64];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&chunk[..n]),
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => panic!("TCP read error after {} bytes: {err}", out.len()),
        }
    }
    String::from_utf8(out).expect("utf8 HTTP response")
}

#[test]
fn japanese_and_space_path_works_across_slot_store_append_log_and_serve_e2e() {
    let tmp = TempDirGuard::new("jp_space");
    let jp_dir = tmp.path().join(JP_SPACE_SEGMENT);
    fs::create_dir_all(&jp_dir).expect("create japanese + space dir");

    // 1. FsSlotStore round-trip + owner-only ACL inside Japanese + space directory.
    let store_root = jp_dir.join("slot_store");
    let store = open_fs_slot_store(&store_root).expect("open FsSlotStore in jp+space dir");

    let payload = b"LMNK_SLOT_ENV_RESILIENCE_PAYLOAD_01";
    let alpha_key = liminika_runtime::ValidatedRelKey::parse("spaces/alpha.lmnkl").expect("key");
    store
        .write_confined_slot_atomic(&alpha_key, payload)
        .expect("write slot in jp+space dir");
    let loaded = store
        .read_confined_slot(&alpha_key, 4096)
        .expect("read slot in jp+space dir")
        .expect("slot present");
    assert_eq!(loaded, payload);
    assert_owner_only_file(&store_root.join("spaces").join("alpha.lmnkl"));

    // 2. OwnerOnlyAppendFile (FsNdjsonTelemetrySink) inside Japanese + space directory.
    let sink_path = jp_dir.join("direct_append.ndjson");
    let mut sink = FsNdjsonTelemetrySink::open(&sink_path, 65_536)
        .expect("open FsNdjsonTelemetrySink in jp+space dir");
    sink.emit_ndjson_line("{\"ok\":true,\"step_seq\":1}")
        .expect("append ndjson line");
    sink.flush().expect("flush ndjson");
    drop(sink);
    assert_owner_only_file(&sink_path);
    let sink_text = fs::read_to_string(&sink_path).expect("read ndjson");
    assert_eq!(sink_text, "{\"ok\":true,\"step_seq\":1}\n");

    // 3. Real `liminika serve` process storing bearer file and telemetry log under Japanese + space dir.
    let bearer_path = jp_dir.join("srv.bearer");
    let log_path = jp_dir.join("srv.ndjson");
    let bearer_str = bearer_path.to_str().expect("utf8 bearer path");
    let log_str = log_path.to_str().expect("utf8 log path");

    let mut cmd = Command::new(bin_path());
    cmd.args([
        "serve",
        "--shadow",
        "--bind",
        "127.0.0.1:0",
        "--generate-bearer-file",
        bearer_str,
        "--telemetry-log",
        log_str,
        "--max-requests",
        "2",
        "--json",
    ]);
    let mut proc_guard = ChildProcessGuard::from_command(cmd);
    let mut reader = BufReader::new(proc_guard.take_stdout());

    let mut ready_line = String::new();
    let n = reader.read_line(&mut ready_line).expect("read ready line");
    assert!(n > 0, "expected ready JSON line");
    let ready = ready_line.trim_end();
    assert!(ready.contains("\"event\":\"ready\""));
    assert_eq!(find_host_path_fragment(ready), None);
    assert!(!ready.contains(JP_SPACE_SEGMENT));

    assert_owner_only_file(&bearer_path);
    let secret = fs::read_to_string(&bearer_path).expect("read bearer");
    let addr = extract_json_string_value(ready, "bind").to_string();

    let health = send_http_request(
        &addr,
        format!(
            "GET /v1/health HTTP/1.1\r\nHost: {addr}\r\n\
             Authorization: Bearer {secret}\r\nConnection: close\r\n\r\n"
        )
        .as_bytes(),
    );
    assert!(health.starts_with("HTTP/1.1 200 OK\r\n"));

    let step_body = r#"{"ablation_stage":0,"root_base_cost":20,"locality_sig":77}"#;
    let step_resp = send_http_request(
        &addr,
        format!(
            "POST /v1/shadow/step HTTP/1.1\r\nHost: {addr}\r\n\
             Authorization: Bearer {secret}\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n{step_body}",
            step_body.len()
        )
        .as_bytes(),
    );
    assert!(step_resp.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(step_resp.contains("\"step_seq\":0"));
    assert!(step_resp.contains("\"untrusted_ingress\":true"));

    let status = proc_guard.wait();
    assert!(status.success(), "serve exited with {status:?}");
    assert_owner_only_file(&log_path);
    let log_text = fs::read_to_string(&log_path).expect("read serve telemetry log");
    assert!(log_text.contains("\"step_seq\":0"));
}

#[test]
fn crlf_and_lf_mixed_lmnk_and_txt_produce_identical_check_inspect_and_simulate_outputs() {
    let tmp = TempDirGuard::new("crlf_lf");
    let lf_src = concat!(
        "// name: env_crlf.lmnk\n",
        "// SPDX-License-Identifier: MIT OR Apache-2.0\n",
        "\n",
        "lmnk 1.0\n",
        "\n",
        "space root_public {\n",
        "    cadence = 1h\n",
        "    port p0 { slot = 0 role = anchor tags = pinned_guard restrict = pinned }\n",
        "    port p1 { slot = 1 role = subspace }\n",
        "    lane pub_lane { ports = p0 | p1 required = p0 bypass_ok = true }\n",
        "}\n",
        "\n",
        "space child_pub {\n",
        "    parents = root_public:p1\n",
        "    cadence = 30m\n",
        "}\n"
    );
    let crlf_src = lf_src.replace('\n', "\r\n");
    let mixed_src = lf_src
        .lines()
        .enumerate()
        .map(|(i, line)| {
            if i % 2 == 0 {
                format!("{line}\r\n")
            } else {
                format!("{line}\n")
            }
        })
        .collect::<String>();

    let lf_path = tmp.path().join("lf.lmnk");
    let crlf_path = tmp.path().join("crlf.lmnk");
    let mixed_path = tmp.path().join("mixed.lmnk");
    fs::write(&lf_path, lf_src.as_bytes()).expect("write lf");
    fs::write(&crlf_path, crlf_src.as_bytes()).expect("write crlf");
    fs::write(&mixed_path, mixed_src.as_bytes()).expect("write mixed");

    let run_check = |p: &Path| {
        let out = run_bin_with_env(&["check", p.to_str().expect("utf8"), "--json"], &[]);
        assert_eq!(out.status.code(), Some(0));
        String::from_utf8(out.stdout).expect("utf8")
    };
    let c_lf = run_check(&lf_path);
    let c_crlf = run_check(&crlf_path);
    let c_mixed = run_check(&mixed_path);

    let extract_crc = |s: &str, key: &str| extract_json_string_value(s, key).to_string();
    assert_eq!(
        extract_crc(&c_lf, "public_base_crc32"),
        extract_crc(&c_crlf, "public_base_crc32")
    );
    assert_eq!(
        extract_crc(&c_lf, "public_base_crc32"),
        extract_crc(&c_mixed, "public_base_crc32")
    );
    assert_eq!(
        extract_crc(&c_lf, "map_crc32"),
        extract_crc(&c_crlf, "map_crc32")
    );
    assert_eq!(
        extract_crc(&c_lf, "map_crc32"),
        extract_crc(&c_mixed, "map_crc32")
    );

    let run_mermaid = |p: &Path| {
        let out = run_bin_with_env(&["inspect", p.to_str().expect("utf8"), "--mermaid"], &[]);
        assert_eq!(out.status.code(), Some(0));
        out.stdout
    };
    assert_eq!(run_mermaid(&lf_path), run_mermaid(&crlf_path));
    assert_eq!(run_mermaid(&lf_path), run_mermaid(&mixed_path));

    let run_sim = |p: &Path| {
        let out = run_bin_with_env(
            &[
                "verify",
                p.to_str().expect("utf8"),
                "--simulate",
                "--steps",
                "12",
                "--json",
            ],
            &[],
        );
        assert_eq!(out.status.code(), Some(0));
        String::from_utf8(out.stdout).expect("utf8")
    };
    assert_eq!(
        extract_crc(&run_sim(&lf_path), "public_base_crc32"),
        extract_crc(&run_sim(&crlf_path), "public_base_crc32")
    );

    // On-disk `.txt` CRLF vs LF fragments sent through `liminika serve` must yield identical
    // `stable_prefix_digest`, `mediate_friction_q7`, and `lanes4_raw`.
    let lf_txt_src = "alpha baseline\n\u{6771}\u{4EAC}\u{306E}\u{8981}\u{7D04}\ngamma rule\n";
    let crlf_txt_src = lf_txt_src.replace('\n', "\r\n");
    let lf_txt_path = tmp.path().join("frag_lf.txt");
    let crlf_txt_path = tmp.path().join("frag_crlf.txt");
    fs::write(&lf_txt_path, lf_txt_src.as_bytes()).expect("write lf txt");
    fs::write(&crlf_txt_path, crlf_txt_src.as_bytes()).expect("write crlf txt");

    let run_serve_txt_digest = |txt_path: &Path, label: &str| -> String {
        let raw_txt = fs::read_to_string(txt_path).expect("read on-disk txt");
        let bearer_path = tmp.path().join(format!("{label}.bearer"));
        let bearer_str = bearer_path.to_str().expect("utf8 bearer");
        let mut cmd = Command::new(bin_path());
        cmd.args([
            "serve",
            "--shadow",
            "--bind",
            "127.0.0.1:0",
            "--generate-bearer-file",
            bearer_str,
            "--max-requests",
            "1",
            "--json",
        ]);
        let mut proc_guard = ChildProcessGuard::from_command(cmd);
        let mut reader = BufReader::new(proc_guard.take_stdout());
        let mut ready_line = String::new();
        let n = reader.read_line(&mut ready_line).expect("read ready");
        assert!(n > 0);
        let addr = extract_json_string_value(ready_line.trim_end(), "bind").to_string();
        let secret = fs::read_to_string(&bearer_path).expect("read bearer");
        let esc = escape_json(&raw_txt);
        let body = format!(
            "{{\"ablation_stage\":2,\"anchor_fragment\":\"{esc}\",\"pull_fragment\":\"{esc}\"}}"
        );
        let resp = send_http_request(
            &addr,
            format!(
                "POST /v1/shadow/step HTTP/1.1\r\nHost: {addr}\r\n\
                 Authorization: Bearer {secret}\r\nContent-Length: {}\r\n\
                 Connection: close\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        );
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(proc_guard.wait().success());
        let (_, json_body) = resp.split_once("\r\n\r\n").expect("http body");
        json_body.to_string()
    };
    let txt_lf_body = run_serve_txt_digest(&lf_txt_path, "txt_lf");
    let txt_crlf_body = run_serve_txt_digest(&crlf_txt_path, "txt_crlf");
    assert_eq!(txt_lf_body, txt_crlf_body);
}

#[test]
fn non_utc_timezones_preserve_byte_identical_verify_conformance_and_serve_outputs() {
    let args = [
        "verify",
        "--conformance",
        "--target",
        "all",
        "--seed",
        "7",
        "--seeds",
        "2",
        "--steps",
        "16",
        "--json",
    ];
    let utc = run_bin_with_env(&args, &[("TZ", "UTC")]);
    let tokyo = run_bin_with_env(&args, &[("TZ", "Asia/Tokyo")]);
    let jst_posix = run_bin_with_env(&args, &[("TZ", "JST-9")]);
    let ny = run_bin_with_env(&args, &[("TZ", "America/New_York")]);

    assert_eq!(utc.status.code(), Some(0));
    assert_eq!(tokyo.status.code(), Some(0));
    assert_eq!(jst_posix.status.code(), Some(0));
    assert_eq!(ny.status.code(), Some(0));
    assert_eq!(utc.stdout, tokyo.stdout);
    assert_eq!(utc.stdout, jst_posix.stdout);
    assert_eq!(utc.stdout, ny.stdout);

    let json = String::from_utf8(utc.stdout).expect("utf8 json");
    assert!(json.contains("\"ok\": true"));
    assert!(json.contains("\"seeds_evaluated\": 2"));
    assert_eq!(find_host_path_fragment(&json), None);

    // Also confirm `liminika serve` runs deterministically under TZ=Asia/Tokyo.
    let tmp = TempDirGuard::new("tz_serve");
    let bearer_path = tmp.path().join("tz.bearer");
    let bearer_str = bearer_path.to_str().expect("utf8");
    let mut cmd = Command::new(bin_path());
    cmd.env("TZ", "Asia/Tokyo").args([
        "serve",
        "--shadow",
        "--bind",
        "127.0.0.1:0",
        "--generate-bearer-file",
        bearer_str,
        "--max-requests",
        "1",
        "--json",
    ]);
    let mut proc_guard = ChildProcessGuard::from_command(cmd);
    let mut reader = BufReader::new(proc_guard.take_stdout());
    let mut ready_line = String::new();
    let n = reader.read_line(&mut ready_line).expect("read ready");
    assert!(n > 0);
    let addr = extract_json_string_value(ready_line.trim_end(), "bind").to_string();
    let secret = fs::read_to_string(&bearer_path).expect("read secret");
    let resp = send_http_request(
        &addr,
        format!(
            "GET /v1/health HTTP/1.1\r\nHost: {addr}\r\n\
             Authorization: Bearer {secret}\r\nConnection: close\r\n\r\n"
        )
        .as_bytes(),
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(proc_guard.wait().success());
}

#[cfg(unix)]
#[test]
fn unix_umask_0000_isolated_subprocess_still_enforces_strict_0600_files() {
    use std::os::unix::fs::PermissionsExt as _;

    let tmp = TempDirGuard::new("unix_umask0000");
    let bearer_path = tmp.path().join("umask0000.bearer");
    let log_path = tmp.path().join("umask0000.ndjson");
    let bearer_str = bearer_path.to_str().expect("utf8 bearer");
    let log_str = log_path.to_str().expect("utf8 log");

    let mut cmd = Command::new("sh");
    cmd.args([
        "-c",
        r#"umask 0000 && exec "$@""#,
        "sh",
        bin_path(),
        "serve",
        "--shadow",
        "--bind",
        "127.0.0.1:0",
        "--generate-bearer-file",
        bearer_str,
        "--telemetry-log",
        log_str,
        "--max-requests",
        "1",
        "--json",
    ]);
    let mut proc_guard = ChildProcessGuard::from_command(cmd);
    let mut reader = BufReader::new(proc_guard.take_stdout());

    let mut ready_line = String::new();
    let n = reader.read_line(&mut ready_line).expect("read ready");
    assert!(n > 0, "expected ready line under umask 0000");
    let addr = extract_json_string_value(ready_line.trim_end(), "bind").to_string();

    let bearer_mode = fs::metadata(&bearer_path)
        .expect("stat bearer")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(bearer_mode, 0o600, "bearer mode leaked under umask 0000");

    let secret = fs::read_to_string(&bearer_path).expect("read bearer");
    let resp = send_http_request(
        &addr,
        format!(
            "GET /v1/health HTTP/1.1\r\nHost: {addr}\r\n\
             Authorization: Bearer {secret}\r\nConnection: close\r\n\r\n"
        )
        .as_bytes(),
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(proc_guard.wait().success());

    let log_mode = fs::metadata(&log_path)
        .expect("stat telemetry log")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(
        log_mode, 0o600,
        "telemetry log mode leaked under umask 0000"
    );
}

#[test]
fn verify_conformance_cli_real_process_covers_all_targets_text_json_and_usage_errors() {
    for target in ["runtime", "shadow", "gateway", "integrity", "all"] {
        let out = run_bin_with_env(
            &[
                "verify",
                "--conformance",
                "--target",
                target,
                "--seed",
                "3",
                "--seeds",
                "2",
                "--steps",
                "12",
                "--json",
            ],
            &[],
        );
        assert_eq!(out.status.code(), Some(0), "target={target} failed");
        let stdout = String::from_utf8(out.stdout).expect("utf8");
        assert!(stdout.contains("\"ok\": true"));
        assert!(stdout.contains(&format!("\"target\": \"{target}\"")));
        assert_eq!(find_host_path_fragment(&stdout), None);
    }

    let text_out = run_bin_with_env(
        &[
            "verify",
            "--conformance",
            "--target",
            "all",
            "--seed",
            "0",
            "--steps",
            "10",
        ],
        &[],
    );
    assert_eq!(text_out.status.code(), Some(0));
    let text_stdout = String::from_utf8(text_out.stdout).expect("utf8");
    assert!(text_stdout.starts_with("VERIFY_OK target=all "));

    // Misuse returns exit code 2 and clean error JSON under --json.
    let bad = run_bin_with_env(
        &[
            "verify",
            "--conformance",
            "--target",
            "invalid_target",
            "--json",
        ],
        &[],
    );
    assert_eq!(bad.status.code(), Some(2));
    let bad_stdout = String::from_utf8(bad.stdout).expect("utf8");
    assert!(bad_stdout.contains("\"error_code\": \"usage_error\""));
    assert!(bad_stdout.contains("\"exit_code\": 2"));
}
