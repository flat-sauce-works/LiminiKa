// name: tools/bench/src/sidecar.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strict numeric-loopback HTTP/1.1 helpers and non-panicking RAII sidecar lifecycle manager.
//!
//! Enforces strict loopback-only targets (`127.0.0.1` or `[::1]`), `shell = false` fixed-argument
//! spawning, dedicated raw log redirection, bounded ephemeral port retries, sanitized `/props`
//! capture, single-restart recovery, and non-panicking RAII `Drop` cleanup with Windows-safe
//! directory removal retries.

use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use liminika_llama::LoopbackTarget;
use liminika_platform_net::{
    LoopbackBindSpec, LoopbackDeadlineReader, LoopbackEndpoint as NetLoopbackEndpoint,
    LoopbackHost, LoopbackListenerConfig, LoopbackTransportConfig, MonotonicStopwatch,
    TcpLoopbackConnector, TcpLoopbackListener,
};

use crate::json::{JsonValue, parse_json};
use crate::provenance::{
    find_host_path_violation, has_disallowed_control_or_bidi, sanitize_server_props,
};
use crate::session::mint_one_public_egress_permit;

/// Maximum HTTP response payload accepted by loopback control endpoints (`8 MiB`).
pub const MAX_HTTP_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

/// Maximum bind/startup retry attempts when allocating an ephemeral loopback port.
const MAX_START_ATTEMPTS: usize = 3;

/// Maximum non-panicking cleanup retry rounds for ephemeral temporary directories.
const MAX_DIR_CLEANUP_ATTEMPTS: usize = 10;

static EPHEMERAL_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

/// Validated strict numeric loopback endpoint (`127.0.0.1` or `::1` with non-zero port).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopbackEndpoint {
    /// Canonical numeric host literal (`"127.0.0.1"` or `"::1"`).
    pub host: String,
    /// Non-zero TCP port (`1..=65535`).
    pub port: u16,
}

impl LoopbackEndpoint {
    /// Validates and constructs a numeric loopback endpoint fail-closed.
    ///
    /// # Errors
    /// Rejects any non-loopback host (including `"localhost"`), control/BiDi characters, or port
    /// `0`.
    pub fn new(host: &str, port: u16) -> Result<Self, String> {
        if has_disallowed_control_or_bidi(host) {
            return Err("loopback host contains disallowed control or BiDi characters".to_string());
        }
        let canonical = match host.trim() {
            "127.0.0.1" => "127.0.0.1",
            "::1" | "[::1]" => "::1",
            other => return Err(format!("non_loopback_host_rejected: {other}")),
        };
        if port == 0 {
            return Err("invalid_loopback_port: 0".to_string());
        }
        Ok(Self {
            host: canonical.to_string(),
            port,
        })
    }

    /// Parses `127.0.0.1:PORT`, `[::1]:PORT`, `http://127.0.0.1:PORT`, or `http://[::1]:PORT`
    /// fail-closed.
    ///
    /// # Errors
    /// Rejects non-HTTP schemes, non-loopback hosts, embedded credentials, path suffixes, or
    /// invalid ports.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || has_disallowed_control_or_bidi(trimmed) {
            return Err("invalid loopback endpoint".to_string());
        }
        let rest = if let Some(after) = trimmed.strip_prefix("http://") {
            after
        } else if trimmed.contains("://") {
            return Err(format!("unsupported endpoint scheme: {trimmed}"));
        } else {
            trimmed
        };
        let authority = rest.strip_suffix('/').unwrap_or(rest);
        if authority.contains('/')
            || authority.contains('?')
            || authority.contains('#')
            || authority.contains('@')
        {
            return Err(format!(
                "endpoint must contain only numeric loopback host:port: {trimmed}"
            ));
        }
        let (host, port_str) = if let Some(after_lb) = authority.strip_prefix('[') {
            let (h, tail) = after_lb
                .split_once("]:")
                .ok_or_else(|| format!("malformed IPv6 loopback endpoint: {trimmed}"))?;
            (h, tail)
        } else {
            authority
                .rsplit_once(':')
                .ok_or_else(|| format!("missing port in loopback endpoint: {trimmed}"))?
        };
        let port = port_str
            .parse::<u16>()
            .map_err(|_| format!("invalid_loopback_port: {port_str}"))?;
        Self::new(host, port)
    }

    /// Returns the validated `liminika-platform-net` numeric loopback endpoint.
    ///
    /// # Errors
    /// Propagates any endpoint validation failure.
    pub fn to_net_endpoint(&self) -> Result<NetLoopbackEndpoint, String> {
        let res = if self.host == "::1" {
            NetLoopbackEndpoint::ipv6_loopback(self.port)
        } else {
            NetLoopbackEndpoint::ipv4_loopback(self.port)
        };
        res.map_err(|e| format!("invalid platform-net loopback endpoint: {e:?}"))
    }

    /// Returns the HTTP `Host` header value (`127.0.0.1:PORT` or `[::1]:PORT`).
    #[must_use]
    pub fn host_header(&self) -> String {
        if self.host == "::1" {
            format!("[::1]:{}", self.port)
        } else {
            format!("127.0.0.1:{}", self.port)
        }
    }

    /// Converts this endpoint into a `liminika-llama` [`LoopbackTarget`].
    ///
    /// # Errors
    /// Propagates any target validation failure.
    pub fn to_loopback_target(&self) -> Result<LoopbackTarget, String> {
        let res = if self.host == "::1" {
            LoopbackTarget::ipv6_loopback(self.port)
        } else {
            LoopbackTarget::ipv4_loopback(self.port)
        };
        res.map_err(|e| format!("invalid loopback target: {e:?}"))
    }
}

/// Allocates an ephemeral IPv4 loopback TCP port strictly via `liminika-platform-net`.
///
/// # Errors
/// Returns an error if binding `127.0.0.1:0` fails.
pub fn allocate_ephemeral_loopback_port() -> Result<u16, String> {
    let listener = TcpLoopbackListener::bind(
        LoopbackBindSpec::ephemeral_on(LoopbackHost::ipv4_localhost()),
        LoopbackListenerConfig::conservative(),
    )
    .map_err(|e| format!("failed to allocate ephemeral loopback port: {e:?}"))?;
    Ok(listener.local_endpoint().port())
}

fn decode_chunked_body(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel_end) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            return Err("truncated chunked transfer size line".to_string());
        };
        let size_line = std::str::from_utf8(&raw[pos..pos + rel_end])
            .map_err(|_| "invalid UTF-8 in chunk size line".to_string())?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|_| format!("invalid chunk size `{hex_part}`"))?;
        pos += rel_end + 2;
        if chunk_len == 0 {
            let tail = &raw[pos..];
            if !tail.starts_with(b"\r\n") && !tail.windows(4).any(|w| w == b"\r\n\r\n") {
                return Err("truncated chunked body: missing terminal trailer CRLF".to_string());
            }
            return Ok(out);
        }
        let end = pos
            .checked_add(chunk_len)
            .ok_or_else(|| "chunk length overflow".to_string())?;
        let next_pos = end
            .checked_add(2)
            .ok_or_else(|| "chunk trailer length overflow".to_string())?;
        if next_pos > raw.len() || &raw[end..next_pos] != b"\r\n" {
            return Err("truncated chunked body payload".to_string());
        }
        if out.len().saturating_add(chunk_len) > MAX_HTTP_RESPONSE_BYTES {
            return Err("decoded chunked HTTP response exceeded byte cap".to_string());
        }
        out.extend_from_slice(&raw[pos..end]);
        pos = next_pos;
    }
    Err("truncated chunked body: missing terminal zero chunk".to_string())
}

fn parse_http_response(raw: &[u8]) -> Result<(u16, JsonValue), String> {
    let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Err("malformed HTTP response: missing header terminator".to_string());
    };
    let head_str = std::str::from_utf8(&raw[..hdr_end])
        .map_err(|_| "HTTP response header is not valid UTF-8".to_string())?;
    let mut lines = head_str.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| "empty HTTP response status line".to_string())?;
    let mut parts = status_line.split_whitespace();
    let proto = parts.next().unwrap_or("");
    if !proto.starts_with("HTTP/1.") {
        return Err(format!("unsupported HTTP protocol `{proto}`"));
    }
    let status = parts
        .next()
        .ok_or_else(|| "missing HTTP status code".to_string())?
        .parse::<u16>()
        .map_err(|_| "invalid HTTP status code".to_string())?;

    let mut is_chunked = false;
    let mut content_len: Option<usize> = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            } else if key.eq_ignore_ascii_case("content-length") {
                let parsed = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid HTTP Content-Length `{val}`"))?;
                if let Some(prev) = content_len
                    && prev != parsed
                {
                    return Err("conflicting duplicate HTTP Content-Length headers".to_string());
                }
                content_len = Some(parsed);
            }
        }
    }

    let raw_body = &raw[hdr_end + 4..];
    let body_bytes = if is_chunked {
        decode_chunked_body(raw_body)?
    } else if let Some(n) = content_len {
        if raw_body.len() < n {
            return Err("truncated HTTP response body".to_string());
        }
        raw_body[..n].to_vec()
    } else {
        raw_body.to_vec()
    };

    if body_bytes.is_empty() {
        return Ok((status, JsonValue::Null));
    }
    let text = String::from_utf8_lossy(&body_bytes);
    match parse_json(&text) {
        Ok(val) => Ok((status, val)),
        Err(_) => Ok((status, JsonValue::Str(text.into_owned()))),
    }
}

fn http_loopback_request(
    endpoint: &LoopbackEndpoint,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    timeout: Duration,
) -> Result<(u16, JsonValue), String> {
    if !path.starts_with('/') || has_disallowed_control_or_bidi(path) {
        return Err(format!("invalid loopback HTTP path: {path}"));
    }
    if timeout.is_zero() {
        return Err("HTTP timeout must be > 0".to_string());
    }
    let timeout_ms = u64::try_from(timeout.as_millis())
        .unwrap_or(u64::from(u32::MAX))
        .clamp(1, u64::from(u32::MAX));
    let net_ep = endpoint.to_net_endpoint()?;
    let permit = mint_one_public_egress_permit()?;
    let connector = TcpLoopbackConnector::new(LoopbackTransportConfig {
        connect_timeout_ms: timeout_ms,
        read_timeout_ms: timeout_ms,
        turn_deadline_ms: timeout_ms,
    });
    let mut stream = connector
        .connect_with_permit(net_ep, permit)
        .map_err(|e| format!("loopback connect failed ({net_ep:?}): {e:?}"))?;

    let host_hdr = endpoint.host_header();
    let req_head = if let Some(payload) = body {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {host_hdr}\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: {host_hdr}\r\nConnection: close\r\n\r\n")
    };

    stream
        .write_all(req_head.as_bytes())
        .map_err(|e| format!("loopback write headers failed: {e}"))?;
    if let Some(payload) = body {
        stream
            .write_all(payload)
            .map_err(|e| format!("loopback write body failed: {e}"))?;
    }
    stream
        .flush()
        .map_err(|e| format!("loopback flush failed: {e}"))?;

    let stopwatch = MonotonicStopwatch::start_with_deadline_ms(timeout_ms)
        .map_err(|e| format!("loopback deadline init failed: {e:?}"))?;
    let mut reader = LoopbackDeadlineReader::new(&mut stream, stopwatch, timeout_ms);
    let mut raw = Vec::new();
    let mut buf = [0u8; 4_096];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if raw.len().saturating_add(n) > MAX_HTTP_RESPONSE_BYTES {
                    return Err("loopback HTTP response exceeded 8 MiB safety cap".to_string());
                }
                raw.extend_from_slice(&buf[..n]);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("loopback read failed: {e}")),
        }
    }
    parse_http_response(&raw)
}

/// Issues a strict numeric-loopback `GET` request bypassing system HTTP proxies.
///
/// # Errors
/// Returns an error on invalid path, connection/timeout failure, or malformed HTTP response.
pub fn http_get_loopback_json(
    endpoint: &LoopbackEndpoint,
    path: &str,
    timeout: Duration,
) -> Result<(u16, JsonValue), String> {
    http_loopback_request(endpoint, "GET", path, None, timeout)
}

/// Issues a strict numeric-loopback `POST` request with compact UTF-8 JSON body.
///
/// # Errors
/// Returns an error on invalid path, connection/timeout failure, or malformed HTTP response.
pub fn http_post_loopback_json(
    endpoint: &LoopbackEndpoint,
    path: &str,
    payload: &JsonValue,
    timeout: Duration,
) -> Result<(u16, JsonValue), String> {
    let body = payload.to_compact_json();
    http_loopback_request(endpoint, "POST", path, Some(body.as_bytes()), timeout)
}

/// Configuration for launching a managed local inference sidecar (`shell = false`).
#[derive(Debug, Clone)]
pub struct ManagedSidecarConfig {
    /// Path to the local inference server executable.
    pub inference_bin: PathBuf,
    /// Path to the local model weights file.
    pub model_path: PathBuf,
    /// Logical model alias exposed via `/props` and request routing.
    pub model_alias: String,
    /// Dedicated scratch log file capturing raw stdout/stderr of the sidecar.
    pub log_path: PathBuf,
    /// Context window size (`--ctx-size`).
    pub ctx_size: u32,
    /// Offload layer count (`--n-gpu-layers`).
    pub n_gpu_layers: u32,
    /// Server parallel slot count (`--parallel`).
    pub parallel: u32,
    /// Maximum startup readiness wait in milliseconds.
    pub startup_timeout_ms: u64,
    /// Optional explicit argument override (primarily for deterministic non-GPU process tests).
    pub custom_args: Option<Vec<String>>,
}

/// Builds `(raw_args, pii_free_normalized_flags)` for a managed local inference server.
#[must_use]
pub fn build_sidecar_launch_args(
    cfg: &ManagedSidecarConfig,
    port: u16,
    slot_save_dir: &Path,
) -> (Vec<String>, Vec<String>) {
    let port_s = port.to_string();
    let ctx_s = cfg.ctx_size.to_string();
    let ngl_s = cfg.n_gpu_layers.to_string();
    let par_s = cfg.parallel.to_string();
    let raw = vec![
        "--model".to_string(),
        cfg.model_path.to_string_lossy().into_owned(),
        "--alias".to_string(),
        cfg.model_alias.clone(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port_s,
        "--ctx-size".to_string(),
        ctx_s.clone(),
        "--no-context-shift".to_string(),
        "--n-gpu-layers".to_string(),
        ngl_s.clone(),
        "--parallel".to_string(),
        par_s.clone(),
        "--slots".to_string(),
        "--slot-save-path".to_string(),
        slot_save_dir.to_string_lossy().into_owned(),
        "--cache-ram".to_string(),
        "0".to_string(),
        "--jinja".to_string(),
        "--no-ui".to_string(),
    ];
    let normalized = vec![
        "--alias".to_string(),
        cfg.model_alias.clone(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        "<ephemeral>".to_string(),
        "--ctx-size".to_string(),
        ctx_s,
        "--no-context-shift".to_string(),
        "--n-gpu-layers".to_string(),
        ngl_s,
        "--parallel".to_string(),
        par_s,
        "--slots".to_string(),
        "--slot-save-path".to_string(),
        "<ephemeral_tmp>".to_string(),
        "--cache-ram".to_string(),
        "0".to_string(),
        "--jinja".to_string(),
        "--no-ui".to_string(),
    ];
    (raw, normalized)
}

fn create_ephemeral_slot_dir() -> Result<PathBuf, String> {
    let base = env::temp_dir();
    let pid = std::process::id();
    for _ in 0..16 {
        let seq = EPHEMERAL_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("lmnk_slots_{pid}_{seq}"));
        match fs::create_dir(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("failed to create ephemeral slot dir: {e}")),
        }
    }
    Err("exhausted ephemeral slot directory allocation".to_string())
}

fn remove_dir_bounded_non_panicking(dir: &Path) {
    for attempt in 0..MAX_DIR_CLEANUP_ATTEMPTS {
        if !dir.exists() {
            return;
        }
        if fs::remove_dir_all(dir).is_ok() {
            return;
        }
        if attempt + 1 < MAX_DIR_CLEANUP_ATTEMPTS {
            thread::sleep(Duration::from_millis(25));
        }
    }
}

/// Non-panicking RAII handle for either a managed local sidecar process or an already-running
/// strict numeric-loopback server.
pub struct SidecarHandle {
    managed_cfg: Option<ManagedSidecarConfig>,
    endpoint: LoopbackEndpoint,
    child: Option<Child>,
    slot_save_dir: Option<PathBuf>,
    normalized_launch_flags: Vec<String>,
    props: JsonValue,
    restarts_used: u32,
}

impl SidecarHandle {
    /// Connects to an already-running strict numeric loopback endpoint, validates `/health`
    /// (`200`), and captures sanitized `/props`.
    ///
    /// # Errors
    /// Returns an error if `/health` fails or returns non-200.
    pub fn connect_external(endpoint: LoopbackEndpoint, timeout_ms: u64) -> Result<Self, String> {
        let timeout = Duration::from_millis(timeout_ms.max(100));
        let (status, _) = http_get_loopback_json(&endpoint, "/health", timeout)?;
        if status != 200 {
            return Err(format!(
                "external loopback server /health returned HTTP {status}"
            ));
        }
        let props = match http_get_loopback_json(&endpoint, "/props", timeout) {
            Ok((200, raw)) => sanitize_server_props(&raw),
            _ => JsonValue::Object(Default::default()),
        };
        Ok(Self {
            managed_cfg: None,
            endpoint,
            child: None,
            slot_save_dir: None,
            normalized_launch_flags: Vec::new(),
            props,
            restarts_used: 0,
        })
    }

    /// Launches a managed inference sidecar (`shell = false`) on an ephemeral loopback port with
    /// bounded bind/startup retries and RAII cleanup on error.
    ///
    /// # Errors
    /// Returns an error if spawning, `/health` readiness polling, or setup fails across all
    /// attempts.
    pub fn start_managed(cfg: ManagedSidecarConfig) -> Result<Self, String> {
        let mut last_err = "managed sidecar failed to start".to_string();
        for _ in 0..MAX_START_ATTEMPTS {
            let port = allocate_ephemeral_loopback_port()?;
            let endpoint = LoopbackEndpoint::new("127.0.0.1", port)?;
            let slot_dir = create_ephemeral_slot_dir()?;
            let (raw_args, norm_flags) = match &cfg.custom_args {
                Some(custom) => (custom.clone(), vec!["<custom_managed_process>".to_string()]),
                None => build_sidecar_launch_args(&cfg, port, &slot_dir),
            };
            if let Some(parent) = cfg.log_path.parent()
                && let Err(e) = fs::create_dir_all(parent)
            {
                remove_dir_bounded_non_panicking(&slot_dir);
                return Err(format!("failed to create sidecar log directory: {e}"));
            }
            let stdout_file = match OpenOptions::new()
                .create(true)
                .append(true)
                .open(&cfg.log_path)
            {
                Ok(f) => f,
                Err(e) => {
                    remove_dir_bounded_non_panicking(&slot_dir);
                    return Err(format!("failed to open sidecar log file: {e}"));
                }
            };
            let stderr_file = match stdout_file.try_clone() {
                Ok(f) => f,
                Err(e) => {
                    remove_dir_bounded_non_panicking(&slot_dir);
                    return Err(format!("failed to clone sidecar log handle: {e}"));
                }
            };
            let child = match Command::new(&cfg.inference_bin)
                .args(&raw_args)
                .stdin(Stdio::null())
                .stdout(Stdio::from(stdout_file))
                .stderr(Stdio::from(stderr_file))
                .spawn()
            {
                Ok(c) => c,
                Err(e) => {
                    remove_dir_bounded_non_panicking(&slot_dir);
                    return Err(format!("failed to spawn sidecar binary: {e}"));
                }
            };
            let mut handle = Self {
                managed_cfg: Some(cfg.clone()),
                endpoint,
                child: Some(child),
                slot_save_dir: Some(slot_dir),
                normalized_launch_flags: norm_flags,
                props: JsonValue::Object(Default::default()),
                restarts_used: 0,
            };
            match handle.wait_ready(Duration::from_millis(cfg.startup_timeout_ms.max(500))) {
                Ok(()) => return Ok(handle),
                Err(err) => {
                    last_err = err;
                    handle.close();
                }
            }
        }
        Err(last_err)
    }

    /// Spawns a raw managed child process with an ephemeral temp directory and skips `/health`
    /// polling (used for OS-independent RAII process reaping and temp-dir cleanup verification).
    ///
    /// # Errors
    /// Returns an error if the executable cannot be spawned or temp dir creation fails.
    pub fn spawn_managed_for_lifecycle_test(
        exe: &Path,
        args: &[String],
        extra_env: Option<(&str, &str)>,
        log_path: &Path,
    ) -> Result<Self, String> {
        let port = allocate_ephemeral_loopback_port()?;
        let endpoint = LoopbackEndpoint::new("127.0.0.1", port)?;
        let slot_dir = create_ephemeral_slot_dir()?;
        if let Some(parent) = log_path.parent()
            && let Err(e) = fs::create_dir_all(parent)
        {
            remove_dir_bounded_non_panicking(&slot_dir);
            return Err(format!("failed creating log dir: {e}"));
        }
        let stdout_file = match File::create(log_path) {
            Ok(f) => f,
            Err(e) => {
                remove_dir_bounded_non_panicking(&slot_dir);
                return Err(format!("failed creating log file: {e}"));
            }
        };
        let stderr_file = match stdout_file.try_clone() {
            Ok(f) => f,
            Err(e) => {
                remove_dir_bounded_non_panicking(&slot_dir);
                return Err(format!("failed cloning log file: {e}"));
            }
        };
        let mut cmd = Command::new(exe);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::from(stdout_file))
            .stderr(Stdio::from(stderr_file));
        if let Some((k, v)) = extra_env {
            cmd.env(k, v);
        }
        let child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                remove_dir_bounded_non_panicking(&slot_dir);
                return Err(format!("failed spawning lifecycle test child: {e}"));
            }
        };
        Ok(Self {
            managed_cfg: None,
            endpoint,
            child: Some(child),
            slot_save_dir: Some(slot_dir),
            normalized_launch_flags: Vec::new(),
            props: JsonValue::Object(Default::default()),
            restarts_used: 0,
        })
    }

    fn wait_ready(&mut self, timeout: Duration) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        let mut last_err = "startup_timeout".to_string();
        while Instant::now() < deadline {
            if let Some(child) = self.child.as_mut()
                && let Ok(Some(status)) = child.try_wait()
            {
                return Err(format!("sidecar exited prematurely with status {status}"));
            }
            match http_get_loopback_json(&self.endpoint, "/health", Duration::from_secs(2)) {
                Ok((200, _)) => {
                    if let Ok((200, raw)) =
                        http_get_loopback_json(&self.endpoint, "/props", Duration::from_secs(5))
                    {
                        self.props = sanitize_server_props(&raw);
                    }
                    return Ok(());
                }
                Ok((code, _)) => last_err = format!("health_status_{code}"),
                Err(err) => last_err = err,
            }
            thread::sleep(Duration::from_millis(200));
        }
        Err(format!("sidecar failed to become ready: {last_err}"))
    }

    /// Performs at most one managed sidecar restart recovery, or re-probes an external endpoint.
    ///
    /// # Errors
    /// Fails closed when the single-restart recovery budget is exhausted or restart fails.
    pub fn restart_once(&mut self) -> Result<(), String> {
        if self.restarts_used >= 1 {
            return Err("sidecar single-restart recovery budget exhausted".to_string());
        }
        self.restarts_used += 1;
        if let Some(cfg) = self.managed_cfg.clone() {
            self.close();
            let mut replacement = Self::start_managed(cfg)?;
            replacement.restarts_used = self.restarts_used;
            *self = replacement;
            Ok(())
        } else {
            let (status, _) =
                http_get_loopback_json(&self.endpoint, "/health", Duration::from_secs(5))?;
            if status != 200 {
                return Err(format!(
                    "external loopback recovery /health returned HTTP {status}"
                ));
            }
            Ok(())
        }
    }

    /// Returns the active numeric loopback endpoint.
    #[must_use]
    pub fn endpoint(&self) -> &LoopbackEndpoint {
        &self.endpoint
    }

    /// Returns PII-free normalized launch flags (`empty` for external loopback targets).
    #[must_use]
    pub fn normalized_launch_flags(&self) -> &[String] {
        &self.normalized_launch_flags
    }

    /// Returns sanitized `/props` metadata captured at startup.
    #[must_use]
    pub fn sanitized_props(&self) -> &JsonValue {
        &self.props
    }

    /// Returns the ephemeral `--slot-save-path` directory when managed.
    #[must_use]
    pub fn slot_save_dir(&self) -> Option<&Path> {
        self.slot_save_dir.as_deref()
    }

    /// Returns the OS process identifier when managing a live child process.
    #[must_use]
    pub fn child_id(&self) -> Option<u32> {
        self.child.as_ref().map(Child::id)
    }

    /// Terminates any managed child process and removes its temporary slot directory without
    /// panicking.
    pub fn close(&mut self) {
        if let Some(mut child) = self.child.take() {
            match child.try_wait() {
                Ok(Some(_)) => {}
                _ => {
                    let _ = child.kill();
                    let wait_deadline = Instant::now() + Duration::from_secs(5);
                    loop {
                        match child.try_wait() {
                            Ok(Some(_)) | Err(_) => break,
                            Ok(None) if Instant::now() < wait_deadline => {
                                thread::sleep(Duration::from_millis(20));
                            }
                            Ok(None) => break,
                        }
                    }
                }
            }
        }
        if let Some(dir) = self.slot_save_dir.take() {
            remove_dir_bounded_non_panicking(&dir);
        }
    }
}

impl Drop for SidecarHandle {
    fn drop(&mut self) {
        self.close();
    }
}

/// Probes `<inference_bin> --version` (`shell = false`) and returns a PII-free single-line string.
#[must_use]
pub fn probe_engine_version(inference_bin: &Path) -> String {
    let output = Command::new(inference_bin)
        .arg("--version")
        .stdin(Stdio::null())
        .output();
    let Ok(out) = output else {
        return "unavailable".to_string();
    };
    if !out.status.success() {
        return "unavailable".to_string();
    }
    for stream in [&out.stdout, &out.stderr] {
        let text = String::from_utf8_lossy(stream);
        for line in text.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty()
                && !has_disallowed_control_or_bidi(trimmed)
                && find_host_path_violation(trimmed).is_none()
            {
                return trimmed.chars().take(160).collect();
            }
        }
    }
    "unavailable".to_string()
}
