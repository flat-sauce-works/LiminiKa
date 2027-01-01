// name: apps/liminika/cli/src/serve.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic `liminika serve` CLI argument parser and thin dispatcher delegating local
//! loopback gateway execution, CSPRNG owner-only Bearer credential file handling, and bounded
//! NDJSON telemetry logging strictly through [`liminika_kit`] (`0 std::fs`, `0 std::env`,
//! `0 unsafe`).

use std::io::Write;
use std::path::{Path, PathBuf};

use liminika_kit::{
    ColdTelemetrySink, DEFAULT_MAX_BODY_BYTES, DEFAULT_SHADOW_BIND_ADDR,
    DEFAULT_TELEMETRY_LOG_MAX_BYTES, ExpectedLoopbackHost, FsNdjsonTelemetrySink,
    HARD_MAX_BODY_BYTES, HARD_MAX_TELEMETRY_LOG_BYTES, MAX_SHADOW_CONCURRENT_CONNECTIONS,
    ShadowAblationStage, ShadowServeConfig, ShadowServeOutcome, ensure_distinct_service_paths,
    generate_owner_only_bearer_file, load_owner_only_bearer_file, serve_shadow_loopback,
    validate_loopback_bind_addr,
};

use crate::commands::{CliCommand, CliError};

/// Explicit, non-ambiguous Bearer credential source for `liminika serve`.
///
/// Raw secrets on the command line are intentionally unsupported; credentials must come either
/// from an existing owner-only file or from fresh OS-CSPRNG generation into a new owner-only file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServeBearerSource {
    /// Load an existing owner-only regular credential file (missing or overly permissive files
    /// fail closed).
    LoadExisting(PathBuf),
    /// Generate a fresh 256-bit OS-CSPRNG Bearer secret atomically into an owner-only file.
    GenerateNew {
        /// Output credential file path.
        path: PathBuf,
        /// Allow atomic replacement of an existing regular file (symlinks are always rejected).
        force: bool,
    },
}

impl ServeBearerSource {
    #[inline]
    fn path(&self) -> &Path {
        match self {
            Self::LoadExisting(p) | Self::GenerateNew { path: p, .. } => p.as_path(),
        }
    }

    #[inline]
    const fn label(&self) -> &'static str {
        match self {
            Self::LoadExisting(_) => "loaded",
            Self::GenerateNew { .. } => "generated",
        }
    }
}

/// Parsed options for `liminika serve` (`Shadow` domain-agnostic local loopback gateway).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServeOptions {
    /// Numeric loopback bind address (`127.x.y.z:<port>` or `[::1]:<port>`, allowing `:0`).
    pub bind: String,
    /// Separated Bearer credential source (load existing vs. CSPRNG generate).
    pub bearer_source: ServeBearerSource,
    /// Active colorless 6-stage ablation stage (`0..=5`, default `Autonomous`).
    pub ablation_stage: ShadowAblationStage,
    /// Optional owner-only bounded NDJSON telemetry log file path.
    pub telemetry_log: Option<PathBuf>,
    /// Hard total byte ceiling enforced on `telemetry_log` (`1..=HARD_MAX_TELEMETRY_LOG_BYTES`).
    pub telemetry_max_bytes: u64,
    /// Optional bounded authenticated request count before clean automatic exit (`>= 1`).
    pub max_requests: Option<u64>,
    /// Maximum simultaneous accepted loopback connections (`1..=256`).
    pub max_concurrent_connections: usize,
    /// Maximum authenticated request body bytes (`<= HARD_MAX_BODY_BYTES`).
    pub max_body_bytes: usize,
    /// `true` when the caller explicitly passed `--shadow` on the command line.
    pub explicit_shadow_flag: bool,
    /// Emit single-line machine-readable JSON lifecycle events (`0` host paths, `0` secrets).
    pub json: bool,
}

/// Parses `liminika serve` arguments fail-closed (`0 std::fs`, `0 std::env`).
///
/// # Errors
/// Returns [`CliError::Usage`] on unknown flags (including raw secret flags), missing or
/// conflicting credential-file options, or out-of-range numeric bounds.
pub fn parse_serve_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let defaults = ShadowServeConfig::conservative();
    let mut bind: Option<String> = None;
    let mut bearer_file: Option<PathBuf> = None;
    let mut generate_bearer_file: Option<PathBuf> = None;
    let mut force = false;
    let mut ablation_stage: Option<ShadowAblationStage> = None;
    let mut telemetry_log: Option<PathBuf> = None;
    let mut telemetry_max_bytes: Option<u64> = None;
    let mut max_requests: Option<u64> = None;
    let mut max_concurrent_connections: Option<usize> = None;
    let mut max_body_bytes: Option<usize> = None;
    let mut explicit_shadow_flag = false;
    let mut json = false;

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--shadow" => {
                if explicit_shadow_flag {
                    return Err(CliError::Usage(
                        "duplicate `--shadow` flag on `serve`".to_string(),
                    ));
                }
                explicit_shadow_flag = true;
            }
            "--bind" => {
                if bind.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--bind` flag on `serve`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage(
                        "missing value for `--bind <127.x.y.z:port|[::1]:port>`".to_string(),
                    )
                })?;
                bind = Some(val);
            }
            "--bearer-file" => {
                if bearer_file.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--bearer-file` flag on `serve`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--bearer-file <path>`".to_string())
                })?;
                bearer_file = Some(PathBuf::from(val));
            }
            "--generate-bearer-file" => {
                if generate_bearer_file.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--generate-bearer-file` flag on `serve`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--generate-bearer-file <path>`".to_string())
                })?;
                generate_bearer_file = Some(PathBuf::from(val));
            }
            "--force" => {
                if force {
                    return Err(CliError::Usage(
                        "duplicate `--force` flag on `serve`".to_string(),
                    ));
                }
                force = true;
            }
            "--ablation" => {
                if ablation_stage.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--ablation` flag on `serve`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage(
                        "missing value for `--ablation <0..=5|autonomous|...>`".to_string(),
                    )
                })?;
                ablation_stage = Some(parse_ablation_stage(&val)?);
            }
            "--telemetry-log" => {
                if telemetry_log.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--telemetry-log` flag on `serve`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--telemetry-log <path>`".to_string())
                })?;
                telemetry_log = Some(PathBuf::from(val));
            }
            "--telemetry-max-bytes" => {
                if telemetry_max_bytes.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--telemetry-max-bytes` flag on `serve`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--telemetry-max-bytes <N>`".to_string())
                })?;
                let parsed = val.parse::<u64>().map_err(|_| {
                    CliError::Usage(format!(
                        "invalid `--telemetry-max-bytes` value '{val}' \
                         (expected integer 1..={HARD_MAX_TELEMETRY_LOG_BYTES})"
                    ))
                })?;
                if parsed == 0 || parsed > HARD_MAX_TELEMETRY_LOG_BYTES {
                    return Err(CliError::Usage(format!(
                        "`--telemetry-max-bytes` value {parsed} out of range \
                         (expected 1..={HARD_MAX_TELEMETRY_LOG_BYTES})"
                    )));
                }
                telemetry_max_bytes = Some(parsed);
            }
            "--max-requests" => {
                if max_requests.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--max-requests` flag on `serve`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--max-requests <N>`".to_string())
                })?;
                let parsed = val.parse::<u64>().map_err(|_| {
                    CliError::Usage(format!(
                        "invalid `--max-requests` value '{val}' (expected integer >= 1)"
                    ))
                })?;
                if parsed == 0 {
                    return Err(CliError::Usage("`--max-requests` must be >= 1".to_string()));
                }
                max_requests = Some(parsed);
            }
            "--max-connections" => {
                if max_concurrent_connections.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--max-connections` flag on `serve`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--max-connections <N>`".to_string())
                })?;
                let parsed = val.parse::<usize>().map_err(|_| {
                    CliError::Usage(format!(
                        "invalid `--max-connections` value '{val}' \
                         (expected integer 1..={MAX_SHADOW_CONCURRENT_CONNECTIONS})"
                    ))
                })?;
                if parsed == 0 || parsed > MAX_SHADOW_CONCURRENT_CONNECTIONS {
                    return Err(CliError::Usage(format!(
                        "`--max-connections` value {parsed} out of range \
                         (expected 1..={MAX_SHADOW_CONCURRENT_CONNECTIONS})"
                    )));
                }
                max_concurrent_connections = Some(parsed);
            }
            "--max-body-bytes" => {
                if max_body_bytes.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--max-body-bytes` flag on `serve`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--max-body-bytes <N>`".to_string())
                })?;
                let parsed = val.parse::<usize>().map_err(|_| {
                    CliError::Usage(format!(
                        "invalid `--max-body-bytes` value '{val}' \
                         (expected integer 0..={HARD_MAX_BODY_BYTES})"
                    ))
                })?;
                if parsed > HARD_MAX_BODY_BYTES {
                    return Err(CliError::Usage(format!(
                        "`--max-body-bytes` value {parsed} exceeds ceiling {HARD_MAX_BODY_BYTES}"
                    )));
                }
                max_body_bytes = Some(parsed);
            }
            "--json" => {
                if json {
                    return Err(CliError::Usage(
                        "duplicate `--json` flag on `serve`".to_string(),
                    ));
                }
                json = true;
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `serve`")));
            }
            unexpected => {
                return Err(CliError::Usage(format!(
                    "unexpected positional argument '{unexpected}' for `serve`"
                )));
            }
        }
    }

    let bearer_source = match (bearer_file, generate_bearer_file) {
        (Some(_), Some(_)) => {
            return Err(CliError::Usage(
                "`--bearer-file` and `--generate-bearer-file` are mutually exclusive".to_string(),
            ));
        }
        (None, None) => {
            return Err(CliError::Usage(
                "liminika serve requires either `--bearer-file <path>` or \
                 `--generate-bearer-file <path> [--force]`"
                    .to_string(),
            ));
        }
        (Some(path), None) => {
            if force {
                return Err(CliError::Usage(
                    "`--force` is valid only with `--generate-bearer-file`".to_string(),
                ));
            }
            ServeBearerSource::LoadExisting(path)
        }
        (None, Some(path)) => ServeBearerSource::GenerateNew { path, force },
    };

    if telemetry_max_bytes.is_some() && telemetry_log.is_none() {
        return Err(CliError::Usage(
            "`--telemetry-max-bytes` requires `--telemetry-log <path>`".to_string(),
        ));
    }

    Ok(CliCommand::Serve(ServeOptions {
        bind: bind.unwrap_or_else(|| DEFAULT_SHADOW_BIND_ADDR.to_string()),
        bearer_source,
        ablation_stage: ablation_stage.unwrap_or(ShadowAblationStage::Autonomous),
        telemetry_log,
        telemetry_max_bytes: telemetry_max_bytes.unwrap_or(DEFAULT_TELEMETRY_LOG_MAX_BYTES),
        max_requests,
        max_concurrent_connections: max_concurrent_connections
            .unwrap_or(defaults.max_concurrent_connections),
        max_body_bytes: max_body_bytes.unwrap_or(DEFAULT_MAX_BODY_BYTES),
        explicit_shadow_flag,
        json,
    }))
}

fn parse_ablation_stage(raw: &str) -> Result<ShadowAblationStage, CliError> {
    if let Ok(code) = raw.parse::<u8>()
        && let Some(stage) = ShadowAblationStage::from_code(code)
    {
        return Ok(stage);
    }
    ShadowAblationStage::from_ascii_label(raw).ok_or_else(|| {
        CliError::Usage(format!(
            "invalid `--ablation` value '{raw}' (expected 0..=5 or \
             autonomous|passthrough|frame_partition|single_step_expand|\
             full_tree_search|external_score_fusion)"
        ))
    })
}

/// Executes `liminika serve` (`Shadow` domain-agnostic local loopback gateway).
///
/// Validates numeric loopback bind syntax BEFORE performing any filesystem I/O, prepares the
/// Move-only `EA-04` Bearer credential without emitting secrets or host paths, emits one flushed
/// ready line immediately after listener bind, and returns deterministic completion counters.
///
/// # Errors
/// Returns [`CliError`] fail-closed on non-loopback bind, path/ACL violations, missing or
/// existing-without-`--force` credential files, or transport/telemetry I/O errors.
pub fn cmd_serve<W: Write>(opts: &ServeOptions, out: &mut W) -> Result<(), CliError> {
    // 1. Fail closed on non-loopback bind BEFORE touching credential or telemetry files on disk.
    validate_loopback_bind_addr(&opts.bind)?;

    // 2. Prevent telemetry log from aliasing the Bearer credential file identity.
    if let Some(ref log_path) = opts.telemetry_log {
        ensure_distinct_service_paths(opts.bearer_source.path(), log_path)?;
    }

    // 3. Load existing or generate fresh CSPRNG owner-only Bearer credential file.
    let bearer_secret = match &opts.bearer_source {
        ServeBearerSource::LoadExisting(path) => load_owner_only_bearer_file(path)?,
        ServeBearerSource::GenerateNew { path, force } => {
            generate_owner_only_bearer_file(path, *force)?
        }
    };

    // 4. Open optional bounded owner-only NDJSON telemetry log sink.
    let cold_sink: Option<Box<dyn ColdTelemetrySink>> = match &opts.telemetry_log {
        Some(log_path) => {
            let sink = FsNdjsonTelemetrySink::open(log_path, opts.telemetry_max_bytes)?;
            Some(Box::new(sink))
        }
        None => None,
    };

    let cfg = ShadowServeConfig {
        ablation_stage: opts.ablation_stage,
        max_body_bytes: opts.max_body_bytes,
        max_requests: opts.max_requests,
        max_concurrent_connections: opts.max_concurrent_connections,
        ..ShadowServeConfig::conservative()
    };

    let json = opts.json;
    let bearer_source_label = opts.bearer_source.label();
    let telemetry_enabled = opts.telemetry_log.is_some();
    let ablation_stage = opts.ablation_stage;

    let outcome = serve_shadow_loopback(&opts.bind, bearer_secret, cfg, cold_sink, |bound| {
        write_ready_line(
            out,
            bound,
            ablation_stage,
            bearer_source_label,
            telemetry_enabled,
            json,
        )
        .map_err(|err| liminika_kit::KitError::Io(err.kind()))
    })?;

    write_stopped_line(out, outcome, json)
}

fn write_ready_line<W: Write>(
    out: &mut W,
    bound: ExpectedLoopbackHost,
    ablation_stage: ShadowAblationStage,
    bearer_source: &str,
    telemetry_enabled: bool,
    json: bool,
) -> std::io::Result<()> {
    let bind_str = bound.canonical_host_header();
    if json {
        writeln!(
            out,
            concat!(
                "{{\"event\":\"ready\",\"ok\":true,\"command\":\"serve\",\"mode\":\"shadow\",",
                "\"bind\":\"{}\",\"ablation_code\":{},\"ablation_stage\":\"{}\",",
                "\"bearer_source\":\"{}\",\"telemetry_log_enabled\":{}}}"
            ),
            bind_str,
            ablation_stage.code(),
            ablation_stage.as_ascii_label(),
            bearer_source,
            telemetry_enabled,
        )?;
    } else {
        let log_state = if telemetry_enabled {
            "enabled"
        } else {
            "disabled"
        };
        writeln!(
            out,
            "READY mode=shadow bind={bind_str} ablation_stage={} bearer_source={bearer_source} \
             telemetry_log={log_state}",
            ablation_stage.as_ascii_label(),
        )?;
    }
    out.flush()
}

fn write_stopped_line<W: Write>(
    out: &mut W,
    outcome: ShadowServeOutcome,
    json: bool,
) -> Result<(), CliError> {
    let bind_str = outcome.bound_host.canonical_host_header();
    let s = outcome.stats;
    if json {
        writeln!(
            out,
            concat!(
                "{{\"event\":\"stopped\",\"ok\":true,\"command\":\"serve\",\"bind\":\"{}\",",
                "\"accepted_connections\":{},\"requests_handled\":{},\"rejections_emitted\":{},",
                "\"saturated_rejections\":{},\"workers_joined\":{}}}"
            ),
            bind_str,
            s.accepted_connections,
            s.requests_handled,
            s.rejections_emitted,
            s.saturated_rejections,
            s.workers_joined,
        )
        .map_err(|e| CliError::Io(e.to_string()))?;
    } else {
        writeln!(
            out,
            "STOPPED bind={bind_str} accepted={} requests={} rejections={} saturated={}",
            s.accepted_connections,
            s.requests_handled,
            s.rejections_emitted,
            s.saturated_rejections,
        )
        .map_err(|e| CliError::Io(e.to_string()))?;
    }
    out.flush().map_err(|e| CliError::Io(e.to_string()))
}

/// Formats a [`CliError`] as a single-line RFC 8259 NDJSON lifecycle error event matching the
/// `liminika serve --json` stream contract (`0` host paths, `0` secrets, `0` internal newlines).
#[must_use]
pub fn format_serve_error_ndjson(err: &CliError) -> String {
    format!(
        concat!(
            "{{\"event\":\"error\",\"ok\":false,\"command\":\"serve\",",
            "\"error_code\":\"{}\",\"exit_code\":{}}}"
        ),
        err.error_code(),
        err.exit_code(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::parse_cli_args;

    #[test]
    fn parse_serve_args_validates_flags_and_rejects_raw_secret_or_invalid_bounds() {
        let parsed = parse_cli_args([
            "serve",
            "--shadow",
            "--bind",
            "127.0.0.1:0",
            "--generate-bearer-file",
            "srv.bearer",
            "--force",
            "--ablation",
            "frame_partition",
            "--telemetry-log",
            "srv.ndjson",
            "--telemetry-max-bytes",
            "4096",
            "--max-requests",
            "5",
            "--max-connections",
            "4",
            "--max-body-bytes",
            "2048",
            "--json",
        ])
        .expect("valid serve args");
        assert_eq!(
            parsed,
            CliCommand::Serve(ServeOptions {
                bind: "127.0.0.1:0".to_string(),
                bearer_source: ServeBearerSource::GenerateNew {
                    path: PathBuf::from("srv.bearer"),
                    force: true,
                },
                ablation_stage: ShadowAblationStage::FramePartition,
                telemetry_log: Some(PathBuf::from("srv.ndjson")),
                telemetry_max_bytes: 4_096,
                max_requests: Some(5),
                max_concurrent_connections: 4,
                max_body_bytes: 2_048,
                explicit_shadow_flag: true,
                json: true,
            })
        );

        let by_num = parse_cli_args([
            "serve",
            "--bearer-file",
            "existing.bearer",
            "--ablation",
            "5",
        ])
        .expect("numeric ablation");
        assert!(matches!(
            by_num,
            CliCommand::Serve(ServeOptions {
                ablation_stage: ShadowAblationStage::ExternalScoreFusion,
                bearer_source: ServeBearerSource::LoadExisting(_),
                ..
            })
        ));

        for bad in [
            &["serve"][..],
            &["serve", "--bearer", "raw-secret"][..],
            &[
                "serve",
                "--bearer-file",
                "a.sec",
                "--generate-bearer-file",
                "b.sec",
            ][..],
            &["serve", "--bearer-file", "a.sec", "--force"][..],
            &["serve", "--bearer-file", "a.sec", "--max-requests", "0"][..],
            &["serve", "--bearer-file", "a.sec", "--max-connections", "0"][..],
            &["serve", "--bearer-file", "a.sec", "--ablation", "99"][..],
            &["serve", "--bearer-file", "a.sec", "--ablation", "bogus"][..],
            &[
                "serve",
                "--bearer-file",
                "a.sec",
                "--telemetry-max-bytes",
                "1024",
            ][..],
            &[
                "serve",
                "--bearer-file",
                "a.sec",
                "--telemetry-log",
                "a.ndjson",
                "--telemetry-max-bytes",
                "0",
            ][..],
            &["serve", "--bearer-file", "a.sec", "extra_positional"][..],
            // Reject duplicate numeric flags cleanly with exit 2.
            &[
                "serve",
                "--bearer-file",
                "a.sec",
                "--max-requests",
                "1",
                "--max-requests",
                "2",
            ][..],
            &[
                "serve",
                "--bearer-file",
                "a.sec",
                "--max-connections",
                "2",
                "--max-connections",
                "4",
            ][..],
            &[
                "serve",
                "--bearer-file",
                "a.sec",
                "--max-body-bytes",
                "1024",
                "--max-body-bytes",
                "2048",
            ][..],
            &[
                "serve",
                "--bearer-file",
                "a.sec",
                "--telemetry-log",
                "t.ndjson",
                "--telemetry-max-bytes",
                "1024",
                "--telemetry-max-bytes",
                "2048",
            ][..],
        ] {
            let err =
                parse_cli_args(bad.iter().copied()).expect_err("must reject invalid serve args");
            assert_eq!(
                err.exit_code(),
                2,
                "expected exit 2 for {bad:?}, got {err:?}"
            );
        }

        // Genuine `CliError::Gateway` variant witness via real `execute_command` on non-loopback bind.
        let bad_bind_cmd = parse_cli_args([
            "serve",
            "--bind",
            "0.0.0.0:8080",
            "--bearer-file",
            "missing.bearer",
        ])
        .expect("parse bad bind command");
        let mut sink = Vec::new();
        let gw_err = crate::commands::execute_command(&bad_bind_cmd, &mut sink)
            .expect_err("non-loopback bind must fail closed with CliError::Gateway");
        assert!(matches!(
            gw_err,
            CliError::Gateway(liminika_kit::GatewayError::InvalidEndpoint)
        ));
        assert_eq!(gw_err.exit_code(), 3);
        assert_eq!(gw_err.error_code(), "gateway_policy_rejected");
    }

    #[test]
    fn on_ready_stdout_io_errors_preserve_exact_error_kind_without_masking_as_broken_pipe() {
        struct FailingWriter {
            fail_on_flush: bool,
            kind: std::io::ErrorKind,
        }

        impl Write for FailingWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                if self.fail_on_flush {
                    Ok(buf.len())
                } else {
                    Err(std::io::Error::new(self.kind, "synthetic write failure"))
                }
            }

            fn flush(&mut self) -> std::io::Result<()> {
                if self.fail_on_flush {
                    Err(std::io::Error::new(self.kind, "synthetic flush failure"))
                } else {
                    Ok(())
                }
            }
        }

        let unique = std::process::id();
        let dir = std::env::temp_dir().join(format!("lmnk_serve_ready_err_{unique}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let bearer_path = dir.join("ready.bearer");
        let _ = generate_owner_only_bearer_file(&bearer_path, true).expect("generate bearer");

        let opts = ServeOptions {
            bind: "127.0.0.1:0".to_string(),
            bearer_source: ServeBearerSource::LoadExisting(bearer_path),
            ablation_stage: ShadowAblationStage::Autonomous,
            telemetry_log: None,
            telemetry_max_bytes: DEFAULT_TELEMETRY_LOG_MAX_BYTES,
            max_requests: Some(1),
            max_concurrent_connections: 2,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            explicit_shadow_flag: true,
            json: true,
        };

        for (kind, fail_on_flush, expected_label) in [
            (std::io::ErrorKind::BrokenPipe, false, "BrokenPipe"),
            (
                std::io::ErrorKind::PermissionDenied,
                false,
                "PermissionDenied",
            ),
            (std::io::ErrorKind::WriteZero, true, "WriteZero"),
            (std::io::ErrorKind::Other, false, "Other"),
        ] {
            let mut writer = FailingWriter {
                fail_on_flush,
                kind,
            };
            let err = cmd_serve(&opts, &mut writer)
                .expect_err("failing ready stdout writer must fail closed");
            assert_eq!(err.exit_code(), 1);
            assert_eq!(err.error_code(), "io_error");
            let CliError::Io(msg) = &err else {
                panic!("expected CliError::Io for {kind:?}, got {err:?}");
            };
            assert_eq!(msg, expected_label);
            assert_eq!(err.to_string(), format!("I/O error: {expected_label}"));
            if kind != std::io::ErrorKind::BrokenPipe {
                assert!(
                    !msg.contains("BrokenPipe"),
                    "non-BrokenPipe error {kind:?} must not be masked as BrokenPipe: {msg}"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
