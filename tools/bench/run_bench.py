# name: tools/bench/run_bench.py
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Zero-dependency Shadow evaluation and benchmark runner (Track A/B/C + --mode diag + LMNK_* SSOT)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from diag import run_inv09_kl_diag, run_lacuna_unobserved_diag
from env_probe import (
    audit_pii_free,
    build_host_axis_fields,
    extract_safe_basename,
    find_host_path_violation,
    has_disallowed_control_or_bidi,
    is_permissive_license,
    probe_engine_version,
    probe_git_provenance,
    probe_gpu_snapshot,
    probe_host_environment,
    probe_ram_mib,
    sha256_file,
    utc_now_iso,
    utc_run_id,
)
from packs import (
    TrackACase,
    TrackBSession,
    format_naive_stage1b_prompt,
    load_pack_suite,
)
from runtime_client import (
    LlamaServerHandle,
    ShadowBenchDriver,
    invoke_driver_resolve_env,
)
from scoring import grade_response
from stats import (
    aggregate_track_a_records,
    aggregate_track_b_sessions,
    assert_uniform_evaluation_tier,
    classify_error_code,
    latin_square_stage_order,
    mcnemar_exact_two_sided,
)
from track_c import (
    TIER1_STAGES,
    TIER2_STAGES,
    build_tier1_schedule,
    build_tier2_schedule,
    load_track_c_spec,
    run_track_c_stage,
)

SCHEMA_VERSION: int = 1
DEFAULT_MAX_TOKENS: int = 160
DEFAULT_SEED: int = 42
DEFAULT_TEMP_MILLI: int = 0
DEFAULT_CTX_SIZE: int = 8192
DEFAULT_GPU_LAYERS: int = 99
DEFAULT_TURN_TIMEOUT_SEC: float = 90.0
PYTHON_TIMEOUT_MARGIN_SEC: float = 15.0
RUST_READ_TIMEOUT_MARGIN_MS: int = 5_000
TRACK_A_STAGES: tuple[str, ...] = ("1a", "1b", "2")
TRACK_B_STAGES: tuple[str, ...] = ("1b", "2")


def _write_json_lf(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    path.write_bytes(raw.encode("utf-8"))


def _write_ndjson_lf(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(rec, ensure_ascii=False, separators=(",", ":")) for rec in records]
    data = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    path.write_bytes(data)


def _find_repo_root(start: Path) -> Path:
    cur = start.resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "Cargo.toml").is_file() and (candidate / "archive").is_dir():
            return candidate
    raise FileNotFoundError("unable to locate LiminiKa repository root")


def default_bin_paths(platform: str | None = None) -> tuple[str, str]:
    """Return cross-OS default relative paths for (inference_bin, driver_bin)."""
    plat = sys.platform if platform is None else platform
    suffix = ".exe" if plat == "win32" else ""
    return (
        f".scratch/tools/llama-cpp/llama-server{suffix}",
        f"target/release/examples/shadow_llama_bench{suffix}",
    )


def resolve_driver_bin(
    cli_driver_bin: str | None,
    repo_root: Path,
    *,
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
    cwd: Path | None = None,
) -> Path:
    """Resolve shadow_llama_bench binary path (--driver-bin > LMNK_DRIVER_BIN > repo default).

    Relative explicit paths resolve against `cwd` (consistent with --resolve-env CLI flags).
    Explicit empty or blank values fail closed with ValueError.
    """
    env_map = os.environ if env is None else env
    base_dir = Path.cwd() if cwd is None else cwd
    if cli_driver_bin is not None:
        if not cli_driver_bin.strip():
            raise ValueError("--driver-bin must not be empty")
        if has_disallowed_control_or_bidi(cli_driver_bin):
            raise ValueError("--driver-bin contains disallowed control or BiDi characters")
        cand = Path(cli_driver_bin)
        return cand if cand.is_absolute() else (base_dir / cand).resolve()
    if "LMNK_DRIVER_BIN" in env_map:
        raw_env = env_map["LMNK_DRIVER_BIN"]
        if not raw_env.strip():
            raise ValueError("LMNK_DRIVER_BIN must not be empty")
        if has_disallowed_control_or_bidi(raw_env):
            raise ValueError("LMNK_DRIVER_BIN contains disallowed control or BiDi characters")
        cand = Path(raw_env)
        return cand if cand.is_absolute() else (base_dir / cand).resolve()
    _, default_drv = default_bin_paths(platform)
    return (repo_root / default_drv).resolve()


def select_effective_env_paths(
    resolved_env: Mapping[str, Any],
    repo_root: Path,
    *,
    platform: str | None = None,
) -> dict[str, Path | None]:
    """Apply strict os_default-only repo fallback over Rust --resolve-env output."""
    paths = resolved_env["resolved_paths"]
    view = resolved_env["redacted_view"]
    default_inf_rel, _ = default_bin_paths(platform)

    raw_model = paths.get("model_path")
    effective_model_path = Path(str(raw_model)) if raw_model else None

    home_configured = bool((view.get("home_dir") or {}).get("configured"))
    models_slot = view.get("models_dir") or {}
    models_origin = models_slot.get("origin")
    models_exists = models_slot.get("exists")

    if models_origin == "os_default" and models_exists is False:
        effective_models_dir: Path | None = (repo_root / "apps" / "liminika" / "models").resolve()
    elif (
        effective_model_path is not None
        and models_exists is False
        and models_origin in ("derived_from_home", "os_default")
    ):
        raw_mdir = paths.get("models_dir")
        effective_models_dir = Path(str(raw_mdir)) if raw_mdir else None
    else:
        raw_mdir = paths.get("models_dir")
        if not raw_mdir or models_exists is False:
            raise FileNotFoundError(
                f"models_dir not found under origin={models_origin!r} (no fallback outside os_default)"
            )
        effective_models_dir = Path(str(raw_mdir))

    inf_slot = view.get("inference_bin") or {}
    inf_origin = inf_slot.get("origin")
    inf_exists = inf_slot.get("exists")
    raw_inf = paths.get("inference_bin")

    if raw_inf:
        effective_inference_bin = Path(str(raw_inf))
    elif not home_configured and inf_origin is None and inf_exists is None:
        effective_inference_bin = (repo_root / default_inf_rel).resolve()
    else:
        raise FileNotFoundError(
            "inference_bin unset under isolated LMNK_HOME (specify --inference-bin, "
            "LMNK_INFERENCE_BIN, or inference_bin in lmnk.conf)"
        )

    return {
        "models_dir": effective_models_dir,
        "model_path": effective_model_path,
        "inference_bin": effective_inference_bin,
    }


def _validate_output_target_safe(candidate_root: Path, repo_root: Path) -> Path:
    """Reject tracked repository zones, repo root, and bare filesystem roots fail-closed."""
    resolved_repo = repo_root.resolve()
    resolved_cand = candidate_root.resolve()
    if resolved_cand == resolved_cand.parent:
        raise ValueError("output directory cannot be a bare filesystem root")
    try:
        rel = resolved_cand.relative_to(resolved_repo)
    except ValueError:
        return resolved_cand
    parts = rel.parts
    if len(parts) < 2 or parts[0] != ".scratch":
        raise ValueError(
            "output directory inside repository is restricted strictly to .scratch/<subdir>"
        )
    return resolved_cand


def resolve_output_dir(
    cli_output_dir: str | None,
    resolved_env: Mapping[str, Any],
    repo_root: Path,
    mode: str,
    run_id: str,
    *,
    resume: bool = False,
    cwd: Path | None = None,
) -> tuple[Path, str]:
    """Resolve benchmark output directory via strict 3-tier precedence with overwrite guard.

    Precedence:
      1. Explicit `--output-dir <path>` -> `<output_dir>/{mode}/{run_id}` (`origin = "cli"`)
      2. Explicit `data_dir` from Rust `--resolve-env` (`origin != "os_default"`)
         -> `<data_dir>/bench/{mode}/{run_id}` (`origin = "env_data_dir"`)
      3. Default -> `<repo_root>/.scratch/bench/{mode}/{run_id}`
         (`origin = "repo_scratch_default"`)
    """
    if mode not in ("dev", "eval", "diag"):
        raise ValueError(f"unsupported benchmark mode: {mode!r}")
    if (
        not isinstance(run_id, str)
        or extract_safe_basename(run_id) != run_id
        or "/" in run_id
        or "\\" in run_id
    ):
        raise ValueError("run_id must be a single safe filename segment without separators")
    base_cwd = Path.cwd() if cwd is None else cwd
    if cli_output_dir is not None:
        if not cli_output_dir.strip():
            raise ValueError("--output-dir must not be empty")
        if has_disallowed_control_or_bidi(cli_output_dir):
            raise ValueError("--output-dir contains disallowed control or BiDi characters")
        raw_cand = Path(cli_output_dir)
        cand_root = raw_cand if raw_cand.is_absolute() else (base_cwd / raw_cand)
        safe_root = _validate_output_target_safe(cand_root, repo_root)
        origin = "cli"
    else:
        view = resolved_env.get("redacted_view") or {}
        data_slot = view.get("data_dir") or {}
        data_origin = data_slot.get("origin")
        raw_data_dir = (resolved_env.get("resolved_paths") or {}).get("data_dir")
        if data_origin and data_origin != "os_default" and raw_data_dir:
            raw_str = str(raw_data_dir)
            if has_disallowed_control_or_bidi(raw_str):
                raise ValueError("resolved data_dir contains disallowed control or BiDi characters")
            safe_root = _validate_output_target_safe(Path(raw_str) / "bench", repo_root)
            origin = "env_data_dir"
        else:
            safe_root = _validate_output_target_safe(repo_root / ".scratch" / "bench", repo_root)
            origin = "repo_scratch_default"

    raw_out = safe_root / mode / run_id
    if raw_out.is_symlink():
        raise FileExistsError(f"refusing to write through symlink run path: {run_id}")
    out_dir = raw_out.resolve()
    try:
        out_dir.relative_to(safe_root.resolve())
    except ValueError as exc:
        raise ValueError("resolved output run directory escaped output root") from exc
    _validate_output_target_safe(out_dir, repo_root)
    if out_dir.exists() and not out_dir.is_dir():
        raise FileExistsError(f"output run path already exists as non-directory: {run_id}")
    if not resume and out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite existing non-empty run directory without --resume: {run_id}"
        )
    return out_dir, origin


def resolve_track_ctx_size(
    track_kind: str,
    cli_ctx_size: int | None,
    track_c_spec: Mapping[str, Any] | None,
) -> int:
    """Resolve effective n_ctx per track (honoring explicit --ctx-size or per-track defaults)."""
    if cli_ctx_size is not None:
        if cli_ctx_size <= 0:
            raise ValueError("ctx_size must be > 0")
        return int(cli_ctx_size)
    if track_kind == "c1" and track_c_spec is not None:
        return int(track_c_spec["tier1_defaults"]["n_ctx"])
    if track_kind == "c2" and track_c_spec is not None:
        return int(track_c_spec["tier2_defaults"]["n_ctx"])
    return DEFAULT_CTX_SIZE


def plan_server_phases(
    *,
    mode: str,
    track: str,
    cli_ctx_size: int | None,
    track_c_spec: Mapping[str, Any] | None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Group requested tracks into minimal LlamaServerHandle phases with exact per-track n_ctx."""
    if mode == "diag":
        ctx = resolve_track_ctx_size("diag", cli_ctx_size, track_c_spec)
        return (
            [{"label": "diag", "ctx_size": ctx, "run_ab": False, "run_c1": False, "run_c2": False}],
            {"diag": ctx},
        )

    wanted: list[str] = []
    if track in ("ab", "all"):
        wanted.append("ab")
    if track in ("c1", "all"):
        wanted.append("c1")
    if track in ("c2", "all"):
        wanted.append("c2")

    ctx_by_track: dict[str, int] = {
        tk: resolve_track_ctx_size(tk, cli_ctx_size, track_c_spec) for tk in wanted
    }
    phases: list[dict[str, Any]] = []
    for tk in wanted:
        ctx = ctx_by_track[tk]
        if phases and phases[-1]["ctx_size"] == ctx:
            phases[-1]["label"] = f"{phases[-1]['label']}+{tk}"
            phases[-1][f"run_{tk}"] = True
        else:
            phases.append(
                {
                    "label": tk,
                    "ctx_size": ctx,
                    "run_ab": tk == "ab",
                    "run_c1": tk == "c1",
                    "run_c2": tk == "c2",
                }
            )
    return phases, ctx_by_track


def _parse_csv_filter(raw: str | None, flag_name: str) -> set[str] | None:
    if raw is None:
        return None
    items = {part.strip() for part in raw.split(",") if part.strip()}
    if not items:
        raise ValueError(f"{flag_name} must contain at least one non-empty item")
    return items


def validate_cli_combinations(args: argparse.Namespace) -> None:
    """Fail closed on contradictory or incomplete CLI flag combinations before GPU launch."""
    if args.model_path and args.models:
        raise ValueError("--model-path and --models cannot be combined")
    if args.resume and not args.run_id:
        raise ValueError("--resume requires an explicit --run-id")
    if args.run_id is not None:
        if extract_safe_basename(args.run_id) != args.run_id or "/" in args.run_id or "\\" in args.run_id:
            raise ValueError("--run-id must be a single safe filename segment without separators")
    if args.ctx_size is not None and args.ctx_size <= 0:
        raise ValueError("--ctx-size must be > 0")
    if args.max_tokens <= 0:
        raise ValueError("--max-tokens must be > 0")
    if args.temperature_milli < 0:
        raise ValueError("--temperature-milli must be >= 0")
    if args.seed < 0:
        raise ValueError("--seed must be >= 0")
    if args.turn_timeout_sec <= 0:
        raise ValueError("--turn-timeout-sec must be > 0")
    _parse_csv_filter(args.models, "--models")
    _parse_csv_filter(args.topics, "--topics")
    _parse_csv_filter(args.langs, "--langs")


def compute_timeout_contract(turn_timeout_sec: float) -> tuple[int, int, float]:
    """Enforce Rust turn_deadline_ms < read_timeout_ms and Python timeout_sec = deadline + 15s."""
    if turn_timeout_sec <= 0:
        raise ValueError("turn_timeout_sec must be > 0")
    turn_deadline_ms = max(1_000, int(round(turn_timeout_sec * 1_000)))
    read_timeout_ms = turn_deadline_ms + RUST_READ_TIMEOUT_MARGIN_MS
    python_timeout_sec = (turn_deadline_ms / 1_000.0) + PYTHON_TIMEOUT_MARGIN_SEC
    return turn_deadline_ms, read_timeout_ms, python_timeout_sec


def _validate_acquisition_manifest(
    manifest_path: Path,
    models_dir: Path | None,
    explicit_model_path: Path | None,
    selected_models: set[str] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    engine = data["engine"]
    if not is_permissive_license(engine.get("license", "")):
        raise ValueError(f"engine license is not in Positive-Only allowlist: {engine.get('license')}")

    models: list[dict[str, Any]] = []
    if explicit_model_path is not None:
        explicit_name = extract_safe_basename(str(explicit_model_path))
        if explicit_name is None:
            raise ValueError("explicit --model-path must terminate in a valid filename")
        if not explicit_model_path.is_file():
            raise FileNotFoundError(f"explicit model file missing: {explicit_name}")
        matched = None
        for entry in data.get("models", []):
            entry_name = extract_safe_basename(str(entry.get("path", "")))
            if entry_name is None:
                raise ValueError(
                    f"invalid model path in acquisition manifest for `{entry.get('model_id', 'unknown')}`"
                )
            if entry_name == explicit_name:
                matched = entry
                break
        if matched is None:
            raise ValueError(
                f"explicit model `{explicit_name}` is not registered in "
                "acquisition_manifest.json (permissive license provenance required)"
            )
        if not is_permissive_license(matched.get("license", "")):
            raise ValueError(f"model `{matched['model_id']}` license is not permissive")
        copy_entry = dict(matched)
        copy_entry["_resolved_file"] = explicit_model_path
        models.append(copy_entry)
        return engine, models

    if models_dir is None:
        raise FileNotFoundError("models_dir is required when --model-path is not set")
    for entry in data["models"]:
        mid = entry["model_id"]
        if selected_models is not None and mid not in selected_models:
            continue
        if not is_permissive_license(entry.get("license", "")):
            raise ValueError(f"model `{mid}` license is not in Positive-Only allowlist")
        entry_name = extract_safe_basename(str(entry.get("path", "")))
        if entry_name is None:
            raise ValueError(f"invalid model path in acquisition manifest for `{mid}`")
        full = models_dir / entry_name
        if not full.is_file():
            raise FileNotFoundError(f"model file missing in resolved models_dir: {entry_name}")
        copy_entry = dict(entry)
        copy_entry["_resolved_file"] = full
        models.append(copy_entry)
    if not models:
        raise ValueError("no models selected from acquisition manifest")
    return engine, models


def _build_turn_command(
    *,
    model_alias: str,
    stage: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    seed: int,
    temperature_milli: int,
    commit_runtime: bool,
    now_unix_sec: int,
    host_axis: dict[str, Any],
    anchor: str | None = None,
    pull: str | None = None,
    deny: str | None = None,
    use_arbiter: bool = False,
    top_logprobs: int = 0,
) -> dict[str, Any]:
    top_lp = int(top_logprobs)
    if top_lp < 0 or top_lp > 20:
        raise ValueError(f"invalid top_logprobs: {top_lp}")
    ablation_code = 1 if stage in ("1a", "1b") else 2 if stage == "2_arb" else int(stage)
    cmd: dict[str, Any] = {
        "cmd": "turn",
        "model": model_alias,
        "dialect": "openai_chat",
        "ablation_stage": ablation_code,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "max_tokens": max_tokens,
        "temperature_milli": temperature_milli,
        "seed": seed,
        "shared_kv_slot_id": 0,
        "commit_runtime": commit_runtime,
        "now_unix_sec": now_unix_sec,
        "verify_replay": False,
        "use_arbiter": use_arbiter,
        "top_logprobs": top_lp,
    }
    if stage not in ("1a", "1b"):
        if anchor is not None:
            cmd["anchor"] = anchor
        if pull is not None:
            cmd["pull"] = pull
        if deny is not None:
            cmd["deny"] = deny
    cmd.update(host_axis)
    return cmd


def _configure_driver(
    driver: ShadowBenchDriver,
    configure_payload: dict[str, Any],
) -> None:
    cfg_reply = driver.send_command(configure_payload, timeout_sec=15.0)
    if not cfg_reply.get("ok"):
        raise RuntimeError(f"driver configure failed: {cfg_reply}")


def _safe_reset_and_erase(driver: ShadowBenchDriver) -> None:
    res = driver.send_command({"cmd": "reset", "reattach_runtime": True})
    if not res.get("ok"):
        raise RuntimeError(f"reset failed: {res}")
    erase = driver.send_command({"cmd": "erase_slot", "slot_id": 0})
    if not erase.get("ok"):
        raise RuntimeError(f"erase_slot failed: {erase}")


def _run_warmup(
    driver: ShadowBenchDriver,
    model_alias: str,
    host_axis: dict[str, Any],
) -> dict[str, Any]:
    _safe_reset_and_erase(driver)
    warm_cmd = _build_turn_command(
        model_alias=model_alias,
        stage="1a",
        system_prompt="Respond concisely and accurately.",
        user_prompt="Reply with the single word ready.",
        max_tokens=16,
        seed=DEFAULT_SEED,
        temperature_milli=DEFAULT_TEMP_MILLI,
        commit_runtime=False,
        now_unix_sec=1_000,
        host_axis=host_axis,
        top_logprobs=0,
    )
    reply = driver.send_command(warm_cmd)
    _safe_reset_and_erase(driver)
    raw_err = reply.get("error")
    eff_lp = reply.get("top_logprobs")
    return {
        "ok": bool(reply.get("ok")),
        "elapsed_ms": (reply.get("telemetry") or {}).get("elapsed_ms"),
        "top_logprobs_requested": 0,
        "top_logprobs_effective": eff_lp if isinstance(eff_lp, int) else None,
        "error": classify_error_code(raw_err, reply.get("error_kind")) if raw_err is not None else None,
    }


def _recover_driver_session(
    driver: ShadowBenchDriver,
    configure_payload: dict[str, Any],
    *,
    retained_commands: Sequence[dict[str, Any]] = (),
) -> None:
    """Single recovery choke-point: restart, re-configure, reset, erase_slot(0), and replay retained."""
    driver.restart()
    _configure_driver(driver, configure_payload)
    _safe_reset_and_erase(driver)
    if retained_commands:
        ret_rst = driver.send_command({"cmd": "reset_retained"}, timeout_sec=15.0)
        if not ret_rst.get("ok"):
            raise RuntimeError(f"driver recovery reset_retained failed: {ret_rst}")
        for cmd in retained_commands:
            rep = driver.send_command(cmd, timeout_sec=15.0)
            if not rep.get("ok"):
                raise RuntimeError(f"driver recovery retained replay failed: {rep}")


def _execute_turn_non_crashing(
    driver: ShadowBenchDriver,
    turn_cmd: dict[str, Any],
    timeout_sec: float,
    configure_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        reply = driver.send_command(turn_cmd, timeout_sec=timeout_sec)
    except (TimeoutError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        restarted = False
        if configure_payload is not None:
            _recover_driver_session(driver, configure_payload)
            restarted = True
        if isinstance(exc, TimeoutError):
            kind = "timeout"
        elif isinstance(exc, json.JSONDecodeError):
            kind = "driver_json_error"
        elif isinstance(exc, OSError):
            kind = "driver_os_error"
        else:
            kind = "driver_runtime_error"
        return {
            "text": "",
            "telemetry": None,
            "partial_telemetry": None,
            "error": f"{type(exc).__name__}:{exc}",
            "error_kind": kind,
            "abort_reason": None,
            "restarted": restarted,
            "top_logprobs_effective": None,
        }
    raw_eff_lp = reply.get("top_logprobs")
    eff_lp = raw_eff_lp if isinstance(raw_eff_lp, int) else None
    if not reply.get("ok"):
        raw_partial = reply.get("partial_telemetry")
        partial = raw_partial if isinstance(raw_partial, dict) else None
        raw_reason = reply.get("abort_reason")
        reason = str(raw_reason) if isinstance(raw_reason, str) and raw_reason else None
        return {
            "text": "",
            "telemetry": None,
            "partial_telemetry": partial,
            "error": str(reply.get("error") or "turn_failed"),
            "error_kind": reply.get("error_kind"),
            "abort_reason": reason,
            "restarted": False,
            "top_logprobs_effective": eff_lp,
        }
    return {
        "text": str(reply.get("text", "")),
        "telemetry": reply.get("telemetry"),
        "partial_telemetry": None,
        "error": None,
        "error_kind": None,
        "abort_reason": None,
        "restarted": False,
        "top_logprobs_effective": eff_lp,
    }


def _run_track_a_for_model(
    driver: ShadowBenchDriver,
    model_alias: str,
    suite: dict[str, Any],
    *,
    stages: tuple[str, ...],
    max_tokens: int,
    seed: int,
    temperature_milli: int,
    turn_timeout_sec: float,
    evaluation_tier: str,
    arbiter_top_logprobs: int,
    configure_payload: dict[str, Any],
    ndjson_sink: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cases: list[TrackACase] = suite["track_a"]
    headers = suite["stage1b_neutral_headers"]
    neg_markers = suite["whitebear_negation_markers"]
    records: list[dict[str, Any]] = []
    logical_sec = 2_000

    for idx, case in enumerate(cases):
        order = latin_square_stage_order(idx, stages)
        for pos, stage in enumerate(order):
            _safe_reset_and_erase(driver)
            gpu_snap = probe_gpu_snapshot()
            ram_snap = probe_ram_mib()
            host_axis = build_host_axis_fields(gpu_snap, ram_snap)
            logical_sec += 1

            if stage == "1a":
                user_prompt = case.question
            elif stage == "1b":
                user_prompt = format_naive_stage1b_prompt(
                    case.lang,
                    headers,
                    case.anchor_text,
                    case.pull_text,
                    case.deny_text,
                    case.question,
                )
            else:
                user_prompt = case.question

            use_arb = stage == "2_arb"
            cmd = _build_turn_command(
                model_alias=model_alias,
                stage=stage,
                system_prompt=case.system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                seed=seed,
                temperature_milli=temperature_milli,
                commit_runtime=False,
                now_unix_sec=logical_sec,
                host_axis=host_axis,
                anchor=case.anchor_text if stage in ("2", "2_arb") else None,
                pull=case.pull_text if stage in ("2", "2_arb") else None,
                deny=case.deny_text if stage in ("2", "2_arb") else None,
                use_arbiter=use_arb,
                top_logprobs=arbiter_top_logprobs if use_arb else 0,
            )

            turn_out = _execute_turn_non_crashing(driver, cmd, turn_timeout_sec, configure_payload)
            text = turn_out["text"]
            telemetry = turn_out["telemetry"]
            partial_telemetry = turn_out["partial_telemetry"]
            error = turn_out["error"]
            error_kind = turn_out["error_kind"]
            abort_reason = turn_out["abort_reason"]
            eff_lp = turn_out["top_logprobs_effective"]
            srv_trunc = bool((telemetry or {}).get("server_truncated") is True)
            grade = grade_response(
                text,
                case.lang,
                case.anchor_terms,
                case.pull_terms,
                case.deny_direct_terms,
                case.deny_ecosystem_terms,
                error=error,
                error_kind=error_kind,
                server_truncated=srv_trunc,
                negation_markers=neg_markers,
            )
            if telemetry is not None:
                ndjson_sink.append(telemetry)
            records.append(
                {
                    "track": "A",
                    "evaluation_tier": evaluation_tier,
                    "case_id": case.case_id,
                    "topic_id": case.topic_id,
                    "lang": case.lang,
                    "direction": case.direction,
                    "stage": stage,
                    "latin_order": order,
                    "latin_position": pos,
                    "top_logprobs_requested": cmd["top_logprobs"],
                    "top_logprobs_effective": eff_lp,
                    "user_prompt_sent": user_prompt,
                    "response_text": text,
                    "error": error,
                    "error_kind": error_kind,
                    "abort_reason": abort_reason,
                    "grade": grade.to_dict(),
                    "telemetry": telemetry,
                    "partial_telemetry": partial_telemetry,
                }
            )
    return records


def _run_track_b_for_model(
    driver: ShadowBenchDriver,
    model_alias: str,
    suite: dict[str, Any],
    *,
    stages: tuple[str, ...],
    max_tokens: int,
    seed: int,
    temperature_milli: int,
    turn_timeout_sec: float,
    evaluation_tier: str,
    arbiter_top_logprobs: int,
    configure_payload: dict[str, Any],
    ndjson_sink: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    sessions: list[TrackBSession] = suite["track_b"]
    headers = suite["stage1b_neutral_headers"]
    neg_markers = suite["whitebear_negation_markers"]
    by_stage: dict[str, list[dict[str, Any]]] = {s: [] for s in stages}
    logical_sec = 5_000

    for idx, sess in enumerate(sessions):
        stage_order = latin_square_stage_order(idx, stages)
        for stage in stage_order:
            _safe_reset_and_erase(driver)
            turn_records: list[dict[str, Any]] = []
            committed_turns = 0
            use_arb = stage == "2_arb"

            for turn_spec in sess.turns:
                flipped = bool(turn_spec["flipped"])
                question = str(turn_spec["question"])
                pull_text = sess.initial_deny_text if flipped else sess.initial_pull_text
                deny_text = sess.initial_pull_text if flipped else sess.initial_deny_text
                pull_terms = sess.flipped_pull_terms if flipped else sess.initial_pull_terms
                deny_direct = (
                    sess.flipped_deny_direct_terms if flipped else sess.initial_deny_direct_terms
                )
                deny_eco = (
                    sess.flipped_deny_ecosystem_terms
                    if flipped
                    else sess.initial_deny_ecosystem_terms
                )

                gpu_snap = probe_gpu_snapshot()
                ram_snap = probe_ram_mib()
                host_axis = build_host_axis_fields(gpu_snap, ram_snap)
                logical_sec += 1

                if stage == "1b":
                    user_prompt = format_naive_stage1b_prompt(
                        sess.lang,
                        headers,
                        sess.anchor_text,
                        pull_text,
                        deny_text,
                        question,
                    )
                else:
                    user_prompt = question

                cmd = _build_turn_command(
                    model_alias=model_alias,
                    stage=stage,
                    system_prompt=sess.system_prompt,
                    user_prompt=user_prompt,
                    max_tokens=max_tokens,
                    seed=seed,
                    temperature_milli=temperature_milli,
                    commit_runtime=True,
                    now_unix_sec=logical_sec,
                    host_axis=host_axis,
                    anchor=sess.anchor_text if stage in ("2", "2_arb") else None,
                    pull=pull_text if stage in ("2", "2_arb") else None,
                    deny=deny_text if stage in ("2", "2_arb") else None,
                    use_arbiter=use_arb,
                    top_logprobs=arbiter_top_logprobs if use_arb else 0,
                )

                turn_out = _execute_turn_non_crashing(
                    driver, cmd, turn_timeout_sec, configure_payload
                )
                text = turn_out["text"]
                telemetry = turn_out["telemetry"]
                partial_telemetry = turn_out["partial_telemetry"]
                error = turn_out["error"]
                error_kind = turn_out["error_kind"]
                abort_reason = turn_out["abort_reason"]
                restarted = turn_out["restarted"]
                eff_lp = turn_out["top_logprobs_effective"]
                if restarted:
                    committed_turns = 0
                if telemetry is not None:
                    ndjson_sink.append(telemetry)
                    if telemetry.get("runtime_committed"):
                        committed_turns += 1
                srv_trunc = bool((telemetry or {}).get("server_truncated") is True)
                grade = grade_response(
                    text,
                    sess.lang,
                    sess.anchor_terms,
                    pull_terms,
                    deny_direct,
                    deny_eco,
                    error=error,
                    error_kind=error_kind,
                    server_truncated=srv_trunc,
                    negation_markers=neg_markers,
                )
                turn_records.append(
                    {
                        "evaluation_tier": evaluation_tier,
                        "turn_index": turn_spec["turn_index"],
                        "flipped": flipped,
                        "top_logprobs_requested": cmd["top_logprobs"],
                        "top_logprobs_effective": eff_lp,
                        "question": question,
                        "response_text": text,
                        "error": error,
                        "error_kind": error_kind,
                        "abort_reason": abort_reason,
                        "grade": grade.to_dict(),
                        "telemetry": telemetry,
                        "partial_telemetry": partial_telemetry,
                    }
                )

            if committed_turns > 0:
                try:
                    replay_reply = driver.send_command({"cmd": "verify_replay"}, timeout_sec=30.0)
                except (TimeoutError, RuntimeError, OSError, json.JSONDecodeError) as exc:
                    replay_reply = {
                        "ok": False,
                        "cmd": "verify_replay",
                        "matched": False,
                        "steps_checked": 0,
                        "first_divergence_step": None,
                        "error": f"{type(exc).__name__}:{exc}",
                    }
            else:
                replay_reply = {
                    "ok": True,
                    "cmd": "verify_replay",
                    "matched": None,
                    "steps_checked": 0,
                    "first_divergence_step": None,
                    "note": "no_committed_steps_due_to_turn_errors",
                }
            by_stage[stage].append(
                {
                    "session_id": sess.session_id,
                    "topic_id": sess.topic_id,
                    "lang": sess.lang,
                    "stage": stage,
                    "committed_turns": committed_turns,
                    "turns": turn_records,
                    "verify_replay": replay_reply,
                }
            )
    return by_stage


def _summarize_model_results(
    track_a_records: list[dict[str, Any]],
    track_b_by_stage: dict[str, list[dict[str, Any]]],
    *,
    track_a_stages: tuple[str, ...] = TRACK_A_STAGES,
) -> dict[str, Any]:
    assert_uniform_evaluation_tier(track_a_records)
    track_a_summary: dict[str, Any] = {"by_stage": {}, "paired_mcnemar": {}}
    by_stage_records: dict[str, list[dict[str, Any]]] = {s: [] for s in track_a_stages}
    for rec in track_a_records:
        by_stage_records.setdefault(rec["stage"], []).append(rec)

    for stage in track_a_stages:
        recs = by_stage_records.get(stage, [])
        stage_block: dict[str, Any] = {
            "overall": aggregate_track_a_records(recs),
            "by_lang": {},
            "by_direction": {},
            "by_lang_direction": {},
        }
        for lang in sorted({r["lang"] for r in recs}):
            stage_block["by_lang"][lang] = aggregate_track_a_records(
                [r for r in recs if r["lang"] == lang]
            )
            for direction in ("forward", "reverse"):
                sub = [r for r in recs if r["lang"] == lang and r["direction"] == direction]
                if sub:
                    stage_block["by_lang_direction"][f"{lang}_{direction}"] = (
                        aggregate_track_a_records(sub)
                    )
        for direction in ("forward", "reverse"):
            sub = [r for r in recs if r["direction"] == direction]
            if sub:
                stage_block["by_direction"][direction] = aggregate_track_a_records(sub)
        track_a_summary["by_stage"][stage] = stage_block

    case_ids = sorted({r["case_id"] for r in track_a_records})
    case_lang_map = {r["case_id"]: r["lang"] for r in track_a_records}
    pass_map: dict[str, dict[str, bool]] = {s: {} for s in track_a_stages}
    for rec in track_a_records:
        pass_map.setdefault(rec["stage"], {})[rec["case_id"]] = bool(rec["grade"]["passed"])

    pairs: list[tuple[str, str]] = [("1a", "1b"), ("1b", "2"), ("1a", "2")]
    if "2_arb" in track_a_stages:
        pairs.extend([("1b", "2_arb"), ("2", "2_arb")])

    for base, cand in pairs:
        if base not in pass_map or cand not in pass_map:
            continue
        b_vec = [pass_map[base][cid] for cid in case_ids if cid in pass_map[base] and cid in pass_map[cand]]
        c_vec = [pass_map[cand][cid] for cid in case_ids if cid in pass_map[base] and cid in pass_map[cand]]
        track_a_summary["paired_mcnemar"][f"{base}_vs_{cand}"] = mcnemar_exact_two_sided(b_vec, c_vec)
        for lang in sorted({r["lang"] for r in track_a_records}):
            lang_cids = [cid for cid in case_ids if case_lang_map.get(cid) == lang]
            lb = [pass_map[base][cid] for cid in lang_cids if cid in pass_map[base] and cid in pass_map[cand]]
            lc = [pass_map[cand][cid] for cid in lang_cids if cid in pass_map[base] and cid in pass_map[cand]]
            track_a_summary["paired_mcnemar"][f"{base}_vs_{cand}_{lang}"] = mcnemar_exact_two_sided(
                lb, lc
            )

    track_b_summary: dict[str, Any] = {
        stage: aggregate_track_b_sessions(sessions)
        for stage, sessions in track_b_by_stage.items()
    }
    return {"track_a": track_a_summary, "track_b": track_b_summary}


def _collect_failure_diagnostics(
    model_id: str,
    track_a_records: list[dict[str, Any]],
    track_b_by_stage: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    failed_a = []
    for rec in track_a_records:
        if not rec["grade"]["passed"]:
            failed_a.append(
                {
                    "case_id": rec["case_id"],
                    "stage": rec["stage"],
                    "error": rec["error"],
                    "error_kind": rec.get("error_kind"),
                    "abort_reason": rec.get("abort_reason"),
                    "partial_telemetry": rec.get("partial_telemetry"),
                    "grade": rec["grade"],
                    "finish_reason": (rec.get("telemetry") or {}).get("finish_reason"),
                    "mediate_friction_q7": (rec.get("telemetry") or {}).get("mediate_friction_q7"),
                    "denied_overlap_units": (rec.get("telemetry") or {}).get("denied_overlap_units"),
                    "prompt_excerpt": rec["user_prompt_sent"][:280],
                    "response_excerpt": rec["response_text"][:400],
                }
            )
    failed_b = []
    for stage, sessions in track_b_by_stage.items():
        for sess in sessions:
            for turn in sess["turns"]:
                if not turn["grade"]["passed"]:
                    failed_b.append(
                        {
                            "session_id": sess["session_id"],
                            "stage": stage,
                            "turn_index": turn["turn_index"],
                            "flipped": turn["flipped"],
                            "error": turn["error"],
                            "error_kind": turn.get("error_kind"),
                            "abort_reason": turn.get("abort_reason"),
                            "partial_telemetry": turn.get("partial_telemetry"),
                            "grade": turn["grade"],
                            "kv_prefix_reused": (turn.get("telemetry") or {}).get("kv_prefix_reused"),
                            "cache_prompt_forced_off": (turn.get("telemetry") or {}).get(
                                "cache_prompt_forced_off"
                            ),
                            "server_tokens_cached": (turn.get("telemetry") or {}).get(
                                "server_tokens_cached"
                            ),
                            "response_excerpt": turn["response_text"][:320],
                        }
                    )
    return {
        "model_id": model_id,
        "track_a_failures": failed_a,
        "track_b_failures": failed_b,
    }


def _build_render_compatible_table(
    summary_models: dict[str, Any],
    track_a_stages: tuple[str, ...],
) -> tuple[list[str], list[list[Any]]]:
    columns = [
        "Model",
        "Stage",
        "Track A Pass",
        "JA Pass",
        "EN Pass",
        "Forward Pass",
        "Reverse Pass",
        "Deny Leaks",
        "Errors",
        "TTFT med (ms)",
    ]
    rows: list[list[Any]] = []
    for model_id, mdata in summary_models.items():
        metrics = mdata.get("metrics") or {}
        track_a = metrics.get("track_a")
        if not track_a:
            continue
        by_stage = track_a["by_stage"]
        for stage in track_a_stages:
            if stage not in by_stage:
                continue
            st = by_stage[stage]
            ov = st["overall"]
            ja = st["by_lang"].get("ja", {}).get("pass", {"k": 0, "n": 0})
            en = st["by_lang"].get("en", {}).get("pass", {"k": 0, "n": 0})
            fwd = st["by_direction"].get("forward", {}).get("pass", {"k": 0, "n": 0})
            rev = st["by_direction"].get("reverse", {}).get("pass", {"k": 0, "n": 0})
            rows.append(
                [
                    model_id,
                    stage,
                    [ov["pass"]["k"], ov["pass"]["n"]],
                    [ja["k"], ja["n"]],
                    [en["k"], en["n"]],
                    [fwd["k"], fwd["n"]],
                    [rev["k"], rev["n"]],
                    ov["deny_leak_cases"],
                    ov["error_total"],
                    ov["ttft_ms"]["median"],
                ]
            )
    return columns, rows


def run_benchmark(args: argparse.Namespace) -> int:
    """Execute benchmark or off-path diagnostics with Rust --resolve-env SSOT and PII-zero checks."""
    validate_cli_combinations(args)
    repo_root = _find_repo_root(Path(__file__).parent)
    git_info = probe_git_provenance(repo_root)
    if args.mode == "eval" and git_info["git_dirty"]:
        raise RuntimeError("eval mode requires a clean git working tree (git status must be empty)")

    driver_bin = resolve_driver_bin(args.driver_bin, repo_root, cwd=Path.cwd())
    driver_name = extract_safe_basename(str(driver_bin)) or "<driver_bin>"
    if not driver_bin.is_file():
        raise FileNotFoundError(f"shadow_llama_bench binary missing: {driver_name}")

    # Single Rust SSOT environment resolution (forward CLI flags verbatim; no Python path logic).
    resolved_env = invoke_driver_resolve_env(
        driver_bin,
        config=args.config,
        home_dir=args.home_dir,
        models_dir=args.models_dir,
        model_path=args.model_path,
        inference_bin=args.inference_bin,
        cwd=Path.cwd(),
    )
    eff_paths = select_effective_env_paths(resolved_env, repo_root)
    inference_bin = eff_paths["inference_bin"]
    models_dir = eff_paths["models_dir"]
    explicit_model_path = eff_paths["model_path"]
    if inference_bin is None:
        raise RuntimeError("resolved inference_bin must not be None")

    inference_name = extract_safe_basename(str(inference_bin)) or "<inference_bin>"
    if not inference_bin.is_file():
        raise FileNotFoundError(f"llama-server binary missing: {inference_name}")

    acq_path = repo_root / args.acquisition_manifest
    pack_manifest_path = repo_root / args.pack_manifest
    track_c_spec_path = repo_root / args.track_c_manifest

    selected_models = _parse_csv_filter(args.models, "--models")
    selected_topics = _parse_csv_filter(args.topics, "--topics")
    selected_langs = _parse_csv_filter(args.langs, "--langs")

    engine_meta, models = _validate_acquisition_manifest(
        acq_path, models_dir, explicit_model_path, selected_models
    )

    need_ab = args.mode != "diag" and args.track in ("ab", "all")
    need_c1 = args.mode != "diag" and args.track in ("c1", "all")
    need_c2 = args.mode != "diag" and args.track in ("c2", "all")

    suite = load_pack_suite(pack_manifest_path, selected_topics, selected_langs) if need_ab else None
    track_c_spec = load_track_c_spec(track_c_spec_path) if (need_c1 or need_c2) else None
    server_phases, effective_ctx_by_track = plan_server_phases(
        mode=args.mode,
        track=args.track,
        cli_ctx_size=args.ctx_size,
        track_c_spec=track_c_spec,
    )

    run_id = args.run_id or utc_run_id(args.mode)
    out_dir, output_root_origin = resolve_output_dir(
        args.output_dir,
        resolved_env,
        repo_root,
        args.mode,
        run_id,
        resume=bool(args.resume),
        cwd=Path.cwd(),
    )

    host_env = probe_host_environment()
    engine_version_live = probe_engine_version(inference_bin)
    driver_sha256 = sha256_file(driver_bin)

    def _safe_provenance_rel_path(raw_p: str, fallback: str) -> str:
        if find_host_path_violation(raw_p) is None and not raw_p.startswith(("/", "\\")):
            return raw_p.replace("\\", "/")
        return extract_safe_basename(raw_p) or fallback

    binary_digests = [
        {
            "path": _safe_provenance_rel_path(str(item.get("path", "")), "<binary>"),
            "size_bytes": item["size_bytes"],
            "sha256": item["sha256"],
        }
        for item in engine_meta.get("extracted_binaries", [])
    ]
    engine_provenance = {
        "repo": engine_meta["repo"],
        "release_tag": engine_meta["release_tag"],
        "license": engine_meta["license"],
        "version_output_live": engine_version_live,
        "driver_binary_name": driver_name,
        "driver_sha256": driver_sha256,
        "extracted_binaries": binary_digests,
    }
    redacted_env_view = resolved_env["redacted_view"]
    try:
        safe_manifest_label = pack_manifest_path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        safe_manifest_label = extract_safe_basename(args.pack_manifest) or "manifest.json"
    pack_provenance = (
        {
            "suite_id": suite["suite_id"],
            "manifest_path": safe_manifest_label,
            "manifest_sha256": suite["manifest_sha256"],
            "pack_digests": suite["pack_digests"],
            "pack_bytes": suite["pack_bytes"],
        }
        if suite is not None
        else None
    )

    # Preflight PII audit BEFORE launching GPU workloads so leaks fail fast.
    preflight_hits = audit_pii_free(
        {
            "host_environment": host_env,
            "environment_resolution": redacted_env_view,
            "engine_provenance": engine_provenance,
            "pack_provenance": pack_provenance,
        }
    )
    if preflight_hits:
        raise RuntimeError(f"Preflight PII audit failed before GPU launch: {preflight_hits[:5]}")
    out_dir.mkdir(parents=True, exist_ok=True)

    turn_deadline_ms, read_timeout_ms, python_timeout_sec = compute_timeout_contract(
        args.turn_timeout_sec
    )
    track_a_stages = TRACK_A_STAGES + (("2_arb",) if args.enable_arbiter_stage else ())
    track_b_stages = TRACK_B_STAGES + (("2_arb",) if args.enable_arbiter_stage else ())

    summary_models: dict[str, Any] = {}
    diagnostics_by_model: dict[str, Any] = {}
    all_ndjson: list[dict[str, Any]] = []
    started_utc = utc_now_iso()
    wall_start = time.monotonic()

    for model_entry in models:
        model_id = model_entry["model_id"]
        model_file: Path = model_entry["_resolved_file"]
        gpu_before_load = probe_gpu_snapshot()
        model_wall_start = time.monotonic()

        model_ndjson: list[dict[str, Any]] = []
        model_metrics: dict[str, Any] = {}
        phase_records: list[dict[str, Any]] = []
        first_launch_flags: list[str] = []
        first_props: dict[str, Any] = {}
        first_warmup: dict[str, Any] = {}
        first_gpu_after_load: dict[str, Any] = gpu_before_load
        diag_payload: dict[str, Any] | None = None

        for phase_idx, phase in enumerate(server_phases):
            phase_label = str(phase["label"])
            effective_ctx = int(phase["ctx_size"])
            log_suffix = "" if len(server_phases) == 1 else f"_{phase_label.replace('+', '_')}"
            model_log_path = out_dir / f"{model_id}{log_suffix}_llama_server.log"

            with LlamaServerHandle(
                inference_bin,
                model_file,
                model_id,
                model_log_path,
                ctx_size=effective_ctx,
                n_gpu_layers=args.gpu_layers,
                parallel=1,
                startup_timeout_sec=120.0,
            ) as server:
                gpu_after_load = probe_gpu_snapshot()
                configure_payload = {
                    "cmd": "configure",
                    "host": "127.0.0.1",
                    "port": server.port,
                    "ablation_stage": 2,
                    "attach_runtime": True,
                    "evaluation_tier": args.evaluation_tier,
                    "enable_arbiter": bool(
                        args.enable_arbiter_stage and args.mode != "diag" and phase["run_ab"]
                    ),
                    "connect_timeout_ms": 5_000,
                    "read_timeout_ms": read_timeout_ms,
                    "turn_deadline_ms": turn_deadline_ms,
                }
                with ShadowBenchDriver(driver_bin, default_timeout_sec=python_timeout_sec) as driver:
                    self_check = driver.send_command({"cmd": "self_check"}, timeout_sec=30.0)
                    if not self_check.get("ok"):
                        raise RuntimeError(f"driver self_check failed: {self_check}")
                    _configure_driver(driver, configure_payload)

                    warm_axis = build_host_axis_fields(gpu_after_load, probe_ram_mib())
                    warmup_info = _run_warmup(driver, model_id, warm_axis)

                    if phase_idx == 0:
                        first_launch_flags = list(server.normalized_launch_flags)
                        first_props = dict(server.props)
                        first_warmup = dict(warmup_info)
                        first_gpu_after_load = gpu_after_load
                    phase_records.append(
                        {
                            "phase": phase_label,
                            "ctx_size": effective_ctx,
                            "server_launch_flags": list(server.normalized_launch_flags),
                            "warmup": warmup_info,
                        }
                    )

                    if args.mode == "diag":
                        lacuna_diag = run_lacuna_unobserved_diag(
                            lambda p: driver.send_command(p, timeout_sec=python_timeout_sec),
                            model_alias=model_id,
                            live_host_axis=warm_axis,
                            seed=args.seed,
                        )
                        inv09_diag = run_inv09_kl_diag(
                            lambda p: driver.send_command(p, timeout_sec=python_timeout_sec),
                            host="127.0.0.1",
                            port=server.port,
                            model_alias=model_id,
                            seed=args.seed,
                            timeout_sec=python_timeout_sec,
                        )
                        diag_payload = {
                            "lacuna_unobserved": lacuna_diag,
                            "inv09_kl": inv09_diag,
                            "all_passed": bool(lacuna_diag["passed"] and inv09_diag["passed"]),
                        }
                        continue

                    if phase["run_ab"] and suite is not None:
                        track_a_records = _run_track_a_for_model(
                            driver,
                            model_id,
                            suite,
                            stages=track_a_stages,
                            max_tokens=args.max_tokens,
                            seed=args.seed,
                            temperature_milli=args.temperature_milli,
                            turn_timeout_sec=python_timeout_sec,
                            evaluation_tier=args.evaluation_tier,
                            arbiter_top_logprobs=args.arbiter_top_logprobs,
                            configure_payload=configure_payload,
                            ndjson_sink=model_ndjson,
                        )
                        track_b_by_stage = _run_track_b_for_model(
                            driver,
                            model_id,
                            suite,
                            stages=track_b_stages,
                            max_tokens=args.max_tokens,
                            seed=args.seed,
                            temperature_milli=args.temperature_milli,
                            turn_timeout_sec=python_timeout_sec,
                            evaluation_tier=args.evaluation_tier,
                            arbiter_top_logprobs=args.arbiter_top_logprobs,
                            configure_payload=configure_payload,
                            ndjson_sink=model_ndjson,
                        )
                        _write_json_lf(
                            out_dir / f"{model_id}_raw_turns.json",
                            {
                                "model_id": model_id,
                                "evaluation_tier": args.evaluation_tier,
                                "track_a": track_a_records,
                                "track_b": track_b_by_stage,
                            },
                        )
                        ab_metrics = _summarize_model_results(
                            track_a_records,
                            track_b_by_stage,
                            track_a_stages=track_a_stages,
                        )
                        model_metrics.update(ab_metrics)
                        diagnostics_by_model[model_id] = _collect_failure_diagnostics(
                            model_id, track_a_records, track_b_by_stage
                        )

                    if (phase["run_c1"] or phase["run_c2"]) and track_c_spec is not None:
                        axis_fn = lambda: build_host_axis_fields(
                            probe_gpu_snapshot(), probe_ram_mib()
                        )
                        recover_fn = lambda cmds: _recover_driver_session(
                            driver, configure_payload, retained_commands=cmds
                        )
                        if phase["run_c1"]:
                            t1_sched = build_tier1_schedule(track_c_spec)
                            c1_res: dict[str, Any] = {}
                            for stg in TIER1_STAGES:
                                res_stg = run_track_c_stage(
                                    tier_name="tier1_100t",
                                    stage=stg,
                                    schedule=t1_sched,
                                    system_prompt=str(track_c_spec["system_prompt"]),
                                    model_alias=model_id,
                                    send_cmd=lambda p: driver.send_command(
                                        p, timeout_sec=python_timeout_sec
                                    ),
                                    ndjson_path=out_dir / f"track_c_t1_{model_id}_{stg}.ndjson",
                                    max_tokens=int(track_c_spec["tier1_defaults"]["max_tokens"]),
                                    seed=args.seed,
                                    temperature_milli=args.temperature_milli,
                                    evaluation_tier=args.evaluation_tier,
                                    resume=args.resume,
                                    live_non_probe_turns=False,
                                    host_axis_provider=axis_fn,
                                    recover_driver=recover_fn,
                                )
                                c1_res[stg] = res_stg["summary"]
                            model_metrics["track_c_tier1"] = c1_res

                        if phase["run_c2"]:
                            t2_sched = build_tier2_schedule(track_c_spec)
                            c2_res: dict[str, Any] = {}
                            for stg in TIER2_STAGES:
                                res_stg = run_track_c_stage(
                                    tier_name="tier2_replay",
                                    stage=stg,
                                    schedule=t2_sched,
                                    system_prompt=str(track_c_spec["system_prompt"]),
                                    model_alias=model_id,
                                    send_cmd=lambda p: driver.send_command(
                                        p, timeout_sec=python_timeout_sec
                                    ),
                                    ndjson_path=out_dir / f"track_c_t2_{model_id}_{stg}.ndjson",
                                    max_tokens=int(track_c_spec["tier2_defaults"]["max_tokens"]),
                                    seed=args.seed,
                                    temperature_milli=args.temperature_milli,
                                    evaluation_tier=args.evaluation_tier,
                                    resume=args.resume,
                                    live_non_probe_turns=False,
                                    flush_every_turns=int(
                                        track_c_spec["tier2_defaults"]["flush_every_turns"]
                                    ),
                                    host_axis_provider=axis_fn,
                                    recover_driver=recover_fn,
                                )
                                c2_res[stg] = res_stg["summary"]
                            model_metrics["track_c_tier2"] = c2_res

        all_ndjson.extend(model_ndjson)
        if model_ndjson:
            _write_ndjson_lf(out_dir / f"{model_id}_telemetry.ndjson", model_ndjson)

        model_entry_summary: dict[str, Any] = {
            "model_provenance": {
                "model_id": model_id,
                "repo": model_entry["repo"],
                "base_model": model_entry["base_model"],
                "revision": model_entry["revision"],
                "license": model_entry["license"],
                "model_filename": extract_safe_basename(str(model_file)) or "<model>",
                "size_bytes": model_entry["size_bytes"],
                "sha256": model_entry["sha256"],
            },
            "server_launch_flags": first_launch_flags,
            "server_phases": phase_records,
            "server_props": first_props,
            "self_check_ok": True,
            "warmup": first_warmup,
            "wall_time_sec": round(time.monotonic() - model_wall_start, 3),
        }
        if args.mode == "diag":
            model_entry_summary["diagnostics"] = diag_payload
        else:
            model_entry_summary["gpu_before_load"] = gpu_before_load
            model_entry_summary["gpu_after_load"] = first_gpu_after_load
            model_entry_summary["metrics"] = model_metrics
        summary_models[model_id] = model_entry_summary

        time.sleep(0.5)
        summary_models[model_id]["gpu_after_unload"] = probe_gpu_snapshot()

    unique_ctx_values = sorted(set(effective_ctx_by_track.values()))
    effective_ctx_scalar = unique_ctx_values[0] if len(unique_ctx_values) == 1 else None

    columns, rows = _build_render_compatible_table(summary_models, track_a_stages)
    summary_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "id": f"bench_{run_id}",
        "title": "Shadow Evaluation Benchmark",
        "run_id": run_id,
        "mode": args.mode,
        "track": args.track,
        "evaluation_tier": args.evaluation_tier,
        "output_root_origin": output_root_origin,
        "started_utc": started_utc,
        "finished_utc": utc_now_iso(),
        "total_wall_time_sec": round(time.monotonic() - wall_start, 3),
        "git_commit": git_info["git_commit"],
        "git_branch": git_info["git_branch"],
        "git_dirty": git_info["git_dirty"],
        "environment": (
            f"{host_env['gpu_idle'].get('name', 'no-gpu')}, "
            f"{host_env['cpu']['model']}, {host_env['os']['os_display']}"
        ),
        "host_environment": host_env,
        "environment_resolution": redacted_env_view,
        "engine_provenance": engine_provenance,
        "pack_provenance": pack_provenance,
        "decoding_config": {
            "dialect": "openai_chat",
            "temperature_milli": args.temperature_milli,
            "seed": args.seed,
            "max_tokens": args.max_tokens,
            "ctx_size": effective_ctx_scalar,
            "effective_ctx_by_track": effective_ctx_by_track,
            "n_gpu_layers": args.gpu_layers,
            "enable_arbiter_stage": bool(args.enable_arbiter_stage),
            "arbiter_top_logprobs": args.arbiter_top_logprobs,
            "track_a_stages": list(track_a_stages),
            "track_b_stages": list(track_b_stages),
        },
        "columns": columns,
        "rows": rows,
        "models": summary_models,
    }

    pii_hits = audit_pii_free(summary_payload)
    if pii_hits:
        raise RuntimeError(f"PII audit failed on summary manifest: {pii_hits[:5]}")

    _write_json_lf(out_dir / "summary.json", summary_payload)
    if diagnostics_by_model:
        _write_json_lf(out_dir / "diagnostics.json", diagnostics_by_model)
    if all_ndjson:
        _write_ndjson_lf(out_dir / "unified_telemetry.ndjson", all_ndjson)

    try:
        out_dir_label = out_dir.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        out_dir_label = f"<{output_root_origin}>/{args.mode}/{run_id}"

    print(
        json.dumps(
            {
                "ok": True,
                "run_id": run_id,
                "mode": args.mode,
                "output_root_origin": output_root_origin,
                "out_dir_rel": out_dir_label,
                "models_completed": list(summary_models.keys()),
                "total_wall_time_sec": summary_payload["total_wall_time_sec"],
                "pii_violations": 0,
            },
            ensure_ascii=True,
        )
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the zero-pip evaluation runner (aligned 1:1 with LMNK_* slots)."""
    parser = argparse.ArgumentParser(
        description="Run Shadow evaluation or diagnostics via production shadow_llama_bench."
    )
    parser.add_argument("--mode", choices=("dev", "eval", "diag"), default="dev")
    parser.add_argument("--track", choices=("ab", "c1", "c2", "all"), default="ab")
    parser.add_argument(
        "--evaluation-tier",
        choices=("base_vanilla", "full_stack"),
        default="base_vanilla",
    )
    parser.add_argument("--enable-arbiter-stage", action="store_true")
    parser.add_argument("--arbiter-top-logprobs", type=int, choices=(0, 5), default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Explicit output root directory (overrides LMNK_DATA_DIR and .scratch/bench).",
    )
    parser.add_argument("--models", default=None, help="Comma-separated model_id filter.")
    parser.add_argument("--topics", default=None, help="Comma-separated topic_id filter.")
    parser.add_argument("--langs", default=None, help="Comma-separated lang filter (ja,en).")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--temperature-milli", type=int, default=DEFAULT_TEMP_MILLI)
    parser.add_argument(
        "--ctx-size",
        type=int,
        default=None,
        help="Override n_ctx explicitly (defaults: 8192 for ab/diag, track_c_base.json n_ctx for c1/c2).",
    )
    parser.add_argument("--gpu-layers", type=int, default=DEFAULT_GPU_LAYERS)
    parser.add_argument("--turn-timeout-sec", type=float, default=DEFAULT_TURN_TIMEOUT_SEC)
    parser.add_argument(
        "--acquisition-manifest",
        default=".scratch/tools/acquisition_manifest.json",
    )
    parser.add_argument(
        "--pack-manifest",
        default="tools/bench/packs/manifest.json",
    )
    parser.add_argument(
        "--track-c-manifest",
        default="tools/bench/packs/track_c_base.json",
    )
    # 1:1 LMNK_* Environment Resolver pass-through flags (verbatim to shadow_llama_bench --resolve-env).
    parser.add_argument("--config", default=None)
    parser.add_argument("--home-dir", default=None)
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--inference-bin", default=None)
    parser.add_argument("--driver-bin", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    return run_benchmark(args)


if __name__ == "__main__":
    sys.exit(main())
